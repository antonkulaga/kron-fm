"""A cross-window contact head trained on a frozen trunk, and scored where a loader has to earn its place.

    uv run python scripts/kron_dna/contact_pair_train.py CKPT CONTIGS BASES STORES.txt OUT.json [opts]

``ContactHead`` can only pair cells inside one window. With the maps at 100 kb out to 20 Mb a labelled pair
can be twenty times the context apart, so ``ContactPairHead`` takes one end from each of two windows. This
trains it on a frozen trunk, so the trunk is the same one every measurement of 19 December used and the
numbers are comparable with them.

**The sampler tiles rather than drawing pairs.** Drawing two windows independently gives mostly pairs with no
label, and paying a forward pass for each end of each pair is the obvious way to make this unaffordable: 600
pairs cost 1,200 passes. Instead the training chromosomes are tiled at one window per stride, each window's
pooled cell states are computed **once**, and every pair within reach is formed from the cache. A tiling of
chr1 is 248 windows and yields about 5,000 labelled pairs, for 248 passes.

**The bar is measured, not chance** (`results/contact-anchor-choice.md`): on the same frozen trunk a linear
probe already picks the more strongly contacting of two equidistant candidates in **65.49%** of choices
beyond 1 Mb, **+9.46 points** over an additive control that knows only how sticky each candidate is. A head
that does not beat those is not worth a place in a recipe, whatever its loss does.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch


def tiled(contigs: pl.DataFrame, chroms: list[str], take: int, stride: int) -> list[tuple[int, str]]:
    """Window starts at one per ``stride`` along each contig of ``chroms``, each window whole inside its
    contig, with the chromosome beside it so pairs are never formed across a boundary."""
    out = []
    for r in contigs.iter_rows(named=True):
        if r["chrom"] not in set(chroms):
            continue
        room = int(r["end"]) - int(r["start"]) - take
        if room < 0:
            continue
        for k in range(0, room + 1, stride):
            out.append((int(r["offset"]) + k, str(r["chrom"])))
    return out


def pairs_within(windows: list[tuple[int, str]], reach_bases: int, take: int,
                 include_self: bool = False) -> list[tuple[int, int]]:
    """Index pairs (a, b) of ``windows`` on one chromosome whose starts are at most ``reach_bases`` apart,
    each unordered pair once. ``include_self`` adds (a, a), the within-window case the ordinary head covers."""
    out = []
    for i, (at_i, chrom_i) in enumerate(windows):
        for j in range(i if include_self else i + 1, len(windows)):
            at_j, chrom_j = windows[j]
            if chrom_j != chrom_i:
                break
            if at_j - at_i > reach_bases:
                break
            out.append((i, j))
    return out


def batch_pairs(states: list[np.ndarray], targets: dict, seps: dict, pairs: list[tuple[int, int]],
                pick) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """One padded batch of window pairs: the two sides' pooled states, the separations and the targets,
    padded to the largest cell counts in the batch. The padding's target is NaN, which the contact loss
    drops, so it is never scored."""
    rows = [pairs[k] for k in pick]
    ca = max(states[a].shape[0] for a, _ in rows)
    cb = max(states[b].shape[0] for _, b in rows)
    d = states[rows[0][0]].shape[1]
    tracks = next(iter(targets.values())).shape[2]
    sa = torch.zeros((len(rows), ca, d))
    sb = torch.zeros((len(rows), cb, d))
    sep = torch.zeros((len(rows), ca, cb), dtype=torch.long)
    tgt = torch.full((len(rows), ca, cb, tracks), float("nan"))
    for n, (a, b) in enumerate(rows):
        t, s = targets[(a, b)], seps[(a, b)]
        na, nb = min(t.shape[0], states[a].shape[0]), min(t.shape[1], states[b].shape[0])
        sa[n, :na] = torch.from_numpy(states[a][:na]).float()
        sb[n, :nb] = torch.from_numpy(states[b][:nb]).float()
        sep[n, :na, :nb] = torch.from_numpy(s[:na, :nb].astype(np.int64))
        tgt[n, :na, :nb] = torch.from_numpy(t[:na, :nb]).float()
    return sa, sb, sep, tgt, ca, cb


def progress_line(done: int, total: int, kept: int, elapsed: float) -> str:
    """One line of the tiling's progress, with the time left read off the rate so far. The tiling is the slow
    half of a run and used to say nothing while it went: the first run on real data sat silent for ten minutes
    and there was no way to tell a slow pass from a hung one."""
    left = elapsed / done * (total - done) if done else 0.0
    return f"  tiling {done}/{total} windows ({kept} kept), {elapsed:.0f} s, ~{left:.0f} s left"


def as_core(pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pooled cell states as the (core, cells) a head takes, one bin per cell: ``pool_cells`` averages the
    bins of a cell, so one bin per cell averages to itself."""
    b, c, _ = pooled.shape
    return pooled, torch.arange(c, device=pooled.device).unsqueeze(0).expand(b, c)


def main(argv: list[str]) -> None:
    ckpt, contigs_path, bases_path = Path(argv[0]), Path(argv[1]), Path(argv[2])
    stores_file, out_json = Path(argv[3]), Path(argv[4])
    o = dict(a.split("=", 1) for a in argv[5:] if "=" in a)
    take = int(o.get("take", 1 << 20))
    stride = int(o.get("stride", take))
    train_chroms = o.get("train_chroms", "chr1,chr2,chr3").split(",")
    held_chroms = o.get("chroms", "chr8,chr9").split(",")
    steps, batch, lr = int(o.get("steps", 4000)), int(o.get("batch", 8)), float(o.get("lr", 1e-3))
    width, seed = int(o.get("width", 128)), int(o.get("seed", 0))
    val_share = float(o.get("val_share", 0.15))
    device = torch.device(o.get("device", "cuda"))

    here = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(here / "src"))
    sys.path.insert(0, str(here / "scripts" / "kron_dna"))
    from kron_dna import genome as G                                             # noqa: E402
    from kron_dna.contacts import ContactStores, ContactPairHead, contact_loss, pool_cells   # noqa: E402
    import contact_head_train as HT                                              # noqa: E402

    contigs = pl.read_parquet(contigs_path)
    bases = np.memmap(bases_path, dtype=np.uint8, mode="r")
    stores = ContactStores([Path(l.strip()) for l in open(stores_file) if l.strip()], contigs)
    reach_bases = stores.cell * (stores.diagonals - 1)
    state = torch.load(ckpt, map_location="cpu")
    model = G.KronGenome(G.KronGenomeConfig(**state["config"]))
    model.load_state_dict(state["model"])
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    unit = 2 ** model.config.n_down
    print(f"{len(stores.names)} maps, {stores.cell:,}-base cells, reach {reach_bases:,} bases; "
          f"windows of {take:,} bases every {stride:,}")

    def states_at(at: int) -> np.ndarray | None:
        got = stores.window(at, take, unit)
        if got is None:
            return None
        codes = np.asarray(bases[at:at + take], dtype=np.int64)
        if codes.size != take:
            return None
        seq = torch.from_numpy(codes[None, :]).to(device)
        seg = torch.zeros((1, take // unit), dtype=torch.long, device=device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, core, _ = model(seq, seg)
            c = torch.from_numpy(got[0].astype(np.int64))[None, :].to(core.device)
            pooled = pool_cells(core.float(), c, int(got[1].shape[0]))
        return pooled[0].float().cpu().numpy()

    def gather(chroms: list[str]):
        """The tiling's states, and the labelled pairs formed from them. One pass per window, not per pair."""
        wins = tiled(contigs, chroms, take, stride)
        states, keep = [], []
        # the tiling is the slow half and said nothing while it ran: the first real run sat silent for ten
        # minutes and there was no way to tell a slow pass from a hung one
        t_tile = time.time()
        for n_, (at, chrom) in enumerate(wins, 1):
            s = states_at(at)
            if s is not None and s.shape[0] > 0:
                states.append(s)
                keep.append((at, chrom))
            if n_ % 50 == 0 or n_ == len(wins):
                print(progress_line(n_, len(wins), len(states), time.time() - t_tile), flush=True)
        got, tgts, seps = [], {}, {}
        for a, b in pairs_within(keep, reach_bases, take):
            p = stores.pair(keep[a][0], keep[b][0], take, unit)
            if p is None:
                continue
            target, sep = p[2], p[3]
            if not np.isfinite(target).any():
                continue
            tgts[(a, b)] = np.log1p(np.clip(target.astype(np.float64), 0.0, None))
            seps[(a, b)] = sep
            got.append((a, b))
        return states, got, tgts, seps, keep

    t0 = time.time()
    s_tr, p_tr, t_tr, q_tr, w_tr = gather(train_chroms)
    print(f"{len(s_tr)} training windows -> {len(p_tr):,} labelled window pairs "
          f"({len(s_tr)} forward passes) in {time.time() - t0:.0f} s")
    if not p_tr:
        raise SystemExit("no labelled window pair: check the stride against the store's reach")

    # held back by whole windows, so a training pair and a validation pair never share a window
    n_val = max(int(round(len(w_tr) * val_share)), 1)
    rng = np.random.default_rng(seed + 3)
    held_windows = set(rng.choice(len(w_tr), size=n_val, replace=False).tolist())
    val = [k for k, (a, b) in enumerate(p_tr) if a in held_windows and b in held_windows]
    fit = [k for k, (a, b) in enumerate(p_tr) if a not in held_windows and b not in held_windows]
    print(f"{len(fit):,} pairs to train on, {len(val):,} held back to choose the step; "
          f"{len(p_tr) - len(fit) - len(val):,} pairs straddle and are dropped")

    head = ContactPairHead(s_tr[0].shape[1], width, stores.diagonals, len(stores.names)).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    curve, val_curve, run = [], [], []
    best, best_at, best_state = float("inf"), 0, None
    report = int(o.get("report", 200))

    def loss_on(which: list[int], pick) -> torch.Tensor:
        sa, sb, sep, tgt, ca, cb = batch_pairs(s_tr, t_tr, q_tr, [p_tr[i] for i in which], pick)
        pred = head(*as_core(sa.to(device)), *as_core(sb.to(device)), sep.to(device), ca, cb)
        return contact_loss(pred, tgt.to(device))

    for step in range(steps):
        pick = rng.integers(0, len(fit), size=min(batch, len(fit)))
        loss = loss_on(fit, pick)
        opt.zero_grad()
        loss.backward()
        opt.step()
        run.append(float(loss.detach()))
        if (step + 1) % report == 0:
            curve.append(float(np.mean(run)))
            run = []
            head.eval()
            with torch.no_grad():
                v = float(np.mean([float(loss_on(val, np.arange(a, min(a + batch, len(val)))))
                                   for a in range(0, len(val), batch)])) if val else float("nan")
            head.train()
            val_curve.append(v)
            if v < best:
                best, best_at = v, step + 1
                best_state = {k: p.detach().clone() for k, p in head.state_dict().items()}
            print(f"  step {step + 1:6,}  train {curve[-1]:.4f}  validation {v:.4f}"
                  f"{'  <- best' if best_at == step + 1 else ''}")
    if best_state is not None:
        head.load_state_dict(best_state)
        print(f"  kept the head from step {best_at:,}, validation {best:.4f}")

    out_json.write_text(json.dumps(dict(
        checkpoint=ckpt.name, trunk="frozen", stores=stores_file.name, maps=len(stores.names),
        cell=stores.cell, diagonals=stores.diagonals, reach=reach_bases, take=take, stride=stride,
        train_windows=len(s_tr), train_pairs=len(fit), validation_pairs=len(val),
        steps=steps, batch=batch, lr=lr, width=width,
        loss_curve=curve, validation_curve=val_curve, best_validation=best, best_step=best_at,
        note="A cross-window head on a frozen trunk. The tiling pays one forward pass per window, not per "
             "pair. The bar it must beat is measured, not chance: 65.49% accuracy and +9.46 points over an "
             "additive control, from results/contact-anchor-choice.md on the same trunk."), indent=1))
    torch.save(dict(model=head.state_dict(), config=dict(d_model=s_tr[0].shape[1], width=width,
                                                         reach=stores.diagonals, tracks=len(stores.names))),
               out_json.with_suffix(".pt"))
    print(f"wrote {out_json} and {out_json.with_suffix('.pt')}")


if __name__ == "__main__":
    main(sys.argv[1:])
