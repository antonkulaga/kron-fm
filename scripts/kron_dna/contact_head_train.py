"""A contact head trained on a frozen trunk, so two contact stores can be compared on one representation.

    uv run python scripts/kron_dna/contact_head_train.py CKPT CONTIGS BASES STORES.txt OUT.json [opts]

The head trained inside the 8 December run plateaued at step 25,000 and never improved, and the maps say why:
at 5 kb cells two halves of one library agree at +0.06 past 0.8 Mb, so the reads are not there to learn from.
Pooled to 100 kb the same contacts agree at +0.80. This trains a fresh head on a **frozen** trunk, which makes
the store the only thing that differs between two runs -- same trunk, same windows, same optimiser, same
number of steps.

**The trunk is frozen, so each window's states are computed once.** The head's first act is to average the
core over the bins of each cell, so only the pooled cell states are kept: ``[cells, d_model]`` a window instead
of ``[32768, d_model]``, which is what makes many epochs affordable. Passing those pooled states back as a core
with one bin per cell is exactly what the head would have computed, and a test holds that.

A 1,048,576-base window holds about 11 cells of 100 kb, so this run can only teach separations up to about
1 Mb -- the band where the pooled store is predicted to help most. **Beyond 1 Mb a labelled pair does not fit
in one window at all**, which is the paired-window loader's job and is not attempted here.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch


def as_core(pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pooled cell states ``[B, C, d]`` as the ``(core, cells)`` a head takes, one bin per cell. ``pool_cells``
    averages the bins of a cell, so one bin per cell averages to itself and the head sees what it would have."""
    b, c, _ = pooled.shape
    return pooled, torch.arange(c, device=pooled.device).unsqueeze(0).expand(b, c)


def cell_states(model, stores, bases: np.ndarray, offsets: list[int], take: int, device: torch.device
                ) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    """Per window the stores hold: the pooled cell states ``[C, d_model]`` under the frozen trunk, the target
    ``[C, diagonals, tracks]`` as ``log1p(observed / expected)``, and **which windows were kept** -- two runs
    over different stores drop different windows, so a paired comparison must match on the window, not on
    position in the list (astra, 651956421)."""
    from kron_dna.contacts import pool_cells
    unit = 2 ** model.config.n_down
    states, targets, kept = [], [], []
    for at in offsets:
        got = stores.window(at, take, unit)
        if got is None:
            continue
        cells, target = got
        codes = np.asarray(bases[at:at + take], dtype=np.int64)
        if codes.size != take:
            continue
        seq = torch.from_numpy(codes[None, :]).to(device)
        seg = torch.zeros((1, take // unit), dtype=torch.long, device=device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, core, _ = model(seq, seg)
            c = torch.from_numpy(cells.astype(np.int64))[None, :].to(core.device)
            pooled = pool_cells(core.float(), c, int(target.shape[0]))
        states.append(pooled[0].float().cpu().numpy())
        targets.append(np.log1p(np.clip(target.astype(np.float64), 0.0, None)))
        kept.append(int(at))
    return states, targets, kept


def block_split(offsets: list[int], take: int, share: float, seed: int, block: int = 0
                ) -> tuple[list[int], list[int]]:
    """Split window offsets into (train, validation) whose **genomic spans do not overlap at all**.

    A window is a megabase wide and the starts are sampled freely, so two windows with different starts can
    share almost all their bases: here the starts' median gap is under 600 kb against a 1,048,576-base window
    (astra, 651957715). Holding out windows by start would then early-stop on bases the head had trained on.

    The genome is cut into blocks of ``block`` bases (eight windows by default). A random ``share`` of the
    blocks is held back; a window is **validation** if its whole span lies inside a held-back block, and
    **training** only if its span touches no held-back block. Windows straddling the boundary are dropped, so
    the two sets are disjoint by construction and the blocks are spread over every chromosome rather than
    being one contiguous region -- which would confound held out with somewhere else.
    """
    if not 0.0 < share < 1.0:
        raise ValueError(f"the validation share is a fraction, not {share}")
    block = int(block) or take * 8
    rng = np.random.default_rng(seed)
    ids = sorted({int(a) // block for a in offsets} | {(int(a) + take - 1) // block for a in offsets})
    held = set(rng.choice(ids, size=max(int(round(len(ids) * share)), 1), replace=False).tolist())
    train, val = [], []
    for a in offsets:
        first, last = int(a) // block, (int(a) + take - 1) // block
        touched = set(range(first, last + 1))
        if touched <= held:
            val.append(int(a))
        elif not (touched & held):
            train.append(int(a))
    return train, val


def covered_bases(offsets: list[int], take: int) -> int:
    """How many distinct bases a set of windows covers, since overlapping windows are not new material: with
    starts closer together than a window, a count of windows badly overstates what the head actually saw."""
    out, end = 0, -1
    for a in sorted(int(x) for x in offsets):
        lo = max(a, end)
        if a + take > lo:
            out += a + take - lo
            end = a + take
    return out


def batch_of(states: list[np.ndarray], targets: list[np.ndarray], pick) -> tuple[torch.Tensor, torch.Tensor, int]:
    """One padded batch: the states and targets of the windows ``pick``, padded to the longest of them. The
    padding's target is NaN, which the contact loss drops, so it is never scored."""
    c = max(states[k].shape[0] for k in pick)
    s = torch.zeros((len(pick), c, states[0].shape[1]))
    t = torch.full((len(pick), c, targets[0].shape[1], targets[0].shape[2]), float("nan"))
    for j, k in enumerate(pick):
        s[j, :states[k].shape[0]] = torch.from_numpy(states[k]).float()
        t[j, :targets[k].shape[0]] = torch.from_numpy(targets[k]).float()
    return s, t, c


def validation_loss(head, states: list[np.ndarray], targets: list[np.ndarray], device: torch.device,
                    batch: int = 8) -> float:
    """The contact loss over every validation window, in batches, with no gradient."""
    from kron_dna.contacts import contact_loss
    out = []
    with torch.no_grad():
        for a in range(0, len(states), batch):
            pick = list(range(a, min(a + batch, len(states))))
            s, t, c = batch_of(states, targets, pick)
            out.append(float(contact_loss(head(*as_core(s.to(device)), c), t.to(device))))
    return float(np.mean(out)) if out else float("nan")


def train_head(head, states: list[np.ndarray], targets: list[np.ndarray], steps: int, batch: int,
               lr: float, device: torch.device, seed: int = 0, report: int = 200,
               val: tuple[list[np.ndarray], list[np.ndarray]] | None = None) -> dict:
    """Train ``head`` on the cached states with Adam and the contact loss, drawing windows with replacement.

    With ``val``, the loss on held-back windows is measured every ``report`` steps and **the parameters of
    the best such step are restored at the end**. A head on a frozen trunk overfits fast -- 300 windows and
    4,000 steps of batch 8 is a hundred passes over each window, and the first run of this script reached a
    training loss nine times below its held-out one -- so without this the result says how well the head
    memorised the training windows, not what the representation carries.
    """
    from kron_dna.contacts import contact_loss
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    curve, val_curve, run = [], [], []
    best, best_at, best_state = float("inf"), 0, None
    for step in range(steps):
        pick = rng.integers(0, len(states), size=min(batch, len(states)))
        s, t, c = batch_of(states, targets, pick)
        loss = contact_loss(head(*as_core(s.to(device)), c), t.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        run.append(float(loss.detach()))
        if (step + 1) % report == 0:
            curve.append(float(np.mean(run)))
            run = []
            if val is not None:
                head.eval()
                v = validation_loss(head, val[0], val[1], device, batch)
                head.train()
                val_curve.append(v)
                if v < best:
                    best, best_at = v, step + 1
                    best_state = {k: p.detach().clone() for k, p in head.state_dict().items()}
                print(f"  step {step + 1:6,}  train {curve[-1]:.4f}  validation {v:.4f}"
                      f"{'  <- best' if best_at == step + 1 else ''}")
            else:
                print(f"  step {step + 1:6,}  loss {curve[-1]:.4f}")
    if best_state is not None:
        head.load_state_dict(best_state)
        print(f"  kept the head from step {best_at:,}, validation {best:.4f}")
    return dict(train=curve, validation=val_curve, best_validation=best if val is not None else None,
                best_step=best_at if val is not None else None)


def main(argv: list[str]) -> None:
    ckpt, contigs_path, bases_path = Path(argv[0]), Path(argv[1]), Path(argv[2])
    stores_file, out_json = Path(argv[3]), Path(argv[4])
    o = dict(a.split("=", 1) for a in argv[5:] if "=" in a)
    take = int(o.get("take", 1 << 20))
    train_chroms = o.get("train_chroms", "chr1,chr2,chr3,chr4,chr5").split(",")
    held_chroms = o.get("chroms", "chr8,chr9").split(",")
    n_train, n_held = int(o.get("train_windows", 400)), int(o.get("windows", 40))
    steps, batch, lr = int(o.get("steps", 4000)), int(o.get("batch", 8)), float(o.get("lr", 1e-3))
    width, seed = int(o.get("width", 128)), int(o.get("seed", 0))
    device = torch.device(o.get("device", "cuda"))

    here = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(here / "src"))
    sys.path.insert(0, str(here / "scripts" / "kron_dna"))
    from kron_dna import genome as G                                             # noqa: E402
    from kron_dna.contacts import ContactStores, ContactHead                     # noqa: E402
    import contact_null as CN                                                    # noqa: E402
    import contact_bench as CB                                                   # noqa: E402

    contigs = pl.read_parquet(contigs_path)
    bases = np.memmap(bases_path, dtype=np.uint8, mode="r")
    stores = ContactStores([Path(l.strip()) for l in open(stores_file) if l.strip()], contigs)
    state = torch.load(ckpt, map_location="cpu")
    model = G.KronGenome(G.KronGenomeConfig(**state["config"]))
    model.load_state_dict(state["model"])
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    cells_in_window = take // stores.cell
    print(f"{len(stores.names)} maps, {stores.cell:,}-base cells, {stores.diagonals} diagonals; a "
          f"{take:,}-base window holds about {cells_in_window} cells, so this run reaches "
          f"{cells_in_window * stores.cell:,} bases")

    t0 = time.time()
    s_tr, t_tr, train_at = cell_states(model, stores, bases,
                                       CN.windows_on(contigs, train_chroms, take, n_train, seed + 1), take,
                                       device)
    s_he, t_he, he_at = cell_states(model, stores, bases,
                                    CN.windows_on(contigs, held_chroms, take, n_held, seed), take, device)
    print(f"{len(s_tr)} training and {len(s_he)} held-out windows cached in {time.time() - t0:.0f} s")

    tr_at, va_at = block_split(train_at, take, float(o.get("val_share", 0.15)), seed + 3)
    want_tr, want_va = set(tr_at), set(va_at)
    s_va = [s for s, a in zip(s_tr, train_at) if a in want_va]
    t_va = [t for t, a in zip(t_tr, train_at) if a in want_va]
    s_tr2 = [s for s, a in zip(s_tr, train_at) if a in want_tr]
    t_tr2 = [t for t, a in zip(t_tr, train_at) if a in want_tr]
    s_tr, t_tr = s_tr2, t_tr2
    print(f"{len(s_tr)} windows to train on covering {covered_bases(tr_at, take) / 1e6:,.0f} Mb, "
          f"{len(s_va)} held back covering {covered_bases(va_at, take) / 1e6:,.0f} Mb; "
          f"{len(train_at) - len(tr_at) - len(va_at)} dropped at a block boundary. Their spans do not overlap.")
    head = ContactHead(s_tr[0].shape[1], width, stores.diagonals, len(stores.names)).to(device)
    curves = train_head(head, s_tr, t_tr, steps, batch, lr, device, seed, val=(s_va, t_va))

    head.eval()
    preds = []
    with torch.no_grad():
        for s in s_he:
            core, cells = as_core(torch.from_numpy(s).float()[None].to(device))
            preds.append(head(core, cells, s.shape[0])[0].float().cpu().numpy().astype(np.float64))
    fit = CN.targets_of(stores, CN.windows_on(contigs, train_chroms, take, n_held, seed + 2), take,
                        2 ** model.config.n_down)
    by_d = CN.diagonal_mean(fit)
    flat = np.full_like(by_d, np.concatenate([t[~np.isnan(t)] for t in fit]).mean())
    mse_model = CB.mse_against(t_he, preds)
    vs_dist = CN.paired_ci(mse_model, CN.mse_per_window(t_he, by_d))
    vs_flat = CN.paired_ci(mse_model, CN.mse_per_window(t_he, flat))
    rank = np.stack([CB.ranking_at_fixed_distance(t, p, seed=seed)[0] for t, p in zip(t_he, preds)])
    per_window = np.nanmean(rank, 1)
    rng = np.random.default_rng(seed)
    draws = np.nanmean(per_window[rng.integers(0, len(per_window), size=(2000, len(per_window)))], 1)

    # The same separations in bases at either cell size, or the two stores are scored on different questions
    # and the comparison measures reach rather than representation (the lesson of astra 651947792).
    import contact_agreement as CA                                               # noqa: E402
    edges = [int(x) for x in o.get("bands_bases", "100000,200000,400000,600000,800000,1000000").split(",")]
    bands = []
    for lo, hi in CA.bands_in_bases(edges, stores.cell, stores.diagonals):
        vals, at_kept = [], []
        for at_, t, p in zip(he_at, t_he, preds):
            if lo >= t.shape[1]:
                continue
            r, n = CB.ranking_at_fixed_distance(t[:, lo:hi], p[:, lo:hi], seed=seed)
            if np.isfinite(r).any():
                vals.append(float(np.nanmean(r)))
                at_kept.append(at_)
        if not vals:
            continue
        v = np.asarray(vals)
        d = v[rng.integers(0, v.size, size=(2000, v.size))].mean(1)
        bands.append(dict(first_offset=int(lo), last_offset=int(hi - 1),
                          first_bases=int(lo * stores.cell), last_bases=int((hi - 1) * stores.cell),
                          windows=int(v.size), ranking=float(v.mean()),
                          ci95=[float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                          per_window=[float(x) for x in v], window_at=[int(a) for a in at_kept]))
        print(f"  {lo * stores.cell / 1e6:5.2f}-{(hi - 1) * stores.cell / 1e6:5.2f} Mb apart: ranking "
              f"{bands[-1]['ranking']:.4f} [{bands[-1]['ci95'][0]:.4f}, {bands[-1]['ci95'][1]:.4f}]")

    rec = dict(checkpoint=ckpt.name, trunk="frozen", stores=stores_file.name, maps=len(stores.names),
               cell=stores.cell, diagonals=stores.diagonals, take=take,
               cells_in_window=cells_in_window, reach_in_window=cells_in_window * stores.cell,
               train_windows=len(s_tr), held_out_windows=len(s_he), steps=steps, batch=batch, lr=lr,
               width=width, loss_curve=curves["train"], validation_curve=curves["validation"],
               best_validation=curves["best_validation"], best_step=curves["best_step"],
               validation_windows=len(s_va),
               train_bases_covered=covered_bases(tr_at, take),
               validation_bases_covered=covered_bases(va_at, take),
               windows_dropped_at_block_boundary=len(train_at) - len(tr_at) - len(va_at),
               split="blocks of eight windows, held-back blocks spread over the training chromosomes; a "
                     "training and a validation window never share a base",
               mse_model=float(np.nanmean(mse_model)),
               model_minus_distance=vs_dist[0], model_minus_distance_ci95=[vs_dist[1], vs_dist[2]],
               share_of_draws_better_than_distance=vs_dist[3],
               model_minus_constant=vs_flat[0], model_minus_constant_ci95=[vs_flat[1], vs_flat[2]],
               ranking_at_fixed_distance=float(np.nanmean(per_window)),
               ranking_ci95=[float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
               ranking_per_map={n: float(v) for n, v in zip(stores.names, np.nanmean(rank, 0))},
               ranking_by_separation=bands, ranking_band_edges_bases=edges,
               held_out_window_at=[int(a) for a in he_at],
               ranking_per_window=[float(x) for x in per_window],
               mse_per_window=[float(x) for x in mse_model],
               note="A fresh head on a frozen trunk, so the store is the only difference between two runs. "
                    "The window bounds the separations this run can teach, which is why the reach is "
                    "reported beside the result.")
    out_json.write_text(json.dumps(rec, indent=1))
    print(f"model - distance null {vs_dist[0]:+.4f} [{vs_dist[1]:+.4f}, {vs_dist[2]:+.4f}], "
          f"below it in {vs_dist[3]:.1%} of draws")
    print(f"ranking at a fixed separation {rec['ranking_at_fixed_distance']:.4f} "
          f"[{rec['ranking_ci95'][0]:.4f}, {rec['ranking_ci95'][1]:.4f}]   (0.5 is chance)")


if __name__ == "__main__":
    main(sys.argv[1:])
