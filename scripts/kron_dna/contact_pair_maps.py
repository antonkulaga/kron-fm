"""Does the head read biology, or the genome? The two-map disagreement test.

    uv run python scripts/kron_dna/contact_pair_maps.py CKPT HEAD.pt CONTIGS BASES STORES.txt OUT.json [opts]

Every contact result in this thread has carried the same caveat: **agreement between contact maps is not
proof of biology.** Shared mappability and copy-number artifacts agree too, and both are sequence-linked, so
a model can score well on them. Scoring a second map does not answer it — mappability is a property of the
genome and every map shares it.

What does answer it: **the choices where two maps disagree.** For an anchor cell `A` and a separation `d`,
take the partners at `A - d` and `A + d`, and keep only the choices where map X says one side is the closer
contact and map Y says the other. On those choices:

- a predictor that reads only the **genome** — mappability, copy number, distance, anything shared by both
  maps — must give the **same** answer for both, so it is right on at most one of them. Averaged over the
  two maps it scores **exactly 0.5**, whatever it knows;
- a predictor that reads **which map it is being asked about** can be right on both.

So 0.5 is the null for any map-blind predictor, by construction and not by assumption, and it is the same
shape of argument as the anchor-choice test itself: build the comparison so the thing you want to rule out
cannot win.

The head emits all of the store's maps from one forward pass, so both answers come from one pass over the
genome and the test costs no more than scoring one map.

**What a pass does and does not license.** Above 0.5 says the head's answer depends on which map it is asked
for, which no mappability artifact can do. It does *not* say the head is right about biology, and it says
nothing about the choices where the maps agree — which are most of them, and where a genome-only predictor
can still score well.

**And a failure licenses even less.** Two maps flip most easily where their two values are nearly equal, so
the disagreeing set is biased towards near-ties, where each map's own answer is measurement noise and a head
that read biology perfectly would still score about 0.5. ``min_gap`` requires a real difference in *both*
maps, which limits that but does not remove it. So **above 0.5 is evidence; at 0.5 is not a verdict.**
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch


def disagreeing(y_a_x: np.ndarray, y_b_x: np.ndarray, y_a_y: np.ndarray, y_b_y: np.ndarray,
                min_gap: float = 0.0) -> np.ndarray:
    """Which rows two maps disagree about: map X says the left partner is the closer contact and map Y says
    the right one, or the other way round. Rows where either map ties, or either value is missing, are out —
    a tie is not a disagreement and cannot be scored.

    ``min_gap``: each map's two values must differ by at least this much, in log1p units. **Without it the
    test has a selection problem that would make a null result meaningless.** Two maps flip most easily where
    their two values are nearly equal, so an unfiltered disagreeing set is dominated by near-ties, where the
    "truth" on each side is measurement noise. A head that reads biology perfectly would score about 0.5 on
    noise. So at ``min_gap = 0`` a score above 0.5 is still evidence, but a score *at* 0.5 convicts nobody.
    Requiring a real gap in **both** maps keeps the disagreements that are differences rather than wobble."""
    dx, dy = np.sign(y_a_x - y_b_x), np.sign(y_a_y - y_b_y)
    ok = np.isfinite(y_a_x) & np.isfinite(y_b_x) & np.isfinite(y_a_y) & np.isfinite(y_b_y)
    if min_gap > 0:
        ok = ok & (np.abs(y_a_x - y_b_x) >= min_gap) & (np.abs(y_a_y - y_b_y) >= min_gap)
    return ok & (dx != 0) & (dy != 0) & (dx != dy)


def map_outcomes(y_a: np.ndarray, y_b: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    """Per row, 1.0 where the prediction orders the two partners as this map measures them, 0.0 where it
    orders them the other way, 0.5 where the prediction ties."""
    right = np.sign(p_a - p_b) == np.sign(y_a - y_b)
    return np.where(p_a == p_b, 0.5, right.astype(np.float64))


def both_maps(out_x: np.ndarray, out_y: np.ndarray) -> np.ndarray:
    """The score of one choice: the mean of being right on map X and on map Y. A predictor whose answer does
    not depend on the map gives the same ordering to both, and on a disagreeing choice that is right on
    exactly one of them — so it scores exactly 0.5 here, every time, whatever else it knows."""
    return (out_x + out_y) / 2.0


def main(argv: list[str]) -> None:
    ckpt, head_path, contigs_path = Path(argv[0]), Path(argv[1]), Path(argv[2])
    bases_path, stores_file, out_json = Path(argv[3]), Path(argv[4]), Path(argv[5])
    o = dict(a.split("=", 1) for a in argv[6:] if "=" in a)
    take = int(o.get("take", 1 << 20))
    held_chroms = o.get("chroms", "chr8,chr9").split(",")
    n_held = int(o.get("held_anchors", 200))
    seed = int(o.get("seed", 0))
    track_x, track_y = int(o.get("track_x", 0)), int(o.get("track_y", 4))
    min_gap = float(o.get("min_gap", 0.1))     # both maps must really differ, not wobble (see disagreeing)

    here = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(here / "src"))
    sys.path.insert(0, str(here / "scripts" / "kron_dna"))
    from kron_dna import genome as G                                             # noqa: E402
    from kron_dna.contacts import ContactPairHead, ContactStores, pool_cells     # noqa: E402
    import contact_null as CN                                                    # noqa: E402
    import contact_partner_probe as PP                                           # noqa: E402
    import contact_pair_score as PS                                              # noqa: E402

    contigs = pl.read_parquet(contigs_path)
    bases = np.memmap(bases_path, dtype=np.uint8, mode="r")
    stores = ContactStores([Path(l.strip()) for l in open(stores_file) if l.strip()], contigs)
    state = torch.load(ckpt, map_location="cpu")
    model = G.KronGenome(G.KronGenomeConfig(**state["config"]))
    model.load_state_dict(state["model"])
    device = torch.device(o.get("device", "cuda"))
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    hs = torch.load(head_path, map_location="cpu")
    head = ContactPairHead(**hs["config"])
    head.load_state_dict(hs["model"])
    head.eval().to(device)
    for p in head.parameters():
        p.requires_grad_(False)
    unit = 2 ** model.config.n_down
    print(f"{len(stores.names)} maps at {stores.cell:,}-base cells; the two compared: "
          f"X = {stores.names[track_x]}, Y = {stores.names[track_y]}; a disagreement counts when both "
          f"maps differ by at least {min_gap:g} in log1p units")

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

    def side(at_anchor: int, at_other: int, s_anchor: np.ndarray):
        """One side's rows for both maps at once: the head emits every map from one forward pass."""
        s_other = states_at(at_other)
        if s_other is None:
            return None
        got = stores.pair(at_anchor, at_other, take, unit)
        if got is None:
            return None
        target, separation = got[2], got[3]
        n_a = min(target.shape[0], s_anchor.shape[0])
        n_b = min(target.shape[1], s_other.shape[0])
        sep = separation[:n_a, :n_b]
        pred = PS.head_scores(head, s_anchor[:n_a], s_other[:n_b], sep, track_x, device)
        pred_y = PS.head_scores(head, s_anchor[:n_a], s_other[:n_b], sep, track_y, device)
        i, j = np.indices((n_a, n_b))
        keep = np.ones((n_a, n_b), dtype=bool)                 # every cell pair; the two maps' NaNs differ
        tx = target[:n_a, :n_b, track_x].astype(np.float64)
        ty = target[:n_a, :n_b, track_y].astype(np.float64)
        log1p = lambda v: np.where(np.isnan(v), np.nan, np.log1p(np.clip(v, 0.0, None)))   # noqa: E731
        return dict(anchor=i[keep], sep=sep[keep], y_x=log1p(tx)[keep], y_y=log1p(ty)[keep],
                    p_x=pred[keep].astype(np.float64), p_y=pred_y[keep].astype(np.float64))

    rng = np.random.default_rng(seed)
    t0 = time.time()
    rows: list = []
    for a in CN.windows_on(contigs, held_chroms, take, n_held, seed):
        s_anchor = states_at(a)
        if s_anchor is None:
            continue
        step = int(rng.integers(1, stores.diagonals)) * stores.cell
        if a - step < 0:
            continue
        left, right = side(a, a - step, s_anchor), side(a, a + step, s_anchor)
        if left is None or right is None:
            continue
        rows.append((a, left, right))
    print(f"{len(rows)} held-out anchors in {time.time() - t0:.0f} s", flush=True)
    if not rows:
        raise SystemExit("no anchor with a partner on both sides")

    score, sep_keep, anchor_of, agree_score, cell_at = [], [], [], [], []
    for n, (_at, L, R) in enumerate(rows):
        key = {(int(c), int(abs(s))): k for k, (c, s) in enumerate(zip(L["anchor"], L["sep"]))}
        idx_l, idx_r = [], []
        for k, (c, s) in enumerate(zip(R["anchor"], R["sep"])):
            j = key.get((int(c), int(abs(s))))
            if j is not None:
                idx_l.append(j)
                idx_r.append(k)
        if not idx_l:
            continue
        il, ir = np.asarray(idx_l), np.asarray(idx_r)
        ya_x, yb_x = L["y_x"][il], R["y_x"][ir]
        ya_y, yb_y = L["y_y"][il], R["y_y"][ir]
        out_x = map_outcomes(ya_x, yb_x, L["p_x"][il], R["p_x"][ir])
        out_y = map_outcomes(ya_y, yb_y, L["p_y"][il], R["p_y"][ir])
        d = disagreeing(ya_x, yb_x, ya_y, yb_y, min_gap)
        if d.any():
            score.append(both_maps(out_x[d], out_y[d]))
            sep_keep.append(np.abs(L["sep"][il][d]).astype(np.int64))
            anchor_of.append(np.full(int(d.sum()), n, dtype=np.int64))
            # where the anchor CELL is, not just where its window starts: with this and the separation the
            # two candidate cells are anchor_cell_at -/+ sep * cell, so a filter on copy-number calls is
            # arithmetic on the result file instead of another rescore (astra, 652243089)
            cell_at.append(_at + L["anchor"][il][d].astype(np.int64) * stores.cell)
        same = (np.sign(ya_x - yb_x) == np.sign(ya_y - yb_y)) & np.isfinite(ya_x) & np.isfinite(yb_x) \
            & np.isfinite(ya_y) & np.isfinite(yb_y) & (np.sign(ya_x - yb_x) != 0)
        if same.any():
            agree_score.append(both_maps(out_x[same], out_y[same]))
    if not score:
        raise SystemExit("the two maps never disagreed on a scorable choice")
    score = np.concatenate(score)
    sep_keep, anchor_of = np.concatenate(sep_keep), np.concatenate(anchor_of)
    cell_at = np.concatenate(cell_at)
    agree = np.concatenate(agree_score) if agree_score else np.zeros(0)

    overall, lo, hi = PP.by_window_pair(score, anchor_of, seed=seed)
    print(f"where the two maps disagree: {overall:.4f} [{lo:.4f}, {hi:.4f}] over {len(score):,} choices from "
          f"{len(np.unique(anchor_of))} anchors   (0.5 is what ANY map-blind predictor scores)")
    print(f"where they agree, for context only: {agree.mean():.4f} over {len(agree):,} choices")
    bands = []
    for a_lo, a_hi in ((1, 10), (10, 20), (20, 50), (50, 100), (100, int(stores.diagonals))):
        m = (sep_keep >= a_lo) & (sep_keep < a_hi)
        if m.sum() < 50:
            continue
        v, l, h = PP.by_window_pair(score[m], anchor_of[m], seed=seed)
        bands.append(dict(first_bases=a_lo * stores.cell, last_bases=(a_hi - 1) * stores.cell,
                          choices=int(m.sum()), score=v, ci95=[l, h]))
        print(f"  {a_lo * stores.cell / 1e6:6.2f}-{(a_hi - 1) * stores.cell / 1e6:6.2f} Mb: {v:.4f} "
              f"[{l:.4f}, {h:.4f}] over {int(m.sum()):,}")
    out_json.write_text(json.dumps(dict(
        checkpoint=ckpt.name, head=head_path.name, map_x=stores.names[track_x], map_y=stores.names[track_y],
        cell=stores.cell, anchors=int(len(np.unique(anchor_of))), choices=int(len(score)),
        score=overall, ci95=[lo, hi], null=0.5, min_gap=min_gap, agreeing_choices=int(len(agree)),
        score_where_they_agree=float(agree.mean()) if len(agree) else float("nan"), by_separation=bands,
        # the anchor's index AND where it is: without the base offset a result cannot be re-sliced by
        # chromosome or by region, which is half of what keeping the rows is for (caught 19 Dec, when the
        # copy-neutral subset turned out to be "chr8 only" and the finished runs could not answer it)
        per_choice=dict(score=[float(x) for x in score], separation_cells=[int(x) for x in sep_keep],
                        anchor=[int(x) for x in anchor_of],
                        anchor_at=[int(rows[int(x)][0]) for x in anchor_of],
                        anchor_cell_at=[int(x) for x in cell_at]),
        note="Choices where the two maps disagree about which of an anchor's two equidistant partners it "
             "touches more. A predictor whose answer does not depend on which map it is asked about gives "
             "both maps the same ordering, so on a disagreeing choice it is right on exactly one: it scores "
             "0.5 by construction, whatever it knows about mappability, copy number or distance. Above 0.5 "
             "means the head's answer depends on the map. It does not mean the head is right about biology, "
             "and it says nothing about the choices where the maps agree. A score AT 0.5 convicts "
             "nobody: two maps flip most easily where their values are nearly equal, so a disagreement set "
             "is biased towards near-ties where each map's own answer is noise, which min_gap limits but "
             "does not remove."), indent=1))
    print(f"wrote {out_json}")


if __name__ == "__main__":
    main(sys.argv[1:])
