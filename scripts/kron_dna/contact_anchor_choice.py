"""Can one window **pick** its partner? One anchor, two real partners the same distance away on either side.

    uv run python scripts/kron_dna/contact_anchor_choice.py CKPT CONTIGS BASES STORES.txt OUT.json [opts]

Scoring a partner that is handed to you and picking one out of candidates are different questions (astra,
652005145), and only the first was measured by ``contact_partner_probe.py``: its ranking compares two pairs
whose anchors differ, so the anchor's own propensity to contact helps it.

**The obvious fixed-anchor test does not work, and a first attempt shipped it.** Replacing the partner with a
decoy from elsewhere leaves nothing to compare against: **a decoy has no measured contact with the anchor**,
so the comparison silently used the decoy's contact with *its own* anchor, and fed the model a distance the
decoy is not at (astra, 652007069).

The sound form uses **two partners that really exist**: for an anchor cell `A` and a separation `d`, the
cells at `A - d` and `A + d`. Both have a measured contact with `A`, both are exactly `d` away, and `A` is on
both sides — so neither distance nor the anchor's own propensity can decide it. **The model must say which
side `A` actually touches more.** 0.5 is chance.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch


def choice_rows(sep_a: np.ndarray, y_a: np.ndarray, pred_a: np.ndarray,
                sep_b: np.ndarray, y_b: np.ndarray, pred_b: np.ndarray,
                anchor_a: np.ndarray, anchor_b: np.ndarray) -> dict:
    """Match one side's pairs against the other's on **(anchor cell, |separation|)**, and score the choice.

    Each side gives, per cell pair: the signed separation, the measured contact, the model's score and which
    anchor cell it belongs to. A row is kept only where the same anchor has a measured partner at the same
    distance on both sides and the two contacts differ. Returns the share the model orders correctly (a tie
    counting a half), the rows kept, and the per-row outcome for an interval.
    """
    key_a = {(int(c), int(abs(s))): k for k, (c, s) in enumerate(zip(anchor_a, sep_a))}
    rows, outcome = [], []
    for k, (c, s) in enumerate(zip(anchor_b, sep_b)):
        j = key_a.get((int(c), int(abs(s))))
        if j is None:
            continue
        if not np.isfinite(y_a[j]) or not np.isfinite(y_b[k]) or y_a[j] == y_b[k]:
            continue
        right = np.sign(pred_a[j] - pred_b[k]) == np.sign(y_a[j] - y_b[k])
        outcome.append(float(right) + 0.5 * float(pred_a[j] == pred_b[k]))
        rows.append((int(c), int(abs(s))))
    return dict(share=float(np.mean(outcome)) if outcome else float("nan"),
                rows=len(outcome), outcome=np.asarray(outcome, dtype=np.float64),
                separation=np.asarray([r[1] for r in rows], dtype=np.int64))


def main(argv: list[str]) -> None:
    ckpt, contigs_path, bases_path = Path(argv[0]), Path(argv[1]), Path(argv[2])
    stores_file, out_json = Path(argv[3]), Path(argv[4])
    o = dict(a.split("=", 1) for a in argv[5:] if "=" in a)
    take = int(o.get("take", 1 << 20))
    train_chroms = o.get("train_chroms", "chr1,chr2,chr3,chr4,chr5").split(",")
    held_chroms = o.get("chroms", "chr8,chr9").split(",")
    n_train, n_held = int(o.get("anchors", 400)), int(o.get("held_anchors", 200))
    k, penalty, seed = int(o.get("k", 24)), float(o.get("penalty", 10.0)), int(o.get("seed", 0))
    track = int(o.get("track", 0))

    here = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(here / "src"))
    sys.path.insert(0, str(here / "scripts" / "kron_dna"))
    from kron_dna import genome as G                                             # noqa: E402
    from kron_dna.contacts import ContactStores, pool_cells                      # noqa: E402
    import contact_null as CN                                                    # noqa: E402
    import contact_partner_probe as PP                                           # noqa: E402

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
    unit = 2 ** model.config.n_down
    print(f"{len(stores.names)} maps at {stores.cell:,}-base cells; one map scored: {stores.names[track]}")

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
        """One side's rows: the anchor cell index, the signed separation, the measured contact, and the two
        states, for every cell pair the store has between the two windows."""
        s_other = states_at(at_other)
        if s_other is None:
            return None
        got = stores.pair(at_anchor, at_other, take, unit)
        if got is None:
            return None
        target, separation = got[2][:, :, track], got[3]
        n_a = min(target.shape[0], s_anchor.shape[0])
        n_b = min(target.shape[1], s_other.shape[0])
        ok = ~np.isnan(target[:n_a, :n_b])
        if not ok.any():
            return None
        i, j = np.indices((n_a, n_b))
        return dict(anchor=i[ok], sep=separation[:n_a, :n_b][ok],
                    y=np.log1p(np.clip(target[:n_a, :n_b][ok].astype(np.float64), 0.0, None)),
                    xa=s_anchor[i[ok]], xb=s_other[j[ok]])

    def gather(chroms: list[str], count: int, rseed: int) -> list[dict]:
        """Per anchor window: the rows of the partner window before it and of the one after, at one step."""
        rng = np.random.default_rng(rseed)
        out = []
        for a in CN.windows_on(contigs, chroms, take, count, rseed):
            s_anchor = states_at(a)
            if s_anchor is None:
                continue
            step = int(rng.integers(1, stores.diagonals)) * stores.cell
            if a - step < 0:
                continue
            left, right = side(a, a - step, s_anchor), side(a, a + step, s_anchor)
            if left is None or right is None:
                continue
            out.append(dict(anchor_at=a, left=left, right=right))
        return out

    t0 = time.time()
    train, held = gather(train_chroms, n_train, seed + 1), gather(held_chroms, n_held, seed)
    print(f"{len(train)} training and {len(held)} held-out anchors in {time.time() - t0:.0f} s")
    if not train or not held:
        raise SystemExit("no anchor with a partner on both sides: check the step against the genome's ends")

    def stack(rows: list[dict], part: str) -> dict:
        return {f: np.concatenate([r[part][f] for r in rows]) for f in ("anchor", "sep", "y", "xa", "xb")}

    tr = {f: np.concatenate([stack(train, "left")[f], stack(train, "right")[f]])
          for f in ("anchor", "sep", "y", "xa", "xb")}
    mean, basis = PP.reduce_to(np.concatenate([tr["xa"], tr["xb"]]), k)
    bands, reach = int(o.get("bands", 8)), int(stores.diagonals)

    def additive(x_a: np.ndarray, x_b: np.ndarray, sep: np.ndarray) -> np.ndarray:
        ua, ub = (x_a - mean) @ basis, (x_b - mean) @ basis
        return np.concatenate([ua, ub, PP.distance_features(np.abs(sep), bands, reach)], 1)

    def features(x_a: np.ndarray, x_b: np.ndarray, sep: np.ndarray) -> np.ndarray:
        ua, ub = (x_a - mean) @ basis, (x_b - mean) @ basis
        return np.concatenate([additive(x_a, x_b, sep), PP.symmetric_products(ua, ub)], 1)

    # The additive model on these same choices is the control astra asked for (652043757). Holding the
    # anchor fixed removes *its* propensity to contact, but the two candidates can still differ in their
    # own: with A and the distance identical on both sides, an additive model's choice is exactly "which
    # candidate is the stickier place". What the interaction adds over it, paired on the same choices, is
    # what knowing which anchor goes with which partner is worth. Subtracting scores from two different
    # tests cannot answer that.
    w = PP.ridge(features(tr["xa"], tr["xb"], tr["sep"]), tr["y"], penalty)
    w_add = PP.ridge(additive(tr["xa"], tr["xb"], tr["sep"]), tr["y"], penalty)

    outcome, out_add, separation, anchor_of = [], [], [], []
    for n, r in enumerate(held):
        L, R = r["left"], r["right"]
        pa = PP.apply_ridge(w, features(L["xa"], L["xb"], L["sep"]))
        pb = PP.apply_ridge(w, features(R["xa"], R["xb"], R["sep"]))
        aa = PP.apply_ridge(w_add, additive(L["xa"], L["xb"], L["sep"]))
        ab = PP.apply_ridge(w_add, additive(R["xa"], R["xb"], R["sep"]))
        got = choice_rows(L["sep"], L["y"], pa, R["sep"], R["y"], pb, L["anchor"], R["anchor"])
        add = choice_rows(L["sep"], L["y"], aa, R["sep"], R["y"], ab, L["anchor"], R["anchor"])
        # the matching depends only on the anchor, the distance and the measured contacts, so both models
        # are scored on the same choices in the same order and the difference below is paired
        if got["rows"] and add["rows"] == got["rows"]:
            outcome.append(got["outcome"])
            out_add.append(add["outcome"])
            separation.append(got["separation"])
            anchor_of.append(np.full(got["rows"], n, dtype=np.int64))
    if not outcome:
        raise SystemExit("no anchor had a measured partner at the same distance on both sides")
    outcome = np.concatenate(outcome)
    out_add = np.concatenate(out_add)
    separation = np.concatenate(separation)
    anchor_of = np.concatenate(anchor_of)
    overall, lo, hi = PP.by_window_pair(outcome, anchor_of, seed=seed)
    add_m, add_lo, add_hi = PP.by_window_pair(out_add, anchor_of, seed=seed)
    gain, g_lo, g_hi = PP.by_window_pair(outcome - out_add, anchor_of, seed=seed)
    print(f"pick the partner, every separation: {overall:.4f} [{lo:.4f}, {hi:.4f}] over {len(outcome):,} "
          f"choices from {len(np.unique(anchor_of))} anchors   (0.5 is chance)")
    print(f"  additive control on the same choices: {add_m:.4f} [{add_lo:.4f}, {add_hi:.4f}]")
    print(f"  **paired gain of the interaction: {gain:+.4f} [{g_lo:+.4f}, {g_hi:+.4f}]**")

    rows = []
    for a_lo, a_hi in ((1, 10), (10, 20), (20, 50), (50, 100), (100, reach)):
        m = (separation >= a_lo) & (separation < a_hi)
        if m.sum() < 50:
            continue
        mean_b, l, h = PP.by_window_pair(outcome[m], anchor_of[m], seed=seed)
        # the gain in this band on its own: a pooled interval over everything past 1 Mb does not license a
        # claim about the 20 Mb endpoint (astra, 652075798)
        add_b, al, ah = PP.by_window_pair(out_add[m], anchor_of[m], seed=seed)
        g_b, gl, gh = PP.by_window_pair((outcome - out_add)[m], anchor_of[m], seed=seed)
        rows.append(dict(first_cells=a_lo, last_cells=a_hi - 1, first_bases=a_lo * stores.cell,
                         last_bases=(a_hi - 1) * stores.cell, choices=int(m.sum()),
                         share=mean_b, ci95=[l, h], additive_share=add_b, additive_ci95=[al, ah],
                         paired_gain=g_b, paired_gain_ci95=[gl, gh]))
        print(f"  {a_lo * stores.cell / 1e6:6.2f}-{(a_hi - 1) * stores.cell / 1e6:6.2f} Mb: "
              f"{mean_b:.4f} [{l:.4f}, {h:.4f}] vs additive {add_b:.4f}; "
              f"gain {g_b:+.4f} [{gl:+.4f}, {gh:+.4f}] over {int(m.sum()):,} choices")

    beyond = separation * stores.cell > 1_000_000
    b_mean, b_lo, b_hi = (PP.by_window_pair(outcome[beyond], anchor_of[beyond], seed=seed)
                          if beyond.sum() >= 50 else (float("nan"),) * 3)
    out_json.write_text(json.dumps(dict(
        checkpoint=ckpt.name, stores=stores_file.name, map=stores.names[track], cell=stores.cell,
        anchors_held_out=int(len(np.unique(anchor_of))), choices=int(len(outcome)),
        share=overall, ci95=[lo, hi], share_beyond_1mb=b_mean, ci95_beyond_1mb=[b_lo, b_hi],
        additive_share=add_m, additive_ci95=[add_lo, add_hi],
        paired_gain_of_interaction=gain, paired_gain_ci95=[g_lo, g_hi],
        additive_share_beyond_1mb=(PP.by_window_pair(out_add[beyond], anchor_of[beyond], seed=seed)[0]
                                   if beyond.sum() >= 50 else float("nan")),
        paired_gain_beyond_1mb=(PP.by_window_pair((outcome - out_add)[beyond], anchor_of[beyond],
                                                  seed=seed)
                                if beyond.sum() >= 50 else (float("nan"),) * 3),
        choices_beyond_1mb=int(beyond.sum()), by_separation=rows,
        per_choice=dict(outcome_interaction=[float(x) for x in outcome],
                        outcome_additive=[float(x) for x in out_add],
                        separation_cells=[int(x) for x in separation],
                        anchor=[int(x) for x in anchor_of]),
        note="One anchor, its two real partners at the same distance on either side, each with its own "
             "measured contact. The anchor is on both sides and the distance is identical, so neither the "
             "anchor's propensity nor distance can decide it. Intervals resample anchors."), indent=1))
    print(f"past 1 Mb: {b_mean:.4f} [{b_lo:.4f}, {b_hi:.4f}] over {int(beyond.sum()):,} choices")
    if beyond.sum() >= 50:
        ag = PP.by_window_pair(out_add[beyond], anchor_of[beyond], seed=seed)
        pg = PP.by_window_pair((outcome - out_add)[beyond], anchor_of[beyond], seed=seed)
        print(f"past 1 Mb, additive control: {ag[0]:.4f} [{ag[1]:.4f}, {ag[2]:.4f}]")
        print(f"past 1 Mb, **paired gain: {pg[0]:+.4f} [{pg[1]:+.4f}, {pg[2]:+.4f}]**")


if __name__ == "__main__":
    main(sys.argv[1:])
