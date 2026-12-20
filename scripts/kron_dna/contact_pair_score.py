"""Does a **trained** cross-window head pick the partner? The anchor-choice test, read by the head itself.

    uv run python scripts/kron_dna/contact_pair_score.py CKPT HEAD.pt CONTIGS BASES STORES.txt OUT.json [opts]

The fourth piece of the paired loader. ``contact_anchor_choice.py`` measured what the **representation**
carries, with a ridge on pooled states standing in for a model; this scores the thing itself, on the same
test, against the same control, so the two numbers are comparable.

**The bar is measured, not chance** (results/contact-anchor-choice.md, the same trunk): **65.49%**, with
**+9.46 points** over the additive control, pooled past 1 Mb. A head that lands under the ridge has not
earned the loader.

Three things make the test sound, and all three are kept here:

- **Two partners that really exist.** For an anchor cell ``A`` and a separation ``d``, the cells at ``A - d``
  and ``A + d``: both have a measured contact with ``A``, both are exactly ``d`` away, and ``A`` is on both
  sides, so neither distance nor the anchor's own propensity can decide it. A decoy has no measured contact
  with the anchor, which is what sank the first attempt (astra, 652007069).
- **The additive control is fitted on the same training anchors** and scored on the same choices, so the gain
  is paired. With the anchor and the distance identical on both sides, an additive model's answer is exactly
  "which candidate is the stickier place"; what the head adds over it is what knowing *which* anchor goes
  with *which* partner is worth.
- **Every band's gain on its own**, and the per-choice rows in the result file, so a different pooling costs
  no second run on a card.

The head cannot cheat by order: its pair term is ``l_a x r_b + l_b x r_a`` and it reads ``|separation|``, so
its score for a pair is the same whichever window is called the anchor (tested).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch


def head_scores(head, x_a: np.ndarray, x_b: np.ndarray, sep: np.ndarray, track: int = 0,
                device: torch.device | None = None) -> np.ndarray:
    """The head's score for every cell pair between two windows, ``[C_a, C_b]``.

    ``x_a``, ``x_b``: the pooled cell states of the two windows (``[C, d_model]`` each); ``sep``: the signed
    separation in cells, ``[C_a, C_b]``. The states are handed back as a core with one bin per cell, which
    ``pool_cells`` averages to themselves, so this is the same arithmetic the head saw in training."""
    dev = device or next(head.parameters()).device
    a = torch.from_numpy(np.ascontiguousarray(x_a)).float().unsqueeze(0).to(dev)
    b = torch.from_numpy(np.ascontiguousarray(x_b)).float().unsqueeze(0).to(dev)
    ca = torch.arange(a.shape[1], device=dev).unsqueeze(0)
    cb = torch.arange(b.shape[1], device=dev).unsqueeze(0)
    s = torch.from_numpy(np.ascontiguousarray(sep)).long().unsqueeze(0).to(dev)
    with torch.no_grad():
        out = head(a, ca, b, cb, s, a.shape[1], b.shape[1])
    return out[0, :, :, track].float().cpu().numpy()


def against_bar(value: float, lo: float, hi: float, bar: float, name: str) -> str:
    """How a measurement stands against a bar, **read off the interval and not the point estimate**.

    The first run of this script printed "not cleared" because 0.5947 is below 0.6549, from 33 anchors whose
    interval was [0.5308, 0.6605] — which contains the bar. That line invites exactly the reading the interval
    exists to prevent: a point below a bar is not evidence of being below it."""
    if lo > bar:
        return f"{name} {value:.4f} [{lo:.4f}, {hi:.4f}] clears the bar {bar:.4f}: the interval is above it"
    if hi < bar:
        return f"{name} {value:.4f} [{lo:.4f}, {hi:.4f}] is below the bar {bar:.4f}: the interval is below it"
    return (f"{name} {value:.4f} [{lo:.4f}, {hi:.4f}] does not settle the bar {bar:.4f}: the interval contains "
            f"it, so this run says neither that it clears nor that it misses")


def rows_of(target: np.ndarray, separation: np.ndarray, pred: np.ndarray) -> dict:
    """One side's rows for :func:`contact_anchor_choice.choice_rows`: the anchor cell, the signed separation,
    the measured contact as ``log1p(max(observed/expected, 0))`` and the head's score, for every cell pair the
    store measures. Pairs the store leaves NaN are dropped, which is what makes a choice two-sided."""
    n_a, n_b = min(target.shape[0], pred.shape[0]), min(target.shape[1], pred.shape[1])
    t = target[:n_a, :n_b]
    ok = ~np.isnan(t)
    i, j = np.indices((n_a, n_b))
    return dict(anchor=i[ok], sep=separation[:n_a, :n_b][ok],
                y=np.log1p(np.clip(t[ok].astype(np.float64), 0.0, None)),
                pred=pred[:n_a, :n_b][ok].astype(np.float64))


def main(argv: list[str]) -> None:
    ckpt, head_path, contigs_path = Path(argv[0]), Path(argv[1]), Path(argv[2])
    bases_path, stores_file, out_json = Path(argv[3]), Path(argv[4]), Path(argv[5])
    o = dict(a.split("=", 1) for a in argv[6:] if "=" in a)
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
    from kron_dna.contacts import ContactPairHead, ContactStores, pool_cells     # noqa: E402
    import contact_null as CN                                                    # noqa: E402
    import contact_partner_probe as PP                                           # noqa: E402
    import contact_anchor_choice as AC                                           # noqa: E402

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
    if hs["config"]["reach"] != stores.diagonals:
        raise SystemExit(f"the head was trained for {hs['config']['reach']} diagonals and these maps have "
                         f"{stores.diagonals}: it would read a distance it never saw")
    unit = 2 ** model.config.n_down
    print(f"{len(stores.names)} maps at {stores.cell:,}-base cells; one map scored: {stores.names[track]}; "
          f"head width {hs['config']['width']}, reach {hs['config']['reach']} cells")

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
        """One side's rows: the head's score beside the measured contact, and the two windows' states, which
        the additive control needs."""
        s_other = states_at(at_other)
        if s_other is None:
            return None
        got = stores.pair(at_anchor, at_other, take, unit)
        if got is None:
            return None
        target, separation = got[2][:, :, track], got[3]
        n_a = min(target.shape[0], s_anchor.shape[0])
        n_b = min(target.shape[1], s_other.shape[0])
        if not (~np.isnan(target[:n_a, :n_b])).any():
            return None
        pred = head_scores(head, s_anchor[:n_a], s_other[:n_b], separation[:n_a, :n_b], track, device)
        r = rows_of(target[:n_a, :n_b], separation[:n_a, :n_b], pred)
        i, j = np.indices((n_a, n_b))
        ok = ~np.isnan(target[:n_a, :n_b])
        r["xa"], r["xb"] = s_anchor[i[ok]], s_other[j[ok]]
        return r

    def gather(chroms: list[str], count: int, rseed: int) -> list[dict]:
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

    # the control the bar was set against, fitted on the training anchors exactly as contact_anchor_choice
    # fits it: the head's gain is only meaningful against the same control, on the same choices
    def stack(rows: list[dict], part: str) -> dict:
        return {f: np.concatenate([r[part][f] for r in rows]) for f in ("anchor", "sep", "y", "xa", "xb")}

    tr = {f: np.concatenate([stack(train, "left")[f], stack(train, "right")[f]])
          for f in ("anchor", "sep", "y", "xa", "xb")}
    mean, basis = PP.reduce_to(np.concatenate([tr["xa"], tr["xb"]]), k)
    bands, reach = int(o.get("bands", 8)), int(stores.diagonals)

    def additive(x_a: np.ndarray, x_b: np.ndarray, sep: np.ndarray) -> np.ndarray:
        ua, ub = (x_a - mean) @ basis, (x_b - mean) @ basis
        return np.concatenate([ua, ub, PP.distance_features(np.abs(sep), bands, reach)], 1)

    w_add = PP.ridge(additive(tr["xa"], tr["xb"], tr["sep"]), tr["y"], penalty)

    outcome, out_add, separation, anchor_of = [], [], [], []
    for n, r in enumerate(held):
        L, R = r["left"], r["right"]
        aa = PP.apply_ridge(w_add, additive(L["xa"], L["xb"], L["sep"]))
        ab = PP.apply_ridge(w_add, additive(R["xa"], R["xb"], R["sep"]))
        got = AC.choice_rows(L["sep"], L["y"], L["pred"], R["sep"], R["y"], R["pred"], L["anchor"], R["anchor"])
        add = AC.choice_rows(L["sep"], L["y"], aa, R["sep"], R["y"], ab, L["anchor"], R["anchor"])
        if got["rows"] and add["rows"] == got["rows"]:
            outcome.append(got["outcome"])
            out_add.append(add["outcome"])
            separation.append(got["separation"])
            anchor_of.append(np.full(got["rows"], n, dtype=np.int64))
    if not outcome:
        raise SystemExit("no anchor had a measured partner at the same distance on both sides")
    outcome, out_add = np.concatenate(outcome), np.concatenate(out_add)
    separation, anchor_of = np.concatenate(separation), np.concatenate(anchor_of)

    overall, lo, hi = PP.by_window_pair(outcome, anchor_of, seed=seed)
    add_m, add_lo, add_hi = PP.by_window_pair(out_add, anchor_of, seed=seed)
    gain, g_lo, g_hi = PP.by_window_pair(outcome - out_add, anchor_of, seed=seed)
    print(f"the trained head picks the partner, every separation: {overall:.4f} [{lo:.4f}, {hi:.4f}] over "
          f"{len(outcome):,} choices from {len(np.unique(anchor_of))} anchors   (0.5 is chance)")
    print(f"  additive control on the same choices: {add_m:.4f} [{add_lo:.4f}, {add_hi:.4f}]")
    print(f"  **paired gain of the head: {gain:+.4f} [{g_lo:+.4f}, {g_hi:+.4f}]**")

    rows = []
    for a_lo, a_hi in ((1, 10), (10, 20), (20, 50), (50, 100), (100, reach)):
        m = (separation >= a_lo) & (separation < a_hi)
        if m.sum() < 50:
            continue
        mean_b, l, h = PP.by_window_pair(outcome[m], anchor_of[m], seed=seed)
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
    enough = beyond.sum() >= 50
    b_mean, b_lo, b_hi = PP.by_window_pair(outcome[beyond], anchor_of[beyond], seed=seed) if enough \
        else (float("nan"),) * 3
    b_add = PP.by_window_pair(out_add[beyond], anchor_of[beyond], seed=seed) if enough else (float("nan"),) * 3
    b_gain = PP.by_window_pair((outcome - out_add)[beyond], anchor_of[beyond], seed=seed) if enough \
        else (float("nan"),) * 3
    out_json.write_text(json.dumps(dict(
        checkpoint=ckpt.name, head=head_path.name, stores=stores_file.name, map=stores.names[track],
        cell=stores.cell, head_config=hs["config"],
        anchors_held_out=int(len(np.unique(anchor_of))), choices=int(len(outcome)),
        share=overall, ci95=[lo, hi], share_beyond_1mb=b_mean, ci95_beyond_1mb=[b_lo, b_hi],
        additive_share=add_m, additive_ci95=[add_lo, add_hi],
        paired_gain_of_head=gain, paired_gain_ci95=[g_lo, g_hi],
        additive_share_beyond_1mb=b_add[0], paired_gain_beyond_1mb=list(b_gain),
        choices_beyond_1mb=int(beyond.sum()), by_separation=rows,
        bar=dict(share_beyond_1mb=0.6549, paired_gain_beyond_1mb=0.0946,
                 source="results/contact-anchor-choice.md: a ridge on the same trunk's pooled states"),
        # the anchor's base offset beside its index, so a result can be re-sliced by chromosome later
        per_choice=dict(anchor_at=[int(held[int(x)]["anchor_at"]) for x in anchor_of],
                        outcome_head=[float(x) for x in outcome],
                        outcome_additive=[float(x) for x in out_add],
                        separation_cells=[int(x) for x in separation],
                        anchor=[int(x) for x in anchor_of]),
        note="The trained cross-window head on the anchor-choice test: one anchor, its two real partners at "
             "the same distance on either side, each with its own measured contact. The head's score is "
             "symmetric in the two windows and reads |separation|, so neither order nor distance can decide "
             "it. The additive control is refitted here on this run's training anchors. Intervals resample "
             "anchors."), indent=1))
    print(f"past 1 Mb: {b_mean:.4f} [{b_lo:.4f}, {b_hi:.4f}] over {int(beyond.sum()):,} choices")
    if enough:
        print(f"past 1 Mb, additive control: {b_add[0]:.4f} [{b_add[1]:.4f}, {b_add[2]:.4f}]")
        print(f"past 1 Mb, **paired gain: {b_gain[0]:+.4f} [{b_gain[1]:+.4f}, {b_gain[2]:+.4f}]**")
        print("against the ridge on the same trunk (results/contact-anchor-choice.md):")
        print("  " + against_bar(b_mean, b_lo, b_hi, 0.6549, "accuracy past 1 Mb"))
        print("  " + against_bar(b_gain[0], b_gain[1], b_gain[2], 0.0946, "paired gain past 1 Mb"))


if __name__ == "__main__":
    main(sys.argv[1:])
