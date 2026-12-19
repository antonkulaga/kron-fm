"""Which enhancer-gene split can tell two predictors apart, and which cannot.

    uv run python scripts/kron_dna/enhancer_gene_power.py PAIRS.parquet OUT.json [held=HELD.parquet]
        [target=0.022] [draws=2000]

On the held-out `pair_test` split, the ABC share form scores 0.402 against distance alone at 0.380, and the
paired interval on that difference is [-0.073, +0.116]: **the split cannot resolve a difference of the size
it is being used to report.** A benchmark that cannot separate 0.38 from 0.40 cannot judge a model trained
against it either, so the next thing to build is not a model but a split with the power to decide.

For each candidate split this reports the pairs and positives it holds, the AUPRC of each predictor, and the
paired bootstrap interval on one named comparison -- the same resampled pairs scoring both sides. The column
that decides is **half-width against the target difference**: a split whose half-width exceeds the difference
we care about cannot report that difference, whatever point estimate it gives.

The splits are the ones the table itself carries (its `split` column, a held-out-chromosome file beside it)
and one held-out cell type per cell type with enough positives, which is a harder and more honest split than
a random one: the model never sees that cell type's pairs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

PREDICTORS = ("score_distance", "score_access", "score_abc", "score_abc_share")


def average_precision(score: np.ndarray, label: np.ndarray) -> float:
    """Average precision with tied scores counted together, as ``diag/abc_baseline.ap`` computes it; NaN with no
    positive, so an empty or all-negative split is never reported as a score."""
    label = np.asarray(label).astype(bool)
    if label.sum() == 0 or label.size == 0:
        return float("nan")
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    s, y = np.asarray(score, dtype=np.float64)[order], label[order]
    tp = np.cumsum(y)
    last = np.r_[s[1:] != s[:-1], True]                       # the last row of each group of tied scores
    precision = tp / np.arange(1, len(y) + 1)
    gained = np.diff(np.r_[0, tp])
    return float((precision[last][np.searchsorted(np.flatnonzero(last), np.arange(len(y)), side="left")]
                  * gained).sum() / tp[-1])


def paired_draws(score_a: np.ndarray, score_b: np.ndarray, label: np.ndarray, draws: int,
                 seed: int) -> np.ndarray:
    """``draws`` bootstrap differences AUPRC(a) - AUPRC(b), the same resampled pairs scoring both predictors. A
    draw with no positive in it is dropped rather than counted as zero."""
    rng = np.random.default_rng(seed)
    n = len(label)
    out = []
    for _ in range(draws):
        i = rng.integers(0, n, size=n)
        d = average_precision(score_a[i], label[i]) - average_precision(score_b[i], label[i])
        if not np.isnan(d):
            out.append(d)
    return np.asarray(out, dtype=np.float64)


def power_of(table: pl.DataFrame, a: str, b: str, target: float, draws: int = 2000,
             seed: int = 0) -> dict:
    """One split's row: its size, each predictor's AUPRC, and the paired interval on ``a`` against ``b`` with the
    verdict on whether a difference of ``target`` could be reported from it at all."""
    label = table["regulated"].to_numpy().astype(bool)
    row: dict = dict(pairs=int(table.height), positives=int(label.sum()),
                     positive_rate=float(label.mean()) if table.height else float("nan"))
    for c in PREDICTORS:
        if c in table.columns:
            row[c] = average_precision(table[c].to_numpy(), label)
    if row["positives"] == 0:
        row.update(difference=float("nan"), ci95=[float("nan")] * 2, half_width=float("nan"),
                   can_resolve_target=False, share_of_draws_a_ahead=float("nan"))
        return row
    d = paired_draws(table[a].to_numpy(), table[b].to_numpy(), label, draws, seed)
    lo, hi = float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))
    row.update(difference=float(row[a] - row[b]), ci95=[lo, hi], half_width=float((hi - lo) / 2),
               can_resolve_target=bool((hi - lo) / 2 < target),
               share_of_draws_a_ahead=float((d > 0).mean()))
    return row


def candidate_splits(table: pl.DataFrame, held: pl.DataFrame | None, min_positives: int = 20
                     ) -> list[tuple[str, pl.DataFrame]]:
    """The splits worth measuring: every value of the table's own ``split`` column, the whole table, each cell
    type held out on its own where it has at least ``min_positives``, and a held-out-chromosome file if given."""
    out: list[tuple[str, pl.DataFrame]] = [("all pairs", table)]
    for s in sorted(table["split"].unique().to_list()):
        out.append((f"split={s}", table.filter(pl.col("split") == s)))
    for c in sorted(table["cell_type"].unique().to_list()):
        part = table.filter(pl.col("cell_type") == c)
        if int(part["regulated"].sum()) >= min_positives:
            out.append((f"held-out cell type {c}", part))
    rest = table.filter(pl.col("cell_type") != "K562")
    if int(rest["regulated"].sum()) >= min_positives:
        out.append(("held-out cell types (everything but K562)", rest))
    if held is not None:
        out.append(("held-out chromosomes (chr8, chr9)", held))
    return out


def main(argv: list[str]) -> None:
    pairs_path, out_json = Path(argv[0]), Path(argv[1])
    opts = dict(a.split("=", 1) for a in argv[2:] if "=" in a)
    target, draws = float(opts.get("target", 0.022)), int(opts.get("draws", 2000))
    a, b = opts.get("a", "score_abc_share"), opts.get("b", "score_distance")
    table = pl.read_parquet(pairs_path)
    held = pl.read_parquet(opts["held"]) if "held" in opts else None

    rows = []
    for name, part in candidate_splits(table, held):
        r = power_of(part, a, b, target, draws)
        r["split"] = name
        rows.append(r)
        print(f"{name:<44} {r['pairs']:6,} pairs {r['positives']:4,} positive   "
              f"{a} {r.get(a, float('nan')):.3f}  {b} {r.get(b, float('nan')):.3f}   "
              f"{r['difference']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]   "
              f"half-width {r['half_width']:.3f}   "
              f"{'CAN' if r['can_resolve_target'] else 'cannot'} resolve {target:g}")
    out_json.write_text(json.dumps(dict(
        pairs_file=pairs_path.name, compared=[a, b], target=target, draws=draws, splits=rows,
        note="AUPRC with ties counted together; the interval is a paired bootstrap over pairs, the same "
             "resampled pairs scoring both predictors. A split whose half-width exceeds the target cannot "
             "report a difference of that size, whatever its point estimate."), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
