"""The paired gap between two probes, read from their saved per-target rows.

    uv run python scripts/kron_dna/paired_probe_gap.py A.json B.json A_KEY B_KEY [seed=0] [draws=10000]

The readout head's verdict is **one number read twice**. The head's per-target correlations are written by
the `jepa-readout` job and the ridges' by the fused probe, two separate jobs on the same checkpoint, and the
comparison between them is the thing the redesign is judged on. So it is worth being able to recompute that
comparison from the files alone, without the job that printed it, by arithmetic that can be read.

**The pairing is checked before it is done, and refused when it does not hold.** Two files describing the
same 507 columns in a different order would pair one cell type's head with another's ridge, and the result
would look entirely reasonable: a mean of differences near zero, an interval of the right width, and no
sign anywhere that the rows were shuffled. Nothing downstream could catch it. So the descriptors must agree
exactly -- the columns, the cell type of each column, and how many windows were held out -- or this refuses
to produce a number at all.

**The bootstrap unit is the cell type, not the column** (astra, on the readout probe). The 507 target
columns are 24 cell types' tracks; the columns of one cell type share a biosample and move together, so
resampling columns as if they were independent would report an interval several times too narrow. This
delegates to :func:`contact_partner_probe.by_window_pair`, the same cluster bootstrap the contact work uses,
rather than writing a second one that could drift from it.

**What a gap containing zero means.** It means the two probes were not shown to differ. It is not a finding
that they are equal: an interval of half-width 0.018 would not reliably catch a true gap of 0.02. Read it
as an absence of evidence, and say so in those words.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DESCRIBE = ("hidden_cell_types", "hidden_columns", "targets", "fit_windows", "held_windows")


def pairable(a: dict, b: dict) -> np.ndarray:
    """The cell type of each column, when the two documents describe the same rows; else ``ValueError``.

    The check is exact and on the order, not on the set: two files holding the same columns in different
    orders are the case this exists to refuse, because the number it would produce looks right."""
    for k in DESCRIBE:
        if k in a and k in b and a[k] != b[k]:
            raise ValueError(f"the two files disagree about {k}: {a[k]} vs {b[k]}")
    for k in ("target_columns", "target_cell_types"):
        if k not in a or k not in b:
            raise ValueError(f"a file has no {k}: rescore with a build that saves the per-target rows")
        if a[k] != b[k]:
            same = sorted(a[k]) == sorted(b[k])
            why = "in a different order" if same else "and they are not the same rows"
            raise ValueError(f"the two files list {k} {why}: not pairable")
    return np.array(a["target_cell_types"])


def rows_of(doc: dict, key: str) -> np.ndarray:
    """One probe's per-target correlations, or ``KeyError`` naming what the file does hold."""
    per = doc.get("per_target") or {}
    if key not in per:
        raise KeyError(f"{key!r} is not in this file; it holds: {', '.join(sorted(per)) or '(nothing)'}")
    return np.array(per[key], dtype=float)


def gap(a: np.ndarray, b: np.ndarray, cells: np.ndarray, seed: int = 0, draws: int = 10000
        ) -> tuple[float, float, float]:
    """``(mean of a - b, lo, hi)``, the interval from a bootstrap over **cell types**."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import contact_partner_probe as PP                                          # noqa: E402
    if a.shape != b.shape or a.shape != cells.shape:
        raise ValueError(f"shapes differ: {a.shape}, {b.shape}, {cells.shape}")
    return PP.by_window_pair(a - b, cells, draws=draws, seed=seed)


def settles(lo: float, hi: float) -> str:
    """How an interval reads, in the words it should be reported in."""
    if lo > 0:
        return "clear of zero"
    if hi < 0:
        return "clear of zero, below"
    return "contains zero: the two were not shown to differ, which is not a finding that they are equal"


def main(argv: list[str]) -> None:
    a_path, b_path, a_key, b_key = Path(argv[0]), Path(argv[1]), argv[2], argv[3]
    o = dict(x.split("=", 1) for x in argv[4:] if "=" in x)
    A = json.loads(a_path.read_text())
    B = json.loads(b_path.read_text())
    cells = pairable(A, B)
    a, b = rows_of(A, a_key), rows_of(B, b_key)
    v, lo, hi = gap(a, b, cells, seed=int(o.get("seed", 0)), draws=int(o.get("draws", 10000)))
    print(f"{a_path.name}:{a_key} minus {b_path.name}:{b_key}")
    print(f"  {len(a)} columns, {len(np.unique(cells))} cell types, "
          f"{A.get('held_windows', '?')} held-out windows")
    print(f"  {a.mean():.4f} and {b.mean():.4f}")
    print(f"  paired: {v:+.4f} [{lo:+.4f}, {hi:+.4f}]  {settles(lo, hi)}")


if __name__ == "__main__":
    main(sys.argv[1:])
