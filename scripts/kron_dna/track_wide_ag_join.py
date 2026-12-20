"""The fold models' predictions of the wide benchmark, stitched into one array over all its windows.

    uv run python scripts/kron_dna/track_wide_ag_join.py BENCH OUT.npy RUN [RUN ...]

``track_wide_ag.py`` writes one prediction per run, over the windows that run's ``--subset`` selected. The
fair comparison needs **every window scored by the model that held it out**, which no single AlphaGenome
model can do: its all-folds model trained on chr8 and chr9, and each fold model held out only its own part.
On this benchmark ``test_strict_fold1`` covers 23 of the 41 windows and ``test_strict_fold3`` the other 18,
so the two together cover it exactly. This puts them in one array, each row from its own model, with the
provenance beside it.

**Two rows from two models are never merged.** Where two runs claim the same benchmark window this refuses
rather than preferring one: the whole point of the arrangement is that each window has exactly one model
entitled to score it, so an overlap means the subsets were not what they were taken to be, and averaging or
last-wins would hide that behind a number. **A window no run covers stays NaN and is counted**, because a
partial benchmark is a fact to report, not a smaller benchmark to quietly score.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def read_run(path: str | Path) -> tuple[dict, np.ndarray]:
    """One run's ``(index.json, tracks_128.npy)``."""
    d = Path(path)
    ix = json.loads((d / "index.json").read_text())
    arr = np.load(d / "tracks_128.npy", mmap_mode="r")
    if arr.shape[0] != len(ix["windows"]):
        raise ValueError(f"{d.name}: {arr.shape[0]} rows for {len(ix['windows'])} windows in its index")
    return ix, arr


def join(runs: list, n_windows: int) -> tuple[np.ndarray, dict]:
    """``(predictions [n_windows, cells, tracks], provenance)`` from ``[(index, array), ...]``.

    Raises on a window two runs both claim. Windows no run covers are left NaN and named in the
    provenance, never dropped."""
    if not runs:
        raise ValueError("no runs given")
    shape = runs[0][1].shape[1:]
    for ix, arr in runs:
        if arr.shape[1:] != shape:
            raise ValueError(f"{ix['label']}: cells and tracks {arr.shape[1:]} against {shape}")
    seen: dict = {}
    for ix, _ in runs:
        for w in ix["windows"]:
            if w in seen:
                raise ValueError(f"window {w} is claimed by {seen[w]} and by {ix['label']}: each window "
                                 f"must have exactly one model entitled to score it")
            seen[w] = ix["label"]
    out = np.full((n_windows, *shape), np.nan, dtype=np.float32)
    for ix, arr in runs:
        rows = list(ix["windows"])
        if max(rows) >= n_windows or min(rows) < 0:
            raise ValueError(f"{ix['label']}: a window index outside 0..{n_windows - 1}")
        out[rows] = np.asarray(arr, dtype=np.float32)
    missing = sorted(set(range(n_windows)) - set(seen))
    prov = dict(windows=n_windows, covered=len(seen), missing=missing,
                by_model={ix["label"]: dict(model=ix.get("model", ""), subset=ix.get("subset", ""),
                                            windows=list(ix["windows"])) for ix, _ in runs},
                note="each window is predicted by the model that held it out; a window no run covered is "
                     "NaN and listed in `missing`, never dropped")
    return out, prov


def main(argv: list[str]) -> None:
    bench, out_npy = Path(argv[0]), Path(argv[1])
    runs = [read_run(p) for p in argv[2:]]
    n = len(json.loads((bench / "targets.json").read_text())["windows"])
    arr, prov = join(runs, n)
    np.save(out_npy, arr)
    out_npy.with_suffix(".json").write_text(json.dumps(prov, indent=1))
    for label, rec in prov["by_model"].items():
        print(f"  {label}: {len(rec['windows'])} windows ({rec['model']} on {rec['subset']})")
    print(f"{prov['covered']} of {n} windows covered"
          + (f"; {len(prov['missing'])} missing: {prov['missing']}" if prov["missing"] else ", none missing"))
    print(f"wrote {out_npy} and {out_npy.with_suffix('.json')}")


if __name__ == "__main__":
    main(sys.argv[1:])
