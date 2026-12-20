"""The liver histone tracks of several genomes side by side, from their stores alone: are they the same quantity?

    uv run python scripts/kron_dna/liver_units.py OUT.tsv --store GENOME=STORE ... --windows TABLE.tsv ...

Asked when one output of a head is trained by tracks of many genomes (a species' liver H3K27ac under the human liver
H3K27ac channel): tracks that differ in unit, in how much of the genome is empty, or in what the mark sits on teach
that output different things. Per genome and mark, over the whole genome and over the genome's rows of each window
table (columns ``species``, ``global_start``; ``--window`` bases each):

- ``output_type``, ``log1p_scale``, ``nonzero_mean``: what the store's record says of the source and its constants;
- ``nan_share``, ``zero_share``: cells with no value, and with none of the signal;
- ``q50`` ... ``max``, ``mean``: the cell value the evaluation scores (the mean of log1p(signal) over the cell);
- ``top1_share``: the share of the summed training target in the top 1 % of cells (how peaked the track is);
- ``pearson_other``: Pearson with the genome's other mark over cells (H3K27ac against H3K4me3);
- ``in_other_top1``: the share of this mark's summed target that lies in the other mark's top 1 % of cells: for
  H3K27ac, how much of it sits on H3K4me3 peaks, that is on promoters, by a rule that needs no annotation.

A mark is found by the track's ``target`` in ``binned.json``; where two tracks of a store have it, ``--id`` names
the one (``--id hg38:H3K27ac=H3K27ac|liver``). Read from the per-track cell files where the store keeps them.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MARKS = ("H3K27ac", "H3K4me3")
QUANTILES = (("q05", 0.05), ("q25", 0.25), ("q50", 0.5), ("q75", 0.75), ("q90", 0.9), ("q99", 0.99), ("q999", 0.999))


def top_share(x: np.ndarray, top: float = 0.01) -> float:
    """The share of the sum of ``x`` held by its largest ``top`` fraction of entries (NaN left out)."""
    x = x[np.isfinite(x)].astype(np.float64)
    if x.size == 0 or x.sum() <= 0:
        return float("nan")
    k = max(1, int(round(x.size * top)))
    return float(np.partition(x, x.size - k)[x.size - k:].sum() / x.sum())


def share_in_top_of(x: np.ndarray, other: np.ndarray, top: float = 0.01) -> float:
    """The share of the sum of ``x`` in the cells where ``other`` is in its largest ``top`` fraction."""
    ok = np.isfinite(x) & np.isfinite(other)
    x, other = x[ok].astype(np.float64), other[ok]
    if x.size == 0 or x.sum() <= 0:
        return float("nan")
    k = max(1, int(round(x.size * top)))
    pick = np.argpartition(other, x.size - k)[x.size - k:]
    return float(x[pick].sum() / x.sum())


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(x[ok].astype(np.float64), y[ok].astype(np.float64))[0, 1])


def describe(log1p: np.ndarray, target: np.ndarray) -> dict:
    """The one-track measures of the module's text."""
    fin = np.isfinite(log1p)
    v = log1p[fin].astype(np.float64)
    out = dict(cells=int(log1p.size), nan_share=round(1 - fin.mean(), 6) if log1p.size else float("nan"),
               zero_share=round(float((v == 0).mean()), 6) if v.size else float("nan"),
               mean=round(float(v.mean()), 4) if v.size else float("nan"),
               max=round(float(v.max()), 4) if v.size else float("nan"), top1_share=round(top_share(target), 4))
    for name, q in QUANTILES:
        out[name] = round(float(np.quantile(v, q)), 4) if v.size else float("nan")
    return out


def window_cells(rows: list[dict], genome: str, window: int, cell: int, n_cells: int) -> np.ndarray:
    """The cell indices of a genome's windows, in table order."""
    parts = [np.arange(int(r["global_start"]) // cell, (int(r["global_start"]) + window) // cell)
             for r in rows if r["species"] == genome]
    idx = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    return idx[idx < n_cells]


def track_of(record: dict, mark: str, want_id: str | None) -> dict | None:
    """The track of a store's record that measures ``mark``: by ``want_id`` when given, else the only one whose
    target is the mark; None when the store has none, an error when it has several and none is named."""
    tracks = record["tracks"]
    if want_id:
        got = [t for t in tracks if t["id"] == want_id]
        if not got:
            raise SystemExit(f"no track with id {want_id}")
        return got[0]
    got = [t for t in tracks if t.get("target") == mark]
    if len(got) > 1:
        raise SystemExit(f"{len(got)} tracks measure {mark}: name one with --id GENOME:{mark}=ID")
    return got[0] if got else None


def column(store: Path, record: dict, track: dict, kind: str) -> np.ndarray:
    """One track's cells (``kind``: target or log1p) as float32, from its own file or the store's matrix."""
    own = store / "cells" / f"{track['file']}.{kind}.f16"
    cells = int(record["cells"])
    if own.exists():
        return np.fromfile(own, dtype=np.float16, count=cells).astype(np.float32)
    mm = np.memmap(store / f"{kind}.f16", dtype=np.float16, mode="r", shape=(cells, len(record["ids"])))
    return np.asarray(mm[:, int(track["channel"])]).astype(np.float32)


COLS = ["genome", "mark", "where", "track", "output_type", "log1p_scale", "nonzero_mean", "cells", "nan_share",
        "zero_share", "q05", "q25", "q50", "q75", "q90", "q99", "q999", "max", "mean", "top1_share", "pearson_other",
        "in_other_top1"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--store", action="append", required=True, help="GENOME=STORE")
    p.add_argument("--windows", action="append", default=[], type=Path)
    p.add_argument("--window", type=int, default=1_048_576)
    p.add_argument("--id", action="append", default=[], help="GENOME:MARK=TRACK_ID")
    a = p.parse_args()
    ids = {k: v for k, v in (x.split("=", 1) for x in a.id)}
    win_rows = []
    for w in a.windows:
        with open(w) as f:
            win_rows += list(csv.DictReader(f, delimiter="\t"))
    rows = []
    for spec in a.store:
        genome, path = spec.split("=", 1)
        store = Path(path)
        record = json.loads((store / "binned.json").read_text())
        data = {}
        for mark in MARKS:
            t = track_of(record, mark, ids.get(f"{genome}:{mark}"))
            if t is not None:
                data[mark] = (t, column(store, record, t, "log1p"), column(store, record, t, "target"))
        idx = window_cells(win_rows, genome, a.window, int(record["bin"]), int(record["cells"]))
        for where, pick in (("genome", None), ("held-out windows", idx)):
            if pick is not None and pick.size == 0:
                continue
            for mark, (t, lg, tg) in data.items():
                x, y = (lg, tg) if pick is None else (lg[pick], tg[pick])
                row = dict(genome=genome, mark=mark, where=where, track=t["id"], output_type=t.get("output_type", ""),
                           log1p_scale=round(float(t["log1p_scale"]), 4), nonzero_mean=round(float(t["nonzero_mean"]), 4),
                           **describe(x, y))
                other = next((m for m in MARKS if m != mark and m in data), None)
                if other:
                    ol, ot = data[other][1], data[other][2]
                    ol, ot = (ol, ot) if pick is None else (ol[pick], ot[pick])
                    row["pearson_other"] = round(pearson(x, ol), 4)
                    row["in_other_top1"] = round(share_in_top_of(y, ot), 4)
                rows.append(row)
        print(genome, "done", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        f.write("\t".join(COLS) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in COLS) + "\n")
    a.out.with_suffix(".json").write_text(json.dumps(dict(stores=a.store, windows=[str(w) for w in a.windows],
                                                          window=a.window, ids=ids, rows=rows), indent=1))


if __name__ == "__main__":
    main()
