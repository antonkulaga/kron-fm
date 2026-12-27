"""AlphaGenome v1's predictions of a wide track benchmark's channels (``track_wide_targets.py``; evaluation only).

    $AGENV/bin/python scripts/kron_dna/track_wide_ag.py BENCH --ag-dir AG_DIR [--model all-folds]
        [--subset test_strict_fold1] [--label L] [--limit N] [--together]

Runs in AlphaGenome's own environment from the local weights (``AG_DIR/ag_common.py``). ``BENCH`` is a frozen wide
benchmark: its ``tracks.csv`` gives, per benchmark track, the AlphaGenome track indices (``ag_tracks``) inside the
output type its assay belongs to, and ``windows.csv`` the 131,072-base windows. Each window is read as the
1,048,576 bases centred on it and the window's 1,024 cells of 128 bases are kept.

**One output type per call by default.** AlphaGenome's 1 Mb call cost about 17 GiB for a single output in the
November run; asking for eight at once has not been measured here, so each type is asked for separately and the
trunk is recomputed per type. ``--together`` asks for all of them in one call instead, which is faster if the card
holds it.

Writes ``BENCH/pred/<label>/tracks_<bin>.npy`` float32 ``[rows, 131072 / bin, tracks]`` (``--bin`` 32 by default,
64 or 128; an output type AlphaGenome gives coarser than the cell, ChIP-seq at 128 bases, is repeated and named in
``index.json``; its own units; NaN for a track whose
output type this version does not serve) and ``index.json``. AlphaGenome's weights and outputs are non-commercial:
nothing written here feeds a training job.

**The values are the signal itself, never its logarithm**, because ``track_pair_ci.py`` reads them and takes log1p
itself. Until 20 Dec 2026 this script stored log1p, as the older ``track_bench_ag.py`` does for its own scorer, so
AlphaGenome's side was rescaled in log space and logged twice: it read 0.503 over the wide benchmark's 3,728
channels where its signal reads 0.568, and a lead of ours of 0.068 was published that the signal does not show.
``index.json`` says ``units: signal``, and the scorer refuses a piece whose index says anything logged.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

WIN, CTX, BIN = 131072, 1048576, 128
#: what ``tracks_128.npy`` holds, written into ``index.json`` and read by the scorer
UNITS = "signal"
#: our assay kinds, as ag_channel_match wrote them into tracks.csv, are already AlphaGenome's output type names


def cells_of(values: np.ndarray, resolution: int, lo: int, cols: list[list[int]], bin: int = BIN) -> np.ndarray:
    """AlphaGenome's output ``[CTX / resolution, tracks]`` as ``[WIN / bin, channels]``: per benchmark cell of
    ``bin`` bases the mean signal over its bases, then per channel the mean of its tracks. An output coarser than
    the cell (AlphaGenome 1 gives ChIP-seq at 128 bases) is repeated over the cells it covers: it cannot be made
    finer, and :func:`main` names such output types in ``index.json``."""
    if lo % max(bin, resolution) or (max(bin, resolution) % min(bin, resolution)):
        raise ValueError(f"resolution {resolution} or offset {lo} does not fit {bin}-base cells")
    v = np.asarray(values[lo // resolution:(lo + WIN) // resolution], dtype=np.float64)
    if resolution <= bin:
        v = v.reshape(WIN // bin, bin // resolution, v.shape[1]).mean(1)
    else:
        v = np.repeat(v, resolution // bin, axis=0)
    return np.stack([v[:, c].mean(1) for c in cols], 1)


def stored(values: np.ndarray, resolution: int, lo: int, cols: list[list[int]], bin: int = BIN) -> np.ndarray:
    """What is written per window: :func:`cells_of`, floored at zero, as signal (:data:`UNITS`), not logged."""
    return np.maximum(cells_of(values, resolution, lo, cols, bin), 0)


def plan(tracks: list[dict]) -> dict:
    """``{output type: [(benchmark track, [its AlphaGenome columns]), ...]}``; a track with no assay kind is left
    out and reported by the caller."""
    out: dict = defaultdict(list)
    for r in tracks:
        kind, cols = str(r.get("assay") or ""), [int(x) for x in str(r.get("ag_tracks") or "").split() if x != ""]
        if kind and cols:
            out[kind].append((int(r["track"]), cols))
    return dict(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", type=Path)
    ap.add_argument("--ag-dir", type=Path, required=True)
    ap.add_argument("--model", default="all-folds")
    ap.add_argument("--subset", default="all")
    ap.add_argument("--label", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--together", action="store_true")
    ap.add_argument("--bin", type=int, default=32, choices=(32, 64, 128),
                    help="bases per cell of what is written (27 Dec 2026, Anton: no more targets or predictions "
                         "at 128 bases; 128 still writes the earlier tracks_128.npy)")
    args = ap.parse_args()
    sys.path.insert(0, str(args.ag_dir))
    from ag_common import MODELS, Hg38, make_model
    from alphagenome.models.v1 import dna_output

    assert (args.bench / "READY").exists(), "the benchmark's targets are not frozen"
    meta = json.loads((args.bench / "targets.json").read_text())
    with open(args.bench / "tracks.csv") as f:
        tracks = list(csv.DictReader(f))
    win = pl.read_csv(args.bench / "windows.csv").with_row_index("row")
    win = win.with_columns(w=pl.Series(meta["windows"]))
    if args.subset != "all":
        keep = pl.read_csv(args.ag_dir / "meta" / "window_folds.csv").filter(pl.col(args.subset))["w"].to_list()
        win = win.filter(pl.col("w").is_in(keep))
    if args.limit:
        win = win.head(args.limit)
    by_type = plan(tracks)
    offered = {t.name for t in dna_output.OutputType}
    absent = sorted(set(by_type) - offered)
    by_type = {t: v for t, v in by_type.items() if t in offered}
    label = (args.label or f"alphagenome-{args.model}" + ("" if args.subset == "all" else f"__{args.subset}")) \
        + (f"__first{args.limit}" if args.limit else "")
    out = args.bench / "pred" / label
    if (out / "index.json").exists():
        raise SystemExit(f"{out} exists")
    print(f"{label}: {win.height} windows, {sum(len(v) for v in by_type.values())} of {len(tracks)} tracks over "
          f"{len(by_type)} output types{'; not served: ' + ', '.join(absent) if absent else ''}", flush=True)
    model = make_model(MODELS / f"alphagenome-{args.model}")
    g = Hg38()
    lo = (CTX - WIN) // 2
    pred = np.full((win.height, WIN // args.bin, len(tracks)), np.nan, dtype=np.float32)
    coarser: dict = {}                           # output types AlphaGenome gives coarser than the cell
    times, t0 = [], time.time()
    types = [[t] for t in by_type] if not args.together else [list(by_type)]
    for k, r in enumerate(win.iter_rows(named=True)):
        seq = g.seq(r["chrom"], r["start"] - lo, r["start"] - lo + CTX)
        assert len(seq) == CTX
        for group in types:
            want = [getattr(dna_output.OutputType, t) for t in group]
            t1 = time.time()
            for attempt in range(3):                 # XLA autotuning can fail on a first call under a capped pool
                try:
                    o = model.predict_sequence(seq, requested_outputs=want, ontology_terms=None)
                    break
                except Exception as ex:              # noqa: BLE001
                    print(f"window {k} {group}: failed ({type(ex).__name__}: {str(ex)[:200]}), try {attempt + 1}", flush=True)
                    if attempt == 2:
                        raise
            times.append(time.time() - t1)
            for t in group:
                d = getattr(o, t.lower())
                rows_, cols = zip(*by_type[t])
                pred[k][:, list(rows_)] = stored(np.asarray(d.values), int(d.resolution), lo, list(cols), args.bin)
                if int(d.resolution) > args.bin:
                    coarser[t] = int(d.resolution)
            del o
        if k % 4 == 0:
            print(f"window {k + 1}/{win.height}, {time.time() - t0:.0f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"tracks_{args.bin}.npy", pred)
    from importlib.metadata import version
    (out / "index.json").write_text(json.dumps(dict(
        label=label, kind="AlphaGenome", model=args.model, subset=args.subset, context=CTX, together=args.together,
        windows=win["row"].to_list(), benchmark_windows=win["w"].to_list(),
        tracks_scored=sorted(t for v in by_type.values() for t, _ in v), output_types=sorted(by_type),
        output_types_not_served=absent,
        units=UNITS, bin=args.bin, values=f"the mean signal per {args.bin}-base cell, AlphaGenome's own units, not logged",
        output_types_coarser_than_the_cell=coarser,   # their values repeat over the cells one output step covers
        seconds_median_per_call=round(float(np.median(times)), 2), seconds=round(time.time() - t0, 1),
        versions={p: version(p) for p in ("alphagenome", "alphagenome-research", "jax")}), indent=1))
    print(f"done: {label}, {win.height} windows, {time.time() - t0:.0f} s, median {np.median(times):.2f} s a call", flush=True)


if __name__ == "__main__":
    main()
