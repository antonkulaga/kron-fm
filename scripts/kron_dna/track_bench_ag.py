"""AlphaGenome v1's predictions of a binned track benchmark's channels (``track_bench.py``; evaluation only).

    $AGENV/bin/python scripts/kron_dna/track_bench_ag.py BENCH --ag-dir AG_DIR [--model all-folds] [--head chiptf]
        [--subset all] [--label alphagenome-all-folds] [--limit N]

Runs in AlphaGenome's own environment from the local weights (``AG_DIR/ag_common.py``: the hg38 reader and the model
loader). For each window of ``BENCH/windows.csv`` the model reads the 1,048,576 bases centred on it and the
window's 1,024 cells of 128 bases are kept (the flank is a multiple of 128, so its bins are the benchmark's cells).
A channel of the benchmark's store is matched to AlphaGenome's tracks of the same experiment kind as in the variant
tests (``variant_bench_ag.match_channels``: for ``chiptf`` the same factor in the same biosample); where several
match, their mean signal. A finer output is averaged per cell.

``--subset`` is ``all`` or a boolean column of ``AG_DIR/meta/window_folds.csv`` whose ``w`` are rows of
windows.csv (a fold model's held-out windows: the all-folds model trained on every chromosome).

Writes ``BENCH/pred/<label>/tracks_128.npy`` float32 ``[rows, 1024, matched channels]`` (log1p of its signal; its
units are its own, so compare by correlation and ranking only) and ``index.json`` (``windows``, ``channels``).
AlphaGenome's weights and outputs are non-commercial: nothing written here feeds a training job.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

WIN, CTX, BIN = 131072, 1048576, 128


def cells_of(values: np.ndarray, resolution: int, lo: int, cols: list) -> np.ndarray:
    """AlphaGenome's output ``[CTX / resolution, tracks]`` as ``[1024, channels]``: per benchmark cell of the
    window (bases ``lo:lo + WIN`` of the context) the mean signal, then per channel the mean of its tracks."""
    assert BIN % resolution == 0 and lo % BIN == 0, (resolution, lo)
    v = values[lo // resolution:(lo + WIN) // resolution].astype(np.float64)
    v = v.reshape(WIN // BIN, BIN // resolution, v.shape[1]).mean(1)
    return np.stack([v[:, c].mean(1) for c in cols], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", type=Path)
    ap.add_argument("--ag-dir", type=Path, required=True)
    ap.add_argument("--model", default="all-folds")
    ap.add_argument("--head", default="chiptf", help="how channels are matched (variant_bench_ag.OUTPUT)")
    ap.add_argument("--subset", default="all")
    ap.add_argument("--label", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    sys.path.insert(0, str(args.ag_dir))
    from ag_common import MODELS, Hg38, make_model
    from alphagenome.models.v1 import dna_output
    spec = importlib.util.spec_from_file_location("variant_bench_ag", Path(__file__).with_name("variant_bench_ag.py"))
    VA = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(VA)
    assert (args.bench / "READY").exists(), "the benchmark's targets are not frozen"
    meta = json.loads((args.bench / "targets.json").read_text())
    win = pl.read_csv(args.bench / "windows.csv").with_row_index("w")
    if args.subset != "all":
        keep = pl.read_csv(args.ag_dir / "meta" / "window_folds.csv").filter(pl.col(args.subset))["w"].to_list()
        win = win.filter(pl.col("w").is_in(keep))
    if args.limit:
        win = win.head(args.limit)
    label = (args.label or f"alphagenome-{args.model}" + ("" if args.subset == "all" else f"__{args.subset}")) \
        + (f"__first{args.limit}" if args.limit else "")
    out = args.bench / "pred" / label
    if (out / "index.json").exists():
        raise SystemExit(f"{out} exists")
    tracks = pl.read_parquet(args.ag_dir / "meta" / "ag_human_tracks.parquet")
    all_cols = VA.match_channels(args.head, Path(meta["store"]), tracks)
    chans = [k for k, c in enumerate(all_cols) if c]
    cols = [all_cols[k] for k in chans]
    print(f"{label}: {win.height} windows, {len(chans)} of {len(all_cols)} channels matched", flush=True)
    otype = getattr(dna_output.OutputType, VA.OUTPUT[args.head])
    attr = VA.OUTPUT[args.head].lower()
    model = make_model(MODELS / f"alphagenome-{args.model}")
    g = Hg38()
    lo = (CTX - WIN) // 2
    pred = np.zeros((win.height, WIN // BIN, len(chans)), dtype=np.float32)
    times, checked = [], False
    for k, r in enumerate(win.iter_rows(named=True)):
        seq = g.seq(r["chrom"], r["start"] - lo, r["start"] - lo + CTX)
        assert len(seq) == CTX
        t0 = time.time()
        for attempt in range(3):                   # XLA autotuning can fail on a first call under a capped pool
            try:
                o = getattr(model.predict_sequence(seq, requested_outputs=[otype], ontology_terms=None), attr)
                break
            except Exception as ex:                # noqa: BLE001
                print(f"window {k}: predict failed ({type(ex).__name__}: {str(ex)[:200]}), try {attempt + 1}", flush=True)
                if attempt == 2:
                    raise
        times.append(time.time() - t0)
        if not checked:                            # the output's columns are the metadata dump's index_in_output
            md = o.metadata.reset_index(drop=True)
            want = tracks.filter(pl.col("output_type") == VA.OUTPUT[args.head]).sort("index_in_output")["name"].to_list()
            assert list(md["name"])[:len(want)] == want[:len(md)], "AlphaGenome's track order differs from the dump"
            checked = True
        pred[k] = np.log1p(np.maximum(cells_of(np.asarray(o.values), int(o.resolution), lo, cols), 0))
        if k % 8 == 0 or k == win.height - 1:
            print(f"window {k + 1}/{win.height} {times[-1]:.1f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "tracks_128.npy", pred)
    from importlib.metadata import version
    (out / "index.json").write_text(json.dumps(dict(
        label=label, kind="AlphaGenome", model=args.model, subset=args.subset, head=args.head, context=CTX,
        windows=win["w"].to_list(), channels=chans, tracks_per_channel=[len(c) for c in cols],
        values="log1p of the mean signal per 128-base cell, AlphaGenome's own units",
        seconds_median=round(float(np.median(times)), 2),
        versions={p: version(p) for p in ("alphagenome", "alphagenome-research", "jax")}), indent=1))
    print(f"done: {label}, {win.height} windows, median {np.median(times):.2f} s", flush=True)


if __name__ == "__main__":
    main()
