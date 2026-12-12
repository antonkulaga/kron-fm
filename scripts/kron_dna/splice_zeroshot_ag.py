"""AlphaGenome v1's splice-site predictions on the windows of ``splice_zeroshot.py``, for any prepared genome
(evaluation only): its zero-shot read of a species it was not trained on, through its human head.

    $AGENV/bin/python scripts/kron_dna/splice_zeroshot_ag.py OUT --genome GENOME_DIR --ag-dir AG_DIR \\
        [--model all-folds] [--organism human|mouse] [--label alphagenome-all-folds] [--limit N]
    uv run python scripts/kron_dna/splice_zeroshot.py rescore OUT alphagenome-all-folds OURS --splice STORE

Runs in AlphaGenome's own environment from the local weights (``AG_DIR/ag_common.py``: the model loader).
``GENOME_DIR`` is the prepared genome (``bases.u8``, ``contigs.parquet``), ``OUT/windows.csv`` the windows. For each
window the model reads the 1,048,576 bases centred on it (N beyond a contig and in a gap inside the window) and
the window's 131,072 bases are kept, as our own models are scored. Writes ``OUT/<label>.splice.npy``, float16 ``[windows, 131072, 4]`` in the
targets' channel order (donor +, acceptor +, donor -, acceptor -) and on the targets' definition of a site
(``SPLICE_SHIFT``, measured in ``xhead_bench_ag.py``: AlphaGenome marks the exon's boundary base, the targets the
intron's), as logits of its probabilities, and ``OUT/<label>.ag.json``.
AlphaGenome's weights and outputs are non-commercial: nothing written here feeds a training job.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

WIN, CTX = 131072, 1048576
SPLICE_SHIFT = (-1, 1, 1, -1)       # donor +, acceptor +, donor -, acceptor -: AlphaGenome's base minus the target's
WANT = [("donor", "+"), ("acceptor", "+"), ("donor", "-"), ("acceptor", "-")]


def codes(contigs: pl.DataFrame, bases: np.ndarray, chrom: str, start: int, end: int) -> np.ndarray:
    """Bases ``start:end`` of ``chrom`` as codes 0..3, 4 (N) outside every contig, the chromosome's ends included."""
    out = np.full(end - start, 4, dtype=np.uint8)
    c = contigs.filter((pl.col("chrom") == chrom) & (pl.col("end") > start) & (pl.col("start") < end))
    for s, e, off in c.select("start", "end", "offset").iter_rows():
        a, b = max(s, start), min(e, end)
        out[a - start:b - start] = bases[off + (a - s):off + (b - s)]
    return out


def to_targets(values: np.ndarray, cols: list, lo: int) -> np.ndarray:
    """AlphaGenome's per-base probabilities ``[CTX, tracks]`` as logits ``[WIN, 4]`` at the targets' bases."""
    p = np.stack([values[lo + d:lo + d + WIN, col] for col, d in zip(cols, SPLICE_SHIFT)], 1).astype(np.float64)
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).astype(np.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--genome", type=Path, required=True)
    ap.add_argument("--ag-dir", type=Path, required=True)
    ap.add_argument("--model", default="all-folds")
    ap.add_argument("--organism", default="human", choices=["human", "mouse"])
    ap.add_argument("--label", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    sys.path.insert(0, str(args.ag_dir))
    from ag_common import MODELS, make_model
    from alphagenome.models.v1 import dna_model as dm
    from alphagenome.models.v1 import dna_output
    label = args.label or f"alphagenome-{args.model}"
    win = pl.read_csv(args.out / "windows.csv")
    if args.limit:
        win = win.head(args.limit)
    assert (win["end"] - win["start"] == WIN).all()
    target = args.out / (f"{label}.splice.npy" if not args.limit else f"{label}.first{args.limit}.splice.npy")
    if target.exists():
        raise SystemExit(f"{target} exists")
    bases = np.memmap(args.genome / "bases.u8", dtype=np.uint8, mode="r")
    contigs = pl.read_parquet(args.genome / "contigs.parquet")
    lut = np.frombuffer(b"ACGTN" + b"N" * 251, dtype=np.uint8)
    model = make_model(MODELS / f"alphagenome-{args.model}")
    # the human head is the loader's default (as every other scorer here calls it); the mouse head is named
    which = {} if args.organism == "human" else dict(organism=dm.Organism.MUS_MUSCULUS)
    lo = (CTX - WIN) // 2
    sp = np.zeros((win.height, WIN, 4), dtype=np.float16)
    cols, times, n_inside = None, [], []
    for k, r in enumerate(win.iter_rows(named=True)):
        seq = lut[codes(contigs, bases, r["chrom"], r["start"] - lo, r["start"] - lo + CTX)].tobytes().decode()
        assert len(seq) == CTX
        n_inside.append(seq.count("N", lo, lo + WIN))     # a gap inside the window is read as N, as in the flanks
        t0 = time.time()
        for attempt in range(3):                   # XLA autotuning can fail on a first call under a capped pool
            try:
                o = model.predict_sequence(seq, requested_outputs=[dna_output.OutputType.SPLICE_SITES],
                                           ontology_terms=None, **which)
                break
            except Exception as ex:                # noqa: BLE001
                print(f"window {k}: predict failed ({type(ex).__name__}: {str(ex)[:200]}), try {attempt + 1}", flush=True)
                if attempt == 2:
                    raise
        times.append(time.time() - t0)
        if cols is None:
            sm = o.splice_sites.metadata.reset_index(drop=True)
            cols = [int(sm.index[(sm["name"] == nm).to_numpy() & (sm["strand"] == st).to_numpy()][0]) for nm, st in WANT]
            assert o.splice_sites.resolution == 1
        sp[k] = to_targets(np.asarray(o.splice_sites.values), cols, lo)
        if k % 8 == 0 or k == win.height - 1:
            print(f"window {k + 1}/{win.height} {times[-1]:.1f} s", flush=True)
    np.save(target, sp)
    from importlib.metadata import version
    (args.out / (target.name[:-len(".splice.npy")] + ".ag.json")).write_text(json.dumps(dict(
        label=label, kind="AlphaGenome", model=args.model, organism=args.organism, genome=str(args.genome),
        windows=win.height, context=CTX, splice_columns=cols, splice_shift=list(SPLICE_SHIFT), values="logit of probability",
        windows_with_n=int(np.count_nonzero(n_inside)), n_bases_in_windows=int(np.sum(n_inside)),
        seconds_median=round(float(np.median(times)), 2),
        versions={p: version(p) for p in ("alphagenome", "alphagenome-research", "jax")}), indent=1))
    print(f"done: {label}, {win.height} windows, median {np.median(times):.2f} s", flush=True)


if __name__ == "__main__":
    main()
