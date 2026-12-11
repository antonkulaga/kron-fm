"""AlphaGenome v1 on the variant benchmarks (ASB, HAR, eQTL, MFASS, Vex-seq), in the form ``variant_bench.py``'s
reports read, so the board ranks it beside our models. Evaluation only: AlphaGenome's weights and outputs are
non-commercial, and nothing written here feeds a training job.

    $AGENV/bin/python scripts/kron_dna/variant_bench_ag.py OUT --ag-dir AG_DIR --variants T.parquet --head HEAD \\
        --store STORE [--model all-folds] [--where SQL] [--read-col COL] [--flank 192 | --flank-col COL] \\
        [--chroms chr8] [--shard i/n]
    uv run python scripts/kron_dna/variant_bench.py merge OUT LABEL --shards n      (after every --shard i/n)

The site selection, the window (``--context`` bases centred between the variant and its read position, on the 128-bp
grid), the alternative sequence and the read-out mirror ``variant_bench.py score`` (the pure functions below are
tested against it). AlphaGenome is given the same window, the reference and then the alternative.

``HEAD`` names which of our heads AlphaGenome stands in for, and ``STORE`` that head's track store: the prediction's
channels are the store's channel ids that AlphaGenome has a counterpart for, each filled by its matching tracks
(their mean where several; ``pred/LABEL/channels/binned.json`` is the record of those channels), so the reports pick
channels as for our models:

    chiptf      CHIP_TF  (128 bp): the same transcription factor in the same biosample (names, case-folded)
    dnase196b   DNASE    (1 bp, summed per 128-bp bin): the same biosample name
    splice      SPLICE_SITES (1 bp): donor / acceptor per strand, as logits (``variant_bench`` reads our splice head's
                logits); the highest over the flank, as for ours, so AlphaGenome's one-base offset between the exon's
                and the intron's boundary base does not matter

A track read-out is the signal summed over the 128-bp bins within the flank of the read position, as ours (in
AlphaGenome's units, not ours: a report compares each model with the measured effects, not models with each other).
``--chroms`` keeps the sites of those chromosomes only: a fold model is fair only on the chromosomes it held out
(fold-1: chr8's test intervals, fold-3: chr9's), while the all-folds model trained on every chromosome.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

BIN = 128
CODE = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
KEY = ["chrom", "pos", "ref", "alt", "read"]
SPLICE = {"donor_plus": ("donor", "+"), "acceptor_plus": ("acceptor", "+"), "donor_minus": ("donor", "-"),
          "acceptor_minus": ("acceptor", "-")}
OUTPUT = {"chiptf": "CHIP_TF", "dnase196b": "DNASE", "splice": "SPLICE_SITES"}


def sites_of(variants: Path, where: str, read_col: str, max_variants: int, seed: int, flank_col: str = "",
             flank: int = 0) -> pl.DataFrame:
    """As ``variant_bench.sites_of``."""
    t = pl.read_parquet(variants)
    if "pos" not in t.columns and "position" in t.columns:
        t = t.rename({"position": "pos"})
    if where:
        t = t.filter(pl.sql_expr(where))
    t = t.with_columns(read=pl.col(read_col).cast(pl.Int64) if read_col else pl.col("pos"),
                       flank=pl.col(flank_col).cast(pl.Int64) if flank_col else pl.lit(flank, dtype=pl.Int64))
    s = t.group_by(KEY).agg(pl.col("flank").max()).sort(KEY)
    if max_variants and s.height > max_variants:
        s = s[np.sort(np.random.default_rng(seed).choice(s.height, max_variants, replace=False))]
    return s.with_row_index("site")


def in_window(sites: pl.DataFrame, context: int, edge: int) -> pl.DataFrame:
    """The sites ``variant_bench.score`` keeps, with ``w_lo``, their window's first base."""
    sites = sites.with_columns(w_lo=((pl.col("pos") + pl.col("read")) // 2 // BIN) * BIN - context // 2)
    inside = lambda c: (pl.col(c) >= pl.col("w_lo") + edge) & (pl.col(c) < pl.col("w_lo") + context - edge)
    lr, la = pl.col("ref").str.len_chars(), pl.col("alt").str.len_chars()
    return sites.filter(inside("pos") & inside("read") & (((lr <= 64) & (la <= 64)) | ((lr == la) & (lr <= 1024))))


def with_alt(seq: np.ndarray, at: int, ref: str, alt: str) -> np.ndarray | None:
    """As ``variant_bench.with_alt``."""
    r = np.array([CODE.get(c, 4) for c in ref.upper()], dtype=seq.dtype)
    if at < 0 or at + len(r) > len(seq) or not np.array_equal(seq[at:at + len(r)], r):
        return None
    a = np.array([CODE.get(c, 4) for c in alt.upper()], dtype=seq.dtype)
    new = np.concatenate([seq[:at], a, seq[at + len(r):]])
    if len(new) < len(seq):
        new = np.concatenate([new, np.full(len(seq) - len(new), 4, dtype=seq.dtype)])
    return new[:len(seq)]


def readout(values: np.ndarray, res: int, rel: int, flank: int, binary: bool) -> np.ndarray:
    """One site's channels from a window's output ``values`` ``[L / res, T]``: the highest over bases ``rel - flank``
    .. ``rel + flank`` (``binary``: splice logits), else the signal summed over the 128-bp bins that hold them."""
    if binary:
        assert res == 1
        a, b = max(rel - flank, 0), rel + flank + 1
        return values[a:b].max(0)
    per_bin = values if res == BIN else values.reshape(-1, BIN // res, values.shape[1]).sum(1)
    a, b = max((rel - flank) // BIN, 0), (rel + flank) // BIN + 1
    return per_bin[a:b].sum(0)


def match_channels(head: str, store: Path, ag_tracks: pl.DataFrame) -> list[list[int]]:
    """For each channel of our ``head``'s store, AlphaGenome's matching tracks (``index_in_output`` of the output
    ``OUTPUT[head]`` in ``ag_tracks``, the metadata dump); [] where none matches."""
    low = lambda s: str(s or "").strip().lower()
    t = ag_tracks.filter(pl.col("output_type") == OUTPUT[head])
    if head == "splice":
        ids = json.loads((store / "splice.json").read_text())["bits"] if (store / "splice.json").exists() else SPLICE
        at = {(low(n), s): int(i) for i, n, s in t.select("index_in_output", "name", "strand").iter_rows()}
        return [[at[SPLICE[i]]] if i in SPLICE and SPLICE[i] in at else [] for i in ids]
    tracks = json.loads((store / "binned.json").read_text())["tracks"]
    by: dict = {}
    if head == "chiptf":
        for i, tf, bio in t.select("index_in_output", "transcription_factor", "biosample_name").iter_rows():
            by.setdefault((low(tf), low(bio)), []).append(int(i))
        return [by.get((low(tr.get("target")), low(tr.get("biosample"))), []) for tr in tracks]
    for i, bio in t.select("index_in_output", "biosample_name").iter_rows():
        by.setdefault(low(bio), []).append(int(i))
    return [by.get(low(tr.get("biosample")), []) for tr in tracks]


def channel_ids(head: str, store: Path) -> list[str]:
    if head == "splice":
        j = json.loads((store / "splice.json").read_text())
        return list(j["bits"]) if isinstance(j["bits"], dict) else list(j["bits"])
    return list(json.loads((store / "binned.json").read_text())["ids"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--ag-dir", type=Path, required=True)
    ap.add_argument("--variants", type=Path, required=True)
    ap.add_argument("--head", required=True, choices=sorted(OUTPUT))
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--model", default="all-folds")
    ap.add_argument("--where", default="")
    ap.add_argument("--read-col", default="")
    ap.add_argument("--flank", type=int, default=192)
    ap.add_argument("--flank-col", default="")
    ap.add_argument("--max-variants", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context", type=int, default=131072)
    ap.add_argument("--edge", type=int, default=4096)
    ap.add_argument("--chroms", default="", help="comma separated: these chromosomes' sites only")
    ap.add_argument("--label", default="")
    ap.add_argument("--shard", default="")
    args = ap.parse_args()
    sys.path.insert(0, str(args.ag_dir))
    from ag_common import MODELS, GpuWatch, Hg38, make_model  # noqa: E402
    from alphagenome.models.v1 import dna_output  # noqa: E402

    i_sh, n_sh = (int(x) for x in args.shard.split("/")) if args.shard else (0, 1)
    label = args.label or f"alphagenome-{args.model}" + (f"-{args.chroms.replace(',', '-')}" if args.chroms else "")
    dest = args.out / "pred" / label if n_sh == 1 else args.out / "shards" / label / f"{i_sh}-of-{n_sh}"
    if (dest / "index.json").exists():
        raise SystemExit(f"{dest} exists")
    card = os.environ["CUDA_VISIBLE_DEVICES"]
    watch = GpuWatch(card)
    watch.start()
    sites = sites_of(args.variants, args.where, args.read_col, args.max_variants, args.seed, args.flank_col, args.flank)
    n_all = sites.height
    sites = in_window(sites, args.context, args.edge)
    n_window = sites.height
    if args.chroms:
        sites = sites.filter(pl.col("chrom").is_in(args.chroms.split(",")))
    mine = sites.filter(pl.col("site") % n_sh == i_sh)
    all_ids = channel_ids(args.head, args.store)
    all_cols = match_channels(args.head, args.store, pl.read_parquet(args.ag_dir / "meta" / "ag_human_tracks.parquet"))
    matched = [k for k, c in enumerate(all_cols) if c]
    ids, cols = [all_ids[k] for k in matched], [all_cols[k] for k in matched]     # only channels AlphaGenome has
    print(f"{label}: {mine.height} sites (of {n_window} in the window, {n_all} in the table); {len(matched)} of "
          f"{len(all_ids)} channels matched", flush=True)
    otype = getattr(dna_output.OutputType, OUTPUT[args.head])
    attr = OUTPUT[args.head].lower()
    binary = args.head == "splice"
    model = make_model(MODELS / f"alphagenome-{args.model}")
    g = Hg38()
    lut = np.frombuffer(b"ACGTN", dtype=np.uint8)
    ref_out = np.full((mine.height, len(ids)), np.nan, np.float32)
    alt_out = np.full((mine.height, len(ids)), np.nan, np.float32)
    done = np.zeros(mine.height, bool)
    times, md_checked = [], False

    def predict(codes: np.ndarray):
        seq = lut[np.minimum(codes, 4)].tobytes().decode()
        for attempt in range(3):                   # XLA autotuning can fail on a first call under a capped pool
            try:
                return getattr(model.predict_sequence(seq, requested_outputs=[otype], ontology_terms=None), attr)
            except Exception as ex:                # noqa: BLE001
                print(f"predict failed ({type(ex).__name__}: {str(ex)[:200]}), try {attempt + 1}", flush=True)
                if attempt == 2:
                    raise

    for k, r in enumerate(mine.iter_rows(named=True)):
        lo = r["w_lo"]
        ref = g.codes(r["chrom"], lo, lo + args.context).astype(np.int64)
        alt = with_alt(ref, r["pos"] - lo, r["ref"], r["alt"])
        if alt is None:
            continue
        t0 = time.time()
        out = [predict(s) for s in (ref, alt)]
        times.append(time.time() - t0)
        if not md_checked:                         # the output's columns are the metadata dump's index_in_output
            md = out[0].metadata.reset_index(drop=True)
            want = pl.read_parquet(args.ag_dir / "meta" / "ag_human_tracks.parquet").filter(
                pl.col("output_type") == OUTPUT[args.head]).sort("index_in_output")["name"].to_list()
            assert list(md["name"])[:len(want)] == want[:len(md)], "AlphaGenome's track order differs from the dump"
            md_checked = True
        res = out[0].resolution
        for j, o in enumerate(out):
            v = np.asarray(o.values, dtype=np.float32)
            if binary:
                v = np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))
            per = readout(v, res, r["read"] - lo, r["flank"], binary)
            row = np.array([per[c].mean() if c else np.nan for c in cols], dtype=np.float32)
            (ref_out if j == 0 else alt_out)[k] = row
        done[k] = True
        if k % 200 == 0:
            print(f"site {k + 1}/{mine.height}, {times[-1]:.2f} s, own {watch.now} MiB (peak {watch.peak})", flush=True)
    from importlib.metadata import version  # noqa: E402

    kept = mine.filter(pl.Series(done)).drop("w_lo", "flank")
    dest.mkdir(parents=True, exist_ok=True)
    store_out = args.store
    if (args.store / "binned.json").exists():     # the reports read a track's biosample from the store's record by
        rec = json.loads((args.store / "binned.json").read_text())       # channel: a record of the kept ones only
        (dest / "channels").mkdir(exist_ok=True)
        (dest / "channels" / "binned.json").write_text(json.dumps(dict(
            ids=ids, tracks=[rec["tracks"][k] for k in matched], from_store=str(args.store)), indent=1))
        store_out = dest / "channels"
    info = dict(label=label, kind="AlphaGenome", source=f"alphagenome-{args.model}", step=-1, head=args.head,
                store=str(store_out), from_store=str(args.store), ids=ids, ag_output=OUTPUT[args.head], ag_columns=cols, channels_matched=len(matched),
                context=args.context, edge=args.edge, flank=args.flank, flank_col=args.flank_col, where=args.where,
                read_col=args.read_col, max_variants=args.max_variants, seed=args.seed, genome="hg38",
                variants=str(args.variants), dtype="AlphaGenome default", chroms=args.chroms, sites_in_table=n_all,
                sites_in_window=n_window, sites_scored=kept.height, ref_mismatch=int((~done).sum()),
                seconds=round(float(np.sum(times)), 1), seconds_per_site_median=round(float(np.median(times)), 3) if times else None,
                own_gpu_mib_peak=watch.peak, versions={p: version(p) for p in ("alphagenome", "alphagenome-research", "jax")},
                note="evaluation only; AlphaGenome units (summed over the flank's 128-bp bins), splice as logits")
    if n_sh > 1:
        info["shard"] = [i_sh, n_sh]
    kept.write_parquet(dest / "sites.parquet")
    np.save(dest / "ref.npy", ref_out[done])
    np.save(dest / "alt.npy", alt_out[done])
    (dest / "index.json").write_text(json.dumps(info, indent=1))
    print(f"done: {label}, {kept.height} sites, median {info['seconds_per_site_median']} s a site, peak {watch.peak} MiB",
          flush=True)


if __name__ == "__main__":
    main()
