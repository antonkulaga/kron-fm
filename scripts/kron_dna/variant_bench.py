"""Reference against alternative allele through a track head: the variant-effect scorer behind the allele-specific
binding benchmark (ADASTRA, ``prep_asb.py``) and any table of the same shape (MPRA saturation mutagenesis, eQTLs).

    uv run python scripts/kron_dna/variant_bench.py score OUT LABEL=CHECKPOINT [...] --variants T.parquet --head chiptf
        [--where "match = 'tf_cell'"] [--max-variants N] [--read-col COL] [--flank 192] [--context 131072]
        [--batch 1] [--dtype bf16|fp16|fp32] [--shard i/n] [--chunk 131072]
    uv run python scripts/kron_dna/variant_bench.py merge OUT LABEL --shards n       (after every --shard i/n)
    uv run python scripts/kron_dna/variant_bench.py report-asb OUT [--variants T.parquet]
    uv run python scripts/kron_dna/variant_bench.py report-mpra OUT | report-eqtl OUT | report-lentimpra OUT | report-mfass OUT

``score``: the table's distinct sites (``chrom``, ``pos`` 0-based, ``ref``, ``alt``, and the read position: ``pos``,
or ``--read-col``, e.g. a gene's TSS). One window of ``--context`` bases per site, centred between the variant and
the read position (128-bp grid), read twice: the assembly's sequence and the same with ``ref`` replaced by ``alt``
(an indel shifts what follows; the window keeps its length, cut or N-padded at its end). The head runs on the bins
around the read position; a site's readout is the predicted signal (``expm1`` of the head's log1p) summed over the
bins within ``--flank`` of it (``--flank-col``: each row's own), for **every** channel of the head's store (a label
head such as ``splice`` gives its highest logit there instead): ``ref.npy`` and ``alt.npy``,
``[sites, channels]``, with ``sites.parquet`` and the channel names in ``index.json``, so a report picks channels
afterwards. Sites whose ``ref`` is not the assembly's, or longer than 64 bases, are left out and counted.

``report-asb``: per row of the ASB table, the prediction is ``log2((alt + 1) / (ref + 1))`` averaged over the row's
channels (its TF in its cell type). Scored against the favoured allele: AUROC of the prediction for "alt binds
more", sign accuracy, and Spearman against the measured effect size; beside two baselines on the same rows, the
motif fold change (HOCOMOCO, in the table) and the same prediction averaged over every channel of the head (is the
TF's own channel better than a generic one). Per match tier, hg38 chr8/chr9 (held out) apart, with 95 % bootstrap
intervals.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import typer

from kron_core.paths import interim_dir
from kron_dna import evalkit as EK
from kron_dna import genome as G
from kron_dna import xheads as X

app = typer.Typer(add_completion=False)
BIN = 128
EPS = 1.0
PAIR_TEST = ["chr3", "chr10", "chr16"]      # prep_cf_pairs.py trains no counterfactual pair on these: an arm trained
PT = pl.col("chrom").is_in(PAIR_TEST)       # on its pairs is quoted on chr8/chr9 and on these ("pair test") only
CODE = {"A": 0, "C": 1, "G": 2, "T": 3, "N": 4}
KEY = ["chrom", "pos", "ref", "alt", "read"]
STORES = {"chiptf": "chip-tf-v1-bin128", "chiphr": "chip-histone-rest-v1-bin128", "chip492b": "chip-histone-core-v1-bin128",
          "dnase196b": "dnase-biosamples-v1-bin128", "rna462b": "rnaseq-stranded-v1-bin128", "splice": "splice-sites-v1"}


def codes_of(contigs: pl.DataFrame, bases: np.ndarray, chrom: str, lo: int, hi: int) -> np.ndarray:
    out = np.full(hi - lo, 4, dtype=np.int64)
    for r in contigs.filter((pl.col("chrom") == chrom) & (pl.col("start") < hi) & (pl.col("end") > lo)).iter_rows(named=True):
        a, b = max(lo, r["start"]), min(hi, r["end"])
        out[a - lo:b - lo] = bases[r["offset"] + a - r["start"]:r["offset"] + b - r["start"]]
    return out


def with_alt(seq: np.ndarray, at: int, ref: str, alt: str) -> np.ndarray | None:
    """``seq`` with ``ref`` at ``at`` replaced by ``alt``, at ``seq``'s length; None when ``seq`` does not hold ``ref``
    there."""
    r = np.array([CODE.get(c, 4) for c in ref.upper()], dtype=seq.dtype)
    if at < 0 or at + len(r) > len(seq) or not np.array_equal(seq[at:at + len(r)], r):
        return None
    a = np.array([CODE.get(c, 4) for c in alt.upper()], dtype=seq.dtype)
    new = np.concatenate([seq[:at], a, seq[at + len(r):]])
    if len(new) < len(seq):
        new = np.concatenate([new, np.full(len(seq) - len(new), 4, dtype=seq.dtype)])
    return new[:len(seq)]


def head_span(rel: int, flank: int, context: int, span: int = 0) -> tuple[int, int]:
    """The bases of the window a head is run over for a read at ``rel`` with ``flank``: by default one 128-bp cell
    either side of the flank's cells; with ``span`` (bases), that many centred on the read's cell, on the 128-bp grid,
    kept inside the window and never narrower than the default. A head with its own recurrence over the cells (a
    KronHead) sees in training the whole supervised span, so a narrow span at scoring time starves it."""
    lo = max(((rel - flank - BIN) // BIN) * BIN, 0)
    hi = min(((rel + flank + 2 * BIN) // BIN) * BIN, context)
    if span > hi - lo:
        c = (rel // BIN) * BIN + BIN // 2
        w = min((span // BIN) * BIN, context)
        a = min(max(((c - w // 2) // BIN) * BIN, 0), context - w)
        lo, hi = min(lo, a), max(hi, a + w)
    return lo, hi


def rc_codes(seq: np.ndarray) -> np.ndarray:
    """The reverse complement of base codes (A C G T = 0..3; N = 4 stays)."""
    return np.where(seq < 4, 3 - seq, seq)[..., ::-1].copy()


def from_rc(sig: np.ndarray, swap: np.ndarray) -> np.ndarray:
    """A head's output ``[B, rows, channels]`` over a reverse-complemented window, back on the forward strand: the
    rows reversed and each channel taken from its strand partner (itself when unstranded)."""
    return sig[:, ::-1][:, :, swap]


def sites_of(variants: Path, where: str, read_col: str, max_variants: int, seed: int, flank_col: str = "",
             flank: int = 0) -> pl.DataFrame:
    t = pl.read_parquet(variants)
    if "pos" not in t.columns and "position" in t.columns:      # prep_eqtl_finemap.py's name for it
        t = t.rename({"position": "pos"})
    if where:
        t = t.filter(pl.sql_expr(where))
    t = t.with_columns(read=pl.col(read_col).cast(pl.Int64) if read_col else pl.col("pos"),
                       flank=pl.col(flank_col).cast(pl.Int64) if flank_col else pl.lit(flank, dtype=pl.Int64))
    s = t.group_by(KEY).agg(pl.col("flank").max()).sort(KEY)
    if max_variants and s.height > max_variants:
        s = s[np.sort(np.random.default_rng(seed).choice(s.height, max_variants, replace=False))]
    return s.with_row_index("site")


def save(d: Path, sites: pl.DataFrame, ref: np.ndarray, alt: np.ndarray, info: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    sites.write_parquet(d / "sites.parquet")
    np.save(d / "ref.npy", ref)
    np.save(d / "alt.npy", alt)
    (d / "index.json").write_text(json.dumps(info, indent=1))


@app.command()
def score(out: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT"),
          variants: Path = typer.Option(..., help="a table with chrom, pos (0-based), ref, alt"),
          head: str = "chiptf", store_path: Path = typer.Option(None, "--store", help="the head's track store "
                                                                 "(default: the checkpoint's record, else the usual)"),
          where: str = typer.Option("", help="an SQL condition on the table's columns"),
          read_col: str = typer.Option("", help="the column of the read position (default: the variant's own)"),
          max_variants: int = 0, name: str = "hg38", context: int = 131072, edge: int = 4096, flank: int = 192,
          flank_col: str = typer.Option("", help="a column with each row's own flank (e.g. half an exon)"),
          batch: int = typer.Option(1, help="sites per forward (each is two sequences)"), seed: int = 0,
          ref_only: bool = typer.Option(False, help="read the reference only (a table of elements, as lentiMPRA's: "
                                                    "ref and alt empty); alt.npy is then ref.npy"),
          device: str = "cuda", dtype: str = typer.Option("bf16", help="bf16 | fp16 | fp32"),
          chunk: int = typer.Option(0, help="bases per encoder chunk (memory cap; 0: the whole window at once)"),
          context_id: int = typer.Option(0, help="the species id the model is given (a genome other than the first "
                                         "of the run: its id in the run record's species list)"),
          shard: str = typer.Option("", help="i/n: sites k % n == i only, written under OUT/shards/; then merge"),
          span: int = typer.Option(0, "--head-span", help="bases the head runs over around the read (default: one "
                                   "cell either side of the flank); the read-out stays the flank's cells"),
          both_strands: bool = typer.Option(False, help="also read the reverse-complemented window and average the "
                                            "two strands' outputs")) -> None:
    sh = EK.parse_shard(shard)
    src = interim_dir("genome", name)
    root = src.parent.parent
    sites = sites_of(variants, where, read_col, max_variants, seed, flank_col, flank)
    sites = sites.with_columns(w_lo=((pl.col("pos") + pl.col("read")) // 2 // BIN) * BIN - context // 2)
    inside = lambda c: (pl.col(c) >= pl.col("w_lo") + edge) & (pl.col(c) < pl.col("w_lo") + context - edge)
    n_all = sites.height
    lr, la = pl.col("ref").str.len_chars(), pl.col("alt").str.len_chars()
    sites = sites.filter(inside("pos") & inside("read") & (((lr <= 64) & (la <= 64)) | ((lr == la) & (lr <= 1024))))
    if sites.height < n_all:        # an indel over 64 bases shifts too much; a same-length block (several
        typer.echo(f"{n_all - sites.height} of {n_all} sites left out: outside the window's core or too long")   # substitutions) may be long
    mine = sites.filter(pl.col("site") % sh[1] == sh[0])
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    contigs = pl.read_parquet(src / "contigs.parquet")
    dev = torch.device(device)
    for item in checkpoints:
        label, ck = item.split("=", 1)
        dest = out / "pred" / label if sh[1] == 1 else out / "shards" / label / EK.tag(sh)
        if (dest / "index.json").exists():
            raise typer.BadParameter(f"{dest} exists; choose another label")
        model, state = G.load_checkpoint(ck)
        heads = [h[0] for h in model.config.xheads]
        if head not in heads:
            raise typer.BadParameter(f"{label}: no head {head!r} ({heads})")
        rec = (((state.get("run_record") or {}).get("xheads") or {}).get("stores") or {}).get(head, {})
        where_store = store_path or rec.get("path") or (root / "tracks" / name / STORES[head] if head in STORES else None)
        if where_store is None:
            raise typer.BadParameter(f"{label}: give --store for head {head!r}")
        store = X.open_store(str(where_store))
        binary = store.kind == "binary"                 # a label head (splice): logits, read as their maximum
        model = model.to(dev).eval()
        model.x_active = {head}
        if chunk and not EK.capped_ok(model):
            raise typer.BadParameter(f"{label}: --chunk needs a v2/v2l core without learned chunking")
        unit = 2 ** model.config.n_down
        value = store.kind == "value_binned"            # a reporter head: the predicted activity itself, signed
        consts = None if binary or value else store.consts(dev)
        n_ch = len(store.ids)

        swap = np.asarray(getattr(store, "swap", np.arange(n_ch)))[:n_ch]

        def signal(seqs: torch.Tensor, span: tuple[int, int]) -> np.ndarray:
            """[B, L] codes -> [B, bins of span, channels] predicted signal, the two strands' mean with
            ``--both-strands`` (logits, activities or signal, as the head reads)."""
            one = signal_one(seqs, span)
            if not both_strands:
                return one
            L = seqs.shape[1]
            rc = torch.where(seqs < 4, 3 - seqs, seqs).flip(-1)
            return (one + from_rc(signal_one(rc, (L - span[1], L - span[0])), swap)) / 2

        def signal_one(seqs: torch.Tensor, span: tuple[int, int]) -> np.ndarray:
            model.x_span = span
            ctx = (torch.full((len(seqs),), context_id, dtype=torch.long, device=dev)
                   if model.config.n_contexts > 0 else None)
            with torch.no_grad(), EK.autocast(dev, dtype):
                if chunk:
                    raw = torch.cat([EK.forward_capped(model, s, None if ctx is None else ctx[:1], span, chunk)[head]
                                     for s in seqs])
                else:
                    model(seqs, torch.zeros(len(seqs), seqs.shape[1] // unit, dtype=torch.long, device=dev), ctx)
                    raw = model.last_x[head]
            raw = raw.float()[..., :n_ch]
            if binary or value:
                return raw.cpu().numpy()
            p_log = X.signal_of(torch.nn.functional.softplus(raw), consts[1], consts[2])   # as xheads.eval_pair
            return torch.expm1(p_log.float()).clamp_min(0).cpu().numpy()

        ref_out = np.zeros((mine.height, n_ch), np.float32)
        alt_out = np.zeros((mine.height, n_ch), np.float32)
        done = np.zeros(mine.height, bool)
        pend: list = []
        t0 = time.time()

        def flush() -> None:
            if not pend:
                return
            span = pend[0][3]
            n_seq = 1 if ref_only else 2
            seqs = torch.from_numpy(np.stack([s for p in pend for s in (p[1], p[2])[:n_seq]])).to(dev)
            sig = signal(seqs, span)
            res = (span[1] - span[0]) // sig.shape[1]         # bases per row of the head's output
            for j, (k, _, _, _, rel, fl) in enumerate(pend):
                a, b = max((rel - fl - span[0]) // res, 0), (rel + fl - span[0]) // res + 1
                # a track head's signal summed over the flank, in units of 128-bp cells whatever the head's own cell
                # (7 Dec: a head at 32 bp gives four rows where one was, and the plain sum of rows was four times
                # larger, which moves log2((alt + EPS) / (ref + EPS)); at 128 bp the factor is 1, as before)
                # a value head: the mean over the flank's cells (an activity, not a count: nothing to sum)
                pool = ((lambda v: v.max(0)) if binary else (lambda v: v.mean(0)) if value
                        else (lambda v: v.sum(0) * (res / BIN)))
                ref_out[k], alt_out[k] = pool(sig[n_seq * j, a:b]), pool(sig[n_seq * j + n_seq - 1, a:b])
                done[k] = True
            pend.clear()

        for k, r in enumerate(mine.iter_rows(named=True)):
            lo = r["w_lo"]
            ref = codes_of(contigs, bases, r["chrom"], lo, lo + context)
            alt = with_alt(ref, r["pos"] - lo, r["ref"], r["alt"])
            if alt is None:
                continue
            rel, fl = r["read"] - lo, r["flank"]
            s_lo, s_hi = head_span(rel, fl, context, span)
            if pend and (pend[0][3] != (s_lo, s_hi) or len(pend) >= batch):
                flush()
            pend.append((k, ref, alt, (s_lo, s_hi), rel, fl))
            if k % 500 == 0:
                typer.echo(f"{label}: site {k + 1}/{mine.height}, {time.time() - t0:.0f} s")
        flush()
        kept = mine.filter(pl.Series(done)).drop("w_lo", "flank")
        info = dict(label=label, source=str(ck), step=int(state.get("step", -1)), head=head, store=str(store.path),
                    ids=list(store.ids), kind=store.kind, context=context, edge=edge, flank=flank, flank_col=flank_col,
                    where=where, read_col=read_col, head_span=span, both_strands=both_strands,
                    max_variants=max_variants, seed=seed, genome=name, context_id=context_id, ref_only=ref_only, variants=str(variants), dtype=dtype, chunk=chunk,
                    sites_in_table=n_all, sites_in_window=sites.height, sites_scored=kept.height,
                    ref_mismatch=int((~done).sum()), seconds=round(time.time() - t0, 1),
                    commit=((state.get("run_record") or {}).get("source") or {}).get("commit"))
        if sh[1] > 1:
            info["shard"] = list(sh)
        save(dest, kept, ref_out[done], alt_out[done], info)
        typer.echo(f"{label}: {kept.height} sites ({info['ref_mismatch']} with another reference base) in "
                   f"{time.time() - t0:.0f} s -> {dest}")
        del model
        torch.cuda.empty_cache() if dev.type == "cuda" else None


@app.command()
def merge(out: Path, label: str, shards: int = typer.Option(..., help="n, as in --shard i/n")) -> None:
    """Joins the n shards of LABEL into pred/LABEL (refuses while one is missing or they disagree on settings)."""
    parts = [out / "shards" / label / f"{i}-of-{shards}" for i in range(shards)]
    missing = [p.name for p in parts if not (p / "index.json").exists()]
    if missing:
        raise typer.BadParameter(f"{label}: {len(missing)} of {shards} shards missing: {missing[:5]}")
    infos = [json.loads((p / "index.json").read_text()) for p in parts]
    for k in ("source", "step", "head", "ids", "context", "edge", "flank", "flank_col", "where", "read_col", "max_variants", "seed",
              "variants", "dtype", "sites_in_window"):
        if len({json.dumps(i.get(k)) for i in infos}) > 1:
            raise typer.BadParameter(f"{label}: shards differ in {k}")
    dest = out / "pred" / label
    if (dest / "index.json").exists():
        raise typer.BadParameter(f"{dest} exists")
    sites = pl.concat([pl.read_parquet(p / "sites.parquet") for p in parts])
    if sites["site"].n_unique() != sites.height:
        raise typer.BadParameter(f"{label}: a site is in two shards")
    order = np.argsort(sites["site"].to_numpy(), kind="stable")
    arr = lambda nm: np.concatenate([np.load(p / nm) for p in parts])[order]
    info = dict(infos[0], shards=shards, **{k: sum(i[k] for i in infos) for k in ("sites_scored", "ref_mismatch", "seconds")})
    info.pop("shard", None)
    save(dest, sites[order], arr("ref.npy"), arr("alt.npy"), info)
    typer.echo(f"{label}: {shards} shards, {sites.height} sites -> {dest}")


# ------------------------------------------------------------------------------------------------ the ASB report

def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve, ties at half (the Mann-Whitney statistic). A row with no score (NaN: a model that
    was not asked there) is left out, never ranked."""
    score, y = finite(score, y)
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if not n1 or not n0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    s = score[order]
    rank = np.empty(len(s))
    edges = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        rank[order[a:b]] = (a + b + 1) / 2
    return float((rank[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def nanmean_rows(x: np.ndarray) -> np.ndarray:
    """Each row's mean over the channels that have a value (a model asked in some cells only leaves the rest NaN);
    NaN where a row has none."""
    n = np.isfinite(x).sum(1)
    return np.where(n > 0, np.nansum(x, 1) / np.maximum(n, 1), np.nan).astype(np.float64)


def finite(score: np.ndarray, *others: np.ndarray) -> tuple:
    """The rows whose score is a number, of ``score`` and of each of ``others``."""
    ok = np.isfinite(np.asarray(score, np.float64))
    return (np.asarray(score)[ok], *(np.asarray(o)[ok] for o in others))


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks from 1, tied values sharing their mean rank (so a constant column ranks flat, whatever its order)."""
    order = np.argsort(x, kind="stable")
    s, rank = x[order], np.empty(len(x))
    edges = np.flatnonzero(np.r_[True, s[1:] != s[:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        rank[order[a:b]] = (a + b + 1) / 2
    return rank


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's correlation with tied ranks averaged, over the rows where both are numbers; NaN when either
    side is constant or fewer than 3 rows are left."""
    a, b = finite(a, b)
    b, a = finite(b, a)
    if len(a) < 3:
        return float("nan")
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def ci(fn, n: int, n_boot: int, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def same_rows(frames: list, scores: tuple) -> list:
    """Each prediction's rows cut to those every prediction has with a score, so the models of one report are ranked
    on the same rows. A row is known by its columns in the benchmark's table (all the columns the frames share, the
    scores and the row's place in a prediction apart). ``scores``: the columns that must be finite where a frame
    holds them."""
    if len(frames) < 2:
        return frames
    skip = {*scores, "at", "pred_any", "pred_own"}
    cols = sorted(set.intersection(*(set(f.columns) for f in frames)) - skip)
    keyed, common = [], None
    for f in frames:
        f = f.with_columns(_row=f.select(cols).hash_rows(seed=0))
        have = [c for c in scores if c in f.columns and f[c].dtype.is_float() and f[c].null_count() < max(f.height, 1)]
        ok = f.filter(pl.all_horizontal([pl.col(c).is_finite() for c in have])) if have else f
        k = set(ok["_row"].to_list())
        common = k if common is None else common & k
        keyed.append(f)
    if not common:
        raise typer.BadParameter("--same-rows: no row has a score from every model here (a fold model covers its own "
                                 "chromosomes only): name the models to compare with --labels")
    return [f.filter(pl.col("_row").is_in(list(common))).drop("_row") for f in keyed]


LABELS = "a regular expression: only the predictions under OUT/pred whose label it finds are read"
SAME = "every model is read on the rows that every model under OUT/pred has a score for (the report's name gains .same-rows)"


def paired_ci(fn, a: np.ndarray, b: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """The difference ``fn(a, y) - fn(b, y)`` of two models on the same rows, with a 95% interval from resampling
    whole groups (loci: every measurement of one variant stays together) with replacement, the same draw for both
    models. A draw on which the metric is undefined (one class only) is counted, not used."""
    ids, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(ids)))]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        i = np.concatenate([order[starts[g]:starts[g + 1]] for g in pick])
        diffs.append(fn(a[i], y[i]) - fn(b[i], y[i]))
    d = np.array(diffs)
    ok = np.isfinite(d)
    lo, hi = (np.percentile(d[ok], [2.5, 97.5]) if ok.any() else (np.nan, np.nan))
    return dict(a=fn(a, y), b=fn(b, y), diff=fn(a, y) - fn(b, y), ci=[float(lo), float(hi)], rows=int(len(y)),
                groups=int(len(ids)), n_boot=n_boot, seed=seed, undefined_draws=int((~ok).sum()))


@app.command("compare-asb")
def compare_asb(out: Path, a: str, b: str, variants: Path = typer.Option(None, help="the ASB table (default: A's)"),
                same_channels_as: str = typer.Option("", help="as report-asb"), n_boot: int = 1000, seed: int = 0) -> None:
    """Two predictions under OUT/pred on the rows both have a score for: the AUROC of each, their difference and its
    95% interval from resampling whole variants (chrom, pos, ref, alt), per tier of the table and for chr8/chr9."""
    da, db = out / "pred" / a, out / "pred" / b
    t = pl.read_parquet(variants or Path(json.loads((da / "index.json").read_text())["variants"]))
    if same_channels_as:
        keep = list(json.loads((out / "pred" / same_channels_as / "index.json").read_text())["ids"])
        t = (t.with_columns(pl.col("channels").list.eval(pl.element().filter(pl.element().is_in(keep))))
             .filter(pl.col("channels").list.len() > 0))
    ra, rb = same_rows([asb_rows(da, t), asb_rows(db, t)], ("pred",))
    cols = [c for c in ra.columns if c not in ("pred", "pred_any", "at")]
    ra = ra.with_columns(_row=ra.select(cols).hash_rows(seed=0)).sort("_row", "at")
    rb = rb.with_columns(_row=rb.select(cols).hash_rows(seed=0)).sort("_row", "at")
    r = ra.with_columns(other=rb["pred"])
    table = []
    for tier in r["match"].unique().sort():
        for nm, s in ((f"{tier}", r.filter(pl.col("match") == tier)),
                      (f"{tier}, chr8/chr9 (held out)", r.filter((pl.col("match") == tier) & pl.col("held_out")))):
            if s.height < 20:
                continue
            g = s.select(pl.concat_str(["chrom", "pos", "ref", "alt"], separator=":"))[:, 0].to_numpy()
            row = dict(a=a, b=b, subset=nm) | {k: v for k, v in paired_ci(
                auroc, s["pred"].to_numpy(), s["other"].to_numpy(), (s["side"] == "alt").to_numpy(), g, n_boot, seed).items() if k not in ("a", "b")}
            row |= dict(auroc_a=auroc(s["pred"].to_numpy(), (s["side"] == "alt").to_numpy()),
                        auroc_b=auroc(s["other"].to_numpy(), (s["side"] == "alt").to_numpy()))
            table.append(row)
            typer.echo(f"{nm:34s} rows={row['rows']:6d} loci={row['groups']:6d} {a}={row['auroc_a']:.3f} {b}={row['auroc_b']:.3f} "
                       f"diff={row['diff']:+.4f} [{row['ci'][0]:+.4f}, {row['ci'][1]:+.4f}] undefined draws {row['undefined_draws']}")
    (out / f"compare_asb.{a}.vs.{b}.json").write_text(json.dumps(table, indent=1))


def preds(out: Path, labels: str) -> list:
    return [d for d in sorted((out / "pred").iterdir()) if (d / "index.json").exists() and re.search(labels, d.name)]


def asb_rows(d: Path, table: pl.DataFrame) -> pl.DataFrame:
    """The ASB table's rows a prediction covers, with ``pred`` (the row's own channels) and ``pred_any`` (every
    channel of the head)."""
    info = json.loads((d / "index.json").read_text())
    at = {c: i for i, c in enumerate(info["ids"])}
    sites = pl.read_parquet(d / "sites.parquet").with_row_index("at")
    delta = np.log2((np.load(d / "alt.npy") + EPS) / (np.load(d / "ref.npy") + EPS))
    t = table.join(sites.filter(pl.col("read") == pl.col("pos")).select("chrom", "pos", "ref", "alt", "at"),
                   on=["chrom", "pos", "ref", "alt"])
    rows, chans = t["at"].to_numpy(), t["channels"].to_list()
    pred = np.array([delta[r, [at[c] for c in ch if c in at]].mean() if any(c in at for c in ch) else np.nan
                     for r, ch in zip(rows, chans)])
    t = t.with_columns(pred=pl.Series(pred), pred_any=pl.Series(nanmean_rows(delta[rows])))
    return t.filter(pl.col("pred").is_not_nan())


@app.command("report-asb")
def report_asb(out: Path, variants: Path = typer.Option(None, help="the ASB table (default: the one scored)"),
               n_boot: int = 200, min_rows: int = 20,
               same_channels_as: str = typer.Option("", help="a label under OUT/pred (e.g. AlphaGenome's): every "
                                                    "source is read on its channels only, and on the rows that have "
                                                    "one of them, so two models rank on the same rows"),
               same: bool = typer.Option(False, "--same-rows", help=SAME),
                labels: str = typer.Option("", help=LABELS)) -> None:
    lines, table = [], []
    keep = None
    if same_channels_as:
        keep = set(json.loads((out / "pred" / same_channels_as / "index.json").read_text())["ids"])
    dirs, frames = preds(out, labels), []
    for d in dirs:
        src = variants or Path(json.loads((d / "index.json").read_text())["variants"])
        t = pl.read_parquet(src)
        if keep is not None:
            t = (t.with_columns(pl.col("channels").list.eval(pl.element().filter(pl.element().is_in(list(keep)))))
                 .filter(pl.col("channels").list.len() > 0))
        frames.append(asb_rows(d, t))
    if same:
        frames = same_rows(frames, ("pred",))
    for d, r in zip(dirs, frames):
        subsets = []
        for tier in r["match"].unique().sort():
            s = r.filter(pl.col("match") == tier)
            subsets += [(f"{tier}", s), (f"{tier}, chr8/chr9 (held out)", s.filter("held_out")),
                        (f"{tier}, chr3/chr10/chr16 (pair test)", s.filter(PT)),
                        (f"{tier}, other chromosomes", s.filter(~pl.col("held_out"))),
                        (f"{tier}, with a motif hit", s.filter(pl.col("motif_conc") != "No Hit")),
                        (f"{tier}, no motif hit", s.filter(pl.col("motif_conc") == "No Hit"))]
        for nm, s in subsets:
            if s.height < min_rows:
                continue
            y = (s["side"] == "alt").to_numpy()
            eff = s["effect"].to_numpy()
            row = dict(label=d.name, subset=nm, rows=s.height, alt_side=float(y.mean()))
            scores = {"model": s["pred"].to_numpy(), "any_channel": s["pred_any"].to_numpy()}
            for k, v in scores.items():
                row[f"{k}_auroc"] = auroc(v, y)
                row[f"{k}_auroc_ci"] = ci(lambda i: auroc(v[i], y[i]), len(y), n_boot)
                row[f"{k}_sign"] = float(((v > 0) == y)[v != 0].mean()) if (v != 0).any() else float("nan")
                row[f"{k}_spearman"] = spearman(v, eff)
            m = s.filter(pl.col("motif_fc").is_not_null())
            if m.height >= min_rows:
                ym, fc = (m["side"] == "alt").to_numpy(), m["motif_fc"].to_numpy()
                row |= dict(motif_rows=m.height, motif_auroc=auroc(fc, ym), motif_spearman=spearman(fc, m["effect"].to_numpy()),
                            model_auroc_on_motif_rows=auroc(m["pred"].to_numpy(), ym))
            table.append(row)
            lines.append(f"{d.name:20s} {nm:36s} n={s.height:6d} alt={row['alt_side']:.2f} "
                         f"model={row['model_auroc']:.3f}[{row['model_auroc_ci'][0]:.3f},{row['model_auroc_ci'][1]:.3f}] "
                         f"rho={row['model_spearman']:.3f} any={row['any_channel_auroc']:.3f} "
                         f"motif={row.get('motif_auroc', float('nan')):.3f}")
    name = "report_asb" + (f".same-as-{same_channels_as}" if same_channels_as else "") + (".same-rows" if same else "") + ".json"
    (out / name).write_text(json.dumps(table, indent=1))
    typer.echo("\n".join(lines))


# ------------------------------------------------------------------------------------------------ the MPRA report

def norm(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())


@app.command("report-mpra")
def report_mpra(out: Path, variants: Path = typer.Option(None, help="prep_mpra_satmut.py's table (default: the one "
                                                                    "scored)"), min_rows: int = 50) -> None:
    """Per experiment (an element in a cell line), Pearson and Spearman between the measured effect on expression and
    the head's predicted change at the element, over the variants with >= 10 barcodes: the mean over all channels of
    ``log2((alt + 1) / (ref + 1))``, and the same over the channels of the experiment's own cell line where the
    store has it."""
    lines, table = [], []
    for d in sorted((out / "pred").iterdir()):
        if not (d / "index.json").exists():
            continue
        info = json.loads((d / "index.json").read_text())
        t = pl.read_parquet(variants or Path(info["variants"])).filter("confident")
        sites = pl.read_parquet(d / "sites.parquet").with_row_index("at")
        delta = np.log2((np.load(d / "alt.npy") + EPS) / (np.load(d / "ref.npy") + EPS))
        t = t.join(sites.select("chrom", "pos", "ref", "alt", "at", centre="read"), on=["chrom", "pos", "ref", "alt", "centre"])
        meta = Path(info["store"]) / "binned.json"
        tracks = json.loads(meta.read_text())["tracks"] if meta.exists() else []
        cells: dict = {}
        for k, tr in enumerate(tracks):
            cells.setdefault(norm(str(tr.get("biosample", ""))), []).append(k)
        per = []
        for (exp,), s in t.group_by("experiment", maintain_order=True):
            if s.height < min_rows:
                continue
            y, rows = s["effect"].to_numpy(), s["at"].to_numpy()
            own = cells.get(norm(s["cell"][0]), [])
            row = dict(label=d.name, head=info["head"], experiment=exp, element=s["element"][0], kind=s["kind"][0],
                       cell=s["cell"][0], primary=bool(s["primary"][0]), held_out=bool(s["held_out"][0]),
                       pair_test=s["chrom"][0] in PAIR_TEST, variants=s.height,
                       own_channels=len(own))
            for k, v in (("all", delta[rows].mean(1)), ("own", delta[rows][:, own].mean(1) if own else None)):
                if v is not None:
                    row[f"pearson_{k}"] = float(np.corrcoef(v, y)[0, 1]) if v.std() > 0 else float("nan")
                    row[f"spearman_{k}"] = spearman(v, y)
            per.append(row)
        table += per
        prim = [r for r in per if r["primary"]]
        for nm, rs in (("primary experiments", prim), ("promoters", [r for r in prim if r["kind"] == "promoter"]),
                       ("enhancers", [r for r in prim if r["kind"] == "enhancer"]),
                       ("chr8/chr9 (held out)", [r for r in prim if r["held_out"]]),
                       ("chr3/10/16 (pair test)", [r for r in prim if r["pair_test"]]),
                       ("with own cell line", [r for r in prim if r["own_channels"]])):
            if rs:
                mean = lambda k: float(np.mean(v)) if (v := [r[k] for r in rs if np.isfinite(r.get(k, np.nan))]) else float("nan")
                lines.append(f"{d.name:24s} {nm:22s} n={len(rs):2d} pearson={mean('pearson_all'):.3f} "
                             f"spearman={mean('spearman_all'):.3f} own: pearson={mean('pearson_own'):.3f} "
                             f"spearman={mean('spearman_own'):.3f}")
        lines += [f"{d.name:24s}   {r['experiment']:14s} {r['cell']:10s} n={r['variants']:5d} pearson={r['pearson_all']:.3f} "
                  f"spearman={r['spearman_all']:.3f}" + (f" own({r['own_channels']})={r['pearson_own']:.3f}" if r["own_channels"] else "")
                  for r in per]
    (out / "report_mpra.json").write_text(json.dumps(table, indent=1))
    typer.echo("\n".join(lines))


@app.command("report-hsub")
def report_hsub(out: Path, variants: Path = typer.Option(None, help="prep_hsub_mpra.py's table (default: the one scored)"),
                cells: str = typer.Option("^H9$|neural progenitor|neuronal stem|neurosphere", help="regex on a track's "
                                          "biosample: the assay's cell type"), n_boot: int = 200, min_rows: int = 20,
                same: bool = typer.Option(False, "--same-rows", help=SAME),
                labels: str = typer.Option("", help=LABELS)) -> None:
    """Human-versus-chimpanzee fragments (``prep_hsub_mpra.py``; scored with ``--read-col centre --flank-col half``):
    the head's predicted change, the mean over channels of ``log2((alt + 1) / (ref + 1))`` at the fragment, against
    the measured chimp-over-human effect. Over the confident fragments Pearson and Spearman; over the differential
    ones (fdr < 0.05) the AUROC of the direction as well. All channels, and those of the assay's cell type
    (``--cells``); chr8/chr9 and single-substitution fragments apart."""
    lines, table = [], []
    dirs, frames, infos, owns = preds(out, labels), [], [], []
    for d in dirs:
        info = json.loads((d / "index.json").read_text())
        t = pl.read_parquet(variants or Path(info["variants"])).filter("confident")
        sites = pl.read_parquet(d / "sites.parquet").with_row_index("at")
        if info.get("kind") == "value_binned":        # a reporter head predicts log2 activity: the change is a difference
            delta = np.load(d / "alt.npy") - np.load(d / "ref.npy")
        else:
            delta = np.log2((np.load(d / "alt.npy") + EPS) / (np.load(d / "ref.npy") + EPS))
        t = t.join(sites.select("chrom", "pos", "ref", "alt", "at", centre="read"), on=["chrom", "pos", "ref", "alt", "centre"])
        meta = Path(info["store"]) / "binned.json"
        tracks = json.loads(meta.read_text())["tracks"] if meta.exists() else []
        if info.get("kind") == "value_binned":        # its channels are cell lines, named by their ids
            tracks = [dict(biosample=i) for i in info["ids"]]
        own = [k for k, tr in enumerate(tracks) if re.search(cells, str(tr.get("biosample", "")))]
        rows = t["at"].to_numpy()
        t = t.with_columns(pred_all=pl.Series(nanmean_rows(delta[rows])),
                           pred_own=pl.Series(delta[rows][:, own].mean(1).astype(np.float64)) if own else pl.lit(None, dtype=pl.Float64))
        frames.append(t); infos.append(info); owns.append(own)
    if same:
        frames = same_rows(frames, ("pred_all", "pred_own"))
    for d, t, info, own in zip(dirs, frames, infos, owns):
        subsets = [("confident", t), ("differential", t.filter("differential")),
                   ("differential, chr8/chr9", t.filter(pl.col("differential") & pl.col("held_out"))),
                   ("differential, chr3/10/16 (pair test)", t.filter(pl.col("differential") & PT)),
                   ("differential, other chrom.", t.filter(pl.col("differential") & ~pl.col("held_out"))),
                   ("differential, 1 substitution", t.filter(pl.col("differential") & (pl.col("n_subs") == 1))),
                   ("differential, top 200 by |t|", t.filter("differential").sort(pl.col("t").abs(), descending=True).head(200))]
        for nm, s in subsets:
            if s.height < min_rows:
                continue
            y = s["effect"].to_numpy()
            row = dict(label=d.name, head=info["head"], subset=nm, fragments=s.height, own_channels=len(own))
            for k in ("all", "own") if own else ("all",):
                v = s[f"pred_{k}"].to_numpy()
                row[f"pearson_{k}"] = float(np.corrcoef(v, y)[0, 1]) if v.std() > 0 else float("nan")
                row[f"spearman_{k}"] = spearman(v, y)
                if nm != "confident":
                    row[f"auroc_{k}"] = auroc(v, y > 0)
                    row[f"auroc_{k}_ci"] = ci(lambda i: auroc(v[i], y[i] > 0), len(y), n_boot)
            table.append(row)
            lines.append(f"{d.name:20s} {nm:30s} n={s.height:6d} " + " ".join(
                f"{k}: r={row[f'pearson_{k}']:.3f} rho={row[f'spearman_{k}']:.3f}"
                + (f" auroc={row[f'auroc_{k}']:.3f}[{row[f'auroc_{k}_ci'][0]:.3f},{row[f'auroc_{k}_ci'][1]:.3f}]" if f"auroc_{k}" in row else "")
                for k in (("all", "own") if own else ("all",))) + f" (own channels {len(own)})")
    (out / ("report_hsub.same-rows.json" if same else "report_hsub.json")).write_text(json.dumps(table, indent=1))
    typer.echo("\n".join(lines))


# ------------------------------------------------------------------------------------------------ the eQTL report

@app.command("report-eqtl")
def report_eqtl(out: Path, variants: Path = typer.Option(None, help="prep_eqtl_finemap.py's table (default: the one "
                                                                    "scored)"), n_boot: int = 200) -> None:
    """Fine-mapped eQTLs (``label`` 1) against their matched negatives (0), scored with ``--read-col tss`` on the
    RNA head: a variant's score is the mean over the gene strand's channels of ``|log2((alt + 1) / (ref + 1))|`` at
    the TSS (unsigned: the table has no direction). AUROC, average precision, and the share of pairs whose positive
    outscores its negative; chr8/chr9 apart; distance to the TSS as the baseline (matched, so near chance)."""
    lines, table = [], []
    for d in sorted((out / "pred").iterdir()):
        if not (d / "index.json").exists():
            continue
        info = json.loads((d / "index.json").read_text())
        t = pl.read_parquet(variants or Path(info["variants"]))
        t = t.rename({"position": "pos"}) if "pos" not in t.columns else t
        sites = pl.read_parquet(d / "sites.parquet").with_row_index("at")
        mag = np.abs(np.log2((np.load(d / "alt.npy") + EPS) / (np.load(d / "ref.npy") + EPS)))
        ids = info["ids"]
        by = {"+": [k for k, c in enumerate(ids) if c.endswith("_P")], "-": [k for k, c in enumerate(ids) if c.endswith("_M")]}
        t = t.join(sites.select("chrom", "pos", "ref", "alt", "at", tss="read"), on=["chrom", "pos", "ref", "alt", "tss"])
        score = np.array([mag[a, by[s] or slice(None)].mean() for a, s in zip(t["at"].to_numpy(), t["strand"].to_list())])
        t = t.with_columns(score=pl.Series(score))
        for nm, s in (("all", t), ("chr8/chr9 (held out)", t.filter("held_out")), ("chr3/chr10/chr16 (pair test)", t.filter(PT)),
                      ("other chromosomes", t.filter(~pl.col("held_out"))),
                      ("within 10 kb of the TSS", t.filter(pl.col("distance").abs() <= 10_000)),
                      ("beyond 10 kb", t.filter(pl.col("distance").abs() > 10_000))):
            y = (s["label"] == 1).to_numpy()
            if y.sum() < 10 or (~y).sum() < 10:
                continue
            v, dist = s["score"].to_numpy(), -np.abs(s["distance"].to_numpy()).astype(float)
            pr = s.group_by("pair").agg(p=pl.col("score").filter(pl.col("label") == 1).max(),
                                        q=pl.col("score").filter(pl.col("label") == 0).max()).drop_nulls()
            row = dict(label=d.name, head=info["head"], context=info["context"], subset=nm, variants=s.height,
                       positives=int(y.sum()), auroc=auroc(v, y), auroc_ci=ci(lambda i: auroc(v[i], y[i]), len(y), n_boot),
                       ap=ap(v, y), chance=float(y.mean()), distance_auroc=auroc(dist, y), pairs=pr.height,
                       pair_wins=float(((pr["p"] > pr["q"]).sum() + 0.5 * (pr["p"] == pr["q"]).sum()) / max(pr.height, 1)))
            table.append(row)
            lines.append(f"{d.name:20s} {nm:26s} n={s.height:6d} pos={row['positives']:5d} auroc={row['auroc']:.3f}"
                         f"[{row['auroc_ci'][0]:.3f},{row['auroc_ci'][1]:.3f}] ap={row['ap']:.3f} (chance {row['chance']:.3f}) "
                         f"pair wins={row['pair_wins']:.3f} of {pr.height} distance auroc={row['distance_auroc']:.3f}")
    (out / "report_eqtl.json").write_text(json.dumps(table, indent=1))
    typer.echo("\n".join(lines))


# ------------------------------------------------------------------------------------------------ the lentiMPRA report

def ridge_cv(x: np.ndarray, y: np.ndarray, fold: np.ndarray, lam: float = 100.0) -> np.ndarray:
    """Out-of-fold ridge predictions of ``y`` from ``x`` (standardised on each training part), by the given folds."""
    out = np.full(len(y), np.nan)
    for f in np.unique(fold):
        te = fold == f
        mu, sd = x[~te].mean(0), x[~te].std(0) + 1e-6
        a, b = (x[~te] - mu) / sd, (x[te] - mu) / sd
        w = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ (y[~te] - y[~te].mean()))
        out[te] = b @ w + y[~te].mean()
    return out


@app.command("report-lentimpra")
def report_lentimpra(out: Path, variants: Path = typer.Option(None, help="prep_lentimpra.py's table (default: the one "
                                                                         "scored)"), lam: float = 100.0,
                     also: list[Path] = typer.Option([], help="other OUT folders with the same label's predictions "
                                                              "from other heads: one more probe on all heads' channels")) -> None:
    """lentiMPRA activity of native 200-bp elements (Agarwal et al. 2025) against the head's prediction at their
    place in the genome (scored with ``--ref-only``), per cell line: Pearson of the measured ``log2(RNA/DNA)`` with
    (a) the mean ``log1p`` signal over the cell line's own channels, where the store has them, and (b) a ridge probe
    on every channel's ``log1p`` signal, fitted out-of-fold on the paper's ten folds (their Table S6 gives Enformer,
    Sei and MPRALegNet on the same folds). chr8/chr9 elements apart (probe fitted on the others). A table with a
    ``group`` column (``prep_exp_starr.py``: enhancer and promoter strengths) is reported per cell line and group.
    With ``--also OUT2 [--also OUT3 ...]`` (the same elements scored with other heads under the same label) a
    second line per cell line gives the probe on all those heads' channels together, on the elements every head
    has."""
    lines, table = [], []
    for d in sorted((out / "pred").iterdir()):
        if not (d / "index.json").exists():
            continue
        info = json.loads((d / "index.json").read_text())
        t = pl.read_parquet(variants or Path(info["variants"])).filter(pl.col("activity").is_not_null())
        sites = pl.read_parquet(d / "sites.parquet").with_row_index("at")
        x_all = np.log1p(np.load(d / "ref.npy")).astype(np.float64)
        t = t.join(sites.select("chrom", "pos", "at"), on=["chrom", "pos"])
        meta = Path(info["store"]) / "binned.json"
        tracks = json.loads(meta.read_text())["tracks"] if meta.exists() else []
        if "group" not in t.columns:                      # prep_exp_starr.py's table: enhancers and promoters apart
            t = t.with_columns(group=pl.lit(""))
        runs = [(info["head"], t, [(x_all, "at")], tracks)]
        if also:                                          # every head's channels side by side
            tj, parts, heads = t, [(x_all, "at")], [info["head"]]
            for k, o in enumerate(also):
                dd = o / "pred" / d.name
                heads.append(json.loads((dd / "index.json").read_text())["head"])
                tj = tj.join(pl.read_parquet(dd / "sites.parquet").with_row_index(f"at{k}").select("chrom", "pos", f"at{k}"),
                             on=["chrom", "pos"])
                parts.append((np.log1p(np.load(dd / "ref.npy")).astype(np.float64), f"at{k}"))
            runs.append(("+".join(heads), tj, parts, []))
        for head, tt, parts, trk in runs:
          for (cell, group), s in tt.group_by("cell", "group", maintain_order=True):
            y, x = s["activity"].to_numpy(), np.concatenate([xa[s[c].to_numpy()] for xa, c in parts], 1)
            own = [k for k, tr in enumerate(trk) if norm(str(tr.get("biosample", ""))) == norm(cell)]
            held = s["held_out"].to_numpy()
            oof = ridge_cv(x, y, s["fold"].to_numpy(), lam)
            pear = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")
            row = dict(label=d.name, head=head, channels=x.shape[1], cell=cell, group=group, elements=s.height, own_channels=len(own),
                       probe_pearson=pear(oof, y), probe_by_fold=[pear(oof[s["fold"].to_numpy() == f], y[s["fold"].to_numpy() == f])
                                                                  for f in sorted(set(s["fold"].to_list()))],
                       own_pearson=pear(x[:, own].mean(1), y) if own else None, held_out=int(held.sum()))
            if held.sum() > 50:                          # the probe fitted on the other chromosomes
                ho = ridge_cv(x, y, held.astype(int), lam)
                row["probe_pearson_held_out"] = pear(ho[held], y[held])
            pt = s["chrom"].is_in(PAIR_TEST).to_numpy()
            if pt.sum() > 50:                            # likewise for the pair-test chromosomes
                row["probe_pearson_pair_test"] = pear(ridge_cv(x, y, pt.astype(int), lam)[pt], y[pt])
            table.append(row)
            lines.append(f"{d.name:20s} {cell:6s} {group:9s} n={s.height:6d} probe={row['probe_pearson']:.3f} "
                         f"held-out chr8/chr9={row.get('probe_pearson_held_out', float('nan')):.3f} "
                         f"pair-test chr3/10/16={row.get('probe_pearson_pair_test', float('nan')):.3f} "
                         + (f"own({len(own)})={row['own_pearson']:.3f}" if own else "own: none") + f"  [{head}, {x.shape[1]} channels]")
    (out / "report_lentimpra.json").write_text(json.dumps(table, indent=1))
    typer.echo("\n".join(lines))


# ------------------------------------------------------------------------------------------------ the MFASS report

@app.command("report-mfass")
def report_mfass(out: Path, variants: Path = typer.Option(None, help="prep_mfass.py's table (default: the one scored)"),
                 n_boot: int = 200, same: bool = typer.Option(False, "--same-rows", help=SAME),
                labels: str = typer.Option("", help=LABELS)) -> None:
    """Splice-disrupting variants (MFASS, or Vex-seq's table from ``prep_vexseq.py``; ``sdv``: dPSI <= -0.5) from the splice head, scored with ``--head splice
    --read-col exon_mid --flank-col half``: a variant's prediction is the change (alt - ref) of the exon's acceptor
    and donor logits (each the highest of its strand's channel over the exon and 3 bases beyond), averaged. Average
    precision and AUROC of the predicted loss for ``sdv``, Spearman with the measured dPSI; per region, chr8/chr9
    apart."""
    lines, table = [], []
    dirs, frames = preds(out, labels), []
    for d in dirs:
        info = json.loads((d / "index.json").read_text())
        ch = {c: k for k, c in enumerate(info["ids"])}
        t = pl.read_parquet(variants or Path(info["variants"]))
        sites = pl.read_parquet(d / "sites.parquet").with_row_index("at")
        delta = np.load(d / "alt.npy") - np.load(d / "ref.npy")
        t = t.join(sites.select("chrom", "pos", "ref", "alt", "at", exon_mid="read"), on=["chrom", "pos", "ref", "alt", "exon_mid"])
        own = {"+": [ch["acceptor_plus"], ch["donor_plus"]], "-": [ch["acceptor_minus"], ch["donor_minus"]]}
        pred = np.array([delta[a, own[s]].mean() for a, s in zip(t["at"].to_numpy(), t["strand"].to_list())])
        frames.append(t.with_columns(pred=pl.Series(pred)))
    if same:
        frames = same_rows(frames, ("pred",))
    for d, t in zip(dirs, frames):
        subsets = [("all", t), ("chr8/chr9 (held out)", t.filter("held_out")), ("chr3/chr10/chr16 (pair test)", t.filter(PT)),
                   ("other chromosomes", t.filter(~pl.col("held_out")))]
        subsets += [(str(r), t.filter(pl.col("region") == r)) for r in t["region"].drop_nulls().unique().sort()]
        for nm, s in subsets:
            y = s["sdv"].to_numpy().astype(bool)
            if y.sum() < 5:
                continue
            v = -s["pred"].to_numpy()
            row = dict(label=d.name, subset=nm, variants=s.height, sdv=int(y.sum()), chance=float(y.mean()), ap=ap(v, y),
                       ap_ci=ci(lambda i: ap(v[i], y[i]), len(y), n_boot), auroc=auroc(v, y),
                       spearman_dpsi=spearman(s["pred"].to_numpy(), s["dpsi"].to_numpy()),
                       pearson_dpsi=float(np.corrcoef(s["pred"].to_numpy(), s["dpsi"].to_numpy())[0, 1]))
            table.append(row)
            lines.append(f"{d.name:20s} {nm:22s} n={s.height:6d} sdv={row['sdv']:4d} ap={row['ap']:.3f}"
                         f"[{row['ap_ci'][0]:.3f},{row['ap_ci'][1]:.3f}] (chance {row['chance']:.3f}) auroc={row['auroc']:.3f} "
                         f"rho(dPSI)={row['spearman_dpsi']:.3f} r={row['pearson_dpsi']:.3f}")
    (out / ("report_mfass.same-rows.json" if same else "report_mfass.json")).write_text(json.dumps(table, indent=1))
    typer.echo("\n".join(lines))


def ap(score: np.ndarray, y: np.ndarray) -> float:
    """Average precision, one threshold per distinct score (tied rows enter together, so their order in the table
    changes nothing), over the rows that have a score."""
    score, y = finite(score, y)
    o = np.argsort(-score, kind="stable")
    s, y = score[o], y[o].astype(np.float64)
    if not y.sum():
        return float("nan")
    last = np.flatnonzero(np.r_[s[1:] != s[:-1], True])                # the last row of each tied group
    tp = np.cumsum(y)[last]
    return float((tp / (last + 1) * np.diff(np.r_[0.0, tp])).sum() / y.sum())


if __name__ == "__main__":
    app()
