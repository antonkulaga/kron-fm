"""A splice-site test laid out the way SpliceAI's is (Jaganathan et al., Cell 2019), rebuilt from the open GENCODE
annotation: one principal transcript per protein-coding gene, each gene read over its own span on its own strand.

    uv run python scripts/kron_dna/principal_splice_bench.py select GTF OUT --chroms chr3,chr9 [--max-windows N]
    uv run python scripts/kron_dna/prep_splice_labels.py OUT/labels --gtf OUT/principal.gtf.gz
    uv run python scripts/kron_dna/xhead_bench.py targets BENCH --windows OUT/windows.csv --dnase STORE --splice OUT/labels
    uv run python scripts/kron_dna/principal_splice_bench.py other-sites BENCH --splice ALL_TRANSCRIPT_STORE
    uv run python scripts/kron_dna/xhead_bench.py score BENCH LABEL=CHECKPOINT [--dnase-head '']
    uv run python scripts/kron_dna/principal_splice_bench.py report BENCH

``select`` keeps, per gene of type protein_coding, one protein_coding transcript: the best APPRIS principal level,
then a CCDS one, then a complete one (no start_NF/end_NF tag), then the longest coding sequence, then the longest
transcript, then the transcript id. It writes ``principal.gtf.gz`` (those transcripts' rows, every chromosome),
``genes.parquet`` and ``windows.csv``: for each gene of the named chromosomes, 131,072-base windows that tile its
span (centred on it), each carrying its gene, strand and the gene's span. A gene whose windows leave its contig or
hold an N is left out and counted. ``--max-windows`` takes whole genes in a seeded random order up to that many
windows.

``report`` reads every source under ``BENCH/pred``: donors and acceptors are pooled over the genes, each gene on its
own strand and inside its own span only. **Top-k accuracy** as SpliceAI defines it: with k the number of true sites of
a class, the share of the k highest-scored bases that are true sites. **AP**: exact average precision. Two readings:
``strict`` counts every base that is not a site of the principal transcript as a negative (SpliceAI's own reading; a
model trained on all transcripts is charged for every real site of another transcript); ``other sites set aside``
leaves out the bases that are a site of another annotated transcript (``other_sites.npy``, written by
``other-sites``).

What differs from SpliceAI's test, to be said with every number: GENCODE v24 on GRCh38 (theirs: v24 lifted to GRCh37);
the transcript choice above (theirs: the principal transcript of their own table); genes with paralogs are NOT removed
(they removed them from the test chromosomes); the chromosomes are the caller's (theirs: chr1, 3, 5, 7, 9); the site is
the intron's first and last base (a one-base shift of the labelled position, the same sites).
"""
from __future__ import annotations

import gzip
import json
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
import typer

app = typer.Typer(add_completion=False)
WIN = 131072
ATTR = {k: re.compile(k + r' "([^"]+)"') for k in ("gene_id", "transcript_id", "gene_type", "transcript_type", "gene_name")}
TAG = re.compile(r'tag "([^"]+)"')


def principal(lines) -> tuple[pl.DataFrame, set[str]]:
    """The chosen transcript per protein-coding gene from GTF text lines: (genes: gene_id, gene_name, tid, chrom,
    strand, start0, end, introns, appris, ccds; the chosen transcript ids)."""
    tx: dict[str, dict] = {}
    for line in lines:
        if line.startswith("#"):
            continue
        c = line.rstrip("\n").split("\t")
        if len(c) < 9 or c[2] not in ("transcript", "exon", "CDS"):
            continue
        a = {k: (m.group(1) if (m := r.search(c[8])) else "") for k, r in ATTR.items()}
        if a["gene_type"] != "protein_coding" or a["transcript_type"] != "protein_coding" or not a["transcript_id"]:
            continue
        t = tx.setdefault(a["transcript_id"], dict(gene_id=a["gene_id"], gene_name=a["gene_name"], chrom=c[0],
                                                   strand=c[6], start0=int(c[3]) - 1, end=int(c[4]), exons=0, cds=0,
                                                   length=0, appris=9, ccds=False, complete=True))
        t["start0"], t["end"] = min(t["start0"], int(c[3]) - 1), max(t["end"], int(c[4]))
        if c[2] == "exon":
            t["exons"] += 1
            t["length"] += int(c[4]) - int(c[3]) + 1
        elif c[2] == "CDS":
            t["cds"] += int(c[4]) - int(c[3]) + 1
        tags = TAG.findall(c[8])
        for g in tags:
            if g.startswith("appris_principal"):
                t["appris"] = min(t["appris"], int(g.rsplit("_", 1)[1]) if g[-1].isdigit() else 1)
        t["ccds"] = t["ccds"] or "CCDS" in tags
        t["complete"] = t["complete"] and not any(g.endswith("_NF") for g in tags)
    best: dict[str, tuple] = {}
    for tid, t in tx.items():
        if not t["exons"]:
            continue
        key = (t["appris"], not t["ccds"], not t["complete"], -t["cds"], -t["length"], tid)
        if t["gene_id"] not in best or key < best[t["gene_id"]][0]:
            best[t["gene_id"]] = (key, tid)
    rows = [dict(gene_id=g, gene_name=tx[tid]["gene_name"], tid=tid, chrom=tx[tid]["chrom"], strand=tx[tid]["strand"],
                 start0=tx[tid]["start0"], end=tx[tid]["end"], introns=tx[tid]["exons"] - 1,
                 appris=tx[tid]["appris"], ccds=tx[tid]["ccds"]) for g, (_, tid) in sorted(best.items())]
    return pl.DataFrame(rows), {r["tid"] for r in rows}


def gene_windows(genes: pl.DataFrame, contigs: pl.DataFrame, bases, chroms: set[str], max_windows: int = 0,
                 seed: int = 0) -> tuple[list[dict], dict]:
    """Windows of ``WIN`` bases tiling each gene's span, centred on it: rows for windows.csv and counts of the genes
    left out. ``bases``: the layout's codes (4 = N)."""
    by = {c: p.sort("start") for (c,), p in contigs.group_by(["chrom"])}
    left = dict(off_contig=0, n_inside=0, over_cap=0)
    rows, order = [], [r for r in genes.iter_rows(named=True) if r["chrom"] in chroms]
    if max_windows:
        order = [order[i] for i in np.random.default_rng(seed).permutation(len(order))]
    for r in order:
        n = -(-(r["end"] - r["start0"]) // WIN)
        a = (r["start0"] + r["end"]) // 2 - n * WIN // 2
        part = by.get(r["chrom"])
        hit = None if part is None else part.filter((pl.col("start") <= a) & (pl.col("end") >= a + n * WIN))
        if hit is None or not hit.height:
            left["off_contig"] += 1
            continue
        off = int(hit["offset"][0]) + a - int(hit["start"][0])
        if int(np.asarray(bases[off:off + n * WIN]).max()) > 3:
            left["n_inside"] += 1
            continue
        if max_windows and len(rows) + n > max_windows:
            left["over_cap"] += 1
            continue
        for k in range(n):
            rows.append(dict(window_id=f"{r['gene_id']}_{k}", chrom=r["chrom"], start=a + k * WIN, end=a + (k + 1) * WIN,
                             bases_offset=off + k * WIN, gene_id=r["gene_id"], gene_name=r["gene_name"],
                             strand=r["strand"], gene_start=r["start0"], gene_end=r["end"]))
    return rows, left


@app.command()
def select(gtf: Path, out: Path, chroms: str = typer.Option(..., help="comma separated: the test chromosomes"),
           name: str = "hg38", max_windows: int = typer.Option(0, help="whole genes in a seeded random order up to "
                                                                        "this many windows (0: every gene)"),
           seed: int = 0) -> None:
    """The principal transcripts, their GTF, and the windows over the genes of the test chromosomes."""
    from kron_core.paths import interim_dir

    opener = gzip.open if str(gtf).endswith(".gz") else open
    with opener(gtf, "rt") as f:
        genes, keep = principal(f)
    out.mkdir(parents=True, exist_ok=True)
    tid = ATTR["transcript_id"]
    with opener(gtf, "rt") as f, gzip.open(out / "principal.gtf.gz", "wt") as g:
        for line in f:
            m = tid.search(line)
            if m and m.group(1) in keep:
                g.write(line)
    genes.write_parquet(out / "genes.parquet")
    src = interim_dir("genome", name)
    rows, left = gene_windows(genes, pl.read_parquet(src / "contigs.parquet"),
                              np.memmap(src / "bases.u8", dtype=np.uint8, mode="r"), set(chroms.split(",")),
                              max_windows, seed)
    win = pl.DataFrame(rows)
    win.write_csv(out / "windows.csv")
    note = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), gtf=gtf.name, genome=name, chroms=chroms.split(","),
                genes=genes.height, genes_without_intron=int((genes["introns"] == 0).sum()),
                by_appris={str(k): int(v) for k, v in sorted(genes.group_by("appris").len().iter_rows())},
                test_genes=win["gene_id"].n_unique(), windows=win.height, left_out=left, max_windows=max_windows,
                seed=seed, choice="per protein_coding gene one protein_coding transcript: APPRIS principal level, "
                                  "then CCDS, then complete, then CDS length, then length, then id",
                differs_from_spliceai="GRCh38 not GRCh37; this transcript choice; paralogs not removed; the caller's "
                                      "chromosomes; the intron's end bases as the site")
    (out / "select.json").write_text(json.dumps(note, indent=1))
    typer.echo(json.dumps({k: note[k] for k in ("genes", "genes_without_intron", "by_appris", "test_genes", "windows",
                                                 "left_out")}))


@app.command("other-sites")
def other_sites(bench: Path, splice: Path = typer.Option(..., help="the all-transcript splice label store")) -> None:
    """``BENCH/other_sites.npy`` bool ``[windows, WIN, 4]``: sites of the all-transcript store that are not targets."""
    from kron_dna import xheads as X

    ss = X.open_store(splice)
    win = pl.read_csv(bench / "windows.csv")
    target = np.load(bench / "target_splice.npy", mmap_mode="r")
    out = np.zeros(target.shape, dtype=bool)
    for k, r in enumerate(win.iter_rows(named=True)):
        out[k] = (np.asarray(ss.window(int(r["bases_offset"]), WIN, WIN)) > 0) & (np.asarray(target[k]) == 0)
    np.save(bench / "other_sites.npy", out)
    typer.echo(f"other annotated sites per channel: {out.sum((0, 1)).tolist()}; targets {np.asarray(target).sum((0, 1)).tolist()}")


class _Rows:
    """Rows ``at`` of a (memory-mapped) array, read one at a time: ``_Rows(a, at)[k, ...]`` is ``a[at[k], ...]``."""

    def __init__(self, arr, at) -> None:
        self.arr, self.at, self.dtype = arr, np.asarray(at), arr.dtype

    def __getitem__(self, key):
        return self.arr[(int(self.at[key[0]]),) + tuple(key[1:])]


def pooled(win: pl.DataFrame, rows: np.ndarray, arr: np.ndarray, donor: bool) -> np.ndarray:
    """One class's values of ``arr [n, WIN, 4]`` over every gene's own span on its own strand, in the windows ``rows``
    (indices into ``win``; ``arr`` holds them in that order)."""
    out = []
    for k, w in enumerate(rows):
        r = win.row(int(w), named=True)
        a, b = max(r["gene_start"] - r["start"], 0), min(r["gene_end"] - r["start"], WIN)
        if b > a:
            out.append(np.asarray(arr[k, a:b, (0 if donor else 1) + (0 if r["strand"] == "+" else 2)]))
    return np.concatenate(out) if out else np.zeros(0, dtype=arr.dtype)


def topk_and_ap(score: np.ndarray, label: np.ndarray) -> tuple[float, float, int]:
    """(top-k accuracy with k = the number of true sites, average precision, k)."""
    label = label.astype(bool)
    k = int(label.sum())
    if not k:
        return float("nan"), float("nan"), 0
    order = np.argsort(-score.astype(np.float32), kind="stable")
    hit = label[order]
    top = float(hit[:k].mean())
    ap = float((np.cumsum(hit)[hit] / (np.flatnonzero(hit) + 1)).mean())
    return top, ap, k


@app.command()
def report(bench: Path, chroms: str = typer.Option("", help="comma separated: read the genes of these chromosomes only. "
                                                   "Give the chromosomes the scored model never trained on: a gene of a "
                                                   "training chromosome is no test of it. The report then goes to "
                                                   "principal_report.<chroms>.csv")) -> None:
    """Top-k accuracy and AP per source, donors and acceptors, strict and with other transcripts' sites set aside."""
    win = pl.read_csv(bench / "windows.csv")
    only = [c.strip() for c in chroms.split(",") if c.strip()] if isinstance(chroms, str) else []
    mine = set(np.flatnonzero(win["chrom"].is_in(only).to_numpy()).tolist()) if only else None
    target = np.load(bench / "target_splice.npy", mmap_mode="r")
    other = np.load(bench / "other_sites.npy", mmap_mode="r") if (bench / "other_sites.npy").exists() else None
    out = []
    for d in sorted((bench / "pred").glob("*/index.json")):
        info = json.loads(d.read_text())
        rows = np.asarray(info["windows"], dtype=int)
        pred = np.load(d.parent / "splice.npy", mmap_mode="r")
        at = np.arange(len(rows)) if mine is None else np.array([k for k, w in enumerate(rows) if int(w) in mine], dtype=int)
        if not len(at):
            continue
        rows = rows[at]
        pred = _Rows(pred, at)
        for cls, donor in (("donor", True), ("acceptor", False)):
            s, y = pooled(win, rows, pred, donor), pooled(win, rows, _Rows(target, rows), donor)
            readings = [("strict", np.ones(len(y), dtype=bool))]
            if other is not None:
                readings.append(("other sites set aside", ~pooled(win, rows, _Rows(other, rows), donor)))
            for reading, keep in readings:
                top, ap, k = topk_and_ap(s[keep], y[keep])
                out.append(dict(source=d.parent.name, site=cls, reading=reading, top_k_accuracy=top, average_precision=ap,
                                sites=k, bases=int(keep.sum()), genes=win[rows.tolist()]["gene_id"].n_unique()))
    res = pl.DataFrame(out)
    res.write_csv(bench / (f"principal_report.{'-'.join(only)}.csv" if only else "principal_report.csv"))
    with pl.Config(tbl_rows=200, tbl_cols=20, fmt_str_lengths=40):
        typer.echo(res)


if __name__ == "__main__":
    app()
