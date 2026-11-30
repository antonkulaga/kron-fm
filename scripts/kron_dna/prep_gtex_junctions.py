"""Splice junctions per GTEx tissue from recount3's junction tables, and from them splice-site usage as stranded
bigWigs that ``prep.py tracks binned`` reads.

    uv run python scripts/kron_dna/prep_gtex_junctions.py tissues RAW_DIR OUT_DIR
    uv run --with pyBigWig python scripts/kron_dna/prep_gtex_junctions.py sites OUT_DIR BIGWIG_DIR SELECT.tsv --name hg38

recount3 (open data, GRCh38) gives per GTEx project (an organ) three files: ``gtex.junctions.<P>.ALL.RR.gz`` (one
line per junction: chromosome, start and end of the intron, 1-based and inclusive, strand, annotated or not, the
two motifs), ``...MM.gz`` (a Matrix Market table: junction line, sample column, reads spanning it) and ``...ID.gz``
(the sample of each column, by ``rail_id``); ``gtex.gtex.<P>.MD.gz`` has each sample's tissue (``SMTSD``) and
whether GTEx kept it for analysis (``SMAFRZE`` = ``RNASEQ``). GTEx libraries are unstranded: the strand is the one
the motif implies, and a junction without one (``?``) is left out.

``tissues`` sums, per tissue, the reads of its kept samples on each junction and writes
``OUT_DIR/<tissue slug>.parquet`` (chrom, start, end, strand, annotated, reads, samples: the number of samples with
a read) for the junctions with a read, and ``tissues.json`` (per tissue: name, project, samples, junctions, reads).
A tissue already written is skipped.

``sites`` turns each tissue's junctions into four per-base tracks, as ``splice-sites-v1`` lays sites out: donor = the
intron's first base in the transcript's direction, acceptor = its last; value = reads of all junctions using that
base as that site, per million junction reads of the tissue; with ``--local``, the share of the reads using the
site among those using or passing over it (0..1, sites with under ``--min-reads`` such reads left out), which does
not follow the gene's expression. Files ``<slug>-donor_P.bigWig``, ``-donor_M``,
``-acceptor_P``, ``-acceptor_M`` (P plus strand, M minus), and a selection with the columns of the ENCODE ones
(assay ``splice-donor`` / ``splice-acceptor``, biosample the tissue).
"""
from __future__ import annotations

import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def columns_by_tissue(ids: list[str], meta: list[dict]) -> tuple[list[str], np.ndarray]:
    """The tissues of a project (sorted) and, per sample column of its matrix, the tissue's index, -1 for a sample
    GTEx did not keep for analysis or one without a metadata line."""
    by = {m["rail_id"]: m for m in meta}
    kept = [by[i]["SMTSD"] if i in by and by[i].get("SMAFRZE") == "RNASEQ" and by[i].get("SMTSD") else None for i in ids]
    tissues = sorted({t for t in kept if t})
    return tissues, np.array([tissues.index(t) if t else -1 for t in kept], dtype=np.int64)


def add_chunk(reads: np.ndarray, samples: np.ndarray, col_tissue: np.ndarray, row: np.ndarray, col: np.ndarray,
              count: np.ndarray) -> None:
    """One chunk of the matrix's triplets (1-based junction line and sample column) added to ``reads`` and
    ``samples``, both ``[junctions, tissues]``."""
    t = col_tissue[col - 1]
    keep = t >= 0
    np.add.at(reads, (row[keep] - 1, t[keep]), count[keep])
    np.add.at(samples, (row[keep] - 1, t[keep]), 1)


def site_counts(start: np.ndarray, end: np.ndarray, strand: np.ndarray, reads: np.ndarray) -> dict:
    """``{(kind, strand): (positions, reads)}`` with 0-based positions, sorted, a base's junctions summed. ``start``
    and ``end`` are the intron's first and last base, 1-based."""
    out = {}
    for sign in "+-":
        m = strand == sign
        first, last = start[m] - 1, end[m] - 1
        for kind, pos in (("donor", first if sign == "+" else last), ("acceptor", last if sign == "+" else first)):
            u, inv = np.unique(pos, return_inverse=True)
            out[(kind, sign)] = (u, np.bincount(inv, weights=reads[m], minlength=len(u)))
    return out


def skipping(pos: np.ndarray, first: np.ndarray, last: np.ndarray, reads: np.ndarray) -> np.ndarray:
    """Per position, the reads of the junctions (introns ``first``..``last``, 0-based, one strand) that pass over
    it: the position lies strictly inside the intron, so the transcript that read came from did not use it."""
    by_first, by_last = np.argsort(first, kind="stable"), np.argsort(last, kind="stable")
    c_first = np.r_[0.0, np.cumsum(reads[by_first])]
    c_last = np.r_[0.0, np.cumsum(reads[by_last])]
    started = c_first[np.searchsorted(first[by_first], pos, side="left")]       # introns with first < pos
    ended = c_last[np.searchsorted(last[by_last], pos, side="right")]           # introns with last <= pos
    return started - ended


def local_usage(start: np.ndarray, end: np.ndarray, strand: np.ndarray, reads: np.ndarray,
                min_reads: float = 10.0) -> dict:
    """As :func:`site_counts`, but the value of a site is the share of the transcripts crossing it that use it:
    reads of the junctions using the base as that site, over those plus the reads of the same-strand junctions
    that pass over it (0..1). A count per million of the tissue follows the gene's expression; this does not.
    Sites with fewer than ``min_reads`` reads using or passing over them are left out (too few to give a share)."""
    out = {}
    counts = site_counts(start, end, strand, reads)
    for sign in "+-":
        m = strand == sign
        first, last, r = start[m] - 1, end[m] - 1, reads[m].astype(np.float64)
        for kind in ("donor", "acceptor"):
            pos, own = counts[(kind, sign)]
            total = own + skipping(pos, first, last, r)
            ok = total >= min_reads
            out[(kind, sign)] = (pos[ok], own[ok] / total[ok])
    return out


def annotated_flag(col):
    """recount3 writes ``0`` for a junction no annotation holds, else the annotations that hold it (``gC26,...``)."""
    return (col.cast(str) != "0").cast(int).alias("annotated")


def read_tsv(path: Path) -> list[dict]:
    with gzip.open(path, "rt", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


@app.command()
def tissues(raw: Path, out: Path, chunk: int = 20_000_000) -> None:
    import polars as pl

    out.mkdir(parents=True, exist_ok=True)
    book_path = out / "tissues.json"
    book = json.loads(book_path.read_text()) if book_path.exists() else {}
    for rr in sorted(raw.glob("gtex.junctions.*.ALL.RR.gz")):
        project = rr.name.split(".")[2]
        ids = [r["rail_id"] for r in read_tsv(raw / f"gtex.junctions.{project}.ALL.ID.gz")]
        names, col_tissue = columns_by_tissue(ids, read_tsv(raw / f"gtex.gtex.{project}.MD.gz"))
        if not names or all(slug(n) in book for n in names):
            continue
        junc = pl.read_csv(rr, separator="\t", quote_char=None, infer_schema_length=0).with_columns(
            pl.col("start").cast(pl.Int64), pl.col("end").cast(pl.Int64), annotated_flag(pl.col("annotated")))
        reads = np.zeros((junc.height, len(names)), dtype=np.int64)
        samples = np.zeros((junc.height, len(names)), dtype=np.int32)
        with gzip.open(raw / f"gtex.junctions.{project}.ALL.MM.gz", "rb") as f:
            line = f.readline()
            while line.startswith(b"%"):
                line = f.readline()
            rows, cols, entries = map(int, line.split())
            assert rows == junc.height and cols == len(ids), (project, rows, junc.height, cols, len(ids))
            seen = 0
            while True:
                text = f.readlines(chunk * 16)
                if not text:
                    break
                a = np.loadtxt(text, dtype=np.int64, ndmin=2)
                add_chunk(reads, samples, col_tissue, a[:, 0], a[:, 1], a[:, 2])
                seen += len(a)
            assert seen == entries, (project, seen, entries)
        for k, name in enumerate(names):
            has = reads[:, k] > 0
            junc.filter(pl.Series(has)).select(
                pl.col("chromosome").alias("chrom"), "start", "end", "strand", "annotated",
                pl.Series("reads", reads[has, k]), pl.Series("samples", samples[has, k])
            ).write_parquet(out / f"{slug(name)}.parquet")
            book[slug(name)] = dict(tissue=name, project=project, samples=int((col_tissue == k).sum()),
                                    junctions=int(has.sum()), reads=int(reads[:, k].sum()))
            typer.echo(f"{project} | {name}: {book[slug(name)]}")
        book_path.write_text(json.dumps(book, indent=1))


@app.command()
def sites(tables: Path, out: Path, select: Path, name: str = "hg38",
          local: bool = typer.Option(False, help="a site's value is its share of the reads using or passing over "
                                                 "it (0..1), not its reads per million of the tissue"),
          min_reads: float = 10.0) -> None:
    import polars as pl
    import pyBigWig

    from kron_core.paths import interim_dir

    idx = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet")
    sizes = {r["chrom"]: int(r["end"]) for r in idx.group_by("chrom").agg(pl.col("end").max()).iter_rows(named=True)}
    order = sorted(sizes)
    out.mkdir(parents=True, exist_ok=True)
    book = json.loads((tables / "tissues.json").read_text())
    rows = []
    for s in sorted(book):
        t = pl.read_parquet(tables / f"{s}.parquet").filter(pl.col("chrom").is_in(order) & pl.col("strand").is_in(["+", "-"]))
        per_million = 1e6 / max(book[s]["reads"], 1)
        files = {(kind, sign): out / f"{s}-{kind}_{'P' if sign == '+' else 'M'}.bigWig"
                 for kind in ("donor", "acceptor") for sign in "+-"}
        for (kind, sign), dst in files.items():
            rows.append([len(rows), s, dst.stem, f"splice-{kind}", book[s]["tissue"], "",
                         f"{'plus' if sign == '+' else 'minus'} strand {kind} usage, "
                         + ("share of the reads using or passing over the site" if local is True
                            else "junction reads per million"),
                         book[s]["samples"], dst.stem])
        if all(d.exists() for d in files.values()):
            continue
        got = {}
        for chrom, part in t.partition_by("chrom", as_dict=True).items():
            chrom = chrom[0] if isinstance(chrom, tuple) else chrom
            a = (part["start"].to_numpy(), part["end"].to_numpy(), part["strand"].to_numpy(),
                 part["reads"].to_numpy().astype(np.float64))
            for key, v in (local_usage(*a, min_reads=min_reads) if local is True else site_counts(*a)).items():
                got[(chrom, *key)] = v
        for (kind, sign), dst in files.items():
            tmp = str(dst) + ".part"
            bw = pyBigWig.open(tmp, "w")
            bw.addHeader([(c, sizes[c]) for c in order])
            for c in order:
                if (c, kind, sign) in got:
                    pos, val = got[(c, kind, sign)]
                    ok = pos < sizes[c]
                    pos, val = pos[ok], val[ok] * (1.0 if local is True else per_million)
                    bw.addEntries([c] * len(pos), pos.tolist(), ends=(pos + 1).tolist(), values=val.tolist())
            bw.close()
            Path(tmp).rename(dst)
        typer.echo(f"{s}: {t.height:,} junctions")
    with select.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["i", "experiment", "file", "assay", "biosample", "target", "output_type", "bio_reps", "channel"])
        w.writerows(rows)
    typer.echo(f"{len(rows)} tracks -> {select}")


if __name__ == "__main__":
    app()
