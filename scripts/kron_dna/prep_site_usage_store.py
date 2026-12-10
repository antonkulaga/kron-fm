"""Splice-site usage at the site itself, with the unused look-alikes around it: a value store at 1 bp that says, for
a base that could be a splice site, how much RNA uses it.

    uv run python scripts/kron_dna/prep_site_usage_store.py TISSUES_DIR OUT_DIR [--name hg38] [--min-reads 10]
        [--min-cover 50] [--decoy-share 0.125]

TISSUES_DIR holds one junction table per tissue (``prep_gtex_junctions.py tissues``: chrom, start, end of the intron,
1-based and inclusive, strand, reads). Eight channels, per site class (``donor_plus``, ``acceptor_plus``,
``donor_minus``, ``acceptor_minus``; the base is the intron's first base for a donor and its last for an acceptor,
in the transcript's direction, as the splice label stores have it):

    usage_max_<class>     the largest local usage of the site over the tissues that measure it (0..1)
    usage_mean_<class>    the mean over those tissues

Local usage is ``prep_gtex_junctions.local_usage``: reads of the junctions that use the base as that site, over
those plus the reads of same-strand junctions that pass over it; a tissue measures a site when that total is at
least ``--min-reads``. **The zeros are the point.** A base that carries the class's motif (GT or GC for a donor, AG
for an acceptor, read on its strand), that no read of any tissue uses, and that at least ``--min-cover`` reads
(all tissues together) pass over is written as 0: the transcripts there are expressed and never spliced at it.
``--decoy-share`` of those are kept (chosen by a hash of the position, so a rebuild keeps the same ones); the rest,
every base no read covers, every motif-less base and every site too weakly covered to measure stay NaN: a head
(``xheads.ValueStore``, kind ``value_binned``) is not asked there. Two sites with the same motif then differ in the
store exactly where they differ in the cell.

GTEx libraries are unstranded: a junction's strand is its motif's. Unspliced reads are not counted, so a retained
intron lowers nothing here.
"""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import typer

CLASSES = ["donor_plus", "acceptor_plus", "donor_minus", "acceptor_minus"]
IDS = [f"usage_max_{c}" for c in CLASSES] + [f"usage_mean_{c}" for c in CLASSES]
A, C, G, T = 0, 1, 2, 3
CHUNK = 1 << 24


def gj():
    spec = importlib.util.spec_from_file_location("prep_gtex_junctions", Path(__file__).with_name("prep_gtex_junctions.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def candidates(bases: np.ndarray) -> dict[str, np.ndarray]:
    """Per class the positions of ``bases`` (codes A C G T = 0..3) that carry its motif, at the base a label store
    marks: a plus donor is the G of GT / GC (the intron's first base), a plus acceptor the G of AG (its last); on
    the minus strand the genome shows the reverse complement, so a donor is the C of AC / GC (the intron's last
    genomic base) and an acceptor the C of CT (its first)."""
    b, nxt, prv = bases[1:-1], bases[2:], bases[:-2]
    at = lambda m: np.flatnonzero(m) + 1
    return dict(donor_plus=at((b == G) & ((nxt == T) | (nxt == C))), acceptor_plus=at((b == G) & (prv == A)),
                donor_minus=at((b == C) & ((prv == A) | (prv == G))), acceptor_minus=at((b == C) & (nxt == T)))


def kept(pos: np.ndarray, share: float) -> np.ndarray:
    """A fixed ``share`` of positions, by a hash of the position."""
    h = (pos.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(1 << 32)
    return h < np.uint64(int(share * (1 << 32)))


def sites_of(tissue: pl.DataFrame, GJ, min_reads: float) -> pl.DataFrame:
    """One tissue's measured sites of one chromosome: cls (index in CLASSES), pos (0-based), usage."""
    use = GJ.local_usage(tissue["start"].to_numpy(), tissue["end"].to_numpy(), tissue["strand"].to_numpy(),
                         tissue["reads"].to_numpy(), min_reads)
    parts = [pl.DataFrame(dict(cls=np.full(len(p), CLASSES.index(f"{kind}_{'plus' if sign == '+' else 'minus'}"), np.int8),
                               pos=p.astype(np.int64), usage=v.astype(np.float32)))
             for (kind, sign), (p, v) in use.items() if len(p)]
    return pl.concat(parts) if parts else pl.DataFrame(schema=dict(cls=pl.Int8, pos=pl.Int64, usage=pl.Float32))


def chromosome(tables: list[pl.DataFrame], bases_of, length: int, GJ, min_reads: float, min_cover: float,
               share: float) -> tuple[pl.DataFrame, dict]:
    """The store's values of one chromosome from its junction tables (one per tissue: start, end, strand, reads):
    cls, pos (0-based on the chromosome), vmax, vmean, with the kept decoys as zeros. ``bases_of(lo, hi)`` gives
    the chromosome's base codes (4 where unknown)."""
    measured = pl.concat([sites_of(t, GJ, min_reads) for t in tables if t.height])
    sites = measured.group_by("cls", "pos").agg(vmax=pl.col("usage").max(), vmean=pl.col("usage").mean(),
                                                 tissues=pl.len())
    pooled = (pl.concat([t.select("start", "end", "strand", "reads") for t in tables if t.height])
              .group_by("start", "end", "strand").agg(pl.col("reads").sum()))
    own = GJ.site_counts(pooled["start"].to_numpy(), pooled["end"].to_numpy(), pooled["strand"].to_numpy(),
                         pooled["reads"].to_numpy().astype(np.float64))
    cand = candidates(bases_of(0, length))
    zeros, note = [], dict(sites=sites.height, with_motif={}, decoys={})
    for k, name in enumerate(CLASSES):
        kind, sign = name.split("_")[0], "+" if name.endswith("plus") else "-"
        m = pooled["strand"].to_numpy() == sign
        first, last = pooled["start"].to_numpy()[m] - 1, pooled["end"].to_numpy()[m] - 1
        used = own[(kind, sign)][0]
        c = cand[name]
        seen = sites.filter(pl.col("cls") == k)["pos"].to_numpy()
        note["with_motif"][name] = round(float(np.isin(seen, c).mean()), 4) if len(seen) else None
        c = c[~np.isin(c, used)]                                       # no read of any tissue uses it
        c = c[GJ.skipping(c, first, last, pooled["reads"].to_numpy()[m].astype(np.float64)) >= min_cover]
        c = c[kept(c, share)]
        note["decoys"][name] = int(len(c))
        zeros.append(pl.DataFrame(dict(cls=np.full(len(c), k, np.int8), pos=c.astype(np.int64),
                                       vmax=np.zeros(len(c), np.float32), vmean=np.zeros(len(c), np.float32))))
    return pl.concat([sites.select("cls", "pos", "vmax", "vmean"), *zeros]), note


def main(tissues: Path, out: Path, name: str = "hg38", min_reads: float = 10.0,
         min_cover: float = typer.Option(50.0, help="reads of all tissues passing over an unused motif for it to be a zero"),
         decoy_share: float = typer.Option(0.125, help="the share of such zeros written"),
         only: str = typer.Option("", help="these chromosomes only (a smoke run)")) -> None:
    from kron_core.paths import interim_dir

    GJ, t0 = gj(), time.time()
    genome = interim_dir("genome", name)
    contigs = pl.read_parquet(genome / "contigs.parquet").sort("chrom", "start")
    bases = np.memmap(genome / "bases.u8", dtype=np.uint8, mode="r")
    total = int((contigs["end"] - contigs["start"]).sum())
    files = sorted(tissues.glob("*.parquet"))
    wanted = {c.strip() for c in only.split(",") if c.strip()}
    chroms = [c for c in contigs["chrom"].unique(maintain_order=True).to_list() if not wanted or c in wanted]
    typer.echo(f"{len(files)} tissues, {len(chroms)} chromosomes")
    by_chrom: dict[str, list[pl.DataFrame]] = {c: [] for c in chroms}
    for f in files:                                                    # one read per tissue, split by chromosome
        t = pl.read_parquet(f, columns=["chrom", "start", "end", "strand", "reads"]).filter(pl.col("chrom").is_in(chroms))
        for (c,), part in t.group_by(["chrom"]):
            by_chrom[c].append(part.drop("chrom"))
    typer.echo(f"junction tables read, {time.time() - t0:.0f} s")
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "values.f16"
    mm = np.memmap(f"{dst}.part", dtype=np.float16, mode="w+", shape=(total, len(IDS)))
    for a in range(0, total, CHUNK):
        mm[a:a + CHUNK] = np.nan
    per = {}
    for chrom in chroms:
        rows = contigs.filter(pl.col("chrom") == chrom)
        s, e, off = rows["start"].to_numpy(), rows["end"].to_numpy(), rows["offset"].to_numpy()
        length = int(e.max())

        def bases_of(lo: int, hi: int) -> np.ndarray:
            codes = np.full(hi - lo, 4, dtype=np.uint8)
            for a, b, o in zip(s, e, off):
                codes[a:b] = bases[o:o + b - a]
            return codes

        if not by_chrom[chrom]:
            continue
        v, note = chromosome(by_chrom[chrom], bases_of, length, GJ, min_reads, min_cover, decoy_share)
        pos = v["pos"].to_numpy()
        k = np.searchsorted(s, pos, side="right") - 1                  # the contig of each position
        ok = (k >= 0) & (pos < e[np.maximum(k, 0)])
        g, cls = off[k[ok]] + pos[ok] - s[k[ok]], v["cls"].to_numpy()[ok].astype(np.int64)
        mm[g, cls] = v["vmax"].to_numpy()[ok].astype(np.float16)
        mm[g, cls + len(CLASSES)] = v["vmean"].to_numpy()[ok].astype(np.float16)
        per[chrom] = dict(note, written=int(ok.sum()), off_the_layout=int((~ok).sum()))
        typer.echo(f"{chrom}: {note['sites']:,} measured sites, decoys {sum(note['decoys'].values()):,}, motif share "
                   f"{note['with_motif']}, {time.time() - t0:.0f} s")
        by_chrom[chrom] = []
    mm.flush()
    del mm
    os.replace(f"{dst}.part", dst)
    (out / "values.json").write_text(json.dumps(dict(
        ids=IDS, n_tracks=len(IDS), bin=1, cells=total, genome=name, total_bases=total, source=str(tissues),
        tissues=len(files), min_reads=min_reads, min_cover=min_cover, decoy_share=decoy_share, chromosomes=per,
        written=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        encoding="float16 per base and channel: local usage (0..1) of the base as that class of splice site, the "
                 "largest and the mean over the tissues that measure it; 0 at a kept motif-bearing base no read uses "
                 "that expressed transcripts pass over; NaN elsewhere"), indent=1))
    typer.echo(f"wrote {out / 'values.json'}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    typer.run(main)
