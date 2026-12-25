"""How many transcripts and splice sites of an annotation carry experimental support, per evidence rule.

    uv run --group genomics python scripts/kron_dna/count_splice_evidence.py OUT.json --gtf GTF [--name GENOME]

For the decisions D8 and D9 (15 Dec 2026): train on transcripts that are curated or have RNA-seq support for every
intron; validate on transcripts with experimental evidence. This script only counts; it writes no label store.

A transcript's class, read from its accession and the ``model_evidence`` note that NCBI's annotation pipeline writes
on its own models:

    curated           accession NM_ or NR_ (a RefSeq record a curator or a known mRNA stands behind; no note)
    model_all_introns XM_ or XR_ whose note says "N sample(s) with support for all annotated introns"
    model_rnaseq      XM_ or XR_ whose note names RNAseq alignments without that phrase
    model_other       XM_ or XR_ with neither (similarity to proteins or ESTs alone, or no note)
    other             any other transcript id (a tRNA, an organelle gene, an annotation that is not RefSeq's)

A splice site is the pair (contig, strand, position, donor or acceptor) of an intron of at least 4 bases, by the
shared intron rule the splice labels use (``kron_dna.prep.features.introns``); a site is kept by a rule when at least
one transcript the rule keeps has it. Positions are the annotation's own: nothing is placed on a genome layout.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import typer

from kron_dna.prep.features import EVIDENCE_CLASSES as CLASSES, evidence_class as classify, evidence_notes as read_notes

SAMPLE_FLOORS = (1, 5, 10)                         # a model counts at floor N with all introns seen in N samples


def count(gtf: Path) -> dict:
    from kron_dna.prep.features import introns_by_transcript, read_features

    ex = read_features(gtf).filter(pl.col("type") == "exon")
    notes = read_notes(gtf)
    tids = ex["tid"].unique().to_list()
    cls = pl.DataFrame([(t, *classify(t, notes.get(t))) for t in tids], schema=["tid", "cls", "samples"], orient="row")
    # the shared intron rule, with the transcript kept on each intron
    intr = introns_by_transcript(ex, 4).join(cls, on="tid")
    plus = pl.col("strand") == "+"
    sites = pl.concat([
        intr.select("chrom", "strand", "cls", "samples", "tid", kind=pl.lit("donor"),
                    pos=pl.when(plus).then(pl.col("s")).otherwise(pl.col("e") - 1)),
        intr.select("chrom", "strand", "cls", "samples", "tid", kind=pl.lit("acceptor"),
                    pos=pl.when(plus).then(pl.col("e") - 1).otherwise(pl.col("s")))])
    per = sites.group_by("chrom", "strand", "kind", "pos").agg(
        curated=(pl.col("cls") == "curated").any(), samples=pl.col("samples").max(),
        rnaseq=(pl.col("cls") == "model_rnaseq").any())
    n = per.height
    kept = {"every_transcript": n, "curated": int(per["curated"].sum()),
            "model_rnaseq_without_the_all_introns_phrase_only": int(
                per.filter(~pl.col("curated") & (pl.col("samples") == 0) & pl.col("rnaseq")).height)}
    for k in SAMPLE_FLOORS:
        kept[f"all_introns_in_{k}_samples"] = int((per["samples"] >= k).sum())
        kept[f"curated_or_all_introns_in_{k}_samples"] = int((per["curated"] | (per["samples"] >= k)).sum())
    spliced = intr.select("tid", "cls", "samples").unique()
    by_cls = dict(spliced.group_by("cls").len().iter_rows())
    all_cls = dict(cls.group_by("cls").len().iter_rows())
    model = spliced.filter(pl.col("cls") == "model_all_introns")
    return dict(annotation=str(gtf), transcripts={c: int(all_cls.get(c, 0)) for c in CLASSES},
                spliced_transcripts={c: int(by_cls.get(c, 0)) for c in CLASSES},
                spliced_models_by_sample_floor={str(k): int((model["samples"] >= k).sum()) for k in SAMPLE_FLOORS},
                introns=int(intr.select("chrom", "strand", "s", "e").unique().height), splice_sites=n,
                sites_kept=kept, notes_read=len(notes))


def main(out: Path, gtf: Path = typer.Option(...), name: str = typer.Option("")) -> None:
    res = dict(genome=name, **count(gtf))
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(out)
    k = res["sites_kept"]
    typer.echo(f"{name}: {res['splice_sites']:,} sites; curated or all introns in 1 sample "
               f"{k['curated_or_all_introns_in_1_samples']:,}; curated {k['curated']:,}")


if __name__ == "__main__":
    typer.run(main)
