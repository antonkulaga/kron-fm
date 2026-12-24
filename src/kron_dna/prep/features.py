"""Gene annotations (GTF or GFF3) as one normalised table, and the intron rule, for every label store."""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import polars as pl


def read_features(gtf: Path, basic_only: bool = False, source: str = "", with_phase: bool = False) -> pl.DataFrame:
    """exon, CDS, stop_codon and start_codon rows of a GTF or GFF3 (by name or its ``##gff-version 3`` line): chrom,
    type, start0 (0-based), end (exclusive), strand, tid (GTF transcript_id; GFF3 the row's first Parent).
    ``with_phase`` adds ``phase``, the row's eighth column as 0, 1 or 2 (-1 where it is not given)."""
    opener = gzip.open if str(gtf).endswith(".gz") else open
    rows = []
    want = {"exon", "CDS", "stop_codon", "start_codon"}
    tid_re = re.compile(r'transcript_id "([^"]+)"')        # GTF
    parent_re = re.compile(r'(?:^|;)Parent=([^;,]+)')      # GFF3: an exon's or CDS's (first) parent transcript
    gff3 = ".gff" in str(gtf).lower()
    with opener(gtf, "rt") as f:
        for line in f:
            if line.startswith("#"):
                if line.startswith("##gff-version 3"):
                    gff3 = True
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 9 or c[2] not in want or c[6] not in "+-" or (source and c[1] != source):
                continue
            if basic_only and not ('basic' in (re.search(r'(?:^|;)tag=([^;]*)', c[8]) or [None, ""])[1].split(",")
                                       if gff3 else 'tag "basic"' in c[8]):
                continue
            m = (parent_re if gff3 else tid_re).search(c[8])
            if m:
                row = (c[0], c[2], int(c[3]) - 1, int(c[4]), c[6], m.group(1))
                rows.append(row + (int(c[7]) if c[7] in ("0", "1", "2") else -1,) if with_phase else row)
    return pl.DataFrame(rows, schema=["chrom", "type", "start0", "end", "strand", "tid"]
                        + (["phase"] if with_phase else []), orient="row")



def introns(features: pl.DataFrame, min_len: int = 1) -> pl.DataFrame:
    """Distinct introns, 0-based half-open ``[s, e)`` with chrom and strand: the gap between consecutive exons of a
    transcript, at least ``min_len`` bases (splice sites take 4, as their labels always did; gene structure 1)."""
    ex = features.filter(pl.col("type") == "exon")
    return (ex.sort("tid", "start0").with_columns(nxt=pl.col("start0").shift(-1).over("tid"))
            .filter(pl.col("nxt").is_not_null() & (pl.col("nxt") - pl.col("end") >= min_len))
            .select("chrom", "strand", s="end", e="nxt").unique())


def introns_by_transcript(features: pl.DataFrame, min_len: int = 1) -> pl.DataFrame:
    """The introns of :func:`introns` with their transcript kept: chrom, strand, tid, ``[s, e)``; an intron that
    several transcripts share has one row for each."""
    ex = features.filter(pl.col("type") == "exon")
    return (ex.sort("tid", "start0").with_columns(nxt=pl.col("start0").shift(-1).over("tid"))
            .filter(pl.col("nxt").is_not_null() & (pl.col("nxt") - pl.col("end") >= min_len))
            .select("chrom", "strand", "tid", s="end", e="nxt"))


#: the classes of :func:`evidence_class`, in the order reports give them
EVIDENCE_CLASSES = ["curated", "model_all_introns", "model_rnaseq", "model_other", "other"]
_ALL_INTRONS = re.compile(r"including (\d+) samples? with support for all annotated introns")
_TID = re.compile(r'transcript_id "([^"]+)"')
_EVIDENCE = re.compile(r'model_evidence "([^"]*)"')


def evidence_class(tid: str, note: str | None) -> tuple[str, int]:
    """A RefSeq transcript's evidence class and the samples with support for all of its introns (0 where its note
    gives none), from its accession and the ``model_evidence`` note NCBI's pipeline writes on its own models:
    ``curated`` NM_ or NR_ (no note); ``model_all_introns`` XM_ or XR_ whose note says "N sample(s) with support for
    all annotated introns"; ``model_rnaseq`` XM_ or XR_ whose note names RNAseq alignments without that phrase;
    ``model_other`` XM_ or XR_ with neither; ``other`` any other id. NCBI's pipeline versions 10.0 to 10.3 (2022 to
    early 2025) wrote no RNA-seq sentence at all: there every model is ``model_other`` and the file cannot tell."""
    if tid.startswith(("NM_", "NR_")):
        return "curated", 0
    if tid.startswith(("XM_", "XR_")):
        m = _ALL_INTRONS.search(note or "")
        if m:
            return "model_all_introns", int(m.group(1))
        return ("model_rnaseq" if note and "RNAseq alignments" in note else "model_other"), 0
    return "other", 0


def evidence_notes(gtf: Path) -> dict[str, str]:
    """transcript id -> its ``model_evidence`` note, from any row of a GTF that carries one."""
    notes: dict[str, str] = {}
    opener = gzip.open if str(gtf).endswith(".gz") else open
    with opener(gtf, "rt") as f:
        for line in f:
            if "model_evidence" not in line or line.startswith("#"):
                continue
            t, e = _TID.search(line), _EVIDENCE.search(line)
            if t and e and t.group(1) not in notes:
                notes[t.group(1)] = e.group(1)
    return notes


def supported(cls: str, samples: int, min_samples: int = 1, curated: bool = True) -> bool:
    """The rule of D8 (15 Dec 2026): a transcript counts when it is curated, or a model with every intron seen in at
    least ``min_samples`` RNA-seq samples. ``curated=False`` leaves the curated ones out (an accession alone does
    not show that every junction was observed)."""
    return (curated and cls == "curated") or (cls == "model_all_introns" and samples >= min_samples)
