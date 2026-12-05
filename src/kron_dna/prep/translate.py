"""Transcripts' coding sequences read from a prepared genome and translated: shared by the protein-feature
pipeline (``export_cds_proteins.py`` writes them as a FASTA to look up, ``prep_esm_atlas_codons.py`` lays the features
found back on the codons)."""
from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
import polars as pl

BASES = "ACGT"
AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON = {a + b + c: AA[16 * i + 4 * j + k] for i, a in enumerate("TCAG") for j, b in enumerate("TCAG")
         for k, c in enumerate("TCAG")}
COMP = {"A": "T", "C": "G", "G": "C", "T": "A", "N": "N"}


def transcripts(gtf: Path) -> dict[str, dict]:
    """``{transcript: {gene, chrom, strand, canonical, ok, cds: [(start, end)]}}`` (0-based half-open), CDS rows only."""
    tx: dict[str, dict] = {}
    gid, tid = re.compile(r'gene_id "([^"]+)"'), re.compile(r'transcript_id "([^"]+)"')
    with gzip.open(gtf, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            c = line.split("\t", 9)
            if c[2] != "CDS":
                continue
            t = tx.setdefault(tid.search(c[8]).group(1), dict(
                gene=gid.search(c[8]).group(1), chrom=c[0], strand=c[6], cds=[],
                canonical="Ensembl_canonical" in c[8], ok="cds_start_NF" not in c[8] and "cds_end_NF" not in c[8]))
            t["cds"].append((int(c[3]) - 1, int(c[4])))
    return tx


def coding_positions(cds: list[tuple[int, int]], strand: str) -> np.ndarray:
    """Chromosome positions of the coding bases in reading order."""
    parts = [np.arange(a, b) for a, b in sorted(cds)]
    pos = np.concatenate(parts)
    return pos if strand == "+" else pos[::-1]



def translated(gtf: Path, genome: Path, left: dict | None = None):
    """Yields ``(transcript id, its record from transcripts(), layout offsets [codons, 3] in reading order, protein)``
    for every transcript whose CDS is complete, lies wholly on the prepared genome ``genome`` (its folder) and is
    whole codons. ``left`` counts what was passed over (``incomplete``, ``gap``, ``not_codons``). The protein is the
    plain standard-code translation, a stop codon inside it as ``*``, a codon with an unknown base as ``X``.
    RefSeq's ``unknown_transcript_N`` (gene segments joined by rearrangement, many genes under one id) is passed
    over as incomplete."""
    left = left if left is not None else {}
    for k in ("incomplete", "gap", "not_codons"):
        left.setdefault(k, 0)
    contigs = pl.read_parquet(genome / "contigs.parquet").sort("chrom", "start")
    by_chrom = {c[0]: g for c, g in contigs.group_by("chrom", maintain_order=True)}
    bases = np.memmap(genome / "bases.u8", dtype=np.uint8, mode="r")
    for tid, t in transcripts(gtf).items():
        g = by_chrom.get(t["chrom"])
        if not t["ok"] or g is None or tid.startswith("unknown_transcript"):
            left["incomplete"] += 1
            continue
        pos = coding_positions(t["cds"], t["strand"])
        if len(pos) % 3:
            left["not_codons"] += 1
            continue
        starts, ends, offs = g["start"].to_numpy(), g["end"].to_numpy(), g["offset"].to_numpy()
        j = np.searchsorted(starts, pos, side="right") - 1
        if (j < 0).any() or (pos >= ends[np.maximum(j, 0)]).any():
            left["gap"] += 1
            continue
        glob = offs[j] + pos - starts[j]
        seq = "".join(BASES[b] if b < 4 else "N" for b in np.asarray(bases[np.sort(glob)])[np.argsort(np.argsort(glob))])
        if t["strand"] == "-":
            seq = "".join(COMP[x] for x in seq)
        yield tid, t, glob.reshape(-1, 3), "".join(CODON.get(seq[i:i + 3], "X") for i in range(0, len(seq), 3))
