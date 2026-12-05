"""The proteins a genome's annotation encodes, translated from the prepared genome itself, as a FASTA to look up in
the ESM Atlas (``esm_atlas_fetch.py``): one per gene, so that each protein found is, base for base, the codons that
``prep_esm_atlas_codons.py`` lays its features on.

    uv run python scripts/kron_dna/export_cds_proteins.py GTF.gz OUT.fasta.gz --name GENOME [--prefix GENOME]

Per gene the transcript tagged ``Ensembl_canonical`` when it has a usable protein, else the one with the longest;
a usable protein starts with M, has no stop codon and no unknown residue inside, and at least ``--least`` residues
(a stop codon as the last CDS codon, as GFF3-style annotations have it, is cut off). Header: ``PREFIX|transcript``
(the prefix keeps names apart when several species are fetched as one list; equal sequences from several species
are one Atlas record, and the fetch handles that). Prints what was passed over.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import typer

from kron_core.paths import interim_dir
from kron_dna.prep.translate import translated


def proteins(gtf: Path, genome: Path, least: int = 30, left: dict | None = None) -> dict[str, tuple[str, str]]:
    """``{gene: (transcript, protein)}``, the canonical transcript when usable, else the longest protein."""
    left = left if left is not None else {}
    left.setdefault("unusable", 0)
    best: dict[str, tuple] = {}
    for tid, t, _, prot in translated(gtf, genome, left):
        prot = prot[:-1] if prot.endswith("*") else prot
        if len(prot) < least or not prot.startswith("M") or "*" in prot or "X" in prot:
            left["unusable"] += 1
            continue
        rank = (t["canonical"], len(prot))
        if t["gene"] not in best or rank > best[t["gene"]][0]:
            best[t["gene"]] = (rank, tid, prot)
    return {g: (tid, prot) for g, (_, tid, prot) in best.items()}


def main(gtf: Path, out: Path, name: str = typer.Option(...), prefix: str = typer.Option("", help="default: --name"),
         least: int = typer.Option(30, help="fewest residues")) -> None:
    left: dict = {}
    got = proteins(gtf, interim_dir("genome", name), least, left)
    part = out.with_name(out.name + ".part")
    with gzip.open(part, "wt") as f:
        for gene, (tid, prot) in sorted(got.items()):
            f.write(f">{prefix or name}|{tid}\n{prot}\n")
    part.replace(out)
    typer.echo(f"{len(got):,} genes with a protein -> {out}; passed over: "
               + ", ".join(f"{k} {v:,}" for k, v in left.items()))


if __name__ == "__main__":
    typer.run(main)
