"""Do the chromosomes reads were aligned to match the prepared genome? Prints the longest shared chromosome.

    uv run python scripts/kron_dna/reads_t2t/genome_names.py FASTA.fai --name GENOME

Tracks are binned by chromosome name. An index built from a FASTA with other names (``1`` against ``chr1``, accession
names) would give a store of zeros with a warning, not a failure, so this stops first: every chromosome of the
prepared genome (``contigs.parquet``) must be in the FASTA index with a length that holds it. The printed name is the
one the source check reads (``check_stranded_store.py source --chrom``).
"""
from __future__ import annotations

from pathlib import Path

import typer


def compare(fai: dict[str, int], prepared: dict[str, int]) -> tuple[list[str], str]:
    """(what is wrong, the longest chromosome both have). ``fai``: name -> length; ``prepared``: name -> last base."""
    wrong = [f"{c}: not in the FASTA index" for c in prepared if c not in fai]
    wrong += [f"{c}: {fai[c]:,} bases in the FASTA, the prepared genome reaches {n:,}"
              for c, n in prepared.items() if c in fai and fai[c] < n]
    shared = [c for c in prepared if c in fai]
    return wrong, (max(shared, key=lambda c: prepared[c]) if shared else "")


def main(fai: Path, name: str = "chm13v2") -> None:
    import polars as pl

    from kron_core.paths import interim_dir

    idx = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet")
    prepared = {r["chrom"]: int(r["end"]) for r in idx.group_by("chrom").agg(pl.col("end").max()).iter_rows(named=True)}
    have = {ln.split("\t")[0]: int(ln.split("\t")[1]) for ln in fai.read_text().splitlines() if ln.strip()}
    wrong, longest = compare(have, prepared)
    if wrong:
        typer.echo(f"{fai} does not match the prepared genome {name}: " + "; ".join(wrong[:8])
                   + (f"; and {len(wrong) - 8} more" if len(wrong) > 8 else ""), err=True)
        raise typer.Exit(2)
    typer.echo(longest)


if __name__ == "__main__":
    typer.run(main)
