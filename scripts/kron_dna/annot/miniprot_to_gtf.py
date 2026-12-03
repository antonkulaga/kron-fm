"""miniprot's GFF (``--gff``: mRNA, CDS and stop_codon rows per aligned protein) as a GTF the label builder reads.

    uv run python scripts/kron_dna/annot/miniprot_to_gtf.py IN.gff OUT.gtf [--min-identity 0.0] [--rank 1]

Per aligned protein: its CDS rows as they are, the stop codon when miniprot found one, and exon rows made of the
CDS and stop codon joined where they touch (a protein alignment knows no untranslated ends, so the exons are the
coding ones). ``transcript_id`` is miniprot's alignment id, ``gene_id`` the protein's name. Alignments of a rank
above ``--rank`` (a protein's second-best places) and under ``--min-identity`` are left out; how many is printed.
"""
from __future__ import annotations

from pathlib import Path

import typer


def attrs(text: str) -> dict:
    return dict(kv.split("=", 1) for kv in text.strip().split(";") if "=" in kv)


def convert(lines, min_identity: float = 0.0, rank: int = 1):
    """Yields GTF lines; ``convert.kept`` and ``convert.dropped`` count alignments afterwards."""
    keep: dict[str, str] = {}
    parts: dict[str, list] = {}
    kept = dropped = 0
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 9:
            continue
        a = attrs(f[8])
        if f[2] == "mRNA":
            ok = int(a.get("Rank", 1)) <= rank and float(a.get("Identity", 1.0)) >= min_identity
            kept, dropped = kept + ok, dropped + (not ok)
            if ok:
                keep[a["ID"]] = a.get("Target", a["ID"]).split()[0]
        elif f[2] in ("CDS", "stop_codon") and a.get("Parent") in keep:
            parts.setdefault(a["Parent"], []).append((f[0], f[2], int(f[3]), int(f[4]), f[6], f[7]))
    convert.kept, convert.dropped = kept, dropped
    for tid, rows in parts.items():
        tag = f'gene_id "{keep[tid]}"; transcript_id "{tid}";'
        spans = sorted((s, e) for _, _, s, e, _, _ in rows)
        exons = [list(spans[0])]
        for s, e in spans[1:]:
            if s <= exons[-1][1] + 1:
                exons[-1][1] = max(exons[-1][1], e)
            else:
                exons.append([s, e])
        chrom, strand = rows[0][0], rows[0][4]
        for s, e in exons:
            yield f"{chrom}\tminiprot\texon\t{s}\t{e}\t.\t{strand}\t.\t{tag}\n"
        for c, kind, s, e, st, ph in rows:
            yield f"{c}\tminiprot\t{kind}\t{s}\t{e}\t.\t{st}\t{ph}\t{tag}\n"


def main(src: Path, out: Path, min_identity: float = 0.0, rank: int = 1) -> None:
    part = out.with_name(out.name + ".part")
    with open(src) as f, open(part, "w") as o:
        for line in convert(f, min_identity, rank):
            o.write(line)
    part.replace(out)
    typer.echo(f"{convert.kept:,} alignments kept, {convert.dropped:,} left out (rank above {rank} or identity "
               f"under {min_identity})")


if __name__ == "__main__":
    typer.run(main)
