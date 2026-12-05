"""miniprot's GFF (``--gff``: mRNA, CDS and stop_codon rows per aligned protein) as a GTF the label builder reads.

    uv run python scripts/kron_dna/annot/miniprot_to_gtf.py IN.gff OUT.gtf [--min-identity 0.0] [--rank 1] [--per-locus]

Per aligned protein: its CDS rows as they are, the stop codon when miniprot found one, and exon rows made of the
CDS and stop codon joined where they touch (a protein alignment knows no untranslated ends, so the exons are the
coding ones). ``transcript_id`` is miniprot's alignment id, ``gene_id`` the protein's name. Alignments of a rank
above ``--rank`` (a protein's second-best places) and under ``--min-identity`` are left out; how many is printed.

``--per-locus`` is for a protein set pooled from several species, where each gene is hit by its relative from every
one of them: of the alignments whose coding rows share a base on one strand, only the one with the highest alignment
score (the mRNA row's sixth column) stays, taken greedily from the best down. ``convert.crowded`` counts the rest.
"""
from __future__ import annotations

from bisect import bisect_left
from pathlib import Path

import typer


def attrs(text: str) -> dict:
    return dict(kv.split("=", 1) for kv in text.strip().split(";") if "=" in kv)


def best_per_locus(parts: dict[str, list], score: dict[str, float]) -> set[str]:
    """Ids of the alignments that stay under ``--per-locus``: best score first, an alignment stays unless one of
    its coding rows shares a base with a row of one already kept on the same contig and strand."""
    kept: dict[tuple, list] = {}        # (contig, strand) -> sorted, disjoint (start, end) of the kept rows
    stay: set[str] = set()
    for tid in sorted(parts, key=lambda t: (-score.get(t, 0.0), t)):
        rows = parts[tid]
        have = kept.setdefault((rows[0][0], rows[0][4]), [])
        spans = sorted((s, e) for _, _, s, e, _, _ in rows)
        free = True
        for s, e in spans:
            i = bisect_left(have, (s, s))
            if (i < len(have) and have[i][0] <= e) or (i > 0 and have[i - 1][1] >= s):
                free = False
                break
        if free:
            stay.add(tid)
            for s, e in spans:          # an alignment's own rows may touch or overlap (CDS and stop codon)
                i = bisect_left(have, (s, s))
                if i > 0 and have[i - 1][1] >= s:
                    i -= 1
                    s, e = have[i][0], max(have[i][1], e)
                    del have[i]
                while i < len(have) and have[i][0] <= e:
                    e = max(e, have[i][1])
                    del have[i]
                have.insert(i, (s, e))
    return stay


def convert(lines, min_identity: float = 0.0, rank: int = 1, per_locus: bool = False):
    """Yields GTF lines; ``convert.kept`` and ``convert.dropped`` count alignments afterwards, ``convert.crowded``
    those ``per_locus`` left out (they are not in ``kept``)."""
    keep: dict[str, str] = {}
    score: dict[str, float] = {}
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
                score[a["ID"]] = float(f[5]) if f[5] not in (".", "") else 0.0
        elif f[2] in ("CDS", "stop_codon") and a.get("Parent") in keep:
            parts.setdefault(a["Parent"], []).append((f[0], f[2], int(f[3]), int(f[4]), f[6], f[7]))
    crowded = 0
    if per_locus:
        stay = best_per_locus(parts, score)
        crowded = len(parts) - len(stay)
        parts = {t: r for t, r in parts.items() if t in stay}
    convert.kept, convert.dropped, convert.crowded = kept - crowded, dropped, crowded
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


def main(src: Path, out: Path, min_identity: float = 0.0, rank: int = 1, per_locus: bool = False) -> None:
    part = out.with_name(out.name + ".part")
    with open(src) as f, open(part, "w") as o:
        for line in convert(f, min_identity, rank, per_locus):
            o.write(line)
    part.replace(out)
    typer.echo(f"{convert.kept:,} alignments kept, {convert.dropped:,} left out (rank above {rank} or identity "
               f"under {min_identity})" + (f", {convert.crowded:,} under a better one at their locus"
                                           if per_locus else ""))


if __name__ == "__main__":
    typer.run(main)
