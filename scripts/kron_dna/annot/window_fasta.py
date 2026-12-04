"""A sequence-only gene finder (Tiberius, Helixer) on the gene benchmark's windows: the windows with their context as
FASTA records, and the finder's output moved back to the genome's coordinates as a GTF the label builder reads.

    uv run python scripts/kron_dna/annot/window_fasta.py fasta EVAL/windows.csv OUT.fa --name GENOME
    uv run python scripts/kron_dna/annot/window_fasta.py shift FOUND.gtf|FOUND.gff3 EVAL/windows.csv OUT.gtf

``fasta`` writes one record per window, named ``<window_id>``: the bases of its context (``context_start`` to
``context_end``, the 1,048,576 bases our own model reads around the window; N outside the assembly's sequence), so
the finder sees what the model sees and no more. ``shift`` keeps the exon, CDS and codon rows of every transcript
with a row that overlaps the record's own window, moves them to chromosome coordinates and names each transcript
``<window_id>.<its id>``. Rows that lie only in the context are dropped: another window may hold those bases, and a
gene must not be counted there from a record that was not centred on it. GFF3 rows (Helixer: ``Parent=``) and GTF
rows (Tiberius: ``transcript_id``) are both read. The result goes to ``prep_gene_structure_labels.py --projected``
and ``genes_eval.py projected``, as miniprot's and Liftoff's do.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import polars as pl
import typer

app = typer.Typer(add_completion=False)
KEEP = {"exon", "CDS", "start_codon", "stop_codon"}
LETTERS = np.frombuffer(b"ACGTN", dtype=np.uint8)


def context_codes(contigs: pl.DataFrame, bases: np.ndarray, chrom: str, lo: int, hi: int) -> np.ndarray:
    """Base codes of chrom[lo:hi); 4 (N) where the assembly has no base."""
    out = np.full(hi - lo, 4, dtype=np.uint8)
    for r in contigs.filter((pl.col("chrom") == chrom) & (pl.col("start") < hi) & (pl.col("end") > lo)).iter_rows(named=True):
        a, b = max(lo, r["start"]), min(hi, r["end"])
        out[a - lo:b - lo] = np.minimum(bases[r["offset"] + a - r["start"]:r["offset"] + b - r["start"]], 4)
    return out


@app.command()
def fasta(windows: Path, out: Path, name: str = typer.Option(..., help="the prepared genome"), width: int = 80) -> None:
    from kron_core.paths import interim_dir
    src = interim_dir("genome", name)
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    contigs = pl.read_parquet(src / "contigs.parquet")
    win = pl.read_csv(windows)
    with out.open("w") as f:
        for r in win.iter_rows(named=True):
            seq = LETTERS[context_codes(contigs, bases, r["chrom"], r["context_start"], r["context_end"])].tobytes().decode()
            f.write(f">{r['window_id']}\n")
            f.writelines(seq[i:i + width] + "\n" for i in range(0, len(seq), width))
    typer.echo(f"{win.height} records, {int((win['context_end'] - win['context_start']).sum()):,} bases -> {out}")


def transcript_of(attributes: str) -> str | None:
    m = re.search(r'transcript_id "([^"]+)"', attributes) or re.search(r"(?:^|;)Parent=([^;]+)", attributes.strip())
    return m.group(1) if m else None


def shifted(lines, win: dict[str, tuple[str, int, int, int]]):
    """GTF lines in chromosome coordinates. ``win``: {record: (chrom, context_start, window start, window end)},
    0-based, ends exclusive. ``shifted.kept`` and ``shifted.dropped`` count transcripts afterwards."""
    rows: dict[tuple[str, str], list] = {}
    for line in lines:
        f = line.rstrip("\n").split("\t")
        if line.startswith("#") or len(f) < 9 or f[2] not in KEEP or f[0] not in win:
            continue
        t = transcript_of(f[8])
        if t is not None:
            rows.setdefault((f[0], t), []).append(f)
    shifted.kept = shifted.dropped = 0
    for (rec, t), fs in rows.items():
        chrom, lo, a, b = win[rec]
        if not any(lo + int(f[3]) - 1 < b and lo + int(f[4]) > a for f in fs):
            shifted.dropped += 1
            continue
        shifted.kept += 1
        for f in fs:
            yield "\t".join([chrom, f[1], f[2], str(int(f[3]) + lo), str(int(f[4]) + lo), f[5], f[6], f[7],
                             f'gene_id "{rec}.{t}"; transcript_id "{rec}.{t}";']) + "\n"


@app.command()
def shift(found: Path, windows: Path, out: Path) -> None:
    win = {r["window_id"]: (r["chrom"], r["context_start"], r["start"], r["end"])
           for r in pl.read_csv(windows).iter_rows(named=True)}
    with found.open() as f, out.open("w") as g:
        g.writelines(shifted(f, win))
    typer.echo(f"{shifted.kept} transcripts kept, {shifted.dropped} only in a context dropped -> {out}")


if __name__ == "__main__":
    app()
