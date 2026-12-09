"""Every possible single-base substitution in the coding sequence of one transcript per gene, with what it does to
the protein: the table a variant-effect fit hangs its labels and its protein-model scores on.

    uv run python scripts/kron_dna/prep_coding_universe.py build GTF.gz OUT_DIR --codon-store STORE [--name hg38]
    uv run python scripts/kron_dna/prep_coding_universe.py annotate OUT_DIR --ensembl DIR

``build`` walks the transcripts the codon store kept (``STORE/codons.parquet``; the same reading of the same GTF, so
residue i is the store's codon i) and writes, per chromosome, ``OUT_DIR/universe/<chrom>.parquet`` with one row per
(base, alternative): chrom, pos (1-based), ref, alt (both on the genome's plus strand), g (the layout offset),
transcript, residue (0-based), codon_pos (0-2, in reading order), wt, mt (amino acids, ``*`` a stop), kind
(``missense``, ``synonymous``, ``stop_gained``, ``stop_lost``, ``start_lost``: any change of the first codon) and
codon_row (the row of the store's codon). ``OUT_DIR/proteins.parquet`` has each transcript's gene, protein name,
strand and its translation, the sequence a protein model is to be run on so that ``residue`` indexes it directly.

``annotate`` adds, per chromosome, what an Ensembl variation table (core + groups/frequency + groups/predictors, as
just-dna-lite lays them out) knows of each row, joined on chrom, pos, ref, alt: ``listed`` (the allele is in the
table at all), ``af_gnomad`` (the larger of exomes and genomes), ``af_1kg``, ``alphamissense``, ``revel``. A row that
is not listed is a substitution no listed person carries: the 'unobserved' class of a frequency-based weak label.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import typer

app = typer.Typer(add_completion=False)
LETTER = "ACGT"
AA64 = None


def aa_table() -> np.ndarray:
    """Amino acid (one byte) of the codon ``16 a + 4 b + c`` with bases coded A C G T = 0 1 2 3."""
    global AA64
    if AA64 is None:
        from kron_dna.prep.translate import CODON

        AA64 = np.array([ord(CODON[LETTER[a] + LETTER[b] + LETTER[c]]) for a in range(4) for b in range(4)
                         for c in range(4)], dtype=np.uint8)
    return AA64


def substitutions(glob: np.ndarray, codes: np.ndarray, minus: bool) -> dict[str, np.ndarray]:
    """The nine substitutions of each codon. ``glob [n, 3]``: layout offsets in reading order; ``codes [n, 3]``: the
    bases on the coding strand in reading order (0-3; a codon with a 4 is passed over). Returns arrays over the kept
    rows: g, ref and alt (codes on the genome's plus strand), residue, codon_pos, wt, mt (bytes), kind (0 missense,
    1 synonymous, 2 stop_gained, 3 stop_lost, 4 start_lost)."""
    table = aa_table()
    n = len(glob)
    ok = (codes < 4).all(1)
    res = np.repeat(np.arange(n), 9)
    cpos = np.tile(np.repeat(np.arange(3), 3), n)
    step = np.tile(np.tile(np.arange(1, 4), 3), n)                       # the alternative: the base moved by 1, 2 or 3
    ref_c = codes[res, cpos]                                             # on the coding strand
    alt_c = (ref_c + step) % 4
    weight = np.array([16, 4, 1])[cpos]
    idx = (codes.clip(0, 3) * np.array([16, 4, 1])).sum(1)[res]
    wt, mt = table[idx], table[idx + (alt_c - ref_c) * weight]
    stop = ord("*")
    kind = np.where(mt == wt, 1, np.where(mt == stop, 2, np.where(wt == stop, 3, 0))).astype(np.uint8)
    kind[(res == 0) & (mt != wt)] = 4
    keep = ok[res]
    plus = (lambda c: 3 - c) if minus else (lambda c: c)
    return dict(g=glob[res, cpos][keep], ref=plus(ref_c)[keep].astype(np.uint8), alt=plus(alt_c)[keep].astype(np.uint8),
                residue=res[keep].astype(np.int32), codon_pos=cpos[keep].astype(np.uint8), wt=wt[keep], mt=mt[keep],
                kind=kind[keep])


KINDS = ["missense", "synonymous", "stop_gained", "stop_lost", "start_lost"]


@app.command()
def build(gtf: Path, out: Path, codon_store: Path = typer.Option(...), name: str = "hg38") -> None:
    from kron_core.paths import interim_dir
    from kron_dna import genome_variants as GV
    from kron_dna.prep.translate import translated

    genome = interim_dir("genome", name)
    bases = np.memmap(genome / "bases.u8", dtype=np.uint8, mode="r")
    contigs = pl.read_parquet(genome / "contigs.parquet").sort("offset")
    c_chrom, c_start, c_off = contigs["chrom"].to_list(), contigs["start"].to_numpy(), contigs["offset"].to_numpy()
    kept = pl.read_parquet(codon_store / "codons.parquet")
    want = dict(zip(kept["transcript"].to_list(), kept.iter_rows(named=True)))
    cj = json.loads((codon_store / "codons.json").read_text())
    store_pos = np.fromfile(codon_store / "pos.i64", dtype=np.int64).reshape(int(cj["codons"]), 3)
    (out / "universe").mkdir(parents=True, exist_ok=True)
    per_chrom: dict[str, list] = {}
    proteins, counts, t0 = [], np.zeros(len(KINDS), dtype=np.int64), time.time()
    for tid, t, glob, prot in translated(gtf, genome):
        if tid not in want:
            continue
        minus = t["strand"] == "-"
        codes = np.asarray(bases[np.sort(glob.reshape(-1))])[np.argsort(np.argsort(glob.reshape(-1)))].reshape(-1, 3)
        codes = np.where(codes < 4, 3 - codes, 4) if minus else codes          # complement: the coding strand
        s = substitutions(glob, codes.astype(np.int64), minus)
        row = GV.codons_at(store_pos, glob[:, 0])                              # the store's row of each codon
        row = np.where((row >= 0) & (store_pos[np.maximum(row, 0)] == glob).all(1), row, -1)
        s["codon_row"] = row[s["residue"]]
        s["transcript"] = np.full(len(s["g"]), len(proteins), dtype=np.int32)
        per_chrom.setdefault(t["chrom"], []).append(s)
        counts += np.bincount(s["kind"], minlength=len(KINDS))
        proteins.append(dict(transcript=tid, gene=t["gene"], protein=want[tid]["protein"], strand=t["strand"],
                             chrom=t["chrom"], residues=len(prot), sequence=prot))
    names = [p["transcript"] for p in proteins]
    rows = 0
    for chrom, parts in per_chrom.items():
        a = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        j = np.searchsorted(c_off, a["g"], side="right") - 1
        assert all(c_chrom[int(x)] == chrom for x in np.unique(j)), chrom
        order = np.argsort(a["g"], kind="stable")
        df = pl.DataFrame(dict(
            chrom=pl.Series([chrom] * len(order), dtype=pl.Categorical),
            pos=(a["g"] - c_off[j] + c_start[j] + 1)[order], ref=np.array(list(LETTER))[a["ref"][order]],
            alt=np.array(list(LETTER))[a["alt"][order]], g=a["g"][order],
            transcript=pl.Series(np.array(names)[a["transcript"][order]], dtype=pl.Categorical),
            residue=a["residue"][order], codon_pos=a["codon_pos"][order],
            wt=a["wt"][order].view("S1").astype(str), mt=a["mt"][order].view("S1").astype(str),
            kind=pl.Series(np.array(KINDS)[a["kind"][order]], dtype=pl.Categorical), codon_row=a["codon_row"][order]))
        df.write_parquet(out / "universe" / f"{chrom}.parquet")
        rows += df.height
    pl.DataFrame(proteins).write_parquet(out / "proteins.parquet")
    note = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), genome=name, gtf=gtf.name, codon_store=codon_store.name,
                transcripts=len(proteins), transcripts_of_the_store=kept.height, rows=rows,
                by_kind={k: int(v) for k, v in zip(KINDS, counts)}, chromosomes=sorted(per_chrom),
                seconds=round(time.time() - t0))
    (out / "universe.json").write_text(json.dumps(note, indent=1))
    typer.echo(json.dumps(note))


@app.command()
def annotate(out: Path, ensembl: Path = typer.Option(..., help="the Ensembl variation folder (data/, groups/)")) -> None:
    done, listed, common = 0, 0, 0
    (out / "annotated").mkdir(exist_ok=True)
    for f in sorted((out / "universe").glob("*.parquet")):
        c = f.stem.removeprefix("chr")
        core = ensembl / "data" / f"homo_sapiens-chr{c}.parquet"
        if not core.exists():
            typer.echo(f"{f.stem}: no Ensembl table, left out")
            continue
        u = pl.scan_parquet(f).with_columns(pl.col("pos").cast(pl.UInt32).alias("start"))
        e = (pl.scan_parquet(core).select("start", "ref", "alt", "row_idx")
             .filter(pl.col("ref").str.len_bytes() == 1, pl.col("alt").str.len_bytes() == 1)
             .join(pl.scan_parquet(ensembl / "groups" / "frequency" / core.name)
                   .select("row_idx", "af_gnomad_exomes", "af_gnomad_genomes", "af_1kg"), on="row_idx", how="left")
             .join(pl.scan_parquet(ensembl / "groups" / "predictors" / core.name)
                   .select("row_idx", alphamissense="alphamissense_score", revel="revel"), on="row_idx", how="left")
             .group_by("start", "ref", "alt").agg(pl.col("af_gnomad_exomes").max(), pl.col("af_gnomad_genomes").max(),
                                                  pl.col("af_1kg").max(), pl.col("alphamissense").max(),
                                                  pl.col("revel").max())
             .with_columns(listed=pl.lit(True)))
        d = (u.join(e, on=["start", "ref", "alt"], how="left")
             .with_columns(listed=pl.col("listed").fill_null(False),
                           af_gnomad=pl.max_horizontal("af_gnomad_exomes", "af_gnomad_genomes"))
             .drop("start", "af_gnomad_exomes", "af_gnomad_genomes").sort("g").collect())
        d.write_parquet(out / "annotated" / f.name)
        done, listed = done + d.height, listed + int(d["listed"].sum())
        common += int((d["af_gnomad"].fill_null(0) >= 1e-3).sum())
        typer.echo(f"{f.stem}: {d.height:,} rows, listed {int(d['listed'].sum()):,}")
    note = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), ensembl=ensembl.name, rows=done, listed=listed,
                af_gnomad_at_least_1e3=common)
    (out / "annotated.json").write_text(json.dumps(note, indent=1))
    typer.echo(json.dumps(note))


if __name__ == "__main__":
    app()
