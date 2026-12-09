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


def context(bases: np.ndarray, g: np.ndarray, ref: np.ndarray, alt: np.ndarray) -> np.ndarray:
    """The mutation class of each substitution, 0-95: the base before, the reference, the base after and the
    alternative, read on the strand where the reference is a pyrimidine (so a class and its reverse complement are
    one). ``ref``, ``alt``: codes on the plus strand; -1 where a neighbour is not A, C, G or T."""
    left, right = np.asarray(bases[g - 1]).astype(np.int64), np.asarray(bases[g + 1]).astype(np.int64)
    ref, alt = ref.astype(np.int64), alt.astype(np.int64)
    ok = (left < 4) & (right < 4)
    purine = (ref == 0) | (ref == 2)
    a = np.where(purine, 3 - right, left).clip(0, 3)
    b = np.where(purine, 3 - left, right).clip(0, 3)
    r, x = np.where(purine, 3 - ref, ref), np.where(purine, 3 - alt, alt)          # r is C (1) or T (3)
    x = x - (x > r)                                                                 # the alternative, 0-2
    return np.where(ok, (((r == 3) * 4 + a) * 4 + b) * 3 + x, -1)


def matched(benign: np.ndarray, key: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Rows of a weak-label sample: at most ``n`` benign rows drawn by seed (0: all), and for each mutation class as
    many of the other rows as benign ones (fewer of both where a class runs short). Returns sorted row indices."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(key))
    order = order[key[order] >= 0]
    ben, oth = order[benign[order]], order[~benign[order]]
    if n:
        ben = ben[:n]

    def rank(rows):                                      # the position of each row among the rows of its class
        by = np.argsort(key[rows], kind="stable")
        k = key[rows][by]
        start = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        out = np.empty(len(rows), dtype=np.int64)
        out[by] = np.arange(len(rows)) - np.repeat(start, np.diff(np.r_[start, len(rows)]))
        return out

    have = np.minimum(np.bincount(key[ben], minlength=96), np.bincount(key[oth], minlength=96))
    keep = np.concatenate([ben[rank(ben) < have[key[ben]]], oth[rank(oth) < have[key[oth]]]])
    return np.sort(keep)


@app.command()
def sample(out: Path, common: float = typer.Option(1e-4, help="gnomAD frequency from which a substitution counts "
                                                              "as tolerated"),
           n: int = typer.Option(20000, help="tolerated rows drawn (0: all); as many unobserved ones are added"),
           leave_out: str = typer.Option("chr8,chr9,chr3,chr10,chr16,chrY", help="chromosomes never drawn from"),
           name: str = "hg38", seed: int = 0, tag: str = "weak") -> None:
    """A frequency-based weak-label sample of the annotated missense rows, as AlphaMissense's: label 0 where gnomAD
    has the substitution at ``--common`` or more, label 1 where no table lists it at all, the two matched by
    mutation class (:func:`context`), so a fit cannot learn the mutation rate in place of the damage. Written as
    ``OUT/<tag>/sample.parquet`` (the annotated columns, ``id``, ``label``, ``context``) and ``sample.vcf``, laid out
    as ClinVar's (label 1 as Pathogenic, 0 as Benign), which ``kron-dna genome-clinvar --vcf ... --per-class 0``
    scores."""
    from kron_core.paths import interim_dir

    bases = np.memmap(interim_dir("genome", name) / "bases.u8", dtype=np.uint8, mode="r")
    left = leave_out.split(",")
    d = (pl.scan_parquet(out / "annotated" / "*.parquet")
         .filter(pl.col("kind").cast(pl.String) == "missense", ~pl.col("chrom").cast(pl.String).is_in(left),
                 (pl.col("af_gnomad").fill_null(0) >= common) | ~pl.col("listed"))
         .with_columns(pl.col("chrom").cast(pl.String), pl.col("transcript").cast(pl.String),
                       pl.col("kind").cast(pl.String)).collect())
    code = {b: i for i, b in enumerate(LETTER)}
    key = context(bases, d["g"].to_numpy(), d["ref"].replace_strict(code, return_dtype=pl.Int64).to_numpy(),
                  d["alt"].replace_strict(code, return_dtype=pl.Int64).to_numpy())
    benign = d["listed"].to_numpy()
    rows = matched(benign, key, n, seed)
    s = (d.with_columns(context=pl.Series(key), label=pl.Series((~benign).astype(np.int8)))[rows]
         .unique(["chrom", "pos", "ref", "alt"], keep="first", maintain_order=True))
    s = s.with_columns(id=pl.format("w{}", pl.int_range(pl.len())))
    genes = dict(pl.read_parquet(out / "proteins.parquet").select("transcript", "gene").iter_rows())
    (out / tag).mkdir(exist_ok=True)
    s.write_parquet(out / tag / "sample.parquet")
    write_vcf(s, genes, out / tag / "sample.vcf")
    note = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), common=common, left_out=left, seed=seed,
                candidates=dict(tolerated=int(benign.sum()), unobserved=int((~benign).sum())),
                rows=s.height, tolerated=int((s["label"] == 0).sum()), unobserved=int((s["label"] == 1).sum()),
                classes=int(s["context"].n_unique()))
    (out / tag / "sample.json").write_text(json.dumps(note, indent=1))
    typer.echo(json.dumps(note))


def write_vcf(s: pl.DataFrame, genes: dict[str, str], path: Path) -> None:
    """The sample as a VCF with ClinVar's three INFO fields, in the order of the table."""
    head = ["##fileformat=VCFv4.1",
            '##INFO=<ID=CLNREVSTAT,Number=.,Type=String,Description="weak label: not a review status">',
            '##INFO=<ID=CLNSIG,Number=.,Type=String,Description="weak label: Benign = common in gnomAD, '
            'Pathogenic = listed nowhere">',
            '##INFO=<ID=GENEINFO,Number=1,Type=String,Description="gene of the transcript">',
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"]
    with open(path, "w") as f:
        f.write("\n".join(head) + "\n")
        for chrom, pos, ref, alt, vid, tid, label in s.select("chrom", "pos", "ref", "alt", "id", "transcript",
                                                               "label").iter_rows():
            sig = "Pathogenic" if label else "Benign"
            f.write(f"{chrom.removeprefix('chr')}\t{pos}\t{vid}\t{ref}\t{alt}\t.\t.\t"
                    f"CLNREVSTAT=criteria_provided,_weak_label;CLNSIG={sig};GENEINFO={genes.get(tid, tid)}:0\n")


if __name__ == "__main__":
    app()
