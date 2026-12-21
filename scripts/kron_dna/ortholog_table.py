"""One-to-one orthologs of human protein-coding genes in many prepared genomes, each with a window on its start.

    uv run python scripts/kron_dna/ortholog_table.py OUT.parquet --genomes GENOMES.tsv \
        --gene-info Homo_sapiens.gene_info.gz --orthologs gene_orthologs.gz [--window 131072] [--grid 64]

For comparing a gene across species (Anton, 20 Dec 2026: ortholog embeddings of long- and short-lived species):
the same gene, found by NCBI's own ortholog calls, with one window per species placed the same way.

``GENOMES.tsv`` has a ``genome`` column (prepared genomes; other columns are carried into the summary). A genome's
annotation is the GTF its ortholog split was built from (``tracks/<genome>/split-orthologs-v1/split.json``, its
``inputs``), so the genes are the ones every other store of that genome rests on.

**One-to-one, both ways:** a gene of the genome counts for a human gene when NCBI calls it that gene's ortholog
(its own ``NCBIOrtholog`` tag, or a pair in ``--orthologs``) and names no second human gene; a human gene is kept
for the genome when exactly one of its genes counts for it. Symbols are never used: a shared name is not an
ortholog call. A human gene with two co-orthologs in a genome (a lineage's duplication) is absent there, which
is the point: the comparison is between single counterparts.

**The window:** ``--window`` bases with the gene's first transcribed base (its start on the plus strand, its last
base on the minus strand) in the middle, its first base on ``--grid`` of the genome's global layout, wholly inside
the placed stretch that holds the gene's start; ``window_ok`` is false where the stretch is too short, and such a
row has no window. The strand is kept: a reader that wants every gene read 5' to 3' reverse-complements the
minus-strand windows.

Rows: human_gene_id, human_symbol, human_chrom, genome, gene_id, symbol, sequence, start, end, strand, tss,
window_ok, window_start, window_end, global_start. ``OUT.json`` beside it: per genome the genes, the one-to-one
count and the windows placed; and how many human genes have a window in every genome, in 90 % and in half.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
from bisect import bisect_right
from pathlib import Path

import polars as pl
import typer

from kron_core.paths import interim_dir

_s = importlib.util.spec_from_file_location("prep_ortholog_split", Path(__file__).with_name("prep_ortholog_split.py"))
_split = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_split)
ATTR = _split.ATTR


def human_coding(gene_info: Path) -> dict[int, tuple[str, str]]:
    """Human protein-coding genes: GeneID -> (symbol, chromosome)."""
    out = {}
    with gzip.open(gene_info, "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[0] == "9606" and p[9] == "protein-coding":
                out[int(p[1])] = (p[2], p[6])
    return out


def pairs_to_human(path: Path, human: set[int]) -> dict[int, set[int]]:
    """Another species' GeneID -> the human GeneIDs NCBI pairs it with (``gene_orthologs``, both directions)."""
    out: dict[int, set[int]] = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            t1, g1, _, t2, g2 = line.rstrip("\n").split("\t")
            if t1 == "9606" and int(g1) in human:
                out.setdefault(int(g2), set()).add(int(g1))
            elif t2 == "9606" and int(g2) in human:
                out.setdefault(int(g1), set()).add(int(g2))
    return out


def genes_of(gtf: Path) -> list[dict]:
    """The ``gene`` rows of a RefSeq GTF with their strand, GeneID and ``NCBIOrtholog`` tags."""
    out = []
    with (gzip.open if str(gtf).endswith(".gz") else open)(gtf, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9 or p[2] != "gene":
                continue
            kv = ATTR.findall(p[8])
            a = dict(kv)
            xref = [v for k, v in kv if k == "db_xref"]
            out.append(dict(chrom=p[0], start=int(p[3]) - 1, end=int(p[4]), strand=p[6],
                            symbol=a.get("gene", a.get("gene_id", "")),
                            gene_id=next((int(x.split(":")[1]) for x in xref if x.startswith("GeneID:")), None),
                            orth={int(x.split(":")[1]) for x in xref if x.startswith("NCBIOrtholog:")}))
    return out


def one_to_one(genes: list[dict], human: set[int], pairs: dict[int, set[int]]) -> dict[int, dict]:
    """Human GeneID -> the genome's one gene that counts for it and for no other human gene."""
    claims: dict[int, list[dict]] = {}
    for g in genes:
        partners = (g["orth"] | pairs.get(g["gene_id"], set())) & human
        if len(partners) == 1:
            claims.setdefault(next(iter(partners)), []).append(g)
    return {h: gs[0] for h, gs in claims.items() if len(gs) == 1}


def window_of(g: dict, placed: dict, starts: dict, window: int, grid: int) -> tuple[int, int] | None:
    """(start in the sequence, global start) of the window around ``g``'s first transcribed base, or None when the
    placed stretch holding that base cannot hold the window. ``placed``: sequence -> sorted (start, end, offset)."""
    c = g["chrom"]
    if c not in placed:
        return None
    tss = g["start"] if g["strand"] != "-" else g["end"] - 1
    k = bisect_right(starts[c], tss) - 1
    if k < 0:
        return None
    cs, ce, off = placed[c][k]
    if not cs <= tss < ce or ce - cs < window:
        return None
    gl = (off + tss - cs - window // 2) // grid * grid               # on the grid of the global layout
    gl = min(max(gl, -(-off // grid) * grid), (off + ce - cs - window) // grid * grid)   # kept inside the stretch
    if gl < off or gl + window > off + ce - cs:
        return None
    return cs + gl - off, gl


def main(out: Path, genomes: Path = typer.Option(...), gene_info: Path = typer.Option(...),
         orthologs: Path = typer.Option(...), window: int = 131072, grid: int = 64,
         split: str = "split-orthologs-v1") -> None:
    listed = pl.read_csv(genomes, separator="\t", infer_schema_length=5000)
    human = human_coding(gene_info)
    pairs = pairs_to_human(orthologs, set(human))
    rows, summary = [], {}
    for name in listed["genome"].to_list():
        rec = json.loads((interim_dir("tracks", name) / split / "split.json").read_text())
        gtf = next(Path(p) for p in rec["inputs"] if ".gtf" in Path(p).name)
        idx = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet").sort("chrom", "start")
        placed: dict = {}
        for r in idx.iter_rows(named=True):
            placed.setdefault(r["chrom"], []).append((r["start"], r["end"], r["offset"]))
        starts = {c: [x[0] for x in v] for c, v in placed.items()}
        genes = genes_of(gtf)
        got = one_to_one(genes, set(human), pairs)
        ok = 0
        for h, g in got.items():
            w = window_of(g, placed, starts, window, grid)
            ok += w is not None
            rows.append(dict(human_gene_id=h, human_symbol=human[h][0], human_chrom=human[h][1], genome=name,
                             gene_id=g["gene_id"], symbol=g["symbol"], sequence=g["chrom"], start=g["start"],
                             end=g["end"], strand=g["strand"], tss=g["start"] if g["strand"] != "-" else g["end"] - 1,
                             window_ok=w is not None, window_start=w[0] if w else None,
                             window_end=w[0] + window if w else None, global_start=w[1] if w else None))
        summary[name] = dict(gtf=gtf.name, genes=len(genes), one_to_one=len(got), windows=ok)
        typer.echo(f"{name}: {len(genes)} genes, {len(got)} one-to-one with a human protein-coding gene, {ok} windows")
    df = pl.DataFrame(rows, schema_overrides=dict(window_start=pl.Int64, window_end=pl.Int64, global_start=pl.Int64))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    n = len(summary)
    per = df.filter(pl.col("window_ok")).group_by("human_gene_id").agg(pl.col("genome").n_unique().alias("n"))["n"]
    cover = dict(every_genome=int((per == n).sum()), nine_in_ten=int((per >= 0.9 * n).sum()), half=int((per >= 0.5 * n).sum()))
    out.with_suffix(".json").write_text(json.dumps(dict(window=window, grid=grid, human_protein_coding=len(human),
                                                        genomes=summary, human_genes_with_a_window_in=cover), indent=1))
    typer.echo(f"{df.height} rows for {n} genomes -> {out}; human genes with a window in every genome "
               f"{cover['every_genome']}, in 90 % {cover['nine_in_ten']}, in half {cover['half']}")


if __name__ == "__main__":
    typer.run(main)
