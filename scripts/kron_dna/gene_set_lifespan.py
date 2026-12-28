"""Do DNA-repair and pro-longevity genes carry more lifespan signal in the encoder's embedding than other genes?

    python scripts/kron_dna/gene_set_lifespan.py sets SETS.tsv --wood PAGE.html --genage-human genage_human.csv \
        --genage-models genage_models.csv --opengenes SEARCH.json --gene-info Homo_sapiens.gene_info.gz \
        --orthologs gene_orthologs.gz
    python scripts/kron_dna/gene_set_lifespan.py panel PANEL.parquet --orthologs ORTHOLOGS.parquet \
        --species SPECIES.tsv --sets SETS.tsv [--have EARLIER_PANEL.parquet] [--presence 0.9] [--pool-factor 3]
    python scripts/kron_dna/gene_set_lifespan.py distances DIST.npz --panel PANEL.parquet \
        --trained DIR[,DIR] --random DIR[,DIR] --composition DIR[,DIR] [--pairs PAIRS.parquet]
    python scripts/kron_dna/gene_set_lifespan.py analyse OUT.json --panel PANEL.parquet --distances DIST.npz
    python scripts/kron_dna/gene_set_lifespan.py predict OUT.json --panel PANEL.parquet \
        --trained DIR[,DIR] --random DIR[,DIR] --composition DIR[,DIR]

The comparison (Anton, 28 Dec 2026): take the embeddings of DNA-repair and other pro-longevity genes, compare them
between species, and see whether long-lived species cluster or are predicted in any way. ``species_embedding.py``
pooled 489 genes chosen without regard to function; here the genes are chosen by function, each gene is looked at
on its own, and the claim to test is "these genes carry more lifespan signal than other genes do". Everything
below was fixed before any embedding of these genes was read.

**Gene sets** (``sets``; human genes by NCBI GeneID). ``DNA repair``: R. Wood's Human DNA Repair Genes page (the
GeneID in each row's link, else the symbol looked up in NCBI's gene_info). ``GenAge human``: genage_human.csv.
``GenAge mouse pro-longevity``: the mouse rows of genage_models.csv marked Pro-Longevity, carried to human by
NCBI's gene_orthologs (the file names no human ortholog; worm, fly and yeast rows are not carried: NCBI's table
has no orthologs for them). ``Open Genes lifespan-extending``: Open Genes entries with the criterion "Changes in
gene activity extend mammalian lifespan" or "... extend non-mammalian lifespan". Three sets are primary: ``DNA
repair``, ``pro-longevity`` (the union of the last three) and ``repair or pro-longevity``; the single sources are
secondary. A gene named by any list (the anti-longevity mouse genes and every Open Genes entry too) is kept out
of the comparison pool.

**Panel** (``panel``). The species of an earlier ``species_embedding.py panel``. A gene is kept when at least
``--presence`` of the species have a one-to-one ortholog with a window that has its first transcribed base in
the middle; a species without one is missing for that gene and nothing is imputed. The comparison pool: genes of
no list, by the same rule, ``--pool-factor`` times the union's count in each presence stratum (every species;
one to three missing; more), the genes of ``--have`` first (their vectors exist), the rest by one seeded shuffle.

**Distances** (``distances``). Six feature sets per gene: the trained and the untrained ("random") encoder, each
at the cell of the first transcribed base and as the mean over 4 kb around it, and base composition (GC and
dinucleotide shares) of the 4 kb around the start and of the whole window. Per gene and feature set, every
dimension is standardised over the species that have the gene, and the distance of two species is the Euclidean
one over the square root of the dimension count. One row per gene and species pair goes to ``--pairs``.

**Lifespan.** log10 maximum lifespan, and its residual after body mass (the straight line of log10 lifespan on
log10 mass over the panel's species). Long-lived: (q) the top quarter of that residual; (t) a list fixed from
the species table before any result: the baleen whales and the orca, Myotis, Plecotus and Rhinolophus bats, both
elephants, grey squirrel, beaver and echidna (``TEXTBOOK``; the naked mole-rat, the bowhead and man are not in
the panel).

**Per-gene statistics**, each defined so that higher means more lifespan signal, chance 0:

S1  within-clade Mantel: Spearman, over the pairs of species of one clade, of the gene's distance with the
    absolute difference in lifespan (or in the residual); the mean over clades of five species or more (four or
    more with the gene), weighted by species. Clades: AnAge order (primary), family.
S2  long-lived species sit together: per order with two or more long-lived and two or more other species, the
    mean distance of long-lived to other species minus the mean among long-lived species, over the order's mean
    distance; the mean over orders weighted by their long-lived species.
S3  convergence: the same contrast over pairs of species from two different orders (long-lived of one order to
    the others of the other, minus long-lived to long-lived), per pair of orders that both hold a long-lived
    species, weighted by the count of such pairs.

Their null for one gene: lifespan and mass moved together among the species of each order (family for S1 by
family), 1,000 times; p is the share of shuffles at or above the observed value. Phylogeny is in every shuffle.

**Set-level statistics.** (i) the mean over the set's genes of S1, S2, S3. (ii) S1, S2, S3 on the set's distance:
per species pair the mean of the per-gene distances over the genes both species have. (iii) ``predict``: ridge
regression of lifespan and of the residual from the set's species vector, whole orders (families) held out, as
``species_embedding.py analyse`` does; the score that no difference between clades can make is the rank
correlation inside held-out clades of five or more. The species vector: every gene's vector standardised per
dimension over the species that have the gene (no lifespan enters), then the mean over the set's genes that the
species has. (Changed on reading the panel's counts and before any embedding of these genes existed: the first
plan, the plain mean over the set's genes present in every species, leaves 9 repair and 15 pro-longevity genes;
it is kept as ``predict --whole``, secondary, and ``--whole --concatenate`` joins those genes' vectors instead
of averaging them.)

**The control.** The same statistics for random gene sets of the same size drawn from the pool, matched on the
presence strata (1,000 draws for (i) and (ii), 200 for (iii)). Empirical p, one-sided: the share of draws at or
above the set's value. Also every statistic for the untrained encoder and for base composition, and the paired
difference trained minus untrained and trained minus composition against the same difference in the draws.

**Primary tests** (nine: three sets by three statistics, trained encoder, mean over 4 kb): P1 (i) S1 by order on
the residual; P2 (ii) S2 with the top quarter; P3 (iii) the residual, orders held out, the rank correlation
inside held-out orders. A set "carries signal" only when its value stands above the random-gene draws (p below
0.05 / 9) and above the untrained encoder by the paired difference. All else is secondary and reported as such.

**Over genes.** Per set the count of genes with a shuffle p below 0.05 and 0.01 beside the count expected and the
share among pool genes; Benjamini-Hochberg q within the set; the top genes listed whatever the outcome.
"""
from __future__ import annotations

import csv
import gzip
import html
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import typer

sys.path.insert(0, str(Path(__file__).parent))
import species_embedding as se  # noqa: E402

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)

FEATURES = ("trained encoder, centre cell", "trained encoder, mean over 4 kb", "random encoder, centre cell",
            "random encoder, mean over 4 kb", "composition, 4 kb around the start", "composition, whole window")
PRIMARY_FEATURE = "trained encoder, mean over 4 kb"
PAIRED = {"trained encoder, centre cell": ("random encoder, centre cell", "composition, 4 kb around the start"),
          "trained encoder, mean over 4 kb": ("random encoder, mean over 4 kb", "composition, 4 kb around the start")}
SOURCES = ("wood_repair", "genage_human", "genage_mouse_pro", "opengenes_extend")
LISTED = SOURCES + ("genage_mouse_any", "opengenes_any")
SETS = {"DNA repair": ("wood_repair",),
        "pro-longevity": ("genage_human", "genage_mouse_pro", "opengenes_extend"),
        "repair or pro-longevity": SOURCES,
        "GenAge human": ("genage_human",),
        "GenAge mouse pro-longevity": ("genage_mouse_pro",),
        "Open Genes lifespan-extending": ("opengenes_extend",)}
PRIMARY_SETS = ("DNA repair", "pro-longevity", "repair or pro-longevity")
EXTEND = ("Changes in gene activity extend mammalian lifespan",
          "Changes in gene activity extend non-mammalian lifespan")
TEXTBOOK = ("Eubalaena glacialis", "Balaenoptera physalus", "Balaenoptera borealis", "Eschrichtius robustus",
            "Orcinus orca", "Myotis daubentonii", "Myotis nattereri", "Plecotus auritus",
            "Rhinolophus ferrumequinum", "Rhinolophus hipposideros", "Elephas maximus", "Loxodonta africana",
            "Sciurus carolinensis", "Castor canadensis", "Tachyglossus aculeatus")


# ---------------------------------------------------------------------------------------------------- gene lists

def wood_genes(page: str) -> list[tuple[str, int | None]]:
    """``(symbol, GeneID or None)`` per gene row of R. Wood's page: the first cell's text and the id of the row's
    Genome Data Viewer link. Rows without a nucleotide accession (headings) are skipped."""
    out = []
    for row in re.findall(r"<tr\b.*?</tr>", page, flags=re.S | re.I):
        cells = re.findall(r"<td\b.*?</td>", row, flags=re.S | re.I)
        if len(cells) < 4 or not re.search(r"nuccore|N[MR]_\d+", row):
            continue
        text = html.unescape(re.sub(r"<[^>]+>", " ", cells[0])).replace("\xa0", " ")
        symbol = re.split(r"[\s(,;]", text.strip())[0] if text.strip() else ""
        gid = re.search(r"gene/?\?id=(\d+)", row)
        if symbol:
            out.append((symbol, int(gid.group(1)) if gid else None))
    return out


def human_genes(gene_info: Path) -> tuple[dict[int, str], dict[str, int]]:
    """GeneID -> symbol of human protein-coding genes, and symbol or synonym -> GeneID (a symbol wins a synonym)."""
    by_id, by_symbol, by_synonym = {}, {}, {}
    with gzip.open(gene_info, "rt") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[0] != "9606" or p[9] != "protein-coding":
                continue
            by_id[int(p[1])] = p[2]
            by_symbol[p[2].upper()] = int(p[1])
            for s in p[4].split("|"):
                by_synonym.setdefault(s.upper(), int(p[1]))
    return by_id, {**by_synonym, **by_symbol}


def mouse_to_human(orthologs: Path, mouse_ids: set[int]) -> dict[int, list[int]]:
    """Mouse GeneID -> its human orthologs in NCBI's gene_orthologs (either direction of the line)."""
    out: dict[int, list[int]] = {}
    with gzip.open(orthologs, "rt") as f:
        for line in f:
            p = line.split("\t")
            if p[0] == "9606" and p[3] == "10090" and int(p[4]) in mouse_ids:
                out.setdefault(int(p[4]), []).append(int(p[1]))
            elif p[0] == "10090" and p[3] == "9606" and int(p[1]) in mouse_ids:
                out.setdefault(int(p[1]), []).append(int(p[4]))
    return out


@app.command()
def sets(out: Path, wood: Path = typer.Option(...), genage_human: Path = typer.Option(...),
         genage_models: Path = typer.Option(...), opengenes: Path = typer.Option(...),
         gene_info: Path = typer.Option(...), orthologs: Path = typer.Option(...)) -> None:
    by_id, by_name = human_genes(gene_info)
    member: dict[str, set[int]] = {k: set() for k in LISTED}
    note: dict[str, dict] = {}
    rows = wood_genes(wood.read_text(encoding="utf-8", errors="replace"))
    lost = []
    for symbol, gid in rows:
        gid = gid if gid in by_id else by_name.get(symbol.upper())
        (member["wood_repair"].add(gid) if gid else lost.append(symbol))
    note["wood_repair"] = dict(rows=len(rows), genes=len(member["wood_repair"]), not_matched=sorted(set(lost)))
    with open(genage_human, encoding="utf-8", errors="replace") as f:
        ids = [int(r["entrez gene id"]) for r in csv.DictReader(f) if r["entrez gene id"].strip().isdigit()]
    member["genage_human"] = {i for i in ids if i in by_id}
    note["genage_human"] = dict(rows=len(ids), genes=len(member["genage_human"]))
    with open(genage_models, encoding="utf-8", errors="replace") as f:
        models = [r for r in csv.DictReader(f)]
    mouse = [r for r in models if r["organism"] == "Mus musculus" and r["entrez gene id"].strip().isdigit()]
    to_human = mouse_to_human(orthologs, {int(r["entrez gene id"]) for r in mouse})
    for r in mouse:
        hs = [h for h in to_human.get(int(r["entrez gene id"]), []) if h in by_id]
        member["genage_mouse_any"].update(hs)
        if r["longevity influence"] == "Pro-Longevity":
            member["genage_mouse_pro"].update(hs)
    note["genage_models"] = dict(
        rows=len(models), mouse_rows=len(mouse),
        mouse_pro_longevity_rows=sum(r["longevity influence"] == "Pro-Longevity" for r in mouse),
        mouse_pro_longevity_with_a_human_ortholog=len(member["genage_mouse_pro"]),
        other_organisms_pro_longevity_rows_not_carried=sum(
            r["longevity influence"] == "Pro-Longevity" and r["organism"] != "Mus musculus" for r in models))
    items = json.loads(opengenes.read_text())["items"]
    for it in items:
        gid = it.get("ncbiId")
        if gid in by_id:
            member["opengenes_any"].add(gid)
            if any(c["name"] in EXTEND for c in (it.get("commentCause") or [])):
                member["opengenes_extend"].add(gid)
    note["opengenes"] = dict(entries=len(items), genes=len(member["opengenes_any"]),
                             lifespan_extending=len(member["opengenes_extend"]))
    every = sorted(set().union(*member.values()))
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["human_gene_id", "symbol", *LISTED])
        for g in every:
            w.writerow([g, by_id[g], *(int(g in member[k]) for k in LISTED)])
    note["sets"] = {name: len(set().union(*(member[c] for c in cols))) for name, cols in SETS.items()}
    out.with_suffix(".json").write_text(json.dumps(note, indent=1))
    typer.echo(json.dumps(note, indent=1))


def read_sets(path: Path) -> dict[int, dict]:
    return {int(r["human_gene_id"]): r for r in csv.DictReader(open(path), delimiter="\t")}


# --------------------------------------------------------------------------------------------------------- panel

def stratum_of(n_present: np.ndarray, n_species: int) -> np.ndarray:
    """0: every species has the gene; 1: one to three lack it; 2: more."""
    missing = n_species - np.asarray(n_present)
    return np.where(missing == 0, 0, np.where(missing <= 3, 1, 2))


def choose_pool(candidates: list[int], strata: dict[int, int], need: dict[int, int], first: set[int],
                seed: int) -> list[int]:
    """Pool genes per stratum: every gene of ``first``, then others by one seeded shuffle up to ``need``."""
    rng, out = np.random.default_rng(seed), []
    for s in sorted(need):
        mine = sorted(g for g in candidates if strata[g] == s)
        head = [g for g in mine if g in first]
        rest = [g for g in mine if g not in first]
        rest = [rest[i] for i in rng.permutation(len(rest))]
        out += head + rest[:max(need[s] - len(head), 0)]
    return sorted(out)


@app.command()
def panel(out: Path, orthologs: Path = typer.Option(...), species: Path = typer.Option(...),
          sets: Path = typer.Option(...), have: Path = typer.Option(None), presence: float = 0.9,
          pool_factor: float = 3.0, seed: int = 0) -> None:
    import polars as pl
    sp = list(csv.DictReader(open(species), delimiter="\t"))
    names = [s["genome"] for s in sp]
    listed = read_sets(sets)
    meta = json.loads(orthologs.with_suffix(".json").read_text())
    window, grid = int(meta["window"]), int(meta["grid"])
    o = pl.read_parquet(orthologs).filter(pl.col("genome").is_in(names))
    off = pl.col("tss") - pl.col("window_start")
    any_ortholog = o.group_by("human_gene_id").agg(pl.col("genome").n_unique().alias("n"))
    ok = o.filter(pl.col("window_ok") & (off >= window // 2) & (off < window // 2 + grid))
    assert ok.select(pl.struct("genome", "human_gene_id").is_duplicated().any()).item() is False
    count = dict(ok.group_by("human_gene_id").agg(pl.col("genome").n_unique().alias("n")).iter_rows())
    floor = math.ceil(presence * len(names))
    kept = {g: n for g, n in count.items() if n >= floor}
    strata = dict(zip(kept, stratum_of(np.array(list(kept.values())), len(names)).tolist()))
    union = set().union(*({g for g, r in listed.items() if any(r[c] == "1" for c in cols)}
                          for cols in SETS.values()))
    in_set = sorted(g for g in kept if g in union)
    old = pl.read_parquet(have) if have else None
    old_genes = set(old["human_gene_id"].unique().to_list()) if have else set()
    need = {s: math.ceil(pool_factor * sum(strata[g] == s for g in in_set)) for s in (0, 1, 2)}
    pool = choose_pool([g for g in kept if g not in listed], strata, need, old_genes, seed)
    rows = (ok.filter(pl.col("human_gene_id").is_in(in_set + pool))
            .select("genome", "human_gene_id", "human_symbol", "human_chrom", "gene_id", "strand", "global_start",
                    (pl.col("tss") - pl.col("window_start")).alias("tss_offset"))
            .sort("genome", "human_gene_id"))
    reused: set[int] = set()
    if have:
        key = ["genome", "human_gene_id"]
        same = rows.join(old.select(*key, "strand", "global_start", "tss_offset"), on=key, how="inner", suffix="_old")
        agree = same.filter((pl.col("strand") == pl.col("strand_old")) & (pl.col("global_start") == pl.col(
            "global_start_old")) & (pl.col("tss_offset") == pl.col("tss_offset_old")))
        n_new = dict(rows.group_by("human_gene_id").len().iter_rows())
        n_same = dict(agree.group_by("human_gene_id").len().iter_rows())
        reused = {g for g in n_same if n_same[g] == n_new[g] == len(names)}
    out.parent.mkdir(parents=True, exist_ok=True)
    fresh = out.with_name(out.stem + "-new.parquet")
    for path, table in ((out, rows), (fresh, rows.filter(~pl.col("human_gene_id").is_in(sorted(reused))))):
        table.write_parquet(path)
        with open(path.with_suffix(".species.tsv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sp[0]), delimiter="\t")
            w.writeheader()
            w.writerows(sp)
    symbol = dict(rows.select("human_gene_id", "human_symbol").unique().iter_rows())
    with open(out.with_suffix(".genes.tsv"), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["human_gene_id", "symbol", "n_species", "stratum", "pool", "reused", *SOURCES])
        for g in sorted(in_set + pool):
            w.writerow([g, symbol[g], kept[g], strata[g], int(g not in union), int(g in reused),
                        *((listed[g][c] if g in listed else 0) for c in SOURCES)])
    n_any = dict(any_ortholog.iter_rows())
    funnel = {}
    for name, cols in SETS.items():
        mine = {g for g, r in listed.items() if any(r[c] == "1" for c in cols)}
        funnel[name] = dict(
            listed=len(mine), with_an_ortholog_in_any_species=sum(g in n_any for g in mine),
            with_an_ortholog_in_the_floor_of_species=sum(n_any.get(g, 0) >= floor for g in mine),
            with_a_centred_window_in_any_species=sum(g in count for g in mine),
            kept=sum(g in kept for g in mine), kept_in_every_species=sum(kept.get(g, 0) == len(names) for g in mine),
            by_stratum=[sum(g in kept and strata[g] == s for g in mine) for s in (0, 1, 2)])
    summary = dict(
        window=window, grid=grid, species=len(names), presence=presence, floor_species=floor, seed=seed,
        pool_factor=pool_factor, genes=len(in_set) + len(pool), set_genes=len(in_set), pool_genes=len(pool),
        pool_by_stratum=[sum(strata[g] == s for g in pool) for s in (0, 1, 2)], pool_needed=need,
        pool_candidates=sum(g not in listed for g in kept), reused_genes=len(reused),
        windows=rows.height, windows_to_embed=rows.height - len(reused) * len(names),
        human_genes_with_a_centred_window_at_the_floor=len(kept),
        human_genes_with_a_centred_window_in_every_species=sum(n == len(names) for n in kept.values()),
        funnel=funnel,
        matching="NCBI one-to-one orthologs of human protein-coding genes (ortholog_table.py); a gene is kept when "
                 "the floor of species have a window with its first transcribed base in the middle; a species "
                 "without one is missing for that gene")
    for path in (out, fresh):
        path.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    typer.echo(json.dumps(summary, indent=1))


def read_gene_panel(panel: Path):
    """``(species, gene rows of PANEL.genes.tsv, present [genes, species])``."""
    import polars as pl
    sp = list(csv.DictReader(open(panel.with_suffix(".species.tsv")), delimiter="\t"))
    genes = list(csv.DictReader(open(panel.with_suffix(".genes.tsv")), delimiter="\t"))
    gi = {int(g["human_gene_id"]): i for i, g in enumerate(genes)}
    si = {s["genome"]: i for i, s in enumerate(sp)}
    present = np.zeros((len(genes), len(sp)), dtype=bool)
    p = pl.read_parquet(panel, columns=["genome", "human_gene_id"])
    present[[gi[g] for g in p["human_gene_id"].to_list()], [si[s] for s in p["genome"].to_list()]] = True
    return sp, genes, present


# ----------------------------------------------------------------------------------------------------- distances

def load_vectors(species: list[dict], gene_ids: list[int], dirs: list[Path]) -> np.ndarray:
    """``[species, genes, poolings, d]`` float32 from ``embed`` or ``composition`` folders, NaN where a species has
    no vector for a gene; an earlier folder wins."""
    gi = {g: i for i, g in enumerate(gene_ids)}
    out = None
    for s, sp in enumerate(species):
        for d in dirs:
            path = d / f"{sp['genome']}.npz"
            if not path.exists():
                continue
            z = np.load(path)
            vec, mine = z["vec"], z["genes"].tolist()
            if out is None:
                out = np.full((len(species), len(gene_ids), *vec.shape[1:]), np.nan, dtype=np.float32)
            idx = np.array([gi.get(g, -1) for g in mine])
            fill = (idx >= 0)
            fill[fill] &= np.isnan(out[s, idx[fill], 0, 0])
            out[s, idx[fill]] = vec[fill]
    return out


def gene_distances(x: np.ndarray) -> np.ndarray:
    """``[genes, pairs]`` float32 from ``x`` ``[species, genes, d]``: per gene the dimensions standardised over the
    species that have it, then the Euclidean distance over sqrt(d); NaN for a pair with a missing species. Pairs
    in ``np.triu_indices(species, 1)`` order."""
    n, g, d = x.shape
    a, b = np.triu_indices(n, 1)
    out = np.full((g, len(a)), np.nan, dtype=np.float32)
    for j in range(g):
        v = x[:, j].astype(np.float64)
        have = ~np.isnan(v[:, 0])
        if have.sum() < 3:
            continue
        sd = v[have].std(0)
        z = (v[have] - v[have].mean(0)) / np.where(sd > 1e-12, sd, 1.0)
        sq = (z ** 2).sum(1)
        full = np.full((n, n), np.nan)
        full[np.ix_(have, have)] = np.sqrt(np.clip(sq[:, None] + sq[None] - 2 * z @ z.T, 0, None) / d)
        out[j] = full[a, b]
    return out


@app.command()
def distances(out: Path, panel: Path = typer.Option(...), trained: str = typer.Option(...),
              random: str = typer.Option(...), composition: str = typer.Option(...),
              pairs: Path = typer.Option(None)) -> None:
    import polars as pl
    sp, genes, present = read_gene_panel(panel)
    ids = [int(g["human_gene_id"]) for g in genes]
    dist = []
    for spec in (trained, random, composition):
        v = load_vectors(sp, ids, [Path(d) for d in spec.split(",")])
        got = ~np.isnan(v[:, :, 0, 0]).T
        if not np.array_equal(got, present):
            raise SystemExit(f"{spec}: vectors for {int(got.sum())} windows, the panel has {int(present.sum())}; "
                             f"{int((got != present).sum())} differ")
        dist += [gene_distances(v[:, :, 0]), gene_distances(v[:, :, 1])]
    dist = np.stack(dist)                                                                # [6, genes, pairs]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, dist=dist, genes=np.array(ids, dtype=np.int64), features=np.array(FEATURES))
    tmp.replace(out)
    if pairs:
        a, b = np.triu_indices(len(sp), 1)
        g, p = np.nonzero(~np.isnan(dist[0]))
        cols = dict(human_gene_id=np.array(ids, dtype=np.int32)[g], species_a=a[p].astype(np.int16),
                    species_b=b[p].astype(np.int16))
        short = ("trained_centre", "trained_4kb", "random_centre", "random_4kb", "composition_4kb",
                 "composition_window")
        cols.update({f"distance_{k}": dist[i][g, p] for i, k in enumerate(short)})
        tmp = pairs.with_name(pairs.name + ".tmp")
        pl.DataFrame(cols).write_parquet(tmp, compression="zstd")
        tmp.replace(pairs)
        t = targets(sp)
        with open(pairs.with_suffix(".species.tsv"), "w", newline="") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["index", "genome", "latin", "order", "family", "log10_max_lifespan", "log10_mass",
                        "lifespan_residual", "long_lived_top_quarter", "long_lived_textbook"])
            for i, s in enumerate(sp):
                w.writerow([i, s["genome"], s["latin"], s["order"], s["family"], f"{t['life'][i]:.5f}",
                            f"{t['mass'][i]:.5f}", f"{t['resid'][i]:.5f}", int(t["long_q"][i]), int(t["long_t"][i])])
    typer.echo(f"{dist.shape[1]} genes, {dist.shape[2]} pairs, {int((~np.isnan(dist[0])).sum())} rows -> {out}")


# ---------------------------------------------------------------------------------------------------- statistics

def targets(species: list[dict]) -> dict:
    life = np.log10(np.array([float(s["max_longevity_years"]) for s in species]))
    mass = np.log10(np.array([float(s["adult_weight_g"]) for s in species]))
    slope, icpt = se.allometry(life, mass)
    resid = life - (slope * mass + icpt)
    return dict(life=life, mass=mass, resid=resid, slope=slope, intercept=icpt,
                long_q=resid >= np.percentile(resid, 75),
                long_t=np.array([s["latin"] in TEXTBOOK for s in species]),
                order=np.array([s["order"] for s in species]), family=np.array([s["family"] for s in species]))


def rank_rows(x: np.ndarray) -> np.ndarray:
    """Average ranks along the last axis, centred and scaled to unit length (a constant row becomes zeros), so the
    product of two such rows is their Spearman correlation."""
    from scipy.stats import rankdata
    r = rankdata(x, axis=-1).astype(np.float64)
    r -= r.mean(-1, keepdims=True)
    n = np.sqrt((r ** 2).sum(-1, keepdims=True))
    return (r / np.where(n > 0, n, 1.0)).astype(np.float32)


def permutations(clades: np.ndarray, shuffles: int, seed: int) -> np.ndarray:
    """``[shuffles + 1, species]``: the identity, then permutations that move a species only inside its clade."""
    rng = np.random.default_rng(seed)
    return np.stack([np.arange(len(clades))] + [se.shuffled_within(clades, rng) for _ in range(shuffles)])


def mantel_within(dist: np.ndarray, present: np.ndarray, t: np.ndarray, clades: np.ndarray, least: int = 5,
                  least_present: int = 4) -> np.ndarray:
    """S1, ``[features, genes, shuffles + 1]``. ``dist`` [features, genes, pairs] (NaN: missing); ``present``
    [genes, species]; ``t`` [shuffles + 1, species]: the target under each permutation (row 0 the true one)."""
    n = present.shape[1]
    a, b = np.triu_indices(n, 1)
    f, g, _ = dist.shape
    num, den = np.zeros((f, g, t.shape[0]), dtype=np.float64), np.zeros(g)
    for c in sorted(set(clades)):
        if (clades == c).sum() < least:
            continue
        cols = np.flatnonzero((clades[a] == c) & (clades[b] == c))
        td = np.abs(t[:, a[cols]] - t[:, b[cols]])
        whole = rank_rows(td)
        for j in range(g):
            n_sp = int(present[j, clades == c].sum())
            if n_sp < least_present:
                continue
            pp = present[j, a[cols]] & present[j, b[cols]]
            tr = whole if pp.all() else rank_rows(td[:, pp])
            num[:, j] += n_sp * (rank_rows(dist[:, j, cols][:, pp]) @ tr.T)
            den[j] += n_sp
    return (num / np.where(den > 0, den, np.nan)[None, :, None]).astype(np.float32)


def contrast(dist0: np.ndarray, pres: np.ndarray, long: np.ndarray, groups: list[tuple[np.ndarray, float]],
             n_species: int) -> np.ndarray:
    """S2 and S3, ``[features, genes, shuffles + 1]``: per group of pairs (``cols``, weight) the mean distance of
    long-lived to other species minus the mean among long-lived species, over the group's mean distance; the
    weighted mean over the groups where the gene has both kinds of pair. ``dist0``: distances with 0 for missing;
    ``pres`` [genes, pairs] 1.0 where the pair exists; ``long`` [shuffles + 1, species] bool."""
    a, b = np.triu_indices(n_species, 1)
    f, g, _ = dist0.shape
    num, den = np.zeros((f, g, long.shape[0])), np.zeros((g, long.shape[0]))
    for cols, weight in groups:
        la, lb = long[:, a[cols]], long[:, b[cols]]
        ll, ls = (la & lb).astype(np.float32).T, (la ^ lb).astype(np.float32).T      # [pairs, shuffles + 1]
        d, p = dist0[:, :, cols], pres[:, cols]
        c_ll, c_ls = p @ ll, p @ ls
        valid = (c_ll > 0) & (c_ls > 0)
        mean_all = d.sum(-1) / np.where(p.sum(-1) > 0, p.sum(-1), 1.0)
        stat = ((d @ ls) / np.where(c_ls > 0, c_ls, 1.0) - (d @ ll) / np.where(c_ll > 0, c_ll, 1.0)) \
            / np.where(mean_all > 0, mean_all, 1.0)[..., None]
        num += weight * np.where(valid, stat, 0.0)
        den += weight * valid
    return (num / np.where(den > 0, den, np.nan)).astype(np.float32)


def within_groups(order: np.ndarray, long: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """S2's groups: the pairs inside each order that holds two or more long-lived and two or more other species."""
    a, b = np.triu_indices(len(order), 1)
    out = []
    for o in sorted(set(order)):
        n_long, n_other = int((long & (order == o)).sum()), int((~long & (order == o)).sum())
        if n_long >= 2 and n_other >= 2:
            out.append((np.flatnonzero((order[a] == o) & (order[b] == o)), float(n_long)))
    return out


def between_groups(order: np.ndarray, long: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """S3's groups: the pairs between two orders that each hold a long-lived species (and one other between them)."""
    a, b = np.triu_indices(len(order), 1)
    names = sorted(set(order))
    n_long = {o: int((long & (order == o)).sum()) for o in names}
    n_other = {o: int((~long & (order == o)).sum()) for o in names}
    out = []
    for i, p in enumerate(names):
        for q in names[i + 1:]:
            if n_long[p] and n_long[q] and n_other[p] + n_other[q]:
                cols = np.flatnonzero(((order[a] == p) & (order[b] == q)) | ((order[a] == q) & (order[b] == p)))
                out.append((cols, float(n_long[p] * n_long[q])))
    return out


def statistics(dist: np.ndarray, present: np.ndarray, t: dict, perms: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Every per-gene statistic, ``name -> [features, genes, shuffles + 1]``. ``perms``: per clade scheme the
    permutations (row 0 the identity). Works as well on set distances stacked along the gene axis."""
    n = present.shape[1]
    a, b = np.triu_indices(n, 1)
    dist0 = np.nan_to_num(dist, nan=0.0).astype(np.float32)
    pres = (present[:, a] & present[:, b]).astype(np.float32)
    out = {}
    for scheme in ("order", "family"):
        for key in ("resid", "life"):
            out[f"S1 {scheme} {key}"] = mantel_within(dist, present, t[key][perms[scheme]], t[scheme])
    po = perms["order"]
    for key, lab in (("top quarter", t["long_q"]), ("textbook", t["long_t"])):
        out[f"S2 {key}"] = contrast(dist0, pres, lab[po], within_groups(t["order"], lab), n)
        out[f"S3 {key}"] = contrast(dist0, pres, lab[po], between_groups(t["order"], lab), n)
    return out


def set_distance(dist: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``[features, pairs]``: per pair the mean of the genes' distances over the genes both species have."""
    d = dist[:, idx]
    have = ~np.isnan(d)
    return (np.where(have, d, 0.0).sum(1) / np.where(have.sum(1) > 0, have.sum(1), np.nan)).astype(np.float32)


def matched_draws(members: np.ndarray, pool: np.ndarray, stratum: np.ndarray, draws: int, seed: int) -> np.ndarray:
    """``[draws, len(members)]`` gene indices: per presence stratum as many pool genes as the set has there,
    without replacement inside a draw."""
    rng = np.random.default_rng(seed)
    by = {s: pool[stratum[pool] == s] for s in sorted(set(stratum[members].tolist()))}
    need = {s: int((stratum[members] == s).sum()) for s in by}
    for s in by:
        if len(by[s]) < need[s]:
            raise ValueError(f"stratum {s}: the pool has {len(by[s])} genes, the set {need[s]}")
    return np.stack([np.concatenate([rng.choice(by[s], need[s], replace=False) for s in by]) for _ in range(draws)])


def empirical_p(value: float, null: np.ndarray) -> float:
    """One-sided: the share of ``null`` at or above ``value`` (with the value itself counted)."""
    null = np.asarray(null)[~np.isnan(null)]
    return float((1 + (null >= value).sum()) / (1 + len(null)))


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q values."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1].clip(max=1.0)
    out = np.empty(len(p))
    out[order] = q
    return out


def set_members(genes: list[dict]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    member = {name: np.flatnonzero([any(g[c] == "1" for c in cols) for g in genes]) for name, cols in SETS.items()}
    return member, np.flatnonzero([g["pool"] == "1" for g in genes])


def summary(value: float, null: np.ndarray) -> dict:
    null = np.asarray(null, dtype=np.float64)
    ok = null[~np.isnan(null)]
    if not len(ok) or np.isnan(value):                    # a statistic with no group to compare in this panel
        nan = float("nan")
        return dict(value=float(value), null_mean=nan, null_range=[nan, nan], null_95=[nan, nan], p=nan, draws=0)
    return dict(value=float(value), null_mean=float(ok.mean()), null_range=[float(ok.min()), float(ok.max())],
                null_95=se.interval(ok), p=empirical_p(value, ok), draws=int(len(ok)))


@app.command()
def analyse(out: Path, panel: Path = typer.Option(...), distances: Path = typer.Option(...), shuffles: int = 1000,
            draws: int = 1000, seed: int = 0) -> None:
    import polars as pl
    sp, genes, present = read_gene_panel(panel)
    z = np.load(distances)
    dist = z["dist"]
    assert z["genes"].tolist() == [int(g["human_gene_id"]) for g in genes] and list(z["features"]) == list(FEATURES)
    t = targets(sp)
    perms = {k: permutations(t[k], shuffles, seed + i) for i, k in enumerate(("order", "family"))}
    member, pool = set_members(genes)
    stratum = np.array([int(g["stratum"]) for g in genes])
    n = len(sp)
    res = dict(species=n, genes=len(genes), shuffles=shuffles, draws=draws, features=list(FEATURES),
               long_lived={k: [s["latin"] for s, f in zip(sp, t[k]) if f] for k in ("long_q", "long_t")},
               allometry=dict(slope=t["slope"], intercept=t["intercept"]),
               groups=dict(S2_top_quarter=len(within_groups(t["order"], t["long_q"])),
                           S2_textbook=len(within_groups(t["order"], t["long_t"])),
                           S3_top_quarter=len(between_groups(t["order"], t["long_q"])),
                           S3_textbook=len(between_groups(t["order"], t["long_t"]))),
               sets={}, per_gene={})
    stats = statistics(dist, present, t, perms)                           # name -> [features, genes, shuffles + 1]
    names = list(stats)
    # per gene: the value and its shuffle p
    table = dict(human_gene_id=[int(g["human_gene_id"]) for g in genes], symbol=[g["symbol"] for g in genes],
                 n_species=[int(g["n_species"]) for g in genes], pool=[int(g["pool"]) for g in genes])
    table.update({c: [int(g[c]) for g in genes] for c in SOURCES})
    pvals = {}
    for name in names:
        s = stats[name]
        with np.errstate(invalid="ignore"):          # a shuffle that leaves a gene no pair to compare is not counted
            p = (1 + (s[:, :, 1:] >= s[:, :, :1]).sum(-1)) / (1 + (~np.isnan(s[:, :, 1:])).sum(-1))
        p = np.where(np.isnan(s[:, :, 0]), np.nan, p)
        pvals[name] = p
        for i, feat in enumerate(FEATURES):
            table[f"{name} | {feat} | value"] = s[i, :, 0]
            table[f"{name} | {feat} | shuffle_mean"] = np.nanmean(s[i, :, 1:], axis=-1)
            table[f"{name} | {feat} | p"] = p[i]
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(table).write_parquet(out.with_name(out.stem + ".genes.parquet"))
    for set_name, idx in member.items():
        if len(idx) < 5:
            res["sets"][set_name] = dict(genes=int(len(idx)), skipped="fewer than five genes")
            continue
        picks = matched_draws(idx, pool, stratum, draws, seed + 10)
        o = dict(genes=int(len(idx)), genes_in_every_species=int((stratum[idx] == 0).sum()),
                 by_stratum=[int((stratum[idx] == s).sum()) for s in (0, 1, 2)], mean_per_gene={}, set_distance={},
                 counts={})
        # (i) the mean over genes, against random gene sets and against the label shuffles
        for name in names:
            s = stats[name]
            o["mean_per_gene"][name] = {}
            for i, feat in enumerate(FEATURES):
                v = float(np.nanmean(s[i, idx, 0]))
                null = np.nanmean(s[i, :, 0][picks], axis=1)
                e = summary(v, null)
                e["label_shuffle"] = summary(v, np.nanmean(s[i, idx, 1:], axis=0))
                o["mean_per_gene"][name][feat] = e
            for feat, others in PAIRED.items():
                i = FEATURES.index(feat)
                for other in others:
                    k = FEATURES.index(other)
                    dv = float(np.nanmean(s[i, idx, 0]) - np.nanmean(s[k, idx, 0]))
                    dn = np.nanmean(s[i, :, 0][picks], axis=1) - np.nanmean(s[k, :, 0][picks], axis=1)
                    o["mean_per_gene"][name][f"{feat} minus {other}"] = summary(dv, dn)
        # (ii) the set's distance, against random gene sets
        stacked = np.stack([set_distance(dist, idx)] + [set_distance(dist, pk) for pk in picks], axis=1)
        whole = np.ones((stacked.shape[1], n), dtype=bool)
        ident = {k: v[:1] for k, v in perms.items()}
        sd = statistics(stacked, whole, t, ident)                          # name -> [features, 1 + draws, 1]
        own = statistics(stacked[:, :1], whole[:1], t, perms)              # the set alone under the label shuffles
        for name in names:
            o["set_distance"][name] = {}
            for i, feat in enumerate(FEATURES):
                e = summary(float(sd[name][i, 0, 0]), sd[name][i, 1:, 0])
                e["label_shuffle"] = summary(float(own[name][i, 0, 0]), own[name][i, 0, 1:])
                o["set_distance"][name][feat] = e
            for feat, others in PAIRED.items():
                i = FEATURES.index(feat)
                for other in others:
                    k = FEATURES.index(other)
                    o["set_distance"][name][f"{feat} minus {other}"] = summary(
                        float(sd[name][i, 0, 0] - sd[name][k, 0, 0]), sd[name][i, 1:, 0] - sd[name][k, 1:, 0])
        # over genes: how many fall below a threshold, beside the expectation and the pool
        for name in names:
            o["counts"][name] = {}
            for i, feat in enumerate(FEATURES):
                p, pp = pvals[name][i, idx], pvals[name][i, pool]
                p, pp = p[~np.isnan(p)], pp[~np.isnan(pp)]
                q = bh(p) if len(p) else p
                o["counts"][name][feat] = dict(
                    tested=int(len(p)), below_0_05=int((p < 0.05).sum()), expected_0_05=0.05 * len(p),
                    below_0_01=int((p < 0.01).sum()), expected_0_01=0.01 * len(p),
                    pool_share_0_05=float((pp < 0.05).mean()), pool_share_0_01=float((pp < 0.01).mean()),
                    smallest_q=float(q.min()) if len(q) else float("nan"), q_below_0_1=int((q < 0.1).sum()))
        res["sets"][set_name] = o
    # the top genes of the union, whatever the outcome
    union = member["repair or pro-longevity"]
    fi = FEATURES.index(PRIMARY_FEATURE)
    for name in ("S1 order resid", "S1 order life", "S2 top quarter", "S3 top quarter"):
        p = pvals[name][fi, union]
        q = np.full(len(p), np.nan)
        q[~np.isnan(p)] = bh(p[~np.isnan(p)])
        top = np.argsort(np.where(np.isnan(p), 2.0, p) - 1e-9 * np.nan_to_num(stats[name][fi, union, 0]))[:20]
        res["per_gene"][name] = [dict(
            symbol=genes[union[j]]["symbol"], human_gene_id=int(genes[union[j]]["human_gene_id"]),
            sets=[c for c in SOURCES if genes[union[j]][c] == "1"], n_species=int(genes[union[j]]["n_species"]),
            value=float(stats[name][fi, union[j], 0]), p=float(p[j]), q=float(q[j]),
            **{f: float(stats[name][FEATURES.index(f), union[j], 0]) for f in
               ("random encoder, mean over 4 kb", "composition, 4 kb around the start")},
            **{f"p, {f}": float(pvals[name][FEATURES.index(f), union[j]]) for f in
               ("random encoder, mean over 4 kb", "composition, 4 kb around the start")}) for j in top]
    out.write_text(json.dumps(res, indent=1))
    out.with_suffix(".md").write_text(report(res))
    typer.echo(report(res))


def report(res: dict) -> str:
    def cell(e: dict) -> str:
        return (f"{e['value']:+.4f}; draws {e['null_mean']:+.4f} [{e['null_range'][0]:+.4f}, "
                f"{e['null_range'][1]:+.4f}], p {e['p']:.3f}")
    lines = [f"{res['species']} species, {res['genes']} genes; {res['draws']} random gene sets per set, matched on "
             f"presence; {res['shuffles']} shuffles of lifespan and mass inside clades. Every statistic: higher "
             "means more lifespan signal, chance 0. A cell: the set's value; the random gene sets' mean [smallest, "
             "largest]; p, the share of random gene sets at or above the value.", "",
             f"Long-lived, top quarter of the residual ({len(res['long_lived']['long_q'])}): "
             + ", ".join(res["long_lived"]["long_q"]) + ".", "",
             f"Long-lived, textbook list ({len(res['long_lived']['long_t'])}): "
             + ", ".join(res["long_lived"]["long_t"]) + ".", "",
             f"Groups: {json.dumps(res['groups'])}."]
    for part, title in (("mean_per_gene", "(i) mean over the set's genes of the per-gene statistic"),
                        ("set_distance", "(ii) the statistic on the set's distance (mean of the genes' distances)")):
        for set_name, o in res["sets"].items():
            if "skipped" in o:
                lines += ["", f"{set_name}: {o['genes']} genes, {o['skipped']}."]
                continue
            lines += ["", f"### {title}: {set_name}, {o['genes']} genes ({o['genes_in_every_species']} in every "
                      "species)", "", "| statistic | " + " | ".join(FEATURES) + " | trained 4 kb minus untrained "
                      "4 kb | trained 4 kb minus composition 4 kb | trained 4 kb: p against label shuffles |",
                      "|---|" + "---|" * (len(FEATURES) + 3)]
            for name, by in o[part].items():
                u = f"{PRIMARY_FEATURE} minus random encoder, mean over 4 kb"
                c = f"{PRIMARY_FEATURE} minus composition, 4 kb around the start"
                lines.append(f"| {name} | " + " | ".join(cell(by[f]) for f in FEATURES) + f" | {cell(by[u])} | "
                             f"{cell(by[c])} | {by[PRIMARY_FEATURE]['label_shuffle']['p']:.3f} |")
    lines += ["", "### Genes below a threshold of the shuffle p (trained encoder, mean over 4 kb; in brackets the "
              "untrained encoder, mean over 4 kb)", "",
              "| set | statistic | tested | p < 0.05: found, expected, share among pool genes | p < 0.01: found, "
              "expected, share among pool genes | smallest q | q < 0.1 |", "|---|---|---|---|---|---|---|"]
    for set_name, o in res["sets"].items():
        if "skipped" in o:
            continue
        for name in ("S1 order resid", "S1 order life", "S1 family resid", "S2 top quarter", "S2 textbook",
                     "S3 top quarter", "S3 textbook"):
            c, r = o["counts"][name][PRIMARY_FEATURE], o["counts"][name]["random encoder, mean over 4 kb"]
            lines.append(
                f"| {set_name} | {name} | {c['tested']} | {c['below_0_05']} ({r['below_0_05']}), "
                f"{c['expected_0_05']:.1f}, {c['pool_share_0_05']:.3f} ({r['pool_share_0_05']:.3f}) | "
                f"{c['below_0_01']} ({r['below_0_01']}), {c['expected_0_01']:.1f}, {c['pool_share_0_01']:.3f} "
                f"({r['pool_share_0_01']:.3f}) | {c['smallest_q']:.3f} | {c['q_below_0_1']} |")
    for name, rows in res["per_gene"].items():
        lines += ["", f"### Top genes of the union by shuffle p, {name} (trained encoder, mean over 4 kb; listed "
                  "whatever the outcome)", "",
                  "| gene | lists | species | value | p | q | untrained: value, p | composition: value, p |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            u, c = "random encoder, mean over 4 kb", "composition, 4 kb around the start"
            lines.append(f"| {r['symbol']} | {', '.join(r['sets'])} | {r['n_species']} | {r['value']:+.4f} | "
                         f"{r['p']:.3f} | {r['q']:.3f} | {r[u]:+.4f}, {r['p, ' + u]:.3f} | {r[c]:+.4f}, "
                         f"{r['p, ' + c]:.3f} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------- prediction

def held_out_scores(x: np.ndarray, clades: np.ndarray, life: np.ndarray, mass: np.ndarray,
                    perms: np.ndarray | None = None) -> dict:
    """Per target the pooled Spearman and R2 against each fold's training mean and the rank correlation inside
    held-out clades of five or more (``species_embedding.py``'s), and under ``perms`` when given."""
    plan = se.plan_of(x, clades)
    out = {}
    for target in ("resid", "life"):
        h = se.held_out(plan, life, mass, target == "resid")
        s, r2 = se.scores(h)
        e = dict(spearman=s, r2=r2, within=se.weighted(*se.within_clades(h, clades)))
        if perms is not None:
            null = []
            for p in perms:
                hp = se.held_out(plan, life[p], mass[p], target == "resid")
                null.append((*se.scores(hp), se.weighted(*se.within_clades(hp, clades))))
            e["shuffled"] = np.array(null)
        out[target] = e
    return out


def standardised(x: np.ndarray) -> np.ndarray:
    """``x`` [species, genes, d] with NaN for a missing gene: every gene's dimensions standardised over the species
    that have it."""
    mu, sd = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
    return ((x - mu) / np.where(sd > 1e-12, sd, 1.0)).astype(np.float32)


@app.command()
def predict(out: Path, panel: Path = typer.Option(...), trained: str = typer.Option(...),
            random: str = typer.Option(...), composition: str = typer.Option(...), shuffles: int = 1000,
            draws: int = 200, seed: int = 0, whole: bool = False, concatenate: bool = False,
            only: str = typer.Option("", help="set names, comma-separated (default: every set)")) -> None:
    sp, genes, present = read_gene_panel(panel)
    ids = [int(g["human_gene_id"]) for g in genes]
    t = targets(sp)
    member, pool = set_members(genes)
    if concatenate and not whole:
        raise SystemExit("--concatenate needs --whole: joined vectors cannot lack a gene")
    everywhere = present.all(1)
    feats = {}
    for label, spec in (("trained", trained), ("random", random)):
        v = load_vectors(sp, ids, [Path(d) for d in spec.split(",")])
        for j, name in enumerate(se.POOLINGS):
            feats[f"{label} encoder, {name}"] = v[:, :, j]                             # [species, genes, d]
    if not concatenate:
        v = load_vectors(sp, ids, [Path(d) for d in composition.split(",")])
        feats["composition, both spans"] = v.reshape(len(sp), len(ids), -1)
    else:
        feats = {k: v for k, v in feats.items() if k.endswith("mean over 4 kb")}
    if whole:
        join = (lambda x: x.reshape(len(sp), -1)) if concatenate else (lambda x: x.mean(1))
        stratum, pool = np.zeros(len(genes), dtype=int), pool[everywhere[pool]]
    else:
        feats = {k: standardised(v) for k, v in feats.items()}
        join = lambda x: np.nanmean(x, axis=1)                                            # noqa: E731
        stratum = np.array([int(g["stratum"]) for g in genes])
    res = dict(species=len(sp), shuffles=shuffles, draws=draws, whole=whole, concatenate=concatenate, sets={})
    for set_name, idx in member.items():
        idx = idx[everywhere[idx]] if whole else idx
        if (only and set_name not in only.split(",")) or len(idx) < 5:
            continue
        picks = matched_draws(idx, pool, stratum, draws, seed + 20)
        o = dict(genes=int(len(idx)))
        for scheme in ("order", "family"):
            perms = permutations(t[scheme], shuffles, seed + 30)[1:]
            for name, x in feats.items():
                own = held_out_scores(join(x[:, idx]), t[scheme], t["life"], t["mass"], perms)
                null = None
                if scheme == "order":                                # the families' 52 folds: label shuffles alone
                    null = [held_out_scores(join(x[:, pk]), t[scheme], t["life"], t["mass"]) for pk in picks]
                for target in ("resid", "life"):
                    e = {}
                    for k, score in enumerate(("spearman", "r2", "within")):
                        v = own[target][score]
                        e[score] = dict(value=v, label_shuffle=summary(v, own[target]["shuffled"][:, k]))
                        if null is not None:
                            e[score]["random_genes"] = summary(v, np.array([d[target][score] for d in null]))
                            e[score]["random_gene_values"] = [d[target][score] for d in null]
                    o[f"{scheme} | {target} | {name}"] = e
                typer.echo(f"{set_name} / {scheme} / {name}: done")
        res["sets"][set_name] = o
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(res, indent=1))
        tmp.replace(out)
    for set_name, o in res["sets"].items():                          # paired: trained minus the other features
        for key in [k for k in o if k.endswith("| trained encoder, mean over 4 kb") and k.startswith("order")]:
            for other in (k for k in feats if not k.startswith("trained")):
                e, b = o[key], o[key.replace("trained encoder, mean over 4 kb", other)]
                for score in ("spearman", "within"):
                    e[score][f"minus {other}"] = summary(
                        e[score]["value"] - b[score]["value"],
                        np.array(e[score]["random_gene_values"]) - np.array(b[score]["random_gene_values"]))
    out.write_text(json.dumps(res, indent=1))
    out.with_suffix(".md").write_text(predict_report(res))
    typer.echo(predict_report(res))


def predict_report(res: dict) -> str:
    how = ("concatenated vectors of the genes present in every species" if res["concatenate"] else
           "mean vector of the genes present in every species" if res["whole"] else
           "mean of its genes' standardised vectors over the genes each species has")
    lines = [f"Held-out prediction from the set's {how}, "
             f"{res['species']} species; higher is better, chance 0. A cell: the set's value; random gene sets of "
             f"the same size ({res['draws']}): mean [smallest, largest], p; then p against {res['shuffles']} "
             "shuffles of lifespan and mass inside clades. With families held out there are no random gene sets."]
    for set_name, o in res["sets"].items():
        lines += ["", f"### {set_name}, {o['genes']} genes", "",
                  "| held out | target | features | rank correlation inside held-out clades of 5 or more | pooled "
                  "Spearman against the training mean | R2 |", "|---|---|---|---|---|---|"]
        for key, e in o.items():
            if key == "genes":
                continue
            scheme, target, name = key.split(" | ")
            cells = []
            for score in ("within", "spearman", "r2"):
                s = e[score]
                c = f"{s['value']:+.3f}"
                if "random_genes" in s:
                    r = s["random_genes"]
                    c += (f"; {r['null_mean']:+.3f} [{r['null_range'][0]:+.3f}, {r['null_range'][1]:+.3f}], "
                          f"p {r['p']:.3f}")
                c += f"; shuffles p {s['label_shuffle']['p']:.3f}"
                cells.append(c)
            what = "residual after mass" if target == "resid" else "log10 lifespan"
            lines.append(f"| {scheme} | {what} | {name} | " + " | ".join(cells) + " |")
        for key, e in o.items():
            if key != "genes" and any(k.startswith("minus") for k in e["within"]):
                lines += ["", f"{key}, trained minus each other feature set (value; random gene sets' mean "
                          "[smallest, largest], p): " + "; ".join(
                              f"{score} {k}: {v['value']:+.3f}; {v['null_mean']:+.3f} [{v['null_range'][0]:+.3f}, "
                              f"{v['null_range'][1]:+.3f}], p {v['p']:.3f}"
                              for score in ("within", "spearman") for k, v in e[score].items()
                              if k.startswith("minus")) + "."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    app()
