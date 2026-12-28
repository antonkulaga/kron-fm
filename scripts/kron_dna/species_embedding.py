"""One vector per species from a frozen DNA encoder at the promoters of shared genes, tested against lifespan.

    python scripts/kron_dna/species_embedding.py panel PANEL.parquet --orthologs ORTHOLOGS.parquet \
        --species SPECIES.tsv --anage anage_data.txt [--genes 200] [--seed 0]
    python scripts/kron_dna/species_embedding.py embed OUT_DIR --panel PANEL.parquet --checkpoint CKPT [--fresh]
    python scripts/kron_dna/species_embedding.py composition OUT_DIR --panel PANEL.parquet
    python scripts/kron_dna/species_embedding.py analyse OUT.json --panel PANEL.parquet \
        --features trained=DIR --features random=DIR --composition DIR

The question (Anton, 25 Dec 2026): do short-lived and long-lived species differ in the encoder's embedding space?
Everything below was fixed before any number was seen.

**Regions.** ``ORTHOLOGS.parquet`` is ``ortholog_table.py``'s: per genome its one-to-one orthologs of human
protein-coding genes (NCBI's calls, never symbols), each with a window that has the gene's first transcribed base
in the middle. ``panel`` keeps one genome per Latin name that has a recorded maximum lifespan and adult weight
(``SPECIES.tsv``: genome, latin, max_longevity_years, adult_weight_g), takes order and family from AnAge, and keeps
the human genes that have a centred window in every kept genome; ``--genes N`` takes the first N of one seeded
shuffle of them, so a pilot's genes are a subset of a larger run's.

**Embedding.** ``embed`` reads each window 5' to 3' of its gene (a minus-strand gene's window is reverse-
complemented), runs the encoder's tower and core (``jtrack.dna_states``, no context id: the nuclear row when the
model has a context table), and keeps two poolings per gene: the cell that holds the first transcribed base, and
the mean over that cell and ``--half`` cells (31: 1,984 bases at 64 per cell) on either side. One file per genome
(``vec`` [genes, 2, d] and ``genes``, the species' own list when a panel lacks some gene there), written whole,
so a requeued job resumes at the next genome. ``--fresh``: the same
architecture with newly drawn weights. ``--shard I/N`` gives a job every N-th species. The species vector is the
mean over genes.

**Baselines.** ``composition``: per gene, GC share and the 16 dinucleotide shares of the same oriented window, over
the 4 kb around the start and over the whole window (34 numbers). Body mass alone. The ``--fresh`` encoder.

**Analysis** (``analyse``), per clade scheme (AnAge order; AnAge family):

(a) phylogeny: the share of species whose nearest neighbour (Euclidean, features standardised over species) is
    of its own order or family, among species that have such a relative in the set; chance is the mean share of
    relatives among the other species.
(b) log10 maximum lifespan by ridge regression, whole clades held out in turn (a clade of one species is its
    own fold: none of its clade is in training); the ridge strength chosen inside the training clades by the same
    scheme. Spearman and R-squared over the pooled held-out species, both against each fold's training mean
    (Spearman of the predicted and the true departure from it; see ``scores`` for why, changed after the pilot).
(c) the same for the lifespan residual after body mass: log10 lifespan minus its straight-line fit on log10 mass,
    the line fitted on the training clades of the fold alone.
(d) the baselines above through the same folds, and the paired difference of each encoder feature set to each.
(e) lifespan and mass shuffled together among the species of each clade (the link to the embedding broken, the
    differences between clades kept): the scores' distribution over the shuffles.

Beside the pooled scores, the rank correlation inside each held-out clade of five species or more (mean over those
clades, weighted by size): differences between clades cannot make it, and its value under (e) centres on zero.

Intervals: 95 %, clades resampled with replacement (the held-out predictions are not refitted). A feature set
"beats the baselines" when the lower end of its paired Spearman difference to every baseline is above zero; only
then are the genes listed whose vectors carry most of the held-out prediction (exploratory).
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)

ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
POOLINGS = ("centre cell", "mean over 4 kb")


# ------------------------------------------------------------------------------------------------------- windows

def reverse_complement(codes: np.ndarray) -> np.ndarray:
    """Base codes (0..3 A, C, G, T; 4 N) of the other strand, read 5' to 3'."""
    out = codes[::-1].copy()
    known = out < 4
    out[known] = 3 - out[known]
    return out


def oriented(bases: np.ndarray, start: int, window: int, strand: str) -> np.ndarray:
    """The window's base codes read 5' to 3' of its gene."""
    codes = np.asarray(bases[start:start + window]).astype(np.int64)
    return reverse_complement(codes) if strand == "-" else codes


def tss_position(offset: int, window: int, strand: str) -> int:
    """Where the first transcribed base sits in the oriented window, given its offset in the plus-strand one."""
    return window - 1 - offset if strand == "-" else offset


def pool(h, cells, half: int):
    """``[B, 2, d]`` from states ``h`` ``[B, cells, d]``: the cell ``cells[b]``, and the mean over it and ``half``
    cells on either side."""
    import torch
    idx = torch.as_tensor(cells, device=h.device, dtype=torch.long)
    rows = torch.arange(h.shape[0], device=h.device)
    span = (idx[:, None] + torch.arange(-half, half + 1, device=h.device)[None]).clamp(0, h.shape[1] - 1)
    return torch.stack([h[rows, idx], h[rows[:, None], span].mean(1)], 1)


def embed_windows(model, codes: np.ndarray, positions: list[int], half: int, dtype: str = "fp32") -> np.ndarray:
    """``[B, 2, d]`` float32 of oriented windows ``codes`` ``[B, L]``; ``positions``: the start's base in each."""
    import torch
    from kron_dna import jtrack as J
    dev = next(model.parameters()).device
    kinds = dict(fp16=torch.float16, bf16=torch.bfloat16)
    cell = 2 ** model.config.n_down
    with torch.no_grad(), torch.autocast(dev.type, dtype=kinds.get(dtype, torch.float16),
                                         enabled=dtype in kinds and dev.type == "cuda"):
        h = J.dna_states(model, torch.from_numpy(codes).to(dev)).float()
    return pool(h, [p // cell for p in positions], half).cpu().numpy().astype(np.float32)


def load_encoder(path: str, fresh: bool, seed: int, dev):
    """``(model, step)``: the DNA encoder of a JEPA checkpoint; ``fresh``: that architecture, weights drawn anew."""
    import torch
    from kron_dna import genome as G
    s = torch.load(path, map_location="cpu", weights_only=False)
    torch.manual_seed(seed)
    model = G.KronGenome(G.KronGenomeConfig(**s["dna_config"]))
    if not fresh:
        model.load_state_dict(s["dna"])
    return model.to(dev).eval(), int(s["step"])


def composition_of(codes: np.ndarray) -> np.ndarray:
    """GC share and the 16 dinucleotide shares (AA, AC, ... TT) of ``codes``, over known bases."""
    known = codes < 4
    n = max(int(known.sum()), 1)
    gc = float(((codes == 1) | (codes == 2)).sum()) / n
    a, b = codes[:-1], codes[1:]
    ok = (a < 4) & (b < 4)
    di = np.bincount((a[ok] * 4 + b[ok]).astype(np.int64), minlength=16).astype(np.float64)
    return np.concatenate([[gc], di / max(di.sum(), 1.0)]).astype(np.float32)


def read_panel(panel: Path):
    """``(species rows, genes, per genome rows in gene order, window)`` of a panel file and its species table."""
    import polars as pl
    p = pl.read_parquet(panel)
    species = list(csv.DictReader(open(panel.with_suffix(".species.tsv")), delimiter="\t"))
    genes = sorted(p["human_gene_id"].unique().to_list())
    per = {}
    for name, d in p.sort("human_gene_id").group_by("genome", maintain_order=True):
        per[name[0] if isinstance(name, tuple) else name] = d.to_dicts()
    window = int(json.loads(panel.with_suffix(".json").read_text())["window"])
    return species, genes, per, window


def bases_of(genome: str) -> np.ndarray:
    from kron_core.paths import interim_dir
    return np.memmap(interim_dir("genome", genome) / "bases.u8", dtype=np.uint8, mode="r")


def shard_of(species: list[dict], shard: str) -> list[dict]:
    """``I/N``: every N-th species from the I-th on, so N jobs share one output folder without meeting."""
    i, n = (int(v) for v in shard.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"--shard {shard}: I/N with 0 <= I < N")
    return species[i::n]


def save_whole(path: Path, **arrays) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------------ commands

@app.command()
def panel(out: Path, orthologs: Path = typer.Option(...), species: Path = typer.Option(...),
          anage: Path = typer.Option(..., help="AnAge's anage_data.txt: order and family by Latin name"),
          genes: int = typer.Option(0, help="genes kept (0: every shared one)"), seed: int = 0) -> None:
    import polars as pl
    taxa = {}
    with open(anage, encoding="latin-1") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            taxa[f"{r['Genus']} {r['Species']}".lower()] = (r["Order"], r["Family"])
    kept, seen, dropped = [], set(), []
    for r in csv.DictReader(open(species), delimiter="\t"):
        latin = r["latin"].lower()
        if not r["max_longevity_years"] or not r["adult_weight_g"] or latin not in taxa:
            dropped.append((r["genome"], "no lifespan, no weight or not in AnAge"))
        elif latin in seen:
            dropped.append((r["genome"], "a second genome of its species"))
        else:
            seen.add(latin)
            kept.append(dict(genome=r["genome"], latin=r["latin"], order=taxa[latin][0], family=taxa[latin][1],
                             max_longevity_years=float(r["max_longevity_years"]),
                             adult_weight_g=float(r["adult_weight_g"])))
    o = pl.read_parquet(orthologs)
    meta = json.loads(orthologs.with_suffix(".json").read_text())
    window, grid = int(meta["window"]), int(meta["grid"])
    names = [k["genome"] for k in kept if k["genome"] in set(o["genome"].unique().to_list())]
    dropped += [(k["genome"], "not in the ortholog table") for k in kept if k["genome"] not in set(names)]
    kept = [k for k in kept if k["genome"] in set(names)]
    off = pl.col("tss") - pl.col("window_start")
    ok = o.filter(pl.col("genome").is_in(names) & pl.col("window_ok") & (off >= window // 2)
                  & (off < window // 2 + grid))
    count = ok.group_by("human_gene_id").agg(pl.col("genome").n_unique().alias("n"))
    shared = sorted(count.filter(pl.col("n") == len(names))["human_gene_id"].to_list())
    order = np.random.default_rng(seed).permutation(len(shared))
    take = sorted(shared[i] for i in (order[:genes] if genes else order))
    rows = (ok.filter(pl.col("human_gene_id").is_in(take))
            .select("genome", "human_gene_id", "human_symbol", "human_chrom", "gene_id", "strand", "global_start",
                    (pl.col("tss") - pl.col("window_start")).alias("tss_offset"))
            .sort("genome", "human_gene_id"))
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(out)
    with open(out.with_suffix(".species.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(kept[0]), delimiter="\t")
        w.writeheader()
        w.writerows(kept)
    summary = dict(window=window, grid=grid, species=len(kept), shared_genes=len(shared), genes=len(take),
                   seed=seed, dropped=dropped,
                   matching="NCBI one-to-one orthologs of human protein-coding genes (ortholog_table.py); a gene is "
                            "kept when every species has a window with its first transcribed base in the middle")
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    typer.echo(f"{len(kept)} species, {len(shared)} genes with a centred window in every one, {len(take)} kept; "
               f"{len(dropped)} genomes left out -> {out}")


@app.command()
def embed(out: Path, panel: Path = typer.Option(...), checkpoint: str = typer.Option(...), fresh: bool = False,
          batch: int = 8, half: int = 31, dtype: str = "fp16", seed: int = 0,
          shard: str = typer.Option("0/1", help="I/N: this job's share of the species"),
          backwards: bool = typer.Option(False, help="last species first: a second job on the same share meets "
                                                     "the first in the middle")) -> None:
    import torch
    species, genes, per, window = read_panel(panel)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.init()
    model, step = load_encoder(checkpoint, fresh, seed, dev)
    out.mkdir(parents=True, exist_ok=True)
    ctx = getattr(model, "context", None)
    (out / "meta.json").write_text(json.dumps(dict(
        checkpoint=Path(checkpoint).name, step=step, fresh=fresh, seed=seed, half=half, dtype=dtype,
        cell=2 ** model.config.n_down, d=model.config.d_model, window=window, genes=len(genes), poolings=POOLINGS,
        context_rows=0 if ctx is None else int(ctx.num_embeddings),
        context="no id given: the nuclear row (0) for every species" if ctx is not None else "the model has none"),
        indent=1))
    t0, done, windows = time.time(), 0, 0
    todo = shard_of(species, shard)
    for sp in todo[::-1] if backwards else todo:
        path = out / f"{sp['genome']}.npz"
        if path.exists():
            continue
        rows, bases, vec = per[sp["genome"]], bases_of(sp["genome"]), []
        mine = [r["human_gene_id"] for r in rows]          # a panel may lack a gene in a species: its own list
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            codes = np.stack([oriented(bases, r["global_start"], window, r["strand"]) for r in part])
            vec.append(embed_windows(model, codes, [tss_position(r["tss_offset"], window, r["strand"]) for r in part],
                                     half, dtype))
        save_whole(path, vec=np.concatenate(vec), genes=np.array(mine, dtype=np.int64))
        done, windows = done + 1, windows + len(rows)
        typer.echo(f"{sp['genome']}: {len(rows)} windows; {windows / (time.time() - t0):.1f} windows/s so far "
                   f"({done} genomes this session)")
    typer.echo(f"done: {done} genomes this session, {windows} windows, {time.time() - t0:.0f} s")


@app.command()
def composition(out: Path, panel: Path = typer.Option(...), flank: int = 2000, shard: str = "0/1") -> None:
    species, genes, per, window = read_panel(panel)
    out.mkdir(parents=True, exist_ok=True)
    for sp in shard_of(species, shard):
        path = out / f"{sp['genome']}.npz"
        if path.exists():
            continue
        bases, vec = bases_of(sp["genome"]), []
        for r in per[sp["genome"]]:
            codes = oriented(bases, r["global_start"], window, r["strand"])
            p = tss_position(r["tss_offset"], window, r["strand"])
            vec.append(np.stack([composition_of(codes[max(p - flank, 0):p + flank]), composition_of(codes)]))
        save_whole(path, vec=np.stack(vec), genes=np.array([r["human_gene_id"] for r in per[sp["genome"]]],
                                                           dtype=np.int64))
    typer.echo(f"composition of shard {shard} of {len(species)} genomes -> {out}")


# ------------------------------------------------------------------------------------------------------ analysis

def ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share their mean rank)."""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=np.float64)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, weights=r) / cnt)[inv]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = ranks(a) - ranks(a).mean(), ranks(b) - ranks(b).mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def r_squared(pred: np.ndarray, truth: np.ndarray, ref: np.ndarray) -> float:
    """1 - squared error of ``pred`` over that of ``ref`` (each fold's training mean)."""
    den = float(((truth - ref) ** 2).sum())
    return 1.0 - float(((truth - pred) ** 2).sum()) / den if den > 0 else 0.0


def operators(x: np.ndarray, tr: np.ndarray, te: np.ndarray, alphas=ALPHAS) -> list[np.ndarray]:
    """Per ridge strength the matrix ``A`` ``[test, train]`` with prediction = mean(y_train) + A (y_train - mean):
    features standardised on the training rows, the penalty ``alpha`` times the kernel's mean diagonal."""
    mu, sd = x[tr].mean(0), x[tr].std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    a, b = (x[tr] - mu) / sd, (x[te] - mu) / sd
    k = a @ a.T
    e, v = np.linalg.eigh(k)
    e = e.clip(min=0)
    scale = max(float(np.trace(k)) / len(tr), 1e-12)
    left = (b @ a.T) @ v
    return [(left / (e + al * scale)) @ v.T for al in alphas]


def plan_of(x: np.ndarray, clades: np.ndarray, alphas=ALPHAS) -> list[dict]:
    """Whole clades held out in turn, and inside each training set the same again (to choose the strength). The
    operators depend on the features and the folds alone, so any labels (the shuffles) reuse them."""
    x = np.asarray(x, dtype=np.float64)
    out = []
    for c in sorted(set(clades)):
        te, tr = np.flatnonzero(clades == c), np.flatnonzero(clades != c)
        inner = []
        for c2 in sorted(set(clades[tr])):
            te2, tr2 = tr[clades[tr] == c2], tr[clades[tr] != c2]
            inner.append((tr2, te2, operators(x, tr2, te2, alphas)))
        out.append(dict(clade=c, tr=tr, te=te, ops=operators(x, tr, te, alphas), inner=inner))
    return out


def allometry(log_l: np.ndarray, log_m: np.ndarray) -> tuple[float, float]:
    """Slope and intercept of log lifespan on log mass, least squares."""
    m = log_m - log_m.mean()
    slope = float((m * (log_l - log_l.mean())).sum() / max(float((m ** 2).sum()), 1e-12))
    return slope, float(log_l.mean() - slope * log_m.mean())


def held_out(plan: list[dict], log_l: np.ndarray, log_m: np.ndarray, residual: bool) -> dict:
    """Held-out predictions through ``plan``. ``residual``: the target is lifespan minus the mass line fitted on
    the fold's training clades. Returns pred, truth, ref (the training mean of the target) per species, and the
    strength chosen per fold."""
    n = len(log_l)
    pred, truth, ref, chosen = np.zeros(n), np.zeros(n), np.zeros(n), []
    for f in plan:
        y = log_l
        if residual:
            s, i = allometry(log_l[f["tr"]], log_m[f["tr"]])
            y = log_l - (s * log_m + i)
        err = np.zeros(len(f["ops"]))
        for tr2, te2, ops in f["inner"]:
            m2 = y[tr2].mean()
            for k, a in enumerate(ops):
                err[k] += float(((m2 + a @ (y[tr2] - m2) - y[te2]) ** 2).sum())
        k = int(np.argmin(err))
        m = y[f["tr"]].mean()
        pred[f["te"]] = m + f["ops"][k] @ (y[f["tr"]] - m)
        truth[f["te"]], ref[f["te"]] = y[f["te"]], m
        chosen.append(k)
    return dict(pred=pred, truth=truth, ref=ref, chosen=chosen)


def clade_draws(clades: np.ndarray, draws: int, seed: int) -> list[np.ndarray]:
    """Species indices of ``draws`` resamplings of the clades with replacement."""
    names = sorted(set(clades))
    members = {c: np.flatnonzero(clades == c) for c in names}
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[names[j]] for j in rng.integers(0, len(names), len(names))])
            for _ in range(draws)]


def scores(h: dict, idx: np.ndarray | None = None) -> tuple[float, float]:
    """Spearman and R-squared of held-out predictions, both against each fold's training mean: the rank correlation
    is between the predicted and the true departure from that mean. (Raw pooled values carry an artefact: a fold's
    training mean is anti-correlated with what the fold leaves out, so a readout shrunk to the mean scores below
    zero. The 200-gene pilot showed it on the baselines and the shuffles alike; ``spearman_raw`` keeps that score.)"""
    p, t, r = (h[k] if idx is None else h[k][idx] for k in ("pred", "truth", "ref"))
    return spearman(p - r, t - r), r_squared(p, t, r)


def within_clades(h: dict, clades: np.ndarray, least: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Per held-out clade of ``least`` species or more, Spearman of prediction and truth among its own species, and
    the clades' sizes: the score that no difference between clades can make (added after the pilot, where the
    pooled score of the residual sat below zero for baselines and shuffles alike)."""
    names = [c for c in sorted(set(clades)) if (clades == c).sum() >= least]
    rho = np.array([spearman(h["pred"][clades == c], h["truth"][clades == c]) for c in names])
    return rho, np.array([(clades == c).sum() for c in names], dtype=np.float64)


def weighted(rho: np.ndarray, n: np.ndarray) -> float:
    return float((rho * n).sum() / n.sum()) if len(n) else 0.0


def interval(values) -> list[float]:
    lo, hi = np.percentile(np.asarray(values), [2.5, 97.5])
    return [float(lo), float(hi)]


def shuffled_within(clades: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A permutation of the species that moves each only among the species of its clade."""
    perm = np.arange(len(clades))
    for c in set(clades):
        m = np.flatnonzero(clades == c)
        perm[m] = rng.permutation(m)
    return perm


def neighbours(x: np.ndarray, clades: np.ndarray, draws_idx: list[np.ndarray], groups: np.ndarray) -> dict:
    """Nearest-neighbour agreement with ``clades`` among species that have a relative, its chance level, and the
    interval over resamplings of ``groups`` (``draws_idx``: species indices per draw)."""
    x = np.asarray(x, dtype=np.float64)
    z = (x - x.mean(0)) / np.where(x.std(0) > 1e-12, x.std(0), 1.0)
    d = ((z[:, None] - z[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    hit = (clades[d.argmin(1)] == clades).astype(np.float64)
    size = np.array([(clades == c).sum() for c in clades])
    has = size > 1
    chance = float(((size[has] - 1) / (len(clades) - 1)).mean())
    boot = [hit[i][has[i]].mean() for i in draws_idx if has[i].any()]
    return dict(n=int(has.sum()), agreement=float(hit[has].mean()), chance=chance, interval=interval(boot))


def gene_shares(per_gene: np.ndarray, plan: list[dict], h: dict, log_l, log_m, residual: bool) -> np.ndarray:
    """Per gene, its share of the held-out prediction's variance: the species vector is the mean over genes, so a
    held-out prediction is a sum of one term per gene; a gene's share is the covariance of its term with the
    whole prediction over that prediction's variance (the shares sum to one). ``per_gene``: [species, genes, d]."""
    n, g, _ = per_gene.shape
    x = per_gene.mean(1).astype(np.float64)
    terms = np.zeros((n, g))
    for f, k in zip(plan, h["chosen"]):
        tr, te = f["tr"], f["te"]
        y = log_l
        if residual:
            s, i = allometry(log_l[tr], log_m[tr])
            y = log_l - (s * log_m + i)
        mu, sd = x[tr].mean(0), x[tr].std(0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        a = (x[tr] - mu) / sd
        kern = a @ a.T
        lam = ALPHAS[k] * max(float(np.trace(kern)) / len(tr), 1e-12)
        w = a.T @ np.linalg.solve(kern + lam * np.eye(len(tr)), y[tr] - y[tr].mean())
        terms[te] = ((per_gene[te].astype(np.float64) - mu) / sd) @ w / g
    total = terms.sum(1)
    c = total - total.mean()
    return ((terms - terms.mean(0)) * c[:, None]).sum(0) / max(float((c ** 2).sum()), 1e-12)


def load_sets(species: list[dict], features: list[str], composition: Path | None) -> tuple[dict, dict, dict]:
    """Feature sets ``name -> [species, d]``, which of them are encoder sets or baselines, and the per-gene arrays."""
    sets, kind, per_gene = {}, {}, {}
    for spec in features:
        label, d = spec.split("=", 1)
        v = np.stack([np.load(Path(d) / f"{s['genome']}.npz")["vec"] for s in species])     # [S, G, 2, d]
        for j, name in enumerate(POOLINGS):
            key = f"{label} encoder, {name}"
            sets[key], per_gene[key] = v[:, :, j].mean(1), v[:, :, j]
            kind[key] = "baseline" if label.startswith("random") else "encoder"
    if composition:
        v = np.stack([np.load(composition / f"{s['genome']}.npz")["vec"] for s in species])  # [S, G, 2, 17]
        sets["GC and dinucleotide shares"] = v.mean(1).reshape(len(species), -1)
        kind["GC and dinucleotide shares"] = "baseline"
    return sets, kind, per_gene


def analyse_sets(sets: dict, kind: dict, species: list[dict], draws: int = 2000, shuffles: int = 1000,
                 seed: int = 0) -> dict:
    log_l = np.log10(np.array([float(s["max_longevity_years"]) for s in species]))
    log_m = np.log10(np.array([float(s["adult_weight_g"]) for s in species]))
    sets = dict(sets)
    sets["body mass alone"] = log_m[:, None]
    kind = dict(kind, **{"body mass alone": "baseline"})
    order, family = (np.array([s[k] for s in species]) for k in ("order", "family"))
    res = dict(n_species=len(species), draws=draws, shuffles=shuffles,
               allometry=dict(zip(("slope", "intercept"), allometry(log_l, log_m))),
               clades={k: dict(n=len(set(c)), with_two_or_more=int(sum((c == u).sum() > 1 for u in set(c))))
                       for k, c in (("order", order), ("family", family))},
               phylogeny={}, schemes={})
    by_order = clade_draws(order, draws, seed)
    for name, x in sets.items():
        res["phylogeny"][name] = {k: neighbours(x, c, by_order, order) for k, c in (("order", order),
                                                                                   ("family", family))}
    for scheme, clades in (("order", order), ("family", family)):
        idx = clade_draws(clades, draws, seed + 1)
        out, held, plans = {}, {}, {}
        for name, x in sets.items():
            plans[name] = plan_of(x, clades)
            for target in ("lifespan", "residual"):
                h = held_out(plans[name], log_l, log_m, target == "residual")
                held[name, target] = h
                boot = np.array([scores(h, i) for i in idx])
                s, r2 = scores(h)
                rho, size = within_clades(h, clades)
                wrng = np.random.default_rng(seed + 3)
                wboot = [weighted(rho[i], size[i]) for i in wrng.integers(0, max(len(size), 1), (draws, len(size)))]
                out.setdefault(name, {})[target] = dict(
                    within=weighted(rho, size), within_interval=interval(wboot) if len(size) else [0.0, 0.0],
                    within_clades=len(size), within_species=int(size.sum()),
                    spearman=s, spearman_interval=interval(boot[:, 0]), r2=r2, r2_interval=interval(boot[:, 1]),
                    spearman_raw=spearman(h["pred"], h["truth"]),
                    alphas=[ALPHAS[k] for k in h["chosen"]], boot=boot)
        rng = np.random.default_rng(seed + 2)
        perms = [shuffled_within(clades, rng) for _ in range(shuffles)]
        for name in sets:
            for target in ("lifespan", "residual"):
                o = out[name][target]
                if kind[name] == "encoder":
                    o["minus"] = {}
                    for base in (b for b in sets if kind[b] == "baseline"):
                        d = o["boot"] - out[base][target]["boot"]
                        o["minus"][base] = dict(
                            spearman=o["spearman"] - out[base][target]["spearman"],
                            spearman_interval=interval(d[:, 0]), r2=o["r2"] - out[base][target]["r2"],
                            r2_interval=interval(d[:, 1]))
                    o["beats_every_baseline"] = all(v["spearman_interval"][0] > 0 for v in o["minus"].values())
                null, wnull = [], []
                for p in perms:
                    hp = held_out(plans[name], log_l[p], log_m[p], target == "residual")
                    null.append(scores(hp))
                    wnull.append(weighted(*within_clades(hp, clades)))
                null, wnull = np.array(null), np.array(wnull)
                o["within_shuffled"] = dict(mean=float(wnull.mean()), interval=interval(wnull),
                                            p=float((1 + (wnull >= o["within"]).sum()) / (1 + shuffles)))
                o["shuffled_within_clades"] = dict(
                    spearman_mean=float(null[:, 0].mean()), spearman_interval=interval(null[:, 0]),
                    r2_mean=float(null[:, 1].mean()), r2_interval=interval(null[:, 1]),
                    p_spearman=float((1 + (null[:, 0] >= o["spearman"]).sum()) / (1 + shuffles)),
                    p_r2=float((1 + (null[:, 1] >= o["r2"]).sum()) / (1 + shuffles)))
        for name in sets:
            for target in ("lifespan", "residual"):
                out[name][target].pop("boot")
        res["schemes"][scheme] = out
        res.setdefault("_held", {})[scheme] = held
        res.setdefault("_plans", {})[scheme] = plans
    return res


def table(res: dict) -> str:
    f = lambda v, i: f"{v:+.3f} [{i[0]:+.3f}, {i[1]:+.3f}]"                                  # noqa: E731
    lines = [f"n = {res['n_species']} species; orders {res['clades']['order']['n']}, families "
             f"{res['clades']['family']['n']}; intervals 95 % over resampled clades", "",
             "(a) nearest neighbour of the same clade (higher is better)", "",
             "| features | order: agreement [interval], chance, n | family: agreement [interval], chance, n |",
             "|---|---|---|"]
    for name, p in res["phylogeny"].items():
        lines.append(f"| {name} | " + " | ".join(
            f"{p[k]['agreement']:.3f} [{p[k]['interval'][0]:.3f}, {p[k]['interval'][1]:.3f}], "
            f"{p[k]['chance']:.3f}, {p[k]['n']}" for k in ("order", "family")) + " |")
    for scheme, out in res["schemes"].items():
        for target, what in (("lifespan", "(b) log10 maximum lifespan"), ("residual", "(c) lifespan residual after "
                                                                                      "body mass")):
            lines += ["", f"{what}, whole {scheme} held out, n = {res['n_species']} (higher is better; chance 0; "
                      "both scores against the fold's training mean)", "",
                      "| features | Spearman [interval] | R2 [interval] | shuffled within clades: Spearman mean "
                      "[95 % range], p | R2 mean, p | Spearman inside held-out clades of 5 or more [interval]; "
                      "shuffled mean [95 % range], p; clades, species |", "|---|---|---|---|---|---|"]
            for name, o in out.items():
                o, s = o[target], o[target]["shuffled_within_clades"]
                lines.append(f"| {name} | {f(o['spearman'], o['spearman_interval'])} | {f(o['r2'], o['r2_interval'])}"
                             f" | {f(s['spearman_mean'], s['spearman_interval'])}, p {s['p_spearman']:.3f} | "
                             f"{s['r2_mean']:+.3f}, p {s['p_r2']:.3f} | {f(o['within'], o['within_interval'])}; "
                             f"{f(o['within_shuffled']['mean'], o['within_shuffled']['interval'])}, "
                             f"p {o['within_shuffled']['p']:.3f}; {o['within_clades']}, {o['within_species']} |")
            for name, o in out.items():
                if "minus" in o[target]:
                    lines += ["", f"{name} minus each baseline (Spearman; R2): " + "; ".join(
                        f"{b}: {f(v['spearman'], v['spearman_interval'])}; {f(v['r2'], v['r2_interval'])}"
                        for b, v in o[target]["minus"].items()) +
                        f". Beats every baseline: {'yes' if o[target]['beats_every_baseline'] else 'no'}."]
    return "\n".join(lines) + "\n"


@app.command()
def analyse(out: Path, panel: Path = typer.Option(...),
            features: list[str] = typer.Option(..., help="LABEL=DIR of `embed`; a label starting with `random` "
                                                         "is a baseline"),
            composition: Path = typer.Option(None), draws: int = 2000, shuffles: int = 1000, seed: int = 0) -> None:
    species, genes, per, _ = read_panel(panel)
    sets, kind, per_gene = load_sets(species, features, composition)
    res = analyse_sets(sets, kind, species, draws, shuffles, seed)
    held, plans = res.pop("_held"), res.pop("_plans")
    log_l = np.log10(np.array([float(s["max_longevity_years"]) for s in species]))
    log_m = np.log10(np.array([float(s["adult_weight_g"]) for s in species]))
    symbol = {r["human_gene_id"]: r["human_symbol"] for r in per[species[0]["genome"]]}
    res["genes"], res["exploratory_genes"] = len(genes), {}
    for scheme, o in res["schemes"].items():
        for name, by in o.items():
            for target, v in by.items():
                if v.get("beats_every_baseline"):
                    share = gene_shares(per_gene[name], plans[scheme][name], held[scheme][name, target], log_l,
                                        log_m, target == "residual")
                    top = np.argsort(-share)[:50]
                    res["exploratory_genes"][f"{scheme} / {target} / {name}"] = [
                        dict(human_gene_id=int(genes[i]), symbol=symbol[genes[i]], share=float(share[i]))
                        for i in top]
    res["held_out"] = {scheme: {f"{name} / {target}": dict(
        genome=[s["genome"] for s in species], pred=h["pred"].tolist(), truth=h["truth"].tolist())
        for (name, target), h in hs.items()} for scheme, hs in held.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    text = table(res)
    if res["n_species"] < 30:
        text = f"UNDERPOWERED: {res['n_species']} species with a lifespan, under 30.\n\n" + text
    if res["exploratory_genes"]:
        text += "\nExploratory, not a finding: genes carrying most of the held-out prediction are in the JSON.\n"
    out.with_suffix(".md").write_text(text)
    typer.echo(text)


if __name__ == "__main__":
    app()
