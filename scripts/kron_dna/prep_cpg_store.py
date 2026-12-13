"""Methylation at single CpGs across many profiles: a sparse store of the measured sites, and a frozen benchmark cut
from it for ``cpg_bench.py``.

    uv run python scripts/kron_dna/prep_cpg_store.py store SITES.bed VALUES.h5 OUT --name hg38 --source TEXT
        [--ids IDS.txt] [--dataset targets] [--shift 0]
    uv run python scripts/kron_dna/prep_cpg_store.py bench STORE OUT --chroms chr8,chr9
        [--sites SITES.tsv [--shift 0] | --n 600000 --seed 0] [--train-without chr8,chr9,chr10]

``store``: line k of ``SITES.bed`` (chromosome, 0-based start of the CpG's cytosine on the forward strand; strands
merged; further columns ignored) is row k of the HDF5 dataset ``[sites, profiles]``, the methylated fraction 0..1,
NaN where the profile has no value. ``--ids``: one profile name per line, in the dataset's column order (default
``p0, p1, ...``). A site outside the genome's layout is dropped and counted. Before anything is written the
reference is read at every kept site: unless 99% of them are C followed by G the positions are not what this
script takes them for (another assembly, 1-based, the guanine) and it stops. ``--shift`` is added to every listed
position first: -1 for a table whose start is the cytosine's 1-based position. ``OUT`` gets

    cpg.json       ``ids``, ``sites``, ``genome``, ``total_bases``, ``source``, ``encoding``, the counts above
    pos.i64        ``[sites]`` int64, each cytosine's base in the genome's layout (``contigs.parquet``), increasing
    values.f16     ``[sites, profiles]`` float16, the fraction, NaN = no value

Unlike a ``fraction_binned`` store (``prep_methyl.py``) nothing is pooled: a head reads its prediction at the CpG's
own base. A training store built from data under a non-commercial licence carries that in ``--source``.

``bench``: the store's sites on ``--chroms`` (all of them, ``--n`` drawn without replacement with ``--seed``, or the
(chromosome, position) lines of ``--sites``, ``--shift`` added, each of which must be in the store) written as ``cpg_bench.py`` reads
them, in the store's order (chromosome, then position: a prediction made for a list in another order is put in
this order before it is given the benchmark's digest), with ``profile_train_mean``: each profile's mean fraction
over the store's sites on no chromosome of ``--train-without`` (default: the benchmark's own; a list must hold
every one of them).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False)
C, G = 1, 2                                               # genome.BASES = "ACGTN"


def layout_of(name: str) -> tuple[dict, int]:
    """The genome's placed stretches per chromosome, ``(start, end, offset)`` sorted, and its total bases."""
    import polars as pl

    from kron_core.paths import interim_dir

    idx = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet").sort("chrom", "start")
    return ({(c[0] if isinstance(c, tuple) else c): (p["start"].to_numpy(), p["end"].to_numpy(), p["offset"].to_numpy())
             for c, p in idx.partition_by("chrom", as_dict=True).items()}, int((idx["end"] - idx["start"]).sum()))


def placed(layout: dict, chrom: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """The layout base of each (chromosome, 0-based position); -1 for one on no placed stretch."""
    out = np.full(len(pos), -1, dtype=np.int64)
    for name in np.unique(chrom):
        if name not in layout:
            continue
        start, end, offset = layout[name]
        at = np.flatnonzero(chrom == name)
        k = np.searchsorted(start, pos[at], side="right") - 1
        j = np.maximum(k, 0)
        out[at] = np.where((k >= 0) & (pos[at] < end[j]), offset[j] + pos[at] - start[j], -1)
    return out


def named(layout: dict, gpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of :func:`placed` for layout bases that are on it: chromosome names and 0-based positions."""
    names = [n for n in layout for _ in layout[n][2]]
    start = np.concatenate([layout[n][0] for n in layout])
    offset = np.concatenate([layout[n][2] for n in layout])
    order = np.argsort(offset)
    k = order[np.searchsorted(offset[order], gpos, side="right") - 1]
    return np.asarray(names, dtype=object)[k], start[k] + gpos - offset[k]


def cg_share(bases: np.ndarray, gpos: np.ndarray, step: int = 1 << 22) -> float:
    """The share of layout bases ``gpos`` (increasing) that are a C with a G after it."""
    hit = 0
    for a in range(0, len(gpos), step):
        p = gpos[a:a + step]
        nxt = np.minimum(p + 1, len(bases) - 1)
        hit += int(((bases[p] == C) & (bases[nxt] == G) & (nxt == p + 1)).sum())
    return hit / max(len(gpos), 1)


def copy_rows(src, rows: np.ndarray, dst: np.ndarray, step: int = 1 << 16) -> tuple[float, float]:
    """``dst[k] = src[rows[k]]`` as float16, in blocks; ``src`` is read by increasing row inside a block (an HDF5
    dataset allows no other order). Returns the smallest and largest number copied."""
    lo, hi = np.inf, -np.inf
    for a in range(0, len(rows), step):
        r = rows[a:a + step]
        first, last = int(r.min()), int(r.max()) + 1
        if last - first <= 4 * len(r):                   # near-contiguous: one slice, then pick
            block = np.asarray(src[first:last], dtype=np.float32)[r - first]
        else:
            u, inv = np.unique(r, return_inverse=True)
            block = np.asarray(src[u], dtype=np.float32)[inv]
        if np.isfinite(block).any():
            lo, hi = min(lo, float(np.nanmin(block))), max(hi, float(np.nanmax(block)))
        dst[a:a + len(r)] = block.astype(np.float16)
    return lo, hi


def read_sites(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Chromosome and position (the first two columns) of a tab-separated table without a header."""
    import polars as pl

    t = pl.read_csv(path, separator="\t", has_header=False, columns=[0, 1], infer_schema_length=0, comment_prefix="#")
    c = t.columns                                        # by place, whatever polars named them
    return t[c[0]].to_numpy().astype(object), t[c[1]].cast(pl.Int64).to_numpy()


def build(chrom: np.ndarray, pos: np.ndarray, values, ids: list[str], out: Path, layout: dict, total: int,
          bases: np.ndarray, genome: str, source: str, min_cg: float = .99) -> dict:
    """Write the store of sites ``(chrom, pos)`` whose values are the rows of ``values`` (``[sites, profiles]``, any
    object sliced like an HDF5 dataset)."""
    if tuple(values.shape) != (len(pos), len(ids)):
        raise ValueError(f"{len(pos)} sites and {len(ids)} profiles, but the values are {tuple(values.shape)}")
    g = placed(layout, chrom, pos)
    rows = np.flatnonzero(g >= 0)
    rows = rows[np.argsort(g[rows], kind="stable")]
    gpos = g[rows]
    if len(gpos) > 1 and not (np.diff(gpos) > 0).all():
        raise ValueError(f"{int((np.diff(gpos) == 0).sum())} sites are listed twice")
    share = cg_share(bases, gpos)
    if share < min_cg:
        raise ValueError(f"only {share:.4f} of the sites are a C followed by G on {genome}: the positions are not "
                         "0-based cytosines of this assembly")
    out.mkdir(parents=True, exist_ok=True)
    gpos.astype(np.int64).tofile(out / "pos.i64.part")
    mm = np.memmap(out / "values.f16.part", dtype=np.float16, mode="w+", shape=(len(rows), len(ids)))
    lo, hi = copy_rows(values, rows, mm)
    mm.flush()
    del mm
    if len(rows) and not (0.0 <= lo and hi <= 1.0):
        raise ValueError(f"the values run from {lo} to {hi}: not a fraction 0..1")
    for name in ("pos.i64", "values.f16"):
        os.replace(out / f"{name}.part", out / name)
    meta = dict(ids=ids, sites=len(rows), genome=genome, total_bases=total, source=source,
                encoding="pos.i64: the cytosine's base in the genome's layout, increasing; values.f16: float16 "
                         "[sites, profiles], the methylated fraction, NaN = no value",
                sites_listed=len(pos), sites_off_layout=int((g < 0).sum()), cg_share=share)
    (out / "cpg.json").write_text(json.dumps(meta, indent=1))
    return meta


def open_store(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    meta = json.loads((path / "cpg.json").read_text())
    n, t = int(meta["sites"]), len(meta["ids"])
    return (meta, np.memmap(path / "pos.i64", dtype=np.int64, mode="r", shape=(n,)),
            np.memmap(path / "values.f16", dtype=np.float16, mode="r", shape=(n, t)))


def column_means(values: np.ndarray, keep: np.ndarray, step: int = 1 << 18) -> np.ndarray:
    """Per column, the mean of its numbers over the rows where ``keep``; NaN for a column with none."""
    tot, n = np.zeros(values.shape[1]), np.zeros(values.shape[1])
    for a in range(0, len(values), step):
        k = keep[a:a + step]
        if not k.any():
            continue
        v = np.asarray(values[a:a + step], dtype=np.float64)[k]
        tot += np.nansum(v, 0)
        n += np.isfinite(v).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return tot / n


def cut(store: Path, out: Path, layout: dict, chroms: list[str], train_without: list[str],
        sites: tuple[np.ndarray, np.ndarray] | None = None, n: int = 0, seed: int = 0) -> dict:
    """Write the benchmark of the store's sites on ``chroms`` (see the module's text)."""
    if (out / "READY").exists():
        raise ValueError(f"{out} is frozen")
    chroms, train_without = [c.strip() for c in chroms], [c.strip() for c in train_without]
    unknown = sorted(set(chroms + train_without) - set(layout))
    if unknown or not chroms:
        raise ValueError(f"chromosomes {unknown} are not in the genome's layout" if unknown else "no chromosome named")
    if set(chroms) - set(train_without):
        raise ValueError(f"the training mean must leave out every benchmark chromosome: "
                         f"{sorted(set(chroms) - set(train_without))} are missing from {train_without}")
    meta, gpos, values = open_store(store)
    chrom, pos = named(layout, np.asarray(gpos))
    if sites is not None:
        want = placed(layout, *sites)
        k = np.searchsorted(gpos, want)
        found = (want >= 0) & (k < len(gpos))
        found[found] = gpos[k[found]] == want[found]
        if not found.all():
            raise ValueError(f"{int((~found).sum())} of {len(want)} listed sites are not in the store")
        if not np.isin(sites[0], chroms).all():
            raise ValueError("a listed site is on none of the benchmark's chromosomes")
        rows = np.unique(k)
        if len(rows) != len(k):
            raise ValueError(f"{len(k) - len(rows)} listed sites are repeats")
        drawn = "listed"
    else:
        rows = np.flatnonzero(np.isin(chrom, chroms))
        drawn = f"{n} of {len(rows)}, seed {seed}" if n and n < len(rows) else "all"
        if n and n < len(rows):
            rows = np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))
    train = column_means(values, ~np.isin(chrom, train_without))
    if not np.isfinite(train).all():
        raise ValueError("a profile has no value on the training chromosomes")
    out.mkdir(parents=True, exist_ok=True)
    (out / "chrom.txt").write_text("".join(f"{c}\n" for c in chrom[rows]))
    pos[rows].astype(np.int64).tofile(out / "pos.i64")
    mm = np.memmap(out / "values.f16", dtype=np.float16, mode="w+", shape=(len(rows), len(meta["ids"])))
    for a in range(0, len(rows), 1 << 16):
        mm[a:a + (1 << 16)] = values[rows[a:a + (1 << 16)]]
    mm.flush()
    del mm
    h = hashlib.sha256()
    for name in ("chrom.txt", "pos.i64"):
        h.update((out / name).read_bytes())
    rec = dict(ids=meta["ids"], n=len(rows), genome=meta["genome"], source=meta["source"], chroms=chroms,
               drawn=dict(sites=drawn),
               profile_train_mean=train.tolist(), train_without=train_without, sites_sha256=h.hexdigest())
    (out / "sites.json").write_text(json.dumps(rec, indent=1))
    (out / "READY").write_text("")
    return rec


@app.command()
def store(sites: Path, values: Path, out: Path, name: str = "hg38", source: str = typer.Option(...),
          ids: Path = typer.Option(None), dataset: str = "targets", shift: int = 0) -> None:
    import h5py

    from kron_core.paths import interim_dir

    layout, total = layout_of(name)
    chrom, pos = read_sites(sites)
    pos = pos + shift
    bases = np.memmap(interim_dir("genome", name) / "bases.u8", dtype=np.uint8, mode="r")
    with h5py.File(values, "r") as f:
        d = f[dataset]
        names = ids.read_text().split("\n") if ids else [f"p{k}" for k in range(d.shape[1])]
        names = [s.strip() for s in names if s.strip()]
        meta = build(chrom, pos, d, names, out, layout, total, bases, name, source)
    if shift:
        (out / "cpg.json").write_text(json.dumps(dict(meta, listed_positions_shifted_by=shift), indent=1))
    typer.echo(f"wrote {out}: {meta['sites']:,} sites of {meta['sites_listed']:,} listed "
               f"({meta['sites_off_layout']:,} off the layout), {len(names)} profiles, CG at {meta['cg_share']:.4f}")


@app.command()
def bench(store: Path, out: Path, chroms: str = typer.Option(...), sites: Path = typer.Option(None), n: int = 0,
          seed: int = 0, train_without: str = "", shift: int = 0) -> None:
    meta = json.loads((store / "cpg.json").read_text())
    layout, _ = layout_of(meta["genome"])
    on = chroms.split(",")
    listed = read_sites(sites) if sites else None
    if listed is not None:
        listed = (listed[0], listed[1] + shift)
    rec = cut(store, out, layout, on, train_without.split(",") if train_without else on,
              listed, n, seed)
    typer.echo(f"wrote {out}: {rec['n']:,} sites on {chroms}, {len(rec['ids'])} profiles")


if __name__ == "__main__":
    app()
