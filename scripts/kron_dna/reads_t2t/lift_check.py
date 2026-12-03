"""Does a track realigned to one assembly agree with the same experiment on another assembly, at matching positions?

    uv run python scripts/kron_dna/reads_t2t/lift_check.py STORE OTHER_STORE CHAIN.gz OUT.json \
        --pair 'ENCSR000DWE=CTCF|K562|ENCSR000DWE' [--pair ...] [--cells 2000000]

STORE is on the chain's target assembly, OTHER_STORE on its query assembly (UCSC ``hs1ToHg38.over.chain.gz``: STORE on
CHM13, OTHER_STORE on hg38). Both are binned stores (``binned.json`` + ``log1p.f16``); their genomes' layouts
(``contigs.parquet``) are found by the stores' genome names unless given. Random cells of STORE are taken; a cell
counts when its whole span lies in one gapless block of the chain, and is compared with the cell of OTHER_STORE that
holds the image of its centre. Per ``--pair A=B`` (channel ids, exact): the Pearson over the cells that map.

What the number means: the two stores were aligned and normalised by different pipelines and their grids are out of
phase by up to half a cell, so 1.0 is not expected; give a second pair with a channel of another mark or cell line as
the floor. Cells that do not map (new sequence of the target assembly, rearrangements) are left out and counted: the
check says nothing about them.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False)


def read_chain(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Gapless blocks per target chromosome, sorted by target start: ``t0, t1`` (target, 0-based, end exclusive),
    ``q0`` (the query position of ``t0`` on the query's forward strand), ``sign`` (+1, or -1 when the query runs
    backwards: target ``t`` maps to ``q0 - (t - t0)``), ``qchrom`` (index into ``names``)."""
    rows: dict[str, list] = {}
    names: list[str] = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            p = line.split()
            if not p:
                continue
            if p[0] == "chain":
                tname, tstrand, t = p[2], p[4], int(p[5])
                qname, qsize, qstrand, q = p[7], int(p[8]), p[9], int(p[10])
                if tstrand != "+":
                    raise ValueError("a chain with the target on the minus strand is not handled")
                if qname not in names:
                    names.append(qname)
                qi = names.index(qname)
                continue
            size = int(p[0])
            if qstrand == "+":
                rows.setdefault(tname, []).append((t, t + size, q, 1, qi))
            else:
                rows.setdefault(tname, []).append((t, t + size, qsize - 1 - q, -1, qi))
            if len(p) == 3:
                t += size + int(p[1])
                q += size + int(p[2])
    out = {}
    for c, r in rows.items():
        a = np.array(sorted(r), dtype=np.int64)
        out[c] = dict(t0=a[:, 0], t1=a[:, 1], q0=a[:, 2], sign=a[:, 3], qchrom=a[:, 4])
    out["__names__"] = names
    return out


def lift(chain: dict, chrom: str, lo: np.ndarray, hi: np.ndarray, at: np.ndarray):
    """For spans ``[lo, hi)`` of ``chrom`` lying whole in one block: (mask of those, query chromosome index, query
    position of ``at``). Blocks of one chain never overlap on the target; where two chains do, the earlier start wins
    and a span is taken only if that block holds it whole."""
    n = len(lo)
    ok = np.zeros(n, dtype=bool)
    qc = np.full(n, -1, dtype=np.int64)
    qp = np.full(n, -1, dtype=np.int64)
    b = chain.get(chrom)
    if b is None:
        return ok, qc, qp
    k = np.searchsorted(b["t0"], lo, side="right") - 1
    inside = (k >= 0)
    kk = np.clip(k, 0, len(b["t0"]) - 1)
    inside &= (b["t0"][kk] <= lo) & (hi <= b["t1"][kk])
    ok[:] = inside
    qc[inside] = b["qchrom"][kk][inside]
    qp[inside] = (b["q0"][kk] + b["sign"][kk] * (at - b["t0"][kk]))[inside]
    return ok, qc, qp


def cells_to_positions(contigs, cells: np.ndarray, bin_: int):
    """Store cells -> (index of the layout piece, chromosome start of the cell); -1 where a cell crosses a piece's
    end. Pieces are laid out one after another by ``offset``."""
    off = contigs["offset"].to_numpy()
    order = np.argsort(off)
    off, start, end = off[order], contigs["start"].to_numpy()[order], contigs["end"].to_numpy()[order]
    base = cells.astype(np.int64) * bin_
    k = np.searchsorted(off, base, side="right") - 1
    pos = start[k] + base - off[k]
    whole = pos + bin_ <= end[k]
    return np.where(whole, order[k], -1), pos


def positions_to_cells(contigs, chrom: np.ndarray, pos: np.ndarray, bin_: int) -> np.ndarray:
    """(chromosome names, positions) -> store cells; -1 where the layout has no base there."""
    out = np.full(len(pos), -1, dtype=np.int64)
    names = contigs["chrom"].to_numpy().astype(str)
    start, end, off = contigs["start"].to_numpy(), contigs["end"].to_numpy(), contigs["offset"].to_numpy()
    for c in np.unique(chrom):
        rows = np.where(names == c)[0]
        if not len(rows):
            continue
        rows = rows[np.argsort(start[rows])]
        sel = np.where(chrom == c)[0]
        k = np.searchsorted(start[rows], pos[sel], side="right") - 1
        kk = rows[np.clip(k, 0, len(rows) - 1)]
        good = (k >= 0) & (pos[sel] < end[kk])
        out[sel[good]] = (off[kk][good] + pos[sel][good] - start[kk][good]) // bin_
    return out


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def open_store(path: Path):
    j = json.loads((path / "binned.json").read_text())
    return j, np.memmap(path / "log1p.f16", dtype=np.float16, mode="r").reshape(-1, len(j["ids"]))


@app.command()
def main(store: Path, other: Path, chain: Path, out: Path,
         pair: list[str] = typer.Option(..., help="CHANNEL=OTHER_CHANNEL, exact ids; repeat"),
         cells: int = 2_000_000, seed: int = 1,
         contigs: Path = typer.Option(None, help="STORE's genome layout (default: by its genome name)"),
         other_contigs: Path = typer.Option(None, help="OTHER_STORE's genome layout")) -> None:
    import polars as pl
    ja, ma = open_store(store)
    jb, mb = open_store(other)
    if int(ja["bin"]) != int(jb["bin"]):
        raise typer.BadParameter("the two stores have different cell sizes")
    bin_ = int(ja["bin"])
    if contigs is None or other_contigs is None:
        from kron_core.paths import interim_dir
        contigs = contigs or interim_dir("genome", ja["genome"]) / "contigs.parquet"
        other_contigs = other_contigs or interim_dir("genome", jb["genome"]) / "contigs.parquet"
    ca, cb = pl.read_parquet(contigs), pl.read_parquet(other_contigs)
    pairs = []
    for p in pair:
        a, _, b = p.partition("=")
        if a not in ja["ids"] or b not in jb["ids"]:
            raise typer.BadParameter(f"{p}: the left id must be a channel of {store.name}, the right of {other.name}")
        pairs.append((a, b))
    ch = read_chain(chain)
    n = ma.shape[0]
    idx = np.arange(n) if cells >= n else np.sort(np.random.default_rng(seed).choice(n, cells, replace=False))
    piece, pos = cells_to_positions(ca, idx, bin_)
    names_a = ca["chrom"].to_numpy().astype(str)
    there = np.full(len(idx), -1, dtype=np.int64)
    for c in np.unique(names_a[piece[piece >= 0]]):
        sel = np.where((piece >= 0) & (names_a[np.clip(piece, 0, None)] == c))[0]
        ok, qc, qp = lift(ch, c, pos[sel], pos[sel] + bin_, pos[sel] + bin_ // 2)
        qn = np.array(ch["__names__"])[np.clip(qc, 0, None)]
        got = positions_to_cells(cb, qn[ok], qp[ok], bin_)
        there[sel[ok]] = got
    keep = there >= 0
    typer.echo(f"{int(keep.sum()):,} of {len(idx):,} sampled cells map whole ({keep.mean():.1%})")
    if keep.sum() < 1000:
        raise typer.Exit("fewer than 1,000 cells map: wrong chain, or the stores are on other assemblies than it")
    rows = []
    src, dst = idx[keep], there[keep]
    order = np.argsort(dst)
    for a, b in pairs:
        x = np.asarray(ma[src, ja["ids"].index(a)], dtype=np.float32)
        y = np.empty(len(dst), dtype=np.float32)
        y[order] = np.asarray(mb[dst[order], jb["ids"].index(b)], dtype=np.float32)
        r = pearson(x, y)
        rows.append(dict(channel=a, other_channel=b, pearson=r))
        typer.echo(f"{a} | {b}: {r:.3f}")
    out.write_text(json.dumps(dict(store=store.name, other=other.name, chain=chain.name, sampled=int(len(idx)),
                                   mapped=int(keep.sum()), pairs=rows), indent=1))


if __name__ == "__main__":
    app()
