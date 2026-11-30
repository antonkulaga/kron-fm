"""Where a track from uniquely placed reads and the same track with the multiply placed reads disagree: a mask per
cell of a binned store that holds both versions of each track.

    uv run --with pyBigWig python scripts/kron_dna/multi_mask.py STORE BIGWIGS [--floor 8] [--enriched 2] [--ratio 2]

A read that fits several places of the genome equally well is either left out (the unique version, MAPQ >= 30) or
put at one of those places at random (the multi version). In duplicated sequence the two differ: the unique version
is empty where the signal truly is, the multi version spreads it over the copies. The store's channels pair by id:
``X`` with ``Xmulti``, ``X_P`` with ``Xmulti_P``. Per pair and cell (the store's grid) the signal of both files is
summed as read from the bigWigs, not from the store's clipped target:

- a count track (cut sites, 5' ends): in reads, the file's values over its smallest non-zero value (one read, also
  where the file is per million); the cell is marked when the larger version has ``--floor`` reads or more and is
  more than ``--ratio`` times the smaller;
- a ChIP over control track (assay with ``ChIP``): the cell's mean ratio; marked when the larger version is
  ``--enriched`` or more and more than ``--ratio`` times the smaller.

Writes ``STORE/multi_mask.u8`` (``[cells, pairs]``, 1 = the versions disagree) and ``STORE/multi_mask.json``: per
pair the ids, the unit, the share of cells marked, the share of the marked cells per chromosome, and how the reads
the multi version adds are spread over chromosomes.
"""
from __future__ import annotations

import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import typer

CHUNK = 1 << 23


def pairs_of(ids: list[str]) -> list[tuple[int, int]]:
    """(unique channel, multi channel) for every id that has a partner with ``multi`` before its strand suffix."""
    at = {x: i for i, x in enumerate(ids)}
    out = []
    for x, i in at.items():
        stem, strand = (x[:-2], x[-2:]) if x[-2:] in ("_P", "_M") else (x, "")
        if not stem.endswith("multi") and f"{stem}multi{strand}" in at:
            out.append((i, at[f"{stem}multi{strand}"]))
    return out


def differs(u: np.ndarray, m: np.ndarray, floor: float, ratio: float) -> np.ndarray:
    """Cells where the larger of the two is at least ``floor`` and more than ``ratio`` times the smaller."""
    hi, lo = np.maximum(u, m), np.minimum(u, m)
    return (hi >= floor) & (hi > ratio * lo)


def cell_sums(path: str, rows: list, total: int, b: int) -> tuple[np.ndarray, float]:
    """The signal of a bigWig summed per cell of the layout, and its smallest non-zero value."""
    import pyBigWig

    from kron_dna.prep.bigwig import ScanStats, Signed, scan

    bw = Signed(pyBigWig.open(path))
    s = np.zeros(-(-total // b), dtype=np.float64)
    least = np.inf
    for g0, x in scan(bw, rows, ScanStats(), CHUNK):
        x = np.maximum(x, 0)
        if (x > 0).any():
            least = min(least, float(x[x > 0].min()))
        k = (g0 + np.arange(len(x))) // b
        lo = int(k[0])
        s[lo:lo + int(k[-1]) - lo + 1] += np.bincount(k - lo, weights=x)
    bw.close()
    return s, least


def _one(a):
    return cell_sums(*a)


def by_chrom(weight: np.ndarray, rows: list, b: int) -> dict[str, float]:
    """Each chromosome's share of ``weight`` (per cell); a cell counts for the chromosome its first base is on."""
    tot, out = float(weight.sum()), {}
    for c, s, e, off in rows:
        out[c] = out.get(c, 0.0) + float(weight[off // b:(off + e - s + b - 1) // b].sum())
    return {c: round(v / tot, 4) for c, v in out.items()} if tot > 0 else {}


def main(store: Path, bigwigs: Path, floor: float = 8.0, enriched: float = 2.0, ratio: float = 2.0,
         workers: int = 6) -> None:
    import polars as pl

    from kron_core.paths import interim_dir

    j = json.loads((store / "binned.json").read_text())
    b, tracks = int(j["bin"]), j["tracks"]
    idx = pl.read_parquet(interim_dir("genome", j["genome"]) / "contigs.parquet").sort("offset")
    rows = [(r["chrom"], r["start"], r["end"], r["offset"]) for r in idx.iter_rows(named=True)]
    total = int((idx["end"] - idx["start"]).sum())
    pairs = pairs_of(j["ids"])
    assert pairs, "no channel has a multi partner"
    need = sorted({i for p in pairs for i in p})
    with get_context("spawn").Pool(min(workers, len(need))) as pool:
        got = dict(zip(need, pool.map(_one, [(str(bigwigs / f"{tracks[i]['file']}.bigWig"), rows, total, b)
                                              for i in need])))
    n = np.full(len(got[need[0]][0]), float(b))
    n[-1] = total - (len(n) - 1) * b
    mask, book = np.zeros((len(n), len(pairs)), dtype=np.uint8), []
    for k, (iu, im) in enumerate(pairs):
        chip = "ChIP" in tracks[iu]["assay"]
        if chip:
            u, m, at, unit = got[iu][0] / n, got[im][0] / n, enriched, "mean ChIP over control"
        else:
            u, m, at, unit = got[iu][0] / got[iu][1], got[im][0] / got[im][1], floor, "reads"
        d = differs(u, m, at, ratio)
        mask[:, k] = d
        entry = dict(unique=j["ids"][iu], multi=j["ids"][im], assay=tracks[iu]["assay"], unit=unit, floor=at,
                     ratio=ratio, cells_marked=int(d.sum()), share_marked=round(float(d.mean()), 5),
                     marked_by_chromosome=by_chrom(d.astype(np.float64), rows, b))
        if not chip:
            entry.update(reads_unique=float(u.sum()), reads_multi=float(m.sum()),
                         added_reads_by_chromosome=by_chrom(np.maximum(m - u, 0), rows, b),
                         added_reads_in_marked_cells=round(float(np.maximum(m - u, 0)[d].sum() /
                                                                 max(float(np.maximum(m - u, 0).sum()), 1.0)), 4))
        book.append(entry)
        typer.echo(f"{entry['unique']}: {entry['share_marked']:.3%} of cells marked")
    tmp = store / "multi_mask.u8.part"
    mask.tofile(tmp)
    tmp.rename(store / "multi_mask.u8")
    (store / "multi_mask.json").write_text(json.dumps(dict(
        shape=list(mask.shape), bin=b, genome=j["genome"], grid=j.get("grid"),
        meaning="1 = the unique and the multi version of the pair disagree in this cell", pairs=book), indent=1))


if __name__ == "__main__":
    typer.run(main)
