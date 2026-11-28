"""Anchor cells of a pull-down contact store (ChIA-PET, PLAC-seq, HiChIP built by ``prep_hic.py --norm NONE``).

    uv run python scripts/kron_dna/contact_anchors.py STORE [STORE ...] [--fold 3.0]

Such a map holds contacts that touch the pulled-down protein, so a cell's reads in the band say how strongly it
was pulled down. Per store this writes ``coverage.f32`` ``[cells]`` (the raw counts of all pairs within reach that
the cell is an end of; the store keeps observed / expected, so counts = value x the expected curve; NaN for a masked
cell) and ``anchors.u8`` ``[cells]``: 1 where the coverage is at least ``--fold`` times the median over unmasked
cells. A loss counted only on rows of anchor cells sees the contacts the assay measured and not the empty rest.
``anchors.json`` has the fold, the median, and the share of cells and of counts in anchors.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer


def coverage(values: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Counts per cell from ``values`` ``[cells, diagonals]`` (observed / expected, row i column d = the pair
    (i, i + d)); a pair counts for both its cells, the diagonal once. NaN where the cell is masked."""
    counts = np.nan_to_num(values.astype(np.float64)) * expected
    cells, diags = counts.shape
    out = counts.sum(1)
    for d in range(1, min(diags, cells)):
        out[d:] += counts[:cells - d, d]
    out[np.isnan(values[:, 0])] = np.nan
    return out


def anchors(cov: np.ndarray, fold: float) -> tuple[np.ndarray, float]:
    median = float(np.nanmedian(cov))
    return (np.nan_to_num(cov) >= fold * median) & (median > 0), median


def main(stores: list[Path], fold: float = 3.0) -> None:
    import polars as pl

    for store in stores:
        info = json.loads((store / "hic.json").read_text())
        values = np.memmap(store / "contacts.f16", dtype=np.float16, mode="r", shape=(info["cells"], info["diagonals"]))
        expected = np.fromfile(store / "expected.f32", dtype=np.float32).astype(np.float64)
        cov = np.full(info["cells"], np.nan)
        for r in pl.read_parquet(store / "chroms.parquet").iter_rows(named=True):       # a pair never crosses chromosomes
            a, b = r["offset"], r["offset"] + r["cells"]
            cov[a:b] = coverage(np.asarray(values[a:b]), expected)
        mask, median = anchors(cov, fold)
        cov.astype(np.float32).tofile(store / "coverage.f32")
        mask.astype(np.uint8).tofile(store / "anchors.u8")
        seen = ~np.isnan(cov)
        book = dict(fold=fold, median=median, anchor_cells=int(mask.sum()), cells_share=float(mask.sum() / max(seen.sum(), 1)),
                    counts_share=float(np.nansum(cov[mask]) / max(np.nansum(cov), 1e-12)))
        (store / "anchors.json").write_text(json.dumps(book, indent=1))
        typer.echo(f"{store.name}: {book}")


if __name__ == "__main__":
    typer.run(main)
