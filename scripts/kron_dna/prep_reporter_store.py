"""Reporter-assay activity of tested elements as a value store: per cell of the genome and cell line, the measured
activity of the element that covers it, unknown everywhere else.

    uv run python scripts/kron_dna/prep_reporter_store.py ELEMENTS.parquet OUT_DIR --name hg38 [--bin 32] \
        [--leave-out chr3,chr10,chr16]

``ELEMENTS.parquet`` has one row per (cell line, measured element): ``cell``, ``chrom``, ``start``, ``end`` (0-based,
half-open, on the genome ``--name``) and ``activity`` (``prep_lentimpra.py`` writes it: log2 of RNA over DNA). A
store cell ``[k * BIN, (k + 1) * BIN)`` takes an element's activity when the cell's middle base lies inside the
element; where several elements of one cell line cover a cell, their mean. Every other cell is NaN: the assay says
nothing there, and a head trained on the store (``xheads.ValueStore``, kind ``value_binned``) is not asked.

The elements of ``--leave-out`` chromosomes are not written, so no training window holds them; they stay in
``ELEMENTS.parquet`` for scoring. The held-out chromosomes of a run (chr8, chr9) are written: a run never trains on
their windows and scores the head there.

What the number is: the activity of a 200-base element in a reporter, placed on the genome where the element sits. A
head reads the element in its genomic context, which the assay removed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import typer


def cells_of(start: int, end: int, lay: tuple, bin: int) -> np.ndarray:
    """The store cells whose middle base lies in ``[start, end)`` of one chromosome with placed stretches ``lay``
    (starts, ends, global offsets; sorted): empty when the element is in none of them."""
    s, e, off = lay
    k = int(np.searchsorted(s, start, side="right")) - 1
    if k < 0 or start >= e[k]:
        return np.zeros(0, dtype=np.int64)
    g0, g1 = int(off[k]) + start - int(s[k]), int(off[k]) + min(end, int(e[k])) - int(s[k])
    first = -(-(g0 - bin // 2) // bin)                 # the first cell whose middle, k * bin + bin // 2, is >= g0
    last = (g1 - 1 - bin // 2) // bin                  # the last whose middle is < g1
    return np.arange(max(first, 0), last + 1, dtype=np.int64)


def fill(rows, ids: list[str], layout: dict, cells: int, bin: int) -> tuple[np.ndarray, dict]:
    """``[cells, len(ids)]`` float32 of mean activity per cell and cell line (NaN: nothing measured) from ``rows`` of
    (cell line, chrom, start, end, activity), and per cell line the elements placed and those off the layout."""
    tot = np.zeros((cells, len(ids)), dtype=np.float64)
    cnt = np.zeros((cells, len(ids)), dtype=np.int32)
    at = {c: i for i, c in enumerate(ids)}
    placed, missed = dict.fromkeys(ids, 0), dict.fromkeys(ids, 0)
    for cell, chrom, start, end, activity in rows:
        ks = cells_of(int(start), int(end), layout[chrom], bin) if chrom in layout else np.zeros(0, dtype=np.int64)
        ks = ks[ks < cells]
        if not len(ks):
            missed[cell] += 1
            continue
        tot[ks, at[cell]] += float(activity)
        cnt[ks, at[cell]] += 1
        placed[cell] += 1
    out = np.full((cells, len(ids)), np.nan, dtype=np.float32)
    known = cnt > 0
    out[known] = (tot[known] / cnt[known]).astype(np.float32)
    return out, dict(placed=placed, missed=missed, overlapped={c: int((cnt[:, i] > 1).sum()) for c, i in at.items()})


def main(elements: Path, out: Path, name: str = "hg38", bin: int = 32,
         leave_out: str = typer.Option("chr3,chr10,chr16", help="chromosomes whose elements are not written "
                                       "(kept for scoring a run trained on the store)")) -> None:
    import polars as pl

    from kron_core.paths import interim_dir

    idx = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet").sort("chrom", "start")
    total = int((idx["end"] - idx["start"]).sum())
    cells = -(-total // bin)
    layout = {(c[0] if isinstance(c, tuple) else c): (p["start"].to_numpy(), p["end"].to_numpy(), p["offset"].to_numpy())
              for c, p in idx.partition_by("chrom", as_dict=True).items()}
    left = [c.strip() for c in leave_out.split(",") if c.strip()]
    t = pl.read_parquet(elements).select("cell", "chrom", "start", "end", "activity").drop_nulls()
    kept = t.filter(~pl.col("chrom").is_in(left))
    ids = sorted(kept["cell"].unique().to_list())
    values, counts = fill(kept.iter_rows(), ids, layout, cells, bin)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "values.f16"
    mm = np.memmap(f"{dst}.part", dtype=np.float16, mode="w+", shape=(cells, len(ids)))
    for a in range(0, cells, 1 << 22):
        mm[a:a + (1 << 22)] = values[a:a + (1 << 22)]
    mm.flush()
    del mm
    os.replace(f"{dst}.part", dst)
    known = np.isfinite(values)
    stats = {c: dict(elements=counts["placed"][c], off_layout=counts["missed"][c],
                     cells_with_several=counts["overlapped"][c], known_cells=int(known[:, i].sum()),
                     mean=round(float(np.nanmean(values[:, i])), 4), sd=round(float(np.nanstd(values[:, i])), 4))
             for i, c in enumerate(ids)}
    (out / "values.json").write_text(json.dumps(dict(
        ids=ids, n_tracks=len(ids), bin=bin, cells=cells, genome=name, total_bases=total, source=str(elements),
        left_out=left, left_out_elements=t.height - kept.height, channels=stats,
        encoding="float16 per cell: the activity of the tested element over the cell's middle base (the mean where "
                 "several cover it), NaN where no element was tested"), indent=1))
    typer.echo(f"wrote {out / 'values.json'}: {len(ids)} cell lines, {cells:,} cells of {bin} bp, "
               f"{t.height - kept.height:,} elements on {'+'.join(left) or 'no chromosome'} left out")
    for c, s in stats.items():
        typer.echo(f"  {c}: {s['elements']:,} elements on {s['known_cells']:,} cells, activity mean {s['mean']} sd "
                   f"{s['sd']}, {s['off_layout']} off the layout, {s['cells_with_several']:,} cells under several")


if __name__ == "__main__":
    typer.run(main)
