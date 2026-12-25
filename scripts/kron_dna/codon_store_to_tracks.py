"""A per-codon protein-feature store (prep_esm_atlas_codons.py) as a binned value store the JEPA's track table reads.

    uv run python scripts/kron_dna/codon_store_to_tracks.py CODON_STORE OUT_DIR [--bin 8] [--dims 64]
        [--held-out chr8,chr9 | --split SPLIT.u8]

Each codon's target is the one ``genome-train``'s codon head learns (``kron_dna.genome.protein_targets``): the
residue's sparse features through the fixed seeded projection to ``dims``, minus the mean over up to 300,000
training codons, normalised to length 1. A codon belongs to the cell of ``bin`` bases that holds its middle base
(the same cell read from either strand), and to its gene's strand. A cell's value is the mean of its codons'
vectors on that strand, not normalised again; a cell with no codon on a strand is NaN there, which the track table
reads as "nothing known" and gives no loss (``kron_dna.jtrack.TrackTable``).

Overlapping genes are not resolved, as the codon store does not resolve them: codons of two genes that fall in
one cell on one strand are averaged like any codons of a cell; on opposite strands they go to separate channels.
The record counts the codon rows that share their middle base and strand with another row, and the cells that
hold more codons on a strand than one reading frame can put there.

OUT_DIR (never an existing folder), a ``value_binned`` store (``kron_dna.xheads.ValueStore``):

- ``values.f16``  ``[cells, 2 * dims]`` float16, NaN = no codon: channel ``2 d`` is dimension ``d`` of the
  plus-strand genes (``esmcDD_plus``), ``2 d + 1`` of the minus-strand genes (``esmcDD_minus``); cell ``k`` is
  global bases ``[k * bin, (k + 1) * bin)`` of the genome's layout;
- ``known.u8``    ``[cells]``: 1 where a channel has a value (the table draws windows by it);
- ``values.json``: the record, with ``channel_mean`` and ``channel_sd`` over the known training cells (strand
  partners share them), by which the table standardises.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import typer

from kron_core.paths import interim_dir
from kron_dna import genome as G


def training_codons(mid: np.ndarray, contigs: pl.DataFrame, held_out: list[str], split: Path | None) -> np.ndarray:
    """``[codons]`` bool: the codons a run trains on, by the split file (code 1) or by chromosome."""
    if split is not None:
        return np.asarray(np.memmap(split, dtype=np.uint8, mode="r")[mid]) == 1
    keep = np.ones(len(mid), dtype=bool)
    for r in contigs.iter_rows(named=True):
        if r["chrom"] in held_out:
            a = int(r["offset"])
            keep &= ~((mid >= a) & (mid < a + int(r["end"]) - int(r["start"])))
    return keep


def cell_means(target: np.ndarray, cell: np.ndarray, minus: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Codon vectors ``[n, dims]`` as ``(cell [m], minus [m], mean [m, dims], codons [m])``: one row per cell and
    strand that holds a codon, cells ascending."""
    key = cell.astype(np.int64) * 2 + minus.astype(np.int64)
    order = np.argsort(key, kind="stable")
    key = key[order]
    start = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    count = np.diff(np.r_[start, len(key)])
    mean = np.add.reduceat(target[order].astype(np.float64), start, axis=0) / count[:, None]
    return key[start] // 2, (key[start] % 2).astype(bool), mean.astype(np.float32), count


def main(store: Path, out: Path, bin: int = 8, dims: int = 64,
         held_out: str = typer.Option("", help="chromosomes left out of the centre and the channel statistics, "
                                               "comma-separated (the source's held_out)"),
         split: Path = typer.Option(None, help="instead: a per-base split file, code 1 = training"),
         genome_dir: Path = typer.Option(None, help="the prepared genome's folder (default: the one the codon "
                                                    "store names)"),
         chunk: int = 1 << 22) -> None:
    if out.exists():
        raise typer.BadParameter(f"{out} exists: a store is never written over")
    t0 = time.time()
    cj = json.loads((store / "codons.json").read_text())
    n, k = int(cj["codons"]), int(cj["features_per_codon"])
    genome = genome_dir or interim_dir("genome", str(cj["genome"]))
    contigs = pl.read_parquet(genome / "contigs.parquet")
    fp = G.layout_fingerprint(contigs["chrom"], contigs["start"], contigs["end"], contigs["offset"])
    if cj.get("layout_sha256") and cj["layout_sha256"] != fp:
        raise typer.BadParameter(f"{store} was laid on another preparation of {cj['genome']}")
    total = int((contigs["offset"] + contigs["end"] - contigs["start"]).max())
    cells = -(-total // bin)
    pos = np.fromfile(store / "pos.i64", dtype=np.int64).reshape(n, 3)
    feat = np.memmap(store / "feat.u16", dtype=np.uint16, mode="r").reshape(n, k)
    val = np.memmap(store / "val.u8", dtype=np.uint8, mode="r").reshape(n, k)
    scale = np.fromfile(store / "scale.f32", dtype=np.float32)
    mid, minus = pos[:, 1], pos[:, 0] > pos[:, 2]            # reading order descends on the minus strand
    held = [c for c in held_out.split(",") if c]
    train = training_codons(mid, contigs, held, split)
    if not train.any():
        raise typer.BadParameter("no training codon")

    def tensors(idx):
        return (torch.from_numpy(feat[idx].astype(np.int64)), torch.from_numpy(np.asarray(val[idx])),
                torch.from_numpy(scale[idx]))

    tr = np.flatnonzero(train)
    tr = np.sort(np.random.default_rng(2026).choice(tr, min(300_000, len(tr)), replace=False))   # as genome-train
    centre = G.protein_centre(*tensors(tr), dims)
    target = np.empty((n, dims), dtype=np.float32)
    for a in range(0, n, 500_000):
        idx = slice(a, min(a + 500_000, n))
        target[idx] = G.protein_targets(*tensors(idx), dims, centre).numpy()
    cell, strand, mean, count = cell_means(target, mid // bin, minus)
    cell_train = np.zeros(len(cell), dtype=bool)             # a cell and strand with a training codon
    key = (mid // bin) * 2 + minus
    cell_train[np.searchsorted(cell * 2 + strand, np.unique(key[train]))] = True
    cm = mean[cell_train].astype(np.float64).mean(0)         # per dimension, both strands together
    cs = mean[cell_train].astype(np.float64).std(0)
    codon_key = mid * 2 + minus
    shared = int(len(codon_key) - len(np.unique(codon_key)))
    crowded = int((count > -(-bin // 3)).sum())

    out.mkdir(parents=True)
    col = np.arange(dims) * 2
    known = np.zeros(cells, dtype=np.uint8)
    known[cell] = 1
    known.tofile(out / "known.u8")
    with open(out / "values.f16", "wb") as f:
        for a in range(0, cells, chunk):
            b = min(a + chunk, cells)
            block = np.full((b - a, 2 * dims), np.nan, dtype=np.float16)
            lo, hi = np.searchsorted(cell, [a, b])
            rows, s = cell[lo:hi] - a, strand[lo:hi].astype(np.int64)
            block[rows[:, None], col[None, :] + s[:, None]] = mean[lo:hi].astype(np.float16)
            block.tofile(f)
    ids = [f"esmc{d:02d}_{s}" for d in range(dims) for s in ("plus", "minus")]
    plus_cells, minus_cells = np.unique(cell[~strand]), np.unique(cell[strand])
    info = dict(
        ids=ids, n_tracks=len(ids), bin=bin, cells=cells, genome=cj["genome"], total_bases=total,
        encoding=f"float16 per cell of {bin} bases and channel: the mean of the cell's codons' projected protein "
                 f"features (genome.protein_targets, {dims} dims, centred, each codon a unit vector), by the "
                 f"gene's strand; NaN where the strand has no codon in the cell",
        grid=f"cell k = global bases [k*{bin}, (k+1)*{bin}) of the genome's layout; a codon is in the cell of "
             f"its middle base",
        strand="stranded pairs by channel id (_plus: genes on the plus strand, _minus: on the minus strand)",
        source=cj.get("source"), codon_store=store.name, codon_layout_sha256=cj.get("layout_sha256"),
        protein_model="ESM C 6B (sparse-autoencoder features, ESM Atlas v1)" if "ESM C" in str(cj.get("source")) else None,
        dims=dims, centre=[float(v) for v in centre], centre_codons=int(len(tr)),
        held_out=held, split=split.name if split else None,
        codons=n, codons_training=int(train.sum()), transcripts=cj.get("transcripts"),
        codons_plus=int((~minus).sum()), codons_minus=int(minus.sum()),
        known_cells=int(known.sum()), known_cell_share=float(known.sum() / cells),
        known_cell_strands=int(len(cell)), cells_plus=int(len(plus_cells)), cells_minus=int(len(minus_cells)),
        cells_both_strands=int(len(np.intersect1d(plus_cells, minus_cells))),
        mean_codons_per_known_cell_strand=float(count.mean()),
        overlaps=dict(handling="not resolved: codons of overlapping genes in one cell and strand are averaged "
                               "together; opposite strands are separate channels",
                      codon_rows_sharing_middle_base_and_strand=shared,
                      cell_strands_with_more_codons_than_one_frame_holds=crowded),
        channel_mean=[float(cm[d]) for d in range(dims) for _ in range(2)],
        channel_sd=[float(cs[d]) for d in range(dims) for _ in range(2)],
        channel_stats="over the cells and strands with a training codon, both strands together per dimension",
        written=time.strftime("%F %T %Z"), seconds=round(time.time() - t0, 1))
    (out / "values.json").write_text(json.dumps(info, indent=1))
    typer.echo(json.dumps({k_: v for k_, v in info.items() if k_ not in ("ids", "centre", "channel_mean", "channel_sd")}))


if __name__ == "__main__":
    typer.run(main)
