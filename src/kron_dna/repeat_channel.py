"""The repeat channel (``genome-train --repeat-channel``): what is read, and what the model is fed.

One implementation for training and for every scorer that feeds the channel, so a score is taken with the input the
model was trained on. ``repeat.u8`` lies beside a prepared genome's ``bases.u8`` and is laid out like it (one byte
per base at the same offset; 1 = lower-case, soft-masked base of the source FASTA, 0 elsewhere; written by
``scripts/kron_dna/prep_repeat.py``). The model reads it as reserved input channel
``genome.EXTRA_INPUT_CHANNELS["repeat"]`` (stem column ``genome.N_IN`` + that), as float, the stored values unchanged.

- :func:`open_flags`: the file of a genome directory (None when it has none).
- :func:`row_flags`: one row's flags, as ``genome-train`` reads them for a training window.
- :func:`extra_input`: the ``extra`` tensor ``KronGenome.forward`` takes, the flags in the repeat channel's column.
- :func:`window_flags`: the flags of ``chrom:lo-hi`` (a scorer's window, which may leave its contig), read through
  :func:`row_flags`.

A repeat is a repeat on either strand: for the reverse complement the flags are reversed, never swapped.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

FILE = "repeat.u8"


def open_flags(genome_dir: Path, n_bases: int):
    """``genome_dir``'s ``repeat.u8`` as a read-only memmap, or None when the genome has none. A file of another
    length than ``bases.u8`` (``n_bases``) is a ``ValueError``."""
    f = Path(genome_dir) / FILE
    if not f.is_file():
        return None
    mm = np.memmap(f, dtype=np.uint8, mode="r")
    if len(mm) != n_bases:
        raise ValueError(f"{f} holds {len(mm):,} values but bases.u8 {n_bases:,}")
    return mm


def row_flags(rep, sel, width: int, take: int, flip: bool) -> np.ndarray:
    """A row's flags ``[width]`` uint8: ``rep`` at ``sel`` (a slice of file offsets, or an index array for a window
    read across a circular genome's origin) in its first ``take`` values, zeros after them (the row's padding);
    reversed over those ``take`` when the row is read as its reverse complement (``flip``). ``rep`` None (a genome
    without the file, or a window whose channel is dropped): zeros."""
    from kron_dna.xheads import read_rows

    out = np.zeros(width, dtype=np.uint8)
    if rep is not None:
        out[:take] = read_rows(rep, sel.start, sel.stop) if isinstance(sel, slice) else rep[sel]
        if flip:
            out[:take] = out[:take][::-1].copy()
    return out


def extra_input(flags: torch.Tensor, n_in_extra: int, device) -> torch.Tensor:
    """``[B, n_in_extra, L]`` float32 on ``device`` for ``KronGenome.forward(extra=...)``: ``flags`` ``[B, L]`` in
    the repeat channel's column, zeros in the other reserved columns."""
    from kron_dna.genome import EXTRA_INPUT_CHANNELS

    if n_in_extra <= EXTRA_INPUT_CHANNELS["repeat"]:
        raise ValueError(f"the repeat channel is reserved input channel {EXTRA_INPUT_CHANNELS['repeat']}: "
                         f"the model has n_in_extra = {n_in_extra}")
    extra = torch.zeros(flags.shape[0], n_in_extra, flags.shape[-1], device=device)
    extra[:, EXTRA_INPUT_CHANNELS["repeat"]] = flags.to(device).float()
    return extra


def window_flags(contigs, rep, chrom: str, lo: int, hi: int) -> np.ndarray:
    """Flags ``[hi - lo]`` uint8 of bases ``lo:hi`` of ``chrom`` (0-based half-open), 0 outside every contig: the
    positions ``track_bench.X_codes`` reads from ``bases.u8`` (N outside), each contig's stretch through
    :func:`row_flags`. ``contigs``: the genome's ``contigs.parquet`` (chrom, start, end, offset)."""
    import polars as pl

    out = np.zeros(hi - lo, dtype=np.uint8)
    c = contigs.filter((pl.col("chrom") == chrom) & (pl.col("end") > lo) & (pl.col("start") < hi))
    for s, e, off in c.select("start", "end", "offset").iter_rows():
        a, b = max(s, lo), min(e, hi)
        out[a - lo:b - lo] = row_flags(rep, slice(off + (a - s), off + (b - s)), b - a, b - a, False)
    return out
