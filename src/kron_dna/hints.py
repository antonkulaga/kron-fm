"""A head's hint for one batch (``KronGenomeConfig.xhead_hints``, ``KronGenome.x_hint``): a gene annotation carried
over from a relative (miniprot's or Liftoff's, as a label store of the same genome), which the genes head reads
beside the sequence and learns to keep, extend or reject.

The store is opened and read like the head's own labels (``xheads.open_store``; ``store.window(at, take, width,
flip)`` gives the window's rows with the strands swapped on a reverse-complemented row), so a hint needs no reader of
its own. :func:`make_hint` turns the rows of a batch into the tensor the model takes.
"""
from __future__ import annotations

import numpy as np
import torch


def make_hint(rows: list, length: int, channels: int, drop: float = 0.0, rng: np.random.Generator | None = None,
              device=None) -> torch.Tensor:
    """``[B, channels + 1, length]`` float32 for ``x_hint``.

    ``rows[i]``: the hint store's window for row ``i``, ``[length, channels]`` (bool or 0/1, already flipped like the
    labels), or None when the row's genome has no hint. The last channel is 1 over a row that carries a hint and 0
    otherwise, so "no annotation was projected here" and "no projection was made" differ. With ``drop``, a row's
    hint is withheld with that probability (training only: the head must still work alone, and a run can be
    scored with and without hints); a withheld row is all zeros, like a row without a store."""
    out = torch.zeros(len(rows), channels + 1, length, dtype=torch.float32)
    for i, r in enumerate(rows):
        if r is None or (drop > 0 and rng is not None and rng.random() < drop):
            continue
        a = np.asarray(r)
        if a.shape != (length, channels):
            raise ValueError(f"hint row {i} is {a.shape}, need ({length}, {channels})")
        out[i, :channels] = torch.from_numpy(a.astype(np.float32).T)
        out[i, channels] = 1.0
    return out if device is None else out.to(device)


def parse_options(items: list[str]) -> tuple[str, dict]:
    """``--xhead-hint`` entries -> (the head, {genome or None for the primary: store}). An entry is ``NAME=STORE``
    (the primary genome's hint) or ``NAME=GENOME:STORE`` (a further genome's, as ``--xhead-species`` names one); one
    head only, and one store per genome."""
    head, stores = "", {}
    for item in items:
        name, eq, value = item.partition("=")
        if not eq or not name or not value:
            raise ValueError(f"--xhead-hint {item!r}: give NAME=STORE or NAME=GENOME:STORE")
        if head and name != head:
            raise ValueError(f"--xhead-hint: one head only ({head!r} and {name!r})")
        head = name
        genome, colon, path = value.partition(":")
        key, store = (genome, path) if colon and "/" not in genome else (None, value)
        if key in stores:
            raise ValueError(f"--xhead-hint: two stores for {key or 'the primary genome'}")
        stores[key] = store
    return head, stores
