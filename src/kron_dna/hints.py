"""A head's hint for one batch (``KronGenomeConfig.xhead_hints``, ``KronGenome.x_hint``): a gene annotation carried
over from a relative (miniprot's or Liftoff's, as a label store of the same genome), which the genes head reads
beside the sequence and learns to keep, extend or reject.

The store is opened and read like the head's own labels (``xheads.open_store``; ``store.window(at, take, width,
flip)`` gives the window's rows with the strands swapped on a reverse-complemented row), so a hint needs no reader of
its own. :func:`make_hint` turns the rows of a batch into the tensor the model takes.

A measured track can be the hint as well (:class:`TrackHint`, ``track:STORE[:CHANNELS]``): RNA-seq coverage as a
guide for the genes head. Its hint is four channels whatever the store holds (the largest and the mean log1p signal
over the chosen channels, per strand), so one model reads any store's hint.
"""
from __future__ import annotations

import numpy as np
import torch

TRACK = "track:"                                      # an entry's prefix for a measured track as the hint
TRACK_IDS = ("sense_max", "sense_mean", "antisense_max", "antisense_mean")


class TrackHint:
    """A pre-binned track store (``xheads.BinnedTrackStore``) read as a hint: per base of a window, the largest and
    the mean log1p signal over the store's chosen channels, for the strand the window is read on (``_P`` channels of
    a forward window, their ``_M`` partners' values on a reverse-complemented one) and for the other strand, in that
    order (:data:`TRACK_IDS`). A channel without a strand suffix counts on both strands. A cell's value is repeated
    over its bases, so a window need not start on the store's grid (a cell the window covers in part gives its
    whole-cell mean).

    ``channels``: channel ids, or ids without the strand suffix (both strands of that sample); None: all. A channel
    whose source does not cover the window (``store.covered``) is left out of the summary; with none left the window
    has no hint (:meth:`window` gives None, as a genome without a store does). A base without reads is zero, which
    a covered channel measured, so it counts."""
    kind = "track_hint"

    def __init__(self, store, channels: list[str] | None = None) -> None:
        if getattr(store, "kind", "") != "tracks_binned":
            raise ValueError(f"a track hint needs a pre-binned track store (binned.json), not {getattr(store, 'kind', store)!r}")
        ids = list(store.ids)
        if channels:
            lost = [c for c in channels if not any(i == c or i in (c + "_P", c + "_M") for i in ids)]
            if lost:
                raise ValueError(f"track hint: the store has no channel {lost} ({len(ids)} channels, e.g. {ids[:4]})")
            cols = [k for k, i in enumerate(ids) if any(i == c or i in (c + "_P", c + "_M") for c in channels)]
        else:
            cols = list(range(len(ids)))
        self.store, self.ids, self.path = store, list(TRACK_IDS), store.path
        self.cols = np.asarray(cols, dtype=np.int64)             # the chosen channels' columns
        self.partner = np.asarray(store.swap)[self.cols]         # and the columns read for them on the reverse strand
        self.sense = np.array([not ids[k].endswith("_M") for k in cols], dtype=bool)
        self.antisense = np.array([not ids[k].endswith("_P") for k in cols], dtype=bool)
        self.channels = [ids[k] for k in cols]

    @property
    def total_bases(self) -> int:
        return self.store.total_bases

    def window(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray | None:
        """``[width, 4]`` float32 over bases ``at:at + take`` (zero past ``take``: padding), reversed with the
        strands swapped when ``flip``; None when no chosen channel covers the window."""
        from kron_dna import xheads as XH
        b = int(self.store.bin)
        if take <= 0:
            return None
        src = self.partner if flip else self.cols
        ok = np.asarray(self.store.covered(at, take), dtype=bool)[src]
        c0 = at // b
        cells = np.asarray(XH.read_rows(self.store.log1p, c0, -(-(at + take) // b)))
        if not ok.any() or not len(cells):
            return None
        vals = cells[:, src].astype(np.float32)                  # [cells, chosen]
        pooled = np.zeros((len(vals), len(TRACK_IDS)), dtype=np.float32)
        for g, members in enumerate((self.sense, self.antisense)):
            m = members & ok
            if m.any():
                pooled[:, 2 * g], pooled[:, 2 * g + 1] = vals[:, m].max(1), vals[:, m].mean(1)
        out = np.zeros((width, len(TRACK_IDS)), dtype=np.float32)
        cell = (at + np.arange(take)) // b - c0
        out[:take][cell < len(pooled)] = pooled[cell[cell < len(pooled)]]     # past the store's last cell: zero
        if flip:
            out[:take] = out[:take][::-1]
        return out


def open_hint(spec):
    """The hint store an option names: ``track:STORE[:CHANNELS]`` (a pre-binned track store as a
    :class:`TrackHint`; CHANNELS: ids joined by ``,``) or the path of a label store (``xheads.open_store``)."""
    from kron_dna import xheads as XH
    spec = str(spec)
    if not spec.startswith(TRACK):
        return XH.open_store(spec)
    rest = spec[len(TRACK):]
    path, colon, names = rest.rpartition(":")
    if not colon or "/" in names:                     # no channels given (a colon further left is the path's own)
        path, names = rest, ""
    if not path:
        raise ValueError(f"{spec!r}: give track:STORE or track:STORE:CHANNELS")
    return TrackHint(XH.open_store(path), [n for n in names.split(",") if n] or None)


def make_hint(rows: list, length: int, channels: int, drop: float = 0.0, rng: np.random.Generator | None = None,
              device=None) -> torch.Tensor:
    """``[B, channels + 1, length]`` float32 for ``x_hint``.

    ``rows[i]``: the hint store's window for row ``i``, ``[length, channels]`` (bool or 0/1, or a track hint's
    float values; already flipped like the labels), or None when the row's genome has no hint. The last channel is 1 over a row that carries a hint and 0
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
    head only, and one store per genome. STORE may be ``track:STORE[:CHANNELS]`` (:func:`open_hint`), kept whole."""
    head, stores = "", {}
    for item in items:
        name, eq, value = item.partition("=")
        if not eq or not name or not value:
            raise ValueError(f"--xhead-hint {item!r}: give NAME=STORE or NAME=GENOME:STORE")
        if head and name != head:
            raise ValueError(f"--xhead-hint: one head only ({head!r} and {name!r})")
        head = name
        genome, colon, path = value.partition(":")
        key, store = (genome, path) if colon and "/" not in genome and not value.startswith(TRACK) else (None, value)
        if key in stores:
            raise ValueError(f"--xhead-hint: two stores for {key or 'the primary genome'}")
        stores[key] = store
    return head, stores
