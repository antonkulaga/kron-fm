"""A JEPA of its own across genome and tracks (DECISIONS D11; Anton, 18 Dec 2026: "Proper JEPA should deal with
genomics and tracks and not synthetic things like loss of the main model").

Three parts, trained together from random weights, with no supervised head, no U-Net decoder and no hidden-base loss:

- a DNA encoder (any module ``[B, L] base codes -> [B, cells, d]``; :func:`dna_states` runs a ``KronGenome``'s
  convolution tower and KronLSTM core and stops there);
- a track encoder (:class:`TrackEncoder`) that turns the measured tracks of the window, a table ``[cells, channels]``
  read from the pre-binned track stores (:class:`TrackTable`), into one state per cell;
- a predictor (:class:`Predictor`) from the DNA states to the track encoder's states, and a linear embedding of the
  DNA states into the same space (:class:`Embedding`), which is where the DNA side is regularised.

The loss (:func:`jtrack_loss`) is the squared distance between the predicted and the measured track state, plus an
anti-collapse regulariser on each side (on the DNA embedding and on the track state; the prediction itself is free): moment terms that hold the states' mean, spread and covariance (VICReg's,
:func:`moments`; they have a gradient from anywhere), SIGReg on the standardised states for the shape of their
distribution (LeJEPA's Epps-Pulley test of random 1-D projections against N(0, 1); alone it is flat at collapse and
on a far shared mean: the first two trials lost the track states that way) and SADL's supply term (Sun et al., arXiv:2611.21596; their code is MIT, github.com/zju3dv/SADL,
read at dc19e23; this is our own short form of their eq. 3-10). SADL compares what the regularised endpoint asks for
(``demand``) with what the encoder's output carries between samples (``supply``) and pushes only while supply is the
smaller; it sees a shared mean and a flat direction, which a regulariser on centred, scaled states does not.

The control (``track_kind="fixed"``) replaces the learned track encoder by a fixed random projection of the tracks,
standardised by running statistics: a target that cannot collapse and that is close to what supervised track heads
already learn. A learned track encoder has to beat it, or it adds nothing.
"""
from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kron_dna import xheads as XH


# --------------------------------------------------------------------------------------------------------- config

@dataclass
class JTrackConfig:
    channels: list = field(default_factory=list)   # channels per store, in the table's order
    stores: list = field(default_factory=list)     # their names (for the record)
    signed: list = field(default_factory=list)     # per store: its columns are signed and already standardised
                                                   # (per-CpG methylation), so they skip log1p and the running
                                                   # statistics; empty: none
    d_dna: int = 384            # width of the DNA encoder's states
    d_z: int = 128              # width of the shared space (track states and their predictions)
    cell: int = 64              # bases per cell: the DNA encoder's step
    sub: int = 1                # table cells per encoder cell (a 32-base table under a 64-base encoder: 2)
    track_kind: str = "conv"    # "conv": learned (a linear map of all channels, then convolutions along the genome);
                                # "core": merged (Anton 651854373): a linear map of all channels into the DNA
                                # encoder's own core, which then reads the tracks with the weights it reads DNA with;
                                # "fixed": the control, a fixed random projection;
                                # "kronlstm": learned, as conv, with track_layers bidirectional KronLSTM blocks of
                                # the encoder's own in place of the convolutions (Anton, 20 Dec: "Which is the
                                # weakest, track encoder? Can we use KronLSTM there"; "core" shares the DNA
                                # encoder's weights, this one has its own, at conv's width, as astra asked for
                                # the comparison)
    track_width: int = 256
    track_layers: int = 3       # conv: residual blocks, kernel 5, dilations 1, 2, 4, ...; kronlstm: blocks
    track_heads: int = 8        # kronlstm: heads per block; track_width / track_heads must lie in [16, 256]
    pred_hidden: int = 512      # mlp: width of the hidden layers
    pred_layers: int = 2        # mlp: hidden layers of the per-cell predictor; 0: one linear map d_dna -> d_z
    pred_kind: str = "mlp"      # "mlp": per cell, the two lines above; "kronlstm": the predictor reads along the
                                # window (Anton, 20 Dec: "Can we use KronLSTM there"; the trainer's experiment D): a
                                # linear map to pred_width, pred_blocks bidirectional KronLSTM blocks with weights
                                # of their own, each row its own segment, a norm and a linear map to d_z
    pred_width: int = 128       # kronlstm: the blocks' width. Narrow by default, so that what the prediction
                                # needs still has to be in the DNA encoder's states
    pred_blocks: int = 2        # kronlstm: the number of blocks
    pred_heads: int = 4         # kronlstm: heads per block; pred_width / pred_heads must lie in [16, 256]
    seed: int = 0               # of the fixed projection
    desc_width: int = 0         # described tracks (D48; conv and kronlstm): the width of a track's description.
                                # 0: off, the first layer is the linear map of all channels, as every run so far;
                                # more: the first layer is built from the drawn tracks' descriptions
                                # (:class:`DescribedInput`) and the predictor is told what was drawn
    desc_fields: list = field(default_factory=list)   # described tracks: the description's fields, in order
    desc_text: int = 0          # described tracks: the width of the tracks' fixed text vectors (a file with one
                                # vector per track, :func:`read_description_vectors`). 0: none, a description is
                                # the sum of its fields' vectors alone, as every run before the option

    def to_dict(self) -> dict:
        return asdict(self)


def filled(saved: dict) -> dict:
    """A saved :class:`JTrackConfig` with every field it was written without at that field's default: what a
    resume compares with the settings asked now. A checkpoint from before an option existed was trained with the
    option's default, so it is the same run, where comparing the dicts as saved refused it (found 20 Dec 2026,
    the day ``pred_kind`` and ``track_heads`` were added)."""
    return JTrackConfig(**saved).to_dict()


# ---------------------------------------------------------------------------------------------------------- data

class CpgSites:
    """Methylation per CpG (Anton, 18 Dec: "for bisulfite we have to go 1bp level", "per CpG as it is important
    for aging"): a folder with ``cpg.json`` (``ids``), ``pos.i64`` (each site's cytosine as a base of the genome's
    layout, increasing) and ``values.f16`` (``[sites, profiles]``, the methylated fraction, NaN = no value), as
    dna-builder's single-CpG store of the Wreath compendium. The table reads a site as its fraction standardised
    by its profile's genome mean and spread (from a sample of sites at opening), so a base without a CpG, or a
    site a profile did not measure, is 0: neither methylated nor unmethylated."""
    kind = "cpg_sites"

    def __init__(self, path: str | Path, sample: int = 200_000) -> None:
        path = Path(path)
        meta = json.loads((path / "cpg.json").read_text())
        self.ids = list(meta["ids"])
        self.pos = np.memmap(path / "pos.i64", dtype=np.int64, mode="r")
        self.values = np.memmap(path / "values.f16", dtype=np.float16, mode="r").reshape(len(self.pos), len(self.ids))
        n, chunk = len(self.pos), 2000                      # the sample: runs of sites spread over the genome
        starts = np.linspace(0, max(n - chunk, 0), max(sample // chunk, 1)).astype(np.int64)
        got = np.concatenate([np.asarray(self.values[a:a + chunk], dtype=np.float32) for a in starts])
        self.mean = np.nanmean(got, axis=0).astype(np.float32)
        self.std = np.maximum(np.nanstd(got, axis=0), 0.05).astype(np.float32)

    def sites(self, at: int, length: int, flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """``(at_base [k], z [k, profiles] float32)``: the window's sites as bases of the window and their
        standardised fractions (0 where not measured). ``flip``: the other strand, where a site's cytosine is
        the base after it; a site whose partner falls outside the window is dropped."""
        return cpg_sites_of(self, at, length, flip)


def cpg_sites_of(st, at: int, length: int, flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.searchsorted(st.pos, [at, at + length])
    base = np.asarray(st.pos[a:b]) - at
    v = np.asarray(st.values[a:b], dtype=np.float32)
    z = np.where(np.isnan(v), 0.0, (v - st.mean) / st.std).astype(np.float32)
    if flip:
        base = length - 2 - base
        keep = base >= 0
        base, z = base[keep], z[keep]
    return base, z


def value_consts(st, sample: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    """``(mean [T], std [T])`` float32 of a value store's channels over their known cells, by which the table
    standardises them: the store's own record where it carries them (``channel_mean`` and ``channel_sd`` in
    ``values.json``, as ``codon_store_to_tracks.py`` writes them, from every known training cell), else from a
    sample of the store's rows. A channel with no known cell in the sample keeps mean 0 and spread 1. Strand
    partners share one mean and one spread, so a flipped window reads in the same units."""
    path = getattr(st, "path", None)
    rec = json.loads((Path(path) / "values.json").read_text()) if path and (Path(path) / "values.json").exists() else {}
    c = len(st.ids)
    if len(rec.get("channel_mean") or []) == c and len(rec.get("channel_sd") or []) == c:
        mean, std = np.asarray(rec["channel_mean"], dtype=np.float64), np.asarray(rec["channel_sd"], dtype=np.float64)
    else:
        n, chunk = st.fraction.shape[0], 2000
        starts = np.linspace(0, max(n - chunk, 0), max(sample // chunk, 1)).astype(np.int64)
        got = np.concatenate([np.asarray(st.fraction[a:a + chunk], dtype=np.float64) for a in np.unique(starts)])
        known = np.isfinite(got)
        k = known.sum(0)
        tot = np.where(known, got, 0.0).sum(0)
        mean = np.where(k > 0, tot / np.maximum(k, 1), 0.0)
        var = np.where(known, (got - mean) ** 2, 0.0).sum(0) / np.maximum(k, 1)
        std = np.where(k > 1, np.sqrt(var), 1.0)
    swap = np.asarray(st.swap)
    mean, std = (mean + mean[swap]) / 2, (std + std[swap]) / 2
    return mean.astype(np.float32), np.maximum(std, 1e-3).astype(np.float32)


def split_known(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A table that holds unknown cells (NaN, :meth:`TrackTable.read` of a value store) as ``(x with 0 there, known
    bool of x's shape)``. 0 is the channel's mean over its known cells, since value columns come standardised."""
    known = torch.isfinite(x)
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), known


_CELL_FDS: dict = {}
_CELL_LOCK = threading.Lock()
_CELL_POOL: dict = {}
CELL_READERS = 32      # channel files read at once: on a network file system a read waits for the server, not the disk


def _fd_room() -> int:
    """How many descriptors of per-channel files a process keeps open: half of what it may open."""
    try:
        import resource

        return max(64, int(resource.getrlimit(resource.RLIMIT_NOFILE)[0]) // 2)
    except (ImportError, ValueError, OSError):
        return 256


def read_cell_file(path: str, a: int, n: int, dtype=np.float16) -> np.ndarray:
    """Cells ``a:a + n`` of one channel's own file (a flat array, one value per store cell: a pre-binned store's
    ``cells/<file>.target.f16``), read with ``os.pread`` at their offset, as :func:`kron_dna.xheads.read_rows`
    reads the table. A window of one channel is a few kilobytes, where the same window of the store's table is
    every channel's. The descriptor stays open (one per file and process, up to half the process's limit; past
    that a file is opened for the read and closed). A file that ends before the window is an error: the full
    table and the channel's file would then disagree on what the cells are."""
    size = np.dtype(dtype).itemsize
    key = (os.getpid(), path)
    fd = _CELL_FDS.get(key)
    own = False
    if fd is None:
        with _CELL_LOCK:
            fd = _CELL_FDS.get(key)
            if fd is None:
                fd = os.open(path, os.O_RDONLY)
                if len(_CELL_FDS) < _fd_room():
                    _CELL_FDS[key] = fd
                else:
                    own = True
    try:
        want, at = n * size, a * size
        buf = os.pread(fd, want, at)
        while len(buf) < want:
            more = os.pread(fd, want - len(buf), at + len(buf))
            if not more:
                raise OSError(f"{path}: ends before cell {a + n}")
            buf += more
    finally:
        if own:
            os.close(fd)
    return np.frombuffer(buf, dtype=dtype)


def read_cell_files(paths: list, a: int, n: int, out: np.ndarray) -> None:
    """``out[:, j]`` = cells ``a:a + n`` of ``paths[j]`` (:func:`read_cell_file`), :data:`CELL_READERS` files at a
    time when there are many. Measured on the cluster's parallel file system (28 Dec 2026, a busy evening): a
    read of 8 kB from one channel's file took 85 ms whether or not it had been read before, so 256 channels one
    after another are 56 s a window and sixteen at a time 6 s; the reads release the interpreter's lock. On
    30 Dec, on the store of 18,711 channels: 31.7 s one at a time, 2.2 s sixteen at a time, 1.4 s thirty-two at
    a time, the same for a window of 131,072 bases and of a megabase (the table in :func:`drawn_route`)."""
    def one(j: int) -> None:
        out[:, j] = read_cell_file(paths[j], a, n)

    if len(paths) < 8 or CELL_READERS <= 1:
        for j in range(len(paths)):
            one(j)
        return
    pool = _CELL_POOL.get(os.getpid())                # one pool a process, whichever worker thread asks
    if pool is None:
        with _CELL_LOCK:
            pool = _CELL_POOL.get(os.getpid())
            if pool is None:
                from concurrent.futures import ThreadPoolExecutor

                pool = _CELL_POOL[os.getpid()] = ThreadPoolExecutor(CELL_READERS, thread_name_prefix="cells")
    list(pool.map(one, range(len(paths))))            # the list raises a reader's error here


DRAWN_FROM = "auto"    # where a window's drawn channels are read: "auto" (:func:`drawn_route`), "cells", "table"
TABLE_WAIT_S = 1.0     # one contiguous cold read of a store's table: seconds before the bytes come,
TABLE_BYTES_S = 375e6  # and bytes a second after that
CELL_ROUND_S = 0.18    # one round of CELL_READERS cold reads, each a window of one channel's own file: seconds
TABLE_GAIN = 1.25      # the table is taken when it is this many times faster, not on a tie


def drawn_route(table_bytes: int, channels: int, has_table: bool = True, has_cells: bool = True) -> str:
    """``"table"`` or ``"cells"``: where the ``channels`` drawn for one window are read from. ``table``: the
    window's whole rows of the store's table in one contiguous read (``table_bytes`` = rows x all the store's
    channels x 2), the drawn columns then taken in memory; ``cells``: each drawn channel's own file
    (:func:`read_cell_files`, :data:`CELL_READERS` at a time).

    Measured 30 Dec 2026, 09:23 to 09:51, on the GTEx per-sample store (18,711 channels at 32 bases, on the
    cluster's parallel file system, a 2080 Ti node, four cores), 256 channels drawn, 20 random positions for each
    line, nothing read before, seconds a window at the median (smallest to largest):

    ====================================  =====================  =====================
    route                                 131,072 bases          1,048,576 bases
    ====================================  =====================  =====================
    channel files, one at a time          31.68 (24.50 - 37.22)  30.03 (24.65 - 41.28)
    channel files, 16 at a time            2.23 (1.93 - 2.69)     2.31 (1.88 - 4.63)
    channel files, 32 at a time            1.40 (1.11 - 1.85)     1.41 (1.12 - 2.48)
    table rows in one read, columns taken  1.40 (0.56 - 2.52)     4.26 (2.20 - 13.60)
    the same bytes as 16 reads at once     1.33 (0.65 - 2.77)     4.46 (2.25 - 13.23)
    ====================================  =====================  =====================

    The table's window is 153 MB and 1,226 MB (taking the 256 columns from it: 0.01 and 0.10 s of the above),
    the channel files' 2 MB and 17 MB. A channel file's read waits for the server whatever its length (0.12 s
    alone, 0.18 s for a round of 32 at once), so its route costs the same at both lengths; the table's costs
    by the byte, about 1.0 s and then 375 MB a second (the line through its two medians). On the evening of
    28 Dec the same file system gave a table 20 MB a second and 256 channel files, eight at a time, in 6 s.

    The rule is those numbers: the table's time is ``TABLE_WAIT_S + table_bytes / TABLE_BYTES_S``, the channel
    files' ``ceil(channels / CELL_READERS) * CELL_ROUND_S``, and the table is taken when it is faster by
    :data:`TABLE_GAIN` (a quarter) or more: on a tie the channel files, which hold 73 times fewer bytes in memory
    here and spread less from window to window. For this store that is the channel files at both lengths (1.40
    against 1.40 s, and 1.41 against 4.26 s); the table is the route of a store with fewer channels (256 drawn of
    up to about 6,900 at 131,072 bases, of up to about 870 at a megabase, 32-base cells); 192 drawn channels
    or fewer are quicker from their own files whatever the table's size.

    A route the store does not have is not taken (``has_table``: the finished ``target.f16``; ``has_cells``:
    the channel files), and :data:`DRAWN_FROM` set to ``"cells"`` or ``"table"`` takes that route wherever the
    store has it."""
    if not (has_table and has_cells):
        return "table" if has_table else "cells"
    if DRAWN_FROM in ("cells", "table"):
        return DRAWN_FROM
    by_table = TABLE_WAIT_S + table_bytes / TABLE_BYTES_S
    by_cells = math.ceil(channels / max(CELL_READERS, 1)) * CELL_ROUND_S
    return "table" if by_table * TABLE_GAIN < by_cells else "cells"


def whole_rows_of(st):
    """The finished table of a pre-binned store (``target.f16``, the memmap the whole read goes through), or None
    when there is no such file to read rows from (a stand-in's array; a table not yet assembled or taken away)."""
    t = getattr(st, "target", None)
    fn = getattr(t, "filename", None)
    return t if isinstance(t, np.memmap) and fn is not None and os.path.exists(fn) else None


class ChannelDraw:
    """Which channels of one large store a step reads (Anton, 28 Dec 2026: a store of 19,214 RNA-seq samples;
    a window of all of them is 157 MB at 131,072 bases and 1.2 GB at a megabase). ``count`` channels are drawn
    anew for each window; the others are left unread, read zero and count as not covered in that step, which
    is what a channel whose source does not cover the window already is.

    - A channel and its strand partner (ids ending ``_P`` and ``_M``, the store's ``swap``) are one unit and
      are drawn together; an unstranded channel is a unit of its own. Units are drawn without replacement,
      each with the same chance: ``count`` channels are ``round(count * units / channels)`` units, so a store
      of pairs gives ``count / 2`` pairs and an unstranded store ``count`` channels, the same number each step.
    - A channel the store's record marks as masked (a ``masked`` entry of its track, as the stores with held-out
      biosamples carry) is never drawn, and neither is its strand partner.
    - ``by``: a field of the store's ``samples.json`` (``channels``: one row per channel, in the store's order;
      ``biosample_term``, a tissue). The draw then goes round the field's values: one unit of each value, in a
      random order, then a second of each, until the count is reached, so a step sees as many values as it has
      room for and a value with few channels is not crowded out by one with thousands.

    The drawn channels are read from the store's per-channel files (``cells/<file>.target.f16``, named by the
    track's ``file``), which the store's builder leaves beside the table; a store without them cannot draw.
    Where the window's whole rows of the table are the faster read, they are read instead and the drawn columns
    taken from them (:func:`drawn_route`): the same values either way."""

    def __init__(self, st, name: str, count: int, by: str | None = None) -> None:
        if getattr(st, "kind", "") != "tracks_binned" or not getattr(st, "path", None):
            raise ValueError(f"{name}: channels are drawn from a pre-binned track store on disk")
        if int(count) < 1:
            raise ValueError(f"{name}: draw {count}: at least one channel")
        path = Path(st.path)
        tracks = json.loads((path / "binned.json").read_text()).get("tracks") or []
        c = len(st.ids)
        if len(tracks) != c:
            raise ValueError(f"{name}: its record names {len(tracks)} tracks for {c} channels")
        files = [str(t.get("file") or "") for t in tracks]
        there = {e.name for e in os.scandir(path / "cells")} if (path / "cells").is_dir() else set()
        missing = [f for f in files if f"{f}.target.f16" not in there]
        if missing:
            raise ValueError(f"{name}: {len(missing)} of {c} channels have no file of their own in {path.name}/cells "
                             f"(first: {missing[:3]}): such a store is read whole, it cannot draw")
        self.name, self.count, self.by = name, int(count), by
        self.paths = [str(path / "cells" / f"{f}.target.f16") for f in files]
        self.masked = np.array([bool(t.get("masked")) for t in tracks], dtype=bool)
        swap = np.asarray(st.swap, dtype=np.int64)
        first = np.flatnonzero(np.arange(c) <= swap)                    # a unit's first channel
        first = first[~(self.masked[first] | self.masked[swap[first]])]
        if not len(first):
            raise ValueError(f"{name}: every channel is masked in its record: nothing to draw")
        self.first, self.second = first, swap[first]                    # second == first: unstranded
        paired = self.second != self.first
        self.eligible = int(len(first) + paired.sum())                  # channels that can be drawn
        self.take = int(min(len(first), max(1, round(self.count * len(first) / self.eligible))))
        self.stratum, self.values = None, []
        if by:
            f = path / "samples.json"
            rows = json.loads(f.read_text()).get("channels") if f.exists() else None
            if not rows or len(rows) != c:
                raise ValueError(f"{name}: draw_by {by!r} needs samples.json with one row per channel "
                                 f"({0 if not rows else len(rows)} rows for {c} channels)")
            if any(r.get("id") not in (None, i) for r, i in zip(rows, st.ids)):
                raise ValueError(f"{name}: samples.json lists other channels than the store, or in another order")
            if not any(by in r for r in rows):
                raise ValueError(f"{name}: samples.json has no field {by!r}; it has {sorted(rows[0])}")
            labels = [str(rows[k].get(by, "")) for k in first]
            self.values = sorted(set(labels))
            at = {v: j for j, v in enumerate(self.values)}
            self.stratum = np.array([at[v] for v in labels], dtype=np.int64)

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        """The channels of one window, increasing; with every unit's partner, so the other strand reads the
        same channels."""
        n = len(self.first)
        if self.take >= n:
            u = np.arange(n)
        elif self.stratum is None:
            u = rng.choice(n, self.take, replace=False)
        else:
            # round the values: a unit's place within its own value (a random order), then a random order
            # among the units of one place; the first ``take`` of that order
            r = rng.random(n)
            order = np.lexsort((r, self.stratum))
            start = np.r_[0, np.flatnonzero(np.diff(self.stratum[order])) + 1]
            sizes = np.diff(np.r_[start, n])
            place = np.empty(n, dtype=np.float64)
            place[order] = np.arange(n) - np.repeat(start, sizes)
            u = np.argpartition(place + rng.random(n), self.take - 1)[:self.take]
        return np.unique(np.concatenate([self.first[u], self.second[u]]))

    def words(self) -> str:
        return (f"{self.name}: {self.take} of {len(self.first)} "
                + ("channels" if self.eligible == len(self.first) else "strand pairs or unstranded channels")
                + " drawn for each window"
                + (f", round the {len(self.values)} values of {self.by}" if self.by else "")
                + (f"; {int(self.masked.sum())} masked in the record, never drawn" if self.masked.any() else ""))
def unknown_reading(name: str, st, unknown: dict | str | None = None) -> str:
    """``"nan"`` or ``"zero"``: how a value store's cells without a value read in a :class:`TrackTable`.
    ``unknown`` decides where it names the store (a dict by store name, or one word for every value store);
    else the store's own record does: one that carries ``channel_mean`` and ``channel_sd`` for its channels
    (``codon_store_to_tracks.py``'s stores, known on few cells) reads NaN and gives no loss there, every other
    one reads 0 after standardising, as a methylation fraction does."""
    word = unknown.get(name) if isinstance(unknown, dict) else unknown
    if word is not None:
        if word not in ("nan", "zero"):
            raise ValueError(f"{name}: unknown cells read \"nan\" or \"zero\", not {word!r}")
        return word
    path = getattr(st, "path", None)
    f = Path(path) / "values.json" if path else None
    rec = json.loads(f.read_text()) if f is not None and f.exists() else {}
    c = len(st.ids)
    return "nan" if len(rec.get("channel_mean") or []) == c and len(rec.get("channel_sd") or []) == c else "zero"


def sparse_stats(st, sample: int = 2_000_000, chunk: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """``(mean [T], std [T])`` of a sparse store's known values, from ``sample`` rows in runs of ``chunk`` spread
    evenly over the store (the same rows at every opening). A channel with no known value in the sample gets 0
    and 1; the spread is never under 0.05."""
    n = int(st.fraction.shape[0])
    starts = np.unique(np.linspace(0, max(n - chunk, 0), max(min(sample, n) // chunk, 1)).astype(np.int64))
    tot = np.zeros(len(st.ids), dtype=np.float64)
    sq, cnt = tot.copy(), tot.copy()
    for a in starts:
        v = np.asarray(XH.read_rows(st.fraction, int(a), int(a) + chunk), dtype=np.float64)
        ok = np.isfinite(v)
        v = np.where(ok, v, 0.0)
        tot, sq, cnt = tot + v.sum(0), sq + np.square(v).sum(0), cnt + ok.sum(0)
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
    var = np.where(cnt > 1, sq / np.maximum(cnt, 1) - np.square(mean), 1.0)
    std = np.where(cnt > 1, np.sqrt(np.maximum(var, 0.0)), 1.0)
    return mean.astype(np.float32), np.maximum(std, 0.05).astype(np.float32)


class TrackTable:
    """The measured tracks of a window as one table: every channel of the given track stores, on cells of ``cell``
    bases. Two kinds of store are read: pre-binned ones (kind ``tracks_binned``,
    :class:`kron_dna.xheads.BinnedTrackStore`; one finer than the cell is averaged over it, a coarser one repeated)
    and per-base ones (kind ``tracks``, :class:`kron_dna.xheads.TrackStore`, as the NTv3 collection's sets for
    cattle and rat; averaged over the cell). Values are the stores' training targets (signal over the track's
    non-zero mean, soft-clipped: :func:`kron_dna.xheads.targets_of`).

    A third kind is known on few cells only: a value store (kind ``value_binned``,
    :class:`kron_dna.xheads.ValueStore`, NaN on disk where nothing is known; the per-codon protein features that
    ``codon_store_to_tracks.py`` writes are one). Its columns are signed and come standardised by the channel's
    mean and spread over its known cells (:func:`value_consts`), and a cell with no value reads **NaN**, per cell
    and column: the caller takes the mask from it (:func:`split_known`) and gives no loss there. ``has_unknown``
    says the table holds such a store, ``all_sparse`` that it holds nothing else.

    ``cell`` is the table's own cell, which may be finer than the DNA encoder's: a sharp assay is read at 32 bases
    (Anton, 18 Dec: ATAC at 32 bp or lower) while the encoder steps at 64; the model then takes ``sub`` table cells
    per encoder cell (:func:`fold_cells`).

    Three more kinds are read since 21 Dec (Anton, 20 Dec: the JEPA's tracks must be at least KronGenome's):
    ``fraction_binned`` (:class:`kron_dna.xheads.MethylStore`: the methylated fraction of a cell, unknown where it
    has too few reads) and ``value_binned`` (:class:`kron_dna.xheads.ValueStore`: one number on the cells that were
    measured, as missense scores, splice-site usage or reporter activity) are *sparse*: a known cell reads as its
    value standardised by the channel's genome mean and spread (from a sample at opening), an unknown one as 0,
    as a methylation site does; averaged over a coarser read bin, the mean is over the known cells alone. Their
    columns are ``signed``. ``binary`` (:class:`kron_dna.xheads.LabelStore`: 0/1 labels per base, as gene
    structure, reading frame and splice sites from an annotation) reads as the share of the cell's bases that
    carry the label, covered everywhere.

    A value store has a second reading, for one known on few cells only (the per-codon protein features that
    ``codon_store_to_tracks.py`` writes): its columns come standardised by the channel's mean and spread over
    its known cells (:func:`value_consts`), and a cell with no value reads **NaN**, per cell and column: the
    caller takes the mask from it (:func:`split_known`) and gives no loss there. Which reading a value store
    gets (:func:`unknown_reading`): ``unknown`` (``{store name: "nan" or "zero"}``, or one word for all) where
    it names the store; else ``"nan"`` for a store whose own record carries its constants (``channel_mean``
    and ``channel_sd`` in ``values.json``, which ``codon_store_to_tracks.py`` writes and no other builder
    does), and ``"zero"`` for every other one. ``sparse`` flags the stores read with NaN, ``has_unknown`` says
    the table holds one, ``all_sparse`` that it holds nothing else. (The two readings were written on two code
    lines, 21 and 25 Dec 2026, for the same kind of store; merged 2 Jan 2027, each keeps the stores it had.)

    ``draw`` (``{store name: channels}``): those stores give only a drawn subset of their channels to each window
    (:class:`ChannelDraw`; ``draw_by``: ``{store name: a field of its samples.json}``, or one field for all of
    them). The table keeps one column per channel as before: :meth:`draw` names a window's channels,
    :meth:`read` with them gives those alone (:meth:`_drawn`: from the store's per-channel files, or from the
    table's rows where that is faster), and leaves every other channel
    of such a store zero and not covered. Without ``draw`` nothing changes. :meth:`read_packed` gives the same
    window without the columns that were not read, so its size follows the drawn channels and not the store's
    (:class:`Packed`: what training holds until a step runs). :meth:`read_columns` reads any chosen
    columns, for a readout that scores channels a step did not draw."""

    KINDS = ("tracks_binned", "tracks", "cpg_sites", "fraction_binned", "value_binned", "binary")
    PER_BASE = ("tracks", "cpg_sites", "binary")
    SPARSE = ("fraction_binned", "value_binned")

    def __init__(self, stores: dict, cell: int = 64, finest: int | None = None, draw: dict | None = None,
                 draw_by: dict | str | None = None, draw_seed: int = 0, unknown: dict | str | None = None) -> None:
        """``finest``: read every store at its own resolution instead of the cell's (Anton, 18 Dec: "if we have
        finer resolution why do we make them larger"): a store binned finer than the cell keeps its bins, down to
        ``finest`` bases (a per-base store is averaged to that; 1 keeps single bases), and each cell's sub-bins
        are laid side by side, so a channel of a 8-base store gives cell / 8 columns. A store coarser than the cell
        is repeated as before. ``features`` then counts the columns per store; the default (None) gives one
        column per channel at the cell."""
        self.cell = int(cell)
        self.finest = None if finest is None else int(finest)
        self.names, self.stores = [], []
        for name, st in stores.items():
            kind = getattr(st, "kind", "")
            if kind not in self.KINDS:
                raise ValueError(f"{name}: a {kind or type(st).__name__} store is not a binned track store "
                                 f"or a per-base one")
            if kind in self.SPARSE and getattr(st, "pos", None) is not None:
                raise ValueError(f"{name}: a per-CpG store is opened as CpgSites (TrackTable.open does), "
                                 f"not as a store of cells")
            b = 1 if kind in self.PER_BASE else int(st.bin)
            if b <= 0 or (max(b, self.cell) % min(b, self.cell)):
                raise ValueError(f"{name}: bin {b} does not nest with the {self.cell}-base cell")
            self.names.append(name)
            self.stores.append(st)
        self.bins = [1 if st.kind in self.PER_BASE else int(st.bin) for st in self.stores]
        self.channels = [len(st.ids) for st in self.stores]
        # the bin each store is read at: the cell's, or its own between ``finest`` and the cell; methylation
        # sites keep single bases whatever ``finest`` says (a site is one base; its neighbours are other sites)
        self.read_bins = [self.cell if self.finest is None else 1 if st.kind == "cpg_sites"
                          else min(max(b, self.finest), self.cell) for st, b in zip(self.stores, self.bins)]
        self.signed = [st.kind == "cpg_sites" or st.kind in self.SPARSE for st in self.stores]
        # which of the signed stores are methylation (single sites or a binned fraction): a readout "of the
        # methylation" reads these alone; a value store (a reporter assay, a model's scores) is signed and is not
        self.methyl = [st.kind in ("cpg_sites", "fraction_binned") for st in self.stores]
        # a value store read with NaN on its unknown cells (unknown_reading): the other sparse stores read 0 there
        self.sparse = [st.kind == "value_binned" and unknown_reading(name, st, unknown) == "nan"
                       for name, st in zip(self.names, self.stores)]
        self.has_unknown, self.all_sparse = any(self.sparse), bool(self.sparse) and all(self.sparse)
        self.consts = {i: value_consts(st) for i, st in enumerate(self.stores) if self.sparse[i]}
        self.stats = [sparse_stats(st) if st.kind in self.SPARSE and not nan_ else None
                      for st, nan_ in zip(self.stores, self.sparse)]
        self._known: dict = {}
        for name, b, rb in zip(self.names, self.bins, self.read_bins):
            if self.cell % rb or (max(b, rb) % min(b, rb)):
                raise ValueError(f"{name}: read at {rb} bases, which does not nest with its bin {b} "
                                 f"and the {self.cell}-base cell")
        self.subs = [self.cell // rb for rb in self.read_bins]
        self.features = [c * k for c, k in zip(self.channels, self.subs)]
        self.n = int(sum(self.features))
        self.grid = int(np.lcm.reduce([self.cell] + self.bins))   # windows start on it
        self.starts = [int(v) for v in np.cumsum([0] + self.features[:-1])]   # a store's first column
        draw = dict(draw or {})
        missing = [n for n in draw if n not in self.names]
        if missing:
            raise ValueError(f"draw names {missing}, which are no stores of this table ({self.names})")
        if isinstance(draw_by, dict) and [n for n in draw_by if n not in draw]:
            raise ValueError(f"draw_by names {[n for n in draw_by if n not in draw]}, which draw does not")
        by = (lambda n: draw_by.get(n)) if isinstance(draw_by, dict) else (lambda n: draw_by)
        self.draws = {self.names.index(n): ChannelDraw(self.stores[self.names.index(n)], n, k, by(n))
                      for n, k in draw.items()}
        self.draw_seed = int(draw_seed)
        self.whole_rows = {i: whole_rows_of(self.stores[i]) for i in self.draws}   # None: cell files only

    @classmethod
    def open(cls, spec: list[str], cell: int = 64, finest: int | None = None, draw: dict | None = None,
             draw_by: dict | str | None = None, draw_seed: int = 0, unknown: dict | str | None = None) -> "TrackTable":
        """``spec``: ``NAME:PATH`` per store."""
        stores = {}
        for s in spec:
            name, path = s.split(":", 1)
            stores[name] = CpgSites(path) if (Path(path) / "cpg.json").exists() else XH.open_store(path)
        return cls(stores, cell, finest, draw or None, draw_by if draw else None, draw_seed if draw else 0, unknown)

    def draw(self, rng: np.random.Generator | None = None, at: int = 0, flip: bool = False) -> dict | None:
        """The channels one window reads of each drawing store, ``{store index: channels, increasing}``, for
        :meth:`read`'s ``picked``; None for a table that draws nothing (it consumes no random number then).
        ``rng``: the caller's generator (a training worker's: each window its own draw, reproducible from the
        worker's seed). Without one the draw is a fixed function of the window (``draw_seed``, ``at``, the
        strand): a held-out window read twice reads the same channels."""
        if not self.draws:
            return None
        if rng is None:
            rng = np.random.default_rng([self.draw_seed, int(at), int(bool(flip))])
        return {i: d.draw(rng) for i, d in self.draws.items()}

    def _drawn(self, i: int, ch: np.ndarray, at: int, length: int, flip: bool) -> tuple[np.ndarray, np.ndarray]:
        """``(rows [cells, sub, k] float32, covered [k])`` of the channels ``ch`` of drawing store ``i``, as
        :meth:`read` gives those columns when it reads the whole store (the same operations on the same
        numbers, so the values are the same bits). The numbers come by the faster of two routes
        (:func:`drawn_route`, which holds the measurement): the channels' own files, or the window's whole rows
        of the store's finished table with the drawn columns taken in memory; a store whose table is not there
        is read from the channel files. Both give the same float16 values in the same C-ordered float32 array,
        and everything after is one code path, so the two routes agree to the last bit on both strands."""
        st, c, b, rb, sub = self.stores[i], self.channels[i], self.bins[i], self.read_bins[i], self.subs[i]
        d = self.draws[i]
        ch = np.asarray(ch, dtype=np.int64)
        one = len(ch) == 1                 # a single column would be averaged in another order: read it twice
        if one:
            ch = np.repeat(ch, 2)
        src = np.asarray(st.swap, dtype=np.int64)[ch] if flip else ch       # the other strand: from the partner
        n = length // b
        rows = np.empty((n, len(ch)), dtype=np.float32)
        table = self.whole_rows.get(i)
        if drawn_route(n * c * 2, len(ch), has_table=table is not None) == "table":
            rows[...] = XH.read_rows(table, at // b, at // b + n)[:, src]      # float16 to float32: exact
        else:
            read_cell_files([d.paths[int(k)] for k in src], at // b, n, rows)
        if flip:
            # column-major, as the whole read's flipped table is (numpy lays ``rows[::-1][:, swap]`` out so): the
            # mean below then adds a cell's values in the same order, and the result is the same to the last bit
            rows = np.asfortranarray(rows[::-1] * np.asarray(st.flip_gain, dtype=np.float32)[ch])
        gaps = getattr(st, "gaps", None)
        ok = np.array([not bool(((gaps[int(k)][:, 0] < at + length) & (gaps[int(k)][:, 1] > at)).any())
                       for k in src], dtype=bool) if gaps else np.ones(len(ch), dtype=bool)
        if b < rb:
            rows = rows.reshape(length // rb, rb // b, len(ch)).mean(1)
        elif b > rb:
            rows = np.repeat(rows, b // rb, axis=0)
        rows = (rows * ok[None, :]).reshape(length // self.cell, sub, len(ch))
        return (rows[:, :, :1], ok[:1]) if one else (rows, ok)

    def _dense(self, st, at: int, length: int, flip: bool) -> np.ndarray:
        """A per-base store's targets of the window, ``[length, T]`` float32."""
        u8 = torch.from_numpy(np.ascontiguousarray(st.window(at, length, length, flip)))
        consts = (torch.as_tensor(np.asarray(v)) for v in (st.scales, st.nonzero_mean, st.is_rna))
        return XH.targets_of(u8, *consts).numpy()

    def read(self, at: int, length: int, flip: bool = False, picked: dict | None = None,
             only: set | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``(x [length / cell, columns] float32, covered [columns] bool)`` of global bases ``at:at + length``;
        a store's columns are its channels, or with ``finest`` its channels at each sub-bin of the cell (sub-bin
        after sub-bin, each all channels). ``flip``: the other strand (rows reversed, each channel its strand
        partner's, in this channel's units), as the stores' own ``window(flip=True)``. A channel whose source does
        not cover the window reads zero and is not ``covered`` (pre-binned stores record that; a per-base store's
        channels count as covered). A value store's cell with no value reads NaN (see the class).

        ``picked`` (:meth:`draw`): of each drawing store named in it, these channels alone are read (with
        ``flip`` each from its partner's file, so a draw that holds both strands of a pair reads the pair
        swapped); the store's other channels stay zero and are not ``covered``. A drawing store ``picked`` does
        not name, and every store when ``picked`` is None, is read whole, as a table without drawing reads it.
        ``only``: the stores (by index) to read at all; the others stay zero and not covered.

        The array is as wide as the table whatever ``picked`` names: with 256 channels drawn of a store of
        18,711 at 32 bases it is 292 MiB for 131,072 bases and 2.28 GiB for a megabase, nearly all zeros.
        A training worker takes :meth:`read_packed`, which holds the columns that were read and no others."""
        out, cov, _ = self._read(at, length, flip, picked, only, False)
        return out, cov

    def read_packed(self, at: int, length: int, flip: bool = False, picked: dict | None = None,
                    only: set | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(values [length / cell, m] float32, cols [m] int64, covered [columns] bool)``: :meth:`read` without
        the columns it leaves zero by construction. ``cols`` are the table's columns that were read, in the
        table's order (increasing when each store's ``picked`` channels are, as :meth:`draw` gives them): every
        column of a store read whole, and of a drawing store that ``picked`` names its drawn channels' columns
        alone (on each sub-bin of the cell); a store ``only`` leaves out has none. ``values[:, j]`` is
        :meth:`read`'s column ``cols[j]``, the same bits (the same operations up to the last copy), and every
        other column of :meth:`read` is zero, so ``dense = zeros; dense[:, cols] = values`` is :meth:`read`'s
        array (:class:`Packed` does that on the device, after the workers' windows are put together).
        ``covered`` is :meth:`read`'s, one flag for every column of the table.

        Host memory of one window, measured 30 Dec 2026 (``tests/test_kron_dna_jepa_draws_channels.py``, job
        7063702; 256 channels drawn of a store of 18,711 at 32-base cells, 4,096 rows = 131,072 bases):
        :meth:`read` gives 292.4 MiB (4,096 x 18,711 x 4 bytes), this 4.02 MiB (4.00 of values, 2 KiB of column
        indices, 18 KiB of flags); numpy's peak while reading 300 to 304 MiB against 12 to 16 MiB. A megabase
        window is eight times each (2.28 GiB against 32 MiB, by the same arithmetic, not measured). The size
        follows the channels drawn, not the store's."""
        values, cov, cols = self._read(at, length, flip, picked, only, True)
        return values, cols, cov

    def _read(self, at: int, length: int, flip: bool, picked: dict | None, only: set | None,
              packed: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """:meth:`read` (``packed`` False: ``(x, covered, None)``) and :meth:`read_packed` (True) in one pass:
        ``k`` is a store's first column of the table, ``p`` its first column of the array that is returned
        (the same when the array is the whole table)."""
        if picked and [i for i in picked if i not in self.draws]:
            raise ValueError(f"picked names stores {[i for i in picked if i not in self.draws]} that do not draw")
        if at % self.grid or length % self.grid:
            raise ValueError(f"a window at {at} of {length} bases is off the table's {self.grid}-base grid")
        cells = length // self.cell
        cols = None
        if packed:
            cols = []
            for i, (c, sub, k) in enumerate(zip(self.channels, self.subs, self.starts)):
                if only is not None and i not in only:
                    cols.append(np.zeros(0, dtype=np.int64))
                elif picked is not None and i in picked:
                    ch = np.asarray(picked[i], dtype=np.int64)
                    cols.append((k + np.arange(sub, dtype=np.int64)[:, None] * c + ch[None, :]).reshape(-1))
                else:
                    cols.append(np.arange(k, k + sub * c, dtype=np.int64))
            first = np.cumsum([0] + [len(v) for v in cols])        # a store's first column of the packed array
            cols = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
        out = np.zeros((cells, len(cols) if packed else self.n), dtype=np.float32)
        cov = np.ones(self.n, dtype=bool)
        k = 0
        for i, (st, c, b, rb, sub) in enumerate(zip(self.stores, self.channels, self.bins, self.read_bins, self.subs)):
            p = int(first[i]) if packed else k
            if only is not None and i not in only:
                cov[k:k + sub * c] = False
                k += sub * c
                continue
            if picked is not None and i in picked:
                cov[k:k + sub * c] = False
                ch = np.asarray(picked[i], dtype=np.int64)
                if len(ch):
                    rows, ok = self._drawn(i, ch, at, length, flip)
                    for s_ in range(sub):                          # a cell's sub-bins side by side
                        if packed:                                 # the drawn channels alone, side by side
                            out[:, p + s_ * len(ch):p + (s_ + 1) * len(ch)] = rows[:, s_]
                        else:
                            out[:, k + s_ * c + ch] = rows[:, s_]
                        cov[k + s_ * c + ch] = ok
                k += sub * c
                continue
            if st.kind in self.SPARSE and not self.sparse[i]:      # unknown cells read 0 (the megabase reading)
                v = np.asarray(XH.read_rows(st.fraction, at // b, at // b + length // b), dtype=np.float32)
                known = np.isfinite(v)
                z = np.where(known, (v - self.stats[i][0]) / self.stats[i][1], 0.0).astype(np.float32)
                if flip:                                           # the other strand: reversed, each channel its partner's
                    z, known = z[::-1][:, st.swap], known[::-1][:, st.swap]
                if b < rb:                                         # the known cells of the read bin, averaged
                    n = known.reshape(length // rb, rb // b, c).sum(1)
                    z = z.reshape(length // rb, rb // b, c).sum(1) / np.maximum(n, 1)
                elif b > rb:
                    z = np.repeat(z, b // rb, axis=0)
                out[:, p:p + sub * c] = z.reshape(cells, sub * c)
                k += sub * c
                continue
            if self.sparse[i]:                                     # a value store read with NaN where unknown
                rows = np.asarray(XH.read_rows(st.fraction, at // b, at // b + length // b), dtype=np.float32)
                if flip:                                           # the other strand: reversed, each from its partner
                    rows = rows[::-1][:, st.swap]
                mean, std = self.consts[i]
                rows = (rows - mean) / std                         # NaN stays NaN
                if b < rb:                                         # finer than it is read at: the known cells' mean
                    known = np.isfinite(rows).reshape(length // rb, rb // b, c)
                    tot = np.where(known, rows.reshape(length // rb, rb // b, c), 0.0).sum(1)
                    k_ = known.sum(1)
                    rows = np.where(k_ > 0, tot / np.maximum(k_, 1), np.nan).astype(np.float32)
                elif b > rb:
                    rows = np.repeat(rows, b // rb, axis=0)
                out[:, p:p + sub * c] = rows.reshape(cells, sub * c)
                k += sub * c
                continue
            if st.kind == "cpg_sites":
                base, z = cpg_sites_of(st, at, length, flip)
                if rb == 1:                                        # every site at its own base of the cell
                    rows = np.zeros((length, c), dtype=np.float32)
                    rows[base] = z
                    out[:, p:p + sub * c] = rows.reshape(cells, sub * c)
                else:                                              # the cell's measured sites, averaged
                    tot = np.zeros((cells, c), dtype=np.float32)
                    cnt = np.zeros((cells, c), dtype=np.float32)
                    np.add.at(tot, base // rb, z)
                    np.add.at(cnt, base // rb, (z != 0).astype(np.float32))
                    out[:, p:p + c] = tot / np.maximum(cnt, 1.0)
                k += sub * c
                continue
            if st.kind == "tracks":
                rows = self._dense(st, at, length, flip)
                ok = np.ones(c, dtype=bool)
            elif st.kind == "binary":
                rows = st.window(at, length, length, flip).astype(np.float32)
                ok = np.ones(c, dtype=bool)
            else:
                rows = np.asarray(XH.read_rows(st.target, at // b, at // b + length // b), dtype=np.float32)
                if flip:
                    rows = rows[::-1][:, st.swap] * np.asarray(st.flip_gain, dtype=np.float32)
                ok = st.covered(at, length)
                if flip:
                    ok = ok[st.swap]
            if b < rb:                                             # finer than it is read at: averaged
                rows = rows.reshape(length // rb, rb // b, c).mean(1)
            elif b > rb:                                           # coarser than the cell: repeated
                rows = np.repeat(rows, b // rb, axis=0)
            rows = (rows * ok[None, :]).reshape(cells, sub * c)    # a cell's sub-bins side by side
            out[:, p:p + sub * c] = rows
            cov[k:k + sub * c] = np.tile(ok, sub)
            k += sub * c
        return out, cov, cols

    def read_columns(self, at: int, length: int, cols, flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """``(x [length / cell, len(cols)] float32, covered [len(cols)])``: the table's columns ``cols`` of the
        window, as :meth:`read` of the whole table gives them. Of a drawing store only the channels behind
        ``cols`` are read (from their own files), and a store that holds none of ``cols`` is not read at all:
        what a readout scores on channels a step did not draw, or on all of them a chunk of columns at a time
        (:meth:`column_chunks`)."""
        cols = np.asarray(cols, dtype=np.int64)
        if len(cols) and (cols.min() < 0 or cols.max() >= self.n):
            raise ValueError(f"columns outside the table's {self.n}")
        if not self.draws:
            x, cov = self.read(at, length, flip)
            return x[:, cols], cov[cols]
        out = np.zeros((length // self.cell, len(cols)), dtype=np.float32)
        cov = np.zeros(len(cols), dtype=bool)
        rest = np.ones(len(cols), dtype=bool)
        for i in self.draws:
            lo, c, sub = self.starts[i], self.channels[i], self.subs[i]
            mine = np.flatnonzero((cols >= lo) & (cols < lo + sub * c))
            rest[mine] = False
            if not len(mine):
                continue
            ch, at_ = np.unique((cols[mine] - lo) % c, return_inverse=True)
            rows, ok = self._drawn(i, ch, at, length, flip)
            out[:, mine] = rows[:, (cols[mine] - lo) // c, at_]
            cov[mine] = ok[at_]
        if rest.any():                                             # the other stores: read whole, then cut
            stores = {i for i in range(len(self.stores)) if i not in self.draws
                      and ((cols[rest] >= self.starts[i]) & (cols[rest] < self.starts[i] + self.features[i])).any()}
            # packed: as wide as those stores, not as the table (the drawing stores have no column in it)
            x, pc, cv = self.read_packed(at, length, flip, {i: np.zeros(0, dtype=np.int64) for i in self.draws},
                                         stores)
            out[:, rest], cov[rest] = x[:, np.searchsorted(pc, cols[rest])], cv[cols[rest]]
        return out, cov

    def column_chunks(self, chunk: int = 1024):
        """Every column of the table, ``chunk`` at a time (index arrays for :meth:`read_columns`)."""
        for a in range(0, self.n, int(chunk)):
            yield np.arange(a, min(a + int(chunk), self.n))

    def known_cells(self, at: int, length: int) -> int:
        """How many of the window's cells hold a value of any value store (its strand does not change the
        count). Read from a store's ``known.u8`` (one byte per store cell, 1 = some channel has a value) where
        the store has one, else from its values."""
        cells = length // self.cell
        any_ = np.zeros(cells, dtype=bool)
        for i, (st, b) in enumerate(zip(self.stores, self.bins)):
            if not self.sparse[i]:
                continue
            if i not in self._known:
                f = Path(getattr(st, "path", "") or "") / "known.u8"
                self._known[i] = np.memmap(f, dtype=np.uint8, mode="r") if getattr(st, "path", None) and f.exists() else None
            if self._known[i] is not None:
                kn = np.asarray(self._known[i][at // b:at // b + length // b]) > 0
            else:
                kn = np.isfinite(np.asarray(XH.read_rows(st.fraction, at // b, at // b + length // b))).any(1)
            any_ |= kn.reshape(cells, self.cell // b).any(1) if b <= self.cell else np.repeat(kn, b // self.cell)
        return int(any_.sum())


class Packed:
    """The tables of a batch's windows without the columns nobody read (:meth:`TrackTable.read_packed`): for
    each window ``values [cells, m]`` float32 and ``cols [m]`` int64, its ``m`` columns of a table of ``n``
    (windows of one batch may hold different columns, and different numbers of them: each has its own draw).
    This is what a training worker hands on and what waits in the queue; :meth:`dense` builds the table as
    :meth:`TrackTable.read` gives it, ``[B, cells, n]`` with every other column zero, on the device and only
    when a step is run, so the full width is never held in host memory.

    Before (to 21f4a4b) a worker built and stacked the full-width array for every window: with 256 channels
    drawn of 18,711 at 32-base cells, 292.4 MiB a window of 131,072 bases and 2.28 GiB a megabase window,
    times the batch, times the windows waiting in the queue (four for each worker) and the held-out windows
    kept for the whole run. Now a window is 4.0 MiB (32 MiB at a megabase) in host memory, and the one
    full-width copy is the device's, which the model's first layer read from the device before as well.

    Measured 30 Dec 2026 (job 7063701, a 2080 Ti node, the real ``train`` on a synthetic store of 18,711
    channels at 32 bases, 256 drawn, windows of 131,072 bases, batch 1, three workers, 40 steps), the
    training process's peak resident set before and after, lower is better: the store alone 9.09 and 2.87 GiB;
    beside a 35,128-column table that draws nothing (whose own full width stays) 14.27 and 8.87 GiB. The
    card's peak is the same before and after (6.3 GB and 6.7 GB allocated). One window by itself
    (job 7063702): 292.4 MiB dense, 4.02 MiB packed; the reader's own peak while it reads 300 and 12 to
    16 MiB. Still at full width in host memory, one window at a time: the eight windows read whole for the
    start's statistics, and a probe's ``Source.read`` without ``packed``."""

    __slots__ = ("values", "cols", "n")

    def __init__(self, values: list, cols: list, n: int) -> None:
        if len(values) != len(cols) or any(v.shape[1] != len(c) for v, c in zip(values, cols)):
            raise ValueError("a window's values hold one column for each of its column indices")
        self.values, self.cols, self.n = list(values), list(cols), int(n)

    @classmethod
    def of(cls, values: np.ndarray, cols: np.ndarray, n: int) -> "Packed":
        """One window, from the reader's arrays (no copy)."""
        return cls([torch.from_numpy(np.ascontiguousarray(values))],
                   [torch.from_numpy(np.ascontiguousarray(cols, dtype=np.int64))], n)

    @classmethod
    def stack(cls, items: list) -> "Packed":
        """The windows of several, in order, as one batch (no copy)."""
        if len({it.n for it in items}) != 1 or len({v.shape[0] for it in items for v in it.values}) != 1:
            raise ValueError("windows of one batch are of one table and one length")
        return cls([v for it in items for v in it.values], [c for it in items for c in it.cols], items[0].n)

    def __len__(self) -> int:
        return len(self.values)

    @property
    def shape(self) -> tuple:
        """Of :meth:`dense`."""
        return (len(self.values), self.values[0].shape[0] if self.values else 0, self.n)

    @property
    def nbytes(self) -> int:
        return int(sum(v.numel() * v.element_size() + c.numel() * c.element_size()
                       for v, c in zip(self.values, self.cols)))

    def columns(self, cols, window: int = 0) -> np.ndarray:
        """``[cells, len(cols)]`` float32: the table's columns ``cols`` of one window, as :meth:`dense`'s
        ``[window][:, cols]`` (a column nobody read is zero), without the table's width: what a described
        source's draw of tracks takes from a window read packed (:meth:`DescribedTracks.take`)."""
        cols = np.asarray(cols, dtype=np.int64)
        v, c = self.values[window].numpy(), self.cols[window].numpy()
        out = np.zeros((v.shape[0], len(cols)), dtype=np.float32)
        if len(c) and len(cols):
            if np.any(np.diff(c) <= 0):
                raise ValueError("a packed window's columns are increasing")
            at = np.minimum(np.searchsorted(c, cols), len(c) - 1)
            got = c[at] == cols
            out[:, got] = v[:, at[got]]
        return out

    def dense(self, device=None) -> torch.Tensor:
        """``[B, cells, n]`` float32 on ``device``: each window's values at its columns, zero elsewhere; the
        same numbers, bit for bit, as the windows' :meth:`TrackTable.read` stacked."""
        b, cells, n = self.shape
        out = torch.zeros((b, cells, n), dtype=torch.float32, device=device)
        for row, v, c in zip(out, self.values, self.cols):
            row.index_copy_(1, c.to(out.device), v.to(out.device))
        return out


def dense_of(x, device=None) -> torch.Tensor:
    """A batch's table for the model: a :class:`Packed` one laid out on ``device``; a tensor (a table that
    draws nothing) as it is, where it is."""
    return x.dense(device) if isinstance(x, Packed) else x


def fold_cells(x: torch.Tensor, sub: int) -> torch.Tensor:
    """``[..., cells * sub, C]`` (a table finer than the encoder) as ``[..., cells, sub * C]``: each encoder cell's
    ``sub`` table cells side by side, so the track encoder's first layer sees the finer shape."""
    if sub == 1:
        return x
    *lead, n, c = x.shape
    return x.reshape(*lead, n // sub, sub * c)


# -------------------------------------------------------------------------------------------------------- modules

class _ResConv(nn.Module):
    def __init__(self, width: int, dilation: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, width)
        self.conv = nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # [B, width, cells]
        return x + self.conv(F.gelu(self.norm(x)))


class RunningNorm(nn.Module):
    """Per channel: (x - mean) / std with running statistics, in training and in evaluation alike. A batch is one
    or a few windows, so batch statistics would centre every window on itself; the running ones are the genome's.
    :meth:`calibrate` sets them from a sample before training; ``momentum`` then follows the data.

    ``observed`` (a table that draws channels, :class:`ChannelDraw`): which channels each row measured,
    ``[B, n]`` or ``[n]`` bool. A channel's statistics then follow its measured rows alone and stay as they are
    in a step that did not read it: a channel drawn in one step of 75 reads zero in the other 74, and those
    zeros are no measurement. Without it every value counts, as before."""

    def __init__(self, n: int, momentum: float = 0.01) -> None:
        super().__init__()
        self.momentum = momentum
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))

    @torch.no_grad()
    def calibrate(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1]).float()
        self.mean.copy_(flat.mean(0))
        self.var.copy_(flat.var(0))

    @torch.no_grad()
    def calibrate_from(self, chunks) -> None:
        """As :meth:`calibrate` on the chunks laid end to end, one chunk in memory at a time (a table with
        per-CpG methylation has 54,000 columns: eight windows at once do not fit an 11 GB card)."""
        n, tot, sq = 0, None, None
        for x in chunks:
            if isinstance(x, tuple):
                raise TypeError("chunks with a mask of measured channels go to calibrate_observed")
            flat = x.reshape(-1, x.shape[-1])
            a, b = flat.sum(0, dtype=torch.float64), flat.square().sum(0, dtype=torch.float64)
            tot, sq = (a, b) if tot is None else (tot + a, sq + b)
            n += flat.shape[0]
        mean = tot / n
        self.mean.copy_(mean)
        self.var.copy_(((sq / n - mean.square()) * (n / max(n - 1, 1))).clamp_min(0))

    @torch.no_grad()
    def calibrate_observed(self, chunks) -> int:
        """As :meth:`calibrate_from`, each chunk with the channels it measured: ``(x [..., n], observed [n])``
        pairs. A channel's mean and variance are over the chunks that measured it; one that no chunk measured
        keeps the values it has. Returns how many channels were set."""
        dev = self.mean.device
        cnt = torch.zeros_like(self.mean, dtype=torch.float64)
        tot, sq = torch.zeros_like(cnt), torch.zeros_like(cnt)
        for x, obs in chunks:
            flat = x.reshape(-1, x.shape[-1])
            at = obs.to(dev).nonzero().squeeze(1)
            got = flat[:, at]
            tot[at] += got.sum(0, dtype=torch.float64)
            sq[at] += got.square().sum(0, dtype=torch.float64)
            cnt[at] += flat.shape[0]
        seen = cnt > 0
        n = cnt.clamp_min(1)
        mean = tot / n
        var = ((sq / n - mean.square()) * (n / (n - 1).clamp_min(1))).clamp_min(0)
        self.mean.copy_(torch.where(seen, mean.to(self.mean.dtype), self.mean))
        self.var.copy_(torch.where(seen, var.to(self.var.dtype), self.var))
        return int(seen.sum())

    @torch.no_grad()
    def _follow(self, x: torch.Tensor, observed: torch.Tensor) -> None:
        obs = observed.to(x.device)
        x = x.reshape(-1, *x.shape[-2:]) if x.dim() > 2 else x.unsqueeze(0)        # [B, cells, n]
        obs = obs.expand(x.shape[0], -1) if obs.dim() == 1 else obs
        cnt = torch.zeros_like(self.mean, dtype=torch.float64)
        tot, sq = torch.zeros_like(cnt), torch.zeros_like(cnt)
        for row, ob in zip(x, obs):                    # a row's measured columns only: no table-wide copy
            at = ob.nonzero().squeeze(1)
            got = row[:, at].float()
            tot[at] += got.sum(0, dtype=torch.float64)
            sq[at] += got.square().sum(0, dtype=torch.float64)
            cnt[at] += row.shape[0]
        at = (cnt > 0).nonzero().squeeze(1)
        n = cnt[at]
        mean = tot[at] / n
        var = ((sq[at] / n - mean.square()) * (n / (n - 1).clamp_min(1))).clamp_min(0)
        self.mean[at] = torch.lerp(self.mean[at], mean.to(self.mean.dtype), self.momentum)
        self.var[at] = torch.lerp(self.var[at], var.to(self.var.dtype), self.momentum)

    def forward(self, x: torch.Tensor, observed: torch.Tensor | None = None) -> torch.Tensor:
        if self.training:
            if observed is not None:
                self._follow(x, observed)
            else:
                with torch.no_grad():
                    flat = x.reshape(-1, x.shape[-1]).float()
                    self.mean.lerp_(flat.mean(0), self.momentum)
                    self.var.lerp_(flat.var(0), self.momentum)
        return (x - self.mean) / torch.sqrt(self.var + 1e-4)

    def drawn(self, x: torch.Tensor, cols: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
        """As :meth:`forward` for a few columns: ``x`` ``[B, cells, K]`` holds the columns ``cols`` ``[B, K]`` of
        each window. In training the statistics of the columns that are ``ok`` ``[B, K]`` (drawn and covered)
        follow the window; a column that was not drawn keeps its own, so each follows the data at the rate it is
        drawn."""
        if self.training:
            with torch.no_grad():
                m, v = x.float().mean(1), x.float().var(1) if x.shape[1] > 1 else torch.zeros_like(x[:, 0]).float()
                for b in range(x.shape[0]):               # a window's columns are distinct; two windows' may not be
                    c = cols[b][ok[b]]
                    self.mean[c] = torch.lerp(self.mean[c], m[b][ok[b]], self.momentum)
                    self.var[c] = torch.lerp(self.var[c], v[b][ok[b]], self.momentum)
        return (x - self.mean[cols].unsqueeze(1)) / torch.sqrt(self.var[cols].unsqueeze(1) + 1e-4)


class TrackEncoder(nn.Module):
    """``x [B, cells, channels]`` (and ``covered [B, channels]``) -> ``(h [B, cells, width], z [B, cells, d_z])``:
    ``h`` is the encoder's output, ``z`` its projection into the shared space (SADL's encoder output and endpoint).
    ``core``: the channels go through one linear map into the DNA encoder's core (one core, two entrances), so
    tracks and DNA are read by the same weights; ``h`` is the core's output for the tracks.
    The input is log1p of the table, each channel centred and scaled by running statistics (:class:`RunningNorm`:
    raw, every channel is non-negative and carries the same coverage signal, which makes the first layer's outputs
    one direction). ``fixed``: ``h`` is ``z``, a fixed random projection standardised by running
    statistics, with no trained parameter. ``kronlstm``: conv's layout (a linear map of all channels to
    ``track_width``, ``track_layers`` blocks, a norm, a linear map to ``d_z``) with bidirectional KronLSTM blocks
    of its own for the convolutions, each row its own segment: a cell's state may then hold anything measured in
    its window, where conv's three convolutions reach 14 cells to each side and the rest of the window enters only
    through the two statistics of each group norm. Call it in the run's precision (the caller's
    autocast), as the DNA core is; ``h`` comes back in full precision.

    Described tracks (``desc_width`` > 0, kinds conv and kronlstm): the encoder has no linear map of all channels.
    Its first layer is a :class:`DescribedInput` the caller holds (one for every source of a run), which reads
    the few columns drawn for the window; the encoder keeps, per column, what that layer needs to know of it
    (``desc_index``, ``desc_sub``, ``desc_weight``, set by :meth:`describe` and saved with the weights) and the
    column's running statistics. :meth:`forward` then takes the drawn columns alone. Everything after the first
    layer is as without descriptions."""

    def __init__(self, c: JTrackConfig) -> None:
        super().__init__()
        self.kind = c.track_kind
        self.sub = int(c.sub)
        n = int(sum(c.channels)) * self.sub
        self.inorm = RunningNorm(n)
        self.described = int(c.desc_width) > 0
        if self.described:
            if self.kind not in ("conv", "kronlstm") or self.sub != 1:
                raise ValueError(f"described tracks go with track_kind conv or kronlstm and sub 1, got "
                                 f"{self.kind!r} and sub {self.sub}")
            self.register_buffer("desc_index", torch.zeros(n, len(c.desc_fields), dtype=torch.long))
            self.register_buffer("desc_sub", torch.zeros(n, dtype=torch.long))
            self.register_buffer("desc_weight", torch.zeros(n))
            if int(c.desc_text) > 0:                       # the row of each column's text vector in the run's table
                self.register_buffer("desc_text", torch.zeros(n, dtype=torch.long))
        flags = list(c.signed) or [False] * len(c.channels)
        mask = torch.cat([torch.full((int(k),), bool(f)) for k, f in zip(c.channels, flags)]
                         or [torch.zeros(0, dtype=torch.bool)]).repeat(self.sub)
        self.register_buffer("signed", mask, persistent=False)     # from the configuration, not a learned state
        if self.kind == "fixed":
            g = torch.Generator().manual_seed(int(c.seed))
            self.register_buffer("proj", torch.randn(n, c.d_z, generator=g) / math.sqrt(max(n, 1)))
            self.norm = nn.BatchNorm1d(c.d_z, affine=False, momentum=0.05)
        elif self.kind == "core":
            self.inp = nn.Linear(n, c.d_dna)
            self.out = nn.Linear(c.d_dna, c.d_z)
        elif self.kind == "conv":
            if not self.described:
                self.inp = nn.Linear(n, c.track_width)
            self.blocks = nn.ModuleList(_ResConv(c.track_width, 2 ** i) for i in range(c.track_layers))
            self.out_norm = nn.GroupNorm(1, c.track_width)
            self.out = nn.Linear(c.track_width, c.d_z)
        elif self.kind == "kronlstm":
            from kron_core.bidirectional import BiKronLSTMBlock

            if not self.described:
                self.inp = nn.Linear(n, c.track_width)
            self.blocks = nn.ModuleList(BiKronLSTMBlock(c.track_width, c.track_heads, 3 * c.track_width, 0.0, i)
                                        for i in range(c.track_layers))
            self.out_norm = nn.RMSNorm(c.track_width, eps=1e-5)
            self.out = nn.Linear(c.track_width, c.d_z)
        else:
            raise ValueError(f"track_kind {self.kind!r}: conv, core, kronlstm or fixed")

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """The table as the encoder reads it before centring: log1p of the non-negative targets, ``sub`` table
        cells folded into each encoder cell."""
        x = fold_cells(x.float(), self.sub)
        if bool(self.signed.any()):
            return torch.where(self.signed, x, x.clamp_min(0).log1p_())
        return x.clamp_min(0).log1p_()

    def normalised(self, x: torch.Tensor, observed: torch.Tensor | None = None) -> torch.Tensor:
        """The table as the encoder's first layer reads it: :meth:`features`, centred and scaled by the running
        statistics (signed columns as they come). ``observed`` ``[B, channels]`` bool (a table that draws
        channels): the channels each row measured, the only ones whose running statistics this call moves
        (:class:`RunningNorm`); a channel it did not measure still comes back as its zero centred and scaled,
        which :meth:`forward`'s ``covered`` then sets to 0."""
        f = self.features(x)
        x = self.inorm(f) if observed is None else self.inorm(f, observed.repeat(1, self.sub))
        if bool(self.signed.any()):                               # signed columns arrive standardised
            x = torch.where(self.signed, f, x)
        return x

    @torch.no_grad()
    def describe(self, index, sub, weight) -> None:
        """Set what the first layer needs to know of each column (:meth:`DescribedTracks.columns`): its
        description as vocabulary indices ``[columns, fields]``, which sub-bin of its cell it is, and its share
        of its track (1 / the track's sub-bins; 0 for a column without a description, which is never drawn)."""
        self.desc_index.copy_(torch.as_tensor(np.asarray(index)))
        self.desc_sub.copy_(torch.as_tensor(np.asarray(sub)))
        self.desc_weight.copy_(torch.as_tensor(np.asarray(weight), dtype=torch.float32))

    @torch.no_grad()
    def describe_text(self, text) -> None:
        """A run with description vectors: per column, the row of its track's text vector in the run's table
        (:meth:`DescribedTracks.text_columns`)."""
        self.desc_text.copy_(torch.as_tensor(np.asarray(text)))

    def _text(self, drawn: torch.Tensor) -> torch.Tensor | None:
        return self.desc_text[drawn] if hasattr(self, "desc_text") else None

    def drawn_normalised(self, x: torch.Tensor, drawn: torch.Tensor, ok: torch.Tensor) -> torch.Tensor:
        """As :meth:`normalised` for the drawn columns alone: ``x`` ``[B, cells, K]`` holds the table's columns
        ``drawn`` ``[B, K]`` of each window; ``ok`` ``[B, K]``: drawn and covered (false: padding or no data)."""
        signed = self.signed[drawn].unsqueeze(1)
        f = torch.where(signed, x.float(), x.float().clamp_min(0).log1p())
        return torch.where(signed, f, self.inorm.drawn(f, drawn, ok))

    def first_layer(self, x: torch.Tensor, drawn: torch.Tensor, ok: torch.Tensor, first, normalised: bool = False
                    ) -> torch.Tensor:
        """Described tracks: the first layer's output ``[B, cells, width]`` for the drawn columns
        (:class:`DescribedInput`). A column that is not ``ok`` has no weight in it."""
        xn = x if normalised else self.drawn_normalised(x, drawn, ok)
        weight = self.desc_weight[drawn] * ok.to(self.desc_weight.dtype)
        return first(xn, self.desc_index[drawn], self.desc_sub[drawn], weight, self._text(drawn))

    def asked(self, drawn: torch.Tensor, ok: torch.Tensor, first) -> torch.Tensor:
        """Described tracks: the summary ``[B, desc_width]`` of the drawn columns that are ``ok``, with the first
        layer's weights: what the predictor is asked for (:meth:`DescribedInput.asked`)."""
        return first.asked(self.desc_index[drawn], self.desc_weight[drawn] * ok.to(self.desc_weight.dtype),
                           self._text(drawn))

    def forward(self, x: torch.Tensor, covered: torch.Tensor | None = None, core=None, normalised: bool = False,
                drawn: torch.Tensor | None = None, first=None, observed: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """``core``: for kind ``core``, the DNA encoder's core as a function of cells ``[B, cells, d_dna]``
        (:func:`core_states` on the DNA model). ``normalised``: ``x`` is already :meth:`normalised`.
        ``observed``: for :meth:`normalised`, when this call does it (a table that draws channels, read at its
        full width; described tracks do not take it: their drawn columns' statistics follow ``covered``).
        Described tracks: ``x`` ``[B, cells, K]`` holds the columns ``drawn`` ``[B, K]`` alone, ``covered``
        ``[B, K]`` says which of them count, and ``first`` is the run's :class:`DescribedInput`."""
        if self.described:
            if drawn is None or first is None or covered is None:
                raise ValueError("a track encoder with described tracks needs the drawn columns, which of them "
                                 "are covered, and the described first layer")
            h0 = self.first_layer(x, drawn, covered, first, normalised)
            if self.kind == "kronlstm":
                b, cells = h0.shape[0], h0.shape[1]
                cu = torch.arange(0, b * cells + 1, cells, device=h0.device, dtype=torch.int32)
                for block in self.blocks:
                    h0 = block(h0, cu)
                h = self.out_norm(h0).float()
                return h, self.out(h)
            h = h0.float().transpose(1, 2)
            for block in self.blocks:
                h = block(h)
            h = F.gelu(self.out_norm(h)).transpose(1, 2)
            return h, self.out(h)
        if not normalised:
            x = self.normalised(x, observed)
        if covered is not None:                                   # an uncovered channel reads as its genome mean
            x = x * covered.repeat(1, self.sub).unsqueeze(1).to(x.dtype)
        if self.kind == "fixed":
            z = (x @ self.proj).transpose(1, 2)                   # [B, d_z, cells]
            z = self.norm(z).transpose(1, 2)
            return z, z
        if self.kind == "core":
            if core is None:
                raise ValueError("a track encoder of kind core needs the DNA encoder's core")
            h = core(self.inp(x)).float()
            return h, self.out(h)
        if self.kind == "kronlstm":
            b, cells = x.shape[0], x.shape[1]
            cu = torch.arange(0, b * cells + 1, cells, device=x.device, dtype=torch.int32)   # a row, a segment
            h = self.inp(x)
            for block in self.blocks:
                h = block(h, cu)
            h = self.out_norm(h).float()
            return h, self.out(h)
        h = self.inp(x).transpose(1, 2)                           # [B, width, cells]
        for block in self.blocks:
            h = block(h)
        h = F.gelu(self.out_norm(h)).transpose(1, 2)              # [B, cells, width]
        return h, self.out(h)


class TrackFuse(nn.Module):
    """The merged design (Anton, 18 Dec: "the latent space should have both of them"; "hide by whole cell type
    and assay"): the tracks that are visible in a step enter the DNA encoder's core together with the DNA.
    ``xn [B, cells, columns]`` (normalised, :meth:`TrackEncoder.normalised`) and ``visible [columns]`` give
    ``[B, cells, d_dna]`` to add to the DNA cells before the core: a linear map of the visible columns, plus one
    vector that says which columns are visible, so the model knows what it is asked to predict. Both start at
    zero: at the start, and whenever nothing is visible, the model is the DNA encoder alone.

    ``visible`` may be ``[B, columns]``, each row its own (a table that draws channels shows a row only the
    channels that row read): the result is the same as calling each row with its own mask."""

    def __init__(self, columns: int, d_dna: int, d_which: int = 32) -> None:
        super().__init__()
        self.inp = nn.Linear(columns, d_dna, bias=False)
        self.which = nn.Linear(columns, d_which, bias=False)
        self.out = nn.Linear(d_which, d_dna, bias=False)
        nn.init.zeros_(self.inp.weight)
        nn.init.zeros_(self.out.weight)

    def forward(self, xn: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        v = visible.to(xn.dtype)
        if v.dim() == 2:                                          # a mask per row
            return self.inp(xn * v.unsqueeze(1)) + self.out(torch.tanh(self.which(v))).unsqueeze(1)
        return self.inp(xn * v) + self.out(torch.tanh(self.which(v)))


def hide_mask(groupings: list, rng: np.random.Generator, dna_only: float = 0.3,
              present: np.ndarray | None = None) -> np.ndarray:
    """Which columns a step shows the model, ``[columns]`` bool. ``groupings``: one or more ``[columns]`` int
    arrays, each a way to cut the columns into groups that are hidden or shown whole (by assay: the store; by
    cell type: the biosample across stores). With probability ``dna_only`` nothing is shown (the model reads
    DNA alone and predicts every track). Otherwise one grouping is drawn, among those with two groups or more,
    and a random part of its groups is shown, at least one shown and at least one hidden.

    ``present`` ``[columns]`` bool (a table that draws channels): the columns this step read. The groups are
    then those of the present columns alone: a grouping counts when two of its groups are present, at least one
    present group is shown and one hidden, and no column the step did not read is shown."""
    n = len(groupings[0])
    if present is not None:
        present = np.asarray(present, dtype=bool)
        if rng.random() < dna_only:
            return np.zeros(n, dtype=bool)
        usable = [g for g in groupings if len(np.unique(g[present])) >= 2]
        if not usable:
            return np.zeros(n, dtype=bool)
        g = usable[int(rng.integers(len(usable)))]
        ids = np.unique(g[present])
        shown = rng.random(len(ids)) < rng.uniform(0.2, 0.8)
        if shown.all():
            shown[int(rng.integers(len(ids)))] = False
        if not shown.any():
            shown[int(rng.integers(len(ids)))] = True
        return np.isin(g, ids[shown]) & present
    if rng.random() < dna_only:
        return np.zeros(n, dtype=bool)
    usable = [g for g in groupings if len(np.unique(g)) >= 2]
    if not usable:
        return np.zeros(n, dtype=bool)
    g = usable[int(rng.integers(len(usable)))]
    ids = np.unique(g)
    shown = rng.random(len(ids)) < rng.uniform(0.2, 0.8)
    if shown.all():
        shown[int(rng.integers(len(ids)))] = False
    if not shown.any():
        shown[int(rng.integers(len(ids)))] = True
    return np.isin(g, ids[shown])


class Predictor(nn.Module):
    """DNA states -> predicted track states, ``[B, cells, d_dna]`` -> ``[B, cells, d_z]``.

    ``pred_kind`` "mlp": per cell, ``pred_layers`` hidden layers of ``pred_hidden`` and a linear map to ``d_z``
    (no hidden layer: that linear map alone, from the DNA state). Small on purpose: what the prediction needs has
    to be in the DNA encoder's states.

    ``pred_kind`` "kronlstm": the predictor reads along the window, forward and backward, with weights of its
    own: a cell's prediction may use the DNA states of the cells around it. What that can buy is a target the
    track encoder computes from its own neighbourhood (at three layers its convolutions reach 14 cells to each
    side, and their group norm reads the whole window) and a single DNA state does not hold; what it can cost is the reason for the small predictor, since work the predictor does along
    the window need not be in the DNA encoder's states, which are what every readout reads. So a run with it
    is judged on the frozen DNA states' readout against its per-cell twin, never on its own prediction loss,
    which a wider predictor lowers by construction."""

    def __init__(self, c: JTrackConfig) -> None:
        super().__init__()
        self.kind = c.pred_kind
        if c.pred_kind == "mlp":
            if c.pred_layers < 0 or c.pred_hidden < 1:
                raise ValueError(f"pred_layers must be 0 or more and pred_hidden 1 or more, got {c.pred_layers} "
                                 f"and {c.pred_hidden}")
            layers, d = [], c.d_dna
            for _ in range(c.pred_layers):
                layers += [nn.Linear(d, c.pred_hidden), nn.GELU()]
                d = c.pred_hidden
            self.net = nn.Sequential(*layers, nn.Linear(d, c.d_z))
        elif c.pred_kind == "kronlstm":
            from kron_core.bidirectional import BiKronLSTMBlock

            self.inp = nn.Linear(c.d_dna, c.pred_width)
            self.blocks = nn.ModuleList(BiKronLSTMBlock(c.pred_width, c.pred_heads, 3 * c.pred_width, 0.0, i)
                                        for i in range(c.pred_blocks))
            self.norm = nn.RMSNorm(c.pred_width, eps=1e-5)
            self.out = nn.Linear(c.pred_width, c.d_z)
        else:
            raise ValueError(f"pred_kind must be mlp or kronlstm, got {c.pred_kind!r}")
        self.asks = int(c.desc_width) > 0
        if self.asks:                                  # built last: the layers above draw the weights they drew
            self.ask_in = nn.Linear(c.desc_width, c.d_dna)
            self.ask_out = nn.Linear(c.desc_width, 2 * c.d_z)
            for lin in (self.ask_in, self.ask_out):    # at the start the predictor is the one that is not asked
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def forward(self, h: torch.Tensor, asked: torch.Tensor | None = None) -> torch.Tensor:
        """``asked`` ``[B, desc_width]`` (described tracks): the summary of the tracks whose state is the
        target, a mean over them of a nonlinear map of each one's description (:meth:`DescribedInput.asked`). It
        gates the predictor's input and its output, one factor per dimension and window, and shifts the output:
        ``z = (1 + tanh s(a)) * P((1 + tanh g(a)) * h) + t(a)`` with ``g``, ``s``, ``t`` linear in ``a`` and
        zero at the start. Each factor stays between 0 and 2 whatever ``a`` is: a gate that is linear in ``a``
        has no bound, and the product of two of them can grow with the weights of both. The input gate lets a linear ``P`` read other
        directions of the DNA state for another assay or tissue, which a gate on its output alone cannot (that
        only rescales what ``P`` already computed). A predictor built without descriptions ignores ``asked``."""
        if self.asks:
            if asked is None:
                raise ValueError("this predictor is asked for described tracks: give the mean description")
            h = h * (1.0 + torch.tanh(self.ask_in(asked))).unsqueeze(1).to(h.dtype)
        if self.kind == "mlp":
            z = self.net(h)
        else:
            b, cells = h.shape[0], h.shape[1]
            cu = torch.arange(0, b * cells + 1, cells, device=h.device, dtype=torch.int32)   # each row its own segment
            x = self.inp(h)
            for block in self.blocks:
                x = block(x, cu)
            z = self.out(self.norm(x))
        if self.asks:
            scale, shift = self.ask_out(asked).chunk(2, dim=-1)
            z = z * (1.0 + torch.tanh(scale)).unsqueeze(1).to(z.dtype) + shift.unsqueeze(1).to(z.dtype)
        return z


# ------------------------------------------------------------------------- one track model for every described source

SHARED_TRACK_PARTS = ("blocks", "out_norm", "out")    # a described track encoder's learned weights: everything
#                                                       after the first layer, which is the run's DescribedInput


def share_track_models(track: nn.ModuleDict, pred: nn.ModuleDict, names) -> list:
    """``--shared-track-model``: the described sources ``names`` get ONE track encoder and ONE predictor, so that
    a track's description alone (its species among the fields) tells the sources' tracks apart, and the predictor
    can be asked for a species whose source it never saw.

    Done by sharing the modules, in place: every learned weight of a described track encoder
    (:data:`SHARED_TRACK_PARTS`: its blocks, its last norm and its map to ``d_z``; the first layer is the run's
    :class:`DescribedInput`, already one for all) becomes the first name's, and ``pred[n]`` becomes the first
    name's :class:`Predictor`, the same object. What a source's table alone decides stays that source's, as
    buffers of its own :class:`TrackEncoder`: the running statistics of its columns (``inorm.mean``,
    ``inorm.var``), what the first layer needs to know of each column (``desc_index``, ``desc_sub``,
    ``desc_weight``, ``desc_text``) and which columns are signed. None of them is a learned weight.

    The checkpoint's layout does not change, so everything that reads ``track["<source>.<name>"]`` and
    ``pred["<source>.<name>"]`` reads a shared run as it reads any other: every shared source's keys are there,
    and those of the shared parts hold the same tensors (saved once: ``torch.save`` stores a tensor that several
    keys share one time). :func:`shared_state_differs` checks that of a loaded checkpoint. A source that is not
    in ``names`` (its tracks have no descriptions) keeps its own encoder and predictor.

    Returns ``names`` as a list: what the checkpoint and the record name as ``shared_sources``."""
    names = list(names)
    if not names:
        raise ValueError("a shared track model needs at least one described source")
    lead = names[0]
    shapes = lambda m: {k: tuple(v.shape) for k, v in m.state_dict().items()}                    # noqa: E731
    for n in names:
        if not getattr(track[n], "described", False) or not getattr(pred[n], "asks", False):
            raise ValueError(f"a shared track model is for described sources: the tracks of {n} have no "
                             "descriptions")
        if track[n].kind != track[lead].kind or pred[n].kind != pred[lead].kind:
            raise ValueError(f"{n} and {lead} have track encoders or predictors of different kinds")
        for part in SHARED_TRACK_PARTS:
            if shapes(getattr(track[n], part)) != shapes(getattr(track[lead], part)):
                raise ValueError(f"the track encoders of {n} and {lead} differ in the shape of {part}")
        if shapes(pred[n]) != shapes(pred[lead]):
            raise ValueError(f"the predictors of {n} and {lead} differ in shape")
    for n in names[1:]:
        for part in SHARED_TRACK_PARTS:
            setattr(track[n], part, getattr(track[lead], part))
        pred[n] = pred[lead]
    return names


def shared_state_differs(track_state: dict, pred_state: dict, names) -> list:
    """Of a saved shared track model (:func:`share_track_models`): the keys under which a source of ``names``
    holds another value than the first of them, where all must hold the same. Empty: the checkpoint is what a
    shared run saves. A key a source lacks is named too."""
    names = list(names)
    lead, out = names[0], []
    for state, shared in ((track_state, lambda k: k.split(".", 1)[0] in SHARED_TRACK_PARTS), (pred_state, None)):
        mine = {k[len(lead) + 1:]: v for k, v in state.items() if k.startswith(lead + ".")}
        for k, v in mine.items():
            if shared is not None and not shared(k):
                continue
            for n in names[1:]:
                w = state.get(f"{n}.{k}")
                if w is None or w.shape != v.shape or not torch.equal(w, v):
                    out.append(f"{n}.{k}")
    return out


@torch.no_grad()
def unit_scale_shared_(linear: nn.Linear, zs: list, weights=None) -> tuple[float, list]:
    """:func:`unit_scale_` for a map that several sources share: ``zs`` holds each source's output of it, and
    ``linear`` is rescaled once, so that the weighted mean over the sources of each one's mean spread over
    dimensions is 1 (``weights``: how often a step draws each; equal without). Returns the factor and the
    sources' spreads before it."""
    spreads = [float(z.reshape(-1, z.shape[-1]).float().std(0).mean()) for z in zs]
    w = np.ones(len(spreads)) if weights is None else np.asarray(weights, dtype=np.float64)
    f = 1.0 / max(float((np.asarray(spreads) * w).sum() / w.sum()), 1e-6)
    linear.weight.mul_(f)
    if linear.bias is not None:
        linear.bias.mul_(f)
    return f, spreads



class Readout(nn.Module):
    """Per cell: DNA state -> the normalised value of every track column (:meth:`TrackEncoder.normalised`).

    The redesign (Anton, 18 Dec, D15 on b2bdaad): the merged model answers for the hidden cell types' measurements
    **itself**, through its own weights, instead of a ridge fitted afterwards on its states. It is the mirror of
    :class:`TrackFuse`'s ``inp``, which takes the visible columns in; :func:`readout_loss` scores only the columns
    the step hid, so the head is never shown a target it was given as an input.

    A linear map, like the fuse layer and the embedding: what the answer needs has to be in the DNA encoder's
    states, as for :class:`Predictor`. It starts at zero, so at step 0 it answers each column's genome mean (0,
    after the running statistics) and the loss is the targets' own variance; the DNA trunk feels it from step 1 on.

    Its output is the *normalised* value, not log1p of the table. The normalisation is per column and affine with a
    positive scale, so a correlation against it is the same number as a correlation against log1p of the table: the
    readout's score is comparable with a ridge's, column by column."""

    def __init__(self, columns: int, d_dna: int) -> None:
        super().__init__()
        self.out = nn.Linear(d_dna, columns)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:        # [B, cells, d_dna] -> [B, cells, columns]
        return self.out(h)


def grad_norms(terms: dict, params: list) -> dict:
    """The norm of each loss term's gradient **on the same parameters, from the same batch**.

    What a weight is actually doing to a shared encoder, which the terms' own sizes do not say (astra,
    652182472: "a readout loss one quarter the size of the prediction loss does not imply one quarter the
    influence on the shared encoder" — I had reasoned from the loss values, which was wrong). Pass the terms
    already multiplied by their weights, since that is the quantity that reaches the parameters.

    Equal norms are **not** a goal: this is a diagnostic to read beside a validation score, never a target to
    tune to. A term whose gradient does not reach ``params`` at all reports 0.0 rather than failing, which is
    the honest answer for a zero-initialised head at its first step."""
    out = {}
    for name, term in terms.items():
        gs = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
        total = sum(float(g.detach().float().pow(2).sum()) for g in gs if g is not None)
        out[name] = math.sqrt(total)
    return out


def scored_columns(covered: torch.Tensor, visible: torch.Tensor | None, sub: int = 1) -> torch.Tensor:
    """The columns a readout step is scored on, ``[B, columns]``: measured in this window (``covered``
    ``[B, channels]``, each channel repeated over the ``sub`` sub-bins it holds, as :meth:`TrackEncoder.forward`
    repeats it) **and** hidden from the model (``visible`` ``[columns]``; None, or a step that shows nothing:
    every measured column)."""
    cols = covered.repeat(1, sub)
    return cols if visible is None else cols & ~visible


def readout_loss(p: torch.Tensor, xn: torch.Tensor, scored: torch.Tensor,
                 known: torch.Tensor | None = None) -> torch.Tensor:
    """Mean squared error of a :class:`Readout`'s answer ``p`` ``[B, cells, columns]`` against the normalised
    table ``xn`` of the same shape, over the columns ``scored`` ``[B, columns]`` alone — in training, the ones the
    step hid *and* the genome measures. Averaged over the scored scalars, so it does not change with how many
    columns a step hides. Zero (and with no gradient) when a step scores nothing. ``known`` ``[B, cells, columns]``
    bool (a table with a value store, :func:`split_known`): only the cells where the column has a value are
    scored, and the average is over those."""
    m = scored.unsqueeze(1).to(torch.float32)
    if known is not None:
        m = m * known.to(torch.float32)
        n = float(m.sum())
    else:
        n = float(m.sum()) * p.shape[1]
    if n == 0:
        return p.sum().float() * 0.0
    return (((p.float() - xn.float()) ** 2) * m).sum() / n


class Embedding(nn.Module):
    """The DNA states' embedding into the shared space, a linear map: the endpoint the DNA side's regulariser acts
    on (SADL's projector output). The prediction does not pass through it."""

    def __init__(self, c: JTrackConfig) -> None:
        super().__init__()
        self.out = nn.Linear(c.d_dna, c.d_z)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.out(h)


def core_states(model, h: torch.Tensor, ctx: torch.Tensor | None = None, norm: bool = True) -> torch.Tensor:
    """A ``KronGenome``'s KronLSTM core over cells ``h`` ``[B, cells, d_model]``, each row its own segment.
    ``norm=False``: the last layer's output before the core's final normalisation."""
    b, bins = h.shape[0], h.shape[1]
    cu = torch.arange(0, b * bins + 1, bins, device=h.device, dtype=torch.int32)
    ck = bool(getattr(model, "checkpoint_core", False)) and torch.is_grad_enabled()
    return model.run_core(h.reshape(1, b * bins, -1), cu, rows=b, ctx=ctx, checkpoint=ck,
                          **({} if norm else {"norm": False})).reshape(b, bins, -1)


def dna_states(model, seq: torch.Tensor, extra: torch.Tensor | None = None, norm: bool = True) -> torch.Tensor:
    """A ``KronGenome``'s core states ``[B, L / 2**n_down, d_model]`` of ``seq`` ``[B, L]``: the convolution tower
    down to the cells and the KronLSTM core, each row its own segment, as ``KronGenome.forward`` before its decoder.
    Nothing past the core runs. ``norm=False``: the last layer's output before the core's final normalisation
    (``model.core_norm`` of it is the usual state)."""
    b = seq.shape[0]
    x, _ = model.encode(seq, None)
    h = x.transpose(1, 2)
    ctx = None
    if getattr(model, "context", None) is not None:
        ctx = model.context_rows(None, b, seq.device)
        h = h + ctx.unsqueeze(1).to(h.dtype)
    if extra is not None:                       # the merged design: the visible tracks, added to the DNA cells
        h = h + extra.to(h.dtype)
    return core_states(model, h, ctx, norm)


# ----------------------------------------------------------------------------------------------- described tracks

# Described tracks (DECISIONS D48, step 1). A track is named by a description instead of by its column: the sum
# of one learned vector per field (its assay, its tissue or cell type, its strand, its species). The track encoder's
# first layer is computed from the descriptions of a few tracks drawn for the window, so a tissue or an assay is one
# vector that every track with it shares, a new tissue is one new vector, and the layer's size does not grow with
# the number of tracks. Species enters here, on the track side; the DNA encoder never sees it.

DESCRIBED_FIELDS = ("assay", "tissue", "strand", "species")   # the default description
FOCUS_FIELDS = ("tissue", "assay")                            # a focused draw shares one value of one of these
UNKNOWN = "unknown"                                           # every field's index 0
FIRST_STD = 1.0 / math.sqrt(3.0)   # the spread per unit of nn.Linear(n, width) on unit-variance columns at its
#                                    default start (weights uniform on +-1/sqrt(n): variance 1 / (3 n) each)


def unit_spread(h: torch.Tensor) -> float:
    """The root of the mean variance per unit of ``h`` ``[..., width]`` over everything before the last axis:
    the first layer's spread, as :data:`FIRST_STD` counts it."""
    return float(h.detach().float().reshape(-1, h.shape[-1]).var(0).mean().sqrt())


def description_of(row: dict) -> dict:
    """A label table row (``column_labels.py``: one row per track channel of a source list) as field -> key.
    ``tissue`` is the biosample's ontology id where the table has one, else its name in lower case; ``species``
    is the genome (the table's own species column is empty for a third of the sources); a track with no strand
    in its id is ``unstranded``, which is a value, not a gap; ``target`` (a ChIP-seq or eCLIP track's protein or
    mark) is there for a run that names it among its fields. An empty cell is ``unknown``. ``tissue_key``, where
    a row has it, is the tissue's key whatever the other two cells say: :func:`read_track_labels` sets it from a
    key map (one tissue named two ways by two origins), and no label table has the column by itself."""
    text = lambda k: str(row.get(k) or "").strip()                     # noqa: E731
    return dict(assay=text("assay") or UNKNOWN,
                tissue=text("tissue_key") or text("biosample_term_id") or text("biosample_term").lower() or UNKNOWN,
                strand=text("strand") or "unstranded", species=text("genome") or UNKNOWN,
                target=text("target") or UNKNOWN)


def is_unusable(row: dict) -> bool:
    """The table's ``do_not_use`` column says why this track's labels are wrong (a sample of another tissue than
    its name): it stays a plain target where it is one, and is never drawn, so its wrong label is never taught."""
    return bool(str(row.get("do_not_use") or "").strip())


def is_masked(row: dict) -> bool:
    """The list holds this track out (the table's ``masked`` column): never drawn in training."""
    return str(row.get("masked") or "0").strip().lower() not in ("", "0", "false", "no")


class TrackVocab:
    """The values each field of a description can take: ``keys[field]`` is a list whose position is the index of
    the field's vector, ``unknown`` first. Saved with the checkpoint, so that a checkpoint says what its vectors
    stand for and a later table with other values is seen (:meth:`missing`)."""

    def __init__(self, fields, keys: dict) -> None:
        self.fields = [str(f) for f in fields]
        self.keys = {f: [str(k) for k in keys[f]] for f in self.fields}
        for f in self.fields:
            if not self.keys[f] or self.keys[f][0] != UNKNOWN or len(set(self.keys[f])) != len(self.keys[f]):
                raise ValueError(f"vocabulary of {f}: distinct keys with {UNKNOWN!r} first, got {self.keys[f][:4]}")
        self.at = {f: {k: i for i, k in enumerate(self.keys[f])} for f in self.fields}

    @classmethod
    def build(cls, rows, fields=DESCRIBED_FIELDS) -> "TrackVocab":
        """From label rows: every value a track that is **not held out** has, sorted. A value only held-out
        tracks have gets no vector (it would never be trained): such a track reads as ``unknown`` in that field
        until the value is added (:func:`add_description`)."""
        seen = {f: set() for f in fields}
        for r in rows:
            if is_masked(r):
                continue
            d = description_of(r)
            for f in fields:
                seen[f].add(d[f])
        return cls(fields, {f: [UNKNOWN] + sorted(seen[f] - {UNKNOWN}) for f in fields})

    def index(self, row: dict) -> list[int]:
        """A label row's description as one index per field (0 for a value the vocabulary does not hold)."""
        d = description_of(row)
        return [self.at[f].get(d[f], 0) for f in self.fields]

    def missing(self, rows) -> dict:
        """field -> the values of rows that are not held out and have no vector here: what a table made later
        would add."""
        out = {f: set() for f in self.fields}
        for r in rows:
            if not is_masked(r):
                d = description_of(r)
                for f in self.fields:
                    if d[f] not in self.at[f]:
                        out[f].add(d[f])
        return {f: sorted(v) for f, v in out.items() if v}

    def sizes(self) -> dict:
        return {f: len(self.keys[f]) for f in self.fields}

    def to_dict(self) -> dict:
        return dict(fields=list(self.fields), keys={f: list(self.keys[f]) for f in self.fields})

    @classmethod
    def from_dict(cls, d: dict) -> "TrackVocab":
        return cls(d["fields"], d["keys"])

    def words(self) -> str:
        return ", ".join(f"{len(self.keys[f]) - 1} values of {f}" for f in self.fields)


def read_tissue_key_map(path: str | Path) -> dict:
    """A tissue key map, ``{from: to}``: a tab-separated file of two columns, the tissue key a label row has
    (:func:`description_of`: the ontology id, or the name in lower case) and the key it is to have, so that one
    tissue named two ways (GTEx by name, ENCODE by ontology id) is one vector. A first line ``from<TAB>to`` is
    the header; empty lines and lines that start with ``#`` are skipped; further columns are notes. A key given
    two targets, or a target that is itself mapped on (a chain), is an error."""
    out: dict = {}
    for n, line in enumerate(open(path), 1):
        cells = [c.strip() for c in line.rstrip("\n").split("\t")]
        if not line.strip() or line.startswith("#") or (not out and cells[:2] == ["from", "to"]):
            continue
        if len(cells) < 2 or not cells[0] or not cells[1]:
            raise ValueError(f"{path}, line {n}: two tab-separated cells are needed, from and to")
        if out.get(cells[0], cells[1]) != cells[1]:
            raise ValueError(f"{path}, line {n}: {cells[0]!r} is mapped to {out[cells[0]]!r} and to {cells[1]!r}")
        out[cells[0]] = cells[1]
    chained = sorted(set(out) & set(out.values()))
    if chained:
        raise ValueError(f"{path}: {chained[:4]} are both mapped and mapped to: a map is applied once")
    return out


def read_track_labels(path: str | Path, tissue_keys: dict | None = None) -> dict:
    """The label table as ``(list_source, store_key) -> rows in the store's channel order``. A store whose
    channel numbers are not 0, 1, 2, ... once each is an error: a row would then describe another channel.
    ``tissue_keys`` (:func:`read_tissue_key_map`): a row whose tissue key is in the map gets the mapped key as
    ``tissue_key``, which every later reading of the row uses (:func:`description_of`); the row's own cells
    stay. None: the rows as the table has them."""
    import csv

    out: dict = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if tissue_keys:
                to = tissue_keys.get(description_of(r)["tissue"])
                if to is not None:
                    r["tissue_key"] = to
            out.setdefault((r["list_source"], r["store_key"]), []).append(r)
    for key, rows in out.items():
        rows.sort(key=lambda r: int(r["channel"]))
        if [int(r["channel"]) for r in rows] != list(range(len(rows))):
            raise ValueError(f"{path}: the rows of {key[0]}/{key[1]} do not number its channels 0 to {len(rows) - 1}")
    return out


def track_key(row: dict) -> str:
    """A track's key in a file of description vectors: ``list_source/store_key/track`` of its label row (the
    track id alone is not enough: the same id sits in two stores of a list, and in two sources)."""
    return f"{row.get('list_source')}/{row.get('store_key')}/{row.get('track')}"


def read_description_vectors(path: str | Path) -> tuple[list, np.ndarray, dict]:
    """A file with one fixed vector per track (``scripts/kron_dna/make_description_vectors.py``: a text line of
    the track's metadata, embedded by a text model): ``(keys, vectors [tracks, width] float32, sidecar)``.
    ``.npz``: the arrays ``keys`` (:func:`track_key`) and ``vectors``; ``.safetensors``: the tensor ``vectors``,
    its keys in the sidecar. The sidecar, ``<file>.json``, says which model, which template and when, and is
    required: a vector whose text is not on record cannot be made again."""
    path = Path(path)
    side = Path(str(path) + ".json")
    if not side.exists():
        raise ValueError(f"{path}: no sidecar {side.name} (model, template, date)")
    sidecar = json.load(open(side))
    if any(not sidecar.get(k) for k in ("model", "template", "date")):
        raise ValueError(f"{side}: model, template and date are needed")
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            keys, vectors = [str(k) for k in z["keys"]], np.asarray(z["vectors"], dtype=np.float32)
    elif path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        keys, vectors = [str(k) for k in sidecar.get("keys") or []], load_file(path)["vectors"].astype(np.float32)
    else:
        raise ValueError(f"{path}: a .npz or a .safetensors file")
    if vectors.ndim != 2 or len(keys) != len(vectors) or len(set(keys)) != len(keys) or not len(keys):
        raise ValueError(f"{path}: {len(keys)} keys ({len(set(keys))} distinct) for vectors of shape {vectors.shape}")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{path}: a vector is not finite")
    return keys, vectors, {k: v for k, v in sidecar.items() if k != "keys"}


class DescribedTracks:
    """One source's tracks with their descriptions, and how a step draws among them. A *track* is one channel of
    one store; it has one table column, or with ``finest`` one per sub-bin of the cell (:class:`TrackTable`).

    ``names``, ``channels``, ``subs``: the table's stores, their channels and sub-bins per cell; ``labels``:
    store name -> its label rows in channel order (:func:`read_track_labels`; a store without rows has no
    description); ``ids`` and ``folders`` (optional, per store): the store's own channel ids and folder name,
    checked against the rows' ``track`` and ``store`` so that a table made for another version of a store
    (another order, another set of held-out tracks) is refused instead of describing the wrong channels.

    A track can be drawn when it has a description and the list does not hold it out.

    ``text_at`` (a run with description vectors): :func:`track_key` -> the track's row in the run's table of
    text vectors, 1 or more; row 0 is "no vector". ``text`` then holds each track's row. A track that can be drawn
    must have one (a held-out or skipped track may lack it, and reads row 0)."""

    def __init__(self, names, channels, subs, labels: dict, vocab: TrackVocab, ids=None, folders=None,
                 text_at: dict | None = None) -> None:
        self.vocab = vocab
        self.n = int(sum(c * k for c, k in zip(channels, subs)))
        index, described, masked, first, step, sub, text = [], [], [], [], [], [], []
        skip, seen = [], set()     # tracks never drawn: unusable labels, or a second copy of a track drawn already
        at = 0
        for i, (name, c, k) in enumerate(zip(names, channels, subs)):
            rows = labels.get(name)
            if rows is not None:
                if len(rows) != c:
                    raise ValueError(f"{name}: the label table has {len(rows)} rows for {c} channels")
                if ids is not None and ids[i] is not None and [r.get("track") for r in rows] != list(ids[i]):
                    raise ValueError(f"{name}: the label table names other tracks than the store, or in another "
                                     f"order: make the table again for this list")
                if folders is not None and folders[i] and {r.get("store") for r in rows} != {folders[i]}:
                    raise ValueError(f"{name}: the label table was made for the store "
                                     f"{sorted({str(r.get('store')) for r in rows})[0]}, the list reads "
                                     f"{folders[i]}: make the table again for this list")
            for ch in range(c):
                r = rows[ch] if rows is not None else None
                index.append(vocab.index(r) if r is not None else [0] * len(vocab.fields))
                described.append(r is not None)
                text.append(int(text_at.get(track_key(r), 0)) if text_at is not None and r is not None else 0)
                masked.append(r is not None and is_masked(r))
                tid = (r.get("track"), str(r.get("bin") or "")) if r is not None and r.get("track") else None
                again = tid is not None and not masked[-1] and tid in seen   # the same track, same bin, in two stores
                skip.append(r is not None and (is_unusable(r) or again))
                if tid is not None and not masked[-1] and not skip[-1]:
                    seen.add(tid)
                first.append(at + ch)
                step.append(c)
                sub.append(k)
            at += c * k
        as_ = lambda v, t: np.asarray(v, dtype=t)                          # noqa: E731
        self.index = as_(index, np.int64).reshape(len(first), len(vocab.fields))
        self.described, self.masked = as_(described, bool), as_(masked, bool)
        self.first, self.step, self.sub = as_(first, np.int64), as_(step, np.int64), as_(sub, np.int64)
        self.skipped = as_(skip, bool)
        self.eligible = self.described & ~self.masked & ~self.skipped
        self.text = as_(text, np.int64)
        if text_at is not None and (self.eligible & (self.text == 0)).any():
            t = int(np.flatnonzero(self.eligible & (self.text == 0))[0])
            raise ValueError(f"{int((self.eligible & (self.text == 0)).sum())} tracks that can be drawn have no "
                             f"description vector in the file (the first: track {t} of the source, column "
                             f"{int(self.first[t])}): make the file again from this label table")
        self.focus = [vocab.fields.index(f) for f in FOCUS_FIELDS if f in vocab.fields]
        self.width = int(self.sub[self.eligible].max()) if self.eligible.any() else 1   # columns of a drawn track

    def columns(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per table column, for :meth:`TrackEncoder.describe`: ``(index [columns, fields], sub-bin [columns],
        weight [columns])``. A track's sub-bins share its description and each weighs 1 / their number, so every
        track weighs the same in the first layer's mean whatever its resolution; a column that cannot be drawn
        weighs 0."""
        index = np.zeros((self.n, self.index.shape[1]), dtype=np.int64)
        sub = np.zeros(self.n, dtype=np.int64)
        weight = np.zeros(self.n, dtype=np.float32)
        for t in range(len(self.first)):
            cols = self.first[t] + self.step[t] * np.arange(self.sub[t])
            index[cols], sub[cols] = self.index[t], np.arange(self.sub[t])
            weight[cols] = 1.0 / self.sub[t] if self.eligible[t] else 0.0
        return index, sub, weight

    def text_columns(self) -> np.ndarray:
        """Per table column, for :meth:`TrackEncoder.describe_text`: the row of its track's text vector in the
        run's table (a track's sub-bins share it; 0: none)."""
        out = np.zeros(self.n, dtype=np.int64)
        for t in range(len(self.first)):
            out[self.first[t] + self.step[t] * np.arange(self.sub[t])] = self.text[t]
        return out

    def draw(self, rng: np.random.Generator, k: int, focused: float = 0.5, covered: np.ndarray | None = None,
             store: np.ndarray | None = None, store_share: float | None = None) -> np.ndarray:
        """:meth:`draw_flagged`'s tracks alone."""
        return self.draw_flagged(rng, k, focused, covered, store, store_share)[0]

    def draw_flagged(self, rng: np.random.Generator, k: int, focused: float = 0.5,
                     covered: np.ndarray | None = None, store: np.ndarray | None = None,
                     store_share: float | None = None) -> tuple[np.ndarray, bool]:
        """The tracks of one window, increasing: at most ``k`` of those that can be drawn and, with ``covered``
        (``[columns]`` bool, :meth:`TrackTable.read`'s), that the window measures; all of them when they are
        fewer. With probability ``focused`` the draw is *focused*: one of the focus fields (tissue, assay) is
        picked at random among those that have a value two tracks or more share here, then one such value at
        random (each value the same chance, however many tracks it has; ``unknown`` is no value), and the draw
        is among the tracks with it. Otherwise, and when no value is shared, it is uniform over the tracks.
        Never a held-out track, whatever ``covered`` says. With the tracks comes whether the draw was focused
        in fact (false for one that was meant to be and found no shared value).

        ``store`` (``[tracks]`` bool) with ``store_share`` P (--drawn-store-share; None: the draw above, number
        for number): the tracks of the stores that draw channels get a part of the window of their own.
        ``P * k`` of the ``k`` places are theirs (a whole number where ``P * k`` is one; else the next one up
        with the chance of the fraction, so a single-track window, ``k`` = 1, is such a track with chance P),
        taken uniformly among those of them that can be drawn and that the window measures, which are the
        channels the store drew for this window; fewer when the store offers fewer. The places left go to the
        other tracks by the rule above, focus included: a focused draw narrows the other tracks alone, and may
        fill fewer places than it has. A window whose other tracks are none gives every place to the store's."""
        ok = self.eligible if covered is None else self.eligible & np.asarray(covered, dtype=bool)[self.first]
        if store is not None and store_share is not None:
            mine = np.flatnonzero(ok & store)
            ok = ok & ~store
            want = float(store_share) * int(k)
            m = int(np.floor(want + 1e-9))
            if want - m > 1e-9:
                m += int(rng.random() < want - m)
            m = min(m, len(mine), int(k)) if ok.any() else min(len(mine), int(k))
            if len(mine) > m:
                mine = rng.choice(mine, m, replace=False)
            k = int(k) - len(mine)
            if k == 0:                                 # no place left for another track: none is drawn
                return np.sort(mine), False
        else:
            mine = None
        pool, narrowed = np.flatnonzero(ok), False
        if rng.random() < focused:
            shared = []
            for f in self.focus:
                v = self.index[pool, f]
                values = np.flatnonzero(np.bincount(v[v > 0], minlength=1) >= 2)
                if len(values):
                    shared.append((f, values))
            if shared:
                f, values = shared[int(rng.integers(len(shared)))]
                pool = pool[self.index[pool, f] == values[int(rng.integers(len(values)))]]
                narrowed = True
        if len(pool) > k:
            pool = np.sort(rng.choice(pool, int(k), replace=False))
        if mine is not None:
            pool = np.sort(np.concatenate([mine, pool]))
        return pool, narrowed

    def take(self, x: np.ndarray, covered: np.ndarray, tracks: np.ndarray, k: int
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The drawn tracks' columns of a window, padded to a fixed size so windows stack: ``(x [cells, K],
        columns [K] int64, ok [K] bool)`` with K = ``k`` x the most sub-bins a drawable track has. ``ok``: a
        drawn track's column that the window measures; padding reads zero, names column 0 and is not ok. What
        goes on to the model is these K columns, whatever the table's width. ``x``: the window's table, or
        one window read packed (:class:`Packed`, a source that also draws channels of a large store): the same
        columns come out of either."""
        cols = np.concatenate([self.first[t] + self.step[t] * np.arange(self.sub[t]) for t in tracks]
                              or [np.zeros(0, dtype=np.int64)])
        size = int(k) * self.width
        if len(cols) > size:
            raise ValueError(f"{len(tracks)} tracks drawn for room of {k}")
        if isinstance(x, Packed):
            if len(x) != 1:
                raise ValueError("tracks are drawn for one window at a time")
            got = x.columns(cols)
            out = np.zeros((got.shape[0], size), dtype=got.dtype)
        else:
            out = np.zeros((x.shape[0], size), dtype=x.dtype)
            got = x[:, cols]
        picked, ok = np.zeros(size, dtype=np.int64), np.zeros(size, dtype=bool)
        out[:, :len(cols)], picked[:len(cols)] = got, cols
        ok[:len(cols)] = np.asarray(covered, dtype=bool)[cols]
        return out, picked, ok

    def held_columns(self) -> np.ndarray:
        """Per table column: it belongs to a track the label table holds out (``masked``)."""
        out = np.zeros(self.n, dtype=bool)
        for t in np.flatnonzero(self.masked):
            out[self.first[t] + self.step[t] * np.arange(self.sub[t])] = True
        return out

    def words(self) -> str:
        n, e = len(self.first), int(self.eligible.sum())
        return (f"{int(self.described.sum())} of {n} tracks have descriptions, {int(self.masked.sum())} of them "
                f"held out and never drawn, {int((self.skipped & ~self.masked).sum())} skipped (labels marked do_not_use, or "
                f"a second copy of a track), {e} can be drawn")


def described_tracks(source: str, table, labels: dict, vocab: TrackVocab, text_at: dict | None = None
                     ) -> DescribedTracks:
    """:class:`DescribedTracks` of a source's :class:`TrackTable`, from the label table's rows of that source
    (:func:`read_track_labels`), each store checked against its own ids and folder where it has them.
    ``text_at``: :class:`DescribedTracks`'s."""
    own = {name: labels[(source, name)] for name in table.names if (source, name) in labels}
    ids = [list(st.ids) if getattr(st, "ids", None) is not None else None for st in table.stores]
    folders = [Path(str(st.path)).name if getattr(st, "path", None) else None for st in table.stores]
    return DescribedTracks(table.names, table.channels, table.subs, own, vocab, ids, folders, text_at)


class DescribedInput(nn.Module):
    """The first layer of every described track encoder of a run, and the vectors a description is made of.

    A track's description ``d`` is the sum of one vector per field (``emb``; ``desc_width`` wide), plus, for a
    store read finer than the cell, a vector for the sub-bin (zero at the start, so the sub-bins of a cell
    start alike). ``map`` turns it into the track's weight in the first layer, ``[width]``: a linear map
    (``hidden`` 0) or a two-layer one. The default is two layers: a description is a *sum* over fields, so a
    linear map can only give a weight that is a sum of an assay's part and a tissue's part, and what an assay
    means in a tissue (the product) needs the hidden layer.

    The layer's output for a window is the **mean** over the drawn, covered tracks of ``x_t * map(d_t)``
    (``x_t`` the track's normalised values per cell), plus a bias: ``[B, cells, width]``. A mean, not a sum: its
    size does not grow with the number drawn, and it is bounded by one track's. How it falls below that depends
    on the data: tracks that agree (one tissue, many assays of an active region) keep the size of one, tracks
    that are independent average out as 1 / sqrt(number). So at the start the map is scaled to give one track
    with unit-variance values the spread :data:`FIRST_STD` per unit, which is what ``nn.Linear(columns, width)``
    gives the old path on unit-variance columns, and a run then brings the measured spread of its own draws to
    the same number once, before the first step (:meth:`scale_to_`), as it does for the states.

    The predictor is told which tracks were drawn by :meth:`asked`: the mean over the drawn, covered tracks of
    ``ask(d_t)``, a two-layer map of each track's complete description (``ask``; ``desc_width`` wide again). The
    map comes before the mean on purpose. A description is a sum over fields, so the mean of the descriptions
    themselves keeps how often each assay and each tissue was drawn and loses which assay went with which
    tissue: two tracks with their tissues swapped give the same mean. The hidden layer is ``hidden`` wide
    (``desc_width`` where ``hidden`` is 0: this map is never linear).

    One module for all sources: a tissue's vector is the same for the human and the mouse tracks, and the
    species is one more field.

    Text vectors (``text`` > 0: their width). Each track also has a fixed vector from a file, a text model's
    embedding of a line of its metadata (:func:`read_description_vectors`). Its description is then the sum
    above plus ``text_map`` (linear, no bias) of that vector, centred by ``text_mean`` and divided by the one
    number ``text_scale``: a text model puts every such line in one narrow cone (embeddinggemma's cosines between
    tissue names all lie in 0.82 to 0.96), so raw vectors differ by a few per cent of their length. Both
    statistics are taken over the tracks training can draw, once (:meth:`set_text`), and saved with the weights.
    ``text_only``: the tissue's lookup vector is left out of the sum, so the tissue is known through the text
    alone and a tissue no track was trained on needs no fitted vector; the other fields keep their lookup
    vectors. The map starts at the size of one field's vector, so with ``text_only`` a description starts as
    large as without text. The table of vectors is not saved (the file is on the run's record); a track at row 0
    has no text part."""

    def __init__(self, vocab: TrackVocab | dict, width: int, out: int, hidden: int = 0, subs: int = 1,
                 text: int = 0, text_only: bool = False, text_alone: bool = False) -> None:
        super().__init__()
        self.vocab = vocab if isinstance(vocab, TrackVocab) else TrackVocab.from_dict(vocab)
        self.width, self.out, self.hidden, self.subs = int(width), int(out), int(hidden), int(subs)
        self.emb = nn.ModuleDict({f: nn.Embedding(len(self.vocab.keys[f]), self.width) for f in self.vocab.fields})
        for e in self.emb.values():                            # the sum over fields has unit variance per unit
            nn.init.normal_(e.weight, std=1.0 / math.sqrt(len(self.vocab.fields)))
        self.extra = nn.ModuleDict({f: nn.ParameterList() for f in self.vocab.fields})   # :func:`add_description`
        self.sub = nn.Embedding(max(self.subs, 1), self.width)
        nn.init.zeros_(self.sub.weight)
        if self.hidden:
            self.map = nn.Sequential(nn.Linear(self.width, self.hidden), nn.GELU(), nn.Linear(self.hidden, self.out))
        else:
            self.map = nn.Sequential(nn.Linear(self.width, self.out))
        for lin in self.map:
            if isinstance(lin, nn.Linear):
                nn.init.normal_(lin.weight, std=1.0 / math.sqrt(lin.in_features))
                nn.init.zeros_(lin.bias)
        self.bias = nn.Parameter(torch.zeros(self.out))
        ask_hidden = self.hidden or self.width         # built after the map: the map draws the weights it drew
        self.ask = nn.Sequential(nn.Linear(self.width, ask_hidden), nn.GELU(), nn.Linear(ask_hidden, self.width))
        for lin in (self.ask[0], self.ask[2]):
            nn.init.normal_(lin.weight, std=1.0 / math.sqrt(lin.in_features))
            nn.init.zeros_(lin.bias)
        with torch.no_grad():        # one track's weight: root mean square FIRST_STD, which is the spread per
            g = torch.Generator().manual_seed(0)               # unit of its unit-variance values times the weight
            self.scale_to_(self.map(torch.randn(4096, self.width, generator=g)).pow(2).mean().sqrt())
        # ``text_alone``: no field's lookup vector enters the sum, so a track is known through its text vector alone
        # (the lookup tables stay in the module, unused, so that the weights drawn for the rest do not move). The
        # map then starts at the size of a whole description. Tracks with one and the same line are one track.
        self.text_dim, self.text_alone = int(text), bool(text_alone)
        self.text_only = bool(text_only) or self.text_alone
        if self.text_only and not self.text_dim:
            raise ValueError("text_only goes with text vectors (text_alone too)")
        if self.text_dim:                              # built last: everything above draws the weights it drew
            self.text_map = nn.Linear(self.text_dim, self.width, bias=False)
            nn.init.normal_(self.text_map.weight, std=1.0 / math.sqrt(
                self.text_dim * (1 if self.text_alone else len(self.vocab.fields))))
            self.register_buffer("text_mean", torch.zeros(self.text_dim))
            self.register_buffer("text_scale", torch.ones(()))
            self.register_buffer("text_table", torch.zeros(1, self.text_dim), persistent=False)

    @torch.no_grad()
    def scale_to_(self, std: torch.Tensor | float, target: float = FIRST_STD) -> float:
        """Rescale the map's last layer so that an output measured at spread ``std`` has ``target``. The layer's
        output is linear in those weights (its bias and the layer's own bias start at zero), so the factor is
        exact at the start. Returns the factor."""
        f = float(target) / max(float(std), 1e-8)
        self.map[-1].weight.mul_(f)
        self.map[-1].bias.mul_(f)
        return f

    @torch.no_grad()
    def set_text(self, table, training=None) -> dict:
        """The run's table of text vectors, ``[tracks + 1, text]`` as the file has them (row 0: no vector, any
        content). ``training``: the rows of the tracks training can draw; given, the centre (their mean per
        dimension) and the scale (the root mean square of their centred values, one number) are taken from
        them, each row once. Not given: the statistics stay as they are (a checkpoint's, loaded with the
        weights). Returns what a record keeps of it."""
        table = torch.as_tensor(np.asarray(table), dtype=torch.float32)
        if table.ndim != 2 or table.shape[1] != self.text_dim:
            raise ValueError(f"text vectors of shape {tuple(table.shape)} for a layer built for width {self.text_dim}")
        self.text_table = table.to(self.text_mean.device)
        if training is not None:
            rows = torch.as_tensor(np.unique(np.asarray(training)), dtype=torch.long)
            rows = rows[rows > 0]
            if len(rows) < 2:
                raise ValueError("fewer than two training tracks with a text vector: no centre and no scale")
            own = table[rows].double()
            mean = own.mean(0)
            scale = (own - mean).pow(2).mean().sqrt()
            if not float(scale) > 0:
                raise ValueError("the training tracks' text vectors are all the same")
            self.text_mean.copy_(mean.float())
            self.text_scale.copy_(scale.float())
        return dict(width=self.text_dim, only=self.text_only, alone=self.text_alone, rows=int(table.shape[0]) - 1,
                    training_rows=None if training is None else int(len(rows)), scale=float(self.text_scale),
                    norm_of_the_centre=float(self.text_mean.norm()))

    def text_part(self, text: torch.Tensor) -> torch.Tensor:
        """The text part of the descriptions ``[..., desc_width]`` of tracks given by their rows ``[...]`` in
        the table: ``text_map`` of the centred, scaled vector; zero for row 0."""
        v = (self.text_table[text] - self.text_mean) / self.text_scale
        return self.text_map(v) * (text > 0).unsqueeze(-1).to(v.dtype)

    def vectors(self, f: str) -> torch.Tensor:
        """The field's vectors ``[values, desc_width]``, with those added since the checkpoint (``extra``)."""
        w = self.emb[f].weight
        return torch.cat([w, torch.stack(list(self.extra[f]))]) if len(self.extra[f]) else w

    def text_record(self) -> dict:
        """What a checkpoint says of its text vectors (``alone`` only when set: earlier checkpoints lack it)."""
        return dict(width=self.text_dim, only=self.text_only, **(dict(alone=True) if self.text_alone else {}))

    def describe(self, index: torch.Tensor, text: torch.Tensor | None = None) -> torch.Tensor:
        """Descriptions ``[..., desc_width]`` of vocabulary indices ``[..., fields]``; with text vectors, of
        those and the tracks' rows ``text`` ``[...]`` in the table of text vectors (required then: a description
        without its text part would be another track's)."""
        if not self.text_dim:
            return sum(F.embedding(index[..., i], self.vectors(f)) for i, f in enumerate(self.vocab.fields))
        if text is None:
            raise ValueError("this first layer describes tracks with text vectors: give the tracks' rows")
        return sum([F.embedding(index[..., i], self.vectors(f)) for i, f in enumerate(self.vocab.fields)
                    if not (self.text_alone or (self.text_only and f == "tissue"))], self.text_part(text))

    def asked(self, index: torch.Tensor, weight: torch.Tensor, text: torch.Tensor | None = None) -> torch.Tensor:
        """The summary of a window's drawn tracks, ``[B, desc_width]``: the mean of ``ask(d_t)`` over them, with
        the weights of the first layer's mean (``[B, K]``: 0 for a column that is not covered): what the
        predictor is asked for. Each track's complete description goes through the two-layer ``ask`` before the
        mean, so the summary holds which assay went with which tissue; the order of the tracks does not count.
        The sub-bin is no part of it. Zero when nothing is covered."""
        w = weight.float()
        a = self.ask(self.describe(index, text)).float()
        return (a * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp_min(1.0)

    def forward(self, xn: torch.Tensor, index: torch.Tensor, sub: torch.Tensor, weight: torch.Tensor,
                text: torch.Tensor | None = None) -> torch.Tensor:
        """``xn`` ``[B, cells, K]`` normalised values of the drawn columns, ``index`` ``[B, K, fields]`` and
        ``sub`` ``[B, K]`` what they are, ``weight`` ``[B, K]`` (a column's share of its track, 0 where it does
        not count) -> ``[B, cells, width]``. The weights of a track's columns add up to 1, so their sum is the
        number of tracks that count, and the product is one matrix product: nothing of size cells x K x width
        is held."""
        w = self.map(self.describe(index, text) + self.sub(sub))                # [B, K, width]
        tracks = weight.float().sum(1).clamp_min(1.0)                           # a window with none gives the bias
        xw = xn * (weight.float() / tracks.unsqueeze(1)).unsqueeze(1).to(xn.dtype)
        return torch.bmm(xw.to(w.dtype), w) + self.bias

    @torch.no_grad()
    def fold_(self) -> None:
        """Move the vectors added since the checkpoint into the fields' own tables, so the module saves and
        loads as one built from its (grown) vocabulary."""
        for f in self.vocab.fields:
            if len(self.extra[f]):
                table = self.vectors(f).detach().clone()
                self.emb[f] = nn.Embedding.from_pretrained(table, freeze=not self.emb[f].weight.requires_grad)
                self.extra[f] = nn.ParameterList()


def described_state(first: DescribedInput) -> dict:
    """What a checkpoint keeps of the described first layer under ``describe``: its vocabulary, its sizes and
    its weights (vectors added since are folded in first)."""
    first.fold_()
    return dict(vocab=first.vocab.to_dict(), width=first.width, out=first.out, hidden=first.hidden,
                subs=first.subs, state=first.state_dict(),
                **(dict(text=first.text_record()) if first.text_dim else {}))


def described_from(saved: dict) -> DescribedInput:
    """The described first layer of a checkpoint (its ``describe`` entry), with its weights. One with text
    vectors comes back with its map, centre and scale and without the table: :meth:`DescribedInput.set_text`
    gives it the file's vectors again."""
    text = saved.get("text") or {}
    first = DescribedInput(saved["vocab"], saved["width"], saved["out"], saved["hidden"], saved["subs"],
                           text=int(text.get("width", 0)), text_only=bool(text.get("only", False)),
                           text_alone=bool(text.get("alone", False)))
    first.load_state_dict(saved["state"])
    return first


def add_description(first: DescribedInput, key: str, field: str = "tissue", like: str | None = None,
                    freeze=()) -> list:
    """Add one value (a new tissue, by its key: the ontology id, or the name in lower case) to a loaded first
    layer and return the parameters to fit: a list holding that one new vector and nothing else.

    Every parameter of ``first`` and of the modules in ``freeze`` (the track encoders, predictors, the DNA
    encoder: whatever the fitting script will run) is frozen, so an optimiser given the returned list changes
    the new vector alone. The vector starts as ``like``'s (a tissue thought to be close), or as the mean of the
    field's vectors, which is the description of "a tissue" before anything is known of this one. The
    vocabulary grows by the key, whose index is the one a label row with it now gets; :meth:`DescribedInput.fold_`
    (or saving) moves the vector into the field's table afterwards."""
    vocab = first.vocab
    if field not in vocab.fields:
        raise ValueError(f"no field {field!r} in this checkpoint's descriptions ({vocab.fields})")
    key = str(key).strip()
    if not key or key in vocab.at[field]:
        raise ValueError(f"{field} {key!r} is empty or already has a vector")
    if like is not None and like not in vocab.at[field]:
        raise ValueError(f"{field} {like!r} (to start from) has no vector")
    for m in (first, *freeze):
        for p in m.parameters():
            p.requires_grad_(False)
    table = first.vectors(field).detach()
    start = table[vocab.at[field][like]] if like is not None else table[1:].mean(0) if len(table) > 1 else table[0]
    vector = nn.Parameter(start.clone())
    first.extra[field].append(vector)
    vocab.at[field][key] = len(vocab.keys[field])
    vocab.keys[field].append(key)
    return [vector]


# --------------------------------------------------------------------------------------------------------- losses

_T = 17   # points of the characteristic function, on [-3, 3]


def sigreg(z: torch.Tensor, n_dirs: int = 256, generator: torch.Generator | None = None) -> torch.Tensor:
    """Epps-Pulley distance of ``z`` ``[N, d]`` from N(0, I), averaged over ``n_dirs`` random unit directions: the
    squared gap between the projections' empirical characteristic function and exp(-t^2 / 2), weighted by the same
    Gaussian. No centring and no rescaling: a shifted, shrunk or flat ``z`` pays. Zero in expectation for a standard
    normal sample; :func:`sigreg_at_collapse` for a point."""
    z = z.float()
    dirs = torch.randn(z.shape[1], n_dirs, device=z.device, generator=generator)
    proj = z @ (dirs / dirs.norm(dim=0))                               # [N, n_dirs]
    t = torch.linspace(-3, 3, _T, device=z.device)
    arg = proj.unsqueeze(-1) * t
    gauss = torch.exp(-t.pow(2) / 2)
    return (((torch.cos(arg).mean(0) - gauss).pow(2) + torch.sin(arg).mean(0).pow(2)) * gauss).mean()


def sigreg_at_collapse() -> float:
    """:func:`sigreg` of states that are all zero: SADL's reference D(0)."""
    t = torch.linspace(-3, 3, _T)
    g = torch.exp(-t.pow(2) / 2)
    return float(((1 - g).pow(2) * g).mean())


def moments(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(level, corr)`` of ``z`` ``[N, d]``: ``level`` = mean over dimensions of relu(1 - std) + mean^2 (VICReg's
    variance term with a mean term), ``corr`` = the mean squared correlation between two different dimensions, in
    [0, 1]. Unlike :func:`sigreg` these have a gradient everywhere: at the point where every state is the same, on a
    shared mean far from zero, and when the variation has gone into few directions.

    ``corr`` is on correlations, not on covariances as in VICReg: a covariance penalty grows with the fourth power
    of the states' scale, so while the dimensions are still correlated (as a new track encoder's are: every channel
    carries the same coverage signal) the cheapest way to lower it is to shrink the states. Against relu(1 - std)
    at weight 5 it settled at a spread of 0.2 (trial 4). A correlation has no scale."""
    z = z.float()
    m = z.mean(0)
    c = z - m
    std = torch.sqrt(c.var(0) + 1e-4)
    corr = (c / std).T @ (c / std) / max(z.shape[0] - 1, 1)
    off = corr - torch.diag(torch.diag(corr))
    d = z.shape[1]
    return F.relu(1.0 - std).mean() + m.pow(2).mean(), off.pow(2).sum() / max(d * (d - 1), 1)


def standardised(z: torch.Tensor) -> torch.Tensor:
    """``z`` centred and divided by its mean spread over dimensions: what :func:`sigreg` tests when the level is
    held by :func:`moments` (the shape of the distribution alone)."""
    z = z.float()
    c = z - z.mean(0)
    return c / torch.sqrt(c.var(0) + 1e-4).mean()


@torch.no_grad()
def unit_scale_(linear: nn.Linear, z: torch.Tensor) -> float:
    """Rescale ``linear`` (the map that produced ``z`` ``[..., d]``) so that the mean spread of its output over
    dimensions is 1: the states start where the regulariser has a gradient. Returns the factor."""
    f = 1.0 / float(z.reshape(-1, z.shape[-1]).float().std(0).mean().clamp_min(1e-6))
    linear.weight.mul_(f)
    if linear.bias is not None:
        linear.bias.mul_(f)
    return f


def excitation(u: torch.Tensor, snr: float = 9.0, eps: float = 1e-6) -> torch.Tensor:
    """SADL's excitation (eq. 3) of ``u`` ``[N, d]``: logdet(I + snr * Cov(u) / e) / (d * log(1 + snr)), ``e`` the
    uncentred mean energy per coordinate. In [0, 1]: low when a mean shared by all samples carries the energy, and
    when the variation between samples sits in few directions."""
    u = u.float()
    c = u - u.mean(0, keepdim=True)
    cov = c.T @ c / u.shape[0]
    e = u.pow(2).mean().clamp_min(eps)
    eye = torch.eye(cov.shape[0], device=u.device, dtype=cov.dtype)
    return (torch.linalg.slogdet(eye + snr * cov / e)[1] / (cov.shape[0] * math.log1p(snr))).clamp(0.0, 1.0)


def transmission(h: torch.Tensor, z: torch.Tensor, snr: float = 9.0, ridge: float = 1e-3) -> torch.Tensor:
    """SADL's transmission (eq. 4-5) from ``h`` ``[N, dh]`` to ``z`` ``[N, dz]``: the same log-det form on their
    ridge-regularised canonical correlations, over min(dh, dz) directions. In [0, 1]: 1 when ``z`` is a full-rank
    linear function of ``h``."""
    h, z = h.float(), z.float()
    h, z = h - h.mean(0, keepdim=True), z - z.mean(0, keepdim=True)
    n = h.shape[0]

    def whiten(a: torch.Tensor) -> torch.Tensor:
        cov = a.T @ a / n
        cov = cov + ridge * cov.diagonal().mean().clamp_min(1e-12) * torch.eye(cov.shape[0], device=a.device)
        return torch.linalg.cholesky(cov)

    lh, lz = whiten(h), whiten(z)
    m = torch.linalg.solve_triangular(lh, h.T @ z / n, upper=False)                     # Lh^-1 Chz
    m = torch.linalg.solve_triangular(lz, m.T, upper=False).T                           # ... Lz^-T
    rho2 = torch.linalg.svdvals(m).clamp(0.0, 1.0).pow(2)
    k = min(h.shape[1], z.shape[1])
    return (torch.log1p(snr * rho2).sum() / (k * math.log1p(snr))).clamp(0.0, 1.0)


def sadl_gap(h: torch.Tensor, z: torch.Tensor, d_z: torch.Tensor, snr: float = 9.0, eps: float = 1e-6) -> tuple:
    """SADL's supply term (eq. 6-10) for an encoder output ``h`` and its regularised endpoint ``z`` (both ``[N, .]``),
    ``d_z`` the endpoint's regulariser value (:func:`sigreg`). Demand q = sqrt(readout * excitation(z)), both on the
    detached endpoint, readout = clip(1 - D(z) / D(0), 0, 1); supply k = min(excitation(h), transmission(h, z
    detached)). Returns ``(loss, demand, supply)``, loss = relu(log((q + eps) / (k + eps)))^2: zero while the
    encoder carries at least what the endpoint shows."""
    zd = z.detach()
    readout = (1.0 - d_z.detach() / sigreg_at_collapse()).clamp(0.0, 1.0)
    demand = torch.sqrt(readout * excitation(zd, snr, eps))
    supply = torch.minimum(excitation(h, snr, eps), transmission(h, zd, snr))
    return F.relu(torch.log((demand + eps) / (supply + eps))).pow(2), demand, supply


def effective_rank(z: torch.Tensor) -> float:
    """exp of the entropy of the normalised singular values of centred ``z`` ``[N, d]``."""
    z = z.float() - z.float().mean(0, keepdim=True)
    s = torch.linalg.eigvalsh(z.T @ z).clamp_min(0).sqrt()        # the singular values, from the d x d Gram matrix
    p = s / s.sum().clamp_min(1e-12)
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


def sample_share(u: torch.Tensor) -> float:
    """Share of ``u``'s energy that differs between samples (SADL's diagnostic): tr Cov / E|u|^2."""
    u = u.float()
    return float((u - u.mean(0, keepdim=True)).pow(2).sum() / u.pow(2).sum().clamp_min(1e-12))


def dim_pearson(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """``[d]``: per dimension, Pearson of ``p`` and ``t`` ``[N, d]`` over the rows."""
    p, t = p.float() - p.float().mean(0), t.float() - t.float().mean(0)
    return (p * t).sum(0) / (p.norm(dim=0) * t.norm(dim=0)).clamp_min(1e-8)


def _subset(n: int, limit: int, device, generator: torch.Generator | None) -> torch.Tensor | None:
    return torch.randperm(n, device=device, generator=generator)[:limit] if n > limit else None


def jtrack_loss(h_dna: torch.Tensor, e_dna: torch.Tensor, z_pred: torch.Tensor, h_trk: torch.Tensor,
                z_trk: torch.Tensor, *, reg_weight: float = 1.0, sadl_weight: float = 0.01, level_weight: float = 5.0,
                cov_weight: float = 5.0, dna_reg: float = 1.0, pred_loss: str = "mse", mse_weight: float = 0.1,
                learned_target: bool = True, stop_target: bool = False, samples: int = 4096,
                generator: torch.Generator | None = None, diagnostics: bool = False,
                bank_dna: torch.Tensor | None = None, bank_trk: torch.Tensor | None = None,
                cells: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    """The training loss of one step and its parts. Inputs are ``[B, cells, .]``: the DNA encoder's states, their
    embedding (:class:`Embedding`), their prediction of the track state (:class:`Predictor`), the track encoder's
    output and its state.

    - ``pred``: mean squared distance between ``z_pred`` and ``z_trk`` (``stop_target``: the target detached, so
      only the DNA side learns to predict; default off, as LeJEPA, since the regulariser holds the target up).
      Nothing else acts on the prediction: where little of the target can be predicted it may stay near the mean.
      (The first design regularised the prediction itself and so forced it to unit spread against this term.)
      ``pred_loss="corr"``: 1 - the mean over dimensions of the Pearson correlation between prediction and target
      over the batch's cells (:func:`dim_pearson`), plus ``mse_weight`` times the squared distance. The squared
      distance alone starts from a prediction near the mean and has little pull while most of the target is
      unpredictable (trial 5: no fit after 800 steps); a correlation has no scale, so the direction is learned
      first and the squared distance only sets the size.
    - ``level`` and ``cov``: :func:`moments` of the DNA embedding ``e_dna`` and, with a learned target, of
      ``z_trk``, times ``level_weight`` and ``cov_weight`` (the correlation term): they hold the states' mean at
      0, their spread at 1 and their directions apart, from anywhere.
    - ``reg``: :func:`sigreg` of the same states :func:`standardised` (the shape of their distribution), times
      ``reg_weight``.
    - ``sadl``: :func:`sadl_gap` of (``h_dna``, ``e_dna``) and, with a learned target, of (``h_trk``, ``z_trk``),
      times ``sadl_weight``.
    - ``dna_reg``: a factor on the DNA embedding's ``level``, ``cov`` and ``reg`` terms. 0 leaves the DNA side to
      the prediction alone (it cannot be constant while it has to predict a target that is held spread out); SADL's
      term then takes the prediction as the DNA side's endpoint. (Trial 5: with these terms at full weight and a
      prediction term that had not started to fit, the DNA states read below an untrained encoder's.)

    The statistics run in single precision on at most ``samples`` cells drawn from the batch. ``bank_dna`` and
    ``bank_trk`` (``[M, d_z]``, detached states of earlier windows) join the batch's cells in the regularisers
    only: the cells of one window are not the population (a silent region and an active one differ as wholes), so
    a regulariser over one window alone would normalise every window to itself; with the bank it tests the states
    of many windows at once while the gradient still flows through this batch's.

    ``cells`` ``[B, cells]`` bool (a source whose every store is known on few cells, as the protein features on
    coding cells): every term is computed over these cells alone, the prediction and both sides' statistics. The
    other cells' track state is the encoder's answer to "nothing known here", which is no target and no sample
    of the population. At least one cell must be marked."""
    with torch.autocast(device_type=z_pred.device.type, enabled=False):
        flat = lambda a: a.reshape(-1, a.shape[-1]).float()             # noqa: E731
        hd, ed, zp, ht, zt = flat(h_dna), flat(e_dna), flat(z_pred), flat(h_trk), flat(z_trk)
        if cells is not None:
            pick = cells.reshape(-1).to(zp.device)
            if not bool(pick.any()):
                raise ValueError("no cell of the batch carries the loss")
            hd, ed, zp, ht, zt = hd[pick], ed[pick], zp[pick], ht[pick], zt[pick]
        target = zt.detach() if (stop_target or not learned_target) else zt
        mse = (zp - target).pow(2).mean()
        if pred_loss == "corr":
            pred = (1.0 - dim_pearson(zp, target).mean()) + mse_weight * mse
        elif pred_loss == "mse":
            pred = mse
        else:
            raise ValueError(f"pred_loss {pred_loss!r}: mse or corr")
        idx = _subset(zp.shape[0], samples, zp.device, generator)
        if idx is not None:
            hd, ed, zp, ht, zt = hd[idx], ed[idx], zp[idx], ht[idx], zt[idx]
        join = lambda z, bank: z if bank is None or not len(bank) else torch.cat([z, bank.detach().float()])  # noqa: E731
        ad = join(ed, bank_dna)
        d_dna = sigreg(standardised(ad), generator=generator)
        l_dna, c_dna = moments(ad)
        reg, level, cov, sadl = dna_reg * d_dna, dna_reg * l_dna, dna_reg * c_dna, zp.new_zeros(())
        parts = dict(pred=float(pred.detach()), mse=float(mse.detach()), reg_dna=float(d_dna.detach()),
                     level_dna=float(l_dna.detach()), cov_dna=float(c_dna.detach()))
        if learned_target:
            at = join(zt, bank_trk)
            d_trk = sigreg(standardised(at), generator=generator)
            reg = reg + d_trk
            l_trk, c_trk = moments(at)
            level, cov = level + l_trk, cov + c_trk
            parts.update(reg_trk=float(d_trk.detach()), level_trk=float(l_trk.detach()), cov_trk=float(c_trk.detach()))
        if sadl_weight > 0:
            if dna_reg > 0:
                g, q, k = sadl_gap(hd, ed, d_dna)
            else:                                   # no regularised embedding: the prediction is the endpoint
                g, q, k = sadl_gap(hd, zp, sigreg(standardised(zp), generator=generator))
            sadl = sadl + g
            parts.update(sadl_dna=float(g.detach()), demand_dna=float(q), supply_dna=float(k.detach()))
            if learned_target:
                g, q, k = sadl_gap(ht, zt, d_trk)
                sadl = sadl + g
                parts.update(sadl_trk=float(g.detach()), demand_trk=float(q), supply_trk=float(k.detach()))
        total = pred + reg_weight * reg + level_weight * level + cov_weight * cov + sadl_weight * sadl
        parts["total"] = float(total.detach())
        if diagnostics:
            with torch.no_grad():
                parts.update(rank_dna=effective_rank(hd), rank_emb=effective_rank(ed), rank_pred=effective_rank(zp),
                             rank_trk=effective_rank(zt), share_dna=sample_share(hd), share_trk=sample_share(ht),
                             std_min_emb=float(ed.std(0).min()), std_min_trk=float(zt.std(0).min()),
                             std_mean_trk=float(zt.std(0).mean()),
                             corr=float(dim_pearson(zp, zt).mean()),         # prediction against target, per dimension
                             # the share of the target's variance the prediction explains
                             r2=float(1 - (zp - zt).pow(2).mean() / zt.var(0).mean().clamp_min(1e-12)))
    return total, parts


# ------------------------------------------------------------------------------------------------------- windows

def training_contigs(contigs, held_out: tuple[str, ...], length: int, grid: int) -> list[tuple[str, int, int, int]]:
    """``(chrom, start, end, offset)`` of the gap-free contigs a training window may come from: on a numbered
    chromosome or X, not ``held_out``, with room for a window of ``length`` bases on the ``grid``. ``contigs``:
    rows with ``chrom``, ``start``, ``end``, ``offset`` (the genome's layout)."""
    out = []
    for r in contigs:
        ch = r["chrom"]
        name = ch[3:] if ch.startswith("chr") else ch
        if ch in held_out or not (name.isdigit() or name == "X"):
            continue
        if r["end"] - r["start"] >= length + grid:
            out.append((ch, int(r["start"]), int(r["end"]), int(r["offset"])))
    return out


STORE_RECORDS = ("binned.json", "methyl.json", "cpg.json", "values.json", "dense.json", "splice.json", "labels.json",
                 "hic.json", "contacts.json")


def store_identities(specs: list[dict]) -> dict:
    """What a run's sources read, to be saved with its checkpoint: per source and store (``stores`` by their
    name, ``contacts`` and ``contacts_far`` by their folder's name) the resolved path and the sha256 of the
    store's record; a store without one of ``STORE_RECORDS`` has ``record_sha256`` None. A source list names
    stores by path, and two versions of a store can have the same channels (a rebuilt store, a masked copy): the
    saved configuration of a source, channel counts and store names, cannot tell them apart."""
    import hashlib

    out: dict = {}
    for sp in specs:
        entry = {}
        named = [tuple(str(x).split(":", 1)) for x in sp.get("stores") or []]
        named += [(f"{key}:{Path(p).name}", str(p)) for key in ("contacts", "contacts_far") for p in sp.get(key) or []]
        for name, path in named:
            folder = Path(path)
            rec = next((folder / r for r in STORE_RECORDS if (folder / r).is_file()), None)
            entry[name] = dict(path=str(folder.resolve()),
                               record_sha256=hashlib.sha256(rec.read_bytes()).hexdigest() if rec else None)
        out[sp["name"]] = entry
    return out


def store_changes(saved: dict, now: dict, exchanged: set | frozenset = frozenset()) -> list[str]:
    """Where the stores a run reads now differ from those its checkpoint was trained on: one line per store that
    was added, left, moved to another path or whose record changed. A store named in ``exchanged`` (``STORE``, or
    ``SOURCE/STORE`` for one source alone) may have another path and record; it may not appear or vanish."""
    out = []
    for src in sorted(set(saved) | set(now)):
        a, b = saved.get(src), now.get(src)
        if a is None or b is None:
            out.append(f"{src}: the source is {'new' if a is None else 'gone'}")
            continue
        for name in sorted(set(a) | set(b)):
            x, y = a.get(name), b.get(name)
            if x is None or y is None:
                out.append(f"{src}/{name}: the store is {'new' if x is None else 'gone'}")
            elif x != y and name not in exchanged and f"{src}/{name}" not in exchanged:
                what = "path" if x["path"] != y["path"] else "record"
                out.append(f"{src}/{name}: another {what} ({x['path']} -> {y['path']})" if what == "path"
                           else f"{src}/{name}: the record at {y['path']} changed")
    return out


def split_contigs(contigs, held_out, length: int, grid: int) -> tuple[list, list]:
    """``(training, held-out)`` contigs, each ``(chrom, start, end, offset)``, of a genome whose sequences have any
    names (a genome without tracks: every sequence with room for a window of ``length`` bases on the ``grid``
    counts, where :func:`training_contigs` keeps numbered chromosomes). ``held_out``: None, each row's own
    ``held_out`` flag (the prepared genome's, as KronGenome's further genomes are split; no such column: nothing
    is held out), or the names of the held-out sequences."""
    train, val = [], []
    for r in contigs:
        if r["end"] - r["start"] < length + grid:
            continue
        is_held = bool(r.get("held_out") or False) if held_out is None else r["chrom"] in held_out
        (val if is_held else train).append((r["chrom"], int(r["start"]), int(r["end"]), int(r["offset"])))
    return train, val


def module_names(specs: list[dict], configs: dict[str, dict]) -> dict[str, str]:
    """Source name -> the name of the track encoder and predictor it trains, for every source with tracks.

    A source has modules of its own, under its name, unless its spec says ``"shares": NAME``: every source with that
    NAME then trains ONE track encoder and ONE predictor, kept under NAME (the annotated species of a JEPA run: 660
    genomes whose only track is the reading frame get a few steps each, and one encoder between them gets them all).
    ``specs``: the source list; ``configs``: per source with tracks, its :class:`JTrackConfig` as a dict.

    Raises ValueError when the sources of one NAME do not have one channel layout (the modules are built for it),
    when a NAME is also a source's own name, or when a source without tracks gives the key. A list without the key
    gives every source its own name: the modules, their order and their checkpoint keys are what they always were."""
    names = {sp["name"] for sp in specs}
    out, first = {}, {}
    for sp in specs:
        n, key = sp["name"], sp.get("shares")
        if n not in configs:
            if key:
                raise ValueError(f"{n}: \"shares\" names a track encoder, and this source has no track store")
            continue
        if not key:
            out[n] = n
            continue
        if key in names:
            raise ValueError(f"{n}: \"shares\": \"{key}\" is the name of a source; give the shared modules a name of "
                             "their own")
        if "." in key:
            raise ValueError(f"{n}: \"shares\": \"{key}\" holds a dot, which a module's name may not")
        if key in first and configs[first[key]] != configs[n]:
            raise ValueError(f"{n} and {first[key]} share \"{key}\" and do not have the same track stores and "
                             "channels: one track encoder reads one layout")
        first.setdefault(key, n)
        out[n] = key
    return out


def spread(items: list, k: int) -> list:
    """Up to ``k`` of ``items``, evenly spaced over the list and in its order (all of them when there are fewer)."""
    if len(items) <= k:
        return list(items)
    return [items[(i * len(items)) // k] for i in range(k)]


def check_sources(with_tracks: int, dna_only: int, mlm_weight: float) -> None:
    """The source list of a run makes sense: at least one genome has tracks (the JEPA's target), and a genome
    without any trains only through the masked-base term, so that term must be on."""
    if with_tracks < 1:
        raise ValueError("no source has a track store: the JEPA needs one genome with tracks")
    if dna_only and mlm_weight <= 0:
        raise ValueError(f"{dna_only} source(s) have no track store: they train only with --mlm-weight above 0")
    if mlm_weight < 0:
        raise ValueError("--mlm-weight is 0 or more")


def pack_records(rows: list, bases, window: int, unit: int, rng: np.random.Generator,
                 least: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """One window made of whole short sequences laid end to end, for a store whose records are shorter than a
    window (the mitochondria: 16 kb against 131 kb): ``(codes [window] int64, segments [window / unit] int64)``.
    ``rows``: ``(offset, length, circular)`` per record of ``bases``; records are drawn evenly with replacement
    until the window is full. Each gives a whole number of ``unit`` bases (the model's cell: a segment starts on
    a cell), at most what is left of the window: a circular record from a random base, round the circle; a
    linear one from a random start. A record that would give under ``least`` bases ends the packing, and the
    rest of the window is N in a segment of its own, which no loss counts. ``segments`` numbers the records in
    the window, so the model's recurrence restarts at each one and no record reads another."""
    codes = np.full(window, 4, dtype=np.int64)
    segments = np.zeros(window // unit, dtype=np.int64)
    at, k = 0, 0
    while window - at >= max(least, unit) and rows:
        off, length, circular = rows[int(rng.integers(len(rows)))]
        take = min(int(length) // unit * unit, window - at)
        if take < max(least, unit):
            if int(length) // unit * unit >= max(least, unit):   # the record is long enough: only the room ran out
                break
            if all(int(r[1]) // unit * unit < max(least, unit) for r in rows):
                break                                            # no record can ever be placed
            continue
        if circular:
            start = int(rng.integers(length))
            pos = (start + np.arange(take)) % int(length)
        else:
            start = int(rng.integers(0, int(length) - take + 1))
            pos = start + np.arange(take)
        codes[at:at + take] = np.asarray(bases[int(off) + pos]) if circular else np.asarray(bases[int(off) + start:int(off) + start + take])
        segments[at // unit:(at + take) // unit] = k
        at, k = at + take, k + 1
    segments[at // unit:] = k
    return codes, segments


def masked_base_term(model, seq: torch.Tensor, prob: float = 0.15, generator: torch.Generator | None = None,
                     segments: torch.Tensor | None = None) -> tuple[torch.Tensor, int]:
    """The DNA model's own masked-base loss on ``seq`` ``[B, L]`` (codes 0..4), as ``genome-train`` trains every
    genome: ``prob`` of the known bases become MASK, the whole model runs (tower, core, decoder, base readout) and
    the cross-entropy counts the masked bases alone. Returns the loss and how many bases it counted; a window of N
    only gives a zero tied to the model. This is what lets a genome without measured tracks, and the mitochondria,
    train the JEPA's DNA encoder (Anton, 20 Dec: the JEPA's data at least KronGenome's, "including many
    species"). ``segments`` ``[B, L / cell]``: the pieces of a window packed from short records
    (:func:`pack_records`), each read on its own."""
    from kron_dna import genome as G
    inputs, targets = G.mask_bases(seq, prob, generator=generator)
    logits = model(inputs)[0] if segments is None else model(inputs, segments=segments.to(seq.device))[0]
    return G.masked_base_loss(logits, targets), int((targets != -100).sum())


def pad_contacts(items: list) -> tuple[torch.Tensor, torch.Tensor] | None:
    """A batch's contact targets as two tensors: ``items`` holds, per window, ``(cells [bins], target [C, reach,
    maps])`` as :meth:`kron_dna.contacts.ContactStores.window` gives them, or None for a window the maps do not
    cover. Returns ``cells [B, bins]`` (-1 on a window without maps) and ``target [B, C_max, reach, maps]`` (NaN
    past a window's own cells and on a window without maps); None when no window has maps."""
    got = [i for i in items if i is not None]
    if not got:
        return None
    bins, (_, reach, maps) = len(got[0][0]), got[0][1].shape
    c_max = max(i[1].shape[0] for i in got)
    cells = torch.full((len(items), bins), -1, dtype=torch.long)
    target = torch.full((len(items), c_max, reach, maps), float("nan"))
    for k, i in enumerate(items):
        if i is not None:
            cells[k] = torch.from_numpy(np.ascontiguousarray(i[0]))
            target[k, :i[1].shape[0]] = torch.from_numpy(np.ascontiguousarray(i[1]))
    return cells, target


def contact_term(head, states: torch.Tensor, cells: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """The contact maps' term on the DNA states of a window, as ``genome-train`` trains its contact head: ``head``
    (:class:`kron_dna.contacts.ContactHead`) gives ``log1p(observed / expected)`` for every pair of the window's
    contact cells up to its reach from ``states`` ``[B, bins, d]``; the loss is the squared error on the pairs
    the maps measured with both ends inside the window (``target`` NaN elsewhere). Returns the loss and what to
    log: the loss, the measured pairs it counted, and the Pearson between prediction and target over pairs two or
    more cells apart, averaged over the maps that have any (higher is better). A pair further apart than the
    window is long never reaches this term: at 131,072 bases and 5 kb cells that is everything past 130 kb."""
    from kron_dna import contacts as CT
    pred = head(states.float(), cells.to(states.device), target.shape[1])
    target = target.to(states.device)
    loss = CT.contact_loss(pred, target)
    with torch.no_grad():
        r = CT.contact_correlation(pred, target)
        has = (~torch.isnan(target[..., 2:, :])).reshape(-1, target.shape[-1]).any(0)
        r = float(r[has].mean()) if bool(has.any()) else float("nan")
    return loss, dict(contact=float(loss.detach()), contact_pairs=float((~torch.isnan(target)).sum()), contact_r=r)


def draw_partner(contigs: list, off: int, length: int, grid: int, max_sep: int, rng: np.random.Generator,
                 tries: int = 50) -> int | None:
    """The layout offset (a multiple of ``grid``) of a second window of ``length`` bases on the same chromosome as
    the window at layout offset ``off``: inside one of ``contigs`` (``(chrom, start, end, offset)``), not
    overlapping the first, its first base at most ``max_sep`` bases from the first's on the chromosome. For a
    contact between two loci further apart than a window (:meth:`kron_dna.contacts.ContactStores.pair`). None
    when the first window is in none of the contigs or no such place is found in ``tries`` draws."""
    home = next((c for c in contigs if c[3] <= off and off + length <= c[3] + (c[2] - c[1])), None)
    if home is None:
        return None
    pos_a = home[1] + (off - home[3])
    spans = []
    for ch, s_, e_, o_ in contigs:
        lo, hi = max(s_, pos_a - max_sep), min(e_ - length, pos_a + max_sep)
        if ch == home[0] and hi >= lo:
            spans.append((lo, hi, s_, o_))
    if not spans:
        return None
    room = np.array([hi - lo + 1 for lo, hi, _, _ in spans], dtype=np.float64)
    for _ in range(tries):
        lo, hi, s_, o_ = spans[int(rng.choice(len(spans), p=room / room.sum()))]
        at = (o_ + int(rng.integers(lo, hi + 1)) - s_) // grid * grid
        pos_b = s_ + (at - o_)
        if lo <= pos_b <= hi and abs(pos_b - pos_a) >= length and at >= o_:
            return int(at)
    return None


def pad_pairs(items: list):
    """A batch's between-window contact targets: ``items`` holds per window None or ``(codes_b [L], cells_a
    [bins], cells_b [bins], target [C_a, C_b, maps], separation [C_a, C_b])``. Returns the five as tensors,
    padded to the batch's largest ``C_a`` and ``C_b`` (target NaN, separation 0 there); a window without a
    partner gets unknown bases, cells of -1 and a target of NaN. None when no window has a partner."""
    got = [i for i in items if i is not None]
    if not got:
        return None
    length, bins, maps = len(got[0][0]), len(got[0][1]), got[0][3].shape[-1]
    ca, cb = max(i[3].shape[0] for i in got), max(i[3].shape[1] for i in got)
    codes = torch.full((len(items), length), 4, dtype=torch.long)
    cells_a = torch.full((len(items), bins), -1, dtype=torch.long)
    cells_b = torch.full((len(items), bins), -1, dtype=torch.long)
    target = torch.full((len(items), ca, cb, maps), float("nan"))
    sep = torch.zeros((len(items), ca, cb), dtype=torch.long)
    for k, i in enumerate(items):
        if i is not None:
            codes[k] = torch.from_numpy(np.ascontiguousarray(i[0]))
            cells_a[k], cells_b[k] = (torch.from_numpy(np.ascontiguousarray(v)) for v in (i[1], i[2]))
            a_, b_ = i[3].shape[:2]
            target[k, :a_, :b_] = torch.from_numpy(np.ascontiguousarray(i[3]))
            sep[k, :a_, :b_] = torch.from_numpy(np.ascontiguousarray(i[4]))
    return codes, cells_a, cells_b, target, sep


def pair_term(head, states_a: torch.Tensor, states_b: torch.Tensor, cells_a: torch.Tensor, cells_b: torch.Tensor,
              separation: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """The contacts between two windows of one chromosome, from each window's DNA states: ``head``
    (:class:`kron_dna.contacts.ContactPairHead`) answers ``log1p(observed / expected)`` for cell ``i`` of the
    first against cell ``j`` of the second, given how many cells apart they are; the loss is the squared error
    over the pairs the maps measured (``target`` NaN elsewhere). This is how a contact further apart than a
    window reaches the model. Returns the loss and what to log: the loss, the pairs counted, and the Pearson
    between prediction and target over them, all maps pooled (higher is better; NaN under three pairs)."""
    from kron_dna import contacts as CT
    dev = states_a.device
    target = target.to(dev)
    pred = head(states_a.float(), cells_a.to(dev), states_b.float(), cells_b.to(dev), separation.to(dev),
                target.shape[1], target.shape[2])
    loss = CT.contact_loss(pred, target)
    ok = ~torch.isnan(target)
    r = float("nan")
    if int(ok.sum()) >= 3:
        with torch.no_grad():
            x, y = pred.float()[ok], CT.contact_target(target)[ok]
            x, y = x - x.mean(), y - y.mean()
            den = float(x.norm() * y.norm())
            r = float((x * y).sum()) / den if den > 0 else float("nan")
    return loss, dict(pair=float(loss.detach()), pair_pairs=float(ok.sum()), pair_r=r)


def draw_window(contigs: list, length: int, grid: int, rng: np.random.Generator) -> int:
    """The global offset (a multiple of ``grid``) of a window of ``length`` bases inside one contig, contigs drawn
    by their room."""
    room = np.array([e - s - length for _, s, e, _ in contigs], dtype=np.float64)
    i = int(rng.choice(len(contigs), p=room / room.sum()))
    _, s, e, off = contigs[i]
    lo = -(-off // grid) * grid                                   # first grid point inside the contig
    hi = (off + (e - s) - length) // grid * grid
    return int(rng.integers(lo // grid, hi // grid + 1)) * grid


def focus_columns(meta: dict, wanted: list[str]) -> list[int]:
    """The indices of the focus map's columns named in ``wanted`` (``focus.json``'s ``columns``); an unknown name
    is an error that lists the map's own."""
    cols = list(meta["columns"])
    bad = [w for w in wanted if w not in cols]
    if bad:
        raise ValueError(f"the focus map has no column {bad}; it has {cols}")
    return [cols.index(w) for w in wanted]


def window_focus(focus: np.ndarray, cols: list[int], off: int, length: int, bin: int) -> float:
    """How much a window holds of what the focus map marks, 0..1: per cell the largest of the chosen columns
    (``focus [cells, K]`` uint8, cells of ``bin`` bases on the genome's global layout), averaged over the window."""
    rows = np.asarray(focus[off // bin:(off + length) // bin][:, cols])
    return float(rows.max(1).mean()) / 255.0 if len(rows) else 0.0


def pick_by_focus(scores: list[float], rng: np.random.Generator, floor: float = 0.0) -> int:
    """Which of several candidate windows to keep: one drawn in proportion to ``floor + score``. With many
    candidates the kept windows follow the map (a window twice as dense is drawn twice as often); ``floor`` keeps
    empty windows in the draw. All scores zero and no floor: the first."""
    w = np.asarray(scores, dtype=np.float64) + float(floor)
    return int(rng.choice(len(w), p=w / w.sum())) if w.sum() > 0 else 0


def save_checkpoint(path: str | Path, *, dna_config: dict, jt: JTrackConfig, dna, track, pred, emb, step: int,
                    optimizer=None, record: dict | None = None, first=None, shared=None) -> None:
    """``first``: the run's :class:`DescribedInput` (described tracks); saved under ``describe`` with its
    vocabulary (:func:`described_state`), so the checkpoint says what its description vectors stand for.
    ``shared``: the sources of a shared track model (:func:`share_track_models`); the checkpoint then says
    ``shared_track_model: True`` and names them under ``shared_sources``."""
    state = dict(dna_config=dna_config, jt=jt.to_dict(), dna=dna.state_dict(), track=track.state_dict(),
                 pred=pred.state_dict(), emb=emb.state_dict(), step=int(step), record=record or {})
    if shared:
        state.update(shared_track_model=True, shared_sources=list(shared))
    if first is not None:
        state["describe"] = described_state(first)
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    tmp = Path(str(path) + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def states_at_cell(h: torch.Tensor, model_cell: int, cell: int) -> torch.Tensor:
    """States ``[cells, d]`` of an encoder stepping at ``model_cell`` bases, on cells of ``cell`` bases: averaged
    where the encoder is finer, repeated where it is coarser (a 64-base state then stands for each of its 16-base
    cells, which is all such an encoder can say about them)."""
    if model_cell == cell:
        return h
    if model_cell < cell:
        return h.reshape(-1, cell // model_cell, h.shape[-1]).mean(1)
    return h.repeat_interleave(model_cell // cell, 0)


def within_block_pearson(p: torch.Tensor, t: torch.Tensor, k: int) -> torch.Tensor:
    """Per track, Pearson of ``p`` and ``t`` ``[N, T]`` after each block of ``k`` consecutive rows has lost its own
    mean: what is left is the shape inside a block (k cells of 16 bases inside 64), which a prediction that is
    constant over a block cannot follow (its residual is zero, its score 0)."""
    n = (p.shape[0] // k) * k

    def res(a: torch.Tensor) -> torch.Tensor:
        b = a[:n].reshape(-1, k, a.shape[-1])
        return (b - b.mean(1, keepdim=True)).reshape(n, -1)

    p, t = res(p), res(t)
    return (p * t).sum(0) / (p.norm(dim=0) * t.norm(dim=0)).clamp_min(1e-12)


def pearson_from_moments(m) -> np.ndarray:
    """Pearson from sums ``[..., 6]``: of the prediction, the target, their squares, their product, and the count
    (windows are added up before this, so a bootstrap resamples windows)."""
    sx, sy, sxx, syy, sxy, n = np.moveaxis(np.asarray(m, dtype=np.float64), -1, 0)
    return (n * sxy - sx * sy) / np.sqrt(np.maximum((n * sxx - sx ** 2) * (n * syy - sy ** 2), 1e-30))


def cpg_readout(x: torch.Tensor, z: torch.Tensor, win: torch.Tensor, n_fit: int,
                alphas: tuple = (1e-3, 1e-2, 1e-1, 1.0, 10.0), min_fit: int = 100) -> dict:
    """Methylation read out per single CpG. ``x [N, d]``: for each site the DNA state of its cell; ``z [N, P]``: the
    site's standardised fraction in each profile, 0 where the profile did not measure it (:class:`CpgSites`);
    ``win [N]``: the window a site came from, the first ``n_fit`` windows for fitting, the rest held out.
    One ridge per profile, on that profile's measured sites only (an unmeasured site is no zero to learn); its
    strength chosen on every fifth fitting window. Returns ``moments [held windows, P, 6]`` of prediction and
    target over each held-out window's measured sites (:func:`pearson_from_moments`), ``alpha [P]`` and
    ``fitted [P]`` (False: fewer than ``min_fit`` measured fitting sites, left out)."""
    x, z = x.float(), z.float()
    measured = z != 0
    fit = win < n_fit
    dev_rows = fit & (win % 5 == 0)
    tr = fit & ~dev_rows
    held = ~fit
    mu, sd = x[fit].mean(0), x[fit].std(0).clamp_min(1e-6)
    xs = (x - mu) / sd
    n_held = int(win.max()) + 1 - n_fit
    n_prof, d = z.shape[1], xs.shape[1]
    eye = torch.eye(d, device=xs.device, dtype=xs.dtype)
    mom = torch.zeros(n_held, n_prof, 6, dtype=torch.float64, device=xs.device)
    alpha = torch.zeros(n_prof)
    fitted = torch.zeros(n_prof, dtype=torch.bool)

    def weights(rows: torch.Tensor, p: int, a: float) -> tuple[torch.Tensor, torch.Tensor]:
        xr, yr = xs[rows], z[rows, p]
        ym = yr.mean()
        xtx = xr.T @ xr
        return torch.linalg.solve(xtx + a * xtx.diagonal().mean() * eye, xr.T @ (yr - ym)), ym

    for p in range(n_prof):
        mp = measured[:, p]
        if int((tr & mp).sum()) < min_fit or int((dev_rows & mp).sum()) < 10 or not bool((held & mp).any()):
            continue
        best = (-2.0, alphas[0])
        dv = dev_rows & mp
        for a in alphas:
            w, ym = weights(tr & mp, p, a)
            pr, tg = xs[dv] @ w + ym, z[dv, p]
            pr, tg = pr - pr.mean(), tg - tg.mean()
            r = float((pr * tg).sum() / (pr.norm() * tg.norm()).clamp_min(1e-12))
            if r > best[0]:
                best = (r, a)
        w, ym = weights(fit & mp, p, best[1])
        hm = held & mp
        pr, tg = (xs[hm] @ w + ym).double(), z[hm, p].double()
        mom[:, p].index_add_(0, win[hm] - n_fit, torch.stack([pr, tg, pr * pr, tg * tg, pr * tg,
                                                              torch.ones_like(pr)], -1))
        alpha[p], fitted[p] = best[1], True
    return dict(moments=mom.cpu().numpy(), alpha=alpha.numpy(), fitted=fitted.numpy())
