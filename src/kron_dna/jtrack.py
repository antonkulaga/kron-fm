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
    pred_hidden: int = 512
    pred_layers: int = 2        # hidden layers of the per-cell predictor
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
    carry the label, covered everywhere."""

    KINDS = ("tracks_binned", "tracks", "cpg_sites", "fraction_binned", "value_binned", "binary")
    PER_BASE = ("tracks", "cpg_sites", "binary")
    SPARSE = ("fraction_binned", "value_binned")

    def __init__(self, stores: dict, cell: int = 64, finest: int | None = None) -> None:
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
        self.stats = [sparse_stats(st) if st.kind in self.SPARSE else None for st in self.stores]
        for name, b, rb in zip(self.names, self.bins, self.read_bins):
            if self.cell % rb or (max(b, rb) % min(b, rb)):
                raise ValueError(f"{name}: read at {rb} bases, which does not nest with its bin {b} "
                                 f"and the {self.cell}-base cell")
        self.subs = [self.cell // rb for rb in self.read_bins]
        self.features = [c * k for c, k in zip(self.channels, self.subs)]
        self.n = int(sum(self.features))
        self.grid = int(np.lcm.reduce([self.cell] + self.bins))   # windows start on it

    @classmethod
    def open(cls, spec: list[str], cell: int = 64, finest: int | None = None) -> "TrackTable":
        """``spec``: ``NAME:PATH`` per store."""
        stores = {}
        for s in spec:
            name, path = s.split(":", 1)
            stores[name] = CpgSites(path) if (Path(path) / "cpg.json").exists() else XH.open_store(path)
        return cls(stores, cell, finest)

    def _dense(self, st, at: int, length: int, flip: bool) -> np.ndarray:
        """A per-base store's targets of the window, ``[length, T]`` float32."""
        u8 = torch.from_numpy(np.ascontiguousarray(st.window(at, length, length, flip)))
        consts = (torch.as_tensor(np.asarray(v)) for v in (st.scales, st.nonzero_mean, st.is_rna))
        return XH.targets_of(u8, *consts).numpy()

    def read(self, at: int, length: int, flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """``(x [length / cell, columns] float32, covered [columns] bool)`` of global bases ``at:at + length``;
        a store's columns are its channels, or with ``finest`` its channels at each sub-bin of the cell (sub-bin
        after sub-bin, each all channels). ``flip``: the other strand (rows reversed, each channel its strand
        partner's, in this channel's units), as the stores' own ``window(flip=True)``. A channel whose source does
        not cover the window reads zero and is not ``covered`` (pre-binned stores record that; a per-base store's
        channels count as covered)."""
        if at % self.grid or length % self.grid:
            raise ValueError(f"a window at {at} of {length} bases is off the table's {self.grid}-base grid")
        cells = length // self.cell
        out = np.zeros((cells, self.n), dtype=np.float32)
        cov = np.ones(self.n, dtype=bool)
        k = 0
        for st, c, b, rb, sub, stats in zip(self.stores, self.channels, self.bins, self.read_bins, self.subs,
                                             self.stats):
            if st.kind in self.SPARSE:
                v = np.asarray(XH.read_rows(st.fraction, at // b, at // b + length // b), dtype=np.float32)
                known = np.isfinite(v)
                z = np.where(known, (v - stats[0]) / stats[1], 0.0).astype(np.float32)
                if flip:                                           # the other strand: reversed, each channel its partner's
                    z, known = z[::-1][:, st.swap], known[::-1][:, st.swap]
                if b < rb:                                         # the known cells of the read bin, averaged
                    n = known.reshape(length // rb, rb // b, c).sum(1)
                    z = z.reshape(length // rb, rb // b, c).sum(1) / np.maximum(n, 1)
                elif b > rb:
                    z = np.repeat(z, b // rb, axis=0)
                out[:, k:k + sub * c] = z.reshape(cells, sub * c)
                k += sub * c
                continue
            if st.kind == "cpg_sites":
                base, z = cpg_sites_of(st, at, length, flip)
                if rb == 1:                                        # every site at its own base of the cell
                    rows = np.zeros((length, c), dtype=np.float32)
                    rows[base] = z
                    out[:, k:k + sub * c] = rows.reshape(cells, sub * c)
                else:                                              # the cell's measured sites, averaged
                    tot = np.zeros((cells, c), dtype=np.float32)
                    cnt = np.zeros((cells, c), dtype=np.float32)
                    np.add.at(tot, base // rb, z)
                    np.add.at(cnt, base // rb, (z != 0).astype(np.float32))
                    out[:, k:k + c] = tot / np.maximum(cnt, 1.0)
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
            out[:, k:k + sub * c] = rows
            cov[k:k + sub * c] = np.tile(ok, sub)
            k += sub * c
        return out, cov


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
    :meth:`calibrate` sets them from a sample before training; ``momentum`` then follows the data."""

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
            flat = x.reshape(-1, x.shape[-1])
            a, b = flat.sum(0, dtype=torch.float64), flat.square().sum(0, dtype=torch.float64)
            tot, sq = (a, b) if tot is None else (tot + a, sq + b)
            n += flat.shape[0]
        mean = tot / n
        self.mean.copy_(mean)
        self.var.copy_(((sq / n - mean.square()) * (n / max(n - 1, 1))).clamp_min(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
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

    def normalised(self, x: torch.Tensor) -> torch.Tensor:
        """The table as the encoder's first layer reads it: :meth:`features`, centred and scaled by the running
        statistics (signed columns as they come)."""
        f = self.features(x)
        x = self.inorm(f)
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
        return first(xn, self.desc_index[drawn], self.desc_sub[drawn], weight)

    def asked(self, drawn: torch.Tensor, ok: torch.Tensor, first) -> torch.Tensor:
        """Described tracks: the mean description ``[B, desc_width]`` of the drawn columns that are ``ok``, with
        the first layer's weights: what the predictor is asked for (:meth:`DescribedInput.asked`)."""
        return first.asked(self.desc_index[drawn], self.desc_weight[drawn] * ok.to(self.desc_weight.dtype))

    def forward(self, x: torch.Tensor, covered: torch.Tensor | None = None, core=None, normalised: bool = False,
                drawn: torch.Tensor | None = None, first=None) -> tuple[torch.Tensor, torch.Tensor]:
        """``core``: for kind ``core``, the DNA encoder's core as a function of cells ``[B, cells, d_dna]``
        (:func:`core_states` on the DNA model). ``normalised``: ``x`` is already :meth:`normalised`.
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
            x = self.normalised(x)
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
    zero: at the start, and whenever nothing is visible, the model is the DNA encoder alone."""

    def __init__(self, columns: int, d_dna: int, d_which: int = 32) -> None:
        super().__init__()
        self.inp = nn.Linear(columns, d_dna, bias=False)
        self.which = nn.Linear(columns, d_which, bias=False)
        self.out = nn.Linear(d_which, d_dna, bias=False)
        nn.init.zeros_(self.inp.weight)
        nn.init.zeros_(self.out.weight)

    def forward(self, xn: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        v = visible.to(xn.dtype)
        return self.inp(xn * v) + self.out(torch.tanh(self.which(v)))


def hide_mask(groupings: list, rng: np.random.Generator, dna_only: float = 0.3) -> np.ndarray:
    """Which columns a step shows the model, ``[columns]`` bool. ``groupings``: one or more ``[columns]`` int
    arrays, each a way to cut the columns into groups that are hidden or shown whole (by assay: the store; by
    cell type: the biosample across stores). With probability ``dna_only`` nothing is shown (the model reads
    DNA alone and predicts every track). Otherwise one grouping is drawn, among those with two groups or more,
    and a random part of its groups is shown, at least one shown and at least one hidden."""
    n = len(groupings[0])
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

    ``pred_kind`` "mlp": per cell. Small on purpose: what the prediction needs has to be in the DNA encoder's
    states.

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
        """``asked`` ``[B, desc_width]`` (described tracks): the mean description of the tracks whose state is
        the target (:meth:`DescribedInput.asked`). It gates the predictor's input and its output, one factor per
        dimension and window, and shifts the output: ``z = (1 + s(a)) * P((1 + g(a)) * h) + t(a)`` with ``g``,
        ``s``, ``t`` linear in ``a`` and zero at the start. The input gate lets a linear ``P`` read other
        directions of the DNA state for another assay or tissue, which a gate on its output alone cannot (that
        only rescales what ``P`` already computed). A predictor built without descriptions ignores ``asked``."""
        if self.asks:
            if asked is None:
                raise ValueError("this predictor is asked for described tracks: give the mean description")
            h = h * (1.0 + self.ask_in(asked)).unsqueeze(1).to(h.dtype)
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
            z = z * (1.0 + scale).unsqueeze(1).to(z.dtype) + shift.unsqueeze(1).to(z.dtype)
        return z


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


def readout_loss(p: torch.Tensor, xn: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
    """Mean squared error of a :class:`Readout`'s answer ``p`` ``[B, cells, columns]`` against the normalised
    table ``xn`` of the same shape, over the columns ``scored`` ``[B, columns]`` alone — in training, the ones the
    step hid *and* the genome measures. Averaged over the scored scalars, so it does not change with how many
    columns a step hides. Zero (and with no gradient) when a step scores nothing."""
    m = scored.unsqueeze(1).to(torch.float32)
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


def core_states(model, h: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
    """A ``KronGenome``'s KronLSTM core over cells ``h`` ``[B, cells, d_model]``, each row its own segment."""
    b, bins = h.shape[0], h.shape[1]
    cu = torch.arange(0, b * bins + 1, bins, device=h.device, dtype=torch.int32)
    ck = bool(getattr(model, "checkpoint_core", False)) and torch.is_grad_enabled()
    return model.run_core(h.reshape(1, b * bins, -1), cu, rows=b, ctx=ctx, checkpoint=ck).reshape(b, bins, -1)


def dna_states(model, seq: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
    """A ``KronGenome``'s core states ``[B, L / 2**n_down, d_model]`` of ``seq`` ``[B, L]``: the convolution tower
    down to the cells and the KronLSTM core, each row its own segment, as ``KronGenome.forward`` before its decoder.
    Nothing past the core runs."""
    b = seq.shape[0]
    x, _ = model.encode(seq, None)
    h = x.transpose(1, 2)
    ctx = None
    if getattr(model, "context", None) is not None:
        ctx = model.context_rows(None, b, seq.device)
        h = h + ctx.unsqueeze(1).to(h.dtype)
    if extra is not None:                       # the merged design: the visible tracks, added to the DNA cells
        h = h + extra.to(h.dtype)
    return core_states(model, h, ctx)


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
    mark) is there for a run that names it among its fields. An empty cell is ``unknown``."""
    text = lambda k: str(row.get(k) or "").strip()                     # noqa: E731
    return dict(assay=text("assay") or UNKNOWN,
                tissue=text("biosample_term_id") or text("biosample_term").lower() or UNKNOWN,
                strand=text("strand") or "unstranded", species=text("genome") or UNKNOWN,
                target=text("target") or UNKNOWN)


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


def read_track_labels(path: str | Path) -> dict:
    """The label table as ``(list_source, store_key) -> rows in the store's channel order``. A store whose
    channel numbers are not 0, 1, 2, ... once each is an error: a row would then describe another channel."""
    import csv

    out: dict = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out.setdefault((r["list_source"], r["store_key"]), []).append(r)
    for key, rows in out.items():
        rows.sort(key=lambda r: int(r["channel"]))
        if [int(r["channel"]) for r in rows] != list(range(len(rows))):
            raise ValueError(f"{path}: the rows of {key[0]}/{key[1]} do not number its channels 0 to {len(rows) - 1}")
    return out


class DescribedTracks:
    """One source's tracks with their descriptions, and how a step draws among them. A *track* is one channel of
    one store; it has one table column, or with ``finest`` one per sub-bin of the cell (:class:`TrackTable`).

    ``names``, ``channels``, ``subs``: the table's stores, their channels and sub-bins per cell; ``labels``:
    store name -> its label rows in channel order (:func:`read_track_labels`; a store without rows has no
    description); ``ids`` and ``folders`` (optional, per store): the store's own channel ids and folder name,
    checked against the rows' ``track`` and ``store`` so that a table made for another version of a store
    (another order, another set of held-out tracks) is refused instead of describing the wrong channels.

    A track can be drawn when it has a description and the list does not hold it out."""

    def __init__(self, names, channels, subs, labels: dict, vocab: TrackVocab, ids=None, folders=None) -> None:
        self.vocab = vocab
        self.n = int(sum(c * k for c, k in zip(channels, subs)))
        index, described, masked, first, step, sub = [], [], [], [], [], []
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
                masked.append(r is not None and is_masked(r))
                first.append(at + ch)
                step.append(c)
                sub.append(k)
            at += c * k
        as_ = lambda v, t: np.asarray(v, dtype=t)                          # noqa: E731
        self.index = as_(index, np.int64).reshape(len(first), len(vocab.fields))
        self.described, self.masked = as_(described, bool), as_(masked, bool)
        self.first, self.step, self.sub = as_(first, np.int64), as_(step, np.int64), as_(sub, np.int64)
        self.eligible = self.described & ~self.masked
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

    def draw(self, rng: np.random.Generator, k: int, focused: float = 0.5, covered: np.ndarray | None = None
             ) -> np.ndarray:
        """The tracks of one window, increasing: at most ``k`` of those that can be drawn and, with ``covered``
        (``[columns]`` bool, :meth:`TrackTable.read`'s), that the window measures; all of them when they are
        fewer. With probability ``focused`` the draw is *focused*: one of the focus fields (tissue, assay) is
        picked at random among those that have a value two tracks or more share here, then one such value at
        random (each value the same chance, however many tracks it has; ``unknown`` is no value), and the draw
        is among the tracks with it. Otherwise, and when no value is shared, it is uniform over the tracks.
        Never a held-out track, whatever ``covered`` says."""
        ok = self.eligible if covered is None else self.eligible & np.asarray(covered, dtype=bool)[self.first]
        pool = np.flatnonzero(ok)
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
        if len(pool) > k:
            pool = np.sort(rng.choice(pool, int(k), replace=False))
        return pool

    def take(self, x: np.ndarray, covered: np.ndarray, tracks: np.ndarray, k: int
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The drawn tracks' columns of a window, padded to a fixed size so windows stack: ``(x [cells, K],
        columns [K] int64, ok [K] bool)`` with K = ``k`` x the most sub-bins a drawable track has. ``ok``: a
        drawn track's column that the window measures; padding reads zero, names column 0 and is not ok. What
        goes on to the model is these K columns, whatever the table's width."""
        cols = np.concatenate([self.first[t] + self.step[t] * np.arange(self.sub[t]) for t in tracks]
                              or [np.zeros(0, dtype=np.int64)])
        size = int(k) * self.width
        if len(cols) > size:
            raise ValueError(f"{len(tracks)} tracks drawn for room of {k}")
        out = np.zeros((x.shape[0], size), dtype=x.dtype)
        picked, ok = np.zeros(size, dtype=np.int64), np.zeros(size, dtype=bool)
        out[:, :len(cols)], picked[:len(cols)] = x[:, cols], cols
        ok[:len(cols)] = np.asarray(covered, dtype=bool)[cols]
        return out, picked, ok

    def words(self) -> str:
        n, e = len(self.first), int(self.eligible.sum())
        return (f"{int(self.described.sum())} of {n} tracks have descriptions, {int(self.masked.sum())} of them "
                f"held out and never drawn, {e} can be drawn")


def described_tracks(source: str, table, labels: dict, vocab: TrackVocab) -> DescribedTracks:
    """:class:`DescribedTracks` of a source's :class:`TrackTable`, from the label table's rows of that source
    (:func:`read_track_labels`), each store checked against its own ids and folder where it has them."""
    own = {name: labels[(source, name)] for name in table.names if (source, name) in labels}
    ids = [list(st.ids) if getattr(st, "ids", None) is not None else None for st in table.stores]
    folders = [Path(str(st.path)).name if getattr(st, "path", None) else None for st in table.stores]
    return DescribedTracks(table.names, table.channels, table.subs, own, vocab, ids, folders)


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

    One module for all sources: a tissue's vector is the same for the human and the mouse tracks, and the
    species is one more field."""

    def __init__(self, vocab: TrackVocab | dict, width: int, out: int, hidden: int = 0, subs: int = 1) -> None:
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
        with torch.no_grad():        # one track's weight: root mean square FIRST_STD, which is the spread per
            g = torch.Generator().manual_seed(0)               # unit of its unit-variance values times the weight
            self.scale_to_(self.map(torch.randn(4096, self.width, generator=g)).pow(2).mean().sqrt())

    @torch.no_grad()
    def scale_to_(self, std: torch.Tensor | float, target: float = FIRST_STD) -> float:
        """Rescale the map's last layer so that an output measured at spread ``std`` has ``target``. The layer's
        output is linear in those weights (its bias and the layer's own bias start at zero), so the factor is
        exact at the start. Returns the factor."""
        f = float(target) / max(float(std), 1e-8)
        self.map[-1].weight.mul_(f)
        self.map[-1].bias.mul_(f)
        return f

    def vectors(self, f: str) -> torch.Tensor:
        """The field's vectors ``[values, desc_width]``, with those added since the checkpoint (``extra``)."""
        w = self.emb[f].weight
        return torch.cat([w, torch.stack(list(self.extra[f]))]) if len(self.extra[f]) else w

    def describe(self, index: torch.Tensor) -> torch.Tensor:
        """Descriptions ``[..., desc_width]`` of vocabulary indices ``[..., fields]``."""
        return sum(F.embedding(index[..., i], self.vectors(f)) for i, f in enumerate(self.vocab.fields))

    def asked(self, index: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """The mean description of a window's drawn tracks, ``[B, desc_width]``, with the weights of the first
        layer's mean (``[B, K]``: 0 for a column that is not covered): what the predictor is asked for. The
        sub-bin is no part of it. Zero when nothing is covered."""
        w = weight.float()
        return (self.describe(index) * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp_min(1.0)

    def forward(self, xn: torch.Tensor, index: torch.Tensor, sub: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """``xn`` ``[B, cells, K]`` normalised values of the drawn columns, ``index`` ``[B, K, fields]`` and
        ``sub`` ``[B, K]`` what they are, ``weight`` ``[B, K]`` (a column's share of its track, 0 where it does
        not count) -> ``[B, cells, width]``. The weights of a track's columns add up to 1, so their sum is the
        number of tracks that count, and the product is one matrix product: nothing of size cells x K x width
        is held."""
        w = self.map(self.describe(index) + self.sub(sub))                      # [B, K, width]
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
                subs=first.subs, state=first.state_dict())


def described_from(saved: dict) -> DescribedInput:
    """The described first layer of a checkpoint (its ``describe`` entry), with its weights."""
    first = DescribedInput(saved["vocab"], saved["width"], saved["out"], saved["hidden"], saved["subs"])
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
                bank_dna: torch.Tensor | None = None, bank_trk: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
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
    of many windows at once while the gradient still flows through this batch's."""
    with torch.autocast(device_type=z_pred.device.type, enabled=False):
        flat = lambda a: a.reshape(-1, a.shape[-1]).float()             # noqa: E731
        hd, ed, zp, ht, zt = flat(h_dna), flat(e_dna), flat(z_pred), flat(h_trk), flat(z_trk)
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


def save_checkpoint(path: str | Path, *, dna_config: dict, jt: JTrackConfig, dna, track, pred, emb, step: int,
                    optimizer=None, record: dict | None = None, first=None) -> None:
    """``first``: the run's :class:`DescribedInput` (described tracks); saved under ``describe`` with its
    vocabulary (:func:`described_state`), so the checkpoint says what its description vectors stand for."""
    state = dict(dna_config=dna_config, jt=jt.to_dict(), dna=dna.state_dict(), track=track.state_dict(),
                 pred=pred.state_dict(), emb=emb.state_dict(), step=int(step), record=record or {})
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
