"""KronGenome: a base-resolution genome model with a KronLSTM core over binned sequence (the multi-track pilot).

The shape follows AlphaGenome's U-Net (Avsec et al., Nature 2026): convolutions at single-base resolution halve the
length ``n_down`` times (128-bp bins for 7), a bidirectional KronLSTM core runs over the bins, and a decoder brings
the representation back to single bases with skip connections from the encoder. The core's cost is linear in length,
so a window can be a whole gap-free contig: segments (``cu_seqlens``) keep the recurrence from crossing a gap.

Stage 1 trains masked-base prediction (no tracks needed); stage 2 adds track heads on the same representations.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from kron_core.bidirectional import BiKronLSTMBlock
from kron_core.blocks import set_slow_heads  # noqa: F401  (lived here; apply_slow_heads calls it by this name)
from kron_dna.contacts import ContactHead, ContactProfileHead

#: Input channels: A, C, G, T, N (unknown or gap), MASK.
BASES = "ACGTN"
N_IN = 6
MASK_CHANNEL = 5

#: Context ids (rows of ``KronGenome.context``), fixed here so that runs started at different times agree on what
#: an id means. A row is added to the core's input bins; every row starts at zero. A checkpoint with fewer rows loads
#: into a larger table through :func:`expand_state_dict` (the new rows start at zero, or at the nuclear row).
#:
#: ===========  ==========================================================================================
#: 0            nuclear reference sequence (every nuclear window today)
#: 1 - 33       organelle genomes: the id IS the NCBI genetic-code table (2 vertebrate mito, 5 invertebrate
#:              mito, 11 plastid ...); unused table numbers stay reserved for their table
#: 34 - 63      reserved: further sequence classes (plastid vs mitochondrion split, viral, synthetic, ...)
#: 64 - 191     species (128 slots); the reference species keeps 0, a species id is ``64 + index`` in a
#:              species list that a run must store beside its checkpoint
#: 192 - 223    assemblies / haplotypes of one species (e.g. T2T-CHM13 vs hg38, hap1 vs hap2)
#: 224 - 255    cell states / conditions (tissue, age bin, treatment)
#: 256 - 4351   cell types / biosamples (4,096 slots): a run stores its biosample list beside its checkpoint, the
#:              id is ``256 + index``; a window given none is the model without a cell type
#: ===========  ==========================================================================================
#:
#: A window may carry several ids at once (``context`` of shape ``[B, K]``; their rows are summed and ids < 0 are
#: ignored), e.g. ``[64 + k, 192 + a]`` for species k on assembly a. ``n_contexts = 256`` provisions every range.
CONTEXT_RANGES = {"nuclear": (0, 1), "organelle": (1, 34), "sequence_class": (34, 64), "species": (64, 192),
                  "assembly": (192, 224), "cell_state": (224, 256), "cell": (256, 4352)}
N_CONTEXTS_ORGANELLE = 34      # what --mito needs: ids 0..33
N_CONTEXTS_ALL = 256           # every range but the cell types
N_CONTEXTS_CELLS = 4352        # with the cell types


def context_id(kind: str, index: int = 0) -> int:
    """The context id of the ``index``-th slot of range ``kind`` (see ``CONTEXT_RANGES``); for "organelle" the index
    is the genetic-code table itself (1..33)."""
    lo, hi = CONTEXT_RANGES[kind]
    cid = index if kind == "organelle" else lo + index
    if not lo <= cid < hi:
        raise ValueError(f"context {kind!r} index {index} falls outside ids {lo}..{hi - 1}")
    return cid


@dataclass
class KronGenomeConfig:
    d_model: int = 384          # the core's width (at bin resolution)
    n_heads: int = 6
    n_layers: int = 8           # KronLSTM blocks in the core
    ff_units: int = 1152
    dropout: float = 0.1
    stem_channels: int = 96     # channels at single-base resolution
    n_down: int = 7             # 2**7 = 128-bp bins
    n_tracks: int = 0           # stage 2: per-base track logits beside the masked-base head (TRACKS)
    arch: str = "v1"            # "v2": per-position RMS norm, two convs per block, scaled projected decoder skips,
                                # MLP heads (see ConvBlock2); "v1" checkpoints load unchanged; "v2l": v2 with
                                # NTv3's lighter conv layout (one conv per decoder step, pool right after the stem;
                                # see KronGenome._init_v2l_convs)
    head_hidden: int = 0        # v2: hidden width of the MLP heads (0 = 2 x stem_channels)
    n_epigenomes: int = 0       # cell-type conditioning: activity per 128-bp bin in each epigenome, one shared head
                                # FiLM-modulated by a learned epigenome embedding (Bolero-style)
    chunk_ratio: float = 0.0    # learned chunking (H-Net): > 0 replaces fixed pooling past 2**n_down bp by a router
                                # that picks chunk starts, ~1 in chunk_ratio positions on average (ratio loss)
    local_width: int = 0        # two-pathway: a light KronLSTM at single bases beside the long-range core (0: off)
    local_layers: int = 2
    local_span: int = 8192      # the local track's state restarts every this many bases (bounded memory)
    chunk_length_feature: bool = False  # with chunking: tell the core each chunk's log-length (time-aware gating)
    jepa: bool = False          # a predictor of an EMA target's core states from the masked input's (JEPA-DNA)
    jepa_pred_kind: str = "mlp"  # the JEPA predictor: "mlp" (per bin, as before) or "context" (a mask embedding
                                # at hidden bins, then bidirectional KronLSTM layers over the core states and a residual
                                # readout that starts as the identity, so it begins as the masked core: JepaContextPredictor)
    jepa_pred_layers: int = 2   # context: KronLSTM layers of the predictor
    jepa_track_dims: int = 0    # > 0: the predictor also predicts this many track features at hidden bins (a linear
                                # readout, ``last_jepa_tracks``): the target model's own track-head predictions on the
                                # clean window, compressed by jepa_track_features. New parameters only
    inter_levels: list = field(default_factory=list)   # v2: pooling levels (1 = 2 bp ... n_down - 1) that get a
                                # recurrent block inside the conv tower, one in the encoder and one in the decoder at
                                # that resolution (InterKron: a light bidirectional KronLSTM, restarting every
                                # local_span bases, added through a map that starts at zero). [3] = at 8 bp
    inter_width: int = 128      # the width of those blocks
    inter_parallel: bool = False  # the same two blocks per level as a side branch instead of inside the tower: the
                                # encoder's features of the level go through both, and (output - input) is added to
                                # the decoder at that level (zero at the start); the tower itself stays plain
    slow_layers: list = field(default_factory=list)   # core layers (0-based) where slow_heads heads (the ones with
                                # the longest memory) start with a slow memory, in both directions (set_slow_heads)
    slow_heads: int = 2         # heads per direction and layer that are made slow
    slow_pick: str = "longest"  # which heads: those with the "longest" or the "shortest" memory as the layer stands
    slow_spread: str = "channels"   # "channels": every slow head has the whole slow_range over its channels;
                                # "heads": the range is cut into one band per slow head (a spectrum of head speeds:
                                # slow_heads = n_heads and a range from a few bins to the window gives each head its own)
    slow_range: list = field(default_factory=lambda: [30_000, 1_000_000])   # their channels' half-lives, bases,
                                # spread log-uniformly from the first to the second
    context_layers: list = field(default_factory=list)   # core layers (0-based) before which the window's context
                                # vector (species, cell type, ...: the summed rows of its ids) is added again, each
                                # through its own map that starts at zero; the vector enters at the core's input
                                # in every model, this carries it to later layers
    slow_tiers: list = field(default_factory=list)   # memory tiers in place of slow_heads and slow_range: a list of
                                # [heads, shortest half-life, longest half-life] (bases), set in the order given, each
                                # tier taking its heads from those no earlier tier took ([[2, 30000, 1000000],
                                # [2, 3000, 30000]]: 2 slow heads, 2 medium, the rest as the layer draws them)
    layer_heads: list = field(default_factory=list)   # memory heads per direction of each core layer, one number per
                                # layer in place of n_heads ([6, 6, 6, 8, 8, 8, 8, 8, 8]: wide heads low, more heads
                                # high); d_model must divide by each
    decoder: str = "unet"       # "unet": the convolutional decoder, up through every level with the encoder's skips;
                                # "fuse": no decoder half (arch v2 only): each base's features are the stem's 1-bp
                                # features plus its bin's core state plus a learned term for its place in the bin
                                # (BaseFusion); what reads the decoder's output reads this, unchanged
    stem_memory: str = ""       # what is added to the stem's output at single bases, through a gain that starts at
                                # zero (a model with it starts as the model without): "kmer", an exact table of every
                                # 1- to stem_memory_k-mer around the base (KmerMemory, after Gengram); "conv", a
                                # convolution stack of about the same size on the same bases (ConvMemory: the control)
    stem_memory_k: int = 6
    head_dim: int = 0           # > 0: every core head has this width whatever d_model and the head count (the
                                # memory inside a layer is heads * head_dim wide; the stream between layers stays
                                # d_model): more heads no longer means narrower heads. 0: d_model / heads
    layer_tiers: list = field(default_factory=list)   # memory tiers per core layer, in place of slow_layers and
                                # slow_tiers: rows [layer (0-based), heads, shortest half-life, longest half-life]
                                # (bases), set in the order given; within a layer each row takes heads no earlier row
                                # took ([[6, 2, 20000, 100000], [6, 2, 60000, 300000]]: layer 6 gets two heads at
                                # 20-100 kb and two at 60-300 kb; layers with no row keep their own draw)
    slow_freeze: bool = False   # the heads a tier set keep their decays: their rate, decay bias and (zero) input map
                                # get no gradient, so training cannot shorten them (measured 5 Dec: over 170k steps
                                # slow heads set at 166 kb fell to a median of 90 kb)
    coarse_ratio: int = 0       # > 0: a block over the core's states pooled by this many bins (64 at 32-bp bins =
                                # 2,048 bp, 512 positions per Mb), added back through a map that starts at zero
    coarse_after: int = 5       # it runs after this many core layers
    coarse_kind: str = "attention"   # "attention" (pre-norm self-attention + MLP, sinusoidal positions) or "kron"
                                # (a bidirectional KronLSTM block): at 2 kb, 100 kb is 50 positions
    coarse_width: int = 128
    coarse_heads: int = 4
    bin_convs: int = 0          # v2/v2l: this many extra k=5 residual convolutions at bin resolution on each side of
                                # the core (after the last pooling, before the first unpooling), dilation 1, 2, 4, 8,
                                # 8, ...: local capacity and reach where it is cheap, for a core at fine bins whose
                                # conv tower has fewer levels, plus a skip from the core's input to the decoder's
                                # first step (bin_skip), the path the coarsest encoder skip gives a deeper tower.
                                # All start as the identity (BinConv; the skip's 1x1 map starts at zero)
    codon_dims: int = 0         # > 0: a head that predicts this many protein features per codon from the decoder
                                # states of the codon's three bases (CodonHead; targets: protein_targets, a protein
                                # model's per-residue features laid on codons). New parameters only
    contact_tracks: int = 0     # > 0: a head that predicts contact maps (one per biosample) between the cells of a
                                # window from the core's states (contacts.ContactHead; targets: prep_hic.py's stores
                                # through contacts.ContactStores). Run by the trainer on forward's core states
    contact_width: int = 64
    contact_reach: int = 201    # pairs up to this many cells apart, the store's diagonals (1 Mb at 5 kb cells)
    contact_profile: bool = False   # with contact_tracks: a second head, contacts.ContactProfileHead, that reads
                                # each cell's contacts from that cell's state alone (the pair head sees both ends,
                                # so only this one asks the core to carry the far end)
    n_contexts: int = 0         # v2: learned context embeddings added to the core's input bins: 0 nuclear, else
                                # the organelle's NCBI genetic code table (2 vertebrate mito, 5 invertebrate, ...)
    n_ntv3: int = 0             # quantitative per-base assay tracks (NTv3 bigwigs): one output per track, predicted
                                # in the same log1p units the targets are stored in, beside the masked-base head
    n_in_extra: int = 0         # reserved per-base input channels after the 6 base channels (repeat mask, variant
                                # dosage, methylation, ...): zero-initialised stem weights, so absent = zero = today
    xheads: list = field(default_factory=list)   # further heads, each its own module: [name, outputs] or
                                # [name, outputs, bin] in registration order (v2/v2l). bin 1 (default) predicts per
                                # base; bin k (a power of two up to 1024; may exceed 2**n_down) predicts per k bases from the mean of
                                # the decoder states over them, so memory falls k-fold and thousands of outputs fit.
                                # A head added to a trained model is new parameters only; the inherited heads keep
                                # their keys, shapes and outputs
    xhead_hints: list = field(default_factory=list)   # [head name, channels]: that head also reads a hint of this
                                # many per-base channels (e.g. a gene annotation carried over from a relative, as the
                                # genes head's own label channels plus one "a projection exists here" channel),
                                # given per forward in ``x_hint``; a map that starts at zero adds it to the states
                                # the head reads, so a checkpoint from before behaves the same until trained with it
    xheads_core: list = field(default_factory=list)   # names of further heads that read the core directly: the
                                # stem's 1-bp features plus the bin's core state (a BaseFusion of their own,
                                # ``xfuse``), not the decoder's output. With decoder "unet" only; the other heads
                                # and the decoder are as before. [] : every head reads the decoder (as before)
    xhead_hint_skip: float = 0.0    # > 0: a hinted head whose hint is its own output channels plus one also gets
                                # the hint added to its outputs, through a per-channel map without bias that starts
                                # at this value on each channel's own hint and at zero elsewhere. The head then
                                # starts from "what the hint marks, and what the head itself finds" and learns the
                                # corrections; a zero or absent hint changes nothing. 0: no such path (as before)
    xhead_hidden: int = 0       # hidden width of the further heads (0: as the other MLP heads), their memory knob
    xhead_kind: str = "mlp"     # the further heads' kind: "mlp" (MLPHead, per position) or "kron" (KronHead: a
                                # per-base readout plus bidirectional KronLSTM layers over xhead_bin-base means)
    xhead_layers: int = 2       # kron: KronLSTM layers per head
    xhead_bin: int = 32         # kron: bases per step of the heads' KronLSTM
    xhead_width: int = 128      # kron: the heads' KronLSTM width
    xhead_reads: list = field(default_factory=list)    # [name, [source heads], hidden] per head that also reads other
                                # heads' outputs (HeadReader): the head's own output plus a small network over its
                                # input states and the sources' predictions for the same sequence, e.g. a ChIP head
                                # reading the predicted DNase and ATAC of every cell. It starts at zero, so a
                                # checkpoint's head is unchanged at the start; no sources: the same network on the
                                # states alone, the control of equal size
    xhead_pres: list = field(default_factory=list)     # [name, width] per binned head that also reads single bases
                                # before they are averaged (BinPre): a head at bins of 128 bases is given the bin's
                                # mean state, in which one motif's bases are 1/128 of the sum and nothing non-linear
                                # has looked at them; this adds a short convolution block at single bases, pooled
                                # per bin by mean and by maximum, to the head's output. It starts at zero
    xhead_towers: list = field(default_factory=list)   # [name, kind, width] per head that is a TowerHead in place
                                # of the run's kind: residual convolutions at single bases over the decoder states.
                                # kind "short": one block of 9 bases; "long": SpliceAI's 10k stack (about 5 kb a side)

    xhead_mix: bool = False     # True (genome-train --xhead-mix): every further head reads its own learned mix of the
                                # states after ALL core layers, in place of the last layer's alone: sum over layers l
                                # of w[l] * core_norm(state after layer l), w one plain scalar per layer (no softmax,
                                # no constraint; the head's parameter ``xheads.NAME.mix``), starting at 0 for every
                                # layer and 1 for the last, which is exactly the last layer's states. The heads must
                                # read the core directly (xheads_core names all of them, or decoder "fuse"): the
                                # mix goes into their fused layer in place of the last layer's states

    def to_dict(self) -> dict:
        return asdict(self)


class JepaContextPredictor(nn.Module):
    """A JEPA predictor that reads context (genome-train --jepa-pred context): a learned mask embedding is added at the
    hidden bins, ``layers`` bidirectional KronLSTM blocks run over the core states of each packed row, and a residual
    readout zero-initialised, so at the start it returns the core states as they are (the masked core, the
    baseline it must beat)."""

    def __init__(self, c: "KronGenomeConfig") -> None:
        super().__init__()
        self.mask = nn.Parameter(torch.zeros(c.d_model))
        self.layers = nn.ModuleList(BiKronLSTMBlock(c.d_model, c.n_heads, c.ff_units, c.dropout, c.n_layers + i)
                                    for i in range(c.jepa_pred_layers))
        self.out_norm = nn.RMSNorm(c.d_model, eps=1e-5)
        self.out = nn.Linear(c.d_model, c.d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, core: torch.Tensor, cu: torch.Tensor, hidden: torch.Tensor | None = None) -> torch.Tensor:
        h = core if hidden is None else core + hidden.unsqueeze(-1).to(core.dtype) * self.mask.to(core.dtype)
        for layer in self.layers:
            h = layer(h, cu)
        return core + self.out(self.out_norm(h))


def make_jepa_predictor(c: "KronGenomeConfig") -> nn.Module | None:
    """The config's JEPA predictor, or None without ``jepa``."""
    if not c.jepa:
        return None
    if c.jepa_pred_kind == "context":
        if c.arch == "v3" or c.chunk_ratio:
            raise ValueError("jepa_pred_kind context needs arch v1, v2 or v2l without learned chunking")
        return JepaContextPredictor(c)
    if c.jepa_pred_kind != "mlp":
        raise ValueError(f"jepa_pred_kind must be mlp or context, got {c.jepa_pred_kind!r}")
    return nn.Sequential(nn.RMSNorm(c.d_model, eps=1e-5), nn.Linear(c.d_model, 2 * c.d_model), nn.GELU(),
                         nn.Linear(2 * c.d_model, c.d_model))


def make_jepa_track_readout(c: "KronGenomeConfig") -> nn.Module | None:
    """The predictor's linear readout to ``jepa_track_dims`` track features, or None."""
    if not c.jepa_track_dims:
        return None
    if not c.jepa:
        raise ValueError("jepa_track_dims needs jepa")
    return nn.Linear(c.d_model, c.jepa_track_dims)


def track_projection(name: str, channels: int, dims: int) -> torch.Tensor:
    """A fixed ``[channels, dims]`` projection for one head's outputs: Gaussian, seeded by the head's name and both
    sizes, so it is the same after every restart and on every machine, with nothing to fit or to save."""
    import zlib
    g = torch.Generator().manual_seed(zlib.crc32(f"{name}:{channels}:{dims}".encode()))
    return torch.randn(channels, dims, generator=g) / math.sqrt(dims)


def layout_fingerprint(chroms, starts, ends, offsets) -> str:
    """A SHA-256 of a prepared genome's contig layout (``contigs.parquet``: name, start, end and offset of each
    contig, in offset order). A store that addresses bases by layout offset (the codon store) records it, and its
    reader refuses a genome prepared differently, where the same offsets are other bases."""
    import hashlib
    rows = sorted(zip((int(o) for o in offsets), (str(c) for c in chroms), (int(a) for a in starts), (int(b) for b in ends)))
    return hashlib.sha256("\n".join(f"{c}\t{a}\t{b}\t{o}" for o, c, a, b in rows).encode()).hexdigest()


PROTEIN_SPACE, PROTEIN_ACTIVE = 16384, 64       # the ESM Atlas's sparse features: 64 active of 16,384 per residue
_PROTEIN_PROJ: dict = {}


def protein_projection(dims: int, space: int = PROTEIN_SPACE) -> torch.Tensor:
    """A fixed ``[space, dims]`` Gaussian projection of the protein feature space, seeded by both sizes (the same
    after every restart and on every machine); kept after its first use."""
    if (dims, space) not in _PROTEIN_PROJ:
        g = torch.Generator().manual_seed(1_000_003 * space + dims)
        _PROTEIN_PROJ[(dims, space)] = torch.randn(space, dims, generator=g) / math.sqrt(dims)
    return _PROTEIN_PROJ[(dims, space)]


def protein_targets(feat: torch.Tensor, val: torch.Tensor, scale: torch.Tensor, dims: int,
                    centre: torch.Tensor | None = None) -> torch.Tensor:
    """Codon targets from a protein model's sparse per-residue features: ``feat`` ``[N, k]`` feature ids, ``val``
    ``[N, k]`` their stored values (uint8) and ``scale`` ``[N]`` the protein's scale, as ``[N, dims]`` unit vectors:
    the active features' projection rows summed with weights ``val / 255 * scale``, minus ``centre`` ``[dims]`` when
    given, then normalised. Two residues with the same active features get the same direction; the length carries
    nothing and is dropped. No gradient.

    Without ``centre`` the targets share one large component (human codons: cosine 0.48 with their common mean,
    0.50 with their amino acid's mean), so a constant output nearly meets the loss and a head learns next to
    nothing: the first codon-head arm ended at 0.493. With the training codons' mean taken out
    (:func:`protein_centre`), a constant scores 0.02 and the amino acid's mean 0.15."""
    with torch.no_grad():
        proj = protein_projection(dims).to(feat.device)
        w = val.float() / 255.0 * scale.float().unsqueeze(-1)
        t = (proj[feat.long()] * w.unsqueeze(-1)).sum(1)
        if centre is not None:
            t = t - centre.to(t.device, t.dtype)
        return F.normalize(t, dim=-1)


def protein_centre(feat: torch.Tensor, val: torch.Tensor, scale: torch.Tensor, dims: int) -> torch.Tensor:
    """The mean of the unnormalised projected features over the given (training) codons, ``[dims]``: the ``centre``
    of :func:`protein_targets`."""
    with torch.no_grad():
        proj = protein_projection(dims).to(feat.device)
        w = val.float() / 255.0 * scale.float().unsqueeze(-1)
        return (proj[feat.long()] * w.unsqueeze(-1)).sum(1).mean(0)


def codon_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """One minus the cosine between predicted and target codon features (``[N, dims]``), averaged; zero when they
    point the same way, and zero with no codon."""
    if pred.shape[0] == 0:
        return pred.sum() * 0.0
    return (1.0 - F.cosine_similarity(pred.float(), target.float().detach(), dim=-1)).mean()


def track_shares(names: list[str], dims: int) -> list[int]:
    """``dims`` shared out over the heads ``names`` (sorted): equal parts, the first taking the remainder."""
    if not names or dims < len(names):
        raise ValueError(f"{dims} dims for {len(names)} heads")
    share = [dims // len(names)] * len(names)
    share[0] += dims - sum(share)
    return share


class TrackFeatureStats(nn.Module):
    """Running statistics of the richer JEPA target, so a window's target does not depend on what else is in its
    batch: per head the mean of every channel and the spread of its projected features, exponential averages over
    the valid bins of the training batches (``momentum`` per update, bias-corrected, so the first batch already
    gives its own statistics). Buffers: they belong in the checkpoint. ``channels``: ``{head: channels}``."""

    def __init__(self, channels: dict[str, int], dims: int, momentum: float = 0.01, floor: float = 1e-3) -> None:
        super().__init__()
        self.names, self.dims, self.momentum, self.floor = sorted(channels), dims, momentum, floor
        self.shares = dict(zip(self.names, track_shares(self.names, dims)))
        for n in self.names:
            self.register_buffer(f"mean_{n}", torch.zeros(channels[n]))
            self.register_buffer(f"var_{n}", torch.zeros(()))
        self.register_buffer("weight", torch.zeros(()))               # 1 - (1 - momentum) ** updates

    @torch.no_grad()
    def update(self, name: str, y: torch.Tensor, z_var: torch.Tensor | None = None) -> None:
        m = self.momentum
        if z_var is None:
            getattr(self, f"mean_{name}").mul_(1 - m).add_(y.mean(0).to(self.weight.device), alpha=m)
        else:
            getattr(self, f"var_{name}").mul_(1 - m).add_(z_var.to(self.weight.device), alpha=m)

    def mean(self, name: str) -> torch.Tensor:
        return getattr(self, f"mean_{name}") / self.weight.clamp_min(1e-12)

    def std(self, name: str) -> torch.Tensor:
        return (getattr(self, f"var_{name}") / self.weight.clamp_min(1e-12)).clamp_min(self.floor ** 2).sqrt()


def jepa_track_features(outputs: dict[str, torch.Tensor], dims: int, eps: float = 1e-6,
                        valid: torch.Tensor | None = None, stats: TrackFeatureStats | None = None,
                        update: bool = True) -> torch.Tensor:
    """The richer JEPA target: the target model's track-head predictions on the clean window, ``{head: [B, n,
    channels]}`` at one bin size, as ``[B, n, dims]`` dense features. Each head (in name order) gets an equal share
    of ``dims`` (the first takes the remainder): its outputs are centred per channel, projected by
    ``track_projection`` and scaled to unit spread, so a head with 1,643 channels weighs as much as one with 196.
    Predictions are dense at every bin, unlike the measured tracks, which are mostly zeros. No gradient.

    The centre and the spread come from ``stats`` when given (:class:`TrackFeatureStats`: running values, first
    updated with this batch's valid bins when ``update``), so the same window gets the same target in any batch;
    without ``stats`` they are this batch's own, taken over the bins ``valid`` (``[B, n]`` bool: real sequence, not
    padding; None: every bin). With no valid bin the features are zeros."""
    names = sorted(outputs)
    share = track_shares(names, dims)
    if stats is not None and (stats.names != names or stats.dims != dims):
        raise ValueError(f"stats are for {stats.names} at {stats.dims} dims, got {names} at {dims}")
    blocks = []
    with torch.no_grad():
        some = valid is None or bool(valid.any())
        if stats is not None and update and some:
            stats.weight.mul_(1 - stats.momentum).add_(stats.momentum)
        for name, k in zip(names, share):
            y = outputs[name].float()
            if not some and stats is None:
                blocks.append(y.new_zeros(*y.shape[:2], k))
                continue
            rows = y.reshape(-1, y.shape[-1]) if valid is None else y[valid.to(y.device)]     # [N, channels]
            proj = track_projection(name, y.shape[-1], k).to(y.device)
            if stats is None:
                mean = rows.mean(0)
                std = ((rows - mean) @ proj).std() + eps
            else:
                if update and some:
                    stats.update(name, rows)
                mean = stats.mean(name).to(y.device)
                if update and some:
                    stats.update(name, rows, ((rows - mean) @ proj).pow(2).mean())
                std = stats.std(name).to(y.device)
            blocks.append(((y - mean) @ proj) / std)
    return torch.cat(blocks, -1)


def jepa_track_coverage(hidden: torch.Tensor, ratio: int) -> float:
    """The share of hidden core steps (``[B, bins]`` bool) that lie in a track bin counted by the track loss: a
    track bin of ``ratio`` core steps counts only when all of them are hidden (:func:`pool_bins`), so short hidden
    blocks under wide track bins can leave the track loss with little to learn from. 1.0 at ratio 1."""
    n = int(hidden.sum())
    return float(pool_bins(hidden, ratio).sum()) * ratio / n if n else 0.0


def pool_bins(x: torch.Tensor, ratio: int) -> torch.Tensor:
    """``[B, bins, ...]`` core-step states (float: the mean) or a hidden mask (bool: all of them) per ``ratio``
    steps: a core at 32 bp against heads at 128 bp has ratio 4."""
    if ratio < 1:
        raise ValueError(f"ratio {ratio}: the track heads' bin must be a whole multiple of the core's step, not finer")
    if ratio == 1:
        return x
    b, n = x.shape[:2]
    if n % ratio:
        raise ValueError(f"{n} bins are not whole groups of {ratio}")
    g = x.reshape(b, n // ratio, ratio, *x.shape[2:])
    return g.all(2) if x.dtype == torch.bool else g.mean(2)


def jepa_track_loss(pred: torch.Tensor, target: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    """Mean squared error between the predictor's track features ``pred`` and the target's ``target`` (both ``[B, n,
    dims]``) over the hidden bins ``hidden`` ``[B, n]``; zero when they are equal, and zero without a hidden bin."""
    if not bool(hidden.any()):
        return pred.sum() * 0.0
    return (pred.float()[hidden] - target.float()[hidden].detach()).pow(2).mean()


MAX_HEAD_BIN = 1024


def grid_of(config: KronGenomeConfig) -> int:
    """The bases every window, split piece and head span must be a multiple of: the core's step (``2**n_down``),
    or the widest further head's bin when that is wider. A core at 32 bp with track heads at 128 bp has a grid of
    128: the heads average decoder states over whole bins wherever the core's own steps fall."""
    return max([2 ** config.n_down] + [int(h[2]) for h in config.xheads if len(h) > 2])


def one_hot(seq: torch.Tensor) -> torch.Tensor:
    """``[B, L]`` base indices (0..4 for A, C, G, T, N; 5 for a masked base) -> ``[B, 6, L]`` float."""
    return F.one_hot(seq.long(), N_IN).transpose(1, 2).float()


def hard_codes(seq: torch.Tensor) -> torch.Tensor:
    """``[B, L]`` base codes of a stem input: integer codes as they are; of float channel weights ``[B, 6, L]`` the
    channel that holds (nearly) all of a base's weight, and 4 (unknown) where no channel does."""
    if not seq.is_floating_point():
        return seq.long()
    top, at = seq.max(1)
    return torch.where(top >= 0.999, at, torch.full_like(at, 4))


class KmerMemory(nn.Module):
    """A table of every k-mer, k = 1..``kmax`` (4 + 16 + ... + 4**kmax rows: 5,460 at 6), read at each base for the
    k bases around it and added to the stem's features through a per-position gate and a per-channel gain that
    starts at zero. A k-mer that holds N or a masked base reads a zero row. After Gengram (EMNLP 2026), with an
    exact table in place of its hashed one: at 6 bases nothing needs hashing."""

    def __init__(self, width: int, kmax: int = 6) -> None:
        super().__init__()
        self.kmax = kmax
        self.tables = nn.ModuleList(nn.Embedding(4 ** k + 1, width, padding_idx=4 ** k) for k in range(1, kmax + 1))
        for t in self.tables:
            nn.init.normal_(t.weight, std=0.02)
            with torch.no_grad():
                t.weight[t.padding_idx].zero_()
        self.gate = nn.Conv1d(2 * width, width, 1)
        self.gain = nn.Parameter(torch.zeros(width))

    def index(self, codes: torch.Tensor, k: int) -> torch.Tensor:
        """``[B, L]`` row of the k-mer at bases ``i - (k - 1) // 2 .. i + k // 2`` of each base i (the first base the
        most significant digit); the zero row where one of them is not A, C, G or T or lies outside the window."""
        left = (k - 1) // 2
        c = F.pad(codes, (left, k - 1 - left), value=4).unfold(1, k, 1)                 # [B, L, k]
        pw = 4 ** torch.arange(k - 1, -1, -1, device=codes.device)
        idx = (c.clamp(max=3) * pw).sum(-1)
        return torch.where((c > 3).any(-1), torch.full_like(idx, 4 ** k), idx)

    def read(self, codes: torch.Tensor) -> torch.Tensor:
        m = self.tables[0](self.index(codes, 1))
        for k in range(2, self.kmax + 1):
            m = m + self.tables[k - 1](self.index(codes, k))
        return m.transpose(1, 2)                                                        # [B, width, L]

    def forward(self, h: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        m = self.read(hard_codes(seq)).to(h.dtype)
        return h + self.gain.to(h.dtype)[None, :, None] * torch.sigmoid(self.gate(torch.cat([h, m], 1))) * m


class ConvMemory(nn.Module):
    """The control of :class:`KmerMemory`: a convolution stack on the same bases with about as many parameters
    (a k=7 convolution over the base channels, then ``layers`` k=15 convolutions), added through the same kind of
    gain that starts at zero. ``layers`` is chosen so the sizes match (:func:`stem_memory`)."""

    def __init__(self, width: int, layers: int) -> None:
        super().__init__()
        self.first = nn.Conv1d(N_IN, width, 7, padding=3)
        self.rest = nn.ModuleList(nn.Conv1d(width, width, 15, padding=7) for _ in range(layers))
        self.gain = nn.Parameter(torch.zeros(width))

    def forward(self, h: torch.Tensor, seq: torch.Tensor) -> torch.Tensor:
        m = self.first(base_channels(seq).to(h.dtype))
        for conv in self.rest:
            m = conv(F.gelu(m))
        return h + self.gain.to(h.dtype)[None, :, None] * m


def stem_memory(kind: str, width: int, kmax: int) -> nn.Module:
    """The module ``config.stem_memory`` names; the convolution arm gets the number of k=15 layers whose size is
    nearest the k-mer table's."""
    if kind == "kmer":
        return KmerMemory(width, kmax)
    if kind == "conv":
        want = sum(p.numel() for p in KmerMemory(width, kmax).parameters())
        per = width * width * 15 + width
        return ConvMemory(width, max(1, round((want - (N_IN * width * 7 + 2 * width)) / per)))
    raise ValueError(f"stem_memory is '', 'kmer' or 'conv', got {kind!r}")


def base_channels(seq: torch.Tensor) -> torch.Tensor:
    """The stem's base input: integer codes ``[B, L]`` -> :func:`one_hot`; a float ``[B, 6, L]`` of per-base channel
    weights (fractional bases, e.g. 0.5 A + 0.5 G at a heterozygous site) passes through as float32."""
    if seq.is_floating_point():
        if seq.dim() != 3 or seq.shape[1] != N_IN:
            raise ValueError(f"float base input must be [B, {N_IN}, L], got {tuple(seq.shape)}")
        return seq.float()
    if seq.dim() != 2:
        raise ValueError(f"integer base input must be [B, L] codes, got {tuple(seq.shape)}")
    return one_hot(seq)


#: Names of the stem's input channels, in order: the 6 base channels, then the ``n_in_extra`` reserved ones. A
#: reserved channel genome-train actually feeds gets a name here (its index into ``extra`` is the value); the others
#: are recorded as ``reserved<i>`` in a run's record (``genome-train`` writes the registry into every checkpoint).
BASE_INPUT_CHANNELS = ("A", "C", "G", "T", "N", "MASK")
EXTRA_INPUT_CHANNELS = {"repeat": 0}    # --repeat-channel: 1 = lower-case (soft-masked) base in the source FASTA


def input_channel_registry(n_in_extra: int, fed: tuple[str, ...] = ()) -> dict[str, int]:
    """Name -> stem input column: the base channels 0..5, then ``n_in_extra`` reserved columns, named after
    ``EXTRA_INPUT_CHANNELS`` when listed in ``fed`` and ``reserved<i>`` otherwise."""
    reg = {n: i for i, n in enumerate(BASE_INPUT_CHANNELS)}
    names = {EXTRA_INPUT_CHANNELS[f]: f for f in fed}
    for i in range(n_in_extra):
        reg[names.get(i, f"reserved{i}")] = N_IN + i
    return reg


def soft_base_channels(inputs: torch.Tensor, targets: torch.Tensor | None, rate: float,
                       generator: torch.Generator | None = None) -> torch.Tensor:
    """Training-time fractional bases (``genome-train --soft-base-rate``): integer ``inputs`` ``[B, L]`` (after
    masking) -> ``[B, 6, L]`` float32. Of the positions that show a base (A, C, G, T) and are not masked-LM targets
    (``targets == -100``; ``None``: no targets), each is mixed with probability ``rate``: 0.5 of its base and 0.5 of
    one of the other three, drawn uniformly, i.e. what :func:`haplotype_channels` gives at a heterozygous site.
    N, MASK and every target position keep their one-hot, so the loss and its targets are unchanged. Draws two
    ``[B, L]`` random tensors from ``generator`` (``None``: the global one); call it only when ``rate > 0``."""
    x = one_hot(inputs)
    free = inputs < 4
    if targets is not None:
        free = free & (targets == -100)
    pick = (torch.rand(inputs.shape, generator=generator, device=inputs.device) < rate) & free
    shift = torch.randint(1, 4, inputs.shape, generator=generator, device=inputs.device)
    other = (inputs.long().clamp(max=3) + shift) % 4                            # one of the other three bases
    mixed = 0.5 * x + 0.5 * F.one_hot(other, N_IN).transpose(1, 2).float()
    return torch.where(pick.unsqueeze(1), mixed, x)


def haplotype_channels(hap1, hap2) -> torch.Tensor:
    """Two aligned haplotypes of base codes (0..4 A, C, G, T, N; 5 MASK; numpy or torch, ``[..., L]``) ->
    ``[..., 6, L]`` float32 weights, the mean of their one-hots: 1.0 where they agree, 0.5 + 0.5 at a heterozygous
    site. Feed to ``KronGenome.forward`` in place of integer codes."""
    a, b = (torch.as_tensor(np.asarray(h) if not torch.is_tensor(h) else h).long() for h in (hap1, hap2))
    if a.shape != b.shape:
        raise ValueError(f"haplotypes differ in shape: {tuple(a.shape)} vs {tuple(b.shape)}")
    if (a.min() < 0) or (a.max() >= N_IN) or (b.min() < 0) or (b.max() >= N_IN):
        raise ValueError(f"base codes must lie in 0..{N_IN - 1}")
    return 0.5 * (F.one_hot(a, N_IN) + F.one_hot(b, N_IN)).movedim(-1, -2).float()


def diploid_channels(inputs: torch.Tensor, other: torch.Tensor, targets: torch.Tensor | None = None,
                     soft: torch.Tensor | None = None) -> torch.Tensor:
    """A person's two haplotypes as one training input (``genome-train --donor-draw``): integer ``inputs`` ``[B, L]``
    (the first haplotype, after masking) and ``other`` ``[B, L]`` (the second, unmasked; equal to the first in a row
    that is no donor window) -> ``[B, 6, L]`` float32. Where both show a base, they differ and the position is no
    masked-LM target (``targets == -100``; ``None``: no targets), the input is 0.5 of each, as
    :func:`haplotype_channels` gives; N, MASK and every target position keep what they had, so the loss and its
    targets are unchanged. ``soft``: the ``[B, 6, L]`` input :func:`soft_base_channels` already made of ``inputs``,
    kept wherever the haplotypes agree (None: the one-hot of ``inputs``)."""
    x = one_hot(inputs)
    other = other.to(inputs.device).long()
    het = (inputs < 4) & (other < 4) & (other != inputs)
    if targets is not None:
        het = het & (targets == -100)
    mixed = 0.5 * x + 0.5 * F.one_hot(other.clamp(max=N_IN - 1), N_IN).transpose(1, 2).float()
    return torch.where(het.unsqueeze(1), mixed, x if soft is None else soft)


#: IUPAC nucleotide codes as weights over A, C, G, T (equal shares). N and anything unknown (gap, '.', '-')
#: go to the N channel, as :func:`encode_bases` does, so an all-N stretch looks to the model as it always has.
IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "U": "T", "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT",
         "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG"}
_IUPAC_TABLE = np.zeros((256, N_IN), dtype=np.float32)
_IUPAC_TABLE[:, 4] = 1.0                                       # default: N
for _k, _v in IUPAC.items():
    for _case in (_k, _k.lower()):
        _IUPAC_TABLE[ord(_case)] = 0.0
        for _base in _v:
            _IUPAC_TABLE[ord(_case), "ACGT".index(_base)] = 1.0 / len(_v)


def iupac_channels(seq: str) -> torch.Tensor:
    """A DNA string with IUPAC ambiguity codes -> ``[6, L]`` float32 base weights (R = 0.5 A + 0.5 G, B = 1/3 each
    of C, G, T, ...; N and unknown letters -> the N channel; lower case = upper case). Add a batch axis with
    ``.unsqueeze(0)`` for ``KronGenome.forward``."""
    codes = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    return torch.from_numpy(_IUPAC_TABLE[codes].T.copy())


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 5) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, c_in)
        self.conv = nn.Conv1d(c_in, c_out, k, padding=k // 2)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.conv(F.gelu(self.norm(x)))


class ChannelRMSNorm(nn.Module):
    """RMS norm over channels at each position of ``[B, C, L]``: unlike GroupNorm(1), no statistic depends on the
    window's length or content elsewhere, so a 4 kb chunk, a 128 kb window and a 1 Mb window are normalised alike."""

    def __init__(self, c: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(1, keepdim=True) + self.eps)).to(x.dtype) * self.weight[:, None]


# genome-train --lean-convs: the same function with less kept for backward. Norm+GELU is recomputed in backward
# (non-reentrant checkpoint: only its input is saved, not the fp32 copy, the cast-back and the scaled copy, nor GELU's
# input), and pooling takes the max of even and odd positions (no int64 index tensor; at exact ties the gradient is
# split instead of going to the first). Set by the CLI; parameters and checkpoints are unchanged.
LEAN_CONV = False


def _norm_weights(norm: nn.Module) -> list[torch.Tensor]:
    """A norm's learned tensors by attribute (on a split replica they are plain attributes, not parameters)."""
    return [t for t in (getattr(norm, "weight", None), getattr(norm, "bias", None), getattr(norm, "scale", None),
                        getattr(norm, "gain", None)) if isinstance(t, torch.Tensor)]


def norm_act(norm: nn.Module, x: torch.Tensor, act: bool = True) -> torch.Tensor:
    """``gelu(norm(x))`` (or ``norm(x)`` with ``act=False``), recomputed in backward under ``LEAN_CONV``."""
    f = (lambda t: F.gelu(norm(t))) if act else norm
    if LEAN_CONV and torch.is_grad_enabled() and x.requires_grad:
        return torch.utils.checkpoint.checkpoint(f, x, use_reentrant=False)
    return f(x)


def pool2(x: torch.Tensor) -> torch.Tensor:
    """``max_pool1d(x, 2)``; under ``LEAN_CONV`` without the index tensor."""
    if not LEAN_CONV:
        return F.max_pool1d(x, 2)
    n = x.shape[-1] - x.shape[-1] % 2
    return torch.maximum(x[..., 0:n:2], x[..., 1:n:2])


class ConvBlock2(nn.Module):
    """v2: two pre-norm k=5 convolutions with GELU and one residual (NTv3's encoder block), per-position norm."""

    def __init__(self, c_in: int, c_out: int, k: int = 5) -> None:
        super().__init__()
        self.norm1, self.conv1 = ChannelRMSNorm(c_in), nn.Conv1d(c_in, c_out, k, padding=k // 2)
        self.norm2, self.conv2 = ChannelRMSNorm(c_out), nn.Conv1d(c_out, c_out, k, padding=k // 2)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(norm_act(self.norm1, x))
        return self.skip(x) + self.conv2(norm_act(self.norm2, h))


class ResConv(nn.Module):
    """v2l: one pre-norm k=5 convolution with GELU and a residual (1x1-projected when the width changes); the unit
    of NTv3's stem branch and decoder steps, with KronGenome's per-position norm."""

    def __init__(self, c_in: int, c_out: int, k: int = 5) -> None:
        super().__init__()
        self.norm, self.conv = ChannelRMSNorm(c_in), nn.Conv1d(c_in, c_out, k, padding=k // 2)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.conv(norm_act(self.norm, x))


class InterKron(nn.Module):
    """A recurrent block inside the conv tower: a light bidirectional KronLSTM over the positions of one pooling
    level, each row its own document and its state restarting every ``span`` positions (bounded memory, and whole
    segments in every piece of a split window), added to the level's features through a 1x1 map that starts at
    zero, so the tower starts as it was without it."""

    def __init__(self, c: int, width: int, index: int) -> None:
        super().__init__()
        self.inp, self.out = nn.Conv1d(c, width, 1), nn.Conv1d(width, c, 1)
        self.block = BiKronLSTMBlock(width, max(1, width // 32), 2 * width, 0.0, index)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, span: int, checkpoint: bool = False) -> torch.Tensor:
        b, _, n = x.shape
        h = self.inp(x).transpose(1, 2).reshape(1, b * n, -1)
        per_row = torch.arange(0, n, min(span, n), device=x.device)
        starts = (torch.arange(b, device=x.device).unsqueeze(1) * n + per_row).reshape(-1)
        cu = torch.cat([starts, torch.tensor([b * n], device=x.device)]).to(torch.int32)
        h = (torch.utils.checkpoint.checkpoint(self.block, h, cu, use_reentrant=False)
             if checkpoint and torch.is_grad_enabled() else self.block(h, cu))
        return x + self.out(h.reshape(b, n, -1).transpose(1, 2))


def masked_base_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """The mean cross-entropy over the masked bases (targets other than -100), and a zero tied to the logits when a
    batch has none: ``F.cross_entropy``'s own mean over no target is NaN, which one batch of N only, or one whose
    masked bases all fell inside hidden blocks, would put into every weight."""
    if not bool((targets != -100).any()):
        return logits.float().sum() * 0.0
    # with a target, F.cross_entropy's own mean: the same floats as before this function (a sum divided by the count
    # differs in the last bit, which the parent-equivalence tests compare)
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)


def freeze_heads(mixer: nn.Module, heads: Sequence[int]) -> None:
    """The decays of ``heads`` of a KronLSTM mixer get no gradient from here on: their rate (``A_log``), their
    channels' decay bias (``dt_bias``) and the rows of the input-dependent map that :func:`set_slow_heads` zeroed
    (the last map of ``f_proj``; weight decay leaves a zero at zero). Called again, the heads add to those frozen."""
    n_heads = mixer.A_log.shape[0]
    per = mixer.dt_bias.shape[0] // n_heads
    frozen = sorted(set(getattr(mixer, "_frozen_heads", ())) | {int(k) for k in heads})
    for h in getattr(mixer, "_freeze_hooks", ()):
        h.remove()
    mixer._frozen_heads = frozen
    if not frozen:
        mixer._freeze_hooks = []
        return
    keep_head = torch.ones(n_heads)
    keep_head[frozen] = 0.0
    keep_chan = keep_head.repeat_interleave(per)

    def masked(keep: torch.Tensor):
        def hook(grad: torch.Tensor) -> torch.Tensor:
            k = keep.to(device=grad.device, dtype=grad.dtype)
            return grad * k.view(-1, *([1] * (grad.dim() - 1)))
        return hook
    mixer._freeze_hooks = [mixer.A_log.register_hook(masked(keep_head)), mixer.dt_bias.register_hook(masked(keep_chan)),
                           mixer.f_proj[-1].weight.register_hook(masked(keep_chan))]


def apply_slow_heads(model: "KronGenome") -> int:
    """``set_slow_heads`` on both directions of the core layers ``config.slow_layers``: at construction, and again
    by hand after loading a checkpoint that was trained without them (a load overwrites the init; the heads it
    takes lose what they had learned). With ``config.slow_tiers`` each tier is set in turn, on heads no earlier
    tier of that mixer took, in place of ``slow_heads`` and ``slow_range``. With ``config.layer_tiers`` every row
    names its own layer, in place of all of these (a mix that changes with depth). ``config.slow_freeze`` then
    takes the gradient from the decays of every head a tier set (:func:`freeze_heads`). Returns how many mixers
    were set."""
    c = model.config
    if c.layer_tiers and c.slow_layers:
        raise ValueError("layer_tiers names its layers itself: leave slow_layers empty")
    per_layer: dict[int, list] = {}
    if c.layer_tiers:
        for row in c.layer_tiers:
            if len(row) != 4:
                raise ValueError(f"layer_tiers rows are [layer, heads, shortest, longest], got {row}")
            per_layer.setdefault(int(row[0]), []).append((int(row[1]), float(row[2]), float(row[3])))
    else:
        tiers = [(int(h), float(lo), float(hi)) for h, lo, hi in c.slow_tiers] or [(c.slow_heads, *map(float, c.slow_range))]
        per_layer = {int(i): tiers for i in c.slow_layers}
    n = 0
    for i, tiers in per_layer.items():
        if not 0 <= i < len(model.core):
            raise ValueError(f"a memory tier names core layer {i} of {len(model.core)}")
        block = model.core[i]
        for mixer in (block.forward_mixer, block.backward_mixer):
            if mixer is not None and hasattr(mixer, "dt_bias"):
                taken: list[int] = []
                for heads, lo, hi in tiers:
                    taken += set_slow_heads(mixer, heads, lo / 2 ** c.n_down, hi / 2 ** c.n_down, c.slow_pick,
                                            c.slow_spread, tuple(taken))
                if c.slow_freeze:
                    freeze_heads(mixer, taken)
                n += 1
    return n


def core_heads(c: "KronGenomeConfig") -> list[int]:
    """Memory heads per direction of each core layer: ``layer_heads`` when given, else ``n_heads`` everywhere."""
    if not c.layer_heads:
        return [c.n_heads] * c.n_layers
    heads = [int(h) for h in c.layer_heads]
    if len(heads) != c.n_layers or any(h < 1 or (not c.head_dim and c.d_model % h) for h in heads):
        raise ValueError(f"layer_heads {c.layer_heads}: one head count per core layer ({c.n_layers}), each dividing "
                         f"d_model {c.d_model} (or give head_dim)")
    return heads


class BaseFusion(nn.Module):
    """Single-base features without a decoder half: ``GELU(skip(stem[i]) + core(state of i's bin) + place[i mod
    bin])``, ``[B, width, L]``. ``stem`` is the encoder's finest skip (1 bp), so a base keeps its own letters'
    local features (the masked-base loss lives on them: taking the 1-bp skip out of the U-Net cost 0.197 bits,
    taking out the whole core 0.017); the core state is the same for the ``bin`` bases of a bin, and the place term
    lets a base know where in its bin it sits. Both maps are 1x1, the core's is applied before it is repeated."""

    def __init__(self, d_model: int, width: int, bin: int) -> None:
        super().__init__()
        self.bin = int(bin)
        self.skip = nn.Conv1d(width, width, 1)
        self.core = nn.Conv1d(d_model, width, 1, bias=False)
        self.place = nn.Parameter(torch.zeros(width, self.bin))

    def forward(self, x: torch.Tensor, stem: torch.Tensor) -> torch.Tensor:
        if stem.shape[-1] != x.shape[-1] * self.bin:
            raise ValueError(f"BaseFusion: {x.shape[-1]} bins of {self.bin} bases against {stem.shape[-1]} bases")
        up = torch.repeat_interleave(self.core(x), self.bin, dim=-1)
        place = self.place.to(up.dtype).repeat(1, x.shape[-1])
        return F.gelu(self.skip(stem).to(up.dtype) + up + place)


class CoarseBlock(nn.Module):
    """One block over the core's states pooled to coarse positions (``ratio`` bins each, by mean), its output
    repeated back to the bins and added through a map that starts at zero. ``kind`` "attention": pre-norm
    self-attention over a segment's positions, sinusoidal positions added to its input, then an MLP; every position
    reads every other of its segment in one step, whatever their distance. "kron": a bidirectional KronLSTM block.
    It keeps the core's segments (``cu_seqlens``): positions are pooled inside a segment, counted from its start,
    and nothing is read across a segment's edge (a packed gap, another contig, padding), as in the core's own
    layers. A segment of any length is taken: one that is not whole positions ends in a shorter one."""

    def __init__(self, d_model: int, width: int, heads: int, kind: str, ratio: int, index: int) -> None:
        super().__init__()
        if kind not in ("attention", "kron"):
            raise ValueError("coarse_kind is 'attention' or 'kron'")
        self.kind, self.ratio, self.width = kind, int(ratio), width
        self.inp, self.out = nn.Linear(d_model, width), nn.Linear(width, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if kind == "kron":
            self.block = BiKronLSTMBlock(width, max(1, width // 32), 2 * width, 0.0, index)
        else:
            self.norm1, self.norm2 = nn.RMSNorm(width, eps=1e-5), nn.RMSNorm(width, eps=1e-5)
            self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
            self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def positions(self, index: torch.Tensor, dtype) -> torch.Tensor:
        half = self.width // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=index.device, dtype=torch.float32) / half)
        ang = index.to(torch.float32).unsqueeze(1) * freq
        return torch.cat([ang.sin(), ang.cos()], 1).to(dtype)

    def forward(self, h: torch.Tensor, cu: torch.Tensor, local: bool = False) -> torch.Tensor:
        """``[N, d_model]`` packed bins and their segments' edges ``cu`` (as the core's layers take them) -> the same
        shape. ``local`` (a control for evaluation): every position reads only itself, so what is left is the
        pooling, the positions and the maps, without any mixing between positions."""
        n, r, dev = h.shape[0], self.ratio, h.device
        lens = torch.diff(cu.to(torch.long))
        lens = lens[lens > 0]
        if int(lens.sum()) != n:
            raise ValueError(f"segments cover {int(lens.sum())} of {n} bins")
        s = lens.numel()
        per = (lens + r - 1) // r                                      # positions per segment
        start, first = torch.cumsum(lens, 0) - lens, torch.cumsum(per, 0) - per
        seg = torch.repeat_interleave(torch.arange(s, device=dev), lens)
        pos = first[seg] + (torch.arange(n, device=dev) - start[seg]) // r        # each bin's position
        p = int(per.sum())
        count = torch.zeros(p, device=dev, dtype=h.dtype).index_add_(0, pos, torch.ones(n, device=dev, dtype=h.dtype))
        z = self.inp(torch.zeros(p, h.shape[1], device=dev, dtype=h.dtype).index_add_(0, pos, h) / count.unsqueeze(1))
        seg_p = torch.repeat_interleave(torch.arange(s, device=dev), per)
        within = torch.arange(p, device=dev) - first[seg_p]             # a position's index in its segment
        if self.kind == "kron":
            edges = torch.arange(p + 1, device=dev) if local else torch.cat([first, first.new_tensor([p])])
            z = self.block(z.unsqueeze(0), edges.to(torch.int32))[0]
        else:
            z = z + self.positions(within, z.dtype)
            row, col = (torch.arange(p, device=dev), torch.zeros_like(within)) if local else (seg_p, within)
            dense = z.new_zeros(int(row.max()) + 1, int(col.max()) + 1, z.shape[1])
            dense[row, col] = z
            empty = torch.ones(dense.shape[:2], device=dev, dtype=torch.bool)
            empty[row, col] = False                                    # where a shorter segment has no position
            q = self.norm1(dense)
            dense = dense + self.attn(q, q, q, key_padding_mask=empty if bool(empty.any()) else None,
                                      need_weights=False)[0]
            z = (dense + self.mlp(self.norm2(dense)))[row, col]
        return h + self.out(z)[pos]


def bin_dilations(n: int) -> list[int]:
    """Dilations of ``n`` bin-level convolutions: 1, 2, 4, 8, then 8."""
    return [min(2 ** i, 8) for i in range(n)]


class BinConv(nn.Module):
    """A pre-norm k=5 residual convolution with dilation at bin resolution; its convolution starts at zero, so a
    stack of them starts as the identity and can be added to a trained model without changing it."""

    def __init__(self, c: int, dilation: int) -> None:
        super().__init__()
        self.norm = ChannelRMSNorm(c)
        self.conv = nn.Conv1d(c, c, 5, padding=2 * dilation, dilation=dilation)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(norm_act(self.norm, x))


class MLPHead(nn.Module):
    """v2: per-position two-layer head (norm, 1x1, GELU, 1x1), one per task, so tasks do not share one linear map."""

    def __init__(self, c_in: int, hidden: int, c_out: int) -> None:
        super().__init__()
        self.norm, self.fc1, self.fc2 = ChannelRMSNorm(c_in), nn.Conv1d(c_in, hidden, 1), nn.Conv1d(hidden, c_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(norm_act(self.norm, x, act=False))))

    def at(self, x: torch.Tensor, where: torch.Tensor | None) -> torch.Tensor:
        """The head's outputs ``[B, out, L]`` computed only at the positions ``where`` (``[B, L]`` bool) and zero
        elsewhere; ``where`` None: everywhere. The head is per position, so the selected outputs are those of
        ``forward``; its hidden layer (the wide tensor) exists only for the selected positions, which is the point:
        a loss on 15 % of a million bases then pays for 15 % of the head."""
        if where is None:
            return self(x)
        cols = x.transpose(1, 2)[where]                                # [N, C]: the selected positions' states
        out = x.new_zeros(x.shape[0], x.shape[2], self.fc2.out_channels)
        if cols.shape[0]:
            got = self(cols.t().unsqueeze(0))[0].t()                   # [N, out]
            out = out.to(got.dtype)
            out[where] = got
        else:                                                          # nothing selected: zero gradients, not None,
            # as the dense head would give; the weights by name: on a split replica parameters() is empty
            ws = [self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias, *_norm_weights(self.norm)]
            out = out + (sum(w.sum() for w in ws) * 0).to(out.dtype)
        return out.transpose(1, 2)


class CodonHead(nn.Module):
    """Protein features of a codon from the decoder states of its three bases, in reading order (so the strand is
    in the order the bases are given, and a codon split by an intron is read across it): the three states side by
    side through one hidden layer. ``forward(x, rows, pos)``: ``x`` ``[B, C, L]``, ``rows`` ``[N]`` the window of
    each codon, ``pos`` ``[N, 3]`` its bases' positions in the window; returns ``[N, dims]``."""

    def __init__(self, c_in: int, hidden: int, dims: int) -> None:
        super().__init__()
        self.norm = ChannelRMSNorm(c_in)
        self.fc1, self.fc2 = nn.Linear(3 * c_in, hidden), nn.Linear(hidden, dims)

    def forward(self, x: torch.Tensor, rows: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if rows.numel() == 0:
            # the weights by name: on a split replica they are plain attributes and parameters() is empty
            ws = [self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias, *_norm_weights(self.norm)]
            return x.new_zeros(0, self.fc2.out_features) + (sum(w.sum() for w in ws) * 0).to(x.dtype)
        cols = x[rows.unsqueeze(1), :, pos]                             # [N, 3, C]: only the codons' bases
        cols = norm_act(self.norm, cols.reshape(-1, cols.shape[-1]).t().unsqueeze(0), act=False)[0].t()
        return self.fc2(F.gelu(self.fc1(cols.reshape(rows.shape[0], -1))))


class KronHead(nn.Module):
    """A per-base linear readout plus ``layers`` bidirectional KronLSTM layers over ``bin``-base means of the states
    (each row its own document), whose outputs are added back at every base of their bin. Its context is the stretch
    it is given: in training the supervised span, in a split forward each card's piece."""

    def __init__(self, c: int, t: int, bin: int = 32, d: int = 128, layers: int = 2) -> None:
        super().__init__()
        self.bin, self.n_out = bin, t
        self.norm, self.local, self.down = ChannelRMSNorm(c), nn.Conv1d(c, t, 1), nn.Conv1d(c, d, 1)
        self.blocks = nn.ModuleList(BiKronLSTMBlock(d, 4, 2 * d, 0.0, i) for i in range(layers))
        self.out = nn.Conv1d(d, t, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The 1x1 map to the KronLSTM's width runs on the bin means, not on every base before pooling (a 1x1
        # convolution and a mean commute): one tensor of d channels per base less. What a per-base head still makes
        # at single bases, the normalised states, is recomputed in backward by checkpoint_xheads (--xhead-recompute).
        z = self.norm(x)
        local = self.local(z)
        if x.shape[-1] < self.bin:                                     # shorter than one step: the readout alone
            return local
        means = F.avg_pool1d(z, self.bin)
        p = self.down(means)                                           # [B, d, n]
        b, d, n = p.shape
        cu = torch.arange(0, b * n + 1, n, device=x.device, dtype=torch.int32)
        h = p.transpose(1, 2).reshape(1, b * n, d)
        for block in self.blocks:
            h = block(h, cu)
        h = h.reshape(b, n, d).transpose(1, 2)
        wide = torch.repeat_interleave(self.out(h), self.bin, dim=-1)
        return local + F.pad(wide, (0, x.shape[-1] - wide.shape[-1]))


class HeadReader(nn.Module):
    """What a head adds from other heads' predictions (``xhead_reads``): two 1x1 layers over the head's own input
    states ``x`` [B, c, n] and the sources' outputs ``src`` [B, n_src, n] at the same bins, each normalised over its
    channels. The second layer starts at zero. The sources carry no gradient: the reader learns from them, they do
    not learn from it."""

    def __init__(self, c: int, n_src: int, hidden: int, n_out: int) -> None:
        super().__init__()
        self.n_src = n_src
        self.norm = ChannelRMSNorm(c)
        self.norm_src = ChannelRMSNorm(n_src) if n_src else None
        self.fc1, self.fc2 = nn.Conv1d(c + n_src, hidden, 1), nn.Conv1d(hidden, n_out, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor, src: torch.Tensor | None = None) -> torch.Tensor:
        z = self.norm(x)
        if self.n_src:
            z = torch.cat([z, self.norm_src(src.detach().to(z.dtype))], 1)
        return self.fc2(F.gelu(self.fc1(z)))


class BinPre(nn.Module):
    """What a binned head adds from single bases before they are averaged (``xhead_pres``). The head itself reads
    each bin's mean state. This reads the states at single bases ``x`` [B, c, L]: a 1x1 map to ``width``, one
    residual block of two 9-base convolutions, an activation, then per bin of ``bin`` bases the mean and the maximum
    (a motif present once in the bin is the maximum's to keep), and a map to the head's outputs that starts at zero.
    Its context is the stretch it is given, as a head's: a split piece's first and last 8 bases see less."""

    def __init__(self, c: int, width: int, bin: int, n_out: int) -> None:
        super().__init__()
        self.bin = bin
        self.norm, self.down = ChannelRMSNorm(c), nn.Conv1d(c, width, 1)
        self.block, self.norm_out = TowerBlock(width, 9, 1), ChannelRMSNorm(width)
        self.out = nn.Conv1d(2 * width, n_out, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = norm_act(self.norm_out, self.block(self.down(self.norm(x))))
        return self.out(torch.cat([F.avg_pool1d(h, self.bin), F.max_pool1d(h, self.bin)], 1))


TOWERS = {"short": [(9, 1)],
          "long": [(11, 1)] * 4 + [(11, 4)] * 4 + [(21, 10)] * 4 + [(41, 25)] * 4}     # SpliceAI-10k's blocks


class TowerBlock(nn.Module):
    """A pre-norm residual block of two dilated convolutions (SpliceAI's residual unit, per-position norm); the
    second starts at zero, so the block starts as the identity."""

    def __init__(self, c: int, k: int, dilation: int) -> None:
        super().__init__()
        pad = (k - 1) // 2 * dilation
        self.norm1, self.conv1 = ChannelRMSNorm(c), nn.Conv1d(c, c, k, padding=pad, dilation=dilation)
        self.norm2, self.conv2 = ChannelRMSNorm(c), nn.Conv1d(c, c, k, padding=pad, dilation=dilation)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(norm_act(self.norm2, self.conv1(norm_act(self.norm1, x))))


class TowerHead(nn.Module):
    """A head for what is decided base by base from its neighbourhood (splice sites): a per-base linear readout of
    the decoder states plus a stack of residual dilated convolutions at single bases (``TOWERS[kind]``; "long"
    reaches about 5 kb to each side, as SpliceAI's 10k model). Unlike :class:`KronHead`, whose recurrent part gives
    one value to all bases of a step, every base here gets its own context. Its context is the stretch it is
    given, as a KronHead's: in training the supervised span, in a split forward each card's piece. The tower's
    output map starts at zero: at the start the head is its linear readout."""

    def __init__(self, c: int, t: int, kind: str = "long", width: int = 64) -> None:
        super().__init__()
        if kind not in TOWERS:
            raise ValueError(f"tower kind must be one of {sorted(TOWERS)}, got {kind!r}")
        self.n_out, self.kind = t, kind
        self.norm, self.local, self.down = ChannelRMSNorm(c), nn.Conv1d(c, t, 1), nn.Conv1d(c, width, 1)
        self.blocks = nn.ModuleList(TowerBlock(width, k, d) for k, d in TOWERS[kind])
        self.out = nn.Conv1d(width, t, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        h = self.down(z)
        for block in self.blocks:
            h = block(h)
        return self.local(z) + self.out(h)


def tower_reach(kind: str) -> int:
    """Bases to each side that a tower of ``kind`` reads (``KIND+``, a tower on top of a head, reads as far)."""
    return sum(2 * (k - 1) // 2 * d for k, d in TOWERS[kind.rstrip("+")])


def _with_tower_forward(self, x: torch.Tensor) -> torch.Tensor:
    return super(type(self), self).forward(x) + self.top(x)


_ON_TOP: dict = {}


def tower_on_top(head: nn.Module, c: int, kind: str, width: int) -> nn.Module:
    """``head`` with a tower added to its output (``xhead_towers`` kind ``short+`` / ``long+``): its own weights keep
    their names, so a trained head loads into it unchanged, and the tower's are under ``top.``. The tower's two
    output maps start at zero, so at the start the head gives exactly what it gave before."""
    base = type(head)
    if base not in _ON_TOP:
        _ON_TOP[base] = type(base.__name__ + "WithTower", (base,), {"forward": _with_tower_forward})
    head.__class__ = _ON_TOP[base]
    head.top = TowerHead(c, head.n_out if hasattr(head, "n_out") else head.fc2.out_channels, kind, width)
    nn.init.zeros_(head.top.local.weight)
    nn.init.zeros_(head.top.local.bias)
    return head


class KronGenome(nn.Module):
    """``[B, L]`` bases (L a multiple of ``2**n_down``) -> ``[B, L, 4]`` masked-base logits, the core states and, with
    ``n_tracks``, ``[B, L, n_tracks]`` track logits (else None).

    ``segments`` (``[B, L // 2**n_down]`` int, optional) gives each bin a segment id; the recurrence restarts at every
    change of id, so windows that span a gap are split into independent pieces. Default: one segment per row."""

    def __init__(self, config: KronGenomeConfig) -> None:
        super().__init__()
        self.config = c = config
        widths = [c.stem_channels + (c.d_model - c.stem_channels) * i // max(c.n_down, 1) for i in range(c.n_down + 1)]
        if c.arch == "v3":
            self._init_v3(c)
            return
        if c.arch not in ("v1", "v2", "v2l"):
            raise ValueError(f"unknown arch {c.arch!r} (v1, v2, v2l, v3)")
        light = c.arch == "v2l"
        if light and (c.chunk_ratio or c.local_width):
            raise ValueError("arch v2l does not support learned chunking (chunk_ratio) or the local track "
                             "(local_width); use arch v2 for those")
        if light and c.n_down < 2:
            raise ValueError("arch v2l needs n_down >= 2 (a pool after the stem plus at least one tower block)")
        v2 = c.arch in ("v2", "v2l")
        block = ConvBlock2 if v2 else ConvBlock
        if light:
            self._init_v2l_encoder(c)
        else:            # module order kept as before, so a seed builds the same v1/v2 weights as it always did
            self.stem = self._stem_conv(widths[0])
            self.down = nn.ModuleList(block(widths[i], widths[i + 1]) for i in range(c.n_down))
        self.core = nn.ModuleList(BiKronLSTMBlock(c.d_model, h, c.ff_units, c.dropout, i, head_dim=c.head_dim)
                                  for i, h in enumerate(core_heads(c)))
        self.core_norm = nn.RMSNorm(c.d_model, eps=1e-5)
        if c.decoder not in ("unet", "fuse"):
            raise ValueError("decoder is 'unet' or 'fuse'")
        fuse = c.decoder == "fuse"
        if fuse and (c.arch != "v2" or (c.inter_levels and c.inter_parallel) or c.bin_convs or c.chunk_ratio):
            raise ValueError("decoder 'fuse' needs arch v2 without inter_parallel, bin_convs or learned chunking "
                             "(inter_levels inside the tower are fine: the encoder's block stays, the decoder's "
                             "has no place and is not built)")
        self.fuse = BaseFusion(c.d_model, widths[0], 2 ** c.n_down) if fuse else None
        if light:
            self._init_v2l_decoder(c)
        elif not fuse:
            self.up = nn.ModuleList(block(widths[i + 1], widths[i]) for i in reversed(range(c.n_down)))
        if v2:   # NTv3's decoder: upsample, block, add a 1x1-projected skip times a learned scale, a second block
            if not light and not fuse:
                self.skip_proj = nn.ModuleList(nn.Conv1d(widths[i], widths[i], 1) for i in reversed(range(c.n_down)))
                self.skip_scale = nn.Parameter(torch.ones(c.n_down))
                self.up2 = nn.ModuleList(block(widths[i], widths[i]) for i in reversed(range(c.n_down)))
            hidden = c.head_hidden or 2 * widths[0]
            self.head = MLPHead(widths[0], hidden, 4)
            self.tracks = MLPHead(widths[0], hidden, c.n_tracks) if c.n_tracks else None
        else:
            self.head = nn.Conv1d(widths[0], 4, 1)
            self.tracks = nn.Conv1d(widths[0], c.n_tracks, 1) if c.n_tracks else None
        self.ntv3 = (MLPHead(widths[0], c.head_hidden or 2 * widths[0], c.n_ntv3) if v2
                     else nn.Conv1d(widths[0], c.n_ntv3, 1)) if c.n_ntv3 else None
        self.last_ntv3 = None
        # the codon head runs on the codons given for the next forward only (not saved): codon_at = (rows [N] long,
        # pos [N, 3] long, positions in the window); last_codon [N, dims], last_codon_ok [N] bool (False: a codon
        # whose bases fall in two pieces of a split window, not computed)
        levels = sorted(int(v) for v in c.inter_levels)
        if levels:
            if c.arch != "v2" or c.chunk_ratio:
                raise ValueError("inter_levels needs arch v2 without learned chunking")
            if levels[0] < 1 or levels[-1] >= c.n_down or len(set(levels)) != len(levels):
                raise ValueError(f"inter_levels are distinct pooling levels 1..{c.n_down - 1}, got {levels}")
            if any(c.local_span % 2 ** v for v in levels):
                raise ValueError("local_span (the restart span) must be a multiple of every inter level's step")
        self.inter = nn.ModuleDict({f"{side}{v}": InterKron(widths[v], c.inter_width, k * len(levels) + j)
                                    for k, side in enumerate(("enc",) if fuse else ("enc", "dec"))
                                    for j, v in enumerate(levels)})
        if c.bin_convs and (c.arch not in ("v2", "v2l") or c.chunk_ratio):
            raise ValueError("bin_convs needs arch v2 or v2l without learned chunking")
        self.bin_pre = nn.ModuleList(BinConv(c.d_model, d) for d in bin_dilations(c.bin_convs))
        self.bin_post = nn.ModuleList(BinConv(c.d_model, d) for d in bin_dilations(c.bin_convs))
        self.bin_skip = nn.Conv1d(c.d_model, c.d_model, 1) if c.bin_convs else None   # around the core, at bins
        if self.bin_skip is not None:
            nn.init.zeros_(self.bin_skip.weight)
            nn.init.zeros_(self.bin_skip.bias)
        self.codon_head = CodonHead(widths[0], c.head_hidden or 2 * widths[0], c.codon_dims) if c.codon_dims else None
        self.contact_head = (ContactHead(c.d_model, c.contact_width, c.contact_reach, c.contact_tracks)
                             if c.contact_tracks else None)
        self.contact_profile_head = (
            ContactProfileHead(c.d_model, c.contact_width, c.contact_reach, c.contact_tracks)
            if c.contact_tracks and c.contact_profile else None)
        if c.coarse_ratio and (c.chunk_ratio or c.arch == "v3" or not 0 < c.coarse_after <= c.n_layers):
            raise ValueError("coarse_ratio needs a plain core (no learned chunking) and 0 < coarse_after <= n_layers")
        self.coarse = (CoarseBlock(c.d_model, c.coarse_width, c.coarse_heads, c.coarse_kind, c.coarse_ratio, c.n_layers)
                       if c.coarse_ratio else None)
        apply_slow_heads(self)
        self.codon_at: tuple[torch.Tensor, torch.Tensor] | None = None
        self.last_codon = self.last_codon_ok = None
        self._init_xheads(c, widths[0])
        self.context = nn.Embedding(c.n_contexts, c.d_model) if c.n_contexts else None
        if c.context_layers:
            if not c.n_contexts or c.chunk_ratio or any(not 0 <= int(i) < c.n_layers for i in c.context_layers):
                raise ValueError("context_layers needs n_contexts, no chunk_ratio, and layers of the core")
            self.context_deep = nn.ModuleDict({str(int(i)): nn.Linear(c.d_model, c.d_model, bias=False)
                                               for i in c.context_layers})
            for m_ in self.context_deep.values():
                nn.init.zeros_(m_.weight)
        self.jepa_pred = make_jepa_predictor(c)
        self.jepa_tracks = make_jepa_track_readout(c)
        self.jepa_hidden, self.jepa_decode_pred = None, False
        self.jepa_decode_eval = False       # the guard's head score: decode the predictor's states in inference too
        self.last_jepa = self.last_jepa_tracks = None
        if c.n_epigenomes:
            hid = 256
            self.epi_in = nn.Sequential(nn.RMSNorm(c.d_model, eps=1e-5), nn.Linear(c.d_model, hid))
            self.epi_film = nn.Embedding(c.n_epigenomes, 2 * hid)     # per epigenome: scale and shift
            nn.init.zeros_(self.epi_film.weight)
            self.epi_out = nn.Linear(hid, 1)
        self.last_epi = None
        if c.chunk_ratio:
            if c.jepa:
                raise ValueError("learned chunking does not combine with jepa yet")
            self.route_q = nn.Linear(c.d_model, c.d_model, bias=False)
            self.route_k = nn.Linear(c.d_model, c.d_model, bias=False)
            if c.chunk_length_feature:
                self.chunk_len = nn.Linear(1, c.d_model)
                nn.init.zeros_(self.chunk_len.weight)
                nn.init.zeros_(self.chunk_len.bias)
        self.last_ratio_loss = None
        self.checkpoint_core = False
        if c.local_width:                 # local track: 1-bp recurrence, fused gated into the decoder's finest level
            self.local_in = nn.Conv1d(widths[0], c.local_width, 1)
            heads = max(1, c.local_width // 32)
            self.local_core = nn.ModuleList(BiKronLSTMBlock(c.local_width, heads, 2 * c.local_width, c.dropout, i)
                                            for i in range(c.local_layers))
            self.local_out = nn.Conv1d(c.local_width, widths[0], 1)
            self.local_gate = nn.Parameter(torch.zeros(1))      # recompute each core layer in backward (memory for longer windows)
        self.last_chunks = None
        if self.context is not None:
            nn.init.zeros_(self.context.weight)              # a new context starts as the nuclear model

    def _init_xheads(self, c: KronGenomeConfig, width: int) -> None:
        """The further per-base heads of ``config.xheads``. ``x_active`` (not saved) names the heads the next forward
        runs: None runs all, a set only those, so a head registered ahead of its data costs no forward."""
        rows = [(str(h[0]), int(h[1]), int(h[2]) if len(h) > 2 else 1) for h in c.xheads]
        names = [n for n, _, _ in rows]
        if len(set(names)) != len(names) or any(not n.isidentifier() for n in names):
            raise ValueError(f"xheads need distinct identifier names, got {names}")
        if c.xheads and (c.arch not in ("v2", "v2l") or c.chunk_ratio):      # a local track is fine: it is added to the
            raise ValueError("xheads need arch v2 or v2l without learned chunking")   # decoder's output the heads read
        for n, _, b in rows:
            if b < 1 or b & (b - 1) or b > MAX_HEAD_BIN:      # wider than the core's step is fine (grid_of): a core
                raise ValueError(f"xhead {n}: bin {b} must be a power of two up to {MAX_HEAD_BIN}")   # at 32 bp, tracks at 128
        if c.xhead_kind == "mlp":
            hidden = c.xhead_hidden or c.head_hidden or 2 * width
            self.xheads = nn.ModuleDict({n: MLPHead(width, hidden, k) for n, k, _ in rows})
        elif c.xhead_kind == "kron":
            kb = c.xhead_bin
            if kb < 1 or kb & (kb - 1) or c.xhead_layers < 1 or c.xhead_width % 4 or not 64 <= c.xhead_width <= 1024:
                raise ValueError(f"kron xheads: step {kb} must be a power of two, layers {c.xhead_layers} at least 1, "
                                 f"width {c.xhead_width} a multiple of 4 in [64, 1024] (4 KronLSTM heads of 16-256)")
            # a binned head reads bin means; its KronLSTM steps over xhead_bin bases, or one bin when the bin is wider
            step = {n: max(1, kb // b) for n, _, b in rows}
            for n, _, b in rows:                      # a span is a multiple of grid_of: whole steps in every bin
                if b * step[n] > max(2 ** c.n_down, b):
                    raise ValueError(f"xhead {n}: bin {b} x KronLSTM step {step[n]} exceeds {2 ** c.n_down} bases")
            self.xheads = nn.ModuleDict({n: KronHead(width, k, step[n], c.xhead_width, c.xhead_layers)
                                         for n, k, _ in rows})
        else:
            raise ValueError(f"xhead_kind must be mlp or kron, got {c.xhead_kind!r}")
        self.xhead_bin = {n: b for n, _, b in rows}
        for t in c.xhead_towers:                      # these heads are towers, whatever the run's kind
            n, kind, w = str(t[0]), str(t[1]), int(t[2]) if len(t) > 2 else 64
            if n not in self.xheads or self.xhead_bin[n] != 1:
                raise ValueError(f"xhead_towers {t}: name a per-base head of xheads {names}")
            if kind.endswith("+"):                    # on top of the run's own head, which keeps its weights' names
                tower_on_top(self.xheads[n], width, kind[:-1], w)
            else:
                self.xheads[n] = TowerHead(width, dict((r[0], r[1]) for r in rows)[n], kind, w)
        hints = {str(h[0]): int(h[1]) for h in c.xhead_hints}
        if set(hints) - set(names) or any(k < 1 for k in hints.values()):
            raise ValueError(f"xhead_hints {c.xhead_hints} must name heads of xheads {names}, with channels >= 1")
        # no bias: an all-zero hint is the same as no hint; 7 bases wide so a head sees where a hinted exon ends
        self.xhint = nn.ModuleDict({n: nn.Conv1d(k, width, 7, padding=3, bias=False) for n, k in hints.items()})
        for m in self.xhint.values():
            nn.init.zeros_(m.weight)
        self.xread_src = {}                           # reader head -> its sources; the reader's network is the
                                                      # head's own part ``reader`` (xheads.NAME.reader.*), so the
                                                      # head's rate, stage and replicas are the reader's too
        outs_ = {n: k for n, k, _ in rows}
        for r in c.xhead_reads:
            n, srcs, hid = str(r[0]), [str(s) for s in r[1]], int(r[2])
            if n not in outs_ or set(srcs) - set(names) or n in srcs or n in self.xread_src or hid < 1:
                raise ValueError(f"xhead_reads {r}: name a head of xheads once, its sources other heads of {names}, "
                                 "and a hidden width")
            if any(self.xhead_bin[s] != self.xhead_bin[n] for s in srcs) or any(s in self.xread_src for s in srcs):
                raise ValueError(f"xhead_reads {r}: a source has the reader's bin ({self.xhead_bin[n]}) and reads "
                                 "no other head itself")
            self.xheads[n].add_module("reader", HeadReader(width, sum(outs_[s] for s in srcs), hid, outs_[n]))
            self.xread_src[n] = srcs
        self.xpre = set()                             # the binned heads with a BinPre, their part ``pre``
        for r in c.xhead_pres:
            n, w = str(r[0]), int(r[1])
            if n not in outs_ or n in self.xpre or self.xhead_bin[n] < 2 or not 16 <= w <= 1024:
                raise ValueError(f"xhead_pres {r}: name a binned head of xheads {names} once, with a width in "
                                 "[16, 1024]")
            self.xheads[n].add_module("pre", BinPre(width, w, self.xhead_bin[n], outs_[n]))
            self.xpre.add(n)
        if set(self.xread_src) & {s for v in self.xread_src.values() for s in v}:
            raise ValueError(f"xhead_reads {c.xhead_reads}: a source reads no other head itself")
        core_names = [str(n) for n in c.xheads_core]
        if set(core_names) - set(names):
            raise ValueError(f"xheads_core {core_names} must name heads of xheads {names}")
        if core_names and (c.decoder != "unet" or c.arch not in ("v2", "v2l") or c.chunk_ratio):
            raise ValueError("xheads_core needs arch v2 or v2l with decoder 'unet' and no learned chunking (with "
                             "decoder 'fuse' every head reads the core already)")
        self.xfuse = BaseFusion(c.d_model, width, 2 ** c.n_down) if core_names else None
        self.xhead_core = set(core_names)
        self.xhint_skip = nn.ModuleDict()
        if c.xhead_hint_skip > 0:
            outs = {n: k for n, k, _ in rows}
            for n, k in hints.items():
                if k != outs[n] + 1:
                    raise ValueError(f"xhead_hint_skip: the hint of {n} has {k} channels, need its {outs[n]} outputs "
                                     f"plus one")
                m = nn.Conv1d(k, outs[n], 1, bias=False)
                with torch.no_grad():
                    m.weight.zero_()
                    m.weight[:, :outs[n], 0] = torch.eye(outs[n]) * float(c.xhead_hint_skip)
                self.xhint_skip[n] = m
        # the hints of the next forward (not saved): {head: [B, channels, L] float over the whole window}, or None
        self.x_hint: dict[str, torch.Tensor] | None = None
        self._hint_made: dict = {}                    # head -> (the hint tensor, its mapped states), per forward
        self.x_active: set[str] | None = None
        self.checkpoint_xheads = False                # recompute each head's inside in backward (not saved)
        self.last_layers: list[torch.Tensor] | None = None    # xhead_mix: run_core's states after each layer but
        if c.xhead_mix:                                         # the last, normalised (not saved)
            if not names:
                raise ValueError("xhead_mix needs further heads (xheads)")
            apart = [n for n in names if n not in self.xhead_core]
            if c.decoder != "fuse" and apart:
                raise ValueError(
                    f"xhead_mix: heads {apart} read the convolutional decoder's output, which all heads share, so a "
                    "mix of core layers per head would need one pass of the decoder per head; this is not built. "
                    "Let every head read the core directly: name all of them in xheads_core (genome-train "
                    "--xhead-core), or use decoder 'fuse'")
            for n in names:                               # one scalar per core layer, the last layer's alone at start
                w = torch.zeros(len(self.core))
                w[-1] = 1.0
                self.xheads[n].register_parameter("mix", nn.Parameter(w))
        # where the per-base MLP heads run (not saved): [B, L] bool masks of the window, or None for every base. The
        # masked-base head needs its outputs only at masked bases, the NTv3 head only where a track is supervised;
        # elsewhere the outputs are zero and must not enter a loss (MLPHead.at)
        self.head_at: torch.Tensor | None = None
        self.ntv3_at: torch.Tensor | None = None
        self.x_span: tuple[int, int] | None = None    # window bases the heads run on (not saved; a multiple of
        self.last_x: dict[str, torch.Tensor] = {}     # 2**n_down at both ends); last_x_at: the bases last_x covers
        self.last_x_at: tuple[int, int] = (0, 0)
        if c.stem_memory:                             # built last: a seed draws every other weight as without it
            self.stem_mem = stem_memory(c.stem_memory, self.stem.out_channels, c.stem_memory_k)

    def core_features(self, core_bins: torch.Tensor, stem: torch.Tensor, fuse: nn.Module | None = None
                      ) -> torch.Tensor | None:
        """What the heads of ``xheads_core`` read: ``xfuse`` of core states ``[B, d_model, bins]`` and the stem's
        1-bp features of the same bases (the encoder's finest skip); None for a model without such heads, or when
        none of them is active. ``fuse``: a split replica's copy."""
        if self.xfuse is None or (self.x_active is not None and not (self.xhead_core & set(self.x_active))):
            return None
        if self.config.xhead_mix:                         # each head fuses its own mix (run_xheads)
            return None
        return (self.xfuse if fuse is None else fuse)(core_bins, stem)

    def run_xheads(self, x: torch.Tensor, heads: nn.ModuleDict | None = None, at: int = 0,
                   rows: slice | None = None, x_core: torch.Tensor | None = None,
                   layers: list[torch.Tensor] | None = None, stem: torch.Tensor | None = None,
                   fuse: nn.Module | None = None) -> tuple[dict[str, torch.Tensor], tuple[int, int]]:
        """The active further heads on decoder states ``x`` [B, C, L] that cover window bases ``at:at + L`` (``at``
        and ``L`` multiples of 2**n_down, as windows and split pieces are). Returns ``({name: [B, n / bin,
        outputs]}, (lo, hi))``: the heads run on bases ``lo:hi`` only, the part of ``x`` inside ``x_span`` (all of
        it when ``x_span`` is None), since a head is per position (or per bin) and costs memory at every base it
        runs on, while training supervises only part of a window. A binned head reads the mean state of each bin.
        ``heads``: a split replica's copies; ``rows``: the batch rows ``x`` holds (a split by rows), for the hints.
        ``x_core``: :meth:`core_features` over the same bases as ``x``, read by the heads of ``xheads_core`` in
        place of ``x``; an active head of those without it is an error (a forward path that does not give it).

        With ``xhead_mix`` a head reads neither: its input is the fused layer (``fuse``: a split replica's copy;
        default this model's ``fuse``, or ``xfuse``) of its own mix of ``layers`` (:meth:`mix_layers`: the states
        after each core layer, [B, d_model, cells] over the same bases as ``x``) and ``stem`` (the encoder's
        finest skip over the same bases), ``sum_l mix[l] * layers[l]`` with the head's parameter ``mix`` (0 for
        every layer and 1 for the last at the start: the last layer's states, exactly). The mix and the fused
        layer run on the cells of the span only, once per active head, and with ``checkpoint_xheads`` inside the
        head's recomputed part, so one head's single-base features exist at a time."""
        lo, hi = at, at + x.shape[-1]
        mixed = bool(getattr(self.config, "xhead_mix", False))
        at0 = at
        if self.x_span is not None:
            lo, hi = max(lo, int(self.x_span[0])), min(hi, int(self.x_span[1]))
            hi = max(hi, lo)
            x = x[..., lo - at:hi - at]
            x_core = None if x_core is None else x_core[..., lo - at:hi - at]
        out, pooled = {}, {1: x}
        pooled_core = {1: x_core}
        active = None if self.x_active is None else set(self.x_active)
        readers = [n for n in self.xread_src if active is None or n in active]
        if active is not None:                            # a reader's sources run with it, and are not returned
            active = active.union(*(self.xread_src[n] for n in readers))
        xins = {}
        for n, h in (self.xheads if heads is None else heads).items():
            if active is not None and n not in active:
                continue
            b = self.xhead_bin[n]
            if hi == lo:                                  # nothing of the span in this stretch
                out[n] = x.new_zeros(x.shape[0], 0, h.n_out if isinstance(h, (KronHead, TowerHead)) else h.fc2.out_channels)
                continue
            if (lo % b) or ((hi - lo) % b):               # a cut bin would be averaged over fewer bases, or dropped
                raise ValueError(f"xhead {n}: bases {lo}:{hi} are not whole bins of {b} (windows, split pieces and "
                                 f"spans must be multiples of {grid_of(self.config)})")
            if mixed:
                if layers is None or stem is None:
                    raise ValueError(f"xhead {n} reads a mix of the core's layers (xhead_mix), which this forward "
                                     "path does not give it: use forward, forward_split or evalkit.decode_span")
                xin = None                                # made per head, below
            elif n in self.xhead_core:
                if x_core is None:
                    raise ValueError(f"xhead {n} reads the core (xheads_core), which this forward path does not "
                                     "give it: use forward, forward_split or evalkit.decode_span")
                if b not in pooled_core:
                    pooled_core[b] = F.avg_pool1d(x_core, b)
                xin = pooled_core[b]
            else:
                if b not in pooled:
                    pooled[b] = F.avg_pool1d(x, b)
                xin = pooled[b]
            if n in self.xread_src and not mixed:
                xins[n] = xin
            hint = (self.x_hint or {}).get(n) if n in self.xhint else None
            if hint is not None:
                if hint.shape[1] != self.xhint[n].in_channels or hint.shape[-1] < hi:
                    raise ValueError(f"xhead {n}: the hint is {tuple(hint.shape)}, need [B, "
                                     f"{self.xhint[n].in_channels}, at least {hi}] over the window's bases")
                # the map runs at single bases over the whole window (so a span's edge sees the hint beyond it),
                # then is cut to the head's bases and averaged like the states. It is not replicated in a split
                # forward: it runs once on its own card (kept for the pieces of this forward) and each piece's
                # cut moves to the piece's card, the gradient with it
                kept = self._hint_made.get(n) if heads is not None else None      # forward_split empties it first
                if kept is None or kept[0] is not hint:
                    w = self.xhint[n].weight
                    kept = (hint, self.xhint[n](hint.to(device=w.device, dtype=w.dtype)))
                    if heads is not None:
                        self._hint_made[n] = kept
                add = (kept[1] if rows is None else kept[1][rows])[..., lo:hi].to(device=x.device, dtype=x.dtype)
                if not mixed:
                    xin = xin + (add if b == 1 else F.avg_pool1d(add, b))
            if mixed:
                step = 2 ** self.config.n_down            # the layers' cells that hold bases lo:hi, and their bases
                c_lo, c_hi = (lo - at0) // step, -(-(hi - at0) // step)
                fusion = fuse if fuse is not None else (self.fuse if getattr(self, "fuse", None) is not None
                                                        else self.xfuse)
                unit = self._mix_unit(n, h, b, fusion, lo - at0 - c_lo * step, hi - lo)
                args = (h.mix, stem[..., c_lo * step:c_hi * step], add if hint is not None else None,
                        *(t[..., c_lo:c_hi] for t in layers))
                got = (torch.utils.checkpoint.checkpoint(unit, *args, use_reentrant=False)
                       if self.checkpoint_xheads and torch.is_grad_enabled() else unit(*args))
                if n in self.xread_src:
                    got, xins[n] = got
                out[n] = got.transpose(1, 2)
            elif self.checkpoint_xheads and torch.is_grad_enabled():    # keep the input and output, recompute inside
                out[n] = torch.utils.checkpoint.checkpoint(h, xin, use_reentrant=False).transpose(1, 2)
            else:
                out[n] = h(xin).transpose(1, 2)
            if n in self.xpre and not mixed:              # single bases before the averaging (BinPre), hint and all
                base = pooled_core[1] if n in self.xhead_core else x
                if hint is not None:
                    base = base + add
                out[n] = out[n] + (torch.utils.checkpoint.checkpoint(h.pre, base, use_reentrant=False)
                                   if self.checkpoint_xheads and torch.is_grad_enabled() else h.pre(base)).transpose(1, 2)
            if hint is not None and n in self.xhint_skip:
                # the hint straight to the outputs (xhead_hint_skip), cut and averaged like the states
                # (its weight is this model's own in a split forward too: a copy on the piece's card, the gradient
                # flowing back)
                w = self.xhint_skip[n].weight.to(device=x.device, dtype=x.dtype)
                cut = (hint if rows is None else hint[rows])[..., lo:hi].to(device=x.device, dtype=x.dtype)
                out[n] = out[n] + F.conv1d(cut if b == 1 else F.avg_pool1d(cut, b), w).transpose(1, 2)
        for n in readers:                                 # after every head: the sources' outputs are all there
            if n in xins:
                src = [out[s].transpose(1, 2) for s in self.xread_src[n]]
                reader = (self.xheads if heads is None else heads)[n].reader
                out[n] = out[n] + reader(xins[n], torch.cat(src, 1) if src else None).transpose(1, 2)
        if self.x_active is not None:
            out = {n: v for n, v in out.items() if n in self.x_active}
        return out, (lo, hi)

    def _mix_unit(self, n: str, h: nn.Module, b: int, fusion: nn.Module, skip: int, length: int):
        """``xhead_mix``: head ``n`` from its mix weights, the stem's features, its hint states (or None) and the
        layers' cells: the mix, the fused layer, the cut to the head's bases (``skip`` bases into the first cell,
        ``length`` of them), the bin means, the head and its ``pre`` part; with the head's input before the hint
        when another part of it reads that (``xhead_reads``). One function, so that ``checkpoint_xheads`` keeps
        its arguments and its output only."""
        def unit(w, stem, add, *layers):
            cells = layers[0] * w[0]
            for i in range(1, len(layers)):
                cells = cells + layers[i] * w[i]
            f1 = fusion(cells, stem)[..., skip:skip + length]
            xin = f1 if b == 1 else F.avg_pool1d(f1, b)
            y = h(xin if add is None else xin + (add if b == 1 else F.avg_pool1d(add, b)))
            if n in self.xpre:
                y = y + h.pre(f1 if add is None else f1 + add)
            return (y, xin) if n in self.xread_src else y
        return unit

    def mix_layers(self, core_dec: torch.Tensor) -> list[torch.Tensor] | None:
        """``xhead_mix``: the states after every core layer, ``[B, d_model, bins]`` each, for :meth:`run_xheads`:
        what the last :meth:`run_core` kept (each layer's states through the core's final norm, as the last
        layer's are) and ``core_dec`` ``[B, d_model, bins]``, the last layer's states as the decoder reads them,
        from that same pass. None for a model without the mix."""
        if not getattr(self.config, "xhead_mix", False):
            return None
        b, _, bins = core_dec.shape
        kept = self.last_layers
        if kept is None or len(kept) != len(self.core) - 1 or any(t.shape[1] != b * bins for t in kept):
            raise ValueError("xhead_mix: the layer states kept by run_core are not those of these core states "
                             "(run_core must be the last core pass before the heads)")
        return [t.reshape(b, bins, -1).transpose(1, 2) for t in kept] + [core_dec]

    def mix_weights(self) -> dict[str, list[float]]:
        """``xhead_mix``: each head's mix weights, first core layer to last ({} without the mix)."""
        return {n: [float(v) for v in h.mix.detach().float().cpu()] for n, h in self.xheads.items()
                if getattr(h, "mix", None) is not None}

    def _stem_conv(self, width: int) -> nn.Conv1d:
        """The k=15 stem over the 6 base channels plus ``n_in_extra`` reserved ones. The base part is drawn exactly as
        before (same shapes, same random numbers); the reserved input channels' weights are appended as zeros without
        touching the random stream, so a seed builds the same model whatever ``n_in_extra`` is."""
        stem = nn.Conv1d(N_IN, width, 15, padding=7)
        extra = self.config.n_in_extra
        if extra:
            w = stem.weight.detach()
            stem.weight = nn.Parameter(torch.cat([w, w.new_zeros(w.shape[0], extra, w.shape[2])], 1))
            stem.in_channels = N_IN + extra
        return stem

    def _stem_in(self, seq: torch.Tensor, extra: torch.Tensor | None) -> torch.Tensor:
        """:meth:`_stem_conv_in`, plus the stem memory where the model has one."""
        x = self._stem_conv_in(seq, extra)
        mem = getattr(self, "stem_mem", None)
        return x if mem is None else mem(x, seq)

    def _stem_conv_in(self, seq: torch.Tensor, extra: torch.Tensor | None) -> torch.Tensor:
        """The stem applied to bases (integer codes or float channel weights) and the optional reserved channels
        ``extra`` ``[B, n_in_extra, L]``. Without ``extra`` only the base columns of the weight are used, which is
        the same convolution as a model built without reserved channels (bit for bit), not a sum with zeros."""
        x = base_channels(seq)
        n_extra = self.config.n_in_extra
        if extra is None:
            if not n_extra:
                return self.stem(x)
            return F.conv1d(x, self.stem.weight[:, :N_IN].contiguous(), self.stem.bias, padding=self.stem.padding)
        if not n_extra:
            raise ValueError("extra input channels given, but the model has n_in_extra = 0")
        if extra.dim() != 3 or extra.shape[1] != n_extra or extra.shape[0] != x.shape[0] or extra.shape[2] != x.shape[2]:
            raise ValueError(f"extra must be [B, {n_extra}, L] = {(x.shape[0], n_extra, x.shape[2])}, "
                             f"got {tuple(extra.shape)}")
        return self.stem(torch.cat([x, extra.to(x.dtype)], 1))

    def _v2l_widths(self, c) -> list[int]:
        """v2l width at 2**i bp for i = 0..n_down: the stem's width at 1 and 2 bp, then KronGenome's linear
        schedule from stem_channels to d_model spread over the n_down - 1 tower blocks."""
        n = c.n_down - 1
        return [c.stem_channels] + [c.stem_channels + (c.d_model - c.stem_channels) * j // n for j in range(n + 1)]

    def _init_v2l_encoder(self, c) -> None:
        """v2l, following NTv3's Methods 4.1.1 with KronGenome's per-position norm and widths: a k=15 stem plus one
        residual pre-norm k=5 conv at single bases, a max-pool right after it, then n_down - 1 two-conv residual
        blocks (ConvBlock2), each followed by a max-pool. The core still sees 2**n_down-bp bins; skips are at 1, 2,
        ..., 2**(n_down - 1) bp, as in v1/v2."""
        r = self._v2l_widths(c)
        self.stem = self._stem_conv(r[0])
        self.stem_res = ResConv(r[0], r[0])
        self.down = nn.ModuleList(ConvBlock2(r[j], r[j + 1]) for j in range(1, c.n_down))

    def _init_v2l_decoder(self, c) -> None:
        """v2l decoder, one level per halving, coarsest first: ResConv at the coarse resolution (to the finer level's
        width), nearest-neighbour upsampling, times a learned scalar (initialised to one), plus the 1x1-projected
        skip, then a ResConv at the fine resolution."""
        r = self._v2l_widths(c)
        self.up = nn.ModuleList(ResConv(r[i + 1], r[i]) for i in reversed(range(c.n_down)))
        self.skip_proj = nn.ModuleList(nn.Conv1d(r[i], r[i], 1) for i in reversed(range(c.n_down)))
        self.skip_scale = nn.Parameter(torch.ones(c.n_down))
        self.up2 = nn.ModuleList(ResConv(r[i], r[i]) for i in reversed(range(c.n_down)))

    def _init_v3(self, c) -> None:
        """v3, no conv tower and no fixed bins: one-hot -> a k=15 embedding -> a light 1-bp KronLSTM (the local
        track, state restarting every ``local_span`` bases) -> an H-Net router on its states picks chunk starts at
        single-base resolution (~1 in ``chunk_ratio``) -> the full core over the chunks -> every base takes its chunk's
        state (straight-through), fused with its local state -> per-base MLP heads."""
        if not (c.local_width and c.chunk_ratio):
            raise ValueError("arch v3 needs local_width and chunk_ratio")
        w = c.local_width
        self.stem = self._stem_conv(w)
        heads = max(1, w // 32)
        self.local_core = nn.ModuleList(BiKronLSTMBlock(w, heads, 2 * w, c.dropout, i) for i in range(c.local_layers))
        self.to_core = nn.Linear(w, c.d_model)
        self.route_q = nn.Linear(c.d_model, c.d_model, bias=False)
        self.route_k = nn.Linear(c.d_model, c.d_model, bias=False)
        nn.init.eye_(self.route_q.weight)          # start from "neighbours alike, few boundaries": at 1 bp a random
        nn.init.eye_(self.route_k.weight)          # router would cut every 2nd base and swamp the core
        self.chunk_len = nn.Linear(1, c.d_model) if c.chunk_length_feature else None
        if self.chunk_len is not None:
            nn.init.zeros_(self.chunk_len.weight); nn.init.zeros_(self.chunk_len.bias)
        self.core = nn.ModuleList(BiKronLSTMBlock(c.d_model, c.n_heads, c.ff_units, c.dropout, i)
                                  for i in range(c.n_layers))
        self.core_norm = nn.RMSNorm(c.d_model, eps=1e-5)
        self.from_core = nn.Linear(c.d_model, w)
        self.fuse_norm = ChannelRMSNorm(w)
        hidden = c.head_hidden or 2 * w
        self.head = MLPHead(w, hidden, 4)
        self.tracks = MLPHead(w, hidden, c.n_tracks) if c.n_tracks else None
        self.ntv3 = MLPHead(w, hidden, c.n_ntv3) if c.n_ntv3 else None
        self.last_ntv3 = None
        self._init_xheads(c, w)
        self.context = nn.Embedding(c.n_contexts, c.d_model) if c.n_contexts else None
        if self.context is not None:
            nn.init.zeros_(self.context.weight)
        self.jepa_pred = make_jepa_predictor(c)
        self.jepa_tracks = make_jepa_track_readout(c)
        self.jepa_hidden, self.jepa_decode_pred = None, False
        self.jepa_decode_eval = False       # the guard's head score: decode the predictor's states in inference too
        self.last_jepa = self.last_jepa_tracks = self.last_epi = self.last_ratio_loss = self.last_chunks = None
        self.checkpoint_core = False
        if c.n_epigenomes:
            hid = 256
            self.epi_in = nn.Sequential(nn.RMSNorm(c.d_model, eps=1e-5), nn.Linear(c.d_model, hid))
            self.epi_film = nn.Embedding(c.n_epigenomes, 2 * hid)
            nn.init.zeros_(self.epi_film.weight)
            self.epi_out = nn.Linear(hid, 1)

    def _forward_v3(self, seq, segments, context, extra=None):
        c = self.config
        b, length = seq.shape[0], seq.shape[-1]
        dev = seq.device
        if segments is None:
            segments = torch.zeros(b, length, dtype=torch.long, device=dev)
        segments = segments + torch.arange(b, device=dev).unsqueeze(1) * (segments.max() + 1)
        x = self._stem_in(seq, extra).transpose(1, 2).reshape(1, b * length, -1)       # [1, B*L, w]
        flat_seg = segments.reshape(-1)
        pos = torch.arange(b * length, device=dev)
        cut = (torch.diff(flat_seg, prepend=flat_seg[:1] - 1) != 0) | (pos % length % c.local_span == 0)
        cu_l = torch.cat([torch.nonzero(cut).squeeze(1), torch.tensor([b * length], device=dev)]).to(torch.int32)
        ck = self.checkpoint_core and torch.is_grad_enabled()
        for layer in self.local_core:
            x = torch.utils.checkpoint.checkpoint(layer, x, cu_l, use_reentrant=False) if ck else layer(x, cu_l)
        local = x.reshape(b, length, -1)                                                # [B, L, w]
        h = self.to_core(local)
        if self.context is not None:
            h = h + self.context_rows(context, b, dev).unsqueeze(1).to(h.dtype)
        q, k = self.route_q(h), self.route_k(h)
        cos = F.cosine_similarity(q[:, 1:], k[:, :-1], dim=-1)
        p = torch.cat([torch.ones(b, 1, device=dev, dtype=cos.dtype), 0.5 * (1 - cos)], 1).float().clamp(0, 1)
        seg_start = torch.diff(segments, dim=1, prepend=segments[:, :1] - 1) != 0
        bound = (p >= 0.5) | seg_start
        flat_b = bound.reshape(-1)
        chunk_id = torch.cumsum(flat_b.long(), 0) - 1
        chunks = h.reshape(b * length, -1)[flat_b]
        seg_c = flat_seg[flat_b]
        starts = torch.nonzero(torch.diff(seg_c, prepend=seg_c[:1] - 1)).squeeze(1)
        cu = torch.cat([starts, torch.tensor([seg_c.numel()], device=dev)]).to(torch.int32)
        if self.chunk_len is not None:
            lengths = torch.bincount(chunk_id, minlength=chunks.shape[0]).float()
            chunks = chunks + self.chunk_len(torch.log(lengths).unsqueeze(-1)).to(chunks.dtype)
        core_c = self.run_core(chunks.unsqueeze(0), cu, checkpoint=ck)[0]
        up = core_c[chunk_id].reshape(b, length, -1)
        conf = torch.where(bound, p, 1 - p)
        up = up * (conf + (1 - conf).detach()).unsqueeze(-1).to(up.dtype)
        if self.training:
            ratio = c.chunk_ratio
            f, gm = flat_b.float().mean(), p.mean()
            self.last_ratio_loss = ratio / (ratio - 1) * ((ratio - 1) * f * gm + (1 - f) * (1 - gm))
        self.last_chunks = float(flat_b.float().mean())
        # JEPA in v3: predict the EMA target's per-base chunk states (comparable per base, whatever the chunking)
        self.last_jepa = self.jepa_pred(up) if self.jepa_pred is not None and self.training else None
        if c.n_epigenomes:                      # cell types per 128-bp bin: the chunk states pooled over each bin
            self.last_epi = self.epigenome_logits(up.reshape(b, length // 128, 128, -1).mean(2))
        fused = self.fuse_norm((local + self.from_core(up)).transpose(1, 2))           # [B, w, L]
        tracks = self.tracks(fused).transpose(1, 2) if self.tracks is not None else None
        self.last_ntv3 = self.ntv3(fused).transpose(1, 2) if self.ntv3 is not None else None
        return self.head(fused).transpose(1, 2), up, tracks

    def context_rows(self, context: torch.Tensor | None, b: int, device) -> torch.Tensor:
        """``[B, d_model]`` context vectors: ``context`` ``[B]`` ids (none = nuclear, 0), or ``[B, K]`` ids whose rows
        are summed, ids < 0 ignored (e.g. species and assembly at once; see ``CONTEXT_RANGES``)."""
        if context is None:
            return self.context(torch.zeros(b, dtype=torch.long, device=device))
        ctx = context.long()
        if ctx.dim() == 1:
            return self.context(ctx)
        if ctx.dim() != 2:
            raise ValueError(f"context must be [B] or [B, K] ids, got {tuple(ctx.shape)}")
        rows = self.context(ctx.clamp_min(0)) * (ctx >= 0).unsqueeze(-1).to(self.context.weight.dtype)
        return rows.sum(1)

    def forward(self, seq: torch.Tensor, segments: torch.Tensor | None = None, context: torch.Tensor | None = None,
                extra: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``seq``: integer base codes ``[B, L]`` or float channel weights ``[B, 6, L]`` (see :func:`base_channels`);
        ``context``: ``[B]`` or ``[B, K]`` ids (see ``CONTEXT_RANGES``); ``extra``: ``[B, n_in_extra, L]`` reserved
        input channels (none = zeros)."""
        c = self.config
        head_at, ntv3_at = self.take_base_masks(seq)
        codon_at, self.codon_at = getattr(self, "codon_at", None), None
        self.last_codon = self.last_codon_ok = None
        if c.arch == "v3":
            return self._forward_v3(seq, segments, context, extra)
        b, length = seq.shape[0], seq.shape[-1]
        if length % (2 ** c.n_down):
            raise ValueError(f"length {length} is not a multiple of {2 ** c.n_down}")
        x, skips = self.encode(seq, extra)
        h = x.transpose(1, 2)                                       # [B, bins, d_model]
        ctx = None
        if self.context is not None:                                # context: [B]; none given = nuclear (0)
            ctx = self.context_rows(context, b, seq.device)
            h = h + ctx.unsqueeze(1).to(h.dtype)
        bins = h.shape[1]
        if self.config.chunk_ratio:
            return self._forward_chunked(h, skips, segments)
        if segments is None:
            segments = torch.arange(b, device=seq.device).unsqueeze(1).expand(b, bins)
        else:
            segments = segments + torch.arange(b, device=seq.device).unsqueeze(1) * (segments.max() + 1)
        flat = segments.reshape(-1)
        starts = torch.nonzero(torch.diff(flat, prepend=flat[:1] - 1)).squeeze(1)
        cu = torch.cat([starts, torch.tensor([flat.numel()], device=seq.device)]).to(torch.int32)
        core = self.run_core(h.reshape(1, b * bins, -1), cu, rows=b, ctx=ctx,
                             checkpoint=self.checkpoint_core and torch.is_grad_enabled()).reshape(b, bins, -1)
        # inside forward, so data-parallel training syncs the predictor's gradients
        self.last_jepa = (self.predict_jepa(core, cu) if self.jepa_pred is not None
                          and (self.training or self.jepa_decode_eval) else None)
        self.last_epi = self.epigenome_logits(core) if self.config.n_epigenomes else None
        core_dec = self.core_to_decode(core).transpose(1, 2)
        x = self.add_local(self.decode(core_dec, skips), skips)
        tracks = self.tracks(x).transpose(1, 2) if self.tracks is not None else None   # [B, L, n_tracks]
        self.last_ntv3 = self._base_head(self.ntv3, x, ntv3_at) if self.ntv3 is not None else None
        self.last_x, self.last_x_at = self.run_xheads(x, x_core=self.core_features(core_dec, skips[0]),
                                                      layers=self.mix_layers(core_dec), stem=skips[0])
        if codon_at is not None and getattr(self, "codon_head", None) is not None:
            rows_c, pos_c = (t.to(x.device) for t in codon_at)
            self.last_codon = self.codon_head(x, rows_c, pos_c)
            self.last_codon_ok = torch.ones(rows_c.shape[0], dtype=torch.bool, device=x.device)
        return self._base_head(self.head, x, head_at), core, tracks

    def take_base_masks(self, seq: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """``head_at`` and ``ntv3_at`` for the forward that starts now, and both attributes cleared: a mask holds
        for the one forward after it was set, so a later forward of another batch (the JEPA's edited window, a
        counterfactual pair) never reads positions chosen for this one. A mask of another shape than the window
        is an error."""
        masks = self.head_at, self.ntv3_at
        self.head_at = self.ntv3_at = None
        want = (seq.shape[0], seq.shape[-1])
        for name, m in zip(("head_at", "ntv3_at"), masks):
            if m is not None and tuple(m.shape) != want:
                raise ValueError(f"{name} is {tuple(m.shape)} for a window of {want}")
        return masks

    @staticmethod
    def _base_head(head: nn.Module, x: torch.Tensor, where: torch.Tensor | None, rows=slice(None), start: int = 0
                   ) -> torch.Tensor:
        """A per-base head on decoder states ``x`` [B, C, n] that cover window bases ``start:start + n`` of ``rows``:
        ``[B, n, out]``, computed only where the window mask ``where`` says (MLP heads; a conv head runs everywhere)."""
        if where is None or not isinstance(head, MLPHead):
            return head(x).transpose(1, 2)
        return head.at(x, where[rows][:, start:start + x.shape[-1]].to(x.device)).transpose(1, 2)

    def _forward_chunked(self, h: torch.Tensor, skips: list[torch.Tensor], segments: torch.Tensor | None):
        """H-Net dynamic chunking between the encoder and the core: a boundary probability per position from the
        cosine dissimilarity of neighbouring states; positions with p >= 0.5 (and every segment start) begin a chunk;
        the core runs over the chunks (packed, so windows may differ in chunk count); every position takes its chunk's
        core state, multiplied by a straight-through confidence so the router learns; then the usual decoder."""
        b, n, d = h.shape
        dev = h.device
        if segments is None:
            segments = torch.zeros(b, n, dtype=torch.long, device=dev)
        segments = segments + torch.arange(b, device=dev).unsqueeze(1) * (segments.max() + 1)
        q, k = self.route_q(h), self.route_k(h)
        cos = F.cosine_similarity(q[:, 1:], k[:, :-1], dim=-1)
        p = torch.cat([torch.ones(b, 1, device=dev, dtype=cos.dtype), 0.5 * (1 - cos)], 1).float().clamp(0, 1)
        seg_start = torch.diff(segments, dim=1, prepend=segments[:, :1] - 1) != 0
        bound = (p >= 0.5) | seg_start
        flat_b = bound.reshape(-1)
        chunk_id = torch.cumsum(flat_b.long(), 0) - 1                       # [b*n]: each position's chunk
        chunks = h.reshape(b * n, d)[flat_b]                                # [C, d]: the chunk-start states
        seg_c = segments.reshape(-1)[flat_b]
        starts = torch.nonzero(torch.diff(seg_c, prepend=seg_c[:1] - 1)).squeeze(1)
        cu = torch.cat([starts, torch.tensor([seg_c.numel()], device=dev)]).to(torch.int32)
        if self.config.chunk_length_feature:                               # a recurrent step over a long chunk
            lengths = torch.bincount(chunk_id, minlength=chunks.shape[0]).float()   # should forget more: say how long
            chunks = chunks + self.chunk_len(torch.log(lengths).unsqueeze(-1)).to(chunks.dtype)
        core_c = self.run_core(chunks.unsqueeze(0), cu, checkpoint=self.checkpoint_core and torch.is_grad_enabled())[0]
        up = core_c[chunk_id].reshape(b, n, d)
        conf = torch.where(bound, p, 1 - p)
        up = up * (conf + (1 - conf).detach()).unsqueeze(-1).to(up.dtype)   # value 1, gradient to the router
        if self.training:                                                   # H-Net's ratio loss: mean boundary rate
            ratio = self.config.chunk_ratio                                 # near 1 / ratio, in hard and soft form
            f, gm = flat_b.float().mean(), p.mean()
            self.last_ratio_loss = ratio / (ratio - 1) * ((ratio - 1) * f * gm + (1 - f) * (1 - gm))
        self.last_chunks = float(flat_b.float().mean())
        # the cell-type head reads the core's states at the encoder's resolution (2**n_down bp per position)
        self.last_epi = self.epigenome_logits(up) if self.config.n_epigenomes else None
        x = self.add_local(self.decode(up.transpose(1, 2), skips), skips)
        tracks = self.tracks(x).transpose(1, 2) if self.tracks is not None else None
        self.last_ntv3 = self.ntv3(x).transpose(1, 2) if self.ntv3 is not None else None
        return self.head(x).transpose(1, 2), up, tracks

    def add_local(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        """The local track: a light bidirectional KronLSTM over every base of the stem's output, its state restarting
        every ``local_span`` bases, added to the decoder's 1-bp output through a learned gate (zero at start)."""
        c = self.config
        if not c.local_width:
            return x
        stem = skips[0] if skips else x                             # [B, C0, L] at 1 bp
        b, _, length = stem.shape
        h = self.local_in(stem).transpose(1, 2).reshape(1, b * length, -1)
        span = min(c.local_span, length)
        # restart points per row (audit 2026-11-18, TR06): global multiples of span let one recurrent segment straddle
        # two independent rows whenever length is not a multiple of span (packed rows make such lengths)
        per_row = torch.arange(0, length, span, device=x.device)
        starts = (torch.arange(b, device=x.device).unsqueeze(1) * length + per_row).reshape(-1)
        cu = torch.cat([starts, torch.tensor([b * length], device=x.device)]).to(torch.int32)
        for layer in self.local_core:
            h = (torch.utils.checkpoint.checkpoint(layer, h, cu, use_reentrant=False)
                 if self.checkpoint_core and torch.is_grad_enabled() else layer(h, cu))
        h = h.reshape(b, length, -1).transpose(1, 2)
        return x + self.local_gate * self.local_out(h)

    def epigenome_logits(self, core: torch.Tensor) -> torch.Tensor:
        """``[B, bins, d_model]`` core states -> ``[B, bins, n_epigenomes]`` activity logits: one head, its hidden
        layer scaled and shifted per epigenome (FiLM), so a new cell type is one more embedding row."""
        h = self.epi_in(core)                                        # [B, bins, hid]
        scale, shift = self.epi_film.weight.chunk(2, dim=-1)        # [E, hid] each, zero at start
        h = F.gelu(h.unsqueeze(2) * (1 + scale) + shift)            # [B, bins, E, hid]
        return self.epi_out(h).squeeze(-1)

    def encode(self, seq: torch.Tensor, extra: torch.Tensor | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """``[B, L]`` bases (or ``[B, 6, L]`` weights) -> ``[B, d_model, L / 2**n_down]`` bins and the encoder's
        skips, finest first."""
        x = self._stem_in(seq, extra)
        if self.config.arch == "v2l":              # stem branch at 1 bp, pool, then the tower (pool after each block)
            x = self.stem_res(x)
            skips = [x]
            x = pool2(x)
            for block in self.down:
                skips.append(x)
                x = pool2(block(x))
            for block in getattr(self, "bin_pre", ()):
                x = block(x)
            return x, (skips + [x] if getattr(self, "bin_skip", None) is not None else skips)
        skips = []
        for i, block in enumerate(self.down):
            skips.append(x)
            x = pool2(block(x))
            if not self.config.inter_parallel:
                x = self._inter("enc", i + 1, x)
        for block in getattr(self, "bin_pre", ()):
            x = block(x)
        return x, (skips + [x] if getattr(self, "bin_skip", None) is not None else skips)   # last: the core's input

    inter_branch_off = False            # evaluation: leave the side branches of ``inter_parallel`` out

    def _branch(self, level: int, skip: torch.Tensor) -> torch.Tensor | None:
        """``inter_parallel``: what the side branch at pooling ``level`` adds to the decoder there, from the
        encoder's features ``skip`` of that level: both blocks in sequence, minus their input."""
        inter = getattr(self, "inter", None)
        if not self.config.inter_parallel or self.inter_branch_off or not inter or f"enc{level}" not in inter:
            return None
        return self._inter("dec", level, self._inter("enc", level, skip)) - skip

    def _inter(self, side: str, level: int, x: torch.Tensor) -> torch.Tensor:
        """The recurrent block of ``side`` (enc, dec) at pooling ``level`` (positions of 2**level bases), if any."""
        inter = getattr(self, "inter", None)
        if not inter or f"{side}{level}" not in inter:
            return x
        return inter[f"{side}{level}"](x, self.config.local_span // 2 ** level,
                                       self.checkpoint_core and torch.is_grad_enabled())

    jepa_gate = 1.0                     # genome-train --jepa-gate: share of the predictor's gradient into the core
    jepa_skip_cut = False               # genome-train --jepa-skip-cut: the latent loss reads ``last_jepa_loss``
    last_jepa_loss = None

    def predict_jepa(self, core: torch.Tensor, cu: torch.Tensor | None = None) -> torch.Tensor:
        """The JEPA predictor on core states ``[B, bins, d]``: per bin (``mlp``), or reading the packed rows ``cu`` with
        the hidden bins ``self.jepa_hidden`` [B, bins] bool (None: no mask embedding) marked (``context``).

        ``jepa_gate`` a < 1 feeds it ``sg(core) + a (core - sg(core))``: the same values, a times the gradient into
        the core. ``last_jepa_loss`` is the prediction without the derivative of the identity skip (``p +
        sg(x) - x`` for the predictor's input x), what the latent loss reads under ``jepa_skip_cut``; the returned
        prediction (the decoder's, with --jepa-decode-pred) keeps it."""
        x = core if self.jepa_gate >= 1.0 else core.detach() + self.jepa_gate * (core - core.detach())
        if isinstance(self.jepa_pred, JepaContextPredictor):
            if cu is None:
                b_, n_ = core.shape[:2]
                cu = torch.arange(0, b_ * n_ + 1, n_, device=core.device, dtype=torch.int32)
            p = self.jepa_pred(x, cu, self.jepa_hidden)
        else:
            p = self.jepa_pred(x)
        self.last_jepa_loss = p + (x.detach() - x) if self.jepa_skip_cut else None
        # the track features are read from what the latent loss reads, so the gate and the skip cut apply alike
        self.last_jepa_tracks = (self.jepa_tracks(self.last_jepa_loss if self.jepa_skip_cut else p)
                                 if self.jepa_tracks is not None else None)
        return p

    def core_to_decode(self, core: torch.Tensor) -> torch.Tensor:
        """The core states the decoder reads: ``core``, or with ``jepa_decode_pred`` (genome-train --jepa-decode-pred,
        training only) the predictor's states at the hidden bins, so the decoder and the heads train on them.
        ``jepa_decode_eval`` does the same in inference, whatever ``jepa_decode_pred`` (the guard's head score)."""
        live = (self.training and self.jepa_decode_pred) or self.jepa_decode_eval
        if not (live and self.last_jepa is not None and self.jepa_hidden is not None):
            return core
        return torch.where(self.jepa_hidden.unsqueeze(-1), self.last_jepa.to(core.dtype), core)

    coarse_off = False                  # evaluation: leave the coarse block out
    coarse_local = False                # evaluation: the coarse block without mixing between positions (a control)

    def run_core(self, h: torch.Tensor, cu: torch.Tensor, checkpoint: bool = False, rows: int = 1,
                 ctx: torch.Tensor | None = None) -> torch.Tensor:
        """The KronLSTM core over ``[1, N, d_model]`` packed bins; ``checkpoint`` recomputes each layer in backward.
        The coarse block, when the model has one, works per segment of ``cu`` as the layers do (``rows`` is kept
        for callers and no longer read). With ``xhead_mix`` the states after each layer but the last are kept,
        through the final norm, in ``last_layers`` ([1, N, d_model] each: n_layers - 1 tensors of the output's
        size, the memory the mix costs; see :meth:`mix_layers`). ``ctx``: the windows' context vectors,
        ``[rows, d_model]`` (each row's bins are N / rows consecutive ones) or ``[d_model]``; a model with
        ``context_layers`` adds them before those layers and refuses to run without them."""
        coarse = None if self.coarse_off else getattr(self, "coarse", None)
        deep = getattr(self, "context_deep", None)
        if deep is not None:
            if ctx is None:
                raise ValueError("this model has context_layers: run_core needs the windows' context vectors (ctx)")
            ctx = ctx.reshape(-1, ctx.shape[-1])
            ctx = ctx.repeat_interleave(h.shape[1] // ctx.shape[0], dim=0).unsqueeze(0)       # [1, N, d]
        keep = [] if getattr(self.config, "xhead_mix", False) else None
        for i, layer in enumerate(self.core):
            if deep is not None and str(i) in deep:
                h = h + deep[str(i)](ctx.to(h.dtype))
            h = torch.utils.checkpoint.checkpoint(layer, h, cu, use_reentrant=False) if checkpoint else layer(h, cu)
            if coarse is not None and i + 1 == self.config.coarse_after:
                h = coarse(h[0], cu, local=self.coarse_local).unsqueeze(0)
            if keep is not None and i + 1 < len(self.core):   # xhead_mix: this layer's states as the heads read
                keep.append(self.core_norm(h))                # them (with the coarse block when it follows)
        if keep is not None:
            self.last_layers = keep
        return self.core_norm(h)

    def train(self, mode: bool = True) -> "KronGenome":
        """As ``nn.Module.train``; after :func:`freeze_core` the frozen part stays in inference mode (no dropout)."""
        super().train(mode)
        if mode and getattr(self, "core_frozen", False):
            for name, m in self.named_children():
                if name == "inter":                        # the encoder's blocks are frozen, the decoder's train
                    for side, block in m.named_children():
                        if not reads_core(f"inter.{side}."):
                            block.eval()
                elif not reads_core(name + "."):
                    m.eval()
        if mode and getattr(self, "only_trained", False):
            _eval_untrained(self)
        return self

    def decode(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        """``[B, d_model, bins]`` -> ``[B, stem_channels, L]`` through the decoder and the encoder's skips."""
        if getattr(self, "fuse", None) is not None:                  # no decoder half: the stem's 1-bp features and
            return self.fuse(x, skips[0])                            # each base's bin state (config decoder "fuse")
        if getattr(self, "bin_skip", None) is not None:              # the bin-level skip around the core
            skips, bottom = skips[:-1], skips[-1]
            x = x + self.bin_skip(bottom).to(x.dtype)
        for block in getattr(self, "bin_post", ()):
            x = block(x)
        if self.config.arch == "v2l":              # conv at the coarse level, upsample x scale + skip, conv at fine
            for i, (block, skip) in enumerate(zip(self.up, reversed(skips))):
                x = torch.repeat_interleave(block(x), 2, dim=-1)
                x = self.up2[i](self.skip_scale[i] * x + self.skip_proj[i](skip))
            return x
        if self.config.arch == "v2":
            for i, (block, skip) in enumerate(zip(self.up, reversed(skips))):
                x = block(F.interpolate(x, scale_factor=2, mode="nearest"))
                x = self.up2[i](x + self.skip_scale[i] * self.skip_proj[i](skip))
                if self.config.inter_parallel:
                    side = self._branch(len(self.up) - 1 - i, skip)
                    x = x if side is None else x + side.to(x.dtype)
                else:
                    x = self._inter("dec", len(self.up) - 1 - i, x)
            return x
        for block, skip in zip(self.up, reversed(skips)):
            x = block(F.interpolate(x, scale_factor=2, mode="nearest")) + skip
        return x

    def forward_contig(self, seq: torch.Tensor, train_at: list[int], chunk: int = 1 << 20, halo: int | None = None,
                       context: int | list[int] | None = None, extra: torch.Tensor | None = None
                       ) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
        """A whole contig in one recurrence. ``seq`` is ``[L]`` integer codes or ``[6, L]`` float base weights (L a
        multiple of ``2**n_down``); ``extra`` the optional ``[n_in_extra, L]`` reserved channels; ``context`` one id or
        a list of ids whose rows are summed. The encoder runs
        chunk by chunk (each with ``halo`` bases of context on both sides; gradient only for scored chunks), the core over
        every bin of the contig at once (each layer recomputed in backward), and the decoder only on the chunks
        that start at ``train_at``: returns per chunk ``(logits [1, len, 4], tracks [1, len, n_tracks] or None)``.
        Memory grows with the contig only at bin resolution. The encoder's GroupNorm takes its statistics per
        chunk, as training on windows of ``chunk`` bases does, so a chunk of the window length matches training."""
        unit = 2 ** self.config.n_down       # no further heads on this path: the core's own step is the unit
        length = seq.shape[-1]
        # the halo covers the conv path's reach (bin convolutions, in-tower blocks included), at least the 4,096
        # bases this path always used; pieces start and end where a restarting recurrence restarts
        halo = max(4096, split_halo(self.config)) if halo is None else halo
        if length % unit or chunk % unit or halo % unit:
            raise ValueError(f"length, chunk and halo must be multiples of {unit}")
        grad = torch.is_grad_enabled()
        cut = lambda t, lo, hi: None if t is None else t[..., lo:hi].unsqueeze(0)   # noqa: E731
        enc = lambda piece, piece_x: self.encode(piece, piece_x)[0]                # noqa: E731
        span = lambda s: piece_bounds(self.config, s, min(length, s + chunk), length, halo)  # noqa: E731
        bins, scored = [], set(train_at)
        for s in range(0, length, chunk):
            lo, hi = span(s)
            piece, piece_x = cut(seq, lo, hi), cut(extra, lo, hi)
            if grad and s in scored:            # the encoder learns through the core from the scored chunks only
                x = torch.utils.checkpoint.checkpoint(enc, piece, piece_x, use_reentrant=False)
            else:
                with torch.no_grad():
                    x = enc(piece, piece_x)
            a = (s - lo) // unit
            bins.append(x[:, :, a:a + (min(s + chunk, length) - s) // unit])
        h = torch.cat(bins, 2).transpose(1, 2)
        ctx = None
        if self.context is not None:                                # none given = nuclear (0)
            if isinstance(context, (list, tuple)):
                ctx = self.context.weight[[int(i) for i in context if int(i) >= 0]].sum(0)
            else:
                ctx = self.context.weight[int(context or 0)]
            h = h + ctx.to(h.dtype)
        cu = torch.tensor([0, h.shape[1]], dtype=torch.int32, device=seq.device)
        core = self.run_core(h, cu, checkpoint=grad, ctx=ctx).transpose(1, 2)    # [1, d_model, bins]
        def heads(bins_, piece, piece_x, a, b):
            _, skips = self.encode(piece, piece_x)
            x = self.decode(bins_, skips)
            logits = self.head(x)[:, :, a:b].transpose(1, 2)
            if self.tracks is None:
                return (logits,)
            return logits, self.tracks(x)[:, :, a:b].transpose(1, 2)

        outs = []
        for s in train_at:                                          # one chunk's activations alive at a time
            lo, hi = span(s)
            args = (core[:, :, lo // unit:hi // unit], cut(seq, lo, hi), cut(extra, lo, hi), s - lo,
                    s - lo + min(chunk, length - s))
            out = torch.utils.checkpoint.checkpoint(heads, *args, use_reentrant=False) if grad else heads(*args)
            outs.append((out[0], out[1] if len(out) > 1 else None))
        return outs

    #: what a piece of a split window runs on its own device (see :meth:`forward_split`)
    SPLIT_LOCAL = ("stem", "stem_res", "down", "up", "up2", "skip_proj", "head", "tracks", "ntv3", "xheads",
                   "local_in", "local_core", "local_out",     # the local track runs on each piece's card too
                   "inter", "bin_pre", "bin_post", "bin_skip", "codon_head",   # and the conv tower's additions
                   "fuse",                                    # decoder "fuse": in place of up, up2 and skip_proj
                   "xfuse")                                    # xheads_core: the core-reading heads' own fusion

    def split_replica(self, device, force: bool = False) -> "KronGenome":
        """A shallow copy of this model for :meth:`forward_split` whose conv path and per-base heads read
        differentiable copies (``Tensor.to``) of this model's parameters on ``device``, as DataParallel's
        ``replicate`` builds them, but one copy per parameter: gradients flow back into THIS model's parameters
        through autograd, and a parameter whose copy takes no part in the loss gets no gradient at all (as
        unsplit; a broadcast would hand it a zero). Nothing is registered: no new parameter, no new state-dict
        key. Rebuild it after every optimizer step (the copies are taken when it is built). On the model's own
        device it is the model itself, unless ``force`` (tests: real copies on one device)."""
        device = _device(device)
        if next(self.parameters()).device == device and not force:
            return self

        def rep(m: nn.Module, children) -> nn.Module:
            r = m._replicate_for_data_parallel()          # shallow: own (empty) _parameters, copied dicts
            r.__dict__["_compiled_call_impl"] = None      # a compiled call would run the original's weights
            for k, p in m._parameters.items():
                object.__setattr__(r, k, None if p is None else p.to(device, copy=force))
            for k, buf in m._buffers.items():
                r._buffers[k] = None if buf is None else buf.to(device)
            for k, child in m._modules.items():
                if child is not None and (children is None or k in children):
                    r._modules[k] = rep(child, None)
            return r

        return rep(self, set(self.SPLIT_LOCAL))

    def forward_split(self, seq: torch.Tensor, segments: torch.Tensor | None = None,
                      context: torch.Tensor | None = None, extra: torch.Tensor | None = None, *, devices,
                      halo: int | None = None, by: str | None = None, core_only: bool = False
                      ) -> tuple[list["SplitPiece"], torch.Tensor]:
        """:meth:`forward` with the window's conv path divided over ``devices`` (the first is this model's own):
        the batch is cut into ``len(devices)`` pieces, by rows when the batch divides evenly (``by="rows"``),
        else along the length (``by="length"``: contiguous stretches on 2**n_down boundaries, each encoded with
        ``halo`` bases of real sequence on both sides, default :func:`split_halo`). Piece k's encoder, decoder
        and per-base heads run on device k; only its core-input bins (cropped to its own stretch) go to the first
        device, where the core, the cell-type head and the JEPA predictor run over the whole batch as in
        :meth:`forward`, and the core states of its stretch plus halo come back. Every output equals
        :meth:`forward`'s up to floating-point round-off (v2 and v2l normalise per position only).

        Returns ``(pieces, core)``: :class:`SplitPiece` per device with its rows, its stretch and its outputs on
        its device (``logits`` [b, n, 4], ``tracks``, ``ntv3`` [b, n, n_ntv3]), and ``core`` [B, bins, d_model] on
        the first device. ``last_jepa``/``last_epi`` are set as by forward; ``last_ntv3`` is None (it is in the
        pieces; :func:`gather_split` joins them). ``core_only``: stop after the core (no decoder, no heads)."""
        self._hint_made = {}                           # a split forward maps each hint once, for its pieces
        c = self.config
        if c.arch not in ("v2", "v2l") or c.chunk_ratio:
            raise ValueError("forward_split needs arch v2 or v2l without learned chunking (v1's GroupNorm takes "
                             "statistics over the whole window, so a piece would see other ones)")
        devices = [_device(d) for d in devices]
        dev0 = next(self.parameters()).device
        if devices[0] != dev0:
            raise ValueError(f"the first split device must be the model's own ({dev0}), got {devices[0]}")
        head_at, ntv3_at = self.take_base_masks(seq)
        codon_at, self.codon_at = getattr(self, "codon_at", None), None
        self.last_codon = self.last_codon_ok = None
        b, length = seq.shape[0], seq.shape[-1]
        unit, step = grid_of(c), 2 ** c.n_down       # pieces are cut on the grid; the core counts its own steps
        halo = split_halo(c) if halo is None else int(halo)
        # a local track restarts every local_span bases: pieces cut there hold whole segments of it (exact)
        plan = split_plan(b, length, len(devices), unit, halo, by,
                          **({"align": c.local_span} if c.local_width or c.inter_levels else {}))
        by = plan[0][0]
        reps = {}
        enc = []                                                      # per piece: (skips, its core-input bins)
        for k, (_, rows, start, end, lo, hi) in enumerate(plan):
            d = devices[k]
            if d not in reps:
                reps[d] = self.split_replica(d)
            piece = seq[rows][..., lo:hi].to(d)
            piece_x = None if extra is None else extra[rows][..., lo:hi].to(d)
            x, skips = reps[d].encode(piece, piece_x)
            a = (start - lo) // step
            enc.append((None if core_only else skips, x[:, :, a:a + (end - start) // step].to(dev0)))
        x = torch.cat([e[1] for e in enc], 2 if by == "length" else 0)
        h = x.transpose(1, 2)                                         # [B, bins, d_model], as in forward
        ctx = None
        if self.context is not None:
            ctx = self.context_rows(context, b, dev0)
            h = h + ctx.unsqueeze(1).to(h.dtype)
        bins = h.shape[1]
        if segments is None:
            segments = torch.arange(b, device=dev0).unsqueeze(1).expand(b, bins)
        else:
            segments = segments + torch.arange(b, device=dev0).unsqueeze(1) * (segments.max() + 1)
        flat = segments.reshape(-1)
        starts = torch.nonzero(torch.diff(flat, prepend=flat[:1] - 1)).squeeze(1)
        cu = torch.cat([starts, torch.tensor([flat.numel()], device=dev0)]).to(torch.int32)
        core = self.run_core(h.reshape(1, b * bins, -1), cu, rows=b, ctx=ctx,
                             checkpoint=self.checkpoint_core and torch.is_grad_enabled()).reshape(b, bins, -1)
        self.last_jepa = (self.predict_jepa(core, cu) if self.jepa_pred is not None
                          and (self.training or self.jepa_decode_eval) else None)
        self.last_epi = self.epigenome_logits(core) if self.config.n_epigenomes else None
        self.last_ntv3 = None
        self.last_x = {}
        if core_only:
            return [], core
        pieces = []
        codon_parts: list[tuple[torch.Tensor, torch.Tensor]] = []
        core_dec = self.core_to_decode(core)
        lay = self.mix_layers(core_dec.transpose(1, 2))               # xhead_mix: every layer's cells, else None
        for k, (_, rows, start, end, lo, hi) in enumerate(plan):
            d, r = devices[k], reps[devices[k]]
            skips = enc[k][0]
            bins_k = core_dec[rows, lo // step:hi // step].transpose(1, 2).to(d)
            y = r.add_local(r.decode(bins_k, skips), skips)
            y = y[:, :, start - lo:end - lo]                          # heads are per position: crop first
            y_core = self.core_features(bins_k, skips[0], getattr(r, "xfuse", None))
            y_core = None if y_core is None else y_core[:, :, start - lo:end - lo]
            pieces.append(SplitPiece(rows=rows, start=start, end=end, device=d,
                                     logits=self._base_head(r.head, y, head_at, rows, start),
                                     tracks=r.tracks(y).transpose(1, 2) if r.tracks is not None else None,
                                     ntv3=(self._base_head(r.ntv3, y, ntv3_at, rows, start)
                                           if r.ntv3 is not None else None),
                                     **dict(zip(("x", "x_at"), self.run_xheads(
                                         y, r.xheads, at=start, rows=rows, x_core=y_core,
                                         layers=None if lay is None else [t[rows, :, start // step:end // step].to(d)
                                                                          for t in lay],
                                         stem=skips[0][:, :, start - lo:end - lo],
                                         fuse=getattr(r, "fuse", None) or getattr(r, "xfuse", None))))))
            if codon_at is not None and getattr(r, "codon_head", None) is not None:
                rows_c, pos_c = codon_at
                lo_r, hi_r = rows.indices(b)[:2]
                mine = ((rows_c >= lo_r) & (rows_c < hi_r) & (pos_c >= start).all(1) & (pos_c < end).all(1)).cpu()
                codon_parts.append((mine, r.codon_head(y, (rows_c[mine] - lo_r).to(d), (pos_c[mine] - start).to(d))))
            enc[k] = None                                             # drop this function's hold on the skips
        if codon_parts:                                               # each codon lies in at most one piece
            ok = torch.stack([m for m, _ in codon_parts]).any(0)
            dtype = next((p.dtype for m, p in codon_parts if p.shape[0]), codon_parts[0][1].dtype)
            out = torch.zeros(ok.shape[0], self.config.codon_dims, device=dev0, dtype=dtype)   # an empty piece's
            for m, p in codon_parts:                                  # output may have another dtype (autocast)
                out[m.to(dev0)] = p.to(dev0, dtype)
            self.last_codon, self.last_codon_ok = out, ok.to(dev0)
        return pieces, core

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


#: what turns the core's states into single-base features: the up path with the encoder's skips, or the fused layer
DECODER = ("up", "up2", "skip_proj", "skip_scale", "fuse", "xfuse", "bin_post", "bin_skip",
           "local_in", "local_core", "local_out", "local_gate")
#: the heads that read those features (the contact, JEPA and epigenome heads read the core itself: not here)
BASE_HEADS = ("head", "tracks", "ntv3", "xheads", "xhint", "xhint_skip", "codon_head")


def in_decoder(name: str) -> bool:
    """Whether the parameter or state-dict key ``name`` belongs to the decoder or the fused layer."""
    return name.split(".")[0] in DECODER or name.startswith("inter.dec")


def reads_core(name: str) -> bool:
    """Whether ``name`` is downstream of the core's output on the way to a per-base output: the decoder (or fused
    layer) and the heads that read it. Everything else (stem, down path, core, its norm, context rows, and the
    heads on the core itself) is what :func:`freeze_core` freezes."""
    return in_decoder(name) or name.split(".")[0] in BASE_HEADS


def freeze_core(model: KronGenome) -> tuple[int, int]:
    """genome-train --freeze-core: no gradient to anything that is not the decoder (or fused layer) or a head
    reading it, and that part in inference mode from the next ``train()`` on. With no input that needs a gradient
    the frozen part keeps no activations for backward. Returns (frozen, trained) parameter counts."""
    frozen = trained = 0
    for n, p in model.named_parameters():
        on = reads_core(n)
        p.requires_grad_(on)
        trained, frozen = trained + p.numel() * on, frozen + p.numel() * (not on)
    if not trained:
        raise ValueError("freeze_core: this model has no decoder, fused layer or per-base head to train")
    model.core_frozen = True
    model.train(model.training)
    return frozen, trained


def _eval_untrained(module: nn.Module) -> None:
    """Inference mode for every part of ``module`` that holds parameters none of which trains (its dropout off);
    a part with a trained parameter is searched further, one without parameters keeps its parent's mode."""
    for child in module.children():
        grads = [p.requires_grad for p in child.parameters()]
        if grads and not any(grads):
            child.eval()
        elif any(grads):
            _eval_untrained(child)


def train_only(model: KronGenome, spec: str) -> tuple[int, int]:
    """genome-train --train-only: a gradient only to the parameters the comma-separated ``spec`` names, in
    :func:`fresh_keys`' words (``decoder``, ``heads``, or a prefix on whole name parts: ``head`` is the masked-base
    head, ``xheads.reporter`` that head). Every part without a trained parameter runs in inference mode from the
    next ``train()`` on. Returns (frozen, trained) parameter counts; a name that matches nothing raises."""
    names = [n for n, _ in model.named_parameters()]
    hit, stray = fresh_keys(spec, names)
    if stray or not hit:
        raise ValueError(f"no parameter is named by {stray or spec!r}; the first name parts here are "
                         f"{sorted({n.split('.')[0] for n in names})}")
    frozen = trained = 0
    for n, p in model.named_parameters():
        on = n in hit
        p.requires_grad_(on)
        trained, frozen = trained + p.numel() * on, frozen + p.numel() * (not on)
    model.only_trained = True
    model.train(model.training)
    return frozen, trained


def fresh_keys(spec: str, keys) -> tuple[set, list[str]]:
    """genome-train --init-fresh: the state-dict ``keys`` the comma-separated ``spec`` names, and the names that
    match none. ``decoder``: the up path or the fused layer; ``heads``: every head that reads it; anything else: a
    key prefix on whole name parts (``xheads.genes`` names that head, not ``xheads.genes2``)."""
    keys, out, stray = list(keys), set(), []
    for tok in (t.strip() for t in spec.split(",") if t.strip()):
        if tok == "decoder":
            hit = {k for k in keys if in_decoder(k)}
        elif tok == "heads":
            hit = {k for k in keys if k.split(".")[0] in BASE_HEADS}
        else:
            hit = {k for k in keys if k == tok or k.startswith(tok + ".")}
        out |= hit
        if not hit:
            stray.append(tok)
    return out, stray


def expand_state_dict(state: dict, model: KronGenome, new_contexts: str = "zero") -> tuple[dict, list[str]]:
    """A checkpoint's ``state`` made to fit ``model`` where the model has MORE reserved room, function-preserving:

    - ``stem.weight`` with fewer input channels: the missing input channels (``n_in_extra``) get zero weights;
    - ``context.weight`` with fewer rows (or none at all): the missing rows are ``new_contexts`` = "zero" (a new
      id adds nothing to the core's input, i.e. it starts as the checkpoint WITHOUT any context row) or "nuclear"
      (a copy of row 0, so a new id starts exactly as the trained nuclear model; needs row 0 in the checkpoint).

    Old ids keep their rows, so every input the checkpoint understood gives the same outputs. Anything else that
    differs in shape raises: this is not ``strict=False``, nothing is dropped silently. Returns the new state dict
    and one note per change. Load the result with ``model.load_state_dict(..., strict=True)`` (see
    :func:`load_expanded`)."""
    if new_contexts not in ("zero", "nuclear"):
        raise ValueError("new_contexts must be 'zero' or 'nuclear'")
    want = model.state_dict()
    out, notes = dict(state), []
    key = "stem.weight"
    if key in out and key in want and out[key].shape != want[key].shape:
        old, new = out[key], want[key]
        if old.dim() == 3 and old.shape[0] == new.shape[0] and old.shape[2] == new.shape[2] and old.shape[1] < new.shape[1]:
            out[key] = torch.cat([old, old.new_zeros(old.shape[0], new.shape[1] - old.shape[1], old.shape[2])], 1)
            notes.append(f"{key}: input channels {old.shape[1]} -> {new.shape[1]} (new channels zero)")
        else:
            raise ValueError(f"{key}: checkpoint {tuple(old.shape)} cannot be padded to {tuple(new.shape)}")
    key = "context.weight"
    if key in want:
        new = want[key]
        old = out.get(key)
        if old is None:
            if new_contexts == "nuclear":
                raise ValueError("new_contexts='nuclear' needs a context table in the checkpoint")
            out[key] = new.new_zeros(new.shape)
            notes.append(f"{key}: none in checkpoint -> {new.shape[0]} zero rows")
        elif old.shape != new.shape:
            if old.dim() != 2 or old.shape[1] != new.shape[1] or old.shape[0] > new.shape[0]:
                raise ValueError(f"{key}: checkpoint {tuple(old.shape)} cannot be padded to {tuple(new.shape)}")
            n_new = new.shape[0] - old.shape[0]
            fill = old[:1].expand(n_new, -1).clone() if new_contexts == "nuclear" else old.new_zeros(n_new, old.shape[1])
            out[key] = torch.cat([old, fill], 0)
            notes.append(f"{key}: rows {old.shape[0]} -> {new.shape[0]} (new rows {new_contexts})")
    # a context table the model lacks is left in place: strict loading reports it as unexpected, strict=False
    # (genome-train --init) drops it, as before
    return out, notes


def load_expanded(model: KronGenome, state: dict, strict: bool = True, new_contexts: str = "zero"):
    """``model.load_state_dict`` through :func:`expand_state_dict`: returns ``(notes, load result)``."""
    padded, notes = expand_state_dict(state, model, new_contexts=new_contexts)
    return notes, model.load_state_dict(padded, strict=strict)


def load_checkpoint(path, map_location="cpu", new_contexts: str = "zero", **overrides) -> tuple[KronGenome, dict]:
    """A KronGenome from a ``genome-train`` checkpoint (or run directory), its config updated by ``overrides`` (e.g.
    ``n_in_extra=8, n_contexts=256``) and its weights loaded through :func:`load_expanded`, strictly. Returns the
    model (on CPU, in eval mode) and the raw checkpoint dict."""
    from pathlib import Path
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint.pt"
    state = torch.load(path, map_location=map_location, weights_only=False)
    model = KronGenome(KronGenomeConfig(**{**state["config"], **overrides}))
    notes, _ = load_expanded(model, state["model"], strict=True, new_contexts=new_contexts)
    state["expand_notes"] = notes
    return model.eval(), state


def mask_bases(seq: torch.Tensor, prob: float = 0.15, generator: torch.Generator | None = None,
               bert: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask ``prob`` of the known bases (A, C, G, T; never N): ``(inputs, labels)`` with labels -100 elsewhere.
    ``bert``: of the picked bases 80 % become MASK, 10 % a random base and 10 % stay, so the model must also check
    bases it can see (BERT's and NTv3's scheme)."""
    known = seq < 4
    pick = (torch.rand(seq.shape, generator=generator, device=seq.device) < prob) & known
    labels = seq.masked_fill(~pick, -100)
    if not bert:
        return seq.masked_fill(pick, MASK_CHANNEL), labels
    u = torch.rand(seq.shape, generator=generator, device=seq.device)
    rand_base = torch.randint(0, 4, seq.shape, generator=generator, device=seq.device, dtype=seq.dtype)
    inputs = torch.where(pick & (u < 0.8), torch.full_like(seq, MASK_CHANNEL), seq)
    inputs = torch.where(pick & (u >= 0.8) & (u < 0.9), rand_base, inputs)
    return inputs, labels


def parse_block_len(spec: str, unit: int) -> tuple[int, int]:
    """``genome-train --jepa-block-len LO:HI`` (bases) -> ``(lo, hi)`` in bins of ``unit`` bases. Both must be
    positive multiples of ``unit`` with ``LO <= HI``; a single number means ``LO = HI``."""
    parts = spec.split(":")
    try:
        lo, hi = (int(parts[0]), int(parts[-1])) if len(parts) in (1, 2) else (0, 0)
    except ValueError:
        lo = hi = 0
    if lo <= 0 or hi < lo or lo % unit or hi % unit:
        raise ValueError(f"block lengths must be LO:HI in bases, positive multiples of {unit} with LO <= HI, "
                         f"got {spec!r}")
    return lo // unit, hi // unit


def place_blocks(n: int, share: float, lo: int, hi: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Contiguous blocks to hide in a run of ``n`` bins: ``[(start, length), ...]`` in bins, sorted, non-overlapping.

    The run's quota is ``k = round(share * n)`` bins (at most ``n - 1``, so something stays visible), and the blocks'
    lengths sum to ``k`` exactly: the realised share is within half a bin (``0.5 / n``) of ``share``. Lengths are
    drawn log-uniformly from the integers ``lo..hi`` (``P(l) ~ log((l + 1) / l)``) until the quota is filled; the
    last draw is cut to what is left, and if that leaves it shorter than ``lo`` the bins are moved between it and the
    block before it so that both stay inside ``lo..hi`` (always possible when ``hi >= 2 * lo - 1``; otherwise the two
    are merged into one block of at most ``hi + lo - 1``). So every block lies in ``lo..hi`` except that a run whose
    whole quota is below ``lo`` gets one block of ``k`` bins, and at most two blocks per run are not plain
    log-uniform draws. The blocks are put in random order and placed uniformly at random among all placements that
    leave at least one visible bin between neighbours (two blocks never touch; if the run is too full for that,
    touching is allowed)."""
    k = min(int(math.floor(share * n + 0.5)), n - 1)
    if k <= 0:
        return []
    lo_, hi_ = min(lo, k), min(hi, k)
    lens, left = [], k
    while left > 0:
        l_ = min(max(int(math.exp(rng.uniform(math.log(lo_), math.log(hi_ + 1)))), lo_), hi_, left)
        lens.append(l_)
        left -= l_
    if len(lens) > 1 and lens[-1] < lo_:                       # the cut-off last block is too short
        r_ = lens[-1]
        if lens[-2] + r_ > hi_ and lens[-2] - (lo_ - r_) >= lo_:
            lens[-2] -= lo_ - r_
            lens[-1] = lo_
        else:
            lens.pop()
            lens[-1] += r_
    m = len(lens)
    lens = [lens[i] for i in rng.permutation(m)]
    free = n - k
    gap = 1 if free >= m - 1 else 0                            # visible bins kept between neighbouring blocks
    spare = free - gap * (m - 1)
    cuts = np.sort(rng.choice(spare + m, size=m, replace=False))   # stars and bars: spare bins before each block
    out, done = [], 0
    for i in range(m):
        start = int(cuts[i]) - i + gap * i + done
        out.append((start, lens[i]))
        done += lens[i]
    return out


def block_mask(segments: np.ndarray, seq: np.ndarray | None, unit: int, share: float, lo: int, hi: int,
               rng: np.random.Generator) -> np.ndarray:
    """Hidden bins for block JEPA (``genome-train --jepa-block-share``): ``segments`` ``[B, bins]`` (0 = sequence,
    anything else = padding), ``seq`` ``[B, bins * unit]`` base codes -> ``[B, bins]`` bool. Each row is treated on
    its own, and within a row each maximal run of sequence bins gets :func:`place_blocks` with its own quota, so any
    number of rows of any length works. Padding bins are never hidden, and neither is a sequence bin that carries
    padding itself: one that ends in N and is followed by padding or by the end of the row (the last bin of a source
    whose length is not a multiple of ``unit``)."""
    segments = np.asarray(segments)
    ok = segments == 0
    if seq is not None:
        ends_n = np.asarray(seq)[:, unit - 1::unit] == 4
        before_pad = np.ones_like(ok)
        before_pad[:, :-1] = ~ok[:, 1:]
        ok = ok & ~(ends_n & before_pad)
    out = np.zeros(ok.shape, dtype=bool)
    for b in range(ok.shape[0]):
        edges = np.flatnonzero(np.diff(np.concatenate([[False], ok[b], [False]]).astype(np.int8)))
        for a, z in zip(edges[::2], edges[1::2]):               # each run [a, z) of sequence bins
            for start, length in place_blocks(int(z - a), share, lo, hi, rng):
                out[b, a + start:a + start + length] = True
    return out


def hide_blocks(inputs: torch.Tensor, targets: torch.Tensor | None, blocks: torch.Tensor, unit: int,
                extra: torch.Tensor | None = None, exclude: bool = True):
    """The online (context) input of block JEPA. ``inputs`` ``[B, L]`` integer base codes (after
    :func:`mask_bases`), ``blocks`` ``[B, L / unit]`` bool hidden bins: every base of a hidden bin becomes MASK,
    whatever it was (a base, N, a BERT replacement). ``exclude``: the masked-LM ``targets`` inside blocks become
    -100, so the head is not scored on blanked input. ``extra`` ``[B, C, L]`` per-base side channels (the repeat
    mask) are zeroed inside blocks, the value a window without that channel has. Returns ``(inputs, targets, extra,
    at)`` with ``at`` ``[B, L]`` bool, the hidden bases. Apply it before :func:`soft_base_channels`, which only mixes
    positions that still show a base, so no fractional base is drawn inside a block."""
    at = blocks.repeat_interleave(unit, dim=1)
    inputs = inputs.masked_fill(at, MASK_CHANNEL)
    if exclude and targets is not None:
        targets = targets.masked_fill(at, -100)
    if extra is not None:
        extra = extra.masked_fill(at.unsqueeze(1), 0.0)
    return inputs, targets, extra, at


def core_rank(z: torch.Tensor) -> dict:
    """Effective rank of core states ``z`` ``[N, d]`` (rows centred): ``entropy_rank`` = exp of the entropy of the
    covariance eigenvalue shares, ``participation_ratio`` = (sum ev)^2 / sum ev^2 (both in 1..d), as in
    ``v21/jepa_diag.py``."""
    z = z.double()
    z = z - z.mean(0)
    ev = torch.linalg.eigvalsh(z.T @ z / max(z.shape[0] - 1, 1)).clamp(min=0)
    if not bool(torch.isfinite(ev).all()) or float(ev.sum()) <= 0:
        return dict(entropy_rank=float("nan"), participation_ratio=float("nan"))
    p = ev / ev.sum()
    ent = float(-(p[p > 0] * p[p > 0].log()).sum())
    return dict(entropy_rank=math.exp(ent), participation_ratio=float(ev.sum() ** 2 / (ev ** 2).sum()))


def jepa_guard_metrics(clean: torch.Tensor, target: torch.Tensor, online: torch.Tensor, pred: torch.Tensor,
                       hidden: torch.Tensor) -> dict:
    """Collapse monitoring of ``genome-train --jepa-guard`` on fixed held-out windows. ``clean`` ``[W, B, d]``: the
    online model's core states of the clean windows (the states whose rank and spread are watched); ``target``: the
    JEPA target's states of the same windows; ``online``: the online model's states with 15% scattered MASK plus
    hidden blocks; ``pred``: the predictor on ``online``; ``hidden`` ``[W, B]`` bool. Returns the effective ranks
    (:func:`core_rank` of all W*B states), per-dimension std (min, mean, median; ``std_dims``: each dimension's),
    the JEPA loss (1 - cosine) on hidden
    and visible bins, the copy baseline (online state vs target, 1 - cosine) on hidden and visible bins, and top-1
    retrieval of each hidden bin's prediction among the target states of its window (chance 1/B)."""
    clean, target, online, pred = (t.float() for t in (clean, target, online, pred))
    w, b, d = clean.shape
    z = clean.reshape(-1, d)
    out = core_rank(z)
    sd = z.std(0)
    out.update(std_min=float(sd.min()), std_mean=float(sd.mean()), std_median=float(sd.median()))
    out["std_dims"] = [float(v) for v in sd]            # every dimension's std (the guard counts the dead ones)
    vis = ~hidden

    def mean_on(x, m):
        return float(x[m].mean()) if bool(m.any()) else float("nan")

    d_pred = 1 - F.cosine_similarity(pred, target, dim=-1)
    d_copy = 1 - F.cosine_similarity(online, target, dim=-1)
    out.update(jepa_hidden=mean_on(d_pred, hidden), jepa_visible=mean_on(d_pred, vis),
               copy_hidden=mean_on(d_copy, hidden), copy_visible=mean_on(d_copy, vis))
    sim = F.normalize(pred, dim=-1) @ F.normalize(target, dim=-1).transpose(1, 2)        # [W, B, B]
    top = sim.argmax(-1) == torch.arange(b, device=sim.device)
    out.update(top1_hidden=mean_on(top.float(), hidden), top1_chance=1.0 / b, windows=w)
    return out


def ridge_probe(x_fit: torch.Tensor, y_fit: torch.Tensor, x_test: torch.Tensor, y_test: torch.Tensor,
                lam: float = 1e-2) -> torch.Tensor:
    """Per-track Pearson of a ridge readout: fitted from states ``x_fit`` ``[N, d]`` to tracks ``y_fit`` ``[N, T]``,
    read on ``x_test`` ``[M, d]`` against ``y_test`` ``[M, T]``. States are standardised by the fit rows' mean and
    std; ``lam`` is the penalty as a share of the mean diagonal of the Gram matrix. A track constant on either side
    gives nan. Returns ``[T]`` float64."""
    xf, yf, xt, yt = (v.double() for v in (x_fit, y_fit, x_test, y_test))
    mu, sd = xf.mean(0), xf.std(0).clamp_min(1e-8)
    xf, xt = (xf - mu) / sd, (xt - mu) / sd
    ym = yf.mean(0)
    gram = xf.T @ xf
    gram = gram + lam * gram.diagonal().mean().clamp_min(1e-12) * torch.eye(gram.shape[0], dtype=gram.dtype,
                                                                             device=gram.device)
    w = torch.linalg.solve(gram, xf.T @ (yf - ym))
    p = xt @ w + ym
    pc, yc = p - p.mean(0), yt - yt.mean(0)
    den = pc.norm(dim=0) * yc.norm(dim=0)
    return torch.where(den > 1e-12, (pc * yc).sum(0) / den.clamp_min(1e-12), torch.full_like(den, float("nan")))


def jepa_probe_metrics(clean: torch.Tensor, online: torch.Tensor, pred: torch.Tensor, hidden: torch.Tensor,
                       tracks: torch.Tensor, lam: float = 1e-2) -> dict:
    """Whether the states carry the measured tracks (``genome-train --jepa-guard-probe``), on the guard's fixed
    windows. ``clean``, ``online``, ``pred`` ``[W, B, d]`` as in :func:`jepa_guard_metrics`; ``hidden`` ``[W, B]``
    bool; ``tracks`` ``[W, B, T]`` the measured signal per bin. One ridge readout (:func:`ridge_probe`) is fitted
    from the clean states of the visible bins and read inside the hidden blocks three ways:

    - ``probe_clean``: on the clean states there, what the latent carries where nothing was hidden (the ceiling;
      the guard's stop rule watches it: rank and spread can look healthy while the states say nothing of tracks);
    - ``probe_online``: on the masked window's states as they are (no predictor: the baseline);
    - ``probe_pred``: on the predictor's states.

    Each is the mean Pearson over the tracks that vary on both sides (``probe_tracks`` of them). ``probe_gain`` is
    ``(pred - online) / (clean - online)``: the share of what hiding lost that the predictor gives back (nan when
    hiding lost under 0.01)."""
    d, t = clean.shape[-1], tracks.shape[-1]
    vis, hid = (~hidden).reshape(-1), hidden.reshape(-1)
    y = tracks.reshape(-1, t).float()
    nan = float("nan")
    if int(vis.sum()) < 2 or int(hid.sum()) < 2:
        return dict(probe_clean=nan, probe_online=nan, probe_pred=nan, probe_gain=nan, probe_tracks=0)
    xf = clean.reshape(-1, d).float()[vis]
    rs = [ridge_probe(xf, y[vis], s.reshape(-1, d).float()[hid], y[hid], lam) for s in (clean, online, pred)]
    ok = torch.isfinite(torch.stack(rs)).all(0)
    if not bool(ok.any()):
        return dict(probe_clean=nan, probe_online=nan, probe_pred=nan, probe_gain=nan, probe_tracks=0)
    c, o, p_ = (float(r[ok].mean()) for r in rs)
    return dict(probe_clean=c, probe_online=o, probe_pred=p_, probe_gain=(p_ - o) / (c - o) if c - o > 0.01 else nan,
                probe_tracks=int(ok.sum()))


def track_pearson(pred: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    """Per-track Pearson ``[T]`` (float64) of ``pred`` and ``want`` ``[N, T]``; nan where either side is constant."""
    p, y = pred.double(), want.double()
    p, y = p - p.mean(0), y - y.mean(0)
    den = (p.pow(2).sum(0) * y.pow(2).sum(0)).sqrt()
    return torch.where(den > 1e-12, (p * y).sum(0) / den.clamp_min(1e-12), torch.full_like(den, float("nan")))


def jepa_head_metrics(clean: torch.Tensor, online: torch.Tensor, pred: torch.Tensor, hidden: torch.Tensor,
                      tracks: torch.Tensor) -> dict:
    """The model's own track head inside the hidden blocks of the guard's windows, read three ways through the same
    decoder and head (``genome-train --jepa-guard-probe``): ``head_clean`` on the window with nothing hidden,
    ``head_online`` on the masked window, ``head_pred`` on the masked window with the predictor's states decoded at
    the hidden bins. ``clean``, ``online``, ``pred``, ``tracks`` ``[W, C, T]`` predicted and measured log1p signal
    per cell of the head; ``hidden`` ``[W, C]`` bool, the wholly hidden cells. Each is the mean Pearson over the
    tracks where the measured signal and the clean prediction vary (``head_tracks``; a masked or decoded
    prediction that is constant there counts as 0); ``head_gain`` as :func:`jepa_probe_metrics`'s gain. Unlike the
    ridge probe, all three pass the same layers, so they compare what the model predicts, not what a state shows
    linearly."""
    t = tracks.shape[-1]
    hid, nan = hidden.reshape(-1), float("nan")
    none = dict(head_clean=nan, head_online=nan, head_pred=nan, head_gain=nan, head_tracks=0)
    if int(hid.sum()) < 2:
        return none
    y = tracks.reshape(-1, t)[hid]
    rs = [track_pearson(s.reshape(-1, t)[hid], y) for s in (clean, online, pred)]
    ok = torch.isfinite(rs[0])                # measured and clean prediction vary; a constant masked or decoded
    if not bool(ok.any()):                    # prediction says nothing of the track: it counts as 0
        return none
    c, o, p_ = (float(torch.nan_to_num(r[ok], nan=0.0).mean()) for r in rs)
    return dict(head_clean=c, head_online=o, head_pred=p_, head_gain=(p_ - o) / (c - o) if c - o > 0.01 else nan,
                head_tracks=int(ok.sum()))


def cells_hidden(hidden: torch.Tensor, n: int) -> torch.Tensor:
    """``hidden`` ``[b]`` bool on a grid of ``b`` bins as ``n`` cells over the same bases: a cell counts as hidden
    when every bin of it is (``b`` a multiple of ``n``), or as its bin (``n`` a multiple of ``b``)."""
    b = hidden.shape[0]
    if n >= b:
        return hidden.repeat_interleave(n // b)
    return hidden.reshape(n, b // n).all(1)


def bins_to(x: torch.Tensor, n: int) -> torch.Tensor:
    """``x`` ``[b, T]`` on a grid of ``b`` bins brought to ``n`` bins over the same bases: each repeated (``n`` a
    multiple of ``b``) or averaged in groups (``b`` a multiple of ``n``)."""
    b = x.shape[0]
    if n == b:
        return x
    if n % b == 0:
        return x.repeat_interleave(n // b, dim=0)
    if b % n == 0:
        return x.reshape(n, b // n, -1).mean(1)
    raise ValueError(f"{b} bins do not divide into {n}")


def jepa_guard_new() -> dict:
    """The state of ``genome-train --jepa-guard`` (saved in the checkpoint as ``jepa_guard``): ``mult`` the factor on
    the --jepa-reg weight, ``max_rank`` the running maximum of the entropy rank and ``std_mins`` the per-evaluation
    minimum per-dimension std, both over the evaluations that did not trigger; ``hits`` consecutive triggered
    evaluations; ``evals`` evaluations seen; ``stopped`` set when the guard stopped the run."""
    return dict(mult=1.0, max_rank=None, std_mins=[], hits=0, evals=0, stopped=False)


def jepa_guard_update(state: dict, rank: float, std_min: float, act: bool, rank_frac: float = 0.5,
                      std_frac: float = 0.05, cap: float = 8.0, probe: float | None = None,
                      probe_frac: float = 0.5, stds: list | None = None, dead_min: float = 0.0) -> dict:
    """One evaluation of the collapse guard (updates ``state`` in place, returns what happened).

    Triggered when the entropy ``rank`` is below ``rank_frac`` x its running maximum, or ``std_min`` (the smallest
    per-dimension std of the core states) below ``std_frac`` x the running median of earlier minima, or either is not
    finite. The first evaluation only sets the references; a triggered evaluation does not enter them (a collapse
    does not lower its own bar). At the second consecutive triggered evaluation, and at each further one, ``act``
    doubles ``mult`` (at most ``cap``); a triggered evaluation with ``mult`` already at ``cap`` (and two or more in a
    row) sets ``stopped``. Without ``act`` (``--jepa-guard monitor``) the same is computed and reported, nothing
    changes but the references. ``action``: ok, triggered, raise, stop or would-raise.

    ``stds`` (``std_dims`` of :func:`jepa_guard_metrics`; None: not looked at) narrows the std trigger: a small
    minimum counts only when at least ``dead_min`` of the dimensions are dead, a dead dimension being one under the
    trigger's own bar (``std_frac`` x the running median of the minima; a full collapse puts every dimension
    there). One dead dimension among hundreds, while the rank grows, is not a collapse, and the regulariser raised
    eight times did not revive it (the JEPA arm of 1 Dec, stopped at 59k on that alone). A minimum left out this
    way does not enter the references either. ``dead_share`` reports the share (None without ``stds``)."""
    trig_probe, prev_probe = False, state.get("max_probe")
    if probe is not None:
        trig_probe = not math.isfinite(probe) or (prev_probe is not None and probe < probe_frac * prev_probe)
        if not trig_probe:
            state["max_probe"] = probe if prev_probe is None else max(prev_probe, probe)
        state["probe_hits"] = state.get("probe_hits", 0) + 1 if trig_probe else 0
    prev_max = state["max_rank"]
    prev_med = float(np.median(state["std_mins"])) if state["std_mins"] else None
    bad = not (math.isfinite(rank) and math.isfinite(std_min))
    trig_rank = bad or (prev_max is not None and rank < rank_frac * prev_max)
    low_std = prev_med is not None and std_min < std_frac * prev_med
    dead = None
    if stds is not None and prev_med is not None:
        dead = float(np.mean([not (math.isfinite(v) and v >= std_frac * prev_med) for v in stds]))
    few_dead = low_std and dead is not None and dead < dead_min
    trig_std = bad or (low_std and not few_dead)
    trig = trig_rank or trig_std
    state["evals"] += 1
    if not trig:
        state["max_rank"] = rank if prev_max is None else max(prev_max, rank)
        if not few_dead:
            state["std_mins"].append(std_min)
    state["hits"] = state["hits"] + 1 if trig else 0
    action = "triggered" if trig else "ok"
    if state["hits"] >= 2:
        if not act:
            action = "would-raise"
        elif state["mult"] < cap:
            state["mult"] = min(state["mult"] * 2.0, cap)
            action = "raise"
        else:
            state["stopped"] = True
            action = "stop"
    if trig_probe:
        if action == "ok":
            action = "triggered"
        if state["probe_hits"] >= 2:
            action = "stop" if act else "would-stop"
            state["stopped"] = state["stopped"] or act
    return dict(action=action, trigger_rank=bool(trig_rank), trigger_std=bool(trig_std), ref_max_rank=prev_max,
                ref_median_std_min=prev_med, mult=state["mult"], hits=state["hits"],
                trigger_probe=bool(trig_probe), ref_max_probe=prev_probe, dead_share=dead)


def poisson_multinomial_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, scale_weight: float = 0.2,
                             eps: float = 1e-7) -> torch.Tensor:
    """NTv3's (and Borzoi's, AlphaGenome's) track objective for non-negative ``pred`` and ``target`` ``[B, L, T]``
    under a 0/1 ``mask`` broadcastable to them (the supervised positions and track channels): a Poisson term on each
    (window, track)'s total over its supervised positions, divided by their number and averaged over the pairs that
    have any, plus the multinomial cross-entropy of the profile within them, averaged over supervised values;
    ``shape + scale_weight * scale`` (NTv3 Methods 4.3.6, where the weight is 0.2)."""
    mask = mask.to(pred.dtype).expand_as(pred)
    pred, target = pred * mask, target * mask
    n_pos = mask.sum(1)                                                  # [B, T]
    tot_p, tot_t = pred.sum(1), target.sum(1)
    scale = (tot_p - tot_t * torch.log(tot_p + eps)) / (n_pos + eps)
    has = n_pos > 0
    scale = scale[has].mean() if bool(has.any()) else pred.sum() * 0
    counts, want = pred + eps * mask, target + eps * mask
    p = counts / (counts.sum(1, keepdim=True) + eps)
    log_p = torch.log(torch.where(mask > 0, p, torch.ones_like(p)))     # 0 outside the mask, and no 0/0 gradient
    shape = -(want * log_p).sum() / mask.sum().clamp_min(1)
    return shape + scale_weight * scale


def _device(d) -> torch.device:
    """A device with its index ("cuda" -> "cuda:<current>"), so that devices compare as tensors' devices do."""
    d = torch.device(d)
    return torch.device("cuda", torch.cuda.current_device()) if d.type == "cuda" and d.index is None else d


@dataclass
class SplitPiece:
    """One device's share of a split window (:meth:`KronGenome.forward_split`): batch ``rows``, bases
    ``start:end`` of the window, and its outputs on ``device``."""
    rows: slice
    start: int
    end: int
    device: torch.device
    logits: torch.Tensor | None = None       # [b, end - start, 4]
    tracks: torch.Tensor | None = None       # [b, end - start, n_tracks]
    ntv3: torch.Tensor | None = None         # [b, end - start, n_ntv3]
    x: dict | None = None                    # the active further heads: {name: [b, n / bin, outputs]} over the
    x_at: tuple[int, int] | None = None      # window bases x_at[0]:x_at[1], the stretch's share of the heads' span


def split_reach(config: KronGenomeConfig) -> int:
    """An upper bound, in bases, on how far the zero padding at a piece's cut reaches into the conv path (v2,
    v2l): beyond it every core-input bin and every decoder output of the piece equals the unsplit window's. Each
    k = 5 convolution at 2**i bp adds 2 x 2**i, the k = 15 stem 7; every pooling or nearest upsampling step adds
    a cell (2**i) to stay conservative. The core's states are exact everywhere (the core sees the whole window),
    so the decoder is reached only through the encoder skips and its own padding at the cut."""
    nd, arch = config.n_down, config.arch
    if arch not in ("v2", "v2l"):
        raise ValueError(f"split_reach covers arch v2 and v2l, not {arch!r}")
    skip = []
    c = 7                                                    # the stem
    if arch == "v2":
        for i in range(nd):
            skip.append(c)
            c += 2 * (2 * 2 ** i) + 2 ** i                  # ConvBlock2 at 2**i bp, then the pool
    else:
        c += 2                                               # stem_res (k = 5 at 1 bp)
        skip.append(c)
        c += 1                                               # pool
        for j in range(1, nd):
            skip.append(c)
            c += 2 * (2 * 2 ** j) + 2 ** j
    extra = 2 * sum(bin_dilations(config.bin_convs)) * 2 ** nd   # the bin-level convolutions, each side of the core
    bins_reach = c + extra
    if config.inter_levels:                                  # a recurrent block spreads an error at a piece's edge
        return max(bins_reach, 0) + 2 * len(config.inter_levels) * config.local_span + _plain_reach(config)
    d = bins_reach + extra if config.bin_convs else 0        # the bin-level skip is an encoder output: exact only
                                                             # beyond the encoder's reach, then the post convolutions
    for i in reversed(range(nd)):
        if arch == "v2":                                     # upsample, ConvBlock2, + skip, ConvBlock2
            d = max(d + 2 ** i + 4 * 2 ** i, skip[i]) + 4 * 2 ** i
        else:                                                # ResConv at 2**(i+1), upsample, + skip, ResConv
            d = max(d + 2 * 2 ** (i + 1) + 2 ** i, skip[i]) + 2 * 2 ** i
    return max(bins_reach, d)


def _plain_reach(config: KronGenomeConfig) -> int:
    """``split_reach`` of the same tower without recurrent blocks (their segments are added on top: each block, in
    the order the signal meets them, can carry an edge error across one whole restart segment, and the
    convolutions between them carry it on)."""
    from dataclasses import replace
    return split_reach(replace(config, inter_levels=[]))


def piece_step(config: KronGenomeConfig) -> int:
    """The bases a piece's encoded stretch must start and end on, wherever a window is run in pieces (the split
    forward, the capped evaluation, a whole contig): the grid, and with a recurrence that restarts every
    ``local_span`` bases (the local track, the in-tower blocks) a multiple of that span too, so the state restarts
    where one whole forward would restart it."""
    unit = grid_of(config)
    if config.local_width or config.inter_levels:
        return config.local_span * unit // math.gcd(config.local_span, unit)
    return unit


def piece_bounds(config: KronGenomeConfig, start: int, end: int, length: int, halo: int | None = None
                 ) -> tuple[int, int]:
    """``(lo, hi)``: bases ``start:end`` of a ``length``-base window widened by ``halo`` (default
    :func:`split_halo`) on both sides and out to :func:`piece_step`, clipped to the window."""
    halo = split_halo(config) if halo is None else halo
    step = piece_step(config)
    return max(0, (start - halo) // step * step), min(length, -(-(end + halo) // step) * step)


def split_halo(config: KronGenomeConfig) -> int:
    """The default halo of :meth:`KronGenome.forward_split`: :func:`split_reach` rounded up to the grid."""
    unit = grid_of(config)
    return -(-split_reach(config) // unit) * unit


def split_plan(batch: int, length: int, n: int, unit: int, halo: int, by: str | None = None,
               align: int = 0) -> list[tuple]:
    """``n`` pieces of a ``[batch, length]`` window: ``(by, rows, start, end, lo, hi)`` each, where the piece owns
    bases ``start:end`` of ``rows`` and is encoded over ``lo:hi`` (its stretch plus ``halo`` each side, clipped
    to the window). ``by``: "rows" (whole windows, no halo; needs ``batch % n == 0``), "length" (contiguous
    stretches on ``unit`` boundaries), None: rows when the batch divides evenly, else length; or "balanced"
    (--short-sources pack, whose packs may hold an odd number of short rows): rows when the batch divides
    evenly, else whichever of uneven whole rows (``ceil(batch / n)`` rows on the busiest piece, no halo) and
    length pieces (with their halo) puts fewer encoded bases on the busiest piece; ties go to length.
    ``align`` > 0 (a local track's restart span): length pieces are cut at multiples of ``align`` and the halo is
    rounded up to one, so each piece's own stretch holds whole recurrent segments of the track; a window whose
    length is not a multiple of ``align`` is then split by rows only."""
    if n < 1:
        raise ValueError("split over at least one device")
    if length % unit or halo % unit or halo < 0:
        raise ValueError(f"length and halo must be non-negative multiples of {unit}")
    if align:
        if align % unit:
            raise ValueError(f"align must be a multiple of {unit}")
        halo = -(-halo // align) * align
        if length % align or length // align < n:
            if by == "length" or batch < n:
                raise ValueError(f"a local track restarting every {align} bases cannot split a {length}-base window "
                                 f"into {n} pieces by length")
            edges = [round(i * batch / n) for i in range(n + 1)]       # uneven when the batch does not divide
            return [("rows", slice(a, b), 0, length, 0, length) for a, b in zip(edges[:-1], edges[1:])]
        unit = align
    if by == "balanced":
        if batch % n == 0:
            by = "rows"
        else:
            bins_ = length // unit
            cuts_ = [round(i * bins_ / n) * unit for i in range(n + 1)]
            by_len = max(min(length, e + halo) - max(0, s - halo) for s, e in zip(cuts_[:-1], cuts_[1:])) * batch
            by_row = -(-batch // n) * length if batch >= n else None
            if by_row is not None and by_row < by_len:
                edges = [round(i * batch / n) for i in range(n + 1)]        # uneven: sizes differ by at most one
                return [("rows", slice(a, b), 0, length, 0, length) for a, b in zip(edges[:-1], edges[1:])]
            by = "length"
    by = by or ("rows" if batch % n == 0 else "length")
    if by == "rows":
        if batch % n:
            raise ValueError(f"a split by rows needs a batch divisible by {n}, got {batch}")
        k = batch // n
        return [("rows", slice(i * k, (i + 1) * k), 0, length, 0, length) for i in range(n)]
    if by != "length":
        raise ValueError(f"split by 'rows' or 'length', not {by!r}")
    bins = length // unit
    if bins < n:
        raise ValueError(f"a window of {length} bases has fewer than {n} bins of {unit}")
    cuts = [round(i * bins / n) * unit for i in range(n + 1)]
    return [("length", slice(0, batch), s, e, max(0, s - halo), min(length, e + halo))
            for s, e in zip(cuts[:-1], cuts[1:])]


def gather_split(pieces: list[SplitPiece], field: str, device) -> torch.Tensor | None:
    """One output of :meth:`KronGenome.forward_split` (``field``: logits, tracks or ntv3) joined into the whole
    ``[B, L, ...]`` on ``device``, as :meth:`KronGenome.forward` returns it (differentiable)."""
    parts = [(p, getattr(p, field)) for p in pieces]
    if any(t is None for _, t in parts):
        return None
    b = max(p.rows.stop for p, _ in parts)
    length = max(p.end for p, _ in parts)
    t0 = parts[0][1]
    out = t0.new_zeros((b, length) + tuple(t0.shape[2:]), device=device)
    for p, t in parts:
        out[p.rows, p.start:p.end] = t.to(device)
    return out


def poisson_multinomial_parts(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                              eps: float = 1e-7) -> dict[str, torch.Tensor]:
    """The sums :func:`poisson_multinomial_loss` needs over one stretch of positions of ``[b, n, T]`` (one piece
    of a split window): per (row, track) the supervised count, the predicted and target totals, the summed
    counts of the profile and the summed target weights; and over all values the target-weighted log count and
    the mask's sum. Sum them over the stretches (rows stay rows) and :func:`poisson_multinomial_combine` gives the
    loss of the whole window, up to round-off (log p = log count - log total, rather than log of a quotient)."""
    mask = mask.to(pred.dtype).expand_as(pred)
    pred, target = pred * mask, target * mask
    counts, want = pred + eps * mask, target + eps * mask
    return dict(n_pos=mask.sum(1), tot_p=pred.sum(1), tot_t=target.sum(1), cnt=counts.sum(1), want=want.sum(1),
                wlog=(want * torch.log(torch.where(mask > 0, counts, torch.ones_like(counts)))).sum(),
                msum=mask.sum())


def poisson_multinomial_combine(parts: list[tuple[slice, dict]], batch: int, device, scale_weight: float = 0.2,
                                eps: float = 1e-7) -> torch.Tensor:
    """:func:`poisson_multinomial_loss` of a whole window from the :func:`poisson_multinomial_parts` of its
    pieces, each given with its batch ``rows``; computed on ``device``."""
    keys = ("n_pos", "tot_p", "tot_t", "cnt", "want")
    acc = {k: None for k in keys}
    wlog = msum = 0.0
    for rows, pt in parts:
        for k in keys:
            v = pt[k].to(device)
            full = v.new_zeros((batch,) + tuple(v.shape[1:]))
            full[rows] = v
            acc[k] = full if acc[k] is None else acc[k] + full
        wlog = wlog + pt["wlog"].to(device)
        msum = msum + pt["msum"].to(device)
    n_pos, tot_p, tot_t = acc["n_pos"], acc["tot_p"], acc["tot_t"]
    scale = (tot_p - tot_t * torch.log(tot_p + eps)) / (n_pos + eps)
    has = n_pos > 0
    scale = scale[has].mean() if bool(has.any()) else tot_p.sum() * 0
    shape = -(wlog - (acc["want"] * torch.log(acc["cnt"] + eps)).sum()) / msum.clamp_min(1)
    return shape + scale_weight * scale


def reverse_complement(codes: np.ndarray) -> np.ndarray:
    """Base codes (0..3 A, C, G, T; 4 N) of the other strand, read 5' to 3'."""
    out = codes[::-1].copy()
    known = out < 4
    out[known] = 3 - out[known]
    return out


_CODE = bytes.maketrans(b"ACGTNacgtn", b"\x00\x01\x02\x03\x04\x00\x01\x02\x03\x04")


def encode_bases(seq: str) -> np.ndarray:
    """A DNA string -> uint8 codes 0..4 (A, C, G, T, N); any other letter (IUPAC ambiguity) becomes N."""
    raw = seq.encode("ascii")
    codes = np.frombuffer(raw.translate(_CODE), dtype=np.uint8).copy()
    codes[codes > 4] = 4
    return codes


def contigs_of(codes: np.ndarray, min_gap: int = 50, min_len: int = 10_000) -> list[tuple[int, int]]:
    """Gap-free stretches of a chromosome: ``(start, end)`` between runs of at least ``min_gap`` N, at least
    ``min_len`` long. Short N runs inside a contig stay, as N bases."""
    n = (codes == 4).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], n, [0]])))
    gaps = [(s, e) for s, e in zip(edges[::2], edges[1::2]) if e - s >= min_gap]
    out, start = [], 0
    for s, e in gaps + [(len(codes), len(codes))]:
        if s - start >= min_len:
            out.append((start, s))
        start = e
    return out


#: Bits of the per-base label byte (genome-labels).
LABEL_BITS = {"promoter": 0, "enhancer": 1, "CTCF_binding_site": 2, "open_chromatin_region": 3,
              "exon": 4, "donor": 5, "acceptor": 6, "CDS": 7}


def paint(index, chrom: str, starts: np.ndarray, ends: np.ndarray, out: np.ndarray, value,
          mode: str = "or") -> int:
    """Write ``value`` over the 0-based half-open ``[starts, ends)`` of ``chrom`` into ``out``, an array laid out like
    the contig bases (``index`` rows: chrom, start, end, offset). ``value`` is one number or one per interval.
    ``mode`` "or" sets bits, "max" keeps the larger. Returns how many intervals touched a contig."""
    values = np.broadcast_to(np.asarray(value, dtype=np.uint8), (len(starts),))
    rows = index.filter(index["chrom"] == chrom).sort("start")
    cs, ce, co = (rows[c].to_numpy() for c in ("start", "end", "offset"))
    touched = 0
    for s, e, v in zip(starts, ends, values):
        i = max(0, int(np.searchsorted(cs, s, side="right")) - 1)
        while i < len(cs) and cs[i] < e:
            lo, hi = max(s, cs[i]), min(e, ce[i])
            if lo < hi:
                seg = out[co[i] + lo - cs[i]: co[i] + hi - cs[i]]
                if mode == "or":
                    seg |= v
                else:
                    np.maximum(seg, v, out=seg)
                touched += 1
            i += 1
    return touched


def splice_sites(exons):
    """GENCODE exons (polars: chrom, start, end 1-based closed, strand, transcript_id) -> two frames of 0-based
    half-open 2-bp intervals, ``(donors, acceptors)``: the intron's first two bases and last two, by strand."""
    import polars as pl
    introns = (exons.sort("transcript_id", "start")
               .with_columns(nxt=pl.col("start").shift(-1).over("transcript_id"))
               .filter(pl.col("nxt").is_not_null())
               .select("chrom", "strand", i0=pl.col("end").cast(pl.Int64), i1=pl.col("nxt").cast(pl.Int64) - 1))
    head = introns.select("chrom", "strand", start=pl.col("i0"), end=pl.col("i0") + 2)      # 0-based [end, end+2)
    tail = introns.select("chrom", "strand", start=pl.col("i1") - 2, end=pl.col("i1"))
    plus, minus = pl.col("strand") == "+", pl.col("strand") == "-"
    donors = pl.concat([head.filter(plus), tail.filter(minus)]).unique()
    acceptors = pl.concat([tail.filter(plus), head.filter(minus)]).unique()
    return donors, acceptors


#: Finer gene structure of ``genome-labels-extra`` (``labels_extra.u8``), from GENCODE basic, strand-aware.
EXTRA_BITS = {"utr5": 0, "utr3": 1, "start_codon": 2, "stop_codon": 3, "tss": 4, "lncRNA_exon": 5,
              "gene_plus": 6, "gene_minus": 7}


def gene_structure(gt):
    """GENCODE features (polars: chrom, start, end 1-based closed, type, strand, transcript_id, transcript_type) ->
    ``{EXTRA_BITS name: frame of 0-based half-open intervals (chrom, start, end)}``. A UTR before the transcript's
    first CDS base in transcription order is 5', after its last is 3'; the TSS is the transcript's first base; genes
    on each strand cover their transcripts' spans."""
    import polars as pl
    z = lambda f: f.select("chrom", start=pl.col("start").cast(pl.Int64) - 1, end=pl.col("end").cast(pl.Int64))
    cds = gt.filter(pl.col("type") == "CDS").group_by("transcript_id").agg(c0=pl.col("start").min(), c1=pl.col("end").max())
    utr = gt.filter(pl.col("type") == "UTR").join(cds, on="transcript_id", how="inner")
    before = pl.col("end") < pl.col("c0")                     # left of the CDS on the genome
    after = pl.col("start") > pl.col("c1")
    plus = pl.col("strand") == "+"
    five = utr.filter((plus & before) | (~plus & after))
    three = utr.filter((plus & after) | (~plus & before))
    tx = gt.filter(pl.col("type") == "transcript")
    tss = tx.select("chrom", start=pl.when(plus).then(pl.col("start")).otherwise(pl.col("end")),
                    end=pl.when(plus).then(pl.col("start")).otherwise(pl.col("end")))
    exons = gt.filter((pl.col("type") == "exon") & (pl.col("transcript_type") == "lncRNA"))
    return {"utr5": z(five), "utr3": z(three), "start_codon": z(gt.filter(pl.col("type") == "start_codon")),
            "stop_codon": z(gt.filter(pl.col("type") == "stop_codon")), "tss": z(tss), "lncRNA_exon": z(exons),
            "gene_plus": z(tx.filter(plus)), "gene_minus": z(tx.filter(~plus))}


def paint_ids(index, chrom: str, starts: np.ndarray, ends: np.ndarray, out: np.ndarray, ids: np.ndarray) -> int:
    """Like :func:`paint` for integer ids (any dtype of ``out``): write ``ids[i]`` over interval i, later intervals
    over earlier ones. Returns how many intervals touched a contig."""
    rows = index.filter(index["chrom"] == chrom).sort("start")
    cs, ce, co = (rows[c].to_numpy() for c in ("start", "end", "offset"))
    touched = 0
    for s, e, v in zip(starts, ends, ids):
        i = max(0, int(np.searchsorted(cs, s, side="right")) - 1)
        while i < len(cs) and cs[i] < e:
            lo, hi = max(s, cs[i]), min(e, ce[i])
            if lo < hi:
                out[co[i] + lo - cs[i]: co[i] + hi - cs[i]] = v
                touched += 1
            i += 1
    return touched


def read_genbank(lines):
    """Records of a GenBank flat file (an iterable of lines): dicts of accession (VERSION), organism, lineage (list),
    circular, transl_table (the most common /transl_table of its CDS, 1 if none) and sequence (upper case; empty for a
    CON record, which has no ORIGIN)."""
    from collections import Counter
    rec, section, tables, seq = None, None, Counter(), []
    for line in lines:
        if line.startswith("LOCUS"):
            rec = {"accession": line.split()[1], "organism": "", "lineage": [], "circular": " circular " in line}
            section, tables, seq = None, Counter(), []
        elif rec is None:
            continue
        elif line.startswith("VERSION"):
            rec["accession"] = line.split()[1]
        elif line.startswith("  ORGANISM"):
            rec["organism"], section = line[12:].strip(), "lineage"
        elif section == "lineage" and line.startswith(" " * 12):
            rec["lineage"] += [x.strip().rstrip(".") for x in line.strip().split(";") if x.strip().rstrip(".")]
        elif line.startswith("ORIGIN"):
            section = "origin"
        elif line.startswith("//"):
            rec["transl_table"] = tables.most_common(1)[0][0] if tables else 1
            rec["sequence"] = "".join(seq).upper()
            yield rec
            rec, section = None, None
        elif section == "origin":
            seq.append("".join(line.split()[1:]))
        else:
            if line[:1] != " ":
                section = None
            s = line.strip()
            if s.startswith("/transl_table="):
                tables[int(s.split("=")[1])] += 1


#: Stage-2 track outputs: the label bits in order, then the activity share.
TRACKS = [*LABEL_BITS, "activity"]
TRACK_GROUPS = {"all": TRACKS,
                "regulatory": ["promoter", "enhancer", "CTCF_binding_site", "open_chromatin_region", "activity"],
                "gene": ["exon", "donor", "acceptor", "CDS"]}


def track_mask(spec: str) -> list[bool]:
    """Which of ``TRACKS`` the loss trains, from a group name of ``TRACK_GROUPS`` or comma-separated track names.
    The head keeps all tracks (so checkpoints stay interchangeable); the others are still scored, untrained."""
    names = TRACK_GROUPS.get(spec) or [t.strip() for t in spec.split(",") if t.strip()]
    unknown = sorted(set(names) - set(TRACKS))
    if unknown or not names:
        raise ValueError(f"unknown tracks {unknown or spec!r}; groups {list(TRACK_GROUPS)}, tracks {TRACKS}")
    return [t in names for t in TRACKS]


def track_targets(labels: torch.Tensor, activity: torch.Tensor) -> torch.Tensor:
    """``[B, L]`` uint8 label bytes and activity (0..255) -> ``[B, L, len(TRACKS)]`` float targets in [0, 1]."""
    bits = torch.arange(len(LABEL_BITS), device=labels.device)
    out = ((labels.long().unsqueeze(-1) >> bits) & 1).float()
    return torch.cat([out, activity.float().unsqueeze(-1) / 255], dim=-1)


def ranking_scores(scores: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    """``(AUROC, average precision)`` of 1-D ``scores`` against 0/1 ``labels`` (ties broken by order); NaN without
    both classes. Runs on whatever device the tensors are on."""
    labels = labels.float()
    pos = labels.sum()
    neg = labels.numel() - pos
    if pos == 0 or neg == 0:
        return float("nan"), float("nan")
    order = torch.argsort(scores, descending=True)
    hit = labels[order]
    tp = torch.cumsum(hit, 0)
    ap = (tp / torch.arange(1, hit.numel() + 1, device=hit.device) * hit).sum() / pos
    auroc = ((1 - hit) * (pos - tp)).sum() / (pos * neg)        # positives ranked below each negative
    return float(1 - auroc), float(ap)
