"""The KronLSTM residual block and the recurrent-state cache every kron-fm model shares.

Moved verbatim from glucose_forecasting_metabonet's ``kronlstm/model.py`` (commit 6e9bbbe91), where the
glucose forecaster (now :mod:`krontime.glucose`) defined them; only the vendored layer's namespace
changed. Module and parameter names are unchanged, so the forecaster's checkpoints load as they were.

``kronlstm_mixer`` is looked up through this module's globals when a block is built, so a test can
replace it with a CPU stand-in that keeps the layer's call (``mixer(h, attention_mask=mask)`` or
``mixer(h, cu_seqlens=...)``, returning ``(out, _, _)``) and its padding rule.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from kron_core import triton_lock

triton_lock.install()       # split-card backward threads must not tune one kernel at once (see triton_lock)

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(self.drop(F.silu(gate) * up))


def kronlstm_mixer(d_model: int, n_heads: int, layer_idx: int, head_dim: int = 0) -> nn.Module:
    """NX-AI's KronLSTM token mixer from the vendored kernels, imported only when a model is built.

    It is called as ``mixer(h, attention_mask=mask)`` and returns ``(out, _, _)``. A step whose
    mask is 0 is taken out of the sequence: it reads nothing, nothing reads it, and its output is
    zero. The model's tests replace this function with a CPU stand-in that keeps that call and
    that rule, so the decode layout is tested on machines with no CUDA device.
    """
    from kron_core.vendor.fla.layers.kronlstm import KronLSTM

    head_dim = head_dim or d_model // n_heads       # head_dim > 0: a head's own width, whatever d_model: the layer
    # projects d_model to n_heads * head_dim for its keys and values and back (its qkv_proj and o_proj)
    return KronLSTM(hidden_size=d_model, k_head_dim=head_dim, v_head_dim=head_dim,
                    num_k_heads=n_heads, num_v_heads=n_heads, layer_idx=layer_idx)


class LayerStates:
    """Every layer's recurrent memory and short-convolution state for a batch of streams (C66).

    It is the cache the vendored layer reads and writes (``past_key_values``): indexed by the
    layer, each entry a dict of ``recurrent_state`` ``(N, H, K, V)`` and ``conv_state``
    ``(N, D, W)``, or ``None`` before the layer has read anything, which the layer takes as zeros.
    The layer calls :meth:`update` after every piece it reads, so the same object carries a stream
    from one piece of a person's record to the next. ``offset`` is accepted and ignored: nothing
    here reads absolute positions.
    """

    def __init__(self, layers: Sequence[dict[str, torch.Tensor] | None]) -> None:
        self.layers = list(layers)

    @classmethod
    def empty(cls, n_layers: int) -> "LayerStates":
        return cls([None] * n_layers)

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, layer_idx: int) -> dict[str, torch.Tensor] | None:
        return self.layers[layer_idx]

    def update(self, layer_idx: int, offset: int = 0, **state: torch.Tensor | None) -> None:
        self.layers[layer_idx] = {k: v for k, v in state.items()}

    def _map(self, fn) -> "LayerStates":
        return LayerStates([None if s is None else {k: (None if v is None else fn(v)) for k, v in s.items()}
                            for s in self.layers])

    def clone(self) -> "LayerStates":
        """A copy a later read cannot change, gradients kept."""
        return self._map(torch.Tensor.clone)

    def detach(self) -> "LayerStates":
        """The same state cut from the graph: the next chunk carries it, its gradient stops here."""
        return self._map(torch.Tensor.detach)

    def select(self, rows: torch.Tensor) -> "LayerStates":
        """The streams at ``rows`` (an index tensor), for decoding several origins of one stream."""
        return self._map(lambda v: v.index_select(0, rows))

    def reset(self, rows: torch.Tensor) -> "LayerStates":
        """Zero the streams where ``rows`` (a bool mask) is true: they start a new stretch of record."""
        if not bool(rows.any()):
            return self

        def zero(v: torch.Tensor) -> torch.Tensor:
            keep = (~rows).to(v.dtype).view(-1, *([1] * (v.dim() - 1)))
            return v * keep

        return self._map(zero)

    @staticmethod
    def cat(parts: Sequence["LayerStates"]) -> "LayerStates":
        """The streams of several states stacked along the batch, layer by layer."""
        layers = []
        for entries in zip(*(p.layers for p in parts), strict=True):
            if any(e is None for e in entries):
                if not all(e is None for e in entries):
                    raise ValueError("cannot stack a layer that has read nothing with one that has")
                layers.append(None)
                continue
            layers.append({k: (None if any(e[k] is None for e in entries) else torch.cat([e[k] for e in entries]))
                           for k in entries[0]})
        return LayerStates(layers)


class KronLSTMBlock(nn.Module):
    """Pre-norm residual block: RMSNorm -> KronLSTM token mixer, RMSNorm -> SwiGLU."""

    def __init__(self, d_model: int, n_heads: int, ff_units: int, dropout: float, layer_idx: int) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} must be divisible by n_heads {n_heads}")
        head_dim = d_model // n_heads
        if not 16 <= head_dim <= 256:
            raise ValueError(f"KronLSTM's chunk kernels need a head dimension in [16, 256], got {head_dim}")
        self.layer_idx = layer_idx
        self.mixer_norm = nn.RMSNorm(d_model, eps=1e-5)
        self.mixer = kronlstm_mixer(d_model, n_heads, layer_idx)
        self.mlp_norm = nn.RMSNorm(d_model, eps=1e-5)
        self.mlp = SwiGLU(d_model, ff_units, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, attention_mask: torch.Tensor | None,
                states: LayerStates | None = None) -> torch.Tensor:
        """``states`` (C66), when given, is read as this layer's starting memory and left holding its end."""
        if states is None:
            mixed, _, _ = self.mixer(self.mixer_norm(h), attention_mask=attention_mask)
        else:
            mixed, _, _ = self.mixer(self.mixer_norm(h), attention_mask=attention_mask, past_key_values=states,
                                     use_cache=True)
        h = h + self.drop(mixed)
        return h + self.drop(self.mlp(self.mlp_norm(h)))

    def forward_pieces(self, h: torch.Tensor, attention_mask: torch.Tensor | None, states: LayerStates,
                       cuts: Sequence[int]) -> tuple[torch.Tensor, list[dict[str, torch.Tensor] | None]]:
        """:meth:`forward` with the recurrence read in pieces ending at each of ``cuts``.

        ``cuts`` are increasing step counts; the state after the first ``c`` steps is copied out for
        each, so a decoder can start from the memory at an origin. Only the token mixer is
        sequential, so the pieces are mixed one after another and the rest of the block runs once.
        """
        normed = self.mixer_norm(h)
        steps = h.size(1)
        bounds = [0, *[int(c) for c in cuts], steps]
        if any(later < earlier for earlier, later in zip(bounds, bounds[1:])):
            raise ValueError(f"cuts {list(cuts)} must increase within the {steps} steps")
        outs, snaps = [], []
        for j, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            if b > a:
                mask = None if attention_mask is None else attention_mask[:, a:b]
                if mask is not None and not bool(mask.any()):
                    # No stream reaches into this piece (every lane has ended): nothing to read, the
                    # memory stays as it is, and the fused norm's backward cannot take an empty input.
                    outs.append(torch.zeros_like(normed[:, a:b]))
                else:
                    if mask is not None and bool(mask.all()):
                        mask = None
                    out, _, _ = self.mixer(normed[:, a:b], attention_mask=mask, past_key_values=states,
                                           use_cache=True)
                    outs.append(out)
            if j < len(cuts):
                state = states[self.layer_idx]
                snaps.append(None if state is None else {k: (None if v is None else v.clone())
                                                         for k, v in state.items()})
        h = h + self.drop(torch.cat(outs, dim=1) if outs else torch.zeros_like(h))
        return h + self.drop(self.mlp(self.mlp_norm(h))), snaps


def _read_block(blk: KronLSTMBlock, h: torch.Tensor, mask: torch.Tensor | None, n_layers: int,
                cuts: tuple[int, ...]) -> tuple[torch.Tensor, list]:
    """One block over a stream from zero memory, with its states at ``cuts``: what a checkpoint recomputes."""
    states = LayerStates.empty(n_layers)
    if cuts:
        return blk.forward_pieces(h, mask, states, cuts)
    return blk(h, mask, states), []


def set_slow_heads(mixer: nn.Module, heads: int, lo: float, hi: float, pick: str = "longest",
                   spread: str = "channels", skip: tuple = (), free: bool = False) -> list[int]:
    """``heads`` heads of a KronLSTM mixer get a slow memory, until training moves it: the heads whose memory is
    longest as the layer stands (median half-life of their channels with the input term at zero; in a trained layer
    the ones that cost least to take), or with ``pick`` "shortest" the heads whose memory is shortest (the longest
    heads of a trained layer may be the ones that carry what distal signal it has). Their rate ``A`` is 1, each head's decay channels get half-lives spread
    log-uniformly from ``lo`` to ``hi`` steps (``dt = ln 2 / half-life``; every slow head has the whole range), and
    the input-dependent part of those channels (the last map of ``f_proj``) is zeroed, so each channel's decay per
    step is exactly ``2 ** (-1 / half-life)`` for every input. Returns the heads taken. The layer draws its decays
    for token-level language: a typical channel keeps a signal for about 12 steps, and a trained model has kept that
    (a genome model at 128-bp steps: median half-life 4 to 21 steps per layer); nothing in a local loss asks for more.

    ``spread`` "heads" cuts the range into ``heads`` bands of equal width in log half-life, one per slow head, each
    head's channels spread over its own band: the head whose memory is shortest as the layer stands gets the
    shortest band. With every head taken and a range from a few steps to the window, the layer starts as a spectrum
    of head speeds (6 heads over 1 kb to 1 Mb: bands of about 1-3, 3-10, 10-32, 32-100, 100-320 kb, 320 kb-1 Mb).

    Heads in ``skip`` are never taken (the heads an earlier memory tier took, ``config.slow_tiers``).

    ``free``: the input-dependent part of those channels is left as the layer drew it. The half-lives above are
    then where the decay's bias starts and exact for a zero input only: for any other input a channel's rate is
    ``softplus(f(x) + bias)``, about ``exp(f(x))`` times the tier's at these small rates, so its half-life moves
    with the input around the tier's value from the first step."""
    n_heads = mixer.A_log.shape[0]
    per = mixer.dt_bias.shape[0] // n_heads
    skip = sorted({int(k) for k in skip})
    if not 0 < heads <= n_heads - len(skip):
        raise ValueError(f"{heads} slow heads asked of a layer with {n_heads}, {len(skip)} of them taken")
    if not 1 < lo <= hi:
        raise ValueError("slow half-lives are more than one step, lo <= hi")
    if pick not in ("longest", "shortest"):
        raise ValueError("slow_pick is 'longest' or 'shortest'")
    if spread not in ("channels", "heads"):
        raise ValueError("slow_spread is 'channels' or 'heads'")
    edges = torch.linspace(math.log10(lo), math.log10(hi), (heads if spread == "heads" else 1) + 1, dtype=torch.float64)
    with torch.no_grad():
        now = math.log(2.0) / (mixer.A_log.double().exp()[:, None] * F.softplus(mixer.dt_bias.double().view(n_heads, per)))
        median = now.median(1).values
        order = torch.argsort(median, descending=pick == "longest", stable=True).tolist()
        taken = [k for k in order if k not in skip][:heads]
        rank = {k: j for j, k in enumerate(sorted(taken, key=lambda k: (float(median[k]), k)))}   # shortest first
        for k in taken:
            j = rank[k] if spread == "heads" else 0
            half = torch.logspace(float(edges[j]), float(edges[j + 1]), per, dtype=torch.float64)
            mixer.A_log[k] = 0.0
            mixer.dt_bias[k * per:(k + 1) * per] = torch.log(torch.expm1(math.log(2.0) / half)).float()   # inverse softplus
            if not free:
                mixer.f_proj[-1].weight[k * per:(k + 1) * per] = 0.0
    return taken


def set_memory_tiers(mixer: nn.Module, tiers: Sequence[Sequence[float]], pick: str = "longest",
                     spread: str = "channels") -> list[list[int]]:
    """Memory tiers of one KronLSTM mixer: ``tiers`` is a list of (heads, shortest half-life, longest half-life) in
    steps, set in the order given by :func:`set_slow_heads`, each tier on heads no earlier tier took (slow first,
    then medium: ``[(2, 234, 7812), (2, 23, 234)]``); the heads no tier takes keep the layer's own draw. Returns
    the heads of each tier. The decays stay trainable: a tier is where its heads start."""
    taken: list[int] = []
    out = []
    for heads, lo, hi in tiers:
        out.append(set_slow_heads(mixer, int(heads), float(lo), float(hi), pick, spread, tuple(taken)))
        taken += out[-1]
    return out
