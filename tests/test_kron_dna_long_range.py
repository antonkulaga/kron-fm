"""Two options for long-range use of the core: slow memory heads by initialisation (set_slow_heads) and a block
over the core's states pooled to coarse positions (coarse_ratio). CPU; the recurrent layer is the stand-in except
where the vendored layer's own decay parameters are tested."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

import kron_core.blocks
from kron_core.testing import CausalMixer
from kron_dna import genome as G
from test_kron_dna_split import forced_replicas  # noqa: F401


@pytest.fixture
def cpu_mixer(monkeypatch):
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)


def small(**kw) -> G.KronGenome:
    torch.manual_seed(0)
    return G.KronGenome(G.KronGenomeConfig(**dict(dict(d_model=32, n_heads=2, n_layers=2, ff_units=64, stem_channels=8,
                                                       n_down=3, arch="v2", coarse_width=16, coarse_heads=2,
                                                       coarse_after=1), **kw))).eval()


def shake(m: G.KronGenome) -> None:
    g = torch.Generator().manual_seed(1)
    m.coarse.out.weight.data = torch.randn(m.coarse.out.weight.shape, generator=g) * 0.3


def rows(block, h: torch.Tensor, edges=None, local: bool = False) -> torch.Tensor:
    """The block over ``[B, n, d]``: each row a segment, or the segments ``edges`` of the packed bins."""
    b, n, d = h.shape
    cu = torch.tensor(edges if edges is not None else list(range(0, b * n + 1, n)), dtype=torch.int32)
    return block(h.reshape(b * n, d), cu, local=local).reshape(b, n, d)


def test_slow_heads_set_the_vendored_layers_decay():
    mixer = kron_core.blocks.kronlstm_mixer(64, 4, 0)                 # built on CPU; never run here
    per = mixer.dt_bias.shape[0] // mixer.A_log.shape[0]
    with torch.no_grad():                                             # heads 3 and 1 remember longest, in that order
        mixer.A_log.zero_()                                           # (from equal heads: the layer's own draw
        mixer.dt_bias.zero_()                                         # could put another head between them)
        mixer.dt_bias[3 * per:] -= 6.0
        mixer.dt_bias[per:2 * per] -= 3.0
    before = (mixer.A_log.clone(), mixer.dt_bias.clone(), mixer.f_proj[-1].weight.clone())
    assert G.set_slow_heads(mixer, 2, 234.0, 8192.0) == [3, 1]        # 30 kb to 1 Mb at 128-bp bins
    x = torch.randn(5, 64)
    g = (mixer.A_log.exp().repeat_interleave(per) * F.softplus(mixer.f_proj(x) + mixer.dt_bias)).view(5, 4, per)
    for k in (1, 3):                                                  # each slow head has the whole range
        half = math.log(2) / g[:, k]                                  # the layer's own formula, whatever the input
        assert torch.allclose(half, half[:1].expand_as(half), rtol=1e-4)
        assert abs(float(half[0, 0]) - 234) < 0.5 and abs(float(half[0, -1]) - 8192) < 20
        ratio = half[0, 1:] / half[0, :-1]
        assert torch.allclose(ratio, ratio[:1].expand_as(ratio), rtol=1e-3)        # log-uniform across the channels
    for k in (0, 2):                                                  # the other heads are as they were
        assert torch.equal(mixer.A_log[k], before[0][k])
        assert torch.equal(mixer.dt_bias[k * per:(k + 1) * per], before[1][k * per:(k + 1) * per])
        assert torch.equal(mixer.f_proj[-1].weight[k * per:(k + 1) * per], before[2][k * per:(k + 1) * per])
    assert G.set_slow_heads(mixer, 1, 234.0, 8192.0, "shortest") in ([0], [2])     # one of the untouched heads
    # a spectrum: every head its own band of 8 to 8,192 steps, the shortest-memory head the shortest band
    order = G.set_slow_heads(mixer, 4, 8.0, 8192.0, "shortest", "heads")
    g = (mixer.A_log.exp().repeat_interleave(per) * F.softplus(mixer.f_proj(x) + mixer.dt_bias)).view(5, 4, per)
    half = math.log(2) / g[0]
    edges = [8.0 * 2 ** (2.5 * j) for j in range(5)]                  # 4 bands of equal width in log half-life
    for j, k in enumerate(order):
        assert abs(float(half[k, 0]) / edges[j] - 1) < 1e-3 and abs(float(half[k, -1]) / edges[j + 1] - 1) < 1e-3
    assert sorted(order) == [0, 1, 2, 3] and torch.allclose(math.log(2) / g[1], half, rtol=1e-4)   # whatever the input
    for bad in ((5, 10.0, 20.0), (0, 10.0, 20.0), (1, 1.0, 20.0), (1, 30.0, 20.0), (1, 10.0, 20.0, "first"),
                (1, 10.0, 20.0, "longest", "bands")):
        with pytest.raises(ValueError):
            G.set_slow_heads(mixer, *bad)


def test_slow_layers_reach_both_directions_and_are_refused_out_of_range(monkeypatch):
    seen = []
    def fake(mixer, heads, lo, hi, pick, spread, skip=()):
        seen.append((mixer, heads, lo, hi, pick, spread, skip))
        return [len(skip) + j for j in range(heads)]

    monkeypatch.setattr(G, "set_slow_heads", fake)

    class WithDecay(CausalMixer):
        def __init__(self, *a):
            super().__init__(*a)
            self.dt_bias = torch.nn.Parameter(torch.zeros(4))

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", WithDecay)
    m = small(slow_layers=[1], slow_heads=1, slow_range=[800, 8000])
    assert [x[1:] for x in seen] == [(1, 100.0, 1000.0, "longest", "channels", ())] * 2   # bases over 8-bp bins
    assert {id(x[0]) for x in seen} == {id(m.core[1].forward_mixer), id(m.core[1].backward_mixer)}
    assert G.apply_slow_heads(m) == 2
    with pytest.raises(ValueError):
        small(slow_layers=[2])
    seen.clear()                                                      # tiers: each after the other, on other heads
    small(slow_layers=[0], slow_tiers=[[2, 8000, 80000], [1, 800, 8000]])
    assert [x[1:] for x in seen] == [(2, 1000.0, 10000.0, "longest", "channels", ()),
                                     (1, 100.0, 1000.0, "longest", "channels", (0, 1))] * 2


def test_memory_tiers_take_different_heads_and_leave_the_rest():
    mixer = kron_core.blocks.kronlstm_mixer(64, 4, 0)
    per = mixer.dt_bias.shape[0] // mixer.A_log.shape[0]
    with torch.no_grad():                                             # memory, longest first: heads 3, 1, 2, 0
        mixer.A_log.zero_()
        mixer.dt_bias.zero_()
        for k, shift in ((3, 6.0), (1, 4.0), (2, 2.0)):
            mixer.dt_bias[k * per:(k + 1) * per] -= shift
    before = mixer.dt_bias.clone()
    slow = G.set_slow_heads(mixer, 1, 234.0, 8192.0)
    medium = G.set_slow_heads(mixer, 2, 23.0, 234.0, skip=tuple(slow))
    assert slow == [3] and medium == [1, 2]                           # the next longest, never the slow one
    half = math.log(2) / (mixer.A_log.exp()[:, None] * F.softplus(mixer.dt_bias.view(4, per)))
    assert abs(float(half[3, 0]) - 234) < 0.5 and abs(float(half[3, -1]) - 8192) < 20
    for k in medium:
        assert abs(float(half[k, 0]) - 23) < 0.1 and abs(float(half[k, -1]) - 234) < 0.5
    assert torch.equal(mixer.dt_bias[:per], before[:per])             # head 0 keeps the layer's own draw
    with pytest.raises(ValueError):                                   # one head is left, two are asked
        G.set_slow_heads(mixer, 2, 23.0, 234.0, skip=(3, 1, 2))


@pytest.mark.parametrize("kind", ["attention", "kron"])
def test_the_coarse_block_starts_at_zero_and_fits_an_older_checkpoint(cpu_mixer, kind):
    old, new = small(), small(coarse_ratio=4, coarse_kind=kind)
    missing = new.load_state_dict(old.state_dict(), strict=False)
    assert missing.unexpected_keys == [] and all(k.startswith("coarse.") for k in missing.missing_keys)
    seq = torch.randint(0, 4, (2, 512))
    with torch.no_grad():
        a = old(seq)
        assert torch.allclose(new(seq)[0], a[0], atol=1e-6)
        shake(new)
        out = new(seq)
        assert not torch.allclose(out[1], a[1], atol=1e-3)
        new.coarse_off = True
        assert torch.allclose(new(seq)[0], a[0], atol=1e-6)
    new.coarse_off = False
    new.train()(seq)[0].float().pow(2).sum().backward()
    assert float(new.coarse.out.weight.grad.abs().sum()) > 0 and float(new.coarse.inp.weight.grad.abs().sum()) > 0


def test_attention_reads_the_far_end_of_a_row_and_rows_stay_apart(cpu_mixer):
    m = small(coarse_ratio=4, coarse_kind="attention")
    shake(m)
    block = m.coarse
    h = torch.randn(2, 64, 32)
    with torch.no_grad():
        base = rows(block, h)
        far = h.clone()
        far[0, 60:] += 1.0                                            # the last coarse position of row 0
        moved = rows(block, far)
        alone = rows(block, far, local=True) - rows(block, h, local=True)
    assert float((moved[0, :4] - base[0, :4]).abs().max()) > 1e-5     # row 0's first position sees it
    assert torch.allclose(moved[1], base[1], atol=1e-6)               # row 1 does not
    assert float(alone[0, 60:].abs().max()) > 1e-5 and float(alone[0, :60].abs().max()) < 1e-6    # the control: no mixing


@pytest.mark.parametrize("kind", ["attention", "kron"])
def test_segments_inside_a_row_stay_apart(cpu_mixer, kind):
    """A packed row holds several segments (a gap, another contig, padding): the block pools and mixes inside each,
    as the core's layers do. Segments of 10, 22 and 32 bins against a ratio of 4: the first ends in a short position
    and the second starts a new one, although bins 8..11 would be one position of the row."""
    m = small(coarse_ratio=4, coarse_kind=kind)
    shake(m)
    block = m.coarse
    edges = [0, 10, 32, 64]
    h = torch.randn(1, 64, 32)
    with torch.no_grad():
        base = rows(block, h, edges) - h
        assert torch.allclose(base[0, 8:10], base[0, 8:9].expand(2, -1), atol=1e-6)
        assert not torch.allclose(base[0, 9], base[0, 10], atol=1e-5)
        for lo, hi in zip(edges[:-1], edges[1:]):                     # moving one segment leaves the others alone
            moved = h.clone()
            moved[0, lo:hi] += torch.randn(hi - lo, 32)
            diff = (rows(block, moved, edges) - moved - base)[0].abs().amax(1)
            assert float(diff[lo:hi].max()) > 1e-5
            assert float(torch.cat([diff[:lo], diff[hi:]]).max()) < 1e-6
        # a segment alone gives what it gives inside the row: positions count from the segment's start
        assert torch.allclose(rows(block, h[:, 10:32]) - h[:, 10:32], base[:, 10:32], atol=1e-6)
    seq = torch.randint(0, 4, (2, 512))                               # through the model, with segments given
    segments = torch.zeros(2, 64, dtype=torch.long)
    segments[0, 20:] = 1
    with torch.no_grad():
        a = m(seq, segments=segments)[0]
        other = seq.clone()
        other[0, 256:] = torch.randint(0, 4, (256,))                  # row 0's second segment, well past the conv reach
        b = m(other, segments=segments)[0]
    assert torch.allclose(a[0, :64], b[0, :64], atol=1e-5) and not torch.allclose(a[0, 300:], b[0, 300:], atol=1e-4)


@pytest.mark.parametrize("kind", ["attention", "kron"])
def test_a_row_that_is_not_whole_positions_ends_in_a_short_one(cpu_mixer, kind):
    """Short packed rows (the organelle slice gives 20 bins against a ratio of 16) are taken, not skipped."""
    m = small(coarse_ratio=16, coarse_kind=kind)
    shake(m)
    block = m.coarse
    h = torch.randn(2, 20, 32)
    with torch.no_grad():
        out = rows(block, h)
        assert out.shape == h.shape and not torch.allclose(out, h, atol=1e-4)
        add = out - h
        assert torch.allclose(add[:, :16], add[:, :1].expand(-1, 16, -1), atol=1e-6)     # one value per position
        assert torch.allclose(add[:, 16:], add[:, 16:17].expand(-1, 4, -1), atol=1e-6)
        assert not torch.allclose(add[:, 15], add[:, 16], atol=1e-5)
        moved = h.clone()
        moved[0, 19] += 1.0                                           # the short tail's own bin moves its position
        assert not torch.allclose(rows(block, moved)[0, 16:] - moved[0, 16:], add[0, 16:], atol=1e-5)
        assert rows(block, torch.randn(1, 5, 32)).shape == (1, 5, 32)                    # shorter than one position
        with pytest.raises(ValueError):
            block(torch.randn(8, 32), torch.tensor([0, 5], dtype=torch.int32))           # segments that miss bins
    seq = torch.randint(0, 4, (2, 160))                               # 20 bins of 8 bp through the whole model
    with torch.no_grad():
        assert m(seq)[0].shape[:2] == (2, 160)


@pytest.mark.parametrize("kind", ["attention", "kron"])
def test_a_split_window_gives_the_same_outputs_with_a_coarse_block(cpu_mixer, monkeypatch, kind):
    forced_replicas(monkeypatch)
    m = small(coarse_ratio=4, coarse_kind=kind)
    shake(m)
    seq = torch.randint(0, 4, (2, 2048))
    with torch.no_grad():
        whole = m(seq)[0]
        pieces, _ = m.forward_split(seq, devices=["cpu", "cpu"], by="length")
    assert torch.allclose(G.gather_split(pieces, "logits", "cpu"), whole, atol=1e-5)


def test_what_it_refuses(cpu_mixer):
    for bad in (dict(coarse_ratio=4, coarse_after=0), dict(coarse_ratio=4, coarse_after=3),
                dict(coarse_ratio=4, coarse_kind="conv")):
        with pytest.raises(ValueError):
            small(**bad)


def test_memory_tiers_live_in_the_core_package_for_every_model():
    mixer = kron_core.blocks.kronlstm_mixer(64, 4, 0)
    per = mixer.dt_bias.shape[0] // mixer.A_log.shape[0]
    with torch.no_grad():
        mixer.A_log.zero_()
        mixer.dt_bias.zero_()
        for k, shift in ((3, 6.0), (1, 4.0), (2, 2.0)):               # memory, longest first: heads 3, 1, 2, 0
            mixer.dt_bias[k * per:(k + 1) * per] -= shift
    assert kron_core.blocks.set_memory_tiers(mixer, [(1, 234, 8192), (2, 23, 234)]) == [[3], [1, 2]]
    half = math.log(2) / (mixer.A_log.exp()[:, None] * F.softplus(mixer.dt_bias.view(4, per)))
    assert abs(float(half[3, 0]) - 234) < 0.5 and abs(float(half[1, -1]) - 234) < 0.5 and abs(float(half[2, 0]) - 23) < 0.1
    assert G.set_slow_heads is kron_core.blocks.set_slow_heads        # the genome module's name is the same function


def test_heads_per_layer_and_tiers_per_layer(monkeypatch):
    """layer_heads gives each core layer its own head count; layer_tiers names the layer of every tier, so the
    memory mix can change with depth; both are refused when they do not fit."""
    c = G.KronGenomeConfig(d_model=48, n_heads=6, n_layers=3)
    assert G.core_heads(c) == [6, 6, 6]
    assert G.core_heads(G.KronGenomeConfig(d_model=48, n_heads=6, n_layers=3, layer_heads=[6, 6, 8])) == [6, 6, 8]
    for bad in ([6, 8], [6, 6, 5], [6, 6, 0]):                        # not one per layer; not dividing 48; none
        with pytest.raises(ValueError):
            G.core_heads(G.KronGenomeConfig(d_model=48, n_heads=6, n_layers=3, layer_heads=bad))
    built = []
    real = G.BiKronLSTMBlock
    monkeypatch.setattr(G, "BiKronLSTMBlock", lambda d, h, *a, **k: built.append(h) or real(d, h, *a, **k))
    small(layer_heads=[1, 2])                                         # head dimensions 32 and 16
    assert built[:2] == [1, 2]

    seen = []
    def fake(mixer, heads, lo, hi, pick, spread, skip=()):
        seen.append((mixer, heads, lo, hi, skip))
        return [len(skip) + j for j in range(heads)]

    monkeypatch.setattr(G, "set_slow_heads", fake)

    class WithDecay(CausalMixer):
        def __init__(self, *a):
            super().__init__(*a)
            self.dt_bias = torch.nn.Parameter(torch.zeros(4))

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", WithDecay)
    m = small(layer_tiers=[[1, 1, 8000, 80000], [1, 1, 800, 8000], [0, 1, 80, 800]])
    by = {id(m.core[i].forward_mixer): i for i in (0, 1)} | {id(m.core[i].backward_mixer): i for i in (0, 1)}
    calls = sorted((by[id(x[0])], *x[1:]) for x in seen)
    # layer 0: one tier; layer 1: two tiers, the second on a head the first did not take; bases over 8-bp bins
    assert calls == [(0, 1, 10.0, 100.0, ())] * 2 + [(1, 1, 100.0, 1000.0, (0,))] * 2 + [(1, 1, 1000.0, 10000.0, ())] * 2
    with pytest.raises(ValueError):
        small(layer_tiers=[[2, 1, 800, 8000]])                        # no such layer
    with pytest.raises(ValueError):
        small(layer_tiers=[[0, 1, 800, 8000]], slow_layers=[0])       # two ways to say where
    with pytest.raises(ValueError):
        small(layer_tiers=[[0, 1, 800]])
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)


def test_frozen_heads_get_no_gradient_on_their_decays():
    mixer = kron_core.blocks.kronlstm_mixer(64, 4, 0)                 # built on CPU; never run here
    per = mixer.dt_bias.shape[0] // mixer.A_log.shape[0]
    taken = G.set_slow_heads(mixer, 1, 234.0, 8192.0)
    G.freeze_heads(mixer, taken)

    def grads():
        for p in (mixer.A_log, mixer.dt_bias, mixer.f_proj[-1].weight):
            p.grad = None
        (mixer.A_log.sum() + mixer.dt_bias.sum() + mixer.f_proj[-1].weight.sum()).backward()
        return (mixer.A_log.grad, mixer.dt_bias.grad.view(4, per), mixer.f_proj[-1].weight.grad.view(4, per, -1))

    k = taken[0]
    others = [h for h in range(4) if h != k]
    for g in grads():
        assert float(g[k].abs().sum()) == 0.0 and all(float((g[h] == 1).float().mean()) == 1.0 for h in others)
    G.freeze_heads(mixer, [others[0]])                                # called again: the frozen heads add up
    for g in grads():
        assert float(g[k].abs().sum()) == 0.0 and float(g[others[0]].abs().sum()) == 0.0
        assert float((g[others[1]] == 1).float().mean()) == 1.0
    assert len(mixer._freeze_hooks) == 3                              # the first set of hooks was taken off


def test_a_fixed_head_width_frees_the_head_count_from_the_model_width(monkeypatch):
    """head_dim: every core head has that width; the memory inside a layer is heads x head_dim wide and the stream
    between layers stays d_model, so a head count need not divide d_model and more heads are not narrower heads."""
    mixer = kron_core.blocks.kronlstm_mixer(48, 4, 0, head_dim=32)    # the vendored layer on CPU; never run here
    assert mixer.hidden_size == 48 and mixer.key_dim == mixer.value_dim == 4 * 32
    assert mixer.qkv_proj.in_features == 48 and mixer.qkv_proj.out_features == 3 * 4 * 32
    assert mixer.o_proj.in_features == 4 * 32 and mixer.o_proj.out_features == 48
    assert mixer.A_log.shape[0] == 4 and mixer.dt_bias.shape[0] % 4 == 0
    assert G.set_slow_heads(mixer, 1, 234.0, 8192.0)                  # the memory tiers still find a head's channels
    plain = kron_core.blocks.kronlstm_mixer(64, 4, 0)
    assert plain.key_dim == 64                                        # without it: d_model / heads, as before
    c = G.KronGenomeConfig(d_model=48, n_heads=6, n_layers=3, layer_heads=[5, 7, 8], head_dim=32)
    assert G.core_heads(c) == [5, 7, 8]                               # no count has to divide 48 now
    with pytest.raises(ValueError):
        G.core_heads(G.KronGenomeConfig(d_model=48, n_heads=6, n_layers=3, layer_heads=[5, 7, 8]))
    built = []
    real = G.BiKronLSTMBlock
    monkeypatch.setattr(G, "BiKronLSTMBlock", lambda *a, **k: built.append((a[1], k.get("head_dim"))) or real(*a, **k))
    m = small(layer_heads=[1, 3], head_dim=16)                        # 3 heads of 16 in a 32-wide model
    mx = m.core[1].forward_mixer                                      # the vendored layer, or the CPU stand-in
    assert built[:2] == [(1, 16), (3, 16)] and getattr(mx, "k_head_dim", getattr(mx, "head_dim", None)) == 16
    with pytest.raises(ValueError):
        small(head_dim=8)                                             # the kernels' range is 16 to 256
