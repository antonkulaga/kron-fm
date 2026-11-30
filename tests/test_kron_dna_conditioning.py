"""Conditioning on a cell type: the context vector carried into later core layers (``context_layers``), the cell
range of the context table, and a conditioned head's targets (``xheads.for_cells``)."""
from __future__ import annotations

import pytest
import torch

import kron_core.blocks
from kron_core.testing import CausalMixer
from kron_dna import genome as G
from kron_dna import xheads as X
from test_kron_dna_split import forced_replicas  # noqa: F401


@pytest.fixture
def cpu_mixer(monkeypatch):
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)


def small(**kw) -> G.KronGenome:
    torch.manual_seed(0)
    return G.KronGenome(G.KronGenomeConfig(**dict(dict(d_model=32, n_heads=2, n_layers=3, ff_units=64, stem_channels=8,
                                                       n_down=3, arch="v2", n_contexts=G.CONTEXT_RANGES["cell"][0] + 5),
                                                  **kw))).eval()


def shake(m: G.KronGenome) -> None:
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        m.context.weight.copy_(torch.randn(m.context.weight.shape, generator=g) * 0.5)
        for lin in getattr(m, "context_deep", {}).values():
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * 0.3)


def test_deep_context_starts_at_zero_and_then_tells_cell_types_apart(cpu_mixer):
    seq = torch.randint(0, 4, (2, 256), generator=torch.Generator().manual_seed(2))
    cell = G.CONTEXT_RANGES["cell"][0]
    plain, deep = small(), small(context_layers=[1, 2])
    assert sorted(deep.context_deep) == ["1", "2"]
    deep.load_state_dict(plain.state_dict(), strict=False)            # an older checkpoint fits; the maps are new
    ids = torch.tensor([[64, cell + 1], [64, cell + 3]])
    with torch.no_grad():
        assert torch.equal(plain(seq, context=ids)[0], deep(seq, context=ids)[0])      # zero maps: the same model
        shake(deep)
        plain.load_state_dict(deep.state_dict(), strict=False)        # the same table, without the deep maps
        a, b = deep(seq, context=ids)[0], deep(seq, context=ids.flip(0))[0]
        assert not torch.allclose(a, b, atol=1e-4)                    # the cell type changes the output
        assert torch.allclose(a[0], deep(seq[:1], context=ids[:1])[0][0], atol=1e-5)   # a row has its own vector
        assert not torch.allclose(a, plain(seq, context=ids)[0], atol=1e-4)            # and the deep maps add to it
        none = torch.tensor([[64, -1], [64, -1]])                     # no cell type given: a valid input
        assert torch.isfinite(deep(seq, context=none)[0]).all()


def test_a_split_window_carries_the_deep_context(cpu_mixer, monkeypatch):
    forced_replicas(monkeypatch)
    m = small(context_layers=[2])
    shake(m)
    seq = torch.randint(0, 4, (2, 512), generator=torch.Generator().manual_seed(3))
    ids = torch.tensor([[64, 257], [65, 259]])
    with torch.no_grad():
        whole = m(seq, context=ids)[0]
        pieces, _ = m.forward_split(seq, context=ids, devices=["cpu", "cpu"])
    assert torch.allclose(G.gather_split(pieces, "logits", "cpu"), whole, atol=1e-5)


def test_what_deep_context_refuses(cpu_mixer):
    with pytest.raises(ValueError):
        small(context_layers=[3])                                     # the core has layers 0 to 2
    with pytest.raises(ValueError):
        small(context_layers=[1], n_contexts=0)
    m = small(context_layers=[1])
    with pytest.raises(ValueError):                                   # a caller that forgot the vectors
        m.run_core(torch.zeros(1, 8, 32), torch.tensor([0, 8], dtype=torch.int32))


def test_a_conditioned_head_is_scored_on_the_channels_of_the_windows_cell():
    g = torch.Generator().manual_seed(4)
    want = torch.randint(0, 255, (2, 16, 6), generator=g).to(torch.uint8)      # 3 cells x 2 assays, channel = 2 * cell + assay
    consts = (torch.linspace(4, 6, 6), torch.linspace(1, 2, 6), torch.tensor([False, True] * 3))
    ok = torch.ones(2, 16)
    channels = torch.tensor([[4, 5], [0, -1]])                        # window 0: cell 2; window 1: cell 0, no RNA track
    got, picked, has = X.for_cells(want, consts, channels)
    assert got.shape == (2, 16, 2) and torch.equal(got[0], want[0, :, 4:6]) and torch.equal(got[1, :, 0], want[1, :, 0])
    assert has.tolist() == [[True, True], [True, False]]
    y, _ = X.binned_targets(got, ok, picked, 4)
    full, _ = X.binned_targets(want, ok, consts, 4)
    assert torch.allclose(y[0], full[0, :, 4:6]) and torch.allclose(y[1, :, 0], full[1, :, 0])   # its own constants
    pred = torch.randn(2, 4, 2, generator=g)
    loss = X.head_loss(pred, got, ok, picked, bin=4, cmask=has)
    pred2 = pred.clone()
    pred2[1, :, 1] += 5.0                                             # the assay window 1's cell lacks counts nothing
    assert torch.isfinite(loss) and torch.allclose(loss, X.head_loss(pred2, got, ok, picked, bin=4, cmask=has))
    cells = torch.rand(2, 4, 6, 2, generator=g)                       # a pre-binned store's [B, cells, T, k]
    assert torch.equal(X.for_cells(cells, consts, channels)[0][0], cells[0, :, 4:6])


def test_the_evaluation_paths_carry_the_deep_context(cpu_mixer):
    """The cores built outside ``forward`` (the JEPA evaluation's, the capped one of the track evaluation) give the
    deep maps the same context rows as ``forward`` does: they ran without them and raised."""
    from kron_dna import evalkit, jepa_eval

    seq = torch.randint(0, 4, (1, 256), generator=torch.Generator().manual_seed(4))
    plain, deep = small(), small(context_layers=[1, 2])
    shake(deep)
    with torch.no_grad():
        for p in deep.context_deep.parameters():
            p.copy_(torch.randn(p.shape, generator=torch.Generator().manual_seed(5)) * 0.3)
        plain.load_state_dict(deep.state_dict(), strict=False)
        a, _ = jepa_eval.core_of(deep, seq)
        b = evalkit.core_capped(deep, seq[0], None, 256)
        assert torch.allclose(a, b, atol=1e-5)                        # both: nuclear context, the same deep maps
        assert not torch.allclose(a, jepa_eval.core_of(plain, seq)[0], atol=1e-4)      # and the maps take part
