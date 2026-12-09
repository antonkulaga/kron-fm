"""The stem memory: an exact k-mer table (and its convolution control of the same size) added to the stem's output
through a gain that starts at zero, so a model with it starts as the model without."""
from __future__ import annotations

import pytest
import torch

import kron_core.blocks
from kron_core.testing import CausalMixer
from kron_dna import genome as G


@pytest.fixture(autouse=True)
def cpu_mixer(monkeypatch):
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)


def small(**kw) -> G.KronGenome:
    torch.manual_seed(0)
    return G.KronGenome(G.KronGenomeConfig(**dict(dict(d_model=32, n_heads=2, n_layers=2, ff_units=64, stem_channels=8,
                                                       n_down=3, arch="v2", dropout=0.0), **kw)))


def test_a_kmer_reads_its_own_row_and_an_unknown_base_reads_none():
    m = G.KmerMemory(4, kmax=3)
    codes = torch.tensor([[0, 1, 2, 3, 4, 0, 5, 1]])                       # A C G T N A MASK C
    assert m.index(codes, 1).tolist() == [[0, 1, 2, 3, 4, 0, 4, 1]]        # 4 = the zero row of the 1-mers
    # 2-mers start at the base: AC CG GT T? ?A A? ?C C(end)
    assert m.index(codes, 2).tolist() == [[1, 6, 11, 16, 16, 16, 16, 16]]
    # 3-mers are centred: (pad)AC ACG CGT GTN TNA NA? A?C ?C(pad)
    assert m.index(codes, 3).tolist() == [[64, 0 * 16 + 1 * 4 + 2, 1 * 16 + 2 * 4 + 3, 64, 64, 64, 64, 64]]
    read = m.read(codes)
    assert read.shape == (1, 4, 8) and not read[0, :, 4].abs().sum() and not read[0, :, 6].abs().sum()
    assert torch.allclose(read[0, :, 1], m.tables[0].weight[1] + m.tables[1].weight[6] + m.tables[2].weight[6])
    soft = torch.zeros(1, 6, 8)
    soft[0, codes[0], torch.arange(8)] = 1.0
    soft[0, :, 1] = torch.tensor([0.5, 0.5, 0, 0, 0, 0])                   # a half-and-half base is unknown
    hard = codes.clone()
    hard[0, 1] = 4
    assert torch.equal(G.hard_codes(soft), hard)


@pytest.mark.parametrize("kind", ["kmer", "conv"])
def test_a_model_with_the_memory_starts_as_the_model_without(kind):
    plain, mem = small(), small(stem_memory=kind)
    keys = set(plain.state_dict())
    assert keys < set(mem.state_dict()) and all(k.startswith("stem_mem.") for k in set(mem.state_dict()) - keys)
    assert all(torch.equal(plain.state_dict()[k], mem.state_dict()[k]) for k in keys)   # the seed drew the same model
    plain.eval(), mem.eval()
    seq = torch.randint(0, 6, (2, 256))
    first = lambda o: o[0] if isinstance(o, tuple) else o
    assert torch.equal(first(plain(seq)), first(mem(seq)))
    missing, unexpected = mem.load_state_dict(plain.state_dict(), strict=False)     # as --init loads an older run
    assert not unexpected and all(k.startswith("stem_mem.") for k in missing)
    G.train_only(mem, "stem_mem")
    mem.train()
    opt = torch.optim.AdamW([p for p in mem.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        loss = first(mem(seq)).float().pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert mem.stem_mem.gain.abs().sum() > 0                                # the gain opens
    mem.eval()
    assert not torch.equal(first(plain(seq)), first(mem(seq)))
    moved = {k for k, v in mem.state_dict().items() if k in keys and not torch.equal(v, plain.state_dict()[k])}
    assert not moved


def test_the_two_arms_are_about_the_same_size():
    size = lambda m: sum(p.numel() for p in m.parameters())
    for width in (8, 96):
        a, b = size(G.stem_memory("kmer", width, 6)), size(G.stem_memory("conv", width, 6))
        assert abs(a - b) / a < (0.3 if width == 96 else 0.9), (width, a, b)
    assert size(G.stem_memory("kmer", 96, 6)) == 5466 * 96 + 2 * 96 * 96 + 96 + 96
    with pytest.raises(ValueError, match="stem_memory"):
        G.stem_memory("hash", 8, 6)
