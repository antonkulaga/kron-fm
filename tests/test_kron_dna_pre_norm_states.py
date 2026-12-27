"""The DNA encoder's last layer before its final normalisation (where a JEPA predictor may read, --pred-reads pre)."""
from __future__ import annotations

import pytest
import torch

import kron_core.blocks
from kron_core.testing import CausalMixer
from kron_dna import genome as G
from kron_dna import jtrack as J


@pytest.fixture
def cpu_mixer(monkeypatch):
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)


def test_the_usual_state_is_the_final_norm_of_the_state_before_it(cpu_mixer):
    torch.manual_seed(0)
    model = G.KronGenome(G.KronGenomeConfig(d_model=32, n_heads=2, n_layers=2, ff_units=64, stem_channels=8,
                                            n_down=3, arch="v2")).eval()
    with torch.no_grad():
        model.core_norm.weight.mul_(1.7)                     # make the normalisation visible
        seq = torch.randint(0, 4, (2, 64))
        post, pre = J.dna_states(model, seq), J.dna_states(model, seq, norm=False)
        assert pre.shape == post.shape and not torch.allclose(pre, post)
        assert torch.allclose(model.core_norm(pre), post, atol=1e-6)
