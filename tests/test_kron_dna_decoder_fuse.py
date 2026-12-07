"""config decoder "fuse": no decoder half. Each base's features are the stem's 1-bp features plus its bin's core
state plus a term for its place in the bin; the model is smaller, what read the decoder's output reads this, a piece
of a window gives the same features as the whole, and the option is refused where it cannot work."""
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
                                                       n_down=3, arch="v2"), **kw)))


def test_no_decoder_modules_and_a_smaller_model():
    unet, fuse = small(), small(decoder="fuse")
    assert hasattr(unet, "up") and not hasattr(fuse, "up") and not hasattr(fuse, "up2") and not hasattr(fuse, "skip_proj")
    assert isinstance(fuse.fuse, G.BaseFusion) and fuse.fuse.bin == 8 and unet.fuse is None
    assert fuse.n_parameters() < unet.n_parameters()
    assert "fuse" in G.KronGenome.SPLIT_LOCAL
    seq = torch.randint(0, 4, (2, 256))
    seg = torch.zeros(2, 32, dtype=torch.long)
    out = fuse(seq, seg, None)
    logits = out[0] if isinstance(out, tuple) else out
    assert logits.shape[:2] == (2, 256) and logits.shape[-1] == 4
    logits.float().sum().backward()
    for name in ("skip.weight", "core.weight", "place"):              # the stem's features, the core and the place
        g = dict(fuse.fuse.named_parameters())[name].grad
        assert g is not None and float(g.abs().sum()) > 0, name
    assert float(fuse.core[0].mlp.down.weight.grad.abs().sum()) > 0          # the core is trained through it
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in fuse.down.parameters())   # and the stem


def test_fusion_adds_the_bin_state_and_the_place_and_cuts_cleanly():
    torch.manual_seed(1)
    f = G.BaseFusion(d_model=6, width=4, bin=8)
    with torch.no_grad():
        f.place.copy_(torch.randn(4, 8))
    x, stem = torch.randn(1, 6, 5), torch.randn(1, 4, 40)
    whole = f(x, stem)
    assert whole.shape == (1, 4, 40)
    # by hand, base 19 (bin 2, place 3)
    want = torch.nn.functional.gelu(f.skip(stem)[0, :, 19] + f.core(x)[0, :, 2] + f.place[:, 3])
    assert torch.allclose(whole[0, :, 19], want, atol=1e-6)
    # a piece cut on bin edges gives the same features as the whole: bins 1..3, bases 8..32
    assert torch.allclose(f(x[..., 1:4], stem[..., 8:32]), whole[..., 8:32], atol=1e-6)
    # the place term tells two bases of one bin apart even when the stem says the same of both
    flat = f(x, torch.zeros(1, 4, 40))
    assert not torch.allclose(flat[0, :, 16], flat[0, :, 17])
    with pytest.raises(ValueError):
        f(x, stem[..., :39])


def test_refused_where_it_cannot_work():
    for bad in (dict(decoder="none"), dict(decoder="fuse", arch="v1"), dict(decoder="fuse", inter_levels=[1], local_span=8, inter_parallel=True),
                dict(decoder="fuse", bin_convs=1)):
        with pytest.raises(ValueError):
            small(**bad)


def test_training_runs_without_a_decoder_whole_and_split(genomes, tmp_path, monkeypatch):
    """genome-train --decoder fuse through the long runs' recipe (tracks, a further genome, mito, hidden-state
    loss), unsplit and with the window split in two pieces: both train and write a checkpoint without decoder
    weights."""
    from test_kron_dna_split import make_recipe_data, real_model_cpu, recipe
    from test_kron_dna_multigenome import run
    nd = make_recipe_data(genomes)
    real_model_cpu(monkeypatch)
    from kron_dna import cli
    args = recipe(nd, "v2") + ["--tokens-per-step", "4096", "--eval-every", "3", "--curriculum", "2048:3",
                               "--decoder", "fuse"]
    for tag, extra in (("whole", []), ("split", ["--split-cards", "2"])):
        res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / tag, args + extra)
        assert res.exit_code == 0, res.output + repr(res.exception)
        ck = torch.load(tmp_path / tag / "checkpoint.pt", map_location="cpu", weights_only=False)
        keys = list(ck["model"])
        assert any(k.startswith("fuse.") for k in keys) and not any(k.startswith(("up.", "up2.", "skip_proj")) for k in keys)
        assert ck["config"]["decoder"] == "fuse"


from test_kron_dna_multigenome import genomes  # noqa: E402,F401  (a fixture)
