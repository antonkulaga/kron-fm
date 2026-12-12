"""``KronGenomeConfig.xhead_pres``: a binned head that also reads single bases before they are averaged.

It starts as the checkpoint's head, sees what the bin's mean cannot (where in the bin a signal sits, and a single
strong base), trains alone, and is rebuilt from the config.
"""
from __future__ import annotations

import pytest
import torch

from kron_dna import genome as G

from test_kron_dna_split import batch_for, small  # noqa: F401
from test_kron_dna_xheads import kron_heads

HEADS = [["dnase", 5, 16], ["chip", 7, 16], ["splice", 4]]


def test_a_head_with_single_bases_starts_as_the_plain_one_and_sees_inside_a_bin(device):
    parent = small("v2")
    plain = kron_heads(parent, HEADS, xhead_layers=1).to(device).eval()
    m = kron_heads(parent, HEADS, xhead_layers=1, xhead_pres=[["chip", 32]]).to(device)
    missing, unexpected = m.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("xheads.chip.pre.") for k in missing)
    seq, seg, ctx, extra = batch_for(2, 1024, device)
    m.eval()
    with torch.no_grad():
        plain(seq, seg, ctx, extra)
        m(seq, seg, ctx, extra)
        for n in ("dnase", "chip", "splice"):                          # zero at the start: the plain model's outputs
            assert torch.equal(m.last_x[n], plain.last_x[n]), n
        torch.nn.init.normal_(m.xheads["chip"].pre.out.weight, std=0.5)
        m(seq, seg, ctx, extra)
        assert not torch.allclose(m.last_x["chip"], plain.last_x["chip"]) and m.last_x["chip"].shape == plain.last_x["chip"].shape
        assert torch.equal(m.last_x["dnase"], plain.last_x["dnase"])
    # what the mean cannot tell: two inputs with the same bin means, one of them with a single strong base
    pre = G.BinPre(8, 16, 16, 3).to(device).eval()
    torch.nn.init.normal_(pre.out.weight, std=0.5)
    flat = torch.ones(1, 8, 64, device=device)
    spike = flat.clone()
    spike[0, :, 16:32] = 0.0
    spike[0, 0, 20] = 8.0 * 16                                          # bin 1 holds one base: channel 0's mean is 8,
    spike[0, 1:, 20] = 16.0                                             # the others' 1, exactly as in ``even``
    even = flat.clone()
    even[0, 0, 16:32] = 8.0
    assert torch.allclose(torch.nn.functional.avg_pool1d(spike, 16), torch.nn.functional.avg_pool1d(even, 16))
    with torch.no_grad():
        a, b = pre(spike), pre(even)
    assert a.shape == (1, 3, 4) and not torch.allclose(a[..., 1], b[..., 1]) and torch.allclose(a[..., 3], b[..., 3])
    # only the new part trains under --train-only xheads.NAME.pre
    frozen, trained = G.train_only(m, "xheads.chip.pre")
    assert trained == sum(p.numel() for p in m.xheads["chip"].pre.parameters()) and frozen > trained
    m.train()
    m(seq, seg, ctx, extra)
    m.last_x["chip"].pow(2).sum().backward()
    assert float(m.xheads["chip"].pre.down.weight.grad.abs().sum()) > 0
    assert all(p.grad is None for n, p in m.xheads.named_parameters() if ".pre." not in n)
    again = G.KronGenome(G.KronGenomeConfig(**m.config.to_dict()))
    again.load_state_dict(m.state_dict())                              # the config rebuilds it
    assert G.KronGenomeConfig(**{k: v for k, v in m.config.to_dict().items() if k != "xhead_pres"}).xhead_pres == []
    for bad in ([["splice", 32]], [["nope", 32]], [["chip", 8]], [["chip", 32], ["chip", 32]]):   # per base; unknown; narrow; twice
        with pytest.raises(ValueError, match="xhead_pres"):
            kron_heads(parent, HEADS, xhead_layers=1, xhead_pres=bad)


def test_single_bases_train_alone_through_genome_train(genomes, tmp_path, monkeypatch):
    """A parent with a binned track head, then --xhead-pre on it with --init and --train-only xheads.NAME.pre: the
    run trains, only the new part is new and nothing of the parent moved, and the checkpoint's config rebuilds it."""
    import test_kron_dna_xheads_cli as XT
    from test_kron_dna_multigenome import run
    from test_kron_dna_split import make_recipe_data, real_model_cpu, recipe
    nd = make_recipe_data(genomes)
    real_model_cpu(monkeypatch)
    from kron_dna import cli
    store = XT.make_store(tmp_path, genomes["hgt"])
    base = recipe(nd, "v2") + ["--tokens-per-step", "4096", "--eval-every", "3", "--xhead", f"chip:{store}",
                               "--xhead-bin", "chip=128"]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "parent", base + ["--curriculum", "2048:3"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    parent = torch.load(tmp_path / "parent" / "checkpoint.pt", map_location="cpu", weights_only=False)
    child = base + ["--curriculum", "2048:6", "--init", str(tmp_path / "parent" / "checkpoint.pt"), "--start-step", "3",
                    "--train-only", "xheads.chip.pre"]
    assert parent["config"]["xheads"] == [["chip", parent["config"]["xheads"][0][1], 128]]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "pre", child + ["--xhead-pre", "chip=16"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    ck = torch.load(tmp_path / "pre" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["config"]["xhead_pres"] == [["chip", 16]]
    new = {k for k in ck["model"] if k not in parent["model"]}
    assert new and all(k.startswith("xheads.chip.pre.") for k in new)
    assert all(torch.equal(v, ck["model"][k]) for k, v in parent["model"].items())
    assert float(ck["model"]["xheads.chip.pre.out.weight"].abs().sum()) > 0                 # it learned something
    G.KronGenome(G.KronGenomeConfig(**ck["config"])).load_state_dict(ck["model"])
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "bad", child + ["--xhead-pre", "chip=wide"])
    assert res.exit_code != 0


from test_kron_dna_multigenome import genomes  # noqa: E402,F401  (a fixture)
