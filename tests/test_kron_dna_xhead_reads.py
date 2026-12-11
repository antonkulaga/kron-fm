"""``KronGenomeConfig.xhead_reads``: a head that also reads other heads' outputs for the same sequence.

It starts as the checkpoint's head, learns from its sources without teaching them, runs its sources itself when they
are not asked for, and has a control of equal size that reads no source.
"""
from __future__ import annotations

import pytest
import torch

from kron_dna import genome as G

from test_kron_dna_split import batch_for, small  # noqa: F401
from test_kron_dna_xheads import kron_heads

HEADS = [["dnase", 5, 16], ["atac", 3, 16], ["chip", 7, 16], ["splice", 4]]


def test_a_reading_head_starts_as_the_plain_one_and_learns_from_its_sources(device):
    parent = small("v2")
    plain = kron_heads(parent, HEADS, xhead_layers=1).to(device).eval()
    m = kron_heads(parent, HEADS, xhead_layers=1, xhead_reads=[["chip", ["dnase", "atac"], 32]]).to(device)
    missing, unexpected = m.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("xheads.chip.reader.") for k in missing)
    assert m.xheads["chip"].reader.fc1.in_channels == m.xheads["chip"].local.in_channels + 8
    seq, seg, ctx, extra = batch_for(2, 1024, device)
    m.eval()
    with torch.no_grad():
        plain(seq, seg, ctx, extra)
        m(seq, seg, ctx, extra)
        for n in ("dnase", "atac", "chip", "splice"):                  # zero at the start: every output the plain model's
            assert torch.equal(m.last_x[n], plain.last_x[n]), n
        m.x_active = {"chip"}                                          # the sources run for it and are not returned
        m(seq, seg, ctx, extra)
        assert set(m.last_x) == {"chip"} and torch.equal(m.last_x["chip"], plain.last_x["chip"])
        torch.nn.init.normal_(m.xheads["chip"].reader.fc2.weight, std=0.5)
        m(seq, seg, ctx, extra)
        moved = m.last_x["chip"].clone()
        assert not torch.allclose(moved, plain.last_x["chip"])
        m.xheads["dnase"].local.bias.add_(3.0 * torch.arange(5, device=device))   # another DNase prediction: another ChIP
        m(seq, seg, ctx, extra)
        assert not torch.allclose(m.last_x["chip"], moved)
    # only the reader trains under --train-only xheads.NAME.reader, and the sources get no gradient from it
    m.x_active = None
    frozen, trained = G.train_only(m, "xheads.chip.reader")
    assert trained == sum(p.numel() for p in m.xheads["chip"].reader.parameters()) and frozen > trained
    m.train()
    m(seq, seg, ctx, extra)
    m.last_x["chip"].pow(2).sum().backward()
    assert float(m.xheads["chip"].reader.fc1.weight.grad.abs().sum()) > 0
    assert all(p.grad is None for n, p in m.xheads.named_parameters() if ".reader." not in n)
    again = G.KronGenome(G.KronGenomeConfig(**m.config.to_dict()))
    again.load_state_dict(m.state_dict())                              # the config rebuilds it
    assert G.KronGenomeConfig(**{k: v for k, v in m.config.to_dict().items() if k != "xhead_reads"}).xhead_reads == []


def test_the_control_reads_no_source_and_wrong_requests_are_refused(device):
    parent = small("v2")
    c = kron_heads(parent, HEADS, xhead_layers=1, xhead_reads=[["chip", [], 32]]).to(device).eval()
    assert c.xheads["chip"].reader.norm_src is None and c.xheads["chip"].reader.fc1.in_channels == c.xheads["chip"].local.in_channels
    seq, seg, ctx, extra = batch_for(2, 1024, device)
    with torch.no_grad():
        torch.nn.init.normal_(c.xheads["chip"].reader.fc2.weight, std=0.5)
        c.x_active = {"chip"}
        c(seq, seg, ctx, extra)
        before = c.last_x["chip"].clone()
        c.xheads["dnase"].local.bias.add_(3.0)                         # nothing of DNase reaches the control
        c(seq, seg, ctx, extra)
        assert torch.equal(c.last_x["chip"], before)
    for bad in ([["chip", ["splice"], 32]],                            # another bin
                [["chip", ["chip"], 32]], [["nope", [], 32]], [["chip", ["nope"], 32]],
                [["chip", [], 32], ["chip", [], 32]],
                [["chip", ["dnase"], 32], ["dnase", [], 32]]):         # a source that reads
        with pytest.raises(ValueError, match="xhead_reads"):
            kron_heads(parent, HEADS, xhead_layers=1, xhead_reads=bad)


def test_a_reader_trains_alone_through_genome_train(genomes, tmp_path, monkeypatch):
    """A parent with two track heads, then --xhead-read on one of them with --init and --train-only xheads.NAME.reader: the run
    trains, only the reader is new and nothing of the parent moved, and the checkpoint's config rebuilds it."""
    import test_kron_dna_xheads_cli as XT
    from test_kron_dna_multigenome import run
    from test_kron_dna_split import make_recipe_data, real_model_cpu, recipe
    nd = make_recipe_data(genomes)
    real_model_cpu(monkeypatch)
    from kron_dna import cli
    store = XT.make_store(tmp_path, genomes["hgt"])
    base = recipe(nd, "v2") + ["--tokens-per-step", "4096", "--eval-every", "3", "--xhead", f"dnase:{store}",
                               "--xhead", f"chip:{store}"]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "parent", base + ["--curriculum", "2048:3"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    parent = torch.load(tmp_path / "parent" / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
    child = base + ["--curriculum", "2048:6", "--init", str(tmp_path / "parent" / "checkpoint.pt"), "--start-step", "3",
                    "--train-only", "xheads.chip.reader"]
    for tag, spec in (("reads", "chip=dnase:16"), ("control", "chip=:16")):
        res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / tag, child + ["--xhead-read", spec])
        assert res.exit_code == 0, res.output + repr(res.exception)
        ck = torch.load(tmp_path / tag / "checkpoint.pt", map_location="cpu", weights_only=False)
        assert ck["config"]["xhead_reads"] == [["chip", ["dnase"] if tag == "reads" else [], 16]]
        new = {k for k in ck["model"] if k not in parent}
        assert new and all(k.startswith("xheads.chip.reader.") for k in new)
        assert all(torch.equal(v, ck["model"][k]) for k, v in parent.items()), tag
        assert float(ck["model"]["xheads.chip.reader.fc2.weight"].abs().sum()) > 0          # it learned something
        G.KronGenome(G.KronGenomeConfig(**ck["config"])).load_state_dict(ck["model"])
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "bad", child + ["--xhead-read", "chip=nope"])
    assert res.exit_code != 0


from test_kron_dna_multigenome import genomes  # noqa: E402,F401  (a fixture)
