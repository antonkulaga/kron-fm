"""``xheads_core``: named further heads read the core directly (the stem's 1-bp features plus the bin's core state,
through a fusion of their own, ``xfuse``) while the decoder and every other head stay as they were.

Registered on a trained model it adds only the fusion's and the new heads' parameters, the other outputs are the
parent's, a core-reading head does not depend on the decoder, a split window and the capped forward give the whole
forward's outputs, and ``train_only`` can train the fusion and its heads alone."""
from __future__ import annotations

import pytest
import torch

from kron_dna import evalkit as EK
from kron_dna import genome as G

from test_kron_dna_split import _restore_precision, batch_for, forced_replicas, small  # noqa: F401


def child_of(parent: G.KronGenome, heads: list, core: list, **kw) -> G.KronGenome:
    torch.manual_seed(1)
    return G.KronGenome(G.KronGenomeConfig(**{**parent.config.to_dict(), "xheads": heads, "xheads_core": core, **kw}))


@pytest.mark.parametrize("arch", ["v2", "v2l"])
def test_only_the_fusion_and_the_heads_are_new_and_the_other_outputs_stand(device, arch):
    parent = child_of(small(arch), [["genes", 4]], []).to(device).eval()
    child = child_of(parent, [["genes", 4], ["genes_c", 4]], ["genes_c"]).to(device).eval()
    missing, unexpected = child.load_state_dict(parent.state_dict(), strict=False)
    assert not unexpected and {k.split(".")[0] for k in missing} == {"xheads", "xfuse"}
    assert {k.split(".")[1] for k in missing if k.startswith("xheads.")} == {"genes_c"}
    assert parent.xfuse is None and "xfuse" in G.KronGenome.SPLIT_LOCAL and G.in_decoder("xfuse.place")
    seq, seg, ctx, extra = batch_for(2, 2048, device)
    with torch.no_grad():
        logits_p, core_p, _ = parent(seq, seg, ctx, extra)
        genes_p = parent.last_x["genes"]
        logits_c, core_c, _ = child(seq, seg, ctx, extra)
    assert torch.equal(logits_p, logits_c) and torch.equal(core_p, core_c)
    assert torch.equal(genes_p, child.last_x["genes"]) and child.last_x["genes_c"].shape == (2, 2048, 4)
    again = G.KronGenome(G.KronGenomeConfig(**child.config.to_dict()))
    again.load_state_dict(child.state_dict())                        # the config round-trips with the same keys


def test_a_core_head_does_not_read_the_decoder(device):
    m = child_of(small("v2"), [["genes", 4], ["genes_c", 4]], ["genes_c"]).to(device).train()
    seq, seg, ctx, extra = batch_for(2, 1024, device)
    m.x_active = {"genes_c"}
    m(seq, seg, ctx, extra)
    assert set(m.last_x) == {"genes_c"}
    m.last_x["genes_c"].float().pow(2).sum().backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for b in (m.up, m.up2) for p in b.parameters())
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in (m.xfuse.core.weight, m.xfuse.skip.weight))
    assert float(m.stem.weight.grad.abs().sum()) > 0 and float(m.core[0].mlp.down.weight.grad.abs().sum()) > 0
    m.zero_grad()
    m.x_active = {"genes"}                                            # the decoder's head alone: the fusion is not run
    m(seq, seg, ctx, extra)
    m.last_x["genes"].float().pow(2).sum().backward()
    assert all(p.grad is None for p in m.xfuse.parameters())


@pytest.mark.parametrize("arch", ["v2", "v2l"])
@pytest.mark.parametrize("b,length,by", [(2, 2048, "length"), (4, 1024, None)])
def test_split_window_gives_the_unsplit_outputs(device, monkeypatch, arch, b, length, by):
    forced_replicas(monkeypatch)
    m = child_of(small(arch), [["genes", 4], ["genes_c", 4, 8]], ["genes_c"]).to(device).eval()
    with torch.no_grad():
        m.xfuse.place.normal_()                                       # zero at the start: make the place count
    seq, seg, ctx, extra = batch_for(b, length, device)
    with torch.no_grad():
        m(seq, seg, ctx, extra)
        want = {k: v.clone() for k, v in m.last_x.items()}
        pieces, _ = m.forward_split(seq, seg, ctx, extra, devices=[device, device], by=by)
    for n, res in (("genes", 1), ("genes_c", 8)):
        got = torch.zeros_like(want[n])
        for p in pieces:
            got[p.rows, p.start // res:p.end // res] = p.x[n].to(device)
        assert torch.allclose(got, want[n], rtol=1e-4, atol=1e-5), n


def test_capped_forward_equals_the_whole_forward(monkeypatch):
    import kron_core.blocks
    from kron_core.testing import CausalMixer
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    m = child_of(small("v2"), [["genes", 4], ["genes_c", 4]], ["genes_c"]).eval()
    with torch.no_grad():
        m.xfuse.place.normal_()
    L, span = 2048, (512, 1024)
    seq = torch.randint(0, 5, (L,), generator=torch.Generator().manual_seed(0))
    ctx = torch.zeros(1, dtype=torch.long)
    m.x_span = span
    with torch.no_grad():
        m(seq[None], torch.zeros(1, L // 16, dtype=torch.long), ctx)
        whole = {k: v.clone() for k, v in m.last_x.items()}
        got = EK.forward_capped(m, seq, ctx, span, chunk=256)
    assert set(whole) == {"genes", "genes_c"}
    for k in whole:
        assert torch.allclose(got[k], whole[k], rtol=1e-5, atol=1e-4), (k, float((got[k] - whole[k]).abs().max()))


def test_refused_where_it_cannot_work_and_train_only_names_it(device):
    with pytest.raises(ValueError, match="must name heads"):
        child_of(small("v2"), [["genes", 4]], ["other"])
    with pytest.raises(ValueError, match="decoder 'unet'"):
        child_of(small("v2"), [["genes", 4]], ["genes"], decoder="fuse")
    m = child_of(small("v2"), [["genes", 4], ["genes_c", 4]], ["genes_c"]).to(device)
    frozen, trained = G.train_only(m, "xfuse,xheads.genes_c")
    on = {n.split(".")[0] if not n.startswith("xheads.") else ".".join(n.split(".")[:2])
          for n, p in m.named_parameters() if p.requires_grad}
    assert on == {"xfuse", "xheads.genes_c"} and trained > 0 and frozen > trained
    x = torch.zeros(1, m.config.stem_channels, 64, device=device)
    m.x_active = None
    with pytest.raises(ValueError, match="reads the core"):           # a forward path that gives no core features
        m.run_xheads(x)


def test_core_heads_train_alone_through_genome_train(genomes, tmp_path, monkeypatch):
    """A parent with a decoder-path head, then --xhead-core on a new copy of it with --train-only: whole and split,
    the run trains, only the fusion and the new head differ from the parent, and the checkpoint records the option."""
    import test_kron_dna_xheads_cli as XT
    from test_kron_dna_multigenome import run
    from test_kron_dna_split import make_recipe_data, real_model_cpu, recipe
    nd = make_recipe_data(genomes)
    real_model_cpu(monkeypatch)
    from kron_dna import cli
    store = XT.make_store(tmp_path, genomes["hgt"])
    base = recipe(nd, "v2") + ["--tokens-per-step", "4096", "--eval-every", "3", "--xhead", f"dnase:{store}"]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "parent", base + ["--curriculum", "2048:3"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    parent = torch.load(tmp_path / "parent" / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
    child = base + ["--curriculum", "2048:6", "--init", str(tmp_path / "parent" / "checkpoint.pt"), "--start-step", "3",
                    "--xhead", f"dnase_c:{store}", "--xhead-core", "dnase_c", "--train-only", "xfuse,xheads.dnase_c"]
    for tag, extra in (("whole", []), ("split", ["--split-cards", "2"])):
        res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / tag, child + extra)
        assert res.exit_code == 0, res.output + repr(res.exception)
        ck = torch.load(tmp_path / tag / "checkpoint.pt", map_location="cpu", weights_only=False)
        assert ck["config"]["xheads_core"] == ["dnase_c"]
        new = {k for k in ck["model"] if k not in parent}
        assert new and all(k.startswith(("xfuse.", "xheads.dnase_c.")) for k in new)
        assert all(torch.equal(v, ck["model"][k]) for k, v in parent.items()), tag
        fresh = G.KronGenome(G.KronGenomeConfig(**ck["config"])).state_dict()
        assert not torch.equal(ck["model"]["xfuse.core.weight"], torch.zeros_like(ck["model"]["xfuse.core.weight"]))
        assert set(fresh) == set(ck["model"])


from test_kron_dna_multigenome import genomes  # noqa: E402,F401  (a fixture)
