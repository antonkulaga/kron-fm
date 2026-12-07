"""genome-train --freeze-core and --init-fresh: a trained core is kept as it is while a fresh readout (the
convolutional decoder or the fused layer) and fresh heads train on it. The frozen part takes no gradient, runs in
inference mode and comes out of training bit-identical; the named parts of the checkpoint are not loaded; the fused
layer accepts a model whose conv tower holds a recurrent block, keeping the encoder's block only."""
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
                                                       n_down=3, arch="v2", dropout=0.1), **kw)))


FROZEN = ("stem.", "down.", "core.", "core_norm.", "inter.enc")


@pytest.mark.parametrize("decoder", ["unet", "fuse"])
def test_only_the_readout_and_its_heads_move(decoder):
    m = small(decoder=decoder, inter_levels=[2], xheads=[["genes", 3, 1]])
    for p in m.parameters():                      # zero-initialised maps would hide a part from the gradient
        if p.dim() and not p.abs().sum():
            torch.nn.init.normal_(p, std=0.02)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    frozen, trained = G.freeze_core(m)
    assert frozen > 0 and trained > 0 and frozen + trained == sum(p.numel() for p in m.parameters())
    m.train()
    assert not m.core.training and not m.down.training and not m.stem.training and not m.inter["enc2"].training
    assert m.head.training and m.xheads.training and (m.fuse if decoder == "fuse" else m.up).training
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.1)
    seq = torch.randint(0, 4, (2, 256))
    for _ in range(2):
        out = m(seq)
        logits = out[0] if isinstance(out, tuple) else out
        loss = logits.float().pow(2).mean() + sum(v.float().pow(2).mean() for v in m.last_x.values())
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = m.state_dict()
    moved = {k for k in before if not torch.equal(before[k], after[k])}
    assert not [k for k in moved if k.startswith(FROZEN)], "a frozen tensor moved"
    assert all(G.reads_core(k) for k in moved)
    assert any(k.startswith("head.") for k in moved) and any(k.startswith("xheads.genes.") for k in moved)
    assert any(k.startswith("fuse." if decoder == "fuse" else "up.") for k in moved)
    m.eval()
    a = m(seq)
    m.train()                                     # the frozen part has no dropout: with the readout's own off too,
    for mod in m.modules():                       # training mode gives the inference output
        if isinstance(mod, torch.nn.Dropout):
            mod.eval()
    b = m(seq)
    first = lambda o: o[0] if isinstance(o, tuple) else o
    assert torch.allclose(first(a), first(b), atol=1e-6)


def test_fused_layer_takes_a_tower_with_a_recurrent_block():
    unet = small(inter_levels=[2])
    fuse = small(decoder="fuse", inter_levels=[2])
    assert set(unet.inter) == {"enc2", "dec2"} and set(fuse.inter) == {"enc2"}
    state = {k: v for k, v in unet.state_dict().items() if k not in G.fresh_keys("decoder,heads", unet.state_dict())[0]}
    missing, unexpected = fuse.load_state_dict(state, strict=False)
    assert not unexpected and all(G.reads_core(k) for k in missing)
    seq = torch.randint(0, 4, (1, 256))
    unet.eval(), fuse.eval()
    xa, sa = unet.encode(seq)
    xb, sb = fuse.encode(seq)
    assert torch.equal(xa, xb) and all(torch.equal(p, q) for p, q in zip(sa, sb))
    with pytest.raises(ValueError, match="inter_parallel"):
        small(decoder="fuse", inter_levels=[2], inter_parallel=True)


def test_fresh_parts_are_named_by_whole_words():
    m = small(inter_levels=[2], xheads=[["genes", 3, 1], ["genes2", 2, 1]])
    keys = list(m.state_dict())
    hit, stray = G.fresh_keys("decoder, xheads.genes, nothing", keys)
    assert stray == ["nothing"]
    assert any(k.startswith("xheads.genes.") for k in hit) and not any(k.startswith("xheads.genes2.") for k in hit)
    assert {k.split(".")[0] for k in hit} == {"up", "up2", "skip_proj", "skip_scale", "inter", "xheads"}
    assert not any(k.startswith("inter.enc") for k in hit) and any(k.startswith("inter.dec") for k in hit)
    heads, _ = G.fresh_keys("heads", keys)
    assert {k.split(".")[0] for k in heads} == {"head", "xheads"}


def test_a_core_goes_into_a_fresh_decoder_and_a_fresh_fused_layer(genomes, tmp_path, monkeypatch):
    """The decoder test's three steps through genome-train: a parent with the convolutional decoder and a recurrent
    block in its tower; then, from its checkpoint, a fresh decoder and a fresh fused layer, each with fresh heads,
    trained on the frozen core. The frozen tensors of both children equal the parent's bit for bit, the fresh parts
    do not carry the parent's weights, and a resume without the option is refused."""
    from test_kron_dna_split import make_recipe_data, real_model_cpu, recipe
    from test_kron_dna_multigenome import run
    nd = make_recipe_data(genomes)
    real_model_cpu(monkeypatch)
    from kron_dna import cli
    args = recipe(nd, "v2") + ["--tokens-per-step", "4096", "--eval-every", "3", "--inter-levels", "3"]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "parent", args + ["--curriculum", "2048:3"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    parent = torch.load(tmp_path / "parent" / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
    assert any(k.startswith("inter.dec3") for k in parent)
    for decoder in ("unet", "fuse"):
        out = tmp_path / decoder
        extra = ["--curriculum", "2048:3", "--init", str(tmp_path / "parent" / "checkpoint.pt"), "--decoder", decoder,
                 "--init-fresh", "decoder,heads", "--freeze-core"]
        res, _ = run(cli, monkeypatch, genomes["root"], out, args + extra)
        assert res.exit_code == 0, res.output + repr(res.exception)
        text = " ".join(res.output.split())
        assert "--freeze-core:" in text and "--init-fresh: not loaded" in text
        ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
        child = ck["model"]
        assert ck["run_record"]["freeze_core"] is True
        assert sorted(ck["run_record"]["init_from"]["fresh"])
        kept = [k for k in child if not G.reads_core(k)]
        assert any(k.startswith("core.") for k in kept) and any(k.startswith("inter.enc3") for k in kept)
        differ = [k for k in kept if k in parent and not torch.equal(child[k], parent[k])]
        assert not differ, f"frozen tensors moved or were not loaded: {differ[:6]}"
        assert not [k for k in kept if k not in parent]
        fresh = [k for k in child if G.reads_core(k) and k in parent and child[k].dim() >= 2]
        assert fresh and not [k for k in fresh if torch.equal(child[k], parent[k])]
        if decoder == "fuse":
            assert any(k.startswith("fuse.") for k in child) and not any(k.startswith(("up.", "inter.dec")) for k in child)
        res, _ = run(cli, monkeypatch, genomes["root"], out, args + extra[:-1] + ["--curriculum", "2048:5"])
        assert res.exit_code != 0 and "--freeze-core" in " ".join((res.output + repr(res.exception)).split())


from test_kron_dna_multigenome import genomes  # noqa: E402,F401  (a fixture)
