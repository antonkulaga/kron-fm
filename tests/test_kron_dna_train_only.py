"""genome-train --train-only: a gradient only to the named parameters (one head, the heads, the readout), everything
else bit-identical after training and in inference mode; a name that matches nothing is refused; a resume must give
the same list."""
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


@pytest.mark.parametrize("spec, moves", [("head", ("head.",)), ("xheads.genes", ("xheads.genes.",)),
                                         ("heads", ("head.", "xheads.")), ("decoder,head", ("fuse.", "head."))])
def test_only_the_named_parameters_move(spec, moves):
    m = small(decoder="fuse", inter_levels=[2], xheads=[["genes", 3, 1], ["genes2", 2, 1]])
    for p in m.parameters():                      # zero-initialised maps would hide a part from the gradient
        if p.dim() and not p.abs().sum():
            torch.nn.init.normal_(p, std=0.02)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    frozen, trained = G.train_only(m, spec)
    assert frozen > 0 and trained > 0 and frozen + trained == sum(p.numel() for p in m.parameters())
    m.train()
    assert not m.core.training and not m.down.training and not m.stem.training and not m.inter["enc2"].training
    assert m.fuse.training == ("decoder" in spec)
    assert m.head.training == any(x == "head." for x in moves)
    assert m.xheads["genes"].training == any(x in ("xheads.", "xheads.genes.") for x in moves)
    assert m.xheads["genes2"].training == ("xheads." in moves)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.1)
    seq = torch.randint(0, 4, (2, 256))
    for _ in range(2):
        out = m(seq)
        logits = out[0] if isinstance(out, tuple) else out
        loss = logits.float().pow(2).mean() + sum(v.float().pow(2).mean() for v in m.last_x.values())
        opt.zero_grad()
        loss.backward()
        opt.step()
    moved = {k for k, v in m.state_dict().items() if not torch.equal(before[k], v)}
    assert moved and all(k.startswith(moves) for k in moved), sorted(moved)[:6]
    assert all(any(k.startswith(x) for k in moved) for x in moves if x != "xheads.")


def test_a_name_that_matches_nothing_is_refused():
    m = small(xheads=[["genes", 3, 1]])
    with pytest.raises(ValueError, match="no parameter is named"):
        G.train_only(m, "head,xheads.gene")          # a whole name part is needed: gene is not genes
    assert all(p.requires_grad for p in m.parameters())


def test_stem_extra_trains_the_reserved_input_channels_and_nothing_else_of_the_stem():
    """--train-only head,context,stem.extra with the loop's two calls around the optimizer step: the stem's reserved
    input columns and the context rows move from zero, the 6 base columns and the bias stay bit for bit under a
    weight decay that acts on the whole tensor, and nothing but the head moves beside them."""
    m = small(n_in_extra=2, n_contexts=4)
    assert not m.stem.weight[:, G.N_IN:].abs().sum() and not m.context.weight.abs().sum()   # both start at zero
    before = {k: v.clone() for k, v in m.state_dict().items()}
    frozen, trained = G.train_only(m, "head,context,stem.extra")
    n_head = sum(p.numel() for n, p in m.named_parameters() if n.startswith("head."))
    assert trained == n_head + m.context.weight.numel() + m.stem.weight[:, G.N_IN:].numel()
    assert frozen + trained == sum(p.numel() for p in m.parameters())
    assert m.stem.weight.requires_grad and not m.stem.bias.requires_grad
    m.train()
    assert not m.core.training and not m.down.training
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.1)
    seq, ctx, extra = torch.randint(0, 4, (2, 256)), torch.tensor([1, 2]), torch.rand(2, 2, 256)
    for _ in range(3):
        out = m(seq, context=ctx, extra=extra)
        loss = (out[0] if isinstance(out, tuple) else out).float().pow(2).mean()
        opt.zero_grad()
        loss.backward()
        assert m.stem.weight.grad[:, :G.N_IN].abs().sum() > 0          # the base columns do receive a gradient
        G.keep_stem_base(m, after_step=False)
        assert not m.stem.weight.grad[:, :G.N_IN].abs().sum() and m.stem.weight.grad[:, G.N_IN:].abs().sum() > 0
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        G.keep_stem_base(m, after_step=True)
    after = m.state_dict()
    assert torch.equal(after["stem.weight"][:, :G.N_IN], before["stem.weight"][:, :G.N_IN])
    assert torch.equal(after["stem.bias"], before["stem.bias"])
    assert after["stem.weight"][:, G.N_IN:].abs().sum() > 0
    assert after["context.weight"][1:3].abs().sum() > 0 and not after["context.weight"][[0, 3]].abs().sum()
    moved = {k for k, v in after.items() if not torch.equal(before[k], v)}
    assert moved - {"stem.weight", "context.weight"} and all(
        k.startswith("head.") for k in moved - {"stem.weight", "context.weight"}), sorted(moved)[:8]


def test_without_the_call_after_the_step_the_weight_decay_moves_the_base_columns():
    """Why the columns are written back: a zeroed gradient alone leaves AdamW's decoupled weight decay on them."""
    m = small(n_in_extra=2)
    before = m.stem.weight.detach().clone()
    G.train_only(m, "head,stem.extra")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.1)
    out = m(torch.randint(0, 4, (2, 256)), extra=torch.rand(2, 2, 256))
    (out[0] if isinstance(out, tuple) else out).float().pow(2).mean().backward()
    G.keep_stem_base(m, after_step=False)
    opt.step()
    assert not torch.equal(m.stem.weight[:, :G.N_IN], before[:, :G.N_IN])
    G.keep_stem_base(m, after_step=True)
    assert torch.equal(m.stem.weight[:, :G.N_IN], before[:, :G.N_IN])


def test_stem_extra_is_refused_without_reserved_channels_or_beside_the_whole_stem():
    with pytest.raises(ValueError, match="no reserved input channels"):
        G.train_only(small(), "head,stem.extra")
    with pytest.raises(ValueError, match="whole stem.weight"):
        G.train_only(small(n_in_extra=2), "stem,stem.extra")
    m = small(n_in_extra=2)
    G.train_only(m, "head")                       # without the word nothing is kept and the call does nothing
    assert getattr(m, "stem_base", None) is None
    G.keep_stem_base(m, after_step=True)


def test_one_head_trains_through_genome_train_and_a_resume_needs_the_same_list(genomes, tmp_path, monkeypatch):
    """A parent run, then from its checkpoint --train-only head: every tensor but the masked-base head's equals the
    parent's bit for bit, the head's moved, the list is recorded, and a resume with another list is refused."""
    from test_kron_dna_split import make_recipe_data, real_model_cpu, recipe
    from test_kron_dna_multigenome import run
    nd = make_recipe_data(genomes)
    real_model_cpu(monkeypatch)
    from kron_dna import cli
    args = recipe(nd, "v2") + ["--tokens-per-step", "4096", "--eval-every", "3", "--inter-levels", "3"]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "parent", args + ["--curriculum", "2048:3"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    parent = torch.load(tmp_path / "parent" / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
    out = tmp_path / "child"
    extra = ["--init", str(tmp_path / "parent" / "checkpoint.pt")]
    res, _ = run(cli, monkeypatch, genomes["root"], out, args + extra + ["--curriculum", "2048:3", "--train-only", "head"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "--train-only head:" in " ".join(res.output.split())
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["run_record"]["train_only"] == "head"
    child = ck["model"]
    differ = sorted(k for k in child if k in parent and not torch.equal(child[k], parent[k]))
    assert differ and all(k.startswith("head.") for k in differ), differ[:6]
    out2 = tmp_path / "child-extra"                # stem.extra through the loop: the base columns equal the parent's
    res, _ = run(cli, monkeypatch, genomes["root"], out2,
                 args + extra + ["--curriculum", "2048:3", "--train-only", "head,stem.extra"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    ck2 = torch.load(out2 / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck2["run_record"]["train_only"] == "head,stem.extra"
    differ2 = sorted(k for k in ck2["model"] if k in parent and not torch.equal(ck2["model"][k], parent[k]))
    assert differ2 and all(k.startswith("head.") or k == "stem.weight" for k in differ2), differ2[:6]
    assert torch.equal(ck2["model"]["stem.weight"][:, :G.N_IN], parent["stem.weight"][:, :G.N_IN])
    res, _ = run(cli, monkeypatch, genomes["root"], out, args + extra + ["--curriculum", "2048:5", "--train-only", "heads"])
    assert res.exit_code != 0 and "--train-only" in " ".join((res.output + repr(res.exception)).split())
    res, _ = run(cli, monkeypatch, genomes["root"], out, args + extra + ["--curriculum", "2048:5", "--train-only", "head",
                                                                         "--freeze-core"])
    assert res.exit_code != 0


from test_kron_dna_multigenome import genomes  # noqa: E402,F401  (a fixture)


def test_a_draw_that_teaches_the_one_trained_head_nothing_is_passed_over(genomes, tmp_path, monkeypatch):
    """--train-only on a head no window supervises: no draw has a gradient for it; the run counts the draws, says so,
    ends cleanly and leaves every tensor as the parent's."""
    import json
    import numpy as np
    import polars as pl
    import test_kron_dna_multigenome as MGT
    import test_kron_dna_xheads_cli as XT
    from kron_dna import cli
    root, parent, store, child = XT.setup(genomes, tmp_path, monkeypatch)
    idx = pl.read_parquet(genomes["hgt"] / "contigs.parquet")
    total = int((idx["end"] - idx["start"]).sum())
    cells = -(-total // 128)
    path = tmp_path / "reporter"
    path.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(np, "memmap", MGT.REAL_MEMMAP)
        np.full((cells, 2), np.nan, dtype=np.float16).tofile(path / "values.f16")     # nothing measured anywhere
    (path / "values.json").write_text(json.dumps(dict(ids=["HepG2", "K562"], cells=cells, bin=128, genome="hgt",
                                                      total_bases=total, encoding="float16 activity")))
    args = [a if a != f"dnase:{store}" else f"reporter:{path}" for a in child] + ["--train-only", "xheads.reporter"]
    out = tmp_path / "child"
    res, _ = XT.run(cli, monkeypatch, root, out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "gave no gradient to a trained parameter" in " ".join(res.output.split())
