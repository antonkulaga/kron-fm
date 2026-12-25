"""``xhead_mix`` (genome-train --xhead-mix): every further head reads its own learned mix of the states after all
core layers, ``sum_l mix[l] * core_norm(state after layer l)``, in place of the last layer's states alone.

Off, the model is the code before the option; on, at the start (0 for every layer, 1 for the last), every output is
the off model's for the same weights; the mix adds heads x layers trained parameters and nothing else; with a frozen
core the mix weights get a gradient and the core none; a checkpoint carries it and one without it loads as off; the
recomputed (checkpointed) core and heads, a split window and the capped forward give the plain forward's outputs."""
from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

from kron_dna import evalkit as EK
from kron_dna import genome as G

from test_kron_dna_split import _restore_precision, batch_for, forced_replicas, small  # noqa: F401

BASE = "462f895"                       # the code before the option
HEADS = [["a", 4], ["b", 3, 8], ["c", 3, 8], ["d", 2, 32]]
EXTRA = {"xhead_reads": [["b", ["c"], 8]], "xhead_pres": [["c", 16]], "xhead_hints": [["a", 2]]}
LAYERS = 3


def pair(arch="v2", decoder="unet", kind="mlp", **kw):
    """The same weights without and with the mix (every head reads the core directly)."""
    core = [] if decoder == "fuse" else [h[0] for h in HEADS]
    cfg = {**small(arch).config.to_dict(), "xheads": HEADS, "xheads_core": core, "decoder": decoder,
           "n_layers": LAYERS, "xhead_kind": kind, "xhead_bin": 16, "xhead_width": 64, "dropout": 0.0, **EXTRA, **kw}
    torch.manual_seed(1)
    off = G.KronGenome(G.KronGenomeConfig(**cfg))
    with torch.no_grad():                     # zero-initialised parts would hide a missing contribution
        for p in off.parameters():
            p.add_(0.05 * torch.randn_like(p))
    torch.manual_seed(1)
    on = G.KronGenome(G.KronGenomeConfig(**{**cfg, "xhead_mix": True}))
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert not unexpected and sorted(missing) == sorted(f"xheads.{h[0]}.mix" for h in HEADS)
    return off, on


def hint_for(m, b, length, device):
    return {"a": torch.randn(b, 2, length, generator=torch.Generator().manual_seed(7)).to(device)}


def outputs(m, batch, hint=True):
    m.x_hint = hint_for(m, batch[0].shape[0], batch[0].shape[-1], batch[0].device) if hint else None
    logits, core, _ = m(*batch)
    return {"logits": logits, "core": core, **m.last_x}


def base_genome(monkeypatch):
    """genome.py at BASE, from ``git show`` (or from the file KRON_DNA_BASE_GENOME names, for nodes without git)."""
    repo = Path(__file__).resolve().parents[1]
    if os.environ.get("KRON_DNA_BASE_GENOME"):
        src = Path(os.environ["KRON_DNA_BASE_GENOME"]).read_text()
    else:
        try:
            src = subprocess.run(["git", "-C", str(repo), "show", f"{BASE}:src/kron_dna/genome.py"],
                                 capture_output=True, check=True, text=True).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip(f"commit {BASE} is not reachable from {repo} (set KRON_DNA_BASE_GENOME to its genome.py)")
    mod = types.ModuleType("kron_dna_genome_base")
    mod.__file__ = f"{BASE}:src/kron_dna/genome.py"
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.mark.parametrize("arch,decoder,core", [("v2", "unet", []), ("v2", "unet", ["a", "b", "c", "d"]),
                                               ("v2l", "unet", ["a"]), ("v2", "fuse", [])])
def test_off_is_the_code_before_the_option(device, monkeypatch, arch, decoder, core):
    """(a) Without the option: the same parameters, drawn alike, and the same outputs as genome.py at BASE."""
    old = base_genome(monkeypatch)
    cfg = {**small(arch).config.to_dict(), "xheads": HEADS, "xheads_core": core, "decoder": decoder,
           "n_layers": LAYERS, **EXTRA}
    assert cfg.pop("xhead_mix") is False and "xhead_mix" not in old.KronGenomeConfig.__dataclass_fields__
    torch.manual_seed(1)
    was = old.KronGenome(old.KronGenomeConfig(**cfg)).to(device).eval()
    torch.manual_seed(1)
    now = G.KronGenome(G.KronGenomeConfig(**cfg)).to(device).eval()       # a config without the key: off
    assert now.config.xhead_mix is False and now.last_layers is None and now.mix_weights() == {}
    a, b = was.state_dict(), now.state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    with torch.no_grad():
        for m in (was, now):                               # the same shift in both: zero-initialised parts count
            torch.manual_seed(2)
            for p in m.parameters():
                p.add_(0.05 * torch.randn_like(p))
    batch = batch_for(2, 2048, device)
    with torch.no_grad():
        got, want = outputs(now, batch), outputs(was, batch)
    assert now.last_layers is None and set(got) == set(want) == {"logits", "core", "a", "b", "c", "d"}
    for k in want:
        assert torch.equal(got[k], want[k]), k


@pytest.mark.parametrize("arch,decoder,kind", [("v2", "unet", "mlp"), ("v2l", "unet", "mlp"), ("v2", "fuse", "mlp"),
                                               ("v2", "unet", "kron")])
def test_on_starts_as_off(device, arch, decoder, kind):
    """(b) At the start the mix is the last layer's states, exactly: every output equals the off model's."""
    off, on = pair(arch, decoder, kind)
    off, on = off.to(device).eval(), on.to(device).eval()
    assert on.mix_weights() == {h[0]: [0.0] * (LAYERS - 1) + [1.0] for h in HEADS}
    batch = batch_for(2, 2048, device)
    with torch.no_grad():
        want, got = outputs(off, batch), outputs(on, batch)
    assert len(on.last_layers) == LAYERS - 1 and on.last_layers[0].shape == (1, 2 * 2048 // 16, 32)
    for k in want:
        assert torch.equal(got[k], want[k]), (k, float((got[k].float() - want[k].float()).abs().max()))
    with torch.no_grad():                                  # and a moved weight moves its head, and only that head
        on.xheads["b"].mix[0] = 0.5
        moved = outputs(on, batch)
    assert not torch.equal(moved["b"], want["b"])
    assert all(torch.equal(moved[k], want[k]) for k in want if k != "b")


def test_a_span_reads_its_cells_only(device):
    """With a supervised span the heads read the span's cells; the outputs are the whole window's there."""
    _, on = pair(xhead_pres=[])       # a head's ``pre`` part reads 8 bases to each side: its context is its stretch
    on = on.to(device).eval()
    with torch.no_grad():
        for h in on.xheads.values():
            h.mix.copy_(torch.tensor([0.3, -0.2, 0.8]))
    batch = batch_for(2, 2048, device)
    with torch.no_grad():
        whole = outputs(on, batch)
        on.x_span = (512, 1536)
        part = outputs(on, batch)
    assert on.last_x_at == (512, 1536)
    for n, _, b in [(h[0], h[1], h[2] if len(h) > 2 else 1) for h in HEADS]:
        assert torch.allclose(part[n], whole[n][:, 512 // b:1536 // b], rtol=1e-5, atol=1e-6), n


def test_the_trained_parameters_grow_by_heads_times_layers(device):
    """(c) Total and trained (--freeze-core) parameter counts: heads x core layers more, all of them in the heads."""
    off, on = pair()
    assert on.n_parameters() - off.n_parameters() == len(HEADS) * LAYERS
    (f0, t0), (f1, t1) = G.freeze_core(off), G.freeze_core(on)
    assert f1 == f0 and t1 - t0 == len(HEADS) * LAYERS == 12
    assert all(on.xheads[h[0]].mix.shape == (LAYERS,) and on.xheads[h[0]].mix.requires_grad for h in HEADS)
    from kron_dna import xheads as XH
    groups = XH.param_groups(on)                           # with its head's group, and never decayed
    for n in on.xheads:
        mine = [g for g in groups if g["role"] == n and any(p is on.xheads[n].mix for p in g["params"])]
        assert len(mine) == 1 and mine[0]["weight_decay"] == 0.0


@pytest.mark.parametrize("decoder", ["unet", "fuse"])
def test_a_frozen_core_gives_the_mix_a_gradient_and_the_core_none(device, decoder):
    """(d) --freeze-core: every head's mix weights get a nonzero gradient on every layer, the core and what feeds
    it none; nothing of the frozen part is kept for backward."""
    _, on = pair(decoder=decoder)
    on = on.to(device)
    G.freeze_core(on)
    on.train()
    on.checkpoint_core = on.checkpoint_xheads = True
    out = outputs(on, batch_for(2, 1024, device))
    assert all(not t.requires_grad for t in on.last_layers) and not out["core"].requires_grad
    sum(out[h[0]].float().pow(2).sum() for h in HEADS).backward()
    for h in HEADS:
        g = on.xheads[h[0]].mix.grad
        assert g is not None and bool((g.abs() > 0).all()), (h[0], g)
    frozen = [n for n, p in on.named_parameters() if not G.reads_core(n)]
    assert any(n.startswith("core.") for n in frozen) and "core_norm.weight" in frozen
    assert all(p.grad is None for n, p in on.named_parameters() if not G.reads_core(n))


def test_a_checkpoint_carries_the_mix_and_one_without_it_loads_as_off(device, tmp_path):
    """(e) Save and load: the config and the weights come back, the outputs with them; an older config is off."""
    off, on = pair()
    with torch.no_grad():
        for i, h in enumerate(on.xheads.values()):
            h.mix.copy_(torch.tensor([0.1 * i, -0.3, 0.9]))
    batch = batch_for(2, 1024, device)
    on.to(device).eval()
    with torch.no_grad():
        want = outputs(on, batch)
    torch.save({"config": on.config.to_dict(), "model": on.state_dict()}, tmp_path / "checkpoint.pt")
    back, state = G.load_checkpoint(tmp_path)
    back.to(device)
    assert state["config"]["xhead_mix"] is True and back.config.xhead_mix and back.mix_weights() == on.mix_weights()
    with torch.no_grad():
        got = outputs(back, batch)
    assert all(torch.equal(got[k], want[k]) for k in want)
    old = {k: v for k, v in off.config.to_dict().items() if k != "xhead_mix"}
    torch.save({"config": old, "model": off.state_dict()}, tmp_path / "old.pt")
    plain, _ = G.load_checkpoint(tmp_path / "old.pt")
    assert plain.config.xhead_mix is False and not any(k.endswith(".mix") for k in plain.state_dict())
    with pytest.raises(RuntimeError, match="mix"):                       # never dropped silently
        G.load_checkpoint(tmp_path / "old.pt", xhead_mix=True)
    onto, _ = G.load_checkpoint(tmp_path / "old.pt")                     # the heads of a run without it, the mix
    child = G.KronGenome(G.KronGenomeConfig(**{**old, "xhead_mix": True})).eval()    # added: the same function
    child.load_state_dict(onto.state_dict(), strict=False)
    onto.to(device), child.to(device)
    with torch.no_grad():
        a, b = outputs(onto, batch), outputs(child, batch)
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("frozen", [True, False])
@pytest.mark.parametrize("kind", ["mlp", "kron"])
def test_recomputed_core_and_heads_give_the_plain_outputs_and_gradients(device, monkeypatch, frozen, kind):
    """(f) --checkpoint-core and --xhead-recompute: the outputs and every gradient of the plain forward (to
    round-off: a gradient is compared on the scale of its largest entry)."""
    forced_replicas(monkeypatch)                           # TF32 off on CUDA: it would hide round-off behind it
    _, on = pair(kind=kind)
    on = on.to(device)
    with torch.no_grad():
        for h in on.xheads.values():
            h.mix.copy_(torch.tensor([0.3, -0.2, 0.8]))
    if frozen:
        G.freeze_core(on)
    on.train()
    batch = batch_for(2, 1024, device)
    res = {}
    for ck_core, ck_heads in ((False, False), (True, False), (False, True), (True, True)):
        on.zero_grad()
        on.checkpoint_core, on.checkpoint_xheads = ck_core, ck_heads
        out = outputs(on, batch)
        sum(out[h[0]].float().pow(2).sum() for h in HEADS).backward()
        res[ck_core, ck_heads] = ({k: v.detach().clone() for k, v in out.items()},
                                  {n: p.grad.clone() for n, p in on.named_parameters() if p.grad is not None})
    want_o, want_g = res[False, False]
    assert any(n.endswith(".mix") for n in want_g) and (frozen or any(n.startswith("core.") for n in want_g))
    for key, (o, g) in res.items():
        assert set(g) == set(want_g), key
        for k in want_o:
            assert torch.allclose(o[k], want_o[k], rtol=1e-5, atol=1e-6), (key, k)
        for n in want_g:
            gap, top = float((g[n] - want_g[n]).abs().max()), float(want_g[n].abs().max())
            assert gap <= 1e-4 * top + 1e-6, (key, n, gap, top)


@pytest.mark.parametrize("arch,decoder", [("v2", "unet"), ("v2l", "unet"), ("v2", "fuse")])
@pytest.mark.parametrize("b,length,by", [(2, 2048, "length"), (4, 1024, None)])
def test_split_window_gives_the_unsplit_outputs(device, monkeypatch, arch, decoder, b, length, by):
    forced_replicas(monkeypatch)
    _, on = pair(arch, decoder, xhead_pres=[])     # a ``pre`` part's context is the piece (BinPre), as without
    on = on.to(device).eval()
    with torch.no_grad():
        for h in on.xheads.values():
            h.mix.copy_(torch.tensor([0.3, -0.2, 0.8]))
    batch = batch_for(b, length, device)
    with torch.no_grad():
        want = outputs(on, batch)
        on.x_hint = hint_for(on, b, length, device)
        pieces, _ = on.forward_split(*batch, devices=[device, device], by=by)
    for n, res in [(h[0], h[2] if len(h) > 2 else 1) for h in HEADS]:
        got = torch.zeros_like(want[n])
        for p in pieces:
            got[p.rows, p.start // res:p.end // res] = p.x[n].to(device)
        assert torch.allclose(got, want[n], rtol=1e-4, atol=1e-5), n


def test_capped_forward_equals_the_whole_forward(monkeypatch):
    """The scoring path (evalkit.forward_capped: the core in chunks, the heads on a span) rebuilds the mix."""
    import kron_core.blocks
    from kron_core.testing import CausalMixer
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    _, on = pair(xhead_hints=[], xhead_pres=[])
    on.eval()
    with torch.no_grad():
        for h in on.xheads.values():
            h.mix.copy_(torch.tensor([0.3, -0.2, 0.8]))
    L, span = 2048, (512, 1024)
    seq = torch.randint(0, 5, (L,), generator=torch.Generator().manual_seed(0))
    ctx = torch.zeros(1, dtype=torch.long)
    on.x_span = span
    with torch.no_grad():
        on(seq[None], torch.zeros(1, L // 16, dtype=torch.long), ctx)
        whole = {k: v.clone() for k, v in on.last_x.items()}
        got = EK.forward_capped(on, seq, ctx, span, chunk=256)
    assert set(whole) == {"a", "b", "c", "d"}
    for k in whole:
        assert torch.allclose(got[k], whole[k], rtol=1e-5, atol=1e-4), (k, float((got[k] - whole[k]).abs().max()))


def test_refused_where_it_is_not_built(device):
    cfg = {**small("v2").config.to_dict(), "xheads": HEADS, "xhead_mix": True}
    with pytest.raises(ValueError, match="one pass of the decoder per head"):       # heads on the shared decoder
        G.KronGenome(G.KronGenomeConfig(**cfg))
    with pytest.raises(ValueError, match="one pass of the decoder per head"):       # one of them is enough
        G.KronGenome(G.KronGenomeConfig(**{**cfg, "xheads_core": ["a", "b", "c"]}))
    with pytest.raises(ValueError, match="needs further heads"):
        G.KronGenome(G.KronGenomeConfig(**{**cfg, "xheads": []}))
    _, on = pair()
    on = on.to(device).eval()
    x = torch.zeros(1, on.config.stem_channels, 64, device=device)
    with pytest.raises(ValueError, match="mix of the core's layers"):     # a forward path that gives no layers
        on.run_xheads(x)
    with pytest.raises(ValueError, match="not those of these core states"):   # no core pass, or another one's
        on.mix_layers(torch.zeros(1, 32, 4, device=device))


def test_genome_train_trains_logs_and_saves_the_mix(genomes, tmp_path, monkeypatch):
    """genome-train --xhead-mix with --freeze-core, --checkpoint-core and --xhead-recompute, whole and on split
    cards: the log's trained-parameter count is the control's plus heads x layers, the mix weights are logged at
    each evaluation and moved by training, the core is the control's, the checkpoint carries the option, and a
    resume without the flag is refused."""
    import re

    import test_kron_dna_xheads_cli as XT
    from test_kron_dna_multigenome import flat, run
    from test_kron_dna_split import make_recipe_data, real_model_cpu, recipe
    nd = make_recipe_data(genomes)
    real_model_cpu(monkeypatch)
    from kron_dna import cli
    store = XT.make_store(tmp_path, genomes["hgt"])
    base = recipe(nd, "v2") + ["--tokens-per-step", "4096", "--eval-every", "3", "--curriculum", "2048:6",
                               "--xhead", f"dnase:{store}", "--xhead", f"dnase2:{store}", "--xhead-core",
                               "dnase,dnase2", "--freeze-core", "--checkpoint-core", "--xhead-recompute",
                               "--xhead-lr", "0.05"]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "plain", base)
    assert res.exit_code == 0, res.output + repr(res.exception)
    trained = {"plain": int(re.search(r"([\d,]+) train \(", flat(res.output)).group(1).replace(",", ""))}
    assert "--xhead-mix weights" not in flat(res.output)
    control = torch.load(tmp_path / "plain" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert control["config"]["xhead_mix"] is False
    for tag, extra in (("whole", []), ("split", ["--split-cards", "2"])):
        res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / tag, base + ["--xhead-mix"] + extra)
        assert res.exit_code == 0, res.output + repr(res.exception)
        text = flat(res.output)
        trained[tag] = int(re.search(r"([\d,]+) train \(", text).group(1).replace(",", ""))
        assert trained[tag] - trained["plain"] == 2 * 2, trained                 # heads x core layers
        lines = re.findall(r"step (\d+): --xhead-mix weights, first core layer to last: "
                           r"dnase ([+-][\d.]+) ([+-][\d.]+); dnase2 ([+-][\d.]+) ([+-][\d.]+)", text)
        assert [ln[0] for ln in lines] == ["3", "6"], text[-3000:]
        ck = torch.load(tmp_path / tag / "checkpoint.pt", map_location="cpu", weights_only=False)
        assert ck["config"]["xhead_mix"] is True
        for n in ("dnase", "dnase2"):
            w = ck["model"][f"xheads.{n}.mix"]
            assert w.shape == (2,) and not torch.equal(w, torch.tensor([0.0, 1.0])), (tag, w)
        assert set(ck["model"]) - set(control["model"]) == {"xheads.dnase.mix", "xheads.dnase2.mix"}
        assert all(torch.equal(v, ck["model"][k]) for k, v in control["model"].items() if not G.reads_core(k)), tag
        back, _ = G.load_checkpoint(tmp_path / tag)
        assert back.mix_weights()["dnase"] == [float(v) for v in ck["model"]["xheads.dnase.mix"]]
    again = [a if a != "2048:6" else "2048:9" for a in base]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "whole", again)
    assert res.exit_code != 0 and "--xhead-mix" in flat(res.output), res.output
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "plain", again + ["--xhead-mix"])
    assert res.exit_code != 0 and "--xhead-mix" in flat(res.output), res.output
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "refused",
                 [a for a in base if a not in ("--xhead-core", "dnase,dnase2")] + ["--xhead-mix"])
    assert res.exit_code != 0 and "one pass of the decoder per head" in flat(res.output), res.output


from test_kron_dna_multigenome import genomes  # noqa: E402,F401  (a fixture)
