"""kron_dna.xheads: the track store, a further head's loss (whole and from split pieces) and the stage's schedule."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import torch

from kron_dna import genome as G
from kron_dna import xheads as X

from test_kron_dna_split import _restore_precision, batch_for, forced_replicas, small, smooth_routing  # noqa: F401


def write_store(path, total=4096, ids=("a", "b_P", "b_M"), assays=("DNase-seq", "total RNA-seq", "total RNA-seq")):
    rng = np.random.default_rng(0)
    path.mkdir(parents=True)
    dense = rng.integers(0, 256, size=(total, len(ids)), dtype=np.uint8)
    dense[rng.random((total, len(ids))) < 0.6] = 0
    dense.tofile(path / "dense.u8")
    (path / "dense.json").write_text(json.dumps(dict(
        ids=list(ids), total_bases=total, n_tracks=len(ids), scales=[2.0, 3.0, 3.5], assays=list(assays),
        nonzero_mean=[0.8, 1.5, 1.2], mean_stride=64, encoding="uint8 = log1p(signal)/log1p_scale*255, clipped",
        genome="toy", tracks=[dict(unobserved_contigs=[]), dict(unobserved_contigs=["chrY:0-10"]), {}])))
    return dense


def consts(store, device="cpu"):
    return tuple(torch.as_tensor(v).to(device) for v in (store.scales, store.nonzero_mean, store.is_rna))


def test_store_reads_windows_and_flips_strand_partners(tmp_path):
    dense = write_store(tmp_path / "s")
    st = X.TrackStore.open(tmp_path / "s")
    assert st.ids == ["a", "b_P", "b_M"] and st.swap.tolist() == [0, 2, 1] and st.is_rna.tolist() == [False, True, True]
    w = st.window(100, 50, 64)
    assert w.shape == (64, 3) and np.array_equal(w[:50], dense[100:150]) and not w[50:].any()
    f = st.window(100, 50, 64, flip=True)
    back = dense[100:150][::-1]
    assert np.array_equal(f[:50, 0], back[:, 0]) and not f[50:].any()     # its own partner: the bytes as they are
    # a moved channel decodes, with its new column's scale, to the signal its bytes held (b_P 3.0, b_M 3.5)
    assert np.allclose(f[:50, 2] / 255 * 3.5, back[:, 1] / 255 * 3.0, atol=3.5 / 255 / 2 + 1e-6)
    assert np.allclose(f[:50, 1] / 255 * 3.0, np.minimum(back[:, 2] / 255 * 3.5, 3.0), atol=3.0 / 255 / 2 + 1e-6)
    assert not np.array_equal(f[:50, 1], back[:, 2])                  # so the bytes themselves changed
    assert st.unobserved[1] == ["chrY:0-10"]


def test_store_identity_catches_another_store(tmp_path):
    write_store(tmp_path / "s")
    write_store(tmp_path / "t", ids=("a", "b_M", "b_P"))
    s, t = X.TrackStore.open(tmp_path / "s"), X.TrackStore.open(tmp_path / "t")
    assert s.differences(json.loads(json.dumps(s.identity))) == []
    assert any(d.startswith("ids") for d in s.differences(t.identity))
    (tmp_path / "s" / "dense.u8").write_bytes(b"\0" * 10)
    with pytest.raises(ValueError):
        X.TrackStore.open(tmp_path / "s")


def test_targets_invert_to_log1p_signal(tmp_path):
    write_store(tmp_path / "s")
    st = X.TrackStore.open(tmp_path / "s")
    c = consts(st)
    want = torch.from_numpy(st.window(0, 512, 512)).unsqueeze(0)
    back = X.signal_of(X.targets_of(want, *c), c[1], c[2])
    assert torch.allclose(back, want.float() / 255.0 * c[0], rtol=1e-4, atol=1e-4)


def test_supervised_keeps_the_training_split_the_centre_and_visible_bases():
    split = torch.tensor([[1, 1, 1, 1, 4, 1, 1, 1], [0, 1, 2, 1, 1, 3, 1, 1]])
    assert X.supervised(split).tolist() == [[1, 1, 1, 1, 0, 1, 1, 1], [0, 1, 0, 1, 1, 0, 1, 1]]
    assert X.supervised(split, center=0.5).tolist() == [[0, 0, 1, 1, 0, 1, 0, 0], [0, 0, 0, 1, 1, 0, 0, 0]]
    skip = torch.zeros(2, 8, dtype=torch.bool)
    skip[0, 2] = True
    assert X.supervised(split, skip=skip)[0].tolist() == [1, 1, 0, 1, 0, 1, 1, 1]


UPSTREAM = ("stem", "stem_res", "down", "core", "context")


def same_gradients(m, g_whole, device):
    """Every parameter's split gradient against the whole window's, as a share of the gradient's own scale: 1e-4,
    as test_kron_dna_split. On CUDA the parameters upstream of the core get 5e-3: what reaches them from a head's
    loss alone passes back through the KronLSTM kernels, which are not bit-repeatable (a whole pass against itself
    differs by 1e-5 there) and amplify a 2e-7 change of the stem weights to 1e-4..4e-4, and to about 1e-3 when a
    test process compiled them before TRITON_F32_DEFAULT=ieee was set. Measured 18 Nov 2026 on an A100: with IEEE
    kernels split and whole differ by 3e-6..1e-5, the same as two whole passes; the heads and the decoder agree
    to 1e-6 either way. The CPU stand-in is exact, so there the 1e-4 holds for all."""
    for n, g in g_whole.items():
        loose = device.type == "cuda" and n.split(".")[0] in UPSTREAM
        scale = float(g.abs().max()) + 1e-12
        assert float((m.get_parameter(n).grad - g).abs().max()) <= (5e-3 if loose else 1e-4) * scale + 1e-9, n


@pytest.mark.parametrize("by,b,length", [("length", 2, 2048), (None, 4, 1024)])
def test_split_loss_and_gradient_equal_the_whole_window(device, monkeypatch, tmp_path, by, b, length):
    forced_replicas(monkeypatch)
    smooth_routing(monkeypatch)       # as test_kron_dna_split: a max-pool's near-tie must not reroute a gradient
    write_store(tmp_path / "s", total=b * length)
    st = X.TrackStore.open(tmp_path / "s")
    cfg = small("v2").config.to_dict() | {"xheads": [["meas", 3]]}
    torch.manual_seed(2)
    m = G.KronGenome(G.KronGenomeConfig(**cfg)).to(device).eval()      # no dropout: two forwards of one function
    seq, seg, ctx, extra = batch_for(b, length, device)
    want = torch.stack([torch.from_numpy(st.window(r * length, length, length)) for r in range(b)])
    split = torch.ones(b, length, dtype=torch.long)
    split[0, :100] = 4
    ok = X.supervised(split, center=0.75)
    m(seq, seg, ctx, extra)
    whole = X.head_loss(m.last_x["meas"], want.to(device), ok.to(device), consts(st, device))
    whole.backward()
    g_whole = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad()
    pieces, _ = m.forward_split(seq, seg, ctx, extra, devices=[device, device], by=by)
    parts = X.split_head_loss(pieces, "meas", want, ok, lambda d: consts(st, d), device)
    parts.backward()
    assert torch.allclose(parts, whole, rtol=1e-4, atol=1e-6)
    same_gradients(m, g_whole, device)


def test_pearson_matches_numpy_at_bins():
    g = torch.Generator().manual_seed(0)
    x, y = torch.rand(2, 1024, 3, generator=g), torch.rand(2, 1024, 3, generator=g)
    y[..., 0] = x[..., 0] * 2 + 1
    y[..., 2] = 0.5
    p = X.Pearson(3, bin=128)
    p.add(x[:1], y[:1])
    p.add(x[1:], y[1:])
    r = p.value()
    xb, yb = (v.reshape(2, 8, 128, 3).mean(2).reshape(-1, 3).numpy() for v in (x, y))
    assert abs(r[0] - 1.0) < 1e-5 and abs(r[1] - np.corrcoef(xb[:, 1], yb[:, 1])[0, 1]) < 1e-5 and np.isnan(r[2])
    assert np.isnan(X.Pearson(3).value()).all()


PLAN = dict(heads=["dnase", "splice"], head_only=3, lr_inherited=4e-5, lr_head=4e-4, warmup_inherited=4,
            warmup_head=2)


def test_stage_goes_head_only_then_joint_with_a_rate_per_group():
    st = X.Stage(X.StagePlan(**PLAN))
    assert st.state["phase"] == "head-only" and st.active == [] and st.lr_head("dnase") == 0.0
    st.activate("dnase", {"ids": ["a"]})
    assert st.lr_inherited() == 0.0 and st.lr_head("dnase") == pytest.approx(2e-4) and st.lr_head("splice") == 0.0
    assert st.stepped(["dnase"]) is None and st.lr_head("dnase") == pytest.approx(4e-4)
    assert st.stepped([]) is None                               # a step without labels moves no head's count
    assert st.state["updates"]["dnase"] == 1 and st.state["stage_step"] == 2
    assert st.stepped(["dnase"]) is None and st.stepped(["dnase"]) == "joint"
    assert st.inherited_trains and st.lr_inherited() == pytest.approx(1e-5)
    for want in (2e-5, 3e-5, 4e-5, 4e-5):
        st.stepped(["dnase"])
        assert st.lr_inherited() == pytest.approx(want)
    # a head whose data arrives later starts its own warmup while the others keep their schedules
    st.activate("splice", {"ids": ["donor", "acceptor"]})
    assert st.state["active"]["splice"] == st.state["stage_step"] == 8
    assert st.lr_head("splice") == pytest.approx(2e-4) and st.lr_head("dnase") == pytest.approx(4e-4)
    assert st.stepped(["dnase", "splice"]) is None and st.lr_head("splice") == pytest.approx(4e-4)


def test_stage_resumes_to_the_same_phase_rates_and_stores():
    a = X.Stage(X.StagePlan(**PLAN))
    a.activate("dnase", {"ids": ["a"]})
    for _ in range(5):
        a.stepped(["dnase"])
    saved = json.loads(json.dumps(a.state))                     # what a checkpoint holds
    b = X.Stage(X.StagePlan(**PLAN), copy.deepcopy(saved))
    b.activate("dnase", {"ids": ["a"]})                         # the same store again: accepted, not re-activated
    assert b.state == saved
    for _ in range(4):
        assert (a.lr_inherited(), a.lr_head("dnase"), a.state["phase"]) == \
               (b.lr_inherited(), b.lr_head("dnase"), b.state["phase"])
        a.stepped(["dnase"])
        b.stepped(["dnase"])
    with pytest.raises(ValueError):
        b.activate("dnase", {"ids": ["other"]})
    with pytest.raises(ValueError):
        X.Stage(X.StagePlan(**(PLAN | {"heads": ["dnase"]})), copy.deepcopy(saved))
    with pytest.raises(ValueError):
        b.activate("unknown", {})


def test_stage_scales_the_run_schedule_and_can_skip_the_head_only_phase():
    st = X.Stage(X.StagePlan(**(PLAN | {"head_only": 0, "warmup_inherited": 1, "warmup_head": 1})))
    assert st.state["phase"] == "joint"
    st.activate("dnase", {})
    assert st.lr_inherited() == pytest.approx(4e-5) and st.lr_inherited(0.5) == pytest.approx(2e-5)
    assert st.lr_head("dnase", 0.25) == pytest.approx(1e-4) and st.lr_head("splice", 0.25) == 0.0
    opt = torch.optim.AdamW([dict(params=[torch.nn.Parameter(torch.zeros(1))], role=r)
                             for r in ("inherited", "dnase", "splice")], lr=1.0)
    assert X.set_rates(opt, st, ["dnase"], 0.5) == {"inherited": pytest.approx(2e-5), "dnase": pytest.approx(2e-4),
                                                    "splice": 0.0}


def test_groups_cover_every_parameter_once_and_rates_follow_the_stage(device):
    cfg = small("v2").config.to_dict() | {"xheads": [["dnase", 3], ["splice", 2]]}
    m = G.KronGenome(G.KronGenomeConfig(**cfg)).to(device)
    groups = X.param_groups(m)
    seen = [id(p) for g in groups for p in g["params"]]
    assert len(seen) == len(set(seen)) == len(list(m.parameters()))
    assert [g["role"] for g in groups] == ["inherited"] * 2 + ["dnase"] * 2 + ["splice"] * 2
    opt = torch.optim.AdamW(groups, lr=0.0)
    st = X.Stage(X.StagePlan(**PLAN))
    st.activate("dnase", {})
    X.freeze(m, st)
    assert not m.stem.weight.requires_grad and all(p.requires_grad for p in m.xheads.parameters())
    rates = X.set_rates(opt, st, ["dnase"])
    assert rates == {"inherited": 0.0, "dnase": pytest.approx(2e-4), "splice": 0.0}
    assert [g["lr"] for g in opt.param_groups] == [0.0, 0.0, rates["dnase"], rates["dnase"], 0.0, 0.0]
    before = copy.deepcopy(m.state_dict())
    m.x_active = {"dnase"}
    seq, seg, ctx, extra = batch_for(1, 512, device)
    m(seq, seg, ctx, extra)
    m.last_x["dnase"].pow(2).mean().backward()
    opt.step()
    moved = {n for n, v in m.state_dict().items() if not torch.equal(v, before[n])}
    assert moved and all(n.startswith("xheads.dnase.") for n in moved)
    for _ in range(3):
        st.stepped(["dnase"])
    X.freeze(m, st)
    assert m.stem.weight.requires_grad and X.set_rates(opt, st, [])["dnase"] == 0.0


def test_core_lr_scale_gives_the_core_side_its_own_share_of_the_inherited_rate(device):
    """--core-lr-scale: the part --freeze-core would freeze is a role of its own at a share of the inherited rate;
    the decoder side and the heads keep theirs, and the first AdamW step moves each side by about its own rate."""
    cfg = small("v2").config.to_dict() | {"xheads": [["dnase", 3]]}
    m = G.KronGenome(G.KronGenomeConfig(**cfg)).to(device)
    groups = X.param_groups(m, core_apart=True)
    seen = [id(p) for g in groups for p in g["params"]]
    assert len(seen) == len(set(seen)) == len(list(m.parameters()))
    assert [g["role"] for g in groups] == ["inherited"] * 2 + ["core"] * 2 + ["dnase"] * 2
    name = {id(p): n for n, p in m.named_parameters()}
    for g in groups:
        for p in g["params"]:
            n = name[id(p)]
            assert (g["role"] == "core") == (not n.startswith("xheads.") and not G.reads_core(n)), n
    assert name[id(m.stem.weight)] in {name[id(p)] for g in groups[2:4] for p in g["params"]}
    plan = X.StagePlan(**(PLAN | {"heads": ["dnase"], "head_only": 0, "warmup_inherited": 1, "warmup_head": 1,
                                  "core_scale": 0.1}))
    st = X.Stage(plan)
    st.activate("dnase", {})
    opt = torch.optim.AdamW(groups, lr=0.0)
    rates = X.set_rates(opt, st, ["dnase"], 0.5)
    assert rates == {"inherited": pytest.approx(2e-5), "core": pytest.approx(2e-6), "dnase": pytest.approx(2e-4)}
    assert [g["lr"] for g in opt.param_groups] == [rates["inherited"]] * 2 + [rates["core"]] * 2 + [rates["dnase"]] * 2
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    m.x_active = {"dnase"}
    seq, seg, ctx, extra = batch_for(1, 512, device)
    m(seq, seg, ctx, extra)
    m.last_x["dnase"].pow(2).mean().backward()
    opt.step()
    step = {role: max((float((p.detach() - before[name[id(p)]]).abs().max()) for g in opt.param_groups
                       if g["role"] == role for p in g["params"] if p.grad is not None), default=0.0)
            for role in ("core", "inherited", "dnase")}
    assert 0.5 * rates["core"] < step["core"] < 1.2 * rates["core"]              # Adam's first step is about the rate
    assert 0.5 * rates["dnase"] < step["dnase"] < 1.2 * rates["dnase"]
    assert step["inherited"] == 0.0 or 0.5 * rates["inherited"] < step["inherited"] < 1.2 * rates["inherited"]
    # one rate, as before: no "core" role, no rate for it, and nothing new in the saved plan
    assert [g["role"] for g in X.param_groups(m)] == ["inherited"] * 2 + ["dnase"] * 2
    assert "core" not in X.set_rates(torch.optim.AdamW(X.param_groups(m), lr=0.0), st, ["dnase"])
    assert "core_scale" not in X.StagePlan(**PLAN).to_dict() and plan.to_dict()["core_scale"] == 0.1
    with pytest.raises(ValueError):          # a resume with another scale is another stage
        X.added_heads(X.StagePlan(**(PLAN | {"heads": ["dnase"]})).to_dict(),
                      X.StagePlan(**(PLAN | {"heads": ["dnase"], "core_scale": 0.1})))


# ------------------------------------------------------------------------------------- 0/1 labels (splice sites)

BITS = {"donor_plus": 0, "acceptor_plus": 1, "donor_minus": 2, "acceptor_minus": 3}


def write_labels(path, total=4096, rate=0.02):
    rng = np.random.default_rng(1)
    path.mkdir(parents=True)
    lab = np.zeros(total, dtype=np.uint8)
    for b in range(4):
        lab[rng.random(total) < rate] |= 1 << b
    lab.tofile(path / "splice.u8")
    (path / "splice.json").write_text(json.dumps(dict(
        genome="toy", total_bases=total, bits=BITS, definition="one base per site, per strand",
        check={k: dict(sites=int(((lab >> b) & 1).sum())) for k, b in BITS.items()}, splice_sha256="x")))
    return lab


def test_label_store_reads_bits_and_exchanges_strands(tmp_path):
    lab = write_labels(tmp_path / "s")
    st = X.open_store(tmp_path / "s")
    assert st.kind == "binary" and st.ids == list(BITS) and st.swap.tolist() == [2, 3, 0, 1]
    w = st.window(10, 100, 128)
    assert w.shape == (128, 4) and not w[100:].any()
    for b in range(4):
        assert np.array_equal(w[:100, b], (lab[10:110] >> b) & 1)
    f = st.window(10, 100, 128, flip=True)
    assert np.array_equal(f[:100], w[:100][::-1][:, [2, 3, 0, 1]])
    assert st.differences(json.loads(json.dumps(st.identity))) == []
    assert st.differences(st.identity | {"definition": "two bases"}) != []
    (w_,) = st.consts("cpu")
    assert w_.shape == (4,) and float(w_.min()) >= 1 and float(w_.max()) <= 100
    write_store(tmp_path / "t")
    assert X.open_store(tmp_path / "t").kind == "tracks"


def write_unknown(path, lab, rate=0.05, seed=2):
    """Marks ``rate`` of the values that are not positives as unknown, in the labels' layout, and names the file in
    the store's record."""
    rng = np.random.default_rng(seed)
    unk = np.zeros(len(lab), dtype=np.uint8)
    for b in range(4):
        unk[rng.random(len(lab)) < rate] |= 1 << b
    unk &= ~lab
    unk.tofile(path / "unknown.u8")
    rec = json.loads((path / "splice.json").read_text())
    (path / "splice.json").write_text(json.dumps(rec | dict(unknown=dict(file="unknown.u8", sha256="u"))))
    return unk


def test_label_store_reads_its_unknown_values_as_a_keep_mask(tmp_path):
    lab = write_labels(tmp_path / "s")
    plain = X.open_store(tmp_path / "s")
    assert plain.unknown is None and plain.keep(10, 100, 128).all() and "unknown_sha256" not in plain.identity
    np.ones(len(lab), dtype=np.uint8).tofile(tmp_path / "s" / "unknown.u8")     # a file the record does not name
    assert X.open_store(tmp_path / "s").unknown is None
    unk = write_unknown(tmp_path / "s", lab)
    st = X.open_store(tmp_path / "s")
    k = st.keep(10, 100, 128)
    assert k.shape == (128, 4) and k.dtype == bool and k[100:].all() and not k[:100].all()
    for b in range(4):
        assert np.array_equal(k[:100, b], ((unk[10:110] >> b) & 1) == 0)
    assert np.array_equal(st.keep(10, 100, 128, flip=True)[:100], k[:100][::-1][:, [2, 3, 0, 1]])
    assert not (st.window(10, 100, 128)[~k]).any()                              # an unknown value is no positive
    assert st.identity["unknown_sha256"] == "u" and st.differences(json.loads(json.dumps(st.identity))) == []
    assert any("unknown_sha256" in d for d in st.differences(plain.identity))   # a resume says the mask is new
    unk[:-1].tofile(tmp_path / "s" / "unknown.u8")
    with pytest.raises(ValueError, match="unknown.u8 has"):
        X.open_store(tmp_path / "s")


def test_unknown_values_count_in_neither_the_loss_nor_the_score(tmp_path):
    from types import SimpleNamespace
    lab = write_labels(tmp_path / "s")
    write_unknown(tmp_path / "s", lab)
    st = X.open_store(tmp_path / "s")
    b, length = 3, 256
    want = torch.from_numpy(np.stack([st.window(r * length, length, length) for r in range(b)]))
    keep = torch.from_numpy(np.stack([st.keep(r * length, length, length) for r in range(b)]))
    assert 0 < int((~keep).sum()) < keep.numel()
    ok = torch.ones(b, length)
    ok[:, :16] = 0
    consts = st.consts("cpu")
    pred = torch.randn(b, length, 4, generator=torch.Generator().manual_seed(0), requires_grad=True)
    loss = X.head_loss(pred, want, ok, consts, "binary", keep=keep)
    per = torch.nn.functional.binary_cross_entropy_with_logits(pred, want.float(), pos_weight=consts[0], reduction="none")
    m = ok.unsqueeze(-1) * keep
    assert torch.allclose(loss, (per * m).sum() / m.sum())                      # the mean over the known values
    assert not torch.allclose(loss, X.head_loss(pred, want, ok, consts, "binary"))
    loss.backward()
    assert not pred.grad[~keep].any() and pred.grad[keep & (ok.unsqueeze(-1) > 0)].any()
    moved = pred.detach().clone()
    moved[~keep] += 50.0                                                        # an unknown value's output is free
    assert torch.allclose(X.head_loss(moved, want, ok, consts, "binary", keep=keep), loss)
    cmask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=torch.bool)
    with_c = X.head_loss(pred.detach(), want, ok, consts, "binary", cmask=cmask, keep=keep)
    mc = m * cmask.unsqueeze(1)
    assert torch.allclose(with_c, (per.detach() * mc).sum() / mc.sum())
    # the split forward's pieces give the same loss
    pieces = [SimpleNamespace(x={"splice": pred.detach()[[0, 1], :128]}, rows=torch.tensor([0, 1]), x_at=(0, 128), device="cpu"),
              SimpleNamespace(x={"splice": pred.detach()[[0, 1], 128:]}, rows=torch.tensor([0, 1]), x_at=(128, 256), device="cpu"),
              SimpleNamespace(x={"splice": pred.detach()[[2]]}, rows=torch.tensor([2]), x_at=(0, 256), device="cpu")]
    split = X.split_head_loss(pieces, "splice", want, ok, lambda d: consts, "cpu", "binary", 1, cmask, keep=keep)
    assert torch.allclose(split, with_c)
    with pytest.raises(ValueError, match="keep is"):
        X.head_loss(pred.detach(), want, ok, consts, "tracks", keep=keep)
    # the F1 term: an unknown value is neither a true nor a predicted positive, whole and from the pieces
    ch = torch.tensor([0, 2])
    f1 = X.head_f1(pred.detach(), want, ok, ch, cmask, keep=keep)
    assert torch.allclose(X.head_f1(moved, want, ok, ch, cmask, keep=keep), f1)
    assert not torch.allclose(X.head_f1(moved, want, ok, ch, cmask), X.head_f1(pred.detach(), want, ok, ch, cmask))
    assert torch.allclose(X.split_head_f1(pieces, "splice", want, ok, ch, "cpu", cmask, keep=keep), f1)
    # the held-out score: a value masked out is as if its position were not there
    one, alone = X.AveragePrecision(1, keep=1.0), X.AveragePrecision(1, keep=1.0)
    one.add(pred.detach()[..., :1], want[..., :1], vmask=keep[..., :1])
    alone.add(pred.detach()[..., :1], want[..., :1], pmask=keep[..., 0])
    whole = X.AveragePrecision(1, keep=1.0)
    whole.add(pred.detach()[..., :1], want[..., :1])
    assert one.value()[0] == alone.value()[0] and one.neg_total[0] < whole.neg_total[0]
    with pytest.raises(ValueError):
        X.open_store(tmp_path)


@pytest.mark.parametrize("by,b,length", [("length", 2, 2048), (None, 4, 1024)])
def test_binary_split_loss_and_gradient_equal_the_whole_window(device, monkeypatch, tmp_path, by, b, length):
    forced_replicas(monkeypatch)
    smooth_routing(monkeypatch)
    write_labels(tmp_path / "s", total=b * length)
    st = X.open_store(tmp_path / "s")
    cfg = small("v2").config.to_dict() | {"xheads": [["splice", 4]]}
    torch.manual_seed(2)
    m = G.KronGenome(G.KronGenomeConfig(**cfg)).to(device).eval()
    seq, seg, ctx, extra = batch_for(b, length, device)
    want = torch.stack([torch.from_numpy(st.window(r * length, length, length)) for r in range(b)])
    split = torch.ones(b, length, dtype=torch.long)
    split[0, :100] = 4
    ok = X.supervised(split, center=0.75)
    m(seq, seg, ctx, extra)
    whole = X.head_loss(m.last_x["splice"], want.to(device), ok.to(device), st.consts(device), "binary")
    whole.backward()
    g_whole = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad()
    pieces, _ = m.forward_split(seq, seg, ctx, extra, devices=[device, device], by=by)
    parts = X.split_head_loss(pieces, "splice", want, ok, st.consts, device, "binary")
    parts.backward()
    assert torch.allclose(parts, whole, rtol=1e-4, atol=1e-6)
    same_gradients(m, g_whole, device)
    none = X.head_loss(m.last_x.get("splice", parts.new_zeros(b, length, 4)), want.to(device),
                       torch.zeros_like(ok).to(device), st.consts(device), "binary")
    assert float(none) == 0.0                                    # nothing supervised: zero, not NaN


def brute_ap(x, y):
    order = np.argsort(-x, kind="stable")
    hit = y[order]
    prec = np.cumsum(hit) / np.arange(1, len(hit) + 1)
    return float(prec[hit].mean())


def test_average_precision_is_exact_with_everything_kept_and_a_lower_bound_otherwise():
    g = torch.Generator().manual_seed(0)
    y = torch.rand(2, 4000, 3, generator=g) < 0.02
    x = torch.randn(2, 4000, 3, generator=g) + 2.5 * y.float()
    y[..., 2] = False
    full = X.AveragePrecision(3, keep=1.0)
    full.add(x[:1], y[:1].to(torch.uint8))
    full.add(x[1:], y[1:].to(torch.uint8))
    r = full.value()
    for k in (0, 1):
        assert r[k] == pytest.approx(brute_ap(x[..., k].reshape(-1).numpy(), y[..., k].reshape(-1).numpy()), abs=1e-9)
    assert np.isnan(r[2]) and full.n == int(y.sum())
    part = X.AveragePrecision(3, keep=0.05)
    part.add(x[:1], y[:1].to(torch.uint8))
    part.add(x[1:], y[1:].to(torch.uint8))
    p = part.value()
    assert all(p[k] <= r[k] + 1e-9 and p[k] > 0.8 * r[k] for k in (0, 1))
    perfect = X.AveragePrecision(1)
    perfect.add(torch.tensor([[[5.0], [4.0], [-1.0], [-2.0]]]), torch.tensor([[[1], [1], [0], [0]]], dtype=torch.uint8))
    assert perfect.value()[0] == pytest.approx(1.0)


# ----------------------------------------------------------------------------------- heads added on a resume

def test_added_heads_must_extend_the_checkpoints_and_change_nothing_else():
    plan = X.StagePlan(**PLAN)
    saved = X.StagePlan(**(PLAN | {"heads": ["dnase"]})).to_dict()
    assert X.added_heads(saved, plan) == ["splice"] and X.added_heads(plan.to_dict(), plan) == []
    for bad in (PLAN | {"heads": ["splice", "dnase"]}, PLAN | {"heads": ["dnase", "splice"], "head_only": 9}):
        with pytest.raises(ValueError):
            X.added_heads(X.StagePlan(**bad).to_dict(), plan)
    with pytest.raises(ValueError):                              # a head dropped
        X.added_heads(plan.to_dict(), X.StagePlan(**(PLAN | {"heads": ["dnase"]})))


def test_a_stage_extended_by_a_head_keeps_its_phase_and_counts():
    a = X.Stage(X.StagePlan(**(PLAN | {"heads": ["dnase"]})))
    a.activate("dnase", {"ids": ["a"]})
    for _ in range(6):
        a.stepped(["dnase"])
    saved = json.loads(json.dumps(a.state))
    b = X.Stage(X.StagePlan(**PLAN), X.extend_state(saved, ["splice"]))
    assert b.state["phase"] == "joint" and b.state["updates"] == {"dnase": 6, "splice": 0} and b.active == ["dnase"]
    assert saved["updates"] == {"dnase": 6}                      # the checkpoint's own dict is not touched
    b.activate("splice", {"ids": ["d", "a"]})
    assert b.state["active"]["splice"] == 6
    assert b.lr_head("splice") == pytest.approx(2e-4) and b.lr_head("dnase") == pytest.approx(4e-4)
    assert b.stepped(["dnase", "splice"]) is None and b.state["phase"] == "joint"   # no second head-only phase


def test_optimizer_state_of_the_old_groups_survives_a_new_head(device):
    cfg = small("v2").config.to_dict()
    torch.manual_seed(3)
    old = G.KronGenome(G.KronGenomeConfig(**(cfg | {"xheads": [["dnase", 3]]}))).to(device)
    opt = torch.optim.AdamW(X.param_groups(old), lr=1e-3)
    seq, seg, ctx, extra = batch_for(1, 512, device)
    for _ in range(2):
        opt.zero_grad()
        old(seq, seg, ctx, extra)
        (old.last_x["dnase"].pow(2).mean() + old.last_ntv3.pow(2).mean()).backward()
        opt.step()
    saved = copy.deepcopy(opt.state_dict())
    new = G.KronGenome(G.KronGenomeConfig(**(cfg | {"xheads": [["dnase", 3], ["splice", 4]]}))).to(device)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("xheads.splice.") for k in missing)
    opt2 = torch.optim.AdamW(X.param_groups(new), lr=1e-3)
    opt2.load_state_dict(X.merge_optimizer_state(saved, opt2.state_dict(), 4))
    assert [g["role"] for g in opt2.param_groups] == ["inherited"] * 2 + ["dnase"] * 2 + ["splice"] * 2
    by_name_old = {n: p for n, p in old.named_parameters()}
    for n, p in new.named_parameters():
        st = opt2.state.get(p, {})
        if n.startswith("xheads.splice."):
            assert not st                                         # a fresh group: no moments yet
        elif by_name_old[n] in opt.state and "exp_avg" in opt.state[by_name_old[n]]:
            assert torch.equal(st["exp_avg"], opt.state[by_name_old[n]]["exp_avg"]), n
            assert torch.equal(st["exp_avg_sq"], opt.state[by_name_old[n]]["exp_avg_sq"]), n
            assert st["step"] == opt.state[by_name_old[n]]["step"]
    with pytest.raises(ValueError):
        X.merge_optimizer_state(saved, opt2.state_dict(), 2)


# --------------------------------------------------------------------- the heads run on the supervised stretch

def test_span_of_is_the_supervised_stretch_widened_to_the_unit():
    ok = torch.zeros(2, 1024)
    assert X.span_of(ok, 16) is None
    ok[0, 300:500] = 1
    ok[1, 420:610] = 1
    assert X.span_of(ok, 16) == (288, 624) and X.span_of(ok, 128) == (256, 640) and X.span_of(ok, 1) == (300, 610)
    ok[1, 1023] = 1
    assert X.span_of(ok, 128) == (256, 1024)


@pytest.mark.parametrize("kind", ["tracks", "binary"])
@pytest.mark.parametrize("by,b,length", [("length", 2, 2048), (None, 4, 1024), ("whole", 2, 2048)])
def test_running_the_heads_on_the_span_changes_neither_loss_nor_gradients(device, monkeypatch, tmp_path, kind, by, b,
                                                                         length):
    forced_replicas(monkeypatch)
    smooth_routing(monkeypatch)
    if kind == "tracks":
        write_store(tmp_path / "s", total=b * length)
    else:
        write_labels(tmp_path / "s", total=b * length)
    st = X.open_store(tmp_path / "s")
    cfg = small("v2").config.to_dict() | {"xheads": [["h", len(st.ids)]]}
    torch.manual_seed(2)
    m = G.KronGenome(G.KronGenomeConfig(**cfg)).to(device).eval()
    seq, seg, ctx, extra = batch_for(b, length, device)
    want = torch.stack([torch.from_numpy(st.window(r * length, length, length)) for r in range(b)])
    split = torch.ones(b, length, dtype=torch.long)
    split[0, :700] = 4
    ok = X.supervised(split, center=0.375)
    span = X.span_of(ok, 16)
    assert span is not None and span[1] - span[0] < length // 2
    res = []
    for use in (None, span):
        m.zero_grad()
        m.x_span = use
        if by == "whole":
            m(seq, seg, ctx, extra)
            lo, hi = m.last_x_at
            assert (lo, hi) == (use or (0, length)) and m.last_x["h"].shape[1] == hi - lo
            loss = X.head_loss(m.last_x["h"], want[:, lo:hi].to(device), ok[:, lo:hi].to(device), st.consts(device), kind)
        else:
            pieces, _ = m.forward_split(seq, seg, ctx, extra, devices=[device, device], by=by)
            assert all(p.x["h"].shape[1] == p.x_at[1] - p.x_at[0] for p in pieces)
            if use is not None:
                assert all(use[0] <= p.x_at[0] <= p.x_at[1] <= use[1] or p.x_at[0] == p.x_at[1] for p in pieces)
            loss = X.split_head_loss(pieces, "h", want, ok, st.consts, device, kind)
        loss.backward()
        res.append((loss.detach(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}))
    (l0, g0), (l1, g1) = res
    assert torch.allclose(l1, l0, rtol=1e-5, atol=1e-7) and g0.keys() == g1.keys()
    m.x_span = None
    for n, g in g0.items():
        loose = device.type == "cuda" and n.split(".")[0] in UPSTREAM
        scale = float(g.abs().max()) + 1e-12
        assert float((g1[n] - g).abs().max()) <= (5e-3 if loose else 1e-4) * scale + 1e-9, n


def test_a_flipped_binned_window_is_in_its_new_channels_units(tmp_path):
    p = tmp_path / "b"
    p.mkdir()
    rng = np.random.default_rng(1)
    target = rng.random((32, 3)).astype(np.float16)
    target.tofile(p / "target.f16")
    target.tofile(p / "log1p.f16")
    (p / "binned.json").write_text(json.dumps(dict(
        ids=["a", "b_P", "b_M"], cells=32, bin=128, total_bases=4096, genome="toy", scales=[2.0, 3.0, 3.5],
        nonzero_mean=[0.8, 1.5, 1.2], assays=["DNase-seq", "total RNA-seq", "total RNA-seq"])))
    st = X.BinnedTrackStore.open(p)
    assert np.allclose(st.flip_gain, [1.0, (1.2 / 1.5) ** 0.75, (1.5 / 1.2) ** 0.75])
    f = st.window(0, 1024, 1024, flip=True).astype(np.float32)
    back = target[:8][::-1].astype(np.float32)
    assert np.allclose(f[:, 0, 0], back[:, 0]) and np.allclose(f[:, :, 1], back[:, [0, 2, 1]])   # log1p: no gain
    # the minus strand's cells, moved to the plus channel: signal / 1.2 became signal / 1.5, to the power 0.75
    assert np.allclose(f[:, 1, 0], back[:, 2] * (1.2 / 1.5) ** 0.75, rtol=2e-3)
    assert np.allclose(f[:, 2, 0], back[:, 1] * (1.5 / 1.2) ** 0.75, rtol=2e-3)


def test_a_channel_counts_only_where_its_source_covered_the_window():
    import polars as pl

    contigs = pl.DataFrame(dict(chrom=["chr1", "chr1", "chrY"], start=[0, 5000, 0], end=[4096, 6024, 2048],
                                offset=[0, 4096, 5120]))
    gaps = X.unobserved_spans([[], ["chrY:0-2048"], ["chr1:5000-6024", "chrY:0-2048"]], contigs)
    assert [g.tolist() for g in gaps] == [[], [[5120, 7168]], [[4096, 5120], [5120, 7168]]]
    st = X.BinnedTrackStore(path=None, ids=["a", "b", "c"], target=None, log1p=None, bin=128, scales=None,
                            nonzero_mean=None, is_rna=None, swap=None, genome="toy", gaps=gaps)
    assert st.covered(0, 4096).tolist() == [True, True, True]         # chr1's first stretch: every source has it
    assert st.covered(4096, 1024).tolist() == [True, True, False]     # the second: channel c's file left it out
    assert st.covered(5120, 1024).tolist() == [True, False, False]    # chrY
    assert st.covered(4000, 200).tolist() == [True, True, False]      # a window that only touches such a stretch
    with pytest.raises(ValueError):
        X.unobserved_spans([["chr9:0-10"]], contigs)


def test_a_rebuilt_store_is_taken_only_when_asked_and_only_when_nothing_else_moved():
    st = X.Stage(X.StagePlan(heads=["dnase"]))
    v1 = dict(ids=["a", "b"], scales=[2.0, 3.0], nonzero_mean=[0.5, 0.7], bin=128, record_sha256="one")
    v2 = dict(v1, record_sha256="two")
    st.activate("dnase", v1)
    with pytest.raises(ValueError, match="record_sha256 differ"):
        st.activate("dnase", v2)                                      # not by accident
    with pytest.raises(ValueError, match="scales"):
        st.activate("dnase", dict(v2, scales=[2.0, 3.5]), rebuilt=True)   # another encoding is another store
    st.activate("dnase", v2, rebuilt=True)
    assert st.state["stores"]["dnase"] == v2
    assert st.state["store_changes"] == [dict(head="dnase", genome=None, stage_step=st.state["stage_step"], was="one", now="two")]
    st.activate("dnase", v2)                                          # from then on v2 is the head's store
    with pytest.raises(ValueError):
        st.activate("dnase", v1)


def test_methylation_channels_have_keys_and_two_experiments_of_a_biosample_stay_apart(tmp_path):
    p = tmp_path / "m"
    p.mkdir()
    np.full((4, 3), 0.5, dtype=np.float16).tofile(p / "fraction.f16")
    (p / "methyl.json").write_text(json.dumps(dict(
        ids=["E1", "E2", "E3"], cells=4, bin=128, genome="toy", total_bases=512, encoding="float16 fraction",
        tracks=[dict(id="E1", biosample="liver"), dict(id="E2", biosample="heart"), dict(id="E3", biosample="liver")])))
    keys = X.channel_keys(X.open_store(p))
    assert keys == [("WGBS", "", "liver", ""), ("WGBS", "", "heart", ""), ("WGBS", "", "liver#2", "")]


def test_methylation_stores_of_two_genomes_share_a_head(tmp_path):
    def write(name, ids, bios, genome):
        p = tmp_path / name
        p.mkdir()
        np.full((8, len(ids)), 0.25 if genome == "h" else 0.75, dtype=np.float16).tofile(p / "fraction.f16")
        (p / "methyl.json").write_text(json.dumps(dict(
            ids=ids, cells=8, bin=128, genome=genome, total_bases=1024, encoding="float16 fraction",
            tracks=[dict(id=i, biosample=b) for i, b in zip(ids, bios)])))
        return X.open_store(p)

    both = X.SpeciesStores(write("h", ["H1", "H2"], ["liver", "heart"], "h"), {"m": write("m", ["M1", "M2"], ["heart", "lung"], "m")})
    assert both.kind == "fraction_binned" and both.bin == 128 and both.consts("cpu") == ()
    assert both.ids == ["H1", "H2", "m:M2"] and both.cols["m"].tolist() == [1, 2]     # heart is one channel
    w = both.window(0, 512, 512, genome="m")
    assert w.shape == (4, 3, 2) and w[:, 0].sum() == 0 and np.allclose(w[:, 1:, 0], 0.75) and (w[:, 1:, 1] == 1).all()
    assert both.mask("m").tolist() == [False, True, True] and both.swap.tolist() == [0, 1, 2]


def test_a_rebuilt_store_of_a_further_genome_is_taken_the_same_way():
    st = X.Stage(X.StagePlan(heads=["dnase"]))
    mouse = dict(ids=["m"], scales=[1.0], record_sha256="m1", path="/x/mm10/dnase-v1", channels=[0])
    v1 = dict(ids=["a"], scales=[2.0], record_sha256="h1", species={"mm10": mouse})
    v2 = dict(v1, species={"mm10": dict(mouse, record_sha256="m2", path="/x/mm10/dnase-v2")})
    st.activate("dnase", v1)
    with pytest.raises(ValueError, match="species.mm10.path, species.mm10.record_sha256 differ"):
        st.activate("dnase", v2)
    with pytest.raises(ValueError, match="species.mm10.channels"):    # the mouse channels moved: another head layout
        st.activate("dnase", dict(v2, species={"mm10": dict(v2["species"]["mm10"], channels=[1])}), rebuilt=True)
    with pytest.raises(ValueError, match="species.rn7"):              # a genome more is not a rebuild
        st.activate("dnase", dict(v2, species=dict(v2["species"], rn7=mouse)), rebuilt=True)
    st.activate("dnase", dict(v2, record_sha256="h2"), rebuilt=True)  # both genomes' stores rebuilt at once
    assert [(c["genome"], c["was"], c["now"]) for c in st.state["store_changes"]] == [(None, "h1", "h2"), ("mm10", "m1", "m2")]


def test_a_further_genomes_store_in_another_unit_is_taken_only_when_asked_and_never_the_primarys():
    """The liver stores of 21 Dec 2026: fold enrichment without a pseudocount in place of the first build, so each
    of the 14 genomes' scales and non-zero means moved while its channels and their head columns did not."""
    st = X.Stage(X.StagePlan(heads=["chip"]))
    pig = dict(ids=["H3K27ac"], scales=[3.78], nonzero_mean=[0.695], bin=128, genome="pig", total_bases=10,
               record_sha256="p1", path="/x/pig/liver-v1", channels=[0])
    dog = dict(pig, genome="dog", record_sha256="d1", path="/x/dog/liver-v1", scales=[3.7], nonzero_mean=[0.6])
    v1 = dict(ids=["a"], scales=[2.0], nonzero_mean=[0.5], bin=128, record_sha256="h1", species={"pig": pig, "dog": dog})
    pig2 = dict(pig, scales=[4.05], nonzero_mean=[1.179], record_sha256="p2", path="/x/pig/liver-v2")
    v2 = dict(v1, species={"pig": pig2, "dog": dog})
    st.activate("chip", v1)
    with pytest.raises(ValueError, match="species.pig.nonzero_mean.*species_reunit=True"):
        st.activate("chip", v2)                                       # not by accident
    with pytest.raises(ValueError, match="species.pig.nonzero_mean, species.pig.scales differ"):
        st.activate("chip", v2, rebuilt=True)                         # a rebuild keeps its constants: not this
    with pytest.raises(ValueError, match="species.pig.channels"):     # another head column is another layout
        st.activate("chip", dict(v2, species={"pig": dict(pig2, channels=[1]), "dog": dog}), species_reunit=True)
    with pytest.raises(ValueError, match="species.pig.ids"):          # other channels are another store
        st.activate("chip", dict(v2, species={"pig": dict(pig2, ids=["H3K4me3"]), "dog": dog}), species_reunit=True)
    with pytest.raises(ValueError, match="species.pig.bin"):
        st.activate("chip", dict(v2, species={"pig": dict(pig2, bin=32), "dog": dog}), species_reunit=True)
    with pytest.raises(ValueError, match=r"\(nonzero_mean differ\)"):  # the primary's constants are never excused
        st.activate("chip", dict(v2, nonzero_mean=[0.9]), species_reunit=True)
    with pytest.raises(ValueError, match=r"\(record_sha256 differ\)"):  # nor its record, without rebuilt
        st.activate("chip", dict(v2, record_sha256="h2"), species_reunit=True)
    with pytest.raises(ValueError, match="species.cat differ"):       # a genome more is an addition, asked apart
        st.activate("chip", dict(v2, species=dict(v2["species"], cat=dog)), species_reunit=True)
    step = st.state["stage_step"]
    st.activate("chip", v2, species_reunit=True)
    assert st.state["stores"]["chip"] == v2
    assert st.state["store_changes"] == [dict(head="chip", genome="pig", stage_step=step, was="p1", now="p2",
                                              scales=[[3.78], [4.05]], nonzero_mean=[[0.695], [1.179]])]
    st.activate("chip", v2)                                           # from then on v2 is the head's store
    with pytest.raises(ValueError):
        st.activate("chip", v1)
    # the primary rebuilt on its old constants and a further genome in another unit, in one restart
    dog2 = dict(dog, nonzero_mean=[0.9], record_sha256="d2", path="/x/dog/liver-v2")
    st.activate("chip", dict(v2, record_sha256="h2", species={"pig": pig2, "dog": dog2}), rebuilt=True, species_reunit=True)
    assert [(c["genome"], c["was"], c["now"], c.get("nonzero_mean")) for c in st.state["store_changes"][1:]] == [
        (None, "h1", "h2", None), ("dog", "d1", "d2", [[0.6], [0.9]])]


def test_genomes_added_to_a_heads_store_are_taken_only_when_asked_and_only_as_additions():
    st = X.Stage(X.StagePlan(heads=["splice"]))
    mouse = dict(ids=["m"], record_sha256="m1", path="/x/mm10/s", channels=[0])
    rat = dict(ids=["r"], record_sha256="r1", path="/x/rn7/s", channels=[0])
    v1 = dict(ids=["a"], record_sha256="h1", species={"mm10": mouse})
    more = dict(v1, species={"mm10": mouse, "rn7": rat})
    st.activate("splice", v1)
    with pytest.raises(ValueError, match="species.rn7 differ.*species_added=True"):
        st.activate("splice", more)
    with pytest.raises(ValueError, match="species.mm10 differ"):       # a genome taken away is not an addition
        st.activate("splice", dict(v1, species={"rn7": rat}), species_added=True)
    with pytest.raises(ValueError, match="ids differ"):                # nor is another head layout
        st.activate("splice", dict(more, ids=["a", "b"]), species_added=True)
    with pytest.raises(ValueError, match="species.mm10.channels"):
        st.activate("splice", dict(more, species={"mm10": dict(mouse, channels=[1]), "rn7": rat}), species_added=True)
    st.activate("splice", more, species_added=True)
    assert st.state["stores"]["splice"] == more and st.state["active"]["splice"] == 0
    assert [(c["genome"], c["was"], c["now"]) for c in st.state["store_changes"]] == [("rn7", None, "r1")]
    st.activate("splice", more)                                        # the same store again: nothing to say
    both = dict(more, record_sha256="h2", species=dict(more["species"], gg6=rat))
    with pytest.raises(ValueError, match="record_sha256 differ"):      # added genomes do not excuse a rebuilt record
        st.activate("splice", both, species_added=True)
    st.activate("splice", both, species_added=True, rebuilt=True)
    assert len(st.state["store_changes"]) == 3


def test_a_store_marks_where_unique_and_multi_versions_disagree(tmp_path):
    p = tmp_path / "m"
    p.mkdir()
    ids = ["a", "c_P", "c_M", "amulti", "cmulti_P", "cmulti_M", "lonely"]
    np.zeros((32, 7), dtype=np.float16).tofile(p / "target.f16")
    np.zeros((32, 7), dtype=np.float16).tofile(p / "log1p.f16")
    (p / "binned.json").write_text(json.dumps(dict(
        ids=ids, cells=32, bin=128, total_bases=4096, genome="toy", scales=[1.0] * 7, nonzero_mean=[1.0] * 7,
        assays=["DNase-seq"] + ["CAGE"] * 2 + ["DNase-seq"] + ["CAGE"] * 2 + ["DNase-seq"])))
    assert not X.BinnedTrackStore.open(p).disagrees(0, 1024, 1024).any()          # no mask file: nothing is marked
    mask = np.zeros((32, 3), dtype=np.uint8)
    mask[1, 0], mask[2, 1], mask[5, 2] = 1, 1, 1
    mask.tofile(p / "multi_mask.u8")
    (p / "multi_mask.json").write_text(json.dumps(dict(pairs=[
        dict(unique="a", multi="amulti"), dict(unique="c_P", multi="cmulti_P"), dict(unique="c_M", multi="cmulti_M")])))
    st = X.BinnedTrackStore.open(p)
    d = st.disagrees(0, 1024, 2048)
    assert d.shape == (16, 7) and d.sum() == 6 and not d[:, 6].any() and not d[8:].any()
    assert d[1, [0, 3]].all() and d[2, [1, 4]].all() and d[5, [2, 5]].all()
    f = st.disagrees(0, 1024, 2048, flip=True)                # rows reversed, a strand's mark on its partner's channel
    assert f[6, [0, 3]].all() and f[5, [2, 5]].all() and f[2, [1, 4]].all() and f.sum() == 6
    k = st.keep(0, 1024, 2048)                                # only the unique member of a pair is left out
    assert (~k).sum() == 3 and not k[1, 0] and not k[2, 1] and not k[5, 2] and k[:, 3:].all()


def test_a_kept_out_value_does_not_reach_a_binned_heads_loss():
    from types import SimpleNamespace

    torch.manual_seed(3)
    b, cells, t, bin_ = 2, 8, 3, 128
    pred = torch.randn(b, cells, t)
    want = torch.rand(b, cells, t, 2)
    ok = torch.ones(b, cells * bin_)
    keep = torch.ones(b, cells, t, dtype=torch.bool)
    full = X.head_loss(pred, want, ok, (), "tracks_binned", bin_)
    assert torch.allclose(X.head_loss(pred, want, ok, (), "tracks_binned", bin_, keep=keep), full)
    keep[0, 2:5, 1] = False
    masked = X.head_loss(pred, want, ok, (), "tracks_binned", bin_, keep=keep)
    assert not torch.allclose(masked, full)
    pred2, want2 = pred.clone(), want.clone()
    pred2[0, 2:5, 1], want2[0, 2:5, 1] = 7.0, 9.0                    # what is kept out may hold anything
    assert torch.allclose(X.head_loss(pred2, want2, ok, (), "tracks_binned", bin_, keep=keep), masked)
    # the same from the pieces of a split window: two halves of the cells, each with its part of keep
    cpu = torch.device("cpu")
    pieces = [SimpleNamespace(rows=slice(0, b), x={"h": pred[:, a // bin_:z // bin_]}, x_at=(a, z), device=cpu)
              for a, z in ((0, 4 * bin_), (4 * bin_, 8 * bin_))]
    got = X.split_head_loss(pieces, "h", want, ok, lambda d: (), cpu, "tracks_binned", bin_, keep=keep)
    assert torch.allclose(got, masked, rtol=1e-5)
    with pytest.raises(ValueError):           # a per-base track store has no keep (a label store has: its unknown values)
        X.head_loss(pred, want[..., 0], ok[:, :cells], (), "tracks", keep=keep)


def binned(p, ids, assays, bios, nz, genome="toy"):
    p.mkdir()
    np.zeros((8, len(ids)), dtype=np.float16).tofile(p / "target.f16")
    np.zeros((8, len(ids)), dtype=np.float16).tofile(p / "log1p.f16")
    (p / "binned.json").write_text(json.dumps(dict(
        ids=ids, cells=8, bin=128, total_bases=1024, genome=genome, scales=[1.0] * len(ids), nonzero_mean=nz,
        assays=assays, tracks=[dict(assay=a, biosample=b, target="") for a, b in zip(assays, bios)])))
    return X.BinnedTrackStore.open(p)


def test_a_further_genomes_store_says_how_its_channels_are_shared(tmp_path):
    a = binned(tmp_path / "a", ["h1", "h2"], ["ATAC-seq"] * 2, ["K562", "leukemia:K562"], [0.6, 0.7])
    b = binned(tmp_path / "b", ["t1", "t2"], ["ATAC-seq"] * 2, ["K562", "K562"], [1.9, 2.1], genome="other")
    sp = X.SpeciesStores(a, {"other": b})
    assert sp.cols["other"].tolist() == [0, 2]                 # by key: the first shares, the second is new
    # each genome's rows decode with their own constants on the shared output
    assert sp.consts("cpu")[1].tolist() == pytest.approx([0.6, 0.7, 2.1])
    assert sp.consts("cpu", genome="other")[1].tolist() == pytest.approx([1.9, 0.7, 2.1])
    (tmp_path / "b" / "share.json").write_text(json.dumps(dict(share="none")))
    assert X.SpeciesStores(a, {"other": b}).cols["other"].tolist() == [2, 3]       # another kind of value: apart
    (tmp_path / "b" / "share.json").write_text(json.dumps(dict(share="none", to={"t2": "h2"})))
    assert X.SpeciesStores(a, {"other": b}).cols["other"].tolist() == [2, 1]       # named outright
    (tmp_path / "b" / "share.json").write_text(json.dumps(dict(to={"t1": None})))
    assert X.SpeciesStores(a, {"other": b}).cols["other"].tolist() == [2, 0]       # kept apart; the next takes the key
    (tmp_path / "b" / "share.json").write_text(json.dumps(dict(to={"t1": "nope"})))
    with pytest.raises(ValueError):
        X.SpeciesStores(a, {"other": b})


def test_strains_of_one_species_share_a_channel_the_primary_genome_lacks(tmp_path):
    """Two further genomes (strains of one species) with a channel the primary has no match for: the first brings it
    as its own, the second names it (``to``: ``<first genome>:<id>``) and trains the same output; without the name
    each strain gets a channel of its own, and naming a later genome's channel is refused."""
    a = binned(tmp_path / "a", ["h1"], ["ATAC-seq"], ["K562"], [0.6])
    s1 = binned(tmp_path / "s1", ["liver_rna"], ["RNA-seq"], ["hepatocyte"], [1.0], genome="strain1")
    s2 = binned(tmp_path / "s2", ["liver_rna"], ["RNA-seq"], ["hepatocyte"], [1.2], genome="strain2")
    apart = X.SpeciesStores(a, {"strain1": s1, "strain2": s2})
    assert apart.ids == ["h1", "strain1:liver_rna", "strain2:liver_rna"]
    (tmp_path / "s2" / "share.json").write_text(json.dumps(dict(to={"liver_rna": "strain1:liver_rna"})))
    both = X.SpeciesStores(a, {"strain1": s1, "strain2": s2})
    assert both.ids == ["h1", "strain1:liver_rna"]
    assert both.cols["strain1"].tolist() == [1] and both.cols["strain2"].tolist() == [1]
    assert both.mask("strain2").tolist() == [False, True] and both.mask("strain1").tolist() == [False, True]
    assert both.consts("cpu", genome="strain2")[1].tolist() == pytest.approx([0.6, 1.2])   # its own constants there
    with pytest.raises(ValueError):                           # the order matters: strain2 comes after strain1
        X.SpeciesStores(a, {"strain2": s2, "strain1": s1})
    # a checkpoint's stage names its columns as the live head does, so an --init matches every readout row: the
    # shared column bears the first strain's name (named by the last, it matched nothing and started fresh, 21 Dec)
    assert X.identity_channel_ids(both.identity) == both.ids
    assert X.identity_channel_ids(apart.identity) == apart.ids
    assert X.identity_channel_ids(a.identity) == a.ids                                    # no further genome
    gap = dict(both.identity, species={"strain1": dict(both.identity["species"]["strain1"], channels=[3])})
    assert X.identity_channel_ids(gap) == ["h1"]             # a column no genome names: the primary's ids alone
