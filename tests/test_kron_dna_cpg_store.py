"""A single-CpG store read as windows of one-base cells: each site on its cytosine as the window is read, the
fraction loss and the score counting measured sites only, a window without a CpG giving nothing."""
from __future__ import annotations

import json

import numpy as np
import torch

from kron_dna import xheads as X

C, G = 1, 2                                               # genome.BASES = "ACGTN"
COMP = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def write(path, total=400, t=3, seed=0):
    """A genome of A and T with a CG every 7 bases from 5 on (none in bases 200:260), and the store of those CpGs."""
    rng = np.random.default_rng(seed)
    bases = rng.choice(np.array([0, 3], dtype=np.uint8), total)
    pos = np.array([p for p in range(5, total - 2, 7) if not 195 <= p < 262], dtype=np.int64)
    bases[pos], bases[pos + 1] = C, G
    val = rng.random((len(pos), t)).astype(np.float16)
    val[rng.random(val.shape) < .3] = np.nan
    val[0] = .25                                          # the first site is known in every profile
    path.mkdir(parents=True)
    pos.tofile(path / "pos.i64")
    val.tofile(path / "values.f16")
    (path / "cpg.json").write_text(json.dumps(dict(ids=["a", "b", "c"][:t], sites=len(pos), genome="toy",
                                                   total_bases=total, source="toy", encoding="toy")))
    return bases, pos, val


def test_a_window_labels_each_measured_cytosine_and_nothing_else(tmp_path):
    bases, pos, val = write(tmp_path / "s")
    st = X.open_store(tmp_path / "s")
    assert isinstance(st, X.CpGStore) and st.kind == "fraction_binned" and st.bin == 1 and st.total_bases == 400
    w = st.window(40, 120, 160)
    assert w.shape == (160, 3, 2) and not w[120:].any()
    inside = (pos >= 40) & (pos < 160)
    labelled = np.flatnonzero(w[..., 1].any(1))
    assert set(labelled) <= set(pos[inside] - 40) and (bases[labelled + 40] == C).all()
    known = np.isfinite(val[inside])
    got = w[pos[inside] - 40]
    assert np.array_equal(got[..., 1] > 0, known) and np.allclose(got[..., 0][known], val[inside][known])
    assert not got[..., 0][~known].any()
    assert X.channel_keys(st) == [("WGBS", "", i, "") for i in "abc"]
    assert st.differences(json.loads(json.dumps(st.identity))) == []
    assert st.differences(dict(st.identity, sites=1)) != []


def test_a_flipped_window_labels_the_cytosine_of_the_same_cpg_on_the_other_strand(tmp_path):
    bases, pos, val = write(tmp_path / "s")
    st = X.open_store(tmp_path / "s")
    at, take = 37, 131                                    # edges that cut CpGs: a site at the last base, one before the first
    read = COMP[bases[at:at + take][::-1]]                # the window as the model reads it flipped
    w, f = st.window(at, take, take), st.window(at, take, take, flip=True)
    here = np.flatnonzero(f[..., 1].any(1))
    assert len(here) and (read[here] == C).all() and (read[np.minimum(here + 1, take - 1)][here + 1 < take] == G).all()
    for i in here:                                        # the same values as the forward strand's cytosine of that CpG
        p = at + take - 1 - i - 1                         # the forward cytosine: one base before the guanine read here
        k = int(np.searchsorted(pos, p))
        assert pos[k] == p
        known = np.isfinite(val[k])
        assert np.array_equal(f[i, :, 1] > 0, known) and np.allclose(f[i, :, 0][known], val[k][known])
    # a CpG whose guanine is the window's first base is labelled flipped only; one whose cytosine is its last, forward only
    assert st.window(6, 6, 6, flip=True)[5, :, 1].all() and not st.window(6, 6, 6)[..., 1].any()      # the CpG at 5, 6
    assert st.window(0, 6, 6)[5, :, 1].all() and not st.window(0, 6, 6, flip=True)[..., 1].any()
    assert np.array_equal(st.reads(at, take, take, flip=True), f[..., 1].astype(np.float32))


def test_a_window_without_a_cpg_is_empty_and_costs_nothing(tmp_path):
    write(tmp_path / "s")
    st = X.open_store(tmp_path / "s")
    w = torch.as_tensor(st.window(204, 56, 64))[None]
    assert not w.any()
    pred = torch.randn(1, 64, 3, requires_grad=True)
    loss = X.head_loss(pred, w, torch.ones(1, 64), (), kind=st.kind, bin=1)
    assert float(loss.detach()) == 0.0
    loss.backward()
    assert not pred.grad.any()
    assert st.window(0, 0, 64).shape == (64, 3, 2)


def test_the_loss_and_the_score_count_known_sites_only_and_the_loss_is_least_at_the_fraction(tmp_path):
    bases, pos, val = write(tmp_path / "s")
    st = X.open_store(tmp_path / "s")
    want = torch.as_tensor(np.stack([st.window(0, 200, 200), st.window(200, 200, 200, flip=True)]))
    ok = torch.ones(2, 200)
    ok[0, :100] = 0
    known = want[..., 1] > 0
    best = torch.logit(want[..., 0].float().clamp(1e-3, 1 - 1e-3))
    at = X.head_loss(best, want, ok, (), kind=st.kind, bin=1)
    assert at < X.head_loss(best + 1.0, want, ok, (), kind=st.kind, bin=1)
    moved = best.clone()
    moved[~known] += 9.0                                  # a base that is no measured CpG counts nothing
    moved[0, :100] -= 9.0                                 # nor does an unsupervised one
    assert torch.allclose(at, X.head_loss(moved, want, ok, (), kind=st.kind, bin=1))
    tot, n = X.fraction_sums(best, want, ok, 1)
    assert int(n) == int(known[0, 100:].sum() + known[1].sum()) and int(known.sum()) == int(np.isfinite(val).sum())
    pred, y = X.eval_pair(st, best, want, ())
    sc = st.scorer()
    sc.add(pred, y, vmask=want[..., 1])
    assert (sc.value() > 0.999).all() and sc.n.tolist() == np.isfinite(val).sum(0).tolist()


def test_a_per_base_tower_head_trains_on_the_store_and_split_pieces_give_the_whole_windows_loss(device, tmp_path, monkeypatch):
    from kron_dna import genome as G
    from test_kron_dna_split import batch_for, forced_replicas, small, smooth_routing

    forced_replicas(monkeypatch)
    smooth_routing(monkeypatch)
    b, length = 2, 1024
    write(tmp_path / "s", total=b * length)
    st = X.open_store(tmp_path / "s")
    cfg = small("v2").config.to_dict() | {"xheads": [["cpg", 3]], "xhead_towers": [["cpg", "short", 16]]}
    torch.manual_seed(2)
    m = G.KronGenome(G.KronGenomeConfig(**cfg)).to(device).eval()
    assert isinstance(m.xheads["cpg"], G.TowerHead) and m.xhead_bin["cpg"] == st.bin == 1
    dev = device
    seq, seg, ctx, extra = batch_for(b, length, dev)
    want = torch.stack([torch.from_numpy(st.window(r * length, length, length, flip=bool(r))) for r in range(b)])
    ok = torch.ones(b, length)
    m(seq, seg, ctx, extra)
    assert m.last_x["cpg"].shape == (b, length, 3)
    whole = X.head_loss(m.last_x["cpg"], want.to(dev), ok.to(dev), (), kind=st.kind, bin=1)
    whole.backward()
    assert float(m.xheads["cpg"].out.weight.grad.abs().max()) > 0          # the neighbourhood part learns
    m.zero_grad()
    pieces, _ = m.forward_split(seq, seg, ctx, extra, devices=[dev, dev], by="length")
    parts = X.split_head_loss(pieces, "cpg", want, ok, lambda d: (), dev, kind=st.kind, bin=1)
    assert torch.allclose(parts, whole, rtol=1e-4, atol=1e-6)


def test_a_cpg_head_trains_alone_through_genome_train_and_writes_its_profiles_to_the_record(genomes, tmp_path, monkeypatch):
    """A parent without the head, then --xhead cpg:STORE with a short tower, --init and --train-only xheads.cpg: the
    run trains and evaluates, nothing of the parent moves, and the run record lists the store's profiles (what
    ``cpg_bench.py score`` checks a head against)."""
    from test_kron_dna_multigenome import run
    from test_kron_dna_split import make_recipe_data, real_model_cpu, recipe
    nd = make_recipe_data(genomes)
    real_model_cpu(monkeypatch)
    from kron_dna import cli
    bases = np.fromfile(genomes["hgt"] / "bases.u8", dtype=np.uint8)
    pos = np.flatnonzero((bases[:-1] == C) & (bases[1:] == G)).astype(np.int64)
    assert len(pos) > 200
    rng = np.random.default_rng(5)
    val = rng.random((len(pos), 3)).astype(np.float16)
    val[rng.random(val.shape) < .2] = np.nan
    store = tmp_path / "cpg"
    store.mkdir()
    pos.tofile(store / "pos.i64")
    val.tofile(store / "values.f16")
    (store / "cpg.json").write_text(json.dumps(dict(ids=["a", "b", "c"], sites=len(pos), genome="hgt",
                                                    total_bases=len(bases), source="toy", encoding="toy")))
    base = recipe(nd, "v2") + ["--tokens-per-step", "4096", "--eval-every", "3"]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "parent", base + ["--curriculum", "2048:3"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    parent = torch.load(tmp_path / "parent" / "checkpoint.pt", map_location="cpu", weights_only=False)
    child = base + ["--curriculum", "2048:6", "--init", str(tmp_path / "parent" / "checkpoint.pt"), "--start-step", "3",
                    "--xhead", f"cpg:{store}", "--xhead-tower", "cpg=short:16", "--init-fresh", "xheads.cpg",
                    "--train-only", "xheads.cpg"]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "cpg-run", child)
    assert res.exit_code == 0, res.output + repr(res.exception)
    ck = torch.load(tmp_path / "cpg-run" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["config"]["xheads"] == [["cpg", 3]] and ck["config"]["xhead_towers"] == [["cpg", "short", 16]]
    new = {k for k in ck["model"] if k not in parent["model"]}
    assert new and all(k.startswith("xheads.cpg.") for k in new)
    assert all(torch.equal(v, ck["model"][k]) for k, v in parent["model"].items())
    assert float(ck["model"]["xheads.cpg.out.weight"].abs().sum()) > 0                      # the tower learned
    assert ck["run_record"]["xheads"]["stores"]["cpg"]["ids"] == ["a", "b", "c"]


from test_kron_dna_multigenome import genomes  # noqa: E402,F401  (a fixture)
