"""track_bench.py on a toy genome: targets frozen from a binned store on windows moved to its grid, a small model's
head scored on them, and a report that ranks a good prediction over a noisy one on the windows and channels both have."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

import kron_core.blocks
from kron_dna import genome as G

ROOT = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_track_bench_targets_score_report(tmp_path, monkeypatch):
    from kron_core.testing import CausalMixer
    from test_kron_dna_split import small
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    TB, BT = load("track_bench"), load("bin_track_store")
    rng = np.random.default_rng(0)
    n, t = 3 * TB.WIN, 4
    g = tmp_path / "genome" / "toy"
    g.mkdir(parents=True)
    rng.integers(0, 4, n).astype(np.uint8).tofile(g / "bases.u8")
    pl.DataFrame(dict(chrom=["chr1"], start=[0], end=[n], offset=[0])).write_parquet(g / "contigs.parquet")
    dense = rng.integers(0, 40, (n, t), dtype=np.uint8)
    for a in range(5000, n - 5000, 9000):                       # peaks, 600 bases wide, in every channel
        dense[a:a + 600] = rng.integers(150, 255, (1, t), dtype=np.uint8)
    src = tmp_path / "dense"
    src.mkdir()
    dense.tofile(src / "dense.u8")
    (src / "dense.json").write_text(json.dumps(dict(
        ids=[f"TF{k}|cell" for k in range(t)], total_bases=n, n_tracks=t, scales=[3.0] * t, assays=["ChIP-seq"] * t,
        nonzero_mean=[1.0] * t, mean_stride=64, encoding="uint8 = log1p(signal)/log1p_scale*255, clipped", genome="toy",
        tracks=[dict(id=f"TF{k}|cell", target=f"TF{k}", biosample="cell") for k in range(t)])))
    store = tmp_path / "binned"
    BT.main(src, store, bin=128, part=0, parts=1, block_cells=2048)
    monkeypatch.setattr(TB, "interim_dir", lambda *a: g)
    pl.DataFrame(dict(window_id=["w0", "w1"], chrom=["chr1"] * 2, start=[70, TB.WIN + 300], end=[70 + TB.WIN, 2 * TB.WIN + 300],
                      bases_offset=[70, TB.WIN + 300])).write_csv(tmp_path / "w.csv")
    bench = tmp_path / "bench"
    TB.targets(bench, windows=tmp_path / "w.csv", store=store, name="toy")
    win = pl.read_csv(bench / "windows.csv")
    assert win["bases_offset"].to_list() == [0, TB.WIN + 256] and win["start"].to_list() == [0, TB.WIN + 256]    # on the grid
    tgt = np.load(bench / "target_128.npy").astype(np.float32)
    want = np.log1p(np.expm1(dense[:TB.WIN].astype(np.float64) / 255 * 3.0)).reshape(-1, 128, t).mean(1)
    assert tgt.shape == (2, 1024, t) and np.allclose(tgt[0], want, atol=2e-2)
    with pytest.raises(Exception, match="frozen"):
        TB.targets(bench, windows=tmp_path / "w.csv", store=store, name="toy")
    # two made-up sources: a near-perfect one on everything, a noisy one on window 0 and channels 0 and 2 only
    for label, rows, chans, noise in (("good", [0, 1], [0, 1, 2, 3], 0.05), ("noisy", [0], [0, 2], 1.0)):
        d = bench / "pred" / label
        d.mkdir(parents=True)
        p = tgt[rows][:, :, chans] + noise * rng.standard_normal((len(rows), 1024, len(chans))).astype(np.float32)
        np.save(d / "tracks_128.npy", p)
        (d / "index.json").write_text(json.dumps(dict(label=label, windows=rows, channels=chans)))
    # a small model with a head at 128 bases on the store's channels
    cfg = G.KronGenomeConfig(**{**small("v2").config.to_dict(), "xheads": [["chip", t, 128]], "xhead_kind": "kron",
                                "xhead_width": 64})
    torch.manual_seed(0)
    torch.save(dict(config=cfg.to_dict(), model=G.KronGenome(cfg).state_dict(), step=3), tmp_path / "ck.pt")
    kw = dict(head="chip", context=TB.WIN, device="cpu", dtype="fp32", chunk=0, limit=0)
    TB.score(bench, [f"m={tmp_path / 'ck.pt'}"], both_strands=True, **kw)
    TB.score(bench, [f"m1={tmp_path / 'ck.pt'}"], both_strands=False, **kw)
    m, m1 = (np.load(bench / "pred" / x / "tracks_128.npy") for x in ("m", "m1"))
    assert m.shape == (2, 1024, t) and np.isfinite(m).all() and (m >= 0).all() and not np.allclose(m, m1)
    with pytest.raises(Exception, match="no head"):
        TB.score(bench, [f"x={tmp_path / 'ck.pt'}"], both_strands=False, **{**kw, "head": "dnase"})
    TB.report(bench, labels="", peak_share=0.02, n_boot=100, seed=0)
    res = json.loads((bench / "report.json").read_text())
    gd, ns = res["labels"]["good"], res["labels"]["noisy"]
    assert gd["all"]["value"] > 0.99 and gd["peak_ap"]["value"] > 0.95 and (gd["windows"], gd["channels"]) == (2, 4)
    assert (ns["windows"], ns["channels"]) == (1, 2) and ns["all"]["value"] < gd["all"]["value"]
    pair = res["pairs"]["good minus noisy"]
    assert (pair["windows"], pair["channels"]) == (1, 2) and pair["all"]["diff"] > 0.1 and pair["all"]["ci"][0] > 0
    assert pair["peak_ap"]["good"] > 0.95 > pair["peak_ap"]["noisy"] and pair["peak_ap"]["diff"] > 0.1
    fine = torch.arange(4096 * 2, dtype=torch.float32).reshape(4096, 2)          # a head at 32 bases: 4 cells per 128
    assert TB.pool_cells(fine).shape == (1024, 2) and TB.pool_cells(fine)[1].tolist() == [11.0, 12.0]
    assert abs(res["labels"]["m"]["all"]["value"]) < 0.5                      # an untrained head: about nothing
    ch = pl.read_csv(bench / "channels.csv")
    assert ch.filter(pl.col("label") == "noisy")["id"].to_list() == ["TF0|cell", "TF2|cell"]
    TB.report(bench, labels="^good$", peak_share=0.02, n_boot=10, seed=0)
    assert list(json.loads((bench / "report.json").read_text())["labels"]) == ["good"]
    # the pieces: peak cells are a channel's top share, Pearson from summed moments, AP
    y = np.zeros((1, 100, 1), dtype=np.float32)
    y[0, :5, 0] = [9, 8, 7, 6, 5]
    y[0, 5:, 0] = np.linspace(0, 1, 95)
    pk = TB.peak_cells(y, np.ones((1, 1), dtype=bool), 0.03)
    assert pk[0, :, 0].sum() == 3 and pk[0, :3, 0].all()
    x = rng.standard_normal((2, 50, 3))
    z = x * 0.5 + rng.standard_normal((2, 50, 3))
    r = TB.pearson_from(TB.moments(x, z, np.ones_like(x, dtype=bool)).sum(0))
    assert np.allclose(r, [np.corrcoef(x[:, :, c].ravel(), z[:, :, c].ravel())[0, 1] for c in range(3)])
    assert TB.average_precision(np.array([3.0, 2.0, 1.0]), np.array([True, False, True])) == pytest.approx((1 + 2 / 3) / 2)


def test_alphagenome_output_lands_on_the_benchmarks_cells():
    """track_bench_ag.cells_of: the window's part of a context-wide output, per 128-base cell, tracks averaged per
    channel; a finer output is averaged into the cell."""
    AG = load("track_bench_ag")
    lo = (AG.CTX - AG.WIN) // 2
    v = np.zeros((AG.CTX // 128, 3), dtype=np.float32)
    v[lo // 128 + 5] = [2.0, 4.0, 9.0]
    v[lo // 128 - 1] = 100.0                                    # the cell before the window: not kept
    c = AG.cells_of(v, 128, lo, [[0, 1], [2]])
    assert c.shape == (1024, 2) and c[5].tolist() == [3.0, 9.0] and c.sum() == 12.0
    fine = np.repeat(v, 4, axis=0)                              # the same signal at 32 bases
    fine[lo // 32 + 5 * 4] = [10.0, 4.0, 9.0]                   # one quarter of the cell differs in a track
    assert AG.cells_of(fine, 32, lo, [[0, 1], [2]])[5].tolist() == [4.0, 9.0]


def test_shared_specific_tells_where_from_which():
    """A prediction that knows only how strong a cell is over all channels has the shared part and none of the
    specific one; channel units drop out."""
    TB = load("track_bench")
    rng = np.random.default_rng(0)
    shared, own = rng.normal(size=(3, 200, 1)), rng.normal(size=(3, 200, 6))
    y = shared + own
    ok = np.ones(y.shape, dtype=bool)
    ok[0, :, 2] = False                                         # a channel one window does not cover
    scale = np.array([1.0, 5, 0.1, 2, 3, 7])                    # the prediction's own units per channel
    (sp, sy), (dp, dy) = TB.shared_specific(np.broadcast_to(shared, y.shape) * scale + 4, y, ok)
    r = lambda a, b, m: float(np.nanmean(TB.pearson_from(TB.moments(a, b, m).sum(0))))
    assert r(sp, sy, ok.any(2, keepdims=True)) > 0.9 and abs(r(dp, dy, ok)) < 0.1
    (sp, sy), (dp, dy) = TB.shared_specific(y * scale, y, ok)
    assert r(sp, sy, ok.any(2, keepdims=True)) > 0.999 and r(dp, dy, ok) > 0.999


def test_a_pair_is_scored_on_the_channels_both_have_defined():
    """paired_ci: a channel where one side is constant inside peaks (no Pearson) leaves both sides' means and every
    bootstrap draw's difference, so a paired interval never mixes channel sets (Astra's review, 12 Dec)."""
    TB = load("track_bench")
    rng = np.random.default_rng(1)
    y = rng.normal(size=(6, 50, 3))
    a = y + 0.3 * rng.normal(size=y.shape)
    b = y + 0.3 * rng.normal(size=y.shape)
    b[:, :, 0] = 1.0                                             # side b is flat on channel 0
    a[:, :, 1] = y[:, :, 1]                                      # side a is exact on channel 1, close on channel 2
    m = np.ones(y.shape, dtype=bool)
    pc = TB.paired_ci(dict(peak=TB.moments(a, y, m)), dict(peak=TB.moments(b, y, m)), 200, 0)["peak"]
    ra, rb = (TB.pearson_from(TB.moments(x, y, m).sum(0)) for x in (a, b))
    assert pc["channels"] == 2 and np.isnan(rb[0])
    assert abs(pc["a"] - ra[1:].mean()) < 1e-12 and abs(pc["b"] - rb[1:].mean()) < 1e-12     # channel 0 in neither mean
    assert pc["ci"][0] <= pc["diff"] <= pc["ci"][1] and pc["diff"] > 0
    same = TB.paired_ci(dict(peak=TB.moments(a, y, m)), dict(peak=TB.moments(a, y, m)), 50, 0)["peak"]
    assert same["diff"] == 0 and same["ci"] == [0.0, 0.0]
