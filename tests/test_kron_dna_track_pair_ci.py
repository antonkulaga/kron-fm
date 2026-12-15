"""track_pair_ci.py: pooled Pearson from per-window moments equals the direct one, a side in its own units is put on
the target's scale, and the paired interval excludes zero for a clearly better model and not for an equal one."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "track_pair_ci", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "track_pair_ci.py")
TP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TP)


def toy(seed=0, w=30, cells=64, t=4):
    rng = np.random.default_rng(seed)
    want = rng.gamma(1.0, 2.0, (w, cells, t)).astype(np.float32)
    good = (want * np.exp(rng.normal(0, .2, want.shape))).astype(np.float32)
    poor = (want * np.exp(rng.normal(0, .9, want.shape))).astype(np.float32)
    return want, good, poor


def test_pooled_pearson_from_window_moments_is_the_direct_one_and_skips_missing_cells():
    want, good, _ = toy()
    good[3, :10, 1] = np.nan
    r = TP.pearson(TP.moments(good, want).sum(0))
    for k in range(4):
        x, y = np.log1p(good[..., k].ravel().astype(np.float64)), np.log1p(want[..., k].ravel().astype(np.float64))
        ok = np.isfinite(x)
        assert abs(r[k] - np.corrcoef(x[ok], y[ok])[0, 1]) < 1e-9
    flat = np.ones_like(want)
    assert np.isnan(TP.pearson(TP.moments(flat, want).sum(0))).all()


def test_rescaling_puts_another_unit_on_the_targets_scale():
    want, good, _ = toy()
    got = TP.rescaled(good * np.array([7.0, .1, 1.0, 30.0], dtype=np.float32), want)
    assert np.allclose(got.sum((0, 1)), want.sum((0, 1)), rtol=1e-4)


def test_draws_stay_inside_their_piece():
    idx = TP.draws_of([5, 3], draws=200, seed=1)
    assert idx.shape == (200, 8) and idx[:, :5].max() < 5 and idx[:, 5:].min() >= 5 and idx[:, 5:].max() < 8


def test_the_command_pairs_a_piecewise_side_with_whole_predictions(tmp_path):
    want, good, poor = toy()
    np.save(tmp_path / "t.npy", want)
    (tmp_path / "tracks.csv").write_text("channel,file_id,assay\n0,E0,ATAC\n1,E1,ATAC\n2,E2,RNA\n3,E3,eCLIP\n")
    a1, a2 = good[[2, 3, 4, 5, 6, 7, 8, 9, 10, 11]] * 5, good[[20, 21, 22, 23, 24, 25, 26, 27]] * .2   # their own units
    a1[..., 3], a2[..., 3] = np.nan, np.nan               # no counterpart for the last track
    np.save(tmp_path / "a1.npy", a1)
    np.save(tmp_path / "a2.npy", a2)
    (tmp_path / "a1.json").write_text(json.dumps(dict(windows=list(range(2, 12)))))
    (tmp_path / "a2.json").write_text(json.dumps(dict(windows=list(range(20, 28)))))
    np.save(tmp_path / "poor.npy", poor)
    np.save(tmp_path / "same.npy", good)
    TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
            a=f"ref={tmp_path / 'a1.npy'}@{tmp_path / 'a1.json'}+{tmp_path / 'a2.npy'}@{tmp_path / 'a2.json'}",
            b=[f"poor={tmp_path / 'poor.npy'}", f"same={tmp_path / 'same.npy'}"], rescale_a=True, draws=300, seed=0)
    r = json.loads((tmp_path / "out.json").read_text())
    assert r["tracks"] == ["E0", "E1", "E2"] and r["pieces"] == [10, 8] and len(r["windows"]) == 18
    poor_all, same_all = r["b"]["poor"]["all"], r["b"]["same"]["all"]
    assert poor_all["a_minus_b"] > .2 and poor_all["ci95"][0] > 0 and set(r["b"]["poor"]) == {"all", "ATAC", "RNA", "per_track"}
    assert abs(same_all["a_minus_b"]) < 1e-3 and max(abs(v) for v in same_all["ci95"]) < 1e-3   # the same model, rescaled
    assert r["b"]["poor"]["ATAC"]["tracks"] == 2
    assert (poor_all["a_ahead"], poor_all["b_ahead"]) == (3, 0) and r["b"]["poor"]["RNA"]["a_ahead"] == 1
    pt = r["b"]["poor"]["per_track"]
    assert len(pt["a"]) == len(pt["b"]) == 3 and all(x > y for x, y in zip(pt["a"], pt["b"]))
