"""cpg_bench.py: the two Spearman readings of per-CpG methylation predictions, against scipy-free references, and a
report that separates a model knowing only each site's mean from one knowing the tissues too."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CB = load("cpg_bench")
VB = load("variant_bench")


def test_spearman_cols_matches_the_one_column_reference_with_ties_and_gaps():
    rng = np.random.default_rng(0)
    want = np.round(rng.random((200, 5)), 1)             # many ties
    pred = want + rng.normal(0, .3, want.shape)
    want[rng.random(want.shape) < .2] = np.nan
    pred[rng.random(pred.shape) < .1] = np.nan
    got = CB.spearman_cols(pred, want)
    for c in range(5):
        assert abs(got[c] - VB.spearman(pred[:, c], want[:, c])) < 1e-12


def test_spearman_cols_is_nan_for_a_constant_or_short_column():
    want = np.array([[.1, .5, .2], [.4, .5, np.nan], [.9, .5, np.nan], [.3, .5, .1]])
    pred = np.array([[1., 2., 3.], [2., 1., 1.], [3., 5., 2.], [1.5, 0., 4.]])
    got = CB.spearman_cols(pred, want)
    assert np.isfinite(got[0]) and np.isnan(got[1]) and np.isnan(got[2])


def test_across_profiles_needs_enough_profiles_and_ignores_the_site_mean():
    rng = np.random.default_rng(1)
    site, tissue = rng.random((300, 1)), rng.normal(0, .1, (300, 40))
    want = np.clip(site + tissue, 0, 1)
    want[:50, 10:] = np.nan                               # 50 sites measured in 10 profiles only
    mean_only = np.repeat(site, 40, 1)
    full = site + tissue
    a = CB.across_profiles(mean_only, want, min_profiles=20)
    assert np.isnan(a).all()                              # a constant prediction per site says nothing of tissues
    b = CB.across_profiles(full, want, min_profiles=20)
    assert np.isnan(b[:50]).all() and np.nanmean(b[50:]) > .95
    assert np.nanmean(CB.within_profile(mean_only, want)) > .8


def bench_of(tmp_path, n=400, t=30, seed=2, train_mean=False):
    """A toy benchmark: a site effect, a profile offset and a site-by-profile effect; returns the three and want."""
    rng = np.random.default_rng(seed)
    site, offset, tissue = rng.random((n, 1)) * .5, rng.random((1, t)) * .3, rng.normal(0, .08, (n, t))
    want = np.clip(site + offset + tissue, 0, 1).astype(np.float16)
    want[rng.random(want.shape) < .1] = np.nan
    meta = dict(ids=[f"p{k}" for k in range(t)], n=n, genome="toy", source="toy")
    if train_mean:
        meta["profile_train_mean"] = (offset[0] + .25).tolist()
    (tmp_path / "sites.json").write_text(json.dumps(meta))
    (tmp_path / "chrom.txt").write_text("chr8\n" * n)
    np.arange(n, dtype=np.int64).tofile(tmp_path / "pos.i64")
    want.tofile(tmp_path / "values.f16")
    (tmp_path / "READY").write_text("")
    return site, offset, tissue, meta


def put(tmp_path, label, pred, ids, digest=None, scale="fraction"):
    d = tmp_path / "pred" / label
    d.mkdir(parents=True)
    pred.astype(np.float16).tofile(d / "values.f16")
    (d / "index.json").write_text(json.dumps(dict(ids=ids, sites_sha256=digest or CB.sites_digest(tmp_path))
                                                 | ({"scale": scale} if scale else {})))


def test_report_ranks_the_tissue_aware_model_and_pairs_on_common_sites(tmp_path, capsys):
    site, offset, tissue, meta = bench_of(tmp_path)
    rng = np.random.default_rng(3)
    good = site + offset + tissue + rng.normal(0, .01, tissue.shape)
    flat = site + rng.normal(0, .01, tissue.shape)
    flat[:100] = np.nan                                   # the weaker model gives nothing on 100 sites
    put(tmp_path, "good", good, meta["ids"])
    put(tmp_path, "flat", flat, meta["ids"])
    CB.report(tmp_path, min_profiles=20, draws=200)
    r = json.loads((tmp_path / "report.json").read_text())
    assert r["models"]["good"]["across_profiles"] > .9 > .3 > abs(r["models"]["flat"]["across_profiles"])
    assert r["models"]["flat"]["across_profiles_sites_scored"] <= 300 < 390 < r["models"]["good"]["across_profiles_sites_scored"]
    assert r["models"]["flat"]["values_paired"] < r["models"]["good"]["values_paired"]
    pair = r["pairs"][0]
    assert (pair["a"], pair["b"]) == ("flat", "good") and pair["across_profiles"] < -.5
    assert pair["across_profiles_ci_over_sites"][1] < 0 and pair["across_profiles_sites_scored"] <= 300
    assert "flat minus good" in capsys.readouterr().out
    # the per-profile scores, in the report's own profile order, so a published per-profile table can be paired
    assert r["profile_ids"] == list(meta["ids"])
    per = r["models"]["good"]["within_profile_per_profile"]
    assert len(per) == len(meta["ids"])
    assert r["models"]["good"]["within_profile"] == pytest.approx(float(np.nanmean(np.array(per, dtype=float))))


def test_a_prediction_with_reordered_profiles_or_other_sites_is_refused(tmp_path):
    site, offset, tissue, meta = bench_of(tmp_path)
    full = site + offset + tissue
    put(tmp_path, "reversed", full[:, ::-1], meta["ids"][::-1])        # honest about its order: still not ours
    with pytest.raises(ValueError, match="profiles"):
        CB.report(tmp_path, draws=10)
    shutil.rmtree(tmp_path / "pred")
    put(tmp_path, "othersites", full, meta["ids"], digest="0" * 64)
    with pytest.raises(ValueError, match="sites"):
        CB.report(tmp_path, draws=10)
    shutil.rmtree(tmp_path / "pred")
    put(tmp_path, "short", full[:-1], meta["ids"])
    with pytest.raises(ValueError, match="float16"):
        CB.report(tmp_path, draws=10)


def test_a_fixed_offset_per_profile_scores_on_across_but_not_centered_and_is_the_floor(tmp_path):
    site, offset, tissue, meta = bench_of(tmp_path, train_mean=True)
    put(tmp_path, "offset", np.repeat(offset, len(site), 0), meta["ids"])
    put(tmp_path, "full", site + offset + tissue, meta["ids"])
    CB.report(tmp_path, min_profiles=20, draws=50)
    text = (tmp_path / "report.json").read_text()
    assert "NaN" not in text                              # a strict reader takes it
    r = json.loads(text)
    off, full, floor = (r["models"][k] for k in ("offset", "full", "(profile mean)"))
    assert off["across_profiles"] > .5 and off["across_centered"] is None and off["across_centered_sites_scored"] == 0
    assert off["within_profile"] is None and off["within_profile_profiles_scored"] == 0
    assert abs(floor["across_profiles"] - off["across_profiles"]) < 1e-9
    assert full["across_centered"] > .8 and full["across_profiles"] > floor["across_profiles"]
    assert all("(profile mean)" not in (p["a"], p["b"]) for p in r["pairs"])


def test_the_documented_command_line_runs(tmp_path):
    site, offset, tissue, meta = bench_of(tmp_path, n=120)
    put(tmp_path, "full", site + offset + tissue, meta["ids"])
    got = subprocess.run([sys.executable, str(ROOT / "cpg_bench.py"), "report", str(tmp_path), "--draws", "20"],
                         capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
    assert "full: within_profile" in got.stdout and (tmp_path / "report.json").exists()


def test_a_logit_prediction_scores_as_its_fraction_on_every_reading_and_the_scale_must_be_said(tmp_path):
    x = np.array([[.01, .2, .4], [.05, .4, .7], [.1, .6, .8], [.25, .8, .9]], dtype=np.float16)
    meta = dict(ids=["a", "b", "c"], n=4, genome="toy", source="toy")
    (tmp_path / "sites.json").write_text(json.dumps(meta))
    (tmp_path / "chrom.txt").write_text("chr8\n" * 4)
    np.arange(4, dtype=np.int64).tofile(tmp_path / "pos.i64")
    x.tofile(tmp_path / "values.f16")
    (tmp_path / "READY").write_text("")
    x64 = x.astype(np.float64)
    put(tmp_path, "fraction", x64, meta["ids"])
    put(tmp_path, "logit", np.log(x64 / (1 - x64)), meta["ids"], scale="logit")
    CB.report(tmp_path, min_profiles=3, draws=10)
    r = json.loads((tmp_path / "report.json").read_text())["models"]
    for key in ("within_profile", "across_profiles", "across_centered"):
        assert r["fraction"][key] > .99 and abs(r["fraction"][key] - r["logit"][key]) < 1e-6, key
    put(tmp_path, "unsaid", x64, meta["ids"], scale=None)
    with pytest.raises(ValueError, match="scale"):
        CB.report(tmp_path, min_profiles=3, draws=10)


def test_windows_tile_the_sites_and_a_site_is_read_on_both_strands_at_its_own_cpg():
    chrom = np.array(["chr8"] * 4 + ["chr9"] * 2, dtype=object)
    pos = np.array([3, 15, 16, 40, 0, 31])
    plan = CB.window_plan(chrom, pos, win=16)
    assert [(c, a, r.tolist()) for c, a, r in plan] == [("chr8", 0, [0, 1]), ("chr8", 16, [2]), ("chr8", 32, [3]),
                                                        ("chr9", 0, [4]), ("chr9", 16, [5])]
    win, rel = 16, np.array([3, 15])                      # the second site's guanine is the next window's first base
    fwd = np.arange(win * 2, dtype=np.float64).reshape(win, 2)         # the head's value at forward base i: [2i, 2i + 1]
    on_other = 100 + fwd                                  # what it says at base i read on the other strand
    rev = on_other[::-1]                                  # in the order the reversed window is read
    got = CB.read_sites(fwd, rev, rel)
    assert np.allclose(got[0], (fwd[3] + on_other[4]) / 2)             # the cytosine there is forward base 4
    assert np.allclose(got[1], fwd[15])                                # no base 16 in this window: forward only
    assert np.allclose(CB.read_sites(fwd, None, rel), fwd[rel])


def test_ranks_average_ties_per_column_and_leave_gaps():
    x = np.array([[3., np.nan, 1.], [1., 2., 1.], [3., 2., np.nan], [np.nan, 5., 1.], [0., 2., 7.]])
    got = CB.ranks_cols(x)
    want = np.array([[3.5, np.nan, 2.], [2., 2., 2.], [3.5, 2., np.nan], [np.nan, 4., 2.], [1., 2., 4.]])
    assert np.array_equal(got, want, equal_nan=True)
    assert CB.ranks_cols(np.zeros((0, 3))).shape == (0, 3) and np.isnan(CB.ranks_cols(np.full((4, 2), np.nan))).all()
    rng = np.random.default_rng(5)
    big = np.round(rng.random((40, 500)), 1)
    big[rng.random(big.shape) < .2] = np.nan
    r = CB.ranks_cols(big)
    for c in range(0, 500, 37):                           # against a plain per-column count
        v = big[:, c]
        ok = np.isfinite(v)
        ref = np.array([(v[ok] < a).sum() + ((v[ok] == a).sum() + 1) / 2 for a in v[ok]])
        assert np.allclose(r[ok, c], ref) and np.isnan(r[~ok, c]).all()
