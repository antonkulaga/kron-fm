"""cpg_bench.py: the two Spearman readings of per-CpG methylation predictions, against scipy-free references, and a
report that separates a model knowing only each site's mean from one knowing the tissues too."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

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


def test_report_ranks_the_tissue_aware_model_and_pairs_on_common_sites(tmp_path, capsys):
    rng = np.random.default_rng(2)
    n, t = 400, 30
    site, tissue = rng.random((n, 1)), rng.normal(0, .15, (n, t))
    want = np.clip(site + tissue, 0, 1).astype(np.float16)
    want[rng.random(want.shape) < .1] = np.nan
    (tmp_path / "sites.json").write_text(json.dumps(dict(ids=[f"p{k}" for k in range(t)], n=n, genome="toy", source="toy")))
    want.tofile(tmp_path / "values.f16")
    (tmp_path / "READY").write_text("")
    good = (site + tissue + rng.normal(0, .02, (n, t))).astype(np.float16)
    flat = (site + rng.normal(0, .02, (n, t))).astype(np.float16)
    flat[:100] = np.nan                                   # the weaker model gives nothing on 100 sites
    for label, p in (("good", good), ("flat", flat)):
        d = tmp_path / "pred" / label
        d.mkdir(parents=True)
        p.tofile(d / "values.f16")
    CB.report(tmp_path, min_profiles=20, draws=200)
    r = json.loads((tmp_path / "report.json").read_text())
    assert r["models"]["good"]["across_profiles"] > .9 > .3 > abs(r["models"]["flat"]["across_profiles"])
    assert r["models"]["flat"]["sites_scored"] <= 300 and r["models"]["good"]["sites_scored"] > 390
    pair = r["pairs"][0]
    assert (pair["a"], pair["b"]) == ("flat", "good") and pair["across"] < -.5 and pair["across_ci"][1] < 0
    assert "flat minus good" in capsys.readouterr().out
