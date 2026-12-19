"""Helpers of ``scripts/kron_dna/jepa_tracks.py`` that run without a card.

``_ridge_transfer``: one fitted decoder read on two feature sets, for isolating the JEPA predictor. The
predictor's loss is only visible with the decoder held fixed, so the arithmetic that matters is that the
second feature set is scored with the **first one's** weights, means and scales -- not refitted.

``bench``: where the 24-track benchmark fixtures are, from the environment rather than from a committed
path."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "jepa_tracks", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py")
JT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(JT)

CPU = torch.device("cpu")


def make(windows=10, cells=40, d=6, targets=3, seed=0):
    """Features and targets where the targets are a linear map of the features plus noise, so a ridge has
    something to find and the held-out score is well above zero."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(windows, cells, d, generator=g)
    w = torch.randn(d, targets, generator=g)
    y = x @ w + 0.1 * torch.randn(windows, cells, targets, generator=g)
    return x, y


def test_the_same_features_twice_reproduce_the_plain_ridge():
    """The duplication between this and _ridge is pinned here: given x twice, both halves must equal what
    _ridge returns for x. If one is changed without the other, this fails."""
    x, y = make()
    r, mom, alpha = JT._ridge(x, y, 6, CPU)
    r1, m1, a1, r2, m2 = JT._ridge_transfer(x, y, 6, CPU, x)
    assert a1 == alpha
    assert np.allclose(r1, r, atol=1e-6) and np.allclose(m1, mom, atol=1e-4)
    assert np.allclose(r2, r1) and np.allclose(m2, m1), "the same features scored twice give the same number"


def test_the_second_set_is_scored_with_the_first_s_decoder_not_its_own():
    """A rotation of the features carries exactly the same information, so a decoder *fitted on it* would
    score as well as the original. Read through the original's decoder it does not, and that difference is
    the whole measurement: same information, different coordinates."""
    x, y = make()
    g = torch.Generator().manual_seed(7)
    q, _ = torch.linalg.qr(torch.randn(x.shape[-1], x.shape[-1], generator=g))
    rotated = x @ q
    r1, _, _, r2, _ = JT._ridge_transfer(x, y, 6, CPU, rotated)
    own, _, _ = JT._ridge(rotated, y, 6, CPU)
    assert r1.mean() > 0.8, "the fitted decoder works on the features it was fitted on"
    assert own.mean() == pytest.approx(r1.mean(), abs=0.05), "refitted, the rotation is just as good"
    assert r2.mean() < r1.mean() - 0.1, "through the other's decoder it is not, which is the point"


def test_a_feature_set_that_carries_nothing_scores_near_zero_through_the_decoder():
    x, y = make()
    g = torch.Generator().manual_seed(11)
    noise = torch.randn(x.shape, generator=g)
    _, _, _, r2, _ = JT._ridge_transfer(x, y, 6, CPU, noise)
    assert abs(float(r2.mean())) < 0.25, "unrelated features decode to nothing much"


def test_shapes_that_do_not_correspond_are_refused():
    """A row of x2 stands for the row of x at the same place, so a different shape is not a transfer."""
    x, y = make()
    with pytest.raises(ValueError, match="differ in shape"):
        JT._ridge_transfer(x, y, 6, CPU, x[:, :, :-1])


def test_the_moments_pool_to_the_reported_correlation():
    """The moments are what a reviewer resamples, so they must give back the same number."""
    x, y = make()
    _, _, _, r2, m2 = JT._ridge_transfer(x, y, 6, CPU, x @ torch.eye(x.shape[-1]))
    assert np.allclose(JT.pearson_of_sums(m2.sum(0)), r2, atol=1e-5)


def test_the_benchmark_directory_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv(JT.BENCH_ENV, "/somewhere/else")
    assert JT.bench() == "/somewhere/else"


def test_without_it_the_failure_names_the_variable_and_what_it_should_hold(monkeypatch):
    """A path that is not there should say so at once, not several lines later as a missing file: the
    fixtures live in a scratch tree that only one machine has, and a reader needs to be told which."""
    monkeypatch.delenv(JT.BENCH_ENV, raising=False)
    with pytest.raises(RuntimeError, match=JT.BENCH_ENV):
        JT.bench()
    monkeypatch.setenv(JT.BENCH_ENV, "")
    with pytest.raises(RuntimeError, match="v21/trackeval"):
        JT.bench()


def test_the_module_holds_no_path_of_its_own():
    """What the scan found: the directory used to be a constant in this file's source."""
    src = (Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py").read_text()
    assert Path.home().name not in src
    assert os.environ.get("HOSTNAME", "\x00") not in src


def test_the_predictor_s_latent_is_the_same_width_as_the_target_encoder_s():
    """What the --predictor wiring rests on: one decoder is fitted on the target encoder's latent and read
    on the predictor's, so the two must be the same space. Predictor ends at d_z and TrackEncoder's z is
    d_z, and this fails if either moves."""
    from kron_dna import jtrack as J
    c = J.JTrackConfig(channels=[4], stores=["a"], d_dna=16, d_z=8, track_width=16, track_layers=1,
                       pred_hidden=12, pred_layers=1)
    x = torch.rand(1, 6, 4)
    cov = torch.ones(1, 4, dtype=torch.bool)
    _, z = J.TrackEncoder(c)(x, cov)
    zp = J.Predictor(c)(torch.randn(1, 6, c.d_dna))
    assert z.shape == zp.shape == (1, 6, c.d_z)


def test_coverage_and_the_visible_mask_are_the_same_width_for_this_config():
    """The `&` in the wiring would broadcast rather than fail if these differed, which is why the code
    guards it. Here they match, and the test records what the shapes are meant to be."""
    from kron_dna import jtrack as J
    c = J.JTrackConfig(channels=[4], stores=["a"], d_dna=16, d_z=8, track_width=16, track_layers=1)
    cov = torch.ones(1, sum(c.channels), dtype=torch.bool)
    vis = torch.zeros(sum(c.channels), dtype=torch.bool)
    assert (cov & ~vis).shape == (1, 4), "no broadcasting: one row, one entry per channel"


def test_a_mask_the_target_encoder_never_saw_is_refused():
    """Job 6951931, as a test. The readout verdict hides 24 cell types of 1,248 -- 507 of 54,070 columns --
    and at that mask the target encoder's input is almost all zero. A decoder fitted on its output then
    reads the predictor's ordinary latent at 0.08 while the same latent decodes to 0.32 through its own,
    which is a fact about the mask and not about the predictor."""
    ok, why = JT.target_mask_fits_training(507, 54_070)
    assert not ok
    assert "0.94%" in why and "hide_mask" in why and "--hide" in why


def test_the_mask_the_thirty_per_cent_run_uses_is_accepted():
    ok, why = JT.target_mask_fits_training(17_223, 54_070)
    assert ok and "31.9%" in why


def test_the_edges_of_what_training_shows_the_target_encoder():
    """hide_mask shows between about a fifth and all of the columns, so hiding almost everything is as
    unlike training as hiding almost nothing."""
    assert JT.target_mask_fits_training(10, 100)[0]
    assert not JT.target_mask_fits_training(9, 100)[0]
    assert JT.target_mask_fits_training(95, 100)[0]
    assert not JT.target_mask_fits_training(96, 100)[0]
    assert not JT.target_mask_fits_training(0, 100)[0]
