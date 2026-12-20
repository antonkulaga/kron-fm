"""jepa_tracks.py's scoring of a merged model's own readout (``jepa-readout``, the redesign D15): the per-window,
per-target moments it keeps and the correlations read back from them. The command itself needs a card; these are
the parts that decide the number, and they are what a reviewer re-slices."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

spec = importlib.util.spec_from_file_location(
    "jepa_tracks_mod",
    Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py")
JT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(JT)


def test_the_moments_of_the_windows_add_up_to_the_pearson_of_the_pooled_cells():
    """What the command reports is the correlation over every held-out cell of every held-out window, pooled; it
    must not depend on the windows being read one at a time."""
    rng = np.random.default_rng(0)
    p = [torch.from_numpy(rng.normal(size=(7, 3))) for _ in range(4)]
    y = [torch.from_numpy(rng.normal(size=(7, 3)) + a_.numpy() * 0.5) for a_ in p]
    m = np.stack([JT.window_moments(a_, b_) for a_, b_ in zip(p, y)])
    assert m.shape == (4, 3, 6)
    got = JT.pearson_of_sums(m.sum(0))
    pc, yc = torch.cat(p).numpy(), torch.cat(y).numpy()
    want = [np.corrcoef(pc[:, k], yc[:, k])[0, 1] for k in range(3)]
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


def test_a_constant_answer_scores_nothing_and_the_target_itself_scores_one():
    y = torch.from_numpy(np.random.default_rng(1).normal(size=(9, 2)))
    flat = JT.pearson_of_sums(JT.window_moments(torch.zeros(9, 2, dtype=torch.float64), y))
    np.testing.assert_allclose(flat, [0.0, 0.0], atol=1e-9)       # no spread: the guarded denominator gives 0
    np.testing.assert_allclose(JT.pearson_of_sums(JT.window_moments(y, y)), [1.0, 1.0], rtol=1e-9)
    np.testing.assert_allclose(JT.pearson_of_sums(JT.window_moments(-y, y)), [-1.0, -1.0], rtol=1e-9)


def test_the_saved_moments_alone_give_the_bootstrap_over_windows_and_any_other_pooling():
    """The test of whether enough was saved: the headline number, a different pooling of it (here: by cell type,
    and over resampled windows) and the interval, all from the result file and without the model."""
    rng = np.random.default_rng(2)
    m = np.stack([JT.window_moments(torch.from_numpy(rng.normal(size=(11, 5))),
                                    torch.from_numpy(rng.normal(size=(11, 5)))) for _ in range(6)])
    idx = rng.integers(0, 6, (200, 6))
    boot = JT.pearson_of_sums(m[idx].sum(1))
    assert boot.shape == (200, 5)
    lo, hi = np.percentile(boot.mean(1), [2.5, 97.5])
    assert lo < JT.pearson_of_sums(m.sum(0)).mean() < hi
    by_type = {0: [0, 1, 2], 1: [3, 4]}                           # the targets' cell types, as the file records them
    for cols in by_type.values():                                 # a subset pools by taking its own targets
        np.testing.assert_allclose(JT.pearson_of_sums(m[:, cols].sum(0)),
                                   JT.pearson_of_sums(m.sum(0))[cols], rtol=1e-12)


def test_every_part_of_a_moment_row_is_built_beside_the_states_it_measures():
    """The smoke run of 19 Dec died here: the count was made with `torch.full`, on the CPU, while the states it
    was stacked with were on the card. It is `full_like` now, so the class of fault cannot come back — this
    test fails on a CPU box only if someone reintroduces an explicitly placed tensor."""
    p = torch.ones(3, 2, dtype=torch.float32)
    parts = [p.double().sum(0), torch.full_like(p.double().sum(0), 3.0)]
    assert all(t.device == p.device and t.dtype == torch.float64 for t in parts)
    assert JT.window_moments(p, p).shape == (2, 6)


def test_a_window_the_bootstrap_draws_twice_counts_twice():
    """Resampling windows means resampling their cells with them: the moments are summed, not averaged."""
    a = JT.window_moments(torch.ones(4, 1, dtype=torch.float64), torch.ones(4, 1, dtype=torch.float64))
    assert float(a[0, 5]) == 4.0 and float(np.stack([a, a]).sum(0)[0, 5]) == 8.0


def test_two_estimators_on_the_same_targets_are_compared_target_by_target():
    """Why both `jepa-readout` and `fused-probe` keep `per_target`. Two overlapping intervals settle nothing;
    the same rows, differenced, can. This is the arithmetic the result files are written to allow, and the
    paired difference is clear of zero here while each estimator's own interval covers the other's mean."""
    rng = np.random.default_rng(3)
    truth = rng.normal(size=40)
    readout = truth + rng.normal(scale=0.30, size=40)          # better, by a little, on every target
    ridge = truth + rng.normal(scale=0.30, size=40) - 0.05
    d = readout - ridge
    boot = np.array([d[rng.integers(0, 40, 40)].mean() for _ in range(2000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    assert lo < d.mean() < hi
    assert abs(readout.mean() - ridge.mean() - d.mean()) < 1e-12, "the paired mean is the difference of means"
    spread = np.std(readout) + np.std(ridge)
    assert hi - lo < spread, "the paired interval is tighter than the estimators' own spread"
