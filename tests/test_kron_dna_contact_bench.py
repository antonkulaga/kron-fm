"""contact_bench.py: a trained contact head scored on held-out windows -- the MSE against the no-model
predictors, and the ranking of two pairs held at the same separation, which distance alone cannot win."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "contact_bench", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "contact_bench.py")
CB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CB)


def test_the_mse_is_per_window_and_only_over_the_pairs_the_stores_have():
    t = np.array([[[1.0], [np.nan]], [[3.0], [5.0]]])
    p = np.array([[[2.0], [9.9]], [[3.0], [4.0]]])
    out = CB.mse_against([t], [p])
    assert out.shape == (1,) and np.isclose(out[0], (1 + 0 + 1) / 3), "the NaN pair must not be scored"


def test_a_window_with_no_measured_pair_is_nan_rather_than_zero():
    t = np.full((2, 2, 1), np.nan)
    assert np.isnan(CB.mse_against([t], [np.zeros((2, 2, 1))])[0])


def test_a_prediction_of_another_shape_is_refused_instead_of_broadcast():
    with pytest.raises(ValueError):
        CB.mse_against([np.zeros((2, 3, 1))], [np.zeros((2, 4, 1))])
    with pytest.raises(ValueError):
        CB.mse_against([np.zeros((2, 3, 1)), np.zeros((2, 3, 1))], [np.zeros((2, 3, 1))])


def window(values: np.ndarray) -> np.ndarray:
    """``[C, diagonals, tracks]`` from a ``[C, diagonals]`` table, one track."""
    return np.asarray(values, dtype=np.float64)[:, :, None]


def test_a_head_that_orders_the_contacts_right_scores_one_and_a_wrong_one_scores_zero():
    t = window([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    got, n = CB.ranking_at_fixed_distance(t, t.copy(), draws=32, seed=0)
    assert got.shape == (1,) and np.isclose(got[0], 1.0) and n[0] > 0
    back, _ = CB.ranking_at_fixed_distance(t, -t, draws=32, seed=0)
    assert np.isclose(back[0], 0.0)


def test_a_head_that_knows_only_the_distance_scores_chance_because_the_separation_is_held_fixed():
    """The prediction depends on the diagonal alone, which is exactly what observed/expected leaves to be won.
    Every sampled pair shares its diagonal, so the two predictions are always tied: 0.5."""
    c, d = 6, 3
    t = window(np.arange(c * d, dtype=float).reshape(c, d))
    p = np.broadcast_to(np.arange(d, dtype=float)[None, :, None], (c, d, 1)).copy()
    got, n = CB.ranking_at_fixed_distance(t, p, draws=64, seed=1)
    assert np.isclose(got[0], 0.5), "a tie counts a half, so a distance-only head sits at chance"
    assert n[0] > 0


def test_pairs_whose_measured_contacts_are_equal_are_not_counted():
    flat = window(np.ones((5, 4)))
    got, n = CB.ranking_at_fixed_distance(flat, np.random.default_rng(0).normal(size=(5, 4, 1)), draws=16, seed=0)
    assert n[0] == 0 and np.isnan(got[0]), "with nothing to order, the measure has no value, not a score of 0.5"


def test_a_pair_the_store_has_no_read_for_is_left_out():
    t = window([[1.0, np.nan], [2.0, np.nan], [3.0, np.nan]])
    got, n = CB.ranking_at_fixed_distance(t, t.copy(), draws=64, seed=0)
    assert np.isclose(got[0], 1.0)
    assert n[0] > 0, "the first diagonal still counts"


def test_each_map_is_scored_on_its_own():
    good = np.arange(12, dtype=float).reshape(4, 3)
    t = np.stack([good, good], -1)
    p = np.stack([good, -good], -1)
    got, n = CB.ranking_at_fixed_distance(t, p, draws=32, seed=0)
    assert np.isclose(got[0], 1.0) and np.isclose(got[1], 0.0)
    assert n.shape == (2,)
