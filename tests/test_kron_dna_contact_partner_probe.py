"""contact_partner_probe.py: does the representation of a window say anything about a distant partner?"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "contact_partner_probe",
    Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "contact_partner_probe.py")
PP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PP)


def test_the_products_are_symmetric_so_a_pair_reads_the_same_from_either_end():
    rng = np.random.default_rng(0)
    u, v = rng.normal(size=(5, 4)), rng.normal(size=(5, 4))
    assert np.allclose(PP.symmetric_products(u, v), PP.symmetric_products(v, u))


def test_the_products_hold_the_upper_triangle_and_nothing_more():
    u = np.array([[1.0, 2.0, 3.0]])
    v = np.array([[1.0, 1.0, 1.0]])
    got = PP.symmetric_products(u, v)
    assert got.shape == (1, 6), "three dimensions give six symmetric terms"
    assert np.isclose(got[0, 0], 1.0), "the diagonal term is u0*v0, counted once"


def test_an_additive_model_cannot_learn_a_pure_interaction_and_the_interaction_model_can():
    """The reason this script exists. The target is the product of the two ends and has no additive part, so
    a probe on the concatenated states is at chance while the symmetric-product one recovers it."""
    rng = np.random.default_rng(1)
    n, k = 4000, 3
    ua, ub = rng.normal(size=(n, k)), rng.normal(size=(n, k))
    y = ua[:, 0] * ub[:, 0]
    add = np.concatenate([ua, ub], 1)
    inter = np.concatenate([add, PP.symmetric_products(ua, ub)], 1)
    half = n // 2
    p_add = PP.apply_ridge(PP.ridge(add[:half], y[:half], 1e-6), add[half:])
    p_int = PP.apply_ridge(PP.ridge(inter[:half], y[:half], 1e-6), inter[half:])
    err_add = float(np.mean((p_add - y[half:]) ** 2))
    err_int = float(np.mean((p_int - y[half:]) ** 2))
    assert err_add > 0.5 * float(np.var(y[half:])), "an additive probe must fail on a pure interaction"
    assert err_int < 0.05 * float(np.var(y[half:])), f"the interaction probe should recover it: {err_int}"


def test_the_partner_shuffle_keeps_the_separation_and_changes_the_partner():
    sep = np.array([5, 5, 5, 9, 9, 13])
    swap = PP.shuffled_partner(sep, seed=0)
    assert len(swap) == len(sep)
    for i, j in enumerate(swap):
        assert sep[j] == sep[i], "a partner must be drawn from the same separation"
    assert swap[5] == 5, "a separation with one row keeps its own partner"


def test_the_ranking_holds_the_separation_fixed_so_distance_cannot_win_it():
    sep = np.array([1, 1, 1, 1, 7, 7, 7, 7])
    target = np.array([0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0])
    by_distance = np.where(sep == 1, 0.0, 10.0)            # knows the separation and nothing else
    assert np.isclose(PP.ranking_at_separation(by_distance, target, sep, draws=200), 0.5)
    assert np.isclose(PP.ranking_at_separation(target, target, sep, draws=200), 1.0)
    assert np.isclose(PP.ranking_at_separation(-target, target, sep, draws=200), 0.0)


def test_rows_whose_targets_are_equal_are_not_counted():
    sep = np.array([3, 3, 3, 3])
    flat = np.ones(4)
    assert np.isnan(PP.ranking_at_separation(np.arange(4.0), flat, sep, draws=50))


def test_the_distance_features_give_every_model_the_separation_and_no_model_an_advantage():
    sep = np.array([0, 50, 199])
    got = PP.distance_features(sep, bands=4, reach=200)
    assert got.shape == (3, 4) and (got.sum(1) == 1).all()
    assert got[0].argmax() == 0 and got[2].argmax() == 3


def test_the_reduction_keeps_the_directions_that_carry_the_states():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(200, 3))
    wide = np.concatenate([base, 1e-9 * rng.normal(size=(200, 7))], 1)
    mean, basis = PP.reduce_to(wide, 3)
    u = (wide - mean) @ basis
    back = u @ basis.T + mean
    assert np.allclose(back[:, :3], wide[:, :3], atol=1e-6), "the three real directions survive the reduction"


def test_the_ridge_fits_a_line_it_should_fit():
    x = np.linspace(0, 1, 50)[:, None]
    y = 3 * x[:, 0] - 1
    w = PP.ridge(x, y, penalty=1e-9)
    assert np.allclose(PP.apply_ridge(w, x), y, atol=1e-5)
