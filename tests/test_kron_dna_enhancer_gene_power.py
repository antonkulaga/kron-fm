"""enhancer_gene_power.py: which enhancer-gene split can tell two predictors apart, and which cannot."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

spec = importlib.util.spec_from_file_location(
    "enhancer_gene_power", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "enhancer_gene_power.py")
EP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EP)


def test_average_precision_matches_the_hand_worked_case():
    """Scores 4,3,2,1 with the positives first and third: 1/1 at the first, 2/3 at the third, mean 0.833."""
    got = EP.average_precision(np.array([4.0, 3.0, 2.0, 1.0]), np.array([1, 0, 1, 0]))
    assert np.isclose(got, (1.0 + 2 / 3) / 2)


def test_a_perfect_and_a_reversed_ranking_sit_at_the_two_ends():
    y = np.array([1, 1, 0, 0, 0])
    assert np.isclose(EP.average_precision(np.array([5.0, 4, 3, 2, 1]), y), 1.0)
    assert EP.average_precision(np.array([1.0, 2, 3, 4, 5]), y) < 0.5


def test_tied_scores_are_counted_together_rather_than_in_the_order_they_arrive():
    y = np.array([1, 0, 1, 0])
    tied = EP.average_precision(np.ones(4), y)
    assert np.isclose(tied, 0.5), "all tied is the positive rate, whatever order the rows came in"
    assert np.isclose(EP.average_precision(np.ones(4), y[::-1]), tied)


def test_a_split_with_no_positive_has_no_score_rather_than_a_zero():
    assert np.isnan(EP.average_precision(np.array([1.0, 2.0]), np.array([0, 0])))


def frame(n: int, positives: int, cell: str = "K562", split: str = "train", seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=bool)
    y[:positives] = True
    good = y * 1.0 + rng.normal(0, 0.3, n)                     # ranks the positives well
    poor = rng.normal(0, 1.0, n)                               # knows nothing
    return pl.DataFrame(dict(regulated=y, score_abc_share=good, score_distance=poor,
                             cell_type=[cell] * n, split=[split] * n))


def test_a_split_big_enough_separates_two_predictors_and_says_so():
    r = EP.power_of(frame(4000, 400), "score_abc_share", "score_distance", target=0.022, draws=200)
    assert r["positives"] == 400 and r["difference"] > 0.2
    assert r["ci95"][0] > 0 and r["can_resolve_target"], "a clear difference on 400 positives must be resolvable"
    assert r["share_of_draws_a_ahead"] == 1.0


def test_a_split_too_small_cannot_resolve_the_target_even_when_its_point_estimate_is_large():
    r = EP.power_of(frame(60, 3, seed=5), "score_abc_share", "score_distance", target=0.022, draws=200)
    assert r["positives"] == 3
    assert r["half_width"] > 0.022 and not r["can_resolve_target"]


def test_a_split_with_no_positive_is_reported_as_undecidable_rather_than_crashing():
    r = EP.power_of(frame(40, 0), "score_abc_share", "score_distance", target=0.022, draws=50)
    assert r["positives"] == 0 and not r["can_resolve_target"] and np.isnan(r["difference"])


def test_the_candidate_splits_cover_the_table_its_own_splits_and_each_big_cell_type():
    t = pl.concat([frame(500, 50, "K562", "train"), frame(300, 30, "WTC11", "pair_test", seed=1),
                   frame(40, 2, "Jurkat", "train", seed=2)])
    names = [n for n, _ in EP.candidate_splits(t, None, min_positives=20)]
    assert "all pairs" in names and "split=train" in names and "split=pair_test" in names
    assert "held-out cell type K562" in names and "held-out cell type WTC11" in names
    assert "held-out cell type Jurkat" not in names, "a cell type with 2 positives cannot decide anything"
    assert "held-out cell types (everything but K562)" in names


def test_a_held_out_chromosome_file_is_added_as_its_own_split_when_given():
    t = frame(200, 20)
    with_held = [n for n, _ in EP.candidate_splits(t, frame(100, 10), min_positives=20)]
    assert "held-out chromosomes (chr8, chr9)" in with_held
    assert "held-out chromosomes (chr8, chr9)" not in [n for n, _ in EP.candidate_splits(t, None)]


def test_the_bootstrap_is_paired_so_a_predictor_that_only_ties_shows_no_difference():
    t = frame(600, 60)
    same = t.with_columns(pl.col("score_abc_share").alias("score_distance"))
    r = EP.power_of(same, "score_abc_share", "score_distance", target=0.022, draws=100)
    assert r["difference"] == 0.0 and r["ci95"] == [0.0, 0.0] and r["half_width"] == 0.0
