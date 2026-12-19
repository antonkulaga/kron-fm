"""contact_pair_maps.py: the two-map disagreement test, which is the first thing in this thread that can
tell a model from a mappability artifact. Its whole weight rests on one claim — that a predictor whose answer
does not depend on the map scores exactly 0.5 — so that claim is the first test."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "contact_pair_maps",
    Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "contact_pair_maps.py")
PM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PM)


def test_any_map_blind_predictor_scores_exactly_a_half_on_disagreeing_choices():
    """The null, by construction and not by assumption. Whatever a predictor knows — mappability, copy
    number, distance, the anchor's propensity — if its answer is the same for both maps it is right on
    exactly one of two maps that disagree."""
    rng = np.random.default_rng(0)
    n = 500
    ya_x, yb_x = rng.random(n), rng.random(n)
    ya_y, yb_y = yb_x + 0.0, ya_x + 0.0           # map Y disagrees with map X on every row
    d = PM.disagreeing(ya_x, yb_x, ya_y, yb_y)
    assert d.all()
    for pa, pb in ((rng.random(n), rng.random(n)),          # a random map-blind predictor
                   (ya_x, yb_x),                            # one that is perfect on map X
                   (np.zeros(n), np.ones(n))):              # one that always says "the right-hand one"
        out_x = PM.map_outcomes(ya_x, yb_x, pa, pb)
        out_y = PM.map_outcomes(ya_y, yb_y, pa, pb)         # the SAME prediction for both maps
        assert PM.both_maps(out_x, out_y).mean() == 0.5


def test_a_predictor_that_answers_per_map_can_score_one():
    rng = np.random.default_rng(1)
    n = 200
    ya_x, yb_x = rng.random(n), rng.random(n)
    ya_y, yb_y = yb_x, ya_x
    d = PM.disagreeing(ya_x, yb_x, ya_y, yb_y)
    out_x = PM.map_outcomes(ya_x, yb_x, ya_x, yb_x)         # its map-X answer
    out_y = PM.map_outcomes(ya_y, yb_y, ya_y, yb_y)         # its map-Y answer, which differs
    assert PM.both_maps(out_x[d], out_y[d]).mean() == 1.0


def test_only_real_disagreements_are_kept():
    ya_x = np.array([1.0, 1.0, 2.0, 1.0, np.nan, 1.0])
    yb_x = np.array([2.0, 2.0, 1.0, 1.0, 2.0, 2.0])         # row 3: map X ties
    ya_y = np.array([2.0, 1.0, 1.0, 2.0, 1.0, np.nan])      # row 1: both maps agree
    yb_y = np.array([1.0, 2.0, 2.0, 2.0, 2.0, 1.0])         # row 3: map Y ties too
    got = PM.disagreeing(ya_x, yb_x, ya_y, yb_y)
    assert got.tolist() == [True, False, True, False, False, False]


def test_a_tie_in_the_prediction_counts_a_half_on_each_map():
    ya_x, yb_x = np.array([1.0]), np.array([2.0])
    ya_y, yb_y = np.array([2.0]), np.array([1.0])
    flat = np.array([0.5])
    out_x = PM.map_outcomes(ya_x, yb_x, flat, flat)
    out_y = PM.map_outcomes(ya_y, yb_y, flat, flat)
    assert out_x[0] == 0.5 and out_y[0] == 0.5 and PM.both_maps(out_x, out_y)[0] == 0.5


def test_a_head_that_emits_one_number_for_every_map_cannot_pass():
    """The fault the test exists to catch, stated as code: a head whose maps are a constant multiple of one
    another orders every map the same way, so it sits at 0.5 however good that ordering is."""
    rng = np.random.default_rng(2)
    n = 300
    ya_x, yb_x = rng.random(n), rng.random(n)
    ya_y, yb_y = yb_x, ya_x
    shared_a, shared_b = rng.random(n), rng.random(n)
    out_x = PM.map_outcomes(ya_x, yb_x, shared_a, shared_b)
    out_y = PM.map_outcomes(ya_y, yb_y, 3.0 * shared_a, 3.0 * shared_b)     # a different scale, same order
    assert PM.both_maps(out_x, out_y).mean() == 0.5


def test_a_minimum_gap_drops_the_near_ties_the_disagreement_set_fills_with():
    """Why the filter exists: two maps flip most easily where their values are nearly equal, so an
    unfiltered disagreement set is mostly noise, and a head that read biology perfectly would score about
    0.5 on it. A null result there would convict nobody, so the rows have to be real differences."""
    ya_x = np.array([1.00, 2.00, 1.00])
    yb_x = np.array([1.01, 1.00, 3.00])          # row 0 is a wobble, rows 1 and 2 are real
    ya_y = np.array([1.01, 1.00, 3.00])
    yb_y = np.array([1.00, 2.00, 1.00])          # map Y disagrees on all three
    assert PM.disagreeing(ya_x, yb_x, ya_y, yb_y).tolist() == [True, True, True]
    assert PM.disagreeing(ya_x, yb_x, ya_y, yb_y, min_gap=0.1).tolist() == [False, True, True]
    assert PM.disagreeing(ya_x, yb_x, ya_y, yb_y, min_gap=5.0).tolist() == [False, False, False]


def test_the_gap_must_be_real_in_both_maps_not_just_one():
    ya_x, yb_x = np.array([1.0]), np.array([5.0])    # a wide gap in map X
    ya_y, yb_y = np.array([2.0]), np.array([1.99])   # a wobble in map Y, pointing the other way
    assert PM.disagreeing(ya_x, yb_x, ya_y, yb_y).tolist() == [True]
    assert PM.disagreeing(ya_x, yb_x, ya_y, yb_y, min_gap=0.1).tolist() == [False]


def test_a_result_can_be_resliced_by_region_from_its_own_rows():
    """What the anchor's base offset is for. A result that records only the anchor's *index* cannot answer
    "what does this look like on chr8 alone" — which is exactly what was asked of the finished runs on
    19 Dec, when the copy-neutral subset turned out to be one chromosome. With the offset, the slice is
    arithmetic on the file; without it, the card runs again."""
    rows = dict(score=[1.0, 0.0, 1.0, 0.5], anchor=[0, 0, 1, 1],
                anchor_at=[1_000_000, 1_000_000, 300_000_000, 300_000_000])
    at = np.array(rows["anchor_at"])
    score = np.array(rows["score"])
    first = (at < 250_000_000)                       # a contig boundary, as a genome layout gives one
    assert score[first].tolist() == [1.0, 0.0] and score[~first].tolist() == [1.0, 0.5]
    assert score[first].mean() == 0.5 and score[~first].mean() == 0.75


def test_the_two_candidates_follow_from_the_anchor_cell_and_the_separation():
    """Why saving the anchor CELL's offset is enough, and why three intervals need not be stored. The test
    is built so the choice of sign cannot pass by accident: the candidates are symmetric about the anchor,
    exactly `sep * cell` away on each side, which is what makes the choice sound in the first place."""
    cell = 100_000
    anchor_cell_at = np.array([12_300_000, 12_300_000, 500_000])
    sep = np.array([30, 7, 120])
    left, right = anchor_cell_at - sep * cell, anchor_cell_at + sep * cell
    assert left.tolist() == [9_300_000, 11_600_000, -11_500_000]
    assert right.tolist() == [15_300_000, 13_000_000, 12_500_000]
    assert ((right - anchor_cell_at) == (anchor_cell_at - left)).all(), "equidistant on both sides"
    inside = lambda a, lo, hi: (a >= lo) & (a < hi)          # noqa: E731
    keep = inside(anchor_cell_at, 0, 20_000_000) & inside(left, 0, 20_000_000) & inside(right, 0, 20_000_000)
    assert keep.tolist() == [True, True, False], "a candidate off the region drops the whole choice"
