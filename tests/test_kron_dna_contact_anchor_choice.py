"""contact_anchor_choice.py: one anchor, its two real partners the same distance away on either side."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "contact_anchor_choice",
    Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "contact_anchor_choice.py")
AC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AC)


def test_a_model_that_orders_the_two_sides_right_scores_one_and_a_reversed_one_zero():
    anchor = np.array([0, 1])
    sep_left, sep_right = np.array([-4, -4]), np.array([4, 4])
    y_left, y_right = np.array([2.0, 1.0]), np.array([1.0, 2.0])
    good = AC.choice_rows(sep_left, y_left, y_left, sep_right, y_right, y_right, anchor, anchor)
    assert good["rows"] == 2 and np.isclose(good["share"], 1.0)
    bad = AC.choice_rows(sep_left, y_left, -y_left, sep_right, y_right, -y_right, anchor, anchor)
    assert np.isclose(bad["share"], 0.0)


def test_a_model_that_ties_scores_a_half():
    anchor = np.array([0])
    got = AC.choice_rows(np.array([-3]), np.array([5.0]), np.array([1.0]),
                         np.array([3]), np.array([2.0]), np.array([1.0]), anchor, anchor)
    assert np.isclose(got["share"], 0.5)


def test_the_two_sides_are_matched_on_the_anchor_and_the_distance():
    """A row survives only where the same anchor has a measured partner at the same distance on both
    sides; nothing else may be paired."""
    got = AC.choice_rows(np.array([-4, -7]), np.array([2.0, 9.0]), np.array([2.0, 9.0]),
                         np.array([4, 5]), np.array([1.0, 9.0]), np.array([1.0, 9.0]),
                         np.array([0, 0]), np.array([0, 0]))
    assert got["rows"] == 1, "only the pair at distance 4 exists on both sides"
    assert got["separation"].tolist() == [4]


def test_two_different_anchors_are_never_paired_with_each_other():
    got = AC.choice_rows(np.array([-4]), np.array([2.0]), np.array([2.0]),
                         np.array([4]), np.array([1.0]), np.array([1.0]),
                         np.array([0]), np.array([1]))
    assert got["rows"] == 0, "the anchor must be the same on both sides"


def test_a_choice_whose_two_contacts_are_equal_is_not_counted():
    anchor = np.array([0])
    got = AC.choice_rows(np.array([-4]), np.array([3.0]), np.array([9.0]),
                         np.array([4]), np.array([3.0]), np.array([0.0]), anchor, anchor)
    assert got["rows"] == 0 and np.isnan(got["share"])


def test_the_fault_this_replaces_would_be_caught_here():
    """astra's regression test (652007069). The first attempt compared the model's score for (A, B') with
    the measured contact of (A', B'). Build a case where the contact of the anchor with each partner orders
    one way and the partners' contacts with *other* anchors order the opposite way: scoring against the
    wrong label flips the answer, so a measure that uses the anchor's own contacts gives 1.0 here and one
    that uses the partners' foreign contacts gives 0.0."""
    anchor = np.array([0])
    y_left_with_anchor, y_right_with_anchor = np.array([5.0]), np.array([1.0])
    pred_left, pred_right = np.array([5.0]), np.array([1.0])          # the model agrees with the anchor's own
    right_way = AC.choice_rows(np.array([-6]), y_left_with_anchor, pred_left,
                               np.array([6]), y_right_with_anchor, pred_right, anchor, anchor)
    assert np.isclose(right_way["share"], 1.0)
    y_left_foreign, y_right_foreign = np.array([1.0]), np.array([5.0])     # the partners' own contacts, reversed
    wrong_way = AC.choice_rows(np.array([-6]), y_left_foreign, pred_left,
                               np.array([6]), y_right_foreign, pred_right, anchor, anchor)
    assert np.isclose(wrong_way["share"], 0.0), "using the wrong label must flip the verdict"


def test_a_missing_measurement_on_either_side_drops_the_choice():
    anchor = np.array([0])
    got = AC.choice_rows(np.array([-4]), np.array([np.nan]), np.array([1.0]),
                         np.array([4]), np.array([2.0]), np.array([0.0]), anchor, anchor)
    assert got["rows"] == 0


def test_both_models_are_scored_on_the_same_choices_in_the_same_order():
    """The paired gain only means anything if the matching is identical for the two models. It depends on
    the anchor, the distance and the measured contacts -- never on the predictions -- so two calls that
    differ only in the predictions must return rows in the same order."""
    anchor = np.array([0, 0, 1])
    sep_l, sep_r = np.array([-4, -9, -4]), np.array([4, 9, 4])
    y_l, y_r = np.array([3.0, 1.0, 2.0]), np.array([1.0, 4.0, 5.0])
    one = AC.choice_rows(sep_l, y_l, y_l, sep_r, y_r, y_r, anchor, anchor)
    two = AC.choice_rows(sep_l, y_l, -y_l, sep_r, y_r, -y_r, anchor, anchor)
    assert one["rows"] == two["rows"] == 3
    assert one["separation"].tolist() == two["separation"].tolist()
    assert np.allclose(one["outcome"], 1.0) and np.allclose(two["outcome"], 0.0)


def test_a_partner_only_model_can_win_this_test_which_is_why_it_is_the_control():
    """With the anchor the same on both sides and the distance identical, a model that knows only how
    sticky each candidate is in general still chooses correctly whenever the stickier candidate is the one
    that really contacts the anchor more. That is what the additive control measures, and why the gain over
    it -- not the raw score -- is what knowing which anchor goes with which partner is worth."""
    anchor = np.array([0, 1, 2, 3])
    sep_l, sep_r = np.full(4, -5), np.full(4, 5)
    y_l = np.array([3.0, 1.0, 4.0, 1.0])
    y_r = np.array([1.0, 3.0, 1.0, 4.0])
    stickiness_l, stickiness_r = y_l, y_r                 # a partner-only model that tracks the contacts
    got = AC.choice_rows(sep_l, y_l, stickiness_l, sep_r, y_r, stickiness_r, anchor, anchor)
    assert np.isclose(got["share"], 1.0), "a partner-only model is not at chance here, so it must be scored"
