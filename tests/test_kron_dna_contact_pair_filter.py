"""contact_pair_filter.py: keeping only the choices that are copy-neutral in both lines, and counting the
rest apart by reason. The judgements that matter are what counts as covered and what an absent call means."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "contact_pair_filter",
    Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "contact_pair_filter.py")
PF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PF)


def test_the_three_intervals_are_the_anchor_and_its_two_equidistant_candidates():
    got = PF.intervals_of(5_000_000, 20, 100_000)
    assert got == [(5_000_000, 5_100_000), (3_000_000, 3_100_000), (7_000_000, 7_100_000)]
    anchor, left, right = got
    assert anchor[0] - left[0] == right[0] - anchor[0], "equidistant, which is what makes the choice sound"


def test_merge_joins_touching_and_overlapping_spans():
    assert PF.merge([(10, 20), (20, 30), (25, 40), (60, 70)]) == [(10, 40), (60, 70)]
    assert PF.merge([]) == []


def test_partial_coverage_is_not_coverage():
    """The judgement the filter rests on. A locus half inside a `normal` call is not known to be neutral —
    the uncovered half is exactly where an unlisted aberration would sit."""
    spans = [(0, 100), (200, 300)]
    assert PF.covered_by(spans, 10, 90)
    assert PF.covered_by(spans, 0, 100)
    assert not PF.covered_by(spans, 50, 150), "runs off the end of the call"
    assert not PF.covered_by(spans, 90, 210), "spans the hole between two calls"
    assert not PF.covered_by(spans, 120, 150), "entirely in the hole"
    assert not PF.covered_by(spans, 10, 10), "an empty interval covers nothing"


def test_overlaps_is_touching_not_containing():
    spans = [(100, 200)]
    assert PF.overlaps(spans, 150, 250) and PF.overlaps(spans, 50, 150)
    assert PF.overlaps(spans, 199, 500)
    assert not PF.overlaps(spans, 200, 300) and not PF.overlaps(spans, 0, 100)


def test_a_choice_is_kept_only_when_all_three_are_normal_in_both_lines():
    normal = {"x": [(0, 1_000_000)], "y": [(0, 1_000_000)]}
    none = {"x": [], "y": []}
    inside = [(10, 20), (30, 40), (50, 60)]
    assert PF.classify(normal, none, inside) == "keep"
    half = {"x": [(0, 1_000_000)], "y": [(0, 35)]}       # the third interval is outside y's calls
    assert PF.classify(half, none, inside) == "no call"


def test_an_abnormal_call_on_any_of_the_three_in_either_line_excludes_the_choice():
    normal = {"x": [(0, 1_000_000)], "y": [(0, 1_000_000)]}
    abn = {"x": [], "y": [(55, 58)]}                      # touches only the third interval, only in y
    assert PF.classify(normal, abn, [(10, 20), (30, 40), (50, 60)]) == "abnormal"


def test_abnormal_takes_precedence_so_the_two_counts_do_not_overlap():
    """A choice with an aberration on one interval and no call on another is counted once, as abnormal, so
    'excluded abnormal' and 'excluded no call' partition the excluded choices rather than double-counting."""
    normal = {"x": [(0, 25)], "y": [(0, 1_000_000)]}      # x has no call past 25
    abn = {"x": [(55, 58)], "y": []}
    assert PF.classify(normal, abn, [(10, 20), (30, 40), (50, 60)]) == "abnormal"


def test_a_locus_with_no_call_at_all_is_dropped_rather_than_assumed_neutral():
    """Absence of a call is not evidence of neutrality: sequence the assay never covered, or a chain gap,
    tells us nothing about its copy number, so it cannot be scored as copy-neutral."""
    assert PF.classify({"x": [], "y": []}, {"x": [], "y": []}, [(10, 20), (30, 40), (50, 60)]) == "no call"
