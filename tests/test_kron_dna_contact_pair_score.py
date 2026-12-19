"""contact_pair_score.py: a trained cross-window head read by the anchor-choice measure. The pieces that
decide the number — the head's score for every cell pair, the rows it hands the measure, and the symmetry that
stops order deciding a choice."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from kron_dna.contacts import ContactPairHead

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "kron_dna" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PS = _load("contact_pair_score")
AC = _load("contact_anchor_choice")


def a_head(d=6, width=12, reach=5, tracks=2, seed=0):
    torch.manual_seed(seed)
    head = ContactPairHead(d, width, reach, tracks)
    for p in head.parameters():                      # a head straight from init is near-constant: give it weights
        torch.nn.init.normal_(p, std=0.3)
    return head.eval()


def test_the_scores_are_the_head_s_own_forward_pass_on_every_cell_pair():
    head = a_head()
    rng = np.random.default_rng(0)
    xa, xb = rng.normal(size=(4, 6)), rng.normal(size=(3, 6))
    sep = rng.integers(-4, 5, (4, 3))
    got = PS.head_scores(head, xa, xb, sep, track=1)
    a = torch.from_numpy(xa).float()[None]
    b = torch.from_numpy(xb).float()[None]
    want = head(a, torch.arange(4)[None], b, torch.arange(3)[None],
                torch.from_numpy(sep).long()[None], 4, 3)[0, :, :, 1]
    assert got.shape == (4, 3)
    np.testing.assert_allclose(got, want.detach().numpy(), rtol=1e-5, atol=1e-6)


def test_the_head_s_score_does_not_depend_on_which_window_is_called_the_anchor():
    """Why the choice is sound: the pair term is l_a x r_b + l_b x r_a and the distance enters as |separation|,
    so swapping the two windows gives the same number. The head cannot answer "the one on the left"."""
    head = a_head(seed=1)
    rng = np.random.default_rng(1)
    xa, xb = rng.normal(size=(5, 6)), rng.normal(size=(5, 6))
    sep = rng.integers(-4, 5, (5, 5))
    forward = PS.head_scores(head, xa, xb, sep)
    back = PS.head_scores(head, xb, xa, -sep.T)
    np.testing.assert_allclose(forward, back.T, rtol=1e-5, atol=1e-6)


def test_the_rows_drop_unmeasured_pairs_and_carry_the_log1p_contact():
    target = np.array([[1.0, np.nan], [0.0, 3.0]])
    sep = np.array([[2, 3], [1, 2]])
    pred = np.array([[0.5, 9.9], [0.25, 0.75]])
    r = PS.rows_of(target, sep, pred)
    assert r["anchor"].tolist() == [0, 1, 1] and r["sep"].tolist() == [2, 1, 2]
    np.testing.assert_allclose(r["y"], np.log1p([1.0, 0.0, 3.0]))
    np.testing.assert_allclose(r["pred"], [0.5, 0.25, 0.75])
    assert 9.9 not in r["pred"], "the pair the store does not measure carries no row"


def test_a_negative_contact_is_clipped_before_log1p_as_everywhere_else():
    r = PS.rows_of(np.array([[-0.5]]), np.array([[1]]), np.array([[0.0]]))
    assert float(r["y"][0]) == 0.0


def test_the_rows_feed_the_choice_measure_and_a_head_that_knows_the_answer_scores_one():
    """End to end on the two sides of one anchor, with the real measure: a score that is the measured contact
    picks every choice, its negation picks none, and a constant ties at a half."""
    rng = np.random.default_rng(2)
    t_l, t_r = rng.random((4, 4)) + 0.1, rng.random((4, 4)) + 0.1
    s_l = -np.full((4, 4), 3, dtype=np.int64)
    s_r = np.full((4, 4), 3, dtype=np.int64)
    L = PS.rows_of(t_l, s_l, np.log1p(t_l))
    R = PS.rows_of(t_r, s_r, np.log1p(t_r))
    perfect = AC.choice_rows(L["sep"], L["y"], L["pred"], R["sep"], R["y"], R["pred"], L["anchor"], R["anchor"])
    assert perfect["rows"] > 0 and perfect["share"] == 1.0
    worst = AC.choice_rows(L["sep"], L["y"], -L["pred"], R["sep"], R["y"], -R["pred"], L["anchor"], R["anchor"])
    assert worst["share"] == 0.0 and worst["rows"] == perfect["rows"]
    flat = AC.choice_rows(L["sep"], L["y"], np.zeros_like(L["pred"]), R["sep"], R["y"],
                          np.zeros_like(R["pred"]), L["anchor"], R["anchor"])
    assert flat["share"] == 0.5


def test_a_head_that_only_reads_the_distance_ties_at_a_half():
    """The measure's point: both candidates are the same distance from the anchor, so anything that reads the
    distance alone scores exactly chance. A head is worth nothing here unless it reads the two states."""
    head = a_head(seed=3)
    with torch.no_grad():                           # silence the states: only the distance term is left
        for p in head.inp.parameters():
            p.zero_()
    rng = np.random.default_rng(3)
    xa, xl, xr = rng.normal(size=(4, 6)), rng.normal(size=(4, 6)), rng.normal(size=(4, 6))
    sep_l, sep_r = -np.full((4, 4), 3, dtype=np.int64), np.full((4, 4), 3, dtype=np.int64)
    t_l, t_r = rng.random((4, 4)) + 0.1, rng.random((4, 4)) + 0.1
    L = PS.rows_of(t_l, sep_l, PS.head_scores(head, xa, xl, sep_l))
    R = PS.rows_of(t_r, sep_r, PS.head_scores(head, xa, xr, sep_r))
    got = AC.choice_rows(L["sep"], L["y"], L["pred"], R["sep"], R["y"], R["pred"], L["anchor"], R["anchor"])
    assert got["rows"] > 0 and got["share"] == 0.5


def test_the_bar_is_read_off_the_interval_and_not_off_the_point_estimate():
    """The first run (19 Dec, job 6944526) printed "not cleared" for 0.5947 against a bar of 0.6549, from 33
    anchors whose interval was [0.5308, 0.6605] — which contains the bar. A point below a bar is not evidence
    of being below it, and a verdict that says so invites the reading the interval exists to prevent."""
    assert "does not settle" in PS.against_bar(0.5947, 0.5308, 0.6605, 0.6549, "accuracy")
    assert "clears the bar" in PS.against_bar(0.70, 0.66, 0.75, 0.6549, "accuracy")
    assert "is below the bar" in PS.against_bar(0.52, 0.49, 0.56, 0.6549, "accuracy")
    touching = PS.against_bar(0.60, 0.6549, 0.70, 0.6549, "accuracy")   # a bound exactly on the bar
    assert "does not settle" in touching, "an interval whose end touches the bar has not cleared it"
