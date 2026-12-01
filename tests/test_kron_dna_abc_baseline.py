"""abc_baseline.py: the annotation-only scores of an enhancer-gene pair."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "abc_baseline", Path(__file__).parents[1] / "scripts" / "kron_dna" / "diag" / "abc_baseline.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)


def test_average_precision_of_a_perfect_and_a_reversed_ranking():
    y = np.array([1, 1, 0, 0])
    assert ab.ap(np.array([4.0, 3, 2, 1]), y) == 1.0
    assert ab.ap(np.array([1.0, 2, 3, 4]), y) == pytest.approx((1 / 3 + 2 / 4) / 2)
    assert np.isnan(ab.ap(np.array([1.0, 2]), np.array([0, 0])))


def test_contact_is_flat_inside_the_floor_then_falls_as_one_over_distance():
    assert ab.contact(np.array([0, -4000, 5000, -50000])).tolist() == pytest.approx([2e-4, 2e-4, 2e-4, 2e-5])


def test_abc_share_is_the_elements_part_of_the_genes_total():
    signal = np.zeros(2001)
    signal[1100], signal[1500] = 6.0, 3.0            # two open cells: 100 and 500 cells from the TSS at cell 1000
    b = 128
    acc, num, share = ab.abc_scores(signal, 0, 1000, 1100, 1101, b, reach=1000 * b)
    assert acc == 6.0 and num == pytest.approx(6.0 / (100 * b))
    assert share == pytest.approx((6 / 100) / (6 / 100 + 3 / 500))
    acc2, _, share2 = ab.abc_scores(signal, 0, 1000, 1500, 1501, b, reach=1000 * b)
    assert acc2 == 3.0 and share + share2 == pytest.approx(1.0)
    assert ab.abc_scores(np.zeros(2001), 0, 1000, 1100, 1101, b, reach=1000 * b) == (0.0, 0.0, 0.0)
