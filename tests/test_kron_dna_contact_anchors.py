"""contact_anchors.py: a cell's counts from the band of observed / expected values, and which cells are anchors."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "contact_anchors", Path(__file__).parents[1] / "scripts" / "kron_dna" / "contact_anchors.py")
ca = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ca)


def test_a_pair_counts_for_both_its_cells_and_a_masked_cell_has_no_coverage():
    expected = np.array([10.0, 2.0, 1.0])
    values = np.zeros((4, 3))
    values[0, 0], values[0, 2], values[1, 1] = 1.0, 3.0, 2.0      # (0,0): 10 counts; (0,2): 3; (1,2): 4
    values[3] = np.nan
    cov = ca.coverage(values, expected)
    assert cov[:3].tolist() == [13.0, 4.0, 7.0] and np.isnan(cov[3])


def test_anchors_are_the_cells_well_above_the_median():
    cov = np.array([1.0, 1.0, 1.0, 2.0, 9.0, np.nan])
    mask, median = ca.anchors(cov, fold=3.0)
    assert median == 1.0 and mask.tolist() == [False, False, False, False, True, False]
    assert not ca.anchors(np.array([0.0, 0.0, 5.0]), 3.0)[0].any()     # a median of zero gives no anchors
