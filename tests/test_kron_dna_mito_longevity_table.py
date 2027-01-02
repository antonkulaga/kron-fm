"""mito_longevity_table.py: base composition from the store's codes."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "mito_longevity_table", Path(__file__).parents[1] / "scripts" / "kron_dna" / "mito_longevity_table.py")
ml = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ml)


def test_counts_and_ratios_leave_n_out_of_every_ratio():
    #          A  A  A  C  G  G  G  T  N  N(5: any code over 3 is N)
    codes = np.array([0, 0, 0, 1, 2, 2, 2, 3, 4, 5], dtype=np.uint8)
    got = ml.composition(codes)
    assert (got["a"], got["c"], got["g"], got["t"], got["n"]) == (3, 1, 3, 1, 2)
    assert got["gc"] == 0.5                       # 4 of the 8 bases that are A, C, G or T
    assert got["gc_skew"] == 0.5                  # (3 - 1) / (3 + 1)
    assert got["at_skew"] == 0.5


def test_a_ratio_with_nothing_under_it_is_none():
    got = ml.composition(np.array([0, 0, 3], dtype=np.uint8))
    assert got["gc"] == 0.0 and got["gc_skew"] is None and got["at_skew"] == round(1 / 3, 6)
    assert ml.composition(np.array([4, 4], dtype=np.uint8))["gc"] is None
