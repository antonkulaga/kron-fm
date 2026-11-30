"""multi_mask.py: which channels pair as unique and multi, and when a cell's two versions count as different."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "multi_mask", Path(__file__).parents[1] / "scripts" / "kron_dna" / "multi_mask.py")
mm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mm)


def test_channels_pair_by_id_with_the_strand_kept():
    ids = ["A", "C_P", "C_M", "Amulti", "Cmulti_P", "Cmulti_M", "lonely"]
    assert mm.pairs_of(ids) == [(0, 3), (1, 4), (2, 5)]


def test_a_cell_differs_only_above_the_floor_and_past_the_ratio():
    u = np.array([0.0, 0.0, 10.0, 10.0, 30.0])
    m = np.array([3.0, 9.0, 19.0, 21.0, 10.0])
    #            weak  empty in unique  under 2x  over 2x  the unique larger (ratio tracks)
    assert mm.differs(u, m, floor=8, ratio=2).tolist() == [False, True, False, True, True]


def test_shares_by_chromosome_follow_the_layouts_cells():
    rows = [("chr1", 0, 256, 0), ("chr2", 0, 256, 256)]
    w = np.array([1.0, 1.0, 0.0, 2.0])
    assert mm.by_chrom(w, rows, 128) == {"chr1": 0.5, "chr2": 0.5}
