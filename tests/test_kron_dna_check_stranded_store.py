"""check_stranded_store.py: a position's store cell across the genome's placed stretches, and a cell's flags."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "check_stranded_store", Path(__file__).parents[1] / "scripts" / "kron_dna" / "check_stranded_store.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_a_position_falls_in_the_cell_of_its_placed_stretch_or_in_none():
    start, end, offset = np.array([10, 100]), np.array([30, 140]), np.array([0, 20])      # a gap from 30 to 100
    got = check.cell_of(start, end, offset, np.array([5, 10, 17, 18, 29, 30, 99, 100, 139, 140]), 8)
    assert got.tolist() == [-1, 0, 0, 1, 2, -1, -1, 2, 7, -1]         # base 100 is global 20, cell 2, as base 29 is


def test_a_cell_carries_every_flag_of_its_bases_and_the_last_cell_may_be_short():
    labels = np.zeros(10, np.uint8)
    labels[[1, 3]], labels[9] = (1, 4), 2
    flags = check.cell_flags(labels, 3, 4, step=2)
    assert flags.tolist() == [5, 0, 2]
    assert check.bit(flags, 2).tolist() == [True, False, False]


def test_rank_agreement_ignores_a_monotone_transform():
    a = np.array([1.0, 5.0, 2.0, 9.0])
    assert abs(check.rank_r(a, a ** 0.75) - 1) < 1e-12 and check.rank_r(a, -a) < -0.99
