"""track_wide_ag.py: the benchmark's tracks grouped by output type, and an output cut to the window's cells."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "track_wide_ag", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "track_wide_ag.py")
WA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(WA)


def test_tracks_are_grouped_by_output_type_and_an_unmatched_one_is_left_out():
    rows = [dict(track="0", assay="DNASE", ag_tracks="3"), dict(track="1", assay="CHIP_TF", ag_tracks="7 9"),
            dict(track="2", assay="DNASE", ag_tracks="4"), dict(track="3", assay="RNA_SEQ", ag_tracks=""),
            dict(track="4", assay="", ag_tracks="1")]
    p = WA.plan(rows)
    assert set(p) == {"DNASE", "CHIP_TF"} and p["DNASE"] == [(0, [3]), (2, [4])] and p["CHIP_TF"] == [(1, [7, 9])]


def test_an_output_is_cut_to_the_windows_cells_and_its_tracks_averaged():
    res, lo = 32, (WA.CTX - WA.WIN) // 2
    n = WA.CTX // res
    v = np.zeros((n, 5), dtype=np.float32)
    v[:, 0] = np.arange(n)                                  # track 0 rises by one per 32 bases
    v[:, 1] = 10.0
    got = WA.cells_of(v, res, lo, [[0], [1, 2]])
    assert got.shape == (WA.WIN // WA.BIN, 2)
    first = lo // res
    assert np.isclose(got[0, 0], np.mean(np.arange(first, first + 4)))
    assert np.isclose(got[0, 1], 5.0)                       # the mean of a 10 track and a 0 track
    with pytest.raises(ValueError):
        WA.cells_of(v, 48, lo, [[0]])


def test_what_is_stored_is_signal_not_its_logarithm():
    """The defect of 20 Dec 2026: this script stored log1p and the scorer it feeds takes log1p itself, so
    AlphaGenome's side was logged twice and read 0.503 where its signal reads 0.568. A cell holding 100 is
    stored as 100; a negative output is floored at zero; and the index says which it is."""
    res, lo = 128, (WA.CTX - WA.WIN) // 2
    v = np.zeros((WA.CTX // res, 2), dtype=np.float32)
    v[:, 0], v[:, 1] = 100.0, -3.0
    got = WA.stored(v, res, lo, [[0], [1]])
    assert np.allclose(got[:, 0], 100.0), "a logged value would read about 4.6"
    assert np.all(got[:, 1] == 0.0)
    assert WA.UNITS == "signal"


def test_a_finer_cell_averages_a_per_base_output_and_repeats_a_coarser_one():
    lo = (WA.CTX - WA.WIN) // 2
    fine = np.arange(WA.CTX, dtype=np.float32)[:, None]            # one track, per base: its value is its position
    got = WA.cells_of(fine, 1, lo, [[0]], 32)
    assert got.shape == (WA.WIN // 32, 1)
    assert np.isclose(got[0, 0], lo + 15.5) and np.isclose(got[1, 0], lo + 47.5)
    coarse = np.arange(WA.CTX // 128, dtype=np.float32)[:, None]   # ChIP-seq: one value per 128 bases
    rep = WA.cells_of(coarse, 128, lo, [[0]], 32)
    assert rep.shape == (WA.WIN // 32, 1)
    assert rep[:4, 0].tolist() == [lo // 128] * 4 and rep[4, 0] == lo // 128 + 1   # repeated, never interpolated
    assert np.allclose(WA.cells_of(coarse, 128, lo, [[0]], 128)[:, 0], coarse[lo // 128:(lo + WA.WIN) // 128, 0])
    with pytest.raises(ValueError):
        WA.cells_of(fine, 48, lo, [[0]], 32)
