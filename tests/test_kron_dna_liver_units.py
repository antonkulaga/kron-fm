"""liver_units.py: the measures that say whether two genomes' tracks of one mark are the same quantity."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "liver_units", Path(__file__).parents[1] / "scripts" / "kron_dna" / "liver_units.py")
lu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lu)


def test_the_top_share_is_the_peak_cells_part_of_the_sum_and_nan_is_left_out():
    x = np.array([1.0] * 99 + [101.0] + [np.nan] * 5, dtype=np.float32)
    assert lu.top_share(x, 0.01) == pytest.approx(101 / 200)
    assert np.isnan(lu.top_share(np.zeros(10, dtype=np.float32)))


def test_a_mark_wholly_on_the_other_marks_peaks_scores_one_and_one_elsewhere_scores_zero():
    other = np.zeros(200, dtype=np.float32)
    other[:2] = 9.0                                              # the other mark's top 1 %: cells 0 and 1
    on, off = np.zeros(200, dtype=np.float32), np.zeros(200, dtype=np.float32)
    on[:2], off[50:60] = 5.0, 5.0
    assert lu.share_in_top_of(on, other) == 1.0 and lu.share_in_top_of(off, other) == 0.0
    half = on + off * 0.2                                        # 10 on the peaks, 10 elsewhere
    assert lu.share_in_top_of(half, other) == pytest.approx(0.5)


def test_describe_counts_empty_and_zero_cells_apart():
    lg = np.array([0.0, 0.0, 1.0, 2.0, np.nan], dtype=np.float32)
    d = lu.describe(lg, lg)
    assert d["cells"] == 5 and d["nan_share"] == pytest.approx(0.2) and d["zero_share"] == pytest.approx(0.5)
    assert d["max"] == 2.0 and d["q50"] == pytest.approx(0.5)


def test_window_cells_are_the_named_genomes_only_and_stop_at_the_stores_end():
    rows = [dict(species="a", global_start="256"), dict(species="b", global_start="0"), dict(species="a", global_start="1024")]
    assert lu.window_cells(rows, "a", 256, 128, 9).tolist() == [2, 3, 8]
    assert lu.window_cells(rows, "c", 256, 128, 9).size == 0


def test_a_mark_with_two_tracks_must_be_named_and_one_with_none_is_absent():
    rec = dict(tracks=[dict(id="H3K27ac|liver", target="H3K27ac"), dict(id="H3K27ac|lung", target="H3K27ac"),
                       dict(id="x", target="H3K27ac-multi")])
    assert lu.track_of(rec, "H3K27ac", "H3K27ac|liver")["id"] == "H3K27ac|liver"
    assert lu.track_of(rec, "H3K4me3", None) is None
    with pytest.raises(SystemExit):
        lu.track_of(rec, "H3K27ac", None)


def test_a_column_is_read_from_the_tracks_own_file_or_from_the_matrix(tmp_path):
    rec = dict(cells=3, ids=["a", "b"])
    m = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float16)
    m.tofile(tmp_path / "log1p.f16")
    assert lu.column(tmp_path, rec, dict(file="b", channel=1), "log1p").tolist() == [2.0, 4.0, 6.0]
    (tmp_path / "cells").mkdir()
    np.array([7, 8, 9], dtype=np.float16).tofile(tmp_path / "cells" / "b.log1p.f16")
    assert lu.column(tmp_path, rec, dict(file="b", channel=1), "log1p").tolist() == [7.0, 8.0, 9.0]
