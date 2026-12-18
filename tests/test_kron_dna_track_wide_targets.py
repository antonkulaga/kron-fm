"""track_wide_targets.py: only matched channels enter, a finer store pools into 128-base bins, and the bins hold
signal, not log1p."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "track_wide_targets", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "track_wide_targets.py")
TW = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TW)


def test_only_channels_with_a_counterpart_enter_in_head_order():
    match = {"a": [dict(channel=0, id="x", ag_tracks=[3]), dict(channel=1, id="y", ag_tracks=[])],
             "b": [dict(channel=7, id="z", ag_tracks=[1, 2])]}
    got = TW.kept(match)
    assert [(r["head"], r["channel"], r["id"]) for r in got] == [("a", 0, "x"), ("b", 7, "z")]
    assert TW.kept({"a": [dict(channel=0, id="x", ag_tracks=[])]}) == []


def test_a_finer_store_pools_into_bins_of_signal_and_a_128_store_passes_through():
    cells = np.log1p(np.arange(TW.CELLS * 4, dtype=np.float32)).reshape(-1, 1)   # 32-base cells, one channel
    got = TW.to_bins(cells, 32)
    assert got.shape == (TW.CELLS, 1)
    assert np.isclose(got[0, 0], np.mean([0, 1, 2, 3]))            # the mean of the signal, not of its log1p
    assert np.isclose(got[-1, 0], np.mean(np.arange(TW.CELLS * 4 - 4, TW.CELLS * 4)))
    flat = np.log1p(np.arange(TW.CELLS, dtype=np.float32)).reshape(-1, 1)
    assert np.allclose(TW.to_bins(flat, 128)[:, 0], np.arange(TW.CELLS))
    with pytest.raises(ValueError, match="does not divide"):
        TW.to_bins(cells, 48)


def test_negative_signal_never_comes_back_from_the_inverse():
    assert (TW.to_bins(np.full((TW.CELLS, 2), -0.5, dtype=np.float32), 128) == 0).all()


def test_a_window_is_snapped_back_to_the_grid_and_never_forward():
    assert TW.snapped([0, 127, 128, 129, 2547564357]) == [0, 0, 128, 128, 2547564288]
    for a, b in zip([1225102, 7406049], TW.snapped([1225102, 7406049])):
        assert b % TW.BIN == 0 and 0 <= a - b < TW.BIN     # back by under one bin, never past it


def test_snapping_refuses_a_base_before_the_genome():
    try:
        TW.snapped([-1])
    except ValueError as e:
        assert "before the genome" in str(e)
    else:
        raise AssertionError("a negative offset was not refused")
