"""track_bench_map.py: the map groups benchmark tracks by head, finer cells become 128-base bins, and a checkpoint
whose head holds another experiment at a mapped channel is refused."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "track_bench_map", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "track_bench_map.py")
TM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TM)

MAP = [dict(track=0, head="bench", channel=2, id="E0"), dict(track=3, head="tss", channel=7, id="E3_P"),
       dict(track=1, head="bench", channel=0, id="E1")]


def test_the_map_is_grouped_by_head_and_a_track_listed_twice_is_refused():
    g = TM.by_head(MAP)
    assert g["bench"][0].tolist() == [0, 1] and g["bench"][1].tolist() == [2, 0] and g["tss"][1].tolist() == [7]
    with pytest.raises(ValueError, match="twice"):
        TM.by_head(MAP + [dict(track=3, head="bench", channel=1)])


def test_finer_cells_are_averaged_into_bins_and_bins_pass_through():
    fine = np.arange(8 * 2, dtype=np.float32).reshape(8, 2)             # 4 bins of 2 cells
    got = TM.to_bins(fine, cells=4)
    assert got.shape == (4, 2) and np.allclose(got[:, 0], [1, 5, 9, 13])
    assert np.array_equal(TM.to_bins(got, cells=4), got)
    with pytest.raises(ValueError, match="no multiple"):
        TM.to_bins(fine[:7], cells=4)


def test_a_checkpoint_with_another_experiment_at_a_mapped_channel_is_refused():
    TM.check_ids(["E1", "x", "E0"], MAP, "bench")
    with pytest.raises(ValueError, match="channel 2"):
        TM.check_ids(["E1", "x", "other"], MAP, "bench")
    with pytest.raises(ValueError, match="no such channel"):
        TM.check_ids(["a"], MAP, "tss")


def windows_csv(path, starts, chrom="chr8"):
    import polars as pl
    rows = {"window_id": [f"w{k:03d}" for k in range(len(starts))], "chrom": [chrom] * len(starts),
            "start": list(starts), "end": [s + TM.WIN for s in starts]}
    pl.DataFrame(rows).write_csv(path)
    return pl.read_csv(path)


def test_a_map_beside_its_own_windows_refuses_another_window_list(tmp_path):
    import pytest
    (tmp_path / "bench").mkdir()
    m = tmp_path / "bench" / "map.json"
    m.write_text("{}")
    windows_csv(tmp_path / "bench" / "windows.csv", [1225088, 7405952])      # the benchmark's own, snapped
    other = windows_csv(tmp_path / "other.csv", [1225102, 7406049])          # the source's, unsnapped
    with pytest.raises(SystemExit, match="is not the window list of"):
        TM.beside_its_own_windows(tmp_path / "other.csv", m, other)


def test_the_same_windows_by_another_path_and_a_map_with_none_beside_it_both_pass(tmp_path):
    (tmp_path / "bench").mkdir()
    m = tmp_path / "bench" / "map.json"
    m.write_text("{}")
    windows_csv(tmp_path / "bench" / "windows.csv", [1225088, 7405952])
    same = windows_csv(tmp_path / "copy.csv", [1225088, 7405952])            # a copy: same coordinates
    TM.beside_its_own_windows(tmp_path / "copy.csv", m, same)
    bare = tmp_path / "bare.json"                                           # the 24-track map: nothing beside it
    bare.write_text("{}")
    TM.beside_its_own_windows(tmp_path / "copy.csv", bare, same)


def test_negative_channel_cannot_silently_select_last_output():
    with pytest.raises(ValueError, match="no such channel"):
        TM.check_ids(["x", "last"], [dict(head="h", channel=-1, id="last")], "h")


def test_command_does_not_override_embedded_requirements(tmp_path):
    import json
    m = tmp_path / "map.json"
    m.write_text(json.dumps({"map": MAP, "requirements": {"E0": {"head": "fine"}}}))
    replacement = tmp_path / "other.json"
    replacement.write_text('{"E0":{"head":"old"}}')
    with pytest.raises(ValueError, match="embedded checks"):
        TM.main(["windows.csv", str(m), str(tmp_path), "--requirements", str(replacement)])


def test_strands_apart_needs_both_strands(tmp_path):
    """The two predictions that are averaged cannot be saved apart when only one is made."""
    with pytest.raises(SystemExit, match="needs both strands"):
        TM.main(["windows.csv", "map.json", str(tmp_path), "--one-strand", "--strands-apart"])


def test_a_head_coarser_than_the_bin_repeats_its_value_and_says_so():
    coarse = np.arange(8, dtype=np.float32).reshape(4, 2)               # 4 cells per window, 2 tracks
    got = TM.to_bins(coarse, cells=16)                                  # 16 bins asked for
    assert got.shape == (16, 2)
    assert np.array_equal(got[:4], np.repeat(coarse[:1], 4, axis=0)) and np.array_equal(got[::4], coarse)
    assert got.mean(0).tolist() == coarse.mean(0).tolist()              # the mean signal is kept
    assert TM.repeat_factor(4, 16) == 4 and TM.repeat_factor(16, 16) == 1 and TM.repeat_factor(64, 16) == 1
    import pytest
    with pytest.raises(ValueError):
        TM.to_bins(coarse[:3], cells=16)
