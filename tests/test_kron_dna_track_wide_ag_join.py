"""track_wide_ag_join.py: the fold models' predictions stitched into one array over the whole benchmark.

The arrangement only means anything if each window has exactly one model entitled to score it, so the
judgements under test are what happens when two runs claim a window and when none does."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "track_wide_ag_join",
    Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "track_wide_ag_join.py")
AJ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AJ)


def run(label, windows, value, cells=4, tracks=3):
    ix = dict(label=label, model=label, subset=f"test_strict_{label}", windows=list(windows))
    arr = np.full((len(windows), cells, tracks), float(value), dtype=np.float32)
    return ix, arr


def test_two_folds_that_partition_the_benchmark_become_one_array():
    """The real arrangement: fold-1 holds out 23 of the 41 windows and fold-3 the other 18."""
    got, prov = AJ.join([run("fold-1", [0, 2, 4], 1.0), run("fold-3", [1, 3], 2.0)], 5)
    assert got.shape == (5, 4, 3)
    assert [float(got[w, 0, 0]) for w in range(5)] == [1.0, 2.0, 1.0, 2.0, 1.0]
    assert prov["covered"] == 5 and prov["missing"] == []
    assert prov["by_model"]["fold-1"]["windows"] == [0, 2, 4]


def test_a_window_two_models_claim_is_refused_rather_than_resolved():
    """Each window has exactly one model that held it out. Two claims means the subsets were not what they
    were taken to be, and averaging or last-wins would hide that behind a number."""
    with pytest.raises(ValueError, match="claimed by"):
        AJ.join([run("fold-1", [0, 1], 1.0), run("fold-3", [1, 2], 2.0)], 3)


def test_a_window_no_model_covers_stays_nan_and_is_named():
    """A partial benchmark is a fact to report, not a smaller benchmark to quietly score."""
    got, prov = AJ.join([run("fold-1", [0, 2], 1.0)], 4)
    assert np.isnan(got[1]).all() and np.isnan(got[3]).all()
    assert prov["missing"] == [1, 3] and prov["covered"] == 2


def test_runs_whose_tracks_do_not_line_up_are_refused():
    a = run("fold-1", [0], 1.0, tracks=3)
    b = run("fold-3", [1], 2.0, tracks=4)
    with pytest.raises(ValueError, match="cells and tracks"):
        AJ.join([a, b], 2)


def test_a_window_index_outside_the_benchmark_is_refused():
    with pytest.raises(ValueError, match="outside"):
        AJ.join([run("fold-1", [0, 9], 1.0)], 3)


def test_nothing_to_join_says_so():
    with pytest.raises(ValueError, match="no runs"):
        AJ.join([], 3)


def test_a_run_whose_rows_and_index_disagree_is_refused(tmp_path):
    """The two files are written together, so a mismatch means one of them is from another run."""
    d = tmp_path / "r"
    d.mkdir()
    (d / "index.json").write_text(json.dumps(dict(label="fold-1", windows=[0, 1, 2])))
    np.save(d / "tracks_128.npy", np.zeros((2, 4, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="rows for"):
        AJ.read_run(d)


def test_a_run_reads_back_as_it_was_written(tmp_path):
    d = tmp_path / "ok"
    d.mkdir()
    (d / "index.json").write_text(json.dumps(dict(label="fold-3", model="fold-3",
                                                  subset="test_strict_fold3", windows=[1, 4])))
    np.save(d / "tracks_128.npy", np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3))
    ix, arr = AJ.read_run(d)
    assert ix["windows"] == [1, 4] and arr.shape == (2, 4, 3)
    got, prov = AJ.join([(ix, arr)], 5)
    assert float(got[1, 0, 0]) == 0.0 and float(got[4, 0, 0]) == 12.0
    assert prov["missing"] == [0, 2, 3]
