"""paired_probe_gap.py: the head-minus-ridge comparison recomputed from two saved probe files.

The judgements under test are what makes two files pairable at all, and what the bootstrap resamples."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "paired_probe_gap", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "paired_probe_gap.py")
PG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PG)

# The redesign run's probe outputs live in a scratch directory that is one machine's, so the test that
# reads them takes its path from the environment rather than carrying it in a public file. Unset, that
# one test skips and the rest still run; `KRON_DNA_PROBE_DIR=<the run's output directory>` turns it on.
JEPA = Path(os.environ.get("KRON_DNA_PROBE_DIR", "/nonexistent"))


def doc(cols, cells, per, **extra):
    d = dict(target_columns=list(cols), target_cell_types=list(cells), per_target=dict(per))
    d.update(extra)
    return d


def test_two_files_describing_the_same_rows_in_the_same_order_are_pairable():
    a = doc(["c1", "c2", "c3"], ["GM", "GM", "K5"], {"head": [0.1, 0.2, 0.3]})
    b = doc(["c1", "c2", "c3"], ["GM", "GM", "K5"], {"ridge": [0.1, 0.2, 0.3]})
    assert list(PG.pairable(a, b)) == ["GM", "GM", "K5"]


def test_the_same_columns_in_a_different_order_are_refused():
    """The case this check exists for. Pairing these would compare one cell type's head with another's
    ridge and produce a mean, an interval and no sign at all that the rows were shuffled."""
    a = doc(["c1", "c2", "c3"], ["GM", "GM", "K5"], {"head": [0.1, 0.2, 0.3]})
    b = doc(["c3", "c1", "c2"], ["K5", "GM", "GM"], {"ridge": [0.3, 0.1, 0.2]})
    with pytest.raises(ValueError, match="in a different order"):
        PG.pairable(a, b)


def test_different_rows_altogether_say_so_rather_than_blaming_the_order():
    a = doc(["c1", "c2"], ["GM", "GM"], {"head": [0.1, 0.2]})
    b = doc(["c1", "c9"], ["GM", "GM"], {"ridge": [0.1, 0.2]})
    with pytest.raises(ValueError, match="not the same rows"):
        PG.pairable(a, b)


def test_a_disagreement_about_the_evaluation_is_refused_before_the_rows_are_read():
    """Two probes of the same checkpoint scored on different numbers of held-out windows are not two
    measurements of one thing, however well their columns line up."""
    a = doc(["c1"], ["GM"], {"head": [0.1]}, held_windows=12)
    b = doc(["c1"], ["GM"], {"ridge": [0.1]}, held_windows=24)
    with pytest.raises(ValueError, match="held_windows"):
        PG.pairable(a, b)


def test_a_file_without_the_per_target_rows_says_what_to_do():
    a = doc(["c1"], ["GM"], {"head": [0.1]})
    b = {"target_columns": ["c1"]}
    with pytest.raises(ValueError, match="rescore"):
        PG.pairable(a, b)


def test_rows_of_names_the_keys_the_file_holds():
    d = doc(["c1"], ["GM"], {"redesign:shown": [0.4]})
    assert PG.rows_of(d, "redesign:shown") == np.array([0.4])
    with pytest.raises(KeyError, match="redesign:shown"):
        PG.rows_of(d, "redesign:hidden")


def test_the_interval_is_over_cell_types_not_columns():
    """The columns of one cell type move together, so resampling columns would report an interval far
    too narrow. Here every column of a cell type carries that cell type's whole difference: there are
    really 4 observations, not 80, and the cell-type bootstrap is the one that says so."""
    cells = np.repeat(["a", "b", "c", "d"], 20)
    per_cell = {"a": 0.10, "b": 0.12, "c": -0.11, "d": -0.09}
    d = np.array([per_cell[c] for c in cells])
    head, ridge = d, np.zeros_like(d)
    _, lo, hi = PG.gap(head, ridge, cells, draws=2000)
    assert lo < 0 < hi, "four cell types that disagree in sign cannot settle anything"
    _, lo_col, hi_col = PG.gap(head, ridge, np.arange(len(d)).astype(str), draws=2000)
    assert (hi_col - lo_col) < (hi - lo), "resampling columns understates the interval"


def test_the_paired_mean_is_of_the_differences_and_survives_an_unequal_cell_type():
    cells = np.array(["a", "a", "a", "b"])
    head = np.array([0.5, 0.4, 0.3, 0.9])
    ridge = np.array([0.1, 0.1, 0.1, 0.1])
    v, lo, hi = PG.gap(head, ridge, cells, draws=500)
    assert v == pytest.approx((head - ridge).mean())
    assert lo <= v <= hi


def test_shapes_that_do_not_line_up_are_refused():
    with pytest.raises(ValueError, match="shapes differ"):
        PG.gap(np.zeros(3), np.zeros(4), np.array(["a", "a", "a"]))


def test_how_an_interval_is_reported():
    assert "clear of zero" == PG.settles(0.007, 0.016)
    assert PG.settles(-0.070, -0.007).startswith("clear of zero")
    assert "not a finding that they are equal" in PG.settles(-0.027, 0.006)


@pytest.mark.skipif(not (JEPA / "fprobe-fuse-readout-20k.json").exists(),
                    reason="set KRON_DNA_PROBE_DIR to the run's output directory to check the real files")
def test_the_redesign_s_20k_checkpoint_reads_as_the_trainer_reported_it():
    """The real files, so the arithmetic is checked against the thing it will be used on. The trainer
    reported -0.005 [-0.028, +0.007] for the head against the ridge on the same states at 20,000 steps
    (652258908); this recomputes it from the saved rows."""
    A = json.loads((JEPA / "fprobe-fuse-readout-20k.json").read_text())
    B = json.loads((JEPA / "readout-fuse-readout-20k.json").read_text())
    cells = PG.pairable(A, B)
    assert len(cells) == 507 and len(np.unique(cells)) == 24
    v, lo, hi = PG.gap(PG.rows_of(B, "redesign:shown"), PG.rows_of(A, "redesign:shown"), cells)
    assert v == pytest.approx(-0.005, abs=0.001)
    assert lo == pytest.approx(-0.027, abs=0.002) and hi == pytest.approx(0.007, abs=0.002)
    assert lo <= 0 <= hi, "the gap contains zero at 20k, which is where the pre-registered rule reads it"
