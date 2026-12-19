"""contact_null.py: what a contact head has to beat -- the constant and distance-only predictors, on held-out
windows, with the zero share and variance each separation keeps after observed/expected."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

spec = importlib.util.spec_from_file_location(
    "contact_null", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "contact_null.py")
CN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CN)

CONTIGS = pl.DataFrame(dict(chrom=["chr1", "chr8", "chr9", "chrM"], start=[0, 0, 0, 0],
                            end=[400_000, 300_000, 300_000, 16_000], offset=[0, 400_000, 700_000, 1_000_000]))


def test_the_target_is_log1p_of_the_stored_value_and_keeps_its_gaps():
    x = np.array([[0.0, 1.0, np.nan, -0.5]])
    got = CN.target_of(x)
    assert np.isclose(got[0, 0], 0.0) and np.isclose(got[0, 1], np.log(2))
    assert np.isnan(got[0, 2])
    assert np.isclose(got[0, 3], 0.0), "a negative value is clamped, as contacts.contact_target clamps it"


def test_windows_land_inside_one_contig_of_the_chromosomes_asked_for():
    offsets = CN.windows_on(CONTIGS, ["chr8", "chr9"], take=100_000, count=20, seed=0)
    assert len(offsets) == 20 and offsets == sorted(offsets)
    for a in offsets:
        rows = [r for r in CONTIGS.iter_rows(named=True)
                if r["offset"] <= a and a + 100_000 <= r["offset"] + (r["end"] - r["start"])]
        assert len(rows) == 1 and rows[0]["chrom"] in ("chr8", "chr9")
    assert CN.windows_on(CONTIGS, ["chr8"], 100_000, 5, 0) == CN.windows_on(CONTIGS, ["chr8"], 100_000, 5, 0)


def test_a_chromosome_with_no_room_for_a_window_is_refused():
    try:
        CN.windows_on(CONTIGS, ["chrM"], take=100_000, count=3, seed=0)
    except ValueError as e:
        assert "chrM" in str(e)
    else:
        raise AssertionError("a window longer than every contig should be refused, not silently moved")


def targets(values: list[np.ndarray]) -> list[np.ndarray]:
    return [np.asarray(v, dtype=np.float64) for v in values]


def test_the_distance_mean_is_per_diagonal_and_ignores_the_pairs_with_no_value():
    a = np.array([[[1.0], [3.0]], [[1.0], [np.nan]]])                  # [cells=2, diagonals=2, tracks=1]
    b = np.array([[[3.0], [5.0]], [[np.nan], [np.nan]]])
    m = CN.diagonal_mean(targets([a, b]))
    assert m.shape == (2, 1)
    assert np.isclose(m[0, 0], (1 + 1 + 3) / 3) and np.isclose(m[1, 0], 4.0)


def test_a_diagonal_seen_nowhere_falls_back_to_the_overall_mean_so_the_predictor_is_defined():
    a = np.array([[[2.0], [np.nan]], [[4.0], [np.nan]]])
    m = CN.diagonal_mean(targets([a]))
    assert np.isclose(m[0, 0], 3.0) and np.isclose(m[1, 0], 3.0)


def test_the_mse_of_a_predictor_is_one_number_per_window_over_the_pairs_the_target_has():
    a = np.array([[[1.0], [np.nan]], [[3.0], [5.0]]])
    out = CN.mse_per_window(targets([a]), np.array([[2.0], [5.0]]))
    assert out.shape == (1,) and np.isclose(out[0], (1 + 1 + 0) / 3)


def test_a_window_with_no_pair_at_all_is_nan_and_is_dropped_from_the_comparison():
    empty = np.full((2, 2, 1), np.nan)
    good = np.array([[[1.0], [1.0]], [[1.0], [1.0]]])
    mse = CN.mse_per_window(targets([empty, good]), np.zeros((2, 1)))
    assert np.isnan(mse[0]) and np.isclose(mse[1], 1.0)
    diff, lo, hi, share = CN.paired_ci(mse, mse + 0.5, draws=50)
    assert np.isclose(diff, -0.5) and share == 1.0, "the NaN window must not reach the bootstrap"


def test_the_bands_report_the_zero_share_and_the_variance_each_separation_keeps():
    t = np.zeros((4, 4, 1))
    t[:, 2:, 0] = np.array([[0.0, 0.0], [0.0, 2.0], [0.0, 2.0], [0.0, 2.0]])
    rows = CN.per_offset(targets([t]), bands=2)
    assert [(r["first_offset"], r["last_offset"]) for r in rows] == [(0, 1), (2, 3)]
    assert rows[0]["zero_share"] == 1.0 and rows[0]["variance"] == 0.0
    assert np.isclose(rows[1]["zero_share"], 5 / 8)


def test_the_interval_is_paired_so_a_predictor_better_on_every_window_is_called_better():
    worse = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    better = worse - 0.2
    diff, lo, hi, share = CN.paired_ci(better, worse, draws=500)
    assert np.isclose(diff, -0.2) and hi < 0 and share == 1.0
    diff2, lo2, hi2, share2 = CN.paired_ci(worse, worse, draws=500)
    assert diff2 == 0.0 and lo2 == 0.0 and hi2 == 0.0
