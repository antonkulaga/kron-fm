"""contact_agreement.py: what two contact maps agree on at a fixed separation, the ceiling on any sequence
model's agreement with one of them."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "contact_agreement", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "contact_agreement.py")
CA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CA)


def two_maps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``[cells, diagonals, 2]`` from two ``[cells, diagonals]`` tables."""
    return np.stack([np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)], -1)


def test_two_identical_maps_agree_completely():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(40, 3))
    got = CA.correlations_on(two_maps(m, m), 0, 3)
    assert got.size == 3 and np.allclose(got, 1.0)


def test_two_maps_that_mirror_each_other_agree_at_minus_one():
    rng = np.random.default_rng(1)
    m = rng.normal(size=(40, 2))
    assert np.allclose(CA.correlations_on(two_maps(m, -m), 0, 2), -1.0)


def test_the_shared_decay_with_distance_cannot_inflate_the_agreement():
    """Both maps are a pure function of the diagonal, so they share the whole distance law and nothing else.
    Within one diagonal there is no spread, so no correlation is produced at all -- the measure refuses to count
    what distance explains, which is why it is a ceiling and not a restatement of the decay."""
    d = np.arange(5, dtype=float)
    m = np.broadcast_to(d[None, :], (30, 5)).copy()
    assert CA.correlations_on(two_maps(m, 2 * m), 0, 5).size == 0


def test_a_diagonal_with_too_few_usable_cells_is_not_correlated():
    m = np.full((30, 2), np.nan)
    m[:5, 0] = np.arange(5)
    n = m.copy()
    assert CA.correlations_on(two_maps(m, n), 0, 2, min_cells=20).size == 0
    m2 = np.tile(np.arange(30, dtype=float)[:, None], (1, 2))
    assert CA.correlations_on(two_maps(m2, m2), 0, 2, min_cells=20).size == 2


def test_only_the_cells_both_maps_measured_are_compared():
    a = np.arange(30, dtype=float)[:, None].repeat(2, 1)
    b = a.copy()
    b[:5, 0] = np.nan                                        # the second map is missing five cells there
    got = CA.correlations_on(two_maps(a, b), 0, 1, min_cells=20)
    assert got.size == 1 and np.isclose(got[0], 1.0)


def test_every_pair_of_maps_is_counted_once():
    rng = np.random.default_rng(2)
    t = rng.normal(size=(40, 1, 4))
    assert CA.correlations_on(t, 0, 1).size == 6           # 4 maps, 4*3/2 pairs, one diagonal


def test_bands_given_in_bases_land_on_the_same_separations_at_both_cell_sizes():
    """The point of the option: 0.1-1 Mb must mean the same separations whether the cells are 5 kb or 100 kb,
    or the comparison measures distance where it means to measure pooling."""
    fine = CA.bands_in_bases([100_000, 500_000, 1_000_000], cell=5_000, diagonals=201)
    coarse = CA.bands_in_bases([100_000, 500_000, 1_000_000], cell=100_000, diagonals=201)
    assert [(a * 5_000, (b - 1) * 5_000) for a, b in fine] == [(100_000, 500_000), (500_000, 1_000_000)]
    assert [(a * 100_000, (b - 1) * 100_000) for a, b in coarse] == [(100_000, 500_000), (500_000, 1_000_000)]


def test_a_band_past_a_store_s_reach_is_dropped_rather_than_quietly_shortened():
    """A 5 kb store reaches 1 Mb, so it has nothing to say about 10-20 Mb and must say nothing."""
    assert CA.bands_in_bases([10_000_000, 20_000_000], cell=5_000, diagonals=201) == []
    got = CA.bands_in_bases([10_000_000, 20_000_000], cell=100_000, diagonals=201)
    assert got == [(100, 201)]


def test_a_band_holding_no_separation_this_store_can_express_is_dropped_rather_than_widened():
    """110-150 kb falls between the 100 kb store's first and second diagonals, so it has nothing to report; a
    band that does contain one of them keeps it, even when it is narrower than a cell."""
    assert CA.bands_in_bases([110_000, 150_000], cell=100_000, diagonals=201) == []
    assert CA.bands_in_bases([100_000, 102_000], cell=100_000, diagonals=201) == [(1, 2)]


def test_the_per_pair_table_is_symmetric_and_scores_each_pair_once():
    rng = np.random.default_rng(3)
    t = rng.normal(size=(40, 2, 3))
    agree, zeros = CA.by_pair_on(t, 0, 2)
    assert agree.shape == (3, 3) and np.isnan(np.diag(agree)).all()
    assert np.allclose(agree, agree.T, equal_nan=True)
    assert np.allclose(zeros, zeros.T, equal_nan=True)


def test_the_per_pair_table_counts_how_thin_the_two_maps_are_where_they_are_compared():
    """Two maps, one all zeros and one all ones, over cells with spread elsewhere: half the compared values
    are a measured zero, which is what the depth test reads."""
    t = np.zeros((30, 1, 2))
    t[:, 0, 0] = 0.0
    t[:, 0, 1] = np.arange(30, dtype=float)
    agree, zeros = CA.by_pair_on(t, 0, 1)
    assert np.isclose(zeros[0, 1], (30 + 1) / 60), "every value of the first map and the one zero of the second"
    assert np.isnan(agree[0, 1]), "neither map varies, so there is no correlation to report"


def test_a_pair_too_thin_to_correlate_still_reports_its_depth():
    """The pair that cannot be scored is the most important one for the depth test, so losing its zero share
    would bias the very comparison the table exists for."""
    t = np.zeros((30, 1, 2))
    agree, zeros = CA.by_pair_on(t, 0, 1)
    assert np.isnan(agree[0, 1]) and zeros[0, 1] == 1.0


def test_a_pair_with_no_cells_at_all_is_left_out_of_both_tables():
    t = np.full((30, 1, 2), np.nan)
    agree, zeros = CA.by_pair_on(t, 0, 1)
    assert np.isnan(agree[0, 1]) and np.isnan(zeros[0, 1])


def test_the_bands_start_past_the_diagonal_a_cell_shares_with_itself():
    bands = CA.bands_of(201, 8)
    assert bands[0][0] == 1, "diagonal 0 is a cell with itself and every map agrees on it trivially"
    assert bands[-1][1] == 201 and all(b > a for a, b in bands)
    assert sum(b - a for a, b in bands) == 200
