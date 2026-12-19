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


def test_the_bands_start_past_the_diagonal_a_cell_shares_with_itself():
    bands = CA.bands_of(201, 8)
    assert bands[0][0] == 1, "diagonal 0 is a cell with itself and every map agrees on it trivially"
    assert bands[-1][1] == 201 and all(b > a for a, b in bands)
    assert sum(b - a for a, b in bands) == 200
