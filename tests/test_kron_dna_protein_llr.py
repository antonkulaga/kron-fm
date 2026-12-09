"""protein_llr: long proteins are read in half-overlapping windows, each residue from the nearest window centre."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "protein_llr", Path(__file__).parents[1] / "scripts" / "kron_dna" / "protein_llr.py")
PL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PL)


def test_windows_cover_the_protein_and_each_residue_has_one_owner():
    assert PL.windows(7, 10) == [(0, 7)] and PL.windows(10, 10) == [(0, 10)]
    for length in (11, 25, 26, 99):
        wins = PL.windows(length, 10)
        assert wins[0][0] == 0 and wins[-1][1] == length and all(hi - lo == 10 for lo, hi in wins)
        assert all(b[0] - a[0] <= 5 for a, b in zip(wins, wins[1:]))             # at least half overlap
        own = PL.owner(length, wins)
        assert all(wins[k][0] <= i < wins[k][1] for i, k in enumerate(own)) and (np.diff(own) >= 0).all()
        parts = [np.stack([np.arange(lo, hi), np.full(hi - lo, k)], 1).astype(np.float32) for k, (lo, hi) in enumerate(wins)]
        got = PL.assemble(length, wins, parts)
        assert np.array_equal(got[:, 0], np.arange(length)) and np.array_equal(got[:, 1], own)
        # away from the protein's ends no residue is read from a window's outer quarter
        inner = [i for i, k in enumerate(own) if 0 < k < len(wins) - 1]
        assert all(2 <= i - wins[own[i]][0] <= 7 for i in inner)
