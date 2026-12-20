"""heldout_windows.py: every base of a window is held out, windows start on the layout's grid and never overlap."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "heldout_windows", Path(__file__).parents[1] / "scripts" / "kron_dna" / "heldout_windows.py")
hw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hw)


def test_runs_are_the_maximal_stretches():
    held = np.array([0, 1, 1, 0, 0, 1, 1, 1], dtype=bool)
    assert hw.held_runs(held).tolist() == [[1, 3], [5, 8]]
    assert hw.held_runs(np.zeros(4, dtype=bool)).tolist() == [] and hw.held_runs(np.ones(3, dtype=bool)).tolist() == [[0, 3]]


def test_windows_are_wholly_held_out_on_the_grid_inside_one_stretch_and_do_not_overlap():
    # two sequences: chrA placed at global 0..100 (its own coordinates 10..110), chrB at global 100..160 (0..60)
    contigs = [("chrA", 10, 110, 0), ("chrB", 0, 60, 100)]
    split = np.ones(160, dtype=np.uint8)
    split[3:47] = 4               # a run in chrA: global 3..47, tiles of 16 on a grid of 8 start at 8, 24 (40 + 16 > 47)
    split[90:124] = 4             # held out across the two sequences: 90..100 too short in chrA, 100..124 in chrB -> 104
    split[130:146] = 4            # exactly one window long, but off the grid: 136 + 16 > 146, none
    cands = hw.tiles(contigs, split, window=16, grid=8)
    assert cands == [("chrA", 18, 8), ("chrA", 34, 24), ("chrB", 4, 104)]
    for _, _, g in cands:
        assert g % 8 == 0 and (split[g:g + 16] == 4).all()
    bases = np.zeros(160, dtype=np.uint8)
    bases[24:40] = 4                                                    # the second candidate is all N
    bases[104:108] = [1, 2, 1, 2]
    got = hw.draw(cands, bases, 16, n=5, seed=0, max_n=0.05)
    assert [(r["sequence"], r["start"], r["end"], r["global_start"]) for r in got] == [("chrA", 18, 34, 8), ("chrB", 4, 20, 104)]
    assert got[1]["gc"] == 0.25 and got[0]["n_share"] == 0.0
    # the draw depends on the seed alone, and a smaller n is a subset in the same places
    many = [("c", 16 * k, 16 * k) for k in range(40)]
    b = np.zeros(640, dtype=np.uint8)
    a1, a2 = hw.draw(many, b, 16, 10, 3, 0.0), hw.draw(many, b, 16, 10, 3, 0.0)
    assert a1 == a2 and len({r["global_start"] for r in a1}) == 10
    assert hw.draw(many, b, 16, 10, 4, 0.0) != a1
    assert [r["global_start"] for r in a1] == sorted(r["global_start"] for r in a1)
