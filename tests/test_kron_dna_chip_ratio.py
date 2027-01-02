"""chip_ratio.py: ChIP over a smoothed control."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "chip_ratio", Path(__file__).parents[1] / "scripts" / "kron_dna" / "reads_t2t" / "chip_ratio.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)


def test_background_is_never_below_the_control_its_neighbourhood_or_the_genome():
    c = np.array([0, 0, 0, 9, 0, 0, 0, 0], dtype=np.float32)
    assert cr.moving_mean(c, 3).tolist() == pytest.approx([0, 0, 3, 3, 3, 0, 0, 0])
    bg = cr.background(c, 0.5, (3,))
    assert bg.tolist() == pytest.approx([0.5, 0.5, 3, 9, 3, 0.5, 0.5, 0.5])


def test_a_hole_in_the_control_no_longer_makes_a_peak():
    """Coverage of 200-base fragments at 8-base bins (so neighbours share reads), no enrichment but one peak: the
    plain ratio mirrors the control, the smoothed one much less (the control itself stays in the background, so a
    bin where the control is high still reads lower), and the peak stays."""
    rng = np.random.default_rng(0)
    box = np.ones(25) / 25

    def coverage():
        return np.convolve(rng.poisson(4.0, 6000).astype(np.float64), box, mode="same").astype(np.float32) * 25 / 6
    control, chip = coverage(), coverage()
    chip[3000:3010] += 80
    plain = (chip + 1) / (control + 1)
    smooth = cr.smoothed_ratio(chip, control, 1.0, 1.0, float(control.mean()), (125, 1250))
    quiet = np.r_[100:2900, 3100:5900]
    r_plain = np.corrcoef(plain[quiet], control[quiet])[0, 1]
    r_smooth = np.corrcoef(smooth[quiet], control[quiet])[0, 1]
    assert r_plain < -0.4 and abs(r_smooth) < abs(r_plain) * 0.75
    assert smooth[quiet].max() < plain[quiet].max() and smooth[3000:3010].min() > 4


def test_the_larger_library_is_scaled_down():
    assert cr.scales(10.0, 40.0) == (1.0, 0.25) and cr.scales(40.0, 10.0) == (0.25, 1.0)


def test_files_round_trip_with_a_short_last_bin(tmp_path):
    bw = pytest.importorskip("pyBigWig")
    sizes = [("chrA", 100), ("chrB", 21)]
    vals = {"chip": {"chrA": np.r_[np.zeros(40), np.full(16, 20.0), np.zeros(44)], "chrB": np.full(21, 2.0)},
            "ctl": {"chrA": np.full(100, 4.0), "chrB": np.full(21, 4.0)}}
    for name, per in vals.items():
        f = bw.open(str(tmp_path / f"{name}.bigWig"), "w")
        f.addHeader(sizes)
        for ch, n in sizes:
            f.addEntries(ch, 0, values=per[ch].astype(float).tolist(), span=1, step=1)
        f.close()
    cr.main(tmp_path / "chip.bigWig", tmp_path / "ctl.bigWig", tmp_path / "out.bigWig", bin=8, windows="16,32")
    o = bw.open(str(tmp_path / "out.bigWig"))
    a = np.asarray(o.values("chrA", 0, 100, numpy=True))
    b = np.asarray(o.values("chrB", 0, 21, numpy=True))
    # libraries: chip sums 362, control 484 -> the control is scaled by 362 / 484
    k = 4.0 * 362 / 484
    assert a[40:56] == pytest.approx(np.full(16, 21 / (k + 1)), rel=1e-5)
    assert a[:40] == pytest.approx(np.full(40, 1 / (k + 1)), rel=1e-5)
    assert b == pytest.approx(np.full(21, 3 / (k + 1)), rel=1e-5) and not np.isnan(a).any()


def test_without_a_pseudocount_an_empty_bin_is_zero_and_with_one_it_never_is():
    chip = np.array([0, 0, 8, 0], dtype=np.float32)
    control = np.array([2, 0, 2, 2], dtype=np.float32)
    fe = cr.smoothed_ratio(chip, control, 1.0, 1.0, control_mean=1.5, widths=(1,), pseudo=0.0)
    assert fe.tolist() == [0.0, 0.0, 4.0, 0.0]                   # the hole in the control is floored at the genome mean
    old = cr.smoothed_ratio(chip, control, 1.0, 1.0, control_mean=1.5, widths=(1,), pseudo=1.0)
    assert (old > 0).all() and old[0] == pytest.approx(1 / 3)


def test_no_pseudocount_and_an_empty_control_is_refused():
    with pytest.raises(ValueError):
        cr.smoothed_ratio(np.ones(3, dtype=np.float32), np.zeros(3, dtype=np.float32), 1.0, 1.0, 0.0, (1,), pseudo=0.0)
