"""The strain direction test's arithmetic: a model that predicts each strain's own difference scores above the
control of other strains' differences; one that predicts nothing strain-specific does not."""
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

spec = importlib.util.spec_from_file_location("sd", Path(__file__).parents[1] / "scripts/kron_dna/strain_direction.py")
SD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SD)


def world(seed=0, n=24, cells=64):
    rng = np.random.default_rng(seed)
    ref = rng.uniform(1.0, 3.0, size=(n, cells)).astype(np.float32)
    shared = rng.normal(0, 0.3, size=(n, cells)).astype(np.float32)         # what every strain differs by alike
    own = {g: rng.normal(0, 0.6, size=(n, cells)).astype(np.float32) for g in ("a", "b", "c")}
    meas = {"ref": ref} | {g: ref + shared + own[g] for g in own}
    return ref, shared, own, meas


def test_a_model_that_knows_the_strain_is_above_control():
    ref, shared, own, meas = world()
    pred = {"ref": ref, "a": ref + own["a"], "b": ref + own["b"]}
    rows = {r["strain"]: r for r in SD.direction_scores(pred, meas, "ref", n_boot=200)}
    for g in ("a", "b"):
        assert rows[g]["pearson_matched"] > 0.8
        assert abs(rows[g]["pearson_other_strains"]) < 0.15
        assert rows[g]["ci_low"] > 0.5
        assert rows[g]["sign_right"] > 0.9


def test_a_model_that_only_knows_the_shared_part_is_not():
    ref, shared, own, meas = world(1)
    pred = {"ref": ref, "a": ref + shared, "b": ref + shared}
    rows = {r["strain"]: r for r in SD.direction_scores(pred, meas, "ref", n_boot=200)}
    for g in ("a", "b"):
        assert rows[g]["pearson_matched"] > 0.3                      # it does correlate with the measured difference
        assert rows[g]["ci_low"] < 0 < rows[g]["ci_high"] or abs(rows[g]["matched_minus_control"]) < 0.05


def test_cells_that_are_silent_in_both_do_not_count():
    ref, shared, own, meas = world(2)
    meas = {g: np.where(np.arange(64) < 32, 0.0, v).astype(np.float32) for g, v in meas.items()}
    pred = {"ref": ref, "a": ref + own["a"]}
    row = SD.direction_scores(pred, meas, "ref", n_boot=0)[0]
    assert row["active_cells"] == 24 * 32


def test_windows_are_on_the_grid_held_out_and_disjoint():
    contigs = pl.DataFrame(dict(chrom=["c1", "c2"], start=[100, 0], end=[100 + 5 * SD.WIN + 77, 3 * SD.WIN],
                                offset=[0, 5 * SD.WIN + 77]))
    total = 8 * SD.WIN + 77
    split = np.ones(total, dtype=np.uint8)
    split[SD.WIN:4 * SD.WIN] = 4
    split[5 * SD.WIN + 77:] = 4
    ref = np.ones(total // SD.BIN + 1, dtype=np.float32)
    win = SD.draw_windows(contigs, split, ref, n=4, seed=0, held_code=4, active=0.4, min_active=8)
    assert win.height == 4 and win["bases_offset"].n_unique() == 4
    for r in win.iter_rows(named=True):
        assert r["bases_offset"] % SD.BIN == 0
        assert (split[r["bases_offset"]:r["bases_offset"] + SD.WIN] == 4).all()
    silent = SD.draw_windows(contigs, split, ref * 0, n=4, seed=0, held_code=4, active=0.4, min_active=8, tries=2000)
    assert silent.height == 0


def test_a_finer_head_is_pooled_to_the_store_cells_in_linear_signal():
    sig = np.log1p(np.array([0.0, 2.0, 4.0, 6.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32))
    assert np.array_equal(SD.to_cells(sig, 8), sig)                    # one value per cell: as it is
    got = SD.to_cells(sig, 2)
    assert np.allclose(got, np.log1p([3.0, 1.0]), atol=1e-6)           # the mean of the signal, not of its log
    import pytest
    with pytest.raises(ValueError, match="do not divide"):
        SD.to_cells(sig, 3)


def test_the_chunked_read_of_a_window_equals_the_whole_pass(monkeypatch):
    """--chunk (for a megabase window on an 11 GB card) must give the head outputs of one forward pass."""
    import torch

    import kron_core.blocks
    from kron_core.testing import CausalMixer
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    from test_kron_dna_split import small
    m = small("v2", xheads=[["dnase", 3], ["genes", 14]], xhead_kind="kron", xhead_bin=4, xhead_width=64).eval()
    L, span = 2048, (512, 1024)
    seq = torch.randint(0, 5, (L,), generator=torch.Generator().manual_seed(0))
    ctx = torch.zeros(1, dtype=torch.long)
    with torch.no_grad():
        whole = SD.head_on_window(m, seq, ctx, span, "dnase", 2)
        assert m.x_span != span                                        # the whole pass puts the model's span back
        chunked = SD.head_on_window(m, seq, ctx, span, "dnase", 2, chunk=256)
    assert whole.shape == chunked.shape and whole.ndim == 1
    assert torch.allclose(chunked, whole, rtol=1e-5, atol=1e-4), float((chunked - whole).abs().max())
