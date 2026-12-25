"""The genome-and-tracks JEPA (``kron_dna.jtrack``, DECISIONS D11): the track table read from binned stores, the
track encoder and its fixed-projection control, SIGReg on raw states, SADL's supply term, the step loss, and window
drawing. CPU only: the DNA encoder is any module that gives states per cell, here a small convolution."""
from __future__ import annotations

import math
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from kron_dna import jtrack as J


def fake_store(cells: int, channels: int, bin: int, seed: int, gaps=None, swap=None):
    rng = np.random.default_rng(seed)
    st = types.SimpleNamespace(kind="tracks_binned", bin=bin, ids=[f"c{i}" for i in range(channels)],
                               target=rng.random((cells, channels)).astype(np.float16),
                               swap=np.arange(channels) if swap is None else np.asarray(swap),
                               flip_gain=np.ones(channels, dtype=np.float32), gaps=gaps or [])
    st.covered = lambda at, take: np.array([not bool(((g[:, 0] < at + take) & (g[:, 1] > at)).any())
                                            for g in st.gaps], dtype=bool) if st.gaps else np.ones(channels, bool)
    return st


# ----------------------------------------------------------------------------------------------------------- table

def test_table_pools_fine_stores_and_repeats_coarse_ones():
    fine, coarse = fake_store(64, 3, 32, 0), fake_store(16, 2, 128, 1)
    t = J.TrackTable({"fine": fine, "coarse": coarse}, cell=64)
    assert (t.n, t.channels, t.grid) == (5, [3, 2], 128)
    x, cov = t.read(128, 512)
    assert x.shape == (8, 5) and cov.all()
    f = fine.target.astype(np.float32)
    np.testing.assert_allclose(x[0, :3], f[4:6].mean(0), rtol=1e-6)       # bases 128:192 = fine cells 4 and 5
    np.testing.assert_allclose(x[3, :3], f[10:12].mean(0), rtol=1e-6)
    c = coarse.target.astype(np.float32)
    np.testing.assert_allclose(x[0, 3:], c[1])                            # bases 128:256 = coarse cell 1, twice
    np.testing.assert_allclose(x[1, 3:], c[1])
    np.testing.assert_allclose(x[2, 3:], c[2])


def test_table_refuses_a_window_off_its_grid():
    t = J.TrackTable({"a": fake_store(64, 2, 32, 0), "b": fake_store(16, 2, 128, 1)}, cell=64)
    with pytest.raises(ValueError, match="grid"):
        t.read(64, 512)
    with pytest.raises(ValueError, match="grid"):
        t.read(0, 200)


def test_table_zeroes_and_reports_a_channel_its_source_does_not_cover():
    gaps = [np.zeros((0, 2), dtype=np.int64), np.array([[256, 384]])]
    t = J.TrackTable({"a": fake_store(64, 2, 32, 0, gaps=gaps)}, cell=64)
    x, cov = t.read(0, 512)
    assert cov.tolist() == [True, False] and (x[:, 1] == 0).all() and (x[:, 0] > 0).any()
    x, cov = t.read(512, 512)
    assert cov.all() and (x[:, 1] > 0).any()


def test_table_flip_reverses_rows_and_swaps_strand_partners():
    st = fake_store(64, 2, 64, 0, swap=[1, 0])
    st.flip_gain = np.array([2.0, 0.5], dtype=np.float32)
    t = J.TrackTable({"a": st}, cell=64)
    x, _ = t.read(0, 256)
    y, _ = t.read(0, 256, flip=True)
    np.testing.assert_allclose(y[:, 0], x[::-1, 1] * 2.0, rtol=1e-6)
    np.testing.assert_allclose(y[:, 1], x[::-1, 0] * 0.5, rtol=1e-6)


def fake_dense(bases: int, channels: int, seed: int):
    """A per-base store (kind ``tracks``): bytes that decode to signal, as ``TrackStore``."""
    rng = np.random.default_rng(seed)
    st = types.SimpleNamespace(kind="tracks", ids=[f"d{i}" for i in range(channels)],
                               dense=rng.integers(0, 200, (bases, channels), dtype=np.uint8),
                               scales=np.full(channels, 2.0, dtype=np.float32),
                               nonzero_mean=np.full(channels, 0.5, dtype=np.float32),
                               is_rna=np.zeros(channels, dtype=bool), swap=np.arange(channels))
    st.window = lambda at, take, width, flip=False: (st.dense[at:at + take][::-1] if flip else st.dense[at:at + take])
    return st


def test_table_reads_a_per_base_store_as_cell_means_of_its_targets():
    from kron_dna import xheads as XH
    st = fake_dense(1024, 3, 0)
    t = J.TrackTable({"cow": st}, cell=32)
    assert (t.grid, t.bins, t.n) == (32, [1], 3)
    x, cov = t.read(64, 256)
    assert x.shape == (8, 3) and cov.all()
    want = XH.targets_of(torch.from_numpy(st.dense[64:320].copy()), torch.from_numpy(st.scales),
                         torch.from_numpy(st.nonzero_mean), torch.from_numpy(st.is_rna)).numpy()
    np.testing.assert_allclose(x, want.reshape(8, 32, 3).mean(1), rtol=1e-5)
    y, _ = t.read(64, 256, flip=True)
    np.testing.assert_allclose(y, x[::-1], rtol=1e-5)


def test_a_table_finer_than_the_encoder_is_folded_into_its_cells():
    fine = fake_store(64, 3, 32, 0)
    t = J.TrackTable({"fine": fine}, cell=32)
    x, cov = t.read(0, 512)                                             # 16 table cells of 32 bases
    assert x.shape == (16, 3)
    f = J.fold_cells(torch.from_numpy(x)[None], 2)
    assert f.shape == (1, 8, 6)
    assert torch.equal(f[0, 0, :3], torch.from_numpy(x[0])) and torch.equal(f[0, 0, 3:], torch.from_numpy(x[1]))
    c = J.JTrackConfig(channels=[3], d_z=4, sub=2, track_width=8, track_layers=1)
    h, z = J.TrackEncoder(c)(torch.from_numpy(x)[None], torch.from_numpy(cov)[None])
    assert h.shape == (1, 8, 8) and z.shape == (1, 8, 4)                # one state per encoder cell
    assert J.TrackEncoder(c).inp.in_features == 6
    fixed = J.TrackEncoder(J.JTrackConfig(channels=[3], d_z=4, sub=2, track_kind="fixed"))
    assert fixed.proj.shape == (6, 4)


def test_finest_reads_every_store_at_its_own_resolution():
    """A 8-base store keeps its 8 sub-bins per 64-base cell, a 32-base one its 2, a 128-base one is repeated, and a
    per-base one is averaged down to ``finest``."""
    b8, b32, b128, dense = fake_store(256, 2, 8, 0), fake_store(64, 3, 32, 1), fake_store(16, 1, 128, 2), fake_dense(2048, 2, 3)
    t = J.TrackTable({"a8": b8, "b32": b32, "c128": b128, "d1": dense}, cell=64, finest=8)
    assert t.read_bins == [8, 32, 64, 8] and t.subs == [8, 2, 1, 8]
    assert t.features == [16, 6, 1, 16] and t.n == 39 and t.grid == 128
    x, cov = t.read(128, 256)
    assert x.shape == (4, 39) and cov.all()
    a = b8.target.astype(np.float32)[16:48]                               # bases 128:384 = 32 bins of 8
    np.testing.assert_allclose(x[:, :16], a.reshape(4, 16), rtol=1e-6)    # sub-bin after sub-bin, each both channels
    np.testing.assert_allclose(x[0, 2:4], a[1], rtol=1e-6)
    b = b32.target.astype(np.float32)[4:12]
    np.testing.assert_allclose(x[:, 16:22], b.reshape(4, 6), rtol=1e-6)
    c = b128.target.astype(np.float32)
    np.testing.assert_allclose(x[:, 22], [c[1, 0], c[1, 0], c[2, 0], c[2, 0]], rtol=1e-6)
    # the default is unchanged: one column per channel, at the cell
    plain = J.TrackTable({"a8": b8, "b32": b32}, cell=64)
    assert plain.features == [2, 3] and plain.n == 5
    np.testing.assert_allclose(plain.read(128, 256)[0][:, :2], a.reshape(4, 8, 2).mean(1), rtol=1e-6)
    # single bases kept: 64 columns per channel
    one = J.TrackTable({"d1": dense}, cell=64, finest=1)
    assert one.features == [128] and one.read(0, 128)[0].shape == (2, 128)
    assert J.TrackTable({"a8": b8}, cell=64, finest=3).read_bins == [8]    # no finer than the store itself
    with pytest.raises(ValueError, match="does not nest"):
        J.TrackTable({"d1": dense}, cell=64, finest=3)                      # a per-base store read at 3 bases


def test_finest_marks_every_sub_bin_of_an_uncovered_channel():
    gaps = [np.zeros((0, 2), dtype=np.int64), np.array([[0, 64]])]
    t = J.TrackTable({"a": fake_store(64, 2, 32, 0, gaps=gaps)}, cell=64, finest=32)
    x, cov = t.read(0, 256)
    assert cov.tolist() == [True, False, True, False] and (x[:, [1, 3]] == 0).all() and (x[:, [0, 2]] > 0).any()


def fake_cpg(bases: int, profiles: int, seed: int):
    """A per-CpG methylation store (kind ``cpg_sites``): sorted sites, fractions with gaps."""
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(bases - 1, bases // 40, replace=False)).astype(np.int64)
    values = rng.random((len(pos), profiles)).astype(np.float16)
    values[rng.random(values.shape) < 0.2] = np.nan
    return types.SimpleNamespace(kind="cpg_sites", ids=[f"m{i}" for i in range(profiles)], pos=pos, values=values,
                                 mean=np.full(profiles, 0.7, dtype=np.float32),
                                 std=np.full(profiles, 0.25, dtype=np.float32))


def test_methylation_sites_keep_their_own_base_and_an_unmeasured_site_reads_zero():
    st = fake_cpg(1024, 3, 0)
    t = J.TrackTable({"cpg": st, "b32": fake_store(32, 2, 32, 1)}, cell=64, finest=8)
    assert t.read_bins == [1, 32] and t.features == [3 * 64, 4] and t.signed == [True, False]
    x, cov = t.read(128, 512)
    assert x.shape == (8, 196) and cov.all()
    grid = x[:, :192].reshape(512, 3)                                    # base by base, each all profiles
    inside = (st.pos >= 128) & (st.pos < 640)
    want = np.zeros((512, 3), dtype=np.float32)
    v = st.values[inside].astype(np.float32)
    want[st.pos[inside] - 128] = np.where(np.isnan(v), 0.0, (v - 0.7) / 0.25)
    np.testing.assert_allclose(grid, want, rtol=1e-5, atol=1e-6)
    assert (grid < 0).any() and (grid[np.setdiff1d(np.arange(512), st.pos[inside] - 128)] == 0).all()
    # the other strand: a site's cytosine there is the base after it
    xf, _ = t.read(128, 512, flip=True)
    gf = xf[:, :192].reshape(512, 3)
    keep = st.pos[inside] - 128 <= 510
    np.testing.assert_allclose(gf[510 - (st.pos[inside] - 128)[keep]], want[(st.pos[inside] - 128)[keep]], rtol=1e-5)
    # without ``finest`` the table is at the cell: the mean of the cell's measured sites
    cell = J.TrackTable({"cpg": st}, cell=64).read(128, 512)[0]
    c0 = want[:64]
    measured = (c0 != 0).sum(0)
    np.testing.assert_allclose(cell[0], c0.sum(0) / np.maximum(measured, 1), rtol=1e-5, atol=1e-6)


def test_hide_mask_shows_and_hides_whole_groups():
    by_store = np.repeat(np.arange(4), 5)                                  # 4 assays of 5 columns
    by_cell = np.tile(np.arange(5), 4)                                     # 5 cell types across them
    rng = np.random.default_rng(0)
    seen = {"none": 0, "store": 0, "cell": 0}
    for _ in range(400):
        v = J.hide_mask([by_store, by_cell], rng, dna_only=0.3)
        if not v.any():
            seen["none"] += 1
            continue
        assert not v.all()                                                 # something is always hidden
        whole_store = all(v[by_store == k].all() or not v[by_store == k].any() for k in range(4))
        whole_cell = all(v[by_cell == k].all() or not v[by_cell == k].any() for k in range(5))
        assert whole_store or whole_cell
        seen["store" if whole_store else "cell"] += 1
    assert 80 < seen["none"] < 160 and seen["store"] > 60 and seen["cell"] > 60
    one = np.zeros(6, dtype=np.int64)                                      # one group only: nothing can be shown
    assert not J.hide_mask([one], rng, dna_only=0.0).any()


def test_track_fuse_starts_as_the_dna_encoder_alone_and_sees_only_visible_columns():
    torch.manual_seed(0)
    fuse = J.TrackFuse(10, 16)
    xn, vis = torch.randn(2, 7, 10), torch.tensor([True] * 4 + [False] * 6)
    assert float(fuse(xn, vis).abs().max()) == 0.0                         # zero at the start
    torch.nn.init.normal_(fuse.inp.weight)
    torch.nn.init.normal_(fuse.out.weight)
    a = fuse(xn, vis)
    other = xn.clone()
    other[..., 4:] += 5.0                                                  # the hidden columns change
    torch.testing.assert_close(fuse(other, vis), a)
    assert not torch.allclose(fuse(xn, ~vis), a)                           # another choice of visible columns
    none = fuse(xn, torch.zeros(10, dtype=torch.bool))
    assert float(none.abs().max()) == 0.0                                  # nothing visible: nothing added


def test_the_readout_starts_at_every_column_s_genome_mean_and_the_loss_is_the_targets_variance():
    """The redesign (D15): zero weights, so before it learns anything the head answers 0, which after the running
    statistics is each column's genome mean, and the loss is the scored columns' own variance about it."""
    torch.manual_seed(0)
    rd = J.Readout(6, 16)
    h, xn = torch.randn(2, 9, 16), torch.randn(2, 9, 6)
    assert float(rd(h).detach().abs().max()) == 0.0
    scored = torch.tensor([[True, True, False, False, False, False]] * 2)
    got = J.readout_loss(rd(h), xn, scored)
    torch.testing.assert_close(got, xn[..., :2].pow(2).mean(), rtol=1e-6, atol=1e-7)


def test_the_readout_loss_falls_on_the_scored_columns_alone_and_a_step_that_scores_nothing_costs_nothing():
    """The point of the head: it is never scored on a column the step gave the model as an input. Changing a
    column that is not scored — a shown one, or one the genome does not measure — cannot change the loss."""
    torch.manual_seed(0)
    p, xn = torch.randn(2, 5, 4), torch.randn(2, 5, 4)
    scored = torch.tensor([[False, True, True, False], [False, True, False, False]])
    a = J.readout_loss(p, xn, scored)
    other = xn.clone()
    other[0, :, 0] += 9.0                                                  # a shown column
    other[1, :, 2] -= 7.0                                                  # measured in row 0, not scored in row 1
    torch.testing.assert_close(J.readout_loss(p, other, scored), a)
    assert float(a) > 0
    # averaged per scored scalar, so hiding more columns does not by itself make the loss bigger
    both = torch.ones_like(scored)
    halves = [J.readout_loss(p[:, :, k:k + 2], xn[:, :, k:k + 2], both[:, k:k + 2]) for k in (0, 2)]
    torch.testing.assert_close(J.readout_loss(p, xn, both), sum(halves) / 2, rtol=1e-6, atol=1e-7)
    none = J.readout_loss(p.requires_grad_(), xn, torch.zeros_like(scored))
    assert float(none) == 0.0


def test_a_hidden_measurement_does_not_reach_the_encoder_s_input_but_does_reach_the_readout_s_target():
    """Why the head can be trained on the hidden columns at all (astra checked this on trainer a6eae00): the
    normalisation is per column, so moving a hidden column's values moves only its own mean and variance, which
    scale only its own column, which the fuse layer multiplies by zero. The readout's target moves, the model's
    input does not."""
    torch.manual_seed(0)
    c = J.JTrackConfig(channels=[6], stores=["a"], d_dna=16, d_z=8, track_width=16)
    enc, fuse = J.TrackEncoder(c), J.TrackFuse(6, 16)
    torch.nn.init.normal_(fuse.inp.weight), torch.nn.init.normal_(fuse.out.weight)
    enc.eval()                                      # in training the statistics follow each call; fix them here
    vis = torch.tensor([True] * 3 + [False] * 3)
    x = torch.rand(2, 12, 6) * 4
    other = x.clone()
    other[..., 3:] *= 10.0                                                 # the hidden cell types' measurements
    xn, xn2 = enc.normalised(x), enc.normalised(other)
    torch.testing.assert_close(fuse(xn2, vis), fuse(xn, vis))              # the encoder's input is unchanged
    assert not torch.allclose(xn2[..., 3:], xn[..., 3:])                   # the readout's target is not


def test_scored_columns_are_the_measured_ones_the_step_hid():
    cov = torch.tensor([[True, True, False], [True, False, True]])          # channel 2 unmeasured in window 0
    vis = torch.tensor([True, False, False])                                # channel 0 shown
    got = J.scored_columns(cov, vis)
    assert got.tolist() == [[False, True, False], [False, False, True]]
    assert J.scored_columns(cov, None).tolist() == cov.tolist()             # nothing shown: every measured column
    sub = J.scored_columns(cov, torch.tensor([True, False, False] * 2), sub=2)
    assert sub.shape == (2, 6) and sub.tolist() == [[False, True, False] * 2, [False, False, True] * 2]


def test_the_readout_learns_a_hidden_column_that_the_states_determine():
    torch.manual_seed(0)
    rd = J.Readout(4, 8)
    h = torch.randn(16, 20, 8)
    w = torch.randn(8, 4)
    xn = h @ w
    scored = torch.ones(16, 4, dtype=torch.bool)
    opt = torch.optim.Adam(rd.parameters(), lr=0.05)
    first = last = None
    for step in range(200):
        loss = J.readout_loss(rd(h), xn, scored)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first, last = (float(loss.detach()) if step == 0 else first), float(loss.detach())
    assert last < first * 0.05, f"{first} -> {last}"


def test_calibration_a_window_at_a_time_gives_the_statistics_of_all_windows():
    x = torch.rand(5, 40, 7) * torch.arange(1, 8)
    whole, stream = J.RunningNorm(7), J.RunningNorm(7)
    whole.calibrate(x)
    stream.calibrate_from(x[i:i + 1] for i in range(5))
    torch.testing.assert_close(stream.mean, whole.mean, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(stream.var, whole.var, rtol=1e-4, atol=1e-6)


def test_signed_columns_skip_log1p_and_the_running_statistics():
    c = J.JTrackConfig(channels=[4, 6], stores=["a", "cpg"], signed=[False, True], d_dna=16, d_z=8, track_width=16)
    enc = J.TrackEncoder(c)
    assert enc.signed.tolist() == [False] * 4 + [True] * 6 and "signed" not in enc.state_dict()
    x = torch.rand(2, 12, 10) * 3
    x[..., 4:] = torch.randn(2, 12, 6)
    f = enc.features(x)
    torch.testing.assert_close(f[..., 4:], x[..., 4:])                    # negative values survive
    torch.testing.assert_close(f[..., :4], torch.log1p(x[..., :4]))
    enc.inorm.calibrate(f)
    seen = {}

    def keep_input(module, inputs, output) -> None:                       # a hook that returns a value replaces the output
        seen["x"] = inputs[0].detach()

    enc.inp.register_forward_hook(keep_input)
    enc(x)
    torch.testing.assert_close(seen["x"][..., 4:], x[..., 4:])            # and are not rescaled
    assert not torch.allclose(seen["x"][..., :4], f[..., :4])
    plain = J.TrackEncoder(J.JTrackConfig(channels=[4, 6], stores=["a", "b"], d_dna=16, d_z=8, track_width=16))
    assert not plain.signed.any()


def test_table_refuses_a_store_that_is_not_binned_tracks_or_does_not_nest():
    with pytest.raises(ValueError, match="not a binned track store"):
        J.TrackTable({"a": types.SimpleNamespace(kind="contacts", bin=5000, ids=["x"])})
    with pytest.raises(ValueError, match="nest"):
        J.TrackTable({"a": fake_store(8, 1, 48, 0)}, cell=64)


def sparse_store(values: np.ndarray, bin: int, kind: str = "fraction_binned", swap=None):
    c = values.shape[1]
    return types.SimpleNamespace(kind=kind, bin=bin, ids=[f"c{i}" for i in range(c)], fraction=values.astype(np.float16),
                                 swap=np.arange(c) if swap is None else np.asarray(swap))


def test_a_methylation_cell_reads_standardised_and_an_unknown_cell_reads_zero():
    v = np.full((8, 2), np.nan, dtype=np.float32)
    v[:, 0] = [0.0, 1.0, 0.0, 1.0, np.nan, np.nan, 1.0, np.nan]       # known mean 0.6, spread 0.49
    v[2, 1] = 0.5                                                      # one known value: spread floored
    t = J.TrackTable({"m": sparse_store(v, 64)}, cell=64)
    assert t.signed == [True] and t.n == 2 and t.methyl == [True]
    mean, std = t.stats[0]
    np.testing.assert_allclose(mean, [0.6, 0.5], atol=1e-3)
    np.testing.assert_allclose(std[0], np.std([0, 1, 0, 1, 1]), atol=1e-3)
    assert std[1] == 1.0                                               # a single value says nothing of the spread
    x, cov = t.read(0, 512)
    assert cov.all() and x.shape == (8, 2)
    np.testing.assert_allclose(x[:4, 0], (np.array([0, 1, 0, 1]) - 0.6) / std[0], atol=2e-3)
    assert x[4, 0] == 0 and x[5, 0] == 0 and x[7, 0] == 0              # unknown: neither high nor low
    assert x[2, 1] == 0 and (x[[0, 1, 3], 1] == 0).all()               # its only value is its own mean


def test_sparse_cells_finer_than_the_read_bin_average_over_the_known_ones_alone():
    v = np.array([[1.0], [np.nan], [3.0], [5.0], [np.nan], [np.nan], [np.nan], [-1.0]], dtype=np.float32)
    t = J.TrackTable({"v": sparse_store(v, 32, kind="value_binned")}, cell=64)
    assert t.signed == [True] and t.methyl == [False]      # a value store is signed and is no methylation
    mean, std = t.stats[0]
    x, _ = t.read(0, 256)
    z = (v[:, 0] - mean[0]) / std[0]
    np.testing.assert_allclose(x[:, 0], [z[0], (z[2] + z[3]) / 2, 0.0, z[7]], atol=1e-3)


def test_a_sparse_store_coarser_than_the_cell_is_repeated_and_a_flip_takes_the_partner_channel():
    v = np.array([[1.0, 2.0], [3.0, np.nan]], dtype=np.float32)
    t = J.TrackTable({"v": sparse_store(v, 128, kind="value_binned", swap=[1, 0])}, cell=64)
    (m0, m1), (s0, s1) = t.stats[0]
    x, _ = t.read(0, 256)
    np.testing.assert_allclose(x[:, 0], np.repeat((v[:, 0] - m0) / s0, 2), atol=1e-3)
    f, _ = t.read(0, 256, flip=True)
    np.testing.assert_allclose(f[:, 0], [0, 0, (2.0 - m1) / s1, (2.0 - m1) / s1], atol=1e-3)   # reversed, partner's z
    np.testing.assert_allclose(f[:, 1], np.repeat(((v[:, 0] - m0) / s0)[::-1], 2), atol=1e-3)


def test_labels_read_as_the_share_of_a_cells_bases_and_flip_as_the_store_flips():
    from kron_dna import xheads as XH
    bits = np.zeros(256, dtype=np.uint8)
    bits[0:16] = 1                                                     # plus-strand label on a quarter of cell 0
    bits[192:256] = 2                                                  # minus-strand label on all of cell 3
    st = XH.LabelStore(path=None, ids=["cds_plus", "cds_minus"], labels=bits, swap=np.array([1, 0]),
                       positives=np.array([16, 64]), genome="g")
    t = J.TrackTable({"genes": st}, cell=64)
    assert t.signed == [False] and t.bins == [1]
    x, cov = t.read(0, 256)
    np.testing.assert_allclose(x[:, 0], [0.25, 0, 0, 0])
    np.testing.assert_allclose(x[:, 1], [0, 0, 0, 1])
    f, _ = t.read(0, 256, flip=True)                                   # the other strand: reversed, strands exchanged
    np.testing.assert_allclose(f[:, 0], [1, 0, 0, 0])
    np.testing.assert_allclose(f[:, 1], [0, 0, 0, 0.25])
    fine = J.TrackTable({"genes": st}, cell=64, finest=16)
    y, _ = fine.read(0, 256)
    assert y.shape == (4, 8) and y[0, 0] == 1.0 and y[0, 2] == 0.0     # sub-bin after sub-bin, each all channels


def test_a_per_cpg_store_given_as_cells_is_refused():
    st = sparse_store(np.zeros((4, 1), dtype=np.float32), 1)
    st.pos = np.arange(4)
    with pytest.raises(ValueError, match="CpgSites"):
        J.TrackTable({"cpg": st})


def test_sparse_statistics_are_the_same_at_every_opening_and_survive_a_channel_with_no_value():
    rng = np.random.default_rng(0)
    v = rng.normal(2.0, 3.0, (50_000, 2)).astype(np.float32)
    v[:, 1] = np.nan
    a, b = J.sparse_stats(sparse_store(v, 32)), J.sparse_stats(sparse_store(v, 32))
    np.testing.assert_array_equal(a[0], b[0])
    assert abs(a[0][0] - 2.0) < 0.05 and abs(a[1][0] - 3.0) < 0.05 and (a[0][1], a[1][1]) == (0.0, 1.0)


# --------------------------------------------------------------------------------------------------------- modules

def test_track_encoder_shapes_and_the_fixed_control_has_no_trained_parameter():
    c = J.JTrackConfig(channels=[5, 3], d_z=16, track_width=24, track_layers=2)
    x = torch.rand(2, 32, 8)
    h, z = J.TrackEncoder(c)(x, torch.ones(2, 8, dtype=torch.bool))
    assert h.shape == (2, 32, 24) and z.shape == (2, 32, 16)
    fixed = J.TrackEncoder(J.JTrackConfig(channels=[5, 3], d_z=16, track_kind="fixed"))
    assert not list(fixed.parameters())
    fixed.inorm.calibrate(fixed.features(x))
    h, z = fixed(x)
    assert h is z and z.shape == (2, 32, 16)
    assert abs(float(z.mean())) < 1e-4 and abs(float(z.std()) - 1) < 0.05        # standardised over the batch
    with pytest.raises(ValueError, match="conv, core, kronlstm or fixed"):
        J.TrackEncoder(J.JTrackConfig(channels=[1], track_kind="other"))


def test_core_kind_sends_the_tracks_through_the_dna_encoder_s_core():
    c = J.JTrackConfig(channels=[5, 3], d_dna=12, d_z=4, track_kind="core")
    enc = J.TrackEncoder(c).eval()                       # evaluation: the running statistics stay as they are
    seen = {}

    def core(cells):
        seen["shape"] = tuple(cells.shape)
        return cells * 2.0

    x = torch.rand(2, 16, 8)
    h, z = enc(x, core=core)
    assert seen["shape"] == (2, 16, 12) and h.shape == (2, 16, 12) and z.shape == (2, 16, 4)
    assert torch.allclose(h, enc.inp(enc.inorm(enc.features(x))) * 2.0, atol=1e-6)
    with pytest.raises(ValueError, match="needs the DNA encoder's core"):
        enc(x)
    assert {n.split(".")[0] for n, _ in enc.named_parameters()} == {"inp", "out"}     # no core of its own


def test_the_kronlstm_predictor_reads_along_the_window_and_never_across_rows(monkeypatch):
    """``pred_kind`` "kronlstm": a cell's prediction changes with the DNA states of other cells of its window, in
    both directions, and with nothing in another row; the per-cell predictor reads its own cell alone, and its
    parameter names are the ones a checkpoint written before the option holds."""
    import kron_core.blocks
    from kron_core.testing import CausalMixer

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)      # the CPU stand-in, as the model tests'
    torch.manual_seed(0)
    c = J.JTrackConfig(channels=[3], d_dna=12, d_z=4, pred_kind="kronlstm", pred_width=32, pred_blocks=2,
                       pred_heads=2)
    pred = J.Predictor(c).eval()
    h = torch.randn(2, 10, 12)
    z = pred(h)
    assert z.shape == (2, 10, 4)
    for cell in (2, 7):                                     # one cell of row 0 changed
        h2 = h.clone()
        h2[0, cell] += 1.0
        moved = (pred(h2) - z).abs().amax(-1) > 1e-6        # [rows, cells]
        assert bool(moved[0, :cell].any()) and bool(moved[0, cell + 1:].any())      # read from both sides
        assert not bool(moved[1].any())                                             # the other row: its own segment
    assert {n.split(".")[0] for n, _ in pred.named_parameters()} == {"inp", "blocks", "norm", "out"}
    assert len(pred.blocks) == 2 and pred.blocks[0].mixer_norm.weight.shape == (32,)
    # the per-cell predictor: the same change moves that cell alone, and the default config still builds it
    mlp = J.Predictor(J.JTrackConfig(channels=[3], d_dna=12, d_z=4)).eval()
    assert J.JTrackConfig().pred_kind == "mlp" and {n.split(".")[0] for n, _ in mlp.named_parameters()} == {"net"}
    h2 = h.clone()
    h2[0, 2] += 1.0
    moved = (mlp(h2) - mlp(h)).abs().amax(-1) > 1e-6
    assert moved.sum() == 1 and bool(moved[0, 2])
    # a config saved before the option (no pred_kind among its keys) gives the per-cell predictor
    old = {k: v for k, v in J.JTrackConfig(channels=[3], d_dna=12, d_z=4).to_dict().items()
           if not k.startswith(("pred_kind", "pred_width", "pred_blocks", "pred_heads"))}
    assert J.Predictor(J.JTrackConfig(**old)).state_dict().keys() == mlp.state_dict().keys()
    with pytest.raises(ValueError, match="mlp or kronlstm"):
        J.Predictor(J.JTrackConfig(channels=[3], pred_kind="attention"))


def _mlp_before_the_options(d_dna: int, d_z: int) -> nn.Sequential:
    """The per-cell predictor as the constructor built it before depth and width were options, written out."""
    return nn.Sequential(nn.Linear(d_dna, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, d_z))


def _linears(pred) -> list:
    return [(m.in_features, m.out_features) for m in pred.net if isinstance(m, nn.Linear)]


def _count(module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_the_default_per_cell_predictor_is_the_one_every_run_had():
    """Left at their defaults, ``pred_layers`` and ``pred_hidden`` give the predictor of every run so far: the
    same modules in the same order, so the same draws from the generator, the same weights, the same output and
    the same parameter count (525,440 on the recipe's 384-wide DNA states and 128-wide track states)."""
    c = J.JTrackConfig(channels=[3], d_dna=384, d_z=128)
    assert (c.pred_layers, c.pred_hidden, c.pred_kind) == (2, 512, "mlp")
    torch.manual_seed(7)
    new = J.Predictor(c)
    torch.manual_seed(7)
    old = _mlp_before_the_options(384, 128)
    assert [type(m) for m in new.net] == [type(m) for m in old]
    assert new.net.state_dict().keys() == old.state_dict().keys()
    assert all(torch.equal(v, old.state_dict()[k]) for k, v in new.net.state_dict().items())
    h = torch.randn(2, 5, 384)
    assert torch.equal(new(h), old(h))
    assert _count(new) == _count(old) == 525440
    # the same from a config that names the defaults, as the command line passes them
    torch.manual_seed(7)
    named = J.Predictor(J.JTrackConfig(channels=[3], d_dna=384, d_z=128, pred_layers=2, pred_hidden=512))
    assert all(torch.equal(v, new.state_dict()[k]) for k, v in named.state_dict().items())


def test_depth_and_width_of_the_per_cell_predictor_are_its_layer_shapes_and_no_hidden_layer_is_one_linear_map():
    """``pred_layers`` is the number of hidden layers and ``pred_hidden`` their width; 0 layers is a single
    ``Linear`` from the DNA state to the track state, with no nonlinearity. The counts are those of the default
    recipe's dimensions (d_dna 384, d_z 128), which a run's record gives once per source."""
    def cfg(**kw):
        return J.JTrackConfig(channels=[3], d_dna=384, d_z=128, **kw)

    base = J.Predictor(cfg())
    assert _linears(base) == [(384, 512), (512, 512), (512, 128)] and _count(base) == 525440
    lin = J.Predictor(cfg(pred_layers=0))
    assert len(lin.net) == 1 and isinstance(lin.net[0], nn.Linear) and _linears(lin) == [(384, 128)]
    assert _count(lin) == 384 * 128 + 128 == 49280
    h = torch.randn(2, 5, 384)
    assert torch.allclose(lin(h), h @ lin.net[0].weight.T + lin.net[0].bias, atol=1e-6)
    assert _count(J.Predictor(cfg(pred_layers=0, pred_hidden=1024))) == 49280       # no hidden layer, no width
    deep = J.Predictor(cfg(pred_layers=3))
    assert _linears(deep) == [(384, 512), (512, 512), (512, 512), (512, 128)]
    assert _count(deep) == 525440 + 512 * 512 + 512 == 788096
    assert sum(isinstance(m, nn.GELU) for m in deep.net) == 3
    wide = J.Predictor(cfg(pred_hidden=1024))
    assert _linears(wide) == [(384, 1024), (1024, 1024), (1024, 128)] and _count(wide) == 1575040
    one = J.Predictor(cfg(pred_layers=1, pred_hidden=64))
    assert _linears(one) == [(384, 64), (64, 128)] and one(h).shape == (2, 5, 128)
    with pytest.raises(ValueError, match="pred_layers must be 0 or more"):
        J.Predictor(cfg(pred_layers=-1))
    with pytest.raises(ValueError, match="pred_hidden 1 or more"):
        J.Predictor(cfg(pred_hidden=0))


def test_the_kronlstm_track_encoder_reads_its_whole_window_and_never_another_row(monkeypatch):
    """``track_kind`` "kronlstm": conv's layout with KronLSTM blocks of the encoder's own. A cell's state moves
    with a measurement anywhere in its window, on both sides, and with nothing in another row; an uncovered
    channel is still ignored. (No contrast with conv is asserted: conv's group norm takes its two statistics over
    the whole window, so a far cell moves there too, a little.)"""
    import kron_core.blocks
    from kron_core.testing import CausalMixer

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    torch.manual_seed(0)
    c = J.JTrackConfig(channels=[5, 3], d_z=16, track_kind="kronlstm", track_width=32, track_layers=2, track_heads=2)
    enc = J.TrackEncoder(c).eval()                       # evaluation: the running statistics stay as they are
    x = torch.rand(2, 64, 8)
    h, z = enc(x)
    assert h.shape == (2, 64, 32) and z.shape == (2, 64, 16) and h.dtype == torch.float32
    assert {n.split(".")[0] for n, _ in enc.named_parameters()} == {"inp", "blocks", "out_norm", "out"}
    x2 = x.clone()
    x2[0, 30] += 1.0
    moved = (enc(x2)[1] - z).abs().amax(-1) > 1e-6
    assert bool(moved[0, 0]) and bool(moved[0, 63])      # the window's ends, 30 and 33 cells away
    assert not bool(moved[1].any())
    cov = torch.ones(2, 8, dtype=torch.bool)
    cov[:, 2] = False
    x3 = x.clone()
    x3[:, :, 2] = 9.0
    assert torch.allclose(enc(x, cov)[1], enc(x3, cov)[1], atol=1e-6)


def test_core_states_gives_each_row_its_own_segment():
    seen = {}

    class Model:
        checkpoint_core = False

        def run_core(self, h, cu, checkpoint=False, rows=1, ctx=None):
            seen.update(h=tuple(h.shape), cu=cu.tolist(), rows=rows)
            return h + 1

    out = J.core_states(Model(), torch.zeros(2, 5, 3))
    assert out.shape == (2, 5, 3) and float(out.mean()) == 1.0
    assert seen == dict(h=(1, 10, 3), cu=[0, 5, 10], rows=2)


def test_track_encoder_ignores_what_an_uncovered_channel_holds():
    c = J.JTrackConfig(channels=[4], d_z=8, track_width=16, track_layers=1)
    enc = J.TrackEncoder(c).eval()
    x = torch.rand(1, 16, 4)
    cov = torch.tensor([[True, True, False, True]])
    y = x.clone()
    y[:, :, 2] = 7.0
    assert torch.allclose(enc(x, cov)[1], enc(y, cov)[1], atol=1e-6)
    assert not torch.allclose(enc(x)[1], enc(y)[1], atol=1e-6)


def test_running_norm_uses_the_genome_s_statistics_not_the_window_s():
    n = J.RunningNorm(3)
    g = torch.Generator().manual_seed(0)
    sample = torch.randn(4, 64, 3, generator=g) * torch.tensor([1.0, 5.0, 0.2]) + torch.tensor([0.0, 10.0, -3.0])
    n.calibrate(sample)
    out = n.eval()(sample)
    assert float(out.mean().abs()) < 1e-2 and float(out.std()) == pytest.approx(1.0, rel=2e-2)
    apart = n(torch.full((1, 64, 3), 100.0))                    # a window that sits apart keeps its offset
    assert float(apart.min()) > 10
    n.train()
    before = n.mean.clone()
    n(torch.full((1, 64, 3), 100.0))
    assert float((n.mean - before).abs().min()) > 0.5 and float((n.mean - before).abs().max()) < 1.1   # 1 % of the way


def test_fixed_projection_is_the_same_for_the_same_seed():
    a = J.TrackEncoder(J.JTrackConfig(channels=[6], d_z=4, track_kind="fixed", seed=3))
    b = J.TrackEncoder(J.JTrackConfig(channels=[6], d_z=4, track_kind="fixed", seed=3))
    c = J.TrackEncoder(J.JTrackConfig(channels=[6], d_z=4, track_kind="fixed", seed=4))
    assert torch.equal(a.proj, b.proj) and not torch.equal(a.proj, c.proj)


def test_dna_states_runs_tower_and_core_only_with_one_segment_per_row():
    seen = {}

    class Model(nn.Module):
        context = None
        checkpoint_core = False

        def encode(self, seq, extra):
            return torch.ones(seq.shape[0], 6, seq.shape[1] // 4), []

        def run_core(self, h, cu, checkpoint=False, rows=1, ctx=None):
            seen.update(h=h.shape, cu=cu.tolist(), rows=rows)
            return h * 2

    out = J.dna_states(Model(), torch.zeros(3, 32, dtype=torch.long))
    assert out.shape == (3, 8, 6) and float(out.mean()) == 2.0
    assert seen == dict(h=torch.Size([1, 24, 6]), cu=[0, 8, 16, 24], rows=3)


# ---------------------------------------------------------------------------------------------------------- losses

def test_sigreg_is_small_for_a_standard_normal_and_pays_for_shift_shrink_and_collapse():
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4096, 16, generator=g)
    base = float(J.sigreg(z, generator=g))
    assert base < 2e-3
    assert float(J.sigreg(z + 1.5, generator=g)) > 20 * base
    assert float(J.sigreg(z * 0.1, generator=g)) > 20 * base
    flat = z.clone()
    flat[:, 0] = 0.0                                   # one flat direction
    assert float(J.sigreg(flat, generator=g)) > 2 * base
    assert float(J.sigreg(torch.zeros(64, 16), generator=g)) == pytest.approx(J.sigreg_at_collapse(), rel=1e-5)


def test_sigreg_has_no_gradient_at_collapse_and_the_moment_terms_do():
    """Why the loss carries moment terms: at the point where every state is the same the Epps-Pulley distance is
    flat, so it cannot pull collapsed states apart; relu(1 - std), the mean term and the covariance term can, from
    a point, from a far shared mean and from a single direction."""
    z = torch.zeros(256, 8, requires_grad=True)
    J.sigreg(z, generator=torch.Generator().manual_seed(0)).backward()
    assert float(z.grad.abs().max()) < 1e-7
    g = torch.Generator().manual_seed(0)
    z = (torch.randn(256, 8, generator=g) * 1e-3).requires_grad_(True)
    level, cov = J.moments(z)
    level.backward()
    assert float(level) > 0.98 and float(z.grad.abs().max()) > 1e-4
    healthy = torch.randn(8192, 8, generator=g)
    level, corr = J.moments(healthy * 1.2)
    assert float(level) < 1e-3 and float(corr) < 1e-3
    assert float(J.moments(healthy + 3.0)[0]) == pytest.approx(9.0, rel=0.05)         # a shared mean pays its square
    one = healthy[:, :1].repeat(1, 8)                                                # one direction: correlations of 1
    assert float(J.moments(one)[1]) == pytest.approx(1.0, rel=1e-2)
    # the correlation term has no scale: shrinking the states does not lower it (a covariance term would fall 10^4-fold)
    assert float(J.moments(one * 0.1)[1]) == pytest.approx(float(J.moments(one)[1]), rel=2e-2)
    one = one.clone().requires_grad_(True)
    J.moments(one + 0.05 * healthy)[1].backward()
    assert float(one.grad.abs().max()) > 0
    s = J.standardised(healthy * 7.0 + 3.0)
    assert abs(float(s.mean())) < 1e-5 and float(s.std(0).mean()) == pytest.approx(1.0, rel=1e-3)


def test_unit_scale_brings_a_layer_s_output_to_spread_one():
    lin = nn.Linear(6, 4)
    x = torch.randn(512, 6, generator=torch.Generator().manual_seed(0)) * 0.01
    f = J.unit_scale_(lin, lin(x))
    assert f > 10 and float(lin(x).std(0).mean()) == pytest.approx(1.0, rel=1e-3)


def test_excitation_falls_with_a_shared_mean_and_with_lost_rank():
    g = torch.Generator().manual_seed(1)
    z = torch.randn(2048, 12, generator=g)
    full = float(J.excitation(z))
    assert 0.9 < full <= 1.0
    assert float(J.excitation(z + 10.0)) < 0.2 * full                   # the mean carries the energy
    low = z.clone()
    low[:, 6:] = low[:, :6]                                             # half the directions
    assert float(J.excitation(low)) < 0.75 * full
    assert float(J.excitation(z * 37.0)) == pytest.approx(full, rel=1e-4)   # scale-free


def test_transmission_is_one_for_a_linear_copy_and_low_for_noise():
    g = torch.Generator().manual_seed(2)
    h = torch.randn(4096, 10, generator=g)
    w = torch.randn(10, 6, generator=g)
    assert float(J.transmission(h, h @ w)) > 0.97
    assert float(J.transmission(h, torch.randn(4096, 6, generator=g))) < 0.05


def test_sadl_gap_is_zero_for_a_healthy_encoder_and_opens_when_the_encoder_is_mean_dominated():
    g = torch.Generator().manual_seed(3)
    h = torch.randn(4096, 12, generator=g)
    z = h @ torch.linalg.qr(torch.randn(12, 12, generator=g))[0][:, :8]          # a healthy endpoint of h
    d = J.sigreg(z, generator=g)
    loss, demand, supply = J.sadl_gap(h, z, d)
    assert float(loss) < 1e-6 and float(supply) > float(demand) - 1e-3 and float(demand) > 0.5
    hm = (h * 0.01 + 5.0).requires_grad_(True)                          # sample variation is 0.0004 % of the energy
    loss, demand, supply = J.sadl_gap(hm, z, d)
    assert float(loss) > 1.0 and float(supply) < 0.05 < float(demand)
    loss.backward()
    assert hm.grad is not None and float(hm.grad.abs().sum()) > 0
    zc = torch.zeros(4096, 8)                                           # a collapsed endpoint asks for nothing
    assert float(J.sadl_gap(h, zc, J.sigreg(zc, generator=g))[0]) == 0.0


def test_effective_rank_and_sample_share():
    g = torch.Generator().manual_seed(4)
    z = torch.randn(1024, 8, generator=g)
    assert 7.0 < J.effective_rank(z) <= 8.0
    one = z[:, :1].repeat(1, 8)
    assert J.effective_rank(one) == pytest.approx(1.0, abs=1e-2)
    assert J.sample_share(z) > 0.99 and J.sample_share(z * 0.01 + 5.0) < 1e-4


def _batch(seed: int = 0, n: int = 6, cells: int = 64):
    """(DNA states, their embedding, the prediction, the track encoder's output, the track state)."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, cells, 12, generator=g), torch.randn(n, cells, 8, generator=g),
            torch.randn(n, cells, 8, generator=g), torch.randn(n, cells, 10, generator=g),
            torch.randn(n, cells, 8, generator=g))


def test_loss_parts_add_up_and_the_control_leaves_the_target_alone():
    hd, ed, zp, ht, zt = (a.requires_grad_(True) for a in _batch())
    g = torch.Generator().manual_seed(0)
    total, p = J.jtrack_loss(hd, ed, zp, ht, zt, reg_weight=3.0, sadl_weight=0.5, generator=g, diagnostics=True)
    assert p["total"] == pytest.approx(p["pred"] + 3.0 * (p["reg_dna"] + p["reg_trk"])
                                       + 5.0 * (p["level_dna"] + p["level_trk"]) + 5.0 * (p["cov_dna"] + p["cov_trk"])
                                       + 0.5 * (p["sadl_dna"] + p["sadl_trk"]), rel=1e-5)
    assert p["pred"] == pytest.approx(float((zp - zt).pow(2).mean()), rel=1e-5)
    for k in ("rank_dna", "rank_emb", "rank_pred", "rank_trk", "share_dna", "share_trk", "std_min_emb",
              "std_min_trk", "r2"):
        assert math.isfinite(p[k])
    total.backward()
    assert float(zt.grad.abs().sum()) > 0                               # a learned target is trained
    hd, ed, zp, ht, zt = (a.requires_grad_(True) for a in _batch())
    total, p = J.jtrack_loss(hd, ed, zp, ht, zt, learned_target=False, generator=torch.Generator().manual_seed(0))
    assert "reg_trk" not in p and "sadl_trk" not in p
    total.backward()
    assert zt.grad is None and float(zp.grad.abs().sum()) > 0 and float(ed.grad.abs().sum()) > 0


def test_the_prediction_is_free_only_the_embedding_and_the_track_state_are_regularised():
    """A prediction that sits at the target's mean (nothing predictable) pays the prediction term alone: no term
    pushes it to unit spread. The same flat values as the embedding pay the level term."""
    hd, ed, zp, ht, zt = _batch(3)
    g = lambda: torch.Generator().manual_seed(0)                                # noqa: E731
    flat = torch.zeros_like(zp).requires_grad_(True)
    total, p = J.jtrack_loss(hd, ed, flat, ht, zt, sadl_weight=0.0, generator=g())
    _, q = J.jtrack_loss(hd, ed, zp, ht, zt, sadl_weight=0.0, generator=g())
    assert p["level_dna"] == pytest.approx(q["level_dna"]) and p["reg_dna"] == pytest.approx(q["reg_dna"])
    assert p["pred"] == pytest.approx(float(zt.pow(2).mean()), rel=1e-5) and p["pred"] < q["pred"]
    _, r = J.jtrack_loss(hd, torch.zeros_like(ed), zp, ht, zt, sadl_weight=0.0, generator=g())
    assert r["level_dna"] > 0.9 > q["level_dna"]


def test_corr_prediction_loss_has_no_scale_and_pulls_a_tiny_prediction_as_hard_as_a_large_one():
    hd, ed, zp, ht, zt = _batch(4)
    aligned = zt * 0.5 + 0.5 * zp                                      # correlated with the target
    kw = dict(reg_weight=0.0, sadl_weight=0.0, level_weight=0.0, cov_weight=0.0, pred_loss="corr", mse_weight=0.0)
    _, big = J.jtrack_loss(hd, ed, aligned, ht, zt, **kw)
    _, small = J.jtrack_loss(hd, ed, aligned * 1e-3, ht, zt, **kw)
    assert big["pred"] == pytest.approx(small["pred"], rel=1e-4)
    assert big["pred"] == pytest.approx(1 - float(J.dim_pearson(aligned.reshape(-1, 8), zt.reshape(-1, 8)).mean()),
                                        rel=1e-5)
    _, rand = J.jtrack_loss(hd, ed, zp, ht, zt, **kw)
    assert big["pred"] < 0.5 < rand["pred"]
    with pytest.raises(ValueError, match="mse or corr"):
        J.jtrack_loss(hd, ed, zp, ht, zt, pred_loss="other")
    total, p = J.jtrack_loss(hd, ed, zp, ht, zt, reg_weight=0.0, sadl_weight=0.0, level_weight=0.0, cov_weight=0.0,
                             pred_loss="corr", mse_weight=0.1)
    assert p["pred"] == pytest.approx(rand["pred"] + 0.1 * p["mse"], rel=1e-5)


def test_dna_reg_zero_leaves_the_dna_embedding_alone_and_keeps_the_track_side_and_sadl():
    hd, ed, zp, ht, zt = (a.requires_grad_(True) for a in _batch(5))
    total, p = J.jtrack_loss(hd, ed, zp, ht, zt, dna_reg=0.0, sadl_weight=0.5, generator=torch.Generator().manual_seed(0))
    assert p["total"] == pytest.approx(p["pred"] + p["reg_trk"] + 5.0 * p["level_trk"] + 5.0 * p["cov_trk"]
                                       + 0.5 * (p["sadl_dna"] + p["sadl_trk"]), rel=1e-5)
    total.backward()
    assert ed.grad is None or float(ed.grad.abs().sum()) == 0.0
    assert float(zt.grad.abs().sum()) > 0 and float(zp.grad.abs().sum()) > 0
    assert math.isfinite(p["sadl_dna"]) and 0.0 <= p["demand_dna"] <= 1.0


def test_bank_joins_the_regulariser_only_and_gets_no_gradient():
    """One window's cells all sit at +2 with little spread: alone that pays the mean and the spread terms; with a
    bank of earlier windows at -2 the population is centred and spread, so the level term is lower. The prediction
    term does not see the bank."""
    g = lambda: torch.Generator().manual_seed(0)                                # noqa: E731
    hd, ed, zp, ht, zt = _batch(2, n=2)
    ed, zt = ed * 0.3 + 2.0, zt * 0.3 + 2.0
    bank = (torch.randn(128, 8, generator=g()) * 0.3 - 2.0).requires_grad_(True)
    _, alone = J.jtrack_loss(hd, ed, zp, ht, zt, sadl_weight=0.0, generator=g())
    total, banked = J.jtrack_loss(hd, ed, zp, ht, zt, sadl_weight=0.0, generator=g(), bank_dna=bank, bank_trk=bank)
    assert banked["level_dna"] < alone["level_dna"] and banked["level_trk"] < alone["level_trk"]
    assert banked["pred"] == pytest.approx(alone["pred"], rel=1e-6)
    assert bank.grad is None


def test_stop_target_detaches_the_prediction_term_only():
    hd, ed, zp, ht, zt = (a.requires_grad_(True) for a in _batch(1))
    total, _ = J.jtrack_loss(hd, ed, zp, ht, zt, reg_weight=0.0, sadl_weight=0.0, level_weight=0.0, cov_weight=0.0,
                             stop_target=True)
    total.backward()
    assert zt.grad is None or float(zt.grad.abs().sum()) == 0.0
    assert float(zp.grad.abs().sum()) > 0


def test_training_makes_dna_predict_a_planted_track_signal_without_collapse():
    """The whole loop on the CPU: tracks are a fixed linear function of a per-cell property of the sequence (its
    share of code 1) plus noise; a small conv DNA encoder, the learned track encoder and the predictor are trained
    with the step loss. The prediction comes to explain the target and neither side loses its rank."""
    torch.manual_seed(0)
    cell, cells, n_ch = 8, 32, 12
    mix = torch.randn(2, n_ch).abs()

    def batch(b: int):
        seq = torch.randint(0, 4, (b, cells * cell))
        onehot = torch.nn.functional.one_hot(seq, 4).float()
        prop = onehot.reshape(b, cells, cell, 4).mean(2)[..., :2]                       # two properties per cell
        return seq, (prop @ mix) * 4 + 0.02 * torch.rand(b, cells, n_ch)

    class Dna(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(5, 16)
            self.conv = nn.Conv1d(16, 24, cell, stride=cell)

        def forward(self, seq):
            return self.conv(self.emb(seq).transpose(1, 2)).transpose(1, 2)

    c = J.JTrackConfig(channels=[n_ch], d_dna=24, d_z=2, cell=cell, track_width=16, track_layers=1, pred_hidden=32)
    dna, trk, pred, emb = Dna(), J.TrackEncoder(c), J.Predictor(c), J.Embedding(c)
    trk.inorm.calibrate(trk.features(batch(32)[1]))
    opt = torch.optim.Adam([*dna.parameters(), *trk.parameters(), *pred.parameters(), *emb.parameters()], lr=3e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(400):
        seq, x = batch(8)
        hd = dna(seq)
        ht, zt = trk(x)
        loss, _ = J.jtrack_loss(hd, emb(hd), pred(hd), ht, zt, generator=g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    seq, x = batch(64)
    with torch.no_grad():
        hd = dna(seq)
        ht, zt = trk(x)
        _, p = J.jtrack_loss(hd, emb(hd), pred(hd), ht, zt, generator=g, diagnostics=True)
    assert p["r2"] > 0.6, p
    assert p["rank_trk"] > 1.6 and p["std_min_trk"] > 0.5, p            # both dimensions of the shared space alive
    assert p["rank_emb"] > 1.6 and p["std_min_emb"] > 0.5, p            # and of the DNA embedding


# --------------------------------------------------------------------------------------------------------- windows

def test_training_contigs_and_draws_stay_inside_a_training_contig_on_the_grid():
    contigs = [dict(chrom="chr1", start=1000, end=9000, offset=0), dict(chrom="chr8", start=0, end=50000, offset=8000),
               dict(chrom="chrUn_x", start=0, end=50000, offset=58000), dict(chrom="chr2", start=0, end=600, offset=108000),
               dict(chrom="chrX", start=0, end=20000, offset=108600), dict(chrom="chrM", start=0, end=16000, offset=128600)]
    tc = J.training_contigs(contigs, ("chr8", "chr9"), 1024, 128)
    assert [t[0] for t in tc] == ["chr1", "chrX"]
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(300):
        off = J.draw_window(tc, 1024, 128, rng)
        assert off % 128 == 0
        inside = [(o, o + e - s) for _, s, e, o in tc if o <= off and off + 1024 <= o + e - s]
        assert len(inside) == 1
        seen.add(inside[0][0])
    assert seen == {0, 108600}


def test_checkpoint_round_trip(tmp_path):
    c = J.JTrackConfig(channels=[4], d_dna=6, d_z=3, track_width=8, track_layers=1, pred_hidden=8, stores=["a"])
    dna, trk, pred, emb = nn.Linear(2, 6), J.TrackEncoder(c), J.Predictor(c), J.Embedding(c)
    J.save_checkpoint(tmp_path / "ck.pt", dna_config=dict(d_model=6), jt=c, dna=dna, track=trk, pred=pred, emb=emb,
                      step=7)
    s = torch.load(tmp_path / "ck.pt", weights_only=False)
    assert s["step"] == 7 and s["dna_config"] == dict(d_model=6) and J.JTrackConfig(**s["jt"]) == c
    trk2 = J.TrackEncoder(J.JTrackConfig(**s["jt"]))
    trk2.load_state_dict(s["track"])
    assert not (tmp_path / "ck.pt.tmp").exists()


def test_states_at_cell_averages_a_finer_encoder_and_repeats_a_coarser_one():
    h = torch.arange(8.0).reshape(4, 2)
    assert J.states_at_cell(h, 16, 16) is h
    assert torch.equal(J.states_at_cell(h, 16, 32), torch.tensor([[1.0, 2.0], [5.0, 6.0]]))
    up = J.states_at_cell(h, 64, 16)
    assert up.shape == (16, 2) and torch.equal(up[:4], h[:1].expand(4, 2)) and torch.equal(up[12:], h[3:].expand(4, 2))


def test_within_block_pearson_is_zero_for_a_block_constant_prediction_and_one_for_the_block_s_shape():
    torch.manual_seed(0)
    level = torch.randn(50, 1, 3).expand(50, 4, 3)                # what a 64-base state can say: one value a block
    shape = torch.randn(50, 4, 3)
    t = (level + shape).reshape(200, 3)
    flat = level.reshape(200, 3)
    assert J.within_block_pearson(flat, t, 4).abs().max() < 1e-6          # no residual, score 0
    assert (J.within_block_pearson(t, t, 4) - 1).abs().max() < 1e-5
    r = J.within_block_pearson((2 * level + shape).reshape(200, 3), t, 4)  # a wrong level does not cost it
    assert (r - 1).abs().max() < 1e-5


def test_cpg_readout_fits_each_profile_on_its_measured_sites_and_scores_the_held_out_windows():
    torch.manual_seed(0)
    n_win, per, d = 12, 300, 6
    x = torch.randn(n_win * per, d)
    win = torch.arange(n_win).repeat_interleave(per)
    w = torch.randn(d, 3)
    z = x @ w + 0.1 * torch.randn(n_win * per, 3)
    z[:, 2] = torch.randn(n_win * per)                             # a profile the states say nothing about
    z[torch.rand(n_win * per) < 0.5, 1] = 0                        # half of profile 1 is not measured
    never = torch.zeros(n_win * per, 1)                            # a profile with no measured site
    out = J.cpg_readout(x, torch.cat([z, never], 1), win, n_fit=8)
    assert out["moments"].shape == (4, 4, 6) and out["fitted"].tolist() == [True, True, True, False]
    r = J.pearson_from_moments(out["moments"].sum(0))
    assert r[0] > 0.98 and r[1] > 0.98 and abs(r[2]) < 0.15
    held = win >= 8
    assert out["moments"][..., 5].sum(0)[0] == int(held.sum())                       # every held-out site counted
    assert out["moments"][..., 5].sum(0)[1] == int((held & (z[:, 1] != 0)).sum())    # the measured ones only


def test_pearson_from_moments_is_the_pearson_of_the_pooled_rows():
    torch.manual_seed(1)
    a, b = torch.randn(50).double(), torch.randn(50).double()
    m = torch.stack([a, b, a * a, b * b, a * b, torch.ones_like(a)], -1).reshape(5, 10, 6).sum(1)   # five windows
    want = float(torch.corrcoef(torch.stack([a, b]))[0, 1])
    assert abs(float(J.pearson_from_moments(m.sum(0).numpy())) - want) < 1e-9



def test_grad_norms_measure_each_term_on_the_same_parameters():
    """What a weight does to a shared encoder (astra, 652182472). The size of a loss says nothing about it:
    here the small term has the larger gradient, which is the whole point of measuring instead of reasoning."""
    torch.manual_seed(0)
    shared = nn.Linear(4, 4)
    x = torch.randn(8, 4)
    h = shared(x)
    small = h.sum() * 0.0 + (h * 100.0).pow(2).mean() * 1e-4      # small value, steep in h
    large = (h * 0.0 + 5.0).pow(2).mean()                          # large value, flat in h
    got = J.grad_norms(dict(small=small, large=large), list(shared.parameters()))
    assert float(large.detach()) > float(small.detach())
    assert got["small"] > got["large"] == 0.0


def test_a_term_that_does_not_reach_the_parameters_reports_zero_not_an_error():
    """A readout head starts at zero weights, so at its first step nothing of it reaches the trunk. That is
    an answer worth printing, not a crash."""
    shared = nn.Linear(3, 3)
    other = nn.Linear(3, 3)
    nn.init.zeros_(other.weight), nn.init.zeros_(other.bias)
    x = torch.randn(5, 3)
    got = J.grad_norms(dict(detached=other(x.detach()).pow(2).mean()), list(shared.parameters()))
    assert got["detached"] == 0.0


def test_the_weight_is_the_caller_s_to_apply_and_it_scales_the_norm():
    torch.manual_seed(1)
    shared = nn.Linear(3, 3)
    x = torch.randn(6, 3)
    base = shared(x).pow(2).mean()
    got = J.grad_norms(dict(one=base, ten=10.0 * base), list(shared.parameters()))
    assert abs(got["ten"] - 10.0 * got["one"]) < 1e-5 * max(got["ten"], 1.0)


# ------------------------------------------------------------------------------- genomes without tracks (DNA only)

def test_a_genome_without_tracks_is_split_by_its_own_flags_or_by_the_names_given():
    contigs = [dict(chrom="NC_1", start=0, end=5000, offset=0, held_out=False),
               dict(chrom="NW_2", start=0, end=5000, offset=5000, held_out=True),
               dict(chrom="NW_3", start=0, end=900, offset=10000, held_out=False),     # no room for a window
               dict(chrom="scaf", start=100, end=4100, offset=10900)]                  # no flag: trained on
    train, val = J.split_contigs(contigs, None, 1024, 128)
    assert [c[0] for c in train] == ["NC_1", "scaf"] and [c[0] for c in val] == ["NW_2"]
    assert train[1] == ("scaf", 100, 4100, 10900)
    train, val = J.split_contigs(contigs, ("NC_1",), 1024, 128)                         # names override the flags
    assert [c[0] for c in train] == ["NW_2", "scaf"] and [c[0] for c in val] == ["NC_1"]
    train, val = J.split_contigs(contigs, (), 1024, 128)                                # nothing held out
    assert len(train) == 3 and val == []


def test_a_source_list_needs_a_genome_with_tracks_and_the_masked_base_term_for_one_without():
    J.check_sources(1, 0, 0.0)
    J.check_sources(2, 800, 0.5)
    with pytest.raises(ValueError, match="needs one genome with tracks"):
        J.check_sources(0, 5, 1.0)
    with pytest.raises(ValueError, match="--mlm-weight above 0"):
        J.check_sources(1, 5, 0.0)
    with pytest.raises(ValueError, match="0 or more"):
        J.check_sources(1, 0, -1.0)


class _BaseReader(nn.Module):
    """A stand-in for the DNA model: logits per base from an embedding of the input codes (it sees MASK as code 5)."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(6, 8)
        self.head = nn.Linear(8, 4)
        self.seen = None

    def forward(self, seq):
        self.seen = seq.clone()
        return self.head(self.emb(seq)), None, None


def test_the_masked_base_term_counts_masked_known_bases_alone_and_trains_the_model():
    torch.manual_seed(0)
    m = _BaseReader()
    seq = torch.randint(0, 4, (2, 400))
    seq[0, :50] = 4                                                    # N: never masked, never counted
    g = torch.Generator().manual_seed(1)
    loss, n = J.masked_base_term(m, seq, 0.25, g)
    masked = m.seen == 5
    assert n == int(masked.sum()) and 140 < n < 240                     # a quarter of the 750 known bases
    assert not bool(masked[0, :50].any()) and bool((m.seen[~masked] == seq[~masked]).all())
    assert abs(float(loss) - math.log(4)) < 0.5                        # an untrained reader: about chance
    loss.backward()
    assert m.head.weight.grad is not None and float(m.head.weight.grad.abs().sum()) > 0


def test_a_window_of_unknown_bases_gives_a_zero_loss_that_still_has_a_graph():
    m = _BaseReader()
    loss, n = J.masked_base_term(m, torch.full((1, 64), 4), 0.5)
    assert n == 0 and float(loss) == 0.0
    loss.backward()                                                    # no NaN into the weights
    assert torch.isfinite(m.head.weight.grad).all()


# ----------------------------------------------------------------------------------------------- contact maps' term

def test_the_contact_term_counts_measured_pairs_alone_and_reaches_the_dna_states():
    from kron_dna import contacts as CT
    torch.manual_seed(0)
    head = CT.ContactHead(d_model=16, width=8, reach=4, tracks=2)
    states = torch.randn(2, 12, 16, requires_grad=True)                # 12 bins: 3 contact cells of 4 bins
    cells = torch.arange(3).repeat_interleave(4).expand(2, 12).clone()
    cells[1] = -1                                                      # the second window has no maps
    target = torch.full((2, 3, 4, 2), float("nan"))
    target[0, 0, 0], target[0, 0, 1], target[0, 0, 2], target[0, 1, 1] = 1.0, 2.0, 0.5, 3.0
    loss, parts = J.contact_term(head, states, cells, target)
    assert parts["contact_pairs"] == 8.0 and math.isfinite(float(loss)) and float(loss) > 0
    loss.backward()
    assert float(states.grad[0].abs().sum()) > 0 and float(states.grad[1].abs().sum()) == 0   # no maps: no gradient
    same, _ = J.contact_term(head, states.detach(), cells, torch.where(torch.isnan(target), target, target))
    target2 = target.clone()
    target2[0, 2, 3] = float("nan")                                    # an unmeasured pair stays out whatever it holds
    again, _ = J.contact_term(head, states.detach(), cells, target2)
    assert float(same) == pytest.approx(float(again))


def test_a_batch_with_no_measured_pair_costs_nothing_and_reports_no_correlation():
    from kron_dna import contacts as CT
    head = CT.ContactHead(d_model=16, width=8, reach=4, tracks=2)
    loss, parts = J.contact_term(head, torch.randn(1, 8, 16), torch.zeros(1, 8, dtype=torch.long).fill_(-1),
                                 torch.full((1, 2, 4, 2), float("nan")))
    assert float(loss) == 0.0 and parts["contact_pairs"] == 0.0 and math.isnan(parts["contact_r"])


def test_contact_targets_pad_to_the_longest_window_and_mark_a_window_without_maps():
    a = (np.array([0, 0, 1]), np.ones((2, 4, 1), dtype=np.float32))
    b = (np.array([0, 1, 2]), np.ones((3, 4, 1), dtype=np.float32))
    assert J.pad_contacts([None, None]) is None
    cells, target = J.pad_contacts([a, None, b])
    assert cells.shape == (3, 3) and target.shape == (3, 3, 4, 1)
    assert cells[1].tolist() == [-1, -1, -1] and bool(torch.isnan(target[1]).all()) and bool(torch.isnan(target[0, 2]).all())


# ------------------------------------------------------------------------- short records packed into one window

def test_short_records_fill_a_window_whole_cells_each_in_a_segment_of_its_own():
    rng = np.random.default_rng(0)
    bases = np.concatenate([np.full(1000, 0), np.full(2100, 1), np.full(300, 2)]).astype(np.uint8)
    rows = [(0, 1000, False), (1000, 2100, True), (3100, 300, False)]          # the last is under the least length
    codes, seg = J.pack_records(rows, bases, 4096, 64, rng, least=512)
    assert codes.shape == (4096,) and seg.shape == (64,)
    starts = np.flatnonzero(np.diff(seg)) + 1
    assert (np.diff(np.concatenate([[0], starts * 64, [4096]])) % 64 == 0).all()
    for k in np.unique(seg):
        piece = codes[np.repeat(seg, 64) == k]
        assert len(set(piece.tolist())) == 1                               # one record (or the N tail) per segment
        assert piece[0] != 2                                               # the too-short record is never placed
        assert len(piece) in (960, 2048) or piece[0] == 4 or len(piece) < 2048   # whole cells of the record, or what was left
    assert set(codes.tolist()) <= {0, 1, 4}


def test_a_circular_record_is_read_round_the_circle_and_a_linear_one_is_not():
    bases = np.arange(200, dtype=np.uint8) % 4
    marked = bases.copy()
    marked[:] = 1
    marked[0] = 0                                                          # one marked base at the record's start
    codes, _ = J.pack_records([(0, 200, True)], marked, 128, 64, np.random.default_rng(3), least=64)
    whole = codes[:128]
    assert (whole == 0).sum() <= 1 and set(whole.tolist()) <= {0, 1}       # 128 consecutive bases of the circle
    seen_wrap = False
    for seed in range(40):                                                 # some start past base 72 wraps over the end
        c, _ = J.pack_records([(0, 200, True)], np.arange(200, dtype=np.int64) % 251, 128, 64,
                              np.random.default_rng(seed), least=64)
        seen_wrap |= bool((np.diff(c[:128]) < 0).any())
        lin, _ = J.pack_records([(0, 200, False)], np.arange(200, dtype=np.int64) % 251, 128, 64,
                                np.random.default_rng(seed), least=64)
        assert (np.diff(lin[:128]) == 1).all()                             # a linear record never wraps
    assert seen_wrap


def test_packing_ends_when_no_record_can_be_placed_and_the_rest_is_unknown_bases():
    codes, seg = J.pack_records([(0, 100, False)], np.zeros(100, dtype=np.uint8), 2048, 64, np.random.default_rng(0),
                                least=512)
    assert (codes == 4).all() and (seg == 0).all()
    codes, seg = J.pack_records([], np.zeros(1, dtype=np.uint8), 256, 64, np.random.default_rng(0))
    assert (codes == 4).all()


def test_the_masked_base_term_passes_the_segments_to_the_model():
    class Seg(_BaseReader):
        def forward(self, seq, segments=None):
            self.got = segments
            return super().forward(seq)
    m = Seg()
    seg = torch.zeros(1, 4, dtype=torch.long)
    J.masked_base_term(m, torch.randint(0, 4, (1, 256)), 0.2, segments=seg)
    assert m.got is not None and m.got.shape == (1, 4)
    J.masked_base_term(m, torch.randint(0, 4, (1, 256)), 0.2)
    assert m.got is None


# ------------------------------------------------------------------------------- contacts between two windows

def test_a_partner_window_is_on_the_same_chromosome_apart_from_the_first_and_within_reach():
    contigs = [("chr1", 0, 100_000, 0), ("chr1", 150_000, 400_000, 100_000), ("chr2", 0, 300_000, 350_000)]
    rng = np.random.default_rng(0)
    off = 20_000 // 128 * 128                                          # on chr1's first piece, chromosome base 19,968
    seen = set()
    for _ in range(200):
        b = J.draw_partner(contigs, off, 8192, 128, 120_000, rng)
        assert b is not None and b % 128 == 0
        piece = next(c for c in contigs if c[3] <= b and b + 8192 <= c[3] + c[2] - c[1])
        assert piece[0] == "chr1"                                      # never another chromosome
        pos_b = piece[1] + (b - piece[3])
        assert 8192 <= abs(pos_b - off) <= 120_000                     # no overlap, within reach on the chromosome
        seen.add(piece[1])
    assert seen == {0}                                                 # the second piece starts 150 kb on: out of reach
    far = {next(c for c in contigs if c[3] <= b and b + 8192 <= c[3] + c[2] - c[1])[1]
           for b in (J.draw_partner(contigs, off, 8192, 128, 300_000, rng) for _ in range(200))}
    assert far == {0, 150_000}                                         # with a longer reach both pieces are drawn
    assert J.draw_partner(contigs, 10**9, 8192, 128, 120_000, rng) is None
    assert J.draw_partner([("chr3", 0, 9000, 0)], 0, 8192, 128, 120_000, rng) is None      # no room for a second window


def test_the_pair_term_counts_measured_pairs_and_trains_both_windows():
    from kron_dna import contacts as CT
    torch.manual_seed(0)
    head = CT.ContactPairHead(d_model=16, width=8, reach=6, tracks=2)
    a, b = torch.randn(1, 8, 16, requires_grad=True), torch.randn(1, 8, 16, requires_grad=True)
    cells = torch.arange(2).repeat_interleave(4).unsqueeze(0)
    target = torch.full((1, 2, 2, 2), float("nan"))
    target[0, 0, 0], target[0, 1, 1, 0] = torch.tensor([1.0, 2.0]), 0.5
    sep = torch.tensor([[[3, 4], [2, 9]]])                             # 9 is past the head's reach: clamped, not an error
    loss, parts = J.pair_term(head, a, b, cells, cells, sep, target)
    assert parts["pair_pairs"] == 3.0 and float(loss) > 0 and -1.0 <= parts["pair_r"] <= 1.0
    loss.backward()
    assert float(a.grad.abs().sum()) > 0 and float(b.grad.abs().sum()) > 0
    none, parts = J.pair_term(head, a.detach(), b.detach(), cells, cells, sep, torch.full((1, 2, 2, 2), float("nan")))
    assert float(none) == 0.0 and math.isnan(parts["pair_r"])


def test_pairs_pad_to_the_largest_rectangle_and_a_window_without_a_partner_is_all_unknown():
    one = (np.zeros(64, dtype=np.int64), np.zeros(4, dtype=np.int64), np.ones(4, dtype=np.int64),
           np.ones((1, 2, 3), dtype=np.float32), np.full((1, 2), 5))
    two = (np.ones(64, dtype=np.int64), np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64),
           np.ones((2, 1, 3), dtype=np.float32), np.full((2, 1), 7))
    assert J.pad_pairs([None]) is None
    codes, ca, cb, target, sep = J.pad_pairs([one, None, two])
    assert codes.shape == (3, 64) and target.shape == (3, 2, 2, 3) and sep.shape == (3, 2, 2)
    assert (codes[1] == 4).all() and (ca[1] == -1).all() and bool(torch.isnan(target[1]).all())
    assert bool(torch.isnan(target[0, 1]).all()) and bool(torch.isnan(target[2, :, 1]).all())
    assert sep[0, 0].tolist() == [5, 5] and sep[2, :, 0].tolist() == [7, 7]


def test_a_resume_sees_a_store_that_changed_under_the_same_name(tmp_path):
    """The masked DNase store of 21 Dec 2026: the same 303 channels under the same head name at another path. The
    saved settings of a source cannot tell the two apart; the stores' paths and record hashes can."""
    def store(name, record, text):
        d = tmp_path / name
        d.mkdir()
        (d / record).write_text(text)
        return d

    v2, v3 = store("dnase-rest-v2-bin8", "binned.json", '{"ids": ["a"]}'), store("dnase-rest-v3-bin8", "binned.json", '{"ids": ["a"], "masked": 1}')
    rna, hic, bare = store("rna", "binned.json", "{}"), store("map-5kb", "hic.json", "{}"), tmp_path / "bare"
    bare.mkdir()
    spec = lambda d: [dict(name="human", genome="hg38", stores=[f"dnase303r:{d}", f"rna:{rna}", f"odd:{bare}"],
                           contacts=[str(hic)]), dict(name="pig", genome="pig", stores=[f"liver:{rna}"])]
    was, now = J.store_identities(spec(v2)), J.store_identities(spec(v3))
    assert set(was["human"]) == {"dnase303r", "rna", "odd", "contacts:map-5kb"} and was["human"]["odd"]["record_sha256"] is None
    assert was["human"]["rna"] == was["pig"]["liver"] and len(was["human"]["rna"]["record_sha256"]) == 64
    assert J.store_changes(was, J.store_identities(spec(v2))) == []                   # the same list again
    moved = J.store_changes(was, now)
    assert len(moved) == 1 and moved[0].startswith("human/dnase303r: another path") and "v3-bin8" in moved[0]
    assert J.store_changes(was, now, {"dnase303r"}) == [] and J.store_changes(was, now, {"human/dnase303r"}) == []
    assert J.store_changes(was, now, {"pig/dnase303r"}) == moved                      # named for another source
    (v2 / "binned.json").write_text('{"ids": ["a"], "rebuilt": true}')               # rewritten in place
    assert J.store_changes(was, J.store_identities(spec(v2))) == [f"human/dnase303r: the record at {v2.resolve()} changed"]
    fewer = J.store_identities([dict(name="human", genome="hg38", stores=[f"rna:{rna}", f"new:{rna}"])])
    lines = J.store_changes(was, fewer, {"dnase303r", "new", "odd"})                  # a flag excuses no coming or going
    assert "human/dnase303r: the store is gone" in lines and "human/new: the store is new" in lines
    assert "pig: the source is gone" in lines and "human/contacts:map-5kb: the store is gone" in lines


def _layout(channels, stores):
    return J.JTrackConfig(channels=channels, stores=stores, d_z=4, track_width=8, track_layers=1).to_dict()


def test_a_list_without_shares_gives_every_source_its_own_modules_under_its_own_name():
    specs = [dict(name="human", stores=["a:x"]), dict(name="frog"), dict(name="mouse", stores=["a:y"])]
    mod = J.module_names(specs, {"human": _layout([3], ["a"]), "mouse": _layout([5], ["a"])})
    assert mod == {"human": "human", "mouse": "mouse"}             # the names, the order and so the checkpoint keys
    assert list(mod) == ["human", "mouse"]                         # are what they were before the key existed


def test_sources_that_share_a_name_train_one_track_encoder_and_predictor():
    frame, both = _layout([6], ["frame"]), _layout([14, 6], ["genes", "frame"])
    specs = [dict(name="human", stores=["a:x"]),
             dict(name="fly", stores=["frame:p"], shares="annotated-frame"),
             dict(name="frog", stores=["genes:q", "frame:r"], shares="annotated-genes-frame"),
             dict(name="eel"),
             dict(name="bee", stores=["frame:s"], shares="annotated-frame")]
    mod = J.module_names(specs, dict(human=_layout([3], ["a"]), fly=frame, frog=both, bee=frame))
    assert mod == dict(human="human", fly="annotated-frame", frog="annotated-genes-frame", bee="annotated-frame")
    keys = list(dict.fromkeys(mod.values()))
    assert keys == ["human", "annotated-frame", "annotated-genes-frame"]


@pytest.mark.parametrize("specs, configs, words", [
    ([dict(name="fly", shares="ann"), dict(name="bee", shares="ann")],
     dict(fly=_layout([6], ["frame"]), bee=_layout([14, 6], ["genes", "frame"])), "one track encoder reads one layout"),
    ([dict(name="fly", shares="bee"), dict(name="bee")], dict(fly=_layout([6], ["frame"]), bee=_layout([6], ["frame"])),
     "is the name of a source"),
    ([dict(name="fly", shares="human"), dict(name="human")], dict(fly=_layout([6], ["frame"])),
     "is the name of a source"),
    ([dict(name="eel", shares="ann")], {}, "has no track store"),
    ([dict(name="fly", shares="ann.frame")], dict(fly=_layout([6], ["frame"])), "holds a dot"),
])
def test_a_share_that_cannot_work_is_refused(specs, configs, words):
    with pytest.raises(ValueError, match=words):
        J.module_names(specs, configs)


def test_a_shared_track_encoder_reads_a_source_as_a_module_of_its_own_with_the_same_weights():
    """The control of a run with shared modules is a run without them: sharing must change who trains a module and
    nothing in what the module computes. The shared modules are built as the trainer builds them (one per name, from
    the first member's settings), given the weights of a source's own modules, and read both members' windows."""
    cfg = J.JTrackConfig(channels=[6], stores=["frame"], d_z=4, d_dna=16, track_width=8, track_layers=1)
    specs = [dict(name="fly", stores=["frame:p"], shares="annotated-frame"),
             dict(name="bee", stores=["frame:s"], shares="annotated-frame")]
    mod = J.module_names(specs, {"fly": cfg.to_dict(), "bee": cfg.to_dict()})
    members = {k: [n for n in mod if mod[n] == k] for k in dict.fromkeys(mod.values())}
    torch.manual_seed(0)
    own_trk, own_pred = J.TrackEncoder(cfg).eval(), J.Predictor(cfg).eval()
    trk = nn.ModuleDict({k: J.TrackEncoder(J.JTrackConfig(**cfg.to_dict())) for k in members}).eval()
    pred = nn.ModuleDict({k: J.Predictor(J.JTrackConfig(**cfg.to_dict())) for k in members}).eval()
    assert list(trk) == ["annotated-frame"] and len(list(trk.parameters())) == len(list(own_trk.parameters()))
    trk["annotated-frame"].load_state_dict(own_trk.state_dict())
    pred["annotated-frame"].load_state_dict(own_pred.state_dict())
    g = torch.Generator().manual_seed(1)
    for n in ("fly", "bee"):
        x, cov = torch.rand(2, 12, 6, generator=g), torch.ones(2, 6, dtype=torch.bool)
        hd = torch.randn(2, 12, 16, generator=g)
        with torch.no_grad():
            h0, z0 = own_trk(x, cov)
            h1, z1 = trk[mod[n]](x, cov)
            assert torch.equal(h0, h1) and torch.equal(z0, z1)
            assert torch.equal(own_pred(hd), pred[mod[n]](hd))


def test_spread_takes_evenly_spaced_items_in_order():
    assert J.spread(list(range(10)), 4) == [0, 2, 5, 7]
    assert J.spread([1, 2, 3], 8) == [1, 2, 3] and J.spread([], 4) == []


def test_windows_are_kept_in_proportion_to_the_focus_map():
    """A map with exons in the second half of a toy genome: the window's score is its share of marked cells, and
    of many candidates the dense ones are kept far more often; a floor lets empty windows through."""
    focus = np.zeros((100, 3), dtype=np.uint8)
    focus[50:, 1] = 255
    focus[50:75, 2] = 128
    cols = J.focus_columns(dict(columns=["a", "label:exon", "c"]), ["label:exon"])
    assert cols == [1]
    with pytest.raises(ValueError, match="no column"):
        J.focus_columns(dict(columns=["a"]), ["label:exon"])
    assert J.window_focus(focus, cols, 0, 128 * 10, 128) == 0.0
    assert J.window_focus(focus, cols, 128 * 45, 128 * 10, 128) == pytest.approx(0.5)
    assert J.window_focus(focus, [1, 2], 128 * 50, 128 * 10, 128) == pytest.approx(1.0)      # the largest column
    rng = np.random.default_rng(0)
    picks = [J.pick_by_focus([0.0, 0.1, 0.4], rng) for _ in range(4000)]
    assert picks.count(0) == 0 and 3.2 < picks.count(2) / picks.count(1) < 4.8
    assert J.pick_by_focus([0.0, 0.0], rng) == 0
    with_floor = [J.pick_by_focus([0.0, 0.4], rng, floor=0.1) for _ in range(4000)]
    assert 0.15 < with_floor.count(0) / 4000 < 0.25                                           # 0.1 of 0.6
