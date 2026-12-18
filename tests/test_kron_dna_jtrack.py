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


def test_table_refuses_a_store_that_is_not_binned_tracks_or_does_not_nest():
    with pytest.raises(ValueError, match="not a binned track store"):
        J.TrackTable({"a": types.SimpleNamespace(kind="binary", bin=1, ids=["x"])})
    with pytest.raises(ValueError, match="nest"):
        J.TrackTable({"a": fake_store(8, 1, 48, 0)}, cell=64)


# --------------------------------------------------------------------------------------------------------- modules

def test_track_encoder_shapes_and_the_fixed_control_has_no_trained_parameter():
    c = J.JTrackConfig(channels=[5, 3], d_z=16, track_width=24, track_layers=2)
    x = torch.rand(2, 32, 8)
    h, z = J.TrackEncoder(c)(x, torch.ones(2, 8, dtype=torch.bool))
    assert h.shape == (2, 32, 24) and z.shape == (2, 32, 16)
    fixed = J.TrackEncoder(J.JTrackConfig(channels=[5, 3], d_z=16, track_kind="fixed"))
    assert not list(fixed.parameters())
    h, z = fixed(x)
    assert h is z and z.shape == (2, 32, 16)
    assert abs(float(z.mean())) < 1e-4 and abs(float(z.std()) - 1) < 0.05        # standardised over the batch
    with pytest.raises(ValueError, match="conv or fixed"):
        J.TrackEncoder(J.JTrackConfig(channels=[1], track_kind="other"))


def test_track_encoder_ignores_what_an_uncovered_channel_holds():
    c = J.JTrackConfig(channels=[4], d_z=8, track_width=16, track_layers=1)
    enc = J.TrackEncoder(c).eval()
    x = torch.rand(1, 16, 4)
    cov = torch.tensor([[True, True, False, True]])
    y = x.clone()
    y[:, :, 2] = 7.0
    assert torch.allclose(enc(x, cov)[1], enc(y, cov)[1], atol=1e-6)
    assert not torch.allclose(enc(x)[1], enc(y)[1], atol=1e-6)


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
    level, cov = J.moments(healthy * 1.2)
    assert float(level) < 1e-3 and float(cov) < 1e-2
    assert float(J.moments(healthy + 3.0)[0]) == pytest.approx(9.0, rel=0.05)         # a shared mean pays its square
    one = healthy[:, :1].repeat(1, 8)                                                # one direction: covariances
    assert float(J.moments(one)[1]) > 5.0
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
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, cells, 12, generator=g), torch.randn(n, cells, 8, generator=g),
            torch.randn(n, cells, 10, generator=g), torch.randn(n, cells, 8, generator=g))


def test_loss_parts_add_up_and_the_control_leaves_the_target_alone():
    hd, zp, ht, zt = (a.requires_grad_(True) for a in _batch())
    g = torch.Generator().manual_seed(0)
    total, p = J.jtrack_loss(hd, zp, ht, zt, reg_weight=3.0, sadl_weight=0.5, generator=g, diagnostics=True)
    assert p["total"] == pytest.approx(p["pred"] + 3.0 * (p["reg_pred"] + p["reg_trk"])
                                       + 5.0 * (p["level_pred"] + p["level_trk"]) + p["cov_pred"] + p["cov_trk"]
                                       + 0.5 * (p["sadl_dna"] + p["sadl_trk"]), rel=1e-5)
    assert p["pred"] == pytest.approx(float((zp - zt).pow(2).mean()), rel=1e-5)
    for k in ("rank_dna", "rank_pred", "rank_trk", "share_dna", "share_trk", "std_min_pred", "std_min_trk", "r2"):
        assert math.isfinite(p[k])
    total.backward()
    assert float(zt.grad.abs().sum()) > 0                               # a learned target is trained
    hd, zp, ht, zt = (a.requires_grad_(True) for a in _batch())
    total, p = J.jtrack_loss(hd, zp, ht, zt, learned_target=False, generator=torch.Generator().manual_seed(0))
    assert "reg_trk" not in p and "sadl_trk" not in p
    total.backward()
    assert zt.grad is None and float(zp.grad.abs().sum()) > 0


def test_bank_joins_the_regulariser_only_and_gets_no_gradient():
    """One window's cells all sit at +2 with little spread: alone that pays the mean and the spread terms; with a
    bank of earlier windows at -2 the population is centred and spread, so the level term is lower. The prediction
    term does not see the bank."""
    g = lambda: torch.Generator().manual_seed(0)                                # noqa: E731
    hd, zp, ht, zt = _batch(2, n=2)
    zp, zt = zp * 0.3 + 2.0, zt * 0.3 + 2.0
    bank = (torch.randn(128, 8, generator=g()) * 0.3 - 2.0).requires_grad_(True)
    _, alone = J.jtrack_loss(hd, zp, ht, zt, sadl_weight=0.0, generator=g())
    total, banked = J.jtrack_loss(hd, zp, ht, zt, sadl_weight=0.0, generator=g(), bank_pred=bank, bank_trk=bank)
    assert banked["level_pred"] < alone["level_pred"] and banked["level_trk"] < alone["level_trk"]
    assert banked["pred"] == pytest.approx(alone["pred"], rel=1e-6)
    assert bank.grad is None


def test_stop_target_detaches_the_prediction_term_only():
    hd, zp, ht, zt = (a.requires_grad_(True) for a in _batch(1))
    total, _ = J.jtrack_loss(hd, zp, ht, zt, reg_weight=0.0, sadl_weight=0.0, level_weight=0.0, cov_weight=0.0, stop_target=True)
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
    dna, trk, pred = Dna(), J.TrackEncoder(c), J.Predictor(c)
    opt = torch.optim.Adam([*dna.parameters(), *trk.parameters(), *pred.parameters()], lr=3e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(400):
        seq, x = batch(8)
        hd = dna(seq)
        ht, zt = trk(x)
        loss, _ = J.jtrack_loss(hd, pred(hd), ht, zt, generator=g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    seq, x = batch(64)
    with torch.no_grad():
        hd = dna(seq)
        ht, zt = trk(x)
        _, p = J.jtrack_loss(hd, pred(hd), ht, zt, generator=g, diagnostics=True)
    assert p["r2"] > 0.6, p
    assert p["rank_trk"] > 1.6 and p["std_min_trk"] > 0.5, p            # both dimensions of the shared space alive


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
    dna, trk, pred = nn.Linear(2, 6), J.TrackEncoder(c), J.Predictor(c)
    J.save_checkpoint(tmp_path / "ck.pt", dna_config=dict(d_model=6), jt=c, dna=dna, track=trk, pred=pred, step=7)
    s = torch.load(tmp_path / "ck.pt", weights_only=False)
    assert s["step"] == 7 and s["dna_config"] == dict(d_model=6) and J.JTrackConfig(**s["jt"]) == c
    trk2 = J.TrackEncoder(J.JTrackConfig(**s["jt"]))
    trk2.load_state_dict(s["track"])
    assert not (tmp_path / "ck.pt.tmp").exists()
