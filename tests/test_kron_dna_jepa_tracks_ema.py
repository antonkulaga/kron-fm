"""``jepa_tracks.py train --target-ema DECAY``: the prediction's target from an averaged copy of each track encoder
(:func:`kron_dna.jtrack.averaged_copy`, :func:`kron_dna.jtrack.average_into_`, ``jtrack_loss(z_target=...)``). CPU."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from kron_dna import jtrack as J


def _batch(seed: int = 0, n: int = 6, cells: int = 64):
    """(DNA states, their embedding, the prediction, the track encoder's output, the track state)."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, cells, 12, generator=g), torch.randn(n, cells, 8, generator=g),
            torch.randn(n, cells, 8, generator=g), torch.randn(n, cells, 10, generator=g),
            torch.randn(n, cells, 8, generator=g))

def _ema_encoder(kind: str = "conv", seed: int = 0):
    torch.manual_seed(seed)
    c = J.JTrackConfig(channels=[5, 3], d_z=8, track_kind=kind, track_width=32, track_layers=2, track_heads=2)
    enc = J.TrackEncoder(c).train()
    x = torch.rand(3, 32, 8, generator=torch.Generator().manual_seed(seed + 1)) * 4
    enc.inorm.calibrate(enc.features(x))
    return enc, x, torch.ones(3, 8, dtype=torch.bool)


def test_without_an_averaged_target_the_loss_is_what_it_was():
    """Off (``z_target`` None, the default): no new part, and the same number, bit for bit, as the averaged path
    gives when the averaged copy *is* the live encoder: the option changes which tensor is the target, nothing
    else. (That the off path equals the code before the option was checked once against that code's file.)"""
    kw = dict(stop_target=True, dna_reg=0.0, pred_loss="corr", diagnostics=True)
    hd, ed, zp, ht, zt = _batch(3)
    off, p_off = J.jtrack_loss(hd, ed, zp, ht, zt, generator=torch.Generator().manual_seed(5), **kw)
    again, _ = J.jtrack_loss(hd, ed, zp, ht, zt, generator=torch.Generator().manual_seed(5), z_target=None, **kw)
    same, p_same = J.jtrack_loss(hd, ed, zp, ht, zt, generator=torch.Generator().manual_seed(5),
                                 z_target=zt.clone(), **kw)
    assert torch.equal(off, again) and torch.equal(off, same)
    assert not [k for k in p_off if k.startswith("ema_") or k.endswith("_ema")]
    assert set(p_same) - set(p_off) == {"ema_dist", "ema_corr", "std_min_ema"}
    assert all(p_same[k] == p_off[k] for k in p_off)
    assert p_same["ema_dist"] == 0.0 and p_same["ema_corr"] == pytest.approx(1.0, abs=1e-5)


def test_the_averaged_target_takes_the_prediction_term_and_leaves_the_regulariser_on_the_live_state():
    hd, ed, zp, ht, zt = (a.requires_grad_(True) for a in _batch(4))
    tgt = _batch(9)[4]                                     # an averaged copy's state: another tensor
    total, p = J.jtrack_loss(hd, ed, zp, ht, zt, stop_target=True, dna_reg=0.0, pred_loss="mse", z_target=tgt,
                             generator=torch.Generator().manual_seed(1), diagnostics=True)
    assert p["pred"] == pytest.approx(float((zp - tgt).pow(2).mean()), rel=1e-5)       # scored against the copy
    assert p["ema_dist"] == pytest.approx(float((zt - tgt).pow(2).mean()), rel=1e-5) and p["ema_dist"] > 0.5
    assert p["std_min_trk"] == pytest.approx(float(zt.reshape(-1, 8).std(0).min()), rel=1e-5)   # the live state's
    assert p["std_min_ema"] == pytest.approx(float(tgt.reshape(-1, 8).std(0).min()), rel=1e-5)
    total.backward()
    assert float(zt.grad.abs().sum()) > 0                  # the live encoder: by its own regulariser terms
    only_pred, _ = J.jtrack_loss(hd, ed, zp, ht, zt, stop_target=True, dna_reg=0.0, pred_loss="mse", z_target=tgt,
                                 reg_weight=0.0, level_weight=0.0, cov_weight=0.0, sadl_weight=0.0)
    zt.grad = None
    only_pred.backward()
    assert zt.grad is None or float(zt.grad.abs().sum()) == 0.0                 # the prediction term gives it none


def test_after_one_step_the_averaged_copy_obeys_its_formula_and_its_target_is_not_the_live_one():
    enc, x, cov = _ema_encoder()
    twin = J.averaged_copy(enc)
    assert not twin.training and enc.training and not any(p.requires_grad for p in twin.parameters())
    assert all(torch.equal(a, b) for a, b in zip(twin.state_dict().values(), enc.state_dict().values()))
    before = [p.detach().clone() for p in twin.parameters()]
    opt = torch.optim.AdamW(enc.parameters(), lr=1e-2)
    xn = enc.normalised(x)
    h, z = enc(xn, cov, normalised=True)
    with torch.no_grad():
        assert torch.equal(twin(xn, cov, normalised=True)[1], z)                # at the start: the same target
    hd, ed, zp = _batch(2, n=3, cells=32)[:3]
    loss, _ = J.jtrack_loss(hd, ed, zp, h, z, stop_target=True, dna_reg=0.0, z_target=z.detach())
    loss.backward()                                    # under --stop-target: the track side's regulariser terms
    opt.step()
    J.average_into_(twin, enc, 0.9)
    live = [p.detach() for p in enc.parameters()]
    assert any(not torch.equal(a, b) for a, b in zip(before, live))             # the step moved the live encoder
    for old, new, now in zip(before, live, twin.parameters()):
        assert torch.allclose(now, 0.9 * old + 0.1 * new, rtol=1e-6, atol=1e-7)
    assert all(torch.equal(a, b) for a, b in zip(twin.buffers(), enc.buffers()))   # running statistics: the live ones
    with torch.no_grad():
        xn = enc.normalised(x)
        z_live, z_avg = enc(xn, cov, normalised=True)[1], twin(xn, cov, normalised=True)[1]
    assert float((z_live - z_avg).abs().max()) > 1e-4                           # the target is not the live state
    assert float((z_avg - z.detach()).abs().max()) > 1e-6                       # nor the start's: it follows
    assert not twin.training and all(p.grad is None for p in twin.parameters())
    J.average_into_(twin, enc, 0.0)                                             # decay 0: a copy
    assert all(torch.equal(a, b) for a, b in zip(twin.parameters(), enc.parameters()))


def test_the_averaged_copy_of_a_kronlstm_track_encoder_follows_it_too(monkeypatch):
    import kron_core.blocks
    from kron_core.testing import CausalMixer

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    enc, x, cov = _ema_encoder("kronlstm")
    twin = J.averaged_copy(enc)
    before = [p.detach().clone() for p in twin.parameters()]
    with torch.no_grad():
        for p in enc.parameters():
            p.add_(0.1)
    J.average_into_(twin, enc, 0.5)
    for old, new, now in zip(before, enc.parameters(), twin.parameters()):
        assert torch.allclose(now, 0.5 * old + 0.5 * new, rtol=1e-6, atol=1e-7)
    assert twin(x, cov)[1].shape == (3, 32, 8)


def test_a_checkpoint_restores_the_averaged_copies_and_one_from_before_the_option_resumes_as_off(tmp_path):
    """As ``train`` saves and loads them: one averaged copy per track encoder, a ModuleDict under ``track_ema``
    beside ``track``; the decay in the record. A checkpoint without the field was trained without the option."""
    encs = nn.ModuleDict({k: _ema_encoder(seed=i)[0] for i, k in enumerate(("human", "annotated"))})
    twins = nn.ModuleDict({k: J.averaged_copy(e) for k, e in encs.items()})
    with torch.no_grad():
        for e in encs.values():                                                 # the live encoders move on
            for p in e.parameters():
                p.add_(torch.randn_like(p) * 0.05)
    for k in encs:
        J.average_into_(twins[k], encs[k], 0.996)
    assert not torch.equal(twins["human"].out.weight, encs["human"].out.weight)
    torch.save(dict(track=encs.state_dict(), track_ema=twins.state_dict(), record=dict(target_ema=0.996)),
               tmp_path / "ck.pt")
    s = torch.load(tmp_path / "ck.pt", weights_only=False)
    assert J.saved_target_ema(s) == 0.996 and set(s["track_ema"]) == set(s["track"])
    fresh = nn.ModuleDict({k: J.averaged_copy(_ema_encoder(seed=7)[0]) for k in encs})   # a new process's copies
    fresh.load_state_dict(s["track_ema"])
    assert all(torch.equal(a, b) for a, b in zip(fresh.state_dict().values(), twins.state_dict().values()))
    assert not any(m.training for m in fresh.values()) and not any(p.requires_grad for p in fresh.parameters())
    x, cov = torch.rand(2, 32, 8), torch.ones(2, 8, dtype=torch.bool)
    with torch.no_grad():
        assert torch.equal(fresh["human"](x, cov)[1], twins["human"](x, cov)[1])
    c = J.JTrackConfig(channels=[4], d_dna=6, d_z=3, track_width=8, track_layers=1, pred_hidden=8, stores=["a"])
    J.save_checkpoint(tmp_path / "old.pt", dna_config={}, jt=c, dna=nn.Linear(2, 6), track=J.TrackEncoder(c),
                      pred=J.Predictor(c), emb=J.Embedding(c), step=3, record=dict(stop_target=True))
    old = torch.load(tmp_path / "old.pt", weights_only=False)
    assert "track_ema" not in old and J.saved_target_ema(old) == 0.0            # resumes as off
    assert J.saved_target_ema({}) == 0.0 and J.saved_target_ema(dict(record=None)) == 0.0


def test_the_trainer_wires_the_averaged_target_and_leaves_a_run_without_it_as_it_was():
    """``train`` needs a card and genomes, so its side of ``--target-ema`` is read from its text: the copies exist,
    are saved, loaded and updated only when the option is on; a resume compares the saved decay (0 for a
    checkpoint from before the option); the held-out evaluation goes through the same ``forward`` as training,
    which is where the target is set; and the kinds it is not built for are refused."""
    from pathlib import Path

    src = (Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py").read_text()
    for line in ("J.averaged_copy(trk[n]) for n in names} if target_ema > 0 else {})",
                 "if J.saved_target_ema(s) != target_ema:",
                 "if target_ema > 0:\n            trk_ema.load_state_dict(s[\"track_ema\"])",
                 "if target_ema > 0:                            # the averaged track encoders, by the names in \"track\"\n"
                 "            state[\"track_ema\"] = trk_ema.state_dict()",
                 "stop_target=stop_target, target_ema=target_ema,",
                 "if target_ema > 0:                            # the encoder this step trained",
                 "J.average_into_(trk_ema[n], trk[n], target_ema)",
                 "zg = track_states(n, xn, cov.to(dev), normalised=True, enc=trk_ema)[1]",
                 "z_target=zg)",
                 "_, p = forward(n, *item, gen_=g, diagnostics=True)",
                 "([\"ema_dist\", \"ema_corr\", \"std_min_ema\"] if target_ema > 0 else [])",
                 "say(f\"target-ema: on, decay {target_ema:g}"):
        assert line in src, line
    for words in ("--target-ema with --track-kind fixed", "--target-ema is not built for --track-kind core",
                  "--target-ema is not built for --fuse or --readout-weight", "--target-ema goes with --stop-target",
                  "--target-ema is a decay in [0, 1)"):
        assert words in src, words
    assert "trk_ema.parameters()" not in src                # the copies are in no optimiser
