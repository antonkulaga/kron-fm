"""``tiers_free``: a memory tier's half-lives as the start of its heads' decay bias and nothing more, the
input-dependent part of their decay left as the layer drew it. CPU: the vendored layer is built and its decay
formula is evaluated on its own parameters; its recurrence is never run here."""
from __future__ import annotations

import math
from dataclasses import asdict

import pytest
import torch
import torch.nn.functional as F

from kron_dna import genome as G


def _load_trainer():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "jepa_tracks_tiers_free", Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py")
    JT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(JT)
    return JT


#: the default 9-layer recipe: 2 slow heads in layers 3-5 and 4 in layers 6-8, in both directions, each head 128
#: decay channels, one row of 128 weights of the input map per channel
TIER_HEADS = (3 * 2 + 3 * 4) * 2
MAP_ROWS = TIER_HEADS * 128


def build(JT, **kw) -> G.KronGenome:
    torch.manual_seed(0)
    return G.KronGenome(JT.dna_recipe(**kw))


def mixers(m: G.KronGenome):
    return [(i, mx) for i, b in enumerate(m.core) for mx in (b.forward_mixer, b.backward_mixer)]


def half_lives(mx, x: torch.Tensor) -> torch.Tensor:
    """``[n, heads, channels]`` half-lives in steps for the inputs ``x``: the layer's own decay formula."""
    heads = mx.A_log.shape[0]
    per = mx.dt_bias.shape[0] // heads
    rate = mx.A_log.double().exp().repeat_interleave(per) * F.softplus(mx.f_proj(x).double() + mx.dt_bias.double())
    return (math.log(2.0) / rate).view(x.shape[0], heads, per)


@pytest.fixture(scope="module")
def models():
    JT = _load_trainer()
    with torch.no_grad():
        return JT, build(JT), build(JT, tiers_free=True), build(JT, tiers="none")


def test_off_is_the_model_as_it_was_and_on_changes_the_input_maps_of_the_tier_heads_only(models):
    JT, off, on, none = models
    assert asdict(JT.dna_recipe())["tiers_free"] is False and not G.KronGenomeConfig().tiers_free
    again = build(JT, tiers_free=False)
    a, b, c = off.state_dict(), on.state_dict(), none.state_dict()
    assert all(torch.equal(a[k], v) for k, v in again.state_dict().items())
    differ = sorted(k for k in a if not torch.equal(a[k], b[k]))
    want = sorted(f"core.{i}.{d}_mixer.f_proj.1.weight" for i in range(3, 9) for d in ("forward", "backward"))
    assert differ == want                                    # rate and bias as the tiers set them, in both
    for k in want:                                           # and the maps are the layer's own draw: no draw moved
        assert torch.equal(b[k], c[k])
    rows = lambda m: sum(int((mx.f_proj[-1].weight == 0).all(1).sum()) for _, mx in mixers(m))   # noqa: E731
    assert (rows(off), rows(on), rows(none)) == (MAP_ROWS, 0, 0)     # 4,608 zeroed rows: what a job can guard on
    weights = lambda m: sum(int((mx.f_proj[-1].weight == 0).sum()) for _, mx in mixers(m))       # noqa: E731
    assert weights(off) - weights(on) == MAP_ROWS * 128              # 589,824 weights that now start away from zero


def test_on_starts_every_tier_head_at_its_rows_half_lives_exactly_for_a_zero_input_and_around_them_otherwise(models):
    JT, off, on, _ = models
    g = torch.Generator().manual_seed(1)
    x = torch.randn(256, 384, generator=g)                   # what a mixer reads: unit RMS after the block's norm
    ranges = {}
    for layer, _, lo, hi in JT.RECIPE_TIERS:
        ranges.setdefault(layer, []).append((lo / 64, hi / 64))
    n = 0
    with torch.no_grad():
        for (i, a), (_, b) in zip(mixers(off), mixers(on)):
            taken = [k for k in range(8) if float(a.A_log[k]) == 0.0]
            assert len(taken) == 2 * len(ranges.get(i, []))
            assert torch.equal(a.A_log, b.A_log) and torch.equal(a.dt_bias, b.dt_bias)
            z = torch.zeros(1, 384)
            h0_off, h0_on = half_lives(a, z)[0], half_lives(b, z)[0]
            assert torch.equal(h0_off, h0_on)                # zero input: the same half-lives to the bit
            hx_off, hx_on = half_lives(a, x), half_lives(b, x)
            for k in taken:
                n += 1
                lo, hi = min(ranges[i], key=lambda r: abs(math.log(float(h0_on[k, 0]) / r[0])))
                assert abs(float(h0_on[k, 0]) / lo - 1) < 1e-3 and abs(float(h0_on[k, -1]) / hi - 1) < 1e-3
                assert torch.allclose(hx_off[:, k], h0_off[k].expand_as(hx_off[:, k]), rtol=1e-6)   # off: any input
                ratio = (hx_on[:, k] / h0_on[k]).log()       # on: the input moves a channel's half-life,
                assert float(ratio.std()) > 0.05             # around the tier's value: the median over inputs and
                assert abs(float(ratio.median())) < 0.1      # channels within 10 %, a single one within 10x
                assert 0.25 < float(ratio.std()) < 0.45 and float(ratio.abs().max()) < math.log(10.0)
    assert n == TIER_HEADS


def test_the_same_parameters_train_either_way_and_the_tier_heads_decay_gets_a_gradient(models):
    """A tier fixes nothing in either mode (only ``slow_freeze`` does), so the number of trained parameters is
    the same; what the option changes is that the tier heads' input maps start away from zero."""
    JT, off, on, none = models
    count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)      # noqa: E731
    assert count(on) - count(off) == 0 and count(off) == count(none)
    x = torch.randn(32, 384, generator=torch.Generator().manual_seed(2))
    for m in (off, on):
        _, mx = mixers(m)[-1]                                # layer 8, backward: four tier heads
        per = mx.dt_bias.shape[0] // 8
        for p in mx.parameters():
            p.grad = None
        half_lives(mx, x).log().sum().backward()
        taken = [k for k in range(8) if float(mx.A_log.detach()[k]) == 0.0]
        assert len(taken) == 4
        for k in taken:
            assert float(mx.A_log.grad[k].abs()) > 0
            assert float(mx.dt_bias.grad.view(8, per)[k].abs().min()) > 0
            assert float(mx.f_proj[-1].weight.grad.view(8, per, -1)[k].abs().sum(-1).min()) > 0
        first = mx.f_proj[0].weight.grad                     # the shared first map: with the option the tier heads
        for p in mx.parameters():                            # reach it too
            p.grad = None
        half_lives(mx, x)[:, taken].log().sum().backward()
        assert (float(mx.f_proj[0].weight.grad.abs().sum()) > 0) == (m is on) and first is not None
        m.zero_grad(set_to_none=True)
    frozen = dict(asdict(JT.dna_recipe(tiers_free=True)), slow_freeze=True)
    with pytest.raises(ValueError, match="choose one"):
        G.KronGenome(G.KronGenomeConfig(**dict(frozen, n_layers=4, layer_tiers=[[3, 2, 3000, 30000]])))


def test_the_record_and_the_checkpoint_carry_the_option_and_an_older_checkpoint_is_off(tmp_path):
    import inspect

    JT = _load_trainer()
    on, off = asdict(JT.dna_recipe(tiers_free=True)), asdict(JT.dna_recipe())
    assert on["tiers_free"] is True and {k: v for k, v in on.items() if k != "tiers_free"} == \
        {k: v for k, v in off.items() if k != "tiers_free"}
    torch.save(dict(dna_config=on), tmp_path / "c.pt")       # what the trainer saves and its readers build from
    back = torch.load(tmp_path / "c.pt", weights_only=False)["dna_config"]
    assert back == on and G.KronGenomeConfig(**back).tiers_free is True
    old = {k: v for k, v in off.items() if k != "tiers_free"}             # a checkpoint from before the option
    assert G.KronGenomeConfig(**old).tiers_free is False
    filled = {"tiers_free": False, **old}                    # the resume's comparison, as the trainer writes it
    assert filled == off and filled != on and {"tiers_free": False, **on} == on
    src = inspect.getsource(JT.train)
    assert '{"tiers_free": False, **s["dna_config"]} != asdict(dcfg)' in src
    assert "tiers_free=tiers_free, layer_tiers=dcfg.layer_tiers" in src   # the manifest's record, under encoder
    assert "dna_recipe(d_model, n_layers, cell, n_heads, head_dim, tiers, window, tiers_free)" in src
    from kron_dna import cli as C
    assert "tiers_free=layer_tiers_free" in inspect.getsource(C)
