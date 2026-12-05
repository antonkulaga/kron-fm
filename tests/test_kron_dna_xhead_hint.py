"""A head's hint input (``xhead_hints``, ``x_hint``): a carried-over annotation given to the genes head as extra
per-base channels through a map that starts at zero."""
from __future__ import annotations

import pytest
import torch

import kron_core.blocks
from kron_core.testing import CausalMixer
from kron_dna import genome as G


@pytest.fixture
def cpu_mixer(monkeypatch):
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)


def small(**kw) -> G.KronGenome:
    torch.manual_seed(0)
    return G.KronGenome(G.KronGenomeConfig(**dict(dict(d_model=32, n_heads=2, n_layers=1, ff_units=64, stem_channels=8,
                                                       n_down=3, arch="v2", xheads=[["genes", 5], ["other", 3]]),
                                                  **kw))).eval()


def run(m, seq, hint=None, span=None):
    m.x_hint, m.x_span = hint, span
    with torch.no_grad():
        m(seq)
    return {k: v.clone() for k, v in m.last_x.items()}


def test_a_hint_starts_as_nothing_and_then_moves_only_its_head_near_the_hinted_bases(cpu_mixer):
    seq = torch.randint(0, 4, (2, 256), generator=torch.Generator().manual_seed(2))
    plain, m = small(), small(xhead_hints=[["genes", 4]])
    missing = m.load_state_dict(plain.state_dict(), strict=False)      # a checkpoint from before fits
    assert missing.missing_keys == ["xhint.genes.weight"] and not missing.unexpected_keys
    hint = torch.zeros(2, 4, 256)
    hint[0, 1, 100:120] = 1.0
    base = run(plain, seq)
    start = run(m, seq, {"genes": hint})
    assert all(torch.equal(base[k], start[k]) for k in base)           # the map is zero: the same model
    with torch.no_grad():
        m.xhint["genes"].weight.copy_(torch.randn(m.xhint["genes"].weight.shape,
                                                  generator=torch.Generator().manual_seed(3)))
    none = run(m, seq)
    zero = run(m, seq, {"genes": torch.zeros_like(hint)})
    assert torch.equal(none["genes"], base["genes"]) and torch.equal(zero["genes"], base["genes"])   # no bias
    got = run(m, seq, {"genes": hint})
    assert torch.equal(got["other"], base["other"])                    # the other head never sees it
    moved = (got["genes"] - base["genes"]).abs().amax(-1) > 1e-6       # [B, L]
    assert not moved[1].any()                                          # the other row's hint is zero
    where = moved[0].nonzero().flatten()
    assert where.min() == 97 and where.max() == 122                    # the hinted bases and 3 beside them (MLP head)
    # the head run on a span only: the same values there, the hint read by window position
    part = run(m, seq, {"genes": hint}, span=(96, 136))
    assert torch.allclose(part["genes"], got["genes"][:, 96:136], atol=1e-6)


def test_hints_must_name_a_head_and_fit_the_window(cpu_mixer):
    with pytest.raises(ValueError):
        small(xhead_hints=[["nope", 4]])
    m = small(xhead_hints=[["genes", 4]])
    seq = torch.randint(0, 4, (1, 256), generator=torch.Generator().manual_seed(2))
    with pytest.raises(ValueError):
        run(m, seq, {"genes": torch.zeros(1, 3, 256)})                 # wrong number of channels
    with pytest.raises(ValueError):
        run(m, seq, {"genes": torch.zeros(1, 4, 128)})                 # shorter than the window


def test_a_kron_head_and_a_binned_head_take_a_hint_too(cpu_mixer):
    seq = torch.randint(0, 4, (1, 256), generator=torch.Generator().manual_seed(2))
    for kw in (dict(xhead_kind="kron", xhead_bin=8, xhead_width=64), dict(xheads=[["genes", 5, 8], ["other", 3]])):
        m = small(xhead_hints=[["genes", 4]], **kw)
        hint = torch.zeros(1, 4, 256)
        hint[0, 0, 64:128] = 1.0
        base = run(m, seq)
        assert torch.equal(run(m, seq, {"genes": hint})["genes"], base["genes"])
        with torch.no_grad():
            m.xhint["genes"].weight.fill_(0.5)
        got = run(m, seq, {"genes": hint})
        assert got["genes"].shape == base["genes"].shape and not torch.allclose(got["genes"], base["genes"])
        assert torch.equal(got["other"], base["other"])


def test_make_hint_marks_rows_that_carry_one_and_withholds_some():
    import numpy as np

    from kron_dna import hints as H
    a = np.zeros((64, 3), dtype=bool)
    a[10:20, 1] = True
    h = H.make_hint([a, None, a], 64, 3)
    assert h.shape == (3, 4, 64) and h.dtype == torch.float32
    assert h[0, 1, 10:20].all() and h[0, :3].sum() == 10 and h[0, 3].all()
    assert not h[1].any() and torch.equal(h[0], h[2])
    rng = np.random.default_rng(0)
    kept = sum(float(H.make_hint([a], 64, 3, drop=0.5, rng=rng)[0, 3, 0]) for _ in range(400))
    assert 160 < kept < 240                                            # about half withheld, and then all zero
    assert not H.make_hint([a], 64, 3, drop=1.0, rng=rng).any()
    with pytest.raises(ValueError):
        H.make_hint([a[:32]], 64, 3)


@pytest.mark.parametrize("b,by", [(2, None), (1, None), (2, "length")])
def test_a_split_forward_reads_the_hint_as_the_whole_forward_does(cpu_mixer, monkeypatch, b, by):
    """By rows and by length: each piece takes its own rows and bases of the hint; gradients reach the hint map."""
    from test_kron_dna_split import forced_replicas
    forced_replicas(monkeypatch)
    m = small(xhead_hints=[["genes", 4]])
    with torch.no_grad():
        m.xhint["genes"].weight.copy_(torch.randn(m.xhint["genes"].weight.shape,
                                                  generator=torch.Generator().manual_seed(3)) * 0.3)
    seq = torch.randint(0, 4, (b, 512), generator=torch.Generator().manual_seed(2))
    hint = (torch.rand(b, 4, 512, generator=torch.Generator().manual_seed(4)) > 0.7).float()
    whole = run(m, seq, {"genes": hint})
    plain = run(m, seq)
    assert not torch.allclose(whole["genes"], plain["genes"])
    m.x_hint, m.x_span = {"genes": hint}, None
    pieces, _ = m.forward_split(seq, devices=["cpu", "cpu"], by=by)
    got = torch.zeros_like(whole["genes"])
    for p in pieces:
        got[p.rows, p.x_at[0]:p.x_at[1]] = p.x["genes"]
    assert torch.allclose(got, whole["genes"], rtol=1e-4, atol=1e-5)
    sum(p.x["genes"].sum() for p in pieces).backward()
    assert m.xhint["genes"].weight.grad is not None and m.xhint["genes"].weight.grad.abs().sum() > 0


def test_hint_options_name_the_primary_and_further_genomes():
    from kron_dna import hints as HN
    assert HN.parse_options([]) == ("", {})
    assert HN.parse_options(["genes=/a/b:c", "genes=mm10:/x/y", "genes=tgut:rel/store"]) == (
        "genes", {None: "/a/b:c", "mm10": "/x/y", "tgut": "rel/store"})
    assert HN.parse_options(["genes=mm10:/x"]) == ("genes", {"mm10": "/x"})        # no hint for the primary
    for bad in (["genes"], ["genes=/a", "other=/b"], ["genes=/a", "genes=/b"], ["genes=m:/a", "genes=m:/b"]):
        with pytest.raises(ValueError):
            HN.parse_options(bad)


def test_a_hint_skip_starts_the_head_at_the_hint_plus_its_own_outputs(cpu_mixer):
    """``xhead_hint_skip``: the head's outputs plus the value on each hinted channel; nothing without a hint, nothing
    on the other head, and a checkpoint from before the option fits (one new key)."""
    seq = torch.randint(0, 4, (2, 256), generator=torch.Generator().manual_seed(2))
    hinted = small(xhead_hints=[["genes", 6]])
    m = small(xhead_hints=[["genes", 6]], xhead_hint_skip=3.0)
    missing = m.load_state_dict(hinted.state_dict(), strict=False)
    assert missing.missing_keys == ["xhint_skip.genes.weight"] and not missing.unexpected_keys
    assert not hinted.xhint_skip                                       # the option off: no such parameters
    hint = torch.zeros(2, 6, 256)
    hint[0, 1, 100:120] = 1.0
    hint[0, 5] = 1.0                                                   # "this row carries a hint": no output of its own
    base = run(hinted, seq, {"genes": hint})
    got = run(m, seq, {"genes": hint})
    want = base["genes"].clone()
    want[0, 100:120, 1] += 3.0
    assert torch.allclose(got["genes"], want, atol=1e-6) and torch.equal(got["other"], base["other"])
    assert torch.equal(run(m, seq)["genes"], run(hinted, seq)["genes"])              # no hint: the same model
    part = run(m, seq, {"genes": hint}, span=(96, 136))
    assert torch.allclose(part["genes"], got["genes"][:, 96:136], atol=1e-6)
    with pytest.raises(ValueError, match="plus one"):                  # a hint that is not the head's own channels
        small(xhead_hints=[["genes", 4]], xhead_hint_skip=3.0)
    m.train()
    m.x_hint, m.x_span = {"genes": hint}, None
    m(seq)
    m.last_x["genes"].sum().backward()
    assert m.xhint_skip["genes"].weight.grad.abs().sum() > 0           # it is trained


def test_a_binned_head_takes_the_hint_skip_as_the_bin_mean(cpu_mixer):
    seq = torch.randint(0, 4, (1, 256), generator=torch.Generator().manual_seed(2))
    kw = dict(xheads=[["genes", 5, 8], ["other", 3]], xhead_hints=[["genes", 6]])
    base, m = small(**kw), small(**kw, xhead_hint_skip=2.0)
    hint = torch.zeros(1, 6, 256)
    hint[0, 2, 100:108] = 1.0                                          # half of bin 12 (96:104), half of bin 13
    a, b = run(base, seq, {"genes": hint}), run(m, seq, {"genes": hint})
    d = b["genes"] - a["genes"]
    assert torch.allclose(d[0, 12:14, 2], torch.tensor([1.0, 1.0]), atol=1e-6) and d.abs().sum().item() == pytest.approx(2.0, abs=1e-4)


@pytest.mark.parametrize("by", ["rows", "length"])
def test_a_split_forward_adds_the_hint_skip_as_the_whole_forward_does(cpu_mixer, monkeypatch, by):
    from test_kron_dna_split import forced_replicas
    forced_replicas(monkeypatch)
    m = small(xhead_hints=[["genes", 6]], xhead_hint_skip=2.0)
    seq = torch.randint(0, 4, (2, 512), generator=torch.Generator().manual_seed(2))
    hint = (torch.rand(2, 6, 512, generator=torch.Generator().manual_seed(4)) > 0.7).float()
    whole = run(m, seq, {"genes": hint})
    m.x_hint, m.x_span = {"genes": hint}, None
    pieces, _ = m.forward_split(seq, devices=["cpu", "cpu"], by=by)
    got = torch.zeros_like(whole["genes"])
    for p in pieces:
        got[p.rows, p.x_at[0]:p.x_at[1]] = p.x["genes"]
    assert torch.allclose(got, whole["genes"], rtol=1e-4, atol=1e-5)
    sum(p.x["genes"].sum() for p in pieces).backward()
    assert m.xhint_skip["genes"].weight.grad.abs().sum() > 0
