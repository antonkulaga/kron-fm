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


# ------------------------------------------------------------------- a measured track as the hint (RNA-seq)

def binned_store(path, log1p, ids, bin=4, total=None, genome="toy"):
    """A pre-binned track store on disk holding ``log1p`` ``[cells, channels]``, as bin_track_store.py lays one out."""
    import json

    import numpy as np
    path.mkdir(parents=True)
    a = np.asarray(log1p, dtype=np.float16)
    a.tofile(path / "log1p.f16")
    np.zeros_like(a).tofile(path / "target.f16")
    (path / "binned.json").write_text(json.dumps(dict(
        ids=list(ids), cells=len(a), bin=bin, total_bases=len(a) * bin if total is None else total, genome=genome,
        scales=[3.0] * len(ids), nonzero_mean=[1.0] * len(ids), assays=["RNA-seq"] * len(ids),
        tracks=[{} for _ in ids])))
    return path


TRACK_CHANNELS = ["A_P", "A_M", "B_P", "B_M", "U"]


def track_store(tmp_path):
    import numpy as np
    vals = np.random.default_rng(5).integers(0, 64, (16, 5)).astype(np.float32) / 8        # exact in float16
    return vals, binned_store(tmp_path / "rna", vals, TRACK_CHANNELS)


def track_want(vals, at, take, width, sense, antisense, flip=False, bin=4):
    """The hint by its definition, base by base: [width, 4] from the columns named for each strand."""
    import numpy as np
    out = np.zeros((width, 4), dtype=np.float32)
    for i in range(take):
        row = vals[(at + i) // bin]
        for g, names in enumerate((sense, antisense)):
            v = [row[TRACK_CHANNELS.index(n)] for n in names]
            if v:
                out[i, 2 * g], out[i, 2 * g + 1] = max(v), sum(v) / len(v)
    if flip:
        out[:take] = out[:take][::-1]
    return out


def test_a_track_hint_is_the_strands_summary_per_base_and_swaps_the_strands_on_the_reverse_read(tmp_path):
    import numpy as np

    from kron_dna import hints as H
    vals, path = track_store(tmp_path)
    th = H.open_hint(f"track:{path}")
    assert th.kind == "track_hint" and th.ids == list(H.TRACK_IDS) and len(th.ids) == 4 and th.total_bases == 64
    assert th.channels == TRACK_CHANNELS
    plus, minus = ["A_P", "B_P", "U"], ["A_M", "B_M", "U"]                 # a channel without a strand: on both
    fwd = th.window(8, 24, 32)
    assert fwd.shape == (32, 4) and fwd.dtype == np.float32
    assert np.allclose(fwd, track_want(vals, 8, 24, 32, plus, minus), atol=1e-6)
    assert not fwd[24:].any() and fwd[:24].any()                           # padding past the bases read
    assert np.array_equal(fwd[0], fwd[3]) and not np.array_equal(fwd[3], fwd[4])   # a cell's value over its 4 bases
    rev = th.window(8, 24, 32, flip=True)                                  # the minus channels are now the sense ones,
    assert np.allclose(rev, track_want(vals, 8, 24, 32, minus, plus, flip=True), atol=1e-6)   # and the bases reversed
    assert np.allclose(rev[:24], fwd[:24][::-1][:, [2, 3, 0, 1]], atol=1e-6) and not rev[24:].any()
    off = th.window(6, 13, 16)                                             # a window off the store's grid
    assert np.allclose(off, track_want(vals, 6, 13, 16, plus, minus), atol=1e-6)
    assert np.allclose(th.window(6, 13, 16, flip=True), track_want(vals, 6, 13, 16, minus, plus, flip=True), atol=1e-6)
    assert th.window(60, 8, 8)[:4].any() and not th.window(60, 8, 8)[4:].any()     # past the store's last cell: zero


def test_a_track_hint_reads_the_channels_named_and_their_partners_on_the_reverse_strand(tmp_path):
    import numpy as np

    from kron_dna import hints as H
    vals, path = track_store(tmp_path)
    both = H.open_hint(f"track:{path}:A")                                  # a sample: its two strands
    assert both.channels == ["A_P", "A_M"]
    assert np.allclose(both.window(0, 32, 32), track_want(vals, 0, 32, 32, ["A_P"], ["A_M"]), atol=1e-6)
    assert np.allclose(both.window(0, 32, 32, True), track_want(vals, 0, 32, 32, ["A_M"], ["A_P"], True), atol=1e-6)
    one = H.open_hint(f"track:{path}:B_P,U")
    assert one.channels == ["B_P", "U"]
    assert np.allclose(one.window(0, 32, 32), track_want(vals, 0, 32, 32, ["B_P", "U"], ["U"]), atol=1e-6)
    # read on the reverse strand, B_P's column holds its partner B_M: the sense signal there
    assert np.allclose(one.window(0, 32, 32, True), track_want(vals, 0, 32, 32, ["B_M", "U"], ["U"], True), atol=1e-6)
    with pytest.raises(ValueError, match="no channel"):
        H.open_hint(f"track:{path}:A,nope")
    with pytest.raises(ValueError):
        H.open_hint("track:")
    from kron_dna import xheads as XH
    assert H.open_hint(str(path)).kind == "tracks_binned"                  # without the prefix: the store as it is
    with pytest.raises(ValueError, match="pre-binned"):
        H.TrackHint(type("S", (), dict(kind="binary", ids=["a"]))())
    assert isinstance(H.open_hint(f"track:{path}").store, XH.BinnedTrackStore)


def test_a_track_hint_leaves_out_unobserved_channels_and_is_absent_when_none_is_observed(tmp_path):
    import numpy as np

    from kron_dna import hints as H
    vals, path = track_store(tmp_path)
    th = H.open_hint(f"track:{path}")
    none = np.zeros((0, 2), dtype=np.int64)
    th.store.gaps = [none, none, np.array([[0, 16]]), none, none]          # B_P's source lacks bases 0:16
    assert np.allclose(th.window(8, 24, 32), track_want(vals, 8, 24, 32, ["A_P", "U"], ["A_M", "B_M", "U"]), atol=1e-6)
    # on the reverse strand B_P's values would be the antisense ones: left out there
    assert np.allclose(th.window(8, 24, 32, True), track_want(vals, 8, 24, 32, ["A_M", "B_M", "U"], ["A_P", "U"], True),
                       atol=1e-6)
    assert np.allclose(th.window(16, 16, 16), track_want(vals, 16, 16, 16, ["A_P", "B_P", "U"], ["A_M", "B_M", "U"]),
                       atol=1e-6)                                          # a window clear of the stretch: all channels
    th.store.gaps = [np.array([[0, 16]])] * 5                              # no channel observed there: no hint
    assert th.window(8, 24, 32) is None and th.window(8, 24, 32, True) is None
    assert th.window(16, 16, 16) is not None and th.window(0, 0, 16) is None
    row = th.window(16, 16, 16)
    h = H.make_hint([row, th.window(8, 8, 16), row], 16, 4)                # the tensor the model takes
    assert h.shape == (3, 5, 16) and h.dtype == torch.float32
    assert torch.equal(h[0, :4], torch.from_numpy(row.T.copy())) and h[0, 4].all()
    assert not h[1].any()                                                  # unobserved: values and presence both zero
    rng = np.random.default_rng(0)
    assert not H.make_hint([row, row], 16, 4, drop=1.0, rng=rng).any()     # withheld: values and presence together
    shown = [H.make_hint([row], 16, 4, drop=0.5, rng=rng)[0] for _ in range(200)]
    assert all(bool(x[4].all()) == bool(x[:4].any()) and bool(x[4].all()) == bool(x.any()) for x in shown)
    assert 60 < sum(bool(x[4].all()) for x in shown) < 140


def test_track_hint_options_keep_the_prefix_and_the_channels():
    from pathlib import Path

    from kron_dna import hints as HN
    from kron_dna import multigenome as MG
    assert HN.parse_options(["genes=track:/a/b", "genes=mm39:track:/x/y:S1,S2", "genes=tgut:track:rel"]) == (
        "genes", {None: "track:/a/b", "mm39": "track:/x/y:S1,S2", "tgut": "track:rel"})
    assert HN.parse_options(["genes=track:/a/b:S1_P"]) == ("genes", {None: "track:/a/b:S1_P"})
    with pytest.raises(ValueError):
        HN.parse_options(["genes=track:/a", "genes=/b"])                   # two stores for the primary


def test_the_genome_table_places_a_track_hint_like_any_hint(tmp_path):
    from pathlib import Path

    from kron_dna import multigenome as MG
    f = tmp_path / "g.tsv"
    f.write_text("genome\tshare\thead\tstore\thint\naaa\t0.1\tgenes\tlab\ttrack:rna-bin32:S1\n"
                 "bbb\t0.1\tgenes\tlab\ttrack:/abs/rna\nccc\t0.1\tgenes\tlab\tplain\n")
    assert MG.read_genome_hints(f, lambda n: Path("/T") / n) == {
        "aaa": "track:/T/aaa/rna-bin32:S1", "bbb": "track:/abs/rna", "ccc": "/T/ccc/plain"}


def test_a_head_with_a_track_hint_grows_by_its_hint_map_only_and_trains_through_it(cpu_mixer, tmp_path):
    """The model's side: the head's hint map takes the 4 track channels and the presence channel, nothing else is
    new; one forward and backward on the CPU with a hint read from a store, on both strands."""
    import numpy as np

    from kron_dna import hints as H
    plain, m = small(), small(xhead_hints=[["genes", len(H.TRACK_IDS) + 1]])
    w = m.xhint["genes"].weight
    assert m.xhint["genes"].in_channels == 5 and w.shape[1] == 5 and not m.xhint_skip
    count = lambda mod: sum(p.numel() for p in mod.parameters())
    assert count(m) - count(plain) == w.numel() == w.shape[0] * 5 * 7      # the map's weights and nothing else
    new = set(m.state_dict()) - set(plain.state_dict())
    assert new == {"xhint.genes.weight"} and not set(plain.state_dict()) - set(m.state_dict())
    assert all(m.state_dict()[k].shape == v.shape for k, v in plain.state_dict().items())
    assert not w.any()                                                     # starts at zero: the model without a hint
    vals = np.random.default_rng(6).integers(0, 64, (64, 5)).astype(np.float32) / 8
    th = H.open_hint(f"track:{binned_store(tmp_path / 'rna', vals, TRACK_CHANNELS)}")
    hint = H.make_hint([th.window(0, 256, 256), th.window(0, 256, 256, flip=True), None], 256, 4)
    assert hint.shape == (3, 5, 256) and hint[:2, 4].all() and not hint[2].any()
    seq = torch.randint(0, 4, (3, 256), generator=torch.Generator().manual_seed(2))
    base = run(m, seq)
    assert torch.equal(run(m, seq, {"genes": hint})["genes"], base["genes"])
    with torch.no_grad():
        w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(3)) * 0.1)
    got = run(m, seq, {"genes": hint})
    assert not torch.allclose(got["genes"][:2], base["genes"][:2])         # the rows with a hint move,
    assert torch.allclose(got["genes"][2], base["genes"][2], atol=1e-6) and torch.equal(got["other"], base["other"])
    m.train()
    m.x_hint, m.x_span = {"genes": hint}, None
    m(seq)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(m.last_x["genes"], torch.zeros_like(m.last_x["genes"]))
    assert torch.isfinite(loss)
    loss.backward()
    g = m.xhint["genes"].weight.grad
    assert g is not None and torch.isfinite(g).all() and (g.abs().sum((0, 2)) > 0).all()   # every hint channel trains
    m.x_hint = None
