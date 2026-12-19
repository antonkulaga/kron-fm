"""contacts.py: contact-map stores read per window, the head that predicts them from the core's states, its loss."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

import kron_core.blocks
from kron_core.testing import CausalMixer
from kron_dna import contacts as C
from kron_dna import genome as G

CELL, DIAGS = 5000, 6


def store(path: Path, scale: float, cell: int = CELL) -> Path:
    """chrA with 40 cells, chrB with 10: the value of (cell i, distance d) is ``scale * (i + d / 10)``, counted
    over both chromosomes; cell 7 of chrA is masked."""
    path.mkdir()
    i, d = np.indices((50, DIAGS))
    m = (scale * (i + d / 10)).astype(np.float16)
    m[7] = np.nan
    m[:7][i[:7] + d[:7] == 7] = np.nan
    m.tofile(path / "contacts.f16")
    pl.DataFrame(dict(chrom=["chrA", "chrB"], length=[200_000, 50_000], cells=[40, 10], offset=[0, 40],
                      masked=[1, 0])).write_parquet(path / "chroms.parquet")
    (path / "hic.json").write_text(json.dumps(dict(bin=cell, diagonals=DIAGS)))
    return path


CONTIGS = pl.DataFrame(dict(chrom=["chrA", "chrA", "chrB", "chrC"], start=[1000, 120_000, 0, 0],
                            end=[100_000, 200_000, 50_000, 30_000], offset=[0, 99_000, 179_000, 229_000]))


def test_a_window_of_the_stores(tmp_path: Path) -> None:
    s = C.ContactStores([store(tmp_path / "a", 1.0), store(tmp_path / "b", 2.0)], CONTIGS)
    assert (s.cell, s.diagonals, s.names) == (CELL, DIAGS, ["a", "b"])
    cells, target = s.window(99_000 + 4096, 32768, 128)                # chrA from 124,096: cells 24 .. 31
    assert cells.shape == (256,) and cells[0] == 0 and cells[-1] == 7 and (np.diff(cells) >= 0).all()
    assert int(cells[7]) == 1                                          # the bin at 124,992 .. 125,120: its middle is in cell 25
    assert target.shape == (8, DIAGS, 2)
    i, d = np.indices((8, DIAGS))
    inside = i + d < 8
    assert np.isnan(target[~inside]).all() and not np.isnan(target[inside]).any()
    assert np.allclose(target[..., 0][inside], (24 + i + d / 10)[inside], atol=0.02)
    assert np.allclose(target[..., 1][inside], 2 * target[..., 0][inside], rtol=1e-3)
    back, flipped = s.window(99_000 + 4096, 32768, 128, flip=True)
    assert np.array_equal(back, (7 - cells)[::-1])
    for a in range(8):
        for k in range(DIAGS):
            if a + k < 8:
                assert np.array_equal(flipped[a, k], target[7 - a - k, k])
            else:
                assert np.isnan(flipped[a, k]).all()
    masked = s.window(0, 65536, 128)[1]                                # chrA 1,000 .. 66,536 holds the masked cell 7
    assert np.isnan(masked[7]).all() and np.isnan(masked[5, 2]).all() and not np.isnan(masked[5, 1]).any()
    assert s.window(90_000, 16384, 128) is None                        # runs over the gap between two contigs
    assert s.window(229_000, 8192, 128) is None                        # a chromosome the stores do not hold
    assert s.window(179_000, 8192, 128)[1][0, 0, 0] == pytest.approx(40.0)     # chrB starts at its own rows
    with pytest.raises(ValueError):
        C.ContactStores([tmp_path / "a", store(tmp_path / "c", 1.0, cell=10_000)], CONTIGS)


def test_the_head_reads_a_pair_from_both_ends_and_either_way() -> None:
    torch.manual_seed(0)
    head = C.ContactHead(16, 8, 5, 3).eval()
    core = torch.randn(2, 40, 16)
    cells = (torch.arange(40) // 4).expand(2, 40)                      # 10 cells of 4 bins
    with torch.no_grad():
        out = head(core, cells)
        assert out.shape == (2, 10, 5, 3)
        moved = core.clone()
        moved[0, 12:16] += 1.0                                         # cell 3 of row 0
        diff = (head(moved, cells) - out).abs().amax(-1)               # [2, 10, 5]
        touched = torch.zeros(10, 5, dtype=torch.bool)
        for i in range(10):
            for d in range(5):
                touched[i, d] = 3 in (i, i + d)
        assert float(diff[0][touched].min()) > 1e-6 and float(diff[0][~touched].max()) < 1e-6
        assert float(diff[1].max()) == 0.0
        # read as the reverse complement (bins and cells the other way) a pair has the same value
        back = head(core.flip(1), (9 - cells).flip(1))
        for i in range(10):
            for d in range(5):
                if i + d < 10:
                    assert torch.allclose(back[:, i, d], out[:, 9 - i - d, d], atol=1e-5)
        some = cells.clone()
        some[0, :4] = -1                                               # bins of no cell are left out
        assert torch.allclose(head(core, some, 10)[0, 1:], head(torch.cat([torch.randn(1, 4, 16), core[:1, 4:]], 1),
                                                                 some[:1], 10)[0, 1:], atol=1e-6)


def test_the_loss_skips_what_the_target_lacks_and_can_be_learned() -> None:
    torch.manual_seed(0)
    head = C.ContactHead(16, 16, 5, 1)
    core = torch.randn(1, 40, 16)
    cells = (torch.arange(40) // 4).unsqueeze(0)
    target = torch.rand(1, 10, 5, 1) * 3
    target[0, 2] = float("nan")
    i, d = np.indices((10, 5))
    target[0][torch.from_numpy(i + d >= 10)] = float("nan")
    assert float(C.contact_loss(head(core, cells), torch.full_like(target, float("nan")))) == 0.0
    filled = torch.nan_to_num(target, nan=1e4)
    pred = head(core, cells).detach()
    assert float(C.contact_loss(pred, target)) < float(C.contact_loss(pred, filled)) / 10
    opt = torch.optim.Adam(head.parameters(), 1e-2)
    first = None
    for _ in range(300):
        loss = C.contact_loss(head(core, cells), target)
        first = first if first is not None else float(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < first / 20
    r = C.contact_correlation(head(core, cells).detach(), target)
    assert r.shape == (1,) and float(r) > 0.9
    assert float(C.contact_correlation(C.contact_target(target).nan_to_num(), target)) > 0.999


def test_the_model_carries_the_head_as_new_parameters_only(monkeypatch) -> None:
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    kw = dict(d_model=32, n_heads=2, n_layers=1, ff_units=64, stem_channels=8, n_down=3, arch="v2")
    torch.manual_seed(0)
    old = G.KronGenome(G.KronGenomeConfig(**kw)).eval()
    new = G.KronGenome(G.KronGenomeConfig(**kw, contact_tracks=2, contact_width=8, contact_reach=4)).eval()
    assert old.contact_head is None
    missing = new.load_state_dict(old.state_dict(), strict=False)
    assert missing.unexpected_keys == [] and all(k.startswith("contact_head.") for k in missing.missing_keys)
    seq = torch.randint(0, 4, (2, 512))
    with torch.no_grad():
        a, b = old(seq), new(seq)
        assert torch.allclose(a[0], b[0], atol=1e-6)                   # the model's own outputs are as before
    core = new(seq)[1]                                                 # [B, bins, d_model]
    cells = (torch.arange(64) // 8).expand(2, 64)
    pred = new.contact_head(core, cells)
    assert pred.shape == (2, 8, 4, 2)
    C.contact_loss(pred, torch.rand(2, 8, 4, 2)).backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in new.core.parameters())     # it trains the core


def test_the_profile_head_reads_one_cell_only_and_is_asked_each_pair_from_both_ends():
    torch.manual_seed(0)
    head = C.ContactProfileHead(d_model=16, width=8, reach=4, tracks=2).eval()
    core = torch.randn(2, 12, 16)
    cells = torch.arange(12).div(2, rounding_mode="floor").expand(2, 12).clone()      # 6 cells of 2 bins
    with torch.no_grad():
        ahead, behind = head(core, cells)
        moved = core.clone()
        moved[0, 10:] += 1.0                                          # the bins of row 0's cell 5
        ahead2, behind2 = head(moved, cells)
    assert ahead.shape == behind.shape == (2, 6, 4, 2)
    for a, b in ((ahead, ahead2), (behind, behind2)):                 # nothing of another cell reaches a cell's output
        assert torch.allclose(a[0, :5], b[0, :5], atol=1e-6) and torch.allclose(a[1], b[1], atol=1e-6)
        assert not torch.allclose(a[0, 5], b[0, 5], atol=1e-4)
    target = torch.arange(6 * 4 * 2, dtype=torch.float32).reshape(6, 4, 2)
    i, d = torch.meshgrid(torch.arange(6), torch.arange(4), indexing="ij")
    target[i + d >= 6] = float("nan")                                 # as the stores give it
    back = C.behind_target(target)
    for j in range(6):
        for dd in range(4):
            if j - dd >= 0:
                assert torch.equal(back[j, dd], target[j - dd, dd])   # the pair (j - d, j)
            else:
                assert bool(torch.isnan(back[j, dd]).all())
    # the same pairs are asked from both ends: as many targets behind as ahead
    assert int((~torch.isnan(back)).sum()) == int((~torch.isnan(target)).sum())
    exact_a = C.contact_target(target).nan_to_num(0.0).expand(2, -1, -1, -1)
    exact_b = C.contact_target(back).nan_to_num(0.0).expand(2, -1, -1, -1)
    assert float(C.contact_profile_loss(exact_a, exact_b, target.expand(2, -1, -1, -1))) < 1e-10
    assert float(C.contact_profile_loss(exact_a + 1, exact_b, target.expand(2, -1, -1, -1))) == pytest.approx(0.5, rel=1e-5)
    head.train()
    a, b = head(core, cells)
    C.contact_profile_loss(a, b, target.expand(2, -1, -1, -1)).backward()
    assert float(head.ahead.weight.grad.abs().sum()) > 0 and float(head.behind.weight.grad.abs().sum()) > 0


def test_with_anchors_the_profile_loss_counts_only_rows_read_from_anchor_cells():
    from kron_dna.contacts import anchor_rows, behind_target, contact_loss, contact_profile_loss

    torch.manual_seed(0)
    target = torch.rand(2, 6, 4, 1) * 3
    ahead, behind = torch.randn(2, 6, 4, 1), torch.randn(2, 6, 4, 1)
    anchors = torch.zeros(2, 6, 1, dtype=torch.bool)
    anchors[:, 2] = True
    masked = anchor_rows(target, anchors)
    assert torch.isnan(masked[:, [0, 1, 3, 4, 5]]).all() and torch.equal(masked[:, 2], target[:, 2])
    got = contact_profile_loss(ahead, behind, target, anchors)
    want = 0.5 * (contact_loss(ahead[:, 2], target[:, 2]) + contact_loss(behind[:, 2], behind_target(target)[:, 2]))
    assert torch.allclose(got, want)
    assert not torch.allclose(got, contact_profile_loss(ahead, behind, target))
    assert contact_profile_loss(ahead, behind, target, torch.zeros_like(anchors)).item() == 0.0


def test_the_anchor_flags_of_a_window_follow_its_cells(tmp_path: Path) -> None:
    a, b = store(tmp_path / "a", 1.0), store(tmp_path / "b", 2.0)
    flags = np.zeros(50, np.uint8)
    flags[[24, 26, 41]] = 1
    flags.tofile(b / "anchors.u8")                                     # store a has none: all ones
    s = C.ContactStores([a, b], CONTIGS)
    got = s.window_anchors(99_000 + 4096, 32768, 128)                  # chrA cells 24 .. 31, as the window test
    assert got.shape == (8, 2) and got.dtype == np.float32
    assert got[:, 0].tolist() == [1.0] * 8 and got[:, 1].tolist() == [1, 0, 1, 0, 0, 0, 0, 0]
    assert np.array_equal(s.window_anchors(99_000 + 4096, 32768, 128, flip=True), got[::-1])
    assert s.window_anchors(179_000, 8192, 128)[:2, 1].tolist() == [0.0, 1.0]   # chrB: its cell 1 is row 41
    assert s.window_anchors(90_000, 16384, 128) is None and s.window_anchors(229_000, 8192, 128) is None


@pytest.mark.parametrize("kind", [C.ContactHead, C.ContactProfileHead])
def test_a_contact_head_takes_more_maps_and_keeps_what_it_had_learned(kind):
    torch.manual_seed(0)
    old = kind(16, 8, 5, 3)
    for p in old.parameters():                                        # away from any zero start
        torch.nn.init.normal_(p, std=0.3)
    core, cells = torch.randn(2, 12, 16), torch.arange(6).repeat_interleave(2).expand(2, 12)
    new = kind(16, 8, 5, 5)
    names = ["liver", "k562", "heart", "gm12878", "lung"]             # k562 and gm12878 moved, liver and heart added
    added = C.grow_tracks(new, old.state_dict(), ["gm12878", "k562", "lung"], names)
    assert added == ["liver", "heart"]
    with torch.no_grad():
        a, b = old(core, cells), new(core, cells)
    for x, y in zip(a if isinstance(a, tuple) else (a,), b if isinstance(b, tuple) else (b,)):
        assert torch.allclose(y[..., [3, 1, 4]], x, atol=1e-6)        # the maps it had answer as before
        assert torch.allclose(y[..., 0], x.mean(-1), atol=1e-5) and torch.allclose(y[..., 2], y[..., 0])   # an average map
    with pytest.raises(ValueError):
        C.grow_tracks(new, old.state_dict(), ["gm12878", "k562"], names)          # the state has three maps, not two
    with pytest.raises(ValueError):
        C.grow_tracks(new, old.state_dict(), ["a", "a", "b"], names)
    with pytest.raises(ValueError):
        C.grow_tracks(kind(16, 8, 4, 5), old.state_dict(), ["gm12878", "k562", "lung"], names)   # another reach


def test_a_pair_of_windows_reads_the_rectangle_between_them(tmp_path: Path) -> None:
    """The contacts between two windows, which window() cannot give: cell i of one against cell j of the
    other. The fixture's value for (cell, distance) is scale * (cell + distance / 10) counted over both
    chromosomes, so each entry can be checked by hand."""
    s = C.ContactStores([store(tmp_path / "a", 1.0), store(tmp_path / "b", 2.0)], CONTIGS)
    # chrA from 0: cells 0.., and from 99,000 + 4,096: cells 24..
    got = s.pair(0, 99_000 + 4_096, 32_768, 128)
    assert got is not None
    cells_a, cells_b, target, _ = got
    assert cells_a.shape == (256,) and cells_b.shape == (256,)
    assert target.shape[2] == 2
    n_a, n_b = target.shape[0], target.shape[1]
    for i in range(n_a):
        for j in range(n_b):
            a_abs, b_abs = 0 + i, 24 + j                      # chrA starts at row 0 of the stores
            lo, d = min(a_abs, b_abs), abs(b_abs - a_abs)
            if d >= s.diagonals:
                assert np.isnan(target[i, j, 0])
            elif lo == 7 or lo + d == 7:                      # the fixture masks cell 7
                assert np.isnan(target[i, j, 0])
            else:
                assert np.isclose(target[i, j, 0], lo + d / 10, atol=1e-2), (i, j)
                assert np.isclose(target[i, j, 1], 2 * (lo + d / 10), atol=2e-2)


def test_reversing_the_two_windows_transposes_the_rectangle_including_its_gaps(tmp_path: Path) -> None:
    """astra's test: the ordering is per cell, not per window, so reading the pair the other way round must
    give exactly the transpose -- missing values in the same places."""
    s = C.ContactStores([store(tmp_path / "a", 1.0)], CONTIGS)
    one = s.pair(0, 20_000, 16_384, 128)
    other = s.pair(20_000, 0, 16_384, 128)
    assert one is not None and other is not None
    a, b = one[2], other[2]
    assert a.shape == (b.shape[1], b.shape[0], b.shape[2])
    assert np.array_equal(np.isnan(a), np.isnan(b.transpose(1, 0, 2)))
    m = ~np.isnan(a)
    assert np.allclose(a[m], b.transpose(1, 0, 2)[m])


def test_two_overlapping_windows_are_read_per_cell_rather_than_by_which_starts_first(tmp_path: Path) -> None:
    """With overlapping windows a cell of the earlier window can sit above a cell of the later one, which is
    why the lower of the two cells is taken per pair and not per window."""
    s = C.ContactStores([store(tmp_path / "a", 1.0)], CONTIGS)
    got = s.pair(0, 2_048, 16_384, 128)                       # the two windows overlap almost entirely
    assert got is not None
    target = got[2]
    m = ~np.isnan(target)
    assert m.any()
    assert (target[m] >= 0).all(), "a pair read from the wrong side would give a negative distance"


def test_two_windows_on_different_chromosomes_have_nothing_to_read(tmp_path: Path) -> None:
    s = C.ContactStores([store(tmp_path / "a", 1.0)], CONTIGS)
    assert s.pair(0, 179_000, 16_384, 128) is None            # chrA against chrB
    assert s.pair(0, 229_000, 16_384, 128) is None            # chrC is not in the stores at all


def test_a_pair_further_apart_than_the_store_reaches_is_all_missing(tmp_path: Path) -> None:
    s = C.ContactStores([store(tmp_path / "a", 1.0)], CONTIGS)
    far = s.pair(0, 99_000 + 60_000, 16_384, 128)             # about 32 cells apart, the store reaches 6
    assert far is not None and np.isnan(far[2]).all()


def test_the_pair_hands_back_the_true_separation_of_every_cell_pair(tmp_path: Path) -> None:
    """A caller cannot recompute this safely: deriving it from the two window offsets is right only when they
    differ by a whole number of cells, which the first caller happened to satisfy."""
    s = C.ContactStores([store(tmp_path / "a", 1.0)], CONTIGS)
    got = s.pair(0, 12_345, 16_384, 128)                   # 12,345 is not a multiple of the 5,000-base cell
    assert got is not None
    cells_a, cells_b, target, sep = got
    n_a, n_b = target.shape[0], target.shape[1]
    assert sep.shape == (n_a, n_b)
    # the separation must agree with the cell each window's bins were assigned, offset by the two first cells
    first_a, first_b = 0, 12_345 // CELL                   # chrA starts at layout 0, both windows on chrA
    for i in range(n_a):
        for j in range(n_b):
            assert sep[i, j] == (first_b + j) - (first_a + i), (i, j)


def test_the_separation_is_what_decides_which_pairs_the_store_could_answer(tmp_path: Path) -> None:
    s = C.ContactStores([store(tmp_path / "a", 1.0)], CONTIGS)
    cells_a, cells_b, target, sep = s.pair(0, 20_000, 16_384, 128)
    too_far = np.abs(sep) >= s.diagonals
    assert np.isnan(target[too_far]).all(), "every pair past the reach is missing"
    assert sep[0, 0] == 4, "20,000 bases on at 5,000-base cells is four cells on"


def test_reversing_the_windows_negates_the_separation(tmp_path: Path) -> None:
    s = C.ContactStores([store(tmp_path / "a", 1.0)], CONTIGS)
    one = s.pair(0, 20_000, 16_384, 128)
    other = s.pair(20_000, 0, 16_384, 128)
    assert np.array_equal(one[3], -other[3].T)


def pair_head(d: int = 12, w: int = 8, reach: int = 6, tracks: int = 2) -> "C.ContactPairHead":
    torch.manual_seed(0)
    return C.ContactPairHead(d, w, reach, tracks).eval()


def test_the_pair_head_reads_a_pair_the_same_from_either_end() -> None:
    """A contact is one quantity, so swapping the two windows must transpose the answer and change nothing
    else -- the same property the within-window head has by building its features both ways."""
    h = pair_head()
    ca = torch.arange(4).repeat_interleave(2).unsqueeze(0)
    cb = torch.arange(3).repeat_interleave(2).unsqueeze(0)
    a, b = torch.randn(1, 8, 12), torch.randn(1, 6, 12)
    sep = torch.randint(0, 5, (1, 4, 3))
    with torch.no_grad():
        one = h(a, ca, b, cb, sep, 4, 3)
        other = h(b, cb, a, ca, sep.transpose(1, 2), 3, 4)
    assert one.shape == (1, 4, 3, 2)
    assert torch.allclose(one, other.transpose(1, 2), atol=1e-6)


def test_the_pair_head_uses_the_separation_it_is_given_not_the_index_difference() -> None:
    """The whole arithmetic the within-window head assumes: across windows the separation is not j - i, so
    two runs differing only in the separation must differ in the answer."""
    h = pair_head()
    ca = torch.arange(3).unsqueeze(0)
    cb = torch.arange(3).unsqueeze(0)
    a, b = torch.randn(1, 3, 12), torch.randn(1, 3, 12)
    with torch.no_grad():
        near = h(a, ca, b, cb, torch.zeros(1, 3, 3, dtype=torch.long), 3, 3)
        far = h(a, ca, b, cb, torch.full((1, 3, 3), 4, dtype=torch.long), 3, 3)
    assert not torch.allclose(near, far)


def test_a_separation_past_the_reach_is_answered_rather_than_crashing() -> None:
    """A paired sampler produces these by design. The lookup is clamped to the last row and the pair is
    masked by the target, as pairs past a window's end already are."""
    h = pair_head(reach=6)
    ca = cb = torch.arange(2).unsqueeze(0)
    a, b = torch.randn(1, 2, 12), torch.randn(1, 2, 12)
    with torch.no_grad():
        got = h(a, ca, b, cb, torch.tensor([[[5, 900], [20_000, 5]]]), 2, 2)
    assert torch.isfinite(got).all()
    with torch.no_grad():
        at_last = h(a, ca, b, cb, torch.full((1, 2, 2), 5, dtype=torch.long), 2, 2)
        beyond = h(a, ca, b, cb, torch.full((1, 2, 2), 999, dtype=torch.long), 2, 2)
    assert torch.allclose(at_last, beyond), "past the reach everything shares the last embedding row"


def test_the_sign_of_the_separation_does_not_change_the_answer() -> None:
    h = pair_head()
    ca = cb = torch.arange(3).unsqueeze(0)
    a, b = torch.randn(1, 3, 12), torch.randn(1, 3, 12)
    sep = torch.tensor([[[1, -2, 3], [-1, 2, -3], [0, 1, -1]]])
    with torch.no_grad():
        assert torch.allclose(h(a, ca, b, cb, sep, 3, 3), h(a, ca, b, cb, -sep, 3, 3))


def test_a_within_window_head_s_weights_load_into_the_pair_head() -> None:
    """The two must be comparable on the same footing, so the layers keep ContactHead's names and shapes."""
    within = C.ContactHead(12, 8, 6, 2)
    across = C.ContactPairHead(12, 8, 6, 2)
    got = across.load_state_dict(within.state_dict(), strict=True)   # strict: raises on any key mismatch
    assert not got.missing_keys and not got.unexpected_keys
    for (k, v), (k2, v2) in zip(sorted(within.state_dict().items()), sorted(across.state_dict().items())):
        assert k == k2 and torch.equal(v, v2)


def test_the_pair_head_agrees_with_the_within_window_head_when_both_ends_are_one_window() -> None:
    """A sanity bridge: give the pair head the same window twice with the index difference as the
    separation, and each pair must match what the within-window head computes for it."""
    within = C.ContactHead(12, 8, 6, 2).eval()
    across = C.ContactPairHead(12, 8, 6, 2).eval()
    across.load_state_dict(within.state_dict())
    cells = torch.arange(5).repeat_interleave(2).unsqueeze(0)
    core = torch.randn(1, 10, 12)
    i = torch.arange(5)
    sep = (i.unsqueeze(0) - i.unsqueeze(1)).unsqueeze(0)
    with torch.no_grad():
        got = across(core, cells, core, cells, sep, 5, 5)
        want = within(core, cells, 5)
    for a in range(5):
        for d in range(min(6, 5 - a)):
            assert torch.allclose(got[0, a, a + d], want[0, a, d], atol=1e-5), (a, d)
