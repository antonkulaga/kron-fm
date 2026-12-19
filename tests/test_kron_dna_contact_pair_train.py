"""contact_pair_train.py: the tiling sampler and the batches that feed a cross-window head."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import torch

spec = importlib.util.spec_from_file_location(
    "contact_pair_train",
    Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "contact_pair_train.py")
PT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PT)

CONTIGS = pl.DataFrame(dict(chrom=["chr1", "chr2", "chrM"], start=[0, 0, 0],
                            end=[10_000, 6_000, 500], offset=[0, 10_000, 16_000]))


def test_the_tiling_lays_whole_windows_inside_each_contig():
    got = PT.tiled(CONTIGS, ["chr1", "chr2"], take=2_000, stride=2_000)
    assert [(a, c) for a, c in got if c == "chr1"] == [(0, "chr1"), (2_000, "chr1"), (4_000, "chr1"),
                                                       (6_000, "chr1"), (8_000, "chr1")]
    assert all(a + 2_000 <= 10_000 for a, c in got if c == "chr1")
    assert [(a, c) for a, c in got if c == "chr2"][0] == (10_000, "chr2")


def test_a_contig_too_short_for_one_window_contributes_nothing():
    assert PT.tiled(CONTIGS, ["chrM"], take=2_000, stride=2_000) == []


def test_pairs_stop_at_the_reach_and_never_cross_a_chromosome():
    """The second guard matters: the tiling is one list, so without the chromosome check a pair would be
    formed between the end of chr1 and the start of chr2, where the store holds nothing."""
    wins = PT.tiled(CONTIGS, ["chr1", "chr2"], take=2_000, stride=2_000)
    got = PT.pairs_within(wins, reach_bases=4_000, take=2_000)
    for a, b in got:
        assert wins[a][1] == wins[b][1], "a pair must stay on one chromosome"
        assert 0 < wins[b][0] - wins[a][0] <= 4_000
    assert (4, 5) not in got, "the last window of chr1 and the first of chr2 are not a pair"


def test_each_unordered_pair_appears_once_and_the_window_with_itself_is_optional():
    wins = PT.tiled(CONTIGS, ["chr1"], take=2_000, stride=2_000)
    got = PT.pairs_within(wins, reach_bases=2_000, take=2_000)
    assert got == [(0, 1), (1, 2), (2, 3), (3, 4)]
    with_self = PT.pairs_within(wins, reach_bases=2_000, take=2_000, include_self=True)
    assert (0, 0) in with_self and len(with_self) == len(got) + 5


def test_the_tiling_pays_one_pass_per_window_and_not_one_per_pair():
    """The reason for tiling at all: pairs grow with the reach while passes grow with the genome."""
    wins = PT.tiled(pl.DataFrame(dict(chrom=["chr1"], start=[0], end=[100_000], offset=[0])),
                    ["chr1"], take=1_000, stride=1_000)
    pairs = PT.pairs_within(wins, reach_bases=20_000, take=1_000)
    assert len(wins) == 100
    assert len(pairs) > 5 * len(wins), f"{len(pairs)} pairs from {len(wins)} passes"


def test_a_batch_pads_to_the_largest_window_and_leaves_the_padding_unscored():
    states = [np.ones((3, 4), np.float32), np.full((5, 4), 2.0, np.float32)]
    targets = {(0, 1): np.full((3, 5, 2), 0.5)}
    seps = {(0, 1): np.full((3, 5), 7, np.int64)}
    sa, sb, sep, tgt, ca, cb = PT.batch_pairs(states, targets, seps, [(0, 1)], [0])
    assert sa.shape == (1, 3, 4) and sb.shape == (1, 5, 4) and ca == 3 and cb == 5
    assert torch.equal(sep[0], torch.full((3, 5), 7, dtype=torch.long))
    assert torch.allclose(tgt[0], torch.full((3, 5, 2), 0.5))


def test_a_short_window_in_a_batch_is_padded_with_targets_the_loss_drops():
    states = [np.ones((2, 4), np.float32), np.ones((4, 4), np.float32), np.ones((4, 4), np.float32)]
    targets = {(0, 1): np.full((2, 4, 1), 1.0), (1, 2): np.full((4, 4, 1), 1.0)}
    seps = {(0, 1): np.zeros((2, 4), np.int64), (1, 2): np.zeros((4, 4), np.int64)}
    sa, sb, sep, tgt, ca, cb = PT.batch_pairs(states, targets, seps, [(0, 1), (1, 2)], [0, 1])
    assert ca == 4 and cb == 4
    assert torch.isnan(tgt[0, 2:]).all(), "the short window's missing cells carry no target"
    assert not torch.isnan(tgt[1]).any()


def test_the_batch_feeds_the_head_and_the_loss_falls_on_a_learnable_target():
    from kron_dna.contacts import ContactPairHead, contact_loss
    rng = np.random.default_rng(0)
    d, c, tracks, reach = 6, 4, 1, 5
    states = [rng.normal(size=(c, d)).astype(np.float32) for _ in range(4)]
    pairs = [(0, 1), (1, 2), (2, 3)]
    targets, seps = {}, {}
    for a, b in pairs:
        s = np.full((c, c), 2, np.int64)
        targets[(a, b)] = ((states[a].sum(1)[:, None] + states[b].sum(1)[None, :]) / 10.0)[:, :, None]
        seps[(a, b)] = s
    torch.manual_seed(0)
    head = ContactPairHead(d, 16, reach, tracks)
    opt = torch.optim.Adam(head.parameters(), lr=0.05)
    first = last = None
    for step in range(120):
        sa, sb, sep, tgt, ca, cb = PT.batch_pairs(states, targets, seps, pairs, [0, 1, 2])
        pred = head(*PT.as_core(sa), *PT.as_core(sb), sep, ca, cb)
        loss = contact_loss(pred, tgt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 0:
            first = float(loss.detach())
        last = float(loss.detach())
    assert last < first * 0.3, f"the head should learn a target its states determine: {first} -> {last}"


def test_the_tiling_says_how_far_it_has_got_and_how_long_is_left():
    """The first run on real data (19 Dec, job 6944526) printed one header and then nothing for ten minutes,
    because the tiling is the slow half and was silent. The estimate is read off the rate so far."""
    assert PT.progress_line(50, 200, 48, 60.0) == "  tiling 50/200 windows (48 kept), 60 s, ~180 s left"
    assert PT.progress_line(200, 200, 200, 240.0).endswith("~0 s left")
    assert "0/0" in PT.progress_line(0, 0, 0, 0.0)          # no window at all: no division by zero
