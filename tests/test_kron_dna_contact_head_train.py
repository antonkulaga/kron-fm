"""contact_head_train.py: a contact head trained on a frozen trunk, so the store is the only difference."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from kron_dna.contacts import ContactHead, pool_cells

spec = importlib.util.spec_from_file_location(
    "contact_head_train", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "contact_head_train.py")
HT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(HT)


def test_pooled_states_passed_back_as_a_core_give_what_the_head_would_have_computed():
    """The saving the whole run rests on: caching pooled cell states instead of the core must not change the
    head's output by anything, or the frozen-trunk result is not the result the real path would give."""
    torch.manual_seed(0)
    d, bins, c = 16, 24, 4
    head = ContactHead(d, 8, 5, 3).eval()
    core = torch.randn(1, bins, d)
    cells = torch.arange(bins) * c // bins
    cells = cells.unsqueeze(0)
    pooled = pool_cells(core, cells, c)
    with torch.no_grad():
        straight = head(core, cells, c)
        cached = head(*HT.as_core(pooled), c)
    assert straight.shape == cached.shape
    assert torch.allclose(straight, cached, atol=1e-6)


def test_a_cell_with_no_bin_still_lines_up_after_caching():
    torch.manual_seed(1)
    d, c = 12, 5
    head = ContactHead(d, 8, 4, 2).eval()
    cells = torch.tensor([[0, 0, 1, 1, 3, 3]])          # cells 2 and 4 have no bin
    core = torch.randn(1, 6, d)
    with torch.no_grad():
        straight = head(core, cells, c)
        cached = head(*HT.as_core(pool_cells(core, cells, c)), c)
    assert torch.allclose(straight, cached, atol=1e-6)


def test_as_core_hands_back_one_bin_per_cell_for_every_window_of_a_batch():
    pooled = torch.zeros(3, 7, 5)
    core, cells = HT.as_core(pooled)
    assert core.shape == (3, 7, 5) and cells.shape == (3, 7)
    assert torch.equal(cells[0], torch.arange(7)) and torch.equal(cells[2], torch.arange(7))


def test_training_lowers_the_loss_on_a_target_the_states_determine():
    """A target built from the states themselves is learnable, so a head that trains at all must improve;
    this catches the padding, the mask and the optimiser being wired wrong."""
    rng = np.random.default_rng(0)
    d, c, tracks, diags = 8, 6, 2, 3
    states = [rng.normal(size=(c, d)).astype(np.float32) for _ in range(12)]
    targets = []
    for s in states:
        t = np.zeros((c, diags, tracks))
        for i in range(c):
            for k in range(diags):
                t[i, k] = (s[i].sum() + s[min(i + k, c - 1)].sum()) / 10.0
            t[i, c - i:] = np.nan                       # pairs past the window, as the stores leave them
        targets.append(t)
    torch.manual_seed(0)
    head = ContactHead(d, 16, diags, tracks)
    out = HT.train_head(head, states, targets, steps=200, batch=4, lr=0.02,
                        device=torch.device("cpu"), report=50)
    curve = out["train"]
    assert len(curve) == 4
    assert curve[-1] < curve[0] * 0.5, f"the loss should fall: {curve}"


def test_windows_of_different_lengths_train_together_without_the_padding_being_scored():
    """Two windows with different cell counts in one batch: the shorter is padded with NaN targets, which the
    contact loss drops. If the padding were scored the loss would be dominated by zeros against zeros."""
    rng = np.random.default_rng(2)
    d, tracks, diags = 8, 1, 2
    states = [rng.normal(size=(n, d)).astype(np.float32) for n in (3, 7, 5)]
    targets = [np.full((s.shape[0], diags, tracks), 0.7) for s in states]
    for t in targets:
        t[-1, 1:] = np.nan
    torch.manual_seed(0)
    head = ContactHead(d, 8, diags, tracks)
    curve = HT.train_head(head, states, targets, steps=100, batch=3, lr=0.05,
                          device=torch.device("cpu"), report=50)["train"]
    assert curve[-1] < curve[0], f"a constant target must be learnable: {curve}"
    assert curve[-1] < 0.05, "with the padding dropped the head should reach the constant"


def test_the_head_kept_is_the_one_with_the_best_validation_loss_not_the_last():
    """A head on a frozen trunk overfits fast, and the first run of this script reached a training loss nine
    times below its held-out one. Training on two windows while validating on another makes the last step
    worse than an earlier one, and the head that comes back must be the earlier one."""
    rng = np.random.default_rng(7)
    d, c, tracks, diags = 6, 4, 1, 2
    def make(n, scale):
        st = [rng.normal(size=(c, d)).astype(np.float32) for _ in range(n)]
        tg = [np.full((c, diags, tracks), scale) for _ in st]
        return st, tg
    s_tr, t_tr = make(2, 1.0)                      # memorisable
    s_va, t_va = make(6, -1.0)                     # a different constant: fitting the two hurts here
    torch.manual_seed(0)
    head = ContactHead(d, 8, diags, tracks)
    out = HT.train_head(head, s_tr, t_tr, steps=300, batch=2, lr=0.05, device=torch.device("cpu"),
                        report=25, val=(s_va, t_va))
    assert out["validation"], "a validation curve must be measured when validation windows are given"
    assert out["best_step"] is not None and out["best_validation"] == min(out["validation"])
    assert out["best_step"] < 300, "the best step should be before the end when training overfits"
    kept = HT.validation_loss(head.eval(), s_va, t_va, torch.device("cpu"))
    assert abs(kept - out["best_validation"]) < 1e-5, "the parameters of the best step must be restored"
    assert kept < out["validation"][-1], "the kept head must beat the last step it reached"


def test_without_validation_windows_nothing_is_restored_and_the_curve_is_empty():
    rng = np.random.default_rng(8)
    states = [rng.normal(size=(3, 5)).astype(np.float32) for _ in range(4)]
    targets = [np.full((3, 2, 1), 0.3) for _ in states]
    torch.manual_seed(0)
    out = HT.train_head(ContactHead(5, 8, 2, 1), states, targets, steps=50, batch=2, lr=0.01,
                        device=torch.device("cpu"), report=25)
    assert out["validation"] == [] and out["best_validation"] is None and out["best_step"] is None


def test_no_training_window_shares_a_base_with_a_validation_window():
    """The defect this guards: windows are a megabase wide and starts are sampled freely, so the median gap
    between neighbouring starts is under one window. Holding out by start would early-stop on bases the head
    trained on."""
    take = 1 << 20
    rng = np.random.default_rng(0)
    offsets = sorted(int(x) for x in rng.integers(0, 300_000_000, size=600))
    train, val = HT.block_split(offsets, take, 0.2, seed=1)
    assert train and val
    for v in val:
        for t in train:
            assert v + take <= t or t + take <= v, f"windows at {v} and {t} share bases"


def test_the_two_sets_partition_the_windows_apart_from_the_boundary_ones():
    take = 1000
    offsets = [0, 2000, 4000, 20_000, 22_000, 40_000]
    train, val = HT.block_split(offsets, take, 0.34, seed=2, block=8000)
    assert not (set(train) & set(val))
    assert set(train) | set(val) <= set(offsets)


def test_a_window_straddling_a_held_back_block_goes_to_neither_side():
    take = 1000
    # block 8000: the window at 7500 spans blocks 0 and 1, so if either is held back it is dropped
    train, val = HT.block_split([7500, 100, 9000], take, 0.34, seed=0, block=8000)
    assert 7500 not in train or 7500 not in val
    for v in val:
        for t in train:
            assert v + take <= t or t + take <= v


def test_the_held_back_blocks_are_spread_rather_than_one_contiguous_region():
    """Taking the first fraction by coordinate made validation a single 169 Mb stretch, which confounds held
    out with somewhere else."""
    take = 1 << 20
    offsets = list(range(0, 400 * take, take // 2))
    _, val = HT.block_split(offsets, take, 0.2, seed=3)
    v = np.array(sorted(val))
    assert v.size > 10
    assert np.diff(v).max() > 4 * take, "validation windows should come from several places, not one block"


def test_a_share_that_is_not_a_fraction_is_refused():
    for share in (0.0, 1.0, 1.5):
        try:
            HT.block_split([0, 5000], 1000, share, seed=0)
        except ValueError as e:
            assert "fraction" in str(e)
        else:
            raise AssertionError(f"share {share} should be refused")


def test_covered_bases_counts_distinct_bases_not_windows():
    take = 1000
    assert HT.covered_bases([0, 1000, 2000], take) == 3000
    assert HT.covered_bases([0, 500], take) == 1500, "overlapping windows are not new material"
    assert HT.covered_bases([0, 0, 0], take) == 1000
    assert HT.covered_bases([], take) == 0
