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
    curve = HT.train_head(head, states, targets, steps=200, batch=4, lr=0.02,
                          device=torch.device("cpu"), report=50)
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
                          device=torch.device("cpu"), report=50)
    assert curve[-1] < curve[0], f"a constant target must be learnable: {curve}"
    assert curve[-1] < 0.05, "with the padding dropped the head should reach the constant"
