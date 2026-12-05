"""The F1 term of a binary head (xheads.head_f1, in the form of Tiberius's loss): perfect calls cost nothing, missed
and wrong calls cost, an empty window costs its false positives, unsupervised positions, rows and channels do not
count, the gradient reaches the logits, and pieces of a split forward give the same number."""
from __future__ import annotations

from types import SimpleNamespace

import torch

from kron_dna import xheads as X


def setup():
    torch.manual_seed(0)
    want = torch.zeros(3, 40, 5)
    want[0, 10:20, 1] = 1                       # row 0: channel 1 has an exon; channel 3 has none
    want[1, 5:9, 1] = 1
    want[1, 30:35, 3] = 1                       # row 1: both
    ok = torch.ones(3, 40)
    ok[2] = 0                                   # row 2: not supervised at all
    ok[0, :4] = 0
    return want, ok, torch.tensor([1, 3])


def test_perfect_missed_and_empty():
    want, ok, ch = setup()
    big = 30.0
    perfect = (want * 2 - 1) * big
    assert float(X.head_f1(perfect, want, ok, ch)) < 1e-4
    nothing = torch.full_like(want, -big)       # calls nothing: a miss where positives exist, free where none do
    # live pairs: (0,1) miss 1, (0,3) empty and silent 0, (1,1) miss 1, (1,3) miss 1 -> mean 3/4
    assert abs(float(X.head_f1(nothing, want, ok, ch)) - 0.75) < 1e-4
    everything = torch.full_like(want, big)     # calls all: (0,3) is an empty window called everywhere -> 1
    f = lambda tp, n: 1 - 2 * tp / (n + tp)
    expect = (f(10, 36) + 1.0 + f(4, 40) + f(5, 40)) / 4
    assert abs(float(X.head_f1(everything, want, ok, ch)) - expect) < 1e-4
    # outside ok nothing counts: a wrong call in row 0's first four bases and anything in row 2 change nothing
    noisy = perfect.clone()
    noisy[0, :4] = big
    noisy[2] = big
    assert float(X.head_f1(noisy, want, ok, ch)) < 1e-4
    # a channel mask: row 1 has no channel 3 -> its miss is not counted
    cmask = torch.ones(3, 5, dtype=torch.bool)
    cmask[1, 3] = False
    assert abs(float(X.head_f1(nothing, want, ok, ch, cmask)) - 2 / 3) < 1e-4
    # other channels are never read
    other = perfect.clone()
    other[..., [0, 2, 4]] = big
    assert float(X.head_f1(other, want, ok, ch)) < 1e-4


def test_gradient_pushes_calls_toward_the_labels():
    want, ok, ch = setup()
    pred = torch.zeros_like(want, requires_grad=True)
    X.head_f1(pred, want, ok, ch).backward()
    g = pred.grad
    assert float(g[0, 10:20, 1].max()) < 0 and float(g[0, 25:30, 1].min()) > 0       # up on the exon, down beside it
    assert float(g[0, 4:, 3].min()) > 0                                              # an empty window: down everywhere
    assert float(g[2].abs().sum()) == 0 and float(g[0, :4].abs().sum()) == 0 and float(g[..., 0].abs().sum()) == 0


def test_split_pieces_give_the_whole_windows_loss():
    want, ok, ch = setup()
    pred = torch.randn(3, 40, 5)
    whole = X.head_f1(pred, want, ok, ch)
    pieces = [SimpleNamespace(rows=slice(0, 2), x_at=(0, 24), device=torch.device("cpu"), x={"g": pred[0:2, 0:24]}),
              SimpleNamespace(rows=slice(0, 2), x_at=(24, 40), device=torch.device("cpu"), x={"g": pred[0:2, 24:40]}),
              SimpleNamespace(rows=slice(2, 3), x_at=(0, 40), device=torch.device("cpu"), x={"g": pred[2:3]})]
    split = X.split_head_f1(pieces, "g", want, ok, ch, torch.device("cpu"))
    assert abs(float(whole) - float(split)) < 1e-6
    cmask = torch.ones(3, 5, dtype=torch.bool)
    cmask[0, 1] = False
    assert abs(float(X.head_f1(pred, want, ok, ch, cmask)) - float(X.split_head_f1(pieces, "g", want, ok, ch, torch.device("cpu"), cmask))) < 1e-6
