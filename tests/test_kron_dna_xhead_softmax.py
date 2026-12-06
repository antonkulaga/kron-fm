"""The softmax term of a head whose store has exclusive groups of channels (xheads.head_softmax): the labelled
state at a high logit costs nothing, uniform logits cost log(states), unsupervised positions, padding and rows
without the channels do not count, pieces of a split forward give the same number, and a label store reads its
groups from its record."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from kron_dna import xheads as X

GROUPS = [torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5])]


def setup():
    torch.manual_seed(0)
    state = torch.randint(0, 3, (3, 40, 2))
    want = torch.zeros(3, 40, 6)
    want.scatter_(2, state[..., :1], 1.0)
    want.scatter_(2, state[..., 1:] + 3, 1.0)
    ok = torch.ones(3, 40)
    ok[2] = 0
    ok[0, :4] = 0
    return want, ok


def test_right_uniform_and_wrong():
    want, ok = setup()
    assert float(X.head_softmax((want * 2 - 1) * 30.0, want, ok, GROUPS)) < 1e-4
    assert abs(float(X.head_softmax(torch.zeros_like(want), want, ok, GROUPS)) - math.log(3)) < 1e-5
    assert float(X.head_softmax((1 - want) * 30.0, want, ok, GROUPS)) > 25


def test_what_does_not_count():
    want, ok = setup()
    pred = torch.randn(3, 40, 6)
    base = float(X.head_softmax(pred, want, ok, GROUPS))
    other = pred.clone()
    other[2] += 5 * torch.randn(40, 6)                      # an unsupervised row
    other[0, :4] -= 7.0 * want[0, :4]                       # unsupervised positions
    assert abs(float(X.head_softmax(other, want, ok, GROUPS)) - base) < 1e-6
    padded = want.clone()
    padded[1, 30:] = 0                                      # padding: no state labelled there
    only = float(X.head_softmax(pred, padded, ok, GROUPS))
    cut = ok.clone()
    cut[1, 30:] = 0
    assert abs(only - float(X.head_softmax(pred, want, cut, GROUPS))) < 1e-6
    cmask = torch.ones(3, 6, dtype=torch.bool)
    cmask[0] = False                                        # row 0 has none of the head's channels
    rows = ok.clone()
    rows[0] = 0
    assert abs(float(X.head_softmax(pred, want, ok, GROUPS, cmask)) - float(X.head_softmax(pred, want, rows, GROUPS))) < 1e-6


def test_gradient_raises_the_labelled_state():
    want, ok = setup()
    pred = torch.zeros(3, 40, 6, requires_grad=True)
    X.head_softmax(pred, want, ok, GROUPS).backward()
    assert (pred.grad[0, 10][want[0, 10] == 1] < 0).all() and (pred.grad[0, 10][want[0, 10] == 0] > 0).all()
    assert float(pred.grad[2].abs().sum()) == 0 and float(pred.grad[0, :4].abs().sum()) == 0


def test_split_pieces_give_the_whole_windows_loss():
    want, ok = setup()
    pred = torch.randn(3, 40, 6)
    cpu = torch.device("cpu")
    pieces = [SimpleNamespace(rows=slice(0, 2), x_at=(0, 24), device=cpu, x={"g": pred[0:2, 0:24]}),
              SimpleNamespace(rows=slice(0, 2), x_at=(24, 40), device=cpu, x={"g": pred[0:2, 24:40]}),
              SimpleNamespace(rows=slice(2, 3), x_at=(0, 40), device=cpu, x={"g": pred[2:3]})]
    assert abs(float(X.head_softmax(pred, want, ok, GROUPS)) - float(X.split_head_softmax(pieces, "g", want, ok, GROUPS, cpu))) < 1e-6
    cmask = torch.ones(3, 6, dtype=torch.bool)
    cmask[1] = False
    assert abs(float(X.head_softmax(pred, want, ok, GROUPS, cmask))
               - float(X.split_head_softmax(pieces, "g", want, ok, GROUPS, cpu, cmask))) < 1e-6


def store(tmp_path, exclusive):
    bits = {f"{s}_{st}": k + 3 * j for j, st in enumerate(("plus", "minus")) for k, s in enumerate("abc")}
    lab = np.full(100, (1 << 0) | (1 << 4), dtype=np.uint8)
    lab.tofile(tmp_path / "labels.u8")
    (tmp_path / "labels.json").write_text(json.dumps(dict(
        genome="toy", total_bases=100, dtype="uint8", bits=bits, definition="d", labels_sha256="x",
        check={k: dict(sites=10) for k in bits}, **({"exclusive": exclusive} if exclusive else {}))))
    return X.open_store(tmp_path)


def test_a_label_store_reads_its_exclusive_groups(tmp_path):
    st = store(tmp_path, [["a_plus", "b_plus", "c_plus"], ["a_minus", "b_minus", "c_minus"]])
    assert st.exclusive == [[0, 1, 2], [3, 4, 5]]
    assert [g.tolist() for g in X.exclusive_groups(st)] == [[0, 1, 2], [3, 4, 5]]
    assert X.exclusive_groups(SimpleNamespace(primary=st))[1].tolist() == [3, 4, 5]


def test_a_store_without_groups_has_none_and_a_bad_group_is_refused(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert X.exclusive_groups(store(tmp_path / "a", None)) == []
    with pytest.raises(ValueError):
        store(tmp_path / "b", [["a_plus", "nope_plus"]])
