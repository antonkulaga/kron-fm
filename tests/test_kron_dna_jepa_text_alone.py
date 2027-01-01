"""``DescribedInput(text_alone=True)``: a track's description is its mapped text vector and nothing else."""
import torch

from kron_dna import jtrack as J


def _first(**kw):
    v = J.TrackVocab(["assay", "tissue"], dict(assay=[J.UNKNOWN, "a"], tissue=[J.UNKNOWN, "x", "y"]))
    return J.DescribedInput(v, 8, 16, text=5, **kw)


def test_text_alone_ignores_every_lookup_vector():
    torch.manual_seed(0)
    first = _first(text_alone=True)
    assert first.text_only and first.text_alone and first.text_record() == dict(width=5, only=True, alone=True)
    first.text_table = torch.randn(4, 5)
    a = first.describe(torch.tensor([[0, 0], [1, 2]]), torch.tensor([1, 1]))
    assert torch.allclose(a[0], a[1])                      # other fields, the same text: the same description
    b = first.describe(torch.tensor([[0, 0], [0, 0]]), torch.tensor([1, 2]))
    assert not torch.allclose(b[0], b[1])
    assert J.described_from(J.described_state(first)).text_alone


def test_without_the_switch_the_record_is_the_earlier_one():
    assert _first().text_record() == dict(width=5, only=False)
    assert _first(text_only=True).text_record() == dict(width=5, only=True)
