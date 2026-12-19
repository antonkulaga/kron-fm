"""The pure parts of scripts/kron_dna/finetune_mpra.py (the lentiMPRA fine-tuning harness, claim C4), on CPU."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "finetune_mpra", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "finetune_mpra.py")
FM = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FM)

# a toy chromosome: base i is i % 4 (A C G T A C ...), N outside 0..100
SEQ = np.arange(100) % 4


def codes(chrom: str, lo: int, hi: int) -> np.ndarray:
    out = np.full(hi - lo, 4, dtype=np.int64)
    a, b = max(lo, 0), min(hi, len(SEQ))
    if a < b:
        out[a - lo:b - lo] = SEQ[a:b]
    return out


def table(rows):
    return pl.DataFrame(rows, schema=["chrom", "start", "end", "strand"], orient="row")


def test_insert_pads_with_n_to_the_unit():
    x, span = FM.encode_elements(table([("chr1", 10, 15, "+"), ("chr1", 20, 23, "+")]), "insert", 0, 4, codes)
    assert x.shape == (2, 8)                                   # longest 5 bases, padded to a multiple of 4
    assert x[0, :5].tolist() == [2, 3, 0, 1, 2] and (x[0, 5:] == 4).all()
    assert x[1, :3].tolist() == [0, 1, 2] and (x[1, 3:] == 4).all()
    assert span.tolist() == [[0, 5], [0, 3]]


def test_genomic_centres_the_element_and_keeps_its_span():
    x, span = FM.encode_elements(table([("chr1", 40, 44, "+")]), "genomic", 16, 4, codes)
    lo = 42 - 8
    assert x[0].tolist() == codes("chr1", lo, lo + 16).tolist()
    assert span[0].tolist() == [40 - lo, 44 - lo]


def test_minus_strand_is_the_reverse_complement_with_mirrored_span():
    plus, sp = FM.encode_elements(table([("chr1", 40, 44, "+")]), "genomic", 16, 4, codes)
    minus, sm = FM.encode_elements(table([("chr1", 40, 44, "-")]), "genomic", 16, 4, codes)
    assert minus[0].tolist() == np.where(plus[0] < 4, 3 - plus[0], plus[0])[::-1].tolist()
    assert sm[0].tolist() == [16 - sp[0, 1], 16 - sp[0, 0]]
    ins, si = FM.encode_elements(table([("chr1", 10, 13, "-")]), "insert", 0, 4, codes)
    assert ins[0, 0] == 4 and ins[0, 1:].tolist() == [3 - SEQ[12], 3 - SEQ[11], 3 - SEQ[10]]   # the padded row
    assert si[0].tolist() == [1, 4]                                                               # is reversed whole


def test_revcomp_matches_encode_and_is_its_own_inverse():
    x, span = FM.encode_elements(table([("chr1", 40, 44, "+"), ("chr1", 30, 37, "+")]), "genomic", 16, 4, codes)
    xm, sm = FM.encode_elements(table([("chr1", 40, 44, "-"), ("chr1", 30, 37, "-")]), "genomic", 16, 4, codes)
    xt, st = torch.from_numpy(x), torch.from_numpy(span)
    xr, sr = FM.revcomp(xt, st)
    assert xr.tolist() == xm.tolist() and sr.tolist() == sm.tolist()
    x2, s2 = FM.revcomp(xr, sr)
    assert torch.equal(x2, xt) and torch.equal(s2, st)


def test_head_pools_only_the_span():
    torch.manual_seed(0)
    head = FM.Head(3)
    feats = torch.zeros(2, 3, 8)
    feats[0, :, 2:5] = 1.0                                     # inside row 0's span
    feats[0, :, 6:] = 100.0                                    # outside it: must not count
    feats[1, :, :] = 1.0
    span = torch.tensor([[2, 5], [0, 8]])
    out = head(feats, span)
    assert torch.allclose(out[0], out[1])                      # both pool to a mean of 1 over their span


def test_decoder_params_refuses_a_model_without_a_decoder():
    m = torch.nn.Module()
    m.core = torch.nn.Linear(2, 2)
    with pytest.raises(SystemExit):
        FM.decoder_params(m)
    m.up = torch.nn.Linear(2, 2)
    assert len(FM.decoder_params(m)) == 2                     # up.weight, up.bias
