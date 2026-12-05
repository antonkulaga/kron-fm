"""genes_eval.hmm_exons: the fixed frame-aware decoder returns exact coding exons from blurred calls, on both
strands; a stop codon in frame cannot sit inside an exon; frame logits and an alignment hint are read."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "genes_eval", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "genes_eval.py")
GE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(GE)

L = 600
CODE = {b: i for i, b in enumerate("ACGT")}


def gene():
    """A plus-strand gene on a background of C: ATG at 100, exon to 160, intron GT..AG to 260, exon to the stop
    TAA ending at 323. Calls are blurred by 5 to 10 bases at every exon end; the splice head marks both sites."""
    seq = ["C"] * L
    seq[100:160] = list("ATG" + "GCC" * 19)
    seq[160:162], seq[258:260] = "GT", "AG"
    seq[260:323] = list("GCC" * 20 + "TAA")
    cds = np.full((1, L), -5.0, np.float32)
    cds[0, 93:168], cds[0, 252:331] = 5, 5
    intron = np.full((1, L), -5.0, np.float32)
    intron[0, 155:266] = 5
    sites = np.full((1, L, 4), -9.0, np.float32)
    sites[0, 160, 0], sites[0, 259, 1] = 9, 9                 # donor = the intron's first base, acceptor = its last
    frame = np.full((1, L, 3), -5.0, np.float32)
    for a, b, first in ((100, 160, 0), (260, 323, 0)):
        for x in range(a, b):
            frame[0, x, (first + x - a) % 3] = 5
    return np.array([[CODE[c] for c in seq]], np.uint8), cds, intron, sites, frame


EXONS = {(0, 100, 160), (0, 260, 323)}


def decode(*a, **k):
    """The made-up logits are honest probabilities: nothing to take off them, no clip, no cost per exon; a site's
    logit counts once."""
    return GE.hmm_exons(*a, **dict(dict(shift=dict(cds=0.0, intron=0.0, site=0.0), clip=None, exon_cost=0.0, site=1.0), **k))


def test_the_defaults_take_the_shift_off_and_still_find_the_gene():
    seq, cds, intron, sites, frame = gene()
    up = (cds + GE.HMM_SHIFT["cds"], intron + GE.HMM_SHIFT["intron"], sites + GE.HMM_SHIFT["site"])
    assert GE.hmm_exons(*up, "plus", seq) == decode(cds, intron, sites, "plus", seq) == EXONS
    # a cost per exon removes a short stretch between two fair sites that the calls barely support
    assert decode(cds, intron, sites, "plus", seq, exon_cost=1000.0) == set()


def test_exact_exons_from_blurred_calls_on_both_strands():
    seq, cds, intron, sites, frame = gene()
    assert decode(cds, intron, sites, "plus", seq) == EXONS
    assert decode(cds, intron, sites, "plus", seq, frame=frame) == EXONS
    # the same gene on the minus strand: the reverse complement, each array reversed, the minus site channels
    rc = (3 - seq)[:, ::-1].copy()
    s2 = np.full_like(sites, -9.0)
    s2[..., 2], s2[..., 3] = sites[:, ::-1, 0], sites[:, ::-1, 1]
    got = decode(cds[:, ::-1].copy(), intron[:, ::-1].copy(), s2, "minus", rc, frame=frame[:, ::-1].copy())
    assert got == {(0, L - b, L - a) for _, a, b in EXONS}
    assert decode(np.full((1, L), -5.0, np.float32), np.full((1, L), -5.0, np.float32), sites, "plus", seq) == set()


def test_a_stop_codon_in_frame_cannot_stay_inside_an_exon():
    seq, cds, intron, sites, frame = gene()
    seq[0, 130:133] = [CODE[c] for c in "TAA"]                # codon 10 of the first exon
    got = decode(cds, intron, sites, "plus", seq)
    assert (0, 100, 160) not in got
    for _, a, b in got:                                       # no returned exon reads through it in the gene's frame
        assert not (a <= 130 and b > 133 and (130 - a) % 3 == 0 and a == 100)


def test_frame_logits_and_an_alignment_hint_are_read():
    seq, cds, intron, sites, frame = gene()
    weak = np.where(cds > 0, np.float32(-0.5), cds)           # the head is unsure of every coding base
    assert decode(weak, intron, sites, "plus", seq) != EXONS
    hint = np.zeros((1, L), bool)
    hint[0, 100:160], hint[0, 260:323] = True, True
    assert decode(weak, intron, sites, "plus", seq, hint=hint) == EXONS
    # frame logits that put the first exon one place off cost that exon its support
    off = frame.copy()
    off[0, 100:160] = np.roll(frame[0, 100:160], 1, axis=-1)
    right = decode(weak, intron, sites, "plus", seq, frame=frame, frame_w=3.0)
    assert decode(weak, intron, sites, "plus", seq, frame=off, frame_w=3.0) != right


def test_a_frame_head_that_says_nothing_changes_nothing():
    """Frame logits equal on the three places, however high (the loss's class weight lifts all three alike), leave
    the decoder where it is without them; before, they were a penalty on every coding state."""
    seq, cds, intron, sites, frame = gene()
    for level in (0.0, 5.0, -5.0):
        flat = np.full_like(frame, level)
        assert decode(cds, intron, sites, "plus", seq, frame=flat) == EXONS
    lifted = frame + 3.0                                      # a common shift cancels
    assert decode(cds, intron, sites, "plus", seq, frame=lifted) == EXONS
