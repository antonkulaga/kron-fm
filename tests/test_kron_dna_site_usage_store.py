"""prep_site_usage_store: usage at the splice site itself, unused motifs that transcripts pass over as zeros."""
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

spec = importlib.util.spec_from_file_location(
    "prep_site_usage_store", Path(__file__).parents[1] / "scripts" / "kron_dna" / "prep_site_usage_store.py")
SU = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SU)
CODE = {b: i for i, b in enumerate("ACGT")}


def codes(seq: str) -> np.ndarray:
    return np.array([CODE.get(b, 4) for b in seq], dtype=np.uint8)


def test_candidates_are_the_bases_a_label_store_marks_on_both_strands():
    #          0123456789012345678
    c = SU.candidates(codes("TTGTAAAGTTACTTCTGCA"))
    assert c["donor_plus"].tolist() == [2, 7, 16]            # the G of GT (2, 7) and of GC (16)
    assert c["acceptor_plus"].tolist() == [7]                # the G of AG
    assert c["donor_minus"].tolist() == [11, 17]             # the C of AC and of GC: a minus intron ends there
    assert c["acceptor_minus"].tolist() == [11, 14]          # the C of CT: a minus intron starts there


def test_a_used_site_gets_its_usage_and_a_passed_over_motif_a_zero():
    #      an intron on the plus strand: first base 11 (1-based), last 30; a second, shorter one from the same donor
    seq = list("A" * 60)
    seq[10:12] = "GT"                                        # donor at 0-based 10
    seq[28:30] = "AG"                                        # acceptor at 29 (the long intron's last base)
    seq[18:20] = "AG"                                        # acceptor at 19 (the short intron's)
    seq[22:24] = "GT"                                        # an unused donor motif inside the long intron: 22
    seq[40:42] = "GT"                                        # a motif no read passes over
    bases = codes("".join(seq))
    tissue = lambda long, short: pl.DataFrame(dict(start=[11, 11], end=[30, 20], strand=["+", "+"], reads=[long, short]))
    GJ = SU.gj()
    v, note = SU.chromosome([tissue(90, 10), tissue(30, 30), tissue(2, 1)], lambda lo, hi: bases[lo:hi], 60, GJ,
                            min_reads=10, min_cover=50, share=1.0)
    got = {(SU.CLASSES[c], p): (round(a, 3), round(b, 3)) for c, p, a, b in v.iter_rows()}
    assert got[("donor_plus", 10)] == (1.0, 1.0)             # every read crossing it uses it
    assert got[("acceptor_plus", 29)] == (1.0, 1.0)          # nothing passes over the long intron's end
    assert got[("acceptor_plus", 19)] == (0.5, 0.3)          # short over short + long: .1 and .5 (the third tissue
    assert got[("donor_plus", 22)] == (0.0, 0.0)             # has too few reads); unused, 122 reads pass over it
    assert ("donor_plus", 40) not in got                     # nothing covers it: unknown
    assert note["with_motif"]["donor_plus"] == 1.0 and note["decoys"]["donor_plus"] == 1
    v2, _ = SU.chromosome([tissue(20, 10)], lambda lo, hi: bases[lo:hi], 60, GJ, min_reads=10, min_cover=50, share=1.0)
    assert not (v2["vmax"] == 0).any()                       # too few reads pass over the decoy to call it unused


def test_the_kept_share_is_fixed_by_position():
    pos = np.arange(100000)
    k = SU.kept(pos, 0.125)
    assert abs(k.mean() - 0.125) < 0.01 and np.array_equal(k, SU.kept(pos, 0.125)) and SU.kept(pos, 1.0).all()
