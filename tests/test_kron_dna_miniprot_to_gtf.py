"""miniprot_to_gtf.py: a protein alignment's rows as exons the label builder reads."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "miniprot_to_gtf", Path(__file__).parents[1] / "scripts" / "kron_dna" / "annot" / "miniprot_to_gtf.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

GFF = """##gff-version 3
##PAF\tP1\t100
c1\tminiprot\tmRNA\t101\t406\t500\t+\t.\tID=MP1;Rank=1;Identity=0.9000;Positive=0.95;Target=P1 1 100
c1\tminiprot\tCDS\t101\t200\t200\t+\t0\tParent=MP1;Rank=1;Identity=0.9
c1\tminiprot\tCDS\t301\t403\t300\t+\t2\tParent=MP1;Rank=1;Identity=0.9
c1\tminiprot\tstop_codon\t404\t406\t0\t+\t0\tParent=MP1;Rank=1
c1\tminiprot\tmRNA\t901\t960\t80\t-\t.\tID=MP2;Rank=2;Identity=0.9500;Target=P1 1 20
c1\tminiprot\tCDS\t901\t960\t80\t-\t0\tParent=MP2;Rank=2
c2\tminiprot\tmRNA\t11\t70\t60\t-\t.\tID=MP3;Rank=1;Identity=0.3000;Target=P2 1 20
c2\tminiprot\tCDS\t11\t70\t60\t-\t0\tParent=MP3;Rank=1
"""


def rows(**kw):
    return [l.rstrip("\n").split("\t") for l in M.convert(GFF.splitlines(True), **kw)]


def test_exons_join_the_stop_codon_and_second_places_are_left_out():
    r = rows()
    assert M.convert.kept == 2 and M.convert.dropped == 1
    mp1 = [x for x in r if 'transcript_id "MP1"' in x[8]]
    assert [(x[2], int(x[3]), int(x[4])) for x in mp1 if x[2] == "exon"] == [("exon", 101, 200), ("exon", 301, 406)]
    assert sorted(x[2] for x in mp1) == ["CDS", "CDS", "exon", "exon", "stop_codon"]
    assert all('gene_id "P1"' in x[8] and x[6] == "+" for x in mp1)
    assert not any("MP2" in x[8] for x in r) and any("MP3" in x[8] and x[6] == "-" for x in r)


def test_identity_and_rank_filters():
    assert not any("MP3" in x[8] for x in rows(min_identity=0.5))
    assert any("MP2" in x[8] for x in rows(rank=2))


POOL = """##gff-version 3
c1\tminiprot\tmRNA\t101\t406\t500\t+\t.\tID=A;Rank=1;Identity=0.9;Target=human1 1 100
c1\tminiprot\tCDS\t101\t200\t200\t+\t0\tParent=A;Rank=1
c1\tminiprot\tCDS\t301\t403\t300\t+\t2\tParent=A;Rank=1
c1\tminiprot\tstop_codon\t404\t406\t0\t+\t0\tParent=A;Rank=1
c1\tminiprot\tmRNA\t150\t380\t700\t+\t.\tID=B;Rank=1;Identity=0.95;Target=frog1 1 90
c1\tminiprot\tCDS\t150\t200\t300\t+\t0\tParent=B;Rank=1
c1\tminiprot\tCDS\t301\t380\t400\t+\t0\tParent=B;Rank=1
c1\tminiprot\tmRNA\t210\t290\t90\t+\t.\tID=C;Rank=1;Identity=0.8;Target=fish1 1 27
c1\tminiprot\tCDS\t210\t290\t90\t+\t0\tParent=C;Rank=1
c1\tminiprot\tmRNA\t120\t180\t60\t-\t.\tID=D;Rank=1;Identity=0.7;Target=fish2 1 20
c1\tminiprot\tCDS\t120\t180\t60\t-\t0\tParent=D;Rank=1
c2\tminiprot\tmRNA\t101\t200\t10\t+\t.\tID=E;Rank=1;Identity=0.6;Target=fish3 1 33
c2\tminiprot\tCDS\t101\t200\t10\t+\t0\tParent=E;Rank=1
"""


def test_per_locus_keeps_the_best_alignment_among_those_sharing_coding_bases():
    ids = lambda **kw: {x[8].split('transcript_id "')[1].split('"')[0]
                        for x in (l.rstrip("\n").split("\t") for l in M.convert(POOL.splitlines(True), **kw))}
    assert ids() == {"A", "B", "C", "D", "E"}
    # A and B share coding bases on one strand: the higher score (B) stays. C lies in their intron, D on the other
    # strand, E on another contig: all three stay.
    assert ids(per_locus=True) == {"B", "C", "D", "E"}
    assert (M.convert.kept, M.convert.crowded, M.convert.dropped) == (4, 1, 0)


def test_per_locus_is_greedy_from_the_best_down():
    chain = """c1\tminiprot\tmRNA\t1\t100\t50\t+\t.\tID=X;Rank=1;Target=p1 1 33
c1\tminiprot\tCDS\t1\t100\t50\t+\t0\tParent=X;Rank=1
c1\tminiprot\tmRNA\t90\t200\t80\t+\t.\tID=Y;Rank=1;Target=p2 1 37
c1\tminiprot\tCDS\t90\t200\t80\t+\t0\tParent=Y;Rank=1
c1\tminiprot\tmRNA\t190\t300\t60\t+\t.\tID=Z;Rank=1;Target=p3 1 37
c1\tminiprot\tCDS\t190\t300\t60\t+\t0\tParent=Z;Rank=1
c1\tminiprot\tmRNA\t201\t300\t40\t+\t.\tID=W;Rank=1;Target=p4 1 33
c1\tminiprot\tCDS\t201\t300\t40\t+\t0\tParent=W;Rank=1
"""
    got = {l.split('transcript_id "')[1].split('"')[0] for l in M.convert(chain.splitlines(True), per_locus=True)}
    # Y (best) stays and removes X and Z, which each share bases with it; W touches only Z, which is gone, so it stays.
    assert got == {"Y", "W"}
