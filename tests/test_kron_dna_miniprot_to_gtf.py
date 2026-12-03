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
