"""window_fasta.py: the benchmark windows as FASTA for a sequence-only gene finder, and its output moved back."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

spec = importlib.util.spec_from_file_location(
    "window_fasta", Path(__file__).parents[1] / "scripts" / "kron_dna" / "annot" / "window_fasta.py")
wf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wf)


def test_a_context_is_read_with_n_outside_the_assembly():
    contigs = pl.DataFrame(dict(chrom=["a", "a", "b"], start=[0, 12, 0], end=[8, 20, 8], offset=[0, 8, 16]))
    bases = np.arange(24, dtype=np.uint8) % 4
    got = wf.context_codes(contigs, bases, "a", -2, 22)
    assert got[:2].tolist() == [4, 4] and got[2:10].tolist() == bases[:8].tolist()
    assert got[10:14].tolist() == [4] * 4 and got[14:22].tolist() == bases[8:16].tolist() and got[22:].tolist() == [4, 4]


def test_found_genes_move_back_and_only_those_on_the_own_window_stay():
    win = {"w1": ("chr1", 1000, 1500, 1700)}
    lines = ["# a comment\n",
             'w1\tT\tgene\t501\t800\t.\t+\t.\tgene_id "g1";\n',
             'w1\tT\tCDS\t501\t560\t.\t+\t0\tgene_id "g1"; transcript_id "g1.t1";\n',      # chr1 1500-1560: on the window
             'w1\tT\texon\t701\t800\t.\t+\t.\tgene_id "g1"; transcript_id "g1.t1";\n',     # same transcript, beyond it
             'w1\tT\tCDS\t10\t90\t.\t-\t0\tgene_id "g2"; transcript_id "g2.t1";\n',        # in the context only
             "w1\tH\tCDS\t690\t700\t.\t-\t0\tID=x.cds;Parent=m1\n",                        # GFF3: its last base is 1699
             "w1\tH\tCDS\t701\t720\t.\t-\t0\tID=y.cds;Parent=m2\n",                        # starts at 1700: outside
             "w9\tT\tCDS\t1\t9\t.\t+\t0\tParent=z\n"]
    got = [l.rstrip("\n").split("\t") for l in wf.shifted(lines, win)]
    assert [(g[0], g[2], g[3], g[4], g[6]) for g in got] == [
        ("chr1", "CDS", "1501", "1560", "+"), ("chr1", "exon", "1701", "1800", "+"), ("chr1", "CDS", "1690", "1700", "-")]
    assert got[0][8] == 'gene_id "w1.g1.t1"; transcript_id "w1.g1.t1";' and "w1.m1" in got[2][8]
    assert (wf.shifted.kept, wf.shifted.dropped) == (2, 2)
