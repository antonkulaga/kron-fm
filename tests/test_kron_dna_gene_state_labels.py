"""prep_gene_state_labels.py on a synthetic genome: one transcript per locus (the longer CDS), one state per base
and strand, the codon place carried across introns on both strands, starts and stops only where the CDS is whole,
the store readable as a one-hot label store, and labels on the wrong strand refused."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import typer

from kron_dna import xheads as X

spec = importlib.util.spec_from_file_location(
    "prep_gene_state_labels", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "prep_gene_state_labels.py")
GS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(GS)
CODE = {b: i for i, b in enumerate("ACGT")}
RC = str.maketrans("ACGT", "TGCA")


def genome():
    """3,000 bases without T on the plus strand outside what is written in (so no stop codon by chance on plus);
    t1 on plus: ATG.. 150..200 | intron 201..299 | 300..347 with its stop; t2 on minus, two rows, phase 2 at its
    start (not a whole start); t3 a shorter isoform of t1 (dropped); t4 behind the gap."""
    rng = np.random.default_rng(0)
    seq = rng.choice(list("ACG"), 3000)
    put = lambda at, s: seq.__setitem__(slice(at, at + len(s)), list(s))
    put(150, "ATG"); put(201, "GT"); put(298, "AG"); put(345, "TAA")
    # t2, minus: rows 1200..1249 (first, phase 2) and 1050..1099; the intron 1100..1199 begins (5') at 1199 going down
    put(1198, "GT".translate(RC)[::-1])                       # minus-strand GT right after the donor base 1200
    return seq


ROWS = [("chr1", "CDS", 151, 201, "+", "t1", "0"), ("chr1", "CDS", 301, 345, "+", "t1", "0"),
        ("chr1", "stop_codon", 346, 348, "+", "t1", "0"),
        ("chr1", "CDS", 1051, 1100, "-", "t2", "0"), ("chr1", "CDS", 1201, 1250, "-", "t2", "2"),
        ("chr1", "CDS", 152, 190, "+", "t3", "0"),
        ("chr1", "CDS", 1701, 1760, "+", "t4", "0"),
        ("chr1", "CDS", 2001, 2040, "+", "unknown_transcript_1", "0")]


def build(tmp_path, rows=ROWS):
    seq = np.array([CODE[c] for c in genome()], dtype=np.uint8)
    g = tmp_path / "genome" / "toy"
    g.mkdir(parents=True)
    pieces = [(0, 1500, 0), (1600, 3000, 1500)]
    np.concatenate([seq[a:b] for a, b, _ in pieces]).tofile(g / "bases.u8")
    pl.DataFrame(dict(chrom=["chr1", "chr1"], start=[0, 1600], end=[1500, 3000], offset=[0, 1500])).write_parquet(
        g / "contigs.parquet")
    gtf = tmp_path / "toy.gtf"
    gtf.write_text("".join(f"{c}\tX\t{t}\t{a}\t{b}\t.\t{st}\t{ph}\tgene_id \"g\"; transcript_id \"{tid}\";\n"
                           for c, t, a, b, st, tid, ph in rows))
    return g, gtf


def run(tmp_path, monkeypatch, rows=ROWS, least_donors=0.9):
    g, gtf = build(tmp_path, rows)
    monkeypatch.setattr(GS, "interim_dir", lambda *a: g)
    out = tmp_path / "labels"
    GS.main(out, name="toy", gtf=gtf, basic_only=False, chrom_prefix="", source="", split=None, least_donors=least_donors)
    return out


def test_one_state_per_base_and_strand(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch)
    st = X.open_store(out)
    assert st.kind == "binary" and st.labels.dtype == np.uint32 and len(st.ids) == 30
    lab = st.window(0, 2900, 2900)
    assert (lab[:, :15].sum(1) == 1).all() and (lab[:, 15:].sum(1) == 1).all()          # one-hot per strand
    state = lambda x, s: GS.STATES[int(np.argmax(lab[x, :15] if s == "plus" else lab[x, 15:]))]
    # t1: start at 150, exon places on, donor at 200 (place 51 - 1 = 50 % 3 = 2), intron 201..299 named by the place
    # of the base after it (51 % 3 = 0), acceptor at 300, stop at 347
    assert state(150, "plus") == "start" and state(151, "plus") == "exon1" and state(152, "plus") == "exon2"
    assert state(153, "plus") == "exon0" and state(200, "plus") == "donor2"
    assert {state(x, "plus") for x in range(201, 300)} == {"intron0"}
    assert state(300, "plus") == "acceptor0" and state(301, "plus") == "exon1" and state(347, "plus") == "stop"
    assert state(346, "plus") == "exon1" and state(348, "plus") == "intergenic" and state(149, "plus") == "intergenic"
    assert state(170, "minus") == "intergenic"
    # t3 (39 coding bases inside t1's span) is dropped: nothing of its frame shows
    assert state(160, "plus") == f"exon{(160 - 150) % 3}"
    # t2, minus, phase 2 at its first base 1249: place 1 there, no start state; donor at 1200; intron 1100..1199 by
    # the place of 1099; acceptor at 1099; its last base 1050 ends a codon: (1 + 100) % 3 == 2 -> not whole, no stop
    assert state(1249, "minus") == "exon1" and state(1248, "minus") == "exon2"
    assert state(1200, "minus") == f"donor{(1 + 49) % 3}"
    assert {state(x, "minus") for x in range(1100, 1200)} == {f"intron{(1 + 50) % 3}"}
    assert state(1099, "minus") == f"acceptor{(1 + 50) % 3}" and state(1050, "minus") == f"exon{(1 + 99) % 3}"
    assert state(1250, "minus") == "intergenic" and state(1220, "plus") == "intergenic"
    # t4 behind the gap (chromosome 1700..1759 = layout 1600..1659): a whole CDS of one row
    assert state(1600, "plus") == "start" and state(1659, "plus") == "stop" and state(1660, "plus") == "intergenic"
    # the shared rearrangement id is left out (chromosome 2000.. = layout 1900..)
    assert state(1910, "plus") == "intergenic"
    # the other strand: reversed, partners exchanged
    flip = st.window(0, 2900, 2900, flip=True)
    assert np.array_equal(flip[:, 15:], lab[::-1, :15]) and np.array_equal(flip[:, :15], lab[::-1, 15:])
    rec = json.loads((out / "labels.json").read_text())
    assert rec["exclusive"][0][0] == "intergenic_plus" and len(rec["exclusive"]) == 2 and len(rec["exclusive"][1]) == 15
    assert rec["transcripts"] == 4 and rec["kept_transcripts"] == 3
    r = rec["check"]["reading"]
    assert r["donors"] == 2 and r["donors_gt"] == 2 and r["starts"] == 2 and r["starts_atg"] == 1
    assert r["stops"] == 2 and r["stops_stop"] == 1 and r["codon_stops"] == 0
    assert sum(rec["check"][k]["sites"] for k in rec["exclusive"][0]) == 2900


def test_labels_on_the_wrong_strand_are_refused(tmp_path, monkeypatch):
    rows = [(c, t, a, b, "-" if st == "+" else "+", tid, ph) for c, t, a, b, st, tid, ph in ROWS]
    with pytest.raises(typer.Exit):
        run(tmp_path, monkeypatch, rows)
    assert not (tmp_path / "labels" / "labels.u32").exists()


def test_the_longer_of_two_overlapping_transcripts_stays():
    ch = [dict(tid="a", chrom="c", strand="+", lo=10, hi=100, coding=30, parts=[]),
          dict(tid="b", chrom="c", strand="+", lo=50, hi=400, coding=90, parts=[]),
          dict(tid="c", chrom="c", strand="-", lo=50, hi=400, coding=20, parts=[]),
          dict(tid="d", chrom="c", strand="+", lo=400, hi=500, coding=60, parts=[])]
    assert sorted(c["tid"] for c in GS.one_per_locus(ch)) == ["b", "c", "d"]
