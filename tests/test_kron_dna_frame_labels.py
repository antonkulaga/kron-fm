"""prep_frame_labels.py on a synthetic genome: each coding base carries its place in its codon in the transcript's
direction, on both strands, across an intron and a gap between contigs, from the first coding row's phase; two
isoforms in different frames both mark a base; a window read on the other strand gives the partner channels; and
labels whose codons are stop codons as often as chance are refused."""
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
    "prep_frame_labels", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "prep_frame_labels.py")
FR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FR)

CODE = {b: i for i, b in enumerate("ACGT")}
#        chrom  type          start end   strand tid  phase   (1-based, inclusive, as a GTF gives them)
ROWS = [("chr1", "exon", 101, 400, "+", "t1", "."),
        ("chr1", "CDS", 151, 201, "+", "t1", "0"), ("chr1", "CDS", 301, 345, "+", "t1", "0"),
        ("chr1", "stop_codon", 346, 348, "+", "t1", "0"),
        ("chr1", "CDS", 1051, 1100, "-", "t2", "0"), ("chr1", "CDS", 1201, 1250, "-", "t2", "2"),
        ("chr1", "CDS", 152, 190, "+", "t3", "0"),               # an isoform of t1, one base out of its frame
        ("chr1", "CDS", 1701, 1760, "+", "t4", "."),             # behind the gap; no phase given
        ("chrM", "CDS", 11, 40, "+", "t5", "0"),                 # a chromosome the layout lacks
        # RefSeq's shared id for gene segments joined by rearrangement: unrelated rows, each read by its own phase
        ("chr1", "CDS", 2001, 2040, "+", "unknown_transcript_1", "0"),
        ("chr1", "CDS", 2101, 2140, "+", "unknown_transcript_1", "1"),
        ("chr1", "CDS", 2201, 2240, "-", "unknown_transcript_1", "0")]


def build(tmp_path, alphabet="ACG"):
    """Bases from ``alphabet``: without T neither strand reads a stop codon (the minus strand then has no A)."""
    rng = np.random.default_rng(0)
    seq = np.array([CODE[c] for c in rng.choice(list(alphabet), 3000)], dtype=np.uint8)
    g = tmp_path / "genome" / "toy"
    g.mkdir(parents=True)
    pieces = [(0, 1500, 0), (1600, 3000, 1500)]              # a gap (no layout) between two contigs
    np.concatenate([seq[a:b] for a, b, _ in pieces]).tofile(g / "bases.u8")
    pl.DataFrame(dict(chrom=["chr1", "chr1"], start=[0, 1600], end=[1500, 3000], offset=[0, 1500])).write_parquet(
        g / "contigs.parquet")
    gtf = tmp_path / "toy.gtf"
    gtf.write_text("".join(f"{c}\tX\t{t}\t{a}\t{b}\t.\t{st}\t{ph}\tgene_id \"g\"; transcript_id \"{tid}\";\n"
                           for c, t, a, b, st, tid, ph in ROWS))
    return g, gtf


def run(tmp_path, monkeypatch, **kw):
    g, gtf = build(tmp_path, **kw)
    monkeypatch.setattr(FR, "interim_dir", lambda *a: g)
    out = tmp_path / "labels"
    FR.main(out, name="toy", gtf=gtf, basic_only=False, chrom_prefix="", source="", split=None, most_stops=0.02)
    return out


def test_every_coding_base_has_its_place_in_the_codon(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch)
    st = X.open_store(out)
    assert st.kind == "binary" and st.labels.dtype == np.uint8
    assert st.ids == ["frame0_plus", "frame1_plus", "frame2_plus", "frame0_minus", "frame1_minus", "frame2_minus"]
    lab = st.window(0, 2900, 2900)
    place = lambda x, s: {k for k in range(3) if lab[x, st.ids.index(f"frame{k}_{s}")]}
    # t1 (plus): 150..200, then 300..347 (CDS and stop codon joined); t3 marks 151..189 one place earlier
    for x in range(150, 201):
        want = {(x - 150) % 3} | ({(x - 151) % 3} if 151 <= x < 190 else set())
        assert place(x, "plus") == want, x
    for x in range(300, 348):
        assert place(x, "plus") == {(51 + x - 300) % 3}, x
    assert not place(149, "plus") and not place(201, "plus") and not place(348, "plus") and not place(250, "plus")
    # t2 (minus): its first coding row is 1200..1249 with phase 2, so its first base (1249) is a codon's second
    for x in range(1200, 1250):
        assert place(x, "minus") == {(1 + 1249 - x) % 3}, x
    for x in range(1050, 1100):
        assert place(x, "minus") == {(1 + 50 + 1099 - x) % 3}, x
    assert not place(1250, "minus") and not place(1150, "minus") and not place(1220, "plus")
    # t4 lies behind the gap: chromosome 1700..1759 is layout 1600..1659
    assert all(place(1600 + i, "plus") == {i % 3} for i in range(60)) and not place(1660, "plus")
    # the shared id: chromosome 2000.. is layout 1900..; the second row starts one base before a codon (phase 1), and
    # the minus row is read from its own high end, not carried on from the plus rows
    assert all(place(1900 + i, "plus") == {i % 3} for i in range(40))
    assert all(place(2000 + i, "plus") == {(2 + i) % 3} for i in range(40))
    assert all(place(2139 - i, "minus") == {i % 3} for i in range(40)) and not place(2120, "plus")
    # the other strand: reversed, each _plus channel read as its _minus partner
    flip = st.window(0, 2900, 2900, flip=True)
    for k in range(3):
        p, m = st.ids.index(f"frame{k}_plus"), st.ids.index(f"frame{k}_minus")
        assert np.array_equal(flip[:, m], lab[::-1, p]) and np.array_equal(flip[:, p], lab[::-1, m])
    rec = json.loads((out / "labels.json").read_text())
    assert rec["check"]["codons"]["stop_codons"] == 0 and rec["check"]["codons"]["codons"] > 60
    assert rec["transcripts"] == 6 and rec["dtype"] == "uint8"
    assert sum(rec["check"][f"frame{k}_minus"]["sites"] for k in range(3)) == 140


def test_labels_that_read_stop_codons_at_chance_are_refused(tmp_path, monkeypatch):
    with pytest.raises(typer.Exit):
        run(tmp_path, monkeypatch, alphabet="ACGT")
    assert not (tmp_path / "labels" / "labels.u8").exists()


def test_the_phase_column_is_read_only_when_asked(tmp_path):
    from kron_dna.prep.features import read_features
    _, gtf = build(tmp_path)
    assert "phase" not in read_features(gtf).columns
    got = read_features(gtf, with_phase=True).filter(pl.col("tid") == "t2").sort("start0")["phase"].to_list()
    assert got == [0, 2] and read_features(gtf, with_phase=True).filter(pl.col("tid") == "t4")["phase"].to_list() == [-1]
