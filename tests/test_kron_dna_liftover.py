"""liftover.py: hg19 -> hg38 from a chain file, with the refusals that keep a lifted copy-number call
honest. The tests are built on synthetic chains whose arithmetic can be checked by hand, plus one block of
the real file."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "liftover", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "liftover.py")
LO = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LO)

# one chain, three blocks: hg19 chr1 100..200 -> hg38 chr1 1100..1200, then a 10-base target gap and a
# 20-base query gap, then 50 more bases, then the final block written with size alone
CHAIN = """chain 1000 chr1 1000 + 100 400 chr1 2000 + 1100 1400 1
100\t10\t20
50\t5\t5
30
"""


def write(tmp_path, text=CHAIN, name="c.chain"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_the_blocks_are_read_with_the_gaps_applied_to_each_side(tmp_path):
    ch = LO.load_chain(write(tmp_path))
    # t advances size+dt and q advances size+dq, each from its own running position: after block 1
    # t = 100+100+10 = 210 and q = 1100+100+20 = 1220; after block 2 t = 210+50+5 = 265 and
    # q = 1220+50+5 = 1275. (My first draft of this test had 1245 and the parser was right.)
    assert ch["chr1"] == [(100, 200, "chr1", 1100),
                          (210, 260, "chr1", 1220),
                          (265, 295, "chr1", 1275)]


def test_a_point_maps_by_its_offset_inside_its_block(tmp_path):
    ch = LO.load_chain(write(tmp_path))
    assert LO.map_point(ch, "chr1", 100) == ("chr1", 1100)
    assert LO.map_point(ch, "chr1", 150) == ("chr1", 1150)
    assert LO.map_point(ch, "chr1", 199) == ("chr1", 1199)
    assert LO.map_point(ch, "chr1", 210) == ("chr1", 1220)
    assert LO.map_point(ch, "chr1", 294) == ("chr1", 1304)      # 1275 + (294 - 265)


def test_a_point_in_a_gap_or_off_the_end_is_refused(tmp_path):
    ch = LO.load_chain(write(tmp_path))
    assert LO.map_point(ch, "chr1", 200) is None          # first base of the target gap
    assert LO.map_point(ch, "chr1", 209) is None
    assert LO.map_point(ch, "chr1", 99) is None
    assert LO.map_point(ch, "chr1", 295) is None
    assert LO.map_point(ch, "chr2", 150) is None


def test_an_interval_inside_one_block_keeps_its_length(tmp_path):
    ch = LO.load_chain(write(tmp_path))
    got = LO.map_interval(ch, "chr1", 120, 180)
    assert got == ("chr1", 1120, 1180) and got[2] - got[1] == 60


def test_an_interval_that_spans_a_gap_is_refused_rather_than_stretched(tmp_path):
    """The refusal the caller depends on. 150..250 covers two blocks with a gap between; a lift that
    returned 1150..1260 would be 110 bases standing for 100 and would quietly include bases the call
    never covered — which is how a locus ends up inside a 'normal' segment it does not belong to."""
    ch = LO.load_chain(write(tmp_path))
    assert LO.map_interval(ch, "chr1", 150, 250) is None
    assert LO.map_interval(ch, "chr1", 190, 215) is None
    assert LO.map_interval(ch, "chr1", 120, 180) is not None       # the same chain, within one block


def test_an_empty_or_inverted_interval_is_refused(tmp_path):
    ch = LO.load_chain(write(tmp_path))
    assert LO.map_interval(ch, "chr1", 150, 150) is None
    assert LO.map_interval(ch, "chr1", 180, 120) is None


def test_a_chain_onto_another_chromosome_is_followed_and_one_on_the_minus_strand_is_not(tmp_path):
    text = ("chain 900 chr5 1000 + 10 60 chr7 2000 + 500 550 2\n50\n"
            "chain 800 chr6 1000 + 10 60 chr6 2000 - 500 550 3\n50\n")
    ch = LO.load_chain(write(tmp_path, text, "d.chain"))
    assert LO.map_interval(ch, "chr5", 20, 30) == ("chr7", 510, 520), "a cross-chromosome chain is fine"
    assert "chr6" not in ch, "a minus-strand query chain is dropped, not reversed"


def test_only_the_wanted_chromosomes_are_kept(tmp_path):
    text = "chain 9 chr1 100 + 0 50 chr1 100 + 0 50 1\n50\n" "chain 9 chr2 100 + 0 50 chr2 100 + 0 50 2\n50\n"
    ch = LO.load_chain(write(tmp_path, text, "e.chain"), want={"chr2"})
    assert set(ch) == {"chr2"}


def test_lift_bed_carries_the_extra_fields_and_hands_back_what_it_refused(tmp_path):
    ch = LO.load_chain(write(tmp_path))
    rows = [("chr1", 120, 180, "normal"), ("chr1", 150, 250, "amp"), ("chrX", 1, 2, "het.del")]
    lifted, refused = LO.lift_bed(ch, rows)
    assert lifted == [("chr1", 1120, 1180, "normal")]
    assert refused == [("chr1", 150, 250, "amp"), ("chrX", 1, 2, "het.del")]


def test_the_real_chain_file_s_first_block_reads_as_its_header_says():
    """One block of the file we actually hold, so the parser is checked against the real thing and not only
    against chains this test wrote."""
    # The chain file is data, not code, so it is found beside the clone rather than named by an absolute
    # path: a public file should not carry one machine's account or layout. KRON_DNA_CHAIN overrides.
    p = Path(os.environ.get("KRON_DNA_CHAIN") or
             Path(__file__).resolve().parents[2] / "kron-fm/data/input/eval/vexseq/hg19ToHg38.over.chain.gz")
    if not p.exists():
        import pytest
        pytest.skip("the hg19->hg38 chain is not in this clone")
    ch = LO.load_chain(p, want={"chr1"})
    first = ch["chr1"][0]
    assert first[0] == 10000 and first[1] == 10000 + 167376 and first[2] == "chr1" and first[3] == 10000
    assert LO.map_point(ch, "chr1", 10000) == ("chr1", 10000)
    assert all(b[0] < b[1] for b in ch["chr1"])
    assert all(a[1] <= b[0] for a, b in zip(ch["chr1"], ch["chr1"][1:])), "blocks do not overlap"


def test_a_uniform_span_lifts_by_its_ends_where_an_exact_interval_cannot(tmp_path):
    """Why map_span exists. A copy-number call can be 100 Mb long and still carry one value, so no aligned
    block contains it and map_interval must refuse it — while its edges are all that carry information,
    every base inside having the same call. map_span lifts the edges and checks the length."""
    ch = LO.load_chain(write(tmp_path))
    assert LO.map_interval(ch, "chr1", 150, 250) is None
    got = LO.map_span(ch, "chr1", 150, 250, tol=0.5)
    assert got is not None and got[0] == "chr1"


def test_a_span_whose_length_changed_too_much_is_refused(tmp_path):
    """The length check standing in for the interior: a segment rearranged between assemblies does not come
    back the same size. 150..250 is 100 target bases and lifts to 110 query bases, because the query
    gap (20) is wider than the target gap (10) — a 10 % change."""
    ch = LO.load_chain(write(tmp_path))
    assert LO.map_span(ch, "chr1", 150, 250, tol=0.5) == ("chr1", 1150, 1260)
    assert LO.map_span(ch, "chr1", 150, 250, tol=0.01) is None, "10 % is outside a 1 % tolerance"
    assert LO.map_span(ch, "chr1", 120, 180, tol=0.0) == ("chr1", 1120, 1180), "no gap, no length change"


def test_a_span_whose_ends_land_on_different_chromosomes_is_refused(tmp_path):
    text = ("chain 9 chr1 500 + 0 50 chr1 500 + 0 50 1\n50\n"
            "chain 9 chr1 500 + 100 150 chr2 500 + 100 150 2\n50\n")
    ch = LO.load_chain(write(tmp_path, text, "f.chain"))
    assert LO.map_span(ch, "chr1", 10, 120, tol=1.0) is None


def test_lift_bed_uniform_uses_the_span_rule(tmp_path):
    ch = LO.load_chain(write(tmp_path))
    rows = [("chr1", 150, 250, "normal")]
    assert LO.lift_bed(ch, rows)[1] == rows, "the exact rule refuses it"
    lifted, refused = LO.lift_bed(ch, rows, uniform=True, tol=0.5)
    assert lifted == [("chr1", 1150, 1260, "normal")] and refused == []


def test_projection_returns_every_aligned_piece_and_counts_what_it_could_not_call(tmp_path):
    """The rule for a long call: intersect it with each aligned block instead of lifting it whole. The
    106.9 Mb `normal` segment then contributes its aligned interior, which neither map_interval nor
    map_span could manage."""
    ch = LO.load_chain(write(tmp_path))
    pieces, uncalled = LO.project(ch, "chr1", 150, 250)
    assert pieces == [("chr1", 1150, 1200), ("chr1", 1220, 1260)]
    assert uncalled == 10, "the 10-base target gap at 200..210 is reported, not silently spanned"
    assert sum(b - a for _, a, b in pieces) + uncalled == 250 - 150


def test_projection_of_a_whole_chain_keeps_every_block(tmp_path):
    ch = LO.load_chain(write(tmp_path))
    pieces, uncalled = LO.project(ch, "chr1", 0, 1000)
    assert pieces == [("chr1", 1100, 1200), ("chr1", 1220, 1270), ("chr1", 1275, 1305)]
    assert uncalled == 1000 - (100 + 50 + 30)


def test_a_cancelling_indel_passes_the_length_tolerance_and_is_caught_by_projection(tmp_path):
    """astra's objection to the tolerance, as code (652241495). Here a 20-base target gap and a 20-base
    query gap cancel: the span's ends line up and its length is unchanged, so any tolerance accepts it —
    while 20 target bases in the middle have no alignment at all. Projection reports them as uncalled."""
    text = "chain 9 chr1 1000 + 0 220 chr1 1000 + 0 220 1\n100\t20\t20\n100\n"
    ch = LO.load_chain(write(tmp_path, text, "g.chain"))
    assert LO.map_span(ch, "chr1", 0, 220, tol=0.0) == ("chr1", 0, 220), "the length is exactly preserved"
    pieces, uncalled = LO.project(ch, "chr1", 0, 220)
    assert uncalled == 20 and pieces == [("chr1", 0, 100), ("chr1", 120, 220)]


def test_projection_of_an_empty_interval_or_an_unknown_chromosome(tmp_path):
    ch = LO.load_chain(write(tmp_path))
    assert LO.project(ch, "chr1", 150, 150) == ([], 0)
    assert LO.project(ch, "chrZ", 0, 90) == ([], 90)
