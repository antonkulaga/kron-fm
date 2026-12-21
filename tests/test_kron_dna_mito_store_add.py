"""mito_store_add.py: which found sequences enter the store, the checks on each, and the row it becomes."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "mito_store_add", Path(__file__).parents[1] / "scripts" / "kron_dna" / "mito_store_add.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)


def row(**kw):
    base = dict(genome="frog_x", role="target", species="Rana x", verdict="whole", contig="NW_1.1", length="16000",
                unit="", n_genes="12", missing="ATP8", identity="0.8", frameshifts="0", stops="0", bait_distance="family")
    base["class"] = "Amphibia"
    return dict(base, **kw)


def test_only_targets_judged_whole_enter_never_a_control_a_long_or_a_damaged_one():
    found = [row(), row(genome="b", verdict="whole, one unit of a repeat"), row(genome="c", verdict="long"),
             row(genome="d", verdict="damaged"), row(genome="e", verdict="fragment"), row(genome="f", verdict="none"),
             row(genome="g", role="control")]
    assert [r["genome"] for r in ms.taken_rows(found)] == ["frog_x", "b"]


def test_a_fasta_must_hold_one_record_and_gives_its_name_and_upper_case_sequence():
    assert ms.read_fasta_one(">NW_1.1 whole, 8 bases\nacgt\nACGT\n") == ("NW_1.1", "ACGTACGT")
    with pytest.raises(ValueError):
        ms.read_fasta_one(">a\nAC\n>b\nGT\n")


def test_a_sequence_is_checked_against_its_row():
    seq = "ACGT" * 4000
    assert ms.check_sequence("NW_1.1", seq, row()) == []
    assert ms.check_sequence("NW_1.1", seq[:9000], row(unit="9000", length="30000")) == []     # a unit: its own length
    bad = ms.check_sequence("NW_9.9", seq[:100] + "N" * 900, row())
    assert any("NW_9.9" in b for b in bad) and any("bases where" in b for b in bad) and any("unknown" in b for b in bad)
    assert any("letters" in b for b in ms.check_sequence("NW_1.1", "ACGU" * 4000, row()))


def test_the_store_row_of_a_found_mitogenome():
    r = ms.new_record(row(), 16000, 500, 2, 8400)
    assert r == dict(chrom="NW_1.1", start=0, end=16000, offset=500, code=2, circular=False, organism="Rana x",
                     kingdom="Metazoa", held_out=False, held_out_v1=None, source="own assembly, unlabelled scaffold",
                     code_source="taxonomy", species_taxid=8400, roster_genomes="frog_x")
    u = ms.new_record(row(verdict="whole, one unit of a repeat", unit="17000", length="50000"), 17000, 0, 2, 1)
    assert u["circular"] is True and u["source"] == "own assembly, one unit of a repeated scaffold"   # a whole circle


def circle(n: int, seed: int = 0) -> str:
    import random
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(n))


def mutate(s: str, at: list[int]) -> str:
    out = list(s)
    for i in at:
        out[i] = {"A": "C", "C": "G", "G": "T", "T": "A"}[out[i]]
    return "".join(out)


def test_edit_distance_within_its_band_and_capped_beyond_it():
    assert ms.edit_distance("ACGTACGT", "ACGTACGT", 4) == 0
    assert ms.edit_distance("ACGTACGT", "ACGAACGT", 4) == 1            # a substitution
    assert ms.edit_distance("ACGTACGT", "ACGACGTT", 4) == 2            # a deletion and an insertion
    assert ms.edit_distance("AAAAAAAA", "CCCCCCCC", 3) == 4            # more than the band: band + 1
    assert ms.edit_distance("ACGT", "ACGTACGTAC", 3) == 4              # lengths further apart than the band


def test_an_end_overlap_is_found_at_any_length_with_its_edits():
    """The review's five cases in kind: a circle read 1.05 to 1.5 times, the second reading with 0 to many edits."""
    c = circle(16000)
    assert ms.end_overlap(c) == (0, 0)                                  # one turn: the ends do not meet
    assert ms.end_overlap(c + c[:822]) == (822, 0)                      # 1.05 turns, exact (the scan's rule missed it)
    assert ms.end_overlap(c + c[:3891]) == (3891, 0)
    six = mutate(c[:2655], [100, 600, 1100, 1600, 2100, 2600])
    assert ms.end_overlap(c + six) == (2655, 6)
    many = mutate(c[:8000], list(range(50, 8000, 80)))                  # 100 substitutions
    assert ms.end_overlap(c + many) == (8000, 100)
    assert ms.end_overlap(c + c[:60]) == (0, 0)                         # too short to be seen at three places
    assert ms.end_overlap("acgt" * 3) == (0, 0)


def test_a_whole_scaffold_is_cut_to_one_turn_only_when_its_ends_agree():
    c = circle(16000)
    seq, source, circular, over, edits, why = ms.one_turn(c, "whole")
    assert (seq, source, circular, over, why) == (c, ms.TAKEN["whole"], False, 0, "")
    seq, source, circular, over, edits, why = ms.one_turn(c + c[:3891], "whole")
    assert seq == c and source == ms.CUT and circular and (over, edits, why) == (3891, 0, "")
    six = mutate(c[:2655], [100, 600, 1100, 1600, 2100, 2600])        # 6 in 2,655: under 0.003 a base, cut
    seq, source, circular, over, edits, why = ms.one_turn(c + six, "whole")
    assert seq == c and circular and (over, edits) == (2655, 6)
    many = mutate(c[:8000], list(range(50, 8000, 80)))                 # 100 in 8,000: which copy is right is unknown
    seq, source, circular, over, edits, why = ms.one_turn(c + many, "whole")
    assert seq == c + many and not circular and "8,000 bases with 100 edits" in why and "by hand" in why
    unit = ms.one_turn(c, "whole, one unit of a repeat")               # the scan cut it already
    assert unit == (c, ms.TAKEN["whole, one unit of a repeat"], True, 0, 0, "")
    r = ms.new_record(row(), 16000, 5, 2, 9, source=ms.CUT, circular=True)
    assert r["circular"] is True and r["source"] == ms.CUT and r["end"] == 16000
