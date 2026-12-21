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
