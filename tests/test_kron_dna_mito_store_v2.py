"""mito_store_v2.py: a roster species' records train whatever their order; the rest keep the old split."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "mito_store_v2", Path(__file__).parents[1] / "scripts" / "kron_dna" / "mito_store_v2.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)


def test_a_roster_species_record_trains_and_any_other_keeps_its_old_flag():
    assert ms.new_split(True, True) is False          # dog: held out by its order, a roster species -> training
    assert ms.new_split(False, True) is False
    assert ms.new_split(True, False) is True          # a species with no nuclear genome in the runs stays held out
    assert ms.new_split(False, False) is False
    assert ms.new_split(None, True) is False          # a fetched record has no old flag


def test_records_and_genomes_are_gathered_per_species_and_a_genome_without_a_species_is_left_out():
    roster = [dict(genome="a", species_taxid="7", store_train="NC_1.1", store_held="NC_2.1,NC_3.1"),
              dict(genome="b", species_taxid="7", store_train="NC_1.1", store_held=""),
              dict(genome="c", species_taxid="", store_train="", store_held=""),
              dict(genome="d", species_taxid="9", store_train="", store_held="")]
    genomes, of_record = ms.species_records(roster)
    assert genomes == {"7": ["a", "b"], "9": ["d"]}
    assert of_record == {"NC_1.1": "7", "NC_2.1": "7", "NC_3.1": "7"}


def test_only_equal_sequences_on_both_sides_of_the_split_are_reported():
    digests = ["x", "x", "y", "y", "z"]
    held = [False, True, False, False, True]
    assert ms.crossing_duplicates(digests, held, list("abcde")) == [["a", "b"]]


def test_an_unannotated_record_takes_the_taxonomy_s_mitochondrial_code_and_an_annotated_one_keeps_its_own():
    assert ms.code_of(1, 0, 2) == (2, "taxonomy")          # the reader's default of 1 means nothing here
    assert ms.code_of(5, 13, 2) == (5, "record")           # annotated: the record stands, the manifest lists the gap
    assert ms.code_of(1, 0, None) == (1, "unknown")


def test_the_mitochondrial_code_is_the_ninth_field_of_a_taxonomy_node(tmp_path):
    nodes = tmp_path / "nodes.dmp"
    nodes.write_text("9615\t|\t9612\t|\tsubspecies\t|\tCL\t|\t2\t|\t1\t|\t1\t|\t1\t|\t2\t|\t1\t|\t1\t|\t0\t|\t\t|\n"
                     "7227\t|\t32346\t|\tspecies\t|\tDM\t|\t1\t|\t1\t|\t1\t|\t1\t|\t5\t|\t1\t|\t1\t|\t0\t|\t\t|\n")
    assert ms.mito_codes(nodes, {9615, 7227, 1}) == {9615: 2, 7227: 5}
