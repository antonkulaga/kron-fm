"""mito_roster.py: species rank from the taxonomy, an assembly's own mitochondrial record, what a genome needs."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "mito_roster", Path(__file__).parents[1] / "scripts" / "kron_dna" / "mito_roster.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)

#   1 root - 10 order - 20 genus - 30 species - 40 subspecies - 50 strain ; 60 a species under the root
PARENT = {1: 1, 10: 1, 20: 10, 30: 20, 40: 30, 50: 40, 60: 1}
RANK = {1: "no rank", 10: "order", 20: "genus", 30: "species", 40: "subspecies", 50: "strain", 60: "species"}


def test_a_subspecies_and_its_strain_are_raised_to_their_species():
    assert mr.species_of(30, PARENT, RANK) == 30
    assert mr.species_of(40, PARENT, RANK) == 30
    assert mr.species_of(50, PARENT, RANK) == 30


def test_a_taxon_above_species_or_unknown_has_no_species():
    assert mr.species_of(20, PARENT, RANK) is None          # a genus: nothing to raise it to
    assert mr.species_of(1, PARENT, RANK) is None
    assert mr.species_of(999, PARENT, RANK) is None


def test_the_order_is_found_and_missing_where_the_lineage_has_none():
    assert mr.ancestor_at(50, "order", PARENT, RANK) == 10
    assert mr.ancestor_at(60, "order", PARENT, RANK) is None


def test_disposition_reads_the_store_first_then_the_sources_in_their_order():
    assert mr.disposition(["a"], [], "x", "y") == "in store, training"
    assert mr.disposition([], ["b"], "x", "y") == "in store, held out only"
    assert mr.disposition(["a"], ["b"], "", "") == "in store, both"
    assert mr.disposition([], [], "x", "y") == "missing: the assembly has its own record"
    assert mr.disposition([], [], "", "y") == "missing: MitoAge names a record"
    assert mr.disposition([], [], "", "") == "missing: to search"


def test_only_an_assembled_mitochondrial_molecule_counts_as_the_assembly_s_record():
    reports = [
        {"assigned_molecule_location_type": "Chromosome", "role": "assembled-molecule", "refseq_accession": "NC_1.1",
         "length": 100},
        {"assigned_molecule_location_type": "Mitochondrion", "role": "unlocalized-scaffold", "refseq_accession": "NW_9.1",
         "length": 5},
        {"assigned_molecule_location_type": "Mitochondrion", "role": "assembled-molecule", "refseq_accession": "NC_2.4",
         "genbank_accession": "U1.2", "length": 16727},
    ]
    assert mr.mito_record(reports) == {"refseq": "NC_2.4", "genbank": "U1.2", "length": 16727}
    assert mr.mito_record(reports[:2]) is None


def test_the_accession_is_read_from_a_source_record_and_the_name_key_drops_the_subspecies():
    src = {"homepage": "https://www.ncbi.nlm.nih.gov/datasets/genome/GCF_048569485.1/", "files": [{"file": "x.fna.gz"}]}
    assert mr.first_accession(src) == "GCF_048569485.1"
    assert mr.first_accession({"description": "a UCSC download", "files": []}) == ""
    assert mr.binomial("Canis lupus familiaris") == "canis lupus"
