"""mito_fetch.py: one mitogenome per species, the source order, the choice among search hits, the record check."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "mito_fetch", Path(__file__).parents[1] / "scripts" / "kron_dna" / "mito_fetch.py")
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def row(genome, sp, train="", held="", own="", mitoage=""):
    return dict(genome=genome, species_taxid=sp, species=f"sp{sp}", order="O", store_train=train, store_held=held,
                own_mito=own, mitoage_refseq=mitoage, **{"class": "C"})


def test_two_genomes_of_one_species_make_one_entry_with_both_sources():
    got = mf.per_species([row("a", "7", own="NC_1.1"), row("b", "7", own="CM_2.1", mitoage="NC_9.1"), row("c", "")])
    assert len(got) == 1                                     # the genome with no species is left out
    assert got[0]["genomes"] == ["a", "b"] and got[0]["own"] == ["NC_1.1", "CM_2.1"] and got[0]["mitoage"] == "NC_9.1"
    assert got[0]["in_store"] is False


def test_a_species_is_in_the_store_when_any_of_its_genomes_matched_a_record_held_out_or_not():
    assert mf.per_species([row("a", "7"), row("b", "7", held="NC_5.1")])[0]["in_store"] is True
    assert mf.per_species([row("a", "7", train="NC_5.1")])[0]["in_store"] is True


def test_the_longest_candidate_wins_and_the_newest_among_equals():
    c = [dict(accessionversion="A.1", slen="16000", updatedate="2020/01/01", title="x mitochondrion, complete genome"),
         dict(accessionversion="B.1", slen="16500", updatedate="2019/01/01", title="x mitochondrion, complete genome"),
         dict(accessionversion="C.1", slen="16500", updatedate="2024/05/01", title="x mitochondrion, complete genome")]
    assert mf.pick(c)["accessionversion"] == "C.1"
    assert mf.pick([]) is None


def test_a_partial_record_is_never_taken_and_a_verified_one_goes_before_a_longer_unverified_one():
    partial = dict(accessionversion="P.1", slen="19000", title="x mitochondrion, partial genome")
    unverified = dict(accessionversion="U.1", slen="17000", title="UNVERIFIED: x mitochondrion sequence")
    plain = dict(accessionversion="V.1", slen="16000", title="x genome assembly, organelle: mitochondrion")
    assert mf.pick([partial, unverified, plain])["accessionversion"] == "V.1"
    assert mf.pick([partial, unverified])["accessionversion"] == "U.1"
    assert mf.pick([partial]) is None


def test_the_first_source_with_a_usable_record_gives_it_and_a_species_with_only_partial_ones_says_so():
    whole = dict(accessionversion="W.1", slen="16000", title="x genome assembly, organelle: mitochondrion")
    partial = dict(accessionversion="P.1", slen="12000", title="x mitochondrion, partial genome")
    tried = [dict(source="genbank search, any title", found=[whole, partial]), dict(source="genbank search", found=[]),
             dict(source="refseq search", found=[])]
    got, source, reason = mf.choose(tried)
    assert (got["accessionversion"], source, reason) == ("W.1", "genbank search, any title", "")
    assert mf.choose([dict(source="genbank search, any title", found=[partial])])[1:] == (
        "none", "only records called partial in nuccore for the taxon")
    assert mf.choose([dict(source="refseq search", found=[])])[2] == "no mitochondrial genome record in nuccore for the taxon"


def test_each_search_asks_what_its_name_says():
    assert mf.search_term(9615, "refseq search").endswith("srcdb_refseq[PROP]")
    assert "complete genome[Title]" in mf.search_term(9615, "genbank search")
    any_title = mf.search_term(9615, "genbank search, any title")
    assert "txid9615[Organism:exp]" in any_title and "Title" not in any_title and "srcdb_refseq" not in any_title


def test_a_record_is_refused_for_no_sequence_a_wrong_length_or_a_letter_that_is_no_base():
    assert mf.check_record({"sequence": "ACGTN"}, 5) == []
    assert mf.check_record({"sequence": ""}, 5)[0] == "no sequence"
    assert mf.check_record({"sequence": "ACGT"}, 5) == ["length 4 against NCBI's 5"]
    assert mf.check_record({"sequence": "ACGTX"}, None) == ["letters X"]
