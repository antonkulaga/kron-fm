"""term_names.py: the biosample name of every channel we hold, which a term map will be written against.
The part that can go wrong silently is the NTv3 description, where what follows the biosample depends on the
assay and is sometimes a target rather than a word."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "term_names", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "term_names.py")
TN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TN)


def test_the_assay_s_own_words_come_off():
    assert TN.ntv3_biosample("RNA-seq", "spleen_gene_expression") == "spleen"
    assert TN.ntv3_biosample("RNA-seq", "left_lung_lobe_gene_expression") == "left_lung_lobe"
    assert TN.ntv3_biosample("ATAC-seq", "GM18861_chromatin_accessibility") == "GM18861"
    assert TN.ntv3_biosample("ribo-seq", "flower_mature_riboseq") == "flower_mature"


def test_a_replicate_number_comes_off_before_the_assay_s_words():
    assert TN.ntv3_biosample("ribo-seq", "flower_mature_riboseq_2") == "flower_mature"
    assert TN.ntv3_biosample("RNA-seq", "fruit_10DPA_MicroTom_gene_expression_3") == "fruit_10DPA_MicroTom"


def test_a_chip_target_comes_off_and_the_tissue_behind_it_survives():
    """The reason one blanket rule would not do: here the trailing token is a target, and a word list would
    not contain it — the targets are open-ended. `renal_medulla_CTCF` must give `renal_medulla`, not
    `renal`."""
    assert TN.ntv3_biosample("TF ChIP-seq", "renal_medulla_CTCF") == "renal_medulla"
    assert TN.ntv3_biosample("Histone ChIP-seq", "motor_neuron_H3K27ac") == "motor_neuron"
    assert TN.ntv3_biosample("Histone ChIP-seq", "semimembranosus_muscle_H3K4Me1") == "semimembranosus_muscle"


def test_the_stranded_assays_keep_the_biosample_and_drop_the_strand_and_the_target():
    assert TN.ntv3_biosample("PRO-cap", "A673_PROcap_plus") == "A673"
    assert TN.ntv3_biosample("PRO-cap", "A673_PROcap_minus") == "A673"
    assert TN.ntv3_biosample("eCLIP", "K562_HNRNPC_eCLIP_minus") == "K562"


def test_a_description_that_does_not_end_the_way_its_assay_says_is_left_whole():
    """A name we do not understand is better left intact than silently truncated: a wrong name in the table
    is a wrong row in the term map, and nobody would see it."""
    assert TN.ntv3_biosample("RNA-seq", "spleen") == "spleen"
    assert TN.ntv3_biosample("RNA-seq", "whole_blood_something_else") == "whole_blood_something_else"
    assert TN.ntv3_biosample("", "liver") == "liver"


def test_folding_brings_the_two_houses_spellings_together():
    assert TN.fold("Heart - Left Ventricle") == TN.fold("heart left ventricle") == "heartleftventricle"
    assert TN.fold("amygdala, adult") == TN.fold("amygdala - adult")
    assert TN.fold(None) == ""


def test_a_store_with_no_per_track_records_still_counts_its_channels():
    """An unnamed channel is a fact about the store, so it is counted, not dropped."""
    assert TN.names_of_store(dict(n_tracks=3)) == ["", "", ""]
    assert TN.names_of_store(dict(ids=["a", "b"])) == ["", ""]
    assert TN.names_of_store(dict(tracks=[{"biosample": "K562"}, {}])) == ["K562", ""]


def test_the_inventory_keeps_every_spelling_it_folded_together():
    rows = [("s1", "ATAC-seq", "Heart - Left Ventricle"), ("s2", "RNA-seq", "heart left ventricle"),
            ("s2", "RNA-seq", "Spleen"), ("s3", "RNA-seq", "spleen"), ("s3", "RNA-seq", "")]
    inv = TN.inventory(rows)
    hlv = inv["heartleftventricle"]
    assert hlv["channels"] == 2 and sorted(hlv["spellings"]) == ["Heart - Left Ventricle", "heart left ventricle"]
    assert hlv["sources"] == {"s1", "s2"} and hlv["assays"] == {"ATAC-seq", "RNA-seq"}
    assert inv["spleen"]["channels"] == 2 and len(inv["spleen"]["spellings"]) == 2
    assert inv[""]["channels"] == 1, "channels naming no biosample are counted on their own"


def test_one_spelling_used_twice_is_one_name_with_a_count_of_two():
    inv = TN.inventory([("s1", "a", "liver"), ("s2", "a", "liver")])
    assert inv["liver"]["channels"] == 2 and inv["liver"]["spellings"] == {"liver": 2}


def test_the_ntv3_copies_under_tracks_are_not_counted_twice():
    """The same 185 tracks sit in two places. Reading both counted every NTv3 track twice and reported 185
    channels as unnamed when none of them is — and the tell was that the count of unnamed channels came out
    exactly equal to the number of NTv3 tracks."""
    assert TN.is_ntv3_store("ntv3-v1-bin32")
    assert not TN.is_ntv3_store("atac-v1-bin128")
    assert not TN.is_ntv3_store("liver-chip-villar2015-v1-bin128")
    assert not TN.is_ntv3_store("rnaseq-stranded-v3-bin32")


def test_the_ntv3_source_string_names_its_genome_the_other_way_round():
    """Our stores are `<genome>/<store>`; NTv3 tracks are recorded as `ntv3/<genome>`, because they come
    from a genome's own manifest rather than a store under it. Splitting and taking the first part would
    make `ntv3` a genome and lose the four that NTv3 actually covers."""
    assert TN.genome_of("hg38/encode_dnase") == "hg38"
    assert TN.genome_of("ntv3/ntv3_cattle") == "ntv3_cattle"
    assert TN.genome_of("ntv3/hg38") == "hg38"
    assert TN.genome_of("mm39/x") == "mm39"
    assert TN.genome_of("nostore") == "nostore"


def test_the_inventory_records_which_genomes_hold_a_name():
    """A name held in more than one genome is a biosample a head could be trained on across species; one
    held in a single genome is not, and the table has to say which."""
    rows = [("hg38/a", "RNA-seq", "Liver"), ("mm39/b", "RNA-seq", "liver"),
            ("ntv3/ntv3_rat", "RNA-seq", "liver"), ("hg38/c", "ATAC-seq", "K562")]
    inv = TN.inventory(rows)
    assert inv["liver"]["genomes"] == {"hg38", "mm39", "ntv3_rat"}
    assert inv["liver"]["channels"] == 3
    assert inv["k562"]["genomes"] == {"hg38"}, "one genome is a fact about the name, not a gap"
