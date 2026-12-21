"""track_inventory.py: what counts as one experiment, a store's family and version, what a run's record names."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "track_inventory", Path(__file__).parents[1] / "scripts" / "kron_dna" / "track_inventory.py")
ti = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ti)


def test_a_store_name_gives_family_version_and_cell_size():
    assert ti.family_of("tss3-stranded-v4-v2const-bin8") == ("tss3-stranded", "v4-v2const", 8)
    assert ti.family_of("liver-chip-villar2015-v1-bin128") == ("liver-chip-villar2015", "v1", 128)
    assert ti.family_of("histone-core-from-mm10-v1-bin128") == ("histone-core-from-mm10", "v1", 128)
    assert ti.family_of("dnase-pilot-v1") == ("dnase-pilot", "v1", None)
    assert ti.family_of("encode-a549-5kb") == ("encode-a549", "", 5000)
    assert ti.family_of("microc-h1-100kb") == ("microc-h1", "", 100000)
    assert ti.family_of("gene-structure-refseq") == ("gene-structure-refseq", "", None)
    assert ti.family_of("reporter-lentimpra-v2-nohar-bin32") == ("reporter-lentimpra", "v2-nohar", 32)


def test_versions_order_by_number_and_a_variant_follows_its_number():
    vs = ["v2", "v10", "v4-v2const", "v4", ""]
    assert sorted(vs, key=ti.version_key) == ["", "v2", "v4", "v4-v2const", "v10"]


def test_two_strands_are_one_experiment_and_a_multiply_placed_twin_is_none():
    rec = dict(tracks=[dict(id="a_P", experiment="ENCSR1", assay="RNA-seq"), dict(id="a_M", experiment="ENCSR1", assay="RNA-seq"),
                       dict(id="H3K27ac", experiment="x_u", assay="ChIP-seq", target="H3K27ac"),
                       dict(id="H3K27acmulti", experiment="x_m", assay="ChIP-seq", target="H3K27ac-multi",
                            output_type="ChIP over control, with multiply placed reads"),
                       dict(id="liver-donor_P", assay="splice-donor"), dict(id="liver-donor_M", assay="splice-donor")])
    got = ti.tracks_of("binned.json", rec, "s-v1-bin32")
    assert len({(t["assay"], t["experiment"]) for t in got}) == 3
    assert {t["experiment"] for t in got} == {"ENCSR1", "x_u", "liver-donor"}
    # a name stamped with its store's version and cell size is one experiment in the rebuilt store too
    old, new = (dict(experiment=f"liver_chip_villar2015_{v}_bin128_H3K27acu") for v in ("v1", "v2"))
    assert ti.experiment_key(old) == ti.experiment_key(new) == "liver_chip_villar2015_H3K27acu"
    assert ti.experiment_key(dict(experiment="ENCSR000AAA")) == "ENCSR000AAA"


def test_a_record_without_tracks_is_read_from_its_ids_and_a_contact_map_is_one_experiment():
    got = ti.tracks_of("methyl.json", dict(ids=["E1", "E2"], assays=["WGBS", "WGBS"]), "methyl-wgbs-v1-bin32")
    assert [(t["assay"], t["experiment"]) for t in got] == [("WGBS", "E1"), ("WGBS", "E2")]
    hic = ti.tracks_of("hic.json", dict(file="ENCFF1.hic"), "encode-a549-5kb")
    assert hic == [dict(assay="Hi-C", experiment="ENCFF1", target="", biosample="encode-a549")]
    assert ti.contact_assay("chiapet-ctcf-k562-5kb") == "ChIA-PET" and ti.contact_assay("4dn-hichip-ctcf-x-5kb") == "HiChIP"
    assert ti.tracks_of("labels.json", dict(bits={}), "gene-all-refseq") == []


def test_a_kron_record_names_head_stores_species_stores_contacts_and_the_codon_store():
    rec = dict(xheads=dict(stores=dict(chip=dict(path="/t/hg38/chip-v1-bin128", species=dict(pig=dict(path="/t/pig/liver-v1-bin128"),
                                                                                              mm39=dict(ids=[1]))))),
               options=dict(xhead=["rna:/t/hg38/rna-v3-bin32"], xhead_species=["rna=mm39:/t/mm39/rna-v3-bin32"],
                            contact_stores="/c/hg38/a-5kb,/c/hg38/b-5kb", codon_store="/p/codons"))
    got = ti.kron_stores(rec)
    assert ("chip", "/t/hg38/chip-v1-bin128") in got and ("chip", "/t/pig/liver-v1-bin128") in got
    assert ("rna", "/t/hg38/rna-v3-bin32") in got and ("rna", "mm39:/t/mm39/rna-v3-bin32") not in got
    assert [p for h, p in got if h == "contact"] == ["/c/hg38/a-5kb", "/c/hg38/b-5kb"] and ("codon", "/p/codons") in got


def test_a_species_option_keeps_the_path_after_the_genome():
    rec = dict(options=dict(xhead_species=["rna=mm39:/t/mm39/rna-v3-bin32"]))
    assert ti.kron_stores(rec) == [("rna", "/t/mm39/rna-v3-bin32")]


def test_a_jepa_manifest_names_its_sources_stores():
    text = "code abc, from step 0\nrecord: " + json.dumps(dict(sources=[dict(name="human", genome="hg38",
                                                                           stores=["dnase:/t/hg38/dnase-v2-bin8", "cpg:/s/cpg"])]))
    assert ti.jepa_stores(text) == [("dnase", "/t/hg38/dnase-v2-bin8"), ("cpg", "/s/cpg")]


def test_the_summary_counts_an_experiment_once_per_genome_and_the_ones_no_run_holds():
    exps = {("human", "DNase-seq", "hg38", "E1"): {"kron", "jepa"}, ("human", "DNase-seq", "hg38", "E2"): {"kron"},
            ("human", "DNase-seq", "hg38", "E3"): set(), ("mouse", "DNase-seq", "mm39", "E1"): set()}
    got = ti.summarise(exps, ["kron", "jepa"])
    assert got[0] == dict(group="human", assay="DNase-seq", on_disk=3, in_no_run=1, kron=2, jepa=1)
    assert got[1]["on_disk"] == 1 and got[1]["in_no_run"] == 1


def test_genomes_are_grouped_for_the_report():
    liver = {"sscr_x"}
    assert ti.group_of("hg38", liver) == "human (hg38)" and ti.group_of("mm39", liver) == "mouse (mm39)"
    assert ti.group_of("sscr_x", liver) == "14 mammals with liver ChIP" and ti.group_of("ntv3_rat", liver) == "NTv3's other species"
    assert ti.group_of("mmus_t2tmhaescv15", liver).startswith("mouse") and ti.group_of("aaeg_x", liver) == "all other genomes"
