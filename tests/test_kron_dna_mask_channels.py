"""mask_channels.py: a store copy whose named channels supervise nothing, read back through the trainer's store;
sample_annotation.py: what a row's source says about its sample, and which rows are no measurement."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from kron_dna import xheads as X


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / "kron_dna" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mc, sa = load("mask_channels"), load("sample_annotation")


def test_masked_channels_are_covered_nowhere_and_the_head_can_go_on(tmp_path, monkeypatch):
    genome = tmp_path / "genome" / "toy"
    genome.mkdir(parents=True)
    pl.DataFrame(dict(chrom=["chr1", "chr1", "chrY"], start=[0, 5000, 0], end=[4096, 6024, 2048],
                      offset=[0, 4096, 5120])).write_parquet(genome / "contigs.parquet")
    import kron_core.paths as KP
    monkeypatch.setattr(KP, "interim_dir", lambda kind, name: tmp_path / kind / name)
    old = tmp_path / "store-v2-bin128"
    (old / "cells").mkdir(parents=True)
    cells = np.random.default_rng(0).random((56, 3)).astype(np.float16)
    for n in ("target", "log1p"):
        cells.tofile(old / f"{n}.f16")
    (old / "cells" / "a.json").write_text("{}")
    rec = dict(ids=["a", "b", "c"], cells=56, bin=128, total_bases=7168, genome="toy", scales=[2.0, 3.0, 3.5],
               nonzero_mean=[0.8, 1.5, 1.2], assays=["DNase-seq"] * 3,
               tracks=[dict(id="a"), dict(id="b", unobserved_contigs=["chrY:0-2048"]), dict(id="c")])
    (old / "binned.json").write_text(json.dumps(rec))
    (tmp_path / "ids.txt").write_text("b\n\n")
    new = tmp_path / "store-v3-bin128"
    mc.main(old, new, tmp_path / "ids.txt", reason="a model's prediction", layout=None)
    before, after = X.BinnedTrackStore.open(old), X.BinnedTrackStore.open(new)
    assert os.path.samefile(old / "target.f16", new / "target.f16") and (new / "cells" / "a.json").exists()
    assert json.loads((old / "binned.json").read_text()) == rec                       # the old record is untouched
    assert X.store_differences(before.identity, after.identity) == ["record_sha256"]  # --xhead-rebuilt takes it
    for at, take in ((0, 4096), (4096, 1024), (5120, 2048), (2048, 4096)):
        assert after.covered(at, take).tolist() == [True, False, True]
    assert before.covered(0, 4096).tolist() == [True, True, True]
    now = json.loads((new / "binned.json").read_text())
    assert now["tracks"][1]["unobserved_contigs_before"] == ["chrY:0-2048"] and now["masked_channels"] == 1
    assert now["tracks"][1]["masked"] == "a model's prediction" and now["masked_from"] == "store-v2-bin128"
    assert np.array_equal(after.window(0, 1024, 1024), before.window(0, 1024, 1024))
    with pytest.raises(Exception, match="exists"):
        mc.main(old, new, tmp_path / "ids.txt", reason="again", layout=None)
    with pytest.raises(ValueError, match="does not have"):
        mc.masked_record(rec, ["z"], ["chr1:0-4096"], "r", "o")
    with pytest.raises(ValueError, match="twice"):
        mc.masked_record(rec, ["a", "a"], ["chr1:0-4096"], "r", "o")


def test_a_row_is_annotated_from_its_own_record_and_an_imputation_is_no_measurement():
    row = lambda e, **kw: dict(dict(group="g", assay="DNase-seq", genome="hg38", experiment=e, target="", biosample="x",
                                    stores="s"), **kw)
    report = {"ENCSR000AAA": {"Organism": "Homo sapiens", "Biosample term name": "liver",
                              "replicates.library.biosample.donor.accession": "ENCDO1,ENCDO2,ENCDO1",
                              "replicates.library.biosample.sex": "female,male,female",
                              "replicates.library.biosample.age": "53,62,53", "Life stage": "adult,adult"}}
    single = {"ENCSR000BBB": {"@type": ["Annotation", "Item"], "annotation_type": "imputation",
                              "software_used": [{"software": {"name": "avocado"}}],
                              "biosample_ontology": {"term_name": "aorta", "term_id": "UBERON:0000947"},
                              "organism": {"scientific_name": "Homo sapiens"}, "relevant_life_stage": "adult",
                              "relevant_timepoint": "30", "relevant_timepoint_units": "year"},
              "ENCSR000CCC": {"@type": ["FunctionalCharacterizationExperiment", "Item"], "biosample_ontology": {}}}
    files = {"ENCFF000DDD": {"dataset": "/experiments/ENCSR000AAA/"}}
    out = sa.annotate([row("ENCSR000AAA"), row("ENCSR000BBB"), row("ENCSR000CCC"), row("ENCFF000DDD"),
                       row("CNhs10608"), row("ENCSR000ZZZ"), row("something")], report, single, files)
    a, b, c, d, e, z, o = out
    assert (a["source"], a["measured"], a["donors"], a["n_donors"]) == ("ENCODE experiment", "yes", "ENCDO1,ENCDO2", "2")
    assert (a["sex"], a["age"], a["life_stage"]) == ("female,male", "53,62", "adult")   # every value kept, none chosen
    assert b["source"] == "ENCODE annotation: imputation" and b["measured"] == "no: predicted by avocado"
    assert (b["biosample_term"], b["age"], b["age_units"], b["n_donors"]) == ("aorta", "30", "year", "0")
    assert c["source"] == "ENCODE functional characterization experiment" and c["measured"] == "yes"
    assert d["source"] == "ENCODE experiment, known by its file" and d["encode_experiment"] == "ENCSR000AAA"
    assert e["source"] == "FANTOM5 CAGE" and e["donors"] == "" and z["source"] == "ENCODE, record not fetched"
    assert o["source"] == "other" and a["assay"] == "DNase-seq"
    assert (e["measured"], z["measured"], o["measured"]) == ("unchecked", "unchecked", "unchecked")   # never a default yes
    cage, esm, mixed = sa.annotate([row("CNhs1", stores="cage-fantom5-v1-bin128,cage-fantom5-v2-bin32"),
                                    row("ESM2 max", stores="esm2-missense-v1-bin1"),
                                    row("x", stores="cage-fantom5-v1-bin128,unknown-store")], report, single, files)
    assert cage["measured"] == "yes" and esm["measured"].startswith("no: scores of the protein language model")
    assert mixed["measured"] == "unchecked" and sa.store_kind("gm12878-atac-realigned-t2t-v1-bin128") == "yes"
    donors = sa.donor_table(out, {"ENCDO1": {"Sex": "female", "Age": "53", "Organism": "Homo sapiens"}})
    one = {x["donor"]: x for x in donors}
    assert one["ENCDO1"]["sex"] == "female" and one["ENCDO1"]["experiments"] == 1 and one["ENCDO1"]["rows"] == 2
    assert one["ENCDO1"]["experiments_pooled_with_other_donors"] == 1 and one["ENCDO2"]["in_donor_report"] == "no"


def test_every_channel_gets_its_experiments_row_and_a_channel_without_one_keeps_empty_fields():
    ss = load("store_samples")
    key = ss.inventory_module().experiment_key
    record = dict(ids=["ENCFF1_P", "ENCFF1_M", "x", "lonely"], assays=["total RNA-seq"] * 4,
                  tracks=[dict(id="ENCFF1_P", experiment="ENCSR1", assay="total RNA-seq"),
                          dict(id="ENCFF1_M", experiment="ENCSR1", assay="total RNA-seq"),
                          dict(id="x", experiment="ENCSR2", assay="polyA plus RNA-seq"), dict(id="lonely")])
    table = {("hg38", "ENCSR1"): [dict(assay="total RNA-seq", donors="ENCDO1", sex="female", age="53", measured="yes")],
             ("hg38", "ENCSR2"): [dict(assay="DNase-seq", donors="ENCDO9", sex="male", measured="yes"),
                                  dict(assay="polyA plus RNA-seq", donors="ENCDO2", sex="male", measured="yes",
                                       condition="treated: dexamethasone")],
             ("mm10", "ENCSR1"): [dict(assay="total RNA-seq", donors="ENCDO7", measured="yes")]}
    c = ss.channel_rows(record, "hg38", table, key)
    assert [x["id"] for x in c] == record["ids"] and [x["annotated"] for x in c] == [True, True, True, False]
    assert c[0]["donors"] == c[1]["donors"] == "ENCDO1" and c[0]["age"] == "53"      # both strands, one experiment
    assert c[2]["donors"] == "ENCDO2" and c[2]["condition"] == "treated: dexamethasone"   # the row of its own assay
    assert c[3]["experiment"] == "lonely" and c[3]["donors"] == "" and c[3]["measured"] == ""
    s = ss.summary("store", "hg38", "binned.json", c)
    assert (s["channels"], s["annotated"], s["donor"], s["sex"], s["age"], s["condition"]) == (4, 3, 3, 3, 2, 1)


def test_a_channel_under_a_name_of_ours_takes_another_experiments_annotation_and_keeps_its_own_name():
    ss = load("store_samples")
    key = ss.inventory_module().experiment_key
    record = dict(ids=["ENCSR9", "ENCSR9multi", "H3K27ac", "plain"], assays=["ATAC-seq"] * 4,
                  tracks=[dict(id="ENCSR9", experiment="ENCSR9tu", assay="ATAC-seq"),
                          dict(id="ENCSR9multi", experiment="ENCSR9tm", assay="ATAC-seq"),
                          dict(id="H3K27ac", experiment="liver_v2_H3K27acu", assay="ChIP-seq"),
                          dict(id="plain", experiment="ENCSR1", assay="ATAC-seq")])
    hg = dict(assay="ATAC-seq", donors="", sex="female", measured="yes")
    table = {("chm13", "ENCSR9tu"): [dict(assay="ATAC-seq", donors="", measured="yes")],   # a row of ours, no donor
             ("*", "ENCSR9"): [hg], ("hg38", "ENCSR9"): [hg],
             ("chm13", "liver_v1_H3K27acu"): [dict(assay="ChIP-seq", species="pig", measured="yes")],
             ("chm13", "ENCSR1"): [dict(assay="ATAC-seq", donors="ENCDO5", measured="yes")]}
    lookup = {"ENCSR9": ("ENCSR9", "ENCDO7"), "ENCSR9multi": ("ENCSR9", "ENCDO7"), "H3K27ac": ("liver_v1_H3K27acu", ""),
              "plain": ("ENCSR404", "ENCDO0")}
    c = ss.channel_rows(record, "chm13", table, key, lookup, lambda acc, assay: None)
    assert [x["experiment"] for x in c] == ["ENCSR9tu", "ENCSR9tm", "liver_v2_H3K27acu", "ENCSR1"]   # names kept
    assert c[0]["donors"] == c[1]["donors"] == "ENCDO7" and c[0]["sex"] == "female" and c[1]["annotation_via"] == "ENCSR9"
    assert c[2]["species"] == "pig" and c[2]["annotation_via"] == "liver_v1_H3K27acu"
    assert c[3]["donors"] == "ENCDO5" and c[3]["annotation_via"] == ""        # its own row had a donor: not replaced
    far = ss.channel_rows(dict(ids=["z"], tracks=[dict(id="z", experiment="ours", assay="CAGE")]), "chm13", {}, key,
                          {"z": ("ENCSR7", "")}, lambda acc, assay: dict(assay=assay, donors="ENCDO3", measured="yes"))
    assert far[0]["donors"] == "ENCDO3" and far[0]["annotation_via"] == "ENCSR7" and far[0]["annotated"]


def xlsx(path, rows):
    """A minimal spreadsheet: inline shared strings, one sheet, empty cells left out as a real one leaves them."""
    import zipfile
    strings = sorted({v for r in rows for v in r if v != ""})
    cell = lambda i, j, v: f'<c r="{chr(65 + j)}{i + 1}" t="s"><v>{strings.index(v)}</v></c>'
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    sheet = "".join(f'<row r="{i + 1}">' + "".join(cell(i, j, v) for j, v in enumerate(r) if v != "") + "</row>"
                    for i, r in enumerate(rows))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f"<sst {ns}>" + "".join(f"<si><t>{v}</t></si>" for v in strings) + "</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {ns}><sheetData>{sheet}</sheetData></worksheet>")


def test_a_fantom5_library_takes_its_sample_from_fantom5s_own_table_and_gets_no_donor(tmp_path):
    head = ["Source Name", "Charateristics [ff_ontology]", "Charateristics [description]", "Characteristics [Category]",
            "Chracteristics [Species]", "Characteristics [Sex]", "Characteristics [Age]",
            "Characteristics [Developmental stage]", "Characteristics[Tissue]", "Characteristics [Cell type]",
            "Characteristics [Provider]"]
    xlsx(tmp_path / "HumanSamples2.0.sdrf.xlsx", [head,
         ["11253-116F2", "FF:11253-116F2", "Prostate Epithelial Cells (polarized), donor1", "primary cells",
          "Human (Homo sapiens)", "M", "56", "56 years old adult", "prostate", "epithelial cell", "Cell systems"],
         ["10010-101B2", "FF:10010-101B2", "adipose tissue, adult, pool1", "tissues", "Human (Homo sapiens)",
          "mixed", "UNDEFINED", "", "adipose tissue", "CELL MIXTURE - tissue sample", "N/A"],
         ["10099-102C9", "FF:10099-102C9", "odd row", "cell lines", "Human (Homo sapiens)", "28", "fetal",
          "UNDEFINED_DEV_STAGE", "UNDEFINED_TISSUE_TYPE", "unclassifiable", ""]])
    xlsx(tmp_path / "MouseSamples2.3.sdrf.xlsx", [head,
         ["453-14F2", "FF:453-14F2", "whole body, embryo E16", "developmental", "Mouse (Mus musculus)", "mixture",
          "", "16 days embryo", "whole body", "CELL MIXTURE - tissue sample", ""]])
    base = "https://example.org/basic/human.primary_cell.hCAGE/"
    (tmp_path / "select.tsv").write_text("experiment\turl\n" + "".join(f"{e}\t{base}{n}\n" for e, n in (
        ("CNhs1", "Prostate%2520Epithelial%2520Cells%2520%2528polarized%2529%252c%2520donor1.CNhs1.11253-116F2.hg38.nobarcode.ctss.bed.gz"),
        ("CNhs1", "Prostate%2520Epithelial%2520Cells%2520%2528polarized%2529%252c%2520donor1.CNhs1.11253-116F2.hg38.nobarcode.ctss.bed.gz"),
        ("CNhs2", "adipose%2520tissue%252c%2520adult%252c%2520pool1.CNhs2.10010-101B2.hg38.nobarcode.ctss.bed.gz"),
        ("CNhs3", "odd.CNhs3.10099-102C9.hg38.nobarcode.ctss.bed.gz"),
        ("CNhs4", "whole%2520body%252c%2520embryo%2520E16.CNhs4.453-14F2.mm10.nobarcode.ctss.bed.gz"),
        ("CNhs5", "no%2520such%2520sample.CNhs5.99999-999Z9.hg38.nobarcode.ctss.bed.gz"))))
    f = sa.fantom_samples([tmp_path / "select.tsv"], sorted(tmp_path.glob("*Samples*.sdrf.xlsx")))
    assert set(f) == {"CNhs1", "CNhs2", "CNhs3", "CNhs4"}                       # a library without a sample row: none
    a = f["CNhs1"]
    assert (a["species"], a["sex"], a["age"], a["age_units"], a["life_stage"]) == ("Homo sapiens", "male", "56", "year",
                                                                                 "56 years old adult")
    assert (a["biosample_term"], a["biosample_class"], a["biosample_term_id"]) == ("epithelial cell", "primary cells",
                                                                                 "FF:11253-116F2")
    assert a["biosample_summary"] == "Prostate Epithelial Cells (polarized), donor1; tissue: prostate; cell type: epithelial cell"
    assert a["lab"] == "Cell systems" and "donors" not in a                    # "donor1" is no donor identifier
    b, c, d = f["CNhs2"], f["CNhs3"], f["CNhs4"]
    assert (b["sex"], b["age"], b["biosample_term"], b["lab"]) == ("mixed", "", "adipose tissue", "")
    assert (c["sex"], c["age"], c["age_units"], c["life_stage"], c["biosample_term"]) == ("", "fetal", "", "", "")
    assert (d["species"], d["sex"], d["life_stage"], d["age_units"]) == ("Mus musculus", "mixed", "16 days embryo", "")
    row = lambda e, g: dict(group="g", assay="CAGE", genome=g, experiment=e, target="", biosample="x",
                            stores="cage-fantom5-v1-bin128")
    rows = sa.annotate([row("CNhs1", "hg38"), row("CNhs4", "mm39"), row("CNhs5", "hg38")], {}, {}, {}, None, f)
    assert [r["sex"] for r in rows] == ["male", "mixed", ""] and all(r["source"] == "FANTOM5 CAGE" for r in rows)
    assert all(r["measured"] == "yes" and r["donors"] == "" for r in rows) and rows[1]["species"] == "Mus musculus"
