"""donor_split.py: one split by person across assays, by family, with people a model has seen kept in training."""
from __future__ import annotations

import collections
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("donor_split", Path(__file__).parents[1] / "scripts" / "kron_dna" / "donor_split.py")
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)


def panel():
    """60 unrelated people of two populations, one trio whose child has another family id, one pair of siblings."""
    rows = [dict(FamilyID=f"S{i:02d}", SampleID=f"S{i:02d}", FatherID="0", MotherID="0", Sex=str(1 + i % 2),
                 Population="AAA" if i < 30 else "BBB", Superpopulation="X") for i in range(60)]
    rows += [dict(FamilyID="T1", SampleID="T1dad", FatherID="0", MotherID="0", Sex="1", Population="AAA", Superpopulation="X"),
             dict(FamilyID="T1", SampleID="T1mum", FatherID="0", MotherID="0", Sex="2", Population="AAA", Superpopulation="X"),
             dict(FamilyID="odd", SampleID="T1kid", FatherID="T1dad", MotherID="T1mum", Sex="2", Population="AAA", Superpopulation="X"),
             dict(FamilyID="B1", SampleID="B1a", FatherID="0", MotherID="0", Sex="1", Population="BBB", Superpopulation="X"),
             dict(FamilyID="B1", SampleID="B1b", FatherID="0", MotherID="0", Sex="2", Population="BBB", Superpopulation="X")]
    return rows


def test_a_family_is_one_unit_and_a_parent_link_joins_two_family_ids():
    fam = ds.families(panel())
    assert fam["T1kid"] == fam["T1dad"] == fam["T1mum"] and fam["B1a"] == fam["B1b"] and fam["S00"] != fam["S01"]


def test_the_assay_donors_are_split_in_proportion_and_a_seen_person_keeps_the_family_in_training():
    ped = panel()
    donors = {f"S{i:02d}": {"atac"} for i in range(40)} | {"T1kid": {"atac"}, "B1a": {"atac"}}
    flags = {f"S{i:02d}": {"rna"} for i in range(0, 40, 4)}
    seen = {"T1dad": "3 experiments of this person are read by a run"}
    rows = ds.assign(ped, donors, seen, flags, "salt")
    by = {r["sample_1000g"]: r for r in rows}
    assert by["T1kid"]["split"] == by["T1mum"]["split"] == "train" and by["T1kid"]["rule"].startswith("seen: 3 experiments")
    assert by["B1a"]["split"] == by["B1b"]["split"]                                   # siblings go together
    mine = [r for r in rows if r["assays"] and not r["rule"].startswith("seen")]
    parts = collections.Counter(r["split"] for r in mine)
    assert len(mine) == 41 and parts == {"test": 8, "validation": 4, "train": 29}
    for pop in ("AAA", "BBB"):                                                         # each population in each part
        assert {r["split"] for r in mine if r["population"] == pop} == {"train", "validation", "test"}
    assert sum(r["split"] == "test" for r in mine if r["flags"] == "rna") in (1, 2, 3)   # 10 flagged, a fifth of them
    rest = [r for r in rows if not r["assays"] and r["rule"] == "hash of the family"]
    assert len(rest) == 20 and all(r["split"] in ("train", "validation", "test") for r in rest)
    again = ds.assign(list(reversed(ped)), donors, seen, flags, "salt")               # the file's order changes nothing
    assert {r["sample_1000g"]: r["split"] for r in again} == {r["sample_1000g"]: r["split"] for r in rows}
    other = ds.assign(ped, donors, seen, flags, "another salt")
    assert {r["sample_1000g"]: r["split"] for r in other} != {r["sample_1000g"]: r["split"] for r in rows}


def test_a_donor_is_seen_when_a_run_reads_one_of_its_experiments_outside_the_assays_own_store(tmp_path):
    head = ["group", "assay", "genome", "experiment", "target", "biosample", "stores", "run one", "run two", "source", "donors"]
    lines = [["g", "ATAC-seq", "hg38", "E1", "", "x", "atac-rest-v1-bin32", "head", "", "ENCODE experiment", "D1"],
             ["g", "RNA-seq", "hg38", "E2", "", "x", "rna-v1-bin32", "", "head", "ENCODE experiment", "D1,D2"],
             ["g", "RNA-seq", "hg38", "E3", "", "x", "rna-v1-bin32", "", "", "ENCODE experiment", "D3"]]
    (tmp_path / "a.tsv").write_text("\n".join("\t".join(x) for x in [head] + lines) + "\n")
    assert ds.seen_donors(tmp_path / "a.tsv", "atac-rest") == {"D1": 1, "D2": 1}
    assert ds.seen_donors(tmp_path / "a.tsv", "") == {"D1": 2, "D2": 1}


def test_a_later_version_keeps_what_the_earlier_one_balanced_and_balances_the_new_assay_inside_each_population():
    ped = panel()
    first = ds.assign(ped, {f"S{i:02d}": {"atac"} for i in range(10)}, {}, {}, "salt")
    kept = {r["sample_1000g"]: (r["split"], r["rule"] + " (kept from v1)") for r in first if not r["rule"].startswith("hash")}
    assert len(kept) == 10
    rna = {f"S{i:02d}": {"rna"} for i in range(60)}
    second = ds.assign(ped, rna, {"S59": "1 experiments of this person's cell line are read by a run"}, {}, "salt",
                       kept, within_population=True)
    a, b = ({r["sample_1000g"]: r for r in rows} for rows in (first, second))
    assert all(b[s]["split"] == a[s]["split"] and b[s]["rule"].endswith("(kept from v1)") for s in kept)
    assert b["S59"]["split"] == "train" and b["S59"]["rule"].startswith("seen")
    new = [r for r in second if r["rule"].startswith("balanced") and "kept" not in r["rule"]]
    assert len(new) == 49                                             # 60 less the 10 kept and the one seen
    for pop, n in (("AAA", 20), ("BBB", 29)):                       # each population its own fifth and tenth
        mine = collections.Counter(r["split"] for r in new if r["population"] == pop)
        assert sum(mine.values()) == n and mine["test"] == len(range(2, n, 5)) and mine["validation"] == len(range(4, n, 10))
    held = next(s for s in kept if a[s]["split"] == "test")          # a held-out person seen since: train, and said
    third = {r["sample_1000g"]: r for r in ds.assign(ped, rna, {held: "2 experiments of this person are read by a run"},
                                                     {}, "salt", kept, within_population=True)}
    assert third[held]["split"] == "train" and third[held]["rule"].endswith("the earlier split had this family in test")


def test_a_person_is_seen_by_the_name_of_its_cell_line_in_a_row_a_run_reads(tmp_path):
    head = ["group", "assay", "genome", "experiment", "target", "biosample", "stores", "run one", "source", "donors",
            "biosample_summary", "biosample_term"]
    lines = [["g", "ChIP-seq", "hg38", "E1", "CTCF", "GM18507", "chip-v1", "head", "ENCODE experiment", "D1", "", ""],
             ["g", "RNA-seq", "hg38", "E2", "", "x", "rna-v1", "", "GEO series", "", "Homo sapiens NA19238 cell", ""],
             ["g", "ATAC-seq", "hg38", "E3", "", "HG03571", "atac-rest-v1-bin32", "head", "ENCODE experiment", "D3", "", ""]]
    (tmp_path / "a.tsv").write_text("\n".join("\t".join(x) for x in [head] + lines) + "\n")
    assert ds.seen_by_name(tmp_path / "a.tsv", "atac-rest") == {"NA18507": 1}      # unread, and the assay's own store: no
