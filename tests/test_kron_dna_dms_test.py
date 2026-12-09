"""prep_dms_test: an assay's sequence found in a translation, its single substitutions placed on the genome through
the universe, and the per-assay reading."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

spec = importlib.util.spec_from_file_location(
    "prep_dms_test", Path(__file__).parents[1] / "scripts" / "kron_dna" / "prep_dms_test.py")
DM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DM)


def test_build_places_single_substitutions_by_name_and_offset(tmp_path):
    proteins = pl.DataFrame(dict(transcript=["T0", "T1", "T2"], gene=["G0", "G1", "G2"],
                                 protein=["sp|P0|OTHER_HUMAN", "sp|P1|MINE_HUMAN", "sp|P2|THIRD_HUMAN"],
                                 strand=["+"] * 3, chrom=["chr1", "chr2", "chr2"], residues=[8, 8, 6],
                                 sequence=["MKLVACDE", "MKLVACDE", "MWWWWW"]))
    assert DM.locate("LVAC", "MINE_HUMAN", proteins) == ("T1", 2)            # the named protein before the first hit
    assert DM.locate("LVAC", "ELSE_HUMAN", proteins) == ("T0", 2) and DM.locate("QQQ", "MINE_HUMAN", proteins) is None
    u, pg = tmp_path / "u", tmp_path / "pg"
    (u / "annotated").mkdir(parents=True)
    (pg / "deep" / "er").mkdir(parents=True)
    proteins.write_parquet(u / "proteins.parquet")
    row = lambda pos, alt, residue, wt, mt, kind="missense", t="T1": dict(
        chrom="chr2", pos=pos, ref="A", alt=alt, g=5000 + pos, transcript=t, residue=residue, codon_pos=0, wt=wt, mt=mt,
        kind=kind, codon_row=residue, listed=False, af_gnomad=None, af_1kg=None, alphamissense=None, revel=None)
    pl.DataFrame([row(10, "C", 2, "L", "P"), row(10, "G", 2, "L", "V"), row(11, "C", 2, "L", "P"),   # L3P by two changes
                  row(13, "C", 3, "V", "A"), row(13, "G", 3, "V", "V", kind="synonymous"),
                  row(16, "T", 4, "A", "S"), row(40, "C", 2, "W", "P", t="T2")],
                 schema_overrides=dict(af_gnomad=pl.Float32, af_1kg=pl.Float32, alphamissense=pl.Float32, revel=pl.Float32)
                 ).write_parquet(u / "annotated" / "chr2.parquet")
    pl.DataFrame(dict(DMS_id=["A1", "A2", "A3"], DMS_filename=["a1.csv", "a2.csv", "a3.csv"],
                      UniProt_ID=["MINE_HUMAN", "NOWHERE_HUMAN", "VIRUS"], taxon=["Human", "Human", "Virus"],
                      target_seq=["LVAC", "QQQQ", "LVAC"])).write_csv(pg / "DMS_substitutions.csv")
    # numbered in the assayed stretch: L1 is residue 2 of the protein
    pl.DataFrame(dict(mutant=["L1P", "L1V", "V2A", "A3S", "A3W", "L1P:V2A", "C4Y"],
                      DMS_score=[-2.0, .1, .3, -1.5, 0.0, -3.0, .2], DMS_score_bin=[0, 1, 1, 0, 1, 0, 1])
                 ).write_csv(pg / "deep" / "er" / "a1.csv")
    DM.build(pg, u, per_assay=0, seed=0, tag="dms")
    s = pl.read_parquet(u / "dms" / "sample.parquet").sort("pos", "alt")
    assert [(r["pos"], r["alt"], r["mt"], r["label"]) for r in s.iter_rows(named=True)] == [
        (10, "C", "P", 1), (10, "G", "V", 0), (13, "C", "A", 0), (16, "T", "S", 1)]      # one change per substitution
    assert s["assay"].unique().to_list() == ["A1"] and s["dms_score"].to_list() == [-2.0, .1, .3, -1.5]
    fate = {r["assay"]: r for r in pl.read_parquet(u / "dms" / "assays.parquet").iter_rows(named=True)}
    assert set(fate) == {"A1", "A2"} and fate["A1"]["singles"] == 6 and fate["A1"]["placed"] == 4
    assert fate["A1"]["offset"] == 2 and fate["A2"]["transcript"] is None and fate["A2"]["kept"] == 0
    note = json.loads((u / "dms" / "sample.json").read_text())
    assert note["rows"] == 4 and note["unfit"] == 2 and note["assays_placed"] == 1
    from kron_dna.variants import read_clinvar
    back = read_clinvar(u / "dms" / "sample.vcf").sort("pos", "alt")
    assert back["label"].to_list() == [1, 0, 0, 1] and back["genes"].to_list() == [["G1"]] * 4
    DM.build(pg, u, per_assay=2, seed=0, tag="dms2")
    assert pl.read_parquet(u / "dms2" / "sample.parquet").height == 2


def test_the_report_reads_each_assay_on_its_own_and_averages():
    rng = np.random.default_rng(0)
    n = 300
    dms = rng.normal(size=n)                                         # higher = fitter
    assay = np.array(["A", "B", "C"])[np.arange(n) % 3]
    shift = np.array([0.0, 50.0, -50.0])[np.arange(n) % 3]           # each assay on its own scale
    t = pl.DataFrame({"assay": assay, "dms_score": dms + shift, "label": (dms < 0).astype(np.int8),
                      "c + DNA / logistic": -dms + rng.normal(size=n) * .3, "llr": dms + rng.normal(size=n) * .3,
                      "noise": rng.normal(size=n), "alphamissense": [None] * n}).with_columns(
        pl.col("alphamissense").cast(pl.Float32))
    per = DM.by_assay(t, {"c + DNA / logistic": 1, "llr": -1, "noise": 1, "alphamissense": 1})
    assert per.height == 9 and set(per["score"]) == {"c + DNA / logistic", "llr", "noise"}       # nothing for an empty score
    total = {r["score"]: r for r in DM.over_assays(per, n_boot=200).iter_rows(named=True)}
    for k in ("c + DNA / logistic", "llr"):
        assert total[k]["auroc"] > .9 and total[k]["spearman"] > .9 and total[k]["assays"] == 3
        assert total[k]["auroc_lo"] <= total[k]["auroc"] <= total[k]["auroc_hi"]
    assert abs(total["noise"]["auroc"] - .5) < .1 and total["noise"]["spearman"] < .25
    pooled = DM.by_assay(t.with_columns(assay=pl.lit("one")), {"llr": -1})
    assert pooled["spearman"][0] < .5                                # pooled across scales the measure is lost
