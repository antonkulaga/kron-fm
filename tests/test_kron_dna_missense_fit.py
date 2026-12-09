"""missense_fit: the protein-value lookup, the input groups, and the whole fit on made-up data where the DNA input
carries signal the protein value lacks."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

spec = importlib.util.spec_from_file_location(
    "missense_fit", Path(__file__).parents[1] / "scripts" / "kron_dna" / "missense_fit.py")
MF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MF)


def test_lookup_reads_by_transcript_residue_and_letter():
    llr = np.arange(5 * 20, dtype=np.float16).reshape(5, 20)
    index = pl.DataFrame(dict(transcript=["T1", "T2"], residues=[2, 3], first=[0, 2]))
    got = MF.lookup(llr, index, ["T2", "T1", "T1", "T9", "T2"], np.array([1, 0, 2, 0, 0]), ["C", "Y", "A", "A", "*"])
    assert got[0] == llr[3, 1] and got[1] == llr[0, 19] and np.isnan(got[2:]).all()


def test_the_groups_nest_and_the_fit_finds_what_the_dna_input_adds(tmp_path):
    rng = np.random.default_rng(0)
    n, per = 3000, 50
    tids = [f"T{i}" for i in range(n // per)]
    (tmp_path / "u" / "annotated").mkdir(parents=True)
    u = pl.DataFrame(dict(
        chrom=["chr1"] * (n // 2) + ["chr8"] * (n // 2), pos=np.arange(n) + 1000, ref=["A"] * n, alt=["C"] * n,
        transcript=np.repeat(tids, per), residue=np.tile(np.arange(per), n // per).astype(np.int32),
        wt=rng.choice(list(MF.AA), n), mt=rng.choice(list(MF.AA), n),
        kind=["missense"] * (n - 10) + ["synonymous"] * 10,
        alphamissense=rng.random(n).astype(np.float32), revel=[None] * n)).with_columns(pl.col("revel").cast(pl.Float32))
    u.write_parquet(tmp_path / "u" / "annotated" / "all.parquet")
    (tmp_path / "llr").mkdir()
    llr = rng.normal(size=(n, 20)).astype(np.float16)
    np.save(tmp_path / "llr" / "llr.f16.npy", llr)
    pl.DataFrame(dict(transcript=tids, residues=[per] * len(tids), first=np.arange(0, n, per))).write_parquet(
        tmp_path / "llr" / "index.parquet")
    (tmp_path / "llr" / "llr.json").write_text(json.dumps(dict(alphabet=MF.AA, model="made up")))
    col = np.array([MF.AA.index(m) for m in u["mt"].to_list()])
    protein = llr[np.arange(n), col].astype(np.float64)
    dna = rng.normal(size=n)
    label = ((-protein - 1.5 * dna + rng.normal(size=n) * .5) > 0).astype(np.int8)       # lower = more damaging
    scores = u.select("chrom", "pos", "ref", "alt").with_columns(
        id=pl.format("v{}", pl.int_range(pl.len())), region=pl.lit("coding"), held_out=pl.col("chrom") == "chr8",
        label=pl.Series(label), **{"distance to splice site": pl.Series(rng.integers(0, 500, n)),
                                    "run": pl.Series(dna), "run:codon-delta": pl.Series(rng.normal(size=n)),
                                    "run:codon-delta-norm": pl.Series(rng.normal(size=n)),
                                    "run:splice-delta": pl.Series(rng.normal(size=n))})
    half = np.arange(n) % 2 == 0
    scores.filter(pl.Series(half)).write_parquet(tmp_path / "train.parquet")
    scores.filter(pl.Series(~half)).write_parquet(tmp_path / "test.parquet")
    flags = scores.filter(pl.Series(~half)).select("chrom", "pos", "ref", "alt").with_columns(
        absent=pl.int_range(pl.len()) % 3 == 0)
    flags.write_parquet(tmp_path / "flags.parquet")
    from threadpoolctl import threadpool_limits

    with threadpool_limits(2):                       # 64 threads on a shared 16-core node took over ten minutes
        MF.main(tmp_path / "train.parquet", tmp_path / "test.parquet", tmp_path / "out", universe=tmp_path / "u",
                llr=tmp_path / "llr", run="run", flags=tmp_path / "flags.parquet", n_boot=30, seed=0)

    note = json.loads((tmp_path / "out" / "fit.json").read_text())
    assert note["counts"]["test"] == dict(scored=n // 2, missense_in_the_universe=n // 2 - 5,
                                          with_a_protein_value=n // 2 - 5)
    a, b, c = (note["inputs"][g] for g in MF.GROUPS)
    assert a == ["llr"] and len(b) == 43 and b[:1] == a and c[:43] == b
    assert set(c[43:]) == {"run", "run:splice-delta", "log distance to splice site"}
    assert note["fitted_on"] + note["set_aside"] == n // 2 - 5 and note["set_aside"] > 0
    r = pl.read_csv(tmp_path / "out" / "report.csv")
    get = lambda subset, inputs, fit: r.filter((pl.col("subset") == subset) & (pl.col("inputs") == inputs)
                                               & (pl.col("fit") == fit)).row(0, named=True)
    alone = get("ClinVar, all", "protein model alone", "-")
    assert .6 < alone["auroc"] < .85 and alone["pathogenic"] + alone["benign"] == n // 2 - 5
    for fit in MF.FITS:
        assert abs(get("ClinVar, all", MF.GROUPS[0], fit)["auroc"] - alone["auroc"]) < .02     # one input: its ranking
        assert get("ClinVar, all", MF.GROUPS[2], fit)["auroc"] > .93
        assert get("weak labels, transcripts set aside", MF.GROUPS[2], fit)["auroc"] > .9
    assert abs(get("ClinVar, all", "AlphaMissense (rows that have it)", "-")["auroc"] - .5) < .08
    assert get("ClinVar, all", "REVEL (rows that have it)", "-")["auroc"] is None
    assert get("ClinVar, absent", MF.GROUPS[2], "logistic")["pathogenic"] < alone["pathogenic"]
    assert set(r["subset"]) == {"ClinVar, all", "ClinVar, held-out chromosomes", "ClinVar, absent",
                                "weak labels, transcripts set aside"}
    g = pl.read_csv(tmp_path / "out" / "gain.csv").filter(pl.col("subset") == "ClinVar, all")
    assert (g["gain_c_minus_a"] > .1).all() and (g["lo"] > 0).all() and (g["hi"] >= g["gain_c_minus_a"]).all()
    t = pl.read_parquet(tmp_path / "out" / "test_scores.parquet")
    assert t.height == n // 2 - 5 and f"{MF.GROUPS[2]} / logistic" in t.columns and "absent" in t.columns
