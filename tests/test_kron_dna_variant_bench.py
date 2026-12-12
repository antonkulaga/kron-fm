"""scripts/kron_dna/variant_bench.py: reference against alternative allele through a track head, on a toy genome."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from test_kron_dna_multigenome import genomes  # noqa: F401  (a fixture)

spec = importlib.util.spec_from_file_location(
    "variant_bench", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "variant_bench.py")
VB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(VB)


def test_alleles_and_ranks():
    seq = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    assert VB.with_alt(seq, 2, "G", "T").tolist() == [0, 1, 3, 3, 0, 1, 2, 3]
    assert VB.with_alt(seq, 2, "GT", "G").tolist() == [0, 1, 2, 0, 1, 2, 3, 4]      # a deletion: N-padded at the end
    assert VB.with_alt(seq, 2, "G", "GAA").tolist() == [0, 1, 2, 0, 0, 3, 0, 1]     # an insertion: cut at the end
    assert VB.with_alt(seq, 2, "A", "T") is None and VB.with_alt(seq, 7, "TT", "T") is None
    y = np.array([1, 1, 0, 0, 1])
    assert VB.auroc(np.array([3.0, 2.0, 1.0, 0.0, 0.5]), y) == pytest.approx(5 / 6)
    assert VB.auroc(np.zeros(5), y) == pytest.approx(0.5)                           # ties count half


def test_head_span_and_the_other_strand():
    # the default: one 128-bp cell either side of the flank's cells; a wider span is centred on the read's cell,
    # on the grid, inside the window, and always holds the default
    assert VB.head_span(1000, 192, 131072) == (640, 1408)
    lo, hi = VB.head_span(1000, 192, 131072, 8192)
    assert (lo, hi) == (0, 8192) and lo % 128 == 0
    lo, hi = VB.head_span(60000, 192, 131072, 8192)
    assert hi - lo == 8192 and lo <= 60000 - 192 and hi >= 60000 + 192 and lo % 128 == 0
    assert VB.head_span(131000, 10, 131072, 8192) == (131072 - 8192, 131072)
    assert VB.head_span(1000, 192, 131072, 256) == VB.head_span(1000, 192, 131072)   # narrower: the default
    seq = np.array([0, 1, 2, 3, 4, 0])
    assert VB.rc_codes(seq).tolist() == [3, 4, 0, 1, 2, 3]
    # a stranded pair (0 <-> 1) and an unstranded channel (2): read on the other strand and brought back
    sig = np.arange(2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3)
    swap = np.array([1, 0, 2])
    back = VB.from_rc(sig, swap)
    assert back[0, 0].tolist() == [sig[0, 2, 1], sig[0, 2, 0], sig[0, 2, 2]]
    assert np.array_equal(VB.from_rc(back, swap), sig)


def test_score_merge_and_asb_report(genomes, tmp_path, monkeypatch, device):
    import torch
    from typer.testing import CliRunner

    from kron_dna import genome as G
    from test_kron_dna_split import small
    from test_kron_dna_xheads_cli import make_store

    if device.type != "cpu":
        pytest.skip("the end-to-end run is the CPU one, with the stand-in for the KronLSTM layer")
    root, hgt = genomes["root"], genomes["hgt"]
    monkeypatch.setattr(VB, "interim_dir", lambda *parts: root.joinpath(*parts))
    store = make_store(tmp_path, hgt, n=3)
    bases = np.fromfile(hgt / "bases.u8", dtype=np.uint8)
    c = pl.read_parquet(hgt / "contigs.parquet")
    letters = "ACGT"
    rows = []
    for chrom, pos in [("chr1", 1500), ("chr1", 3100), ("chr8", 1200)]:
        r = c.filter(pl.col("chrom") == chrom).row(0, named=True)
        b = int(bases[r["offset"] + pos - r["start"]])
        if b > 3:
            continue
        for alt in (letters[(b + 1) % 4], letters[(b + 2) % 4]):
            rows.append(dict(chrom=chrom, pos=pos, ref=letters[b], alt=alt))
    rows.append(dict(chrom="chr1", pos=2500, ref="N", alt="A"))                     # not the assembly's base
    r1 = c.filter(pl.col("chrom") == "chr1").row(0, named=True)
    two = bases[r1["offset"] + 2800:r1["offset"] + 2802]
    if (two < 4).all():
        rows.append(dict(chrom="chr1", pos=2800, ref=letters[two[0]] + letters[two[1]], alt=letters[two[0]]))
    blk = bases[r1["offset"] + 2000:r1["offset"] + 2070]                            # a 70-base block with three changes:
    if (blk < 4).all():                                                             # same length, so not too long
        new = blk.copy()
        new[[0, 30, 69]] = (new[[0, 30, 69]] + 1) % 4
        rows.append(dict(chrom="chr1", pos=2000, ref="".join(letters[x] for x in blk), alt="".join(letters[x] for x in new)))
    rng = np.random.default_rng(0)
    n = len(rows)
    t = pl.DataFrame(rows).with_columns(
        side=pl.Series(rng.choice(["alt", "ref"], n)), effect=pl.Series(rng.normal(size=n)),
        motif_fc=pl.Series(rng.normal(size=n)), motif_conc=pl.Series(rng.choice(["No Hit", "Concordant"], n)),
        match=pl.lit("tf_cell"), channels=pl.lit(["F1"]), held_out=pl.col("chrom") == "chr8")
    t.write_parquet(tmp_path / "v.parquet")
    cfg = G.KronGenomeConfig(**{**small("v2").config.to_dict(), "xheads": [["dnase", 3]], "xhead_kind": "kron",
                                "xhead_bin": 4, "xhead_width": 64})
    torch.manual_seed(0)
    torch.save({"model": G.KronGenome(cfg).state_dict(), "config": cfg.to_dict(), "step": 7}, tmp_path / "ck.pt")
    out = tmp_path / "bench"
    base = ["--variants", tmp_path / "v.parquet", "--head", "dnase", "--store", store, "--name", "hgt", "--context", 768,
            "--edge", 64, "--flank", 32, "--device", "cpu", "--dtype", "fp32"]
    run = lambda *a: CliRunner().invoke(VB.app, [str(x) for x in a])
    res = run("score", out, f"m={tmp_path / 'ck.pt'}", *base)
    assert res.exit_code == 0, res.output + repr(res.exception)
    d = out / "pred" / "m"
    info = json.loads((d / "index.json").read_text())
    sites = pl.read_parquet(d / "sites.parquet")
    ref, alt = np.load(d / "ref.npy"), np.load(d / "alt.npy")
    assert info["ref_mismatch"] == 1 and info["ids"] == ["F0", "F1", "F2"] and sites.height == n - 1
    assert ref.shape == alt.shape == (n - 1, 3) and (ref > 0).all()
    assert sites.filter(pl.col("ref").str.len_chars() == 70).height == int((blk < 4).all())    # the long block is scored
    a, b = (sites.with_row_index("k").filter((pl.col("chrom") == "chr1") & (pl.col("pos") == 1500))["k"]).to_list()
    assert np.array_equal(ref[a], ref[b]) and not np.allclose(alt[a], alt[b])      # one reference, two alternatives
    assert not np.allclose(ref, alt)
    for i in (1, 0):                                     # two shards, merged: the unsharded arrays
        res = run("score", out, f"s={tmp_path / 'ck.pt'}", *base, "--shard", f"{i}/2")
        assert res.exit_code == 0, res.output + repr(res.exception)
    assert not (out / "pred" / "s").exists()
    res = run("merge", out, "s", "--shards", 2)
    assert res.exit_code == 0, res.output + repr(res.exception)
    m = out / "pred" / "s"
    assert pl.read_parquet(m / "sites.parquet").equals(sites)
    assert np.array_equal(np.load(m / "ref.npy"), ref) and np.array_equal(np.load(m / "alt.npy"), alt)
    for label, extra in (("b", ["--batch", 4]), ("c", ["--chunk", 256])):          # batched; memory-capped
        res = run("score", out, f"{label}={tmp_path / 'ck.pt'}", *base, *extra)
        assert res.exit_code == 0, res.output + repr(res.exception)
        assert np.allclose(np.load(out / "pred" / label / "alt.npy"), alt, rtol=1e-4, atol=1e-4)
        assert np.allclose(np.load(out / "pred" / label / "ref.npy"), ref, rtol=1e-4, atol=1e-4)
    # a wider head span and both strands: run, same sites; both strands averages the forward run with another one
    for label, extra in (("hs", ["--head-span", 768]), ("bs", ["--both-strands"])):
        res = run("score", out, f"{label}={tmp_path / 'ck.pt'}", *base, *extra)
        assert res.exit_code == 0, res.output + repr(res.exception)
        assert pl.read_parquet(out / "pred" / label / "sites.parquet").equals(sites)
        r_ = np.load(out / "pred" / label / "ref.npy")
        assert r_.shape == ref.shape and (r_ > 0).all() and not np.allclose(r_, ref)
    assert json.loads((out / "pred" / "bs" / "index.json").read_text())["both_strands"] is True
    import shutil
    for label in ("hs", "bs"):
        shutil.rmtree(out / "pred" / label)
    res = run("report-asb", out, "--n-boot", 5, "--min-rows", 3)
    assert res.exit_code == 0, res.output + repr(res.exception)
    rep = json.loads((out / "report_asb.json").read_text())
    top = next(r for r in rep if r["label"] == "m" and r["subset"] == "tf_cell")
    assert top["rows"] == n - 1 and 0 <= top["model_auroc"] <= 1 and "motif_auroc" in top
    # read on another source's channels only: a source that lacks F1 leaves no row; one that has it, all of them
    other = out / "pred" / "zz-other"
    other.mkdir()
    (other / "index.json").write_text(json.dumps(dict(ids=["F0", "F2"], variants=str(tmp_path / "v.parquet"))))
    import shutil
    for f in ("sites.parquet", "ref.npy", "alt.npy"):
        shutil.copy(d / f, other / f)
    res = run("report-asb", out, "--n-boot", 5, "--min-rows", 3, "--same-channels-as", "zz-other")
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert json.loads((out / "report_asb.same-as-zz-other.json").read_text()) == []
    (other / "index.json").write_text(json.dumps(dict(ids=["F1", "F2"], variants=str(tmp_path / "v.parquet"))))
    res = run("report-asb", out, "--n-boot", 5, "--min-rows", 3, "--same-channels-as", "zz-other")
    same = json.loads((out / "report_asb.same-as-zz-other.json").read_text())
    assert next(r for r in same if r["label"] == "m" and r["subset"] == "tf_cell")["rows"] == n - 1
    # --same-rows: a row one model has no score for leaves every model's report; --labels names the models read
    gone = np.load(other / "alt.npy")
    gone[int(VB.asb_rows(other, t)["at"][0])] = np.nan
    np.save(other / "alt.npy", gone)
    res = run("report-asb", out, "--n-boot", 5, "--min-rows", 3, "--same-rows")
    assert res.exit_code == 0, res.output + repr(res.exception)
    both = [r for r in json.loads((out / "report_asb.same-rows.json").read_text()) if r["subset"] == "tf_cell"]
    assert {"m", "zz-other"} <= {r["label"] for r in both} and {r["rows"] for r in both} == {n - 2}
    res = run("report-asb", out, "--n-boot", 5, "--min-rows", 3, "--same-rows", "--labels", "^m$")
    alone = json.loads((out / "report_asb.same-rows.json").read_text())
    assert {r["label"] for r in alone} == {"m"} and next(r for r in alone if r["subset"] == "tf_cell")["rows"] == n - 1
    shutil.rmtree(other)
    rows_ = VB.asb_rows(d, t)
    want = np.log2((alt[:, 1] + 1) / (ref[:, 1] + 1))                               # the row's own channel, F1
    assert np.allclose(np.sort(rows_["pred"].to_numpy()), np.sort(want), atol=1e-6)
    # the MPRA report on the same predictions: a table read at each variant's own position
    mp = t.select("chrom", "pos", "ref", "alt", "effect", "held_out", centre="pos").with_columns(
        experiment=pl.lit("E1"), element=pl.lit("E1"), kind=pl.lit("enhancer"), cell=pl.lit("K562"), primary=pl.lit(True),
        confident=pl.lit(True))
    mp.write_parquet(tmp_path / "mpra.parquet")
    res = run("report-mpra", out, "--variants", tmp_path / "mpra.parquet", "--min-rows", 3)
    assert res.exit_code == 0, res.output + repr(res.exception)
    rm = next(r for r in json.loads((out / "report_mpra.json").read_text()) if r["label"] == "m")
    assert rm["variants"] == n - 1 and -1 <= rm["spearman_all"] <= 1 and rm["own_channels"] == 0
    # the human-vs-chimp report reads the same table shape, with a test statistic and a count of substitutions
    mp.with_columns(differential=pl.lit(True), n_subs=pl.lit(1), t=pl.col("effect")).write_parquet(tmp_path / "hsub.parquet")
    res = run("report-hsub", out, "--variants", tmp_path / "hsub.parquet", "--min-rows", 3, "--n-boot", 5)
    assert res.exit_code == 0, res.output + repr(res.exception)
    rh = [r for r in json.loads((out / "report_hsub.json").read_text()) if r["label"] == "m"]
    assert {r["subset"] for r in rh} >= {"confident", "differential"} and rh[0]["fragments"] == n - 1
    assert 0 <= next(r for r in rh if r["subset"] == "differential")["auroc_all"] <= 1
    # the eQTL report: the same sites as a positive/negative table read at "the TSS" (here each variant's position)
    eq = t.select("chrom", "ref", "alt", "held_out", position="pos", tss="pos").with_row_index("k").with_columns(
        label=(pl.col("k") % 2).cast(pl.Int32), pair=(pl.col("k") // 2).cast(pl.Int64), strand=pl.lit("+"),
        distance=pl.col("k").cast(pl.Int64) * 100).drop("k")
    eq.write_parquet(tmp_path / "eqtl.parquet")
    res = run("report-eqtl", out, "--variants", tmp_path / "eqtl.parquet", "--n-boot", 5)
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert (out / "report_eqtl.json").exists()
    # elements read once (lentiMPRA's shape): the reference readout of the same places, and the probe report
    el = pl.DataFrame(dict(chrom=["chr1"] * 4 + ["chr8"] * 2, pos=[1500, 3100, 2000, 2600, 1200, 1500])).with_columns(
        ref=pl.lit(""), alt=pl.lit(""), cell=pl.lit("K562"), activity=pl.Series(rng.normal(size=6)),
        fold=pl.Series([1, 2, 1, 2, 1, 2]), held_out=pl.col("chrom") == "chr8")
    el.write_parquet(tmp_path / "el.parquet")
    out2 = tmp_path / "bench2"
    res = run("score", out2, f"m={tmp_path / 'ck.pt'}", *[tmp_path / "el.parquet" if x == tmp_path / "v.parquet" else x for x in base],
              "--ref-only", "--batch", 3)
    assert res.exit_code == 0, res.output + repr(res.exception)
    r2, s2 = np.load(out2 / "pred" / "m" / "ref.npy"), pl.read_parquet(out2 / "pred" / "m" / "sites.parquet")
    assert np.array_equal(r2, np.load(out2 / "pred" / "m" / "alt.npy")) and s2.height == 6
    k2 = s2.with_row_index("k").filter((pl.col("chrom") == "chr1") & (pl.col("pos") == 1500))["k"][0]
    assert np.allclose(r2[k2], ref[a], rtol=1e-4, atol=1e-4)                        # the variant run's reference
    res = run("report-lentimpra", out2)
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert json.loads((out2 / "report_lentimpra.json").read_text())[0]["elements"] == 6
    res = run("report-lentimpra", out2, "--also", out2)                              # "another head": the same one again
    assert res.exit_code == 0, res.output + repr(res.exception)
    both = json.loads((out2 / "report_lentimpra.json").read_text())
    assert len(both) == 2 and both[1]["channels"] == 2 * both[0]["channels"] and both[1]["elements"] == 6


def test_label_head_and_mfass_report(genomes, tmp_path, monkeypatch, device):
    """The splice head: the highest logit per channel within each row's own flank; the MFASS report on it."""
    import torch
    from typer.testing import CliRunner

    from kron_dna import genome as G
    from test_kron_dna_split import small

    if device.type != "cpu":
        pytest.skip("the end-to-end run is the CPU one, with the stand-in for the KronLSTM layer")
    root, hgt = genomes["root"], genomes["hgt"]
    monkeypatch.setattr(VB, "interim_dir", lambda *parts: root.joinpath(*parts))
    bases = np.fromfile(hgt / "bases.u8", dtype=np.uint8)
    lab_dir = tmp_path / "splice"
    lab_dir.mkdir()
    bits = {"donor_plus": 0, "acceptor_plus": 1, "donor_minus": 2, "acceptor_minus": 3}
    np.zeros(bases.size, np.uint8).tofile(lab_dir / "splice.u8")
    (lab_dir / "splice.json").write_text(json.dumps(dict(
        genome="hgt", total_bases=int(bases.size), bits=bits, definition="one base per site, per strand", splice_sha256="x",
        check={k: dict(sites=0) for k in bits})))
    c = pl.read_parquet(hgt / "contigs.parquet").filter(pl.col("chrom") == "chr1").row(0, named=True)
    rows, letters = [], "ACGT"
    for k, pos in enumerate(range(1400, 4400, 150)):
        b = int(bases[c["offset"] + pos - c["start"]])
        if b < 4:
            rows.append(dict(chrom="chr1", pos=pos, ref=letters[b], alt=letters[(b + 1) % 4], strand="+-"[k % 2],
                             exon_mid=pos + 20, half=40 + k, region=["exon", "upstr_intron"][k % 2], sdv=k % 3 == 0,
                             dpsi=-0.1 * k, held_out=False))
    t = pl.DataFrame(rows)
    t.write_parquet(tmp_path / "mfass.parquet")
    cfg = G.KronGenomeConfig(**{**small("v2").config.to_dict(), "xheads": [["splice", 4]], "xhead_kind": "kron",
                                "xhead_bin": 4, "xhead_width": 64})
    torch.manual_seed(0)
    torch.save({"model": G.KronGenome(cfg).state_dict(), "config": cfg.to_dict(), "step": 7}, tmp_path / "ck.pt")
    out = tmp_path / "bench"
    run = lambda *a: CliRunner().invoke(VB.app, [str(x) for x in a])
    res = run("score", out, f"m={tmp_path / 'ck.pt'}", "--variants", tmp_path / "mfass.parquet", "--head", "splice",
              "--store", lab_dir, "--name", "hgt", "--context", 768, "--edge", 64, "--read-col", "exon_mid",
              "--flank-col", "half", "--device", "cpu", "--dtype", "fp32", "--batch", 2)
    assert res.exit_code == 0, res.output + repr(res.exception)
    d = out / "pred" / "m"
    info = json.loads((d / "index.json").read_text())
    ref, alt = np.load(d / "ref.npy"), np.load(d / "alt.npy")
    assert info["kind"] == "binary" and info["ids"] == list(bits) and ref.shape == (t.height, 4)
    assert (ref < 0).any() and not np.allclose(ref, alt)            # logits, not signal
    res = run("report-mfass", out)
    assert res.exit_code == 0, res.output + repr(res.exception)
    rep = json.loads((out / "report_mfass.json").read_text())
    assert rep[0]["variants"] == t.height and 0 <= rep[0]["ap"] <= 1


def test_vexseq_exon_ends():
    """Vex-seq's distances to the splice sites have no zero and follow the transcript: an exon [100, 150) is
    recovered from a variant inside it, before it and after it, on either strand."""
    s = importlib.util.spec_from_file_location("prep_vexseq", Path(__file__).parents[1] / "scripts/kron_dna/prep_vexseq.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    # plus strand: first exon base is 3SS +1, last is 5SS -1; last intron base 3SS -1, first intron base 5SS +1
    assert m.ends(100, 1, -50, "+") == (100, 150) and m.ends(149, 50, -1, "+") == (100, 150)
    assert m.ends(99, -1, -51, "+") == (100, 150) and m.ends(150, 51, 1, "+") == (100, 150)
    # minus strand: the 3' splice site is at the high end
    assert m.ends(149, 1, -50, "-") == (100, 150) and m.ends(100, 50, -1, "-") == (100, 150)
    assert m.ends(150, -1, -51, "-") == (100, 150) and m.ends(99, 51, 1, "-") == (100, 150)


def test_exp_starr_additive_fit():
    """The enhancer x promoter fit recovers each element's strength from an incomplete grid of pairs."""
    sp = importlib.util.spec_from_file_location("prep_exp_starr", Path(__file__).parents[1] / "scripts/kron_dna/prep_exp_starr.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=30), rng.normal(size=40)
    a, b = a - a.mean(), b - b.mean()
    p, e = np.repeat(np.arange(30), 40), np.tile(np.arange(40), 30)
    keep = rng.random(len(p)) < 0.7
    p, e = p[keep], e[keep]
    mu, fa, fb, r2 = m.additive(p, e, 2.0 + a[p] + b[e], 30, 40)
    assert abs(mu - 2.0) < 1e-3 and np.allclose(fa, a, atol=1e-3) and np.allclose(fb, b, atol=1e-3) and r2 > 0.999


def test_a_reporter_head_is_read_as_its_own_number(genomes, tmp_path, monkeypatch, device):
    """A value store's head (reporter activity): the score keeps the head's raw output, signed, as the mean over the
    flank's cells, with no softplus and no count scaling."""
    import torch
    from typer.testing import CliRunner

    from kron_dna import genome as G
    from test_kron_dna_split import small

    if device.type != "cpu":
        pytest.skip("the end-to-end run is the CPU one, with the stand-in for the KronLSTM layer")
    root, hgt = genomes["root"], genomes["hgt"]
    monkeypatch.setattr(VB, "interim_dir", lambda *parts: root.joinpath(*parts))
    c = pl.read_parquet(hgt / "contigs.parquet")
    total = int((c["end"] - c["start"]).sum())
    store = tmp_path / "reporter"
    store.mkdir()
    np.full((-(-total // 4), 2), np.nan, dtype=np.float16).tofile(store / "values.f16")
    (store / "values.json").write_text(json.dumps(dict(ids=["HepG2", "WTC11"], cells=-(-total // 4), bin=4, genome="hgt",
                                                       total_bases=total, encoding="float16 activity")))
    bases = np.fromfile(hgt / "bases.u8", dtype=np.uint8)
    rows = []
    for chrom, pos in [("chr1", 1500), ("chr1", 3100), ("chr8", 1200)]:
        r = c.filter(pl.col("chrom") == chrom).row(0, named=True)
        b = int(bases[r["offset"] + pos - r["start"]])
        if b < 4:
            rows.append(dict(chrom=chrom, pos=pos, ref="ACGT"[b], alt="ACGT"[(b + 1) % 4]))
    pl.DataFrame(rows).write_parquet(tmp_path / "v.parquet")
    cfg = G.KronGenomeConfig(**{**small("v2").config.to_dict(), "xheads": [["reporter", 2]], "xhead_kind": "kron",
                                "xhead_bin": 4, "xhead_width": 64})
    torch.manual_seed(0)
    model = G.KronGenome(cfg)
    torch.save({"model": model.state_dict(), "config": cfg.to_dict(), "step": 7}, tmp_path / "ck.pt")
    out = tmp_path / "bench"
    res = CliRunner().invoke(VB.app, [str(x) for x in (
        "score", out, f"m={tmp_path / 'ck.pt'}", "--variants", tmp_path / "v.parquet", "--head", "reporter", "--store",
        store, "--name", "hgt", "--context", 768, "--edge", 64, "--flank", 32, "--device", "cpu", "--dtype", "fp32")])
    assert res.exit_code == 0, res.output + repr(res.exception)
    d = out / "pred" / "m"
    info = json.loads((d / "index.json").read_text())
    ref, alt = np.load(d / "ref.npy"), np.load(d / "alt.npy")
    assert info["kind"] == "value_binned" and info["ids"] == ["HepG2", "WTC11"] and ref.shape == (len(rows), 2)
    assert (ref < 0).any() or (alt < 0).any()            # raw outputs of an untrained head: not forced positive
    assert not np.allclose(ref, alt) and np.abs(ref).max() < 50


def test_same_rows_ranks_every_model_on_the_rows_all_of_them_scored():
    base = pl.DataFrame(dict(chrom=["1"] * 5, pos=[1, 2, 3, 4, 5], channels=[["a"], ["a", "b"], ["b"], ["a"], ["b"]]))
    a = base.with_columns(pred=pl.Series([.1, .2, float("nan"), .4, .5]), at=pl.Series([0, 1, 2, 3, 4]))
    b = base.head(4).with_columns(pred=pl.Series([1., 2., 3., 4.]), at=pl.Series([9, 8, 7, 6]),       # another order
                                  pred_own=pl.Series([None] * 4, dtype=pl.Float64)).reverse()
    ra, rb = VB.same_rows([a, b], ("pred", "pred_own"))
    assert ra["pos"].to_list() == [1, 2, 4] and sorted(rb["pos"].to_list()) == [1, 2, 4]   # 3: no score in a; 5: not in b
    assert ra.columns == a.columns and rb["pred"].to_list() == [4., 2., 1.]                # a column without values asks nothing
    c = b.with_columns(pred_own=pl.Series([1., float("inf"), 1., 1.]))                     # b reversed: pos 3 has the inf
    assert sorted(VB.same_rows([a, c], ("pred", "pred_own"))[1]["pos"].to_list()) == [1, 2, 4]
    c = b.with_columns(pred_own=pl.Series([float("nan"), 1., 1., 1.]))                     # pos 4 loses its score
    assert VB.same_rows([a, c], ("pred", "pred_own"))[0]["pos"].to_list() == [1, 2]
    assert VB.same_rows([a], ("pred",))[0].height == 5                                     # one model: nothing to match
    with pytest.raises(Exception, match="--labels"):                                       # two models with no row in common
        VB.same_rows([a.head(2), a.tail(2)], ("pred",))


def test_a_paired_interval_resamples_whole_loci():
    rng = np.random.default_rng(0)
    y = rng.random(400) < .5
    a = y + rng.normal(0, 1.0, 400)
    b = y + rng.normal(0, 2.0, 400)
    loci = np.repeat(np.arange(100), 4)                                 # four measurements per variant
    same = VB.paired_ci(VB.auroc, a, a.copy(), y, loci, n_boot=50)
    assert same["diff"] == 0 and same["ci"] == [0.0, 0.0] and same["groups"] == 100 and same["rows"] == 400
    r = VB.paired_ci(VB.auroc, a, b, y, loci, n_boot=200, seed=1)
    assert r["diff"] > 0 and r["ci"][0] < r["diff"] < r["ci"][1] and r["undefined_draws"] == 0
    assert r == VB.paired_ci(VB.auroc, a, b, y, loci, n_boot=200, seed=1)             # the seed fixes the draws
    # rows of one locus that agree with each other: resampling rows would be too sure, loci are wider
    yy, aa, bb = np.repeat(y[:100], 4), np.repeat(a[:100], 4), np.repeat(b[:100], 4)
    wide = VB.paired_ci(VB.auroc, aa, bb, yy, loci, n_boot=200)["ci"]
    narrow = VB.paired_ci(VB.auroc, aa, bb, yy, np.arange(400), n_boot=200)["ci"]
    assert wide[1] - wide[0] > 1.5 * (narrow[1] - narrow[0])
    one = VB.paired_ci(VB.auroc, a[:6], b[:6], np.array([1, 0, 0, 0, 0, 0], bool), np.arange(6), n_boot=50)
    assert one["undefined_draws"] > 0                                    # draws without the one positive are counted
