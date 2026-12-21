"""scripts/kron_dna/prep_bigwig_binned.py: bigWig straight to 128-bp cells, the same quantities as the per-base route."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from test_kron_dna_multigenome import genomes  # noqa: F401  (a fixture)

pyBigWig = pytest.importorskip("pyBigWig")
ROOT = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name] = m                       # the worker pool finds its function by module name
    spec.loader.exec_module(m)
    return m


def test_direct_cells_equal_the_per_base_route(genomes, tmp_path, monkeypatch):
    hgt, root = genomes["hgt"], genomes["root"]
    idx = pl.read_parquet(hgt / "contigs.parquet").sort("offset")
    total = int((idx["end"] - idx["start"]).sum())
    (hgt / "ntv3").mkdir(exist_ok=True)
    np.ones(total, dtype=np.uint8).tofile(hgt / "ntv3" / "split.u8")
    bwd = tmp_path / "bw"
    bwd.mkdir()
    rng = np.random.default_rng(0)
    for fid in ("ENCFFA", "ENCFFB"):
        bw = pyBigWig.open(str(bwd / f"{fid}.bigWig"), "w")
        sizes = [(r["chrom"], int(r["end"])) for r in idx.iter_rows(named=True)]
        bw.addHeader(sizes)
        for c, n in sizes:
            v = np.where(rng.random(n) < 0.3, rng.gamma(1.0, 3.0, n), 0.0)
            bw.addEntries(c, 0, values=v.astype(np.float64), span=1, step=1)
        bw.close()
    sel = tmp_path / "select.tsv"
    sel.write_text("experiment\tfile\tassay\tbiosample\ttarget\toutput_type\n"
                   "E1\tENCFFA\tChIP-seq\tK562\tH3K4me3\tfold change over control\n"
                   "E2\tENCFFB\tChIP-seq\tHepG2\tH3K27ac\tfold change over control\n")
    BB = load("prep_bigwig_binned")
    monkeypatch.setattr(BB, "interim_dir", lambda *p: root.joinpath(*p))
    out = tmp_path / "direct"
    BB.main(sel, bwd, out, name="hgt", bin=16, workers=1, scale_percentile=99.99, convert_only=False,
            provenance=None, check_cells=200, split=None)
    meta = json.loads((out / "binned.json").read_text())
    # the per-base route's encoding, built here (its own main checks 131 kb windows the test genome lacks)
    PB = load("prep_bigwig_tracks")
    rows = [(r["chrom"], r["start"], r["end"], r["offset"]) for r in idx.iter_rows(named=True)]
    scales = []
    dense = np.zeros((total, 2), dtype=np.uint8)
    for k, fid in enumerate(("ENCFFA", "ENCFFB")):
        bw = pyBigWig.open(str(bwd / f"{fid}.bigWig"))
        sc = PB.scale_of(bw, rows, 99.99)
        scales.append(sc)
        for c, s0, e0, off in rows:
            v = np.nan_to_num(bw.values(c, s0, e0, numpy=True))
            dense[off:off + e0 - s0, k] = np.clip(np.log1p(np.maximum(v, 0)) / sc * 255.0, 0, 255).astype(np.uint8)
        bw.close()
    assert np.allclose(meta["scales"], scales)                             # the same encoding
    dj = dict(scales=scales)
    cells = meta["cells"]
    lg = np.memmap(out / "log1p.f16", dtype=np.float16, mode="r", shape=(cells, 2)).astype(np.float32)
    tg = np.memmap(out / "target.f16", dtype=np.float16, mode="r", shape=(cells, 2)).astype(np.float32)
    n_full = total // 16
    want_lg = (np.asarray(dense[:n_full * 16]).astype(np.float32) / 255 * np.array(dj["scales"])).reshape(n_full, 16, 2).mean(1)
    assert np.allclose(lg[:n_full], want_lg, atol=2e-3, rtol=2e-3)
    BT = load("bin_track_store")
    x = np.asarray(dense[:n_full * 16])
    want_t = BT.targets_np(x, np.array(dj["scales"], dtype=np.float32), np.array(meta["nonzero_mean"], dtype=np.float32),
                           np.zeros(2, dtype=bool)).reshape(n_full, 16, 2).mean(1)
    assert np.allclose(tg[:n_full], want_t, atol=5e-3, rtol=5e-3)
    # the check reads the raw signal, unclipped: here the scale falls back to log1p(1) (no 100 kb window to sample in
    # the test genome), so much of the signal is clipped and r stays near 0.9; real tracks clip at their 99.99th
    assert all(t["check_pearson_cells_vs_bigwig"] > 0.5 for t in meta["tracks"])


def test_a_negative_minus_strand_file_gives_the_same_cells(genomes, tmp_path, monkeypatch):
    """ENCODE's minus-strand PRO-cap and eCLIP files hold their signal as negative numbers: read as they are, the
    track would be all zeros. The same signal written positive and negative gives identical cells, the negative one
    marked sign -1; a file with both signs is left as it is."""
    hgt, root = genomes["hgt"], genomes["root"]
    idx = pl.read_parquet(hgt / "contigs.parquet").sort("offset")
    total = int((idx["end"] - idx["start"]).sum())
    (hgt / "ntv3").mkdir(exist_ok=True)
    np.ones(total, dtype=np.uint8).tofile(hgt / "ntv3" / "split.u8")
    bwd = tmp_path / "bw"
    bwd.mkdir()
    sizes = [(r["chrom"], int(r["end"])) for r in idx.iter_rows(named=True)]
    for fid, sign in (("POS", 1.0), ("NEG", -1.0)):
        rng = np.random.default_rng(0)
        bw = pyBigWig.open(str(bwd / f"{fid}.bigWig"), "w")
        bw.addHeader(sizes)
        for c, n in sizes:
            v = np.where(rng.random(n) < 0.3, rng.gamma(1.0, 3.0, n), 0.0)
            bw.addEntries(c, 0, values=(sign * v).astype(np.float64), span=1, step=1)
        bw.close()
    sel = tmp_path / "select.tsv"
    sel.write_text("experiment\tfile\tassay\tbiosample\ttarget\toutput_type\tchannel\n"
                   "E1\tPOS\tPRO-cap\tK562\t\tplus strand signal of unique reads\tE1_P\n"
                   "E1\tNEG\tPRO-cap\tK562\t\tminus strand signal of unique reads\tE1_M\n")
    BB = load("prep_bigwig_binned")
    monkeypatch.setattr(BB, "interim_dir", lambda *p: root.joinpath(*p))
    out = tmp_path / "store"
    BB.main(sel, bwd, out, name="hgt", bin=16, workers=1, scale_percentile=99.99, convert_only=False,
            provenance=None, check_cells=200, split=None)
    meta = json.loads((out / "binned.json").read_text())
    assert meta["ids"] == ["E1_P", "E1_M"] and [t["sign"] for t in meta["tracks"]] == [1.0, -1.0]
    tg = np.memmap(out / "target.f16", dtype=np.float16, mode="r", shape=(meta["cells"], 2))
    assert float(np.abs(np.asarray(tg[:, 1])).max()) > 0 and np.array_equal(np.asarray(tg[:, 0]), np.asarray(tg[:, 1]))
    assert all(t["check_pearson_cells_vs_bigwig"] > 0.5 and t["negative_values"] == 0 for t in meta["tracks"])
    from kron_dna.prep.bigwig import Signed

    class Mixed:                                                     # both signs: not a strand convention
        def header(self):
            return dict(minVal=-2.0, maxVal=3.0)
    assert Signed(Mixed()).sign == 1.0


def test_weak_signal_survives_exact_binning_and_a_changed_source_is_built_again(genomes, tmp_path, monkeypatch):
    """A signal under one byte step is zero in the byte encoding and kept by ``--exact``; and a track's cached
    cells are used again only when they came from the same file and settings."""
    import os

    hgt, root = genomes["hgt"], genomes["root"]
    idx = pl.read_parquet(hgt / "contigs.parquet").sort("offset")
    total = int((idx["end"] - idx["start"]).sum())
    (hgt / "ntv3").mkdir(exist_ok=True)
    np.ones(total, dtype=np.uint8).tofile(hgt / "ntv3" / "split.u8")
    bwd = tmp_path / "bw"
    bwd.mkdir()
    sizes = [(r["chrom"], int(r["end"])) for r in idx.iter_rows(named=True)]

    def write(level: float, seed: int) -> None:
        rng = np.random.default_rng(seed)
        bw = pyBigWig.open(str(bwd / "W.bigWig"), "w")
        bw.addHeader(sizes)
        for c, n in sizes:
            bw.addEntries(c, 0, values=np.where(rng.random(n) < 0.3, level, 0.0), span=1, step=1)
        bw.close()

    sel = tmp_path / "select.tsv"
    sel.write_text("experiment\tfile\tassay\tbiosample\ttarget\toutput_type\nE1\tW\tsplice-donor\tliver\t\tusage\n")
    BB = load("prep_bigwig_binned")
    monkeypatch.setattr(BB, "interim_dir", lambda *p: root.joinpath(*p))
    cells = -(-total // 16)
    read = lambda out: np.fromfile(out / "log1p.f16", dtype=np.float16).astype(np.float32)
    run = lambda out, exact: BB.main(sel, bwd, out, name="hgt", bin=16, workers=1, scale_percentile=99.99,
                                     convert_only=False, provenance=None, check_cells=200, split=None, exact=exact)
    write(0.001, 0)                              # log1p 0.001: under the byte step of this scale (0.69 / 255)
    run(tmp_path / "bytes", False)
    run(tmp_path / "exact", True)
    assert read(tmp_path / "bytes").shape == (cells,) and not read(tmp_path / "bytes").any()
    kept = read(tmp_path / "exact")
    assert abs(float(kept.mean()) / (0.3 * np.log1p(0.001)) - 1) < 0.1
    meta = json.loads((tmp_path / "exact" / "binned.json").read_text())
    assert meta["exact"] and meta["encoding"].startswith("signal as read")
    # the same folder again: byte encoding asked now, so the exact cells are stale and are not used
    run(tmp_path / "exact", False)
    assert not read(tmp_path / "exact").any()
    # and a source file that changed (other positions) is read again
    run(tmp_path / "exact", True)
    before = read(tmp_path / "exact")
    write(0.001, 1)
    os.utime(bwd / "W.bigWig", ns=(1, 1))        # whatever the clock's grain, the file's time differs
    run(tmp_path / "exact", True)
    assert not np.array_equal(read(tmp_path / "exact"), before)
    # constants taken from another store: the same scale and non-zero mean, whatever this file would give
    other = tmp_path / "other"
    other.mkdir()
    (other / "binned.json").write_text(json.dumps(dict(tracks=[dict(file="W")], scales=[2.5], nonzero_mean=[0.004])))
    BB.main(sel, bwd, tmp_path / "fixed", name="hgt", bin=16, workers=1, scale_percentile=99.99, convert_only=False,
            provenance=None, check_cells=200, split=None, exact=True, constants=other)
    got = json.loads((tmp_path / "fixed" / "binned.json").read_text())
    assert got["scales"] == [2.5] and got["nonzero_mean"] == [0.004] and got["constants_taken"] == 1
    assert np.allclose(read(tmp_path / "fixed"), read(tmp_path / "exact"), atol=1e-6)      # log1p cells do not depend on them


def test_a_log2_ratio_file_is_read_as_the_ratio():
    from kron_dna.prep.bigwig import Pow2

    class Fake:
        def values(self, *a, **k):
            return np.array([-1.0, 0.0, 3.0, np.nan])

    got = Pow2(Fake()).values("chr1", 0, 4)
    assert got[:3].tolist() == [0.5, 1.0, 8.0] and np.isnan(got[3]) and Pow2(Fake()).sign == 1.0


def test_cache_is_stale_when_the_assay_turns_rna_but_an_older_cache_without_the_flag_holds():
    spec = importlib.util.spec_from_file_location(
        "pbb_key", Path(__file__).parents[1] / "scripts" / "kron_dna" / "prep_bigwig_binned.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    key = dict(source="a.bigWig", size=1, bin=128, rna=True)
    assert m.same_build(dict(key), key)
    assert not m.same_build(dict(key, rna=False), key)          # the selection's assay changed: rebuild
    assert m.same_build({k: v for k, v in key.items() if k != "rna"}, key)   # written before the flag existed
    assert not m.same_build(dict(key, bin=32), key) and not m.same_build(None, key)


def test_rows_sharing_a_channel_are_stored_as_the_mean_of_their_files(genomes, tmp_path, monkeypatch):
    """An experiment's replicates, one file each, listed under one channel: the store holds the cells of their
    per-base mean, the same as a single file that holds that mean. A base one file lacks counts as zero there, and
    so does a contig it does not list; a channel with one row is built as before."""
    hgt, root = genomes["hgt"], genomes["root"]
    idx = pl.read_parquet(hgt / "contigs.parquet").sort("offset")
    total = int((idx["end"] - idx["start"]).sum())
    (hgt / "ntv3").mkdir(exist_ok=True)
    np.ones(total, dtype=np.uint8).tofile(hgt / "ntv3" / "split.u8")
    bwd = tmp_path / "bw"
    bwd.mkdir()
    sizes = [(r["chrom"], int(r["end"])) for r in idx.iter_rows(named=True)]
    assert len(sizes) > 1
    rng = np.random.default_rng(0)
    counts = {fid: {c: np.where(rng.random(n) < 0.3, rng.integers(1, 9, n), 0).astype(np.float64) for c, n in sizes}
              for fid in ("R1", "R2", "R3")}
    last = sizes[-1][0]

    def write(fid, vals, leave_out=()):
        bw = pyBigWig.open(str(bwd / f"{fid}.bigWig"), "w")
        bw.addHeader([s for s in sizes if s[0] not in leave_out])
        for c, n in sizes:
            if c in leave_out:
                continue
            nz = np.flatnonzero(vals[c])                    # only the bases with reads: the rest has no value
            bw.addEntries([c] * len(nz), nz.tolist(), ends=(nz + 1).tolist(), values=vals[c][nz].tolist())
        bw.close()

    write("R1", counts["R1"])
    write("R2", counts["R2"], leave_out=(last,))            # a count file without the contig that holds no read
    write("R3", counts["R3"])
    mean = {c: (counts["R1"][c] + (0 if c == last else counts["R2"][c]) + counts["R3"][c]) / 3 for c, _ in sizes}
    write("MEAN", mean)
    head = "experiment\tfile\tassay\tbiosample\ttarget\toutput_type\tbio_reps\tchannel\n"
    row = lambda f, r, ch: f"E1\t{f}\tPRO-cap\tK562\t\tplus strand signal of unique reads\t{r}\t{ch}\n"
    (tmp_path / "reps.tsv").write_text(head + row("R1", "1", "E1_P") + row("R2", "2", "E1_P") + row("R3", "2", "E1_P")
                                       + "E2\tR1x\tPRO-cap\tK562\t\tplus strand signal of unique reads\t1\tE2_P\n")
    (tmp_path / "one.tsv").write_text(head + row("MEAN", "1,2", "E1_P")
                                      + "E2\tR1x\tPRO-cap\tK562\t\tplus strand signal of unique reads\t1\tE2_P\n")
    write("R1x", counts["R1"])
    BB = load("prep_bigwig_binned")
    monkeypatch.setattr(BB, "interim_dir", lambda *p: root.joinpath(*p))
    run = lambda sel, out: BB.main(tmp_path / sel, bwd, tmp_path / out, name="hgt", bin=16, workers=1,
                                   scale_percentile=99.99, convert_only=False, provenance=None, check_cells=200,
                                   split=None, exact=True)
    run("reps.tsv", "reps")
    run("one.tsv", "one")
    a, b = (json.loads((tmp_path / d / "binned.json").read_text()) for d in ("reps", "one"))
    assert a["ids"] == b["ids"] == ["E1_P", "E2_P"]
    t0 = a["tracks"][0]
    assert t0["file"] == "R1+R2+R3" and t0["files"] == ["R1", "R2", "R3"] and t0["replicates"] == ["1", "2", "2"]
    assert t0["contigs_not_listed"] == {"R1": 0, "R2": 1, "R3": 0}
    assert "files" not in a["tracks"][1] and a["tracks"][1]["file"] == "R1x"
    assert "1 of 2 channels" in a["replicates"] and b["replicates"] == "one file per channel"
    assert np.allclose(a["scales"], b["scales"]) and np.allclose(a["nonzero_mean"], b["nonzero_mean"])
    for kind in ("target", "log1p"):
        x, y = (np.fromfile(tmp_path / d / f"{kind}.f16", dtype=np.float16).reshape(-1, 2) for d in ("reps", "one"))
        assert float(np.abs(x[:, 0]).max()) > 0 and np.allclose(x, y, atol=1e-3, rtol=1e-3)
    # a second run takes every track's cells from the first (found 20 Dec 2026: the key gained ``chain`` after the
    # cache was asked, so a rerun built every track again and a piecewise ``--convert-only`` build saved nothing)
    cell = lambda: {p.name: p.stat().st_ino for p in (tmp_path / "reps" / "cells").glob("*.f16")}
    before = cell()
    run("reps.tsv", "reps")
    assert len(before) == 4 and cell() == before
    # the mean differs from any one replicate: the single-file channel beside it is not the mean
    x = np.fromfile(tmp_path / "reps" / "log1p.f16", dtype=np.float16).reshape(-1, 2)
    assert not np.allclose(x[:, 0], x[:, 1], atol=1e-3)
    # the build's own check reads the mean of the files again, unclipped (the test genome's scale clips at 1, as above)
    assert t0["check_pearson_cells_vs_bigwig"] > 0.5
    assert t0["check_pearson_cells_vs_bigwig"] == pytest.approx(b["tracks"][0]["check_pearson_cells_vs_bigwig"], abs=1e-6)
    # another store's constants for a channel that is now a mean: by file the mean keeps its own (no such file
    # there), by channel id it takes them, so a head trained on that store goes on with every scale and divisor
    was = tmp_path / "was"
    was.mkdir()
    (was / "binned.json").write_text(json.dumps(dict(ids=["E1_P", "E2_P"], tracks=[dict(file="R1"), dict(file="R1x")],
                                                     scales=[1.5, 2.5], nonzero_mean=[0.7, 0.004])))
    fixed = lambda sel, out, by: BB.main(tmp_path / sel, bwd, tmp_path / out, name="hgt", bin=16, workers=1,
                                         scale_percentile=99.99, convert_only=False, provenance=None, check_cells=200,
                                         split=None, exact=True, constants=was, constants_by=by)
    fixed("reps.tsv", "by-file", "file")
    fixed("reps.tsv", "by-channel", "channel")
    f, c = (json.loads((tmp_path / d / "binned.json").read_text()) for d in ("by-file", "by-channel"))
    assert f["constants_taken"] == 1 and f["constants_by"] == "file"
    assert f["scales"][0] == a["scales"][0] and f["nonzero_mean"] == [a["nonzero_mean"][0], 0.004]
    assert c["constants_taken"] == 2 and c["constants_by"] == "channel"
    assert c["scales"] == [1.5, 2.5] and c["nonzero_mean"] == [0.7, 0.004] and a["constants_by"] is None
    # its cells are those of the mean held in one file and built with the same constants given by file
    (was / "binned.json").write_text(json.dumps(dict(ids=["x", "y"], tracks=[dict(file="MEAN"), dict(file="R1x")],
                                                     scales=[1.5, 2.5], nonzero_mean=[0.7, 0.004])))
    fixed("one.tsv", "one-fixed", "file")
    for kind in ("target", "log1p"):
        x, y, own = (np.fromfile(tmp_path / d / f"{kind}.f16", dtype=np.float16).reshape(-1, 2)
                     for d in ("by-channel", "one-fixed", "reps"))
        assert np.allclose(x, y, atol=1e-3, rtol=1e-3)
        if kind == "target":                                # another divisor: another target
            assert not np.allclose(x[:, 0], own[:, 0], atol=1e-3)
    # the old ceiling's price is recorded: the share of the mean's non-zero bases above log1p = 1.5, counted here
    flat = np.concatenate([mean[ch] for ch, _ in sizes])
    assert c["tracks"][0]["above_scale_share"] == pytest.approx(
        float((np.log1p(flat) > 1.5).sum()) / float((flat > 0).sum()), abs=1e-9)
    assert 0 < c["tracks"][0]["above_scale_share"] < 1
    with pytest.raises(Exception, match="'file' or 'channel'"):
        fixed("reps.tsv", "nope", "id")
    # the two rows of a channel must be one experiment and output type
    (tmp_path / "bad.tsv").write_text(head + row("R1", "1", "E1_P")
                                      + "E9\tR2\tPRO-cap\tK562\t\tplus strand signal of unique reads\t2\tE1_P\n")
    with pytest.raises(Exception, match="differ in experiment"):
        run("bad.tsv", "bad")


def test_the_mean_reader_keeps_a_base_no_file_has_missing_and_refuses_unlike_signs():
    from kron_dna.prep.bigwig import Mean

    class Fake:
        def __init__(self, vals, sign=1.0, n=4):
            self.vals, self.sign, self.n = np.array(vals, dtype=np.float32), sign, n

        def chroms(self, *a):
            return {"c": self.n}

        def values(self, c, a, z, numpy=True):
            return self.vals[a:z]

        def close(self):
            pass

    m = Mean([Fake([1.0, np.nan, 4.0, np.nan]), Fake([3.0, 2.0, np.nan, np.nan]), Fake([2.0, 1.0], n=2)])
    got = m.values("c", 0, 4)
    assert got[:3].tolist() == [2.0, 1.0, pytest.approx(4 / 3)] and np.isnan(got[3]) and m.chroms() == {"c": 4}
    assert m.chroms("c") == 4 and m.chroms("other") is None
    with pytest.raises(ValueError, match="one sign"):
        Mean([Fake([1.0]), Fake([1.0], sign=-1.0)])
