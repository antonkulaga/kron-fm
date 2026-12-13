"""prep_cpg_store.py: sites placed on the layout and kept beside their own rows, refusals of positions that are not
CpGs, and a benchmark cut that ``cpg_bench.py`` reads."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PC = load("prep_cpg_store")
CB = load("cpg_bench")

# chrB sorts before chrA in the file but after it on the layout; chrA has a gap from 40 to 100
LAYOUT = {"chrA": (np.array([0, 100]), np.array([40, 160]), np.array([0, 40])),
          "chrB": (np.array([0]), np.array([80]), np.array([100]))}
TOTAL = 180


def toy(seed=0):
    """A genome of A with CG at every 4th layout base, and a table of its CpGs in file order chrB, chrA, with one
    site in chrA's gap and one on an unplaced contig."""
    bases = np.zeros(TOTAL, dtype=np.uint8)
    g = np.arange(2, TOTAL - 2, 4)
    bases[g], bases[g + 1] = PC.C, PC.G
    chrom, pos = PC.named(LAYOUT, g)
    order = np.argsort(-g)                                 # file order: not the layout's
    chrom, pos = chrom[order], pos[order]
    chrom = np.r_[chrom, np.array(["chrA", "chrUn"], dtype=object)]
    pos = np.r_[pos, [50, 6]]
    rng = np.random.default_rng(seed)
    values = rng.random((len(pos), 5)).astype(np.float32)
    values[rng.random(values.shape) < .2] = np.nan
    return bases, chrom, pos, values, g, order


def test_placed_and_named_are_inverse_and_a_gap_is_off_the_layout():
    chrom = np.array(["chrA", "chrA", "chrA", "chrB", "chrA", "chrUn", "chrA"], dtype=object)
    pos = np.array([0, 39, 100, 5, 50, 1, 160])
    g = PC.placed(LAYOUT, chrom, pos)
    assert g.tolist() == [0, 39, 40, 105, -1, -1, -1]
    c, p = PC.named(LAYOUT, g[:4])
    assert c.tolist() == chrom[:4].tolist() and p.tolist() == pos[:4].tolist()


def test_the_store_keeps_each_site_with_its_own_row_in_layout_order(tmp_path):
    bases, chrom, pos, values, g, order = toy()
    meta = PC.build(chrom, pos, values, list("abcde"), tmp_path, LAYOUT, TOTAL, bases, "toy", "toy")
    assert (meta["sites"], meta["sites_listed"], meta["sites_off_layout"], meta["cg_share"]) == (len(g), len(g) + 2, 2, 1.0)
    m, gpos, v = PC.open_store(tmp_path)
    assert gpos.tolist() == g.tolist()
    want = values[:len(g)][np.argsort(order)].astype(np.float16)       # file row of each layout-ordered site
    assert np.array_equal(v, want, equal_nan=True) and np.isnan(v).any()


def test_copy_rows_reads_scattered_rows_too():
    src = np.arange(4000, dtype=np.float32).reshape(1000, 4) / 4000
    rows = np.array([999, 0, 500, 3, 3, 998])
    dst = np.zeros((6, 4), dtype=np.float16)
    lo, hi = PC.copy_rows(src, rows, dst, step=4)
    assert np.array_equal(dst, src[rows].astype(np.float16)) and lo == 0 and hi == src[999, 3]


def test_positions_that_are_not_cytosines_of_a_cpg_or_values_that_are_not_fractions_stop_it(tmp_path):
    bases, chrom, pos, values, g, order = toy()
    with pytest.raises(ValueError, match="C followed by G"):
        PC.build(chrom, pos + 1, values, list("abcde"), tmp_path / "a", LAYOUT, TOTAL, bases, "toy", "toy")
    with pytest.raises(ValueError, match="fraction"):
        PC.build(chrom, pos, values * 100, list("abcde"), tmp_path / "b", LAYOUT, TOTAL, bases, "toy", "toy")
    assert not (tmp_path / "b" / "values.f16").exists() and not (tmp_path / "b" / "cpg.json").exists()
    with pytest.raises(ValueError, match="twice"):
        PC.build(np.r_[chrom, chrom[:1]], np.r_[pos, pos[:1]], np.r_[values, values[:1]], list("abcde"),
                 tmp_path / "c", LAYOUT, TOTAL, bases, "toy", "toy")
    with pytest.raises(ValueError, match="profiles"):
        PC.build(chrom, pos, values, list("abcd"), tmp_path / "d", LAYOUT, TOTAL, bases, "toy", "toy")


def test_the_benchmark_cut_is_one_chromosome_with_the_train_mean_of_the_other_and_scores(tmp_path):
    bases, chrom, pos, values, g, order = toy()
    PC.build(chrom, pos, values, list("abcde"), tmp_path / "s", LAYOUT, TOTAL, bases, "toy", "toy")
    rec = PC.cut(tmp_path / "s", tmp_path / "b", LAYOUT, ["chrB"], ["chrB"])
    on_b = g >= 100
    kept = values[:len(g)][np.argsort(order)].astype(np.float16)
    assert rec["n"] == int(on_b.sum()) and (tmp_path / "b" / "chrom.txt").read_text() == "chrB\n" * rec["n"]
    assert np.fromfile(tmp_path / "b" / "pos.i64", dtype=np.int64).tolist() == (g[on_b] - 100).tolist()
    meta, want = CB.open_bench(tmp_path / "b")
    assert np.array_equal(want, kept[on_b], equal_nan=True)
    assert np.allclose(rec["profile_train_mean"], np.nanmean(kept[~on_b].astype(np.float64), 0))
    assert rec["sites_sha256"] == CB.sites_digest(tmp_path / "b")
    d = tmp_path / "b" / "pred" / "self"
    d.mkdir(parents=True)
    np.nan_to_num(np.asarray(want), nan=.5).tofile(d / "values.f16")
    (d / "index.json").write_text(json.dumps(dict(ids=meta["ids"], sites_sha256=rec["sites_sha256"], scale="fraction")))
    CB.report(tmp_path / "b", min_profiles=3, draws=10)
    assert json.loads((tmp_path / "b" / "report.json").read_text())["models"]["self"]["within_profile"] > .999
    with pytest.raises(ValueError, match="frozen"):
        PC.cut(tmp_path / "s", tmp_path / "b", LAYOUT, ["chrB"], ["chrB"])


def test_a_listed_or_drawn_cut_takes_those_sites_and_refuses_one_the_store_lacks(tmp_path):
    bases, chrom, pos, values, g, order = toy()
    PC.build(chrom, pos, values, list("abcde"), tmp_path / "s", LAYOUT, TOTAL, bases, "toy", "toy")
    listed = (np.array(["chrB", "chrB"], dtype=object), np.array([14, 2]))          # layout bases 114 and 102
    rec = PC.cut(tmp_path / "s", tmp_path / "l", LAYOUT, ["chrB"], ["chrB"], sites=listed)
    assert rec["n"] == 2 and np.fromfile(tmp_path / "l" / "pos.i64", dtype=np.int64).tolist() == [2, 14]
    with pytest.raises(ValueError, match="not in the store"):
        PC.cut(tmp_path / "s", tmp_path / "m", LAYOUT, ["chrB"], ["chrB"],
               sites=(np.array(["chrB"], dtype=object), np.array([3])))
    a = PC.cut(tmp_path / "s", tmp_path / "d1", LAYOUT, ["chrB"], ["chrB"], n=5, seed=7)
    b = PC.cut(tmp_path / "s", tmp_path / "d2", LAYOUT, ["chrB"], ["chrB"], n=5, seed=7)
    assert a["n"] == 5 and a["sites_sha256"] == b["sites_sha256"] and a["drawn"]["sites"] == "5 of 19, seed 7"
    assert PC.cut(tmp_path / "s", tmp_path / "d3", LAYOUT, ["chrB"], ["chrB"], n=99)["drawn"]["sites"] == "all"
    assert rec["drawn"]["sites"] == "listed"


def test_the_training_mean_cannot_take_in_a_benchmark_chromosome(tmp_path):
    bases, chrom, pos, values, g, order = toy()
    PC.build(chrom, pos, values, list("abcde"), tmp_path / "s", LAYOUT, TOTAL, bases, "toy", "toy")
    with pytest.raises(ValueError, match="leave out every benchmark chromosome"):
        PC.cut(tmp_path / "s", tmp_path / "a", LAYOUT, ["chrA", "chrB"], ["chrA"])
    with pytest.raises(ValueError, match="not in the genome's layout"):
        PC.cut(tmp_path / "s", tmp_path / "b", LAYOUT, ["chrB"], ["chrB", "chr99"])
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()
    rec = PC.cut(tmp_path / "s", tmp_path / "c", LAYOUT, [" chrB"], ["chrB ", "chrB"])     # stray blanks are not names
    kept = values[:len(g)][np.argsort(order)].astype(np.float16)
    assert rec["chroms"] == ["chrB"] and np.allclose(rec["profile_train_mean"], np.nanmean(kept[g < 100].astype(np.float64), 0))


def test_the_store_command_reads_a_bed_and_an_hdf5_dataset(tmp_path, monkeypatch):
    import h5py
    import polars as pl

    import kron_core.paths as paths

    bases, chrom, pos, values, g, order = toy()
    gdir = tmp_path / "genome" / "toy"
    gdir.mkdir(parents=True)
    bases.tofile(gdir / "bases.u8")
    pl.DataFrame(dict(chrom=["chrA", "chrA", "chrB"], start=[0, 100, 0], end=[40, 160, 80],
                      offset=[0, 40, 100])).write_parquet(gdir / "contigs.parquet")
    monkeypatch.setattr(paths, "interim_dir", lambda *p: tmp_path.joinpath(*p))
    (tmp_path / "s.bed").write_text("".join(f"{c}\t{p + 1}\t{p + 3}\tx\n" for c, p in zip(chrom, pos)))   # 1-based
    with h5py.File(tmp_path / "v.h5", "w") as f:
        f.create_dataset("targets", data=values)
    (tmp_path / "ids.txt").write_text("a\nb\nc\nd\ne\n")
    PC.store(tmp_path / "s.bed", tmp_path / "v.h5", tmp_path / "out", name="toy", source="toy",
             ids=tmp_path / "ids.txt", dataset="targets", shift=-1)
    meta, gpos, v = PC.open_store(tmp_path / "out")
    assert meta["ids"] == list("abcde") and gpos.tolist() == g.tolist() and meta["listed_positions_shifted_by"] == -1
    with pytest.raises(ValueError, match="C followed by G"):
        PC.store(tmp_path / "s.bed", tmp_path / "v.h5", tmp_path / "out0", name="toy", source="toy",
                 ids=tmp_path / "ids.txt", dataset="targets", shift=0)
    (tmp_path / "t.tsv").write_text("chrB\t15\nchrB\t3\n")                       # 1-based cytosines
    PC.bench(tmp_path / "out", tmp_path / "bench", chroms="chrB", sites=tmp_path / "t.tsv", n=0, seed=0,
             train_without="", shift=-1)
    assert np.fromfile(tmp_path / "bench" / "pos.i64", dtype=np.int64).tolist() == [2, 14]
