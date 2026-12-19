"""prep_hic.py: a version-9 .hic file written here (both block layouts, short and wide fields) is read back."""
import importlib.util
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import polars as pl

spec = importlib.util.spec_from_file_location(
    "prep_hic", Path(__file__).parents[1] / "scripts" / "kron_dna" / "prep_hic.py")
ph = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ph)

BIN, BLOCK = 100, 4                                                    # 4 cells per block along the diagonal


def text(s: str) -> bytes:
    return s.encode() + b"\0"


def block_rows(recs, wide: bool) -> bytes:
    """Layout 1 (rows of cells); ``wide``: int32 cells and float counts instead of int16."""
    x0, y0 = min(r[0] for r in recs), min(r[1] for r in recs)
    rows: dict[int, list] = {}
    for x, y, c in recs:
        rows.setdefault(y - y0, []).append((x - x0, c))
    i, cf = ("i", "f") if wide else ("h", "h")
    out = struct.pack("<iiibbbb", len(recs), x0, y0, int(wide), int(wide), int(wide), 1) + struct.pack("<" + i, len(rows))
    for y, cells in sorted(rows.items()):
        out += struct.pack("<" + i + i, y, len(cells)) + b"".join(struct.pack("<" + i + cf, x, c) for x, c in cells)
    return zlib.compress(out)


def block_dense(recs) -> bytes:
    """Layout 2 (a dense rectangle of int16 counts, -32768 for no record)."""
    x0, y0 = min(r[0] for r in recs), min(r[1] for r in recs)
    w, h = max(r[0] for r in recs) - x0 + 1, max(r[1] for r in recs) - y0 + 1
    grid = np.full((h, w), -32768, dtype="<i2")
    for x, y, c in recs:
        grid[y - y0, x - x0] = c
    return zlib.compress(struct.pack("<iiibbbbih", len(recs), x0, y0, 0, 0, 0, 2, w * h, w) + grid.tobytes())


def write_hic(path: Path, lengths: dict[str, int], counts: dict[str, np.ndarray], vectors: dict[str, np.ndarray]) -> None:
    names = ["All"] + list(lengths)
    head = text("HIC") + struct.pack("<iq", 9, 0) + text("hg38") + struct.pack("<qq", 0, 0)
    head += struct.pack("<i", 1) + text("software") + text("test")
    head += struct.pack("<i", len(names)) + b"".join(text(n) + struct.pack("<q", lengths.get(n, 0)) for n in names)
    head += struct.pack("<ii", 1, BIN) + struct.pack("<i", 0)
    body, master, norm_at = bytearray(head), {}, {}
    for k, name in enumerate(lengths, start=1):
        m = counts[name]
        cells = len(m)
        columns = cells // BLOCK + 1
        blocks: dict[int, list] = {}
        for x in range(cells):
            for y in range(x, cells):
                if m[x, y]:
                    depth = int(np.log2(1 + (y - x) / np.sqrt(2) / BLOCK))
                    blocks.setdefault(depth * columns + (x + y) // 2 // BLOCK, []).append((x, y, int(m[x, y])))
        index = []
        for j, (number, recs) in enumerate(sorted(blocks.items())):
            data = block_dense(recs) if j % 3 == 0 else block_rows(recs, wide=j % 3 == 1)
            index.append((number, len(body), len(data)))
            body += data
        master[f"{k}_{k}"] = len(body)
        total = float(m.sum() + np.triu(m, 1).sum())
        body += struct.pack("<iii", k, k, 1) + text("BP") + struct.pack("<iffffiiii", 0, total, 0, 0, 0, BIN, BLOCK, columns,
                                                                       len(index))
        body += b"".join(struct.pack("<iqi", *e) for e in index)
        norm_at[k] = len(body)
        body += struct.pack("<q", cells) + vectors[name].astype("<f4").tobytes()
    master_at = len(body)
    body += struct.pack("<qi", 0, len(master)) + b"".join(text(k) + struct.pack("<qi", v, 0) for k, v in master.items())
    body += struct.pack("<i", 0) + struct.pack("<i", 0)                # no expected vectors
    nvi_at = len(body)
    body += struct.pack("<i", len(norm_at)) + b"".join(
        text("SCALE") + struct.pack("<i", k) + text("BP") + struct.pack("<iqq", BIN, at, 0) for k, at in norm_at.items())
    struct.pack_into("<q", body, 8, master_at)
    struct.pack_into("<qq", body, 8 + 8 + len(text("hg38")), nvi_at, len(body) - nvi_at)
    path.write_bytes(bytes(body))


def test_a_written_file_is_read_back(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    lengths = {"chr1": 3950, "chr2": 2000}                             # 40 cells (the last one short) and 20
    counts, vectors = {}, {}
    for name, n in (("chr1", 40), ("chr2", 20)):
        i, j = np.indices((n, n))
        m = np.triu(rng.poisson(200.0 / (1 + np.abs(i - j)))).astype(np.int64)
        m[5, :] = m[:, 5] = 0                                          # an empty cell: no vector entry
        counts[name] = m
        v = rng.uniform(0.5, 2.0, n)
        v[5] = np.nan
        vectors[name] = v
    write_hic(tmp_path / "x.hic", lengths, counts, vectors)
    hic = ph.Hic(tmp_path / "x.hic")
    assert hic.version == 9 and hic.genome == "hg38" and hic.chroms[1] == ("chr1", 3950) and hic.resolutions == [BIN]
    out = tmp_path / "out"
    ph.main(tmp_path / "x.hic", out, bin=BIN, reach=1000, norm="SCALE", chroms="chr1,chr2", check=True)
    info = json.loads((out / "hic.json").read_text())
    assert info["diagonals"] == 11 and info["sum_read_over_file"] == {"chr1": 1.0, "chr2": 1.0}
    table = pl.read_parquet(out / "chroms.parquet")
    assert table["cells"].to_list() == [40, 20] and table["offset"].to_list() == [0, 40] and table["masked"].to_list() == [1, 1]
    got = np.fromfile(out / "contacts.f16", dtype=np.float16).reshape(60, 11).astype(np.float64)
    expected = np.fromfile(out / "expected.f32", dtype=np.float32).astype(np.float64)
    want, num, den = {}, np.zeros(11), np.zeros(11)
    for name in ("chr1", "chr2"):
        m, v = counts[name], vectors[name]
        n = len(m)
        w = np.full((n, 11), np.nan)
        for d in range(11):
            for a in range(n - d):
                w[a, d] = m[a, a + d] / (v[a] * v[a + d])
        want[name] = w
        num, den = num + np.nansum(w, 0), den + (~np.isnan(w)).sum(0)
    assert np.allclose(expected, num / den, rtol=1e-5)
    whole = np.concatenate([want["chr1"], want["chr2"]]) / (num / den)
    assert np.array_equal(np.isnan(got), np.isnan(whole)) and np.isnan(got[5]).all() and np.isnan(got[39, 1:]).all()
    assert np.allclose(got[~np.isnan(got)], whole[~np.isnan(whole)], rtol=2e-3)       # float16
    near = tmp_path / "near"                                           # without the check only the near blocks are read
    ph.main(tmp_path / "x.hic", near, bin=BIN, reach=1000, norm="SCALE", chroms="chr1,chr2", check=False)
    assert (near / "contacts.f16").read_bytes() == (out / "contacts.f16").read_bytes()


def test_without_a_vector_the_raw_counts_are_kept_and_only_empty_cells_masked(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    i, j = np.indices((30, 30))
    m = np.triu(rng.poisson(100.0 / (1 + np.abs(i - j))) + 1).astype(np.int64)
    m[7, :] = m[:, 7] = 0
    write_hic(tmp_path / "x.hic", {"chr1": 3000}, {"chr1": m}, {"chr1": np.ones(30)})
    out = tmp_path / "out"
    ph.main(tmp_path / "x.hic", out, bin=BIN, reach=500, norm="NONE", chroms="chr1", check=True)
    got = np.fromfile(out / "contacts.f16", dtype=np.float16).reshape(30, 6).astype(np.float64)
    expected = np.fromfile(out / "expected.f32", dtype=np.float32).astype(np.float64)
    assert np.isnan(got[7]).all() and np.isnan(got[5, 2]) and not np.isnan(got[8, 0])
    assert np.isclose(got[10, 3] * expected[3], m[10, 13], rtol=2e-3)
    band = np.zeros((4, 3))
    band[1, 0], band[2, 1] = 2, 5                                     # cell 1 with itself, cells 2 and 3 together
    assert np.array_equal(np.isnan(ph.covered(band)), [True, False, False, False])


def test_held_out_chromosomes_stay_out_of_the_expected_curve():
    assert ph.in_curve("chr1", set()) and ph.in_curve("chr8", set())
    assert not ph.in_curve("chr8", {"chr8", "chr9"}) and ph.in_curve("chr10", {"chr8", "chr9"})
    assert not ph.in_curve("chrX", set())                              # never a sex chromosome


def test_the_two_halves_of_a_library_add_back_to_it():
    """The whole point of a split replicate: nothing is lost or counted twice, so the pair really is one
    library divided, not two samples of it."""
    counts = np.array([0.0, 1.0, 5.0, 40.0, 1000.0])
    a = ph.split_counts(counts, seed=7, which=0, stream=3)
    b = ph.split_counts(counts, seed=7, which=1, stream=3)
    assert np.array_equal(a + b, counts)
    assert (a >= 0).all() and (b >= 0).all()


def test_a_pair_with_no_read_stays_empty_in_both_halves():
    a = ph.split_counts(np.zeros(6), seed=1, which=0)
    b = ph.split_counts(np.zeros(6), seed=1, which=1)
    assert not a.any() and not b.any()


def test_a_half_is_the_same_however_often_it_is_asked_for():
    counts = np.array([3.0, 17.0, 250.0])
    assert np.array_equal(ph.split_counts(counts, 5, 0, 2), ph.split_counts(counts, 5, 0, 2))


def test_each_block_draws_its_own_coins_so_the_halves_do_not_repeat_a_pattern():
    counts = np.full(200, 20.0)
    one = ph.split_counts(counts, 5, 0, stream=1)
    two = ph.split_counts(counts, 5, 0, stream=2)
    assert not np.array_equal(one, two)


def test_the_split_is_fair_on_average():
    counts = np.full(4000, 50.0)
    a = ph.split_counts(counts, 11, 0)
    assert abs(a.mean() / 50.0 - 0.5) < 0.02


def test_a_side_that_is_not_a_side_is_refused():
    for which in (-1, 2):
        try:
            ph.split_counts(np.array([4.0]), 0, which)
        except ValueError as e:
            assert "half" in str(e)
        else:
            raise AssertionError(f"side {which} should be refused")


def test_a_negative_count_is_refused_rather_than_split():
    try:
        ph.split_counts(np.array([5.0, -1.0]), 0, 0)
    except ValueError as e:
        assert "negative" in str(e)
    else:
        raise AssertionError("a negative count should be refused")


def test_a_split_half_is_written_as_a_half_and_the_two_halves_hold_the_whole_library(tmp_path: Path) -> None:
    """End to end: two random halves of one library hold it between them, so their disagreement is read
    sampling alone (they share library preparation and mapping, so they are not technical replicates). Their
    raw counts must add back to the whole library's, and each must say in its own hic.json which half it is
    so a half is never read downstream as a whole library."""
    rng = np.random.default_rng(4)
    lengths = {"chr1": 2000}
    i, j = np.indices((20, 20))
    m = np.triu(rng.poisson(300.0 / (1 + np.abs(i - j)))).astype(np.int64)
    counts = {"chr1": m}
    vectors = {"chr1": np.full(20, 1.0)}
    write_hic(tmp_path / "x.hic", lengths, counts, vectors)
    hic = ph.Hic(tmp_path / "x.hic")
    k = hic.index_of("chr1")
    whole = ph.band(hic, k, BIN, 6)[0]
    a = ph.band(hic, k, BIN, 6, split=(9, 0))[0]
    b = ph.band(hic, k, BIN, 6, split=(9, 1))[0]
    assert np.array_equal(a + b, whole), "the halves must hold the library between them"
    assert a.sum() > 0 and b.sum() > 0 and not np.array_equal(a, b)
    assert abs(a.sum() / whole.sum() - 0.5) < 0.05

    out = tmp_path / "half0"
    ph.main(tmp_path / "x.hic", out, bin=BIN, reach=500, norm="NONE", chroms="chr1", split_half=0, split_seed=9)
    info = json.loads((out / "hic.json").read_text())
    assert info["split_half"] == 0 and info["split_seed"] == 9 and "split_note" in info
    full = tmp_path / "full"
    ph.main(tmp_path / "x.hic", full, bin=BIN, reach=500, norm="NONE", chroms="chr1")
    assert "split_half" not in json.loads((full / "hic.json").read_text())
    assert (out / "contacts.f16").read_bytes() != (full / "contacts.f16").read_bytes()


def test_a_split_that_is_not_a_half_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    i, j = np.indices((12, 12))
    write_hic(tmp_path / "x.hic", {"chr1": 1200},
              {"chr1": np.triu(rng.poisson(100.0 / (1 + np.abs(i - j)))).astype(np.int64)},
              {"chr1": np.full(12, 1.0)})
    out = tmp_path / "bad"
    try:
        ph.main(tmp_path / "x.hic", out, bin=BIN, reach=500, norm="NONE", chroms="chr1", split_half=3)
    except Exception as e:
        assert "split-half" in str(e)
    else:
        raise AssertionError("a third half should be refused")
    assert not out.exists(), "nothing should be written when the arguments are refused"
