"""Signal carried over through a chain: straight pieces, a shifted piece, an inverted piece read reversed, new
sequence without a counterpart left NaN, and the earlier chain keeping bases two chains claim."""
from __future__ import annotations

import numpy as np

from kron_dna.prep.lift import ChainMap, Lifted

#  old chrA (300): signal = position. New chrN (400):
#   new [0,100)   <- old [0,100)            straight
#   new [100,150) nothing                    an insertion in the new assembly
#   new [150,250) <- old [100,200)          shifted by the insertion
#   new [250,350) <- old [200,300) reversed  an inversion: new 250 is old 299
#  a second, weaker chain claims new [80,120) <- old chrB [0,40): only [100,120) is still free
CHAIN = """chain 1000 chrA 300 + 0 200 chrN 400 + 0 250 1
100 0 50
100

chain 900 chrA 300 + 200 300 chrN 400 - 50 150 2
100

chain 10 chrB 50 + 0 40 chrN 400 + 80 120 3
40

"""


class FakeBigWig:
    sign = 1.0

    def chroms(self, *a):
        return {"chrA": 300, "chrB": 50}

    def header(self):
        return {}

    def close(self):
        pass

    def values(self, c, a, b, numpy=True):
        return (np.arange(a, b) + (0 if c == "chrA" else 1000)).astype(np.float32)


def test_values_come_from_the_mapped_old_bases(tmp_path):
    p = tmp_path / "old_to_new.over.chain"
    p.write_text(CHAIN)
    m = ChainMap(p)
    bw = Lifted(FakeBigWig(), m)
    assert bw.chroms() == {"chrN": 400}
    x = bw.values("chrN", 0, 400)
    assert np.array_equal(x[:100], np.arange(100))
    assert np.array_equal(x[100:120], 1000 + np.arange(20, 40))          # the weaker chain, where nothing else maps
    assert np.isnan(x[120:150]).all() and np.isnan(x[350:]).all()
    assert np.array_equal(x[150:250], np.arange(100, 200))
    assert np.array_equal(x[250:350], np.arange(299, 199, -1))
    assert m.inverted_bases == 100 and m.covered_bases == 320
    # any sub-range reads the same values, across piece borders and inside the inversion
    for a, b in ((90, 160), (240, 260), (260, 300), (349, 351), (130, 140)):
        assert np.array_equal(bw.values("chrN", a, b), x[a:b], equal_nan=True), (a, b)


def test_a_chromosome_the_chain_lacks_is_all_missing(tmp_path):
    p = tmp_path / "c.chain"
    p.write_text(CHAIN)
    bw = Lifted(FakeBigWig(), ChainMap(p))
    assert np.isnan(bw.values("chrZ", 0, 10)).all()


def test_a_split_follows_its_bases_to_the_new_layout(tmp_path):
    import importlib.util
    from pathlib import Path

    import polars as pl
    spec = importlib.util.spec_from_file_location(
        "lift_split", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "lift_split.py")
    LS = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LS)
    p = tmp_path / "c.chain"
    p.write_text(CHAIN)
    # old layout: chrA in two contigs with a gap [140, 160) outside the layout, then chrB
    old_idx = pl.DataFrame(dict(chrom=["chrA", "chrA", "chrB"], start=[0, 160, 0], end=[140, 300, 50], offset=[0, 140, 280]))
    new_idx = pl.DataFrame(dict(chrom=["chrN"], start=[10], end=[400], offset=[0]))
    old = np.ones(330, dtype=np.uint8)
    old[50:90] = 4                                   # chrA 50..89 held
    old[140 + 60:140 + 100] = 4                      # chrA 220..259 held (second contig starts at 160)
    got = LS.lift_codes(old, old_idx, new_idx, ChainMap(p), unmapped=0)
    new = lambda pos: int(got[pos - 10])
    assert new(49) == 1 and new(50) == 4 and new(89) == 4 and new(90) == 1
    assert new(130) == 0                             # the new assembly's insertion: no counterpart
    assert new(150 + 39) == 1 and new(150 + 40) == 0 and new(150 + 59) == 0 and new(150 + 60) == 1   # old gap 140..159
    # old 220..259 lies in the inverted piece: new position = 250 + (299 - old)
    assert new(250 + 299 - 259) == 4 and new(250 + 299 - 220) == 4 and new(250 + 299 - 219) == 1 and new(250 + 299 - 260) == 1
    assert new(399) == 0


def test_single_old_bases_go_where_the_lifted_reader_reads_them(tmp_path):
    """to_new is the inverse of Lifted.values: every new base that reads old base t is where to_new sends t."""
    p = tmp_path / "c.chain"
    p.write_text(CHAIN)
    m = ChainMap(p)
    x = Lifted(FakeBigWig(), m).values("chrN", 0, 400)
    names, idx, new = m.to_new("chrA", np.arange(300))
    assert names == ["chrN"] and (idx == 0).all()
    assert np.array_equal(x[new], np.arange(300))                       # straight, shifted and inverted pieces
    assert new[0] == 0 and new[100] == 150 and new[299] == 250 and new[200] == 349
    names, idx, new = m.to_new("chrB", np.array([0, 19, 20, 39, 40]))
    assert idx.tolist() == [-1, -1, 0, 0, -1] and new[2:4].tolist() == [100, 119]   # [0,20) lost to the better chain
    _, idx, _ = m.to_new("chrQ", np.array([5]))
    assert idx.tolist() == [-1]
