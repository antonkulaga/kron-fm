"""prep_methyl.py: CpG tables pooled into cells by reads, and a cell without enough reads left unknown."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "prep_methyl", Path(__file__).parents[1] / "scripts" / "kron_dna" / "prep_methyl.py")
methyl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(methyl)


def test_cpgs_are_pooled_by_reads_and_an_uncovered_cell_is_unknown():
    layout = {"chr1": (np.array([10, 100]), np.array([30, 140]), np.array([0, 20])),     # a gap from 30 to 100
              "chr2": (np.array([0]), np.array([16]), np.array([60]))}
    reads, meth = np.zeros(10), np.zeros(10)
    chrom = np.array(["chr2", "chr1", "chr1", "chr1", "chr1", "chrUn", "chr1"])
    pos = np.array([3, 10, 11, 50, 100, 5, 20])                       # 50 lies in the gap, chrUn is not in the layout
    cov = np.array([4.0, 10.0, 30.0, 9.0, 2.0, 7.0, 0.0])             # the last CpG has no read
    pct = np.array([50.0, 100.0, 0.0, 100.0, 100.0, 100.0, 0.0])
    assert methyl.add_table(reads, meth, layout, chrom, pos, cov, pct, 8) == 4
    assert reads.tolist() == [40.0, 0, 2.0, 0, 0, 0, 0, 4.0, 0, 0]     # chr1:100 is global base 20, cell 2
    assert meth.tolist() == [10.0, 0, 2.0, 0, 0, 0, 0, 2.0, 0, 0]
    methyl.add_table(reads, meth, layout, chrom, pos, cov, pct, 8)     # a second replicate adds its reads
    frac = methyl.fraction(meth, reads, 5)
    assert np.allclose(frac[[0, 7]], [0.25, 0.5]) and np.isnan(frac[[1, 2, 3]]).all()   # cell 2: 4 reads, under 5


def test_cpgs_of_another_assembly_go_where_the_chain_sends_them(tmp_path):
    """--chain: an old CpG lands at its new position (shifted, inverted), one with no counterpart is dropped, and the
    pooled cells equal those of a table written on the new assembly directly."""
    from kron_dna.prep.lift import ChainMap
    from test_kron_dna_lift import CHAIN
    (tmp_path / "c.chain").write_text(CHAIN)
    ch = ChainMap(tmp_path / "c.chain")
    c, p = methyl.lifted(ch, np.array(["chrA", "chrA", "chrA", "chrB", "chrZ"]), np.array([5, 120, 290, 30, 1]))
    assert c.tolist() == ["chrN", "chrN", "chrN", "chrN", ""] and p[:4].tolist() == [5, 170, 259, 110]
    layout = {"chrN": (np.array([0]), np.array([400]), np.array([0]))}
    cov, pct = np.array([4.0, 6.0, 8.0, 10.0, 3.0]), np.array([100.0, 50.0, 0.0, 25.0, 100.0])
    r1, m1, r2, m2 = (np.zeros(4) for _ in range(4))
    assert methyl.add_table(r1, m1, layout, c, p, cov, pct, 128) == 4
    methyl.add_table(r2, m2, layout, np.array(["chrN"] * 4), np.array([5, 170, 259, 110]), cov[:4], pct[:4], 128)
    assert r1.tolist() == r2.tolist() == [4.0 + 10.0, 6.0, 8.0, 0]   # new 5, 110 | 170 | 259 and m1.tolist() == m2.tolist()
