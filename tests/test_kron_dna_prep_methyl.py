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
