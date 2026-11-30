"""prep_gtex_junctions.py: which sample columns count for which tissue, the summing of the matrix's triplets, and
where a junction's donor and acceptor lie on each strand."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "prep_gtex_junctions", Path(__file__).parents[1] / "scripts" / "kron_dna" / "prep_gtex_junctions.py")
gtex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gtex)


def test_a_sample_counts_for_its_tissue_only_when_gtex_kept_it():
    meta = [dict(rail_id="7", SMTSD="Adipose - Subcutaneous", SMAFRZE="RNASEQ"),
            dict(rail_id="8", SMTSD="Adipose - Visceral (Omentum)", SMAFRZE="RNASEQ"),
            dict(rail_id="9", SMTSD="Adipose - Subcutaneous", SMAFRZE="EXCLUDE")]
    tissues, col = gtex.columns_by_tissue(["8", "9", "7", "5"], meta)
    assert tissues == ["Adipose - Subcutaneous", "Adipose - Visceral (Omentum)"]
    assert col.tolist() == [1, -1, 0, -1]                              # excluded, and a column without metadata
    assert gtex.slug(tissues[1]) == "adipose-visceral-omentum"


def test_triplets_add_up_per_junction_and_tissue():
    reads, samples = np.zeros((3, 2), np.int64), np.zeros((3, 2), np.int32)
    col_tissue = np.array([0, 0, 1, -1])
    row, col, count = np.array([1, 1, 1, 3, 3]), np.array([1, 2, 3, 4, 2]), np.array([5, 2, 9, 100, 1])
    gtex.add_chunk(reads, samples, col_tissue, row, col, count)
    assert reads.tolist() == [[7, 9], [0, 0], [1, 0]] and samples.tolist() == [[2, 1], [0, 0], [1, 0]]


def test_the_donor_is_the_introns_first_base_in_the_transcripts_direction():
    start, end = np.array([11, 11, 31, 31]), np.array([20, 25, 40, 40])          # 1-based, inclusive
    strand, reads = np.array(["+", "+", "-", "?"]), np.array([3.0, 4.0, 5.0, 99.0])
    got = gtex.site_counts(start, end, strand, reads)
    assert got[("donor", "+")][0].tolist() == [10] and got[("donor", "+")][1].tolist() == [7.0]   # shared donor adds
    assert got[("acceptor", "+")][0].tolist() == [19, 24] and got[("acceptor", "+")][1].tolist() == [3.0, 4.0]
    assert got[("donor", "-")][0].tolist() == [39] and got[("acceptor", "-")][0].tolist() == [30]
    assert got[("donor", "-")][1].tolist() == [5.0]                    # the junction without a strand is left out


def test_a_junction_is_annotated_when_any_annotation_names_it():
    import polars as pl

    got = pl.DataFrame({"annotated": ["0", "gC26,vG19", "1"]}).with_columns(gtex.annotated_flag(pl.col("annotated")))
    assert got["annotated"].to_list() == [0, 1, 1]


def test_local_usage_is_the_share_of_crossing_reads_that_use_the_site():
    # plus strand: exon skipping. Introns 11-20 and 31-40 include the middle exon (90 reads each), 11-40 skips it (10)
    start, end = np.array([11, 31, 11]), np.array([20, 40, 40])
    strand, reads = np.array(["+", "+", "+"]), np.array([90.0, 90.0, 10.0])
    got = gtex.local_usage(start, end, strand, reads, min_reads=10)
    pos, val = got[("donor", "+")]
    assert pos.tolist() == [10, 30] and np.allclose(val, [1.0, 0.9])          # the first donor is used by all 100
    pos, val = got[("acceptor", "+")]
    assert pos.tolist() == [19, 39] and np.allclose(val, [0.9, 1.0])          # the middle exon's acceptor: 90 of 100
    weak = gtex.local_usage(start, end, strand, reads / 20, min_reads=10)     # 5 reads at most: no share is given
    assert len(weak[("donor", "+")][0]) == 0
    assert gtex.skipping(np.array([10, 20, 25, 39]), np.array([10]), np.array([39]), np.array([7.0])).tolist() == [0, 7, 7, 0]
