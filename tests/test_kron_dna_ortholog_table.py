"""ortholog_table.py: one-to-one both ways, by NCBI's calls alone; a window on the grid inside one stretch."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "ortholog_table", Path(__file__).parents[1] / "scripts" / "kron_dna" / "ortholog_table.py")
ot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ot)


def g(gid, orth=(), chrom="c1", start=0, end=10, strand="+", symbol="x"):
    return dict(gene_id=gid, orth=set(orth), chrom=chrom, start=start, end=end, strand=strand, symbol=symbol)


def test_a_gene_counts_only_when_the_call_is_single_in_both_directions():
    human = {1, 2, 3, 4, 5}
    genes = [g(10, [1]),                    # tagged for human 1: kept
             g(20), g(21, [2]),             # human 2 has two counterparts here (20 by the pair file, 21 by its tag)
             g(30, [3, 4]),                 # names two human genes: counts for neither
             g(40, [9]),                    # its human gene is not protein-coding
             g(50, symbol="GENE5")]         # a shared symbol is no call
    got = ot.one_to_one(genes, human, {20: {2}, 60: {5}})
    assert {h: x["gene_id"] for h, x in got.items()} == {1: 10}
    # the pair file alone is enough, and a tag and a pair that agree are one call
    got = ot.one_to_one([g(20, [2]), g(70)], human, {20: {2}, 70: {5}})
    assert {h: x["gene_id"] for h, x in got.items()} == {2: 20, 5: 70}


def test_the_window_holds_the_first_transcribed_base_in_its_middle_on_the_grid_inside_one_stretch():
    placed = {"c1": [(100, 1100, 0), (2000, 2300, 1000)]}        # two stretches of c1: global 0..1000 and 1000..1300
    starts = {"c1": [100, 2000]}
    w = ot.window_of(g(1, start=600, end=700), placed, starts, 256, 64)
    assert w == (100 + 320, 320)                                  # tss 600 is global 500; 500 - 128 = 372 -> 320
    assert w[1] % 64 == 0 and w[0] <= 600 < w[0] + 256
    m = ot.window_of(g(1, start=600, end=700, strand="-"), placed, starts, 256, 64)
    assert m[0] <= 699 < m[0] + 256 and m[1] == (500 + 99 - 128) // 64 * 64
    # near a stretch's edge the window is moved inside it, still holding the base
    e = ot.window_of(g(1, start=110, end=400), placed, starts, 256, 64)
    assert e == (100, 0)
    z = ot.window_of(g(1, start=1090, end=1099), placed, starts, 256, 64)
    assert z == (100 + 704, 704) and z[0] + 256 <= 1100 and z[0] <= 1090
    # a stretch shorter than the window, a base in a gap, a sequence the layout lacks: no window
    assert ot.window_of(g(1, start=2100, end=2200), placed, starts, 512, 64) is None
    assert ot.window_of(g(1, start=1500, end=1600), placed, starts, 256, 64) is None
    assert ot.window_of(g(1, chrom="c9"), placed, starts, 256, 64) is None
