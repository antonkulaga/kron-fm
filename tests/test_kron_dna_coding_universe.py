"""prep_coding_universe: the nine substitutions of a codon, on both strands, with their protein consequence."""
import importlib.util
from pathlib import Path

import numpy as np

from kron_dna.prep.translate import CODON, COMP

spec = importlib.util.spec_from_file_location(
    "prep_coding_universe", Path(__file__).parents[1] / "scripts" / "kron_dna" / "prep_coding_universe.py")
CU = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CU)
CODE = {b: i for i, b in enumerate("ACGT")}


def rows_of(seq: str, glob: np.ndarray, minus: bool):
    codes = np.array([CODE.get(b, 4) for b in seq]).reshape(-1, 3)
    s = CU.substitutions(glob, codes, minus)
    return [dict(g=int(s["g"][i]), ref="ACGT"[s["ref"][i]], alt="ACGT"[s["alt"][i]], residue=int(s["residue"][i]),
                 codon_pos=int(s["codon_pos"][i]), wt=chr(s["wt"][i]), mt=chr(s["mt"][i]), kind=CU.KINDS[s["kind"][i]])
            for i in range(len(s["g"]))]


def test_every_substitution_agrees_with_translating_the_changed_codon():
    seq = "ATGGCTTGGTAACGN"                                           # M A W * then a codon with an unknown base
    glob = np.arange(100, 115).reshape(-1, 3)
    rows = rows_of(seq, glob, minus=False)
    assert len(rows) == 4 * 9                                        # the codon with N is passed over
    for r in rows:
        k = r["residue"]
        codon = seq[3 * k:3 * k + 3]
        assert r["g"] == 100 + 3 * k + r["codon_pos"] and r["ref"] == codon[r["codon_pos"]] != r["alt"]
        changed = codon[:r["codon_pos"]] + r["alt"] + codon[r["codon_pos"] + 1:]
        assert r["wt"] == CODON[codon] and r["mt"] == CODON[changed]
        want = ("start_lost" if k == 0 and r["mt"] != r["wt"] else "synonymous" if r["mt"] == r["wt"] else
                "stop_gained" if r["mt"] == "*" else "stop_lost" if r["wt"] == "*" else "missense")
        assert r["kind"] == want
    kinds = [r["kind"] for r in rows]
    assert kinds.count("start_lost") == 9 and "stop_lost" in kinds and "stop_gained" in kinds and "synonymous" in kinds
    assert len({(r["g"], r["alt"]) for r in rows}) == len(rows)


def test_the_minus_strand_gives_plus_strand_alleles():
    coding = "ATGGCTTGG"                                             # read on the minus strand
    glob = np.arange(208, 199, -1).reshape(-1, 3)                    # descending offsets, reading order
    rows = rows_of(coding, glob, minus=True)
    assert len(rows) == 27
    for r in rows:
        k, p = r["residue"], r["codon_pos"]
        codon = coding[3 * k:3 * k + 3]
        assert r["g"] == 208 - (3 * k + p) and r["ref"] == COMP[codon[p]]            # the genome's own base
        changed = codon[:p] + COMP[r["alt"]] + codon[p + 1:]
        assert r["wt"] == CODON[codon] and r["mt"] == CODON[changed]


def test_a_mutation_class_and_its_reverse_complement_are_one():
    bases = np.array([CODE.get(b, 4) for b in "ACGTTCGAAN"], dtype=np.uint8)
    g = np.array([1, 5, 2, 8])                                       # A[C>T]G; T[C>A]G; C[G>A]T = A[C>T]G; next to N
    key = CU.context(bases, g, np.array([1, 1, 2, 0]), np.array([3, 0, 0, 1]))
    assert key[0] == key[2] and key[0] != key[1] and key[3] == -1 and 0 <= key[:3].min() and key[:3].max() < 96
    every = {int(CU.context(np.array([a, r, b], dtype=np.uint8), np.array([1]), np.array([r]), np.array([x]))[0])
             for a in range(4) for b in range(4) for r in range(4) for x in range(4) if x != r}
    assert every == set(range(96))


def test_the_sample_is_matched_by_class_and_reads_as_clinvar(tmp_path):
    rng = np.random.default_rng(1)
    key = rng.integers(0, 5, 4000)
    key[:7] = -1
    benign = rng.random(4000) < np.where(key == 0, .6, .1)           # class 0 is mostly benign: it runs short of others
    rows = CU.matched(benign, key, 0, seed=3)
    assert (key[rows] >= 0).all() and len(set(rows)) == len(rows)
    for k in range(5):
        b, o = int((benign[rows] & (key[rows] == k)).sum()), int((~benign[rows] & (key[rows] == k)).sum())
        assert b == o == min(int((benign & (key == k)).sum()), int((~benign & (key == k)).sum())) > 0
    capped = CU.matched(benign, key, 100, seed=3)
    assert int(benign[capped].sum()) == 100 == int((~benign[capped]).sum())
    assert not np.array_equal(capped, CU.matched(benign, key, 100, seed=4))

    import polars as pl
    from kron_dna.variants import read_clinvar
    s = pl.DataFrame(dict(chrom=["chr1", "chr1", "chr2"], pos=[100, 100, 7], ref=["A", "A", "G"], alt=["C", "T", "A"],
                          id=["w0", "w1", "w2"], transcript=["T1", "T1", "T2"], label=[1, 0, 1]))
    CU.write_vcf(s, {"T1": "GENE1"}, tmp_path / "sample.vcf")
    back = read_clinvar(tmp_path / "sample.vcf").sort("id")
    assert back["label"].to_list() == [1, 0, 1] and back["pos"].to_list() == [100, 100, 7]
    assert back["alt"].to_list() == ["C", "T", "A"] and back["genes"].to_list() == [["GENE1"], ["GENE1"], ["T2"]]
    assert [c.removeprefix("chr") for c in back["chrom"].to_list()] == ["1", "1", "2"]
