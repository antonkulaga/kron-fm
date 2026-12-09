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
