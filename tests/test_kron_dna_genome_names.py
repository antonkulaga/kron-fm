"""genome_names.py: the aligned FASTA must hold every chromosome of the prepared genome."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "genome_names", Path(__file__).parents[1] / "scripts" / "kron_dna" / "reads_t2t" / "genome_names.py")
gn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gn)


def test_matching_names_give_the_longest_chromosome():
    assert gn.compare({"chr1": 100, "chr2": 300, "chrM": 16}, {"chr1": 100, "chr2": 290}) == ([], "chr2")


def test_other_names_or_a_shorter_sequence_are_named():
    wrong, longest = gn.compare({"1": 100, "chr2": 200}, {"chr1": 100, "chr2": 290})
    assert longest == "chr2" and len(wrong) == 2
    assert "chr1: not in the FASTA index" in wrong and any(w.startswith("chr2: 200 bases") for w in wrong)
    assert gn.compare({"1": 5}, {"chr1": 5})[1] == ""
