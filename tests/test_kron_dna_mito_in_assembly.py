"""mito_in_assembly.py: gene names, the nearest relatives, miniprot's answer per contig, the verdict, the length filter."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "mito_in_assembly", Path(__file__).parents[1] / "scripts" / "kron_dna" / "mito_in_assembly.py")
ma = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ma)


def test_gene_names_of_several_schools_become_the_thirteen():
    same = {"COX1": ["COX1", "COI", "CO1", "cox1", "MT-CO1", "COXI"], "COX3": ["COIII", "COX3", "mt-Co3"],
            "CYTB": ["CYTB", "cob", "CYB", "MT-CYB"], "ND4L": ["ND4L", "nad4L", "NADH4L", "MT-ND4L"],
            "ND4": ["ND4", "nad4"], "ATP6": ["ATP6", "ATPase6", "atp6", "A6", "MT-ATP6"], "ATP8": ["ATPase 8", "atp8"]}
    for want, names in same.items():
        for n in names:
            assert ma.gene_of(n) == want, n
    assert ma.gene_of("", "cytochrome c oxidase subunit III") == "COX3"
    assert ma.gene_of("", "cytochrome c oxidase subunit I") == "COX1"
    assert ma.gene_of("", "NADH dehydrogenase subunit 4L") == "ND4L"
    assert ma.gene_of("", "NADH dehydrogenase subunit 4") == "ND4"
    assert ma.gene_of("", "ATP synthase F0 subunit 8") == "ATP8"
    assert ma.gene_of("", "cytochrome b") == "CYTB"
    assert ma.gene_of("orf123", "LAGLIDADG homing endonuclease") == ""
    assert ma.gene_of("COX11") == "" and ma.gene_of("ND7") == ""


def test_proteins_are_read_once_per_gene_the_longest_and_only_the_thirteen():
    text = (">lcl|X_prot_1 [gene=ND1] [protein=NADH dehydrogenase subunit 1]\nMAAA\nLL*\n"
            ">lcl|X_prot_2 [gene=ND1] [protein=NADH dehydrogenase subunit 1]\nMA\n"
            ">lcl|X_prot_3 [protein=cytochrome b]\nMCC\n"
            ">lcl|X_prot_4 [gene=orf9] [protein=hypothetical protein]\nMKK\n")
    assert ma.read_cds_aa(text, "X.1") == [("X.1|CYTB", "MCC"), ("X.1|ND1", "MAAALL")]


PARENT = {1: 1, 10: 1, 20: 10, 21: 10, 30: 20, 31: 20, 32: 21, 40: 1}      # 30, 31 in genus 20; 32 in genus 21; 40 far


def test_the_nearest_relative_shares_the_lowest_ancestor_and_the_target_is_never_its_own_bait():
    lines = {sp: ma.lineage(sp, PARENT) for sp in (30, 31, 32, 40)}
    got = ma.nearest(30, lines, PARENT)
    assert [g[2] for g in got] == [31, 32, 40] and got[0][:2] == (1, 20) and got[1][:2] == (2, 10)
    assert 30 not in [g[2] for g in got]


def paf(q, qlen, qs, qe, contig, match, aln, score, fs=0, st=0, tlen=16000):
    return "\t".join(map(str, [q, qlen, qs, qe, "+", contig, tlen, 100, 100 + aln, match, aln, 0,
                               f"AS:i:{score}", f"fs:i:{fs}", f"st:i:{st}"])) + "\n"


def test_a_gene_counts_once_per_contig_by_its_best_alignment_and_only_when_most_of_the_protein_aligns():
    lines = [paf("A.1|COX1", 500, 0, 500, "ctg1", 1200, 1500, 900),
             paf("B.1|COX1", 500, 0, 480, "ctg1", 1000, 1440, 700, fs=1),      # a second bait, worse: not counted
             paf("A.1|ND1", 300, 0, 100, "ctg1", 250, 300, 100),               # a third of the protein: dropped
             paf("A.1|CYTB", 380, 10, 370, "ctg2", 900, 1080, 600, st=2),
             "A.1|ND6\t170\t0\t0\t*\t*\t0\t0\t0\t0\t0\t0\n"]                    # unmapped
    got = ma.paf_genes(lines)
    assert set(got) == {"ctg1", "ctg2"} and set(got["ctg1"]) == {"COX1"}
    assert got["ctg1"]["COX1"]["bait"] == "A.1" and got["ctg1"]["COX1"]["identity"] == 0.8
    assert got["ctg1"]["COX1"]["frameshifts"] == 0 and got["ctg2"]["CYTB"]["stops"] == 2


def test_the_verdict_needs_the_genes_a_mitogenomes_length_and_whole_reading_frames():
    assert ma.verdict(13, 16_500, 16_800) == "whole"
    assert ma.verdict(11, 14_000, 16_800) == "whole"
    assert ma.verdict(13, 34_000, 16_800) == "long"                  # longer and no repeat: joined to something else
    assert ma.verdict(13, 34_000, 16_800, unit=16_700) == "whole, one unit of a repeat"
    assert ma.verdict(13, 16_500, 16_800, broken=3) == "damaged"     # a nuclear copy decays; two slips are allowed
    assert ma.verdict(13, 16_500, 16_800, broken=2) == "whole"
    assert ma.verdict(13, 9_000, 16_800) == "fragment"               # every gene cannot be there at half the length
    assert ma.verdict(6, 16_500, 16_800) == "fragment"
    assert ma.verdict(2, 16_500, 16_800) == "none"                   # two genes: as likely a nuclear copy


def _random_dna(n, seed):
    import random
    r = random.Random(seed)
    return "".join(r.choice("ACGT") for _ in range(n))


def test_a_circle_read_round_twice_gives_one_copys_length_and_a_plain_sequence_gives_none():
    unit = _random_dna(5000, 1)
    twice = unit[1200:] + unit + unit[:900]                          # starts mid-circle, 1.94 copies
    assert ma.unit_of_repeat(twice, 4000, 7500) == (5000, 1.0)
    assert ma.unit_of_repeat(_random_dna(9700, 2), 4000, 7500) == (0, 0.0)
    assert ma.unit_of_repeat(unit + _random_dna(4700, 3), 4000, 7500) == (0, 0.0)     # a mitogenome joined to something else
    assert ma.unit_of_repeat(twice, 6000, 7500) == (0, 0.0)          # a shift outside a mitogenome's length is not looked for


def test_a_few_differences_between_the_copies_still_count_as_a_repeat():
    unit = _random_dna(5000, 4)
    other = list(unit)
    for i in range(0, 5000, 250):                                    # 20 differences in 5000: 99.6 % equal
        other[i] = "A" if other[i] != "A" else "C"
    p, same = ma.unit_of_repeat(unit + "".join(other), 4000, 7500)
    assert p == 5000 and 0.99 < same < 1.0


def test_a_control_is_returned_by_either_of_its_accessions_whatever_the_version():
    assert ma.returned("NC_001.2", "NC_001.1,CM_9.1") and ma.returned("CM_9.1", "NC_001.1,CM_9.1")
    assert not ma.returned("NW_5.1", "NC_001.1,CM_9.1") and not ma.returned("", "NC_001.1")


def test_short_sequences_pass_long_ones_do_not_and_a_named_mitochondrion_passes_at_any_length_read(tmp_path):
    fa = tmp_path / "a.fa"
    fa.write_text(">chr1 big\n" + "ACGT" * 50 + "\n" + "ACGT" * 50 + "\n>u1 unplaced\nACGTAC\nGT\n>tiny\nAC\n"
                  ">m1 mitochondrion, complete genome\n" + "A" * 30 + "\n")
    recs = list(ma.fasta_records(fa, max_len=10))
    assert [(h.split()[0], n) for h, _, n in recs] == [("chr1", 400), ("u1", 8), ("tiny", 2), ("m1", 30)]
    assert recs[0][1] == []                                          # over ten times the bound: its bases are not kept
    kept = list(ma.keep_lengths(iter(recs), 4, 10))
    assert [(h.split()[0], s, named) for h, s, named in kept] == [("u1", "ACGTACGT", False), ("m1", "A" * 30, True)]


def test_the_best_contig_has_the_best_verdict_then_the_most_genes_then_the_better_alignments():
    rows = [dict(contig="a", verdict="fragment", n_genes=5, score=900), dict(contig="b", verdict="whole", n_genes=13, score=400),
            dict(contig="c", verdict="whole", n_genes=13, score=500), dict(contig="d", verdict="long", n_genes=13, score=999)]
    assert ma.best_contig(rows)["contig"] == "c" and ma.best_contig([]) is None


def test_a_control_is_returned_by_its_record_or_by_an_equal_second_copy_of_it():
    rows = [dict(contig="NW_1.1", genes="A,B", score=19131), dict(contig="NC_9.1", genes="A,B", score=19116),
            dict(contig="NW_2.1", genes="A", score=900)]
    assert ma.same_copy(rows[1], rows, "NC_9.1,KP1.1")
    assert ma.same_copy(rows[0], rows, "NC_9.1,KP1.1")               # another copy: same genes, score within 1 %
    assert not ma.same_copy(rows[2], rows, "NC_9.1,KP1.1")
    assert not ma.same_copy(rows[0], rows[:1], "NC_9.1")             # the record itself was not found: nothing to equal
