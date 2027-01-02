"""mito_store_add.py: which found sequences enter the store, the checks on each, and the row it becomes."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "mito_store_add", Path(__file__).parents[1] / "scripts" / "kron_dna" / "mito_store_add.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)


def row(**kw):
    base = dict(genome="frog_x", role="target", species="Rana x", verdict="whole", contig="NW_1.1", length="16000",
                unit="", n_genes="12", missing="ATP8", identity="0.8", frameshifts="0", stops="0", bait_distance="family")
    base["class"] = "Amphibia"
    return dict(base, **kw)


def test_only_targets_judged_whole_enter_never_a_control_a_long_or_a_damaged_one():
    found = [row(), row(genome="b", verdict="whole, one unit of a repeat"), row(genome="c", verdict="long"),
             row(genome="d", verdict="damaged"), row(genome="e", verdict="fragment"), row(genome="f", verdict="none"),
             row(genome="g", role="control")]
    assert [r["genome"] for r in ms.taken_rows(found)] == ["frog_x", "b"]


def test_a_fasta_must_hold_one_record_and_gives_its_name_and_upper_case_sequence():
    assert ms.read_fasta_one(">NW_1.1 whole, 8 bases\nacgt\nACGT\n") == ("NW_1.1", "ACGTACGT")
    with pytest.raises(ValueError):
        ms.read_fasta_one(">a\nAC\n>b\nGT\n")


def test_a_sequence_is_checked_against_its_row():
    seq = "ACGT" * 4000
    assert ms.check_sequence("NW_1.1", seq, row()) == []
    assert ms.check_sequence("NW_1.1", seq[:9000], row(unit="9000", length="30000")) == []     # a unit: its own length
    bad = ms.check_sequence("NW_9.9", seq[:100] + "N" * 900, row())
    assert any("NW_9.9" in b for b in bad) and any("bases where" in b for b in bad) and any("unknown" in b for b in bad)
    assert any("letters" in b for b in ms.check_sequence("NW_1.1", "ACGU" * 4000, row()))


def test_the_store_row_of_a_found_mitogenome():
    r = ms.new_record(row(), 16000, 500, 2, 8400)
    assert r == dict(chrom="NW_1.1", start=0, end=16000, offset=500, code=2, circular=False, organism="Rana x",
                     kingdom="Metazoa", held_out=False, held_out_v1=None, source="own assembly, unlabelled scaffold",
                     code_source="taxonomy", species_taxid=8400, roster_genomes="frog_x")
    u = ms.new_record(row(verdict="whole, one unit of a repeat", unit="17000", length="50000"), 17000, 0, 2, 1)
    assert u["circular"] is True and u["source"] == "own assembly, one unit of a repeated scaffold"   # a whole circle


def circle(n: int, seed: int = 0) -> str:
    import random
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(n))


def mutate(s: str, at: list[int]) -> str:
    out = list(s)
    for i in at:
        out[i] = {"A": "C", "C": "G", "G": "T", "T": "A"}[out[i]]
    return "".join(out)


def test_edit_distance_within_its_band_and_capped_beyond_it():
    assert ms.edit_distance("ACGTACGT", "ACGTACGT", 4) == 0
    assert ms.edit_distance("ACGTACGT", "ACGAACGT", 4) == 1            # a substitution
    assert ms.edit_distance("ACGTACGT", "ACGACGTT", 4) == 2            # a deletion and an insertion
    assert ms.edit_distance("AAAAAAAA", "CCCCCCCC", 3) == 4            # more than the band: band + 1
    assert ms.edit_distance("ACGT", "ACGTACGTAC", 3) == 4              # lengths further apart than the band


def test_an_end_overlap_is_found_at_any_length_with_its_edits():
    """The review's five cases in kind: a circle read 1.05 to 1.5 times, the second reading with 0 to many edits."""
    c = circle(16000)
    assert ms.end_overlap(c) == (0, 0)                                  # one turn: the ends do not meet
    assert ms.end_overlap(c + c[:822]) == (822, 0)                      # 1.05 turns, exact (the scan's rule missed it)
    assert ms.end_overlap(c + c[:3891]) == (3891, 0)
    six = mutate(c[:2655], [100, 600, 1100, 1600, 2100, 2600])
    assert ms.end_overlap(c + six) == (2655, 6)
    many = mutate(c[:8000], list(range(50, 8000, 80)))                  # 100 substitutions
    assert ms.end_overlap(c + many) == (8000, 100)
    assert ms.end_overlap(c + c[:60]) == (0, 0)                         # too short to be seen at three places
    assert ms.end_overlap("acgt" * 3) == (0, 0)


def test_a_whole_scaffold_is_cut_to_one_turn_only_when_its_ends_agree():
    c = circle(16000)
    seq, source, circular, over, edits, why = ms.one_turn(c, "whole")
    assert (seq, source, circular, over, why) == (c, ms.TAKEN["whole"], False, 0, "")
    seq, source, circular, over, edits, why = ms.one_turn(c + c[:3891], "whole")
    assert seq == c and source == ms.CUT and circular and (over, edits, why) == (3891, 0, "")
    six = mutate(c[:2655], [100, 600, 1100, 1600, 2100, 2600])        # 6 in 2,655: under 0.003 a base, cut
    seq, source, circular, over, edits, why = ms.one_turn(c + six, "whole")
    assert seq == c and circular and (over, edits) == (2655, 6)
    many = mutate(c[:8000], list(range(50, 8000, 80)))                 # 100 in 8,000: which copy is right is unknown
    seq, source, circular, over, edits, why = ms.one_turn(c + many, "whole")
    assert seq == c + many and not circular and "8,000 bases with 100 edits" in why and "by hand" in why
    unit = ms.one_turn(c, "whole, one unit of a repeat")               # the scan cut it already
    assert unit == (c, ms.TAKEN["whole, one unit of a repeat"], True, 0, 0, "")
    r = ms.new_record(row(), 16000, 5, 2, 9, source=ms.CUT, circular=True)
    assert r["circular"] is True and r["source"] == ms.CUT and r["end"] == 16000


# ---------------------------------------------------------------- the middle turn (the scaffolds read by hand, 21 Dec)

def hits_of(genes: list[tuple[str, int, int]], passes: list[int], n: int, broken: dict | None = None) -> list[dict]:
    """Gene alignments of a circle laid out at each pass's start; ``broken``: {(gene, pass index): frameshifts}."""
    out = []
    for k, start in enumerate(passes):
        for g, a, b in genes:
            if 0 <= start + a and start + b <= n:
                out.append(dict(gene=g, start=start + a, end=start + b, match=(b - a) // 3,
                                frameshifts=(broken or {}).get((g, k), 0), stops=0))
    return out


GENES = [("COX1", 1000, 2500), ("ND5", 4000, 5800), ("CYTB", 9000, 10100), ("ND1", 12000, 12900)]


def test_the_period_of_a_scaffold_read_round_more_than_once_passes_over_short_repeats():
    c = circle(16000)
    assert ms.period(c * 3, 8000) == 16000
    assert ms.period(c, 8000) == 0                                      # one turn: nothing repeats
    arrayed = c[:15000] + "ACGTTGCAAT" * 100                            # a control region's short repeat inside the turn
    assert ms.period(arrayed * 2 + arrayed[:6000], 8000) == 16000       # the 10-base repeat is not the period


def test_the_middle_turn_is_one_exact_turn_that_starts_in_no_gene():
    c = circle(16000)
    seq = c * 3 + c[:6000]                                              # 3.375 turns: the middle is 19,000 in
    s, e = ms.middle_turn(seq, 16000)
    assert (s, e) == (19000, 35000) and seq[s:e] == (c + c)[3000:19000]
    gene = [dict(gene="ND5", start=18500, end=19800, match=400, frameshifts=0, stops=0)]
    s, e = ms.middle_turn(seq, 16000, gene)
    assert s == 18499 and e - s == 16000                                # the nearest start outside the gene
    assert ms.middle_turn(c + circle(9000, 1), 16000) == (0, 0)         # nothing a turn further on


def test_a_long_scaffold_gives_its_middle_turn_when_the_passes_differ_only_in_a_repeat_array():
    """An anole's kind: three and a half turns, exact but for the array at the end of each turn, 240 bases longer in
    the second pass."""
    c, array = circle(15000), "ACGGTTCAAGTC" * 60                       # 720 bases
    longer = "ACGGTTCAAGTC" * 80                                        # 960
    seq = c + array + c + longer + c + array + c[:8000]
    hits = hits_of(GENES, [0, 15720, 31680, 47400], len(seq))
    out, m, why = ms.turn_read_by_rule(seq, "long", 16000, 4, hits)
    assert why == "" and m["genes"] == 4 and m["frameshifts"] == 0
    assert len(out) in (15720, 15960) and out in seq and m["differing"] <= 3 and m["twice_read"] >= 28
    core = out[out.index(c[:40]):] + out[:out.index(c[:40])] if c[:40] in out else out
    assert c in out + out                                               # the turn holds the whole circle once


def test_a_long_scaffold_is_refused_for_a_turn_too_long_passes_that_differ_or_a_broken_gene():
    c = circle(16000)
    seq = c * 2 + c[:9000]
    hits = hits_of(GENES, [0, 16000, 32000], len(seq))
    out, m, why = ms.turn_read_by_rule(seq, "long", 16000, 4, hits)
    assert why == "" and len(out) == 16000 and m["differing"] == 0 and m["edits"] == 0 and m["turns"] == 2.56
    assert "1.60 times the relative" in ms.turn_read_by_rule(seq, "long", 10000, 4, hits)[2]
    noisy = c + mutate(c, list(range(20, 16000, 60))) + c[:9000]        # 1.7 % apart all along: which pass is right?
    out, m, why = ms.turn_read_by_rule(noisy, "long", 16000, 4, hits)
    assert out == noisy and "blocks of 500 bases differ from the other pass" in why
    broken = hits_of(GENES, [0, 16000, 32000], len(seq), {("ND5", 0): 1, ("ND5", 1): 1, ("ND5", 2): 1})
    assert "1 frameshifts" in ms.turn_read_by_rule(seq, "long", 16000, 4, broken)[2]
    assert "3 genes lie whole in the turn where the scaffold has 4" in ms.turn_read_by_rule(seq, "long", 16000, 4, hits[:-1] and [h for h in hits if h["gene"] != "ND1"])[2]
    assert "no length at which the scaffold repeats" in ms.turn_read_by_rule(c + circle(9000, 1), "long", 16000, 4, [])[2]


def test_ends_that_overlap_inexactly_give_the_middle_turn_when_only_the_scaffold_ends_are_poor():
    """A flour beetle's kind: 1.5 turns; the first 2,000 and the last 800 bases carry errors, the rest of the
    overlap agrees, and the genes of the inner passes read through where the end passes bear frameshifts."""
    c = circle(16000)
    start = mutate(c[:2000], list(range(10, 2000, 40)))                 # 50 edits at the scaffold's start
    tail = mutate(c[7200:8000], list(range(5, 800, 60)))                # 14 at its end
    seq = start + c[2000:] + c[:7200] + tail
    over, edits = ms.end_overlap(seq)
    assert over == 8000 and edits == 64
    assert "to be read by hand" in ms.one_turn(seq, "whole")[5]         # the first rule refuses it
    hits = hits_of(GENES, [0, 16000], len(seq), {("COX1", 0): 3})       # COX1's first pass lies in the poor start
    out, m, why = ms.turn_read_by_rule(seq, "whole", 16000, 4, hits, over)
    assert why == "" and len(out) == 16000 and out in c + c + c         # every base from an inner pass
    assert m["middle_half_of_overlap_edits"] == 0 and m["frameshifts"] == 0 and m["genes"] == 4
    worse = mutate(seq, list(range(3000, 5000, 100)))                   # edits inside the overlap's middle half too
    out, m, why = ms.turn_read_by_rule(worse, "whole", 16000, 4, hits, over)
    assert out == worse and "the middle half of the end overlap (4,000 bases) differs by 20 edits" in why


def test_gene_hits_are_read_from_the_scan_and_long_rows_enter_only_by_rule():
    paf = ("NC_1.1|ATP6\t221\t0\t221\t-\tNW_9.1\t32903\t27150\t27813\t459\t663\t0\tAS:i:825\tfs:i:2\tst:i:1\tcg:Z:221M\n"
           "NC_1.1|COX1\t509\t12\t509\t+\tNW_other\t900\t10\t800\t700\t790\t0\tfs:i:0\tst:i:0\n")
    assert ms.gene_hits(paf, "NW_9.1") == [dict(gene="ATP6", start=27150, end=27813, match=459, frameshifts=2, stops=1,
                                                cover=1.0)]
    found = [row(), row(genome="c", verdict="long"), row(genome="d", verdict="damaged"), row(genome="g", role="control")]
    assert [r["genome"] for r in ms.taken_rows(found, by_rule=True)] == ["frog_x", "c"]
    inside = ms.genes_inside(hits_of(GENES, [0, 16000], 40000, {("ND5", 1): 2}), 3000, 19000)
    assert inside == dict(genes=4, frameshifts=0, stops=0)              # COX1 from the second pass, ND5 from the first


def test_a_fragment_of_a_gene_is_not_the_gene():
    """The scan's floor holds in the turn too: an alignment over less than 0.6 of its bait does not count."""
    hits = hits_of(GENES, [0], 16000)
    hits[1]["cover"] = 0.45                                              # ND5, a fragment
    assert ms.genes_inside(hits, 0, 16000)["genes"] == 3 and sorted(ms.best_inside(hits, 0, 16000)) == ["COX1", "CYTB", "ND1"]
    hits[1]["cover"] = 0.6
    assert ms.genes_inside(hits, 0, 16000)["genes"] == 4
    paf = "NC_1.1|ND5\t502\t0\t301\t+\tNW_9.1\t20000\t100\t1003\t280\t903\t0\tfs:i:0\tst:i:0\n"
    short = ms.gene_hits(paf, "NW_9.1")
    assert short[0]["cover"] < 0.6 and ms.genes_inside(short, 0, 20000)["genes"] == 0   # 301 of 502: never rounded up


def test_the_closest_other_pass_decides_a_gene():
    """Three passes; the middle copy of a gene equals the last and differs from the first by one base in 294: the
    turn's copy is corroborated by one other pass and is not undecided."""
    c = circle(16000)
    first = mutate(c, [1100])                                            # one base of the gene differs in pass one
    seq = first + c + c[:9000]
    gene = [("ND4L", 1000, 1294)]
    hits = hits_of(gene, [0, 16000, 32000], len(seq))
    assert ms.other_pass_edits(seq, 17000, 294, 16000) == 0             # against the last pass; 1 against the first
    assert ms.genes_undecided(seq, hits, 12500, 28500) == []


def test_a_gene_that_differs_between_passes_while_both_read_through_refuses_the_turn():
    """A pipefish's kind (astra's review of mito-v5): COX1 is 12 bases shorter in the middle pass than in the first,
    in frame, so neither pass bears a frameshift and the passes still agree in all but one block."""
    c = circle(16000)
    short = c[:1700] + c[1712:]                                          # 12 bases gone inside COX1 (1,000..2,500)
    seq = c + short + c[:9000]                                           # the middle turn is cut from the second pass
    hits = (hits_of(GENES, [0], len(seq)) + hits_of([("COX1", 1000, 2488)] + [(g, a - 12, b - 12) for g, a, b in GENES[1:]], [16000], len(seq))
            + hits_of(GENES, [31988], len(seq)))
    out, m, why = ms.turn_read_by_rule(seq, "long", 16000, 4, hits)
    assert m["frameshifts"] == 0 and m["genes"] == 4 and m["differing"] <= 2      # nothing else would stop it
    assert m["genes_undecided_between_passes"] == ["COX1"] and out == seq
    assert why == "the passes differ inside COX1 and no frameshift or stop codon says which pass is right"
    decided = [dict(h, frameshifts=2) if h["gene"] == "COX1" and not 5000 <= h["start"] < 21000 else h for h in hits]
    out, m, why = ms.turn_read_by_rule(seq, "long", 16000, 4, decided)   # the other passes of COX1 are broken: decided
    assert why == "" and m["genes_undecided_between_passes"] == [] and len(out) in (15988, 16000)
    same = hits_of(GENES, [0, 16000, 32000], 41000)
    assert ms.genes_undecided(c * 2 + c[:9000], same, 12500, 28500) == []          # passes that agree: nothing to decide
