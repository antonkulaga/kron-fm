"""Which bases the NTv3 evaluation scores, per genome (19 Dec): the primary's held-out chromosomes (split code
4), and, for a genome prepared without them, NTv3's own test regions (code 3). The fault it fixes: the
evaluation asked every genome for code 4, so `ntv3_cattle` and `ntv3_rat`, whose split.u8 carries codes 1, 2
and 3 only, scored `nan over 0 of 76 channels`."""
from __future__ import annotations

import torch

from kron_dna import xheads as XH


def test_each_row_is_scored_on_its_own_genome_s_held_out_code():
    split = torch.tensor([[1, 4, 3, 1],         # a primary row: its held-out chromosome bases
                          [1, 2, 3, 3],         # cattle: no code 4 anywhere, its test regions instead
                          [1, 1, 1, 1]])        # a primary row outside chr8/chr9: nothing to score
    got = XH.held_out_mask(split, [-1, 0, -1], {-1: 4, 0: 3})
    assert got.tolist() == [[0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]]


def test_a_primary_window_off_the_held_out_chromosomes_still_scores_nothing():
    """The reason the fallback is per row and not per batch. Were it per batch, a human window with no code 4
    would quietly be scored on NTv3's test regions, which would change the human number and break every
    comparison with a past evaluation."""
    split = torch.tensor([[1, 2, 3, 1]])
    assert XH.held_out_mask(split, [-1], {-1: 4, 0: 3}).sum() == 0
    assert XH.held_out_mask(split, [0], {-1: 4, 0: 3}).sum() == 1      # the same window, as a code-3 genome


def test_two_genomes_in_one_batch_do_not_borrow_each_other_s_code():
    split = torch.tensor([[4, 3], [4, 3], [4, 3]])
    got = XH.held_out_mask(split, [-1, 0, 1], {-1: 4, 0: 3, 1: 4})
    assert got.tolist() == [[1, 0], [0, 1], [1, 0]]


def test_the_mask_is_float_and_stays_on_the_split_s_device():
    split = torch.tensor([[4, 1]], dtype=torch.uint8)
    got = XH.held_out_mask(split, [-1], {-1: 4})
    assert got.dtype == torch.float32 and got.device == split.device


def test_a_uint8_split_compares_against_a_code_of_its_own_dtype():
    """split.u8 arrives as uint8; a code tensor of another dtype would either throw or promote silently."""
    split = torch.tensor([[1, 3, 4]], dtype=torch.uint8)
    assert XH.held_out_mask(split, [0], {0: 3}).tolist() == [[0, 1, 0]]
    assert XH.held_out_mask(split, [-1], {-1: 4}).tolist() == [[0, 0, 1]]


def test_an_empty_batch_gives_an_empty_mask_rather_than_an_error():
    got = XH.held_out_mask(torch.zeros(0, 5, dtype=torch.uint8), [], {-1: 4})
    assert got.shape == (0, 5)


def test_the_manifest_decides_where_it_speaks():
    """held_out_chroms is what the preparation declared; the split file is its consequence. An empty list is
    the fact that nothing was held out, where a sample finding no code 4 is an inference about every byte it
    did not look at — so the list wins, and it wins even against a sample that disagrees."""
    assert XH.held_code_of(["chr8", "chr9"]) == 4
    assert XH.held_code_of([]) == 3
    assert XH.held_code_of([], has_four=True) == 3, "the manifest outranks the sample"
    assert XH.held_code_of(["chr8"], has_four=False) == 4


def test_silence_changes_nothing():
    """The trap this rule exists to avoid (the merge block on c0918c5, 19 Dec): a manifest that does not
    carry the field must leave a genome scored exactly as every run scored it before the fallback existed,
    and must not make the run read a multi-gigabyte split file to find that out."""
    assert XH.held_code_of(None) == 4
    assert XH.held_code_of(None, has_four=True) == 4
    assert XH.held_code_of(None, has_four=False) == 3, "a sample that was taken anyway is still used"
