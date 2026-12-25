"""The table columns of named channels (the readout of channels a run never saw)."""
from __future__ import annotations

import numpy as np
import pytest

from kron_dna import jtrack as J


def test_columns_follow_the_stores_order_and_the_others_match_per_store():
    names, channels = ["dnase", "rna", "tf"], [5, 4, 3]
    named, others = J.named_columns(names, channels, channels, [("rna", 0), ("rna", 3), ("tf", 1), ("rna", 3)],
                                    np.random.default_rng(0))
    assert named.tolist() == [5, 8, 10]                      # rna starts at 5, tf at 9; a repeated row counts once
    assert len(others) == 3 and not set(others) & set(named)
    assert sum(5 <= c < 9 for c in others) == 2 and sum(9 <= c < 12 for c in others) == 1   # as many per store
    assert all(c >= 5 for c in others)                        # none from a store without a named channel


def test_fewer_others_where_a_store_has_not_enough_left():
    named, others = J.named_columns(["a"], [3], [3], [("a", 0), ("a", 1)])
    assert named.tolist() == [0, 1] and others.tolist() == [2]


def test_a_missing_store_a_bad_channel_and_sub_bins_are_refused():
    with pytest.raises(ValueError, match="not in the table"):
        J.named_columns(["a"], [3], [3], [("b", 0)])
    with pytest.raises(ValueError, match="channel 3 of 3"):
        J.named_columns(["a"], [3], [3], [("a", 3)])
    with pytest.raises(ValueError, match="one column per channel"):
        J.named_columns(["a"], [3], [6], [("a", 0)])
