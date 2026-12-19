"""The parity fixture's input: the synthetic watch stream gates accepted, refused, accepted."""

import numpy as np

from kron_ppg.parity import find_pattern, recipe_windows, synthetic_raw


def test_synthetic_stream_gates_accepted_refused_accepted():
    windows = recipe_windows(synthetic_raw(), 25.0)
    assert [w["accepted"] for w in windows] == [True, False, True]
    assert windows[1]["reason"] == "aperiodic" and find_pattern(windows) == 0
    assert all(w["samples"].dtype == np.float32 and w["samples"].shape == (750,) for w in windows)


def test_negating_the_raw_sign_is_part_of_the_recipe():
    raw = synthetic_raw(noisy=(0.0, 0.0))
    flipped = recipe_windows(-raw, 25.0, invert=False)
    assert all(np.array_equal(a["samples"], b["samples"]) for a, b in zip(recipe_windows(raw, 25.0), flipped))


def test_the_recipe_says_negate_once():
    from kron_ppg.parity import _recipe

    exported = "negate the Samsung SDK's green PPG (its value falls as blood volume rises); band-pass ..."
    assert _recipe(exported, True).lower().count("negate") == 1
    assert _recipe("band-pass ...", True).lower().count("negate") == 1


def test_whole_count_input_still_gates_accepted_refused_accepted():
    raw = np.rint(synthetic_raw())
    assert np.array_equal(raw, np.round(raw)) and [w["accepted"] for w in recipe_windows(raw, 25.0)] == [True, False, True]
