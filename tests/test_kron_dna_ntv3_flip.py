"""flip_ntv3: reverse-complemented NTv3 targets keep each strand's signal in its partner's scale."""
import numpy as np

from kron_dna.cli import flip_ntv3


def test_flip_reencodes_partner_bytes_in_destination_scale():
    scales = np.array([4.0, 2.0, 3.0], dtype=np.float32)      # plus, minus (a different scale), an unstranded track
    swap = np.array([1, 0, 2])
    rows = np.array([[100, 50, 10], [120, 40, 20]], dtype=np.uint8)   # within both ranges
    out = flip_ntv3(rows, swap, scales)
    decode = lambda r: r.astype(np.float32) / 255 * scales
    # the flipped window is the forward window reversed, with each partner's DECODED signal exchanged
    want = decode(rows)[::-1][:, swap]
    got = decode(out)
    assert np.all(got[:, 2] == want[:, 2])                                # unstranded: a plain reverse
    assert np.allclose(got[:, 1], want[:, 1], atol=scales[1] / 255)        # plus -> minus column, rescaled
    # minus -> plus column: 40 * 2/4 = 20, 50 * 2/4 = 25
    assert out[:, 0].tolist() == [20, 25]


def test_flip_clips_signal_beyond_destination_range():
    scales = np.array([1.0, 4.0], dtype=np.float32)
    out = flip_ntv3(np.array([[0, 255]], dtype=np.uint8), np.array([1, 0]), scales)
    assert out.tolist() == [[255, 0]]


def test_flip_twice_is_identity_for_equal_scales():
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 256, size=(7, 4), dtype=np.uint8)
    swap, scales = np.array([1, 0, 3, 2]), np.full(4, 3.0, dtype=np.float32)
    assert np.array_equal(flip_ntv3(flip_ntv3(rows, swap, scales), swap, scales), rows)
