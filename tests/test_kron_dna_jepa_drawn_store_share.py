"""--drawn-store-share (1 Jan 2027, ``kron_dna.jtrack.DescribedTracks.draw_flagged`` and
``scripts/kron_dna/jepa_tracks.py``): in a described source with a store that draws channels, a share of a
window's drawn tracks is that store's channels of the window and the rest are drawn among the other tracks by
the rule there was. Unset, a draw is the draw it was, number for number. And the training record holds the md5
of the description vectors' file. CPU only, no store on disk."""
from __future__ import annotations

import hashlib
import inspect
import types

import numpy as np
import pytest

from kron_dna import jtrack as J

from test_kron_dna_jepa_described_tracks import _load_trainer

ONE, BIG = 24, 60                   # an ordinary store's tracks, and those of a store that draws channels
OFFERED = 12                        # the channels the large store drew for the window


def tracks_of():
    """Two stores: ``one`` (several assays and tissues, tracks 3 and 7 held out) and ``big`` (single samples of
    one assay, tracks 5 and 11 of it held out in the label table)."""
    row = lambda s, i, assay, tissue, masked: dict(list_source="a", store_key=s, channel=str(i),      # noqa: E731
                                                   track=f"{s}{i}", assay=assay, biosample_term=tissue,
                                                   genome="g", masked="1" if masked else "0")
    labels = {"one": [row("one", i, f"assay{i % 3}", f"tissue{i % 4}", i in (3, 7)) for i in range(ONE)],
              "big": [row("big", i, "RNA-seq", f"tissue{i % 6}", i in (5, 11)) for i in range(BIG)]}
    vocab = J.TrackVocab.build((r for v in labels.values() for r in v), ["assay", "tissue", "strand", "species"])
    tracks = J.DescribedTracks(["one", "big"], [ONE, BIG], [1, 1], labels, vocab)
    store = np.arange(ONE + BIG) >= ONE
    return tracks, store


def window(rng, offered: int = OFFERED, others: bool = True) -> np.ndarray:
    """What a window measures: every ordinary track (or none), and the channels the store drew for it; a
    channel held out in the label table is among them when the store's own record does not mask it."""
    cov = np.zeros(ONE + BIG, dtype=bool)
    cov[:ONE] = others
    cov[ONE + rng.choice(BIG, offered, replace=False)] = True
    return cov


def draw_as_it_was(self, rng, k, focused=0.5, covered=None):
    """``DescribedTracks.draw_flagged`` of 5425f0d, before the option, word for word."""
    ok = self.eligible if covered is None else self.eligible & np.asarray(covered, dtype=bool)[self.first]
    pool, narrowed = np.flatnonzero(ok), False
    if rng.random() < focused:
        shared = []
        for f in self.focus:
            v = self.index[pool, f]
            values = np.flatnonzero(np.bincount(v[v > 0], minlength=1) >= 2)
            if len(values):
                shared.append((f, values))
        if shared:
            f, values = shared[int(rng.integers(len(shared)))]
            pool = pool[self.index[pool, f] == values[int(rng.integers(len(values)))]]
            narrowed = True
    if len(pool) > k:
        pool = np.sort(rng.choice(pool, int(k), replace=False))
    return pool, narrowed


def test_without_the_option_a_draw_is_the_draw_it_was_and_takes_the_same_random_numbers():
    tracks, store = tracks_of()
    for seed in range(200):
        cov = window(np.random.default_rng(1000 + seed))
        k, focused = (1, 8, 16, 200)[seed % 4], (0.0, 0.5, 1.0)[seed % 3]
        ways = [lambda g: draw_as_it_was(tracks, g, k, focused, cov),
                lambda g: tracks.draw_flagged(g, k, focused, cov),
                lambda g: tracks.draw_flagged(g, k, focused, cov, store, None),        # the mask without a share
                lambda g: tracks.draw_flagged(g, k, focused, cov, None, 0.5)]          # a share without a mask
        got = []
        for way in ways:
            g = np.random.default_rng(seed)
            got.append((*way(g), g.random()))                  # the generator is left where it was left before
        for other in got[1:]:
            assert np.array_equal(other[0], got[0][0]) and other[1:] == got[0][1:]
    JT = _load_trainer()
    p = inspect.signature(JT.train).parameters
    assert p["drawn_store_share"].default.default is None
    assert inspect.signature(JT.with_draw).parameters["store_share"].default is None
    assert inspect.signature(J.DescribedTracks.draw_flagged).parameters["store_share"].default is None


@pytest.mark.parametrize("focused", [0.0, 0.5, 1.0])
def test_half_of_a_window_s_tracks_are_the_store_s_channels_of_that_window_and_never_a_held_out_one(focused):
    tracks, store = tracks_of()
    rng, wr = np.random.default_rng(0), np.random.default_rng(1)
    seen = np.zeros(ONE + BIG, dtype=int)
    for _ in range(400):
        cov = window(wr)
        drawn, narrowed = tracks.draw_flagged(rng, 8, focused, cov, store, 0.5)
        assert np.array_equal(drawn, np.unique(drawn)) and cov[drawn].all() and tracks.eligible[drawn].all()
        assert not tracks.masked[drawn].any()
        can = int((cov & store & tracks.eligible).sum())         # 10 to 12 of the 12 offered: some are held out
        assert int(store[drawn].sum()) == min(4, can) == 4
        others = drawn[~store[drawn]]
        if narrowed:                                             # the focus is the other tracks' alone
            assert 1 <= len(others) <= 4
            assert any(len(set(tracks.index[others, f])) == 1 for f in tracks.focus)
        else:
            assert len(others) == 4
        assert narrowed == (focused == 1.0) or focused == 0.5
        seen[drawn] += 1
    assert seen[tracks.masked].sum() == 0 and seen[ONE:][~tracks.masked[ONE:]].min() > 0
    # without the option the same windows give the store what its number gives it: about a third here
    base = np.mean([store[tracks.draw(rng, 8, 0.0, window(wr))].sum() for _ in range(400)])
    assert 2.0 < base < 3.4


def test_a_share_that_is_no_whole_number_of_tracks_is_met_on_average():
    tracks, store = tracks_of()
    rng, wr = np.random.default_rng(2), np.random.default_rng(3)
    n = np.array([store[tracks.draw(rng, 8, 0.0, window(wr), store, 0.3)].sum() for _ in range(3000)])
    assert set(n.tolist()) == {2, 3} and abs(n.mean() - 2.4) < 0.05           # 0.3 x 8 = 2.4
    for share, want in ((0.0, 0), (1.0, 8), (0.25, 2), (0.75, 6)):            # whole numbers: every window
        for _ in range(50):
            drawn = tracks.draw(rng, 8, 0.5, window(wr), store, share)
            assert int(store[drawn].sum()) == want and (share < 1.0 or len(drawn) == 8)


def test_a_single_track_window_is_one_of_the_store_s_channels_with_the_chance_of_the_share():
    tracks, store = tracks_of()
    rng, wr = np.random.default_rng(4), np.random.default_rng(5)
    for share in (0.5, 0.2):
        got = [tracks.draw(rng, 1, 0.5, window(wr), store, share) for _ in range(4000)]
        assert all(len(d) == 1 and not tracks.masked[d].any() for d in got)
        assert abs(np.mean([store[d[0]] for d in got]) - share) < 0.03
    base = np.mean([store[tracks.draw(rng, 1, 0.0, window(wr))[0]] for _ in range(4000)])
    assert abs(base - 11.3 / 33.3) < 0.04                      # without: the store's part of the tracks measured


def test_a_store_that_offers_few_channels_or_a_window_with_no_other_track():
    tracks, store = tracks_of()
    rng, wr = np.random.default_rng(6), np.random.default_rng(7)
    for _ in range(100):
        cov = window(wr, offered=3)                              # fewer than its share: the others take the room
        can = int((cov & store & tracks.eligible).sum())
        drawn = tracks.draw(rng, 8, 0.0, cov, store, 0.5)
        assert int(store[drawn].sum()) == can <= 3 and len(drawn) == 8
        cov = window(wr, others=False)                           # no other track: every place is the store's
        drawn = tracks.draw(rng, 8, 0.5, cov, store, 0.5)
        assert store[drawn].all() and len(drawn) == min(8, int((cov & store & tracks.eligible).sum()))
        assert len(tracks.draw(rng, 1, 0.5, cov, store, 0.01)) == 1
    cov = np.zeros(ONE + BIG, dtype=bool)
    assert len(tracks.draw(rng, 8, 0.5, cov, store, 0.5)) == 0   # nothing measured: nothing drawn


def test_the_trainer_marks_the_tracks_of_drawing_stores_and_leaves_a_source_without_one_alone():
    JT = _load_trainer()
    tracks, store = tracks_of()
    plain = J.DescribedTracks(["one"], [ONE], [1], {}, tracks.vocab)
    tables = dict(human=types.SimpleNamespace(draws={1: object()}, channels=[ONE, BIG]),
                  mouse=types.SimpleNamespace(draws={}, channels=[ONE]))
    marks = JT.store_tracks_of(tables, dict(human=tracks, mouse=plain))
    assert list(marks) == ["human"] and np.array_equal(marks["human"], store)
    # a window through with_draw: the share with the mark, the draw it was without (a source with no entry)
    wr = np.random.default_rng(8)
    cov = window(wr)
    read = (np.zeros(16, dtype=np.int64), wr.random((4, ONE + BIG)).astype(np.float32), cov)
    counts: list = []
    for seed in range(30):
        with_ = JT.with_draw(read, tracks, np.random.default_rng(seed), 8, 0.0, counts, None, marks["human"], 0.5)
        cols = with_[-1][with_[2]]
        assert int(store[cols].sum()) == 4 and len(cols) == 8 and counts[-1] == (False, 8)
        assert np.array_equal(with_[1][:, with_[2]], read[1][:, cols])
        one = JT.with_draw(read, tracks, np.random.default_rng(seed), 1, 0.5, None, 8, marks["human"], 1.0)
        assert one[1].shape == (4, 8) and int(one[2].sum()) == 1 and store[one[-1][one[2]]].all()
        a = JT.with_draw(read, tracks, np.random.default_rng(seed), 8, 0.5)
        b = JT.with_draw(read, tracks, np.random.default_rng(seed), 8, 0.5, None, None, None, None)
        c = draw_as_it_was(tracks, np.random.default_rng(seed), 8, 0.5, cov)[0]
        assert np.array_equal(a[-1], b[-1]) and np.array_equal(a[-1][a[2]], c)


def test_the_training_record_holds_the_md5_of_the_description_vectors_file(tmp_path):
    JT = _load_trainer()
    f = tmp_path / "vectors.npz"
    f.write_bytes(np.random.default_rng(0).bytes(5_000_000))               # more than one chunk of the reader
    assert JT.md5_of(f) == hashlib.md5(f.read_bytes()).hexdigest()
    src = inspect.getsource(JT.train)
    assert "md5=md5_of(description_vectors)" in src                        # the entry the record stores, under
    assert "description_vectors=text_file" in src                          # described.description_vectors.md5
    assert "drawn_store_share=drawn_store_share" in src                    # and the share, beside single_ask_share
