"""A track store with very many channels gives each window a drawn subset of them (``draw`` in a source list;
``kron_dna.jtrack.ChannelDraw``): the subset is read from the channels' own files and equals the same columns of
the whole read on both strands, the channels a step did not draw are zero, not covered and outside every loss and
statistic, the draw is even (and goes round a label's values with ``draw_by``), and a table that draws nothing reads
what it read before, to the bit. CPU only, on small stores written here."""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn as nn

from kron_dna import jtrack as J
from kron_dna import xheads as XH

spec = importlib.util.spec_from_file_location(
    "jepa_tracks_draws_mod", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py")
JT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(JT)

TOTAL = 8192


def write_store(path: Path, ids: list, bin: int, seed: int, masked=(), tissues=None, cells_folder: bool = True,
                rna: bool = True) -> Path:
    """A pre-binned store as ``bin_track_store.py`` leaves it: the table, the record, and one file per channel in
    ``cells/``. The channels' non-zero means differ, so a strand flip rescales a pair's values."""
    rng = np.random.default_rng(seed)
    cells, t = TOTAL // bin, len(ids)
    path.mkdir()
    target = (rng.random((cells, t)) * 4).astype(np.float16)
    log1p = rng.random((cells, t)).astype(np.float16)
    target.tofile(path / "target.f16"), log1p.tofile(path / "log1p.f16")
    files = [f"F{k:03d}" for k in range(t)]
    tracks = [dict(channel=k, id=i, file=f, unobserved_contigs=[], **({"masked": "held out"} if k in masked else {}))
              for k, (i, f) in enumerate(zip(ids, files))]
    (path / "binned.json").write_text(json.dumps(dict(
        ids=ids, cells=cells, bin=bin, total_bases=TOTAL, genome="toy", scales=[1.0] * t,
        nonzero_mean=[float(v) for v in rng.uniform(0.5, 2.0, t)], assays=["RNA-seq" if rna else "CAGE"] * t,
        tracks=tracks)))
    if cells_folder:
        (path / "cells").mkdir()
        for k, f in enumerate(files):
            np.ascontiguousarray(target[:, k]).tofile(path / "cells" / f"{f}.target.f16")
            np.ascontiguousarray(log1p[:, k]).tofile(path / "cells" / f"{f}.log1p.f16")
    if tissues is not None:
        (path / "samples.json").write_text(json.dumps(dict(
            fields=["tissue"], channels=[dict(id=i, tissue=v) for i, v in zip(ids, tissues)])))
    return path


def pairs(n: int) -> list:
    return [f"s{k}_{s}" for k in range(n) for s in "PM"]


def fake_store(cells: int, channels: int, bin: int, seed: int, gaps=None, swap=None):
    rng = np.random.default_rng(seed)
    st = types.SimpleNamespace(kind="tracks_binned", bin=bin, ids=[f"c{i}" for i in range(channels)],
                               target=rng.random((cells, channels)).astype(np.float16),
                               swap=np.arange(channels) if swap is None else np.asarray(swap),
                               flip_gain=np.ones(channels, dtype=np.float32), gaps=gaps or [])
    st.covered = lambda at, take: np.array([not bool(((g[:, 0] < at + take) & (g[:, 1] > at)).any())
                                            for g in st.gaps], dtype=bool) if st.gaps else np.ones(channels, bool)
    return st


def reference_read(self, at: int, length: int, flip: bool = False):
    """``TrackTable.read`` as it stood at 1264e80, before channels could be drawn, copied for the pre-binned and
    per-base kinds the tables below hold: what a table that draws nothing must still give, to the bit."""
    cells = length // self.cell
    out = np.zeros((cells, self.n), dtype=np.float32)
    cov = np.ones(self.n, dtype=bool)
    k = 0
    for i, (st, c, b, rb, sub) in enumerate(zip(self.stores, self.channels, self.bins, self.read_bins, self.subs)):
        assert st.kind == "tracks_binned"
        rows = np.asarray(XH.read_rows(st.target, at // b, at // b + length // b), dtype=np.float32)
        if flip:
            rows = rows[::-1][:, st.swap] * np.asarray(st.flip_gain, dtype=np.float32)
        ok = st.covered(at, length)
        if flip:
            ok = ok[st.swap]
        if b < rb:
            rows = rows.reshape(length // rb, rb // b, c).mean(1)
        elif b > rb:
            rows = np.repeat(rows, b // rb, axis=0)
        rows = (rows * ok[None, :]).reshape(cells, sub * c)
        out[:, k:k + sub * c] = rows
        cov[k:k + sub * c] = np.tile(ok, sub)
        k += sub * c
    return out, cov


def big_table(tmp_path, draw: int = 6, cell: int = 64, finest=8, by=None, masked=(), bin: int = 8):
    """A stranded store of 10 pairs, an unstranded one of 7 channels read whole, and a coarse stranded one that
    draws too."""
    a = write_store(tmp_path / "a", pairs(10), bin, 0, masked=masked,
                    tissues=None if by is None else [f"t{k // 2 % 5}" for k in range(20)])
    b = write_store(tmp_path / "b", [f"u{k}" for k in range(7)], 32, 1, cells_folder=False, rna=False)
    c = write_store(tmp_path / "c", [f"w{k}" for k in range(9)] + ["z_P", "z_M"], 128, 2)
    stores = {n: XH.open_store(p) for n, p in (("a", a), ("b", b), ("c", c))}
    whole = J.TrackTable(stores, cell=cell, finest=finest)
    drawn = J.TrackTable(stores, cell=cell, finest=finest, draw={"a": draw, "c": 4},
                         draw_by=None if by is None else {"a": by})
    return whole, drawn


# ------------------------------------------------------------------------------------------------------ the read

ROUTES = ("cells", "table")       # the channels' own files; the table's whole rows with the drawn columns taken


@pytest.fixture
def cells_route(monkeypatch):
    """The drawn channels from their own files, whatever the rule would choose for stores this small."""
    monkeypatch.setattr(J, "DRAWN_FROM", "cells")


@pytest.mark.parametrize("cell,finest,bin", [(64, 8, 8), (64, None, 8), (64, 32, 8), (32, 8, 32), (64, 16, 16)])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("route", ROUTES)
def test_the_drawn_channels_read_as_the_same_columns_of_the_whole_read_on_both_strands(tmp_path, monkeypatch, cell,
                                                                                       finest, bin, flip, route):
    monkeypatch.setattr(J, "DRAWN_FROM", route)
    whole, drawn = big_table(tmp_path, cell=cell, finest=finest, bin=bin)
    assert whole.draws == {} and sorted(drawn.draws) == [0, 2]
    assert (drawn.n, drawn.features, drawn.grid) == (whole.n, whole.features, whole.grid)   # one column a channel
    rng = np.random.default_rng(5)
    for at in (0, 1024, TOTAL - 2048):
        picked = drawn.draw(rng)
        full, cov_full = whole.read(at, 2048, flip)
        x, cov = drawn.read(at, 2048, flip, picked=picked)
        assert x.dtype == np.float32 and x.shape == full.shape
        np.testing.assert_array_equal(x[:, cov], full[:, cov])                 # the same bits, not close ones
        assert not x[:, ~cov].any()                                            # a channel not drawn reads zero
        # exactly the drawn channels are covered, on every sub-bin of the cell; the store read whole is whole
        want = np.zeros(drawn.n, dtype=bool)
        for i, ch in picked.items():
            for s in range(drawn.subs[i]):
                want[drawn.starts[i] + s * drawn.channels[i] + ch] = True
        want[drawn.starts[1]:drawn.starts[2]] = True
        np.testing.assert_array_equal(cov, want & cov_full)
        # a pair is drawn whole, so the other strand holds the same channels, each read from its partner
        for i, ch in picked.items():
            np.testing.assert_array_equal(np.sort(np.asarray(drawn.stores[i].swap)[ch]), ch)
    assert cov.sum() < drawn.n


@pytest.mark.parametrize("route", ROUTES)
def test_the_other_strand_swaps_a_drawn_pair_and_leaves_an_unstranded_channel_in_place(tmp_path, monkeypatch, route):
    monkeypatch.setattr(J, "DRAWN_FROM", route)
    _, drawn = big_table(tmp_path, finest=None)
    st = drawn.stores[2]                                             # nine unstranded channels and one pair, bin 128
    picked = {0: np.array([4, 5]), 2: np.array([3, 9, 10])}
    x, _ = drawn.read(0, 1024, False, picked=picked)
    xf, cov = drawn.read(0, 1024, True, picked=picked)
    lo, a0 = drawn.starts[2], drawn.starts[0]
    gain = np.asarray(st.flip_gain, dtype=np.float32)
    assert gain[9] != 1 and gain[3] == 1
    np.testing.assert_array_equal(xf[:, lo + 3], x[::-1, lo + 3])                           # unstranded: reversed
    np.testing.assert_array_equal(xf[:, lo + 9], x[::-1, lo + 10] * gain[9])                # plus from minus
    np.testing.assert_array_equal(xf[:, lo + 10], x[::-1, lo + 9] * gain[10])
    ga = np.asarray(drawn.stores[0].flip_gain, dtype=np.float32)
    np.testing.assert_allclose(xf[:, a0 + 4], x[::-1, a0 + 5] * ga[4], rtol=1e-6)
    assert cov[[lo + 3, lo + 9, lo + 10, a0 + 4, a0 + 5]].all() and cov.sum() == 5 + 7


@pytest.mark.parametrize("route", ROUTES)
def test_one_drawn_channel_and_a_channel_its_source_does_not_cover(tmp_path, monkeypatch, route):
    monkeypatch.setattr(J, "DRAWN_FROM", route)
    whole, drawn = big_table(tmp_path, cell=64, finest=None)
    gaps = [np.zeros((0, 2), dtype=np.int64)] * 20
    gaps[6] = np.array([[1000, 1200]], dtype=np.int64)                # channel 6 does not cover bases 1000:1200
    drawn.stores[0].gaps = gaps                                       # (the two tables share the store)
    for flip in (False, True):
        for one in (2, 6, 7):
            x, cov = drawn.read(0, 2048, flip, picked={0: np.array([one]), 2: np.zeros(0, dtype=np.int64)})
            full, cov_full = whole.read(0, 2048, flip)
            np.testing.assert_array_equal(x[:, one], full[:, one])    # eight store cells averaged, one column
            assert cov[one] == cov_full[one] and cov[:20].sum() == int(cov_full[one])
            assert not cov[drawn.starts[2]:].any()                    # a store asked for no channel gives none
    # not covered: zero and left out, in the window that meets the gap only, and on the partner's column when flipped
    assert not drawn.read(0, 2048, False, picked={0: np.array([6, 7])})[1][6]
    assert drawn.read(2048, 2048, False, picked={0: np.array([6, 7])})[1][[6, 7]].all()
    xf, cf = drawn.read(0, 2048, True, picked={0: np.array([6, 7])})
    assert cf[6] and not cf[7] and not xf[:, 7].any() and xf[:, 6].any()


@pytest.mark.parametrize("route", ROUTES)
def test_any_columns_are_read_whole_and_all_of_them_in_chunks(tmp_path, monkeypatch, route):
    monkeypatch.setattr(J, "DRAWN_FROM", route)
    whole, drawn = big_table(tmp_path)
    rng = np.random.default_rng(1)
    for flip in (False, True):
        full, cov_full = whole.read(1024, 2048, flip)
        cols = rng.choice(drawn.n, 40, replace=False)                 # in no order, across the three stores
        x, cov = drawn.read_columns(1024, 2048, cols, flip)
        np.testing.assert_array_equal(x, full[:, cols])
        np.testing.assert_array_equal(cov, cov_full[cols])
        inside = np.arange(drawn.starts[0] + 3, drawn.starts[0] + 50, 7)        # of a drawing store alone
        np.testing.assert_array_equal(drawn.read_columns(1024, 2048, inside, flip)[0], full[:, inside])
        chunks = list(drawn.column_chunks(64))
        assert sum(len(c) for c in chunks) == drawn.n and len(chunks) == -(-drawn.n // 64)
        got = np.concatenate([drawn.read_columns(1024, 2048, c, flip)[0] for c in chunks], axis=1)
        np.testing.assert_array_equal(got, full)
        np.testing.assert_array_equal(whole.read_columns(1024, 2048, cols, flip)[0], full[:, cols])
    with pytest.raises(ValueError, match="outside"):
        drawn.read_columns(0, 2048, [drawn.n])


def test_a_drawing_store_is_not_read_whole_for_its_drawn_channels(tmp_path, monkeypatch, cells_route):
    _, drawn = big_table(tmp_path)
    seen = []
    real = XH.read_rows
    monkeypatch.setattr(XH, "read_rows", lambda mm, a, b: seen.append(Path(mm.filename).parent.name) or real(mm, a, b))
    drawn.read(0, 2048, picked=drawn.draw(np.random.default_rng(0)))
    assert seen == ["b"]                                              # only the store that draws nothing
    seen.clear()
    drawn.read_columns(0, 2048, np.arange(5))
    assert seen == []
    drawn.read(0, 2048)                                               # no draw named: every store whole
    assert seen == ["a", "b", "c"]


# ------------------------------------------------------------------------- the two routes of a drawn read

def spy_reads(monkeypatch):
    """What a read goes through: the tables read by rows (their store's folder) and how many channel files."""
    seen = dict(table=[], cells=0)
    rows, files = XH.read_rows, J.read_cell_files

    def read_rows(mm, a, b):
        seen["table"].append(Path(mm.filename).parent.name)
        return rows(mm, a, b)

    def read_cell_files(paths, a, n, out):
        seen["cells"] += len(paths)
        return files(paths, a, n, out)

    monkeypatch.setattr(XH, "read_rows", read_rows)
    monkeypatch.setattr(J, "read_cell_files", read_cell_files)
    return seen


@pytest.mark.parametrize("cell,finest,bin", [(64, 8, 8), (64, None, 8), (32, 8, 32), (64, 16, 16)])
@pytest.mark.parametrize("flip", [False, True])
def test_the_table_s_rows_and_the_channel_files_give_a_drawn_read_the_same_bits(tmp_path, monkeypatch, cell, finest,
                                                                                bin, flip):
    whole, drawn = big_table(tmp_path, cell=cell, finest=finest, bin=bin)
    seen = spy_reads(monkeypatch)
    rng = np.random.default_rng(11)
    for at in (0, 1024, TOTAL - 2048):
        for picked in (drawn.draw(rng), {0: np.array([7]), 2: np.array([9, 10])},      # one channel; a pair
                       {0: np.arange(20), 2: np.array([0, 3])}):                       # every channel of a store
            got = {}
            for route in ROUTES:
                monkeypatch.setattr(J, "DRAWN_FROM", route)
                seen["table"].clear()
                seen["cells"] = 0
                got[route] = drawn.read(at, 2048, flip, picked=picked)
                files = sum(max(len(ch), 2) for ch in picked.values())                 # one channel is read twice
                assert (sorted(seen["table"]), seen["cells"]) == \
                    ((["b"], files) if route == "cells" else (["a", "b", "c"], 0))
            (x, cov), (y, cov_y) = got["cells"], got["table"]
            assert x.tobytes() == y.tobytes() and cov.tobytes() == cov_y.tobytes()     # bits, and zeros' signs too
            full, _ = whole.read(at, 2048, flip)
            np.testing.assert_array_equal(y[:, cov_y], full[:, cov_y])
            cols = rng.choice(drawn.n, 30, replace=False)
            both = []
            for route in ROUTES:
                monkeypatch.setattr(J, "DRAWN_FROM", route)
                both.append(drawn.read_columns(at, 2048, cols, flip))
            assert both[0][0].tobytes() == both[1][0].tobytes() and both[0][1].tobytes() == both[1][1].tobytes()
            np.testing.assert_array_equal(both[1][0], full[:, cols])


def test_the_route_is_the_faster_by_the_measured_rates_and_one_the_store_has(tmp_path, monkeypatch):
    assert J.DRAWN_FROM == "auto" and J.CELL_READERS == 32
    by_cells = lambda k: math.ceil(k / J.CELL_READERS) * J.CELL_ROUND_S                    # noqa: E731
    by_table = lambda n: J.TABLE_WAIT_S + n / J.TABLE_BYTES_S                              # noqa: E731
    # the measurement of 30 Dec on the 18,711-channel store, 256 drawn: the rule's times are the medians
    gtex = {4096: 4096 * 18711 * 2, 32768: 32768 * 18711 * 2}
    assert abs(by_cells(256) - 1.40) < 0.05 and abs(by_table(gtex[4096]) - 1.40) < 0.05
    assert abs(by_table(gtex[32768]) - 4.26) < 0.05
    assert J.drawn_route(gtex[4096], 256) == "cells"         # a tie at 131,072 bases: the channel files
    assert J.drawn_route(gtex[32768], 256) == "cells"        # a megabase: the table is three times slower
    # a store with fewer channels (1,643 at 32 bases, 13 MB a window): its table, when many channels are drawn
    small = 4096 * 1643 * 2
    assert J.drawn_route(small, 256) == "table" and J.drawn_route(1, 256) == "table"
    assert J.drawn_route(10 ** 12, 256) == "cells"
    few = next(k for k in range(1, 10 ** 6) if J.drawn_route(small, k) == "table")
    assert few == 225 and J.drawn_route(small, few + 1000) == "table"
    assert all(J.drawn_route(1, k) == "cells" for k in range(1, 193))                    # a few files beat any table
    assert J.drawn_route(1, 193) == "table"
    # not on a tie: the table has to be faster by TABLE_GAIN
    edge = int((by_cells(256) / J.TABLE_GAIN - J.TABLE_WAIT_S) * J.TABLE_BYTES_S)
    assert J.drawn_route(edge - 1000, 256) == "table" and J.drawn_route(edge + 1000, 256) == "cells"
    assert by_table(edge + 1000) < by_cells(256)
    # a route the store does not have is not taken, whatever is asked for
    assert J.drawn_route(1, 256, has_table=False) == "cells" and J.drawn_route(10 ** 12, 256, has_cells=False) == "table"
    monkeypatch.setattr(J, "DRAWN_FROM", "table")
    assert J.drawn_route(10 ** 12, 256) == "table" and J.drawn_route(1, 256, has_table=False) == "cells"
    monkeypatch.setattr(J, "DRAWN_FROM", "cells")
    assert J.drawn_route(1, 256) == "cells" and J.drawn_route(1, 256, has_cells=False) == "table"
    # by itself: the few channels drawn here come from their files; were a table read at once, from the table
    monkeypatch.setattr(J, "DRAWN_FROM", "auto")
    _, drawn = big_table(tmp_path)
    seen = spy_reads(monkeypatch)
    picked = drawn.draw(np.random.default_rng(0))
    x, cov = drawn.read(0, 2048, picked=picked)
    assert seen["table"] == ["b"] and seen["cells"] == sum(len(ch) for ch in picked.values())
    monkeypatch.setattr(J, "TABLE_WAIT_S", 0.0)
    seen["table"].clear()
    seen["cells"] = 0
    y, cov_y = drawn.read(0, 2048, picked=picked)
    assert sorted(seen["table"]) == ["a", "b", "c"] and seen["cells"] == 0
    assert x.tobytes() == y.tobytes() and cov.tobytes() == cov_y.tobytes()


@pytest.mark.parametrize("flip", [False, True])
def test_a_store_whose_table_is_not_there_is_read_from_its_channel_files(tmp_path, monkeypatch, flip):
    whole, drawn = big_table(tmp_path)
    picked = drawn.draw(np.random.default_rng(3))
    monkeypatch.setattr(J, "DRAWN_FROM", "table")
    want, cov_want = drawn.read(1024, 2048, flip, picked=picked)
    assert all(t is not None and Path(t.filename).name == "target.f16" for t in drawn.whole_rows.values())
    assert sorted(drawn.whole_rows) == [0, 2]
    (tmp_path / "a" / "target.f16").rename(tmp_path / "a" / "target.f16.assembling")   # as while it is being written
    late = J.TrackTable(dict(zip(drawn.names, drawn.stores)), cell=64, finest=8, draw={"a": 6, "c": 4})
    assert late.whole_rows[0] is None and late.whole_rows[2] is not None
    seen = spy_reads(monkeypatch)
    for route in ("table", "auto"):
        monkeypatch.setattr(J, "DRAWN_FROM", route)
        seen["table"].clear()
        seen["cells"] = 0
        x, cov = late.read(1024, 2048, flip, picked=picked)
        if route == "table":                                # a: its files, there is no table; c: its table
            assert sorted(seen["table"]) == ["b", "c"] and seen["cells"] == len(picked[0])
        else:                                               # the rule: so few channels come from their files
            assert seen["table"] == ["b"] and seen["cells"] == len(picked[0]) + len(picked[2])
        assert x.tobytes() == want.tobytes() and cov.tobytes() == cov_want.tobytes()
    assert J.whole_rows_of(fake_store(64, 3, 32, 0)) is None                             # an array is no table file


# ------------------------------------------------------------------------------------------------------ the draw

def test_every_channel_is_drawn_about_equally_and_a_pair_together(tmp_path):
    _, drawn = big_table(tmp_path, draw=6)
    d = drawn.draws[0]
    assert (d.take, len(d.first), d.eligible) == (3, 10, 20)          # six channels of pairs: three pairs
    rng = np.random.default_rng(0)
    n, counts = 6000, np.zeros(20)
    for _ in range(n):
        ch = d.draw(rng)
        assert len(ch) == 6 and (np.diff(ch) > 0).all()
        np.testing.assert_array_equal(ch[0::2] + 1, ch[1::2])         # P and M of one sample
        counts[ch] += 1
    np.testing.assert_allclose(counts / n, 0.3, atol=0.025)           # 3 of 10 pairs; one sd is 0.006
    # a store of unstranded channels and one pair: four channels are round(4 * 10 / 11) = 4 units, each alike
    c = drawn.draws[2]
    assert (c.take, len(c.first), c.eligible) == (4, 10, 11)
    cc = np.zeros(11)
    for _ in range(n):
        ch = c.draw(rng)
        assert (9 in ch) == (10 in ch) and len(ch) in (4, 5)
        cc[ch] += 1
    np.testing.assert_allclose(cc / n, 0.4, atol=0.025)


def test_with_draw_by_a_step_goes_round_the_label_s_values(tmp_path):
    ids = [f"g{k}" for k in range(60)]
    tissues = ["blood"] * 40 + ["liver"] * 12 + ["brain"] * 6 + ["skin"] * 2      # one tissue holds two thirds
    st = XH.open_store(write_store(tmp_path / "g", ids, 32, 0, tissues=tissues))
    t = J.TrackTable({"g": st}, cell=64, draw={"g": 8}, draw_by="tissue")
    d = t.draws[0]
    assert d.values == ["blood", "brain", "liver", "skin"] and d.take == 8
    rng = np.random.default_rng(0)
    n, counts = 6000, np.zeros(60)
    lab = np.array(tissues)
    for _ in range(n):
        ch = d.draw(rng)
        assert len(ch) == 8
        assert [int((lab[ch] == v).sum()) for v in ("blood", "liver", "brain", "skin")] == [2, 2, 2, 2]
        counts[ch] += 1
    for v, size in (("blood", 40), ("liver", 12), ("brain", 6), ("skin", 2)):     # even inside a tissue
        np.testing.assert_allclose(counts[lab == v] / n, 2 / size, atol=0.03)
    # a value with fewer channels than its turn gives what it has, and the others fill the room
    t12 = J.TrackTable({"g": st}, cell=64, draw={"g": 12}, draw_by={"g": "tissue"})
    for _ in range(50):
        ch = t12.draws[0].draw(rng)
        got = [int((lab[ch] == v).sum()) for v in ("blood", "liver", "brain", "skin")]
        assert got[3] == 2 and sum(got) == 12 and min(got[:3]) >= 3 and max(got[:3]) <= 4
    # without draw_by the same store follows the channels' numbers: two thirds of a draw is blood
    plain = J.TrackTable({"g": st}, cell=64, draw={"g": 8}).draws[0]
    share = np.mean([(lab[plain.draw(rng)] == "blood").mean() for _ in range(2000)])
    assert abs(share - 2 / 3) < 0.03
    with pytest.raises(ValueError, match="no field 'organ'"):
        J.TrackTable({"g": st}, cell=64, draw={"g": 8}, draw_by="organ")


def test_a_channel_masked_in_the_record_is_never_drawn_and_neither_is_its_partner(tmp_path):
    _, drawn = big_table(tmp_path, draw=8, masked=(4, 11))            # s2_P and s5_M
    d = drawn.draws[0]
    assert (len(d.first), d.eligible, d.take) == (8, 16, 4)
    rng = np.random.default_rng(0)
    seen = np.zeros(20, dtype=bool)
    for _ in range(500):
        seen[d.draw(rng)] = True
    assert not seen[[4, 5, 10, 11]].any() and seen[[0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19]].all()
    assert "2 masked in the record" in d.words()
    # a draw as large as the store takes every channel that can be drawn, and no other
    every = J.TrackTable({"a": drawn.stores[0]}, cell=64, draw={"a": 1000}).draws[0]
    np.testing.assert_array_equal(every.draw(rng), np.flatnonzero(~np.isin(np.arange(20), [4, 5, 10, 11])))


def test_the_draw_is_the_generator_s_and_a_window_without_one_has_its_own_fixed_draw(tmp_path):
    _, drawn = big_table(tmp_path)
    same = lambda a, b: all(np.array_equal(a[i], b[i]) for i in a)    # noqa: E731
    a = [drawn.draw(np.random.default_rng([0, 0, 1])) for _ in range(2)]
    assert same(a[0], a[1])                                           # a worker's seed gives its draws again
    r = np.random.default_rng([0, 0, 1])
    first, second = drawn.draw(r), drawn.draw(r)
    assert same(first, a[0]) and not same(first, second)              # each window its own
    assert not same(drawn.draw(np.random.default_rng([0, 0, 2])), a[0])          # another worker, another draw
    assert same(drawn.draw(None, 1024, False), drawn.draw(None, 1024, False))    # a held-out window: fixed
    assert not same(drawn.draw(None, 1024, False), drawn.draw(None, 2048, False))
    other = J.TrackTable(dict(zip(drawn.names, drawn.stores)), cell=64, finest=8, draw={"a": 6, "c": 4}, draw_seed=1)
    assert not same(other.draw(None, 1024, False), drawn.draw(None, 1024, False))


def test_what_cannot_draw_says_so(tmp_path, cells_route):
    whole, _ = big_table(tmp_path)
    stores = dict(zip(whole.names, whole.stores))
    with pytest.raises(ValueError, match="no file of their own"):
        J.TrackTable(stores, cell=64, draw={"b": 3})                  # a store without cells/
    with pytest.raises(ValueError, match="no stores of this table"):
        J.TrackTable(stores, cell=64, draw={"rna": 3})
    with pytest.raises(ValueError, match="draw_by names"):
        J.TrackTable(stores, cell=64, draw={"a": 4}, draw_by={"c": "tissue"})
    with pytest.raises(ValueError, match="needs samples.json"):
        J.TrackTable(stores, cell=64, draw={"a": 4}, draw_by="tissue")
    with pytest.raises(ValueError, match="pre-binned track store on disk"):
        J.TrackTable({"f": fake_store(64, 3, 32, 0)}, cell=64, draw={"f": 2})
    with pytest.raises(ValueError, match="do not draw"):
        whole.read(0, 2048, picked={0: np.array([1])})
    os.truncate(tmp_path / "a" / "cells" / "F003.target.f16", 100)   # a channel's file shorter than the table
    t = J.TrackTable(stores, cell=64, draw={"a": 4})
    with pytest.raises(OSError, match="ends before cell"):
        t.read(4096, 2048, picked={0: np.array([2, 3])})


# --------------------------------------------------------------------------------------- nothing drawn: unchanged

def test_a_table_that_draws_nothing_reads_what_it_read_before_to_the_bit(tmp_path):
    whole, _ = big_table(tmp_path)
    fakes = {"fine": fake_store(TOTAL // 8, 6, 8, 3, swap=[1, 0, 2, 3, 5, 4],
                                gaps=[np.zeros((0, 2), np.int64)] * 5 + [np.array([[512, 700]])]),
             "mid": fake_store(TOTAL // 32, 4, 32, 4), "coarse": fake_store(TOTAL // 128, 3, 128, 5)}
    fakes["fine"].flip_gain = np.random.default_rng(0).uniform(0.5, 2, 6).astype(np.float32)
    for table in (whole, J.TrackTable(dict(zip(whole.names, whole.stores)), cell=64),
                  J.TrackTable(fakes, cell=64, finest=8), J.TrackTable(fakes, cell=64),
                  J.TrackTable(fakes, cell=32, finest=16), J.TrackTable.open([f"a:{tmp_path / 'a'}",
                                                                              f"b:{tmp_path / 'b'}"], 64, 8)):
        assert table.draws == {}
        rng = np.random.default_rng(7)
        state = rng.bit_generator.state
        assert table.draw(rng) is None and rng.bit_generator.state == state     # and takes no random number
        for at in (0, 512, 4096):
            for flip in (False, True):
                x, cov = table.read(at, 2048, flip)
                rx, rcov = reference_read(table, at, 2048, flip)
                np.testing.assert_array_equal(x, rx)
                np.testing.assert_array_equal(cov, rcov)
                # a drawing table asked for every channel reads the same
    (tmp_path / "again").mkdir()
    _, drawn = big_table(tmp_path / "again")
    for flip in (False, True):
        x, cov = drawn.read(1024, 2048, flip)
        rx, rcov = reference_read(drawn, 1024, 2048, flip)
        np.testing.assert_array_equal(x, rx)
        np.testing.assert_array_equal(cov, rcov)


def reference_hide_mask(groupings, rng, dna_only=0.3):
    """``hide_mask`` as it stood at 1264e80."""
    n = len(groupings[0])
    if rng.random() < dna_only:
        return np.zeros(n, dtype=bool)
    usable = [g for g in groupings if len(np.unique(g)) >= 2]
    if not usable:
        return np.zeros(n, dtype=bool)
    g = usable[int(rng.integers(len(usable)))]
    ids = np.unique(g)
    shown = rng.random(len(ids)) < rng.uniform(0.2, 0.8)
    if shown.all():
        shown[int(rng.integers(len(ids)))] = False
    if not shown.any():
        shown[int(rng.integers(len(ids)))] = True
    return np.isin(g, ids[shown])


def test_the_modules_are_what_they_were_when_no_channel_is_drawn():
    groupings = [np.repeat(np.arange(4), 5), np.tile(np.arange(10), 2), np.zeros(20, dtype=np.int64)]
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    for _ in range(300):
        np.testing.assert_array_equal(J.hide_mask(groupings, a, 0.3), reference_hide_mask(groupings, b, 0.3))
    assert a.bit_generator.state == b.bit_generator.state
    torch.manual_seed(0)
    x = torch.rand(2, 16, 6) * 3
    new, old_mean, old_var = J.RunningNorm(6), torch.zeros(6), torch.ones(6)
    for _ in range(3):
        flat = x.reshape(-1, 6).float()
        old_mean.lerp_(flat.mean(0), 0.01), old_var.lerp_(flat.var(0), 0.01)
        want = (x - old_mean) / torch.sqrt(old_var + 1e-4)
        assert torch.equal(new(x), want)
    assert torch.equal(new.mean, old_mean) and torch.equal(new.var, old_var)
    new.calibrate_from([x[:1], x[1:]])
    flat = x.reshape(-1, 6).double()
    assert torch.allclose(new.mean, flat.mean(0).float()) and torch.allclose(new.var, flat.var(0).float())
    fuse = J.TrackFuse(6, 8, d_which=4)
    nn.init.normal_(fuse.inp.weight), nn.init.normal_(fuse.out.weight)
    v = torch.tensor([1, 0, 1, 1, 0, 0], dtype=torch.bool)
    assert torch.equal(fuse(x, v), fuse.inp(x * v.float()) + fuse.out(torch.tanh(fuse.which(v.float()))))


def test_the_reference_list_reads_the_same_through_the_code_before_and_after():
    """The run's own source list, each source's table read by ``jtrack.py`` of the code this branch started from
    and by this one: the same arrays. Needs the stores: ``KRON_DNA_REFERENCE_SOURCES`` (a source list) and
    ``KRON_DNA_REFERENCE_CODE`` (the ``src`` folder of a checkout at 1264e80)."""
    lst, code = os.environ.get("KRON_DNA_REFERENCE_SOURCES"), os.environ.get("KRON_DNA_REFERENCE_CODE")
    if not lst or not code:
        pytest.skip("KRON_DNA_REFERENCE_SOURCES and KRON_DNA_REFERENCE_CODE are not set")
    sp_ = importlib.util.spec_from_file_location("jtrack_reference", Path(code) / "kron_dna" / "jtrack.py")
    old = importlib.util.module_from_spec(sp_)
    sys.modules["jtrack_reference"] = old              # its dataclasses look their own module up by name
    try:
        sp_.loader.exec_module(old)
    finally:
        del sys.modules["jtrack_reference"]
    assert not hasattr(old, "ChannelDraw")
    rng = np.random.default_rng(0)
    read = 0
    for sp in json.load(open(lst))[:int(os.environ.get("KRON_DNA_REFERENCE_SOURCES_N", "3"))]:
        f = int(sp.get("finest", 8))
        a = old.TrackTable.open(list(sp["stores"]), cell=64, finest=None if f >= 64 else f)
        b = J.TrackTable.open(list(sp["stores"]), cell=64, finest=None if f >= 64 else f)
        assert (a.n, a.features, a.grid) == (b.n, b.features, b.grid) and b.draws == {}
        grid = int(np.lcm(a.grid, 64))
        total = min(int(getattr(st, "total_bases", 0) or 0) for st in a.stores) or 2 ** 27
        for flip in (False, True):
            at = int(rng.integers(0, (total - 131072) // grid)) * grid
            xa, ca = a.read(at, 131072, flip)
            xb, cb = b.read(at, 131072, flip)
            np.testing.assert_array_equal(xa, xb)
            np.testing.assert_array_equal(ca, cb)
            read += 1
    assert read >= 2


# ------------------------------------------------------------------------------------- statistics, losses, a step

def test_the_running_statistics_follow_a_channel_s_measured_rows_alone():
    torch.manual_seed(0)
    x = torch.rand(3, 16, 5) * 4
    obs = torch.tensor([[1, 1, 0, 0, 1], [1, 0, 0, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
    x = x * obs[:, None]                                              # an unread channel reads zero
    norm = J.RunningNorm(5, momentum=0.5)
    norm.mean.copy_(torch.arange(5.0)), norm.var.copy_(torch.full((5,), 2.0))
    out = norm(x, obs)
    for c in range(5):
        rows = x[obs[:, c], :, c].reshape(-1)
        if not len(rows):
            assert norm.mean[c] == c and norm.var[c] == 2.0           # never measured: as it was
            continue
        assert torch.allclose(norm.mean[c], 0.5 * c + 0.5 * rows.mean(), atol=1e-6)
        assert torch.allclose(norm.var[c], 0.5 * 2.0 + 0.5 * rows.var(), atol=1e-6)
    assert torch.allclose(out, (x - norm.mean) / torch.sqrt(norm.var + 1e-4))
    # every row measured: the old update, up to rounding
    a, b = J.RunningNorm(5), J.RunningNorm(5)
    y = torch.rand(2, 16, 5)
    a(y), b(y, torch.ones(2, 5, dtype=torch.bool))
    assert torch.allclose(a.mean, b.mean, atol=1e-7) and torch.allclose(a.var, b.var, atol=1e-7)
    # in evaluation nothing moves, with a mask or without
    b.eval()
    m = b.mean.clone()
    b(y * 3, torch.ones(2, 5, dtype=torch.bool))
    assert torch.equal(b.mean, m)
    # the start: each channel over the chunks that measured it; one no chunk measured keeps what it has
    c = J.RunningNorm(5)
    c.mean.fill_(7.0)
    seen = c.calibrate_observed((x[i], obs[i]) for i in range(3))
    assert seen == 4 and c.mean[2] == 7.0 and c.var[2] == 1.0
    for k in (0, 1, 3, 4):
        rows = x[obs[:, k], :, k].reshape(-1).double()
        assert torch.allclose(c.mean[k], rows.mean().float(), atol=1e-6)
        assert torch.allclose(c.var[k], rows.var().float(), atol=1e-6)
    # the encoder passes the mask on, per column of a folded table too
    enc = J.TrackEncoder(J.JTrackConfig(channels=[5], d_dna=8, d_z=4, track_width=8, track_layers=1))
    before = enc.inorm.mean.clone()
    enc(x, obs, observed=obs)
    assert enc.inorm.mean[2] == before[2] and (enc.inorm.mean[[0, 1, 3, 4]] != before[[0, 1, 3, 4]]).all()


class Dna(nn.Module):
    def __init__(self, cell: int = 64, d: int = 24):
        super().__init__()
        self.emb = nn.Embedding(5, 16)
        self.conv = nn.Conv1d(16, d, cell, stride=cell)

    def forward(self, seq, extra=None):
        h = self.conv(self.emb(seq).transpose(1, 2)).transpose(1, 2)
        return h if extra is None else h + extra


def test_one_step_with_a_drawing_store_is_finite_and_only_the_drawn_channels_get_a_gradient(tmp_path):
    torch.manual_seed(0)
    _, drawn = big_table(tmp_path, draw=6)
    rng = np.random.default_rng(0)
    items = [drawn.read(at, 2048, flip, picked=drawn.draw(rng)) for at, flip in ((0, False), (2048, True))]
    x = torch.from_numpy(np.stack([i[0] for i in items]))             # [2, 32, columns], each row its own draw
    cov = torch.from_numpy(np.stack([i[1] for i in items]))
    assert (cov[0] != cov[1]).any()
    seq = torch.randint(0, 4, (2, 2048))
    c = J.JTrackConfig(channels=drawn.features, stores=drawn.names, d_dna=24, d_z=4, track_width=16, track_layers=1,
                       pred_layers=0)
    dna, trk, pred, emb = Dna(), J.TrackEncoder(c), J.Predictor(c), J.Embedding(c)
    mean0, var0 = trk.inorm.mean.clone(), trk.inorm.var.clone()
    hd = dna(seq)
    ht, zt = trk(x, cov, observed=cov)
    loss, parts = J.jtrack_loss(hd, emb(hd), pred(hd), ht, zt, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(loss) and all(np.isfinite(v) for v in parts.values())
    loss.backward()
    used = cov.any(0)
    g = trk.inp.weight.grad                                           # [width, columns]: a column per channel
    assert not g[:, ~used].any() and (g[:, used].abs().sum(0) > 0).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for m in (dna, trk, pred, emb) for p in m.parameters())
    assert torch.equal(trk.inorm.mean[~used], mean0[~used]) and torch.equal(trk.inorm.var[~used], var0[~used])
    assert (trk.inorm.mean[used] != mean0[used]).all()
    # what a row did not draw does not reach its track state: other values there, the same state
    trk.eval()
    with torch.no_grad():
        noisy = torch.where(cov[:, None], x, torch.rand_like(x) * 9)
        assert torch.equal(trk(noisy, cov)[1], trk(x, cov)[1])


def test_with_the_merged_design_a_row_is_shown_only_what_it_read_and_scored_only_on_what_it_read(tmp_path):
    torch.manual_seed(0)
    _, drawn = big_table(tmp_path, draw=6)
    rng = np.random.default_rng(0)
    items = [drawn.read(at, 2048, False, picked=drawn.draw(rng)) for at in (0, 2048)]
    x = torch.from_numpy(np.stack([i[0] for i in items]))
    cov = torch.from_numpy(np.stack([i[1] for i in items]))
    n = drawn.n
    by_store = np.concatenate([np.full(f, i) for i, f in enumerate(drawn.features)])
    by_sample = np.concatenate([np.tile(np.repeat(np.arange(10), 2), drawn.subs[0]), np.full(drawn.features[1], 10),
                                np.tile(np.arange(11, 22), drawn.subs[2])])
    present = cov.any(0).numpy()
    hrng = np.random.default_rng(1)
    for _ in range(300):                                              # hidden and shown among what was read
        vis = J.hide_mask([by_store, by_sample], hrng, 0.3, present=present)
        assert not vis[~present].any()
        if vis.any():
            assert (present & ~vis).any()                             # something read stays hidden: a target
            assert any(np.array_equal(vis, np.isin(g, np.unique(g[vis])) & present)       # whole present groups
                       for g in (by_store, by_sample))
    assert not J.hide_mask([by_store], hrng, 0.0, present=np.zeros(n, dtype=bool)).any()   # nothing read
    vis = J.hide_mask([by_store, by_sample], np.random.default_rng(5), 0.0, present=present)
    assert vis.any()
    v = torch.from_numpy(vis)[None] & cov                             # as the training step builds it
    c = J.JTrackConfig(channels=drawn.features, d_dna=24, d_z=4, track_width=16, track_layers=1, pred_layers=0)
    dna, trk, pred, emb = Dna(), J.TrackEncoder(c), J.Predictor(c), J.Embedding(c)
    fuse, head = J.TrackFuse(n, 24, d_which=8), J.Readout(n, 24)
    nn.init.normal_(fuse.inp.weight, std=0.1), nn.init.normal_(fuse.out.weight, std=0.1)
    nn.init.normal_(head.out.weight, std=0.1)
    with torch.no_grad():
        xn = trk.normalised(x, cov)
    extra = fuse(xn, v)
    for b in range(2):                                                # a mask per row is each row with its own
        assert torch.allclose(extra[b], fuse(xn[b:b + 1], v[b])[0], atol=1e-6)
    seq = torch.randint(0, 4, (2, 2048))
    hd = dna(seq, extra)
    ht, zt = trk(xn, cov & ~v, normalised=True)
    loss, _ = J.jtrack_loss(hd, emb(hd), pred(hd), ht, zt, generator=torch.Generator().manual_seed(0))
    scored = J.scored_columns(cov, v, trk.sub)
    assert torch.equal(scored, cov & ~v) and not scored[~cov].any() and scored.any()
    r = J.readout_loss(head(hd), xn, scored)
    total = loss + r
    assert torch.isfinite(total)
    total.backward()
    shown, hidden = v.any(0), (cov & ~v).any(0)
    assert not fuse.inp.weight.grad[:, ~shown].any() and fuse.inp.weight.grad[:, shown].any()
    assert not fuse.which.weight.grad[:, ~shown].any()
    assert not trk.inp.weight.grad[:, ~hidden].any() and (trk.inp.weight.grad[:, hidden].abs().sum(0) > 0).all()
    gh = head.out.weight.grad                                         # [columns, d]: the readout's rows
    assert not gh[~hidden].any() and (gh[hidden].abs().sum(1) > 0).all()


# ------------------------------------------------------------------------------------------- the source, a readout

@pytest.fixture()
def toy(tmp_path, monkeypatch):
    """A genome of two contigs under ``$KRON_FM_DATA`` and a source list on it: one source that draws from the
    stranded store, and the same stores with nothing drawn."""
    root = tmp_path / "data"
    g = root / "interim" / "genome" / "toy"
    g.mkdir(parents=True)
    np.random.default_rng(0).integers(0, 4, TOTAL).astype(np.uint8).tofile(g / "bases.u8")
    pl.DataFrame({"chrom": ["chr1", "chr8"], "start": [0, 0], "end": [4096, 4096], "offset": [0, 4096]}
                 ).write_parquet(g / "contigs.parquet")
    monkeypatch.setenv("KRON_FM_DATA", str(root))
    a = write_store(tmp_path / "a", pairs(10), 8, 0, tissues=[f"t{k // 2 % 5}" for k in range(20)])
    b = write_store(tmp_path / "b", [f"u{k}" for k in range(7)], 32, 1, cells_folder=False)
    plain = dict(name="toy", genome="toy", stores=[f"rnagtexsamples:{a}", f"b:{b}"], share=1.0, held_out=["chr8"])
    return plain, dict(plain, draw={"rnagtexsamples": 6}, draw_by={"rnagtexsamples": "tissue"})


def test_a_source_reads_a_worker_s_draw_a_window_s_own_and_every_channel(toy):
    plain, drawing = toy
    src, ref = JT.Source(drawing, 8, 1024, 64), JT.Source(plain, 8, 1024, 64)
    assert sorted(src.table.draws) == [0] and ref.table.draws == {}
    rng = np.random.default_rng([0, 0, 1])
    off = src.draw(rng)
    full = ref.read(off, True)
    state = rng.bit_generator.state
    ref.read(off, True, rng)                                          # a source that draws nothing takes no number
    assert rng.bit_generator.state == state
    codes, x, cov, *_ = src.read(off, True, rng)      # (merged 2 Jan 2027: a read gives six values)
    assert rng.bit_generator.state != state
    np.testing.assert_array_equal(codes, full[0])
    assert cov.sum() == 6 * 8 + 14 and cov[160:].all()                # six channels at eight sub-bins, and store b
    np.testing.assert_array_equal(x[:, cov], full[1][:, cov])
    assert not x[:, ~cov].any()
    covs = [src.read(off, True, rng)[2] for _ in range(6)]            # the generator moves on: other draws
    assert any((c != cov).any() for c in covs)
    fixed = [src.read(off, False) for _ in range(2)]                  # no generator: the window's own draw
    np.testing.assert_array_equal(fixed[0][2], fixed[1][2])
    np.testing.assert_array_equal(fixed[0][1], fixed[1][1])
    every = src.read(off, True, every=True)
    np.testing.assert_array_equal(every[1], full[1])
    assert every[2].all()
    np.testing.assert_array_equal(src.bases(off, True), codes)
    cols = np.array([3, 150, 161, 20])
    np.testing.assert_array_equal(src.targets([off, off], cols).numpy()[1], np.log1p(ref.read(off, False)[1][:, cols]))
    assert JT.draws_of([plain]) == {} and JT.draws_of([plain, drawing]) == {
        "toy": [{"rnagtexsamples": 6}, {"rnagtexsamples": "tissue"}, 0]}
    import typer

    with pytest.raises(typer.BadParameter, match="no stores of this table"):
        JT.Source(dict(plain, draw={"rna": 4}), 8, 1024, 64)
    with pytest.raises(typer.BadParameter, match="draw_by without draw"):
        JT.Source(dict(plain, draw_by="tissue"), 8, 1024, 64)


def test_a_readout_over_every_channel_of_a_drawing_store_works_in_chunks(toy):
    """Windows' DNA states against every column of a source that draws: the targets are read whole, a chunk of
    columns at a time, and each chunk's scores are the ridge's own on those columns."""
    _, drawing = toy
    src = JT.Source(drawing, 8, 1024, 64)
    ref = JT.Source(dict(drawing, draw=None, draw_by=None), 8, 1024, 64)
    rng = np.random.default_rng(0)
    offs = [src.draw(rng, True) for _ in range(10)] + [src.draw(rng, False) for _ in range(4)]
    whole = torch.from_numpy(np.stack([np.log1p(ref.read(o, False)[1]) for o in offs]))    # [14, 16, 174]
    torch.manual_seed(0)
    mix = torch.randn(whole.shape[-1], 12)
    x = whole @ mix + 0.1 * torch.randn(14, 16, 12)                   # states that hold the tracks, in 12 numbers
    calls = []

    def y_of(cols):
        calls.append(len(cols))
        return src.targets(offs, cols)

    cols = np.arange(src.table.n)
    r, mom, alphas = JT.ridge_by_column_chunks(x, y_of, cols, 10, torch.device("cpu"), chunk=50)
    assert src.table.n == 174
    assert calls == [50, 50, 50, 24] and r.shape == (174,) and mom.shape == (4, 174, 6) and len(alphas) == 4
    for a in range(0, 174, 50):
        r1, m1, a1 = JT._ridge(x, whole[:, :, a:a + 50], 10, torch.device("cpu"))
        np.testing.assert_allclose(r[a:a + 50], r1, atol=1e-6)
        np.testing.assert_allclose(mom[:, a:a + 50], m1, rtol=1e-5, atol=1e-5)
        assert alphas[a // 50] == a1
    assert np.isfinite(r).all()
    # a trained readout head over all columns, a chunk at a time, is the head's answer on those columns
    head = J.Readout(src.table.n, 12)
    nn.init.normal_(head.out.weight)
    with torch.no_grad():
        full = head(x[10:])
        for c in src.table.column_chunks(64):
            ct = torch.from_numpy(c)
            part = torch.nn.functional.linear(x[10:], head.out.weight[ct], head.out.bias[ct])
            assert torch.allclose(part, full[..., ct], atol=1e-6)
            m = np.stack([JT.window_moments(part[w], src.targets([o], c)[0]) for w, o in enumerate(offs[10:])])
            assert np.isfinite(JT.pearson_of_sums(m.sum(0))).all()


# ------------------------------------------------------------- packed: the columns that were read, and no others

def laid_out(values: np.ndarray, cols: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((values.shape[0], n), dtype=np.float32)
    out[:, cols] = values
    return out


@pytest.mark.parametrize("cell,finest,bin", [(64, 8, 8), (64, None, 8), (64, 32, 8), (32, 8, 32), (64, 16, 16)])
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("by", [None, "tissue"])
@pytest.mark.parametrize("route", ROUTES)
def test_the_packed_read_is_the_dense_read_s_columns_to_the_bit_on_both_strands(tmp_path, monkeypatch, cell, finest,
                                                                              bin, flip, by, route):
    """``read_packed`` holds the drawn channels' columns and the whole of a store that draws nothing; laid out at
    their indices they are ``read``'s array, byte for byte, and ``covered`` is the same."""
    monkeypatch.setattr(J, "DRAWN_FROM", route)
    _, drawn = big_table(tmp_path, cell=cell, finest=finest, bin=bin, by=by)
    rng = np.random.default_rng(7)
    batch = []
    for at in (0, 1024, TOTAL - 2048):
        picked = drawn.draw(rng)
        x, cov = drawn.read(at, 2048, flip, picked=picked)
        v, c, cov_p = drawn.read_packed(at, 2048, flip, picked=picked)
        assert v.dtype == np.float32 and c.dtype == np.int64 and v.shape == (x.shape[0], len(c))
        assert (np.diff(c) > 0).all() and c[0] >= 0 and c[-1] < drawn.n       # the table's order, none twice
        want = sum(drawn.subs[i] * len(ch) for i, ch in picked.items()) + drawn.features[1]
        assert len(c) == want < drawn.n                                     # the drawn channels and store b
        np.testing.assert_array_equal(cov_p, cov)
        assert not cov[np.setdiff1d(np.arange(drawn.n), c)].any()           # nothing covered is left out
        dense = laid_out(v, c, drawn.n)
        assert dense.tobytes() == x.tobytes()                               # the same bits, signed zeros too
        one = J.Packed.of(v, c, drawn.n)
        assert one.shape == (1, *x.shape) and one.nbytes == v.nbytes + c.nbytes
        assert one.dense().numpy().tobytes() == x.tobytes()
        batch.append((x, one))
    # a batch: each window its own columns; laid out, the windows' dense reads stacked
    both = J.Packed.stack([b[1] for b in batch])
    assert len(both) == 3 and any(not torch.equal(both.cols[0], k) for k in both.cols[1:])
    stacked = torch.from_numpy(np.stack([b[0] for b in batch]))
    assert torch.equal(both.dense(), stacked) and both.dense().numpy().tobytes() == stacked.numpy().tobytes()
    assert J.dense_of(both).shape == stacked.shape and J.dense_of(stacked) is stacked
    # a drawing store that picked does not name is read whole; a store left out has no column; no draw at all
    x, cov = drawn.read(0, 2048, flip, picked={0: picked[0]})
    v, c, cov_p = drawn.read_packed(0, 2048, flip, picked={0: picked[0]})
    assert len(c) == drawn.subs[0] * len(picked[0]) + drawn.features[1] + drawn.features[2]
    assert laid_out(v, c, drawn.n).tobytes() == x.tobytes() and (cov_p == cov).all()
    x, cov = drawn.read(0, 2048, flip, picked=picked, only={1, 2})
    v, c, cov_p = drawn.read_packed(0, 2048, flip, picked=picked, only={1, 2})
    assert c.min() >= drawn.starts[1] and laid_out(v, c, drawn.n).tobytes() == x.tobytes() and (cov_p == cov).all()
    x, cov = drawn.read(0, 2048, flip)
    v, c, cov_p = drawn.read_packed(0, 2048, flip)
    np.testing.assert_array_equal(c, np.arange(drawn.n))
    assert v.tobytes() == x.tobytes() and (cov_p == cov).all()


@pytest.mark.parametrize("flip", [False, True])
def test_one_drawn_channel_an_unsorted_draw_and_an_empty_one_pack_as_they_read(tmp_path, cells_route, flip):
    _, drawn = big_table(tmp_path, finest=8)
    for picked in ({0: np.array([3]), 2: np.array([10])}, {0: np.array([5, 2, 4]), 2: np.array([9, 0])},
                   {0: np.zeros(0, dtype=np.int64), 2: np.zeros(0, dtype=np.int64)}):
        x, cov = drawn.read(1024, 1024, flip, picked=picked)
        v, c, cov_p = drawn.read_packed(1024, 1024, flip, picked=picked)
        assert laid_out(v, c, drawn.n).tobytes() == x.tobytes() and (cov_p == cov).all()
        assert J.Packed.of(v, c, drawn.n).dense().numpy().tobytes() == x.tobytes()
    with pytest.raises(ValueError, match="do not draw"):
        drawn.read_packed(0, 1024, flip, picked={1: np.array([0])})
    with pytest.raises(ValueError, match="one column for each"):
        J.Packed([torch.zeros(4, 3)], [torch.zeros(2, dtype=torch.int64)], 9)


def test_a_table_that_draws_nothing_packs_to_every_column_and_its_source_reads_an_array(toy):
    plain, drawing = toy
    ref, src = JT.Source(plain, 8, 1024, 64), JT.Source(drawing, 8, 1024, 64)
    for flip in (False, True):
        codes, x, cov, *_ = ref.read(1024, flip)
        codes_p, x_p, cov_p, *_ = ref.read(1024, flip, packed=True)          # nothing drawn: the array it was
        assert isinstance(x_p, np.ndarray) and x_p.tobytes() == x.tobytes() and (cov_p == cov).all()
        v, c, cv = ref.table.read_packed(1024, 1024, flip)
        np.testing.assert_array_equal(c, np.arange(ref.table.n))
        assert v.tobytes() == x.tobytes() and (cv == cov).all()
        out = JT.collate([ref.read(1024, flip, packed=True), ref.read(2048, flip, packed=True)])
        assert isinstance(out[1], torch.Tensor) and out[1].shape == (2, 16, ref.table.n)
        # a drawing source: packed on request, the array otherwise (a probe's read), every channel as before
        assert isinstance(src.read(1024, flip)[1], np.ndarray)
        assert isinstance(src.read(1024, flip, every=True, packed=True)[1], np.ndarray)
        d, p = src.read(1024, flip), src.read(1024, flip, packed=True)       # the window's own fixed draw
        assert isinstance(p[1], J.Packed) and p[1].dense()[0].numpy().tobytes() == d[1].tobytes()
        assert (p[2] == d[2]).all() and (p[0] == d[0]).all()


def wide_store(path: Path, channels: int, cells: int, bin: int) -> Path:
    """A store as wide as the GTEx per-sample one, cheap to write: the table is a hole in its file (it is not
    read here), and every channel's own file is a link to one of 64 written files."""
    rng = np.random.default_rng(0)
    path.mkdir()
    (path / "cells").mkdir()
    for name in ("target.f16", "log1p.f16"):
        with open(path / name, "wb") as f:
            f.truncate(cells * channels * 2)
    for k in range(64):
        (rng.random(cells) * 4).astype(np.float16).tofile(path / "cells" / f"S{k:05d}.target.f16")
    for k in range(64, channels):
        os.link(path / "cells" / f"S{k % 64:05d}.target.f16", path / "cells" / f"S{k:05d}.target.f16")
    ids = [f"s{k}" for k in range(channels)]
    (path / "binned.json").write_text(json.dumps(dict(
        ids=ids, cells=cells, bin=bin, total_bases=cells * bin, genome="toy", scales=[1.0] * channels,
        nonzero_mean=[1.0] * channels, assays=["RNA-seq"] * channels,
        tracks=[dict(channel=k, id=i, file=f"S{k:05d}", unobserved_contigs=[]) for k, i in enumerate(ids)])))
    return path


def test_a_window_of_256_channels_of_18711_is_a_few_mebibytes_not_292(tmp_path, cells_route):
    """The reviewer's case: 18,711 channels at 32-base cells, 256 drawn, 4,096 rows (131,072 bases). The packed
    read's output is under 8 MiB, and so is everything a worker hands on for the window; the dense read's array
    is 292 MiB. The peak of numpy's allocations while reading is counted too (``tracemalloc``)."""
    import tracemalloc

    channels, rows, mib = 18711, 4096, 2 ** 20
    st = XH.open_store(wide_store(tmp_path / "wide", channels, 2 * rows, 32))
    table = J.TrackTable({"rnagtexsamples": st}, cell=32, draw={"rnagtexsamples": 256})
    assert table.n == channels
    picked = table.draw(np.random.default_rng(0))
    assert len(picked[0]) == 256
    for flip in (False, True):
        table.read_packed(0, rows * 32, flip, picked=picked)                # files opened, pools made
        tracemalloc.start()
        v, c, cov = table.read_packed(0, rows * 32, flip, picked=picked)
        peak_packed = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert v.shape == (rows, 256) and c.shape == (256,) and cov.shape == (channels,)
        out_bytes = v.nbytes + c.nbytes + cov.nbytes
        assert out_bytes < 8 * mib and v.nbytes == rows * 256 * 4
        item = JT.collate([(np.zeros(rows * 32, dtype=np.int64), J.Packed.of(v, c, table.n), cov)] * 2)
        assert item[1].nbytes < 2 * 8 * mib and item[1].shape == (2, rows, channels)
        assert peak_packed < 32 * mib                                       # with the reader's working arrays
        tracemalloc.start()
        x, cov_d = table.read(0, rows * 32, flip, picked=picked)
        peak_dense = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert x.nbytes == rows * channels * 4 > 292 * mib and peak_dense > 292 * mib
        assert (x[:, c] == v).all() and int(np.count_nonzero(x)) == int(np.count_nonzero(v)) > 0
        assert (cov_d == cov).all() and cov.sum() == 256
        print(f"\nflip {flip}: packed output {out_bytes / mib:.2f} MiB (values {v.nbytes / mib:.2f}), peak while "
              f"reading {peak_packed / mib:.1f} MiB; dense output {x.nbytes / mib:.1f} MiB, peak while reading "
              f"{peak_dense / mib:.1f} MiB")
        del x


def test_one_training_step_from_packed_windows_is_the_step_from_dense_windows_to_the_last_bit(toy):
    """The worker's windows read packed, collated and laid out as the training step does it, against the same
    windows read dense and stacked (the route to 21f4a4b): the same batch, and after one step of a small model
    the same loss, the same gradients and the same running statistics, bit for bit. On the CPU; the real loop
    needs a card and is compared before and after the change by the memory job's two runs."""
    _, drawing = toy
    src = JT.Source(drawing, 8, 1024, 64)

    def batch(packed: bool):
        rng = np.random.default_rng([0, 0, 0])                              # a worker's generator
        offs = [src.draw(rng) for _ in range(3)]
        return JT.collate([src.read(o, bool(rng.integers(2)), rng, packed=packed) for o in offs])

    def step(item):
        torch.manual_seed(0)
        codes, x, cov, *_ = item
        x = J.dense_of(x, torch.device("cpu"))
        c = J.JTrackConfig(channels=src.table.features, stores=src.table.names, d_dna=24, d_z=4, track_width=16,
                           track_layers=1, pred_layers=0)
        dna, trk, pred, emb = Dna(), J.TrackEncoder(c), J.Predictor(c), J.Embedding(c)
        fuse = J.TrackFuse(src.table.n, 24, d_which=8)
        nn.init.normal_(fuse.inp.weight, std=0.1), nn.init.normal_(fuse.out.weight, std=0.1)
        groups = [np.concatenate([np.full(f, i) for i, f in enumerate(src.table.features)])]
        vis = J.hide_mask(groups, np.random.default_rng(3), 0.0, present=cov.any(0).numpy())
        v = torch.from_numpy(vis)[None] & cov
        with torch.no_grad():
            xn = trk.normalised(x, cov)
        hd = dna(codes, fuse(xn, v))
        ht, zt = trk(xn, cov & ~v, normalised=True)
        loss, parts = J.jtrack_loss(hd, emb(hd), pred(hd), ht, zt, generator=torch.Generator().manual_seed(0))
        loss.backward()
        grads = [p.grad.clone() for m in (dna, trk, pred, emb, fuse) for p in m.parameters() if p.grad is not None]
        return x, loss.detach(), parts, grads, trk.inorm.mean.clone(), trk.inorm.var.clone()

    dense, packed = batch(False), batch(True)
    assert isinstance(dense[1], torch.Tensor) and isinstance(packed[1], J.Packed)
    assert packed[1].nbytes < dense[1].numel() * 4                          # 6 of 20 channels, and store b whole
    assert torch.equal(dense[0], packed[0]) and torch.equal(dense[2], packed[2])
    a, b = step(dense), step(packed)
    assert a[0].numpy().tobytes() == b[0].numpy().tobytes()                 # the batch itself
    assert torch.isfinite(a[1]) and a[1].item().hex() == b[1].item().hex()  # the loss, to the last bit
    assert a[2] == b[2]
    assert len(a[3]) == len(b[3]) > 8 and all(torch.equal(g, h) for g, h in zip(a[3], b[3]))
    assert torch.equal(a[4], b[4]) and torch.equal(a[5], b[5])
    assert any(g.abs().sum() > 0 for g in a[3])


def test_a_described_draw_takes_the_same_columns_from_a_packed_window_as_from_the_table():
    """A described source that also draws channels of a large store: ``DescribedTracks.take`` is given the
    window packed (the columns that were read) and must give the columns the whole table gives, a column
    nobody read as zero."""
    import torch
    from kron_dna import jtrack as J

    rng = np.random.default_rng(3)
    n, cells = 40, 16
    cols = np.sort(rng.choice(n, 13, replace=False)).astype(np.int64)
    values = rng.normal(size=(cells, len(cols))).astype(np.float32)
    packed = J.Packed.of(values, cols, n)
    dense = packed.dense().numpy()[0]
    want = np.array([0, 5, 7, 39, 12, 12, 3], dtype=np.int64)
    assert np.array_equal(packed.columns(want), dense[:, want])
    assert np.array_equal(packed.columns(np.zeros(0, dtype=np.int64)), dense[:, :0])
    empty = J.Packed.of(np.zeros((cells, 0), dtype=np.float32), np.zeros(0, dtype=np.int64), n)
    assert not empty.columns(want).any()

    # the tracks' own take: two stores, the second at two sub-bins a cell
    rows = lambda s, c: [dict(list_source="a", store_key=s, channel=str(i), track=f"{s}{i}", assay="x",     # noqa: E731
                              biosample_term=f"t{i % 3}", genome="g", masked="1" if i == 2 else "0") for i in range(c)]
    labels = {"one": rows("one", 10), "two": rows("two", 15)}
    vocab = J.TrackVocab.build((r for v in labels.values() for r in v), ["assay", "tissue", "strand", "species"])
    tracks = J.DescribedTracks(["one", "two"], [10, 15], [1, 2], labels, vocab)
    assert tracks.n == n
    covered = np.zeros(n, dtype=bool)
    covered[cols] = True
    for seed in range(20):
        g1, g2 = np.random.default_rng(seed), np.random.default_rng(seed)
        d1, d2 = tracks.draw(g1, 6, 0.5, covered), tracks.draw(g2, 6, 0.5, covered)
        assert np.array_equal(d1, d2) and not tracks.masked[d1].any()
        a, b = tracks.take(dense, covered, d1, 6), tracks.take(packed, covered, d2, 6)
        assert all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(a, b))
    held = tracks.held_columns()
    assert held.sum() == 1 + 2 and held[2] and held[10 + 2] and held[10 + 15 + 2]
    with pytest.raises(ValueError):
        tracks.take(J.Packed.stack([packed, packed]), covered, d1, 6)
