"""A methylation store read as windows, its fraction loss under the known-cell mask, and its masked score."""
from __future__ import annotations

import json

import numpy as np
import torch

from kron_dna import xheads as X


def write(path, cells=32, t=2, bin=128):
    path.mkdir(parents=True)
    rng = np.random.default_rng(0)
    frac = rng.random((cells, t)).astype(np.float16)
    frac[rng.random((cells, t)) < 0.4] = np.nan
    frac.tofile(path / "fraction.f16")
    (path / "methyl.json").write_text(json.dumps(dict(ids=["E1", "E2"], cells=cells, bin=bin, genome="toy",
                                                      total_bases=cells * bin, encoding="float16 fraction")))
    return frac


def test_a_window_gives_the_fraction_and_where_it_is_known(tmp_path):
    frac = write(tmp_path / "m")
    st = X.open_store(tmp_path / "m")
    assert st.kind == "fraction_binned" and st.ids == ["E1", "E2"] and st.consts("cpu") == ()
    w = st.window(4 * 128, 8 * 128, 16 * 128)
    assert w.shape == (16, 2, 2) and not w[8:].any()
    known = np.isfinite(frac[4:12])
    assert np.array_equal(w[:8, :, 1] > 0, known) and np.allclose(w[:8, :, 0][known], frac[4:12][known])
    assert not w[:8, :, 0][~known].any()
    assert np.array_equal(st.window(4 * 128, 8 * 128, 16 * 128, flip=True)[:8], w[:8][::-1])
    assert st.differences(json.loads(json.dumps(st.identity))) == []


def test_the_fraction_loss_counts_known_supervised_cells_and_is_least_at_the_fraction(tmp_path):
    write(tmp_path / "m")
    st = X.open_store(tmp_path / "m")
    want = torch.as_tensor(np.stack([st.window(0, 16 * 128, 16 * 128), st.window(16 * 128, 16 * 128, 16 * 128)]))
    ok = torch.ones(2, 16 * 128)
    ok[1, :8 * 128] = 0                                               # half of row 1 is not supervised
    f, known = want[..., 0].float(), want[..., 1] > 0
    best = torch.logit(f.clamp(1e-3, 1 - 1e-3))
    at = X.head_loss(best, want, ok, (), kind="fraction_binned", bin=128)
    assert at < X.head_loss(best + 1.0, want, ok, (), kind="fraction_binned", bin=128)
    moved = best.clone()
    moved[~known] += 9.0                                              # an unknown cell counts nothing
    moved[1, :8] -= 9.0                                               # nor does an unsupervised one
    assert torch.allclose(at, X.head_loss(moved, want, ok, (), kind="fraction_binned", bin=128))
    tot, n = X.fraction_sums(best, want, ok, 128)
    assert int(n) == int(known[0].sum() + known[1, 8:].sum())
    pred, y = X.eval_pair(st, best, want, ())
    sc = st.scorer()
    sc.add(pred, y, vmask=want[..., 1])
    assert (sc.value() > 0.999).all() and sc.n.tolist() == known.reshape(-1, 2).sum(0).tolist()


def test_a_read_weighted_score_counts_a_cell_by_its_reads(tmp_path):
    frac = write(tmp_path / "m")
    reads = np.random.default_rng(1).integers(5, 500, frac.shape).astype(np.float16)
    reads.tofile(tmp_path / "m" / "reads.f16")
    st = X.open_store(tmp_path / "m")
    r = st.reads(0, 32 * 128, 32 * 128)
    known = np.isfinite(frac)
    assert r.shape == (32, 2) and np.array_equal(r[known], reads[known]) and not r[~known].any()
    assert np.array_equal(st.reads(0, 32 * 128, 32 * 128, flip=True), r[::-1])
    w = torch.as_tensor(st.window(0, 32 * 128, 32 * 128))[None]
    pred = torch.rand(1, 32, 2, generator=torch.Generator().manual_seed(2))
    sc = st.scorer()
    sc.add(pred, w[..., 0].float(), vmask=w[..., 1], weight=torch.as_tensor(r)[None])
    for k in range(2):                                   # the weighted Pearson, by hand
        m, wt = known[:, k], reads[:, k].astype(np.float64)[known[:, k]]
        x, y = pred[0, :, k].numpy().astype(np.float64)[m], np.asarray(frac[:, k], dtype=np.float64)[m]
        mx, my = np.average(x, weights=wt), np.average(y, weights=wt)
        want = np.average((x - mx) * (y - my), weights=wt) / np.sqrt(
            np.average((x - mx) ** 2, weights=wt) * np.average((y - my) ** 2, weights=wt))
        assert abs(sc.value()[k] - want) < 1e-6
