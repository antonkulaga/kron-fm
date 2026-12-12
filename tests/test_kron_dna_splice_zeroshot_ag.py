"""The parts of the AlphaGenome splice scorer that need no AlphaGenome, and the shared average precision."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl


def load(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_alphagenome_values_land_on_the_targets_bases_and_n_fills_beyond_a_contig():
    AG = load("splice_zeroshot_ag")
    contigs = pl.DataFrame(dict(chrom=["c", "c"], start=[10, 40], end=[30, 50], offset=[0, 20]))
    bases = (np.arange(30) % 4).astype(np.uint8)
    got = AG.codes(contigs, bases, "c", -5, 55)
    assert got.shape == (60,) and (got[:15] == 4).all() and (got[35:45] == 4).all() and (got[55:] == 4).all()
    assert got[15:35].tolist() == bases[:20].tolist() and got[45:55].tolist() == bases[20:30].tolist()
    assert (AG.codes(contigs, bases, "other", 0, 8) == 4).all()
    lo = (AG.CTX - AG.WIN) // 2
    v = np.zeros((AG.CTX, 6), dtype=np.float32)
    cols = [5, 2, 0, 3]
    for c, d in zip(cols, AG.SPLICE_SHIFT):               # a site at target base 100 of the window, in every channel
        v[lo + 100 + d, c] = 0.9
    t = AG.to_targets(v, cols, lo)
    assert t.shape == (AG.WIN, 4) and t.dtype == np.float16 and np.isfinite(t).all()
    assert (t.argmax(0) == 100).all() and (t[100] > 2).all() and (np.delete(t, 100, 0) < -10).all()


def test_average_precision_is_the_same_for_logits_and_probabilities():
    SZ = load("splice_zeroshot")
    rng = np.random.default_rng(0)
    lab = (rng.random((3, 8192, 4)) < 0.01)
    logit = (rng.normal(0, 1, lab.shape) + 4 * lab).astype(np.float32)
    a = SZ.ap_of(logit, lab, 20, np.random.default_rng(1))
    b = SZ.ap_of((1 / (1 + np.exp(-logit.astype(np.float64)))), lab, 20, np.random.default_rng(1))
    assert a["n_windows"] == 3 and list(a["ap"]) == SZ.XB.SPLICE_IDS and 0.3 < a["ap_mean"] < 1
    assert np.allclose(list(a["ap"].values()), list(b["ap"].values()), atol=1e-6)
    assert a["ap_mean_ci"][0] <= a["ap_mean"] <= a["ap_mean_ci"][1]
    assert SZ.ap_of(lab.astype(np.float32), lab, 5, np.random.default_rng(0))["ap_mean"] == 1.0
