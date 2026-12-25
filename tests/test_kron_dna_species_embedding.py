"""species_embedding.py: the windows' orientation and pooling on a tiny random encoder, and the held-out-clade
analysis on planted data. CPU, with the stand-in for the KronLSTM layer."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

import kron_core.blocks
from kron_core.testing import CausalMixer
from kron_dna import genome as G

spec = importlib.util.spec_from_file_location(
    "species_embedding", Path(__file__).parents[1] / "scripts" / "kron_dna" / "species_embedding.py")
se = importlib.util.module_from_spec(spec)
spec.loader.exec_module(se)


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)

    def make(seed=0):
        torch.manual_seed(seed)
        return G.KronGenome(G.KronGenomeConfig(d_model=32, n_heads=2, n_layers=1, ff_units=64, stem_channels=8,
                                               n_down=3, arch="v2")).eval()
    return make


def test_shapes_and_determinism(tiny):
    model, rng = tiny(), np.random.default_rng(0)
    codes = rng.integers(0, 4, (3, 512))
    v = se.embed_windows(model, codes, [256, 260, 263], half=2)
    assert v.shape == (3, 2, 32) and v.dtype == np.float32 and np.isfinite(v).all()
    assert np.array_equal(v, se.embed_windows(model, codes, [256, 260, 263], half=2))       # the same call again
    assert np.array_equal(v, se.embed_windows(tiny(), codes, [256, 260, 263], half=2))      # the same seed, a new model
    assert not np.allclose(v, se.embed_windows(tiny(1), codes, [256, 260, 263], half=2))    # another seed
    assert not np.allclose(v[0], v[1])                                                      # the sequence is read


def test_pooling_takes_the_cell_of_the_start_and_the_mean_around_it():
    h = torch.arange(2 * 10 * 1, dtype=torch.float32).reshape(2, 10, 1)
    p = se.pool(h, [4, 9], half=2)
    assert p.shape == (2, 2, 1)
    assert float(p[0, 0]) == 4 and float(p[0, 1]) == 4                 # cells 2..6
    assert float(p[1, 0]) == 19 and float(p[1, 1]) == pytest.approx((17 + 18 + 19 + 19 + 19) / 5)   # kept inside


def test_a_minus_strand_gene_is_read_as_its_own_strand(tiny):
    model, rng = tiny(), np.random.default_rng(1)
    gene = rng.integers(0, 4, 512).astype(np.uint8)                    # a window read 5' to 3', start at base 250
    bases = np.concatenate([rng.integers(0, 4, 100).astype(np.uint8), gene, se.reverse_complement(gene)])
    plus = se.oriented(bases, 100, 512, "+")
    minus = se.oriented(bases, 612, 512, "-")                          # the same gene laid on the other strand
    assert np.array_equal(plus, gene) and np.array_equal(minus, gene) and plus.dtype == np.int64
    assert se.tss_position(250, 512, "+") == 250
    assert se.tss_position(511 - 250, 512, "-") == 250                 # its plus-strand offset, turned round
    a = se.embed_windows(model, plus[None], [se.tss_position(250, 512, "+")], half=3)
    b = se.embed_windows(model, minus[None], [se.tss_position(261, 512, "-")], half=3)
    assert np.array_equal(a, b)
    unturned = np.asarray(bases[612:1124]).astype(np.int64)            # read without turning: another sequence
    assert not np.allclose(a, se.embed_windows(model, unturned[None], [261], half=3))
    n = np.array([0, 1, 4, 3], dtype=np.uint8)
    assert se.reverse_complement(n).tolist() == [0, 4, 2, 3]           # N stays N


def test_composition_counts_known_bases_alone():
    c = se.composition_of(np.array([0, 1, 2, 3, 4, 1, 1]))             # A C G T N C C
    assert c.shape == (17,) and c[0] == pytest.approx(4 / 6)
    assert c[1:].sum() == pytest.approx(1) and c[1 + 0 * 4 + 1] == pytest.approx(1 / 4)     # AC, of AC CG GT CC
    assert c[1 + 1 * 4 + 1] == pytest.approx(1 / 4)


def test_shards_cover_every_species_once():
    sp = [dict(genome=f"g{i}") for i in range(7)]
    parts = [se.shard_of(sp, f"{i}/3") for i in range(3)]
    assert sorted(s["genome"] for p in parts for s in p) == sorted(s["genome"] for s in sp)
    assert se.shard_of(sp, "0/1") == sp
    with pytest.raises(ValueError):
        se.shard_of(sp, "3/3")


def test_ranks_and_scores():
    assert se.ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [2.5, 0.0, 2.5, 1.0]
    assert se.spearman(np.array([1.0, 2, 3, 4]), np.array([1.0, 4, 9, 20])) == pytest.approx(1)
    assert se.spearman(np.array([1.0, 2, 3, 4]), np.array([4.0, 3, 2, 1])) == pytest.approx(-1)
    t = np.array([1.0, 2, 3])
    assert se.r_squared(t, t, np.full(3, 2.0)) == 1 and se.r_squared(np.full(3, 2.0), t, np.full(3, 2.0)) == 0


def test_the_operator_is_ridge_on_standardised_features():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(30, 50)), rng.normal(size=30)
    tr, te = np.arange(20), np.arange(20, 30)
    mu, sd = x[tr].mean(0), x[tr].std(0)
    a, b = (x[tr] - mu) / sd, (x[te] - mu) / sd
    for alpha, op in zip(se.ALPHAS, se.operators(x, tr, te)):
        lam = alpha * np.trace(a @ a.T) / 20
        w = np.linalg.solve(a.T @ a + lam * np.eye(50), a.T @ (y[tr] - y[tr].mean()))      # the primal solution
        assert np.allclose(y[tr].mean() + op @ (y[tr] - y[tr].mean()), y[tr].mean() + b @ w, atol=1e-8)


def planted(seed=0, clades=8, per=6, d=40, noise=0.1):
    """Species in clades: features hold a clade part and a direction that carries lifespan within clades too."""
    rng = np.random.default_rng(seed)
    clade = np.repeat(np.arange(clades), per)
    signal = rng.normal(size=clades * per)
    x = rng.normal(size=(clades, d))[clade] + noise * rng.normal(size=(clades * per, d))
    x[:, 0] += 3 * signal
    mass = rng.normal(size=clades * per) + clade
    life = 0.2 * mass + 0.3 * signal + 0.02 * rng.normal(size=clades * per)
    return x, np.array([f"c{c}" for c in clade]), life, mass


def test_whole_clades_are_held_out_and_a_planted_signal_is_found_and_lost_under_shuffling():
    x, clade, life, mass = planted()
    plan = se.plan_of(x, clade)
    assert len(plan) == 8
    for f in plan:
        assert set(clade[f["te"]]) == {f["clade"]} and f["clade"] not in set(clade[f["tr"]])
        assert len(f["te"]) + len(f["tr"]) == len(clade)
        for tr2, te2, _ in f["inner"]:
            assert not set(clade[te2]) & set(clade[tr2]) and f["clade"] not in set(clade[tr2]) | set(clade[te2])
    h = se.held_out(plan, life, mass, residual=True)
    s, r2 = se.scores(h)
    assert s > 0.7 and r2 > 0.3
    assert np.array_equal(h["pred"], se.held_out(plan, life, mass, residual=True)["pred"])  # nothing is drawn
    rho, size = se.within_clades(h, clade)
    assert len(rho) == 8 and size.tolist() == [6.0] * 8 and se.weighted(rho, size) > 0.7
    assert len(se.within_clades(h, clade, least=7)[0]) == 0 and se.weighted(np.array([]), np.array([])) == 0
    rng = np.random.default_rng(0)
    null = []
    for _ in range(20):
        p = se.shuffled_within(clade, rng)
        assert all(clade[p] == clade) and sorted(p) == list(range(len(p)))
        null.append(se.scores(se.held_out(plan, life[p], mass[p], residual=True))[0])
    assert max(null) < s - 0.2 and float(np.mean(null)) < s - 0.4      # the clades' own means stay: not zero
    # the residual's line is fitted on the training clades: a held-out clade's labels never reach its prediction
    life2 = life.copy()
    life2[clade == "c3"] += 5
    h2 = se.held_out(plan, life2, mass, residual=True)
    assert np.allclose(h2["pred"][clade == "c3"], h["pred"][clade == "c3"])


def test_draws_shares_and_the_full_analysis_on_planted_data():
    x, clade, life, mass = planted(1)
    idx = se.clade_draws(clade, 5, 0)
    assert all(len(i) % 6 == 0 for i in idx) and not np.array_equal(idx[0], idx[1])
    nb = se.neighbours(x, clade, idx, clade)
    assert nb["agreement"] == 1 and nb["chance"] == pytest.approx(5 / 47) and nb["n"] == 48
    species = [dict(genome=f"g{i}", order=clade[i], family=f"{clade[i]}{i % 2}", max_longevity_years=10 ** life[i],
                    adult_weight_g=10 ** mass[i]) for i in range(len(clade))]
    rng = np.random.default_rng(2)
    sets = {"trained encoder, x": x, "random encoder, x": rng.normal(size=x.shape)}
    kind = {"trained encoder, x": "encoder", "random encoder, x": "baseline"}
    res = se.analyse_sets(sets, kind, species, draws=50, shuffles=20, seed=0)
    o = res["schemes"]["order"]["trained encoder, x"]["residual"]
    assert o["spearman"] > 0.7 and o["spearman_interval"][0] <= o["spearman"] <= o["spearman_interval"][1]
    assert set(o["minus"]) == {"random encoder, x", "body mass alone"} and o["beats_every_baseline"]
    assert o["shuffled_within_clades"]["p_spearman"] == pytest.approx(1 / 21)
    assert o["within"] > 0.7 and o["within_clades"] == 8 and abs(o["within_shuffled"]["mean"]) < 0.2
    assert o["within_shuffled"]["p"] == pytest.approx(1 / 21)
    assert "minus" not in res["schemes"]["order"]["random encoder, x"]["residual"]
    assert res["clades"]["family"]["n"] == 16 and "| trained encoder, x |" in se.table(res)
    # per-gene shares sum to one, and the gene that carries the signal has the largest
    per_gene = np.repeat(x[:, None], 5, 1) + 0.0
    per_gene[:, :, 0] -= (x[:, 0] - x[:, 0].mean())[:, None]           # the signal's dimension flattened ...
    per_gene[:, 2, 0] += 5 * (x[:, 0] - x[:, 0].mean())                # ... and put into gene 2 alone
    plan = se.plan_of(per_gene.mean(1), clade)
    h = se.held_out(plan, life, mass, residual=True)
    share = se.gene_shares(per_gene, plan, h, life, mass, residual=True)
    assert share.sum() == pytest.approx(1) and int(np.argmax(share)) == 2
