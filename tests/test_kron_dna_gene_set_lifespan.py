"""gene_set_lifespan.py: the gene lists' parsing, the panel's pool, the per-gene distances with missing species, the
three statistics on planted data, the matched draws, and the commands end to end on a tiny panel. CPU."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "kron_dna"))
spec = importlib.util.spec_from_file_location(
    "gene_set_lifespan", Path(__file__).parents[1] / "scripts" / "kron_dna" / "gene_set_lifespan.py")
gs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gs)


def test_wood_rows_give_symbol_and_gene_id():
    page = """<table><tr><th>Gene</th><th>Activity</th><th>Chr</th><th>Acc</th></tr>
    <tr><td><i><a href="https://www.genecards.org/card/UNG">UNG</a></i></td><td>U</td>
    <td><a href="https://www.ncbi.nlm.nih.gov/genome/gdv/browser/gene/?id=7374">12q24</a></td>
    <td><a href="https://www.ncbi.nlm.nih.gov/nuccore/NM_080911">NM_080911</a></td></tr>
    <tr><td colspan="4"><b>Base excision repair</b></td></tr>
    <tr><td>NTHL1&nbsp;(NTH1)</td><td>x</td><td>16p13</td><td>NM_002528</td></tr></table>"""
    assert gs.wood_genes(page) == [("UNG", 7374), ("NTHL1", None)]


def test_strata_and_the_pool_takes_embedded_genes_first():
    assert gs.stratum_of(np.array([10, 9, 7, 6]), 10).tolist() == [0, 1, 1, 2]
    strata = {g: 0 for g in range(10)} | {g: 1 for g in range(10, 14)}
    pool = gs.choose_pool(list(range(14)), strata, {0: 4, 1: 2, 2: 0}, first={7, 8}, seed=0)
    assert {7, 8} <= set(pool) and sum(strata[g] == 0 for g in pool) == 4 and sum(strata[g] == 1 for g in pool) == 2
    assert pool == gs.choose_pool(list(range(14)), strata, {0: 4, 1: 2, 2: 0}, first={7, 8}, seed=0)
    assert len(gs.choose_pool(list(range(14)), strata, {0: 1, 1: 0, 2: 0}, first={7, 8}, seed=0)) == 2


def test_distances_standardise_over_the_species_that_have_the_gene():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 2, 5)).astype(np.float32)
    x[2, 1] = np.nan
    d = gs.gene_distances(x)
    a, b = np.triu_indices(6, 1)
    assert d.shape == (2, 15) and np.isnan(d[1][(a == 2) | (b == 2)]).all() and not np.isnan(d[0]).any()
    have = [0, 1, 3, 4, 5]
    z = (x[have, 1] - x[have, 1].mean(0)) / x[have, 1].std(0)
    want = np.sqrt(((z[0] - z[1]) ** 2).sum() / 5)
    assert abs(d[1][(a == 0) & (b == 1)][0] - want) < 1e-5


def planted(seed=0, n_clades=4, per=8, genes=6, d=12):
    """Species in clades with a clade offset; gene 0's vector follows the target inside the clade, the others not."""
    rng = np.random.default_rng(seed)
    clades = np.repeat([f"c{i}" for i in range(n_clades)], per)
    t = rng.normal(size=len(clades))
    x = rng.normal(size=(len(clades), genes, d)) + rng.normal(size=(n_clades, 1, d)).repeat(per, 0) * 2
    x[:, 0] += 3 * t[:, None] * rng.normal(size=d)
    return clades, t, x


def test_the_mantel_statistic_finds_a_planted_gene_and_not_the_others():
    clades, t, x = planted()
    x[3, 0] = np.nan
    present = ~np.isnan(x[:, :, 0]).T
    dist = gs.gene_distances(x.astype(np.float32))[None]
    perms = gs.permutations(clades, 200, 0)
    assert (perms[0] == np.arange(len(clades))).all()
    assert all((clades[p] == clades).all() for p in perms)
    s = gs.mantel_within(dist, present, t[perms], clades)
    assert s.shape == (1, 6, 201)
    p = (1 + (s[0, :, 1:] >= s[0, :, :1]).sum(-1)) / 201
    assert s[0, 0, 0] > 0.3 and p[0] < 0.02 and (p[1:] > 0.02).all() and abs(s[0, 1:, 1:].mean()) < 0.03
    # by hand for one clade of gene 1
    a, b = np.triu_indices(len(clades), 1)
    cols = (clades[a] == "c1") & (clades[b] == "c1")
    one = gs.mantel_within(dist[:, 1:2, :], present[1:2], t[perms[:1]], np.where(clades == "c1", "c1", np.arange(32).astype(str)))
    from species_embedding import spearman
    assert abs(one[0, 0, 0] - spearman(dist[0, 1, cols], np.abs(t[a[cols]] - t[b[cols]]))) < 1e-5


def test_the_contrast_finds_long_lived_species_that_sit_together():
    rng = np.random.default_rng(1)
    order = np.repeat(["a", "b", "c"], 8)
    long = np.zeros(24, dtype=bool)
    long[[0, 1, 2, 8, 9, 10]] = True
    x = rng.normal(size=(24, 3, 10))
    x[long, 0] += 4.0                                   # gene 0: one shift shared by every long-lived species
    x[np.flatnonzero(long)[:3], 1] += 4.0               # gene 1: the long-lived of order a alone sit together
    dist = gs.gene_distances(x.astype(np.float32))[None]
    present = np.ones((3, 24), dtype=bool)
    a, b = np.triu_indices(24, 1)
    pres = np.ones((3, len(a)), dtype=np.float32)
    perms = gs.permutations(order, 300, 0)
    within, between = gs.within_groups(order, long), gs.between_groups(order, long)
    assert len(within) == 2 and len(between) == 1 and between[0][1] == 9.0
    s2 = gs.contrast(np.nan_to_num(dist), pres, long[perms], within, 24)
    s3 = gs.contrast(np.nan_to_num(dist), pres, long[perms], between, 24)
    p2 = (1 + (s2[0, :, 1:] >= s2[0, :, :1]).sum(-1)) / 301
    p3 = (1 + (s3[0, :, 1:] >= s3[0, :, :1]).sum(-1)) / 301
    assert p2[0] < 0.02 and p2[1] < 0.05 and p2[2] > 0.02 and p3[0] < 0.02 and p3[1] > 0.05 and p3[2] > 0.02
    # by hand, gene 2, order a
    cols = within[0][0]
    la, lb = long[a[cols]], long[b[cols]]
    d = dist[0, 2, cols]
    want = (d[la ^ lb].mean() - d[la & lb].mean()) / d.mean()
    assert abs(gs.contrast(np.nan_to_num(dist), pres, long[perms[:1]], within[:1], 24)[0, 2, 0] - want) < 1e-5
    out = gs.statistics(dist, present, dict(order=order, family=order, resid=rng.normal(size=24),
                                             life=rng.normal(size=24), long_q=long, long_t=long),
                        dict(order=perms[:5], family=perms[:5]))
    assert set(out) == {"S1 order resid", "S1 order life", "S1 family resid", "S1 family life", "S2 top quarter",
                        "S2 textbook", "S3 top quarter", "S3 textbook"}
    assert all(v.shape == (1, 3, 5) for v in out.values())


def test_draws_are_matched_on_strata_and_p_values():
    stratum = np.array([0] * 20 + [1] * 10 + [2] * 5)
    members, pool = np.array([0, 1, 2, 20, 30]), np.arange(3, 35)[~np.isin(np.arange(3, 35), [20, 30])]
    picks = gs.matched_draws(members, pool, stratum, 50, 0)
    assert picks.shape == (50, 5) and np.isin(picks, pool).all()
    assert all(sorted(stratum[p].tolist()) == [0, 0, 0, 1, 2] and len(set(p.tolist())) == 5 for p in picks)
    assert gs.empirical_p(3.0, np.array([1.0, 2.0, 3.0, np.nan])) == 0.5
    assert np.allclose(gs.bh(np.array([0.01, 0.04, 0.03, 0.5])), [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])
    d = np.array([[[1.0, 2.0], [3.0, np.nan]]])
    assert np.allclose(gs.set_distance(d, np.array([0, 1])), [[2.0, 2.0]])


def write_tsv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def test_the_commands_end_to_end_on_a_tiny_panel(tmp_path):
    rng = np.random.default_rng(0)
    orders = np.repeat(["A", "B", "C", "D"], 6)
    sp = [dict(genome=f"g{i}", latin=f"Genus species{i}", order=o, family=f"{o}{i % 2}",
               max_longevity_years=f"{10 ** rng.normal(1, 0.3):.3f}", adult_weight_g=f"{10 ** rng.normal(3, 1):.1f}")
          for i, o in enumerate(orders)]
    write_tsv(tmp_path / "species.tsv", sp)
    n_genes, window, grid = 40, 1024, 64
    listed = [dict(human_gene_id=g, symbol=f"S{g}", wood_repair=int(g < 8), genage_human=int(8 <= g < 14),
                   genage_mouse_pro=0, opengenes_extend=0, genage_mouse_any=0, opengenes_any=int(g == 39))
              for g in list(range(14)) + [39]]
    write_tsv(tmp_path / "sets.tsv", listed)
    rows = []
    for s in sp:
        for g in range(n_genes):
            centred = not (g == 3 and s["genome"] == "g5") and not (g == 20 and s["genome"] in ("g1", "g2"))
            few = g == 30 and s["genome"] not in ("g0", "g1")
            if few:
                continue
            start = 1000 * g
            rows.append(dict(human_gene_id=g, human_symbol=f"S{g}", human_chrom="1", genome=s["genome"], gene_id=g,
                             strand="+", tss=start + (window // 2 if centred else 5), window_ok=True,
                             window_start=start, global_start=start))
    pl.DataFrame(rows).write_parquet(tmp_path / "orth.parquet")
    (tmp_path / "orth.json").write_text(json.dumps(dict(window=window, grid=grid)))
    old_genes = [14, 15, 16]
    pl.DataFrame([dict(genome=s["genome"], human_gene_id=g, strand="+", global_start=1000 * g, tss_offset=window // 2)
                  for s in sp for g in old_genes]).write_parquet(tmp_path / "old.parquet")
    panel = tmp_path / "panel.parquet"
    gs.panel(panel, orthologs=tmp_path / "orth.parquet", species=tmp_path / "species.tsv",
             sets=tmp_path / "sets.tsv", have=tmp_path / "old.parquet", presence=0.9, pool_factor=1.5, seed=0)
    summary = json.loads(panel.with_suffix(".json").read_text())
    genes = list(csv.DictReader(open(panel.with_suffix(".genes.tsv")), delimiter="\t"))
    ids = [int(g["human_gene_id"]) for g in genes]
    assert summary["set_genes"] == 14 and summary["reused_genes"] == 3 and 30 not in ids and 39 not in ids
    assert summary["funnel"]["DNA repair"]["kept"] == 8 and summary["funnel"]["DNA repair"]["kept_in_every_species"] == 7
    assert {14, 15, 16} <= set(ids) and summary["pool_genes"] == sum(g["pool"] == "1" for g in genes) >= 20
    new = pl.read_parquet(tmp_path / "panel-new.parquet")
    assert not set(new["human_gene_id"].to_list()) & set(old_genes)
    assert summary["windows_to_embed"] == new.height == summary["windows"] - 3 * len(sp)
    _, _, present = gs.read_gene_panel(panel)
    assert not present[ids.index(3), 5] and present.sum() == summary["windows"]
    # vectors: the earlier folder holds the reused genes, the new one each species' own list
    for label, d in (("trained", 8), ("random", 8), ("composition", 17)):
        for which, table in (("old", pl.read_parquet(tmp_path / "old.parquet")), ("new", new)):
            (tmp_path / f"{label}-{which}").mkdir()
            for s in sp:
                mine = sorted(table.filter(pl.col("genome") == s["genome"])["human_gene_id"].to_list())
                np.savez(tmp_path / f"{label}-{which}" / f"{s['genome']}.npz",
                         vec=rng.normal(size=(len(mine), 2, d)).astype(np.float32), genes=np.array(mine))
    spec = {k: f"{tmp_path}/{k}-old,{tmp_path}/{k}-new" for k in ("trained", "random", "composition")}
    gs.distances(tmp_path / "dist.npz", panel=panel, pairs=tmp_path / "pairs.parquet", **spec)
    pairs = pl.read_parquet(tmp_path / "pairs.parquet")
    n_pairs = sum(int(p.sum()) * (int(p.sum()) - 1) // 2 for p in present)
    assert pairs.height == n_pairs and pairs.null_count().sum_horizontal().item() == 0
    assert len(list(csv.DictReader(open(tmp_path / "pairs.species.tsv"), delimiter="\t"))) == len(sp)
    gs.analyse(tmp_path / "analysis.json", panel=panel, distances=tmp_path / "dist.npz", shuffles=20, draws=10, seed=0)
    res = json.loads((tmp_path / "analysis.json").read_text())
    e = res["sets"]["DNA repair"]["mean_per_gene"]["S1 order resid"][gs.PRIMARY_FEATURE]
    assert res["sets"]["DNA repair"]["genes"] == 8 and e["draws"] == 10 and 0 < e["p"] <= 1
    assert "skipped" in res["sets"]["GenAge mouse pro-longevity"]
    assert len(res["per_gene"]["S1 order resid"]) == 14
    per_gene = pl.read_parquet(tmp_path / "analysis.genes.parquet")
    assert per_gene.height == len(genes) and f"S2 top quarter | {gs.PRIMARY_FEATURE} | p" in per_gene.columns
    assert "| S1 order resid |" in (tmp_path / "analysis.md").read_text()
    for whole, n in ((False, 8), (True, 7)):
        gs.predict(tmp_path / "predict.json", panel=panel, shuffles=5, draws=3, seed=0, whole=whole,
                   concatenate=False, only="", **spec)
        pr = json.loads((tmp_path / "predict.json").read_text())
        e = pr["sets"]["DNA repair"][f"order | resid | {gs.PRIMARY_FEATURE}"]["within"]
        assert pr["sets"]["DNA repair"]["genes"] == n and e["random_genes"]["draws"] == 3
        assert "minus random encoder, mean over 4 kb" in e and "| order | residual" in (
            tmp_path / "predict.md").read_text()
    x = np.arange(24, dtype=np.float32).reshape(4, 2, 3) ** 2
    x[1, 0] = np.nan
    z = gs.standardised(x)
    assert np.isnan(z[1, 0]).all() and np.allclose(np.nanmean(z, 0), 0, atol=1e-5) and np.allclose(np.nanstd(z, 0), 1)
    gs.predict(tmp_path / "concat.json", panel=panel, shuffles=3, draws=2, seed=0, whole=True, concatenate=True,
               only="DNA repair", **spec)
    assert list(json.loads((tmp_path / "concat.json").read_text())["sets"]) == ["DNA repair"]
    # another target: lifespan through the targets table gives the default path's numbers; a trait that two
    # species lack is predicted among the others; body mass has no residual
    gs.predict(tmp_path / "plain.json", panel=panel, shuffles=4, draws=2, seed=0, whole=False, concatenate=False,
               only="DNA repair", predictions=tmp_path / "plain.parquet", **spec)
    anage = [dict(Genus="Genus", Species=f"species{i}", **{c: "" for c, _, _ in gs.TRAITS.values()},
                  **{"Body mass (g)": "50"}) for i in range(len(sp))]
    for i, a in enumerate(anage):
        a["Adult weight (g)"] = sp[i]["adult_weight_g"]
        a["Litter/Clutch size"] = "" if i in (0, 7) else f"{1 + i % 5}"
        a["Metabolic rate (W)"] = "0" if i == 3 else "2.5"
        a["Temperature (K)"] = "310.5"
    write_tsv(tmp_path / "anage.txt", anage)
    gs.traits(tmp_path / "traits.tsv", anage=tmp_path / "anage.txt", species=panel.with_suffix(".species.tsv"))
    note = json.loads((tmp_path / "traits.json").read_text())
    assert note["traits"]["litter size"]["species"] == len(sp) - 2 and note["traits"]["gestation"]["species"] == 0
    assert note["traits"]["metabolic rate per gram"]["species"] == len(sp) - 1 and not note["not_in_anage"]
    rows = list(csv.DictReader(open(tmp_path / "traits.tsv"), delimiter="\t"))
    assert abs(float(rows[1]["metabolic rate per gram"]) - np.log10(2.5 / 50)) < 1e-5
    assert rows[1]["body temperature"] == "310.500000" and not note["mass_differs_from_species_table"]
    common = dict(panel=panel, shuffles=4, draws=2, seed=0, whole=False, concatenate=False, only="DNA repair",
                  target_table=tmp_path / "traits.tsv", **spec)
    gs.predict(tmp_path / "life.json", target=gs.LIFESPAN, **common)
    a, b = (json.loads((tmp_path / f).read_text())["sets"] for f in ("plain.json", "life.json"))
    for key in a["DNA repair"]:
        if key != "genes":
            for score in ("within", "spearman", "r2"):
                assert abs(a["DNA repair"][key][score]["value"] - b["DNA repair"][key][score]["value"]) < 1e-5
    gs.predict(tmp_path / "litter.json", target="litter size", predictions=tmp_path / "litter.parquet", **common)
    lit = json.loads((tmp_path / "litter.json").read_text())
    assert lit["species"] == len(sp) - 2 and lit["target"] == "litter size" and lit["forms"] == ["resid", "life"]
    assert lit["scored_clades"]["order"] == {"A": 5, "B": 5, "C": 6, "D": 6}
    rows = pl.read_parquet(tmp_path / "litter.parquet")
    feats = 5
    assert rows.height == (len(sp) - 2) * 2 * 2 * feats and set(rows["genome"].to_list()) == {
        s["genome"] for i, s in enumerate(sp) if i not in (0, 7)}
    one = rows.filter((pl.col("form") == "life") & (pl.col("held_out") == "order")
                      & (pl.col("features") == gs.PRIMARY_FEATURE) & (pl.col("genome") == "g2"))
    assert abs(one["truth"].item() - np.log10(3)) < 1e-5 and "litter size, over the species" in (
        tmp_path / "litter.md").read_text()
    gs.predict(tmp_path / "mass.json", target="adult body mass", residual=False, **common)
    mass = json.loads((tmp_path / "mass.json").read_text())
    assert mass["forms"] == ["life"] and not any(" | resid | " in k for k in mass["sets"]["DNA repair"])
    assert pl.read_parquet(tmp_path / "plain.parquet").height == len(sp) * 2 * 2 * feats


def test_the_life_history_table_corrects_over_its_cells(tmp_path):
    rng = np.random.default_rng(1)
    feats = [gs.PRIMARY_FEATURE, "trained encoder, centre cell", gs.UNTRAINED, gs.COMPOSITION]

    def entry(value, family):
        null = rng.normal(0, 0.05, 200)
        e = dict(value=value, label_shuffle=gs.summary(value, rng.normal(0, 0.05, 50)))
        if not family:
            e.update(random_genes=gs.summary(value, null), random_gene_values=null.tolist())
            e.update({f"minus {o}": gs.summary(value, null) for o in (gs.UNTRAINED, gs.COMPOSITION)})
        return dict(within=e)

    (tmp_path / "runs").mkdir()
    for k, name in enumerate([gs.LIFESPAN, *gs.TRAITS]):
        forms = ["life"] if name in gs.NO_RESIDUAL else ["resid", "life"]
        sets = {s: dict(genes=9, **{f"{scheme} | {form} | {f}": entry(
            0.9 if (name == "gestation" and f.startswith("trained")) else 0.0, scheme == "family")
            for scheme in ("order", "family") for form in forms for f in feats}) for s in gs.PRIMARY_SETS}
        (tmp_path / "runs" / f"{k}.json").write_text(json.dumps(dict(
            target=name, forms=forms, species=30 - k, sets=sets,
            scored_clades=dict(order={"A": 6}, family={"A1": 5}))))
    table = [dict(genome=f"g{i}", latin=f"L {i}", **{gs.LIFESPAN: f"{i}"}, **{
        t: ("" if (t == "gestation" and i < 3) else f"{(i * (j + 2)) % 11 + i}") for j, t in enumerate(gs.TRAITS)})
        for i in range(12)]
    write_tsv(tmp_path / "traits.tsv", table)
    gs.life_history(tmp_path / "lh.json", runs=tmp_path / "runs", target_table=tmp_path / "traits.tsv", alpha=0.05)
    res = json.loads((tmp_path / "lh.json").read_text())
    assert res["cells_tested"] == 63 and len(res["lifespan_check"]) == 6
    hit = [c for c in res["cells"] if c["trait"] == "gestation"]
    assert len(hit) == 6 and all(abs(c["p"] - 1 / 201) < 1e-9 and c["share_at_or_above"] == 0 for c in hit)
    assert not any(c["survives"] for c in res["cells"])                # six cells at the floor: q = 63/201/6 > 0.05
    assert all(c["survives_normal"] and not c["signal"] for c in hit) and res["survive_normal"] == 6
    k = res["trait_correlations"]
    i, j = k["names"].index("gestation"), k["names"].index(gs.LIFESPAN)
    assert k["n"][i][j] == 9 and k["n"][j][j] == 12 and abs(k["rho"][j][j] - 1) < 1e-9
    assert "| gestation | 2" in (tmp_path / "lh.md").read_text()
    assert abs(gs.normal_p(0.0, np.array([-1.0, 1.0])) - 0.5) < 1e-9
