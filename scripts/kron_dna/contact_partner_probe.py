"""Does the trunk's representation of a window say anything about a partner megabases away?

    uv run python scripts/kron_dna/contact_partner_probe.py CKPT CONTIGS BASES STORES.txt OUT.json [opts]

The screen that decides whether a cross-window contact head is worth building, run on a **frozen** trunk's
pooled cell states so it costs an afternoon rather than a run.

**The obvious form of this test does not work**, and an earlier draft of the plan proposed it anyway (astra,
651962000): a linear probe on the two cells' states *concatenated* computes `w_a·x_a + w_b·x_b` and can
represent no interaction between them, while a contact between two places **is** an interaction. A null
result from it would have said nothing, and the plan had given it the power to stop the work.

So three things are fitted on the same training pairs and scored on the same held-out pairs:

* **additive** -- each cell's state on its own, plus the separation. What one end predicts without the other.
* **interaction** -- the additive features plus the symmetric products of the two reduced states, the form
  the contact head itself uses (`left * ahead(right) + ahead(left) * right`). This is what can carry a
  partner effect at all.
* **partner shuffle** -- the interaction model scored on pairs whose partner has been replaced by another
  cell **at the same separation**. The null: whatever a model can score by knowing distance and one end, it
  scores here too.

Only the interaction model beating both the additive one and the shuffle is evidence that the representation
carries the partner. Everything is reported **banded by separation, with past 1 Mb on its own**, since a
paired sampler also sees pairs inside the ordinary context where the single-window path already works.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch


def reduce_to(states: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The mean and the top ``k`` principal directions of the cell states, fitted on training cells only.
    The full state is too wide for the symmetric products, which grow as the square."""
    mean = states.mean(0)
    centred = states - mean
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return mean, vt[:k].T


def symmetric_products(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The upper triangle of ``u v^T + v u^T`` for each row, flattened: the features a contact head's
    `left * right` form has, and the ones an additive probe cannot represent. Symmetric by construction, so
    a pair reads the same from either end."""
    n, k = u.shape
    out = np.empty((n, k * (k + 1) // 2), dtype=np.float64)
    at = 0
    for i in range(k):
        for j in range(i, k):
            out[:, at] = u[:, i] * v[:, j] + (u[:, j] * v[:, i] if i != j else 0.0)
            at += 1
    return out


def distance_features(sep: np.ndarray, bands: int, reach: int) -> np.ndarray:
    """One-hot of the separation's band, so every model may use distance freely and none can win on it."""
    which = np.clip((np.asarray(sep, dtype=np.float64) / max(reach, 1) * bands).astype(int), 0, bands - 1)
    out = np.zeros((len(which), bands))
    out[np.arange(len(which)), which] = 1.0
    return out


def ridge(x: np.ndarray, y: np.ndarray, penalty: float = 1.0) -> np.ndarray:
    """Least squares with a ridge penalty, the intercept left unpenalised."""
    x1 = np.concatenate([x, np.ones((len(x), 1))], 1)
    a = x1.T @ x1
    a[np.diag_indices_from(a)] += penalty
    a[-1, -1] -= penalty
    return np.linalg.solve(a, x1.T @ y)


def apply_ridge(w: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.concatenate([x, np.ones((len(x), 1))], 1) @ w


def ranking_at_separation(pred: np.ndarray, target: np.ndarray, sep: np.ndarray, draws: int = 200,
                          seed: int = 0) -> float:
    """The share of sampled pairs of rows **at the same separation** that the prediction orders as the target
    does, a tie counting a half; NaN when no two rows at one separation differ. Distance cannot win it."""
    rng = np.random.default_rng(seed)
    hit = n = 0.0
    order = np.argsort(sep, kind="stable")
    sep_sorted = sep[order]
    bounds = np.searchsorted(sep_sorted, np.unique(sep_sorted), side="left").tolist() + [len(sep)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        rows = order[a:b]
        if len(rows) < 2:
            continue
        i = rng.integers(0, len(rows), size=draws)
        j = rng.integers(0, len(rows), size=draws)
        ti, tj = target[rows[i]], target[rows[j]]
        pi, pj = pred[rows[i]], pred[rows[j]]
        ok = ti != tj
        if not ok.any():
            continue
        hit += float((np.where(ok, (np.sign(pi - pj) == np.sign(ti - tj)) + 0.5 * (pi == pj), 0.0)).sum())
        n += float(ok.sum())
    return hit / n if n else float("nan")


def discrimination(pred_true: np.ndarray, pred_decoy: np.ndarray, y_true: np.ndarray, y_decoy: np.ndarray
                   ) -> tuple[float, int]:
    """Can one end **pick** its partner, rather than score a partner it is handed (astra, 652005145)?

    Each row is one cell A with its true partner B and a decoy B' **at the same separation**, taken from
    another window pair. The model scores both; the question is whether it puts first the one that really
    contacts A more. A tie in the model counts a half, and a row whose two measured contacts are equal is
    not counted. 0.5 is chance.

    This is harder than the ranking across pairs, which compares two different A cells: here A is fixed, so
    nothing about A's own propensity to contact can help.
    """
    ok = y_true != y_decoy
    if not ok.any():
        return float("nan"), 0
    right = np.sign(pred_true - pred_decoy)[ok] == np.sign(y_true - y_decoy)[ok]
    tie = (pred_true == pred_decoy)[ok]
    return float((right + 0.5 * tie).mean()), int(ok.sum())


def by_window_pair(values: np.ndarray, group: np.ndarray, draws: int = 2000, seed: int = 0
                   ) -> tuple[float, float, float]:
    """The mean of ``values`` with a bootstrap **over window pairs, not cell pairs** (astra, 652005145): the
    cell pairs of one window pair share both their windows and every cell in them, so resampling them as if
    they were independent would make any interval far too narrow."""
    groups = np.unique(group)
    rng = np.random.default_rng(seed)
    per = {g: values[group == g] for g in groups}
    out = []
    for _ in range(draws):
        pick = rng.choice(groups, size=len(groups), replace=True)
        got = np.concatenate([per[g] for g in pick])
        got = got[~np.isnan(got)]
        if got.size:
            out.append(float(got.mean()))
    whole = values[~np.isnan(values)]
    return (float(whole.mean()) if whole.size else float("nan"),
            float(np.quantile(out, 0.025)) if out else float("nan"),
            float(np.quantile(out, 0.975)) if out else float("nan"))


def shuffled_partner(sep: np.ndarray, seed: int = 0) -> np.ndarray:
    """For each row, the index of another row **at the same separation**, drawn at random; a separation with
    one row keeps its own. The null that holds distance fixed while destroying the partner."""
    rng = np.random.default_rng(seed)
    out = np.arange(len(sep))
    for s in np.unique(sep):
        rows = np.flatnonzero(sep == s)
        if len(rows) > 1:
            out[rows] = rows[rng.integers(0, len(rows), size=len(rows))]
    return out


def main(argv: list[str]) -> None:
    ckpt, contigs_path, bases_path = Path(argv[0]), Path(argv[1]), Path(argv[2])
    stores_file, out_json = Path(argv[3]), Path(argv[4])
    o = dict(a.split("=", 1) for a in argv[5:] if "=" in a)
    take = int(o.get("take", 1 << 20))
    train_chroms = o.get("train_chroms", "chr1,chr2,chr3").split(",")
    held_chroms = o.get("chroms", "chr8,chr9").split(",")
    n_pairs, n_held = int(o.get("pairs", 300)), int(o.get("held_pairs", 120))
    k, penalty, seed = int(o.get("k", 24)), float(o.get("penalty", 10.0)), int(o.get("seed", 0))
    track = int(o.get("track", 0))

    here = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(here / "src"))
    sys.path.insert(0, str(here / "scripts" / "kron_dna"))
    from kron_dna import genome as G                                             # noqa: E402
    from kron_dna.contacts import ContactStores, pool_cells                      # noqa: E402
    import contact_null as CN                                                    # noqa: E402

    contigs = pl.read_parquet(contigs_path)
    bases = np.memmap(bases_path, dtype=np.uint8, mode="r")
    stores = ContactStores([Path(l.strip()) for l in open(stores_file) if l.strip()], contigs)
    state = torch.load(ckpt, map_location="cpu")
    model = G.KronGenome(G.KronGenomeConfig(**state["config"]))
    model.load_state_dict(state["model"])
    device = torch.device(o.get("device", "cuda"))
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    unit = 2 ** model.config.n_down
    print(f"{len(stores.names)} maps, {stores.cell:,}-base cells, reach "
          f"{stores.cell * (stores.diagonals - 1):,} bases; scoring map {stores.names[track]}")

    def states_at(at: int) -> np.ndarray | None:
        got = stores.window(at, take, unit)
        if got is None:
            return None
        codes = np.asarray(bases[at:at + take], dtype=np.int64)
        if codes.size != take:
            return None
        seq = torch.from_numpy(codes[None, :]).to(device)
        seg = torch.zeros((1, take // unit), dtype=torch.long, device=device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, core, _ = model(seq, seg)
            c = torch.from_numpy(got[0].astype(np.int64))[None, :].to(core.device)
            pooled = pool_cells(core.float(), c, int(got[1].shape[0]))
        return pooled[0].float().cpu().numpy()

    def rows_for(chroms: list[str], count: int, rseed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                    np.ndarray]:
        """Per cell pair of sampled window pairs: the two cells' states, the separation in cells, the target."""
        rng = np.random.default_rng(rseed)
        firsts = CN.windows_on(contigs, chroms, take, count, rseed)
        xa, xb, sep, y, pair_id = [], [], [], [], []
        cache: dict = {}
        for a in firsts:
            # the partner at a separation the store can label, drawn uniformly over its whole range
            step = int(rng.integers(1, stores.diagonals)) * stores.cell
            b = a + step
            sa = cache.get(a) or states_at(a)
            sb = states_at(b)
            if sa is None or sb is None:
                continue
            cache[a] = sa
            got = stores.pair(a, b, take, unit)
            if got is None:
                continue
            target, separation = got[2][:, :, track], got[3]
            if min(target.shape[0], target.shape[1], sa.shape[0], sb.shape[0]) == 0:
                continue
            n_a, n_b = min(target.shape[0], sa.shape[0]), min(target.shape[1], sb.shape[0])
            i, j = np.indices((n_a, n_b))
            ok = ~np.isnan(target[:n_a, :n_b])
            if not ok.any():
                continue
            ii, jj = i[ok], j[ok]
            xa.append(sa[ii])
            xb.append(sb[jj])
            # the store's own separation, never recomputed from the window offsets: that is right only when
            # they differ by a whole number of cells, which this sampler happens to arrange and need not
            sep.append(separation[:n_a, :n_b][ok])
            y.append(np.log1p(np.clip(target[:n_a, :n_b][ok].astype(np.float64), 0.0, None)))
            pair_id.append(np.full(int(ok.sum()), len(pair_id), dtype=np.int64))
        if not xa:
            raise SystemExit("no labelled cell pair at all: check the stores' reach against the separations drawn")
        return (np.concatenate(xa), np.concatenate(xb), np.concatenate(sep).astype(np.int64),
                np.concatenate(y), np.concatenate(pair_id))

    t0 = time.time()
    xa, xb, sep, y, _ = rows_for(train_chroms, n_pairs, seed + 1)
    hxa, hxb, hsep, hy, hpair = rows_for(held_chroms, n_held, seed)
    print(f"{len(y):,} training and {len(hy):,} held-out cell pairs in {time.time() - t0:.0f} s; "
          f"separations {sep.min()} to {sep.max()} cells")

    mean, basis = reduce_to(np.concatenate([xa, xb]), k)
    ua, ub = (xa - mean) @ basis, (xb - mean) @ basis
    hua, hub = (hxa - mean) @ basis, (hxb - mean) @ basis
    bands = int(o.get("bands", 8))
    reach = int(stores.diagonals)
    d_tr, d_he = distance_features(sep, bands, reach), distance_features(hsep, bands, reach)

    add_tr = np.concatenate([ua, ub, d_tr], 1)
    add_he = np.concatenate([hua, hub, d_he], 1)
    int_tr = np.concatenate([add_tr, symmetric_products(ua, ub)], 1)
    int_he = np.concatenate([add_he, symmetric_products(hua, hub)], 1)

    w_add, w_int = ridge(add_tr, y, penalty), ridge(int_tr, y, penalty)
    p_add, p_int = apply_ridge(w_add, add_he), apply_ridge(w_int, int_he)
    swap = shuffled_partner(hsep, seed)
    int_sh = np.concatenate([np.concatenate([hua, hub[swap], d_he], 1),
                             symmetric_products(hua, hub[swap])], 1)
    p_sh = apply_ridge(w_int, int_sh)

    def banded(name: str, pred: np.ndarray) -> list[dict]:
        rows = []
        edges = [0, 10, 20, 50, 100, reach]
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (hsep >= lo) & (hsep < hi)
            if m.sum() < 50:
                continue
            rows.append(dict(first_cells=lo, last_cells=hi - 1,
                             first_bases=lo * stores.cell, last_bases=(hi - 1) * stores.cell,
                             pairs=int(m.sum()),
                             ranking=ranking_at_separation(pred[m], hy[m], hsep[m], seed=seed)))
            print(f"  {name:<12} {lo * stores.cell / 1e6:6.2f}-{(hi - 1) * stores.cell / 1e6:6.2f} Mb: "
                  f"{rows[-1]['ranking']:.4f} over {int(m.sum()):,} pairs")
        return rows

    beyond = hsep * stores.cell > 1_000_000
    out = dict(checkpoint=ckpt.name, stores=stores_file.name, map=stores.names[track], cell=stores.cell,
               diagonals=stores.diagonals, k=k, penalty=penalty,
               training_pairs=int(len(y)), held_out_pairs=int(len(hy)),
               held_out_pairs_beyond_1mb=int(beyond.sum()))
    def cluster_interval(pred: np.ndarray, mask: np.ndarray, draws: int = 400
                         ) -> tuple[float, float, int]:
        """An interval on **the pooled ranking itself**, by resampling window pairs and recomputing it over
        the rows they bring (astra, 652005145, for the clustering).

        A first version averaged a ranking computed *within* each window pair, which is a different
        statistic and a much harder one -- a single window pair holds few rows at any one separation -- so
        its interval sat far below the pooled number it was printed beside. An interval must be of the
        quantity reported, and the way to see that it is not is that it failed to contain it.
        """
        rows = {g: np.flatnonzero(mask & (hpair == g)) for g in np.unique(hpair[mask])}
        groups = np.array(sorted(rows))
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(draws):
            idx = np.concatenate([rows[g] for g in rng.choice(groups, size=len(groups), replace=True)])
            r = ranking_at_separation(pred[idx], hy[idx], hsep[idx], seed=seed)
            if np.isfinite(r):
                out.append(r)
        if not out:
            return float("nan"), float("nan"), len(groups)
        return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975)), len(groups)

    def paired_cluster(pred_a: np.ndarray, pred_b: np.ndarray, mask: np.ndarray, draws: int = 400
                       ) -> tuple[float, float, float]:
        """The difference between two models' pooled rankings, the **same** resampled window pairs scoring
        both. Separate intervals can overlap while the paired difference is clear, which is exactly the
        case here: interaction [0.6369, 0.6917] and additive [0.5869, 0.6439] overlap (astra, 652005145)."""
        rows = {g: np.flatnonzero(mask & (hpair == g)) for g in np.unique(hpair[mask])}
        groups = np.array(sorted(rows))
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(draws):
            idx = np.concatenate([rows[g] for g in rng.choice(groups, size=len(groups), replace=True)])
            ra = ranking_at_separation(pred_a[idx], hy[idx], hsep[idx], seed=seed)
            rb = ranking_at_separation(pred_b[idx], hy[idx], hsep[idx], seed=seed)
            if np.isfinite(ra) and np.isfinite(rb):
                out.append(ra - rb)
        whole = (ranking_at_separation(pred_a[mask], hy[mask], hsep[mask], seed=seed)
                 - ranking_at_separation(pred_b[mask], hy[mask], hsep[mask], seed=seed))
        if not out:
            return whole, float("nan"), float("nan")
        return whole, float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))

    everything = np.ones(len(hy), bool)
    for name, pred in (("additive", p_add), ("interaction", p_int), ("shuffled partner", p_sh)):
        entry = dict(ranking_all=ranking_at_separation(pred, hy, hsep, seed=seed),
                     ranking_beyond_1mb=(ranking_at_separation(pred[beyond], hy[beyond], hsep[beyond],
                                                               seed=seed)
                                         if beyond.sum() >= 50 else float("nan")),
                     by_separation=banded(name, pred))
        for label, m in (("all", everything), ("beyond_1mb", beyond)):
            if m.sum() < 50:
                continue
            lo, hi, n_groups = cluster_interval(pred, m)
            entry[f"window_pairs_{label}"] = n_groups
            entry[f"ci95_{label}"] = [lo, hi]
        out[name.replace(" ", "_")] = entry

    for a, b in (("interaction", "additive"), ("interaction", "shuffled partner"),
                 ("additive", "shuffled partner")):
        pa = {"additive": p_add, "interaction": p_int, "shuffled partner": p_sh}[a]
        pb = {"additive": p_add, "interaction": p_int, "shuffled partner": p_sh}[b]
        for label, m in (("all", everything), ("beyond_1mb", beyond)):
            if m.sum() < 50:
                continue
            d, lo, hi = paired_cluster(pa, pb, m)
            key = f"paired_{a}_minus_{b}_{label}".replace(" ", "_")
            out[key] = dict(difference=d, ci95=[lo, hi])
            if label == "beyond_1mb":
                print(f"paired, past 1 Mb: {a} - {b} = {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    # 'Can one end pick its partner' is NOT computed here any more. The first attempt scored the model on
    # (A, B') while comparing it with the measured contact of (A', B'), and fed it the distance of the
    # original pair although B' is not that far from A (astra, 652007069). The fault is not in the code but
    # in the construction: a decoy partner has no measured contact with A, so there is nothing to compare
    # against. The sound form needs two real partners of one anchor and lives in contact_anchor_choice.py.
    out["note"] = ("Only the interaction model beating both the additive one and the shuffled partner is "
                   "evidence that the representation carries the partner; an additive probe cannot represent "
                   "an interaction at all, so its own null result would mean nothing (astra, 651962000). "
                   "Scoring a supplied partner and picking a partner out of candidates are different "
                   "questions, and both are reported (astra, 652005145). Intervals resample window pairs, "
                   "since cell pairs of one window pair share their windows and every cell in them.")
    out_json.write_text(json.dumps(out, indent=1))
    for name in ("additive", "interaction", "shuffled_partner"):
        r = out[name]
        ci = r.get("ci95_beyond_1mb", [float("nan")] * 2)
        print(f"{name:<18} every separation {r['ranking_all']:.4f}   past 1 Mb {r['ranking_beyond_1mb']:.4f}"
              f"   [{ci[0]:.4f}, {ci[1]:.4f}] over {r.get('window_pairs_beyond_1mb', 0)} window pairs")


if __name__ == "__main__":
    main(sys.argv[1:])
