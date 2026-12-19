"""A trained contact head scored on held-out windows, against the predictors that use no model.

    uv run python scripts/kron_dna/contact_bench.py CKPT CONTIGS BASES STORES.txt OUT.json [chroms=chr8,chr9] ...

The run reports its contact head as a training MSE. This is the held-out one, beside the two references
``contact_null.py`` measures on the same windows: a constant, and the mean of the target at each separation.
Nothing is a result until it is below the second of those.

Two measures, because one of them can be won on distance alone:

* **MSE** on ``log1p(observed / expected)`` over the pairs the stores have, as ``contacts.contact_loss`` computes
  it in training, so the held-out number is comparable with the one in the log.
* **Distance-matched ranking.** Given two pairs of cells *at the same separation* in the same map, does the head
  put the one with the stronger measured contact first? The separation is held fixed, so no part of this can be
  won by knowing the decay with distance. 0.5 is chance. This is the headline: the MSE is not.

Both are reported per map and pooled, with a paired bootstrap over windows. The run's own windows are never
scored: the windows come from the chromosomes the run held out.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch


def mse_against(targets: list[np.ndarray], preds: list[np.ndarray]) -> np.ndarray:
    """One MSE per window between a per-window prediction and the target, over the pairs the target has; NaN for
    a window with no such pair. Same masking as ``contacts.contact_loss``."""
    if len(targets) != len(preds):
        raise ValueError(f"{len(targets)} targets but {len(preds)} predictions")
    out = []
    for t, p in zip(targets, preds):
        if t.shape != p.shape:
            raise ValueError(f"a window's target is {t.shape} and its prediction {p.shape}")
        ok = ~np.isnan(t)
        d = (t - p)[ok]
        out.append(float((d * d).mean()) if d.size else np.nan)
    return np.asarray(out, dtype=np.float64)


def ranking_at_fixed_distance(target: np.ndarray, pred: np.ndarray, draws: int = 64,
                              seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """For one window (``[C, diagonals, tracks]`` each): per track, the share of sampled pairs of cells **at the
    same separation** whose measured contacts the prediction orders correctly, and how many pairs counted. A tie
    in the prediction counts a half. Only pairs whose measured values differ are counted, so the measure is not
    rewarded for the many pairs the stores have no read for."""
    c, d, k = target.shape
    rng = np.random.default_rng(seed)
    hit = np.zeros(k, dtype=np.float64)
    n = np.zeros(k, dtype=np.int64)
    for _ in range(draws):
        i = rng.integers(0, c, size=(d, k))
        j = rng.integers(0, c, size=(d, k))
        dd = np.arange(d)[:, None]
        ti, tj = target[i, dd, np.arange(k)], target[j, dd, np.arange(k)]
        pi, pj = pred[i, dd, np.arange(k)], pred[j, dd, np.arange(k)]
        ok = ~(np.isnan(ti) | np.isnan(tj)) & (ti != tj)
        if not ok.any():
            continue
        right = np.sign(pi - pj) == np.sign(ti - tj)
        tie = pi == pj
        hit += np.where(ok, right.astype(np.float64) + 0.5 * tie, 0.0).sum(0)
        n += ok.sum(0)
    return np.divide(hit, np.maximum(n, 1), out=np.full(k, np.nan), where=n > 0), n


def core_of(model, bases: np.ndarray, at: int, take: int, device: torch.device) -> torch.Tensor:
    """The model's core states over ``take`` bases from layout offset ``at``: ``[1, take // unit, d]``, no mask,
    no padding (the window is inside one contig, as ``contact_null.windows_on`` picks it)."""
    from kron_dna import genome as G                                             # noqa: F401  (config only)
    unit = 2 ** model.config.n_down
    codes = np.asarray(bases[at:at + take], dtype=np.int64)
    if codes.size != take:
        raise ValueError(f"the window at {at} runs past the genome")
    seq = torch.from_numpy(codes[None, :]).to(device)
    seg = torch.zeros((1, take // unit), dtype=torch.long, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        _, core, _ = model(seq, seg)
    return core


def predictions(model, stores, bases, offsets: list[int], take: int, device: torch.device
                ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per window that the stores hold: the target and the head's prediction, both ``[C, diagonals, tracks]``."""
    unit = 2 ** model.config.n_down
    targets, preds = [], []
    for at in offsets:
        got = stores.window(at, take, unit)
        if got is None:
            continue
        cells, target = got
        core = core_of(model, bases, at, take, device)
        c = torch.from_numpy(cells.astype(np.int64))[None, :].to(core.device)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model.contact_head(core.float(), c, int(target.shape[0]))
        targets.append(np.log1p(np.clip(target.astype(np.float64), 0.0, None)))
        preds.append(pred[0].float().cpu().numpy().astype(np.float64))
    return targets, preds


def main(argv: list[str]) -> None:
    ckpt_path, contigs_path, bases_path = Path(argv[0]), Path(argv[1]), Path(argv[2])
    stores_file, out_json = Path(argv[3]), Path(argv[4])
    opts = dict(a.split("=", 1) for a in argv[5:] if "=" in a)
    chroms = opts.get("chroms", "chr8,chr9").split(",")
    take, count, seed = int(opts.get("take", 1 << 20)), int(opts.get("windows", 40)), int(opts.get("seed", 0))
    fit_chroms = opts.get("fit_chroms", "chr1,chr2,chr3").split(",")
    device = torch.device(opts.get("device", "cuda"))

    here = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(here / "src"))
    sys.path.insert(0, str(here / "scripts" / "kron_dna"))
    from kron_dna import genome as G                                             # noqa: E402
    from kron_dna.contacts import ContactStores                                  # noqa: E402
    import contact_null as CN                                                    # noqa: E402

    contigs = pl.read_parquet(contigs_path)
    bases = np.memmap(bases_path, dtype=np.uint8, mode="r")
    stores = ContactStores([Path(l.strip()) for l in open(stores_file) if l.strip()], contigs)
    state = torch.load(ckpt_path, map_location="cpu")
    model = G.KronGenome(G.KronGenomeConfig(**state["config"]))
    model.load_state_dict(state["model"])
    model.eval().to(device)
    if getattr(model, "contact_head", None) is None:
        raise SystemExit(f"{ckpt_path} has no contact head")
    print(f"{ckpt_path.name}, step {state.get('step')}: {len(stores.names)} maps, {stores.diagonals} diagonals, "
          f"{2 ** model.config.n_down}-base bins")

    held = CN.windows_on(contigs, chroms, take, count, seed)
    t0 = time.time()
    with torch.no_grad():
        targets, preds = predictions(model, stores, bases, held, take, device)
    print(f"{len(targets)} held-out windows ({','.join(chroms)}) in {time.time() - t0:.0f} s")

    fit = CN.targets_of(stores, CN.windows_on(contigs, fit_chroms, take, count, seed + 1), take,
                        2 ** model.config.n_down)
    by_diagonal = CN.diagonal_mean(fit)
    flat = np.full_like(by_diagonal, np.concatenate([t[~np.isnan(t)] for t in fit]).mean())

    mse_model = mse_against(targets, preds)
    mse_dist = CN.mse_per_window(targets, by_diagonal)
    mse_flat = CN.mse_per_window(targets, flat)
    vs_dist = CN.paired_ci(mse_model, mse_dist)
    vs_flat = CN.paired_ci(mse_model, mse_flat)

    rank = np.stack([ranking_at_fixed_distance(t, p, seed=seed)[0] for t, p in zip(targets, preds)])  # [win, maps]
    per_window = np.nanmean(rank, 1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_window), size=(2000, len(per_window)))
    draws = np.nanmean(per_window[idx], 1)

    rec = dict(checkpoint=ckpt_path.name, step=state.get("step"), maps=len(stores.names),
               diagonals=stores.diagonals, held_out_chroms=chroms, windows=len(targets), take=take,
               mse_model=float(np.nanmean(mse_model)), mse_distance_null=float(np.nanmean(mse_dist)),
               mse_constant_null=float(np.nanmean(mse_flat)),
               model_minus_distance=vs_dist[0], model_minus_distance_ci95=[vs_dist[1], vs_dist[2]],
               share_of_draws_model_better_than_distance=vs_dist[3],
               model_minus_constant=vs_flat[0], model_minus_constant_ci95=[vs_flat[1], vs_flat[2]],
               ranking_at_fixed_distance=float(np.nanmean(per_window)),
               ranking_ci95=[float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
               ranking_per_map={n: float(v) for n, v in zip(stores.names, np.nanmean(rank, 0))},
               note="MSE on log1p(observed/expected) over the pairs the stores have, as contacts.contact_loss "
                    "computes it in training; the ranking holds the separation fixed, so it cannot be won by "
                    "knowing the decay with distance. Lower MSE and higher ranking are better; 0.5 is chance.")
    out_json.write_text(json.dumps(rec, indent=1))
    print(f"MSE  model {rec['mse_model']:.4f}   distance null {rec['mse_distance_null']:.4f}   "
          f"constant null {rec['mse_constant_null']:.4f}")
    print(f"  model - distance null {vs_dist[0]:+.4f} [{vs_dist[1]:+.4f}, {vs_dist[2]:+.4f}], "
          f"below it in {vs_dist[3]:.1%} of draws")
    print(f"ranking at a fixed separation {rec['ranking_at_fixed_distance']:.4f} "
          f"[{rec['ranking_ci95'][0]:.4f}, {rec['ranking_ci95'][1]:.4f}]   (0.5 is chance)")


if __name__ == "__main__":
    main(sys.argv[1:])
