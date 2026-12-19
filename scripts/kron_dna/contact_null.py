"""What a contact head has to beat before its loss means anything: the distance-only predictor.

    uv run python scripts/kron_dna/contact_null.py CONTIGS STORES.txt OUT.json [--chroms chr8,chr9] [--windows 40]

A run reports its contact head as a training MSE ("contact head: train MSE 0.2432"). That number alone says
nothing: the target is ``log1p(observed / expected)``, and ``observed / expected`` has already had the **mean**
at each distance divided out, so a predictor that knows only the separation of two cells should score near the
variance of the target. Whether it does is a fact about the data, not about the model, and it is measured here,
without a model and without a card.

Two references are computed on held-out chromosomes, both per map and pooled:

* **the constant null** -- predict one number everywhere, the mean of the target. Its MSE is the target's variance.
* **the distance null** -- predict the mean of the target at each diagonal (each separation), fitted on windows of
  the *training* chromosomes and applied to the held-out ones. This is what "the model learned the distance decay"
  looks like as a score. A head that does not beat it has learned nothing a lookup table does not hold.

Also reported per offset band: the fraction of pairs the stores have no read for (a zero), and the variance of
the target. ``observed / expected`` divides out the mean at each distance and nothing else, so both remain
distance-dependent and a model can still win on distance through them.

The intervals are a paired bootstrap over windows: the same resampled windows score both predictors, as
``track_pair_ci.py`` does for track heads.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl


def target_of(observed_over_expected: np.ndarray) -> np.ndarray:
    """``contacts.contact_target`` in numpy: ``log1p`` of the value clamped at 0; NaN stays NaN."""
    x = np.asarray(observed_over_expected, dtype=np.float64)
    return np.log1p(np.clip(x, 0.0, None))


def windows_on(contigs: pl.DataFrame, chroms: list[str], take: int, count: int, seed: int) -> list[int]:
    """``count`` window starts, as layout offsets, each inside one contig of one of ``chroms``, evenly spread over
    the contigs long enough to hold a window. Deterministic in ``seed``."""
    rows = [r for r in contigs.iter_rows(named=True)
            if r["chrom"] in set(chroms) and int(r["end"]) - int(r["start"]) >= take]
    if not rows:
        raise ValueError(f"no contig of {','.join(chroms)} holds a window of {take:,} bases")
    rng = np.random.default_rng(seed)
    room = np.array([int(r["end"]) - int(r["start"]) - take for r in rows], dtype=np.int64)
    pick = rng.choice(len(rows), size=count, p=(room + 1) / (room + 1).sum())
    return sorted(int(rows[k]["offset"]) + int(rng.integers(0, room[k] + 1)) for k in pick)


def targets_of(stores, offsets: list[int], take: int, bin: int) -> list[np.ndarray]:
    """One ``[C, diagonals, tracks]`` target per window that the stores hold, the windows they do not dropped."""
    out = []
    for at in offsets:
        got = stores.window(at, take, bin)
        if got is not None:
            out.append(target_of(got[1]))
    return out


def diagonal_mean(targets: list[np.ndarray]) -> np.ndarray:
    """``[diagonals, tracks]``: the mean of the target at each separation over the windows given, NaN ignored. A
    diagonal with no value anywhere falls back to the overall mean, so the predictor is defined everywhere."""
    if not targets:
        raise ValueError("no window to fit the distance null on")
    s = np.zeros(targets[0].shape[1:], dtype=np.float64)
    n = np.zeros(targets[0].shape[1:], dtype=np.int64)
    for t in targets:
        ok = ~np.isnan(t)
        s += np.where(ok, t, 0.0).sum(0)
        n += ok.sum(0)
    overall = s.sum() / max(int(n.sum()), 1)
    return np.where(n > 0, s / np.maximum(n, 1), overall)


def mse_per_window(targets: list[np.ndarray], predict: np.ndarray) -> np.ndarray:
    """One MSE per window of ``predict`` (``[diagonals, tracks]``, broadcast over cells) against the target, over
    the pairs the target has. A window with no such pair gives NaN."""
    out = []
    for t in targets:
        ok = ~np.isnan(t)
        d = (t - predict[None, :, :])[ok]
        out.append(float((d * d).mean()) if d.size else np.nan)
    return np.asarray(out, dtype=np.float64)


def per_offset(targets: list[np.ndarray], bands: int = 8) -> list[dict]:
    """For each band of equal-width diagonals: the offsets it covers, the share of pairs with no read (the target
    exactly 0) and the variance of the target there. What ``observed / expected`` left behind."""
    if not targets:
        return []
    diags = targets[0].shape[1]
    edges = np.linspace(0, diags, bands + 1).astype(int)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        vals = np.concatenate([t[:, lo:hi, :][~np.isnan(t[:, lo:hi, :])] for t in targets])
        rows.append(dict(first_offset=int(lo), last_offset=int(hi) - 1, pairs=int(vals.size),
                         zero_share=float((vals == 0).mean()) if vals.size else float("nan"),
                         variance=float(vals.var()) if vals.size else float("nan")))
    return rows


def paired_ci(a: np.ndarray, b: np.ndarray, draws: int = 2000, seed: int = 0,
              q: float = 0.025) -> tuple[float, float, float, float]:
    """The mean of ``a - b`` with a paired bootstrap over windows: difference, low, high, share of draws below 0.
    The same resampled windows score both sides. NaN windows are dropped from both."""
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if a.size == 0:
        raise ValueError("no window scored on both sides")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(draws, a.size))
    d = a[idx].mean(1) - b[idx].mean(1)
    return float((a - b).mean()), float(np.quantile(d, q)), float(np.quantile(d, 1 - q)), float((d < 0).mean())


def main(argv: list[str]) -> None:
    contigs_path, stores_file, out_json = Path(argv[0]), Path(argv[1]), Path(argv[2])
    opts = dict(a.split("=", 1) for a in argv[3:] if "=" in a)
    chroms = opts.get("chroms", "chr8,chr9").split(",")
    fit_chroms = opts.get("fit_chroms", "chr1,chr2,chr3").split(",")
    take, bin = int(opts.get("take", 1 << 20)), int(opts.get("bin", 128))
    count, seed = int(opts.get("windows", 40)), int(opts.get("seed", 0))

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from kron_dna.contacts import ContactStores                                  # noqa: E402

    contigs = pl.read_parquet(contigs_path)
    paths = [Path(l.strip()) for l in open(stores_file) if l.strip()]
    stores = ContactStores(paths, contigs)
    print(f"{len(stores.names)} maps, {stores.cell:,}-base cells, {stores.diagonals} diagonals "
          f"(reach {stores.cell * (stores.diagonals - 1):,} bases)")

    fit = targets_of(stores, windows_on(contigs, fit_chroms, take, count, seed + 1), take, bin)
    held = targets_of(stores, windows_on(contigs, chroms, take, count, seed), take, bin)
    print(f"{len(fit)} windows to fit the distance null on ({','.join(fit_chroms)}), "
          f"{len(held)} held-out windows ({','.join(chroms)})")

    by_diagonal = diagonal_mean(fit)
    flat = np.full_like(by_diagonal, np.concatenate([t[~np.isnan(t)] for t in fit]).mean())
    mse_flat, mse_dist = mse_per_window(held, flat), mse_per_window(held, by_diagonal)
    diff, lo, hi, share = paired_ci(mse_dist, mse_flat)

    rec = dict(maps=len(stores.names), cell=stores.cell, diagonals=stores.diagonals,
               reach=stores.cell * (stores.diagonals - 1), take=take, bin=bin,
               held_out_chroms=chroms, fit_chroms=fit_chroms,
               windows_held_out=len(held), windows_fit=len(fit),
               constant_null_mse=float(np.nanmean(mse_flat)), distance_null_mse=float(np.nanmean(mse_dist)),
               distance_minus_constant=diff, ci95=[lo, hi], share_of_draws_distance_better=share,
               per_offset=per_offset(held),
               note="MSE on log1p(observed/expected) over the pairs the stores have, as contacts.contact_loss "
                    "computes it; the distance null predicts the mean at each diagonal, fitted on the fit "
                    "chromosomes. A trained head is worth keeping only below the distance null on held-out windows.")
    out_json.write_text(json.dumps(rec, indent=1))
    print(f"constant null  MSE {rec['constant_null_mse']:.4f}   (the target's variance)")
    print(f"distance null  MSE {rec['distance_null_mse']:.4f}   {diff:+.4f} [{lo:+.4f}, {hi:+.4f}], "
          f"better in {share:.1%} of draws")
    for r in rec["per_offset"]:
        print(f"  offsets {r['first_offset']:3d}-{r['last_offset']:3d}  "
              f"{r['zero_share']:.3f} of pairs have no read, variance {r['variance']:.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
