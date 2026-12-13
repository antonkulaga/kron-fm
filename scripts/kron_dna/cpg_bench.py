"""Methylation at single CpGs across many profiles: a frozen benchmark of sites and how predictions of it are read.

    uv run python scripts/kron_dna/cpg_bench.py report BENCH [--min-profiles 20]

``BENCH`` holds the measured side, written once and never rewritten (``READY`` marks it frozen):

    sites.json     ``ids`` (the profiles), ``n`` (sites), ``genome``, ``source`` (where the sites and values are from)
    chrom.txt      one chromosome name per line, ``n`` lines
    pos.i64        ``[n]`` int64, the 0-based position of each CpG's cytosine on the forward strand (strands merged)
    values.f16     ``[n, profiles]`` float16, the methylated fraction 0..1, NaN where the profile has no value

and one folder per model, ``BENCH/pred/<label>/values.f16`` of the same shape (any monotone scale: a logit or a
fraction; NaN where the model gives nothing) with ``index.json`` (free text about the model).

Two numbers per model, both Spearman with tied ranks averaged, both higher is better:

``within_profile``   per profile, over its measured sites: does the model order the CpGs of one tissue? The mean over
                     profiles. This is the number a sequence model of methylation usually reports.
``across_profiles``  per site, over the profiles that measure it (at least ``--min-profiles``, and the measured
                     values not all equal): does the model say which tissue is higher at this CpG? The mean over
                     sites. A model that predicts each site's mean and nothing else scores NaN here, by design.

``report`` writes ``BENCH/report.json`` and prints one line per model; a pair of models is compared on the sites
both give a value for, with a bootstrap over sites for ``across_profiles`` and over profiles for ``within_profile``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False)


def ranks_cols(x: np.ndarray) -> np.ndarray:
    """Ranks down each column of ``[rows, cols]`` (1..n over the column's finite entries, ties averaged); NaN where
    the entry is NaN."""
    out = np.full(x.shape, np.nan, dtype=np.float64)
    for c in range(x.shape[1]):
        v = x[:, c]
        ok = np.flatnonzero(np.isfinite(v))
        if not len(ok):
            continue
        order = ok[np.argsort(v[ok], kind="stable")]
        s = v[order]
        edges = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1, len(s)]
        r = np.empty(len(s))
        for a, b in zip(edges[:-1], edges[1:]):
            r[a:b] = (a + b + 1) / 2
        out[order, c] = r
    return out


def spearman_cols(pred: np.ndarray, want: np.ndarray, min_rows: int = 3) -> np.ndarray:
    """Per column of two ``[rows, cols]`` arrays, Spearman's correlation over the rows where both are numbers; NaN
    for a column with fewer than ``min_rows`` such rows or with either side constant on them."""
    both = np.isfinite(pred) & np.isfinite(want)
    rp = ranks_cols(np.where(both, pred, np.nan))
    rw = ranks_cols(np.where(both, want, np.nan))
    n = both.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mp, mw = np.nansum(rp, 0) / n, np.nansum(rw, 0) / n
        dp, dw = np.where(both, rp - mp, 0.0), np.where(both, rw - mw, 0.0)
        den = np.sqrt((dp * dp).sum(0) * (dw * dw).sum(0))
        rho = (dp * dw).sum(0) / den
    return np.where((n >= min_rows) & (den > 0), rho, np.nan)


def within_profile(pred: np.ndarray, want: np.ndarray) -> np.ndarray:
    """``[profiles]``: per profile, Spearman of predicted against measured over its sites."""
    return spearman_cols(pred, want)


def across_profiles(pred: np.ndarray, want: np.ndarray, min_profiles: int = 20, step: int = 1 << 16) -> np.ndarray:
    """``[sites]``: per site, Spearman of predicted against measured over the profiles that measure it; NaN for a
    site with fewer than ``min_profiles`` of them or the same measured (or predicted) value in all."""
    out = np.full(len(pred), np.nan)
    for a in range(0, len(pred), step):
        out[a:a + step] = spearman_cols(np.asarray(pred[a:a + step], dtype=np.float64).T,
                                        np.asarray(want[a:a + step], dtype=np.float64).T, min_profiles)
    return out


def interval(d: np.ndarray, draws: int = 1000, seed: int = 0) -> list[float]:
    """The 95% bootstrap interval of the mean of ``d`` (its NaN dropped), resampling its entries."""
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)])
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def open_bench(bench: Path) -> tuple[dict, np.ndarray]:
    meta = json.loads((bench / "sites.json").read_text())
    shape = (int(meta["n"]), len(meta["ids"]))
    return meta, np.memmap(bench / "values.f16", dtype=np.float16, mode="r", shape=shape)


def scores(pred: np.ndarray, want: np.ndarray, min_profiles: int) -> dict:
    p, w = np.asarray(pred, dtype=np.float64), np.asarray(want, dtype=np.float64)
    return dict(within=within_profile(p, w), across=across_profiles(p, w, min_profiles))


@app.command()
def report(bench: Path, min_profiles: int = 20, draws: int = 1000) -> None:
    assert (bench / "READY").exists(), "the benchmark's sites are not frozen"
    meta, want = open_bench(bench)
    preds = {d.name: np.memmap(d / "values.f16", dtype=np.float16, mode="r", shape=want.shape)
             for d in sorted((bench / "pred").iterdir()) if (d / "values.f16").exists()}
    got = {k: scores(v, want, min_profiles) for k, v in preds.items()}
    out = dict(sites=int(meta["n"]), profiles=len(meta["ids"]), min_profiles=min_profiles, models={}, pairs=[])
    for k, s in got.items():
        row = dict(within_profile=float(np.nanmean(s["within"])), within_profile_ci=interval(s["within"], draws),
                   profiles_scored=int(np.isfinite(s["within"]).sum()),
                   across_profiles=float(np.nanmean(s["across"])), across_profiles_ci=interval(s["across"], draws),
                   sites_scored=int(np.isfinite(s["across"]).sum()))
        out["models"][k] = row
        print(f"{k}: within_profile {row['within_profile']:.3f} [{row['within_profile_ci'][0]:.3f}, "
              f"{row['within_profile_ci'][1]:.3f}] over {row['profiles_scored']} profiles; across_profiles "
              f"{row['across_profiles']:.3f} [{row['across_profiles_ci'][0]:.3f}, {row['across_profiles_ci'][1]:.3f}] "
              f"over {row['sites_scored']} sites")
    names = list(got)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = np.isfinite(np.asarray(preds[a], dtype=np.float32)) & np.isfinite(np.asarray(preds[b], dtype=np.float32))
            w = np.where(both, np.asarray(want, dtype=np.float64), np.nan)   # the same sites and profiles for both
            sa, sb = scores(preds[a], w, min_profiles), scores(preds[b], w, min_profiles)
            row = dict(a=a, b=b)
            for key in ("within", "across"):
                d = sa[key] - sb[key]
                row[key] = float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")
                row[key + "_ci"] = interval(d, draws)
            out["pairs"].append(row)
            print(f"{a} minus {b}: within_profile {row['within']:+.3f} [{row['within_ci'][0]:+.3f}, "
                  f"{row['within_ci'][1]:+.3f}]; across_profiles {row['across']:+.3f} [{row['across_ci'][0]:+.3f}, "
                  f"{row['across_ci'][1]:+.3f}]")
    (bench / "report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    app()
