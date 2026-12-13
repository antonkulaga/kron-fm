"""Methylation at single CpGs across many profiles: a frozen benchmark of sites and how predictions of it are read.

    uv run python scripts/kron_dna/cpg_bench.py report BENCH [--min-profiles 20]

``BENCH`` holds the measured side, written once and never rewritten (``READY`` marks it frozen):

    sites.json     ``ids`` (the profiles), ``n`` (sites), ``genome``, ``source`` (where the sites and values are from)
    chrom.txt      one chromosome name per line, ``n`` lines
    pos.i64        ``[n]`` int64, the 0-based position of each CpG's cytosine on the forward strand (strands merged)
    values.f16     ``[n, profiles]`` float16, the methylated fraction 0..1, NaN where the profile has no value

and one folder per model, ``BENCH/pred/<label>/values.f16`` of the same shape (NaN where the model gives nothing) with
``index.json``, which must say ``scale`` (``fraction`` or ``logit``; a logit is turned into a fraction before
anything is scored, since the centred reading is not invariant to a nonlinear scale), and must repeat the benchmark's ``ids`` in order
and its ``sites_sha256`` (:func:`sites_digest`: the chromosomes and positions, in order); a prediction with other
profiles, another order, other sites or a file of another size is refused, never scored. ``sites.json`` may carry
``profile_train_mean`` (one number per profile: its mean fraction over training chromosomes).

Numbers per model, all Spearman with tied ranks averaged, all higher is better:

``within_profile``   per profile, over its measured sites: does the model order the CpGs of one tissue? The mean over
                     profiles. This is the number a sequence model of methylation usually reports.
``across_profiles``  per site, over the profiles that measure it (at least ``--min-profiles``, and the measured
                     values not all equal): does the model say which tissue is higher at this CpG? The mean over
                     sites. A model that predicts each site's mean and nothing else scores NaN here, by design.

``across_centered``  the same after taking each profile's mean over the benchmark's sites off both sides: a model
                     that repeats one fixed offset per profile at every site scores 1 on ``across_profiles``
                     without knowing anything of the site, and NaN here. With ``profile_train_mean`` the report
                     also scores that very predictor as the row ``(profile mean)``: the floor ``across_profiles``
                     has to clear.

``report`` writes ``BENCH/report.json`` and prints one line per model; a pair of models is compared on the sites
both give a value for. Intervals are bootstraps and named by what is resampled: ``_ci_over_profiles`` for
``within_profile`` (it says nothing of other genomic regions), ``_ci_over_sites`` for the two across readings
(neighbouring CpGs are correlated, so it is too narrow as a statement about other regions). A number that cannot be
computed is ``null`` in the JSON, beside the count it rests on.
"""
from __future__ import annotations

import hashlib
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


def sites_digest(bench: Path) -> str:
    """sha256 over the benchmark's site keys in order (``chrom.txt`` then ``pos.i64``)."""
    h = hashlib.sha256()
    for name in ("chrom.txt", "pos.i64"):
        with open(bench / name, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
    return h.hexdigest()


def open_bench(bench: Path) -> tuple[dict, np.ndarray]:
    meta = json.loads((bench / "sites.json").read_text())
    n, t = int(meta["n"]), len(meta["ids"])
    for name, size in (("values.f16", 2 * n * t), ("pos.i64", 8 * n)):
        got = (bench / name).stat().st_size
        if got != size:
            raise ValueError(f"{bench / name}: {got} bytes, {size} expected for {n} sites and {t} profiles")
    return meta, np.memmap(bench / "values.f16", dtype=np.float16, mode="r", shape=(n, t))


def open_pred(d: Path, meta: dict, digest: str) -> np.ndarray:
    """A model's predictions, refused unless its ``index.json`` names the benchmark's profiles in the benchmark's
    order and the benchmark's sites, and the file has exactly the benchmark's size."""
    idx = json.loads((d / "index.json").read_text())
    if list(idx.get("ids", [])) != list(meta["ids"]):
        raise ValueError(f"{d}: its profiles are not the benchmark's, in the benchmark's order")
    if idx.get("sites_sha256") != digest:
        raise ValueError(f"{d}: its sites are not the benchmark's (sites_sha256)")
    n, t = int(meta["n"]), len(meta["ids"])
    if (d / "values.f16").stat().st_size != 2 * n * t:
        raise ValueError(f"{d / 'values.f16'}: not {n} sites by {t} profiles of float16")
    scale = idx.get("scale")
    if scale not in ("fraction", "logit"):
        raise ValueError(f"{d}: index.json must say scale: 'fraction' or 'logit'")
    v = np.memmap(d / "values.f16", dtype=np.float16, mode="r", shape=(n, t))
    if scale == "logit":                                 # centring is not invariant to a nonlinear scale
        with np.errstate(over="ignore"):
            v = (1.0 / (1.0 + np.exp(-np.asarray(v, dtype=np.float64)))).astype(np.float32)
    return v


def centered(x: np.ndarray, known: np.ndarray) -> np.ndarray:
    """``x`` minus each column's mean over its ``known`` entries; NaN elsewhere."""
    x = np.where(known, x, np.nan)
    with np.errstate(invalid="ignore"):
        return x - np.nanmean(x, 0, keepdims=True)


def scores(pred: np.ndarray, want: np.ndarray, min_profiles: int) -> dict:
    p, w = np.asarray(pred, dtype=np.float64), np.asarray(want, dtype=np.float64)
    both = np.isfinite(p) & np.isfinite(w)
    return dict(within=within_profile(p, w), across=across_profiles(p, w, min_profiles),
                centered=across_profiles(centered(p, both), centered(w, both), min_profiles), pairs=int(both.sum()))


def num(x: float):
    return float(x) if np.isfinite(x) else None


def mean(d: np.ndarray):
    return num(np.nanmean(d)) if np.isfinite(d).any() else None


KEYS = (("within", "within_profile", "profiles"), ("across", "across_profiles", "sites"),
        ("centered", "across_centered", "sites"))


def fmt(x, signed: bool = False) -> str:
    return "nan" if x is None else f"{x:+.3f}" if signed else f"{x:.3f}"


@app.callback()
def _main() -> None:
    """Per-CpG methylation benchmark."""


@app.command()
def report(bench: Path, min_profiles: int = 20, draws: int = 1000) -> None:
    assert (bench / "READY").exists(), "the benchmark's sites are not frozen"
    meta, want = open_bench(bench)
    digest = sites_digest(bench)
    if meta.get("sites_sha256", digest) != digest:
        raise ValueError(f"{bench}: chrom.txt and pos.i64 are not the sites sites.json was written for")
    preds = {d.name: open_pred(d, meta, digest)
             for d in sorted((bench / "pred").iterdir()) if (d / "values.f16").exists()}
    if "profile_train_mean" in meta:                     # the predictor that knows the profile and nothing of the site
        preds["(profile mean)"] = np.broadcast_to(np.asarray(meta["profile_train_mean"], dtype=np.float32), want.shape)
    out = dict(sites=int(meta["n"]), profiles=len(meta["ids"]), min_profiles=min_profiles, sites_sha256=digest,
               models={}, pairs=[])

    def row_of(s: dict, signed_of=None) -> dict:
        row = {}
        for key, name, unit in KEYS:
            d = s[key] if signed_of is None else s[key] - signed_of[key]
            row[name] = mean(d)
            row[f"{name}_ci_over_{unit}"] = [num(v) for v in interval(d, draws)]
            row[f"{name}_{unit}_scored"] = int(np.isfinite(d).sum())
        return row

    def line(row: dict, signed: bool) -> str:
        return "; ".join(f"{name} {fmt(row[name], signed)} [{fmt(row[f'{name}_ci_over_{unit}'][0], signed)}, "
                         f"{fmt(row[f'{name}_ci_over_{unit}'][1], signed)}] over {row[f'{name}_{unit}_scored']} {unit}"
                         for _, name, unit in KEYS)

    for k, v in preds.items():
        s = scores(v, want, min_profiles)
        out["models"][k] = row_of(s) | dict(values_paired=s["pairs"])
        print(f"{k}: {line(out['models'][k], False)}; {s['pairs']} paired values")
    names = [k for k in preds if k != "(profile mean)"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = np.isfinite(np.asarray(preds[a], dtype=np.float32)) & np.isfinite(np.asarray(preds[b], dtype=np.float32))
            w = np.where(both, np.asarray(want, dtype=np.float64), np.nan)   # the same sites and profiles for both
            sa, sb = scores(preds[a], w, min_profiles), scores(preds[b], w, min_profiles)
            row = dict(a=a, b=b, values_paired=sa["pairs"]) | row_of(sa, sb)
            out["pairs"].append(row)
            print(f"{a} minus {b}: {line(row, True)}; {sa['pairs']} paired values")
    (bench / "report.json").write_text(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    app()
