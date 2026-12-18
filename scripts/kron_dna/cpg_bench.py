"""Methylation at single CpGs across many profiles: a frozen benchmark of sites and how predictions of it are read.

    uv run python scripts/kron_dna/cpg_bench.py score BENCH LABEL=CHECKPOINT [...] --head NAME [--context 1048576]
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

``score`` writes a KronGenome checkpoint's predictions: its per-base head ``NAME`` (trained on a single-CpG store
of the benchmark's profiles, ``xheads.CpGStore``) is run on windows of 131,072 bases that tile the benchmark's
sites, each in the middle of ``--context`` bases, and read at each site's cytosine; with ``--both-strands`` (the
default) the reverse complement is run too and read at the same CpG's cytosine on that strand, and the two logits
are averaged. The file holds logits.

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


def ranks_rows(x: np.ndarray) -> np.ndarray:
    """Ranks along each row of ``[rows, cols]`` (1..n over the row's finite entries, ties averaged); NaN where the
    entry is NaN. All rows at once, along the contiguous axis: a benchmark has millions of sites."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    n = x.shape[1]
    if not x.size:
        return np.full(x.shape, np.nan)
    order = np.argsort(x, axis=1, kind="stable")          # NaN sorts last
    s = np.take_along_axis(x, order, 1)
    at = np.broadcast_to(np.arange(n, dtype=np.float64), x.shape)
    new = np.ones(x.shape, dtype=bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]                    # the first entry of each run of equal values
    first = np.maximum.accumulate(np.where(new, at, 0.0), 1)
    end = np.ones(x.shape, dtype=bool)
    end[:, :-1] = new[:, 1:]                              # the last entry of each run
    last = np.minimum.accumulate(np.where(end, at, n - 1.0)[:, ::-1], 1)[:, ::-1]
    out = np.empty(x.shape, dtype=np.float64)
    np.put_along_axis(out, order, (first + last) / 2 + 1, 1)
    return np.where(np.isfinite(x), out, np.nan)


def ranks_cols(x: np.ndarray) -> np.ndarray:
    """:func:`ranks_rows` down each column."""
    return ranks_rows(np.asarray(x).T).T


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


WIN = 131072


def window_plan(chrom: np.ndarray, pos: np.ndarray, win: int = WIN) -> list[tuple[str, int, np.ndarray]]:
    """The windows ``[k * win, (k + 1) * win)`` of each chromosome that hold a site: ``(chromosome, start, the rows
    of its sites)``, every site in exactly one."""
    plan = []
    for name in dict.fromkeys(chrom.tolist()):
        rows = np.flatnonzero(chrom == name)
        k = pos[rows] // win
        for w in np.unique(k):
            plan.append((str(name), int(w) * win, rows[k == w]))
    return plan


def read_sites(fwd: np.ndarray, rev: np.ndarray | None, rel: np.ndarray) -> np.ndarray:
    """A window's logits at its sites: ``fwd`` ``[win, T]`` read at each cytosine ``rel``; with ``rev`` (the head on
    the window's reverse complement, in the order it was read) the mean of that and ``rev`` at the same CpG's
    cytosine on the other strand, the base after ``rel``, where the window still holds it."""
    out = fwd[rel].astype(np.float64)
    if rev is not None:
        other = len(rev) - 1 - (rel + 1)
        has = other >= 0
        out[has] = (out[has] + rev[other[has]]) / 2
    return out


@app.command()
def score(bench: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT (a file or run dir)"),
          head: str = typer.Option(..., help="the checkpoint's per-base head trained on the benchmark's profiles"),
          context: int = typer.Option(1048576, help="bases given to the model, centred on each window"),
          device: str = "cuda", dtype: str = typer.Option("bf16", help="bf16 | fp16 | fp32"),
          chunk: int = typer.Option(0, help="bases per encoder chunk (memory cap; 0: the whole context at once)"),
          both_strands: bool = typer.Option(True, "--both-strands/--one-strand")) -> None:
    """A KronGenome head's logit at every site of the benchmark, under pred/<label>/."""
    import importlib.util
    import time

    import polars as pl
    import torch

    from kron_core.paths import interim_dir
    from kron_dna import evalkit as EK
    from kron_dna import genome as G

    spec = importlib.util.spec_from_file_location("track_bench", Path(__file__).with_name("track_bench.py"))
    TB = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(TB)
    assert (bench / "READY").exists(), "the benchmark's sites are not frozen"
    if context < WIN or (context - WIN) % 256:
        raise typer.BadParameter(f"--context must be {WIN} plus a multiple of 256")
    meta, _ = open_bench(bench)
    n, t, digest = int(meta["n"]), len(meta["ids"]), sites_digest(bench)
    chrom = np.asarray((bench / "chrom.txt").read_text().split("\n")[:n], dtype=object)
    pos = np.fromfile(bench / "pos.i64", dtype=np.int64)
    plan = window_plan(chrom, pos)
    src = interim_dir("genome", meta["genome"])
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    contigs = pl.read_parquet(src / "contigs.parquet")
    dev, flank = torch.device(device), (context - WIN) // 2
    for item in checkpoints:
        label, where = item.split("=", 1)
        out = bench / "pred" / label
        if (out / "index.json").exists():
            raise typer.BadParameter(f"{out} exists; choose another label")
        model, state = G.load_checkpoint(where)
        if head not in [h[0] for h in model.config.xheads] or model.xhead_bin[head] != 1:
            raise typer.BadParameter(f"{label}: no per-base head {head} (heads {[h[0] for h in model.config.xheads]})")
        got = (((state.get("run_record") or {}).get("xheads") or {}).get("stores") or {}).get(head, {})
        if list(got.get("ids") or [])[:t] != list(meta["ids"]):
            raise typer.BadParameter(f"{label}: head {head} was not trained on the benchmark's profiles, in its order")
        if chunk and not EK.capped_ok(model):
            raise typer.BadParameter(f"{label}: --chunk needs a v2/v2l core without learned chunking")
        model = model.to(dev).eval()
        model.x_active, model.x_span = {head}, (flank, flank + WIN)
        unit = 2 ** model.config.n_down

        def run(codes: np.ndarray) -> np.ndarray:                    # [WIN, t] logits over the window's bases
            seq = torch.from_numpy(codes).to(dev)
            seg = torch.zeros(1, context // unit, dtype=torch.long, device=dev)
            ctx = torch.zeros(1, dtype=torch.long, device=dev) if model.config.n_contexts > 0 else None
            with torch.no_grad(), EK.autocast(dev, dtype):
                if chunk:
                    EK.forward_capped(model, seq, ctx, (flank, flank + WIN), chunk)
                else:
                    model(seq[None], seg, ctx)
            p = model.last_x[head][0].float()[:, :t]
            if p.shape[0] != WIN:
                raise typer.BadParameter(f"{label}: head {head} gives {p.shape[0]} values per window, not {WIN}")
            return p.cpu().numpy()

        pred = np.full((n, t), np.nan, dtype=np.float16)
        t0 = time.time()
        for k, (name, start, rows) in enumerate(plan):
            codes = TB.X_codes(contigs, bases, name, start - flank, start + WIN + flank)
            rev = run(G.reverse_complement(codes)) if both_strands else None
            pred[rows] = read_sites(run(codes), rev, pos[rows] - start)
            if k % 64 == 0:
                typer.echo(f"{label}: window {k + 1}/{len(plan)}, {time.time() - t0:.0f} s")
        out.mkdir(parents=True, exist_ok=True)
        pred.tofile(out / "values.f16")
        (out / "index.json").write_text(json.dumps(dict(
            ids=meta["ids"], sites_sha256=digest, scale="logit", label=label, kind="KronGenome", source=str(where),
            head=head, step=int(state.get("step", -1)), context=context, dtype=dtype, chunk=chunk,
            both_strands=both_strands, windows=len(plan),
            commit=((state.get("run_record") or {}).get("source") or {}).get("commit"),
            seconds=round(time.time() - t0, 1)), indent=1))
        typer.echo(f"{label}: {n} sites in {len(plan)} windows, {time.time() - t0:.0f} s -> {out}")
        del model
        torch.cuda.empty_cache() if dev.type == "cuda" else None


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
               profile_ids=[str(i) for i in meta["ids"]], models={}, pairs=[])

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

    kept = {}
    for k, v in preds.items():
        s = kept[k] = scores(v, want, min_profiles)
        # the within-profile score of each profile, in ``profile_ids`` order, so a published per-profile table can
        # be paired against ours without scoring again
        out["models"][k] = row_of(s) | dict(values_paired=s["pairs"],
                                            within_profile_per_profile=[num(v) for v in s["within"]])
        print(f"{k}: {line(out['models'][k], False)}; {s['pairs']} paired values")
    names = [k for k in preds if k != "(profile mean)"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = np.isfinite(np.asarray(preds[a], dtype=np.float32)) & np.isfinite(np.asarray(preds[b], dtype=np.float32))
            if both.all():                               # both give every value: their own scores are the paired ones
                sa, sb = kept[a], kept[b]
            else:
                w = np.where(both, np.asarray(want, dtype=np.float64), np.nan)   # the same sites and profiles for both
                sa, sb = scores(preds[a], w, min_profiles), scores(preds[b], w, min_profiles)
            row = dict(a=a, b=b, values_paired=sa["pairs"]) | row_of(sa, sb)
            out["pairs"].append(row)
            print(f"{a} minus {b}: {line(row, True)}; {sa['pairs']} paired values")
    (bench / "report.json").write_text(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    app()
