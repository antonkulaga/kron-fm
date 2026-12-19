"""A binned track head against its store on fixed windows: KronGenome's and AlphaGenome's predictions of the same
experiments' signal, inside and outside peaks (the ChIP comparison the variant tests cannot give).

    uv run python scripts/kron_dna/track_bench.py targets BENCH --windows WINDOWS.csv --store STORE
    uv run python scripts/kron_dna/track_bench.py score BENCH LABEL=CHECKPOINT [...] --head chiptf [--chunk 131072]
    (AlphaGenome: scripts/kron_dna/track_bench_ag.py, in AlphaGenome's own environment, writes the same files)
    uv run python scripts/kron_dna/track_bench.py report BENCH [--labels REGEX] [--peak-share 0.02]

``targets`` freezes, per window of 131,072 bases, the store's mean log1p signal per 128-base cell and channel
(``target_128.npy`` float16 ``[windows, 1024, T]``) and which channels' sources cover the window (``covered.npy``).
A binned store lives on the genome's 128-base grid, so each window's start is moved down to the grid (under 128
bases) and the moved windows are written to ``BENCH/windows.csv``, rows in the given order.

``score`` and the AlphaGenome script only write predictions, in one form, under ``BENCH/pred/<label>/``:
``tracks_128.npy`` float32 ``[rows, 1024, channels]`` (log1p of predicted signal per cell) and ``index.json`` with
``windows`` (rows of windows.csv) and ``channels`` (the store's channel numbers; AlphaGenome has only those it
measures: same factor, same biosample).

``report`` computes every number from those files. Per channel, pooled over the windows whose source covers it:
Pearson over all cells; Pearson over the channel's **peak cells** (its top ``--peak-share`` of target cells on these
windows) and over the rest; average precision of the prediction at ranking peak cells first. Per label the mean over
channels, with a 95 % interval from resampling whole windows; for each pair of labels, the same on the windows and
channels both have, and the paired difference (peak AP on the shared windows as a point value). A head at cells
finer than 128 bases is averaged per 128-base cell. In-peak Pearson is also split in two (``shared_specific``, each
channel standardised first): ``peak_shared``, how well the cell's mean over channels is predicted over the cells
where any channel peaks (where binding is strong at all), and ``peak_specific``, per channel over its peak cells,
how well the remainder is: the channel-specific residual, which holds factor, cell type, replicate and assay
differences together. A pair's two sides are scored on the same cells (those both predict), each kind's means are
over the channels defined for both, and each bootstrap draw's over those defined for both in that draw. Writes ``BENCH/report.json`` and ``BENCH/channels.csv``.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
import typer

from kron_core.paths import interim_dir
from kron_dna import evalkit as EK
from kron_dna import genome as G
from kron_dna import xheads as X

app = typer.Typer(add_completion=False)
WIN, BIN = 131072, 128
CELLS = WIN // BIN


# ------------------------------------------------------------------------------------------------------- targets

def snap(win: pl.DataFrame, bin: int) -> pl.DataFrame:
    """The windows with each start moved down onto the ``bin``-base grid of the genome's layout (``bases_offset``)."""
    by = pl.col("bases_offset") % bin
    cols = [c for c in ("start", "end", "bases_offset", "context_start", "context_end") if c in win.columns]
    return win.with_columns([(pl.col(c) - by).alias(c) for c in cols])


@app.command()
def targets(bench: Path, windows: Path = typer.Option(...), store: Path = typer.Option(...), name: str = "hg38") -> None:
    """Freeze the targets on the windows, from a binned track store."""
    if (bench / "READY").exists():
        raise typer.BadParameter(f"{bench} is frozen (READY exists)")
    st = X.open_store(store)
    if st.kind != "tracks_binned" or st.bin != BIN:
        raise typer.BadParameter(f"{store}: a track store binned at {BIN} bases is needed, got {st.kind}")
    win = snap(pl.read_csv(windows), BIN)
    assert (win["end"] - win["start"] == WIN).all(), "every window must be 131,072 bases"
    bases = np.memmap(interim_dir("genome", name) / "bases.u8", dtype=np.uint8, mode="r")
    tgt = np.zeros((win.height, CELLS, len(st.ids)), dtype=np.float16)
    cov = np.zeros((win.height, len(st.ids)), dtype=bool)
    for k, a in enumerate(win["bases_offset"].to_list()):
        assert int(bases[a:a + WIN].max()) < 4, f"window {k}: N inside the window after the move to the grid"
        tgt[k] = st.window(a, WIN, WIN)[..., 1]
        cov[k] = st.covered(a, WIN)
    bench.mkdir(parents=True, exist_ok=True)
    win.write_csv(bench / "windows.csv")
    np.save(bench / "target_128.npy", tgt)
    np.save(bench / "covered.npy", cov)
    rec = json.loads((store / "binned.json").read_text())
    (bench / "targets.json").write_text(json.dumps(dict(
        written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), windows_source=str(windows), n_windows=win.height, genome=name,
        store=str(store), identity=st.identity, ids=list(st.ids),
        tracks=[{k: t.get(k) for k in ("id", "experiment", "biosample", "target", "assay")} for t in rec["tracks"]],
        target="per 128-base cell of the genome's grid, the store's mean of log1p(signal)"), indent=1))
    (bench / "READY").touch()
    typer.echo(f"{win.height} windows, {len(st.ids)} channels; {int((~cov).sum())} window-channels not covered by their source")


# --------------------------------------------------------------------------------------------------------- score

@app.command()
def score(bench: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT (a file or run dir)"),
          head: str = typer.Option(..., help="the checkpoint's head trained on the benchmark's store"),
          context: int = typer.Option(1048576, help="bases given to the model, centred on each window"),
          device: str = "cuda", dtype: str = typer.Option("bf16", help="bf16 | fp16 | fp32"),
          chunk: int = typer.Option(0, help="bases per encoder chunk (memory cap; 0: the whole context at once)"),
          limit: int = typer.Option(0, help="the first N windows only (a smoke run; the label gets a suffix)"),
          both_strands: bool = typer.Option(True, "--both-strands/--one-strand", help="also run each window's reverse "
                                            "complement and average the two predictions as log1p signal")) -> None:
    """KronGenome's head on every window: predictions in the benchmark's form, under pred/<label>/."""
    if not (bench / "READY").exists():
        raise typer.BadParameter(f"{bench} has no frozen targets (run targets first)")
    if context < WIN or (context - WIN) % (2 * BIN):
        raise typer.BadParameter(f"--context must be {WIN} plus a multiple of {2 * BIN}")
    meta = json.loads((bench / "targets.json").read_text())
    st = X.open_store(meta["store"])
    if st.identity != meta["identity"]:
        raise typer.BadParameter("the store changed since the targets were frozen")
    win = pl.read_csv(bench / "windows.csv")
    if limit:
        win = win.head(limit)
    src = interim_dir("genome", meta["genome"])
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    contigs = pl.read_parquet(src / "contigs.parquet")
    dev, flank, t = torch.device(device), (context - WIN) // 2, len(st.ids)
    for item in checkpoints:
        label, where = item.split("=", 1)
        label += f"__first{limit}" if limit else ""
        out = bench / "pred" / label
        if (out / "index.json").exists():
            raise typer.BadParameter(f"{out} exists; choose another label")
        model, state = G.load_checkpoint(where)
        if head not in [h[0] for h in model.config.xheads]:
            raise typer.BadParameter(f"{label}: no head {head} (heads {[h[0] for h in model.config.xheads]})")
        got = (((state.get("run_record") or {}).get("xheads") or {}).get("stores") or {}).get(head, {})
        if got.get("ids") is not None and list(got["ids"])[:t] != list(st.ids):
            raise typer.BadParameter(f"{label}: head {head} was trained on other channels than the benchmark's store")
        if chunk and not EK.capped_ok(model):
            raise typer.BadParameter(f"{label}: --chunk needs a v2/v2l core without learned chunking")
        model = model.to(dev).eval()
        model.x_active = {head}
        model.x_span = (flank, flank + WIN)
        consts = st.consts(dev)
        swap = torch.as_tensor(np.asarray(st.swap)).to(dev)
        unit = 2 ** model.config.n_down
        pred = np.zeros((win.height, CELLS, t), dtype=np.float32)
        t0 = time.time()

        def run(seq: torch.Tensor) -> torch.Tensor:                  # [CELLS, t] log1p signal, the window's cells
            seg = torch.zeros(1, context // unit, dtype=torch.long, device=dev)
            ctx = torch.zeros(1, dtype=torch.long, device=dev) if model.config.n_contexts > 0 else None
            with torch.no_grad(), EK.autocast(dev, dtype):
                if chunk:
                    EK.forward_capped(model, seq, ctx, (flank, flank + WIN), chunk)
                else:
                    model(seq[None], seg, ctx)
            p = model.last_x[head][0].float()[:, :t]                   # the primary genome's channels come first
            if p.shape[0] % CELLS:
                raise typer.BadParameter(f"{label}: head {head} gives {p.shape[0]} cells per window, no multiple of {CELLS}")
            return pool_cells(X.signal_of(F.softplus(p), consts[1], consts[2]))

        for k, r in enumerate(win.iter_rows(named=True)):
            codes = X_codes(contigs, bases, r["chrom"], r["start"] - flank, r["end"] + flank)
            p = run(torch.from_numpy(codes).to(dev))
            if both_strands:                                         # equal flanks: the reversed context is the same bases
                q = run(torch.from_numpy(G.reverse_complement(codes)).to(dev)).flip(0)[:, swap]
                p = (p + q) / 2
            pred[k] = p.cpu().numpy()
            if k % 16 == 0:
                typer.echo(f"{label}: window {k + 1}/{win.height}, {time.time() - t0:.0f} s")
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "tracks_128.npy", pred)
        (out / "index.json").write_text(json.dumps(dict(
            label=label, kind="KronGenome", source=str(where), head=head, step=int(state.get("step", -1)), context=context,
            windows=list(range(win.height)), channels=list(range(t)), dtype=dtype, chunk=chunk, both_strands=both_strands,
            commit=((state.get("run_record") or {}).get("source") or {}).get("commit"),
            seconds=round(time.time() - t0, 1)), indent=1))
        typer.echo(f"{label}: {win.height} windows in {time.time() - t0:.0f} s -> {out}")
        del model
        torch.cuda.empty_cache() if dev.type == "cuda" else None


def pool_cells(x: torch.Tensor) -> torch.Tensor:
    """A head's log1p signal ``[n * 1024, T]`` at cells finer than 128 bases as ``[1024, T]``: the mean over each
    128-base cell, as the targets are means of log1p signal over the cell."""
    return x.reshape(CELLS, x.shape[0] // CELLS, x.shape[1]).mean(1)


def X_codes(contigs: pl.DataFrame, bases: np.ndarray, chrom: str, lo: int, hi: int) -> np.ndarray:
    """Bases ``lo:hi`` of ``chrom`` as codes 0..3, 4 (N) outside every contig."""
    out = np.full(hi - lo, 4, dtype=np.uint8)
    c = contigs.filter((pl.col("chrom") == chrom) & (pl.col("end") > lo) & (pl.col("start") < hi))
    for s, e, off in c.select("start", "end", "offset").iter_rows():
        a, b = max(s, lo), min(e, hi)
        out[a - lo:b - lo] = bases[off + (a - s):off + (b - s)]
    return out


# -------------------------------------------------------------------------------------------------------- report

def moments(x: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Per window and channel the sums Pearson needs over the cells where ``m`` is set: ``[windows, channels, 6]``
    (n, sum x, sum y, sum xx, sum yy, sum xy), float64. ``x``, ``y``, ``m`` ``[windows, cells, channels]``."""
    x, y, m = x.astype(np.float64), y.astype(np.float64), m.astype(np.float64)
    return np.stack([m.sum(1), (x * m).sum(1), (y * m).sum(1), (x * x * m).sum(1), (y * y * m).sum(1), (x * y * m).sum(1)], -1)


def pearson_from(s: np.ndarray) -> np.ndarray:
    """Pearson from summed moments ``[..., 6]``; NaN where a side has no variance or under three cells."""
    n = np.maximum(s[..., 0], 1)
    cov = s[..., 5] - s[..., 1] * s[..., 2] / n
    vx, vy = s[..., 3] - s[..., 1] ** 2 / n, s[..., 4] - s[..., 2] ** 2 / n
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(vx * vy)
    return np.where((s[..., 0] >= 3) & (vx > 1e-12) & (vy > 1e-12), r, np.nan)


def average_precision(score: np.ndarray, hit: np.ndarray) -> float:
    """AP of ``score`` at ranking the cells of ``hit`` first (ties in the order of a stable sort); NaN with no hit."""
    if not hit.any():
        return float("nan")
    h = hit[np.argsort(-score, kind="stable")]
    return float((np.cumsum(h)[h] / (np.flatnonzero(h) + 1)).mean())


def peak_cells(target: np.ndarray, covered: np.ndarray, share: float) -> np.ndarray:
    """``[windows, cells, channels]`` bool: per channel, its top ``share`` of target cells over the windows that
    cover it (at least one cell; a channel flat on these windows has none)."""
    out = np.zeros(target.shape, dtype=bool)
    for c in range(target.shape[-1]):
        v = target[covered[:, c], :, c].astype(np.float32)
        if v.size and v.max() > v.min():
            k = max(1, int(share * v.size))
            thr = np.partition(v.ravel(), -k)[-k]
            out[:, :, c] = (target[:, :, c] >= max(thr, np.nextafter(v.min(), np.inf))) & covered[:, c][:, None]
    return out


def shared_specific(p: np.ndarray, y: np.ndarray, ok: np.ndarray) -> tuple[tuple, tuple]:
    """Where a peak is strong, apart from which channel is strong there. Each channel of ``p`` and of ``y``
    ``[windows, cells, channels]`` is standardised over its ``ok`` cells (so units and channel scales drop out); a
    cell's ``shared`` part is the mean over its ok channels ``[windows, cells, 1]``, its ``specific`` part the rest.
    Returns ``(shared p, shared y), (specific p, specific y)``."""
    m = ok.astype(np.float32)
    n = np.maximum(m.sum((0, 1)), 1)

    def z(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32)
        mu = (x * m).sum((0, 1), dtype=np.float64) / n
        sd = np.sqrt(np.maximum((((x - mu.astype(np.float32)) ** 2) * m).sum((0, 1), dtype=np.float64) / n, 1e-12))
        return ((x - mu.astype(np.float32)) / sd.astype(np.float32)) * m
    zp, zy = z(p), z(y)
    k = np.maximum(m.sum(2, keepdims=True), 1)
    sp, sy = zp.sum(2, keepdims=True) / k, zy.sum(2, keepdims=True) / k
    return (sp, sy), (zp - sp, zy - sy)


def mean_ci(stats: dict, n_boot: int, seed: int) -> tuple[dict, dict]:
    """The mean over channels of each Pearson in ``stats`` (``{name: [windows, channels, 6]}``) and its 95 % interval
    from resampling whole windows; a channel undefined in a draw is left out of that draw's mean. Also the draws."""
    n = next(iter(stats.values())).shape[0]
    cnt = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), n_boot).astype(np.float64)     # [n_boot, windows]
    out, draws = {}, {}
    for k, s in stats.items():
        d = np.nanmean(pearson_from((cnt @ s.reshape(n, -1)).reshape(n_boot, *s.shape[1:])), 1)
        draws[k] = d
        out[k] = dict(value=float(np.nanmean(pearson_from(s.sum(0)))), ci=[float(v) for v in np.nanpercentile(d, [2.5, 97.5])])
    return out, draws


def paired_ci(sa: dict, sb: dict, n_boot: int, seed: int) -> dict:
    """Two sources' stats over the same windows, channels and cells (:func:`mean_ci`'s ``stats``): per kind the two
    means over the channels defined for **both**, their difference and its 95 % interval from resampling whole
    windows, each draw's means over the channels both have defined in that draw."""
    n = next(iter(sa.values())).shape[0]
    cnt = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), n_boot).astype(np.float64)
    out = {}
    for k in sa:
        ra, rb = pearson_from(sa[k].sum(0)), pearson_from(sb[k].sum(0))
        both = np.isfinite(ra) & np.isfinite(rb)
        da, db = (pearson_from((cnt @ s_[k].reshape(n, -1)).reshape(n_boot, *s_[k].shape[1:])) for s_ in (sa, sb))
        ok = np.isfinite(da) & np.isfinite(db)
        with np.errstate(invalid="ignore"):
            d = np.where(ok, da - db, 0.0).sum(1) / np.where(ok.sum(1) > 0, ok.sum(1), np.nan)
        va, vb = (float(r[both].mean()) if both.any() else float("nan") for r in (ra, rb))
        out[k] = dict(a=va, b=vb, diff=va - vb, channels=int(both.sum()),
                      ci=[float(v) for v in np.nanpercentile(d, [2.5, 97.5])] if np.isfinite(d).any() else [float("nan")] * 2)
    return out


@app.command()
def report(bench: Path, labels: str = typer.Option("", help="a regex: only these labels under pred/"),
           peak_share: float = typer.Option(0.02, help="a channel's peak cells: its top share of target cells"),
           n_boot: int = 1000, seed: int = 0) -> None:
    """Every number from the saved predictions and the frozen targets."""
    tgt = np.load(bench / "target_128.npy").astype(np.float32)
    cov = np.load(bench / "covered.npy")
    meta = json.loads((bench / "targets.json").read_text())
    peak = peak_cells(tgt, cov, peak_share)
    preds = {}
    for d in sorted((bench / "pred").iterdir()):
        if (d / "index.json").exists() and (not labels or re.search(labels, d.name)):
            ix = json.loads((d / "index.json").read_text())
            preds[d.name] = (np.asarray(ix["windows"]), np.asarray(ix["channels"]), np.load(d / "tracks_128.npy"))
    if not preds:
        raise typer.BadParameter(f"no predictions under {bench / 'pred'}" + (f" match {labels!r}" if labels else ""))

    def stats_of(name: str, rows: np.ndarray, chans: np.ndarray, also: str = "") -> dict:
        """``also``: a second label, only the cells it predicts too are used (a pair's two sides on the same cells)."""
        w, c, p = preds[name]
        p = p[np.searchsorted(w, rows)][:, :, np.searchsorted(c, chans)]
        y, ok, pk = tgt[rows][:, :, chans], cov[rows][:, chans][:, None, :], peak[rows][:, :, chans]
        ok = np.broadcast_to(ok, y.shape) & np.isfinite(p)
        if also:
            w2, c2, p2 = preds[also]
            ok = ok & np.isfinite(p2[np.searchsorted(w2, rows)][:, :, np.searchsorted(c2, chans)])
        p = np.nan_to_num(p)
        (sp, sy), (dp, dy) = shared_specific(p, y, ok)
        return dict(all=moments(p, y, ok), peak=moments(p, y, ok & pk), rest=moments(p, y, ok & ~pk),
                    peak_shared=moments(sp, sy, (ok & pk).any(2, keepdims=True)),
                    peak_specific=moments(dp, dy, ok & pk)), (p, pk, ok)

    res = dict(bench=str(bench), store=meta["store"], peak_share=peak_share, n_boot=n_boot, seed=seed, labels={}, pairs={})
    per_channel = []
    for name, (w, c, _) in preds.items():
        st, (p, pk, ok) = stats_of(name, w, c)
        summ, _ = mean_ci(st, n_boot, seed)
        ap = np.array([average_precision(p[:, :, j][ok[:, :, j]], pk[:, :, j][ok[:, :, j]]) for j in range(len(c))])
        summ["peak_ap"] = dict(value=float(np.nanmean(ap)))
        res["labels"][name] = dict(windows=len(w), channels=len(c), **summ)
        rs = {k: pearson_from(s.sum(0)) for k, s in st.items()}
        typer.echo(f"  in peaks, shared {summ['peak_shared']['value']:.3f}, specific {summ['peak_specific']['value']:.3f}")
        per_channel += [dict(label=name, channel=int(ch), id=meta["ids"][ch], pearson=float(rs["all"][j]),
                             pearson_peak=float(rs["peak"][j]), pearson_rest=float(rs["rest"][j]), peak_ap=float(ap[j]))
                        for j, ch in enumerate(c)]
        typer.echo(f"{name}: {len(w)} windows, {len(c)} channels; Pearson {summ['all']['value']:.3f} "
                   f"[{summ['all']['ci'][0]:.3f}, {summ['all']['ci'][1]:.3f}], in peaks {summ['peak']['value']:.3f}, "
                   f"outside {summ['rest']['value']:.3f}; peak AP {summ['peak_ap']['value']:.3f}")
    names = list(preds)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rows = np.intersect1d(preds[a][0], preds[b][0])
            chans = np.intersect1d(preds[a][1], preds[b][1])
            if not len(rows) or not len(chans):
                continue
            (sa, xa), (sb, xb) = stats_of(a, rows, chans, also=b), stats_of(b, rows, chans, also=a)
            ok = xa[2]                                           # the cells both sources predict: the same for both
            pc = paired_ci(sa, sb, n_boot, seed)
            pair = dict(windows=len(rows), channels=pc["all"]["channels"])
            for k, v in pc.items():
                pair[k] = {a: v["a"], b: v["b"], "diff": v["diff"], "ci": v["ci"], "channels": v["channels"]}
            aps = np.array([[average_precision(x[0][:, :, j][ok[:, :, j]], xa[1][:, :, j][ok[:, :, j]]) for x in (xa, xb)]
                            for j in range(len(chans))])
            fin = np.isfinite(aps).all(1) if len(aps) else np.zeros(0, bool)
            ap_a, ap_b = (float(v) for v in aps[fin].mean(0)) if fin.any() else (float("nan"),) * 2
            pair["peak_ap"] = {a: ap_a, b: ap_b, "diff": ap_a - ap_b, "channels": int(fin.sum())}
            res["pairs"][f"{a} minus {b}"] = pair
            typer.echo(f"{a} minus {b} ({len(rows)} windows, {pair['channels']} channels): " + "; ".join(
                f"{k} {pair[k][a]:.3f} vs {pair[k][b]:.3f}, {pair[k]['diff']:+.3f} [{pair[k]['ci'][0]:+.3f}, {pair[k]['ci'][1]:+.3f}]"
                for k in ("all", "peak", "rest", "peak_shared", "peak_specific")) + f"; peak AP {ap_a:.3f} vs {ap_b:.3f}")
    (bench / "report.json").write_text(json.dumps(res, indent=1))
    pl.DataFrame(per_channel).write_csv(bench / "channels.csv")


if __name__ == "__main__":
    app()
