"""Does the model get the direction of a strain's difference from the reference right? For strain genomes that are
the reference's bases with the strain's variants written in (``prep_variant_genome.py``; same layout), with a track
measured per strain in the reference strain's units (one shared channel).

    uv run python scripts/kron_dna/strain_direction.py windows OUT --reference GENOME --split SPLIT.u8 --store NAME
        [--n 256] [--seed 0] [--held-code 4]
    uv run python scripts/kron_dna/strain_direction.py predict OUT LABEL=CHECKPOINT --head HEAD --channel K
        --store NAME --genome REFERENCE --genome STRAIN [...] [--context 1048576]
    uv run python scripts/kron_dna/strain_direction.py report OUT LABEL --store NAME --reference GENOME [--strain ...]

``windows`` draws 131,072-base windows on the store's 128-base grid, wholly inside the reference's held-out regions
and one contig, with at least ``--min-active`` cells where the reference's own track is above ``--active``. Nothing of
a model enters the choice. ``predict`` writes, per genome, the head's log1p signal per cell ``[windows, 1024]``.
``report``, per strain: the Pearson correlation, over active cells, of the predicted difference (strain minus
reference, from the two sequences) with the measured one (the strain's track minus the reference's), next to the
control: the same predicted difference against the measured difference of every OTHER strain (the mean). Strains
share variants and every strain's track shares what is technical in the reference's, so the control is not zero; what
counts is matched above control, with a 95 % interval from resampling windows. Also the share of strongly different
cells (|measured difference| above ``--strong``) whose predicted difference has the measured sign, on cells where
the prediction moves at all.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import typer

from kron_core.paths import interim_dir

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
WIN = 131072
BIN = 128


def cells_of(genome: str, store: str) -> np.ndarray:
    """The store's log1p cell means ``[cells, T]`` (float16, read-only)."""
    d = interim_dir("tracks", genome) / store
    n = json.loads((d / "binned.json").read_text())["cells"]
    return np.memmap(d / "log1p.f16", dtype=np.float16, mode="r").reshape(n, -1)


def window_cells(x: np.ndarray, offsets: np.ndarray, channel: int = 0) -> np.ndarray:
    """``[windows, WIN / BIN]`` float32: the cells of each window starting at a global base offset."""
    return np.stack([np.asarray(x[o // BIN:o // BIN + WIN // BIN, channel], dtype=np.float32) for o in offsets])


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


def direction_scores(pred: dict, meas: dict, reference: str, active: float = float(np.log1p(0.5)), strong: float = 0.5,
                     n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """One row per strain from ``pred`` and ``meas`` (genome -> ``[windows, cells]`` log1p), see the module text."""
    strains = [g for g in pred if g != reference]
    dp = {g: pred[g] - pred[reference] for g in strains}
    dm = {g: meas[g] - meas[reference] for g in meas if g != reference}
    rng = np.random.default_rng(seed)
    n_win = pred[reference].shape[0]
    draws = rng.integers(0, n_win, size=(n_boot, n_win))
    rows = []
    for g in strains:
        ok = (meas[reference] > active) | (meas[g] > active)
        others = [t for t in dm if t != g]

        def gap(idx):
            m = ok[idx]
            r = pearson(dp[g][idx][m], dm[g][idx][m])
            c = [pearson(dp[g][idx][m], dm[t][idx][m]) for t in others]
            return r, (float(np.mean(c)) if c else float("nan"))
        r, c = gap(np.arange(n_win))
        boot = np.array([np.subtract(*gap(i)) for i in draws]) if others and n_boot else np.array([np.nan])
        big = ok & (np.abs(dm[g]) > strong) & (dp[g] != 0)
        moved = np.abs(dp[g][ok])
        rows.append(dict(strain=g, active_cells=int(ok.sum()), pearson_matched=r, pearson_other_strains=c,
                         matched_minus_control=r - c, ci_low=float(np.nanpercentile(boot, 2.5)),
                         ci_high=float(np.nanpercentile(boot, 97.5)), strong_cells=int(big.sum()),
                         sign_right=float((np.sign(dp[g][big]) == np.sign(dm[g][big])).mean()) if big.any() else float("nan"),
                         mean_abs_predicted=float(moved.mean()) if moved.size else float("nan"),
                         mean_abs_measured=float(np.abs(dm[g][ok]).mean()) if ok.any() else float("nan")))
    return rows


def draw_windows(contigs: pl.DataFrame, split: np.ndarray, ref_cells: np.ndarray, n: int, seed: int, held_code: int,
                 active: float, min_active: int, tries: int = 200000) -> pl.DataFrame:
    """Grid-aligned windows inside one contig, wholly of ``held_code``, with enough active reference cells; disjoint."""
    rng = np.random.default_rng(seed)
    rows = [r for r in contigs.iter_rows(named=True) if r["end"] - r["start"] >= WIN]
    size = np.array([r["end"] - r["start"] for r in rows], dtype=np.float64)
    out, taken = [], set()
    for _ in range(tries):
        if len(out) == n:
            break
        r = rows[int(rng.choice(len(rows), p=size / size.sum()))]
        lo = -(-r["offset"] // BIN) * BIN
        hi = (r["offset"] + r["end"] - r["start"] - WIN) // BIN * BIN
        if hi < lo:
            continue
        off = lo + int(rng.integers(0, (hi - lo) // WIN + 1)) * WIN
        if off > hi or off in taken or not (split[off:off + WIN] == held_code).all():
            continue
        if int((ref_cells[off // BIN:off // BIN + WIN // BIN] > active).sum()) < min_active:
            continue
        taken.add(off)
        out.append(dict(window_id=f"w{len(out):04d}", chrom=r["chrom"], start=r["start"] + off - r["offset"],
                        end=r["start"] + off - r["offset"] + WIN, bases_offset=off))
    return pl.DataFrame(out)


@app.command()
def windows(out: Path, reference: str = typer.Option(...), split: Path = typer.Option(...), store: str = typer.Option(...),
            n: int = 256, seed: int = 0, held_code: int = 4, channel: int = 0,
            active: float = float(np.log1p(0.5)), min_active: int = 32) -> None:
    """Draw and freeze the windows (``OUT/windows.csv``, ``OUT/windows.json``)."""
    if (out / "windows.csv").exists():
        raise typer.BadParameter(f"{out} has windows already; they are frozen")
    contigs = pl.read_parquet(interim_dir("genome", reference) / "contigs.parquet")
    sp = np.memmap(split, dtype=np.uint8, mode="r")
    win = draw_windows(contigs, sp, cells_of(reference, store)[:, channel], n, seed, held_code, active, min_active)
    out.mkdir(parents=True, exist_ok=True)
    win.write_csv(out / "windows.csv")
    (out / "windows.json").write_text(json.dumps(dict(reference=reference, split=str(split), store=store, n=win.height,
                                                      seed=seed, held_code=held_code, active=active,
                                                      min_active=min_active, channel=channel), indent=1))
    typer.echo(f"{win.height} windows -> {out / 'windows.csv'}")


def codes_at(bases: np.ndarray, contigs: pl.DataFrame, chrom: str, off: int, lo: int, hi: int) -> np.ndarray:
    """Base codes of global offsets ``lo:hi`` around a window at ``off`` on ``chrom``; outside its contig: N (4)."""
    r = contigs.filter((pl.col("chrom") == chrom) & (pl.col("offset") <= off)
                       & (pl.col("offset") + pl.col("end") - pl.col("start") > off)).row(0, named=True)
    a, b = max(lo, r["offset"]), min(hi, r["offset"] + r["end"] - r["start"])
    seq = np.full(hi - lo, 4, dtype=np.int64)
    seq[a - lo:b - lo] = bases[a:b]
    return seq


def to_cells(sig: np.ndarray, cells: int) -> np.ndarray:
    """A head's log1p signal per output position, as the store's ``cells`` cells of the window: itself when the head
    gives one value per cell, else the log1p of the mean linear signal over the positions of each cell (a head at
    32-base cells against windows drawn on the 128-base grid)."""
    if sig.shape[0] == cells:
        return sig
    if sig.shape[0] % cells:
        raise ValueError(f"{sig.shape[0]} values per window do not divide into {cells} cells")
    return np.log1p(np.expm1(sig.astype(np.float64)).clip(min=0).reshape(cells, -1).mean(1)).astype(np.float32)


def head_on_window(model, seq, ctx, span: tuple[int, int], head: str, channel: int, chunk: int = 0):
    """The head's raw outputs for one channel on bases ``span`` of the window ``seq`` (``[L]`` base codes), as
    ``[positions]``. ``chunk`` 0: one forward pass with ``model.x_span = span``. Otherwise the encoder runs ``chunk``
    bases at a time (``evalkit.forward_capped``, equal to the whole pass up to round-off), which fits a megabase
    window on an 11 GB card: one whole pass at 1 Mb ran out of memory there (job 7012839, 24 Dec)."""
    import torch

    from kron_dna import evalkit as EK
    if chunk:
        last = EK.forward_capped(model, seq, ctx, span, chunk)
    else:
        keep, model.x_span = model.x_span, span
        try:
            model(seq[None], torch.zeros(1, seq.shape[-1] // 2 ** model.config.n_down, dtype=torch.long,
                                         device=seq.device), ctx)
        finally:
            model.x_span = keep
        last = model.last_x
    return last[head][0].float()[:, channel]


@app.command()
def predict(out: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT"),
            head: str = typer.Option(...), channel: int = typer.Option(..., help="the head's output channel of the track"),
            store: str = typer.Option(..., help="the store's name under each genome (its constants are the reference's)"),
            genome: list[str] = typer.Option(..., help="the reference first, then each strain"),
            context: int = 1048576, device: str = "cuda", dtype: str = "bf16",
            context_id: int = typer.Option(0, help="the species id the run gave these genomes (the third field of "
                                           "its --genome spec; 0: the primary's)"),
            chunk: int = typer.Option(0, help="run the encoder this many bases at a time (head_on_window), for a "
                                              "megabase context on an 11 GB card; 0: one forward pass")) -> None:
    """The head's log1p signal per cell on every window, from each genome's own bases."""
    import torch
    import torch.nn.functional as F

    from kron_dna import evalkit as EK
    from kron_dna import genome as G
    from kron_dna import xheads as X
    win = pl.read_csv(out / "windows.csv")
    dev = torch.device(device)
    flank = (context - WIN) // 2
    st = X.open_store(interim_dir("tracks", genome[0]) / store)
    consts = st.consts(dev)
    for item in checkpoints:
        label, where = item.split("=", 1)
        dst = out / "pred" / label
        model, state = G.load_checkpoint(where)
        model = model.to(dev).eval()
        model.x_active = {head}
        model.x_span = (flank, flank + WIN)
        dst.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        for g in genome:
            if (dst / f"{g}.npy").exists():
                continue
            src = interim_dir("genome", g)
            bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
            contigs = pl.read_parquet(src / "contigs.parquet")
            got = np.zeros((win.height, WIN // BIN), dtype=np.float32)
            for k, r in enumerate(win.iter_rows(named=True)):
                off = int(r["bases_offset"])
                seq = torch.from_numpy(codes_at(bases, contigs, r["chrom"], off, off - flank, off + WIN + flank)).to(dev)
                ctx = torch.full((1,), context_id, dtype=torch.long, device=dev) if model.config.n_contexts > 0 else None
                with torch.no_grad(), EK.autocast(dev, dtype):
                    p = head_on_window(model, seq, ctx, (flank, flank + WIN), head, channel, chunk)
                if p.shape[0] % (WIN // BIN):
                    raise typer.BadParameter(f"head {head} gives {p.shape[0]} values per window, not a multiple of "
                                             f"{WIN // BIN} cells")
                got[k] = to_cells(X.signal_of(F.softplus(p), consts[1][0], consts[2][0]).cpu().numpy(), WIN // BIN)
            np.save(dst / f"{g}.npy", got)
            typer.echo(f"{label} {g}: {win.height} windows, {time.time() - t0:.0f} s")
        (dst / "index.json").write_text(json.dumps(dict(label=label, source=str(where), step=int(state.get("step", -1)),
                                                        head=head, channel=channel, store=store, genomes=genome,
                                                        context=context, dtype=dtype, context_id=context_id), indent=1))
        del model


@app.command()
def report(out: Path, label: str, store: str = typer.Option(...), reference: str = typer.Option(...),
           strain: list[str] = typer.Option(None, help="the strains to report (default: every predicted one)"),
           control: list[str] = typer.Option(None, help="further strains whose measured difference serves as control"),
           channel: int = 0, strong: float = 0.5, n_boot: int = 1000,
           active: float = typer.Option(None, help="a cell counts where the reference's or the strain's track is "
                                                   "above this (default: what the windows were frozen with)")) -> None:
    """The table (``OUT/pred/LABEL/direction.csv``) and its lines."""
    win = pl.read_csv(out / "windows.csv")
    offs = win["bases_offset"].to_numpy()
    dst = out / "pred" / label
    have = [p.stem for p in sorted(dst.glob("*.npy"))]
    use = [reference] + [g for g in (strain or have) if g != reference]
    pred = {g: np.load(dst / f"{g}.npy") for g in use}
    meas = {g: window_cells(cells_of(g, store), offs, channel) for g in dict.fromkeys(use + list(control or []))}
    if active is None:
        active = json.loads((out / "windows.json").read_text())["active"]
    res = pl.DataFrame(direction_scores(pred, meas, reference, active=active, strong=strong, n_boot=n_boot))
    res.write_csv(dst / "direction.csv")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3):
        typer.echo(str(res))


if __name__ == "__main__":
    app()
