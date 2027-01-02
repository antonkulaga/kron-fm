"""A track head scored on people's own genomes: does the model read from a person's two haplotypes what makes that
person's track differ from another person's, on windows no training window was ever drawn from?

    uv run python scripts/kron_dna/donor_score.py targets BENCH --store STORE --panel PANEL --split TABLE
        [--part validation] [--people 0] [--windows 128] [--chroms chr8,chr9]
    uv run python scripts/kron_dna/donor_score.py score BENCH LABEL=CHECKPOINT [...] --head atacrest
        [--context 131072] [--chunk 0] [--dtype fp32]
    uv run python scripts/kron_dna/donor_score.py report BENCH [--labels REGEX]

**The people.** A head's store may hold experiments on cell lines of people whose phased genomes are in a haplotype
panel (``kron_dna.donors``). ``targets`` takes the people of one part of a donor split table (``--part``) who have a
channel in ``STORE``, and freezes, on fixed windows of the held-out chromosomes (``--chroms``; tiles on the 128-base
grid, without an unknown base, with a site of the panel, covered by every such channel), each channel's measured mean
log1p signal per 128-base cell.

**The inputs.** ``score`` runs the model on each window several times: on the reference; on the reference once
more (the kernels are not bit-repeatable: the difference of the two is the floor every other difference is read
against); and on each person's own two haplotypes (the panel's single-base alleles written into the reference, both
haplotypes as one input, 0.5 + 0.5 at a heterozygous position, as ``genome-train --donor-draw`` shows a donor
window). Both strands are run and averaged unless ``--one-strand``. No repeat channel is fed, as in
``track_bench.py``.

**The readouts.** A person held out whole has a channel the head never trained: its readout row is untrained, and a
score read through it says nothing. So every prediction is saved through two readouts: column 0, the **shared
readout**, the mean of the predicted log1p signal over the head's trained channels of the split's *training* people
(the same assay on the same kind of cell line, other people); then each scored channel's own row, marked untrained
where the store the checkpoint trained on does not observe it. Saved under ``BENCH/pred/<label>/``:
``tracks_128.npy`` float32 ``[windows, inputs, cells, 1 + channels]``.

**The numbers** (``report``; everything from the saved files, at 128 bases):

* *Pearson* per scored channel between its measured track and the prediction on the reference, on the person's own
  haplotypes, and on another person's haplotypes (the mean over the other people scored); the mean over channels,
  the paired differences, and for scale the difference between the two reference runs. Intervals: whole windows
  resampled.
* *The person-specific part.* Per cell, a person's measured track (each channel standardised over all cells first)
  minus the mean over the people scored, against the same for the prediction's change (own haplotypes minus
  reference). One Pearson over all cells and people (``matched``), per person, over the peak cells (the top
  ``--peak-share`` of cells by the people's mean measured signal), and with the predictions given to the wrong
  people (``shifted``: person p read against person p + s). Both sides are centred across the same people, so the
  shifted covariances sum with the matched one to zero: with no knowledge of a person all of them scatter around
  zero, and a matched value that stands apart from the shifted ones' scatter and from zero is the reading.
  For two labels scored on the same windows (two arms of a tuning run), the difference of their matched values,
  the windows resampled together (``pairs`` in report.json).

A readout through the scored channels' own rows is reported only for channels the checkpoint trained
(``--part train``: people whose track trained on the reference elsewhere, scored where it never trained).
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
from kron_dna import alleles as AL
from kron_dna import donors as DN
from kron_dna import evalkit as EK
from kron_dna import genome as G
from kron_dna import xheads as X

app = typer.Typer(add_completion=False)
BIN = 128
FIXED = ("reference", "reference again")          # the inputs before the people's


# ------------------------------------------------------------------------------------------------------ shared

def layout(name: str):
    """The genome's folder, its contigs and the fingerprint of its layout."""
    src = interim_dir("genome", name)
    idx = pl.read_parquet(src / "contigs.parquet")
    return src, idx, G.layout_fingerprint(idx["chrom"], idx["start"], idx["end"], idx["offset"])


def open_sites(panel: Path, idx: pl.DataFrame, chroms: list[str], fingerprint: str) -> AL.AlleleSites:
    """The panel's sites on ``chroms`` only, none dropped as held out (training drops these chromosomes; here they
    are the ones scored)."""
    return AL.AlleleSites(panel, idx.filter(pl.col("chrom").is_in(chroms)).select("chrom", "start", "end", "offset"),
                          set(), 0, 1, fingerprint)


def people_of(sites: AL.AlleleSites, panel: Path, store, split: Path, part: str) -> DN.DonorDraw:
    """Who of ``part`` of the split has a channel in ``store``."""
    names = (Path(panel) / "samples.txt").read_text().split()
    table = Path(store.path) / "samples.json"
    if not table.exists():
        raise typer.BadParameter(f"{store.path} has no samples.json: nothing says whose experiment a channel is")
    return DN.DonorDraw(sites, names, list(store.ids), json.loads(table.read_text())["channels"],
                        DN.part_of(split, part))


def person_codes(contigs: pl.DataFrame, bases: np.ndarray, sites: AL.AlleleSites | None, chrom: str, lo: int,
                 hi: int, hap: int | None = None) -> np.ndarray:
    """Bases ``lo:hi`` of ``chrom`` as codes 0..3, 4 (N) outside every contig; with ``hap``, that haplotype's alleles
    written in, contig by contig (a context may reach past a contig's end, where the layout holds other bases)."""
    out = np.full(hi - lo, 4, dtype=np.uint8)
    c = contigs.filter((pl.col("chrom") == chrom) & (pl.col("end") > lo) & (pl.col("start") < hi))
    for s, e, off in c.select("start", "end", "offset").iter_rows():
        a, b = max(s, lo), min(e, hi)
        piece = np.array(bases[off + (a - s):off + (b - s)], dtype=np.uint8)
        if hap is not None:
            sites.apply(piece, off + (a - s), hap)
        out[a - lo:b - lo] = piece
    return out


# ------------------------------------------------------------------------------------------------------- targets

@app.command()
def targets(bench: Path, store: Path = typer.Option(..., help="a pre-binned track store that observes the people's channels"),
            panel: Path = typer.Option(..., help="the haplotype panel (an allele-site store with genotypes)"),
            split: Path = typer.Option(..., help="the donor split table (sample_1000g, split)"),
            part: str = typer.Option("validation", help="the part of the split whose people are scored"),
            people: int = typer.Option(0, help="at most this many people, drawn by --seed (0: all)"),
            windows: int = typer.Option(128, help="windows, drawn by --seed among the tiles that qualify"),
            window: int = typer.Option(131072, help="bases per window"),
            chroms: str = typer.Option("chr8,chr9", help="the chromosomes scored: the run's held-out ones"),
            seed: int = 0, name: str = "hg38") -> None:
    """Freeze the windows, the people and their measured tracks."""
    if (bench / "READY").exists():
        raise typer.BadParameter(f"{bench} is frozen (READY exists)")
    st = X.open_store(store)
    if st.kind != "tracks_binned" or BIN % st.bin or window % BIN:
        raise typer.BadParameter(f"{store}: a track store binned at a divisor of {BIN} bases is needed, and a window "
                                 f"of whole {BIN}-base cells")
    held = [c for c in chroms.split(",") if c]
    src, idx, fp = layout(name)
    sites = open_sites(panel, idx, held, fp)
    who = people_of(sites, panel, st, split, part)
    if not who.names:
        raise typer.BadParameter(f"no channel of {store} is of a person of the split's {part} part")
    rng = np.random.default_rng(seed)
    kept = np.arange(len(who.names))
    if people and people < len(kept):
        kept = np.sort(rng.choice(len(kept), people, replace=False))
    chan = np.flatnonzero(np.isin(who.of, kept))
    person_of = [int(np.searchsorted(kept, who.of[c])) for c in chan]
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    tiles = []
    for r in idx.filter(pl.col("chrom").is_in(held)).sort("offset").iter_rows(named=True):
        a = -(-r["offset"] // BIN) * BIN
        while a + window <= r["offset"] + r["end"] - r["start"]:
            tiles.append((r["chrom"], r["start"] + a - r["offset"], a))
            a += window
    chosen, why = [], dict(unknown_base=0, not_covered=0, no_site=0)
    for k in rng.permutation(len(tiles)):
        chrom, start, a = tiles[int(k)]
        lo, hi = (int(v) for v in np.searchsorted(sites.offset, [a, a + window]))
        if int(np.asarray(bases[a:a + window]).max()) >= 4:
            why["unknown_base"] += 1
        elif not st.covered(a, window)[chan].all():
            why["not_covered"] += 1
        elif hi == lo:
            why["no_site"] += 1                           # nobody's sequence is known here
        else:
            chosen.append((chrom, start, a, hi - lo))
            if len(chosen) == windows:
                break
    if len(chosen) < windows:
        raise typer.BadParameter(f"only {len(chosen)} of {len(tiles)} tiles qualify ({why}); asked for {windows}")
    chosen.sort(key=lambda v: v[2])
    cells, per = window // BIN, BIN // st.bin
    tgt = np.zeros((windows, cells, len(chan)), dtype=np.float32)
    for k, (_, _, a, _) in enumerate(chosen):
        tgt[k] = st.window(a, window, window)[:, chan, 1].astype(np.float32).reshape(cells, per, len(chan)).mean(1)
    bench.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(dict(window_id=[f"w{k}" for k in range(windows)], chrom=[v[0] for v in chosen],
                      start=[v[1] for v in chosen], end=[v[1] + window for v in chosen],
                      bases_offset=[v[2] for v in chosen], panel_sites=[v[3] for v in chosen])).write_csv(bench / "windows.csv")
    np.save(bench / "target_128.npy", tgt)
    (bench / "targets.json").write_text(json.dumps(dict(
        written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), genome=name, chroms=held, window=window, n_windows=windows,
        seed=seed, tiles=len(tiles), tiles_passed_over=why, store=str(store), identity=st.identity,
        panel=str(panel), split=str(split), part=part,
        people=[who.names[int(k)] for k in kept], panel_rows=[int(who.sample[int(k)]) for k in kept],
        channels=[int(c) for c in chan], channel_ids=[st.ids[int(c)] for c in chan], person_of_channel=person_of,
        target=f"per {BIN}-base cell of the genome's grid, the store's mean of log1p(signal)"), indent=1))
    (bench / "READY").touch()
    typer.echo(f"{windows} windows of {window:,} bases on {', '.join(held)} ({len(tiles)} tiles; passed over {why}); "
               f"{len(kept)} people of the {part} part, {len(chan)} channels")


# --------------------------------------------------------------------------------------------------------- score

@app.command()
def score(bench: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT (a file or run dir)"),
          head: str = typer.Option(..., help="the checkpoint's head trained on the store's channels"),
          context: int = typer.Option(0, help="bases given to the model, centred on each window (0: the window)"),
          trained_store: Path = typer.Option(None, help="the store the head trained on (default: the one the "
                                             "checkpoint records): what it observes says which rows are trained"),
          device: str = "cuda", dtype: str = typer.Option("fp32", help="fp32 | bf16 | fp16; the differences read here "
                                                         "are small, so full precision unless it does not fit"),
          chunk: int = typer.Option(0, help="bases per encoder chunk (memory cap; 0: the whole context at once)"),
          limit: int = typer.Option(0, help="the first N windows only (a smoke run; the label gets a suffix)"),
          both_strands: bool = typer.Option(True, "--both-strands/--one-strand", help="also run each input's reverse "
                                            "complement and average the two predictions as log1p signal")) -> None:
    """The head's predictions on the reference and on each person's own haplotypes, under pred/<label>/. A label
    whose run was cut short goes on from its last finished window when started again with the same options."""
    if not (bench / "READY").exists():
        raise typer.BadParameter(f"{bench} has no frozen targets (run targets first)")
    meta = json.loads((bench / "targets.json").read_text())
    window = int(meta["window"])
    context = context or window
    if context < window or (context - window) % (2 * BIN):
        raise typer.BadParameter(f"--context must be {window} plus a multiple of {2 * BIN}")
    st = X.open_store(meta["store"])
    if st.identity != meta["identity"]:
        raise typer.BadParameter("the store changed since the targets were frozen")
    win = pl.read_csv(bench / "windows.csv")
    if limit:
        win = win.head(limit)
    src, idx, fp = layout(meta["genome"])
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    sites = open_sites(Path(meta["panel"]), idx, meta["chroms"], fp)
    chan, rows, names = np.asarray(meta["channels"]), meta["panel_rows"], meta["people"]
    inputs = list(FIXED) + names
    dev, flank, t, cells = torch.device(device), (context - window) // 2, len(st.ids), window // BIN
    offs = win["bases_offset"].to_list()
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
        if got.get("nonzero_mean") is not None and not np.allclose(
                np.asarray(got["nonzero_mean"], dtype=np.float64)[:t], st.nonzero_mean, rtol=1e-5):
            raise typer.BadParameter(f"{label}: head {head} was trained in other units than the benchmark's store")
        seen_path = trained_store or got.get("path")
        if seen_path is None:
            raise typer.BadParameter(f"{label}: the checkpoint does not record head {head}'s store; give --trained-store")
        seen = X.open_store(seen_path)
        if list(seen.ids) != list(st.ids):
            raise typer.BadParameter(f"{label}: {seen_path} holds other channels than the benchmark's store")
        cov = np.all([seen.covered(a, window) for a in offs], 0)             # trained AND never trained here: a
        teachers = people_of(sites, Path(meta["panel"]), seen, Path(meta["split"]), "train")   # held-out window
        shared = np.flatnonzero((teachers.of >= 0) & cov)
        if not len(shared):
            raise typer.BadParameter(f"{label}: no trained channel of a training person in {seen_path}")
        if chunk and not EK.capped_ok(model):
            raise typer.BadParameter(f"{label}: --chunk needs a v2/v2l core without learned chunking")
        unit = 2 ** model.config.n_down
        if context % unit:
            raise typer.BadParameter(f"{label}: --context must be a multiple of {unit}")
        setup = dict(label=label, kind="KronGenome", source=str(where), head=head, step=int(state.get("step", -1)),
                     context=context, dtype=dtype, chunk=chunk, both_strands=both_strands, inputs=inputs,
                     windows=list(range(win.height)), channels=[int(c) for c in chan],
                     readouts=["shared"] + [st.ids[int(c)] for c in chan], trained_store=str(seen_path),
                     shared_rows=[int(c) for c in shared], shared_people=len(np.unique(teachers.of[shared])),
                     own_row_trained=[bool(cov[c]) for c in chan], repeat_channel="not fed",
                     commit=((state.get("run_record") or {}).get("source") or {}).get("commit"))
        out.mkdir(parents=True, exist_ok=True)
        shape = (win.height, len(inputs), cells, 1 + len(chan))
        if (out / "partial.json").exists():
            if json.loads((out / "partial.json").read_text()) != setup:
                raise typer.BadParameter(f"{out} holds a run with other options; choose another label")
            pred = np.lib.format.open_memmap(out / "tracks_128.npy", mode="r+")
            done, changed = np.load(out / "done.npy"), np.load(out / "changed.npy")
            assert pred.shape == shape
        else:
            pred = np.lib.format.open_memmap(out / "tracks_128.npy", mode="w+", dtype=np.float32, shape=shape)
            done, changed = np.zeros(win.height, dtype=bool), np.zeros((win.height, len(names), 2), dtype=np.int64)
            np.save(out / "done.npy", done)
            np.save(out / "changed.npy", changed)
            (out / "partial.json").write_text(json.dumps(setup))
        model = model.to(dev).eval()
        model.x_active = {head}
        model.x_span = (flank, flank + window)
        consts = st.consts(dev)
        swap = torch.as_tensor(np.asarray(st.swap)).to(dev)
        pick, mean_of = torch.as_tensor(chan).to(dev), torch.as_tensor(shared).to(dev)
        t0 = time.time()

        def run(x: torch.Tensor) -> torch.Tensor:                    # [6, context] -> [cells, t] log1p signal
            seg = torch.zeros(1, context // unit, dtype=torch.long, device=dev)
            ctx = torch.zeros(1, dtype=torch.long, device=dev) if model.config.n_contexts > 0 else None
            with torch.no_grad(), EK.autocast(dev, dtype):
                if chunk:
                    EK.forward_capped(model, x, ctx, (flank, flank + window), chunk)
                else:
                    model(x[None], seg, ctx)
            p = model.last_x[head][0].float()[:, :t]                   # the primary genome's channels come first
            if p.shape[0] % cells:
                raise typer.BadParameter(f"{label}: head {head} gives {p.shape[0]} cells per window, no multiple of {cells}")
            sig = X.signal_of(F.softplus(p), consts[1], consts[2])
            return sig.reshape(cells, sig.shape[0] // cells, t).mean(1)

        def both(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:      # two haplotypes -> [cells, 1 + channels]
            p = run(G.haplotype_channels(h1, h2).to(dev))
            if both_strands:                                         # equal flanks: the reversed context is the same bases
                q = run(G.haplotype_channels(G.reverse_complement(h1), G.reverse_complement(h2)).to(dev))
                p = (p + q.flip(0)[:, swap]) / 2
            return torch.cat([p[:, mean_of].mean(1, keepdim=True), p[:, pick]], 1).cpu().numpy()

        for k, r in enumerate(win.iter_rows(named=True)):
            if done[k]:
                continue
            lo, hi = r["start"] - flank, r["end"] + flank
            ref = person_codes(idx, bases, None, r["chrom"], lo, hi)
            for j in range(len(FIXED)):
                pred[k, j] = both(ref, ref)
            for p_, row in enumerate(rows):
                h1 = person_codes(idx, bases, sites, r["chrom"], lo, hi, 2 * row)
                h2 = person_codes(idx, bases, sites, r["chrom"], lo, hi, 2 * row + 1)
                changed[k, p_] = int((h1 != ref).sum() + (h2 != ref).sum()), int((h1 != h2).sum())
                pred[k, len(FIXED) + p_] = both(h1, h2)
            done[k] = True
            pred.flush()
            np.save(out / "changed.npy", changed)
            np.save(out / "done.npy", done)
            if k % 8 == 0:
                typer.echo(f"{label}: window {k + 1}/{win.height}, {time.time() - t0:.0f} s")
        (out / "index.json").write_text(json.dumps(dict(setup, seconds=round(time.time() - t0, 1)), indent=1))
        (out / "partial.json").unlink()
        typer.echo(f"{label}: {win.height} windows x {len(inputs)} inputs in {time.time() - t0:.0f} s -> {out}; "
                   f"shared readout over {len(shared)} trained rows of {setup['shared_people']} training people; "
                   f"{sum(setup['own_row_trained'])} of {len(chan)} scored channels have a trained row of their own")
        del model
        torch.cuda.empty_cache() if dev.type == "cuda" else None


# -------------------------------------------------------------------------------------------------------- report

def sums(x: np.ndarray, y: np.ndarray, m: np.ndarray | None = None) -> np.ndarray:
    """The sums Pearson needs over the last axis (cells), where ``m`` is set: ``[..., 6]`` (n, sum x, sum y, sum xx,
    sum yy, sum xy), float64. ``x``, ``y`` and ``m`` broadcast against each other."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    m = np.ones(1) if m is None else np.asarray(m, dtype=np.float64)
    x, y, m = np.broadcast_arrays(x, y, m)
    return np.stack([m.sum(-1), (x * m).sum(-1), (y * m).sum(-1), (x * x * m).sum(-1), (y * y * m).sum(-1),
                     (x * y * m).sum(-1)], -1)


def pearson_from(s: np.ndarray) -> np.ndarray:
    """Pearson from summed moments ``[..., 6]``; NaN where a side has no variance or under three cells."""
    n = np.maximum(s[..., 0], 1)
    cov = s[..., 5] - s[..., 1] * s[..., 2] / n
    vx, vy = s[..., 3] - s[..., 1] ** 2 / n, s[..., 4] - s[..., 2] ** 2 / n
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov / np.sqrt(vx * vy)
    return np.where((s[..., 0] >= 3) & (vx > 1e-12) & (vy > 1e-12), r, np.nan)


def draws_of(n: int, n_boot: int, seed: int) -> np.ndarray:
    """``[n_boot, n]``: how often each window is taken in each resampling of whole windows."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), n_boot).astype(np.float64)


def value_ci(value: float, draws: np.ndarray) -> dict:
    with np.errstate(all="ignore"):
        ci = [float(v) for v in np.nanpercentile(draws, [2.5, 97.5])] if np.isfinite(draws).any() else [None, None]
    return dict(value=None if not np.isfinite(value) else float(value), ci=ci)


def channel_pearson(tgt: np.ndarray, pred: np.ndarray, col: np.ndarray) -> np.ndarray:
    """``[windows, inputs, channels, 6]``: per window, input and channel the sums of the channel's prediction (read
    through column ``col[c]`` of ``pred`` ``[windows, inputs, cells, readouts]``) against its measured track
    (``tgt`` ``[windows, cells, channels]``)."""
    return np.stack([sums(pred[:, :, :, col[c]], tgt[:, None, :, c]) for c in range(tgt.shape[-1])], 2)


def by_input(s: np.ndarray, person: np.ndarray) -> dict:
    """From summed moments ``[..., inputs, channels, 6]``, per channel ``[..., channels]``: its Pearson on the
    reference, on its person's own haplotypes, on another person's (the mean over the others), on the second
    reference run."""
    r = pearson_from(s)
    c = np.arange(r.shape[-1])
    n_people = r.shape[-2] - len(FIXED)
    with np.errstate(all="ignore"):
        other = np.stack([np.nanmean(np.delete(r[..., len(FIXED):, k], person[k], axis=-1), -1) if n_people > 1
                          else np.full(r.shape[:-2], np.nan) for k in c], -1)
    return dict(reference=r[..., 0, :], own_haplotypes=r[..., len(FIXED) + person, c], another_person=other,
                reference_again=r[..., 1, :])


def pearson_reading(m: np.ndarray, person: np.ndarray, cnt: np.ndarray) -> tuple[dict, dict]:
    """The means over channels, with intervals, and the per-channel values, from :func:`channel_pearson`'s sums."""
    now = by_input(m.sum(0), person)
    boot = by_input((cnt @ m.reshape(m.shape[0], -1)).reshape(len(cnt), *m.shape[1:]), person)
    pairs = dict(own_minus_reference=("own_haplotypes", "reference"), own_minus_another=("own_haplotypes", "another_person"),
                 repeat_minus_reference=("reference_again", "reference"))
    with np.errstate(all="ignore"):
        out = {k: value_ci(np.nanmean(v), np.nanmean(boot[k], -1)) for k, v in now.items()}
        for k, (a, b) in pairs.items():
            out[k] = value_ci(np.nanmean(now[a] - now[b]), np.nanmean(boot[a] - boot[b], -1))
    out["channels"] = int(m.shape[2])
    return out, {k: [None if not np.isfinite(v) else float(v) for v in vals] for k, vals in now.items()}


def standardised(tgt: np.ndarray) -> np.ndarray:
    """Each channel of ``[windows, cells, channels]`` minus its mean, over its standard deviation, over all cells."""
    t = tgt.astype(np.float64)
    return (t - t.mean((0, 1))) / np.maximum(t.std((0, 1)), 1e-12)


def person_part(tgt: np.ndarray, pred: np.ndarray, person: np.ndarray, col: np.ndarray, use: np.ndarray,
                peak_share: float) -> dict:
    """What is one person's, on both sides. ``use`` ``[channels]`` bool: the channels read (through column ``col[c]``).
    Returns the people read, per-window sums ``[windows, people, 6]`` for all cells and for the peak cells, of the
    prediction's change (own haplotypes minus reference, mean over the person's channels, minus the mean over the
    people) against the measured track (standardised, mean over the person's channels, minus the mean over the
    people); the same with the predictions shifted by s people ``[shifts, windows, people, 6]``; and sizes."""
    z = standardised(tgt)
    people = np.unique(person[use])
    meas, change, floor = [], [], []
    for p in people:
        mine = np.flatnonzero(use & (person == p))
        meas.append(z[:, :, mine].mean(-1))
        own = pred[:, len(FIXED) + p][:, :, col[mine]].astype(np.float64)
        ref, again = (pred[:, j][:, :, col[mine]].astype(np.float64) for j in (0, 1))
        change.append((own - ref).mean(-1))
        floor.append((again - ref).mean(-1))
    meas, change, floor = (np.stack(v, 1) for v in (meas, change, floor))        # [windows, people, cells]
    level = meas.mean(1)                                                         # [windows, cells]
    k = max(1, int(peak_share * level.size))
    peak = level >= np.partition(level.ravel(), -k)[-k]
    d_meas, d_pred = meas - meas.mean(1, keepdims=True), change - change.mean(1, keepdims=True)
    out = dict(people=people, peak=peak, sizes=dict(
        rms_change=float(np.sqrt((change ** 2).mean())), rms_change_between_people=float(np.sqrt((d_pred ** 2).mean())),
        rms_between_reference_runs=float(np.sqrt((floor ** 2).mean())),
        rms_change_in_peak_cells=float(np.sqrt((change ** 2)[np.broadcast_to(peak[:, None], change.shape)].mean())),
        rms_between_reference_runs_in_peak_cells=float(np.sqrt((floor ** 2)[np.broadcast_to(peak[:, None], floor.shape)].mean()))))
    for name, m in (("all_cells", None), ("peak_cells", peak[:, None, :])):
        out[name] = sums(d_pred, d_meas, m)
        out[name + "_shifted"] = np.stack([sums(np.roll(d_pred, s, axis=1), d_meas, m) for s in range(1, len(people))]) \
            if len(people) > 1 else np.zeros((0, *out[name].shape))
    return out


def person_reading(part: dict, names: list[str], cnt: np.ndarray) -> tuple[dict, dict]:
    """The reading of :func:`person_part`'s sums, and per kind of cell the matched value with its resampled draws
    (for the difference between two labels on the same windows)."""
    out, draws = dict(people=len(part["people"]), **part["sizes"]), {}
    for name in ("all_cells", "peak_cells"):
        m = part[name]                                                           # [windows, people, 6]
        per_window = m.sum(1)
        draws[name] = (float(pearson_from(per_window.sum(0))), pearson_from(cnt @ per_window))
        res = value_ci(*draws[name])
        res["per_person"] = {names[int(p)]: (None if not np.isfinite(v) else float(v))
                             for p, v in zip(part["people"], pearson_from(m.sum(0)))}
        res["people_above_zero"] = int(sum(v is not None and v > 0 for v in res["per_person"].values()))
        res["shifted"] = [None if not np.isfinite(v) else float(v) for v in pearson_from(part[name + "_shifted"].sum((1, 2)))]
        res["cells"] = int(per_window[:, 0].sum() / max(len(part["people"]), 1))
        out[name] = res
    return out, draws


@app.command()
def report(bench: Path, labels: str = typer.Option("", help="a regular expression; only the labels it matches"),
           peak_share: float = typer.Option(0.05, help="the share of cells called peak cells, by the people's mean "
                                            "measured signal"),
           n_boot: int = 2000, seed: int = 0) -> None:
    """Every number from the saved predictions: report.json, channels.csv, and the per-window sums in rows/."""
    meta = json.loads((bench / "targets.json").read_text())
    tgt_all = np.load(bench / "target_128.npy")
    person, names = np.asarray(meta["person_of_channel"]), meta["people"]
    res, table = dict(written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), part=meta["part"], people=names,
                      channels=meta["channel_ids"], peak_share=peak_share, n_boot=n_boot, labels={}, pairs={}), []
    matched = {}                                  # label -> (its windows, {(readout, cells): (value, draws)})
    (bench / "rows").mkdir(exist_ok=True)
    for d in sorted((bench / "pred").iterdir()):
        if not (d / "index.json").exists() or (labels and not re.search(labels, d.name)):
            continue
        ix = json.loads((d / "index.json").read_text())
        pred = np.load(d / "tracks_128.npy")
        tgt = tgt_all[ix["windows"]]
        cnt = draws_of(len(tgt), n_boot, seed)
        own = np.asarray(ix["own_row_trained"], dtype=bool)
        entry = dict(step=ix.get("step"), context=ix.get("context"), windows=len(tgt), inputs=len(ix["inputs"]),
                     shared_rows=len(ix["shared_rows"]), shared_people=ix.get("shared_people"),
                     channels_with_a_trained_row=int(own.sum()), pearson={}, person_specific={})
        keep = {}
        for readout, col, use in (("shared_readout", np.zeros(len(person), dtype=np.int64), np.ones(len(person), dtype=bool)),
                                  ("own_row", 1 + np.arange(len(person)), own)):
            if not use.any():
                continue
            m = channel_pearson(tgt[:, :, use], pred, col[use])
            entry["pearson"][readout], per = pearson_reading(m, person[use], cnt)
            for k, c in enumerate(np.flatnonzero(use)):
                table.append(dict(label=d.name, readout=readout, channel=meta["channel_ids"][int(c)],
                                  person=names[int(person[c])], **{name: vals[k] for name, vals in per.items()}))
            keep[f"{readout}_pearson"] = m
            if len(np.unique(person[use])) > 1:
                part = person_part(tgt, pred, person, col, use, peak_share)
                entry["person_specific"][readout], got = person_reading(part, names, cnt)
                matched.setdefault(d.name, (ix["windows"], {}))[1].update({(readout, k): v for k, v in got.items()})
                for name in ("all_cells", "peak_cells", "all_cells_shifted", "peak_cells_shifted", "people", "peak"):
                    keep[f"{readout}_person_{name}"] = part[name]
        np.savez_compressed(bench / "rows" / f"{d.name}.npz", **keep)
        res["labels"][d.name] = entry
        typer.echo(f"\n{d.name} (step {entry['step']}, context {entry['context']:,}, {entry['windows']} windows, "
                   f"{len(names)} people):")
        for readout, v in entry["pearson"].items():
            f = lambda x: "n/a" if x["value"] is None else f"{x['value']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]"
            typer.echo(f"  {readout}, Pearson over {v['channels']} channels: reference {v['reference']['value']:.4f}, "
                       f"own haplotypes {v['own_haplotypes']['value']:.4f}; own minus reference {f(v['own_minus_reference'])}; "
                       f"own minus another person's {f(v['own_minus_another'])}; between two reference runs "
                       f"{f(v['repeat_minus_reference'])}")
        for readout, v in entry["person_specific"].items():
            for name in ("all_cells", "peak_cells"):
                x = v[name]
                typer.echo(f"  {readout}, the person-specific part, {name.replace('_', ' ')}: matched "
                           f"{x['value']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}], {x['people_above_zero']} of "
                           f"{v['people']} people above zero; shifted "
                           f"{', '.join('n/a' if s is None else f'{s:+.4f}' for s in x['shifted'])}")
            typer.echo(f"  {readout}: the prediction's change on a person's haplotypes, rms {v['rms_change']:.5f} "
                       f"log1p units ({v['rms_change_in_peak_cells']:.5f} in peak cells); between two reference runs "
                       f"{v['rms_between_reference_runs']:.5f} ({v['rms_between_reference_runs_in_peak_cells']:.5f})")
    # two labels on the same windows: the difference of their person-specific parts, the windows resampled together
    for a in sorted(matched):
        for b in sorted(matched):
            if a == b or matched[a][0] != matched[b][0]:
                continue
            both = sorted(set(matched[a][1]) & set(matched[b][1]))
            res["pairs"][f"{a} minus {b}"] = pair = {}
            for readout, cells in both:
                (va, da), (vb, db) = matched[a][1][readout, cells], matched[b][1][readout, cells]
                pair.setdefault(readout, {})[cells] = value_ci(va - vb, da - db)
            if a < b:
                typer.echo(f"\n{a} minus {b}, the person-specific part: " + "; ".join(
                    f"{readout}, {cells.replace('_', ' ')} {pair[readout][cells]['value']:+.4f} "
                    f"[{pair[readout][cells]['ci'][0]:+.4f}, {pair[readout][cells]['ci'][1]:+.4f}]" for readout, cells in both))
    (bench / "report.json").write_text(json.dumps(res, indent=1))
    if table:
        pl.DataFrame(table).write_csv(bench / "channels.csv")


if __name__ == "__main__":
    app()
