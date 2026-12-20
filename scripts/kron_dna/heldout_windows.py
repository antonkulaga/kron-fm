"""Fixed held-out windows per genome, so that a test is scored on the same windows at every checkpoint.

    uv run python scripts/kron_dna/heldout_windows.py OUT.tsv --genomes rnor_grcr8+sscr_sscrofahxylmater \
        [--n 96] [--window 1048576] [--seed 0] [--split split-orthologs-v1/split.u8] [--grid 4096] [--max-n 0.05]

Written for the transfer test of the liver histone sets (the trainer, 20 Dec 2026: "a fixed list of 96 held-out
windows per species serves, and it is better than the rotation for this test"): the in-run evaluation scores a
genome once in 34 evaluations, on windows of its own draw, so two checkpoints are never read on the same bases.

A window lies inside one placed stretch of one sequence; **every** base of it is held out (the split's code 4:
never trained on, whichever reason held it out); at most ``--max-n`` of it is N; its first base is on ``--grid`` of
the genome's global layout, so the cells of every store at 4,096 bases or finer start with it; no two windows
overlap. The candidates are the tiles of each held-out run from its first base on the grid; ``--n`` of them are
drawn without replacement with ``--seed``, the same for every genome. A genome with fewer candidates than ``--n``
gets them all, and the summary says how many: nothing is relaxed to fill the list.

Columns: species (the prepared genome's name), sequence, start, end (0-based, half-open, in the sequence's own
coordinates), window_id, global_start (the base in the genome's layout), n_share, gc.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import typer

from kron_core.paths import interim_dir

HELD = 4


def held_runs(held: np.ndarray) -> np.ndarray:
    """``[runs, 2]``: first and one-past-last index of each maximal run of True in ``held``."""
    d = np.diff(np.concatenate(([0], held.view(np.int8), [0])))
    return np.stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)], 1)


def tiles(contigs: list[tuple], split: np.ndarray, window: int, grid: int) -> list[tuple]:
    """Every candidate window as (sequence, start, global start): per placed stretch ``(chrom, start, end, offset)``,
    the tiles of ``window`` bases of each fully held-out run, the first on ``grid`` of the global layout."""
    out = []
    for chrom, s, e, off in contigs:
        if e - s < window:
            continue
        for a, b in held_runs(np.asarray(split[off:off + (e - s)]) == HELD):
            g = -(-(off + int(a)) // grid) * grid                      # the run's first base on the grid, global
            while g + window <= off + int(b):
                out.append((chrom, s + g - off, g))
                g += window
    return out


def draw(cands: list[tuple], bases: np.ndarray, window: int, n: int, seed: int, max_n: float) -> list[dict]:
    """``n`` of the candidates in a seeded random order, skipping one with more than ``max_n`` of N; sorted by
    place. Fewer than ``n`` pass: all that pass."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in rng.permutation(len(cands)):
        chrom, start, g = cands[int(k)]
        w = np.asarray(bases[g:g + window])
        share = float((w >= 4).mean())
        if share > max_n:
            continue
        rows.append(dict(sequence=chrom, start=int(start), end=int(start) + window, global_start=int(g),
                         n_share=round(share, 5), gc=round(float(np.isin(w, (1, 2)).mean()), 4)))
        if len(rows) == n:
            break
    return sorted(rows, key=lambda r: r["global_start"])


def main(out: Path, genomes: str = typer.Option(..., help="prepared genomes, '+'-joined"), n: int = 96,
         window: int = 1048576, seed: int = 0, split: str = "split-orthologs-v1/split.u8", grid: int = 4096,
         max_n: float = 0.05) -> None:
    rows, summary = [], {}
    for name in genomes.split("+"):
        src = interim_dir("genome", name)
        idx = pl.read_parquet(src / "contigs.parquet").sort("offset")
        contigs = [(r["chrom"], r["start"], r["end"], r["offset"]) for r in idx.iter_rows(named=True)]
        sp = np.memmap(interim_dir("tracks", name) / split, dtype=np.uint8, mode="r")
        bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
        if len(sp) != len(bases):
            raise typer.BadParameter(f"{name}: the split holds {len(sp):,} bases, the genome {len(bases):,}")
        cands = tiles(contigs, sp, window, grid)
        got = draw(cands, bases, window, n, seed, max_n)
        for r in got:                                      # the claim, read again from the split: wholly held out
            assert bool((np.asarray(sp[r["global_start"]:r["global_start"] + window]) == HELD).all())
        rows += [dict(species=name, **{k: r[k] for k in ("sequence", "start", "end")}, window_id=f"{name}:w{k:03d}",
                      **{k: r[k] for k in ("global_start", "n_share", "gc")}) for k, r in enumerate(got)]
        summary[name] = dict(candidates=len(cands), windows=len(got), sequences=len({r["sequence"] for r in got}),
                             held_out_bases=int(json.loads((interim_dir("tracks", name) / split).with_name("split.json")
                                                           .read_text()).get("held_out_bases", 0)))
        typer.echo(f"{name}: {len(got)} of {len(cands)} candidate windows on {summary[name]['sequences']} sequences")
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out, separator="\t")
    out.with_suffix(".json").write_text(json.dumps(dict(window=window, n=n, seed=seed, split=split, grid=grid,
                                                        max_n=max_n, genomes=summary), indent=1))
    short = [g for g, s in summary.items() if s["windows"] < n]
    typer.echo(f"{len(rows)} windows of {window:,} bases for {len(summary)} genomes -> {out}"
               + (f"; fewer than {n}: {short}" if short else ""))


if __name__ == "__main__":
    typer.run(main)
