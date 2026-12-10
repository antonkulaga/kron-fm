"""A protein model's missense scores laid on the genome as a value store at 1 bp, so a head of the DNA model learns
to predict them (a distillation of the protein model into the DNA model).

    uv run python scripts/kron_dna/prep_missense_store.py UNIVERSE_DIR OUT_DIR [--name hg38] [--llr llr-esm2-650m]

UNIVERSE_DIR is a coding universe (``prep_coding_universe.py``: ``annotated/<chrom>.parquet``, or ``universe/`` where
the annotation step was not run) with a protein
model's log-odds table in ``UNIVERSE_DIR/<llr>`` (``protein_llr.py``). The store has four channels, ``to_A``,
``to_C``, ``to_G``, ``to_T``: at a coding base, channel X is the score of changing that base to X (plus strand):

    missense       the protein model's log p(mt) - log p(wt): 0 is neutral, more negative is more damaging
    synonymous     0
    stop_gained    the fixed value ``--stop`` (default: the 0.5 % quantile of the missense scores, recorded)
    start_lost     the same fixed value (any change of the first codon)

The reference base's own channel, and every channel off the coding bases, is NaN: a head trained on the store
(``xheads.ValueStore``, kind ``value_binned``) is not asked there. A base coding in two transcripts takes the more
damaging score. The channel ids are the same in every genome, so one head reads human and mouse stores alike.

``values.f16`` is ``[bases of the genome, 4]`` float16 (about 25 GB for hg38, almost all NaN), ``values.json`` its
record. ``--leave-out`` chromosomes are written as NaN (a run's held-out chromosomes need not be: it never trains
there).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import typer

LETTER = "ACGT"
IDS = [f"to_{b}" for b in LETTER]
CHUNK = 1 << 24


def scores(d: pl.DataFrame, llr: np.ndarray, index: pl.DataFrame, alphabet: str, stop: float) -> pl.DataFrame:
    """Per (g, alt) of a universe table ``d`` (g, alt, kind, transcript, residue, mt) the store's value: the protein
    model's log-odds for a missense row, 0 for a synonymous one, ``stop`` for a stop gained or a start lost; the
    minimum over the transcripts that code the base. Rows of other kinds, or missense rows the table has no value
    for, are dropped. Columns g, channel (0-3 for A C G T), value."""
    col = {a: i for i, a in enumerate(alphabet)}
    t = (d.select("g", "alt", pl.col("kind").cast(pl.String), pl.col("transcript").cast(pl.String), "residue", "mt")
         .join(index.select(pl.col("transcript").cast(pl.String), "first", "residues"), on="transcript", how="left"))
    miss = (t["kind"] == "missense").to_numpy()
    row = (t["first"].fill_null(-1) + t["residue"]).to_numpy()
    ok = miss & (t["first"].is_not_null() & (t["residue"] < t["residues"])).fill_null(False).to_numpy()
    mcol = np.array([col.get(m, -1) for m in t["mt"].to_list()], dtype=np.int64)
    ok &= mcol >= 0
    v = np.full(t.height, np.nan, dtype=np.float32)
    if ok.any():
        v[ok] = np.asarray(llr[row[ok], mcol[ok]], dtype=np.float32)
    kind = t["kind"].to_numpy()
    v[kind == "synonymous"] = 0.0
    v[(kind == "stop_gained") | (kind == "start_lost")] = stop
    return (pl.DataFrame(dict(g=t["g"], channel=t["alt"].replace_strict({b: i for i, b in enumerate(LETTER)},
                                                                         return_dtype=pl.Int8), value=v))
            .filter(pl.col("value").is_not_nan()).group_by("g", "channel").agg(pl.col("value").min()).sort("g", "channel"))


def main(universe: Path, out: Path, name: str = "hg38", llr: str = "llr-esm2-650m",
         stop: float = typer.Option(None, help="the value of a stop gained or start lost (default: the 0.5 % quantile "
                                               "of the missense scores)"),
         leave_out: str = typer.Option("", help="chromosomes written as NaN")) -> None:
    from kron_core.paths import interim_dir

    t0 = time.time()
    contigs = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet")
    total = int((contigs["end"] - contigs["start"]).sum())
    table = np.load(universe / llr / "llr.f16.npy", mmap_mode="r")
    index = pl.read_parquet(universe / llr / "index.parquet")
    model = json.loads((universe / llr / "llr.json").read_text())
    alphabet = model.get("alphabet", "ACDEFGHIKLMNPQRSTVWY")
    if stop is None:
        v = np.asarray(table[::7], dtype=np.float32)               # a seventh of the residues is plenty for a quantile
        stop = float(np.round(np.nanquantile(v[np.isfinite(v) & (v != 0)], 0.005), 2))
    left = {c.strip() for c in leave_out.split(",") if c.strip()}
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "values.f16"
    mm = np.memmap(f"{dst}.part", dtype=np.float16, mode="w+", shape=(total, len(IDS)))
    for a in range(0, total, CHUNK):
        mm[a:a + CHUNK] = np.nan
    per, values = {}, []
    tables = sorted((universe / "annotated").glob("*.parquet")) or sorted((universe / "universe").glob("*.parquet"))
    if not tables:
        raise typer.BadParameter(f"{universe} has no annotated/ or universe/ tables")
    for path in tables:
        chrom = path.stem
        if chrom in left:
            continue
        s = scores(pl.read_parquet(path, columns=["g", "alt", "kind", "transcript", "residue", "mt"]), table, index,
                   alphabet, stop)
        g, c, v = s["g"].to_numpy(), s["channel"].to_numpy(), s["value"].to_numpy().astype(np.float16)
        if len(g) and (g.min() < 0 or g.max() >= total):
            raise ValueError(f"{chrom}: an offset outside the genome's {total} bases")
        mm[g, c] = v
        per[chrom] = dict(values=len(g), bases=int(s["g"].n_unique()))
        values.append(v[np.isfinite(v)].astype(np.float32))
        typer.echo(f"{chrom}: {len(g):,} values on {per[chrom]['bases']:,} bases, {time.time() - t0:.0f} s")
    mm.flush()
    del mm
    os.replace(f"{dst}.part", dst)
    allv = np.concatenate(values) if values else np.zeros(0, np.float32)
    note = dict(ids=IDS, n_tracks=len(IDS), bin=1, cells=total, genome=name, total_bases=total,
                source=str(universe / llr), protein_model=model.get("model"), reading=model.get("reading"),
                stop_value=stop, left_out=sorted(left), chromosomes=per, values=int(len(allv)),
                mean=round(float(allv.mean()), 4) if len(allv) else None, sd=round(float(allv.std()), 4) if len(allv) else None,
                written=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                encoding="float16 per base and alternative base: the protein model's log-odds of the substitution "
                         "(missense), 0 (synonymous), stop_value (stop gained, start lost); NaN at the reference base's "
                         "own channel and off the coding bases")
    (out / "values.json").write_text(json.dumps(note, indent=1))
    typer.echo(f"wrote {out / 'values.json'}: {len(allv):,} values, stop {stop}, mean {note['mean']} sd {note['sd']}, "
               f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    typer.run(main)
