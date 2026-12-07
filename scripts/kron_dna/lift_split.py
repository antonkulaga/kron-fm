"""A genome's per-base split carried to a newer assembly of the same genome through a UCSC chain, so the same
regions stay held out when a species moves to a new reference.

    uv run python scripts/kron_dna/lift_split.py OLD_SPLIT.u8 CHAIN OUT_DIR --old mm10 --name mm39 [--unmapped 0]

Each base of the new genome's layout takes the code of its counterpart in the old layout (``kron_dna.prep.lift``);
a base without a counterpart (new sequence, or old sequence outside the old layout) takes ``--unmapped`` (0: neither
trained on nor scored, the careful choice; 1 would train on it). ``OUT_DIR/split.u8`` and ``split.json`` (the counts
per code, the chain's checksum, what was unmapped).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
import typer

from kron_core.paths import interim_dir
from kron_dna.prep.lift import ChainMap


def lift_codes(old_split: np.ndarray, old_idx: pl.DataFrame, new_idx: pl.DataFrame, chain: ChainMap,
               unmapped: int = 0) -> np.ndarray:
    """The new layout's codes ``[new total]`` from the old layout's (contigs tables: chrom, start, end, offset)."""
    old_rows: dict[str, list] = {}
    for r in old_idx.sort("start").iter_rows(named=True):
        old_rows.setdefault(r["chrom"], []).append((r["start"], r["end"], r["offset"]))
    total = int((new_idx["end"] - new_idx["start"]).sum())
    out = np.full(total, unmapped, dtype=np.uint8)
    for r in new_idx.iter_rows(named=True):
        for x, y, t_name, ta, tb, rev in chain.within(r["chrom"], r["start"], r["end"]):
            for s, e, off in old_rows.get(t_name, []):          # the old contigs meeting the old stretch [ta, tb)
                a, b = max(s, ta), min(e, tb)
                if b <= a:
                    continue
                v = np.asarray(old_split[off + a - s:off + b - s])
                q0 = x + (tb - b) if rev else x + (a - ta)      # where old [a, b) lies in the new chromosome
                g = r["offset"] + q0 - r["start"]
                out[g:g + (b - a)] = v[::-1] if rev else v
    return out


def main(old_split: Path, chain: Path, out: Path, old: str = typer.Option(...), name: str = typer.Option(...),
         unmapped: int = 0) -> None:
    oi = pl.read_parquet(interim_dir("genome", old) / "contigs.parquet")
    ni = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet")
    sp = np.memmap(old_split, dtype=np.uint8, mode="r")
    if len(sp) != int((oi["end"] - oi["start"]).sum()):
        raise typer.BadParameter(f"{old_split} has {len(sp):,} bases, {old}'s layout another number")
    cm = ChainMap(chain)
    got = lift_codes(sp, oi, ni, cm, unmapped)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"split.u8.part.{os.getpid()}"
    got.tofile(tmp)
    os.replace(tmp, out / "split.u8")
    codes, counts = np.unique(got, return_counts=True)
    old_codes, old_counts = np.unique(np.asarray(sp[:: max(1, len(sp) // 50_000_000)]), return_counts=True)
    rec = dict(genome=name, total_bases=int(len(got)), carried_from=dict(genome=old, split=str(old_split), chain=chain.name,
               chain_sha256=hashlib.sha256(chain.read_bytes()).hexdigest()), unmapped_code=unmapped,
               bases_per_code={str(int(c)): int(n) for c, n in zip(codes, counts)},
               share_per_code={str(int(c)): float(n / len(got)) for c, n in zip(codes, counts)},
               old_share_per_code={str(int(c)): float(n / old_counts.sum()) for c, n in zip(old_codes, old_counts)},
               covered_bases=int(cm.covered_bases), inverted_bases=int(cm.inverted_bases))
    (out / "split.json").write_text(json.dumps(rec, indent=1))
    typer.echo(json.dumps({k: rec[k] for k in ("share_per_code", "old_share_per_code", "covered_bases", "inverted_bases")}))


if __name__ == "__main__":
    typer.run(main)
