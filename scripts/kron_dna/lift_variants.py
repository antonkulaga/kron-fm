"""A variant table of ``variant_bench.py`` carried to another assembly through a chain file, so the same rows can
be scored on that genome (``variant_bench.py score --name NEW``).

    uv run python scripts/kron_dna/lift_variants.py TABLE.parquet OLDToNEW... OUT.parquet --name chm13v2 \
        [--centre-col centre --half-col half]

The chain is read by ``kron_dna.prep.lift.ChainMap``, which looks up bases of the chain's QUERY assembly: give the
chain whose query is the table's assembly and whose target is ``--name`` (from hg38 to CHM13 that is UCSC's
``hs1ToHg38.over.chain.gz``). A row is kept when its span (the variant's ``ref``, and with ``--centre-col`` and
``--half-col`` the whole fragment around the centre) lies in one piece of the chain, on the same strand, on a
chromosome of the same name, and the new genome holds ``ref`` there. Kept rows get the new ``pos`` (and centre);
``pos_from`` (and ``centre_from``) keep the old ones, so two genomes' scores join row by row. Everything else,
``held_out`` included, is left as it was (the chromosome is the same). ``OUT.json`` counts what was dropped and why.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import typer

CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def lift_rows(chain_map, chrom: list, lo: list, hi: list) -> tuple[np.ndarray, list]:
    """Per span ``[lo, hi)`` of the old assembly: the shift to add to its positions (0 where dropped) and the reason
    it is dropped (None: kept)."""
    shift, why = np.zeros(len(chrom), dtype=np.int64), []
    for k, (c, a, b) in enumerate(zip(chrom, lo, hi)):
        hit = chain_map.one_piece(c, int(a), int(b))
        if hit is None:
            why.append("not in one piece")
        elif hit[2]:
            why.append("inverted")
        elif hit[0] != c:
            why.append("another chromosome")
        else:
            shift[k] = hit[1] - int(a)
            why.append(None)
    return shift, why


def main(table: Path, chain: Path, out: Path, name: str = typer.Option(..., help="the prepared genome lifted to"),
         centre_col: str = "", half_col: str = "") -> None:
    from kron_core.paths import interim_dir
    from kron_dna.prep.lift import ChainMap

    t = pl.read_parquet(table)
    pos, n_ref = t["pos"].to_numpy(), t["ref"].str.len_chars().to_numpy()
    lo, hi = pos, pos + np.maximum(n_ref, 1)
    if centre_col:
        c, h = t[centre_col].to_numpy(), t[half_col].to_numpy()
        lo, hi = np.minimum(lo, c - h), np.maximum(hi, c + h)
    shift, why = lift_rows(ChainMap(chain), t["chrom"].to_list(), lo.tolist(), hi.tolist())
    g = interim_dir("genome", name)
    contigs = pl.read_parquet(g / "contigs.parquet")
    bases = np.memmap(g / "bases.u8", dtype=np.uint8, mode="r")
    by = {c: p.sort("start") for (c,), p in contigs.group_by(["chrom"])}
    for k, (c, p, r) in enumerate(zip(t["chrom"].to_list(), (pos + shift).tolist(), t["ref"].to_list())):
        if why[k] is not None:
            continue
        rows = by[c].filter((pl.col("start") <= p) & (pl.col("end") >= p + len(r))) if c in by else None
        if rows is None or not rows.height:
            why[k] = "outside the prepared contigs"
            continue
        o = rows["offset"][0] + p - rows["start"][0]
        if not np.array_equal(np.asarray(bases[o:o + len(r)]), np.array([CODE.get(x, 4) for x in r.upper()], dtype=np.uint8)):
            why[k] = "ref differs in the new genome"
    keep = np.array([w is None for w in why])
    new = t.with_columns(pos_from=pl.col("pos"), pos=pl.Series(pos + shift))
    if centre_col:
        new = new.with_columns(pl.col(centre_col).alias(centre_col + "_from"), (pl.col(centre_col) + pl.Series(shift)).alias(centre_col))
    new = new.filter(pl.Series(keep))
    out.parent.mkdir(parents=True, exist_ok=True)
    new.write_parquet(out)
    dropped = {w: why.count(w) for w in sorted({w for w in why if w})}
    note = dict(source=str(table), chain=chain.name, genome=name, rows=t.height, kept=new.height, dropped=dropped,
                moved=int((shift[keep] != 0).sum()))
    Path(str(out.with_suffix("")) + ".json").write_text(json.dumps(note, indent=1))
    typer.echo(json.dumps(note))


if __name__ == "__main__":
    typer.run(main)
