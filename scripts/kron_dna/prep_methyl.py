"""CpG methylation (whole-genome bisulfite sequencing) as a pre-binned store: per cell and experiment, the methylated
fraction over the cell's covered CpGs, and how many reads it rests on.

    uv run python scripts/kron_dna/prep_methyl.py SELECT.tsv FILES_DIR OUT_DIR --name hg38 [--bin 128] [--min-reads 5]

``SELECT.tsv`` (columns experiment, file, biosample at least) lists ENCODE's ``methylation state at CpG`` tables, one
row per replicate file ``FILES_DIR/<file>.gz``: a bed table with one line per CpG cytosine and strand, column 10 the
reads covering it and column 11 the percentage of them that read methylated. An experiment's replicates are pooled
by reads. A signal track's store cannot hold this: there a missing value is zero and a cell is the mean over its 128
bases; here a cell without a covered CpG is unknown, not unmethylated, and the mean is over reads.

Per experiment, over the cells ``[k * BIN, (k + 1) * BIN)`` of the genome's layout: ``reads`` = the reads over all
CpGs of the cell (both strands, all replicates), ``methylated`` = those that read methylated; ``fraction`` =
methylated / reads where reads >= ``--min-reads``, NaN elsewhere. ``OUT_DIR/fraction.f16`` and ``reads.f16`` are
``[cells, experiments]`` float16 (reads clipped at 60,000), ``methyl.json`` describes them (ids = experiments). Each
experiment's columns are kept in ``OUT_DIR/cells/`` and used again only when built from the same files and settings.

``--chain OLD_TO_NEW.over.chain`` reads tables of another assembly: each CpG goes to the base the chain maps it to on
``--name`` (``lift.ChainMap.to_new``), and one without a counterpart is dropped. Inside an inverted piece the CpG's
cytosine lands one base off its partner; at cells of 128 bases that moves a read into the next cell rarely.
"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import typer

_G: dict = {}


def cell_of(start: np.ndarray, end: np.ndarray, offset: np.ndarray, pos: np.ndarray, bin: int) -> np.ndarray:
    """The store cell of each 0-based position of one chromosome whose placed stretches are ``[start, end)`` (sorted)
    at global ``offset``; -1 for a position in none of them."""
    k = np.searchsorted(start, pos, side="right") - 1
    j = np.maximum(k, 0)
    return np.where((k >= 0) & (pos < end[j]), (offset[j] + pos - start[j]) // bin, -1)


def add_table(reads: np.ndarray, meth: np.ndarray, layout: dict, chrom: np.ndarray, pos: np.ndarray,
              coverage: np.ndarray, percent: np.ndarray, bin: int) -> int:
    """One table's CpGs added to the per-cell sums ``reads`` and ``meth`` (float64, one per cell). Returns the number
    of covered CpG lines that fell on the layout."""
    used = 0
    order = np.argsort(chrom, kind="stable")
    chrom, pos, coverage, percent = chrom[order], pos[order], coverage[order], percent[order]
    names, first = np.unique(chrom, return_index=True)
    edges = np.r_[first, len(chrom)]
    for name, a, z in zip(names, edges[:-1], edges[1:]):
        if name not in layout:
            continue
        c = cell_of(*layout[name], pos[a:z], bin)
        ok = (c >= 0) & (coverage[a:z] > 0)
        cov = coverage[a:z][ok].astype(np.float64)
        np.add.at(reads, c[ok], cov)
        np.add.at(meth, c[ok], cov * percent[a:z][ok] / 100.0)
        used += int(ok.sum())
    return used


def lifted(chain, chrom: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CpG positions of the old assembly on the new one through ``chain`` (a ``lift.ChainMap``): the new chromosome
    and position of each; positions without a counterpart get chromosome "" (in no layout)."""
    out_c = np.full(len(chrom), "", dtype=object)
    out_p = np.zeros(len(pos), dtype=np.int64)
    for name in np.unique(chrom):
        at = np.flatnonzero(chrom == name)
        names, idx, new = chain.to_new(str(name), pos[at])
        ok = idx >= 0
        out_c[at[ok]] = np.asarray(names, dtype=object)[idx[ok]]
        out_p[at[ok]] = new[ok]
    return out_c, out_p


def fraction(meth: np.ndarray, reads: np.ndarray, min_reads: int) -> np.ndarray:
    """methylated / reads where a cell has at least ``min_reads`` reads, NaN elsewhere."""
    out = np.full(len(reads), np.nan, dtype=np.float32)
    ok = reads >= min_reads
    out[ok] = (meth[ok] / reads[ok]).astype(np.float32)
    return out


def source_key(files: list[Path], bin: int, min_reads: int, chain_id: str | None = None) -> dict:
    key = dict(files=[[f.name, f.stat().st_size, f.stat().st_mtime_ns] for f in files], bin=bin, min_reads=min_reads)
    return {**key, "chain": chain_id} if chain_id else key


def one(exp: str) -> dict:
    import polars as pl

    files, out, b, layout, cells = _G["files"][exp], _G["out"], _G["bin"], _G["layout"], _G["cells"]
    side = out / "cells" / f"{exp}.json"
    key = source_key(files, b, _G["min_reads"], _G.get("chain_id"))
    if side.exists():
        old = json.loads(side.read_text())
        if old.get("built_from") == key:
            return old
    reads, meth = np.zeros(cells, dtype=np.float64), np.zeros(cells, dtype=np.float64)
    used = 0
    for f in files:
        t = pl.read_csv(f, separator="\t", has_header=False, infer_schema_length=0)
        c = t.columns                                   # by place: polars has named them from 0 and from 1
        t = t.select(pl.col(c[0]).alias("chrom"), pl.col(c[1]).cast(pl.Int64).alias("start"),
                     pl.col(c[9]).cast(pl.Float64).alias("cov"), pl.col(c[10]).cast(pl.Float64).alias("pct"))
        chrom, pos = t["chrom"].to_numpy(), t["start"].to_numpy()
        if _G.get("chain") is not None:
            chrom, pos = lifted(_G["chain"], chrom, pos)
        used += add_table(reads, meth, layout, chrom, pos, t["cov"].to_numpy(), t["pct"].to_numpy(), b)
    frac = fraction(meth, reads, _G["min_reads"])
    has = np.isfinite(frac)
    for name, arr in (("fraction", frac), ("reads", np.minimum(reads, 60000.0))):
        dst = out / "cells" / f"{exp}.{name}.f16"
        tmp = f"{dst}.part.{os.getpid()}"
        arr.astype(np.float16).tofile(tmp)
        os.replace(tmp, dst)
    info = dict(experiment=exp, files=[f.name for f in files], cpg_lines=used, covered_cells=float(has.mean()),
                mean_fraction=float(meth[has].sum() / max(reads[has].sum(), 1.0)),
                median_reads=float(np.median(reads[has])) if has.any() else 0.0, built_from=key)
    Path(f"{side}.part.{os.getpid()}").write_text(json.dumps(info))
    os.replace(f"{side}.part.{os.getpid()}", side)
    return info


def _init(g: dict) -> None:
    _G.update(g)


def main(select: Path, files: Path, out: Path, name: str = "hg38", bin: int = 128, min_reads: int = 5,
         workers: int = 4, chain: Path = typer.Option(None, help="the tables are on another assembly: a UCSC "
                                                         "<old>To<New>.over.chain carrying them to --name")) -> None:
    import polars as pl

    from kron_core.paths import interim_dir

    idx = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet").sort("chrom", "start")
    total = int((idx["end"] - idx["start"]).sum())
    cells = -(-total // bin)
    layout = {(c[0] if isinstance(c, tuple) else c): (p["start"].to_numpy(), p["end"].to_numpy(), p["offset"].to_numpy())
              for c, p in idx.partition_by("chrom", as_dict=True).items()}
    with open(select) as f:
        sel = list(csv.DictReader(f, delimiter="\t"))
    by, bio = defaultdict(list), {}
    for r in sel:
        by[r["experiment"]].append(files / f"{r['file']}.gz")
        bio[r["experiment"]] = r.get("biosample", "")
    ids = sorted(by)
    (out / "cells").mkdir(parents=True, exist_ok=True)
    g = dict(files=dict(by), out=out, bin=bin, layout=layout, cells=cells, min_reads=min_reads)
    chain = chain if isinstance(chain, Path) else None             # a direct call leaves typer's default object
    if chain is not None:
        from kron_dna.prep.lift import ChainMap
        g.update(chain=ChainMap(chain), chain_id=f"{chain.name}:{chain.stat().st_size}")
    infos = {}
    # spawned, not forked: this process has used polars, whose thread pool a forked worker would wait on forever
    with get_context("spawn").Pool(workers, initializer=_init, initargs=(g,)) as p:
        for info in p.imap_unordered(one, ids):
            infos[info["experiment"]] = info
            typer.echo(f"  {info['experiment']} {bio[info['experiment']]}: covered {info['covered_cells']:.3f} "
                       f"mean fraction {info['mean_fraction']:.3f} median reads {info['median_reads']:.0f}")
    for kind in ("fraction", "reads"):
        dst = out / f"{kind}.f16"
        mm = np.memmap(f"{dst}.part", dtype=np.float16, mode="w+", shape=(cells, len(ids)))
        cols = [np.memmap(out / "cells" / f"{e}.{kind}.f16", dtype=np.float16, mode="r") for e in ids]
        for a in range(0, cells, 1 << 20):
            z = min(a + (1 << 20), cells)
            mm[a:z] = np.stack([c[a:z] for c in cols], 1)
        mm.flush()
        del mm
        os.replace(f"{dst}.part", dst)
    (out / "methyl.json").write_text(json.dumps(dict(
        ids=ids, n_tracks=len(ids), bin=bin, cells=cells, genome=name, total_bases=total, min_reads=min_reads,
        assays=["WGBS"] * len(ids), biosamples=[bio[e] for e in ids],
        encoding="float16 per cell: fraction = methylated reads / reads over the cell's CpGs, NaN under min_reads; "
                 "reads clipped at 60,000",
        grid=f"cell k = global bases [k*{bin}, (k+1)*{bin}) of the genome's layout",
        tracks=[dict(channel=k, id=e, biosample=bio[e], **{c: infos[e][c] for c in
                     ("files", "cpg_lines", "covered_cells", "mean_fraction", "median_reads")}) for k, e in enumerate(ids)],
        **({"carried_over": dict(chain=chain.name, note="CpGs of another assembly's tables placed through the chain; "
                                                     "those without a counterpart dropped")} if chain is not None else {})),
        indent=1))
    cov = np.array([infos[e]["covered_cells"] for e in ids])
    typer.echo(f"wrote {out / 'methyl.json'}: {len(ids)} experiments, {cells:,} cells; covered cells min {cov.min():.3f} "
               f"median {np.median(cov):.3f}")


if __name__ == "__main__":
    typer.run(main)
