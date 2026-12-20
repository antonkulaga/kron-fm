"""Checks of a stranded binned track store (``prep.py tracks binned``) against annotation, over the whole genome.

    uv run python scripts/kron_dna/check_stranded_store.py tss STORE GENE_STRUCTURE_DIR OUT.json
    uv run python scripts/kron_dna/check_stranded_store.py splice STORE TISSUE_TABLES SPLICE_SITES_DIR OUT.json --name hg38
    uv run --with pyBigWig python scripts/kron_dna/check_stranded_store.py source STORE BIGWIG_DIR OUT.json --chrom chr1
    uv run python scripts/kron_dna/check_stranded_store.py methyl STORE GENE_STRUCTURE_DIR OUT.json

``tss`` (CAGE and other 5'-end stores): per track, the mean target in cells holding an annotated TSS of its own
strand, of the other strand, and in all cells. ``splice`` (the store ``prep_gtex_junctions.py`` leads to): per track,
whether the store's non-zero cells are the cells the junction tables put a site in, whether their values rank alike,
and how much of the signal lies in cells with an annotated site of the track's kind and strand. Both hold the whole
``target.f16`` in memory.

    uv run python scripts/kron_dna/check_stranded_store.py replaces NEW_STORE OLD_STORE OUT.json [--splice SPLICE_SITES_DIR]

``replaces`` reads a rebuilt store against the store it replaces, channel by channel, before it is handed over (it
was written after a handover, 20 Dec 2026: a strand correction made by hand in one table was lost when the table was
written again, and "the newest processing run" took a run with almost no signal). For every channel whose files
changed: which strand of the old store it follows, and the share of bases it covers against the old file's. With
``--splice``, every stranded RNA-seq channel of the new store is also read against the genes. It exits 1 when a
channel is flagged, so a job that runs it fails where a reader would have had to look.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False)


def cell_flags(labels: np.ndarray, cells: int, bin: int, step: int = 1 << 20) -> np.ndarray:
    """Per cell, the bitwise OR of its bases' labels (``labels`` per base; a last cell may be short)."""
    out = np.zeros(cells, dtype=labels.dtype)
    for k in range(0, cells, step):
        x = np.asarray(labels[k * bin:(k + step) * bin])
        x = np.pad(x, (0, (-len(x)) % bin)).reshape(-1, bin)
        out[k:k + len(x)] = np.bitwise_or.reduce(x, axis=1)
    return out


def cell_of(start: np.ndarray, end: np.ndarray, offset: np.ndarray, pos: np.ndarray, bin: int) -> np.ndarray:
    """The store cell of each 0-based position of one chromosome, whose placed stretches are ``[start, end)`` (sorted)
    at global ``offset``; -1 for a position in none of them."""
    k = np.searchsorted(start, pos, side="right") - 1
    j = np.maximum(k, 0)
    return np.where((k >= 0) & (pos < end[j]), (offset[j] + pos - start[j]) // bin, -1)


def rank_r(a: np.ndarray, b: np.ndarray) -> float:
    rank = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(np.float64)
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def bit(flags: np.ndarray, k: int) -> np.ndarray:
    return (flags >> k) & 1 > 0


@app.command()
def tss(store: Path, labels: Path, out: Path) -> None:
    meta = json.loads((store / "binned.json").read_text())
    n, t, b = meta["cells"], meta["n_tracks"], meta["bin"]
    bits = json.loads((labels / "labels.json").read_text())["bits"]
    flags = cell_flags(np.memmap(labels / "labels.u16", dtype=np.uint16, mode="r"), n, b)
    plus, minus = bit(flags, bits["tss_plus"]), bit(flags, bits["tss_minus"])
    plus, minus = plus & ~minus, minus & ~plus
    tgt = np.fromfile(store / "target.f16", dtype=np.float16).reshape(n, t)
    rows = []
    for j, i in enumerate(meta["ids"]):
        col = np.nan_to_num(tgt[:, j].astype(np.float32))
        rows.append(dict(id=i, mean_all=float(col.mean(dtype=np.float64)), at_plus_tss=float(col[plus].mean(dtype=np.float64)),
                         at_minus_tss=float(col[minus].mean(dtype=np.float64))))
    out.write_text(json.dumps(dict(cells=n, plus_cells=int(plus.sum()), minus_cells=int(minus.sum()), rows=rows)))
    own = np.array([r["at_plus_tss"] if r["id"].endswith("_P") else r["at_minus_tss"] for r in rows])
    oth = np.array([r["at_minus_tss"] if r["id"].endswith("_P") else r["at_plus_tss"] for r in rows])
    allm = np.array([r["mean_all"] for r in rows])
    ok = allm > 0
    typer.echo(f"{t} tracks, {int((~ok).sum())} with zero total: {[r['id'] for r, o in zip(rows, ok) if not o]}")
    typer.echo("own TSS / all cells: median %.1f, min %.1f" % (np.median(own[ok] / allm[ok]), (own[ok] / allm[ok]).min()))
    r = own[ok] / np.maximum(oth[ok], 1e-12)
    typer.echo("own TSS / other-strand TSS: median %.1f, min %.2f, tracks under 2: %d" % (np.median(r), r.min(), int((r < 2).sum())))
    typer.echo(f"lowest: {sorted(zip(r.round(2).tolist(), [x['id'] for x, o in zip(rows, ok) if o]))[:8]}")


@app.command()
def splice(store: Path, tables: Path, labels: Path, out: Path, name: str = "hg38") -> None:
    import polars as pl

    from kron_core.paths import interim_dir

    spec = importlib.util.spec_from_file_location("prep_gtex_junctions", Path(__file__).with_name("prep_gtex_junctions.py"))
    gtex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gtex)
    meta = json.loads((store / "binned.json").read_text())
    n, t, b = meta["cells"], meta["n_tracks"], meta["bin"]
    tgt = np.fromfile(store / "target.f16", dtype=np.float16).reshape(n, t)
    idx = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet").sort("chrom", "start")
    lay = {(c[0] if isinstance(c, tuple) else c): (p["start"].to_numpy(), p["end"].to_numpy(), p["offset"].to_numpy())
           for c, p in idx.partition_by("chrom", as_dict=True).items()}
    bits = json.loads((labels / "splice.json").read_text())["bits"]
    flags = cell_flags(np.memmap(labels / "splice.u8", dtype=np.uint8, mode="r"), n, b)
    book = json.loads((tables / "tissues.json").read_text())
    rows = []
    for s in sorted(book):
        tab = pl.read_parquet(tables / f"{s}.parquet").filter(pl.col("chrom").is_in(list(lay)) & pl.col("strand").is_in(["+", "-"]))
        want: dict = {}
        for chrom, part in tab.partition_by("chrom", as_dict=True).items():
            chrom = chrom[0] if isinstance(chrom, tuple) else chrom
            for key, (pos, val) in gtex.site_counts(part["start"].to_numpy(), part["end"].to_numpy(), part["strand"].to_numpy(),
                                                    part["reads"].to_numpy().astype(np.float64)).items():
                c = cell_of(*lay[chrom], pos, b)
                want.setdefault(key, []).append((c[c >= 0], val[c >= 0]))
        for (kind, sign), parts in want.items():
            tid = f"{s}-{kind}_{'P' if sign == '+' else 'M'}"
            exp = np.bincount(np.concatenate([p[0] for p in parts]), weights=np.concatenate([p[1] for p in parts]), minlength=n)
            col = np.nan_to_num(tgt[:, meta["ids"].index(tid)].astype(np.float32))
            has_e, has_s = exp > 0, col > 0
            both = has_e & has_s
            own = bit(flags, bits[f"{kind}_{'plus' if sign == '+' else 'minus'}"])
            oth = bit(flags, bits[f"{kind}_{'minus' if sign == '+' else 'plus'}"])
            own, oth = own & ~oth, oth & ~own
            rows.append(dict(id=tid, expected_cells=int(has_e.sum()), store_cells=int(has_s.sum()), both=int(both.sum()),
                             spearman=rank_r(exp[both], col[both]),
                             share_of_signal_at_own_sites=float(col[own].sum(dtype=np.float64) / max(col.sum(dtype=np.float64), 1e-12)),
                             mean_own=float(col[own].mean()), mean_other=float(col[oth].mean()),
                             own_sites_with_signal=float(has_s[own].mean())))
    out.write_text(json.dumps(rows))
    a = lambda k: np.array([r[k] for r in rows], dtype=np.float64)
    typer.echo(f"{len(rows)} tracks")
    typer.echo("store cells with signal that the tables give: min %.4f; table cells found in the store: min %.4f" %
               ((a("both") / a("store_cells")).min(), (a("both") / a("expected_cells")).min()))
    typer.echo("rank correlation, table cell sums vs store: min %.4f median %.4f" % (a("spearman").min(), np.median(a("spearman"))))
    typer.echo("share of the signal at annotated sites of own kind and strand: min %.3f median %.3f" %
               (a("share_of_signal_at_own_sites").min(), np.median(a("share_of_signal_at_own_sites"))))
    r = a("mean_own") / np.maximum(a("mean_other"), 1e-12)
    typer.echo("own-strand sites / other-strand sites: min %.1f median %.1f" % (r.min(), np.median(r)))
    typer.echo("annotated own sites with signal: min %.3f median %.3f" % (a("own_sites_with_signal").min(), np.median(a("own_sites_with_signal"))))


@app.command()
def source(store: Path, bigwigs: Path, out: Path, chrom: str = "chr1", below: float = 0.95, name: str = "hg38",
           log2_ratio: bool = False,
           part: str = typer.Option("", help="K/N: only the tracks whose channel is K modulo N, so N jobs share a "
                                             "store of many tracks (each writes its own OUT)")) -> None:
    """Every cell of ``chrom`` against the bigWig read again, for the tracks whose sampled check at build time
    (``check_pearson_cells_vs_bigwig``, a few thousand cells: for a sparse track a handful with signal) fell under
    ``below``: Pearson and rank correlation of the cell means of log1p signal, and the share of the source's
    signal-bearing cells that are zero in the store."""
    import polars as pl
    import pyBigWig

    from kron_core.paths import interim_dir
    from kron_dna.prep.bigwig import Mean, Pow2, Signed

    meta = json.loads((store / "binned.json").read_text())
    n, t, b = meta["cells"], meta["n_tracks"], meta["bin"]
    lg = np.memmap(store / "log1p.f16", dtype=np.float16, mode="r", shape=(n, t))
    idx = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet").filter(pl.col("chrom") == chrom).sort("start")
    rows = []
    pk, pn = (int(v) for v in part.split("/")) if isinstance(part, str) and part else (0, 1)
    for k, tr in enumerate(meta["tracks"]):
        r0 = tr.get("check_pearson_cells_vs_bigwig")
        if k % pn != pk or (r0 is not None and r0 == r0 and r0 >= below):
            continue
        # a channel of several files (an experiment's replicates) is their per-base mean, as the store was built
        each = [(Pow2 if log2_ratio else Signed)(pyBigWig.open(str(bigwigs / f"{m}.bigWig"))) for m in tr["file"].split("+")]
        bw = each[0] if len(each) == 1 else Mean(each)
        xs, ys = [], []
        for s0, e0, off in zip(idx["start"], idx["end"], idx["offset"]):
            c0, c1 = -(-off // b), (off + e0 - s0) // b               # whole cells inside the stretch
            if c1 <= c0:
                continue
            a = s0 + c0 * b - off
            raw = bw.values(chrom, a, a + (c1 - c0) * b, numpy=True)
            # as the store was built: a ratio from its log2; a file of negative numbers turned (a minus strand);
            # in a file of both signs the negative values are no signal
            raw = np.maximum(np.nan_to_num(raw), 0)
            xs.append(np.log1p(raw).reshape(c1 - c0, b).mean(1))
            ys.append(np.asarray(lg[c0:c1, k], dtype=np.float64))
        bw.close()
        x, y = np.concatenate(xs), np.concatenate(ys)
        has = x > 0
        rows.append(dict(id=tr["id"], sampled=r0, pearson=float(np.corrcoef(x, y)[0, 1]),
                         spearman_signal_cells=rank_r(x[has], y[has]) if has.sum() > 2 else float("nan"),
                         signal_cells=int(has.sum()), lost=float((y[has] == 0).mean()) if has.any() else 0.0,
                         spurious=int(((y > 0) & ~has).sum())))
        typer.echo(json.dumps(rows[-1]))
    out.write_text(json.dumps(rows))
    if rows:
        a_ = lambda key: np.array([r[key] for r in rows], dtype=np.float64)
        typer.echo(f"{len(rows)} tracks on {chrom}: Pearson min {np.nanmin(a_('pearson')):.4f} median "
                   f"{np.nanmedian(a_('pearson')):.4f}; signal cells zero in the store: max {a_('lost').max():.3f}; "
                   f"store cells with signal the source lacks: {int(a_('spurious').sum())}")


def replaced_rows(new: Path, old: Path, start: int = 32_000_000, bases: int = 128_000_000,
                  splice: Path | None = None) -> list[dict]:
    """One row per channel of ``new`` whose files differ from ``old``'s, and with ``splice`` one per stranded
    RNA-seq channel besides. Read on the cells of ``bases`` bases from global base ``start`` of the layout:

    - ``own`` and ``other``: Pearson of the channel's log1p cells with the old store's channel of the same id and
      with the old channel of the other strand. A channel that follows the other strand has its files exchanged
      against the old store (which of the two stores is right, the genes say: ``strand_ratio``);
    - ``covered``: the share of bases the channel's files hold a value on, over the old channel's;
    - ``strand_ratio`` (``splice``: a splice-sites folder, ``splice.u8`` and its ``bits``): the mean target in the
      cells with an annotated splice site of the channel's own strand alone over those of the other strand alone.
      A stranded RNA-seq channel reads well above 1; one whose strands are exchanged, well below."""
    a, b = (json.loads((s / "binned.json").read_text()) for s in (new, old))
    if a["ids"] != b["ids"] or a["bin"] != b["bin"] or a["cells"] != b["cells"]:
        raise ValueError("the two stores differ in channel ids, cell size or layout: not a store and its rebuild")
    ids, t, cells, bin_ = a["ids"], len(a["ids"]), a["cells"], a["bin"]
    lo = min(start // bin_, cells - 1)
    n = min(bases // bin_, cells - lo)
    at = {i: k for k, i in enumerate(ids)}
    partner = lambda i: at.get(i[:-1] + ("M" if i.endswith("_P") else "P")) if i.endswith(("_P", "_M")) else None
    files = lambda tr: list(tr.get("files") or [tr["file"]])
    changed = [k for k in range(t) if files(a["tracks"][k]) != files(b["tracks"][k])]
    rows = {k: dict(id=ids[k], files_new=files(a["tracks"][k]), files_old=files(b["tracks"][k]), changed=True)
            for k in changed}
    if changed:
        A, B = (np.memmap(s / "log1p.f16", dtype=np.float16, mode="r", shape=(cells, t)) for s in (new, old))
        col = lambda m, k: np.asarray(m[lo:lo + n, k], dtype=np.float32)
        r = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
        for k in changed:
            x, p = col(A, k), partner(ids[k])
            rows[k].update(own=r(x, col(B, k)), other=r(x, col(B, p)) if p is not None else None,
                           covered=(1 - a["tracks"][k]["nan_share"]) / max(1 - b["tracks"][k]["nan_share"], 1e-12),
                           constants_kept=(a["scales"][k], a["nonzero_mean"][k]) == (b["scales"][k], b["nonzero_mean"][k]))
    if splice is not None:
        bits = json.loads((splice / "splice.json").read_text())["bits"]
        lab = np.memmap(splice / "splice.u8", dtype=np.uint8, mode="r")
        f = np.bitwise_or.reduce(np.asarray(lab[lo * bin_:(lo + n) * bin_]).reshape(n, bin_), axis=1)
        plus = bit(f, bits["donor_plus"]) | bit(f, bits["acceptor_plus"])
        minus = bit(f, bits["donor_minus"]) | bit(f, bits["acceptor_minus"])
        plus, minus = plus & ~minus, minus & ~plus
        T = np.memmap(new / "target.f16", dtype=np.float16, mode="r", shape=(cells, t))
        for k, i in enumerate(ids):
            if partner(i) is None or "RNA-seq" not in a["assays"][k]:
                continue
            x = np.asarray(T[lo:lo + n, k], dtype=np.float64)
            mp, mm = float(x[plus].mean()) if plus.any() else 0.0, float(x[minus].mean()) if minus.any() else 0.0
            own, oth = (mp, mm) if i.endswith("_P") else (mm, mp)
            rows.setdefault(k, dict(id=i, files_new=files(a["tracks"][k]), changed=False))["strand_ratio"] = own / max(oth, 1e-12)
    return [rows[k] for k in sorted(rows)]


def flagged(rows: list[dict], coverage_floor: float = 0.5, strand_floor: float = 2.0) -> list[dict]:
    """The rows a reader must look at, each with its ``why``: a changed channel that follows the old store's other
    strand, one that covers under ``coverage_floor`` of the bases its old files did, and a stranded RNA-seq channel
    whose own-strand splice sites carry under ``strand_floor`` times the other strand's signal."""
    out = []
    for r in rows:
        why = []
        if r.get("other") is not None and r.get("own") is not None and r["other"] > r["own"]:
            why.append("follows the other strand of the store it replaces")
        if r.get("covered") is not None and r["covered"] < coverage_floor:
            why.append(f"covers {r['covered']:.3f} of the bases its old files did")
        if r.get("strand_ratio") is not None and r["strand_ratio"] < strand_floor:
            why.append(f"own-strand splice sites carry {r['strand_ratio']:.2f} times the other strand's signal")
        if why:
            out.append(dict(r, why=why))
    return out


@app.command()
def replaces(new: Path, old: Path, out: Path, start: int = 32_000_000, bases: int = 128_000_000,
             splice: Path = typer.Option(None, help="a splice-sites folder: stranded RNA-seq channels against the genes"),
             coverage_floor: float = 0.5, strand_floor: float = 2.0) -> None:
    """A rebuilt store against the store it replaces (:func:`replaced_rows`, :func:`flagged`); exit 1 on a flag."""
    rows = replaced_rows(new, old, start, bases, splice if isinstance(splice, Path) else None)
    bad = flagged(rows, coverage_floor, strand_floor)
    out.write_text(json.dumps(dict(new=new.name, old=old.name, start=start, bases=bases, rows=rows, flagged=bad), indent=1))
    ch = [r for r in rows if r["changed"]]
    sr = [r["strand_ratio"] for r in rows if r.get("strand_ratio") is not None]
    typer.echo(f"{new.name} against {old.name}: {len(ch)} channels on other files"
               + (f", lowest correlation with their old channel {np.nanmin([r['own'] for r in ch]):.3f}, lowest share "
                  f"of the old coverage {min(r['covered'] for r in ch):.3f}" if ch else "")
               + (f"; {len(sr)} stranded RNA-seq channels against the genes, lowest ratio {min(sr):.2f}" if sr else "")
               + f"; flagged: {len(bad)}")
    for r in bad:
        typer.echo(f"  {r['id']}: {'; '.join(r['why'])}", err=True)
    raise typer.Exit(1 if bad else 0)


@app.command()
def methyl(store: Path, labels: Path, out: Path, sample: int = 2_000_000) -> None:
    """A methylation store (``prep_methyl.py``) against what is known of methylation: per experiment the share of
    known cells, the mean fraction over them and over the known cells holding an annotated TSS (promoter CpG islands
    are unmethylated: far lower); and, over ``sample`` cells, how experiments of one biosample agree with each other
    against experiments of different biosamples."""
    meta = json.loads((store / "methyl.json").read_text())
    n, t, b = meta["cells"], meta["n_tracks"], meta["bin"]
    f = np.fromfile(store / "fraction.f16", dtype=np.float16).reshape(n, t)
    bits = json.loads((labels / "labels.json").read_text())["bits"]
    flags = cell_flags(np.memmap(labels / "labels.u16", dtype=np.uint16, mode="r"), n, b)
    tss = bit(flags, bits["tss_plus"]) | bit(flags, bits["tss_minus"])
    rows = []
    for j, tr in enumerate(meta["tracks"]):
        col = f[:, j].astype(np.float32)
        known = np.isfinite(col)
        rows.append(dict(id=tr["id"], biosample=tr["biosample"], known=float(known.mean()),
                         mean=float(col[known].mean()), at_tss=float(col[known & tss].mean()),
                         known_at_tss=float(known[tss].mean())))
    pick = np.sort(np.random.default_rng(0).choice(n, size=min(sample, n), replace=False))
    x = f[pick].astype(np.float32)
    same, other = [], []
    for i in range(t):
        for j in range(i + 1, t):
            ok = np.isfinite(x[:, i]) & np.isfinite(x[:, j])
            if ok.sum() > 1000:
                r = float(np.corrcoef(x[ok, i], x[ok, j])[0, 1])
                (same if rows[i]["biosample"] == rows[j]["biosample"] else other).append(r)
    out.write_text(json.dumps(dict(rows=rows, same=same, other=other)))
    a_ = lambda key: np.array([r[key] for r in rows])
    typer.echo(f"{t} experiments: known cells min {a_('known').min():.3f} median {np.median(a_('known')):.3f}; "
               f"mean fraction min {a_('mean').min():.3f} median {np.median(a_('mean')):.3f} max {a_('mean').max():.3f}")
    typer.echo(f"at TSS cells: median {np.median(a_('at_tss')):.3f}, highest {a_('at_tss').max():.3f} "
               f"({rows[int(a_('at_tss').argmax())]['id']}); TSS / all, highest ratio {(a_('at_tss') / a_('mean')).max():.2f}")
    if same and other:
        typer.echo(f"agreement over cells: same biosample median r {np.median(same):.3f} ({len(same)} pairs, lowest "
                   f"{min(same):.3f}), different biosamples median r {np.median(other):.3f} ({len(other)} pairs)")
    low = sorted(rows, key=lambda r: r["mean"])[:5]
    typer.echo("lowest mean fraction: " + "; ".join(f"{r['id']} {r['biosample']} {r['mean']:.2f}" for r in low))


if __name__ == "__main__":
    app()
