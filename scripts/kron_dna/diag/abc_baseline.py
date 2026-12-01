"""Annotation-only baselines for the CRISPRi enhancer-gene pairs: distance, accessibility, and their product.

    uv run python scripts/kron_dna/diag/abc_baseline.py PAIRS.parquet OUT.parquet [--reach 1000000]

No model: each pair (an element ``del_start:del_end`` and a gene's TSS ``read_pos``) is scored from measured tracks of
its cell type alone, so a model's score on the same pairs can be read against what annotation already gives:

- ``score_distance``: minus the distance (the closest element wins);
- ``score_access``: accessibility at the element, the summed signal of the 128-base cells it touches (DNase of the
  cell type from ``dnase-rest-v2-bin128``; ATAC where there is no DNase: GM12878);
- ``score_abc``: accessibility x contact, contact = 1 / max(distance, 5 kb) (the power law the Activity-by-Contact
  model falls back on without Hi-C, exponent 1);
- ``score_abc_share``: that product over the same product summed over every cell within ``--reach`` of the TSS, the
  ABC score's share of a gene's total (Fulco et al. 2019), with accessibility alone as the activity.

H3K27ac, the other half of ABC's activity, is not in the hg38 stores for K562 (most pairs), so activity is
accessibility only. Prints AUPRC by distance bin for all pairs, chr3/10/16 and chr8/9, as ``egrad.py`` does.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

# cell type -> (store, channel id): accessibility of that cell type
ACCESS = {"K562": ("dnase-rest-v2-bin128", "ENCFF720BED"), "HCT116": ("dnase-rest-v2-bin128", "ENCFF441KCY"),
          "WTC11": ("dnase-rest-v2-bin128", "ENCFF366SHD"), "Jurkat": ("dnase-rest-v2-bin128", "ENCFF799GDL"),
          "GM12878": ("atac-v1-bin128", "ATAC|GM12878")}
FLOOR = 5000


def ap(score: np.ndarray, label: np.ndarray) -> float:
    """Average precision with tied scores counted together (sklearn's, as ``egrad.py``), nan without a positive."""
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(label.astype(int), score)) if label.sum() else float("nan")


def contact(distance: np.ndarray, floor: int = FLOOR) -> np.ndarray:
    """1 / max(|distance|, floor): contact falling with distance, flat inside ``floor``."""
    return 1.0 / np.maximum(np.abs(distance).astype(np.float64), float(floor))


def abc_scores(signal: np.ndarray, first: int, tss_cell: int, lo: int, hi: int, b: int, reach: int) -> tuple[float, float, float]:
    """(accessibility, accessibility x contact, its share) of the element cells ``lo:hi`` for a TSS in cell
    ``tss_cell``; ``signal`` holds the cells from ``first`` on, at ``b`` bases each."""
    cells = np.arange(lo, hi)
    acc = signal[cells - first].astype(np.float64)
    c = contact((cells - tss_cell) * b)
    num = float((acc * c).sum())
    span = np.arange(max(first, tss_cell - reach // b), min(first + len(signal), tss_cell + reach // b + 1))
    den = float((signal[span - first].astype(np.float64) * contact((span - tss_cell) * b)).sum())
    return float(acc.sum()), num, (num / den if den > 0 else 0.0)


def main(pairs: Path, out: Path, reach: int = 1_000_000) -> None:
    import polars as pl

    from kron_core.paths import interim_dir

    idx = pl.read_parquet(interim_dir("genome", "hg38") / "contigs.parquet").sort("offset")
    piece = {}
    for r in idx.iter_rows(named=True):
        piece.setdefault(r["chrom"], []).append((int(r["start"]), int(r["end"]), int(r["offset"])))

    def at(chrom: str, pos: int) -> int | None:
        for s, e, off in piece.get(chrom, ()):
            if s <= pos < e:
                return off + pos - s
        return None

    t = pl.read_parquet(pairs).filter(pl.col("distance").abs() < reach)
    stores, rows = {}, []
    for r in t.iter_rows(named=True):
        store, channel = ACCESS[r["cell_type"]]
        if (store, channel) not in stores:
            root = interim_dir("tracks", "hg38") / store
            j = json.loads((root / "binned.json").read_text())
            m = np.memmap(root / "log1p.f16", dtype=np.float16, mode="r").reshape(-1, len(j["ids"]))
            stores[(store, channel)] = (m, j["ids"].index(channel), int(j["bin"]))
        m, k, b = stores[(store, channel)]
        g_tss, g_lo = at(r["chrom"], int(r["read_pos"])), at(r["chrom"], int(r["del_start"]))
        g_hi = at(r["chrom"], max(int(r["del_end"]), int(r["del_start"]) + 1) - 1)
        row = dict(gene=r["gene"], cell_type=r["cell_type"], distance=r["distance"], regulated=r["regulated"],
                   bench_set=r["bench_set"], chrom=r["chrom"], del_start=r["del_start"], del_end=r["del_end"],
                   split=r["split"], score_distance=-float(abs(r["distance"])))
        if None in (g_tss, g_lo, g_hi):                # an end in an assembly gap: no measured signal to score with
            rows.append(dict(**row, score_access=0.0, score_abc=0.0, score_abc_share=0.0))
            continue
        tss_cell, lo, hi = g_tss // b, g_lo // b, g_hi // b + 1
        first = max(0, min(lo, tss_cell - reach // b))
        last = min(m.shape[0], max(hi, tss_cell + reach // b + 1))
        signal = np.expm1(np.asarray(m[first:last, k], dtype=np.float32))
        a_, n_, s_ = abc_scores(signal, first, tss_cell, lo, hi, b, reach)
        rows.append(dict(**row, score_access=a_, score_abc=n_, score_abc_share=s_))
    df = pl.DataFrame(rows)
    df.write_parquet(out)
    sets = [("all pairs", df), ("chr3/10/16", df.filter(pl.col("chrom").is_in(["chr3", "chr10", "chr16"]))),
            ("chr8/9", df.filter(pl.col("chrom").is_in(["chr8", "chr9"])))]
    for lo_, hi_ in ((0, 10_000), (10_000, 100_000), (100_000, reach)):
        for name, ds in sets:
            d = ds.filter((pl.col("distance").abs() >= lo_) & (pl.col("distance").abs() < hi_))
            lab = d["regulated"].to_numpy()
            if not len(d) or not lab.any():
                continue
            typer.echo(f"{lo_ // 1000}-{hi_ // 1000} kb | {name}: {len(d)} pairs, {int(lab.sum())} positive | "
                       + ", ".join(f"{c[6:]} {ap(d[c].to_numpy(), lab):.3f}" for c in
                                   ("score_distance", "score_access", "score_abc", "score_abc_share")))


if __name__ == "__main__":
    typer.run(main)
