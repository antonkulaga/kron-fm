"""ChIP over a smoothed control, from two coverage bigWigs of whole counts.

    uv run --with pyBigWig python scripts/kron_dna/reads_t2t/chip_ratio.py CHIP.bigWig CONTROL.bigWig OUT.bigWig

The plain ratio ``(chip + 1) / (control + 1)`` per 8-base bin follows the control's noise: where the control happens
to have few reads the ratio rises, so a track is anti-correlated with its own control (-0.2 to -0.5 on CHM13 chr20,
1 Dec) and two marks divided by one control correlate with each other. Here the control is replaced by the local
background peak callers use: per bin the largest of the control there, its mean over ``--windows`` bases around it
(1 kb and 10 kb) and its genome mean. Both sides are first scaled to the smaller library (the sum of coverage, as
deepTools' ``readCount``), and the pseudocount stays 1.

``--pseudo 0`` gives the fold enrichment of a peak caller's signal track, ``chip / background``: a bin with no ChIP
read is 0, as in ENCODE's "fold change over control" files, where ``--pseudo 1`` makes it ``1 / (background + 1)``
and no cell of the track is ever zero. A track that shares a model's output with such an ENCODE file must be made
with 0 (20 Dec: thirteen species' liver tracks made with 1 pulled the human liver outputs up to their floor). The
background is never under the control's genome mean, so the division is safe wherever the control has reads.

Both inputs are coverage at ``--bin`` bases without normalisation (``bamCoverage --binSize 8 --extendReads 200
--normalizeUsing None``), on the same chromosomes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import typer


def moving_mean(x: np.ndarray, width: int) -> np.ndarray:
    """The mean of ``x`` over ``width`` values centred on each (fewer at the ends)."""
    c = np.cumsum(np.r_[0.0, x.astype(np.float64)])
    h, i = width // 2, np.arange(len(x))
    lo, hi = np.clip(i - h, 0, len(x)), np.clip(i + h + 1, 0, len(x))
    return ((c[hi] - c[lo]) / (hi - lo)).astype(np.float32)


def background(control: np.ndarray, genome_mean: float, widths: tuple[int, ...]) -> np.ndarray:
    """Per bin the largest of the control, its moving means over ``widths`` bins and ``genome_mean``."""
    out = np.maximum(control, np.float32(genome_mean))
    for w in widths:
        if w > 1:
            out = np.maximum(out, moving_mean(control, w))
    return out


def smoothed_ratio(chip: np.ndarray, control: np.ndarray, chip_scale: float, control_scale: float,
                   control_mean: float, widths: tuple[int, ...], pseudo: float = 1.0) -> np.ndarray:
    """``(chip * chip_scale + pseudo) / (background(control * control_scale) + pseudo)``; ``control_mean`` is the
    scaled control's genome mean."""
    if pseudo <= 0 and control_mean <= 0:
        raise ValueError("pseudo 0 needs a control with reads: its genome mean is the background's floor")
    bg = background(control.astype(np.float32) * np.float32(control_scale), control_mean, widths)
    return ((chip.astype(np.float32) * np.float32(chip_scale) + pseudo) / (bg + pseudo)).astype(np.float32)


def scales(chip_sum: float, control_sum: float) -> tuple[float, float]:
    """Factors that bring the larger of two libraries down to the smaller (1 for the smaller)."""
    low = min(chip_sum, control_sum)
    return (low / chip_sum if chip_sum > 0 else 1.0, low / control_sum if control_sum > 0 else 1.0)


def bins_of(bw, chrom: str, length: int, b: int) -> np.ndarray:
    """A chromosome's coverage as one value per ``b`` bases (the mean of its bases; the last bin may be short)."""
    v = np.nan_to_num(np.asarray(bw.values(chrom, 0, length, numpy=True), dtype=np.float32))
    n = -(-length // b)
    pad = np.zeros(n * b, dtype=np.float32)
    pad[:length] = v
    out = pad.reshape(n, b).sum(1)
    cnt = np.full(n, b, dtype=np.float32)
    cnt[-1] = length - (n - 1) * b
    return out / cnt


def main(chip: Path, control: Path, out: Path, bin: int = 8, windows: str = "1000,10000", pseudo: float = 1.0) -> None:
    import pyBigWig

    a, c = pyBigWig.open(str(chip)), pyBigWig.open(str(control))
    chroms = dict(a.chroms())
    assert chroms == dict(c.chroms()), "the two files are not on the same chromosomes"
    widths = tuple(max(1, int(w) // bin) for w in windows.split(","))
    sum_a = sum(a.stats(ch, 0, n, type="sum", exact=True)[0] or 0.0 for ch, n in chroms.items())
    sum_c = sum(c.stats(ch, 0, n, type="sum", exact=True)[0] or 0.0 for ch, n in chroms.items())
    s_a, s_c = scales(sum_a, sum_c)
    mean_c = sum_c * s_c / sum(chroms.values())
    tmp = str(out) + ".part"
    o = pyBigWig.open(tmp, "w")
    o.addHeader(list(chroms.items()))
    for ch, n in chroms.items():
        r = smoothed_ratio(bins_of(a, ch, n, bin), bins_of(c, ch, n, bin), s_a, s_c, mean_c, widths, pseudo)
        full = n // bin
        if full:
            o.addEntries(ch, 0, values=r[:full].tolist(), span=bin, step=bin)
        if n % bin:
            o.addEntries([ch], [full * bin], ends=[n], values=[float(r[-1])])
    o.close()
    a.close()
    c.close()
    Path(tmp).rename(out)
    typer.echo(f"{out.name}: chip x{s_a:.4g}, control x{s_c:.4g}, control genome mean {mean_c:.4g}, windows {windows}")


if __name__ == "__main__":
    typer.run(main)
