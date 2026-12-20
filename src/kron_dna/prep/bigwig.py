"""bigWig signal for every track store: calibration (the encoding's scale and the non-zero mean, both on the training
split only) and one scan of a track over a layout that counts NaN, negative and unobserved stretches."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kron_dna.prep.transforms import encode_u8

CHUNK = 1 << 22


class Signed:
    """A bigWig read with non-negative signal whatever its sign convention. ENCODE's minus-strand signal files of
    PRO-cap and eCLIP hold their values as negative numbers (header: maximum 0 or below); read as they are, every
    value would be clipped to zero and the track would be empty. ``sign`` is -1 for such a file, else 1, and
    ``values`` returns the signal times it; everything else is the bigWig's own."""

    def __init__(self, bw) -> None:
        h = bw.header()
        self.bw, self.sign = bw, (-1.0 if h["maxVal"] <= 0 and h["minVal"] < 0 else 1.0)

    def values(self, *a, **k):
        x = self.bw.values(*a, **k)
        return x if self.sign > 0 else -x

    def chroms(self, *a):
        return self.bw.chroms(*a)

    def header(self):
        return self.bw.header()

    def close(self) -> None:
        self.bw.close()


class Pow2(Signed):
    """A bigWig of log2 ratios (ChIP over control as the T2T consortium's enrichment tracks give it, about -4 to 10)
    read as the ratio itself, ``2 ** value``: non-negative, 1 where ChIP equals control, as ENCODE's fold change over
    control. A missing value stays missing."""

    def __init__(self, bw) -> None:
        self.bw, self.sign = bw, 1.0

    def values(self, *a, **k):
        return np.exp2(self.bw.values(*a, **k))


class Mean:
    """Several bigWigs of one channel read as their per-base mean: an experiment's replicates, where ENCODE publishes
    one signal file per replicate and none pooled. Each file weighs alike. A position without a value in a file
    counts as zero there, and so does a contig the file does not list (a count file leaves out what holds no
    read); a position without a value in every file stays missing, and a contig no file lists is unobserved, as for
    one file. ``sign`` is the files' common one (:class:`Signed`); files of unlike sign are refused."""

    def __init__(self, bws) -> None:
        self.bws = list(bws)
        signs = {b.sign for b in self.bws}
        if not self.bws or len(signs) != 1:
            raise ValueError(f"a channel's files must share one sign convention, got {sorted(signs)}")
        self.sign = signs.pop()
        self._have = [b.chroms() for b in self.bws]

    def chroms(self, *a):
        out: dict = {}
        for h in self._have:
            for c, n in h.items():
                out[c] = max(out.get(c, 0), n)
        return out.get(a[0]) if a else out

    def values(self, c, a, z, numpy=True):
        tot = np.zeros(z - a, dtype=np.float64)
        seen = np.zeros(z - a, dtype=bool)
        for b, h in zip(self.bws, self._have):
            n = min(z, h.get(c, 0))                              # a shorter or absent contig: zeros past its end
            if n <= a:
                continue
            x = np.asarray(b.values(c, a, n, numpy=True), dtype=np.float64)
            ok = np.isfinite(x)
            tot[:n - a] += np.where(ok, x, 0.0)
            seen[:n - a] |= ok
        out = (tot / len(self.bws)).astype(np.float32)
        out[~seen] = np.nan
        return out

    def close(self) -> None:
        for b in self.bws:
            b.close()


def sample_windows(rows, rng, n, width=100_000, have=None, split=None, tries=200_000):
    """``n`` windows of ``width`` bases at random on contigs the bigWig lists; with ``split``, only windows whose bases
    are at least 90 % training split (code 1), so held-out chromosomes never calibrate an encoding."""
    out = []
    for _ in range(tries):
        if len(out) >= n:
            break
        c, s, e, off = rows[int(rng.integers(0, len(rows)))]
        if e - s < width or (have is not None and c not in have):
            if all(r[2] - r[1] < width for r in rows):
                break
            continue
        a = int(rng.integers(s, e - width))
        g = off + (a - s)
        if split is not None and float((np.asarray(split[g:g + width]) == 1).mean()) < 0.9:
            continue
        out.append((c, a, g))
    return out


def scale_of(bw, rows, percentile: float = 99.99, split=None, n: int = 200) -> float:
    """The encoding's scale: log1p of the ``percentile`` of non-zero signal over ``n`` sampled training windows."""
    have = bw.chroms()
    vals = [np.nan_to_num(bw.values(c, a, a + 100_000, numpy=True))
            for c, a, _ in sample_windows(rows, np.random.default_rng(0), n, have=have, split=split)]
    v = np.concatenate([x[x > 0] for x in vals]) if vals else np.array([1.0])
    return float(max(np.log1p(np.percentile(v, percentile)) if v.size else 1.0, 1e-3))


def nonzero_mean(bw, rows, scale: float, split, n: int = 400) -> float:
    """The mean decoded signal over non-zero training bases of ``n`` sampled windows (the target's divisor)."""
    tot = cnt = 0.0
    for c, a, g in sample_windows(rows, np.random.default_rng(1), n, have=bw.chroms(), split=split):
        x = np.nan_to_num(bw.values(c, a, a + 100_000, numpy=True))
        u = encode_u8(x, scale)
        d = np.expm1(u.astype(np.float64) / 255.0 * scale)
        m = (np.asarray(split[g:g + 100_000]) == 1) & (u > 0)
        tot += float(d[m].sum())
        cnt += float(m.sum())
    return tot / cnt if cnt else 1.0


@dataclass
class ScanStats:
    nan: int = 0
    seen: int = 0
    negative: int = 0
    unobserved: list = field(default_factory=list)

    def info(self) -> dict:
        return {"nan_share": self.nan / max(self.seen, 1), "observed_bases": self.seen,
                "negative_values": self.negative, "unobserved_contigs": self.unobserved}


def scan(bw, rows, stats: ScanStats, chunk: int = CHUNK):
    """Every contig of the layout the bigWig covers, in chunks: yields (global offset, values) with NaN as 0 and
    counts NaN, negative values and the contigs the bigWig does not cover (recorded in ``stats``, left to the store's
    zeros)."""
    have = bw.chroms()
    for c, s, e, off in rows:
        if c not in have or have[c] < e:
            stats.unobserved.append(f"{c}:{s}-{e}")
            continue
        for a in range(s, e, chunk):
            z = min(a + chunk, e)
            x = bw.values(c, a, z, numpy=True)
            bad = ~np.isfinite(x)
            stats.nan += int(bad.sum())
            stats.seen += z - a
            x = np.where(bad, 0.0, x)
            stats.negative += int((x < 0).sum())
            yield off + (a - s), x
