"""A chain-file liftover, small and refusing: map hg19 intervals to hg38 without installing anything.

Needed because the published copy-number calls we want are hg19 (ENCODE's array-CGH segmentations are,
and all 179 of ENCODE's CNV files are) while our genomes are hg38. A library would do it, but an outside
package needs a row in ``docs/TRUST.md`` that is not a seat's to write, and the chain file is already in
the tree, so the mapping is done here instead.

**The format**, as UCSC defines it and as the file holds it. A ``chain score tName tSize tStrand tStart
tEnd qName qSize qStrand qStart qEnd id`` header, then lines of ``size dt dq``: ``size`` bases align, then
the target advances ``dt`` and the query ``dq`` before the next block. The last line of a chain carries
``size`` alone. Here *target* is hg19 (what we map from) and *query* is hg38.

**What it refuses, which matters more than what it maps.** An interval is lifted only when its start and
its end land in the **same** aligned block, on the **same** query chromosome, and nothing is dropped in
between. Anything else returns None rather than a plausible-looking span: a copy-number segment that
silently loses its middle, or spans a rearrangement, would put a scored locus inside a "normal" call it
does not belong to, which is the exact fault the caller is trying to avoid. Negative-strand query chains
are refused outright rather than reversed, since nothing we lift needs them and getting them subtly wrong
would be worse than not having them.
"""
from __future__ import annotations

import gzip
from pathlib import Path


def load_chain(path: str | Path, want: set | None = None) -> dict:
    """``{hg19 chrom: [(t_start, t_end, q_chrom, q_start)]}``, one entry per aligned block, sorted.

    ``want``: only keep these hg19 chromosomes, which is most of the file's cost for a few-chromosome job."""
    out: dict = {}
    opener = gzip.open if str(path).endswith(".gz") else open
    t_name = q_name = None
    t_pos = q_pos = 0
    keep = False
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("chain"):
                p = line.split()
                t_name, q_name = p[2], p[7]
                t_strand, q_strand = p[4], p[9]
                t_pos, q_pos = int(p[5]), int(p[10])
                keep = (t_strand == "+" and q_strand == "+"
                        and (want is None or t_name in want))
                continue
            if t_name is None:
                continue
            parts = line.split()
            size = int(parts[0])
            if keep:
                out.setdefault(t_name, []).append((t_pos, t_pos + size, q_name, q_pos))
            if len(parts) == 1:                       # the chain's last block
                t_name = None
                continue
            t_pos += size + int(parts[1])
            q_pos += size + int(parts[2])
    for v in out.values():
        v.sort()
    return out


def _block(blocks: list, pos: int):
    """The block containing ``pos``, or None. Binary search over starts."""
    lo, hi = 0, len(blocks)
    while lo < hi:
        mid = (lo + hi) // 2
        if blocks[mid][0] <= pos:
            lo = mid + 1
        else:
            hi = mid
    if lo == 0:
        return None
    b = blocks[lo - 1]
    return b if b[0] <= pos < b[1] else None


def map_point(chain: dict, chrom: str, pos: int):
    """``(q_chrom, q_pos)`` for one hg19 base, or None where the base is not in an aligned block."""
    blocks = chain.get(chrom)
    if not blocks:
        return None
    b = _block(blocks, pos)
    return None if b is None else (b[2], b[3] + (pos - b[0]))


def map_interval(chain: dict, chrom: str, start: int, end: int):
    """``(q_chrom, q_start, q_end)`` for a half-open hg19 interval, or **None**.

    None unless both ends fall in the *same* aligned block — so the lifted interval is the same length and
    holds the same bases. An interval that spans a gap, a rearrangement or a chromosome change is refused,
    because a copy-number call that quietly loses its middle would mark a locus copy-neutral that is not."""
    if end <= start:
        return None
    blocks = chain.get(chrom)
    if not blocks:
        return None
    a = _block(blocks, start)
    b = _block(blocks, end - 1)
    if a is None or b is None or a is not b:
        return None
    return (a[2], a[3] + (start - a[0]), a[3] + (end - a[0]))


def project(chain: dict, chrom: str, start: int, end: int) -> tuple[list, int]:
    """Every **aligned piece** of a half-open hg19 interval, lifted exactly, with the bases left uncalled.

    Returns ``([(q_chrom, q_start, q_end), ...], uncalled_bases)``. Each piece is the intersection of the
    interval with one aligned chain block, so each is lifted by :func:`map_interval`'s own rule — same
    length, same bases — and target gaps simply do not appear in the output.

    **This is the right operation for a long call and it replaces the endpoint-with-tolerance idea**
    (astra, 652241495). A tolerance on the span's length can be fooled: *a deletion and an insertion of
    equal size cancel*, so the ends line up while interior hg38 bases have no hg19 call behind them at all.
    Projecting block by block cannot do that — a base is in the output only if an aligned block put it
    there. The 106.9 Mb ``normal`` segment then contributes its aligned interior without having to fit
    inside one block, which neither :func:`map_interval` nor :func:`map_span` could manage.

    ``uncalled_bases`` is the part of the interval no block covered, so a caller can account for what it
    lost instead of discovering a smaller set later."""
    if end <= start:
        return ([], 0)
    blocks = chain.get(chrom)
    if not blocks:
        return ([], end - start)
    out, covered = [], 0
    for t_lo, t_hi, q_name, q_lo in blocks:
        if t_hi <= start:
            continue
        if t_lo >= end:
            break
        lo, hi = max(t_lo, start), min(t_hi, end)
        out.append((q_name, q_lo + (lo - t_lo), q_lo + (hi - t_lo)))
        covered += hi - lo
    return (out, (end - start) - covered)


def map_span(chain: dict, chrom: str, start: int, end: int, tol: float = 0.01):
    """``(q_chrom, q_start, q_end)`` for an interval **whose value is uniform across it**, or None.

    :func:`map_interval` refuses anything crossing a gap, which is right when the bases matter and useless
    for a copy-number call: ENCODE's array-CGH segmentations include a single ``normal`` block 106.9 Mb long
    on chr8, and no such block lies inside one aligned chain block. Lifting it exactly is impossible and
    lifting it loosely would be a lie about its edges — but its **edges** are all that carry information,
    because every base inside it has the same call.

    So this maps the two ends as points and keeps the span only when they land on the same query chromosome
    **and the lifted length is within ``tol`` of the original**. The length check is what stands in for the
    interior: a segment whose middle has been rearranged between assemblies does not come back the same
    size, and is refused. It is a weaker operation than :func:`map_interval` and is named differently so a
    caller cannot reach for it by accident.

    **Prefer :func:`project` for a primary result.** This rule survives only as a sensitivity check: a
    deletion and an insertion of equal size cancel in the length, so the tolerance can pass an interval
    whose middle is not there (astra, 652241495)."""
    if end <= start:
        return None
    a_ = map_point(chain, chrom, start)
    b_ = map_point(chain, chrom, end - 1)
    if a_ is None or b_ is None or a_[0] != b_[0]:
        return None
    q_start, q_end = a_[1], b_[1] + 1
    if q_end <= q_start:
        return None
    want = end - start
    if abs((q_end - q_start) - want) > tol * want:
        return None
    return (a_[0], q_start, q_end)


def lift_bed(chain: dict, rows: list, uniform: bool = False, tol: float = 0.01) -> tuple[list, list]:
    """``(lifted, refused)`` for ``(chrom, start, end, *rest)`` rows: every row's extra fields are carried
    through, and a refused row is returned whole so the caller can count and report what was lost rather
    than discover a smaller set later. ``uniform``: the rows' value is constant across each interval (a
    copy-number call), so :func:`map_span` is used instead of :func:`map_interval`."""
    lifted, refused = [], []
    for r in rows:
        got = (map_span(chain, r[0], int(r[1]), int(r[2]), tol) if uniform
               else map_interval(chain, r[0], int(r[1]), int(r[2])))
        if got is None:
            refused.append(r)
        else:
            lifted.append((got[0], got[1], got[2], *r[3:]))
    return lifted, refused
