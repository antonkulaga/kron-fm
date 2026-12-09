"""Signal carried from one assembly to another through a UCSC chain file, for the track stores: a bigWig on the old
assembly read as if it were on the new one.

``ChainMap(path)`` reads a ``<old>To<New>.over.chain[.gz]`` (old assembly = the chain's target, new = its query,
as UCSC's liftOver files are written) into, per chromosome of the NEW assembly, sorted disjoint pieces
``[q0, q1) <- old chromosome, [t0, t1), reversed or not``. Where two chains claim the same new bases the earlier
chain in the file keeps them (UCSC writes chains best score first). ``Lifted(bw, chain_map)`` wraps a bigWig reader
(``kron_dna.prep.bigwig.Signed``): ``chroms()`` are the new assembly's, ``values(chrom, a, b)`` the old signal at
the mapped bases, NaN where the new assembly has no counterpart, reversed inside inverted pieces.

What it does not do: a stranded track's signal inside an inverted piece stays in its own file (the strand is not
exchanged), and reads that the old assembly placed wrongly stay where they were. ``inverted_bases`` says how much
of the new assembly sits in inverted pieces, so a store's record can state it.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np


class ChainMap:
    def __init__(self, path: str | Path) -> None:
        raw: dict[str, list] = {}
        self.sizes: dict[str, int] = {}
        opener = gzip.open if str(path).endswith(".gz") else open
        order = 0
        with opener(path, "rt") as f:
            head = None
            for line in f:
                p = line.split()
                if not p:
                    continue
                if p[0] == "chain":
                    t_name, t_strand, t0 = p[2], p[4], int(p[5])
                    q_name, q_size, q_rev, q0 = p[7], int(p[8]), p[9] == "-", int(p[10])
                    if t_strand != "+":
                        raise ValueError(f"{path}: a chain with its target on the minus strand")
                    self.sizes[q_name] = q_size
                    head = (t_name, q_name, q_size, q_rev)
                    continue
                size = int(p[0])
                t_name, q_name, q_size, q_rev = head
                qa, qb = (q_size - q0 - size, q_size - q0) if q_rev else (q0, q0 + size)
                raw.setdefault(q_name, []).append((order, qa, qb, t_name, t0, q_rev))
                order += 1
                if len(p) == 3:
                    t0 += size + int(p[1])
                    q0 += size + int(p[2])
        self.names: list[str] = sorted({b[3] for bl in raw.values() for b in bl})
        at = {n: k for k, n in enumerate(self.names)}
        self.pieces: dict[str, tuple] = {}
        self.inverted_bases = 0
        self.covered_bases = 0
        for q_name, bl in raw.items():
            taken = np.zeros(self.sizes[q_name], dtype=bool)
            out = []
            for _, qa, qb, t_name, t0, rev in bl:                    # file order: the best chain first
                free = ~taken[qa:qb]
                if not free.any():
                    continue
                d = np.diff(np.concatenate([[0], free.astype(np.int8), [0]]))
                for x, y in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):   # the still free runs of the block
                    ta = t0 + (qb - qa - y) if rev else t0 + x
                    out.append((qa + x, qa + y, at[t_name], ta, rev))
                    self.inverted_bases += (y - x) if rev else 0
                    self.covered_bases += y - x
                taken[qa:qb] = True
            out.sort()
            self.pieces[q_name] = tuple(np.array(c) for c in zip(*out)) if out else None

    def within(self, chrom: str, a: int, b: int):
        """The pieces meeting ``[a, b)`` of a new chromosome, cut to it: (q0, q1, old chromosome, t0, t1, reversed)."""
        p = self.pieces.get(chrom)
        if p is None:
            return
        q0, q1, tn, t0, rev = p
        for i in range(int(np.searchsorted(q1, a, side="right")), int(np.searchsorted(q0, b, side="left"))):
            x, y = max(int(q0[i]), a), min(int(q1[i]), b)
            if y <= x:
                continue
            n = int(q1[i] - q0[i])
            if rev[i]:
                ta = int(t0[i]) + (n - (y - int(q0[i])))
            else:
                ta = int(t0[i]) + (x - int(q0[i]))
            yield x, y, self.names[int(tn[i])], ta, ta + (y - x), bool(rev[i])

    def one_piece(self, chrom: str, a: int, b: int) -> tuple[str, int, bool] | None:
        """``[a, b)`` of a new chromosome when one piece holds all of it: (old chromosome, the old start of the
        span, reversed); None when it has no counterpart or is split over pieces."""
        hits = list(self.within(chrom, a, b))
        if len(hits) != 1 or hits[0][0] != a or hits[0][1] != b:
            return None
        return hits[0][2], hits[0][3], hits[0][5]

    def to_new(self, old_chrom: str, pos: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Single old bases (0-based positions on ``old_chrom``) carried to the new assembly: the new chromosome names,
        per position the index into them (-1: no counterpart) and the new position. An old base that two pieces
        claim (a duplication in the new assembly) goes to the piece of the lowest old start."""
        if not hasattr(self, "_by_old"):
            names = sorted(self.pieces)
            rows: dict[str, list] = {}
            for qi, q in enumerate(names):
                p = self.pieces[q]
                if p is None:
                    continue
                for qa, qb, tn, ta, rev in zip(*p):
                    rows.setdefault(self.names[int(tn)], []).append((int(ta), int(ta + qb - qa), qi, int(qa), bool(rev)))
            self._by_old = (names, {k: tuple(np.array(c) for c in zip(*sorted(v))) for k, v in rows.items()})
        names, by = self._by_old
        pos = np.asarray(pos, dtype=np.int64)
        idx, new = np.full(len(pos), -1, dtype=np.int64), np.full(len(pos), -1, dtype=np.int64)
        if old_chrom not in by:
            return names, idx, new
        t0, t1, qi, q0, rev = by[old_chrom]
        k = np.searchsorted(t0, pos, side="right") - 1
        j = np.maximum(k, 0)
        # pieces of one old chromosome may nest when bases are claimed twice; the nearest start is the one tried
        hit = (k >= 0) & (pos < t1[j])
        off = pos - t0[j]
        n = t1[j] - t0[j]
        idx[hit] = qi[j][hit]
        new[hit] = np.where(rev[j], q0[j] + n - 1 - off, q0[j] + off)[hit]
        return names, idx, new


def paf_to_chain(lines, min_mapq: int = 5, min_block: int = 1000, primary_only: bool = True):
    """minimap2 PAF lines (``-c``: a ``cg:Z:`` CIGAR; the OLD assembly as the target, the NEW as the query) as chain
    text of the form :class:`ChainMap` reads, the longest alignment first so that it keeps bases two alignments
    claim. Returns (the chain text, counts). An alignment below ``min_mapq``, shorter on the target than
    ``min_block``, or (``primary_only``) not minimap2's primary one (``tp:A:P``) is left out."""
    import re

    kept, left = [], dict(low_mapq=0, short=0, secondary=0, no_cigar=0)
    for line in lines:
        p = line.rstrip("\n").split("\t")
        if len(p) < 12:
            continue
        tags = {t[:2]: t[5:] for t in p[12:]}
        if primary_only and tags.get("tp", "P") != "P":
            left["secondary"] += 1
        elif int(p[11]) < min_mapq:
            left["low_mapq"] += 1
        elif int(p[8]) - int(p[7]) < min_block:
            left["short"] += 1
        elif "cg" not in tags:
            left["no_cigar"] += 1
        else:
            kept.append((int(p[9]), p, tags["cg"]))
    kept.sort(key=lambda k: -k[0])
    out = []
    for n, (match, p, cg) in enumerate(kept, 1):
        q_name, q_size, q0, q1, strand = p[0], int(p[1]), int(p[2]), int(p[3]), p[4]
        t_name, t_size, t0, t1 = p[5], int(p[6]), int(p[7]), int(p[8])
        qa, qb = (q0, q1) if strand == "+" else (q_size - q1, q_size - q0)
        rows, size, dt, dq = [], 0, 0, 0
        for num, op in re.findall(r"(\d+)([MIDN=X])", cg):
            num = int(num)
            if op in "M=X":
                if dt or dq:
                    rows.append(f"{size} {dt} {dq}")
                    size, dt, dq = 0, 0, 0
                size += num
            elif op in "DN":
                dt += num
            else:
                dq += num
        rows.append(str(size))
        out.append(f"chain {match} {t_name} {t_size} + {t0} {t1} {q_name} {q_size} {strand} {qa} {qb} {n}\n"
                   + "\n".join(rows) + "\n")
    return "\n".join(out) + ("\n" if out else ""), dict(kept=len(kept), **left)


class Lifted:
    """A bigWig reader on the old assembly, read in the new assembly's coordinates (see the module text)."""

    def __init__(self, bw, chain_map: ChainMap) -> None:
        self.bw, self.map, self.sign = bw, chain_map, getattr(bw, "sign", 1.0)
        self.old = bw.chroms()

    def chroms(self, *a):
        return dict(self.map.sizes) if not a else self.map.sizes.get(a[0])

    def header(self):
        return self.bw.header()

    def close(self) -> None:
        self.bw.close()

    def values(self, chrom: str, a: int, b: int, numpy: bool = True):
        out = np.full(b - a, np.nan, dtype=np.float32)
        for x, y, t_name, ta, tb, rev in self.map.within(chrom, a, b):
            if t_name not in self.old or tb > self.old[t_name]:
                continue
            v = np.asarray(self.bw.values(t_name, ta, tb, numpy=True), dtype=np.float32)
            out[x - a:y - a] = v[::-1] if rev else v
        return out
