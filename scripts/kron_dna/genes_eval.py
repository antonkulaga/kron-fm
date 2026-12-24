"""The gene-structure head on any prepared genome, against one or more annotations of it (the annotation
validation set: a species in no training genome, an older and a newer annotation of the same assembly).

    uv run python scripts/kron_dna/splice_zeroshot.py windows OUT --name dmel_r6 [--n 96]      (the windows)
    uv run python scripts/kron_dna/genes_eval.py score OUT --name dmel_r6 --labels old=STORE --labels new=STORE \
        LABEL=CHECKPOINT [--dtype bf16|fp16|fp32] [--shard i/n] [--hint STORE]
    uv run python scripts/kron_dna/genes_eval.py merge OUT LABEL --shards n --labels old=STORE --labels new=STORE
    uv run python scripts/kron_dna/genes_eval.py rescore OUT LABEL --labels old=STORE ...   (from saved logits, no card)
    uv run python scripts/kron_dna/genes_eval.py sites OUT LABEL LABEL2 --name dmel_r6 --labels new=STORE
        (exons from saved splice-site logits and the sequence alone: any model with splice sites, no card)

For each window the model reads 1,048,576 bases centred on it; its ``genes`` head runs on the window's 131,072 bases
(as ``splice_zeroshot.py``). Per annotation and channel (tss, polya, utr5, cds, utr3, ncexon, intron; per strand):

- average precision of the head's logits against the labels, exact over every base of every window;
- base-wise F1 of the head's calls (logit > 0) against the labels, and Helixer's summaries: Genic F1 over the
  CDS, UTR (5' and 3') and intron bases of both strands pooled, Subgenic F1 over CDS and intron;
- Tiberius's exon level for CDS exons: a run of CDS calls is right only if an annotated CDS exon (isoforms
  pooled, so close to but not exactly Tiberius's longest-CDS transcript per gene) has exactly its two ends;
- where two annotations disagree on a base and channel, the share of those bases on which the head's call agrees
  with each of them (the newer annotation is the better one; does the head side with it).

- the same exon level after decoding, since per-base calls are fragmented and their ends not base-exact (Tiberius
  and Helixer decode with an HMM): calls smoothed (gaps to 20 bases closed, runs under 30 dropped); ends within 10
  bases; **snapped**: each end of a smoothed exon moved to the splice head's strongest donor or acceptor site
  within 48 bases; and **paired**: an exon between two of the splice head's sites (the low-end and high-end kind
  of its strand, up to 3 kb apart) when the mean CDS probability between them is at least 0.5, internal coding
  exons only. Both scored with exact ends; paired is the number to set beside Tiberius's.
  **chained**: the best non-overlapping set of such stretches per window (``chain_exons``); **framed**: the same
  with a reading frame from the sequence (no stop codon inside an exon, the frame kept across introns;
  ``chain_exons_framed``); **terminal**: framed, plus first and last coding exons ending at a start or stop
  codon where the head's UTR channel says so. The last is the decoder to quote. **hmm**: the fixed frame-aware
  hidden Markov decoder (``hmm_exons``); **hmm_light**: the same with the coding and intron tracks at weight
  ``HMM_LIGHT`` against the splice sites, the best on exact coding exons since 12 Dec 2026.

- every site-based decoder is also scored **against each isoform's exons** (``..._isoforms``): the distinct coding
  exons of every transcript of the annotation's GTF, wholly inside a window, exact ends. That is gffcompare's
  exon level on a CDS-only reference (what Tiberius and Helixer report), except that windows are scored, not whole
  genomes; ``..._isoforms_within3`` allows 3 bases at each end. The label runs above pool the isoforms instead: two
  isoforms' overlapping exons become one run that matches neither.

Writes ``OUT/<label>.splice.npy`` (the splice head's logits, float16 ``[windows, 131072, 4]``),
``OUT/<label>.genes.json`` with all of it and ``OUT/<label>.genes.npy`` (the logits, float16
``[windows, 131072, 14]``, so a later metric needs no card), and prints the summary.
"""
from __future__ import annotations

import bisect
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import typer

from kron_core.paths import interim_dir
from kron_dna import evalkit as EK
from kron_dna import genome as G
from kron_dna import xheads as X

_spec = importlib.util.spec_from_file_location("xhead_bench", Path(__file__).with_name("xhead_bench.py"))
XB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(XB)
app = typer.Typer(add_completion=False)
WIN = XB.WIN
GENIC = ("cds", "utr5", "utr3", "intron")
SUBGENIC = ("cds", "intron")


def f1(tp: int, fp: int, fn: int) -> float:
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def runs(x: np.ndarray) -> set:
    """``[n, L]`` bool -> {(window, start, end)} of every maximal run of True, end exclusive (a run touching a window
    edge is cut there; such runs are counted on both sides alike)."""
    out = set()
    for w in range(x.shape[0]):
        d = np.diff(np.concatenate([[0], x[w].astype(np.int8), [0]]))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            out.add((w, int(a), int(b)))
    return out


def exon_f1(call: np.ndarray, lab: np.ndarray, tol: int = 0) -> dict:
    """Tiberius's exon level for CDS exons: a predicted exon (a run of CDS calls on one strand) is right only if an
    annotated one (a run of CDS labels; isoforms pooled) has exactly its two ends. ``tol`` > 0: both ends within
    ``tol`` bases; precision counts the predicted exons with such a partner, recall the annotated ones."""
    p, t = runs(call), runs(lab)
    if not tol:
        tp = len(p & t)
        return dict(f1=f1(tp, len(p) - tp, len(t) - tp), predicted=len(p), annotated=len(t), exact=tp)
    hit_p, hit_t = near(p, t, tol), near(t, p, tol)
    prec, rec = hit_p / max(len(p), 1), hit_t / max(len(t), 1)
    return dict(f1=float(2 * prec * rec / max(prec + rec, 1e-12)), predicted=len(p), annotated=len(t),
                matched_predicted=hit_p, matched_annotated=hit_t, tol=tol)


def near(a: set, b: set, tol: int) -> int:
    """How many runs of ``a`` have a run of ``b`` (same window) with both ends within ``tol`` bases."""
    by = {}
    for w, x, y in b:
        by.setdefault(w, []).append((x, y))
    for w in by:
        by[w].sort()
    n = 0
    for w, x, y in a:
        lst = by.get(w, [])
        i = bisect.bisect_left(lst, (x - tol, -1))
        while i < len(lst) and lst[i][0] <= x + tol:
            if abs(lst[i][1] - y) <= tol:
                n += 1
                break
            i += 1
    return n


SITES = {"plus": (1, 0), "minus": (2, 3)}        # splice channels at an exon's low and high end: acceptor/donor +,
                                                 # donor/acceptor - (channels: donor +, acceptor +, donor -, acceptor -)


def snap(cds: np.ndarray, splice: np.ndarray, strand: str, reach: int = 48, thr: float = 0.0) -> set:
    """Exons ``{(window, start, end)}`` from smoothed CDS calls ``[n, L]`` of one strand, each end moved to the
    splice head's strongest site of the right kind within ``reach`` bases (logit above ``thr``), where there is one:
    an exon ``[a, b)`` begins one base after the site at its low end (the acceptor on +, the donor on -: the
    intron's last or first base) and ends on the site at its high end (the donor on +, the acceptor on -). An end
    with no site near keeps the call's (a first or last coding exon ends at a codon, not a splice site). The least
    decoder that gives exact ends; no gene model, no reading frame."""
    lo_ch, hi_ch = SITES[strand]
    out, L = set(), cds.shape[1]
    for w, a, b in runs(cds):
        s_lo = splice[w, max(a - 1 - reach, 0):min(a - 1 + reach + 1, L), lo_ch].astype(np.float32)
        s_hi = splice[w, max(b - reach, 0):min(b + reach + 1, L), hi_ch].astype(np.float32)
        a2 = max(a - 1 - reach, 0) + int(s_lo.argmax()) + 1 if s_lo.size and s_lo.max() > thr else a
        b2 = max(b - reach, 0) + int(s_hi.argmax()) if s_hi.size and s_hi.max() > thr else b
        if b2 > a2:
            out.add((w, a2, b2))
    return out


def pair_exons(logit: np.ndarray, splice: np.ndarray, strand: str, cover: float = 0.5, longest: int = 3000,
               thr: float = 0.0) -> set:
    """Exons ``{(window, start, end)}`` between the splice head's sites: for every site at an exon's low end (logit
    above ``thr``), the site at a high end within ``longest`` bases whose stretch between them has the highest mean
    CDS probability, if that is at least ``cover``. Internal coding exons only (a first or last one ends at a codon);
    exact ends by construction."""
    lo_ch, hi_ch = SITES[strand]
    prob = 1 / (1 + np.exp(-logit.astype(np.float32)))
    out = set()
    for w in range(prob.shape[0]):
        cs = np.concatenate([[0.0], np.cumsum(prob[w], dtype=np.float64)])
        los = np.flatnonzero(splice[w, :, lo_ch] > thr) + 1
        his = np.flatnonzero(splice[w, :, hi_ch] > thr)
        for a in los:
            j = int(np.searchsorted(his, a + 1))
            k = int(np.searchsorted(his, a + longest, side="right"))
            if k > j:
                b = his[j:k]
                c = (cs[b] - cs[a]) / (b - a)
                i = int(c.argmax())
                if c[i] >= cover:
                    out.add((w, int(a), int(b[i])))
    return out


def chain_exons(logit: np.ndarray, splice: np.ndarray, strand: str, calls: np.ndarray | None = None, thr: float = 3.0,
                longest: int = 3000, clip: float = 1.0, site: float = 40.0, floor: float = 160.0) -> set:
    """Exons ``{(window, start, end)}`` as the best chain per window: the set of non-overlapping stretches, each from
    a low-end candidate to a high-end candidate at most ``longest`` bases on, with the highest total score (dynamic
    programming over exon ends). A stretch scores the sum of its bases' CDS logits clipped to ``+-clip``, plus
    ``site`` times each end's splice logit (capped at 8); it must score above ``floor``. Candidates are the splice
    head's sites above ``thr`` and, at ``-2 * site``, the ends of the smoothed calls ``calls`` (a first or last
    coding exon ends at a codon). The sites weigh far more than a base because the genes head is binned and its
    edges are blurred; defaults tuned on beluga (F) and checked on chicken (A3). No reading frame yet."""
    lo_ch, hi_ch = SITES[strand]
    opens: dict = {}
    if calls is not None:
        for w, a, b in runs(calls):
            o = opens.setdefault(w, ([], []))
            o[0].append(a)
            o[1].append(b)
    out = set()
    for w in range(logit.shape[0]):
        cs = np.concatenate([[0.0], np.cumsum(np.clip(logit[w].astype(np.float32), -clip, clip), dtype=np.float64)])
        s_lo, s_hi = splice[w, :, lo_ch].astype(np.float32), splice[w, :, hi_ch].astype(np.float32)
        A = {int(p) + 1: site * min(float(s_lo[p]), 8.0) for p in np.flatnonzero(s_lo > thr)}
        B = {int(p): site * min(float(s_hi[p]), 8.0) for p in np.flatnonzero(s_hi > thr)}
        for a in opens.get(w, ([], []))[0]:
            A.setdefault(int(a), -2 * site)
        for b in opens.get(w, ([], []))[1]:
            B.setdefault(int(b), -2 * site)
        if not A or not B:
            continue
        a_pos = np.array(sorted(A))
        a_sc = np.array([A[a] for a in a_pos])
        ends, best, back = [0], [0.0], [None]            # chains by their last exon's end; best is increasing
        for b in sorted(B):
            j0, j1 = np.searchsorted(a_pos, b - longest), np.searchsorted(a_pos, b)
            if j1 <= j0:
                continue
            aa = a_pos[j0:j1]
            sc = cs[b] - cs[aa] + a_sc[j0:j1] + B[b]
            prev = np.searchsorted(ends, aa, side="right") - 1          # the best chain ending at or before each start
            tot = np.where(sc > floor, sc + np.asarray(best)[prev], -np.inf)
            i = int(tot.argmax())
            if tot[i] > best[-1]:
                ends.append(b)
                best.append(float(tot[i]))
                back.append((int(aa[i]), int(prev[i])))
        k = len(ends) - 1
        while k > 0:
            a, prev_k = back[k]
            out.add((w, a, ends[k]))
            k = prev_k
    return out


STOPS = {"plus": [(3, 0, 0), (3, 0, 2), (3, 2, 0)],          # TAA TAG TGA; on -, read on the forward strand: TTA CTA TCA
         "minus": [(3, 3, 0), (1, 3, 0), (3, 1, 0)]}
START = {"plus": [(0, 3, 2)], "minus": [(1, 0, 3)]}          # ATG; on -, CAT


def codon_hits(seq: np.ndarray, codons: list) -> np.ndarray:
    """Where one of ``codons`` (base codes) starts in ``seq``."""
    n = len(seq)
    hit = np.zeros(n, bool)
    for x, y, z in codons:
        hit[:n - 2] |= (seq[:-2] == x) & (seq[1:-1] == y) & (seq[2:] == z)
    return hit


def last_stops(seq: np.ndarray, strand: str) -> np.ndarray:
    """``[3, L + 1]``: for a frame f and an end b, the largest start p (p % 3 == f, p + 3 <= b) of a stop codon of
    ``strand`` in the base codes ``seq``; -1 where there is none. A stretch [a, b) is open in frame f when that is
    below a."""
    n = len(seq)
    hit = codon_hits(seq, STOPS[strand])
    out = np.full((3, n + 1), -1, np.int64)
    for f in range(3):
        p = np.flatnonzero(hit)
        p = p[p % 3 == f]
        out[f, p + 3] = p
        out[f] = np.maximum.accumulate(out[f])
    return out


def chain_exons_framed(logit: np.ndarray, splice: np.ndarray, strand: str, seqs: list, calls: np.ndarray | None = None,
                       thr: float = 3.0, longest: int = 3000, clip: float = 1.0, site: float = 40.0, floor: float = 160.0,
                       brk: float = 200.0, utr: tuple | None = None, reach: int = 100, gmin: float = 1.0, span: int = 96
                       ) -> set:
    """``chain_exons`` with a reading frame, from the windows' base codes ``seqs``: an exon is read in one of three
    frames (the coordinate of its codons' low base, mod 3) and must have no stop codon in it (a codon across a
    junction is not looked at); the next exon of a chain continues the frame across the intron (frame minus start
    equals the previous frame minus end, mod 3), or the chain pays ``brk`` for a new gene or a wrong exon between.
    Dynamic programming over exon ends, the best chain kept per frame class. Scores and candidates as in
    ``chain_exons``; ``brk`` set on beluga (F), the other species untouched.

    With ``utr`` (two ``[windows, L]`` logit arrays of the genes head: the UTR channel expected below an exon's low
    end and the one above its high end, i.e. utr5 and utr3 on +, utr3 and utr5 on -) also first and last coding
    exons: within ``reach`` bases of a smoothed call's end, a start codon the exon begins with, or a stop codon it
    ends with, is a candidate end when the mean UTR logit over the ``span`` bases outside it (clipped to +-4)
    exceeds ``gmin``; it scores ``site`` times that mean and fixes the exon's frame. ``reach`` and ``gmin`` set on
    beluga (F)."""
    lo_ch, hi_ch = SITES[strand]
    opens: dict = {}
    if calls is not None:
        for w, a, b in runs(calls):
            o = opens.setdefault(w, ([], []))
            o[0].append(a)
            o[1].append(b)
    out = set()
    for w in range(logit.shape[0]):
        cs = np.concatenate([[0.0], np.cumsum(np.clip(logit[w].astype(np.float32), -clip, clip), dtype=np.float64)])
        s_lo, s_hi = splice[w, :, lo_ch].astype(np.float32), splice[w, :, hi_ch].astype(np.float32)
        seq = np.asarray(seqs[w])
        A = {int(p) + 1: (site * min(float(s_lo[p]), 8.0), False) for p in np.flatnonzero(s_lo > thr)}     # (score, the
        B = {int(p): (site * min(float(s_hi[p]), 8.0), False) for p in np.flatnonzero(s_hi > thr)}         # end is a codon)
        if utr is not None:                               # + : a start codon below, a stop above; - : the reverse
            first, last = codon_hits(seq, START[strand]), codon_hits(seq, STOPS[strand])
            lo_hit, hi_hit = (first, last) if strand == "plus" else (last, first)
            for a in opens.get(w, ([], []))[0]:
                for p in np.flatnonzero(lo_hit[max(a - reach, 0):a + reach + 1]) + max(a - reach, 0):
                    g = float(np.clip(utr[0][w, max(p - span, 0):p].astype(np.float32).mean(), -4, 4)) if p > 0 else 0.0
                    if g > gmin:
                        A.setdefault(int(p), (g * site, True))
            for b in opens.get(w, ([], []))[1]:
                for p in np.flatnonzero(hi_hit[max(b - reach - 3, 0):b + reach - 2]) + max(b - reach - 3, 0):
                    g = float(np.clip(utr[1][w, p + 3:p + 3 + span].astype(np.float32).mean(), -4, 4)) if p + 3 < len(seq) else 0.0
                    if g > gmin:
                        B.setdefault(int(p) + 3, (g * site, True))
        for a in opens.get(w, ([], []))[0]:
            A.setdefault(int(a), (-2 * site, False))
        for b in opens.get(w, ([], []))[1]:
            B.setdefault(int(b), (-2 * site, False))
        if not A or not B:
            continue
        stops = last_stops(seq, strand)
        a_pos = np.array(sorted(A))
        a_sc = np.array([A[a][0] for a in a_pos])
        a_fix = np.array([A[a][1] for a in a_pos], bool)
        nodes: list = [None]                              # (start, end, previous node); node 0 is the empty chain
        # chains by their last exon's end, best increasing: one list per frame class (frame - end) % 3, and [3] any
        ends, best, node = [[0] for _ in range(4)], [[0.0] for _ in range(4)], [[0] for _ in range(4)]
        for b in sorted(B):
            j0, j1 = np.searchsorted(a_pos, b - longest), np.searchsorted(a_pos, b)
            if j1 <= j0:
                continue
            aa, afix = a_pos[j0:j1], a_fix[j0:j1]
            b_sc, b_fix = B[b]
            sc = cs[b] - cs[aa] + a_sc[j0:j1] + b_sc
            i_any = np.searchsorted(ends[3], aa, side="right") - 1
            any_node = np.asarray(node[3])[i_any]
            any_best = np.asarray(best[3])[i_any] - brk
            fresh = (any_node == 0) | (any_best < 0.0)    # a chain's first exon is free: the window's first, or one
            any_best = np.where(fresh, 0.0, any_best)     # whose predecessors are worth less than the break
            any_node = np.where(fresh, 0, any_node)
            found = []
            for f in range(3):
                if b_fix and b % 3 != f:                  # a codon at the high end sets the frame
                    continue
                ok = (sc > floor) & (~afix | (aa % 3 == f))      # and so does one at the low end
                if strand == "plus":                      # the stop codon that closes the gene is allowed: + at the high end
                    ok &= aa > stops[f, b - 1 if b_fix else b]
                else:                                     # - at the low end
                    ok &= np.where(afix, aa >= stops[f, b], aa > stops[f, b])
                if not ok.any():
                    continue
                key = (f - aa) % 3
                pb, pn = any_best.copy(), any_node.copy()
                for k in range(3):
                    m = np.flatnonzero(key == k)
                    if not len(m):
                        continue
                    ik = np.searchsorted(ends[k], aa[m], side="right") - 1
                    vb, vn = np.asarray(best[k])[ik], np.asarray(node[k])[ik]
                    better = (vb > pb[m]) & (vn != 0)
                    pb[m[better]], pn[m[better]] = vb[better], vn[better]
                tot = np.where(ok, sc + pb, -np.inf)
                i = int(tot.argmax())
                found.append((float(tot[i]), f, int(aa[i]), int(pn[i])))
            for tot, f, a, prev in found:
                k = (f - b) % 3
                if tot > best[k][-1] or tot > best[3][-1]:
                    nodes.append((a, b, prev))
                    for q in (k, 3):
                        if tot > best[q][-1]:
                            ends[q].append(b)
                            best[q].append(tot)
                            node[q].append(len(nodes) - 1)
        n = node[3][-1]
        while n:
            a, b, n = nodes[n]
            out.add((w, a, b))
    return out


def _logsig(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x.astype(np.float32))


#: What the training loss's class weights add to each channel's logits (a positive weighted w moves the logit of
#: an honest probability up by ln w): ln of the weight of the hg38 training stores (gene-structure-v1: CDS share
#: 0.64 %, weight 12.5; intron share 37 %, weight 1.3; splice-sites-v1: 0.006 %, weight 100, the cap). The decoder
#: takes them off before it reads a logit as a probability.
#: The decoder's defaults keep the splice head's logits as they are (a site's score is its raw logit: true sites
#: sit near +5, others near -11) and take 1.5 off CDS; with ``site`` 6, ``clip`` 0.5 and ``exon_cost`` 40 they were
#: set on the shrew's windows (5 Dec, one checkpoint of the 64-bp 9x8 run): shrew is a development species for
#: this decoder, as beluga is for the chain decoders.
HMM_SHIFT = dict(cds=1.5, intron=0.27, site=0.0)
HMM_LIGHT = 0.15     # the CDS and intron tracks' weight in the "hmm_light" decoders: set on beluga and chicken (12 Dec 2026,
                     # frame + protein 320k: a flat top from 0.05 to 0.25), then read once on eight other species:
                     # isoform-exon F1 +.05 to +.12 on every one over weight 1 (mean .611 -> .695)
HMM_CLASS_WEIGHT_SHIFT = dict(cds=2.52, intron=0.27, site=4.61)


def hmm_exons(cds: np.ndarray, intron: np.ndarray, sites: np.ndarray, strand: str, seqs: list,
              frame: np.ndarray | None = None, hint: np.ndarray | None = None, exon_len: float = 200.0,
              intron_len: float = 4500.0, between: float = 10000.0, site: float = 6.0, frame_w: float = 1.0,
              hint_w: float = 2.0, shift: dict | None = None, brk: float | None = 4.0,
              clip: float | None = 0.5, exon_cost: float = 40.0, cds_w: float = 1.0, intron_w: float = 1.0) -> set:
    """Coding exons by a fixed hidden Markov decoder with a reading frame (after Tiberius's layer: transitions and
    codon rules set by hand, nothing fitted; Gabriel et al. 2024). One strand; ``cds``, ``intron`` ``[windows, L]``
    logits of that strand's channels, ``sites`` ``[windows, L, 4]`` the splice head's logits, ``seqs`` the windows'
    base codes, all in forward coordinates (the minus strand is turned round inside). Returns ``{(window, start,
    end)}`` of the coding runs of the best path, stop codon included, forward coordinates, end exclusive.

    States: outside coding genes; a coding base at place 0, 1 or 2 of its codon; an intron that the coding base at
    place 0, 1 or 2 follows. A base's score: outside = not coding and not intron; coding = coding and not intron
    (and, with ``frame`` ``[windows, L, 3]`` logits of the head's frame channels, ``frame_w`` times the log share
    of its place among the three, plus ln 3 and capped at 0: nothing when the head does not tell the places apart
    or agrees, a cost when it names another place); intron = intron and not coding. Moves, with the lengths' geometric rates: outside to place
    0 only at ATG; place 2 to outside only after a stop codon; place 2 to place 0 only when the codon just read is
    not a stop; into an intron only where its first two bases are GT or GC, out of it only after AG, each plus
    ``site`` times the splice head's logit there (clipped to +-8). A codon split by an intron is not checked for
    being a stop (three bases in a row are: an exon's first two bases after AG cannot open one). A path may begin
    and end in any state: windows cut genes. With ``brk`` a chain may also break and pick up again without its frame
    (a coding base leaves to outside at a donor, outside enters any place at an acceptor, each at the site's score
    less ``brk``): the network misses exons, and without this one miss puts every later exon of the gene in a frame
    with stop codons. ``hint`` ``[windows, L]`` bool, a protein alignment's coding bases of
    this strand: ``hint_w`` is added to coding states there (evidence as a multiplier on the decoder's
    probabilities, not an input to the network). ``shift``: what to take off the ``cds``, ``intron`` and ``site``
    logits first (default :data:`HMM_SHIFT`). ``clip``: the calibrated CDS and intron logits are cut to +-clip
    before they are read as probabilities (neighbouring bases' calls are not independent evidence: unclipped, a
    confident stretch outvotes a splice site and exon ends drift). ``exon_cost`` is taken off at every entry into
    coding (spurious short exons between two fair sites otherwise). ``cds_w``, ``intron_w`` multiply the shifted and
    clipped CDS and intron logits (0: that track says nothing, the sites and the sequence decide)."""
    W, L = cds.shape
    don_c, acc_c = (0, 1) if strand == "plus" else (2, 3)
    turn = (lambda a: a) if strand == "plus" else (lambda a: a[:, ::-1])
    seq = np.stack([np.asarray(q) for q in seqs]).astype(np.int16)
    if strand == "minus":
        seq = np.where(seq < 4, 3 - seq, seq)[:, ::-1]
    sh = dict(HMM_SHIFT, **(shift or {}))
    c, i = turn(cds).astype(np.float32) - sh["cds"], turn(intron).astype(np.float32) - sh["intron"]
    if clip is not None:                          # neighbouring bases' calls are not independent evidence: a
        c, i = np.clip(c, -clip, clip), np.clip(i, -clip, clip)   # confident stretch must not outvote a splice site
    c, i = c * np.float32(cds_w), i * np.float32(intron_w)
    pc, nc, pi, ni = _logsig(c), _logsig(-c), _logsig(i), _logsig(-i)
    don = site * np.clip(turn(sites[..., don_c]).astype(np.float32) - sh["site"], -8, 8)
    acc = site * np.clip(turn(sites[..., acc_c]).astype(np.float32) - sh["site"], -8, 8)
    em = np.empty((7, W, L), dtype=np.float32)                 # 0 outside, 1-3 coding place 0-2, 4-6 intron before 0-2
    em[0] = nc + ni
    coding = pc + ni
    if hint is not None:
        coding = coding + hint_w * turn(hint).astype(np.float32)
    for k in range(3):
        em[1 + k] = coding
        em[4 + k] = nc + pi
    if frame is not None:
        f = turn(frame).astype(np.float32)
        # which of the three places, given that the base is coding: the three logits against each other (a softmax),
        # so a shift common to them (the loss's class weight) cancels and a head that says nothing costs nothing.
        # Read as three separate probabilities, the term was a penalty on coding states alone: with a young frame
        # head the decoder then called almost no exon (5 Dec: exact-exon F1 0.014 against 0.479 without the head).
        f = np.clip(f, -8, 8)
        f = f - f.max(-1, keepdims=True)
        rel = np.minimum(f - np.log(np.exp(f).sum(-1, keepdims=True)) + np.float32(np.log(3.0)), 0.0)
        # capped at 0: the frame channels say which place, never whether a base is coding. Uncapped, a confident
        # place added up to ln 3 per base to coding states and the decoder called 12 to 14 % more exons (5 Dec).
        for k in range(3):
            em[1 + k] += frame_w * rel[..., k]
    s0, s1, s2 = seq[:, :-2], seq[:, 1:-1], seq[:, 2:]
    tri = lambda a, b, d: (s0 == a) & (s1 == b) & (s2 == d)
    is_stop = np.zeros((W, L), dtype=bool)                     # [x]: the three bases ending just before x are a stop
    is_stop[:, 3:] = (tri(3, 0, 0) | tri(3, 0, 2) | tri(3, 2, 0))[:, :L - 3]
    is_atg = np.zeros((W, L), dtype=bool)                      # [x]: ATG starts at x
    is_atg[:, :L - 2] = tri(0, 3, 2)
    gt = np.zeros((W, L), dtype=bool)                          # [x]: an intron may start at x (GT or GC)
    gt[:, :L - 1] = (seq[:, :-1] == 2) & ((seq[:, 1:] == 3) | (seq[:, 1:] == 1))
    ag = np.zeros((W, L), dtype=bool)                          # [x]: an intron may end just before x (AG)
    ag[:, 2:] = (seq[:, :-2] == 0) & (seq[:, 1:-1] == 2)
    NEG = np.float32(-1e9)
    t_out, t_start = np.float32(np.log1p(-1 / between)), np.float32(np.log(1 / between))
    t_on, t_off = np.float32(np.log1p(-2 / exon_len)), np.float32(np.log(1 / exon_len))
    t_in, t_leave = np.float32(np.log1p(-1 / intron_len)), np.float32(np.log(1 / intron_len))
    v = em[:, :, 0].copy()                                     # [7, W]
    v[1:4] -= exon_cost                                        # a path that begins inside an exon pays for it too
    back = np.zeros((L, 7, W), dtype=np.int8)
    for x in range(1, L):
        new = np.empty_like(v)
        # outside: from outside, or from place 2 after a stop codon
        a, b = v[0] + t_out, np.where(is_stop[:, x], v[3] + t_off, NEG)
        best, arg = np.maximum(a, b), np.where(b > a, 3, 0)
        if brk is not None:                       # or a chain breaks: any coding place leaves at a donor, frame lost
            for k in range(3):
                d = np.where(gt[:, x], v[1 + k] + t_off + don[:, x] - brk, NEG)
                best, arg = np.where(d > best, d, best), np.where(d > best, 1 + k, arg)
        new[0], back[x, 0] = best, arg
        # coding place k: from the place before (0 from 2 only if no stop was just read), from its intron after AG,
        # and place 0 from outside at ATG
        for k in range(3):
            prev = 1 + (k - 1) % 3
            a = v[prev] + t_on
            if k == 0:
                a = np.where(is_stop[:, x], NEG, a)
            b = np.where(ag[:, x], v[4 + k] + t_leave + acc[:, x - 1] - exon_cost, NEG)
            best, arg = np.where(b > a, b, a), np.where(b > a, 4 + k, prev)
            if k == 0:
                d = np.where(is_atg[:, x], v[0] + t_start - exon_cost, NEG)
                best, arg = np.where(d > best, d, best), np.where(d > best, 0, arg)
            if brk is not None:                   # a chain picks up at an acceptor in any frame (a missed exon, a
                d = np.where(ag[:, x], v[0] + t_start + acc[:, x - 1] - brk - exon_cost, NEG)   # gene cut by the window)
                best, arg = np.where(d > best, d, best), np.where(d > best, 0, arg)
            new[1 + k], back[x, 1 + k] = best, arg
        # intron before place k: from itself, or from the coding base at place k - 1 where GT or GC begins
        for k in range(3):
            prev = 1 + (k - 1) % 3
            a = v[4 + k] + t_in
            b = np.where(gt[:, x], v[prev] + t_off + don[:, x], NEG)
            new[4 + k], back[x, 4 + k] = np.where(b > a, b, a), np.where(b > a, prev, 4 + k)
        v = new + em[:, :, x]
    out = set()
    state = v.argmax(0)
    path = np.empty((W, L), dtype=np.int8)
    rows = np.arange(W)
    for x in range(L - 1, -1, -1):
        path[:, x] = state
        state = back[x, state, rows]
    code = (path >= 1) & (path <= 3)
    for w, a, b in runs(code):
        out.add((w, a, b) if strand == "plus" else (w, L - b, L - a))
    return out


STATE_NAMES = (["intergenic"] + [f"intron{k}" for k in range(3)] + [f"exon{k}" for k in range(3)] + ["start"]
               + [f"donor{k}" for k in range(3)] + [f"acceptor{k}" for k in range(3)] + ["stop"])   # as the label
                                                                                # script names them, in its order


def state_moves() -> np.ndarray:
    """``[15, 4]`` the states a state may follow in a transcript's direction (padded with -1), from the labels'
    definition (``prep_gene_state_labels.py``): the codon place advances by one per coding base, a donor at place k
    is followed by intronJ with J = k + 1 (the place of the next coding base), an intron ends at acceptorJ (or, for
    a one-base coding row, at donorJ, or at the stop), a stop sits at place 2 and leads back to intergenic."""
    at = {n: k for k, n in enumerate(STATE_NAMES)}
    prev: dict[str, list] = {"intergenic": ["intergenic", "stop"], "start": ["intergenic"],
                             "stop": ["exon1", "acceptor1", "intron2"]}
    for k in range(3):
        before = [f"exon{(k - 1) % 3}", f"acceptor{(k - 1) % 3}"] + (["start"] if k == 1 else [])
        prev[f"exon{k}"] = before
        prev[f"donor{k}"] = before + [f"intron{k}"]
        prev[f"intron{k}"] = [f"intron{k}", f"donor{(k - 1) % 3}"] + (["start"] if k == 1 else [])
        prev[f"acceptor{k}"] = [f"intron{k}"]
    out = np.full((len(STATE_NAMES), 4), -1, dtype=np.int64)
    for n, ps in prev.items():
        out[at[n], :len(ps)] = [at[q] for q in ps]
    return out


def state_rules(seq: np.ndarray) -> tuple[list, list]:
    """What the sequence allows of a path through the gene states: ``seq`` ``[W, L]`` base codes (A C G T = 0..3)
    read 5' to 3' on the strand -> ``(on a state, on a move)``, lists of ``(state, allowed [W, L])`` and of
    ``(state, the state before it, allowed [W, L])``, ``allowed[w, x]`` for the state at base x. They are the HMM
    decoder's rules (:func:`hmm_exons`) in the labels' own terms (``prep_gene_state_labels.py``):

    * ``start`` is an A, and ATG where the next base is coding too (a start codon cut by an intron is held to the
      bases before the cut: A, or AT before a donor at place 1, and the intron after a one-base start begins GT or GC);
    * a donor (the last coding base before an intron) has GT or GC after it, an acceptor (the first after it) AG
      before it; a coding row of one base that is labelled donor or stop has AG before it as well;
    * ``stop`` ends a stop codon (cut by an intron after its first base: its last two bases are AA, AG or GA; after
      its second: A or G), and three coding bases in a row that end at place 2 without being ``stop`` are no stop
      codon. A codon cut by an intron is not checked for being a stop, as in the HMM decoder.

    Where a window's edge hides the bases a rule reads, the rule allows."""
    at = {n: k for k, n in enumerate(STATE_NAMES)}
    W, L = seq.shape
    s0, s1, s2 = seq[:, :-2], seq[:, 1:-1], seq[:, 2:]
    tri = lambda a, b, d: (s0 == a) & (s1 == b) & (s2 == d)
    yes = lambda: np.ones((W, L), dtype=bool)
    atg_before = yes()                                # [x]: ATG starts at x - 1
    atg_before[:, 1:L - 1] = tri(0, 3, 2)
    gt = yes()                                        # [x]: the two bases after x are GT or GC
    gt[:, :L - 2] = (s1 == 2) & ((s2 == 3) | (s2 == 1))
    gt_here = yes()                                   # [x]: x and the base after it are GT or GC
    gt_here[:, :L - 1] = (seq[:, :-1] == 2) & ((seq[:, 1:] == 3) | (seq[:, 1:] == 1))
    ag = yes()                                        # [x]: the two bases before x are AG
    ag[:, 2:] = (s0 == 0) & (s1 == 2)
    stop3 = tri(3, 0, 0) | tri(3, 0, 2) | tri(3, 2, 0)
    ends_stop, no_stop = yes(), yes()                 # [x]: the three bases ending at x are (are not) a stop codon
    ends_stop[:, 2:], no_stop[:, 2:] = stop3, ~stop3
    stop2 = yes()                                     # [x]: the base before x and x are AA, AG or GA
    stop2[:, 1:] = ((seq[:, :-1] == 0) & ((seq[:, 1:] == 0) | (seq[:, 1:] == 2))) | ((seq[:, :-1] == 2) & (seq[:, 1:] == 0))
    on_state = [(at["start"], seq == 0), (at["stop"], (seq == 0) | (seq == 2))]
    on_state += [(at[f"donor{k}"], gt) for k in range(3)] + [(at[f"acceptor{k}"], ag) for k in range(3)]
    on_move = [(at["exon1"], at["start"], atg_before), (at["donor1"], at["start"], seq == 3),
               (at["intron1"], at["start"], gt_here), (at["stop"], at["exon1"], ends_stop),
               (at["stop"], at["acceptor1"], stop2), (at["stop"], at["intron2"], ag),
               (at["exon2"], at["exon1"], no_stop), (at["donor2"], at["exon1"], no_stop)]
    on_move += [(at[f"donor{k}"], at[f"intron{k}"], ag) for k in range(3)]
    return on_state, on_move


def state_paths(logit: np.ndarray, seq: np.ndarray | None = None, rule: float = np.inf) -> np.ndarray:
    """``[W, L, 15]`` logits of one strand's states, read 5' to 3' -> ``[W, L]`` the best legal path (Viterbi over
    the log-softmax, :func:`state_moves`; a window may begin and end in any state, since it cuts genes). With
    ``seq`` ``[W, L]``, the strand's base codes in the same direction, a state or a move that the sequence does not
    allow (:func:`state_rules`) costs ``rule`` (infinite: it is never taken; nothing is fitted). Without ``seq``
    the grammar alone decides, as before."""
    W, L, S = logit.shape
    x = torch.log_softmax(torch.as_tensor(np.ascontiguousarray(logit), dtype=torch.float32), dim=-1).numpy()
    moves = state_moves()
    legal = np.where(moves >= 0, 0.0, -np.inf).astype(np.float32)        # [S, 4]
    idx = np.maximum(moves, 0)
    on_move = []
    if seq is not None:
        cost = np.float32(rule)
        on_state, by_pair = state_rules(np.asarray(seq))
        for s, ok in on_state:
            x[..., s] = np.where(ok, x[..., s], x[..., s] - cost)
        on_move = [(s, list(moves[s]).index(q), ok) for s, q, ok in by_pair]
    back = np.zeros((L, W, S), dtype=np.uint8)
    score = x[:, 0].copy()
    for t in range(1, L):
        cand = score[:, idx] + legal                                     # [W, S, 4]
        for s, c, ok in on_move:
            cand[:, s, c] = np.where(ok[:, t], cand[:, s, c], cand[:, s, c] - cost)
        k = cand.argmax(-1)
        back[t] = k
        score = np.take_along_axis(cand, k[..., None], -1)[..., 0] + x[:, t]
    path = np.zeros((W, L), dtype=np.uint8)
    state = score.argmax(-1)
    rows = np.arange(W)
    for t in range(L - 1, -1, -1):
        path[:, t] = state
        if t:
            state = idx[state, back[t, rows, state]]
    return path


def state_exons(logit: np.ndarray, strand: str, seqs: list | None = None, rule: float = np.inf) -> set:
    """Coding exons {(window, start, end)} from a state head's ``[W, L, 15]`` logits of ``strand`` (window
    coordinates; the minus strand is read from its own 5' end): the runs of coding states on the best legal path.
    With ``seqs``, the windows' base codes in forward coordinates, the path also keeps the sequence rules
    (:func:`state_rules`; ``rule`` as in :func:`state_paths`)."""
    lg = logit if strand == "plus" else logit[:, ::-1]
    seq = None
    if seqs is not None:
        seq = np.stack([np.asarray(q) for q in seqs]).astype(np.int16)
        if strand == "minus":
            seq = np.where(seq < 4, 3 - seq, seq)[:, ::-1]
    path = state_paths(lg, seq, rule)
    L = path.shape[1]
    out = set()
    for w, a, b in runs(path >= 4):
        out.add((w, a, b) if strand == "plus" else (w, L - b, L - a))
    return out


def seqs_of(genome: str, win: pl.DataFrame) -> list:
    """The windows' base codes (for the framed decoder)."""
    bases = np.memmap(interim_dir("genome", genome) / "bases.u8", dtype=np.uint8, mode="r")
    return [np.asarray(bases[o:o + WIN]) for o in win["bases_offset"].to_list()]


def smooth(call: np.ndarray, gap: int = 20, short: int = 30) -> np.ndarray:
    """``[n, L]`` calls with gaps of up to ``gap`` bases closed and runs under ``short`` bases dropped: the least
    decoding that turns per-base calls into exons (no gene model; Tiberius and Helixer decode with an HMM)."""
    from scipy.ndimage import binary_closing, binary_opening
    return np.stack([binary_opening(binary_closing(c, np.ones(gap + 1, bool)), np.ones(short, bool)) for c in call])


@app.command()
def score(out: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT"),
          name: str = typer.Option(...), labels: list[str] = typer.Option(..., help="TAG=STORE, one per annotation"),
          windows_csv: Path = typer.Option(None, "--windows"), head: str = "genes", context: int = 1048576,
          splice_head: str = typer.Option("splice", help="its logits are saved too, for the snapped exons ('' = no)"),
          frame_head: str = typer.Option("frame", help="a reading-frame head (six channels, prep_frame_labels.py): its "
                                                       "logits are saved too and the frame-aware decoder reads them "
                                                       "('' = no; a checkpoint without the head is scored without)"),
          state_head: str = typer.Option("state", help="a state head (thirty channels, prep_gene_state_labels.py): "
                                                       "its logits are saved too and its own decoder gives the "
                                                       "exons 'state' ('' = no; a checkpoint without it is scored "
                                                       "without)"),
          device: str = "cuda",
          dtype: str = typer.Option("bf16", help="bf16 | fp16 | fp32 (bf16 is emulated, slow, on Turing cards)"),
          chunk: int = typer.Option(0, help="bases per encoder chunk (memory cap: e.g. 131072 runs a 1 Mb context "
                                            "on an 11 GB card; 0: the whole window at once)"),
          shard: str = typer.Option("", help="i/n: windows k % n == i only, written under OUT/shards/; then merge"),
          hint: Path = typer.Option(None, help="a label store of this genome (a carried-over annotation: miniprot's, "
                                               "Liftoff's) given to the head as its hint; the checkpoint must have "
                                               "been trained with --xhead-hint. Without it such a checkpoint is "
                                               "scored on the sequence alone"),
          hint_skip: float = typer.Option(0.0, help="with --hint, for a checkpoint trained without --hint-skip: add "
                                                    "the hint to the head's outputs at this value, untrained (the "
                                                    "level a run with --hint-skip starts from)")
          ) -> None:
    sh = EK.parse_shard(shard)
    win = pl.read_csv(windows_csv or out / "windows.csv")
    hint_store = X.open_store(hint) if hint else None
    lab, ids = labels_of(labels, win) if sh[1] == 1 else (None, ids_of(labels))
    src = interim_dir("genome", name)
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    contigs = pl.read_parquet(src / "contigs.parquet")
    dev = torch.device(device)
    flank = (context - WIN) // 2
    for item in checkpoints:
        label, where = item.split("=", 1)
        model, state = G.load_checkpoint(where)
        heads = [h[0] for h in model.config.xheads]
        if head not in heads:
            raise typer.BadParameter(f"{label}: no head {head!r} ({heads})")
        if chunk and not EK.capped_ok(model):
            raise typer.BadParameter(f"{label}: --chunk needs a v2/v2l core without learned chunking")
        if hint_store is not None:
            n_hint = dict((h[0], h[1]) for h in model.config.xhead_hints).get(head)
            if n_hint != len(hint_store.ids) + 1:
                raise typer.BadParameter(f"{label}: --hint has {len(hint_store.ids)} channels; the checkpoint's "
                                         f"{head} head reads {'no hint' if n_hint is None else n_hint - 1}")
            if hint_skip > 0 and not model.config.xhead_hint_skip:
                with_skip = G.KronGenome(G.KronGenomeConfig(**{**model.config.to_dict(), "xhead_hint_skip": hint_skip}))
                lacking = with_skip.load_state_dict(model.state_dict(), strict=False)
                if lacking.unexpected_keys or any(not k.startswith("xhint_skip.") for k in lacking.missing_keys):
                    raise RuntimeError(f"{label}: the checkpoint does not fit its own model with the path: {lacking}")
                model = with_skip
        elif hint_skip > 0:
            raise typer.BadParameter("--hint-skip needs --hint")
        model = model.to(dev).eval()
        sp_head = splice_head if splice_head in heads else ""
        fr_head = frame_head if frame_head in heads else ""
        st_head = state_head if state_head in heads else ""
        # a joint gene head (merge_label_stores.py: gene structure, then the four splice sites, then the six frame
        # channels, as one head): its own channels serve where the model has no separate splice or frame head
        n_out = {h[0]: int(h[1]) for h in model.config.xheads}[head]
        joint = n_out >= len(ids) + 10
        jsp = slice(len(ids), len(ids) + 4) if joint and not sp_head else None
        jfr = slice(len(ids) + 4, len(ids) + 10) if joint and not fr_head else None
        model.x_active, model.x_span = {head, sp_head, fr_head, st_head} - {""}, (flank, flank + WIN)
        unit = 2 ** model.config.n_down
        rows = [k for k in range(win.height) if EK.mine(k, sh)]
        pred = np.zeros((len(rows), WIN, len(ids)), dtype=np.float16)
        sp = np.zeros((len(rows), WIN, 4), dtype=np.float16) if sp_head or jsp else None
        fr = np.zeros((len(rows), WIN, 6), dtype=np.float16) if fr_head or jfr else None
        stt = np.zeros((len(rows), WIN, 2 * len(STATE_NAMES)), dtype=np.float16) if st_head else None
        t0 = time.time()
        for j, (k, r) in enumerate((k, r) for k, r in enumerate(win.iter_rows(named=True)) if EK.mine(k, sh)):
            seq = torch.from_numpy(XB.codes_of(contigs, bases, r["chrom"], r["start"] - flank, r["end"] + flank)).to(dev)
            seg = torch.zeros(1, context // unit, dtype=torch.long, device=dev)
            ctx = torch.zeros(1, dtype=torch.long, device=dev) if model.config.n_contexts > 0 else None
            model.x_hint = None
            if hint_store is not None:
                model.x_hint = {head: hint_window(hint_store, int(r["bases_offset"]), flank, context, dev)}
            with torch.no_grad(), EK.autocast(dev, dtype):
                if chunk:
                    EK.forward_capped(model, seq, ctx, (flank, flank + WIN), chunk)
                else:
                    model(seq[None], seg, ctx)
            pred[j] = model.last_x[head][0][:, :len(ids)].float().clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)
            for arr, own, cut, n_ in ((sp, sp_head, jsp, 4), (fr, fr_head, jfr, 6)):
                if arr is not None:               # a head of its own, or the joint gene head's channels
                    got = model.last_x[own][0][:, :n_] if own else model.last_x[head][0][:, cut]
                    arr[j] = got.float().clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)
            if stt is not None:
                stt[j] = model.last_x[st_head][0][:, :stt.shape[-1]].float().clamp(-6e4, 6e4).cpu().numpy().astype(np.float16)
        info = dict(label=label, checkpoint=str(where), step=int(state.get("step", -1)), genome=name, dtype=dtype,
                    context=context, chunk=chunk, hint=str(hint) if hint else None,
                    hint_skip=float(model.config.xhead_hint_skip) if hint else 0.0,
                    n_windows=win.height, seconds=round(time.time() - t0, 1))
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if sh[1] > 1:                                   # a shard: its windows' logits, joined by merge
            d = out / "shards" / label
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{EK.tag(sh)}.npy", pred)
            if sp is not None:
                np.save(d / f"{EK.tag(sh)}.splice.npy", sp)
            if fr is not None:
                np.save(d / f"{EK.tag(sh)}.frame.npy", fr)
            if stt is not None:
                np.save(d / f"{EK.tag(sh)}.state.npy", stt)
            (d / f"{EK.tag(sh)}.json").write_text(json.dumps(dict(info, rows=rows, shard=list(sh)), indent=1))
            typer.echo(f"{label}: shard {EK.tag(sh)}, {len(rows)} windows in {info['seconds']:.0f} s")
            continue
        finish(out, info, pred, lab, ids, sp, seqs_of(name, win), isoforms_of(labels, win), frame=fr, state=stt)


def hint_window(store, offset: int, flank: int, context: int, device=None) -> torch.Tensor:
    """``x_hint`` for one scored window: ``[1, channels + 1, context]`` with the store's rows over the window's own
    bases (``offset`` in the genome's flat bases, ``flank`` into the context) and the flag channel set. The flanks
    carry no hint: the head's hint map reaches 3 bases, and only the window's bases are scored."""
    from kron_dna import hints as HN
    n = len(store.ids)
    row = np.zeros((context, n), dtype=np.float32)
    row[flank:flank + WIN] = np.asarray(store.window(offset, WIN, WIN), dtype=np.float32)
    return HN.make_hint([row], context, n, device=device)


def ids_of(labels: list[str]) -> list[str]:
    return X.open_store(labels[0].split("=", 1)[1]).ids


def isoform_exons(gtf: Path, win: pl.DataFrame, chrom_prefix: str = "") -> dict:
    """The annotation's distinct coding exons as gffcompare sees a CDS-only reference: per transcript, its CDS rows
    (the stop codon joined on, as in the labels) merged where they touch; the distinct ``(start, end)`` over all
    transcripts, kept when the exon lies wholly inside a window (window coordinates). ``{"plus": {(window, start,
    end)}, "minus": ...}``. Unlike the label runs, isoforms are not pooled: two isoforms' exons with different
    ends stay two exons."""
    from kron_dna.prep.features import read_features
    g = read_features(gtf).filter(pl.col("type").is_in(["CDS", "stop_codon"])).sort("tid", "start0")
    merged: set = set()
    cur = None
    for chrom, strand, tid, a, b in g.select("chrom", "strand", "tid", "start0", "end").iter_rows():
        if cur and cur[2] == tid and a <= cur[4]:
            cur[4] = max(cur[4], b)
            continue
        if cur:
            merged.add((cur[0], cur[1], cur[3], cur[4]))
        cur = [chrom_prefix + chrom, strand, tid, a, b]
    if cur:
        merged.add((cur[0], cur[1], cur[3], cur[4]))
    by: dict = {}
    for w, r in enumerate(win.iter_rows(named=True)):
        by.setdefault(r["chrom"], []).append((int(r["start"]), int(r["end"]), w))
    out = {"plus": set(), "minus": set()}
    for chrom, strand, a, b in merged:
        for lo, hi, w in by.get(chrom, ()):
            if a > lo and b < hi:                      # wholly inside: an exon at a window's edge is not scored
                out["plus" if strand == "+" else "minus"].add((w, a - lo, b - lo))
    return out


def isoforms_of(labels: list[str], win: pl.DataFrame) -> dict:
    """``isoform_exons`` per annotation tag, from the GTF each label store records it was built from (its
    ``labels.json``: ``annotation``); a store without that record, or whose file is gone, is left out."""
    out = {}
    for t, p in (s.split("=", 1) for s in labels):
        meta = Path(p) / "labels.json"
        gtf = Path(json.loads(meta.read_text()).get("annotation", "")) if meta.exists() else None
        if gtf and gtf.is_file():
            out[t] = isoform_exons(gtf, win)
    return out


def labels_of(labels: list[str], win: pl.DataFrame) -> tuple[dict, list[str]]:
    stores = {t: X.open_store(p) for t, p in (s.split("=", 1) for s in labels)}
    ids = next(iter(stores.values())).ids
    assert all(st.ids == ids for st in stores.values()), "the annotations' channels differ"
    lab = {t: np.stack([st.window(int(r["bases_offset"]), WIN, WIN) for r in win.iter_rows(named=True)]).astype(bool)
           for t, st in stores.items()}                                 # [n, WIN, 14] each
    return lab, ids


@app.command()
def merge(out: Path, label: str, shards: int = typer.Option(..., help="n, as in --shard i/n"),
          labels: list[str] = typer.Option(..., help="TAG=STORE, as given to score"),
          windows_csv: Path = typer.Option(None, "--windows")) -> None:
    """Joins the n shards of LABEL and computes every metric, as an unsharded score would."""
    win = pl.read_csv(windows_csv or out / "windows.csv")
    d = out / "shards" / label
    missing = [i for i in range(shards) if not (d / f"{i}-of-{shards}.npy").exists()]
    if missing:
        raise typer.BadParameter(f"{label}: shards {missing} of {shards} missing")
    infos = [json.loads((d / f"{i}-of-{shards}.json").read_text()) for i in range(shards)]
    for k in ("checkpoint", "step", "genome", "dtype", "n_windows"):
        if len({json.dumps(i[k]) for i in infos}) > 1:
            raise typer.BadParameter(f"{label}: shards differ in {k}")
    if infos[0]["n_windows"] != win.height:
        raise typer.BadParameter(f"{label}: shards were scored on {infos[0]['n_windows']} windows, not {win.height}")
    lab, ids = labels_of(labels, win)
    pred = np.zeros((win.height, WIN, len(ids)), dtype=np.float16)
    has_sp = all((d / f"{i}-of-{shards}.splice.npy").exists() for i in range(shards))
    sp = np.zeros((win.height, WIN, 4), dtype=np.float16) if has_sp else None
    has_fr = all((d / f"{i}-of-{shards}.frame.npy").exists() for i in range(shards))
    fr = np.zeros((win.height, WIN, 6), dtype=np.float16) if has_fr else None
    has_st = all((d / f"{i}-of-{shards}.state.npy").exists() for i in range(shards))
    stt = np.zeros((win.height, WIN, 2 * len(STATE_NAMES)), dtype=np.float16) if has_st else None
    seen = np.zeros(win.height, dtype=int)
    for i, inf in enumerate(infos):
        pred[inf["rows"]] = np.load(d / f"{i}-of-{shards}.npy")
        if has_sp:
            sp[inf["rows"]] = np.load(d / f"{i}-of-{shards}.splice.npy")
        if has_fr:
            fr[inf["rows"]] = np.load(d / f"{i}-of-{shards}.frame.npy")
        if has_st:
            stt[inf["rows"]] = np.load(d / f"{i}-of-{shards}.state.npy")
        seen[inf["rows"]] += 1
    if not (seen == 1).all():
        raise typer.BadParameter(f"{label}: windows not covered exactly once")
    finish(out, dict(infos[0], seconds=sum(i["seconds"] for i in infos), shards=shards), pred, lab, ids, sp,
           seqs_of(infos[0]["genome"], win), isoforms_of(labels, win), frame=fr, state=stt)


@app.command()
def rescore(out: Path, label: str, labels: list[str] = typer.Option(..., help="TAG=STORE, as given to score"),
            windows_csv: Path = typer.Option(None, "--windows")) -> None:
    """Every metric again from the saved logits (OUT/LABEL.genes.npy) and labels: no card."""
    win = pl.read_csv(windows_csv or out / "windows.csv")
    info = json.loads((out / f"{label}.genes.json").read_text())
    info = {k: v for k, v in info.items() if k not in ("annotations", "disagreement")}
    lab, ids = labels_of(labels, win)
    sp, fr, stt = out / f"{label}.splice.npy", out / f"{label}.frame.npy", out / f"{label}.state.npy"
    finish(out, info, np.load(out / f"{label}.genes.npy"), lab, ids, np.load(sp) if sp.exists() else None,
           seqs_of(info["genome"], win), isoforms_of(labels, win), frame=np.load(fr) if fr.exists() else None,
           state=np.load(stt) if stt.exists() else None)


def projection_scores(call: np.ndarray, truth: np.ndarray, ids: list[str], iso_call: dict | None = None,
                      iso_truth: dict | None = None) -> dict:
    """An annotation carried over from another species (``call``, labels ``[windows, WIN, channels]`` bool) against
    the species' own (``truth``), with the measures the head is scored with: base-wise F1 per channel, Genic and
    Subgenic F1, the CDS exon level on label runs (exact ends, and within 10 bases), and, given each side's
    isoform exons (:func:`isoform_exons`), gffcompare's CDS-exon level (exact and within 3 bases)."""
    per = {}
    for c, i in enumerate(ids):
        yc, pc = truth[..., c], call[..., c]
        per[i] = dict(f1=f1(int((yc & pc).sum()), int((~yc & pc).sum()), int((yc & ~pc).sum())),
                      positives=int(yc.sum()), called=int(pc.sum()))
    out = dict(channels=per)
    for nm, kinds in (("genic_f1", GENIC), ("subgenic_f1", SUBGENIC)):
        cols = [c for c, i in enumerate(ids) if i.rsplit("_", 1)[0] in kinds]
        yc, pc = truth[..., cols], call[..., cols]
        out[nm] = f1(int((yc & pc).sum()), int((~yc & pc).sum()), int((yc & ~pc).sum()))
    for tol, key in ((0, "cds_exon_f1"), (10, "cds_exon_f1_within10")):
        ex = {st: exon_f1(call[..., ids.index(f"cds_{st}")], truth[..., ids.index(f"cds_{st}")], tol)
              for st in ("plus", "minus")}
        if tol:
            mp, ma = (sum(v[k] for v in ex.values()) for k in ("matched_predicted", "matched_annotated"))
            pr, rc = mp / max(sum(v["predicted"] for v in ex.values()), 1), ma / max(sum(v["annotated"] for v in ex.values()), 1)
            out[key] = float(2 * pr * rc / max(pr + rc, 1e-12))
        else:
            tp = sum(v["exact"] for v in ex.values())
            out[key] = f1(tp, sum(v["predicted"] for v in ex.values()) - tp, sum(v["annotated"] for v in ex.values()) - tp)
            out["cds_exons"] = ex
    if iso_call is not None and iso_truth is not None:
        n_p, n_t = (sum(len(d[st]) for st in ("plus", "minus")) for d in (iso_call, iso_truth))
        tp = sum(len(iso_call[st] & iso_truth[st]) for st in ("plus", "minus"))
        hp = sum(near(iso_call[st], iso_truth[st], 3) for st in ("plus", "minus"))
        ht = sum(near(iso_truth[st], iso_call[st], 3) for st in ("plus", "minus"))
        pr, rc = hp / max(n_p, 1), ht / max(n_t, 1)
        out["isoforms"] = dict(f1=f1(tp, n_p - tp, n_t - tp), predicted=n_p, annotated=n_t, exact=tp,
                               precision=tp / max(n_p, 1), recall=tp / max(n_t, 1),
                               f1_within3=float(2 * pr * rc / max(pr + rc, 1e-12)))
        out["cds_exon_f1_isoforms"] = out["isoforms"]["f1"]
        out["cds_exon_f1_isoforms_within3"] = out["isoforms"]["f1_within3"]
    return out


@app.command()
def projected(out: Path, label: str, truth: Path = typer.Option(..., help="the species' own label store"),
              projection: Path = typer.Option(..., help="the label store built from the carried-over annotation"),
              windows_csv: Path = typer.Option(None, "--windows")) -> None:
    """A carried-over annotation (Liftoff's, as a label store of the same genome) scored on OUT's windows like a
    model: no card, no model. Writes OUT/LABEL.projected.json."""
    win = pl.read_csv(windows_csv or out / "windows.csv")
    tag = {"truth": str(truth), "projection": str(projection)}
    lab, ids = labels_of([f"{k}={v}" for k, v in tag.items()], win)
    iso = isoforms_of([f"{k}={v}" for k, v in tag.items()], win)
    res = projection_scores(lab["projection"], lab["truth"], ids, iso.get("projection"), iso.get("truth"))
    res.update(label=label, windows=win.height, truth=str(truth), projection=str(projection))
    (out / f"{label}.projected.json").write_text(json.dumps(res, indent=1))
    typer.echo(f"{label}: Genic F1 {res['genic_f1']:.3f}, Subgenic F1 {res['subgenic_f1']:.3f}, CDS exon F1 "
               f"{res['cds_exon_f1']:.3f} (within 10 bases {res['cds_exon_f1_within10']:.3f})"
               + (f"; against each isoform's exons {res['cds_exon_f1_isoforms']:.3f} (within 3 bases "
                  f"{res['cds_exon_f1_isoforms_within3']:.3f}; {res['isoforms']['predicted']} carried over, "
                  f"{res['isoforms']['annotated']} annotated)" if "isoforms" in res else ""))


def combine(call: np.ndarray, proj: np.ndarray, ids: list[str], gap: int = 20,
            least: int = 0) -> tuple[np.ndarray, dict]:
    """A carried-over annotation completed by the model: ``proj`` (labels ``[windows, WIN, channels]`` bool) is kept
    as it is, and the model's calls ``call`` (same shape) are added only as whole genes the projection has nothing
    for. Per strand, a model gene is a maximal run of bases with any channel of that strand called (gaps of up to
    ``gap`` bases closed); it is added when no base of it lies in a projected gene of the same strand (any channel of
    the projection set there), and dropped whole otherwise, so no model call ever touches a projected gene.
    Model genes shorter than ``least`` bases (after closing gaps) are dropped too.
    Returns (the combined labels, counts per strand)."""
    out = proj.copy()
    info = {}
    for st in ("plus", "minus"):
        cols = [c for c, i in enumerate(ids) if i.endswith("_" + st)]
        here = proj[..., cols].any(-1)                                   # [n, WIN]: a projected gene of this strand
        gene = call[..., cols].any(-1)
        kept = dropped = 0
        take = np.zeros_like(gene)
        for w in range(gene.shape[0]):
            g = gene[w]
            edges = np.flatnonzero(np.diff(np.concatenate([[0], g.view(np.int8), [0]])))
            starts, ends = edges[::2], edges[1::2]
            if len(starts) > 1 and gap:                                  # close short gaps between runs
                join = starts[1:] - ends[:-1] <= gap
                starts, ends = starts[np.concatenate([[True], ~join])], ends[np.concatenate([~join, [True]])]
            for a_, b_ in zip(starts, ends):
                if here[w, a_:b_].any() or b_ - a_ < least:
                    dropped += 1
                else:
                    kept += 1
                    take[w, a_:b_] = True
        for c in cols:
            out[..., c] |= call[..., c] & take
        info[st] = dict(model_genes_added=kept, model_genes_dropped=dropped, bases_added=int((gene & take).sum()),
                        projected_bases=int(here.sum()))
    return out, info


@app.command()
def combined(out: Path, label: str, name: str = typer.Option(..., help="the projection's label, for the file name"),
             truth: Path = typer.Option(..., help="the species' own label store"),
             projection: Path = typer.Option(..., help="the label store built from the carried-over annotation"),
             gap: int = 20, least: int = 0, windows_csv: Path = typer.Option(None, "--windows")) -> None:
    """The carried-over annotation plus the model's genes where it has none (:func:`combine`), from the saved logits
    OUT/LABEL.genes.npy, scored like ``projected``; beside it the model alone and the projection alone through the
    same measures, and how much of the species' own annotation lies outside every projected gene. Base-wise and
    CDS-exon (label run) levels only: the model's calls are its raw calls (logit above 0), not a decoder's exons.
    Writes OUT/LABEL+NAME.combined.json."""
    win = pl.read_csv(windows_csv or out / "windows.csv")
    lab, ids = labels_of([f"truth={truth}", f"projection={projection}"], win)
    call = np.load(out / f"{label}.genes.npy") > 0
    both, info = combine(call, lab["projection"], ids, gap, least)
    res = dict(label=label, projection_label=name, windows=win.height, truth=str(truth), projection=str(projection),
               gap=gap, least=least, merge=info,
               combined=projection_scores(both, lab["truth"], ids),
               model=projection_scores(call, lab["truth"], ids),
               projection_alone=projection_scores(lab["projection"], lab["truth"], ids))
    cols = [c for c, i in enumerate(ids) if i.rsplit("_", 1)[0] in GENIC]
    outside = np.zeros(lab["truth"].shape[:2] + (len(cols),), dtype=bool)
    for k, c in enumerate(cols):
        st = ids[c].rsplit("_", 1)[1]
        here = lab["projection"][..., [j for j, i in enumerate(ids) if i.endswith("_" + st)]].any(-1)
        outside[..., k] = lab["truth"][..., c] & ~here
    n_out, n_all = int(outside.sum()), int(lab["truth"][..., cols].sum())
    got = int((outside & both[..., cols]).sum())
    res["outside_projection"] = dict(annotated_genic_bases=n_all, of_them_outside=n_out,
                                     share_outside=n_out / max(n_all, 1), found_by_model=got / max(n_out, 1))
    (out / f"{label}+{name}{f'-gap{gap}-least{least}' if (gap, least) != (20, 0) else ''}.combined.json").write_text(json.dumps(res, indent=1))
    for k in ("projection_alone", "model", "combined"):
        r = res[k]
        typer.echo(f"{label}+{name} {k}: Genic F1 {r['genic_f1']:.3f}, Subgenic F1 {r['subgenic_f1']:.3f}, "
                   f"CDS exon F1 {r['cds_exon_f1']:.3f} (within 10 bases {r['cds_exon_f1_within10']:.3f})")
    typer.echo(f"{label}+{name}: {n_out / max(n_all, 1):.1%} of the annotated genic bases lie outside every projected "
               f"gene; the added model genes find {got / max(n_out, 1):.1%} of them; added "
               + ", ".join(f"{info[s]['model_genes_added']} ({s})" for s in info) + ", dropped "
               + ", ".join(f"{info[s]['model_genes_dropped']} ({s})" for s in info))


def finish(out: Path, info: dict, pred: np.ndarray, lab: dict, ids: list[str], splice: np.ndarray | None = None,
           seqs: list | None = None, iso: dict | None = None, frame: np.ndarray | None = None,
           state: np.ndarray | None = None) -> None:
    """Every metric from the logits ``pred`` [windows, WIN, channels] against each annotation's labels; with the
    splice head's logits ``splice`` [windows, WIN, 4] also the snapped exons; with a state head's logits ``state``
    [windows, WIN, 30] (plus states, then minus) also its own decoder's exons, "state", and with ``seqs`` the same
    decoder held to the sequence rules, "state_rules"."""
    label = info["label"]
    for k in ("rows", "shard"):
        info.pop(k, None)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{label}.genes.npy", pred)         # the logits, so later metrics need no card
    call = pred > 0
    sm_cds = {st: smooth(call[..., ids.index(f"cds_{st}")]) for st in ("plus", "minus")}
    snapped = None
    if splice is not None:
        np.save(out / f"{label}.splice.npy", splice)
        snapped = {"snapped": {st: snap(sm_cds[st], splice, st) for st in ("plus", "minus")},
                   "paired": {st: pair_exons(pred[..., ids.index(f"cds_{st}")], splice, st) for st in ("plus", "minus")},
                   "chained": {st: chain_exons(pred[..., ids.index(f"cds_{st}")], splice, st, sm_cds[st])
                               for st in ("plus", "minus")}}
        if seqs is not None:
            snapped["framed"] = {st: chain_exons_framed(pred[..., ids.index(f"cds_{st}")], splice, st, seqs, sm_cds[st])
                                 for st in ("plus", "minus")}
            if all(f"intron_{st}" in ids for st in ("plus", "minus")):          # the fixed frame-aware decoder
                snapped["hmm"] = {st: hmm_exons(pred[..., ids.index(f"cds_{st}")], pred[..., ids.index(f"intron_{st}")],
                                                splice, st, seqs) for st in ("plus", "minus")}
                snapped["hmm_light"] = {st: hmm_exons(pred[..., ids.index(f"cds_{st}")], pred[..., ids.index(f"intron_{st}")],
                                                      splice, st, seqs, cds_w=HMM_LIGHT, intron_w=HMM_LIGHT)
                                        for st in ("plus", "minus")}      # the tracks weighed down against the sites
                if frame is not None:             # the same decoder reading a frame head's six channels (frame0-2
                    np.save(out / f"{label}.frame.npy", frame)                # plus, then minus) -> exons "hmm_frame"
                    snapped["hmm_frame"] = {st: hmm_exons(
                        pred[..., ids.index(f"cds_{st}")], pred[..., ids.index(f"intron_{st}")], splice, st, seqs,
                        frame=frame[..., 3 * k:3 * k + 3]) for k, st in enumerate(("plus", "minus"))}
                    snapped["hmm_light_frame"] = {st: hmm_exons(
                        pred[..., ids.index(f"cds_{st}")], pred[..., ids.index(f"intron_{st}")], splice, st, seqs,
                        frame=frame[..., 3 * k:3 * k + 3], cds_w=HMM_LIGHT, intron_w=HMM_LIGHT)
                        for k, st in enumerate(("plus", "minus"))}
            outer = {"plus": ("utr5_plus", "utr3_plus"), "minus": ("utr3_minus", "utr5_minus")}     # below, above an exon
            if all(c in ids for cs_ in outer.values() for c in cs_):
                snapped["terminal"] = {st: chain_exons_framed(
                    pred[..., ids.index(f"cds_{st}")], splice, st, seqs, sm_cds[st],
                    utr=tuple(pred[..., ids.index(c)] for c in outer[st])) for st in ("plus", "minus")}
    if state is not None:                             # the state head read by its own grammar (state_exons)
        np.save(out / f"{label}.state.npy", state)
        n_st = len(STATE_NAMES)
        snapped = dict(snapped or {}, state={st: state_exons(state[..., k * n_st:(k + 1) * n_st].astype(np.float32), st)
                                             for k, st in enumerate(("plus", "minus"))})
        if seqs is not None:                          # the same grammar held to the sequence rules: "state_rules"
            snapped["state_rules"] = {st: state_exons(state[..., k * n_st:(k + 1) * n_st].astype(np.float32), st, seqs)
                                      for k, st in enumerate(("plus", "minus"))}
    res = dict(info, annotations={})
    for t, y in lab.items():
        per = {}
        for c, i in enumerate(ids):
            yc, pc = y[..., c], call[..., c]
            tp, fp, fn = int((yc & pc).sum()), int((~yc & pc).sum()), int((yc & ~pc).sum())
            ap = XB.RankedSplice(pred[..., c], yc).ap() if yc.any() else float("nan")
            per[i] = dict(ap=ap, f1=f1(tp, fp, fn), positives=int(yc.sum()))
        summ = {}
        for nm, kinds in (("genic_f1", GENIC), ("subgenic_f1", SUBGENIC)):
            cols = [c for c, i in enumerate(ids) if i.rsplit("_", 1)[0] in kinds]
            yc, pc = y[..., cols], call[..., cols]
            summ[nm] = f1(int((yc & pc).sum()), int((~yc & pc).sum()), int((yc & ~pc).sum()))
        ex = {st: exon_f1(call[..., ids.index(f"cds_{st}")], y[..., ids.index(f"cds_{st}")])
              for st in ("plus", "minus")}
        tp_ = sum(v["exact"] for v in ex.values())
        summ["cds_exon_f1"] = f1(tp_, sum(v["predicted"] for v in ex.values()) - tp_,
                                 sum(v["annotated"] for v in ex.values()) - tp_)
        variants = {}                                # the same exons after smoothing, and with ends within 10 bp
        for nm, sm, tol in (("smoothed", True, 0), ("within10", False, 10), ("smoothed_within10", True, 10)):
            per_st = {st: exon_f1(sm_cds[st] if sm else call[..., ids.index(f"cds_{st}")],
                                  y[..., ids.index(f"cds_{st}")], tol) for st in ("plus", "minus")}
            if tol:
                P_, T_ = (sum(v[k] for v in per_st.values()) for k in ("predicted", "annotated"))
                mp, ma = (sum(v[k] for v in per_st.values()) for k in ("matched_predicted", "matched_annotated"))
                pr, rc = mp / max(P_, 1), ma / max(T_, 1)
                variants[nm] = dict(f1=float(2 * pr * rc / max(pr + rc, 1e-12)), per_strand=per_st)
            else:
                tp2 = sum(v["exact"] for v in per_st.values())
                variants[nm] = dict(f1=f1(tp2, sum(v["predicted"] for v in per_st.values()) - tp2,
                                          sum(v["annotated"] for v in per_st.values()) - tp2), per_strand=per_st)
            summ[f"cds_exon_f1_{nm}"] = variants[nm]["f1"]
        for nm, dec in (snapped or {}).items():      # exons with their ends on the splice head's sites: exact ends
            per_st = {}
            for st in ("plus", "minus"):
                tr = runs(y[..., ids.index(f"cds_{st}")])
                tp2 = len(dec[st] & tr)
                per_st[st] = dict(f1=f1(tp2, len(dec[st]) - tp2, len(tr) - tp2), predicted=len(dec[st]),
                                  annotated=len(tr), exact=tp2)
            tp2 = sum(v["exact"] for v in per_st.values())
            variants[nm] = dict(f1=f1(tp2, sum(v["predicted"] for v in per_st.values()) - tp2,
                                      sum(v["annotated"] for v in per_st.values()) - tp2), per_strand=per_st)
            summ[f"cds_exon_f1_{nm}"] = variants[nm]["f1"]
            if iso and t in iso:                     # against each isoform's exons (gffcompare's CDS-exon level)
                edge = pred.shape[1]
                P = {st: {e for e in dec[st] if e[1] > 0 and e[2] < edge} for st in ("plus", "minus")}
                n_p, n_t = sum(map(len, P.values())), sum(len(iso[t][st]) for st in P)
                tp3 = sum(len(P[st] & iso[t][st]) for st in P)
                hp = sum(near(P[st], iso[t][st], 3) for st in P)
                ht = sum(near(iso[t][st], P[st], 3) for st in P)
                pr, rc = hp / max(n_p, 1), ht / max(n_t, 1)
                variants[nm]["isoforms"] = dict(f1=f1(tp3, n_p - tp3, n_t - tp3), predicted=n_p, annotated=n_t, exact=tp3,
                                                precision=tp3 / max(n_p, 1), recall=tp3 / max(n_t, 1),
                                                f1_within3=float(2 * pr * rc / max(pr + rc, 1e-12)))
                summ[f"cds_exon_f1_{nm}_isoforms"] = variants[nm]["isoforms"]["f1"]
                summ[f"cds_exon_f1_{nm}_isoforms_within3"] = variants[nm]["isoforms"]["f1_within3"]
        res["annotations"][t] = dict(channels=per, cds_exons=ex, cds_exon_variants=variants, **summ)
    tags = list(lab)
    if len(tags) == 2:                           # where the two annotations disagree: whose side the head takes
        a, b = tags
        dis = {}
        for c, i in enumerate(ids):
            d = lab[a][..., c] != lab[b][..., c]
            n = int(d.sum())
            if n:
                pc = call[..., c][d]
                dis[i] = dict(bases=n, agrees_with={a: float((pc == lab[a][..., c][d]).mean()),
                                                    b: float((pc == lab[b][..., c][d]).mean())})
        res["disagreement"] = dis
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}.genes.json").write_text(json.dumps(res, indent=1))
    for t in tags:
        an = res["annotations"][t]
        typer.echo(f"{label} vs {t}: Genic F1 {an['genic_f1']:.3f}, Subgenic F1 {an['subgenic_f1']:.3f}, "
                   f"CDS exon F1 {an['cds_exon_f1']:.3f} (smoothed {an['cds_exon_f1_smoothed']:.3f}, ±10 bp "
                   f"{an['cds_exon_f1_within10']:.3f}, both {an['cds_exon_f1_smoothed_within10']:.3f}"
                   + (f", snapped to splice sites {an['cds_exon_f1_snapped']:.3f}, between site pairs "
                      f"{an['cds_exon_f1_paired']:.3f}" if "cds_exon_f1_paired" in an else "")
                   + "); AP "
                   + ", ".join(f"{i} {v['ap']:.2f}" for i, v in an["channels"].items() if i.endswith("_plus")))
    if "disagreement" in res:
        for i, v in res["disagreement"].items():
            typer.echo(f"  {i}: {v['bases']:,} bases differ; head agrees with "
                       + ", ".join(f"{t} {s:.1%}" for t, s in v["agrees_with"].items()))


def site_exons(splice: np.ndarray, seqs: list) -> dict:
    """Coding exons from splice-site logits ``[windows, L, 4]`` and the sequence alone, by the two frame-aware
    decoders with their coding and intron inputs flat: ``{"framed": {strand: exons}, "hmm": ...}``. ``framed``
    (``chain_exons_framed``) gives internal exons between two sites with an open frame kept across introns;
    ``hmm`` (``hmm_exons``) adds first and last exons at start and stop codons. Any model with splice-site
    probabilities goes through the same decoder, nothing fitted to it."""
    flat = np.zeros(splice.shape[:2], dtype=np.float32)
    return {"framed": {st: chain_exons_framed(flat, splice, st, seqs) for st in ("plus", "minus")},
            "hmm": {st: hmm_exons(flat, flat, splice, st, seqs, shift=dict(cds=0.0, intron=0.0))
                    for st in ("plus", "minus")}}


def match_scale(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """``x`` ``[windows, L, channels]`` with each channel's values replaced by ``ref``'s of the same rank (quantile
    mapping over all windows): ``x``'s ordering on ``ref``'s scale. No labels are read. The decoders' thresholds
    were set on our head's scale; another model's probabilities need not mean the same."""
    out = np.empty_like(ref)
    for c in range(x.shape[-1]):
        o = out[..., c].reshape(-1)
        o[np.argsort(x[..., c].reshape(-1), kind="stable")] = np.sort(ref[..., c].reshape(-1))
        out[..., c] = o.reshape(ref.shape[:-1])
    return out


def exon_counts(dec: dict, truth: dict, n_win: int) -> np.ndarray:
    """Per window ``[n_win, 3]``: exons called and annotated with the same two ends, called, annotated (both
    strands; ``dec`` and ``truth`` ``{strand: {(window, start, end)}}``)."""
    c = np.zeros((n_win, 3), dtype=np.int64)
    for st in dec:
        for k, es in enumerate((dec[st] & truth[st], dec[st], truth[st])):
            np.add.at(c[:, k], [e[0] for e in es], 1)
    return c


def f1_counts(c: np.ndarray) -> np.ndarray:
    """F1 from ``[..., 3]`` counts (exact, called, annotated)."""
    return 2 * c[..., 0] / np.maximum(c[..., 1] + c[..., 2], 1)


def boot_windows(counts: dict, n_boot: int = 1000, seed: int = 0) -> dict:
    """F1 per label with a 95% interval from resampling whole windows, the same draws for every label, and each
    later label's difference from the first with its interval. ``counts``: ``{label: [n_win, 3]}``."""
    n = next(iter(counts.values())).shape[0]
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    draws = {k: f1_counts(c[idx].sum(1)) for k, c in counts.items()}
    ci = lambda d: [float(x) for x in np.percentile(d, [2.5, 97.5])]                    # noqa: E731
    out = {k: dict(f1=float(f1_counts(c.sum(0))), ci=ci(draws[k]), exact=int(c[:, 0].sum()), called=int(c[:, 1].sum()),
                   annotated=int(c[:, 2].sum()),
                   precision=float(c[:, 0].sum() / c[:, 1].sum()) if c[:, 1].sum() else None,      # no call: undefined
                   recall=float(c[:, 0].sum() / max(c[:, 2].sum(), 1))) for k, c in counts.items()}
    first = next(iter(counts))
    for k in list(counts)[1:]:
        out[k]["minus_" + first] = dict(diff=out[k]["f1"] - out[first]["f1"], ci=ci(draws[k] - draws[first]))
    return out


@app.command("hmm-weights")
def hmm_weights(out: Path, label: str, name: str = typer.Option(..., help="the prepared genome's name"),
                labels: list[str] = typer.Option(..., help="TAG=STORE"),
                weights: str = typer.Option("1:1,0:1,1:0,0:0", help="CDS:INTRON track weights, comma separated"),
                windows_csv: Path = typer.Option(None, "--windows"), n_boot: int = 1000, seed: int = 0) -> None:
    """The HMM decoder's coding exons with the genes head's CDS and intron tracks weighted (``hmm_exons`` ``cds_w``,
    ``intron_w``; 1:1 is the decoder as scored, 0:0 the sites and the sequence alone), from the saved logits
    ``OUT/LABEL.genes.npy`` and ``.splice.npy``: what each track adds or costs, with counts, an interval over
    windows and each setting's paired difference from the first. A weight is chosen on a tuning species only.
    Writes ``OUT/LABEL.hmm-weights.json``."""
    win = pl.read_csv(windows_csv or out / "windows.csv")
    lab, ids = labels_of(labels, win)
    iso, seqs = isoforms_of(labels, win), seqs_of(name, win)
    pred, sp = np.load(out / f"{label}.genes.npy"), np.load(out / f"{label}.splice.npy")
    dec = {}
    for wt in weights.split(","):
        cw, iw = (float(x) for x in wt.split(":"))
        dec[wt] = {st: hmm_exons(pred[..., ids.index(f"cds_{st}")], pred[..., ids.index(f"intron_{st}")], sp, st, seqs,
                                 cds_w=cw, intron_w=iw) for st in ("plus", "minus")}
    res = dict(label=label, genome=name, windows=win.height, weights=list(dec), n_boot=n_boot, seed=seed, annotations={})
    for t, y in lab.items():
        truth = {"runs": {st: runs(y[..., ids.index(f"cds_{st}")]) for st in ("plus", "minus")}}
        if t in iso:
            truth["isoforms"] = iso[t]
        per = {}
        for kind, tr in truth.items():
            inside = (lambda es: {e for e in es if e[1] > 0 and e[2] < WIN}) if kind == "isoforms" else (lambda es: es)
            per[kind] = boot_windows({wt: exon_counts({st: inside(d[st]) for st in tr}, tr, win.height)
                                      for wt, d in dec.items()}, n_boot, seed)
            for wt, r in per[kind].items():
                typer.echo(f"{t} {kind} cds:intron {wt}: F1 {r['f1']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}], called "
                           f"{r['called']}, exact {r['exact']} of {r['annotated']}"
                           + "".join(f", minus {k[6:]} {x['diff']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
                                     for k, x in r.items() if k.startswith("minus_")))
        res["annotations"][t] = per
    (out / f"{label}.hmm-weights.json").write_text(json.dumps(res, indent=1))


@app.command()
def sites(out: Path, models: list[str] = typer.Argument(..., help="LABEL: OUT/LABEL.splice.npy is read"),
          name: str = typer.Option(..., help="the prepared genome's name"),
          labels: list[str] = typer.Option(..., help="TAG=STORE, the gene-structure label stores"),
          windows_csv: Path = typer.Option(None, "--windows"), n_boot: int = 1000, seed: int = 0,
          match_first: bool = typer.Option(False, help="put every later model's site scores on the first model's "
                                                       "scale by rank (match_scale), per channel, no labels read")
          ) -> None:
    """Coding-exon F1 from each model's saved splice-site logits and the sequence alone (``site_exons``): the same
    decoder for every model, so models with no coding track (AlphaGenome) are set beside ours on gene structure.
    Exact ends, against the label runs and against each isoform's exons; intervals over windows; every later
    model's difference from the first. No card. Writes ``OUT/sites.<LABELS joined by .vs.>[.matched].json``."""
    win = pl.read_csv(windows_csv or out / "windows.csv")
    lab, ids = labels_of(labels, win)
    iso, seqs = isoforms_of(labels, win), seqs_of(name, win)
    dec, first = {}, None
    for m in models:
        sp = np.load(out / f"{m}.splice.npy")
        assert sp.shape == (win.height, WIN, 4), f"{m}: {sp.shape}"
        if first is None:
            first = sp
        elif match_first:
            sp = match_scale(sp, first)
        dec[m] = site_exons(sp, seqs)
    res = dict(genome=name, windows=win.height, models=models, n_boot=n_boot, seed=seed, annotations={},
               scale="the first model's, by rank" if match_first else "each model's own")
    for t, y in lab.items():
        truth = {"runs": {st: runs(y[..., ids.index(f"cds_{st}")]) for st in ("plus", "minus")}}
        if t in iso:
            truth["isoforms"] = iso[t]
        per = {}
        for d in ("framed", "hmm"):
            for kind, tr in truth.items():
                inside = (lambda es: {e for e in es if e[1] > 0 and e[2] < WIN}) if kind == "isoforms" else (lambda es: es)
                per[f"{d}_{kind}"] = boot_windows({m: exon_counts({st: inside(dec[m][d][st]) for st in tr}, tr, win.height)
                                                   for m in models}, n_boot, seed)
        res["annotations"][t] = per
        for key, v in per.items():
            typer.echo(f"{t} {key}: " + "; ".join(
                f"{m} F1 {r['f1']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] (P {'-' if r['precision'] is None else format(r['precision'], '.3f')}, R {r['recall']:.3f})"
                + "".join(f", minus {k[6:]} {x['diff']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]"
                          for k, x in r.items() if k.startswith("minus_")) for m, r in v.items()))
    (out / ("sites." + ".vs.".join(models) + (".matched" if match_first else "") + ".json")).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    app()
