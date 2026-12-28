"""A decoder over gene states that is trained with the gene heads: a linear-chain conditional random field per
strand, with a loss on the whole path (``genome-train --xhead-crf``; scored by ``genes_eval.py`` as the exons "crf").

The fixed decoder (``genes_eval.hmm_exons``) runs after training with weights set by hand, so nothing in training
sees a whole exon. Here the same grammar has learned scores, and the loss is the negative log-likelihood of the
annotated path among all paths, so an exon called where none is annotated costs along its whole length.

**States** (7 per strand, read 5' to 3' along the strand; the minus strand is the reverse-complement view, as the
fixed decoder treats it): ``intergenic`` (everything that is not a coding base or an intron between coding bases:
between genes, UTR exons and their introns, non-coding genes); ``exon0-2``, a coding base at place 0, 1 or 2 of its
codon (the stop codon included, as in the labels); ``intron0-2``, an intron that the coding base at place 0, 1 or 2
follows, so the place is kept across the intron.

**Moves** (15; no other is possible, :data:`EDGES`): intergenic stays; intergenic to exon0 (a start); exon0 to
exon1 to exon2 to exon0 (the codon); exon2 to intergenic (a stop); exon k to intron k+1 (a donor: the intron's
first base); intron k stays; intron k to exon k (an acceptor: the intron's last base is the one before). A path may
begin and end in any state, since windows cut genes; beginning or ending inside an exon or an intron has a learned
score (without it a path would rather begin in an exon at the window's edge than pay for a start). So a gene that begins and ends inside the window has a coding
length that is a multiple of 3, and no exon begins or ends except at a start, a stop, a donor or an acceptor.

**Scores**, all learned: a state's score at a base is a linear map of the heads' logits of that strand there (the
gene-structure channels and the frame channels, clipped to +-``clip`` and divided by it); a move into or out of
coding has its own score, plus for a donor or an acceptor the splice head's logit at the site (clipped and divided
alike) times a learned weight, plus, where the sequence is given, a learned score for a move against the sequence
(a donor without GT or GC, an acceptor without AG, a start without ATG, a stop without a stop codon, a codon
boundary crossed right after a stop codon). These are scores, not bans:
annotations hold non-canonical sites and incomplete coding sequences, and a ban would make their paths impossible.
A codon split by an intron is not checked (as in the fixed decoder).

**What is fixed, and why.** Only the difference between the states' scores at a base matters, so intergenic scores
0 and the exon and intron states carry the maps; and a state's own bias already says what staying in it costs, so
the moves that stay (intergenic, the codon's three, an intron's) score 0. Neither takes anything from the model.
A weight that acts at every base of a long stretch moves a path's score by the stretch's length times its step, so
the exon states' maps are stored 8 times, and the intron states' 32 times, the score they give per base
(:data:`EXON_UNIT`, :data:`INTRON_UNIT`): one learning rate then moves a typical exon's and a typical intron's
score about as much as it moves a splice site's. Fitted on oracle outputs of real labels without this (every
state its own map, per base), the loss rose and exact exons fell from 0.75 to 0.47 at rate 0.004.

**Left out**: UTRs, non-coding genes and their exons (all intergenic here), alternative isoforms (the labels pool
them: a base coding in two frames allows both, and a stretch the grammar cannot follow is left unknown,
:func:`state_labels`), overlapping genes on one strand, and any length model beyond the geometric one.

**Cost**: the forward and backward passes and the best path are computed without a step per base. The chain is cut
into blocks of about sqrt(T) bases; the blocks' transfer matrices are built side by side (one step per place in a
block), the block boundaries are joined (one step per block), and the positions inside are filled in side by side
again. Memory is O(T x states); nothing is kept for backpropagation, since the gradient of a log partition function
is the expected counts, which the two passes give (:meth:`GeneCRF.nll`).
"""
from __future__ import annotations

import bisect
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

STATES = ("intergenic", "exon0", "exon1", "exon2", "intron0", "intron1", "intron2")
S = len(STATES)
STRANDS = ("plus", "minus")
#: (from, to, kind): every possible move
EDGES = ([(0, 0, "outside"), (0, 1, "start"), (1, 2, "codon"), (2, 3, "codon"), (3, 1, "wrap"), (3, 0, "stop")]
         + [(1 + k, 4 + (k + 1) % 3, "donor") for k in range(3)]
         + [(4 + k, 4 + k, "intron") for k in range(3)]
         + [(4 + k, 1 + k, "acceptor") for k in range(3)])
E = len(EDGES)
NEG = -1.0e9          # what a state the labels exclude costs: more than any path's score can differ by
#: a learned move's score before training: the geometric rates of the fixed decoder (exons of 200 bases, introns of
#: 4,500, 10,000 bases between genes). The moves that stay in a state are not listed: they score 0, always
TRANS_INIT = dict(start=math.log(1e-4), stop=math.log(1 / 200), donor=math.log(1 / 200), acceptor=math.log(1 / 4500))
LEARNED = [k for k, e in enumerate(EDGES) if e[2] in TRANS_INIT]      # the moves with a score of their own
EXON_UNIT, INTRON_UNIT = 8.0, 32.0    # a stored weight of an exon or intron state is this many times its score per base
MOTIFS = ("donor without GT or GC", "acceptor without AG", "start without ATG", "stop without a stop codon",
          "codon boundary after a stop codon")


class _Tables:
    """The grammar as index tables on one device: per state its incoming and outgoing moves, padded with move ``E``
    (a column of -inf the scans add)."""

    def __init__(self, device) -> None:
        src, dst = [e[0] for e in EDGES], [e[1] for e in EDGES]
        d_in = max(dst.count(s) for s in range(S))
        d_out = max(src.count(s) for s in range(S))
        pred = [[k for k, e in enumerate(EDGES) if e[1] == s] for s in range(S)]
        succ = [[k for k, e in enumerate(EDGES) if e[0] == s] for s in range(S)]
        t = lambda rows: torch.tensor(rows, dtype=torch.long, device=device)
        self.src, self.dst = t(src), t(dst)
        self.pred = t([p + [E] * (d_in - len(p)) for p in pred])             # [S, d_in] moves into a state
        self.succ = t([p + [E] * (d_out - len(p)) for p in succ])            # [S, d_out] moves out of it
        self.psrc = t(src + [0])[self.pred]                                  # where each of those comes from
        self.sdst = t(dst + [0])[self.succ]                                  # and goes to
        edge_of = torch.full((S, S), -1, dtype=torch.long)
        for k, (a, b, _) in enumerate(EDGES):
            edge_of[a, b] = k
        self.edge_of = edge_of.to(device)
        self.to_state = F.one_hot(self.dst, S).float()                       # [E, S]


_TABLES: dict = {}


def tables(device) -> _Tables:
    key = str(device)
    if key not in _TABLES:
        _TABLES[key] = _Tables(device)
    return _TABLES[key]


def _blocked(em: torch.Tensor, tr: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The chain's steps in blocks: ``wp`` ``[N, blocks, K, E + 1]``, a move's score into each position (its own
    plus the state's it enters; the last column -inf), and ``valid`` ``[blocks, K]`` (the last block is padded)."""
    n, t, _ = em.shape
    tb = tables(em.device)
    u = t - 1
    k = int(block) if block else max(1, int(round(math.sqrt(u))))
    nb = -(-u // k)
    w = tr[:, 1:] + em[:, 1:][..., tb.dst]
    w = F.pad(w, (0, 0, 0, nb * k - u))
    w = torch.cat([w, w.new_full((n, nb * k, 1), float("-inf"))], -1)
    valid = (torch.arange(nb * k, device=em.device) < u).view(nb, k)
    return w.view(n, nb, k, E + 1), valid


def _products(wp: torch.Tensor, valid: torch.Tensor, hard: bool) -> torch.Tensor:
    """``[N, blocks, S, S]``: each block's transfer matrix (from the state before it to the state at its end; sum
    over paths in log space, or the best path with ``hard``), each less its largest entry."""
    n, nb, k, _ = wp.shape
    tb = tables(wp.device)
    x = wp.new_full((S, S), float("-inf"))
    x.fill_diagonal_(0.0)
    x = x.expand(n, nb, S, S)
    for i in range(k):
        cand = x[..., tb.psrc] + wp[:, :, i][..., tb.pred].unsqueeze(2)     # [N, blocks, S, S, d_in]
        new = cand.amax(-1) if hard else torch.logsumexp(cand, -1)
        new = new - new.amax((-1, -2), keepdim=True)
        x = torch.where(valid[:, i].view(1, nb, 1, 1), new, x)
    return x


def _norm(a: torch.Tensor, hard: bool) -> torch.Tensor:
    return a.amax(-1, keepdim=True) if hard else torch.logsumexp(a, -1, keepdim=True)


def _boundaries(first: torch.Tensor, p: torch.Tensor, hard: bool, back: bool = False) -> torch.Tensor:
    """``[N, blocks + 1, S]``: the forward scores at every block boundary from ``first`` at the chain's first
    position (``back``: the backward scores, from ``first`` at its last), each normalised."""
    out = [first]
    order = range(p.shape[1] - 1, -1, -1) if back else range(p.shape[1])
    for b in order:
        c = (p[:, b] + out[-1][:, None, :]) if back else (out[-1][:, :, None] + p[:, b])
        a = c.amax(2 if back else 1) if hard else torch.logsumexp(c, 2 if back else 1)
        out.append(a - _norm(a, hard))
    return torch.stack(out[::-1] if back else out, 1)


def forward_backward(em: torch.Tensor, tr: torch.Tensor, block: int = 0
                     ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The log partition function of each chain and the expected counts under it, without gradients.

    ``em`` ``[N, T, S]`` a state's score at each position, ``tr`` ``[N, T, E]`` a move's score into each position
    (``tr[:, 0]`` is not read). A path scores the sum of its states' and its moves' scores; it may begin and end
    in any state. Returns ``logZ`` ``[N]`` (float64), the probability of each state at the first position
    ``[N, S]``, and of each move into each position ``[N, T, E]`` (zeros at position 0). ``block``: positions per
    block (0: about sqrt(T))."""
    with torch.no_grad():
        em, tr = em.float(), tr.float()
        n, t, _ = em.shape
        tb = tables(em.device)
        s0 = torch.logsumexp(em[:, 0], -1, keepdim=True)
        a0 = em[:, 0] - s0
        log_z = s0[:, 0].double()
        if t == 1:
            return log_z, a0.exp(), em.new_zeros(n, 1, E)
        wp, valid = _blocked(em, tr, block)
        nb, k = valid.shape
        p = _products(wp, valid, hard=False)
        a = _boundaries(a0, p, hard=False)[:, :-1]                           # [N, blocks, S] before each block
        b_all = _boundaries(em.new_zeros(n, S), p, hard=False, back=True)
        b = b_all[:, 1:]                                                     # after each block
        del p
        alpha = em.new_empty(n, nb, k, S)                                    # before each step
        beta = em.new_empty(n, nb, k, S)                                     # after each step
        for i in range(k):
            alpha[:, :, i] = a
            new = torch.logsumexp(a[..., tb.psrc] + wp[:, :, i][..., tb.pred], -1)
            s = torch.logsumexp(new, -1, keepdim=True)
            ok = valid[:, i].view(1, nb, 1)
            a = torch.where(ok, new - s, a)
            log_z = log_z + torch.where(ok, s, torch.zeros_like(s)).double().sum((1, 2))
        for i in range(k - 1, -1, -1):
            beta[:, :, i] = b
            new = torch.logsumexp(wp[:, :, i][..., tb.succ] + b[..., tb.sdst], -1)
            new = new - torch.logsumexp(new, -1, keepdim=True)
            b = torch.where(valid[:, i].view(1, nb, 1), new, b)
        m = torch.softmax(alpha[..., tb.src] + wp[..., :E] + beta[..., tb.dst], -1).view(n, nb * k, E)[:, :t - 1]
        m0 = torch.softmax(a0 + b_all[:, 0], -1)
        return log_z, m0, torch.cat([em.new_zeros(n, 1, E), m], 1)


def viterbi(em: torch.Tensor, tr: torch.Tensor, block: int = 0) -> torch.Tensor:
    """``[N, T]`` the best path of each chain (``em``, ``tr`` as :func:`forward_backward`)."""
    with torch.no_grad():
        em, tr = em.float(), tr.float()
        n, t, _ = em.shape
        tb = tables(em.device)
        v0 = em[:, 0] - em[:, 0].amax(-1, keepdim=True)
        if t == 1:
            return v0.argmax(-1, keepdim=True)
        wp, valid = _blocked(em, tr, block)
        nb, k = valid.shape
        p = _products(wp, valid, hard=True)
        bound = _boundaries(v0, p, hard=True)
        del p
        v = bound[:, :-1]
        same = torch.arange(S, device=em.device).expand(n, nb, S)
        back = torch.empty(n, nb, k, S, dtype=torch.uint8, device=em.device)     # the state before, per state after
        for i in range(k):
            best, arg = (v[..., tb.psrc] + wp[:, :, i][..., tb.pred]).max(-1)
            ok = valid[:, i].view(1, nb, 1)
            came = tb.psrc.expand(n, nb, S, -1).gather(-1, arg.unsqueeze(-1)).squeeze(-1)
            back[:, :, i] = torch.where(ok, came, same)
            v = torch.where(ok, best - best.amax(-1, keepdim=True), v)
        whole = same                                                         # a block's last state -> its first
        for i in range(k - 1, -1, -1):
            whole = back[:, :, i].long().gather(-1, whole)
        ends = [bound[:, -1].argmax(-1)]                                     # the state at each boundary, from the end
        for b in range(nb - 1, -1, -1):
            ends.append(whole[:, b].gather(-1, ends[-1].unsqueeze(-1)).squeeze(-1))
        ends = torch.stack(ends[::-1], 1)                                    # [N, blocks + 1]
        cur = ends[:, 1:]
        path = torch.empty(n, nb, k, dtype=torch.long, device=em.device)     # the state after each step
        for i in range(k - 1, -1, -1):
            path[:, :, i] = cur
            cur = back[:, :, i].long().gather(-1, cur.unsqueeze(-1)).squeeze(-1)
        return torch.cat([ends[:, :1], path.view(n, nb * k)[:, :t - 1]], 1)


def path_score(em: torch.Tensor, tr: torch.Tensor, path: torch.Tensor) -> torch.Tensor:
    """``[N]`` the score of ``path`` ``[N, T]``; -inf for a path with a move the grammar does not have."""
    tb = tables(em.device)
    path = path.long()
    score = em.gather(-1, path.unsqueeze(-1)).squeeze(-1).sum(1)
    if path.shape[1] > 1:
        edge = tb.edge_of[path[:, :-1], path[:, 1:]]
        move = tr[:, 1:].gather(-1, edge.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        score = score + move.sum(1)
        score = torch.where((edge < 0).any(1), torch.full_like(score, float("-inf")), score)
    return score


def upsample(x: torch.Tensor, bin: int) -> torch.Tensor:
    """``[B, T / bin, C]`` logits of a head at bins of ``bin`` bases -> ``[B, T, C]``: each bin's value at each of
    its bases, so the chain runs at single bases beside the per-base splice logits."""
    return x if bin == 1 else x.repeat_interleave(bin, dim=1)


def kinds_of(ids: list[str]) -> tuple[list[str], bool]:
    """From channel names (``cds_plus``, ``frame0_minus``, ``donor_plus``, ...): the kinds that have both strands
    and feed the states' scores, in order, and whether both splice sites are among the channels. A channel that only
    one further genome of a head has (``<genome>:<id>``, ``xheads.SpeciesStores``) is not read."""
    have = set(ids)
    both = [i[:-5] for i in ids if i.endswith("_plus") and i[:-5] + "_minus" in have and ":" not in i]
    sites = "donor" in both and "acceptor" in both
    kinds = [k for k in both if k not in ("donor", "acceptor")]
    if "cds" not in kinds or "intron" not in kinds:
        raise ValueError(f"a gene decoder needs the channels cds and intron of both strands, got {ids}")
    return kinds, sites


class GeneCRF(nn.Module):
    """The trained decoder (module docstring). ``kinds``: the channels its states' scores read, without the strand
    (``cds``, ``intron``, ``frame0``, ...); ``sites``: donor and acceptor moves also read the splice logits;
    ``motifs``: moves against the sequence get their own learned scores when the sequence is given; ``clip``: the
    logits are cut to +-clip and divided by it before they are read (a feature lies in [-1, 1]).

    Weights: ``weight`` ``[6, kinds]`` and ``bias`` ``[6]``, the maps of exon0-2 and intron0-2 (intergenic scores
    0), stored :data:`EXON_UNIT` and :data:`INTRON_UNIT` times the score per base; ``trans`` ``[8]``, the scores of
    the moves :data:`LEARNED`; ``ends`` ``[2]``, what a path pays to begin or to end inside an exon or inside an
    intron (in intergenic: 0), since a window cuts genes; ``site`` ``[2]``, ``motif`` ``[5]``.

    As built it weighs the tracks lightly against the sites, as the fixed decoder's best setting does (a coding or
    intron logit at the clip moves a base's score by 0.1 against intergenic, a splice logit at the clip a move's by
    16): neighbouring bases' calls are not independent evidence. Training sets the weights from there."""

    def __init__(self, kinds: list[str], sites: bool = True, motifs: bool = True, clip: float = 8.0) -> None:
        super().__init__()
        self.kinds, self.sites, self.motifs, self.clip = list(kinds), bool(sites), bool(motifs), float(clip)
        # the exon and intron states' linear maps; set, not drawn, so that a model built with a decoder draws
        # every other weight as the same model without one. It starts reading the heads as the fixed decoder does
        weight = torch.zeros(S - 1, len(self.kinds))
        for c, k in enumerate(self.kinds):
            if k == "cds":
                weight[0:3, c] = 0.1 * EXON_UNIT
            elif k == "intron":
                weight[3:6, c] = 0.1 * INTRON_UNIT
            elif k in ("frame0", "frame1", "frame2"):
                weight[int(k[-1]), c] = 0.02 * EXON_UNIT
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.zeros(S - 1))
        self.trans = nn.Parameter(torch.tensor([TRANS_INIT[EDGES[k][2]] for k in LEARNED]))
        # what a path pays to begin or to end inside an exon, inside an intron (a window cuts few exons, some introns)
        self.ends = nn.Parameter(torch.tensor([math.log(0.01), math.log(0.2)]))
        self.register_buffer("unit", torch.tensor([1 / EXON_UNIT] * 3 + [1 / INTRON_UNIT] * 3), persistent=False)
        self.register_buffer("learned", torch.tensor(LEARNED), persistent=False)
        self.site = nn.Parameter(torch.full((2,), 16.0)) if self.sites else None  # donor, acceptor
        self.motif = nn.Parameter(torch.full((len(MOTIFS),), -6.0)) if self.motifs else None

    @classmethod
    def from_ids(cls, ids: list[str], motifs: bool = True) -> "GeneCRF":
        kinds, sites = kinds_of(ids)
        return cls(kinds, sites, motifs)

    def chains(self, logits: torch.Tensor, ids: list[str], seq: torch.Tensor | None = None) -> tuple:
        """The heads' outputs as chains: ``logits`` ``[B, T, C]`` in forward coordinates with channel names
        ``ids``, ``seq`` ``[B, T]`` base codes (A C G T = 0..3, anything else unknown) -> ``(x [2B, T, kinds],
        donor [2B, T], acceptor [2B, T], seq [2B, T])``: rows ``:B`` the plus strand, rows ``B:`` the minus strand
        read from its own 5' end (positions reversed, its own channels, the bases complemented)."""
        at = {i: k for k, i in enumerate(ids)}
        need = [f"{k}_{st}" for st in STRANDS for k in self.kinds + (["donor", "acceptor"] if self.sites else [])]
        if any(i not in at for i in need):
            raise ValueError(f"the decoder reads {need}; missing {[i for i in need if i not in at]}")
        turn = lambda a, st: a if st == "plus" else a.flip(1)
        logits = logits.to(self.trans.dtype)
        x = torch.cat([turn(logits[..., [at[f"{k}_{st}"] for k in self.kinds]], st) for st in STRANDS])
        don = acc = sq = None
        if self.sites:
            don = torch.cat([turn(logits[..., at[f"donor_{st}"]], st) for st in STRANDS])
            acc = torch.cat([turn(logits[..., at[f"acceptor_{st}"]], st) for st in STRANDS])
        if seq is not None and self.motifs:
            seq = seq.long()
            sq = torch.cat([seq, torch.where(seq < 4, 3 - seq, seq).flip(1)])
        return x, don, acc, sq

    def potentials(self, x: torch.Tensor, don: torch.Tensor | None = None, acc: torch.Tensor | None = None,
                   seq: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``(em [N, T, S], tr [N, T, E])`` of chains read 5' to 3': the states' scores and the moves' scores into
        each position (:func:`forward_backward`)."""
        n, t, _ = x.shape
        em = F.linear(x.to(self.trans.dtype).clamp(-self.clip, self.clip) / self.clip, self.weight, self.bias)
        em = F.pad(em * self.unit.to(em.dtype), (1, 0))                      # intergenic: 0
        cut = em.new_zeros(t)                                                # the chain's two ends
        cut[0] += 1
        cut[-1] += 1
        em = em + cut[None, :, None] * F.pad(self.ends.repeat_interleave(3), (1, 0))[None, None, :]
        add = [None] * E

        def prev(a: torch.Tensor, by: int) -> torch.Tensor:                  # a[t - by], zeros before the start
            out = torch.zeros_like(a)
            if by < t:
                out[:, by:] = a[:, :t - by]
            return out

        def nxt(a: torch.Tensor, by: int) -> torch.Tensor:                   # a[t + by], zeros past the end
            out = torch.zeros_like(a)
            if by < t:
                out[:, :t - by] = a[:, by:]
            return out

        if self.sites and don is not None and acc is not None:
            cut = lambda v: v.to(em.dtype).clamp(-self.clip, self.clip) / self.clip
            d = self.site[0] * cut(don)                  # the donor is the intron's first base: where the move lands
            a = self.site[1] * prev(cut(acc), 1)         # the acceptor its last: the base before
            for k in range(3):
                add[6 + k], add[12 + k] = d, a
        if self.motifs and seq is not None:
            known = (seq >= 0) & (seq < 4)
            is_ = lambda code: (seq == code)
            two_next = known & nxt(known, 1)
            gt = is_(2) & (nxt(is_(3), 1) | nxt(is_(1), 1))
            two_prev = prev(known, 2) & prev(known, 1)
            ag = prev(is_(0), 2) & prev(is_(2), 1)
            three_next = two_next & nxt(known, 2)
            atg = is_(0) & nxt(is_(3), 1) & nxt(is_(2), 2)
            three_prev = two_prev & prev(known, 3)
            t_, a_, g_ = prev(is_(3), 3), is_(0), is_(2)
            stop = t_ & ((prev(a_, 2) & (prev(a_, 1) | prev(g_, 1))) | (prev(g_, 2) & prev(a_, 1)))   # TAA TAG TGA
            flags = [two_next & ~gt, two_prev & ~ag, three_next & ~atg, three_prev & ~stop, three_prev & stop]
            terms = [self.motif[k] * f.to(em.dtype) for k, f in enumerate(flags)]
            for k in range(3):
                add[6 + k] = terms[0] if add[6 + k] is None else add[6 + k] + terms[0]
                add[12 + k] = terms[1] if add[12 + k] is None else add[12 + k] + terms[1]
            add[1], add[5], add[4] = terms[2], terms[3], terms[4]
        zero = em.new_zeros(n, t)
        own = self.trans.new_zeros(E).index_copy(0, self.learned, self.trans)       # the moves that stay: 0
        tr = torch.stack([own[e] + (zero if add[e] is None else add[e]) for e in range(E)], -1)
        return em, tr

    def scores(self, logits: torch.Tensor, ids: list[str], seq: torch.Tensor | None = None
               ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.potentials(*self.chains(logits, ids, seq))

    def nll(self, logits: torch.Tensor, ids: list[str], allowed: torch.Tensor, seq: torch.Tensor | None = None,
            block: int = 0, drop_impossible: bool = False) -> tuple[torch.Tensor, dict]:
        """The loss on the whole path: per chain, the log of the summed weight of every path less that of the paths
        the labels allow, summed over the chains and divided by the number of bases the labels say anything about.

        ``logits`` ``[B, T, C]`` with channel names ``ids`` and ``seq`` ``[B, T]`` as :meth:`chains`; ``allowed``
        ``[B, 2, T, S]`` bool, the states the labels allow at each base of each strand, read 5' to 3' on that
        strand (:func:`state_labels`). A base that allows every state is unknown: it constrains nothing and is
        summed over, and a window without a known base costs 0. Labels no path can follow give ``inf``, or with
        ``drop_impossible`` that chain is left out. Returns the loss and ``dict(bases=, impossible=, log_z=)``.

        The gradient is exact and costs no stored activations: d logZ / d score is the probability of the state or
        move, which the forward and backward passes give, so the loss is put together as the measured value plus a
        term linear in the scores with those probabilities as constants."""
        em, tr = self.scores(logits, ids, seq)
        n = em.shape[0]
        allow = torch.as_tensor(allowed, dtype=torch.bool).transpose(0, 1).reshape(n, em.shape[1], S).to(em.device)
        mask = torch.where(allow, 0.0, NEG).to(em.dtype)
        log_z, m0, m = forward_backward(torch.cat([em.detach(), em.detach() + mask]), torch.cat([tr.detach()] * 2),
                                        block)
        free, held = log_z[:n], log_z[n:]
        possible = held > free + NEG / 2
        info = dict(impossible=int((~possible).sum()), log_z=free.detach())
        known = (~allow.all(-1)).sum(1) * possible
        info["bases"] = int(known.sum())
        if not bool(possible.all()) and not drop_impossible:
            return em.sum() * 0.0 + float("inf"), info
        tb = tables(em.device)
        d_move = m[:n] - m[n:]
        d_state = d_move @ tb.to_state
        d_state[:, 0] = m0[:n] - m0[n:]
        linear = (d_move * tr).sum((1, 2)) + (d_state * em).sum((1, 2))
        per = (free - held).to(linear.dtype) + linear - linear.detach()
        return (per * possible).sum() / known.sum().clamp_min(1), info

    def decode(self, logits: torch.Tensor, ids: list[str], seq: torch.Tensor | None = None, block: int = 0
               ) -> torch.Tensor:
        """``[B, 2, T]`` the best path of each strand, read 5' to 3' on that strand."""
        with torch.no_grad():
            em, tr = self.scores(logits, ids, seq)
            path = viterbi(em, tr, block)
        return path.view(2, logits.shape[0], -1).transpose(0, 1)

    def exons(self, logits, ids: list[str], seqs=None, rows: int = 4, device=None) -> dict:
        """Coding exons of the best paths, in the form ``genes_eval.py`` scores: ``{"plus": {(window, start, end)},
        "minus": ...}``, window coordinates, end exclusive, the stop codon included. ``logits`` ``[W, T, C]``
        (array or tensor), or a list of such arrays whose channels follow one another in ``ids`` (the saved outputs
        of several heads); ``seqs`` the windows' base codes; ``rows`` windows are decoded at a time."""
        out = {st: set() for st in STRANDS}
        dev = device or self.trans.device
        parts = list(logits) if isinstance(logits, (list, tuple)) else [logits]
        for a in range(0, len(parts[0]), rows):
            lg = torch.cat([torch.as_tensor(np.asarray(p[a:a + rows], dtype=np.float32)) for p in parts], -1).to(dev)
            sq = None if seqs is None else torch.as_tensor(np.stack([np.asarray(q) for q in seqs[a:a + rows]]),
                                                           dtype=torch.long, device=dev)
            path = self.decode(lg, ids, sq).cpu().numpy()
            for k, st in enumerate(STRANDS):
                out[st] |= {(a + w, x, y) for w, x, y in exons_of(path[:, k], st)}
        return out


def save_decoder(path, crf: "GeneCRF", ids: list[str], **record) -> None:
    """A trained decoder as a file of its own (``genes_eval.py``: next to the saved logits, so the exons can be
    decoded again without the checkpoint): the channel names it was built from, its weights and ``record``."""
    import os
    from pathlib import Path
    path = Path(path)
    part = path.with_name(f"{path.name}.part.{os.getpid()}")
    torch.save(dict(ids=list(ids), motifs=crf.motifs, state={k: v.detach().cpu() for k, v in crf.state_dict().items()},
                    **record), part)
    part.replace(path)


def load_decoder(path) -> tuple["GeneCRF", dict]:
    """The decoder :func:`save_decoder` wrote, and the whole record."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    crf = GeneCRF.from_ids(saved["ids"], saved["motifs"])
    crf.load_state_dict(saved["state"])
    return crf.eval(), saved


def exons_of(path: np.ndarray, strand: str) -> set:
    """``{(row, start, end)}`` of the coding runs of ``path`` ``[W, T]`` (read 5' to 3' on ``strand``), in forward
    coordinates, end exclusive."""
    code = (path >= 1) & (path <= 3)
    t = path.shape[1]
    out = set()
    for w in range(code.shape[0]):
        d = np.diff(np.concatenate([[0], code[w].astype(np.int8), [0]]))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            out.add((w, int(a), int(b)) if strand == "plus" else (w, t - int(b), t - int(a)))
    return out


ALL = (1 << S) - 1
_OUT, _EXONS, _INTRONS = 1, 0b0001110, 0b1110000
_NEXT = [0] * (ALL + 1)                # the states that may follow any state of a set (sets as bit masks)
for _r in range(ALL + 1):
    for _a, _b, _ in EDGES:
        if _r >> _a & 1:
            _NEXT[_r] |= 1 << _b


def _follow(bits: np.ndarray) -> int:
    """Makes the allowed sets ``bits`` ``[T]`` (uint8 masks, read 5' to 3') ones that some path can follow, in
    place, and returns the number of bases made unknown (every state allowed). Where no state allowed at a base can
    follow a state reachable at the base before, the labels around it are not one transcript's (pooled isoforms in
    two frames, a coding sequence cut at one end): the whole exon there is made unknown (the run of coding bases
    the base is in, else the one that ends just before it), so no exon end is claimed that the annotation does not
    have; without such an exon, that base alone."""
    a = bits.tolist()
    size = len(a)
    exon = ((bits & np.uint8(ALL & ~_EXONS)) == 0).tolist()
    d = np.diff(np.concatenate([[0], np.asarray(exon, dtype=np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()
    run_at = {s: k for k, s in enumerate(starts)}
    before = {0: ALL} if exon[0] else {}       # the states reachable just before each exon
    change = (np.flatnonzero(bits[1:] != bits[:-1]) + 1).tolist() + [size]
    r, t, p, undone = a[0], 1, 0, 0
    opened: set = set()
    while t < size:
        if t in run_at:
            before[run_at[t]] = r
        n = _NEXT[r] & a[t]
        if not n:
            k = (bisect.bisect_right(starts, t) - 1 if exon[t] else
                 bisect.bisect_right(starts, t - 1) - 1 if exon[t - 1] else -1)
            if k >= 0 and k not in opened:
                opened.add(k)
                s, e = starts[k], ends[k]
                a[s:e] = [ALL] * (e - s)
                undone += e - s
                r = before[k]
                for _ in range(s, e):
                    if _NEXT[r] == r:
                        break
                    r = _NEXT[r]
                t = e
                continue
            a[t], r, t, undone = ALL, _NEXT[r], t + 1, undone + 1
            continue
        if n == r:                             # nothing changes until the labels do
            while change[p] <= t:
                p += 1
            t = change[p]
            continue
        r, t = n, t + 1
    if undone:
        bits[:] = np.asarray(a, dtype=bits.dtype)
    return undone


def state_labels(want, ids: list[str], ok=None, keep=None) -> tuple[np.ndarray, dict]:
    """The label stores' channels of a window as the states a path may take.

    ``want`` ``[B, T, C]`` 0/1 labels in forward coordinates with channel names ``ids`` (the gene-structure
    store's ``cds_*`` and ``intron_*``, and where present the frame store's ``frame0-2_*``; other channels are not
    read); ``ok`` ``[B, T]`` the supervised bases (None: all); ``keep`` ``[B, T, C]`` False where a store marks a
    value unknown (None: all known). Returns ``allowed`` ``[B, 2, T, S]`` bool (strand plus, then minus; each read
    5' to 3' on its strand, as :meth:`GeneCRF.nll` takes it) and counts.

    Per base of a strand: not supervised, or an unknown cds or intron value: every state (the base is summed
    over). A cds base: the exon state of its frame label; of each of its frame labels where isoforms disagree; any
    exon state without a frame store or where a frame value is unknown (a row whose genome has no frame channels).
    An intron base that is not cds: an intron state when the run of such bases lies between two cds bases;
    intergenic when a known base that is neither bounds it (a UTR intron, a non-coding gene's); either when the
    window or an unknown base cuts it. Anything else: intergenic. Then :func:`_follow` makes unknown what no path
    can follow.

    Pooled isoforms can make such a run look like an intron between two coding exons when it is not one transcript's:
    an isoform that reads past another's donor to a stop codon leaves, after its stop, bases that are its 3' UTR and
    the other's intron, so the run begins right after a stop codon (measured on human GENCODE basic: 8.8 % of the
    donors the labels claimed, none with a donor label); and an isoform whose coding sequence begins inside
    another's intron leaves a run that ends on its 5' UTR, right before a start codon. Where the labels carry
    ``utr3_*`` and ``utr5_*``, a run whose first base is 3' UTR or whose last base is 5' UTR is therefore
    intergenic (no donor or acceptor is claimed there), and the coding exon on its other side, which the path
    could then only enter by a start or leave by a stop that the annotation does not have, is made unknown
    (counted in ``utr_runs``). Without those channels the run stays an intron, as before."""
    want = np.asarray(want.cpu() if isinstance(want, torch.Tensor) else want)
    b, t, _ = want.shape
    at = {i: k for k, i in enumerate(ids)}
    ok = np.ones((b, t), bool) if ok is None else np.asarray(ok.cpu() if isinstance(ok, torch.Tensor) else ok) > 0
    keep = None if keep is None else np.asarray(keep.cpu() if isinstance(keep, torch.Tensor) else keep).astype(bool)
    framed = all(f"frame{k}_{st}" in at for st in STRANDS for k in range(3))
    out = np.empty((b, 2, t, S), dtype=bool)
    undone = utr_runs = 0
    for s, st in enumerate(STRANDS):
        cols = [at[f"cds_{st}"], at[f"intron_{st}"]] + ([at[f"frame{k}_{st}"] for k in range(3)] if framed else [])
        y = want[..., cols] > 0
        known = ok if keep is None else ok & keep[..., cols[:2]].all(-1)
        placed = None if keep is None or not framed else keep[..., cols[2:]].all(-1)     # the frame values are known
        if st == "minus":
            y, known = y[:, ::-1], known[:, ::-1]
            placed = None if placed is None else placed[:, ::-1]
        cds, intron = y[..., 0], y[..., 1] & ~y[..., 0]
        utr = [None, None]                         # 3' UTR and 5' UTR of this strand, where the labels have them
        for k, name in enumerate((f"utr3_{st}", f"utr5_{st}")):
            if name in at:
                utr[k] = want[..., at[name]] > 0
                if keep is not None:
                    utr[k] = utr[k] & keep[..., at[name]]
                if st == "minus":
                    utr[k] = utr[k][:, ::-1]
        bits = np.full((b, t), _OUT, dtype=np.uint8)
        if framed:
            fb = sum(y[..., 2 + k].astype(np.uint8) << (1 + k) for k in range(3))
            if placed is not None:
                fb = np.where(placed, fb, 0).astype(np.uint8)
            bits[cds] = np.where(fb[cds] > 0, fb[cds], _EXONS)
        else:
            bits[cds] = _EXONS
        for r in range(b):
            run = intron[r] & known[r]
            d = np.diff(np.concatenate([[0], run.astype(np.int8), [0]]))
            for a, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                ends = []
                for q in (a - 1, e):               # the base on each side: coding, cut (edge or unknown), or other
                    cut = q < 0 or q >= t or not known[r, q]
                    ends.append("cut" if cut else "cds" if cds[r, q] else "other")
                bits[r, a:e] = (_INTRONS if ends == ["cds", "cds"] else _OUT if "other" in ends
                                else _OUT | _INTRONS)
                after_stop = utr[0] is not None and ends[0] == "cds" and bool(utr[0][r, a])
                before_start = utr[1] is not None and ends[1] == "cds" and bool(utr[1][r, e - 1])
                if after_stop or before_start:     # another isoform's UTR: no intron of one transcript
                    bits[r, a:e] = _OUT
                    utr_runs += 1
                    if after_stop and ends[1] == "cds":        # the exon after it: unknown
                        q = e
                        while q < t and cds[r, q] and known[r, q]:
                            q += 1
                        bits[r, e:q] = ALL
                        undone += q - e
                    if before_start and ends[0] == "cds":      # the exon before it: unknown
                        q = a
                        while q > 0 and cds[r, q - 1] and known[r, q - 1]:
                            q -= 1
                        bits[r, q:a] = ALL
                        undone += a - q
            bits[r, ~known[r]] = ALL
            undone += _follow(bits[r])
        out[:, s] = (bits[..., None] >> np.arange(S, dtype=np.uint8)) & 1 > 0
    return out, dict(undone=undone, known=int((~out.all(-1)).sum()), utr_runs=utr_runs)


def path_labels(path) -> np.ndarray:
    """``allowed`` for a fully known path ``[B, 2, T]`` (or ``[N, T]``): exactly its state at each base."""
    path = np.asarray(path.cpu() if isinstance(path, torch.Tensor) else path)
    return path[..., None] == np.arange(S)


def attach(xheads: nn.ModuleDict, specs: list) -> None:
    """The decoders of a model's ``xhead_crfs`` config, each ``[head, [source heads], [channel names], motifs]``:
    a :class:`GeneCRF` as the part ``crf`` of its head (keys ``xheads.HEAD.crf.*``), so it is saved, loaded and
    given a rate with that head, trained by ``--freeze-core`` like every head, and named alone by ``--train-only
    xheads.HEAD.crf``. The head's own forward does not read it. No spec: nothing is added."""
    for name, sources, ids, motifs in specs:
        if name not in xheads or any(s not in xheads for s in sources) or hasattr(xheads[name], "crf"):
            raise ValueError(f"xhead_crfs [{name}, {sources}, ...]: name heads of xheads {list(xheads)}, each "
                             f"decoder's head once")
        xheads[name].add_module("crf", GeneCRF.from_ids([str(i) for i in ids], bool(motifs)))
