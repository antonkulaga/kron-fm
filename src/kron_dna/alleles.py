"""Alleles that people carry as a masked-base target: the variant site masked in the reference window, the
alternative allele the base head is asked for (after hEVO's second stage, bioRxiv 2026.10.19.760276).

A store (``scripts/kron_dna/prep_allele_sites.py`` writes it from a population VCF) holds single-base substitutions
of one genome, sorted by their offset in the prepared genome's layout: ``offset.i64``, ``ref.u8``, ``alt.u8`` (codes
A C G T = 0..3), ``stratum.u8`` (the allele-frequency class) and ``sites.json``.

:class:`AlleleSites` draws windows: a stratum uniformly, a site of it uniformly, a window of the layout around the
site inside its contig, and up to ``per_window`` sites of that window, as evenly over the strata as the window
allows (rare alleles are most of the sites; a draw over sites would be the rarest class alone). :func:`allele_loss`
masks those sites in the reference bases and returns the cross-entropy of the alternative allele at them.

What this is not: the carrier's own haplotype. The other variants of the window stay at the reference, so linkage
between neighbouring alleles is not shown to the model.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

MASK = 5                                # genome.MASK_CHANNEL


class AlleleSites:
    def __init__(self, path: Path, contigs: pl.DataFrame, held_out: set[str], window: int, unit: int,
                 fingerprint: str | None = None) -> None:
        self.meta = json.loads((Path(path) / "sites.json").read_text())
        if fingerprint is not None and self.meta.get("layout_sha256") not in (None, fingerprint):
            raise ValueError(f"{path}: built on another layout of {self.meta.get('genome')} than this run reads")
        n = int(self.meta["sites"])
        off = np.fromfile(Path(path) / "offset.i64", dtype=np.int64)
        if len(off) != n:
            raise ValueError(f"{path}: offset.i64 holds {len(off)} sites, sites.json says {n}")
        c = contigs.sort("offset")
        self.c_off = c["offset"].to_numpy()
        self.c_len = (c["end"] - c["start"]).to_numpy()
        held = np.array([ch in held_out for ch in c["chrom"].to_list()])
        k = np.searchsorted(self.c_off, off, side="right") - 1
        ok = (k >= 0) & (off < self.c_off[np.maximum(k, 0)] + self.c_len[np.maximum(k, 0)])
        ok &= ~held[np.maximum(k, 0)] & (self.c_len[np.maximum(k, 0)] >= window)
        keep = np.flatnonzero(ok)
        self.offset = np.asarray(off[keep])
        self.alt = np.fromfile(Path(path) / "alt.u8", dtype=np.uint8)[keep]
        self.ref = np.fromfile(Path(path) / "ref.u8", dtype=np.uint8)[keep]
        self.stratum = np.fromfile(Path(path) / "stratum.u8", dtype=np.uint8)[keep]
        self.window, self.unit = window, unit
        self.by_stratum = [np.flatnonzero(self.stratum == s) for s in range(int(self.stratum.max()) + 1)] if len(keep) else []
        self.by_stratum = [b for b in self.by_stratum if len(b)]
        self.counts = dict(sites=int(len(keep)), dropped=int(n - len(keep)),
                           by_stratum=[int(len(b)) for b in self.by_stratum])

    def sample(self, rng: np.random.Generator, per_window: int) -> tuple[int, np.ndarray]:
        """One draw: (the window's first layout offset, the indices of the sites chosen in it)."""
        anchor = int(rng.choice(self.by_stratum[int(rng.integers(0, len(self.by_stratum)))]))
        at = int(self.offset[anchor])
        k = int(np.searchsorted(self.c_off, at, side="right")) - 1
        lo_c, hi_c = int(self.c_off[k]), int(self.c_off[k] + self.c_len[k])
        lo = at - int(rng.integers(0, self.window))
        lo = lo_c + ((min(max(lo, lo_c), hi_c - self.window) - lo_c) // self.unit) * self.unit
        if at >= lo + self.window and lo + self.unit + self.window <= hi_c:
            lo += self.unit                             # rounding down to the unit had moved the window off the site
        a, b = np.searchsorted(self.offset, [lo, lo + self.window])
        inside = np.arange(a, b)
        if len(inside) <= per_window:
            return lo, inside
        strata = self.stratum[inside]
        held = a <= anchor < b                          # not at a contig's last bases, past the last whole unit
        picked, left = ([anchor], per_window - 1) if held else ([], per_window)
        groups = [inside[(strata == s) & (inside != anchor)] for s in np.unique(strata)]
        groups = [rng.permutation(g) for g in groups if len(g)]
        while left > 0 and groups:                      # a round gives every stratum an equal share of what is left
            share = max(left // len(groups), 1)
            nxt = []
            for g in groups:
                take = g[:min(share, left)]
                picked.extend(take.tolist())
                left -= len(take)
                if len(g) > len(take):
                    nxt.append(g[len(take):])
                if left <= 0:
                    break
            groups = nxt
        return lo, np.sort(np.array(picked, dtype=np.int64))


def allele_loss(model, sites: AlleleSites, draws: list, read, dev: torch.device, autocast
                ) -> tuple[torch.Tensor | None, dict]:
    """The cross-entropy of the alternative allele at the masked variant sites of ``draws`` (from
    :meth:`AlleleSites.sample`), with gradients; ``read(a, b)``: bases.u8 rows a:b. A site whose reference base is
    not the prepared genome's base is left out (counted). Returns (mean loss or None, stats: sites, the mean
    probability of the alternative and of the reference allele, the share of sites where the alternative is the
    more probable of the two, and that share per stratum)."""
    seqs, where, target, refs, strata, bad = [], [], [], [], [], 0
    for lo, idx in draws:
        seq = np.asarray(read(lo, lo + sites.window)).astype(np.int64)
        at = sites.offset[idx] - lo
        ok = seq[at] == sites.ref[idx]
        bad += int((~ok).sum())
        at, idx = at[ok], idx[ok]
        w = np.zeros(sites.window, dtype=bool)
        w[at] = True
        t = np.full(sites.window, -100, dtype=np.int64)
        t[at] = sites.alt[idx]
        r = np.zeros(sites.window, dtype=np.int64)
        r[at] = sites.ref[idx]
        s = np.zeros(sites.window, dtype=np.int64)
        s[at] = sites.stratum[idx]
        seq[at] = MASK
        seqs.append(seq), where.append(w), target.append(t), refs.append(r), strata.append(s)
    where_t = torch.from_numpy(np.stack(where)).to(dev)
    if not bool(where_t.any()):
        return None, dict(sites=0, ref_mismatch=bad)
    x = torch.from_numpy(np.stack(seqs)).to(dev)
    unit = 2 ** model.config.n_down
    seg = torch.zeros(len(x), sites.window // unit, dtype=torch.long, device=dev)
    ctx = torch.zeros(len(x), dtype=torch.long, device=dev) if model.config.n_contexts > 0 else None
    old_active, old_span = model.x_active, model.x_span
    old_hidden, old_dec = getattr(model, "jepa_hidden", None), getattr(model, "jepa_decode_pred", False)
    model.jepa_hidden, model.jepa_decode_pred = None, False
    model.x_active, model.x_span = set(), None               # the base head alone
    model.head_at = where_t
    try:
        with autocast:
            out = model(x, seg, ctx)
    finally:
        model.x_active, model.x_span = old_active, old_span
        model.jepa_hidden, model.jepa_decode_pred = old_hidden, old_dec
        model.head_at = None
    logits = (out[0] if isinstance(out, tuple) else out)[where_t].float()[:, :4]      # [sites, A C G T]
    alt = torch.from_numpy(np.stack(target)).to(dev)[where_t]
    ref = torch.from_numpy(np.stack(refs)).to(dev)[where_t]
    loss = F.cross_entropy(logits, alt)
    with torch.no_grad():
        p = logits.softmax(-1)
        p_alt, p_ref = p.gather(1, alt[:, None])[:, 0], p.gather(1, ref[:, None])[:, 0]
        st = torch.from_numpy(np.stack(strata)).to(dev)[where_t]
        wins = (p_alt > p_ref).float()
        per = {int(s): float(wins[st == s].mean()) for s in st.unique().tolist()}
    return loss, dict(sites=int(len(alt)), ref_mismatch=bad, p_alt=float(p_alt.mean()), p_ref=float(p_ref.mean()),
                      alt_over_ref=float(wins.mean()), alt_over_ref_by_stratum=per)
