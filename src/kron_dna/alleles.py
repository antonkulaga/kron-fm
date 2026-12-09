"""Alleles that people carry as a masked-base target: the variant site masked in the reference window, the
alternative allele the base head is asked for (after hEVO's second stage, bioRxiv 2026.10.19.760276).

A store (``scripts/kron_dna/prep_allele_sites.py`` writes it from a population VCF) holds single-base substitutions
of one genome, sorted by their offset in the prepared genome's layout: ``offset.i64``, ``ref.u8``, ``alt.u8`` (codes
A C G T = 0..3), ``stratum.u8`` (the allele-frequency class) and ``sites.json``.

:class:`AlleleSites` draws windows: a stratum uniformly, a site of it uniformly, a window of the layout around the
site inside its contig, and up to ``per_window`` sites of that window, as evenly over the strata as the window
allows (rare alleles are most of the sites; a draw over sites would be the rarest class alone). :func:`allele_loss`
masks those sites in the reference bases and returns the cross-entropy of the alternative allele at them.

Without genotypes this is not the carrier's own haplotype: the other variants of the window stay at the reference,
so linkage between neighbouring alleles is not shown to the model.

A store built with genotypes (``prep_allele_sites.py part --genotypes``) also holds ``carriers.bits``: per site one
bit per haplotype of the panel (``np.packbits`` rows, two haplotypes per person in the VCF's sample order), set
where that haplotype carries the alternative. Then :meth:`AlleleSites.apply` writes one haplotype's alleles into a
window of reference bases (substitutions move no coordinate, so the window keeps its tracks and labels), and
:meth:`AlleleSites.sample_haplotype` draws a window with a haplotype that carries the anchor's allele and masks as
many sites the haplotype carries as sites it does not: :func:`allele_loss` then asks for that person's base at each,
the alternative or the reference, with the person's neighbouring alleles in the input.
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
        self.rows = keep                                    # each kept site's row of the store
        self.n_hap, self.carriers = 0, None
        if (Path(path) / "carriers.bits").exists():
            self.n_hap = int(self.meta["haplotypes"])
            self.carriers = np.memmap(Path(path) / "carriers.bits", dtype=np.uint8, mode="r",
                                      shape=(n, -(-self.n_hap // 8)))
        self.window, self.unit = window, unit
        self.by_stratum = [np.flatnonzero(self.stratum == s) for s in range(int(self.stratum.max()) + 1)] if len(keep) else []
        self.by_stratum = [b for b in self.by_stratum if len(b)]
        self.counts = dict(sites=int(len(keep)), dropped=int(n - len(keep)),
                           by_stratum=[int(len(b)) for b in self.by_stratum])

    def carried(self, a: int, b: int, hap: int) -> np.ndarray:
        """Whether haplotype ``hap`` carries the alternative at each of the kept sites ``a:b`` (bool)."""
        if self.carriers is None:
            raise ValueError("this allele-site store has no genotypes (prep_allele_sites.py part --genotypes)")
        if b <= a:
            return np.zeros(0, dtype=bool)
        col = np.asarray(self.carriers[self.rows[a:b], hap >> 3])
        return ((col >> (7 - (hap & 7))) & 1).astype(bool)

    def carriers_of(self, site: int) -> np.ndarray:
        """The haplotypes that carry the alternative at kept site ``site``."""
        return np.flatnonzero(np.unpackbits(np.asarray(self.carriers[self.rows[site]]))[:self.n_hap])

    def apply(self, codes: np.ndarray, at: int, hap: int) -> int:
        """Haplotype ``hap``'s alleles written into ``codes``, the reference bases of layout offsets ``at:at +
        len(codes)``, in place; a site whose reference base is not what ``codes`` holds is left. Returns the
        number of bases changed."""
        a, b = (int(v) for v in np.searchsorted(self.offset, [at, at + len(codes)]))
        idx = np.arange(a, b)[self.carried(a, b, hap)]
        pos = self.offset[idx] - at
        ok = codes[pos] == self.ref[idx]
        codes[pos[ok]] = self.alt[idx[ok]]
        return int(ok.sum())

    def sample_haplotype(self, rng: np.random.Generator, per_window: int) -> tuple[int, np.ndarray, int]:
        """One draw with a haplotype: (the window's first layout offset, the indices of the sites chosen in it, the
        haplotype). The anchor is drawn as in :meth:`sample`, the haplotype among those that carry its allele; of
        the window's sites up to ``per_window // 2`` that the haplotype carries are chosen (the anchor first) and
        as many that it does not, so the person's base is the alternative at half of them."""
        anchor = int(rng.choice(self.by_stratum[int(rng.integers(0, len(self.by_stratum)))]))
        lo = self._window(rng, anchor)
        who = self.carriers_of(anchor)
        hap = int(rng.choice(who)) if len(who) else int(rng.integers(0, self.n_hap))
        a, b = (int(v) for v in np.searchsorted(self.offset, [lo, lo + self.window]))
        inside, c = np.arange(a, b), self.carried(a, b, hap)
        half = max(per_window // 2, 1)
        car = inside[c & (inside != anchor)]
        car = rng.permutation(car)[:half - 1] if a <= anchor < b and c[anchor - a] else rng.permutation(car)[:half]
        if a <= anchor < b and c[anchor - a]:
            car = np.concatenate([[anchor], car])
        non = rng.permutation(inside[~c])[:max(len(car), 1)]
        return lo, np.sort(np.concatenate([car, non]).astype(np.int64)), hap

    def _window(self, rng: np.random.Generator, anchor: int) -> int:
        """The first layout offset of a window around kept site ``anchor``, inside its contig, on the unit grid."""
        at = int(self.offset[anchor])
        k = int(np.searchsorted(self.c_off, at, side="right")) - 1
        lo_c, hi_c = int(self.c_off[k]), int(self.c_off[k] + self.c_len[k])
        lo = at - int(rng.integers(0, self.window))
        lo = lo_c + ((min(max(lo, lo_c), hi_c - self.window) - lo_c) // self.unit) * self.unit
        if at >= lo + self.window and lo + self.unit + self.window <= hi_c:
            lo += self.unit                             # rounding down to the unit had moved the window off the site
        return lo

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
    more probable of the two, and that share per stratum).

    A draw of :meth:`AlleleSites.sample_haplotype` (with a haplotype): the window's bases are that haplotype's,
    and the target at a masked site is the haplotype's own base, the alternative where it carries it and the
    reference where it does not. The stats then read "alt" as the person's base and "ref" as the other of the two
    alleles, and ``carried`` is the share of masked sites where the person's base is the alternative."""
    seqs, where, target, refs, strata, bad, n_car = [], [], [], [], [], 0, 0
    for draw in draws:
        lo, idx = draw[0], draw[1]
        seq = np.asarray(read(lo, lo + sites.window)).astype(np.int64)
        at = sites.offset[idx] - lo
        ok = seq[at] == sites.ref[idx]
        bad += int((~ok).sum())
        at, idx = at[ok], idx[ok]
        mine, other = sites.alt[idx].astype(np.int64), sites.ref[idx].astype(np.int64)
        if len(draw) > 2:                               # the haplotype's bases around the sites, its own at them
            a = int(np.searchsorted(sites.offset, lo))
            car = sites.carried(a, int(np.searchsorted(sites.offset, lo + sites.window)), draw[2])[idx - a]
            sites.apply(seq, lo, draw[2])
            mine, other = np.where(car, mine, other), np.where(car, other, mine)
            n_car += int(car.sum())
        else:
            n_car += len(idx)
        w = np.zeros(sites.window, dtype=bool)
        w[at] = True
        t = np.full(sites.window, -100, dtype=np.int64)
        t[at] = mine
        r = np.zeros(sites.window, dtype=np.int64)
        r[at] = other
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
    return loss, dict(sites=int(len(alt)), ref_mismatch=bad, carried=n_car / max(int(len(alt)), 1), p_alt=float(p_alt.mean()), p_ref=float(p_ref.mean()),
                      alt_over_ref=float(wins.mean()), alt_over_ref_by_stratum=per)
