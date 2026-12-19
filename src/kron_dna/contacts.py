"""Contact maps as a training target: the stores ``scripts/kron_dna/prep_hic.py`` writes, read per window, a head
that predicts them from the core's states, and its loss.

A contact map says which stretches of a chromosome touch in the nucleus. Its value for a pair of cells cannot be
read from either cell's own sequence: the loss on it is one that needs both ends, at any distance up to the
store's reach (1 Mb), which the per-position track losses never ask of the core.

The grid is the store's (cells of 5,000 bases on chromosome coordinates), not the model's bins: ``ContactStores.
window`` gives every bin of a window the cell it lies in, and the head pools the core's states by that.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContactStores:
    """Stores of one cell size and reach, one per biosample (the head's tracks, in the order given), on a prepared
    genome's layout (``contigs``: chrom, start, end, offset as ``genome-prepare`` writes them)."""

    def __init__(self, paths: list[Path], contigs: pl.DataFrame) -> None:
        if not paths:
            raise ValueError("no contact store given")
        infos = [json.loads((Path(p) / "hic.json").read_text()) for p in paths]
        self.cell, self.diagonals = int(infos[0]["bin"]), int(infos[0]["diagonals"])
        tables = [pl.read_parquet(Path(p) / "chroms.parquet") for p in paths]
        for p, i, t in zip(paths, infos, tables):
            same = t.select("chrom", "cells", "offset").equals(tables[0].select("chrom", "cells", "offset"))
            if (int(i["bin"]), int(i["diagonals"])) != (self.cell, self.diagonals) or not same:
                raise ValueError(f"{p}: another cell size, reach or chromosome layout than {paths[0]}")
        self.names = [Path(p).name for p in paths]
        self.chroms = {r["chrom"]: (int(r["offset"]), int(r["cells"])) for r in tables[0].iter_rows(named=True)}
        total = sum(n for _, n in self.chroms.values())
        self.maps = [np.memmap(Path(p) / "contacts.f16", dtype=np.float16, mode="r", shape=(total, self.diagonals))
                     for p in paths]
        self.anchors = [np.memmap(Path(p) / "anchors.u8", dtype=np.uint8, mode="r", shape=(total,))
                        if (Path(p) / "anchors.u8").exists() else None for p in paths]
        c = contigs.sort("offset")
        self._offset, self._start = c["offset"].to_numpy(), c["start"].to_numpy()
        self._end, self._chrom = c["end"].to_numpy(), c["chrom"].to_list()

    def window(self, at: int, take: int, bin: int, flip: bool = False) -> tuple[np.ndarray, np.ndarray] | None:
        """For ``take`` bases at layout offset ``at`` read in bins of ``bin`` bases: ``cells`` ``[take // bin]`` (each
        bin's cell within the window, by the bin's middle base, from 0) and ``target`` ``[C, diagonals, tracks]``
        float32, observed / expected for the pairs (i, i + d) of the window's C cells, NaN where the store has none
        or the second cell lies outside the window. ``flip``: the window is read as its reverse complement, so the
        cells run the other way. None when the window is not inside one contig of a chromosome the stores hold."""
        span = self._span(at, take, bin)
        if span is None:
            return None
        first, lo, n, cells = span
        target = np.stack([np.asarray(m[first + lo:first + lo + n]) for m in self.maps], -1).astype(np.float32)
        i, d = np.indices((n, self.diagonals))
        target[i + d >= n] = np.nan
        cells = cells - lo
        if flip:                                                      # the pair (i, i + d) is (n - 1 - i - d, .. + d)
            src = np.clip(n - 1 - i - d, 0, n - 1)
            target = np.where((i + d < n)[..., None], target[src, d], np.nan).astype(np.float32)
            cells = (n - 1 - cells)[::-1].copy()
        return cells, target

    def pair(self, at_a: int, at_b: int, take: int, bin: int
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """The contacts **between two windows**, which ``window`` cannot give: for ``take`` bases at each of the
        layout offsets ``at_a`` and ``at_b``, read in bins of ``bin`` bases, returns ``cells_a``, ``cells_b``
        (each window's bin-to-cell map, as ``window`` returns it) and ``target`` ``[C_a, C_b, tracks]`` float32,
        observed / expected for cell ``i`` of the first window against cell ``j`` of the second, and
        ``separation`` ``[C_a, C_b]`` int64, how many cells apart that pair is (signed: positive where the
        second cell is the later one). NaN in the target where the two cells are further apart than the store
        reaches or either is masked.

        The separation is returned because a caller cannot reliably recompute it: it depends on where each
        window's first base falls inside a cell, and deriving it from the two window offsets is right only
        when they differ by a whole number of cells. That held for the first caller by accident, which is
        reason enough to hand the true value back rather than let the next one assume it.

        None when either window is not inside one contig of a chromosome held, **or when the two are on
        different chromosomes**, where the store has nothing.

        Every labelled pair of the 5 kb stores fits inside one 1,048,576-base window, so this is for the stores
        re-exported at 100 kb out to 20 Mb, where a labelled pair can be twenty times the context apart and no
        single window holds both ends.

        The store keeps only ``(p, q)`` with ``q >= p``, as row ``p`` column ``q - p``. **The ordering is per
        cell, not per window** (astra, 651962000): with overlapping windows a cell of the earlier window can
        sit above a cell of the later one, so each pair is read at ``min`` and ``|difference|`` of the two
        absolute cell ids, and the rectangle comes back in the caller's order.
        """
        span_a, span_b = self._span(at_a, take, bin), self._span(at_b, take, bin)
        if span_a is None or span_b is None:
            return None
        first_a, lo_a, n_a, cells_a = span_a
        first_b, lo_b, n_b, cells_b = span_b
        if first_a != first_b:                        # different chromosomes: the store holds nothing for them
            return None
        rows = first_a + lo_a + np.arange(n_a, dtype=np.int64)[:, None]
        cols = first_b + lo_b + np.arange(n_b, dtype=np.int64)[None, :]
        low, dist = np.minimum(rows, cols), np.abs(cols - rows)
        ok = dist < self.diagonals
        flat_low, flat_dist = low[ok], dist[ok]
        target = np.full((n_a, n_b, len(self.maps)), np.nan, dtype=np.float32)
        for t, m in enumerate(self.maps):
            got = np.full((n_a, n_b), np.nan, dtype=np.float32)
            got[ok] = np.asarray(m[flat_low, flat_dist], dtype=np.float32)
            target[:, :, t] = got
        return cells_a - lo_a, cells_b - lo_b, target, (cols - rows).astype(np.int64)

    def _span(self, at: int, take: int, bin: int) -> tuple[int, int, int, np.ndarray] | None:
        """The chromosome's first row in the stores, the window's first cell and number of cells on it, and each
        bin's cell on the chromosome; None when the window is not inside one contig of a chromosome held."""
        k = int(np.searchsorted(self._offset, at, side="right")) - 1
        if k < 0 or at + take > self._offset[k] + (self._end[k] - self._start[k]) or self._chrom[k] not in self.chroms:
            return None
        pos = int(self._start[k]) + (at - int(self._offset[k]))
        first, n_chrom = self.chroms[self._chrom[k]]
        cells = (pos + np.arange(take // bin, dtype=np.int64) * bin + bin // 2) // self.cell
        lo, n = int(cells[0]), int(cells[-1] - cells[0]) + 1
        if lo + n > n_chrom:
            return None
        return first, lo, n, cells

    def window_anchors(self, at: int, take: int, bin: int, flip: bool = False) -> np.ndarray | None:
        """The anchor flags of the cells ``window`` returns for the same arguments: ``[C, tracks]`` float32, 1 for
        an anchor cell (``anchors.u8``, as ``contact_anchors.py`` writes it for a pull-down store), all ones for a
        store without that file, so Hi-C and pull-down stores mix; reversed with ``flip``; None when ``window`` is."""
        span = self._span(at, take, bin)
        if span is None:
            return None
        first, lo, n, _ = span
        out = np.stack([np.ones(n, np.float32) if a is None else np.asarray(a[first + lo:first + lo + n], dtype=np.float32)
                        for a in self.anchors], -1)
        return out[::-1].copy() if flip else out


def pool_cells(core: torch.Tensor, cells: torch.Tensor, n_cells: int | None = None) -> torch.Tensor:
    """``core`` ``[B, bins, d]`` averaged over the bins of each cell (``cells`` ``[B, bins]`` long, 0 .. C - 1, -1
    for a bin of no cell) -> ``[B, C, d]``; a cell with no bin is zeros."""
    b, bins, d = core.shape
    c = int(n_cells) if n_cells is not None else int(cells.max()) + 1
    ok = cells >= 0
    at = (torch.arange(b, device=core.device).unsqueeze(1) * c + cells.clamp(min=0))[ok]
    total = torch.zeros(b * c, d, device=core.device, dtype=core.dtype).index_add_(0, at, core[ok])
    count = torch.zeros(b * c, device=core.device, dtype=core.dtype).index_add_(
        0, at, torch.ones(at.shape[0], device=core.device, dtype=core.dtype))
    return (total / count.clamp(min=1).unsqueeze(1)).reshape(b, c, d)


class ContactHead(nn.Module):
    """Contacts between the cells of a window from the core's states. The states of the bins of a cell are averaged;
    each cell gets two vectors, and a pair's features are their products taken both ways (so a pair reads the same
    from either end) plus an embedding of its distance in cells; a small MLP gives one value per track, read as
    ``log1p(observed / expected)``. Only pairs up to ``reach`` cells apart are computed."""

    def __init__(self, d_model: int, width: int, reach: int, tracks: int) -> None:
        super().__init__()
        self.reach = int(reach)
        self.inp = nn.Sequential(nn.Linear(d_model, 2 * width), nn.GELU())
        self.left, self.right = nn.Linear(2 * width, width), nn.Linear(2 * width, width)
        self.distance = nn.Embedding(self.reach, width)
        self.out = nn.Sequential(nn.RMSNorm(width, eps=1e-5), nn.Linear(width, width), nn.GELU(), nn.Linear(width, tracks))

    def forward(self, core: torch.Tensor, cells: torch.Tensor, n_cells: int | None = None) -> torch.Tensor:
        """``core`` ``[B, bins, d_model]``, ``cells`` ``[B, bins]`` long (each bin's cell, 0 .. C - 1; -1 for a bin
        that belongs to none) -> ``[B, C, reach, tracks]``, entry (i, d) for the pair (i, i + d). A pair whose
        second cell is past C, or a cell with no bin, gets a value all the same: mask it with the target."""
        u = self.inp(pool_cells(core, cells, n_cells))
        left, right = self.left(u), self.right(u)                      # [B, C, w]

        def ahead(x: torch.Tensor) -> torch.Tensor:                    # [B, C, reach, w]: cell i + d beside cell i
            return F.pad(x, (0, 0, 0, self.reach - 1)).unfold(1, self.reach, 1).permute(0, 1, 3, 2)

        pair = left.unsqueeze(2) * ahead(right) + ahead(left) * right.unsqueeze(2)
        return self.out(pair + self.distance.weight.to(pair.dtype))


class ContactPairHead(nn.Module):
    """Contacts between the cells of **two windows**, which ``ContactHead`` cannot give: it builds a pair from a
    cell and the cell ``d`` ahead *in the same sequence*, so both ends must sit in one window. Every labelled
    pair of the 5 kb stores does; with the stores re-exported at 100 kb out to 20 Mb a pair can be twenty times
    the context apart, and then no single window holds both ends.

    The layers are ``ContactHead``'s, by the same names and shapes, so a within-window head's weights load into
    this one and the two can be compared on the same footing.

    The one real change is the distance. Within a window the separation is the index difference and the
    ``unfold`` assumes it; across windows it is ``(start_b - start_a) / cell + (j - i)`` and must be given.
    **A paired sampler produces separations past the embedding by design**, that being the point of the loader,
    so the lookup is clamped to the last row and the pairs past ``reach`` are masked by the target, as the pairs
    past the window's end already are (astra, 651962000).
    """

    def __init__(self, d_model: int, width: int, reach: int, tracks: int) -> None:
        super().__init__()
        self.reach = int(reach)
        self.inp = nn.Sequential(nn.Linear(d_model, 2 * width), nn.GELU())
        self.left, self.right = nn.Linear(2 * width, width), nn.Linear(2 * width, width)
        self.distance = nn.Embedding(self.reach, width)
        self.out = nn.Sequential(nn.RMSNorm(width, eps=1e-5), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, tracks))

    def forward(self, core_a: torch.Tensor, cells_a: torch.Tensor, core_b: torch.Tensor,
                cells_b: torch.Tensor, separation: torch.Tensor, n_a: int | None = None,
                n_b: int | None = None) -> torch.Tensor:
        """``[B, C_a, C_b, tracks]``, entry (i, j) for cell ``i`` of the first window against cell ``j`` of the
        second. ``separation`` ``[B, C_a, C_b]`` long, how many cells apart that pair is, as
        ``ContactStores.pair`` returns it; its sign does not matter, since a contact reads the same either way.
        A pair past ``reach`` gets a value all the same: mask it with the target."""
        ua = self.inp(pool_cells(core_a, cells_a, n_a))                        # [B, C_a, 2w]
        ub = self.inp(pool_cells(core_b, cells_b, n_b))                        # [B, C_b, 2w]
        la, ra = self.left(ua), self.right(ua)
        lb, rb = self.left(ub), self.right(ub)
        pair = la.unsqueeze(2) * rb.unsqueeze(1) + lb.unsqueeze(1) * ra.unsqueeze(2)   # [B, C_a, C_b, w]
        d = separation.abs().clamp(max=self.reach - 1)
        return self.out(pair + self.distance(d).to(pair.dtype))


class ContactProfileHead(nn.Module):
    """Each cell's contacts read from that cell's state alone: for cell i, its contact with the cell d ahead
    (i + d) and with the cell d behind (i - d), for every d below ``reach``, per track. ``ContactHead`` is given
    both ends of a pair, so the core only has to describe each cell and the head does the distant step; here
    nothing of the other end reaches the head, so a pair is predicted well only if the core has carried what lies
    d cells away into the state at i. Each pair is asked twice, once from either end."""

    def __init__(self, d_model: int, width: int, reach: int, tracks: int) -> None:
        super().__init__()
        self.reach, self.tracks = int(reach), int(tracks)
        self.body = nn.Sequential(nn.Linear(d_model, 2 * width), nn.GELU(), nn.RMSNorm(2 * width, eps=1e-5),
                                  nn.Linear(2 * width, 2 * width), nn.GELU())
        self.ahead, self.behind = (nn.Linear(2 * width, self.reach * self.tracks) for _ in range(2))

    def forward(self, core: torch.Tensor, cells: torch.Tensor, n_cells: int | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """``core`` ``[B, bins, d_model]``, ``cells`` as for ``ContactHead`` -> (``ahead``, ``behind``), each
        ``[B, C, reach, tracks]``: ``ahead[:, i, d]`` is the pair (i, i + d), ``behind[:, i, d]`` the pair
        (i - d, i). ``ahead`` lines up with the stores' target; ``behind`` with ``behind_target`` of it."""
        u = self.body(pool_cells(core, cells, n_cells))
        shape = (*u.shape[:2], self.reach, self.tracks)
        return self.ahead(u).reshape(shape), self.behind(u).reshape(shape)


def grow_tracks(head: nn.Module, saved: dict, saved_names: list[str], names: list[str]) -> list[str]:
    """Load a contact head's saved state into ``head``, which was built for the maps ``names``, when the state was
    trained on ``saved_names`` (fewer maps, or in another order): every shared weight is taken as saved; each map's
    output weights go to that map's new place by name; a map the state does not have starts from the mean of the
    saved maps' output weights, the head's answer for an average map, and learns from there. A saved map that is
    not in ``names`` is dropped. For ``ContactHead`` and ``ContactProfileHead``. Returns the maps added."""
    if len(set(names)) != len(names) or len(set(saved_names)) != len(saved_names):
        raise ValueError("a map is named twice")
    if isinstance(head, ContactProfileHead):                           # rows are (distance, map), map last
        per_map, per = ("ahead.weight", "ahead.bias", "behind.weight", "behind.bias"), head.reach
    elif isinstance(head, ContactHead):
        last = len(head.out) - 1
        per_map, per = (f"out.{last}.weight", f"out.{last}.bias"), 1
    else:
        raise TypeError(f"not a contact head: {type(head).__name__}")
    own = head.state_dict()
    if set(saved) != set(own):
        raise ValueError(f"the saved state is another head's: {sorted(set(saved) ^ set(own))[:4]}")
    old, new = len(saved_names), len(names)
    at = {n: k for k, n in enumerate(saved_names)}
    src = torch.tensor([at.get(n, -1) for n in names])
    have = src >= 0
    out = {}
    for key, value in saved.items():
        if key not in per_map:
            if value.shape != own[key].shape:
                raise ValueError(f"{key}: saved {tuple(value.shape)}, the head has {tuple(own[key].shape)}")
            out[key] = value
            continue
        if value.shape[0] != per * old or own[key].shape != (per * new, *value.shape[1:]):
            raise ValueError(f"{key}: saved {tuple(value.shape)} is not {old} maps, or the head is not {new}")
        v = value.reshape(per, old, *value.shape[1:])
        grown = v.mean(1, keepdim=True).repeat(1, new, *[1] * (v.dim() - 2))
        grown[:, have] = v[:, src[have]]
        out[key] = grown.reshape(per * new, *value.shape[1:])
    head.load_state_dict(out)
    return [n for n in names if n not in at]


def behind_target(target: torch.Tensor) -> torch.Tensor:
    """A target ``[..., C, reach, tracks]`` whose entry (i, d) is the pair (i, i + d), laid out by the pair's
    second cell: entry (j, d) is the pair (j - d, j), NaN where j - d lies before the window."""
    c, reach = target.shape[-3], target.shape[-2]
    j, d = torch.meshgrid(torch.arange(c, device=target.device), torch.arange(reach, device=target.device),
                          indexing="ij")
    out = target[..., (j - d).clamp(min=0), d, :]
    return torch.where((j - d >= 0).unsqueeze(-1), out, torch.full_like(out, float("nan")))


def anchor_rows(target: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """``target`` ``[..., C, reach, tracks]`` with NaN on the rows of cells that are not anchors (``anchors``
    ``[..., C, tracks]``, true or 1 for an anchor), so a loss counts only the rows read from an anchor cell."""
    return torch.where(anchors.bool().unsqueeze(-2), target, torch.full_like(target, float("nan")))


def contact_profile_loss(ahead: torch.Tensor, behind: torch.Tensor, target: torch.Tensor,
                         anchors: torch.Tensor | None = None) -> torch.Tensor:
    """``contact_loss`` of both readings of a ``ContactProfileHead`` against one target, their mean. With ``anchors``
    (``[..., C, tracks]``, as ``contact_anchors.py`` marks them for a pull-down map) each reading counts only at the
    anchor cells it is read from: ahead from the pair's first cell, behind from its second."""
    back = behind_target(target)
    if anchors is not None:
        target, back = anchor_rows(target, anchors), anchor_rows(back, anchors)
    return 0.5 * (contact_loss(ahead, target) + contact_loss(behind, back))


def contact_target(observed_over_expected: torch.Tensor) -> torch.Tensor:
    """What the head predicts: ``log1p`` of observed / expected (0 for a pair with no read, ln 2 at the expected
    contact); NaN stays NaN."""
    return torch.log1p(observed_over_expected.float().clamp(min=0))


def contact_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error between ``pred`` and ``contact_target(target)`` over the pairs the target has (not NaN),
    same shapes; zero with no such pair."""
    ok = ~torch.isnan(target)
    if not bool(ok.any()):
        return pred.sum() * 0.0
    return F.mse_loss(pred.float()[ok], contact_target(target)[ok])


def contact_correlation(pred: torch.Tensor, target: torch.Tensor, min_cells: int = 2) -> torch.Tensor:
    """Pearson r per track between ``pred`` and ``contact_target(target)`` over the pairs at least ``min_cells``
    apart that the target has (``[..., reach, tracks]`` each); higher is better. The values are already divided by
    the expected contact at each distance, so this is not the decay with distance."""
    p, t = pred.float()[..., min_cells:, :], contact_target(target)[..., min_cells:, :]
    p, t = p.reshape(-1, p.shape[-1]), t.reshape(-1, t.shape[-1])
    ok = ~torch.isnan(t)
    n = ok.sum(0).clamp(min=1)
    pm = torch.where(ok, p, torch.zeros_like(p)).sum(0) / n
    tm = torch.where(ok, t, torch.zeros_like(t)).sum(0) / n
    dp, dt = torch.where(ok, p - pm, torch.zeros_like(p)), torch.where(ok, t - tm, torch.zeros_like(t))
    return (dp * dt).sum(0) / ((dp.pow(2).sum(0) * dt.pow(2).sum(0)).sqrt() + 1e-12)
