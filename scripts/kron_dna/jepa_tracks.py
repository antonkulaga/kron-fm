"""The genome-and-tracks JEPA (``kron_dna.jtrack``, DECISIONS D11): train it, and read any model's frozen DNA states.

    python scripts/kron_dna/jepa_tracks.py train OUT --stores-from RUN_DIR [--track-kind conv|fixed] [--steps N] ...
    python scripts/kron_dna/jepa_tracks.py probe OUT.json LABEL=CHECKPOINT [...] [--untrained LABEL=CHECKPOINT]

``train``: a DNA encoder (a ``KronGenome``'s convolution tower and KronLSTM core at 64-base cells, the 64 bp full
run's recipe, from random weights; nothing past the core runs), the track encoder and the predictor, on windows of
the primary genome's training chromosomes (chr8 and chr9 held out) and the measured tracks of the pre-binned stores
(``--stores-from``: the hg38 track stores of a run's last manifest line; or ``--store NAME:PATH``). Half the windows
are read on the other strand. ``OUT`` gets ``manifest.txt``, ``train.log``, ``metrics.csv`` (the loss parts and, at
each evaluation, the same on fixed held-out windows with the ranks), ``checkpoint.pt`` (resumed from when present:
the 2080 Ti partition preempts) and ``checkpoint-step<N>.pt`` at ``--keep``.

``--sources FILE``: several genomes, each with its own track stores (human, mouse, cattle, rat, the liver sets):
every step draws one genome; the DNA encoder is shared, each genome has its own track encoder and predictor.
``--finest 8`` reads every store at its own resolution down to 8 bases under the 64-base encoder.

``probe``: per checkpoint (a JEPA checkpoint of ``train``, or any ``genome-train`` checkpoint: its core states), the
frozen DNA states of the 24-track benchmark's 96 windows, mean-pooled to the benchmark's 128-base bins; a ridge
readout to log1p of the 24 tracks is fitted on the 55 windows outside chr8/9 (its strength chosen on every fifth of
them) and scored on the 41 held-out ones as the benchmark scores (per track, Pearson over all cells of the windows
pooled; the mean per assay and over the 24). ``--untrained``: the same model with fresh random weights, the floor.
``--against LABEL``: paired differences to that label with 95 % intervals from resampling the 41 windows.
"""
from __future__ import annotations

import csv
import json
import math
import os
import queue
import shlex
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
import typer

from kron_core.paths import interim_dir
from kron_dna import genome as G
from kron_dna import jtrack as J
from kron_dna import schedulefree as SF

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
BENCH_ENV = "KRON_DNA_BENCH"


def bench() -> str:
    """The directory holding the 24-track benchmark fixtures (``v21/trackeval``, ``track24``), from
    ``$KRON_DNA_BENCH``; the first-frame ids are in its sibling ``<bench>-build``, as before.

    It is a scratch tree belonging to one machine, so it is read from the environment instead of being
    written into a tracked file: this repository is public and a committed account or private absolute
    path discloses the shape of our cluster. Unset, this says so rather than failing later on a path that
    does not exist (``tests/test_kron_dna_no_cluster_paths.py`` is what found it)."""
    v = os.environ.get(BENCH_ENV)
    if not v:
        raise RuntimeError(f"set {BENCH_ENV} to the directory holding v21/trackeval and track24")
    return v
HELD = ("chr8", "chr9")


RECIPE_TIERS = [[3, 2, 3000, 30000], [4, 2, 3000, 30000], [5, 2, 3000, 30000], [6, 2, 3000, 30000],
                [6, 2, 30000, 300000], [7, 2, 3000, 30000], [7, 2, 30000, 300000], [8, 2, 3000, 30000],
                [8, 2, 30000, 300000]]       # [layer, heads, shortest, longest half-life in bases]


def tiers_for(n_layers: int, mode: str, window: int = 131072, d_model: int = 384) -> list:
    """The core's slow heads (``layer_tiers`` rows) for a recipe of ``n_layers``.

    - ``""`` (the default, what every run so far had): the 64 bp full run's rows for its own shape, 384 wide and
      9 layers, and **none for any other shape**. So ``--n-layers 12`` alone is a deeper encoder *without* slow
      heads: depth and slow heads change together, and the comparison with the 9-layer run says nothing of depth;
    - ``extend``: the 9-layer rows for the layers that exist, and every layer past the ninth takes the ninth's
      rows (two heads at 3-30 kb, two at 30-300 kb). A deeper twin that differs from the 9-layer run in depth;
    - ``window``: as ``extend``, with every range cut to the training window: its longest half-life at most
      ``window`` bases and its shortest at most half of that. At 131,072 bases the 30-300 kb heads become
      30-131 kb: as trained so far they are set to remember further than a window reaches;
    - ``none``: no slow heads, every head keeps its own draw.

    A tier sets where a head's decay starts, no parameter's shape: a checkpoint loads under any of them."""
    if mode == "":
        return [list(r) for r in RECIPE_TIERS] if (d_model, n_layers) == (384, 9) else []
    if mode == "none":
        return []
    if mode not in ("extend", "window"):
        raise ValueError(f"tiers is '', extend, window or none, got {mode!r}")
    rows = [list(r) for r in RECIPE_TIERS if r[0] < n_layers]
    top = [r for r in RECIPE_TIERS if r[0] == 8]
    rows += [[layer, *r[1:]] for layer in range(9, n_layers) for r in top]
    if mode == "window":
        rows = [[l, h, min(lo, min(hi, window) // 2), min(hi, window)] for l, h, lo, hi in rows]
    return rows


def dna_recipe(d_model: int = 384, n_layers: int = 9, cell: int = 64, n_heads: int = 8, head_dim: int = 128,
               tiers: str = "", window: int = 131072) -> G.KronGenomeConfig:
    """The 64 bp full run's encoder (N-SCRATCH64FULL): 256 stem channels, 64-base cells, a 9 x 8-head core, each
    head 128 wide, with its slow heads (:func:`tiers_for`); no decoder half, no heads, no context ids. No
    attention block either: ``coarse_ratio`` stays 0, so the ``coarse_*`` values below build nothing (the
    trainer, 20 Dec 2026: neither the 90,000-step JEPA checkpoint nor the 64 bp full run holds one). They are
    kept as they were so that a saved configuration still equals its run's on resume."""
    rows = tiers_for(n_layers, tiers, window, d_model)
    slow = {}
    for layer, heads, _, _ in rows:
        slow[layer] = slow.get(layer, 0) + heads
    if slow and max(slow.values()) >= n_heads:
        raise ValueError(f"the slow heads take {max(slow.values())} heads of a layer's {n_heads}: leave at least one "
                         "head its own draw (more heads, or tiers 'none')")
    return G.KronGenomeConfig(d_model=d_model, n_heads=n_heads, n_layers=n_layers, ff_units=3 * d_model, dropout=0.1,
                              stem_channels=256, n_down=int(math.log2(cell)), arch="v2", decoder="fuse",
                              head_dim=head_dim, layer_tiers=rows,
                              coarse_after=5 if (d_model, n_layers) == (384, 9) else 0,
                              coarse_kind="attention", coarse_width=128, coarse_heads=4)


def stores_of_run(run: Path, genome: str = "hg38") -> list[str]:
    """``NAME:PATH`` of the primary genome's binned track stores in a run's last manifest line."""
    a = shlex.split([l for l in open(run / "manifest.txt") if l.startswith("args: ")][-1][len("args: "):])
    out = []
    for i, f in enumerate(a[:-1]):
        v = a[i + 1]
        if f == "--xhead" and "=" not in v.split(":", 1)[0] and f"/tracks/{genome}/" in v:
            if (Path(v.split(":", 1)[1]) / "binned.json").exists():
                out.append(v)
    return out


class Genome:
    def __init__(self, name: str = "hg38") -> None:
        src = interim_dir("genome", name)
        self.bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
        self.contigs = pl.read_parquet(src / "contigs.parquet").to_dicts()

    def codes(self, chrom: str, lo: int, hi: int) -> np.ndarray:
        out = np.full(hi - lo, 4, dtype=np.int64)
        for r in self.contigs:
            if r["chrom"] == chrom and r["start"] < hi and r["end"] > lo:
                s, e = max(lo, r["start"]), min(hi, r["end"])
                out[s - lo:e - lo] = self.bases[r["offset"] + s - r["start"]:r["offset"] + e - r["start"]]
        return out


def autocast_of(dtype: str):
    kinds = dict(fp16=torch.float16, bf16=torch.bfloat16)
    return torch.autocast("cuda", dtype=kinds.get(dtype, torch.float16), enabled=dtype in kinds)


def used_parameters(model, seq: torch.Tensor, dtype: str, full: bool = False) -> list:
    """The encoder's parameters a pass to the core touches (a ``KronGenome`` also builds heads and a base readout,
    which this model never runs): those that get a gradient from the core states. ``full``: also those the whole
    model's masked-base logits touch (the decoder and the base readout: a run with ``--mlm-weight`` trains them)."""
    with autocast_of(dtype):
        probe = J.dna_states(model, seq).float().pow(2).mean()
        if full:
            probe = probe + model(seq)[0].float().pow(2).mean()
        probe.backward()
    used = [p for p in model.parameters() if p.grad is not None]
    model.zero_grad(set_to_none=True)
    return used


# ------------------------------------------------------------------------------------------------------------ train

class Source:
    """One genome with its measured tracks: where windows are drawn and what the track encoder reads there.
    ``spec``: ``name``, ``genome`` (a prepared genome's folder name), ``stores`` (``NAME:PATH`` each), ``share``
    (how often a step draws it), and where training may read: ``split`` (a per-base file, code 1 = training) or
    ``held_out`` (chromosomes left out). ``shares`` (optional): the name of a track encoder and predictor that every
    source with this name trains together (:func:`kron_dna.jtrack.module_names`); without it the source has its own.

    A spec with no ``stores`` is a genome without tracks: ``table`` is None, its windows come from every sequence
    with room (:func:`kron_dna.jtrack.split_contigs`; ``held_out`` absent: the prepared genome's own flags), and
    a step on it trains the masked-base term alone (``train --mlm-weight``).

    ``records`` (true, with no ``stores``): a prepared genome whose sequences are shorter than a window, as the
    mitochondrial store: each window is whole records laid end to end, every one a segment of its own
    (:func:`kron_dna.jtrack.pack_records`), training records and held-out ones by the store's ``held_out`` flags.

    ``contacts`` (optional): the genome's contact-map stores, all of one cell size and reach
    (:class:`kron_dna.contacts.ContactStores`); a window's pairs then come with it for ``train --contact-weight``.

    ``contacts_far`` (optional): contact-map stores whose reach is longer than a window (the 100 kb maps out to
    20 Mb). ``partner`` then draws a second window of the same chromosome within that reach, and ``read`` with it
    gives the contacts between the two (``train --pair-weight``).

    ``unknown`` (optional; ``{store name: "nan" or "zero"}`` or one word): how a value store's cells without a
    value read (:func:`kron_dna.jtrack.unknown_reading`; absent: NaN for a store whose record carries its
    constants, as the per-codon protein features, 0 for every other). A source whose every store is a value
    store read with NaN (known on few cells: the protein features on coding cells) draws only windows with at
    least ``min_known`` cells that hold a value (default 16: the loss and its statistics are over those cells
    alone, and a spread over one or two cells is none).

    ``draw`` (``{store name: channels}``): a store with very many channels gives each window that many of them,
    drawn anew, and the rest count as not measured in that step (:class:`kron_dna.jtrack.ChannelDraw`);
    ``draw_by`` (``{store name: field}`` or one field): the draw goes round the values of that field of the
    store's ``samples.json``; ``draw_seed``: of the fixed draw a window gets when no generator is given (the
    held-out windows, a probe). Absent: every channel of every store, as before."""

    def __init__(self, spec: dict, finest: int, window: int, cell: int = 64) -> None:
        self.name, self.share = spec["name"], float(spec.get("share", 1.0))
        self.gen = Genome(spec["genome"])
        f = int(spec.get("finest", finest))                  # a source may set its own (cattle and rat: 1)
        stores = list(spec.get("stores") or [])
        if spec.get("draw_by") and not spec.get("draw"):
            raise typer.BadParameter(f"{self.name}: draw_by without draw")
        try:
            self.table = J.TrackTable.open(stores, cell=cell, finest=None if f >= cell else f,
                                           draw=spec.get("draw"), draw_by=spec.get("draw_by"),
                                           draw_seed=int(spec.get("draw_seed", 0)),
                                           unknown=spec.get("unknown")) if stores else None
        except ValueError as e:
            raise typer.BadParameter(f"{self.name}: {e}") from e
        self.split = np.memmap(spec["split"], dtype=np.uint8, mode="r") if spec.get("split") else None
        self.min_known = int(spec.get("min_known", 16)) if self.table is not None and self.table.all_sparse else 0
        held = tuple(spec.get("held_out", ()))
        self.window, self.grid = window, int(np.lcm(self.table.grid, cell)) if self.table else int(np.lcm(128, cell))
        self.cell = cell
        self.records = bool(spec.get("records"))
        # (26 Dec) windows drawn where genes are: the source's own focus map (scripts/kron_dna/focus_map.py), read
        # only when the trainer sets focus_draws; a probe draws its windows evenly whatever the list says. Set
        # here, before a records source returns: it has no focus map and draws as it always did
        self.focus, self.focus_cols, self.focus_bin, self.focus_draws, self.focus_floor = None, [], 128, 0, 0.0
        if self.records:
            if self.table is not None:
                raise typer.BadParameter(f"{self.name}: \"records\" goes with no \"stores\"")
            if spec.get("focus_map"):
                raise typer.BadParameter(f"{self.name}: \"focus_map\" does not go with \"records\" (a window "
                                         "packed from whole records has no one place on the map)")
            unit = max(cell, 64)                             # a segment starts on a cell of the model
            ok = [r for r in self.gen.contigs if (r["end"] - r["start"]) // unit * unit >= 1024]
            pick = lambda held_: [(int(r["offset"]), int(r["end"] - r["start"]), bool(r.get("circular", False)))  # noqa: E731
                                  for r in ok if bool(r.get("held_out") or False) == held_]
            self.unit, self.train, self.val, self.contacts, self.far = unit, pick(False), pick(True), None, None
            if not self.train:
                raise typer.BadParameter(f"{self.name}: no training record of 1,024 bases or more")
            return
        self.contacts = self.far = None
        if spec.get("contacts") or spec.get("contacts_far"):
            from kron_dna import contacts as CT
            layout = pl.DataFrame(self.gen.contigs)
            if spec.get("contacts"):
                self.contacts = CT.ContactStores([Path(p_) for p_ in spec["contacts"]], layout)
            if spec.get("contacts_far"):
                self.far = CT.ContactStores([Path(p_) for p_ in spec["contacts_far"]], layout)
        if window % self.grid:
            raise typer.BadParameter(f"{self.name}: --window must be a multiple of {self.grid}")
        rows = [(r["chrom"], int(r["start"]), int(r["end"]), int(r["offset"])) for r in self.gen.contigs
                if r["end"] - r["start"] >= window + self.grid]
        if self.records:
            pass                                         # set above
        elif self.table is None and self.split is None:  # no tracks: every sequence with room, its own held-out
            self.train, self.val = J.split_contigs(self.gen.contigs, tuple(spec["held_out"]) if "held_out" in spec
                                                   else None, window, self.grid)
        elif self.split is None:                         # by chromosome: numbered ones and X, minus the held-out
            self.train = J.training_contigs(self.gen.contigs, held, window, self.grid)
            self.val = [r for r in rows if r[0] in held]
        else:
            self.train = self.val = rows
        if not self.train:
            raise typer.BadParameter(f"{self.name}: no contig has room for a window of {window} bases")
        if spec.get("focus_map"):                        # with or without tracks: the map is on the genome's layout
            meta = json.loads((Path(spec["focus_map"]) / "focus.json").read_text())
            if meta.get("genome") != spec["genome"]:
                raise typer.BadParameter(f"{self.name}: the focus map is of {meta.get('genome')}, not {spec['genome']}")
            self.focus_bin = int(meta["bin"])
            self.focus = np.memmap(Path(spec["focus_map"]) / "focus.u8", dtype=np.uint8, mode="r").reshape(
                int(meta["cells"]), len(meta["columns"]))
            self.focus_cols = J.focus_columns(meta, list(spec.get("focus_columns") or ["label:exon"]))

    def _fits(self, off: int, train: bool) -> bool:
        if self.split is None:
            return True
        codes = np.asarray(self.split[off:off + self.window:1024])
        return bool((codes == 1).all()) if train else bool((codes != 1).all())

    def draw(self, rng: np.random.Generator, train: bool = True) -> int | None:
        """The offset of a window wholly inside the training part (or wholly outside it); None after 200 misses,
        or when that part has no sequence with room. A training draw of a source with a focus map, when the trainer
        set ``focus_draws`` above 1: of that many candidates, one kept in proportion to its focus."""
        if not (self.train if train else self.val):
            return None
        if self.records:                                 # a seed: the window is packed from it when it is read
            return ("records", train, int(rng.integers(1 << 62)))
        k = self.focus_draws if (train and self.focus is not None) else 0
        cands = []
        for _ in range(200):
            off = J.draw_window(self.train if train else self.val, self.window, self.grid, rng)
            if self._fits(off, train) and (not self.min_known
                                           or self.table.known_cells(off, self.window) >= self.min_known):
                if k <= 1:
                    return off
                cands.append(off)
                if len(cands) == k:
                    break
        if not cands:
            return None
        scores = [J.window_focus(self.focus, self.focus_cols, o, self.window, self.focus_bin) for o in cands]
        return cands[J.pick_by_focus(scores, rng, self.focus_floor)]

    def partner(self, rng: np.random.Generator, off, train: bool = True) -> int | None:
        """A second window for the one at ``off``: same chromosome, the same part (training or held out), no
        overlap, within the far maps' reach. None without far maps, or when none is found."""
        if self.far is None or not isinstance(off, (int, np.integer)):
            return None
        rows = self.train if train else self.val
        for _ in range(20):
            b = J.draw_partner(rows, int(off), self.window, self.grid, (self.far.diagonals - 1) * self.far.cell, rng)
            if b is None:
                return None
            if self._fits(b, train):
                return b
        return None

    def bases(self, off: int, flip: bool = False) -> np.ndarray:
        codes = np.asarray(self.gen.bases[off:off + self.window]).astype(np.int64)
        return G.reverse_complement(codes) if flip else codes

    def read(self, off, flip: bool, rng: np.random.Generator | None = None, every: bool = False,
             packed: bool = False, partner: int | None = None):
        """``(codes, table, covered, contacts, segments, pair)`` of the window ``draw`` gave: the last three are
        None unless the source has contact maps, packs short records, or ``partner`` names a second window
        (then ``pair`` is its bases and the contacts between the two, :func:`kron_dna.jtrack.pad_pairs`).

        A source that draws channels reads the window's draw (from ``rng``, a training worker's generator;
        without one the window's own fixed draw), and the channels it did not draw are zero and not covered;
        ``every``: all channels, whatever the source draws. ``packed`` (training): the table of a source that
        draws comes as a :class:`kron_dna.jtrack.Packed`, the columns that were read and their indices, a few
        MiB where the whole table's width is hundreds (:func:`collate` puts windows together, ``J.dense_of``
        lays them out on the device); a source that draws nothing gives its array as ever."""
        empty = np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)
        if self.records:
            _, train, seed = off
            codes, seg = J.pack_records(self.train if train else self.val, self.gen.bases, self.window, self.unit,
                                        np.random.default_rng(seed))
            if flip:
                codes, seg = G.reverse_complement(codes), seg[::-1].copy()
            return codes, *empty, None, seg, None
        codes = np.asarray(self.gen.bases[off:off + self.window]).astype(np.int64)
        if flip:
            codes = G.reverse_complement(codes)
        if self.table is None:
            return codes, *empty, None, None, None
        if self.table.draws and not every and packed:
            v, c, cov = self.table.read_packed(off, self.window, flip, picked=self.table.draw(rng, off, flip))
            x = J.Packed.of(v, c, self.table.n)
        elif self.table.draws and not every:
            x, cov = self.table.read(off, self.window, flip, picked=self.table.draw(rng, off, flip))
        else:
            x, cov = self.table.read(off, self.window, flip)
        con = self.contacts.window(off, self.window, self.cell, flip) if self.contacts is not None else None
        pair = None
        got = self.far.pair(off, partner, self.window, self.cell) if partner is not None and self.far is not None else None
        if got is not None:
            cells_a, cells_b, target, sep = got
            codes_b = np.asarray(self.gen.bases[partner:partner + self.window]).astype(np.int64)
            if flip:                                     # both windows on the other strand: their bins run backwards
                codes_b, cells_a, cells_b = G.reverse_complement(codes_b), cells_a[::-1].copy(), cells_b[::-1].copy()
            pair = (codes_b, cells_a, cells_b, target, sep)
        return codes, x, cov, con, None, pair

    def targets(self, offs: list, cols) -> torch.Tensor:
        """``[windows, cells, len(cols)]``: log1p of the table's columns ``cols`` in the windows at ``offs``, every
        one of them read whatever the source draws (:meth:`kron_dna.jtrack.TrackTable.read_columns`): what a
        readout is scored against."""
        return torch.from_numpy(np.stack([np.log1p(self.table.read_columns(o, self.window, cols)[0].clip(min=0))
                                          for o in offs]))


def md5_of(path) -> str:
    """The md5 of a file's bytes, as ``described_tracks_unseen_tissue_test.py`` computes it: the training record
    stores the description vectors' own, so a later reading can tell the file it was trained on."""
    import hashlib

    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def draws_of(specs: list) -> dict:
    """What each source of a list draws (``draw``, ``draw_by``, ``draw_seed``), the sources that draw nothing
    left out: a resume compares it with the checkpoint's record, since a track encoder trained on 256 channels a
    step reads another input when given 2,048."""
    return {sp["name"]: [dict(sp["draw"]), sp.get("draw_by"), int(sp.get("draw_seed", 0))]
            for sp in specs if sp.get("draw")}


def groupings_of(spec: dict, table, labels: dict) -> tuple[list, str]:
    """The ways a genome's columns can be hidden whole (:func:`kron_dna.jtrack.hide_mask`): by assay (the store),
    and, where the channels' biosamples are known, by cell type across stores. ``labels``:
    ``(genome, store, channel) -> biosample``, the store by its name in the spec or by its folder. A channel
    without a label is hidden with its store. Returns them and a line for the log."""
    by_store, by_cell, by_assay, names, anames, known = [], [], [], {}, {}, 0
    for i, (st, c, k) in enumerate(zip(spec["stores"], table.channels, table.subs)):
        name, path = st.split(":", 1)
        by_store.append(np.full(c * k, i, dtype=np.int64))
        meta = next((json.loads(f.read_text()) for f in (Path(path) / "binned.json", Path(path) / "dense.json")
                     if f.exists()), {})
        own = meta.get("assays")
        own = own if own and len(own) == c else [f"\0store{i}"] * c       # the store's own assay per channel
        if len(set(own)) == 1 and len(spec["stores"]) == 1 and len(meta.get("ids", [])) == c:
            # one store, one assay (a liver set: two histone marks, each unique and multi-mapping): by the mark
            own = [str(x)[:-5] if str(x).endswith("multi") else str(x) for x in meta["ids"]]
        by_assay.append(np.tile(np.array([anames.setdefault(a, len(anames)) for a in own], dtype=np.int64), k))
        ids = []
        for ch in range(c):
            b = labels.get((spec["genome"], name, ch)) or labels.get((spec["genome"], Path(path).name, ch))
            known += b is not None
            ids.append(names.setdefault(b.strip().lower() if b else f"\0store{i}", len(names)))
        by_cell.append(np.tile(np.array(ids, dtype=np.int64), k))
    by_store, by_cell, by_assay = np.concatenate(by_store), np.concatenate(by_cell), np.concatenate(by_assay)
    finer = len(np.unique(by_assay)) > 1 and len(np.unique(by_store)) == 1    # one store holding several assays
    out = [by_assay if finer else by_store] + ([by_cell] if known else [])
    return out, (f"{len(np.unique(out[0]))} assay groups"
                 + (f", {len(np.unique(by_cell))} cell-type groups ({known} of {sum(table.channels)} channels "
                    f"labelled)" if known else ", no cell-type labels"))


def read_labels(files: list) -> dict:
    """``(genome, store, channel) -> biosample`` from TSV files with columns store, channel, biosample and
    optionally genome (hg38 where absent)."""
    out = {}
    for f in files:
        for r in csv.DictReader(open(f), delimiter="\t"):
            if r.get("biosample"):
                out[(r.get("genome") or "hg38", r["store"], int(r["channel"]))] = r["biosample"]
    return out


def collate(items):
    """A batch of ``Source.read`` results: codes, table, covered, and the contact targets of the windows that have
    any (:func:`kron_dna.jtrack.pad_contacts`; None when none has), and the segments of windows packed from
    short records (None for whole windows), and the between-window contacts of the windows that came with a
    partner (:func:`kron_dna.jtrack.pad_pairs`; None when none did). The table is ``[B, cells, columns]``, or,
    of windows read packed, one :class:`kron_dna.jtrack.Packed`: the full width of a drawing source is not
    built here, in host memory, but on the device when the step runs. A window given as its first three values
    alone (a test's, made by hand) gives a batch of those three."""
    x = (J.Packed.stack([i[1] for i in items]) if isinstance(items[0][1], J.Packed)
         else torch.from_numpy(np.stack([i[1] for i in items])))
    if len(items[0]) == 3:                            # windows given as (codes, table, covered) alone: those three
        return (torch.from_numpy(np.stack([i[0] for i in items])), x,
                torch.from_numpy(np.stack([i[2] for i in items])))
    seg = None if items[0][4] is None else torch.from_numpy(np.stack([i[4] for i in items]))
    return (torch.from_numpy(np.stack([i[0] for i in items])), x,
            torch.from_numpy(np.stack([i[2] for i in items])), J.pad_contacts([i[3] for i in items]), seg,
            J.pad_pairs([i[5] for i in items]))


def with_draw(read: tuple, tracks, rng: np.random.Generator, k: int, focused: float,
              counts: list | None = None, room: int | None = None, store=None, store_share: float | None = None
              ) -> tuple:
    """A window as ``Source.read`` gave it, with the tracks drawn for it (described tracks,
    :class:`kron_dna.jtrack.DescribedTracks`): the table becomes the drawn tracks' columns alone, ``covered``
    says which of those count, and the columns' numbers come last. The whole table is read first and the drawn
    columns taken from it; past this point nothing has the table's width. ``counts``, when given, gets
    ``(the draw was focused, the number of tracks drawn)`` appended, for the training log. ``room``: the
    tracks the window has room for, when that is more than the ``k`` drawn (a single-track window of a run
    that draws many: it stacks with the others, and the columns past the one track are padding). ``store``
    and ``store_share`` (--drawn-store-share): :meth:`kron_dna.jtrack.DescribedTracks.draw_flagged`'s."""
    codes, x, cov, *rest = read
    drawn, narrowed = tracks.draw_flagged(rng, k, focused, cov, store, store_share)
    if counts is not None:
        counts.append((narrowed, len(drawn)))
    xk, picked, ok = tracks.take(x, cov, drawn, k if room is None else room)
    return (codes, xk, ok, *rest, picked)


def store_tracks_of(tables: dict, desc: dict) -> dict:
    """Per described source whose table has a store that draws channels: ``[tracks]`` bool, the tracks of those
    stores, in :class:`kron_dna.jtrack.DescribedTracks`' order (a store's channels in a row, store after store).
    A source without such a store has no entry."""
    out = {}
    for n, d_ in desc.items():
        tb_ = tables[n]
        if not tb_.draws:
            continue
        at, mine = np.cumsum([0, *tb_.channels]), np.zeros(len(d_.first), dtype=bool)
        for i_ in tb_.draws:
            mine[at[i_]:at[i_ + 1]] = True
        out[n] = mine
    return out


WITHOUT_DESCRIPTIONS = "_stores_without_descriptions"      # the name's ending of a source set apart (below)


def undescribed_apart(specs: list, labelled, share: float) -> tuple[list, dict]:
    """``--undescribed-stores-share``: a source list in which every source that has stores with rows in the
    label table and stores without any is two sources. ``labelled``: the table's ``(list_source, store_key)``
    pairs. The first keeps the name, the stores with rows, and everything else of the entry (its contact maps
    too), with ``1 - share`` of the entry's share; the second, ``NAME_stores_without_descriptions``, follows it
    in the list with the other stores, the same genome, split or held-out chromosomes, ``finest`` and focus map,
    and ``share`` of the entry's share. The label table has no row under the second name, so it trains as any
    source without descriptions does: a linear map of all its columns, its own track encoder and predictor.
    ``draw``, ``draw_by`` and ``unknown`` given per store go with their stores. A source of one kind of store
    only, or without stores, is passed on as it is. Returns the list and ``{source: its stores set apart}``."""
    names, out, apart = {sp["name"] for sp in specs}, [], {}
    for sp in specs:
        stores = list(sp.get("stores") or [])
        has = [st for st in stores if (sp["name"], st.split(":", 1)[0]) in labelled]
        rest = [st for st in stores if st not in has]
        if not has or not rest:
            out.append(sp)
            continue
        twin = sp["name"] + WITHOUT_DESCRIPTIONS
        if twin in names:
            raise ValueError(f"{twin} is already a source of the list")
        own = lambda v, sts: ({k: x for k, x in v.items() if k in {st.split(":", 1)[0] for st in sts}}   # noqa: E731
                              if isinstance(v, dict) else v)
        mine = dict(sp, stores=has, share=float(sp.get("share", 1.0)) * (1.0 - share))
        other = dict(name=twin, **{k: sp[k] for k in ("genome", "split", "held_out", "finest", "focus_map",
                                                       "focus_columns") if k in sp},
                     stores=rest, share=float(sp.get("share", 1.0)) * share)
        for k in ("draw", "draw_by", "unknown"):
            if k in sp:
                mine[k], other[k] = own(sp[k], has), own(sp[k], rest)
                for d in (mine, other):
                    if not d[k] or (k == "draw_by" and not d.get("draw")):
                        del d[k]
        out += [mine, other]
        apart[sp["name"]] = [st.split(":", 1)[0] for st in rest]
    return out, apart


def collate_drawn(items):
    """:func:`collate` of windows from :func:`with_draw`, and their drawn columns ``[B, K]`` last."""
    return (*collate([i[:-1] for i in items]), torch.from_numpy(np.stack([i[-1] for i in items])))


PRED_LAYERS, PRED_HIDDEN = J.JTrackConfig.pred_layers, J.JTrackConfig.pred_hidden      # the config's defaults


def predictor_entry(pred_kind: str, pred_layers: int = PRED_LAYERS, pred_hidden: int = PRED_HIDDEN,
                    pred_width: int = 128, pred_blocks: int = 2, pred_heads: int = 4) -> dict:
    """The record's ``predictor`` entry: the kind with the settings that kind reads, so a reader of the manifest
    can confirm what a run was built with. It refuses a setting the kind does not read: ``--pred-layers`` and
    ``--pred-hidden`` are the per-cell predictor's, and a KronLSTM predictor given them would be recorded, and
    compared at a resume, with a depth it does not have."""
    if pred_kind not in ("mlp", "kronlstm"):
        raise typer.BadParameter(f"--pred-kind is mlp or kronlstm, not {pred_kind!r}")
    if pred_layers < 0 or pred_hidden < 1:
        raise typer.BadParameter("--pred-layers is 0 or more (0: one linear map) and --pred-hidden 1 or more")
    if pred_kind == "mlp":
        return dict(kind=pred_kind, layers=pred_layers, hidden=pred_hidden)
    if (pred_layers, pred_hidden) != (PRED_LAYERS, PRED_HIDDEN):
        raise typer.BadParameter("--pred-layers and --pred-hidden are --pred-kind mlp's: a kronlstm predictor "
                                 "takes --pred-width, --pred-blocks and --pred-heads")
    return dict(kind=pred_kind, width=pred_width, blocks=pred_blocks, heads=pred_heads)


def predictor_words(entry: dict) -> str:
    """The start line's description of the predictor, from the record's entry."""
    if entry["kind"] != "mlp":
        return f"{entry['blocks']} KronLSTM blocks at {entry['width']} along the window"
    if not entry["layers"]:
        return "per cell, one linear map"
    return f"per cell, {entry['layers']} hidden layer{'s' if entry['layers'] > 1 else ''} of {entry['hidden']}"


def trained_with(saved: dict, first: str) -> dict:
    """Each source's track settings as a checkpoint was trained with them, every option added since it was
    written at that option's default (:func:`kron_dna.jtrack.filled`): what a resume compares with the settings
    asked now."""
    return {n: J.filled(c_) for n, c_ in saved.get("sources", {first: saved.get("jt")}).items()}


@app.command()
def train(out: Path,
          stores_from: Path = typer.Option(None, help="a run directory: its hg38 binned track stores"),
          store: list[str] = typer.Option([], help="NAME:PATH of a track store (in place of --stores-from)"),
          sources: Path = typer.Option(None, help="a JSON list of genomes with their track stores (name, genome, "
                                                 "stores, share, split or held_out), in place of the two above: "
                                                 "each step draws one of them, each has its own track encoder "
                                                 "and its own predictor on the shared DNA encoder; sources that "
                                                 "give the same \"shares\": NAME (and have one channel layout) "
                                                 "train one track encoder and one predictor between them"),
          finest: int = typer.Option(64, help="every track store is read at its own resolution, down to this many "
                                              "bases (8: an 8-bp store keeps its 8 sub-bins per 64-base cell; 64: "
                                              "all at the cell, as the first trials). A source's own \"finest\" "
                                              "in --sources overrides it"),
          cell: int = typer.Option(64, help="bases per cell of the DNA encoder: 64 (the 64 bp full run's), 32, 16 or 8; "
                                            "a 16-base encoder has four times the cells per window, so on an "
                                            "11 GB card it takes --window 32768"),
          fuse: bool = typer.Option(False, help="the merged design: the tracks a step shows enter the DNA encoder's "
                                                "core with the DNA, and the target is the state of the hidden "
                                                "ones; whole assays or whole cell types are hidden"),
          dna_only: float = typer.Option(0.3, help="with --fuse: the share of steps that show no track at all"),
          labels: list[Path] = typer.Option([], help="with --fuse: TSV files (store, channel, biosample[, genome]) "
                                                    "naming each channel's cell type, to hide whole cell types"),
          readout_weight: float = typer.Option(0.0, help="with --fuse: weight of the readout head's loss (the "
                                                         "redesign, D15). Per cell, the DNA state answers the "
                                                         "normalised value of every track column, scored on the "
                                                         "columns the step hid alone, so the model predicts the "
                                                         "hidden cell types' measurements through its own weights "
                                                         "and no ridge is fitted afterwards. 0: no readout head"),
          grad_probe_every: int = typer.Option(0, help="with --readout-weight: every N steps, report the "
                                                     "norm of each loss term's gradient on the DNA "
                                                     "encoder's own parameters, from the same batch "
                                                     "(astra, 652182472: a term's size does not say what "
                                                     "it does to the shared encoder). Two extra backward "
                                                     "passes on that step. A diagnostic to read beside a "
                                                     "validation score, never a target to tune to. 0: off"),
          readout_cells: int = typer.Option(0, help="with --readout-weight: score the readout on this many cells "
                                                    "drawn from each window, not all of them (a table with 54,000 "
                                                    "columns answers 2,048 cells at once only on a large card). "
                                                    "0: every cell"),
          track_kind: str = typer.Option("conv", help="conv (learned) | core (merged: the tracks go through the DNA "
                                                      "encoder's own core) | kronlstm (learned: --track-layers "
                                                      "bidirectional KronLSTM blocks of its own at --track-width, "
                                                      "in place of conv's convolutions) | fixed (the control: a "
                                                      "fixed projection)"),
          track_heads: int = typer.Option(8, help="--track-kind kronlstm: heads per block (width / heads in 16..256)"),
          steps: int = 20000, window: int = 131072, batch: int = 1,
          lr: float = 2e-4, warmup: int = 500, weight_decay: float = 0.01, clip: float = 1.0,
          optimizer: str = typer.Option("adamw", help="adamw (AdamW with this loop's warm-up and cosine decay of "
                                                      "--lr, as every run so far) | schedulefree (Schedule-Free "
                                                      "AdamW, Defazio et al. 2024: --lr stays constant after the "
                                                      "method's own linear warm-up over --warmup steps, no decay; "
                                                      "evaluations and checkpoints hold its averaged weights)"),
          d_z: int = 128, track_width: int = 256, track_layers: int = 3,
          pred_kind: str = typer.Option("mlp", help="the predictor: mlp (per cell: a DNA state gives its cell's "
                                                    "track state) | kronlstm (it reads along the window: "
                                                    "--pred-blocks bidirectional KronLSTM blocks of its own at "
                                                    "--pred-width). Judge a kronlstm run on the frozen DNA states' "
                                                    "readout against its mlp twin, not on its prediction loss"),
          pred_layers: int = typer.Option(PRED_LAYERS, help="--pred-kind mlp: hidden layers of the per-cell "
                                                            "predictor (0: one linear map from the DNA state to "
                                                            "the track state)"),
          pred_hidden: int = typer.Option(PRED_HIDDEN, help="--pred-kind mlp: width of its hidden layers"),
          pred_width: int = typer.Option(128, help="--pred-kind kronlstm: the blocks' width"),
          pred_blocks: int = typer.Option(2, help="--pred-kind kronlstm: the number of blocks"),
          pred_heads: int = typer.Option(4, help="--pred-kind kronlstm: heads per block (width / heads in 16..256)"),
          focus_draws: int = typer.Option(0, help="windows drawn where genes are: for a source whose entry in "
                                          "--sources names a `focus_map` (a folder of focus_map.py; "
                                          "`focus_columns`: its columns, default label:exon), draw this many "
                                          "candidate training windows and keep one in proportion to --focus-floor "
                                          "+ its share of marked cells. 0 or 1: off, windows drawn evenly"),
          focus_floor: float = typer.Option(0.0, help="with --focus-draws: added to every candidate's share, so a "
                                            "window with nothing marked can still be kept"),
          reg_weight: float = 1.0, sadl_weight: float = 0.01, level_weight: float = 5.0, cov_weight: float = 5.0,
          pred_loss: str = typer.Option("corr", help="corr (1 - per-dimension correlation, plus --mse-weight times "
                                                 "the squared distance) | mse"),
          mse_weight: float = 0.1, stop_target: bool = False,
          pred_reads: str = typer.Option("post", help="where the predictor reads the DNA encoder: post (the core's "
                                         "states, after its final normalisation, as before) or pre (the last "
                                         "layer's output before that normalisation). The regularised embedding, "
                                         "SADL and every readout still take the states after it"),
          dna_reg: float = typer.Option(1.0, help="factor on the DNA embedding's level, correlation and shape terms "
                                                  "(0: the DNA side is held by the prediction alone)"),
          mlm_weight: float = typer.Option(0.0, help="weight of the DNA model's own masked-base loss on the steps "
                                                     "that draw a source without stores (a genome without tracks: "
                                                     "--sources entries with no \"stores\"), which is how such "
                                                     "genomes train the encoder; the decoder and the base readout "
                                                     "then train too. 0: off, and such a source is refused"),
          mlm_mask: float = typer.Option(0.15, help="--mlm-weight: the share of known bases masked"),
          contact_weight: float = typer.Option(0.0, help="weight of the contact maps' term on the steps of a source "
                                                         "that names \"contacts\" stores: a contact head on the "
                                                         "DNA states answers log1p(observed / expected) of every "
                                                         "pair of the window's contact cells the maps measured, as "
                                                         "genome-train's does. Only pairs with both ends inside "
                                                         "the window count: at 131 kb that is up to 130 kb. 0: off"),
          contact_width: int = typer.Option(64, help="--contact-weight and --pair-weight: the heads' width"),
          pair_weight: float = typer.Option(0.0, help="weight of the contacts between two windows, on the steps of "
                                                      "a source that names \"contacts_far\" stores (maps whose "
                                                      "reach is longer than a window): a second window of the same "
                                                      "chromosome is drawn within the maps' reach, the DNA encoder "
                                                      "reads it too, and a pair head answers every measured pair "
                                                      "between the two. This is how a contact past the window's "
                                                      "length reaches the model. 0: off"),
          pair_share: float = typer.Option(0.5, help="--pair-weight: the share of such a source's steps that draw "
                                                     "a second window (each costs a second pass of the encoder)"),
          pair_grad: str = typer.Option("both", help="--pair-weight: both (the term trains the encoder through "
                                                     "both windows) | first (the second window's states are "
                                                     "read without a gradient: about the memory of one window)"),
          d_model: int = 384, n_layers: int = 9,
          n_heads: int = typer.Option(8, help="memory heads per direction of each core layer"),
          head_dim: int = typer.Option(128, help="width of one memory head (16..256), whatever --d-model"),
          tiers: str = typer.Option("", help="the core's slow heads: '' (the 9-layer run's for 384 x 9, none for "
                                             "any other shape, as every run so far) | extend (layers past the "
                                             "ninth take the ninth's: a deeper twin that differs in depth) | "
                                             "window (as extend, ranges cut to --window) | none"),
          dtype: str = typer.Option("fp16", help="fp16 | bf16 | fp32 (bf16 is emulated, slow, on Turing cards)"),
          checkpoint_core: bool = typer.Option(False, help="recompute each core layer in backward (less memory)"),
          bank: int = typer.Option(16, help="earlier windows whose states (512 cells each, detached) join the "
                                            "regulariser's sample, so it tests many windows at once; 0: off"),
          describe_tracks: Path = typer.Option(None, help="described tracks (D48): a label table with one row per "
                                                          "track channel of the source list (column_labels.py "
                                                          "LIST OUT.tsv). A track is then named by a description, "
                                                          "the sum of one learned vector per field, the track "
                                                          "encoder's first layer is the mean over the tracks drawn "
                                                          "for the window of value x a map of the description, and "
                                                          "the predictor is told the mean description of what was "
                                                          "drawn. A source with no row in the table keeps the linear map of all "
                                                          "its channels. With --track-kind conv or kronlstm, "
                                                          "without --fuse"),
          draw_tracks: int = typer.Option(64, help="--describe-tracks: tracks drawn for each window among those of "
                                                   "its source that have a description, are not held out by the "
                                                   "list and are measured there (all of them when fewer)"),
          focused_draws: float = typer.Option(0.5, help="--describe-tracks: the share of windows whose drawn "
                                                        "tracks all share one tissue, or all share one assay (the "
                                                        "field at random, then a value two tracks or more have); "
                                                        "the others are drawn uniformly"),
          describe_width: int = typer.Option(64, help="--describe-tracks: the width of a description"),
          describe_hidden: int = typer.Option(128, help="--describe-tracks: the hidden width of the map from a "
                                                        "description to a track's first-layer weight; 0: a "
                                                        "linear map (the weight is then a sum over the fields)"),
          describe_fields: str = typer.Option("assay,tissue,strand,species",
                                              help="--describe-tracks: the fields a description sums, of assay, "
                                                   "tissue, strand, species and target (the protein or mark of "
                                                   "a ChIP-seq or eCLIP track, which the default leaves out)"),
          tissue_key_map: Path = typer.Option(None, help="--describe-tracks: a tab-separated file FROM, TO of "
                                                         "tissue keys (the ontology id, or the name in lower "
                                                         "case), applied when the label table is read: a track "
                                                         "whose tissue key is FROM is described, drawn and "
                                                         "focused as TO, so one tissue named two ways (GTEx by "
                                                         "name, ENCODE by ontology id) is one vector. Default: "
                                                         "none, the keys as the table gives them"),
          single_ask_share: float = typer.Option(0.0, help="--describe-tracks: the share of steps whose windows "
                                                           "each draw ONE track (by the same rule, --focused-"
                                                           "draws included), so the target is that one track's "
                                                           "state and the predictor is asked for one described "
                                                           "track, as a test asks it. The other steps draw "
                                                           "--draw-tracks. 0: never, as every run so far"),
          drawn_store_share: float = typer.Option(
              None, help="--describe-tracks, for a described source with a store that draws channels (draw in "
                         "--sources): this share of a training window's drawn tracks is taken from the channels "
                         "that store drew for the window, uniformly, and the rest from the other tracks by the "
                         "usual rule (a focused draw narrows those alone). 0.5 with --draw-tracks 64: 32 and "
                         "at most 32. A single-track window (--single-ask-share) is such a channel with this "
                         "chance. Training windows only: the held-out and calibration windows keep the usual "
                         "draw. Unset: one draw among all the tracks, as before"),
          description_vectors: Path = typer.Option(None, help="--describe-tracks: a file with one fixed vector "
                                                              "per track (make_description_vectors.py: .npz with "
                                                              "keys and vectors, and its sidecar FILE.json). A "
                                                              "track's description is then the sum of its fields' "
                                                              "vectors plus a learned linear map of its text "
                                                              "vector, centred and scaled by statistics of the "
                                                              "tracks training can draw. Default: none"),
          description_text_alone: bool = typer.Option(False, help="--description-vectors: leave every field's "
                                                                  "lookup vector out, so a track is described "
                                                                  "by its text vector alone. Default: off"),
          description_vectors_only: bool = typer.Option(False, help="--description-vectors: leave the tissue's "
                                                                    "lookup vector out of the description, so "
                                                                    "the tissue is known through the text vector "
                                                                    "alone and an unseen tissue needs no fitting "
                                                                    "(assay, strand and species keep theirs)"),
          shared_track_model: bool = typer.Option(
              False, help="--describe-tracks: ONE track encoder and ONE predictor for all described sources, in "
                          "place of one of each per source, so that a track's description alone (its species "
                          "among the fields) tells the sources' tracks apart and the predictor can be asked for a "
                          "species it never saw. Shared: every learned weight of the track encoder after the "
                          "described first layer (blocks, out_norm, out) and every weight of the predictor. Still "
                          "per source, as buffers: the columns' running statistics (inorm), desc_index, desc_sub, "
                          "desc_weight, desc_text; and the regulariser's bank of earlier windows. A source without "
                          "descriptions keeps its own encoder and predictor. The checkpoint's layout is the one "
                          "it was (track['<source>.<name>'], pred['<source>.<name>']): the shared sources' keys "
                          "of the shared parts hold the same tensors, and the checkpoint and the record say "
                          "shared_track_model: true and name shared_sources (kron_dna.jtrack.share_track_models). "
                          "Default: off, every tensor as before"),
          device: str = typer.Option("cuda", help="cuda; cpu is for the script's own test on a toy model (with "
                                                  "--dtype fp32)"),
          seed: int = 0, log_every: int = 50, eval_every: int = 500, eval_windows: int = 16,
          save_every: int = 250, keep: str = typer.Option("1000,2000,5000,10000,20000,50000", help="steps kept"),
          workers: int = 3,
          stores_exchanged: str = typer.Option("", help="on resume: stores (comma separated, STORE or SOURCE/STORE) "
                                                   "that were exchanged on purpose since the checkpoint: another "
                                                   "path or another record under the same name and channels (a "
                                                   "rebuilt or a masked store). Without it a resume on a store "
                                                   "that changed is refused"),
          undescribed_stores_share: float = typer.Option(
              None, help="--describe-tracks, for a source that has stores with rows in the label table and "
                         "stores without any (gene structure and reading frame beside the assays): the stores "
                         "without rows train as a source of their own, NAME_stores_without_descriptions, on the "
                         "same genome, split and focus map, with its own plain track encoder and predictor and "
                         "this share of the source's steps (the described stores keep the rest, with the "
                         "source's contact maps). Unset: such stores are not drawn and are no target, as before, "
                         "and the log names them")) -> None:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.init()
    elif dtype != "fp32":
        raise typer.BadParameter("--device cpu is for a test on a toy model: it takes --dtype fp32")
    torch.manual_seed(seed)
    G.LEAN_CONV = True
    if sources:
        specs = json.load(open(sources))
    else:
        one = list(store) or stores_of_run(stores_from)
        if not one:
            raise typer.BadParameter("no store: give --sources FILE, --stores-from RUN_DIR or --store NAME:PATH")
        specs = [dict(name="human", genome="hg38", stores=one, share=1.0, held_out=list(HELD))]
    if cell not in (8, 16, 32, 64):
        raise typer.BadParameter("--cell is 8, 16, 32 or 64")
    if finest < 1 or (finest < cell and cell % finest):
        raise typer.BadParameter(f"--finest must divide the encoder's {cell}-base cell")
    pred_entry = predictor_entry(pred_kind, pred_layers, pred_hidden, pred_width, pred_blocks, pred_heads)
    if pred_reads not in ("post", "pre"):
        raise typer.BadParameter(f"--pred-reads {pred_reads}: post or pre")
    apart: dict = {}                                 # --undescribed-stores-share: source -> its stores set apart
    if undescribed_stores_share is not None:
        if not describe_tracks or not 0.0 < undescribed_stores_share < 1.0:
            raise typer.BadParameter("--undescribed-stores-share goes with --describe-tracks and is a share "
                                     "strictly between 0 and 1")
        try:
            specs, apart = undescribed_apart(specs, set(J.read_track_labels(describe_tracks)),
                                             undescribed_stores_share)
        except ValueError as e:
            raise typer.BadParameter(f"--undescribed-stores-share: {e}") from e
    srcs = {sp["name"]: Source(sp, finest, window, cell) for sp in specs}
    all_names = list(srcs)
    names = [n for n in all_names if srcs[n].table is not None]          # the genomes with tracks: the JEPA's
    dna_names = [n for n in all_names if srcs[n].table is None]          # DNA alone: the masked-base term's
    genome_of = {sp["name"]: sp["genome"] for sp in specs}
    try:
        J.check_sources(len(names), len(dna_names), mlm_weight)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    focused = []
    for s_ in srcs.values():
        s_.focus_draws, s_.focus_floor = focus_draws, focus_floor
        if focus_draws > 1 and s_.focus is not None:
            focused.append(s_.name)
    if focus_draws > 1:
        if not focused:
            raise typer.BadParameter("--focus-draws is set and no source of --sources names a focus_map")
        print(f"--focus-draws {focus_draws}: training windows of {', '.join(focused)} are kept in proportion to "
              f"their focus ({focus_floor} + the map's share), of {focus_draws} candidates each", flush=True)
    desc, vocab, fields = {}, None, [f_.strip() for f_ in describe_fields.split(",") if f_.strip()]
    key_map, text_file, text_at, text_rows = None, None, None, None    # the options of 1 Jan 2027, all off by default
    if (tissue_key_map or single_ask_share or description_vectors or description_vectors_only) and not describe_tracks:
        raise typer.BadParameter("--tissue-key-map, --single-ask-share and --description-vectors go with "
                                 "--describe-tracks")
    if not 0.0 <= single_ask_share <= 1.0:
        raise typer.BadParameter("--single-ask-share is a share, in [0, 1]")
    if drawn_store_share is not None and not describe_tracks:
        raise typer.BadParameter("--drawn-store-share goes with --describe-tracks")
    if drawn_store_share is not None and not 0.0 <= drawn_store_share <= 1.0:
        raise typer.BadParameter("--drawn-store-share is a share, in [0, 1]")
    if shared_track_model and not describe_tracks:
        raise typer.BadParameter("--shared-track-model goes with --describe-tracks: without descriptions nothing "
                                 "tells the sources' tracks apart")
    if (description_vectors_only or description_text_alone) and not description_vectors:
        raise typer.BadParameter("--description-vectors-only and --description-text-alone go with --description-vectors")
    if describe_tracks:                              # which sources' tracks have descriptions, and what they are
        if fuse or readout_weight or track_kind not in ("conv", "kronlstm"):
            raise typer.BadParameter("--describe-tracks goes with --track-kind conv or kronlstm, without --fuse "
                                     "and --readout-weight")
        if draw_tracks < 1 or not 0.0 <= focused_draws <= 1.0 or describe_width < 1 or describe_hidden < 0:
            raise typer.BadParameter("--draw-tracks is 1 or more, --focused-draws in [0, 1], --describe-width 1 "
                                     "or more, --describe-hidden 0 or more")
        if not fields or set(fields) - set(J.description_of({})) or len(set(fields)) != len(fields):
            raise typer.BadParameter(f"--describe-fields: distinct names of {sorted(J.description_of({}))}")
        try:
            key_map = J.read_tissue_key_map(tissue_key_map) if tissue_key_map else None
            rows_of = J.read_track_labels(describe_tracks, key_map)
            vocab = J.TrackVocab.build((r_ for rows_ in rows_of.values() for r_ in rows_), fields)
            if description_vectors:                  # row 0 of the run's table: no vector
                keys_, text_rows, text_side = J.read_description_vectors(description_vectors)
                text_at = {k_: i_ + 1 for i_, k_ in enumerate(keys_)}
                text_rows = np.concatenate([np.zeros((1, text_rows.shape[1]), dtype=np.float32), text_rows])
            for sp in specs:
                if srcs[sp["name"]].table is None:              # a genome without tracks: nothing to describe
                    continue
                if srcs[sp["name"]].table.has_unknown:          # a value store's unknown cells: the old path
                    continue
                d_ = J.described_tracks(sp["name"], srcs[sp["name"]].table, rows_of, vocab, text_at)
                if d_.eligible.any():
                    if sp.get("shares"):
                        raise typer.BadParameter(
                            f"{sp['name']} has rows in {describe_tracks.name} and \"shares\": "
                            f"\"{sp['shares']}\" in --sources: one track encoder for sources of one channel "
                            "layout is not built for described tracks (--shared-track-model is their way)")
                    desc[sp["name"]] = d_
        except ValueError as e:
            raise typer.BadParameter(f"--describe-tracks: {e}") from e
        if not desc:
            raise typer.BadParameter(f"--describe-tracks: {describe_tracks} has no row for any source of the list")
        if [n_ for n_ in apart if n_ not in desc]:
            raise typer.BadParameter(
                f"--undescribed-stores-share: the stores of {[n_ for n_ in apart if n_ not in desc]} that have "
                "rows in the table give no track that can be drawn (all held out, or a store with unknown cells "
                "read as NaN): such a source trains whole on the linear map, so leave the option out or take "
                "the store out of the list")
    # --drawn-store-share: per described source with a store that draws channels, which of its tracks are such
    # a store's (one entry a track, DescribedTracks' order). Empty without the option: the draw as it was
    store_tracks: dict = {}
    if drawn_store_share is not None:
        store_tracks = store_tracks_of({n_: srcs[n_].table for n_ in desc}, desc)
        if not store_tracks:
            raise typer.BadParameter("--drawn-store-share: no described source of the list has a store that "
                                     "draws channels (draw in --sources)")
    dcfg = dna_recipe(d_model, n_layers, cell, n_heads, head_dim, tiers, window)
    jts = {n: J.JTrackConfig(channels=s_.table.features, stores=s_.table.names,
                             signed=s_.table.signed if any(s_.table.signed) else [], d_dna=d_model, d_z=d_z, cell=cell,
                             sub=1, track_kind=track_kind, track_width=track_width,
                             track_layers=track_layers, track_heads=track_heads, pred_kind=pred_kind, pred_width=pred_width,
                             pred_layers=pred_layers, pred_hidden=pred_hidden, pred_blocks=pred_blocks, pred_heads=pred_heads, seed=seed,
                             desc_width=describe_width if n in desc else 0, desc_fields=fields if n in desc else [],
                             desc_text=int(text_rows.shape[1]) if text_rows is not None and n in desc else 0)
           for n, s_ in srcs.items() if s_.table is not None}
    dna = G.KronGenome(dcfg).to(dev)
    dna.checkpoint_core = checkpoint_core
    try:                                              # which track encoder and predictor a source trains: its own,
        mod = J.module_names(specs, {n: jts[n].to_dict() for n in names})   # or the one its "shares" names
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    keys = list(dict.fromkeys(mod[n] for n in names))                  # the modules, in the list's order
    members = {k_: [n for n in names if mod[n] == k_] for k_ in keys}
    grouped = {k_: v for k_, v in members.items() if v != [k_]}        # "shares" in --sources: one layout, one module
    trk = torch.nn.ModuleDict({k_: J.TrackEncoder(jts[members[k_][0]]) for k_ in keys}).to(dev)   # one track encoder
    pred = torch.nn.ModuleDict({k_: J.Predictor(jts[members[k_][0]]) for k_ in keys}).to(dev)     # and one predictor
    #                                                                    per genome, or per group that shares one
    #                                       (--shared-track-model, below: one of each for the described sources,
    #                                        which are never in a group: each is its own key here)
    emb = J.Embedding(jts[names[0]]).to(dev)
    # --shared-track-model: the described sources' encoders and predictors become one (the first one's weights;
    # the others drew theirs and drop them, so every later draw is the one it would have been). Empty: off
    shared: list = J.share_track_models(trk, pred, list(desc)) if shared_track_model else []
    first = None                                     # described tracks: one first layer for every described source
    if desc:
        first = J.DescribedInput(vocab, describe_width, track_width, describe_hidden,
                                 max(d_.width for d_ in desc.values()),
                                 text=int(text_rows.shape[1]) if text_rows is not None else 0,
                                 text_only=description_vectors_only, text_alone=description_text_alone).to(dev)
        for n, d_ in desc.items():
            trk[n].describe(*d_.columns())
        if text_rows is not None:
            # the centre and the scale: over the tracks training can draw, of every described source, each once.
            # A resume loads the checkpoint's over them (the same, for the same file and table)
            text_file = dict(file=str(description_vectors), md5=md5_of(description_vectors), sidecar=text_side,
                             **first.set_text(
                text_rows, np.concatenate([d_.text[d_.eligible] for d_ in desc.values()])))
            for n, d_ in desc.items():
                trk[n].describe_text(d_.text_columns())
    if fuse and track_kind == "core":
        raise typer.BadParameter("--fuse goes with --track-kind conv or fixed")
    if grouped and (fuse or readout_weight):
        raise typer.BadParameter("\"shares\" in --sources is not built for --fuse or --readout-weight: their "
                                 "modules are one per source")
    fuser = torch.nn.ModuleDict({n: J.TrackFuse(srcs[n].table.n, d_model) for n in names} if fuse else {}).to(dev)
    if readout_weight and not fuse:
        raise typer.BadParameter("--readout-weight goes with --fuse: without it no column is hidden")
    reads = torch.nn.ModuleDict({n: J.Readout(srcs[n].table.n, d_model) for n in names}
                                if readout_weight else {}).to(dev)
    con_names = [n for n in names if srcs[n].contacts is not None] if contact_weight > 0 else []
    if contact_weight > 0 and not con_names:
        raise typer.BadParameter("--contact-weight: no source with tracks names \"contacts\" stores")
    if contact_weight < 0:
        raise typer.BadParameter("--contact-weight is 0 or more")
    from kron_dna import contacts as CT
    con_heads = torch.nn.ModuleDict({n: CT.ContactHead(d_model, contact_width, srcs[n].contacts.diagonals,
                                                       len(srcs[n].contacts.names)) for n in con_names}).to(dev)
    pair_names = [n for n in names if srcs[n].far is not None] if pair_weight > 0 else []
    if pair_weight > 0 and not pair_names:
        raise typer.BadParameter("--pair-weight: no source with tracks names \"contacts_far\" stores")
    if pair_weight < 0 or not 0.0 < pair_share <= 1.0 or pair_grad not in ("both", "first"):
        raise typer.BadParameter("--pair-weight is 0 or more, --pair-share in (0, 1], --pair-grad both or first")
    pair_heads = torch.nn.ModuleDict({n: CT.ContactPairHead(d_model, contact_width, srcs[n].far.diagonals,
                                                            len(srcs[n].far.names)) for n in pair_names}).to(dev)
    lab = read_labels(labels) if fuse else {}
    groupings, group_lines = {}, {}
    for sp in specs if fuse else []:
        if srcs[sp["name"]].table is not None:
            groupings[sp["name"]], group_lines[sp["name"]] = groupings_of(sp, srcs[sp["name"]].table, lab)
    dna.train(), trk.train(), pred.train(), emb.train(), fuser.train(), reads.train(), con_heads.train()
    pair_heads.train()
    if first is not None:
        first.train()
    probe_seq = torch.randint(0, 4, (1, 8192), device=dev)
    dna_params = used_parameters(dna, probe_seq, dtype, full=mlm_weight > 0)
    params = (dna_params + list(trk.parameters()) + list(pred.parameters()) + list(emb.parameters())
              + list(fuser.parameters()) + list(reads.parameters()) + list(con_heads.parameters())
              + list(pair_heads.parameters())
              + (list(first.parameters()) if first is not None else []))
    if optimizer not in SF.KINDS:
        raise typer.BadParameter("--optimizer is adamw or schedulefree")
    opt = SF.build(optimizer, params, lr, weight_decay, warmup)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == "fp16")
    out.mkdir(parents=True, exist_ok=True)
    step0 = 0
    stores_now, exchanged_now = J.store_identities(specs), []
    ck = out / "checkpoint.pt"
    jt_dicts = {n: jts[n].to_dict() for n in names}
    if ck.exists():
        s = torch.load(ck, map_location="cpu", weights_only=False)
        if trained_with(s, names[0]) != jt_dicts or s["dna_config"] != asdict(dcfg):
            raise typer.BadParameter(f"{ck} was trained with other settings: resume needs the same ones")
        if SF.saved_kind(s) != optimizer:               # a checkpoint from before the option: adamw
            raise typer.BadParameter(f"{ck} was trained with --optimizer {SF.saved_kind(s)}: resume needs the same")
        if draws_of((s.get("record") or {}).get("sources") or []) != draws_of(specs):
            raise typer.BadParameter(f"{ck} was trained with other drawn channels "
                                     f"({draws_of((s.get('record') or {}).get('sources') or [])}): resume needs "
                                     "the same draw, draw_by and draw_seed in --sources")
        if bool(s.get("shared_track_model")) != shared_track_model or list(s.get("shared_sources") or []) != shared:
            raise typer.BadParameter(
                f"{ck} was trained " + (f"with --shared-track-model over {s.get('shared_sources')}"
                                        if s.get("shared_track_model") else "without --shared-track-model")
                + ": resume needs the same" + (f" (now: {shared})" if shared else ""))
        if shared and J.shared_state_differs(s["track"], s["pred"], shared):
            raise typer.BadParameter(f"{ck} says its track model is shared, and the sources' weights differ: "
                                     f"{J.shared_state_differs(s['track'], s['pred'], shared)[:4]}")
        if s.get("modules", {n: n for n in names}) != mod:
            raise typer.BadParameter(f"{ck} was trained with other \"shares\" in --sources: resume needs the same")
        # a source's saved settings hold channel counts and store names, no path: a list rewritten in place on a
        # rebuilt or masked store of the same channels would resume on the other store and say nothing (21 Dec 2026)
        swapped = {x_.strip() for x_ in stores_exchanged.split(",") if x_.strip()}
        if "stores" in s:
            moved = J.store_changes(s["stores"], stores_now, swapped)
            if moved:
                raise typer.BadParameter(f"{ck} was trained on other stores: " + "; ".join(moved) + ". Name a store "
                                         "exchanged on purpose with --stores-exchanged, or start a run of its own")
            exchanged_now = [f"{a_}/{n_}" for a_, e_ in stores_now.items() for n_, v_ in e_.items()
                             if s["stores"].get(a_, {}).get(n_) not in (None, v_)]
        else:
            exchanged_now = []
            print(f"note: {ck} holds no record of its stores (older code): this resume cannot check them; from "
                  "its next save it can", flush=True)
        dna.load_state_dict(s["dna"]), trk.load_state_dict(s["track"]), pred.load_state_dict(s["pred"])
        emb.load_state_dict(s["emb"])
        if first is not None:
            # the settings above already agree, so the checkpoint has descriptions; they must be these ones
            if s["describe"]["vocab"] != vocab.to_dict():
                new = J.TrackVocab.from_dict(s["describe"]["vocab"]).missing(
                    r_ for rows_ in rows_of.values() for r_ in rows_)
                raise typer.BadParameter(f"{ck} was trained with another vocabulary of descriptions than "
                                         f"{describe_tracks} gives" + (f"; values it has no vector for: {new}"
                                                                       if new else ""))
            if (s["describe"].get("text") or None) != (first.text_record() if first.text_dim else None):
                raise typer.BadParameter(f"{ck} was trained with other description vectors (or without, or "
                                         f"with another --description-vectors-only): {s['describe'].get('text')}")
            if first.text_dim:
                mine = (first.text_mean.detach().cpu().clone(), float(first.text_scale))
            first.load_state_dict(s["describe"]["state"])
            if first.text_dim and not (torch.allclose(first.text_mean.cpu(), mine[0], atol=1e-6)
                                       and abs(float(first.text_scale) - mine[1]) <= 1e-6 * mine[1]):
                raise typer.BadParameter(f"{ck}: the centre and scale of {description_vectors} over the tracks "
                                         "training can draw are not the checkpoint's: another file or table")
            for n, d_ in desc.items():                   # the checkpoint's columns, against the table's now
                if first.text_dim and not torch.equal(trk[n].desc_text.cpu(), torch.as_tensor(d_.text_columns())):
                    raise typer.BadParameter(f"{ck}: {description_vectors} gives the tracks of {n} other rows "
                                             "than at the checkpoint")
                if any(not torch.equal(a_.cpu(), torch.as_tensor(b_).to(a_.dtype)) for a_, b_ in
                       zip((trk[n].desc_index, trk[n].desc_sub, trk[n].desc_weight), d_.columns())):
                    raise typer.BadParameter(f"{ck}: {describe_tracks} describes the tracks of {n} (or holds "
                                             "them out) otherwise than at the checkpoint")
        if fuse:
            fuser.load_state_dict(s["fuse"])
        if readout_weight:
            if "readout" not in s:
                raise typer.BadParameter(
                    f"{ck} was trained without a readout head: resume it with --readout-weight 0, or start "
                    "a run of its own")
            reads.load_state_dict(s["readout"])
        if con_names:
            if "contact" not in s:
                raise typer.BadParameter(f"{ck} was trained without a contact head: resume it with "
                                         "--contact-weight 0, or start a run of its own")
            con_heads.load_state_dict(s["contact"])
        if pair_names:
            if "pair" not in s:
                raise typer.BadParameter(f"{ck} was trained without a pair head: resume it with --pair-weight 0, "
                                         "or start a run of its own")
            pair_heads.load_state_dict(s["pair"])
        opt.load_state_dict(s["optimizer"])
        SF.to_train(opt)                              # schedulefree: saved with the averaged weights in place
        step0 = int(s["step"])
    code = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    n_par = lambda ps: sum(p.numel() for p in ps)                       # noqa: E731
    record = dict(code=code, sources=[dict(sp, channels=srcs[sp["name"]].table.n if srcs[sp["name"]].table else 0)
                                      for sp in specs], mlm_weight=mlm_weight, mlm_mask=mlm_mask,
                  contact_weight=contact_weight, contact_width=contact_width,
                  contacts={n: dict(maps=srcs[n].contacts.names, cell=srcs[n].contacts.cell,
                                    reach_cells=srcs[n].contacts.diagonals) for n in con_names},
                  pair_weight=pair_weight, pair_share=pair_share, pair_grad=pair_grad,
                  pairs={n: dict(maps=srcs[n].far.names, cell=srcs[n].far.cell, reach_cells=srcs[n].far.diagonals)
                         for n in pair_names},
                  finest=finest, cell=cell, window=window, batch=batch, steps=steps, lr=lr,
                  optimizer=optimizer,
                  weight_decay=weight_decay, clip=clip, d_z=d_z, warmup=warmup, reg_weight=reg_weight, sadl_weight=sadl_weight, level_weight=level_weight,
                  cov_weight=cov_weight, pred_loss=pred_loss, mse_weight=mse_weight,
                  dna_reg=dna_reg, stop_target=stop_target, pred_reads=pred_reads, dtype=dtype, seed=seed, bank=bank,
                  fuse=fuse, dna_only=dna_only if fuse else None, groups=group_lines,
                  focus_draws=focus_draws, focus_floor=focus_floor, focused_sources=focused,
                  described=dict(describe_tracks=str(describe_tracks), draw_tracks=draw_tracks,
                                 focused_draws=focused_draws, describe_width=describe_width,
                                 describe_hidden=describe_hidden, describe_fields=fields, vocabulary=vocab.sizes(),
                                 sources={n: d_.words() for n, d_ in desc.items()},
                                 parameters=n_par(first.parameters()),
                                 tissue_key_map=str(tissue_key_map) if tissue_key_map else None,
                                 tissue_keys_mapped=sum("tissue_key" in r_ for rows_ in rows_of.values()
                                                        for r_ in rows_) if key_map else 0,
                                 single_ask_share=single_ask_share, drawn_store_share=drawn_store_share,
                                 description_vectors=text_file,
                                 **(dict(undescribed_stores_share=undescribed_stores_share, stores_set_apart=apart)
                                    if undescribed_stores_share is not None else {})) if desc else None,
                  readout_weight=readout_weight, readout_cells=readout_cells,
                  encoder=dict(d_model=d_model, n_layers=n_layers, n_heads=n_heads, head_dim=head_dim, tiers=tiers,
                               layer_tiers=dcfg.layer_tiers),
                  track=dict(kind=track_kind, **(dict(width=track_width, layers=track_layers) if track_kind in
                                                 ("conv", "kronlstm") else {}),
                             **(dict(heads=track_heads) if track_kind == "kronlstm" else {})),
                  predictor=predictor_entry(pred_kind, pred_layers, pred_hidden, pred_width, pred_blocks,
                                            pred_heads),
                  parameters=dict(dna=n_par(dna_params), track=n_par(trk.parameters()), pred=n_par(pred.parameters())))
    if shared:                                       # off: the record is the one it was, key for key
        record.update(shared_track_model=True, shared_sources=shared)
    if exchanged_now:                                    # said in the manifest: from this step on, other stores
        record["stores_exchanged"] = exchanged_now
        print(f"--stores-exchanged: from step {step0} on, other stores under the same names: "
              + ", ".join(exchanged_now), flush=True)
    with open(out / "manifest.txt", "a") as f:
        f.write(f"code {code}, {time.strftime('%F %T')}, from step {step0}\nrecord: {json.dumps(record)}\n")
    log = open(out / "train.log", "a")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say("jepa-tracks: " + "; ".join(f"{n} ({genome_of[n]}): "
                                   f"{sum(srcs[n].table.channels)} channels ({srcs[n].table.n} columns) of "
                                   f"{len(srcs[n].table.names)} stores, share "
                                   f"{srcs[n].share:g}" for n in names)
        + "".join(f"; {n}: {len(srcs[n].contacts.names)} contact maps at {srcs[n].contacts.cell} bases, pairs up to "
                  f"{min(srcs[n].contacts.diagonals - 1, window // srcs[n].contacts.cell) * srcs[n].contacts.cell:,} "
                  f"bases apart inside a window, weight {contact_weight:g}" for n in con_names)
        + "".join(f"; {n}: {len(srcs[n].far.names)} contact maps at {srcs[n].far.cell:,} bases between two windows "
                  f"up to {(srcs[n].far.diagonals - 1) * srcs[n].far.cell:,} bases apart, on {pair_share:g} of its "
                  f"steps, weight {pair_weight:g}, gradient through {pair_grad}" for n in pair_names)
        + (f"; {len(dna_names)} genomes without tracks, share {sum(srcs[n].share for n in dna_names):g} together, "
           f"on the masked-base term at weight {mlm_weight:g} ({mlm_mask:g} of the bases masked)" if dna_names else "")
        + f"; stores read down to {finest} bases; {cell}-base cells; DNA encoder {record['parameters']['dna'] / 1e6:.1f} M, track "
          f"encoders {record['parameters']['track'] / 1e6:.2f} M ({track_kind}), predictors "
          f"{record['parameters']['pred'] / 1e6:.2f} M ("
          + predictor_words(pred_entry)
          + "), embedding linear"
        + (f", readout {sum(q_.numel() for q_ in reads.parameters()) / 1e6:.2f} M at weight {readout_weight:g}"
           + (f" on {readout_cells} cells a window" if readout_cells else "") if readout_weight else "")
        + f"; windows of {window} bases x {batch}")

    for n_, line in group_lines.items():
        say(f"merged: {n_}: {line}")
    if describe_tracks:
        say(f"described tracks: a description is {describe_width} wide, the sum over {', '.join(fields)}; the "
            f"vocabulary of {describe_tracks.name}: {vocab.words()}; {draw_tracks} tracks drawn for a window, "
            f"{focused_draws:g} of the windows on one tissue or one assay; first layer and vectors "
            f"{record['described']['parameters'] / 1e6:.2f} M, one for all described sources")
        if key_map:
            say(f"described tracks: tissue keys mapped by {tissue_key_map.name} ({len(key_map)} keys in the map): "
                f"{record['described']['tissue_keys_mapped']} tracks now share another key's tissue vector")
        if text_file:
            say(f"described tracks: text vectors of {description_vectors.name} ({text_file['sidecar']['model']}, "
                f"{text_file['sidecar']['date']}), {text_file['width']} wide, for {text_file['rows']} tracks; centred and "
                f"divided by {text_file['scale']:.4f}, both from the {text_file['training_rows']} tracks training "
                f"can draw; a description is the sum over "
                + ("the mapped text vector alone (no lookup vector of any field)" if description_text_alone else
                   ", ".join(f_ for f_ in fields if f_ != "tissue") + " and the mapped text vector (no tissue "
                   "lookup vector)" if description_vectors_only else "its fields plus the mapped text vector"))
        if single_ask_share:
            say(f"described tracks: in {single_ask_share:g} of the steps every window draws one track: the target "
                f"is that track's state and the predictor is asked for it alone")
        if drawn_store_share is not None:
            say(f"described tracks: in a training window of a source with a store that draws channels "
                f"({', '.join(store_tracks)}), {drawn_store_share:g} of the tracks drawn are that store's channels "
                f"of the window ({drawn_store_share * draw_tracks:g} of {draw_tracks}), the rest from the other "
                f"tracks; a single-track window is such a channel with that chance; held-out and calibration "
                f"windows keep the draw among all tracks")
        for n_ in names:
            say(f"described tracks: {n_}: " + (f"first layer from descriptions; {desc[n_].words()}" if n_ in desc
                                               else "the linear map of all its channels, as before (no row in "
                                                    "the table, or a store with unknown cells)"))
        for n_ in desc:
            none_ = [s_ for s_ in srcs[n_].table.names if (n_, s_) not in rows_of]
            if none_:
                say(f"described tracks: {n_}: NO ROW in the table for its stores {', '.join(none_)} "
                    f"({sum(c_ for s_, c_ in zip(srcs[n_].table.names, srcs[n_].table.channels) if s_ in none_)} "
                    f"channels): they are never drawn, so in this run they are no input of the track encoder and "
                    f"no target (--undescribed-stores-share trains them as a source of their own)")
        for n_, v_ in apart.items():
            say(f"described tracks: {n_}: its stores without a row in the table ({', '.join(v_)}) train as the "
                f"source {n_}{WITHOUT_DESCRIPTIONS} (a linear map of all their columns, its own track encoder "
                f"and predictor), on {undescribed_stores_share:g} of the steps of {n_}: share "
                f"{srcs[n_ + WITHOUT_DESCRIPTIONS].share:g} against {srcs[n_].share:g}")
    if shared:
        say(f"shared track model: one track encoder and one predictor for {len(shared)} described sources "
            f"({', '.join(shared)}); per source stay the columns' running statistics, their descriptions' "
            f"indices and the regulariser's bank"
            + (f"; with their own encoder and predictor: {', '.join(n_ for n_ in names if n_ not in shared)}"
               if len(shared) < len(names) else ""))
    for n_ in names:
        for d_ in srcs[n_].table.draws.values():
            say(f"draw: {n_}: {d_.words()}")
    for k_, v in grouped.items():
        say(f"shared: {k_}: one track encoder and one predictor for {len(v)} sources ({', '.join(v[:4])}"
            + (", ..." if len(v) > 4 else "") + ")")

    def save(path: Path, with_opt: bool) -> None:
        state = dict(dna_config=asdict(dcfg), jt=jt_dicts[names[0]], sources=jt_dicts, dna=dna.state_dict(),
                     track=trk.state_dict(), pred=pred.state_dict(), emb=emb.state_dict(), step=int(step),
                     record=record, stores=stores_now)
        if grouped:                                   # source -> the name of its modules in "track" and "pred"
            state["modules"] = mod
        if shared:                                    # kron_dna.jtrack.share_track_models: the layout
            state.update(shared_track_model=True, shared_sources=shared)
        if fuse:
            state["fuse"] = fuser.state_dict()
        if first is not None:                         # the vocabulary with the vectors: what each one stands for
            state["describe"] = J.described_state(first)
        if readout_weight:
            state["readout"] = reads.state_dict()
        if con_names:
            state["contact"] = con_heads.state_dict()
        if pair_names:
            state["pair"] = pair_heads.state_dict()
        if with_opt:
            state["optimizer"] = opt.state_dict()
        tmp = Path(str(path) + ".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    core = lambda cells: J.core_states(dna, cells)                      # noqa: E731

    def track_states(n: str, x, cov, normalised: bool = False, drawn=None, observed=None):
        """``drawn`` (described tracks): the columns ``x`` holds, ``[B, K]``; ``cov`` is then theirs.
        ``observed`` (a source that draws channels, its table at full width): the channels each row measured."""
        more = dict(drawn=drawn.to(dev), first=first) if drawn is not None else dict(observed=observed)
        if track_kind in ("core", "kronlstm"):                # KronLSTM blocks: in the run's precision
            with autocast_of(dtype):
                return trk[mod[n]](x.to(dev), cov.to(dev), core=core if track_kind == "core" else None,
                                   normalised=normalised, **more)
        return trk[mod[n]](x.to(dev), cov.to(dev), normalised=normalised, **more)

    def batch_of(n: str, reads_: list, rng: np.random.Generator, counts: list | None = None, single: bool = False,
                 training: bool = False):
        """A batch of a source's windows; where its tracks are described, each with its own draw of them
        (``counts``: :func:`with_draw`'s). ``single``: one track a window (--single-ask-share), in the room of
        --draw-tracks. ``training``: a training batch, whose draw follows --drawn-store-share where the source
        has a store that draws channels (the held-out and calibration batches keep the draw among all tracks)."""
        if n not in desc:
            return collate(reads_)
        more = (dict(store=store_tracks[n], store_share=drawn_store_share)
                if training and n in store_tracks else {})
        if single:
            return collate_drawn([with_draw(r_, desc[n], rng, 1, focused_draws, counts, room=draw_tracks, **more)
                                  for r_ in reads_])
        return collate_drawn([with_draw(r_, desc[n], rng, draw_tracks, focused_draws, counts, **more)
                              for r_ in reads_])

    vrng = np.random.default_rng(10_000 + seed)
    per = max(1, eval_windows // len(keys))
    val: dict = {}
    val_single: dict = {}                             # --single-ask-share: the same held-out windows, one fixed
    srng = np.random.default_rng(20_000 + seed)       # track each, from a generator of their own (vrng goes on
    for k_ in keys:                                   # as without the option)
        # fixed held-out windows per genome (none: it has no held-out part);
        if k_ in grouped:                             # of a group's module: one window each of a few of its genomes
            drawn = [(n, srcs[n].draw(vrng, train=False)) for n in J.spread(members[k_], max(per, 4))]
        else:
            drawn = [(k_, srcs[k_].draw(vrng, train=False)) for _ in range(per)]
        val[k_] = []
        for n, o in drawn:
            if o is None:
                continue
            # a drawing source: its own fixed draw; with far maps: a held-out partner window
            read_ = srcs[n].read(o, False, packed=True,
                                 partner=srcs[n].partner(vrng, o, train=False) if n in pair_names else None)
            val[k_].append((n, batch_of(n, [read_], vrng)))                        # described: one fixed draw each
            if single_ask_share and n in desc:
                val_single.setdefault(n, []).append(batch_of(n, [read_], srng, single=True))
            del read_
    val_dna = []                                      # up to 16 fixed held-out windows of the genomes without tracks
    for n in dna_names:
        o = srcs[n].draw(vrng, train=False) if len(val_dna) < 16 else None
        if o is not None:
            it_ = collate([srcs[n].read(o, False)])
            val_dna.append((it_[0], it_[4]))
    cal: dict = {}      # described sources: a batch of drawn calibration windows each
    if step0 == 0:      # a fresh run: both states start at spread 1, where the regulariser has a gradient
        with torch.no_grad():
            for i, k_ in enumerate(keys):
                n = members[k_][0]
                if k_ in grouped:                     # one calibration for the group: a window each of 8 of its genomes
                    offs = [(m_, srcs[m_].draw(vrng)) for m_ in J.spread(members[k_], 8)]
                else:
                    offs = [(n, srcs[n].draw(vrng)) for _ in range(8)]
                offs = [(m_, o) for m_, o in offs if o is not None]
                reads0 = [srcs[m_].read(o, False, packed=True) for m_, o in offs]
                items = [collate([r_]) for r_ in reads0]
                # a drawing source's windows come packed: two of them at full width, on the device. A described
                # source never needs that width (its first layer is scaled on drawn windows, below)
                x0 = None if n in desc else torch.cat([J.dense_of(it[1], dev) for it in items[:2]])
                cov0 = torch.cat([it[2] for it in items[:2]])
                cells0 = None
                if srcs[n].table.has_unknown:           # unknown cells read 0, the known cells' mean
                    if not srcs[n].table.draws:         # (a drawing source's statistics come from whole())
                        items = [(it[0], J.split_known(it[1])[0], *it[2:]) for it in items]
                    x0, kn0 = J.split_known(x0)
                    cells0 = kn0.any(-1) if srcs[n].table.all_sparse else None
                # the track channels' genome statistics, a window at a time
                if srcs[n].table.draws:
                    # every channel's, from the windows read whole (the eight draws above hold few of a large
                    # store's channels), 512 cells at a time; a channel a window does not measure is left out
                    def whole(k_=k_, offs=offs):
                        for m_, o in offs:
                            _, xa, ca, *_ = srcs[m_].read(o, False, every=True)
                            xa, ca = torch.from_numpy(xa), torch.from_numpy(ca)
                            if srcs[m_].table.has_unknown:
                                xa = J.split_known(xa)[0]
                            for a_ in range(0, xa.shape[0], 512):
                                yield trk[k_].features(xa[a_:a_ + 512].to(dev)), ca
                    set_ = trk[k_].inorm.calibrate_observed(whole())
                    say(f"start: {k_}: statistics of {set_} of {srcs[n].table.n} columns from {len(offs)} windows "
                        "read whole")
                else:
                    trk[k_].inorm.calibrate_from(trk[k_].features(it[1].to(dev)) for it in items)
                if i == 0:
                    with autocast_of(dtype):
                        f_emb = J.unit_scale_(emb.out, emb(J.dna_states(dna, items[0][0].to(dev))))
                if n in desc:                         # its first layer is the run's: scaled below, for all at once
                    cal[n] = batch_of(n, reads0, vrng)
                    if i == 0:
                        say(f"start: DNA embedding scaled by {f_emb:.2f} to spread 1")
                    del reads0, items, x0, cov0, cells0
                    continue
                if track_kind == "fixed":
                    f_trk = 1.0
                else:
                    z0 = track_states(n, x0[:2], cov0[:2],
                                      observed=cov0[:2].to(dev) if srcs[n].table.draws else None)[1]
                    f_trk = J.unit_scale_(trk[k_].out, z0 if cells0 is None else z0[cells0[:2].to(dev)])
                say(f"start: {k_}: track state scaled by {f_trk:.2f} to spread 1"
                    + (f"; DNA embedding by {f_emb:.2f}" if i == 0 else ""))
                del reads0, items, x0, cov0, cells0
            if cal:
                # the described first layer: the spread per unit of its output on each source's drawn windows,
                # brought to the old first layer's at its start (J.FIRST_STD), once for all sources (weighted by
                # how often a step draws each); then each described encoder's state to spread 1, as above
                at_ = {k_: J.unit_spread(trk[k_].first_layer(it[1].to(dev), it[-1].to(dev), it[2].to(dev), first))
                       for k_, it in cal.items()}
                w_ = np.array([srcs[k_].share for k_ in cal])
                f_first = first.scale_to_(float((np.array([at_[k_] for k_ in cal]) * w_).sum() / w_.sum()))
                say(f"start: described first layer scaled by {f_first:.2f} to spread {J.FIRST_STD:.3f} per unit on "
                    f"{draw_tracks} drawn tracks (before: " + ", ".join(f"{k_} {v_:.3f}" for k_, v_ in at_.items()) + ")")
                if shared:                            # one map to the shared space: scaled once, for all
                    f_trk, at_ = J.unit_scale_shared_(
                        trk[shared[0]].out,
                        [track_states(k_, it[1][:2], it[2][:2], drawn=it[-1][:2])[1] for k_, it in cal.items()],
                        [srcs[k_].share for k_ in cal])
                    say(f"start: the shared track encoder's state scaled by {f_trk:.2f} to spread 1 on average "
                        f"over its sources, each by its share (before: "
                        + ", ".join(f"{k_} {v_:.3f}" for k_, v_ in zip(cal, at_)) + ")")
                for k_, it in cal.items() if not shared else ():
                    f_trk = J.unit_scale_(trk[k_].out, track_states(k_, it[1][:2], it[2][:2], drawn=it[-1][:2])[1])
                    say(f"start: {k_}: track state scaled by {f_trk:.2f} to spread 1")
                cal.clear()
    q: queue.Queue = queue.Queue(maxsize=4 * max(workers, 1))
    stop = threading.Event()
    # a described source with a store that draws channels: the store's draw comes first, the tracks are drawn
    # among what the window then measures. Counted for the log: how many of a window's tracks are that store's,
    # and how many of them are held out in the label table or masked in the store's record (must stay 0)
    store_cols, held_cols = {}, {}
    for n in desc:
        tb_ = srcs[n].table
        if not tb_.draws:
            continue
        held_cols[n] = desc[n].held_columns()
        store_cols[n] = np.zeros(tb_.n, dtype=bool)
        for i_, d_ in tb_.draws.items():
            lo_, c_, k_ = tb_.starts[i_], tb_.channels[i_], tb_.subs[i_]
            store_cols[n][lo_:lo_ + c_] = True                       # a track's first sub-bin: one per track
            for s_ in range(k_):
                held_cols[n][lo_ + s_ * c_:lo_ + (s_ + 1) * c_] |= d_.masked

    def tally_of(n: str, batch_) -> tuple | None:
        """``(windows, tracks of the drawing stores among the drawn, held-out columns among the drawn)``."""
        if n not in store_cols:
            return None
        cols_, ok_ = batch_[-1].numpy(), batch_[2].numpy()
        return (len(cols_), int((store_cols[n][cols_] & ok_).sum()), int((held_cols[n][cols_] & ok_).sum()))
    shares = np.array([srcs[n].share for n in all_names], dtype=np.float64)
    shares = shares / shares.sum()

    def feeder(k: int) -> None:
        rng = np.random.default_rng([seed, step0, k])
        while not stop.is_set():
            n = all_names[int(rng.choice(len(all_names), p=shares))]
            offs = [o for o in (srcs[n].draw(rng) for _ in range(batch)) if o is not None]
            if not offs:
                continue
            counts: list = []                          # described tracks: (focused, tracks drawn) per window
            # a single-track step: every window of the batch draws one track. Counted apart in the log
            # ("single"), so the mean number drawn in the other steps stays what it was
            single = bool(single_ask_share and n in desc and rng.random() < single_ask_share)
            want_pair = n in pair_names and rng.random() < pair_share
            # the worker's generator also draws a drawing source's channels (before the described draw among
            # the tracks the window then measures); a source that draws none takes no number from it
            reads_ = [srcs[n].read(o, bool(rng.integers(2)), rng, packed=True,
                                   partner=srcs[n].partner(rng, o) if want_pair else None) for o in offs]
            if single:
                item = (n, batch_of(n, reads_, rng, single=True, training=True), [("single", 1)] * len(offs))
            else:
                item = (n, batch_of(n, reads_, rng, counts, training=True), counts)
            item = (*item, tally_of(n, item[1]))
            del reads_
            while not stop.is_set():
                try:
                    q.put(item, timeout=1.0)
                    break
                except queue.Full:
                    pass

    for k in range(max(workers, 1)):
        threading.Thread(target=feeder, args=(k,), daemon=True).start()

    bank_dna: list = []
    bank_trk: dict = {k_: [] for k_ in keys}          # per track encoder: its own states

    def forward(n, codes, x, cov, con=None, seg=None, pair=None, drawn=None, gen_=None, diagnostics=False,
                train_step=False, vis=None):
        """``vis`` (merged design): the columns this step shows. They enter the core with the DNA; the target
        is the track state of the others. None, or nothing shown: DNA alone predicts every track.
        With a readout head, the DNA states also answer the hidden columns' own values (:class:`J.Readout`),
        and that loss is added here.
        ``drawn`` (described tracks): the columns ``x`` holds; the target is the state of those tracks, and the
        predictor is asked for it by their mean description."""
        ask = trk[n].asked(drawn.to(dev), cov.to(dev), first) if drawn is not None else None
        v = torch.from_numpy(vis).to(dev) if vis is not None and bool(vis.any()) else None
        # a drawing source's windows come packed (the columns read, with their indices): the full width is laid
        # out here, on the device, the same numbers a worker stacked in host memory before; any other table
        # is the tensor it was
        x = J.dense_of(x, dev)
        # a source that draws channels: ``cov`` is per step (measured in the window and drawn for it). The
        # running statistics follow those columns alone, and a row is shown only what it read
        obs = cov.to(dev) if srcs[n].table.draws and drawn is None else None
        if v is not None and obs is not None:
            v = v.unsqueeze(0) & obs
            v = v if bool(v.any()) else None
        kn = cells_ = None
        if srcs[n].table.has_unknown:            # a value store: NaN where nothing is known, per cell and column
            x, kn = J.split_known(x)
            kn = kn.to(dev)
            cells_ = kn.any(-1) if srcs[n].table.all_sparse else None
        xn = None
        if v is not None or readout_weight:
            with torch.no_grad():                  # once a step: ``normalised`` follows the running statistics
                xn = trk[mod[n]].normalised(x.to(dev), obs)
            x = None                               # read through ``xn`` from here on
        if v is not None:
            with autocast_of(dtype):
                hp = J.dna_states(dna, codes.to(dev), extra=fuser[n](xn, v), norm=False)
                hd = dna.core_norm(hp)
                zp, ed = pred[mod[n]](hp if pred_reads == "pre" else hd), emb(hd)
            ht, zt = track_states(n, xn, cov.to(dev) & ~v, normalised=True)
        elif xn is not None:
            with autocast_of(dtype):
                hp = J.dna_states(dna, codes.to(dev), norm=False)
                hd = dna.core_norm(hp)
                zp, ed = pred[mod[n]](hp if pred_reads == "pre" else hd), emb(hd)
            ht, zt = track_states(n, xn, cov.to(dev), normalised=True)
        else:
            with autocast_of(dtype):
                hp = J.dna_states(dna, codes.to(dev), norm=False)
                hd = dna.core_norm(hp)
                zp, ed = pred[mod[n]](hp if pred_reads == "pre" else hd, ask), emb(hd)
            ht, zt = track_states(n, x, cov, drawn=drawn, observed=obs)
            x = None
        use = train_step and bank > 0
        out_ = J.jtrack_loss(hd, ed, zp, ht, zt, reg_weight=reg_weight, sadl_weight=sadl_weight,
                             level_weight=level_weight, cov_weight=cov_weight, pred_loss=pred_loss,
                             mse_weight=mse_weight, dna_reg=dna_reg,
                             learned_target=track_kind != "fixed", stop_target=stop_target, generator=gen_,
                             diagnostics=diagnostics, bank_dna=torch.cat(bank_dna) if use and bank_dna else None,
                             bank_trk=torch.cat(bank_trk[mod[n]]) if use and bank_trk[mod[n]] else None, cells=cells_)
        if train_step and bank > 0:                    # this batch's states, for the next steps' regulariser
            with torch.no_grad():
                for b_ in range(zp.shape[0]):
                    if cells_ is None:
                        pick = torch.randperm(zp.shape[1], device=dev)[:512]
                    else:                              # only the cells that carry the loss are the population
                        at_ = cells_[b_].nonzero().squeeze(1)
                        pick = at_[torch.randperm(len(at_), device=dev)[:512]]
                    bank_dna.append(ed[b_, pick].detach().float())
                    bank_trk[mod[n]].append(zt[b_, pick].detach().float())
                del bank_dna[:-bank], bank_trk[mod[n]][:-bank]
        if n in con_heads and con is not None:         # the window's measured pairs, on the same DNA states
            with autocast_of(dtype):
                c_, cparts = J.contact_term(con_heads[n], hd, con[0], con[1])
            total_, parts_ = out_
            parts_.update(cparts)
            out_ = (total_ + contact_weight * c_, parts_)
            parts_["total"] = float(out_[0].detach())
        if n in pair_heads and pair is not None:       # a second window of the chromosome: the contacts between
            with autocast_of(dtype):
                with torch.set_grad_enabled(pair_grad == "both" and torch.is_grad_enabled()):
                    hb = J.dna_states(dna, pair[0].to(dev))
                p_, pparts = J.pair_term(pair_heads[n], hd, hb, pair[1], pair[2], pair[4], pair[3])
            total_, parts_ = out_
            parts_.update(pparts)
            out_ = (total_ + pair_weight * p_, parts_)
            parts_["total"] = float(out_[0].detach())
        if readout_weight:
            # the columns this step hid and the genome measures: never one the model was given as an input
            scored = J.scored_columns(cov.to(dev), v, trk[mod[n]].sub)
            pick = (torch.randperm(hd.shape[1], device=dev)[:readout_cells]
                    if readout_cells and hd.shape[1] > readout_cells else None)
            with autocast_of(dtype):
                answer = reads[n](hd if pick is None else hd[:, pick])
            r_ = J.readout_loss(answer, xn if pick is None else xn[:, pick], scored,
                                known=None if kn is None else kn if pick is None else kn[:, pick])
            total_, parts_ = out_
            parts_["readout"] = float(r_.detach())
            parts_["readout_columns"] = float(scored.sum()) / max(scored.shape[0], 1)
            out_ = (total_ + readout_weight * r_, parts_)
            parts_["total"] = float(out_[0].detach())
            if train_step and grad_probe_every and step % grad_probe_every == 0:
                # through the same scaling the real backward uses: unscaled fp16 backward underflows small
                # gradients to zero, which would read as "this term does nothing" when it is the probe at fault
                s_ = float(scaler.get_scale()) if dtype == "fp16" else 1.0
                g_ = J.grad_norms(dict(jepa=total_ * s_, readout=readout_weight * r_ * s_), dna_params)
                parts_["grad_jepa"], parts_["grad_readout"] = g_["jepa"] / s_, g_["readout"] / s_
        return out_

    def mlm_step(codes, gen_=None, seg=None):
        """A step on a genome without tracks: the DNA model's masked-base loss, weighted. ``seg``: the segments of
        a window packed from short records."""
        with autocast_of(dtype):
            l_, k_ = J.masked_base_term(dna, codes.to(dev), mlm_mask, gen_, seg)
        return mlm_weight * l_, dict(total=float(mlm_weight * l_.detach()), mlm=float(l_.detach()), mlm_bases=float(k_))

    def evaluate() -> dict:
        dna.eval(), trk.eval(), pred.eval(), emb.eval(), fuser.eval(), reads.eval(), con_heads.eval()
        pair_heads.eval()
        if first is not None:
            first.eval()
        g = torch.Generator(device=dev).manual_seed(seed)
        acc: dict = {}
        with torch.no_grad():
            for codes_, seg_ in val_dna:
                acc.setdefault("mlm", []).append(mlm_step(codes_, g, seg_)[1]["mlm"])
            for key in keys:
                for n, item in val[key]:
                    _, p = forward(n, *item, gen_=g, diagnostics=True)
                    for k_, v in p.items():
                        acc.setdefault(k_, []).append(v)
                        if k_ == "corr":
                            acc.setdefault(f"corr_{key}", []).append(v)
                for n in members[key]:
                    for item in val_single.get(n, []):    # --single-ask-share: one track asked, as a test asks
                        _, p = forward(n, *item, gen_=g, diagnostics=True)
                        acc.setdefault("pred_single", []).append(p["pred"])
                        acc.setdefault("corr_single", []).append(p["corr"])
        dna.train(), trk.train(), pred.train(), emb.train(), fuser.train(), reads.train(), con_heads.train()
        pair_heads.train()
        if first is not None:
            first.train()
        return {k_: float(np.nanmean(v)) if k_ in ("contact_r", "pair_r") else float(np.mean(v))
                for k_, v in acc.items()}

    keep_at = {int(s) for s in keep.split(",") if s}
    mfile = out / "metrics.csv"
    fields = None
    acc: dict = {}
    seen = {k_: 0 for k_ in keys}
    seen_dna = 0
    t0, t_data, t_step = time.time(), 0.0, 0.0
    sig = torch.Generator(device=dev).manual_seed(seed + 1 + step0)
    hide_rng = np.random.default_rng([seed, step0, 999])
    shown = [0, 0.0]                                  # steps that showed tracks, and the summed share of columns
    drew = {True: [0, 0], False: [0, 0], "single": [0, 0]}   # described tracks, since the last log line: focused
    #                                    and uniform draws, each [windows, tracks drawn]; single-track windows apart

    of_store = [0, 0, 0]       # windows of described sources that draw channels, their tracks of those stores
    #                            among the drawn, and held-out or masked columns among the drawn (0, or a fault)

    def drew_words(k_: bool) -> str:
        return f"{drew[k_][1] / drew[k_][0]:.1f} ({drew[k_][0]} windows)" if drew[k_][0] else "none"

    peak_gb = lambda: torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0     # noqa: E731
    step = step0
    for step in range(step0 + 1, steps + 1):
        ta = time.time()
        n, item, counts, tally = q.get()
        tb = time.time()
        if tally is not None:
            for j_, v_ in enumerate(tally):
                of_store[j_] += v_
        for narrowed, tracks_ in counts:
            drew[narrowed][0] += 1
            drew[narrowed][1] += tracks_
        SF.set_rate(opt, optimizer, lr, step, warmup, steps)     # adamw: warm-up and cosine; schedulefree: none
        if srcs[n].table is None:                     # a genome without tracks: the masked-base term alone
            loss, parts = mlm_step(item[0], sig, item[4])
        else:
            if fuse and srcs[n].table.draws:           # hidden and shown among the columns this step read
                vis = J.hide_mask(groupings[n], hide_rng, dna_only, present=item[2].any(0).numpy())
            else:
                vis = J.hide_mask(groupings[n], hide_rng, dna_only) if fuse else None
            if vis is not None:
                shown[0] += bool(vis.any())
                shown[1] += float(vis.mean())
            loss, parts = forward(n, *item, gen_=sig, train_step=True, vis=vis)
        if not torch.isfinite(loss):
            say(f"step {step}: the loss is not finite on {n} ({parts}); stopping")
            raise typer.Exit(2)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, clip)
        scaler.step(opt)
        scaler.update()
        t_data += tb - ta
        t_step += time.time() - tb
        if n in mod:
            seen[mod[n]] += 1
        else:
            seen_dna += 1
        for k_, v in parts.items():
            acc.setdefault(k_, []).append(v)
        if step % log_every == 0 or step == steps:
            row = dict(step=step, phase="train", **{k_: float(np.mean(v)) for k_, v in acc.items()})
            m = len(acc["total"])
            nan = float("nan")                        # a term no step of this stretch had (all on DNA-only genomes)
            say(f"step {step}: training, loss {row['total']:.4f} (pred {row.get('pred', nan):.4f}; DNA embedding/track state: "
                f"reg {row.get('reg_dna', nan):.5f}/{row.get('reg_trk', nan):.5f}, level "
                f"{row.get('level_dna', nan):.3f}/{row.get('level_trk', nan):.3f}, cov "
                f"{row.get('cov_dna', nan):.3f}/{row.get('cov_trk', nan):.3f}, sadl "
                f"{row.get('sadl_dna', 0):.4f}/{row.get('sadl_trk', 0):.4f}), {t_step / m:.2f} s a step + "
                f"{t_data / m:.2f} s waiting for data, {peak_gb():.1f} GB peak"
                + (f"; tracks shown in {shown[0]} of {step - step0} steps, {shown[1] / max(step - step0, 1):.2f} "
                   f"of the columns on average" if fuse else "")
                + (f"; readout {row['readout']:.4f} on {row['readout_columns']:.0f} hidden columns"
                   if readout_weight and "readout" in row else "")
                + (f"; tracks drawn per window, of at most {draw_tracks}: focused draws {drew_words(True)}, "
                   f"uniform draws {drew_words(False)}"
                   + (f"; single-track windows {drew['single'][0]}" if single_ask_share else "") if desc else "")
                + (f"; of the tracks drawn, those of stores that draw channels: "
                   f"{of_store[1] / max(of_store[0], 1):.2f} a window ({of_store[0]} windows, single-track ones "
                   f"counted), held out or masked among the drawn columns {of_store[2]}" if store_cols else "")
                + (f"; masked bases {row['mlm']:.4f} nats on {len(acc['mlm'])} steps of genomes without tracks"
                   if "mlm" in row else "")
                + (f"; contacts {row['contact']:.4f} on {len(acc['contact'])} steps" if "contact" in row else "")
                + (f"; between two windows {row['pair']:.4f} on {len(acc['pair'])} steps" if "pair" in row else "")
                + ("" if len(all_names) == 1 else "; steps " + ", ".join(f"{k_} {v}" for k_, v in seen.items())
                   + (f", without tracks {seen_dna}" if dna_names else "")))
            acc, t_data, t_step = {}, 0.0, 0.0
            drew = {True: [0, 0], False: [0, 0], "single": [0, 0]}
            of_store = [0, 0, 0]
            rows = [row]
            if step % eval_every == 0 or step == steps:
                with SF.averaged(opt):                # schedulefree: the averaged weights are evaluated
                    ev = evaluate()
                rows.append(dict(step=step, phase="held-out", **ev))
                say(f"step {step}: held-out pred {ev['pred']:.4f}, correlation {ev['corr']:.3f}"
                    + ("" if len(keys) == 1 else " (" + ", ".join(f"{k_} {ev[f'corr_{k_}']:.3f}" for k_ in keys
                                                                    if f"corr_{k_}" in ev) + ")")
                    + f", explained {ev['r2']:.3f}; rank DNA "
                    f"{ev['rank_dna']:.1f} of {d_model}; of {d_z}: embedding {ev['rank_emb']:.1f}, prediction "
                    f"{ev['rank_pred']:.1f}, track {ev['rank_trk']:.1f}; smallest std embedding "
                    f"{ev['std_min_emb']:.3f}, track {ev['std_min_trk']:.3f}; sample share DNA "
                    f"{ev['share_dna']:.3f}, track {ev['share_trk']:.3f}"
                    + (f"; readout {ev['readout']:.4f} (DNA alone, every measured column)" if readout_weight
                       else "")
                    + (f"; one track asked alone: pred {ev['pred_single']:.4f}, correlation "
                       f"{ev['corr_single']:.3f}" if "corr_single" in ev else "")
                    + (f"; masked bases {ev['mlm']:.4f} nats on {len(val_dna)} held-out windows of genomes "
                       f"without tracks" if "mlm" in ev else "")
                    + (f"; contacts: squared error {ev['contact']:.4f}, Pearson {ev['contact_r']:.3f} over pairs two "
                       f"or more cells apart (higher is better)" if "contact" in ev else "")
                    + (f"; contacts between two windows: squared error {ev['pair']:.4f}, Pearson {ev['pair_r']:.3f} "
                       f"(higher is better)" if "pair" in ev else ""))
            if fields is None:
                fields = (["step", "phase", "total", "pred", "mse", "corr", "reg_dna", "reg_trk", "level_dna",
                           "level_trk", "cov_dna", "cov_trk", "sadl_dna", "sadl_trk", "demand_dna", "supply_dna",
                           "demand_trk", "supply_trk", "r2", "rank_dna", "rank_emb", "rank_pred", "rank_trk",
                           "share_dna", "share_trk", "std_min_emb", "std_min_trk", "std_mean_trk",
                           "readout", "readout_columns", "grad_jepa", "grad_readout", "mlm", "mlm_bases", "contact",
                           "contact_pairs", "contact_r", "pair", "pair_pairs", "pair_r"]
                          + [f"corr_{k_}" for k_ in keys]
                          + (["pred_single", "corr_single"] if single_ask_share else []))
                if not mfile.exists():
                    csv.DictWriter(open(mfile, "w", newline=""), fields).writeheader()
            with open(mfile, "a", newline="") as f:
                w = csv.DictWriter(f, fields, extrasaction="ignore")
                for r in rows:
                    w.writerow(r)
        if step % save_every == 0 or step == steps or step in keep_at:
            with SF.averaged(opt):                    # schedulefree: the averaged weights are saved
                save(ck, True)
                if step in keep_at:
                    save(out / f"checkpoint-step{step}.pt", False)
    stop.set()
    say(f"done: {steps} steps, {(time.time() - t0) / 3600:.2f} h this session")


# ------------------------------------------------------------------------------------------------------------ probe

def load_dna(path: str, fresh: bool, dev):
    """``(model, cell bases, step, kind)``: the DNA encoder of a JEPA checkpoint, or a ``genome-train`` model (its
    core states are read). ``fresh``: the same architecture with newly drawn weights."""
    s = torch.load(path, map_location="cpu", weights_only=False)
    if "jt" in s:
        model = G.KronGenome(G.KronGenomeConfig(**s["dna_config"]))
        if not fresh:
            model.load_state_dict(s["dna"])
        return model.to(dev).eval(), 2 ** model.config.n_down, int(s["step"]), "jepa"
    if fresh:
        cfg = s["config"]
        model = G.KronGenome(cfg if not isinstance(cfg, dict) else G.KronGenomeConfig(**cfg))
    else:
        model, s = G.load_checkpoint(path)
    return model.to(dev).eval(), 2 ** model.config.n_down, int(s.get("step", -1)), "supervised"


def _solve(xs: torch.Tensor, yc: torch.Tensor, alpha: float) -> torch.Tensor:
    """Ridge weights from standardised ``xs`` ``[N, d]`` to centred ``yc`` ``[N, T]``; the strength is ``alpha``
    times the mean diagonal of xs'xs."""
    xtx = xs.T @ xs
    lam = alpha * xtx.diagonal().mean()
    return torch.linalg.solve(xtx + lam * torch.eye(xtx.shape[0], device=xs.device, dtype=xs.dtype), xs.T @ yc)


def pooled_pearson(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Per track, Pearson of ``p`` and ``t`` ``[N, T]`` over all rows."""
    p, t = p - p.mean(0), t - t.mean(0)
    return (p * t).sum(0) / (p.norm(dim=0) * t.norm(dim=0)).clamp_min(1e-12)


@app.command()
def probe(out: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT"),
          untrained: list[str] = typer.Option([], help="LABEL=CHECKPOINT: that architecture with fresh weights"),
          context: int = typer.Option(131072, help="bases given to the model, centred on each 131 kb window"),
          pre_norm: bool = typer.Option(False, help="read the last DNA layer's output before the core's final "
                                                    "normalisation, in place of the states after it"),
          against: str = typer.Option("", help="a label: paired differences to it"),
          dtype: str = "fp16", draws: int = 1000, seed: int = 0) -> None:
    dev = torch.device("cuda")
    torch.cuda.init()
    b = bench()
    win = pl.read_csv(f"{b}/v21/trackeval/windows.csv").to_dicts()
    ids = json.load(open(f"{b}-build/track24/first-framep.json"))
    held, names = ids["windows"], ids["tracks"]
    trows = list(csv.DictReader(open(f"{b}/v21/trackeval/tracks.csv")))
    chan = {r["file_id"]: int(r["channel"]) for r in trows}
    assay = np.array([{r["file_id"]: r["assay"] for r in trows}[n] for n in names])
    target = torch.from_numpy(np.log1p(np.load(f"{b}/track24/target_128bp.npy")[:, :, [chan[n] for n in names]]
                                       .astype(np.float32)))                    # [96, 1024, 24]
    fit = [i for i in range(len(win)) if i not in set(held)]
    dev_w = fit[::5]
    tr_w = [i for i in fit if i not in set(dev_w)]
    gen = Genome()
    flank = (context - 131072) // 2
    if flank < 0 or flank % 128:
        raise typer.BadParameter("--context must be 131072 plus a multiple of 256")
    res, per_window = {}, {}
    for spec, fresh in [(c, False) for c in checkpoints] + [(c, True) for c in untrained]:
        label, path = spec.split("=", 1)
        torch.manual_seed(seed)
        model, cell, step, kind = load_dna(path, fresh, dev)
        feats = []
        t0 = time.time()
        with torch.no_grad(), autocast_of(dtype):
            for w in win:
                codes = torch.from_numpy(gen.codes(w["chrom"], w["start"] - flank, w["end"] + flank)).to(dev)
                h = J.dna_states(model, codes[None], norm=not pre_norm)[0].float()   # [cells, d]
                h = h[flank // cell:(flank + 131072) // cell]
                feats.append(h.reshape(1024, 128 // cell, -1).mean(1).cpu())
        x = torch.stack(feats)                                                  # [96, 1024, d]
        del model
        torch.cuda.empty_cache()
        flat = lambda a, idx: a[idx].reshape(-1, a.shape[-1]).to(dev).float()   # noqa: E731
        mu, sd = flat(x, fit).mean(0), flat(x, fit).std(0).clamp_min(1e-6)
        norm = lambda idx: (flat(x, idx) - mu) / sd                             # noqa: E731
        ymean = flat(target, tr_w).mean(0)
        best = (-2.0, None)
        for a in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
            w_ = _solve(norm(tr_w), flat(target, tr_w) - ymean, a)
            r = float(pooled_pearson(norm(dev_w) @ w_ + ymean, flat(target, dev_w)).mean())
            if r > best[0]:
                best = (r, a)
        ymean = flat(target, fit).mean(0)
        w_ = _solve(norm(fit), flat(target, fit) - ymean, best[1])
        p = (norm(held) @ w_ + ymean).reshape(len(held), 1024, -1)
        t = target[held].to(dev)
        r = pooled_pearson(p.reshape(-1, p.shape[-1]), t.reshape(-1, t.shape[-1])).cpu().numpy()
        # per-window moments, for the paired interval
        mom = torch.stack([p.sum(1), t.sum(1), (p * p).sum(1), (t * t).sum(1), (p * t).sum(1)], -1).cpu().numpy()
        per_window[label] = mom
        res[label] = dict(checkpoint=path, kind=kind, step=step, fresh=fresh, d=int(x.shape[-1]), cell=cell,
                          alpha=best[1], dev_pearson=best[0], all=float(r.mean()),
                          by_assay={a: float(r[assay == a].mean()) for a in sorted(set(assay))},
                          per_track=[float(v) for v in r], seconds=round(time.time() - t0))
        print(f"{label}: step {step}, {kind}{' (fresh weights)' if fresh else ''}, d {x.shape[-1]}: "
              f"24 tracks {r.mean():.4f}; " + ", ".join(f"{a} {v:.3f}" for a, v in res[label]["by_assay"].items()),
              flush=True)
    if against:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(held), (draws, len(held)))
        n = len(held) * 1024

        def r_of(m):
            sx, sy, sxx, syy, sxy = np.moveaxis(m, -1, 0)
            return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))

        base = r_of(per_window[against][idx].sum(1))
        for label, mom in per_window.items():
            if label == against:
                continue
            d = r_of(mom[idx].sum(1)) - base                                    # [draws, tracks]
            out_d = {}
            for g in ["all"] + sorted(set(assay)):
                m = np.ones(len(assay), bool) if g == "all" else assay == g
                lo, hi = np.percentile(d[:, m].mean(1), [2.5, 97.5])
                point = (res[label]["all"] - res[against]["all"]) if g == "all" else \
                    (res[label]["by_assay"][g] - res[against]["by_assay"][g])
                out_d[g] = [float(point), float(lo), float(hi)]
            res[label]["minus_" + against] = out_d
            print(f"{label} minus {against}: {out_d['all'][0]:+.4f} [{out_d['all'][1]:+.4f}, {out_d['all'][2]:+.4f}]",
                  flush=True)
    json.dump(dict(context=context, pre_norm=pre_norm, fit_windows=len(fit), held_out_windows=len(held), tracks=names,
                   score="ridge readout on frozen DNA states; per track Pearson of log1p over all cells of the "
                         "held-out windows pooled; mean over tracks", models=res), open(out, "w"), indent=1)


@app.command("species-probe")
def species_probe(out: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT"),
                  sources: Path = typer.Option(..., help="the genomes and their track stores, as for train"),
                  untrained: list[str] = typer.Option([], help="LABEL=CHECKPOINT: that architecture, fresh weights"),
                  fit_windows: int = 24, held_windows: int = 12, window: int = 131072,
                  max_channels: int = typer.Option(512, help="channels read out per genome (a fixed random subset "
                                                             "of a larger table)"),
                  against: str = typer.Option("", help="a label: paired differences to it"),
                  readout_cell: int = typer.Option(64, help="bases per cell of the readout (64, 32, 16 or 8). Below "
                                                   "64 it is the sharpness test: only stores binned at this cell "
                                                   "or finer are read out, a coarser encoder's states are repeated "
                                                   "over its cells, and beside the Pearson at this cell the part "
                                                   "inside each 64-base block is scored (`within64`)"),
                  methylation: bool = typer.Option(False, help="read out the per-CpG methylation stores instead "
                                                               "(a cell's mean over its measured sites, each "
                                                               "profile standardised; cells without a site left out)"),
                  dtype: str = "fp16", draws: int = 1000, seed: int = 0) -> None:
    """Per genome of ``--sources``: a ridge readout from the frozen DNA encoder's states (on ``--readout-cell``) to that
    genome's own tracks (log1p of the table at the cell), fitted on windows of its training part and scored on
    windows of its held-out part: per channel Pearson over all held-out cells, mean over channels. The windows
    and channels are drawn once, so every checkpoint reads the same ones. A genome without a held-out part
    is left out, and said."""
    dev = torch.device("cuda")
    torch.cuda.init()
    rng = np.random.default_rng(20_000 + seed)
    data, skipped = {}, []
    for sp in json.load(open(sources)):
        src = Source({k_: v for k_, v in sp.items() if k_ != "finest"}, readout_cell, window, readout_cell)   # the table at the cell
        offs_f = [o for o in (src.draw(rng, True) for _ in range(fit_windows)) if o is not None]
        offs_h = ([o for o in (src.draw(rng, False) for _ in range(held_windows)) if o is not None]
                  if src.val else [])
        if len(offs_f) < 5 or len(offs_h) < 2:
            skipped.append(sp["name"])
            continue
        is_signed = np.repeat(np.array(src.table.signed), src.table.features)
        sharp = np.repeat(np.array(src.table.bins) <= readout_cell, src.table.features)   # at 64: every store
        # --methylation reads the methylation stores alone: until 21 Dec 2026 it read every signed column, so a
        # value store (reporter assay, missense scores) of a source was scored as methylation with them
        is_methyl = np.repeat(np.array(src.table.methyl), src.table.features)
        cols = np.flatnonzero(is_methyl if methylation else ~is_signed & (sharp | (readout_cell >= 64)))
        if not len(cols):
            skipped.append(sp["name"])
            continue
        if len(cols) > max_channels:
            cols = np.sort(rng.choice(cols, max_channels, replace=False))
        if src.table.draws:                # the chosen channels of every window, whatever a step would draw
            read = [(src.bases(o),) for o in offs_f + offs_h]
            raw = np.stack([src.table.read_columns(o, window, cols)[0] for o in offs_f + offs_h])
        else:
            read = [src.read(o, False) for o in offs_f + offs_h]
            raw = np.stack([r[1][:, cols] for r in read])                                      # [W, cells, T]
        y = torch.from_numpy(raw if methylation else np.log1p(raw.clip(min=0)))
        keep = (y != 0).any(-1) if methylation else torch.ones(y.shape[:2], dtype=torch.bool)  # [W, cells]
        codes = [r[0] for r in read]
        data[sp["name"]] = dict(codes=codes, y=y, keep=keep, n_fit=len(offs_f), cells=y.shape[1])
        print(f"{sp['name']}: {len(offs_f)} fit and {len(offs_h)} held-out windows, {len(cols)} channels", flush=True)
    if skipped:
        print("no held-out part or no such tracks, left out: " + ", ".join(skipped), flush=True)
    res, per_window = {}, {}
    for spec, fresh in [(c, False) for c in checkpoints] + [(c, True) for c in untrained]:
        label, path = spec.split("=", 1)
        torch.manual_seed(seed)
        model, cell, step, kind = load_dna(path, fresh, dev)
        res[label], per_window[label] = dict(checkpoint=path, kind=kind, step=step, fresh=fresh, cell=cell,
                                             by_genome={}), {}
        for name, d in data.items():
            feats = []
            with torch.no_grad(), autocast_of(dtype):
                for c in d["codes"]:
                    h = J.dna_states(model, torch.from_numpy(c).to(dev)[None])[0].float()
                    feats.append(J.states_at_cell(h, cell, readout_cell).cpu())
            x = torch.stack(feats)
            nf = d["n_fit"]
            fit, held = list(range(nf)), list(range(nf, len(feats)))
            dev_w = fit[::5]
            tr_w = [i for i in fit if i not in set(dev_w)]
            keep = d["keep"]
            flat = lambda a, idx: a[idx][keep[idx]].to(dev).float()                 # noqa: E731  the kept cells
            mu, sd = flat(x, fit).mean(0), flat(x, fit).std(0).clamp_min(1e-6)
            norm = lambda idx: (flat(x, idx) - mu) / sd                             # noqa: E731
            yt = d["y"]
            ymean = flat(yt, tr_w).mean(0)
            best = (-2.0, 1e-2)
            for a in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
                w_ = _solve(norm(tr_w), flat(yt, tr_w) - ymean, a)
                r = float(pooled_pearson(norm(dev_w) @ w_ + ymean, flat(yt, dev_w)).nan_to_num(0).mean())
                if r > best[0]:
                    best = (r, a)
            ymean = flat(yt, fit).mean(0)
            w_ = _solve(norm(fit), flat(yt, fit) - ymean, best[1])
            p, t = norm(held) @ w_ + ymean, flat(yt, held)                          # [kept cells, T]
            live = t.std(0) > 1e-6                                                  # a channel with signal there
            r = pooled_pearson(p, t)[live]
            bounds = np.concatenate([[0], np.cumsum([int(keep[i].sum()) for i in held])])
            mom = torch.stack([torch.stack([q.sum(0) for q in (pw, tw, pw * pw, tw * tw, pw * tw,
                                                               torch.ones_like(pw))], -1)
                               for pw, tw in ((p[a_:b_], t[a_:b_]) for a_, b_ in zip(bounds[:-1], bounds[1:]))])
            per_window[label][name] = mom[:, live].cpu().numpy()                    # [windows, T, 6]: with the count
            res[label]["by_genome"][name] = dict(pearson=float(r.mean()), channels=int(live.sum()),
                                                 held_windows=len(held), alpha=best[1])
            if readout_cell < 64 and not methylation:      # every cell is kept, so the rows are whole 64-base blocks
                res[label]["by_genome"][name]["within64"] = float(
                    J.within_block_pearson(p, t, 64 // readout_cell)[live].nan_to_num(0).mean())
        del model
        torch.cuda.empty_cache()
        g = res[label]["by_genome"]
        liver = [v["pearson"] for k_, v in g.items() if k_.startswith("liver_")]
        print(f"{label}: step {step}, {kind}{' (fresh weights)' if fresh else ''}: "
              + ", ".join(f"{k_} {v['pearson']:.3f}" + (f" (inside 64-base blocks {v['within64']:.3f})"
                                                         if "within64" in v else "")
                          for k_, v in g.items() if not k_.startswith("liver_"))
              + (f", liver sets mean {np.mean(liver):.3f} (" + ", ".join(
                  f"{k_[6:]} {v['pearson']:.3f}" for k_, v in g.items() if k_.startswith("liver_")) + ")"
                 if liver else ""), flush=True)
    if against:
        brng = np.random.default_rng(seed)

        def r_of(m):
            sx, sy, sxx, syy, sxy, n = np.moveaxis(m, -1, 0)
            return (n * sxy - sx * sy) / np.sqrt(np.maximum((n * sxx - sx ** 2) * (n * syy - sy ** 2), 1e-30))

        for label in res:
            if label == against:
                continue
            diffs = {}
            for name, d in data.items():
                a, b = per_window[label][name], per_window[against][name]
                idx = brng.integers(0, len(a), (draws, len(a)))
                dd = (r_of(a[idx].sum(1)) - r_of(b[idx].sum(1))).mean(1)
                lo, hi = np.percentile(dd, [2.5, 97.5])
                point = res[label]["by_genome"][name]["pearson"] - res[against]["by_genome"][name]["pearson"]
                diffs[name] = [float(point), float(lo), float(hi)]
            res[label]["minus_" + against] = diffs
            print(f"{label} minus {against}: " + ", ".join(
                f"{k_} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k_, v in diffs.items()
                if not k_.startswith("liver_")), flush=True)
    json.dump(dict(window=window, fit_windows=fit_windows, held_windows=held_windows, left_out=skipped,
                   readout_cell=readout_cell,
                   score=f"per genome: ridge readout on frozen DNA states ({readout_cell}-base cells) to its own tracks; per "
                         "channel Pearson of log1p over all cells of its held-out windows; mean over channels",
                   models=res), open(out, "w"), indent=1)


@app.command("cpg-probe")
def cpg_probe(out: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT"),
              sources: Path = typer.Option(..., help="the genomes and their track stores, as for train"),
              source: str = typer.Option("human", help="the genome of --sources whose per-CpG store is read out"),
              untrained: list[str] = typer.Option([], help="LABEL=CHECKPOINT: that architecture, fresh weights"),
              fit_windows: int = 48, held_windows: int = 24, window: int = 131072,
              min_sites: int = typer.Option(200, help="a profile counts with at least this many measured held-out "
                                                 "sites"),
              against: str = typer.Option("", help="a label: paired differences to it"),
              dtype: str = "fp16", draws: int = 1000, seed: int = 0) -> None:
    """Methylation per single CpG (Anton, 18 Dec: "per CpG as it is important for aging"): for every CpG site of
    the windows, the frozen DNA encoder's state of the site's cell, and one ridge per methylation profile from
    that state to the site's standardised fraction, fitted on the profile's measured sites of the training
    part's windows and scored on those of the held-out part's: per profile Pearson over all its measured held-out
    sites, mean over profiles. The windows are drawn once, so every checkpoint reads the same sites. Two sites of
    one cell get the same state from an encoder that steps at that cell, so this is also what such an encoder
    cannot tell apart."""
    dev = torch.device("cuda")
    torch.cuda.init()
    rng = np.random.default_rng(30_000 + seed)
    sp = next((s_ for s_ in json.load(open(sources)) if s_["name"] == source), None)
    if sp is None:
        raise typer.BadParameter(f"--source {source}: not in {sources}")
    cpg = [s_ for s_ in sp["stores"] if (Path(s_.split(":", 1)[1]) / "cpg.json").exists()]
    if not cpg:
        raise typer.BadParameter(f"{source}: no per-CpG store (a folder with cpg.json) among its stores")
    src = Source({**{k_: v for k_, v in sp.items() if k_ not in ("finest", "draw", "draw_by", "draw_seed")},
                  "stores": cpg[:1]}, 64, window, 64)
    st = src.table.stores[0]
    offs = [o for o in (src.draw(rng, True) for _ in range(fit_windows)) if o is not None]
    n_fit = len(offs)
    offs += [o for o in (src.draw(rng, False) for _ in range(held_windows)) if o is not None]
    if n_fit < 10 or len(offs) - n_fit < 2:
        raise typer.BadParameter(f"{source}: {n_fit} fitting and {len(offs) - n_fit} held-out windows drawn")
    codes, bases, zs, wins = [], [], [], []
    for i, o in enumerate(offs):
        base, z = st.sites(o, window)
        codes.append(np.asarray(src.gen.bases[o:o + window]).astype(np.int64))
        bases.append(torch.from_numpy(base.astype(np.int64)))
        zs.append(torch.from_numpy(z))
        wins.append(torch.full((len(base),), i, dtype=torch.long))
    z, win = torch.cat(zs).to(dev), torch.cat(wins).to(dev)
    print(f"{source}: {n_fit} fitting and {len(offs) - n_fit} held-out windows, {len(win)} CpG sites "
          f"({int((win >= n_fit).sum())} held out), {z.shape[1]} profiles, "
          f"{float((z != 0).float().mean()):.2f} of the values measured", flush=True)
    res, moments = {}, {}
    for spec, fresh in [(c, False) for c in checkpoints] + [(c, True) for c in untrained]:
        label, path = spec.split("=", 1)
        torch.manual_seed(seed)
        model, cell, step, kind = load_dna(path, fresh, dev)
        feats = []
        with torch.no_grad(), autocast_of(dtype):
            for c, base in zip(codes, bases):
                h = J.dna_states(model, torch.from_numpy(c).to(dev)[None])[0].float()
                feats.append(h[(base // cell).to(dev)])
        del model
        torch.cuda.empty_cache()
        got = J.cpg_readout(torch.cat(feats), z, win, n_fit)
        m = got["moments"]                                                    # [held windows, profiles, 6]
        live = got["fitted"] & (m[..., 5].sum(0) >= min_sites)
        r = J.pearson_from_moments(m.sum(0))[live]
        moments[label] = m[:, live] if against else None
        res[label] = dict(checkpoint=path, kind=kind, step=step, fresh=fresh, cell=cell, pearson=float(r.mean()),
                          profiles=int(live.sum()), median=float(np.median(r)),
                          sites=int(m[..., 5].sum(0)[live].mean()))
        res[label]["_live"] = live
        print(f"{label}: step {step}, {kind}{' (fresh weights)' if fresh else ''}, {cell}-base cells: per CpG "
              f"{r.mean():.4f} (median profile {np.median(r):.4f}; {int(live.sum())} profiles, "
              f"{res[label]['sites']} measured held-out sites each on average)", flush=True)
    if against:
        brng = np.random.default_rng(seed)
        ref = J.pearson_from_moments
        for label in res:
            if label == against:
                continue
            both = res[label]["_live"] & res[against]["_live"]            # the profiles both readouts count
            a = moments[label][:, both[res[label]["_live"]]]
            b = moments[against][:, both[res[against]["_live"]]]
            idx = brng.integers(0, len(a), (draws, len(a)))
            dd = (ref(a[idx].sum(1)) - ref(b[idx].sum(1))).mean(1)
            lo, hi = np.percentile(dd, [2.5, 97.5])
            point = float((ref(a.sum(0)) - ref(b.sum(0))).mean())
            res[label]["minus_" + against] = [point, float(lo), float(hi)]
            print(f"{label} minus {against}: {point:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    for v in res.values():
        v.pop("_live")
    json.dump(dict(source=source, store=cpg[0], window=window, fit_windows=n_fit, held_windows=len(offs) - n_fit,
                   sites=int(len(win)), min_sites=min_sites,
                   score="per CpG site: one ridge per methylation profile from the frozen DNA state of the site's "
                         "cell to the site's standardised fraction, on measured sites only; per profile Pearson "
                         "over its measured sites of the held-out windows; mean over profiles",
                   models=res), open(out, "w"), indent=1)


def _ridge(x: torch.Tensor, y: torch.Tensor, n_fit: int, dev) -> tuple[np.ndarray, np.ndarray, float]:
    """A ridge readout from ``x [W, cells, d]`` to ``y [W, cells, T]``: fitted on the first ``n_fit`` windows (the
    strength chosen on every fifth of them), scored on the rest. Returns per target Pearson over the held-out
    cells, the per-window moments ``[held, T, 6]`` for paired resampling, and the strength."""
    w_all = list(range(x.shape[0]))
    fit, held = w_all[:n_fit], w_all[n_fit:]
    dev_w = fit[::5]
    tr_w = [i for i in fit if i not in set(dev_w)]
    flat = lambda a, idx: a[idx].reshape(-1, a.shape[-1]).to(dev).float()       # noqa: E731
    mu, sd = flat(x, fit).mean(0), flat(x, fit).std(0).clamp_min(1e-6)
    norm = lambda idx: (flat(x, idx) - mu) / sd                                 # noqa: E731
    ymean = flat(y, tr_w).mean(0)
    best = (-2.0, 1e-2)
    for a in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        w_ = _solve(norm(tr_w), flat(y, tr_w) - ymean, a)
        r = float(pooled_pearson(norm(dev_w) @ w_ + ymean, flat(y, dev_w)).nan_to_num(0).mean())
        if r > best[0]:
            best = (r, a)
    ymean = flat(y, fit).mean(0)
    w_ = _solve(norm(fit), flat(y, fit) - ymean, best[1])
    p = (norm(held) @ w_ + ymean).reshape(len(held), x.shape[1], -1)
    t = y[held].to(dev).float()
    r = pooled_pearson(p.reshape(-1, p.shape[-1]), t.reshape(-1, t.shape[-1])).nan_to_num(0)
    mom = torch.stack([p.sum(1), t.sum(1), (p * p).sum(1), (t * t).sum(1), (p * t).sum(1),
                       torch.full_like(p.sum(1), float(x.shape[1]))], -1)
    return r.cpu().numpy(), mom.cpu().numpy(), best[1]


def ridge_by_column_chunks(x: torch.Tensor, y_of, columns, n_fit: int, dev, chunk: int = 1024) -> tuple:
    """:func:`_ridge` to very many targets, ``chunk`` of them at a time: ``y_of(cols)`` gives the targets of the
    columns ``cols`` as ``[W, cells, len(cols)]`` (:meth:`Source.targets` of a source that draws channels reads
    them whole, from the channels' own files), so neither the windows' table nor the fit is ever as wide as the
    store. A ridge to several targets is one ridge per target with a shared strength, so a chunk's scores are
    those of :func:`_ridge` on that chunk; the strength is chosen per chunk, where one call for all targets
    would choose one for all. Returns per target Pearson ``[len(columns)]``, the per-window moments
    ``[held, len(columns), 6]`` and the strength of each chunk."""
    columns = np.asarray(columns, dtype=np.int64)
    rs, moms, alphas = [], [], []
    for a in range(0, len(columns), int(chunk)):
        r, mom, alpha = _ridge(x, y_of(columns[a:a + int(chunk)]), n_fit, dev)
        rs.append(r), moms.append(mom), alphas.append(alpha)
    return np.concatenate(rs), np.concatenate(moms, axis=1), alphas


def target_mask_fits_training(hidden: int, total: int, lo: float = 0.10, hi: float = 0.95) -> tuple[bool, str]:
    """Whether a probe's hidden fraction is one the **target track encoder** was ever trained on.

    Learned the hard way on job 6951931. A row that runs the target encoder (``:ztarget``, and anything read
    through its decoder) is only meaningful on a mask the encoder has met: :func:`jtrack.hide_mask` shows a
    step a share of the groups drawn uniformly between 0.2 and 0.8, or nothing at all on a DNA-only step, so
    the target encoder reads roughly a fifth to all of the columns. The readout verdict hides 24 cell types
    of 1,248 — **0.94 % of the columns** — and at that mask the encoder's input is almost entirely zero and
    its output is out of distribution. The decoder fitted on it then reads the predictor's ordinary latent at
    0.08 while the same latent decodes to 0.32 through its own, which says nothing about the predictor.

    The readout rows are unaffected: they read DNA states, which do not care how much is hidden. This is only
    about rows that run the target encoder."""
    frac = hidden / max(total, 1)
    if lo <= frac <= hi:
        return True, f"{hidden:,} of {total:,} columns hidden ({frac:.1%})"
    return False, (f"{hidden:,} of {total:,} columns hidden ({frac:.2%}): the target track encoder is trained "
                   f"on masks between about 20 % and all of the columns (jtrack.hide_mask), so at this mask "
                   f"its output is out of distribution and a decoder fitted on it measures the mask, not the "
                   f"predictor. Use --hide to hide between {lo:.0%} and {hi:.0%} of the columns")


def latent_agreement(zt: torch.Tensor, zp: torch.Tensor, n_fit: int) -> dict:
    """How the predicted latent stands to the target one, per dimension, on the **held-out** windows.

    Two numbers the decoder rows cannot separate. The training log gives the mean per-dimension correlation
    (for ``--pred-loss corr``, ``pred = (1 - that) + 0.1 * mse``), but a correlation and a squared distance
    together leave two very different predictions fitting the same pair: with a unit-variance target,
    ``mse = v + 1 - 2r*sqrt(v)``, so r = 0.53 with mse = 0.86 is satisfied by **v = 0.82 and by v = 0.024**
    alike — a prediction with nearly the target's spread and half its correlation, or one that has mostly
    given up and sits near the mean. They mean different things and the ratio of spreads tells them apart.

    ``corr``: the mean over dimensions of the correlation between the two latents over the held-out cells.
    ``spread_ratio``: the mean over dimensions of the predicted latent's standard deviation divided by the
    target's. ``mse``: their mean squared difference, as training measures it."""
    a = zt[n_fit:].reshape(-1, zt.shape[-1]).float()
    b = zp[n_fit:].reshape(-1, zp.shape[-1]).float()
    sa, sb = a.std(0), b.std(0)
    r = pooled_pearson(b, a).nan_to_num(0)
    return dict(corr=float(r.mean()),
                spread_ratio=float((sb / sa.clamp_min(1e-12)).mean()),
                sd_target=float(sa.mean()), sd_pred=float(sb.mean()),
                mse=float((b - a).pow(2).mean()))


def match_scale(x: torch.Tensor, x2: torch.Tensor, n_fit: int) -> torch.Tensor:
    """``x2`` put on ``x``'s per-dimension mean and spread, both measured on the **fit windows only**.

    Why a frozen decoder needs this to be fair to the JEPA predictor. The prediction is trained with
    ``--pred-loss corr``: one minus the per-dimension Pearson correlation with the target, plus a tenth of
    the squared distance. :func:`jtrack.dim_pearson` is **invariant to per-dimension scale and offset**, so
    the term doing almost all the work never asks the prediction to match the target's scale or mean in any
    dimension. A decoder fitted on the target has fixed weights and cannot rescale what it is handed, so
    that unpenalised affine difference passes straight into the score — which says the objective did not
    ask for something, not that the prediction landed nowhere.

    Rescaling first leaves the decoder's weights exactly as they were and asks the narrower question the
    objective did ask: is the prediction in the target's *directions*. The statistics come from the fit
    windows alone, never the held-out ones, so nothing about the scored windows enters the map."""
    if x.shape != x2.shape:
        raise ValueError(f"the two feature sets differ in shape: {tuple(x.shape)} and {tuple(x2.shape)}")
    flat = lambda a: a[:n_fit].reshape(-1, a.shape[-1]).float()                 # noqa: E731
    mu, sd = flat(x).mean(0), flat(x).std(0).clamp_min(1e-6)
    mu2, sd2 = flat(x2).mean(0), flat(x2).std(0).clamp_min(1e-6)
    return ((x2.float() - mu2) / sd2) * sd + mu


def _ridge_transfer(x: torch.Tensor, y: torch.Tensor, n_fit: int, dev, x2: torch.Tensor) -> tuple:
    """:func:`_ridge`'s fit, scored on **two** feature sets: the one it was fitted on and ``x2``.

    This is "the same decoder twice" (astra, on isolating the JEPA predictor). The predictor's loss is only
    visible when one decoder is held fixed: fit it on the target track encoder's states, then read both those
    states and the states the predictor made from DNA through it. Fitting a second decoder on ``x2`` would
    answer a different question -- what is recoverable from it at all -- and the two differ exactly when the
    predictor puts the same information in different coordinates.

    ``x2`` must be the same shape as ``x`` and its windows in the same order, since a row of one stands for the
    row of the other. Returns ``(r, mom, alpha, r2, mom2)``; the first three are what :func:`_ridge` returns for
    ``x``, and a test pins that by passing ``x2 = x`` and requiring the two halves to agree."""
    if x.shape != x2.shape:
        raise ValueError(f"the two feature sets differ in shape: {tuple(x.shape)} and {tuple(x2.shape)}")
    w_all = list(range(x.shape[0]))
    fit, held = w_all[:n_fit], w_all[n_fit:]
    dev_w = fit[::5]
    tr_w = [i for i in fit if i not in set(dev_w)]
    flat = lambda a, idx: a[idx].reshape(-1, a.shape[-1]).to(dev).float()       # noqa: E731
    mu, sd = flat(x, fit).mean(0), flat(x, fit).std(0).clamp_min(1e-6)
    norm = lambda a, idx: (flat(a, idx) - mu) / sd                              # noqa: E731
    ymean = flat(y, tr_w).mean(0)
    best = (-2.0, 1e-2)
    for a in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0):
        w_ = _solve(norm(x, tr_w), flat(y, tr_w) - ymean, a)
        r = float(pooled_pearson(norm(x, dev_w) @ w_ + ymean, flat(y, dev_w)).nan_to_num(0).mean())
        if r > best[0]:
            best = (r, a)
    ymean = flat(y, fit).mean(0)
    w_ = _solve(norm(x, fit), flat(y, fit) - ymean, best[1])
    t = y[held].to(dev).float()

    def score(a):
        p = (norm(a, held) @ w_ + ymean).reshape(len(held), x.shape[1], -1)
        r_ = pooled_pearson(p.reshape(-1, p.shape[-1]), t.reshape(-1, t.shape[-1])).nan_to_num(0)
        mom = torch.stack([p.sum(1), t.sum(1), (p * p).sum(1), (t * t).sum(1), (p * t).sum(1),
                           torch.full_like(p.sum(1), float(x.shape[1]))], -1)
        return r_.cpu().numpy(), mom.cpu().numpy()

    r1, m1 = score(x)
    r2, m2 = score(x2)
    return r1, m1, best[1], r2, m2


@app.command("fused-probe")
def fused_probe(out: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT (JEPA runs)"),
                sources: Path = typer.Option(..., help="the genomes and their track stores, as for train"),
                labels: list[Path] = typer.Option(..., help="the channels' cell types, as for train --fuse"),
                source: str = typer.Option("human", help="the genome to test on"),
                hide: int = typer.Option(24, help="cell types hidden whole (drawn among those with 2 to 400 columns)"),
                finest: int = 8, fit_windows: int = 24, held_windows: int = 12, window: int = 131072,
                max_targets: int = 512, against: str = typer.Option("", help="a row's name: paired differences"),
                predictor: bool = typer.Option(False, help="also isolate the JEPA predictor: one decoder fitted "
                                                           "on the target track encoder's latents and read on "
                                                           "both those and the predictor's (rows :ztarget, "
                                                           ":zpred-via-ztarget, :zpred)"),
                dtype: str = "fp16", draws: int = 1000, seed: int = 0) -> None:
    """Filling in hidden cell types (the merged design's own test). On one genome, ``--hide`` whole cell types are
    hidden and every other track is shown. Per checkpoint, a ridge readout to the hidden cell types' tracks
    (log1p, the table's columns) from: its DNA states with nothing shown (``LABEL:dna``), and, for a merged
    checkpoint, its states with the other tracks shown (``LABEL:shown``). ``tracks-only``: the same readout from a
    fixed random projection of the shown tracks to as many numbers as the states have, with no model: what the
    other cell types say by themselves. ``LABEL:dna+tracks``: the DNA states and that projection side by side, what
    a model gains from the shown tracks without merging them. The merged design earns its place when ``shown``
    is above ``dna+tracks``. Fitted on windows of the training part, scored on held-out ones.

    ``--predictor`` adds the measurement Anton asked for (652716421) in the form astra set out: the JEPA
    predictor's own loss, isolated. It cannot be read off the readout head, because :class:`J.Predictor` maps a
    DNA state to the *track encoder's latent* and nothing decodes that latent back into a value — so one decoder
    is fitted from the latent to the hidden columns and **read twice**, on the target encoder's own latent
    (``:ztarget``) and on the latent the predictor makes from DNA (``:zpred-via-ztarget``), over the same
    held-out windows. ``:zpred`` fits its own decoder instead, which answers the different question of what is
    recoverable from the prediction at all; the two differ exactly when the predictor keeps the information in
    other coordinates.

    **``:ztarget`` is a reference, not a prediction.** Training builds the target latent from ``cov & ~visible``,
    the hidden columns themselves, so decoding it back to them is close to an autoencoding and it is reported as
    what measured tracks give, never as something the system could deliver. And the decoder is fitted after the
    fact, so all of these say what is *recoverable* from a latent, not what a trained head would produce."""
    dev = torch.device("cuda")
    torch.cuda.init()
    rng = np.random.default_rng(30_000 + seed)
    sp = next(x for x in json.load(open(sources)) if x["name"] == source)
    src = Source(sp, finest, window, 64)
    groups, line = groupings_of(sp, src.table, read_labels(labels))
    if len(groups) < 2:
        raise typer.BadParameter(f"{source}: no cell-type labels")
    by_cell = groups[1]
    signed = np.repeat(np.array(src.table.signed), src.table.features)
    # a cell type that can be hidden: a few channels (2 to 400 columns), none of them signed (methylation is
    # read out by its own command), so never a whole unlabelled store
    ok = [int(g_) for g_ in np.unique(by_cell)
          if 2 <= int((by_cell == g_).sum()) <= 400 and not signed[by_cell == g_].any()]
    chosen = np.sort(rng.choice(ok, min(hide, len(ok)), replace=False))
    hidden = np.isin(by_cell, chosen)
    vis = torch.from_numpy(~hidden).to(dev)
    tcols = np.flatnonzero(hidden)
    if len(tcols) > max_targets:
        tcols = np.sort(rng.choice(tcols, max_targets, replace=False))
    print(f"{source}: {line}; hidden: {len(chosen)} cell types, {int(hidden.sum())} columns ({len(tcols)} read "
          f"out); shown: {int((~hidden).sum())} columns", flush=True)
    if predictor:
        ok, why = target_mask_fits_training(int(hidden.sum()), len(hidden))
        if not ok:
            raise typer.BadParameter(why)
        print(f"target encoder's mask: {why}", flush=True)
    offs = ([o for o in (src.draw(rng, True) for _ in range(fit_windows)) if o is not None],
            [o for o in (src.draw(rng, False) for _ in range(held_windows)) if o is not None])
    n_fit = len(offs[0])
    models = []
    for spec in checkpoints:
        label, path = spec.split("=", 1)
        s = torch.load(path, map_location="cpu", weights_only=False)
        dna = G.KronGenome(G.KronGenomeConfig(**s["dna_config"]))
        dna.load_state_dict(s["dna"])
        dna = dna.to(dev).eval()
        enc = fuse_m = None
        if "fuse" in s:
            enc = J.TrackEncoder(J.JTrackConfig(**s["sources"][source]))
            key = s.get("modules", {}).get(source, source)             # a source that shares its modules: their name
            enc.load_state_dict({k_[len(key) + 1:]: v for k_, v in s["track"].items()
                                 if k_.startswith(key + ".")})
            fuse_m = J.TrackFuse(src.table.n, dna.config.d_model)
            fuse_m.load_state_dict({k_[len(source) + 1:]: v for k_, v in s["fuse"].items()
                                    if k_.startswith(source + ".")})
            enc, fuse_m = enc.to(dev).eval(), fuse_m.to(dev).eval()
        pred_m = None
        if predictor:
            if "pred" not in s:
                raise typer.BadParameter(f"{label}: no predictor in the checkpoint")
            if enc is None:
                raise typer.BadParameter(f"{label}: --predictor needs the track encoder that defines the latent")
            if 2 ** dna.config.n_down != src.table.cell:
                raise typer.BadParameter(
                    f"{label}: --predictor compares the predictor's latent with the target encoder's, and "
                    f"training only ever aligns them when the two step together; this model steps at "
                    f"{2 ** dna.config.n_down} bases and the table is read at {src.table.cell}")
            pred_m = J.Predictor(J.JTrackConfig(**s["sources"][source]))
            key = s.get("modules", {}).get(source, source)
            pred_m.load_state_dict({k_[len(key) + 1:]: v for k_, v in s["pred"].items()
                                    if k_.startswith(key + ".")})
            pred_m = pred_m.to(dev).eval()
        models.append((label, dna, enc, fuse_m, int(s["step"]), pred_m))
    norm_enc = next((m[2] for m in models if m[2] is not None), None)
    if norm_enc is None:
        raise typer.BadParameter("no merged checkpoint among them: nothing to show tracks to")
    d = models[0][1].config.d_model
    g = torch.Generator().manual_seed(seed)
    proj = (torch.randn(src.table.n, d, generator=g) / math.sqrt(src.table.n)).to(dev)
    feats: dict = {}
    ys = []
    t0 = time.time()
    for o in offs[0] + offs[1]:
        codes, x, cov, *_ = src.read(o, False)
        # a source that draws channels: the model is shown the window's own draw (what its track encoder and
        # fuse layer were trained on), the targets are read whole
        ys.append(src.targets([o], tcols)[0] if src.table.draws
                  else torch.from_numpy(np.log1p(x[:, tcols].clip(min=0))))
        c_, x_ = torch.from_numpy(codes).to(dev)[None], torch.from_numpy(x).to(dev)[None]
        cov_ = torch.from_numpy(cov).to(dev)[None]
        vis_w = vis & cov_[0] if src.table.draws else vis
        with torch.no_grad():
            xn0 = norm_enc.normalised(x_)
            feats.setdefault("tracks-only", []).append(((xn0 * vis_w) @ proj)[0].float().cpu())
            for label, dna, enc, fuse_m, _, pred_m in models:
                cell = 2 ** dna.config.n_down
                pool = lambda h: h[0].float().reshape(-1, 64 // cell, h.shape[-1]).mean(1).cpu()   # noqa: E731
                with autocast_of(dtype):
                    feats.setdefault(f"{label}:dna", []).append(pool(J.dna_states(dna, c_)))
                    if fuse_m is not None:
                        xn = enc.normalised(x_)
                        hd = J.dna_states(dna, c_, extra=fuse_m(xn, vis_w))
                        feats.setdefault(f"{label}:shown", []).append(pool(hd))
                        if pred_m is not None:
                            # exactly as training builds the pair (the forward above, `cov & ~v`): the
                            # predictor reads the same fused states, and the target encoder reads the columns
                            # that are covered and hidden.
                            #
                            # Both masks are per column. `train` builds every config with `sub=1` and
                            # `channels=table.features`, so the per-store sub-binning from `--finest` is
                            # already inside the channel counts and `TrackEncoder`'s `covered.repeat(1, sub)`
                            # and `scored_columns`' repeat are both no-ops. The guard is for the day that
                            # stops being true: `&` on two masks of different widths broadcasts into a wrong
                            # mask rather than failing, and the target encoder would silently read the wrong
                            # columns with nothing to show for it.
                            if cov_.shape[-1] != vis_w.shape[-1]:
                                raise RuntimeError(f"coverage is {cov_.shape[-1]} wide and the visible mask "
                                                   f"{vis_w.shape[-1]}: they would broadcast, not line up")
                            # the predictor's latent is on the DNA encoder's grid, so it is pooled to the
                            # table's cell as the states are; the target encoder's latent is already on the
                            # table's grid and is taken as it is. Pooling it too would average pairs of its
                            # cells together whenever the model steps finer than the table.
                            feats.setdefault(f"{label}:zpred", []).append(pool(pred_m(hd)))
                            feats.setdefault(f"{label}:ztarget", []).append(
                                enc(xn, cov_ & ~vis_w, normalised=True)[1][0].float().cpu())
        del x_, xn0
    y = torch.stack(ys)
    print(f"{len(offs[0])} fit and {len(offs[1])} held-out windows read in {time.time() - t0:.0f} s", flush=True)
    for label, _, _, _, _, _ in models:       # DNA states next to the shown tracks, side by side, with no merging
        feats[f"{label}:dna+tracks"] = [torch.cat([a_, b_], -1) for a_, b_ in zip(feats[f"{label}:dna"],
                                                                                 feats["tracks-only"])]
    res, moms, per_target, agree = {}, {}, {}, {}
    for name, f in feats.items():
        r, mom, alpha = _ridge(torch.stack(f), y, n_fit, dev)
        res[name], moms[name] = dict(pearson=float(r.mean()), alpha=alpha), mom
        per_target[name] = [float(v) for v in r]        # the rows, so two rows can be compared paired
        print(f"{name}: hidden cell types {r.mean():.4f}", flush=True)
    for label, _, _, _, _, pred_m in models:
        if pred_m is None:
            continue
        # the same decoder twice: fitted on the target encoder's latents, read on those and on the
        # predictor's. ``:zpred`` above already has its own decoder, which answers a different question.
        zt_, zp_ = torch.stack(feats[f"{label}:ztarget"]), torch.stack(feats[f"{label}:zpred"])
        name = f"{label}:zpred-via-ztarget"
        r1, m1, alpha, r2, m2 = _ridge_transfer(zt_, y, n_fit, dev, zp_)
        if not np.allclose(r1, per_target[f"{label}:ztarget"], atol=1e-5):
            raise RuntimeError(f"{label}: the transfer's own fit disagrees with the plain ridge on :ztarget")
        res[name], moms[name] = dict(pearson=float(r2.mean()), alpha=alpha), m2
        per_target[name] = [float(v) for v in r2]
        print(f"{name}: hidden cell types {r2.mean():.4f} "
              f"(the same decoder on :ztarget gives {r1.mean():.4f})", flush=True)
        # and the same decoder weights after each latent is put on its own per-dimension scale, which is
        # the question `--pred-loss corr` actually asked: the prediction in the target's directions
        scaled = f"{label}:zpred-via-ztarget-rescaled"
        _, _, _, r3, m3 = _ridge_transfer(zt_, y, n_fit, dev, match_scale(zt_, zp_, n_fit))
        res[scaled], moms[scaled] = dict(pearson=float(r3.mean()), alpha=alpha), m3
        per_target[scaled] = [float(v) for v in r3]
        print(f"{scaled}: hidden cell types {r3.mean():.4f}", flush=True)
        agree[label] = latent_agreement(zt_, zp_, n_fit)
        print(f"{label}: latents, per dimension on the held-out windows: correlation "
              f"{agree[label]['corr']:.3f}, spread of the prediction over the target's "
              f"{agree[label]['spread_ratio']:.3f}, mse {agree[label]['mse']:.3f}", flush=True)
    if against:
        brng = np.random.default_rng(seed)

        def r_of(m):
            sx, sy, sxx, syy, sxy, n = np.moveaxis(m, -1, 0)
            return (n * sxy - sx * sy) / np.sqrt(np.maximum((n * sxx - sx ** 2) * (n * syy - sy ** 2), 1e-30))

        idx = brng.integers(0, len(offs[1]), (draws, len(offs[1])))
        for name in res:
            if name == against:
                continue
            dd = (r_of(moms[name][idx].sum(1)) - r_of(moms[against][idx].sum(1))).mean(1)
            lo, hi = np.percentile(dd, [2.5, 97.5])
            res[name]["minus_" + against] = [res[name]["pearson"] - res[against]["pearson"], float(lo), float(hi)]
            print(f"{name} minus {against}: {res[name]['minus_' + against][0]:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    json.dump(dict(source=source, hidden_cell_types=len(chosen), hidden_columns=int(hidden.sum()),
                   targets=len(tcols), fit_windows=n_fit, held_windows=len(offs[1]),
                   steps={m[0]: m[4] for m in models}, rows=res,
                   target_columns=[int(c_) for c_ in tcols],
                   target_cell_types=[int(g_) for g_ in by_cell[tcols]],
                   per_target=per_target, latent_agreement=agree,
                   note="per_target holds each row's correlation, in the order of target_columns, so a "
                        "readout and a ridge scored on the same draws can be compared target by target "
                        "instead of as two overlapping intervals"
                        + ("; :ztarget is a reference computed from the measured hidden tracks, not a "
                           "prediction, and :zpred-via-ztarget is the predictor's latent read through the "
                           "decoder fitted on :ztarget, so the two differ by what the predictor lost. Every "
                           "decoder here is fitted after the fact and says what is recoverable from a "
                           "latent, not what a trained head would produce." if predictor else "")),
              open(out, "w"), indent=1)


def window_moments(p: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    """Per target, over one window's cells: ``sx, sy, sxx, syy, sxy, n`` of a prediction ``p`` ``[cells, targets]``
    against its target ``y``. Kept per window and per target, so a reviewer can pool them differently — by cell
    type, by target, over resampled windows — without the model (``save-the-rows-a-reviewer-may-reslice``)."""
    p, y = p.double(), y.double()
    sx = p.sum(0)
    n = torch.full_like(sx, float(p.shape[0]))      # full_like, not full: on a card the rest of the row is there
    return torch.stack([sx, y.sum(0), (p * p).sum(0), (y * y).sum(0), (p * y).sum(0), n], -1).cpu().numpy()


def pearson_of_sums(m: np.ndarray) -> np.ndarray:
    """Pearson correlation per target from summed :func:`window_moments` (``[..., 6]``)."""
    sx, sy, sxx, syy, sxy, n = np.moveaxis(m, -1, 0)
    return (n * sxy - sx * sy) / np.sqrt(np.maximum((n * sxx - sx ** 2) * (n * syy - sy ** 2), 1e-30))


@app.command("jepa-readout")
def jepa_readout(out: Path, checkpoints: list[str] = typer.Argument(..., help="LABEL=CHECKPOINT (merged runs "
                                                                             "trained with --readout-weight)"),
                 sources: Path = typer.Option(..., help="the genomes and their track stores, as for train"),
                 labels: list[Path] = typer.Option(..., help="the channels' cell types, as for train --fuse"),
                 source: str = typer.Option("human", help="the genome to test on"),
                 hide: int = typer.Option(24, help="cell types hidden whole (drawn among those with 2 to 400 "
                                                   "columns), as fused-probe draws them"),
                 finest: int = 8, fit_windows: int = 24, held_windows: int = 12, window: int = 131072,
                 max_targets: int = 512, cell: int = typer.Option(64, help="bases per cell of the encoders scored"),
                 against: str = typer.Option("", help="a row's name: paired differences against it"),
                 dtype: str = "fp16", draws: int = 1000, seed: int = 0) -> None:
    """The merged model's own answer for the hidden cell types (the redesign, D15).

    The same test as ``fused-probe`` — ``--hide`` whole cell types hidden, every other track shown — scored on the
    model's **own** prediction through its readout head, not on a ridge fitted afterwards on its states. Per
    checkpoint: ``LABEL:shown``, the readout from its states with the other cell types shown, and ``LABEL:dna``,
    the readout from DNA alone. Scored on held-out windows, which the head has never met.

    With the same ``--seed``, ``--hide``, ``--finest``, ``--fit-windows``, ``--held-windows``, ``--window``,
    ``--max-targets`` and ``--source``, the hidden cell types, the targets and the held-out windows are the same
    draws as ``fused-probe``'s, so the two numbers are the same rows read by two estimators. (This command fits
    nothing; the fit windows are drawn and not read, which is what keeps the held-out ones aligned.) The head
    answers the normalised value and the correlation is taken against log1p of the table, as there: the
    normalisation is per column and affine with a positive scale, so it is the same correlation either way."""
    dev = torch.device("cuda")
    torch.cuda.init()
    rng = np.random.default_rng(30_000 + seed)
    sp = next(x for x in json.load(open(sources)) if x["name"] == source)
    src = Source(sp, finest, window, cell)
    groups, line = groupings_of(sp, src.table, read_labels(labels))
    if len(groups) < 2:
        raise typer.BadParameter(f"{source}: no cell-type labels")
    by_cell = groups[1]
    signed = np.repeat(np.array(src.table.signed), src.table.features)
    ok = [int(g_) for g_ in np.unique(by_cell)
          if 2 <= int((by_cell == g_).sum()) <= 400 and not signed[by_cell == g_].any()]
    chosen = np.sort(rng.choice(ok, min(hide, len(ok)), replace=False))
    hidden = np.isin(by_cell, chosen)
    vis = torch.from_numpy(~hidden).to(dev)
    tcols = np.flatnonzero(hidden)
    if len(tcols) > max_targets:
        tcols = np.sort(rng.choice(tcols, max_targets, replace=False))
    print(f"{source}: {line}; hidden: {len(chosen)} cell types, {int(hidden.sum())} columns ({len(tcols)} read "
          f"out); shown: {int((~hidden).sum())} columns", flush=True)
    offs = ([o for o in (src.draw(rng, True) for _ in range(fit_windows)) if o is not None],
            [o for o in (src.draw(rng, False) for _ in range(held_windows)) if o is not None])
    if not offs[1]:
        raise typer.BadParameter(f"{source}: no held-out window")
    models = []
    for spec in checkpoints:
        label, path = spec.split("=", 1)
        s = torch.load(path, map_location="cpu", weights_only=False)
        if "readout" not in s:
            raise typer.BadParameter(f"{label}: trained without a readout head; fused-probe reads it with a ridge")
        dna = G.KronGenome(G.KronGenomeConfig(**s["dna_config"]))
        dna.load_state_dict(s["dna"])
        if 2 ** dna.config.n_down != cell:
            raise typer.BadParameter(f"{label}: a {2 ** dna.config.n_down}-base cell, and the tracks are read at "
                                     f"{cell}; give --cell {2 ** dna.config.n_down}")
        own = lambda d_: {k_[len(source) + 1:]: v for k_, v in d_.items() if k_.startswith(source + ".")}  # noqa: E731
        enc = J.TrackEncoder(J.JTrackConfig(**s["sources"][source]))
        enc.load_state_dict(own(s["track"]))
        fuse_m = J.TrackFuse(src.table.n, dna.config.d_model)
        fuse_m.load_state_dict(own(s["fuse"]))
        rd = J.Readout(src.table.n, dna.config.d_model)
        rd.load_state_dict(own(s["readout"]))
        models.append((label, dna.to(dev).eval(), enc.to(dev).eval(), fuse_m.to(dev).eval(), rd.to(dev).eval(),
                       int(s["step"])))
    moms: dict = {}
    t0 = time.time()
    for o in offs[1]:
        codes, x, cov, *_ = src.read(o, False)
        # a source that draws channels: shown the window's own draw, scored on the targets read whole
        y = (src.targets([o], tcols)[0] if src.table.draws
             else torch.from_numpy(np.log1p(x[:, tcols].clip(min=0)))).to(dev)
        c_, x_ = torch.from_numpy(codes).to(dev)[None], torch.from_numpy(x).to(dev)[None]
        vis_w = vis & torch.from_numpy(cov).to(dev) if src.table.draws else vis
        with torch.no_grad():
            for label, dna, enc, fuse_m, rd, _ in models:
                xn = enc.normalised(x_)
                with autocast_of(dtype):
                    a_dna = rd(J.dna_states(dna, c_))[0].float()[:, tcols]
                    a_shown = rd(J.dna_states(dna, c_, extra=fuse_m(xn, vis_w)))[0].float()[:, tcols]
                moms.setdefault(f"{label}:dna", []).append(window_moments(a_dna, y))
                moms.setdefault(f"{label}:shown", []).append(window_moments(a_shown, y))
        del x_, y
    moms = {k_: np.stack(v) for k_, v in moms.items()}          # [windows, targets, 6]
    print(f"{len(offs[1])} held-out windows read in {time.time() - t0:.0f} s", flush=True)
    brng = np.random.default_rng(seed)
    idx = brng.integers(0, len(offs[1]), (draws, len(offs[1])))
    res, per_target = {}, {}
    for name, m in moms.items():
        r = pearson_of_sums(m.sum(0))
        boot = pearson_of_sums(m[idx].sum(1)).mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res[name] = dict(pearson=float(r.mean()), ci=[float(lo), float(hi)])
        per_target[name] = [float(v) for v in r]
        print(f"{name}: hidden cell types {r.mean():.4f} [{lo:.4f}, {hi:.4f}]", flush=True)
    if against:
        if against not in moms:
            raise typer.BadParameter(f"--against {against}: not one of {', '.join(moms)}")
        for name in res:
            if name == against:
                continue
            dd = (pearson_of_sums(moms[name][idx].sum(1)) - pearson_of_sums(moms[against][idx].sum(1))).mean(1)
            lo, hi = np.percentile(dd, [2.5, 97.5])
            res[name]["minus_" + against] = [res[name]["pearson"] - res[against]["pearson"], float(lo), float(hi)]
            print(f"{name} minus {against}: {res[name]['minus_' + against][0]:+.4f} [{lo:+.4f}, {hi:+.4f}]",
                  flush=True)
    json.dump(dict(source=source, hidden_cell_types=len(chosen), hidden_columns=int(hidden.sum()),
                   targets=len(tcols), fit_windows=len(offs[0]), held_windows=len(offs[1]),
                   steps={m[0]: m[5] for m in models}, rows=res,
                   target_columns=[int(c_) for c_ in tcols],
                   target_cell_types=[int(g_) for g_ in by_cell[tcols]],
                   per_target=per_target), open(out, "w"), indent=1)


if __name__ == "__main__":
    app()
