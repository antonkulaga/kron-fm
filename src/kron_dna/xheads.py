"""Training a further per-base head (``KronGenomeConfig.xheads``) on a measured track store, on top of a trained model.

Three parts, each used by ``genome-train`` and testable alone:

- :class:`TrackStore`: a store written by ``scripts/kron_dna/prep_bigwig_tracks.py`` on the primary genome's contig
  layout (``dense.u8`` + ``dense.json``), read per window; its identity (channel ids in order, encoding, scales) is
  what a checkpoint records and a resume checks. :class:`LabelStore`: 0/1 labels (stranded splice sites) the same
  way; :func:`open_store` picks by what the folder holds.
- :func:`head_loss` / :func:`head_loss_parts`: the track objective of the inherited NTv3 head (Poisson total +
  multinomial profile on AlphaGenome-scaled targets) for one head, whole or from the pieces of a split window.
- :class:`Stage`: where a continuation stands - head-only or joint, how many labelled updates each head has taken,
  when each was activated - and the learning rate of every optimizer group from it. It is a plain dict in the
  checkpoint, so a resumed job picks the same phase, data and rates.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kron_dna import genome as G


# ------------------------------------------------------------------------------------------------ the store

_FDS: dict = {}


def unobserved_spans(named: list[list[str]], contigs) -> list[np.ndarray]:
    """Per channel, the global base spans ``[k, 2]`` of the stretches its source did not cover, from the names a
    store records (``chrom:start-end``, a placed stretch of the genome's layout ``contigs``: chrom, start, end,
    offset). A stretch the layout does not hold is an error: the store is of another genome."""
    at = {f"{r['chrom']}:{r['start']}-{r['end']}": (int(r["offset"]), int(r["offset"]) + int(r["end"]) - int(r["start"]))
          for r in contigs.iter_rows(named=True)}
    out = []
    for names in named:
        missing = [n for n in names if n not in at]
        if missing:
            raise ValueError(f"unobserved stretches not in the genome's layout: {missing[:3]}")
        out.append(np.array([at[n] for n in names], dtype=np.int64).reshape(-1, 2))
    return out


def recode_u8(u: np.ndarray, was: np.ndarray, now: np.ndarray) -> np.ndarray:
    """Bytes ``[n, T]`` written with the log1p scales ``was`` [T], as the bytes that decode to the same signal with
    the scales ``now`` (a strand flip moves a channel's bytes into its partner's column, which is decoded with the
    partner's scale); a value above the new scale's top is clipped to it. Equal scales leave the bytes as they are."""
    if np.array_equal(was, now):
        return u
    return np.clip(np.rint(u.astype(np.float32) * (was / now).astype(np.float32)), 0, 255).astype(np.uint8)


def flip_gain(nonzero_mean: np.ndarray, is_rna: np.ndarray, swap: np.ndarray) -> np.ndarray:
    """Per channel, what a pre-binned store's target cells are multiplied by after a strand flip put the partner's
    cells there: targets are signal over the track's own non-zero mean (to the power 0.75 for RNA-seq), so the
    partner's are brought to this channel's mean. Exact below the soft clip at 10, which is applied per base before
    the cell's mean; 1 for a channel that is its own partner."""
    ratio = nonzero_mean[swap].astype(np.float64) / nonzero_mean.astype(np.float64)
    return np.where(is_rna, ratio ** 0.75, ratio).astype(np.float32)


def read_rows(mm, a: int, b: int) -> np.ndarray:
    """Rows ``a:b`` of a row-major memmap read with ``os.pread`` at their offset, not through the mapping: a run
    touches hundreds of GB of stores at random, and every page read through a mapping stays mapped in the process
    (the trainer measured F at 342 GB RssFile, 17 of 20 s in the kernel per step, at 15 s/step instead of 2.8). The
    page cache serves both alike. Anything that is not a file-backed ``np.memmap`` (a test's stand-in) is sliced."""
    fn = getattr(mm, "filename", None)
    # an ndarray memmap only: a test's recording stand-in (not an ndarray, even where it replaces np.memmap) keeps
    # its reads going through its own __getitem__
    if not (isinstance(mm, np.ndarray) and isinstance(mm, np.memmap)) or fn is None:
        return np.asarray(mm[a:b])
    b = min(b, mm.shape[0])
    if b <= a:
        return np.zeros((0,) + mm.shape[1:], dtype=mm.dtype)
    key = (os.getpid(), fn)                           # one descriptor per file and process (a fork reopens)
    fd = _FDS.get(key)
    if fd is None:
        fd = _FDS[key] = os.open(fn, os.O_RDONLY)
    row = int(np.prod(mm.shape[1:], dtype=np.int64)) * mm.dtype.itemsize
    want = (b - a) * row
    buf = os.pread(fd, want, int(mm.offset) + a * row)
    while len(buf) < want:                            # pread may return short; read the rest
        more = os.pread(fd, want - len(buf), int(mm.offset) + a * row + len(buf))
        if not more:
            raise OSError(f"{fn}: short read at row {a}")
        buf += more
    return np.frombuffer(buf, dtype=mm.dtype).reshape((b - a,) + mm.shape[1:])


@dataclass
class TrackStore:
    """A per-base track store on a prepared genome's layout: ``dense[at, k]`` is channel ``k`` at global base ``at``."""
    path: Path
    ids: list[str]
    dense: np.ndarray                 # [total_bases, T] uint8
    scales: np.ndarray                # [T] log1p scale of the encoding
    nonzero_mean: np.ndarray          # [T] mean decoded signal over non-zero training bases
    is_rna: np.ndarray                # [T] bool: the 0.75 power of the target transform
    swap: np.ndarray                  # [T] the strand partner of each channel (itself when unstranded)
    unobserved: list[list[str]]       # per channel: contigs the source did not cover ("chrom:start-end")
    genome: str
    identity: dict = field(default_factory=dict)
    kind = "tracks"                   # quantitative: Poisson-multinomial loss, Pearson of log1p signal at 128 bp

    def consts(self, device) -> tuple:
        """(scales, non-zero means, RNA flags) on ``device``."""
        return tuple(torch.as_tensor(np.asarray(v)).to(device) for v in (self.scales, self.nonzero_mean, self.is_rna))

    def scorer(self, bin: int = 1):
        """Pearson at 128 bp; a head predicting at ``bin`` bases gives bins already (``bin`` divides 128)."""
        return Pearson(len(self.ids), max(1, 128 // bin))

    @classmethod
    def open(cls, path: str | Path) -> "TrackStore":
        path = Path(path)
        raw = (path / "dense.json").read_bytes()
        j = json.loads(raw)
        ids = list(j["ids"])
        total, t = int(j["total_bases"]), int(j["n_tracks"])
        if t != len(ids) or len(set(ids)) != t:
            raise ValueError(f"{path}: {t} tracks but {len(set(ids))} distinct ids")
        size = (path / "dense.u8").stat().st_size
        if size != total * t:
            raise ValueError(f"{path / 'dense.u8'} has {size:,} bytes, its record says {total:,} x {t}")
        at = {i: k for k, i in enumerate(ids)}
        swap = np.arange(t)
        for k, i in enumerate(ids):
            if i.endswith(("_P", "_M")):
                swap[k] = at.get(i[:-1] + ("M" if i.endswith("_P") else "P"), k)
        tracks = j.get("tracks") or [{} for _ in ids]
        identity = dict(ids=ids, encoding=j["encoding"], scales=[float(s) for s in j["scales"]],
                        nonzero_mean=[float(s) for s in j["nonzero_mean"]], genome=j.get("genome"),
                        total_bases=total, record_sha256=hashlib.sha256(raw).hexdigest())
        return cls(path=path, ids=ids, dense=np.memmap(path / "dense.u8", dtype=np.uint8, mode="r", shape=(total, t)),
                   scales=np.asarray(j["scales"], dtype=np.float32),
                   nonzero_mean=np.asarray(j["nonzero_mean"], dtype=np.float32),
                   is_rna=np.array(["RNA-seq" in a for a in j["assays"]], dtype=bool), swap=swap,
                   unobserved=[list(tr.get("unobserved_contigs") or []) for tr in tracks],
                   genome=str(j.get("genome")), identity=identity)

    def window(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        """Targets ``[width, T]`` uint8 of bases ``at:at + take`` (zero-padded to ``width``); ``flip``: the other
        strand, reversed with the strand partners swapped, as the window's bases are reverse-complemented."""
        out = self.empty(width)
        out[:take] = read_rows(self.dense, at, at + take)
        if flip:
            out[:take] = recode_u8(out[:take][::-1][:, self.swap], self.scales[self.swap], self.scales)
        return out

    def empty(self, width: int) -> np.ndarray:
        """The targets of a row with no supervision (another genome's window): zeros of a window's shape."""
        return np.zeros((width, len(self.ids)), dtype=np.uint8)

    def differences(self, saved: dict) -> list[str]:
        """What differs between this store and the identity a checkpoint recorded (empty: the same targets)."""
        now, out = self.identity, []
        for k in ("ids", "encoding", "genome", "total_bases"):
            if saved.get(k) != now.get(k):
                out.append(f"{k}: checkpoint {saved.get(k)!r}, now {now.get(k)!r}")
        for k in ("scales", "nonzero_mean"):
            a, b = np.asarray(saved.get(k, []), dtype=np.float64), np.asarray(now[k], dtype=np.float64)
            if a.shape != b.shape or not np.allclose(a, b, rtol=1e-6, atol=0):
                out.append(f"{k} differ")
        return out


@dataclass
class LabelStore:
    """Per-base 0/1 labels on a prepared genome's layout, one bit of ``labels[at]`` per channel: ``splice.json`` +
    ``splice.u8`` (``scripts/kron_dna/prep_splice_labels.py``: donor and acceptor per strand), or ``labels.json`` +
    ``labels.u8``/``labels.u16``/``labels.u32`` (its ``dtype``; ``prep_gene_structure_labels.py``, or several stores
    joined by ``merge_label_stores.py``). Every channel id ends in
    ``_plus`` or ``_minus`` (or neither, unstranded); ``swap`` gives the channel a window read on the other strand uses."""
    path: Path
    ids: list[str]
    labels: np.ndarray                # [total_bases] uint8, bit k = channel k
    swap: np.ndarray                  # [T] the other strand's channel
    positives: np.ndarray             # [T] labelled bases per channel
    genome: str
    identity: dict = field(default_factory=dict)
    train_bases: int = 0              # bases of the training split the positives were counted on (0: the whole store)
    exclusive: list = field(default_factory=list)   # groups of channels of which exactly one is set per base (a
                                      # state store, ``prep_gene_state_labels.py``): each a list of channel indices
    unknown: np.ndarray | None = None   # [total_bases], the labels' layout and bits: a set bit is a value that is
                                      # neither a positive nor a negative (``prep_splice_labels.py --evidence``: a site
                                      # only on transcripts without experimental support); None: every value is known
    kind = "binary"                   # classification: weighted BCE, average precision on the held-out chromosomes

    @classmethod
    def open(cls, path: str | Path) -> "LabelStore":
        path = Path(path)
        stem = "labels" if (path / "labels.json").exists() else "splice"
        raw = (path / f"{stem}.json").read_bytes()
        j = json.loads(raw)
        dtype = np.dtype(j.get("dtype", "uint8"))
        if dtype not in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("uint32")):
            raise ValueError(f"{path}: label dtype {dtype} (uint8, uint16 or uint32)")
        data = path / f"{stem}.u{8 * dtype.itemsize}"
        ids = sorted(j["bits"], key=j["bits"].get)
        if len(ids) > 8 * dtype.itemsize:
            raise ValueError(f"{path}: {len(ids)} channels do not fit {dtype}")
        if [j["bits"][i] for i in ids] != list(range(len(ids))):
            raise ValueError(f"{path}: label bits must be 0..{len(ids) - 1}, got {j['bits']}")
        total = int(j["total_bases"])
        size = data.stat().st_size
        if size != total * dtype.itemsize:
            raise ValueError(f"{data} has {size:,} bytes, its record says {total:,} bases of {dtype}")
        at = {i: k for k, i in enumerate(ids)}
        swap = np.arange(len(ids))
        for k, i in enumerate(ids):
            other = i[:-4] + "minus" if i.endswith("_plus") else i[:-5] + "plus" if i.endswith("_minus") else i
            if other not in at:
                raise ValueError(f"{path}: stranded channel {i} has no partner")
            swap[k] = at[other]
        # the class weights count the training split only (review, 23 Nov): train_sites and train_bases where the
        # label script recorded them, else (a store made before) the whole store
        positives = np.array([int(j["check"][i].get("train_sites", j["check"][i]["sites"])) for i in ids],
                             dtype=np.int64)
        train_bases = int(j.get("train_bases") or total)
        identity = dict(ids=ids, encoding="one bit per channel", genome=j.get("genome"), total_bases=total,
                        definition=j.get("definition"), labels_sha256=j.get(f"{stem}_sha256"),
                        record_sha256=hashlib.sha256(raw).hexdigest())
        exclusive = []
        for group in j.get("exclusive") or []:
            if any(i not in at for i in group) or len(set(group)) != len(group):
                raise ValueError(f"{path}: exclusive group names a channel the store lacks, or one twice")
            exclusive.append([at[i] for i in group])
        unknown = None
        if j.get("unknown"):                          # the record names the file; a file the record does not name
            side = path / str(j["unknown"]["file"])   # is never read
            if side.stat().st_size != total * dtype.itemsize:
                raise ValueError(f"{side} has {side.stat().st_size:,} bytes, the labels have {total:,} bases of {dtype}")
            unknown = np.memmap(side, dtype=dtype, mode="r")
            identity["unknown_sha256"] = j["unknown"].get("sha256")
        return cls(path=path, ids=ids, labels=np.memmap(data, dtype=dtype, mode="r"), swap=swap,
                   positives=positives, genome=str(j.get("genome")), identity=identity, train_bases=train_bases,
                   exclusive=exclusive, unknown=unknown)

    @property
    def dense(self) -> np.ndarray:                    # for the size check a store's user makes against the genome
        return self.labels

    def window(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        """Targets ``[width, T]`` uint8 (0 or 1) of bases ``at:at + take``; ``flip``: the other strand."""
        out = np.zeros((width, len(self.ids)), dtype=np.uint8)
        bits = read_rows(self.labels, at, at + take)
        out[:take] = (bits[:, None] >> np.arange(len(self.ids), dtype=bits.dtype)[None, :]) & 1
        if flip:
            out[:take] = out[:take][::-1][:, self.swap]
        return out

    def keep(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        """``[width, T]`` bool for a head loss's ``keep`` and a scorer's ``vmask``: False where the store marks a
        value unknown (``unknown``), so it trains and scores neither as a positive nor as a negative. All True for a
        store without the file, and past ``take`` (padding, never supervised)."""
        out = np.ones((width, len(self.ids)), dtype=bool)
        if self.unknown is not None:
            bits = read_rows(self.unknown, at, at + take)
            out[:take] = ((bits[:, None] >> np.arange(len(self.ids), dtype=bits.dtype)[None, :]) & 1) == 0
            if flip:
                out[:take] = out[:take][::-1][:, self.swap]
        return out

    def empty(self, width: int) -> np.ndarray:
        return np.zeros((width, len(self.ids)), dtype=np.uint8)

    def differences(self, saved: dict) -> list[str]:
        return [f"{k}: checkpoint {saved.get(k)!r}, now {self.identity.get(k)!r}"
                for k in ("ids", "encoding", "genome", "total_bases", "definition", "labels_sha256", "unknown_sha256")
                if saved.get(k) != self.identity.get(k)]

    def consts(self, device) -> tuple:
        """(positive weights,) on ``device``: sqrt(negatives / positives) per channel, between 1 and 100, as the
        prepared genome's own rare tracks are weighted."""
        share = self.positives / max(self.train_bases or len(self.labels), 1)
        w = np.clip(np.sqrt((1 - share) / np.maximum(share, 1e-12)), 1, 100).astype(np.float32)
        return (torch.as_tensor(w).to(device),)

    def scorer(self, bin: int = 1):
        if bin != 1:
            raise ValueError("a binary head predicts per base")
        return AveragePrecision(len(self.ids))


@dataclass
class BinnedTrackStore:
    """A pre-binned track store (``scripts/kron_dna/bin_track_store.py``): per cell of ``bin`` bases on the global
    grid, the mean training target and the mean log1p signal of each channel. For a head that predicts at ``bin``
    bases; a window must start on the grid (``genome-train`` snaps primary-genome windows to it)."""
    path: Path
    ids: list[str]
    target: np.ndarray                # [cells, T] float16: mean of targets_of over the cell
    log1p: np.ndarray                 # [cells, T] float16: mean of log1p signal over the cell
    bin: int
    scales: np.ndarray
    nonzero_mean: np.ndarray
    is_rna: np.ndarray
    swap: np.ndarray
    genome: str
    identity: dict = field(default_factory=dict)
    gaps: list = field(default_factory=list)   # per channel [k, 2] global base spans its source did not cover
    multi: np.ndarray | None = None   # [cells, pairs] uint8 (``multi_mask.py``): 1 = the pair's two versions disagree
    multi_col: np.ndarray | None = None   # [T] the column of ``multi`` a channel belongs to, -1 for none
    multi_unique: np.ndarray | None = None   # [T] bool: the channel is a pair's version from uniquely placed reads
    kind = "tracks_binned"

    def consts(self, device) -> tuple:
        return tuple(torch.as_tensor(np.asarray(v)).to(device) for v in (self.scales, self.nonzero_mean, self.is_rna))

    def scorer(self, bin: int = 1):
        """Pearson over the cells as given (at ``self.bin`` bases already)."""
        return Pearson(len(self.ids), max(1, 128 // self.bin) if self.bin < 128 else 1)

    @classmethod
    def open(cls, path: str | Path) -> "BinnedTrackStore":
        path = Path(path)
        raw = (path / "binned.json").read_bytes()
        j = json.loads(raw)
        ids, cells, b = list(j["ids"]), int(j["cells"]), int(j["bin"])
        at = {i: k for k, i in enumerate(ids)}
        swap = np.arange(len(ids))
        for k, i in enumerate(ids):
            if i.endswith(("_P", "_M")):
                swap[k] = at.get(i[:-1] + ("M" if i.endswith("_P") else "P"), k)
        identity = dict(ids=ids, encoding=f"float16 cell means at {b} bp (target, log1p)", bin=b,
                        scales=[float(v) for v in j["scales"]], nonzero_mean=[float(v) for v in j["nonzero_mean"]],
                        genome=j.get("genome"), total_bases=int(j["total_bases"]),
                        record_sha256=hashlib.sha256(raw).hexdigest())
        mm = lambda n: np.memmap(path / f"{n}.f16", dtype=np.float16, mode="r", shape=(cells, len(ids)))
        named = [list(t.get("unobserved_contigs") or []) for t in j.get("tracks") or [{}] * len(ids)]
        gaps = [np.zeros((0, 2), dtype=np.int64)] * len(ids)
        if any(named):                                # the layout is read only when a track has such a stretch
            import polars as pl

            from kron_core.paths import interim_dir

            gaps = unobserved_spans(named, pl.read_parquet(interim_dir("genome", str(j.get("genome"))) / "contigs.parquet"))
        multi, multi_col, multi_unique = None, None, None
        if (path / "multi_mask.u8").exists():         # a store with a unique and a multi version of each track
            pairs = json.loads((path / "multi_mask.json").read_text())["pairs"]
            multi = np.memmap(path / "multi_mask.u8", dtype=np.uint8, mode="r", shape=(cells, len(pairs)))
            multi_col, multi_unique = np.full(len(ids), -1, dtype=np.int64), np.zeros(len(ids), dtype=bool)
            for c, pr in enumerate(pairs):
                multi_col[[at[pr["unique"]], at[pr["multi"]]]] = c
                multi_unique[at[pr["unique"]]] = True
        return cls(path=path, ids=ids, target=mm("target"), log1p=mm("log1p"), bin=b, gaps=gaps,
                   multi=multi, multi_col=multi_col, multi_unique=multi_unique,
                   scales=np.asarray(j["scales"], dtype=np.float32),
                   nonzero_mean=np.asarray(j["nonzero_mean"], dtype=np.float32),
                   is_rna=np.array(["RNA-seq" in a for a in j["assays"]], dtype=bool), swap=swap,
                   genome=str(j.get("genome")), identity=identity)

    @property
    def total_bases(self) -> int:
        return int(self.identity["total_bases"])

    @property
    def flip_gain(self) -> np.ndarray:
        """[T]: see :func:`flip_gain` (the strand partners' non-zero means differ; RNA-seq pairs by 1.2 at the median)."""
        return flip_gain(self.nonzero_mean, self.is_rna, self.swap)

    def empty(self, width: int) -> np.ndarray:
        return np.zeros((width // self.bin, len(self.ids), 2), dtype=np.float16)

    def covered(self, at: int, take: int) -> np.ndarray:
        """``[T]`` bool: the channels whose source covers bases ``at:at + take``. A channel whose source left a
        stretch of the window out (a chromosome its sample does not have, a contig its file does not list) reads
        zero there, which is no measurement: such a row supervises the channel nowhere (a head's ``cmask``)."""
        return np.array([not bool(((g[:, 0] < at + take) & (g[:, 1] > at)).any()) for g in self.gaps], dtype=bool) \
            if self.gaps else np.ones(len(self.ids), dtype=bool)

    def disagrees(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        """``[width / bin, T]`` bool: the cells of bases ``at:at + take`` where a channel's version from uniquely
        placed reads and its version with multiply placed reads disagree (duplicated sequence: the unique version
        is blind there, the multi version spreads the signal over the copies). Both channels of a pair are marked.
        All False for a store without ``multi_mask.u8`` and for a channel without a partner. Rows and channels are
        laid out as :meth:`window` lays them out, ``flip`` included; what a head does there is the trainer's
        choice (leave the unique channel unsupervised, weigh the cell down, or score it apart)."""
        out = np.zeros((width // self.bin, len(self.ids)), dtype=bool)
        n = take // self.bin
        if self.multi is None or not n:
            return out
        if at % self.bin:
            raise ValueError(f"a window at base {at} is off the store's {self.bin}-base grid")
        c = at // self.bin
        rows = read_rows(self.multi, c, c + n)
        has = self.multi_col >= 0
        out[:len(rows), has] = rows[:, self.multi_col[has]] > 0
        if flip:
            out[:n] = out[:n][::-1][:, self.swap]
        return out

    def keep(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        """``[width / bin, T]`` bool for a head loss's ``keep``: False in the cells where a unique-reads channel
        disagrees with its multi version (its value there is blindness, not a measurement); the multi channel and
        every other channel stay True. All True for a store without the mask."""
        out = np.ones((width // self.bin, len(self.ids)), dtype=bool)
        if self.multi is not None:
            out &= ~(self.disagrees(at, take, width, flip) & self.multi_unique[None, :])
        return out

    def window(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        """``[width / bin, T, 2]`` float16 (target, log1p) of the cells in bases ``at:at + take``. The window must
        start on the grid; cells past ``take // bin`` stay zero (their bases are padding, never supervised)."""
        out = self.empty(width)
        n = take // self.bin
        if not n:
            return out
        if at % self.bin:
            raise ValueError(f"a window at base {at} is off the store's {self.bin}-base grid")
        c = at // self.bin
        out[:n, :, 0] = read_rows(self.target, c, c + n)
        out[:n, :, 1] = read_rows(self.log1p, c, c + n)
        if flip:
            out[:n] = out[:n][::-1][:, self.swap]
            out[:n, :, 0] = out[:n, :, 0] * self.flip_gain          # the partner's targets, in this channel's units
        return out

    def differences(self, saved: dict) -> list[str]:
        return [f"{k}: checkpoint {saved.get(k)!r}, now {self.identity.get(k)!r}"
                for k in ("ids", "encoding", "bin", "genome", "total_bases") if saved.get(k) != self.identity.get(k)]


@dataclass
class MethylStore:
    """A store ``scripts/kron_dna/prep_methyl.py`` wrote: per cell of ``bin`` bases and experiment the methylated
    fraction over the cell's CpG reads, unknown (NaN on disk) where the cell has too few. Kind ``fraction_binned``: a
    head predicts a logit per cell and channel, trained with cross-entropy against the fraction on the known cells
    (:func:`head_loss`), scored by Pearson of the predicted against the measured fraction over them."""
    path: Path
    ids: list[str]
    fraction: np.ndarray              # [cells, T] float16, NaN = unknown
    bin: int
    genome: str
    identity: dict = field(default_factory=dict)
    kind = "fraction_binned"

    def consts(self, device) -> tuple:
        return ()                     # a fraction needs no scale

    @property
    def swap(self) -> np.ndarray:     # methylation has no strand: every channel is its own partner
        return np.arange(len(self.ids))

    def scorer(self, bin: int = 1):
        return Pearson(len(self.ids), 1)

    @classmethod
    def open(cls, path: str | Path) -> "MethylStore":
        path = Path(path)
        raw = (path / "methyl.json").read_bytes()
        j = json.loads(raw)
        ids, cells, b = list(j["ids"]), int(j["cells"]), int(j["bin"])
        identity = dict(ids=ids, encoding=j["encoding"], bin=b, genome=j.get("genome"),
                        total_bases=int(j["total_bases"]), record_sha256=hashlib.sha256(raw).hexdigest())
        return cls(path=path, ids=ids, bin=b, genome=str(j.get("genome")), identity=identity,
                   fraction=np.memmap(path / "fraction.f16", dtype=np.float16, mode="r", shape=(cells, len(ids))))

    @property
    def total_bases(self) -> int:
        return int(self.identity["total_bases"])

    def empty(self, width: int) -> np.ndarray:
        return np.zeros((width // self.bin, len(self.ids), 2), dtype=np.float16)

    def window(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        """``[width / bin, T, 2]`` float16 of the cells in bases ``at:at + take``: the fraction (0 where unknown) and
        1 where it is known. The window must start on the grid; methylation has no strand, a flip only reverses."""
        out = self.empty(width)
        n = take // self.bin
        if not n:
            return out
        if at % self.bin:
            raise ValueError(f"a window at base {at} is off the store's {self.bin}-base grid")
        f = read_rows(self.fraction, at // self.bin, at // self.bin + n).astype(np.float32)
        known = np.isfinite(f)
        out[:n, :, 0] = np.where(known, f, 0.0)
        out[:n, :, 1] = known
        if flip:                                      # the other strand: reversed, each channel from its partner
            out[:n] = out[:n][::-1][:, self.swap]
        return out

    def reads(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        """``[width / bin, T]`` float32: the CpG reads behind each cell of :meth:`window` (0 where the fraction is
        unknown), the weight of a read-weighted score (``Pearson.add(weight=)``): the plain score counts a cell
        of 5 reads like one of 500."""
        out = np.zeros((width // self.bin, len(self.ids)), dtype=np.float32)
        n = take // self.bin
        if not n:
            return out
        if at % self.bin:
            raise ValueError(f"a window at base {at} is off the store's {self.bin}-base grid")
        if getattr(self, "_reads", None) is None:
            self._reads = np.memmap(self.path / "reads.f16", dtype=np.float16, mode="r", shape=self.fraction.shape)
        c = at // self.bin
        r = read_rows(self._reads, c, c + n).astype(np.float32)
        out[:n] = np.where(np.isfinite(read_rows(self.fraction, c, c + n)), np.nan_to_num(r), 0.0)
        if flip:
            out[:n] = out[:n][::-1]
        return out

    def differences(self, saved: dict) -> list[str]:
        return [f"{k}: checkpoint {saved.get(k)!r}, now {self.identity.get(k)!r}"
                for k in ("ids", "encoding", "bin", "genome", "total_bases") if saved.get(k) != self.identity.get(k)]


@dataclass
class ValueStore(MethylStore):
    """A store of one measured number per cell and channel, known on few cells: reporter activity of the elements a
    massively parallel reporter assay tested, as ``scripts/kron_dna/prep_reporter_store.py`` writes it
    (``values.json`` + ``values.f16``, NaN where nothing was measured). Kind ``value_binned``: a head predicts the
    number itself per cell and channel, which may be negative (log2 of RNA over DNA), trained with a Huber loss on
    the known cells (:func:`head_loss`) and scored by Pearson of predicted against measured over them. The layout
    and the window are :class:`MethylStore`'s."""
    kind = "value_binned"

    @property
    def swap(self) -> np.ndarray:
        """Each channel's partner on the other strand, from the channel ids: ``*_plus`` / ``*_minus`` (a stranded
        site), ``to_A`` / ``to_T`` and ``to_C`` / ``to_G`` (a change to a base is a change to its complement read
        on the other strand); every other channel is its own (reporter cell lines)."""
        ids, at = list(self.ids), {i: k for k, i in enumerate(self.ids)}
        pair = {"to_A": "to_T", "to_T": "to_A", "to_C": "to_G", "to_G": "to_C"}
        out = np.arange(len(ids))
        for k, i in enumerate(ids):
            other = (i[:-5] + "_minus" if i.endswith("_plus") else i[:-6] + "_plus" if i.endswith("_minus")
                     else pair.get(i))
            if other is not None:
                if other not in at:
                    raise ValueError(f"{self.path}: stranded channel {i} has no partner {other}")
                out[k] = at[other]
        return out

    @classmethod
    def open(cls, path: str | Path) -> "ValueStore":
        path = Path(path)
        raw = (path / "values.json").read_bytes()
        j = json.loads(raw)
        ids, cells, b = list(j["ids"]), int(j["cells"]), int(j["bin"])
        identity = dict(ids=ids, encoding=j["encoding"], bin=b, genome=j.get("genome"),
                        total_bases=int(j["total_bases"]), record_sha256=hashlib.sha256(raw).hexdigest())
        return cls(path=path, ids=ids, bin=b, genome=str(j.get("genome")), identity=identity,
                   fraction=np.memmap(path / "values.f16", dtype=np.float16, mode="r", shape=(cells, len(ids))))

    def reads(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        raise ValueError("a value store has no read counts")


@dataclass
class CpGStore(MethylStore):
    """A store ``scripts/kron_dna/prep_cpg_store.py`` wrote: the methylated fraction at single CpGs, nothing pooled
    (``cpg.json``, ``pos.i64`` the cytosines' layout bases, increasing, ``values.f16`` ``[sites, profiles]``, NaN =
    no value). It is a ``fraction_binned`` store with cells of one base: a per-base head predicts a logit per base
    and profile, and the loss and the score count the bases that are a measured CpG's cytosine, where the profile
    has a value. On the other strand the cytosine of the same CpG is the next base: a flipped window carries each
    site there, so the head reads a C followed by G either way."""
    pos: np.ndarray = None            # [sites] int64, increasing
    record = "cpg.json"

    @classmethod
    def open(cls, path: str | Path) -> "CpGStore":
        path = Path(path)
        raw = (path / "cpg.json").read_bytes()
        j = json.loads(raw)
        ids, n = list(j["ids"]), int(j["sites"])
        identity = dict(ids=ids, encoding=j["encoding"], bin=1, genome=j.get("genome"),
                        total_bases=int(j["total_bases"]), sites=n, record_sha256=hashlib.sha256(raw).hexdigest())
        return cls(path=path, ids=ids, bin=1, genome=str(j.get("genome")), identity=identity,
                   pos=np.memmap(path / "pos.i64", dtype=np.int64, mode="r", shape=(n,)),
                   fraction=np.memmap(path / "values.f16", dtype=np.float16, mode="r", shape=(n, len(ids))))

    def sites(self, at: int, take: int, flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """The store rows of the sites labelled in bases ``at:at + take`` and each one's place in the window (as
        read: reversed when ``flip``, and then on the CpG's other cytosine)."""
        shift = 1 if flip else 0
        a, z = np.searchsorted(self.pos, [at - shift, at + take - shift])
        at_base = np.asarray(self.pos[a:z]) + shift - at
        return np.arange(a, z), (take - 1 - at_base if flip else at_base)

    def window(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        """``[width, T, 2]`` float16 over bases ``at:at + take``: the fraction (0 where unknown) and 1 where it is
        known, both 0 at every base that is not a measured CpG's cytosine."""
        out = self.empty(width)
        rows, where = self.sites(at, take, flip)
        if len(rows):
            f = read_rows(self.fraction, int(rows[0]), int(rows[-1]) + 1).astype(np.float32)
            known = np.isfinite(f)
            out[where, :, 0] = np.where(known, f, 0.0)
            out[where, :, 1] = known
        return out

    def reads(self, at: int, take: int, width: int, flip: bool = False) -> np.ndarray:
        """``[width, T]`` float32: 1 at each known value (the store keeps no read counts: every site weighs the
        same)."""
        return self.window(at, take, width, flip)[..., 1].astype(np.float32)

    def differences(self, saved: dict) -> list[str]:
        return [f"{k}: checkpoint {saved.get(k)!r}, now {self.identity.get(k)!r}"
                for k in ("ids", "encoding", "bin", "genome", "total_bases", "sites")
                if saved.get(k) != self.identity.get(k)]


#: store kinds whose targets are per cell of the store's bin; and those of them that carry (value, known) per cell
BINNED = ("tracks_binned", "fraction_binned", "value_binned")
MASKED = ("fraction_binned", "value_binned")
HUBER = 1.0                              # value_binned: the residual (in the store's units) where the loss turns linear


def value_sums(pred: torch.Tensor, want: torch.Tensor, ok: torch.Tensor, bin: int,
               cmask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """A value head's summed Huber loss and the number of values it is summed over: ``pred`` [B, cells, T] the
    predicted numbers, ``want`` [B, cells, T, 2] (value, known), ``ok`` [B, L] per base. A cell counts where all its
    bases are supervised and its value is known."""
    m = _values(pool_ok(ok, bin).unsqueeze(-1), cmask) * want[..., 1].float()
    per = F.huber_loss(pred.float(), want[..., 0].float(), reduction="none", delta=HUBER)
    return (per * m).sum(), m.sum()


def channel_keys(store) -> list:
    """What makes two stores' channels the same output: for a label store its channel id (the same definition in
    every genome); for a track store (assay, target, biosample, strand) from its record, the assay folded so that
    the RNA-seq kinds agree (biosample terms are ENCODE's ontology names, shared by human and mouse tissues)."""
    if store.kind == "binary":
        return list(store.ids)
    if store.kind == "value_binned":                  # an assay's cell lines: the channel id says it all
        return [("reporter", "", i, "") for i in store.ids]
    record = getattr(store, "record", None) or {"tracks_binned": "binned.json",
                                                "fraction_binned": "methyl.json"}.get(store.kind, "dense.json")
    rec = json.loads((Path(store.path) / record).read_text())
    keys, seen = [], {}
    for i, t in zip(store.ids, rec.get("tracks") or [{}] * len(store.ids)):
        assay = "RNA-seq" if "RNA-seq" in str(t.get("assay", "")) else str(t.get("assay", ""))
        strand = i[-2:] if i.endswith(("_P", "_M")) else ""
        if store.kind == "fraction_binned":           # methylation: several experiments of one biosample are the
            bio = str(t.get("biosample") or i)        # biosample's first, second, ... channel, in the store's order
            seen[bio] = seen.get(bio, 0) + 1
            keys.append(("WGBS", "", bio if seen[bio] == 1 else f"{bio}#{seen[bio]}", ""))
            continue
        keys.append((assay, str(t.get("target") or ""), str(t.get("biosample") or i), strand))
    return keys


class SpeciesStores:
    """One further head's stores on several genomes (``--xhead-species``). The head's channels are the primary
    store's, then each further genome's channels that match none of them (an ``<genome>:``-prefixed id); a channel
    of a further genome that matches a primary one (:func:`channel_keys`: the same label, or the same assay, target,
    biosample and strand, e.g. DNase in liver) is that channel, trained by both genomes' windows. A row of genome
    ``g`` reads ``g``'s store into ``g``'s channels, zeros elsewhere; its channel mask (:meth:`mask`) is those
    channels, so the loss and the held-out score see only what the row has. Every part is of one kind; channels are
    shared only between stores whose targets are already normalised per track (pre-binned or label stores), since
    a per-base store's bytes decode with its own track's scale.

    A further genome's store may say itself how it shares, in ``share.json`` beside its record: ``{"share": "none"}``
    (every channel its own output: tracks whose values are of another kind than the primary's of the same name,
    e.g. cut counts against fold enrichment), or ``{"share": "key"}`` (the default), each with an optional
    ``"to": {channel id: primary channel id or null}`` that names a channel's output outright (the same experiment
    under another biosample name) or keeps it apart (null). ``to`` may also name a channel an earlier further genome
    brought (``<genome>:<id>``, genomes in the order given): several strains of one species then train one channel
    that the primary genome does not have."""

    def __init__(self, primary, extra: dict, share: bool = True) -> None:
        self.parts = [(None, primary)] + list(extra.items())
        kinds = {st.kind for _, st in self.parts}
        if len(kinds) != 1:
            raise ValueError(f"the stores of one head must be of one kind, got {sorted(kinds)}")
        self.kind = primary.kind
        if self.kind in BINNED and len({st.bin for _, st in self.parts}) != 1:
            raise ValueError("the pre-binned stores of one head must share a bin")
        share = share and self.kind != "tracks"
        self.primary, self.path, self.genome = primary, primary.path, primary.genome
        first = {}
        for k, key in enumerate(channel_keys(primary)):
            first.setdefault(key, k)
        self.cols = {None: np.arange(len(primary.ids))}
        self.ids = list(primary.ids)
        at = {i: k for k, i in enumerate(primary.ids)}
        for g, st in extra.items():
            cols = np.empty(len(st.ids), dtype=np.int64)
            own = Path(st.path) / "share.json"
            rule = json.loads(own.read_text()) if own.exists() else {}
            if rule.get("share", "key") not in ("key", "none"):
                raise ValueError(f"{own}: share is 'key' or 'none', got {rule.get('share')!r}")
            to, by_key = rule.get("to") or {}, share and rule.get("share", "key") == "key"
            if set(to) - set(st.ids):
                raise ValueError(f"{own}: 'to' names channels the store lacks: {sorted(set(to) - set(st.ids))}")
            taken = set()                             # a primary channel is shared with one channel of each genome:
            for k, key in enumerate(channel_keys(st)):  # a second experiment of that biosample gets its own channel
                named = to.get(st.ids[k], "") if share else ""
                if named:                             # the store names this channel's output
                    if named not in at or at[named] in taken:
                        raise ValueError(f"{own}: {st.ids[k]} -> {named}: no such channel in this head (the primary "
                                         "store's, or an earlier genome's own as <genome>:<id>), or it is taken already")
                    cols[k] = at[named]
                    taken.add(at[named])
                elif named is not None and by_key and key in first and first[key] not in taken:
                    cols[k] = first[key]
                    taken.add(first[key])
                else:
                    cols[k] = len(self.ids)
                    self.ids.append(f"{g}:{st.ids[k]}")
                    at[self.ids[-1]] = cols[k]        # a later genome's "to" may name it: strains of one species
            self.cols[g] = cols                       # share a channel the primary genome does not have
        # each channel's strand partner, in head columns; a channel two genomes share must have one partner
        sw = np.full(len(self.ids), -1)
        for g, st in self.parts:
            cols, mine = self.cols[g], self.cols[g][np.asarray(st.swap)]
            clash = (sw[cols] >= 0) & (sw[cols] != mine)
            if clash.any():
                raise ValueError(f"--xhead-species {g}: a shared stranded channel's partner differs between genomes")
            sw[cols] = mine
        self.swap = sw
        self.shared = {g: int((c < len(primary.ids)).sum()) for g, c in self.cols.items() if g is not None}
        if self.kind == "binary":
            pos = np.zeros(len(self.ids), dtype=np.int64)
            for g, st in self.parts:
                np.add.at(pos, self.cols[g], st.positives)
            self.positives = pos
        if self.kind in BINNED:
            self.bin = primary.bin
        self.identity = dict(primary.identity, species={g: dict(st.identity, path=str(st.path),
                                                                channels=self.cols[g].tolist())
                                                       for g, st in self.parts if g is not None})

    @property
    def dense(self):                                  # the primary's, for the size check against the primary genome
        return self.primary.dense

    @property
    def total_bases(self) -> int:
        return self.primary.total_bases

    def store_of(self, genome: str | None):
        return dict(self.parts)[genome]

    def mask(self, genome: str | None) -> np.ndarray:
        """``[T]`` bool: the channels a row of ``genome`` (None: the primary) supervises."""
        m = np.zeros(len(self.ids), dtype=bool)
        m[self.cols[genome]] = True
        return m

    def _place(self, part: np.ndarray, genome: str | None) -> np.ndarray:
        out = np.zeros(part.shape[:1] + (len(self.ids),) + part.shape[2:], dtype=part.dtype)
        cols = self.cols[genome]
        if len(cols) and cols[-1] - cols[0] + 1 == len(cols) and (np.diff(cols) == 1).all():
            out[:, cols[0]:cols[-1] + 1] = part       # a contiguous range (the primary's): a plain slice copy
        else:
            out[:, cols] = part
        return out

    def window(self, at: int, take: int, width: int, flip: bool = False, genome: str | None = None) -> np.ndarray:
        return self._place(self.store_of(genome).window(at, take, width, flip), genome)

    def empty(self, width: int) -> np.ndarray:
        """Zeros of a window's shape at the head's full width, left untouched (np.zeros maps them lazily: a row
        that reads nothing costs nothing, as with a plain store)."""
        e = self.primary.empty(width)
        return np.zeros(e.shape[:1] + (len(self.ids),) + e.shape[2:], dtype=e.dtype)

    def consts(self, device, genome: str | None = None) -> tuple:
        """Per channel, the primary store's constants where it has the channel, else the further genome's. With
        ``genome``: that genome's own constants on its channels, the shared ones included, which is what turns its
        rows' predictions back into signal (a shared output is trained on each genome's own normalised target, so
        each genome's rows decode with their own store's non-zero mean)."""
        out = None
        for g, st in reversed(self.parts):            # the primary written last, so its values stand on shared channels
            c = st.consts(device)
            if not c:                                 # a kind without constants (a methylation fraction)
                return ()
            if out is None:
                out = [torch.zeros((len(self.ids),) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device) for v in c]
            cols = torch.as_tensor(self.cols[g], device=c[0].device)
            for o, v in zip(out, c):
                o[cols] = v
        if genome is not None:
            cols = torch.as_tensor(self.cols[genome], device=out[0].device)
            for o, v in zip(out, self.store_of(genome).consts(device)):
                o[cols] = v
        return tuple(out)

    def scorer(self, bin: int = 1):
        sc = self.primary.scorer(bin)
        return Pearson(len(self.ids), sc.bin) if isinstance(sc, Pearson) else AveragePrecision(len(self.ids))

    def differences(self, saved: dict) -> list[str]:
        out = self.primary.differences({k: v for k, v in saved.items() if k != "species"})
        if saved.get("species") != self.identity.get("species"):
            out.append(f"species: checkpoint {sorted(saved.get('species') or {})}, now {sorted(self.identity['species'])}")
        return out


def train_counts(labels: np.ndarray, split: np.ndarray, bits: dict, step: int = 1 << 26) -> tuple[dict, int]:
    """Per channel of a bit-packed label array, its positives on the training split (code 1), and the split's bases."""
    pos = {k: 0 for k in bits}
    n = 0
    for a in range(0, len(labels), step):
        m = np.asarray(split[a:a + step]) == 1
        lab = np.asarray(labels[a:a + step])[m]
        n += int(m.sum())
        for k, b in bits.items():
            pos[k] += int(np.count_nonzero(lab & (1 << b)))
    return pos, n


def identity_channel_ids(identity: dict) -> list:
    """A head's channel ids, column by column, from a store identity as a checkpoint's stage or a run record keeps
    it: the primary's ``ids``, then each further genome's own channels as :class:`SpeciesStores` names them,
    ``<genome>:<id>``. A column several genomes train (strains of one species sharing a channel the primary lacks)
    bears the name of the genome that brought it, the first in the order given, as the live head's ``ids`` do:
    named by the last one instead, the column matched no channel of the new head and an ``--init`` left its
    readout row at fresh weights (the mouse strains' two shared channels, 21 Dec 2026). The primary's ids alone
    when a column beyond them is named by no genome."""
    primary = list(identity.get("ids") or [])
    out = list(primary)
    for g, e in (identity.get("species") or {}).items():
        for i, c in zip(e.get("ids") or [], e.get("channels") or []):
            c = int(c)
            if c >= len(primary):
                out += [None] * (c + 1 - len(out))
                if out[c] is None:
                    out[c] = f"{g}:{i}"
    return out if None not in out else primary


def store_of_record(entry: dict):
    """A head's store as a run record lists it (``xheads.stores[name]``): the store at its path, or, for a head
    with further genomes, the same :class:`SpeciesStores` (the channel map is checked against the record)."""
    st = open_store(entry["path"])
    if not entry.get("species"):
        return st
    out = SpeciesStores(st, {g: open_store(e["path"]) for g, e in entry["species"].items()})
    for g, e in entry["species"].items():
        if out.cols[g].tolist() != list(e["channels"]):
            raise ValueError(f"{entry['path']}: genome {g}'s channels moved since the run ({e['channels'][:6]} ...)")
    return out


def open_store(path: str | Path):
    """The store at ``path``: measured tracks (``dense.json``), pre-binned tracks (``binned.json``) or 0/1 labels
    (``splice.json``)."""
    path = Path(path)
    if (path / "binned.json").exists():
        return BinnedTrackStore.open(path)
    if (path / "methyl.json").exists():
        return MethylStore.open(path)
    if (path / "cpg.json").exists():
        return CpGStore.open(path)
    if (path / "values.json").exists():
        return ValueStore.open(path)
    if (path / "dense.json").exists():
        return TrackStore.open(path)
    if (path / "splice.json").exists() or (path / "labels.json").exists():
        return LabelStore.open(path)
    raise ValueError(f"{path} holds none of binned.json, dense.json (tracks), splice.json or labels.json (labels)")


# ------------------------------------------------------------------------------------------------- the loss

def targets_of(want: torch.Tensor, scales: torch.Tensor, nonzero_mean: torch.Tensor,
               is_rna: torch.Tensor) -> torch.Tensor:
    """Stored bytes ``[..., T]`` as the training target: decoded signal over the track's non-zero mean, to the
    power 0.75 for RNA-seq, soft square-root clip above 10 (AlphaGenome's and NTv3's scaling, as the NTv3 head)."""
    x = torch.expm1(want.float() / 255.0 * scales).clamp_min(0) / nonzero_mean
    x = torch.where(is_rna, x.clamp_min(1e-12).pow(0.75), x)
    return torch.where(x > 10, 2 * torch.sqrt(10 * x) - 10, x)


def signal_of(pred: torch.Tensor, nonzero_mean: torch.Tensor, is_rna: torch.Tensor) -> torch.Tensor:
    """The inverse of :func:`targets_of` up to the encoding: a non-negative prediction as log1p signal, the units
    track Pearson is scored in."""
    x = torch.where(pred > 10, ((pred + 10) / 2).pow(2) / 10, pred)
    x = torch.where(is_rna, x.clamp_min(0).pow(1 / 0.75), x)
    return torch.log1p((x * nonzero_mean).clamp_min(0))


def held_code_of(declared, has_four: bool | None = None) -> int:
    """Which split code a genome's held-out bases carry: 4, KronGenome's held-out chromosomes, or 3, NTv3's
    own test regions, which training does not touch either.

    ``declared``: the store manifest's ``held_out_chroms`` — a list, empty when the preparation held nothing
    out, or **None** when the manifest does not say. ``has_four``: whether the split file actually carries a
    4, or None when that has not been looked at.

    The manifest is the declaration and the split file is its consequence, so **the manifest wins where it
    speaks**: an empty list is the fact that none were held out, where a sample finding no 4 is an inference
    about every byte it did not look at.

    **Where nothing declares and nothing has been looked at, the answer is 4** — exactly what every run did
    before this fallback existed. Silence is not a reason to change a genome's score; the fallback is for
    genomes whose manifest says, in as many words, that nothing was held out."""
    if declared is not None:
        return 4 if declared else 3
    return 4 if has_four is None else (4 if has_four else 3)


def held_out_mask(split: torch.Tensor, species: list, code_of: dict) -> torch.Tensor:
    """``[B, L]`` 0/1: the positions the **evaluation** scores — each row's own genome's held-out code.

    ``split`` ``[B, L]`` the per-base split codes, ``species`` one entry per row (``-1`` the primary genome,
    else the index of an ``--ntv3-extra`` species), ``code_of`` species -> the code that genome's held-out
    bases carry. The primary carries **4**, KronGenome's held-out chromosomes. A genome prepared without
    them — ``ntv3_cattle`` and ``ntv3_rat`` have codes 1, 2 and 3 only — carries **3**, NTv3's own test
    regions, which training never touches either (training runs on code 1).

    Why it is per row and not one code for the batch: a human window drawn outside chr8/chr9 has no code 4,
    and must go on contributing nothing. Falling back for *it* would quietly add NTv3's test regions to the
    human score and break every comparison with a past evaluation.

    A code-3 score is a **weaker** held-out than a whole chromosome: NTv3's test regions are scattered, so
    training windows sit right beside them. The caller says which code each genome was scored on, and the two
    numbers do not belong in one column (19 Dec, the trainer: cattle and rat read `nan over 0 of 76 channels`
    because the evaluation asked every genome for code 4)."""
    codes = torch.tensor([int(code_of[int(s)]) for s in species], device=split.device).to(split.dtype)
    return (split == codes[:, None]).float()


def supervised(split: torch.Tensor, center: float = 1.0, skip: torch.Tensor | None = None) -> torch.Tensor:
    """``[B, L]`` 0/1: the positions a head trains on - the genome's training split (code 1, which leaves the
    held-out chromosomes and the benchmark's own validation and test regions out), the central ``center`` fraction
    of the window, and not ``skip`` (bases inside hidden JEPA blocks)."""
    ok = (split == 1).float()
    if center < 1.0:
        edge = int(round(ok.shape[1] * (1 - center) / 2))
        if edge:
            ok[:, :edge] = 0
            ok[:, -edge:] = 0
    if skip is not None:
        ok = ok * (~skip).float().to(ok.device)
    return ok


def _bce_sum(pred: torch.Tensor, want: torch.Tensor, ok: torch.Tensor, consts: tuple,
             cmask: torch.Tensor | None = None, keep: torch.Tensor | None = None) -> torch.Tensor:
    per = F.binary_cross_entropy_with_logits(pred.float(), want.float(), pos_weight=consts[0], reduction="none")
    return (per * _values(ok.unsqueeze(-1), cmask, keep)).sum()


def f1_sums(pred: torch.Tensor, want: torch.Tensor, ok: torch.Tensor, channels: torch.Tensor,
            keep: torch.Tensor | None = None) -> torch.Tensor:
    """Per row and per channel of ``channels`` of a binary head, over the supervised positions: the soft true
    positives (probability times label), the predicted positives (summed probability) and the labelled positives,
    as ``[3, B, C]``. ``pred`` [B, L, T] logits, ``want`` [B, L, T] labels, ``ok`` [B, L]. Sums over pieces of a
    window add, so a split forward gets the same loss (:func:`split_head_f1`). ``keep`` [B, L, T] bool: the known
    values (``LabelStore.keep``); a probability at an unknown value counts neither as a true nor as a predicted
    positive. (The mean probability of a window without positives still divides by the row's supervised positions:
    its unknown values, a few per window, are not taken out of that count.)"""
    m = ok.unsqueeze(-1).float()
    if keep is not None:
        m = m * keep[..., channels].to(m.dtype)
    p = torch.sigmoid(pred[..., channels].float()) * m
    y = want[..., channels].float() * m
    return torch.stack([(p * y).sum(1), p.sum(1), y.sum(1)])


def f1_from_sums(sums: torch.Tensor, n_ok: torch.Tensor, cmask: torch.Tensor | None = None) -> torch.Tensor:
    """The F1 term of a binary head, in the form of Tiberius's released loss (``custom_cce_f1_loss``; Gabriel et al.
    2024): per window and channel that has labelled positives, one minus the soft F1 of that channel over the window
    (2 TP / (predicted + labelled)); per window and channel without any, the mean predicted probability (the false
    positive rate), so coding called in an empty window costs too. Mean over the (row, channel) pairs that are
    supervised: ``n_ok`` [B] supervised positions per row (rows with none count nothing), ``cmask`` [B, C] the
    channels each row has (None: all). Tiberius sums over its three frame classes and adds the term at 2.0 to the
    cross-entropy; here it is a mean over channels, so a weight means the same for any number of them."""
    tp, pp, ap = sums.float()
    has = (ap > 0).float()
    live = (n_ok > 0).float().unsqueeze(-1).expand_as(tp)
    if cmask is not None:
        live = live * cmask.to(live.dtype)
    f1 = 2 * tp / (pp + ap + 1e-6)
    per = (1 - f1) * has + pp / n_ok.float().clamp_min(1).unsqueeze(-1) * (1 - has)
    return (per * live).sum() / live.sum().clamp_min(1)


def head_f1(pred: torch.Tensor, want: torch.Tensor, ok: torch.Tensor, channels: torch.Tensor,
            cmask: torch.Tensor | None = None, keep: torch.Tensor | None = None) -> torch.Tensor:
    """:func:`f1_from_sums` of a binary head on whole windows; ``cmask`` [B, T] and ``keep`` [B, L, T] as
    :func:`head_loss` takes them."""
    return f1_from_sums(f1_sums(pred, want, ok, channels, keep), ok.sum(1),
                        None if cmask is None else cmask[:, channels])


def split_head_f1(pieces: list, name: str, want: torch.Tensor, ok: torch.Tensor, channels: torch.Tensor, device,
                  cmask: torch.Tensor | None = None, keep: torch.Tensor | None = None) -> torch.Tensor:
    """:func:`head_f1` of head ``name`` from the pieces of ``forward_split``: each piece gives its rows' sums on its
    own card, and only those cross to ``device`` (as :func:`split_head_loss`)."""
    sums = torch.zeros(3, want.shape[0], len(channels), device=device)
    for p in pieces:
        part = f1_sums(p.x[name], want[p.rows, p.x_at[0]:p.x_at[1]].to(p.device),
                       ok[p.rows, p.x_at[0]:p.x_at[1]].to(p.device), channels.to(p.device),
                       None if keep is None else keep[p.rows, p.x_at[0]:p.x_at[1]].to(p.device)).to(device)
        sums[:, p.rows] = sums[:, p.rows] + part          # p.rows: the piece's rows (a slice or indices); a row cut
                                                          # along its length comes in several pieces, which add
    return f1_from_sums(sums, ok.sum(1).to(device), None if cmask is None else cmask[:, channels.to(cmask.device)].to(device))


def softmax_sums(pred: torch.Tensor, want: torch.Tensor, ok: torch.Tensor, groups: list,
                 cmask: torch.Tensor | None = None) -> torch.Tensor:
    """For a head whose store has exclusive groups of channels (one state per base, ``LabelStore.exclusive``): the
    summed cross-entropy of a softmax over each group against the labelled state, and the number of (position,
    group) values it is summed over, as ``[2]``. ``pred`` [B, L, T] logits, ``want`` [B, L, T] labels, ``ok`` [B, L],
    ``groups`` index tensors, ``cmask`` [B, T] the channels each row has. A position without a labelled state in a
    group (padding) counts nothing. Sums over pieces of a window add (:func:`split_head_softmax`)."""
    tot = pred.new_zeros((), dtype=torch.float32)
    n = pred.new_zeros((), dtype=torch.float32)
    for g in groups:
        g = g.to(pred.device)
        y = want[..., g].float()
        m = ok.float() * (y.sum(-1) > 0).float()
        if cmask is not None:
            m = m * cmask[:, g].to(m.dtype).amin(1, keepdim=True)
        tot = tot - ((y * F.log_softmax(pred[..., g].float(), dim=-1)).sum(-1) * m).sum()
        n = n + m.sum()
    return torch.stack([tot, n])


def head_softmax(pred: torch.Tensor, want: torch.Tensor, ok: torch.Tensor, groups: list,
                 cmask: torch.Tensor | None = None) -> torch.Tensor:
    """The mean cross-entropy per supervised position and exclusive group (:func:`softmax_sums`)."""
    tot, n = softmax_sums(pred, want, ok, groups, cmask)
    return tot / n.clamp_min(1)


def split_head_softmax(pieces: list, name: str, want: torch.Tensor, ok: torch.Tensor, groups: list, device,
                       cmask: torch.Tensor | None = None) -> torch.Tensor:
    """:func:`head_softmax` of head ``name`` from the pieces of ``forward_split``: only two sums per piece cross to
    ``device`` (as :func:`split_head_loss`)."""
    sums = torch.zeros(2, device=device)
    for p in pieces:
        sums = sums + softmax_sums(p.x[name], want[p.rows, p.x_at[0]:p.x_at[1]].to(p.device),
                                   ok[p.rows, p.x_at[0]:p.x_at[1]].to(p.device), groups,
                                   None if cmask is None else cmask[p.rows].to(p.device)).to(device)
    return sums[0] / sums[1].clamp_min(1)


def exclusive_groups(store) -> list:
    """A head's exclusive channel groups as index tensors, in the head's own channel order: the store's, or for
    per-species stores the primary's (its channels come first, in its order); [] when it has none."""
    st = getattr(store, "primary", store)
    return [torch.as_tensor(g, dtype=torch.long) for g in getattr(st, "exclusive", None) or []]


def _values(m: torch.Tensor, cmask: torch.Tensor | None, keep: torch.Tensor | None = None) -> torch.Tensor:
    """A position mask ``[B, L, 1]`` times the rows' channel mask ``[B, T]`` (None: every channel) times a mask per
    value ``keep`` ``[B, L, T]`` (None: every value)."""
    m = m if cmask is None else m * cmask.to(m.dtype).unsqueeze(1)
    return m if keep is None else m * keep.to(m.dtype)


def _n_values(ok: torch.Tensor, t: int, cmask: torch.Tensor | None, keep: torch.Tensor | None = None) -> torch.Tensor:
    """The number of supervised (position, channel) values: ``ok`` [B, L] summed over the channels each row has,
    less the values a per-value mask ``keep`` [B, L, T] leaves out (None: none)."""
    if keep is not None:
        return _values(ok.unsqueeze(-1), cmask, keep).sum().clamp_min(1)
    return (ok.sum() * t if cmask is None else (ok.sum(1) * cmask.to(ok.dtype).sum(1)).sum()).clamp_min(1)


def fraction_sums(pred: torch.Tensor, want: torch.Tensor, ok: torch.Tensor, bin: int,
                  cmask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """A fraction head's summed cross-entropy and the number of values it is summed over: ``pred`` [B, cells, T]
    logits, ``want`` [B, cells, T, 2] (fraction, known), ``ok`` [B, L] per base. A cell counts where all its bases
    are supervised and its fraction is known. The cross-entropy of a fraction f is that of f methylated and 1 - f
    unmethylated reads, least at the logit of f."""
    m = _values(pool_ok(ok, bin).unsqueeze(-1), cmask) * want[..., 1].float()
    per = F.binary_cross_entropy_with_logits(pred.float(), want[..., 0].float(), reduction="none")
    return (per * m).sum(), m.sum()


def span_of(ok: torch.Tensor, unit: int) -> tuple[int, int] | None:
    """The smallest stretch of window bases, widened to multiples of ``unit``, that holds every supervised position
    of ``ok`` [B, L]; None when nothing is supervised. The heads run on it alone (``KronGenome.x_span``)."""
    cols = torch.nonzero(ok.sum(0) > 0)
    if not cols.numel():
        return None
    lo, hi = int(cols[0]) // unit * unit, -(-(int(cols[-1]) + 1) // unit) * unit
    return lo, min(hi, ok.shape[1])


def pool_bins(x: torch.Tensor, bin: int) -> torch.Tensor:
    """``[B, L, T]`` -> ``[B, L / bin, T]``: the mean over each bin (``bin`` divides L, as spans are whole core steps)."""
    if bin == 1:
        return x
    b, length, t = x.shape
    return x.reshape(b, length // bin, bin, t).mean(2)


def pool_ok(ok: torch.Tensor, bin: int) -> torch.Tensor:
    """``[B, L]`` -> ``[B, L / bin]``: a bin is supervised when all its bases are."""
    if bin == 1:
        return ok
    b, length = ok.shape
    return ok.reshape(b, length // bin, bin).amin(2)


def binned_targets(want: torch.Tensor, ok: torch.Tensor, consts: tuple, bin: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A track head's training targets and mask at ``bin`` bases: the per-base targets (:func:`targets_of`) averaged
    over each bin, so a binned head learns the bin's mean signal in the same units as a per-base head."""
    return pool_bins(targets_of(want, *consts), bin), pool_ok(ok, bin)


def for_cells(want: torch.Tensor, consts: tuple, channels: torch.Tensor) -> tuple[torch.Tensor, tuple, torch.Tensor]:
    """A conditioned head's targets: the head has one output per assay, and each window is scored against the
    channels of the cell type it was given. ``want`` ``[B, L, T]`` stored targets (or ``[B, cells, T, k]`` of a
    pre-binned store), ``consts`` the store's per-channel constants, ``channels`` ``[B, A]``: per window and assay
    the store channel of that window's cell, -1 where the cell has no such track. Returns ``want`` with the A chosen
    channels, the constants as ``[B, 1, A]`` (they broadcast as the per-channel ones do) and the ``cmask`` ``[B, A]``
    of the assays each window has: what :func:`head_loss` takes in place of the store's own."""
    has = channels >= 0
    at = channels.clamp_min(0).long().to(want.device)
    index = at[:, None, :].expand(-1, want.shape[1], -1)
    if want.dim() == 4:
        index = index[..., None].expand(-1, -1, -1, want.shape[3])
    picked = tuple(c[at.to(c.device)].unsqueeze(1) if torch.is_tensor(c) and c.dim() == 1 else c for c in consts)
    return want.gather(2, index), picked, has


def head_loss(pred: torch.Tensor, want: torch.Tensor, ok: torch.Tensor, consts: tuple,
              kind: str = "tracks", bin: int = 1, cmask: torch.Tensor | None = None,
              keep: torch.Tensor | None = None) -> torch.Tensor:
    """The head's loss on a whole window: ``pred`` [B, L, T] raw outputs, ``want`` [B, L, T] stored targets, ``ok``
    [B, L] from :func:`supervised`, ``consts`` the store's on ``pred``'s device. ``kind`` "tracks": the NTv3 head's
    Poisson-multinomial on scaled signal; "binary": weighted BCE, the mean over supervised values. ``cmask`` [B, T]:
    the channels each row supervises (a further species' rows, ``SpeciesStores``); None: all. ``keep`` [B, cells, T]
    bool, for a pre-binned store: the values that count (``BinnedTrackStore.keep``: a unique-reads channel
    is left out where it disagrees with its multi version); for a binary store ``[B, L, T]``, the values that are
    known (``LabelStore.keep``: a base the store marks unknown is neither a positive nor a negative); None: all."""
    if keep is not None and kind not in ("tracks_binned", "binary"):
        raise ValueError("keep is a per-cell mask of a pre-binned track store, or a per-base mask of a label store")
    if kind == "binary":
        if bin != 1:
            raise ValueError("a binary head predicts per base")
        return _bce_sum(pred, want, ok, consts, cmask, keep) / _n_values(ok, pred.shape[-1], cmask, keep)
    if kind in MASKED:
        tot, n = (value_sums if kind == "value_binned" else fraction_sums)(pred, want, ok, bin, cmask)
        return tot / n.clamp_min(1)
    y, m = (want[..., 0].float(), pool_ok(ok, bin)) if kind == "tracks_binned" else binned_targets(want, ok, consts, bin)
    return G.poisson_multinomial_loss(F.softplus(pred.float()), y, _values(m.unsqueeze(-1), cmask, keep))


def head_loss_parts(pred: torch.Tensor, want: torch.Tensor, ok: torch.Tensor, consts: tuple, bin: int = 1,
                    kind: str = "tracks", cmask: torch.Tensor | None = None,
                    keep: torch.Tensor | None = None) -> dict:
    """The same for one piece of a split window, on the piece's card: the sums
    :func:`kron_dna.genome.poisson_multinomial_combine` joins on the first card into :func:`head_loss`'s value."""
    y, m = (want[..., 0].float(), pool_ok(ok, bin)) if kind == "tracks_binned" else binned_targets(want, ok, consts, bin)
    return G.poisson_multinomial_parts(F.softplus(pred.float()), y, _values(m.unsqueeze(-1), cmask, keep))


def split_head_loss(pieces: list, name: str, want: torch.Tensor, ok: torch.Tensor, consts_on, device,
                    kind: str = "tracks", bin: int = 1, cmask: torch.Tensor | None = None,
                    keep: torch.Tensor | None = None) -> torch.Tensor:
    """:func:`head_loss` of head ``name`` from the pieces of ``forward_split``: targets go from the host to each
    piece's card, only per-(row, track) sums cross to ``device``. ``consts_on(device)`` gives that card's constants.
    Each piece's outputs cover its ``x_at`` bases (the model's ``x_span`` within the piece); ``ok`` must be zero
    outside the span, which :func:`span_of` guarantees."""
    if keep is not None and kind not in ("tracks_binned", "binary"):
        raise ValueError("keep is a per-cell mask of a pre-binned track store, or a per-base mask of a label store")
    cm = (lambda p: None) if cmask is None else (lambda p: cmask[p.rows].to(p.device))
    kp = (lambda p: None) if keep is None else (lambda p: keep[p.rows, p.x_at[0] // bin:p.x_at[1] // bin].to(p.device))
    if kind in MASKED:
        sums_of = value_sums if kind == "value_binned" else fraction_sums
        sums = [sums_of(p.x[name], want[p.rows, p.x_at[0] // bin:p.x_at[1] // bin].to(p.device),
                              ok[p.rows, p.x_at[0]:p.x_at[1]].to(p.device), bin, cm(p)) for p in pieces]
        return sum(t.to(device) for t, _ in sums) / sum(n.to(device) for _, n in sums).clamp_min(1)
    if kind == "binary":
        tot = sum(_bce_sum(p.x[name], want[p.rows, p.x_at[0]:p.x_at[1]].to(p.device),
                           ok[p.rows, p.x_at[0]:p.x_at[1]].to(p.device), consts_on(p.device), cm(p), kp(p)).to(device)
                  for p in pieces)                    # kp: per base here (a binary head's bin is 1)
        return tot / _n_values(ok, want.shape[-1], cmask, None if keep is None else keep.to(ok.device)).to(device)
    cell = bin if kind == "tracks_binned" else 1      # a pre-binned store's targets are per cell, not per base
    parts = [(p.rows, head_loss_parts(p.x[name], want[p.rows, p.x_at[0] // cell:p.x_at[1] // cell].to(p.device),
                                      ok[p.rows, p.x_at[0]:p.x_at[1]].to(p.device), consts_on(p.device), bin, kind,
                                      cm(p), kp(p)))
             for p in pieces]
    return G.poisson_multinomial_combine(parts, want.shape[0], device)


class Pearson:
    """Running per-channel Pearson of predicted against measured log1p signal at ``bin`` bases (128: the track
    benchmark's resolution), over the positions given."""

    def __init__(self, n: int, bin: int = 128) -> None:
        self.bin = bin
        self.n = torch.zeros(n, dtype=torch.float64)  # bins added, per channel
        self.s = [torch.zeros(n, dtype=torch.float64) for _ in range(5)]

    def add(self, pred_log1p: torch.Tensor, want_log1p: torch.Tensor, cmask: torch.Tensor | None = None,
            pmask: torch.Tensor | None = None, vmask: torch.Tensor | None = None,
            weight: torch.Tensor | None = None) -> None:
        """``[B, L, T]`` each; whole bins only. ``cmask`` [B, T]: the channels each row counts for (None: all).
        ``pmask`` [B, L]: the positions that count (None: all); a bin counts only when all its positions do, so
        padding and positions outside the held-out contigs never enter the score. ``weight`` [B, L, T], not
        negative: how much each value counts (a methylation cell's reads, ``MethylStore.reads``), its mean over
        the bin; the result is then the weighted Pearson."""
        b, length, t = pred_log1p.shape
        keep = length - length % self.bin
        if not keep:
            return
        w = torch.ones(b, t, dtype=torch.float64) if cmask is None else cmask.double().cpu()
        w = w.unsqueeze(1).expand(b, keep // self.bin, t)
        if pmask is not None:
            pm = pmask[:, :keep].bool().cpu().reshape(b, -1, self.bin).all(2)
            w = w * pm.unsqueeze(-1).double()
        if vmask is not None:                    # [B, L, T]: the values that count (a known methylation cell)
            w = w * vmask[:, :keep].bool().cpu().reshape(b, -1, self.bin, t).all(2).double()
        if weight is not None:
            w = w * weight[:, :keep].double().cpu().reshape(b, -1, self.bin, t).mean(2).clamp_min(0)
        w = w.reshape(-1, t)
        x = pred_log1p[:, :keep].double().reshape(b, -1, self.bin, t).mean(2).reshape(-1, t).cpu()
        y = want_log1p[:, :keep].double().reshape(b, -1, self.bin, t).mean(2).reshape(-1, t).cpu()
        self.n += w.sum(0)
        for acc, v in zip(self.s, ((w * x).sum(0), (w * y).sum(0), (w * x * y).sum(0), (w * x * x).sum(0),
                                   (w * y * y).sum(0))):
            acc += v

    def value(self) -> np.ndarray:
        """Per channel; NaN where either side is constant or nothing was added."""
        n = self.n.numpy()
        sx, sy, sxy, sxx, syy = (v.numpy() for v in self.s)
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = sxy / n - sx * sy / n ** 2
            vx, vy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
            r = cov / np.sqrt(vx * vy)
        return np.where((n > 0) & (vx > 1e-12) & (vy > 1e-12), r, np.nan)


class AveragePrecision:
    """Per-channel average precision of a binary head's logits against its 0/1 labels over the positions added
    (positives are about 1 base in 16,000 for splice sites, so AUROC would say little). Every positive is kept;
    of the negatives, those scoring above a floor that keeps about the top 2 % of each batch, which decide the
    ranking near the positives; the rest count as ranked below everything kept."""

    def __init__(self, n: int, keep: float = 0.02) -> None:
        self.keep, self.n = keep, 0                    # n: positives seen, all channels
        self.pos = [[] for _ in range(n)]
        self.neg = [[] for _ in range(n)]
        self.neg_total = [0] * n
        self.floor = [float("-inf")] * n              # above it every negative of every batch was kept

    def add(self, pred: torch.Tensor, want: torch.Tensor, cmask: torch.Tensor | None = None,
            pmask: torch.Tensor | None = None, vmask: torch.Tensor | None = None) -> None:
        """``[B, L, T]`` logits and 0/1 labels; ``cmask`` [B, T]: the channels each row counts for (None: all);
        ``pmask`` [B, L]: the positions that count (None: all); ``vmask`` [B, L, T]: the values that count (None:
        all; ``LabelStore.keep``: a value the store marks unknown is neither a positive nor a negative)."""
        b, length, t = pred.shape
        x, y = pred.detach().float().reshape(-1, t).cpu(), want.reshape(-1, t).cpu() > 0
        w = (torch.ones(b, t, dtype=torch.bool) if cmask is None else cmask.bool().cpu()).unsqueeze(1)
        w = w.expand(b, length, t)
        if pmask is not None:
            w = w & pmask.bool().cpu().unsqueeze(-1)
        if vmask is not None:
            w = w & vmask.bool().cpu()
        w = w.reshape(-1, t)
        for k in range(t):
            p, q = x[y[:, k] & w[:, k], k], x[~y[:, k] & w[:, k], k]
            self.pos[k].append(p)
            self.neg_total[k] += int(q.numel())
            if q.numel():
                top = max(1, int(q.numel() * self.keep))
                kept = torch.topk(q, top).values
                self.neg[k].append(kept)
                if top < q.numel():
                    self.floor[k] = max(self.floor[k], float(kept.min()))
            self.n += int(p.numel())

    def value(self) -> np.ndarray:
        """Per channel; NaN without a positive. Exact for positives above the floor (the highest of the batches' lowest
        kept negatives); a positive below it is placed after every negative (a lower bound on its precision)."""
        out = np.full(len(self.pos), np.nan)
        for k in range(len(self.pos)):
            p = torch.cat(self.pos[k]) if self.pos[k] else torch.zeros(0)
            if not p.numel():
                continue
            q = torch.cat(self.neg[k]) if self.neg[k] else torch.zeros(0)
            floor = self.floor[k]
            # precision at each positive's own score, ties included (review 23 Nov: counting only strictly higher
            # negatives gave a constant classifier AP 1.0): positives and negatives scoring >= it, as a threshold
            # at that score would keep them (sklearn's average_precision for distinct scores, exact under ties)
            p_up = torch.sort(p).values
            q_up = torch.sort(q).values if q.numel() else q
            pos_ge = (p.numel() - torch.searchsorted(p_up, p, right=False)).double()
            neg_ge = (q.numel() - torch.searchsorted(q_up, p, right=False)).double() if q.numel() else \
                torch.zeros_like(pos_ge)
            neg_ge = torch.where(p >= floor, neg_ge, torch.full_like(neg_ge, float(self.neg_total[k])))
            out[k] = float((pos_ge / (pos_ge + neg_ge)).mean())
        return out


def positions_at(ok: torch.Tensor, length: int) -> torch.Tensor:
    """A per-base mask ``ok`` [B, L] at the resolution of a prediction of ``length`` positions (L a multiple of it):
    a position counts only when every base it covers does."""
    f = max(1, ok.shape[1] // max(1, length))
    return ok[:, :length * f].reshape(ok.shape[0], length, f).min(-1).values > 0


def scored_n(scorer) -> int:
    """What a scorer counted, as one number: a Pearson's bins (of its most-counted channel; channels differ when rows
    carry channel masks), an average precision's positives."""
    n = scorer.n
    return int(n.max()) if torch.is_tensor(n) else int(n)


def eval_pair(store, pred: torch.Tensor, want: torch.Tensor, consts: tuple, bin: int = 1
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """What the store's scorer is given for held-out rows: predicted and measured log1p signal for tracks, logits and
    labels for binary heads."""
    if store.kind == "binary":
        return pred.float(), want
    if store.kind == "fraction_binned":               # score with ``vmask=want[..., 1]``: the known cells only
        return torch.sigmoid(pred.float()), want[..., 0].float()
    if store.kind == "value_binned":                  # the same: the known cells only
        return pred.float(), want[..., 0].float()
    if store.kind == "tracks_binned":                 # the cell means of log1p signal, stored
        return signal_of(F.softplus(pred.float()), consts[1], consts[2]), want[..., 1].float()
    # a binned head's prediction is its bin's mean; the target side is the bin's mean of log1p signal
    return signal_of(F.softplus(pred.float()), consts[1], consts[2]), pool_bins(want.float() / 255.0 * consts[0], bin)


# ------------------------------------------------------------------------------------------------ the stage

@dataclass
class StagePlan:
    """The settings of a continuation stage (the command line's; a resume must give the same)."""
    heads: list[str]                       # every registered head, in registration order
    head_only: int = 200                   # labelled updates with the inherited weights frozen, before joint training
    lr_inherited: float = 4e-5             # peak rate of the inherited groups in joint training
    lr_head: float = 4e-4                  # peak rate of each new head
    warmup_inherited: int = 200            # joint updates to the inherited peak
    warmup_head: int = 200                 # a head's own labelled updates to its peak
    core_scale: float = 1.0                # the core side's rate as a share of the inherited rate (--core-lr-scale)

    def to_dict(self) -> dict:
        """The settings as a checkpoint stores them. ``core_scale`` is written only when it is not 1, so a stage
        saved before the setting existed still compares equal to the same run started again."""
        out = dict(self.__dict__)
        if out["core_scale"] == 1.0:
            del out["core_scale"]
        return out


class Stage:
    """Where a continuation stands. ``state`` is what the checkpoint stores:

    - ``phase``: "head-only" or "joint";
    - ``stage_step``: optimizer steps taken in this stage;
    - ``joint_step``: of them, in joint training;
    - ``updates[name]``: labelled optimizer updates head ``name`` has taken;
    - ``active[name]``: the stage step at which the head's data was adopted (absent: registered, no data yet);
    - ``stores[name]``: the identity of the store it trains on (:attr:`TrackStore.identity`).
    """

    def __init__(self, plan: StagePlan, state: dict | None = None) -> None:
        self.plan = plan
        self.state = state if state is not None else dict(
            phase="head-only" if plan.head_only > 0 else "joint", stage_step=0, joint_step=0,
            updates={h: 0 for h in plan.heads}, active={}, stores={})
        if state is not None:
            unknown = set(self.state["updates"]) ^ set(plan.heads)
            if unknown:
                raise ValueError(f"the checkpoint's stage has other heads than this run: {sorted(unknown)}")

    def activate(self, name: str, identity: dict, rebuilt: bool = False, species_added: bool = False,
                 species_reunit: bool = False) -> None:
        """Adopt head ``name``'s store at this step (a checkpoint boundary); a second call must give the same store.
        ``rebuilt``: the store was built again (another record) with every channel id and every constant the head
        decodes with unchanged, so the head goes on; the change is kept in the state's ``store_changes`` (head,
        stage step, the record before and after). ``species_added``: the store has further genomes the head was
        not trained on before (the head's outputs and every genome it had are unchanged), kept in ``store_changes``
        the same way with ``was`` None. ``species_reunit``: a further genome's store was built again in another
        unit, so its scales and non-zero means moved with its record and path (its channel ids, bin, genome, size
        and head columns did not). That genome's rows decode with their own store's constants
        (:meth:`SpeciesStores.consts`), so the head goes on and trains those rows toward the new target; the change
        is kept in ``store_changes`` with the constants before and after. The primary store's constants are never
        excused: every row of the primary genome decodes with them. Anything else that differs is still refused."""
        if name not in self.state["updates"]:
            raise ValueError(f"head {name!r} is not registered: {self.plan.heads}")
        saved = self.state["stores"].get(name)
        if saved is not None and saved != identity:
            moved = store_differences(saved, identity)
            new = {f"species.{g}" for g in set(identity.get("species") or {}) - set(saved.get("species") or {})}
            reunit = ("record_sha256", "path") + CONSTANTS
            left = [m for m in moved if not (species_added and m in new)
                    and not (rebuilt and m.endswith(("record_sha256", ".path")))
                    and not (species_reunit and m.startswith("species.") and m.count(".") >= 2
                             and m.rsplit(".", 1)[1] in reunit)]
            if left:
                consts = [m for m in left if m.startswith("species.") and m.rsplit(".", 1)[1] in CONSTANTS]
                raise ValueError(f"head {name!r} was activated on another store ({', '.join(left)} differ)"
                                 + ("" if rebuilt else "; a store rebuilt with the same channels and constants is "
                                                       "taken with rebuilt=True")
                                 + ("" if species_added or not new else "; further genomes added to it with "
                                                                         "species_added=True")
                                 + ("" if species_reunit or not consts else "; a further genome's store rebuilt in "
                                    "another unit (its own scales and non-zero means) with species_reunit=True"))
            records = lambda i: {"": i.get("record_sha256"),
                                 **{g: e.get("record_sha256") for g, e in (i.get("species") or {}).items()}}
            was, now = records(saved), records(identity)
            before, after = saved.get("species") or {}, identity.get("species") or {}
            consts = lambda g: {k: [before[g].get(k), after[g].get(k)] for k in CONSTANTS
                                if g in before and g in after and before[g].get(k) != after[g].get(k)}
            self.state.setdefault("store_changes", []).extend(
                dict(head=name, genome=g or None, stage_step=self.state["stage_step"], was=was.get(g), now=now.get(g),
                     **(consts(g) if g else {}))
                for g in sorted(now) if was.get(g) != now.get(g) or (g and consts(g)))
            self.state["stores"][name] = identity
        if saved is None:
            self.state["stores"][name] = identity
            self.state["active"][name] = self.state["stage_step"]

    @property
    def active(self) -> list[str]:
        return [h for h in self.plan.heads if h in self.state["active"]]

    @property
    def inherited_trains(self) -> bool:
        return self.state["phase"] == "joint"

    def lr_inherited(self, factor: float = 1.0) -> float:
        """The inherited groups' rate at the next update (0 in the head-only phase). ``factor`` is the run's own
        schedule at this step as a share of its peak (genome_lr / --lr: warmup, cosine, cooldown), so the stage
        scales the scheduled rate and never replaces it."""
        if not self.inherited_trains:
            return 0.0
        return self.plan.lr_inherited * factor \
            * min(1.0, (self.state["joint_step"] + 1) / max(self.plan.warmup_inherited, 1))

    def lr_head(self, name: str, factor: float = 1.0) -> float:
        """Head ``name``'s rate at its next labelled update (0 before its data is adopted), under the same ``factor``."""
        if name not in self.state["active"]:
            return 0.0
        return self.plan.lr_head * factor \
            * min(1.0, (self.state["updates"][name] + 1) / max(self.plan.warmup_head, 1))

    def stepped(self, labelled: list[str]) -> str | None:
        """Record one optimizer step in which the heads ``labelled`` had supervised positions. Returns
        "joint" at the step the stage leaves the head-only phase (the caller saves a checkpoint and scores there)."""
        s = self.state
        for h in labelled:
            s["updates"][h] += 1
        s["stage_step"] += 1
        if s["phase"] == "joint":
            s["joint_step"] += 1
            return None
        first = self.active[:1]
        if first and s["updates"][first[0]] >= self.plan.head_only:
            s["phase"] = "joint"
            return "joint"
        return None


CONSTANTS = ("scales", "nonzero_mean")       # what a store's rows decode with


def store_differences(saved: dict, now: dict) -> list[str]:
    """The fields in which two store identities differ; a further genome's fields are named ``species.<genome>.<field>``
    (a genome on one side only: ``species.<genome>``)."""
    out = sorted(k for k in set(saved) | set(now) if k != "species" and saved.get(k) != now.get(k))
    a, b = saved.get("species") or {}, now.get("species") or {}
    for g in sorted(set(a) | set(b)):
        if g not in a or g not in b:
            out.append(f"species.{g}")
            continue
        out += [f"species.{g}.{k}" for k in sorted(set(a[g]) | set(b[g])) if a[g].get(k) != b[g].get(k)]
    return out


def added_heads(saved_plan: dict, plan: StagePlan) -> list[str]:
    """The heads ``plan`` registers beyond a checkpoint's ``saved_plan``, when every other setting is the same and
    the checkpoint's heads come first in the same order; raises ValueError otherwise (a head removed, reordered, or
    another setting changed: that is another stage, not a continuation)."""
    old, new = list(saved_plan["heads"]), list(plan.heads)
    rest_old = {k: v for k, v in saved_plan.items() if k != "heads"}
    rest_new = {k: v for k, v in plan.to_dict().items() if k != "heads"}
    if rest_old != rest_new:
        raise ValueError(f"the stage was started with other settings: {rest_old}, now {rest_new}")
    if new[:len(old)] != old:
        raise ValueError(f"the checkpoint's heads {old} must come first and in this order, got {new}")
    return new[len(old):]


def extend_state(state: dict, added: list[str]) -> dict:
    """A checkpoint's stage ``state`` with ``added`` heads registered: no labelled update yet, not active; the
    phase and every other head's counts stand, so a head added in joint training starts on its own warmup while
    nothing else restarts."""
    out = dict(state, updates=dict(state["updates"]))
    for h in added:
        out["updates"][h] = 0
    return out


def merge_optimizer_state(saved: dict, fresh: dict, n_old_groups: int) -> dict:
    """An optimizer state for a model that gained heads: ``saved`` (the checkpoint's) for its first ``n_old_groups``
    groups, ``fresh`` (this run's new optimizer) for the groups after them. The groups are role-ordered
    (:func:`param_groups`: inherited, the core side where it has its own rate, then each head in registration
    order), so a head appended at the end leaves
    every earlier parameter's index unchanged; that is checked, group by group."""
    if len(saved["param_groups"]) != n_old_groups or len(fresh["param_groups"]) < n_old_groups:
        raise ValueError(f"the checkpoint's optimizer has {len(saved['param_groups'])} groups, expected {n_old_groups}")
    for k in range(n_old_groups):
        a, b = saved["param_groups"][k], fresh["param_groups"][k]
        if a["params"] != b["params"] or a.get("role") != b.get("role"):
            raise ValueError(f"optimizer group {k} ({b.get('role')}) does not hold the checkpoint's parameters")
    return dict(state=dict(saved["state"]),
                param_groups=list(saved["param_groups"]) + list(fresh["param_groups"][n_old_groups:]))


def param_groups(model: G.KronGenome, weight_decay: float = 0.1, core_apart: bool = False) -> list[dict]:
    """AdamW groups for a stage: the inherited weights (decayed, then norms/biases/embeddings as genome-train splits
    them) and one pair per further head, each tagged ``role`` ("inherited" or the head's name) so a rate goes to it.
    ``core_apart`` (--core-lr-scale): the inherited weights in two roles, "inherited" first for the decoder or fused
    layer and the base heads reading it, then "core" for what --freeze-core would freeze
    (:func:`kron_dna.genome.reads_core` false: stem, down path, core, its norm, context rows, the heads on the core
    itself). The first group stays an "inherited" one, so the rate a log reads from it is the run's own."""
    def decays(n: str, p: torch.Tensor) -> bool:
        # a gene decoder's maps (xheads.NAME.crf.*, kron_dna.genecrf) are scores of a path, stored 8 and 32 times
        # their value per base so that one rate trains them: a decay would pull hardest on exactly those
        return p.ndim >= 2 and "context" not in n and ".crf." not in n

    groups = []
    named = [(n, p) for n, p in model.named_parameters()]
    inherited = [(n, p) for n, p in named if not n.startswith("xheads.")]
    first = [("inherited", inherited)]
    if core_apart:
        first = [("inherited", [(n, p) for n, p in inherited if G.reads_core(n)]),
                 ("core", [(n, p) for n, p in inherited if not G.reads_core(n)])]
        if not first[0][1] or not first[1][1]:
            raise ValueError("--core-lr-scale: this model has no core side or no decoder side to give two rates")
    for role, rows in first + [
            (h, [(n, p) for n, p in named if n.startswith(f"xheads.{h}.")]) for h in model.xheads]:
        groups.append(dict(params=[p for n, p in rows if decays(n, p)], weight_decay=weight_decay, role=role))
        groups.append(dict(params=[p for n, p in rows if not decays(n, p)], weight_decay=0.0, role=role))
    return groups


def parse_cycle(spec: str, heads: list[str]) -> list[set[str]]:
    """``--xhead-cycle``: groups split by ';', heads by ','. Every name a registered head, every head in a group."""
    groups = [{h.strip() for h in g.split(",") if h.strip()} for g in spec.split(";")]
    if any(not g for g in groups):
        raise ValueError(f"--xhead-cycle {spec!r}: an empty group")
    unknown = sorted(set().union(*groups) - set(heads))
    missing = [h for h in heads if not any(h in g for g in groups)]
    if unknown or missing:
        raise ValueError(f"--xhead-cycle {spec!r}: " + "; ".join(
            ([f"not a head: {unknown}"] if unknown else []) + ([f"in no group: {missing}"] if missing else [])))
    return groups


def parse_scales(specs: list[str], heads: list[str]) -> dict[str, float]:
    """``--xhead-scale NAME=W`` (repeatable): the factor on head NAME's loss beside the other heads' (1 when not
    given). For a small or noisy set that should teach the trunk little (six STARR-seq ratio tracks next to a
    thousand CAGE ones). Every name a registered head, every factor a number >= 0, no head twice."""
    out: dict[str, float] = {}
    for spec in specs:
        name, sep, w = spec.partition("=")
        name = name.strip()
        try:
            value = float(w)
        except ValueError:
            value = -1.0
        if not sep or name not in heads or name in out or not (0.0 <= value < float("inf")):
            why = ("not NAME=W" if not sep else f"not a head: {name!r}" if name not in heads
                   else "given twice" if name in out else "the factor is not a number >= 0")
            raise ValueError(f"--xhead-scale {spec!r}: {why}")
        out[name] = value
    return out


def set_rates(opt: torch.optim.Optimizer, stage: Stage, labelled: list[str], factor: float = 1.0) -> dict[str, float]:
    """Set every group's rate for the coming step (``factor``: the run's schedule as a share of its peak, see
    :meth:`Stage.lr_inherited`): the inherited groups from the stage (the "core" groups of
    :func:`param_groups` at the plan's ``core_scale`` of it), each head's own schedule
    when it has labels in this step, else 0 (AdamW then leaves it alone: no gradient, and no decay at rate 0).
    In the head-only phase the caller also turns the inherited parameters' ``requires_grad`` off (:func:`freeze`),
    so their moment estimates do not move either. Returns the rates by role."""
    rates = {"inherited": stage.lr_inherited(factor), **{h: (stage.lr_head(h, factor) if h in labelled else 0.0)
                                                          for h in stage.plan.heads}}
    if any(g["role"] == "core" for g in opt.param_groups):      # --core-lr-scale: the core side, a share of it
        rates["core"] = rates["inherited"] * stage.plan.core_scale
    for g in opt.param_groups:
        g["lr"] = rates[g["role"]]
    return rates


def freeze(model: G.KronGenome, stage: Stage) -> None:
    """``requires_grad`` of the inherited parameters by the stage's phase (off while only the heads train)."""
    on = stage.inherited_trains
    for n, p in model.named_parameters():
        if not n.startswith("xheads."):
            p.requires_grad_(on)
