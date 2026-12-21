"""bigWig tracks straight to a pre-binned store (128-bp cells), without the per-base store in between.

    uv run --with pyBigWig python scripts/kron_dna/prep_bigwig_binned.py SELECT.tsv BIGWIG_DIR OUT_DIR \
        [--bin 128] [--scale-percentile 99.99] [--workers 4] [--convert-only] [--provenance provenance.jsonl]

The per-base route (prep_bigwig_tracks.py, then bin_track_store.py) writes T bytes per base first: 1.45 TB for 492
ChIP-seq tracks, only to average it away. Here each track is read once and reduced on the way to two float16 cell
means per track, the same quantities as bin_track_store.py writes:

- ``target``: the mean over the cell's bases of the per-base training target (``xheads.targets_of`` of the u8-encoded
  signal: decoded, over the track's non-zero mean, the 0.75 power for RNA-seq, the soft clip above 10);
- ``log1p``: the mean over the cell's bases of log1p of the u8-encoded signal.

The encoding is the per-base stores' (u8 of log1p over the track's scale, the scale its ``--scale-percentile`` of
non-zero signal over 200 sampled 100 kb windows). The non-zero mean (the target's divisor) is estimated before the
full pass, from 400 sampled 100 kb windows of the prepared genome's training split (``ntv3/split.u8`` == 1); the
per-base stores compute it after, over 1 base in 64 of that split. A NaN in a listed contig counts as zero (its share
is recorded); a contig the bigWig does not list is unobserved and recorded.

``--exact`` bins the signal as read, clipped at the scale's top but not rounded to bytes first: the byte step
is ``scale / 255`` in log1p, so a signal under about ``expm1(scale / 510)`` (0.01 for a scale of 5) is otherwise
rounded to zero before binning, which empties the weak sites of a sparse track (junction reads per million).

Cells are ``[k * BIN, (k + 1) * BIN)`` of the global base layout, as bin_track_store.py writes them, so the output
is read by ``xheads.BinnedTrackStore`` like any pre-binned store. Per-track results go to ``OUT_DIR/cells/`` (a rerun
skips finished tracks, every file written under a temporary name and renamed; a finished track is one whose record
names the same source file (size and time), bin, percentile, split and ``--exact`` as this run, any other is built
again, and the store's two tables are always assembled anew); ``--convert-only`` stops there, so
several jobs can convert parts of one selection; a last run on the whole list assembles ``target.f16``, ``log1p.f16``
and ``binned.json``, then checks random cells against the bigWig read again.

Rows of the selection that share a ``channel`` are one track: the per-base mean of their files
(``kron_dna.prep.bigwig.Mean``; ``encode_select.py --all-replicates`` writes such a table, an experiment's replicates
per strand). The mean is taken on the signal as read, before the scale, the clip and the target's transform, each
file weighing alike, and the scale and the non-zero mean are the mean signal's own. Such a track's ``file`` in the
record is its files joined by ``+``; ``files`` and ``replicates`` list them.

``--constants STORE`` gives a track that store's scale and non-zero mean instead of its own: by file as a default,
so a track on another file than the store's keeps its own; with ``--constants-by channel`` by channel id, whatever
files the channel holds now. The second is for a head that goes on from a checkpoint on a store whose channels became
means of several files: the head's store must keep every scale and divisor (``xheads`` refuses another), and a
divisor that moved would step the target's scale at the switch. The price is the old ceiling: signal above the old
scale is clipped to it, and each track's record says how much (``above_scale_share``, of its non-zero bases).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import socket
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl
import typer

from kron_core.paths import interim_dir

CHUNK = 1 << 23
PART = f".part.{socket.gethostname()}.{os.getpid()}"
_G: dict = {}


def open_track(src: Path, fid: str, log2_ratio: bool):
    """A track's signal: its bigWig, or for a channel of several files (``fid`` their names joined by ``+``) their
    per-base mean."""
    import pyBigWig

    from kron_dna.prep.bigwig import Mean, Pow2, Signed

    each = [(Pow2 if log2_ratio else Signed)(pyBigWig.open(str(src / f"{m}.bigWig"))) for m in fid.split("+")]
    return each[0] if len(each) == 1 else Mean(each)


def one(fid: str) -> dict:
    from kron_dna.prep.bigwig import ScanStats, nonzero_mean, scale_of, scan
    from kron_dna.prep.transforms import decode_u8, encode_u8, targets_np

    rows, total, src, out, b = _G["rows"], _G["total"], _G["src"], _G["out"], _G["bin"]
    side = out / "cells" / f"{fid}.json"
    key = track_key([src / f"{m}.bigWig" for m in fid.split("+")], b, _G["percentile"], _G["split_id"], _G["exact"])
    key["constants"] = list(_G["constants"][fid]) if fid in _G["constants"] else None
    key["log2_ratio"] = bool(_G["log2_ratio"])
    key["rna"] = bool(_G["rna"][fid])
    key["chain"] = _G.get("chain_id")                       # before the cache is asked: the record holds it too
    if side.exists():
        old = json.loads(side.read_text())
        if same_build(old.get("built_from"), key):
            return old
    bw = open_track(src, fid, _G["log2_ratio"])                 # minus-strand files may be negative
    not_listed = {m: sum(r[0] not in h for r in rows) for m, h in zip(fid.split("+"), getattr(bw, "_have", []))}
    if _G.get("chain") is not None:                         # the file is on another assembly: read through the chain
        from kron_dna.prep.lift import Lifted
        bw = Lifted(bw, _G["chain"])
    split = _G["split"]
    if fid in _G["constants"]:                              # another store's, so a head trained on it continues
        sc, nz = _G["constants"][fid]
    else:
        sc = scale_of(bw, rows, _G["percentile"], split)    # the shared calibration (kron_dna.prep.bigwig)
        nz = nonzero_mean(bw, rows, sc, split)
    rna = _G["rna"][fid]
    cells = -(-total // b)
    s_t = np.zeros(cells, dtype=np.float64)
    s_l = np.zeros(cells, dtype=np.float64)
    stats = ScanStats()
    nonzero = above = 0
    for g0, x in scan(bw, rows, stats, CHUNK):
        raw = np.log1p(np.maximum(np.nan_to_num(x), 0))
        nonzero += int((raw > 0).sum())
        above += int((raw > sc).sum())                      # clipped to the scale's top, in either encoding
        if _G["exact"]:
            lg = np.minimum(raw, sc).astype(np.float32)
            t = targets_np(np.expm1(lg) / nz, rna)
        else:
            u = encode_u8(x, sc)
            lg = u.astype(np.float32) / 255.0 * sc
            t = targets_np(decode_u8(u, sc) / nz, rna)
        k = (g0 + np.arange(len(x))) // b                                 # each base's global cell
        lo = int(k[0])
        s_t[lo:lo + int(k[-1]) - lo + 1] += np.bincount(k - lo, weights=t)
        s_l[lo:lo + int(k[-1]) - lo + 1] += np.bincount(k - lo, weights=lg)
    bw.close()
    n = np.full(cells, float(b))
    n[-1] = total - (cells - 1) * b
    for name, arr in (("target", s_t / n), ("log1p", s_l / n)):
        dst = out / "cells" / f"{fid}.{name}.f16"
        tmp = str(dst) + PART
        arr.astype(np.float16).tofile(tmp)
        os.replace(tmp, dst)
    info = {"file": fid, "log1p_scale": sc, "nonzero_mean": nz, "sign": bw.sign, "built_from": key,
            "above_scale_share": above / max(nonzero, 1), **stats.info()}
    if not_listed:                                          # a channel of several files: contigs each one leaves out
        info["contigs_not_listed"] = not_listed
    Path(str(side) + PART).write_text(json.dumps(info))
    os.replace(str(side) + PART, side)
    return info


def track_key(source: Path | list[Path], bin: int, percentile: float, split_id: str, exact: bool) -> dict:
    """What a track's cached cells were built from: a cache with another key is stale. A channel of several files
    names them all, in order (a list where one file gives a value)."""
    many = [source] if isinstance(source, Path) else list(source)
    st = [p.stat() for p in many]
    one_ = lambda v: v[0] if len(v) == 1 else v
    return dict(source=one_([p.name for p in many]), size=one_([x.st_size for x in st]),
                mtime_ns=one_([x.st_mtime_ns for x in st]), bin=bin, percentile=percentile, split=split_id,
                exact=bool(exact))


def same_build(old: dict | None, key: dict) -> bool:
    """Whether cached cells built from ``old`` are those ``key`` asks for. ``rna`` (the 0.75 power of the training
    target, set by the selection's assay) joined the key later: a cache without it was written before the flag was
    recorded and is taken as built with the assay the selection states now."""
    if old is None:
        return False
    return {"rna": key["rna"], "chain": None, **old} == {"chain": None, **key}   # no ``chain`` recorded: none


def _init(g: dict) -> None:
    _G.update(g)


def main(select: Path, bigwigs: Path, out: Path, name: str = "hg38", bin: int = 128, workers: int = 4,
         scale_percentile: float = typer.Option(99.99, help="percentile of non-zero signal the encoding clips at"),
         convert_only: bool = typer.Option(False, help="write the per-track cells only, no store"),
         provenance: Path = typer.Option(None), check_cells: int = 2000,
         split: Path = typer.Option(None, help="uint8 per base of the layout, 1 = training (the non-zero mean is "
                                                "sampled there); default: the genome's ntv3/split.u8"),
         exact: bool = typer.Option(False, help="bin the signal as read, not its byte encoding"),
         log2_ratio: bool = typer.Option(False, help="the files hold log2 ratios (ChIP over control): bin 2 ** value"),
         constants: Path = typer.Option(None, help="a store (its dense.json or binned.json) whose scale and non-zero "
                                                    "mean each track listed there takes, by file: a rebuild that a "
                                                    "head trained on that store can go on with"),
         constants_by: str = typer.Option("file", help="how --constants finds a track there: 'file' (a track on "
                                                        "another file keeps its own constants) or 'channel' (by "
                                                        "channel id, whatever files the channel holds now)"),
         chain: Path = typer.Option(None, help="the bigWigs are on another assembly: a UCSC <old>To<New>.over.chain "
                                               "from theirs to this genome's; the signal is carried over base by "
                                               "base (kron_dna.prep.lift), bases without a counterpart stay empty")
         ) -> None:
    log2_ratio = log2_ratio is True
    exact = exact is True                      # a caller that passes none gets the byte encoding, as before
    constants_by = constants_by if isinstance(constants_by, str) else "file"
    if constants_by not in ("file", "channel"):
        raise typer.BadParameter("--constants-by is 'file' or 'channel'")
    if constants_by == "channel" and not isinstance(constants, Path):
        raise typer.BadParameter("--constants-by channel needs --constants")
    old = {}                                                # the other store's constants, by file or by channel id
    if isinstance(constants, Path):
        j = json.loads(next(p for p in (constants / "binned.json", constants / "dense.json") if p.exists()).read_text())
        names = [t["file"] for t in j["tracks"]] if constants_by == "file" else list(j["ids"])
        assert len(set(names)) == len(names) == len(j["scales"]) == len(j["nonzero_mean"]), "an ambiguous record"
        old = {n: (float(sc_), float(nz_)) for n, sc_, nz_ in zip(names, j["scales"], j["nonzero_mean"])}
    genome = interim_dir("genome", name)
    if genome.resolve() in [out.resolve(), *out.resolve().parents]:
        raise typer.BadParameter("OUT_DIR lies inside the prepared genome; choose a new path")
    idx = pl.read_parquet(genome / "contigs.parquet").sort("offset")
    rows = [(r["chrom"], r["start"], r["end"], r["offset"]) for r in idx.iter_rows(named=True)]
    total = int((idx["end"] - idx["start"]).sum())
    with open(select) as f:
        listed = list(csv.DictReader(f, delimiter="\t"))
    assert len({r["file"] for r in listed}) == len(listed), "a file is listed twice"
    members: dict = {}                                      # channel -> its rows, in the table's order
    for r in listed:
        members.setdefault(r.get("channel") or r["file"], []).append(r)
    for i, rs in members.items():
        if len({(r["experiment"], r["assay"], r.get("output_type")) for r in rs}) != 1:
            raise typer.BadParameter(f"channel {i}: its rows differ in experiment, assay or output type")
    # one row per track: a channel of several files is their mean, named by its files joined with "+"
    sel = [dict(rs[0], file="+".join(r["file"] for r in rs)) for rs in members.values()]
    files = [r["file"] for r in sel]
    ids = list(members)
    # by track name (a channel's files joined), which is what the workers and the cache key ask by
    fixed = {f: old[n] for f, i in zip(files, ids) for n in [f if constants_by == "file" else i] if n in old}
    (out / "cells").mkdir(parents=True, exist_ok=True)
    split_path = (split or genome / "ntv3" / "split.u8").resolve()
    g = dict(rows=rows, total=total, src=bigwigs, out=out, bin=bin, percentile=scale_percentile, exact=exact,
             constants=fixed, log2_ratio=log2_ratio,
             split_id=f"{split_path.name}:{split_path.stat().st_size}:{split_path.stat().st_mtime_ns}",
             split=np.memmap(split_path, dtype=np.uint8, mode="r"),
             rna={r["file"]: "RNA-seq" in r["assay"] for r in sel})
    cmap = None
    if isinstance(chain, Path):
        from kron_dna.prep.lift import ChainMap, Lifted
        cmap = ChainMap(chain)
        g.update(chain=cmap, chain_id=f"{chain.name}:{chain.stat().st_size}")
        typer.echo(f"--chain {chain.name}: {cmap.covered_bases:,} bases of this genome have a counterpart, "
                   f"{cmap.inverted_bases:,} of them in inverted pieces")
    infos = {}
    with Pool(workers, initializer=_init, initargs=(g,)) as p:
        for info in p.imap_unordered(one, files):
            infos[info["file"]] = info
            typer.echo(f"  {info['file']} scale={info['log1p_scale']:.3f} nz={info['nonzero_mean']:.3f} "
                       f"nan={info['nan_share']:.3f} unobserved={len(info['unobserved_contigs'])}")
    if convert_only:
        typer.echo(f"converted {len(infos)} tracks into {out / 'cells'}; no store assembled (--convert-only)")
        return
    t, cells = len(files), -(-total // bin)
    for kind in ("target", "log1p"):
        dst = out / f"{kind}.f16"                       # always anew: a table of the right size may be other tracks'
        mm = np.memmap(str(dst) + PART, dtype=np.float16, mode="w+", shape=(cells, t))
        src_ = [np.memmap(out / "cells" / f"{fid}.{kind}.f16", dtype=np.float16, mode="r") for fid in files]
        step = 1 << 20
        for a in range(0, cells, step):
            z = min(a + step, cells)
            mm[a:z] = np.stack([s_[a:z] for s_ in src_], 1)
        mm.flush()
        del mm
        os.replace(str(dst) + PART, dst)
    # check: random cells of each track against the bigWig read again (log1p of the raw signal, unencoded)
    lg = np.memmap(out / "log1p.f16", dtype=np.float16, mode="r", shape=(cells, t))
    rng = np.random.default_rng(2)
    pick = [r for r in rows if r[2] - r[1] > 50 * bin]
    pear = np.zeros(t)
    for k, fid in enumerate(files):
        bw = open_track(bigwigs, fid, log2_ratio)
        if cmap is not None:
            bw = Lifted(bw, cmap)
        xs, ys = [], []
        for _ in range(check_cells // 50):
            c, s, e, off = pick[int(rng.integers(0, len(pick)))]
            if c not in bw.chroms():
                continue
            g0 = off + int(rng.integers(0, e - s - 50 * bin))
            c0 = -(-g0 // bin)                                             # 50 whole cells inside the contig
            a = s + c0 * bin - off
            if a + 50 * bin > e:
                continue
            raw = np.nan_to_num(bw.values(c, a, a + 50 * bin, numpy=True))
            xs.append(np.log1p(np.maximum(raw, 0)).reshape(50, bin).mean(1))
            ys.append(np.asarray(lg[c0:c0 + 50, k], dtype=np.float64))
        bw.close()
        x, y = np.concatenate(xs), np.concatenate(ys)
        pear[k] = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    prov = {}
    if provenance and provenance.exists():
        prov = {r["file"]: r for r in map(json.loads, provenance.read_text().splitlines())}
    stranded = any(i.endswith(("_P", "_M")) for i in ids)
    meta = dict(ids=ids, total_bases=total, n_tracks=t, bin=bin, cells=cells, genome=name,
                scales=[infos[f]["log1p_scale"] for f in files], nonzero_mean=[infos[f]["nonzero_mean"] for f in files],
                assays=[r["assay"] for r in sel], scale_percentile=scale_percentile,
                encoding=("signal as read, clipped at the scale" if exact else
                          "uint8 = log1p(signal)/log1p_scale*255, clipped") + "; cells: float16 means of the training "
                         f"target and of log1p over {bin} bases", exact=exact,
                **({"carried_over": dict(chain=chain.name, covered_bases=int(cmap.covered_bases),
                                         inverted_bases=int(cmap.inverted_bases),
                                         note="signal of another assembly's files read through the chain; bases "
                                              "without a counterpart are empty; strands are not exchanged inside "
                                              "inverted pieces")} if cmap is not None else {}),
                nonzero_mean_method="400 sampled 100 kb windows of the training split, before the full pass",
                log2_ratio=log2_ratio,
                constants_from=str(constants.name) if isinstance(constants, Path) else None,
                constants_taken=sum(f in fixed for f in files),
                constants_by=constants_by if isinstance(constants, Path) else None,
                grid=f"cell k = global bases [k*{bin}, (k+1)*{bin}) of the genome's layout",
                strand="stranded pairs by channel id (_P plus, _M minus)" if stranded else "unstranded",
                replicates=("a channel listed with several files is their per-base mean, each file weighing alike, "
                            "taken before the scale and the target's transform; a base or contig a file lacks counts "
                            f"as zero there: {sum(len(rs) > 1 for rs in members.values())} of {t} channels")
                if any(len(rs) > 1 for rs in members.values()) else "one file per channel",
                tracks=[dict(channel=k, id=ids[k], **{c: r.get(c) for c in ("experiment", "file", "assay", "biosample",
                                                                             "target", "output_type")},
                             **{c: infos[r["file"]][c] for c in ("log1p_scale", "nonzero_mean", "nan_share",
                                                                 "observed_bases", "negative_values", "unobserved_contigs")},
                             above_scale_share=infos[r["file"]].get("above_scale_share"),   # None: an older cache
                             sign=infos[r["file"]].get("sign", 1.0),
                             check_pearson_cells_vs_bigwig=float(pear[k]),
                             **{c: prov.get(r["file"], {}).get(c) for c in ("assembly", "md5", "size", "lab")},
                             **(dict(files=[m["file"] for m in members[ids[k]]],
                                     replicates=[m.get("bio_reps") for m in members[ids[k]]],
                                     md5s=[prov.get(m["file"], {}).get("md5") for m in members[ids[k]]],
                                     contigs_not_listed=infos[r["file"]].get("contigs_not_listed"))
                                if len(members[ids[k]]) > 1 else {}))
                        for k, r in enumerate(sel)])
    (out / "binned.json").write_text(json.dumps(meta, indent=1))
    empty = [ids[k] for k in range(t) if not np.isfinite(pear[k])]
    typer.echo(f"wrote {out / 'binned.json'}: {t} tracks, {cells:,} cells; check r (cells vs bigWig) min "
               f"{np.nanmin(pear):.4f} median {np.nanmedian(pear):.4f}; {sum(infos[f].get('sign', 1.0) < 0 for f in files)} "
               f"tracks read with the sign turned (negative minus-strand files)")
    if empty:                                        # a track without signal in every checked cell: say so, loudly
        typer.echo(f"WARNING: {len(empty)} tracks show no signal in the checked cells: {empty[:8]}", err=True)


if __name__ == "__main__":
    typer.run(main)
