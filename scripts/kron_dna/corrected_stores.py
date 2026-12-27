# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pybigwig", "polars", "typer"]
# ///
"""A corrected version of pre-binned track stores, beside the old ones: channels taken out, channels made anew.

    python scripts/kron_dna/corrected_stores.py exclusions FINDINGS.tsv OUT.tsv [--extra EXPERIMENT=REASON ...]
    python scripts/kron_dna/corrected_stores.py plan SOURCES.json EXCLUSIONS.tsv OUT_DIR [--replace REPLACE.tsv]
    uv run --script scripts/kron_dna/corrected_stores.py check-method OLD_STORE FILE BIGWIG_DIR OUT_DIR
    uv run --script scripts/kron_dna/corrected_stores.py cells PLAN.tsv OLD_STORE BIGWIG_DIR OUT_DIR
    uv run --script scripts/kron_dna/corrected_stores.py build OLD_STORE NEW_STORE PLAN.tsv [--cells DIR --bigwigs DIR]
    python scripts/kron_dna/corrected_stores.py readback OLD_STORE NEW_STORE PLAN.tsv [--dump OUT.npz]
    uv run --script scripts/kron_dna/corrected_stores.py readback-bigwig DUMP.npz NEW_STORE BIGWIG_DIR
    python scripts/kron_dna/corrected_stores.py sources SOURCES.json OUT.json --store OLD_PATH=NEW_PATH ...

Written on 27 Dec 2026 for the first correction of the human training stores after the findings of the pipelines'
lead (``$KRON_FM_DATA/input/regulation/just-pipelines-tracks-2026-12-27/tracks-for-krongenome.md``): experiments that
are not what their label says or are too weak supervise nothing any more, and nine DNase-seq channels whose files
ENCODE made from about 1 % of the reads are made again from ENCODE's later files.

Nothing here writes into a store that exists. ``build`` makes a new folder:

- a channel that is taken out is marked unobserved over the whole layout, as ``mask_channels.py`` does (its cells
  stay; ``BinnedTrackStore.covered`` is false for it in every window, so it reads zero and is left out of a loss);
- a channel that is made anew gets the cells ``prep_bigwig_binned.py`` itself computes from the new file
  (``cells`` runs its ``--convert-only --exact`` route, with the file's own scale and non-zero mean), written into
  its columns of a copy of ``target.f16`` and ``log1p.f16``; the channel keeps its place and its id, the record
  names the new file and what it replaces;
- every other file is a hard link to the old store's, or, for the two tables of a store with a channel made anew,
  a copy whose other columns are compared with the old table bit by bit before the record is written.

``readback`` reads windows of both stores through the trainer's own reader (``kron_dna.jtrack.TrackTable.read``,
so it runs on the trainer's code: put that checkout's ``src`` on ``PYTHONPATH``) on both strands;
``readback-bigwig`` compares what the reader gave for the channels made anew with the bigWig they came from.
The commands that open a bigWig need pyBigWig (``uv run --script``); the others need only the trainer's environment.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)
PLAN = ["store", "folder", "path", "channel", "id", "experiment", "file", "assay", "biosample", "target", "action",
        "new_file", "reason"]
TABLES = ("target", "log1p")
STEP = 1 << 20


def read_table(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_table(path: Path, rows: list[dict], fields: list[str]) -> None:
    if path.exists():
        raise typer.BadParameter(f"{path} exists; a list is never written over")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def builder():
    """``prep_bigwig_binned.py`` beside this file, as a module: the store builder's own code computes every cell.
    Registered under its name, so its worker function can be sent to the builder's pool."""
    name = "prep_bigwig_binned"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def layout_rows(genome: str) -> list[tuple]:
    import polars as pl

    from kron_core.paths import interim_dir

    idx = pl.read_parquet(interim_dir("genome", genome) / "contigs.parquet").sort("offset")
    return [(r["chrom"], r["start"], r["end"], r["offset"]) for r in idx.iter_rows(named=True)]


# ------------------------------------------------------------------------------------------------ what to change

@app.command()
def exclusions(findings: Path, out: Path, verdict: str = "do not use",
               extra: list[str] = typer.Option([], help="EXPERIMENT=REASON: an experiment to take out whatever the "
                                                        "findings' verdict (a reason of the person or the task)")
               ) -> None:
    """The experiments to take out: those of the findings' table with ``verdict``, each with the findings' remark,
    and those of ``--extra``. One row per experiment."""
    rows: dict = {}
    for r in read_table(findings):
        if r["verdict"].strip() == verdict:
            rows.setdefault(r["experiment"], dict(experiment=r["experiment"], kind=r["kind"], biosample=r["biosample"],
                                                  verdict=r["verdict"], reason=f"findings: {verdict}: {r['remark']}"))
    for e in extra:
        exp, why = e.split("=", 1)
        if exp in rows:
            rows[exp]["reason"] += f"; {why}"
        else:
            rows[exp] = dict(experiment=exp, kind="", biosample="", verdict="", reason=why)
    write_table(out, list(rows.values()), ["experiment", "kind", "biosample", "verdict", "reason"])
    typer.echo(f"{out}: {len(rows)} experiments to take out")


@app.command()
def plan(sources: Path, exclusions_tsv: Path, out_dir: Path, source: str = "human",
         replace: Path = typer.Option(None, help="TSV folder, file, new_file, reason: channels (by the store's "
                                                  "folder name and the file they hold now) to make anew from "
                                                  "another file")) -> None:
    """Every channel of the ``source`` entry's stores that an excluded experiment holds (``mask``) or that is to be
    made anew (``replace``), as ``OUT_DIR/plan.tsv``; an experiment's channels are found by the record's
    ``experiment`` field. Says which experiments no store holds."""
    spec = next(s for s in json.loads(sources.read_text()) if s["name"] == source)
    why = {r["experiment"]: r["reason"] for r in read_table(exclusions_tsv)}
    swap = {(r["folder"], r["file"]): r for r in (read_table(replace) if replace else [])}
    rows, found, swapped = [], set(), set()
    for st in spec["stores"]:
        name, path = st.split(":", 1)
        rec = json.loads((Path(path) / "binned.json").read_text())
        for t in rec["tracks"]:
            exps = [e for e in str(t.get("experiment") or "").replace("+", " ").split() if e in why]
            key = (Path(path).name, t.get("file"))
            if not exps and key not in swap:
                continue
            row = dict(store=name, folder=Path(path).name, path=path, channel=t["channel"], id=t["id"],
                       experiment=t.get("experiment"), file=t.get("file"), assay=t.get("assay"),
                       biosample=t.get("biosample"), target=t.get("target") or "")
            if exps:                                   # taken out wins over made anew
                found.update(exps)
                rows.append(dict(row, action="mask", new_file="", reason="; ".join(why[e] for e in exps)))
            else:
                swapped.add(key)
                rows.append(dict(row, action="replace", new_file=swap[key]["new_file"], reason=swap[key]["reason"]))
    missing = sorted(set(swap) - swapped)
    if missing:
        raise typer.BadParameter(f"channels to make anew that no store holds: {missing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_table(out_dir / "plan.tsv", rows, PLAN)
    by = {}
    for r in rows:
        by.setdefault(r["folder"], []).append(r["action"])
    for folder, acts in by.items():
        typer.echo(f"{folder}: {acts.count('mask')} channels taken out, {acts.count('replace')} made anew")
    typer.echo(f"experiments no store of {source} holds: {sorted(set(why) - found) or 'none'}")


def plan_of(plan_tsv: Path, old: Path) -> tuple[dict, dict]:
    """``(masked id -> reason, replaced id -> plan row)`` of the store ``old`` (by its folder's name)."""
    rows = [r for r in read_table(plan_tsv) if r["folder"] == old.name]
    return ({r["id"]: r["reason"] for r in rows if r["action"] == "mask"},
            {r["id"]: r for r in rows if r["action"] == "replace"})


# ------------------------------------------------------------------------------------------- cells of a new file

def write_select(rows: list[dict], path: Path, file_key: str) -> None:
    cols = ["file", "channel", "assay", "biosample", "target", "experiment", "output_type"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        for r in rows:                                 # a new file is its own channel while its cells are made
            w.writerow([r[file_key], r[file_key], r["assay"], r["biosample"], r.get("target") or "", r["experiment"],
                        r.get("output_type") or ""])


def convert(select: Path, bigwigs: Path, out: Path, rec: dict, workers: int, constants: Path | None) -> None:
    """The builder's ``--convert-only`` route with the old store's bin, percentile and encoding."""
    if not rec.get("exact") or rec.get("log2_ratio") or rec.get("carried_over"):
        raise typer.BadParameter("the old store is not an --exact store of plain signal on its own assembly; "
                                 "this route was checked for such a store only")
    builder().main(select, bigwigs, out, name=str(rec["genome"]), bin=int(rec["bin"]), workers=workers,
                   scale_percentile=float(rec["scale_percentile"]), convert_only=True, provenance=None,
                   check_cells=2000, split=None, exact=True, log2_ratio=False, constants=constants,
                   constants_by="file", chain=None)


@app.command()
def cells(plan_tsv: Path, old: Path, bigwigs: Path, out: Path, workers: int = 4) -> None:
    """The cells of every file that replaces a channel of ``old``, into ``OUT/cells`` (a rerun skips finished
    files): the builder's own ``--convert-only --exact`` route at the store's bin, each file with its own scale and
    non-zero mean."""
    _, swap = plan_of(plan_tsv, old)
    if not swap:
        raise typer.BadParameter(f"the plan makes no channel of {old.name} anew")
    rec = json.loads((old / "binned.json").read_text())
    at = {t["id"]: t for t in rec["tracks"]}
    out.mkdir(parents=True, exist_ok=True)
    sel = out / "select.tsv"
    write_select([dict(at[i], new_file=r["new_file"]) for i, r in swap.items()], sel, "new_file")
    convert(sel, bigwigs, out, rec, workers, None)


@app.command("check-method")
def check_method(old: Path, file: str, bigwigs: Path, out: Path) -> None:
    """Whether this route gives what the store holds: the cells of ``file`` (a channel of ``old`` whose bigWig is
    still in ``bigwigs``) are computed again with the store's constants and compared byte by byte with the store's
    own cell files and with its column of both tables, and the file's own scale and non-zero mean are computed
    again and compared with the recorded ones."""
    import numpy as np

    from kron_dna.prep.bigwig import nonzero_mean, scale_of

    rec = json.loads((old / "binned.json").read_text())
    t = next(t for t in rec["tracks"] if t["file"] == file)
    out.mkdir(parents=True, exist_ok=True)
    sel = out / "select.tsv"
    write_select([t], sel, "file")
    convert(sel, bigwigs, out, rec, 1, old)
    ok = True
    n, k = int(rec["cells"]), int(t["channel"])
    for kind in TABLES:
        mine = np.fromfile(out / "cells" / f"{file}.{kind}.f16", dtype=np.uint16)
        theirs = np.fromfile(old / "cells" / f"{file}.{kind}.f16", dtype=np.uint16)
        same = mine.shape == theirs.shape and bool((mine == theirs).all())
        col, t_all = True, len(rec["ids"])
        with open(old / f"{kind}.f16", "rb") as f:     # plain reads in order: a network file system maps slowly
            for a in range(0, n, STEP):
                m = min(STEP, n - a)
                col &= bool((np.fromfile(f, dtype=np.uint16, count=m * t_all).reshape(m, t_all)[:, k]
                             == mine[a:a + m]).all())
        typer.echo(f"{file}.{kind}: {len(mine):,} cells; equal to the store's cell file: {same}; "
                   f"equal to column {k} of {kind}.f16: {col}")
        ok &= same and col
    side = json.loads((out / "cells" / f"{file}.json").read_text())
    theirs = json.loads((old / "cells" / f"{file}.json").read_text())
    for key in ("nan_share", "observed_bases", "negative_values", "unobserved_contigs"):
        ok &= side[key] == theirs[key]
    typer.echo(f"source as the store recorded it (size, time, split): {side['built_from'] == theirs['built_from']}")
    mod = builder()
    rows = layout_rows(str(rec["genome"]))
    from kron_core.paths import interim_dir
    split = np.memmap(interim_dir("genome", str(rec["genome"])) / "ntv3" / "split.u8", dtype=np.uint8, mode="r")
    bw = mod.open_track(bigwigs, file, False)
    sc = scale_of(bw, rows, float(rec["scale_percentile"]), split)
    nz = nonzero_mean(bw, rows, sc, split)
    bw.close()
    close = abs(sc - t["log1p_scale"]) <= 1e-9 * abs(sc) and abs(nz - t["nonzero_mean"]) <= 1e-9 * abs(nz)
    typer.echo(f"own constants computed again: scale {sc!r} (recorded {t['log1p_scale']!r}), non-zero mean {nz!r} "
               f"(recorded {t['nonzero_mean']!r}): equal: {close}")
    ok &= close
    typer.echo(("OK" if ok else "FAIL") + f" check-method {old.name} {file}")
    if not ok:
        raise typer.Exit(1)


# ------------------------------------------------------------------------------------------------ the new store

def link(src: Path, dst: Path) -> None:
    if dst.exists():
        if os.stat(src).st_ino != os.stat(dst).st_ino:
            raise typer.BadParameter(f"{dst} exists and is not a link to {src}")
        return
    os.link(src, dst)


def check_pearson(log1p, k: int, bw, rows: list[tuple], b: int, rng, check_cells: int) -> float:
    """The builder's own check of a finished column (``prep_bigwig_binned.main``): random stretches of 50 cells
    against log1p of the bigWig read again."""
    import numpy as np

    pick = [r for r in rows if r[2] - r[1] > 50 * b]
    xs, ys = [], []
    for _ in range(check_cells // 50):
        c, s, e, off = pick[int(rng.integers(0, len(pick)))]
        if c not in bw.chroms():
            continue
        g0 = off + int(rng.integers(0, e - s - 50 * b))
        c0 = -(-g0 // b)
        a = s + c0 * b - off
        if a + 50 * b > e:
            continue
        raw = np.nan_to_num(bw.values(c, a, a + 50 * b, numpy=True))
        xs.append(np.log1p(np.maximum(raw, 0)).reshape(50, b).mean(1))
        ys.append(np.asarray(log1p[c0:c0 + 50, k], dtype=np.float64))
    x, y = np.concatenate(xs), np.concatenate(ys)
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")


@app.command()
def build(old: Path, new: Path, plan_tsv: Path,
          cells_dir: Path = typer.Option(None, "--cells", help="the folder `cells` wrote: with it the plan's "
                                                               "channels to replace are made anew; without it "
                                                               "they are taken out (marked unobserved)"),
          bigwigs: Path = typer.Option(None, help="the new files, for the check of the finished columns"),
          provenance: Path = typer.Option(None, help="JSON lines, one per new file (file, assembly, md5, size, "
                                                     "lab, output_type, ...)"),
          correction: str = typer.Option(..., help="the correction's name, written into the record"),
          check_cells: int = 2000) -> None:
    """The corrected copy ``new`` of ``old``. Restartable: links that exist are kept, a table is written under a
    temporary name and renamed, and the record is written last (a folder without ``binned.json`` is no store)."""
    import numpy as np

    rec = json.loads((old / "binned.json").read_text())
    if (new / "binned.json").exists():
        raise typer.BadParameter(f"{new} is a finished store; a store is never written over")
    hide, swap = plan_of(plan_tsv, old)
    if cells_dir is None:                              # no cells: the channels to replace supervise nothing for now
        hide.update({i: f"{r['reason']}; its replacement {r['new_file']} is not built yet" for i, r in swap.items()})
        swap = {}
    ids, n, b = list(rec["ids"]), int(rec["cells"]), int(rec["bin"])
    unknown = sorted((set(hide) | set(swap)) - set(ids))
    if unknown or not (hide or swap):
        raise typer.BadParameter(f"nothing to change, or channels the store does not have: {unknown[:5]}")
    at = {i: k for k, i in enumerate(ids)}
    old_files = {rec["tracks"][at[i]]["file"] for i in swap}
    skip_top = {"binned.json"} | ({f"{k}.f16" for k in TABLES} if swap else set())
    skip_cells = {f"{f}.{s}" for f in old_files for s in ("json", "target.f16", "log1p.f16")}
    linked = 0
    for folder, _, names in os.walk(old):
        rel = Path(folder).relative_to(old)
        (new / rel).mkdir(parents=True, exist_ok=True)
        for name in names:
            if (rel == Path(".") and name in skip_top) or (rel == Path("cells") and name in skip_cells):
                continue
            link(Path(folder) / name, new / rel / name)
            linked += 1
    tracks = [dict(t) for t in rec["tracks"]]
    scales, nzs = list(rec["scales"]), list(rec["nonzero_mean"])
    if hide:
        names = [f"{c}:{s}-{e}" for c, s, e, _ in layout_rows(str(rec["genome"]))]
        for i, why in hide.items():
            t = tracks[at[i]]
            tracks[at[i]] = dict(t, unobserved_contigs=list(names),
                                 unobserved_contigs_before=list(t.get("unobserved_contigs") or []), masked=why)
    if swap:
        rows = layout_rows(str(rec["genome"]))
        prov = {}
        if provenance is not None:
            prov = {r["file"]: r for r in map(json.loads, provenance.read_text().splitlines())}
        infos = {}
        for i, r in swap.items():
            f = r["new_file"]
            infos[i] = info = json.loads((cells_dir / "cells" / f"{f}.json").read_text())
            key = info["built_from"]
            if (key["bin"], key["exact"], key["constants"], key["log2_ratio"], key["rna"], key["chain"]) != \
                    (b, True, None, False, "RNA-seq" in rec["assays"][at[i]], None):
                raise typer.BadParameter(f"{f}: its cells were not built for this store: {key}")
            for s in ("json", "target.f16", "log1p.f16"):
                dst = new / "cells" / f"{f}.{s}"
                if not dst.exists():
                    shutil.copyfile(cells_dir / "cells" / f"{f}.{s}", str(dst) + ".part")
                    os.replace(str(dst) + ".part", dst)
        cols = np.array([at[i] for i in swap])
        keep = np.ones(len(ids), dtype=bool)
        keep[cols] = False
        t_all = len(ids)
        for kind in TABLES:                            # plain reads in order: a network file system maps slowly
            src = [np.fromfile(new / "cells" / f"{r['new_file']}.{kind}.f16", dtype=np.float16)
                   for r in swap.values()]
            if any(len(s) != n for s in src):
                raise typer.BadParameter(f"a new cell file does not hold {n} cells")
            if (old / f"{kind}.f16").stat().st_size != n * t_all * 2:
                raise typer.BadParameter(f"{old.name}/{kind}.f16 is not {n} cells of {t_all} channels")
            dst = new / f"{kind}.f16"
            if not dst.exists():
                with open(old / f"{kind}.f16", "rb") as fin, open(str(dst) + ".part", "wb") as f:
                    for a in range(0, n, STEP):
                        m = min(STEP, n - a)
                        blk = np.fromfile(fin, dtype=np.float16, count=m * t_all).reshape(m, t_all)
                        for c, s in zip(cols, src):
                            blk[:, c] = s[a:a + m]
                        blk.tofile(f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(str(dst) + ".part", dst)
            # the whole table read back: every other column bit for bit the old one, the new columns the new cells
            if dst.stat().st_size != n * t_all * 2:
                raise typer.Exit(typer.echo(f"FAIL {kind}.f16: not the old table's size") or 1)
            changed = np.zeros(len(cols), dtype=np.int64)
            with open(old / f"{kind}.f16", "rb") as fa, open(dst, "rb") as fb:
                for a in range(0, n, STEP):
                    m = min(STEP, n - a)
                    y = np.fromfile(fa, dtype=np.uint16, count=m * t_all).reshape(m, t_all)
                    x = np.fromfile(fb, dtype=np.uint16, count=m * t_all).reshape(m, t_all)
                    for j, (c, s) in enumerate(zip(cols, src)):
                        if not (x[:, c] == s[a:a + m].view(np.uint16)).all():
                            raise typer.Exit(typer.echo(f"FAIL {kind}.f16: column {c} is not the new cells") or 1)
                        changed[j] += int((x[:, c] != y[:, c]).sum())
                    x[:, cols] = y[:, cols]            # with the new columns set aside, the two must be one
                    if not np.array_equal(x, y):
                        raise typer.Exit(typer.echo(f"FAIL {kind}.f16: another column differs from {old.name} "
                                                    f"near cell {a}") or 1)
            typer.echo(f"{kind}.f16: {n:,} cells x {t_all} channels read back; {int(keep.sum())} columns equal to "
                       f"{old.name} bit for bit; {len(cols)} columns are the new cells, differing from the old "
                       f"column in {', '.join(f'{v / n:.1%}' for v in changed)} of the cells")
        lg = np.memmap(new / "log1p.f16", dtype=np.float16, mode="r", shape=(n, len(ids)))
        mod, rng = builder(), np.random.default_rng(2)
        for i, r in swap.items():
            k, f, info, t = at[i], r["new_file"], infos[i], tracks[at[i]]
            pear = float("nan")
            if bigwigs is not None:
                bw = mod.open_track(bigwigs, f, False)
                pear = check_pearson(lg, k, bw, rows, b, rng, check_cells)
                bw.close()
            p = prov.get(f, {})
            if p and (p.get("output_type") != t.get("output_type") or p.get("experiment") != t.get("experiment")):
                raise typer.BadParameter(f"{f}: not the channel's experiment or output type: {p}")
            tracks[k] = dict(t, file=f, log1p_scale=info["log1p_scale"], nonzero_mean=info["nonzero_mean"],
                             nan_share=info["nan_share"], observed_bases=info["observed_bases"],
                             negative_values=info["negative_values"], unobserved_contigs=info["unobserved_contigs"],
                             above_scale_share=info.get("above_scale_share"), sign=info.get("sign", 1.0),
                             check_pearson_cells_vs_bigwig=pear,
                             **{c: p.get(c) for c in ("assembly", "md5", "size", "lab")},
                             replaced=dict(file=t["file"], log1p_scale=t["log1p_scale"], nonzero_mean=t["nonzero_mean"],
                                           unobserved_contigs=list(t.get("unobserved_contigs") or []),
                                           check_pearson_cells_vs_bigwig=t.get("check_pearson_cells_vs_bigwig"),
                                           reason=r["reason"], constants="the new file's own"))
            scales[k], nzs[k] = info["log1p_scale"], info["nonzero_mean"]
            typer.echo(f"  channel {k} {i}: {t['file']} -> {f}; scale {t['log1p_scale']:.4f} -> {scales[k]:.4f}, "
                       f"non-zero mean {t['nonzero_mean']:.4f} -> {nzs[k]:.4f}; unobserved stretches "
                       f"{len(info['unobserved_contigs'])}; check r (cells vs bigWig) {pear:.6f}")
    out = dict(rec, scales=scales, nonzero_mean=nzs, tracks=tracks, corrected_from=old.name, correction=correction,
               masked_from=old.name, masked_channels=len(hide),
               masked_reason=f"{correction}: each masked channel's own reason is in its track entry (masked)",
               replaced_channels=len(swap),
               **({"replaced_note": "these channels keep their place and id (the id is the old file's accession); "
                                    "file names the new file, replaced the old one; their scale and non-zero mean "
                                    "are the new file's own, not constants_from's"} if swap else {}))
    Path(str(new / "binned.json") + ".part").write_text(json.dumps(out, indent=1))
    os.replace(str(new / "binned.json") + ".part", new / "binned.json")
    typer.echo(f"{new.name}: {len(hide)} of {len(ids)} channels unobserved, {len(swap)} made anew; "
               f"{linked} files linked from {old.name}")


# ----------------------------------------------------------------------------------------------- the read-back

@app.command()
def readback(old: Path, new: Path, plan_tsv: Path, windows: int = 6, window: int = 131072, cell: int = 64,
             finest: int = 8, seed: int = 0,
             dump: Path = typer.Option(None, help="what the reader gave for the channels made anew, for "
                                                  "readback-bigwig")) -> None:
    """Reads ``windows`` windows of both stores through the trainer's own reader (``TrackTable.read``), each on
    both strands. In the new store a channel taken out must be uncovered and read zero; a channel made anew must
    be covered as its record says; every other column must be covered as in the old store and read the same
    values. The record must name exactly the plan's channels, and the channels taken out must hold signal in the
    old store."""
    import numpy as np

    from kron_dna import jtrack as J

    hide, swap = plan_of(plan_tsv, old)
    rec, now = json.loads((old / "binned.json").read_text()), json.loads((new / "binned.json").read_text())
    ids = list(rec["ids"])
    if list(now["ids"]) != ids:
        raise typer.Exit(typer.echo("FAIL: the channel ids or their order changed") or 1)
    said_hidden = {t["id"] for t in now["tracks"] if "masked" in t}
    said_new = {t["id"] for t in now["tracks"] if "replaced" in t}
    if not set(swap) <= said_new | said_hidden or said_new - set(swap) or said_hidden - set(hide) - set(swap) \
            or set(hide) - said_hidden:
        raise typer.Exit(typer.echo("FAIL: the record's changed channels are not the plan's") or 1)
    hide_ids = said_hidden                             # a channel to replace whose cells were not built is hidden
    untouched = [k for k, i in enumerate(ids) if i not in hide_ids and i not in said_new]
    for k in untouched:                                # constants and entries of every other channel as before
        if rec["tracks"][k] != now["tracks"][k] or rec["scales"][k] != now["scales"][k] \
                or rec["nonzero_mean"][k] != now["nonzero_mean"][k]:
            raise typer.Exit(typer.echo(f"FAIL: the record of channel {k}, which the plan does not name, changed") or 1)
    f = None if finest >= cell else finest
    a, b = J.TrackTable.open([f"s:{old}"], cell=cell, finest=f), J.TrackTable.open([f"s:{new}"], cell=cell, finest=f)
    hidden, made = np.isin(np.array(ids), sorted(hide_ids)), np.isin(np.array(ids), sorted(said_new))
    sw = a.stores[0].swap
    if not (hidden[sw] == hidden).all() or not (made[sw] == made).all():
        raise typer.Exit(typer.echo("FAIL: a changed channel's strand partner is not changed with it") or 1)
    sub = a.subs[0]
    cols, mcols = np.tile(hidden, sub), np.tile(made, sub)
    rest = ~cols & ~mcols
    rng = np.random.default_rng(seed)
    total, grid = int(rec["total_bases"]), int(np.lcm(a.grid, cell))
    signal = np.zeros(len(ids))
    differ, kept, ats = 0, [], []
    for _ in range(windows):
        at = int(rng.integers(0, (total - window) // grid)) * grid
        ats.append(at)
        for flip in (False, True):
            xa, ca = a.read(at, window, flip)
            xb, cb = b.read(at, window, flip)
            if cb[cols].any() or np.abs(xb[:, cols]).max(initial=0) != 0:
                raise typer.Exit(typer.echo(f"FAIL window {at} flip {flip}: a channel taken out is covered or reads "
                                            f"a value") or 1)
            if not (cb[rest] == ca[rest]).all() or not np.array_equal(xb[:, rest], xa[:, rest]):
                raise typer.Exit(typer.echo(f"FAIL window {at} flip {flip}: another channel differs from the old "
                                            f"store") or 1)
            if made.any():
                want = b.stores[0].covered(at, window)[made]
                if not (cb[mcols] == np.tile(want, sub)).all():
                    raise typer.Exit(typer.echo(f"FAIL window {at}: a new channel's cover is not its record's") or 1)
                differ += int((xb[:, mcols] != xa[:, mcols]).sum())
                # [fine bins of the window, new channels]: a cell's sub-bins are side by side, each all channels
                fine = xb.reshape(xb.shape[0], sub, len(ids))[:, :, made].reshape(-1, int(made.sum()))
                kept.append((at, flip, fine, want))
            signal += np.abs(xa).reshape(xa.shape[0], sub, len(ids)).sum((0, 1))
    if hidden.any() and signal[hidden].sum() <= 0:
        raise typer.Exit(typer.echo("FAIL: the channels taken out read zero in the old store too") or 1)
    if made.any() and differ == 0:
        raise typer.Exit(typer.echo("FAIL: the channels made anew read as in the old store") or 1)
    same = all(os.stat(old / f"{n}.f16").st_ino == os.stat(new / f"{n}.f16").st_ino for n in TABLES)
    if dump is not None and kept:
        tmp = dump.with_name(dump.name + ".part.npz")
        np.savez(tmp, ids=np.array(ids)[made], channels=np.flatnonzero(made), at=np.array([k[0] for k in kept]),
                 flip=np.array([k[1] for k in kept]), values=np.stack([k[2] for k in kept]),
                 covered=np.stack([k[3] for k in kept]), window=window, bin=window // (xb.shape[0] * sub))
        os.replace(tmp, dump)
    typer.echo(f"OK {new.name}: {windows} windows at {ats}, each on both strands; {int(hidden.sum())} of {len(ids)} "
               f"channels unobserved and zero ({int(cols.sum())} columns), old signal in them "
               f"{signal[hidden].sum():.1f} (channels of them without signal in these windows: "
               f"{int((signal[hidden] == 0).sum())}); {int(made.sum())} channels made anew ({int(mcols.sum())} "
               f"columns, {differ} values differ from the old store's); {int(rest.sum())} other columns equal to "
               f"{old.name}, with {len(untouched)} unchanged record entries; tables are hard links: {same}")


def global_values(bw, rows: list[tuple], at: int, length: int):
    """The bigWig's signal at global bases ``at:at + length`` of the layout (NaN as 0; a stretch the file does not
    cover stays zero)."""
    import numpy as np

    out = np.zeros(length, dtype=np.float64)
    have = bw.chroms()
    for c, s, e, off in rows:
        lo, hi = max(at, off), min(at + length, off + e - s)
        if lo >= hi or c not in have or have[c] < e:
            continue
        out[lo - at:hi - at] = np.nan_to_num(bw.values(c, s + lo - off, s + hi - off, numpy=True))
    return out


@app.command("readback-bigwig")
def readback_bigwig(dump: Path, new: Path, bigwigs: Path, least: float = 0.999) -> None:
    """What the trainer's reader gave for the channels made anew (``readback --dump``) against the bigWig they
    came from: the expected value of a bin is the training target of the signal as read (clipped at the channel's
    scale, over its non-zero mean, soft-clipped above 10), averaged over the bin's bases. Pearson per channel over
    all windows of both strands must reach ``least``; the largest difference is reported."""
    import numpy as np

    from kron_dna.prep.transforms import targets_np

    d = np.load(dump)
    rec = json.loads((new / "binned.json").read_text())
    rows = layout_rows(str(rec["genome"]))
    b, window = int(d["bin"]), int(d["window"])
    if b != int(rec["bin"]):
        raise typer.BadParameter("the dump was not read at the store's own bin")
    mod, ok = builder(), True
    for j, k in enumerate(d["channels"]):
        t = rec["tracks"][int(k)]
        bw = mod.open_track(bigwigs, t["file"], False)
        xs, ys, skipped = [], [], 0
        for w in range(len(d["at"])):
            if not d["covered"][w, j]:
                skipped += 1
                continue
            raw = global_values(bw, rows, int(d["at"][w]), window)
            lg = np.minimum(np.log1p(np.maximum(raw, 0)), t["log1p_scale"]).astype(np.float32)
            want = targets_np(np.expm1(lg) / t["nonzero_mean"], "RNA-seq" in rec["assays"][int(k)]).reshape(-1, b).mean(1)
            xs.append(want[::-1] if d["flip"][w] else want)
            ys.append(d["values"][w][:, j].astype(np.float64))
        bw.close()
        x, y = np.concatenate(xs), np.concatenate(ys)
        r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
        good = np.isfinite(r) and r >= least
        ok &= bool(good)
        typer.echo(f"{'OK' if good else 'FAIL'} channel {int(k)} {t['id']} from {t['file']}.bigWig: Pearson {r:.6f} "
                   f"over {len(x):,} bins of {b} bases ({len(xs)} reads, {skipped} uncovered); largest difference "
                   f"{np.abs(x - y).max():.4f} at a largest value of {x.max():.2f}; share of non-zero bins "
                   f"{(x > 0).mean():.3f}; record's check r {t['check_pearson_cells_vs_bigwig']:.6f}")
    if not ok:
        raise typer.Exit(1)


# ------------------------------------------------------------------------------------------------- the list

@app.command()
def sources(sources_json: Path, out: Path, store: list[str] = typer.Option(..., help="OLD_PATH=NEW_PATH")) -> None:
    """``sources_json`` with some stores' paths exchanged; everything else (names, order, shares, splits) is kept,
    and that is checked: the two lists must differ in those paths only."""
    if out.exists():
        raise typer.BadParameter(f"{out} exists")
    swap = dict(s.split("=", 1) for s in store)
    for o, n in swap.items():
        if not (Path(n) / "binned.json").exists():
            raise typer.BadParameter(f"{n} is not a finished store")
    was, specs, done = json.loads(sources_json.read_text()), json.loads(sources_json.read_text()), []
    for sp in specs:
        for k, st in enumerate(sp["stores"]):
            name, path = st.split(":", 1)
            if path in swap:
                sp["stores"][k] = f"{name}:{swap[path]}"
                done.append((sp["name"], name, path, swap[path]))
    if {d[2] for d in done} != set(swap):
        raise typer.BadParameter(f"not in the list: {sorted(set(swap) - {d[2] for d in done})}")
    back, undo = json.loads(json.dumps(specs)), {v: k for k, v in swap.items()}
    for sp in back:                                    # undo the exchange: what is left must be the old list
        parts = [s.split(":", 1) for s in sp["stores"]]
        sp["stores"] = [f"{name}:{undo.get(path, path)}" for name, path in parts]
    if back != was:
        raise typer.BadParameter("the new list differs from the old one in more than the paths")
    out.write_text(json.dumps(specs, indent=1) + "\n")
    for src, name, o, n in done:
        typer.echo(f"{src}.stores.{name}: {o} -> {n}")
    typer.echo(f"{out}: {len(done)} store paths exchanged; nothing else differs")


if __name__ == "__main__":
    app()
