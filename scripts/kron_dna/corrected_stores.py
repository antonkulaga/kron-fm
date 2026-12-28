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

Channels from tracks made again from raw reads (count files per replicate and strand, other contig names):

    python scripts/kron_dna/corrected_stores.py remade-plan FINDINGS.tsv OLD_STORE OUT_DIR --names NAMES.tsv
    uv run --script scripts/kron_dna/corrected_stores.py check-remade PLAN.tsv OLD_STORE BIGWIG_DIR OUT_DIR CHANNEL
    uv run --script scripts/kron_dna/corrected_stores.py cells PLAN.tsv OLD_STORE BIGWIG_DIR OUT_DIR --part I/N
    python scripts/kron_dna/corrected_stores.py compare PLAN.tsv EXPERIMENTS.tsv OLD_STORE CELLS_DIR OUT_DIR
    python scripts/kron_dna/corrected_stores.py annotate STORE NOTES.tsv --source TEXT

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
        "new_file", "reason", "detail"]
TABLES = ("target", "log1p")
STEP = 1 << 20
SIDE = "summed.json"          # in a folder of bigWigs: how a track of several of them is read (see Summed)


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


class Summed:
    """Count bigWigs of one channel (an experiment's replicates on one strand) read as their sum per million of
    their summed library size, under the layout's contig names. For tracks of raw counts whose files name the
    contigs otherwise (``names``: theirs -> the layout's) and leave out a contig that holds no read.

    A base without a value in a file counts as zero there (a count file stores only bases with reads). A contig
    is this track's only if every file lists it: one that a file does not hold is not offered (``chroms``), so the
    builder's scan records it as unobserved instead of reading zeros. ``sign`` follows the builder's ``Signed``
    per file: a file whose values are all negative is read with the sign turned."""

    def __init__(self, bws: list, names: dict, per_million: float) -> None:
        self.bws, self.per_million = list(bws), float(per_million)
        self.signs = []
        for b in self.bws:
            h = b.header()
            self.signs.append(-1.0 if h["maxVal"] <= 0 and h["minVal"] < 0 else 1.0)
        if len(set(self.signs)) != 1 or self.per_million <= 0:
            raise ValueError("a channel's files must share one sign convention and have a library size")
        self.sign = self.signs[0]
        self._theirs = [{names.get(c, c): c for c in b.chroms()} for b in self.bws]     # layout name -> the file's
        self._have = [{names.get(c, c): n for c, n in b.chroms().items()} for b in self.bws]

    def chroms(self, *a):
        out = {c: min(h[c] for h in self._have) for c in self._have[0] if all(c in h for h in self._have)}
        return out.get(a[0]) if a else out

    def header(self):
        return self.bws[0].header()

    def values(self, c, a, z, numpy=True):
        import numpy as np

        tot = np.zeros(z - a, dtype=np.float64)
        for b, names, sign in zip(self.bws, self._theirs, self.signs):
            x = np.asarray(b.values(names[c], a, z, numpy=True), dtype=np.float64)
            tot += np.where(np.isfinite(x), x, 0.0) * sign
        return (tot / self.per_million).astype(np.float32)

    def close(self) -> None:
        for b in self.bws:
            b.close()


def builder(bigwigs: Path | None = None):
    """``prep_bigwig_binned.py`` beside this file, as a module: the store builder's own code computes every cell.
    Registered under its name, so its worker function can be sent to the builder's pool. With a folder of bigWigs
    that holds ``summed.json`` (``names``, ``library_size`` per file), the builder opens a track as
    :class:`Summed` instead of its own mean of files; everything after the reading is the builder's."""
    name = "prep_bigwig_binned"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        mod.open_one = mod.open_track
    mod = sys.modules[name]
    if bigwigs is not None and (bigwigs / SIDE).exists():
        cfg = json.loads((bigwigs / SIDE).read_text())

        def open_summed(src: Path, fid: str, log2_ratio: bool):
            import pyBigWig

            parts = fid.split("+")
            return Summed([pyBigWig.open(str(src / f"{m}.bigWig")) for m in parts], cfg["names"],
                          sum(int(cfg["library_size"][m]) for m in parts) / 1e6)

        mod.open_track = open_summed
    elif bigwigs is not None:
        mod.open_track = mod.open_one
    return mod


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
    import multiprocessing

    multiprocessing.set_start_method("fork", force=True)      # the workers inherit the registered builder module
    builder(bigwigs).main(select, bigwigs, out, name=str(rec["genome"]), bin=int(rec["bin"]), workers=workers,
                   scale_percentile=float(rec["scale_percentile"]), convert_only=True, provenance=None,
                   check_cells=2000, split=None, exact=True, log2_ratio=False, constants=constants,
                   constants_by="file", chain=None)


@app.command()
def cells(plan_tsv: Path, old: Path, bigwigs: Path, out: Path, workers: int = 4,
          part: str = typer.Option("1/1", help="I/N: every N-th channel of the plan from the I-th on, so several "
                                               "jobs convert one plan into one folder")) -> None:
    """The cells of every file that replaces a channel of ``old``, into ``OUT/cells`` (a rerun skips finished
    files): the builder's own ``--convert-only --exact`` route at the store's bin, each file with its own scale and
    non-zero mean."""
    _, swap = plan_of(plan_tsv, old)
    if not swap:
        raise typer.BadParameter(f"the plan makes no channel of {old.name} anew")
    i, n = (int(v) for v in part.split("/"))
    rec = json.loads((old / "binned.json").read_text())
    at = {t["id"]: t for t in rec["tracks"]}
    out.mkdir(parents=True, exist_ok=True)
    sel = out / ("select.tsv" if n == 1 else f"select.part-{i}-of-{n}.tsv")
    write_select([dict(at[c], new_file=r["new_file"]) for c, r in list(swap.items())[i - 1::n]], sel, "new_file")
    convert(sel, bigwigs, out, rec, workers, None)


# ------------------------------------------------------------------ channels from tracks made again from raw reads

@app.command("remade-plan")
def remade_plan(findings: Path, old: Path, out_dir: Path,
                kinds: str = typer.Option("CAGE,RAMPAGE", help="the findings' kinds to take"),
                ambiguous: Path = typer.Option(None, help="TSV experiment, reason: experiments whose replicates the "
                                                          "findings do not settle; their channels stay as they are"),
                names: Path = typer.Option(..., help="TSV name, ucsc: the files' contig names and the layout's")
                ) -> None:
    """Which channels of ``old`` are made anew from the tracks of the findings' table, and from which files.

    A channel ``<experiment>_P`` is the experiment's ``plus`` files of uniquely placed reads, ``_M`` its ``minus``
    files, summed over the replicates the findings allow and divided by their summed library size in millions
    (:class:`Summed`). The replicates: all for a verdict ``use`` or ``with care``; for ``only in part`` the one the
    remark names (``replicate N only``; a remark that names none makes the experiment ambiguous); none for
    ``do not use`` (the channels stay as ``old`` has them, masked or not) and none for an experiment of
    ``--ambiguous``. Writes ``OUT_DIR/experiments.tsv`` (one row per experiment: the decision, the samples taken
    and left out), ``OUT_DIR/plan-candidates.tsv`` (one row per channel to make anew, read by ``cells`` and
    ``compare``) and ``OUT_DIR/bigwigs`` (a link per file under the name the builder asks for, and
    ``summed.json``)."""
    import re

    rec = json.loads((old / "binned.json").read_text())
    at = {t["id"]: t for t in rec["tracks"]}
    unsure = {r["experiment"]: r["reason"] for r in (read_table(ambiguous) if ambiguous else [])}
    by: dict = {}
    for r in read_table(findings):
        if r["kind"] in kinds.split(",") and r["places"] == "unique":
            by.setdefault(r["experiment"], []).append(r)
    links = out_dir / "bigwigs"
    links.mkdir(parents=True, exist_ok=True)
    exps, rows, sizes = [], [], {}
    for exp, rs in by.items():
        first = rs[0]
        samples = sorted({r["sample"] for r in rs})
        rep_of = {x: int(re.search(r"_rep(\d+)$", x).group(1)) for x in samples}
        take, why = list(samples), f"findings: {first['verdict']}: all replicates"
        only = re.match(r"replicate (\d+) only", first["remark"])
        if exp in unsure:
            take, why = [], f"left as it is: ambiguous in the findings: {unsure[exp]}"
        elif first["verdict"] == "do not use":
            take, why = [], f"left as it is: findings: do not use: {first['remark']}"
        elif first["verdict"] == "only in part":
            take = [x for x in samples if only and rep_of[x] == int(only.group(1))]
            why = f"findings: only in part: {first['remark']}" if take else \
                f"left as it is: ambiguous in the findings: only in part, but no replicate is named: {first['remark']}"
        elif first["verdict"] not in ("use", "with care"):
            take, why = [], f"left as it is: a verdict this rule does not know: {first['verdict']}"
        elif first["verdict"] == "with care":
            why = f"findings: with care, no replicate is to be left out: {first['remark']}"
        if f"{exp}_P" not in at or f"{exp}_M" not in at:
            take, why = [], "left as it is: the store has no channel pair of this experiment"
        lib = {x: int(next(r["library_size"] for r in rs if r["sample"] == x)) for x in samples}
        left = [x for x in samples if x not in take]
        exps.append(dict(experiment=exp, kind=first["kind"], biosample=first["biosample"], verdict=first["verdict"],
                         remark=first["remark"], decision="make anew" if take else "leave", reason=why,
                         samples_taken=",".join(take), samples_left_out=",".join(left) if take else "",
                         summed_library_size=sum(lib[x] for x in take), replicates_taken=len(take),
                         masked_in_old="yes" if "masked" in at.get(f"{exp}_P", {}) else "no"))
        if not take:
            continue
        for strand, tail in (("plus", "_P"), ("minus", "_M")):
            stems = []
            for x in take:
                r = next(r for r in rs if r["sample"] == x and r["strand"] == strand)
                stem = f"{x}.unique.{strand}"
                dst = links / f"{stem}.bigWig"
                if not dst.is_symlink():
                    os.symlink(r["file"], dst)
                sizes[stem] = lib[x]
                stems.append(dict(sample=x, file=Path(r["file"]).name, folder=Path(r["file"]).parent.name,
                                  library_size=lib[x], strand=strand, places="unique", counted=r["counted"],
                                  duplicates=r["duplicates"]))
            t = at[exp + tail]
            detail = dict(summed=stems, summed_library_size=sum(lib[x] for x in take),
                          units="5 prime ends of uniquely placed reads per million of the summed library size",
                          replicates_left_out=[dict(sample=x, library_size=lib[x], reason=why) for x in left],
                          findings_verdict=first["verdict"], findings_remark=first["remark"])
            rows.append(dict(store="", folder=old.name, path=str(old), channel=t["channel"], id=t["id"],
                             experiment=exp, file=t["file"], assay=t["assay"], biosample=t["biosample"],
                             target=t.get("target") or "", action="replace",
                             new_file="+".join(f"{x}.unique.{strand}" for x in take), reason=why,
                             detail=json.dumps(detail)))
    with open(names, newline="") as f:
        table = {r["name"]: r["ucsc"] for r in csv.DictReader(f, delimiter="\t")}
    (links / SIDE).write_text(json.dumps(dict(names=table, library_size=sizes), indent=1))
    write_table(out_dir / "experiments.tsv", exps, list(exps[0]))
    write_table(out_dir / "plan-candidates.tsv", rows, PLAN)
    made = [e for e in exps if e["decision"] == "make anew"]
    typer.echo(f"{len(exps)} experiments in the findings ({kinds}); {len(made)} to make anew ({len(rows)} channels, "
               f"{sum(e['masked_in_old'] == 'yes' for e in made)} of the experiments masked in {old.name}); "
               f"{len(exps) - len(made)} left as they are: "
               + "; ".join(f"{e['experiment']} ({e['reason'][:60]})" for e in exps if e["decision"] == "leave"))


def cells_against_bigwig(cells_dir: Path, fid: str, info: dict, bw, rows: list[tuple], b: int, chrom: str,
                         rna: bool) -> dict:
    """A finished pair of cell files against values worked out here from the track read again, not by the
    builder's scan: every whole cell of the layout's stretches on ``chrom``. Pearson and the largest difference,
    for the target and for log1p."""
    import numpy as np

    from kron_dna.prep.transforms import targets_np

    got = {k: np.memmap(cells_dir / "cells" / f"{fid}.{k}.f16", dtype=np.float16, mode="r") for k in TABLES}
    want = {k: [] for k in TABLES}
    have = {k: [] for k in TABLES}
    for c, s, e, off in rows:
        if c != chrom:
            continue
        c0, c1 = -(-off // b), (off + e - s) // b            # whole cells inside the stretch
        if c1 <= c0:
            continue
        a = s + c0 * b - off
        raw = np.nan_to_num(np.asarray(bw.values(c, a, a + (c1 - c0) * b, numpy=True), dtype=np.float64))
        lg = np.minimum(np.log1p(np.maximum(raw, 0)), info["log1p_scale"]).astype(np.float32)
        want["log1p"].append(lg.reshape(-1, b).mean(1, dtype=np.float64))
        want["target"].append(targets_np(np.expm1(lg) / info["nonzero_mean"], rna).reshape(-1, b).mean(1, dtype=np.float64))
        for k in TABLES:
            have[k].append(np.asarray(got[k][c0:c1], dtype=np.float64))
    out = {}
    for k in TABLES:
        x, y = np.concatenate(want[k]), np.concatenate(have[k])
        out[k] = dict(cells=len(x), nonzero=int((x > 0).sum()),
                      r=float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan"),
                      largest_difference=float(np.abs(x - y).max()), largest_value=float(x.max()))
    return out


@app.command("check-remade")
def check_remade(plan_tsv: Path, old: Path, bigwigs: Path, out: Path, channel: str, chrom: str = "chr19") -> None:
    """One channel of the plan end to end, before the batch: its cells by the builder's route with one worker,
    then the cells against the track read again over a whole chromosome (r must be 1.000000 for the target and
    for log1p). Prints the process's peak memory, the measure for the batch's workers."""
    import resource

    _, swap = plan_of(plan_tsv, old)
    rec = json.loads((old / "binned.json").read_text())
    t, r = next(t for t in rec["tracks"] if t["id"] == channel), swap[channel]
    out.mkdir(parents=True, exist_ok=True)
    sel = out / f"select.check-{channel}.tsv"
    write_select([dict(t, new_file=r["new_file"])], sel, "new_file")
    convert(sel, bigwigs, out, rec, 1, None)
    info = json.loads((out / "cells" / f"{r['new_file']}.json").read_text())
    bw = builder(bigwigs).open_track(bigwigs, r["new_file"], False)
    res = cells_against_bigwig(out, r["new_file"], info, bw, layout_rows(str(rec["genome"])), int(rec["bin"]), chrom,
                               "RNA-seq" in t["assay"])
    listed = len(bw.chroms())
    bw.close()
    ok = all(v["r"] >= 0.9999995 for v in res.values())
    for k, v in res.items():
        typer.echo(f"{channel} {k} on {chrom}: r {v['r']:.6f} over {v['cells']:,} cells ({v['nonzero']:,} non-zero); "
                   f"largest difference {v['largest_difference']:.5f} at a largest value of {v['largest_value']:.2f}")
    peak = max(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    typer.echo(f"{channel} from {r['new_file']}: scale {info['log1p_scale']:.4f}, non-zero mean "
               f"{info['nonzero_mean']:.4f}, observed bases {info['observed_bases']:,}, unobserved stretches "
               f"{len(info['unobserved_contigs'])}, contigs of the layout the track lists {listed}; "
               f"peak memory of a worker {peak / 1048576:.1f} GB")
    typer.echo(("OK" if ok else "FAIL") + f" check-remade {channel}")
    if not ok:
        raise typer.Exit(1)


def _pair_stats(args: tuple) -> dict:
    """Agreement of an experiment's new cells with its old ones over every cell of the layout (log1p, the
    stores' own bin), both strands against both, and the share of non-zero cells."""
    import numpy as np

    exp, new_p, new_m, old_p, old_m, pool = args
    arr = {k: np.fromfile(f, dtype=np.float16) for k, f in (("np", new_p), ("nm", new_m), ("op", old_p), ("om", old_m))}
    n = len(arr["np"])
    pairs = [("np", "op"), ("np", "om"), ("nm", "om"), ("nm", "op")]

    def pearson(view) -> dict:
        s1 = {k: 0.0 for k in arr}
        s2 = {k: 0.0 for k in arr}
        sxy = {p: 0.0 for p in pairs}
        cnt, step = 0, 1 << 24
        m = len(next(iter(view.values())))
        for a in range(0, m, step):
            blk = {k: np.asarray(v[a:a + step], dtype=np.float64) for k, v in view.items()}
            cnt += len(blk["np"])
            for k, x in blk.items():
                s1[k] += float(x.sum())
                s2[k] += float((x * x).sum())
            for x, y in pairs:
                sxy[(x, y)] += float((blk[x] * blk[y]).sum())
        out = {}
        for x, y in pairs:
            vx, vy = s2[x] - s1[x] ** 2 / cnt, s2[y] - s1[y] ** 2 / cnt
            out[f"{x}_{y}"] = (sxy[(x, y)] - s1[x] * s1[y] / cnt) / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else float("nan")
        return out

    fine = pearson(arr)
    k = n // pool * pool
    coarse = pearson({key: v[:k].astype(np.float32).reshape(-1, pool).mean(1) for key, v in arr.items()})
    return dict(experiment=exp, cells=n, **{f"r_{key}": v for key, v in fine.items()},
                **{f"r{pool}_{key}": v for key, v in coarse.items()},
                **{f"nonzero_{key}": float((v > 0).mean()) for key, v in arr.items()})


@app.command()
def compare(candidates: Path, experiments: Path, old: Path, cells_dir: Path, out_dir: Path, workers: int = 4,
            pool: int = 16, lost: Path = typer.Option(None, help="a list of experiments to mark in the table (those "
                                                                 "whose old files lost most of the reads)")) -> None:
    """The new cells of every experiment of ``candidates`` against the old ones of ``old`` (its cell files), over
    every cell of the layout, on log1p: the strand check and the table of agreement.

    Strand: Pearson of the new ``_P`` with the old ``_P`` and with the old ``_M``, and the same for the new ``_M``.
    An experiment whose new channel fits the old one of the other strand better, or whose check cannot be worked
    out (an old or new channel without signal), is not written: ``OUT_DIR/plan.tsv`` holds the candidates' rows of
    the experiments that passed, ``OUT_DIR/agreement.tsv`` one row per experiment, sorted by agreement (the mean
    of the two same-strand correlations at the store's bin; ``r<pool>`` is the same after averaging ``pool``
    cells)."""
    from multiprocessing import Pool

    rows = read_table(candidates)
    rec = json.loads((old / "binned.json").read_text())
    at = {t["id"]: t for t in rec["tracks"]}
    by: dict = {}
    for r in rows:
        by.setdefault(r["experiment"], {})[r["id"][-1]] = r
    jobs = []
    for exp, pm in by.items():
        f = lambda r: cells_dir / "cells" / f"{r['new_file']}.log1p.f16"
        g = lambda r: old / "cells" / f"{at[r['id']]['file']}.log1p.f16"
        jobs.append((exp, f(pm["P"]), f(pm["M"]), g(pm["P"]), g(pm["M"]), pool))
    with Pool(workers) as p:
        stats = {s["experiment"]: s for s in p.imap_unordered(_pair_stats, jobs)}
    info = {r["experiment"]: r for r in read_table(experiments)}
    marked = set(lost.read_text().split()) if lost else set()
    table = []
    for exp, s in stats.items():
        same_p, other_p, same_m, other_m = s["r_np_op"], s["r_np_om"], s["r_nm_om"], s["r_nm_op"]
        ok = same_p > other_p and same_m > other_m          # False for a NaN: a check that cannot be worked out
        e = info[exp]
        old_nz, new_nz = (s["nonzero_op"] + s["nonzero_om"]) / 2, (s["nonzero_np"] + s["nonzero_nm"]) / 2
        table.append(dict(experiment=exp, kind=e["kind"], biosample=e["biosample"], verdict=e["verdict"],
                          agreement=(same_p + same_m) / 2, other_strand=(other_p + other_m) / 2,
                          r_newP_oldP=same_p, r_newP_oldM=other_p, r_newM_oldM=same_m, r_newM_oldP=other_m,
                          **{f"agreement_pooled_{pool}_cells": (s[f"r{pool}_np_op"] + s[f"r{pool}_nm_om"]) / 2},
                          nonzero_cells_old=old_nz, nonzero_cells_new=new_nz,
                          nonzero_new_over_old=new_nz / old_nz if old_nz else float("nan"),
                          summed_library_size=e["summed_library_size"], replicates_taken=e["replicates_taken"],
                          samples_taken=e["samples_taken"], samples_left_out=e["samples_left_out"],
                          masked_in_old=e["masked_in_old"], old_file_lost_most_reads="yes" if exp in marked else "no",
                          strand_check="passed" if ok else "FAILED", written="yes" if ok else "no"))
    table.sort(key=lambda r: (r["agreement"] != r["agreement"], r["agreement"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    write_table(out_dir / "agreement.tsv", table, list(table[0]))
    good = {r["experiment"] for r in table if r["written"] == "yes"}
    write_table(out_dir / "plan.tsv", [r for r in rows if r["experiment"] in good], PLAN)
    bad = [r["experiment"] for r in table if r["written"] == "no"]
    typer.echo(f"{len(table)} experiments compared over {next(iter(stats.values()))['cells']:,} cells; strand check "
               f"passed for {len(good)}, failed or not workable for {len(bad)}: {bad or 'none'}")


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
    back = [i for i in swap if "masked" in tracks[at[i]]]      # masked in the old store, real signal again here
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
                src_, dst = cells_dir / "cells" / f"{f}.{s}", new / "cells" / f"{f}.{s}"
                if s != "json" and src_.stat().st_size != n * 2:
                    raise typer.BadParameter(f"{src_} does not hold {n} cells")
                if not dst.exists():
                    try:                               # one file system: a link, no second copy
                        os.link(src_, dst)
                    except OSError:
                        shutil.copyfile(src_, str(dst) + ".part")
                        os.replace(str(dst) + ".part", dst)
        cols = np.array([at[i] for i in swap])
        keep = np.ones(len(ids), dtype=bool)
        keep[cols] = False
        t_all = len(ids)
        for kind in TABLES:                            # plain reads in order: a network file system maps slowly
            paths = [new / "cells" / f"{r['new_file']}.{kind}.f16" for r in swap.values()]
            if (old / f"{kind}.f16").stat().st_size != n * t_all * 2:
                raise typer.BadParameter(f"{old.name}/{kind}.f16 is not {n} cells of {t_all} channels")
            dst = new / f"{kind}.f16"
            if not dst.exists():
                src = [open(q, "rb") for q in paths]   # each new column is read in step with the table
                with open(old / f"{kind}.f16", "rb") as fin, open(str(dst) + ".part", "wb") as f:
                    for a in range(0, n, STEP):
                        m = min(STEP, n - a)
                        blk = np.fromfile(fin, dtype=np.float16, count=m * t_all).reshape(m, t_all)
                        for c, q in zip(cols, src):
                            blk[:, c] = np.fromfile(q, dtype=np.float16, count=m)
                        blk.tofile(f)
                    f.flush()
                    os.fsync(f.fileno())
                for q in src:
                    q.close()
                os.replace(str(dst) + ".part", dst)
            # the whole table read back: every other column bit for bit the old one, the new columns the new cells
            if dst.stat().st_size != n * t_all * 2:
                raise typer.Exit(typer.echo(f"FAIL {kind}.f16: not the old table's size") or 1)
            changed = np.zeros(len(cols), dtype=np.int64)
            src = [open(q, "rb") for q in paths]
            with open(old / f"{kind}.f16", "rb") as fa, open(dst, "rb") as fb:
                for a in range(0, n, STEP):
                    m = min(STEP, n - a)
                    y = np.fromfile(fa, dtype=np.uint16, count=m * t_all).reshape(m, t_all)
                    x = np.fromfile(fb, dtype=np.uint16, count=m * t_all).reshape(m, t_all)
                    for j, (c, q) in enumerate(zip(cols, src)):
                        if not (x[:, c] == np.fromfile(q, dtype=np.uint16, count=m)).all():
                            raise typer.Exit(typer.echo(f"FAIL {kind}.f16: column {c} is not the new cells") or 1)
                        changed[j] += int((x[:, c] != y[:, c]).sum())
                    x[:, cols] = y[:, cols]            # with the new columns set aside, the two must be one
                    if not np.array_equal(x, y):
                        raise typer.Exit(typer.echo(f"FAIL {kind}.f16: another column differs from {old.name} "
                                                    f"near cell {a}") or 1)
            for q in src:
                q.close()
            share = changed / n
            typer.echo(f"{kind}.f16: {n:,} cells x {t_all} channels read back; {int(keep.sum())} columns equal to "
                       f"{old.name} bit for bit; {len(cols)} columns are the new cells, differing from the old "
                       f"column in {share.min():.2%} to {share.max():.2%} of the cells (median "
                       f"{float(np.median(share)):.2%})")
        mod, rng = builder(bigwigs), np.random.default_rng(2)
        for i, r in swap.items():
            k, f, info, t = at[i], r["new_file"], infos[i], tracks[at[i]]
            pear = float("nan")
            if bigwigs is not None:
                bw = mod.open_track(bigwigs, f, False)   # against the column's cells, just compared with the table
                lg = np.fromfile(new / "cells" / f"{f}.log1p.f16", dtype=np.float16).reshape(n, 1)
                pear = check_pearson(lg, 0, bw, rows, b, rng, check_cells)
                bw.close()
            p = prov.get(f, {})
            if p and (p.get("output_type") != t.get("output_type") or p.get("experiment") != t.get("experiment")):
                raise typer.BadParameter(f"{f}: not the channel's experiment or output type: {p}")
            was_masked = {c: t[c] for c in ("masked", "unobserved_contigs_before") if c in t}
            t = {c: v for c, v in t.items() if c not in was_masked}
            before = was_masked.get("unobserved_contigs_before", t.get("unobserved_contigs") or [])
            extra = json.loads(r["detail"]) if r.get("detail") else {}
            tracks[k] = dict(t, file=f, log1p_scale=info["log1p_scale"], nonzero_mean=info["nonzero_mean"],
                             nan_share=info["nan_share"], observed_bases=info["observed_bases"],
                             negative_values=info["negative_values"], unobserved_contigs=info["unobserved_contigs"],
                             above_scale_share=info.get("above_scale_share"), sign=info.get("sign", 1.0),
                             check_pearson_cells_vs_bigwig=pear,
                             **{c: p.get(c) for c in ("assembly", "md5", "size", "lab")},
                             **extra,
                             replaced=dict(file=t["file"], log1p_scale=t["log1p_scale"], nonzero_mean=t["nonzero_mean"],
                                           unobserved_contigs=list(before),
                                           check_pearson_cells_vs_bigwig=t.get("check_pearson_cells_vs_bigwig"),
                                           reason=r["reason"], constants="the new file's own",
                                           **({"was_masked": was_masked["masked"]} if was_masked else {})))
            scales[k], nzs[k] = info["log1p_scale"], info["nonzero_mean"]
            typer.echo(f"  channel {k} {i}: {t['file']} -> {f}; scale {t['log1p_scale']:.4f} -> {scales[k]:.4f}, "
                       f"non-zero mean {t['nonzero_mean']:.4f} -> {nzs[k]:.4f}; unobserved stretches "
                       f"{len(info['unobserved_contigs'])}; check r (cells vs bigWig) {pear:.6f}"
                       + ("; masked before, real signal again" if was_masked else ""))
    history = list(rec.get("corrections") or ([dict(store=old.name, made_from=rec["corrected_from"],
                                                     correction=rec["correction"])] if rec.get("corrected_from") else []))
    out = dict(rec, scales=scales, nonzero_mean=nzs, tracks=tracks, corrected_from=old.name, correction=correction,
               corrections=history + [dict(store=new.name, made_from=old.name, correction=correction)],
               masked_from=old.name, masked_channels=sum("masked" in t for t in tracks),
               masked_reason="each masked channel's own reason is in its track entry (masked)",
               replaced_channels=sum("replaced" in t for t in tracks), unmasked_channels=len(back),
               **({"replaced_note": "a channel with an entry 'replaced' keeps its place and its id (where ids are "
                                    "file accessions, the id is still the old file's); file names what it holds "
                                    "now, replaced what it held; its scale and non-zero mean are the new track's "
                                    "own, not constants_from's"} if swap else {}))
    Path(str(new / "binned.json") + ".part").write_text(json.dumps(out, indent=1))
    os.replace(str(new / "binned.json") + ".part", new / "binned.json")
    typer.echo(f"{new.name}: {sum('masked' in t for t in tracks)} of {len(ids)} channels unobserved ({len(hide)} "
               f"of them newly), {len(swap)} made anew here ({len(back)} of them masked before); "
               f"{linked} files linked from {old.name}")


@app.command()
def annotate(store: Path, notes: Path,
             source: str = typer.Option(..., help="where the notes come from, written into the record")) -> None:
    """A later verdict of the findings written into the track entries of a store built here, before the store is
    put into a source list (the record's hash is part of a head's identity, so never after). ``notes``: TSV
    experiment, verdict, remark. Only the record changes, and in it only ``findings_verdict`` and
    ``findings_remark`` of the named experiments' channels (what they were is kept beside them); the record is
    written under a temporary name and renamed. Running it again with the same notes changes nothing."""
    rec = json.loads((store / "binned.json").read_text())
    if not rec.get("corrected_from"):
        raise typer.BadParameter(f"{store.name} was not built by this script")
    note = {r["experiment"]: r for r in read_table(notes)}
    done, seen = 0, set()
    for t in rec["tracks"]:
        r = note.get(t.get("experiment"))
        if r is None:
            continue
        seen.add(t["experiment"])
        if t.get("findings_verdict") == r["verdict"] and t.get("findings_remark") == r["remark"]:
            continue
        t.update(findings_verdict_at_build=t.get("findings_verdict"), findings_remark_at_build=t.get("findings_remark"),
                 findings_verdict=r["verdict"], findings_remark=r["remark"], findings_updated_from=source)
        done += 1
    if set(note) - seen:
        raise typer.BadParameter(f"experiments the store does not hold: {sorted(set(note) - seen)}")
    if done:
        rec["annotations"] = list(rec.get("annotations") or []) + [dict(source=source, channels=done,
                                                                         experiments=sorted(seen))]
        Path(str(store / "binned.json") + ".part").write_text(json.dumps(rec, indent=1))
        os.replace(str(store / "binned.json") + ".part", store / "binned.json")
    typer.echo(f"{store.name}: the verdict of {len(seen)} experiments written into {done} track entries")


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
    rec.setdefault("tracks", [{} for _ in ids])        # a store whose record has no track entries
    was_hidden = {t["id"] for t in rec["tracks"] if "masked" in t}            # masks the old store brought along
    was_new = {t["id"] for t in rec["tracks"] if "replaced" in t} - set(swap)
    said_hidden = {t["id"] for t in now["tracks"] if "masked" in t}
    said_new = {t["id"] for t in now["tracks"] if "replaced" in t} - was_new
    if not set(swap) <= said_new | said_hidden or said_new - set(swap) \
            or said_hidden - set(hide) - set(swap) - was_hidden or (set(hide) | was_hidden) - set(swap) - said_hidden:
        raise typer.Exit(typer.echo("FAIL: the record's changed channels are not the plan's") or 1)
    hide_ids = said_hidden                             # a channel to replace whose cells were not built is hidden
    untouched = [k for k, i in enumerate(ids) if i not in (set(hide) | set(swap))]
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
                want = b.stores[0].covered(at, window)
                want = (want[sw] if flip else want)[made]   # on the other strand a column holds its partner
                if not (cb[mcols] == np.tile(want, sub)).all():
                    raise typer.Exit(typer.echo(f"FAIL window {at}: a new channel's cover is not its record's") or 1)
                differ += int((xb[:, mcols] != xa[:, mcols]).sum())
                # [fine bins of the window, new channels]: a cell's sub-bins are side by side, each all channels
                fine = xb.reshape(xb.shape[0], sub, len(ids))[:, :, made].reshape(-1, int(made.sum()))
                kept.append((at, flip, fine, want))
            signal += np.abs(xa).reshape(xa.shape[0], sub, len(ids)).sum((0, 1))
    fresh = np.isin(np.array(ids), sorted(set(hide) - was_hidden))            # taken out here, not before
    if fresh.any() and signal[fresh].sum() <= 0:
        raise typer.Exit(typer.echo("FAIL: the channels taken out read zero in the old store too") or 1)
    if made.any() and differ == 0:
        raise typer.Exit(typer.echo("FAIL: the channels made anew read as in the old store") or 1)
    same = all(os.stat(old / f"{n}.f16").st_ino == os.stat(new / f"{n}.f16").st_ino for n in TABLES)
    if dump is not None and kept:
        tmp = dump.with_name(dump.name + ".part.npz")
        np.savez(tmp, ids=np.array(ids)[made], channels=np.flatnonzero(made), partner=sw[made],
                 gain=np.asarray(b.stores[0].flip_gain)[made], at=np.array([k[0] for k in kept]),
                 flip=np.array([k[1] for k in kept]), values=np.stack([k[2] for k in kept]),
                 covered=np.stack([k[3] for k in kept]), window=window, bin=window // (xb.shape[0] * sub))
        os.replace(tmp, dump)
    typer.echo(f"OK {new.name}: {windows} windows at {ats}, each on both strands; {int(hidden.sum())} of {len(ids)} "
               f"channels unobserved and zero ({int(cols.sum())} columns; {int(fresh.sum())} of them taken out "
               f"here, old signal in those {signal[fresh].sum():.1f}); {int(made.sum())} channels made anew "
               f"({int(np.isin(np.array(ids), sorted(was_hidden & set(swap))).sum())} of them masked in the old "
               f"store; {int(mcols.sum())} "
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
def readback_bigwig(dump: Path, new: Path, bigwigs: Path, least: float = 0.999,
                    show: str = typer.Option("", help="a channel id: its strand pair's reads of the first window "
                                                      "are printed, forward and on the other strand")) -> None:
    """What the trainer's reader gave for the channels made anew (``readback --dump``) against the track they
    came from: the expected value of a bin is the training target of the signal as read (clipped at the channel's
    scale, over its non-zero mean, soft-clipped above 10), averaged over the bin's bases. On the other strand the
    reader gives a column its strand partner's values, rows reversed, times the two non-zero means' ratio
    (``flip_gain``), so the expected value there is worked out from the partner's track. Per channel, over all
    windows of both strands: Pearson must reach ``least`` and every value must be the expected one within a
    float16's rounding; a channel without signal in these windows must read zero everywhere."""
    import numpy as np

    from kron_dna.prep.transforms import targets_np

    d = np.load(dump)
    rec = json.loads((new / "binned.json").read_text())
    rows = layout_rows(str(rec["genome"]))
    b, window = int(d["bin"]), int(d["window"])
    if b != int(rec["bin"]):
        raise typer.BadParameter("the dump was not read at the store's own bin")
    chans = [int(k) for k in d["channels"]]
    place = {k: j for j, k in enumerate(chans)}
    partner = [int(k) for k in d["partner"]] if "partner" in d.files else chans
    gain = d["gain"] if "gain" in d.files else np.ones(len(chans))
    ats = sorted({int(a) for a in d["at"]})
    mod = builder(bigwigs)
    want = {}                                          # channel -> window start -> expected forward bins
    for k in chans:
        t = rec["tracks"][k]
        bw = mod.open_track(bigwigs, t["file"], False)
        want[k] = {}
        for at in ats:
            raw = global_values(bw, rows, at, window)
            lg = np.minimum(np.log1p(np.maximum(raw, 0)), t["log1p_scale"]).astype(np.float32)
            want[k][at] = targets_np(np.expm1(lg) / t["nonzero_mean"], "RNA-seq" in rec["assays"][k]).reshape(-1, b).mean(1)
        bw.close()
    bad, empty, rs, worst, swapped_reads = [], 0, [], 0.0, 0
    for j, k in enumerate(chans):
        xs, ys, skipped = [], [], 0
        for w in range(len(d["at"])):
            if not d["covered"][w, j]:
                skipped += 1
                if np.abs(d["values"][w][:, j]).max() != 0:
                    bad.append((k, "an uncovered read holds a value"))
                continue
            at, flip = int(d["at"][w]), bool(d["flip"][w])
            x = want[partner[j]][at][::-1] * float(gain[j]) if flip else want[k][at]
            swapped_reads += int(flip and partner[j] != k)
            xs.append(x)
            ys.append(d["values"][w][:, j].astype(np.float64))
        if not xs:
            continue
        x, y = np.concatenate(xs), np.concatenate(ys)
        close = bool(np.all(np.abs(x - y) <= 1.5e-3 * np.abs(x) + 1e-4))
        worst = max(worst, float(np.max(np.abs(x - y) / (np.abs(x) + 1e-2))))
        if x.std() > 0 and y.std() > 0:
            r = float(np.corrcoef(x, y)[0, 1])
            rs.append(r)
            if r < least or not close:
                bad.append((k, f"Pearson {r:.6f}, every value within rounding: {close}"))
        else:
            empty += 1
            if np.abs(x).max() != 0 or np.abs(y).max() != 0:
                bad.append((k, "no spread in the expected or the read values, and not both zero"))
    if show:
        k = next(c for c in chans if rec["tracks"][c]["id"] == show)
        j, pj = place[k], place[partner[place[k]]]
        at = ats[0]
        w0 = next(w for w in range(len(d["at"])) if int(d["at"][w]) == at and not d["flip"][w])
        w1 = next(w for w in range(len(d["at"])) if int(d["at"][w]) == at and d["flip"][w])
        fwd, rev = d["values"][w0].astype(np.float64), d["values"][w1].astype(np.float64)
        ids = [rec["tracks"][c]["id"] for c in (k, partner[j])]
        cc = lambda u, v: float(np.corrcoef(u, v)[0, 1]) if u.std() > 0 and v.std() > 0 else float("nan")
        typer.echo(f"other strand, window {at}: {ids[0]} read on the other strand against {ids[1]} read forward and "
                   f"reversed, times the gain {float(gain[j]):.4f}: r {cc(rev[:, j], fwd[::-1, pj] * gain[j]):.6f}, "
                   f"largest difference {np.abs(rev[:, j] - fwd[::-1, pj] * gain[j]).max():.5f}; against its own "
                   f"forward read reversed: r {cc(rev[:, j], fwd[::-1, j]):.6f}; and {ids[1]} on the other strand "
                   f"against {ids[0]} forward reversed times {float(gain[pj]):.4f}: r "
                   f"{cc(rev[:, pj], fwd[::-1, j] * gain[pj]):.6f}; non-zero bins forward {int((fwd[:, j] > 0).sum())} "
                   f"and {int((fwd[:, pj] > 0).sum())}")
    typer.echo(f"{len(chans)} channels made anew against their tracks, {len(d['at'])} reads each ({len(ats)} windows, "
               f"both strands; {swapped_reads} reads on the other strand hold the strand partner): Pearson "
               f"{min(rs):.6f} at the least, {float(np.median(rs)):.6f} at the median over {len(rs)} channels with "
               f"signal; {empty} channels without signal in these windows read zero; largest relative difference "
               f"{worst:.5f}; failed: {len(bad)}")
    for k, why in bad[:20]:
        typer.echo(f"FAIL channel {k} {rec['tracks'][k]['id']}: {why}")
    typer.echo(("OK" if not bad else "FAIL") + f" readback-bigwig {new.name}")
    if bad:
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
