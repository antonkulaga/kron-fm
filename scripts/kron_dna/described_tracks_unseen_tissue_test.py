"""Test 2 of the described-tracks page: a held-out RNA measurement of a tissue, asked from the predictor by its
description (``kron_dna.jtrack.DescribedInput``, DECISIONS D48).

    python scripts/kron_dna/described_tracks_unseen_tissue_test.py OUT.json --run RUN_DIR --checkpoint CKPT \
        --lock SCRATCH/jepatracks/unseen-tissue-test-lock-NAME.json \
        --choice-tissues kidney --final-tissues "salivary gland" --also-held-out putamen \
        [--lock-run NAME=RUN_DIR ... --lock-comparison "NAME vs NAME" ...] [--read-final] [--check-only]

**The split that is used** (the reviewer's decision of 1 Jan 2027; the documented default, given on every call and
not built into the code): **kidney** is read to choose between design variants, **salivary gland** is the locked
final comparison, read once per run, and **putamen** is excluded (``--also-held-out putamen``: held out in
substance, never scored).

**The lock** (``--lock FILE``, required; one file per comparison, shared by all its calls). The first call
writes it and needs ``--lock-run NAME=RUN_DIR`` for every run that will be read on the final tissues and
``--lock-comparison "A vs B"`` for every comparison between them that will be reported. It fixes the source and
the store, the choice tissues and the final tissues (by their tracks' ids), the names excluded, those runs and those comparisons. Every
later call must give the same split (and the same runs and comparisons, when it gives them) or it fails. The lock
also keeps, per run, the digest of the description-vectors file first read for it, every output file written, and
the final reads:

- **no output file is ever overwritten**: the call fails when OUT exists, under any name and in any mode;
- **a final read is reserved before scoring**: with ``--read-final`` the run's entry is written into the lock
  after the checks and before the model is loaded, and a run that has an entry is refused. One final read per
  locked run, whatever OUT is called. A job that dies after reserving has used the read: only a person frees it,
  by hand in the lock, with a note;
- ``--read-final`` is refused for a run the lock does not list, with ``--check-only``, with a trial cap on the
  windows, and for any diagnostic.

What it does, in the page's order:

1. **The record.** The run's last ``record:`` line of ``manifest.txt`` gives the sources, the label table, the
   window, the cell and the predictor. The held-out tissues are the tracks of ``--target-store`` (of
   ``--source``) that the label table marks ``masked``; the training tissues are that store's tracks that training
   could draw. Each held-out tissue must be named in ``--choice-tissues`` (read to choose between design variants)
   or in ``--final-tissues`` (read once, and only with ``--read-final``; without it nothing of a final tissue is
   fitted, chosen or scored).
2. **A clean hold-out**, checked before any model is loaded (``--check-only`` stops after it, on a CPU): the
   script fails when a track that training could draw holds a held-out tissue in another form, and prints which.
3. **The case of each held-out tissue**, from the run's vocabulary: *trained* (its tissue vector exists and a
   track that was drawn has it: nothing is fitted, the predictor is asked for RNA-seq in that tissue from trained
   vectors) or *absent* (no vector: one vector is fitted on the tenth, model and readout frozen).
4. **The tenth.** A seeded tenth of the non-overlapping windows of the source's training chromosomes; every
   fifth of them is the development part. Every fit and every choice reads these windows alone.
5. **One ridge readout** from the predicted track state (one described track asked at a time, pooled to
   ``--score-bin`` bases) to the measured log1p RNA signal, rows pooled over the training tissues: one weight
   vector for all tissues, so a held-out tissue is read by the readout the training tissues fitted. Its strength is
   chosen on the development part, then it is refitted on the whole tenth and frozen.
6. **Baselines**, chosen on the tenth: the mean of all training tissues and the nearest training tissue (the one
   whose measured signal correlates best with the held-out tissue's on the tenth). Both are given twice, as
   *measured* tracks and as the *model's predictions* for them: the page does not say which it means.
7. **The score** on every non-overlapping window of the held-out chromosomes: Pearson of predicted and measured
   signal over all bins pooled, and the same after the measured mean across training tissues is subtracted from
   both (the tissue-specific part). Intervals: the held-out windows resampled.

A run trained with ``--tissue-key-map`` is read with the same map (from its record): a held-out tissue whose
key the map sends to a key that training drew is then the *trained* case with no alias given.

A run trained with ``--description-vectors`` (a fixed text vector per track beside the lookup vectors) is read
with the file its record names, and that file is checked against the record first (:func:`check_vectors`): the
same path, a sidecar equal to the one the record holds (model, template, date, label table digest, command), a
file not changed after its sidecar's date, the centre and the scale of its training tracks' vectors equal to the
record's (and, once the checkpoint is loaded, its centre equal to the checkpoint's in every dimension), and the
md5 the lock holds for this run from its first reading. The training record of the code up to feba360 stores no
digest of the file itself, so the vectors of tracks training never drew (the held-out ones) are tied to training
only through the sidecar, the file's time and the lock's md5 from the first reading on: say so when a score is
reported. Another file (``--tissue-vectors-file``), or the record's file when a check fails, is read only with
``--vectors-swap-diagnostic``; the output is then marked a diagnostic and is not a reading of test 2.
:func:`tissue_vectors_from_file` and :func:`track_descriptions` build the descriptions. With
``--description-vectors-only`` the tissue is known through the text vector alone, and a held-out tissue is a third
case, *described by text*: nothing is fitted, whether or not training drew the tissue.

**Two kinds of reading, reported apart** in the output and the printed table: ``prediction without any fitting``
(the tissue's description is built from what training left: trained vectors or the text vector) and ``fitting on
held-out tissue measurements`` (the *absent* case: a tissue vector fitted on the held-out tissue's own measured
signal on the tenth). In both, the nearest-tissue baseline is chosen with the held-out tissue's measured signal
on the tenth.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jepa_tracks as JT  # noqa: E402  (the trainer and the 24-track probe: Source, Genome, autocast_of)

from kron_dna import genome as G  # noqa: E402
from kron_dna import jtrack as J  # noqa: E402
from kron_dna import xheads as XH  # noqa: E402

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)          # the 24-track probe's grid (jepa_tracks.probe)
WORD = re.compile(r"[a-z0-9]+")


# ------------------------------------------------------------------------------------------------ the record

def read_record(run: Path) -> dict:
    """The run's record: the last ``record:`` line of its ``manifest.txt``."""
    lines = [ln for ln in open(run / "manifest.txt") if ln.startswith("record: ")]
    if not lines:
        raise typer.BadParameter(f"{run}/manifest.txt has no record line")
    return json.loads(lines[-1][len("record: "):])


def words(text: str) -> set:
    return set(WORD.findall(str(text).lower()))


def row_text(r: dict) -> str:
    return " ".join(str(r.get(k) or "") for k in ("biosample_term", "track", "experiment", "condition"))


def origin_text(r: dict) -> str:
    return " ".join(str(r.get(k) or "") for k in ("store", "track", "source", "experiment")).lower()


def tissue_key(r: dict) -> str:
    return J.description_of(r)["tissue"]


def named(r: dict, names: list[str]) -> bool:
    """A label row is named by one of ``names``: its track id, its tissue key or its biosample, case ignored."""
    own = {str(r.get("track") or "").lower(), tissue_key(r).lower(), str(r.get("biosample_term") or "").lower()}
    return any(n.lower() in own for n in names)


def drawable_rows(rows_of: dict, source: str, tracks: J.DescribedTracks, table) -> list:
    """``(source, store, row, drawable)`` of every label row. For ``source`` a row is drawable when training's own
    rule says so (:class:`kron_dna.jtrack.DescribedTracks`: described, not masked, not ``do_not_use``, not a second
    copy); for the other sources, whose tables are not opened here, when it is not masked and not ``do_not_use``."""
    out, at = [], {}
    t = 0
    for name, c in zip(table.names, table.channels):
        at[name] = t
        t += c
    for (src, store), rows in rows_of.items():
        for ch, r in enumerate(rows):
            if src == source and store in at:
                ok = bool(tracks.eligible[at[store] + ch])
            else:
                ok = not J.is_masked(r) and not J.is_unusable(r)
            out.append((src, store, r, ok))
    return out


def clean_hold_out(held: list, every: list, same_origin: str, also: list[str]) -> tuple[list, dict]:
    """The page's precondition. ``held``: the held-out tissues' label rows; ``every``: :func:`drawable_rows`.

    A **leak** is a row training could draw that (1) is a held-out track's own id in another store, or (2) comes
    from the same origin as the held-out tracks (``same_origin``, a pattern searched in the row's store, track,
    source and experiment) and names a held-out tissue: every word of the tissue's name is among the words of the
    row's biosample, track id, experiment or condition ("kidney" finds "Kidney - Cortex", "salivary gland" finds
    "Minor Salivary Gland"). ``also``: further names held out in substance (a region pooled into a track, as
    putamen), looked for among the same-origin rows in the same way.

    Not seen by this check, because the label table does not say it: which donors a pooled track holds.

    Returns the leaks and, per held-out tissue, the drawable rows of *other* origins that name it, by assay and
    tissue key: the other assays the tissue has in training, under whatever key."""
    origin = re.compile(same_origin, re.I)
    ids = {str(r.get("track")) for r in held}
    want = [(tissue_key(r), words(r.get("biosample_term") or tissue_key(r))) for r in held] \
        + [(a, words(a)) for a in also]
    leaks, others = [], {k: {} for k, _ in want}
    for src, store, r, ok in every:
        if not ok:
            continue
        have = words(row_text(r))
        if str(r.get("track")) in ids:
            leaks.append(dict(source=src, store=store, folder=r.get("store"), channel=int(r["channel"]),
                              track=r.get("track"), biosample=r.get("biosample_term"),
                              why="a held-out track's own id, drawable in another store"))
            continue
        for key, w in want:
            if w and w <= have:
                if origin.search(origin_text(r)):
                    leaks.append(dict(source=src, store=store, folder=r.get("store"), channel=int(r["channel"]),
                                      track=r.get("track"), biosample=r.get("biosample_term"), assay=r.get("assay"),
                                      why=f"same origin as the held-out tracks, names {key!r}"))
                else:
                    k2 = f"{r.get('assay')} | {tissue_key(r)} | {r.get('biosample_term')} | {src}"
                    others[key][k2] = others[key].get(k2, 0) + 1
    return leaks, others


# ---------------------------------------------------------------------------------------------------- the lock

NO_FIT = "prediction without any fitting"
FIT = "fitting on held-out tissue measurements"
LOCK_WHAT = ("the lock of one unseen-tissue comparison (described_tracks_unseen_tissue_test.py): the split, the "
             "runs and the comparisons read on the final tissues, fixed at the first call; the final reads, "
             "reserved before scoring, one per run; every output written")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def parse_lock_runs(items: list[str]) -> dict:
    """``NAME=RUN_DIR`` each -> ``{name: resolved folder}``; a name or a folder given twice is refused."""
    out: dict = {}
    for it in items:
        name, _, folder = it.partition("=")
        name, folder = name.strip(), folder.strip()
        if not name or not folder:
            raise typer.BadParameter(f"--lock-run {it!r}: NAME=RUN_DIR")
        path = str(Path(folder).resolve())
        if name in out or path in out.values():
            raise typer.BadParameter(f"--lock-run {it!r}: the name or the folder is given twice")
        out[name] = path
    return out


def parse_lock_comparisons(items: list[str], runs: dict) -> list:
    """``"A vs B"`` each -> sorted ``[[A, B], ...]`` of names of ``runs``."""
    out = []
    for it in items:
        pair = [v.strip() for v in it.split(" vs ")]
        if len(pair) != 2 or pair[0] == pair[1] or any(v not in runs for v in pair):
            raise typer.BadParameter(f"--lock-comparison {it!r}: 'A vs B', two different names of --lock-run "
                                     f"({sorted(runs)})")
        if pair in out:
            raise typer.BadParameter(f"--lock-comparison {it!r}: given twice")
        out.append(pair)
    return sorted(out)


@contextmanager
def lock_held(lock: Path):
    """The lock file is read and rewritten by one process at a time (an advisory flock on ``FILE.flock``)."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(str(lock) + ".flock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def load_lock(lock: Path) -> dict | None:
    if not lock.exists():
        return None
    try:
        return json.load(open(lock))
    except json.JSONDecodeError as e:
        raise typer.BadParameter(f"{lock}: not readable as a lock ({e}); a person repairs it, nothing is read")


def save_lock(lock: Path, record: dict) -> None:
    tmp = Path(f"{lock}.tmp-{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(record, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, lock)


def open_lock(lock: Path, fixed: dict, runs: dict | None = None, comparisons: list | None = None) -> dict:
    """The lock's record: written at the first call, matched at every later one.

    ``fixed``: ``source``, ``target_store``, ``choice_tissues``, ``final_tissues`` (the ids of the held-out
    tissues' tracks: a tissue's key differs between runs with and without a key map, its track id does not) and
    ``also_held_out`` of this call (lists sorted). ``runs`` (:func:`parse_lock_runs`) and ``comparisons`` (:func:`parse_lock_comparisons`):
    the runs read on the final tissues and the comparisons between them; required at the first call, and matched
    at a later one when given. A call that differs from the record fails and changes nothing."""
    with lock_held(lock):
        record = load_lock(lock)
        if record is None:
            if not runs:
                raise typer.BadParameter(
                    f"{lock} does not exist: the first call writes it and needs --lock-run NAME=RUN_DIR for every "
                    "run that will be read on the final tissues (and --lock-comparison 'A vs B' for each "
                    "comparison between them)")
            record = dict(what=LOCK_WHAT, created=now(), **fixed, runs=runs, comparisons=comparisons or [],
                          vectors={}, final_reads={}, outputs=[])
            save_lock(lock, record)
            return record
    given = dict(fixed)
    if runs:
        given["runs"] = runs
    if comparisons is not None and (comparisons or runs):
        given["comparisons"] = comparisons
    differs = {k: dict(lock=record.get(k), this_call=v) for k, v in given.items() if record.get(k) != v}
    if differs:
        raise typer.BadParameter(f"{lock} was fixed on {record.get('created')} and this call differs from it: "
                                 f"{json.dumps(differs)}. A lock is not changed; another comparison has another lock")
    return record


def change_lock(lock: Path, change) -> dict:
    """Reads the lock, applies ``change(record)`` (which may raise: nothing is then written) and writes it."""
    with lock_held(lock):
        record = load_lock(lock)
        if record is None:
            raise typer.BadParameter(f"{lock} is gone")
        change(record)
        save_lock(lock, record)
        return record


def name_in_lock(record: dict, run: Path) -> str | None:
    """The name under which the lock lists ``run`` among the runs read on the final tissues, or None."""
    return next((n for n, folder in record["runs"].items() if folder == str(Path(run).resolve())), None)


def reserve_final_read(lock: Path, run: Path, entry: dict) -> str:
    """Writes the run's final read into the lock, before anything of a final tissue is read. Refused for a run
    the lock does not list and for a run that has an entry already (whatever became of that read)."""
    def change(record: dict) -> None:
        name = name_in_lock(record, run)
        if name is None:
            raise typer.BadParameter(f"{lock}: {run} is not among the runs fixed for the final tissues "
                                     f"({sorted(record['runs'])}); it is not read on them")
        had = record["final_reads"].get(name)
        if had:
            raise typer.BadParameter(f"{lock}: the final tissues were read for {name!r} already ({had.get('state')}, "
                                     f"reserved {had.get('reserved')}, output {had.get('out')}): they are read once "
                                     "per run")
        record["final_reads"][name] = dict(entry, state="reserved, not finished", reserved=now())
    return name_in_lock(change_lock(lock, change), run)


def finish_final_read(lock: Path, name: str, out: Path) -> None:
    def change(record: dict) -> None:
        record["final_reads"][name].update(state="finished", finished=now(), out_md5=md5_of(out))
    change_lock(lock, change)


def pin_vectors(lock: Path, run: Path, file: Path, md5: str) -> dict:
    """The digest of the description-vectors file of a run, kept by the lock from the first reading on: a later
    call that finds another digest for the same run is refused. Returns the lock's entry."""
    key = str(Path(run).resolve())

    def change(record: dict) -> None:
        had = record.setdefault("vectors", {}).get(key)
        if had and had["md5"] != md5:
            raise typer.BadParameter(f"{lock}: the description vectors of {run} had the md5 {had['md5']} when first "
                                     f"read ({had['first_read']}, {had['file']}); {file} has {md5} now")
        if not had:
            record["vectors"][key] = dict(file=str(Path(file).resolve()), md5=md5, first_read=now())
    return change_lock(lock, change)["vectors"][key]


def claim_output(out: Path, lock: Path, kind: str, run: Path, content: dict) -> None:
    """Creates ``out`` with ``content`` and lists it in the lock; fails when it exists. Nothing is overwritten."""
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(out, "x") as f:
            json.dump(content, f, indent=1)
    except FileExistsError:
        raise typer.BadParameter(f"{out} exists: no output is overwritten, give another name")
    change_lock(lock, lambda record: record["outputs"].append(
        dict(out=str(out.resolve()), kind=kind, run=str(Path(run).resolve()), written=now())))


def fill_output(out: Path, content: dict) -> None:
    """The finished result in place of this call's own claim (:func:`claim_output`), in one step."""
    tmp = Path(f"{out}.tmp-{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(content, f, indent=1)
    os.replace(tmp, out)


# ------------------------------------------------------------------------- the vectors file against the record

def training_text_keys(rec: dict, rows_of: dict) -> list[str]:
    """The keys of the tracks training could draw, over every source of the record, by the rule of
    ``kron_dna.jtrack.DescribedTracks`` read from the label table alone: described, not masked, not
    ``do_not_use``, not a second copy of a track (same id, same bin) met earlier in the source's stores. These
    are the tracks whose text vectors gave the run its centre and scale."""
    keys = []
    for spec in rec["sources"]:
        seen: set = set()
        for store in spec["stores"]:
            rows = rows_of.get((spec["name"], str(store).split(":", 1)[0]))
            for r in rows or []:
                masked = J.is_masked(r)
                tid = (r.get("track"), str(r.get("bin") or "")) if r.get("track") else None
                skip = J.is_unusable(r) or (tid is not None and not masked and tid in seen)
                if tid is not None and not masked and not skip:
                    seen.add(tid)
                if not masked and not skip:
                    keys.append(J.track_key(r))
    return keys


def check_vectors(text_rec: dict, file: Path, rec: dict, rows_of: dict, swap: bool = False) -> tuple[dict, np.ndarray]:
    """Is ``file`` the description-vectors file the run was trained with? ``text_rec``: the record's
    ``described.description_vectors`` (``file``, ``sidecar``, ``width``, ``training_rows``, ``scale``,
    ``norm_of_the_centre``; a ``md5`` when a later trainer stores one).

    Checked: the path; the sidecar beside ``file`` against the record's copy, key by key; the file's time against
    its sidecar's date; the width; the number of training tracks, and the centre's norm and the scale of their
    vectors (``DescribedInput.set_text``'s statistics) against the record's; the md5 against the record's, when
    the record has one. Not checkable from a record without a digest: the content of the vectors of tracks
    training never drew.

    Any difference is refused unless ``swap`` (``--vectors-swap-diagnostic``); the returned report then says
    ``diagnostic`` and what differs. Returns the report and the centre ``[width]`` of the training tracks'
    vectors in ``file`` (None when a training track has no vector), for the check against the checkpoint."""
    file = Path(file)
    keys, vectors, side = J.read_description_vectors(file)
    recorded = {k: v for k, v in (text_rec.get("sidecar") or {}).items() if k != "keys"}
    differs = []
    if file.resolve() != Path(text_rec["file"]).resolve():
        differs.append(f"another file than the record's ({text_rec['file']})")
    other = sorted(k for k in set(side) | set(recorded) if side.get(k) != recorded.get(k))
    if other:
        differs.append("the sidecar differs from the record's in " + ", ".join(
            f"{k} ({str(recorded.get(k))[:60]!r} at training, {str(side.get(k))[:60]!r} now)" for k in other))
    changed_after = None
    try:
        made = datetime.strptime(str(side.get("date")), "%Y-%m-%dT%H:%M:%S%z").timestamp()
        changed_after = round(file.stat().st_mtime - made)
        if changed_after > 120:
            differs.append(f"the file was written {changed_after} s after its sidecar's date")
    except ValueError:
        pass
    md5 = md5_of(file)
    recorded_md5 = text_rec.get("md5") or text_rec.get("file_md5")
    if recorded_md5 and recorded_md5 != md5:
        differs.append(f"md5 {md5}, the record's is {recorded_md5}")
    if vectors.shape[1] != int(text_rec["width"]):
        differs.append(f"vectors {vectors.shape[1]} wide, the record's {text_rec['width']}")
    at = {k: i for i, k in enumerate(keys)}
    train = list(dict.fromkeys(training_text_keys(rec, rows_of)))
    lost = [k for k in train if k not in at]
    centre, stats = None, dict(training_tracks=len(train), without_a_vector=len(lost))
    if lost:
        differs.append(f"no vector for {len(lost)} tracks training could draw (the first: {lost[0]})")
    elif len(train) >= 2:
        own = vectors[[at[k] for k in train]].astype(np.float64)
        centre = own.mean(0)
        stats.update(scale=float(np.sqrt(((own - centre) ** 2).mean())), norm_of_the_centre=float(np.linalg.norm(centre)))
        if len(train) != int(text_rec["training_rows"]):
            differs.append(f"{len(train)} tracks training could draw by the label table, the record has "
                           f"{text_rec['training_rows']}")
        for k in ("scale", "norm_of_the_centre"):
            if not np.isclose(stats[k], float(text_rec[k]), rtol=1e-4, atol=0.0):
                differs.append(f"the {k.replace('_', ' ')} of the training tracks' vectors is {stats[k]:.6g}, the "
                               f"record's {float(text_rec[k]):.6g}")
    else:
        differs.append("fewer than two tracks training could draw")
    if differs and not swap:
        raise typer.BadParameter(f"{file} is not verifiably the description vectors of the run: "
                                 + "; ".join(differs) + ". --vectors-swap-diagnostic reads it all the same and "
                                 "marks the output a diagnostic, not a reading of test 2")
    report = dict(read_from=str(file.resolve()), md5=md5, md5_in_the_training_record=recorded_md5,
                  same_path_as_the_record=file.resolve() == Path(text_rec["file"]).resolve(),
                  sidecar_equals_the_record_s=not other, seconds_from_the_sidecar_s_date_to_the_file_s_time=changed_after,
                  statistics_of_the_training_tracks=stats, diagnostic=bool(differs), differs=differs,
                  verified=("the path, the sidecar (model, template, date, label table md5, command), the file's "
                            "time against the sidecar's date, the width, the number of training tracks, the scale "
                            "and the centre's norm of their vectors"
                            + (", the md5 against the record's" if recorded_md5 else "")),
                  not_verifiable=None if recorded_md5 else
                  "the training record stores no digest of the file: the vectors of tracks training never drew "
                  "(the held-out tissues') are tied to training only by the sidecar, the file's time and the md5 "
                  "the lock keeps from the first reading on")
    return report, (None if centre is None else centre.astype(np.float32))


def check_centre(first: J.DescribedInput, centre: np.ndarray | None) -> float:
    """The centre of the training tracks' vectors in the file against the checkpoint's, in every dimension;
    returns the largest difference. Refused when they differ (or when the file gave no centre)."""
    if centre is None:
        raise typer.BadParameter("the file gave no centre of the training tracks' vectors to hold against the "
                                 "checkpoint's")
    mean = first.text_mean.detach().float().cpu().numpy().reshape(-1)
    worst = float(np.abs(mean - centre).max())
    if mean.shape != centre.shape or worst > 1e-4 * max(float(np.abs(mean).max()), 1e-6) + 1e-6:
        raise typer.BadParameter(f"the centre of the training tracks' vectors in the file differs from the "
                                 f"checkpoint's by up to {worst:.3g}: not the file the checkpoint was trained with")
    return worst


# --------------------------------------------------------------------------------- descriptions and the hook

def tissue_vectors_from_file(path: Path, rows: list, first: J.DescribedInput) -> torch.Tensor:
    """The text part of the descriptions of the tracks ``rows`` (label rows), ``[T, desc_width]``: each track's
    fixed vector from the file (``kron_dna.jtrack.read_description_vectors``, by ``track_key``), centred and scaled
    by the checkpoint's statistics of its training tracks and mapped by the checkpoint's ``text_map``
    (:meth:`DescribedInput.text_part`). Nothing here is fitted, and a track whose tissue training never drew gets
    its text part as any other does. It is what :func:`track_descriptions` adds as ``text``. Every row must have
    a vector in the file, and the file must be as wide as the checkpoint's."""
    if not first.text_dim:
        raise typer.BadParameter("this checkpoint's descriptions have no text vectors (it was trained without "
                                 "--description-vectors): its tissue vectors are a lookup table")
    keys, vectors, _ = J.read_description_vectors(path)
    at = {k: i for i, k in enumerate(keys)}
    lost = [J.track_key(r) for r in rows if J.track_key(r) not in at]
    if lost:
        raise typer.BadParameter(f"{path}: no vector for {len(lost)} of the {len(rows)} tracks (the first: {lost[0]})")
    if vectors.shape[1] != first.text_dim:
        raise typer.BadParameter(f"{path}: vectors {vectors.shape[1]} wide, the checkpoint's are {first.text_dim}")
    table = np.concatenate([np.zeros((1, vectors.shape[1]), np.float32), vectors[[at[J.track_key(r)] for r in rows]]])
    first.set_text(table)                                    # the statistics stay the checkpoint's
    with torch.no_grad():
        return first.text_part(torch.arange(1, len(rows) + 1, device=first.text_mean.device)).float()


def track_descriptions(first: J.DescribedInput, index: torch.Tensor, replace: dict | None = None,
                       text: torch.Tensor | None = None) -> torch.Tensor:
    """Descriptions ``[T, desc_width]`` of tracks given as vocabulary indices ``[T, fields]``: the sum of one
    vector per field, as :meth:`DescribedInput.describe`. ``replace``: ``{field: tensor [T, desc_width]}`` takes
    that field's vectors from the caller instead of the lookup table. ``text`` ``[T, desc_width]``
    (:func:`tissue_vectors_from_file`): the tracks' text parts, required for a checkpoint that has them; its
    tissue lookup vector is then left out where the checkpoint was trained without it."""
    if bool(first.text_dim) != (text is not None):
        raise ValueError("the text parts go with a checkpoint trained with description vectors, and only with one")
    parts = [] if text is None else [text]
    for i, f in enumerate(first.vocab.fields):
        if replace and f in replace:
            parts.append(replace[f])
        elif not (getattr(first, "text_alone", False) or (first.text_only and f == "tissue")):
            parts.append(F.embedding(index[:, i], first.vectors(f)))
    return sum(parts)


def asked_for(first: J.DescribedInput, index: torch.Tensor, replace: dict | None = None,
              text: torch.Tensor | None = None) -> torch.Tensor:
    """What the predictor is asked, one track at a time: ``[T, desc_width]``. :meth:`DescribedInput.asked` is the
    mean of ``ask(d)`` over the drawn tracks; over one track that is ``ask(d)``."""
    return first.ask(track_descriptions(first, index, replace, text)).float()


def pooled(z: torch.Tensor, k: int) -> torch.Tensor:
    """``[..., cells, d]`` -> ``[..., cells / k, d]``, the mean of each ``k`` cells."""
    if k == 1:
        return z
    return z.reshape(*z.shape[:-2], z.shape[-2] // k, k, z.shape[-1]).mean(-2)


# ----------------------------------------------------------------------------------------------- the readout

class Moments:
    """Running sums for a ridge from ``x`` ``[N, d]`` to ``y`` ``[N]``, in float64."""

    def __init__(self, d: int, dev) -> None:
        self.n = 0
        self.sx = torch.zeros(d, dtype=torch.float64, device=dev)
        self.sxx = torch.zeros(d, d, dtype=torch.float64, device=dev)
        self.sxy = torch.zeros(d, dtype=torch.float64, device=dev)
        self.sy = 0.0
        self.syy = 0.0

    def add(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x, y = x.double(), y.double()
        self.n += x.shape[0]
        self.sx += x.sum(0)
        self.sxx += x.T @ x
        self.sxy += x.T @ y
        self.sy += float(y.sum())
        self.syy += float((y * y).sum())

    def plus(self, other: "Moments") -> "Moments":
        out = Moments(len(self.sx), self.sx.device)
        out.n = self.n + other.n
        out.sx, out.sxx, out.sxy = self.sx + other.sx, self.sxx + other.sxx, self.sxy + other.sxy
        out.sy, out.syy = self.sy + other.sy, self.syy + other.syy
        return out

    def ridge(self, alpha: float) -> tuple[torch.Tensor, float]:
        """``(w [d], b)`` of the ridge on standardised ``x`` and centred ``y``, its strength ``alpha`` times the
        mean diagonal of the standardised x'x (the 24-track probe's ``_solve``), in the units of the raw ``x``."""
        n = float(self.n)
        mu, ybar = self.sx / n, self.sy / n
        cov = self.sxx - n * torch.outer(mu, mu)
        sd = (cov.diagonal() / n).clamp_min(1e-12).sqrt()
        xtx = cov / torch.outer(sd, sd)
        xty = (self.sxy - n * mu * ybar) / sd
        lam = alpha * xtx.diagonal().mean()
        ws = torch.linalg.solve(xtx + lam * torch.eye(len(sd), dtype=torch.float64, device=sd.device), xty)
        w = ws / sd
        return w.float(), float(ybar - (mu * w).sum())


def five(p: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Sums for a Pearson over the last axis of ``p`` and ``t``: ``[..., 5]`` (p, t, pp, tt, pt), float64."""
    p, t = p.double(), t.double()
    return torch.stack([p.sum(-1), t.sum(-1), (p * p).sum(-1), (t * t).sum(-1), (p * t).sum(-1)], -1)


def pearson_of(m: np.ndarray, n: float) -> np.ndarray:
    """Pearson from :func:`five` sums ``[..., 5]`` over ``n`` values; NaN where a side has no spread."""
    sp, st, spp, stt, spt = np.moveaxis(np.asarray(m, dtype=np.float64), -1, 0)
    vp, vt = n * spp - sp ** 2, n * stt - st ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (n * spt - sp * st) / np.sqrt(vp * vt)
    return np.where((vp > 1e-9 * np.maximum(n * spp, 1e-30)) & (vt > 0), r, np.nan)


def tiles(contigs: list, window: int, grid: int) -> list[tuple[str, int]]:
    """``(chrom, global offset)`` of the non-overlapping windows inside each contig, from its first grid point."""
    out = []
    for ch, s, e, off in contigs:
        lo = -(-off // grid) * grid
        for a in range(lo, off + (e - s) - window + 1, window):
            out.append((ch, a))
    return out


def num(v) -> float | None:
    v = float(v)
    return v if np.isfinite(v) else None


# -------------------------------------------------------------------------------------------------- the test

@app.command()
def main(out: Path,
         run: Path = typer.Option(..., help="the run's folder (manifest.txt with its record)"),
         checkpoint: Path = typer.Option(None, help="the checkpoint to read (not needed with --check-only)"),
         choice_tissues: str = typer.Option(..., help="held-out tissues read to choose between design variants: "
                                                      "comma-separated track ids, tissue keys or biosamples; "
                                                      "'' for none"),
         final_tissues: str = typer.Option(..., help="held-out tissues read once, with --read-final; '' for none"),
         lock: Path = typer.Option(..., help="the comparison's lock (a json, one per comparison, shared by all "
                                             "its calls): written at the first call, matched at every later "
                                             "one; it holds the split, the runs and comparisons of the final "
                                             "read, the final reads and every output"),
         lock_run: list[str] = typer.Option([], help="NAME=RUN_DIR, a run that will be read on the final tissues; "
                                                     "all of them at the first call, which fixes the list"),
         lock_comparison: list[str] = typer.Option([], help="'NAME vs NAME', a comparison that will be reported "
                                                            "on the final tissues; fixed at the first call"),
         read_final: bool = typer.Option(False, help="fit and score the final tissues too: once per run of the "
                                                     "lock, reserved in the lock before scoring"),
         source: str = typer.Option("human", help="the source of the list whose tracks are tested"),
         target_store: str = typer.Option("rnagtex", help="its store that holds the held-out RNA tracks and the "
                                                          "training tissues' (the name before the colon)"),
         tissue_alias: list[str] = typer.Option([], help="HELD_OUT_KEY=TRAINED_KEY: the held-out tissue is the "
                                                         "trained tissue vector of another key (GTEx names a "
                                                         "tissue by name, ENCODE by ontology id). A person's "
                                                         "statement, recorded; the tissue is then the trained "
                                                         "case and nothing is fitted"),
         same_origin: str = typer.Option("gtex|recount3", help="clean hold-out: a pattern for tracks made from "
                                                               "the same samples as the held-out ones"),
         also_held_out: list[str] = typer.Option([], help="clean hold-out: a further name held out in substance "
                                                          "(putamen), looked for among the same-origin tracks"),
         unclean_diagnostic: bool = typer.Option(False, help="go on after a failed clean hold-out; the result "
                                                             "says it may not be read as test 2"),
         check_only: bool = typer.Option(False, help="stop after the record, the split and the clean hold-out "
                                                     "(CPU, no checkpoint)"),
         labels: Path = typer.Option(None, help="the label table, when not the record's"),
         tissue_vectors_file: Path = typer.Option(None, help="for a run trained with --description-vectors: "
                                                             "the file of per-track text vectors to read in "
                                                             "place of the record's; only with "
                                                             "--vectors-swap-diagnostic"),
         vectors_swap_diagnostic: bool = typer.Option(False, help="read a description-vectors file that is not "
                                                                  "verifiably the run's (another file, template "
                                                                  "or content); the output is marked a diagnostic "
                                                                  "and is not a reading of test 2"),
         share: float = typer.Option(0.1, help="the share of the training windows every fit reads (the tenth)"),
         score_bin: int = typer.Option(128, help="bases per scored bin (the 24-track panel's: 128)"),
         vector_lr: float = 0.01, vector_epochs: int = 3, vector_batch: int = 8,
         vector_like: str = typer.Option("", help="absent case: the tissue key whose vector the fit starts from; "
                                                  "'' for the mean of all tissue vectors"),
         max_fit_windows: int = typer.Option(0, help="a cap on the tenth, for a trial only (recorded)"),
         max_test_windows: int = typer.Option(0, help="a cap on the held-out windows, for a trial only (recorded)"),
         draws: int = 1000, seed: int = 0) -> None:
    t_start = time.time()
    if out.exists():
        raise typer.BadParameter(f"{out} exists: no output is overwritten, give another name")
    if out.resolve() == lock.resolve():
        raise typer.BadParameter("OUT and --lock are one file")
    if read_final and (check_only or unclean_diagnostic or vectors_swap_diagnostic or tissue_vectors_file is not None
                       or max_fit_windows or max_test_windows):
        raise typer.BadParameter("--read-final reads the final tissues once: not with --check-only, a diagnostic, "
                                 "--tissue-vectors-file or a cap on the windows")
    if tissue_vectors_file is not None and not vectors_swap_diagnostic:
        raise typer.BadParameter("--tissue-vectors-file reads another file than the run's record names: only with "
                                 "--vectors-swap-diagnostic, and the output is then a diagnostic")
    rec = read_record(run)
    if not rec.get("described"):
        raise typer.BadParameter(f"{run}: the run has no described tracks")
    spec = next((s for s in rec["sources"] if s["name"] == source), None)
    if spec is None:
        raise typer.BadParameter(f"{run}: no source {source!r} in the record")
    if spec.get("split") or not spec.get("held_out"):
        raise typer.BadParameter(f"{source}: this test reads whole held-out chromosomes; the source is split "
                                 "by a per-base file")
    window, cell, finest = int(rec["window"]), int(rec["cell"]), int(rec["finest"])
    if score_bin % cell or window % score_bin:
        raise typer.BadParameter(f"--score-bin must be a multiple of the {cell}-base cell that divides the window")
    label_file = Path(labels or rec["described"]["describe_tracks"])
    fields = list(rec["described"]["describe_fields"])
    key_map_file = rec["described"].get("tissue_key_map")                    # the run's own map, or none
    rows_of = J.read_track_labels(label_file, J.read_tissue_key_map(key_map_file) if key_map_file else None)
    vocab = J.TrackVocab.build((r for rows in rows_of.values() for r in rows), fields)
    text_rec = rec["described"].get("description_vectors") or None
    text_only = bool(text_rec and text_rec.get("only"))
    vectors_file = Path(tissue_vectors_file or text_rec["file"]) if text_rec else None
    if tissue_vectors_file is not None and not text_rec:
        raise typer.BadParameter(f"{run}: the run was trained without --description-vectors; its tissue vectors "
                                 "are a lookup table and --tissue-vectors-file has nothing to go through")
    src = JT.Source(spec, finest, window, cell)
    table = src.table
    if target_store not in table.names or (source, target_store) not in rows_of:
        raise typer.BadParameter(f"{source}: no store {target_store!r} with label rows")
    tracks = J.described_tracks(source, table, rows_of, vocab)
    si = table.names.index(target_store)
    store = table.stores[si]
    if getattr(store, "kind", "") != "tracks_binned" or int(store.bin) > score_bin or score_bin % int(store.bin):
        raise typer.BadParameter(f"{target_store}: a pre-binned store whose bin divides --score-bin is needed")
    # A store made by masking channels of another (``masked_from`` in its binned.json) marks the masked channels as
    # covered nowhere, so that they supervise nothing in training. The test scores exactly those channels, so the
    # measured signal and its coverage are read from the store it was masked from (the same ids, bin and scales).
    measured_store = store
    masked_from = json.loads((Path(str(store.path)) / "binned.json").read_text()).get("masked_from")
    if masked_from:
        measured_store = XH.BinnedTrackStore.open(Path(str(store.path)).parent / str(masked_from))
        if (list(measured_store.ids) != list(store.ids) or int(measured_store.bin) != int(store.bin)
                or not np.array_equal(np.asarray(measured_store.scales), np.asarray(store.scales))):
            raise typer.BadParameter(f"{masked_from}: not the store {target_store} was masked from (ids, bin or scales)")
    t0 = int(sum(table.channels[:si]))                        # the store's first track in the source's numbering
    srows = rows_of[(source, target_store)]
    held_ch = [c for c, r in enumerate(srows) if J.is_masked(r)]
    train_ch = [c for c in range(len(srows)) if tracks.eligible[t0 + c]]
    left = [srows[c].get("track") for c in range(len(srows)) if c not in held_ch and c not in train_ch]
    if not held_ch or len(train_ch) < 3:
        raise typer.BadParameter(f"{target_store}: {len(held_ch)} held-out and {len(train_ch)} training tracks")

    # the split of the held-out tissues: choice, and final (read once)
    names = lambda s: [v.strip() for v in s.split(",") if v.strip()]               # noqa: E731
    choice = [c for c in held_ch if named(srows[c], names(choice_tissues))]
    final = [c for c in held_ch if named(srows[c], names(final_tissues))]
    found = {n_.lower() for c in held_ch for n_ in (str(srows[c].get("track")), tissue_key(srows[c]),
                                                    str(srows[c].get("biosample_term")))}
    stray = [n_ for n_ in names(choice_tissues) + names(final_tissues) if n_.lower() not in found]
    unassigned = [tissue_key(srows[c]) for c in held_ch if c not in choice and c not in final]
    if stray or unassigned or set(choice) & set(final):
        raise typer.BadParameter(
            f"the split must put every held-out tissue of {target_store} in exactly one of --choice-tissues and "
            f"--final-tissues. Held out: {[tissue_key(srows[c]) for c in held_ch]}; not assigned: {unassigned}; "
            f"in both: {[tissue_key(srows[c]) for c in set(choice) & set(final)]}; not a held-out tissue: {stray}")
    lock_runs = parse_lock_runs(list(lock_run))
    locked = open_lock(lock, dict(source=source, target_store=target_store,
                                  choice_tissues=sorted(str(srows[c].get("track")) for c in choice),
                                  final_tissues=sorted(str(srows[c].get("track")) for c in final),
                                  also_held_out=sorted(a_.strip().lower() for a_ in also_held_out)),
                       lock_runs or None, parse_lock_comparisons(list(lock_comparison), lock_runs))
    run_name = name_in_lock(locked, run)
    if read_final and run_name is None:
        raise typer.BadParameter(f"{lock}: {run} is not among the runs fixed for the final tissues "
                                 f"({sorted(locked['runs'])}); it is not read on them")
    if read_final and locked["final_reads"].get(run_name):
        raise typer.BadParameter(f"{lock}: the final tissues were read for {run_name!r} already "
                                 f"({locked['final_reads'][run_name]}): they are read once per run")
    print(f"lock {lock} (fixed {locked['created']}): choice {locked['choice_tissues']}, final "
          f"{locked['final_tissues']}, excluded {locked['also_held_out']}; runs of the final read "
          f"{sorted(locked['runs'])}, comparisons {locked['comparisons']}; this run is "
          + (f"{run_name!r} of them" if run_name else "not one of them (choice tissues only)"), flush=True)
    active = choice + (final if read_final else [])
    print(f"run {run.name}, code {rec['code']}; {source}/{target_store}: {len(train_ch)} training tissues, held out "
          f"{[tissue_key(srows[c]) for c in held_ch]}; choice {[tissue_key(srows[c]) for c in choice]}, final "
          f"{[tissue_key(srows[c]) for c in final]} ({'READ NOW' if read_final else 'not read'})"
          + (f"; neither training nor held out (never drawn, not scored): {left}" if left else ""), flush=True)

    # a clean hold-out (every held-out tissue of the store is checked, the final ones too: it reads labels only)
    every = drawable_rows(rows_of, source, tracks, table)
    leaks, others = clean_hold_out([srows[c] for c in held_ch], every, same_origin, list(also_held_out))
    clean = not leaks
    if leaks:
        print(f"NOT A CLEAN HOLD-OUT: {len(leaks)} tracks that training could draw hold a held-out tissue in "
              f"another form:", flush=True)
        by: dict = {}
        for lk in leaks:
            by.setdefault((lk["source"], lk["store"], lk["folder"], lk["why"]), []).append(lk)
        for (s_, st_, folder, why), v in by.items():
            print(f"  {s_}/{st_} ({folder}): {len(v)} tracks, {why}: "
                  + ", ".join(f"{lk['track']} (channel {lk['channel']})" for lk in v), flush=True)
    else:
        print("clean hold-out: no drawable track of the same origin names a held-out tissue (which donors a pooled "
              "track holds is not in the label table and was not checked)", flush=True)

    # the description vectors: the run's own file, checked against the record; anything else is a diagnostic
    vectors_check, centre = None, None
    if text_rec:
        vectors_check, centre = check_vectors(text_rec, vectors_file, rec, rows_of, swap=vectors_swap_diagnostic)
        if vectors_check["diagnostic"]:
            print(f"DIAGNOSTIC, not a reading of test 2: {vectors_file} is not verifiably the run's description "
                  f"vectors: {'; '.join(vectors_check['differs'])}", flush=True)
        else:
            vectors_check["in_the_lock"] = pin_vectors(lock, run, vectors_file, vectors_check["md5"])
            print(f"description vectors {vectors_file.name}: the record's file, sidecar and training statistics; "
                  f"md5 {vectors_check['md5']} (the record stores none: "
                  f"{vectors_check['not_verifiable'] or 'it does, and they agree'})", flush=True)
    diagnostic = ([] if clean else ["not a clean hold-out"]) + (
        ["the description vectors are not verifiably the run's: " + "; ".join(vectors_check["differs"])]
        if vectors_check and vectors_check["diagnostic"] else [])

    # the case of each held-out tissue, from the run's vocabulary and what training could draw
    alias = dict(a.split("=", 1) for a in tissue_alias)
    ti = fields.index("tissue")
    trained_keys: dict = {}
    for _, _, r, ok in every:
        if ok:
            trained_keys[tissue_key(r)] = trained_keys.get(tissue_key(r), 0) + 1
    cases = {}
    for c in held_ch:
        key = tissue_key(srows[c])
        asked_key = alias.get(key, key)
        if key in alias and not trained_keys.get(asked_key):
            raise typer.BadParameter(f"--tissue-alias {key}={asked_key}: no drawable training track has {asked_key!r}")
        n_tr = trained_keys.get(asked_key, 0)
        if asked_key in vocab.at["tissue"] and not n_tr:
            raise typer.BadParameter(f"tissue {asked_key!r} has a vector that no drawable track trained: neither case")
        cases[c] = dict(tissue=key, track=srows[c].get("track"), biosample=srows[c].get("biosample_term"),
                        set="choice" if c in choice else "final",
                        case=("described by text: the run has no tissue lookup vector, the tissue is known "
                              f"through the track's text vector; nothing is fitted ({n_tr} drawable training "
                              "tracks have its tissue key)") if text_only
                        else "trained: other tracks in training have this tissue vector; nothing is fitted"
                        if n_tr else "absent: no tissue vector in training; one vector is fitted on the tenth",
                        fitted=not n_tr and not text_only, asked_tissue_key=asked_key, by_alias=key in alias,
                        tissue_key_in_the_table=J.description_of({k: v for k, v in srows[c].items()
                                                                   if k != "tissue_key"})["tissue"],
                        training_tracks_with_this_vector=n_tr,
                        same_name_in_other_origins=dict(sorted(others.get(key, {}).items(), key=lambda kv: -kv[1])))
        print(f"  {key} ({cases[c]['set']}): {cases[c]['case']}"
              + (f" [asked as {asked_key!r}, by alias]" if key in alias else "")
              + (f"; {sum(others.get(key, {}).values())} drawable tracks of other origins name it under other "
                 f"keys (see same_name_in_other_origins; --tissue-alias makes one of them the asked vector)"
                 if not n_tr and others.get(key) else ""), flush=True)

    result = dict(
        test="test 2 of the described-tracks page: a held-out RNA measurement of a tissue",
        tissue_key_map=key_map_file,
        description_vectors=dict(text_rec, read_from=str(vectors_file), check=vectors_check) if text_rec else None,
        lock=dict(file=str(lock.resolve()), created=locked["created"], runs=locked["runs"],
                  comparisons=locked["comparisons"], this_run=run_name, also_held_out=locked["also_held_out"]),
        diagnostic=diagnostic or None,
        run=str(run), run_code=rec["code"], checkpoint=str(checkpoint) if checkpoint else None,
        script_code=subprocess.run(["git", "-C", str(Path(__file__).parent), "describe", "--always", "--dirty"],
                                   capture_output=True, text=True).stdout.strip(),
        label_table=str(label_file), source=source, target_store=target_store,
        target_store_folder=Path(str(store.path)).name,
        measured_signal_and_coverage_from=Path(str(measured_store.path)).name,
        split=dict(choice=[tissue_key(srows[c]) for c in choice], final=[tissue_key(srows[c]) for c in final],
                   read_final=read_final, final_was_read=bool(read_final and final),
                   note="the final tissues are fitted, chosen on and scored only with --read-final, once per "
                        "run of the lock, reserved there before scoring"),
        clean_hold_out=dict(clean=clean, leaks=leaks, same_origin=same_origin, also_held_out=list(also_held_out),
                            not_checked="which donors a pooled track holds (the label table does not say)"),
        readable_as_test_2=not diagnostic,
        tissues={cases[c]["tissue"]: cases[c] for c in held_ch},
        training_tissues=[tissue_key(srows[c]) for c in train_ch],
        neither_training_nor_held_out=left)
    if check_only or (leaks and not unclean_diagnostic):
        result["stopped"] = "check only" if check_only else "not a clean hold-out"
        claim_output(out, lock, "check only" if check_only else "stopped: not a clean hold-out", run, result)
        if leaks and not check_only:
            print(f"stopped: test 2 is not read on this run (the page: a clean hold-out). {out} holds the list. "
                  "--unclean-diagnostic goes on and marks the result.", flush=True)
        raise typer.Exit(2 if leaks else 0)
    if checkpoint is None or not Path(checkpoint).exists():
        raise typer.BadParameter("--checkpoint is needed, an existing file")
    if read_final and diagnostic:
        raise typer.BadParameter(f"--read-final is not for a diagnostic: {diagnostic}")
    # the final read is reserved in the lock, and the output claimed, before the model is loaded
    settings = dict(share=share, score_bin=score_bin, vector_lr=vector_lr, vector_epochs=vector_epochs,
                    vector_batch=vector_batch, vector_like=vector_like, draws=draws, seed=seed,
                    tissue_alias=list(tissue_alias))
    if read_final:
        reserve_final_read(lock, run, dict(run=str(run.resolve()), checkpoint=str(Path(checkpoint).resolve()),
                                           out=str(out.resolve()), script_code=result["script_code"],
                                           vectors_md5=vectors_check["md5"] if vectors_check else None,
                                           settings=settings, job=os.environ.get("SLURM_JOB_ID")))
    kind = "diagnostic" if diagnostic else ("final read" if read_final else "choice tissues")
    result["settings"] = settings
    claim_output(out, lock, kind, run, dict(result, stopped="started and not finished: this call's claim on the "
                                                            "file, replaced by the result when it ends"))

    # ------------------------------------------------------------------------------------------ the model
    dev = torch.device("cuda")
    torch.cuda.init()
    torch.manual_seed(seed)
    s = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "describe" not in s or s["describe"]["vocab"] != vocab.to_dict():
        raise typer.BadParameter(f"{checkpoint}: its vocabulary of descriptions is not the one {label_file} gives")
    step = int(s["step"])
    cols = tracks.columns()
    for a_, b_ in zip(("desc_index", "desc_sub", "desc_weight"), cols):     # as a resume checks it
        saved = s["track"][f"{source}.{a_}"]
        if not torch.equal(saved, torch.as_tensor(b_).to(saved.dtype)):
            raise typer.BadParameter(f"{checkpoint}: {label_file} describes the tracks of {source} (or holds them "
                                     "out) otherwise than at the checkpoint")
    col_of = lambda c: int(tracks.first[t0 + c])                                      # noqa: E731
    if any(float(s["track"][f"{source}.desc_weight"][col_of(c)]) != 0.0 for c in held_ch) or \
            any(float(s["track"][f"{source}.desc_weight"][col_of(c)]) <= 0.0 for c in train_ch):
        raise typer.BadParameter(f"{checkpoint}: a held-out track has weight in the first layer, or a training "
                                 "tissue has none")
    jt = J.JTrackConfig(**s["sources"][source])
    dna = G.KronGenome(G.KronGenomeConfig(**s["dna_config"]))
    dna.load_state_dict(s["dna"])
    pred = J.Predictor(jt)
    pred.load_state_dict({k[len(source) + 1:]: v for k, v in s["pred"].items() if k.startswith(source + ".")})
    first = J.described_from(s["describe"])
    del s
    dna, pred, first = dna.to(dev).eval(), pred.to(dev).eval(), first.to(dev).eval()
    for m in (dna, pred, first):
        for p in m.parameters():
            p.requires_grad_(False)
    dtype, pre = rec["dtype"], rec["pred_reads"] == "pre"
    k_pool = score_bin // cell
    bins = window // score_bin
    sb = score_bin // int(store.bin)
    lstm = pred.kind == "kronlstm"                       # its blocks run in the run's precision; a linear or MLP
    #                                                     predictor is run in full precision here

    def dna_state(at: int) -> torch.Tensor:
        """The DNA states the predictor reads, ``[1, cells, d_dna]`` float32, of the window at ``at``."""
        codes = torch.from_numpy(np.asarray(src.gen.bases[at:at + window]).astype(np.int64)).to(dev)
        with torch.no_grad(), JT.autocast_of(dtype):
            hp = J.dna_states(dna, codes[None], norm=False)
            return (hp if pre else dna.core_norm(hp)).float()

    def measured(at: int) -> tuple[torch.Tensor, np.ndarray]:
        """``(log1p signal [bins, store channels] float32, covered [channels])`` of the window at ``at``."""
        b = int(store.bin)
        y = np.asarray(XH.read_rows(measured_store.log1p, at // b, at // b + window // b), dtype=np.float32)
        return torch.from_numpy(y.reshape(bins, sb, -1).mean(1)), measured_store.covered(at, window)

    def states(h: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        """Predicted track states ``[T, bins, d_z]``: ``h`` ``[B, cells, d_dna]`` (B is 1 or T) asked ``ask``
        ``[T, desc_width]``, one described track each, pooled to the scored bin."""
        hh = h.expand(ask.shape[0], -1, -1)
        if lstm:
            with JT.autocast_of(dtype):
                return pooled(pred(hh, ask).float(), k_pool)
        return pooled(pred(hh, ask), k_pool)

    index = torch.as_tensor(tracks.index[[t0 + c for c in range(len(srows))]], device=dev)   # [channels, fields]
    for c in held_ch:                                            # a trained case: the asked tissue's own vector
        if not cases[c]["fitted"] and not text_only:             # (text only: no tissue vector is read at all)
            index[c, ti] = vocab.at["tissue"][cases[c]["asked_tissue_key"]]
    if bool(first.text_dim) != bool(text_rec) or first.text_only != text_only:
        raise typer.BadParameter(f"{checkpoint}: its description vectors are not the record's")
    if text_rec and not vectors_check["diagnostic"]:
        vectors_check["largest_difference_of_the_centre_from_the_checkpoint_s"] = check_centre(first, centre)
    # the text part of every channel of the store, held-out ones too: from the file, through the frozen map
    tv = tissue_vectors_from_file(vectors_file, srows, first) if text_rec else None          # [channels, width]
    text_of = lambda cs: None if tv is None else tv[cs]                                # noqa: E731
    with torch.no_grad():                                        # one track asked alone is DescribedInput.asked
        a1 = asked_for(first, index[train_ch], text=text_of(train_ch))
        a2 = first.asked(index[train_ch][:, None, :], torch.ones(len(train_ch), 1, device=dev),
                         None if tv is None else torch.as_tensor(train_ch, device=dev)[:, None] + 1)
        if not torch.allclose(a1, a2, atol=1e-5):
            raise RuntimeError("asked_for differs from DescribedInput.asked for one track")
        ask_train = a1
    used = train_ch + active                                     # the store's channels this reading touches

    # ------------------------------------------------------------------------------------------- the tenth
    rng = np.random.default_rng(seed)
    all_fit = tiles(src.train, window, src.grid)
    n_tenth = int(round(len(all_fit) * share))
    fit_w = [all_fit[i] for i in sorted(rng.permutation(len(all_fit))[:n_tenth].tolist())]
    if max_fit_windows:
        fit_w = fit_w[:max_fit_windows]
    print(f"step {step}; the tenth: {len(fit_w)} of {len(all_fit)} non-overlapping training windows of {window} "
          f"bases, every fifth the development part", flush=True)
    d_z = int(jt.d_z)
    mom = [Moments(d_z, dev), Moments(d_z, dev)]                  # [0] fitting part, [1] development part
    cache_h, cache_y, part = [], [], []
    yn, ys, yy = 0, torch.zeros(len(used), dtype=torch.float64), torch.zeros(len(used), len(used), dtype=torch.float64)
    skipped_fit = 0
    tick = time.time()
    for i, (_, at) in enumerate(fit_w):
        y, cov = measured(at)
        if not cov[used].all():
            skipped_fit += 1
            continue
        h = dna_state(at)
        with torch.no_grad():
            z = states(h, ask_train)                                            # [training tissues, bins, d_z]
        p_ = int(len(part) % 5 == 0)
        mom[p_].add(z.reshape(-1, d_z), y[:, train_ch].T.reshape(-1).to(dev))
        yu = y[:, used].double()
        yn, ys, yy = yn + yu.shape[0], ys + yu.sum(0), yy + yu.T @ yu
        cache_h.append(h[0].half().cpu())
        cache_y.append(y[:, used].half())
        part.append(p_)
        if i == 9 or (i + 1) % 200 == 0:
            print(f"  tenth: window {i + 1} of {len(fit_w)}, {(time.time() - tick) / (i + 1):.2f} s a window",
                  flush=True)
    part = np.asarray(part)
    fit_i, dev_i = np.flatnonzero(part == 0), np.flatnonzero(part == 1)
    if len(dev_i) < 2 or len(fit_i) < 2:
        raise RuntimeError("too few windows in the tenth")
    n_tr = len(train_ch)

    # the readout's strength, on the development part; then refitted on the whole tenth and frozen
    cand = [mom[0].ridge(a) for a in ALPHAS]
    sums = torch.zeros(len(ALPHAS), 5, dtype=torch.float64, device=dev)
    with torch.no_grad():
        for i in dev_i:
            z = states(cache_h[i].to(dev).float()[None], ask_train).reshape(-1, d_z)
            t = cache_y[i][:, :n_tr].float().T.reshape(-1).to(dev)
            for j, (w, b) in enumerate(cand):
                sums[j] += five(z @ w + b, t)
    dev_r = pearson_of(sums.cpu().numpy(), float(len(dev_i) * bins * n_tr))
    best = int(np.nanargmax(dev_r))
    alpha = ALPHAS[best]
    w_read, b_read = mom[0].plus(mom[1]).ridge(alpha)
    print(f"readout: one ridge from the predicted state ({d_z}) to log1p RNA signal at {score_bin} bases, "
          f"{n_tr} training tissues pooled; strength {alpha:g} (development Pearson {dev_r[best]:.4f}; grid "
          + ", ".join(f"{a:g}: {r:.4f}" for a, r in zip(ALPHAS, dev_r)) + ")", flush=True)
    read = lambda z: z @ w_read + b_read                                              # noqa: E731

    # the nearest training tissue of each held-out one: measured signals on the tenth
    mu = ys / yn
    cv = yy / yn - torch.outer(mu, mu)
    corr = (cv / torch.outer(cv.diagonal().sqrt(), cv.diagonal().sqrt())).numpy()
    nearest = {}
    for j, c in enumerate(active):
        r_ = corr[n_tr + j, :n_tr]
        nearest[c] = int(np.argmax(r_))                                               # a position in train_ch
        cases[c]["nearest_training_tissue"] = tissue_key(srows[train_ch[nearest[c]]])
        cases[c]["nearest_chosen_by"] = ("Pearson of measured log1p signals over the tenth (the plain signal, "
                                         "not its tissue-specific part)")
        cases[c]["measured_correlation_with_training_tissues_on_the_tenth"] = {
            tissue_key(srows[train_ch[q]]): round(float(r_[q]), 4) for q in np.argsort(-r_)}

    # the absent case: one tissue vector, fitted on the tenth through the frozen predictor and readout
    var_y = cv.diagonal()
    for j, c in enumerate(active):
        if not cases[c]["fitted"]:
            continue
        key = cases[c]["tissue"]
        (vec,) = J.add_description(first, key, "tissue", like=vector_like or None, freeze=(dna, pred))
        index[c, ti] = first.vocab.at["tissue"][key]
        opt = torch.optim.Adam([vec], lr=vector_lr)
        scaler = torch.amp.GradScaler("cuda", enabled=lstm and dtype == "fp16")
        scale = float(var_y[n_tr + j])
        gen = torch.Generator().manual_seed(seed)

        def dev_loss() -> tuple[float, float]:
            sm, se = torch.zeros(5, dtype=torch.float64, device=dev), 0.0
            with torch.no_grad():
                a = asked_for(first, index[c:c + 1], text=text_of([c]))
                for i in dev_i:
                    p = read(states(cache_h[i].to(dev).float()[None], a))[0]
                    t = cache_y[i][:, n_tr + j].float().to(dev)
                    sm += five(p, t)
                    se += float(((p - t) ** 2).sum())
            n = float(len(dev_i) * bins)
            return se / n / scale, float(pearson_of(sm.cpu().numpy(), n))

        lo_, r_ = dev_loss()
        trail = [dict(epoch=0, development_loss=lo_, development_pearson=num(r_))]
        kept = (trail[0]["development_loss"], 0, vec.detach().clone())
        for ep in range(1, vector_epochs + 1):
            order = fit_i[torch.randperm(len(fit_i), generator=gen).numpy()]
            for b0 in range(0, len(order), vector_batch):
                ii = order[b0:b0 + vector_batch]
                h = torch.stack([cache_h[i] for i in ii]).to(dev).float()
                t = torch.stack([cache_y[i][:, n_tr + j] for i in ii]).to(dev).float()
                a = asked_for(first, index[c:c + 1], text=text_of([c])).expand(len(ii), -1)
                loss = ((read(states(h, a)) - t) ** 2).mean() / scale
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            lo_, r_ = dev_loss()
            trail.append(dict(epoch=ep, development_loss=lo_, development_pearson=num(r_)))
            if lo_ < kept[0]:
                kept = (lo_, ep, vec.detach().clone())
        with torch.no_grad():
            vec.copy_(kept[2])
        vec.requires_grad_(False)
        cases[c]["vector_fit"] = dict(
            loss="mean squared error of the read-out prediction against the measured log1p signal, over the "
                 "tissue's variance on the tenth", windows_fitted=int(len(fit_i)), windows_development=int(len(dev_i)),
            optimiser="Adam", lr=vector_lr, epochs=vector_epochs, batch=vector_batch,
            start=f"the vector of {vector_like}" if vector_like else "the mean of all tissue vectors",
            kept_epoch=kept[1], kept_by="lowest loss on the development part of the tenth", trail=trail)
        print(f"  {key}: vector fitted, epoch {kept[1]} kept; development loss "
              + " -> ".join(f"{t_['development_loss']:.4f}" for t_ in trail), flush=True)
    del cache_h

    # --------------------------------------------------------------------- the held-out chromosomes, whole
    test_w = tiles(src.val, window, src.grid)
    held_bases = sum(r["end"] - r["start"] for r in src.gen.contigs if r["chrom"] in tuple(spec["held_out"]))
    if max_test_windows:
        test_w = test_w[:max_test_windows]
    ENT = ["model", "predicted mean of training tissues", "predicted nearest training tissue",
           "measured mean of training tissues", "measured nearest training tissue"]
    KIND = ["signal", "tissue-specific", "tissue-specific, prediction minus its own mean over training tissues"]
    per = np.zeros((len(test_w), len(active), len(ENT), len(KIND), 5))
    ctx = torch.zeros(n_tr, 2, 5, dtype=torch.float64, device=dev)        # the training tissues, for context
    ok_w = np.zeros(len(test_w), dtype=bool)
    with torch.no_grad():
        ask_all = asked_for(first, index[used], text=text_of(used))
        tick = time.time()
        for i, (_, at) in enumerate(test_w):
            y, cov = measured(at)
            if not cov[used].all():
                continue
            ok_w[i] = True
            y = y[:, used].to(dev).T                                       # [used, bins]
            p = read(states(dna_state(at), ask_all))                       # [used, bins]
            m_meas, m_pred = y[:n_tr].mean(0), p[:n_tr].mean(0)
            ctx += torch.stack([five(p[:n_tr], y[:n_tr]), five(p[:n_tr] - m_meas, y[:n_tr] - m_meas)], 1)
            for j, c in enumerate(active):
                q, t = nearest[c], y[n_tr + j]
                ents = [p[n_tr + j], m_pred, p[q], m_meas, y[q]]
                for e, v in enumerate(ents):
                    per[i, j, e, 0] = five(v, t).cpu().numpy()
                    per[i, j, e, 1] = five(v - m_meas, t - m_meas).cpu().numpy()
                    own = m_pred if e < 3 else m_meas
                    per[i, j, e, 2] = five(v - own, t - m_meas).cpu().numpy()
            if i == 9 or (i + 1) % 200 == 0:
                print(f"  held-out chromosomes: window {i + 1} of {len(test_w)}, "
                      f"{(time.time() - tick) / (i + 1):.2f} s a window", flush=True)
    per, chrom = per[ok_w], np.asarray([ch for ch, _ in test_w])[ok_w]
    nw = len(per)
    if nw < 2:
        raise RuntimeError("no held-out window was covered")
    brng = np.random.default_rng(seed)
    pick = brng.integers(0, nw, (draws, nw))
    point = pearson_of(per.sum(0), float(nw * bins))                       # [active, ENT, KIND]
    boot = np.stack([pearson_of(per[ix].sum(0), float(nw * bins)) for ix in pick])   # [draws, active, ENT, KIND]
    by_chrom = {ch: pearson_of(per[chrom == ch].sum(0), float((chrom == ch).sum() * bins))
                for ch in sorted(set(chrom))}

    def interval(v: np.ndarray) -> list:
        v = v[np.isfinite(v)]
        return [num(np.percentile(v, 2.5)), num(np.percentile(v, 97.5))] if len(v) else [None, None]

    scores = {}
    for j, c in enumerate(active):
        entry = {}
        for k, kind in enumerate(KIND):
            rows_ = {}
            for e, ent in enumerate(ENT):
                rows_[ent] = dict(pearson=num(point[j, e, k]), interval_95=interval(boot[:, j, e, k]),
                                  by_chromosome={ch: num(v[j, e, k]) for ch, v in by_chrom.items()})
                if e:
                    d = boot[:, j, 0, k] - boot[:, j, e, k]
                    base = point[j, e, k]
                    rows_[ent]["model_minus_this"] = dict(
                        difference=num(point[j, 0, k] - base), interval_95=interval(d),
                        note=None if np.isfinite(base) else "this baseline has no spread on this score (the "
                        "measured mean minus itself is zero): no correlation, no difference")
            entry[kind] = rows_
        scores[cases[c]["tissue"]] = entry
    ctx_r = pearson_of(ctx.cpu().numpy(), float(nw * bins))                # [training tissues, 2]

    result.update(
        step=step, seconds=round(time.time() - t_start),
        windows=dict(window=window, score_bin=score_bin, bins_per_window=bins,
                     the_tenth=dict(share=share, drawn=len(fit_w), of=len(all_fit), seed=seed,
                                    not_covered_and_skipped=skipped_fit, fitting_part=int(len(fit_i)),
                                    development_part=int(len(dev_i)), cap=max_fit_windows or None,
                                    how="a seeded draw among the non-overlapping windows of the source's training "
                                        "contigs; every fifth used window is the development part",
                                    read_by="the ridge readout, its strength, the nearest tissue, the fitted vectors"),
                     held_out=dict(chromosomes=list(spec["held_out"]), windows=int(nw), of=len(test_w),
                                   bases_scored=int(nw * window), bases_of_the_chromosomes=int(held_bases),
                                   cap=max_test_windows or None,
                                   how="every non-overlapping window inside the contigs that have room for one")),
        readout=dict(kind="one ridge, predicted track state -> measured log1p RNA signal, rows pooled over the "
                          "training tissues; inputs standardised, strength alpha x the mean diagonal of x'x",
                     inputs=d_z, alpha=alpha, alpha_grid=list(ALPHAS),
                     development_pearson={f"{a:g}": num(r) for a, r in zip(ALPHAS, dev_r)},
                     alpha_chosen_by="Pearson over all bins and training tissues of the development part pooled; "
                                     "then refitted on the whole tenth and frozen",
                     rows_fitted=int(mom[0].n + mom[1].n)),
        predictor=dict(asked="one described track at a time: ask(d) of its description d (the sum of its "
                             "fields' vectors" + (", without the tissue's lookup vector" if text_only else "")
                             + (" plus the mapped text vector of the track" if text_rec else "")
                             + "), which is DescribedInput.asked over one track",
                       reads="the last layer before the core's norm" if pre else "the DNA states after the core's norm",
                       kind=pred.kind, precision=dtype if lstm else "fp32 (DNA states computed in " + dtype + ")"),
        score=dict(signal="Pearson of predicted and measured log1p signal over all scored bins of the held-out "
                          "chromosomes pooled",
                   tissue_specific="the same after the measured mean across training tissues, per bin, is "
                                   "subtracted from both",
                   third="not the page's score: the prediction minus the mean of the model's predictions over the "
                         "training tissues, against the measured signal minus the measured mean",
                   intervals=f"95 %, {draws} resamplings of the held-out windows (two chromosomes are too few to "
                             "resample; each is given by itself)",
                   baselines="both families are given, measured tracks and the model's predictions for them: the "
                             "page does not say which it means"),
        **{NO_FIT: dict(
            note="nothing was fitted for these tissues: each was asked from the predictor by a description built "
                 "from what training left (trained vectors, or the track's text vector). The shared ridge readout "
                 "was fitted on the training tissues' measurements on the tenth. Only the nearest-tissue baseline "
                 "was chosen with the held-out tissue's measured signal on the tenth",
            tissues={cases[c]["tissue"]: scores[cases[c]["tissue"]] for c in active if not cases[c]["fitted"]}),
           FIT: dict(
            note="for these tissues one tissue vector was fitted on the held-out tissue's own measured signal on "
                 "the tenth (training chromosomes), model and readout frozen: the score on the held-out "
                 "chromosomes is of a description fitted to the tissue's measurements, not of a prediction "
                 "without them. The nearest-tissue baseline was chosen on the same measurements",
            tissues={cases[c]["tissue"]: scores[cases[c]["tissue"]] for c in active if cases[c]["fitted"]})},
        training_tissues_on_the_held_out_chromosomes=dict(
            note="context: the same model and readout on the tissues the readout was fitted on (the mean "
                 "subtracted includes the tissue itself)",
            signal={tissue_key(srows[c]): num(ctx_r[q, 0]) for q, c in enumerate(train_ch)},
            tissue_specific={tissue_key(srows[c]): num(ctx_r[q, 1]) for q, c in enumerate(train_ch)},
            mean_signal=num(np.nanmean(ctx_r[:, 0])), mean_tissue_specific=num(np.nanmean(ctx_r[:, 1]))),
        tissues={cases[c]["tissue"]: cases[c] for c in held_ch})
    fill_output(out, result)
    if read_final:
        finish_final_read(lock, run_name, out)

    fmt = lambda v: "   n/a" if v is None else f"{v:+.3f}"                           # noqa: E731
    print(f"\nheld-out chromosomes {', '.join(spec['held_out'])}: {nw} windows; Pearson, higher is better"
          + ("" if not diagnostic else f"   ** A DIAGNOSTIC, not readable as test 2: {'; '.join(diagnostic)} **"))
    print(f"training tissues for context: signal {np.nanmean(ctx_r[:, 0]):.3f}, tissue-specific "
          f"{np.nanmean(ctx_r[:, 1]):.3f} (mean of {n_tr})")
    for section, fitted in ((NO_FIT, False), (FIT, True)):
        members = [c for c in active if cases[c]["fitted"] == fitted]
        print(f"\n=== {section} ===" + ("" if members else "\n  (no tissue of this reading)"))
        for c in members:
            key = cases[c]["tissue"]
            print(f"\n{key} ({cases[c]['set']}; {'vector fitted on the tenth' if cases[c]['fitted'] else 'nothing fitted'}"
                  f"; nearest training tissue: {cases[c]['nearest_training_tissue']})")
            print(f"  {'':44s} {'signal':>24s} {'tissue-specific':>24s}")
            for ent in ENT:
                cells_ = []
                for kind in KIND[:2]:
                    r_ = scores[key][kind][ent]
                    lo_, hi_ = r_["interval_95"]
                    cells_.append(f"{fmt(r_['pearson'])} [{fmt(lo_)}, {fmt(hi_)}]")
                print(f"  {ent:44s} {cells_[0]:>24s} {cells_[1]:>24s}")
            for ent in ENT[1:]:
                d = scores[key][KIND[1]][ent]["model_minus_this"]
                print(f"  tissue-specific, model minus {ent}: {fmt(d['difference'])} "
                      f"[{fmt(d['interval_95'][0])}, {fmt(d['interval_95'][1])}]")
    print(f"\n{out}", flush=True)


if __name__ == "__main__":
    app()
