"""The liver tracks of a species whose source was left out of training whole, asked from a described-tracks run
by their descriptions (``kron_dna.jtrack.DescribedInput``, DECISIONS D48). The sibling of
``described_tracks_unseen_tissue_test.py``, whose functions it imports.

    python scripts/kron_dna/described_tracks_unseen_species_test.py OUT.json --run RUN_DIR --checkpoint CKPT \
        --full-sources FULL_LIST.json --species-source liver_mdom --species-source liver_fcat \
        [--species-vector unknown|mean-of-trained|own-untrained] [--readout per-predictor|pooled] [--check-only]

**Status of every reading of this script: "choice"** (read to choose between designs). There is no lock in this
first version: a final reading, on other species than the ones designs were chosen on, needs one (as the tissue
test's ``--lock``), and this script does not give it.

**What the run has, and what that makes of the question.** The trainer gives every source its own predictor and
its own track encoder on the shared DNA encoder (``jepa_tracks.py``: "one predictor per genome"); only the
descriptions' first layer (``DescribedInput``) is shared. A species whose source was left out therefore has **no
predictor**, and the track states of two sources live in two spaces (nothing in the loss ties them). So the
unseen species' DNA is read through the predictors of the trained liver species, one at a time, and each
predictor's states are mapped to signal by that predictor's own readout:

1. **The record.** The run's last ``record:`` line gives the sources, the label table, the window, the cell.
   ``--species-source NAME`` is built from ``--full-sources`` (the list that still has it) with the trainer's own
   ``jepa_tracks.Source``: its genome, its store ``--target-store`` and its split file.
2. **A species left out whole**, checked before any model is loaded (``--check-only`` stops after it, on a CPU):
   the source is not among the run's sources, its genome is the genome of none of them, and no track training
   could draw has its species key (:func:`species_left_out`).
3. **The descriptions of its tracks.** A run with learned labels has no trained species vector for it: the
   species field reads ``--species-vector`` (default ``unknown``: index 0, the *unknown-species vector*; it was
   never trained either, since every trained track has a species), the other fields their trained vectors. A run
   with text vectors reads each track's vector from the run's recorded file, checked as the tissue test checks
   it; with ``text_alone`` nothing else enters.
4. **The trained liver species** (the donors): the run's sources that match ``--donor-pattern`` and have the
   store. A track of the unseen species is matched to a donor's track of the same assay and target.
5. **The readouts**, fitted on trained species alone: per donor and target, one ridge from the donor predictor's
   state (asked with the donor's own description of that track, on the donor's own genome) to the donor's
   measured log1p signal, on a seeded tenth of the non-overlapping windows of the donor's training part; the
   strength is chosen on every fifth of them, then the ridge is refitted on the whole tenth and frozen.
   ``--readout pooled`` takes one ridge per target over all donors' rows instead (what was first asked for; the
   donors' states are in different spaces, and the development scores of both are always recorded).
6. **The windows of the unseen genome**: every non-overlapping window. A seeded tenth of those wholly inside the
   split file's training part is kept apart for choosing the best single trained species; everything else is
   scored (the rest of the training part, the split's held-out part, and windows that hold both, each also given
   by itself).
7. **What is scored**, Pearson of predicted and measured log1p signal over all bins pooled, per track:
   the *model* (the unseen species' description through every donor predictor, predictions averaged) against
   (a) the same predictors asked with *their own* species' description, averaged, and the best single one of
   them, chosen on the tenth, beside the model through that one predictor; (b) every predictor asked with *another*
   trained species' description; and, for a run with text vectors beside lookup vectors, the unseen track's
   description with another species' text vector swapped in (with ``text_alone`` that is (b)). Intervals: the
   scored windows resampled.

**A run with one track model for all described sources** (``jepa_tracks.py train --shared-track-model``; its
record says ``shared_track_model: true``). There the unseen species is asked of THE predictor, the one every
described source was trained through, and no donor predictor stands in for it. The model is that predictor asked
with the unseen species' description. Beside it: the same predictor asked with each trained liver species' own
description of its track of the same kind (averaged, and the best single one, chosen on the tenth), and, for a run
with text vectors beside lookup vectors, the unseen track's description with another species' text vector swapped
in (:data:`ENT_SHARED`; the two entries that compare predictors have no meaning and are left out). The states of
all sources are in one space, so one ridge per target pooled over the trained liver species is the default
readout (``--readout pooled``); ``--readout per-predictor`` there means one ridge per trained species and
target, on the same predictor, each applied to the predictions made with that species in the average.

Nothing is fitted on the unseen species' measurements; the only choice that reads them is the best single
species, on the tenth. The output keeps the tissue test's two headings all the same. No output file is
overwritten. ``--max-fit-windows`` / ``--max-test-windows`` cap the windows for a trial and are recorded.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import typer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import described_tracks_unseen_tissue_test as T  # noqa: E402  (the reviewed sibling: record, vectors, ridge, sums)
import jepa_tracks as JT  # noqa: E402  (the trainer: Source, autocast_of)

from kron_dna import genome as G  # noqa: E402
from kron_dna import jtrack as J  # noqa: E402

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
ALPHAS = T.ALPHAS
STATUS = ("choice: read to choose between designs. A final reading, on other species than the ones designs were "
          "chosen on, needs a lock (as the unseen-tissue test's), which this script does not have")
FIT = "fitting on unseen-species measurements"
PARTS = ("training part", "held-out part", "both parts")
# the scored predictions of one track, in the order of :func:`entry_predictions`
ENT = ["model: the unseen species' own description, through every trained liver species' predictor, averaged",
       "the same predictors asked with their own species' description, averaged",
       "the best single trained species (its predictor, its own description), chosen on the tenth",
       "model through that best single species' predictor alone",
       "every predictor asked with another trained species' description, averaged",
       "the unseen track's description with another species' text vector swapped in, averaged"]
# the differences that are reported with intervals: (entry, the entry it is compared with)
DIFFS = [(0, 1), (3, 2), (0, 4), (0, 5)]
# a run with one track model for all described sources: the same places, read through THE shared predictor.
# Entries 3 and 4 compare predictors, and there is one: they are not made
ENT_SHARED = ["model: the shared predictor asked with the unseen species' own description",
              "the shared predictor asked with each trained liver species' description, averaged",
              "the shared predictor asked with the best single trained species' description, chosen on the tenth",
              "(not made with a shared predictor: the model through one species' predictor)",
              "(not made with a shared predictor: every predictor asked with another species' description)",
              "the shared predictor asked with the unseen track's description, another species' text vector "
              "swapped in, averaged"]
DIFFS_SHARED = [(0, 1), (0, 2), (0, 5)]
NOT_SHARED = (3, 4)


# ------------------------------------------------------------------------------------------- pure helpers

def split_part(codes: np.ndarray) -> str:
    """Where a window lies in a source's split file, from the codes the trainer reads of it (every 1,024th base,
    ``jepa_tracks.Source._fits``): all 1 is the training part, none 1 the held-out part, else both."""
    c = np.asarray(codes)
    if bool((c == 1).all()):
        return PARTS[0]
    return PARTS[1] if bool((c != 1).all()) else PARTS[2]


def kind_of(row: dict) -> tuple[str, str]:
    """What a track measures, for matching it across species: its assay and its target."""
    return str(row.get("assay") or ""), str(row.get("target") or "")


def same_kind_channels(unseen_rows: list, donor_rows: list, eligible) -> list[int]:
    """Per row of ``unseen_rows``: the channel of the donor's store (``donor_rows``, in channel order) that
    measures the same thing, assay and target equal, and that training could draw (``eligible``, per channel);
    -1 when the donor has none. Two such channels in one donor are an error."""
    out = []
    for u in unseen_rows:
        kind = kind_of(u)
        hit = [c for c, r in enumerate(donor_rows) if kind_of(r) == kind and bool(eligible[c])]
        if len(hit) > 1:
            raise ValueError(f"two drawable channels of one store are {kind}: {hit}")
        out.append(hit[0] if hit else -1)
    return out


def species_left_out(name: str, genome: str, sources: list, every: list) -> list[str]:
    """Was the species left out whole? ``sources``: the run's recorded sources (``name``, ``genome``); ``every``:
    ``(source, store, label row, drawable)`` of the label table, drawable meaning the row's source is one of the
    run's and the row is neither masked nor ``do_not_use``. Returns what speaks against it, in words: the source
    is among the run's, its genome is another source's, or a drawable track has its species key (the genome:
    ``kron_dna.jtrack.description_of``)."""
    out = []
    if any(s["name"] == name for s in sources):
        out.append(f"the source {name} is among the run's sources")
    same = [s["name"] for s in sources if s.get("genome") == genome and s["name"] != name]
    if same:
        out.append(f"the genome {genome} is the genome of the run's sources {same}")
    drawn = [(src, store, r.get("track")) for src, store, r, ok in every
             if ok and J.description_of(r)["species"] == genome]
    if drawn:
        out.append(f"{len(drawn)} tracks training could draw have the species key {genome} (the first: "
                   f"{drawn[0][0]}/{drawn[0][1]}/{drawn[0][2]})")
    return out


def pearson_from_moments(m: "T.Moments", w: torch.Tensor, b: float) -> float:
    """Pearson of ``x @ w + b`` and ``y`` over the rows whose sums ``m`` holds (:class:`Moments` of the tissue
    test), without the rows: the five sums of :func:`five` follow from the moments."""
    w = w.double()
    n, sx = float(m.n), float(m.sx @ w)
    sums = np.array([sx + n * b, m.sy, float(w @ m.sxx @ w) + 2.0 * b * sx + n * b * b, m.syy,
                     float(m.sxy @ w) + b * m.sy])
    return float(T.pearson_of(sums, n))


def entry_predictions(p: torch.Tensor, has: torch.Tensor, best: torch.Tensor, swap: bool) -> torch.Tensor:
    """The scored predictions of :data:`ENT`, ``[tracks, entries, bins]``, from everything the predictors said.

    ``p`` ``[S, A, K, bins]``: predictor ``s`` (of donor ``s``) asked description ``a`` for track ``k`` of the
    unseen species, read by that predictor's readout. Description 0 is the unseen species' own, ``1 + t`` donor
    ``t``'s own description of its track of the same kind, and with ``swap`` ``1 + S + t`` the unseen track's
    description with donor ``t``'s text vector in place of its own. ``has`` ``[S, K]``: donor ``s`` has a track of
    kind ``k`` (nothing of a donor without it is read). ``best`` ``[K]``: the donor chosen for each track.
    An entry that cannot be made (one donor only: no other species; no ``swap``) is NaN."""
    n_s, _, n_k, bins = p.shape
    out = torch.full((n_k, len(ENT), bins), float("nan"), dtype=p.dtype, device=p.device)
    for k in range(n_k):
        ds = torch.nonzero(has[:, k]).reshape(-1)
        if not len(ds):
            continue
        b = int(best[k])
        own = p[ds, 1 + ds, k]                                            # [donors, bins]
        out[k, 0] = p[ds, 0, k].mean(0)
        out[k, 1] = own.mean(0)
        out[k, 2] = p[b, 1 + b, k]
        out[k, 3] = p[b, 0, k]
        if len(ds) > 1:
            every = p[ds][:, 1 + ds, k]                                   # [donors, donors, bins]
            out[k, 4] = (every.sum((0, 1)) - own.sum(0)) / (len(ds) * (len(ds) - 1))
        if swap:
            out[k, 5] = p[ds][:, 1 + n_s + ds, k].mean((0, 1))
    return out


def claim(out: Path, content: dict) -> None:
    """Creates ``out`` with ``content``; fails when it exists. Nothing is overwritten."""
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(out, "x") as f:
            json.dump(content, f, indent=1)
    except FileExistsError:
        raise typer.BadParameter(f"{out} exists: no output is overwritten, give another name")


def run_drawable(rows_of: dict, rec_sources: list) -> list:
    """``(source, store, row, drawable)`` of every label row, by the label table alone: drawable when the row's
    source is one of the run's and the row is neither masked nor ``do_not_use``."""
    names = {s["name"] for s in rec_sources}
    return [(src, store, r, src in names and not J.is_masked(r) and not J.is_unusable(r))
            for (src, store), rows in rows_of.items() for r in rows]


# -------------------------------------------------------------------------------------------------- the test

@app.command()
def main(out: Path,
         run: Path = typer.Option(..., help="the run's folder (manifest.txt with its record)"),
         checkpoint: Path = typer.Option(None, help="the checkpoint to read (not needed with --check-only)"),
         full_sources: Path = typer.Option(..., help="the source list that still has the left-out species (a JSON "
                                                     "list as --sources of the trainer)"),
         species_source: list[str] = typer.Option(..., help="a source of --full-sources that the run left out "
                                                            "whole; repeat for more (each is read by itself)"),
         target_store: str = typer.Option("liver", help="the store of the species' source, and of the trained "
                                                        "species' sources, whose tracks are read (the name "
                                                        "before the colon)"),
         donor_pattern: str = typer.Option("^liver_", help="the run's sources that are the trained species: a "
                                                           "pattern searched in the source's name"),
         species_vector: str = typer.Option("unknown", help="a run with lookup vectors: what the species field of "
                                                            "the unseen tracks reads. unknown (index 0, never "
                                                            "trained) | mean-of-trained (the mean of the species "
                                                            "vectors a drawable track has) | own-untrained (the "
                                                            "vector the vocabulary holds for the species, never "
                                                            "drawn)"),
         readout: str = typer.Option(None, help="per-predictor (one ridge per trained species' "
                                                "predictor and target) | pooled (one ridge per target "
                                                "over all trained species' rows). Default: per-predictor for a "
                                                "run with one predictor per source, pooled for a run with a "
                                                "shared track model (its record says shared_track_model)"),
         unclean_diagnostic: bool = typer.Option(False, help="go on when the species was not left out whole; the "
                                                             "result says it is not a reading of this test"),
         check_only: bool = typer.Option(False, help="stop after the record, the left-out check and the "
                                                     "descriptions (CPU, no checkpoint)"),
         labels: Path = typer.Option(None, help="the label table, when not the record's"),
         share: float = typer.Option(0.1, help="the share of a genome's training-part windows kept for fitting "
                                               "(trained species) and for choosing (the unseen one): the tenth"),
         score_bin: int = typer.Option(128, help="bases per scored bin"),
         ask_chunk: int = typer.Option(32, help="descriptions a predictor is asked at once"),
         max_fit_windows: int = typer.Option(0, help="a cap on each tenth, for a trial only (recorded)"),
         max_test_windows: int = typer.Option(0, help="a cap on the scored windows of each unseen species, for a "
                                                      "trial only (recorded)"),
         device: str = typer.Option("cuda", help="cuda; cpu is for the script's own test on a toy model"),
         draws: int = 1000, seed: int = 0) -> None:
    t_start = time.time()
    if out.exists():
        raise typer.BadParameter(f"{out} exists: no output is overwritten, give another name")
    if species_vector not in ("unknown", "mean-of-trained", "own-untrained"):
        raise typer.BadParameter("--species-vector is unknown, mean-of-trained or own-untrained")
    if readout not in (None, "per-predictor", "pooled"):
        raise typer.BadParameter("--readout is per-predictor or pooled")
    if len(set(species_source)) != len(species_source):
        raise typer.BadParameter("--species-source: a name is given twice")
    rec = T.read_record(run)
    if not rec.get("described"):
        raise typer.BadParameter(f"{run}: the run has no described tracks")
    # one track model for all described sources (the trainer's --shared-track-model): THE predictor is asked
    shared = bool(rec.get("shared_track_model"))
    readout = readout or ("pooled" if shared else "per-predictor")
    ents, diffs_of = (ENT_SHARED, DIFFS_SHARED) if shared else (ENT, DIFFS)
    window, cell, finest = int(rec["window"]), int(rec["cell"]), int(rec["finest"])
    if score_bin % cell or window % score_bin:
        raise typer.BadParameter(f"--score-bin must be a multiple of the {cell}-base cell that divides the window")
    label_file = Path(labels or rec["described"]["describe_tracks"])
    fields = list(rec["described"]["describe_fields"])
    key_map_file = rec["described"].get("tissue_key_map")
    rows_of = J.read_track_labels(label_file, J.read_tissue_key_map(key_map_file) if key_map_file else None)
    vocab = J.TrackVocab.build((r for rows in rows_of.values() for r in rows), fields)
    text_rec = rec["described"].get("description_vectors") or None
    text_only = bool(text_rec and text_rec.get("only"))
    text_alone = bool(text_rec and text_rec.get("alone"))
    vectors_file = Path(text_rec["file"]) if text_rec else None
    full = {s["name"]: s for s in json.load(open(full_sources))}
    lost = [n for n in species_source if n not in full]
    if lost:
        raise typer.BadParameter(f"{full_sources}: no source {lost}")
    every = run_drawable(rows_of, rec["sources"])
    trained: dict = {f: {} for f in fields}                    # field -> key -> drawable tracks that have it
    for _, _, r, ok in every:
        if ok:
            d = J.description_of(r)
            for f in fields:
                trained[f][d[f]] = trained[f].get(d[f], 0) + 1
    print(f"run {run.name}, code {rec['code']}; {len(rec['sources'])} sources; fields {fields}; "
          + (f"text vectors {vectors_file.name}" + (", alone (no lookup vector)" if text_alone else
                                                   ", in place of the tissue's lookup vector" if text_only else
                                                   ", beside the lookup vectors") if text_rec else "learned labels only"),
          flush=True)
    print(f"status of this reading: {STATUS}", flush=True)

    # the trained liver species: the run's own sources, opened as the trainer opens them
    pattern = re.compile(donor_pattern)
    donors: dict = {}
    for spec in rec["sources"]:
        if not pattern.search(spec["name"]) or spec["name"] in species_source:
            continue
        if (spec["name"], target_store) not in rows_of or not any(
                str(st).split(":", 1)[0] == target_store for st in spec["stores"]):
            continue
        if not spec.get("split"):
            raise typer.BadParameter(f"{spec['name']}: this test reads sources split by a per-base file")
        if shared and spec["name"] not in rec.get("shared_sources", []):
            raise typer.BadParameter(f"{spec['name']}: the run's track model is shared, and this source is not "
                                     "among the record's shared_sources (its tracks had no descriptions)")
        src = JT.Source(spec, finest, window, cell)
        tr = J.described_tracks(spec["name"], src.table, rows_of, vocab)
        si = src.table.names.index(target_store)
        donors[spec["name"]] = dict(spec=spec, src=src, tracks=tr, store=src.table.stores[si],
                                    t0=int(sum(src.table.channels[:si])), rows=rows_of[(spec["name"], target_store)])
    if len(donors) < 2:
        raise typer.BadParameter(f"{len(donors)} sources of the run match {donor_pattern!r} and have a store "
                                 f"{target_store!r} with label rows: two or more are needed")
    names = list(donors)

    # the vectors file of a text run: the run's own, checked against the record
    vectors_check, centre = None, None
    if text_rec:
        try:
            vectors_check, centre = T.check_vectors(text_rec, vectors_file, rec, rows_of, swap=False)
        except typer.BadParameter as e:
            raise typer.BadParameter(str(e).split(". --vectors-swap-diagnostic")[0])
        print(f"description vectors {vectors_file.name}: the record's file, sidecar and training statistics; md5 "
              f"{vectors_check['md5']} ("
              + ("the training record stores no digest of the file, and this script keeps none: the vectors of the "
                 "unseen species' tracks are tied to training by the sidecar and the file's time alone"
                 if vectors_check["not_verifiable"] else "the record stores it, and they agree") + ")",
              flush=True)
        keys_in_file = set(J.read_description_vectors(vectors_file)[0])

    # each unseen species: its source built from the full list, the left-out check, its descriptions
    species: dict = {}
    problems: list = []
    for name in species_source:
        spec = full[name]
        if not spec.get("split"):
            raise typer.BadParameter(f"{name}: this test reads a source split by a per-base file")
        genome = spec["genome"]
        if (name, target_store) not in rows_of:
            raise typer.BadParameter(f"{label_file}: no rows of {name}/{target_store}: the descriptions of its "
                                     "tracks cannot be built")
        src = JT.Source(spec, finest, window, cell)
        if target_store not in src.table.names:
            raise typer.BadParameter(f"{name}: no store {target_store!r}")
        tr = J.described_tracks(name, src.table, rows_of, vocab)        # checks the rows against the store's ids
        si = src.table.names.index(target_store)
        store, t0, rows = src.table.stores[si], int(sum(src.table.channels[:si])), rows_of[(name, target_store)]
        if getattr(store, "kind", "") != "tracks_binned" or score_bin % int(store.bin):
            raise typer.BadParameter(f"{name}/{target_store}: a pre-binned store whose bin divides --score-bin is needed")
        why = species_left_out(name, genome, rec["sources"], every)
        problems += [f"{name}: {w}" for w in why]
        chans = [c for c, r in enumerate(rows) if not J.is_unusable(r)]
        urows = [rows[c] for c in chans]
        match = {}
        for d_ in names:
            el = donors[d_]["tracks"].eligible[donors[d_]["t0"]:donors[d_]["t0"] + len(donors[d_]["rows"])]
            match[d_] = same_kind_channels(urows, donors[d_]["rows"], el)
        desc = []
        for j, r in enumerate(urows):
            d = J.description_of(r)
            per_field = {}
            for f in fields:
                n_tr = trained[f].get(d[f], 0)
                if text_alone or (text_only and f == "tissue"):
                    per_field[f] = f"{d[f]}: no lookup vector is read (the text vector stands for it)"
                elif f == "species":
                    per_field[f] = f"{d[f]}: TRAINED on {n_tr} drawable tracks" if n_tr else (
                        f"{d[f]}: no trained vector (0 drawable tracks; in the vocabulary: {d[f] in vocab.at[f]}); "
                        f"read as --species-vector {species_vector}"
                        + (" (the unknown-species vector, index 0)" if species_vector == "unknown" else ""))
                else:
                    per_field[f] = f"{d[f]}: trained vector ({n_tr} drawable tracks)"
                    if not n_tr:
                        raise typer.BadParameter(f"{name}/{r.get('track')}: its {f} {d[f]!r} has no trained vector; "
                                                 "only the species may be unknown in this test")
            have = None
            if text_rec:
                have = J.track_key(r) in keys_in_file
                if not have:
                    raise typer.BadParameter(f"{vectors_file}: no vector for {J.track_key(r)}")
            n_d = sum(match[d_][j] >= 0 for d_ in names)
            if n_d < 2:
                raise typer.BadParameter(f"{name}/{r.get('track')}: {n_d} trained species have a drawable track "
                                         f"of {r.get('assay')} {r.get('target')}")
            desc.append(dict(track=r.get("track"), channel=chans[j], assay=r.get("assay"), target=r.get("target"),
                             primary=not str(r.get("target") or "").endswith("-multi"), fields=per_field,
                             text_vector=None if have is None else f"{J.track_key(r)}: in the run's file",
                             trained_species_with_this_kind=[d_ for d_ in names if match[d_][j] >= 0]))
        all_w = T.tiles(src.train, window, src.grid)
        part = np.asarray([PARTS.index(split_part(src.split[at:at + window:1024])) for _, at in all_w])
        side = Path(spec["split"]).with_suffix(".json")
        marks = json.loads(side.read_text()).get("codes") if side.exists() else None
        species[name] = dict(spec=spec, src=src, tracks=tr, store=store, t0=t0, rows=urows, chans=chans,
                             match=match, desc=desc, all_w=all_w, part=part, why=why, marks=marks)
        print(f"{name} ({genome}): " + ("left out whole: not a source of the run, its genome no other source's, no "
                                       "drawable track with its species key" if not why else
                                       "NOT LEFT OUT WHOLE: " + "; ".join(why)), flush=True)
        print(f"  split file {spec['split']} marks {marks or 'codes (no split.json beside it)'}: "
              + ", ".join(f"{PARTS[q]} {int((part == q).sum())}" for q in range(3))
              + f" of the {len(all_w)} non-overlapping windows of {window} bases", flush=True)
        for d in desc:
            print(f"  {d['track']} ({d['assay']} {d['target']}{'' if d['primary'] else ', a multi version'}): "
                  + "; ".join(f"{f} {v}" for f, v in d["fields"].items())
                  + (f"; text vector {d['text_vector']}" if d["text_vector"] else "")
                  + f"; {len(d['trained_species_with_this_kind'])} trained species have this kind", flush=True)
    print(f"trained liver species ({len(names)}): {', '.join(names)}", flush=True)
    notes = ["every source has its own predictor and its own track encoder: the unseen species has no predictor, "
             "and its DNA is read through each trained liver species' predictor, whose own species was the same in "
             "every question it was trained on"]
    if shared:
        notes = ["the run has one track encoder and one predictor for all its described sources "
                 f"({len(rec.get('shared_sources', []))}): the unseen species' DNA is read through that predictor, "
                 "asked with the unseen species' description; in training the species varied from question to "
                 "question"]
    if not text_alone and "species" in fields:
        notes.append("the unknown-species vector (index 0) was never trained: every trained track has a species. "
                     "Neither was the vector the vocabulary holds for a left-out species (the label table keeps "
                     "its rows). Both are as initialised, less the weight decay")
    if not text_rec and "target" not in fields:
        notes.append("target is not among the run's fields, so the tracks of one liver source all have one and the "
                     "same description: a predictor is asked the same for H3K27ac and H3K4me3, and only the "
                     "readouts, one per target, tell them apart")
    for note in notes:
        print(f"note: {note}", flush=True)
    related = "species related to a left-out one (another marsupial, another carnivore) may be among them: not checked"

    result = dict(
        test="the liver tracks of a species left out of training whole, asked by their descriptions",
        status=STATUS, run=str(run), run_code=rec["code"], checkpoint=str(checkpoint) if checkpoint else None,
        script_code=subprocess.run(["git", "-C", str(Path(__file__).parent), "describe", "--always", "--dirty"],
                                   capture_output=True, text=True).stdout.strip(),
        label_table=str(label_file), full_sources=str(full_sources), target_store=target_store,
        description_vectors=dict(text_rec, check=vectors_check) if text_rec else None,
        left_out_whole=dict(clean=not problems, problems=problems,
                            checked="the source is not among the run's sources; its genome is no other source's; "
                                    "no track training could draw (a row of one of the run's sources, not masked, "
                                    "not do_not_use) has its species key",
                            not_checked=related),
        diagnostic=["a species was not left out whole"] if problems else None,
        trained_species=names, donor_pattern=donor_pattern, species_vector=species_vector, notes=notes,
        species={n: dict(genome=s_["spec"]["genome"], stores=s_["spec"]["stores"], split=s_["spec"]["split"],
                         split_marks=s_["marks"], left_out_problems=s_["why"], tracks=s_["desc"],
                         windows=dict(all=len(s_["all_w"]),
                                      **{PARTS[q]: int((s_["part"] == q).sum()) for q in range(3)}))
                 for n, s_ in species.items()})
    if check_only or (problems and not unclean_diagnostic):
        result["stopped"] = "check only" if check_only else "a species was not left out whole"
        claim(out, result)
        if problems and not check_only:
            print(f"stopped: {'; '.join(problems)}. {out} holds the list. --unclean-diagnostic goes on and marks "
                  "the result.", flush=True)
        print(f"\n{out}", flush=True)
        raise typer.Exit(2 if problems else 0)
    if checkpoint is None or not Path(checkpoint).exists():
        raise typer.BadParameter("--checkpoint is needed, an existing file")
    settings = dict(share=share, score_bin=score_bin, draws=draws, seed=seed, readout=readout,
                    species_vector=species_vector, max_fit_windows=max_fit_windows or None,
                    max_test_windows=max_test_windows or None)
    result["settings"] = settings
    result["trial"] = bool(max_fit_windows or max_test_windows)
    claim(out, dict(result, stopped="started and not finished: this call's claim on the file, replaced by the "
                                    "result when it ends"))

    # ------------------------------------------------------------------------------------------ the model
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.init()
    torch.manual_seed(seed)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "describe" not in ck or ck["describe"]["vocab"] != vocab.to_dict():
        raise typer.BadParameter(f"{checkpoint}: its vocabulary of descriptions is not the one {label_file} gives")
    step = int(ck["step"])
    for n in species:
        if n in ck["sources"] or any(k.startswith(n + ".") for k in ck["pred"]):
            raise typer.BadParameter(f"{checkpoint}: it has a predictor of {n}: the source was not left out")
    if bool(ck.get("shared_track_model")) != shared:
        raise typer.BadParameter(f"{checkpoint}: shared_track_model is {bool(ck.get('shared_track_model'))} and "
                                 f"the run's record says {shared}")
    if shared:
        if list(ck.get("shared_sources") or []) != list(rec.get("shared_sources") or []):
            raise typer.BadParameter(f"{checkpoint}: its shared_sources are not the record's")
        differ = J.shared_state_differs(ck["track"], ck["pred"], ck["shared_sources"])
        if differ:
            raise typer.BadParameter(f"{checkpoint} says its track model is shared, and the sources' weights "
                                     f"differ: {differ[:4]}")
    dna = G.KronGenome(G.KronGenomeConfig(**ck["dna_config"]))
    dna.load_state_dict(ck["dna"])
    first = J.described_from(ck["describe"])
    preds, d_z = {}, None
    for n in names:
        dn = donors[n]
        for a_, b_ in zip(("desc_index", "desc_sub", "desc_weight"), dn["tracks"].columns()):   # as a resume checks
            saved = ck["track"][f"{n}.{a_}"]
            if not torch.equal(saved, torch.as_tensor(b_).to(saved.dtype)):
                raise typer.BadParameter(f"{checkpoint}: {label_file} describes the tracks of {n} (or holds them "
                                         "out) otherwise than at the checkpoint")
        jt = J.JTrackConfig(**ck["sources"][n])
        pr = J.Predictor(jt)
        pr.load_state_dict({k[len(n) + 1:]: v for k, v in ck["pred"].items() if k.startswith(n + ".")})
        if not pr.asks:
            raise typer.BadParameter(f"{checkpoint}: the predictor of {n} is not asked for described tracks")
        if d_z not in (None, int(jt.d_z)):
            raise typer.BadParameter("the predictors' states differ in width")
        # a shared track model: one predictor object for all (the sources' copies were checked equal above)
        preds[n], d_z = (preds[names[0]] if shared and preds else pr.to(dev).eval()), int(jt.d_z)
    del ck
    dna, first = dna.to(dev).eval(), first.to(dev).eval()
    for m in (dna, first, *preds.values()):
        for p_ in m.parameters():
            p_.requires_grad_(False)
    if bool(first.text_dim) != bool(text_rec) or first.text_only != (text_only or text_alone) \
            or bool(getattr(first, "text_alone", False)) != text_alone:
        raise typer.BadParameter(f"{checkpoint}: its description vectors are not the record's")
    if text_rec:
        vectors_check["largest_difference_of_the_centre_from_the_checkpoint_s"] = T.check_centre(first, centre)
    dtype, pre = rec["dtype"], rec["pred_reads"] == "pre"
    k_pool, bins = score_bin // cell, window // score_bin

    def dna_state(src, at: int) -> torch.Tensor:
        """The DNA states the predictors read, ``[1, cells, d_dna]`` float32, of the window at ``at`` of ``src``."""
        codes = torch.from_numpy(np.asarray(src.gen.bases[at:at + window]).astype(np.int64)).to(dev)
        with torch.no_grad(), JT.autocast_of(dtype):
            hp = J.dna_states(dna, codes[None], norm=False)
            return (hp if pre else dna.core_norm(hp)).float()

    def measured(store, at: int) -> tuple[torch.Tensor, np.ndarray]:
        """``(log1p signal [bins, store channels] float32, covered [channels])`` of the window at ``at``."""
        b = int(store.bin)
        y = np.asarray(T.XH.read_rows(store.log1p, at // b, at // b + window // b), dtype=np.float32)
        return torch.from_numpy(y.reshape(bins, score_bin // b, -1).mean(1)), store.covered(at, window)

    def states(pr, h: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        """Predicted track states ``[T, bins, d_z]`` of predictor ``pr``: ``h`` ``[1, cells, d_dna]`` asked ``ask``
        ``[T, desc_width]``, one described track each, pooled to the scored bin."""
        outs = []
        for a0 in range(0, ask.shape[0], ask_chunk):
            a = ask[a0:a0 + ask_chunk]
            hh = h.expand(a.shape[0], -1, -1)
            if pr.kind == "kronlstm":                        # its blocks run in the run's precision
                with JT.autocast_of(dtype):
                    outs.append(T.pooled(pr(hh, a).float(), k_pool))
            else:
                outs.append(T.pooled(pr(hh, a), k_pool))
        return torch.cat(outs)

    def text_of(rows: list) -> torch.Tensor | None:
        return T.tissue_vectors_from_file(vectors_file, rows, first) if text_rec else None

    # each donor's own question for each of its tracks of the store (one track asked alone: DescribedInput.asked)
    ask_own = {}
    with torch.no_grad():
        for n in names:
            dn = donors[n]
            idx = torch.as_tensor(dn["tracks"].index[dn["t0"]:dn["t0"] + len(dn["rows"])], device=dev)
            tv = text_of(dn["rows"])
            a1 = T.asked_for(first, idx, text=tv)
            a2 = first.asked(idx[:, None, :], torch.ones(len(idx), 1, device=dev),
                             None if tv is None else torch.arange(1, len(idx) + 1, device=dev)[:, None])
            if not torch.allclose(a1, a2, atol=1e-5):
                raise RuntimeError("asked_for differs from DescribedInput.asked for one track")
            ask_own[n], dn["text"], dn["index"] = a1, tv, idx

    # ------------------------------------------------------- the readouts, on the trained species' own genomes
    kinds = sorted({kind_of(r) for s_ in species.values() for r in s_["rows"]})
    mom: dict = {}                                               # (donor, kind) -> [fitting part, development part]
    fit_rec: dict = {}
    for n in names:
        dn = donors[n]
        src, store = dn["src"], dn["store"]
        ch = {kd: c for c, r in enumerate(dn["rows"]) if (kd := kind_of(r)) in kinds
              and dn["tracks"].eligible[dn["t0"] + c]}
        if len(ch) != len({c for c in ch.values()}):
            raise RuntimeError(f"{n}: two kinds in one channel")
        use = sorted(ch.values())
        tiles_ = [w for w in T.tiles(src.train, window, src.grid) if src._fits(w[1], True)]
        rng = np.random.default_rng(seed)
        n_tenth = int(round(len(tiles_) * share))
        fit_w = [tiles_[i] for i in sorted(rng.permutation(len(tiles_))[:n_tenth].tolist())]
        if max_fit_windows:
            fit_w = fit_w[:max_fit_windows]
        for kd in ch:
            mom[(n, kd)] = [T.Moments(d_z, dev), T.Moments(d_z, dev)]
        used, skipped, tick = 0, 0, time.time()
        for i, (_, at) in enumerate(fit_w):
            y, cov = measured(store, at)
            if not cov[use].all():
                skipped += 1
                continue
            with torch.no_grad():
                z = states(preds[n], dna_state(src, at), ask_own[n][use])          # [tracks, bins, d_z]
            p_ = int(used % 5 == 0)
            for kd, c in ch.items():
                mom[(n, kd)][p_].add(z[use.index(c)], y[:, c].to(dev))
            used += 1
            if i == 9 or (i + 1) % 200 == 0:
                print(f"  {n}: window {i + 1} of {len(fit_w)} of its tenth, "
                      f"{(time.time() - tick) / (i + 1):.2f} s a window", flush=True)
        if used < 6:                                             # two windows in the development part
            raise RuntimeError(f"{n}: {used} covered windows in its tenth")
        fit_rec[n] = dict(windows_of_the_training_part=len(tiles_), drawn=len(fit_w), used=used,
                          not_covered_and_skipped=skipped, development_part=int(-(-used // 5)))

    def chosen(ms: list) -> tuple:
        """``(w, b, alpha, its development Pearson)`` of one ridge: the strength by the development part's
        Pearson, then refitted on both parts."""
        dev_r = [pearson_from_moments(ms[1], *ms[0].ridge(a)) for a in ALPHAS]
        best = int(np.nanargmax(dev_r))
        w, b = ms[0].plus(ms[1]).ridge(ALPHAS[best])
        return w, b, ALPHAS[best], dev_r[best]

    read_w: dict = {}                                            # (donor, kind) -> (w, b) of the readout in use
    readout_rec: dict = {}
    for kd in kinds:
        have = [n for n in names if (n, kd) in mom]
        both = [mom[(have[0], kd)][q] for q in (0, 1)]
        for n in have[1:]:
            both = [both[q].plus(mom[(n, kd)][q]) for q in (0, 1)]
        wp, bp, ap, rp = chosen(both)
        entry = dict(pooled=dict(alpha=ap, development_pearson=T.num(rp), rows=int(both[0].n + both[1].n),
                                 development_pearson_by_species={
                                     n: T.num(pearson_from_moments(mom[(n, kd)][1], *both[0].ridge(ap)))
                                     for n in have}),
                     per_predictor={})
        for n in have:
            w, b, a, r = chosen(mom[(n, kd)])
            entry["per_predictor"][n] = dict(alpha=a, development_pearson=T.num(r),
                                             rows=int(mom[(n, kd)][0].n + mom[(n, kd)][1].n))
            read_w[(n, kd)] = (w, b) if readout == "per-predictor" else (wp, bp)
        readout_rec[" ".join(kd)] = entry
        mean_ = lambda v: float(np.nanmean([np.nan if x is None else x for x in v]))     # noqa: E731
        own_r = mean_(e["development_pearson"] for e in entry["per_predictor"].values())
        pool_r = mean_(entry["pooled"]["development_pearson_by_species"].values())
        per_ = "a ridge per trained species" if shared else "each predictor's own ridge"
        print(f"readout of {' '.join(kd)}: {len(have)} trained species; development Pearson, mean over species: "
              f"{own_r:.4f} with {per_}, {pool_r:.4f} with one ridge pooled "
              f"over the species (in use: {readout})", flush=True)
    del mom

    # ------------------------------------------------------------------------------ the unseen species' genome
    n_s = len(names)
    swap = bool(text_rec) and not text_alone                     # with text alone the swap is the other species'
    n_a = 1 + n_s * (2 if swap else 1)                           # description itself
    si_ = fields.index("species") if "species" in fields else None
    fmt = lambda v: "   n/a" if v is None else f"{v:+.3f}"                           # noqa: E731
    result["species_results"] = {}
    for name, sp in species.items():
        src, store, urows, chans = sp["src"], sp["store"], sp["rows"], sp["chans"]
        n_k = len(urows)
        kd_of = [kind_of(r) for r in urows]
        has = torch.tensor([[sp["match"][n][k] >= 0 for k in range(n_k)] for n in names], device=dev)
        idx = torch.as_tensor(sp["tracks"].index[[sp["t0"] + c for c in chans]], device=dev)     # [K, fields]
        replace = None
        lookups = not text_alone and si_ is not None
        if lookups and species_vector == "unknown":
            idx[:, si_] = 0
        elif lookups and species_vector == "mean-of-trained":
            keys = [k for k, c in trained["species"].items() if c and k in first.vocab.at["species"]]
            mean = first.vectors("species")[[first.vocab.at["species"][k] for k in keys]].mean(0)
            replace = dict(species=mean[None].expand(n_k, -1))
        with torch.no_grad():
            asks = torch.zeros(n_a, n_k, first.width, device=dev)
            asks[0] = T.asked_for(first, idx, replace, text_of(urows))
            for t, n in enumerate(names):
                m = sp["match"][n]
                ok = [k for k in range(n_k) if m[k] >= 0]
                asks[1 + t, ok] = ask_own[n][[m[k] for k in ok]]
                if swap:                      # the unseen track's description, donor t's text vector in its place
                    asks[1 + n_s + t, ok] = T.asked_for(first, idx[ok], None if replace is None else
                                                        {f: v[ok] for f, v in replace.items()},
                                                        donors[n]["text"][[m[k] for k in ok]])
            w_all = torch.zeros(n_s, n_k, d_z, device=dev)
            b_all = torch.zeros(n_s, n_k, device=dev)
            for t, n in enumerate(names):
                for k in range(n_k):
                    if sp["match"][n][k] >= 0:
                        w_all[t, k], b_all[t, k] = read_w[(n, kd_of[k])][0], read_w[(n, kd_of[k])][1]

        def said(at: int) -> torch.Tensor:
            """``[S, A, K, bins]``: every predictor asked every description of every track, read by its readout."""
            h = dna_state(src, at)
            outs, z = [], None
            for t, n in enumerate(names):
                if z is None or not shared:          # a shared predictor says it once; the readouts may differ
                    z = states(preds[n], h, asks.reshape(n_a * n_k, -1)).reshape(n_a, n_k, bins, d_z)
                outs.append(torch.einsum("akbd,kd->akb", z, w_all[t]) + b_all[t][None, :, None])
            return torch.stack(outs)

        # the tenth, kept apart: a seeded share of the windows wholly in the split's training part
        rng = np.random.default_rng(seed)
        in_train = np.flatnonzero(sp["part"] == 0)
        tenth = np.sort(rng.permutation(in_train)[:int(round(len(in_train) * share))])
        rest = np.setdiff1d(np.arange(len(sp["all_w"])), tenth)
        if max_fit_windows:
            tenth = tenth[:max_fit_windows]
        if max_test_windows:
            rest = rest[:max_test_windows]
        own_sums = torch.zeros(n_s, n_k, 5, dtype=torch.float64, device=dev)
        n_choice, tick = 0, time.time()
        with torch.no_grad():
            for i, wi in enumerate(tenth):
                at = sp["all_w"][wi][1]
                y, cov = measured(store, at)
                if not cov[chans].all():
                    continue
                n_choice += 1
                p = said(at)
                y = y[:, chans].to(dev).T                                        # [K, bins]
                own_sums += torch.stack([T.five(p[t, 1 + t], y) for t in range(n_s)])
                if i == 9 or (i + 1) % 200 == 0:
                    print(f"  {name}: window {i + 1} of {len(tenth)} of the tenth, "
                          f"{(time.time() - tick) / (i + 1):.2f} s a window", flush=True)
        if n_choice < 2:
            raise RuntimeError(f"{name}: {n_choice} covered windows in the tenth")
        own_r = T.pearson_of(own_sums.cpu().numpy(), float(n_choice * bins))      # [S, K]
        own_r = np.where(has.cpu().numpy(), own_r, np.nan)
        best = torch.as_tensor(np.nanargmax(own_r, 0), device=dev)

        per = np.zeros((len(rest), n_k, len(ents), 5))
        grid = torch.zeros(n_s, n_a, n_k, 5, dtype=torch.float64, device=dev)
        ok_w = np.zeros(len(rest), dtype=bool)
        tick = time.time()
        with torch.no_grad():
            for i, wi in enumerate(rest):
                at = sp["all_w"][wi][1]
                y, cov = measured(store, at)
                if not cov[chans].all():
                    continue
                ok_w[i] = True
                p = said(at)
                y = y[:, chans].to(dev).T
                grid += T.five(p, y.expand_as(p))
                ep = entry_predictions(p, has, best, swap)
                if shared:
                    ep[:, NOT_SHARED] = float("nan")
                per[i] = T.five(ep, y[:, None].expand_as(ep)).cpu().numpy()
                if i == 9 or (i + 1) % 200 == 0:
                    print(f"  {name}: scored window {i + 1} of {len(rest)}, "
                          f"{(time.time() - tick) / (i + 1):.2f} s a window", flush=True)
        per, part = per[ok_w], sp["part"][rest][ok_w]
        nw = len(per)
        if nw < 2:
            raise RuntimeError(f"{name}: no scored window was covered")
        brng = np.random.default_rng(seed)
        pick = brng.integers(0, nw, (draws, nw))
        total = per.sum(0)                                                       # [K, ENT, 5]
        with np.errstate(invalid="ignore"):
            point = T.pearson_of(total, float(nw * bins))
            boot = np.stack([T.pearson_of(per[ix].sum(0), float(nw * bins)) for ix in pick])
            by_part = {PARTS[q]: (int((part == q).sum()), per[part == q].sum(0)) for q in range(3)}
            grid_r = T.pearson_of(grid.cpu().numpy(), float(nw * bins))          # [S, A, K]

        def interval(v: np.ndarray) -> list:
            v = v[np.isfinite(v)]
            return [T.num(np.percentile(v, 2.5)), T.num(np.percentile(v, 97.5))] if len(v) else [None, None]

        tracks_out = {}
        for k, r in enumerate(urows):
            rows_ = {}
            for e, ent_ in enumerate(ents):
                if not np.isfinite(point[k, e]):
                    continue
                rows_[ent_] = dict(pearson=T.num(point[k, e]), interval_95=interval(boot[:, k, e]),
                                  sums_p_t_pp_tt_pt=[float(v) for v in total[k, e]],
                                  by_part={pn: dict(windows=c_, pearson=T.num(T.pearson_of(s_[k, e], float(c_ * bins)))
                                                    if c_ > 1 else None) for pn, (c_, s_) in by_part.items()})
            diffs = {}
            for a_, b_ in diffs_of:
                if np.isfinite(point[k, a_]) and np.isfinite(point[k, b_]):
                    diffs[f"{ents[a_]} MINUS {ents[b_]}"] = dict(difference=T.num(point[k, a_] - point[k, b_]),
                                                               interval_95=interval(boot[:, k, a_] - boot[:, k, b_]))
            ds = [t for t in range(n_s) if sp["match"][names[t]][k] >= 0]
            tracks_out[str(r.get("track"))] = dict(
                target=r.get("target"), primary=sp["desc"][k]["primary"], scores=rows_, differences=diffs,
                best_single_trained_species=names[int(best[k])],
                chosen_by="Pearson, on the tenth of the unseen genome, of " + (
                    "the shared predictor asked with each trained species' description" if shared else
                    "each trained species' predictor asked with its own description")
                + " against the unseen species' measured signal",
                on_the_tenth={names[t]: T.num(own_r[t, k]) for t in ds},
                **{"by_trained_species" if shared else "by_predictor": {names[t]: dict(
                    unseen_species_description=T.num(grid_r[t, 0, k]), own_description=T.num(grid_r[t, 1 + t, k]),
                    other_trained_species_descriptions={names[u]: T.num(grid_r[t, 1 + u, k]) for u in ds if u != t},
                    **(dict(text_vector_swapped_in={names[u]: T.num(grid_r[t, 1 + n_s + u, k]) for u in ds})
                       if swap else {})) for t in ds}})
        section = dict(
            note="nothing was fitted on the unseen species' measurements: each track was asked by a description "
                 "built from what training left, through "
                 + ("the run's one shared predictor" if shared else "the trained liver species' predictors")
                 + ", and read by "
                 "readouts fitted on the trained species' own tracks and genomes. Only the best single trained "
                 "species was chosen with the unseen species' measured signal, on the tenth kept apart",
            tracks=tracks_out)
        result["species_results"][name] = {
            "windows": dict(window=window, score_bin=score_bin, bins_per_window=bins, all=len(sp["all_w"]),
                            the_tenth=dict(share=share, drawn=int(len(tenth)), covered=n_choice, seed=seed,
                                           of_the_training_part=int(len(in_train)), cap=max_fit_windows or None,
                                           read_by="the choice of the best single trained species"),
                            scored=dict(windows=int(nw), of=int(len(rest)), cap=max_test_windows or None,
                                        **{PARTS[q]: int((part == q).sum()) for q in range(3)},
                                        how="every non-overlapping window of the genome outside the tenth; a "
                                            "window with a track not covered is skipped")),
            T.NO_FIT: section,
            FIT: dict(note="this version fits nothing on the unseen species' measurements", tracks={})}

        print(f"\n=== {name} ({sp['spec']['genome']}): {nw} scored windows; Pearson, higher is better; status: "
              f"choice" + ("" if not problems else "   ** A DIAGNOSTIC: the species was not left out whole **")
              + (" ** A TRIAL: the windows are capped **" if result["trial"] else ""))
        print(f"=== {T.NO_FIT} ===")
        for prim in (True, False):
            for k, r in enumerate(urows):
                if sp["desc"][k]["primary"] != prim:
                    continue
                to = tracks_out[str(r.get("track"))]
                print(f"\n{r.get('track')} ({r.get('target')}{'' if prim else ', a multi version, secondary'}; "
                      f"best single trained species: {to['best_single_trained_species']})")
                for ent, v in to["scores"].items():
                    print(f"  {fmt(v['pearson'])} [{fmt(v['interval_95'][0])}, {fmt(v['interval_95'][1])}]  {ent}")
                    print("      " + ", ".join(f"{pn}: {fmt(b['pearson'])} ({b['windows']} windows)"
                                               for pn, b in v["by_part"].items()))
                for dn_, v in to["differences"].items():
                    print(f"  {fmt(v['difference'])} [{fmt(v['interval_95'][0])}, {fmt(v['interval_95'][1])}]  "
                          f"difference: {dn_}")
        print(f"\n=== {FIT} ===\n  (no track of this reading: this version fits nothing on the unseen species)")

    result.update(
        step=step, seconds=round(time.time() - t_start),
        readout=dict(in_use=readout,
                     kind="a ridge from a predictor's state to the measured log1p signal of one target, inputs "
                          "standardised, strength alpha x the mean diagonal of x'x; per-predictor: one per trained "
                          "species and target, fitted on that species' own genome and track, its predictor asked "
                          "with its own description; pooled: one per target over all trained species' rows",
                     why_per_predictor="every source has its own predictor and track encoder, and nothing in the "
                                       "loss ties one source's track states to another's",
                     **(dict(why_pooled="one track encoder and one predictor for all described sources: their "
                                        "states are in one space; per-predictor here is one ridge per trained "
                                        "species and target on that same predictor") if shared else {}),
                     inputs=d_z, alpha_grid=list(ALPHAS),
                     alpha_chosen_by="Pearson on the development part (every fifth used window of the tenth), "
                                     "then refitted on the whole tenth and frozen",
                     fitted_on=fit_rec, by_target=readout_rec),
        predictor=dict(asked="one described track at a time: ask(d) of its description d, which is "
                             "DescribedInput.asked over one track",
                       shared_track_model=shared,
                       which="the run's one predictor, shared by all described sources, is run on the unseen "
                             "species' DNA states" if shared else
                             "the unseen species has no predictor: each trained liver species' predictor is run "
                             "on the unseen species' DNA states",
                       reads="the last layer before the core's norm" if pre else "the DNA states after the core's norm",
                       kind=next(iter(preds.values())).kind),
        score=dict(signal="Pearson of predicted and measured log1p signal over all scored bins pooled, per track",
                   entries=[e_ for i_, e_ in enumerate(ents) if not (shared and i_ in NOT_SHARED)],
                   differences=[[ents[a_], ents[b_]] for a_, b_ in diffs_of],
                   averaged="predictions are averaged over predictors (and descriptions) before the score",
                   intervals=f"95 %, {draws} resamplings of the scored windows",
                   rederive="each score is pearson_of(sums_p_t_pp_tt_pt, windows x bins_per_window)",
                   no_measured_baseline="no baseline from another species' measured signal: the genomes are not "
                                        "aligned here"))
    T.fill_output(out, result)
    print(f"\nstatus: {STATUS}\n{out}", flush=True)


if __name__ == "__main__":
    app()
