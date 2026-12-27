"""AlphaGenome 2 (the API) on a per-base track benchmark's windows, in the form of the AlphaGenome 1 predictions that
``track_pair_ci.py`` reads. Evaluation only: its outputs are non-commercial and its terms forbid training on them;
nothing written here feeds a training job.

    uv run python scripts/kron_dna/track_bench_ag2.py WINDOWS.csv MATCHING.csv OUT_DIR [--model all-folds]
        [--context 1048576] [--rows 20,21,30] [--per-minute 20] [--label L] [--bin 32]

``WINDOWS.csv``: 131,072-base windows (``chrom``, ``start``, ``end``, 0-based half-open). ``MATCHING.csv``: one row
per benchmark track (``channel``, and for a track AlphaGenome has: ``ag_output_type``, ``ag_ontology_curie``,
``ag_strand``, ``ag_histone_mark``, ``ag_assay_title``), as the AlphaGenome 1 evaluation wrote it. AlphaGenome 2
predicts one condition per call, so each window is called once per biosample term with the output types its tracks
need; of the tracks returned, a benchmark track takes those of its assay title, strand and histone mark (their mean
where several), observed before imputed. Each window is the middle of ``--context`` bases; the values are averaged
per ``--bin`` bases (32 by default; any power of two from 1 to 128) counted from the window start. An output the service gives at a
coarser resolution than ``--bin`` is repeated, never interpolated, and ``index.json`` names it.

Writes ``OUT_DIR/pred_<bin>bp.npy`` float32 ``[rows, 131072 / bin, tracks]`` (its own units; NaN where it has no track or the
API refuses the condition, or this version has no such output type: recorded), ``index.json`` (``windows``: the rows scored, the model version, what was refused) and
keeps every call in ``OUT_DIR/calls-native/`` at the resolution the service answered (the window's own bases only,
float32), so a rerun asks nothing twice and any ``--bin`` is made from the same calls without asking again.
``index.json`` records that resolution per output type under ``native_resolution``. (Calls kept before 27 Dec 2026
under ``calls/`` hold 128-base means only and are not read.) The API key is read from
``$ALPHAGENOME_KEY_FILE`` and never printed.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

WIN, BIN = 131072, 128


def plan(matching: list[dict]) -> dict:
    """``{curie: {output type: [(channel, strand, histone mark, assay title), ...]}}`` for the matched tracks."""
    out: dict = {}
    for r in matching:
        if not r.get("ag_output_type") or not r.get("ag_ontology_curie"):
            continue
        out.setdefault(r["ag_ontology_curie"], {}).setdefault(r["ag_output_type"], []).append(
            (int(r["channel"]), r.get("ag_strand") or ".", r.get("ag_histone_mark") or "", r.get("ag_assay_title") or ""))
    return out


def pick(meta: list[dict], strand: str, mark: str, assay: str) -> list[int]:
    """The columns of a returned output for one benchmark track: its strand, histone mark and assay title where the
    metadata gives them; observed tracks if there is one, else imputed."""
    low = lambda s: str(s if s is not None else "").strip().lower()
    hit = [k for k, m in enumerate(meta)
           if low(m.get("strand") or ".") == low(strand)
           and (not mark or low(m.get("histone_mark")) == low(mark))
           and (not assay or not low(m.get("Assay title")) or low(m.get("Assay title")) == low(assay))]
    seen = [k for k in hit if "imput" not in low(meta[k].get("data_source")) and "imput" not in low(meta[k].get("name"))]
    return seen or hit


def bins_of(values: np.ndarray, resolution: int, lo: int, bin: int = BIN) -> np.ndarray:
    """An output ``[context / resolution, tracks]`` as the window's bins of ``bin`` bases (the window starts
    ``lo`` bases into the context): the mean per bin; an output coarser than ``bin`` is repeated."""
    if lo % max(bin, resolution) or (bin % resolution and resolution % bin):
        raise ValueError(f"resolution {resolution} or offset {lo} does not fit {bin}-base bins")
    v = np.asarray(values[lo // resolution:(lo + WIN) // resolution], dtype=np.float64)
    if resolution > bin:
        return np.repeat(v, resolution // bin, axis=0)
    return v.reshape(WIN // bin, bin // resolution, v.shape[1]).mean(1)


def main(argv: list[str]) -> None:
    opts = dict(model="all-folds", context=1048576, rows="", per_minute=20.0, label="", bin=32)
    pos = []
    while argv:
        a = argv.pop(0)
        if a.startswith("--"):
            k = a[2:].replace("-", "_")
            opts[k] = type(opts[k])(argv.pop(0))
        else:
            pos.append(a)
    windows, matching, out = Path(pos[0]), Path(pos[1]), Path(pos[2])
    with open(windows) as f:
        win = list(csv.DictReader(f))
    with open(matching) as f:
        match = list(csv.DictReader(f))
    rows = [int(x) for x in opts["rows"].split(",")] if opts["rows"] else list(range(len(win)))
    n_tracks = len(match)
    context = int(opts["context"])
    flank = (context - WIN) // 2
    b = int(opts["bin"])
    if b not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise SystemExit("--bin is a power of two from 1 to 128")
    calls = out / "calls-native"
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_client as dc
    from alphagenome.models.v2 import dna_output
    todo = plan(match)
    offered = {t.name for t in dna_output.OutputType}
    absent = sorted({t for by in todo.values() for t in by} - offered)      # an output this version does not have
    todo = {c: {t: v for t, v in by.items() if t in offered} for c, by in todo.items()}
    todo = {c: by for c, by in todo.items() if by}
    client = dc.create(Path(os.environ.get("ALPHAGENOME_KEY_FILE", Path.home() / ".config/kron-fm/alphagenome.key")
                            ).read_text().strip(),
                       model_version=getattr(dc.ModelVersion, opts["model"].upper().replace("-", "_")))
    calls.mkdir(parents=True, exist_ok=True)
    pred = np.full((len(rows), WIN // b, n_tracks), np.nan, dtype=np.float32)
    refused, used, last, t0, asked, native = {}, {}, 0.0, time.time(), 0, {}
    for k, w in enumerate(rows):
        r = win[w]
        lo = int(r["start"]) - flank
        for curie, by_type in todo.items():
            if curie in refused:
                continue
            kept = calls / f"w{w:03d}__{curie.replace(':', '_')}.npz"
            if kept.exists():
                z = np.load(kept, allow_pickle=False)
                got = {t: (z[f"{t}__values"], int(z[f"{t}__res"]), json.loads(str(z[f"{t}__meta"]))) for t in by_type}
                native.update({t: got[t][1] for t in by_type})
            else:
                types = [getattr(dna_output.OutputType, t) for t in by_type]
                attempt = 0
                while True:
                    time.sleep(max(0.0, last + 60.0 / float(opts["per_minute"]) - time.time()))
                    last = time.time()
                    try:
                        o = client.predict_interval(genome.Interval(r["chrom"], lo, lo + context),
                                                    requested_outputs=types, condition=curie)
                        asked += 1
                        break
                    except Exception as ex:                                   # noqa: BLE001
                        text = str(ex)
                        if "INVALID_ARGUMENT" in text:
                            refused[curie] = text[:300]
                            o = None
                            break
                        if attempt == 6:
                            raise
                        time.sleep(60 if "RESOURCE_EXHAUSTED" in text else 2 ** attempt)
                        attempt += 1
                if o is None:
                    print(f"refused: {curie}: {refused[curie][:200]}", flush=True)
                    continue
                got, save = {}, {}
                for t in by_type:
                    d = getattr(o, t.lower())
                    meta = d.metadata.reset_index(drop=True).to_dict("records")
                    meta = [{a: (None if b != b else b) for a, b in m.items()} for m in meta]
                    res = int(d.resolution)
                    if flank % res or WIN % res:
                        raise SystemExit(f"{t}: resolution {res} does not fit the window")
                    vals = np.asarray(d.values[flank // res:(flank + WIN) // res], dtype=np.float32)   # as answered
                    got[t], native[t] = (vals, res, meta), res
                    save.update({f"{t}__values": vals, f"{t}__res": res, f"{t}__meta": json.dumps(meta, default=str)})
                np.savez_compressed(kept.with_suffix(".tmp.npz"), **save)
                kept.with_suffix(".tmp.npz").replace(kept)
            for t, tracks in by_type.items():
                vals, res, meta = got[t]
                if len(vals) != WIN // res:
                    raise SystemExit(f"{kept}: {len(vals)} values at {res} bases are not the window")
                v = bins_of(vals, res, 0, b)
                for ch, strand, mark, assay in tracks:
                    cols = pick(meta, strand, mark, assay)
                    used[ch] = [str(meta[c].get("name")) for c in cols]
                    if cols:
                        pred[k, :, ch] = v[:, cols].mean(1)
        if k % 4 == 0:
            print(f"window {k + 1}/{len(rows)}, {asked} calls, {time.time() - t0:.0f} s", flush=True)
    np.save(out / f"pred_{b}bp.npy", pred)
    from importlib.metadata import version
    (out / "index.json").write_text(json.dumps(dict(
        label=opts["label"] or f"alphagenome2-{opts['model']}", model=opts["model"], windows=rows, context=context,
        tracks_used={str(k): v for k, v in sorted(used.items())}, refused=refused, calls=asked,
        outputs_not_offered=absent,
        units=f"its own; mean per {b}-base bin", bin=b, native_resolution=native,
        repeated_from_coarser={t: r for t, r in native.items() if r > b}, versions={"alphagenome": version("alphagenome")},
        seconds=round(time.time() - t0, 1)), indent=1))
    print(f"done: {len(rows)} windows, {asked} calls, refused {sorted(refused)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
