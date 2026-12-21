"""Paired differences between two models' track predictions on shared windows, with intervals from resampling windows.

    uv run python scripts/kron_dna/track_pair_ci.py TARGET.npy TRACKS.csv OUT.json
        --a LABEL=PRED.npy[@ROWS.json][+PRED2.npy@ROWS2.json ...] --b LABEL=PRED.npy [--b ...]
        [--panel PANEL.json] [--rescale-a | --calibration FILE] [--matches CSV] [--draws 2000] [--seed 0]

``TARGET.npy`` is ``[windows, cells, tracks]`` (signal per cell, natural units); a prediction is the same shape, or
``[rows, cells, tracks]`` with ``@ROWS.json``, a JSON file whose ``windows`` lists the target window of each row. Side
``--a`` may be several such pieces joined with ``+`` (a model scored per fold: each piece its own windows, which must
not overlap); every ``--b`` is then read on the windows side a has. A track counts where side a has a number on it.
``--rescale-a``: side a's units are its own, so each piece is multiplied per track by sum(target) / sum(prediction)
over the piece's windows before the logarithm, once, not again inside a resample.

``--calibration FILE`` takes a JSON list of distinct target window indices, chosen before scoring.
Reserve some but not all windows in each piece. Keep overlapping genomic contexts in the same split.
Both sides get separate per-piece, per-track total ratios using only these rows. The reported windows,
scores and bootstrap draws exclude them. Intervals condition on those fixed ratios. The selected panel
must have complete nonnegative data and positive calibration totals on both sides.
``--matches CSV`` adds match grades in output track order and separate scores by grade. It requires the
track matching table in the same channel order, with file_id, benchmark_strand, ag_strand and match_grade.

**Every array is signal, never its logarithm**: the logarithm is taken here. A piece whose ``ROWS.json`` says it is
logged (``units`` other than ``signal``, or the older ``values`` text opening with ``log``) is refused, since a
logged prediction is rescaled in the wrong space and logged twice, which lowers its score without any sign of it
(AlphaGenome on the wide benchmark, 20 Dec 2026: 0.503 as logged, 0.568 as signal). An array with no ``ROWS.json``
declares nothing and is taken as signal.

``--panel PANEL.json`` keeps only the tracks the panel names, so two models that both predict every track can be
compared on the subset another comparison used (the tracks a third model also has, say). The file holds a list, or
an object with ``tracks``, of either ``file_id`` strings of ``TRACKS.csv`` or **row indices into it** (not the
``channel`` column, which is a store's own index and repeats); use row indices where a benchmark's ``file_id``
repeats, since a name resolves to one row and an id-named panel is then smaller than it reads; a name the file has
and ``TRACKS.csv`` does not is refused, so a panel is never silently smaller than it reads.

The score is the benchmark's: per track, Pearson of log1p(prediction) against log1p(target) over all cells of all
windows pooled; then the mean over the tracks of each ``assay`` of ``TRACKS.csv`` (columns ``channel``, ``assay``) and
over all tracks. Written per ``--b``: side a's and its own score and ``a_minus_b`` with a 95% interval, per assay and
for all tracks, with the number of tracks each side is ahead on (``a_ahead``, ``b_ahead``) and both sides' score per
track (``per_track``, in the order of ``tracks``). Each assay or match group carries ``ci_family`` too, the same draws read at
``1 - .05 / m`` for its ``m`` non-overall groups, since picking out whichever assay interval clears zero is ``m`` chances to be
wrong and ``ci95`` alone does not say so. The interval resamples windows with replacement, the same draw for both sides (and for every track),
inside each piece of side a separately; it says how much the difference depends on which windows were drawn, and
nothing of training seeds or of other tracks.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import typer


def moments(pred: np.ndarray, want: np.ndarray) -> np.ndarray:
    """``[windows, tracks, 6]``: per window and track n, sum x, sum y, sum xx, sum yy, sum xy of x = log1p(pred),
    y = log1p(want) over the window's cells where both are numbers."""
    x, y = np.log1p(np.maximum(pred.astype(np.float64), 0)), np.log1p(np.maximum(want.astype(np.float64), 0))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
    return np.stack([ok.sum(1), x.sum(1), y.sum(1), (x * x).sum(1), (y * y).sum(1), (x * y).sum(1)], -1).astype(np.float64)


def pearson(m: np.ndarray) -> np.ndarray:
    """Pearson per track from moments summed over windows, ``[..., tracks, 6]``; NaN where a side is constant."""
    n, sx, sy, sxx, syy, sxy = np.moveaxis(m, -1, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov, vx, vy = sxy - sx * sy / n, sxx - sx * sx / n, syy - sy * sy / n
        r = cov / np.sqrt(vx * vy)
    return np.where((n > 1) & (vx > 0) & (vy > 0), r, np.nan)


def rescaled(pred: np.ndarray, want: np.ndarray) -> np.ndarray:
    """``pred`` times, per track, sum(want) / sum(pred) over all its windows and cells."""
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.nansum(want, (0, 1), dtype=np.float64) / np.nansum(pred, (0, 1), dtype=np.float64)
    return pred * np.where(np.isfinite(k), k, 1.0)


def draws_of(pieces: list[int], draws: int, seed: int) -> np.ndarray:
    """``[draws, windows]`` row indices: each piece's rows (given by the pieces' lengths, in order) resampled with
    replacement inside the piece."""
    rng = np.random.default_rng(seed)
    out, at = [], 0
    for n in pieces:
        out.append(at + rng.integers(0, n, (draws, n)))
        at += n
    return np.concatenate(out, 1)


def block_of(windows: int, tracks: int, draws: int, budget: int = 512 << 20) -> int:
    """How many draws to resample at once so the resampled moments stay under ``budget`` bytes.

    ``m[idx]`` is ``[draws, windows, tracks, 6]`` float64: 0.1 GB for 24 tracks and 2,000 draws, but 14.7 GB for
    the wide benchmark's 3,728, which no node here would hold. The draws are taken in blocks instead; each block's
    per-group means are kept, which are small, so the result does not depend on the block size.
    """
    per = max(1, windows * tracks * 6 * 8)
    return int(max(1, min(draws, budget // per)))


def draw_scores(m: np.ndarray, idx: np.ndarray, groups: dict, block: int) -> dict:
    """``{group: [draws]}``: each resample's mean score over the group's tracks, taken ``block`` draws at a time."""
    out: dict = {g: [] for g in groups}
    for a in range(0, len(idx), block):
        r = pearson(m[idx[a:a + block]].sum(1))            # [block, tracks]
        for g, i in groups.items():
            out[g].append(np.nanmean(r[..., i], -1))
    return {g: np.concatenate(v) for g, v in out.items()}


def compare(ma: np.ndarray, mb: np.ndarray, groups: dict, pieces: list[int], draws: int = 2000, seed: int = 0) -> dict:
    """Scores of the two sides and their difference per group of tracks, from per-window moments ``[windows, tracks,
    6]`` of each side on the same windows; ``groups`` maps a name to its track indices.

    Each assay group also gets ``ci_family``, the interval of the same draws at ``1 - .05 / m`` with ``m`` the
    number of non-overall groups: reading five assay intervals at 95% each and reporting the ones that clear zero is
    five chances to be wrong, and ``ci95`` alone does not say so. ``all`` is one comparison and keeps ``ci95``."""
    def by_group(r: np.ndarray) -> dict:              # r [..., tracks]
        return {g: np.nanmean(r[..., idx], -1) for g, idx in groups.items()}

    a, b = by_group(pearson(ma.sum(0))), by_group(pearson(mb.sum(0)))
    idx = draws_of(pieces, draws, seed)
    block = block_of(ma.shape[0], ma.shape[1], draws)
    da, db = draw_scores(ma, idx, groups, block), draw_scores(mb, idx, groups, block)
    out = {}
    ra, rb = pearson(ma.sum(0)), pearson(mb.sum(0))    # per track, for the count of tracks each side is ahead on
    m = max(1, sum(1 for g in groups if g != "all"))   # the family is the non-overall groups, read together
    q = .05 / m / 2
    for g, tracks in groups.items():
        d = da[g] - db[g]
        out[g] = dict(tracks=len(tracks), a=float(a[g]), b=float(b[g]), a_minus_b=float(a[g] - b[g]),
                      ci95=[float(np.nanquantile(d, .025)), float(np.nanquantile(d, .975))],
                      b_ahead=int((rb[tracks] > ra[tracks]).sum()), a_ahead=int((ra[tracks] > rb[tracks]).sum()))
        if g != "all":
            out[g] |= dict(ci_family=[float(np.nanquantile(d, q)), float(np.nanquantile(d, 1 - q))],
                           family_groups=m)
    out["per_track"] = dict(a=[float(v) for v in ra], b=[float(v) for v in rb])
    return out


def logged(index: dict) -> str:
    """What an index file says its values are, when that is anything but plain signal; ``""`` when it says signal
    or says nothing. ``units`` is the field written since 20 Dec 2026; ``values`` is the older free text, which
    opened with ``log1p of ...`` on the files that were logged."""
    units, text = str(index.get("units") or ""), str(index.get("values") or "")
    if units:
        return "" if units == "signal" else units
    return text if text.lower().startswith("log") else ""


def load_side(spec: str, n_windows: int) -> tuple[str, list[tuple[np.ndarray, np.ndarray]]]:
    """``LABEL=PIECE[+PIECE...]`` as the label and ``(prediction, its target windows)`` per piece; a piece whose
    index says it is logged is refused (:func:`logged`)."""
    label, _, rest = spec.partition("=")
    pieces = []
    for item in rest.split("+"):
        path, _, rows = item.partition("@")
        pred = np.load(path, mmap_mode="r")
        index = json.loads(Path(rows).read_text()) if rows else {}
        if logged(index):
            raise ValueError(f"{path}: its index says {logged(index)!r}; the logarithm is taken here, so a "
                             f"prediction must be signal")
        w = np.asarray(index["windows"]) if rows else np.arange(n_windows)
        if w.ndim != 1 or w.dtype.kind not in "iu" or np.any((w < 0) | (w >= n_windows)):
            raise ValueError(f"{path}: invalid window indices")
        if len(np.unique(w)) != len(w):
            raise ValueError(f"{path}: duplicate window indices")
        if len(w) != len(pred):
            raise ValueError(f"{path}: {len(pred)} rows, {len(w)} windows named")
        pieces.append((pred, w))
    return label, pieces


def named(row: dict, k: int) -> str:
    """A track's name: ``file_id`` as the 24-track table calls it, else ``id`` as the wide benchmark's table does,
    else its row number, so a result never names its tracks 0, 1, 2 because the column was spelled differently."""
    return str(row.get("file_id") or row.get("id") or k)


def panel_tracks(path: Path, rows: list[dict]) -> np.ndarray:
    """The tracks a panel file names, as ``file_id`` strings of ``rows`` or as **row indices**; refused when it
    names something ``rows`` does not hold.

    A number here is the track's position in ``TRACKS.csv``, not the ``channel`` column, which is a store's own
    index and repeats across stores. The two are easy to confuse and the difference matters: **a benchmark's
    ``file_id`` can repeat too** — the wide benchmark has 131 ids on more than one row — and a name resolves to
    one row, so an id-named panel of every non-splice track scored 3,553 tracks where the rows numbered 3,684.
    Row indices address each row exactly once and are the way to take a subset of a benchmark whose ids repeat."""
    j = json.loads(path.read_text())
    want = list(j["tracks"] if isinstance(j, dict) else j)
    at = {named(r, k): k for k, r in enumerate(rows)}
    out = []
    for w in want:
        if isinstance(w, bool):
            raise ValueError(f"{path}: {w!r} is not a track")
        if isinstance(w, int):
            if not 0 <= w < len(rows):
                raise ValueError(f"{path}: channel {w} is outside the {len(rows)} tracks")
            out.append(w)
        elif str(w) in at:
            out.append(at[str(w)])
        else:
            raise ValueError(f"{path}: no track {w!r} in the track table")
    if len(set(out)) != len(out):
        raise ValueError(f"{path}: a track is named twice")
    return np.asarray(sorted(out), dtype=np.int64)


def main(target: Path, tracks: Path, out: Path, a: str = typer.Option(...), b: list[str] = typer.Option(...),
         panel: Path = None, rescale_a: bool = False, draws: int = 2000, seed: int = 0,
         calibration: Path = None, matches: Path = None) -> None:
    want = np.load(target, mmap_mode="r")
    with open(tracks) as f:
        rows = list(csv.DictReader(f))
    label_a, pieces = load_side(a, len(want))
    win = np.concatenate([w for _, w in pieces])
    if len(set(win.tolist())) != len(win):
        raise ValueError("side a's pieces overlap in windows")
    has = np.all([np.isfinite(np.asarray(p[:, :, :])).any((0, 1)) for p, _ in pieces], 0)
    if panel is not None:
        on = np.zeros(len(has), dtype=bool)
        on[panel_tracks(panel, rows)] = True
        has = has & on
    keep = np.flatnonzero(has)
    if not len(keep):
        raise ValueError("no track is left: side a has a number on none the panel names")
    reserved = set()
    if calibration is not None:
        from kron_dna.track_calibration import calibrate, split_fold

        if rescale_a:
            raise ValueError("--calibration and --rescale-a are mutually exclusive")
        ids = json.loads(calibration.read_text())
        if (not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids)
                or len(set(ids)) != len(ids) or not set(ids).issubset(win.tolist())):
            raise ValueError("expected distinct calibration windows present in side a")
        reserved = set(ids)

    def scored(arrays):
        blocks, scales = [], []
        for pred, (_, w) in zip(arrays, pieces, strict=True):
            actual = want[w][..., keep]
            if reserved:
                fit, test = split_fold(w, reserved)
                pred, factors = calibrate(pred, actual, fit)
                actual = actual[test]
                scales.append(factors.tolist())
            blocks.append(moments(pred, actual))
        return np.concatenate(blocks), scales

    ma, scales_a = scored((rescaled(p, want[w]) if rescale_a else p)[..., keep] for p, w in pieces)
    eval_pieces = [w[~np.isin(w, list(reserved))] if reserved else w for _, w in pieces]
    win = np.concatenate(eval_pieces)
    groups = {"all": np.arange(len(keep))}
    for g in dict.fromkeys(r["assay"] for r in rows):
        idx = np.flatnonzero([rows[k]["assay"] == g for k in keep])
        if len(idx):
            groups[g] = idx
    grades = []
    if matches is not None:
        with matches.open() as f:
            table = list(csv.DictReader(f))
        if len(table) != len(rows):
            raise ValueError("match table length differs from track table")
        for k in keep:
            row = table[k]
            if (row["file_id"] != named(rows[k], k) or row["ag_strand"] != row["benchmark_strand"]
                    or not row["match_grade"].strip()):
                raise ValueError(f"unverified match table row {k}")
            grades.append(row["match_grade"])
        for grade in dict.fromkeys(grades):
            groups["match: " + grade] = np.flatnonzero(np.asarray(grades) == grade)
    res = dict(target=str(target.name), a=label_a, windows=win.tolist(), pieces=[len(w) for w in eval_pieces],
               tracks=[named(rows[k], k) for k in keep], rescale_a=rescale_a, draws=draws, seed=seed,
               panel=str(panel.name) if panel is not None else None,
               score="per track Pearson of log1p over all cells of the windows pooled; mean over tracks",
               interval="windows resampled inside each piece of side a, both sides on the same draw", b={})
    if grades:
        res["match_grades"] = grades
    if reserved:
        res["calibration"] = dict(windows=sorted(reserved), a=scales_a, b={},
                                  by_piece=[[int(i) for i in w if i in reserved] for _, w in pieces],
                                  method="per fold per track target total / prediction total on reserved rows")
    for spec in b:
        label_b, ((pb, wb),) = load_side(spec, len(want))
        if label_b in res["b"]:
            raise ValueError(f"duplicate model label {label_b}")
        at = {int(w): k for k, w in enumerate(wb)}
        if any(int(i) not in at for _, w in pieces for i in w):
            raise ValueError(f"{label_b}: missing comparison windows")
        mb, scales_b = scored(pb[[at[int(i)] for i in w]][..., keep] for _, w in pieces)
        if reserved:
            res["calibration"]["b"][label_b] = scales_b
        res["b"][label_b] = compare(ma, mb, groups, res["pieces"], draws, seed)
        r = res["b"][label_b]["all"]
        typer.echo(f"{label_a} {r['a']:.3f} vs {label_b} {r['b']:.3f}: {r['a_minus_b']:+.3f} [{r['ci95'][0]:+.3f}, "
                   f"{r['ci95'][1]:+.3f}] over {len(win)} windows, {len(keep)} tracks")
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    typer.run(main)
