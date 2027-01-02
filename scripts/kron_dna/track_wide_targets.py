"""A frozen wide track benchmark: the measured signal of every channel our heads share with another model.

    uv run python scripts/kron_dna/track_wide_targets.py WINDOWS.csv MATCH.json OUT_DIR --stores NAME=STORE[,...]
        [--rows 20,21,...] [--name hg38]

``MATCH.json`` is :mod:`ag_channel_match`'s output: per head, one row per channel with its ``ag_tracks``. A channel
enters the benchmark when that list is not empty. ``WINDOWS.csv`` holds 131,072-base windows (``chrom``, ``start``,
``end``, ``bases_offset``); ``--rows`` keeps some of them.

**Every window is moved back onto the stores' 128-base grid**, by under 128 bases, because the source benchmark's
starts are not on it and a binned store cannot be read off its grid. The ``windows.csv`` written here holds the
snapped coordinates and the shift applied, and it is the window list every side of this benchmark must use.

Per window and kept channel the measured signal is read from the channel's own store (``BinnedTrackStore``, the
mean log1p signal per cell), turned back into signal, and averaged over each 128-base bin counted from the window
start, so a store binned at 32 bases pools 4 cells and one at 128 passes through. Writes

    targets_128.npy   float16 ``[windows, 1024, channels]``, the mean signal per bin, each store's own units
    covered.npy       bool ``[windows, channels]``: the channel's source covered the whole window
    tracks.csv        one row per channel: head, its channel number, id, assay, biosample, target, ag_tracks, and
                      the channel's strand and how its AlphaGenome tracks were chosen (``ag_channel_match.py``);
                      ``condition`` and ``condition_match`` where the map was made ``--by-condition``
    windows.csv       the windows kept, in order
    targets.json      what was read, each store's identity, and the counts
    map.json          the same channels in the form ``track_bench_map.py`` reads, so our side is one command
    READY             written last; the benchmark is frozen once it exists

Nothing is predicted here. A channel whose store cannot be opened is left out and named in ``targets.json``.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

WIN, BIN = 131072, 128
CELLS = WIN // BIN


def to_bins(log1p_cells: np.ndarray, bin: int) -> np.ndarray:
    """``[cells, T]`` of mean log1p signal at ``bin`` bases as ``[1024, T]`` of mean signal per 128-base bin."""
    if BIN % bin:
        raise ValueError(f"a store binned at {bin} bases does not divide {BIN}")
    v = np.expm1(np.asarray(log1p_cells, dtype=np.float32)).clip(min=0)
    per = BIN // bin
    return v.reshape(CELLS, per, v.shape[1]).mean(1)


def snapped(offsets: list[int]) -> list[int]:
    """Each window's global base offset moved back to the nearest multiple of :data:`BIN` at or below it.

    The benchmark's windows were cut wherever its regions fell, and 95 of its 96 starts are off the 32-base grid
    our stores are laid out on, so a store cannot be read at them at all. Moving a start back by under 128 bases
    (0.1% of a window) lets every store be read exactly; the alternative, re-binning from an arbitrary offset,
    cannot be exact. The whole benchmark then lives on the snapped coordinates: the targets here, our models'
    predictions, and the other model's.
    """
    out = []
    for a in offsets:
        if a < 0:
            raise ValueError(f"a window at base {a} is before the genome")
        out.append(int(a) - int(a) % BIN)
    return out


def kept(match: dict) -> list[dict]:
    """The channels with a counterpart, head by head, in the order the heads are given."""
    return [dict(r, head=head) for head, rows in match.items() for r in rows if r.get("ag_tracks")]


def main(argv: list[str]) -> None:
    import polars as pl

    from kron_dna import xheads as X

    opts = {"--rows": "", "--name": "hg38", "--stores": ""}
    pos = []
    while argv:
        a = argv.pop(0)
        if a in opts:
            opts[a] = argv.pop(0)
        else:
            pos.append(a)
    windows, match_file, out = Path(pos[0]), Path(pos[1]), Path(pos[2])
    if (out / "READY").exists():
        raise SystemExit(f"{out} is frozen")
    paths = dict(s.split("=", 1) for s in opts["--stores"].split(",") if s)
    match = json.loads(match_file.read_text())["map"]
    rows = kept({h: r for h, r in match.items() if h in paths})
    win = pl.read_csv(windows).with_row_index("w")
    if opts["--rows"]:
        keep = [int(x) for x in opts["--rows"].split(",")]
        win = win.filter(pl.col("w").is_in(keep))
    assert (win["end"] - win["start"] == WIN).all(), f"every window must be {WIN} bases"
    # the stores live on a fixed global grid; the benchmark's starts do not, so every window moves back under 128
    # bases and the whole wide benchmark uses the snapped coordinates
    raw = win["bases_offset"].to_list()
    snap = snapped(raw)
    shift = [int(a) - int(b) for a, b in zip(raw, snap)]
    if min(win["start"].to_list()[k] - shift[k] for k in range(win.height)) < 0:
        raise ValueError("a window would start before its chromosome once snapped")
    win = win.with_columns(start_unsnapped=pl.Series(win["start"].to_list()), snap_shift_bases=pl.Series(shift),
                           bases_offset=pl.Series(snap),
                           start=pl.Series([s - d for s, d in zip(win["start"].to_list(), shift)]),
                           end=pl.Series([e - d for e, d in zip(win["end"].to_list(), shift)]))
    for c in ("context_start", "context_end"):
        if c in win.columns:
            win = win.with_columns(**{c: pl.Series([v - d for v, d in zip(win[c].to_list(), shift)])})
    stores, failed = {}, {}
    for head in dict.fromkeys(r["head"] for r in rows):
        try:
            st = X.open_store(paths[head])
            if st.kind != "tracks_binned":
                raise ValueError(f"{st.kind}, a binned track store is needed")
            stores[head] = st
        except Exception as ex:                                           # noqa: BLE001
            failed[head] = f"{type(ex).__name__}: {ex}"[:200]
    rows = [r for r in rows if r["head"] in stores]
    out.mkdir(parents=True, exist_ok=True)
    at = {h: [r["channel"] for r in rows if r["head"] == h] for h in stores}
    col = {}
    n = 0
    for h in stores:
        for c in at[h]:
            col[(h, c)] = n
            n += 1
    tgt = np.zeros((win.height, CELLS, n), dtype=np.float16)
    cov = np.zeros((win.height, n), dtype=bool)
    t0 = time.time()
    for k, a in enumerate(win["bases_offset"].to_list()):
        for h, st in stores.items():
            idx = np.asarray(at[h])
            tgt[k][:, [col[(h, c)] for c in at[h]]] = to_bins(st.window(int(a), WIN, WIN)[..., 1], st.bin)[:, idx]
            covered = st.covered(int(a), WIN) if hasattr(st, "covered") else np.ones(len(st.ids), dtype=bool)
            cov[k][[col[(h, c)] for c in at[h]]] = np.asarray(covered)[idx]
        if k % 8 == 0:
            print(f"window {k + 1}/{win.height}, {time.time() - t0:.0f} s", flush=True)
    np.save(out / "targets_128.npy", tgt)
    np.save(out / "covered.npy", cov)
    with open(out / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track", "head", "channel", "id", "assay", "biosample", "target", "ag_tracks", "strand", "match",
                    "condition", "condition_match"])
        for r in rows:
            w.writerow([col[(r["head"], r["channel"])], r["head"], r["channel"], r["id"], r.get("kind", ""),
                        r.get("biosample", ""), r.get("factor", ""), " ".join(str(i) for i in r["ag_tracks"]),
                        r.get("strand") or "", r.get("match", ""), r.get("condition", ""), r.get("condition_match", "")])
    win.drop("w").write_csv(out / "windows.csv")
    (out / "map.json").write_text(json.dumps(dict(genome=opts["--name"], tracks=n, map=[
        dict(track=col[(r["head"], r["channel"])], head=r["head"], channel=r["channel"], id=r["id"]) for r in rows])))
    (out / "targets.json").write_text(json.dumps(dict(
        written=time.strftime("%Y-%m-%d %H:%M:%S %Z"), windows=win["w"].to_list(), n_windows=win.height, channels=n,
        genome=opts["--name"], heads={h: dict(store=Path(paths[h]).name, channels=len(at[h]),
                                              identity=stores[h].identity) for h in stores},
        heads_left_out=failed, source_windows=str(windows.name), match=str(match_file.name),
        snap_bases=BIN, snap_shift_bases=shift,
        snapped="every window moved back under 128 bases onto the stores' grid; the whole benchmark, including "
                "every model's predictions, uses these coordinates, not the source file's",
        target="per 128-base bin of the window, the mean signal (expm1 of the stores' mean log1p), each store's units"), indent=1))
    (out / "READY").touch()
    print(f"{win.height} windows, {n} channels from {len(stores)} heads in {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
