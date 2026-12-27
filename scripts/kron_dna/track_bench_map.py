"""A per-base track benchmark scored from a model's binned heads, for models that have no head of the benchmark's own.

    uv run python scripts/kron_dna/track_bench_map.py WINDOWS.csv MAP.json OUT_DIR LABEL=CHECKPOINT [...]
        [--bin 32] [--context 1048576] [--chunk 131072] [--one-strand] [--strands-apart]
        [--requirements REQUIREMENTS.json]

Use ``--requirements`` to enforce per-track source files, expected heads, recorded updates and pair
eligibility before inference. Maps can embed these checks as ``requirements``. An explicit conflicting
file is refused. See kron_dna.track_requirements for the format and the offline check.

``WINDOWS.csv``: rows of 131,072-base windows (``chrom``, ``start``, ``end``, 0-based half-open) on the primary
genome. ``MAP.json``: ``{"genome", "tracks": n, "map": [{"track": k, "head": NAME, "channel": c, "id": ...}, ...]}``:
benchmark track ``k`` is channel ``c`` of the checkpoint's head ``NAME`` (the same experiment in that head's store).
A checkpoint whose run record lists another id at that channel is refused.

Each window is read in the middle of ``--context`` bases (the flank a multiple of 128, so bins counted from
the window start are the model's cells), on both strands unless ``--one-strand`` (the reverse complement's output
reversed, each channel taken from its strand partner, the two averaged as signal). A head's output per cell of its
bin is turned into signal in the store's own units (:func:`kron_dna.xheads.signal_of`, then expm1) and averaged over
each bin of ``--bin`` bases (32 by default; 64 and 128 are the other sizes a model's cells allow). A head whose
store is binned coarser than ``--bin`` can only answer at its own size: its value is repeated over the finer bins,
and the json names it under ``repeated`` with its factor, so that such a track is read as trained at the coarser
size. Writes ``OUT_DIR/pred_<bin>bp_<LABEL>__ctx<context>.npy`` float32 ``[windows, 131072 / bin, tracks]`` (NaN
for a track the map lacks) and ``<the same>.json`` (checkpoint, step, map, settings): the form
``track_pair_ci.py`` and the benchmark's own scorer read.

(27 Dec 2026, Anton: "why do we do 128 bins if most of our models are 64 or 32? Make proper bins!") The bin was
fixed at 128 bases until then; ``--bin 128`` still writes the earlier ``pred_128bp_*`` files.

``--strands-apart`` also writes the two predictions that are averaged, each in the same form and against the same
targets: ``<the same>__forward.npy`` (the window as it is) and ``<the same>__reverse.npy`` (the reverse complement's
output, reversed, each channel taken from its strand partner). In the reverse file a track of the plus strand is
what the head's minus-strand channel predicted, and the other way round: scoring the two files apart tells a weak
channel from a weak strand of the DNA.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

WIN, BIN = 131072, 128


def by_head(entries: list[dict]) -> dict:
    """``{head: (benchmark tracks, head channels)}`` from the map's entries; a track listed twice is an error."""
    tracks = [int(e["track"]) for e in entries]
    if len(set(tracks)) != len(tracks):
        raise ValueError("a benchmark track is mapped twice")
    out: dict = {}
    for e in entries:
        t, c = out.setdefault(str(e["head"]), ([], []))
        t.append(int(e["track"]))
        c.append(int(e["channel"]))
    return {h: (np.asarray(t), np.asarray(c)) for h, (t, c) in out.items()}


def to_bins(signal: np.ndarray, cells: int = WIN // BIN) -> np.ndarray:
    """A head's signal per window as ``[cells, T]``: ``[n * cells, T]`` at cells finer than the bin (or
    ``[cells, T]``) is the mean per bin; ``[cells / n, T]`` at cells coarser than the bin is each value repeated
    over its ``n`` bins (the head cannot say more: see :func:`repeat_factor`)."""
    rows = signal.shape[0]
    if rows and rows < cells and cells % rows == 0:
        return np.repeat(signal, cells // rows, axis=0)
    if rows == 0 or rows % cells:
        raise ValueError(f"{rows} cells per window are no multiple or divisor of {cells}")
    return signal.reshape(cells, rows // cells, signal.shape[1]).mean(1)


def repeat_factor(rows: int, cells: int) -> int:
    """How many bins share one value of a head with ``rows`` cells per window when ``cells`` bins are asked for:
    1 when the head is as fine as the bin or finer."""
    return cells // rows if 0 < rows < cells and cells % rows == 0 else 1


def check_ids(record_ids: list, entries: list[dict], head: str) -> None:
    """The checkpoint's head must hold the mapped id at each mapped channel."""
    for e in entries:
        if str(e["head"]) == head and "id" in e:
            c = int(e["channel"])
            if c < 0 or c >= len(record_ids) or str(record_ids[c]) != str(e["id"]):
                raise ValueError(f"head {head} channel {c}: the checkpoint has "
                                 f"{record_ids[c] if 0 <= c < len(record_ids) else 'no such channel'!r}, the map {e['id']!r}")


def coords(win) -> list[tuple]:
    """``(chrom, start, end)`` per row, in order: what two window files must agree on."""
    return list(zip(win["chrom"].to_list(), win["start"].to_list(), win["end"].to_list()))


def beside_its_own_windows(windows: Path, map_file: Path, win) -> None:
    """Refuse a window file that disagrees with the ``windows.csv`` lying beside ``MAP.json``.

    A benchmark that moved its windows (the wide one snaps each start back onto the stores' grid, by up to 127
    bases) keeps its own ``windows.csv`` next to its map. Scoring it against the source benchmark's unsnapped
    windows gives numbers that look ordinary and are wrong, so the mismatch is refused rather than reported.
    A map with no ``windows.csv`` beside it, as the 24-track benchmark's has none, is left alone.
    """
    import polars as pl

    beside = map_file.parent / "windows.csv"
    if not beside.exists() or beside.resolve() == windows.resolve():
        return
    theirs = coords(pl.read_csv(beside))
    if coords(win) != theirs:
        raise SystemExit(f"{windows} is not the window list of {map_file}: score it against {beside}, whose "
                         f"windows this benchmark's targets were read at")


def main(argv: list[str]) -> None:
    import polars as pl
    import torch
    import torch.nn.functional as F

    from kron_core.paths import interim_dir
    from kron_dna import evalkit as EK
    from kron_dna import genome as G
    from kron_dna import xheads as X

    opts = dict(context=1048576, chunk=131072, both=True, device="cuda", dtype="bf16", bin=32)
    pos = []
    while argv:
        a = argv.pop(0)
        if a == "--context":
            opts["context"] = int(argv.pop(0))
        elif a == "--bin":
            opts["bin"] = int(argv.pop(0))
        elif a == "--chunk":
            opts["chunk"] = int(argv.pop(0))
        elif a == "--one-strand":
            opts["both"] = False
        elif a == "--strands-apart":
            opts["apart"] = True
        elif a == "--requirements":
            opts["requirements"] = Path(argv.pop(0))
        elif a == "--device":
            opts["device"] = argv.pop(0)
        else:
            pos.append(a)
    windows, map_file, out, checkpoints = Path(pos[0]), Path(pos[1]), Path(pos[2]), pos[3:]
    if opts.get("apart") and not opts["both"]:
        raise SystemExit("--strands-apart needs both strands: drop --one-strand")
    spec = importlib.util.spec_from_file_location("track_bench", Path(__file__).with_name("track_bench.py"))
    TB = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(TB)
    m = json.loads(map_file.read_text())
    if "requirements" in m or "requirements" in opts:
        from kron_dna.track_requirements import resolve_rules
        opts["requirements"] = resolve_rules(m, opts.get("requirements"))
    heads = by_head(m["map"])
    win = pl.read_csv(windows)
    assert (win["end"] - win["start"] == WIN).all(), "every window must be 131,072 bases"
    beside_its_own_windows(windows, map_file, win)
    context, bin_size = opts["context"], opts["bin"]
    if bin_size not in (32, 64, 128):
        raise SystemExit(f"--bin must be 32, 64 or 128, got {bin_size}")
    n_bins = WIN // bin_size
    if context < WIN or (context - WIN) % (2 * BIN):
        raise SystemExit(f"--context must be {WIN} plus a multiple of {2 * BIN}")
    src = interim_dir("genome", m["genome"])
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    contigs = pl.read_parquet(src / "contigs.parquet")
    dev, flank = torch.device(opts["device"]), (context - WIN) // 2
    out.mkdir(parents=True, exist_ok=True)
    for item in checkpoints:
        label, where = item.split("=", 1)
        name = f"pred_{bin_size}bp_{label}__ctx{context}"
        if (out / f"{name}.npy").exists():
            raise SystemExit(f"{out / name}.npy exists; choose another label")
        model, state = G.load_checkpoint(where)
        stores_rec = ((state.get("run_record") or {}).get("xheads") or {}).get("stores") or {}
        have = [h[0] for h in model.config.xheads]
        stores = {}
        for h in heads:
            if h not in have or h not in stores_rec:
                raise SystemExit(f"{label}: no head {h} with a recorded store (heads {have})")
            check_ids(list(stores_rec[h].get("ids") or []), m["map"], h)
            stores[h] = X.open_store(stores_rec[h]["path"])
            if stores[h].kind != "tracks_binned":
                raise SystemExit(f"{label}: head {h} is {stores[h].kind}, a binned track head is needed")
        evidence = {}
        if "requirements" in opts:
            from kron_dna.track_requirements import check
            evidence = check(m["map"], state["run_record"], int(state["step"]),
                             Path(where).with_name("xheads.csv"), opts["requirements"])
        model = model.to(dev).eval()
        model.x_active, model.x_span = set(heads), (flank, flank + WIN)
        unit = 2 ** model.config.n_down
        consts = {h: st.consts(dev) for h, st in stores.items()}
        swap = {h: torch.as_tensor(np.asarray(st.swap)).to(dev) for h, st in stores.items()}
        pred = np.full((win.height, n_bins, int(m["tracks"])), np.nan, dtype=np.float32)
        repeated: dict = {}
        apart = {k: pred.copy() for k in ("forward", "reverse")} if opts.get("apart") else {}
        t0 = time.time()

        def run(codes: np.ndarray) -> dict:                        # head -> [cells, T] signal in the store's units
            seq = torch.from_numpy(codes).to(dev)
            seg = torch.zeros(1, context // unit, dtype=torch.long, device=dev)
            ctx = torch.zeros(1, dtype=torch.long, device=dev) if model.config.n_contexts > 0 else None
            with torch.no_grad(), EK.autocast(dev, opts["dtype"]):
                if opts["chunk"]:
                    EK.forward_capped(model, seq, ctx, (flank, flank + WIN), opts["chunk"])
                else:
                    model(seq[None], seg, ctx)
            res = {}
            for h in heads:
                p = model.last_x[h][0].float()[:, :len(stores[h].ids)]
                res[h] = torch.expm1(X.signal_of(F.softplus(p), consts[h][1], consts[h][2]))
            return res

        for k, r in enumerate(win.iter_rows(named=True)):
            codes = TB.X_codes(contigs, bases, r["chrom"], r["start"] - flank, r["end"] + flank)
            fwd = run(codes)
            rev = run(G.reverse_complement(codes)) if opts["both"] else None
            for h, (tracks, chans) in heads.items():
                back = None if rev is None else rev[h].flip(0)[:, swap[h]]     # the reverse pass on the window's own axes
                s = fwd[h] if back is None else (fwd[h] + back) / 2
                pick = torch.as_tensor(chans, device=dev)
                if repeat_factor(s.shape[0], n_bins) > 1:
                    repeated[h] = repeat_factor(s.shape[0], n_bins)
                pred[k][:, tracks] = to_bins(s[:, pick].cpu().numpy(), n_bins)
                for side, one in zip(apart, (fwd[h], back)):
                    apart[side][k][:, tracks] = to_bins(one[:, pick].cpu().numpy(), n_bins)
            if k % 16 == 0:
                print(f"{label}: window {k + 1}/{win.height}, {time.time() - t0:.0f} s", flush=True)
        np.save(out / f"{name}.npy", pred)
        for side, one in apart.items():
            np.save(out / f"{name}__{side}.npy", one)
        (out / f"{name}.json").write_text(json.dumps(dict(
            label=label, checkpoint=Path(where).name, run=Path(where).parent.name, step=int(state.get("step", -1)),
            context=context, chunk=opts["chunk"], both_strands=opts["both"], strands_apart=sorted(apart),
            windows=win.height, map=m["map"], bin=bin_size, repeated=repeated,
            **({"requirements": opts["requirements"], "verified": evidence} if evidence else {}),
            units=f"signal per {bin_size}-base bin, the stores' own units", seconds=round(time.time() - t0, 1),
            commit=((state.get("run_record") or {}).get("source") or {}).get("commit")), indent=1))
        print(f"{label}: {win.height} windows in {time.time() - t0:.0f} s -> {out / name}.npy", flush=True)
        del model
        torch.cuda.empty_cache() if dev.type == "cuda" else None


if __name__ == "__main__":
    main(sys.argv[1:])
