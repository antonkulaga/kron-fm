"""A per-base track benchmark scored from a model's binned heads, for models that have no head of the benchmark's own.

    uv run python scripts/kron_dna/track_bench_map.py WINDOWS.csv MAP.json OUT_DIR LABEL=CHECKPOINT [...]
        [--context 1048576] [--chunk 131072] [--one-strand] [--strands-apart] [--requirements REQUIREMENTS.json]
        [--repeat-channel off|auto|on]

Use ``--requirements`` to enforce per-track source files, expected heads, recorded updates and pair
eligibility before inference. Maps can embed these checks as ``requirements``. An explicit conflicting
file is refused. See kron_dna.track_requirements for the format and the offline check.

``WINDOWS.csv``: rows of 131,072-base windows (``chrom``, ``start``, ``end``, 0-based half-open) on the primary
genome. ``MAP.json``: ``{"genome", "tracks": n, "map": [{"track": k, "head": NAME, "channel": c, "id": ...}, ...]}``:
benchmark track ``k`` is channel ``c`` of the checkpoint's head ``NAME`` (the same experiment in that head's store).
A checkpoint whose run record lists another id at that channel is refused.

Each window is read in the middle of ``--context`` bases (the flank a multiple of 128, so 128-base bins counted from
the window start are the model's cells), on both strands unless ``--one-strand`` (the reverse complement's output
reversed, each channel taken from its strand partner, the two averaged as signal). A head's output per cell of its
bin is turned into signal in the store's own units (:func:`kron_dna.xheads.signal_of`, then expm1) and averaged over
each 128-base bin. Writes ``OUT_DIR/pred_128bp_<LABEL>__ctx<context>.npy`` float32 ``[windows, 1024, tracks]`` (NaN
for a track the map lacks) and ``<the same>.json`` (checkpoint, step, map, settings): the form
``track_pair_ci.py`` and the benchmark's own scorer read.

``--strands-apart`` also writes the two predictions that are averaged, each in the same form and against the same
targets: ``<the same>__forward.npy`` (the window as it is) and ``<the same>__reverse.npy`` (the reverse complement's
output, reversed, each channel taken from its strand partner). In the reverse file a track of the plus strand is
what the head's minus-strand channel predicted, and the other way round: scoring the two files apart tells a weak
channel from a weak strand of the DNA.

``--repeat-channel`` (default ``off``: base codes only, as every score before this option was taken): ``on`` feeds
the model the repeat channel ``genome-train --repeat-channel`` trains with, the genome's ``repeat.u8`` (1 = soft-masked
base; it lies beside the ``bases.u8`` the windows are read from, at the same offsets) for the window and its flanks,
0 outside every contig, read and laid into the model's input by the functions training uses
(:mod:`kron_dna.repeat_channel`); for the reverse complement the flags are reversed, as training reverses them.
``auto`` is ``on`` for a checkpoint whose run record lists the channel among its inputs and ``off`` for any other.
``on`` refuses a checkpoint with no such input channel and a genome with no ``repeat.u8``. The predictions' JSON
then says ``repeat_channel: true`` (the key is absent when the channel was not fed); the file names do not change,
so give such a run a label of its own.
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
    """A head's signal ``[n * cells, T]`` at cells finer than 128 bases (or ``[cells, T]``) as the mean per 128-base
    bin ``[cells, T]``."""
    if signal.shape[0] % cells:
        raise ValueError(f"{signal.shape[0]} cells per window are no multiple of {cells}")
    return signal.reshape(cells, signal.shape[0] // cells, signal.shape[1]).mean(1)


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


def feeds_repeat(mode: str, n_in_extra: int, record: dict | None, label: str) -> bool:
    """Whether ``--repeat-channel MODE`` feeds this checkpoint the channel. ``record``: its run record, whose
    ``input_channels`` names ``repeat`` when ``genome-train --repeat-channel`` trained it. ``on`` for a model without
    the reserved input channel is refused; ``on`` for one that has it but whose record does not name it is allowed
    (the record may predate the registry) and said aloud."""
    from kron_dna import genome as G

    if mode not in ("off", "auto", "on"):
        raise SystemExit(f"--repeat-channel takes off, auto or on, not {mode!r}")
    trained = "repeat" in ((record or {}).get("input_channels") or {})
    if mode == "off" or (mode == "auto" and not trained):
        return False
    if n_in_extra <= G.EXTRA_INPUT_CHANNELS["repeat"]:
        raise SystemExit(f"{label}: --repeat-channel {mode}, but the checkpoint has no repeat input channel "
                         f"(n_in_extra = {n_in_extra}): score it with --repeat-channel off")
    if not trained:
        print(f"{label}: --repeat-channel on, but the run record does not list the repeat channel among the inputs "
              f"it was trained with", flush=True)
    return True


def main(argv: list[str]) -> None:
    import polars as pl
    import torch
    import torch.nn.functional as F

    from kron_core.paths import interim_dir
    from kron_dna import evalkit as EK
    from kron_dna import genome as G
    from kron_dna import repeat_channel as RC
    from kron_dna import xheads as X

    opts = dict(context=1048576, chunk=131072, both=True, device="cuda", dtype="bf16", repeat="off")
    pos = []
    while argv:
        a = argv.pop(0)
        if a == "--context":
            opts["context"] = int(argv.pop(0))
        elif a == "--chunk":
            opts["chunk"] = int(argv.pop(0))
        elif a == "--one-strand":
            opts["both"] = False
        elif a == "--strands-apart":
            opts["apart"] = True
        elif a == "--requirements":
            opts["requirements"] = Path(argv.pop(0))
        elif a == "--repeat-channel":
            opts["repeat"] = argv.pop(0)
        elif a == "--device":
            opts["device"] = argv.pop(0)
        else:
            pos.append(a)
    windows, map_file, out, checkpoints = Path(pos[0]), Path(pos[1]), Path(pos[2]), pos[3:]
    if opts.get("apart") and not opts["both"]:
        raise SystemExit("--strands-apart needs both strands: drop --one-strand")
    if opts["repeat"] not in ("off", "auto", "on"):
        raise SystemExit(f"--repeat-channel takes off, auto or on, not {opts['repeat']!r}")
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
    context = opts["context"]
    if context < WIN or (context - WIN) % (2 * BIN):
        raise SystemExit(f"--context must be {WIN} plus a multiple of {2 * BIN}")
    src = interim_dir("genome", m["genome"])
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    contigs = pl.read_parquet(src / "contigs.parquet")
    dev, flank = torch.device(opts["device"]), (context - WIN) // 2
    out.mkdir(parents=True, exist_ok=True)
    rep = None                                                     # the genome's repeat.u8, opened when first fed
    for item in checkpoints:
        label, where = item.split("=", 1)
        name = f"pred_128bp_{label}__ctx{context}"
        if (out / f"{name}.npy").exists():
            raise SystemExit(f"{out / name}.npy exists; choose another label")
        model, state = G.load_checkpoint(where)
        fed = feeds_repeat(opts["repeat"], model.config.n_in_extra, state.get("run_record"), label)
        if fed and rep is None:
            rep = RC.open_flags(src, len(bases))
            if rep is None:
                raise SystemExit(f"--repeat-channel {opts['repeat']}: {src} has no {RC.FILE} "
                                 f"(scripts/kron_dna/prep_repeat.py builds it)")
        print(f"{label}: repeat channel {'fed from ' + RC.FILE if fed else 'not fed (zeros)'} "
              f"(--repeat-channel {opts['repeat']})", flush=True)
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
        pred = np.full((win.height, WIN // BIN, int(m["tracks"])), np.nan, dtype=np.float32)
        apart = {k: pred.copy() for k in ("forward", "reverse")} if opts.get("apart") else {}
        t0 = time.time()

        def run(codes: np.ndarray, flags: np.ndarray | None = None) -> dict:   # head -> [cells, T] signal in the
            seq = torch.from_numpy(codes).to(dev)                              # store's units; flags: repeat.u8
            extra = (None if flags is None
                     else RC.extra_input(torch.from_numpy(flags)[None], model.config.n_in_extra, dev))
            seg = torch.zeros(1, context // unit, dtype=torch.long, device=dev)
            ctx = torch.zeros(1, dtype=torch.long, device=dev) if model.config.n_contexts > 0 else None
            with torch.no_grad(), EK.autocast(dev, opts["dtype"]):
                if opts["chunk"]:
                    EK.forward_capped(model, seq, ctx, (flank, flank + WIN), opts["chunk"],
                                      **({} if extra is None else {"extra": extra[0]}))
                else:
                    model(seq[None], seg, ctx, **({} if extra is None else {"extra": extra}))
            res = {}
            for h in heads:
                p = model.last_x[h][0].float()[:, :len(stores[h].ids)]
                res[h] = torch.expm1(X.signal_of(F.softplus(p), consts[h][1], consts[h][2]))
            return res

        for k, r in enumerate(win.iter_rows(named=True)):
            codes = TB.X_codes(contigs, bases, r["chrom"], r["start"] - flank, r["end"] + flank)
            flags = RC.window_flags(contigs, rep, r["chrom"], r["start"] - flank, r["end"] + flank) if fed else None
            fwd = run(codes, flags)                                # the other strand: bases complemented and
            rev = run(G.reverse_complement(codes),                 # reversed, the flags reversed only
                      None if flags is None else flags[::-1].copy()) if opts["both"] else None
            for h, (tracks, chans) in heads.items():
                back = None if rev is None else rev[h].flip(0)[:, swap[h]]     # the reverse pass on the window's own axes
                s = fwd[h] if back is None else (fwd[h] + back) / 2
                pick = torch.as_tensor(chans, device=dev)
                pred[k][:, tracks] = to_bins(s[:, pick].cpu().numpy())
                for side, one in zip(apart, (fwd[h], back)):
                    apart[side][k][:, tracks] = to_bins(one[:, pick].cpu().numpy())
            if k % 16 == 0:
                print(f"{label}: window {k + 1}/{win.height}, {time.time() - t0:.0f} s", flush=True)
        np.save(out / f"{name}.npy", pred)
        for side, one in apart.items():
            np.save(out / f"{name}__{side}.npy", one)
        (out / f"{name}.json").write_text(json.dumps(dict(
            label=label, checkpoint=Path(where).name, run=Path(where).parent.name, step=int(state.get("step", -1)),
            context=context, chunk=opts["chunk"], both_strands=opts["both"], strands_apart=sorted(apart),
            windows=win.height, map=m["map"],
            **({"repeat_channel": True, "repeat_channel_option": opts["repeat"]} if fed else {}),
            **({"requirements": opts["requirements"], "verified": evidence} if evidence else {}),
            units="signal per 128-base bin, the stores' own units", seconds=round(time.time() - t0, 1),
            commit=((state.get("run_record") or {}).get("source") or {}).get("commit")), indent=1))
        print(f"{label}: {win.height} windows in {time.time() - t0:.0f} s -> {out / name}.npy", flush=True)
        del model
        torch.cuda.empty_cache() if dev.type == "cuda" else None


if __name__ == "__main__":
    main(sys.argv[1:])
