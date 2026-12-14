"""A parity fixture for an app that runs the streaming age graph (``stream.onnx``) on a watch's PPG.

The app and this reference read the same raw input, apply the same recipe and feed the same graph, and the
fixture records what must come out after every 30 s window: the quality gate's verdict, the pool count, and
the age from the float32 and the int8 graph. Two accepted windows with a refused one between them check
the two rules an app most easily gets wrong: a refused window leaves the pool untouched, and the layer
memory (not the pool) is zeroed at each window's start.

Input is either a synthetic pulse built from a seed (reproducible from this file alone) or a stretch of a
public recording (GalaxyPPG, Galaxy Watch5 green PPG at 25 Hz, CC BY 4.0) named by participant and start.
The raw samples are written next to the fixture, so the app replays the exact numbers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from kron_ppg.signal import prepare_signal, quality, robust_scale

GATE_MIN_PERIODICITY = 0.35
GATE_MAX_ABS = 20.0


def synthetic_raw(seconds: float = 90.0, fs: float = 25.0, seed: int = 7, noisy: tuple[float, float] = (30.0, 60.0)
                  ) -> np.ndarray:
    """A watch-like raw green PPG: a 68 bpm pulse with a dicrotic wave, baseline drift and sensor noise,
    on the SDK's sign (the value falls as blood volume rises), with ``noisy`` seconds replaced by motion-like
    noise so that window fails the gate."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    phase = (t * 68.0 / 60.0) % 1.0
    pulse = np.exp(-((phase - 0.2) / 0.07) ** 2) + 0.35 * np.exp(-((phase - 0.5) / 0.08) ** 2)
    x = 2000.0 * pulse + 300.0 * np.sin(2 * np.pi * 0.1 * t) + 40.0 * rng.standard_normal(len(t))
    a, b = int(noisy[0] * fs), int(noisy[1] * fs)
    x[a:b] = 3000.0 * rng.standard_normal(b - a)
    return 1_000_000.0 - x


def recipe_windows(raw: np.ndarray, fs: float, sample_rate: float = 25.0, window_s: float = 30.0,
                   invert: bool = True) -> list[dict]:
    """The app's recipe over consecutive ``window_s`` windows: invert the SDK's green PPG, fill gaps,
    band-pass 0.5-8 Hz, resample, cut, robust-scale, gate. Each window: its scaled samples and the verdict."""
    x = -raw if invert else raw
    y, valid = prepare_signal(np.asarray(x, dtype=np.float64), fs, sample_rate)
    n = int(round(window_s * sample_rate))
    out = []
    for k in range(len(y) // n):
        seg, ok = y[k * n:(k + 1) * n], valid[k * n:(k + 1) * n]
        scaled = robust_scale(seg).astype(np.float32)
        q = quality(scaled, sample_rate, GATE_MIN_PERIODICITY, max_abs=GATE_MAX_ABS)
        accepted = bool(q.ok and ok.all())
        reason = q.reason if ok.all() else "gap"
        out.append({"index": k, "start_s": k * window_s, "accepted": accepted, "reason": reason,
                    "periodicity": round(float(q.periodicity), 4), "samples": scaled})
    return out


def find_pattern(windows: list[dict], pattern: tuple[bool, ...] = (True, False, True)) -> int | None:
    """The first index where consecutive windows match ``pattern`` of gate verdicts."""
    verdicts = [w["accepted"] for w in windows]
    for i in range(len(verdicts) - len(pattern) + 1):
        if tuple(verdicts[i:i + len(pattern)]) == pattern:
            return i
    return None


def run_graph(path: Path, meta: dict, windows: list[dict]) -> list[dict]:
    """Feed the accepted windows chunk by chunk as the app does; the state after each window."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    shapes = meta["state_shapes"]
    names = [n for n in meta["inputs"] if n not in ("samples", "valid")]
    state = {n: np.zeros([1, *shapes[n]], np.float32) for n in names}
    chunk = int(meta["chunk_samples"])
    patches = chunk // int(meta["patch"])
    age = None
    after = []
    for w in windows:
        if w["accepted"]:
            for s in names:  # a new window: cold layer memory, the pool kept
                if not s.startswith("pool_"):
                    state[s] = np.zeros_like(state[s])
            x = w["samples"]
            for start in range(0, len(x), chunk):
                piece = np.zeros((1, chunk), np.float32)
                part = x[start:start + chunk]
                piece[0, :len(part)] = part
                valid = np.zeros((1, patches), bool)
                valid[0, :len(part) // int(meta["patch"])] = True
                age, *rest = session.run(None, {"samples": piece, "valid": valid, **state})
                state = dict(zip(names, rest))
        after.append({"pool_count": float(state["pool_count"].ravel()[0]),
                      "age": None if age is None else float(np.asarray(age).ravel()[0]),
                      "pool_sum_first4": [float(v) for v in state["pool_sum"].ravel()[:4]]})
    return after


def _recipe(recipe: str, invert: bool) -> str:
    if not invert:
        return "raw as is; " + recipe
    if recipe.lower().startswith("negate"):
        return recipe
    return "negate the SDK's green PPG (its value falls as blood volume rises); " + recipe


def build(onnx_dir: Path, raw: np.ndarray, fs: float, out: Path, source: dict, revision: str | None = None,
          invert: bool = True, integer: bool = False) -> dict:
    """Write ``fixture.json`` and ``raw.csv`` for the accepted-refused-accepted stretch of ``raw``."""
    if integer:  # the counts a watch store keeps: nearest whole number, ties to even
        raw = np.rint(np.asarray(raw, dtype=np.float64))
    meta = json.loads((onnx_dir / "stream.json").read_text())
    windows = recipe_windows(raw, fs, float(meta["sample_rate"]), invert=invert)
    first = find_pattern(windows)
    if first is None:
        raise ValueError(f"no accepted-refused-accepted run in {[w['accepted'] for w in windows]}")
    span = windows[first:first + 3]
    lo = int(round(span[0]["start_s"] * fs))
    hi = int(round((span[-1]["start_s"] + 30.0) * fs))
    # the recipe is run again on the cut stretch alone, as the app sees it from the stretch's first sample
    stretch = raw[lo:hi]
    span = recipe_windows(stretch, fs, float(meta["sample_rate"]), invert=invert)
    if [w["accepted"] for w in span] != [True, False, True]:
        raise ValueError(f"the cut stretch gates differently: {[w['accepted'] for w in span]}")
    graphs = {}
    for name in ("stream.onnx", "stream.int8.onnx"):
        graphs[name] = run_graph(onnx_dir / name, meta, span)
    out.mkdir(parents=True, exist_ok=True)
    if integer:
        np.savetxt(out / "raw.csv", stretch.astype(np.int64), fmt="%d", header="raw", comments="")
    else:
        np.savetxt(out / "raw.csv", stretch, fmt="%.6f", header="raw", comments="")
    record = {
        "what": "parity fixture: raw watch PPG -> recipe -> stream graph; expected state after each 30 s window",
        "source": {**source, "offset_s_in_source": lo / fs, "samples": int(len(stretch)), "fs_hz": fs},
        "raw_file": "raw.csv", "raw_kind": "whole counts (rounded, ties to even)" if integer else "floating point",
        "raw_sha256": hashlib.sha256((out / "raw.csv").read_bytes()).hexdigest(),
        "model_revision": revision,
        "graphs": {n: hashlib.sha256((onnx_dir / n).read_bytes()).hexdigest() for n in graphs},
        # the exported recipe already opens with the negation; add it only for a graph whose recipe does not
        "recipe": _recipe(meta.get("app", {}).get("recipe", ""), invert),
        "gate": {"min_periodicity": GATE_MIN_PERIODICITY, "max_abs": GATE_MAX_ABS},
        "windows": [{k: w[k] for k in ("index", "start_s", "accepted", "reason", "periodicity")}
                    | {"scaled_first8": [round(float(v), 5) for v in w["samples"][:8]],
                       "scaled_sha256_float32": hashlib.sha256(w["samples"].tobytes()).hexdigest(),
                       "fp32": graphs["stream.onnx"][i], "int8": graphs["stream.int8.onnx"][i]}
                    for i, w in enumerate(span)],
        "tolerances": {"scaled_samples_abs": 1e-3, "age_fp32_years_abs": 0.01, "age_int8_years_abs": 0.05,
                       "pool_count": "exact"},
    }
    (out / "fixture.json").write_text(json.dumps(record, indent=2) + "\n")
    np.save(out / "scaled_windows.npy", np.stack([w["samples"] for w in span]))
    return record


def galaxyppg_recording(folder: Path, subject: str) -> tuple[np.ndarray, float]:
    """One GalaxyPPG participant's raw Galaxy Watch green PPG, on the SDK's sign, at its own rate."""
    from kron_ppg.readers import read_galaxyppg

    for rec in read_galaxyppg(folder).recordings:
        if rec.subject == subject:
            return -np.asarray(rec.signal), float(rec.fs)  # the reader inverted it; give the app's raw sign
    raise KeyError(subject)


__all__ = ["build", "find_pattern", "galaxyppg_recording", "recipe_windows", "run_graph", "synthetic_raw"]
