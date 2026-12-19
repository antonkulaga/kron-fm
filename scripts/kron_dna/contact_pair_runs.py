"""Two contact-head runs compared window by window, which is the only form that settles which store is better.

    uv run python scripts/kron_dna/contact_pair_runs.py A.json B.json OUT.json

``contact_head_train.py`` reports each run's ranking with its own interval over windows. **Two separate
intervals can overlap while the paired difference is well resolved** (astra, 651956421), because the windows
are the same in both runs and most of the spread is the window, not the store. So the comparison resamples
the windows **once** and scores both runs on the same draw, as ``track_pair_ci.py`` does for track heads.

Runs are matched on the window's layout offset, not on position in the list: two stores drop different
windows, and a positional pairing would silently compare different places in the genome. A window only one
run scored is left out and counted.

Reported overall and for each band of separations the two runs share.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def paired(a_at: list[int], a_val: list[float], b_at: list[int], b_val: list[float]
           ) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """The values of the two runs on the windows both scored, in one order, with those windows."""
    b = dict(zip(b_at, b_val))
    at = [w for w in a_at if w in b]
    first = dict(zip(a_at, a_val))
    return (np.array([first[w] for w in at], dtype=np.float64),
            np.array([b[w] for w in at], dtype=np.float64), at)


def difference(a: np.ndarray, b: np.ndarray, draws: int = 2000, seed: int = 0) -> dict:
    """``a - b`` with a paired bootstrap over windows: the same resampled windows score both runs."""
    if a.size == 0:
        return dict(windows=0, difference=float("nan"), ci95=[float("nan")] * 2,
                    share_of_draws_a_ahead=float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(draws, a.size))
    d = a[idx].mean(1) - b[idx].mean(1)
    return dict(windows=int(a.size), a=float(a.mean()), b=float(b.mean()),
                difference=float((a - b).mean()),
                ci95=[float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                share_of_draws_a_ahead=float((d > 0).mean()))


def bands_shared(a: dict, b: dict) -> list[tuple[dict, dict]]:
    """The bands both runs report, matched on the separation in bases rather than on the diagonal, since the
    two stores number their diagonals differently."""
    by_b = {(r["first_bases"], r["last_bases"]): r for r in b.get("ranking_by_separation", [])}
    out = []
    for r in a.get("ranking_by_separation", []):
        k = (r["first_bases"], r["last_bases"])
        if k in by_b:
            out.append((r, by_b[k]))
    return out


def main(argv: list[str]) -> None:
    a_path, b_path, out_json = Path(argv[0]), Path(argv[1]), Path(argv[2])
    a, b = json.loads(a_path.read_text()), json.loads(b_path.read_text())
    name_a, name_b = a.get("stores", a_path.stem), b.get("stores", b_path.stem)
    print(f"{name_a} against {name_b}, paired over the windows both scored")

    va, vb, at = paired(a["held_out_window_at"], a["ranking_per_window"],
                        b["held_out_window_at"], b["ranking_per_window"])
    overall = difference(va, vb)
    dropped = len(a["held_out_window_at"]) - len(at)
    print(f"ranking, every separation each store covers: {overall['a']:.4f} against {overall['b']:.4f}, "
          f"difference {overall['difference']:+.4f} [{overall['ci95'][0]:+.4f}, {overall['ci95'][1]:+.4f}] "
          f"over {overall['windows']} windows"
          + (f"; {dropped} window(s) only one run scored" if dropped else ""))
    print("  (the stores cover different separations here, so this is not the resolution comparison)")

    rows = []
    for ra, rb in bands_shared(a, b):
        wa, wb, _ = paired(ra["window_at"], ra["per_window"], rb["window_at"], rb["per_window"])
        d = difference(wa, wb)
        d.update(first_bases=ra["first_bases"], last_bases=ra["last_bases"])
        rows.append(d)
        print(f"  {ra['first_bases'] / 1e6:5.2f}-{ra['last_bases'] / 1e6:5.2f} Mb apart: "
              f"{d['a']:.4f} against {d['b']:.4f}, difference {d['difference']:+.4f} "
              f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}], ahead in {d['share_of_draws_a_ahead']:.1%} of draws")

    out_json.write_text(json.dumps(dict(
        a=dict(file=a_path.name, stores=name_a, cell=a.get("cell")),
        b=dict(file=b_path.name, stores=name_b, cell=b.get("cell")),
        windows_only_one_run_scored=dropped, overall_ranking=overall, by_separation=rows,
        note="Paired over the window's layout offset; the same resampled windows score both runs. Two "
             "separate intervals can overlap while the paired difference is resolved, so the paired form "
             "is the one that answers which store trains a better head."), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
