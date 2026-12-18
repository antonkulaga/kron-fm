"""Our per-profile methylation scores against another model's published per-profile table, paired profile by profile.

    uv run python scripts/kron_dna/cpg_vs_published.py REPORT.json TABLE.tsv OUT.json OUT.md
        --model LABEL [--model LABEL ...] --id-column NAME[,NAME...] --score-column NAME [--published LABEL]
        [--draws 2000] [--seed 0]

``REPORT.json`` is what ``cpg_bench.py report`` writes: ``profile_ids`` and, per model, its
``within_profile_per_profile`` in that order. ``TABLE.tsv`` is the other model's own table, one row per profile,
with columns naming the profile and a column holding its score. The two are joined by the profile's name, built
from one or more of the table's columns; a name in the table and not in the report is left out and counted, and a
name the table repeats is refused, since it would make the join pick a row at random.

The difference is ours minus theirs per profile, and the interval resamples profiles with replacement. **It says
how much the difference depends on which profiles were drawn, and nothing else**: the two sides were scored by
their own authors, on their own site lists and their own code, so a difference here is not the outcome of one
measurement made the same way on both. It is a paired reading of two published numbers, which is more than
comparing two means and less than a benchmark.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import typer


def read_table(path: Path, id_column: str, score_column: str) -> dict[str, float]:
    """``{profile name: score}`` from a tab-separated table; a row whose score is not a number is left out.

    ``id_column`` may name several columns, comma separated, whose values are joined by a space: one column is
    not always a key. Wreath's table has two rows called ``HepG2``, from Encode and from GSE46644, with scores
    0.634 and 0.593, and our own profile ids are the source and the name together for the same reason.
    """
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows:
        raise ValueError(f"{path}: no rows")
    cols = [c.strip() for c in id_column.split(",") if c.strip()]
    if not cols:
        raise ValueError("--id-column names no column")
    for col in (*cols, score_column):
        if col not in rows[0]:
            raise ValueError(f"{path}: no column {col!r}; it has {sorted(rows[0])}")
    out: dict[str, float] = {}
    for r in rows:
        name = " ".join(str(r[c]).strip() for c in cols)
        try:
            v = float(str(r[score_column]).strip())
        except ValueError:
            continue
        if name in out:
            raise ValueError(f"{path}: profile {name!r} appears twice")
        out[name] = v
    return out


def pair(ids: list[str], ours: list, theirs: dict[str, float]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """``(ours, theirs, missing)`` as arrays over the report's profiles in its order; a profile the table does not
    name, or either side scores as NaN, is NaN in both arrays and, when the table lacks it, named in ``missing``."""
    a = np.array([np.nan if v is None else float(v) for v in ours], dtype=np.float64)
    b = np.array([theirs.get(i, np.nan) for i in ids], dtype=np.float64)
    missing = [i for i in ids if i not in theirs]
    ok = np.isfinite(a) & np.isfinite(b)
    return np.where(ok, a, np.nan), np.where(ok, b, np.nan), missing


def compare(a: np.ndarray, b: np.ndarray, draws: int = 2000, seed: int = 0) -> dict:
    """Both means, their paired difference, and the difference's interval from resampling profiles."""
    ok = np.flatnonzero(np.isfinite(a) & np.isfinite(b))
    d = a[ok] - b[ok]
    rng = np.random.default_rng(seed)
    m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)]) if len(d) > 1 else np.array([])
    return dict(profiles=int(len(ok)), ours=float(a[ok].mean()), theirs=float(b[ok].mean()),
                ours_minus_theirs=float(d.mean()),
                ci95=[float(np.quantile(m, .025)), float(np.quantile(m, .975))] if len(m) else [None, None],
                ours_ahead=int((d > 0).sum()), theirs_ahead=int((d < 0).sum()))


def main(report: Path, table: Path, out_json: Path, out_md: Path, model: list[str] = typer.Option(...),
         id_column: str = typer.Option(...), score_column: str = typer.Option(...),
         published: str = "published", draws: int = 2000, seed: int = 0) -> None:
    rep = json.loads(report.read_text())
    ids = [str(i) for i in rep["profile_ids"]]
    theirs = read_table(table, id_column, score_column)
    res = dict(report=str(report.name), table=str(table.name), published=published, draws=draws, seed=seed,
               score="within-profile Spearman, each side as its own authors computed it",
               interval="profiles resampled with replacement; it covers the draw of profiles and nothing else",
               profiles_in_report=len(ids), profiles_in_table=len(theirs), models={})
    lines = [f"| Model | Profiles | Ours ↑ | {published} ↑ | Ours minus {published} | 95% interval | Ours ahead on |",
             "|---|---|---|---|---|---|---|"]
    for label in model:
        if label not in rep["models"]:
            raise ValueError(f"{report}: no model {label!r}; it has {sorted(rep['models'])}")
        per = rep["models"][label].get("within_profile_per_profile")
        if per is None:
            raise ValueError(f"{report}: model {label!r} has no within_profile_per_profile (score it again)")
        a, b, missing = pair(ids, per, theirs)
        r = compare(a, b, draws, seed)
        r["profiles_not_in_table"] = missing
        r["per_profile"] = dict(ids=ids, ours=[None if not np.isfinite(v) else float(v) for v in a],
                                theirs=[None if not np.isfinite(v) else float(v) for v in b])
        res["models"][label] = r
        lo, hi = r["ci95"]
        lines.append(f"| {label} | {r['profiles']} | {r['ours']:.3f} | {r['theirs']:.3f} | "
                     f"{r['ours_minus_theirs']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {r['ours_ahead']} of {r['profiles']} |")
        typer.echo(f"{label}: ours {r['ours']:.3f} vs {published} {r['theirs']:.3f}: {r['ours_minus_theirs']:+.3f} "
                   f"[{lo:+.3f}, {hi:+.3f}] over {r['profiles']} profiles, ahead on {r['ours_ahead']}")
    out_json.write_text(json.dumps(res, indent=1))
    out_md.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    typer.run(main)
