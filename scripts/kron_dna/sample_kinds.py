"""What kind of sample is behind each channel of a track store: tissue, primary cell, cell line, cancer line, stem
cell, differentiated cells, organoid. Written beside the store as ``sample-kinds.json`` ({channel id: kind}); the
store's own record is not touched (a training run checks it against its checkpoint).

    uv run python scripts/kron_dna/sample_kinds.py fetch EXPERIMENTS.json
    uv run python scripts/kron_dna/sample_kinds.py annotate EXPERIMENTS.json STORE [STORE ...]
    uv run python scripts/kron_dna/sample_kinds.py scores RUN_DIR [--last 5] [--out TABLE.tsv]

``fetch`` asks ENCODE once for every released experiment's sample type (``biosample_ontology.classification``) and
cell categories (``cell_slims``). ``annotate`` gives each channel the kind of its experiment (the channel's
``experiment`` field, an ENCODE accession); a channel whose experiment ENCODE does not know is ``unknown`` and is
counted in the printed line. A cell line is a cancer line when ENCODE lists it under "cancer cell", a stem cell
line when under a stem-cell category; ENCODE has no field that says "cancer", so this is its ontology's word.

``scores`` reads a training run's held-out score of every channel (``xheads.csv``, written at each evaluation) and
its record of which store and channel ids each head has (``run_record.json``), and prints per head the mean score
of the channels of each kind, averaged over the last ``--last`` evaluations. It says how well each kind is predicted
by that run; whether cancer lines in training cost the tissues anything takes a second run trained without them.

Why: a model trained on a cancer line's tracks learns that line (its copy number, its silenced and overdriven
genes), not healthy tissue; reading such a channel for another species needs to know which it is (Anton, 3 Dec
2026). ``track_screen.py`` uses the same kinds for new stores.
"""
from __future__ import annotations

import json
import urllib.request
from collections import Counter
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)
URL = ("https://www.encodeproject.org/search/?type=Experiment&status=released&field=accession"
       "&field=biosample_ontology.classification&field=biosample_ontology.cell_slims"
       "&field=biosample_ontology.term_name&limit=all&format=json")
PLAIN = {"tissue": "tissue", "primary cell": "primary cell", "in vitro differentiated cells": "differentiated",
         "organoid": "organoid"}


def kind_of(classification: str | None, cell_slims: list[str] | None) -> str:
    """ENCODE's sample type and cell categories -> our kind (``unknown`` for what has no kind of tissue or cell:
    whole organisms, cell-free and technical samples, or nothing recorded)."""
    if classification in PLAIN:
        return PLAIN[classification]
    if classification == "cell line":
        slims = [s.lower() for s in (cell_slims or [])]
        if "cancer cell" in slims:
            return "cancer line"
        return "stem cell" if any("stem cell" in s for s in slims) else "cell line"
    return "unknown"


def kinds_by_experiment(graph: list[dict]) -> dict[str, str]:
    return {x["accession"]: kind_of(x.get("biosample_ontology", {}).get("classification"),
                                    x.get("biosample_ontology", {}).get("cell_slims")) for x in graph}


@app.command()
def fetch(out: Path) -> None:
    req = urllib.request.Request(URL, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out.write_bytes(r.read())
    typer.echo(f"{len(json.loads(out.read_text())['@graph']):,} experiments")


@app.command()
def annotate(experiments: Path, stores: list[Path]) -> None:
    by = kinds_by_experiment(json.loads(experiments.read_text())["@graph"])
    for s in stores:
        rec = s / "binned.json"
        if not rec.exists():
            typer.echo(f"{s}: no binned.json, skipped")
            continue
        kinds = {t["id"]: by.get(str(t.get("experiment") or "")[:11], "unknown") for t in json.loads(rec.read_text())["tracks"]}
        (s / "sample-kinds.json").write_text(json.dumps(kinds, indent=0))
        typer.echo(f"{s.parent.name}/{s.name}: " + ", ".join(f"{k} {n}" for k, n in Counter(kinds.values()).most_common()))


def by_kind(scores: list[float], ids: list[str], kinds: dict[str, str]) -> dict[str, tuple[int, float]]:
    """{kind: (channels scored, their mean)} for one head: ``scores[i]`` is the score of channel ``ids[i]``; scores
    past the ids (channels of other genomes on the same head) and NaN (not scored) are left out."""
    got: dict[str, list[float]] = {}
    for i, v in zip(ids, scores):
        if v == v:
            got.setdefault(kinds.get(i, "unknown"), []).append(v)
    return {k: (len(v), sum(v) / len(v)) for k, v in got.items()}


@app.command()
def scores(run: Path, last: int = 5, out: Path = typer.Option(None, help="also write the table here, tab separated")) -> None:
    stores = json.loads((run / "run_record.json").read_text())["xheads"]["stores"]
    rows: dict[str, list[tuple[int, str, list[float]]]] = {}
    for line in (run / "xheads.csv").read_text().splitlines()[1:]:
        p = line.split(",")
        rows.setdefault(p[1], []).append((int(p[0]), p[8], [float(x) for x in p[11].split()]))
    table = []
    for head, r in rows.items():
        st = stores.get(head)
        side = Path(st["path"]) / "sample-kinds.json" if st else None
        if side is None or not side.exists():
            continue
        r = sorted(r)[-last:]
        n = min(len(x[2]) for x in r)
        mean = []
        for i in range(n):
            v = [x[2][i] for x in r if x[2][i] == x[2][i]]
            mean.append(sum(v) / len(v) if v else float("nan"))
        for kind, (k, m) in sorted(by_kind(mean, st["ids"], json.loads(side.read_text())).items()):
            table.append((head, r[-1][1], r[-1][0], kind, k, m))
    text = "head\tmetric\tstep\tkind\tchannels\tmean\n" + "".join(
        f"{h}\t{m}\t{s}\t{k}\t{n}\t{v:.4f}\n" for h, m, s, k, n, v in table)
    typer.echo(text, nl=False)
    if out:
        out.write_text(text)


if __name__ == "__main__":
    app()
