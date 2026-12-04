"""What kind of sample is behind each channel of a track store: tissue, primary cell, cell line, cancer line, stem
cell, differentiated cells, organoid. Written beside the store as ``sample-kinds.json`` ({channel id: kind}); the
store's own record is not touched (a training run checks it against its checkpoint).

    uv run python scripts/kron_dna/sample_kinds.py fetch EXPERIMENTS.json
    uv run python scripts/kron_dna/sample_kinds.py annotate EXPERIMENTS.json STORE [STORE ...]

``fetch`` asks ENCODE once for every released experiment's sample type (``biosample_ontology.classification``) and
cell categories (``cell_slims``). ``annotate`` gives each channel the kind of its experiment (the channel's
``experiment`` field, an ENCODE accession); a channel whose experiment ENCODE does not know is ``unknown`` and is
counted in the printed line. A cell line is a cancer line when ENCODE lists it under "cancer cell", a stem cell
line when under a stem-cell category; ENCODE has no field that says "cancer", so this is its ontology's word.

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


if __name__ == "__main__":
    app()
