"""What each run trained on, read from its launch records: genomes, track stores and the track losses.

    uv run python scripts/kron_dna/run_corpus.py OUT.json OUT.md LABEL=RUN_DIR [LABEL=RUN_DIR ...]

A run directory holds ``run_record.json`` (its latest launch) and ``run_record.step<N>.json`` (earlier launches, kept
at each restart). Per launch of each run, in order of its start step: when it was written, the code commit, how many
genomes it drew from by role (and their names, in the JSON), the loss and target transform of the NTv3 track head, and
per further head the store it read (the last part of its path, which carries the build: ``rnaseq-stranded-v3-bin32``),
its channels and how many further genomes' stores it had. Nothing is inferred: a field a record lacks is ``null``.
Paths are cut to their last part so the output names no machine.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def launch(rec: dict) -> dict:
    """The facts of one launch record."""
    g = rec.get("genomes") or []
    o = rec.get("options") or {}
    stores = ((rec.get("xheads") or {}).get("stores")) or {}
    init = rec.get("init_from") or {}
    return dict(
        start_step=rec.get("started_at_step"), written=rec.get("written"),
        commit=((rec.get("source") or {}).get("commit") or "")[:7] or None,
        init_from=dict(run=Path(init["path"]).parent.name, step=init.get("step")) if init.get("path") else None,
        genomes=len(g), genomes_by_role=dict(Counter(str(x.get("role")) for x in g)),
        genome_names=sorted(str(x.get("name")) for x in g),
        genome_file=Path(o["genome_file"]).name if o.get("genome_file") else None,
        track_head=dict(loss=o.get("ntv3_loss"), target=o.get("ntv3_target"), weight=o.get("ntv3_weight"),
                        assays=o.get("ntv3_assays"), store=Path(o["ntv3_dir"]).name if o.get("ntv3_dir") else None),
        latent_weight=o.get("jepa_weight"),
        heads={n: dict(store=Path(str(e.get("path", ""))).name or None, channels=len(e.get("ids") or []),
                       further_genomes=len(e.get("species") or {})) for n, e in stores.items()})


def launches(run: Path) -> list[dict]:
    """Every launch of the run, by start step (the latest record last among equals)."""
    files = sorted(run.glob("run_record.step*.json")) + [run / "run_record.json"]
    out = [launch(json.loads(f.read_text())) | dict(record=f.name) for f in files if f.exists()]
    return sorted(out, key=lambda r: (r["start_step"] if r["start_step"] is not None else -1))


def table(runs: dict) -> str:
    lines = ["| Run | From step | Written | Code | Genomes (by role) | Track head: loss, target | Head stores that changed |",
             "|---|---|---|---|---|---|---|"]
    for label, ls in runs.items():
        prev = {}
        for r in ls:
            roles = ", ".join(f"{v} {k}" for k, v in sorted(r["genomes_by_role"].items()))
            now = {n: h["store"] for n, h in r["heads"].items()}
            moved = [f"{n}: {s}" for n, s in now.items() if prev.get(n) != s]
            th = r["track_head"]
            lines.append(f"| {label} | {r['start_step']} | {(r['written'] or '')[:10]} | {r['commit']} | {r['genomes']} ({roles}) | "
                         f"{th['loss']}, {th['target']} | {'; '.join(moved) if prev else f'{len(now)} heads, see JSON'} |")
            prev = now
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> None:
    out_json, out_md, specs = Path(argv[0]), Path(argv[1]), argv[2:]
    runs = {s.partition("=")[0]: launches(Path(s.partition("=")[2])) for s in specs}
    out_json.write_text(json.dumps(runs, indent=1))
    out_md.write_text(table(runs))
    for label, ls in runs.items():
        print(f"{label}: {len(ls)} launches; genomes {[r['genomes'] for r in ls]}")


if __name__ == "__main__":
    main(sys.argv[1:])
