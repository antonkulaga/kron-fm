"""The sample annotation of every channel, written beside each track store as ``samples.json``.

    uv run python scripts/kron_dna/store_samples.py ANNOTATED.tsv TRACKS_ROOT OUT.tsv [--write] [--only GENOME/STORE]

A store's record names a channel by accession, assay, target and tissue name; the donor, sex, age, life stage,
treatment, genetic modification, disease and the source's own quality flags are in the annotated experiment table
(``sample_annotation.py``). This joins the two, per channel, by genome and experiment (``track_inventory``'s key, so
both strands and the multiply-placed twin of a channel get their experiment's row), and with ``--write`` puts the
result in the store as ``samples.json``. The store's record is not touched, so its identity for a resumed head is
unchanged: a sidecar, read by whoever wants to condition on a sample or to split by donor.

``samples.json``: ``channels``, one entry per channel id in the record's order with the fields of ``FIELDS`` (empty
where the table has none), ``annotated`` (channels with a table row), ``record_sha256`` (the record this was joined
to: a reader checks it), ``table_md5``. ``OUT.tsv``: one line per store with how many channels have a row, a donor,
a sex, an age, a condition, and how many are no measurement.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import typer

FIELDS = ("experiment", "source", "measured", "role", "condition", "species", "biosample_term", "biosample_term_id",
          "biosample_class", "donors", "n_donors", "sex", "age", "age_units", "life_stage", "health_status", "ethnicity",
          "strain", "treatment", "genetic_modification", "disease", "encode_experiment", "encode_assay", "encode_status",
          "encode_audit_error", "encode_audit_not_compliant", "replication_type")
RECORDS = ("binned.json", "dense.json", "methyl.json", "cpg.json", "values.json")


def inventory_module():
    spec = importlib.util.spec_from_file_location("track_inventory", Path(__file__).with_name("track_inventory.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def channel_rows(record: dict, genome: str, table: dict, key) -> list[dict]:
    """One entry per channel of ``record``: its id and the ``FIELDS`` of the table row of its experiment on this
    genome (``table``: (genome, experiment) -> rows; a row of the channel's own assay is preferred where an
    experiment name serves two assays). A channel without a row keeps its id and experiment and empty fields."""
    ids = list(record.get("ids") or [])
    tracks = record.get("tracks") or [{} for _ in ids]
    assays = record.get("assays") or []
    out = []
    for k, (i, t) in enumerate(zip(ids, tracks)):
        e = key(dict(t, id=t.get("id") or i))
        rows = table.get((genome, e)) or []
        assay = t.get("assay") or (assays[k] if k < len(assays) else "")
        row = next((r for r in rows if r.get("assay") == assay), rows[0] if rows else {})
        out.append({"id": i, **{f: row.get(f, "") for f in FIELDS}, "experiment": e, "annotated": bool(row)})
    return out


def summary(store: str, genome: str, kind: str, channels: list[dict]) -> dict:
    has = lambda f: sum(1 for c in channels if c[f] and set(c[f].split(",")) != {"unknown"})
    return dict(genome=genome, store=store, record=kind, channels=len(channels),
                annotated=sum(c["annotated"] for c in channels), donor=has("donors"), sex=has("sex"), age=has("age"),
                life_stage=has("life_stage"), condition=has("condition"),
                not_measured=sum(1 for c in channels if c["measured"].startswith("no")),
                control=sum(1 for c in channels if c["role"] == "control"),
                source_error_flag=has("encode_audit_error"))


def main(annotated: Path, tracks: Path, out: Path, write: bool = False,
         only: str = typer.Option("", help="GENOME/STORE: that store alone")) -> None:
    key = inventory_module().experiment_key
    table: dict = {}
    with annotated.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            table.setdefault((r["genome"], r["experiment"]), []).append(r)
    table_md5 = hashlib.md5(annotated.read_bytes()).hexdigest()
    lines = []
    for g in sorted(x for x in tracks.iterdir() if x.is_dir()):
        for s in sorted(x for x in g.iterdir() if x.is_dir()):
            if only and only != f"{g.name}/{s.name}":
                continue
            kind = next((r for r in RECORDS if (s / r).is_file()), None)
            if kind is None:
                continue
            raw = (s / kind).read_bytes()
            try:
                record = json.loads(raw)
            except ValueError:
                continue
            if not record.get("ids"):
                continue
            channels = channel_rows(record, g.name, table, key)
            lines.append(summary(s.name, g.name, kind, channels))
            if write:
                (s / "samples.json").write_text(json.dumps(dict(
                    written=time.strftime("%Y-%m-%dT%H:%M:%S%z"), table=str(annotated), table_md5=table_md5,
                    record=kind, record_sha256=hashlib.sha256(raw).hexdigest(),
                    annotated=lines[-1]["annotated"], fields=list(FIELDS),
                    channels=[{k: v for k, v in c.items() if k != "annotated"} for c in channels]), indent=0))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lines[0]), delimiter="\t")
        w.writeheader()
        w.writerows(lines)
    tot = {k: sum(x[k] for x in lines) for k in lines[0] if isinstance(lines[0][k], int)}
    print(f"{len(lines)} stores{' written' if write else ''}: " + ", ".join(f"{k} {v:,}" for k, v in tot.items()), file=sys.stderr)


if __name__ == "__main__":
    typer.run(main)
