"""Check claims about specific benchmark outputs before running track_bench_map.

For a CPU-only check, run
python -m kron_dna.track_requirements MAP.json RUN_RECORD.json STEP [REQUIREMENTS.json]
using the run's xheads.csv next to RUN_RECORD.json. Supply the requirements in
the map or as a separate file. For example, to require a fine
RNA output and the panel-specific histone source on the same checkpoint::

    {"ENCSR619DQO_P": {"head": "rna42rf", "min_updates": 1},
     "ENCSR863PSM": {"files": ["ENCFF840HTP", "ENCFF141CQY"]}}

Use {"eligible_pairs": true} to require a positive-weight pair for that output,
after the trainer's split and window filters. Eligibility does not establish a draw.
Updates are recorded at head level, not per channel. File IDs verify provenance,
not quantitative agreement with the benchmark. This check is for primary stores.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def pair_channels(record: dict, needed: set[str]) -> set[tuple[str, int]]:
    """Reuse the actual training filter. Avoid collecting unrelated channels repeatedly."""
    cfg = record.get("cf_pairs")
    if not needed or not cfg or cfg["weight"] <= 0:
        return set()
    from kron_dna.cfpairs import CfPairs

    stores = record["xheads"]["stores"]
    heads = {name: store["ids"] for name, store in stores.items() if name in needed}
    held = set(record["options"]["val_chroms"].split(","))
    rows = CfPairs([Path(p) for p in cfg["paths"]], heads, held, cfg["window"])
    return {(p.head, int(i)) for p in rows.pairs if p.head in needed for i in p.channels}


def check(entries: list[dict], record: dict, step: int, log: Path, requirements: dict) -> dict:
    if not isinstance(requirements, dict) or not requirements:
        raise ValueError("specify at least one benchmark track")
    mapped = {}
    for entry in entries:
        name = entry.get("benchmark_id")
        if name in requirements:
            if name in mapped:
                raise ValueError(f"{name}: ambiguous benchmark id")
            mapped[name] = entry
    missing = requirements.keys() - mapped.keys()
    if missing:
        raise ValueError(f"unmapped required tracks: {sorted(missing)}")
    for name, rule in requirements.items():
        if not isinstance(rule, dict) or not rule or rule.keys() - {"head", "files", "min_updates", "eligible_pairs"}:
            raise ValueError(f"{name}: invalid requirement")
        if "head" in rule and rule["head"] != mapped[name]["head"]:
            raise ValueError(f"{name}: expected head {rule['head']}, got {mapped[name]['head']}")
        if "min_updates" in rule and (type(rule["min_updates"]) is not int or rule["min_updates"] < 1):
            raise ValueError(f"{name}: min_updates must be a positive integer")
        if "eligible_pairs" in rule and rule["eligible_pairs"] is not True:
            raise ValueError(f"{name}: eligible_pairs must be true")
        if "files" in rule:
            files = rule["files"]
            if not isinstance(files, list) or not files or not all(isinstance(x, str) and x for x in files):
                raise ValueError(f"{name}: files must be a nonempty list of file IDs")
    updates = {}
    if any("min_updates" in r for r in requirements.values()):
        with log.open() as f:
            for row in csv.DictReader(f):
                if int(row["step"]) == step:
                    head, count = row["head"], int(row["updates"])
                    if updates.setdefault(head, count) != count:
                        raise ValueError(f"{head}: conflicting update counts at step {step}")
    required = {mapped[k]["head"] for k, r in requirements.items() if r.get("eligible_pairs")}
    eligible = pair_channels(record, required)
    loaded, evidence, problems = {}, {}, []
    for name, rule in requirements.items():
        entry = mapped[name]
        h, i = entry["head"], entry["channel"]
        store = record["xheads"]["stores"][h]
        if h not in loaded:
            raw = (Path(store["path"]) / "binned.json").read_bytes()
            if hashlib.sha256(raw).hexdigest() != store["record_sha256"]:
                raise ValueError(f"{h}: store metadata differs from checkpoint")
            loaded[h] = json.loads(raw)
        meta = loaded[h]
        if (type(i) is not int or not 0 <= i < len(store["ids"]) or
                store["ids"][i] != entry["id"] or meta["ids"][i] != entry["id"]):
            raise ValueError(f"{name}: channel ID differs from map")
        track = meta["tracks"][i]
        if track["id"] != entry["id"] or track["channel"] != i:
            raise ValueError(f"{name}: source metadata out of order")
        actual = track["file"].split("+")
        if "files" in rule and sorted(rule["files"]) != sorted(actual):
            problems.append(f"{name}: expected files {rule['files']}, got {actual}")
        if "min_updates" in rule and updates.get(h, -1) < rule["min_updates"]:
            problems.append(f"{name}: {h} updates at step {step}: {updates.get(h, 'missing')}, need {rule['min_updates']}")
        if rule.get("eligible_pairs") and (h, i) not in eligible:
            problems.append(f"{name}: no eligible training pairs for {h} channel {i}")
        evidence[name] = dict(head=h, channel=i, files=actual, updates=updates.get(h),
                              eligible_pairs=(h, i) in eligible if h in required else None)
    if problems:
        raise ValueError("\n".join(problems))
    return evidence


def resolve_rules(mapping: dict, path: Path | None) -> dict:
    """An explicit file may repeat the embedded checks, never replace them."""
    if path is None:
        if "requirements" not in mapping:
            raise ValueError("specify requirements in the map or a separate file")
        return mapping["requirements"]
    rules = json.loads(path.read_text())
    if "requirements" in mapping and rules != mapping["requirements"]:
        raise ValueError("requirements differ from the map's embedded checks")
    return rules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("requirements", type=Path, nargs="?")
    args = parser.parse_args()
    mapping = json.loads(args.mapping.read_text())
    evidence = check(mapping["map"], json.loads(args.record.read_text()),
                     args.step, args.record.with_name("xheads.csv"), resolve_rules(mapping, args.requirements))
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
