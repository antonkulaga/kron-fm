"""Write two evaluation maps limited to tracks with the requested parallel outputs.

    python -m kron_dna.paired_track_maps MAP.json RUN_RECORD.json NEW_DIR tss890=tss890f rna42r=rna42rf

Use the original benchmark windows for both maps. Each still indexes the full target array.
This checks output identity and availability only, never training exposure or replicate identity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def paired_maps(mapping: dict, stores: dict, pairs: dict[str, str]) -> tuple[dict, dict]:
    source, alternate = [], []
    missing = pairs.keys() - {row["head"] for row in mapping["map"]}
    if not pairs or missing:
        raise ValueError(f"no mapped tracks for requested heads: {sorted(missing)}")
    if set(pairs) & set(pairs.values()) or len(set(pairs.values())) != len(pairs):
        raise ValueError("head pairs must be disjoint")
    for row in mapping["map"]:
        name = row["head"]
        if name not in pairs:
            continue
        other = pairs[name]
        old, new = stores[name], stores[other]
        if old["genome"] != new["genome"]:
            raise ValueError(f"{name} and {other} use different genomes")
        index = row["channel"]
        key = row["id"]
        if not key or not 0 <= index < len(old["ids"]) or old["ids"][index] != key:
            raise ValueError(f"{name}: source channel does not match {key}")
        if old["ids"].count(key) != 1 or new["ids"].count(key) != 1:
            raise ValueError(f"{key} must occur once in each head")
        # A channel accession alone cannot establish that the replicates are identical.
        row = {k: v for k, v in row.items() if k != "same_file"}
        source.append(row)
        alternate.append(dict(row, head=other, channel=new["ids"].index(key)))
    shared = {k: v for k, v in mapping.items() if k not in {"note", "map"}}
    return dict(shared, map=source), dict(shared, map=alternate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mapping", type=Path)
    parser.add_argument("record", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pairs", nargs="+", metavar="HEAD=ALTERNATE")
    args = parser.parse_args()
    pairs = dict(item.split("=", 1) for item in args.pairs)
    if len(pairs) != len(args.pairs):
        parser.error("duplicate source head")
    stores = json.loads(args.record.read_text())["xheads"]["stores"]
    original, alternate = paired_maps(json.loads(args.mapping.read_text()), stores, pairs)
    args.output.mkdir()
    for label, obj in (("original", original), ("alternate", alternate)):
        (args.output / f"{label}.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(f"{len(original['map'])} mapped tracks in each arm")


if __name__ == "__main__":
    main()
