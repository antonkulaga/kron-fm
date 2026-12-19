"""Every tissue or cell-type name our track channels carry, from every tree, as the input to a harmonised vocabulary.

    uv run python scripts/kron_dna/tissue_vocab.py TRACKS_DIR GENOME_DIR OUT.csv OUT.json

Our channels say what they were measured in, but not in one way. Three forms are in use:

* our own binned stores (``TRACKS_DIR/<genome>/<store>/binned.json``) put it in ``biosample`` as free text;
* the NTv3 stores (``GENOME_DIR/<genome>/ntv3/tracks.json``) put it inside ``description``, with the assay
  appended: ``spleen_gene_expression``, ``cd8_chromatin_accessibility``;
* the cross-species liver sets carry the single word ``liver``.

Nothing is missing, but nothing is comparable either: ``Spleen``, ``spleen`` and ``spleen_gene_expression`` are
one tissue written three ways, and a model conditioned on the string sees three. This writes the distinct names
with where each is used and how many channels carry it, so a mapping to ontology terms can be made against the
real vocabulary rather than a guess at it. **It maps nothing itself** — the term for each name is a judgement
and belongs in a reviewed table, not in a string rule.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

#: the assay words the NTv3 descriptions append to the tissue, longest first so the longest match wins
NTV3_SUFFIX = ("_chromatin_accessibility", "_gene_expression", "_histone_modification", "_transcription_factor",
               "_dna_methylation", "_expression", "_accessibility")


def strip_assay(description: str) -> str:
    """``spleen_gene_expression`` as ``spleen``; a description with no known suffix is returned unchanged, so an
    unknown form is visible in the vocabulary rather than silently mangled."""
    d = str(description or "").strip()
    for s in NTV3_SUFFIX:
        if d.endswith(s):
            return d[: -len(s)]
    return d


def fold(name: str) -> str:
    """The name with case, punctuation and spacing removed, so the spellings of one tissue gather under one key."""
    return re.sub(r"[^a-z0-9]", "", str(name or "").strip().lower())


def from_tracks_tree(root: Path) -> list[dict]:
    """One row per channel of every ``binned.json`` under ``root``: genome, store, assay and the raw name."""
    out = []
    for rec in sorted(root.glob("*/*/binned.json")):
        genome, store = rec.parent.parent.name, rec.parent.name
        try:
            j = json.loads(rec.read_text())
        except Exception:                                                     # noqa: BLE001
            continue
        tracks = j.get("tracks") or [{}] * len(j.get("ids") or [])
        for t in tracks:
            out.append(dict(source="tracks", genome=genome, store=store, assay=str((t or {}).get("assay", "")),
                            raw=str((t or {}).get("biosample", "")).strip()))
    return out


def from_ntv3_tree(root: Path) -> list[dict]:
    """One row per channel of every ``ntv3/tracks.json`` under ``root``, the tissue taken out of the description."""
    out = []
    for rec in sorted(root.glob("*/ntv3/tracks.json")):
        genome = rec.parent.parent.name
        try:
            j = json.loads(rec.read_text())
        except Exception:                                                     # noqa: BLE001
            continue
        for t in j.get("tracks") or []:
            out.append(dict(source="ntv3", genome=genome, store="ntv3", assay=str(t.get("assay", "")),
                            raw=strip_assay(t.get("description", ""))))
    return out


def vocabulary(rows: list[dict]) -> list[dict]:
    """One row per folded name: its spellings, the genomes and sources using it, and how many channels carry it."""
    by: dict = defaultdict(lambda: dict(channels=0, spellings=set(), genomes=set(), sources=set(), assays=set()))
    for r in rows:
        if not r["raw"]:
            continue
        v = by[fold(r["raw"])]
        v["channels"] += 1
        v["spellings"].add(r["raw"])
        v["genomes"].add(r["genome"])
        v["sources"].add(r["source"])
        v["assays"].add(r["assay"])
    out = []
    for key, v in by.items():
        out.append(dict(key=key, channels=v["channels"], n_spellings=len(v["spellings"]),
                        spellings=" | ".join(sorted(v["spellings"])), n_genomes=len(v["genomes"]),
                        genomes=" ".join(sorted(v["genomes"])), sources=" ".join(sorted(v["sources"])),
                        assays=" | ".join(sorted(a for a in v["assays"] if a))))
    return sorted(out, key=lambda r: (-r["channels"], r["key"]))


def main(argv: list[str]) -> None:
    tracks_dir, genome_dir, out_csv, out_json = (Path(argv[0]), Path(argv[1]), Path(argv[2]), Path(argv[3]))
    rows = from_tracks_tree(tracks_dir) + from_ntv3_tree(genome_dir)
    vocab = vocabulary(rows)
    named = sum(1 for r in rows if r["raw"])
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "channels", "n_spellings", "spellings", "n_genomes", "genomes",
                                          "sources", "assays"])
        w.writeheader()
        w.writerows(vocab)
    out_json.write_text(json.dumps(dict(
        channels=len(rows), channels_named=named, channels_unnamed=len(rows) - named, distinct_names=len(vocab),
        names_in_more_than_one_genome=sum(1 for r in vocab if r["n_genomes"] > 1),
        names_spelled_more_than_one_way=sum(1 for r in vocab if r["n_spellings"] > 1),
        trees=dict(tracks=str(tracks_dir), ntv3=str(genome_dir)),
        note="the folded name is a key for gathering spellings, not an ontology term; the term is a judgement"),
        indent=1))
    print(f"{len(rows)} channels, {named} with a name, {len(vocab)} distinct tissues after folding")
    print(f"  spelled more than one way: {sum(1 for r in vocab if r['n_spellings'] > 1)}")
    print(f"  used in more than one genome: {sum(1 for r in vocab if r['n_genomes'] > 1)}")
    for r in vocab[:8]:
        print(f"  {r['key']:<28} {r['channels']:5d} channels, {r['n_genomes']} genome(s): {r['spellings'][:60]}")


if __name__ == "__main__":
    main(sys.argv[1:])
