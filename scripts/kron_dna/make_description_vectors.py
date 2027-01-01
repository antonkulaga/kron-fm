"""One fixed text vector per track of a label table, for ``jepa_tracks.py train --description-vectors``.

    uv run --no-project --with sentence-transformers --with torch --with pillow --with torchvision \
        python scripts/kron_dna/make_description_vectors.py LABELS.tsv OUT.npz --device cuda --batch-size 64

Every row of the label table (``column_labels.py``: one row per track channel of a source list) becomes one line
of text made of all the metadata the row has (:func:`line_of`): assay, target, strand, the biosample's name and
class, species, life stage, age, sex, treatment, genetic modification, disease, health status, condition and
role. Ids are left out (ontology ids, experiment and file accessions, donors): a text model has nothing to read
in them. The lines are embedded by a local sentence-transformers model, each distinct line once, and written as

- ``OUT.npz``: ``keys`` (``list_source/store_key/track``, which is ``kron_dna.jtrack.track_key`` of the row) and
  ``vectors`` ``[tracks, width]`` float32, as the model gives them: the trainer centres and scales them by
  statistics of its own training tracks, so nothing is normalised here;
- ``OUT.npz.json``, the sidecar the trainer requires: the model, the template, the date, the label table and its
  md5, the numbers of lines, and five example lines;
- ``OUT.npz.lines.tsv``: every key with its line, so a vector can be traced to its text.

Held-out tracks get a vector too: a test asks for them by their description. Their rows are not used for any
statistic here (there is none).

``--template tissue-only`` makes the line of the biosample alone (``biosample: kidney (tissue)``): no assay, strand,
species or donor details. ``--species-text FILE --species-part taxonomy|life-history`` replaces the ``species: ...``
part of the full line by the ``text`` column of FILE for the track's source (a table with ``list_source``,
``genome`` and ``text``, the dna-builder's ``species_text.py``; joined on ``list_source``, else on ``genome``):
``life-history`` takes that whole text, ``taxonomy`` its species, order and family parts only. A track whose
source FILE lacks keeps the old species part; the sidecar counts them.

``--limit N`` embeds the first N distinct lines only and writes nothing unless ``--write-limited`` is given: a
check that the model loads, on a login node. ``--lines-only`` prints the examples and the counts and loads no model.

This script stands alone (no import of the repository), so it runs in an environment that has the text model's
packages and not the repository's.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

MODEL = "google/embeddinggemma-biomed"
TEMPLATE = ("assay: {assay}[; target: {target}][; strand: {strand}]; biosample: {biosample_term}[ ({biosample_class})]"
            "[; species: {species}][; life stage: {life_stage}][; age: {age} {age_units}][; sex: {sex}]"
            "[; treatment: {treatment}][; genetic modification: {genetic_modification}][; disease: {disease}]"
            "[; health status: {health_status}][; condition: {condition}][; role: {role}]"
            "   (a part in brackets is left out when the row has nothing for it; species falls back to the name of "
            "the genome hg38 or mm39, else to 'genome assembly <genome>')")
TEMPLATE_TISSUE_ONLY = ("biosample: {biosample_term}[ ({biosample_class})]"
                        "   (the part in brackets is left out when the row has nothing for it)")
TEMPLATES = ("full", "tissue-only")
SPECIES_PARTS = ("taxonomy", "life-history")
TAXONOMY_KEYS = ("species", "order", "family")
SPECIES_OF_GENOME = {"hg38": "Homo sapiens", "mm39": "Mus musculus"}     # only the two this is certain for
EMPTY = {"", "unknown", "none", "n/a", "na", "not applicable", "null"}


def track_key(row: dict) -> str:
    """As ``kron_dna.jtrack.track_key`` (a test holds the two together)."""
    return f"{row.get('list_source')}/{row.get('store_key')}/{row.get('track')}"


def cell(row: dict, name: str) -> str:
    v = " ".join(str(row.get(name) or "").split())
    return "" if v.lower() in EMPTY else v


def biosample_of(row: dict) -> str:
    kind = cell(row, "biosample_class")
    return f"biosample: {cell(row, 'biosample_term') or 'unknown'}" + (f" ({kind})" if kind else "")


def taxonomy_of(text: str) -> str:
    """The species, order and family parts of a species text (its ``; ``-separated ``key: value`` parts)."""
    return "; ".join(p for p in text.split("; ") if p.split(": ", 1)[0].strip() in TAXONOMY_KEYS)


def read_species_text(path: Path, part: str) -> dict:
    """``{("list_source", name) | ("genome", name): text}`` of a species table, cut to ``part``."""
    if part not in SPECIES_PARTS:
        raise SystemExit(f"--species-part is one of {SPECIES_PARTS}")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows or "text" not in rows[0] or not {"list_source", "genome"} & set(rows[0]):
        raise SystemExit(f"{path}: a table with the columns text and list_source or genome is needed")
    out: dict = {}
    for r in rows:
        text = " ".join((r.get("text") or "").split())
        if part == "taxonomy":
            text = taxonomy_of(text)
        if not text.startswith("species: "):
            continue                                            # nothing usable: the track keeps the old part
        for name in ("list_source", "genome"):
            if (r.get(name) or "").strip():
                if out.setdefault((name, r[name].strip()), text) != text and name == "list_source":
                    raise SystemExit(f"{path}: two texts for the source {r[name]}")
    return out


def species_text_of(row: dict, species_text: dict | None) -> str:
    """The species table's text for a row's source (by ``list_source``, else by ``genome``), or ''."""
    if not species_text:
        return ""
    return (species_text.get(("list_source", str(row.get("list_source") or "").strip()))
            or species_text.get(("genome", cell(row, "genome"))) or "")


def line_of(row: dict, template: str = "full", species_text: dict | None = None) -> str:
    """One line of text for a label row, by :data:`TEMPLATE` (``full``) or :data:`TEMPLATE_TISSUE_ONLY`; with
    ``species_text`` (:func:`read_species_text`) the species part is that table's text where it has the source."""
    if template == "tissue-only":
        return biosample_of(row)
    if template != "full":
        raise ValueError(f"template {template!r}: one of {TEMPLATES}")
    parts = [f"assay: {cell(row, 'assay') or 'unknown'}"]
    if cell(row, "target"):
        parts.append(f"target: {cell(row, 'target')}")
    if cell(row, "strand"):
        parts.append(f"strand: {cell(row, 'strand')}")
    parts.append(biosample_of(row))
    genome = cell(row, "genome")
    species = cell(row, "species") or SPECIES_OF_GENOME.get(genome) or (f"genome assembly {genome}" if genome else "")
    given = species_text_of(row, species_text)
    if given:
        parts.append(given)                                     # it starts with "species: " itself
    elif species:
        parts.append(f"species: {species}")
    if cell(row, "life_stage"):
        parts.append(f"life stage: {cell(row, 'life_stage')}")
    if cell(row, "age"):
        parts.append(f"age: {cell(row, 'age')} {cell(row, 'age_units')}".rstrip())
    if cell(row, "sex"):
        parts.append(f"sex: {cell(row, 'sex')}")
    for name, words in (("treatment", "treatment"), ("genetic_modification", "genetic modification"),
                        ("disease", "disease"), ("health_status", "health status"), ("condition", "condition"),
                        ("role", "role")):
        if cell(row, name):
            parts.append(f"{words}: {cell(row, name)}")
    return "; ".join(parts)


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    need = {"list_source", "store_key", "track", "assay", "biosample_term"}
    if not rows or need - set(rows[0]):
        raise SystemExit(f"{path}: a label table with the columns {sorted(need)} is needed")
    keys = [track_key(r) for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{path}: {len(keys) - len(set(keys))} rows repeat a list_source/store_key/track")
    return rows


def examples(rows: list[dict], lines: list[str], n: int = 5) -> list[dict]:
    """``n`` rows spread over the table, one per assay while there are new assays."""
    seen, out = set(), []
    step = max(len(rows) // 997, 1)
    for i in list(range(0, len(rows), step)) + list(range(len(rows))):
        if rows[i].get("assay") not in seen:
            seen.add(rows[i].get("assay"))
            out.append(dict(key=track_key(rows[i]), line=lines[i]))
        if len(out) == n:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("labels", type=Path, help="the label table (column_labels.py)")
    ap.add_argument("out", type=Path, help="the file to write, .npz (or .safetensors)")
    ap.add_argument("--model", default=MODEL, help="a sentence-transformers model, local under $HF_HOME")
    ap.add_argument("--device", default="cpu", help="cpu | cuda | cuda:0 ... (the CPU works and is slow)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--prompt-name", default="", help="a prompt of the model's own (its prompts are in the "
                                                      "sidecar); '' for the model's default")
    ap.add_argument("--template", default="full", choices=TEMPLATES,
                    help="full: every field a row has (the default); tissue-only: the biosample part alone")
    ap.add_argument("--species-text", type=Path, default=None,
                    help="a table list_source, genome, text: its text replaces the species part of the full line")
    ap.add_argument("--species-part", default="", choices=("",) + SPECIES_PARTS,
                    help="with --species-text: taxonomy (species, order, family) or life-history (the whole text)")
    ap.add_argument("--limit", type=int, default=0, help="embed the first N distinct lines only (a check)")
    ap.add_argument("--write-limited", action="store_true", help="with --limit: write the files all the same")
    ap.add_argument("--lines-only", action="store_true", help="print the examples and the counts; no model")
    ap.add_argument("--online", action="store_true", help="let the hub be asked (default: the local copy only)")
    a = ap.parse_args()
    if a.out.suffix not in (".npz", ".safetensors"):
        raise SystemExit("OUT is a .npz or a .safetensors file")

    if bool(a.species_text) != bool(a.species_part):
        raise SystemExit("--species-text and --species-part go together")
    if a.species_text and a.template != "full":
        raise SystemExit("--species-text replaces a part of the full line: not with --template tissue-only")
    species_text = read_species_text(a.species_text, a.species_part) if a.species_text else None
    template_name = a.template + (f" with species {a.species_part}" if a.species_part else "")
    template = TEMPLATE_TISSUE_ONLY if a.template == "tissue-only" else TEMPLATE
    if a.species_part:
        template += (f"   (the species part is the {a.species_part} text of {a.species_text.name} for the track's "
                     f"source: " + ("its species, order and family parts" if a.species_part == "taxonomy"
                                    else "the whole text") + "; a source that file lacks keeps the part above)")

    rows = read_rows(a.labels)
    lines = [line_of(r, a.template, species_text) for r in rows]
    fell_back: dict = {}
    if species_text is not None:
        for r in rows:
            if not species_text_of(r, species_text):
                fell_back[str(r.get("list_source"))] = fell_back.get(str(r.get("list_source")), 0) + 1
        print(f"species text {a.species_text.name} ({a.species_part}): {len(rows) - sum(fell_back.values())} tracks "
              f"take it, {sum(fell_back.values())} keep the old species part"
              + (f" (by source: {fell_back})" if fell_back else ""), flush=True)
    distinct = list(dict.fromkeys(lines))
    print(f"{a.labels.name}: {len(rows)} tracks, {len(distinct)} distinct lines, the longest {max(map(len, lines))} "
          f"characters", flush=True)
    shown = examples(rows, lines)
    for e in shown:
        print(f"  {e['key']}\n      {e['line']}", flush=True)
    if a.lines_only:
        return
    if a.limit:
        distinct = distinct[:a.limit]

    import os

    if not a.online:                                   # the compute nodes reach the hub through a proxy only
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import numpy as np
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    model = SentenceTransformer(a.model, device=a.device)
    more = dict(prompt_name=a.prompt_name) if a.prompt_name else {}
    vec = np.asarray(model.encode(distinct, batch_size=a.batch_size, convert_to_numpy=True,
                                  normalize_embeddings=False, show_progress_bar=len(distinct) > 64, **more),
                     dtype=np.float32)
    if vec.ndim != 2 or len(vec) != len(distinct) or not np.isfinite(vec).all():
        raise SystemExit(f"the model gave vectors of shape {vec.shape}, or one that is not finite")
    unit = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    cos = unit @ unit.T
    off = cos[~np.eye(len(cos), dtype=bool)] if len(cos) > 1 else cos.ravel()
    print(f"{a.model} on {a.device}: {len(distinct)} lines -> vectors {vec.shape[1]} wide in "
          f"{time.time() - t0:.0f} s (model load included); cosine between two different lines: "
          f"{off.min():.3f} to {off.max():.3f}, mean {off.mean():.3f}", flush=True)
    if a.limit and not a.write_limited:
        print("--limit: a check, nothing written", flush=True)
        return

    at = {line: i for i, line in enumerate(distinct)}
    kept = [i for i, line in enumerate(lines) if line in at]
    keys = [track_key(rows[i]) for i in kept]
    vectors = vec[[at[lines[i]] for i in kept]]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sidecar = dict(model=a.model, template=template, template_name=template_name,
                   species_text=str(a.species_text.resolve()) if a.species_text else None,
                   species_text_md5=hashlib.md5(a.species_text.read_bytes()).hexdigest() if a.species_text else None,
                   species_part=a.species_part or None,
                   tracks_with_the_species_text=(len(rows) - sum(fell_back.values())) if a.species_text else None,
                   tracks_keeping_the_old_species_part=sum(fell_back.values()) if a.species_text else None,
                   tracks_keeping_the_old_species_part_by_source=fell_back if a.species_text else None,
                   date=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   labels=str(a.labels.resolve()), labels_md5=hashlib.md5(a.labels.read_bytes()).hexdigest(),
                   tracks=len(keys), distinct_lines=len(distinct), width=int(vectors.shape[1]),
                   normalised=False, prompt_name=a.prompt_name or None,
                   model_prompts=dict(getattr(model, "prompts", {}) or {}),
                   default_prompt_name=getattr(model, "default_prompt_name", None),
                   device=a.device, limited_to=a.limit or None,
                   cosine_between_different_lines=dict(min=float(off.min()), max=float(off.max()),
                                                       mean=float(off.mean())),
                   key="list_source/store_key/track", examples=shown, command=" ".join(sys.argv))
    if a.out.suffix == ".npz":
        np.savez(a.out, keys=np.asarray(keys), vectors=vectors)
    else:
        from safetensors.numpy import save_file

        save_file(dict(vectors=vectors), str(a.out))
        sidecar["keys"] = keys
    json.dump(sidecar, open(str(a.out) + ".json", "w"), indent=1)
    with open(str(a.out) + ".lines.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["key", "line"])
        w.writerows((k, lines[i]) for k, i in zip(keys, kept))
    print(f"{a.out}: {len(keys)} tracks x {vectors.shape[1]}; sidecar {a.out.name}.json; lines {a.out.name}.lines.tsv",
          flush=True)


if __name__ == "__main__":
    main()
