"""Every track store on disk against what each run's record says it reads, counted as distinct experiments.

    uv run python scripts/kron_dna/track_inventory.py OUT_DIR --tracks ROOT --contacts ROOT [--extra STORE ...] \
        --kron "LABEL=RUN_RECORD.json" ... --jepa "LABEL=MANIFEST.txt" ...

Asked when one model family (the JEPA) must train on at least what another (KronGenome) trains on: the answer is
read from the files, never from a recipe's text. A store is a folder ``ROOT/<genome>/<store>`` with a record
(``binned.json``, ``dense.json``, ``methyl.json``, ``values.json``, ``hic.json``, ``labels.json``, ``splice.json``,
``cpg.json``). A run reads a store when its record names the store's path: a KronGenome ``run_record.json`` (its
heads' stores, each further genome's store per head, the contact stores, the codon store), a JEPA run's
``manifest.txt`` (the ``record:`` line's sources).

**A distinct experiment** is what is counted, never a file, a channel or a bin size: the two strands of one
experiment are one, a track of multiply placed reads beside its uniquely placed twin is no second experiment, and
one experiment held at 8, 32 and 128 bases in three stores is one. Its key is the genome, the assay and the track's
``experiment`` (an accession where the source has one), else its target, biosample and id.

Writes into OUT_DIR:

- ``stores.tsv``: one row per store on disk: genome, store, family, version, bin, kind, assays, channels,
  experiments, the day its record was written, and per run the head that reads it;
- ``experiments.tsv``: one row per experiment: genome, assay, experiment, target, biosample, its stores, and per
  run whether a store read by that run holds it;
- ``summary.tsv``: per genome group and assay: experiments on disk, in each run, and in no run at all;
- ``families.tsv``: per genome and store family (the name without version and bin): the versions on disk with
  their days, the one each run reads, and whether a newer one lies unread (a replicate-averaged replacement);
- ``inventory.json``: the inputs with their md5 and the counts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

RECORDS = ("binned.json", "dense.json", "methyl.json", "values.json", "hic.json", "cpg.json", "labels.json",
           "splice.json", "split.json")
ANNOTATION = {"labels.json": "gene annotation labels", "splice.json": "splice sites from the annotation",
              "split.json": "train and held-out split"}
NAME = re.compile(r"^(?P<family>.*?)(?:-v(?P<version>\d+[a-z0-9-]*?))?(?:-(?:bin(?P<bin>\d+)|(?P<kb>\d+)kb))?$")


# ---------------------------------------------------------------- pure parts (tested)

def family_of(store: str) -> tuple[str, str, int | None]:
    """(family, version, cell size in bases) of a store's folder name: ``tss3-stranded-v4-v2const-bin8`` is family
    ``tss3-stranded``, version ``v4-v2const``, 8; ``encode-a549-5kb`` is ``encode-a549``, no version, 5000."""
    m = NAME.match(store)
    size = int(m["bin"]) if m["bin"] else int(m["kb"]) * 1000 if m["kb"] else None
    return m["family"], f"v{m['version']}" if m["version"] else "", size


def version_key(version: str) -> tuple:
    """Order of versions within a family: by the leading number, then the rest (``v4-v2const`` after ``v4``)."""
    m = re.match(r"v(\d+)(.*)", version or "v0")
    return (int(m[1]), m[2])


def is_twin(track: dict) -> bool:
    """A track that repeats another's experiment and is no experiment of its own: multiply placed reads beside the
    uniquely placed ones."""
    return "multiply placed" in (track.get("output_type") or "") or str(track.get("target") or "").endswith("-multi")


STORE_VERSION = re.compile(r"_v\d+[a-z0-9]*_bin\d+(?=_)")   # the version and cell size of a store inside a track's name


def experiment_key(track: dict) -> str:
    """What makes two channels one experiment: the ``experiment`` field (the strands and resolutions of one
    experiment share it), else the id without its strand suffix."""
    e = str(track.get("experiment") or "").strip()
    if e:           # a name built from the store's own (``<family>_v2_bin128_<mark>``) is one experiment across rebuilds
        return STORE_VERSION.sub("", e)
    i = str(track.get("id") or "")
    return re.sub(r"_(P|M|plus|minus)$", "", i)


def contact_assay(store: str) -> str:
    """The kind of a contact store from its name."""
    for prefix, kind in (("4dn-hichip", "HiChIP"), ("chiapet", "ChIA-PET"), ("microc", "Micro-C"),
                         ("intact", "intact Hi-C"), ("encode", "Hi-C")):
        if store.startswith(prefix):
            return kind
    return "contacts, other"


def tracks_of(kind: str, record: dict, store: str) -> list[dict]:
    """The record's tracks as dicts with ``assay``, ``experiment``, ``target``, ``biosample``; one entry for a
    store that is one measurement (a contact map), none for an annotation."""
    if kind in ANNOTATION:
        return []
    if kind == "hic.json":
        return [dict(assay=contact_assay(store), experiment=str(record.get("file") or store).replace(".hic", ""),
                     target="", biosample=family_of(store)[0])]
    tracks = record.get("tracks")
    assays = record.get("assays") or []
    if not tracks:
        tracks = [dict(id=i, assay=assays[k] if k < len(assays) else "") for k, i in enumerate(record.get("ids") or [])]
    default = {"methyl.json": "WGBS", "cpg.json": "CpG methylation per site", "values.json": "per-base values"}.get(kind, "")
    out = []
    for k, t in enumerate(tracks):
        if is_twin(t):
            continue
        assay = t.get("assay") or (assays[k] if k < len(assays) else "") or default or "unnamed"
        out.append(dict(assay=assay, experiment=experiment_key(t), target=str(t.get("target") or ""),
                        biosample=str(t.get("biosample") or "")))
    return out


def group_of(genome: str, liver: set[str]) -> str:
    """The row a genome is reported under."""
    if genome == "hg38":
        return "human (hg38)"
    if genome == "chm13v2":
        return "human T2T (chm13v2)"
    if genome in ("mm39", "mm10") or genome.startswith("mmus_"):
        return f"mouse ({genome})"
    if genome in liver:
        return "14 mammals with liver ChIP"
    if genome.startswith("ntv3_"):
        return "NTv3's other species"
    return "all other genomes"


def kron_stores(record: dict) -> list[tuple[str, str]]:
    """(head, store path) for everything a KronGenome run record says it reads."""
    out = []
    for head, s in (record.get("xheads", {}).get("stores") or {}).items():
        if isinstance(s, dict):
            if s.get("path"):
                out.append((head, s["path"]))
            for sp in (s.get("species") or {}).values():
                if isinstance(sp, dict) and sp.get("path"):
                    out.append((head, sp["path"]))
    opts = record.get("options") or {}
    for o in list(opts.get("xhead") or []) + list(opts.get("xhead_species") or []):
        head, _, path = str(o).partition(":")
        if path:
            out.append((head.split("=")[0], path))
    for p in str(opts.get("contact_stores") or "").split(","):
        if p.strip():
            out.append(("contact", p.strip()))
    if opts.get("codon_store"):
        out.append(("codon", str(opts["codon_store"])))
    return out


def jepa_stores(manifest_text: str) -> list[tuple[str, str]]:
    """(name, store path) of every source in a JEPA run's manifest (its ``record:`` line)."""
    out = []
    for line in manifest_text.splitlines():
        if line.startswith("record:"):
            rec = json.loads(line[len("record:"):])
            for src in rec.get("sources") or []:
                for s in src.get("stores") or []:
                    name, _, path = str(s).partition(":")
                    out.append((name, path))
    return out


def summarise(exps: dict, labels: list[str]) -> list[dict]:
    """``exps``: (group, assay, genome, experiment) -> set of labels whose run holds it. One row per group and
    assay: on disk, in each run, in none."""
    rows: dict[tuple[str, str], dict] = {}
    for (group, assay, _genome, _e), seen in exps.items():
        r = rows.setdefault((group, assay), dict(group=group, assay=assay, on_disk=0, in_no_run=0, **{lb: 0 for lb in labels}))
        r["on_disk"] += 1
        r["in_no_run"] += not seen
        for lb in seen:
            r[lb] += 1
    return [rows[k] for k in sorted(rows)]


# ---------------------------------------------------------------- reading the disk

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_store(path: Path) -> dict | None:
    kind = next((r for r in RECORDS if (path / r).is_file()), None)
    if kind is None:
        return None
    try:
        record = json.loads((path / kind).read_text())
    except (OSError, ValueError):
        return dict(kind=kind, tracks=[], channels=0, day="unreadable record")
    ids = record.get("ids")
    return dict(kind=kind, tracks=tracks_of(kind, record, path.name), channels=len(ids) if isinstance(ids, list) else "",
                day=time.strftime("%Y-%m-%d", time.localtime((path / kind).stat().st_mtime)))


def write_tsv(path: Path, rows: list[dict], cols: list[str]) -> None:
    with open(path, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--contacts", type=Path, required=True)
    p.add_argument("--extra", action="append", default=[], help="GENOME=STORE_PATH outside the two roots")
    p.add_argument("--kron", action="append", default=[], help="LABEL=run_record.json")
    p.add_argument("--jepa", action="append", default=[], help="LABEL=manifest.txt")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    reads: dict[str, dict[str, str]] = {}                       # label -> real store path -> head
    inputs = {}
    for spec, kind in [(s, "kron") for s in a.kron] + [(s, "jepa") for s in a.jepa]:
        label, _, path = spec.partition("=")
        text = Path(path).read_text()
        pairs = kron_stores(json.loads(text)) if kind == "kron" else jepa_stores(text)
        reads[label] = {str(Path(sp).resolve()): head for head, sp in pairs}
        inputs[label] = dict(kind=kind, path=path, md5=md5(Path(path)), stores_named=len(reads[label]))
    labels = list(reads)
    found: list[tuple[str, Path]] = []
    for root in (a.tracks, a.contacts):
        for g in sorted(x for x in root.iterdir() if x.is_dir()):
            found += [(g.name, s) for s in sorted(g.iterdir()) if s.is_dir()]
    found += [(x.partition("=")[0], Path(x.partition("=")[2])) for x in a.extra]
    stores, liver = [], set()
    for genome, path in found:
        s = read_store(path)
        if s is None:
            continue
        fam, ver, size = family_of(path.name)
        if fam.startswith("liver-chip-villar2015") and not path.name.endswith(".refused-with-h3k4me3"):
            liver.add(genome)
        real = str(path.resolve())
        stores.append(dict(genome=genome, store=path.name, family=fam, version=ver, bin=size or "", kind=s["kind"],
                           assays="; ".join(f"{k} {v}" for k, v in Counter(t["assay"] for t in s["tracks"]).most_common()),
                           channels=s["channels"], experiments=len({(t["assay"], t["experiment"]) for t in s["tracks"]}),
                           day=s["day"], tracks=s["tracks"], **{lb: reads[lb].get(real, "") for lb in labels}))
    on_disk = {str((Path(a.tracks if s["kind"] != "hic.json" else a.contacts) / s["genome"] / s["store"]).resolve()) for s in stores}
    on_disk |= {str(Path(x.partition("=")[2]).resolve()) for x in a.extra}
    missing = {lb: sorted(set(reads[lb]) - on_disk) for lb in labels}

    exps: dict[tuple, set] = defaultdict(set)
    where: dict[tuple, dict] = {}
    for s in stores:
        group = group_of(s["genome"], liver)
        for t in s["tracks"]:
            key = (group, t["assay"], s["genome"], t["experiment"])
            exps[key] |= {lb for lb in labels if s[lb]}
            w = where.setdefault(key, dict(target=t["target"], biosample=t["biosample"], stores=[]))
            w["stores"].append(s["store"])
    cols = ["genome", "store", "family", "version", "bin", "kind", "assays", "channels", "experiments", "day"] + labels
    write_tsv(a.out / "stores.tsv", stores, cols)
    write_tsv(a.out / "experiments.tsv",
              [dict(group=k[0], assay=k[1], genome=k[2], experiment=k[3], target=where[k]["target"],
                    biosample=where[k]["biosample"], stores=",".join(sorted(set(where[k]["stores"]))),
                    **{lb: "yes" if lb in exps[k] else "" for lb in labels}) for k in sorted(exps)],
              ["group", "assay", "genome", "experiment", "target", "biosample", "stores"] + labels)
    summary = summarise(exps, labels)
    write_tsv(a.out / "summary.tsv", summary, ["group", "assay", "on_disk"] + labels + ["in_no_run"])

    fams: dict[tuple, list] = defaultdict(list)
    for s in stores:
        if s["kind"] not in ANNOTATION:
            fams[(s["genome"], s["family"])].append(s)
    frows = []
    for (genome, fam), ss in sorted(fams.items()):
        newest = max(ss, key=lambda s: version_key(s["version"]))["version"]
        row = dict(genome=genome, family=fam, newest=newest,
                   on_disk="; ".join(sorted({f"{s['version'] or '-'} at {s['bin'] or '?'} ({s['day']})" for s in ss})))
        for lb in labels:
            row[lb] = "; ".join(sorted({f"{s['version'] or '-'} at {s['bin'] or '?'}" for s in ss if s[lb]}))
        read_versions = {s["version"] for s in ss for lb in labels if s[lb]}
        row["state"] = ("in no run" if not read_versions else
                        "a newer version is unread" if all(version_key(v) < version_key(newest) for v in read_versions)
                        else "newest is read by a run")
        frows.append(row)
    write_tsv(a.out / "families.tsv", frows, ["genome", "family", "newest", "state", "on_disk"] + labels)
    (a.out / "inventory.json").write_text(json.dumps(dict(
        written=time.strftime("%Y-%m-%d %H:%M %Z"), inputs=inputs, tracks=str(a.tracks), contacts=str(a.contacts),
        extra=a.extra, stores=len(stores), experiments=len(exps), named_but_not_on_disk=missing,
        liver_genomes=sorted(liver), family_states=dict(Counter(r["state"] for r in frows))), indent=1))
    print(f"{len(stores)} stores, {len(exps)} experiments; named by a run but not found: "
          + ", ".join(f"{lb} {len(v)}" for lb, v in missing.items()))


if __name__ == "__main__":
    main()
