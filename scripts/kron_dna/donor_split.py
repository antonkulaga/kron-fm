"""One split by person for every assay measured on 1000 Genomes donors: train, validation or test, by family.

    uv run python scripts/kron_dna/donor_split.py PEDIGREE.txt OUT.tsv --assay NAME=TABLE.tsv ... \
        [--seen ANNOTATED.tsv] [--flag NAME=IDS.tsv] [--keep PRIOR_SPLIT.tsv] [--within-population] [--salt TEXT]

A model tuned on people's own genomes is tested on people it never trained on, and a person's parent or child
carries half of the same genome: the unit is the **family** (the pedigree's family id joined over every father and
mother link), and one split serves every assay, so a person held out for ATAC-seq is held out for RNA-seq too.

- ``PEDIGREE.txt``: the 1000 Genomes high-coverage panel's sample table (``FamilyID SampleID FatherID MotherID Sex
  Population Superpopulation``, 3,202 samples).
- ``--assay NAME=TABLE.tsv``: a table with ``sample_1000g`` and optionally ``encode_donor`` and ``role``; its donors
  are the ones the split is balanced over. A row whose ``role`` starts "benchmark" is a donor whose track is a
  benchmark track: such a track trains outside the benchmark's held-out chromosomes, so the person counts as seen.
- ``--seen ANNOTATED.tsv`` (``sample_annotation.py``): a donor with a row that some run reads has trained a model
  already and cannot be an unseen person; with ``--seen-except STORE_PREFIX`` rows held only by stores of that
  prefix are not counted (the assay's own new store, which no finished run has read).
- ``--flag NAME=IDS.tsv``: sample ids (first column, or ``sample_1000g``) with another assay, balanced over too.

The rule, in this order:

1. **seen**: a family with a seen member is ``train`` ("seen: ..."), whatever else.
2. **balanced**: the remaining families with an assay donor are sorted by population, flags, sex and a hash of the
   family, and split by position: every fifth is ``test``, every tenth ``validation``, the rest ``train``. Sorting
   first makes each population, flag and sex appear in each part in proportion (within one family).
3. **hash**: every other family of the panel by its hash alone: a fifth ``test``, a tenth ``validation``. So an
   assay added later is split already.

**A later version never moves a person a store already depends on.** ``--keep PRIOR_SPLIT.tsv`` (an earlier
``OUT.tsv``): every family that the earlier split placed by its rule 1 or 2 keeps its part and says so; only
families it placed by hash, and families with a newly seen member, are placed anew. With ``--within-population``
the position in rule 2 is counted inside each population, so each population gets its own fifth and tenth (the
first version counted over the whole sorted list, which is the same to within one family per population).

A person is also **seen by name**: a row some run reads whose sample text names the cell line of a panel sample
(``GM18507`` for ``NA18507``) marks that person, whatever table the donor came from.

Writes ``OUT.tsv`` (one row per panel sample) and prints the counts of the assay donors by part and stratum.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import re
import sys
from pathlib import Path

import typer

SEX = {"1": "male", "2": "female"}


def families(pedigree: list[dict]) -> dict:
    """Sample -> family key: the smallest sample id of its component under the family id and the parent links."""
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in pedigree:
        s = r["SampleID"]
        for other in ("fam:" + r["FamilyID"], r["FatherID"], r["MotherID"]):
            if other not in ("0", "", "fam:0", "fam:"):
                a, b = find(s), find(other)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    members = collections.defaultdict(list)
    for r in pedigree:
        members[find(r["SampleID"])].append(r["SampleID"])
    return {s: min(m) for m in members.values() for s in m}


def unit(salt: str, key: str) -> float:
    """A fixed number in [0, 1) for a family: the split never depends on the order of a file."""
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def assign(pedigree: list[dict], assay_donors: dict, seen: dict, flags: dict, salt: str,
           kept: dict | None = None, within_population: bool = False) -> list[dict]:
    """The rows of the split. ``assay_donors``: sample -> assay names; ``seen``: sample -> why; ``flags``:
    sample -> flag names; ``kept``: sample -> (part, rule) of an earlier split that stands."""
    fam = families(pedigree)
    by_sample = {r["SampleID"]: r for r in pedigree}
    members = collections.defaultdict(list)
    for s, f in fam.items():
        members[f].append(s)
    part, rule = {}, {}
    for f, ms in members.items():
        why = sorted({seen[m] for m in ms if m in seen})
        if why:
            part[f], rule[f] = "train", "seen: " + "; ".join(why)
    for f, ms in members.items():
        before = sorted({(kept or {})[m] for m in ms if m in (kept or {})})
        if f in part and before and before[0][0] != "train":      # seen since: said, never passed over in silence
            rule[f] += f"; the earlier split had this family in {before[0][0]}"
        if f in part or not before:
            continue
        if len({p for p, _ in before}) > 1:
            raise ValueError(f"family {f}: the earlier split has it in two parts")
        part[f], rule[f] = before[0]
    todo = [f for f, ms in members.items() if f not in part and any(m in assay_donors for m in ms)]

    def stratum(f):
        d = sorted(m for m in members[f] if m in assay_donors)[0]
        return (by_sample[d]["Population"], ",".join(sorted(flags.get(d, ()))), by_sample[d]["Sex"], unit(salt, f))

    place: collections.Counter = collections.Counter()
    for f in sorted(todo, key=stratum):
        group = stratum(f)[0] if within_population else ""
        i = place[group]
        place[group] += 1
        # inside a population the tenth falls on position 4 of each ten, so that 28 families give 3 validation
        # families and not 2 (over one long list, as the first version counted, position 9 does)
        part[f] = "test" if i % 5 == 2 else "validation" if i % 10 == (4 if within_population else 9) else "train"
        rule[f] = "balanced over the assay donors by population, flags and sex"
    for f in members:
        if f not in part:
            u = unit(salt, f)
            part[f] = "test" if u < 0.2 else "validation" if u < 0.3 else "train"
            rule[f] = "hash of the family"
    return [dict(sample_1000g=r["SampleID"], family=fam[r["SampleID"]], family_size=len(members[fam[r["SampleID"]]]),
                 population=r["Population"], superpopulation=r["Superpopulation"], sex=SEX.get(r["Sex"], r["Sex"]),
                 split=part[fam[r["SampleID"]]], rule=rule[fam[r["SampleID"]]],
                 assays=",".join(sorted(assay_donors.get(r["SampleID"], ()))),
                 flags=",".join(sorted(flags.get(r["SampleID"], ()))), seen=seen.get(r["SampleID"], ""))
            for r in pedigree]


def read_table(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def seen_donors(annotated: Path, except_prefix: str) -> dict:
    """ENCODE donor accession -> how many experiments of it some run reads (rows held only by stores of
    ``except_prefix`` left out)."""
    csv.field_size_limit(10 ** 9)
    fixed = {"group", "assay", "genome", "experiment", "target", "biosample", "stores"}
    count: collections.Counter = collections.Counter()
    with annotated.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        runs = reader.fieldnames[len(fixed):reader.fieldnames.index("source")]
        for r in reader:
            stores = [s for s in r["stores"].split(",") if s]
            if except_prefix and stores and all(s.startswith(except_prefix) for s in stores):
                continue
            if any(r[c] for c in runs):
                for d in filter(None, r["donors"].split(",")):
                    count[d] += 1
    return dict(count)


NAMED = re.compile(r"\b(?:GM|NA|HG)\d{5}\b")


def seen_by_name(annotated: Path, except_prefix: str) -> dict:
    """Panel sample -> how many rows some run reads name its cell line in their sample text (``GM`` read as
    ``NA``); rows held only by stores of ``except_prefix`` left out."""
    csv.field_size_limit(10 ** 9)
    count: collections.Counter = collections.Counter()
    with annotated.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        runs = reader.fieldnames[7:reader.fieldnames.index("source")]
        for r in reader:
            stores = [s for s in r["stores"].split(",") if s]
            if except_prefix and stores and all(s.startswith(except_prefix) for s in stores):
                continue
            if any(r[c] for c in runs):
                text = " ".join((r.get("biosample") or "", r.get("biosample_summary") or "", r.get("biosample_term") or ""))
                for name in set(NAMED.findall(text)):
                    count["NA" + name[2:] if name.startswith("GM") else name] += 1
    return dict(count)


def main(pedigree: Path, out: Path,
         assay: list[str] = typer.Option(..., help="NAME=TABLE.tsv with sample_1000g (repeat)"),
         seen: Path = typer.Option(None, help="sample_annotation.py's experiments-annotated.tsv"),
         seen_except: str = typer.Option("", help="store name prefix whose rows do not count as seen"),
         flag: list[str] = typer.Option([], help="NAME=IDS.tsv: samples with another assay (repeat)"),
         keep: Path = typer.Option(None, help="an earlier OUT.tsv: families it placed as seen or balanced stay"),
         within_population: bool = typer.Option(False, help="count the balanced positions inside each population"),
         salt: str = "kron-fm 1000 Genomes donor split v1") -> None:
    with pedigree.open() as f:
        ped = list(csv.DictReader(f, delimiter=" "))
    counts = seen_donors(seen, seen_except) if seen else {}
    names = seen_by_name(seen, seen_except) if seen else {}
    in_panel = {r["SampleID"] for r in ped}
    donors: dict = collections.defaultdict(set)
    was_seen: dict = {}
    for spec in assay:
        name, path = spec.split("=", 1)
        for r in read_table(Path(path)):
            s = r.get("sample_1000g", "")
            if not s or r.get("in_panel", "yes") != "yes":
                continue
            donors[s].add(name)
            n = counts.get(r.get("encode_donor", ""), 0)
            if (r.get("role") or "").startswith("benchmark"):
                was_seen[s] = "a benchmark track of this person trains outside the held-out chromosomes"
            elif n:
                was_seen[s] = f"{n} experiments of this person are read by a run"
    flags: dict = collections.defaultdict(set)
    for spec in flag:
        name, path = spec.split("=", 1)
        for r in read_table(Path(path)):
            flags[r.get("sample_1000g") or next(iter(r.values()))].add(name)
    for s, n in names.items():          # any panel sample a run's sample text names, an assay donor or a relative
        if s in in_panel and s not in was_seen:
            was_seen[s] = f"{n} experiments of this person's cell line are read by a run"
    kept: dict = {}
    if keep is not None:
        for r in read_table(keep):
            if not r["rule"].startswith("hash"):
                kept[r["sample_1000g"]] = (r["split"], r["rule"] if "kept from" in r["rule"] else
                                           r["rule"] + f" (kept from {keep.parent.name})")
    rows = assign(ped, donors, was_seen, flags, salt, kept, within_population)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    mine = [r for r in rows if r["assays"]]
    by = lambda key: {k: dict(sorted(collections.Counter(r["split"] for r in mine if key(r) == k).items()))
                      for k in sorted({key(r) for r in mine})}
    print(f"panel {len(rows)} samples in {len({r['family'] for r in rows})} families; assay donors {len(mine)}")
    for label, key in (("all", lambda r: "all"), ("rule", lambda r: r["rule"].split(":")[0]),
                       ("population", lambda r: r["population"]), ("sex", lambda r: r["sex"]),
                       ("flags", lambda r: r["flags"] or "none")):
        print(label, by(key), file=sys.stdout)


if __name__ == "__main__":
    typer.run(main)
