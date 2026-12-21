"""A next version of the mitochondrial store with the mitogenomes found in the species' own assemblies.

    uv run python scripts/kron_dna/mito_store_add.py NEW_DIR --old OLD_DIR --found FOUND.tsv --targets TARGETS.tsv \
        --scan SCAN_DIR

``mito_in_assembly.py`` finds, for a roster species with no mitogenome record at NCBI, the mitogenome among the
short unlabelled sequences of the species' own nuclear assembly. This adds those it took (verdict ``whole`` or
``whole, one unit of a repeat``; role ``target``) to the store. ``NEW_DIR`` must not exist; the old store's rows
(every column) and bases are kept as they are and first, so every old ``offset`` holds; the new records follow.

A new record:

- ``chrom``: the scaffold's accession in the assembly (the sequence is that scaffold, or one unit of it);
- ``source``: ``own assembly, unlabelled scaffold`` or ``own assembly, one unit of a repeated scaffold``;
- ``circular``: true for a unit of a repeat (the scaffold read round the circle more than once, so one unit is
  the whole circle); false for a whole scaffold, whose two ends are not known to meet;
- ``code``: the mitochondrial genetic code NCBI's taxonomy gives the species, as the search's ``targets.tsv``
  holds it (``code_source`` = ``taxonomy``);
- ``held_out``: false (decision D18: a species' mitogenome goes wherever its nuclear genome goes, and every
  roster genome trains); ``held_out_v1``: null;
- ``organism``, ``species_taxid``, ``roster_genomes``: from the search's target row; ``kingdom``: Metazoa (the
  roster's species without a record are all animals).

A sequence is refused, and listed with the reason, when its file does not match its row (name, length), holds
more than 5 % unknown bases, bears an accession the store already holds, or its species already has a training
record in the store.

``manifest.json``: the inputs with their md5, counts, each added record with what the search saw (genes found,
identity to the bait, frameshifts, how far the bait was, the scaffold's length and the unit's), sequences equal
on both sides of the split, and what was refused and why. ``roster-with-mito.tsv``: the old store's table with
the newly covered genomes filled in.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

TAKEN = {"whole": "own assembly, unlabelled scaffold",
         "whole, one unit of a repeat": "own assembly, one unit of a repeated scaffold"}


# ---------------------------------------------------------------- pure parts (tested)

def taken_rows(found: list[dict]) -> list[dict]:
    """The rows of ``found.tsv`` that enter the store: targets (never controls: their record is in the store
    already) with a verdict that says the sequence is a whole mitogenome."""
    return [r for r in found if r["role"] == "target" and r["verdict"] in TAKEN]


def read_fasta_one(text: str) -> tuple[str, str]:
    """(name, sequence) of a FASTA holding exactly one record."""
    blocks = [b for b in text.split(">") if b.strip()]
    if len(blocks) != 1:
        raise ValueError(f"{len(blocks)} records where one was expected")
    head, _, body = blocks[0].partition("\n")
    return head.split()[0], "".join(body.split()).upper()


def check_sequence(name: str, seq: str, row: dict) -> list[str]:
    """What is wrong with a sequence against its row of ``found.tsv``; empty when it can enter."""
    bad = []
    if name != row["contig"]:
        bad.append(f"the file holds {name}, the table says {row['contig']}")
    want = int(row["unit"] or row["length"])
    if len(seq) != want:
        bad.append(f"{len(seq)} bases where the table says {want}")
    odd = set(seq) - set("ACGTRYSWKMBDHVN")
    if odd:
        bad.append(f"letters {''.join(sorted(odd))}")
    if seq and sum(seq.count(b) for b in "ACGT") / len(seq) < 0.95:
        bad.append("more than 5 % unknown bases")
    return bad


def new_record(row: dict, length: int, offset: int, code: int, species_taxid: int) -> dict:
    """The store row of a mitogenome found in an assembly (the module's text says what each field is)."""
    return dict(chrom=row["contig"], start=0, end=int(length), offset=int(offset), code=int(code),
                circular=row["verdict"] != "whole", organism=row["species"], kingdom="Metazoa", held_out=False,
                held_out_v1=None, source=TAKEN[row["verdict"]], code_source="taxonomy",
                species_taxid=int(species_taxid), roster_genomes=row["genome"])


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("new", type=Path)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--found", type=Path, required=True, help="mito_in_assembly.py collect's found.tsv")
    p.add_argument("--targets", type=Path, required=True, help="its targets.tsv (species taxon and genetic code)")
    p.add_argument("--scan", type=Path, required=True, help="its scan folder (scan/<genome>/best.fa)")
    a = p.parse_args()
    import numpy as np
    import polars as pl

    from kron_dna import genome as G

    if a.new.exists():
        sys.exit(f"{a.new} exists: a store is never written over; give a new name")
    old = pl.read_parquet(a.old / "contigs.parquet")
    old_bases = np.fromfile(a.old / "bases.u8", dtype=np.uint8)
    total_old = int(old["offset"][-1] + old["end"][-1] - old["start"][-1])
    assert total_old == old_bases.size, (total_old, old_bases.size)
    with open(a.found) as f:
        found = list(csv.DictReader(f, delimiter="\t"))
    with open(a.targets) as f:
        targets = {r["genome"]: r for r in csv.DictReader(f, delimiter="\t")}
    have = set(old["chrom"].to_list())
    covered = {int(s) for s in old.filter(~pl.col("held_out") & (pl.col("species_taxid") > 0))["species_taxid"].to_list()}
    rows, chunks, added, refused, offset = old.to_dicts(), [], [], [], total_old
    for r in taken_rows(found):
        t = targets[r["genome"]]
        sp, code = int(t["species_taxid"]), int(t["code"] or 0)
        name, seq = read_fasta_one((a.scan / r["genome"] / "best.fa").read_text())
        bad = check_sequence(name, seq, r)
        if t["class"] and code == 0:
            bad.append("no mitochondrial genetic code in the taxonomy")
        if name in have:
            bad.append("an accession the store already holds")
        if sp in covered:
            bad.append("the species has a training record in the store already")
        if bad:
            refused.append(dict(genome=r["genome"], species=r["species"], contig=r["contig"], why="; ".join(bad)))
            continue
        codes = G.encode_bases(seq)
        rows.append(new_record(r, len(codes), offset, code, sp))
        chunks.append(codes)
        have.add(name)
        covered.add(sp)
        added.append(dict(genome=r["genome"], species=r["species"], **{"class": r["class"]}, record=name,
                          verdict=r["verdict"], bases=len(codes), scaffold_bases=int(r["length"]),
                          genes_found=int(r["n_genes"]), genes_missing=r["missing"], identity_to_bait=float(r["identity"]),
                          frameshifts=int(r["frameshifts"]), stops=int(r["stops"]), bait_distance=r["bait_distance"],
                          code=code, md5=hashlib.md5(seq.encode()).hexdigest()))
        offset += len(codes)

    table = pl.DataFrame(rows, schema=old.schema)
    a.new.mkdir(parents=True)
    with open(a.new / "bases.u8", "wb") as out:
        old_bases.tofile(out)
        for c in chunks:
            c.tofile(out)
    table.write_parquet(a.new / "contigs.parquet")
    shutil.copy(a.old / "held_out_orders.json", a.new / "held_out_orders.json")

    new_bases = np.fromfile(a.new / "bases.u8", dtype=np.uint8)
    assert new_bases.size == offset and np.array_equal(new_bases[:total_old], old_bases)
    assert table.slice(0, old.height).equals(old)
    held = table["held_out"].to_list()
    digests = [hashlib.md5(new_bases[o:o + e - s].tobytes()).hexdigest()
               for o, s, e in zip(table["offset"].to_list(), table["start"].to_list(), table["end"].to_list())]
    by: dict[str, set] = {}
    for d, h in zip(digests, held):
        by.setdefault(d, set()).add(bool(h))
    crossing = [n for n, d in zip(table["chrom"].to_list(), digests) if len(by[d]) == 2]

    got = {x["genome"]: x for x in added}
    with open(a.old / "roster-with-mito.tsv") as f:
        roster = list(csv.DictReader(f, delimiter="\t"))
    cols = list(roster[0].keys())
    for r in roster:
        x = got.get(r["genome"])
        if x and not r["mito_records"]:
            r["mito_records"], r["mito_sources"], r["no_record_because"] = x["record"], TAKEN[x["verdict"]], ""
    with open(a.new / "roster-with-mito.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in roster:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    species_all = {r["species_taxid"] for r in roster}
    species_with = {r["species_taxid"] for r in roster if r["mito_records"]}
    manifest = dict(
        written=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        rule="mito-v2 with the mitogenomes mito_in_assembly.py found as unlabelled scaffolds of the species' own "
             "assemblies; a roster species' record trains (D18)",
        replaces=str(a.old), old_rows_and_bases_unchanged=True,
        inputs=dict(found=dict(path=str(a.found), md5=md5_file(a.found)),
                    targets=dict(path=str(a.targets), md5=md5_file(a.targets)),
                    old_contigs_md5=md5_file(a.old / "contigs.parquet"), old_bases_md5=md5_file(a.old / "bases.u8")),
        records=table.height, bases=int(offset), records_old=old.height, bases_old=total_old,
        new_records=len(added), added=added, refused=refused,
        training_records=int(sum(not h for h in held)), held_out_records=int(sum(held)),
        roster_species=len(species_all), roster_species_with_a_record=len(species_with),
        roster_genomes_without_a_record=[r["genome"] for r in roster if not r["mito_records"]],
        genetic_codes=sorted(int(c) for c in table["code"].unique().to_list()),
        new_genetic_codes=sorted({int(c) for c in table["code"].unique().to_list()}
                                 - {int(c) for c in old["code"].unique().to_list()}),
        same_sequence_on_both_sides_of_the_split=crossing,
        contigs_md5=md5_file(a.new / "contigs.parquet"), bases_md5=md5_file(a.new / "bases.u8"))
    (a.new / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{a.new}: {table.height:,} records ({len(added)} new, {len(refused)} refused), {offset:,} bases; roster species "
          f"with a record {len(species_with)} of {len(species_all)}; equal sequences across the split: {len(crossing)}")


if __name__ == "__main__":
    main()
