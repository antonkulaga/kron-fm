"""A new version of the mitochondrial store: every training species' mitogenome in it, split with its nuclear genome.

    uv run python scripts/kron_dna/mito_store_v2.py NEW_DIR --old OLD_DIR --roster roster.tsv \
        --fetched FETCH_DIR/fetched.tsv --chosen FETCH_DIR/chosen.tsv --gb FETCH_DIR/gb --taxdump DIR_WITH_nodes.dmp

DECISIONS D18 (Anton, 20 Dec 2026): a species' mitogenome goes wherever its nuclear genome goes. Every genome of
the roster trains, so every record of a roster species is a training record here, whatever its order; records of
species with no nuclear genome in the runs keep the old split by order.

``NEW_DIR`` must not exist: a store is never written over. The old store's rows and bases are kept as they are
and in their order (every old ``offset`` holds), and the fetched records follow, read from their GenBank flat
files by the store's own reader (``kron_dna.genome.read_genbank``) and encoded by ``encode_bases``.

A record NCBI marks ``UNVERIFIED`` is left out and listed in the manifest unless ``--take-unverified`` is given: a
doubtful sequence under a species' name is worse than a species listed as missing.

**The genetic code of a new record.** ``code`` is the context a model reads the sequence under. The reader takes
it from the record's coding sequences and says 1 when the record annotates none, which is the standard code and
wrong for an animal mitochondrion. So a record with no annotated coding sequence gets the mitochondrial genetic
code NCBI's taxonomy gives its species (``nodes.dmp``), and ``code_source`` says which of the two it was; where an
annotated record disagrees with the taxonomy, the record is kept and the manifest lists it.

``contigs.parquet``: the old columns (chrom, start, end, offset, code, circular, organism, kingdom, held_out) with

- ``held_out``: the split of this version (false for every record of a roster species);
- ``held_out_v1``: the old store's flag (null for a new record);
- ``source``: ``refseq release (v1)`` for an old record; ``assembly``, ``mitoage``, ``refseq search`` or
  ``genbank search`` for a new one (``mito_fetch.py``);
- ``code_source``: ``record`` (its coding sequences) or ``taxonomy`` (a new record without any);
- ``species_taxid``: NCBI's species-rank taxon, known for roster species only (0 elsewhere);
- ``roster_genomes``: the roster genomes of the record's species, comma-joined ("" for none).

``manifest.json``: the rule, the inputs with their md5, counts by split and source, the records that moved from
held out to training, genetic codes the old store did not have (a model's context table may lack them),
sequences that are letter-for-letter equal on both sides of the split, and roster species still without a record.
``roster-with-mito.tsv``: every roster genome with its records in this store, or the reason there is none.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

OLD_SOURCE = "refseq release (v1)"


def species_records(roster: list[dict]) -> tuple[dict[str, list[str]], dict[str, str]]:
    """From roster rows: the roster genomes of each species taxon, and the species taxon of each old store record
    the roster matched (its ``store_train`` and ``store_held`` accessions)."""
    genomes: dict[str, list[str]] = {}
    of_record: dict[str, str] = {}
    for r in roster:
        sp = str(r["species_taxid"])
        if not sp:
            continue
        genomes.setdefault(sp, []).append(r["genome"])
        for acc in (r["store_train"] + "," + r["store_held"]).split(","):
            if acc:
                of_record[acc] = sp
    return genomes, of_record


def new_split(held_v1: bool | None, in_roster: bool) -> bool:
    """D18: a roster species' record trains; any other keeps the old flag (a new record has none and trains)."""
    if in_roster:
        return False
    return bool(held_v1)


def code_of(record_code: int, annotated_cds: int, taxonomy_code: int | None) -> tuple[int, str]:
    """The genetic code of a fetched record and where it came from: its own coding sequences when it annotates any,
    else the taxonomy's mitochondrial code of its species; with neither, the reader's value, said to be unknown."""
    if annotated_cds > 0:
        return int(record_code), "record"
    if taxonomy_code is not None:
        return int(taxonomy_code), "taxonomy"
    return int(record_code), "unknown"


def mito_codes(nodes: Path, wanted: set[int]) -> dict[int, int]:
    """The mitochondrial genetic code id of each wanted taxon, from ``nodes.dmp`` (its ninth field)."""
    out = {}
    with open(nodes) as f:
        for line in f:
            tid = int(line[:line.index("\t")])
            if tid in wanted:
                out[tid] = int(line.split("\t|\t")[8])
    return out


def crossing_duplicates(digests: list[str], held: list[bool], names: list[str]) -> list[list[str]]:
    """Groups of records with the same sequence digest that lie on both sides of the split."""
    by: dict[str, list[int]] = {}
    for i, d in enumerate(digests):
        by.setdefault(d, []).append(i)
    return [[names[i] for i in idx] for idx in by.values()
            if len(idx) > 1 and len({held[i] for i in idx}) == 2]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("new", type=Path)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--fetched", type=Path, required=True)
    p.add_argument("--chosen", type=Path, required=True, help="mito_fetch's chosen.tsv: why a species has no record")
    p.add_argument("--gb", type=Path, required=True)
    p.add_argument("--taxdump", type=Path, required=True)
    p.add_argument("--take-unverified", action="store_true",
                   help="also take records NCBI marks UNVERIFIED (left out and listed otherwise)")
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
    roster = pl.read_csv(a.roster, separator="\t", infer_schema_length=0).fill_null("").to_dicts()
    genomes, of_record = species_records(roster)
    fetched = pl.read_csv(a.fetched, separator="\t", infer_schema_length=0).fill_null("").to_dicts()
    unverified = [f for f in fetched if f["accession"] and str(f.get("unverified", "")).lower() == "true"]
    left_out = [] if a.take_unverified else unverified
    usable = [f for f in fetched if f["accession"] and not f["problems"] and f not in left_out]
    refused = [dict(accession=f["accession"], species=f["species"], problems=f["problems"]) for f in fetched
               if f["accession"] and f["problems"]]

    tax_code = mito_codes(a.taxdump / "nodes.dmp", {int(f["species_taxid"]) for f in usable})
    rows, code_differs = [], []
    for r in old.iter_rows(named=True):
        sp = of_record.get(r["chrom"], "")
        rows.append(dict(r, held_out=new_split(r["held_out"], bool(sp)), held_out_v1=r["held_out"], source=OLD_SOURCE,
                         code_source="record",
                         species_taxid=int(sp) if sp else 0, roster_genomes=",".join(genomes.get(sp, []))))
    have = set(old["chrom"].to_list())
    chunks, offset, doubled = [], total_old, []
    for f in usable:
        with open(a.gb / f"{f['accession']}.gb") as fh:
            rec = next(G.read_genbank(fh))
        if rec["accession"] in have:
            doubled.append(rec["accession"])
            continue
        have.add(rec["accession"])
        codes = G.encode_bases(rec["sequence"])
        chunks.append(codes)
        sp = str(f["species_taxid"])
        code, code_source = code_of(rec["transl_table"], int(f["annotated_cds"] or 0), tax_code.get(int(sp)))
        if code_source == "record" and tax_code.get(int(sp)) not in (None, code):
            code_differs.append(dict(accession=rec["accession"], species=f["species"], record=code, taxonomy=tax_code[int(sp)]))
        rows.append(dict(chrom=rec["accession"], start=0, end=len(codes), offset=offset, code=code,
                         circular=bool(rec["circular"]), organism=rec["organism"],
                         kingdom=rec["lineage"][1] if len(rec["lineage"]) > 1 else "", held_out=False, held_out_v1=None,
                         source=f["source"], code_source=code_source, species_taxid=int(sp), roster_genomes=",".join(genomes.get(sp, []))))
        offset += len(codes)

    table = pl.DataFrame(rows, schema_overrides={"held_out_v1": pl.Boolean}, infer_schema_length=None)
    a.new.mkdir(parents=True)
    with open(a.new / "bases.u8", "wb") as out:
        old_bases.tofile(out)
        for c in chunks:
            c.tofile(out)
    table.write_parquet(a.new / "contigs.parquet")
    shutil.copy(a.old / "held_out_orders.json", a.new / "held_out_orders.json")

    # --- checks written into the manifest
    new_bases = np.fromfile(a.new / "bases.u8", dtype=np.uint8)
    assert new_bases.size == offset and np.array_equal(new_bases[:total_old], old_bases)
    names, held = table["chrom"].to_list(), table["held_out"].to_list()
    digests = [hashlib.md5(new_bases[o:o + e - s].tobytes()).hexdigest()
               for o, s, e in zip(table["offset"].to_list(), table["start"].to_list(), table["end"].to_list())]
    moved = table.filter(pl.col("held_out_v1") & ~pl.col("held_out"))
    in_store_species = {str(s) for s in table.filter(pl.col("species_taxid") > 0)["species_taxid"].to_list()}
    out_rows, without = [], []
    by_species: dict[str, dict] = {}
    for sp_, chrom_, source_ in table.filter(pl.col("species_taxid") > 0).select("species_taxid", "chrom", "source").iter_rows():
        e = by_species.setdefault(str(sp_), {"chrom": [], "source": []})
        e["chrom"].append(chrom_)
        e["source"].append(source_)
    reasons = {str(c["species_taxid"]): c["reason"] for c in
               pl.read_csv(a.chosen, separator="\t", infer_schema_length=0).fill_null("").to_dicts() if c["reason"]}
    reasons.update({str(f["species_taxid"]): f["problems"] for f in fetched if f["problems"]})
    reasons.update({str(f["species_taxid"]): f"its only record, {f['accession']}, is marked UNVERIFIED by NCBI: left out"
                    for f in left_out})
    for r in roster:
        sp = str(r["species_taxid"])
        e = by_species.get(sp)
        why = "" if e else ("species unresolved" if not sp else reasons.get(sp, "not fetched"))
        out_rows.append(dict(genome=r["genome"], role=r["role"], assembly=r["assembly"], species_taxid=sp,
                             species=r["species"], **{"class": r["class"]}, order=r["order"],
                             mito_records=",".join(e["chrom"]) if e else "",
                             mito_sources=",".join(sorted(set(e["source"]))) if e else "",
                             was_held_out_only=bool(r["store_held"]) and not r["store_train"], no_record_because=why))
        if not e:
            without.append(r["genome"])
    pl.DataFrame(out_rows, infer_schema_length=None).write_csv(a.new / "roster-with-mito.tsv", separator="\t")

    old_codes = set(old["code"].unique().to_list())
    manifest = {
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rule": "DECISIONS D18: a species' mitogenome goes wherever its nuclear genome goes; every roster genome "
                "trains, so every record of a roster species is a training record; other species keep the split by "
                "order of the old store (held_out_orders.json)",
        "replaces": str(a.old), "old_rows_and_bases_unchanged": True,
        "inputs": {"old_contigs_md5": md5_file(a.old / "contigs.parquet"), "old_bases_md5": md5_file(a.old / "bases.u8"),
                   "roster": [str(a.roster), md5_file(a.roster)], "fetched": [str(a.fetched), md5_file(a.fetched)],
                   "chosen": [str(a.chosen), md5_file(a.chosen)]},
        "records": table.height, "bases": int(offset), "records_v1": old.height, "bases_v1": total_old,
        "new_records": table.height - old.height, "new_by_source": dict(table.filter(pl.col("source") != OLD_SOURCE)
                                                                         .group_by("source").len().iter_rows()),
        "training_records": int((~table["held_out"]).sum()), "held_out_records": int(table["held_out"].sum()),
        "held_out_records_v1": int(old["held_out"].sum()),
        "moved_to_training": moved["chrom"].to_list(),
        "moved_to_training_species": moved["species_taxid"].n_unique(),
        "roster_genomes": len(roster), "roster_species": len(genomes),
        "roster_species_with_a_record": len(set(genomes) & in_store_species),
        "roster_genomes_without_a_record": without,
        "roster_records_held_out": table.filter((pl.col("roster_genomes") != "") & pl.col("held_out")).height,
        "new_genetic_codes": sorted(set(table["code"].unique().to_list()) - old_codes),
        "new_records_by_code_source": dict(table.filter(pl.col("source") != OLD_SOURCE).group_by("code_source").len().iter_rows()),
        "new_records_by_code": {str(k): v for k, v in table.filter(pl.col("source") != OLD_SOURCE).group_by("code").len()
                                .sort("code").iter_rows()},
        "annotated_code_differs_from_taxonomy": code_differs,
        "new_records_not_circular": table.filter((pl.col("source") != OLD_SOURCE) & ~pl.col("circular"))["chrom"].to_list(),
        "unverified_taken": [f["accession"] for f in unverified if f not in left_out],
        "unverified_left_out": [dict(accession=f["accession"], species=f["species"], length=f["length"]) for f in left_out],
        "same_sequence_on_both_sides_of_the_split": crossing_duplicates(digests, held, names),
        "fetched_but_refused": refused, "fetched_but_already_in_the_store": doubled,
        "contigs_md5": md5_file(a.new / "contigs.parquet"), "bases_md5": md5_file(a.new / "bases.u8"),
    }
    (a.new / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 12 else f"{len(v)} entries") for k, v in manifest.items()
                      if k != "inputs"}, indent=1))


if __name__ == "__main__":
    main()
