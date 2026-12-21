"""One table of every experiment on disk with what its source says about the sample: species, tissue term, donor,
sex, age, life stage, health, strain, treatment, and whether the track is a measurement at all.

Input: the track inventory's ``experiments.tsv`` (``track_inventory.py``) and a folder of ENCODE metadata fetched
beforehand (no signal data): ``report-experiments.tsv`` (ENCODE's report of every Experiment with the donor fields),
``single/<accession>.json`` for accessions the report lacks (other record types), ``files/<accession>.json`` for
tracks known by a file accession only, ``report-HumanDonor.tsv`` and ``report-MouseDonor.tsv`` (the donor records). Rows of other sources keep their inventory columns and are named by source.

    uv run python scripts/kron_dna/sample_annotation.py EXPERIMENTS.tsv ENCODE_DIR OUT_DIR
"""
from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path

import typer

ENCSR, ENCFF = re.compile(r"ENCSR[0-9A-Z]{6}"), re.compile(r"ENCFF[0-9A-Z]{6}")
# report column -> ours; a replicate-level field holds one value per replicate, comma separated
FIELDS = {"Organism": "species", "Biosample term name": "biosample_term", "biosample_ontology.term_id": "biosample_term_id",
          "Biosample classification": "biosample_class", "Biosample summary": "biosample_summary",
          "replicates.library.biosample.donor.accession": "donors", "replicates.library.biosample.sex": "sex",
          "replicates.library.biosample.age": "age", "replicates.library.biosample.age_units": "age_units",
          "Life stage": "life_stage", "replicates.library.biosample.health_status": "health_status",
          "replicates.library.biosample.donor.ethnicity": "ethnicity",
          "replicates.library.biosample.donor.strain_name": "strain", "Biosample treatment": "treatment",
          "replicates.library.biosample.genetic_modifications.category": "genetic_modification",
          "replicates.library.biosample.disease_term_name": "disease", "Lab": "lab", "Date released": "date_released",
          "Assay title": "encode_assay", "Status": "encode_status"}
AUDIT = {"audit.ERROR.category": "encode_audit_error", "audit.NOT_COMPLIANT.category": "encode_audit_not_compliant",
         "audit.WARNING.category": "encode_audit_warning", "Perturbed": "encode_perturbed",
         "Replication type": "replication_type"}
ADDED = ["source", "measured", "role", "condition", "encode_experiment", *FIELDS.values(), "n_donors", *AUDIT.values()]
OTHER = (("CNhs", "FANTOM5 CAGE"), ("BLUE", "Blueprint"), ("GSE", "GEO series"), ("GTEx", "GTEx"), ("TCGA", "TCGA"),
         ("4DNF", "4D Nucleome file"), ("SRR", "SRA run"), ("SRX", "SRA experiment"), ("ERR", "ENA run"),
         ("ERX", "ENA experiment"), ("DRR", "DDBJ run"), ("DRX", "DDBJ experiment"), ("T2T_", "T2T consortium"),
         ("liver_chip_villar2015", "Villar 2015 liver ChIP-seq"), ("Encode ", "ENCODE methylation, by biosample name"))


# What a store family's targets are, for rows no ENCODE record answers: (prefix of the store's name, measured).
# A row whose stores match none of these and has no ENCODE record is "unchecked", never "yes" (the first table of
# 21 Dec read every unresolved row as measured, and so listed a model's scores as measurements).
STORE_KIND = (
    ("esm2-missense", "no: scores of the protein language model ESM-2, an auxiliary target"),
    ("cage-fantom5", "yes"), ("liver-chip-villar2015", "yes"), ("cpg-wreath", "yes"), ("splice-usage-gtex", "yes"), ("splice-usage-local-gtex", "yes"),
    ("splice-site-usage-gtex", "yes"), ("reporter-lentimpra", "yes"), ("strain-esc-atac", "yes"),
    ("strain-hep-rna", "yes"), ("cage-k562-pilot", "yes"), ("chip-t2t", "yes"), ("rna-proseq-t2t", "yes"),
    ("ntv3", "yes"), ("4dn-", "yes"), ("microc-", "yes"))


def store_kind(stores: str) -> str:
    """What the row's stores hold, from their names: one answer for all of them, else "unchecked"."""
    kinds = set()
    for name in filter(None, stores.split(",")):
        hit = [m for prefix, m in STORE_KIND if name.startswith(prefix)]
        kinds.add(hit[0] if hit else ("yes" if "-realigned-t2t-" in name else "unchecked"))
    return kinds.pop() if len(kinds) == 1 else "unchecked"


def distinct(value: str) -> str:
    """A replicate-level field as its distinct values in order, comma separated ('' for none; 'unknown' kept)."""
    seen = []
    for v in (value or "").split(","):
        v = v.strip()
        if v and v not in seen:
            seen.append(v)
    return ",".join(seen)


def condition_of(out: dict) -> str:
    """What was done to the sample or is known of its state, in one cell: treatment, genetic modification,
    disease; '' when the record names none. The store's own label usually keeps the cell or tissue name alone."""
    parts = [f"{name}: {out[k]}" for name, k in (("treated", "treatment"), ("modified", "genetic_modification"),
                                                  ("disease", "disease")) if out.get(k)]
    return "; ".join(parts)


def from_report(row: dict, audit: dict | None = None) -> dict:
    out = {ours: distinct(row.get(theirs, "")) for theirs, ours in FIELDS.items()}
    out["n_donors"] = str(len(out["donors"].split(","))) if out["donors"] else "0"
    out["role"] = "control" if out["encode_assay"].lower().startswith("control") else "experiment"
    out["condition"] = condition_of(out)
    out.update({ours: distinct((audit or {}).get(theirs, "")) for theirs, ours in AUDIT.items()})
    return out


def from_record(j: dict) -> dict:
    """What a record of another type says itself (an Annotation or a functional characterization experiment)."""
    bo = j.get("biosample_ontology") or {}
    org = j.get("organism") or {}
    out = dict.fromkeys(FIELDS.values(), "")
    out.update(species=org.get("scientific_name", "") if isinstance(org, dict) else "",
               biosample_term=bo.get("term_name", ""), biosample_term_id=bo.get("term_id", ""),
               biosample_class=bo.get("classification", ""), biosample_summary=j.get("biosample_summary", "") or "",
               life_stage=j.get("relevant_life_stage", "") or "", lab=(j.get("lab") or {}).get("title", ""),
               date_released=j.get("date_released", "") or "", n_donors="0")
    if j.get("relevant_timepoint"):
        out.update(age=str(j["relevant_timepoint"]), age_units=j.get("relevant_timepoint_units", ""))
    return out


def annotate(inventory: list[dict], report: dict, single: dict, files: dict, audit: dict | None = None) -> list[dict]:
    rows = []
    for x in inventory:
        e = x["experiment"] or ""
        add = dict.fromkeys(ADDED, "")
        add["measured"] = "unchecked"
        via = files.get(e, {}).get("dataset", "").strip("/").split("/")[-1] if ENCFF.fullmatch(e) else e
        if ENCSR.fullmatch(via) and via in report:
            add.update(from_report(report[via], (audit or {}).get(via)), encode_experiment=via, measured="yes",
                       source="ENCODE experiment" if via == e else "ENCODE experiment, known by its file")
        elif ENCSR.fullmatch(via) and via in single:
            j = single[via]
            kind = j["@type"][0]
            add.update(from_record(j), encode_experiment=via, measured="yes")
            if kind == "Annotation":
                add["measured"] = "unchecked"
                soft = sorted({(s.get("software") or {}).get("name", "?") for s in j.get("software_used", [])
                               if isinstance(s, dict)})
                add["source"] = f"ENCODE annotation: {j.get('annotation_type', '?')}"
                if j.get("annotation_type") == "imputation":
                    add["measured"] = "no: predicted by " + (",".join(soft) or "a model")
            else:
                add["source"] = "ENCODE " + re.sub(r"(?<!^)(?=[A-Z])", " ", kind).lower()
        elif ENCSR.fullmatch(via) or ENCFF.fullmatch(e):
            add["source"] = "ENCODE, record not fetched"
        else:
            add["source"] = next((name for prefix, name in OTHER if e.startswith(prefix)), "other")
            add["measured"] = store_kind(x.get("stores", ""))
        rows.append({**x, **add})
    return rows


DONOR = {"Sex": "sex", "Age": "age", "Age units": "age_units", "Life stage": "life_stage", "Ethnicity": "ethnicity",
         "Health status": "health_status", "strain_name": "strain", "Organism": "species",
         "External resources": "external_ids"}


ALSO = {"strain_name": "Strain name", "Sex": "sex", "Age": "age", "Age units": "age_units",   # the mouse report's
        "Life stage": "life_stage", "Ethnicity": "ethnicity", "Health status": "health_status"}  # header spelling


def donor_table(rows: list[dict], donors: dict) -> list[dict]:
    """One row per donor of the annotated rows: the donor record's own fields (one person or strain, so age and
    sex stay paired), and what we hold of it: rows, distinct experiments, experiments it shares with another donor
    (a pool), assays and tissue terms."""
    seen: dict = {}
    for r in rows:
        for d in filter(None, r["donors"].split(",")):
            e = seen.setdefault(d, dict(rows=0, experiments=set(), pooled=set(), assays=collections.Counter(),
                                        tissues=collections.Counter(), genomes=set()))
            e["rows"] += 1
            e["experiments"].add(r["encode_experiment"])
            if int(r["n_donors"] or 0) > 1:
                e["pooled"].add(r["encode_experiment"])
            e["assays"][r["assay"]] += 1
            e["tissues"][r["biosample_term"]] += 1
            e["genomes"].add(r["genome"])
    out = []
    for d, e in sorted(seen.items(), key=lambda kv: (-len(kv[1]["experiments"]), kv[0])):
        rec = donors.get(d, {})
        out.append(dict(donor=d, in_donor_report="yes" if rec else "no",
                        **{ours: rec.get(theirs) or rec.get(ALSO.get(theirs, ""), "") for theirs, ours in DONOR.items()},
                        experiments=len(e["experiments"]), experiments_pooled_with_other_donors=len(e["pooled"]),
                        rows=e["rows"], genomes=",".join(sorted(e["genomes"])),
                        assays="; ".join(f"{a} {n}" for a, n in e["assays"].most_common()),
                        tissues="; ".join(f"{t} {n}" for t, n in e["tissues"].most_common(8))))
    return out


def main(experiments: Path, encode: Path, out: Path) -> None:
    csv.field_size_limit(10 ** 9)
    inventory = list(csv.DictReader(experiments.open(), delimiter="\t"))
    with (encode / "report-experiments.tsv").open() as f:
        stamp = f.readline().split("\t")[0]
        report = {r["Accession"]: r for r in csv.DictReader(f, delimiter="\t")}
    single = {p.stem: json.loads(p.read_text()) for p in (encode / "single").glob("*.json")}
    files = {p.stem: json.loads(p.read_text()) for p in (encode / "files").glob("*.json")}
    audit = {}
    if (encode / "report-audit.tsv").exists():        # ENCODE's own quality flags per experiment
        with (encode / "report-audit.tsv").open() as f:
            f.readline()
            audit = {r["Accession"]: r for r in csv.DictReader(f, delimiter="\t")}
    rows = annotate(inventory, report, single, files, audit)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "experiments-annotated.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    donors = {}
    for p in sorted(encode.glob("report-*Donor.tsv")):
        with p.open() as f:
            f.readline()
            donors.update({r["Accession"]: r for r in csv.DictReader(f, delimiter="\t")})
    dtab = donor_table(rows, donors)
    with (out / "donors.tsv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dtab[0]), delimiter="\t")
        w.writeheader()
        w.writerows(dtab)
    filled = lambda r, k: bool(r[k]) and set(r[k].split(",")) != {"unknown"}
    by_source = collections.Counter(r["source"] for r in rows)
    enc = [r for r in rows if r["source"].startswith("ENCODE experiment")]
    summary = dict(encode_report_fetched=stamp, rows=len(rows), by_source=dict(by_source.most_common()),
                   not_measured=dict(collections.Counter((r["measured"], r["genome"], r["stores"]) and
                                                         f"{r['measured']} | {r['genome']} | {r['stores']}"
                                                         for r in rows if r["measured"] != "yes")),
                   encode_experiment_rows=len(enc),
                   filled_of_encode_experiment_rows={k: sum(filled(r, k) for r in enc) for k in FIELDS.values()},
                   experiments_with_more_than_one_donor=len({r["encode_experiment"] for r in enc
                                                             if int(r["n_donors"] or 0) > 1}),
                   donors_missing_from_the_donor_reports=sum(d["in_donor_report"] == "no" for d in dtab),
                   distinct_donors=len({d for r in enc for d in r["donors"].split(",") if d}),
                   distinct_donors_by_species={sp: len({d for r in enc if r["species"] == sp
                                                        for d in r["donors"].split(",") if d})
                                               for sp in sorted({r["species"] for r in enc})})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    json.dump(summary, sys.stdout, indent=1)


if __name__ == "__main__":
    typer.run(main)
