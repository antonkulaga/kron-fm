"""One table of every experiment on disk with what its source says about the sample: species, tissue term, donor,
sex, age, life stage, health, strain, treatment, and whether the track is a measurement at all.

Input: the track inventory's ``experiments.tsv`` (``track_inventory.py``) and a folder of ENCODE metadata fetched
beforehand (no signal data): ``report-experiments.tsv`` (ENCODE's report of every Experiment with the donor fields),
``single/<accession>.json`` for accessions the report lacks (other record types), ``files/<accession>.json`` for
tracks known by a file accession only, ``report-HumanDonor.tsv`` and ``report-MouseDonor.tsv`` (the donor records). Rows of other sources keep their inventory columns and are named by source.

FANTOM5 CAGE rows (``CNhs`` libraries) take FANTOM5's own sample tables when ``--fantom-sheets`` names their folder
(``HumanSamples2.0.sdrf.xlsx``, ``MouseSamples2.3.sdrf.xlsx``, as published under ``datafiles/LATEST/basic``) and
``--fantom-select`` the selection tables the stores were built from (``prep_fantom_ctss.py``; the file name in
their ``url`` holds the library and FANTOM5's sample id). The table names no donor: "donor1" in a description is
counted within one cell type, so ``donors`` stays empty and the description is kept whole in ``biosample_summary``.

    uv run python scripts/kron_dna/sample_annotation.py EXPERIMENTS.tsv ENCODE_DIR OUT_DIR \
        [--fantom-sheets DIR --fantom-select SELECT.tsv ...]
"""
from __future__ import annotations

import collections
import csv
import json
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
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


XL = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
NOT_STATED = ("", "na", "n/a", "?", "u", "unclassifiable", "select cell type", "anatomical system")
SEX = {"m": "male", "f": "female", "male": "male", "female": "female", "mixed": "mixed", "mixture": "mixed"}


def read_xlsx(path: Path) -> list[dict]:
    """A spreadsheet's first sheet as one dict per row under its header row (text and numbers as text; the
    standard library is enough for a flat table, and no spreadsheet package is a dependency here)."""
    with zipfile.ZipFile(path) as z:
        strings = ["".join(t.text or "" for t in si.iter(XL + "t"))
                   for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(XL + "si")]
        rows = []
        for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(XL + "row"):
            cells = {}
            for c in r.findall(XL + "c"):
                v = c.find(XL + "v")
                text = "" if v is None else strings[int(v.text)] if c.get("t") == "s" else (v.text or "")
                cells[re.match(r"[A-Z]+", c.get("r")).group(0)] = text.strip()
            rows.append(cells)
    head = rows[0] if rows else {}
    return [{head[k]: v for k, v in r.items() if k in head} for r in rows[1:]]


def stated(value: str) -> str:
    """A cell of FANTOM5's sample table, '' where it says nothing (its many spellings of undefined)."""
    v = (value or "").strip()
    return "" if v.lower() in NOT_STATED or v.lower().startswith(("undefined", "unknown")) else v


def fantom_sample(row: dict) -> dict:
    """Our fields from one row of FANTOM5's sample table. The header's own misspellings are matched by the word
    in brackets. A plain number in the human table's age column is years (161 of the 164 rows that also say
    "N years old" agree; the three that do not are kept as written, the age here and the stage beside it);
    any other age text is kept as it stands, without a unit."""
    get = lambda word: next((v for k, v in row.items() if word in k.lower().replace(" ", "")), "")
    species = re.search(r"\(([^)]+)\)", get("[species]"))
    species = species.group(1) if species else stated(get("[species]"))
    age = stated(get("[age]"))
    cell, tissue = stated(get("[celltype]")), stated(get("[tissue]"))
    if cell.lower().startswith("cell mixture"):
        cell = ""
    out = dict(species=species, sex=SEX.get(get("[sex]").lower(), ""), age=age,
               age_units="year" if species == "Homo sapiens" and re.fullmatch(r"\d+(\.\d+)?", age) else "",
               life_stage=stated(get("[developmentalstage]")), biosample_term=cell or tissue,
               biosample_term_id=stated(get("[ff_ontology]")), biosample_class=stated(get("[category]")),
               biosample_summary="; ".join(x for x in (get("[description]"), tissue and f"tissue: {tissue}",
                                                        cell and f"cell type: {cell}") if x),
               lab=stated(get("[provider]")))
    return out


def fantom_samples(select_tables: list[Path], sheets: list[Path]) -> dict:
    """Library (``CNhs...``) -> our fields: the selection tables give each library's FANTOM5 sample id (the
    file name is ``<description>.<library>.<sample id>.<assembly>...``, percent-encoded twice in the table),
    the sample tables give the sample."""
    samples = {}
    for p in sheets:
        samples.update({r.get("Source Name", ""): r for r in read_xlsx(p)})
    out = {}
    for p in select_tables:
        with p.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                name = urllib.parse.unquote(urllib.parse.unquote(r["url"].rsplit("/", 1)[-1]))
                m = re.search(r"\.(CNhs\d+)\.([^.]+)\.", name)
                if m and m.group(2) in samples:
                    out[m.group(1)] = fantom_sample(samples[m.group(2)])
    return out


def annotate(inventory: list[dict], report: dict, single: dict, files: dict, audit: dict | None = None,
             fantom: dict | None = None) -> list[dict]:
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
            add.update((fantom or {}).get(e, {}))            # FANTOM5's own sample table, where given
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


def main(experiments: Path, encode: Path, out: Path,
         fantom_sheets: Path = typer.Option(None, help="folder of FANTOM5's *Samples*.sdrf.xlsx"),
         fantom_select: list[Path] = typer.Option([], help="selection table of a FANTOM5 CAGE store (repeat)")) -> None:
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
    fantom = fantom_samples(fantom_select, sorted(fantom_sheets.glob("*Samples*.sdrf.xlsx"))) if fantom_sheets else {}
    rows = annotate(inventory, report, single, files, audit, fantom)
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
    f5 = [r for r in rows if r["source"] == "FANTOM5 CAGE"]
    summary = dict(encode_report_fetched=stamp, rows=len(rows), by_source=dict(by_source.most_common()),
                   not_measured=dict(collections.Counter((r["measured"], r["genome"], r["stores"]) and
                                                         f"{r['measured']} | {r['genome']} | {r['stores']}"
                                                         for r in rows if r["measured"] != "yes")),
                   fantom5_rows=len(f5), fantom5_libraries_in_the_sample_tables=len(fantom),
                   filled_of_fantom5_rows={k: sum(filled(r, k) for r in f5)
                                           for k in ("species", "biosample_term", "sex", "age", "life_stage")},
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
