"""Which training genome has its species' mitogenome in the mitochondrial store, matched by taxon, not by name.

    uv run python scripts/kron_dna/mito_roster.py OUT_DIR --run-record RUN/run_record.json --genomes RUN/genomes.tsv \
        --taxdump DIR_WITH_nodes.dmp_AND_names.dmp [--mito mito] [--list NAME=FILE.tsv ...] [--mitoage species.parquet]

Anton, 20 Dec 2026 (DECISIONS D18): a species' mitogenome goes wherever its nuclear genome goes, so every genome a
run trains on needs its mitogenome in the training part of the store. A join by species name misses synonyms and
subspecies; this joins at species rank of NCBI's taxonomy and says where each missing sequence can come from.

**The roster** is what trains: the nuclear genomes of ``--run-record`` (its ``genomes``, roles ``primary`` and
``genome``). A genome's assembly is the ``accession`` column of ``--genomes`` (the run's genome table), else the
first GCF_/GCA_ accession in ``input/genome/<name>/SOURCE.json``, else none: such a genome gets its species from
``BY_HAND`` below (its Latin name, looked up in the taxonomy), and its row says so.

**Three questions to NCBI**, every answer kept under ``OUT_DIR/cache`` (a rerun asks nothing twice):

1. the assembly's report (Datasets v2): the organism's taxon id;
2. the assembly's sequence report, assembled molecules only: its own mitochondrial record, where it has one
   (RefSeq and GenBank accession, length);
3. the store's accessions (E-utilities ``esummary``, nuccore): each record's taxon id and length.

Taxon ids are raised to species rank with ``nodes.dmp``; order and class names come from the same tables.

**Rows of ``roster.tsv``**, one per roster genome: genome, role (primary, flag, table), assembly, identity (how the
species was found), organism, taxid, species_taxid, species, class, order, store_train and store_held (the store's
accessions of that species, by its split of today), name_match (the store names an organism with this row's
Latin name), own_mito, own_mito_genbank and own_mito_len (the assembly's record), mitoage_refseq, one column per
``--list`` (is the genome in that file's ``genome`` column) and ``disposition``:

- ``in store, training``: nothing to fetch; ``in store, held out only``: the records move to training;
  ``in store, both``: the held-out ones move;
- ``missing: the assembly has its own record``: fetch that accession;
- ``missing: MitoAge names a record``: fetch that RefSeq accession;
- ``missing: to search``: no record known here; a search of RefSeq, then GenBank, by taxon is the next step.

``summary.json`` counts the dispositions over genomes and over species, and names the inputs with their md5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

DATASETS = "https://api.ncbi.nlm.nih.gov/datasets/v2"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
AGENT = "mito-roster/1 (python urllib)"

# Genomes the run names by flag, built from sources that carry no NCBI assembly accession in their SOURCE.json.
BY_HAND = {
    "hg38": "Homo sapiens", "chm13v2": "Homo sapiens", "hprc_r2": "Homo sapiens",
    "nmr_t2t_hap1": "Heterocephalus glaber", "mm39": "Mus musculus", "mmus_t2tmhaescv15": "Mus musculus",
    "mm10_b6": "Mus musculus", "mm10_aj": "Mus musculus", "mm10_dba2": "Mus musculus", "mm10_nod": "Mus musculus",
    "mm10_pwk": "Mus musculus", "mm10_wsb": "Mus musculus", "mm10_c3h": "Mus musculus",
    "tgut_btaegut7": "Taeniopygia guttata", "apla_pekin_t2t": "Anas platyrhynchos", "cmyd_rchemyd1": "Chelonia mydas",
    "amis_rallmis1": "Alligator mississippiensis", "acar_ranocar3": "Anolis carolinensis", "drer_grcz13ab": "Danio rerio",
    "olat_hdrr31": "Oryzias latipes", "xtro_xtro10": "Xenopus tropicalis", "amel_hav31": "Apis mellifera",
    "ape_chimp_t2t": "Pan troglodytes", "ape_bonobo_t2t": "Pan paniscus", "ape_gorilla_t2t": "Gorilla gorilla",
    "ape_sorangutan_t2t": "Pongo abelii", "ape_borangutan_t2t": "Pongo pygmaeus", "agam_nwf1": "Anopheles gambiae",
    "dpse_mv25": "Drosophila pseudoobscura", "dsim_prin31": "Drosophila simulans", "dyak_tai18e2": "Drosophila yakuba",
    "gacu_fgasacu3": "Gasterosteus aculeatus", "nfur_grzrimd1": "Nothobranchius furzeri",
    "trub_ftakrub13": "Takifugu rubripes", "amex_ukyamexf1": "Ambystoma mexicanum",
    "cpic_asm1138683v2": "Chrysemys picta", "ntv3_cattle": "Bos taurus", "ntv3_rat": "Rattus norvegicus",
}
ACCESSION = re.compile(r"GC[FA]_\d{9}\.\d+")


# ---------------------------------------------------------------- pure parts (tested)

def species_of(taxid: int, parent: dict[int, int], rank: dict[int, str]) -> int | None:
    """The species-rank ancestor of ``taxid`` (itself when it is a species); None above species or unknown."""
    seen = 0
    while taxid in parent and seen < 100:
        if rank.get(taxid) == "species":
            return taxid
        if parent[taxid] == taxid:
            return None
        taxid, seen = parent[taxid], seen + 1
    return None


def ancestor_at(taxid: int, want: str, parent: dict[int, int], rank: dict[int, str]) -> int | None:
    """The ancestor of ``taxid`` whose rank is ``want`` (order, class), or None."""
    seen = 0
    while taxid in parent and seen < 100:
        if rank.get(taxid) == want:
            return taxid
        if parent[taxid] == taxid:
            return None
        taxid, seen = parent[taxid], seen + 1
    return None


def disposition(train: list[str], held: list[str], own: str, mitoage: str) -> str:
    """What a roster genome needs, from the store's records of its species and the sources known for a missing one."""
    if train and held:
        return "in store, both"
    if train:
        return "in store, training"
    if held:
        return "in store, held out only"
    if own:
        return "missing: the assembly has its own record"
    if mitoage:
        return "missing: MitoAge names a record"
    return "missing: to search"


def binomial(name: str) -> str:
    """Genus and species of an organism name, lower case (the earlier joins' key): 'Canis lupus familiaris' -> 'canis lupus'."""
    return " ".join(name.lower().split()[:2])


def first_accession(source_json: dict) -> str:
    """The first assembly accession a SOURCE.json names, in its homepage, description or file names."""
    text = json.dumps([source_json.get("homepage", ""), source_json.get("description", ""),
                       [f.get("file", "") for f in source_json.get("files", [])],
                       [f.get("url", "") for f in source_json.get("files", [])]])
    m = ACCESSION.search(text)
    return m.group(0) if m else ""


def mito_record(reports: list[dict]) -> dict | None:
    """The mitochondrial assembled molecule of an assembly's sequence report, or None."""
    for r in reports:
        if r.get("assigned_molecule_location_type") == "Mitochondrion" and r.get("role") == "assembled-molecule":
            return {"refseq": r.get("refseq_accession", ""), "genbank": r.get("genbank_accession", ""),
                    "length": int(r.get("length", 0))}
    return None


# ---------------------------------------------------------------- asking NCBI, with a cache

def ask(url: str, data: dict | None, cache: Path, pause: float = 0.4) -> dict:
    """GET (or POST ``data``) a JSON answer, kept in ``cache``; five tries, the wait doubling."""
    if cache.exists():
        return json.loads(cache.read_text())
    body = urllib.parse.urlencode(data).encode() if data else None
    wait = 2.0
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                got = json.loads(r.read().decode())
            if "error" in got and "esummaryresult" not in got:
                raise RuntimeError(str(got["error"])[:200])
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            tmp.write_text(json.dumps(got))
            tmp.rename(cache)
            time.sleep(pause)
            return got
        except Exception as e:                                   # noqa: BLE001 — any failure is retried, then raised
            if attempt == 4:
                raise
            print(f"  retry {attempt + 1} in {wait:.0f} s: {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
            time.sleep(wait)
            wait *= 2
    raise AssertionError("unreachable")


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_taxonomy(folder: Path, wanted_names: set[str]) -> tuple[dict, dict, dict, dict]:
    """parent and rank of every taxon; the scientific name of every taxon; taxon id of each wanted name (any class)."""
    parent, rank = {}, {}
    with open(folder / "nodes.dmp") as f:
        for line in f:
            a = line.split("\t|\t", 3)
            parent[int(a[0])] = int(a[1])
            rank[int(a[0])] = a[2]
    sci, by_name = {}, {}
    low = {n.lower() for n in wanted_names}
    with open(folder / "names.dmp") as f:
        for line in f:
            a = line.rstrip("\t|\n").split("\t|\t")
            if a[3] == "scientific name":
                sci[int(a[0])] = a[1]
            if a[1].lower() in low and (a[3] == "scientific name" or a[1].lower() not in by_name):
                by_name[a[1].lower()] = int(a[0])
    return parent, rank, sci, by_name


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--run-record", type=Path, required=True)
    p.add_argument("--genomes", type=Path, required=True, help="the run's genome table (genome, ..., accession)")
    p.add_argument("--taxdump", type=Path, required=True)
    p.add_argument("--mito", default="mito", help="the mitochondrial store's name under interim/genome")
    p.add_argument("--data", type=Path, default=Path(os.environ.get("KRON_FM_DATA", "data")))
    p.add_argument("--list", action="append", default=[], help="NAME=FILE.tsv with a 'genome' column; repeatable")
    p.add_argument("--mitoage", type=Path, default=None)
    a = p.parse_args()
    import polars as pl

    out, cache = a.out, a.out / "cache"
    out.mkdir(parents=True, exist_ok=True)

    # --- the roster
    record = json.loads(a.run_record.read_text())
    table = {}
    lines = [x for x in a.genomes.read_text().splitlines() if x.strip() and not x.startswith("#")]
    head = lines[0].split("\t")
    for line in lines[1:]:
        row = dict(zip(head, line.split("\t")))
        table[row["genome"]] = row.get("accession", "-")
    roster = []
    for g in record["genomes"]:
        if g["role"] not in ("primary", "genome"):
            continue
        name = g["name"]
        role = "primary" if g["role"] == "primary" else ("table" if name in table else "flag")
        acc, identity = "", ""
        if ACCESSION.fullmatch(table.get(name, "")):
            acc, identity = table[name], "the run's genome table"
        src = a.data / "input" / "genome" / name / "SOURCE.json"
        if src.exists():
            s = first_accession(json.loads(src.read_text()))
            if s and not acc:
                acc, identity = s, "SOURCE.json"
            elif s and s != acc:
                identity += f"; SOURCE.json says {s}"
        if not acc:
            identity = "by hand: Latin name" if name in BY_HAND else "unresolved"
        roster.append(dict(genome=name, role=role, assembly=acc, identity=identity))
    print(f"roster: {len(roster)} nuclear genomes ({Counter(r['role'] for r in roster)}); "
          f"{sum(1 for r in roster if r['assembly'])} with an assembly accession", file=sys.stderr)

    # --- 1. assembly reports
    accs = sorted({r["assembly"] for r in roster if r["assembly"]})
    report = {}
    for i in range(0, len(accs), 50):
        chunk = accs[i:i + 50]
        key = hashlib.md5(",".join(chunk).encode()).hexdigest()[:12]
        got = ask(f"{DATASETS}/genome/accession/{','.join(chunk)}/dataset_report?page_size=100", None,
                  cache / "assembly" / f"{key}.json")
        for r in got.get("reports", []):
            for k in (r.get("accession", ""), r.get("paired_accession", "")):
                if k:
                    report[k] = r
    missing = [x for x in accs if x not in report]
    print(f"assembly reports: {len(accs) - len(missing)} of {len(accs)}; without a report: {missing}", file=sys.stderr)

    # --- 2. each assembly's own mitochondrial record
    own = {}
    for n, acc in enumerate(accs):
        got = ask(f"{DATASETS}/genome/accession/{acc}/sequence_reports?role_filters=assembled-molecule&page_size=1000",
                  None, cache / "sequences" / f"{acc}.json", pause=0.25)
        own[acc] = mito_record(got.get("reports", []))
        if n % 100 == 99:
            print(f"  sequence reports: {n + 1} of {len(accs)}", file=sys.stderr)
    print(f"assemblies with a mitochondrial record of their own: {sum(1 for v in own.values() if v)} of {len(accs)}",
          file=sys.stderr)

    # --- 3. the store's taxon ids
    store = pl.read_parquet(a.data / "interim" / "genome" / a.mito / "contigs.parquet")
    ids = store["chrom"].to_list()
    store_tax, store_len = {}, {}
    for i in range(0, len(ids), 200):
        chunk = ids[i:i + 200]
        key = hashlib.md5(",".join(chunk).encode()).hexdigest()[:12]
        got = ask(f"{EUTILS}/esummary.fcgi", {"db": "nuccore", "id": ",".join(chunk), "retmode": "json", "tool": "mito-roster"},
                  cache / "store" / f"{key}.json")
        res = got.get("result", {})
        for uid in res.get("uids", []):
            r = res[uid]
            store_tax[r["accessionversion"]] = int(r["taxid"])
            store_len[r["accessionversion"]] = int(r["slen"])
        if (i // 200) % 20 == 19:
            print(f"  store summaries: {i + 200} of {len(ids)}", file=sys.stderr)
    unknown = [x for x in ids if x not in store_tax]
    print(f"store records with a taxon id: {len(ids) - len(unknown)} of {len(ids)}; without: {unknown[:10]}", file=sys.stderr)
    wrong_len = [x for x, s, e in zip(ids, store["start"].to_list(), store["end"].to_list())
                 if x in store_len and store_len[x] != e - s]
    print(f"store records whose length differs from NCBI's today: {len(wrong_len)} {wrong_len[:10]}", file=sys.stderr)

    # --- taxonomy
    parent, rank, sci, by_name = load_taxonomy(a.taxdump, set(BY_HAND.values()))
    held_now = dict(zip(ids, store["held_out"].to_list()))
    by_species: dict[int, list[str]] = {}
    for x in ids:
        sp = species_of(store_tax.get(x, -1), parent, rank)
        if sp is not None:
            by_species.setdefault(sp, []).append(x)
    store_names = {binomial(o) for o in store["organism"].to_list()}

    mitoage = {}
    if a.mitoage:
        m = pl.read_parquet(a.mitoage).select("ncbi_species_taxid", "ncbi_taxid", "refseq")
        for sp, tx, ref in m.iter_rows():
            if ref:
                key = sp if sp is not None else species_of(tx, parent, rank) if tx is not None else None
                if key is not None:
                    mitoage.setdefault(int(key), ref)

    lists = {}
    for item in a.list:
        name, path = item.split("=", 1)
        lists[name] = set(pl.read_csv(path, separator="\t", infer_schema_length=0)["genome"].to_list())

    # --- the join
    rows = []
    for r in roster:
        rep = report.get(r["assembly"], {})
        taxid = rep.get("organism", {}).get("tax_id")
        organism = rep.get("organism", {}).get("organism_name", "")
        if taxid is None and r["genome"] in BY_HAND:
            organism = BY_HAND[r["genome"]]
            taxid = by_name.get(organism.lower())
        sp = species_of(int(taxid), parent, rank) if taxid is not None else None
        recs = by_species.get(sp, []) if sp is not None else []
        train = sorted(x for x in recs if not held_now[x])
        held = sorted(x for x in recs if held_now[x])
        o = own.get(r["assembly"]) or {}
        own_acc = o.get("refseq") or o.get("genbank") or ""
        ma = mitoage.get(sp, "") if sp is not None else ""
        order = ancestor_at(sp, "order", parent, rank) if sp is not None else None
        cls = ancestor_at(sp, "class", parent, rank) if sp is not None else None
        row = dict(r, organism=organism, taxid=taxid if taxid is not None else "", species_taxid=sp if sp is not None else "",
                   species=sci.get(sp, "") if sp is not None else "", **{"class": sci.get(cls, "") if cls else ""},
                   order=sci.get(order, "") if order else "", store_train=",".join(train), store_held=",".join(held),
                   name_match=binomial(organism) in store_names if organism else False,
                   own_mito=own_acc, own_mito_genbank=o.get("genbank", ""), own_mito_len=o.get("length", ""),
                   own_mito_in_store=own_acc in held_now if own_acc else False, mitoage_refseq=ma)
        for name, members in lists.items():
            row[name] = r["genome"] in members
        row["disposition"] = disposition(train, held, own_acc, ma) if sp is not None else "species unresolved"
        rows.append(row)
    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(out / "roster.tsv", separator="\t")

    per_species = t.filter(pl.col("species_taxid").cast(pl.Utf8) != "").unique("species_taxid", keep="first")
    summary = {
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "inputs": {"run_record": [str(a.run_record), md5(a.run_record)], "genomes": [str(a.genomes), md5(a.genomes)],
                   "store_contigs": [str(a.data / 'interim' / 'genome' / a.mito / 'contigs.parquet'),
                                     md5(a.data / "interim" / "genome" / a.mito / "contigs.parquet")],
                   "taxdump_nodes": [str(a.taxdump / "nodes.dmp"), md5(a.taxdump / "nodes.dmp")],
                   "lists": {k: v.split("=", 1)[1] for k, v in ((x.split("=", 1)[0], x) for x in a.list)}},
        "genomes": t.height, "species": per_species.height,
        "by_role": dict(Counter(t["role"].to_list())),
        "disposition_genomes": dict(Counter(t["disposition"].to_list())),
        "disposition_species": dict(Counter(per_species["disposition"].to_list())),
        "matched_by_taxon_but_not_by_name": t.filter((pl.col("store_train") + pl.col("store_held") != "")
                                                     & ~pl.col("name_match")).height,
        "matched_by_name_but_not_by_taxon": t.filter((pl.col("store_train") + pl.col("store_held") == "")
                                                     & pl.col("name_match")).height,
        "store_records": len(ids), "store_records_without_taxon": unknown,
        "store_records_length_differs": wrong_len,
        "assemblies_without_report": missing,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "inputs"}, indent=1))


if __name__ == "__main__":
    main()
