"""Fetch the mitogenome of every roster species the mitochondrial store lacks, each with its provenance.

    uv run python scripts/kron_dna/mito_fetch.py OUT_DIR --roster ROSTER_DIR/roster.tsv [--dry]

Reads ``roster.tsv`` of ``mito_roster.py`` and works per species (several genomes of one species need one
mitogenome). For a species whose disposition starts with ``missing`` the record is taken from the first source
that has one:

1. ``assembly``: the mitochondrial record of one of the species' own roster assemblies (RefSeq accession, else
   GenBank), the same animal the nuclear genome came from;
2. ``mitoage``: the RefSeq accession MitoAge names for the species;
3. ``refseq search``: nuccore, the species' taxon with everything under it, mitochondrial, RefSeq, 8 to 200 kb;
4. ``genbank search``: the same without RefSeq, the title saying "complete";
5. ``genbank search, any title``: the same with no word asked of the title, for the records an assembly project
   deposits as "genome assembly, organelle: mitochondrion" or "mitochondrion, whole genome sequence".

A record whose title says "partial" is never taken. Among the rest a verified record goes before one NCBI marks
"UNVERIFIED", then the longest wins, the newest among equals; every candidate seen is kept in ``candidates.json``
and the choice is made anew from it at each run. A species with no record is written with the reason (none, or
only partial ones) and the day it was searched: a statement about NCBI on that day, not about the species.

Each record is fetched as a GenBank flat file with its sequence (``gb/<accession>.gb``), read back with the
store's own reader (``kron_dna.genome.read_genbank``) and checked: one record, a sequence of the length NCBI
states, bases A, C, G, T or IUPAC codes. ``fetched.tsv``: species_taxid, species, class, order, genomes (the roster
genomes of the species), accession, source, title, length, circular, transl_table and annotated_cds (how many
coding sequences state a genetic code; with none, ``transl_table`` is the reader's default of 1 and means
nothing), unverified, n_share (the share of bases that are not A, C, G or T), md5 (of the flat file), fetched_at. ``--dry`` chooses and writes ``chosen.tsv``
without fetching a sequence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
AGENT = "mito-roster/1 (python urllib)"
COMPLETE = "(complete genome[Title] OR complete mitochondrial genome[Title] OR complete sequence[Title])"


def search_term(species_taxid: int, kind: str) -> str:
    """The nuccore query for a species' mitogenome: the taxon and all under it, mitochondrial, genomic, 8 to 200 kb;
    ``kind`` is one of the three search sources."""
    base = f"txid{species_taxid}[Organism:exp] AND mitochondrion[filter] AND biomol_genomic[PROP] AND 8000:200000[SLEN]"
    return base + {"refseq search": " AND srcdb_refseq[PROP]", "genbank search": f" AND {COMPLETE}",
                   "genbank search, any title": ""}[kind]


def usable(candidates: list[dict]) -> list[dict]:
    """Candidates that can stand for a whole mitogenome: a title saying "partial" rules a record out."""
    return [c for c in candidates if "partial" not in c.get("title", "").lower()]


def pick(candidates: list[dict]) -> dict | None:
    """Of the usable candidates: a verified one before an "UNVERIFIED" one, then the longest, the newest among
    equals (``slen``, ``updatedate`` as NCBI writes it, YYYY/MM/DD)."""
    c = usable(candidates)
    if not c:
        return None
    return max(c, key=lambda x: (not x.get("title", "").startswith("UNVERIFIED"), int(x["slen"]), x.get("updatedate", ""),
                                 x["accessionversion"]))


SOURCES = ("assembly", "mitoage", "refseq search", "genbank search", "genbank search, any title")


def choose(tried: list[dict]) -> tuple[dict | None, str, str]:
    """The record, its source and, when there is none, the reason, from what each source returned, in the sources' order."""
    partial = False
    for source in SOURCES:
        for t in tried:
            if t["source"] != source:
                continue
            got = pick(t["found"])
            if got is not None:
                return got, source, ""
            partial = partial or bool(t["found"])
    return None, "none", ("only records called partial in nuccore for the taxon" if partial
                          else "no mitochondrial genome record in nuccore for the taxon")


def per_species(rows: list[dict]) -> list[dict]:
    """One entry per species of the roster rows: its genomes, the store's records, and the sources known for it."""
    out: dict[str, dict] = {}
    for r in rows:
        sp = str(r["species_taxid"])
        if not sp:
            continue
        e = out.setdefault(sp, dict(species_taxid=sp, species=r["species"], cls=r["class"], order=r["order"], genomes=[],
                                    in_store=False, own=[], mitoage=""))
        e["genomes"].append(r["genome"])
        e["in_store"] = e["in_store"] or bool(r["store_train"] or r["store_held"])
        if r["own_mito"] and r["own_mito"] not in e["own"]:
            e["own"].append(r["own_mito"])
        e["mitoage"] = e["mitoage"] or r["mitoage_refseq"]
    return list(out.values())


def check_record(rec: dict, stated_len: int | None) -> list[str]:
    """What is wrong with a fetched record, as a list of words; empty when it can enter the store."""
    bad = []
    seq = rec.get("sequence", "")
    if not seq:
        bad.append("no sequence")
    if stated_len is not None and len(seq) != stated_len:
        bad.append(f"length {len(seq)} against NCBI's {stated_len}")
    odd = set(seq) - set("ACGTRYSWKMBDHVN")
    if odd:
        bad.append(f"letters {''.join(sorted(odd))}")
    return bad


def get(url: str, data: dict, text: bool = False, pause: float = 0.4):
    body = urllib.parse.urlencode(data).encode()
    wait = 2.0
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, data=body, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read().decode()
            time.sleep(pause)
            if text:
                return raw
            got = json.loads(raw)
            if "error" in got:
                raise RuntimeError(str(got["error"])[:200])
            return got
        except Exception as e:                                   # noqa: BLE001 — any failure is retried, then raised
            if attempt == 4:
                raise
            print(f"  retry {attempt + 1} in {wait:.0f} s: {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
            time.sleep(wait)
            wait *= 2


def summaries(ids: list[str]) -> list[dict]:
    if not ids:
        return []
    res = get(f"{EUTILS}/esummary.fcgi", {"db": "nuccore", "id": ",".join(ids), "retmode": "json", "tool": "mito-roster"})["result"]
    return [res[u] for u in res.get("uids", [])]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    import polars as pl

    from kron_dna import genome as G

    out = a.out
    (out / "gb").mkdir(parents=True, exist_ok=True)
    rows = pl.read_csv(a.roster, separator="\t", infer_schema_length=0).fill_null("").to_dicts()
    species = [s for s in per_species(rows) if not s["in_store"]]
    print(f"{len(species)} species of the roster without a record in the store", file=sys.stderr)

    cand_path = out / "candidates.json"
    seen = json.loads(cand_path.read_text()) if cand_path.exists() else {}

    def keep() -> None:
        tmp = cand_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(seen))
        tmp.rename(cand_path)

    chosen = []
    for n, s in enumerate(species):
        sp = s["species_taxid"]
        entry = seen.setdefault(sp, {"searched": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tried": []})
        for source in SOURCES:                                   # ask a source only while none before it gave a record
            if choose(entry["tried"])[0] is not None:
                break
            if any(t["source"] == source for t in entry["tried"]):
                continue
            if source == "assembly":
                if s["own"]:
                    entry["tried"].append({"source": source, "ids": s["own"], "found": summaries(s["own"])})
            elif source == "mitoage":
                if s["mitoage"]:
                    entry["tried"].append({"source": source, "ids": [s["mitoage"]], "found": summaries([s["mitoage"]])})
            else:
                term = search_term(int(sp), source)
                ids = get(f"{EUTILS}/esearch.fcgi", {"db": "nuccore", "term": term, "retmax": 50, "retmode": "json",
                                                     "tool": "mito-roster"})["esearchresult"].get("idlist", [])
                entry["tried"].append({"source": source, "term": term, "found": summaries(ids)})
                entry["searched"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            keep()
        ch, source, reason = choose(entry["tried"])
        entry["chosen"] = None if ch is None else {"source": source, **{k: ch.get(k) for k in (
            "accessionversion", "title", "slen", "taxid", "updatedate", "createdate", "topology", "sourcedb")}}
        chosen.append(dict(species_taxid=sp, species=s["species"], **{"class": s["cls"]}, order=s["order"],
                           genomes=",".join(s["genomes"]), accession=ch["accessionversion"] if ch else "",
                           source=source, title=ch["title"] if ch else "", length=int(ch["slen"]) if ch else 0,
                           unverified=bool(ch) and ch["title"].startswith("UNVERIFIED"),
                           reason="" if ch else f"{reason}, searched {entry['searched'][:10]}"))
        if n % 25 == 24:
            print(f"  chosen for {n + 1} of {len(species)}", file=sys.stderr)
    keep()
    pl.DataFrame(chosen, infer_schema_length=None).write_csv(out / "chosen.tsv", separator="\t")
    have = [c for c in chosen if c["accession"]]
    from collections import Counter
    print(f"chosen: {dict(Counter(c['source'] for c in chosen))}", file=sys.stderr)
    if a.dry:
        return

    fetched = []
    for n, c in enumerate(have):
        path = out / "gb" / f"{c['accession']}.gb"
        if not path.exists():
            raw = get(f"{EUTILS}/efetch.fcgi", {"db": "nuccore", "id": c["accession"], "rettype": "gbwithparts",
                                                "retmode": "text", "tool": "mito-roster"}, text=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(raw)
            tmp.rename(path)
            when = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        else:
            when = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(path.stat().st_mtime))
        with open(path) as fh:
            recs = list(G.read_genbank(fh))
        bad = ["not one record"] if len(recs) != 1 else check_record(recs[0], c["length"])
        r = recs[0] if recs else {}
        seq = r.get("sequence", "")
        fetched.append(dict(c, accession_read=r.get("accession", ""), circular=r.get("circular", ""),
                            transl_table=r.get("transl_table", ""), annotated_cds=path.read_text().count("/transl_table="),
                            organism=r.get("organism", ""),
                            n_share=round(sum(1 for b in seq if b not in "ACGT") / max(len(seq), 1), 6),
                            md5=hashlib.md5(path.read_bytes()).hexdigest(), fetched_at=when, problems="; ".join(bad)))
        if n % 25 == 24:
            print(f"  fetched {n + 1} of {len(have)}", file=sys.stderr)
    t = pl.DataFrame(fetched, infer_schema_length=None)
    t.write_csv(out / "fetched.tsv", separator="\t")
    print(json.dumps({"species_without_store_record": len(species), "with_a_record": len(have),
                      "without": len(chosen) - len(have), "by_source": dict(Counter(c["source"] for c in chosen)),
                      "fetched_with_problems": t.filter(pl.col("problems") != "").height if t.height else 0}, indent=1))


if __name__ == "__main__":
    main()
