"""Look for a species' mitogenome among the short sequences of its own nuclear assembly.

    uv run python scripts/kron_dna/mito_in_assembly.py baits OUT --store MITO_STORE --roster ROSTER_WITH_MITO.tsv \
        --roster-v1 ROSTER.tsv --taxdump DIR --genomes INPUT_GENOME_DIR [--controls-per-class 2]
    uv run python scripts/kron_dna/mito_in_assembly.py scan OUT --index I --miniprot PATH [--threads 4]
    uv run python scripts/kron_dna/mito_in_assembly.py collect OUT

For a roster species with no usable mitogenome record at NCBI (``mito_fetch.py``), the animal's own assembly is
the last place its mitogenome can be: assemblers often leave it as a short unplaced sequence that nobody labelled.
It is found by what it encodes, never by likeness to one genome: the proteins of the nearest relatives in the
mitochondrial store are aligned (miniprot, the species' mitochondrial genetic code, no splicing) to every
sequence of the assembly between ``--min-len`` and ``--max-len`` bases, and a sequence that carries most of the
thirteen protein genes at a mitogenome's length is the mitogenome. A copy inside the nuclear genome (a NUMT) sits
in a long sequence and is never read. A relative's sequence is only bait: nothing of it enters the result.

``baits`` (asks NCBI, answers cached): per species the nearest store species by the taxonomy's lowest common
ancestor, up to ``--relatives`` of them that annotate proteins, their proteins as ``baits/<taxid>.faa``; and
``targets.tsv``, one row per genome to scan. Rows with ``role`` = ``control`` are roster genomes whose assembly is
known to hold its mitogenome under a stated accession: the same search, the species' own record left out of the
baits, must return that accession, or the method does not work in that class and a "none" there means nothing.

``scan`` (one row of ``targets.tsv``, a cluster job): ``scan/<genome>/contigs.tsv``, every sequence with a gene
found, each with its verdict, and ``best.fa``. ``collect``: ``found.tsv``, one row per genome with its verdict:

- ``whole``: at least ``WHOLE_GENES`` of the thirteen genes on one sequence 0.8 to 1.5 times a relative's length;
- ``whole, one unit of a repeat``: the genes on a longer sequence that is the mitogenome several times end to end
  (a circle read round more than once): the sequence equals itself shifted by one mitogenome's length, and one
  such length of it is taken;
- ``long``: the genes on a longer sequence that is no such repeat (joined to something else): never taken;
- ``damaged``: the genes are there with more than ``MAX_BROKEN`` frameshifts and stop codons in them: a copy in
  the nuclear genome or an uncorrected assembly, never taken;
- ``fragment``: fewer genes or a shorter sequence: a partial mitogenome, listed and never taken;
- ``none``: no sequence with ``FRAGMENT_GENES`` genes.

An assembly often holds its mitogenome more than once (the labelled record and unplaced copies of it, 20 Dec:
three of 23 controls), so the sequence chosen is the best by verdict, then genes, then alignment score, and a
control counts as returned when the chosen sequence is its record or equal in genes and score to it. The gene
bar is set for a near relative: with the bait a phylum away the controls showed nine genes on the true record
(lancelet, sea louse), so every verdict is reported with how far the bait was.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
AGENT = "mito-roster/1 (python urllib)"
GENES = ("ATP6", "ATP8", "COX1", "COX2", "COX3", "CYTB", "ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6")
WHOLE_GENES, FRAGMENT_GENES = 11, 3
MAX_BROKEN = 2                        # frameshifts and stop codons over the genes found, for a sequence to be taken
RANK = {"whole": 0, "whole, one unit of a repeat": 1, "long": 2, "damaged": 3, "fragment": 4, "none": 5}
MIN_COVER = 0.6                       # of the bait protein, for a gene to count as found
ROMAN = {"I": "1", "II": "2", "III": "3", "IV": "4", "V": "5", "VI": "6"}


# ---------------------------------------------------------------- pure parts (tested)

def gene_of(gene: str, protein: str = "") -> str:
    """One of the thirteen standard names for a coding sequence's ``gene`` or, failing that, ``protein`` text; ""
    for anything else (a homing endonuclease, an unnamed reading frame)."""
    g = re.sub(r"[\s_\-]", "", gene.upper())
    g = re.sub(r"^MT", "", g) if g.startswith("MT") and len(g) > 3 else g
    m = re.fullmatch(r"(?:CO|COX)(I{1,3}|[123])", g)
    if m:
        return "COX" + ROMAN.get(m.group(1), m.group(1))
    if g in ("CYTB", "COB", "CYB", "COBI"):
        return "CYTB"
    m = re.fullmatch(r"(?:ND|NAD|NADH)([1-6])(L?)", g)
    if m:
        return f"ND{m.group(1)}{m.group(2)}"
    m = re.fullmatch(r"(?:ATP|ATPASE|A)([68])", g)
    if m:
        return "ATP" + m.group(1)
    p = protein.lower()
    m = re.search(r"cytochrome (?:c )?oxidase subunit ([123]|i{1,3})\b", p)
    if m:
        return "COX" + ROMAN.get(m.group(1).upper(), m.group(1))
    if re.search(r"cytochrome b\b|apocytochrome b", p):
        return "CYTB"
    m = re.search(r"nadh[ -](?:dehydrogenase|ubiquinone oxidoreductase)(?: chain| subunit)? ([1-6])(l?)\b", p)
    if m:
        return f"ND{m.group(1)}{m.group(2).upper()}"
    m = re.search(r"atp(?:ase| synthase)(?: f0| fo)?(?: subunit| protein)? (?:a)?([68])\b", p)
    if m:
        return "ATP" + m.group(1)
    return ""


def read_cds_aa(text: str, accession: str) -> list[tuple[str, str]]:
    """(``ACCESSION|GENE``, protein) for each of the thirteen genes in NCBI's ``fasta_cds_aa`` answer; a gene
    annotated twice keeps its longest protein."""
    best: dict[str, str] = {}
    for block in text.split(">")[1:]:
        head, _, body = block.partition("\n")
        seq = re.sub(r"\s", "", body).rstrip("*")
        tag = dict(re.findall(r"\[(\w+)=([^\]]*)\]", head))
        g = gene_of(tag.get("gene", ""), tag.get("protein", ""))
        if g and seq and len(seq) > len(best.get(g, "")):
            best[g] = seq
    return [(f"{accession}|{g}", best[g]) for g in GENES if g in best]


def lineage(taxid: int, parent: dict[int, int]) -> list[int]:
    """``taxid`` and its ancestors, nearest first."""
    out, seen = [], 0
    while taxid in parent and seen < 100:
        out.append(taxid)
        if parent[taxid] == taxid:
            break
        taxid, seen = parent[taxid], seen + 1
    return out


def nearest(target: int, others: dict[int, list[int]], parent: dict[int, int]) -> list[tuple[int, int, int]]:
    """Every other species as (steps up from the target to the lowest common ancestor, that ancestor, species),
    nearest first; the target itself is left out. ``others``: species -> its lineage."""
    up = {t: i for i, t in enumerate(lineage(target, parent))}
    out = []
    for sp, line in others.items():
        if sp == target:
            continue
        for t in line:
            if t in up:
                out.append((up[t], t, sp))
                break
    return sorted(out)


def paf_genes(lines, min_cover: float = MIN_COVER) -> dict[str, dict[str, dict]]:
    """miniprot's PAF as contig -> gene -> the best alignment of that gene there (cover of the bait protein,
    identity, frameshifts, stop codons, where on the contig); alignments under ``min_cover`` are dropped."""
    out: dict[str, dict[str, dict]] = {}
    for line in lines:
        a = line.rstrip("\n").split("\t")
        if len(a) < 12 or a[5] == "*":
            continue
        gene = a[0].rsplit("|", 1)[-1]
        cover = (int(a[3]) - int(a[2])) / max(int(a[1]), 1)
        if cover < min_cover:
            continue
        tag = {t[:2]: t[5:] for t in a[12:]}
        hit = dict(cover=round(cover, 3), identity=round(int(a[9]) / max(int(a[10]), 1), 3), bait=a[0].split("|")[0],
                   frameshifts=int(tag.get("fs", 0)), stops=int(tag.get("st", 0)), start=int(a[7]), end=int(a[8]),
                   strand=a[4], score=int(tag.get("AS", 0)))
        was = out.setdefault(a[5], {}).get(gene)
        if was is None or (hit["score"], hit["cover"]) > (was["score"], was["cover"]):
            out[a[5]][gene] = hit
    return out


def verdict(n_genes: int, length: int, relative_len: int, broken: int = 0, unit: int = 0) -> str:
    """The module's verdicts. ``broken``: frameshifts and stop codons over the genes found; ``unit``: the length of
    one copy when the sequence is the mitogenome several times end to end, else 0."""
    if n_genes < FRAGMENT_GENES:
        return "none"
    if n_genes < WHOLE_GENES or length < 0.8 * relative_len:
        return "fragment"
    if broken > MAX_BROKEN:
        return "damaged"
    if length <= 1.5 * relative_len:
        return "whole"
    return "whole, one unit of a repeat" if unit else "long"


def unit_of_repeat(seq: str, lo: int, hi: int, k: int = 24, step: int = 400, least: float = 0.98) -> tuple[int, float]:
    """(length of one copy, identity) when ``seq`` equals itself shifted by a length within ``lo``..``hi`` (a circle
    read round more than once), else (0, 0.0). The shift is the commonest distance from a ``k``-mer to its next
    exact copy, tried every ``step`` bases; the identity is the share of equal bases between the sequence and
    itself at that shift, which must reach ``least``."""
    seq = seq.upper()
    gaps: dict[int, int] = {}
    for i in range(0, max(len(seq) - k, 0), step):
        j = seq.find(seq[i:i + k], i + 1)
        if j > 0 and lo <= j - i <= hi:
            gaps[j - i] = gaps.get(j - i, 0) + 1
    if not gaps:
        return 0, 0.0
    p = max(gaps, key=gaps.get)
    n = len(seq) - p
    if n < 0.5 * min(p, len(seq) - p + 1) or n <= 0:
        return 0, 0.0
    same = sum(1 for a, b in zip(seq[:n], seq[p:]) if a == b) / n
    return (p, round(same, 4)) if same >= least else (0, 0.0)


def returned(contig: str, expected: str) -> bool:
    """Whether a control's sequence is the one expected: one of its accessions (comma separated), version aside."""
    return bool(contig) and contig.split(".")[0] in {e.split(".")[0] for e in expected.split(",") if e}


def best_contig(rows: list[dict]) -> dict | None:
    """Of an assembly's sequences with genes: the best verdict, then the most genes, then the highest summed
    alignment score, then the one labelled a mitochondrion."""
    return max(rows, key=lambda r: (-RANK.get(r.get("verdict", "none"), 9), r["n_genes"], r["score"],
                                    bool(r.get("named_mitochondrion"))), default=None)


def same_copy(best: dict, rows: list[dict], expected: str) -> bool:
    """Whether the chosen sequence stands for a control's record: it is the record, or the record is among the
    sequences found with the same genes and an alignment score within one part in a hundred (a second copy)."""
    if returned(best.get("contig", ""), expected):
        return True
    rec = next((r for r in rows if returned(r["contig"], expected)), None)
    return bool(rec) and rec["genes"] == best["genes"] and abs(int(rec["score"]) - int(best["score"])) <= 0.01 * int(rec["score"])


def keep_lengths(records, min_len: int, max_len: int):
    """From (header, chunks-of-sequence) pairs, those whose length is within the bounds or whose header names a
    mitochondrion; a long sequence is counted and dropped without being joined."""
    for head, chunks, length in records:
        named = "mitochond" in head.lower()
        if min_len <= length <= max_len or (named and length <= 10 * max_len):
            yield head, "".join(chunks), named


# ---------------------------------------------------------------- files and NCBI

def fasta_records(path: Path, max_len: int):
    """(header, chunks, length) per sequence of a FASTA (.gz or plain), a sequence over 10 x ``max_len`` kept as
    its length only."""
    cmd = ["zcat", str(path)] if str(path).endswith(".gz") else ["cat", str(path)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    head, chunks, length = None, [], 0
    for line in proc.stdout:
        if line.startswith(">"):
            if head is not None:
                yield head, chunks, length
            head, chunks, length = line[1:].rstrip("\n"), [], 0
        else:
            s = line.rstrip("\n")
            length += len(s)
            if length <= 10 * max_len:
                chunks.append(s)
            elif chunks:
                chunks = []
    if head is not None:
        yield head, chunks, length
    if proc.wait() != 0:
        raise RuntimeError(f"{cmd[0]} {path}: exit {proc.returncode}")


def fetch_text(url: str, data: dict, cache: Path, pause: float = 0.4) -> str:
    """POST and keep a text answer; five tries, the wait doubling."""
    if cache.exists():
        return cache.read_text()
    wait = 2.0
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(), headers={"User-Agent": AGENT})
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read().decode()
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            tmp.write_text(raw)
            tmp.rename(cache)
            time.sleep(pause)
            return raw
        except Exception as e:                                   # noqa: BLE001 — any failure is retried, then raised
            if attempt == 4:
                raise
            print(f"  retry {attempt + 1} in {wait:.0f} s: {type(e).__name__}: {str(e)[:120]}", file=sys.stderr)
            time.sleep(wait)
            wait *= 2
    raise AssertionError("unreachable")


def read_tsv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], cols: list[str]) -> None:
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    tmp.rename(path)


def assembly_fasta(folder: Path) -> Path | None:
    """The assembly's sequence file in a genome's input folder: the largest FASTA there."""
    files = [p for p in folder.glob("*") if re.search(r"\.(fna|fa|fasta)(\.gz)?$", p.name)]
    files += [p for p in folder.glob("ncbi/**/*") if re.search(r"\.(fna|fa|fasta)(\.gz)?$", p.name)]
    return max(files, key=lambda p: p.stat().st_size, default=None)


TARGET_COLS = ["genome", "role", "expected", "species_taxid", "species", "class", "order", "code", "fasta",
               "relatives", "relative_species", "relative_rank", "relative_len", "bait_genes", "why"]


def baits(a) -> None:
    import pyarrow.parquet as pq
    parent, rank = {}, {}
    code = {}
    with open(a.taxdump / "nodes.dmp") as f:
        for line in f:
            x = line.split("\t|\t", 9)
            parent[int(x[0])], rank[int(x[0])], code[int(x[0])] = int(x[1]), x[2], int(x[8])
    store = pq.read_table(a.store / "contigs.parquet").to_pylist()
    by_species: dict[int, list[dict]] = {}
    for r in store:
        by_species.setdefault(int(r["species_taxid"]), []).append(r)
    lines = {sp: lineage(sp, parent) for sp in by_species}
    roster = read_tsv(a.roster)
    own = {r["genome"]: ",".join(x for x in (r["own_mito"], r["own_mito_genbank"]) if x) for r in read_tsv(a.roster_v1)}
    targets = [dict(r, role="target", expected="") for r in roster if not r["mito_records"]]
    per_class: dict[str, int] = {}
    for r in sorted(roster, key=lambda r: r["genome"]):          # controls: the classes of the targets, a few each
        if r["mito_records"] and own.get(r["genome"]) and r["class"] in {t["class"] for t in targets} \
                and per_class.get(r["class"], 0) < a.controls_per_class:
            per_class[r["class"]] = per_class.get(r["class"], 0) + 1
            targets.append(dict(r, role="control", expected=own[r["genome"]]))
    (a.out / "baits").mkdir(parents=True, exist_ok=True)
    rows = []
    for t in targets:
        sp = int(t["species_taxid"])
        fasta = assembly_fasta(a.genomes / t["genome"])
        row = dict(genome=t["genome"], role=t["role"], expected=t["expected"], species_taxid=sp, species=t["species"],
                   order=t["order"], code=code.get(sp, ""), fasta=fasta or "", why=t.get("no_record_because", ""))
        row["class"] = t["class"]
        used, faa = [], []
        for steps, anc, rel in nearest(sp, lines, parent):
            recs = sorted(by_species[rel], key=lambda r: (not r["chrom"].startswith("NC_"), -(r["end"] - r["start"])))
            acc = recs[0]["chrom"]
            text = fetch_text(f"{EUTILS}/efetch.fcgi", {"db": "nuccore", "id": acc, "rettype": "fasta_cds_aa",
                                                         "retmode": "text", "tool": "mito-roster"},
                              a.out / "ncbi" / f"{acc}.cds_aa.txt")
            prot = read_cds_aa(text, acc)
            if len(prot) < WHOLE_GENES:
                continue
            used.append((acc, recs[0]["organism"], rank.get(anc, "") or "clade", recs[0]["end"] - recs[0]["start"], len(prot)))
            faa += prot
            if len(used) == a.relatives:
                break
        with open(a.out / "baits" / f"{sp}.faa", "w") as f:
            for name, seq in faa:
                f.write(f">{name}\n{seq}\n")
        row.update(relatives=",".join(u[0] for u in used), relative_species=",".join(u[1] for u in used),
                   relative_rank=",".join(u[2] for u in used),
                   relative_len=sorted(u[3] for u in used)[len(used) // 2] if used else "",
                   bait_genes=",".join(str(u[4]) for u in used))
        rows.append(row)
        print(f"{row['genome']}\t{row['role']}\t{row['species']}\t{row['relative_rank']}\t{row['relative_species']}", flush=True)
    write_tsv(a.out / "targets.tsv", rows, TARGET_COLS)
    print(f"{len(rows)} genomes ({sum(r['role'] == 'control' for r in rows)} controls) -> {a.out / 'targets.tsv'}")


CONTIG_COLS = ["contig", "verdict", "length", "unit", "unit_identity", "n_genes", "genes", "missing", "identity",
               "frameshifts", "stops", "score", "n_share", "named_mitochondrion", "header"]


def scan(a) -> None:
    t = read_tsv(a.out / "targets.tsv")[a.index]
    out = a.out / "scan" / t["genome"]
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    n_all, n_kept, named, kept = 0, 0, [], {}
    cand = out / "candidates.fa"
    with open(cand, "w") as f:
        def counted():
            nonlocal n_all
            for rec in fasta_records(Path(t["fasta"]), a.max_len):
                n_all += 1
                yield rec
        for head, seq, is_named in keep_lengths(counted(), a.min_len, a.max_len):
            name = head.split()[0]
            kept[name] = (head, len(seq), round(1 - sum(seq.upper().count(b) for b in "ACGT") / max(len(seq), 1), 6))
            n_kept += 1
            if is_named:
                named.append(name)
            f.write(f">{name}\n{seq}\n")
    read_s = time.time() - start
    rows = []
    if n_kept:
        paf = out / "miniprot.paf"
        with open(paf, "w") as f:
            subprocess.run([a.miniprot, "-S", "-T", str(t["code"] or 1), "-t", str(a.threads), "-N", "200", "-p", "0.2",
                            "--outs=0.2", "--outn=200", str(cand), str(a.out / "baits" / f"{t['species_taxid']}.faa")],
                           stdout=f, check=True)
        with open(paf) as f:
            found = paf_genes(f)
        seqs = {h.split()[0]: q for h, q, _ in keep_lengths(fasta_records(cand, 10 * a.max_len), 0, 10 * a.max_len)
                if h.split()[0] in found}
        rel = int(t["relative_len"] or 0)
        for name, genes in found.items():
            head, length, n_share = kept[name]
            broken = sum(h["frameshifts"] + h["stops"] for h in genes.values())
            unit, unit_id = (unit_of_repeat(seqs[name], int(0.8 * rel), int(1.5 * rel))
                             if rel and len(genes) >= WHOLE_GENES and length > 1.5 * rel else (0, 0.0))
            rows.append(dict(contig=name, verdict=verdict(len(genes), length, rel, broken, unit), unit=unit or "",
                             unit_identity=unit_id or "",
                             length=length, n_genes=len(genes), genes=",".join(g for g in GENES if g in genes),
                             missing=",".join(g for g in GENES if g not in genes),
                             identity=round(sum(h["identity"] for h in genes.values()) / len(genes), 3),
                             frameshifts=sum(h["frameshifts"] for h in genes.values()),
                             stops=sum(h["stops"] for h in genes.values()), score=sum(h["score"] for h in genes.values()),
                             n_share=n_share, named_mitochondrion=name in named, header=head[:200]))
        rows.sort(key=lambda r: (RANK[r["verdict"]], -r["n_genes"], -r["score"]))
    write_tsv(out / "contigs.tsv", rows, CONTIG_COLS)
    best = best_contig(rows)
    if best:
        seq = seqs[best["contig"]]
        if best["unit"]:
            seq = seq[:int(best["unit"])]
        (out / "best.fa").write_text(f">{best['contig']} {best['verdict']}, {len(seq)} bases\n{seq}\n")
    copies = sum(1 for r in rows if RANK[r["verdict"]] <= 1)
    control_ok = same_copy(best, rows, t["expected"]) if best and t["role"] == "control" else None
    summary = dict(genome=t["genome"], sequences=n_all, kept=n_kept, named_mitochondrion=named,
                   contigs_with_a_gene=len(rows), whole_copies=copies, control_ok=control_ok,
                   read_seconds=round(read_s), seconds=round(time.time() - start),
                   min_len=a.min_len, max_len=a.max_len, best=best)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    cand.unlink()
    print(json.dumps(summary))


FOUND_COLS = ["genome", "role", "species", "class", "order", "verdict", "control_ok", "bait_distance", "contig", "length",
              "unit", "unit_identity", "relative_len", "n_genes", "missing", "identity", "frameshifts", "stops", "n_share",
              "named_mitochondrion", "whole_copies", "expected", "relative_rank", "relative_species", "sequences", "kept",
              "other_contigs_with_genes", "why"]


def collect(a) -> None:
    rows = []
    for t in read_tsv(a.out / "targets.tsv"):
        p = a.out / "scan" / t["genome"] / "summary.json"
        row = {k: t[k] for k in ("genome", "role", "species", "class", "order", "expected", "relative_rank",
                                 "relative_species", "relative_len", "why")}
        if not p.exists():
            rows.append(dict(row, verdict="not scanned"))
            continue
        s = json.loads(p.read_text())
        b = s["best"] or {}
        v = b.get("verdict", "none") if b else "none"
        ok = ""
        if t["role"] == "control":
            ok = str(bool(s.get("control_ok")) and RANK[v] <= 1).lower()
        rows.append(dict(row, verdict=v, control_ok=ok, bait_distance=t["relative_rank"].split(",")[0],
                         sequences=s["sequences"], kept=s["kept"], whole_copies=s.get("whole_copies", ""),
                         other_contigs_with_genes=max(s["contigs_with_a_gene"] - 1, 0),
                         **{k: b.get(k, "") for k in ("contig", "length", "unit", "unit_identity", "n_genes", "missing",
                                                      "identity", "frameshifts", "stops", "n_share", "named_mitochondrion")}))
    write_tsv(a.out / "found.tsv", rows, FOUND_COLS)
    for role in ("control", "target"):
        r = [x for x in rows if x["role"] == role]
        tally: dict[str, int] = {}
        for x in r:
            tally[x["verdict"]] = tally.get(x["verdict"], 0) + 1
        print(role, len(r), tally, "controls returned:" + str(sum(x["control_ok"] == "true" for x in r)) if role == "control" else "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baits")
    b.add_argument("out", type=Path)
    b.add_argument("--store", type=Path, required=True)
    b.add_argument("--roster", type=Path, required=True)
    b.add_argument("--roster-v1", type=Path, required=True)
    b.add_argument("--taxdump", type=Path, required=True)
    b.add_argument("--genomes", type=Path, required=True)
    b.add_argument("--relatives", type=int, default=3)
    b.add_argument("--controls-per-class", type=int, default=2)
    s = sub.add_parser("scan")
    s.add_argument("out", type=Path)
    s.add_argument("--index", type=int, required=True)
    s.add_argument("--miniprot", default="miniprot")
    s.add_argument("--threads", type=int, default=4)
    s.add_argument("--min-len", type=int, default=3_000)
    s.add_argument("--max-len", type=int, default=100_000)
    c = sub.add_parser("collect")
    c.add_argument("out", type=Path)
    a = p.parse_args()
    {"baits": baits, "scan": scan, "collect": collect}[a.cmd](a)


if __name__ == "__main__":
    main()
