"""A next version of the mitochondrial store with the mitogenomes found in the species' own assemblies.

    uv run python scripts/kron_dna/mito_store_add.py NEW_DIR --old OLD_DIR --found FOUND.tsv --targets TARGETS.tsv \
        --scan SCAN_DIR

``mito_in_assembly.py`` finds, for a roster species with no mitogenome record at NCBI, the mitogenome among the
short unlabelled sequences of the species' own nuclear assembly. This adds those it took (verdict ``whole`` or
``whole, one unit of a repeat``; role ``target``) to the store, and the middle turn of a ``long`` one that
:func:`turn_read_by_rule` passes. ``NEW_DIR`` must not exist; the old store's rows (every column) and bases are
kept as they are and first, so every old ``offset`` holds; the new records follow. A scaffold the old store
already holds is listed as such and passed over.

A new record:

- ``chrom``: the scaffold's accession in the assembly (the sequence is that scaffold, or one unit of it);
- ``source``: ``own assembly, unlabelled scaffold``, ``own assembly, one unit of a repeated scaffold``,
  ``own assembly, scaffold cut to one turn of the circle`` or ``own assembly, the middle turn of a scaffold read
  round the circle more than once``;
- ``circular``: true for a unit of a repeat, a scaffold cut to one turn and a middle turn (the scaffold read
  round the circle more than once, so one unit is the whole circle); false for a whole scaffold whose two ends
  do not meet;
- ``code``: the mitochondrial genetic code NCBI's taxonomy gives the species, as the search's ``targets.tsv``
  holds it (``code_source`` = ``taxonomy``);
- ``held_out``: false (decision D18: a species' mitogenome goes wherever its nuclear genome goes, and every
  roster genome trains); ``held_out_v1``: null;
- ``organism``, ``species_taxid``, ``roster_genomes``: from the search's target row; ``kingdom``: Metazoa (the
  roster's species without a record are all animals).

**A whole scaffold whose two ends overlap** (a circle read a little more than once: the review of the first
additions, 21 Dec 2026, found five between 1.10 and 1.49 turns, under the scan's 1.5) is looked for at every
length (:func:`end_overlap`: the overlap and the edit distance between the scaffold's first and last bases over
it). Up to ``MAX_OVERLAP_EDITS`` edits per base of overlap it is cut to one turn and is circular; above that,
and for a ``long`` scaffold, :func:`turn_read_by_rule` decides: the turn from the scaffold's middle, where every
base comes from the pass further from a scaffold end, when the passes agree as the rule asks and the turn's
genes read through; else refused, with what was measured.

A sequence is refused, and listed with the reason, when its file does not match its row (name, length), holds
more than 5 % unknown bases, bears an accession the store already holds, its species already has a training
record in the store, its ends overlap inexactly, or ``--leave-out`` names its genome (a table ``genome``, ``why``:
records a review found unresolved).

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


CUT = "own assembly, scaffold cut to one turn of the circle"
MAX_OVERLAP_EDITS = 0.003      # edits per base of overlap up to which the two ends count as one stretch read twice
MIDDLE = "own assembly, the middle turn of a scaffold read round the circle more than once"
BLOCK = 500                    # bases of a turn compared at a time with the scaffold's other pass over them
MAX_DIFFERING = 0.15           # share of a turn's blocks that may differ from the other pass
MAX_TURN = 1.5                 # a turn longer than this many times the relative's mitogenome is not taken
MIN_COVER = 0.6                # of the bait protein, for a gene to count as found (the scan's own floor)


# ---------------------------------------------------------------- pure parts (tested)

def edit_distance(x: str, y: str, band: int) -> int:
    """The edit distance of ``x`` and ``y`` when it is at most ``band``, else ``band + 1`` (a banded alignment:
    cells further than ``band`` from the diagonal are never the cheapest way for such a distance)."""
    if abs(len(x) - len(y)) > band:
        return band + 1
    big = band + 1
    prev = {j: j for j in range(0, min(len(y), band) + 1)}
    for i in range(1, len(x) + 1):
        cur, lo, hi = {}, max(0, i - band), min(len(y), i + band)
        xi = x[i - 1]
        for j in range(lo, hi + 1):
            best = prev.get(j, big) + 1
            if j:
                best = min(best, cur.get(j - 1, big) + 1, prev.get(j - 1, big) + (xi != y[j - 1]))
            cur[j] = min(best, big)
        prev = cur
    return min(prev.get(len(y), big), big)


def end_overlap(seq: str, k: int = 32, step: int = 16, least: int = 3) -> tuple[int, int]:
    """(overlap, edits) when the end of ``seq`` repeats its start, as a circle read past its origin does: the
    overlap's length and the edit distance between the first and the last ``overlap`` bases; (0, 0) when the ends
    do not meet. The shift is the commonest distance between a ``k``-mer of the first half and its last copy at
    least half the sequence further on, seen at ``least`` places or more; any overlap length is found, the short
    ones the scan's 1.5-turn rule passes over."""
    seq, n = seq.upper(), len(seq)
    shifts: dict[int, int] = {}
    for i in range(0, max(n // 2 - k, 0), step):
        j = seq.rfind(seq[i:i + k])
        if j - i >= n // 2:
            shifts[j - i] = shifts.get(j - i, 0) + 1
    if not shifts:
        return 0, 0
    p = max(shifts, key=shifts.get)
    if shifts[p] < least:
        return 0, 0
    over = n - p
    return over, edit_distance(seq[:over], seq[p:], max(64, over // 16))


def one_turn(seq: str, verdict: str) -> tuple[str, str, bool, int, int, str]:
    """(sequence to store, source, circular, overlap, edits, why refused or '') for a taken row's sequence as the
    scan left it. A unit of a repeat is stored as it is. A whole scaffold is searched for an end overlap: none,
    stored whole and not circular; near exact, cut to one turn; else refused."""
    if verdict != "whole":
        return seq, TAKEN[verdict], True, 0, 0, ""
    over, edits = end_overlap(seq)
    if not over:
        return seq, TAKEN[verdict], False, 0, 0, ""
    if edits <= MAX_OVERLAP_EDITS * over:
        return seq[:len(seq) - over], CUT, True, over, edits, ""
    return seq, TAKEN[verdict], False, over, edits, (f"its ends overlap over {over:,} bases with {edits} edits: not cut, "
                                                    "to be read by hand")


def period(seq: str, least: int, k: int = 24, step: int = 50, places: int = 3) -> int:
    """The length of one turn of a scaffold that is a circle read round more than once: the commonest distance from
    a ``k``-mer to its next exact copy at least ``least`` bases on (the short repeats of a control region are
    passed over), seen at ``places`` or more; 0 when there is none."""
    seq = seq.upper()
    gaps: dict[int, int] = {}
    for i in range(0, max(len(seq) - k, 0), step):
        j = seq.find(seq[i:i + k], i + least)
        if j > 0:
            gaps[j - i] = gaps.get(j - i, 0) + 1
    if not gaps:
        return 0
    p = max(gaps, key=gaps.get)
    return p if gaps[p] >= places else 0


def gene_hits(paf: str, contig: str) -> list[dict]:
    """The scan's protein alignments on ``contig`` (miniprot's PAF, the query named ``accession|GENE``): gene, start,
    end, residues matched, frameshifts and stop codons of each, and the share of the bait protein it covers
    (unrounded: 301 of 502 residues is under a floor of 0.6 and must stay under it)."""
    out = []
    for line in paf.splitlines():
        a = line.split("\t")
        if len(a) < 12 or a[5] != contig:
            continue
        tag = {x[:2]: x[5:] for x in a[12:] if x[2:5] == ":i:"}
        out.append(dict(gene=a[0].split("|")[-1], start=int(a[7]), end=int(a[8]), match=int(a[9]),
                        frameshifts=int(tag.get("fs", 0)), stops=int(tag.get("st", 0)),
                        cover=(int(a[3]) - int(a[2])) / max(int(a[1]), 1)))
    return out


def middle_turn(seq: str, p: int, hits: list[dict] = (), k: int = 24, reach: int = 3000) -> tuple[int, int]:
    """(start, end) of one turn of the circle near the scaffold's middle, so that every base of it lies as far
    from a scaffold end as the scaffold allows: from a ``k``-mer to its next exact copy about ``p`` on. The start
    is the position nearest to ``(len - p) // 2`` that has such a copy and lies in no gene of ``hits``; (0, 0)
    when none within ``reach``."""
    seq, n, slack = seq.upper(), len(seq), max(p // 20, 64)
    inside = lambda x: any(h["start"] <= x < h["end"] for h in hits)
    mid = max((n - p) // 2, 0)
    for d in range(reach):
        for s in ((mid + d, mid - d) if d else (mid,)):
            if s < 0 or s + p - slack + k > n or inside(s):
                continue
            j = seq.find(seq[s:s + k], s + p - slack, s + p + slack + k)
            if j > 0 and not inside(j):
                return s, j
    return 0, 0


def other_pass_edits(seq: str, q: int, length: int, p: int, k: int = 20, band: int = 80) -> int | None:
    """The edit distance (capped at ``band`` + 1) between ``seq[q:q + length]`` and the scaffold's other pass over
    the same stretch, found where one of its ``k``-mers lies about ``p`` further on or back; the least over the
    places found; None when none is found."""
    n, slack, x = len(seq), max(p // 20, 64), seq[q:q + length]
    best, tried = None, set()
    for a in range(0, len(x) - k + 1, 20):
        for sign in (1, -1):
            lo = q + a + sign * p - slack
            j = seq.find(x[a:a + k], max(lo, 0), max(lo + 2 * slack + k, 0))
            at = j - a
            if j >= 0 and at >= 0 and at + len(x) <= n and at not in tried:
                tried.add(at)
                d = edit_distance(x, seq[at:at + len(x)], band)
                best = d if best is None else min(best, d)
        if best is not None and best <= MAX_OVERLAP_EDITS * len(x):
            break
    return best


def passes_compared(seq: str, s: int, e: int, p: int, block: int = BLOCK, k: int = 20) -> dict:
    """The turn ``seq[s:e]`` against the scaffold's other pass over the same stretch, ``block`` bases at a time
    (:func:`other_pass_edits`). ``blocks``; ``twice_read`` (another pass found); ``differing`` (another pass with
    more than ``MAX_OVERLAP_EDITS`` edits per base, or none found where the scaffold reaches a full block beyond:
    a stretch the two passes render differently, as a repeat array of another length); ``edits`` over the blocks
    that agree."""
    seq, n, slack = seq.upper(), len(seq), max(p // 20, 64)
    out = dict(blocks=0, twice_read=0, differing=0, edits=0)
    for q in range(s, e, block):
        length = min(q + block, e) - q
        if length < 2 * k:
            continue
        out["blocks"] += 1
        best = other_pass_edits(seq, q, length, p, k)
        if best is None:
            out["differing"] += q + p + length + slack <= n or q - p - slack >= 0
            continue
        out["twice_read"] += 1
        if best > max(1, MAX_OVERLAP_EDITS * length):
            out["differing"] += 1
        else:
            out["edits"] += best
    return out


def best_inside(hits: list[dict], s: int, e: int) -> dict[str, dict]:
    """Per gene, its best alignment (the most residues matched) among those lying wholly in ``s``..``e`` and
    covering at least ``MIN_COVER`` of the bait protein, the scan's own floor for a gene found: a short fragment
    of a gene is not the gene (astra's review of mito-v5, 21 Dec 2026)."""
    best: dict[str, dict] = {}
    for h in hits:
        if s <= h["start"] and h["end"] <= e and h.get("cover", 1.0) >= MIN_COVER \
                and (h["gene"] not in best or h["match"] > best[h["gene"]]["match"]):
            best[h["gene"]] = h
    return best


def genes_inside(hits: list[dict], s: int, e: int) -> dict:
    """The genes found wholly in ``s``..``e`` (:func:`best_inside`): how many, and the frameshifts and stop codons
    of each gene's best alignment there."""
    best = best_inside(hits, s, e)
    return dict(genes=len(best), frameshifts=sum(h["frameshifts"] for h in best.values()),
                stops=sum(h["stops"] for h in best.values()))


def genes_undecided(seq: str, hits: list[dict], s: int, e: int) -> list[str]:
    """The genes of the turn ``s``..``e`` whose bases differ between the passes (more than ``MAX_OVERLAP_EDITS`` a
    base) while nothing says which pass is right: an alignment of the gene in another pass reads through as the
    turn's does, or there is none to read. A gene whose other pass bears a frameshift or a stop codon is decided
    for the turn. **When several comparisons are available, the closest pass decides** (:func:`other_pass_edits`
    takes the least over the passes found): a gene the turn shares exactly with one other pass is corroborated by
    it, though a third pass differ (*Nerophis ophidion*'s ND4L: the middle copy equals the last, the first differs
    by 1 base in 294). **A missing comparison does not flag a gene**: where the scaffold has no second pass over
    it (*Gnatocerus cornutus*'s COX1, COX2 and ND2) the gene is read once and taken on the turn's own reading. (*Vanacampus margaritifer*, 21 Dec 2026: COX1 is 12 bases shorter in the middle pass than in the
    first, in frame, so both read through and no check of one pass alone sees it.)"""
    out = []
    for g, h in sorted(best_inside(hits, s, e).items()):
        d = other_pass_edits(seq.upper(), h["start"], h["end"] - h["start"], e - s)
        if d is None or d <= MAX_OVERLAP_EDITS * (h["end"] - h["start"]):
            continue
        others = [o for o in hits if o["gene"] == g and not (s <= o["start"] and o["end"] <= e)
                  and o.get("cover", 1.0) >= MIN_COVER]
        if not others or any(o["frameshifts"] == 0 and o["stops"] == 0 for o in others):
            out.append(g)
    return out


def turn_read_by_rule(seq: str, verdict: str, relative_len: int, n_genes: int, hits: list[dict],
                      overlap: int = 0) -> tuple[str, dict, str]:
    """(the middle turn, what was measured, why refused or '') for the two kinds of scaffold the first rules
    passed over, each read by hand on 21 Dec 2026 before this was written:

    - ``long`` (longer than 1.5 times the relative's mitogenome and not itself shifted by one length): of twelve,
      eleven were the circle read round 1.2 to 3.8 times with passes that differ in a stretch or two, mostly a
      repeat array whose length differs from pass to pass, none an inverted copy. Taken when a turn is at most
      ``MAX_TURN`` times the relative's length and at most ``MAX_DIFFERING`` of its blocks differ from the other
      pass;
    - ``whole`` with ends that overlap inexactly: in the two there were, the edits sat at the scaffold's two ends,
      and in one the genes of the end pass bore frameshifts where the inner pass of the same genes bore none.
      Taken when the middle half of the overlap agrees within ``MAX_OVERLAP_EDITS``.

    Either way the turn must hold as many genes as the scan found on the scaffold (each covering ``MIN_COVER``
    of its bait), none with a frameshift or a stop codon: the middle turn takes each base from the pass further
    from a scaffold end, and the genes say whether that pass reads through. And no gene may differ between the
    passes while both read through (:func:`genes_undecided`): which pass is right is then not known."""
    n = len(seq)
    p = period(seq, max(relative_len // 2, 1)) if verdict == "long" else n - overlap
    if p <= 0 or p >= n:
        return seq, {}, "no length at which the scaffold repeats itself: not a circle read round more than once"
    s, e = middle_turn(seq, p, hits)
    if not e:
        return seq, dict(period=p), f"repeats itself at {p:,} bases but no turn could be cut near its middle"
    m = dict(period=p, turns=round(n / p, 2), turn_start=s, turn_bases=e - s, **passes_compared(seq, s, e, e - s),
             **genes_inside(hits, s, e), genes_undecided_between_passes=genes_undecided(seq, hits, s, e))
    why = []
    if verdict == "long":
        if e - s > MAX_TURN * relative_len:
            why.append(f"one turn is {e - s:,} bases, {(e - s) / relative_len:.2f} times the relative's mitogenome")
        if m["differing"] > MAX_DIFFERING * m["blocks"]:
            why.append(f"{m['differing']} of the turn's {m['blocks']} blocks of {BLOCK} bases differ from the other pass")
    else:
        a, b = overlap // 4, overlap - overlap // 4
        m["middle_half_of_overlap_edits"] = edit_distance(seq[a:b], seq[p + a:p + b], max(64, (b - a) // 16))
        if m["middle_half_of_overlap_edits"] > MAX_OVERLAP_EDITS * (b - a):
            why.append(f"the middle half of the end overlap ({b - a:,} bases) differs by "
                       f"{m['middle_half_of_overlap_edits']} edits")
    if m["genes"] < n_genes:
        why.append(f"{m['genes']} genes lie whole in the turn where the scaffold has {n_genes}")
    if m["frameshifts"] or m["stops"]:
        why.append(f"the turn's genes bear {m['frameshifts']} frameshifts and {m['stops']} stop codons")
    if m["genes_undecided_between_passes"]:
        why.append(f"the passes differ inside {', '.join(m['genes_undecided_between_passes'])} and no frameshift or "
                   "stop codon says which pass is right")
    return (seq[s:e] if not why else seq), m, "; ".join(why)


def taken_rows(found: list[dict], by_rule: bool = False) -> list[dict]:
    """The rows of ``found.tsv`` that enter the store: targets (never controls: their record is in the store
    already) with a verdict that says the sequence is a whole mitogenome; with ``by_rule`` also the ``long``
    ones, which enter only through :func:`turn_read_by_rule`."""
    return [r for r in found if r["role"] == "target" and (r["verdict"] in TAKEN or by_rule and r["verdict"] == "long")]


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
    want = int(row.get("unit") or row["length"])
    if len(seq) != want:
        bad.append(f"{len(seq)} bases where the table says {want}")
    odd = set(seq) - set("ACGTRYSWKMBDHVN")
    if odd:
        bad.append(f"letters {''.join(sorted(odd))}")
    if seq and sum(seq.count(b) for b in "ACGT") / len(seq) < 0.95:
        bad.append("more than 5 % unknown bases")
    return bad


def new_record(row: dict, length: int, offset: int, code: int, species_taxid: int, source: str | None = None,
               circular: bool | None = None) -> dict:
    """The store row of a mitogenome found in an assembly (the module's text says what each field is)."""
    return dict(chrom=row["contig"], start=0, end=int(length), offset=int(offset), code=int(code),
                circular=row["verdict"] != "whole" if circular is None else bool(circular), organism=row["species"],
                kingdom="Metazoa", held_out=False, held_out_v1=None, source=source or TAKEN[row["verdict"]],
                code_source="taxonomy", species_taxid=int(species_taxid), roster_genomes=row["genome"])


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
    p.add_argument("--leave-out", type=Path, help="a table (genome, why) of taken rows a review found unresolved")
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
    left = {}
    if a.leave_out:
        with open(a.leave_out) as f:
            left = {r["genome"]: r["why"] for r in csv.DictReader(f, delimiter="\t")}
        unknown = sorted(set(left) - {r["genome"] for r in taken_rows(found, by_rule=True)})
        if unknown:
            sys.exit(f"--leave-out names genomes that are not taken rows: {unknown}")
    have = set(old["chrom"].to_list())
    covered = {int(s) for s in old.filter(~pl.col("held_out") & (pl.col("species_taxid") > 0))["species_taxid"].to_list()}
    rows, chunks, added, refused, already, offset = old.to_dicts(), [], [], [], [], total_old
    for r in taken_rows(found, by_rule=True):
        t = targets[r["genome"]]
        sp, code = int(t["species_taxid"]), int(t["code"] or 0)
        name, seq = read_fasta_one((a.scan / r["genome"] / "best.fa").read_text())
        if name in have and r["genome"] not in left:
            already.append(dict(genome=r["genome"], species=r["species"], record=name))
            continue
        bad = check_sequence(name, seq, r)
        if t["class"] and code == 0:
            bad.append("no mitochondrial genetic code in the taxonomy")
        if name in have:
            bad.append("an accession the store already holds")
        if sp in covered:
            bad.append("the species has a training record in the store already")
        over, edits, source, circular, why, measured = 0, 0, "", False, "", {}
        if not bad and r["verdict"] != "long":
            seq, source, circular, over, edits, why = one_turn(seq, r["verdict"])
        if not bad and (why or r["verdict"] == "long"):      # the two kinds read by hand: the middle turn, or refused
            hits = gene_hits((a.scan / r["genome"] / "miniprot.paf").read_text(), r["contig"])
            first = why
            seq, measured, why = turn_read_by_rule(seq, r["verdict"], int(r["relative_len"]), int(r["n_genes"]), hits, over)
            source, circular = MIDDLE, True
            why = f"{first}; read by rule: {why}" if first and why else why
        if why:
            bad.append(why)
        if r["genome"] in left:
            bad.append("left out on review: " + left[r["genome"]])
        if bad:
            refused.append(dict(genome=r["genome"], species=r["species"], contig=r["contig"], why="; ".join(bad),
                                end_overlap=over, end_overlap_edits=edits, middle_turn=measured or None))
            continue
        codes = G.encode_bases(seq)
        rows.append(new_record(r, len(codes), offset, code, sp, source, circular))
        chunks.append(codes)
        have.add(name)
        covered.add(sp)
        added.append(dict(genome=r["genome"], species=r["species"], **{"class": r["class"]}, record=name,
                          verdict=r["verdict"], source=source, circular=circular, bases=len(codes),
                          scaffold_bases=int(r["length"]), end_overlap=over, end_overlap_edits=edits,
                          middle_turn=measured or None,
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
            r["mito_records"], r["mito_sources"], r["no_record_because"] = x["record"], x["source"], ""
    with open(a.new / "roster-with-mito.tsv", "w") as f:
        f.write("\t".join(cols) + "\n")
        for r in roster:
            f.write("\t".join(str(r[c]) for c in cols) + "\n")
    species_all = {r["species_taxid"] for r in roster}
    species_with = {r["species_taxid"] for r in roster if r["mito_records"]}
    manifest = dict(
        written=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        rule="the old store with the mitogenomes mito_in_assembly.py found as unlabelled scaffolds of the species' "
             "own assemblies; a scaffold whose ends overlap is cut to one turn when the overlap is near exact; one "
             "whose ends overlap inexactly, and one read round the circle more than once with passes that differ, "
             "gives its middle turn when turn_read_by_rule's measures pass, and is refused otherwise; a roster "
             "species' record trains (D18)",
        max_overlap_edits_per_base=MAX_OVERLAP_EDITS, max_differing_blocks=MAX_DIFFERING, block_bases=BLOCK,
        max_turn_of_relative=MAX_TURN, already_in_the_old_store=already,
        left_out_on_review=dict(path=str(a.leave_out), md5=md5_file(a.leave_out)) if a.leave_out else None,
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
