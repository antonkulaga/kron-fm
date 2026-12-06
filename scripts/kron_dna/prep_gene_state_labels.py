"""One state per base and strand from one transcript per locus, as a label store for a further head:
``genome-train --xhead state:OUT_DIR``. The states are exclusive (each strand's fifteen channels are one-hot), so a
head can be trained with a softmax over them and a decoder can read one path through them.

    uv run python scripts/kron_dna/prep_gene_state_labels.py OUT_DIR --name hg38 --gtf GTF [--basic-only]

**One transcript per locus.** Of the transcripts with a CDS, the one with the most coding bases is kept first; a
transcript stays only if its coding span (first to last coding base) shares no base with one already kept on the
same chromosome and strand. So overlapping isoforms, and a gene nested in another's intron on the same strand, give
one chain, and no base has two states. RefSeq's ``unknown_transcript_N`` rows (gene segments joined by
rearrangement) are left out.

**States**, per strand (``_plus``, ``_minus``), read 5' to 3' along the kept transcript; K is the base's place in
its codon (0, 1, 2), counted from the phase of the first coding row:

    intergenic   every base outside the kept transcripts' coding spans (UTRs and non-coding genes included)
    exonK        a coding base (stop codon in) that is none of the four kinds below
    start        the first coding base, where the CDS starts a codon (phase 0)
    donorK       the last coding base before an intron
    acceptorK    the first coding base after an intron
    stop         the last coding base, where the CDS ends a codon
    intronK      a base between two coding rows; K is the place of the first coding base after the intron

A coding row of one base that is two kinds takes the later of acceptor, donor, start, stop. A window read on the
other strand is the reversed array with each ``_plus`` channel exchanged for its ``_minus`` partner.

``OUT_DIR/labels.u32``: one uint32 per base of the layout, bit k = channel k (plus states 0..14, minus 15..29);
``labels.json`` names the two exclusive groups (``exclusive``).

Checked before the file is put in place, read off the labels and the bases: introns begin GT or GC after a donor
base (refused under ``--least-donors``; a wrong strand or offset gives about 1 in 8), starts read ATG, stops read a
stop codon, and codons inside exons are stop codons about never.
"""
from __future__ import annotations

import json
import os
import socket
from bisect import bisect_left
from pathlib import Path

import numpy as np
import polars as pl
import typer

from kron_core.paths import interim_dir
from kron_dna.prep.features import read_features

STATES = (["intergenic"] + [f"intron{k}" for k in range(3)] + [f"exon{k}" for k in range(3)] + ["start"]
          + [f"donor{k}" for k in range(3)] + [f"acceptor{k}" for k in range(3)] + ["stop"])
INTRON, EXON, START, DONOR, ACCEPTOR, STOP = 1, 4, 7, 8, 11, 14
BITS = {f"{s}_{strand}": k + len(STATES) * j for j, strand in enumerate(("plus", "minus")) for k, s in enumerate(STATES)}
PLACE = np.full(len(STATES), -1, dtype=np.int8)               # a coding state's place in its codon; start 0, stop 2
for _base in (EXON, DONOR, ACCEPTOR):
    PLACE[_base:_base + 3] = (0, 1, 2)
PLACE[START], PLACE[STOP] = 0, 2
STOPS = {(3, 0, 0), (3, 0, 2), (3, 2, 0)}                     # TAA, TAG, TGA in the layout's codes (A C G T = 0..3)
COMPLEMENT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def chains(g: pl.DataFrame) -> list[dict]:
    """Per transcript with a CDS (per chromosome and strand it has rows on): its coding rows joined where they touch,
    in the transcript's direction, each as (s, e, first place); and whether its two ends are whole codons."""
    c = g.filter(pl.col("type").is_in(["CDS", "stop_codon"]) & ~pl.col("tid").str.starts_with("unknown_transcript"))
    out = []
    for (tid, chrom, strand), t in c.sort("tid", "chrom", "strand", "start0").group_by(["tid", "chrom", "strand"],
                                                                                    maintain_order=True):
        rows = list(zip(t["start0"].to_list(), t["end"].to_list(), t["phase"].to_list(), t["type"].to_list()))
        segs: list[list[int]] = []
        for s, e, _, _ in rows:
            if segs and s <= segs[-1][1]:
                segs[-1][1] = max(segs[-1][1], e)
            else:
                segs.append([s, e])
        cds = [r for r in rows if r[3] == "CDS"] or rows
        lead = cds[0] if strand == "+" else max(cds, key=lambda r: r[1])
        place = (3 - lead[2]) % 3 if lead[2] > 0 else 0
        whole_start = place == 0
        parts = []
        for s, e in (segs if strand == "+" else segs[::-1]):
            parts.append((s, e, place))
            place = (place + e - s) % 3
        out.append(dict(tid=tid, chrom=chrom, strand=strand, lo=segs[0][0], hi=segs[-1][1], parts=parts,
                        coding=sum(e - s for s, e in segs), whole_start=whole_start, whole_stop=place == 0))
    return out


def one_per_locus(ch: list[dict]) -> list[dict]:
    """The chains that stay: most coding bases first, a chain stays unless its span meets a kept one's (same
    chromosome and strand)."""
    kept: dict[tuple, list] = {}
    stay = []
    for c in sorted(ch, key=lambda c: (-c["coding"], c["tid"])):
        have = kept.setdefault((c["chrom"], c["strand"]), [])
        i = bisect_left(have, (c["lo"], c["lo"]))
        if (i < len(have) and have[i][0] < c["hi"]) or (i > 0 and have[i - 1][1] > c["lo"]):
            continue
        have.insert(i, (c["lo"], c["hi"]))
        stay.append(c)
    return stay


def paint(ch: list[dict], n: int) -> tuple[np.ndarray, np.ndarray]:
    """The state (0..14) of each of a chromosome's ``n`` bases, on the plus and on the minus strand."""
    lab = {"+": np.zeros(n, dtype=np.uint8), "-": np.zeros(n, dtype=np.uint8)}
    for c in ch:
        a = lab[c["strand"]]
        plus = c["strand"] == "+"
        last = len(c["parts"]) - 1
        for k, (s, e, first) in enumerate(c["parts"]):
            x = np.arange(s, e)
            place = ((first + x - s) if plus else (first + e - 1 - x)) % 3
            cls = (EXON + place).astype(np.uint8)
            head, tail = (0, -1) if plus else (-1, 0)                 # the row's first and last base in its direction
            if k > 0:
                cls[head] = ACCEPTOR + place[head]
            if k < last:
                cls[tail] = DONOR + place[tail]
            if k == 0 and c["whole_start"]:
                cls[head] = START
            if k == last and c["whole_stop"]:
                cls[tail] = STOP
            lo, hi = max(s, 0), min(e, n)
            if hi > lo:
                a[lo:hi] = cls[lo - s:hi - s]
            if k < last:
                nxt = c["parts"][k + 1]
                i0, i1 = (e, nxt[0]) if plus else (nxt[1], s)
                a[max(i0, 0):min(i1, n)] = INTRON + nxt[2]
    return lab["+"], lab["-"]


def checks_of(plus: np.ndarray, minus: np.ndarray, bases: np.ndarray) -> dict:
    """Counts on one contig: donors and those followed by GT or GC, starts and those reading ATG, stops and those
    reading a stop codon, in-exon codons (three coding bases in a row at places 0, 1, 2, the stop state excluded)
    and those that are stop codons."""
    out = dict(donors=0, donors_gt=0, starts=0, starts_atg=0, stops=0, stops_stop=0, codons=0, codon_stops=0)
    n = len(bases)
    if n < 6:
        return out
    for lab, fwd in ((plus, True), (minus, False)):
        seq = bases if fwd else COMPLEMENT[bases[::-1]]              # the strand's own 5' to 3' reading
        st = lab if fwd else lab[::-1]
        i = np.flatnonzero((st >= DONOR) & (st < DONOR + 3))
        i = i[i < n - 2]
        out["donors"] += len(i)
        out["donors_gt"] += int(((seq[i + 1] == 2) & ((seq[i + 2] == 3) | (seq[i + 2] == 1))).sum())
        i = np.flatnonzero(st == START)
        i = i[i < n - 2]
        out["starts"] += len(i)
        out["starts_atg"] += int(((seq[i] == 0) & (seq[i + 1] == 3) & (seq[i + 2] == 2)).sum())
        is_stop = lambda j: sum(((seq[j] == x) & (seq[j + 1] == y) & (seq[j + 2] == z)) for x, y, z in STOPS).astype(bool)
        i = np.flatnonzero(st == STOP)
        i = i[i >= 2]
        out["stops"] += len(i)
        out["stops_stop"] += int(is_stop(i - 2).sum())
        p = PLACE[st]
        i = np.flatnonzero((p[:-2] == 0) & (p[1:-1] == 1) & (p[2:] == 2) & (st[2:] != STOP))
        out["codons"] += len(i)
        out["codon_stops"] += int(is_stop(i).sum())
    return out


def main(out: Path, name: str = typer.Option(...), gtf: Path = typer.Option(...),
         basic_only: bool = typer.Option(False, help="only transcripts tagged basic (GENCODE)"),
         chrom_prefix: str = typer.Option("", help="prepend to the GTF's chromosome names (e.g. 'chr' for Ensembl)"),
         source: str = typer.Option("", help="only rows of this source (column 2)"),
         split: Path = typer.Option(None, help="uint8 per base, 1 = training: positives are also counted there for "
                                               "the head's class weights (default: the genome's ntv3/split.u8)"),
         least_donors: float = typer.Option(0.9, help="refuse the store when fewer than this share of the introns "
                                                      "begin GT or GC (strand or offsets wrong: about 0.12)")) -> None:
    src = interim_dir("genome", name)
    if src.resolve() in [out.resolve(), *out.resolve().parents]:
        raise typer.BadParameter("OUT_DIR lies inside the prepared genome; choose a new path")
    index = pl.read_parquet(src / "contigs.parquet")
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    g = read_features(gtf, basic_only, source, with_phase=True).with_columns(chrom=pl.lit(chrom_prefix) + pl.col("chrom"))
    every = chains(g)
    if not every:
        raise typer.BadParameter(f"{gtf}: no CDS rows" + (" tagged basic" if basic_only else ""))
    kept = one_per_locus(every)
    by_chrom: dict[str, list] = {}
    for c in kept:
        by_chrom.setdefault(c["chrom"], []).append(c)
    out.mkdir(parents=True, exist_ok=True)
    part = out / f"labels.u32.part.{socket.gethostname()}.{os.getpid()}"
    labels = np.memmap(part, dtype=np.uint32, mode="w+", shape=(len(bases),))
    counts = np.zeros(2 * len(STATES), dtype=np.int64)
    check = dict(donors=0, donors_gt=0, starts=0, starts_atg=0, stops=0, stops_stop=0, codons=0, codon_stops=0)
    one = np.uint32(1)
    for chrom in sorted(set(index["chrom"].to_list())):
        pieces = index.filter(pl.col("chrom") == chrom).sort("start")
        p, m = paint(by_chrom.get(chrom, []), int(pieces["end"].max()))
        for r in pieces.iter_rows(named=True):
            a, b = p[r["start"]:r["end"]], m[r["start"]:r["end"]]
            labels[r["offset"]:r["offset"] + len(a)] = (one << a.astype(np.uint32)) | (one << (b.astype(np.uint32) + len(STATES)))
            counts[:len(STATES)] += np.bincount(a, minlength=len(STATES))
            counts[len(STATES):] += np.bincount(b, minlength=len(STATES))
            for k, v in checks_of(a, b, np.asarray(bases[r["offset"]:r["offset"] + len(a)])).items():
                check[k] += v
    labels.flush()
    del labels
    share = lambda a, b: check[a] / check[b] if check[b] else float("nan")
    check.update(donor_share=share("donors_gt", "donors"), start_share=share("starts_atg", "starts"),
                 stop_share=share("stops_stop", "stops"), codon_stop_share=share("codon_stops", "codons"))
    typer.echo(f"checks: {check}")
    if not check["donor_share"] >= least_donors:      # NaN (no intron on the layout) fails too
        part.unlink()
        raise typer.Exit(f"{check['donor_share']:.3f} of {check['donors']:,} introns begin GT or GC: strand, offsets "
                         "or chromosome names (--chrom-prefix?) are wrong")
    os.replace(part, out / "labels.u32")
    sites = {k: int(counts[b]) for k, b in BITS.items()}
    sp_ = split or (src / "ntv3" / "split.u8")
    train = None
    if Path(sp_).exists():
        from kron_dna.xheads import train_counts
        tsites, tbases = train_counts(np.memmap(out / "labels.u32", dtype=np.uint32, mode="r"),
                                      np.memmap(sp_, dtype=np.uint8, mode="r"), BITS)
        train = (tsites, tbases, str(sp_))
    meta = dict(
        genome=name, total_bases=int(len(bases)), dtype="uint32", bits=BITS,
        exclusive=[[f"{s}_{strand}" for s in STATES] for strand in ("plus", "minus")],
        definition="one transcript per locus (" + ("GENCODE basic; " if basic_only else "") + "most coding bases "
                   "first, coding spans disjoint per strand); per strand one state per base: intergenic, intronK, "
                   "exonK, start, donorK, acceptorK, stop, K the codon place (for an intron: of the next coding base)",
        other_strand="reverse the window and exchange each _plus channel with its _minus partner",
        annotation=str(gtf), annotation_sha256=sha256(gtf), transcripts=len(every), kept_transcripts=len(kept),
        check={**{k: dict(sites=v, **({"train_sites": train[0][k]} if train else {})) for k, v in sites.items()},
               "reading": check},
        **({"train_bases": train[1], "train_split": train[2]} if train else {}),
        contigs_sha256=sha256(src / "contigs.parquet"), labels_sha256=sha256(out / "labels.u32"))
    (out / "labels.json").write_text(json.dumps(meta, indent=1))
    typer.echo(f"{len(kept):,} of {len(every):,} coding transcripts kept, one per locus; donors GT/GC "
               f"{check['donor_share']:.3f}, starts ATG {check['start_share']:.3f}, stops {check['stop_share']:.3f}, "
               f"in-exon stop codons {check['codon_stop_share']:.4f}")


if __name__ == "__main__":
    typer.run(main)
