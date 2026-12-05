"""Stranded per-base reading-frame labels on a prepared genome's contig layout, as a label store for a binary
(multi-label) further head: ``genome-train --xhead frame:OUT_DIR``.

    uv run python scripts/kron_dna/prep_frame_labels.py OUT_DIR --name hg38 --gtf GTF [--basic-only]

Definition, per transcript with a CDS, in its own strand's channels (``_plus`` or ``_minus``): every coding base (the
stop codon included) is labelled with its place in its codon, read 5' to 3' along the transcript,

    frame0   a codon's first base          frame1   its second          frame2   its third

The place is counted along the transcript's coding rows joined in its direction, starting from the phase column of
its first coding row (0 where the annotation gives none: a CDS whose 5' end is incomplete starts mid-codon and says
so there). Rows that share a transcript id across contigs or strands are counted per contig and strand, and rows of
RefSeq's ``unknown_transcript_N`` (gene segments joined by rearrangement, all under one id) each by their own phase.
A base takes every label any transcript gives it, so where two isoforms read a base in different frames
it carries both. A window read on the other strand is the reversed array with each ``_plus`` channel exchanged for
its ``_minus`` partner, as for every label store.

``OUT_DIR/labels.u8`` has one byte per base of the layout, bit k = channel k (``labels.json``: ``bits``).

Checked before the file is put in place: codons read off the labels (a frame0 base followed, in the transcript's
direction, by a frame1 and a frame2 base) are stop codons about once per gene when frame and strand are right, and
3 times in 64 when they are not; the store is refused above ``--most-stops`` (1 in 50).
"""
from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import numpy as np
import polars as pl
import typer

from kron_core.paths import interim_dir
from kron_dna.prep.features import read_features

BITS = {f"frame{k}_{s}": k + 3 * j for j, s in enumerate(("plus", "minus")) for k in range(3)}
STOPS = {(3, 0, 0), (3, 0, 2), (3, 2, 0)}                    # TAA, TAG, TGA in the layout's codes (A C G T = 0..3)
COMPLEMENT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def coding_segments(g: pl.DataFrame) -> pl.DataFrame:
    """Per transcript, its coding rows (CDS and stop codon) joined where they touch or overlap, each with ``first``:
    the codon place (0, 1, 2) of the segment's first base in the transcript's direction (its highest base on the
    minus strand). Columns chrom, strand, s, e (0-based, half-open), first."""
    c = g.filter(pl.col("type").is_in(["CDS", "stop_codon"])).sort("tid", "chrom", "strand", "start0")
    out = []
    for (tid, chrom, strand), t in c.group_by(["tid", "chrom", "strand"], maintain_order=True):
        rows = list(zip(t["start0"].to_list(), t["end"].to_list(), t["phase"].to_list(), t["type"].to_list()))
        if tid.startswith("unknown_transcript"):          # RefSeq's GTFs give every gene segment that is joined by
            for s, e, ph, _ in rows:                      # rearrangement (immunoglobulin, T-cell receptor) this one
                out.append((chrom, strand, s, e, (3 - ph) % 3 if ph > 0 else 0))   # id: each row by its own phase
            continue
        segs: list[list[int]] = []
        for s, e, _, _ in rows:
            if segs and s <= segs[-1][1]:
                segs[-1][1] = max(segs[-1][1], e)
            else:
                segs.append([s, e])
        cds = [r for r in rows if r[3] == "CDS"] or rows
        lead = cds[0] if strand == "+" else max(cds, key=lambda r: r[1])       # the transcript's first coding row
        place = (3 - lead[2]) % 3 if lead[2] > 0 else 0                        # phase = bases up to the next codon
        for s, e in (segs if strand == "+" else segs[::-1]):
            out.append((chrom, strand, s, e, place))
            place = (place + e - s) % 3
    return pl.DataFrame(out, schema=["chrom", "strand", "s", "e", "first"], orient="row")


def paint(seg: pl.DataFrame, n: int) -> np.ndarray:
    """The label byte of each of a chromosome's ``n`` bases from its coding segments."""
    lab = np.zeros(n, dtype=np.uint8)
    x3 = np.tile(np.arange(3, dtype=np.uint8), n // 3 + 1)[:n]          # each base's position modulo 3
    for strand, sname in (("+", "plus"), ("-", "minus")):
        d = seg.filter(pl.col("strand") == strand)
        if d.is_empty():
            continue
        s, e, first = (np.clip(d["s"].to_numpy(), 0, n), np.clip(d["e"].to_numpy(), 0, n), d["first"].to_numpy())
        s0, e0 = d["s"].to_numpy(), d["e"].to_numpy()
        # plus: place(x) = (first + x - s) % 3 = (x + a) % 3; minus: place(x) = (first + e - 1 - x) % 3 = (a - x) % 3
        a = (first - s0) % 3 if strand == "+" else (first + e0 - 1) % 3
        for cls in range(3):
            m = a == cls
            if not m.any():
                continue
            diff = np.zeros(n + 1, dtype=np.int32)
            np.add.at(diff, s[m], 1)
            np.add.at(diff, e[m], -1)
            cover = np.cumsum(diff[:-1], dtype=np.int32) > 0
            place = (x3 + np.uint8(cls)) % 3 if strand == "+" else (np.uint8(cls + 3) - x3) % 3
            for k in range(3):
                lab[cover & (place == k)] |= np.uint8(1 << BITS[f"frame{k}_{sname}"])
    return lab


def codon_stops(lab: np.ndarray, bases: np.ndarray) -> tuple[int, int]:
    """Codons that the labels of one contig spell (frame0, frame1, frame2 on three bases in a row, in the strand's
    direction) and how many of them are stop codons."""
    n = stops = 0
    if len(lab) < 3:
        return 0, 0
    for sname, order in (("plus", (0, 1, 2)), ("minus", (2, 1, 0))):
        b = [BITS[f"frame{k}_{sname}"] for k in range(3)]
        ok = ((lab[:-2] >> b[order[0]]) & 1) & ((lab[1:-1] >> b[order[1]]) & 1) & ((lab[2:] >> b[order[2]]) & 1)
        i = np.flatnonzero(ok)
        if not len(i):
            continue
        tri = np.stack([bases[i], bases[i + 1], bases[i + 2]], 1)
        if sname == "minus":
            tri = COMPLEMENT[tri[:, ::-1]]
        n += len(i)
        stops += int(sum(((tri[:, 0] == x) & (tri[:, 1] == y) & (tri[:, 2] == z)).sum() for x, y, z in STOPS))
    return n, stops


def main(out: Path, name: str = typer.Option(...), gtf: Path = typer.Option(...),
         basic_only: bool = typer.Option(False, help="only transcripts tagged basic (GENCODE)"),
         chrom_prefix: str = typer.Option("", help="prepend to the GTF's chromosome names (e.g. 'chr' for Ensembl)"),
         source: str = typer.Option("", help="only rows of this source (column 2)"),
         split: Path = typer.Option(None, help="uint8 per base, 1 = training: positives are also counted there for "
                                               "the head's class weights (default: the genome's ntv3/split.u8)"),
         most_stops: float = typer.Option(0.02, help="refuse the store when more than this share of the labelled "
                                                     "codons are stop codons (frame or strand wrong: 0.047)")) -> None:
    src = interim_dir("genome", name)
    if src.resolve() in [out.resolve(), *out.resolve().parents]:
        raise typer.BadParameter("OUT_DIR lies inside the prepared genome; choose a new path")
    index = pl.read_parquet(src / "contigs.parquet")
    bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    g = read_features(gtf, basic_only, source, with_phase=True).with_columns(chrom=pl.lit(chrom_prefix) + pl.col("chrom"))
    seg = coding_segments(g)
    if seg.is_empty():
        raise typer.BadParameter(f"{gtf}: no CDS rows" + (" tagged basic" if basic_only else ""))
    out.mkdir(parents=True, exist_ok=True)
    part = out / f"labels.u8.part.{socket.gethostname()}.{os.getpid()}"
    labels = np.memmap(part, dtype=np.uint8, mode="w+", shape=(len(bases),))
    counts = {k: 0 for k in BITS}
    codons = stops = 0
    for chrom in sorted(set(index["chrom"].to_list())):
        pieces = index.filter(pl.col("chrom") == chrom).sort("start")
        lab = paint(seg.filter(pl.col("chrom") == chrom), int(pieces["end"].max()))
        for r in pieces.iter_rows(named=True):
            piece = lab[r["start"]:r["end"]]
            labels[r["offset"]:r["offset"] + len(piece)] = piece
            for k, b in BITS.items():
                counts[k] += int(np.count_nonzero(piece & np.uint8(1 << b)))
            c, s = codon_stops(piece, np.asarray(bases[r["offset"]:r["offset"] + len(piece)]))
            codons, stops = codons + c, stops + s
        typer.echo(f"{chrom}: done")
    labels.flush()
    del labels
    share = stops / codons if codons else float("nan")
    check = dict(codons=codons, stop_codons=stops, stop_share=share)
    typer.echo(f"checks: {check}")
    if not share <= most_stops:                       # NaN (no codon on the layout) fails too
        part.unlink()
        raise typer.Exit(f"{share:.3f} of {codons:,} labelled codons are stop codons: frame, strand or chromosome "
                         "names (--chrom-prefix?) are wrong")
    os.replace(part, out / "labels.u8")
    sp_ = split or (src / "ntv3" / "split.u8")
    train = None
    if Path(sp_).exists():                            # the class weights count the training split only
        from kron_dna.xheads import train_counts
        tsites, tbases = train_counts(np.memmap(out / "labels.u8", dtype=np.uint8, mode="r"),
                                      np.memmap(sp_, dtype=np.uint8, mode="r"), BITS)
        train = (tsites, tbases, str(sp_))
    meta = dict(
        genome=name, total_bases=int(len(bases)), dtype="uint8", bits=BITS,
        definition="per transcript with a CDS (" + ("GENCODE basic" if basic_only else "every transcript") + "), its "
                   "own strand: frameK = a coding base (stop codon in) that is base K of its codon, counted 5' to 3' "
                   "along the transcript's coding rows from the phase of the first; union over transcripts",
        other_strand="reverse the window and exchange each _plus channel with its _minus partner",
        annotation=str(gtf), annotation_sha256=sha256(gtf), transcripts=int(g.filter(pl.col("type") == "CDS")["tid"].n_unique()),
        check={**{k: dict(sites=v, **({"train_sites": train[0][k]} if train else {})) for k, v in counts.items()},
               "codons": check},
        **({"train_bases": train[1], "train_split": train[2]} if train else {}),
        contigs_sha256=sha256(src / "contigs.parquet"), labels_sha256=sha256(out / "labels.u8"))
    (out / "labels.json").write_text(json.dumps(meta, indent=1))
    typer.echo(f"{meta['transcripts']:,} coding transcripts; bases per channel: "
               + ", ".join(f"{k} {v:,}" for k, v in counts.items()))


if __name__ == "__main__":
    typer.run(main)
