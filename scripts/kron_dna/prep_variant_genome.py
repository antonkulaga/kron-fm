"""A strain's or an individual's genome as a prepared genome: the reference's prepared bases with the sample's
homozygous single-base variants written in.

    uv run python scripts/kron_dna/prep_variant_genome.py NEW_NAME --name mm10 --vcf STRAIN.vcf.gz [--sample S]
        [--chrom-prefix chr] [--keep-filter PASS] [--least-ref-match 0.999]

Only single-base substitutions with one alternative allele, a genotype homozygous for it (``1/1`` or ``1|1``) and a
FILTER among ``--keep-filter`` are written: the new genome then has the reference's coordinates base for base, so
the reference's contig layout, held-out regions and every position-keyed file stay valid and nothing has to be
mapped. Insertions, deletions, heterozygous calls and multi-allelic sites are counted and left as the reference
(an inbred strain is homozygous nearly everywhere; an outbred individual needs two haplotypes and is not what this
script makes).

Checked while writing: the VCF's REF base must be the prepared genome's base at that place (a wrong assembly or an
offset by one drops this to about a quarter; refused under ``--least-ref-match``), and after writing every variant
is read back from the file. ``NEW_NAME`` gets ``bases.u8``, the reference's ``contigs.parquet`` unchanged,
``variants.parquet`` (layout offset, chrom, pos (1-based), ref, alt) and ``variant.json`` (counts, what was left
out and why, the share of matching REF bases, checksums). Positions outside the prepared contigs (gaps, contigs
left out of the layout) are counted as ``off_layout``.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import typer

from kron_core.paths import interim_dir

CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def read_snvs(vcf: Path, sample: str, keep_filter: set[str], prefix: str, counts: dict):
    """Yields (chrom, pos0, ref, alt) of the sample's homozygous single-base substitutions; ``counts`` gets what
    was passed over."""
    opener = gzip.open if str(vcf).endswith(".gz") else open
    col = None
    with opener(vcf, "rt") as f:
        for line in f:
            if line.startswith("##"):
                continue
            c = line.rstrip("\n").split("\t")
            if line.startswith("#"):
                names = c[9:]
                if sample:
                    if sample not in names:
                        raise typer.BadParameter(f"{vcf}: no sample {sample}; it has {names[:8]}")
                    col = 9 + names.index(sample)
                elif len(names) == 1:
                    col = 9
                else:
                    raise typer.BadParameter(f"{vcf} has {len(names)} samples: name one with --sample")
                continue
            if col is None:
                raise typer.BadParameter(f"{vcf}: no header line")
            counts["records"] += 1
            ref, alt = c[3].upper(), c[4].upper()
            if "," in alt:
                counts["multi_allelic"] += 1
                continue
            if len(ref) != 1 or len(alt) != 1 or ref not in CODE or alt not in CODE:
                counts["not_a_substitution"] += 1
                continue
            if c[6] not in keep_filter:
                counts["filtered"] += 1
                continue
            gt = c[col].split(":", 1)[0]
            if gt not in ("1/1", "1|1"):
                counts["not_homozygous_alt"] += 1
                continue
            yield prefix + c[0], int(c[1]) - 1, ref, alt


def main(new_name: str, name: str = typer.Option(..., help="the prepared reference genome"),
         vcf: Path = typer.Option(...), sample: str = typer.Option("", help="the VCF's sample column (default: its only one)"),
         chrom_prefix: str = typer.Option("", help="prepend to the VCF's chromosome names (e.g. 'chr')"),
         keep_filter: str = typer.Option("PASS", help="FILTER values that are kept, comma separated"),
         least_ref_match: float = typer.Option(0.999, help="refuse when fewer of the VCF's REF bases are the genome's")
         ) -> None:
    src, out = interim_dir("genome", name), interim_dir("genome", new_name)
    if out.resolve() == src.resolve() or (out / "bases.u8").exists():
        raise typer.BadParameter(f"{out} is the reference itself or holds a genome already")
    index = pl.read_parquet(src / "contigs.parquet")
    by = {c[0]: g.sort("start") for c, g in index.group_by("chrom")}
    counts = dict(records=0, multi_allelic=0, not_a_substitution=0, filtered=0, not_homozygous_alt=0, off_layout=0,
                  ref_mismatch=0, written=0)
    out.mkdir(parents=True, exist_ok=True)
    part = out / "bases.u8.part"
    shutil.copyfile(src / "bases.u8", part)
    bases = np.memmap(part, dtype=np.uint8, mode="r+")
    rows = []
    buf: dict[str, list] = {}

    def flush(chrom: str) -> None:
        got = buf.pop(chrom, [])
        g = by.get(chrom)
        if not got:
            return
        if g is None:
            counts["off_layout"] += len(got)
            return
        pos = np.array([p for p, _, _ in got], dtype=np.int64)
        st, en, off = g["start"].to_numpy(), g["end"].to_numpy(), g["offset"].to_numpy()
        k = np.searchsorted(st, pos, side="right") - 1
        ok = (k >= 0) & (pos < en[np.maximum(k, 0)])
        counts["off_layout"] += int((~ok).sum())
        at = off[k[ok]] + pos[ok] - st[k[ok]]
        ref = np.array([CODE[r] for _, r, _ in got], dtype=np.uint8)[ok]
        alt = np.array([CODE[a] for _, _, a in got], dtype=np.uint8)[ok]
        same = np.asarray(bases[at]) == ref
        counts["ref_mismatch"] += int((~same).sum())
        bases[at[same]] = alt[same]
        counts["written"] += int(same.sum())
        rows.append(pl.DataFrame(dict(offset=at[same], chrom=[chrom] * int(same.sum()), pos=pos[ok][same] + 1,
                                      ref=ref[same], alt=alt[same])))

    last = None
    for chrom, pos0, ref, alt in read_snvs(vcf, sample, set(keep_filter.split(",")), chrom_prefix, counts):
        if chrom != last and last is not None:
            flush(last)
        last = chrom
        buf.setdefault(chrom, []).append((pos0, ref, alt))
    if last is not None:
        flush(last)
    bases.flush()
    placed = counts["written"] + counts["ref_mismatch"]
    share = counts["written"] / placed if placed else float("nan")
    table = pl.concat(rows) if rows else pl.DataFrame(schema=dict(offset=pl.Int64, chrom=pl.Utf8, pos=pl.Int64,
                                                                   ref=pl.UInt8, alt=pl.UInt8))
    if not share >= least_ref_match:                 # NaN (nothing placed) fails too
        del bases
        part.unlink()
        raise typer.Exit(f"only {share:.4f} of {placed:,} placed variants have the genome's base as REF: another "
                         "assembly, chromosome names (--chrom-prefix?) or coordinates are off")
    back = np.asarray(bases[table["offset"].to_numpy()])              # every written variant read back
    if not np.array_equal(back, table["alt"].to_numpy()):
        raise typer.Exit("a written variant does not read back")
    ref_bases = np.memmap(src / "bases.u8", dtype=np.uint8, mode="r")
    changed = 0
    for a in range(0, len(bases), 1 << 27):
        changed += int((np.asarray(bases[a:a + (1 << 27)]) != np.asarray(ref_bases[a:a + (1 << 27)])).sum())
    if changed != table["offset"].n_unique():
        raise typer.Exit(f"{changed:,} bases differ from the reference, {table['offset'].n_unique():,} places were written")
    del bases
    part.replace(out / "bases.u8")
    shutil.copyfile(src / "contigs.parquet", out / "contigs.parquet")
    table.write_parquet(out / "variants.parquet")
    (out / "variant.json").write_text(json.dumps(dict(
        genome=new_name, reference=name, sample=sample or "the VCF's only sample", vcf=vcf.name,
        definition="the reference's prepared bases with the sample's homozygous single-base substitutions written "
                   "in; same layout and coordinates as the reference",
        counts=counts, ref_match=share, bases_changed=changed, keep_filter=keep_filter,
        reference_bases_sha256=sha256(src / "bases.u8"), bases_sha256=sha256(out / "bases.u8"),
        contigs_sha256=sha256(out / "contigs.parquet")), indent=1))
    typer.echo(f"{new_name}: {counts['written']:,} substitutions written of {counts['records']:,} records "
               f"(REF matches {share:.4%}); left out: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()
                                                                     if k not in ("records", "written")))


if __name__ == "__main__":
    typer.run(main)
