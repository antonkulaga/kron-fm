"""Single-base substitutions of a population VCF as an allele-site store for ``genome-train --allele-sites``
(``kron_dna.alleles``).

    uv run python scripts/kron_dna/prep_allele_sites.py part VCF.gz PART.parquet --name hg38 [--chrom-prefix ""]
        [--genotypes]
    uv run python scripts/kron_dna/prep_allele_sites.py join OUT_DIR PART.parquet... --name hg38 \
        [--strata 0.001,0.01,0.05,0.2] [--leave-out chr3,chr10,chr16]

``part`` reads one VCF (one chromosome of a panel; only its first eight columns are parsed, so thousands of sample
columns cost reading, not memory) and keeps the records that are one base to one base, with one alternative allele,
FILTER ``PASS`` or ``.``, an ``AF`` (or ``AC`` and ``AN``) in INFO above zero, whose REF is the prepared genome's
base there. It writes chrom, pos (1-based), ref, alt, af, ac and the layout offset.

``join`` sorts the parts by offset and writes the store: ``offset.i64``, ``ref.u8``, ``alt.u8``, ``stratum.u8`` and
``sites.json``. A site's stratum is the number of ``--strata`` bounds its allele frequency reaches (four bounds:
five classes, rarest 0). Where two alleles share a position the more frequent is kept: the loss masks a base and
asks for one allele. ``--leave-out`` chromosomes are not written, so a refit never sees their sites; ``sites.parquet``
beside the store keeps every kept site with chrom and pos, for asking whether a benchmark variant was in the panel.

``part --genotypes`` (a phased panel: ``GT`` first in FORMAT, alleles joined by ``|``) also writes
``PART.parquet.bits.npy``: per kept site one bit per haplotype (two per sample, in the VCF's sample order; a haploid
call fills both), set where it carries the alternative. When every part has one, ``join`` writes ``carriers.bits``
in the store's site order and ``samples.txt``; ``sites.json`` gets ``haplotypes``. A missing call counts as the
reference (counted in the part's note).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import typer

app = typer.Typer(add_completion=False)
CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def info_af(info: str) -> tuple[float, int]:
    """(allele frequency, allele count) of a one-alternative record's INFO; AF from AC / AN when AF is absent."""
    f = dict(kv.split("=", 1) for kv in info.split(";") if "=" in kv)
    ac = int(f["AC"]) if f.get("AC", "").isdigit() else -1
    if "AF" in f:
        return float(f["AF"]), ac
    if ac >= 0 and f.get("AN", "").isdigit() and int(f["AN"]) > 0:
        return ac / int(f["AN"]), ac
    return float("nan"), ac


def records(lines, prefix: str = ""):
    """(chrom, pos, ref, alt, af, ac) of the usable records among VCF ``lines``, and the counts of what was not."""
    left = dict(not_single_base=0, several_alleles=0, filtered=0, no_frequency=0)
    out = []
    for line in lines:
        if line.startswith("#"):
            continue
        p = line.split("\t", 8)
        ref, alt = p[3].upper(), p[4].upper()
        if "," in alt:
            left["several_alleles"] += 1
        elif ref not in CODE or alt not in CODE:
            left["not_single_base"] += 1
        elif p[6] not in ("PASS", "."):
            left["filtered"] += 1
        else:
            af, ac = info_af(p[7])
            if not af > 0:
                left["no_frequency"] += 1
            else:
                out.append((prefix + p[0], int(p[1]), ref, alt, af, ac))
    return out, left


def genotype_records(lines, prefix: str = ""):
    """:func:`records` over the byte lines of a phased VCF, with each usable record's carriers: (rows, counts, bits
    ``[records, ceil(2 * samples / 8)]`` uint8 as ``np.packbits`` writes them, the sample names, the number of
    missing calls)."""
    left = dict(not_single_base=0, several_alleles=0, filtered=0, no_frequency=0)
    out, bits, samples, missing = [], [], [], 0
    one = ord("1")
    for line in lines:
        if line.startswith(b"#"):
            if line.startswith(b"#CHROM"):
                samples = line.rstrip(b"\r\n").decode().split("\t")[9:]
            continue
        p = line.split(b"\t", 9)
        ref, alt = p[3].upper().decode(), p[4].upper().decode()
        if "," in alt:
            left["several_alleles"] += 1
        elif ref not in CODE or alt not in CODE:
            left["not_single_base"] += 1
        elif p[6] not in (b"PASS", b"."):
            left["filtered"] += 1
        else:
            af, ac = info_af(p[7].decode())
            if not af > 0:
                left["no_frequency"] += 1
                continue
            if not p[8].startswith(b"GT"):
                raise ValueError(f"{p[0].decode()}:{p[1].decode()}: FORMAT {p[8].decode()} does not start with GT")
            tail, n = p[9].rstrip(b"\r\n"), len(samples)
            if p[8] == b"GT" and len(tail) == 4 * n - 1:          # every call is two alleles: fixed width "a|b"
                g = np.frombuffer(tail + b"\t", dtype=np.uint8).reshape(n, 4)
                if not (g[:, 1] == ord("|")).all():
                    raise ValueError(f"{p[0].decode()}:{p[1].decode()}: an unphased call (needs a phased panel)")
                missing += int((g[:, [0, 2]] == ord(".")).sum())
                carry = (g[:, [0, 2]] == one).reshape(-1)
                continue_slow = False
            else:
                raw = np.frombuffer(tail, dtype=np.uint8)
                tabs = np.flatnonzero(raw == 9)
                if len(tabs) != n - 1:
                    raise ValueError(f"{p[0].decode()}:{p[1].decode()}: {len(tabs) + 1} calls for {n} samples")
                lo, hi = np.concatenate([[0], tabs + 1]), np.concatenate([tabs, [len(raw)]])
                wide = hi - lo == 3
                continue_slow = not (p[8] == b"GT" and (wide | (hi - lo == 1)).all())
                if not continue_slow:                             # "a|b" and haploid "a" calls mixed (chrX, chrY)
                    if not (raw[lo[wide] + 1] == ord("|")).all():
                        raise ValueError(f"{p[0].decode()}:{p[1].decode()}: an unphased call (needs a phased panel)")
                    first, last = raw[lo], raw[hi - 1]
                    missing += int((first == ord(".")).sum() + (last[wide] == ord(".")).sum())
                    carry = np.stack([first == one, last == one], 1).reshape(-1)   # haploid: both copies alike
            if continue_slow:                                     # further FORMAT fields: call by call
                carry = np.zeros(2 * n, dtype=bool)
                calls = tail.split(b"\t")
                for k, call in enumerate(calls):
                    gt = call.split(b":", 1)[0]
                    if b"/" in gt:
                        raise ValueError(f"{p[0].decode()}:{p[1].decode()}: an unphased call (needs a phased panel)")
                    al = gt.split(b"|")
                    missing += sum(x == b"." for x in al)
                    carry[2 * k], carry[2 * k + 1] = al[0] == b"1", al[-1] == b"1"   # haploid: both copies alike
            out.append((prefix + p[0].decode(), int(p[1]), ref, alt, af, ac))
            bits.append(np.packbits(carry))
    width = -(-2 * len(samples) // 8)
    return out, left, (np.stack(bits) if bits else np.zeros((0, width), dtype=np.uint8)), samples, missing


def offsets(table: pl.DataFrame, contigs: pl.DataFrame) -> np.ndarray:
    """The layout offset of each (chrom, pos) row of ``table``, -1 outside the prepared contigs."""
    out = np.full(table.height, -1, dtype=np.int64)
    chrom, pos = table["chrom"].to_numpy(), table["pos"].to_numpy() - 1
    for (c,), part in contigs.sort("start").group_by(["chrom"], maintain_order=True):
        at = np.flatnonzero(chrom == c)
        if not len(at):
            continue
        s, e, o = part["start"].to_numpy(), part["end"].to_numpy(), part["offset"].to_numpy()
        k = np.searchsorted(s, pos[at], side="right") - 1
        j = np.maximum(k, 0)
        ok = (k >= 0) & (pos[at] < e[j])
        out[at[ok]] = (o[j] + pos[at] - s[j])[ok]
    return out


@app.command()
def part(vcf: Path, out: Path, name: str = "hg38", chrom_prefix: str = "", genotypes: bool = False) -> None:
    from kron_core.paths import interim_dir

    g = interim_dir("genome", name)
    contigs = pl.read_parquet(g / "contigs.parquet")
    bits, extra = None, {}
    if genotypes:
        with (gzip.open if str(vcf).endswith(".gz") else open)(vcf, "rb") as f:
            rows, left, bits, samples, missing = genotype_records(f, chrom_prefix)
        extra = dict(samples=samples, missing_calls=missing)
    else:
        with (gzip.open if str(vcf).endswith(".gz") else open)(vcf, "rt") as f:
            rows, left = records(f, chrom_prefix)
    t = pl.DataFrame(rows, schema=["chrom", "pos", "ref", "alt", "af", "ac"], orient="row")
    t = t.with_columns(offset=pl.Series(offsets(t, contigs)))
    on = t.filter(pl.col("offset") >= 0)
    bases = np.memmap(g / "bases.u8", dtype=np.uint8, mode="r")
    same = np.asarray(bases[on["offset"].to_numpy()]) == np.array([CODE[r] for r in on["ref"].to_list()], dtype=np.uint8)
    kept = on.filter(pl.Series(same))
    out.parent.mkdir(parents=True, exist_ok=True)
    if bits is not None:                                 # the rows of the kept sites, in the parquet's order
        mine = bits[(t["offset"] >= 0).to_numpy()][same]
        np.save(str(out) + ".bits.npy", mine)
        counted = np.unpackbits(mine, axis=1)[:, :2 * len(extra["samples"])].sum(1) if len(mine) else np.zeros(0)
        with_ac = kept["ac"].to_numpy() >= 0
        extra["carriers_equal_ac"] = float((counted[with_ac] == kept["ac"].to_numpy()[with_ac]).mean()) if with_ac.any() else None
    kept.write_parquet(out)
    note = dict(vcf=vcf.name, kept=kept.height, off_layout=t.height - on.height, ref_differs=int((~same).sum()),
                **left, **extra)
    Path(str(out) + ".json").write_text(json.dumps(note))
    typer.echo(f"{vcf.name}: {note}")
    if on.height and same.mean() < 0.99:
        raise typer.BadParameter(f"{vcf.name}: REF equals the prepared genome at {same.mean():.3f} of the sites; "
                                 "another assembly, or a chromosome naming that --chrom-prefix should fix")


@app.command()
def join(out: Path, parts: list[Path], name: str = "hg38", strata: str = "0.001,0.01,0.05,0.2",
         leave_out: str = "") -> None:
    from kron_core.paths import interim_dir
    from kron_dna.genome import layout_fingerprint

    bounds = sorted(float(x) for x in strata.split(",") if x.strip())
    left = [c.strip() for c in leave_out.split(",") if c.strip()]
    t = pl.concat([pl.read_parquet(p).with_row_index("part_row").with_columns(part=pl.lit(k, dtype=pl.Int32))
                   for k, p in enumerate(parts)]).sort("offset", "af", descending=[False, True])
    n_all = t.height
    t = t.unique(subset="offset", keep="first", maintain_order=True)            # the more frequent of two alleles
    shared = n_all - t.height
    t = t.with_columns(stratum=pl.Series(np.searchsorted(np.array(bounds), t["af"].to_numpy(), side="right").astype(np.uint8)))
    kept = t.filter(~pl.col("chrom").is_in(left))
    out.mkdir(parents=True, exist_ok=True)
    kept["offset"].to_numpy().astype(np.int64).tofile(out / "offset.i64")
    for col in ("ref", "alt"):
        np.array([CODE[x] for x in kept[col].to_list()], dtype=np.uint8).tofile(out / f"{col}.u8")
    kept["stratum"].to_numpy().astype(np.uint8).tofile(out / "stratum.u8")
    t.select("chrom", "pos", "ref", "alt", "af", "ac", "offset", "stratum").write_parquet(out / "sites.parquet")
    counts = np.bincount(kept["stratum"].to_numpy(), minlength=len(bounds) + 1).tolist()
    with_bits = [Path(str(p) + ".bits.npy").exists() for p in parts]
    hap = {}
    if any(with_bits):
        if not all(with_bits):
            raise typer.BadParameter("some parts have genotypes (.bits.npy) and some do not")
        notes = [json.loads(Path(str(p) + ".json").read_text()) for p in parts]
        samples = notes[0]["samples"]
        if any(n_["samples"] != samples for n_ in notes):
            raise typer.BadParameter("the parts' VCFs do not list the same samples in the same order")
        which, row = kept["part"].to_numpy(), kept["part_row"].to_numpy().astype(np.int64)
        cut = np.flatnonzero(np.diff(which)) + 1                 # runs of one part, in the store's order
        with open(out / "carriers.bits.part", "wb") as f:
            for a, b in zip(np.concatenate([[0], cut]), np.concatenate([cut, [len(which)]])):
                if b > a:
                    np.load(str(parts[int(which[a])]) + ".bits.npy", mmap_mode="r")[row[a:b]].tofile(f)
        (out / "carriers.bits.part").replace(out / "carriers.bits")
        (out / "samples.txt").write_text("\n".join(samples) + "\n")
        hap = dict(haplotypes=2 * len(samples), samples=len(samples),
                   carriers="carriers.bits: per site a row of np.packbits over the haplotypes (sample k: 2k, 2k + 1)")
        for n_ in notes:
            n_.pop("samples", None)
    contigs = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet")
    (out / "sites.json").write_text(json.dumps(dict(
        genome=name, sites=kept.height, strata_bounds=bounds, by_stratum=counts, left_out=left, **hap,
        left_out_sites=t.height - kept.height, second_allele_dropped=shared,
        layout_sha256=layout_fingerprint(contigs["chrom"], contigs["start"], contigs["end"], contigs["offset"]), parts=[{k_: v_ for k_, v_ in json.loads(Path(str(p) + ".json").read_text()).items() if k_ != "samples"}
                                                          for p in parts if Path(str(p) + ".json").exists()],
        encoding="sorted by layout offset; ref and alt as A C G T = 0..3; stratum = the number of bounds the allele "
                 "frequency reaches"), indent=1))
    typer.echo(f"wrote {out}: {kept.height:,} sites, by stratum {counts}, {t.height - kept.height:,} on "
               f"{'+'.join(left) or 'no chromosome'} left out, {shared:,} second alleles dropped")


if __name__ == "__main__":
    app()
