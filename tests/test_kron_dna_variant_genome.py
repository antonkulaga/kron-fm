"""prep_variant_genome.py: a strain's genome is the reference's prepared bases with its homozygous single-base
variants written in, on the reference's layout (across a gap between contigs); everything else is left as the
reference and counted; a VCF of another assembly is refused."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import typer

spec = importlib.util.spec_from_file_location(
    "prep_variant_genome", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "prep_variant_genome.py")
VG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(VG)

LETTERS = "ACGT"


def build(tmp_path):
    rng = np.random.default_rng(3)
    chrom = rng.integers(0, 4, 3000).astype(np.uint8)
    ref = tmp_path / "genome" / "toy"
    ref.mkdir(parents=True)
    pieces = [(0, 1500, 0), (1600, 3000, 1500)]                  # a gap (no layout) between two contigs
    np.concatenate([chrom[a:b] for a, b, _ in pieces]).tofile(ref / "bases.u8")
    pl.DataFrame(dict(chrom=["chr1", "chr1"], start=[0, 1600], end=[1500, 3000], offset=[0, 1500])).write_parquet(
        ref / "contigs.parquet")
    return chrom, tmp_path / "genome"


def vcf_text(chrom, rows, shift=0):
    out = ["##fileformat=VCFv4.2", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\tS2"]
    for pos0, alt, flt, g1, g2 in rows:
        ref = LETTERS[chrom[pos0 + shift]] if isinstance(alt, str) and len(alt) >= 1 else "A"
        out.append(f"1\t{pos0 + 1}\t.\t{ref}\t{alt}\t50\t{flt}\tx\tGT:GQ\t{g1}:9\t{g2}:9")
    return "\n".join(out) + "\n"


def other(base):
    return LETTERS[(base + 1) % 4]


def run(tmp_path, monkeypatch, shift=0):
    chrom, root = build(tmp_path)
    rows = [(100, other(chrom[100]), "PASS", "1/1", "0/0"),       # written for S1
            (1700, other(chrom[1700]), "PASS", "1|1", "0/0"),     # written, behind the gap: layout 1600
            (200, other(chrom[200]), "PASS", "0/1", "1/1"),       # heterozygous in S1: left
            (300, other(chrom[300]), "LowQual", "1/1", "1/1"),    # filtered
            (400, other(chrom[400]) + "T", "PASS", "1/1", "1/1"), # an insertion
            (500, "A,C", "PASS", "1/1", "1/1"),                   # two alternatives
            (1550, other(chrom[1550]), "PASS", "1/1", "1/1")]     # in the gap: off the layout
    vcf = tmp_path / "s.vcf"
    vcf.write_text(vcf_text(chrom, rows, shift))
    monkeypatch.setattr(VG, "interim_dir", lambda kind, name: root / name)
    VG.main("toy_s1", name="toy", vcf=vcf, sample="S1", chrom_prefix="chr", keep_filter="PASS", least_ref_match=0.999)
    return chrom, root


def test_homozygous_substitutions_are_written_and_the_rest_left(tmp_path, monkeypatch):
    chrom, root = run(tmp_path, monkeypatch)
    ref = np.fromfile(root / "toy" / "bases.u8", dtype=np.uint8)
    new = np.fromfile(root / "toy_s1" / "bases.u8", dtype=np.uint8)
    diff = np.flatnonzero(ref != new).tolist()
    assert diff == [100, 1600] and len(new) == len(ref)           # chromosome 1700 is layout 1600
    assert new[100] == (chrom[100] + 1) % 4 and new[1600] == (chrom[1700] + 1) % 4
    assert pl.read_parquet(root / "toy_s1" / "contigs.parquet").equals(pl.read_parquet(root / "toy" / "contigs.parquet"))
    rec = json.loads((root / "toy_s1" / "variant.json").read_text())
    c = rec["counts"]
    assert (c["written"], c["not_homozygous_alt"], c["filtered"], c["not_a_substitution"], c["multi_allelic"],
            c["off_layout"], c["ref_mismatch"]) == (2, 1, 1, 1, 1, 1, 0)
    assert rec["ref_match"] == 1.0 and rec["bases_changed"] == 2
    v = pl.read_parquet(root / "toy_s1" / "variants.parquet").sort("offset")
    assert v["offset"].to_list() == [100, 1600] and v["pos"].to_list() == [101, 1701]
    with pytest.raises(typer.BadParameter):                       # the genome exists: never overwritten
        VG.main("toy_s1", name="toy", vcf=tmp_path / "s.vcf", sample="S1", chrom_prefix="chr", keep_filter="PASS",
                least_ref_match=0.999)


def test_a_vcf_of_other_coordinates_is_refused(tmp_path, monkeypatch):
    with pytest.raises(typer.Exit):
        run(tmp_path, monkeypatch, shift=1)                       # REF bases read one base off
    assert not (tmp_path / "genome" / "toy_s1" / "bases.u8").exists()
    with pytest.raises(typer.BadParameter):                       # two samples and none named
        VG.main("toy_x", name="toy", vcf=tmp_path / "s.vcf", sample="", chrom_prefix="chr", keep_filter="PASS",
                least_ref_match=0.999)
