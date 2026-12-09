"""Carried alleles as a masked-base target: a population VCF's single-base substitutions as a site store, windows
drawn evenly over the frequency classes, the alternative allele asked at the masked sites, and a base head refitted
on them through genome-train while everything else stays as it was."""
from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

import kron_core.blocks
import kron_core.paths
from kron_core.testing import CausalMixer
from kron_dna import alleles as AL
from kron_dna import genome as G

spec = importlib.util.spec_from_file_location(
    "prep_allele_sites", Path(__file__).parents[1] / "scripts" / "kron_dna" / "prep_allele_sites.py")
PA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PA)
LETTER = "ACGT"


def test_only_single_base_records_with_a_frequency_are_kept():
    lines = ["##x\n", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tS1\n",
             "1\t10\t.\tA\tG\t.\tPASS\tAC=3;AN=100;AF=0.03\tGT\t0|1\n",
             "1\t11\t.\tA\tG,T\t.\tPASS\tAF=0.1,0.1\tGT\t0|1\n",          # two alternative alleles
             "1\t12\t.\tAT\tA\t.\tPASS\tAF=0.1\tGT\t0|1\n",                # a deletion
             "1\t13\t.\tC\tT\t.\tLowQual\tAF=0.1\tGT\t0|1\n",
             "1\t14\t.\tC\tT\t.\t.\tAC=0;AN=100\tGT\t0|0\n",               # nobody carries it
             "1\t15\t.\tc\tt\t.\t.\tAC=5;AN=50\tGT\t0|1\n"]                # AF from AC / AN
    rows, left = PA.records(lines, "chr")
    assert rows == [("chr1", 10, "A", "G", 0.03, 3), ("chr1", 15, "C", "T", 0.1, 5)]
    assert left == dict(not_single_base=1, several_alleles=1, filtered=1, no_frequency=1)


def test_a_position_goes_to_its_layout_offset():
    contigs = pl.DataFrame({"chrom": ["c1", "c1", "c2"], "start": [10, 100, 0], "end": [30, 140, 16], "offset": [0, 20, 60]})
    t = pl.DataFrame({"chrom": ["c1", "c1", "c1", "c2", "cX"], "pos": [11, 31, 101, 16, 5]})      # 1-based
    assert PA.offsets(t, contigs).tolist() == [0, -1, 20, 75, -1]


def store_from(tmp_path, monkeypatch, genome_dir, name, per_chrom, seed=0, leave_out=""):
    """A store of random substitutions on the test genome ``name``: per chromosome ``per_chrom`` sites."""
    monkeypatch.setattr(kron_core.paths, "interim_dir", lambda *parts: genome_dir.parents[1].joinpath(*parts))
    idx = pl.read_parquet(genome_dir / "contigs.parquet")
    bases = np.fromfile(genome_dir / "bases.u8", dtype=np.uint8)
    rng = np.random.default_rng(seed)
    lines = ["#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"]
    for r in idx.iter_rows(named=True):
        n = r["end"] - r["start"]
        for p in np.sort(rng.choice(n, min(per_chrom, n // 4), replace=False)):
            ref = int(bases[r["offset"] + p])
            if ref > 3:
                continue
            alt = int((ref + 1 + rng.integers(0, 3)) % 4)
            af = float(rng.choice([0.0005, 0.005, 0.03, 0.1, 0.4]))
            lines.append(f"{r['chrom']}\t{r['start'] + p + 1}\t.\t{LETTER[ref]}\t{LETTER[alt]}\t.\tPASS\tAF={af}\n")
    with gzip.open(tmp_path / "v.vcf.gz", "wt") as f:
        f.writelines(lines)
    PA.part(tmp_path / "v.vcf.gz", tmp_path / "part.parquet", name=name, chrom_prefix="")
    PA.join(tmp_path / "alleles", [tmp_path / "part.parquet"], name=name, strata="0.001,0.01,0.05,0.2", leave_out=leave_out)
    return tmp_path / "alleles", idx, bases


def test_the_store_and_its_draws(genomes, tmp_path, monkeypatch):
    path, idx, bases = store_from(tmp_path, monkeypatch, genomes["hgt"], "hgt", 400, leave_out="chr2")
    meta = json.loads((path / "sites.json").read_text())
    off = np.fromfile(path / "offset.i64", dtype=np.int64)
    assert meta["sites"] == len(off) > 0 and (np.diff(off) > 0).all() and meta["left_out"] == ["chr2"]
    assert np.array_equal(bases[off], np.fromfile(path / "ref.u8", dtype=np.uint8))
    assert (np.fromfile(path / "alt.u8", dtype=np.uint8) != bases[off]).all()
    assert sum(meta["by_stratum"]) == meta["sites"] and len(meta["by_stratum"]) == 5 and min(meta["by_stratum"]) > 0
    everything = pl.read_parquet(path / "sites.parquet")
    assert everything.height == meta["sites"] + meta["left_out_sites"] and "chr2" in everything["chrom"].to_list()
    contigs = idx.select("chrom", "start", "end", "offset")
    s = AL.AlleleSites(path, contigs, {"chr8", "chr9"}, 1024, 16)
    c1 = contigs.filter(pl.col("chrom") == "chr1").row(0, named=True)
    assert s.counts["sites"] > 0 and s.offset.min() >= c1["offset"] and s.offset.max() < c1["offset"] + 6000
    rng = np.random.default_rng(1)
    seen = np.zeros(5)
    for _ in range(40):
        lo, pick = s.sample(rng, 20)
        assert (lo - c1["offset"]) % 16 == 0 and c1["offset"] <= lo <= c1["offset"] + 6000 - 1024
        assert 0 < len(pick) <= 20 and len(set(pick.tolist())) == len(pick)
        assert (s.offset[pick] >= lo).all() and (s.offset[pick] < lo + 1024).all()
        seen += np.bincount(s.stratum[pick], minlength=5)
    assert seen.min() > 0.6 * seen.max()                       # every frequency class about as often
    with pytest.raises(ValueError, match="another layout"):
        AL.AlleleSites(path, contigs, set(), 1024, 16, fingerprint="0" * 64)


def test_the_loss_asks_for_the_alternative_allele_at_the_masked_sites(genomes, tmp_path, monkeypatch):
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    path, idx, bases = store_from(tmp_path, monkeypatch, genomes["hgt"], "hgt", 400)
    s = AL.AlleleSites(path, idx.select("chrom", "start", "end", "offset"), {"chr8", "chr9"}, 1024, 8)
    torch.manual_seed(0)
    m = G.KronGenome(G.KronGenomeConfig(d_model=32, n_heads=2, n_layers=2, ff_units=64, stem_channels=8, n_down=3,
                                        arch="v2", dropout=0.0))
    seen = {}

    def read(a, b):
        return bases[a:b]

    real = m.forward

    def spy(x, *a, **k):
        seen["x"], seen["at"] = x.clone(), m.head_at.clone()
        return real(x, *a, **k)

    m.forward = spy
    rng = np.random.default_rng(0)
    draws = [s.sample(rng, 32) for _ in range(2)]
    import contextlib
    loss, st = AL.allele_loss(m, s, draws, read, torch.device("cpu"), contextlib.nullcontext())
    n = sum(len(p) for _, p in draws)
    assert st["sites"] == n and st["ref_mismatch"] == 0 and loss.requires_grad
    assert int(seen["at"].sum()) == n and (seen["x"][seen["at"]] == AL.MASK).all()
    for row, (lo, pick) in enumerate(draws):                   # only the chosen sites are masked, the rest is the reference
        x = seen["x"][row].numpy()
        at = s.offset[pick] - lo
        rest = np.ones(1024, dtype=bool)
        rest[at] = False
        assert np.array_equal(x[rest], bases[lo:lo + 1024][rest])
    assert m.head_at is None and m.x_active is None
    G.train_only(m, "head")
    m.forward = real
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-2)
    first = None
    for _ in range(30):                                        # the same sites again: the head learns their alleles
        loss, st = AL.allele_loss(m, s, draws, read, torch.device("cpu"), contextlib.nullcontext())
        first = first or float(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < first - 0.1 and 0 <= st["alt_over_ref"] <= 1       # a head on a frozen random trunk: a little
    wrong = np.fromfile(path / "ref.u8", dtype=np.uint8)
    s.ref = (s.ref + 1) % 4                                    # a store on other bases: every site is refused
    none, st = AL.allele_loss(m, s, draws, read, torch.device("cpu"), contextlib.nullcontext())
    assert none is None and st["ref_mismatch"] == n and len(wrong)


def test_the_base_head_is_refitted_on_alleles_through_genome_train(genomes, tmp_path, monkeypatch):
    """A parent, then --train-only head --allele-sites --allele-only: only the base head differs from the parent,
    alleles.csv has a row per step, and the run records the store."""
    from test_kron_dna_split import make_recipe_data, real_model_cpu, recipe
    from test_kron_dna_multigenome import run
    path, _, _ = store_from(tmp_path, monkeypatch, genomes["hgt"], "hgt", 400)
    nd = make_recipe_data(genomes)
    real_model_cpu(monkeypatch)
    from kron_dna import cli
    args = recipe(nd, "v2") + ["--tokens-per-step", "4096", "--eval-every", "3", "--inter-levels", "3"]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "parent", args + ["--curriculum", "2048:3"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    parent = torch.load(tmp_path / "parent" / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
    out = tmp_path / "child"
    extra = ["--init", str(tmp_path / "parent" / "checkpoint.pt"), "--curriculum", "2048:4", "--train-only", "head",
             "--allele-sites", str(path), "--allele-window", "2048", "--allele-per-window", "64", "--allele-only"]
    res, _ = run(cli, monkeypatch, genomes["root"], out, args + extra)
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "--allele-sites:" in " ".join(res.output.split())
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["run_record"]["allele_sites"]["only"] is True and ck["run_record"]["allele_sites"]["sites"] > 0
    differ = sorted(k for k in ck["model"] if k in parent and not torch.equal(ck["model"][k], parent[k]))
    assert differ and all(k.startswith("head.") for k in differ), differ[:6]
    rows = pl.read_csv(out / "alleles.csv")
    assert rows.height == 4 and (rows["sites"] > 0).all() and rows["loss"].is_finite().all()
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "x", args + ["--curriculum", "2048:1", "--allele-only"])
    assert res.exit_code != 0


from test_kron_dna_multigenome import genomes  # noqa: E402,F401  (a fixture)
