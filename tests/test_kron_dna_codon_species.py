"""genome-train with a codon head on two genomes: --codon-store (the primary's) and --codon-species GENOME:STORE (a
further genome's). Each genome's rows are scored on its own store's codons, with its own centre; the option is
refused for a genome the run does not have, twice for one genome, and without --codon-weight."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from kron_dna import genome as G

from test_kron_dna_multigenome import flat, genomes, run  # noqa: F401  (genomes is a fixture)
from test_kron_dna_split import make_recipe_data, real_model_cpu, recipe


def codon_store(d: Path, genome: Path, seed: int, every: int = 30) -> Path:
    """A made-up codon store over a genome's whole layout: one codon every ``every`` bases, 64 features each."""
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    total = int(np.fromfile(genome / "bases.u8", dtype=np.uint8).size)
    first = np.arange(5, total - 3, every, dtype=np.int64)
    np.stack([first, first + 1, first + 2], 1).tofile(d / "pos.i64")
    rng.integers(0, 16384, (len(first), 64)).astype(np.uint16).tofile(d / "feat.u16")
    rng.integers(1, 256, (len(first), 64)).astype(np.uint8).tofile(d / "val.u8")
    np.full(len(first), 9.5, np.float32).tofile(d / "scale.f32")
    (d / "codons.json").write_text(json.dumps(dict(codons=len(first), features_per_codon=64, transcripts=1)))
    return d


def test_each_genomes_rows_are_scored_on_its_own_codons(genomes, tmp_path, monkeypatch):
    nd = make_recipe_data(genomes)
    real_model_cpu(monkeypatch)
    from kron_dna import cli
    prim = codon_store(tmp_path / "codons-hgt", genomes["hgt"], 1)
    other = codon_store(tmp_path / "codons-gB", genomes["gB"], 2)
    seen = []
    real = G.protein_targets

    def watched(feat, val, scale, dims, centre=None):
        if centre is not None:
            seen.append((tuple(centre.flatten()[:4].tolist()), len(feat)))
        return real(feat, val, scale, dims, centre)

    monkeypatch.setattr(G, "protein_targets", watched)
    args = [a if a != "gB:0.1:64" else "gB:0.5:64" for a in recipe(nd, "v2")] + [
        "--tokens-per-step", "4096", "--eval-every", "4", "--curriculum", "2048:4", "--codon-dims", "16",
        "--codon-weight", "0.1", "--codon-on", "all", "--codon-store", str(prim)]
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "both", args + ["--codon-species", f"gB:{other}"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    text = flat(res.output)
    assert "transcripts from codons-hgt" in text and "transcripts from codons-gB" in text
    centres = {c for c, _ in seen}
    assert len(centres) == 2 and all(n > 0 for _, n in seen)         # both stores' codons, each with its own centre
    seen.clear()
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "one", args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert len({c for c, _ in seen}) == 1                             # without the option: the primary's codons only
    for bad, why in ((["--codon-species", f"nope:{other}"], "not one of this run's further genomes"),
                     (["--codon-species", f"gB:{other}", "--codon-species", f"gB:{other}"], "each genome once"),
                     (["--codon-species", "gB"], "GENOME:STORE")):
        res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "bad", args + bad)
        assert res.exit_code != 0 and why in flat(res.output), res.output
    # a further genome's store with its split: only the training split's codons are trained on
    total = int(np.fromfile(genomes["gB"] / "bases.u8", dtype=np.uint8).size)
    half = np.ones(total, dtype=np.uint8)
    half[total // 2:] = 4
    half.tofile(tmp_path / "gB-split.u8")
    pos = np.fromfile(other / "pos.i64", dtype=np.int64).reshape(-1, 3)
    n_train = int((pos.min(1) < total // 2).sum())
    assert 0 < n_train < len(pos)
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "half", args + ["--codon-species", f"gB:{other}:{tmp_path / 'gB-split.u8'}"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert f"trains on the {n_train:,} codons of the training split" in flat(res.output)
    k = args.index("--codon-weight")
    off = args[:k] + args[k + 2:]                                     # the flag and its value, nothing else
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "off", off + ["--codon-species", f"gB:{other}"])
    assert res.exit_code != 0 and "needs --codon-weight" in flat(res.output)
