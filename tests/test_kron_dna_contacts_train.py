"""genome-train --contact-stores/--contact-weight: the contact head trains on the core's states of primary rows, and
its loss joins the total (CPU, a stub model that hands back core states)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from kron_dna import cli
from kron_dna import contacts as C
from kron_dna import genome as G
import test_kron_dna_multigenome as MGT
from test_kron_dna_multigenome import SMALL, genomes, run  # noqa: F401  (genomes is a fixture)

CELL, DIAGS = 256, 3


class StubWithCore(MGT.StubGenome):
    """The stub, plus core states per 128-bp bin and the contact head the config asks for."""

    def __init__(self, config):
        super().__init__(config)
        self.core_proj = torch.nn.Linear(4, 16)
        tracks = int(getattr(config, "contact_tracks", 0) or 0)
        self.contact_head = (C.ContactHead(16, 8, int(config.contact_reach), tracks) if tracks else None)
        self.contact_profile_head = (C.ContactProfileHead(16, 8, int(config.contact_reach), tracks)
                                     if tracks and getattr(config, "contact_profile", False) else None)

    def forward(self, seq, segments=None, context=None):
        logits, _, _ = super().forward(seq, segments, context)
        b, length = seq.shape[0], seq.shape[-1]
        core = self.core_proj(logits.reshape(b, length // 128, 128, -1).mean(2))
        return logits, core, None


def contact_store(path: Path, chroms: dict[str, int], scale: float) -> Path:
    """One store over ``chroms`` (name: length) in cells of CELL bases, DIAGS diagonals, values ``scale * (1 + d)``."""
    path.mkdir(parents=True)
    rows, off = [], 0
    for c, n in chroms.items():
        k = -(-n // CELL)
        rows.append((c, n, k, off, 0))
        off += k
    m = np.tile(scale * (1 + np.arange(DIAGS, dtype=np.float32)), (off, 1)).astype(np.float16)
    m.tofile(path / "contacts.f16")
    pl.DataFrame(rows, schema=["chrom", "length", "cells", "offset", "masked"], orient="row").write_parquet(
        path / "chroms.parquet")
    (path / "hic.json").write_text(json.dumps(dict(bin=CELL, diagonals=DIAGS)))
    return path


def test_the_contact_head_trains_and_reports(genomes, tmp_path, monkeypatch):
    MGT.cpu_only(monkeypatch)
    monkeypatch.setattr(G, "KronGenome", StubWithCore)
    chroms = {"chr1": 6000, "chr2": 4000, "chr3": 700, "chr8": 2600, "chr9": 1900}
    stores = [contact_store(tmp_path / "hic" / n, chroms, s) for n, s in (("a", 1.0), ("b", 2.0))]
    out = tmp_path / "run"
    args = SMALL + ["--steps", "4", "--eval-every", "2", "--batch-size", "2",
                    "--contact-stores", ",".join(map(str, stores)), "--contact-weight", "0.5"]
    res, _ = run(cli, monkeypatch, genomes["root"], out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    text = MGT.flat(res.output)
    assert "contacts: 2 maps (a, b), 256-base cells, 3 diagonals, pair weight 0.5, profile weight 0" in text
    assert "contact head: train MSE" in text
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["config"]["contact_tracks"] == 2 and ck["config"]["contact_reach"] == DIAGS
    head = [k for k in ck["model"] if k.startswith("contact_head.")]
    assert head and all(torch.isfinite(ck["model"][k]).all() for k in head)
    mse = [float(x) for x in text.split("contact head: train MSE ")[1:] for x in [x.split()[0]]]
    assert mse and all(np.isfinite(mse))


def test_contact_weight_needs_stores(genomes, tmp_path, monkeypatch):
    MGT.cpu_only(monkeypatch)
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "run",
                 SMALL + ["--steps", "1", "--contact-weight", "0.5"])
    assert res.exit_code != 0 and "needs --contact-stores" in MGT.flat(res.output + repr(res.exception))


def test_the_profile_head_trains_beside_the_pair_head(genomes, tmp_path, monkeypatch):
    MGT.cpu_only(monkeypatch)
    monkeypatch.setattr(G, "KronGenome", StubWithCore)
    chroms = {"chr1": 6000, "chr2": 4000, "chr3": 700, "chr8": 2600, "chr9": 1900}
    stores = [contact_store(tmp_path / "hic" / n, chroms, s) for n, s in (("a", 1.0), ("b", 2.0))]
    out = tmp_path / "run"
    args = SMALL + ["--steps", "4", "--eval-every", "2", "--batch-size", "2", "--contact-stores",
                    ",".join(map(str, stores)), "--contact-weight", "0.5", "--contact-profile-weight", "0.25"]
    res, _ = run(cli, monkeypatch, genomes["root"], out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    text = MGT.flat(res.output)
    assert "pair weight 0.5, profile weight 0.25" in text
    assert "contact profile head: train MSE" in text and "contact head: train MSE" in text
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["config"]["contact_profile"] is True
    assert any(k.startswith("contact_profile_head.") for k in ck["model"])


def test_the_profile_loss_counts_only_anchor_cells_when_asked(genomes, tmp_path, monkeypatch):
    MGT.cpu_only(monkeypatch)
    monkeypatch.setattr(G, "KronGenome", StubWithCore)
    chroms = {"chr1": 6000, "chr2": 4000, "chr3": 700, "chr8": 2600, "chr9": 1900}
    a = contact_store(tmp_path / "hic" / "a", chroms, 1.0)
    b = contact_store(tmp_path / "hic" / "b", chroms, 2.0)
    total = sum(-(-n // CELL) for n in chroms.values())
    anc = np.zeros(total, dtype=np.uint8); anc[::3] = 1                 # a pull-down store: every third cell
    anc.tofile(b / "anchors.u8")
    out = tmp_path / "run"
    args = SMALL + ["--steps", "4", "--eval-every", "2", "--batch-size", "2", "--contact-stores", f"{a},{b}",
                    "--contact-profile-weight", "0.5", "--contact-anchors"]
    res, _ = run(cli, monkeypatch, genomes["root"], out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    text = MGT.flat(res.output)
    assert "profile weight 0.5 (anchor cells only)" in text
    assert "contact profile head: train MSE" in text


def test_maps_added_on_resume_grow_the_heads_by_name(genomes, tmp_path, monkeypatch):
    """A run resumed with more contact maps keeps each saved map's output weights (by name, any order) and starts
    the new map from the saved maps' mean; the checkpoint records its map names."""
    MGT.cpu_only(monkeypatch)
    monkeypatch.setattr(G, "KronGenome", StubWithCore)
    chroms = {"chr1": 6000, "chr2": 4000, "chr3": 700, "chr8": 2600, "chr9": 1900}
    st = {n: contact_store(tmp_path / "hic" / n, chroms, s) for n, s in (("a", 1.0), ("b", 2.0), ("c", 3.0))}
    out = tmp_path / "run"
    base = SMALL + ["--eval-every", "2", "--batch-size", "2", "--contact-weight", "0.5", "--contact-profile-weight", "0.25"]
    res, _ = run(cli, monkeypatch, genomes["root"], out,
                 base + ["--steps", "2", "--contact-stores", f"{st['a']},{st['b']}"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    ck2 = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck2["contact_names"] == ["a", "b"]
    res, _ = run(cli, monkeypatch, genomes["root"], out,
                 base + ["--steps", "4", "--contact-stores", f"{st['c']},{st['b']},{st['a']}"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    text = MGT.flat(res.output)
    assert "grown on resume from 2 to 3 maps; added ['c']" in text and "resumed at step 2" in text
    ck4 = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck4["config"]["contact_tracks"] == 3 and len(ck4["contact_names"]) == 3


def test_older_checkpoints_take_their_map_names_from_a_file(genomes, tmp_path, monkeypatch):
    MGT.cpu_only(monkeypatch)
    monkeypatch.setattr(G, "KronGenome", StubWithCore)
    chroms = {"chr1": 6000, "chr2": 4000, "chr3": 700, "chr8": 2600, "chr9": 1900}
    st = {n: contact_store(tmp_path / "hic" / n, chroms, s) for n, s in (("a", 1.0), ("b", 2.0), ("c", 3.0))}
    out = tmp_path / "run"
    base = SMALL + ["--eval-every", "2", "--batch-size", "2", "--contact-weight", "0.5"]
    res, _ = run(cli, monkeypatch, genomes["root"], out, base + ["--steps", "2", "--contact-stores", f"{st['a']},{st['b']}"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    ck.pop("contact_names"); torch.save(ck, out / "checkpoint.pt")       # as written before names were recorded
    names = tmp_path / "names.txt"; names.write_text("a\nb\n")
    res, _ = run(cli, monkeypatch, genomes["root"], out, base + ["--steps", "4", "--contact-stores",
                 f"{st['a']},{st['b']},{st['c']}", "--contact-names-saved", str(names)])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "grown on resume from 2 to 3 maps; added ['c']" in MGT.flat(res.output)


def test_weight_ema_writes_an_averaged_model_and_continues_on_resume(genomes, tmp_path, monkeypatch):
    MGT.cpu_only(monkeypatch)
    out = tmp_path / "run"
    res, _ = run(cli, monkeypatch, genomes["root"], out, SMALL + ["--steps", "4", "--eval-every", "2", "--weight-ema", "0.5"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "--weight-ema 0.5: averaging" in MGT.flat(res.output)
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    ema = torch.load(out / "checkpoint-ema.pt", map_location="cpu", weights_only=False)
    assert ema["step"] == ck["step"] and ema["weight_ema"] == 0.5 and set(ema["model"]) == set(ck["model"])
    moved = [k for k, v in ck["model"].items() if v.is_floating_point() and not torch.equal(v, ema["model"][k])]
    assert moved, "the average should lag the trained weights"
    res, _ = run(cli, monkeypatch, genomes["root"], out, SMALL + ["--steps", "6", "--eval-every", "2", "--weight-ema", "0.5"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "continued from" in MGT.flat(res.output)


def test_progress_every_writes_a_line_between_evaluations(genomes, tmp_path, monkeypatch):
    MGT.cpu_only(monkeypatch)
    out = tmp_path / "run"
    res, _ = run(cli, monkeypatch, genomes["root"], out, SMALL + ["--steps", "6", "--eval-every", "4", "--progress-every", "2"])
    assert res.exit_code == 0, res.output
    text = MGT.flat(res.output)
    assert "step 2: training, loss" in text and "s a step over the last 2" in text
    assert "step 4: training" not in text and "step 6: training" not in text       # evaluations write their own
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "quiet", SMALL + ["--steps", "2", "--eval-every", "2"])
    assert "training, loss" not in MGT.flat(res.output)
