"""The donor draw: a training window shown as one person's two haplotypes and scored against that person's own
channel. The input (0.5 + 0.5 at a heterozygous position, masked-base targets untouched), who may be drawn where,
and genome-train --donor-draw end to end on the CPU with a stand-in model."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from kron_dna import alleles as AL
from kron_dna import donors as DN
from kron_dna import genome as G
import test_kron_dna_multigenome as MGT
import test_kron_dna_xheads_cli as XT
from test_kron_dna_alleles import hap_store
from test_kron_dna_multigenome import genomes, run  # noqa: F401  (genomes is a fixture)


def test_two_haplotypes_become_one_input_and_no_target_moves():
    first = torch.tensor([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3]])
    other = torch.tensor([[0, 2, 2, 0, 1, 3, 4, 1, 0, 1]], dtype=torch.uint8)
    targets = torch.full((1, 10), -100)
    targets[0, 8] = 2                                  # a masked-LM target that the input still shows (BERT's 10 %)
    x = G.diploid_channels(first, other, targets)
    assert x.shape == (1, 6, 10) and x.dtype == torch.float32 and torch.allclose(x.sum(1), torch.ones(1, 10))
    want = G.one_hot(first)
    for pos, (a, b) in {1: (1, 2), 3: (3, 0), 9: (3, 1)}.items():      # both show a base and they differ
        want[0, :, pos] = 0.0
        want[0, a, pos] = want[0, b, pos] = 0.5
    assert torch.equal(x, want)                        # N (4), MASK (5), an N on the other haplotype and the target stay
    assert torch.equal(G.diploid_channels(first, other)[0, :, 8], torch.tensor([0.5, 0, 0.5, 0, 0, 0]))   # no targets
    plain = torch.tensor([[0, 1, 2, 3]])
    twin = torch.tensor([[0, 3, 2, 1]])
    assert torch.equal(G.diploid_channels(plain, twin), G.haplotype_channels(plain, twin))
    soft = G.one_hot(first) * 0.25                     # what the soft bases made stays wherever the haplotypes agree
    mixed = G.diploid_channels(first, other, targets, soft=soft)
    het = torch.tensor([False, True, False, True, False, False, False, False, False, True])
    assert torch.equal(mixed[0][:, ~het], soft[0][:, ~het]) and torch.equal(mixed[0][:, het], want[0][:, het])
    same = G.diploid_channels(first, first.to(torch.uint8), targets)   # a row that is no donor window: itself twice
    assert torch.equal(same, G.one_hot(first))


def test_a_cell_line_is_its_panel_sample():
    panel = {"HG03571": 0, "NA18858": 1}
    assert DN.panel_name("HG03571", panel) == "HG03571" and DN.panel_name("GM18858", panel) == "NA18858"
    assert DN.panel_name("GM12878", panel) is None and DN.panel_name("liver", panel) is None
    assert DN.panel_name("", panel) is None


def split_table(path: Path, parts: dict[str, str]) -> Path:
    path.write_text("sample_1000g\tsplit\n" + "".join(f"{n}\t{s}\n" for n, s in parts.items()))
    return path


def test_a_donor_is_drawn_among_the_people_observed_and_allowed(genomes, tmp_path, monkeypatch):
    path, contigs, bases, truth = hap_store(tmp_path, monkeypatch, genomes["hgt"], "hgt", leave_out="chr2")
    sites = AL.AlleleSites(path, contigs, {"chr8", "chr9"}, 16, 16)
    panel = (path / "samples.txt").read_text().split()
    ids = ["c0", "c1", "c2", "c3", "c4"]
    rows = [dict(id="c0", biosample_term="S1"), dict(id="c1", biosample_term="S3"),
            dict(id="c2", biosample_term="S1"),                # a second experiment on the same person
            dict(id="c3", biosample_term="liver"), dict(id="c4", biosample_term="S4"),
            dict(id="gone", biosample_term="S0")]              # a row for a channel the head does not hold
    every = DN.DonorDraw(sites, panel, ids, rows)
    assert every.names == ["S1", "S3", "S4"] and every.of.tolist() == [0, 1, 0, -1, 2]
    assert every.counts["donors"] == 3 and every.counts["donor_channels"] == 4
    assert every.counts["channels_without_a_person"] == 1 and every.counts["rows_of_other_channels"] == 1
    d = DN.DonorDraw(sites, panel, ids, rows, DN.train_part(split_table(tmp_path / "split.tsv",
                                                                        {"S1": "train", "S3": "validation",
                                                                         "S4": "train", "S0": "train"})))
    assert d.names == ["S1", "S4"] and d.of.tolist() == [0, -1, 0, -1, 1]      # S3 is never drawn
    assert d.counts["people_kept_out_by_the_split"] == 1 and d.counts["split_given"] is True
    rng = np.random.default_rng(0)
    seen = np.ones(5, dtype=bool)
    picks = [d.pick(seen, 100, rng) for _ in range(200)]
    assert set(picks) == {0, 1} and 60 < picks.count(0) < 140              # each person alike, not each channel
    only = np.array([False, True, False, True, True])                      # S1's two channels unobserved here
    assert {d.pick(only, 100, rng) for _ in range(20)} == {1}
    assert d.pick(np.array([False, True, False, True, False]), 100, rng) is None
    chr2 = contigs.filter(pl.col("chrom") == "chr2").row(0, named=True)    # the panel leaves chr2 out: no site there
    state = rng.bit_generator.state
    assert d.pick(seen, chr2["offset"] + 64, rng) is None and rng.bit_generator.state == state
    assert d.counts["contigs_with_sites"] == d.counts["contigs"] - 3        # chr2, and chr8 and chr9 (held out)
    assert d.channels(0, seen).tolist() == [True, False, True, False, False]
    assert d.channels(0, np.array([False, True, True, True, True])).tolist() == [False, False, True, False, False]
    lo = int(sites.offset[len(sites.offset) // 3]) - 200
    ref = bases[lo:lo + 900].astype(np.int64)
    orders = set()
    for _ in range(12):
        before = ref.copy()
        a, b, n = d.write(ref, lo, 1, rng)                                  # S4: panel row 4, haplotypes 8 and 9
        assert np.array_equal(ref, before)
        want = []
        for hap in (8, 9):
            w = ref.copy()
            for o, car in truth.items():
                if lo <= o < lo + 900 and car[hap] and o in set(sites.offset.tolist()):
                    w[o - lo] = sites.alt[int(np.searchsorted(sites.offset, o))]
            want.append(w)
        order = 0 if np.array_equal(a, want[0]) else 1
        orders.add(order)
        assert np.array_equal(a, want[order]) and np.array_equal(b, want[1 - order])
        assert n == int((a != ref).sum() + (b != ref).sum()) > 0
    assert orders == {0, 1}                                                 # either haplotype may be the one asked
    with pytest.raises(ValueError, match="names 2 samples"):
        DN.DonorDraw(sites, panel[:2], ids, rows)
    with pytest.raises(ValueError, match="sample_1000g and split"):
        DN.train_part(split_table(tmp_path / "bad.tsv", {}))


LOG: list = []


class FloatStub(XT.StubWithHeads):
    """The stand-in model with heads, reading the [B, 6, L] input a donor window makes as well as integer codes."""

    def forward(self, seq, segments=None, context=None):
        if self.training:
            LOG.append(("input", seq.detach().cpu().clone()))
        return super().forward(G.hard_codes(seq) if seq.is_floating_point() else seq, segments, context)


def binned_store(tmp_path, monkeypatch, store, people):
    """The dense test store as a pre-binned one whose samples.json says whose experiment each channel is."""
    spec = importlib.util.spec_from_file_location(
        "bin_track_store", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "bin_track_store.py")
    bt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bt)
    binned = tmp_path / "binned"
    with monkeypatch.context() as mp:                  # the harness records reads; building the store writes
        mp.setattr(np, "memmap", MGT.REAL_MEMMAP)
        bt.main(store, binned, bin=128, part=0, parts=1, block_cells=2048)
    ids = json.loads((binned / "binned.json").read_text())["ids"]
    (binned / "samples.json").write_text(json.dumps(dict(
        channels=[dict(id=i, biosample_term=p) for i, p in zip(ids, people)])))
    return binned


@pytest.mark.parametrize("split_only", [False, True])
def test_donor_windows_train_through_genome_train(genomes, tmp_path, monkeypatch, split_only):
    """--donor-draw at share 1: every primary training window outside the contig the panel leaves out is a donor
    window. Its donor is of the split's training part, the model reads the two haplotypes as one input, the head
    trains the donor's channel alone, and the windows are those a run without the option draws. With an NTv3 head
    (its split) and without one (--xhead-split, reverse complements on)."""
    from kron_dna import cli
    import kron_dna.xheads as XH
    root, parent, store, child = XT.setup(genomes, tmp_path, monkeypatch)
    monkeypatch.setattr(G, "KronGenome", FloatStub)
    binned = binned_store(tmp_path, monkeypatch, store, ["S1", "S3", "liver"])
    haps, contigs, bases, truth = hap_store(tmp_path, monkeypatch, genomes["hgt"], "hgt", leave_out="chr2")
    split = split_table(tmp_path / "split.tsv", {"S1": "train", "S3": "validation"})
    args = [a if a != f"dnase:{store}" else f"dnase:{binned}" for a in child]
    if split_only:
        plain = MGT.SMALL + ["--eval-every", "1", "--lr", str(XT.LR)]
        res, _ = run(cli, monkeypatch, root, tmp_path / "plain-parent", plain + ["--curriculum", "1024:4"])
        assert res.exit_code == 0, res.output + repr(res.exception)
        args = plain + ["--curriculum", f"1024:{XT.STEPS}", "--init", str(tmp_path / "plain-parent" / "checkpoint.pt"),
                        "--start-step", "4", "--xhead", f"dnase:{binned}", "--rc", "--xhead-split",
                        str(root / "hg_ntv3" / "split.u8")] + XT.STAGE

    real_loss, real_write = XH.head_loss, DN.DonorDraw.write

    def spy_loss(pred, want, ok, consts, kind="tracks", bin=1, cmask=None, keep=None):
        LOG.append(("cmask", cmask.detach().cpu().clone(), ok.sum(1).detach().cpu().clone()))
        return real_loss(pred, want, ok, consts, kind, bin, cmask, keep=keep)

    def spy_write(self, codes, at, donor, rng):
        a, b, n = real_write(self, codes, at, donor, rng)
        LOG.append(("write", at, self.names[donor], int((a != b).sum()), int((a != codes).sum() + (b != codes).sum())))
        return a, b, n

    monkeypatch.setattr(XH, "head_loss", spy_loss)
    monkeypatch.setattr(DN.DonorDraw, "write", spy_write)

    LOG.clear()
    res, _ = run(cli, monkeypatch, root, tmp_path / "without", args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    base_inputs = [e[1] for e in LOG if e[0] == "input"]
    assert base_inputs and not any(x.is_floating_point() for x in base_inputs)
    assert not (tmp_path / "without" / "donors.csv").exists()

    LOG.clear()
    out = tmp_path / "with"
    res, _ = run(cli, monkeypatch, root, out, args + ["--donor-draw", f"dnase:{haps}:1.0", "--donor-split", str(split)])
    text = MGT.flat(res.output + ((out / "train.log").read_text() if (out / "train.log").exists() else ""))
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "--donor-draw: 1 of the primary genome's training windows are shown as both haplotypes of one of 1 people" in text
    assert "1 people with a channel are outside the split's training part and never drawn" in text
    assert "donor windows:" in text and "as both haplotypes" in text
    writes = [e for e in LOG if e[0] == "write"]
    chr2 = contigs.filter(pl.col("chrom") == "chr2").row(0, named=True)
    assert len(writes) > 4 and {w[2] for w in writes} == {"S1"}                       # never S3, the validation donor
    assert not any(chr2["offset"] <= w[1] < chr2["offset"] + chr2["end"] - chr2["start"] for w in writes)
    assert sum(w[3] for w in writes) > 0 and sum(w[4] for w in writes) > sum(w[3] for w in writes)

    inputs = [e[1] for e in LOG if e[0] == "input"]
    assert len(inputs) == len(base_inputs)                                           # the same forward passes
    frac = differ = plain_rows = donor_rows = 0
    for got, was in zip(inputs, base_inputs):
        assert got.shape[0] == was.shape[0] and got.shape[-1] == was.shape[-1]
        hard = G.hard_codes(got)
        for r in range(was.shape[0]):
            half = int((got[r] == 0.5).any(0).sum()) if got.is_floating_point() else 0
            moved = int((hard[r] != was[r]).sum())
            if half == 0 and moved == 0:
                plain_rows += 1                       # a window that is no donor window is what it was, mask and all
            else:
                donor_rows += 1
                if got.is_floating_point():
                    assert torch.allclose(got[r].sum(0), torch.ones(got.shape[-1]))
                    assert int(((got[r] > 0) & (got[r] < 1) & (got[r] != 0.5)).sum()) == 0
            frac, differ = frac + half, differ + moved
    het, changed = sum(w[3] for w in writes), sum(w[4] for w in writes)
    assert donor_rows > 0 and plain_rows > 0 and donor_rows <= len(writes)
    assert 0.5 * het <= frac <= het                   # the heterozygous positions, less the masked ones; a second
    assert differ <= changed                          # haplotype not turned with the row would differ everywhere

    masks = [e for e in LOG if e[0] == "cmask" and e[1].shape[-1] == 3]
    seen = {tuple(m.tolist()) for e in masks for m, n in zip(e[1], e[2]) if int(n) > 0}
    assert (True, False, False) in seen and seen <= {(True, False, False), (True, True, True)}
    d = pl.read_csv(out / "donors.csv")
    assert d.height >= 1 and d["donor_windows"][-1] == len(writes) and d["people_drawn"][-1] == 1
    assert d["heterozygous_positions"][-1] == het and d["bases_changed"][-1] == changed
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    rec = ck["run_record"]["donor_draw"]
    assert rec["head"] == "dnase" and rec["input"] == "diploid" and rec["donors"] == 1 and rec["share"] == 1.0
    assert rec["people_kept_out_by_the_split"] == 1 and rec["channels_without_a_person"] == 1


def test_a_donor_draw_that_cannot_work_is_refused(genomes, tmp_path, monkeypatch):
    from kron_dna import cli
    root, parent, store, child = XT.setup(genomes, tmp_path, monkeypatch)
    binned = binned_store(tmp_path, monkeypatch, store, ["S1", "S3", "liver"])
    haps, _, _, _ = hap_store(tmp_path, monkeypatch, genomes["hgt"], "hgt")
    args = [a if a != f"dnase:{store}" else f"dnase:{binned}" for a in child]
    none = split_table(tmp_path / "none.tsv", {"S1": "test", "S3": "validation"})
    (tmp_path / "bare").mkdir()
    for k, (bad, words) in enumerate([
            (child + ["--donor-draw", f"dnase:{haps}:0.5"], "pre-binned store"),            # the dense store
            (args + ["--donor-draw", f"nohead:{haps}:0.5"], "not a head of --xhead"),
            (args + ["--donor-draw", f"dnase:{haps}:1.5"], "SHARE lies in (0, 1]"),
            (args + ["--donor-draw", f"dnase:{haps}"], "three parts"),
            (args + ["--donor-draw", f"dnase:{haps}:0.5", "--donor-split", str(none)], "no channel of dnase"),
            (args + ["--donor-split", str(none)], "--donor-split needs --donor-draw")]):
        res, _ = run(cli, monkeypatch, root, tmp_path / f"bad{k}", bad)
        assert res.exit_code != 0 and words in MGT.flat(res.output + repr(res.exception)), MGT.flat(res.output)[-500:]
    (binned / "samples.json").unlink()
    res, _ = run(cli, monkeypatch, root, tmp_path / "bad-table", args + ["--donor-draw", f"dnase:{haps}:0.5"])
    assert res.exit_code != 0 and "no samples.json" in MGT.flat(res.output + repr(res.exception))
