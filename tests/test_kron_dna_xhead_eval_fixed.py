"""genome-train --xhead-eval-fixed: beside the held-out windows drawn anew at each evaluation, the heads are scored on
the same windows at every evaluation, read unmasked, to xheads_fixed.csv. xheads.csv, the training draws and the
moving evaluation windows are those of a run without the option."""
from __future__ import annotations

import polars as pl
import torch

from kron_dna import cli
from kron_dna import genome as G
import test_kron_dna_multigenome as MGT
import test_kron_dna_xheads_cli as XC
from test_kron_dna_multigenome import genomes, run  # noqa: F401  (genomes is a fixture)

PASSES: list = []          # every forward pass of the stand-in model: (training, the input)


class Recording(XC.StubWithHeads):
    def forward(self, seq, segments=None, context=None):
        PASSES.append((self.training, seq.detach().cpu().clone()))
        return super().forward(seq, segments, context)


def evaluations(passes):
    """The evaluation passes, grouped: one list of inputs per evaluation (a training pass lies between two)."""
    groups, now = [], []
    for training, seq in passes:
        if training:
            if now:
                groups.append(now)
            now = []
        else:
            now.append(seq)
    return groups + ([now] if now else [])


def both_runs(genomes, tmp_path, monkeypatch, n=3):
    root, _, _, child = XC.setup(genomes, tmp_path, monkeypatch)
    monkeypatch.setattr(G, "KronGenome", Recording)
    PASSES.clear()
    res0, _ = run(cli, monkeypatch, root, tmp_path / "moving", child)
    assert res0.exit_code == 0, res0.output + repr(res0.exception)
    moving = list(PASSES)
    PASSES.clear()
    res1, _ = run(cli, monkeypatch, root, tmp_path / "fixed", child + ["--xhead-eval-fixed", str(n)])
    assert res1.exit_code == 0, res1.output + repr(res1.exception)
    return moving, list(PASSES), res1


def test_the_same_windows_at_every_evaluation_and_nothing_else_moves(genomes, tmp_path, monkeypatch):
    moving, fixed, res = both_runs(genomes, tmp_path, monkeypatch)
    # training reads what it read without the option: the fixed windows come from a stream of their own
    tr0, tr1 = [s for t, s in moving if t], [s for t, s in fixed if t]
    assert len(tr0) == len(tr1) and all(torch.equal(a, b) for a, b in zip(tr0, tr1))
    ev0, ev1 = evaluations(moving), evaluations(fixed)
    assert len(ev0) == len(ev1) == XC.STEPS - 4                    # --eval-every 1 from step 5
    for a, b in zip(ev0, ev1):                                     # each evaluation: its moving windows, then 3 more
        assert len(b) == len(a) + 3 and all(torch.equal(x, y) for x, y in zip(a, b))
    last = [e[-3:] for e in ev1]
    assert all(torch.equal(x, y) for e in last[1:] for x, y in zip(last[0], e))    # the same three, every time
    assert all(bool((x < 5).all()) for x in last[0])               # read unmasked: bases and N only, no MASK
    assert not all(torch.equal(x, y) for x, y in zip(ev1[0][:3], ev1[1][:3]))      # the moving ones do move
    # the moving reading and the run's own numbers are untouched
    assert (tmp_path / "fixed" / "xheads.csv").read_bytes() == (tmp_path / "moving" / "xheads.csv").read_bytes()
    assert not (tmp_path / "moving" / "xheads_fixed.csv").exists()
    for name in ("checkpoint.pt",):
        a, b = (torch.load(tmp_path / d / name, map_location="cpu", weights_only=False)["model"]
                for d in ("moving", "fixed"))
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_the_file_has_one_row_per_head_and_evaluation_on_the_same_bins(genomes, tmp_path, monkeypatch):
    _, _, res = both_runs(genomes, tmp_path, monkeypatch, n=4)
    text = MGT.flat(res.output)
    assert "--xhead dnase on the 4 fixed windows: Pearson (log1p, 128 bp) mean" in text
    f = pl.read_csv(tmp_path / "fixed" / "xheads_fixed.csv")
    assert f.columns == ["step", "head", "windows", "cell_bp", "heldout_metric", "heldout_mean", "heldout_n",
                         "heldout_per_channel"]
    d = f.filter(pl.col("head") == "dnase").sort("step")
    assert d["step"].to_list() == list(range(5, XC.STEPS + 1)) and set(d["windows"].to_list()) == {4}
    assert set(d["heldout_metric"].to_list()) == {"Pearson"} and set(d["cell_bp"].to_list()) == {128}
    assert d["heldout_n"].n_unique() == 1 and d["heldout_n"][0] > 0          # the same held-out bins each time
    assert d["heldout_mean"].n_unique() > 1                                  # and a number that follows the head
    assert set(f["head"].to_list()) == {"dnase", "splice"}


def test_a_resumed_run_reads_the_windows_of_the_run_it_continues(genomes, tmp_path, monkeypatch):
    root, _, _, child = XC.setup(genomes, tmp_path, monkeypatch)
    monkeypatch.setattr(G, "KronGenome", Recording)
    args = child + ["--xhead-eval-fixed", "2"]
    cut = [a if a != f"1024:{XC.STEPS}" else "1024:10" for a in args]
    PASSES.clear()
    res, _ = run(cli, monkeypatch, root, tmp_path / "whole", args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    whole = [e[-2:] for e in evaluations(PASSES)]
    PASSES.clear()
    res, _ = run(cli, monkeypatch, root, tmp_path / "part", cut)
    assert res.exit_code == 0, res.output + repr(res.exception)
    part = [e[-2:] for e in evaluations(PASSES)]
    assert part and all(torch.equal(x, y) for e in part for x, y in zip(whole[0], e))


def test_refused_without_a_head_and_below_zero(genomes, tmp_path, monkeypatch):
    MGT.cpu_only(monkeypatch)
    for args in (["--xhead-eval-fixed", "2"], ["--xhead", "splice:2", "--xhead-eval-fixed", "-1"]):
        res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "bad", MGT.SMALL + args)
        assert res.exit_code != 0
        assert "--xhead-eval-fixed must be" in " ".join(res.output.replace("│", " ").split())
