"""genome-train --genome-file-share-schedule: the share of training windows the table's genomes take together follows
STEP:SHARE points (linear between), the table's own shares give the proportions among its genomes, genomes given by
--genome keep theirs, and the share at a step depends on the step alone."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from kron_dna import multigenome as MG
import test_kron_dna_multigenome as MGT
from test_kron_dna_multigenome import genomes  # noqa: F401  (a fixture)


def test_parse_and_interpolate():
    plan = MG.parse_share_schedule("0:0.05,10000:0.05, 30000:0.25")
    assert plan == [(0, 0.05), (10000, 0.05), (30000, 0.25)]
    got = [MG.share_at(plan, s) for s in (0, 5000, 10000, 20000, 29999, 30000, 10 ** 6)]
    assert got == pytest.approx([0.05, 0.05, 0.05, 0.15, 0.24999, 0.25, 0.25])
    assert MG.share_at([(0, 0.1)], 123) == 0.1
    for bad in ("5:0.1", "0:0.1,0:0.2", "0:0.1,20:0.2,10:0.3", "0:1.0", "0:-0.1", "0=0.1", ""):
        with pytest.raises(MG.GenomeSpecError):
            MG.parse_share_schedule(bad)


def test_only_the_tables_genomes_are_scaled_and_keep_their_proportions():
    got = MG.scheduled_shares([0.1, 0.03, 0.01], 1, 0.2)             # one genome by flag, two from the table
    assert got == pytest.approx([0.1, 0.15, 0.05])
    assert MG.scheduled_shares([0.1, 0.03, 0.01], 1, 0.0) == pytest.approx([0.1, 0.0, 0.0])
    cum = np.cumsum(MG.scheduled_shares([0.1, 0.03, 0.01], 1, 0.0))
    assert [MG.pick_genome(u, cum) for u in (0.05, 0.1, 0.5)] == [0, None, None]   # a zero share is never drawn


def test_the_ramp_through_the_cli(genomes, tmp_path, monkeypatch):
    """Ten steps of 200 windows with the table's genomes ramped from 0 to 0.4 of the windows: none at step 0, about
    0.08 over the first five steps and 0.28 over the last five, three windows of gA to one of gB as the table says;
    the option without a table, and a ramp that leaves the primary genome nothing, are refused."""
    root = genomes["root"]
    MGT.cpu_only(monkeypatch)
    from kron_dna import cli
    table = tmp_path / "genomes.tsv"
    table.write_text("genome\tshare\tcontext\theld\ngA\t0.03\t0\ta4\ngB\t0.01\t0\t-\n")
    args = MGT.SMALL + ["--steps", "10", "--eval-every", "100", "--batch-size", "200", "--genome-file", str(table)]
    res, ev = MGT.run(cli, monkeypatch, root, tmp_path / "run", args + ["--genome-file-share-schedule", "0:0,10:0.4"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "--genome-file-share-schedule: the table's 2 genomes" in MGT.flat(res.output)
    steps = [[row[0][1].split("/")[0] for row in rows] for training, _, rows in MGT.rows_by_forward(ev) if training]
    assert len(steps) == 10 and all(len(s) == 200 for s in steps)
    assert not [s for s in steps[0] if s != "hgt"]
    early, late = sum(steps[:5], []), sum(steps[5:], [])
    share = lambda rows: sum(s != "hgt" for s in rows) / len(rows)          # noqa: E731
    assert share(early) == pytest.approx(0.08, abs=0.03) and share(late) == pytest.approx(0.28, abs=0.04)
    every = early + late
    assert every.count("gA") / max(every.count("gB"), 1) == pytest.approx(3.0, rel=0.35)
    ck = torch.load(tmp_path / "run" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["run_record"]["genome_file_share_schedule"] == [[0, 0.0], [10, 0.4]]
    res, _ = MGT.run(cli, monkeypatch, root, tmp_path / "no", MGT.SMALL + ["--steps", "2", "--genome-file-share-schedule",
                                                                         "0:0.1"])
    assert res.exit_code != 0 and "needs the genomes of a --genome-file" in MGT.flat(res.output)
    res, _ = MGT.run(cli, monkeypatch, root, tmp_path / "all", args + ["--genome", "gA2:0.5", "--genome-file-share-schedule",
                                                                     "0:0.1,5:0.6"])
    assert res.exit_code != 0
