"""cross_check.py: realigned channels against independently aligned ones."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

spec = importlib.util.spec_from_file_location(
    "cross_check", Path(__file__).parents[1] / "scripts" / "kron_dna" / "reads_t2t" / "cross_check.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def write(path: Path, x: np.ndarray, ids: list[str], targets: list[str]) -> Path:
    path.mkdir()
    x.astype(np.float16).tofile(path / "log1p.f16")
    (path / "binned.json").write_text(json.dumps(dict(
        ids=ids, genome="g", bin=128, tracks=[dict(assay="ChIP-seq", target=t) for t in targets])))
    return path


def test_a_channel_passes_only_when_it_follows_its_own_mark_most():
    assert cc.verdict(0.4, {"X": 0.1}, 0.2) and not cc.verdict(0.15, {"X": 0.1}, 0.2)
    assert not cc.verdict(0.4, {"X": 0.5}, 0.2) and not cc.verdict(float("nan"), {}, 0.2)
    assert cc.verdict(0.4, {"X": float("nan")}, 0.2)        # no reference channel of the other mark: not held against it


def test_marks_passes_a_true_channel_and_stops_on_one_that_follows_another_mark(tmp_path):
    rng = np.random.default_rng(0)
    a, b = rng.random(5000), rng.random(5000)
    ref = write(tmp_path / "ref", np.stack([a + 0.2 * rng.random(5000), a + 0.2 * rng.random(5000), b], 1),
                ["r1", "r2", "r3"], ["CTCF", "CTCF", "H3K9me3"])
    good = write(tmp_path / "good", np.stack([a + 0.5 * rng.random(5000)], 1), ["c"], ["CTCF"])
    bad = write(tmp_path / "bad", np.stack([b + 0.5 * rng.random(5000)], 1), ["c"], ["CTCF"])
    run = CliRunner()
    res = run.invoke(cc.app, ["marks", str(good), str(ref), str(tmp_path / "g.json"), "--same", "CTCF", "--other", "H3K9me3"])
    assert res.exit_code == 0, res.output
    got = json.loads((tmp_path / "g.json").read_text())["channels"][0]
    assert got["passes"] and got["reference_channels"] == 2 and got["same_pearson"] > 0.7 > got["others"]["H3K9me3"]
    res = run.invoke(cc.app, ["marks", str(bad), str(ref), str(tmp_path / "b.json"), "--same", "CTCF", "--other", "H3K9me3"])
    assert res.exit_code == 2 and "FAILS" in res.output


def test_pair_reads_channel_by_channel(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.random((3000, 2))
    a = write(tmp_path / "a", x, ["p", "q"], ["", ""])
    b = write(tmp_path / "b", np.stack([x[:, 0], rng.random(3000)], 1), ["p", "q"], ["", ""])
    res = CliRunner().invoke(cc.app, ["pair", str(a), str(b), str(tmp_path / "o.json")])
    assert res.exit_code == 0, res.output
    rows = json.loads((tmp_path / "o.json").read_text())["channels"]
    assert rows[0]["pearson"] == pytest.approx(1.0, abs=1e-3) and abs(rows[1]["pearson"]) < 0.1
