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


def test_control_finds_a_track_that_mirrors_its_control(tmp_path):
    """A plain signal/control ratio over a flat signal is the control upside down; the command says so and stops."""
    import polars as pl
    pyBigWig = pytest.importorskip("pyBigWig")
    rng = np.random.default_rng(0)
    n, lead = 400, 50                                        # chrT's cells, and the cells of a chromosome before it
    cov = np.repeat(rng.poisson(5.0, n).astype(np.float32), 128)
    bw = pyBigWig.open(str(tmp_path / "c.bigWig"), "w")
    bw.addHeader([("chrT", n * 128)])
    bw.addEntries("chrT", 0, values=cov.tolist(), span=1, step=1)
    bw.close()
    ctl = cov.reshape(n, 128).mean(1)
    mirror = np.log1p(6.0 / (ctl + 1))
    clean = rng.random(n)
    x = np.concatenate([np.zeros((lead, 2)), np.stack([mirror, clean], 1)])
    st = write(tmp_path / "s", x, ["a-multi", "b-unique"], ["CTCF", "CTCF"])
    pl.DataFrame(dict(chrom=["chrA", "chrT"], start=[0, 0], end=[lead * 128, n * 128 + 7],
                      offset=[0, lead * 128])).write_parquet(tmp_path / "contigs.parquet")
    assert cc.chrom_cells(pl.read_parquet(tmp_path / "contigs.parquet"), "chrT", 128) == [(lead, n, 0)]
    # a chromosome in two pieces around a gap, the second off the grid: whole cells only, by their own positions
    gap = pl.DataFrame(dict(chrom=["g", "g"], start=[1000, 5000], end=[1000 + 300, 5000 + 400], offset=[0, 300]))
    assert cc.chrom_cells(gap, "g", 128) == [(0, 2, 1000), (3, 2, 5000 + 384 - 300)]
    args = ["control", str(st), str(tmp_path / "c.bigWig"), str(tmp_path / "o.json"), "--chrom", "chrT",
            "--contigs", str(tmp_path / "contigs.parquet")]
    run = CliRunner()
    res = run.invoke(cc.app, args)
    assert res.exit_code == 0, res.output                    # no bar given: the numbers are the result
    got = {r["channel"]: r["control_pearson"] for r in json.loads((tmp_path / "o.json").read_text())["channels"]}
    assert got["a-multi"] < -0.9 and abs(got["b-unique"]) < 0.2
    res = run.invoke(cc.app, args + ["--most", "0.3"])
    assert res.exit_code == 2 and "a-multi" in res.output and "FAILS" in res.output
    res = run.invoke(cc.app, args + ["--most", "0.3", "--channel", "b-unique"])
    assert res.exit_code == 0 and "a-multi" not in res.output, res.output
    assert run.invoke(cc.app, args + ["--channel", "b"]).exit_code != 0        # an exact id, not a part of one


def test_a_track_higher_at_gene_starts_is_told_from_one_that_is_not():
    rng = np.random.default_rng(0)
    starts = np.zeros(10_000, dtype=bool)
    starts[rng.choice(10_000, 100, replace=False)] = True
    flat = rng.random(10_000) + 0.5
    marked = flat + 9.0 * starts
    r, n = cc.start_enrichment(marked, starts)
    assert n == 100 and 8 < r < 11
    assert 0.8 < cc.start_enrichment(flat, starts)[0] < 1.2
    assert cc.start_enrichment(flat, np.zeros(10_000, dtype=bool))[0] != cc.start_enrichment(flat, np.zeros(10_000, dtype=bool))[0]   # nan


def test_gene_start_order_catches_two_marks_swapped(tmp_path):
    """genes --above A>B on a store: the promoter-like channel must stand higher at gene starts than the other."""
    from kron_dna import xheads as XH
    n_cells = 400
    rng = np.random.default_rng(1)
    starts = np.zeros(n_cells, dtype=bool)
    starts[rng.choice(n_cells, 40, replace=False)] = True
    flat = rng.random(n_cells) + 0.5
    st = write(tmp_path / "s", np.log1p(np.stack([flat + 20 * starts, flat + 4 * starts], 1)), ["P", "E"], ["P", "E"])

    class Labels:                                             # a label store with a gene start in the marked cells
        ids = ["tss_plus", "tss_minus"]
        dense = np.zeros(n_cells * 128, dtype=np.uint8)

        def window(self, at, take, width):
            w = np.zeros((width, 2), dtype=np.uint8)
            w[np.flatnonzero(starts) * 128 + 5, 0] = 1
            return w
    real = XH.open_store
    try:
        XH.open_store = lambda p: Labels()
        run = CliRunner()
        ok = run.invoke(cc.app, ["genes", str(st), str(tmp_path / "labels"), str(tmp_path / "g.json"), "--least", "2", "--above", "P>E"])
        assert ok.exit_code == 0, ok.output
        swapped = run.invoke(cc.app, ["genes", str(st), str(tmp_path / "labels"), str(tmp_path / "g2.json"), "--above", "E>P"])
        assert swapped.exit_code == 2 and "is not above" in swapped.output
        got = json.loads((tmp_path / "g.json").read_text())
        assert got["order"] == [dict(higher="P", lower="E", holds=True)]
    finally:
        XH.open_store = real
