"""track_screen.py: every quality check of a new track store as a function, and one verdict."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

spec = importlib.util.spec_from_file_location(
    "track_screen", Path(__file__).parents[1] / "scripts" / "kron_dna" / "reads_t2t" / "track_screen.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)

LOG = "100 reads; of these:\n  5 (5.00%) aligned 0 times\n{rate}% overall alignment rate\n"


def status(checks):
    return {c["check"]: c["status"] for c in checks}


def test_placed_reads_the_aligners_last_line_and_a_log_without_one_fails():
    assert abs(ts.placed_share(LOG.format(rate="98.77")) - 0.9877) < 1e-9
    s = status(ts.check_placed({"H3K27ac": LOG.format(rate="57.00"), "H3K4me3": LOG.format(rate="86.10"),
                                "input": LOG.format(rate="99.30"), "cut": "100 reads; of these:\n"}))
    assert s == {"placed:H3K27ac": "fail", "placed:H3K4me3": "warn", "placed:input": "pass", "placed:cut": "fail"}


def test_a_foreign_library_is_named_by_the_prescreen_though_the_pool_looks_fair():
    rows = [dict(run="R1", mark="H3K27ac", placed="0.98"), dict(run="R2", mark="H3K27ac", placed="0.12"),
            dict(run="R3", mark="input", placed="0.85")]
    assert status(ts.check_runs(rows)) == {"run:R1": "pass", "run:R2": "fail", "run:R3": "warn"}


def test_source_scale_and_control_bars():
    assert status(ts.check_source([dict(id="a", pearson=0.9999), dict(id="b", pearson=0.97)])) == {
        "source:a": "pass", "source:b": "fail"}
    assert status(ts.check_scale([dict(id="a", log1p_scale=3.5), dict(id="b", log1p_scale=math.log(2))])) == {
        "scale:a": "pass", "scale:b": "fail"}
    assert status(ts.check_control({"a": -0.11, "b": -0.26, "c": 0.31, "d": -0.55})) == {
        "control:a": "pass", "control:b": "warn", "control:c": "fail", "control:d": "fail"}


def test_gene_starts_and_peaks_warn_only_a_promoter_mark():
    g = status(ts.check_gene_starts({"H3K4me3": 15.7, "H3K4me3multi": 3.5, "H3K27ac": 4.1, "X": 1.2}, ["H3K4me3"]))
    assert g == {"gene_starts:H3K4me3": "pass", "gene_starts:H3K4me3multi": "warn", "gene_starts:H3K27ac": "pass",
                 "gene_starts:X": "fail"}
    rng = np.random.default_rng(0)
    flat = rng.random(100_000) + 1.0
    peaked = flat.copy()
    peaked[:1000] += 60.0
    assert ts.top_share(flat) < 1.5 and ts.top_share(peaked) > 25
    assert ts.top_share(np.zeros(10)) != ts.top_share(np.zeros(10))                    # NaN: a flat zero track
    s = status(ts.check_signal_to_noise({"H3K4me3": 8.0, "H3K27ac": 8.0, "H3K4me3multi": 30.0}, ["H3K4me3"]))
    assert s == {"signal_to_noise:H3K4me3": "warn", "signal_to_noise:H3K27ac": "pass", "signal_to_noise:H3K4me3multi": "pass"}


def test_a_condition_must_be_declared_and_no_sheet_is_a_warning():
    sheet = ts.read_samples("sample\tkind\thealth\ttreatment\n"
                            "liver1\ttissue\thealthy\tnone\n"
                            "K562\tcancer line\tleukaemia\tnone\n"
                            "hep\tprimary cell\thealthy\tdexamethasone\n"
                            "odd\tblob\t\t\n"
                            "old\ttissue\t\t\n")
    s = status(ts.check_samples(sheet, []))
    assert s == {"samples:liver1": "pass", "samples:K562": "fail", "samples:hep": "fail", "samples:odd": "fail",
                 "samples:old": "warn"}
    s = status(ts.check_samples(sheet, ["cancer line", "leukaemia", "dexamethasone"]))
    assert s["samples:K562"] == "pass" and s["samples:hep"] == "pass" and s["samples:odd"] == "fail"
    assert status(ts.check_samples(None, [])) == {"samples": "warn"}
    assert ts.verdict(ts.check_samples(sheet, [])) == "fail" and ts.verdict([]) == "pass"


def make_store(tmp_path, control=-0.1, gene=12.0, log_rate="98.00"):
    st = tmp_path / "g" / "store"
    st.mkdir(parents=True)
    ids = ["H3K4me3", "H3K4me3multi"]
    rng = np.random.default_rng(0)
    x = rng.random((5000, 2)) + 0.5
    x[:50] += 80.0
    np.log1p(x).astype(np.float16).tofile(st / "log1p.f16")
    (st / "binned.json").write_text(json.dumps(dict(ids=ids, tracks=[dict(id=i, log1p_scale=4.0) for i in ids])))
    (st / "source-check.json").write_text(json.dumps([dict(id=i, pearson=0.99999) for i in ids]))
    (st / "gene-starts.json").write_text(json.dumps(dict(channels=[dict(channel=i, ratio=gene) for i in ids])))
    for i in ids:
        (st / f"control-check-{i}.json").write_text(json.dumps(dict(channels=[dict(channel=i, control_pearson=control)])))
    work = tmp_path / "work"
    for m in ("H3K4me3", "input"):
        (work / "aligned" / f"t_{m}").mkdir(parents=True)
        (work / "aligned" / f"t_{m}" / "bowtie2.log").write_text(LOG.format(rate=log_rate))
    (work / "prescreen-t.tsv").write_text("R1\tH3K4me3\t0.97\nR2\tinput\t0.99\n")
    sheet = tmp_path / "samples.tsv"
    sheet.write_text("sample\tkind\thealth\ttreatment\nliver1\ttissue\thealthy\tnone\n")
    return st, work, sheet


def test_screen_gives_one_verdict_and_stops_on_a_failure(tmp_path):
    st, work, sheet = make_store(tmp_path / "ok")
    run = CliRunner()
    args = ["screen", str(st), str(tmp_path / "v.json"), "--work", str(work), "--tag", "t", "--samples", str(sheet)]
    res = run.invoke(ts.app, args)
    assert res.exit_code == 0, res.output
    rec = json.loads((tmp_path / "v.json").read_text())
    assert rec["verdict"] == "warn"                                   # only the two checks not built yet
    assert {c["check"] for c in rec["checks"] if c["status"] == "warn"} == {"replicates", "mark_identity"}
    assert rec["counts"]["fail"] == 0 and "placed:H3K4me3" in status(rec["checks"])
    bad, work2, sheet2 = make_store(tmp_path / "bad", control=-0.45, log_rate="57.00")
    res = run.invoke(ts.app, ["screen", str(bad), str(tmp_path / "b.json"), "--work", str(work2), "--tag", "t",
                              "--samples", str(sheet2)])
    assert res.exit_code == 2 and "FAIL control:H3K4me3" in res.output and "FAIL placed:H3K4me3" in res.output
    (st / "gene-starts.json").unlink()                                # a check that was never run is a failure
    assert run.invoke(ts.app, args).exit_code == 2
    out = run.invoke(ts.app, ["table", str(tmp_path / "v.json"), str(tmp_path / "b.json")]).output
    assert "\tfail\t" in out and "control:H3K4me3 fail" in out
