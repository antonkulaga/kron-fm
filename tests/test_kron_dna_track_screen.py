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


def test_foreign_dna_fails_a_run_only_when_it_lands_on_the_genome():
    rows = [dict(run="clean", mark="H3K27ac", placed="0.98", far="0.004"),
            dict(run="mixed", mark="H3K4me3", placed="0.67", far="0.007"),     # foreign reads, none of them placed
            dict(run="lands", mark="H3K4me3", placed="0.95", far="0.12"),      # foreign reads on conserved sequence
            dict(run="blind", mark="H3K27ac", placed="0.33"),                  # mismatches not measured
            dict(run="thin", mark="input", placed="0.85", far="0.01")]
    got = ts.check_runs(rows)
    assert status(got) == {"run:clean": "pass", "run:mixed": "warn", "run:lands": "fail", "run:blind": "fail",
                           "run:thin": "warn"}
    assert "do not place" in got[1]["note"] and "foreign reads land" in got[2]["note"]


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
    for m, run in (("H3K4me3", "R1"), ("input", "R2")):          # the reads, their list, and chip.sh's record
        d = work / "fastq" / f"t_{m}" / "files"
        d.mkdir(parents=True)
        (d / f"{run}.fastq.gz").write_bytes(b"x" * 10)
        (work / "fastq" / f"t_{m}.select.tsv").write_text(f"experiment\tfile\turl\tpaired_end\nt_{m}\t{run}.fastq\tu\t\n")
        (work / "aligned" / f"t_{m}" / "all.bam.done").write_text(ts.reads_signature([d / f"{run}.fastq.gz"]) + "\n")
    (work / "prescreen-t.tsv").write_text("R1\tH3K4me3\t0.97\t0.003\nR2\tinput\t0.99\t0.002\n")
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
    assert res.exit_code == 2 and "FAIL control:H3K4me3" in res.output
    assert "WARN placed:H3K4me3" in res.output          # its runs' placed reads are the genome's own: a warning
    (st / "gene-starts.json").unlink()                                # a check that was never run is a failure
    assert run.invoke(ts.app, args).exit_code == 2
    out = run.invoke(ts.app, ["table", str(tmp_path / "v.json"), str(tmp_path / "b.json")]).output
    assert "\tfail\t" in out and "control:H3K4me3 fail" in out


def test_an_alignment_of_another_run_list_fails(tmp_path):
    """A run dropped from the list after the alignment was made: the store still holds its reads, and says so."""
    st, work, sheet = make_store(tmp_path / "s")
    assert status(ts.check_inputs(work, ["t_H3K4me3", "t_input"])) == {"inputs:t_H3K4me3": "pass", "inputs:t_input": "pass"}
    extra = work / "fastq" / "t_H3K4me3" / "files" / "R9.fastq.gz"
    extra.write_bytes(b"y" * 5)
    sel = work / "fastq" / "t_H3K4me3.select.tsv"
    sel.write_text(sel.read_text() + "t_H3K4me3\tR9.fastq\tu\t\n")                 # the list grew: not what was aligned
    got = ts.check_inputs(work, ["t_H3K4me3", "t_input"])
    assert status(got)["inputs:t_H3K4me3"] == "fail" and "changed" in got[0]["note"]
    (work / "aligned" / "t_input" / "all.bam.done").unlink()
    assert status(ts.check_inputs(work, ["t_input"])) == {"inputs:t_input": "fail"}
    res = CliRunner().invoke(ts.app, ["screen", str(st), str(tmp_path / "v.json"), "--work", str(work), "--tag", "t",
                                      "--samples", str(sheet)])
    assert res.exit_code == 2 and "FAIL inputs:t_H3K4me3" in res.output


def test_a_weak_replicate_is_named_and_an_input_is_not_judged_as_a_mark():
    starts = np.zeros(1000, dtype=bool)
    starts[:50] = True                                                   # 5 % of cells hold a gene start
    rng = np.random.default_rng(0)
    even = rng.integers(0, 1000, 5000)
    at_starts = np.concatenate([rng.integers(0, 50, 2500), rng.integers(0, 1000, 2500)])
    assert 0.8 < ts.start_enrichment_of_reads(even, starts) < 1.2
    assert 9 < ts.start_enrichment_of_reads(at_starts, starts) < 12
    assert ts.start_enrichment_of_reads(np.zeros(0, dtype=np.int64), starts) != ts.start_enrichment_of_reads(np.zeros(0, dtype=np.int64), starts)
    rows = [dict(run="A", mark="H3K4me3", enrichment=12.0), dict(run="B", mark="H3K4me3", enrichment=4.0),
            dict(run="C", mark="H3K27ac", enrichment=5.0), dict(run="D", mark="input", enrichment=1.1),
            dict(run="E", mark="input", enrichment=3.0), dict(run="F", mark="H3K27ac", enrichment=float("nan"))]
    assert status(ts.check_replicates(rows)) == {"replicate:A": "pass", "replicate:B": "warn", "replicate:C": "pass",
                                                 "replicate:D": "pass", "replicate:E": "warn", "replicate:F": "fail"}
    # the rule of the driver's REPLICATE_LEAST: only B is under half of its mark's best; the best run, an input and
    # a run without a value are never named, and a run left out no longer warns
    assert ts.weak_replicates(rows) == ["B"] and ts.weak_replicates(rows, 0.3) == []
    assert ts.weak_replicates([dict(run="A", mark="H3K4me3", enrichment=0.0)]) == []
    got = ts.check_replicates(rows, left_out=["B"])
    assert status(got)["replicate:B"] == "pass" and "left out" in got[1]["note"]


def test_weak_replicates_are_written_for_the_driver_and_read_by_the_verdict(tmp_path):
    st, work, sheet = make_store(tmp_path / "s")
    (work / "run-starts-t.tsv").write_text("R1\tH3K4me3\t0.97\t900\t12.000\nR7\tH3K4me3\t0.96\t900\t4.000\n"
                                           "R2\tinput\t0.99\t900\t1.100\n")
    args = ["screen", str(st), str(tmp_path / "v.json"), "--work", str(work), "--tag", "t", "--samples", str(sheet)]
    CliRunner().invoke(ts.app, args)
    assert status(json.loads((tmp_path / "v.json").read_text())["checks"])["replicate:R7"] == "warn"
    res = CliRunner().invoke(ts.app, ["weak-replicates", str(work / "run-starts-t.tsv"),
                                      str(work / "replicates-left-out-t.tsv")])
    assert res.exit_code == 0 and "left out: R7" in res.output
    assert (work / "replicates-left-out-t.tsv").read_text() == "R7\tH3K4me3\n"
    CliRunner().invoke(ts.app, args)
    assert status(json.loads((tmp_path / "v.json").read_text())["checks"])["replicate:R7"] == "pass"


def test_a_pool_low_on_foreign_dna_only_warns_when_its_runs_are_the_genomes_own():
    placed = ts.check_placed({"H3K27ac": LOG.format(rate="57.00"), "H3K4me3": LOG.format(rate="60.00")})
    rows = [dict(run="a", mark="H3K27ac", placed="0.33", far="0.001"), dict(run="b", mark="H3K27ac", placed="0.95", far="0.002"),
            dict(run="c", mark="H3K4me3", placed="0.60", far="0.20")]
    assert status(ts.own_reads_excuse(placed, rows)) == {"placed:H3K27ac": "warn", "placed:H3K4me3": "fail"}
    assert status(ts.own_reads_excuse(placed, [dict(run="a", mark="H3K27ac", placed="0.33")]))["placed:H3K27ac"] == "fail"
