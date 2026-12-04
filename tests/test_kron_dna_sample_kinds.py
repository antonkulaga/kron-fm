"""sample_kinds.py: the kind of sample behind a channel, from ENCODE's record of its experiment."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from typer.testing import CliRunner

spec = importlib.util.spec_from_file_location(
    "sample_kinds", Path(__file__).parents[1] / "scripts" / "kron_dna" / "sample_kinds.py")
sk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sk)


def test_a_cell_line_is_cancer_only_when_the_ontology_says_so():
    assert sk.kind_of("tissue", ["hepatocyte"]) == "tissue"
    assert sk.kind_of("primary cell", ["leukocyte"]) == "primary cell"
    assert sk.kind_of("in vitro differentiated cells", []) == "differentiated"
    assert sk.kind_of("cell line", ["cancer cell", "leukocyte"]) == "cancer line"          # K562
    assert sk.kind_of("cell line", ["lymphoblast"]) == "cell line"                          # GM12878
    assert sk.kind_of("cell line", ["stem cell", "embryonic cell"]) == "stem cell"          # H1
    assert sk.kind_of("cell line", None) == "cell line"
    assert sk.kind_of("whole organisms", []) == "unknown" and sk.kind_of(None, None) == "unknown"


def test_annotate_writes_a_side_file_and_leaves_the_record(tmp_path):
    exps = tmp_path / "e.json"
    exps.write_text(json.dumps({"@graph": [
        dict(accession="ENCSR000AAA", biosample_ontology=dict(classification="tissue", cell_slims=[])),
        dict(accession="ENCSR000BBB", biosample_ontology=dict(classification="cell line", cell_slims=["cancer cell"]))]}))
    st = tmp_path / "g" / "store"
    st.mkdir(parents=True)
    rec = json.dumps(dict(tracks=[dict(id="a", experiment="ENCSR000AAA"), dict(id="b", experiment="ENCSR000BBBmulti"),
                                  dict(id="c", experiment="other")]))
    (st / "binned.json").write_text(rec)
    res = CliRunner().invoke(sk.app, ["annotate", str(exps), str(st), str(tmp_path / "missing")])
    assert res.exit_code == 0, res.output
    assert json.loads((st / "sample-kinds.json").read_text()) == {"a": "tissue", "b": "cancer line", "c": "unknown"}
    assert (st / "binned.json").read_text() == rec and "skipped" in res.output


def test_scores_are_grouped_by_kind(tmp_path):
    nan = float("nan")
    got = sk.by_kind([0.5, 0.7, nan, 0.2, 0.9], ["a", "b", "c", "d"], dict(a="tissue", b="tissue", c="tissue", d="cancer line"))
    assert got == {"tissue": (2, 0.6), "cancer line": (1, 0.2)}       # the NaN and the fifth score (no id) are left out
    store = tmp_path / "s"
    store.mkdir()
    (store / "sample-kinds.json").write_text(json.dumps(dict(a="tissue", b="cancer line")))
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_record.json").write_text(json.dumps(dict(xheads=dict(stores=dict(
        h=dict(path=str(store), ids=["a", "b"]), bare=dict(path=str(tmp_path / "none"), ids=["x"]))))))
    head = "step,head,phase,stage_step,updates,lr,lr_inherited,train_loss,heldout_metric,heldout_mean,heldout_n,heldout_per_channel\n"
    line = "{},{},joint,0,0,0,0,0,Pearson,0,1,{}\n"
    (run / "xheads.csv").write_text(head + line.format(1, "h", "0.0 0.0 0.3") + line.format(2, "h", "0.4 nan 0.3")
                                    + line.format(3, "h", "0.6 0.2 0.3") + line.format(3, "bare", "0.1"))
    res = CliRunner().invoke(sk.app, ["scores", str(run), "--last", "2", "--out", str(tmp_path / "t.tsv")])
    assert res.exit_code == 0, res.output
    rows = [r.split("\t") for r in (tmp_path / "t.tsv").read_text().splitlines()[1:]]
    assert rows == [["h", "Pearson", "3", "cancer line", "1", "0.2000"], ["h", "Pearson", "3", "tissue", "1", "0.5000"]]
