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
