"""run_corpus.py: a run's launches in order, genomes counted by role, stores named by their build, no machine path."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "run_corpus", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "run_corpus.py")
RC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RC)


def record(step, genomes, rna, loss="mse", init=None):
    return dict(started_at_step=step, written=f"2026-12-0{step // 10000 + 1}T10:00:00+0100", source=dict(commit="abcdef1234"),
                genomes=[dict(name="hg38", role="primary")] + [dict(name=f"g{k}", role="genome") for k in range(genomes)],
                options=dict(ntv3_loss=loss, ntv3_target="log1p", ntv3_weight=1.0, ntv3_dir="/private/place/hg38/ntv3",
                             genome_file="/private/place/genomes-826.tsv"),
                init_from=dict(path=f"/private/runs/{init}/checkpoint.pt", step=step) if init else None,
                xheads=dict(stores=dict(rna=dict(path=f"/private/place/tracks/hg38/{rna}", ids=["a", "b"], species={"mm39": {}}),
                                        splice=dict(path="/private/place/tracks/hg38/splice-sites-v1", ids=list("abcd")))))


def test_launches_come_in_order_with_roles_builds_and_no_private_path(tmp_path):
    run = tmp_path / "RUN"
    run.mkdir()
    (run / "run_record.step10000.json").write_text(json.dumps(record(10000, 5, "rnaseq-v1-bin128", "poisson")))
    (run / "run_record.json").write_text(json.dumps(record(20000, 9, "rnaseq-v3-bin32", init="OTHER")))
    RC.main([str(tmp_path / "o.json"), str(tmp_path / "o.md"), f"full={run}"])
    r = json.loads((tmp_path / "o.json").read_text())["full"]
    assert [x["start_step"] for x in r] == [10000, 20000] and [x["genomes"] for x in r] == [6, 10]
    assert r[1]["genomes_by_role"] == {"primary": 1, "genome": 9} and r[1]["commit"] == "abcdef1"
    assert r[0]["track_head"] == dict(loss="poisson", target="log1p", weight=1.0, assays=None, store="ntv3")
    assert r[1]["heads"]["rna"] == dict(store="rnaseq-v3-bin32", channels=2, further_genomes=1)
    assert r[1]["init_from"] == dict(run="OTHER", step=20000) and r[0]["init_from"] is None
    text = (tmp_path / "o.json").read_text() + (tmp_path / "o.md").read_text()
    assert "/private" not in text and str(tmp_path) not in text
    md = (tmp_path / "o.md").read_text().splitlines()
    assert "rna: rnaseq-v3-bin32" in md[3] and "splice" not in md[3]       # only the store that changed at the restart


def test_a_record_without_the_fields_gives_nulls_not_guesses(tmp_path):
    got = RC.launch({})
    assert got["genomes"] == 0 and got["commit"] is None and got["track_head"]["loss"] is None and got["heads"] == {}
