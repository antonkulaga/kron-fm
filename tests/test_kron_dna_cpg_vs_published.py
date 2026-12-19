"""cpg_vs_published.py: our per-profile methylation scores paired against another model's published table."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CP = load("cpg_vs_published")


def write_table(path: Path, rows: list[tuple[str, str]], id_col: str = "Cell Type", score_col: str = "rho") -> Path:
    path.write_text("\n".join([f"Source\t{id_col}\t{score_col}"] + [f"x\t{a}\t{b}" for a, b in rows]) + "\n")
    return path


def test_read_table_takes_the_named_columns_and_drops_a_row_without_a_number(tmp_path):
    t = write_table(tmp_path / "t.tsv", [("a", "0.5"), ("b", "NA"), ("c", "0.25")])
    got = CP.read_table(t, "Cell Type", "rho")
    assert got == {"a": 0.5, "c": 0.25}


def test_read_table_refuses_a_missing_column_and_a_repeated_profile(tmp_path):
    t = write_table(tmp_path / "t.tsv", [("a", "0.5")])
    with pytest.raises(ValueError, match="no column"):
        CP.read_table(t, "Cell Type", "spearman")
    with pytest.raises(ValueError, match="no column"):
        CP.read_table(t, "name", "rho")
    t2 = write_table(tmp_path / "t2.tsv", [("a", "0.5"), ("a", "0.6")])
    with pytest.raises(ValueError, match="twice"):
        CP.read_table(t2, "Cell Type", "rho")


def test_pair_keeps_the_report_s_order_and_drops_a_profile_either_side_lacks():
    ids = ["a", "b", "c", "d"]
    ours, theirs, missing = CP.pair(ids, [0.5, None, 0.3, 0.9], {"a": 0.4, "b": 0.8, "c": 0.7})
    assert missing == ["d"]                                  # the table does not name it
    assert ours[0] == 0.5 and theirs[0] == 0.4
    assert not np.isfinite(ours[1]) and not np.isfinite(theirs[1])   # ours is NaN, so neither side counts
    assert ours[2] == 0.3 and theirs[2] == 0.7
    assert not np.isfinite(ours[3]) and not np.isfinite(theirs[3])   # theirs is missing, so neither side counts


def test_compare_is_the_paired_mean_difference_and_counts_each_side_s_wins():
    a = np.array([0.6, 0.4, np.nan, 0.5])
    b = np.array([0.5, 0.5, 0.9, np.nan])
    r = CP.compare(a, b, draws=200, seed=0)
    assert r["profiles"] == 2                                # only the two where both are numbers
    assert r["ours"] == pytest.approx(0.5) and r["theirs"] == pytest.approx(0.5)
    assert r["ours_minus_theirs"] == pytest.approx(0.0)
    assert r["ours_ahead"] == 1 and r["theirs_ahead"] == 1


def test_compare_s_interval_covers_zero_for_noise_and_not_for_a_real_gap():
    rng = np.random.default_rng(0)
    a = rng.normal(0.5, .05, 300)
    same = a + rng.normal(0, .05, 300)
    lo, hi = CP.compare(a, same, draws=400, seed=1)["ci95"]
    assert lo < 0 < hi
    lo, hi = CP.compare(a + .1, same, draws=400, seed=1)["ci95"]
    assert lo > 0


def report_file(path: Path, per: dict) -> Path:
    path.write_text(json.dumps(dict(profile_ids=["a", "b", "c"],
                                    models={k: dict(within_profile_per_profile=v) for k, v in per.items()})))
    return path


def test_main_writes_both_files_and_the_table_s_numbers_agree_with_compare(tmp_path):
    rep = report_file(tmp_path / "report.json", {"T": [0.6, 0.4, 0.5], "P": [0.5, 0.5, 0.5]})
    tab = write_table(tmp_path / "t.tsv", [("a", "0.5"), ("b", "0.5"), ("c", "0.5")])
    oj, om = tmp_path / "o.json", tmp_path / "o.md"
    CP.main(rep, tab, oj, om, model=["T", "P"], id_column="Cell Type", score_column="rho",
            published="theirs", draws=200, seed=0)
    got = json.loads(oj.read_text())
    assert got["profiles_in_report"] == 3 and got["profiles_in_table"] == 3
    assert got["models"]["T"]["ours_minus_theirs"] == pytest.approx(0.0)
    assert got["models"]["T"]["ours_ahead"] == 1 and got["models"]["T"]["theirs_ahead"] == 1
    assert got["models"]["P"]["ours_minus_theirs"] == pytest.approx(0.0)
    assert got["models"]["T"]["per_profile"]["ids"] == ["a", "b", "c"]
    md = om.read_text().splitlines()
    assert md[0].startswith("| Model |") and "theirs ↑" in md[0]
    assert len(md) == 4 and md[2].startswith("| T |") and md[3].startswith("| P |")


def test_main_refuses_a_model_the_report_does_not_hold_or_one_scored_before_per_profile(tmp_path):
    rep = report_file(tmp_path / "report.json", {"T": [0.6, 0.4, 0.5]})
    tab = write_table(tmp_path / "t.tsv", [("a", "0.5")])
    with pytest.raises(ValueError, match="no model"):
        CP.main(rep, tab, tmp_path / "o.json", tmp_path / "o.md", model=["Q"], id_column="Cell Type",
                score_column="rho")
    old = json.loads(rep.read_text())
    old["models"]["T"] = {}
    (tmp_path / "old.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="within_profile_per_profile"):
        CP.main(tmp_path / "old.json", tab, tmp_path / "o.json", tmp_path / "o.md", model=["T"],
                id_column="Cell Type", score_column="rho")


def test_several_id_columns_make_a_key_where_one_column_repeats(tmp_path):
    # Wreath's own table has two rows called HepG2, from different sources, with different scores
    t = tmp_path / "t.tsv"
    t.write_text("Source\tCell Type\trho\nEncode\tHepG2\t0.634\nGSE46644\tHepG2\t0.593\nBLUEPRINT\tmacrophage\t0.5\n")
    with pytest.raises(ValueError, match="twice"):
        CP.read_table(t, "Cell Type", "rho")
    got = CP.read_table(t, "Source,Cell Type", "rho")
    assert got == {"Encode HepG2": 0.634, "GSE46644 HepG2": 0.593, "BLUEPRINT macrophage": 0.5}


def test_an_id_column_list_still_refuses_a_name_the_table_lacks(tmp_path):
    t = tmp_path / "t.tsv"
    t.write_text("Source\tCell Type\trho\nEncode\tHepG2\t0.634\n")
    with pytest.raises(ValueError, match="no column"):
        CP.read_table(t, "Source,Tissue", "rho")
    with pytest.raises(ValueError, match="names no column"):
        CP.read_table(t, " , ", "rho")
