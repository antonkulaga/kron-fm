import hashlib
import json

import polars as pl
import pytest

from kron_dna.track_requirements import check, resolve_rules


@pytest.fixture
def case(tmp_path):
    ids = ["A_P", "A_M"]
    meta = dict(ids=ids, tracks=[dict(channel=i, id=k, file="file1+file2") for i, k in enumerate(ids)])
    raw = json.dumps(meta).encode()
    (tmp_path / "binned.json").write_bytes(raw)
    store = dict(ids=ids, path=str(tmp_path), record_sha256=hashlib.sha256(raw).hexdigest())
    record = dict(xheads=dict(stores={"fine": store}), options=dict(val_chroms="chr8,chr9"))
    entries = [dict(head="fine", id=k, channel=i, benchmark_id=k) for i, k in enumerate(ids)]
    log = tmp_path / "xheads.csv"
    log.write_text("step,head,updates\n20,fine,0\n40,fine,8\n")
    return entries, record, 40, log


def test_source_and_head_counts_match_at_requested_step_only(case):
    rule = {"A_M": {"head": "fine", "min_updates": 8, "files": ["file2", "file1"]}}
    assert check(*case, rule)["A_M"]["updates"] == 8
    for step in (20, 30):
        with pytest.raises(ValueError, match="updates at step"):
            check(case[0], case[1], step, case[3], rule)


@pytest.mark.parametrize("rule,why", [
    ({"head": "old"}, "expected head"),
    ({"files": ["pooled"]}, "expected files"),
    ({"files": "file1"}, "nonempty list"),
    ({"min_updates": True}, "positive integer"),
    ({"min_update": 1}, "invalid requirement"),
    ({"eligible_pairs": True}, "no eligible"),
])
def test_mismatched_expectations_are_refused(case, rule, why):
    with pytest.raises(ValueError, match=why):
        check(*case, {"A_P": rule})


def test_missing_or_ambiguous_mapping_and_changed_manifest(case, tmp_path):
    with pytest.raises(ValueError, match="unmapped"):
        check(*case, {"missing": {"head": "fine"}})
    with pytest.raises(ValueError, match="ambiguous"):
        check(case[0] * 2, *case[1:], {"A_P": {"head": "fine"}})
    (tmp_path / "binned.json").write_text("{}")
    with pytest.raises(ValueError, match="metadata differs"):
        check(*case, {"A_P": {"head": "fine"}})


def test_pair_coverage_checks_channel_split_and_weight(case, tmp_path):
    path = tmp_path / "pairs.parquet"
    case[1]["cf_pairs"] = dict(weight=.1, paths=[str(path)], window=131072)
    pl.DataFrame([dict(head="fine", chrom="chr1", pos=100, read_pos=101, ref="A", alt="G",
                       channel_ids=[k], effect=1., weight=w, split=s)
                  for k, w, s in [("A_P", 1., "train"), ("A_M", 1., "pair_test"), ("A_M", 0., "train")]]
                 ).write_parquet(path)
    assert check(*case, {"A_P": {"eligible_pairs": True}})["A_P"]["eligible_pairs"]
    with pytest.raises(ValueError, match="no eligible"):
        check(*case, {"A_M": {"eligible_pairs": True}})


def test_embedded_rules_and_explicit_file(tmp_path):
    rules = {"A_M": {"min_updates": 1}}
    mapping = {"requirements": rules}
    path = tmp_path / "requirements.json"
    path.write_text(json.dumps(rules))
    assert resolve_rules(mapping, None) == resolve_rules(mapping, path) == resolve_rules({}, path) == rules
    with pytest.raises(ValueError, match="specify requirements"):
        resolve_rules({}, None)
