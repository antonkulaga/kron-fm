"""channel_split.py: a model's readable channels and its scored channels, with no measurement on both sides."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "channel_split", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "channel_split.py")
CS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CS)


TRACKS = [
    dict(assay="DNase-seq", biosample="K562", target=""),
    dict(assay="DNase-seq", biosample="K562", target=""),      # the same measurement, another accession
    dict(assay="ChIP-seq", biosample="K562", target="H3K27ac"),
    dict(assay="ChIP-seq", biosample="HepG2", target="H3K27ac"),
    dict(assay="total RNA-seq", biosample="HepG2", target=""),
    dict(assay="total RNA-seq", biosample="A549", target=""),
]


def store(tmp_path: Path, n_extra: int = 0) -> str:
    d = tmp_path / "s"
    d.mkdir(exist_ok=True)
    tracks = TRACKS + [dict(assay="ATAC-seq", biosample=f"C{k}", target="") for k in range(n_extra)]
    ids = [f"ENCFF{k:04d}" for k in range(len(tracks))]
    (d / "binned.json").write_text(json.dumps(dict(ids=ids, tracks=tracks)))
    return f"h={d}"


def test_the_same_assay_and_biosample_lands_on_one_side_whatever_its_accession():
    rows = CS.channels({"h": dict(ids=["a", "b", "c"], tracks=TRACKS[:3])})
    keys = [CS.group_key(r, "assay-biosample") for r in rows]
    assert keys[0] == keys[1]                       # two DNase accessions of K562
    assert keys[2] != keys[0]                       # a different assay of the same biosample


def test_the_stricter_split_puts_a_whole_biosample_on_one_side():
    rows = CS.channels({"h": dict(ids=list("abcdef"), tracks=TRACKS)})
    keys = [CS.group_key(r, "biosample") for r in rows]
    assert keys[0] == keys[1] == keys[2] == "k562"  # DNase and H3K27ac of K562 together
    assert keys[3] == keys[4] == "hepg2"
    assert len(set(keys)) == 3


def test_an_unknown_grouping_is_refused():
    with pytest.raises(ValueError, match="--by must be"):
        CS.group_key(TRACKS[0], "accession")


def test_the_deal_is_whole_groups_and_both_sides_are_used():
    rows = CS.channels({"h": dict(ids=list("abcdef"), tracks=TRACKS)})
    side = CS.deal(rows, "assay-biosample", 0.3, 0)
    assert set(side.values()) <= {"read", "score"} and "score" in side.values() and "read" in side.values()
    CS.check(rows, side, "assay-biosample")         # no accession on both sides
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], set()).add(side[CS.group_key(r, "assay-biosample")])
    assert all(len(v) == 1 for v in by_id.values())


def test_the_deal_is_the_same_for_one_seed_and_moves_with_another():
    rows = CS.channels({"h": dict(ids=[str(k) for k in range(26)],
                                  tracks=[dict(assay="ATAC-seq", biosample=f"C{k}") for k in range(26)])})
    a = CS.deal(rows, "assay-biosample", 0.3, 0)
    assert a == CS.deal(rows, "assay-biosample", 0.3, 0)
    assert a != CS.deal(rows, "assay-biosample", 0.3, 7)


def test_a_share_outside_zero_to_one_is_refused_and_neither_side_is_ever_empty():
    rows = CS.channels({"h": dict(ids=list("abcdef"), tracks=TRACKS)})
    for bad in (0.0, 1.0, -0.2, 3):
        with pytest.raises(ValueError, match="score-share"):
            CS.deal(rows, "assay-biosample", bad, 0)
    for share in (0.01, 0.99):
        side = CS.deal(rows, "assay-biosample", share, 0)
        assert "score" in side.values() and "read" in side.values()


def test_check_refuses_a_split_that_would_put_one_accession_on_both_sides():
    rows = [dict(head="h", channel=0, id="ENCFF1", assay="DNase-seq", biosample="K562", target=""),
            dict(head="h", channel=1, id="ENCFF1", assay="ATAC-seq", biosample="K562", target="")]
    side = {CS.group_key(rows[0], "assay-biosample"): "read", CS.group_key(rows[1], "assay-biosample"): "score"}
    with pytest.raises(ValueError, match="both read and scored"):
        CS.check(rows, side, "assay-biosample")


def test_the_command_writes_both_files_and_they_agree(tmp_path):
    spec_s = store(tmp_path, n_extra=10)
    oj, oc = tmp_path / "o.json", tmp_path / "o.csv"
    CS.main([str(oj), str(oc), spec_s, "--by", "assay-biosample", "--score-share", "0.3", "--seed", "0"])
    j = json.loads(oj.read_text())
    rows = list(csv.DictReader(open(oc)))
    assert j["channels"] == len(rows) == 16
    assert j["read"] + j["score"] == j["channels"] and j["read"] > 0 and j["score"] > 0
    assert sum(1 for r in rows if r["side"] == "score") == j["score"]
    on = {}
    for r in rows:
        on.setdefault(r["id"], set()).add(r["side"])
    assert all(len(v) == 1 for v in on.values())    # no accession read and scored
    assert j["by_assay"]["DNase-seq"]["read"] + j["by_assay"]["DNase-seq"]["score"] == 2


def test_one_tissue_spelled_differently_by_two_sources_is_one_group():
    # astra's review, 18 Dec: lower-casing alone left these on opposite sides of the "stricter" split
    for a, b in (("Heart - Left Ventricle", "heart left ventricle"),
                 ("amygdala, adult", "amygdala - adult"),
                 ("Adrenal Gland", "adrenal gland"),
                 ("CD4+ T cell", "CD4 T cell")):
        assert CS.fold(a) == CS.fold(b), (a, b)
        ra, rb = dict(biosample=a, assay="DNase-seq", target=""), dict(biosample=b, assay="DNase-seq", target="")
        assert CS.group_key(ra, "biosample") == CS.group_key(rb, "biosample")
        assert CS.group_key(ra, "assay-biosample") == CS.group_key(rb, "assay-biosample")


def test_folding_still_separates_tissues_that_really_differ():
    for a, b in (("heart left ventricle", "heart right ventricle"), ("K562", "K563"), ("liver", "lung")):
        assert CS.fold(a) != CS.fold(b), (a, b)


def test_the_assay_and_the_target_are_folded_too():
    a = dict(biosample="K562", assay="ChIP-seq", target="H3K27ac")
    b = dict(biosample="K562", assay="chip seq", target="H3K27AC")
    assert CS.group_key(a, "assay-biosample") == CS.group_key(b, "assay-biosample")


def test_the_csv_carries_the_experiment_and_file_accessions_when_the_store_has_them(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    (d / "binned.json").write_text(json.dumps(dict(
        ids=["ADNP|K562", "CTCF|K562", "DNase|liver", "DNase|lung"],
        tracks=[dict(assay="ChIP-seq", biosample="K562", target="ADNP", experiment="ENCSR440VKE", file="ENCFF852FRV"),
                dict(assay="ChIP-seq", biosample="K562", target="CTCF", experiment="ENCSR000AKO", file="ENCFF002CZZ"),
                dict(assay="DNase-seq", biosample="Liver", target="", experiment="ENCSR555AAA", file="ENCFF555AAA"),
                dict(assay="DNase-seq", biosample="liver", target="", experiment="ENCSR666BBB", file="ENCFF666BBB")])))
    oj, oc = tmp_path / "o.json", tmp_path / "o.csv"
    CS.main([str(oj), str(oc), f"h={d}", "--by", "biosample", "--score-share", "0.5", "--seed", "0"])
    rows = {r["id"]: r for r in csv.DictReader(open(oc))}
    assert rows["ADNP|K562"]["experiment"] == "ENCSR440VKE" and rows["ADNP|K562"]["file"] == "ENCFF852FRV"
    assert rows["CTCF|K562"]["experiment"] == "ENCSR000AKO"
    # "Liver" and "liver" are one tissue, so the two DNase rows share a group and a side
    assert rows["DNase|liver"]["group"] == rows["DNase|lung"]["group"] == "liver"
    assert rows["DNase|liver"]["side"] == rows["DNase|lung"]["side"]
