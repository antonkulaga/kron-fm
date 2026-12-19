"""relabel_store.py: the labels a track store's channels carry, so they key the way they should."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "relabel_store", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "relabel_store.py")
RS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RS)


def liver_record() -> dict:
    """The shape of the Villar liver stores as built: two marks, each with a uniquely placed and a multiply
    placed track, all four saying 'Histone ChIP-seq' where the human and mouse stores say 'ChIP-seq'."""
    return dict(ids=["H3K27ac", "H3K27acmulti", "H3K4me3", "H3K4me3multi"], tracks=[
        dict(id="H3K27ac", assay="Histone ChIP-seq", target="H3K27ac", biosample="liver", log1p_scale=3.5),
        dict(id="H3K27acmulti", assay="Histone ChIP-seq", target="H3K27ac", biosample="liver", log1p_scale=3.5),
        dict(id="H3K4me3", assay="Histone ChIP-seq", target="H3K4me3", biosample="liver", log1p_scale=3.8),
        dict(id="H3K4me3multi", assay="Histone ChIP-seq", target="H3K4me3", biosample="liver", log1p_scale=3.8)])


def test_the_store_as_built_collides_with_itself():
    """Found while fixing the assay: the uniquely and multiply placed tracks agree in assay, target and
    biosample, so they key identically and would be trained as one output although they measure different
    things. Renaming the assay alone would have left this, and added the human channel to the collision."""
    assert RS.collisions(liver_record()) == [("Histone ChIP-seq", "H3K27ac", "liver"),
                                             ("Histone ChIP-seq", "H3K4me3", "liver")]


def test_renaming_the_assay_alone_does_not_remove_the_collision():
    out, _ = RS.relabelled(liver_record(), "Histone ChIP-seq", "ChIP-seq")
    assert RS.collisions(out) == [("ChIP-seq", "H3K27ac", "liver"), ("ChIP-seq", "H3K4me3", "liver")]


def test_both_corrections_together_leave_every_channel_its_own_key():
    out, says = RS.relabelled(liver_record(), "Histone ChIP-seq", "ChIP-seq", "-multi", "multi")
    assert RS.collisions(out) == []
    keys = RS.keys_of(out)
    assert keys[0] == ("ChIP-seq", "H3K27ac", "liver"), "the unique track keys as the human store's does"
    assert keys[1] == ("ChIP-seq", "H3K27ac-multi", "liver"), "the multiply placed one stays apart"
    assert len(says) == 6, says


def test_the_unique_channel_matches_what_the_human_store_carries():
    """The point of the change: dog liver H3K27ac and human liver H3K27ac must become one output."""
    human = dict(tracks=[dict(id="x", assay="ChIP-seq", target="H3K27ac", biosample="liver")])
    out, _ = RS.relabelled(liver_record(), "Histone ChIP-seq", "ChIP-seq", "-multi", "multi")
    assert RS.keys_of(out)[0] == RS.keys_of(human)[0]


def test_nothing_but_the_named_fields_is_touched():
    before = liver_record()
    out, _ = RS.relabelled(before, "Histone ChIP-seq", "ChIP-seq", "-multi", "multi")
    assert out["ids"] == before["ids"]
    for a, b in zip(out["tracks"], before["tracks"]):
        assert a["log1p_scale"] == b["log1p_scale"] and a["biosample"] == b["biosample"] and a["id"] == b["id"]
    assert before["tracks"][0]["assay"] == "Histone ChIP-seq", "the record given must not be changed in place"


def test_a_channel_with_another_assay_is_left_alone():
    rec = dict(tracks=[dict(id="a", assay="ChIP-seq", target="CTCF", biosample="liver"),
                       dict(id="b", assay="Histone ChIP-seq", target="H3K4me3", biosample="liver")])
    out, says = RS.relabelled(rec, "Histone ChIP-seq", "ChIP-seq")
    assert out["tracks"][0]["target"] == "CTCF" and len(says) == 1


def test_running_it_twice_changes_nothing_the_second_time():
    once, _ = RS.relabelled(liver_record(), "Histone ChIP-seq", "ChIP-seq", "-multi", "multi")
    twice, says = RS.relabelled(once, "Histone ChIP-seq", "ChIP-seq", "-multi", "multi")
    assert says == [] and twice == once


def test_the_run_writes_nothing_without_being_asked(tmp_path: Path):
    store = tmp_path / "liver-chip-villar2015-v1-bin128"
    store.mkdir()
    (store / "binned.json").write_text(json.dumps(liver_record()))
    RS.main([str(store), "--assay-from", "Histone ChIP-seq", "--assay-to", "ChIP-seq",
             "--target-suffix", "-multi", "--for-ids-ending", "multi"])
    assert json.loads((store / "binned.json").read_text()) == liver_record()
    RS.main([str(store), "--assay-from", "Histone ChIP-seq", "--assay-to", "ChIP-seq",
             "--target-suffix", "-multi", "--for-ids-ending", "multi", "--write"])
    got = json.loads((store / "binned.json").read_text())
    assert RS.collisions(got) == [] and got["tracks"][0]["assay"] == "ChIP-seq"
    assert got["ids"] == liver_record()["ids"], "the channel order and ids are untouched"


def test_an_option_value_is_never_taken_for_a_store_to_rewrite(tmp_path: Path):
    """The first version read every argument not starting with '--' as a store, so 'ChIP-seq' and '-multi'
    became paths and the run died on the option values of its own command line."""
    store = tmp_path / "s"
    store.mkdir()
    (store / "binned.json").write_text(json.dumps(liver_record()))
    RS.main([str(store), "--assay-from", "Histone ChIP-seq", "--assay-to", "ChIP-seq",
             "--target-suffix", "-multi", "--for-ids-ending", "multi"])          # must not raise


def test_a_command_line_with_no_store_is_refused():
    try:
        RS.main(["--assay-from", "a", "--assay-to", "b"])
    except SystemExit as e:
        assert "store" in str(e)
    else:
        raise AssertionError("a run with nothing to rewrite should be refused")


def test_an_unknown_option_is_refused_rather_than_read_as_a_path():
    try:
        RS.main(["--rename-everything", "x"])
    except SystemExit as e:
        assert "unknown option" in str(e)
    else:
        raise AssertionError("an unknown option should be refused")
