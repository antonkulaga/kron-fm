"""track_pair_ci.py: pooled Pearson from per-window moments equals the direct one, a side in its own units is put on
the target's scale, and the paired interval excludes zero for a clearly better model and not for an equal one."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "track_pair_ci", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "track_pair_ci.py")
TP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TP)


def toy(seed=0, w=30, cells=64, t=4):
    rng = np.random.default_rng(seed)
    want = rng.gamma(1.0, 2.0, (w, cells, t)).astype(np.float32)
    good = (want * np.exp(rng.normal(0, .2, want.shape))).astype(np.float32)
    poor = (want * np.exp(rng.normal(0, .9, want.shape))).astype(np.float32)
    return want, good, poor


def test_pooled_pearson_from_window_moments_is_the_direct_one_and_skips_missing_cells():
    want, good, _ = toy()
    good[3, :10, 1] = np.nan
    r = TP.pearson(TP.moments(good, want).sum(0))
    for k in range(4):
        x, y = np.log1p(good[..., k].ravel().astype(np.float64)), np.log1p(want[..., k].ravel().astype(np.float64))
        ok = np.isfinite(x)
        assert abs(r[k] - np.corrcoef(x[ok], y[ok])[0, 1]) < 1e-9
    flat = np.ones_like(want)
    assert np.isnan(TP.pearson(TP.moments(flat, want).sum(0))).all()


def test_rescaling_puts_another_unit_on_the_targets_scale():
    want, good, _ = toy()
    got = TP.rescaled(good * np.array([7.0, .1, 1.0, 30.0], dtype=np.float32), want)
    assert np.allclose(got.sum((0, 1)), want.sum((0, 1)), rtol=1e-4)


def test_draws_stay_inside_their_piece():
    idx = TP.draws_of([5, 3], draws=200, seed=1)
    assert idx.shape == (200, 8) and idx[:, :5].max() < 5 and idx[:, 5:].min() >= 5 and idx[:, 5:].max() < 8


def test_the_command_pairs_a_piecewise_side_with_whole_predictions(tmp_path):
    want, good, poor = toy()
    np.save(tmp_path / "t.npy", want)
    (tmp_path / "tracks.csv").write_text("channel,file_id,assay\n0,E0,ATAC\n1,E1,ATAC\n2,E2,RNA\n3,E3,eCLIP\n")
    a1, a2 = good[[2, 3, 4, 5, 6, 7, 8, 9, 10, 11]] * 5, good[[20, 21, 22, 23, 24, 25, 26, 27]] * .2   # their own units
    a1[..., 3], a2[..., 3] = np.nan, np.nan               # no counterpart for the last track
    np.save(tmp_path / "a1.npy", a1)
    np.save(tmp_path / "a2.npy", a2)
    (tmp_path / "a1.json").write_text(json.dumps(dict(windows=list(range(2, 12)))))
    (tmp_path / "a2.json").write_text(json.dumps(dict(windows=list(range(20, 28)))))
    np.save(tmp_path / "poor.npy", poor)
    np.save(tmp_path / "same.npy", good)
    TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
            a=f"ref={tmp_path / 'a1.npy'}@{tmp_path / 'a1.json'}+{tmp_path / 'a2.npy'}@{tmp_path / 'a2.json'}",
            b=[f"poor={tmp_path / 'poor.npy'}", f"same={tmp_path / 'same.npy'}"], rescale_a=True, draws=300, seed=0)
    r = json.loads((tmp_path / "out.json").read_text())
    assert r["tracks"] == ["E0", "E1", "E2"] and r["pieces"] == [10, 8] and len(r["windows"]) == 18
    poor_all, same_all = r["b"]["poor"]["all"], r["b"]["same"]["all"]
    assert poor_all["a_minus_b"] > .2 and poor_all["ci95"][0] > 0 and set(r["b"]["poor"]) == {"all", "ATAC", "RNA", "per_track"}
    assert abs(same_all["a_minus_b"]) < 1e-3 and max(abs(v) for v in same_all["ci95"]) < 1e-3   # the same model, rescaled
    assert r["b"]["poor"]["ATAC"]["tracks"] == 2
    assert (poor_all["a_ahead"], poor_all["b_ahead"]) == (3, 0) and r["b"]["poor"]["RNA"]["a_ahead"] == 1
    pt = r["b"]["poor"]["per_track"]
    assert len(pt["a"]) == len(pt["b"]) == 3 and all(x > y for x, y in zip(pt["a"], pt["b"]))


def panel_setup(tmp_path):
    """A target, a track table of four tracks and one whole prediction per side, for the panel tests."""
    want, good, poor = toy()
    np.save(tmp_path / "t.npy", want)
    (tmp_path / "tracks.csv").write_text("channel,file_id,assay\n0,E0,ATAC\n1,E1,ATAC\n2,E2,RNA\n3,E3,eCLIP\n")
    np.save(tmp_path / "good.npy", good)
    np.save(tmp_path / "poor.npy", poor)
    return want, good, poor


def test_panel_tracks_takes_names_or_numbers_and_refuses_what_the_table_lacks(tmp_path):
    rows = [dict(file_id="E0"), dict(file_id="E1"), dict(file_id="E2")]
    p = tmp_path / "p.json"
    p.write_text(json.dumps(["E2", "E0"]))
    assert list(TP.panel_tracks(p, rows)) == [0, 2]            # sorted, whatever order the file has
    p.write_text(json.dumps(dict(tracks=[1, 2])))
    assert list(TP.panel_tracks(p, rows)) == [1, 2]
    for bad, msg in ((["E9"], "no track"), ([7], "outside"), (["E1", "E1"], "twice"), ([True], "not a track")):
        p.write_text(json.dumps(bad))
        try:
            TP.panel_tracks(p, rows)
        except ValueError as e:
            assert msg in str(e)
        else:
            raise AssertionError(f"{bad} was not refused")


def test_a_panel_scores_two_whole_sided_models_on_the_named_tracks_only(tmp_path):
    panel_setup(tmp_path)
    (tmp_path / "panel.json").write_text(json.dumps(["E0", "E2"]))
    TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
            a=f"good={tmp_path / 'good.npy'}", b=[f"poor={tmp_path / 'poor.npy'}"],
            panel=tmp_path / "panel.json", draws=300, seed=0)
    r = json.loads((tmp_path / "out.json").read_text())
    assert r["tracks"] == ["E0", "E2"] and r["panel"] == "panel.json"
    assert r["b"]["poor"]["all"]["tracks"] == 2 and set(r["b"]["poor"]) == {"all", "ATAC", "RNA", "per_track"}
    assert r["b"]["poor"]["ATAC"]["tracks"] == 1 and r["b"]["poor"]["RNA"]["tracks"] == 1
    assert r["b"]["poor"]["all"]["ci95"][0] > 0                # the weaker model is behind on the panel too


def test_without_a_panel_every_track_side_a_has_is_scored_and_panel_is_recorded_as_none(tmp_path):
    panel_setup(tmp_path)
    TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
            a=f"good={tmp_path / 'good.npy'}", b=[f"poor={tmp_path / 'poor.npy'}"], draws=100, seed=0)
    r = json.loads((tmp_path / "out.json").read_text())
    assert r["tracks"] == ["E0", "E1", "E2", "E3"] and r["panel"] is None


def test_a_panel_naming_only_tracks_side_a_lacks_is_refused(tmp_path):
    _, good, _ = panel_setup(tmp_path)
    blind = good.copy()
    blind[..., [0, 2]] = np.nan                                # side a predicts neither of the panel's tracks
    np.save(tmp_path / "blind.npy", blind)
    (tmp_path / "panel.json").write_text(json.dumps(["E0", "E2"]))
    try:
        TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
                a=f"blind={tmp_path / 'blind.npy'}", b=[f"poor={tmp_path / 'poor.npy'}"],
                panel=tmp_path / "panel.json", draws=10, seed=0)
    except ValueError as e:
        assert "no track is left" in str(e)
    else:
        raise AssertionError("an empty panel was not refused")


def test_each_assay_group_carries_a_family_interval_wider_than_its_own(tmp_path):
    want, good, poor = toy(t=6)
    np.save(tmp_path / "t.npy", want)
    (tmp_path / "tracks.csv").write_text("channel,file_id,assay\n0,E0,ATAC\n1,E1,ATAC\n2,E2,RNA\n3,E3,RNA\n"
                                         "4,E4,eCLIP\n5,E5,eCLIP\n")
    np.save(tmp_path / "good.npy", good)
    np.save(tmp_path / "poor.npy", poor)
    TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
            a=f"good={tmp_path / 'good.npy'}", b=[f"poor={tmp_path / 'poor.npy'}"], draws=4000, seed=0)
    r = json.loads((tmp_path / "out.json").read_text())["b"]["poor"]
    assert "ci_family" not in r["all"]                     # one comparison, not a family
    for g in ("ATAC", "RNA", "eCLIP"):
        assert r[g]["family_groups"] == 3                  # the three assay groups, not counting "all"
        lo, hi = r[g]["ci95"]
        flo, fhi = r[g]["ci_family"]
        assert flo <= lo and fhi >= hi                     # 98.33% covers at least what 95% covers
    assert r["ATAC"]["ci_family"][0] != r["ATAC"]["ci95"][0]


def test_the_family_level_follows_the_number_of_assay_groups(tmp_path):
    want, good, poor = toy(t=4)
    np.save(tmp_path / "t.npy", want)
    (tmp_path / "tracks.csv").write_text("channel,file_id,assay\n0,E0,ATAC\n1,E1,ATAC\n2,E2,ATAC\n3,E3,ATAC\n")
    np.save(tmp_path / "good.npy", good)
    np.save(tmp_path / "poor.npy", poor)
    TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
            a=f"good={tmp_path / 'good.npy'}", b=[f"poor={tmp_path / 'poor.npy'}"], draws=2000, seed=0)
    r = json.loads((tmp_path / "out.json").read_text())["b"]["poor"]
    assert r["ATAC"]["family_groups"] == 1                 # one assay: nothing to correct for
    assert r["ATAC"]["ci_family"] == r["ATAC"]["ci95"]


def test_a_track_table_spelling_its_names_id_is_named_by_them_not_by_row_number(tmp_path):
    want, good, poor = toy()
    np.save(tmp_path / "t.npy", want)
    # the wide benchmark's table calls the column "id"; the 24-track one calls it "file_id"
    (tmp_path / "tracks.csv").write_text("track,head,channel,id,assay\n0,h,0,ENCFF1,DNASE\n1,h,1,ENCFF2,DNASE\n"
                                         "2,h,2,ENCFF3,ATAC\n3,h,3,ENCFF4,ATAC\n")
    np.save(tmp_path / "good.npy", good)
    np.save(tmp_path / "poor.npy", poor)
    (tmp_path / "panel.json").write_text(json.dumps(["ENCFF1", "ENCFF3"]))
    TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
            a=f"good={tmp_path / 'good.npy'}", b=[f"poor={tmp_path / 'poor.npy'}"],
            panel=tmp_path / "panel.json", draws=100, seed=0)
    r = json.loads((tmp_path / "out.json").read_text())
    assert r["tracks"] == ["ENCFF1", "ENCFF3"]            # named, and the panel matched on the same names


def test_the_block_size_follows_the_benchmark_and_never_falls_below_one():
    assert TP.block_of(41, 24, 2000) == 2000                 # 24 tracks: every draw at once
    small = TP.block_of(41, 3728, 2000)
    assert 1 <= small < 2000 and small * 41 * 3728 * 6 * 8 <= (512 << 20)
    assert TP.block_of(41, 10_000_000, 2000) == 1            # never zero, however wide the benchmark


def test_blocking_the_draws_does_not_change_the_result(tmp_path):
    want, good, poor = toy(t=6)
    np.save(tmp_path / "t.npy", want)
    (tmp_path / "tracks.csv").write_text("channel,file_id,assay\n0,E0,ATAC\n1,E1,ATAC\n2,E2,RNA\n3,E3,RNA\n"
                                         "4,E4,eCLIP\n5,E5,eCLIP\n")
    ma, mb = TP.moments(good, want), TP.moments(poor, want)
    groups = {"all": np.arange(6), "ATAC": np.array([0, 1]), "RNA": np.array([2, 3]), "eCLIP": np.array([4, 5])}
    idx = TP.draws_of([len(want)], 500, 0)
    whole = TP.draw_scores(ma, idx, groups, 500)
    for block in (1, 7, 128, 499):
        part = TP.draw_scores(ma, idx, groups, block)
        for g in groups:
            assert np.allclose(whole[g], part[g], equal_nan=True), g
    one = TP.compare(ma, mb, groups, [len(want)], draws=500, seed=0)
    assert one["all"]["ci95"][0] > 0                        # the weaker side is behind, blocked or not


def test_two_pieces_that_claim_the_same_window_are_refused(tmp_path):
    """The refusal the per-fold arrangement rests on, which had no test. A model scored per fold is only
    comparable because each window has exactly one fold entitled to score it: AlphaGenome's fold-1 holds
    out 23 of the wide benchmark's windows and fold-3 the other 18, with no overlap. Two pieces claiming
    one window means the subsets are not what they were taken to be, and preferring either would hide that
    behind a number."""
    want, good, _ = toy()
    np.save(tmp_path / "t.npy", want)
    (tmp_path / "tracks.csv").write_text("channel,file_id,assay\n0,E0,ATAC\n1,E1,ATAC\n2,E2,RNA\n3,E3,eCLIP\n")
    np.save(tmp_path / "a1.npy", good[[2, 3, 4, 5]])
    np.save(tmp_path / "a2.npy", good[[5, 6, 7]])                      # window 5 in both
    (tmp_path / "a1.json").write_text(json.dumps(dict(windows=[2, 3, 4, 5])))
    (tmp_path / "a2.json").write_text(json.dumps(dict(windows=[5, 6, 7])))
    np.save(tmp_path / "same.npy", good)
    with pytest.raises(ValueError, match="overlap"):
        TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
                a=f"ref={tmp_path / 'a1.npy'}@{tmp_path / 'a1.json'}+{tmp_path / 'a2.npy'}@{tmp_path / 'a2.json'}",
                b=[f"same={tmp_path / 'same.npy'}"], rescale_a=True, draws=50, seed=0)
    assert not (tmp_path / "out.json").exists(), "nothing is written when the pieces do not partition"


def test_a_panel_of_row_indices_takes_every_row_where_a_panel_of_ids_collapses_duplicates(tmp_path):
    """What cost a published caveat. A benchmark's file_id can repeat -- the wide benchmark has 131 ids on
    more than one row -- and a name resolves to one row, so an id-named panel of "everything but splice"
    scored 3,553 tracks where the rows numbered 3,684. Row indices address each row exactly once."""
    rows = [dict(channel="0", file_id="E0", assay="ATAC"), dict(channel="1", file_id="E0", assay="ATAC"),
            dict(channel="0", file_id="E1", assay="RNA")]
    (tmp_path / "ids.json").write_text(json.dumps(dict(tracks=["E0", "E1"])))
    (tmp_path / "idx.json").write_text(json.dumps(dict(tracks=[0, 1, 2])))
    by_id = TP.panel_tracks(tmp_path / "ids.json", rows)
    by_idx = TP.panel_tracks(tmp_path / "idx.json", rows)
    assert len(by_id) == 2 and len(by_idx) == 3, "two names cannot reach three rows; three indices can"
    assert sorted(by_idx.tolist()) == [0, 1, 2]


def test_a_row_index_outside_the_table_is_refused(tmp_path):
    rows = [dict(channel="0", file_id="E0", assay="ATAC")]
    (tmp_path / "p.json").write_text(json.dumps(dict(tracks=[0, 7])))
    with pytest.raises(ValueError, match="outside"):
        TP.panel_tracks(tmp_path / "p.json", rows)


def test_an_index_says_logged_by_its_units_or_by_the_older_text():
    assert TP.logged({}) == "" and TP.logged(dict(windows=[0])) == ""
    assert TP.logged(dict(units="signal", values="log1p was the old text")) == "", "the units field decides"
    assert TP.logged(dict(units="log1p")) == "log1p"
    assert TP.logged(dict(values="log1p of the mean signal per 128-base cell")).startswith("log1p")
    assert TP.logged(dict(values="the mean signal per 128-base cell, not logged")) == ""


def test_a_piece_whose_index_says_it_is_logged_is_refused(tmp_path):
    """The scorer takes the logarithm itself. On 20 Dec 2026 AlphaGenome's wide predictions were stored as
    log1p and scored here: rescaled in log space and logged twice, they read 0.503 where the signal reads
    0.568, and a lead of ours was published that did not exist. The stored files said what they were in
    their index, and nothing read it."""
    want, good, _ = toy()
    np.save(tmp_path / "t.npy", want)
    (tmp_path / "tracks.csv").write_text("channel,file_id,assay\n0,E0,ATAC\n1,E1,ATAC\n2,E2,RNA\n3,E3,eCLIP\n")
    np.save(tmp_path / "a.npy", np.log1p(good))
    np.save(tmp_path / "same.npy", good)
    for said in (dict(units="log1p"), dict(values="log1p of the mean signal per 128-base cell, its own units")):
        (tmp_path / "a.json").write_text(json.dumps(dict(windows=list(range(len(want))), **said)))
        with pytest.raises(ValueError, match="must be signal"):
            TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
                    a=f"ref={tmp_path / 'a.npy'}@{tmp_path / 'a.json'}", b=[f"same={tmp_path / 'same.npy'}"],
                    rescale_a=True, draws=50, seed=0)
    assert not (tmp_path / "out.json").exists()
    (tmp_path / "a.json").write_text(json.dumps(dict(windows=list(range(len(want))), units="signal")))
    np.save(tmp_path / "a.npy", good)
    TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
            a=f"ref={tmp_path / 'a.npy'}@{tmp_path / 'a.json'}", b=[f"same={tmp_path / 'same.npy'}"],
            rescale_a=True, draws=50, seed=0)
    assert (tmp_path / "out.json").exists()


def test_a_logged_prediction_scores_differently_from_its_signal():
    """Why the refusal matters: logging a prediction before the scorer does is not harmless under Pearson of
    log1p. The same prediction, in another unit and rescaled, scores lower logged than as signal here."""
    want, good, _ = toy(seed=3, w=20, cells=256, t=6)
    theirs = good * 40.0                                              # another model's own unit
    as_signal = TP.pearson(TP.moments(TP.rescaled(theirs, want), want).sum(0))
    as_logged = TP.pearson(TP.moments(TP.rescaled(np.log1p(theirs), want), want).sum(0))
    assert np.all(as_logged < as_signal - .01), (as_logged, as_signal)


def test_calibration_splits_each_fold_and_fits_both_sides_without_test_labels(tmp_path):
    want, good, _ = panel_setup(tmp_path)
    for i, ids in enumerate(([8, 1, 4], [3, 5, 6])):
        np.save(tmp_path / f"{i}.npy", good[ids] * (2 if i == 0 else 8))
        (tmp_path / f"{i}.json").write_text(json.dumps({"windows": ids}))
    (tmp_path / "reserved.json").write_text("[1, 3]")
    (tmp_path / "match.csv").write_text(
        "file_id,benchmark_strand,ag_strand,match_grade\nE0,+,+,exact\nE1,-,-,exact\nE2,.,.,unknown\nE3,.,.,different\n")
    output = tmp_path / "out.json"

    def run():
        TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", output,
                a="a=" + "+".join(f"{tmp_path}/{i}.npy@{tmp_path}/{i}.json" for i in range(2)),
                b=[f"b={tmp_path}/good.npy"], calibration=tmp_path / "reserved.json",
                matches=tmp_path / "match.csv", draws=50)
        return json.loads(output.read_text())

    result = run()
    assert result["windows"] == [8, 4, 5, 6] and result["pieces"] == [2, 2]
    assert result["match_grades"] == ["exact", "exact", "unknown", "different"]
    assert result["b"]["b"]["match: exact"]["tracks"] == 2
    assert abs(result["b"]["b"]["all"]["a_minus_b"]) < 1e-10
    ratios = want[[1, 3]].sum(1, dtype=float) / good[[1, 3]].sum(1, dtype=float)
    assert np.allclose(result["calibration"]["a"], ratios / np.array([[2], [8]]))
    assert np.allclose(result["calibration"]["b"]["b"], ratios)
    want[[8, 4, 5, 6]] *= 17
    np.save(tmp_path / "t.npy", want)
    assert run()["calibration"] == result["calibration"]
    path = tmp_path / "match.csv"
    path.write_text(path.read_text().replace("E1,-,-", "E1,-,+"))
    with pytest.raises(ValueError, match="unverified"):
        run()


@pytest.mark.parametrize("ids", [[], [False], [32], [1, 1], list(range(30))])
def test_bad_calibration_split(tmp_path, ids):
    panel_setup(tmp_path)
    path = tmp_path / "reserved.json"
    path.write_text(json.dumps(ids))
    with pytest.raises(ValueError, match="calibration"):
        TP.main(tmp_path / "t.npy", tmp_path / "tracks.csv", tmp_path / "out.json",
                a=f"a={tmp_path}/good.npy", b=[f"b={tmp_path}/poor.npy"], calibration=path)


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_no_silent_fallback_for_bad_calibration_data(bad):
    from kron_dna.track_calibration import calibrate

    want, good, _ = toy()
    good[0, :, 0] = bad
    with pytest.raises(ValueError):
        calibrate(good, want, np.arange(len(good)) == 0)
