"""The pure helpers of ``scripts/kron_dna/described_tracks_unseen_species_test.py``: where a window lies in a split
file, which channel of a trained species measures what an unseen species' track measures, whether a species was
left out whole, a ridge's Pearson from moments, and the scored predictions. CPU only, small tensors."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).parents[1] / "scripts" / "kron_dna"


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location("unseen_species_under_test",
                                                  SCRIPTS / "described_tracks_unseen_species_test.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def row(source, genome, track, target, assay="ChIP-seq", **more):
    return dict(dict(list_source=source, genome=genome, store_key="liver", track=track, target=target, assay=assay,
                     biosample_term="liver", masked="0"), **more)


def test_a_window_is_in_the_training_part_the_held_out_part_or_both(S):
    assert S.split_part(np.array([1, 1, 1])) == "training part"
    assert S.split_part(np.array([4, 0, 4])) == "held-out part"
    assert S.split_part(np.array([1, 4, 1])) == "both parts"


def test_a_donor_s_channel_of_the_same_assay_and_target_that_training_could_draw(S):
    unseen = [row("liver_mdom", "mdom", "H3K27ac", "H3K27ac"), row("liver_mdom", "mdom", "H3K4me3", "H3K4me3"),
              row("liver_mdom", "mdom", "H3K4me3multi", "H3K4me3-multi")]
    donor = [row("liver_mmul", "mmul", "H3K4me3", "H3K4me3"), row("liver_mmul", "mmul", "H3K27ac", "H3K27ac"),
             row("liver_mmul", "mmul", "H3K4me3multi", "H3K4me3-multi")]
    assert S.same_kind_channels(unseen, donor, [True, True, True]) == [1, 0, 2]
    assert S.same_kind_channels(unseen, donor, [True, False, True]) == [-1, 0, 2]      # not drawable: no donor
    assert S.same_kind_channels(unseen, donor[:1], [True]) == [-1, 0, -1]
    with pytest.raises(ValueError, match="two drawable channels"):
        S.same_kind_channels(unseen, donor + donor[:1], [True] * 4)


def test_a_species_is_left_out_whole_only_when_nothing_of_it_was_in_training(S):
    sources = [dict(name="liver_mmul", genome="mmul"), dict(name="human", genome="hg38")]
    table = {("liver_mmul", "liver"): [row("liver_mmul", "mmul", "H3K27ac", "H3K27ac")],
             ("liver_mdom", "liver"): [row("liver_mdom", "mdom", "H3K27ac", "H3K27ac")],
             ("human", "a"): [row("human", "hg38", "x", "CTCF", masked="1"),
                              row("human", "hg38", "y", "CTCF", do_not_use="wrong tissue")]}
    every = S.run_drawable(table, sources)
    assert [ok for *_, ok in every] == [True, False, False, False]     # mdom: not a source of the run
    assert S.species_left_out("liver_mdom", "mdom", sources, every) == []
    # the source is in the run: it is named, and its tracks are drawable with its species key
    both = sources + [dict(name="liver_mdom", genome="mdom")]
    why = S.species_left_out("liver_mdom", "mdom", both, S.run_drawable(table, both))
    assert len(why) == 2 and "among the run's sources" in why[0] and "species key mdom" in why[1]
    # another source of the run reads the same genome
    why = S.species_left_out("liver_other", "mmul", sources, every)
    assert len(why) == 2 and "genome of the run's sources ['liver_mmul']" in why[0]


def test_a_ridge_s_pearson_from_moments_is_the_pearson_over_the_rows(S):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(500, 6, generator=g) * torch.tensor([1.0, 2.0, 0.5, 1.0, 3.0, 1.0]) + 0.7
    y = x @ torch.randn(6, generator=g) + 0.5 * torch.randn(500, generator=g) + 2.0
    fit, dev = S.T.Moments(6, "cpu"), S.T.Moments(6, "cpu")
    fit.add(x[:400], y[:400])
    dev.add(x[400:450], y[400:450])
    dev.add(x[450:], y[450:])
    w, b = fit.ridge(0.01)
    direct = float(np.corrcoef((x[400:] @ w + b).numpy(), y[400:].numpy())[0, 1])
    assert S.pearson_from_moments(dev, w, b) == pytest.approx(direct, abs=1e-6)
    assert direct > 0.9


def test_the_scored_predictions_average_over_the_donors_that_have_the_track(S):
    g = torch.Generator().manual_seed(1)
    n_s, n_k, bins = 3, 2, 5
    has = torch.tensor([[True, True], [True, False], [True, True]])
    best = torch.tensor([1, 2])
    for swap in (False, True):
        p = torch.randn(n_s, 1 + n_s * (2 if swap else 1), n_k, bins, generator=g)
        e = S.entry_predictions(p, has, best, swap)
        assert e.shape == (n_k, len(S.ENT), bins)
        # track 0: all three donors
        assert torch.allclose(e[0, 0], p[:, 0, 0].mean(0))
        assert torch.allclose(e[0, 1], (p[0, 1, 0] + p[1, 2, 0] + p[2, 3, 0]) / 3)
        assert torch.allclose(e[0, 2], p[1, 2, 0]) and torch.allclose(e[0, 3], p[1, 0, 0])
        others = [p[s, 1 + t, 0] for s in range(3) for t in range(3) if s != t]
        assert torch.allclose(e[0, 4], torch.stack(others).mean(0), atol=1e-6)
        # track 1: donor 1 has no such track, and nothing of it is read
        assert torch.allclose(e[1, 0], (p[0, 0, 1] + p[2, 0, 1]) / 2)
        assert torch.allclose(e[1, 1], (p[0, 1, 1] + p[2, 3, 1]) / 2)
        assert torch.allclose(e[1, 4], (p[0, 3, 1] + p[2, 1, 1]) / 2, atol=1e-6)
        if swap:
            pairs = [p[s, 1 + n_s + t, 1] for s in (0, 2) for t in (0, 2)]
            assert torch.allclose(e[1, 5], torch.stack(pairs).mean(0), atol=1e-6)
        else:
            assert torch.isnan(e[:, 5]).all()
    # one donor: no other species to ask with
    one = S.entry_predictions(torch.randn(1, 2, 1, bins, generator=g), torch.tensor([[True]]), torch.tensor([0]), False)
    assert torch.isnan(one[0, 4]).all() and not torch.isnan(one[0, :4]).any()


def test_no_output_is_overwritten(S, tmp_path):
    import typer

    S.claim(tmp_path / "o.json", dict(a=1))
    with pytest.raises(typer.BadParameter, match="no output is overwritten"):
        S.claim(tmp_path / "o.json", dict(a=2))
    assert (tmp_path / "o.json").read_text().strip().startswith("{")
    assert "choice" in S.STATUS and "lock" in S.STATUS


# ------------------------------------------------------------------- the whole reading, on a toy model and a CPU

FIELDS = ["assay", "tissue", "strand", "species"]
COLUMNS = ["list_source", "genome", "store_key", "store", "bin", "channel", "track", "masked", "assay", "target",
           "strand", "biosample_term", "biosample_term_id", "do_not_use"]
KINDS = [("H3K27ac", "H3K27ac"), ("H3K27acmulti", "H3K27ac-multi"), ("H3K4me3", "H3K4me3"),
         ("H3K4me3multi", "H3K4me3-multi")]
WINDOW, CELL, BIN, TILES = 256, 8, 16, 40


def toy(tmp_path, monkeypatch, S, text: str = ""):
    """Three trained liver species (the third with two tracks), one left out, on toy genomes: their stores, split
    files and label table, a run folder with its record, and a checkpoint of a small model. ``text``: '' (learned
    labels), 'alone' or 'beside' (text vectors; the unseen tracks' vectors are the first donor's)."""
    import csv
    import json
    from dataclasses import asdict

    import kron_core.blocks
    import polars as pl
    from kron_core.testing import CausalMixer
    from kron_dna import genome as G
    from kron_dna import jtrack as J

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    monkeypatch.setenv("KRON_FM_DATA", str(tmp_path / "data"))
    rng = np.random.default_rng(0)
    length = WINDOW * TILES + 64
    specs, rows = [], []
    for name, n_tracks in (("liver_a", 4), ("liver_b", 4), ("liver_c", 2), ("liver_u", 4)):
        genome = "g" + name[-1]
        gd = tmp_path / "data" / "interim" / "genome" / genome
        gd.mkdir(parents=True)
        bases = rng.integers(0, 4, length).astype(np.uint8)
        bases.tofile(gd / "bases.u8")
        pl.DataFrame(dict(chrom=["chr1"], start=[0], end=[length], offset=[0])).write_parquet(gd / "contigs.parquet")
        sd = tmp_path / "tracks" / genome / "liver-v1-bin16"
        sd.mkdir(parents=True)
        cells = length // BIN
        gc = (bases[:cells * BIN].reshape(cells, BIN) >= 2).mean(1)
        sig = np.stack([np.log1p(4 * np.roll(gc, k) + 0.1 * rng.random(cells)) for k in range(n_tracks)], 1)
        sig.astype(np.float16).tofile(sd / "log1p.f16")
        sig.astype(np.float16).tofile(sd / "target.f16")
        ids = [t for t, _ in KINDS[:n_tracks]]
        (sd / "binned.json").write_text(json.dumps(dict(
            ids=ids, cells=cells, bin=BIN, scales=[4.0] * n_tracks, nonzero_mean=[1.0] * n_tracks,
            assays=["Histone ChIP-seq"] * n_tracks, total_bases=length, genome=genome)))
        split = np.ones(length, dtype=np.uint8)
        split[WINDOW * 30:WINDOW * 36 + 100] = 4               # seven held-out windows: the split is read at every
        #                                                        1,024th base, so of a 256-base window at its first
        split.tofile(tmp_path / "tracks" / genome / "split.u8")
        (tmp_path / "tracks" / genome / "split.json").write_text(json.dumps(dict(codes={"1": "training", "4": "held out"})))
        specs.append(dict(name=name, genome=genome, stores=[f"liver:{sd}"], share=1.0,
                          split=str(tmp_path / "tracks" / genome / "split.u8")))
        rows += [dict(list_source=name, genome=genome, store_key="liver", store=sd.name, bin=BIN, channel=c,
                      track=t, masked=0, assay="ChIP-seq", target=g, strand="", biosample_term="liver",
                      biosample_term_id="", do_not_use="") for c, (t, g) in enumerate(KINDS[:n_tracks])]
    with open(tmp_path / "labels.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    (tmp_path / "full.json").write_text(json.dumps(specs))
    rows_of = J.read_track_labels(tmp_path / "labels.tsv")
    vocab = J.TrackVocab.build((r for v in rows_of.values() for r in v), FIELDS)
    torch.manual_seed(0)
    cfg = G.KronGenomeConfig(d_model=32, n_heads=2, n_layers=2, ff_units=64, stem_channels=8, n_down=3, arch="v2",
                             dropout=0.0)
    dna = G.KronGenome(cfg)
    described = dict(describe_tracks=str(tmp_path / "labels.tsv"), describe_fields=FIELDS)
    text_at, table, width = None, None, 0
    if text:
        width = 10
        keys = [J.track_key(r) for r in rows]
        vec = rng.standard_normal((len(keys), width)).astype(np.float32)
        for i, r in enumerate(rows):                          # the unseen tracks' text is the first donor's
            if r["list_source"] == "liver_u":
                vec[i] = vec[keys.index(f"liver_a/liver/{r['track']}")]
        np.savez(tmp_path / "vectors.npz", keys=np.asarray(keys), vectors=vec)
        import time
        (tmp_path / "vectors.npz.json").write_text(json.dumps(dict(
            model="a toy", template="{assay}", date=time.strftime("%Y-%m-%dT%H:%M:%S%z"))))
        text_at = {k: i + 1 for i, k in enumerate(keys)}
        table = np.concatenate([np.zeros((1, width), np.float32), vec])
    first = J.DescribedInput(vocab, 8, 16, 16, 1, text=width, text_alone=text == "alone")
    trained = specs[:3]
    state = dict(sources={}, track={}, pred={})
    eligible = []
    for sp in trained:
        src = S.JT.Source(sp, CELL, WINDOW, CELL)
        tr = J.described_tracks(sp["name"], src.table, rows_of, vocab, text_at)
        eligible.append(tr.text[tr.eligible])
        jt = J.JTrackConfig(channels=src.table.features, stores=src.table.names, d_dna=32, d_z=6, cell=CELL,
                            track_width=16, track_layers=1, pred_layers=0, desc_width=8, desc_fields=FIELDS,
                            desc_text=width)
        pr = J.Predictor(jt)
        for lin in (pr.ask_in, pr.ask_out):                   # a trained predictor answers to what it is asked
            torch.nn.init.normal_(lin.weight, std=0.5)
        state["sources"][sp["name"]] = jt.to_dict()
        state["pred"].update({f"{sp['name']}.{k}": v for k, v in pr.state_dict().items()})
        for a, b in zip(("desc_index", "desc_sub", "desc_weight"), tr.columns()):
            state["track"][f"{sp['name']}.{a}"] = torch.as_tensor(b)
    if text:
        side = {k: v for k, v in json.loads((tmp_path / "vectors.npz.json").read_text()).items()}
        described["description_vectors"] = dict(file=str(tmp_path / "vectors.npz"),
                                                md5=S.JT.md5_of(tmp_path / "vectors.npz"), sidecar=side,
                                                **first.set_text(table, np.concatenate(eligible)))
    run = tmp_path / "run"
    run.mkdir()
    record = dict(code="toy", sources=trained, window=WINDOW, cell=CELL, finest=CELL, dtype="fp32",
                  pred_reads="post", described=described)
    (run / "manifest.txt").write_text(f"code toy\nrecord: {json.dumps(record)}\n")
    torch.save(dict(step=7, describe=J.described_state(first), dna_config=asdict(cfg), dna=dna.state_dict(), **state),
               run / "checkpoint.pt")
    return run


def call(S, tmp_path, run, out, *more):
    from typer.testing import CliRunner

    return CliRunner().invoke(S.app, [str(out), "--run", str(run), "--full-sources", str(tmp_path / "full.json"),
                                      "--species-source", "liver_u", "--score-bin", str(BIN), "--device", "cpu",
                                      "--draws", "20", *more])


@pytest.mark.parametrize("text", ["", "alone", "beside"])
def test_the_whole_reading_on_a_toy_model(S, tmp_path, monkeypatch, text):
    import json

    run = toy(tmp_path, monkeypatch, S, text)
    r = call(S, tmp_path, run, tmp_path / "check.json", "--check-only")
    assert r.exit_code == 0, r.output
    check = json.loads((tmp_path / "check.json").read_text())
    assert check["stopped"] == "check only" and check["left_out_whole"]["clean"] and "choice" in check["status"]
    assert check["species"]["liver_u"]["windows"] == {"all": TILES, "training part": 33, "held-out part": 7,
                                                      "both parts": 0}
    assert check["trained_species"] == ["liver_a", "liver_b", "liver_c"]
    r = call(S, tmp_path, run, tmp_path / "out.json", "--checkpoint", str(run / "checkpoint.pt"), "--share", "0.5")
    assert r.exit_code == 0, r.output
    assert "status: choice" in r.output and "unknown-species vector" in r.output or text == "alone"
    o = json.loads((tmp_path / "out.json").read_text())
    assert "stopped" not in o and o["trial"] is False and o["step"] == 7
    res = o["species_results"]["liver_u"]
    w = res["windows"]
    assert w["the_tenth"]["drawn"] == 16 and w["scored"]["windows"] == TILES - 16            # half of 33, kept apart
    assert w["scored"]["held-out part"] == 7 and w["scored"]["training part"] == 17
    tracks = res[S.T.NO_FIT]["tracks"]
    assert list(tracks) == [t for t, _ in KINDS] and res[S.FIT]["tracks"] == {}
    n = w["scored"]["windows"] * w["bins_per_window"]
    for name, t in tracks.items():
        donors = ["liver_a", "liver_b", "liver_c"] if name.startswith("H3K27ac") else ["liver_a", "liver_b"]
        assert sorted(t["by_predictor"]) == donors and t["best_single_trained_species"] in donors
        want = S.ENT if text == "beside" else S.ENT[:5]
        assert list(t["scores"]) == want
        for v in t["scores"].values():                          # the table can be made again from the sums
            assert v["pearson"] == pytest.approx(float(S.T.pearson_of(np.array(v["sums_p_t_pp_tt_pt"]), n)), abs=1e-9)
            assert v["interval_95"][0] <= v["interval_95"][1]
        assert len(t["differences"]) == (4 if text == "beside" else 3)
        if text == "alone":            # the unseen track's text is liver_a's: asked with it, a predictor says the same
            for d in donors:
                b = t["by_predictor"][d]
                same = b["own_description"] if d == "liver_a" else b["other_trained_species_descriptions"]["liver_a"]
                assert b["unseen_species_description"] == pytest.approx(same, abs=1e-6)
    for kind, e in o["readout"]["by_target"].items():
        assert set(e) == {"pooled", "per_predictor"} and e["pooled"]["rows"] == sum(
            v["rows"] for v in e["per_predictor"].values())
    # no output is overwritten, and a capped call is a trial
    assert call(S, tmp_path, run, tmp_path / "out.json", "--checkpoint", str(run / "checkpoint.pt")).exit_code != 0
    r = call(S, tmp_path, run, tmp_path / "trial.json", "--checkpoint", str(run / "checkpoint.pt"), "--share", "0.5",
             "--max-fit-windows", "8", "--max-test-windows", "5", "--readout", "pooled",
             "--species-vector", "mean-of-trained")
    assert r.exit_code == 0, r.output
    trial = json.loads((tmp_path / "trial.json").read_text())
    assert trial["trial"] is True and "A TRIAL" in r.output
    assert trial["species_results"]["liver_u"]["windows"]["scored"]["windows"] == 5


def test_a_species_that_was_trained_on_stops_the_reading(S, tmp_path, monkeypatch):
    import json

    run = toy(tmp_path, monkeypatch, S)
    from typer.testing import CliRunner

    r = CliRunner().invoke(S.app, [str(tmp_path / "o.json"), "--run", str(run), "--full-sources",
                                   str(tmp_path / "full.json"), "--species-source", "liver_c", "--score-bin", str(BIN),
                                   "--device", "cpu", "--checkpoint", str(run / "checkpoint.pt")])
    assert r.exit_code == 2 and "NOT LEFT OUT WHOLE" in r.output
    o = json.loads((tmp_path / "o.json").read_text())
    assert o["stopped"] == "a species was not left out whole" and not o["left_out_whole"]["clean"]


# ----------------------------------------------- what a reading for a comparison of runs carries (review, 2 Jan)

def test_a_track_whose_name_ends_in_multi_is_secondary_unless_the_tracks_are_named(S):
    rows = [row("liver_u", "gu", t, g) for t, g in KINDS]
    assert S.primary_of(rows) == [True, False, True, False]
    assert S.primary_of([row("liver_u", "gu", "second", "H3K27ac-multi")]) == [False]       # by its target too
    assert S.primary_of(rows, primary=["H3K27ac"]) == [True, False, False, False]
    assert S.primary_of(rows, secondary=["H3K4me3"]) == [True, True, False, True]
    with pytest.raises(ValueError, match="both primary and secondary"):
        S.primary_of(rows, primary=["H3K27ac"], secondary=["H3K27ac"])


def test_a_fixed_relative_is_one_trained_source_per_unseen_species(S):
    both = ["liver_fcat", "liver_mdom"]
    assert S.fixed_relatives(["liver_fcat=liver_clup", "liver_mdom = liver_shar"], both) == {
        "liver_fcat": "liver_clup", "liver_mdom": "liver_shar"}
    assert S.fixed_relatives(None, both) == {}
    for pairs, why in ((["liver_fcat"], "write UNSEEN=TRAINED"), (["liver_fcat="], "write UNSEEN=TRAINED"),
                       (["liver_x=liver_clup"], "is not a --species-source"),
                       (["liver_fcat=liver_clup", "liver_fcat=liver_shar"], "two relatives"),
                       (["liver_fcat=liver_mdom"], "itself a left-out species")):
        with pytest.raises(ValueError, match=why):
            S.fixed_relatives(pairs, both)


def window_file(S, path, x, y, species="liver_u", starts=None, run="a run"):
    """A per-window file from predictions ``x`` ``[windows, tracks, 3, bins]`` and measured ``y``
    ``[windows, tracks, bins]``, as the script writes one."""
    nw, n_k, _, bins = x.shape
    per = np.full((nw, n_k, S.REL + 1, 5), np.nan)
    five = S.T.five(torch.as_tensor(x), torch.as_tensor(y)[:, :, None].expand(-1, -1, 3, -1)).numpy()
    per[:, :, list(S.SAVED_ENTRY)] = five
    starts = list(range(0, nw * 100, 100)) if starts is None else starts
    S.save_windows(path, ["chr1"] * nw, starts, starts, ["training part"] * nw, ["H3K27ac", "H3K27acmulti"][:n_k],
                   [True, False][:n_k], S.window_sums(per, bins), dict(species=species, run=run, step=60000))


def test_the_paired_interval_of_two_runs_over_the_windows_they_share(S, tmp_path):
    rng = np.random.default_rng(0)
    nw, n_k, bins = 60, 2, 12
    y = rng.standard_normal((nw, n_k, bins))
    xa = y[:, :, None] + 0.5 * rng.standard_normal((nw, n_k, 3, bins))           # run A: the better one
    xb = y[:, :, None] + 2.0 * rng.standard_normal((nw, n_k, 3, bins))
    window_file(S, tmp_path / "a.npz", xa, y, run="A")
    window_file(S, tmp_path / "b.npz", xb, y, run="B")
    f = S.read_windows(tmp_path / "a.npz")
    assert list(f["predictions"]) == list(S.SAVED) and tuple(f["sums_order"]) == S.SUMS
    assert f["sums"].shape == (nw, n_k, 3, 6) and (f["sums"][..., 0] == bins).all() and f["meta"]["run"] == "A"
    # a Pearson is made again from the sums of the windows
    direct = lambda x, k, e: float(np.corrcoef(x[:, k, e].ravel(), y[:, k].ravel())[0, 1])   # noqa: E731
    assert S.pearson_of_sums(f["sums"].sum(0))[1, 2] == pytest.approx(direct(xa, 1, 2), abs=1e-9)
    r = S.paired_bootstrap(tmp_path / "a.npz", tmp_path / "b.npz", draws=200, seed=1)
    assert r["windows"] == nw and r["a"]["run"] == "A" and r["b"]["run"] == "B" and r["species"] == "liver_u"
    assert list(r["tracks"]) == ["H3K27ac", "H3K27acmulti"] and r["what_this_can_claim"] == S.WHAT_THIS_CAN_CLAIM
    for k, t in enumerate(r["tracks"].values()):
        assert t["primary"] is (k == 0)
        assert t["a"] == pytest.approx(direct(xa, k, 0), abs=1e-9) and t["b"] == pytest.approx(direct(xb, k, 0), abs=1e-9)
        assert t["difference"] == pytest.approx(t["a"] - t["b"], abs=1e-12)
        assert 0 < t["interval_95"][0] < t["difference"] < t["interval_95"][1]           # A is better, clearly
    assert r == S.paired_bootstrap(tmp_path / "a.npz", tmp_path / "b.npz", draws=200, seed=1)       # seeded
    # a run against itself: no difference, and an interval of no width
    same = S.paired_bootstrap(tmp_path / "a.npz", tmp_path / "a.npz", draws=50)
    assert all(t["difference"] == 0 and t["interval_95"] == [0, 0] for t in same["tracks"].values())
    # each run's own gain over the average of the descriptions, and the difference of the two gains
    g = S.paired_bootstrap(tmp_path / "a.npz", tmp_path / "b.npz", "model", "average_description", draws=50)
    want = (direct(xa, 0, 0) - direct(xa, 0, 1)) - (direct(xb, 0, 0) - direct(xb, 0, 1))
    assert g["tracks"]["H3K27ac"]["difference"] == pytest.approx(want, abs=1e-9) and g["minus"] == "average_description"
    with pytest.raises(ValueError, match="no prediction"):
        S.paired_bootstrap(tmp_path / "a.npz", tmp_path / "b.npz", "the best")
    # refused: other windows (a start moved, a window fewer, another order), another species, another signal
    starts = list(range(0, nw * 100, 100))
    window_file(S, tmp_path / "moved.npz", xb, y, starts=starts[:-1] + [starts[-1] + 1])
    window_file(S, tmp_path / "fewer.npz", xb[:-1], y[:-1])
    window_file(S, tmp_path / "turned.npz", xb, y, starts=starts[::-1])
    for other in ("moved", "fewer", "turned"):
        with pytest.raises(ValueError, match="the window ids differ"):
            S.paired_bootstrap(tmp_path / "a.npz", tmp_path / f"{other}.npz", draws=10)
    window_file(S, tmp_path / "cat.npz", xb, y, species="liver_fcat")
    with pytest.raises(ValueError, match="two species"):
        S.paired_bootstrap(tmp_path / "a.npz", tmp_path / "cat.npz", draws=10)
    window_file(S, tmp_path / "signal.npz", xb, y + 0.1)
    with pytest.raises(ValueError, match="measured sums"):
        S.paired_bootstrap(tmp_path / "a.npz", tmp_path / "signal.npz", draws=10)
    import typer

    with pytest.raises(typer.BadParameter, match="no output is overwritten"):
        window_file(S, tmp_path / "a.npz", xa, y)


def flat(r) -> str:
    """What a call printed, on one line, without the frame an error is drawn in."""
    return " ".join(r.output.replace("│", " ").split())


def test_a_reading_for_a_comparison_of_runs_on_a_toy_model(S, tmp_path, monkeypatch):
    import json

    run = toy(tmp_path, monkeypatch, S)
    ckpt = ["--checkpoint", str(run / "checkpoint.pt"), "--share", "0.5"]
    # a relative that lacks a mark, one that is no trained species, and a track named that is not there
    r = call(S, tmp_path, run, tmp_path / "no.json", "--check-only", "--fixed-relative", "liver_u=liver_c")
    assert r.exit_code != 0 and "liver_c has no drawable track of the mark of H3K4me3" in flat(r)
    r = call(S, tmp_path, run, tmp_path / "no.json", "--check-only", "--fixed-relative", "liver_u=liver_x")
    assert r.exit_code != 0 and "liver_x is not a trained liver species of the run" in flat(r)
    r = call(S, tmp_path, run, tmp_path / "no.json", "--check-only", "--primary-track", "H3K9me3")
    assert r.exit_code != 0 and "no scored track is named" in flat(r)
    assert not (tmp_path / "no.json").exists()
    # the check alone already says what the reading will be
    r = call(S, tmp_path, run, tmp_path / "check.json", "--check-only", "--fixed-relative", "liver_u=liver_b")
    assert r.exit_code == 0 and "fixed relative: liver_b" in r.output, r.output
    check = json.loads((tmp_path / "check.json").read_text())
    assert check["reading"]["fixed_relative"] == {"liver_u": "liver_b"} and check["reading"]["step"] is None
    assert check["what_this_can_claim"] == S.WHAT_THIS_CAN_CLAIM

    r = call(S, tmp_path, run, tmp_path / "out.json", *ckpt, "--fixed-relative", "liver_u=liver_b", "--seed", "3",
             "--expect-step", "7", "--readout", "pooled")
    assert r.exit_code == 0, r.output
    o = json.loads((tmp_path / "out.json").read_text())
    said = flat(r)
    # 1. the record of the reading
    rd = o["reading"]
    assert rd["run"] == str(run) and rd["step"] == 7 and rd["step_expected"] == 7 and rd["step_is_the_expected"] is True
    assert rd["readout"] == "pooled" and "one ridge per mark" in rd["readout_in_words"] and "pooled" in rd["readout_in_words"]
    assert rd["seed"] == 3 and rd["split"]["liver_u"]["file"].endswith("split.u8") and rd["split"]["liver_u"]["seed"] == 3
    assert rd["split"]["liver_u"]["share_kept_apart"] == 0.5
    assert rd["primary_tracks"] == {"liver_u": ["H3K27ac", "H3K4me3"]}
    assert rd["secondary_tracks"] == {"liver_u": ["H3K27acmulti", "H3K4me3multi"]} and "multi" in rd["primary_rule"]
    assert rd["fixed_relative"] == {"liver_u": "liver_b"} and "held fixed" in rd["test_dna"]
    # a toy run has a predictor per genome: said as the one departure, and in the note of what may be claimed
    assert len(rd["departures_from_the_reviewed_reading"]) == 1
    assert "transfer by an ensemble of trained species" in rd["departures_from_the_reviewed_reading"][0]
    assert "PRIMARY tracks" in said and "SECONDARY tracks (reported apart" in said
    assert said.index("PRIMARY tracks") < said.index("H3K4me3 (H3K4me3; primary") < said.index("SECONDARY tracks")
    assert said.index("SECONDARY tracks") < said.index("H3K27acmulti (H3K27ac-multi; secondary")
    # 5. what the reading can claim, in the output and printed
    claim = o["what_this_can_claim"]
    assert claim == S.WHAT_THIS_CAN_CLAIM and f"what this can claim: {claim}" in said
    for words in ("tests the value of the matching description", "two whole recipes", "No claim reaches beyond",
                  "'transfer by an ensemble of trained species'"):
        assert words in claim
    res = o["species_results"]["liver_u"]
    assert res["fixed_relative"] == "liver_b" and res["primary_tracks"] == ["H3K27ac", "H3K4me3"]
    tracks = res[S.T.NO_FIT]["tracks"]
    assert o["score"]["fixed_relative_entry"] == S.REL_OWN and o["score"]["comparators"][S.ENT[2]] == S.SELECTED
    for name, t in tracks.items():
        assert t["primary"] is (not name.endswith("multi"))
        # 2. the model against the average over the descriptions and against the fixed relative, both fixed before
        assert list(t["scores"]) == S.ENT[:5] + [S.REL_OWN]
        fixed = t["comparators_fixed_in_advance"]
        avg, rel = fixed["average_over_trained_species_descriptions"], fixed["fixed_relative"]
        model = t["scores"][S.ENT[0]]["pearson"]
        assert avg["entry"] == S.ENT[1] and avg["pearson"] == t["scores"][S.ENT[1]]["pearson"]
        assert avg["trained_species"] == sorted(t["by_predictor"]) and avg["model_pearson"] == model
        assert avg["model_minus_it"] == pytest.approx(model - avg["pearson"], abs=1e-12)
        assert avg["model_minus_it"] == t["differences"][f"{S.ENT[0]} MINUS {S.ENT[1]}"]["difference"]
        assert rel["source"] == "liver_b" and rel["pearson"] == t["scores"][S.REL_OWN]["pearson"]
        assert rel["pearson"] == pytest.approx(t["by_predictor"]["liver_b"]["own_description"], abs=1e-6)
        d = t["differences"][f"{S.ENT[0]} MINUS {S.REL_OWN}"]
        assert d["difference"] == rel["model_minus_it"] and d["interval_95"] == rel["model_minus_it_interval_95"]
        assert d["comparator"] == S.FIXED
        # 3. the best single trained species: kept, and marked as selected with target data
        sel = t["comparator_selected_with_target_data"]
        assert sel["source"] == t["best_single_trained_species"] and "selected with target data" in sel["selected_with"]
        assert sel["pearson"] == t["scores"][S.ENT[2]]["pearson"]
        assert t["best_single_trained_species_is"].startswith(S.SELECTED)
        how = {e: v["comparator"] for e, v in t["scores"].items()}
        assert how == {S.ENT[0]: S.MODEL, S.ENT[1]: S.FIXED, S.ENT[2]: S.SELECTED, S.ENT[3]: S.SELECTED,
                       S.ENT[4]: S.FIXED, S.REL_OWN: S.FIXED}
        assert t["differences"][f"{S.ENT[3]} MINUS {S.ENT[2]}"]["comparator"] == S.SELECTED
    assert said.index("FIXED IN ADVANCE") < said.index(S.REL_OWN) < said.index("SELECTED WITH TARGET DATA")
    assert said.index("SELECTED WITH TARGET DATA") < said.index(S.ENT[2], said.index("SELECTED WITH TARGET DATA"))
    assert said.count("SELECTED WITH TARGET DATA") == 4 and said.count("FIXED IN ADVANCE") == 4
    # 4. the per-window file: named in the output, its windows the scored ones, every Pearson made again from it
    pw = res["per_window_file"]
    assert pw["file"] == str(tmp_path / "out.liver_u.windows.npz") == rd["per_window_files"]["liver_u"]
    f = S.read_windows(pw["file"])
    nw = res["windows"]["scored"]["windows"]
    assert pw["windows"] == nw == len(f["contig"]) and set(f["contig"]) == {"chr1"}
    assert len(set(f["start"].tolist())) == nw and (f["start"] % WINDOW == 0).all() and (f["start"] == f["offset"]).all()
    assert sorted(set(f["part"])) == ["held-out part", "training part"] and (f["part"] == "held-out part").sum() == 7
    assert list(f["tracks"]) == list(tracks) and f["primary"].tolist() == [True, False, True, False]
    assert f["meta"]["species"] == "liver_u" and f["meta"]["step"] == 7 and f["meta"]["fixed_relative"] == "liver_b"
    again = S.pearson_of_sums(f["sums"].sum(0))                                               # [tracks, 3]
    for k, t in enumerate(tracks.values()):
        for j, ent in enumerate((S.ENT[0], S.ENT[1], S.REL_OWN)):
            assert again[k, j] == pytest.approx(t["scores"][ent]["pearson"], abs=1e-9)
    assert np.allclose(f["sums"][:, :, 0][..., [2, 4]], f["sums"][:, :, 2][..., [2, 4]])     # one measured signal
    same = S.paired_bootstrap(pw["file"], pw["file"], draws=20)
    assert same["windows"] == nw and all(t["difference"] == 0 for t in same["tracks"].values())
    # neither file is overwritten: the json is new here, the windows are not
    (tmp_path / "out.json").rename(tmp_path / "moved.json")
    r = call(S, tmp_path, run, tmp_path / "out.json", *ckpt)
    assert r.exit_code != 0 and "windows.npz exists" in flat(r)

    # without a relative, at another step than the expected, with the tracks named and a readout per predictor
    r = call(S, tmp_path, run, tmp_path / "plain.json", *ckpt, "--secondary-track", "H3K4me3",
             "--max-test-windows", "6")
    assert r.exit_code == 0, r.output
    assert "NOT THE EXPECTED STEP: the checkpoint is at step 7, expected 60000" in flat(r)
    p = json.loads((tmp_path / "plain.json").read_text())
    rd = p["reading"]
    assert rd["step_expected"] == 60000 and rd["step_is_the_expected"] is False and rd["fixed_relative"] == {"liver_u": None}
    assert rd["primary_tracks"] == {"liver_u": ["H3K27ac", "H3K27acmulti", "H3K4me3multi"]}
    assert rd["secondary_tracks"] == {"liver_u": ["H3K4me3"]} and "--secondary-track" in rd["primary_rule"]
    assert len(rd["departures_from_the_reviewed_reading"]) == 5       # step, readout, no relative, trial, predictors
    t = p["species_results"]["liver_u"][S.T.NO_FIT]["tracks"]["H3K27ac"]
    assert list(t["scores"]) == S.ENT[:5] and t["comparators_fixed_in_advance"]["fixed_relative"] is None
    assert p["score"]["fixed_relative_entry"] is None
    f = S.read_windows(p["species_results"]["liver_u"]["per_window_file"]["file"])
    assert len(f["contig"]) == 6 and np.isnan(f["sums"][:, :, 2][..., [1, 3, 5]]).all() and np.isfinite(f["sums"][:, :, :2]).all()
    r = call(S, tmp_path, run, tmp_path / "both.json", "--check-only", "--primary-track", "H3K27ac",
             "--secondary-track", "H3K4me3")
    assert r.exit_code != 0 and "give one of the two" in flat(r)
