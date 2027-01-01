"""Described tracks (``kron_dna.jtrack``, DECISIONS D48 step 1): a track named by its description (assay, tissue,
strand, species), the track encoder's first layer computed from the descriptions of the tracks drawn for a window,
the draw itself, the predictor told what was drawn, the checkpoint with its vocabulary, and one new tissue vector
fitted with everything else frozen. CPU only, small tensors; the option is off by default and the old path is
compared weight for weight."""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from kron_dna import jtrack as J

from test_kron_dna_jtrack import fake_store

COLUMNS = ["list_source", "genome", "store_key", "store", "bin", "channel", "track", "masked", "assay", "target",
           "strand", "biosample_term", "biosample_term_id"]
TISSUES = [("liver", "UBERON:1"), ("heart", "UBERON:2"), ("K562", "EFO:3"), ("spleen", "")]


def rows_of(source: str, genome: str, store: str, channels: int, seed: int, masked=(), folder: str | None = None,
            assays=("DNase-seq", "CAGE", "ChIP-seq")) -> list[dict]:
    """A store's label rows as ``column_labels.py`` writes them: tissues and assays in turn, the odd channels of
    a CAGE track on the minus strand."""
    rng = np.random.default_rng(seed)
    out = []
    for ch in range(channels):
        name, term = TISSUES[int(rng.integers(len(TISSUES)))]
        assay = assays[ch % len(assays)]
        out.append(dict(list_source=source, genome=genome, store_key=store, store=folder or f"{store}-folder", bin=8,
                        channel=ch, track=f"{store}-c{ch}", masked=int(ch in masked), assay=assay, target="",
                        strand=("plus", "minus")[ch % 2] if assay == "CAGE" else "", biosample_term=name,
                        biosample_term_id=term))
    return out


def write_table(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return path


def small(tmp_path, masked=(3, 4, 10)):
    """A human source of two stores (40 and 24 channels) and a mouse source of one, and their label table."""
    rows = (rows_of("human", "hg38", "a", 40, 0, masked) + rows_of("human", "hg38", "b", 24, 1)
            + rows_of("mouse", "mm39", "a", 16, 2))
    labels = J.read_track_labels(write_table(tmp_path / "labels.tsv", rows))
    vocab = J.TrackVocab.build(rows)
    human = J.DescribedTracks(["a", "b"], [40, 24], [1, 1], {k[1]: v for k, v in labels.items() if k[0] == "human"},
                              vocab)
    return rows, labels, vocab, human


def config(n: int, **more) -> J.JTrackConfig:
    return J.JTrackConfig(**{**dict(channels=[n], d_dna=12, d_z=6, track_width=16, track_layers=1, pred_layers=0,
                                    desc_width=8, desc_fields=list(J.DESCRIBED_FIELDS)), **more})


# ------------------------------------------------------------------------------------------------------ vocabulary

def test_the_vocabulary_is_built_from_the_table_s_tracks_that_are_not_held_out(tmp_path):
    rows = [dict(list_source="s", genome="hg38", store_key="a", store="f", channel=0, track="t0", masked=0,
                 assay="CAGE", strand="plus", biosample_term="Liver", biosample_term_id="UBERON:1"),
            dict(list_source="s", genome="hg38", store_key="a", store="f", channel=1, track="t1", masked=0,
                 assay="CAGE", strand="minus", biosample_term="Adipose - Subcutaneous", biosample_term_id=""),
            dict(list_source="s", genome="hg38", store_key="a", store="f", channel=2, track="t2", masked=1,
                 assay="ATAC-seq", strand="", biosample_term="kidney", biosample_term_id="UBERON:9"),
            dict(list_source="s", genome="mm39", store_key="b", store="g", channel=0, track="u0", masked=0,
                 assay="", strand="", biosample_term="", biosample_term_id="")]
    labels = J.read_track_labels(write_table(tmp_path / "t.tsv", rows))
    assert sorted(labels) == [("s", "a"), ("s", "b")] and [r["track"] for r in labels[("s", "a")]] == ["t0", "t1", "t2"]
    v = J.TrackVocab.build(r for rs in labels.values() for r in rs)
    assert v.fields == list(J.DESCRIBED_FIELDS)
    assert v.keys["assay"] == ["unknown", "CAGE"]                        # ATAC-seq is on a held-out track alone
    # the ontology id where the table has one, else the name in lower case; the held-out kidney has no vector
    assert v.keys["tissue"] == ["unknown", "UBERON:1", "adipose - subcutaneous"]
    assert v.keys["strand"] == ["unknown", "minus", "plus", "unstranded"]
    assert v.keys["species"] == ["unknown", "hg38", "mm39"]              # the genome column
    assert v.index(labels[("s", "a")][0]) == [1, 1, 2, 1]
    assert v.index(labels[("s", "a")][2]) == [0, 0, 3, 1]                # held out: unknown assay and tissue
    assert v.index(labels[("s", "b")][0]) == [0, 0, 3, 2]                # empty cells: unknown, and unstranded
    assert v.sizes() == dict(assay=2, tissue=3, strand=4, species=3)
    again = J.TrackVocab.from_dict(v.to_dict())
    assert again.to_dict() == v.to_dict() and again.at == v.at
    # a later table with a value this vocabulary has no vector for is seen
    later = rows + [dict(rows[0], channel=3, track="t3", biosample_term_id="UBERON:77", assay="PRO-cap")]
    assert v.missing(later) == dict(assay=["PRO-cap"], tissue=["UBERON:77"]) and v.missing(rows) == {}
    with_target = J.TrackVocab.build([dict(rows[0], target="CTCF")], ["assay", "target"])
    assert with_target.keys["target"] == ["unknown", "CTCF"]


def test_a_table_whose_rows_do_not_number_a_store_s_channels_is_refused(tmp_path):
    rows = rows_of("s", "hg38", "a", 4, 0)
    rows[2]["channel"] = 7
    with pytest.raises(ValueError, match="do not number its channels"):
        J.read_track_labels(write_table(tmp_path / "t.tsv", rows))
    with pytest.raises(ValueError, match="unknown"):
        J.TrackVocab(["assay"], dict(assay=["CAGE", "unknown"]))


# ------------------------------------------------------------------------------------------------- tracks and draws

def test_a_source_s_tracks_map_to_the_table_s_columns_with_their_sub_bins():
    """A store read finer than the cell gives a track one column per sub-bin (sub-bin after sub-bin, each all
    channels): the drawn columns are the table's own, and a track's sub-bins share its weight."""
    fine, coarse = fake_store(256, 3, 32, 0), fake_store(128, 2, 64, 1)
    t = J.TrackTable({"fine": fine, "coarse": coarse}, cell=64, finest=32)
    assert (t.subs, t.features, t.n) == ([2, 1], [6, 2], 8)
    rows = rows_of("s", "hg38", "fine", 3, 0, masked=(1,), folder="") + rows_of("s", "hg38", "coarse", 2, 1, folder="")
    for r in rows:                      # the stores' own ids, and their own bins: the same id at two bins is two tracks
        r["track"], r["bin"] = r["track"].split("-", 1)[1], 32 if r["store_key"] == "fine" else 64
    vocab = J.TrackVocab.build(rows)
    labels = {("s", "fine"): rows[:3], ("s", "coarse"): rows[3:]}
    d = J.described_tracks("s", t, labels, vocab)
    assert d.first.tolist() == [0, 1, 2, 6, 7] and d.sub.tolist() == [2, 2, 2, 1, 1] and d.width == 2
    assert d.eligible.tolist() == [True, False, True, True, True]
    index, sub, weight = d.columns()
    assert sub.tolist() == [0, 0, 0, 1, 1, 1, 0, 0]
    assert weight.tolist() == [0.5, 0.0, 0.5, 0.5, 0.0, 0.5, 1.0, 1.0]         # the held-out track: no weight
    assert (index[0] == index[3]).all() and (index[2] == index[5]).all() and (index[0] == vocab.index(rows[0])).all()
    x, cov = t.read(0, 512)
    xk, picked, ok = d.take(x, cov, np.array([2, 3]), 3)
    assert xk.shape == (8, 6) and picked.tolist() == [2, 5, 6, 0, 0, 0] and ok.tolist() == [True] * 3 + [False] * 3
    np.testing.assert_array_equal(xk[:, :3], x[:, [2, 5, 6]])
    assert not xk[:, 3:].any()
    with pytest.raises(ValueError, match="room of 1"):
        d.take(x, cov, np.array([0, 2, 3]), 1)
    # a table made for another order of the store's channels, or another folder, describes other tracks: refused
    swapped = {("s", "fine"): [dict(rows[1], channel=0), dict(rows[0], channel=1), rows[2]], ("s", "coarse"): rows[3:]}
    with pytest.raises(ValueError, match="other tracks than the store"):
        J.described_tracks("s", t, swapped, vocab)
    fine.path = "/somewhere/fine-v2"
    with pytest.raises(ValueError, match="made for the store"):
        J.described_tracks("s", t, {("s", "fine"): [dict(r, store="fine-v1") for r in rows[:3]]}, vocab)
    # a store with no row keeps no description and is never drawn
    only = J.described_tracks("s", t, {("s", "coarse"): rows[3:]}, vocab)
    assert only.described.tolist() == [False] * 3 + [True] * 2 and only.width == 1
    assert set(only.draw(np.random.default_rng(0), 5, 0.0)) == {3, 4}


def test_held_out_tracks_are_never_drawn_and_a_draw_stays_among_the_covered(tmp_path):
    rows, labels, vocab, human = small(tmp_path)
    held = {3, 4, 10}
    assert set(np.flatnonzero(human.masked)) == held and int(human.eligible.sum()) == 61
    rng = np.random.default_rng(0)
    seen = set()
    for focused in (0.0, 0.5, 1.0):
        for _ in range(300):
            t = human.draw(rng, 16, focused)
            assert len(t) <= 16 and len(set(t)) == len(t) and (np.diff(t) > 0).all()
            seen |= set(t.tolist())
    assert not seen & held and seen == set(range(64)) - held           # every other track comes up
    covered = np.zeros(64, dtype=bool)
    covered[[3, 4, 5, 6, 7, 50]] = True                                 # two of the covered ones are held out
    for _ in range(100):
        assert set(human.draw(rng, 16, 0.5, covered)) <= {5, 6, 7, 50}
    assert human.draw(rng, 16, 0.0, covered).tolist() == [5, 6, 7, 50]   # fewer than asked: all of them
    assert len(human.draw(rng, 16, 0.5, np.zeros(64, dtype=bool))) == 0   # nothing measured: nothing drawn


def test_a_focused_draw_shares_one_tissue_or_one_assay_and_a_uniform_one_does_not(tmp_path):
    rows, labels, vocab, human = small(tmp_path)
    rng = np.random.default_rng(1)
    tissue, assay = vocab.fields.index("tissue"), vocab.fields.index("assay")
    by = {"tissue": 0, "assay": 0}
    for _ in range(400):
        t = human.draw(rng, 8, 1.0)
        one_tissue = len(set(human.index[t, tissue])) == 1
        one_assay = len(set(human.index[t, assay])) == 1
        assert (one_tissue or one_assay) and len(t) >= 2                # a value two tracks or more share
        assert not (human.index[t, tissue] == 0).all() or one_assay     # "unknown" is no tissue to share
        by["tissue"] += one_tissue and not one_assay
        by["assay"] += one_assay and not one_tissue
    assert by["tissue"] > 100 and by["assay"] > 100                     # the field is picked at random
    mixed = [human.draw(rng, 8, 0.0) for _ in range(50)]
    assert all(len(set(human.index[t, tissue])) > 1 and len(set(human.index[t, assay])) > 1 for t in mixed)
    # a source where no two tracks share a value falls back to a uniform draw
    lone = [dict(r, biosample_term_id=f"T:{i}", assay=f"assay{i}") for i, r in enumerate(rows_of("s", "hg38", "a", 6, 0))]
    alone = J.DescribedTracks(["a"], [6], [1], {"a": lone}, J.TrackVocab.build(lone))
    assert len(alone.draw(rng, 4, 1.0)) == 4


def test_draws_are_the_same_for_the_same_seed_and_differ_for_another(tmp_path):
    rows, labels, vocab, human = small(tmp_path)
    run = lambda seed: [human.draw(g, 8, 0.5).tolist() for g in [np.random.default_rng([seed, 0, 1])] for _ in range(40)]  # noqa: E731
    assert run(5) == run(5) and run(5) != run(6)


# ----------------------------------------------------------------------------------------------------- first layer

def first_of(vocab, hidden=16, out=16, width=8, subs=1) -> J.DescribedInput:
    return J.DescribedInput(vocab, width, out, hidden, subs)


def test_the_first_layer_s_shape_and_its_scale_beside_the_old_first_layer(tmp_path):
    """One track with unit-variance values gives the spread the old ``nn.Linear(columns, width)`` gives on
    unit-variance columns at its start (1 / sqrt(3) per unit). Tracks that agree keep that spread whatever their
    number, so the output does not grow with the number drawn; independent tracks average out and stay below it;
    :meth:`scale_to_` brings a measured spread to the target exactly."""
    rows, labels, vocab, human = small(tmp_path)
    torch.manual_seed(0)
    spread = J.unit_spread
    old = spread(nn.Linear(500, 256)(torch.randn(1, 4096, 500)))
    assert abs(old - J.FIRST_STD) < 0.03
    for hidden in (0, 64):                                             # the linear map and the two-layer one
        first = J.DescribedInput(vocab, 32, 256, hidden)
        index = torch.as_tensor(human.index[human.eligible][:48]).unsqueeze(0)       # [1, 48, fields]
        sub, one = torch.zeros(1, 48, dtype=torch.long), torch.ones(1, 48)
        x = torch.randn(1, 4096, 48)
        h = first(x, index, sub, one)
        assert h.shape == (1, 4096, 256)
        single = np.sqrt(np.mean([spread(first(x[..., k:k + 1], index[:, k:k + 1], sub[:, :1], one[:, :1])) ** 2 for k in range(48)]))
        assert abs(single - J.FIRST_STD) < 0.15 * J.FIRST_STD, (hidden, single)
        same = index[:, :1].expand(1, 48, -1)                          # one description, one signal: tracks agree
        agree = x[..., :1].expand(-1, -1, 48)
        s4, s48 = spread(first(agree[..., :4], same[:, :4], sub[:, :4], one[:, :4])), spread(first(agree, same, sub, one))
        assert abs(s4 - s48) < 1e-4 and abs(s48 - spread(first(x[..., :1], index[:, :1], sub[:, :1], one[:, :1]))) < 1e-4
        apart = spread(h)                                              # independent values: below one track's
        assert apart < 0.75 * single and apart > single / np.sqrt(48) * 0.9
        f = first.scale_to_(apart)
        assert abs(spread(first(x, index, sub, one)) - J.FIRST_STD) < 1e-4 and f > 1.0


def test_the_first_layer_averages_over_the_covered_tracks_alone(tmp_path):
    rows, labels, vocab, human = small(tmp_path)
    torch.manual_seed(0)
    first = first_of(vocab)
    with torch.no_grad():
        first.bias.normal_()
    index = torch.as_tensor(human.index[:5]).unsqueeze(0)
    sub = torch.zeros(1, 5, dtype=torch.long)
    x = torch.randn(1, 7, 5)
    weight = torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0]])
    h = first(x, index, sub, weight)
    w = first.map(first.describe(index[0]))                            # [5, out]: each track's weight
    by_hand = sum(x[0, :, k:k + 1] * w[k] for k in (0, 1, 3)) / 3 + first.bias
    assert torch.allclose(h[0], by_hand, atol=1e-5)
    x2 = x.clone()
    x2[..., [2, 4]] += 100.0                                           # what an uncovered track holds is not read
    assert torch.equal(first(x2, index, sub, weight), h)
    none = first(x, index, sub, torch.zeros(1, 5))                     # nothing covered: the bias, no division by 0
    assert torch.allclose(none, first.bias.expand(1, 7, -1))
    # two sub-bins of one track weigh as one track: the mean is over tracks, whatever their resolution
    halves = torch.tensor([[0.5, 0.5, 1.0, 0.0, 0.0]])
    pair = index[:, [0, 0, 1, 3, 4]]
    got = first(x, pair, sub, halves)
    want = ((x[0, :, 0:1] + x[0, :, 1:2]) / 2 * w[0] + x[0, :, 2:3] * w[1]) / 2 + first.bias
    assert torch.allclose(got[0], want, atol=1e-5)
    # the summary the predictor is asked with has the same weights, and no sub-bin
    asked = first.asked(index, weight)
    assert asked.shape == (1, 8)
    assert torch.allclose(asked[0], first.ask(first.describe(index[0]))[[0, 1, 3]].mean(0), atol=1e-6)
    assert not first.asked(index, torch.zeros(1, 5)).any()


def two_tracks_that_differ_in_assay_and_tissue(vocab, human) -> torch.Tensor:
    """``[1, 2, fields]``: the vocabulary indices of two of the source's tracks, neither field shared."""
    fa, ft = vocab.fields.index("assay"), vocab.fields.index("tissue")
    idx = np.asarray(human.index)
    a, b = next((a, b) for a in range(len(idx)) for b in range(len(idx))
                if idx[a, fa] != idx[b, fa] and idx[a, ft] != idx[b, ft] and min(idx[a, ft], idx[b, ft]) > 0)
    return torch.as_tensor(idx[[a, b]]).unsqueeze(0)


def test_the_summary_holds_which_assay_went_with_which_tissue(tmp_path):
    """Two drawn tracks, assay and tissue both different; then the same two with their tissues swapped. A
    description is a sum over fields, so the mean of the descriptions is the same for both pairs (the summary
    before); the mean of a nonlinear map of each description is not."""
    rows, labels, vocab, human = small(tmp_path)
    torch.manual_seed(0)
    first = first_of(vocab)
    index = two_tracks_that_differ_in_assay_and_tissue(vocab, human)
    ft = vocab.fields.index("tissue")
    swapped = index.clone()
    swapped[0, :, ft] = index[0, [1, 0], ft]
    assert not torch.equal(swapped, index)
    both = torch.ones(1, 2)
    assert torch.allclose(first.describe(index).mean(1), first.describe(swapped).mean(1), atol=1e-6)   # the flaw
    assert not torch.allclose(first.asked(index, both), first.asked(swapped, both), atol=1e-4)
    for hidden in (0, 16):                                 # a linear first layer keeps a nonlinear summary
        other = first_of(vocab, hidden=hidden)
        assert not torch.allclose(other.asked(index, both), other.asked(swapped, both), atol=1e-4)


def test_the_summary_does_not_depend_on_the_order_of_the_tracks(tmp_path):
    rows, labels, vocab, human = small(tmp_path)
    torch.manual_seed(0)
    first = first_of(vocab)
    index = torch.as_tensor(human.index[:6]).unsqueeze(0)
    weight = torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.5, 0.5]])
    order = torch.tensor([4, 2, 0, 5, 3, 1])
    assert not torch.equal(index[:, order], index)
    assert torch.allclose(first.asked(index[:, order], weight[:, order]), first.asked(index, weight), atol=1e-6)


def test_a_sub_bin_s_vector_starts_at_zero_and_then_tells_the_sub_bins_apart(tmp_path):
    rows, labels, vocab, human = small(tmp_path)
    torch.manual_seed(0)
    first = first_of(vocab, subs=2)
    index = torch.as_tensor(human.index[:2]).unsqueeze(0)
    x, one = torch.randn(1, 5, 2), torch.ones(1, 2)
    a, b = first(x, index, torch.tensor([[0, 0]]), one), first(x, index, torch.tensor([[0, 1]]), one)
    assert torch.equal(a, b)
    with torch.no_grad():
        first.sub.weight[1].normal_()
    assert not torch.allclose(first(x, index, torch.tensor([[0, 1]]), one), a)


def test_the_running_statistics_follow_the_drawn_covered_columns_alone():
    torch.manual_seed(0)
    norm = J.RunningNorm(6, momentum=0.5)
    norm.calibrate(torch.randn(64, 6) * 2 + 1)
    mean0, var0 = norm.mean.clone(), norm.var.clone()
    x = torch.randn(2, 16, 3) + 5
    cols = torch.tensor([[0, 2, 4], [2, 5, 0]])
    ok = torch.tensor([[True, True, False], [True, True, False]])
    out = norm.eval().drawn(x, cols, ok)
    assert torch.equal(norm.mean, mean0)                                # evaluation: the statistics stand
    assert torch.allclose(out, (x - mean0[cols].unsqueeze(1)) / torch.sqrt(var0[cols].unsqueeze(1) + 1e-4))
    norm.train().drawn(x, cols, ok)
    moved = (norm.mean != mean0)
    assert moved.tolist() == [True, False, True, False, False, True]    # column 4 and row 2's column 0: not ok
    assert torch.allclose(norm.mean[5], torch.lerp(mean0[5], x[1, :, 1].mean(), torch.tensor(0.5)))
    assert torch.allclose(norm.var[0], torch.lerp(var0[0], x[0, :, 0].var(), torch.tensor(0.5)))


# --------------------------------------------------------------------------------------------------------- encoder

def described_encoder(tmp_path, **more):
    rows, labels, vocab, human = small(tmp_path)
    torch.manual_seed(0)
    c = config(64, **more)
    trk, first = J.TrackEncoder(c), first_of(vocab)
    trk.describe(*human.columns())
    trk.inorm.calibrate(trk.features(torch.rand(4, 32, 64) * 3))
    return c, trk, first, human


def test_the_described_encoder_reads_the_drawn_columns_as_the_table_s_and_has_no_map_of_all_channels(tmp_path):
    c, trk, first, human = described_encoder(tmp_path)
    assert not hasattr(trk, "inp") and trk.described
    assert {n.split(".")[0] for n, _ in trk.named_parameters()} == {"blocks", "out_norm", "out"}
    assert {"desc_index", "desc_sub", "desc_weight"} <= set(trk.state_dict())          # saved with the weights
    rng = np.random.default_rng(0)
    full = (np.random.default_rng(1).random((2, 32, 64)) * 3).astype(np.float32)
    cov = np.ones(64, dtype=bool)
    cov[[0, 1, 2]] = False
    got = [human.take(full[b], cov, human.draw(rng, 8, 0.5, cov), 8) for b in range(2)]
    x, picked, ok = (torch.from_numpy(np.stack([g[i] for g in got])) for i in range(3))
    trk.eval()
    h, z = trk(x, ok, drawn=picked, first=first)
    assert h.shape == (2, 32, 16) and z.shape == (2, 32, 6)
    # the drawn columns are normalised as the whole table's are
    whole = trk.normalised(torch.from_numpy(full))
    assert torch.allclose(trk.drawn_normalised(x, picked, ok), torch.gather(whole, 2, picked.unsqueeze(1).expand(-1, 32, -1)))
    # what a padded or uncovered column holds does not reach the state
    x2 = x.clone()
    x2[~ok.unsqueeze(1).expand_as(x)] = 50.0
    assert torch.equal(trk(x2, ok, drawn=picked, first=first)[1], z)
    x3 = x.clone()
    x3[0, :, 0] += 1.0
    assert not torch.allclose(trk(x3, ok, drawn=picked, first=first)[1][0], z[0])
    with pytest.raises(ValueError, match="needs the drawn columns"):
        trk(x, ok)
    for kind in ("fixed", "core"):
        with pytest.raises(ValueError, match="conv or kronlstm"):
            J.TrackEncoder(config(64, track_kind=kind))


def test_the_described_kronlstm_encoder_runs_its_own_blocks_on_the_described_first_layer(tmp_path, monkeypatch):
    import kron_core.blocks
    from kron_core.testing import CausalMixer

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)      # the CPU stand-in, as the model tests'
    c, trk, first, human = described_encoder(tmp_path, track_kind="kronlstm", track_width=32, track_heads=2)
    first = first_of(human.vocab, out=32)
    assert not hasattr(trk, "inp")
    t = human.draw(np.random.default_rng(0), 8, 0.0)
    x, picked, ok = (torch.from_numpy(a).unsqueeze(0) for a in
                     human.take(np.random.default_rng(1).random((10, 64)).astype(np.float32), np.ones(64, bool), t, 8))
    h, z = trk.eval()(x, ok, drawn=picked, first=first)
    assert h.shape == (1, 10, 32) and z.shape == (1, 10, 6)


# ------------------------------------------------------------------------------------------------------- predictor

def test_the_predictor_is_asked_only_with_the_option_on_and_starts_as_the_one_that_is_not():
    torch.manual_seed(0)
    off = J.Predictor(config(4, desc_width=0, desc_fields=[]))
    h, a, b = torch.randn(2, 9, 12), torch.randn(2, 8), torch.randn(2, 8)
    assert {n for n, _ in off.named_parameters()} == {"net.0.weight", "net.0.bias"}   # --pred-layers 0: one linear map
    assert torch.equal(off(h), off.net(h)) and torch.equal(off(h, a), off(h)) and torch.equal(off(h, b), off(h))
    on = J.Predictor(config(4))
    assert {n.split(".")[0] for n, _ in on.named_parameters()} == {"net", "ask_in", "ask_out"}
    assert torch.equal(on(h, a), on.net(h)) and torch.equal(on(h, a), on(h, b))        # the gates start at zero
    with pytest.raises(ValueError, match="mean description"):
        on(h)
    with torch.no_grad():
        on.ask_in.weight.normal_(std=0.3)
        on.ask_out.weight.normal_(std=0.3)
    za, zb = on(h, a), on(h, b)
    assert za.shape == (2, 9, 6) and not torch.allclose(za, zb) and not torch.allclose(za, on.net(h))
    by_hand = on.net(h * (1 + torch.tanh(on.ask_in(a))).unsqueeze(1))
    scale, shift = on.ask_out(a).chunk(2, -1)
    assert torch.allclose(za, by_hand * (1 + torch.tanh(scale)).unsqueeze(1) + shift.unsqueeze(1), atol=1e-6)
    mixed = on(h, torch.stack([a[0], b[1]]))                            # each window is asked on its own
    assert torch.allclose(mixed[0], za[0]) and torch.allclose(mixed[1], zb[1])
    # the gradient reaches the description through the predictor from the first step, though the gates are zero
    fresh, asked = J.Predictor(config(4)), a.clone().requires_grad_(True)
    fresh(h, asked).pow(2).sum().backward()
    assert fresh.ask_in.weight.grad.abs().sum() > 0 and fresh.ask_out.weight.grad.abs().sum() > 0


def test_the_predictor_s_gates_are_bounded_whatever_it_is_asked_with():
    """Each gate is ``1 + tanh``: between 0 and 2. With a huge summary the output stays finite, and what the
    gates multiply (the output less its additive shift) is at most 2 x 2 times what the widest-open gates of a
    linear predictor could give: the predictor's map of the DNA state's absolute values, doubled twice."""
    torch.manual_seed(0)
    p = J.Predictor(config(4))
    with torch.no_grad():
        p.ask_in.weight.normal_(std=0.3)
        p.ask_out.weight.normal_(std=0.3)
    h = torch.randn(2, 9, 12)
    lin = p.net[0]
    bound = 2 * (2 * h.abs() @ lin.weight.abs().T + lin.bias.abs()) + 1e-4
    for size in (1.0, 1e3, 1e6, 1e12):
        a = size * torch.randn(2, 8)
        z = p(h, a)
        shift = p.ask_out(a).chunk(2, -1)[1].unsqueeze(1)
        assert torch.isfinite(z).all()
        assert ((z - shift).abs() <= bound + 1e-6 * shift.abs()).all()      # the shift's size, for rounding
        assert (1 + torch.tanh(p.ask_in(a))).min() >= 0 and (1 + torch.tanh(p.ask_in(a))).max() <= 2
    fresh = J.Predictor(config(4))                                          # and still the identity at the start
    assert torch.equal(fresh(h, 1e6 * torch.randn(2, 8)), fresh.net(h))


def test_the_kronlstm_predictor_is_asked_at_its_input_and_output_too(monkeypatch):
    import kron_core.blocks
    from kron_core.testing import CausalMixer

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    torch.manual_seed(0)
    p = J.Predictor(config(4, pred_kind="kronlstm", pred_width=32, pred_blocks=1, pred_heads=2)).eval()
    h, a = torch.randn(1, 6, 12), torch.randn(1, 8)
    z0 = p(h, a)
    with torch.no_grad():
        p.ask_in.weight.normal_(std=0.3)
    assert z0.shape == (1, 6, 6) and not torch.allclose(p(h, a), z0)


# ------------------------------------------------------------------------------------------------- off by default

def test_with_the_option_off_the_encoder_and_the_predictor_are_the_old_ones_weight_for_weight():
    """The same seed gives the same weights and the same output as the old path built by hand (a linear map of
    all channels, the residual convolutions, the norm, the map to the shared space), and no new name is saved."""
    c = J.JTrackConfig(channels=[5, 3], d_dna=12, d_z=6, track_width=16, track_layers=2, pred_hidden=8)
    assert (c.desc_width, c.desc_fields) == (0, [])
    torch.manual_seed(3)
    trk, pred = J.TrackEncoder(c), J.Predictor(c)
    torch.manual_seed(3)
    inp = nn.Linear(8, 16)
    blocks = [J._ResConv(16, 1), J._ResConv(16, 2)]
    out_norm, out = nn.GroupNorm(1, 16), nn.Linear(16, 6)
    net = nn.Sequential(nn.Linear(12, 8), nn.GELU(), nn.Linear(8, 8), nn.GELU(), nn.Linear(8, 6))
    assert set(trk.state_dict()) == ({"inorm.mean", "inorm.var", "inp.weight", "inp.bias", "out_norm.weight",
                                      "out_norm.bias", "out.weight", "out.bias"}
                                     | {f"blocks.{i}.{p}.{w}" for i in (0, 1) for p in ("norm", "conv")
                                        for w in ("weight", "bias")})
    assert set(pred.state_dict()) == {f"net.{k}" for k in net.state_dict()}
    assert torch.equal(trk.inp.weight, inp.weight) and torch.equal(trk.out.weight, out.weight)
    assert all(torch.equal(a, b) for a, b in zip(pred.net.parameters(), net.parameters()))
    x, cov = torch.rand(2, 10, 8) * 3, torch.tensor([[True] * 8, [True] * 6 + [False] * 2])
    trk.eval()
    h_, z_ = trk(x, cov)
    xn = (x.clamp_min(0).log1p() - trk.inorm.mean) / torch.sqrt(trk.inorm.var + 1e-4) * cov.unsqueeze(1)
    h = inp(xn).transpose(1, 2)
    for b in blocks:
        h = b(h)
    h = torch.nn.functional.gelu(out_norm(h)).transpose(1, 2)
    assert torch.equal(h_, h) and torch.equal(z_, out(h))
    hd = torch.randn(2, 10, 12)
    assert torch.equal(pred(hd), net(hd))
    assert not trk.described and not pred.asks


# ------------------------------------------------------------------------------------------------------ checkpoint

def test_a_checkpoint_keeps_the_vocabulary_with_the_vectors_and_an_old_one_still_loads(tmp_path):
    c, trk, first, human = described_encoder(tmp_path)
    pred, emb, dna = J.Predictor(c), J.Embedding(c), nn.Linear(2, 12)
    J.save_checkpoint(tmp_path / "ck.pt", dna_config=dict(d_model=12), jt=c, dna=dna, track=trk, pred=pred, emb=emb,
                      step=3, first=first)
    s = torch.load(tmp_path / "ck.pt", weights_only=False)
    assert J.JTrackConfig(**s["jt"]) == c and J.filled(s["jt"]) == c.to_dict()
    assert s["describe"]["vocab"] == human.vocab.to_dict() and s["describe"]["vocab"]["keys"]["tissue"][0] == "unknown"
    first2 = J.described_from(s["describe"])
    trk2, pred2 = J.TrackEncoder(J.JTrackConfig(**s["jt"])), J.Predictor(J.JTrackConfig(**s["jt"]))
    trk2.load_state_dict(s["track"]), pred2.load_state_dict(s["pred"])
    assert torch.equal(trk2.desc_index, trk.desc_index) and torch.equal(trk2.desc_weight, trk.desc_weight)
    x, picked, ok = (torch.from_numpy(a).unsqueeze(0) for a in
                     human.take(np.random.default_rng(1).random((12, 64)).astype(np.float32), np.ones(64, bool),
                                human.draw(np.random.default_rng(0), 8, 0.5), 8))
    trk.eval(), trk2.eval()
    assert torch.equal(trk2(x, ok, drawn=picked, first=first2)[1], trk(x, ok, drawn=picked, first=first)[1])
    assert torch.equal(trk2.asked(picked, ok, first2), trk.asked(picked, ok, first))
    # a checkpoint from before the option: no field in its settings, no entry for descriptions, the old names
    old_c = J.JTrackConfig(channels=[4], d_dna=6, d_z=3, track_width=8, track_layers=1, pred_hidden=8, stores=["a"])
    old_trk, old_pred = J.TrackEncoder(old_c), J.Predictor(old_c)
    J.save_checkpoint(tmp_path / "old.pt", dna_config={}, jt=old_c, dna=nn.Linear(2, 6), track=old_trk,
                      pred=old_pred, emb=J.Embedding(old_c), step=1)
    o = torch.load(tmp_path / "old.pt", weights_only=False)
    before = {k: v for k, v in o["jt"].items() if not k.startswith("desc_")}          # as older code wrote it
    assert "describe" not in o and set(o["jt"]) - set(before) == {"desc_width", "desc_fields", "desc_text"}
    assert J.filled(before) == old_c.to_dict() and J.filled(before) != c.to_dict()
    again = J.TrackEncoder(J.JTrackConfig(**before))
    again.load_state_dict(o["track"])
    J.Predictor(J.JTrackConfig(**before)).load_state_dict(o["pred"])
    assert not again.described and torch.equal(again.inp.weight, old_trk.inp.weight)


# ------------------------------------------------------------------------------------------------ one new tissue

def test_a_new_tissue_is_one_new_vector_and_the_only_thing_left_to_train(tmp_path):
    c, trk, first, human = described_encoder(tmp_path)
    pred = J.Predictor(c)
    vocab = first.vocab
    n_tissues = len(vocab.keys["tissue"])
    before = {k: v.clone() for k, v in first.state_dict().items()}
    params = J.add_description(first, "UBERON:new", freeze=(trk, pred))
    assert len(params) == 1 and isinstance(params[0], nn.Parameter) and params[0].shape == (8,)
    assert params[0].requires_grad
    everything = [*first.parameters(), *trk.parameters(), *pred.parameters()]
    assert [id(p) for p in everything if p.requires_grad] == [id(params[0])]
    assert vocab.keys["tissue"][-1] == "UBERON:new" and vocab.at["tissue"]["UBERON:new"] == n_tissues
    assert torch.allclose(params[0], before["emb.tissue.weight"][1:].mean(0))          # starts as "a tissue"
    # a track of the new tissue: its description uses the new vector, and a step moves that vector alone
    row = dict(assay="CAGE", biosample_term_id="UBERON:new", strand="plus", genome="hg38", masked=0)
    index = torch.tensor([[vocab.index(row)]])
    assert index[0, 0, vocab.fields.index("tissue")] == n_tissues
    opt = torch.optim.SGD(params, lr=0.5)
    loss = first(torch.randn(1, 6, 1), index, torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1)).pow(2).sum()
    loss.backward()
    start = params[0].detach().clone()
    opt.step()
    assert not torch.equal(params[0], start)
    assert all(p.grad is None for p in everything if p is not params[0])
    assert all(torch.equal(first.state_dict()[k], v) for k, v in before.items())       # nothing else moved
    # saved, the vector is a row of the tissue table and the vocabulary names it
    saved = J.described_state(first)
    assert saved["vocab"]["keys"]["tissue"][-1] == "UBERON:new" and not any("extra" in k for k in saved["state"])
    assert saved["state"]["emb.tissue.weight"].shape == (n_tissues + 1, 8)
    assert torch.equal(saved["state"]["emb.tissue.weight"][-1], params[0])
    loaded = J.described_from(saved)
    assert torch.equal(loaded.describe(index), first.describe(index))
    like = J.add_description(J.described_from(saved), "UBERON:other", like="UBERON:1")
    assert torch.equal(like[0], saved["state"]["emb.tissue.weight"][saved["vocab"]["keys"]["tissue"].index("UBERON:1")])
    for bad, words in ((dict(key="UBERON:1"), "already has a vector"), (dict(key="x", field="lab"), "no field"),
                       (dict(key="x", like="nowhere"), "has no vector")):
        with pytest.raises(ValueError, match=words):
            J.add_description(first, **bad)


# ----------------------------------------------------------------------------------------------- the trainer's side

def _load_trainer():
    spec = importlib.util.spec_from_file_location(
        "jepa_tracks_described", Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py")
    JT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(JT)
    return JT


def test_a_batch_carries_each_window_s_own_draw_and_nothing_of_the_table_s_width(tmp_path):
    JT = _load_trainer()
    rows, labels, vocab, human = small(tmp_path)
    rng = np.random.default_rng(0)
    cov = np.ones(64, dtype=bool)
    reads = [(np.zeros(256, dtype=np.int64), rng.random((4, 64)).astype(np.float32), cov)
             for _ in range(3)]
    codes, x, ok, picked = JT.collate_drawn([JT.with_draw(r, human, rng, 8, 0.5) for r in reads])
    assert x.shape == (3, 4, 8) and ok.shape == (3, 8) and picked.shape == (3, 8) and picked.dtype == torch.int64
    assert codes.shape == (3, 256)
    for b in range(3):
        cols = picked[b][ok[b]].numpy()
        np.testing.assert_array_equal(x[b][:, ok[b]].numpy(), reads[b][1][:, cols])
        assert not human.masked[cols].any()
    a = JT.with_draw(reads[0], human, np.random.default_rng(7), 8, 0.5)
    b = JT.with_draw(reads[0], human, np.random.default_rng(7), 8, 0.5)
    assert np.array_equal(a[-1], b[-1]) and np.array_equal(a[1], b[1])


def test_the_train_command_takes_the_options_and_leaves_them_off_by_default():
    JT = _load_trainer()
    import inspect

    p = inspect.signature(JT.train).parameters
    assert p["describe_tracks"].default.default is None                 # off: the old path
    assert (p["draw_tracks"].default.default, p["focused_draws"].default.default) == (64, 0.5)
    assert p["describe_fields"].default.default == ",".join(J.DESCRIBED_FIELDS)


def test_a_few_steps_train_the_descriptions_through_both_the_target_and_the_predictor(tmp_path):
    """The whole loop on the CPU with the option on (the ``train`` command itself needs a card): a small DNA
    encoder, a described track encoder, the asked linear predictor and the step loss, on windows drawn as the
    trainer draws them. The loss is finite and every part gets a gradient and moves."""
    JT = _load_trainer()
    rows, labels, vocab, human = small(tmp_path)
    torch.manual_seed(0)
    cell, cells = 8, 16
    c = config(64, d_z=4, cell=cell)
    dna = nn.Sequential(nn.Embedding(5, 12), nn.Linear(12, 12))
    trk, pred, emb, first = J.TrackEncoder(c), J.Predictor(c), J.Embedding(c), first_of(vocab)
    trk.describe(*human.columns())
    mix = torch.randn(4, 64).abs()

    def window(rng):
        seq = torch.randint(0, 4, (cells * cell,))
        prop = torch.nn.functional.one_hot(seq, 4).float().reshape(cells, cell, 4).mean(1)
        x = (prop @ mix) * 4 + 0.02 * torch.rand(cells, 64)
        return (seq[::cell].numpy(), x.numpy(), np.ones(64, dtype=bool))

    rng = np.random.default_rng(0)
    trk.inorm.calibrate(trk.features(torch.from_numpy(np.stack([window(rng)[1] for _ in range(16)]))))
    parts = [dna, trk, pred, emb, first]
    opt = torch.optim.Adam([p for m in parts for p in m.parameters()], lr=3e-3)
    was = [[p.detach().clone() for p in m.parameters()] for m in parts]
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(6):
        codes, x, ok, picked = JT.collate_drawn([JT.with_draw(window(rng), human, rng, 8, 0.5) for _ in range(4)])
        hd = dna(codes)
        ht, zt = trk(x, ok, drawn=picked, first=first)
        loss, _ = J.jtrack_loss(hd, emb(hd), pred(hd, trk.asked(picked, ok, first)), ht, zt, generator=g)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert np.isfinite(losses).all()
    for m, old in zip(parts, was):
        assert any(not torch.equal(p, o) for p, o in zip(m.parameters(), old)), type(m).__name__
    assert first.emb["tissue"].weight.grad.abs().sum() > 0 and pred.ask_in.weight.grad.abs().sum() > 0
    assert torch.isfinite(trk.inorm.mean).all() and torch.isfinite(trk.inorm.var).all()


def test_a_track_marked_do_not_use_or_listed_a_second_time_is_never_drawn(tmp_path):
    """Two PRO-cap experiments are of another tissue than their name, and 268 tracks sit in two stores of the
    list (the builder, 30 Dec 2026): neither a wrong label nor a second copy is drawn."""
    rows = rows_of("human", "hg38", "a", 8, 0) + rows_of("human", "hg38", "b", 4, 1)
    rows[2]["do_not_use"] = "named nerve, is lung"
    rows[8]["track"], rows[9]["track"] = rows[0]["track"], rows[1]["track"]     # store b repeats two tracks of a
    vocab = J.TrackVocab.build(rows)
    human = J.DescribedTracks(["a", "b"], [8, 4], [1, 1], {"a": rows[:8], "b": rows[8:]}, vocab)
    assert set(np.flatnonzero(human.skipped)) == {2, 8, 9} and int(human.eligible.sum()) == 9
    rng = np.random.default_rng(0)
    seen = set()
    for focused in (0.0, 1.0):
        for _ in range(200):
            seen |= set(human.draw(rng, 6, focused).tolist())
    assert not seen & {2, 8, 9} and {0, 1} <= seen
    assert "3 skipped" in human.words()
