"""The described-tracks options of 1 Jan 2027 (``kron_dna.jtrack``, ``scripts/kron_dna/jepa_tracks.py``): a tissue
key map applied when the label table is read, steps that ask for one track, and a fixed text vector per track
beside (or in place of) the tissue's lookup vector. Each is off by default, and off means the run as it was:
compared here weight for weight and draw for draw. CPU only, small tensors."""
from __future__ import annotations

import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from kron_dna import jtrack as J

from test_kron_dna_jepa_described_tracks import (COLUMNS, _load_trainer, config, first_of, rows_of, small,
                                                 write_table)

SCRIPTS = Path(__file__).parents[1] / "scripts" / "kron_dna"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_options", SCRIPTS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------------------------------------ the key map

def test_a_key_map_gives_one_tissue_named_two_ways_one_vector(tmp_path):
    """``spleen`` has no ontology id in the fixture, as a GTEx row has none: it is keyed by its name. Mapped to
    the liver's id, its tracks get the liver's vector; without a map nothing changes."""
    rows = rows_of("human", "hg38", "a", 40, 0) + rows_of("mouse", "mm39", "a", 16, 2)
    table = write_table(tmp_path / "labels.tsv", rows)
    km = tmp_path / "map.tsv"
    km.write_text("# a comment\nfrom\tto\tnote\nspleen\tUBERON:1\tliver, for the test\n\n")
    assert J.read_tissue_key_map(km) == {"spleen": "UBERON:1"}
    plain, mapped = J.read_track_labels(table), J.read_track_labels(table, J.read_tissue_key_map(km))
    flat = lambda d: [r for v in d.values() for r in v]                              # noqa: E731
    assert all("tissue_key" not in r for r in flat(plain))
    assert J.read_track_labels(table, None) == plain and J.read_track_labels(table, {}) == plain
    v0, v1 = J.TrackVocab.build(flat(plain)), J.TrackVocab.build(flat(mapped))
    assert "spleen" in v0.at["tissue"] and "spleen" not in v1.at["tissue"]
    assert len(v1.keys["tissue"]) == len(v0.keys["tissue"]) - 1
    ti = v1.fields.index("tissue")
    n = 0
    for a, b in zip(flat(plain), flat(mapped)):
        assert {k: v for k, v in b.items() if k != "tissue_key"} == a              # the row's own cells stay
        if a["biosample_term"] == "spleen":
            n += 1
            assert b["tissue_key"] == "UBERON:1" and v1.index(b)[ti] == v1.at["tissue"]["UBERON:1"]
            assert v0.index(a)[ti] == v0.at["tissue"]["spleen"]
        else:
            assert "tissue_key" not in b and v1.keys["tissue"][v1.index(b)[ti]] == v0.keys["tissue"][v0.index(a)[ti]]
    assert n > 0
    # a focused draw on the mapped key now holds tracks of both names
    human = J.DescribedTracks(["a"], [40], [1], {"a": mapped[("human", "a")]}, v1)
    both = {r["biosample_term"] for r, i in zip(mapped[("human", "a")], human.index[:, ti])
            if i == v1.at["tissue"]["UBERON:1"]}
    assert both == {"liver", "spleen"}


def test_a_key_map_that_chains_or_contradicts_itself_is_refused(tmp_path):
    for text, words in (("a\tb\nb\tc\n", "applied once"), ("a\tb\na\tc\n", "is mapped to"), ("a\n", "two tab")):
        f = tmp_path / "bad.tsv"
        f.write_text(text)
        with pytest.raises(ValueError, match=words):
            J.read_tissue_key_map(f)


# ------------------------------------------------------------------------------------------- single-track asks

def test_a_single_track_window_stacks_with_the_others_and_asks_for_that_track_alone(tmp_path):
    JT = _load_trainer()
    rows, labels, vocab, human = small(tmp_path)
    rng = np.random.default_rng(0)
    cov = np.ones(64, dtype=bool)
    reads = [(np.zeros(256, dtype=np.int64), rng.random((4, 64)).astype(np.float32), cov) for _ in range(5)]
    counts: list = []
    one = JT.collate_drawn([JT.with_draw(r, human, rng, 1, 0.5, counts, room=8) for r in reads])
    many = JT.collate_drawn([JT.with_draw(r, human, rng, 8, 0.5) for r in reads])
    assert one[1].shape == many[1].shape == (5, 4, 8) and one[3].shape == many[3].shape      # they stack alike
    assert one[2].sum(1).tolist() == [1] * 5 and [c[1] for c in counts] == [1] * 5
    for b in range(5):
        col = int(one[3][b][one[2][b]])
        assert human.eligible[col] and np.array_equal(one[1][b][:, 0].numpy(), reads[b][1][:, col])
        assert float(one[1][b][:, 1:].abs().sum()) == 0.0                                  # padding
    # the predictor is asked for that one track: ask(d) of its description, as a test asks
    c = config(64)
    trk, first = J.TrackEncoder(c), first_of(vocab)
    trk.describe(*human.columns())
    asked = trk.asked(one[3], one[2], first)
    cols = one[3][one[2]]
    assert torch.allclose(asked, first.ask(first.describe(trk.desc_index[cols])), atol=1e-6)
    # and the target is that one track's state: what the other columns hold does not reach it
    trk.inorm.calibrate(trk.features(torch.rand(4, 32, 64) * 3))
    trk.eval()
    z = trk(one[1], one[2], drawn=one[3], first=first)[1]
    x2 = one[1].clone()
    x2[:, :, 1:] = 9.0
    assert z.shape == (5, 4, 6) and torch.equal(trk(x2, one[2], drawn=one[3], first=first)[1], z)
    # without room, a draw is the draw it was: the same tracks for the same seed
    a = JT.with_draw(reads[0], human, np.random.default_rng(3), 8, 0.5)
    b = JT.with_draw(reads[0], human, np.random.default_rng(3), 8, 0.5, None, None)
    assert np.array_equal(a[-1], b[-1]) and np.array_equal(a[1], b[1])


def test_the_new_options_are_off_by_default():
    JT = _load_trainer()
    p = inspect.signature(JT.train).parameters
    assert p["tissue_key_map"].default.default is None and p["description_vectors"].default.default is None
    assert p["single_ask_share"].default.default == 0.0
    assert p["description_vectors_only"].default.default is False
    assert J.JTrackConfig().desc_text == 0
    old = {k: v for k, v in config(8).to_dict().items() if k != "desc_text"}       # a checkpoint of 30 Dec
    assert J.filled(old) == config(8).to_dict()


# ------------------------------------------------------------------------------------------------ text vectors

def vectors_file(tmp_path, rows, width=12, seed=0, leave_out=(), name="vectors.npz"):
    """A file as ``make_description_vectors.py`` writes it: every vector near one common direction, as a text
    model's are."""
    rng = np.random.default_rng(seed)
    keep = [r for i, r in enumerate(rows) if i not in leave_out]
    vec = (10.0 + 0.3 * rng.standard_normal((len(keep), width))).astype(np.float32)
    path = tmp_path / name
    np.savez(path, keys=np.asarray([J.track_key(r) for r in keep]), vectors=vec)
    json.dump(dict(model="a-text-model", template="assay: {assay}", date="2027-01-01"),
              open(str(path) + ".json", "w"))
    return path, vec


def with_text(tmp_path, only=False, masked=(3, 4, 10)):
    rows, labels, vocab, _ = small(tmp_path, masked)
    path, vec = vectors_file(tmp_path, rows)
    keys, vectors, side = J.read_description_vectors(path)
    text_at = {k: i + 1 for i, k in enumerate(keys)}
    human = J.DescribedTracks(["a", "b"], [40, 24], [1, 1], {k[1]: v for k, v in labels.items() if k[0] == "human"},
                              vocab, text_at=text_at)
    table = np.concatenate([np.zeros((1, vectors.shape[1]), np.float32), vectors])
    torch.manual_seed(0)
    first = J.DescribedInput(vocab, 8, 16, 16, 1, text=vectors.shape[1], text_only=only)
    return rows, vocab, human, table, first, side


def test_a_vectors_file_is_read_with_its_sidecar_and_refused_without(tmp_path):
    rows = rows_of("human", "hg38", "a", 6, 0)
    path, vec = vectors_file(tmp_path, rows)
    keys, vectors, side = J.read_description_vectors(path)
    assert keys == [f"human/a/a-c{i}" for i in range(6)] and np.array_equal(vectors, vec)
    assert side == dict(model="a-text-model", template="assay: {assay}", date="2027-01-01")
    Path(str(path) + ".json").write_text(json.dumps(dict(model="m", template="t")))
    with pytest.raises(ValueError, match="model, template and date"):
        J.read_description_vectors(path)
    Path(str(path) + ".json").unlink()
    with pytest.raises(ValueError, match="no sidecar"):
        J.read_description_vectors(path)
    other = tmp_path / "v.txt"
    other.write_text("")
    Path(str(other) + ".json").write_text(json.dumps(dict(model="m", template="t", date="d")))
    with pytest.raises(ValueError, match=".npz or a .safetensors"):
        J.read_description_vectors(other)


def test_every_track_that_can_be_drawn_needs_a_vector_and_a_held_out_one_may_lack_it(tmp_path):
    rows, labels, vocab, _ = small(tmp_path, masked=(3, 4, 10))
    own = {k[1]: v for k, v in labels.items() if k[0] == "human"}
    path, _ = vectors_file(tmp_path, rows, leave_out=(3,))                    # a held-out track: allowed
    keys, _, _ = J.read_description_vectors(path)
    human = J.DescribedTracks(["a", "b"], [40, 24], [1, 1], own, vocab, text_at={k: i + 1 for i, k in enumerate(keys)})
    assert human.text[3] == 0 and (human.text[human.eligible] > 0).all()
    assert human.text[5] == keys.index("human/a/a-c5") + 1 and human.text[40] == keys.index("human/b/b-c0") + 1
    assert np.array_equal(human.text_columns(), human.text)                   # one column a track here
    path2, _ = vectors_file(tmp_path, rows, leave_out=(5,), name="short.npz")
    keys2, _, _ = J.read_description_vectors(path2)
    with pytest.raises(ValueError, match="1 tracks that can be drawn have no description vector"):
        J.DescribedTracks(["a", "b"], [40, 24], [1, 1], own, vocab, text_at={k: i + 1 for i, k in enumerate(keys2)})
    # a store read finer than the cell: the sub-bins of a track share its vector
    fine = J.DescribedTracks(["a", "b"], [40, 24], [2, 1], own, vocab, text_at={k: i + 1 for i, k in enumerate(keys)})
    cols = fine.text_columns()
    assert np.array_equal(cols[:40], cols[40:80]) and np.array_equal(cols[:40], fine.text[:40])


def test_without_text_vectors_the_first_layer_is_the_one_it_was_weight_for_weight(tmp_path):
    rows, labels, vocab, human = small(tmp_path)
    torch.manual_seed(0)
    a = J.DescribedInput(vocab, 8, 16, 16, 1)
    torch.manual_seed(0)
    b = J.DescribedInput(vocab, 8, 16, 16, 1, text=12)
    assert set(b.state_dict()) - set(a.state_dict()) == {"text_map.weight", "text_mean", "text_scale"}
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert "text" not in J.described_state(a) and not hasattr(J.TrackEncoder(config(64)), "desc_text")
    with pytest.raises(ValueError, match="text_only goes with text vectors"):
        J.DescribedInput(vocab, 8, 16, 16, 1, text_only=True)


def test_the_text_vectors_are_centred_and_scaled_by_the_training_tracks_alone(tmp_path):
    rows, vocab, human, table, first, side = with_text(tmp_path)
    table[human.text[3]] += 500.0                                    # a held-out track, far from the others
    rec = first.set_text(table, human.text[human.eligible])
    own = torch.from_numpy(table[np.unique(human.text[human.eligible])]).double()
    assert torch.allclose(first.text_mean.double(), own.mean(0), atol=1e-5)
    assert float(first.text_scale) == pytest.approx(float((own - own.mean(0)).pow(2).mean().sqrt()), rel=1e-5)
    assert rec["training_rows"] == int(human.eligible.sum()) and rec["rows"] == len(table) - 1 and not rec["only"]
    std = (first.text_table[torch.from_numpy(np.unique(human.text[human.eligible]))] - first.text_mean) / first.text_scale
    assert abs(float(std.mean())) < 1e-4 and float(std.pow(2).mean().sqrt()) == pytest.approx(1.0, abs=1e-4)
    # raw, the vectors are one direction (cosine near 1); centred, they are not
    raw = torch.nn.functional.normalize(torch.from_numpy(table[1:9]), dim=1)
    assert float((raw @ raw.T).min()) > 0.95
    cen = torch.nn.functional.normalize(std[:8], dim=1)
    assert float((cen @ cen.T).min()) < 0.5
    # a track at row 0 has no text part; the part is the map of the standardised vector
    part = first.text_part(torch.tensor([0, 1, 2]))
    assert float(part[0].detach().abs().sum()) == 0.0
    assert torch.allclose(part[1], first.text_map((first.text_table[1] - first.text_mean) / first.text_scale))
    # the statistics stay when the table is given again without the training rows (a checkpoint's)
    mean, scale = first.text_mean.clone(), float(first.text_scale)
    assert first.set_text(table * 2.0)["training_rows"] is None
    assert torch.equal(first.text_mean, mean) and float(first.text_scale) == scale
    with pytest.raises(ValueError, match="built for width 12"):
        first.set_text(table[:, :5])


def test_a_description_is_the_lookup_sum_plus_the_mapped_text_vector_or_that_without_the_tissue(tmp_path):
    rows, vocab, human, table, first, _ = with_text(tmp_path)
    first.set_text(table, human.text[human.eligible])
    tracks = np.flatnonzero(human.eligible)[:6]
    index, text = torch.from_numpy(human.index[tracks]), torch.from_numpy(human.text[tracks])
    lookup = sum(first.emb[f](index[:, i]) for i, f in enumerate(vocab.fields))
    assert torch.allclose(first.describe(index, text), lookup + first.text_part(text), atol=1e-6)
    with pytest.raises(ValueError, match="give the tracks' rows"):
        first.describe(index)
    # the text part starts at the size of one field's vector
    part = first.text_part(torch.from_numpy(np.unique(human.text[human.eligible])))
    one_field = first.emb["assay"].weight
    assert float(part.detach().pow(2).mean().sqrt()) == pytest.approx(float(one_field.detach().pow(2).mean().sqrt()),
                                                                      rel=0.35)
    # text only: the tissue's lookup vector is not in the sum, so another tissue index changes nothing, and two
    # tracks alike in every field are told apart by their text alone
    rows, vocab, human, table, only, _ = with_text(tmp_path, only=True)
    only.set_text(table, human.text[human.eligible])
    ti = vocab.fields.index("tissue")
    rest = sum(only.emb[f](index[:, i]) for i, f in enumerate(vocab.fields) if f != "tissue")
    assert torch.allclose(only.describe(index, text), rest + only.text_part(text), atol=1e-6)
    other = index.clone()
    other[:, ti] = 0                                                   # "unknown": a tissue never trained
    assert torch.equal(only.describe(other, text), only.describe(index, text))
    same = index[:1].expand(2, -1)
    d = only.describe(same, text[:2])
    assert not torch.allclose(d[0], d[1])
    # the gradient reaches the map and leaves the tissue table alone
    only.describe(index, text).pow(2).sum().backward()
    assert only.text_map.weight.grad.abs().sum() > 0 and only.emb["tissue"].weight.grad is None


def test_the_encoder_and_the_predictor_read_the_text_vectors_of_the_drawn_tracks(tmp_path):
    rows, vocab, human, table, first, _ = with_text(tmp_path)
    first.set_text(table, human.text[human.eligible])
    c = config(64, desc_text=12)
    torch.manual_seed(1)
    trk = J.TrackEncoder(c)
    trk.describe(*human.columns())
    trk.describe_text(human.text_columns())
    assert "desc_text" in trk.state_dict()
    trk.inorm.calibrate(trk.features(torch.rand(4, 32, 64) * 3))
    rng = np.random.default_rng(0)
    full = (np.random.default_rng(1).random((2, 32, 64)) * 3).astype(np.float32)
    got = [human.take(full[b], np.ones(64, bool), human.draw(rng, 8, 0.5), 8) for b in range(2)]
    x, picked, ok = (torch.from_numpy(np.stack([g[i] for g in got])) for i in range(3))
    trk.eval()
    h0 = trk.first_layer(x, picked, ok, first)
    xn = trk.drawn_normalised(x, picked, ok)
    w = trk.desc_weight[picked] * ok
    by_hand = first(xn, trk.desc_index[picked], trk.desc_sub[picked], w, trk.desc_text[picked])
    assert torch.equal(h0, by_hand)
    asked = trk.asked(picked, ok, first)
    d = first.describe(trk.desc_index[picked], trk.desc_text[picked])
    assert torch.allclose(asked, (first.ask(d) * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True), atol=1e-6)
    # other text vectors for the same tracks: another first layer and another question
    moved = table.copy()
    moved[1:] = moved[1:][::-1]
    first.set_text(moved)
    assert not torch.allclose(trk.first_layer(x, picked, ok, first), h0)
    assert not torch.allclose(trk.asked(picked, ok, first), asked)
    # a whole step: every part gets a gradient through the text map
    first.set_text(table)
    pred = J.Predictor(c)
    torch.nn.init.normal_(pred.ask_in.weight, std=0.1)
    trk.train()
    ht, zt = trk(x, ok, drawn=picked, first=first)
    hd = torch.randn(2, 32, 12)
    loss, _ = J.jtrack_loss(hd, J.Embedding(c)(hd), pred(hd, trk.asked(picked, ok, first)), ht, zt,
                            generator=torch.Generator().manual_seed(0), stop_target=False)
    loss.backward()
    assert torch.isfinite(loss) and first.text_map.weight.grad.abs().sum() > 0


def test_a_checkpoint_keeps_the_map_and_the_statistics_and_not_the_table(tmp_path):
    rows, vocab, human, table, first, _ = with_text(tmp_path, only=True)
    first.set_text(table, human.text[human.eligible])
    saved = J.described_state(first)
    assert saved["text"] == dict(width=12, only=True) and "text_table" not in saved["state"]
    assert {"text_map.weight", "text_mean", "text_scale"} <= set(saved["state"])
    again = J.described_from(saved)
    assert again.text_only and torch.equal(again.text_mean, first.text_mean)
    assert float(again.text_scale) == float(first.text_scale)
    again.set_text(table)                                           # the file again; the statistics as saved
    tracks = np.flatnonzero(human.eligible)[:5]
    index, text = torch.from_numpy(human.index[tracks]), torch.from_numpy(human.text[tracks])
    assert torch.equal(again.describe(index, text), first.describe(index, text))


# --------------------------------------------------------------------------------- the file's maker and the test

def test_the_maker_s_lines_hold_every_field_a_row_has_and_its_keys_are_the_trainer_s():
    M = _load("make_description_vectors")
    row = dict(list_source="human", store_key="rna", track="ENCFF1_P", assay="polyA plus RNA-seq", target="",
               strand="plus", biosample_term="kidney", biosample_term_id="UBERON:0002113", biosample_class="tissue",
               species="Homo sapiens", genome="hg38", life_stage="adult", age="53", age_units="year", sex="male",
               treatment="", disease="", health_status="unknown", role="experiment", donors="ENCDO1",
               experiment="ENCSR1")
    assert M.track_key(row) == J.track_key(row) == "human/rna/ENCFF1_P"
    line = M.line_of(row)
    assert line == ("assay: polyA plus RNA-seq; strand: plus; biosample: kidney (tissue); species: Homo sapiens; "
                    "life stage: adult; age: 53 year; sex: male; role: experiment")
    assert "UBERON" not in line and "ENC" not in line                      # no ids
    chip = dict(row, assay="ChIP-seq", target="CTCF", strand="", treatment="ethanol", species="", genome="mm39")
    assert M.line_of(chip).startswith("assay: ChIP-seq; target: CTCF; biosample: kidney (tissue); species: Mus musculus")
    assert "treatment: ethanol" in M.line_of(chip)
    bare = dict(list_source="liver_x", store_key="liver", track="t", assay="ChIP-seq", biosample_term="liver",
                genome="xxx_asm1")
    assert M.line_of(bare) == "assay: ChIP-seq; biosample: liver; species: genome assembly xxx_asm1"
    assert {"list_source", "store_key", "track", "assay", "biosample_term"} <= set(COLUMNS)


def test_the_maker_s_three_variants_tissue_only_and_the_species_text_cut_to_taxonomy_or_whole(tmp_path):
    M = _load("make_description_vectors")
    row = dict(list_source="human", store_key="rna", track="ENCFF1_P", assay="polyA plus RNA-seq", strand="plus",
               biosample_term="kidney", biosample_class="tissue", species="Homo sapiens", genome="hg38",
               life_stage="adult", age="53", age_units="year", sex="male", role="experiment")
    old = ("assay: polyA plus RNA-seq; strand: plus; biosample: kidney (tissue); species: Homo sapiens; "
           "life stage: adult; age: 53 year; sex: male; role: experiment")
    assert M.line_of(row) == M.line_of(row, "full", None) == old               # the default is the line it was
    assert M.line_of(row, "tissue-only") == "biosample: kidney (tissue)"
    assert M.line_of(dict(row, biosample_class=""), "tissue-only") == "biosample: kidney"
    with pytest.raises(ValueError):
        M.line_of(row, "no such template")

    human = ("species: Homo sapiens (Human); order: Primates; family: Hominidae; maximum lifespan: 122.5 years; "
             "adult body mass: 62 kg; litter size: 1")
    table = tmp_path / "species.tsv"
    table.write_text("list_source\tgenome\ttext\n"
                     f"human\thg38\t{human}\n"
                     "liver_csab\tcsab_1\tspecies: Chlorocebus sabaeus; order: Primates; family: Cercopithecidae\n"
                     "liver_none\tnone_1\t\n")
    whole, taxonomy = M.read_species_text(table, "life-history"), M.read_species_text(table, "taxonomy")
    assert M.taxonomy_of(human) == "species: Homo sapiens (Human); order: Primates; family: Hominidae"
    assert M.line_of(row, "full", whole) == old.replace("species: Homo sapiens", human)
    assert M.line_of(row, "full", taxonomy) == old.replace(
        "species: Homo sapiens", "species: Homo sapiens (Human); order: Primates; family: Hominidae")
    by_genome = dict(row, list_source="human_other_list")                      # joined on the genome when the source
    assert M.line_of(by_genome, "full", taxonomy) == M.line_of(row, "full", taxonomy)      # is not in the table
    csab = dict(list_source="liver_csab", store_key="liver", track="t", assay="ChIP-seq", biosample_term="liver",
                genome="csab_1")
    assert M.line_of(csab, "full", whole) == M.line_of(csab, "full", taxonomy) == (
        "assay: ChIP-seq; biosample: liver; species: Chlorocebus sabaeus; order: Primates; family: Cercopithecidae")
    for missing in (dict(csab, list_source="liver_xxx", genome="xxx_asm1"),    # not in the table, and in it with no
                    dict(csab, list_source="liver_none", genome="none_1")):    # text: the old species part stays
        assert not M.species_text_of(missing, whole)
        assert M.line_of(missing, "full", whole) == M.line_of(missing)
        assert M.line_of(missing).endswith(f"species: genome assembly {missing['genome']}")
    assert M.species_text_of(row, None) == ""


def test_the_unseen_tissue_test_reads_a_track_s_text_part_from_the_file_through_the_checkpoint_s_map(tmp_path):
    T = _load("described_tracks_unseen_tissue_test")
    rows, vocab, human, table, first, _ = with_text(tmp_path, only=True)
    first.set_text(table, human.text[human.eligible])
    first = J.described_from(J.described_state(first))                # as the test loads it: no table yet
    store = [r for r in rows if r["list_source"] == "human" and r["store_key"] == "a"]
    tv = T.tissue_vectors_from_file(tmp_path / "vectors.npz", store, first)       # held-out channels 3, 4, 10 too
    assert tv.shape == (40, 8) and not tv.requires_grad
    index = torch.from_numpy(human.index[:40])
    asked = T.asked_for(first, index, text=tv)
    rows_in_table = torch.arange(1, 41)
    same = first.asked(index[:, None, :], torch.ones(40, 1), rows_in_table[:, None])
    assert torch.allclose(asked, same, atol=1e-6)
    # a held-out tissue needs no fitting: its question is built from its text, whatever its tissue index
    held = index[3:4].clone()
    held[:, vocab.fields.index("tissue")] = 0
    assert torch.allclose(T.asked_for(first, held, text=tv[3:4]), asked[3:4], atol=1e-6)
    with pytest.raises(ValueError, match="text parts go with"):
        T.asked_for(first, index)
    plain = first_of(vocab)
    with pytest.raises(ValueError, match="text parts go with"):
        T.asked_for(plain, index, text=tv)
    assert torch.allclose(T.asked_for(plain, index), plain.asked(index[:, None, :], torch.ones(40, 1)), atol=1e-6)
    import typer

    with pytest.raises(typer.BadParameter, match="no text vectors"):
        T.tissue_vectors_from_file(tmp_path / "vectors.npz", store, plain)
    with pytest.raises(typer.BadParameter, match="no vector for 1 of"):
        T.tissue_vectors_from_file(tmp_path / "vectors.npz", store + [dict(store[0], track="new")], first)


def test_the_maker_takes_a_track_s_line_from_a_table_by_source_store_and_channel_and_drops_a_part(tmp_path, capsys,
                                                                                                 monkeypatch):
    M = _load("make_description_vectors")
    long = ("assay: DNase-seq; biosample: A172 (cell line); species: Homo sapiens; experiment: DNase-seq on A172; "
            "library: DNA; lab: A Lab, UW")
    table = tmp_path / "long.tsv"
    table.write_text("list_source\tstore_key\tchannel\ttrack\ttext_long\n"
                     f"human\ta\t0\ta-c0\t{long}\n"
                     "human\ta\t01\tanother-id\tassay: x; lab: B\n"          # the channel is a number; another id
                     "human\ta\t2\ta-c2\t  \n"                               # an empty line
                     "mouse\ta\t0\ta-c0\tassay: CAGE; lab: C; biosample: liver\n")
    lines = M.read_lines_table(table, "text_long")
    row = dict(list_source="human", store_key="a", channel=0, track="a-c0", assay="DNase-seq", biosample_term="A172")
    assert M.line_from_table(row, lines) == (long, "")
    assert M.line_from_table(dict(row, channel="1", track="a-c1"), lines) == ("", "another track id")
    assert M.line_from_table(dict(row, channel=2, track="a-c2"), lines) == ("", "an empty line")
    assert M.line_from_table(dict(row, channel=3, track="a-c3"), lines) == ("", "no row")
    assert M.line_from_table(dict(row, store_key="b"), lines) == ("", "no row")          # the store is in the key
    assert M.line_from_table(dict(row, list_source="mouse"), lines)[0].startswith("assay: CAGE")
    assert M.drop_part(long, "lab") == long[:-len("; lab: A Lab, UW")]
    assert M.drop_part("assay: CAGE; lab: C; biosample: liver", "lab") == "assay: CAGE; biosample: liver"
    assert M.drop_part(long, "library") == long.replace("; library: DNA", "")
    assert M.drop_part(long, "la") == long and M.drop_part(long, "no such") == long   # a whole key, never a prefix
    (tmp_path / "twice.tsv").write_text("list_source\tstore_key\tchannel\ttext_long\nh\ta\t0\tx\nh\ta\t00\ty\n")
    with pytest.raises(SystemExit, match="two rows"):
        M.read_lines_table(tmp_path / "twice.tsv", "text_long")
    with pytest.raises(SystemExit, match="columns"):
        M.read_lines_table(table, "no_such_column")

    # the whole script without a model: three tracks, one takes the table's line, two keep the default
    labels = write_table(tmp_path / "labels.tsv", rows_of("human", "hg38", "a", 3, 0))
    out = tmp_path / "v.npz"

    def printed(*more):
        monkeypatch.setattr("sys.argv", ["make_description_vectors.py", str(labels), str(out), "--lines-only", *more])
        M.main()
        return capsys.readouterr().out

    plain = printed()
    assert "lines from" not in plain and "lab:" not in plain                  # the default is the line it was
    text = printed("--lines-from", str(table), "--lines-column", "text_long")
    assert "1 tracks take theirs, 2 keep the default line" in text and "'human/a': 2" in text
    assert "another track id" in text and "an empty line" in text and "lab: A Lab, UW" in text
    text = printed("--lines-from", str(table), "--lines-column", "text_long", "--drop-part", "lab")
    assert "--drop-part lab: taken out of 1 of 3 lines" in text and "lab: A Lab" not in text
    with pytest.raises(SystemExit, match="go together"):
        printed("--lines-from", str(table))
    assert not out.exists()


# ------------------------------------------------------------------ the unseen-tissue test's lock and vector check

def test_the_lock_fixes_the_split_the_runs_and_the_comparisons_at_the_first_call(tmp_path):
    import typer

    T = _load("described_tracks_unseen_tissue_test")
    lock = tmp_path / "locks" / "unseen-tissue-test-lock-x.json"
    fixed = dict(source="human", target_store="rnagtex", choice_tissues=["kidney"], final_tissues=["salivary gland"],
                 also_held_out=["putamen"])
    with pytest.raises(typer.BadParameter, match="first call"):               # no runs: nothing is written
        T.open_lock(lock, fixed)
    assert not lock.exists()
    runs = T.parse_lock_runs([f"text={tmp_path / 'a'}", f"lookup={tmp_path / 'b'}"])
    pairs = T.parse_lock_comparisons(["text vs lookup"], runs)
    first = T.open_lock(lock, fixed, runs, pairs)
    assert first["runs"] == runs and first["comparisons"] == [["text", "lookup"]] and first["final_reads"] == {}
    again = T.open_lock(lock, fixed)                                          # a later call: the split alone
    assert again == first == T.open_lock(lock, fixed, runs, pairs)
    before = lock.read_text()
    for other in (dict(fixed, choice_tissues=["salivary gland"], final_tissues=["kidney"]),     # the split swapped
                  dict(fixed, final_tissues=[]), dict(fixed, also_held_out=[]), dict(fixed, target_store="other")):
        with pytest.raises(typer.BadParameter, match="differs from it"):
            T.open_lock(lock, other)
    with pytest.raises(typer.BadParameter, match="differs from it"):          # another list of runs
        T.open_lock(lock, fixed, dict(runs, third=str(tmp_path / "c")), pairs)
    with pytest.raises(typer.BadParameter, match="differs from it"):          # a comparison dropped
        T.open_lock(lock, fixed, runs, [])
    assert lock.read_text() == before                                         # a refused call changes nothing
    for bad in (["text"], ["text vs text"], ["text vs nobody"], ["text vs lookup", "text vs lookup"]):
        with pytest.raises(typer.BadParameter):
            T.parse_lock_comparisons(bad, runs)
    with pytest.raises(typer.BadParameter, match="twice"):
        T.parse_lock_runs([f"a={tmp_path / 'a'}", f"b={tmp_path / 'a'}"])
    assert T.name_in_lock(first, tmp_path / "a") == "text" and T.name_in_lock(first, tmp_path / "zzz") is None


def test_a_final_read_is_reserved_once_per_run_and_no_output_is_overwritten(tmp_path):
    import typer

    T = _load("described_tracks_unseen_tissue_test")
    lock = tmp_path / "lock.json"
    fixed = dict(source="human", target_store="rnagtex", choice_tissues=["kidney"], final_tissues=["salivary gland"],
                 also_held_out=["putamen"])
    runs = T.parse_lock_runs([f"text={tmp_path / 'a'}", f"lookup={tmp_path / 'b'}"])
    T.open_lock(lock, fixed, runs, [])
    with pytest.raises(typer.BadParameter, match="not among the runs"):       # a run the lock does not list
        T.reserve_final_read(lock, tmp_path / "c", dict(out="x"))
    assert T.reserve_final_read(lock, tmp_path / "a", dict(out="first.json")) == "text"
    held = json.load(open(lock))["final_reads"]["text"]
    assert held["state"] == "reserved, not finished" and held["out"] == "first.json" and held["reserved"]
    with pytest.raises(typer.BadParameter, match="read once per run"):        # another file name does not get by
        T.reserve_final_read(lock, tmp_path / "a", dict(out="second.json"))
    assert T.reserve_final_read(lock, tmp_path / "b", dict(out="b.json")) == "lookup"     # the other run has its own

    out = tmp_path / "results" / "final.json"
    T.claim_output(out, lock, "final read", tmp_path / "a", dict(stopped="started"))
    assert json.load(open(out)) == dict(stopped="started")
    for kind in ("check only", "choice tissues", "final read"):               # a later call of any kind
        with pytest.raises(typer.BadParameter, match="no output is overwritten"):
            T.claim_output(out, lock, kind, tmp_path / "a", dict(stopped="check only"))
    assert json.load(open(out)) == dict(stopped="started")
    T.fill_output(out, dict(scores=1))                                        # the same call's result
    T.finish_final_read(lock, "text", out)
    record = json.load(open(lock))
    assert record["final_reads"]["text"]["state"] == "finished"
    assert record["final_reads"]["text"]["out_md5"] == T.md5_of(out)
    assert [o["kind"] for o in record["outputs"]] == ["final read"] and record["outputs"][0]["out"] == str(out)
    with pytest.raises(typer.BadParameter, match="read once per run"):        # finished: still once
        T.reserve_final_read(lock, tmp_path / "a", dict(out="third.json"))
    # the script itself refuses an existing OUT before it reads anything, and --read-final with a check or a cap
    from typer.testing import CliRunner

    common = ["--run", str(tmp_path / "a"), "--lock", str(lock), "--choice-tissues", "kidney",
              "--final-tissues", "salivary gland"]
    res = CliRunner().invoke(T.app, [str(out), *common, "--check-only"])
    assert res.exit_code != 0 and "no output is overwritten" in str(res.output) + str(res.exception)
    for more in (["--check-only"], ["--max-test-windows", "5"], ["--vectors-swap-diagnostic"],
                 ["--unclean-diagnostic"]):
        res = CliRunner().invoke(T.app, [str(tmp_path / "new.json"), *common, "--read-final", *more])
        assert res.exit_code != 0 and "reads the final tissues once" in str(res.output) + str(res.exception)
    res = CliRunner().invoke(T.app, [str(tmp_path / "new.json"), "--run", str(tmp_path / "a"), "--choice-tissues",
                                     "kidney", "--final-tissues", "salivary gland"])
    assert res.exit_code != 0 and "lock" in str(res.output).lower()           # --lock is required
    assert not (tmp_path / "new.json").exists()


def test_the_vectors_file_must_be_the_training_record_s_and_a_swap_is_a_diagnostic(tmp_path):
    import shutil

    import typer

    T = _load("described_tracks_unseen_tissue_test")
    rows, labels, vocab, _ = small(tmp_path)
    path, vec = vectors_file(tmp_path, rows)
    side = dict(model="a-text-model", template="assay: {assay}", date="2027-01-01T10:00:00+0100", labels_md5="abc")
    json.dump(side, open(str(path) + ".json", "w"))
    import os

    made = T.datetime.strptime(side["date"], "%Y-%m-%dT%H:%M:%S%z").timestamp()
    os.utime(path, (made - 2, made - 2))                                      # written just before its sidecar
    keys, vectors, sidecar = J.read_description_vectors(path)
    text_at = {k: i + 1 for i, k in enumerate(keys)}
    tracks = {s: J.DescribedTracks(names, chans, [1] * len(names),
                                   {k[1]: v for k, v in labels.items() if k[0] == s}, vocab, text_at=text_at)
              for s, names, chans in (("human", ["a", "b"], [40, 24]), ("mouse", ["a"], [16]))}
    first = J.DescribedInput(vocab, 8, 16, 16, 1, text=vectors.shape[1])
    table = np.concatenate([np.zeros((1, vectors.shape[1]), np.float32), vectors])
    kept = first.set_text(table, np.concatenate([d.text[d.eligible] for d in tracks.values()]))   # as the trainer
    text_rec = dict(file=str(path), sidecar=sidecar, **kept)
    rec = dict(sources=[dict(name="human", stores=["a:/x/a-folder", "b:/x/b-folder"]),
                        dict(name="mouse", stores=["a:/y/a-folder"]), dict(name="rat", stores=["a:/z/none"])])

    train = T.training_text_keys(rec, labels)                                 # training's own rule, from the table
    assert len(train) == kept["training_rows"] == 77 and "human/a/a-c3" not in train
    report, centre = T.check_vectors(text_rec, path, rec, labels)
    assert not report["diagnostic"] and report["md5"] == T.md5_of(path) and report["sidecar_equals_the_record_s"]
    assert report["not_verifiable"] and report["md5_in_the_training_record"] is None     # the record has no digest
    assert T.check_centre(first, centre) < 1e-5
    with pytest.raises(typer.BadParameter, match="differs from the\n?.*checkpoint|checkpoint"):
        T.check_centre(first, centre + 0.01)

    # another template with the same keys and width: a copy under another name, with another sidecar
    other = tmp_path / "other.npz"
    shutil.copy2(path, other)
    json.dump(dict(side, template="biosample: {biosample_term}"), open(str(other) + ".json", "w"))
    with pytest.raises(typer.BadParameter, match="not verifiably") as e:
        T.check_vectors(text_rec, other, rec, labels)
    assert "another file" in str(e.value) and "template" in str(e.value)
    report, _ = T.check_vectors(text_rec, other, rec, labels, swap=True)      # the intended swap: a diagnostic
    assert report["diagnostic"] and len(report["differs"]) == 2

    # the record's path with other content: the held-out rows alone changed (the time tells), then a training row
    with np.load(path) as z:
        k_, v_ = z["keys"], z["vectors"].copy()
    held = list(k_).index("human/a/a-c3")
    v_[held] += 1.0
    np.savez(path, keys=k_, vectors=v_)
    with pytest.raises(typer.BadParameter, match="after its sidecar's date"):
        T.check_vectors(text_rec, path, rec, labels)
    os.utime(path, (made - 2, made - 2))                                      # ... and a forged time gets by here:
    report, _ = T.check_vectors(text_rec, path, rec, labels)                  # the record has no digest to hold it to
    assert not report["diagnostic"]
    lock = tmp_path / "lock.json"                                             # the lock's md5 from the first reading
    T.open_lock(lock, dict(source="human"), dict(text=str(tmp_path)), [])
    assert T.pin_vectors(lock, tmp_path, path, "the-md5-at-the-first-reading")["md5"] == "the-md5-at-the-first-reading"
    with pytest.raises(typer.BadParameter, match="when first\n?.*read|first"):
        T.pin_vectors(lock, tmp_path, path, report["md5"])
    assert T.pin_vectors(lock, tmp_path / "another-run", path, report["md5"])["md5"] == report["md5"]
    with pytest.raises(typer.BadParameter, match="md5"):                      # a record that does hold a digest
        T.check_vectors(dict(text_rec, md5="0" * 32), path, rec, labels)
    v_[list(k_).index("human/a/a-c0")] += 1.0                                 # a track training drew
    np.savez(path, keys=k_, vectors=v_)
    os.utime(path, (made - 2, made - 2))
    with pytest.raises(typer.BadParameter, match="scale of the training tracks"):
        T.check_vectors(text_rec, path, rec, labels)
    assert T.check_vectors(text_rec, path, rec, labels, swap=True)[0]["diagnostic"]


def test_the_unseen_tissue_test_names_its_two_kinds_of_reading():
    T = _load("described_tracks_unseen_tissue_test")
    assert T.NO_FIT == "prediction without any fitting" and T.FIT == "fitting on held-out tissue measurements"
    src = inspect.getsource(T.main)
    assert "NO_FIT: dict(" in src and "FIT: dict(" in src and "for section, fitted in ((NO_FIT, False), (FIT, True))" in src
    doc = " ".join(T.__doc__.split())
    assert "kidney" in doc and "salivary gland" in doc and "--also-held-out putamen" in doc and "--lock" in doc
    assert 'default="kidney"' not in src and "salivary" not in src            # the split is given, not built in
