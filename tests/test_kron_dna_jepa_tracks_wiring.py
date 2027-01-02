"""The training loop's side of --jepa-track-dims: split pieces' binned head outputs joined as the unsplit forward
gives them, per-base outputs as bin means, and the option checks."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from kron_dna import cli as C
from kron_dna import genome as G

import test_kron_dna_jepa_block as JB
from test_kron_dna_jepa_block import jgenomes  # noqa: F401  (fixture)
from test_kron_dna_multigenome import run


@pytest.mark.parametrize("by", ["length", "rows"])
def test_split_pieces_join_into_the_whole(by):
    torch.manual_seed(0)
    whole = {"a": torch.randn(2, 16, 3), "b": torch.randn(2, 16, 5)}
    if by == "length":                         # two stretches of the window, both rows
        cuts = [(slice(0, 2), 0, 1024), (slice(0, 2), 1024, 2048)]
    else:                                      # one row each, the whole window
        cuts = [(slice(0, 1), 0, 2048), (slice(1, 2), 0, 2048)]
    pieces = [G.SplitPiece(rows=r, start=s, end=e, device=torch.device("cpu"),
                           x={n: t[r, s // 128:e // 128] for n, t in whole.items()}, x_at=(s, e))
              for r, s, e in cuts]
    got = C.gather_track_outputs(pieces, ["a", "b"], 128, 2, 2048, "cpu")
    assert all(torch.equal(got[n], whole[n]) for n in whole)


def test_bin_means():
    x = torch.arange(2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3)
    got = C.bin_means(x, 4)
    assert got.shape == (2, 2, 3) and torch.allclose(got, x.reshape(2, 2, 4, 3).mean(2))


@pytest.mark.parametrize("more,words", [
    (["--jepa-track-dims", "16"], "needs --jepa-weight"),
    (JB.JEPA + ["--jepa-track-dims", "16"], "needs --jepa-weight > 0 and --jepa-block-share"),
    (JB.JEPA + ["--jepa-block-share", "0.2", "--jepa-track-dims", "16"], "binned --xhead heads"),
])
def test_option_checks(jgenomes, tmp_path, monkeypatch, more, words):
    JB.stub_jepa(monkeypatch)
    from kron_dna import cli as new
    res, _ = run(new, monkeypatch, jgenomes["root"], tmp_path / "bad", JB.SMALLJ + ["--steps", "2", "--batch-size", "2"]
                 + more)
    assert res.exit_code != 0 and words in " ".join(res.output.replace("│", " ").split())


def test_a_deeper_recipe_keeps_its_slow_heads_only_when_asked_and_the_default_is_what_every_run_had():
    """``--n-layers 12`` alone drops the slow heads (the recipe gave them to 384 x 9 only), so depth and slow
    heads would change together; ``extend`` keeps the nine layers' rows and gives the added layers the ninth's,
    ``window`` cuts every range to the training window, ``none`` drops them. The default is unchanged."""
    import importlib.util
    from dataclasses import asdict
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "jepa_tracks_recipe", Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py")
    JT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(JT)
    nine = JT.dna_recipe()
    assert nine.layer_tiers == JT.RECIPE_TIERS and (nine.n_heads, nine.head_dim, nine.n_layers) == (8, 128, 9)
    assert nine.coarse_ratio == 0                                   # no attention block is built
    assert JT.dna_recipe(384, 12).layer_tiers == [] and JT.dna_recipe(256, 9).layer_tiers == []     # as before
    deep = JT.dna_recipe(384, 12, tiers="extend")
    assert deep.layer_tiers[:9] == JT.RECIPE_TIERS
    assert deep.layer_tiers[9:] == [[l, 2, lo, hi] for l in (9, 10, 11) for lo, hi in ((3000, 30000), (30000, 300000))]
    a, b = asdict(JT.dna_recipe(384, 9, tiers="extend")), asdict(nine)
    assert a == b                                                   # at nine layers extend is the run's own recipe
    cut = JT.dna_recipe(384, 12, tiers="window", window=131072).layer_tiers
    assert {(lo, hi) for _, _, lo, hi in cut} == {(3000, 30000), (30000, 131072)} and len(cut) == 15
    assert {(lo, hi) for _, _, lo, hi in JT.tiers_for(9, "window", 32768)} == {(3000, 30000), (16384, 32768)}
    assert JT.dna_recipe(384, 6, tiers="extend").layer_tiers == [r for r in JT.RECIPE_TIERS if r[0] < 6]
    assert JT.dna_recipe(384, 12, tiers="none").layer_tiers == []
    wide = JT.dna_recipe(384, 9, n_heads=6, head_dim=96)
    assert (wide.n_heads, wide.head_dim) == (6, 96)
    with pytest.raises(ValueError, match="slow heads take 4 heads"):
        JT.dna_recipe(384, 9, n_heads=4)
    with pytest.raises(ValueError, match="extend, window or none"):
        JT.dna_recipe(384, 9, tiers="deep")


def test_a_checkpoint_from_before_an_option_resumes_as_the_same_settings():
    """A resume compares the saved track settings with those asked now. A checkpoint written before ``pred_kind``
    and ``track_heads`` existed lacks them; filled with their defaults it is the same run, and a real change
    (another predictor) still differs."""
    from kron_dna import jtrack as J

    now = J.JTrackConfig(channels=[5, 3], stores=["a", "b"]).to_dict()
    old = {k: v for k, v in now.items() if k not in ("pred_kind", "pred_width", "pred_blocks", "pred_heads", "track_heads")}
    assert old != now and J.filled(old) == now
    assert J.filled(old) != J.JTrackConfig(channels=[5, 3], stores=["a", "b"], pred_kind="kronlstm").to_dict()


#: Options of ``jepa_tracks.py train`` that change no weight and no number of the run: where it reads and writes,
#: how often it reports, evaluates and saves, and how it saves memory. Every other option must be in the record.
NOT_IN_THE_RECORD = {"out", "stores_from", "store", "labels", "grad_probe_every", "checkpoint_core", "log_every",
                     "eval_every", "eval_windows", "save_every", "keep", "workers", "device"}
#: (merged with the described tracks, 2 Jan 2027) options the record holds under another name: the two ways to
#: leave lookup vectors out are ``only`` and ``alone`` of ``described.description_vectors``
#: (``kron_dna.jtrack.DescribedInput.set_text``), which the test below reads from a real run's record
UNDER_ANOTHER_NAME = {"description_vectors_only", "description_text_alone"}


def test_the_run_record_names_every_option_that_shapes_the_model_or_its_training():
    """Two twins must differ in their records by the option that was changed (the trainer, 20 Dec: the width twins
    ``--d-z 64`` and ``--d-z 256`` had records equal to the control's but for parameter counts)."""
    import ast
    import re
    from pathlib import Path

    src = (Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py").read_text()
    train = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "train")
    options = [a.arg for a in train.args.args + train.args.kwonlyargs]
    start = src.index("record = dict(code=code")
    block = src[start:src.index('with open(out / "manifest.txt"', start)]
    unnamed = [o for o in options if not re.search(rf"\b{o}\b", block)]
    assert set(unnamed) == NOT_IN_THE_RECORD | UNDER_ANOTHER_NAME, \
        sorted(set(unnamed) ^ (NOT_IN_THE_RECORD | UNDER_ANOTHER_NAME))
    from kron_dna import jtrack as J
    first = J.DescribedInput(dict(fields=["assay"], keys=dict(assay=["unknown", "x"])), 8, 16, 0, 1, text=3,
                             text_only=True, text_alone=False)
    kept = first.set_text(np.zeros((4, 3), dtype=np.float32) + np.arange(4, dtype=np.float32)[:, None], [1, 2, 3])
    assert kept["only"] is True and kept["alone"] is False      # what ``description_vectors=text_file`` records
    assert {"d_z", "weight_decay", "clip"} <= set(options) - set(unnamed)


def _load_trainer():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "jepa_tracks_sources", Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py")
    JT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(JT)
    return JT


def test_a_source_without_stores_draws_from_every_sequence_and_reads_dna_alone(monkeypatch):
    """A genome without tracks (Anton, 20 Dec: the JEPA's data at least KronGenome's, many species): no table, its
    windows from any sequence with room, the prepared genome's own held-out flags, and a read gives bases only."""
    import numpy as np

    JT = _load_trainer()

    class FakeGenome:
        def __init__(self, name):
            self.bases = (np.arange(40_000) % 4).astype(np.uint8)
            self.contigs = [dict(chrom="NC_000001.1", start=0, end=20_000, offset=0, held_out=False),
                            dict(chrom="NW_000002.1", start=0, end=20_000, offset=20_000, held_out=True)]

    monkeypatch.setattr(JT, "Genome", FakeGenome)
    s = JT.Source(dict(name="frog", genome="frog", share=0.01), finest=8, window=8192, cell=64)
    assert s.table is None and s.grid == 128
    assert [c[0] for c in s.train] == ["NC_000001.1"] and [c[0] for c in s.val] == ["NW_000002.1"]
    rng = np.random.default_rng(0)
    off = s.draw(rng)
    assert off is not None and off % 128 == 0 and off + 8192 <= 20_000
    held = s.draw(rng, train=False)
    assert held is not None and held >= 20_000
    codes, x, cov, con, seg, pair = s.read(off, False)
    assert codes.shape == (8192,) and x.size == 0 and cov.size == 0 and con is None and seg is None and pair is None
    assert s.partner(rng, off) is None                                 # no far maps: no second window
    flipped, *_ = s.read(off, True)
    assert (flipped == (3 - codes[::-1])).all()                        # the other strand
    none = JT.Source(dict(name="frog", genome="frog", share=0.01, held_out=[]), finest=8, window=8192, cell=64)
    assert len(none.train) == 2 and none.draw(rng, train=False) is None    # nothing held out: no held-out window


def test_the_trainer_names_the_masked_base_options_in_its_record_and_log_columns():
    from pathlib import Path

    src = (Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py").read_text()
    assert "mlm_weight=mlm_weight, mlm_mask=mlm_mask" in src and '"mlm", "mlm_bases", "contact"' in src
    assert "pair_weight=pair_weight, pair_share=pair_share, pair_grad=pair_grad" in src and '"pair_r"]' in src


def test_a_batch_carries_its_windows_contact_targets_padded_and_none_when_no_window_has_any():
    import numpy as np

    JT = _load_trainer()
    codes = np.zeros(256, dtype=np.int64)
    x, cov = np.zeros((4, 3), dtype=np.float32), np.ones(3, dtype=bool)
    assert JT.collate([(codes, x, cov, None, None, None)])[3] is None
    a = (np.array([0, 0, 1, 1]), np.ones((2, 5, 3), dtype=np.float32))
    b = (np.array([0, 1, 2, 2]), np.full((3, 5, 3), 2.0, dtype=np.float32))
    c, _, _, con, seg = JT.collate([(codes, x, cov, a, None, None), (codes, x, cov, None, None, None), (codes, x, cov, b, None, None)])[:5]
    assert seg is None
    cells, target = con
    assert c.shape == (3, 256) and cells.tolist() == [[0, 0, 1, 1], [-1, -1, -1, -1], [0, 1, 2, 2]]
    assert target.shape == (3, 3, 5, 3)
    assert bool(torch.isnan(target[0, 2]).all()) and bool(torch.isnan(target[1]).all())     # past its cells; no maps
    assert float(target[0, :2].mean()) == 1.0 and float(target[2].mean()) == 2.0


def test_a_store_of_short_records_gives_packed_windows_with_segments_and_its_own_held_out_records(monkeypatch):
    """The mitochondria (Anton, 20 Dec: every training species' mitochondrion in training): records of 16 kb
    against a window of 131 kb, so a window is several records, each a segment of its own."""
    import numpy as np

    JT = _load_trainer()

    class FakeMito:
        def __init__(self, name):
            self.bases = np.concatenate([np.full(3000, 0), np.full(5000, 1), np.full(4000, 2), np.full(500, 3)]).astype(np.uint8)
            self.contigs = [dict(chrom="NC_a", start=0, end=3000, offset=0, held_out=False, circular=True),
                            dict(chrom="NC_b", start=0, end=5000, offset=3000, held_out=False, circular=True),
                            dict(chrom="NC_c", start=0, end=4000, offset=8000, held_out=True, circular=True),
                            dict(chrom="NC_d", start=0, end=500, offset=12000, held_out=False, circular=False)]

    monkeypatch.setattr(JT, "Genome", FakeMito)
    s = JT.Source(dict(name="mitochondria", genome="mito", records=True, share=0.05), finest=8, window=8192, cell=64)
    assert s.table is None and len(s.train) == 2 and len(s.val) == 1          # the 500-base record is too short
    rng = np.random.default_rng(0)
    o = s.draw(rng)
    codes, x, cov, con, seg, pair = s.read(o, False)
    assert codes.shape == (8192,) and seg.shape == (128,) and x.size == 0 and con is None and pair is None
    assert s.partner(rng, o) is None                                   # packed records have no partner window
    assert set(codes.tolist()) <= {0, 1, 4} and len(np.unique(seg)) >= 2      # training records only, several of them
    again = s.read(o, False)
    assert (again[0] == codes).all()                                          # the same draw reads the same window
    held = s.read(s.draw(rng, train=False), False)
    assert set(held[0].tolist()) <= {2, 4}                                    # held-out records only
    f = s.read(o, True)
    assert (f[0] == JT.G.reverse_complement(codes)).all() and (f[4] == seg[::-1]).all()
    batch = JT.collate([s.read(o, False), s.read(o, True)])
    assert batch[4].shape == (2, 128) and batch[3] is None and batch[5] is None


def test_focus_draws_leave_every_other_draw_as_it_was(monkeypatch, tmp_path):
    """--focus-draws on this code line: a records source, a source without a focus map and every held-out draw give
    what they gave before for the same seed; with 0 or 1 so does a source with a map; with 8 a source without
    tracks that names a map has its training windows where the map is marked, inside its training part."""
    import json

    import numpy as np
    import typer

    JT = _load_trainer()

    class FakeGenome:
        def __init__(self, name):
            self.bases = (np.arange(600_000) % 4).astype(np.uint8)
            self.contigs = [dict(chrom="NC_000001.1", start=0, end=400_000, offset=0, held_out=False),
                            dict(chrom="NW_000002.1", start=0, end=200_000, offset=400_000, held_out=True)]

    class FakeMito:
        def __init__(self, name):
            self.bases = np.concatenate([np.full(3000, 0), np.full(5000, 1), np.full(4000, 2)]).astype(np.uint8)
            self.contigs = [dict(chrom="NC_a", start=0, end=3000, offset=0, held_out=False, circular=True),
                            dict(chrom="NC_b", start=0, end=5000, offset=3000, held_out=False, circular=True),
                            dict(chrom="NC_c", start=0, end=4000, offset=8000, held_out=True, circular=True)]

    def before(s, rng, train=True):                      # Source.draw as it was before the option
        rows = s.train if train else s.val
        if not rows:
            return None
        for _ in range(200):
            off = JT.J.draw_window(rows, s.window, s.grid, rng)
            if s._fits(off, train):
                return off
        return None

    def same(s, train):
        a, b = np.random.default_rng(7), np.random.default_rng(7)
        return [s.draw(a, train) for _ in range(50)] == [before(s, b, train) for _ in range(50)]

    cells = 600_000 // 128 + 1
    focus = np.zeros((cells, 2), dtype=np.uint8)
    focus[300_000 // 128:400_000 // 128, 1] = 255          # "exons": the last quarter of the training sequence
    focus[400_000 // 128:, 1] = 255                        # and the whole held-out one
    focus.tofile(tmp_path / "focus.u8")
    meta = dict(genome="frog", bin=128, cells=cells, columns=["label:promoter", "label:exon"])
    (tmp_path / "focus.json").write_text(json.dumps(meta))
    base = dict(name="frog", genome="frog", share=1.0)

    monkeypatch.setattr(JT, "Genome", FakeGenome)
    plain = JT.Source(dict(base), finest=8, window=8192, cell=64)
    mapped = JT.Source(dict(base, focus_map=str(tmp_path)), finest=8, window=8192, cell=64)
    assert plain.focus is None and plain.focus_draws == 0 and mapped.table is None and mapped.focus_cols == [1]
    for k in (0, 1, 8):
        plain.focus_draws = mapped.focus_draws = k
        assert same(plain, True) and same(plain, False)    # no map: the option changes nothing
        assert same(mapped, False)                         # held-out windows: drawn evenly whatever is set
        assert same(mapped, True) == (k <= 1)              # 0 or 1: off

    share = lambda offs: float(np.mean([JT.J.window_focus(mapped.focus, mapped.focus_cols, o, 8192, 128)  # noqa: E731
                                        for o in offs]))
    rng = np.random.default_rng(3)
    mapped.focus_draws = 0
    even = [mapped.draw(rng) for _ in range(300)]
    mapped.focus_draws = 8
    kept = [mapped.draw(rng) for _ in range(300)]
    assert all(o is not None and o % 128 == 0 and o + 8192 <= 400_000 for o in kept)     # the training part only
    assert 0.15 < share(even) < 0.35 and share(kept) > 0.7
    mapped.focus_floor = 1000.0                            # a floor far above any share: evenly again
    assert share([mapped.draw(rng) for _ in range(300)]) < 0.4

    split = np.zeros(600_000, dtype=np.uint8)              # a per-base split: training is the first half of it
    split[:200_000] = 1
    split.tofile(tmp_path / "split.u8")
    by_split = JT.Source(dict(base, focus_map=str(tmp_path), split=str(tmp_path / "split.u8")), finest=8,
                         window=8192, cell=64)
    by_split.focus_draws = 8
    assert same(by_split, False) and all(o + 8192 <= 200_000 + 1024 for o in (by_split.draw(rng) for _ in range(50)))

    with pytest.raises(typer.BadParameter, match="the focus map is of frog"):
        JT.Source(dict(base, genome="toad", focus_map=str(tmp_path)), finest=8, window=8192, cell=64)
    with pytest.raises(ValueError, match="no column"):
        JT.Source(dict(base, focus_map=str(tmp_path), focus_columns=["label:CDS"]), finest=8, window=8192, cell=64)

    monkeypatch.setattr(JT, "Genome", FakeMito)
    rec = JT.Source(dict(name="mitochondria", genome="mito", records=True), finest=8, window=8192, cell=64)
    assert rec.focus is None and rec.focus_draws == 0
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    drawn = [(rec.draw(a), rec.draw(a, train=False)) for _ in range(20)]
    rec.focus_draws, rec.focus_floor = 8, 0.5
    assert drawn == [(rec.draw(b), rec.draw(b, train=False)) for _ in range(20)]
    assert drawn[0][0] == ("records", True, drawn[0][0][2])
    with pytest.raises(typer.BadParameter, match="does not go with"):
        JT.Source(dict(name="mitochondria", genome="mito", records=True, focus_map=str(tmp_path)), finest=8,
                  window=8192, cell=64)


_jepa_tracks = _load_trainer


def test_pred_layers_and_pred_hidden_are_options_of_train_at_the_config_s_defaults():
    """``train`` takes ``--pred-layers`` and ``--pred-hidden``, and leaving them out gives the config's own
    defaults, the predictor of every run before the options."""
    import inspect

    from kron_dna import jtrack as J

    JT = _jepa_tracks()
    sig = inspect.signature(JT.train).parameters
    assert sig["pred_layers"].default.default == J.JTrackConfig().pred_layers == 2
    assert sig["pred_hidden"].default.default == J.JTrackConfig().pred_hidden == 512
    from typer.main import get_command
    opts = {o for p in get_command(JT.app).commands["train"].params for o in p.opts}
    assert {"--pred-layers", "--pred-hidden"} <= opts


def test_the_record_names_the_per_cell_predictor_s_depth_and_width_and_kronlstm_refuses_them():
    """The record's ``predictor`` entry names layers and hidden for the mlp kind, so a reader can confirm the
    setting from the manifest; with ``--pred-kind kronlstm`` a non-default depth or width is refused, and the
    defaults pass with that kind's own settings in the entry."""
    import typer

    JT = _jepa_tracks()
    assert JT.predictor_entry("mlp") == dict(kind="mlp", layers=2, hidden=512)
    assert JT.predictor_entry("mlp", 0, 512) == dict(kind="mlp", layers=0, hidden=512)
    assert JT.predictor_entry("mlp", 3, 1024) == dict(kind="mlp", layers=3, hidden=1024)
    assert JT.predictor_entry("kronlstm", 2, 512, 96, 3, 6) == dict(kind="kronlstm", width=96, blocks=3, heads=6)
    for layers, hidden in ((0, 512), (3, 512), (2, 1024)):
        with pytest.raises(typer.BadParameter, match="are --pred-kind mlp's"):
            JT.predictor_entry("kronlstm", layers, hidden)
    with pytest.raises(typer.BadParameter, match="0 or more"):
        JT.predictor_entry("mlp", -1, 512)
    with pytest.raises(typer.BadParameter, match="1 or more"):
        JT.predictor_entry("mlp", 2, 0)
    with pytest.raises(typer.BadParameter, match="mlp or kronlstm"):
        JT.predictor_entry("attention")
    assert JT.predictor_words(JT.predictor_entry("mlp")) == "per cell, 2 hidden layers of 512"
    assert JT.predictor_words(JT.predictor_entry("mlp", 1, 64)) == "per cell, 1 hidden layer of 64"
    assert JT.predictor_words(JT.predictor_entry("mlp", 0)) == "per cell, one linear map"
    assert JT.predictor_words(JT.predictor_entry("kronlstm")) == "2 KronLSTM blocks at 128 along the window"


def test_a_checkpoint_resumes_at_the_predictor_s_default_depth_and_width_and_is_refused_at_others():
    """The resume comparison, as ``train`` makes it (``trained_with(saved, first) != the settings asked``). A
    checkpoint whose saved settings lack ``pred_layers`` and ``pred_hidden`` was trained at their defaults: it
    is the same run with the options left out, and another run with either option set. A checkpoint that
    recorded a depth is refused at any other. Both checkpoint layouts are compared: per-source ``sources`` and
    the single ``jt`` of the first runs."""
    from kron_dna import jtrack as J

    JT = _jepa_tracks()

    def asked(**kw):
        return {"human": J.JTrackConfig(channels=[5, 3], stores=["a", "b"], d_dna=384, d_z=128, **kw).to_dict()}

    now = asked()
    before = {k: v for k, v in now["human"].items() if k not in ("pred_layers", "pred_hidden")}
    assert "pred_layers" in now["human"] and "pred_hidden" in now["human"] and before != now["human"]
    for saved in (dict(sources={"human": before}), dict(jt=before)):
        assert JT.trained_with(saved, "human") == now
        assert JT.trained_with(saved, "human") != asked(pred_layers=0)
        assert JT.trained_with(saved, "human") != asked(pred_layers=3)
        assert JT.trained_with(saved, "human") != asked(pred_hidden=1024)
    shallow = dict(sources=asked(pred_layers=0))
    assert JT.trained_with(shallow, "human") == asked(pred_layers=0)
    assert JT.trained_with(shallow, "human") != now
