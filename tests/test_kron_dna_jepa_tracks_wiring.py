"""The training loop's side of --jepa-track-dims: split pieces' binned head outputs joined as the unsplit forward
gives them, per-base outputs as bin means, and the option checks."""
from __future__ import annotations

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


def _jepa_tracks():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "jepa_tracks_predictor", Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py")
    JT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(JT)
    return JT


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
