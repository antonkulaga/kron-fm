"""``jepa_tracks.py train --shared-track-model`` (``kron_dna.jtrack.share_track_models``): one track encoder and
one predictor for all described sources, in place of one of each per source. Off, the trainer is the one it was,
tensor for tensor; on, the described sources' weights are the same objects, a step on one source moves what
another is read with, the checkpoint says so and resumes, and the unseen-species test asks THE shared predictor.
CPU only: the trainer's own loop on toy genomes (``--device cpu``)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from kron_dna import jtrack as J

from test_kron_dna_described_tracks_unseen_species_test import BIN, CELL, KINDS, WINDOW, S, call, toy  # noqa: F401
from test_kron_dna_jepa_described_tracks import config

BASE = "d38e6806c57ce44b709ff82f943803e7e6ea34fa"        # the trainer before the option: what "off" must equal
SHARED_KEYS = ("blocks.", "out_norm.", "out.")


def train(S, tmp_path, out: Path, specs: list, *more, steps: int = 4, app=None):
    """The trainer's own loop on the toy sources, on a CPU: two windows a step, a checkpoint every second step.
    ``app``: another trainer's (the one before the option, which has no ``--device`` and is given none)."""
    from typer.testing import CliRunner

    lst = tmp_path / f"sources-{'-'.join(s['name'] for s in specs)}.json"
    lst.write_text(json.dumps(specs))
    return CliRunner().invoke(app or S.JT.app, [
        "train", str(out), "--sources", str(lst), "--finest", str(CELL), "--cell", str(CELL), "--window", str(WINDOW),
        "--batch", "2", "--steps", str(steps), "--d-model", "32", "--n-layers", "2", "--n-heads", "2", "--head-dim",
        "16", "--d-z", "6", "--track-width", "16", "--track-layers", "1", "--pred-layers", "1", "--pred-hidden", "12",
        "--dtype", "fp32", "--bank", "4", "--warmup", "2", "--lr", "0.01", "--draw-tracks", "4", "--describe-width",
        "8", "--describe-hidden", "16", "--save-every", "2", "--eval-every", "2",
        "--log-every", "2", "--eval-windows", "3", "--workers", "1", "--keep", "",
        *(["--device", "cpu"] if app is None else []), *more])


def said(r) -> str:
    """A call's output as one line: an error comes in a box, wrapped."""
    return " ".join(r.output.replace("│", " ").split())


def described(tmp_path, *more) -> list:
    return ["--describe-tracks", str(tmp_path / "labels.tsv"), "--single-ask-share", "0.25", *more]


def sources(tmp_path, monkeypatch, S, text: str = "") -> list:
    """The toy genomes, stores and label table of the unseen-species test (its hand-made run is not read here):
    liver_a, liver_b, liver_c and liver_u. The trainer sets ``genome.LEAN_CONV``; the test gives it back."""
    toy(tmp_path, monkeypatch, S, text)
    monkeypatch.setattr(S.JT.G, "LEAN_CONV", S.JT.G.LEAN_CONV)
    return json.loads((tmp_path / "full.json").read_text())


def record_of(run: Path) -> dict:
    return json.loads([l for l in open(run / "manifest.txt") if l.startswith("record: ")][-1][len("record: "):])


def tensors(state, at: str = "") -> dict:
    """Every tensor of a checkpoint, by its path."""
    out = {}
    if isinstance(state, torch.Tensor):
        out[at] = state
    elif isinstance(state, dict):
        for k, v in state.items():
            out.update(tensors(v, f"{at}/{k}"))
    elif isinstance(state, (list, tuple)):
        for i, v in enumerate(state):
            out.update(tensors(v, f"{at}/{i}"))
    return out


# --------------------------------------------------------------------------------------------------------- off

def test_off_the_trainer_is_the_one_before_the_option_tensor_for_tensor(S, tmp_path, monkeypatch):
    """The same toy run by this trainer without the option and by the trainer of the commit before it
    (:data:`BASE`, read from the repository's history and given ``--device`` alone, three lines): every tensor of
    the checkpoint, the optimizer's included, the record and the metrics are equal. Skipped where the history is
    not at hand. A later change that moves every run's numbers on purpose ends this test's use: delete it then."""
    import importlib.util

    got = subprocess.run(["git", "-C", str(Path(__file__).parent), "show", f"{BASE}:scripts/kron_dna/jepa_tracks.py"],
                         capture_output=True, text=True)
    if got.returncode:
        pytest.skip(f"the trainer of {BASE} is not in this checkout's history")
    old = got.stdout
    seeded = "    torch.manual_seed(seed)\n    G.LEAN_CONV = True\n"
    for a, b in (('    dev = torch.device("cuda")\n    torch.cuda.init()\n' + seeded,
                  '    dev = torch.device("cpu")\n' + seeded),
                 ("{torch.cuda.max_memory_allocated() / 2 ** 30:.1f}", "{0.0:.1f}")):
        assert old.count(a) == 1
        old = old.replace(a, b)
    (tmp_path / "base").mkdir()
    (tmp_path / "base" / "jepa_tracks_base.py").write_text(old)
    spec = importlib.util.spec_from_file_location("jepa_tracks_base", tmp_path / "base" / "jepa_tracks_base.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)

    specs = sources(tmp_path, monkeypatch, S)[:3]
    specs[2] = dict(specs[2], name="plain")                       # no row in the label table: not described
    more = described(tmp_path)
    r = train(S, tmp_path, tmp_path / "now", specs, *more)
    assert r.exit_code == 0, r.output
    r0 = train(S, tmp_path, tmp_path / "before", specs, *more, app=base.app)
    assert r0.exit_code == 0, r0.output
    now = torch.load(tmp_path / "now" / "checkpoint.pt", weights_only=False)
    before = torch.load(tmp_path / "before" / "checkpoint.pt", weights_only=False)
    assert list(now) == list(before) and "shared_track_model" not in now
    a, b = tensors(now), tensors(before)
    assert list(a) == list(b) and len(a) > 50
    assert [k for k in a if not torch.equal(a[k], b[k])] == []
    ra, rb = record_of(tmp_path / "now"), record_of(tmp_path / "before")
    assert list(ra) == list(rb) and "shared_track_model" not in ra
    assert {k: v for k, v in ra.items() if k != "code"} == {k: v for k, v in rb.items() if k != "code"}
    assert (tmp_path / "now" / "metrics.csv").read_text() == (tmp_path / "before" / "metrics.csv").read_text()
    # and nothing of the sources is one object: a predictor and a track encoder each
    assert not J.shared_state_differs(now["track"], now["pred"], ["liver_a"])
    assert J.shared_state_differs(now["track"], now["pred"], ["liver_a", "liver_b"])


def test_the_option_is_off_by_default_and_needs_described_tracks(S, tmp_path, monkeypatch):
    import inspect

    assert inspect.signature(S.JT.train).parameters["shared_track_model"].default.default is False
    specs = sources(tmp_path, monkeypatch, S)[:2]
    r = train(S, tmp_path, tmp_path / "o", specs, "--shared-track-model")
    assert r.exit_code != 0 and "--shared-track-model goes with --describe-tracks" in said(r)


# ---------------------------------------------------------------------------------------------------------- on

def models(shared: bool, seed: int = 0):
    """Two described sources of different tables as the trainer builds them, and their first layer."""
    torch.manual_seed(seed)
    cs = dict(a=config(5), b=config(9))
    trk = torch.nn.ModuleDict({n: J.TrackEncoder(c) for n, c in cs.items()})
    pred = torch.nn.ModuleDict({n: J.Predictor(c) for n, c in cs.items()})
    if shared:
        assert J.share_track_models(trk, pred, ["a", "b"]) == ["a", "b"]
    return trk, pred


def test_the_shared_weights_are_one_object_and_a_source_keeps_what_its_table_decides():
    own_t, own_p = models(False)
    trk, pred = models(True)
    assert pred["a"] is pred["b"] and own_p["a"] is not own_p["b"]
    for part in J.SHARED_TRACK_PARTS:
        assert getattr(trk["a"], part) is getattr(trk["b"], part)
    # the first source's weights are the shared ones, as that source drew them without the option
    assert all(torch.equal(v, own_t.state_dict()[k]) for k, v in trk.state_dict().items() if k.startswith("a."))
    assert all(torch.equal(v, own_p.state_dict()[k]) for k, v in pred.state_dict().items() if k.startswith("a."))
    # per source: the columns' running statistics and what the first layer knows of each column, sized by its table
    assert trk["a"].inorm is not trk["b"].inorm
    per_source = {"inorm.mean", "inorm.var", "desc_index", "desc_sub", "desc_weight"}
    for n, width in (("a", 5), ("b", 9)):
        mine = {k for k, _ in trk[n].named_buffers()} - {"signed"}
        assert mine == per_source and trk[n].inorm.mean.shape == (width,) and trk[n].desc_index.shape[0] == width
    # the state's keys are the ones they were, so every reader of "<source>.<name>" reads a shared run too; the
    # optimizer gets each shared weight once, and there are fewer of them
    assert list(trk.state_dict()) == list(own_t.state_dict()) and list(pred.state_dict()) == list(own_p.state_dict())
    assert {k.split(".", 1)[1] for k, v in trk.named_parameters()} == \
        {k.split(".", 1)[1] for k, v in own_t.named_parameters() if k.startswith("a.")}
    count = lambda m: sum(p.numel() for p in m.parameters())                        # noqa: E731
    assert count(trk) * 2 == count(own_t) and count(pred) * 2 == count(own_p)
    assert not J.shared_state_differs(trk.state_dict(), pred.state_dict(), ["a", "b"])
    differ = J.shared_state_differs(own_t.state_dict(), own_p.state_dict(), ["a", "b"])
    assert differ and all(k.startswith("b.") for k in differ)
    assert not any(k.split(".", 1)[1].startswith(("inorm", "desc_")) for k in differ)
    # only described sources are shared, and only like with like
    plain = torch.nn.ModuleDict(dict(a=J.TrackEncoder(config(5)), c=J.TrackEncoder(config(5, desc_width=0,
                                                                                            desc_fields=[]))))
    plain_p = torch.nn.ModuleDict(dict(a=J.Predictor(config(5)), c=J.Predictor(config(5, desc_width=0))))
    with pytest.raises(ValueError, match="have no descriptions"):
        J.share_track_models(plain, plain_p, ["a", "c"])
    wide = torch.nn.ModuleDict(dict(a=J.TrackEncoder(config(5)), c=J.TrackEncoder(config(5, track_layers=2))))
    with pytest.raises(ValueError, match="differ in the shape of blocks"):
        J.share_track_models(wide, torch.nn.ModuleDict(dict(a=J.Predictor(config(5)), c=J.Predictor(config(5)))),
                             ["a", "c"])


@pytest.mark.parametrize("shared", [True, False])
def test_a_step_on_one_source_moves_what_another_source_is_read_with(shared):
    """Source a's window alone gives the gradient; the predictor and the track encoder that source b is read
    with move when the track model is shared, and stay when each source has its own."""
    trk, pred = models(shared)
    first = J.DescribedInput(dict(fields=list(J.DESCRIBED_FIELDS), keys={f: ["unknown", "x", "y"]
                                                                       for f in J.DESCRIBED_FIELDS}), 8, 16, 16, 1)
    g = torch.Generator().manual_seed(3)
    for n, width in (("a", 5), ("b", 9)):
        trk[n].describe(torch.randint(0, 3, (width, 4), generator=g).numpy(), np.zeros(width, dtype=np.int64),
                        np.ones(width, dtype=np.float32))
    for lin in (pred["a"].ask_in, pred["a"].ask_out, pred["b"].ask_in, pred["b"].ask_out):
        torch.nn.init.normal_(lin.weight, std=0.5, generator=g)
    trk.eval()                                                   # the running statistics stay as they are

    def read(n: str, width: int):
        x = torch.rand(2, 12, 3, generator=torch.Generator().manual_seed(7)) * 4
        drawn = torch.tensor([[0, 1, 2], [2, 3, 4]]) % width
        ok = torch.ones(2, 3, dtype=torch.bool)
        h = torch.randn(2, 12, 12, generator=torch.Generator().manual_seed(8))
        zt = trk[n](x, ok, drawn=drawn, first=first)[1]
        return pred[n](h, trk[n].asked(drawn, ok, first)), zt

    before = [t.detach().clone() for t in read("b", 9)]
    opt = torch.optim.SGD([*trk.parameters(), *pred.parameters()], lr=0.1)
    zp, zt = read("a", 5)
    (zp - zt).pow(2).mean().backward()
    assert (pred["b"].net[0].weight.grad is not None) == shared
    assert (trk["b"].out.weight.grad is not None) == shared
    opt.step()
    after = read("b", 9)
    for was, now in zip(before, after):
        assert torch.equal(was, now.detach()) != shared


def test_a_shared_map_is_scaled_once_for_all_its_sources():
    torch.manual_seed(0)
    lin = torch.nn.Linear(4, 6)
    xs = [torch.randn(50, 4) * s for s in (1.0, 3.0)]
    f, spreads = J.unit_scale_shared_(lin, [lin(x) for x in xs], [3.0, 1.0])
    assert spreads[1] > 2 * spreads[0] and f == pytest.approx(1.0 / (0.75 * spreads[0] + 0.25 * spreads[1]))
    after = [float(lin(x).detach().std(0).mean()) for x in xs]
    assert 0.75 * after[0] + 0.25 * after[1] == pytest.approx(1.0, abs=1e-5)
    g, _ = J.unit_scale_shared_(lin, [lin(xs[0])])
    assert float(lin(xs[0]).detach().std(0).mean()) == pytest.approx(1.0, abs=1e-5)
    assert g == pytest.approx(1 / after[0], rel=1e-5)


def test_a_shared_run_trains_saves_and_resumes_on_a_cpu(S, tmp_path, monkeypatch):
    specs = sources(tmp_path, monkeypatch, S)[:3]
    specs[2] = dict(specs[2], name="plain")                       # no row in the label table: its own models
    more = described(tmp_path, "--shared-track-model")
    out = tmp_path / "shared"
    r = train(S, tmp_path, out, specs, *more)
    assert r.exit_code == 0, r.output
    assert "shared track model: one track encoder and one predictor for 2 described sources (liver_a, liver_b)" \
        in r.output and "with their own encoder and predictor: plain" in r.output
    assert "start: the shared track encoder's state scaled by" in r.output
    assert "start: liver_a: track state scaled" not in r.output and "start: plain: track state scaled" in r.output
    rec = record_of(out)
    assert rec["shared_track_model"] is True and rec["shared_sources"] == ["liver_a", "liver_b"]
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["shared_track_model"] is True and ck["shared_sources"] == ["liver_a", "liver_b"] and ck["step"] == 4
    assert ck["record"]["shared_track_model"] is True
    assert not J.shared_state_differs(ck["track"], ck["pred"], ck["shared_sources"])
    of = lambda state, n: {k[len(n) + 1:]: v for k, v in state.items() if k.startswith(n + ".")}     # noqa: E731
    a, b, plain = (of(ck["track"], n) for n in ("liver_a", "liver_b", "plain"))
    assert list(a) == list(b) and all(k.startswith(SHARED_KEYS + ("inorm.", "desc_")) for k in a)
    shared_keys = [k for k in a if k.startswith(SHARED_KEYS)]
    assert shared_keys and all(torch.equal(a[k], b[k]) for k in shared_keys)
    # a tensor that two sources share is in the file once
    assert all(a[k].untyped_storage().data_ptr() == b[k].untyped_storage().data_ptr() for k in shared_keys)
    assert not torch.equal(a["inorm.mean"], b["inorm.mean"])                       # its own table's statistics
    assert "inp.weight" in plain and "inp.weight" not in a                           # the linear map of all channels
    assert any(not torch.equal(plain[k], a[k]) for k in shared_keys)
    pa, pb, pp = (of(ck["pred"], n) for n in ("liver_a", "liver_b", "plain"))
    assert list(pa) == list(pb) and all(torch.equal(pa[k], pb[k]) for k in pa) and "ask_in.weight" not in pp
    assert float(pa["ask_out.weight"].abs().sum()) > 0                               # trained: it starts at zero
    # the parameters on record count a shared weight once
    jt = J.JTrackConfig(**ck["sources"]["liver_a"])
    one = sum(v.numel() for v in J.Predictor(jt).state_dict().values())
    assert rec["parameters"]["pred"] == one + sum(v.numel() for v in pp.values())
    # what reads "<source>.<name>" (the probes, the unseen-tissue and unseen-species tests) loads a shared run
    for n in ("liver_a", "liver_b"):
        J.Predictor(J.JTrackConfig(**ck["sources"][n])).load_state_dict(of(ck["pred"], n))
        J.TrackEncoder(J.JTrackConfig(**ck["sources"][n])).load_state_dict(of(ck["track"], n))
    assert S.JT.load_dna(str(out / "checkpoint.pt"), False, "cpu")[2:] == (4, "jepa")

    # a resume: the same settings go on from step 4; other settings are refused
    r = train(S, tmp_path, out, specs, *more, steps=10)
    assert r.exit_code == 0, r.output
    assert "from step 4" in (out / "manifest.txt").read_text() and "step 10: training" in r.output
    ck6 = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck6["step"] == 10 and not J.shared_state_differs(ck6["track"], ck6["pred"], ck6["shared_sources"])
    assert not torch.equal(ck6["pred"]["liver_a.net.0.weight"], ck["pred"]["liver_a.net.0.weight"])
    r = train(S, tmp_path, out, specs, *described(tmp_path), steps=12)
    assert r.exit_code != 0 and "was trained with --shared-track-model over ['liver_a', 'liver_b']" in said(r)
    own = tmp_path / "own"
    assert train(S, tmp_path, own, specs, *described(tmp_path), steps=2).exit_code == 0
    r = train(S, tmp_path, own, specs, *more, steps=4)
    assert r.exit_code != 0 and "was trained without --shared-track-model" in said(r)
    # a checkpoint that says shared and whose sources' weights differ is not loaded
    ck6["pred"]["liver_b.net.0.weight"] = ck6["pred"]["liver_b.net.0.weight"] + 1.0
    torch.save(ck6, out / "checkpoint.pt")
    r = train(S, tmp_path, out, specs, *more, steps=12)
    assert r.exit_code != 0 and "the sources' weights differ" in said(r)


# ------------------------------------------------------------------------------- the unseen-species test, shared

@pytest.mark.parametrize("text", ["", "alone", "beside"])
def test_the_unseen_species_test_asks_the_shared_predictor(S, tmp_path, monkeypatch, text):
    specs = sources(tmp_path, monkeypatch, S, text)[:3]
    more = described(tmp_path, "--shared-track-model")
    if text:
        more += ["--description-vectors", str(tmp_path / "vectors.npz")]
        more += ["--description-text-alone"] if text == "alone" else []
    run = tmp_path / "shared"
    r = train(S, tmp_path, run, specs, *more, steps=6)
    assert r.exit_code == 0, r.output
    ckpt = ["--checkpoint", str(run / "checkpoint.pt"), "--share", "0.5"]
    r = call(S, tmp_path, run, tmp_path / "out.json", *ckpt)
    assert r.exit_code == 0, r.output
    assert "one track encoder and one predictor for all its described sources" in r.output
    o = json.loads((tmp_path / "out.json").read_text())
    assert "stopped" not in o and o["step"] == 6 and o["trained_species"] == ["liver_a", "liver_b", "liver_c"]
    assert o["predictor"]["shared_track_model"] is True and "shared by all described sources" in o["predictor"]["which"]
    assert o["readout"]["in_use"] == "pooled" and o["settings"]["readout"] == "pooled" and "why_pooled" in o["readout"]
    want = [S.ENT_SHARED[i] for i in ((0, 1, 2, 5) if text == "beside" else (0, 1, 2))]
    assert o["score"]["entries"] == [S.ENT_SHARED[i] for i in (0, 1, 2, 5)]
    res = o["species_results"]["liver_u"]
    n = res["windows"]["scored"]["windows"] * res["windows"]["bins_per_window"]
    tracks = res[S.T.NO_FIT]["tracks"]
    assert list(tracks) == [t for t, _ in KINDS]
    for name, t in tracks.items():
        donors = ["liver_a", "liver_b", "liver_c"] if name.startswith("H3K27ac") else ["liver_a", "liver_b"]
        assert "by_predictor" not in t and sorted(t["by_trained_species"]) == donors
        assert list(t["scores"]) == want and len(t["differences"]) == len(want) - 1
        assert t["best_single_trained_species"] in donors and "the shared predictor asked" in t["chosen_by"]
        for v in t["scores"].values():
            assert v["pearson"] == pytest.approx(float(S.T.pearson_of(np.array(v["sums_p_t_pp_tt_pt"]), n)), abs=1e-9)
        by = t["by_trained_species"]
        # one predictor and one readout: the unseen species' description gives one prediction, whichever trained
        # species it is filed under, and that is the model's score
        model = t["scores"][S.ENT_SHARED[0]]["pearson"]
        assert all(by[d]["unseen_species_description"] == pytest.approx(model, abs=1e-6) for d in donors)
        # the best single species' description: the score filed under it
        best = t["best_single_trained_species"]
        assert t["scores"][S.ENT_SHARED[2]]["pearson"] == pytest.approx(by[best]["own_description"], abs=1e-6)
        # asked with another trained species' description, the shared predictor says what it says for that species
        for d in donors:
            for e, v in by[d]["other_trained_species_descriptions"].items():
                assert v == pytest.approx(by[e]["own_description"], abs=1e-6)
        if text == "alone":      # the unseen track's text is liver_a's: the shared predictor cannot tell them apart
            assert model == pytest.approx(by["liver_a"]["own_description"], abs=1e-6)
    # a ridge per trained species on the same predictor can still be asked for
    r = call(S, tmp_path, run, tmp_path / "per.json", *ckpt, "--readout", "per-predictor", "--max-test-windows", "5")
    assert r.exit_code == 0, r.output
    per = json.loads((tmp_path / "per.json").read_text())
    assert per["readout"]["in_use"] == "per-predictor" and per["trial"] is True
    # the record and the checkpoint must agree on whether the track model is shared
    ck = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    del ck["shared_track_model"]
    torch.save(ck, tmp_path / "unmarked.pt")
    r = call(S, tmp_path, run, tmp_path / "no.json", "--checkpoint", str(tmp_path / "unmarked.pt"))
    assert r.exit_code != 0 and "shared_track_model is False and the run's record says True" in said(r)


def test_a_run_with_a_predictor_per_source_is_read_as_before(S, tmp_path, monkeypatch):
    """The trainer's own checkpoint without the option: the donors' predictors, the per-predictor readout."""
    specs = sources(tmp_path, monkeypatch, S)[:3]
    run = tmp_path / "own"
    assert train(S, tmp_path, run, specs, *described(tmp_path)).exit_code == 0
    r = call(S, tmp_path, run, tmp_path / "out.json", "--checkpoint", str(run / "checkpoint.pt"), "--share", "0.5")
    assert r.exit_code == 0, r.output
    o = json.loads((tmp_path / "out.json").read_text())
    assert o["readout"]["in_use"] == "per-predictor" and o["predictor"]["shared_track_model"] is False
    t = o["species_results"]["liver_u"][S.T.NO_FIT]["tracks"]["H3K27ac"]
    assert list(t["scores"]) == S.ENT[:5] and "by_predictor" in t and len(t["differences"]) == 3


def test_a_shared_run_is_compared_with_the_average_and_a_fixed_relative(S, tmp_path, monkeypatch):
    """The reviewed reading: one shared predictor, one pooled ridge per mark, the comparators fixed in advance
    apart from the best single species, and the per-window sums of two readings paired."""
    specs = sources(tmp_path, monkeypatch, S)[:3]
    run = tmp_path / "shared"
    assert train(S, tmp_path, run, specs, *described(tmp_path, "--shared-track-model"), steps=6).exit_code == 0
    ckpt = ["--checkpoint", str(run / "checkpoint.pt"), "--share", "0.5", "--expect-step", "6"]
    r = call(S, tmp_path, run, tmp_path / "out.json", *ckpt, "--fixed-relative", "liver_u=liver_b")
    assert r.exit_code == 0, r.output
    o = json.loads((tmp_path / "out.json").read_text())
    rd = o["reading"]
    assert rd["step"] == 6 and rd["step_is_the_expected"] is True and rd["readout"] == "pooled"
    assert rd["readout_in_words"] == rd["reviewed_readout"] and rd["departures_from_the_reviewed_reading"] == []
    assert o["score"]["fixed_relative_entry"] == S.REL_SHARED and o["what_this_can_claim"] == S.WHAT_THIS_CAN_CLAIM
    assert o["score"]["entries"] == [S.ENT_SHARED[i] for i in (0, 1, 2, 5)]               # as before
    res = o["species_results"]["liver_u"]
    tracks = res[S.T.NO_FIT]["tracks"]
    for name, t in tracks.items():
        assert list(t["scores"]) == [S.ENT_SHARED[i] for i in (0, 1, 2)] + [S.REL_SHARED]
        by = t["by_trained_species"]
        fixed = t["comparators_fixed_in_advance"]
        rel, avg = fixed["fixed_relative"], fixed["average_over_trained_species_descriptions"]
        # the fixed relative: the shared predictor asked with liver_b's description, the score filed under it
        assert rel["source"] == "liver_b" and rel["pearson"] == pytest.approx(by["liver_b"]["own_description"], abs=1e-6)
        assert avg["trained_species"] == sorted(by) and avg["entry"] == S.ENT_SHARED[1]
        assert [v["comparator"] for v in t["scores"].values()] == [S.MODEL, S.FIXED, S.SELECTED, S.FIXED]
        assert [v["comparator"] for v in t["differences"].values()] == [S.FIXED, S.SELECTED, S.FIXED]
        assert t["comparator_selected_with_target_data"]["source"] == t["best_single_trained_species"]
    assert "SELECTED WITH TARGET DATA" in r.output and "FIXED IN ADVANCE" in r.output
    # a second reading of the same run on the same windows pairs with the first: no difference
    r = call(S, tmp_path, run, tmp_path / "again.json", *ckpt, "--fixed-relative", "liver_u=liver_b")
    assert r.exit_code == 0, r.output
    a, b = (str(tmp_path / f"{n}.liver_u.windows.npz") for n in ("out", "again"))
    assert res["per_window_file"]["file"] == a
    pair = S.paired_bootstrap(a, b, draws=20)
    assert pair["windows"] == res["windows"]["scored"]["windows"] and pair["a"]["step"] == 6
    assert all(t["difference"] == pytest.approx(0, abs=1e-9) for t in pair["tracks"].values())
    # capped otherwise, the windows are others and the pair is refused
    r = call(S, tmp_path, run, tmp_path / "few.json", *ckpt, "--max-test-windows", "5")
    assert r.exit_code == 0, r.output
    with pytest.raises(ValueError, match="the window ids differ"):
        S.paired_bootstrap(a, str(tmp_path / "few.liver_u.windows.npz"), draws=20)
