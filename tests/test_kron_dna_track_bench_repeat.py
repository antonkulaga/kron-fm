"""track_bench_map.py --repeat-channel: the scorer feeds a window the repeat channel genome-train feeds it.

- ``off`` (the default) feeds no channel and writes what the script wrote before it had the option;
- ``on`` feeds ``repeat.u8`` at the window's own positions in the reserved input channel training uses, the values
  equal to what the real ``genome-train`` loader gave the model for the same window and strand;
- ``auto`` follows the checkpoint's run record; a checkpoint without the channel, a genome without the file and an
  unknown mode are refused;
- the memory-capped forward with the channel equals the whole forward with it.

The scorer's window (131,072 bases in 128-base bins) is shrunk to 4,096 bases in 4-base bins for these tests, by
setting the script's two constants, so a real model runs them on a CPU in seconds; nothing else of it is replaced
but the checkpoint and the store it would open.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

import kron_core.blocks
import kron_core.paths
from kron_dna import evalkit as EK
from kron_dna import genome as G
from kron_dna import repeat_channel as RC
from kron_dna import xheads as X

import test_kron_dna_multigenome as MGT

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna"
BASE = "73f2dbb"            # the last commit whose track_bench_map.py has no --repeat-channel
WIN, BIN = 4096, 4       # the scorer's window and bin in these tests (the head's cell is 4 bases)
IDS = ["E0", "E1_P", "E1_M"]
CHR1 = 40_000
MAP = dict(genome="hgt", tracks=3, map=[dict(track=k, head="bench", channel=k, id=i) for k, i in enumerate(IDS)])


def load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TM = load_script(SCRIPTS / "track_bench_map.py", "track_bench_map_repeat")
TB = load_script(SCRIPTS / "track_bench.py", "track_bench_repeat")


def tiny(monkeypatch, n_in_extra: int = 2):
    """A real KronGenome with one binned head; every weight moved off its initial value, so the reserved input
    columns of the stem (zero at first) count."""
    from kron_core.testing import CausalMixer
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    torch.manual_seed(1)
    m = G.KronGenome(G.KronGenomeConfig(d_model=32, n_heads=2, n_layers=1, ff_units=64, stem_channels=8, n_down=4,
                                        arch="v2", n_contexts=8, n_in_extra=n_in_extra, xheads=[["bench", 3]],
                                        xhead_kind="kron", xhead_bin=4, xhead_width=64))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m.eval()


def make_genome(root: Path, repeat: bool = True) -> Path:
    """hgt with contigs longer than the tests' windows, and a repeat.u8 of random runs."""
    d = MGT.make_genome(root, "hgt", {"chr1": CHR1, "chr8": 9_000, "chr9": 9_000}, 11)
    if repeat:
        n = (d / "bases.u8").stat().st_size
        rng = np.random.default_rng(3)
        np.repeat(rng.integers(0, 2, n // 37 + 1, dtype=np.uint8), 37)[:n].tofile(d / RC.FILE)
    return d


def score(monkeypatch, root: Path, out: Path, model, windows: list[tuple], args: list[str], record_extra=None,
          script=TM, context: int = WIN):
    """``script.main`` on the CPU over ``windows`` with ``model`` as the checkpoint: ``(pred, json, encode calls)``,
    the calls as ``(base codes [L], extra [n_in_extra, L] or None)`` in the order the model was run."""
    state = dict(step=7, run_record=dict(xheads=dict(stores=dict(bench=dict(path="bench", ids=IDS))),
                                         **(record_extra or {})))
    store = types.SimpleNamespace(
        kind="tracks_binned", ids=IDS, swap=np.array([0, 2, 1]),
        consts=lambda dev: (torch.ones(3), torch.tensor([1.0, 2.0, 0.5]), torch.tensor([False, True, True])))
    calls, real = [], model.encode

    def spy(seq, extra=None):
        calls.append((seq[0].clone(), None if extra is None else extra[0].clone()))
        return real(seq, extra)

    out.mkdir(parents=True, exist_ok=True)
    (out / "w.csv").write_text("chrom,start,end\n" + "".join(f"{c},{s},{s + WIN}\n" for c, s in windows))
    (out / "map.json").write_text(json.dumps(MAP))
    with monkeypatch.context() as mp:
        mp.setattr(kron_core.paths, "interim_dir", lambda *parts: root.joinpath(*parts))
        mp.setattr(G, "load_checkpoint", lambda where: (model, state))
        mp.setattr(X, "open_store", lambda path: store)
        mp.setattr(model, "encode", spy, raising=False)
        mp.setattr(script, "WIN", WIN)
        mp.setattr(script, "BIN", BIN)
        script.main([str(out / "w.csv"), str(out / "map.json"), str(out / "pred"), "m=ckpt", "--device", "cpu",
                     "--context", str(context), "--chunk", "0", *args])
    name = out / "pred" / f"pred_128bp_m__ctx{context}"
    return np.load(f"{name}.npy"), json.loads(Path(f"{name}.json").read_text()), calls


# ---------------------------------------------------------------------------------------------- what is read

def test_window_flags_are_read_where_the_codes_are_read_and_zero_outside_every_contig(tmp_path):
    rng = np.random.default_rng(0)
    bases = rng.integers(0, 4, 900, dtype=np.uint8)
    rep = rng.integers(0, 2, 900, dtype=np.uint8)
    contigs = pl.DataFrame([("chr1", 0, 500, 0), ("chr2", 100, 500, 500)], schema=["chrom", "start", "end", "offset"],
                           orient="row")
    for chrom, lo, hi in (("chr1", 120, 300), ("chr1", -40, 560), ("chr2", 0, 450), ("chr2", 480, 700)):
        codes, flags = TB.X_codes(contigs, bases, chrom, lo, hi), RC.window_flags(contigs, rep, chrom, lo, hi)
        inside = codes < 4                                   # the fixture's bases are never N
        assert flags.shape == codes.shape and flags.dtype == np.uint8 and not flags[~inside].any()
        off = 0 if chrom == "chr1" else 500 - 100            # file offset of the chromosome's coordinate 0
        at = np.arange(lo, hi)[inside] + off
        assert np.array_equal(flags[inside], rep[at]) and np.array_equal(codes[inside], bases[at])
    assert not (RC.window_flags(contigs, rep, "chr1", -40, 560)[:40]).any()
    assert not RC.window_flags(contigs, None, "chr1", 0, 100).any()             # no file: zeros
    assert RC.open_flags(tmp_path / "a-genome-without-the-file", 10) is None


# ------------------------------------------------------------------------ the same input as the training loader

def test_the_scorer_feeds_a_window_what_the_training_loader_fed_it(tmp_path, monkeypatch):
    """The real genome-train command draws windows of the scorer's length with --repeat-channel (never dropped)
    and --rc; a stub model records its input. The scorer is then run on those very windows: on the strand training
    read each one, the real model's ``extra`` input is training's, bit for bit, in every reserved channel, and the
    base codes are training's wherever training did not mask them."""
    model = tiny(monkeypatch)
    root = tmp_path / "interim"
    gdir = make_genome(root)
    with monkeypatch.context() as mp:
        from test_kron_dna_backbone_v21 import forwards, stub_inputs
        stub_inputs(mp)
        from kron_dna import cli
        res, ev = MGT.run(cli, mp, root, tmp_path / "run", [
            "--name", "hgt", "--arch", "v2", "--window", str(WIN), "--warmup", "1", "--d-model", "16", "--n-layers",
            "1", "--stem-channels", "8", "--seed", "5", "--steps", "4", "--eval-every", "100", "--batch-size", "3",
            "--rc", "--n-in-extra", "2", "--repeat-channel", "--repeat-channel-drop", "0"])
        assert res.exit_code == 0, res.output + repr(res.exception)
        train = forwards(ev, True)
        rows = [r for training, _, r in MGT.rows_by_forward(ev) if training]
    bases = np.fromfile(gdir / "bases.u8", dtype=np.uint8)
    rep = np.fromfile(gdir / RC.FILE, dtype=np.uint8)
    assert len(train) == 4 and len(rows) == 4
    fed = []                                                   # (start on chr1, read reversed?, codes, extra)
    for fwd, row_reads in zip(train, rows):
        seq, extra = fwd[3], fwd[4]
        assert extra.shape == (3, 2, WIN) and len(row_reads) == 3
        for b, rr in enumerate(row_reads):
            (_, tag, a, z, _), rep_read = rr[0], rr[1]
            assert tag == "hgt/bases.u8" and z - a == WIN and rep_read[1:4] == (f"hgt/{RC.FILE}", a, z)
            vis = (seq[b] < 4).numpy()
            flip = not np.array_equal(seq[b].numpy()[vis], bases[a:z][vis])
            assert np.array_equal(seq[b].numpy()[vis], (G.reverse_complement(bases[a:z]) if flip else bases[a:z])[vis])
            fed.append((a, flip, seq[b], extra[b]))            # chr1 lies at file offset 0: a is its coordinate
    assert {f[1] for f in fed} == {False, True}, "both strands must be drawn for this test to say anything"
    assert all(f[0] + WIN <= CHR1 for f in fed)             # training windows: chr1 only (chr8, chr9 held out)
    _, meta, calls = score(monkeypatch, root, tmp_path / "s", model, [("chr1", f[0]) for f in fed],
                           ["--repeat-channel", "on"])
    assert meta["repeat_channel"] is True and len(calls) == 2 * len(fed)         # forward, then reverse
    for k, (a, flip, seq, extra) in enumerate(fed):
        codes, got = calls[2 * k + int(flip)]
        assert got.dtype == extra.dtype and torch.equal(got, extra)              # the channel, as training fed it
        vis = seq < 4
        assert torch.equal(codes[vis].long(), seq[vis].long())                   # on the same bases
        column = G.EXTRA_INPUT_CHANNELS["repeat"]
        want = rep[a:a + WIN][::-1] if flip else rep[a:a + WIN]
        assert np.array_equal(got[column].numpy(), want.astype(np.float32)) and 0 < got[column].mean() < 1
        assert not got[[c for c in range(got.shape[0]) if c != column]].any()
        other = calls[2 * k + int(not flip)][1]                                  # the other strand: reversed only
        assert torch.equal(other, extra.flip(-1))


# ------------------------------------------------------------------------------------------------- off, on, auto

def test_off_feeds_no_channel_and_on_feeds_it_and_auto_follows_the_run_record(tmp_path, monkeypatch):
    root = tmp_path / "interim"
    gdir = make_genome(root)
    rep = np.fromfile(gdir / RC.FILE, dtype=np.uint8)
    win = [("chr1", 4100), ("chr8", 1000)]
    model = tiny(monkeypatch)
    trained = dict(input_channels=G.input_channel_registry(2, ("repeat",)))
    plain, meta0, calls0 = score(monkeypatch, root, tmp_path / "plain", model, win, [])
    off, meta1, calls1 = score(monkeypatch, root, tmp_path / "off", model, win, ["--repeat-channel", "off"], trained)
    assert all(c[1] is None for c in calls0 + calls1) and len(calls0) == 4
    assert np.array_equal(plain, off) and np.isfinite(plain).all()
    assert "repeat_channel" not in meta0 and "repeat_channel" not in meta1
    on, meta2, calls2 = score(monkeypatch, root, tmp_path / "on", model, win, ["--repeat-channel", "on"])
    assert meta2["repeat_channel"] is True and meta2["repeat_channel_option"] == "on"
    for (codes0, _), (codes2, extra) in zip(calls0, calls2):
        assert torch.equal(codes0, codes2)                                       # the bases are untouched
        assert extra.shape == (2, WIN) and not extra[1].any()
    assert np.array_equal(calls2[0][1][0].numpy(), rep[4100:4100 + WIN].astype(np.float32))
    chr8 = CHR1 + 1000                                                       # chr8 follows chr1 in the file
    assert np.array_equal(calls2[2][1][0].numpy(), rep[chr8:chr8 + WIN].astype(np.float32))
    assert np.array_equal(calls2[3][1][0].numpy(), rep[chr8:chr8 + WIN][::-1].astype(np.float32))
    assert float(np.abs(on - plain).max()) > 1e-4                                # and the model reads it
    auto_yes, meta3, calls3 = score(monkeypatch, root, tmp_path / "ay", model, win, ["--repeat-channel", "auto"],
                                    trained)
    assert np.array_equal(auto_yes, on) and meta3["repeat_channel_option"] == "auto"
    assert all(torch.equal(a[1], b[1]) for a, b in zip(calls2, calls3))
    auto_no, meta4, calls4 = score(monkeypatch, root, tmp_path / "an", model, win, ["--repeat-channel", "auto"])
    assert np.array_equal(auto_no, plain) and "repeat_channel" not in meta4 and all(c[1] is None for c in calls4)
    one, _, calls5 = score(monkeypatch, root, tmp_path / "one", model, win, ["--repeat-channel", "on", "--one-strand"])
    assert len(calls5) == 2 and torch.equal(calls5[1][1], calls2[2][1])
    # with flanks: the channel covers the whole context, and is 0 where the context leaves the chromosome
    _, _, calls6 = score(monkeypatch, root, tmp_path / "wide", model, [("chr8", 100)],
                         ["--repeat-channel", "on", "--one-strand"], context=WIN + 1024)
    codes, extra = calls6[0]
    assert extra.shape == (2, WIN + 1024) and (codes[:412] == 4).all() and not extra[0, :412].any()
    assert np.array_equal(extra[0, 412:].numpy(), rep[CHR1:CHR1 + 100 + WIN + 512].astype(np.float32))


def test_off_writes_what_the_script_wrote_before_it_had_the_option(tmp_path, monkeypatch):
    """The default against the script at BASE (read from git), with this checkout's library under both."""
    repo = SCRIPTS.parents[1]
    try:
        src = subprocess.run(["git", "-C", str(repo), "show", f"{BASE}:scripts/kron_dna/track_bench_map.py"],
                             capture_output=True, check=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"commit {BASE} is not reachable from {repo}")
    assert "--repeat-channel" not in src
    old = types.ModuleType("track_bench_map_base")
    old.__file__ = str(SCRIPTS / "track_bench_map.py")           # it loads track_bench.py from beside itself
    monkeypatch.setitem(sys.modules, old.__name__, old)
    exec(compile(src, f"{BASE}:track_bench_map.py", "exec"), old.__dict__)
    root = tmp_path / "interim"
    make_genome(root)
    win = [("chr1", 25_000), ("chr9", 0)]
    model = tiny(monkeypatch)
    for k, args in enumerate(([], ["--strands-apart"])):
        before, meta_b, calls_b = score(monkeypatch, root, tmp_path / f"before{k}", model, win, args, script=old)
        now, meta_n, calls_n = score(monkeypatch, root, tmp_path / f"now{k}", model, win, args)
        assert before.tobytes() == now.tobytes() and np.isfinite(now).all()
        assert all(torch.equal(a[0], b[0]) and a[1] is None and b[1] is None for a, b in zip(calls_b, calls_n))
        meta_b.pop("seconds"), meta_n.pop("seconds")
        assert meta_b == meta_n
        for side in meta_n["strands_apart"]:
            a, b = (np.load(tmp_path / f"{w}{k}" / "pred" / f"pred_128bp_m__ctx{WIN}__{side}.npy")
                    for w in ("before", "now"))
            assert a.tobytes() == b.tobytes()


# ------------------------------------------------------------------------------------------------------ refusals

def test_a_checkpoint_without_the_channel_a_genome_without_the_file_and_an_unknown_mode_are_refused(tmp_path,
                                                                                                    monkeypatch):
    root = tmp_path / "interim"
    make_genome(root, repeat=False)
    win = [("chr1", 0)]
    with pytest.raises(SystemExit, match="has no repeat input channel"):
        score(monkeypatch, root, tmp_path / "a", tiny(monkeypatch, n_in_extra=0), win, ["--repeat-channel", "on"])
    assert not list((tmp_path / "a" / "pred").glob("*.npy"))
    with pytest.raises(SystemExit, match="has no repeat.u8"):
        score(monkeypatch, root, tmp_path / "b", tiny(monkeypatch), win, ["--repeat-channel", "on"])
    with pytest.raises(SystemExit, match="takes off, auto or on"):
        TM.main(["w.csv", "map.json", str(tmp_path / "c"), "m=ckpt", "--repeat-channel", "yes"])
    named = dict(input_channels=G.input_channel_registry(2, ("repeat",)))
    assert TM.feeds_repeat("auto", 0, None, "m") is False and TM.feeds_repeat("off", 2, named, "m") is False
    assert TM.feeds_repeat("auto", 2, named, "m") is True and TM.feeds_repeat("on", 2, None, "m") is True
    assert TM.feeds_repeat("auto", 2, dict(input_channels=G.input_channel_registry(2)), "m") is False
    with pytest.raises(SystemExit, match="no repeat input channel"):         # a record that names what the model lacks
        TM.feeds_repeat("auto", 0, named, "m")
    with pytest.raises(ValueError, match="n_in_extra = 0"):
        RC.extra_input(torch.zeros(1, 16), 0, "cpu")
    (root / "genome" / "hgt" / RC.FILE).write_bytes(b"\x00" * 10)
    with pytest.raises(ValueError, match="holds 10 values"):
        RC.open_flags(root / "genome" / "hgt", CHR1 + 18_000)


# ------------------------------------------------------------------------------------------ the capped forward

def test_capped_forward_with_the_channel_equals_the_whole_forward_with_it(monkeypatch):
    m = tiny(monkeypatch)
    L, span = 2048, (512, 1024)
    g = torch.Generator().manual_seed(0)
    seq = torch.randint(0, 5, (L,), generator=g)
    flags = (torch.rand(1, L, generator=g) < 0.4).to(torch.uint8)
    extra = RC.extra_input(flags, 2, "cpu")
    assert extra.shape == (1, 2, L) and torch.equal(extra[0, 0], flags[0].float()) and not extra[0, 1].any()
    ctx = torch.zeros(1, dtype=torch.long)
    seg = torch.zeros(1, L // 16, dtype=torch.long)
    m.x_span = span
    with torch.no_grad():
        m(seq[None], seg, ctx)
        bare = m.last_x["bench"].clone()
        m(seq[None], seg, ctx, extra=extra)
        whole = m.last_x["bench"].clone()
        got = EK.forward_capped(m, seq, ctx, span, chunk=256, extra=extra[0])["bench"]
        none = EK.forward_capped(m, seq, ctx, span, chunk=256)["bench"]
    assert float((whole - bare).abs().max()) > 1e-3                              # the channel moves the head
    assert torch.allclose(got, whole, rtol=1e-5, atol=1e-4), float((got - whole).abs().max())
    assert torch.allclose(none, bare, rtol=1e-5, atol=1e-4)
