"""genome-train --xhead end to end on the CPU with a stand-in model: a continuation from a parent checkpoint trains
the new head alone first (the inherited weights do not move), then both, each group at its own rate under the run's
schedule; a stopped and resumed run is at the same phase, counts and rates as one that ran through."""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
import torch

from kron_dna import cli
from kron_dna import genome as G
from kron_dna.cli import genome_lr
import test_kron_dna_multigenome as MGT
from test_kron_dna_multigenome import SMALL, cpu_only, genomes, make_ntv3, run  # noqa: F401  (genomes is a fixture)


class StubWithHeads(MGT.StubGenome):
    """The stand-in model with further heads: each a linear map of the input's embedding."""

    def __init__(self, config):
        super().__init__(config)
        self.xheads = torch.nn.ModuleDict({h[0]: torch.nn.Linear(4, h[1]) for h in config.xheads})
        self.xhead_bin = {h[0]: (h[2] if len(h) > 2 else 1) for h in config.xheads}
        self.x_active, self.x_span, self.last_x, self.last_x_at = None, None, {}, (0, 0)

    def forward(self, seq, segments=None, context=None):
        if self.training:
            SEQS.append(seq.detach().cpu())
        h = self.emb(seq.long())
        lo, hi = (0, h.shape[1]) if self.x_span is None else self.x_span      # as KronGenome: the heads' stretch
        SPANS.append((self.training, lo, hi, h.shape[1]))
        def pooled(n):                                                     # as KronGenome: a binned head reads bin means
            x, b = h[:, lo:hi], self.xhead_bin[n]
            return x if b == 1 else x.reshape(x.shape[0], -1, b, x.shape[-1]).mean(2)
        self.last_x = {n: m(pooled(n)) for n, m in self.xheads.items() if self.x_active is None or n in self.x_active}
        self.last_x_at = (lo, hi)
        return h, None, None


SPANS: list = []
SEQS: list = []


def make_store(root, primary, n=3):
    total = int(np.fromfile(primary / "bases.u8", dtype=np.uint8).size)
    d = root / "store"
    d.mkdir()
    rng = np.random.default_rng(3)
    dense = rng.integers(0, 255, (total, n), dtype=np.uint8)
    dense[rng.random((total, n)) < 0.5] = 0
    dense.tofile(d / "dense.u8")
    (d / "dense.json").write_text(json.dumps(dict(
        ids=[f"F{k}" for k in range(n)], total_bases=total, n_tracks=n, scales=[3.0] * n, assays=["DNase-seq"] * n,
        nonzero_mean=[1.0] * n, mean_stride=64, encoding="uint8 = log1p(signal)/log1p_scale*255, clipped",
        genome="hgt", tracks=[{} for _ in range(n)])))
    return d


LR, STEPS = 1e-2, 16
STAGE = ["--xhead-only", "3", "--xhead-warmup", "2", "--inherit-warmup", "2", "--xhead-lr", "2e-2", "--inherit-lr",
         "1e-3"]


def setup(genomes, tmp_path, monkeypatch):
    cpu_only(monkeypatch)
    monkeypatch.setattr(G, "KronGenome", StubWithHeads)
    root = genomes["root"]
    nd = make_ntv3(root, genomes["hgt"], genomes["gA"])
    idx = pl.read_parquet(genomes["hgt"] / "contigs.parquet")       # as the real split: 4 on the held-out chromosomes
    split = np.fromfile(nd / "split.u8", dtype=np.uint8)
    for r in idx.filter(pl.col("chrom").is_in(["chr8", "chr9"])).iter_rows(named=True):
        split[r["offset"]:r["offset"] + r["end"] - r["start"]] = 4
    split.tofile(nd / "split.u8")
    store = make_store(tmp_path, genomes["hgt"])
    common = SMALL + ["--eval-every", "1", "--lr", str(LR), "--ntv3-dir", str(nd), "--ntv3-assays", "all"]
    parent = tmp_path / "parent"
    res, _ = run(cli, monkeypatch, root, parent, common + ["--curriculum", "1024:4"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    child = common + ["--curriculum", f"1024:{STEPS}", "--init", str(parent / "checkpoint.pt"), "--start-step", "4",
                      "--xhead", f"dnase:{store}", "--xhead", "splice:2"] + STAGE
    return root, parent, store, child


def expected_inherited(step_before_update: int, joint_updates_done: int) -> float:
    factor = genome_lr(step_before_update, LR, 1, STEPS) / LR
    return 1e-3 * factor * min(1.0, (joint_updates_done + 1) / 2)


def replay(d, prev=0, joint_done=0, phase="head-only"):
    """Check a head's xheads.csv rows against the stage replayed from the logged counts: a step is labelled when the
    head's count moved (a window can hold no supervised position), and each row carries the rates of the update that
    led to it, at step - 1 on the run's schedule. Returns the final count and the step the joint phase began."""
    switch = None
    for row in d.iter_rows(named=True):
        t = row["step"] - 1
        factor = genome_lr(t, LR, 1, STEPS) / LR
        labelled = row["updates"] - prev
        assert labelled in (0, 1)
        head = 2e-2 * factor * min(1.0, (prev + 1) / 2) if labelled else 0.0
        inh = expected_inherited(t, joint_done) if phase == "joint" else 0.0
        assert row["lr"] == pytest.approx(head, rel=2e-3, abs=1e-12), row
        assert row["lr_inherited"] == pytest.approx(inh, rel=2e-3, abs=1e-12), row
        if phase == "joint":
            joint_done += 1
        elif row["updates"] >= 3:
            phase, switch = "joint", row["step"]
        assert row["phase"] == phase, row
        prev = row["updates"]
    return prev, switch


def test_head_only_then_joint_at_scheduled_rates(genomes, tmp_path, monkeypatch):
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, child)
    assert res.exit_code == 0, res.output + repr(res.exception)
    text = MGT.flat(res.output)
    assert "the new parameters are the heads' only" in text
    x = pl.read_csv(out / "xheads.csv")
    d = x.filter(pl.col("head") == "dnase").sort("step")
    assert d["step"].to_list() == list(range(5, STEPS + 1))
    s = x.filter(pl.col("head") == "splice")
    assert set(s["updates"].to_list()) == {0} and set(s["lr"].to_list()) == {0.0}   # registered, no data: untouched
    prev, switch = replay(d)
    assert switch is not None and f"head-only phase done after step {switch}" in text and prev >= 6
    # training passes run the heads on the supervised centre only (--ntv3-center is 1 here, so on what the split
    # leaves), evaluation on whole windows
    assert any(not tr and lo == 0 and hi == n for tr, lo, hi, n in SPANS)
    assert all(lo == 0 and hi == n for tr, lo, hi, n in SPANS if not tr)
    assert all(lo % 128 == 0 and (hi % 128 == 0 or hi == n) for tr, lo, hi, n in SPANS)
    m = pl.read_csv(out / "metrics.csv")                                   # its lr column is the inherited rate
    assert m["lr"].to_list() == pytest.approx(d["lr_inherited"].to_list(), rel=2e-3, abs=1e-12)
    # the inherited weights stood still through the head-only phase, the head moved; then both moved
    p = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)
    h = torch.load(out / f"head-only-step{switch}.pt", map_location="cpu", weights_only=False)
    f = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert torch.equal(h["model"]["emb.weight"], p["model"]["emb.weight"])
    assert not torch.equal(f["model"]["emb.weight"], p["model"]["emb.weight"])
    assert not torch.equal(f["model"]["xheads.dnase.weight"], h["model"]["xheads.dnase.weight"])
    assert f["config"]["xheads"] == [["dnase", 3], ["splice", 2]]
    st = f["xstage"]["state"]
    assert st["phase"] == "joint" and st["updates"] == {"dnase": prev, "splice": 0} and st["active"] == {"dnase": 0}
    assert st["stores"]["dnase"]["ids"] == ["F0", "F1", "F2"] and st["joint_step"] == STEPS - switch
    assert st["stage_step"] == STEPS - 4
    assert np.isfinite(d["heldout_mean"].cast(pl.Float64).to_numpy()).all() and (d["heldout_n"] > 0).all()
    assert set(d["heldout_metric"].to_list()) == {"Pearson"}


def test_a_resumed_stage_goes_on_from_the_checkpoint(genomes, tmp_path, monkeypatch):
    """A resumed run draws its windows from step-keyed streams (audit TR04), so its labelled steps may differ from an
    uninterrupted run's; what must hold is that it goes on from the saved phase and counts at the scheduled rates."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    cut = tmp_path / "cut"
    res, _ = run(cli, monkeypatch, root, cut, child + ["--stop-step", "6"])        # stops inside the head-only phase
    assert res.exit_code == 0, res.output + repr(res.exception)
    mid = torch.load(cut / "checkpoint.pt", map_location="cpu", weights_only=False)["xstage"]["state"]
    assert mid["phase"] == "head-only" and mid["stage_step"] == 2
    res, _ = run(cli, monkeypatch, root, cut, [a for a in child if a not in ("--init", str(parent / "checkpoint.pt"),
                                                                             "--start-step", "4")])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert f"phase head-only, stage step 2, updates {mid['updates']}" in MGT.flat(res.output)
    d = pl.read_csv(cut / "xheads.csv").filter(pl.col("head") == "dnase").sort("step")
    assert d["step"].to_list() == list(range(5, STEPS + 1))
    prev, switch = replay(d)                                   # one schedule across the stop, as if never stopped
    end = torch.load(cut / "checkpoint.pt", map_location="cpu", weights_only=False)["xstage"]["state"]
    assert end["stage_step"] == STEPS - 4 and end["updates"]["dnase"] == prev and end["joint_step"] == STEPS - switch
    assert end["active"] == mid["active"] and end["stores"] == mid["stores"]


def test_resume_refuses_another_store_or_other_settings(genomes, tmp_path, monkeypatch):
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, child + ["--stop-step", "6"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    again = [a for a in child if a not in ("--init", str(parent / "checkpoint.pt"), "--start-step", "4")]
    j = json.loads((store / "dense.json").read_text())
    (store / "dense.json").write_text(json.dumps(j | {"ids": ["F0", "F2", "F1"]}))  # the channels reordered
    res, _ = run(cli, monkeypatch, root, out, again)
    assert res.exit_code != 0 and "another store" in MGT.flat(res.output + repr(res.exception))
    (store / "dense.json").write_text(json.dumps(j))
    res, _ = run(cli, monkeypatch, root, out, again + ["--xhead-only", "5"])
    assert res.exit_code != 0 and "other settings" in MGT.flat(res.output + repr(res.exception))
    res, _ = run(cli, monkeypatch, root, out, [a for a in again if not a.startswith(("--xhead", "dnase:", "splice:"))
                                               and a not in STAGE])
    assert res.exit_code != 0


def test_without_xhead_nothing_changes(genomes, tmp_path, monkeypatch):
    cpu_only(monkeypatch)
    res, _ = run(cli, monkeypatch, genomes["root"], tmp_path / "r", SMALL + ["--curriculum", "1024:3", "--eval-every", "1"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    state = torch.load(tmp_path / "r" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert "xstage" not in state and state["config"]["xheads"] == [] and state["config"]["xhead_hidden"] == 0 and not (tmp_path / "r" / "xheads.csv").exists()
    assert len(state["optimizer"]["param_groups"]) == 2


def test_a_label_store_trains_a_binary_head_and_reports_average_precision(genomes, tmp_path, monkeypatch):
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    total = int(np.fromfile(genomes["hgt"] / "bases.u8", dtype=np.uint8).size)
    d = tmp_path / "labels"
    d.mkdir()
    rng = np.random.default_rng(4)
    lab = np.zeros(total, dtype=np.uint8)
    bits = {"donor_plus": 0, "acceptor_plus": 1, "donor_minus": 2, "acceptor_minus": 3}
    for b in bits.values():
        lab[rng.random(total) < 0.02] |= 1 << b
    lab.tofile(d / "splice.u8")
    (d / "splice.json").write_text(json.dumps(dict(
        genome="hgt", total_bases=total, bits=bits, definition="one base per site, per strand", splice_sha256="x",
        check={k: dict(sites=int(((lab >> b) & 1).sum())) for k, b in bits.items()})))
    args = [a if a != "splice:2" else f"splice:{d}" for a in child] + ["--rc"]
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    x = pl.read_csv(out / "xheads.csv")
    s = x.filter(pl.col("head") == "splice").sort("step")
    assert set(s["heldout_metric"].to_list()) == {"average_precision"} and s["updates"][-1] >= 6
    assert np.isfinite(s["heldout_mean"].cast(pl.Float64).to_numpy()).all() and (s["heldout_n"] > 0).all()
    moved = np.diff(np.concatenate([[0], s["updates"].to_numpy()])) > 0        # rows after a labelled step
    loss = s["train_loss"].cast(pl.Float64).to_numpy()
    assert np.isfinite(loss[moved]).all() and np.isnan(loss[~moved]).all() and loss[moved][-1] < loss[moved][0]
    f = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    p = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert f["config"]["xheads"] == [["dnase", 3], ["splice", 4]]
    assert f["xstage"]["state"]["stores"]["splice"]["definition"] == "one base per site, per strand"
    assert "xheads.splice.weight" in f["model"] and "xheads.splice.weight" not in p["model"]


def test_a_label_store_with_unknown_values_trains_and_scores_without_them(genomes, tmp_path, monkeypatch):
    """A label store whose record names unknown.u8 (``prep_splice_labels.py --evidence supported``): the run says
    that the unknown values are left out, trains with reverse-complement rows and scores the held-out rows."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    total = int(np.fromfile(genomes["hgt"] / "bases.u8", dtype=np.uint8).size)
    d = tmp_path / "labels"
    d.mkdir()
    rng = np.random.default_rng(4)
    lab, unk = np.zeros(total, dtype=np.uint8), np.zeros(total, dtype=np.uint8)
    bits = {"donor_plus": 0, "acceptor_plus": 1, "donor_minus": 2, "acceptor_minus": 3}
    for b in bits.values():
        lab[rng.random(total) < 0.02] |= 1 << b
        unk[rng.random(total) < 0.05] |= 1 << b
    unk &= ~lab
    lab.tofile(d / "splice.u8")
    unk.tofile(d / "unknown.u8")
    (d / "splice.json").write_text(json.dumps(dict(
        genome="hgt", total_bases=total, bits=bits, definition="one base per site, per strand", splice_sha256="x",
        unknown=dict(file="unknown.u8", sha256="u"),
        check={k: dict(sites=int(((lab >> b) & 1).sum())) for k, b in bits.items()})))
    args = [a if a != "splice:2" else f"splice:{d}" for a in child] + ["--rc"]
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    said = MGT.flat(res.output + ((out / "train.log").read_text() if (out / "train.log").exists() else ""))
    assert "unknown values left out of the loss and the held-out score on splice (1 of 1 stores mark them)" in said
    s = pl.read_csv(out / "xheads.csv").filter(pl.col("head") == "splice").sort("step")
    assert np.isfinite(s["heldout_mean"].cast(pl.Float64).to_numpy()).all() and (s["heldout_n"] > 0).all()
    moved = np.diff(np.concatenate([[0], s["updates"].to_numpy()])) > 0
    loss = s["train_loss"].cast(pl.Float64).to_numpy()
    assert moved.any() and np.isfinite(loss[moved]).all()
    f = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert f["xstage"]["state"]["stores"]["splice"]["unknown_sha256"] == "u"


def test_a_state_store_trains_with_a_softmax_over_its_exclusive_groups(genomes, tmp_path, monkeypatch):
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    total = int(np.fromfile(genomes["hgt"] / "bases.u8", dtype=np.uint8).size)
    d = tmp_path / "labels"
    d.mkdir()
    rng = np.random.default_rng(4)
    bits = {"a_plus": 0, "b_plus": 1, "a_minus": 2, "b_minus": 3}
    lab = ((1 << rng.integers(0, 2, total)) | (4 << rng.integers(0, 2, total))).astype(np.uint8)   # one state per strand
    lab.tofile(d / "labels.u8")
    record = dict(genome="hgt", total_bases=total, dtype="uint8", bits=bits, definition="one state per base and strand",
                  labels_sha256="x", check={k: dict(sites=int(((lab >> b) & 1).sum())) for k, b in bits.items()})
    (d / "labels.json").write_text(json.dumps(record))
    args = [a if a != "splice:2" else f"splice:{d}" for a in child]
    res, _ = run(cli, monkeypatch, root, tmp_path / "refused", args + ["--xhead-softmax", "splice:1"])
    assert res.exit_code != 0                                   # the store names no exclusive groups
    (d / "labels.json").write_text(json.dumps(record | dict(exclusive=[["a_plus", "b_plus"], ["a_minus", "b_minus"]])))
    plain, _ = run(cli, monkeypatch, root, tmp_path / "plain", args)
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, args + ["--xhead-softmax", "splice:1"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "--xhead-softmax: splice gets a softmax cross-entropy at 1 over 2 groups of 2 states" in res.output
    first = lambda o: pl.read_csv(o / "xheads.csv").filter((pl.col("head") == "splice") & (pl.col("updates") > 0)).sort("step")[
        "train_loss"].cast(pl.Float64)[0]
    assert np.isfinite(first(out)) and first(out) > first(tmp_path / "plain") + 0.3     # the term adds about log 2


def test_heads_train_without_an_ntv3_head_from_the_split_alone(genomes, tmp_path, monkeypatch):
    """A run with no NTv3 head (a control arm) takes the training mask from --xhead-split."""
    root, parent0, store, child0 = setup(genomes, tmp_path, monkeypatch)
    nd = root / "hg_ntv3"
    plain = SMALL + ["--eval-every", "1", "--lr", str(LR)]
    parent = tmp_path / "plain-parent"
    res, _ = run(cli, monkeypatch, root, parent, plain + ["--curriculum", "1024:4"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    args = plain + ["--curriculum", f"1024:{STEPS}", "--init", str(parent / "checkpoint.pt"), "--start-step", "4",
                    "--xhead", f"dnase:{store}", "--rc"] + STAGE
    res, _ = run(cli, monkeypatch, root, tmp_path / "no-split", args)
    assert res.exit_code != 0 and "--xhead-split" in MGT.flat(res.output + repr(res.exception))
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, args + ["--xhead-split", str(nd / "split.u8")])
    assert res.exit_code == 0, res.output + repr(res.exception)
    d = pl.read_csv(out / "xheads.csv").filter(pl.col("head") == "dnase").sort("step")
    prev, switch = replay(d)
    assert switch is not None and prev >= 6 and (d["heldout_n"] > 0).all()
    f = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert f["config"]["n_ntv3"] == 0 and f["config"]["xheads"] == [["dnase", 3]] and "ntv3" not in f


def test_a_head_is_added_on_a_plain_resume(genomes, tmp_path, monkeypatch):
    """A running stage gains a head at a restart: no --init, no second head-only phase, the old head's counts go on."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    total = int(np.fromfile(genomes["hgt"] / "bases.u8", dtype=np.uint8).size)
    d = tmp_path / "labels"
    d.mkdir()
    rng = np.random.default_rng(4)
    lab = np.zeros(total, dtype=np.uint8)
    bits = {"donor_plus": 0, "acceptor_plus": 1, "donor_minus": 2, "acceptor_minus": 3}
    for b in bits.values():
        lab[rng.random(total) < 0.02] |= 1 << b
    lab.tofile(d / "splice.u8")
    (d / "splice.json").write_text(json.dumps(dict(
        genome="hgt", total_bases=total, bits=bits, definition="one base per site, per strand", splice_sha256="x",
        check={k: dict(sites=int(((lab >> b) & 1).sum())) for k, b in bits.items()})))
    first = [a for a in child if a != "splice:2"]
    assert first.count("--xhead") == 2
    k = len(first) - 1 - first[::-1].index("--xhead")           # drop the second --xhead flag with its value
    first = first[:k] + first[k + 1:]
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, first + ["--stop-step", "11"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    mid = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert mid["xstage"]["state"]["phase"] == "joint" and list(mid["xstage"]["state"]["updates"]) == ["dnase"]
    again = [a for a in first if a not in ("--init", str(parent / "checkpoint.pt"), "--start-step", "4")]
    res, _ = run(cli, monkeypatch, root, out, again + ["--xhead", f"splice:{d}"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    text = MGT.flat(res.output)
    assert "added on resume: ['splice']" in text and "phase joint" in text
    end = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    st = end["xstage"]["state"]
    assert st["phase"] == "joint" and st["active"]["splice"] == mid["xstage"]["state"]["stage_step"]
    assert st["updates"]["dnase"] >= mid["xstage"]["state"]["updates"]["dnase"] and st["updates"]["splice"] > 0
    assert end["config"]["xheads"] == [["dnase", 3], ["splice", 4]]
    assert len(end["optimizer"]["param_groups"]) == 6
    x = pl.read_csv(out / "xheads.csv")
    s = x.filter(pl.col("head") == "splice").sort("step")
    assert s["step"].to_list() == list(range(12, STEPS + 1)) and set(s["phase"].to_list()) == {"joint"}
    replay(x.filter(pl.col("head") == "dnase").sort("step"))    # the first head's schedule runs through the restart
    # the heads may only be appended
    k = again.index(f"dnase:{store}")
    swapped = again[:k - 1] + again[k + 1:] + ["--xhead", f"splice:{d}", "--xhead", f"dnase:{store}"]
    res, _ = run(cli, monkeypatch, root, out, swapped)
    assert res.exit_code != 0 and "must come first" in MGT.flat(res.output + repr(res.exception))


def test_a_tower_head_trains_on_a_label_store(genomes, tmp_path, monkeypatch):
    """--xhead-tower splice=short:32 reaches the model's config (the model here is a stub: the head itself is tested
    in test_kron_dna_xheads.py), the head trains and is scored; an unknown kind is refused."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    d = splice_labels(tmp_path, genomes["hgt"])
    args = [a if a != "splice:2" else f"splice:{d}" for a in child] + ["--xhead-tower", "splice=short:32"]
    res, _ = run(cli, monkeypatch, root, tmp_path / "child", args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "splice is a short tower, width 32, 8 bases a side" in MGT.flat(res.output)
    f = torch.load(tmp_path / "child" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert f["config"]["xhead_towers"] == [["splice", "short", 32]]
    s = pl.read_csv(tmp_path / "child" / "xheads.csv").filter(pl.col("head") == "splice")
    assert set(s["heldout_metric"].to_list()) == {"average_precision"} and s["updates"][-1] > 0
    res, _ = run(cli, monkeypatch, root, tmp_path / "bad", child + ["--xhead-tower", "splice=wide"])
    assert res.exit_code != 0


def test_another_head_kind_starts_from_init_and_never_on_a_plain_resume(genomes, tmp_path, monkeypatch):
    """--xhead-kind kron on a checkpoint whose heads are MLPs: --init drops their weights (the new heads start
    untrained, the trunk is the checkpoint's); a plain resume refuses, since the stage's heads would change kind."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, child + ["--stop-step", "8"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    again = [a for a in child if a not in ("--init", str(parent / "checkpoint.pt"), "--start-step", "4")]
    res, _ = run(cli, monkeypatch, root, out, again + ["--xhead-kind", "kron"])
    assert res.exit_code != 0 and "of kind mlp" in MGT.flat(res.output + repr(res.exception))
    k = child.index("--init")
    switched = child[:k + 1] + [str(out / "checkpoint.pt"), "--start-step", "8"] + child[k + 4:] + ["--xhead-kind", "kron"]
    res, _ = run(cli, monkeypatch, root, tmp_path / "kron", switched)
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "mlp heads are not loaded" in MGT.flat(res.output)
    end = torch.load(tmp_path / "kron" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert end["config"]["xhead_kind"] == "kron" and end["xstage"]["plan"]["heads"] == ["dnase", "splice"]


def test_a_binned_head_trains_on_bin_means_and_its_bin_is_fixed_for_life(genomes, tmp_path, monkeypatch):
    """--xhead-bin dnase=128: the head predicts per 128 bases, its loss and its held-out Pearson run on bins; a resume
    that changes the bin is refused; a binary head cannot be binned."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, child + ["--xhead-bin", "dnase=128", "--stop-step", "8"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    mid = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert mid["config"]["xheads"] == [["dnase", 3, 128], ["splice", 2]]
    d = pl.read_csv(out / "xheads.csv").filter(pl.col("head") == "dnase")
    loss = d["train_loss"].cast(pl.Float64, strict=False).drop_nulls()
    assert loss.len() > 0 and loss.is_finite().all() and (d["heldout_n"].cast(pl.Int64, strict=False) > 0).any()
    again = [a for a in child if a not in ("--init", str(parent / "checkpoint.pt"), "--start-step", "4")]
    res, _ = run(cli, monkeypatch, root, out, again)                              # without the bin
    assert res.exit_code != 0 and "other outputs or bins" in MGT.flat(res.output + repr(res.exception))
    res, _ = run(cli, monkeypatch, root, out, again + ["--xhead-bin", "dnase=128"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    res, _ = run(cli, monkeypatch, root, tmp_path / "bad", child + ["--xhead-bin", "nohead=128"])
    assert res.exit_code != 0 and "--xhead-bin" in MGT.flat(res.output + repr(res.exception))


def test_a_pre_binned_store_trains_its_head_on_cells_with_windows_on_the_grid(genomes, tmp_path, monkeypatch):
    """--xhead dnase:<binned store>: the head's bin comes from the store, every primary window starts on the store's
    grid (the loader refuses one that does not), training and held-out scoring run on cells; another bin is refused."""
    import importlib.util
    from pathlib import Path as P_
    spec = importlib.util.spec_from_file_location(
        "bin_track_store", P_(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "bin_track_store.py")
    BT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(BT)
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    binned = tmp_path / "binned"
    with monkeypatch.context() as mp:                  # the harness records reads; building the store writes
        mp.setattr(np, "memmap", MGT.REAL_MEMMAP)
        BT.main(store, binned, bin=128, part=0, parts=1, block_cells=2048)
    args = [a if a != f"dnase:{store}" else f"dnase:{binned}" for a in child]
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    end = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert end["config"]["xheads"][0] == ["dnase", 3, 128]
    d = pl.read_csv(out / "xheads.csv").filter(pl.col("head") == "dnase")
    # a step with no whole supervised cell makes no update; its row's train_loss is NaN (no loss to average)
    upd = d.with_columns(pl.col("updates").diff().fill_null(pl.col("updates")).alias("new"))
    loss = upd.filter(pl.col("new") > 0)["train_loss"].cast(pl.Float64, strict=False)
    assert loss.len() > 0 and loss.is_finite().all() and (d["heldout_n"].cast(pl.Int64, strict=False) > 0).any()
    res, _ = run(cli, monkeypatch, root, tmp_path / "bad", args + ["--xhead-bin", "dnase=64"])
    assert res.exit_code != 0 and "binned at 128" in MGT.flat(res.output + repr(res.exception))


def test_an_init_moves_a_binned_head_to_a_finer_store_with_its_weights(genomes, tmp_path, monkeypatch):
    """A head trained on a 128-bp store goes on, through --init, on a 32-bp store of the same tracks: the same head
    name, its bin now 32, and every one of its weights taken from the checkpoint (none starts fresh)."""
    import importlib.util
    from pathlib import Path as P_
    spec = importlib.util.spec_from_file_location(
        "bin_track_store", P_(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "bin_track_store.py")
    BT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(BT)
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    coarse, fine = tmp_path / "bin128", tmp_path / "bin32"
    with monkeypatch.context() as mp:
        mp.setattr(np, "memmap", MGT.REAL_MEMMAP)
        BT.main(store, coarse, bin=128, part=0, parts=1, block_cells=2048)
        BT.main(store, fine, bin=32, part=0, parts=1, block_cells=2048)
    first = tmp_path / "first"
    res, _ = run(cli, monkeypatch, root, first, [a if a != f"dnase:{store}" else f"dnase:{coarse}" for a in child])
    assert res.exit_code == 0, res.output + repr(res.exception)
    was = torch.load(first / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert was["config"]["xheads"][0] == ["dnase", 3, 128]
    args = [f"dnase:{fine}" if a == f"dnase:{store}" else str(first / "checkpoint.pt") if a == str(parent / "checkpoint.pt")
            else a for a in child]
    out = tmp_path / "second"
    res, _ = run(cli, monkeypatch, root, out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    now = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert now["config"]["xheads"][0] == ["dnase", 3, 32]
    said = MGT.flat(res.output)
    new = said.split("initialised from", 1)[1].split("dropped:", 1)[0]
    assert "xheads.dnase" not in new, new                      # no weight of the head starts fresh
    keys = [k for k in was["model"] if k.startswith("xheads.dnase.")]
    assert keys and all(now["model"][k].shape == was["model"][k].shape for k in keys)
    d = pl.read_csv(out / "xheads.csv").filter(pl.col("head") == "dnase")
    assert (d["heldout_n"].cast(pl.Int64, strict=False) > 0).any()
    # the finer store is also scored at its own cells, in a file of its own; the 128-bp store has none
    fine = pl.read_csv(out / "xheads_fine.csv").filter(pl.col("head") == "dnase")
    assert set(fine["cell_bp"].to_list()) == {32} and (fine["heldout_n"] > 0).any()
    both = fine.join(d.select("step", n128=pl.col("heldout_n").cast(pl.Int64, strict=False)), on="step").filter(pl.col("n128") > 0)
    assert both.height > 0 and (both["heldout_n"] == 4 * both["n128"]).all()      # four cells per 128 bases
    assert not (first / "xheads_fine.csv").exists()


@pytest.mark.parametrize("kind", ["mlp", "kron"])
def test_a_heads_weights_have_one_shape_at_128_and_at_32_bases(kind, monkeypatch):
    """The real model: a head at bin 128 and the same head at bin 32 hold tensors of the same names and shapes, and
    the finer head runs with the coarser one's weights (four times the cells)."""
    import kron_core.blocks
    from kron_core.testing import CausalMixer
    from test_kron_dna_split import small
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)      # the recurrent kernel needs a card
    base = small("v2").config.to_dict()
    made = {}
    for b in (128, 32):
        torch.manual_seed(0)
        made[b] = G.KronGenome(G.KronGenomeConfig(**{**base, "xheads": [["dnase", 3, b]], "xhead_kind": kind,
                                                     "xhead_bin": 32, "xhead_width": 64}))
    a, f = ({k: v for k, v in made[b].state_dict().items() if k.startswith("xheads.")} for b in (128, 32))
    assert a and a.keys() == f.keys() and all(a[k].shape == f[k].shape for k in a)
    made[32].load_state_dict(made[128].state_dict())
    L = 1024
    seq = torch.randint(0, 4, (1, L))
    seg = torch.zeros(1, L // 2 ** made[32].config.n_down, dtype=torch.long)
    ctx = torch.zeros(1, dtype=torch.long) if made[32].config.n_contexts > 0 else None
    outs = {}
    for b in (128, 32):
        m = made[b].eval()
        m.x_active, m.x_span = {"dnase"}, (0, L)
        with torch.no_grad():
            m(seq, seg, ctx)
        outs[b] = m.last_x["dnase"][0]
    assert outs[128].shape == (L // 128, 3) and outs[32].shape == (L // 32, 3)
    assert torch.isfinite(outs[32]).all()


def splice_labels(tmp_path, primary, name="labels"):
    total = int(np.fromfile(primary / "bases.u8", dtype=np.uint8).size)
    d = tmp_path / name
    d.mkdir(parents=True)
    rng = np.random.default_rng(4)
    lab = np.zeros(total, dtype=np.uint8)
    bits = {"donor_plus": 0, "acceptor_plus": 1, "donor_minus": 2, "acceptor_minus": 3}
    for b in bits.values():
        lab[rng.random(total) < 0.02] |= 1 << b
    lab.tofile(d / "splice.u8")
    (d / "splice.json").write_text(json.dumps(dict(
        genome="hgt", total_bases=total, bits=bits, definition="one base per site, per strand", splice_sha256="x",
        check={k: dict(sites=int(((lab >> b) & 1).sum())) for k, b in bits.items()})))
    return d


def test_a_head_cycle_trains_one_group_per_step_and_reads_only_its_stores(genomes, tmp_path, monkeypatch):
    """--xhead-cycle 'dnase;splice': each optimizer step updates one head, in turn; both train; the loader reads the
    DNase store less than without the cycle (only on its steps and in evaluation); a bad cycle is refused."""
    from kron_dna import xheads as XH
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    args = [a if a != "splice:2" else f"splice:{splice_labels(tmp_path, genomes['hgt'])}" for a in child]
    reads: list = []
    real = XH.TrackStore.window

    def counted(self, *a, **k):
        reads.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(XH.TrackStore, "window", counted)
    res, _ = run(cli, monkeypatch, root, tmp_path / "all", args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    n_all = len(reads)
    reads.clear()
    out = tmp_path / "cycle"
    res, _ = run(cli, monkeypatch, root, out, args + ["--xhead-cycle", "dnase;splice", "--xhead-recompute"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert 0 < len(reads) < n_all
    x = pl.read_csv(out / "xheads.csv")
    new = {h: np.diff(np.concatenate([[0], x.filter(pl.col("head") == h).sort("step")["updates"].to_numpy()]))
           for h in ("dnase", "splice")}
    assert not (new["dnase"] & new["splice"]).any()                  # never both heads in one step
    assert new["dnase"].sum() > 0 and new["splice"].sum() > 0
    steps = x.filter(pl.col("head") == "dnase").sort("step")["step"].to_numpy()
    assert ((steps[new["dnase"] > 0] - 1) % 2 == 0).all() and ((steps[new["splice"] > 0] - 1) % 2 == 1).all()
    for bad, why in (("dnase", "in no group"), ("dnase;splice;nohead", "not a head"), ("dnase;;splice", "empty")):
        res, _ = run(cli, monkeypatch, root, tmp_path / "bad", args + ["--xhead-cycle", bad])
        assert res.exit_code != 0 and why in MGT.flat(res.output + repr(res.exception)), bad


def test_a_head_s_own_loss_scale_is_parsed_recorded_and_refused_when_wrong(genomes, tmp_path, monkeypatch):
    """--xhead-scale NAME=W: parsed per head, said in the log and kept in the run record; a name that is no head, a
    head given twice and a factor that is no number >= 0 are refused."""
    from kron_dna import xheads as XH
    assert XH.parse_scales(["a=0.1", "b = 2"], ["a", "b", "c"]) == {"a": 0.1, "b": 2.0}
    assert XH.parse_scales([], ["a"]) == {}
    for bad, why in ((["x=1"], "not a head"), (["a"], "not NAME=W"), (["a=1", "a=2"], "given twice"),
                     (["a=-1"], ">= 0"), (["a=much"], ">= 0")):
        with pytest.raises(ValueError, match=why):
            XH.parse_scales(bad, ["a", "b"])
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    out = tmp_path / "scaled"
    res, _ = run(cli, monkeypatch, root, out, child + ["--xhead-scale", "dnase=0.1"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "--xhead-scale: dnase x 0.1" in MGT.flat(res.output)
    assert json.loads((out / "run_record.json").read_text())["xheads"]["scale"] == {"dnase": 0.1}
    res, _ = run(cli, monkeypatch, root, tmp_path / "bad", child + ["--xhead-scale", "nohead=0.1"])
    assert res.exit_code != 0 and "not a head" in MGT.flat(res.output + repr(res.exception))


def test_a_head_in_fewer_groups_gets_its_loss_scaled():
    from kron_dna import xheads as XH
    g = XH.parse_cycle("a,b;a;c", ["a", "b", "c"])
    assert g == [{"a", "b"}, {"a"}, {"c"}]


def test_a_further_genome_trains_its_channels_and_an_init_widens_the_readout(genomes, tmp_path, monkeypatch):
    """--xhead-species with --genome gB: the DNase head gains gB's 3 channels (per-base track stores never share a
    channel, so they are appended), the splice head shares its 4 label channels; the run trains; a child run that
    adds the species with --init widens the parent's readout, copying the old rows."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    lab_h = splice_labels(tmp_path, genomes["hgt"], "lab_h")
    lab_b = splice_labels(tmp_path, genomes["gB"], "lab_b")
    (tmp_path / "gb").mkdir()
    gb_store = make_store(tmp_path / "gb", genomes["gB"])
    base = [a if a != "splice:2" else f"splice:{lab_h}" for a in child] + ["--genome", "gB:0.3:0"]
    first = tmp_path / "first"
    res, _ = run(cli, monkeypatch, root, first, base + ["--stop-step", "8"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    k = base.index("--init")
    again = base[:k + 1] + [str(first / "checkpoint.pt"), "--start-step", "8"] + base[k + 4:] + [
        "--xhead-only", "0", "--xhead-species", f"dnase=gB:{gb_store}", "--xhead-species", f"splice=gB:{lab_b}"]
    out = tmp_path / "species"
    res, _ = run(cli, monkeypatch, root, out, again)
    assert res.exit_code == 0, res.output + repr(res.exception)
    text = MGT.flat(res.output)
    assert "--xhead-species dnase: 3 hgt channels + gB: 3 (0 shared) = 6 outputs" in text
    assert "--xhead-species splice: 4 hgt channels + gB: 4 (4 shared) = 4 outputs" in text
    assert "widened readouts (old channels kept, new rows fresh): dnase 3 -> 6" in text
    f = torch.load(first / "checkpoint.pt", map_location="cpu", weights_only=False)
    e = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert e["config"]["xheads"] == [["dnase", 6], ["splice", 4]]
    assert e["xstage"]["state"]["stores"]["dnase"]["species"]["gB"]["channels"] == [3, 4, 5]
    x = pl.read_csv(out / "xheads.csv")
    assert x.filter(pl.col("head") == "dnase")["updates"].max() > 0
    w0 = f["model"]["xheads.dnase.weight"]
    assert e["model"]["xheads.dnase.weight"].shape[0] == 6 and w0.shape[0] == 3
    for bad, why in ((f"nohead=gB:{gb_store}", "for a NAME of --xhead"), (f"dnase=gA:{gb_store}", "not a --genome"),
                     (f"dnase=gB:{store}", "the store covers")):
        res, _ = run(cli, monkeypatch, root, tmp_path / "bad", again + ["--xhead-species", bad])
        assert res.exit_code != 0 and why in MGT.flat(res.output + repr(res.exception)), bad
    per = [float(v) for v in x.filter(pl.col("head") == "dnase")["heldout_per_channel"].to_list()[-1].split()]
    assert len(per) == 6 and np.isfinite(per[:3]).all()         # the primary's held-out rows: its own channels
    g = pl.read_csv(out / "xheads_genomes.csv")                  # gB's held-out rows score apart (review 23 Nov)
    gd = g.filter((pl.col("head") == "dnase") & (pl.col("genome") == "gB"))
    per_g = [float(v) for v in gd["heldout_per_channel"].to_list()[-1].split()]
    assert len(per_g) == 6 and np.isfinite(per_g[3:]).all()     # gB's channels, on its held-out contig


def test_a_further_genome_split_is_checked_and_used(genomes, tmp_path, monkeypatch):
    """--xhead-genome-split gB=SPLIT: a per-base split of gB (orthologs of the primary's held-out chromosomes held
    out); a split of another length, or of a genome without --xhead-species, is refused."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    lab_h = splice_labels(tmp_path, genomes["hgt"], "lab_h")
    lab_b = splice_labels(tmp_path, genomes["gB"], "lab_b")
    n = int(np.fromfile(genomes["gB"] / "bases.u8", dtype=np.uint8).size)
    sp = np.ones(n, dtype=np.uint8)
    sp[: n // 3] = 4                                              # a third of gB, on its training contigs too
    sp.tofile(tmp_path / "gb_split.u8")
    np.ones(n - 1, dtype=np.uint8).tofile(tmp_path / "short.u8")
    args = [a if a != "splice:2" else f"splice:{lab_h}" for a in child] + [
        "--genome", "gB:0.3:0", "--xhead-only", "0", "--xhead-species", f"splice=gB:{lab_b}"]
    out = tmp_path / "split"
    res, _ = run(cli, monkeypatch, root, out, args + ["--xhead-genome-split", f"gB={tmp_path / 'gb_split.u8'}"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "--xhead-genome-split gB: 33.3% of its bases held out" in MGT.flat(res.output)
    # all of gB held out: its training rows are all N (no input, no target); the primary's rows are not
    (np.ones(n, dtype=np.uint8) * 4).tofile(tmp_path / "gb_all.u8")
    SEQS.clear()
    res, _ = run(cli, monkeypatch, root, tmp_path / "all4", args + ["--xhead-genome-split", f"gB={tmp_path / 'gb_all.u8'}"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    rows = torch.cat([s_.reshape(-1, s_.shape[-1]) for s_ in SEQS])
    all_n = ((rows == 4) | (rows == 5)).all(1)                     # 5: the mask token, itself over an N
    assert all_n.any() and not all_n.all()
    for bad, why in ((f"gB={tmp_path / 'short.u8'}", "the genome has"), (f"gA={tmp_path / 'gb_split.u8'}", "for a genome of")):
        res, _ = run(cli, monkeypatch, root, tmp_path / "bad", args + ["--xhead-genome-split", bad])
        assert res.exit_code != 0 and why in MGT.flat(res.output + repr(res.exception)), bad


def test_a_binned_store_with_a_multi_mask_trains_with_the_keep_mask(genomes, tmp_path, monkeypatch):
    """A pre-binned store carrying multi_mask.u8 (a unique and a multi version of a track): the loss gets the keep
    mask (said in the log), training and held-out scoring run, and the losses stay finite with every cell of the
    unique channel left out."""
    import importlib.util
    import json
    from pathlib import Path as P_
    spec = importlib.util.spec_from_file_location(
        "bin_track_store", P_(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "bin_track_store.py")
    BT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(BT)
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    binned = tmp_path / "binned"
    with monkeypatch.context() as mp:
        mp.setattr(np, "memmap", MGT.REAL_MEMMAP)
        BT.main(store, binned, bin=128, part=0, parts=1, block_cells=2048)
        meta = json.loads((binned / "binned.json").read_text())
        ids = meta["ids"]
        np.ones((meta["cells"], 1), dtype=np.uint8).tofile(binned / "multi_mask.u8")   # every cell disagrees
    (binned / "multi_mask.json").write_text(json.dumps(dict(pairs=[dict(unique=ids[0], multi=ids[1])])))
    args = [a if a != f"dnase:{store}" else f"dnase:{binned}" for a in child]
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "unique-against-multi keep mask on ['dnase']" in MGT.flat(res.output + (out / "train.log").read_text()
                                                                     if (out / "train.log").exists() else res.output)
    d = pl.read_csv(out / "xheads.csv").filter(pl.col("head") == "dnase")
    upd = d.with_columns(pl.col("updates").diff().fill_null(pl.col("updates")).alias("new"))
    loss = upd.filter(pl.col("new") > 0)["train_loss"].cast(pl.Float64, strict=False)
    assert loss.len() > 0 and loss.is_finite().all()


def test_a_binned_store_gap_takes_its_channel_out_of_the_row_mask(genomes, tmp_path, monkeypatch):
    """A binned store whose track records an unobserved stretch covering the whole genome: training still runs and
    that channel is never supervised (its head's cmask drops it on every row), so the head learns no false zeros."""
    import importlib.util
    import json
    from pathlib import Path as P_
    spec = importlib.util.spec_from_file_location(
        "bin_track_store", P_(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "bin_track_store.py")
    BT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(BT)
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    binned = tmp_path / "binned"
    with monkeypatch.context() as mp:
        mp.setattr(np, "memmap", MGT.REAL_MEMMAP)
        BT.main(store, binned, bin=128, part=0, parts=1, block_cells=2048)
    meta = json.loads((binned / "binned.json").read_text())
    contigs = pl.read_parquet(root / "genome" / str(meta.get("genome")) / "contigs.parquet")
    every = [f"{r['chrom']}:{r['start']}-{r['end']}" for r in contigs.iter_rows(named=True)]
    meta["tracks"] = [dict(unobserved_contigs=every if k == 0 else []) for k in range(len(meta["ids"]))]
    (binned / "binned.json").write_text(json.dumps(meta))
    import kron_dna.xheads as XH_
    monkeypatch.setenv("KRON_FM_DATA", str(root.parent))
    st = XH_.BinnedTrackStore.open(binned)
    assert st.covered(0, 1024).tolist()[0] is False and all(st.covered(0, 1024).tolist()[1:])
    args = [a if a != f"dnase:{store}" else f"dnase:{binned}" for a in child]
    res, _ = run(cli, monkeypatch, root, tmp_path / "child", args)
    assert res.exit_code == 0, res.output + repr(res.exception)


def test_an_init_adding_a_genome_after_a_further_one_keeps_every_old_readout_row(genomes, tmp_path, monkeypatch):
    """The T2T arm's case (Astra's review, 30 Nov): a parent whose head already carries a further genome's channels
    (hg38 + mm10 there; hgt + gB here) and whose stage records the primary's ids only, initialising a child that
    appends one more genome (CHM13 there; gA here). The readout widened at init keeps the parent's rows, the further
    genome's included, at their positions, and the new genome's rows are fresh."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    lab_h = splice_labels(tmp_path, genomes["hgt"], "lab_h")
    (tmp_path / "gb").mkdir()
    (tmp_path / "ga").mkdir()
    gb_store = make_store(tmp_path / "gb", genomes["gB"])
    ga_store = make_store(tmp_path / "ga", genomes["gA"])
    base = [a if a != "splice:2" else f"splice:{lab_h}" for a in child] + ["--genome", "gB:0.3:0", "--xhead-only", "0"]
    first = tmp_path / "first"
    res, _ = run(cli, monkeypatch, root, first, base + ["--stop-step", "8", "--xhead-species", f"dnase=gB:{gb_store}"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    f = torch.load(first / "checkpoint.pt", map_location="cpu", weights_only=False)
    w_parent = {k: v for k, v in f["model"].items() if k.startswith("xheads.dnase.")}
    assert all(v.shape[0] == 6 for v in w_parent.values() if v.dim() >= 1)
    seen = {}
    real_expand = G.expand_state_dict

    def spy(state, model, **kw):                     # the widened tensors as they go into the model, before training
        seen.update({k: v.clone() for k, v in state.items() if k.startswith("xheads.dnase.")})
        return real_expand(state, model, **kw)

    monkeypatch.setattr(G, "expand_state_dict", spy)
    k = base.index("--init")
    again = base[:k + 1] + [str(first / "checkpoint.pt"), "--start-step", "8"] + base[k + 4:] + [
        "--genome", "gA:0.3:0:a4", "--xhead-species", f"dnase=gB:{gb_store}", "--xhead-species", f"dnase=gA:{ga_store}"]
    res, _ = run(cli, monkeypatch, root, tmp_path / "child3", again)
    assert res.exit_code == 0, res.output + repr(res.exception)
    text = MGT.flat(res.output)
    assert "widened readouts (old channels kept, new rows fresh): dnase 6 -> 9" in text
    e = torch.load(tmp_path / "child3" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert e["xstage"]["state"]["stores"]["dnase"]["species"]["gB"]["channels"] == [3, 4, 5]
    assert e["xstage"]["state"]["stores"]["dnase"]["species"]["gA"]["channels"] == [6, 7, 8]
    for name, v in w_parent.items():
        if v.dim() >= 1:
            assert seen[name].shape[0] == 9
            assert torch.equal(seen[name][:6], v), name           # hgt and gB rows where they were
    # the same child with its genomes listed the other way round: gA's channels come before gB's, and gB's trained
    # rows follow gB's channels by id (a positional copy put them on gA's)
    seen.clear()
    swapped = again[:-4] + ["--xhead-species", f"dnase=gA:{ga_store}", "--xhead-species", f"dnase=gB:{gb_store}"]
    res, _ = run(cli, monkeypatch, root, tmp_path / "child3s", swapped)
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "readout rows matched to the checkpoint's channels by id (the order or selection changed): dnase 6 of 9 kept" \
        in MGT.flat(res.output)
    e = torch.load(tmp_path / "child3s" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert e["xstage"]["state"]["stores"]["dnase"]["species"]["gA"]["channels"] == [3, 4, 5]
    assert e["xstage"]["state"]["stores"]["dnase"]["species"]["gB"]["channels"] == [6, 7, 8]
    for name, v in w_parent.items():
        if v.dim() >= 1:
            assert torch.equal(seen[name][:3], v[:3]) and torch.equal(seen[name][6:], v[3:]), name
            assert not torch.equal(seen[name][3:6], v[3:]), name


HINTS: list = []
SKIPS: list = []                                    # xhead_hint_skip of each model the command built


class StubWithHints(StubWithHeads):
    """Records the hint each forward was given (``x_hint``), as KronGenome would read it."""

    def __init__(self, config):
        super().__init__(config)
        self.x_hint, self.hints_config = None, list(config.xhead_hints)
        SKIPS.append(config.xhead_hint_skip)

    def forward(self, seq, segments=None, context=None):
        HINTS.append((self.training, None if self.x_hint is None else
                      {k: v.detach().cpu().clone() for k, v in self.x_hint.items()}, tuple(seq.shape)))
        return super().forward(seq, segments, context)


def test_a_hint_reaches_the_head_in_training_and_stays_out_of_held_out_scores(genomes, tmp_path, monkeypatch):
    """--xhead-hint splice=STORE (the primary's) and the genome table's hint column (gB's): training forwards get
    ``x_hint`` [rows, channels + 1, window], a row's flag set when its genome has a hint and it was not withheld;
    held-out forwards get none unless --eval-hints; a hint of the wrong size or for no head is refused."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    monkeypatch.setattr(G, "KronGenome", StubWithHints)
    lab_h = splice_labels(tmp_path, genomes["hgt"], "lab_h")
    lab_b = splice_labels(tmp_path, genomes["gB"], "lab_b")
    hint_h = splice_labels(tmp_path, genomes["hgt"], "hint_h")
    hint_b = splice_labels(tmp_path, genomes["gB"], "hint_b")
    table = tmp_path / "genomes.tsv"
    table.write_text(f"genome\tshare\tcontext\thead\tstore\thint\ngB\t0.3\t0\tsplice\t{lab_b}\t{hint_b}\n")
    args = [a if a != "splice:2" else f"splice:{lab_h}" for a in child] + [
        "--xhead-only", "0", "--genome-file", str(table), "--xhead-hint", f"splice={hint_h}"]

    def go(name, more):
        HINTS.clear()
        res, _ = run(cli, monkeypatch, root, tmp_path / name, args + more)
        assert res.exit_code == 0, res.output + repr(res.exception)
        return MGT.flat(res.output), list(HINTS)

    text, seen = go("all", ["--hint-drop", "0"])
    assert "--xhead-hint splice: 4 channels + 1, hint stores for the primary and 1 further genomes" in text
    assert "hints shown on" in text
    train = [h for tr, h, _ in seen if tr]
    assert train and all(h is not None and set(h) == {"splice"} for h in train)
    assert all(h is None for tr, h, _ in seen if not tr)              # held-out scores read no hint
    for (tr, h, shape) in seen:
        if tr:
            x = h["splice"]
            assert x.shape == (shape[0], 5, shape[-1]) and set(x.unique().tolist()) <= {0.0, 1.0}
            assert x[:, 4].all()                                       # nothing withheld: every row has its hint
            assert 0 < float(x[:, :4].mean()) < 0.1                    # the stores' sparse sites, not noise
    _, seen = go("half", ["--hint-drop", "0.5"])
    flags = torch.cat([h["splice"][:, 4, 0] for tr, h, _ in seen if tr])
    assert 0 < float(flags.mean()) < 1                                 # some rows withheld, some shown
    held = [h["splice"] for tr, h, _ in seen if tr]
    assert all(not x[x[:, 4, 0] == 0].any() for x in held)             # a withheld row is all zero
    _, seen = go("eval", ["--hint-drop", "0", "--eval-hints"])
    assert any(h is not None for tr, h, _ in seen if not tr)
    assert set(SKIPS) == {0.0}                                         # no --hint-skip: the hint enters the input only
    go("skip", ["--hint-skip", "3"])
    assert SKIPS[-1] == 3.0                                            # the model is built with the path to the outputs
    text, _ = go("f1", ["--xhead-f1", "splice:0.5:donor"])              # an F1 term over the two donor channels
    assert "--xhead-f1: splice gets an F1 term at 0.5 over 2 channels (donor_plus, donor_minus)" in text
    for bad in ("splice:0.5:nope", "splice:0:donor", "nohead:0.5:donor", "splice:0.5"):
        res, _ = run(cli, monkeypatch, root, tmp_path / "badf1", args + ["--xhead-f1", bad])
        assert res.exit_code != 0 and "--xhead-f1" in res.output
    short = tmp_path / "short"
    short.mkdir()
    np.zeros(10, dtype=np.uint8).tofile(short / "splice.u8")
    (short / "splice.json").write_text((hint_h / "splice.json").read_text().replace(
        json.dumps(int(np.fromfile(genomes["hgt"] / "bases.u8", dtype=np.uint8).size)), "10"))
    for bad, why in ((["--xhead-hint", f"nope={hint_h}"], "not a head of --xhead"),
                     (["--xhead-hint", f"splice={short}"], "label store over the genome")):
        res, _ = run(cli, monkeypatch, root, tmp_path / "bad", [a for a in args if a not in ("--xhead-hint", f"splice={hint_h}")] + bad)
        assert res.exit_code != 0 and why in MGT.flat(res.output + repr(res.exception)), bad


def test_a_track_store_is_a_hint_too_with_the_same_presence_channel_and_withholding(genomes, tmp_path, monkeypatch):
    """--xhead-hint splice=track:STORE: a pre-binned track store of the primary genome as the hint. Training
    forwards get ``x_hint`` [rows, 4 + 1, window] of the store's summed-up log1p signal, the flag set on the primary's
    rows that were not withheld; held-out forwards get none unless --eval-hints; --hint-skip and a store of another
    size are refused; the model is built with a 5-channel hint and nothing else new."""
    import importlib.util
    from pathlib import Path as P_
    spec = importlib.util.spec_from_file_location(
        "bin_track_store", P_(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "bin_track_store.py")
    BT = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(BT)
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    monkeypatch.setattr(G, "KronGenome", StubWithHints)
    lab_h = splice_labels(tmp_path, genomes["hgt"], "lab_h")
    binned = tmp_path / "binned"
    with monkeypatch.context() as mp:                  # the harness records reads; building the store writes
        mp.setattr(np, "memmap", MGT.REAL_MEMMAP)
        BT.main(store, binned, bin=32, part=0, parts=1, block_cells=2048)
    args = [a if a != "splice:2" else f"splice:{lab_h}" for a in child] + [
        "--xhead-only", "0", "--xhead-hint", f"splice=track:{binned}"]

    def go(name, more):
        HINTS.clear()
        res, _ = run(cli, monkeypatch, root, tmp_path / name, args + more)
        assert res.exit_code == 0, res.output + repr(res.exception)
        return MGT.flat(res.output), list(HINTS)

    text, seen = go("all", ["--hint-drop", "0"])
    assert "--xhead-hint splice: 4 channels + 1, hint stores for the primary and 0 further genomes" in text
    assert "reads a track, 3 channels of binned" in text and "sense_max, sense_mean, antisense_max" in text
    end = torch.load(tmp_path / "all" / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert end["config"]["xhead_hints"] == [["splice", 5]] and end["config"]["xhead_hint_skip"] == 0.0
    train = [h["splice"] for tr, h, _ in seen if tr]
    assert train and all(h is None for tr, h, _ in seen if not tr)    # held-out scores read no hint
    for (tr, h, shape) in seen:
        if tr:
            assert h["splice"].shape == (shape[0], 5, shape[-1]) and h["splice"].dtype == torch.float32
    rows = torch.cat([x.reshape(-1, 5, x.shape[-1]) for x in train if x.shape[-1] == train[0].shape[-1]])
    shown = rows[:, 4, 0] > 0
    assert shown.any() and set(rows[:, 4].unique().tolist()) <= {0.0, 1.0}
    assert all(bool(r[4].all()) for r in rows[shown]) and not rows[~shown].any()   # no hint: values and flag zero
    sig = rows[shown][:, :4]
    assert sig.max() > 0.5 and sig.min() >= 0                          # log1p signal, not 0/1 labels
    assert torch.equal(sig[:, 0], sig[:, 2]) and torch.equal(sig[:, 1], sig[:, 3])  # unstranded channels: on both
    assert (sig[:, 0] >= sig[:, 1] - 1e-6).all() and (sig[:, 0] > sig[:, 1]).any()         # the largest and the mean
    _, seen = go("half", ["--hint-drop", "0.5"])
    held = [h["splice"] for tr, h, _ in seen if tr]
    flags = torch.cat([x[:, 4, 0] for x in held])
    assert 0 < float(flags.mean()) < 1 and all(not x[x[:, 4, 0] == 0].any() for x in held)   # a withheld row is zero
    _, seen = go("eval", ["--hint-drop", "0", "--eval-hints"])
    assert any(h is not None for tr, h, _ in seen if not tr)
    swap = lambda new: [a if a != f"splice=track:{binned}" else new for a in args]
    HINTS.clear()
    res, _ = run(cli, monkeypatch, root, tmp_path / "one", swap(f"splice=track:{binned}:F1") + ["--hint-drop", "0"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "reads a track, 1 channels of binned" in MGT.flat(res.output)
    one = torch.cat([h["splice"] for tr, h, _ in HINTS if tr])
    assert one[:, 4].any() and one[:, 0].max() > 0 and torch.equal(one[:, 0], one[:, 1])   # one channel: it is both
    short = tmp_path / "short"
    short.mkdir()
    for f_ in ("log1p.f16", "target.f16"):
        (short / f_).write_bytes((binned / f_).read_bytes())
    meta = json.loads((binned / "binned.json").read_text())
    (short / "binned.json").write_text(json.dumps(dict(meta, total_bases=meta["total_bases"] - 32)))
    for bad, why in ((args + ["--hint-skip", "3"], "not for a track hint"),
                     (swap(f"splice=track:{binned}:nope"), "no channel"),
                     (swap(f"splice=track:{store}"), "pre-binned track store"),
                     (swap(f"splice=track:{short}"), "its track store covers")):
        res, _ = run(cli, monkeypatch, root, tmp_path / "bad", bad)
        assert res.exit_code != 0 and why in MGT.flat(res.output + repr(res.exception)), why


def test_a_plain_resume_takes_a_genome_added_to_the_splice_head_only_when_told(genomes, tmp_path, monkeypatch):
    """The 691-species case (14 Dec): a run whose splice head learns from the primary only is stopped and resumed
    in place with a further genome's labels. Refused as another store unless --xhead-species-added names the head;
    then the stage, its counts and the optimizer go on, and the state records the genome added."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    lab_h = splice_labels(tmp_path, genomes["hgt"], "lab_h")
    lab_b = splice_labels(tmp_path, genomes["gB"], "lab_b")
    base = [a if a != "splice:2" else f"splice:{lab_h}" for a in child] + ["--genome", "gB:0.3:0", "--xhead-only", "0"]
    out = tmp_path / "run"
    res, _ = run(cli, monkeypatch, root, out, base + ["--stop-step", "8"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    mid = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert "species" not in mid["xstage"]["state"]["stores"]["splice"] or not mid["xstage"]["state"]["stores"]["splice"]["species"]
    again = [a for a in base if a not in ("--init", str(parent / "checkpoint.pt"), "--start-step", "4")] + [
        "--xhead-species", f"splice=gB:{lab_b}"]
    res, _ = run(cli, monkeypatch, root, out, again)
    assert res.exit_code != 0 and "species.gB differ" in MGT.flat(res.output + repr(res.exception))
    res, _ = run(cli, monkeypatch, root, out, again + ["--xhead-species-added", "nohead"])
    assert res.exit_code != 0 and "names heads this run does not have" in MGT.flat(res.output + repr(res.exception))
    res, _ = run(cli, monkeypatch, root, out, again + ["--xhead-species-added", "splice"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    end = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    st = end["xstage"]["state"]
    assert "gB" in st["stores"]["splice"]["species"] and st["active"] == mid["xstage"]["state"]["active"]
    assert [(c["head"], c["genome"], c["was"]) for c in st["store_changes"]] == [("splice", "gB", None)]
    assert st["updates"]["splice"] > mid["xstage"]["state"]["updates"]["splice"] and end["step"] == STEPS
    assert end["config"]["xheads"] == mid["config"]["xheads"]            # shared channels: the same outputs
    g = pl.read_csv(out / "xheads_genomes.csv")
    assert g.filter((pl.col("head") == "splice") & (pl.col("genome") == "gB")).height > 0


def test_a_plain_resume_takes_a_further_genomes_store_in_another_unit_only_when_told(genomes, tmp_path, monkeypatch):
    """The liver stores of 21 Dec: a further genome's store is built again in another unit (other scales and
    non-zero means, the same channels) and the run is resumed in place on it. Refused as another store, also with
    --xhead-rebuilt (a rebuild keeps its constants); --xhead-species-reunit names the head, and then the stage, its
    counts and the optimizer go on and the state records the constants before and after."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    (tmp_path / "gb1").mkdir()
    (tmp_path / "gb2").mkdir()
    gb1, gb2 = make_store(tmp_path / "gb1", genomes["gB"]), make_store(tmp_path / "gb2", genomes["gB"])
    rec = json.loads((gb2 / "dense.json").read_text())
    (gb2 / "dense.json").write_text(json.dumps(dict(rec, scales=[3.5] * 3, nonzero_mean=[1.4] * 3)))
    base = child + ["--genome", "gB:0.3:0", "--xhead-only", "0"]
    out = tmp_path / "run"
    res, _ = run(cli, monkeypatch, root, out, base + ["--xhead-species", f"dnase=gB:{gb1}", "--stop-step", "8"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    mid = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert mid["xstage"]["state"]["stores"]["dnase"]["species"]["gB"]["scales"] == [3.0] * 3
    again = [a for a in base if a not in ("--init", str(parent / "checkpoint.pt"), "--start-step", "4")] + [
        "--xhead-species", f"dnase=gB:{gb2}"]
    res, _ = run(cli, monkeypatch, root, out, again)
    text = MGT.flat(res.output + repr(res.exception))
    assert res.exit_code != 0 and "species.gB.nonzero_mean" in text and "species_reunit=True" in text
    res, _ = run(cli, monkeypatch, root, out, again + ["--xhead-rebuilt", "dnase"])
    assert res.exit_code != 0 and "species.gB.scales differ" in MGT.flat(res.output + repr(res.exception))
    res, _ = run(cli, monkeypatch, root, out, again + ["--xhead-species-reunit", "nohead"])
    assert res.exit_code != 0 and "names heads this run does not have" in MGT.flat(res.output + repr(res.exception))
    res, _ = run(cli, monkeypatch, root, out, again + ["--xhead-species-reunit", "dnase"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "--xhead-species-reunit: head dnase, genome gB: the store's constants moved" in MGT.flat(res.output)
    end = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    st = end["xstage"]["state"]
    assert st["stores"]["dnase"]["species"]["gB"]["path"] == str(gb2) and st["active"] == mid["xstage"]["state"]["active"]
    (change,) = st["store_changes"]
    assert (change["head"], change["genome"]) == ("dnase", "gB") and change["was"] != change["now"]
    assert change["scales"] == [[3.0] * 3, [3.5] * 3] and change["nonzero_mean"] == [[1.0] * 3, [1.4] * 3]
    assert st["updates"]["dnase"] > mid["xstage"]["state"]["updates"]["dnase"] and end["step"] == STEPS
    assert end["config"]["xheads"] == mid["config"]["xheads"]            # the same outputs
    assert end["xstage"]["state"]["stores"]["dnase"]["scales"] == mid["xstage"]["state"]["stores"]["dnase"]["scales"]


def test_a_further_genome_without_some_heads_stores_trains_those_heads_on_the_primary_only(genomes, tmp_path,
                                                                                            monkeypatch):
    """(14 Dec, astra's loading audit) gB has a splice store and no DNase store: its rows build no DNase targets
    (None in the batch, no zeros window), the run trains, the DNase head still trains on the primary's rows, and
    the splice head on both. The weights are those of the old zeros path (checked by running this test on both)."""
    root, parent, store, child = setup(genomes, tmp_path, monkeypatch)
    lab_h = splice_labels(tmp_path, genomes["hgt"], "lab_h")
    lab_b = splice_labels(tmp_path, genomes["gB"], "lab_b")
    args = [a if a != "splice:2" else f"splice:{lab_h}" for a in child] + [
        "--genome", "gB:0.5:0", "--xhead-only", "0", "--xhead-species", f"splice=gB:{lab_b}", "--stop-step", "10"]
    out = tmp_path / "mixed"
    res, _ = run(cli, monkeypatch, root, out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    x = pl.read_csv(out / "xheads.csv")
    assert x.filter(pl.col("head") == "dnase")["updates"].max() > 0
    assert x.filter(pl.col("head") == "splice")["updates"].max() > 0
    e = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    for k_, v_ in e["model"].items():
        if torch.is_floating_point(v_):
            assert torch.isfinite(v_).all(), k_
