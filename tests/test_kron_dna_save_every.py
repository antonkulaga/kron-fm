"""genome-train --save-every: the resumable checkpoint also between evaluations.

Off (the default) nothing changes. On, checkpoint.pt (and --weight-ema's file) is written every N steps that are not
evaluation steps, with the keys of an evaluation's save, without an evaluation, a metrics row or a change to the
training. A run resumed from such a save is where a run resumed from an evaluation's save at that step is (a resumed
run draws from streams keyed by its start step, so neither replays an uninterrupted run: audit TR04). The option is
not part of what a resume compares, so a running run takes it at its next start."""
from __future__ import annotations

import copy

import pytest
import torch

import test_kron_dna_multigenome as MGT
from test_kron_dna_audit_20261118 import toy  # noqa: F401  (the fixture)

PLAIN: list[str] = []
FULL = ["--jepa-weight", "0.2", "--jepa-ema", "0.996", "--weight-ema", "0.5"]   # a teacher and averaged weights


@pytest.fixture
def saves(monkeypatch):
    """Every file genome-train saves, in order: (file name, a copy of what went in)."""
    from kron_dna import cli
    seen, real = [], cli._save_atomic

    def record(obj, path):
        seen.append((path.name, copy.deepcopy(obj)))
        real(obj, path)
    monkeypatch.setattr(cli, "_save_atomic", record)
    return seen


def steps_of(seen, name="checkpoint.pt"):
    return [o["step"] for n, o in seen if n == name]


def same(a, b) -> bool:
    """Two saved values, tensor for tensor."""
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b or (a != a and b != b)


def evals(events) -> int:
    return sum(1 for e in events if e[0] == "forward" and not e[1])


def rows(run_dir):
    return MGT.metric_rows(run_dir / "metrics.csv")


def files(run_dir):
    return sorted(p.name for p in run_dir.iterdir())


@pytest.mark.parametrize("more", [PLAIN, FULL], ids=["plain", "teacher-and-ema"])
def test_off_is_the_run_without_the_option(toy, saves, more):  # noqa: F811
    run = ["--steps", "8", "--eval-every", "4", *more]
    res_a, ev_a = toy["invoke"]("a", run)
    n_a = len(saves)
    res_b, ev_b = toy["invoke"]("b", [*run, "--save-every", "0"])
    a, b = saves[:n_a], saves[n_a:]
    assert steps_of(a) == steps_of(b) == [4, 8] and [n for n, _ in a] == [n for n, _ in b]
    for (_, x), (_, y) in zip(a, b):
        assert list(x) == list(y)
        assert all(same(x[k], y[k]) for k in x if k not in ("hours", "run_record"))
    assert ev_a == ev_b                                         # every read and forward pass, in order
    assert rows(toy["tmp"] / "a") == rows(toy["tmp"] / "b") and files(toy["tmp"] / "a") == files(toy["tmp"] / "b")
    assert "between evaluations" not in res_a.output + res_b.output
    assert toy["state"]("b")["run_record"]["options"]["save_every"] == 0


@pytest.mark.parametrize("more", [PLAIN, FULL], ids=["plain", "teacher-and-ema"])
def test_on_saves_between_evaluations_and_changes_nothing_else(toy, saves, more):  # noqa: F811
    run = ["--steps", "12", "--eval-every", "4", *more]
    _, ev_off = toy["invoke"]("off", run)
    off = list(saves)
    saves.clear()
    res, ev_on = toy["invoke"]("on", [*run, "--save-every", "3"])      # 3 does not divide 4; 12 is an evaluation
    assert steps_of(off) == [4, 8, 12]
    assert steps_of(saves) == [3, 4, 6, 8, 9, 12]
    by_step = {o["step"]: o for n, o in saves if n == "checkpoint.pt"}
    assert all(list(by_step[s]) == list(by_step[4]) for s in by_step)      # the keys of an evaluation's save
    assert {"model", "optimizer", "config", "step", "hours", "run_record"} <= set(by_step[3])
    if more:
        assert "jepa_target" in by_step[3]
        ema = {o["step"]: o for n, o in saves if n == "checkpoint-ema.pt"}
        assert sorted(ema) == [3, 4, 6, 8, 9, 12] and all(list(ema[s]) == list(ema[4]) for s in ema)
        ema_off = {o["step"]: o for n, o in off if n == "checkpoint-ema.pt"}
        assert all(same(ema[s]["model"], ema_off[s]["model"]) for s in ema_off)
    # nothing else moved: the same reads and forward passes (so no evaluation ran at 3, 6, 9), the same rows, the
    # same files, and at every evaluation the weights, optimizer and teacher of the run without the option
    assert ev_on == ev_off and evals(ev_on) == evals(ev_off)
    assert rows(toy["tmp"] / "on") == rows(toy["tmp"] / "off") and [r[0] for r in rows(toy["tmp"] / "on")][1:] == ["4", "8", "12"]
    assert files(toy["tmp"] / "on") == files(toy["tmp"] / "off")
    off_by = {o["step"]: o for n, o in off if n == "checkpoint.pt"}
    for s in (4, 8, 12):
        assert all(same(by_step[s][k], off_by[s][k]) for k in off_by[s] if k not in ("hours", "run_record"))
    assert any(not same(by_step[3]["model"], by_step[s]["model"]) for s in (4, 6))     # each save is its own step's
    for s in (3, 6, 9):
        assert f"step {s}: checkpoint saved between evaluations (--save-every 3)" in MGT.flat(res.output)
    assert "step 12: checkpoint saved between" not in MGT.flat(res.output)
    assert toy["state"]("on")["step"] == 12 and toy["state"]("on")["run_record"]["options"]["save_every"] == 3


@pytest.mark.parametrize("more", [PLAIN, FULL], ids=["plain", "teacher-and-ema"])
def test_a_run_stopped_after_such_a_save_resumes_as_from_an_evaluation_save(toy, saves, more):  # noqa: F811
    """The run dies after its save at step 3 (between the evaluations at 0 and 4). What it left is tensor for tensor
    what a run that evaluated and stopped at step 3 leaves, and both, resumed with one command, reach the same
    weights, optimizer state, teacher and averaged weights at step 8."""
    toy["invoke"]("whole", ["--steps", "8", "--eval-every", "4", "--save-every", "3", *more])
    whole_end = toy["state"]("whole")
    left = {n: o for n, o in saves if o["step"] == 3}                       # the files as they were after step 3
    assert set(left) == ({"checkpoint.pt", "checkpoint-ema.pt"} if more else {"checkpoint.pt"})
    crashed = toy["tmp"] / "crashed"
    crashed.mkdir()
    for n, o in left.items():
        torch.save(o, crashed / n)
    toy["invoke"]("evaluated", ["--steps", "8", "--eval-every", "3", "--stop-step", "3", *more])
    at_eval = toy["state"]("evaluated")
    assert at_eval["step"] == 3 and list(at_eval) == list(left["checkpoint.pt"])
    assert all(same(at_eval[k], left["checkpoint.pt"][k]) for k in at_eval if k not in ("hours", "run_record"))
    if more:
        ema_eval = torch.load(toy["tmp"] / "evaluated" / "checkpoint-ema.pt", map_location="cpu", weights_only=False)
        assert same(ema_eval["model"], left["checkpoint-ema.pt"]["model"])
    go_on = ["--steps", "8", "--eval-every", "4", "--save-every", "3", *more]
    res_c, ev_c = toy["invoke"]("crashed", go_on)
    res_e, ev_e = toy["invoke"]("evaluated", go_on)
    assert "resumed at step 3" in res_c.output and "resumed at step 3" in res_e.output
    assert ev_c == ev_e and len(ev_c) > 0                       # the same windows read, the same forward passes
    end_c, end_e = toy["state"]("crashed"), toy["state"]("evaluated")
    assert end_c["step"] == end_e["step"] == 8
    assert all(same(end_c[k], end_e[k]) for k in end_c if k not in ("hours", "run_record"))
    assert any(not torch.equal(end_c["model"][k], left["checkpoint.pt"]["model"][k]) for k in end_c["model"])
    # neither replays the uninterrupted run: any resume draws from streams keyed by its start step (audit TR04)
    assert whole_end["step"] == 8 and not same(end_c["model"], whole_end["model"])
    if more:
        ema_c = torch.load(crashed / "checkpoint-ema.pt", map_location="cpu", weights_only=False)
        ema_e = torch.load(toy["tmp"] / "evaluated" / "checkpoint-ema.pt", map_location="cpu", weights_only=False)
        assert ema_c["step"] == 8 and same(ema_c["model"], ema_e["model"])


def test_an_existing_run_resumes_with_the_option_added_changed_and_dropped(toy, saves):  # noqa: F811
    toy["invoke"]("old", ["--steps", "12", "--stop-step", "4", "--eval-every", "4"])
    path = toy["tmp"] / "old" / "checkpoint.pt"
    state = toy["state"]("old")
    del state["run_record"]["options"]["save_every"]            # as older code wrote it: a record without the option
    torch.save(state, path)
    saves.clear()
    res, _ = toy["invoke"]("old", ["--steps", "12", "--stop-step", "8", "--eval-every", "4", "--save-every", "3"])
    assert "resumed at step 4" in res.output and "refusing" not in res.output
    assert steps_of(saves) == [6, 8] and toy["state"]("old")["run_record"]["options"]["save_every"] == 3
    saves.clear()
    res, _ = toy["invoke"]("old", ["--steps", "12", "--stop-step", "10", "--eval-every", "4", "--save-every", "1"])
    assert "resumed at step 8" in res.output and steps_of(saves) == [9, 10]
    saves.clear()
    res, _ = toy["invoke"]("old", ["--steps", "12", "--eval-every", "4"])
    assert "resumed at step 10" in res.output and steps_of(saves) == [12]


def test_a_negative_interval_is_refused(toy):  # noqa: F811
    res, _ = toy["invoke"]("neg", ["--steps", "4", "--eval-every", "2", "--save-every", "-1"], expect_ok=False)
    assert res.exit_code != 0 and "--save-every is a number of steps" in MGT.flat(res.output)
    assert not (toy["tmp"] / "neg" / "checkpoint.pt").exists()
