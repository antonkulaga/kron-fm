"""``scripts/kron_dna/runs/keep_step.py``: a step copy is made only of the checkpoint that holds that step."""
from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).parents[1] / "scripts/kron_dna/runs/keep_step.py"
_spec = importlib.util.spec_from_file_location("keep_step", SCRIPT)
K = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K)

try:                                        # the trainer's own writer, so the fakes are saved as the real ones are
    from kron_dna.cli import _save_atomic as save
except Exception:                           # an environment without the package: the same call it makes
    def save(obj: dict, path: Path) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)


def ckpt(step: int, fill: float = 0.0) -> dict:
    """A small checkpoint shaped like the trainer's: state dicts, a config, a step, a nested record."""
    model = OrderedDict(w=torch.full((64, 64), fill), b=torch.nn.Parameter(torch.zeros(3)).data)
    return {"model": model, "optimizer": {"state": {0: {"exp_avg": torch.ones(4)}}, "param_groups": [{"lr": 1e-3}]},
            "config": {"n_layers": 2, "name": "fake"}, "step": step, "hours": 1.5,
            "run_record": {"init_from": {"step": 7}, "args": ["--seed", "0"]}}


def run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), str(tmp_path), *args], capture_output=True, text=True)


def leftovers(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in tmp_path.iterdir() if p.name.endswith(".part"))


def test_inner_step_agrees_with_torch_and_imports_no_torch(tmp_path):
    save(ckpt(4321), tmp_path / "checkpoint.pt")
    assert K.inner_step(tmp_path / "checkpoint.pt") == 4321
    assert torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False)["step"] == 4321
    code = (f"import sys, importlib.util as u; s = u.spec_from_file_location('k', {str(SCRIPT)!r}); "
            "m = u.module_from_spec(s); s.loader.exec_module(m); "
            f"print(m.inner_step({str(tmp_path / 'checkpoint.pt')!r}), 'torch' in sys.modules, "
            "any(n.split('.')[0] in ('kron_dna', 'kron_core', 'numpy') for n in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.split() == ["4321", "False", "False"], out.stderr


def test_copies_when_the_step_equals_k(tmp_path):
    save(ckpt(5000, fill=0.25), tmp_path / "checkpoint.pt")
    out = run(tmp_path, "5000")
    assert out.returncode == 0
    assert out.stdout.startswith("kept checkpoint-step5000.pt (step 5000, ")
    kept = torch.load(tmp_path / "checkpoint-step5000.pt", map_location="cpu", weights_only=False)
    assert kept["step"] == 5000 and torch.equal(kept["model"]["w"], torch.full((64, 64), 0.25))
    assert (tmp_path / "checkpoint-step5000.pt").read_bytes() == (tmp_path / "checkpoint.pt").read_bytes()
    assert leftovers(tmp_path) == []


def test_not_yet_below_and_missed_past(tmp_path):
    save(ckpt(5000), tmp_path / "checkpoint.pt")
    out = run(tmp_path, "4000", "5000", "6000")
    assert out.returncode == 0
    assert out.stdout.splitlines() == [
        "missed: checkpoint.pt holds step 5000 > 4000",
        f"kept checkpoint-step5000.pt (step 5000, {(tmp_path / 'checkpoint.pt').stat().st_size} bytes)",
        "not yet: checkpoint.pt holds step 5000 < 6000"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint-step5000.pt", "checkpoint.pt"]


def test_never_overwrites(tmp_path):
    save(ckpt(5000), tmp_path / "checkpoint.pt")
    (tmp_path / "checkpoint-step5000.pt").write_bytes(b"an earlier copy")
    assert K.keep_steps(tmp_path, [5000]) == ["exists: checkpoint-step5000.pt"]
    assert (tmp_path / "checkpoint-step5000.pt").read_bytes() == b"an earlier copy"


def test_a_copy_that_appears_during_the_copy_is_not_replaced(tmp_path, monkeypatch):
    save(ckpt(5000), tmp_path / "checkpoint.pt")
    real = shutil.copyfileobj

    def copy_then_rival(src, dst, *a):
        real(src, dst, *a)
        (tmp_path / "checkpoint-step5000.pt").write_bytes(b"another keeper's copy")

    monkeypatch.setattr(K.shutil, "copyfileobj", copy_then_rival)
    assert K.keep_steps(tmp_path, [5000]) == ["exists: checkpoint-step5000.pt"]
    assert (tmp_path / "checkpoint-step5000.pt").read_bytes() == b"another keeper's copy"
    assert leftovers(tmp_path) == []


def test_ema_is_judged_by_its_own_step(tmp_path):
    save(ckpt(5000), tmp_path / "checkpoint.pt")
    save(ckpt(6000, fill=0.5), tmp_path / "checkpoint-ema.pt")
    assert run(tmp_path, "5000").stdout.splitlines()[0].startswith("kept checkpoint-step5000.pt")
    assert not (tmp_path / "checkpoint-ema-step5000.pt").exists()       # no --ema, no EMA copy
    lines = run(tmp_path, "5000", "6000", "--ema").stdout.splitlines()
    assert lines[:3] == ["exists: checkpoint-step5000.pt", "not yet: checkpoint.pt holds step 5000 < 6000",
                         "missed: checkpoint-ema.pt holds step 6000 > 5000"]
    assert lines[3].startswith("kept checkpoint-ema-step6000.pt (step 6000, ")
    assert not (tmp_path / "checkpoint-ema-step5000.pt").exists() and not (tmp_path / "checkpoint-step6000.pt").exists()
    assert K.inner_step(tmp_path / "checkpoint-ema-step6000.pt") == 6000


def test_missing_and_half_written_files_exit_zero(tmp_path):
    out = run(tmp_path, "5000", "--ema")
    assert out.returncode == 0 and out.stderr == ""
    assert [ln.split(" (")[0] for ln in out.stdout.splitlines()] == ["no step: checkpoint.pt",
                                                                     "no step: checkpoint-ema.pt"]
    save(ckpt(5000), tmp_path / "whole.pt")
    whole = (tmp_path / "whole.pt").read_bytes()
    (tmp_path / "whole.pt").unlink()
    for cut in (0, 10, len(whole) // 2, len(whole) - 7):
        (tmp_path / "checkpoint.pt").write_bytes(whole[:cut])
        out = run(tmp_path, "5000")
        assert out.returncode == 0 and out.stderr == "", (cut, out.stderr)
        assert out.stdout.startswith("no step: checkpoint.pt ("), (cut, out.stdout)
    (tmp_path / "checkpoint.pt").write_bytes(b"\x00" * 4096)                   # not a checkpoint at all
    assert run(tmp_path, "5000").stdout.startswith("no step: checkpoint.pt (")
    torch.save({"model": {}, "note": "no step key"}, tmp_path / "checkpoint.pt")
    assert run(tmp_path, "5000").stdout.startswith("no step: checkpoint.pt (ValueError: no integer step key")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint.pt"]
    bad = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path), "five"], capture_output=True, text=True)
    assert bad.returncode == 0 and bad.stdout.startswith("nothing done:")
    gone = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "no-such-run"), "5000"],
                          capture_output=True, text=True)
    assert gone.returncode == 0 and gone.stdout.startswith("no step: checkpoint.pt (")


def test_a_source_replaced_during_the_copy_cannot_give_a_wrong_step_copy(tmp_path, monkeypatch):
    """The trainer renames a later checkpoint over the name after the keeper opened and judged the file."""
    save(ckpt(5000, fill=0.25), tmp_path / "checkpoint.pt")
    real, calls = K.inner_step, []

    def step_then_trainer_saves(source):
        step = real(source)
        if not calls:                               # right after the judgement, before the first byte is copied
            save(ckpt(5500, fill=0.75), tmp_path / "checkpoint.pt")
        calls.append(source)
        return step

    monkeypatch.setattr(K, "inner_step", step_then_trainer_saves)
    lines = K.keep_steps(tmp_path, [5000])
    assert lines[0].startswith("kept checkpoint-step5000.pt (step 5000, ")
    assert real(tmp_path / "checkpoint.pt") == 5500                     # the name now holds the later step
    kept = torch.load(tmp_path / "checkpoint-step5000.pt", map_location="cpu", weights_only=False)
    assert kept["step"] == 5000 and torch.equal(kept["model"]["w"], torch.full((64, 64), 0.25))
    assert len(calls) == 2 and Path(calls[1]).name.endswith(".part")    # the copy itself was read back


def test_a_copy_that_does_not_hold_step_k_is_refused(tmp_path, monkeypatch):
    """The verification: bytes of another step reaching the ``.part`` file never get the step-K name."""
    save(ckpt(5000), tmp_path / "checkpoint.pt")
    (tmp_path / "later").mkdir()            # the same file name: torch names the zip's entries after it
    save(ckpt(5500), tmp_path / "later" / "checkpoint.pt")
    later = (tmp_path / "later" / "checkpoint.pt").read_bytes()
    shutil.rmtree(tmp_path / "later")
    size = (tmp_path / "checkpoint.pt").stat().st_size
    assert len(later) == size
    monkeypatch.setattr(K.shutil, "copyfileobj", lambda src, dst, *a: dst.write(later))
    assert K.keep_steps(tmp_path, [5000]) == [
        "failed: checkpoint-step5000.pt (ValueError: the copy holds step 5500, not 5000)"]
    monkeypatch.setattr(K.shutil, "copyfileobj", lambda src, dst, *a: dst.write(later[: size // 2]))
    assert K.keep_steps(tmp_path, [5000])[0].startswith("failed: checkpoint-step5000.pt (ValueError: copied ")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint.pt"]
    assert K.main([str(tmp_path), "5000"]) == 0                         # and the command line still exits 0


def test_stale_part_files_are_cleared_and_fresh_ones_left(tmp_path):
    import os
    save(ckpt(5000), tmp_path / "checkpoint.pt")
    old, fresh = tmp_path / "checkpoint-step5000.pt.111.part", tmp_path / "checkpoint-step5000.pt.222.part"
    old.write_bytes(b"x")
    fresh.write_bytes(b"y")
    os.utime(old, (0, 0))
    assert K.keep_steps(tmp_path, [5000])[0].startswith("kept ")
    assert not old.exists() and fresh.exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="no bash")
def test_the_documented_loop_says_each_outcome_once(tmp_path):
    """The snippet in the module's text, run three rounds without its sleep: kept and missed once, nothing else."""
    text = K.__doc__
    snippet = text[text.index("    ( declare -A said"):text.index("    KEEP=$!")]
    assert "sleep 120" in snippet and "sleep 180" not in snippet
    snippet = snippet.replace("while sleep 120; do", "for round in 1 2 3; do", 1).rstrip().removesuffix("&")
    snippet = re.sub(r"\$\(seq [0-9 ]+\)", "4000 5000 6000", snippet)
    save(ckpt(5000), tmp_path / "checkpoint.pt")
    save(ckpt(5000), tmp_path / "checkpoint-ema.pt")
    out = subprocess.run(["bash", "-c", snippet], capture_output=True, text=True,
                         env={"P": sys.executable, "W": str(SCRIPT.parents[3]), "OUT": str(tmp_path),
                              "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr
    assert [ln.split(" (")[0] for ln in out.stdout.splitlines()] == [
        "missed: checkpoint.pt holds step 5000 > 4000", "kept checkpoint-step5000.pt",
        "missed: checkpoint-ema.pt holds step 5000 > 4000", "kept checkpoint-ema-step5000.pt"]
