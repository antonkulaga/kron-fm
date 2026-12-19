"""Cross-revision smoke test with the project's CPU stand-in and generated tiny stores.

Use the last main revision before skipping entirely inactive heads. On an
archive checkout, KRON_DNA_LOADER_BASE_CLI can supply the identical file.
"""
import hashlib
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from kron_dna import cli
from test_kron_dna_multigenome import genomes, run  # noqa: F401 (fixture)
from test_kron_dna_xheads_cli import setup as make_parent, splice_labels


BASE = "c34f3e564252a0b5e293f4b6a5cd3276fd8f05a6"
ORIGINAL_SHA = "bbd1262bef331c96b7f3f0f5088754e703c9a363a8414d63b5af4566dcc6ac30"


def original_cli(monkeypatch):
    override = os.environ.get("KRON_DNA_LOADER_BASE_CLI")
    ref = f"{BASE}:src/kron_dna/cli.py"
    if override:
        code = Path(override).read_bytes()
    else:
        try:
            code = subprocess.check_output(
                ["git", "show", ref], cwd=Path(__file__).resolve().parents[1], stderr=subprocess.PIPE
            )
        except (OSError, subprocess.CalledProcessError):
            pytest.skip(f"Supply KRON_DNA_LOADER_BASE_CLI from {ref} to run without the base commit")
    if hashlib.sha256(code).hexdigest() != ORIGINAL_SHA:
        raise ValueError(f"Original CLI content must match {ref}")
    prior = types.ModuleType("kron_dna._prior_cli")
    prior.__file__ = ref
    prior.__package__ = "kron_dna"
    monkeypatch.setitem(sys.modules, prior.__name__, prior)
    exec(compile(code, ref, "exec"), prior.__dict__)
    return prior


@pytest.mark.parametrize("batch", [1, 3])
def test_scores_and_state_match_original(genomes, monkeypatch, tmp_path, batch):
    prior = original_cli(monkeypatch)
    root, _, _, child = make_parent(genomes, tmp_path, monkeypatch)
    primary = splice_labels(tmp_path, genomes["hgt"], "lab_h")
    secondary = splice_labels(tmp_path, genomes["gB"], "lab_b")
    n = (genomes["gB"] / "bases.u8").stat().st_size
    split = np.ones(n, dtype=np.uint8)
    split[:n // 6] = 4
    split[-1500:] = 4  # b3, the held-out contig in the gB fixture
    split.tofile(tmp_path / "split.u8")
    args = [v if v != "splice:2" else f"splice:{primary}" for v in child]
    # The secondary genome supplies splice only. DNase is absent there.
    args.extend(["--genome", "gB:0.45:0", "--xhead-only", "0", "--xhead-species", f"splice=gB:{secondary}",
                 "--xhead-genome-split", f"gB={tmp_path / 'split.u8'}", "--batch-size", str(batch)])
    from kron_dna import xheads as XH

    empty_calls = []
    real_empty = XH.TrackStore.empty

    def counted_empty(store, width):
        empty_calls.append(width)
        return real_empty(store, width)

    monkeypatch.setattr(XH.TrackStore, "empty", counted_empty)
    counts = []
    results = []
    for mod, tag in [(prior, "before"), (cli, "after")]:
        out = tmp_path / tag
        empty_calls.clear()
        result, _ = run(mod, monkeypatch, root, out, args)
        assert result.exit_code == 0, result.output[-500:] + repr(result.exception)
        counts.append(len(empty_calls))
        state = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
        updates = state["xstage"]["state"]["updates"]
        assert updates["splice"] > 0 and updates["dnase"] > 0
        results.append((state["model"], state["optimizer"], updates,
                        (out / "xheads.csv").read_bytes(), (out / "xheads_genomes.csv").read_bytes()))
    compare_values(*results)
    print(f"batch={batch} TrackStore.empty calls before and after {counts}")
    # Reads also call empty(), so compare total calls on identical draws.
    if batch == 1:
        assert counts[1] < counts[0]
    else:
        assert counts[1] <= counts[0]


def compare_values(a, b):
    assert type(a) is type(b)
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare_values(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        for left, right in zip(a, b, strict=True):
            compare_values(left, right)
    else:
        assert a == b
