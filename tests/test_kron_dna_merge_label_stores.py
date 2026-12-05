"""merge_label_stores.py: several binary label stores of one genome become one store whose head predicts all their
channels; each channel keeps its bases, its strand partner and its class weight; stores that do not fit are refused."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import typer

from kron_dna import xheads as X

spec = importlib.util.spec_from_file_location(
    "merge_label_stores", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "merge_label_stores.py")
MG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MG)

N = 1000


def store(d: Path, stem: str, ids: list[str], dtype, seed: int, genome: str = "toy", n: int = N) -> Path:
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, 1 << len(ids), n).astype(dtype)
    lab.tofile(d / f"{stem}.u{8 * np.dtype(dtype).itemsize}")
    check = {i: dict(sites=int(((lab >> k) & 1).sum()), train_sites=int(((lab[:n // 2] >> k) & 1).sum()))
             for k, i in enumerate(ids)}
    rec = dict(genome=genome, total_bases=n, bits={i: k for k, i in enumerate(ids)}, definition=f"{stem} of {seed}",
               check=check, train_bases=n // 2)
    if stem == "labels":
        rec["dtype"] = np.dtype(dtype).name
    (d / f"{stem}.json").write_text(json.dumps(rec))
    return d


def names(prefix: str, k: int) -> list[str]:
    return [f"{prefix}{i}_{s}" for s in ("plus", "minus") for i in range(k)]


def test_merged_store_reads_as_its_parts(tmp_path):
    a = store(tmp_path / "structure", "labels", names("s", 7), np.uint16, 1)          # 14 channels
    b = store(tmp_path / "splice", "splice", ["donor_plus", "acceptor_plus", "donor_minus", "acceptor_minus"], np.uint8, 2)
    c = store(tmp_path / "frame", "labels", names("frame", 3), np.uint8, 3)           # 6 channels
    out = tmp_path / "all"
    MG.main(out, [a, b, c], step=300)                                                  # several passes
    m, parts = X.open_store(out), [X.open_store(p) for p in (a, b, c)]
    assert m.kind == "binary" and m.labels.dtype == np.uint32 and len(m.ids) == 24
    assert m.ids == [i for p in parts for i in p.ids] and m.genome == "toy" and m.train_bases == N // 2
    for flip in (False, True):
        whole = m.window(100, 700, 700, flip=flip)
        assert np.array_equal(whole, np.concatenate([p.window(100, 700, 700, flip=flip) for p in parts], 1))
    assert np.array_equal(m.positives, np.concatenate([p.positives for p in parts]))   # so the class weights too
    rec = json.loads((out / "labels.json").read_text())
    assert [x["channels"] for x in rec["merged_from"]] == [14, 4, 6] and rec["dtype"] == "uint32"
    small = tmp_path / "two"
    MG.main(small, [b, c], step=1 << 20)                                               # 10 channels fit 16 bits
    assert X.open_store(small).labels.dtype == np.uint16


def test_stores_that_do_not_fit_are_refused(tmp_path):
    a = store(tmp_path / "a", "labels", names("s", 2), np.uint8, 1)
    with pytest.raises(typer.BadParameter):
        MG.main(tmp_path / "o1", [a], step=300)                                        # one store is no merge
    with pytest.raises(typer.BadParameter):                                            # the same channel names twice
        MG.main(tmp_path / "o2", [a, store(tmp_path / "b", "labels", names("s", 2), np.uint8, 2)], step=300)
    with pytest.raises(typer.BadParameter):                                            # another genome
        MG.main(tmp_path / "o3", [a, store(tmp_path / "c", "labels", names("t", 2), np.uint8, 2, genome="other")], step=300)
    with pytest.raises(typer.BadParameter):                                            # another length
        MG.main(tmp_path / "o4", [a, store(tmp_path / "d", "labels", names("u", 2), np.uint8, 2, n=N + 1)], step=300)
