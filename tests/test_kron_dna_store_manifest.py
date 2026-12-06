"""store_manifest.py: one line per store with its record's checksums, relative paths, a checksum of the manifest
that moves when any store's record moves, and a refusal of an empty or doubled list."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import typer

spec = importlib.util.spec_from_file_location(
    "store_manifest", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "store_manifest.py")
SM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SM)


def store(d: Path, ids: list[str], seed: int) -> Path:
    d.mkdir(parents=True)
    lab = np.random.default_rng(seed).integers(0, 1 << len(ids), 500).astype(np.uint8)
    lab.tofile(d / "labels.u8")
    (d / "labels.json").write_text(json.dumps(dict(
        genome="toy", total_bases=500, dtype="uint8", bits={i: k for k, i in enumerate(ids)}, definition="made up",
        check={i: dict(sites=int(((lab >> k) & 1).sum())) for k, i in enumerate(ids)}, labels_sha256=f"data{seed}")))
    return d


def test_manifest_lists_stores_and_follows_their_records(tmp_path):
    root = tmp_path / "tracks"
    a = store(root / "toy" / "a", ["x_plus", "x_minus"], 1)
    b = store(root / "toy" / "b", ["y_plus", "y_minus", "z_plus", "z_minus"], 2)
    listed = tmp_path / "list.txt"
    listed.write_text(f"# the second store\n\n{b}\n")
    out = tmp_path / "m.tsv"
    SM.main(out, [a], list_file=listed, root=root)
    lines = [l.split("\t") for l in out.read_text().splitlines()]
    assert lines[0] == SM.COLUMNS and [l[0] for l in lines[1:]] == ["toy/a", "toy/b"]
    assert [l[1:4] for l in lines[1:]] == [["binary", "toy", "2"], ["binary", "toy", "4"]]
    assert [l[5] for l in lines[1:]] == ["data1", "data2"] and all(len(l[4]) == 64 for l in lines[1:])
    first = (tmp_path / "m.tsv.sha256").read_text().strip()
    rec = json.loads((b / "labels.json").read_text())
    rec["definition"] = "changed"
    (b / "labels.json").write_text(json.dumps(rec))
    SM.main(out, [a, b], list_file=None, root=root)
    assert (tmp_path / "m.tsv.sha256").read_text().strip() != first
    for bad in ([], [a, a]):
        with pytest.raises(typer.BadParameter):
            SM.main(out, bad, list_file=None, root=root)


def test_a_path_that_is_no_store_is_listed_by_names_and_sizes(tmp_path):
    root = tmp_path / "tracks"
    a = store(root / "toy" / "a", ["x_plus", "x_minus"], 1)
    sp = root / "toy" / "split-v1"
    sp.mkdir()
    np.zeros(500, np.uint8).tofile(sp / "split.u8")
    out = tmp_path / "m.tsv"
    SM.main(out, [a, sp / "split.u8"], list_file=None, root=root)
    rows = [l.split("\t") for l in out.read_text().splitlines()][1:]
    assert [r[0] for r in rows] == ["toy/a", "toy/split-v1/split.u8"] and rows[1][1].startswith("files")
    first = rows[1][4]
    np.zeros(501, np.uint8).tofile(sp / "split.u8")                  # another length: another line
    SM.main(out, [a, sp / "split.u8"], list_file=None, root=root)
    assert [l.split("\t") for l in out.read_text().splitlines()][2][4] != first
    with pytest.raises(typer.BadParameter):
        SM.main(out, [root / "toy" / "nothing"], list_file=None, root=root)
