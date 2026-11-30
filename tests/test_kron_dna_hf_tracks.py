"""hf_tracks.py: a table cut into parts straight from the file, and put back whole."""
from __future__ import annotations

import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "hf_tracks", Path(__file__).parents[1] / "scripts" / "kron_dna" / "hf_tracks.py")
hf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf)


def test_parts_cut_from_a_table_go_back_to_the_same_table(tmp_path):
    cells, tracks = 25, 3
    table = np.random.default_rng(0).random((cells, tracks)).astype(np.float16)
    src = tmp_path / "store"
    src.mkdir()
    table.tofile(src / "target.f16")
    plan = hf.plan_parts("target", cells, tracks, part=10)
    assert [(p["first_cell"], p["cells"], p["bytes"]) for p in plan] == [(0, 10, 60), (10, 10, 60), (20, 5, 30)]
    sent = tmp_path / "sent"
    (sent / "target").mkdir(parents=True)
    for p in plan:                                                    # as push sends them: a slice of the file
        f = io.BufferedReader(hf.Slice(src / "target.f16", p["first_cell"] * tracks * 2,
                                       (p["first_cell"] + p["cells"]) * tracks * 2))
        assert f.seek(0, 2) == p["bytes"] and f.seek(0) == 0          # an uploader asks the size this way
        (sent / p["file"]).write_bytes(f.read())
    out = tmp_path / "back"
    out.mkdir()
    listing = dict(cells=cells, tracks=tracks, tables=dict(target=plan))
    hf.assemble(listing, sent, out)
    assert np.array_equal(np.fromfile(out / "target.f16", dtype=np.float16).reshape(cells, tracks), table)
    (sent / plan[1]["file"]).write_bytes(b"short")                    # a damaged part is refused
    with pytest.raises(ValueError, match="part-0001"):
        hf.assemble(listing, sent, tmp_path / "back")
    assert hf.tables_of(Path("methyl.json")) == ["fraction", "reads"] and hf.tables_of(Path("binned.json")) == ["target", "log1p"]


def test_a_stores_mask_and_sharing_rule_travel_with_it(tmp_path):
    assert hf.side_files(tmp_path) == []
    for n in ("multi_mask.u8", "share.json", "binned.json", "target.f16"):
        (tmp_path / n).write_bytes(b"x")
    assert [p.name for p in hf.side_files(tmp_path)] == ["multi_mask.u8", "share.json"]


def test_tables_and_masks_are_declared_large_files_once():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "hf_tracks_rules", Path(__file__).parents[1] / "scripts" / "kron_dna" / "hf_tracks.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    new = m.binary_rules("*.parquet filter=lfs diff=lfs merge=lfs -text\n*.f16 filter=lfs diff=lfs merge=lfs -text\n")
    assert new.count("*.f16") == 1 and new.count("*.u8 filter=lfs") == 1 and new.startswith("*.parquet")
    assert m.binary_rules(new) == new
    assert m.binary_rules("").splitlines() == [f"{b} filter=lfs diff=lfs merge=lfs -text" for b in m.BINARY]
