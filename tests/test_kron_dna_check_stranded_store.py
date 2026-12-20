"""check_stranded_store.py: a position's store cell across the genome's placed stretches, and a cell's flags."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "check_stranded_store", Path(__file__).parents[1] / "scripts" / "kron_dna" / "check_stranded_store.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def test_a_position_falls_in_the_cell_of_its_placed_stretch_or_in_none():
    start, end, offset = np.array([10, 100]), np.array([30, 140]), np.array([0, 20])      # a gap from 30 to 100
    got = check.cell_of(start, end, offset, np.array([5, 10, 17, 18, 29, 30, 99, 100, 139, 140]), 8)
    assert got.tolist() == [-1, 0, 0, 1, 2, -1, -1, 2, 7, -1]         # base 100 is global 20, cell 2, as base 29 is


def test_a_cell_carries_every_flag_of_its_bases_and_the_last_cell_may_be_short():
    labels = np.zeros(10, np.uint8)
    labels[[1, 3]], labels[9] = (1, 4), 2
    flags = check.cell_flags(labels, 3, 4, step=2)
    assert flags.tolist() == [5, 0, 2]
    assert check.bit(flags, 2).tolist() == [True, False, False]


def test_rank_agreement_ignores_a_monotone_transform():
    a = np.array([1.0, 5.0, 2.0, 9.0])
    assert abs(check.rank_r(a, a ** 0.75) - 1) < 1e-12 and check.rank_r(a, -a) < -0.99


def _store(path, ids, files, log1p, target=None, nan=None, assays=None, scales=None, nz=None):
    """A binned store of ``len(ids)`` channels over ``log1p.shape[0]`` cells of 4 bases."""
    import json

    path.mkdir()
    cells, t = log1p.shape
    log1p.astype(np.float16).tofile(path / "log1p.f16")
    (log1p if target is None else target).astype(np.float16).tofile(path / "target.f16")
    (path / "binned.json").write_text(json.dumps(dict(
        ids=ids, bin=4, cells=cells, scales=scales or [1.0] * t, nonzero_mean=nz or [1.0] * t,
        assays=assays or ["RNA-seq"] * t,
        tracks=[dict(id=i, file="+".join(f), **({"files": f} if len(f) > 1 else {}), nan_share=(nan or [0.5] * t)[k])
                for k, (i, f) in enumerate(zip(ids, files))])))


def test_a_rebuilt_store_is_read_against_the_one_it_replaces(tmp_path):
    """Found after a handover, 20 Dec 2026: one experiment's two strand files exchanged, and another on a processing
    run with almost no signal. Both show when each changed channel is read against the store being replaced; the
    genes then say which of two exchanged stores is right. An unchanged channel is not looked at."""
    import json

    rng = np.random.default_rng(0)
    cells = 400
    sig = rng.random((cells, 6)).astype(np.float32)                      # six independent channels
    ids = ["A_P", "A_M", "B_P", "B_M", "C_P", "C_M"]
    _store(tmp_path / "old", ids, [["a1"], ["a2"], ["b1"], ["b2"], ["c1"], ["c2"]], sig, nan=[0.5] * 6)
    new = sig.copy()
    new[:, [0, 1]] = sig[:, [1, 0]]                                       # A: the two files exchanged
    new[:, 2] = sig[:, 2] + 0.05 * rng.random(cells)                      # B_P: a mean with a second file, near the old
    new[:, 4] = sig[:, 4] * (rng.random(cells) < 0.05)                    # C_P: another run, almost empty
    # splice sites: plus-strand sites in the first 100 cells, minus-strand in the next 100; the target follows them
    tgt = np.zeros((cells, 6), dtype=np.float32)
    for k, i in enumerate(ids):
        own = slice(0, 100) if i.endswith("_P") else slice(100, 200)
        tgt[own, k] = 5.0
        tgt[:, k] += 0.1
    tgt[:, [0, 1]] = tgt[:, [1, 0]]                                       # and A's channels carry each other's genes
    _store(tmp_path / "new", ids, [["a2"], ["a1"], ["b1", "b9"], ["b2"], ["c7"], ["c2"]], new, target=tgt,
           nan=[0.5, 0.5, 0.45, 0.5, 0.99, 0.5], nz=[1.0, 1.0, 0.8, 1.0, 1.0, 1.0])
    sp = tmp_path / "splice"
    sp.mkdir()
    lab = np.zeros(cells * 4, dtype=np.uint8)
    lab[0:400:4], lab[400:800:4] = 1, 4                                   # donor plus, donor minus
    lab.tofile(sp / "splice.u8")
    (sp / "splice.json").write_text(json.dumps(dict(bits=dict(donor_plus=0, acceptor_plus=1, donor_minus=2, acceptor_minus=3))))
    rows = check.replaced_rows(tmp_path / "new", tmp_path / "old", start=0, bases=cells * 4, splice=sp)
    by = {r["id"]: r for r in rows}
    assert [r["id"] for r in rows if r["changed"]] == ["A_P", "A_M", "B_P", "C_P"]
    assert by["A_P"]["other"] > 0.99 > 0.2 > abs(by["A_P"]["own"])
    assert by["B_P"]["own"] > 0.99 and abs(by["B_P"]["covered"] - 1.1) < 1e-9 and by["B_P"]["constants_kept"] is False
    assert abs(by["C_P"]["covered"] - 0.02) < 1e-9 and by["A_P"]["constants_kept"] is True
    assert by["B_M"]["changed"] is False and "own" not in by["B_M"]       # unchanged: only its strand is read
    assert by["A_P"]["strand_ratio"] < 0.05 and by["B_M"]["strand_ratio"] > 40
    bad = {r["id"]: r["why"] for r in check.flagged(rows)}
    assert set(bad) == {"A_P", "A_M", "C_P"}
    assert any("other strand of the store" in w for w in bad["A_P"]) and any("splice sites" in w for w in bad["A_P"])
    assert bad["C_P"] == ["covers 0.020 of the bases its old files did"]
    # without the genes the exchange is still seen, from the old store alone
    assert {r["id"] for r in check.flagged(check.replaced_rows(tmp_path / "new", tmp_path / "old", 0, cells * 4))} == {"A_P", "A_M", "C_P"}
    # the command exits 1 on a flag and writes the rows
    from typer.testing import CliRunner
    res = CliRunner().invoke(check.app, ["replaces", str(tmp_path / "new"), str(tmp_path / "old"), str(tmp_path / "o.json"),
                                         "--start", "0", "--bases", str(cells * 4), "--splice", str(sp)])
    assert res.exit_code == 1 and "flagged: 3" in res.output
    assert len(json.loads((tmp_path / "o.json").read_text())["flagged"]) == 3
    res = CliRunner().invoke(check.app, ["replaces", str(tmp_path / "old"), str(tmp_path / "old"), str(tmp_path / "p.json"),
                                         "--start", "0", "--bases", str(cells * 4)])
    assert res.exit_code == 0 and "flagged: 0" in res.output
