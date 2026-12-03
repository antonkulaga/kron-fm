"""lift_check.py: a track on one assembly against the same track on another, through a chain file."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
from typer.testing import CliRunner

spec = importlib.util.spec_from_file_location(
    "lift_check", Path(__file__).parents[1] / "scripts" / "kron_dna" / "reads_t2t" / "lift_check.py")
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)

# target tA (4000 bases): [0, 1000) -> qX [500, 1500) forwards; a gap of 24 on the target; [1024, 2048) -> qY
# backwards, written as UCSC does: on qY's reverse strand from 100, qY being 3000 long.
CHAIN = """chain 1 tA 4000 + 0 1000 qX 5000 + 500 1500 1
1000

chain 1 tA 4000 + 1024 2048 qY 3000 - 100 1124 2
1024

"""


def test_blocks_map_forwards_and_backwards(tmp_path):
    (tmp_path / "c.chain").write_text(CHAIN)
    ch = lc.read_chain(tmp_path / "c.chain")
    lo = np.array([0, 990, 1000, 1024, 2047, 3000])
    ok, qc, qp = lc.lift(ch, "tA", lo, lo + 1, lo)
    assert ok.tolist() == [True, True, False, True, True, False]
    names = ch["__names__"]
    assert [names[i] for i in qc[ok]] == ["qX", "qX", "qY", "qY"]
    # reverse-strand coordinate 100 of a 3000-base sequence is forward base 2899; it runs down from there
    assert qp[ok].tolist() == [500, 1490, 2899, 2899 - 1023]
    ok, _, _ = lc.lift(ch, "tA", np.array([960]), np.array([1088]), np.array([1024]))
    assert not ok[0]                                           # a span that crosses a block's end does not count
    assert not lc.lift(ch, "nope", lo, lo + 1, lo)[0].any()


def test_layout_round_trip():
    c = pl.DataFrame(dict(chrom=["a", "a", "b"], start=[0, 600, 0], end=[512, 1112, 256], offset=[0, 512, 1024]))
    piece, pos = lc.cells_to_positions(c, np.array([0, 3, 4, 7, 8, 9]), 128)
    assert piece.tolist() == [0, 0, 1, 1, 2, 2] and pos.tolist() == [0, 384, 600, 984, 0, 128]
    got = lc.positions_to_cells(c, np.array(["a", "a", "a", "b", "z"]), np.array([130, 550, 700, 200, 5]), 128)
    assert got.tolist() == [1, -1, 4, 9, -1]                   # 550 lies in the gap of a; z is not in the layout


def write(path: Path, x: np.ndarray, ids: list[str], genome: str) -> Path:
    path.mkdir()
    x.astype(np.float16).tofile(path / "log1p.f16")
    (path / "binned.json").write_text(json.dumps(dict(ids=ids, genome=genome, bin=128, tracks=[{} for _ in ids])))
    return path


def test_the_same_track_agrees_and_another_does_not(tmp_path):
    """Target of 4000 cells: its first half maps forwards onto qX from cell 10, its second half backwards onto qY."""
    n, half = 4000, 2000
    L = half * 128
    (tmp_path / "c.chain").write_text(
        f"chain 1 tA {n * 128} + 0 {L} qX {L + 6400} + 1280 {1280 + L} 1\n{L}\n\n"
        f"chain 1 tA {n * 128} + {L} {2 * L} qY {L} - 0 {L} 2\n{L}\n\n")
    rng = np.random.default_rng(0)
    sig, noise = rng.random(n) * 4, rng.random(n) * 4
    a = write(tmp_path / "a", np.stack([sig, noise], 1), ["s", "x"], "t")
    qx = np.zeros(10 + half + 40)
    qx[10:10 + half] = sig[:half]
    qy = sig[half:][::-1]                                      # backwards: the last target cell is qY's first
    b = write(tmp_path / "b", np.stack([np.concatenate([qx, qy])], 1), ["s2"], "q")
    pl.DataFrame(dict(chrom=["tA"], start=[0], end=[n * 128], offset=[0])).write_parquet(tmp_path / "ta.parquet")
    pl.DataFrame(dict(chrom=["qX", "qY"], start=[0, 0], end=[len(qx) * 128, L],
                      offset=[0, len(qx) * 128])).write_parquet(tmp_path / "tb.parquet")
    args = [str(a), str(b), str(tmp_path / "c.chain"), str(tmp_path / "o.json"), "--contigs",
            str(tmp_path / "ta.parquet"), "--other-contigs", str(tmp_path / "tb.parquet")]
    res = CliRunner().invoke(lc.app, args + ["--pair", "s=s2", "--pair", "x=s2"])
    assert res.exit_code == 0, res.output
    got = json.loads((tmp_path / "o.json").read_text())
    assert got["mapped"] == n and got["sampled"] == n
    r = {p["channel"]: p["pearson"] for p in got["pairs"]}
    assert r["s"] > 0.999 and abs(r["x"]) < 0.1
    assert CliRunner().invoke(lc.app, args + ["--pair", "s=nope"]).exit_code != 0
