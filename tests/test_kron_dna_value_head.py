"""A value store (reporter activity of tested elements): how elements become cells, the window a run reads, the
Huber loss on the known cells of a signed number, its split over cards, and the masked score."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from kron_dna import xheads as X

spec = importlib.util.spec_from_file_location(
    "prep_reporter_store", Path(__file__).parents[1] / "scripts" / "kron_dna" / "prep_reporter_store.py")
PR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PR)


def test_an_element_takes_the_cells_whose_middle_it_covers():
    # one chromosome placed at global offset 1000, from its base 100 to 2000
    lay = (np.array([100]), np.array([2000]), np.array([1000]))
    assert PR.cells_of(100, 300, lay, 32).tolist() == list(range(31, 37))      # global 1000..1200: middles 1008..1168
    assert PR.cells_of(116, 117, lay, 32).tolist() == []                       # global 1016: no middle (1008, 1040)
    assert PR.cells_of(108, 109, lay, 32).tolist() == [31]                     # exactly the middle of cell 31
    assert PR.cells_of(1990, 2400, lay, 32).tolist() == [90]                   # cut at the stretch's end (2900)
    assert PR.cells_of(50, 90, lay, 32).tolist() == [] and PR.cells_of(2000, 2100, lay, 32).tolist() == []


def test_fill_averages_overlaps_per_cell_line_and_leaves_the_rest_unknown():
    layout = {"c1": (np.array([0]), np.array([640]), np.array([0])), "c2": (np.array([0]), np.array([320]), np.array([640]))}
    rows = [("K", "c1", 0, 64, 2.0), ("K", "c1", 32, 96, -4.0), ("H", "c1", 0, 64, 1.0), ("K", "c2", 0, 32, 3.0),
            ("K", "cX", 0, 64, 9.0), ("H", "c2", 400, 500, 9.0)]
    v, counts = PR.fill(rows, ["H", "K"], layout, 30, 32)
    assert v.shape == (30, 2) and v[:3, 1].tolist() == [2.0, -1.0, -4.0] and np.isnan(v[3:20, 1]).all()
    assert v[:2, 0].tolist() == [1.0, 1.0] and np.isnan(v[2:, 0]).all()
    assert v[20, 1] == 3.0 and np.isnan(v[21:, 1]).all()                        # c2 starts at cell 640 / 32
    assert counts["placed"] == {"H": 1, "K": 3} and counts["missed"] == {"H": 1, "K": 1}
    assert counts["overlapped"] == {"H": 0, "K": 1}


def test_the_store_is_written_without_the_chromosomes_left_out(tmp_path, monkeypatch):
    import kron_core.paths
    g = tmp_path / "genome" / "toy"
    g.mkdir(parents=True)
    pl.DataFrame({"chrom": ["c1", "c3"], "start": [0, 0], "end": [640, 640], "offset": [0, 640]}).write_parquet(g / "contigs.parquet")
    monkeypatch.setattr(kron_core.paths, "interim_dir", lambda *parts: tmp_path.joinpath(*parts))
    pl.DataFrame({"cell": ["K562", "K562", "HepG2"], "chrom": ["c1", "c3", "c3"], "start": [64, 64, 0], "end": [264, 264, 200],
                  "activity": [-1.5, 2.5, 0.5]}).write_parquet(tmp_path / "e.parquet")
    PR.main(tmp_path / "e.parquet", tmp_path / "store", name="toy", bin=32, leave_out="c3")
    st = X.open_store(tmp_path / "store")
    assert st.kind == "value_binned" and st.ids == ["K562"] and st.bin == 32 and st.total_bases == 1280
    w = st.window(0, 1280, 1280)
    assert w.shape == (40, 1, 2) and w[2:8, 0, 1].all() and (w[2:8, 0, 0] == -1.5).all()
    assert not w[:2, 0, 1].any() and not w[8:, 0, 1].any()                      # nothing of c3 is in the store
    rec = json.loads((tmp_path / "store" / "values.json").read_text())
    assert rec["left_out"] == ["c3"] and rec["left_out_elements"] == 2 and rec["channels"]["K562"]["known_cells"] == 6
    assert X.channel_keys(st) == [("reporter", "", "K562", "")]
    with pytest.raises(ValueError, match="read counts"):
        st.reads(0, 64, 64)


def toy(path, cells=32, t=2, bin=32):
    path.mkdir(parents=True)
    rng = np.random.default_rng(0)
    v = (rng.normal(size=(cells, t)) * 2).astype(np.float16)                   # signed
    v[rng.random((cells, t)) < 0.6] = np.nan
    v.tofile(path / "values.f16")
    (path / "values.json").write_text(json.dumps(dict(ids=["HepG2", "K562"], cells=cells, bin=bin, genome="toy",
                                                      total_bases=cells * bin, encoding="float16 activity")))
    return v


def test_the_value_loss_counts_known_supervised_cells_and_is_least_at_the_value(tmp_path):
    v = toy(tmp_path / "v")
    st = X.open_store(tmp_path / "v")
    assert (v[np.isfinite(v)] < 0).any()
    want = torch.as_tensor(np.stack([st.window(0, 16 * 32, 16 * 32), st.window(16 * 32, 16 * 32, 16 * 32)]))
    ok = torch.ones(2, 16 * 32)
    ok[1, :8 * 32] = 0                                                # half of row 1 is not supervised
    y, known = want[..., 0].float(), want[..., 1] > 0
    assert float(X.head_loss(y, want, ok, (), kind="value_binned", bin=32)) == 0.0
    off = X.head_loss(y + 0.5, want, ok, (), kind="value_binned", bin=32)
    assert float(off) == pytest.approx(0.125)                         # Huber below its turn: half the squared residual
    far = X.head_loss(y - 3.0, want, ok, (), kind="value_binned", bin=32)
    assert float(far) == pytest.approx(X.HUBER * (3.0 - X.HUBER / 2))   # and linear beyond it
    moved = y.clone()
    moved[~known] += 9.0                                              # an unknown cell counts nothing
    moved[1, :8] -= 9.0                                               # nor does an unsupervised one
    assert float(X.head_loss(moved, want, ok, (), kind="value_binned", bin=32)) == 0.0
    _, n = X.value_sums(y, want, ok, 32)
    assert int(n) == int(known[0].sum() + known[1, 8:].sum())
    cmask = torch.tensor([[1.0, 0.0], [1.0, 1.0]])                    # row 0 supervises its first channel only
    _, n_c = X.value_sums(y, want, ok, 32, cmask)
    assert int(n_c) == int(known[0, :, 0].sum() + known[1, 8:].sum())
    pred, target = X.eval_pair(st, y * 2 - 1, want, ())
    sc = st.scorer()
    sc.add(pred, target, vmask=want[..., 1])
    assert (sc.value() > 0.999).all() and sc.n.tolist() == known.reshape(-1, 2).sum(0).tolist()


def test_the_loss_split_over_cards_is_the_whole_windows(tmp_path):
    toy(tmp_path / "v")
    st = X.open_store(tmp_path / "v")
    want = torch.as_tensor(np.stack([st.window(0, 16 * 32, 16 * 32), st.window(16 * 32, 16 * 32, 16 * 32)]))
    ok = torch.ones(2, 16 * 32)
    torch.manual_seed(0)
    pred = torch.randn(2, 16, 2)
    whole = X.head_loss(pred, want, ok, (), kind="value_binned", bin=32)
    cut = 6 * 32
    rows = torch.arange(2)
    pieces = [SimpleNamespace(rows=rows, x={"h": pred[:, :6]}, x_at=(0, cut), device=torch.device("cpu")),
              SimpleNamespace(rows=rows, x={"h": pred[:, 6:]}, x_at=(cut, 16 * 32), device=torch.device("cpu"))]
    got = X.split_head_loss(pieces, "h", want, ok, lambda d: (), torch.device("cpu"), kind="value_binned", bin=32)
    assert torch.allclose(got, whole)


def test_stores_of_one_head_need_one_kind(tmp_path):
    toy(tmp_path / "v")
    toy(tmp_path / "w", bin=64)
    with pytest.raises(ValueError, match="share a bin"):
        X.SpeciesStores(X.open_store(tmp_path / "v"), {"g2": X.open_store(tmp_path / "w")})


def test_a_value_store_trains_a_head_through_genome_train(tmp_path, monkeypatch, genomes):
    """--xhead reporter:<value store>: the head takes the store's bin and its channels, trains with a finite loss on
    the cells that hold a measured element, and is scored on the held-out chromosomes."""
    import test_kron_dna_multigenome as MGT
    import test_kron_dna_xheads_cli as XT
    from kron_dna import cli
    root, parent, store, child = XT.setup(genomes, tmp_path, monkeypatch)
    idx = pl.read_parquet(genomes["hgt"] / "contigs.parquet")
    total = int((idx["end"] - idx["start"]).sum())
    cells = -(-total // 128)
    rng = np.random.default_rng(3)
    v = rng.normal(size=(cells, 2)).astype(np.float16)
    v[rng.random((cells, 2)) < 0.5] = np.nan                              # half the cells hold no element
    path = tmp_path / "reporter"
    path.mkdir()
    with monkeypatch.context() as mp:                                     # the harness records reads; this writes
        mp.setattr(np, "memmap", MGT.REAL_MEMMAP)
        v.tofile(path / "values.f16")
    (path / "values.json").write_text(json.dumps(dict(ids=["HepG2", "K562"], cells=cells, bin=128, genome="hgt",
                                                      total_bases=total, encoding="float16 activity")))
    args = [a if a != f"dnase:{store}" else f"reporter:{path}" for a in child]
    out = tmp_path / "child"
    res, _ = XT.run(cli, monkeypatch, root, out, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    end = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert end["config"]["xheads"][0] == ["reporter", 2, 128]
    d = pl.read_csv(out / "xheads.csv").filter(pl.col("head") == "reporter")
    upd = d.with_columns(pl.col("updates").diff().fill_null(pl.col("updates")).alias("new"))
    loss = upd.filter(pl.col("new") > 0)["train_loss"].cast(pl.Float64, strict=False)
    assert loss.len() > 0 and loss.is_finite().all() and (d["heldout_n"].cast(pl.Int64, strict=False) > 0).any()


from test_kron_dna_multigenome import genomes  # noqa: E402,F401  (a fixture)


def test_elements_near_a_benchmark_fragment_are_left_out(tmp_path, monkeypatch):
    chrom = np.array(["c1", "c1", "c1", "c1", "c2", "c9"])
    start, end = np.array([0, 1100, 2000, 5000, 100, 0]), np.array([200, 1300, 2200, 5200, 300, 200])
    table = {"c1": (np.array([300, 3000]), np.array([400, 3300])), "c2": (np.array([1500]), np.array([1600]))}
    #        c1: 0-200 is 100 from 300-400; 1100-1300 is 700 away; 2000-2200 is 800 from 3000; 5000-5200 is 1700 away
    assert PR.near(chrom, start, end, table, 1000).tolist() == [True, True, True, False, False, False]
    assert PR.near(chrom, start, end, table, 150).tolist() == [True, False, False, False, False, False]
    assert PR.near(chrom, start, end, table, 1201).tolist() == [True, True, True, False, True, False]
    # a long first interval still covers elements that start after a later, shorter one
    long = {"c1": (np.array([0, 10]), np.maximum.accumulate(np.array([9000, 20])))}
    assert PR.near(chrom, start, end, long, 0).tolist() == [True, True, True, True, False, False]
    import kron_core.paths
    g = tmp_path / "genome" / "toy"
    g.mkdir(parents=True)
    pl.DataFrame({"chrom": ["c1"], "start": [0], "end": [6400], "offset": [0]}).write_parquet(g / "contigs.parquet")
    monkeypatch.setattr(kron_core.paths, "interim_dir", lambda *parts: tmp_path.joinpath(*parts))
    pl.DataFrame({"cell": ["K"] * 2, "chrom": ["c1"] * 2, "start": [0, 5000], "end": [200, 5200],
                  "activity": [1.0, 2.0]}).write_parquet(tmp_path / "e.parquet")
    pl.DataFrame({"chrom": ["c1"], "start": [300], "end": [400]}).write_parquet(tmp_path / "x.parquet")
    PR.main(tmp_path / "e.parquet", tmp_path / "store", name="toy", bin=32, leave_out="", exclude=tmp_path / "x.parquet",
            exclude_flank=1000)
    rec = json.loads((tmp_path / "store" / "values.json").read_text())
    assert rec["excluded_near"]["elements"] == 1 and rec["channels"]["K"]["elements"] == 1 and rec["left_out_elements"] == 0
    w = X.open_store(tmp_path / "store").window(0, 6400, 6400)
    assert not w[:100, 0, 1].any() and w[157:162, 0, 1].all()
