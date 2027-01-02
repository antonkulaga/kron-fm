"""codon_store_to_tracks.py and the JEPA's side of it: a codon's protein vector lands in the cell of its middle
base on its gene's strand, a cell with no codon is unknown (NaN), and unknown cells give no loss: per cell and
column in the readout, per cell in the latent loss of a source that holds nothing else. CPU only."""
from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from kron_dna import genome as G
from kron_dna import jtrack as J
from kron_dna import xheads as XH

spec = importlib.util.spec_from_file_location(
    "codon_store_to_tracks", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "codon_store_to_tracks.py")
CT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CT)

TOTAL, BIN, DIMS = 2048, 8, 64


def codon_store(tmp_path) -> tuple[Path, Path, np.ndarray]:
    """A genome of two contigs and a codon store on it: plus-strand codons, one split by an intron, minus-strand
    codons, two plus codons in one cell, and a cell with a codon on each strand."""
    genome = tmp_path / "genome"
    genome.mkdir()
    np.zeros(TOTAL, dtype=np.uint8).tofile(genome / "bases.u8")
    contigs = pl.DataFrame({"chrom": ["chr1", "chr8"], "start": [0, 0], "end": [1024, 1024], "offset": [0, 1024]})
    contigs.write_parquet(genome / "contigs.parquet")
    pos = np.array([[16, 17, 18],          # 0  plus, cell 2
                    [19, 20, 21],          # 1  plus, cell 2: averaged with codon 0
                    [22, 23, 40],          # 2  plus, split by an intron: middle base 23, cell 2 as well
                    [44, 43, 42],          # 3  minus, cell 5
                    [41, 42, 43],          # 4  plus, cell 5: the cell holds both strands
                    [130, 129, 128],       # 5  minus, cell 16
                    [1100, 1101, 1102],    # 6  plus, on the held-out contig, cell 137
                    ], dtype=np.int64)
    order = np.argsort(pos.min(1), kind="stable")
    pos = pos[order]
    n = len(pos)
    rng = np.random.default_rng(0)
    feat = np.stack([rng.choice(16384, 64, replace=False) for _ in range(n)]).astype(np.uint16)
    val = rng.integers(1, 256, (n, 64)).astype(np.uint8)
    scale = rng.uniform(5, 10, n).astype(np.float32)
    store = tmp_path / "codons"
    store.mkdir()
    pos.tofile(store / "pos.i64"), feat.tofile(store / "feat.u16"), val.tofile(store / "val.u8")
    scale.tofile(store / "scale.f32")
    fp = G.layout_fingerprint(contigs["chrom"], contigs["start"], contigs["end"], contigs["offset"])
    (store / "codons.json").write_text(json.dumps(dict(
        genome="toy", codons=n, features_per_codon=64, feature_space=16384, layout_sha256=fp, transcripts=3,
        source="ESM Atlas v1: sparse-autoencoder features of ESM C 6B")))
    return store, genome, order


def targets(store: Path, train: np.ndarray) -> np.ndarray:
    n = json.loads((store / "codons.json").read_text())["codons"]
    f = torch.from_numpy(np.fromfile(store / "feat.u16", dtype=np.uint16).reshape(n, 64).astype(np.int64))
    v = torch.from_numpy(np.fromfile(store / "val.u8", dtype=np.uint8).reshape(n, 64))
    s = torch.from_numpy(np.fromfile(store / "scale.f32", dtype=np.float32))
    centre = G.protein_centre(f[train], v[train], s[train], DIMS)
    return G.protein_targets(f, v, s, DIMS, centre).numpy()


def build(tmp_path):
    store, genome, order = codon_store(tmp_path)
    out = tmp_path / "tracks"
    CT.main(store, out, bin=BIN, dims=DIMS, held_out="chr8", split=None, genome_dir=genome, chunk=100)
    row = {int(o): i for i, o in enumerate(order)}            # the codon as numbered above -> its store row
    train = np.array([row[i] for i in range(6)])
    t = targets(store, np.sort(train))
    return store, out, row, t


def test_a_codon_s_vector_lands_in_the_cell_of_its_middle_base_on_its_strand(tmp_path):
    store, out, row, t = build(tmp_path)
    st = XH.open_store(out)
    assert st.kind == "value_binned" and st.bin == BIN and len(st.ids) == 2 * DIMS
    assert st.ids[:4] == ["esmc00_plus", "esmc00_minus", "esmc01_plus", "esmc01_minus"]
    np.testing.assert_array_equal(st.swap[:4], [1, 0, 3, 2])
    v = np.asarray(st.fraction, dtype=np.float32)
    assert v.shape == (TOTAL // BIN, 2 * DIMS)
    plus, minus = v[:, 0::2], v[:, 1::2]
    f16 = lambda a: a.astype(np.float16).astype(np.float32)   # noqa: E731
    # three plus codons in cell 2 (one of them split by an intron, placed by its middle base): their mean
    np.testing.assert_allclose(plus[2], f16((t[row[0]] + t[row[1]] + t[row[2]]) / 3), atol=2e-4)
    assert np.isnan(minus[2]).all()
    # cell 5 holds a codon on each strand: each in its own block
    np.testing.assert_allclose(plus[5], f16(t[row[4]]), atol=2e-4)
    np.testing.assert_allclose(minus[5], f16(t[row[3]]), atol=2e-4)
    np.testing.assert_allclose(minus[16], f16(t[row[5]]), atol=2e-4)
    assert np.isnan(plus[16]).all()
    assert np.isfinite(plus[137]).all()                       # the held-out contig's codon is stored too
    known = np.fromfile(out / "known.u8", dtype=np.uint8)
    np.testing.assert_array_equal(np.flatnonzero(known), [2, 5, 16, 137])
    np.testing.assert_array_equal(np.flatnonzero(np.isfinite(v).any(1)), [2, 5, 16, 137])
    rec = json.loads((out / "values.json").read_text())
    assert rec["known_cells"] == 4 and rec["cells_both_strands"] == 1 and rec["codons_training"] == 6
    assert rec["overlaps"]["codon_rows_sharing_middle_base_and_strand"] == 0
    assert rec["known_cell_strands"] == 5 and "ESM C 6B" in rec["protein_model"]
    # the statistics leave the held-out contig out, and strand partners share them
    known_train = np.stack([plus[2], plus[5], minus[5], minus[16]])
    np.testing.assert_allclose(rec["channel_mean"][0::2], known_train.mean(0), atol=2e-4)
    assert rec["channel_mean"][0::2] == rec["channel_mean"][1::2] and rec["channel_sd"][0::2] == rec["channel_sd"][1::2]


def test_an_existing_folder_is_never_written_over(tmp_path):
    store, genome, _ = codon_store(tmp_path)
    (tmp_path / "there").mkdir()
    with pytest.raises(Exception, match="exists"):
        CT.main(store, tmp_path / "there", bin=BIN, dims=DIMS, held_out="", split=None, genome_dir=genome, chunk=100)


def dense(cells: int, channels: int, bin: int, seed: int):
    rng = np.random.default_rng(seed)
    st = types.SimpleNamespace(kind="tracks_binned", bin=bin, ids=[f"c{i}" for i in range(channels)],
                               target=rng.random((cells, channels)).astype(np.float16), swap=np.arange(channels),
                               flip_gain=np.ones(channels, dtype=np.float32), gaps=[])
    st.covered = lambda at, take: np.ones(channels, bool)
    return st


def test_the_table_reads_unknown_cells_as_nan_and_known_ones_standardised(tmp_path):
    _, out, _, _ = build(tmp_path)
    st = XH.open_store(out)
    rec = json.loads((out / "values.json").read_text())
    mean, sd = np.array(rec["channel_mean"], np.float32), np.maximum(np.array(rec["channel_sd"], np.float32), 1e-3)
    d = dense(TOTAL // 32, 3, 32, 1)
    t = J.TrackTable({"b32": d, "esm": st}, cell=64, finest=8)
    assert t.signed == [False, True] and t.sparse == [False, True] and t.has_unknown and not t.all_sparse
    assert t.features == [6, 8 * 2 * DIMS]
    x, cov = t.read(0, 1024)
    assert x.shape == (16, 6 + 1024) and cov.all()
    np.testing.assert_array_equal(x[:, :6], J.TrackTable({"b32": d}, cell=64, finest=8).read(0, 1024)[0])
    assert np.isfinite(x[:, :6]).all()
    grid = x[:, 6:].reshape(128, 2 * DIMS)                    # store cell by store cell
    raw = np.asarray(st.fraction[:128], dtype=np.float32)
    np.testing.assert_array_equal(np.isfinite(grid), np.isfinite(raw))
    np.testing.assert_allclose(grid[2, 0::2], (raw[2, 0::2] - mean[0::2]) / sd[0::2], rtol=1e-5)
    # the other strand: cells reversed, the minus genes in the plus block
    xf, _ = t.read(0, 1024, flip=True)
    gf = xf[:, 6:].reshape(128, 2 * DIMS)
    np.testing.assert_allclose(gf[127 - 16, 0::2], grid[16, 1::2], rtol=1e-6)
    assert np.isnan(gf[127 - 16, 1::2]).all() and np.isfinite(gf[127 - 5]).all()
    # at the cell, a cell's value is the mean over its known store cells
    only = J.TrackTable({"esm": st}, cell=64)
    assert only.all_sparse and only.known_cells(0, 1024) == 2 and only.known_cells(1024, 1024) == 1
    assert only.known_cells(256, 512) == 0
    xc, _ = only.read(0, 1024)
    np.testing.assert_allclose(xc[0, 0::2], np.stack([grid[2, 0::2], grid[5, 0::2]]).mean(0), rtol=1e-5)
    assert np.isnan(xc[1]).all() and np.isnan(xc[2, 0::2]).all() and np.isfinite(xc[2, 1::2]).all()
    (out / "known.u8").rename(out / "known.off")              # without the file the values are read
    assert J.TrackTable({"esm": XH.open_store(out)}, cell=64).known_cells(0, 1024) == 2
    xt, kn = J.split_known(torch.from_numpy(xc))
    assert torch.isfinite(xt).all() and (xt[~kn] == 0).all() and kn.sum() == 3 * DIMS


def test_a_store_without_recorded_statistics_takes_them_from_its_known_cells():
    rng = np.random.default_rng(3)
    v = np.full((4000, 4), np.nan, dtype=np.float16)
    v[::7] = rng.normal(2.0, 0.5, (len(v[::7]), 4)).astype(np.float16)
    st = types.SimpleNamespace(kind="value_binned", bin=8, ids=["a_plus", "a_minus", "b", "c"], fraction=v,
                               swap=np.array([1, 0, 2, 3]))
    mean, std = J.value_consts(st)
    assert mean[0] == mean[1] and std[0] == std[1]
    np.testing.assert_allclose(mean, 2.0, atol=0.1)
    np.testing.assert_allclose(std, 0.5, atol=0.1)
    # (merged with the megabase code, 2 Jan 2027) a value store whose record holds no constants reads its
    # unknown cells as 0 unless the table is told otherwise: this store asks for NaN by name
    t = J.TrackTable({"v": st}, cell=64, finest=8, unknown={"v": "nan"})
    assert t.sparse == [True] and t.has_unknown and t.all_sparse
    x, _ = t.read(0, 4096)
    known = x[np.isfinite(x)]
    assert abs(float(known.mean())) < 0.2 and abs(float(known.std()) - 1) < 0.2
    z = J.TrackTable({"v": st}, cell=64, finest=8)           # no word, no record: the megabase reading
    assert z.sparse == [False] and not z.has_unknown and np.isfinite(z.read(0, 4096)[0]).all()
    with pytest.raises(ValueError, match="nan.*zero"):
        J.TrackTable({"v": st}, cell=64, finest=8, unknown="none")


def test_the_readout_scores_known_cells_only_and_is_the_old_loss_without_a_mask():
    torch.manual_seed(0)
    p, xn = torch.randn(2, 5, 4), torch.randn(2, 5, 4)
    scored = torch.tensor([[True, True, False, True], [True, False, True, True]])
    old = (((p - xn) ** 2) * scored.unsqueeze(1).float()).sum() / (float(scored.sum()) * 5)
    assert torch.equal(J.readout_loss(p, xn, scored), old)
    assert torch.allclose(J.readout_loss(p, xn, scored, known=torch.ones(2, 5, 4, dtype=torch.bool)), old)
    known = torch.zeros(2, 5, 4, dtype=torch.bool)
    known[0, 1, 0] = known[1, 3, 2] = known[0, 2, 2] = True   # the last one is in a column that is not scored
    want = ((p[0, 1, 0] - xn[0, 1, 0]) ** 2 + (p[1, 3, 2] - xn[1, 3, 2]) ** 2) / 2
    assert torch.allclose(J.readout_loss(p, xn, scored, known=known), want)
    xn2 = xn.clone()
    xn2[~known] = 99.0                                        # what an unknown cell holds is never read
    assert torch.equal(J.readout_loss(p, xn2, scored, known=known), J.readout_loss(p, xn, scored, known=known))
    q = torch.randn(2, 5, 4, requires_grad=True)
    zero = J.readout_loss(q, xn, scored, known=torch.zeros(2, 5, 4, dtype=torch.bool))
    zero.backward()
    assert float(zero) == 0.0 and not q.grad.abs().any()


def states(b: int, cells: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(b, cells, d, generator=g) for d in (12, 8, 8, 10, 8)]


def test_the_latent_loss_is_over_the_marked_cells_alone():
    hd, ed, zp, ht, zt = states(2, 40, 0)
    cells = torch.zeros(2, 40, dtype=torch.bool)
    cells[0, 3:20] = cells[1, 25:36] = True
    gen = lambda: torch.Generator().manual_seed(5)            # noqa: E731
    got, parts = J.jtrack_loss(hd, ed, zp, ht, zt, cells=cells, generator=gen(), diagnostics=True)
    pick = lambda a: a[cells].unsqueeze(0)                    # noqa: E731
    want, wparts = J.jtrack_loss(pick(hd), pick(ed), pick(zp), pick(ht), pick(zt), generator=gen(), diagnostics=True)
    assert torch.equal(got, want) and parts == wparts
    # what the other cells hold changes nothing, and they get no gradient
    zt2, zp2 = zt.clone(), zp.clone().requires_grad_(True)
    zt2[~cells] = 50.0
    again, _ = J.jtrack_loss(hd, ed, zp2, ht, zt2, cells=cells, generator=gen())
    assert torch.equal(again, got)
    again.backward()
    assert not zp2.grad[~cells].abs().any() and zp2.grad[cells].abs().sum() > 0
    # every cell marked: the loss without a mask
    full, _ = J.jtrack_loss(hd, ed, zp, ht, zt, cells=torch.ones(2, 40, dtype=torch.bool), generator=gen())
    plain, _ = J.jtrack_loss(hd, ed, zp, ht, zt, generator=gen())
    assert torch.equal(full, plain)
    with pytest.raises(ValueError, match="no cell"):
        J.jtrack_loss(hd, ed, zp, ht, zt, cells=torch.zeros(2, 40, dtype=torch.bool))


def test_unknown_cells_enter_the_track_encoder_as_zero_whatever_the_running_statistics(tmp_path):
    _, out, _, _ = build(tmp_path)
    t = J.TrackTable({"esm": XH.open_store(out)}, cell=64, finest=8)
    x, cov = t.read(0, 1024)
    xt, kn = J.split_known(torch.from_numpy(x)[None])
    c = J.JTrackConfig(channels=t.features, stores=t.names, signed=t.signed, d_dna=16, d_z=8, cell=64, sub=1,
                       track_kind="conv", track_width=16, track_layers=1)
    enc = J.TrackEncoder(c)
    enc.inorm.mean.fill_(3.0)                                 # signed columns do not pass through them
    xn = enc.normalised(xt)
    assert torch.equal(xn, xt) and (xn[~kn] == 0).all() and xn[kn].abs().sum() > 0
    h, z = enc(xt, torch.from_numpy(cov)[None])
    assert z.shape == (1, 16, 8) and torch.isfinite(z).all()
