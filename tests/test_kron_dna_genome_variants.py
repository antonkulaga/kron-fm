import numpy as np
import polars as pl
import pytest
import torch

from kron_dna import genome as G
from kron_dna import genome_variants as GV

INDEX = pl.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [100, 1000, 0], "end": [600, 1400, 300],
                      "offset": [0, 500, 900]})


def test_locate_maps_positions_and_gaps():
    chrom = np.array(["chr1", "chr1", "chr1", "chr2", "chr3", "chr1"])
    pos0 = np.array([100, 599, 1000, 299, 5, 700])
    g, off, length = GV.locate(INDEX, chrom, pos0)
    assert g.tolist() == [0, 499, 500, 1199, -1, -1]
    assert off.tolist() == [0, 0, 500, 900, -1, -1] and length.tolist() == [500, 500, 400, 300, -1, -1]


def test_region_order_and_near_splice():
    bit = lambda n: 1 << G.LABEL_BITS[n]
    labels = np.zeros(100, dtype=np.uint8)
    labels[10] = bit("CDS") | bit("exon")
    labels[20] = bit("donor")
    labels[40] = bit("exon")
    labels[60] = bit("enhancer")
    g = np.array([10, 20, 25, 40, 60, 80])
    assert GV.region_of(labels, g, near=10).tolist() == [
        "coding", "splice site", "near splice site", "UTR exon", "regulatory element", "intron or intergenic"]


def test_splice_distance():
    labels = np.zeros(100, dtype=np.uint8)
    labels[[20, 21]] = 1 << G.LABEL_BITS["donor"]
    labels[70] = 1 << G.LABEL_BITS["acceptor"]
    assert GV.splice_distance(labels, np.array([0, 20, 30, 50, 99]), block=16).tolist() == [20, 0, 9, 20, 29]


def test_tile_keeps_a_quarter_window_of_context():
    window = 64
    c_off, c_len = np.full(300, 1000), np.full(300, 300)
    g = c_off + np.arange(300)
    start, length = GV.tile_of(g, c_off, c_len, window)
    local = g - start
    assert (length == window).all() and (start >= c_off).all() and (start + length <= c_off + c_len).all()
    inner = (g - c_off >= window // 4) & (c_off + c_len - g > window // 4)
    assert ((local[inner] >= window // 4) & (local[inner] < window - window // 4)).all()
    assert len(np.unique(start)) <= 2 * 300 // window + 1
    s, n = GV.tile_of(np.array([5]), np.array([0]), np.array([40]), window)    # short contig: one padded tile
    assert s.tolist() == [0] and n.tolist() == [40]


def test_place_checks_reference_and_prefixes_chr():
    bases = np.zeros(1200, dtype=np.uint8)         # all A
    bases[499] = 1                                 # C at chr1:600 (1-based)
    labels = np.zeros(1200, dtype=np.uint8)
    v = pl.DataFrame({"chrom": ["1", "1", "chr2", "5"], "pos": [600, 101, 10, 1], "ref": ["C", "G", "A", "A"],
                      "alt": ["T", "A", "G", "C"], "id": ["a", "b", "c", "d"], "label": [1, 0, 0, 1]})
    t, dropped = GV.place(v, INDEX, bases, labels, {"chr2"})
    assert t["id"].to_list() == ["a", "c"] and t["held_out"].to_list() == [False, True]
    assert dropped == {"outside the contigs": 1, "reference mismatch": 1}
    assert t["ref_code"].to_list() == [1, 0] and t["alt_code"].to_list() == [3, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the KronLSTM core needs CUDA")
def test_masked_marginals_match_a_direct_pass():
    torch.manual_seed(0)
    c = G.KronGenomeConfig(d_model=32, n_heads=2, n_layers=1, ff_units=64, stem_channels=8, n_down=3, dropout=0.0)
    model = G.KronGenome(c).cuda().eval()
    window = 256
    rng = np.random.default_rng(0)
    bases = rng.integers(0, 4, 1000).astype(np.uint8)
    g = np.array([300, 520])                       # one contig of 1000 bases at offset 0
    ref = bases[g].astype(np.int64)
    alt = (ref + 1) % 4
    start, length = GV.tile_of(g, np.zeros(2, np.int64), np.full(2, 1000), window)
    got = GV.masked_marginals(model, bases, g, ref, alt, start, length, window, torch.device("cuda"), batch_size=1)
    for i in range(2):
        seq = torch.from_numpy(bases[start[i]:start[i] + window].astype(np.int64)).cuda()
        same = (start == start[i])
        for j in np.nonzero(same)[0]:
            seq[g[j] - start[i]] = G.MASK_CHANNEL
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(seq[None])
        lp = torch.log_softmax(logits.float()[0, g[i] - start[i]], -1)
        assert got[i] == pytest.approx(float(lp[alt[i]] - lp[ref[i]]), abs=3e-3)   # bf16 logits


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the KronLSTM core needs CUDA")
def test_track_deltas_zero_for_a_silent_change_and_shaped():
    torch.manual_seed(0)
    c = G.KronGenomeConfig(d_model=32, n_heads=2, n_layers=1, ff_units=64, stem_channels=8, n_down=3, dropout=0.0,
                           n_tracks=9)
    model = G.KronGenome(c).cuda().eval()
    bases = np.random.default_rng(0).integers(0, 4, 500).astype(np.uint8)
    g = np.array([10, 250, 490])
    ref = bases[g].astype(np.int64)
    off, length = np.zeros(3, np.int64), np.full(3, 500)
    same = GV.track_deltas(model, bases, g, ref, ref, off, length, 128, torch.device("cuda"), batch_size=2)
    moved = GV.track_deltas(model, bases, g, ref, (ref + 1) % 4, off, length, 128, torch.device("cuda"))
    assert same.shape == (3, 9) and np.abs(same).max() == 0 and (moved.max(1) > 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the KronLSTM core needs CUDA")
def test_rc_scoring_equals_scoring_the_reversed_genome():
    torch.manual_seed(0)
    c = G.KronGenomeConfig(d_model=32, n_heads=2, n_layers=1, ff_units=64, stem_channels=8, n_down=3, dropout=0.0,
                           n_tracks=9)
    model = G.KronGenome(c).cuda().eval()
    n, window = 512, 256
    bases = np.random.default_rng(1).integers(0, 4, n).astype(np.uint8)
    flipped = G.reverse_complement(bases)
    g = np.array([100, 300])
    ref, alt = bases[g].astype(np.int64), (bases[g].astype(np.int64) + 1) % 4
    gf, reff, altf = n - 1 - g, 3 - ref, 3 - alt
    off, length = np.zeros(2, np.int64), np.full(2, n)
    s, L = GV.tile_of(np.array([256, 256]), off, length, n)              # one tile: the whole contig
    a = GV.masked_marginals(model, bases, g, ref, alt, s, L, n, torch.device("cuda"), rc=True)
    b = GV.masked_marginals(model, flipped, gf, reff, altf, s, L, n, torch.device("cuda"))
    assert np.allclose(a, b, atol=1e-5)
    d1 = GV.track_deltas(model, bases, g, ref, alt, off, length, n, torch.device("cuda"), rc=True)   # one window: same bases
    d2 = GV.track_deltas(model, flipped, gf, reff, altf, off, length, n, torch.device("cuda"))
    assert np.allclose(d1, d2, atol=1e-4)


def test_codons_at_finds_the_codon_of_a_base():
    pos = np.array([[10, 11, 12], [13, 14, 40], [52, 51, 50], [12, 13, 14]])     # split by an intron; minus strand; a
    got = GV.codons_at(pos, np.array([9, 10, 12, 40, 51, 14, 99]))                # second reading frame on 12-14
    assert got.tolist() == [-1, 0, 0, 1, 2, 1, -1]


def test_codon_deltas_read_the_codon_head_on_both_alleles(monkeypatch):
    import kron_core.blocks
    from kron_core.testing import CausalMixer

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    torch.manual_seed(0)
    c = G.KronGenomeConfig(d_model=32, n_heads=2, n_layers=1, ff_units=64, stem_channels=8, n_down=3, dropout=0.0,
                           codon_dims=6)
    model = G.KronGenome(c).eval()
    dev = torch.device("cpu")
    bases = np.random.default_rng(0).integers(0, 4, 500).astype(np.uint8)
    pos = np.array([[100, 101, 102], [205, 204, 203], [300, 301, 480]])          # the last: split by a long intron
    g = np.array([101, 203, 300, 50])                                            # 50: in no codon
    ref = bases[g].astype(np.int64)
    alt = (ref + 1) % 4
    off, length = np.zeros(4, np.int64), np.full(4, 500)
    cos0, norm0, row0 = GV.codon_deltas(model, bases, pos, g, ref, ref, off, length, 128, dev, batch_size=2)
    assert row0.tolist() == [0, 1, -1, -1] and np.abs(cos0).max() < 1e-6 and np.abs(norm0).max() < 1e-5
    cos, norm, row = GV.codon_deltas(model, bases, pos, g, ref, alt, off, length, 128, dev, batch_size=2)
    assert row.tolist() == [0, 1, -1, -1] and (norm[:2] > 0).all() and (cos[2:] == 0).all() and (norm[2:] == 0).all()
    one, _, _ = GV.codon_deltas(model, bases, pos, g[:1], ref[:1], alt[:1], off[:1], length[:1], 128, dev, batch_size=1)
    assert abs(float(one[0]) - float(cos[0])) < 1e-5                             # not a matter of the batch
    # by hand for the minus-strand codon: the head at its bases in reading order, on the two windows
    start = 203 - 64
    w = bases[start:start + 128].astype(np.int64)
    m = w.copy()
    m[203 - start] = alt[1]
    seg = torch.zeros(2, 128 // 8, dtype=torch.long)
    model.codon_at = (torch.arange(2), torch.tensor([[205 - start, 204 - start, 203 - start]] * 2))
    with torch.no_grad():
        model(torch.from_numpy(np.stack([w, m])), seg)
    f = model.last_codon
    assert abs(float((f[1] - f[0]).norm()) - float(norm[1])) < 1e-5
    whole, _, row_w = GV.codon_deltas(model, bases, pos, g, ref, alt, off, length, 496, dev)   # the split codon fits now
    assert row_w.tolist() == [0, 1, 2, -1] and whole[2] != 0
