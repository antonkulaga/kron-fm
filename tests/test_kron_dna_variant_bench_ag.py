"""variant_bench_ag: AlphaGenome on the variant benchmarks reads the same sites, windows and flanks as our scorer."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

load = lambda name: importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / "kron_dna" / f"{name}.py")
spec = load("variant_bench_ag")
AG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AG)
spec = load("variant_bench")
VB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(VB)


def table(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    t = pl.DataFrame(dict(chrom=rng.choice(["chr1", "chr8"], n), pos=rng.integers(5000, 400000, n),
                          ref=rng.choice(["A", "C", "AT", "G" * 70], n), alt=rng.choice(["G", "T", "A"], n),
                          tss=rng.integers(5000, 400000, n), half=rng.integers(10, 300, n), keep=rng.random(n) < .8))
    t.write_parquet(tmp_path / "v.parquet")
    return tmp_path / "v.parquet"


def test_the_sites_and_windows_are_our_scorers(tmp_path):
    v = table(tmp_path)
    for kw in (dict(where="keep", read_col="", flank=192), dict(where="", read_col="tss", flank=320),
               dict(where="keep", read_col="tss", flank_col="half")):
        ours = VB.sites_of(v, kw["where"], kw["read_col"], 0, 0, kw.get("flank_col", ""), kw.get("flank", 0))
        theirs = AG.sites_of(v, kw["where"], kw["read_col"], 0, 0, kw.get("flank_col", ""), kw.get("flank", 0))
        assert ours.equals(theirs)
        got = AG.in_window(theirs, 131072, 4096)
        assert 0 < got.height < theirs.height                         # long refs and far reads are dropped
        lo = ((got["pos"] + got["read"]) // 2 // 128) * 128 - 65536
        assert (got["w_lo"] == lo).all()
    seq = np.array([0, 1, 2, 3, 0, 1], dtype=np.int64)
    for at, r, a in ((1, "C", "T"), (1, "CG", "A"), (2, "G", "GTT"), (0, "C", "A")):
        x, y = AG.with_alt(seq, at, r, a), VB.with_alt(seq, at, r, a)
        assert (x is None and y is None) or np.array_equal(x, y)


def test_the_readout_sums_bins_or_takes_the_highest_logit():
    v = np.arange(1024 * 2, dtype=np.float32).reshape(1024, 2)        # 1-bp output, two channels
    got = AG.readout(v, 1, rel=300, flank=10, binary=False)           # bases 290..310: bins 2 (256..383)
    assert np.allclose(got, v[256:384].sum(0))
    got = AG.readout(v, 1, rel=250, flank=10, binary=False)           # 240..260: bins 1 and 2
    assert np.allclose(got, v[128:384].sum(0))
    b = v.reshape(-1, 128, 2).sum(1)                                  # a 128-bp output is read per bin
    assert np.allclose(AG.readout(b, 128, rel=250, flank=10, binary=False), b[1:3].sum(0))
    assert np.allclose(AG.readout(v, 1, rel=300, flank=3, binary=True), v[303])


def test_channels_match_by_factor_and_biosample(tmp_path):
    store = tmp_path / "chip"
    store.mkdir()
    tracks = [dict(id="CTCF|K562", target="CTCF", biosample="K562"), dict(id="X|HepG2", target="X", biosample="HepG2"),
              dict(id="MAX|K562", target="MAX", biosample="k562 ")]
    (store / "binned.json").write_text(json.dumps(dict(ids=[t["id"] for t in tracks], tracks=tracks)))
    ag = pl.DataFrame(dict(output_type=["CHIP_TF"] * 3 + ["DNASE"], index_in_output=[0, 1, 2, 0],
                           transcription_factor=["CTCF", "CTCF", "MAX", None], biosample_name=["K562", "K562", "K562", "K562"],
                           name=["a", "b", "c", "d"], strand=[".", ".", ".", "."]))
    assert AG.match_channels("chiptf", store, ag) == [[0, 1], [], [2]]
    assert AG.match_channels("dnase196b", store, ag) == [[0], [], [0]]
    sp = tmp_path / "splice"
    sp.mkdir()
    (sp / "splice.json").write_text(json.dumps(dict(bits={"donor_plus": 0, "acceptor_plus": 1, "donor_minus": 2,
                                                          "acceptor_minus": 3})))
    ag2 = pl.DataFrame(dict(output_type=["SPLICE_SITES"] * 5, index_in_output=[0, 1, 2, 3, 4],
                            name=["donor", "acceptor", "donor", "acceptor", "Padding"], strand=["+", "+", "-", "-", "."],
                            transcription_factor=[None] * 5, biosample_name=[None] * 5))
    assert AG.match_channels("splice", sp, ag2) == [[0], [1], [2], [3]]
    assert AG.channel_ids("splice", sp) == ["donor_plus", "acceptor_plus", "donor_minus", "acceptor_minus"]
