"""prep_missense_store: a protein model's scores laid on the genome, one channel per alternative base."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl

spec = importlib.util.spec_from_file_location(
    "prep_missense_store", Path(__file__).parents[1] / "scripts" / "kron_dna" / "prep_missense_store.py")
MS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MS)
AA = "ACDEFGHIKLMNPQRSTVWY"


def test_each_kind_gets_its_value_and_a_shared_base_the_more_damaging():
    llr = np.zeros((10, 20), dtype=np.float16)
    llr[2, AA.index("W")] = -3.5                     # T1 residue 2 -> W
    llr[5 + 1, AA.index("P")] = -1.0                 # T2 residue 1 -> P
    llr[5 + 1, AA.index("W")] = -6.0                 # T2 residue 1 -> W
    index = pl.DataFrame(dict(transcript=["T1", "T2"], first=[0, 5], residues=[5, 5]))
    d = pl.DataFrame(dict(
        g=[100, 100, 101, 102, 103, 104, 104, 105],
        alt=["G", "G", "A", "C", "T", "T", "T", "A"],
        kind=["missense", "missense", "synonymous", "stop_gained", "start_lost", "missense", "stop_lost", "missense"],
        transcript=["T1", "T2", "T1", "T1", "T1", "T2", "T1", "T9"],   # T9: not in the table
        residue=[2, 1, 3, 4, 0, 9, 4, 0],                             # T2 residue 9: past its end
        mt=["W", "W", "A", "*", "V", "P", "Q", "W"])).with_columns(pl.col("kind").cast(pl.Categorical))
    s = MS.scores(d, llr, index, AA, stop=-12.0)
    got = {(g, c): v for g, c, v in s.iter_rows()}
    assert got == {(100, 2): -6.0, (101, 0): 0.0, (102, 1): -12.0, (103, 3): -12.0}


def test_the_store_reads_back_as_a_value_store(tmp_path, monkeypatch):
    import kron_core.paths as P
    from kron_dna.xheads import ValueStore

    genome = tmp_path / "genome"
    genome.mkdir()
    pl.DataFrame(dict(chrom=["chr1", "chr2"], start=[0, 10], end=[40, 30], offset=[0, 40])).write_parquet(genome / "contigs.parquet")
    monkeypatch.setattr(P, "interim_dir", lambda kind, name: genome)
    u = tmp_path / "u"
    (u / "annotated").mkdir(parents=True)
    (u / "llr").mkdir()
    llr = np.zeros((4, 20), dtype=np.float16)
    llr[1, AA.index("L")] = -2.25
    np.save(u / "llr" / "llr.f16.npy", llr)
    pl.DataFrame(dict(transcript=["T1"], first=[0], residues=[4])).write_parquet(u / "llr" / "index.parquet")
    (u / "llr" / "llr.json").write_text(json.dumps(dict(model="m", alphabet=AA)))
    for chrom, g in (("chr1", 7), ("chr2", 45)):
        pl.DataFrame(dict(g=[g, g], alt=["A", "T"], kind=["missense", "stop_gained"], transcript=["T1", "T1"],
                          residue=[1, 2], mt=["L", "*"])).write_parquet(u / "annotated" / f"{chrom}.parquet")
    MS.main(u, tmp_path / "store", name="g", llr="llr", stop=-9.0, leave_out="chr2")
    st = ValueStore.open(tmp_path / "store")
    assert st.ids == MS.IDS and st.bin == 1 and st.fraction.shape == (60, 4)
    v = np.asarray(st.fraction, dtype=np.float32)
    assert v[7, 0] == -2.25 and v[7, 3] == -9.0 and np.isnan(v[7, 1:3]).all()
    assert np.isfinite(v).sum() == 2                                   # chr2 left out, everything else NaN
    assert json.loads((tmp_path / "store" / "values.json").read_text())["left_out"] == ["chr2"]
    # a universe without the annotation step (another species): the plain tables are read, and none at all is refused
    (u / "annotated").rename(u / "universe")
    MS.main(u, tmp_path / "plain", name="g", llr="llr", stop=-9.0, leave_out="")
    assert np.isfinite(np.asarray(ValueStore.open(tmp_path / "plain").fraction, dtype=np.float32)).sum() == 4
    (u / "universe").rename(u / "elsewhere")
    import pytest
    import typer
    with pytest.raises(typer.BadParameter):
        MS.main(u, tmp_path / "none", name="g", llr="llr", stop=-9.0, leave_out="")


def test_a_flipped_window_takes_each_value_from_its_other_strand_channel(tmp_path):
    """Read on the other strand a change to A is a change to T, and a plus-strand site is a minus-strand one: a
    flipped window reverses the bases and takes each channel from its partner. Reporter channels stay put."""
    import json
    from kron_dna.xheads import ValueStore

    def store(name, ids, values):
        d = tmp_path / name
        d.mkdir()
        values.astype(np.float16).tofile(d / "values.f16")
        (d / "values.json").write_text(json.dumps(dict(ids=ids, bin=1, cells=len(values), genome="g",
                                                        total_bases=len(values), encoding="x")))
        return ValueStore.open(d)

    v = np.full((4, 4), np.nan, dtype=np.float32)
    v[1] = [np.nan, -1.0, -2.0, -3.0]                    # base 1 is an A: changes to C, G, T
    st = store("missense", MS.IDS, v)
    assert st.swap.tolist() == [3, 2, 1, 0]
    w = st.window(0, 4, 4, flip=True)                    # [4, 4 channels, (value, known)]
    assert w[2, :, 1].tolist() == [1, 1, 1, 0]           # base 1 is now base 2, a T: changes to G, C, A known
    assert w[2, :, 0].tolist() == [-3.0, -2.0, -1.0, 0.0]
    u = np.full((3, 8), np.nan, dtype=np.float32)
    u[0, 0] = 0.75                                       # a plus donor at base 0
    ids = [f"usage_{s}_{c}" for s in ("max", "mean") for c in ("donor_plus", "acceptor_plus", "donor_minus", "acceptor_minus")]
    w = store("use", ids, u).window(0, 3, 3, flip=True)
    assert w[2, 2, 0] == 0.75 and w[2, :, 1].sum() == 1  # a minus donor at the last base of the flipped window
    r = store("rep", ["HepG2", "K562"], np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    assert r.swap.tolist() == [0, 1] and r.window(0, 2, 2, flip=True)[0, :, 0].tolist() == [3.0, 4.0]
