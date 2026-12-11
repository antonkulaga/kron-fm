"""variant_bench_ag2: AlphaGenome 2 is called once per site and biosample, on the same window as our scorer, and
what it writes reads back through variant_bench's ASB rows on the right channels."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl

load = lambda name: importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / "kron_dna" / f"{name}.py")
spec = load("variant_bench_ag2")
AG2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AG2)
spec = load("variant_bench")
VB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(VB)

IDS = ["CTCF|K562", "MAX|K562", "CTCF|HepG2", "GATA1|K562"]
TRACKS = [dict(target="CTCF", biosample="K562"), dict(target="MAX", biosample="K562"),
          dict(target="CTCF", biosample="HepG2"), dict(target="GATA1", biosample="K562")]


class Fake:
    """AlphaGenome 2's predict_variant: per condition, CTCF observed and MAX imputed (K562), CTCF observed (HepG2);
    the alternative allele doubles CTCF's signal in the bin of the variant. GATA1 is not predicted."""

    def __init__(self):
        self.calls = []

    def predict_variant(self, iv, var, requested_outputs, condition):
        self.calls.append((iv.chromosome, iv.start, iv.end, var.position, condition))
        tf = ["CTCF", "MAX"] if condition == "EFO:K" else ["CTCF"]
        mode = ["observed", "imputed_exploratory"][:len(tf)]
        meta = pd.DataFrame(dict(transcription_factor=tf, imputation_mode=mode))
        ref = np.ones(((iv.end - iv.start) // 128, len(tf)), dtype=np.float32)
        alt = ref.copy()
        alt[(var.position - 1 - iv.start) // 128, 0] *= 2
        mk = lambda v: SimpleNamespace(chip_tf=SimpleNamespace(values=v, resolution=128, metadata=meta))
        return SimpleNamespace(reference=mk(ref), alternate=mk(alt))


def test_calls_and_readout(tmp_path):
    ag_dir = tmp_path / "ag"
    (ag_dir / "meta").mkdir(parents=True)
    pl.DataFrame(dict(output_type=["CHIP_TF"] * 2, biosample_name=["K562", "HepG2"],
                      ontology_curie=["EFO:K", "EFO:H"])).write_parquet(ag_dir / "meta" / "ag_human_tracks.parquet")
    store = tmp_path / "store"
    store.mkdir()
    (store / "binned.json").write_text(json.dumps(dict(ids=IDS, tracks=TRACKS)))
    table = pl.DataFrame(dict(chrom=["chr1", "chr1", "chr1"], pos=[100_000, 100_000, 300_000], ref=["A", "A", "C"],
                              alt=["G", "G", "T"], match=["tf_cell"] * 3,
                              channels=[["CTCF|K562"], ["CTCF|HepG2"], ["MAX|K562"]], side=["alt", "alt", "ref"]))
    table.write_parquet(tmp_path / "v.parquet")
    ours = tmp_path / "ours"
    ours.mkdir()
    pl.DataFrame(dict(site=[0, 1], chrom=["chr1", "chr1"], pos=[100_000, 300_000], ref=["A", "C"], alt=["G", "T"],
                      read=[100_000, 300_000])).write_parquet(ours / "sites.parquet")
    (ours / "index.json").write_text(json.dumps(dict(context=131072, edge=4096, flank=192, where="match='tf_cell'",
                                                     variants=str(tmp_path / "v.parquet"))))
    like = tmp_path / "ag1"
    like.mkdir()
    (like / "index.json").write_text(json.dumps(dict(ids=IDS, store=str(store))))
    fake = Fake()
    AG2.run(tmp_path / "out", ours, like, label="ag2", ag_dir=ag_dir, client=fake, workers=1)
    # site 0 has K562 and HepG2 rows: two calls; site 1 K562 only: one; the window is our scorer's
    assert sorted(c[4] for c in fake.calls) == ["EFO:H", "EFO:K", "EFO:K"]
    lo = (100_000 // 128) * 128 - 65536
    assert (("chr1", lo, lo + 131072, 100_001, "EFO:K") in fake.calls)
    d = tmp_path / "out" / "pred" / "ag2"
    info = json.loads((d / "index.json").read_text())
    assert info["calls"] == 3 and info["channels_imputed_this_run"] == 2      # MAX|K562, imputed, twice
    rows = VB.asb_rows(d, table).sort("pos", "channels")
    # the flank (192) covers 4 bins, CTCF doubles in the variant's: log2 (5 + eps) / (4 + eps)
    ctcf = rows.filter(pl.col("pos") == 100_000)["pred"].to_numpy()
    assert len(ctcf) == 2 and np.allclose(ctcf, np.log2((5 + VB.EPS) / (4 + VB.EPS)))
    assert rows.filter(pl.col("pos") == 300_000)["pred"].to_numpy()[0] == 0.0
    ref = np.load(d / "ref.npy")
    assert np.isnan(ref[:, IDS.index("GATA1|K562")]).all()                    # not predicted: NaN
    # a rerun calls nothing again
    again = Fake()
    AG2.run(tmp_path / "out", ours, like, label="ag2", ag_dir=ag_dir, client=again, workers=1)
    assert again.calls == [] and np.allclose(np.load(d / "ref.npy"), ref, equal_nan=True)
    # a condition the API refuses is recorded, its rows drop out, and a rerun does not ask again
    class Refuses(Fake):
        def predict_variant(self, iv, var, requested_outputs, condition):
            if condition == "EFO:H":
                self.calls.append((iv.chromosome, iv.start, iv.end, var.position, condition))
                raise RuntimeError('status = StatusCode.INVALID_ARGUMENT details = "Unsupported condition"')
            return super().predict_variant(iv, var, requested_outputs, condition)

    r = Refuses()
    AG2.run(tmp_path / "out", ours, like, label="ag2r", ag_dir=ag_dir, client=r, workers=1)
    assert [c[4] for c in r.calls].count("EFO:H") == 1
    d = tmp_path / "out" / "pred" / "ag2r"
    assert json.loads((d / "index.json").read_text())["conditions_unsupported"] == ["EFO:H"]
    assert VB.asb_rows(d, table).height == 2                                  # the HepG2 row has no prediction
    r2 = Refuses()
    AG2.run(tmp_path / "out", ours, like, label="ag2r", ag_dir=ag_dir, client=r2, workers=1)
    assert r2.calls == [] and json.loads((d / "index.json").read_text())["conditions_unsupported"] == ["EFO:H"]


class FakeTracks:
    """AlphaGenome 2's DNASE (two tracks, 1 bp) and SPLICE_SITES (donor/acceptor per strand plus padding, 1 bp, as
    probabilities) for any condition; the alternative allele raises both at the variant's base."""

    def __init__(self):
        self.calls = []

    def predict_variant(self, iv, var, requested_outputs, condition):
        self.calls.append((var.position, condition))
        n, at = iv.end - iv.start, var.position - 1 - iv.start
        kind = requested_outputs[0].name
        if kind == "DNASE":
            meta = pd.DataFrame(dict(name=["p", "s"], strand=[".", "."]))
            ref = np.ones((n, 2), np.float32)
        else:
            meta = pd.DataFrame(dict(name=[f"{condition}_donor", f"{condition}_acceptor", f"{condition}_donor",
                                           f"{condition}_acceptor", "Padding"], strand=["+", "+", "-", "-", "."]))
            ref = np.full((n, 5), 0.01, np.float32)
        alt = ref.copy()
        alt[at] = 0.5 if kind != "DNASE" else 3.0
        mk = lambda v: SimpleNamespace(**{kind.lower(): SimpleNamespace(values=v, resolution=1, metadata=meta)})
        return SimpleNamespace(reference=mk(ref), alternate=mk(alt))


def test_dnase_by_cell_and_splice_in_the_assays_cell(tmp_path):
    ag_dir = tmp_path / "ag"
    (ag_dir / "meta").mkdir(parents=True)
    pl.DataFrame(dict(output_type=["DNASE"] * 3, biosample_name=["H9", "K562", "neural progenitor cell"],
                      ontology_curie=["EFO:H9", "EFO:K", "CL:NP"])).write_parquet(ag_dir / "meta" / "ag_human_tracks.parquet")
    store = tmp_path / "dn"
    store.mkdir()
    ids = ["E1", "E2", "E3"]
    (store / "binned.json").write_text(json.dumps(dict(ids=ids, tracks=[dict(biosample="H9"), dict(biosample="K562"),
                                                                       dict(biosample="neural progenitor cell")])))
    v = pl.DataFrame(dict(chrom=["chr1", "chr1"], pos=[100_000, 200_000], ref=["A", "C"], alt=["G", "T"],
                          half=[50, 20], centre=[100_010, 200_000]))
    v.write_parquet(tmp_path / "v.parquet")
    ag1 = tmp_path / "ag1"
    ag1.mkdir()
    pl.DataFrame(dict(site=[0, 1], chrom=["chr1", "chr1"], pos=[100_000, 200_000], ref=["A", "C"], alt=["G", "T"],
                      read=[100_010, 200_000])).write_parquet(ag1 / "sites.parquet")
    (ag1 / "index.json").write_text(json.dumps(dict(ids=ids, store=str(store), context=131072, edge=4096, flank=192,
                                                    read_col="centre", where="", variants=str(tmp_path / "v.parquet"))))
    f = FakeTracks()
    AG2.run(tmp_path / "out", ag1, ag1, label="dn", ag_dir=ag_dir, client=f, workers=1, head="dnase196b",
            cells="^H9$|neural progenitor")
    assert sorted(c[1] for c in f.calls) == ["CL:NP", "CL:NP", "EFO:H9", "EFO:H9"]      # K562 not called
    d = tmp_path / "out" / "pred" / "dn"
    ref, alt = np.load(d / "ref.npy"), np.load(d / "alt.npy")
    assert np.isnan(ref[:, 1]).all() and np.allclose(ref[:, [0, 2]], 4 * 128)       # flank 192 around the read: 4 bins
    assert np.allclose(alt[:, [0, 2]], 4 * 128 + 2)                                   # one base 1 -> 3
    # splice: one call per site, in the assay's cell; a per-site flank column; logits, the highest over the flank
    sp = tmp_path / "sp1"
    sp.mkdir()
    sids = ["donor_plus", "acceptor_plus", "donor_minus", "acceptor_minus"]
    pl.DataFrame(dict(site=[0, 1], chrom=["chr1", "chr1"], pos=[100_000, 200_000], ref=["A", "C"], alt=["G", "T"],
                      read=[100_000, 200_000])).write_parquet(sp / "sites.parquet")
    (sp / "index.json").write_text(json.dumps(dict(ids=sids, store=str(sp), context=131072, edge=4096, flank=0,
                                                   flank_col="half", where="", variants=str(tmp_path / "v.parquet"))))
    f = FakeTracks()
    AG2.run(tmp_path / "out", sp, sp, label="sp", ag_dir=ag_dir, client=f, workers=1, head="splice",
            condition="EFO:HEK")
    assert [c[1] for c in f.calls] == ["EFO:HEK", "EFO:HEK"]
    d = tmp_path / "out" / "pred" / "sp"
    logit = lambda p: np.log(p / (1 - p))
    assert np.allclose(np.load(d / "ref.npy"), logit(0.01), atol=1e-4)
    assert np.allclose(np.load(d / "alt.npy"), logit(0.5), atol=1e-4)
    assert json.loads((d / "index.json").read_text())["flank_col"] == "half"


def test_the_store_of_calls_spares_the_api_and_gives_the_same_numbers(tmp_path):
    """With a store of calls, a second label (another read-out of the same calls) asks the API nothing and reads
    the same numbers as a run without the store; a quota refusal is waited out, not lost."""
    assert AG2.window_kept(1000, 192, 2048, 128, 131072) == (0, 24)
    assert AG2.window_kept(70000, 192, 256, 1, 131072) == (69504, 70528)      # flank + two bins, on the 128 grid
    ag_dir = tmp_path / "ag"
    (ag_dir / "meta").mkdir(parents=True)
    pl.DataFrame(dict(output_type=["CHIP_TF"] * 2, biosample_name=["K562", "HepG2"],
                      ontology_curie=["EFO:K", "EFO:H"])).write_parquet(ag_dir / "meta" / "ag_human_tracks.parquet")
    store = tmp_path / "store"
    store.mkdir()
    (store / "binned.json").write_text(json.dumps(dict(ids=IDS, tracks=TRACKS)))
    table = pl.DataFrame(dict(chrom=["chr1", "chr1"], pos=[100_000, 300_000], ref=["A", "C"], alt=["G", "T"],
                              match=["tf_cell"] * 2, channels=[["CTCF|K562"], ["MAX|K562"]], side=["alt", "ref"]))
    table.write_parquet(tmp_path / "v.parquet")
    ours = tmp_path / "ours"
    ours.mkdir()
    pl.DataFrame(dict(site=[0, 1], chrom=["chr1", "chr1"], pos=[100_000, 300_000], ref=["A", "C"], alt=["G", "T"],
                      read=[100_000, 300_000])).write_parquet(ours / "sites.parquet")
    (ours / "index.json").write_text(json.dumps(dict(context=131072, edge=4096, flank=192, where="match='tf_cell'",
                                                     variants=str(tmp_path / "v.parquet"))))
    like = tmp_path / "ag1"
    like.mkdir()
    (like / "index.json").write_text(json.dumps(dict(ids=IDS, store=str(store))))
    kw = dict(ag_dir=ag_dir, workers=1)
    AG2.run(tmp_path / "out", ours, like, label="plain", client=Fake(), **kw)

    class Quota(Fake):
        def predict_variant(self, iv, var, requested_outputs, condition):
            if not self.calls:
                self.calls.append("refused")
                raise RuntimeError("status = StatusCode.RESOURCE_EXHAUSTED details = Quota exceeded")
            return super().predict_variant(iv, var, requested_outputs, condition)

    q = Quota()
    AG2.run(tmp_path / "out", ours, like, label="a", client=q, calls_dir=tmp_path / "calls", quota_wait=0.01, **kw)
    assert len(q.calls) == 3                                                   # the refusal, then both calls
    d = tmp_path / "out" / "pred"
    info = json.loads((d / "a" / "index.json").read_text())
    assert info["quota_waits_this_run"] == 1 and info["failed_this_run"] == 0
    for f in ("ref.npy", "alt.npy"):
        assert np.allclose(np.load(d / "a" / f), np.load(d / "plain" / f), equal_nan=True)
    assert len(list((tmp_path / "calls").rglob("*.npz"))) == 2
    z = np.load(next((tmp_path / "calls").rglob("*.npz")))
    assert z["ref"].shape == (33, 2) and int(z["resolution"]) == 128           # 2048 bp each side, not 1,024 bins
    again = Fake()
    AG2.run(tmp_path / "out", ours, like, label="b", client=again, calls_dir=tmp_path / "calls", **kw)
    assert again.calls == [] and json.loads((d / "b" / "index.json").read_text())["from_calls_dir_this_run"] == 2
    assert np.allclose(np.load(d / "b" / "alt.npy"), np.load(d / "plain" / "alt.npy"), equal_nan=True)
    assert AG2.Pace(0).wait() is None
    p, t0 = AG2.Pace(600), __import__("time").time()
    for _ in range(3):
        p.wait()
    assert __import__("time").time() - t0 >= 0.19                              # 0.1 s apart


def test_a_cache_is_for_one_plan_and_metrics_skip_what_was_not_scored(tmp_path):
    """Review of 11 Dec: the read-out cache is keyed by site number, so a label rerun on other sites is refused; the
    store of calls takes four writers at once; a metric never ranks a missing score, and ties do not depend on the
    rows' order."""
    import pytest
    import typer

    ag_dir = tmp_path / "ag"
    (ag_dir / "meta").mkdir(parents=True)
    pl.DataFrame(dict(output_type=["CHIP_TF"], biosample_name=["K562"], ontology_curie=["EFO:K"])).write_parquet(
        ag_dir / "meta" / "ag_human_tracks.parquet")
    store = tmp_path / "store"
    store.mkdir()
    (store / "binned.json").write_text(json.dumps(dict(ids=IDS, tracks=TRACKS)))
    n = 12
    pos = [100_000 + 5_000 * i for i in range(n)]
    table = pl.DataFrame(dict(chrom=["chr1"] * n, pos=pos, ref=["A"] * n, alt=["G"] * n, match=["tf_cell"] * n,
                              channels=[["CTCF|K562"]] * n, side=["alt"] * n))
    table.write_parquet(tmp_path / "v.parquet")
    like = tmp_path / "ag1"
    like.mkdir()
    (like / "index.json").write_text(json.dumps(dict(ids=IDS, store=str(store))))

    def sites_from(name, keep):
        d = tmp_path / name
        d.mkdir()
        pl.DataFrame(dict(site=list(range(len(keep))), chrom=["chr1"] * len(keep), pos=keep, ref=["A"] * len(keep),
                          alt=["G"] * len(keep), read=keep)).write_parquet(d / "sites.parquet")
        (d / "index.json").write_text(json.dumps(dict(context=131072, edge=4096, flank=192, where="",
                                                      variants=str(tmp_path / "v.parquet"))))
        return d

    full, fewer = sites_from("full", pos), sites_from("fewer", pos[1:])
    f = Fake()
    AG2.run(tmp_path / "out", full, like, label="x", ag_dir=ag_dir, client=f, workers=4, calls_dir=tmp_path / "calls")
    assert len(f.calls) == n and len(list((tmp_path / "calls").rglob("*.npz"))) == n
    assert not list((tmp_path / "calls").rglob("*.tmp*"))
    info = json.loads((tmp_path / "out" / "pred" / "x" / "index.json").read_text())
    assert info["complete"] and info["calls_without_an_answer"] == 0
    with pytest.raises(typer.BadParameter):                                   # site numbers would shift by one
        AG2.run(tmp_path / "out", fewer, like, label="x", ag_dir=ag_dir, client=Fake(), workers=1)
    again = Fake()                                                             # another label: from the store of calls
    AG2.run(tmp_path / "out", fewer, like, label="y", ag_dir=ag_dir, client=again, workers=4, calls_dir=tmp_path / "calls")
    assert again.calls == []

    class BadRequest(Fake):                                                    # an invalid request is not a cell type
        def predict_variant(self, iv, var, requested_outputs, condition):
            raise RuntimeError("status = StatusCode.INVALID_ARGUMENT details = interval out of bounds")

    AG2.run(tmp_path / "out", full, like, label="z", ag_dir=ag_dir, client=BadRequest(), workers=1)
    info = json.loads((tmp_path / "out" / "pred" / "z" / "index.json").read_text())
    assert info["conditions_unsupported"] == [] and info["calls_without_an_answer"] == n and not info["complete"]

    nan = np.nan
    y = np.array([1, 0, 1, 0, 1, 0])
    s = np.array([3.0, 1.0, 2.0, 0.5, nan, nan])
    assert VB.auroc(s, y) == VB.auroc(s[:4], y[:4]) == 1.0
    assert np.isnan(VB.auroc(np.full(6, nan), y))
    assert np.isnan(VB.spearman(np.zeros(3), np.array([1.0, 2.0, 3.0])))       # a constant has no rank order
    assert np.isclose(VB.spearman(np.array([1.0, 2.0, 3.0, nan]), np.array([2.0, 4.0, 9.0, 1.0])), 1.0)
    assert VB.ap(np.array([1.0, 1.0]), np.array([1, 0])) == VB.ap(np.array([1.0, 1.0]), np.array([0, 1])) == 0.5
    assert np.isclose(VB.ap(np.array([3.0, 2.0, 1.0, nan]), np.array([1, 0, 1, 1])), (1 + 2 / 3) / 2)
    assert np.allclose(VB.nanmean_rows(np.array([[1.0, nan], [nan, nan]])), [1.0, nan], equal_nan=True)
