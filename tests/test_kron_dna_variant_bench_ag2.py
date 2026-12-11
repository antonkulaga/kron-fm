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
