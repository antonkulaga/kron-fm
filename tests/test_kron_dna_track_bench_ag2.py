"""track_bench_ag2.py: calls are planned per biosample term, a track takes the returned columns of its strand, mark
and assay (observed before imputed), and an output is cut to the window's 128-base bins."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "track_bench_ag2", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "track_bench_ag2.py")
T2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T2)


def test_calls_are_planned_per_term_with_the_outputs_its_tracks_need():
    m = [dict(channel="0", ag_output_type="ATAC", ag_ontology_curie="CL:1", ag_strand=".", ag_histone_mark="", ag_assay_title="ATAC-seq"),
         dict(channel="5", ag_output_type="CHIP_HISTONE", ag_ontology_curie="CL:1", ag_strand=".", ag_histone_mark="H3K27ac", ag_assay_title="Histone ChIP-seq"),
         dict(channel="9", ag_output_type="PROCAP", ag_ontology_curie="EFO:2", ag_strand="-", ag_histone_mark="", ag_assay_title="PRO-cap"),
         dict(channel="19", ag_output_type="", ag_ontology_curie="", ag_strand="", ag_histone_mark="", ag_assay_title="")]
    p = T2.plan(m)
    assert set(p) == {"CL:1", "EFO:2"} and set(p["CL:1"]) == {"ATAC", "CHIP_HISTONE"}
    assert p["CL:1"]["CHIP_HISTONE"] == [(5, ".", "H3K27ac", "Histone ChIP-seq")] and p["EFO:2"]["PROCAP"][0][:2] == (9, "-")


def test_a_track_takes_its_strand_mark_and_assay_and_observed_before_imputed():
    meta = [dict(name="a", strand="+", histone_mark=None, **{"Assay title": "polyA plus RNA-seq"}, data_source="encode"),
            dict(name="b", strand="-", histone_mark=None, **{"Assay title": "polyA plus RNA-seq"}, data_source="encode"),
            dict(name="c", strand="-", histone_mark=None, **{"Assay title": "total RNA-seq"}, data_source="encode"),
            dict(name="d imputed", strand="-", histone_mark=None, **{"Assay title": "polyA plus RNA-seq"}, data_source="imputed"),
            dict(name="e", strand=".", histone_mark="H3K4me1", **{"Assay title": "Histone ChIP-seq"}, data_source="encode"),
            dict(name="f", strand=".", histone_mark="H3K27ac", **{"Assay title": "Histone ChIP-seq"}, data_source="encode")]
    assert T2.pick(meta, "-", "", "polyA plus RNA-seq") == [1]
    assert T2.pick(meta, ".", "H3K27ac", "Histone ChIP-seq") == [5]
    assert T2.pick(meta, "+", "", "total RNA-seq") == []
    assert T2.pick([meta[3]], "-", "", "polyA plus RNA-seq") == [0]          # only an imputed one: taken


def test_an_output_is_cut_to_the_windows_bins():
    res, lo = 32, 256
    v = np.arange((lo + T2.WIN + 256) // res, dtype=np.float64)[:, None] * np.ones((1, 2))
    b = T2.bins_of(v, res, lo)
    assert b.shape == (1024, 2) and b[0, 0] == np.mean(np.arange(8, 12)) and b[-1, 1] == np.mean(np.arange(8 + 4092, 8 + 4096))
    with pytest.raises(ValueError):
        T2.bins_of(v, 48, lo)


def test_a_finer_bin_averages_and_a_coarser_output_is_repeated():
    lo, tracks = 2048, 2
    fine = np.arange((lo * 2 + T2.WIN) * tracks, dtype=np.float64).reshape(-1, tracks)        # one value per base
    b32 = T2.bins_of(fine, 1, lo, 32)
    assert b32.shape == (T2.WIN // 32, tracks)
    assert np.allclose(b32[0], fine[lo:lo + 32].mean(0)) and np.allclose(b32[-1], fine[lo + T2.WIN - 32:lo + T2.WIN].mean(0))
    assert np.allclose(b32.reshape(-1, 4, tracks).mean(1), T2.bins_of(fine, 1, lo, 128))       # 128 is the mean of four
    coarse = np.arange((lo * 2 + T2.WIN) // 128 * tracks, dtype=np.float64).reshape(-1, tracks)  # one value per 128
    r = T2.bins_of(coarse, 128, lo, 32)
    assert r.shape == (T2.WIN // 32, tracks)
    assert np.array_equal(r[::4], coarse[lo // 128:(lo + T2.WIN) // 128]) and np.array_equal(r[1::4], r[::4])
    with pytest.raises(ValueError):
        T2.bins_of(coarse, 128, 32, 32)                 # a start that is not on the coarser grid
