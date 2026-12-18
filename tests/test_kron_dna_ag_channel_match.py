"""ag_channel_match.py: our assays mapped to AlphaGenome's output types, ChIP matched by factor or mark, and the
count per head of channels that have a counterpart."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "ag_channel_match", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "ag_channel_match.py")
AM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AM)

AG = [dict(index_in_output=0, output_type="DNASE", biosample_name="K562", transcription_factor=None, histone_mark=None),
      dict(index_in_output=1, output_type="CHIP_TF", biosample_name="K562", transcription_factor="CTCF", histone_mark=None),
      dict(index_in_output=2, output_type="CHIP_HISTONE", biosample_name="K562", transcription_factor=None, histone_mark="H3K27ac"),
      dict(index_in_output=3, output_type="CHIP_HISTONE", biosample_name="HepG2", transcription_factor=None, histone_mark="H3K27ac"),
      dict(index_in_output=4, output_type="RNA_SEQ", biosample_name="K562", transcription_factor=None, histone_mark=None),
      dict(index_in_output=5, output_type="RNA_SEQ", biosample_name="K562", transcription_factor=None, histone_mark=None)]


def test_an_assay_and_target_choose_the_output_type():
    assert AM.kind_of("DNase-seq", "") == "DNASE" and AM.kind_of("ATAC-seq", "") == "ATAC"
    assert AM.kind_of("ChIP-seq", "H3K27ac") == "CHIP_HISTONE" and AM.kind_of("ChIP-seq", "CTCF") == "CHIP_TF"
    assert AM.kind_of("ChIP-seq", "") == AM.UNKNOWN                 # a ChIP track with no target names no output
    assert AM.kind_of("eCLIP", "SLTM") is None and AM.kind_of("WGBS", "") is None   # AlphaGenome 1 has no such output
    assert AM.kind_of("RAMPAGE", "") is None                        # nor for this one
    assert AM.kind_of("total RNA-seq", "") == "RNA_SEQ"
    assert AM.kind_of("an assay our table lacks", "") == AM.UNKNOWN  # not read as AlphaGenome having none


def test_channels_match_by_biosample_and_factor_and_are_counted_per_head():
    store = dict(ids=["a", "b", "c", "d", "e"], tracks=[
        dict(assay="DNase-seq", biosample="K562", target=""),        # matches track 0
        dict(assay="ChIP-seq", biosample="K562", target="CTCF"),     # matches track 1 by factor
        dict(assay="ChIP-seq", biosample="K562", target="H3K4me3"),  # same biosample, another mark: no match
        dict(assay="RNA-seq", biosample="K562", target=""),          # two tracks
        dict(assay="eCLIP", biosample="K562", target="SLTM")])       # AlphaGenome has no eCLIP
    rows = AM.match_store(store, AM.ag_index(AG))
    assert [r["ag_tracks"] for r in rows] == [[0], [1], [], [4, 5], []]
    s = AM.summary(dict(h=rows))["h"]
    assert s == dict(channels=5, matched=3, ag_tracks_used=4,
                     by_kind={"CHIP_HISTONE": dict(channels=1, matched=0), "CHIP_TF": dict(channels=1, matched=1),
                              "DNASE": dict(channels=1, matched=1), "None": dict(channels=1, matched=0),
                              "RNA_SEQ": dict(channels=1, matched=1)})
