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


def ag(i, kind, bio, strand, title=""):
    return {"index_in_output": i, "output_type": kind, "biosample_name": bio, "transcription_factor": None,
            "histone_mark": None, "strand": strand, "Assay title": title}


STRANDED = [ag(0, "PROCAP", "A673", "+", "PRO-cap"), ag(6, "PROCAP", "A673", "-", "PRO-cap"),
            ag(10, "RNA_SEQ", "ureter", "+", "total RNA-seq"), ag(11, "RNA_SEQ", "ureter", "-", "total RNA-seq"),
            ag(12, "RNA_SEQ", "ureter", "+", "polyA plus RNA-seq"), ag(13, "RNA_SEQ", "ureter", "-", "polyA plus RNA-seq"),
            ag(14, "RNA_SEQ", "ureter", ".", "polyA plus RNA-seq"),
            ag(20, "RNA_SEQ", "liver", "+", "total RNA-seq"), ag(21, "RNA_SEQ", "liver", "-", "total RNA-seq"),
            ag(30, "ATAC", "liver", ".", "ATAC-seq"), ag(40, "CAGE", "liver", "+", "hCAGE"), ag(41, "CAGE", "liver", "-", "hCAGE")]
PAIRS = "stranded pairs by channel id (_P plus, _M minus)"


def test_a_strand_specific_channel_takes_only_the_tracks_of_its_own_strand():
    """The defect of 20 Dec 2026. Each strand channel was handed AlphaGenome's plus and minus tracks together and
    scored against their average: 0.709 by strand and 0.559 averaged on the narrow panel's ten PRO-cap tracks."""
    store = dict(strand=PAIRS, ids=["E1_P", "E1_M"], tracks=[dict(assay="PRO-cap", biosample="A673")] * 2)
    rows = AM.match_store(store, AM.ag_index(STRANDED))
    assert [r["ag_tracks"] for r in rows] == [[0], [6]]
    assert [r["strand"] for r in rows] == ["+", "-"] and [r["ag_strands"] for r in rows] == ["+", "-"]
    assert all(r["match"] == "same strand" for r in rows)


def test_an_assay_title_both_sides_name_is_matched_and_a_bare_one_takes_both():
    store = dict(strand=PAIRS, ids=["T_P", "A_M", "R_P"], tracks=[
        dict(assay="total RNA-seq", biosample="ureter"), dict(assay="polyA plus RNA-seq", biosample="ureter"),
        dict(assay="RNA-seq", biosample="ureter")])
    rows = AM.match_store(store, AM.ag_index(STRANDED))
    assert [r["ag_tracks"] for r in rows] == [[10], [13], [10, 12]]
    assert rows[0]["match"] == "same strand, same title" and rows[2]["match"] == "same strand, titles mixed"
    assert rows[2]["ag_titles"] == ["polya plus rna-seq", "total rna-seq"]
    none = AM.match_store(dict(strand=PAIRS, ids=["A_P"], tracks=[dict(assay="polyA plus RNA-seq", biosample="liver")]),
                          AM.ag_index(STRANDED))[0]
    assert none["ag_tracks"] == [] and none["match"] == "no track of this assay title"


def test_an_unstranded_channel_takes_unstranded_tracks_or_failing_those_both_strands():
    store = dict(strand="unstranded", ids=["a", "b", "c"], tracks=[
        dict(assay="ATAC-seq", biosample="liver"), dict(assay="RNA-seq", biosample="ureter"),
        dict(assay="CAGE", biosample="liver")])
    rows = AM.match_store(store, AM.ag_index(STRANDED))
    assert [r["ag_tracks"] for r in rows] == [[30], [14], [40, 41]]
    assert rows[2]["match"] == "both strands for an unstranded channel"


def test_a_store_that_declares_no_strand_gets_no_match_where_the_tracks_differ_in_strand():
    store = dict(ids=["x_P", "y"], tracks=[dict(assay="PRO-cap", biosample="A673"), dict(assay="ATAC-seq", biosample="liver")])
    rows = AM.match_store(store, AM.ag_index(STRANDED))
    assert rows[0]["ag_tracks"] == [] and rows[0]["match"] == "strand not declared by the store"
    assert rows[1]["ag_tracks"] == [30]                              # one strand offered: nothing to guess


def test_a_strand_declaration_it_does_not_know_and_a_pair_id_with_no_strand_are_refused():
    import pytest
    with pytest.raises(ValueError, match="neither _P nor _M"):
        AM.strand_of(dict(strand=PAIRS), "ENCSR000AAA")
    with pytest.raises(ValueError, match="not known here"):
        AM.strand_of(dict(strand="first read strand"), "x_P")
    assert AM.strand_of({}, "x_P") is None and AM.strand_of(dict(strand="unstranded"), "x_P") == "."
    with pytest.raises(ValueError, match="strand"):
        AM.ag_index([ag(0, "CAGE", "liver", "plus")])


def test_by_condition_a_channel_is_matched_like_for_like_and_only_where_it_is_a_measurement():
    ag = [dict(index_in_output=0, output_type="CHIP_TF", biosample_name="K562", transcription_factor="ATF1", histone_mark=None,
               genetically_modified="false"),
          dict(index_in_output=1, output_type="CHIP_TF", biosample_name="K562", transcription_factor="ATF1", histone_mark=None,
               genetically_modified="true"),
          dict(index_in_output=2, output_type="CHIP_TF", biosample_name="HepG2", transcription_factor="ATF3", histone_mark=None,
               genetically_modified="true"),
          dict(index_in_output=3, output_type="DNASE", biosample_name="H9", transcription_factor=None, histone_mark=None,
               genetically_modified="false"),
          dict(index_in_output=4, output_type="DNASE", biosample_name="aorta", transcription_factor=None, histone_mark=None)]
    chip = lambda cell, factor: dict(assay="ChIP-seq", biosample=cell, target=factor)
    store = dict(strand="unstranded", ids=["plain", "tagged", "atf3", "h9", "treated", "imputed", "aorta", "lost"],
                 tracks=[chip("K562", "ATF1"), chip("K562", "ATF1"), chip("HepG2", "ATF3"),
                         dict(assay="DNase-seq", biosample="H9", target=""), dict(assay="DNase-seq", biosample="H9", target=""),
                         dict(assay="DNase-seq", biosample="aorta", target=""), dict(assay="DNase-seq", biosample="aorta", target=""),
                         dict(assay="DNase-seq", biosample="aorta", target="")])
    s = lambda **kw: dict(dict(measured="yes", condition="", treatment="", disease="", genetic_modification=""), **kw)
    samples = dict(plain=s(), tagged=s(genetic_modification="insertion", condition="modified: insertion"), atf3=s(),
                   h9=s(genetic_modification="insertion", condition="modified: insertion"),
                   treated=s(treatment="estradiol", condition="treated: estradiol"),
                   imputed=s(measured="no: predicted by avocado"), aorta=s())
    rows = {r["id"]: r for r in AM.match_store(store, AM.ag_index(ag), samples)}
    assert rows["plain"]["ag_tracks"] == [0] and rows["tagged"]["ag_tracks"] == [1]     # each its own kind of track
    assert rows["plain"]["condition_match"] == "no condition on either side, AlphaGenome's other tracks left out"
    assert rows["tagged"]["condition_match"].startswith("modified on both sides") and rows["tagged"]["condition"] == "modified: insertion"
    assert rows["atf3"]["ag_tracks"] == [] and rows["atf3"]["condition_match"] == "unmodified here, modified in AlphaGenome"
    assert rows["h9"]["ag_tracks"] == [] and rows["h9"]["condition_match"] == "modified here, unmodified in AlphaGenome"
    assert rows["treated"]["ag_tracks"] == [] and rows["treated"]["condition_match"].startswith("treated or diseased")
    assert rows["imputed"]["ag_tracks"] == [] and rows["imputed"]["condition_match"] == "no measurement (no: predicted by avocado)"
    assert rows["aorta"]["ag_tracks"] == [4] and rows["aorta"]["condition_match"] == "no condition on either side"
    assert rows["lost"]["ag_tracks"] == [] and rows["lost"]["condition_match"] == "no sample entry for this channel"
    plain = {r["id"]: r for r in AM.match_store(store, AM.ag_index(ag))}                # without samples: as before
    assert plain["plain"]["ag_tracks"] == [0, 1] and "condition_match" not in plain["plain"] and plain["imputed"]["ag_tracks"] == [4]
