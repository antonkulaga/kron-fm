"""tissue_vocab.py: every tissue name our channels carry, gathered across both store trees."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "tissue_vocab", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "tissue_vocab.py")
TV = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TV)


def test_the_assay_suffix_comes_off_an_ntv3_description():
    assert TV.strip_assay("spleen_gene_expression") == "spleen"
    assert TV.strip_assay("cd8_chromatin_accessibility") == "cd8"
    assert TV.strip_assay("rumen_epithelial_cells_chromatin_accessibility") == "rumen_epithelial_cells"
    assert TV.strip_assay("left_lung_lobe_gene_expression") == "left_lung_lobe"


def test_a_description_with_no_known_suffix_is_left_alone_so_it_shows_up():
    assert TV.strip_assay("embryo_day_14_elongating") == "embryo_day_14_elongating"
    assert TV.strip_assay("") == "" and TV.strip_assay(None) == ""


def test_the_fold_gathers_the_spellings_of_one_tissue():
    for a, b in (("Spleen", "spleen"), ("Heart - Left Ventricle", "heart left ventricle"),
                 ("spleen", "spleen_gene_expression".replace("_gene_expression", ""))):
        assert TV.fold(a) == TV.fold(b), (a, b)
    assert TV.fold("liver") != TV.fold("lung")


def write_tracks(root: Path, genome: str, store: str, tracks: list[dict]) -> None:
    d = root / genome / store
    d.mkdir(parents=True)
    (d / "binned.json").write_text(json.dumps(dict(ids=[str(k) for k in range(len(tracks))], tracks=tracks)))


def write_ntv3(root: Path, genome: str, tracks: list[dict]) -> None:
    d = root / genome / "ntv3"
    d.mkdir(parents=True)
    (d / "tracks.json").write_text(json.dumps(dict(tracks=tracks)))


def test_both_trees_are_read_and_one_tissue_gathers_across_them(tmp_path):
    t, g = tmp_path / "tracks", tmp_path / "genome"
    write_tracks(t, "hg38", "dnase", [dict(assay="DNase-seq", biosample="Spleen"),
                                      dict(assay="DNase-seq", biosample="spleen"),
                                      dict(assay="DNase-seq", biosample="Liver")])
    write_ntv3(g, "ntv3_cattle", [dict(assay="RNA-seq", description="spleen_gene_expression"),
                                  dict(assay="ATAC-seq", description="rumen_chromatin_accessibility")])
    rows = TV.from_tracks_tree(t) + TV.from_ntv3_tree(g)
    assert len(rows) == 5
    vocab = {r["key"]: r for r in TV.vocabulary(rows)}
    assert vocab["spleen"]["channels"] == 3                    # two spellings in hg38 plus cattle's
    assert vocab["spleen"]["n_spellings"] == 2                 # "Spleen" and "spleen"; cattle folds onto one
    assert vocab["spleen"]["n_genomes"] == 2 and vocab["spleen"]["sources"] == "ntv3 tracks"
    assert vocab["liver"]["channels"] == 1 and vocab["rumen"]["n_genomes"] == 1


def test_a_channel_with_no_name_is_counted_and_not_made_into_a_tissue(tmp_path):
    t, g = tmp_path / "tracks", tmp_path / "genome"
    write_tracks(t, "hg38", "x", [dict(assay="DNase-seq", biosample=""), dict(assay="DNase-seq", biosample="Liver")])
    g.mkdir()
    oj, oc = tmp_path / "o.json", tmp_path / "o.csv"
    TV.main([str(t), str(g), str(oc), str(oj)])
    j = json.loads(oj.read_text())
    assert j["channels"] == 2 and j["channels_named"] == 1 and j["channels_unnamed"] == 1
    assert j["distinct_names"] == 1
    assert [r["key"] for r in csv.DictReader(open(oc))] == ["liver"]


def test_the_counts_in_the_record_match_the_rows_written(tmp_path):
    t, g = tmp_path / "tracks", tmp_path / "genome"
    write_tracks(t, "hg38", "a", [dict(assay="DNase-seq", biosample="Spleen")])
    write_tracks(t, "mm39", "a", [dict(assay="DNase-seq", biosample="spleen")])
    write_ntv3(g, "ntv3_rat", [dict(assay="RNA-seq", description="liver_gene_expression")])
    oj, oc = tmp_path / "o.json", tmp_path / "o.csv"
    TV.main([str(t), str(g), str(oc), str(oj)])
    j, rows = json.loads(oj.read_text()), list(csv.DictReader(open(oc)))
    assert j["distinct_names"] == len(rows) == 2
    assert j["names_spelled_more_than_one_way"] == 1          # Spleen / spleen
    assert j["names_in_more_than_one_genome"] == 1            # spleen, in hg38 and mm39
    assert sum(int(r["channels"]) for r in rows) == j["channels_named"] == 3
