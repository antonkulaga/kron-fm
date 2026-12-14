"""genes_panel.py: a baseline counts for a species only on our windows and answer key; means over shared species."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "genes_panel", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "genes_panel.py")
GP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(GP)


def ours(d, genic, exon, annotated, windows=96):
    d.mkdir(parents=True, exist_ok=True)
    (d / "m.genes.json").write_text(json.dumps(dict(n_windows=windows, annotations=dict(refseq=dict(
        genic_f1=genic, cds_exon_variants=dict(hmm=dict(isoforms=dict(f1=exon, annotated=annotated))))))))


def base(d, name, genic, exon, annotated, windows="96"):
    (d / f"{name}.projected.json").write_text(json.dumps(dict(genic_f1=genic, windows=windows,
                                                              isoforms=dict(f1=exon, annotated=annotated))))


def test_only_species_on_one_panel_enter_the_mean(tmp_path):
    a, b, c = tmp_path / "spA", tmp_path / "spB", tmp_path / "spC"
    ours(a, .8, .6, 100); base(a, "tiberius-x", .7, .9, 100); base(a, "miniprot-v", .75, .8, 100)
    ours(b, .6, .4, 50); base(b, "tiberius-y", .5, .7, 50); base(b, "miniprot-v", .9, .9, 49)   # another answer key
    ours(c, .5, .5, 10); base(c, "miniprot-v", .5, .5, 10)                                      # no gene finder here
    (tmp_path / "spD").mkdir()                                                                 # not scored by us
    GP.main([str(tmp_path / "o.json"), str(tmp_path / "o.md"), "--ours", "m", "--decoder", "hmm",
             "--baseline", "tiberius=tiberius-*.projected.json", "--baseline", "miniprot=miniprot-*.projected.json",
             str(a), str(b), str(c), str(tmp_path / "spD")])
    r = json.loads((tmp_path / "o.json").read_text())
    assert set(r["species"]) == {"spA", "spB", "spC"} and r["mean"]["species"] == ["spA"]
    assert r["species"]["spB"]["miniprot"]["same_panel"] is False and "tiberius" not in r["species"]["spC"]
    assert abs(r["mean"]["ours"]["exon_f1"] - .6) < 1e-9 and abs(r["mean"]["tiberius"]["genic_f1"] - .7) < 1e-9
    md = (tmp_path / "o.md").read_text()
    assert "other panel" in md and "| **mean of 1** |" in md and "0.800 / 0.600" in md
    assert GP.means(r["species"], ["ours", "miniprot"])["species"] == ["spA", "spC"]
