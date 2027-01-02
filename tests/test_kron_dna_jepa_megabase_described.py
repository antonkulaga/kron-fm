"""``jepa_tracks.py train`` after the megabase code (8602698: genomes without tracks on the masked-base term, contact
maps, windows kept by a focus map, sources that share one track encoder by a name in the list, sparse and 0/1
stores) was merged with the described tracks (22ad045: tracks drawn by their descriptions, text vectors, one
shared track encoder and predictor for the described sources).

 - With no describe option, the megabase recipe is the trainer of 8602698, tensor for tensor (its script and its
   ``kron_dna.jtrack`` read from the repository's history).
 - The two together train, save and resume on a list in which a source has stores with rows in the label table
   beside stores without any (gene structure, reading frame), with a KronLSTM track encoder.
 - A track the label table holds out is never drawn, so it is no input and no target, whatever else is on.
 - A shared KronLSTM track encoder shares every learned weight.
 - A reader that loads only the DNA encoder loads it from such a checkpoint.

CPU only: the trainer's own loop (``--device cpu --dtype fp32``) on toy genomes."""
from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from kron_dna import jtrack as J

from test_kron_dna_described_tracks_unseen_species_test import COLUMNS, S  # noqa: F401  (S: the fixture)
from test_kron_dna_jepa_described_tracks import config
from test_kron_dna_jepa_shared_track_model import record_of, said, tensors

MEGABASE = "8602698"                 # the megabase run's code (job 7063352): what "no describe option" must equal
WINDOW, CELL, FINEST, L1, L2 = 8192, 64, 8, 8192 * 12, 8192 * 5  # a packed record starts on 64 bases: no smaller cell
#: the megabase run's recipe (its manifest's record), on a toy model
RECIPE = ["--finest", str(FINEST), "--track-kind", "kronlstm", "--pred-kind", "mlp", "--pred-layers", "0",
          "--stop-target", "--bank", "4", "--focus-draws", "8", "--dna-reg", "0", "--mlm-weight", "1.0",
          "--contact-weight", "0.5"]
TOY = ["--cell", str(CELL), "--window", str(WINDOW), "--batch", "2", "--d-model", "32", "--n-layers", "2",
       "--n-heads", "2", "--head-dim", "16", "--d-z", "6", "--track-width", "16", "--track-layers", "1",
       "--track-heads", "1", "--contact-width", "8", "--dtype", "fp32", "--warmup", "2", "--lr", "0.01",
       "--save-every", "2", "--eval-every", "2", "--log-every", "2", "--eval-windows", "6", "--workers", "1",
       "--keep", ""]


def genome(root: Path, name: str, rng, contigs: list) -> int:
    """A prepared genome: ``contigs`` as ``(chrom, length[, held_out[, circular]])``, laid end to end."""
    import polars as pl

    gd = root / "data" / "interim" / "genome" / name
    gd.mkdir(parents=True)
    total = sum(c[1] for c in contigs)
    rng.integers(0, 4, total).astype(np.uint8).tofile(gd / "bases.u8")
    offs = np.cumsum([0] + [c[1] for c in contigs[:-1]])
    cols = dict(chrom=[c[0] for c in contigs], start=[0] * len(contigs), end=[c[1] for c in contigs],
                offset=[int(o) for o in offs])
    if any(len(c) > 2 for c in contigs):
        cols["held_out"] = [bool(c[2]) if len(c) > 2 else False for c in contigs]
        cols["circular"] = [bool(c[3]) if len(c) > 3 else False for c in contigs]
    pl.DataFrame(cols).write_parquet(gd / "contigs.parquet")
    return total


def binned(root: Path, gname: str, folder: str, ids: list, bin_: int, total: int, rng) -> str:
    sd = root / "tracks" / gname / folder
    sd.mkdir(parents=True)
    bases = np.fromfile(root / "data" / "interim" / "genome" / gname / "bases.u8", dtype=np.uint8)
    cells = total // bin_
    gc = (bases[:cells * bin_].reshape(cells, bin_) >= 2).mean(1)
    sig = np.stack([np.log1p(4 * np.roll(gc, k) + 0.1 * rng.random(cells)) for k in range(len(ids))], 1)
    sig.astype(np.float16).tofile(sd / "log1p.f16")
    sig.astype(np.float16).tofile(sd / "target.f16")
    (sd / "binned.json").write_text(json.dumps(dict(
        ids=ids, cells=cells, bin=bin_, scales=[4.0] * len(ids), nonzero_mean=[1.0] * len(ids),
        assays=["DNase-seq"] * len(ids), total_bases=total, genome=gname)))
    return str(sd)


def labels(root: Path, gname: str, folder: str, ids: list, total: int, rng) -> str:
    """A store of 0/1 labels per base (gene structure, reading frame): kind ``binary``."""
    sd = root / "tracks" / gname / folder
    sd.mkdir(parents=True)
    bits = np.zeros(total, dtype=np.uint8)
    for k in range(len(ids)):
        for a in rng.integers(0, total - 300, 40):
            bits[a:a + 200] |= np.uint8(1 << k)
    bits.tofile(sd / "labels.u8")
    (sd / "labels.json").write_text(json.dumps(dict(
        bits={i: k for k, i in enumerate(ids)}, total_bases=total, genome=gname, dtype="uint8",
        check={i: dict(sites=int(((bits >> k) & 1).sum())) for k, i in enumerate(ids)})))
    return str(sd)


def values(root: Path, gname: str, folder: str, ids: list, bin_: int, total: int, rng) -> str:
    """A value store known on one cell in five, with no constants in its record: the megabase reading (0)."""
    sd = root / "tracks" / gname / folder
    sd.mkdir(parents=True)
    cells = total // bin_
    v = np.full((cells, len(ids)), np.nan, dtype=np.float16)
    v[::5] = rng.normal(1.0, 2.0, (len(v[::5]), len(ids))).astype(np.float16)
    v.tofile(sd / "values.f16")
    (sd / "values.json").write_text(json.dumps(dict(ids=ids, cells=cells, bin=bin_, genome=gname, total_bases=total,
                                                    encoding="float16 per cell, NaN where nothing was measured")))
    return str(sd)


def megabase_toy(tmp_path: Path, monkeypatch, JT) -> list:
    """A list shaped as the megabase run's: ``human`` (two assays with rows in the label table, a value store with
    rows, gene structure and reading frame without any; contact maps; a focus map; chromosomes held out by name),
    ``mouse`` (an assay with rows, gene structure and frame; a split file), two annotated species that share one
    track encoder through ``"shares"``, a genome without tracks, and a store of short records. Writes
    ``megabase.json``, the label table ``labels.tsv`` (one ``human`` and one ``mouse`` track held out) and text
    vectors ``vectors.npz``."""
    import kron_core.blocks
    import polars as pl
    from kron_core.testing import CausalMixer

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    monkeypatch.setenv("KRON_FM_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(JT.G, "LEAN_CONV", JT.G.LEAN_CONV)          # the trainer sets it; the test gives it back
    rng = np.random.default_rng(0)
    specs, rows = [], []

    def describe(source: str, gname: str, key: str, path: str, bin_: int, ids: list, assay: str, held=()):
        for c, t in enumerate(ids):
            rows.append(dict(list_source=source, genome=gname, store_key=key, store=Path(path).name, bin=bin_,
                             channel=c, track=t, masked=int(t in held), assay=assay, target="", strand="",
                             biosample_term=f"tissue {c % 3}", biosample_term_id="", do_not_use=""))

    gene_ids, frame_ids = ["exon_plus", "exon_minus", "promoter"], ["frame_plus", "frame_minus"]
    # human: chr1 to train on, chr2 held out by name
    total = genome(tmp_path, "gh", rng, [("chr1", L1), ("chr2", L2)])
    dn = binned(tmp_path, "gh", "dnase-v1-bin8", [f"DN{i}" for i in range(6)], 8, total, rng)
    ch = binned(tmp_path, "gh", "chip-v1-bin16", [f"CH{i}" for i in range(4)], 16, total, rng)
    rp = values(tmp_path, "gh", "reporter-v1-bin16", ["K562", "HepG2"], 16, total, rng)
    ge = labels(tmp_path, "gh", "gene-structure-v1", gene_ids, total, rng)
    fr = labels(tmp_path, "gh", "gene-frame-v1", frame_ids, total, rng)
    describe("human", "gh", "dnase", dn, 8, [f"DN{i}" for i in range(6)], "DNase-seq", held=("DN4",))
    describe("human", "gh", "chip", ch, 16, [f"CH{i}" for i in range(4)], "ChIP-seq")
    describe("human", "gh", "reporter", rp, 16, ["K562", "HepG2"], "MPRA")
    con = tmp_path / "contacts" / "gh" / "toy-256"
    con.mkdir(parents=True)
    cc = [L1 // 256, L2 // 256]
    (rng.random((sum(cc), 5)) * 2).astype(np.float16).tofile(con / "contacts.f16")
    pl.DataFrame(dict(chrom=["chr1", "chr2"], cells=cc, offset=[0, cc[0]])).write_parquet(con / "chroms.parquet")
    (con / "hic.json").write_text(json.dumps(dict(bin=256, diagonals=5)))
    fm = tmp_path / "focus" / "gh"
    fm.mkdir(parents=True)
    focus = np.zeros((total // 128, 2), dtype=np.uint8)
    focus[20:60, 1] = 255
    focus.tofile(fm / "focus.u8")
    (fm / "focus.json").write_text(json.dumps(dict(genome="gh", bin=128, cells=total // 128,
                                                   columns=["label:promoter", "label:exon"])))
    specs.append(dict(name="human", genome="gh", held_out=["chr2"], finest=FINEST, share=0.4,
                      stores=[f"dnase:{dn}", f"chip:{ch}", f"genes:{ge}", f"frame:{fr}", f"reporter:{rp}"],
                      contacts=[str(con)], focus_map=str(fm), focus_columns=["label:exon"]))

    def split_of(gname: str, total: int) -> str:
        split = np.ones(total, dtype=np.uint8)
        split[WINDOW * 8:] = 4
        f = tmp_path / "tracks" / gname / "split.u8"
        split.tofile(f)
        return str(f)

    total = genome(tmp_path, "gm", rng, [("chr1", L1)])
    dn = binned(tmp_path, "gm", "dnase-v1-bin8", [f"MD{i}" for i in range(4)], 8, total, rng)
    ge = labels(tmp_path, "gm", "gene-structure-v1", gene_ids, total, rng)
    fr = labels(tmp_path, "gm", "gene-frame-v1", frame_ids, total, rng)
    describe("mouse", "gm", "dnase", dn, 8, [f"MD{i}" for i in range(4)], "DNase-seq", held=("MD0",))
    specs.append(dict(name="mouse", genome="gm", split=split_of("gm", total), share=0.2,
                      stores=[f"dnase:{dn}", f"genes:{ge}", f"frame:{fr}"]))
    for sp in ("fly", "bee"):                                   # annotated species: one encoder between them
        total = genome(tmp_path, "g" + sp, rng, [("chr1", L1)])
        ge = labels(tmp_path, "g" + sp, "gene-structure-v1", gene_ids, total, rng)
        fr = labels(tmp_path, "g" + sp, "gene-frame-v1", frame_ids, total, rng)
        specs.append(dict(name=f"{sp}_annotation", genome="g" + sp, split=split_of("g" + sp, total), share=0.1,
                          stores=[f"genes:{ge}", f"frame:{fr}"], shares="annotated-species"))
    genome(tmp_path, "gfish", rng, [("scaffold_1", L1, False), ("scaffold_2", L2, True)])
    specs.append(dict(name="fish", genome="gfish", share=0.1))                       # no track: masked bases
    genome(tmp_path, "gmito", rng, [(f"mt{i}", 1100 + 64 * i, i >= 6, True) for i in range(8)])
    specs.append(dict(name="mitochondria", genome="gmito", records=True, share=0.1))
    (tmp_path / "megabase.json").write_text(json.dumps(specs))
    with open(tmp_path / "labels.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    keys = [J.track_key(r) for r in rows]
    np.savez(tmp_path / "vectors.npz", keys=np.asarray(keys),
             vectors=rng.standard_normal((len(keys), 10)).astype(np.float32))
    (tmp_path / "vectors.npz.json").write_text(json.dumps(dict(model="a toy", template="{assay}",
                                                               date="2027-01-02T00:00:00+0100")))
    return specs


def run(app, tmp_path: Path, out: Path, *more, steps: int = 6, device: bool = True, sources: str = "megabase.json"):
    from typer.testing import CliRunner

    return CliRunner().invoke(app, ["train", str(out), "--sources", str(tmp_path / sources), *RECIPE, *TOY,
                                    "--steps", str(steps), *(["--device", "cpu"] if device else []), *more])


def combined(tmp_path: Path, *more) -> list:
    return ["--describe-tracks", str(tmp_path / "labels.tsv"), "--description-vectors", str(tmp_path / "vectors.npz"),
            "--description-text-alone", "--shared-track-model", "--draw-tracks", "4", "--describe-width", "8",
            "--describe-hidden", "16", *more]


def from_history(tmp_path: Path, commit: str):
    """The trainer of ``commit`` with that commit's ``kron_dna.jtrack``, given a CPU in three places; None where
    the history is not at hand."""
    repo = str(Path(__file__).parent)
    got = {f: subprocess.run(["git", "-C", repo, "show", f"{commit}:{f}"], capture_output=True, text=True)
           for f in ("scripts/kron_dna/jepa_tracks.py", "src/kron_dna/jtrack.py")}
    if any(g.returncode for g in got.values()):
        return None
    old = got["scripts/kron_dna/jepa_tracks.py"].stdout
    seeded = "    torch.manual_seed(seed)\n    G.LEAN_CONV = True\n"
    for a, b in (('    dev = torch.device("cuda")\n    torch.cuda.init()\n' + seeded,
                  '    dev = torch.device("cpu")\n' + seeded),
                 ("{torch.cuda.max_memory_allocated() / 2 ** 30:.1f}", "{0.0:.1f}"),
                 ("from kron_dna import jtrack as J\n", "import jtrack_of_the_megabase_code as J\n")):
        assert old.count(a) == 1, a
        old = old.replace(a, b)
    d = tmp_path / "megabase-code"
    d.mkdir()
    (d / "jtrack_of_the_megabase_code.py").write_text(got["src/kron_dna/jtrack.py"].stdout)
    (d / "jepa_tracks_of_the_megabase_code.py").write_text(old)
    mods = []
    for name in ("jtrack_of_the_megabase_code", "jepa_tracks_of_the_megabase_code"):
        spec = importlib.util.spec_from_file_location(name, d / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        mods.append(m)
    return mods[1]


# ------------------------------------------------------------------------ no describe option: the megabase code

def test_without_a_describe_option_the_megabase_recipe_is_the_trainer_of_8602698(S, tmp_path, monkeypatch):
    """The megabase run's options (its manifest's record: KronLSTM track encoders, a linear per-cell predictor,
    the target without a gradient, the focus draws, the masked-base term on genomes without tracks and on packed
    short records, the contact maps, sources that share an encoder by name, sparse and 0/1 stores read down to 8
    bases) on a toy list, by this trainer and by the trainer and ``kron_dna.jtrack`` of 8602698: every tensor of
    the checkpoint (the optimizer's included, so every draw and every gradient of six steps), the checkpoint's
    keys, the stores it names, the log's numbers and the record are equal. The record holds two keys more, both
    saying "off": ``pred_reads`` and ``described``. Skipped where the history is not at hand."""
    megabase_toy(tmp_path, monkeypatch, S.JT)
    try:
        before = from_history(tmp_path, MEGABASE)
        if before is None:
            pytest.skip(f"the code of {MEGABASE} is not in this checkout's history")
        r = run(S.JT.app, tmp_path, tmp_path / "now")
        assert r.exit_code == 0, r.output
        r0 = run(before.app, tmp_path, tmp_path / "before", device=False)
        assert r0.exit_code == 0, r0.output
    finally:
        for name in ("jtrack_of_the_megabase_code", "jepa_tracks_of_the_megabase_code"):
            sys.modules.pop(name, None)
    log = (tmp_path / "now" / "train.log").read_text()
    for words in ("masked bases", "contacts", "shared: annotated-species", "without tracks"):
        assert words in log, words                                # the toy run used what the recipe names
    now = torch.load(tmp_path / "now" / "checkpoint.pt", weights_only=False)
    old = torch.load(tmp_path / "before" / "checkpoint.pt", weights_only=False)
    assert list(now) == list(old) and {"contact", "modules", "stores"} <= set(now) and "describe" not in now
    a, b = tensors(now), tensors(old)
    assert list(a) == list(b) and len(a) > 100
    assert [k for k in a if a[k].shape != b[k].shape or not torch.equal(a[k], b[k])] == []
    assert now["modules"] == old["modules"] and now["stores"] == old["stores"]
    off = dict(desc_width=0, desc_fields=[], desc_text=0)         # a source's settings say "no descriptions" as well
    assert {n: {k: v for k, v in c.items() if k not in off} for n, c in now["sources"].items()} == old["sources"]
    assert all({k: c[k] for k in off} == off for c in now["sources"].values())
    ra, rb = record_of(tmp_path / "now"), record_of(tmp_path / "before")
    assert {k: ra[k] for k in ra if k not in rb} == dict(pred_reads="post", described=None)
    assert [k for k in ra if k in rb] == list(rb)
    assert {k: v for k, v in ra.items() if k not in ("code", "pred_reads", "described")} == \
        {k: v for k, v in rb.items() if k != "code"}
    assert (tmp_path / "now" / "metrics.csv").read_text() == (tmp_path / "before" / "metrics.csv").read_text()
    rows = list(csv.DictReader(open(tmp_path / "now" / "metrics.csv")))
    assert any(r_["mlm"] for r_ in rows) and any(r_["contact"] for r_ in rows)


# ----------------------------------------------------------------- stores with and without rows in one source

def test_a_source_s_stores_without_rows_are_set_apart_as_a_source_of_their_own(S):
    JT = S.JT
    specs = [dict(name="human", genome="gh", share=0.4, finest=8, held_out=["chr2"], contacts=["/c"],
                  focus_map="/f", stores=["dnase:/a", "genes:/g", "chip:/b", "frame:/h"],
                  draw=dict(dnase=2), draw_by=dict(dnase="tissue"), unknown=dict(frame="zero")),
             dict(name="frog", genome="gf", share=0.1, stores=["genes:/x"], shares="annotated"),
             dict(name="rat", genome="gr", share=0.2, stores=["dnase:/r"]),
             dict(name="fish", genome="gz", share=0.3)]
    got, apart = JT.undescribed_apart(specs, {("human", "dnase"), ("human", "chip"), ("rat", "dnase")}, 0.25)
    assert [s["name"] for s in got] == ["human", "human_stores_without_descriptions", "frog", "rat", "fish"]
    assert apart == dict(human=["genes", "frame"]) and got[2:] == specs[1:]
    mine, other = got[:2]
    assert mine["stores"] == ["dnase:/a", "chip:/b"] and other["stores"] == ["genes:/g", "frame:/h"]
    assert mine["share"] == pytest.approx(0.3) and other["share"] == pytest.approx(0.1)
    assert mine["contacts"] == ["/c"] and "contacts" not in other and "shares" not in other
    assert other["genome"] == "gh" and other["held_out"] == ["chr2"] and other["finest"] == 8
    assert other["focus_map"] == "/f"
    assert mine["draw"] == dict(dnase=2) and "draw" not in other and "draw_by" not in other
    assert other["unknown"] == dict(frame="zero") and "unknown" not in mine
    assert sum(s["share"] for s in got) == pytest.approx(sum(s["share"] for s in specs))
    with pytest.raises(ValueError, match="already a source"):
        JT.undescribed_apart(specs + [dict(name="human_stores_without_descriptions", genome="g")],
                             {("human", "dnase")}, 0.5)


@pytest.fixture()
def combined_run(S, tmp_path, monkeypatch):
    """The megabase recipe with described tracks, text vectors alone, one shared KronLSTM track encoder and
    predictor, and the stores without rows set apart: six steps on the toy list. With every window's drawn
    columns, as :func:`jepa_tracks.with_draw` gave them."""
    specs = megabase_toy(tmp_path, monkeypatch, S.JT)
    drawn, real = [], S.JT.with_draw

    def spy(read, tracks, *a, **k):
        out = real(read, tracks, *a, **k)
        drawn.append((tracks, out[1].shape, out[-1].copy(), out[2].copy()))
        return out

    monkeypatch.setattr(S.JT, "with_draw", spy)
    r = run(S.JT.app, tmp_path, tmp_path / "run", *combined(tmp_path, "--undescribed-stores-share", "0.25"))
    assert r.exit_code == 0, r.output
    return dict(specs=specs, out=said(r), drawn=drawn, run=tmp_path / "run", tmp=tmp_path)


def test_described_tracks_on_the_megabase_recipe_train_with_one_shared_kronlstm_encoder(S, combined_run):
    c = combined_run
    out, rec = c["out"], record_of(c["run"])
    s = torch.load(c["run"] / "checkpoint.pt", weights_only=False)
    names = [sp["name"] for sp in rec["sources"]]
    assert names == ["human", "human_stores_without_descriptions", "mouse", "mouse_stores_without_descriptions",
                     "fly_annotation", "bee_annotation", "fish", "mitochondria"]
    by = {sp["name"]: sp for sp in rec["sources"]}
    assert [x.split(":")[0] for x in by["human"]["stores"]] == ["dnase", "chip", "reporter"]
    assert [x.split(":")[0] for x in by["human_stores_without_descriptions"]["stores"]] == ["genes", "frame"]
    assert by["human"]["share"] == pytest.approx(0.3) and "contacts" in by["human"]
    assert by["human_stores_without_descriptions"]["share"] == pytest.approx(0.1)
    d = rec["described"]
    assert d["undescribed_stores_share"] == 0.25 and d["stores_set_apart"] == dict(human=["genes", "frame"],
                                                                                 mouse=["genes", "frame"])
    assert d["description_vectors"]["alone"] is True and list(d["sources"]) == ["human", "mouse"]
    assert "12 of 12 tracks have descriptions, 1 of them held out" in d["sources"]["human"]
    assert rec["shared_track_model"] is True and rec["shared_sources"] == ["human", "mouse"]
    assert rec["mlm_weight"] == 1.0 and rec["contact_weight"] == 0.5 and rec["track"]["kind"] == "kronlstm"
    assert list(rec["contacts"]) == ["human"] and rec["focused_sources"] == ["human",
                                                                            "human_stores_without_descriptions"]
    for words in ("its stores without a row in the table (genes, frame) train as the source "
                  "human_stores_without_descriptions", "shared track model: one track encoder and one predictor "
                  "for 2 described sources (human, mouse)", "shared: annotated-species: one track encoder and one "
                  "predictor for 2 sources", "the mapped text vector alone", "masked bases", "contacts"):
        assert words in out, words
    assert "NO ROW in the table" not in out
    # the modules: the two described sources' are one; the sources set apart and the group have a linear first layer
    assert s["shared_track_model"] is True and s["shared_sources"] == ["human", "mouse"]
    assert not J.shared_state_differs(s["track"], s["pred"], ["human", "mouse"])
    heads = {k.split(".", 1)[0] for k in s["track"]}
    assert heads == {"human", "mouse", "human_stores_without_descriptions", "mouse_stores_without_descriptions",
                     "annotated-species"}
    assert s["modules"]["fly_annotation"] == s["modules"]["bee_annotation"] == "annotated-species"
    for n in ("human", "mouse"):
        assert f"{n}.inp.weight" not in s["track"] and f"{n}.desc_text" in s["track"]
    # gene structure (3 channels) and reading frame (2), eight sub-bins of 8 bases to a 64-base cell
    for n in ("human_stores_without_descriptions", "mouse_stores_without_descriptions", "annotated-species"):
        assert s["track"][f"{n}.inp.weight"].shape == (16, 40) and f"{n}.desc_index" not in s["track"]
    assert {"contact", "describe", "stores", "optimizer"} <= set(s) and s["step"] == 6
    rows = list(csv.DictReader(open(c["run"] / "metrics.csv")))
    assert any(r_["mlm"] for r_ in rows) and any(r_["contact"] for r_ in rows) and any(r_["pred"] for r_ in rows)
    assert all(np.isfinite(float(r_["total"])) for r_ in rows if r_["phase"] == "train")


def test_a_track_the_label_table_holds_out_is_never_drawn_on_the_megabase_recipe(S, combined_run):
    """Every window drawn for a described source in the run (training, held-out and calibration windows, with the
    focus draws, the contact term and the shared encoder on): none of its columns is a held-out track's, and the
    model is handed the drawn columns alone, so a held-out track is no input and no target."""
    c = combined_run
    assert len(c["drawn"]) > 20
    held = {}
    for tracks, shape, cols, ok in c["drawn"]:
        held.setdefault(id(tracks), (tracks, tracks.held_columns()))
        h = held[id(tracks)][1]
        assert shape[1] == len(cols) == 4 * tracks.width                     # --draw-tracks 4: nothing wider
        assert ok.any() and not h[cols[ok]].any()
        assert not tracks.masked[np.isin(tracks.first, cols[ok])].any()
    per_source = sorted(int(t.masked.sum()) for t, _ in held.values())
    assert per_source == [1, 1]                                              # human's DN4 and mouse's MD0
    for t, h in held.values():
        assert h.sum() == t.width and (t.columns()[2][h] == 0).all()         # its sub-bins; weight 0 if ever read


def test_without_the_option_the_stores_without_rows_are_named_and_left_out_as_before(S, tmp_path, monkeypatch):
    megabase_toy(tmp_path, monkeypatch, S.JT)
    r = run(S.JT.app, tmp_path, tmp_path / "run", *combined(tmp_path), steps=2)
    assert r.exit_code == 0, r.output
    out = said(r)
    assert "human: NO ROW in the table for its stores genes, frame (5 channels)" in out
    assert "mouse: NO ROW in the table for its stores genes, frame (5 channels)" in out
    rec = record_of(tmp_path / "run")
    assert [sp["name"] for sp in rec["sources"]][:3] == ["human", "mouse", "fly_annotation"]
    assert "undescribed_stores_share" not in rec["described"]
    assert "12 of 17 tracks have descriptions" in rec["described"]["sources"]["human"]
    # and the option's own refusals
    for more, words in ((["--undescribed-stores-share", "0.2"], "goes with --describe-tracks"),
                        (combined(tmp_path, "--undescribed-stores-share", "1.0"), "strictly between 0 and 1")):
        r = run(S.JT.app, tmp_path, tmp_path / "no", *more, steps=2)
        assert r.exit_code != 0 and words in said(r)


def test_a_described_source_may_not_also_share_an_encoder_by_name(S, tmp_path, monkeypatch):
    specs = megabase_toy(tmp_path, monkeypatch, S.JT)
    specs[1] = dict(specs[1], shares="rodents")
    (tmp_path / "shares.json").write_text(json.dumps(specs))
    r = run(S.JT.app, tmp_path, tmp_path / "no", *combined(tmp_path), steps=2, sources="shares.json")
    assert r.exit_code != 0 and 'mouse has rows in labels.tsv and "shares": "rodents"' in said(r)


# ------------------------------------------------------------------------------------------- save and resume

def test_the_combination_resumes_and_a_resume_with_other_options_is_refused(S, combined_run):
    c = combined_run
    tmp = c["tmp"]
    more = combined(tmp, "--undescribed-stores-share", "0.25")
    before = torch.load(c["run"] / "checkpoint.pt", weights_only=False)
    r = run(S.JT.app, tmp, c["run"], *more, steps=8)
    assert r.exit_code == 0, r.output
    assert "start:" not in said(r)                                # nothing is scaled anew: the checkpoint's weights
    after = torch.load(c["run"] / "checkpoint.pt", weights_only=False)
    assert after["step"] == 8 and list(after) == list(before)
    assert not J.shared_state_differs(after["track"], after["pred"], ["human", "mouse"])
    moved = [k for k in before["track"] if not torch.equal(before["track"][k], after["track"][k])]
    assert any(k.startswith("human.blocks") for k in moved)
    lines = [l for l in open(c["run"] / "manifest.txt") if l.startswith("code ")]
    assert len(lines) == 2 and lines[1].rstrip().endswith("from step 6")
    assert record_of(c["run"])["described"]["stores_set_apart"] == dict(human=["genes", "frame"],
                                                                        mouse=["genes", "frame"])
    rows = list(csv.DictReader(open(c["run"] / "metrics.csv")))
    assert [r_["step"] for r_ in rows if r_["phase"] == "train"] == ["2", "4", "6", "8"]
    for other, words in (
            (combined(tmp, "--undescribed-stores-share", "0.5"), None),            # the same stores: it resumes
            (combined(tmp), "trained with other settings"),                        # the stores back in one source
            ([x for x in more if x != "--shared-track-model"], "with --shared-track-model"),
            ([x for x in more if x != "--description-text-alone"], "other description vectors")):
        r = run(S.JT.app, tmp, c["run"], *other, steps=8)
        if words is None:
            assert r.exit_code == 0, r.output
        else:
            assert r.exit_code != 0 and words in said(r), said(r)


def test_a_reader_of_the_dna_encoder_alone_loads_it_from_the_combination_s_checkpoint(S, combined_run):
    """What ``probe``, ``species-probe``, ``cpg-probe`` and ``jepa-readout`` open a run with (``load_dna``): the
    encoder's weights are the checkpoint's, whatever track models lie beside them, and it gives states."""
    c = combined_run
    s = torch.load(c["run"] / "checkpoint.pt", weights_only=False)
    model, cell, step, kind = S.JT.load_dna(str(c["run"] / "checkpoint.pt"), False, torch.device("cpu"))
    assert (cell, step, kind) == (CELL, 6, "jepa")
    mine = model.state_dict()
    assert list(mine) == list(s["dna"]) and all(torch.equal(mine[k], v) for k, v in s["dna"].items())
    with torch.no_grad():
        h = J.dna_states(model, torch.randint(0, 4, (1, WINDOW)))
    assert h.shape == (1, WINDOW // CELL, 32) and torch.isfinite(h).all()
    fresh = S.JT.load_dna(str(c["run"] / "checkpoint.pt"), True, torch.device("cpu"))[0].state_dict()
    assert list(fresh) == list(mine) and any(not torch.equal(fresh[k], mine[k]) for k in mine)
    # each source's settings are there under its name, the sources set apart too, as every reader expects
    assert set(s["sources"]) == {"human", "human_stores_without_descriptions", "mouse",
                                 "mouse_stores_without_descriptions", "fly_annotation", "bee_annotation"}
    assert s["jt"] == s["sources"]["human"] and s["sources"]["human"]["desc_text"] == 10


# ---------------------------------------------------------------------------- a shared KronLSTM track encoder

def test_a_shared_kronlstm_track_encoder_shares_every_learned_weight(monkeypatch):
    """``share_track_models`` names the parts it shares; for a KronLSTM encoder of described tracks they must be
    all it learns (its blocks, its last norm, its map to the shared space), and a predictor's every weight."""
    import kron_core.blocks
    from kron_core.testing import CausalMixer

    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    torch.manual_seed(0)
    cs = dict(a=config(5, track_kind="kronlstm", track_heads=1, track_layers=2),
              b=config(9, track_kind="kronlstm", track_heads=1, track_layers=2))
    trk = torch.nn.ModuleDict({n: J.TrackEncoder(c) for n, c in cs.items()})
    pred = torch.nn.ModuleDict({n: J.Predictor(c) for n, c in cs.items()})
    own = {n: {k for k, _ in trk[n].named_parameters()} for n in cs}
    assert own["a"] == own["b"] and len(own["a"]) > 6
    assert {k.split(".", 1)[0] for k in own["a"]} == set(J.SHARED_TRACK_PARTS)     # nothing learned outside them
    assert any(k.startswith("blocks.1.") for k in own["a"]) and not hasattr(trk["a"], "inp")
    before = {k: v.clone() for k, v in trk["b"].state_dict().items()}
    assert J.share_track_models(trk, pred, ["a", "b"]) == ["a", "b"]
    pa, pb = dict(trk["a"].named_parameters()), dict(trk["b"].named_parameters())
    assert list(pa) == list(pb) and all(pa[k] is pb[k] for k in pa)
    assert [id(p) for p in pred["a"].parameters()] == [id(p) for p in pred["b"].parameters()]
    assert len(list(trk.parameters())) == len(pa)                 # the optimizer gets each weight once
    assert not J.shared_state_differs(trk.state_dict(), pred.state_dict(), ["a", "b"])
    # per source stay buffers alone, none of them learned
    assert trk["a"].inorm is not trk["b"].inorm and trk["b"].inorm.mean.shape == (9,)
    assert {k for k, _ in trk["b"].named_buffers()} - {"signed"} == {"inorm.mean", "inorm.var", "desc_index",
                                                                    "desc_sub", "desc_weight"}
    assert all(torch.equal(before[k], v) for k, v in trk["b"].state_dict().items()
               if k.split(".", 1)[0] not in J.SHARED_TRACK_PARTS)
    # a step on a's window moves what b is read with
    first = J.DescribedInput(dict(fields=list(J.DESCRIBED_FIELDS), keys={f: ["unknown", "x", "y"]
                                                                       for f in J.DESCRIBED_FIELDS}), 8, 16, 16, 1)
    g = torch.Generator().manual_seed(3)
    for n, width in (("a", 5), ("b", 9)):
        trk[n].describe(torch.randint(0, 3, (width, 4), generator=g).numpy(), np.zeros(width, dtype=np.int64),
                        np.ones(width, dtype=np.float32))
    trk.eval()

    def state_of_b():
        x = torch.rand(1, 12, 3, generator=torch.Generator().manual_seed(5))
        return trk["b"](x, torch.ones(1, 3, dtype=torch.bool), drawn=torch.tensor([[0, 4, 8]]), first=first)[1]

    z0 = state_of_b().detach().clone()
    opt = torch.optim.SGD(list(trk.parameters()) + list(first.parameters()), lr=0.5)
    xa = torch.rand(1, 12, 2, generator=g)
    za = trk["a"](xa, torch.ones(1, 2, dtype=torch.bool), drawn=torch.tensor([[1, 3]]), first=first)[1]
    za.pow(2).mean().backward()
    assert all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in trk["a"].out.parameters())
    opt.step()
    assert not torch.allclose(state_of_b(), z0)
