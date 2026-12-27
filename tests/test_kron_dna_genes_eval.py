"""genes_eval.py on a toy genome with a small model (the CPU stand-in for the KronLSTM layer): it scores the genes head
against two annotations, and where they disagree it reports the head's agreement with each, summing to one."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import typer

import kron_core.blocks
from kron_dna import genome as G

ROOT = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_genes_eval_scores_two_annotations(tmp_path, monkeypatch):
    from kron_core.testing import CausalMixer
    from test_kron_dna_split import small
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    GS, GE, SZ = load("prep_gene_structure_labels"), load("genes_eval"), load("splice_zeroshot")
    rng = np.random.default_rng(0)
    n = 800_000
    seq = rng.integers(0, 4, n).astype(np.uint8)
    for s0 in range(1000, n - 5000, 20_000):                    # genes: exon, GT..AG intron, exon; ATG at the start
        seq[s0:s0 + 3] = [0, 3, 2]
        seq[s0 + 300:s0 + 302] = [2, 3]
        seq[s0 + 798:s0 + 800] = [0, 2]
    g = tmp_path / "genome" / "toy"
    g.mkdir(parents=True)
    seq.tofile(g / "bases.u8")
    pl.DataFrame(dict(chrom=["chr1"], start=[0], end=[n], offset=[0])).write_parquet(g / "contigs.parquet")
    for tag, extra in (("old", 0), ("new", 1)):                 # the new annotation has one more gene's 3' exon longer
        rows = []
        for k, s0 in enumerate(range(1000, n - 5000, 20_000)):
            e2 = 1100 + (200 if extra and k % 2 else 0)
            rows += [f"chr1\tX\texon\t{s0 + 1}\t{s0 + 300}\t.\t+\t.\ttranscript_id \"t{k}\";",
                     f"chr1\tX\texon\t{s0 + 801}\t{s0 + e2}\t.\t+\t.\ttranscript_id \"t{k}\";",
                     f"chr1\tX\tCDS\t{s0 + 1}\t{s0 + 300}\t.\t+\t.\ttranscript_id \"t{k}\";",
                     f"chr1\tX\tstart_codon\t{s0 + 1}\t{s0 + 3}\t.\t+\t.\ttranscript_id \"t{k}\";"]
        (tmp_path / f"{tag}.gtf").write_text("\n".join(rows) + "\n")
        monkeypatch.setattr(GS, "interim_dir", lambda *a: g)
        GS.main(tmp_path / tag, name="toy", gtf=tmp_path / f"{tag}.gtf", basic_only=False, chrom_prefix="", source="", split=None, projected=False)
    cfg = G.KronGenomeConfig(**{**small("v2").config.to_dict(), "xheads": [["genes", 14], ["splice", 4]], "xhead_kind": "kron",
                                "xhead_bin": 4, "xhead_width": 64})
    torch.manual_seed(0)
    model = G.KronGenome(cfg)
    torch.save(dict(config=cfg.to_dict(), model=model.state_dict(), step=7), tmp_path / "ck.pt")
    for mod in (GE, SZ):
        monkeypatch.setattr(mod, "interim_dir", lambda *a: g)
    out = tmp_path / "eval"
    SZ.windows(out, name="toy", n=2, seed=0, context=131072, chroms="", keep=None, max_n=0.0)
    labs = [f"old={tmp_path / 'old'}", f"new={tmp_path / 'new'}"]
    GE.score(out, [f"m={tmp_path / 'ck.pt'}"], name="toy", labels=labs,
             windows_csv=None, head="genes", splice_head="splice", frame_head="frame", context=131072, device="cpu", dtype="bf16", shard="", chunk=0, hint=None, hint_skip=0.0)
    GE.score(out, [f"c={tmp_path / 'ck.pt'}"], name="toy", labels=labs,      # the memory cap: the same logits
             windows_csv=None, head="genes", splice_head="splice", frame_head="frame", context=131072, device="cpu", dtype="bf16", shard="", chunk=16384, hint=None, hint_skip=0.0)
    assert np.allclose(np.load(out / "c.genes.npy").astype(np.float32), np.load(out / "m.genes.npy").astype(np.float32),
                       rtol=1e-2, atol=1e-2)
    for i in (0, 1):                                    # the same in two shards, merged: the same logits and metrics
        GE.score(out, [f"s={tmp_path / 'ck.pt'}"], name="toy", labels=labs, windows_csv=None, head="genes", splice_head="splice", frame_head="frame",
                 context=131072, device="cpu", dtype="fp32", shard=f"{i}/2", chunk=0, hint=None, hint_skip=0.0)
    assert not (out / "s.genes.json").exists()
    GE.merge(out, "s", shards=2, labels=labs, windows_csv=None)
    assert np.array_equal(np.load(out / "s.genes.npy"), np.load(out / "m.genes.npy"))
    # a checkpoint whose genes head reads a hint: scored with a carried-over annotation, capped or whole, and without
    cfg_h = G.KronGenomeConfig(**{**cfg.to_dict(), "xhead_hints": [["genes", 15]]})
    hinted = G.KronGenome(cfg_h)
    hinted.load_state_dict(model.state_dict(), strict=False)
    torch.nn.init.normal_(hinted.xhint["genes"].weight, std=0.5)
    torch.save(dict(config=cfg_h.to_dict(), model=hinted.state_dict(), step=8), tmp_path / "ckh.pt")
    kw = dict(name="toy", labels=labs, windows_csv=None, head="genes", splice_head="splice", frame_head="frame", context=131072, device="cpu",
              dtype="fp32", shard="", hint_skip=0.0)
    GE.score(out, [f"h0={tmp_path / 'ckh.pt'}"], chunk=0, hint=None, **kw)
    GE.score(out, [f"h1={tmp_path / 'ckh.pt'}"], chunk=0, hint=tmp_path / "old", **kw)
    GE.score(out, [f"h2={tmp_path / 'ckh.pt'}"], chunk=16384, hint=tmp_path / "old", **kw)
    h0, h1, h2 = (np.load(out / f"{t}.genes.npy").astype(np.float32) for t in ("h0", "h1", "h2"))
    assert np.allclose(h0, np.load(out / "m.genes.npy").astype(np.float32), atol=1e-2)     # no hint: the head alone
    assert np.abs(h1 - h0).max() > 0.05 and np.allclose(h2, h1, rtol=1e-2, atol=1e-2)
    assert json.loads((out / "h1.genes.json").read_text())["hint"] == str(tmp_path / "old")
    # --hint-skip on a checkpoint trained without it: the hint, times the value, on top of the hinted outputs
    kw["hint_skip"] = 3.0
    GE.score(out, [f"h3={tmp_path / 'ckh.pt'}"], chunk=0, hint=tmp_path / "old", **kw)
    GE.score(out, [f"h4={tmp_path / 'ckh.pt'}"], chunk=16384, hint=tmp_path / "old", **kw)
    h3, h4 = (np.load(out / f"{t}.genes.npy").astype(np.float32) for t in ("h3", "h4"))
    d = h3 - h1
    assert (np.abs(d) < 0.02).mean() > 0.5 and np.abs(d - 3).min() < 0.02            # 0 off the hint, 3 on it
    assert np.all((np.abs(d) < 0.02) | (np.abs(d - 3) < 0.02)) and np.allclose(h4, h3, rtol=1e-2, atol=1e-2)
    assert json.loads((out / "h3.genes.json").read_text())["hint_skip"] == 3.0
    with pytest.raises(typer.BadParameter):                                 # the path without a hint
        GE.score(out, [f"x={tmp_path / 'ckh.pt'}"], chunk=0, hint=None, **kw)
    kw["hint_skip"] = 0.0
    with pytest.raises(typer.BadParameter):                                 # a checkpoint without a hint input
        GE.score(out, [f"x={tmp_path / 'ck.pt'}"], chunk=0, hint=tmp_path / "old", **kw)
    # a checkpoint whose genes head reads a track hint (4 channels + 1): scored with a pre-binned store, and without
    from test_kron_dna_xhead_hint import binned_store
    rna = binned_store(tmp_path / "rna", rng.integers(0, 64, (n // 32, 4)).astype(np.float32) / 8,
                       ["S1_P", "S1_M", "S2_P", "S2_M"], bin=32)
    cfg_t = G.KronGenomeConfig(**{**cfg.to_dict(), "xhead_hints": [["genes", 5]]})
    tracked = G.KronGenome(cfg_t)
    tracked.load_state_dict(model.state_dict(), strict=False)
    torch.nn.init.normal_(tracked.xhint["genes"].weight, std=0.5)
    torch.save(dict(config=cfg_t.to_dict(), model=tracked.state_dict(), step=9), tmp_path / "ckt.pt")
    GE.score(out, [f"t0={tmp_path / 'ckt.pt'}"], chunk=0, hint=None, **kw)
    GE.score(out, [f"t1={tmp_path / 'ckt.pt'}"], chunk=0, hint=f"track:{rna}", **kw)
    GE.score(out, [f"t2={tmp_path / 'ckt.pt'}"], chunk=16384, hint=f"track:{rna}:S1", **kw)
    t0, t1, t2 = (np.load(out / f"{t}.genes.npy").astype(np.float32) for t in ("t0", "t1", "t2"))
    assert np.allclose(t0, np.load(out / "m.genes.npy").astype(np.float32), atol=1e-2)     # no hint: the head alone
    assert np.abs(t1 - t0).max() > 0.05 and np.abs(t2 - t0).max() > 0.05 and np.abs(t2 - t1).max() > 0.05
    assert json.loads((out / "t1.genes.json").read_text())["hint"] == f"track:{rna}"
    with pytest.raises(typer.BadParameter):                                 # a label hint for a track-hinted checkpoint
        GE.score(out, [f"x={tmp_path / 'ckt.pt'}"], chunk=0, hint=tmp_path / "old", **kw)
    rs = json.loads((out / "s.genes.json").read_text())
    r = json.loads((out / "m.genes.json").read_text())
    assert rs["annotations"] == r["annotations"] and rs["shards"] == 2
    assert np.array_equal(np.load(out / "s.splice.npy"), np.load(out / "m.splice.npy"))   # the splice logits too
    assert np.load(out / "m.splice.npy").shape == (2, 131072, 4)
    assert {"cds_exon_f1_snapped", "cds_exon_f1_paired", "cds_exon_f1_chained"} <= set(r["annotations"]["new"])
    assert "cds_exon_f1_hmm" in r["annotations"]["new"] and "cds_exon_f1_hmm_frame" not in r["annotations"]["new"]
    # a frame head's saved logits beside the label's: rescore decodes with them too (no card)
    np.save(out / "m.frame.npy", np.zeros((2, 131072, 6), dtype=np.float16))
    seen, real = set(), GE.hmm_exons              # what each decode with the frame output was called with

    def recorded(*a, **k):
        if k.get("frame") is not None:
            seen.add((k.get("frame_w", 1.0), k.get("cds_w", 1.0), k.get("intron_w", 1.0)))
        return real(*a, **k)
    monkeypatch.setattr(GE, "hmm_exons", recorded)
    GE.rescore(out, "m", labels=labs, windows_csv=None)
    monkeypatch.setattr(GE, "hmm_exons", real)
    again = json.loads((out / "m.genes.json").read_text())["annotations"]["new"]
    assert "cds_exon_f1_hmm_frame" in again and again["cds_exon_f1_hmm"] == r["annotations"]["new"]["cds_exon_f1_hmm"]
    # the frame output is read at weight 1 and at the sweep's small weights, by the plain and the light decoder
    assert seen == {(1.0, 1.0, 1.0), (1.0, GE.HMM_LIGHT, GE.HMM_LIGHT), (GE.HMM_FRAME_SOFT, 1.0, 1.0),
                    (GE.HMM_LIGHT_FRAME_SOFT, GE.HMM_LIGHT, GE.HMM_LIGHT)}
    # a frame head that says nothing (zeros) costs nothing at any weight: each reads what its decoder reads without it
    assert again["cds_exon_f1_hmm_frame_soft"] == again["cds_exon_f1_hmm_frame"] == again["cds_exon_f1_hmm"]
    assert again["cds_exon_f1_hmm_light_frame_soft"] == again["cds_exon_f1_hmm_light_frame"] == again["cds_exon_f1_hmm_light"]
    assert 0 < GE.HMM_LIGHT_FRAME_SOFT < GE.HMM_FRAME_SOFT < 1
    # a joint gene head (structure 14 + splice 4 + frame 6 as one head, no splice or frame head of its own): the
    # scorer takes the splice and frame logits from its channels 14-17 and 18-23
    cfg_j = G.KronGenomeConfig(**{**cfg.to_dict(), "xheads": [["genes", 24]]})
    torch.manual_seed(1)
    torch.save(dict(config=cfg_j.to_dict(), model=G.KronGenome(cfg_j).state_dict(), step=9), tmp_path / "ckj.pt")
    GE.score(out, [f"j={tmp_path / 'ckj.pt'}"], name="toy", labels=labs, windows_csv=None, head="genes",
             splice_head="splice", frame_head="frame", context=131072, device="cpu", dtype="bf16", shard="", chunk=0,
             hint=None, hint_skip=0.0)
    assert np.load(out / "j.genes.npy").shape == (2, 131072, 14)
    assert np.load(out / "j.splice.npy").shape == (2, 131072, 4) and np.load(out / "j.frame.npy").shape == (2, 131072, 6)
    assert float(np.abs(np.load(out / "j.splice.npy").astype(np.float32)).sum()) > 0
    assert "cds_exon_f1_hmm_frame" in json.loads((out / "j.genes.json").read_text())["annotations"]["new"]
    # the decoders on a made-up window: an exon [100, 200) on +, acceptor at 99 and donor at 200; calls blurred
    logit = np.full((1, 400), -5.0, np.float32)
    logit[0, 90:130] = 5
    logit[0, 136:215] = 5                                # a gap and wrong ends
    sp4 = np.full((1, 400, 4), -9.0, np.float32)
    sp4[0, 99, 1], sp4[0, 200, 0] = 9, 9                 # acceptor +, donor +
    assert GE.pair_exons(logit, sp4, "plus") == {(0, 100, 200)}
    assert GE.snap(GE.smooth(logit > 0), sp4, "plus") == {(0, 100, 200)}
    assert GE.chain_exons(logit, sp4, "plus") == {(0, 100, 200)}
    assert GE.chain_exons(logit, sp4, "plus", GE.smooth(logit > 0)) == {(0, 100, 200)}   # the sites beat the call's ends
    two = np.full((1, 400, 4), -9.0, np.float32)         # two exons in a row, an intron of 30 between
    two[0, 99, 1], two[0, 150, 0], two[0, 179, 1], two[0, 240, 0] = 9, 9, 9, 9
    lg2 = np.full((1, 400), -5.0, np.float32)
    lg2[0, 100:150], lg2[0, 180:240] = 5, 5
    assert GE.chain_exons(lg2, two, "plus", floor=100.0) == {(0, 100, 150), (0, 180, 240)}
    # the framed decoder: without stops it is the chain; a stop in every frame of the first exon removes it; and of
    # two exons the frame must carry over the intron (here the second exon is open only in a frame that breaks it)
    seq = np.zeros((1, 400), np.uint8)                   # all A: no stop codon anywhere
    assert GE.chain_exons_framed(lg2, two, "plus", seq, floor=100.0) == {(0, 100, 150), (0, 180, 240)}
    bad = seq.copy()
    for p in (110, 111, 112):                            # TAA in each frame
        bad[0, p * 1 + (p - 110) * 3: p + (p - 110) * 3 + 3] = [3, 0, 0]
    assert GE.chain_exons_framed(lg2, two, "plus", bad, floor=100.0) == {(0, 180, 240)}
    # two exons whose frames cannot be joined (each is open in one frame only, and not the same one): with a break
    # that costs less than the first exon both stay; with one that costs more, the better exon stays alone (the
    # second, 10 bases longer), not whichever came first
    apart = seq.copy()
    for q in (112, 116, 189, 193):                       # TAA closing frames 1 and 2 of the first, 0 and 1 of the second
        apart[0, q:q + 3] = [3, 0, 0]
    assert GE.chain_exons_framed(lg2, two, "plus", apart, floor=100.0) == {(0, 100, 150), (0, 180, 240)}
    assert GE.chain_exons_framed(lg2, two, "plus", apart, floor=100.0, brk=2000.0) == {(0, 180, 240)}
    # a first coding exon: no acceptor below it, but ATG at 100 with 5' UTR called before it; the donor at 150
    one = np.full((1, 400, 4), -9.0, np.float32)
    one[0, 150, 0] = 9
    lg1 = np.full((1, 400), -5.0, np.float32)
    lg1[0, 90:150] = 5                                   # the coding call starts 10 bases early
    atg = seq.copy()
    atg[0, 100:103] = [0, 3, 2]
    u5, u3 = np.full((1, 400), -5.0, np.float32), np.full((1, 400), -5.0, np.float32)
    u5[0, :100] = 5
    assert GE.chain_exons_framed(lg1, one, "plus", atg, GE.smooth(lg1 > 0), floor=100.0) == {(0, 90, 150)}
    assert GE.chain_exons_framed(lg1, one, "plus", atg, GE.smooth(lg1 > 0), floor=100.0, utr=(u5, u3)) == {(0, 100, 150)}
    ls = GE.last_stops(np.array([0, 3, 0, 0, 1, 3, 2, 0, 0], np.uint8), "plus")     # TAA at 1, TGA at 5
    assert ls[1, 4] == 1 and ls[1, 3] == -1 and ls[2, 8] == 5 and ls[0].max() == -1
    assert GE.last_stops(np.array([3, 3, 0, 1], np.uint8), "minus")[0, 3] == 0      # TTA: a stop read on -
    spm = np.full((1, 400, 4), -9.0, np.float32)
    spm[0, 99, 2], spm[0, 200, 3] = 9, 9                 # on -: the donor below the exon, the acceptor above
    assert GE.pair_exons(logit, spm, "minus") == {(0, 100, 200)} and GE.pair_exons(logit, spm, "plus") == set()
    assert GE.exon_f1(np.array([[0, 1, 1, 1, 0]], bool), np.array([[0, 0, 1, 1, 1]], bool), tol=1)["f1"] == 1.0
    assert set(r["annotations"]) == {"old", "new"} and r["n_windows"] == 2 and r["step"] == 7
    assert 0 <= r["annotations"]["new"]["genic_f1"] <= 1 and 0 <= r["annotations"]["new"]["cds_exon_f1"] <= 1
    assert r["annotations"]["old"]["cds_exons"]["plus"]["annotated"] > 0
    assert GE.exon_f1(np.array([[0, 1, 1, 0, 1, 1, 1]], bool), np.array([[0, 1, 1, 0, 0, 1, 1]], bool)) == dict(
        f1=0.5, predicted=2, annotated=2, exact=1)
    d = r["disagreement"]
    assert set(d) == {"utr3_plus", "polya_plus"} or "utr3_plus" in d     # the longer 3' exons are the difference
    for v in d.values():
        assert v["agrees_with"]["old"] + v["agrees_with"]["new"] == pytest.approx(1.0)

    # hmm-weights: the decoder with each track weighted; 1:1 is the scored decoder, 0:0 the sites and sequence alone
    GE.hmm_weights(out, "m", name="toy", labels=labs, weights="1:1,0:1,0:0", windows_csv=None, n_boot=20, seed=0)
    hw = json.loads((out / "m.hmm-weights.json").read_text())["annotations"]["new"]["runs"]
    full = json.loads((out / "m.genes.json").read_text())["annotations"]["new"]["cds_exon_variants"]["hmm"]["per_strand"]
    assert hw["1:1"]["called"] == sum(v["predicted"] for v in full.values())
    GE.hmm_weights(out, "m", name="toy", labels=labs, weights=f"{GE.HMM_LIGHT}:{GE.HMM_LIGHT}", windows_csv=None, n_boot=5, seed=0)
    lw = json.loads((out / "m.hmm-weights.json").read_text())["annotations"]["new"]["runs"][f"{GE.HMM_LIGHT}:{GE.HMM_LIGHT}"]
    light = json.loads((out / "m.genes.json").read_text())["annotations"]["new"]["cds_exon_variants"]["hmm_light"]["per_strand"]
    assert lw["called"] == sum(v["predicted"] for v in light.values()) and lw["exact"] == sum(v["exact"] for v in light.values())
    assert hw["1:1"]["annotated"] == hw["0:0"]["annotated"] == sum(v["annotated"] for v in full.values())
    win = pl.read_csv(out / "windows.csv")
    flat = GE.site_exons(np.load(out / "m.splice.npy"), GE.seqs_of("toy", win))["hmm"]
    assert hw["0:0"]["called"] == sum(map(len, flat.values())) and "minus_1:1" in hw["0:1"]


def test_isoform_exons_keep_each_isoforms_ends(tmp_path):
    """Two isoforms whose second exon ends differ give two reference exons (the label runs would pool them into
    one); the stop codon joins its CDS; an exon crossing a window's edge is left out; minus-strand exons go apart."""
    GE = load("genes_eval")
    row = lambda typ, a, b, strand, tid: f"c1\tsrc\t{typ}\t{a}\t{b}\t.\t{strand}\t.\tgene_id \"g\"; transcript_id \"{tid}\";\n"
    gtf = tmp_path / "toy.gtf"
    gtf.write_text("".join([
        row("CDS", 101, 150, "+", "t1"), row("CDS", 201, 250, "+", "t1"), row("stop_codon", 251, 253, "+", "t1"),
        row("CDS", 101, 150, "+", "t2"), row("CDS", 201, 240, "+", "t2"),
        row("CDS", 301, 330, "-", "t3"), row("CDS", 990, 1010, "+", "t4")]))
    win = pl.DataFrame(dict(chrom=["c1"], start=[0], end=[1000]))
    iso = GE.isoform_exons(gtf, win)
    assert iso["plus"] == {(0, 100, 150), (0, 200, 253), (0, 200, 240)} and iso["minus"] == {(0, 300, 330)}
    assert GE.isoform_exons(gtf, pl.DataFrame(dict(chrom=["c1"], start=[100], end=[1000])))["plus"] == {(0, 100, 153), (0, 100, 140)}


def test_a_carried_over_annotation_is_scored_like_a_models_calls():
    """projection_scores: labels against labels. An exon carried over with one end 2 bases off counts in the base
    F1 and within 10 bases, not as an exact exon; a missing exon costs recall; isoform exons are compared as sets."""
    GE = load("genes_eval")
    ids = [f"{k}_{s}" for s in ("plus", "minus") for k in ("tss", "polya", "utr5", "cds", "utr3", "ncexon", "intron")]
    truth = np.zeros((1, 400, len(ids)), dtype=bool)
    c = ids.index("cds_plus")
    truth[0, 10:50, c] = truth[0, 100:160, c] = truth[0, 300:340, c] = True
    truth[0, 50:100, ids.index("intron_plus")] = True
    same = GE.projection_scores(truth, truth, ids)
    assert same["cds_exon_f1"] == 1.0 and same["genic_f1"] == 1.0 and same["channels"]["cds_plus"]["f1"] == 1.0
    call = truth.copy()
    call[0, 100:160, c] = False
    call[0, 102:160, c] = True                    # an end 2 bases off
    call[0, 300:340, c] = False                   # an exon not carried over
    got = GE.projection_scores(call, truth, ids)
    assert got["cds_exons"]["plus"] == dict(f1=pytest.approx(0.4), predicted=2, annotated=3, exact=1)
    assert got["cds_exon_f1"] == pytest.approx(2 * 1 / (2 * 1 + 1 + 2))
    assert got["cds_exon_f1_within10"] == pytest.approx(2 * 1.0 * (2 / 3) / (1.0 + 2 / 3))
    assert 0.7 < got["channels"]["cds_plus"]["f1"] < 1.0 and "isoforms" not in got
    iso_t = {"plus": {(0, 10, 50), (0, 100, 160), (0, 300, 340)}, "minus": set()}
    iso_c = {"plus": {(0, 10, 50), (0, 102, 160)}, "minus": set()}
    got = GE.projection_scores(call, truth, ids, iso_c, iso_t)
    assert got["isoforms"]["exact"] == 1 and got["cds_exon_f1_isoforms"] == pytest.approx(0.4)
    assert got["cds_exon_f1_isoforms_within3"] == pytest.approx(0.8)


def test_the_model_adds_only_whole_genes_the_projection_lacks():
    """combine: a model gene that touches a projected gene of its strand is dropped whole; one elsewhere, or on the
    other strand over a projected gene, is added; the projection itself is never changed."""
    GE = load("genes_eval")
    ids = [f"{k}_{st}" for st in ("plus", "minus") for k in ("cds", "intron")]
    proj = np.zeros((1, 400, 4), dtype=bool)
    proj[0, 100:150, 0] = True                                # a projected plus gene: exon, intron, exon
    proj[0, 150:200, 1] = True
    proj[0, 200:220, 0] = True
    call = np.zeros_like(proj)
    call[0, 90:120, 0] = True                                 # overlaps the projected gene: dropped whole
    call[0, 300:320, 0] = True                                # a gene of its own, in two parts 10 bases apart
    call[0, 330:350, 1] = True
    call[0, 120:180, 2] = True                                # minus strand, over the plus gene: kept
    both, info = GE.combine(call, proj, ids, gap=20)
    assert (both[0, :, 0] == (proj[0, :, 0] | (np.arange(400) >= 300) & (np.arange(400) < 320))).all()
    assert not both[0, 90:100, 0].any()                       # not even the part outside the projected gene
    assert both[0, 330:350, 1].all() and both[0, 150:200, 1].all() and both[0, :, 1].sum() == 70
    assert (both[0, :, 2] == call[0, :, 2]).all()
    assert info["plus"]["model_genes_added"] == 1 and info["plus"]["model_genes_dropped"] == 1
    assert info["minus"]["model_genes_added"] == 1 and info["minus"]["model_genes_dropped"] == 0
    assert (both | proj == both).all()
    far, info = GE.combine(call, proj, ids, gap=5)            # a smaller gap: the two parts are two genes
    assert info["plus"]["model_genes_added"] == 2
    long, info = GE.combine(call, proj, ids, gap=20, least=55)  # the plus gene spans 50 bases, the minus one 60
    assert info["plus"]["model_genes_added"] == 0 and info["minus"]["model_genes_added"] == 1


def test_exons_from_splice_sites_alone_rank_two_models(tmp_path, monkeypatch):
    """`sites`: a model whose splice sites are right gives the annotated internal exons through the frame-aware
    decoders with no coding track; one whose sites are shifted gives none; the difference's interval says so."""
    GS, GE, SZ = load("prep_gene_structure_labels"), load("genes_eval"), load("splice_zeroshot")
    rng = np.random.default_rng(0)
    n = 400_000
    seq = rng.integers(0, 4, n).astype(np.uint8)
    codons = np.array([c for c in np.ndindex(4, 4, 4) if c not in ((3, 0, 0), (3, 0, 2), (3, 2, 0))], dtype=np.uint8)
    rows, exons = [], []
    for k, s0 in enumerate(range(2000, n - 5000, 4000)):        # a gene: three coding exons of 300, introns GT..AG
        for j, a in enumerate((s0, s0 + 800, s0 + 1600)):
            seq[a:a + 300] = codons[rng.integers(0, len(codons), 100)].ravel()       # an open frame
            rows.append(f"chr1\tX\tCDS\t{a + 1}\t{a + 300}\t.\t+\t0\ttranscript_id \"t{k}\";")
            rows.append(f"chr1\tX\texon\t{a + 1}\t{a + 300}\t.\t+\t.\ttranscript_id \"t{k}\";")
            if j < 2:
                seq[a + 300:a + 302] = [2, 3]
            if j > 0:
                seq[a - 2:a] = [0, 2]
        seq[s0:s0 + 3] = [0, 3, 2]
        exons.append((s0 + 800, s0 + 1100))
    g = tmp_path / "genome" / "toy"
    g.mkdir(parents=True)
    seq.tofile(g / "bases.u8")
    pl.DataFrame(dict(chrom=["chr1"], start=[0], end=[n], offset=[0])).write_parquet(g / "contigs.parquet")
    (tmp_path / "a.gtf").write_text("\n".join(rows) + "\n")
    for mod in (GS, GE, SZ):
        monkeypatch.setattr(mod, "interim_dir", lambda *a: g)
    GS.main(tmp_path / "lab", name="toy", gtf=tmp_path / "a.gtf", basic_only=False, chrom_prefix="", source="", split=None, projected=False)
    out = tmp_path / "eval"
    SZ.windows(out, name="toy", n=2, seed=0, context=131072, chroms="", keep=None, max_n=0.0)
    win = pl.read_csv(out / "windows.csv")
    good = np.full((win.height, GE.WIN, 4), -10.0, dtype=np.float16)
    inside = 0
    for w, r in enumerate(win.iter_rows(named=True)):
        for a, b in exons:                                       # targets mark the intron's bases next to the exon
            for s0 in (a - 800, a, a + 800):
                lo, hi = s0 - r["start"], s0 + 300 - r["start"]
                if s0 != a - 800 and 0 < lo < GE.WIN:
                    good[w, lo - 1, 1] = 8.0                     # acceptor +
                if s0 != a + 800 and 0 <= hi < GE.WIN:
                    good[w, hi, 0] = 8.0                         # donor +
            inside += r["start"] < a and b < r["end"]
    assert inside > 20
    np.save(out / "good.splice.npy", good)
    np.save(out / "bad.splice.npy", np.roll(good, 7, axis=1))
    GE.sites(out, ["good", "bad"], name="toy", labels=[f"ref={tmp_path / 'lab'}"], windows_csv=None, n_boot=200, seed=0, match_first=False)
    res = json.loads((out / "sites.good.vs.bad.json").read_text())["annotations"]["ref"]
    for key in ("framed_runs", "framed_isoforms", "hmm_runs", "hmm_isoforms"):
        gd, bd = res[key]["good"], res[key]["bad"]
        assert gd["exact"] >= inside - 2 and gd["precision"] > 0.9, (key, gd)
        assert bd["exact"] == 0 and bd["minus_good"]["ci"][1] < 0, (key, bd)
    assert res["hmm_runs"]["good"]["recall"] > res["framed_runs"]["good"]["recall"]      # the hmm also finds end exons
    # the same sites on another scale (under the decoders' thresholds): lost as they are, found again by rank
    np.save(out / "quiet.splice.npy", (good.astype(np.float32) / 8 - 2).astype(np.float16))
    kw = dict(name="toy", labels=[f"ref={tmp_path / 'lab'}"], windows_csv=None, n_boot=50, seed=0)
    GE.sites(out, ["good", "quiet"], match_first=False, **kw)
    GE.sites(out, ["good", "quiet"], match_first=True, **kw)
    own = json.loads((out / "sites.good.vs.quiet.json").read_text())["annotations"]["ref"]
    matched = json.loads((out / "sites.good.vs.quiet.matched.json").read_text())
    assert matched["scale"].startswith("the first") and own["framed_runs"]["quiet"]["exact"] == 0
    for key, v in matched["annotations"]["ref"].items():
        assert v["quiet"]["exact"] == v["good"]["exact"] > 0 and v["quiet"]["minus_good"]["diff"] == 0, key
    assert own["framed_runs"]["quiet"]["precision"] is None                         # no exon called: undefined, not 0
    x = np.array([[[3.0], [1.0], [2.0]]])
    assert GE.match_scale(x, np.array([[[10.0], [30.0], [20.0]]])).ravel().tolist() == [30.0, 10.0, 20.0]
    # the counts and the bootstrap: one window's exons resampled together
    c = GE.exon_counts({"plus": {(0, 1, 5), (1, 2, 9)}, "minus": set()}, {"plus": {(0, 1, 5), (1, 3, 9)}, "minus": {(1, 4, 6)}}, 2)
    assert c.tolist() == [[1, 1, 1], [0, 1, 2]] and GE.f1_counts(c.sum(0)) == pytest.approx(2 / 5)
