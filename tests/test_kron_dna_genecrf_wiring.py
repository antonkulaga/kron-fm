"""The trained gene decoder in the model, in genome-train and in genes_eval: without the option nothing is added and
every other weight is drawn as before; with it the decoder is its head's part ``crf``, trained under --freeze-core
and named alone by --train-only; ``genome-train --xhead-crf`` trains it on label stores and writes its loss; the
exons of its best path are scored by ``genes_eval.py`` from the saved outputs and the saved decoder."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

import kron_core.blocks
from kron_core.testing import CausalMixer
from kron_dna import cli
from kron_dna import genecrf as GC
from kron_dna import genome as G
import test_kron_dna_multigenome as MGT
import test_kron_dna_xheads_cli as XC
from test_kron_dna_multigenome import genomes, run  # noqa: F401  (genomes is a fixture)

GENE = [f"{k}_{st}" for st in ("plus", "minus") for k in ("cds", "intron", "frame0", "frame1", "frame2")]
SPLICE = ["donor_plus", "acceptor_plus", "donor_minus", "acceptor_minus"]
STRUCT = [f"{k}_{s}" for s in ("plus", "minus") for k in ("tss", "polya", "utr5", "cds", "utr3", "ncexon", "intron")]
ROOT = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def small(**kw) -> G.KronGenome:
    torch.manual_seed(0)
    return G.KronGenome(G.KronGenomeConfig(**dict(dict(d_model=32, n_heads=2, n_layers=2, ff_units=64, stem_channels=8,
                                                       n_down=3, arch="v2", dropout=0.0), **kw)))


def test_absent_it_adds_nothing_and_present_it_is_its_heads_part(monkeypatch, tmp_path):
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    heads = [["genes", len(GENE), 1], ["splice", 4, 1]]
    plain = small(xheads=heads)
    assert G.KronGenomeConfig().xhead_crfs == [] and not any(".crf." in k for k in plain.state_dict())
    with_ = small(xheads=heads, xhead_crfs=[["genes", ["genes", "splice"], GENE + SPLICE, True]])
    crf = with_.xheads["genes"].crf
    n_crf = sum(p.numel() for p in crf.parameters())
    assert n_crf == 6 * 5 + 6 + 8 + 2 + 2 + 5
    assert sum(p.numel() for p in with_.parameters()) == sum(p.numel() for p in plain.parameters()) + n_crf
    a, b = plain.state_dict(), with_.state_dict()
    assert set(b) - set(a) == {f"xheads.genes.crf.{k}" for k in ("weight", "bias", "trans", "ends", "site", "motif")}
    assert all(torch.equal(a[k], b[k]) for k in a)            # every other weight as without the decoder
    seq = torch.randint(0, 4, (2, 256))
    plain.eval(), with_.eval()
    plain(seq), with_(seq)
    assert all(torch.equal(plain.last_x[k], with_.last_x[k]) for k in plain.last_x)     # the heads do not read it
    # --freeze-core trains it with its head; --train-only names it alone
    frozen, trained = G.train_only(with_, "xheads.genes.crf")
    assert trained == n_crf and all(p.requires_grad == ("xheads.genes.crf." in n) for n, p in with_.named_parameters())
    G.freeze_core(with_)
    assert all(p.requires_grad for p in crf.parameters()) and not with_.stem.weight.requires_grad
    # the loss reaches the decoder and, through the heads' outputs, the heads
    with_.train()
    with_(seq)
    logits = torch.cat([with_.last_x["genes"], with_.last_x["splice"]], -1)
    path = np.zeros((2, 2, 256), np.int64)
    path[0, 0, 100:106] = [1, 2, 3, 1, 2, 3]
    loss, info = crf.nll(logits, GENE + SPLICE, GC.path_labels(path), seq)
    loss.backward()
    assert info["bases"] == 4 * 256 and crf.trans.grad.abs().sum() > 0 and crf.motif.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in with_.xheads["splice"].named_parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in with_.xheads["genes"].named_parameters()
               if not n.startswith("crf."))
    # saved and loaded with the model
    with torch.no_grad():
        crf.trans.add_(1.5)
    torch.save(dict(config=with_.config.to_dict(), model=with_.state_dict(), step=3), tmp_path / "ck.pt")
    back, _ = G.load_checkpoint(tmp_path / "ck.pt")
    assert torch.equal(back.xheads["genes"].crf.trans, crf.trans) and back.xheads["genes"].crf.kinds == crf.kinds
    with pytest.raises(ValueError, match="xhead_crfs"):
        small(xheads=heads, xhead_crfs=[["nope", ["nope"], GENE, True]])


class StubWithDecoder(XC.StubWithHeads):
    """The stand-in model with the decoders its config names, attached as KronGenome attaches them."""

    def __init__(self, config):
        super().__init__(config)
        GC.attach(self.xheads, config.xhead_crfs)


def label_stores(root: Path, primary: Path) -> tuple[Path, Path]:
    """A gene store (cds, intron and frame channels) and a splice store over the primary genome: on both strands a
    two-exon gene every 500 bases (exon 30, intron 100, exon 33), and every fourth plus gene in a frame of its own."""
    total = int(np.fromfile(primary / "bases.u8", dtype=np.uint8).size)
    gene, splice = np.zeros(total, dtype=np.uint16), np.zeros(total, dtype=np.uint8)
    gb, sb = {n: k for k, n in enumerate(GENE)}, {n: k for k, n in enumerate(SPLICE)}
    for k, s0 in enumerate(range(100, total - 400, 500)):
        st = "plus" if k % 2 == 0 else "minus"
        exons = [(s0, s0 + 30), (s0 + 130, s0 + 163)]
        order = [x for a, b in exons for x in range(a, b)]
        if st == "minus":
            order = order[::-1]
        shift = 1 if k % 8 == 0 else 0                # a frame that does not start at a codon's first base
        for i, x in enumerate(order):
            gene[x] |= (1 << gb[f"cds_{st}"]) | (1 << gb[f"frame{(i + shift) % 3}_{st}"])
        gene[s0 + 30:s0 + 130] |= 1 << gb[f"intron_{st}"]
        first, last = (s0 + 30, s0 + 129) if st == "plus" else (s0 + 129, s0 + 30)
        splice[first] |= 1 << sb[f"donor_{st}"]
        splice[last] |= 1 << sb[f"acceptor_{st}"]
    out = []
    for name, arr, bits, stem in (("genes", gene, gb, "labels"), ("sites", splice, sb, "splice")):
        d = root / name
        d.mkdir()
        arr.tofile(d / f"{stem}.u{8 * arr.dtype.itemsize}")
        (d / f"{stem}.json").write_text(json.dumps(dict(
            genome="hgt", total_bases=total, dtype=str(arr.dtype), bits=bits, definition=f"toy {name}",
            **{f"{stem}_sha256": "x"}, check={n: dict(sites=int(((arr >> b) & 1).sum())) for n, b in bits.items()})))
        out.append(d)
    return out[0], out[1]


def test_genome_train_trains_the_decoder_with_its_heads(genomes, tmp_path, monkeypatch):  # noqa: F811
    root, parent, store, child = XC.setup(genomes, tmp_path, monkeypatch)
    monkeypatch.setattr(G, "KronGenome", StubWithDecoder)
    gd, sd = label_stores(tmp_path, genomes["hgt"])
    args = [a if a != "splice:2" else f"splice:{sd}" for a in child] + ["--xhead", f"genes:{gd}", "--rc"]
    plain = tmp_path / "plain"
    res, _ = run(cli, monkeypatch, root, plain, args)
    assert res.exit_code == 0, res.output + repr(res.exception)
    out = tmp_path / "child"
    res, _ = run(cli, monkeypatch, root, out, args + ["--xhead-crf", "genes=0.5:splice"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    said = MGT.flat(res.output + ((out / "train.log").read_text() if (out / "train.log").exists() else ""))
    assert "--xhead-crf: genes gets a gene decoder trained with it, on the outputs of ['genes', 'splice']" in said
    assert "its donor and acceptor moves the splice channels" in said
    assert "--xhead-crf genes: path negative log-likelihood per base (lower is better)" in said
    f = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    p = torch.load(plain / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert f["config"]["xhead_crfs"] == [["genes", ["genes", "splice"], GENE + SPLICE, True]]
    assert p["config"]["xhead_crfs"] == [] and not any(".crf." in k for k in p["model"])
    crf_keys = {k for k in f["model"] if ".crf." in k}
    assert crf_keys == {f"xheads.genes.crf.{k}" for k in ("weight", "bias", "trans", "ends", "site", "motif")}
    assert set(f["model"]) - crf_keys == set(p["model"])
    assert all(f["model"][k].shape == p["model"][k].shape for k in p["model"])          # nothing else changed size
    fresh = GC.GeneCRF.from_ids(GENE + SPLICE)
    assert not torch.equal(f["model"]["xheads.genes.crf.trans"], fresh.trans)           # it trained
    assert not torch.equal(f["model"]["xheads.genes.crf.site"], fresh.site)
    assert not torch.equal(f["model"]["xheads.genes.crf.motif"], fresh.motif)
    c = pl.read_csv(out / "xhead_crf.csv")
    seen = c.filter(pl.col("labelled_bases") > 0)
    nll = seen["train_nll_per_base"].cast(pl.Float64).to_numpy()
    assert seen.height > 0 and np.isfinite(nll).all()
    assert (nll > 0).all() and c["bases_made_unknown"].sum() > 0          # the genes in a frame of their own
    assert not (plain / "xhead_crf.csv").exists()
    # the heads' own loss is as without the decoder until the first update (the decoder's term is added, not mixed in)
    first = lambda o: pl.read_csv(o / "xheads.csv").filter((pl.col("head") == "genes") & (pl.col("updates") > 0)).sort(
        "step")["train_loss"].cast(pl.Float64)[0]
    assert first(out) == pytest.approx(first(plain), rel=1e-4)
    for bad in ("nohead=0.5", "genes=0", "genes", "genes=0.5:dnase", "splice=0.5", "genes=0.5:genes"):
        res, _ = run(cli, monkeypatch, root, tmp_path / "bad", args + ["--xhead-crf", bad])
        assert res.exit_code != 0 and "--xhead-crf" in res.output, bad
    res, _ = run(cli, monkeypatch, root, tmp_path / "bad", args + ["--xhead-crf", "genes=0.5:splice", "--xhead-cycle",
                                                                    "genes,dnase;splice"])
    assert res.exit_code != 0 and "same groups" in MGT.flat(res.output)
    # --train-only names the decoder alone: nothing else of the model moves
    alone = tmp_path / "alone"
    res, _ = run(cli, monkeypatch, root, alone, args + ["--xhead-crf", "genes=0.5:splice", "--train-only",
                                                         "xheads.genes.crf", "--xhead-only", "0"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    a = torch.load(alone / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
    init = torch.load(parent / "checkpoint.pt", map_location="cpu", weights_only=False)["model"]
    assert not torch.equal(a["xheads.genes.crf.trans"], fresh.trans)
    assert all(torch.equal(a[k], init[k]) for k in init)


def test_genes_eval_scores_the_saved_decoder(tmp_path):
    GE = load("genes_eval")
    t = 600
    code = {b: i for i, b in enumerate("ACGT")}
    seq = ["C"] * t
    seq[100:160] = list("ATG" + "GCC" * 19)
    seq[160:162], seq[258:260] = "GT", "AG"
    seq[260:323] = list("GCC" * 20 + "TAA")
    seq = np.array([code[c] for c in seq], np.int64)
    at = {i: k for k, i in enumerate(STRUCT)}
    pred = np.full((2, t, 14), -5.0, np.float16)
    pred[0, 93:168, at["cds_plus"]] = pred[0, 252:331, at["cds_plus"]] = 5
    pred[0, 155:266, at["intron_plus"]] = 5
    splice = np.full((2, t, 4), -9.0, np.float16)
    splice[0, 160, 0] = splice[0, 259, 1] = 9
    frame = np.full((2, t, 6), -5.0, np.float16)
    lab = np.zeros((2, t, 14), bool)
    lab[0, 100:160, at["cds_plus"]] = lab[0, 260:323, at["cds_plus"]] = True
    lab[0, 160:260, at["intron_plus"]] = True
    for a, b in ((100, 160), (260, 323)):
        for x in range(a, b):
            frame[0, x, (x - a) % 3] = 5
    # the second window: the same gene on the minus strand
    swap = [STRUCT.index(i[:-4] + "minus" if i.endswith("plus") else i[:-5] + "plus") for i in STRUCT]
    pred[1], lab[1] = pred[0, ::-1][:, swap], lab[0, ::-1][:, swap]
    splice[1], frame[1] = splice[0, ::-1][:, [2, 3, 0, 1]], frame[0, ::-1][:, [3, 4, 5, 0, 1, 2]]
    seqs = [seq, (3 - seq)[::-1].copy()]
    ids = STRUCT + GE.SPLICE_IDS + GE.FRAME_IDS
    crf = GC.GeneCRF.from_ids(ids)
    assert crf.kinds == [i[:-5] for i in STRUCT[:7]] + ["frame0", "frame1", "frame2"] and crf.sites
    out = tmp_path / "eval"
    out.mkdir()
    GC.save_decoder(out / "m.crf.pt", crf, ids, checkpoint="ck.pt", step=7)
    info = dict(label="m", checkpoint="ck.pt", step=7, genome="toy")
    GE.finish(out, dict(info), pred, {"new": lab}, STRUCT, splice, seqs, None, frame=frame)
    r = json.loads((out / "m.genes.json").read_text())["annotations"]["new"]
    v = r["cds_exon_variants"]["crf"]
    assert r["cds_exon_f1_crf"] == 1.0
    assert v["per_strand"]["plus"]["exact"] == 2 and v["per_strand"]["minus"]["exact"] == 2
    # a decoder saved from another checkpoint is not scored; without the file nothing changes
    GC.save_decoder(out / "o.crf.pt", crf, ids, checkpoint="ck.pt", step=8)
    GE.finish(out, dict(info, label="o"), pred, {"new": lab}, STRUCT, splice, seqs, None, frame=frame)
    GE.finish(out, dict(info, label="n"), pred, {"new": lab}, STRUCT, splice, seqs, None, frame=frame)
    for label in ("o", "n"):
        other = json.loads((out / f"{label}.genes.json").read_text())["annotations"]["new"]
        assert "cds_exon_f1_crf" not in other and other["cds_exon_f1_hmm"] == r["cds_exon_f1_hmm"]
    # a decoder that reads channels the saved outputs lack (no frame output) is not scored either
    GC.save_decoder(out / "q.crf.pt", crf, ids, checkpoint="ck.pt", step=7)
    GE.finish(out, dict(info, label="q"), pred, {"new": lab}, STRUCT, splice, seqs, None, frame=None)
    assert "cds_exon_f1_crf" not in json.loads((out / "q.genes.json").read_text())["annotations"]["new"]


def test_genes_eval_score_saves_a_checkpoints_decoder_and_rescore_decodes_again(tmp_path, monkeypatch):
    """``score`` on a checkpoint whose genes head has a decoder: the decoder is saved beside the logits with the
    checkpoint's weights, its exons are scored, and ``rescore`` gives the same without the checkpoint."""
    from test_kron_dna_split import small as split_small
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    GS, GE, SZ = load("prep_gene_structure_labels"), load("genes_eval"), load("splice_zeroshot")
    rng = np.random.default_rng(0)
    n = 300_000
    seq = rng.integers(0, 4, n).astype(np.uint8)
    rows = []
    for k, s0 in enumerate(range(1000, n - 5000, 20_000)):      # genes: exon, GT..AG intron, exon; ATG at the start
        seq[s0:s0 + 3] = [0, 3, 2]
        seq[s0 + 300:s0 + 302] = [2, 3]
        seq[s0 + 798:s0 + 800] = [0, 2]
        rows += [f"chr1\tX\texon\t{s0 + 1}\t{s0 + 300}\t.\t+\t.\ttranscript_id \"t{k}\";",
                 f"chr1\tX\texon\t{s0 + 801}\t{s0 + 1100}\t.\t+\t.\ttranscript_id \"t{k}\";",
                 f"chr1\tX\tCDS\t{s0 + 1}\t{s0 + 300}\t.\t+\t.\ttranscript_id \"t{k}\";",
                 f"chr1\tX\tstart_codon\t{s0 + 1}\t{s0 + 3}\t.\t+\t.\ttranscript_id \"t{k}\";"]
    g = tmp_path / "genome" / "toy"
    g.mkdir(parents=True)
    seq.tofile(g / "bases.u8")
    pl.DataFrame(dict(chrom=["chr1"], start=[0], end=[n], offset=[0])).write_parquet(g / "contigs.parquet")
    (tmp_path / "new.gtf").write_text("\n".join(rows) + "\n")
    for mod in (GS, GE, SZ):
        monkeypatch.setattr(mod, "interim_dir", lambda *a: g)
    GS.main(tmp_path / "new", name="toy", gtf=tmp_path / "new.gtf", basic_only=False, chrom_prefix="", source="",
            split=None, projected=False)
    ids = STRUCT + SPLICE
    cfg = G.KronGenomeConfig(**{**split_small("v2").config.to_dict(), "xheads": [["genes", 14], ["splice", 4]],
                                "xhead_kind": "kron", "xhead_bin": 4, "xhead_width": 64,
                                "xhead_crfs": [["genes", ["genes", "splice"], ids, True]]})
    torch.manual_seed(0)
    model = G.KronGenome(cfg)
    with torch.no_grad():
        model.xheads["genes"].crf.trans.add_(0.25)             # not the weights a fresh decoder has
    torch.save(dict(config=cfg.to_dict(), model=model.state_dict(), step=7), tmp_path / "ck.pt")
    out = tmp_path / "eval"
    SZ.windows(out, name="toy", n=1, seed=0, context=131072, chroms="", keep=None, max_n=0.0)
    labs = [f"new={tmp_path / 'new'}"]
    GE.score(out, [f"m={tmp_path / 'ck.pt'}"], name="toy", labels=labs, windows_csv=None, head="genes",
             splice_head="splice", frame_head="frame", context=131072, device="cpu", dtype="fp32", shard="", chunk=0,
             hint=None, hint_skip=0.0)
    crf, saved = GC.load_decoder(out / "m.crf.pt")
    assert saved["ids"] == ids and saved["step"] == 7 and saved["checkpoint"] == str(tmp_path / "ck.pt")
    assert torch.equal(crf.trans, model.xheads["genes"].crf.trans) and crf.kinds == [i[:-5] for i in STRUCT[:7]]
    r = json.loads((out / "m.genes.json").read_text())["annotations"]["new"]
    assert "cds_exon_f1_crf" in r and set(r["cds_exon_variants"]["crf"]["per_strand"]) == {"plus", "minus"}
    # the decoder's own exons, from the saved outputs: what finish scored
    want = crf.exons([np.load(out / "m.genes.npy"), np.load(out / "m.splice.npy")], ids,
                     GE.seqs_of("toy", pl.read_csv(out / "windows.csv")))
    assert r["cds_exon_variants"]["crf"]["per_strand"]["plus"]["predicted"] == len(want["plus"])
    assert r["cds_exon_variants"]["crf"]["per_strand"]["minus"]["predicted"] == len(want["minus"])
    GE.rescore(out, "m", labels=labs, windows_csv=None)
    again = json.loads((out / "m.genes.json").read_text())["annotations"]["new"]
    assert again["cds_exon_variants"]["crf"] == r["cds_exon_variants"]["crf"]
