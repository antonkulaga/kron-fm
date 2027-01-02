"""donor_score.py: a head scored on people's own haplotypes on held-out windows. On a toy genome with a phased panel:
the windows and people frozen, each saved prediction equal to a forward computed here from the panel's truth (the
right person, both haplotypes, both strands, the shared readout), a context that reaches past its contig, the
memory-capped forward on a float input, a run cut short taken up again. On made-up predictions: the report's numbers
against the same computed plainly, for a model that knows the person, one that does not, one that reads the wrong one."""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F

import kron_core.blocks
from kron_dna import genome as G
from kron_dna import xheads as X
from test_kron_dna_alleles import hap_store
from test_kron_dna_multigenome import genomes  # noqa: F401  (a fixture)

ROOT = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna"
WIN, T = 1024, 6
PEOPLE = ["S0", "S1", "S2", "S3", "liver", "S1"]              # whose cell line each channel is; S1 has two


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def toy(genomes, tmp_path, monkeypatch):
    """The panel, a store binned at 32 bases that observes every channel, the same with the validation people's
    channels unobserved (what a run trains on), a split table and a small model with a head on the store."""
    from kron_core.testing import CausalMixer
    from test_kron_dna_split import small
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    DS, BT = load("donor_score"), load("bin_track_store")
    haps, contigs, bases, truth = hap_store(tmp_path, monkeypatch, genomes["hgt"], "hgt")
    monkeypatch.setattr(DS, "interim_dir", lambda *parts: genomes["root"].joinpath(*parts))
    rng = np.random.default_rng(0)
    n = len(bases)
    dense = rng.integers(0, 200, (n, T), dtype=np.uint8)
    src = tmp_path / "dense"
    src.mkdir()
    dense.tofile(src / "dense.u8")
    ids = [f"ATAC|{p}|E{k}" for k, p in enumerate(PEOPLE)]
    (src / "dense.json").write_text(json.dumps(dict(
        ids=ids, total_bases=n, n_tracks=T, scales=[3.0] * T, assays=["ATAC-seq"] * T, nonzero_mean=[1.0] * T,
        mean_stride=64, encoding="uint8 = log1p(signal)/log1p_scale*255, clipped", genome="hgt",
        tracks=[dict(id=i, biosample=p) for i, p in zip(ids, PEOPLE)])))
    store = tmp_path / "observed"
    BT.main(src, store, bin=32, part=0, parts=1, block_cells=2048)
    (store / "samples.json").write_text(json.dumps(dict(channels=[dict(id=i, biosample_term=p) for i, p in zip(ids, PEOPLE)])))
    trained = tmp_path / "trained"
    shutil.copytree(store, trained)
    rec = json.loads((trained / "binned.json").read_text())
    everywhere = [f"{r['chrom']}:{r['start']}-{r['end']}" for r in contigs.iter_rows(named=True)]
    rec["tracks"] = [dict(id=i, unobserved_contigs=everywhere if p in ("S2", "S3") else []) for i, p in zip(ids, PEOPLE)]
    (trained / "binned.json").write_text(json.dumps(rec))
    split = tmp_path / "split.tsv"
    split.write_text("sample_1000g\tsplit\n" + "".join(f"{p}\t{s}\n" for p, s in (
        ("S0", "train"), ("S1", "train"), ("S2", "validation"), ("S3", "validation"), ("S4", "test"))))
    cfg = G.KronGenomeConfig(**{**small("v2").config.to_dict(), "xheads": [["atac", T, 32]], "xhead_kind": "kron",
                                "xhead_width": 64})
    torch.manual_seed(0)
    model = G.KronGenome(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    torch.save(dict(config=cfg.to_dict(), model=model.state_dict(), step=3), tmp_path / "ck.pt")
    alt = dict(zip(np.fromfile(haps / "offset.i64", dtype=np.int64).tolist(), np.fromfile(haps / "alt.u8", dtype=np.uint8).tolist()))
    return DS, dict(haps=haps, contigs=contigs, bases=bases, truth=truth, alt=alt, dense=dense, store=store,
                    trained=trained, split=split, ck=tmp_path / "ck.pt", model=model.eval())


def haplotype(t, chrom, lo, hi, hap):
    """Bases lo:hi of ``chrom`` with haplotype ``hap``'s alleles (None: the reference), from the panel's truth; N
    outside the contig."""
    r = t["contigs"].filter(pl.col("chrom") == chrom).row(0, named=True)
    out = np.full(hi - lo, 4, dtype=np.uint8)
    a, b = max(lo, r["start"]), min(hi, r["end"])
    piece = t["bases"][r["offset"] + a - r["start"]:r["offset"] + b - r["start"]].copy()
    if hap is not None:
        for o, carry in t["truth"].items():
            k = o - (r["offset"] + a - r["start"])
            if 0 <= k < len(piece) and carry[hap] and o in t["alt"]:
                piece[k] = t["alt"][o]
    out[a - lo:b - lo] = piece
    return out


def forward(t, x, flank, rc=False):
    """The head's log1p signal per 128-base cell of the window, [cells, T], for an input of codes or weights."""
    m = t["model"]
    m.x_active, m.x_span = {"atac"}, (flank, flank + WIN)
    length = x.shape[-1]
    with torch.no_grad():
        m(x[None], torch.zeros(1, length // 16, dtype=torch.long), torch.zeros(1, dtype=torch.long))
    one = torch.ones(T)
    sig = X.signal_of(F.softplus(m.last_x["atac"][0].float()[:, :T]), one, torch.zeros(T, dtype=torch.bool))
    sig = sig.reshape(WIN // 128, -1, T).mean(1)
    return (sig.flip(0) if rc else sig).numpy()


def expected(t, chrom, start, flank, haps, shared, chan):
    """What score must save for one window and one input: both strands averaged, the shared readout first."""
    h1, h2 = (haplotype(t, chrom, start - flank, start + WIN + flank, h) for h in haps)
    p = forward(t, G.haplotype_channels(h1, h2), flank)
    q = forward(t, G.haplotype_channels(G.reverse_complement(h1), G.reverse_complement(h2)), flank, rc=True)
    p = (p + q) / 2
    return np.concatenate([p[:, shared].mean(1, keepdims=True), p[:, chan]], 1), h1, h2


def test_donor_score_on_a_toy_panel(genomes, tmp_path, monkeypatch):  # noqa: F811
    DS, t = toy(genomes, tmp_path, monkeypatch)
    bench = tmp_path / "bench"
    DS.targets(bench, store=t["store"], panel=t["haps"], split=t["split"], part="validation", people=0, windows=3,
               window=WIN, chroms="chr8,chr9", seed=0, name="hgt")
    meta = json.loads((bench / "targets.json").read_text())
    win = pl.read_csv(bench / "windows.csv")
    assert win["bases_offset"].to_list() == [10752, 11776, 13312]                 # tiles of the held-out contigs, on the grid
    assert win["chrom"].to_list() == ["chr8", "chr8", "chr9"] and win["start"].to_list() == [52, 1076, 12]
    assert (meta["people"], meta["panel_rows"], meta["channels"], meta["person_of_channel"]) == (["S2", "S3"], [2, 3], [2, 3], [0, 1])
    tgt = np.load(bench / "target_128.npy")
    want = np.log1p(np.expm1(t["dense"][10752:10752 + WIN, 2:4].astype(np.float64) / 255 * 3.0)).reshape(-1, 128, 2).mean(1)
    assert tgt.shape == (3, 8, 2) and np.allclose(tgt[0], want, atol=2e-2)
    with pytest.raises(Exception, match="frozen"):
        DS.targets(bench, store=t["store"], panel=t["haps"], split=t["split"], part="validation", people=0, windows=3,
                   window=WIN, chroms="chr8,chr9", seed=0, name="hgt")
    with pytest.raises(Exception, match="tiles qualify"):
        DS.targets(tmp_path / "b2", store=t["store"], panel=t["haps"], split=t["split"], part="validation", people=0,
                   windows=4, window=WIN, chroms="chr8,chr9", seed=0, name="hgt")
    DS.targets(tmp_path / "b3", store=t["store"], panel=t["haps"], split=t["split"], part="train", people=1, windows=2,
               window=WIN, chroms="chr8,chr9", seed=1, name="hgt")
    m3 = json.loads((tmp_path / "b3" / "targets.json").read_text())
    assert len(m3["people"]) == 1 and m3["people"][0] in ("S0", "S1")
    assert m3["channels"] == ([0] if m3["people"] == ["S0"] else [1, 5])          # a person's channels, all of them

    kw = dict(head="atac", context=0, trained_store=t["trained"], device="cpu", dtype="fp32", chunk=0, limit=0)
    DS.score(bench, [f"m={t['ck']}"], both_strands=True, **kw)
    ix = json.loads((bench / "pred" / "m" / "index.json").read_text())
    assert ix["inputs"] == ["reference", "reference again", "S2", "S3"] and ix["shared_rows"] == [0, 1, 5]
    assert ix["shared_people"] == 2 and ix["own_row_trained"] == [False, False]
    pred = np.load(bench / "pred" / "m" / "tracks_128.npy")
    assert pred.shape == (3, 4, 8, 3) and np.isfinite(pred).all() and np.array_equal(pred[:, 0], pred[:, 1])
    changed = np.load(bench / "pred" / "m" / "changed.npy")
    for k, person, haps in ((2, 1, (6, 7)), (0, 0, (4, 5))):                      # S3 on chr9, S2 on chr8
        r = win.row(k, named=True)
        exp, h1, h2 = expected(t, r["chrom"], r["start"], 0, haps, [0, 1, 5], [2, 3])
        ref = haplotype(t, r["chrom"], r["start"], r["end"], None)
        assert np.allclose(pred[k, 2 + person], exp, atol=1e-5)
        assert tuple(changed[k, person]) == (int((h1 != ref).sum() + (h2 != ref).sum()), int((h1 != h2).sum()))
        assert changed[k, person, 1] > 0 and not np.allclose(pred[k, 2 + person], pred[k, 0], atol=1e-4)
        assert not np.allclose(pred[k, 2 + person], pred[k, 3 - person], atol=1e-4)   # the other person reads otherwise
        assert np.allclose(pred[k, 0], expected(t, r["chrom"], r["start"], 0, (None, None), [0, 1, 5], [2, 3])[0], atol=1e-5)
    # one strand; the reference as integer codes gives what its float input gave
    DS.score(bench, [f"one={t['ck']}"], both_strands=False, **kw)
    one = np.load(bench / "pred" / "one" / "tracks_128.npy")
    r = win.row(2, named=True)
    codes = forward(t, torch.from_numpy(haplotype(t, r["chrom"], r["start"], r["end"], None)).long(), 0)
    assert np.allclose(one[2, 0, :, 1:], codes[:, [2, 3]], atol=1e-5) and not np.allclose(one, pred, atol=1e-4)
    # a context that reaches past both contigs' starts (unknown bases there, never the neighbour's), whole and capped
    wide = {**kw, "context": WIN + 512}
    DS.score(bench, [f"wide={t['ck']}"], both_strands=True, **wide)
    DS.score(bench, [f"capped={t['ck']}"], both_strands=True, **{**wide, "chunk": 256})
    w, c = (np.load(bench / "pred" / x / "tracks_128.npy") for x in ("wide", "capped"))
    assert np.allclose(w, c, atol=1e-4) and not np.allclose(w, pred, atol=1e-4)
    r = win.row(0, named=True)
    assert np.allclose(w[0, 2], expected(t, r["chrom"], r["start"], 256, (4, 5), [0, 1, 5], [2, 3])[0], atol=1e-5)
    # a run cut short after window 0 goes on, and only with the options it had
    again = bench / "pred" / "again"
    shutil.copytree(bench / "pred" / "m", again)
    setup = {k: v for k, v in ix.items() if k != "seconds"} | {"label": "again"}
    (again / "partial.json").write_text(json.dumps(setup))
    (again / "index.json").unlink()
    part = np.lib.format.open_memmap(again / "tracks_128.npy", mode="r+")
    part[1:] = 0
    part.flush()
    del part
    np.save(again / "done.npy", np.array([True, False, False]))
    with pytest.raises(Exception, match="other options"):
        DS.score(bench, [f"again={t['ck']}"], both_strands=False, **kw)
    DS.score(bench, [f"again={t['ck']}"], both_strands=True, **kw)
    assert np.array_equal(np.load(again / "tracks_128.npy"), pred) and not (again / "partial.json").exists()
    assert np.array_equal(np.load(again / "changed.npy"), changed)
    with pytest.raises(Exception, match="exists"):
        DS.score(bench, [f"m={t['ck']}"], both_strands=True, **kw)
    with pytest.raises(Exception, match="no head"):
        DS.score(bench, [f"x={t['ck']}"], both_strands=True, **{**kw, "head": "dnase"})
    with pytest.raises(Exception, match="give --trained-store"):
        DS.score(bench, [f"x={t['ck']}"], both_strands=True, **{**kw, "trained_store": None})
    # a store that observes everyone: the scored channels have rows of their own, and the report reads through them
    DS.score(bench, [f"observed={t['ck']}"], both_strands=True, **{**kw, "trained_store": t["store"]})
    DS.report(bench, labels="^(m|observed)$", peak_share=0.25, n_boot=50, seed=0)
    res = json.loads((bench / "report.json").read_text())["labels"]
    assert set(res) == {"m", "observed"} and set(res["m"]["pearson"]) == {"shared_readout"}
    assert set(res["observed"]["pearson"]) == {"shared_readout", "own_row"} and res["observed"]["channels_with_a_trained_row"] == 2
    assert res["m"]["person_specific"]["shared_readout"]["people"] == 2
    assert res["m"]["pearson"]["shared_readout"]["repeat_minus_reference"]["value"] == 0.0
    assert res["m"]["person_specific"]["shared_readout"]["rms_between_reference_runs"] == 0.0
    assert res["m"]["person_specific"]["shared_readout"]["rms_change"] > 0


def made_up(bench, label, pred, own_trained, tgt, person, names):
    d = bench / "pred" / label
    d.mkdir(parents=True)
    np.save(d / "tracks_128.npy", pred.astype(np.float32))
    (d / "index.json").write_text(json.dumps(dict(
        label=label, step=1, context=8192, windows=list(range(len(tgt))), inputs=["reference", "reference again"] + names,
        shared_rows=[7, 8], shared_people=2, own_row_trained=own_trained)))


def test_the_report_tells_a_model_that_knows_the_person(tmp_path):
    DS = load("donor_score")
    rng = np.random.default_rng(1)
    w, cells, names, person = 12, 64, ["P0", "P1", "P2", "P3"], np.array([0, 1, 2, 3, 3])
    base = rng.gamma(1.0, 1.0, (w, cells))
    dev = 0.3 * rng.standard_normal((w, cells, 4))
    gain, level = np.array([1.0, 2.0, 0.5, 1.5, 1.2]), np.array([0.0, 1.0, 0.3, 0.2, 0.7])
    tgt = (gain * (base[..., None] + dev[..., person] + 0.05 * rng.standard_normal((w, cells, 5))) + level).astype(np.float32)
    bench = tmp_path / "bench"
    bench.mkdir()
    np.save(bench / "target_128.npy", tgt)
    (bench / "targets.json").write_text(json.dumps(dict(part="validation", people=names, person_of_channel=person.tolist(),
                                                        channel_ids=[f"c{k}" for k in range(5)])))

    def pred_of(person_part):                                   # [w, cells, people] -> [w, inputs, cells, 1 + channels]
        ref = base + 0.01 * rng.standard_normal((w, cells))
        rows = [ref, ref + 1e-4 * rng.standard_normal((w, cells))] + [ref + person_part[..., p] for p in range(4)]
        return np.repeat(np.stack(rows, 1)[..., None], 6, -1)

    made_up(bench, "knows", pred_of(0.8 * dev), [True] * 5, tgt, person, names)
    made_up(bench, "blind", pred_of(0.3 * rng.standard_normal((w, cells, 4))), [False] * 5, tgt, person, names)
    made_up(bench, "wrong", pred_of(0.8 * np.roll(dev, -1, axis=-1)), [False] * 5, tgt, person, names)   # p reads p + 1
    DS.report(bench, labels="", peak_share=0.1, n_boot=300, seed=0)
    res = json.loads((bench / "report.json").read_text())["labels"]
    know, blind, wrong = (res[k] for k in ("knows", "blind", "wrong"))
    # the numbers, computed plainly
    pred = np.load(bench / "pred" / "knows" / "tracks_128.npy").astype(np.float64)
    z = (tgt.astype(np.float64) - tgt.astype(np.float64).mean((0, 1))) / tgt.astype(np.float64).std((0, 1))
    meas = np.stack([z[..., person == p].mean(-1) for p in range(4)], -1)
    change = np.stack([pred[:, 2 + p, :, 0] - pred[:, 0, :, 0] for p in range(4)], -1)
    d_m, d_p = meas - meas.mean(-1, keepdims=True), change - change.mean(-1, keepdims=True)
    plain = float(np.corrcoef(d_p.ravel(), d_m.ravel())[0, 1])
    ps = know["person_specific"]["shared_readout"]
    assert ps["all_cells"]["value"] == pytest.approx(plain, abs=1e-9) and plain > 0.8
    assert ps["all_cells"]["ci"][0] > 0.7 and ps["all_cells"]["people_above_zero"] == 4 and ps["people"] == 4
    assert all(s < 0 for s in ps["all_cells"]["shifted"]) and len(ps["all_cells"]["shifted"]) == 3
    assert ps["all_cells"]["per_person"]["P2"] == pytest.approx(float(np.corrcoef(d_p[..., 2].ravel(), d_m[..., 2].ravel())[0, 1]), abs=1e-9)
    level_ = meas.mean(-1)
    peak = level_ >= np.sort(level_.ravel())[-int(0.1 * level_.size)]
    assert ps["peak_cells"]["value"] == pytest.approx(float(np.corrcoef(d_p[peak].ravel(), d_m[peak].ravel())[0, 1]), abs=1e-9)
    assert ps["peak_cells"]["cells"] == int(peak.sum())
    assert ps["rms_change"] == pytest.approx(float(np.sqrt((change ** 2).mean())), rel=1e-9)
    assert ps["rms_between_reference_runs"] < 1e-3 < ps["rms_change"]
    assert set(know["pearson"]) == set(know["person_specific"]) == {"shared_readout", "own_row"}
    assert set(blind["pearson"]) == {"shared_readout"}
    pe = know["pearson"]["shared_readout"]
    r_own = [float(np.corrcoef(pred[:, 2 + person[c], :, 0].ravel(), tgt[:, :, c].ravel())[0, 1]) for c in range(5)]
    r_ref = [float(np.corrcoef(pred[:, 0, :, 0].ravel(), tgt[:, :, c].ravel())[0, 1]) for c in range(5)]
    r_other = [float(np.mean([np.corrcoef(pred[:, 2 + q, :, 0].ravel(), tgt[:, :, c].ravel())[0, 1]
                              for q in range(4) if q != person[c]])) for c in range(5)]
    assert pe["own_haplotypes"]["value"] == pytest.approx(np.mean(r_own), abs=1e-9)
    assert pe["own_minus_reference"]["value"] == pytest.approx(np.mean(r_own) - np.mean(r_ref), abs=1e-9)
    assert pe["own_minus_another"]["value"] == pytest.approx(np.mean(r_own) - np.mean(r_other), abs=1e-9)
    assert pe["own_minus_reference"]["ci"][0] > 0 and pe["own_minus_another"]["ci"][0] > 0 and pe["channels"] == 5
    assert abs(pe["repeat_minus_reference"]["value"]) < 1e-4
    table = pl.read_csv(bench / "channels.csv").filter((pl.col("label") == "knows") & (pl.col("readout") == "shared_readout"))
    assert table["own_haplotypes"].to_list() == pytest.approx(r_own, abs=1e-9) and table["person"].to_list() == ["P0", "P1", "P2", "P3", "P3"]
    # a model that knows nothing of the person, and one that reads the next person's genome as this one's
    b = blind["person_specific"]["shared_readout"]["all_cells"]
    assert abs(b["value"]) < 0.05 and b["ci"][0] < 0 < b["ci"][1]
    assert abs(blind["pearson"]["shared_readout"]["own_minus_another"]["value"]) < 0.01 < pe["own_minus_another"]["value"]
    assert blind["pearson"]["shared_readout"]["own_minus_reference"]["value"] < 0      # unrelated change only blurs
    x = wrong["person_specific"]["shared_readout"]["all_cells"]
    assert x["value"] < 0 and x["ci"][1] < 0 and x["shifted"][0] > 0.8 and x["people_above_zero"] == 0
    assert wrong["pearson"]["shared_readout"]["own_minus_another"]["ci"][1] < 0
    # two labels on the same windows: the difference of their matched values, the windows resampled together
    full = json.loads((bench / "report.json").read_text())
    gap = full["pairs"]["knows minus blind"]["shared_readout"]["all_cells"]
    assert gap["value"] == pytest.approx(plain - b["value"], abs=1e-9) and gap["ci"][0] > 0.9 > 0
    assert full["pairs"]["blind minus knows"]["shared_readout"]["all_cells"]["value"] == pytest.approx(-gap["value"])
    assert set(full["pairs"]["knows minus blind"]) == {"shared_readout"}               # the readout both have
    assert gap["ci"][1] - gap["ci"][0] < 0.12                                           # paired: not two intervals added
    rows = np.load(bench / "rows" / "knows.npz")
    assert rows["shared_readout_pearson"].shape == (12, 6, 5, 6) and rows["shared_readout_person_all_cells"].shape == (12, 4, 6)
    assert rows["shared_readout_person_all_cells_shifted"].shape == (3, 12, 4, 6)
