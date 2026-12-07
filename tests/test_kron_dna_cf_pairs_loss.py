"""genome-train --cf-pairs (JEPA step 2c): measured counterfactual pairs as a sign loss on a head's predicted
alt-minus-ref change. Units: the alternative window (substitution, long block, silenced element), the channels a
row reads, the held-out refusal and the split filter. End to end on the CPU with the stand-in model with heads."""
from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
import torch

from kron_dna import cfpairs as CF
from kron_dna import cli
import test_kron_dna_multigenome as MGT
import test_kron_dna_xheads_cli as XT
from test_kron_dna_multigenome import genomes, run  # noqa: F401  (genomes is a fixture)

LETTERS = "ACGTN"


def pair(**kw) -> CF.Pair:
    base = dict(chrom="c", pos=10, ref="A", alt="G", read_pos=12, head="h", channels=np.array([0]), sign=1.0,
                weight=1.0, del_span=None)
    return CF.Pair(**dict(base, **kw))


def test_alt_of_substitution_block_indel_and_silenced_element():
    seq = np.array([0, 1, 2, 3] * 8, dtype=np.int64)          # ACGT...
    got = CF.alt_of(seq, pair(pos=4, ref="A", alt="T"), 0)
    assert got[4] == 3 and np.array_equal(np.delete(got, 4), np.delete(seq, 4))
    long_ref = "".join(LETTERS[c] for c in seq[2:20])
    long_alt = "T" + long_ref[1:-1] + "A"
    got = CF.alt_of(seq, pair(pos=2, ref=long_ref, alt=long_alt), 0)
    assert got[2] == 3 and got[19] == 0 and len(got) == len(seq)          # a block longer than 64 bases is fine too
    assert CF.alt_of(seq, pair(pos=4, ref="C", alt="T"), 0) is None       # the reference does not hold ref
    got = CF.alt_of(seq, pair(pos=4, ref="AC", alt="A"), 0)               # a deletion keeps the window's length
    assert len(got) == len(seq) and got[-1] == 4
    got = CF.alt_of(seq, pair(ref="", alt="", del_span=(105, 110)), 100)  # silenced: N over the element
    assert (got[5:10] == 4).all() and np.array_equal(got[:5], seq[:5]) and np.array_equal(got[10:], seq[10:])


def test_channels_for():
    ids = ["a_P", "a_M", "b", "c_P", "c_M"]
    assert CF.channels_for(ids, ["b", "c_M", "zz"], None).tolist() == [2, 4]
    assert CF.channels_for(ids, [], "+").tolist() == [0, 2, 3]
    assert CF.channels_for(ids, [], "-").tolist() == [1, 2, 4]
    assert CF.channels_for(ids, None, None).tolist() == [0, 1, 2, 3, 4]


def table(rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema={"chrom": pl.Utf8, "pos": pl.Int64, "ref": pl.Utf8, "alt": pl.Utf8,
                                      "read_pos": pl.Int64, "head": pl.Utf8, "channel_ids": pl.List(pl.Utf8),
                                      "effect": pl.Float64, "weight": pl.Float64, "split": pl.Utf8}, orient="row")


def test_load_refuses_held_out_train_rows_and_keeps_train_only(tmp_path):
    ok = table([("chr1", 100, "A", "G", 120, "dnase", ["F0"], 1.0, 1.0, "train"),
                ("chr3", 100, "A", "G", 120, "dnase", ["F0"], -1.0, 1.0, "pair_test"),
                ("chr1", 300, "A", "G", 320, "other", [], 1.0, 1.0, "train"),
                ("chr1", 500, "A", "G", 520, "dnase", [], 0.0, 0.0, "train")])
    ok.write_parquet(tmp_path / "ok.parquet")
    cf = CF.CfPairs([tmp_path / "ok.parquet"], {"dnase": ["F0", "F1"]}, {"chr8", "chr9"}, 1024)
    assert len(cf.pairs) == 1 and cf.pairs[0].chrom == "chr1" and cf.pairs[0].sign == 1.0   # weight 0 and unknown head out
    bad = table([("chr8", 100, "A", "G", 120, "dnase", ["F0"], 1.0, 1.0, "train")])
    bad.write_parquet(tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="held-out"):
        CF.CfPairs([tmp_path / "bad.parquet"], {"dnase": ["F0"]}, {"chr8", "chr9"}, 1024)


def test_pairs_through_the_cli(genomes, tmp_path, monkeypatch):
    """A child run with a head and --cf-pairs: the pair loss runs every step on train rows only (both windows of a
    pair reach the model, the alternative differing at the variant), cf.csv is written, the run record carries the
    counts, and the head's parameters get the pair loss's gradient."""
    root, parent, store, child = XT.setup(genomes, tmp_path, monkeypatch)
    bases = np.fromfile(genomes["hgt"] / "bases.u8", dtype=np.uint8)
    idx = pl.read_parquet(genomes["hgt"] / "contigs.parquet")
    off = {r["chrom"]: r["offset"] for r in idx.iter_rows(named=True)}
    rows = []
    for k, (chrom, pos) in enumerate([("chr1", 1500), ("chr1", 3000), ("chr2", 2000), ("chr3", 300)]):
        ref = LETTERS[int(bases[off[chrom] + pos])]
        alt = "A" if ref != "A" else "C"
        rows.append((chrom, pos, ref, alt, pos + 40, "dnase", ["F1"], (-1.0) ** k, 1.0,
                     "pair_test" if chrom == "chr3" else "train"))
    table(rows).write_parquet(tmp_path / "pairs.parquet")
    XT.SEQS.clear()
    out = tmp_path / "cf"
    res, _ = run(cli, monkeypatch, root, out, child + ["--cf-pairs", str(tmp_path / "pairs.parquet"), "--cf-weight",
                                                       "1.0", "--cf-batch", "2", "--cf-window", "1024"])
    assert res.exit_code == 0, res.output + repr(res.exception)
    assert "--cf-pairs: 3 train pairs" in MGT.flat(res.output)
    log = pl.read_csv(out / "cf.csv")
    assert log.height == XT.STEPS - 4 and (log["pairs"] == 2).all()
    assert all(math.isfinite(v) for v in log["loss"].to_list())
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["run_record"]["cf_pairs"]["pairs"] == 3
    # pairs reach the model as reference/alternative windows of --cf-window bases differing at one base
    cf_seqs = [s for s in XT.SEQS if s.shape[-1] == 1024 and s.shape[0] % 2 == 0]
    diffs = [int((s[0] != s[1]).sum()) for s in cf_seqs if s.shape[0] >= 2]
    assert diffs and min(diffs) == 1


def test_option_checks(genomes, tmp_path, monkeypatch):
    root, parent, store, child = XT.setup(genomes, tmp_path, monkeypatch)
    res, _ = run(cli, monkeypatch, root, tmp_path / "bad", child + ["--cf-weight", "1.0"])
    assert res.exit_code != 0 and "needs --cf-pairs" in MGT.flat(res.output)


def test_tables_drawn_evenly_and_crispri_absences_unsigned(tmp_path):
    big = table([("chr1", 100 + 10 * k, "A", "G", 120 + 10 * k, "dnase", ["F0"], 1.0, 1.0, "train") for k in range(90)])
    small = table([("chr2", 100 + 10 * k, "A", "G", 120 + 10 * k, "dnase", ["F0"], 1.0, 1.0, "train") for k in range(10)])
    small = small.with_columns(pl.Series("regulated", [k < 2 for k in range(10)]))
    big.write_parquet(tmp_path / "big.parquet")
    small.write_parquet(tmp_path / "small.parquet")
    cf = CF.CfPairs([tmp_path / "big.parquet", tmp_path / "small.parquet"], {"dnase": ["F0"]}, {"chr8"}, 1024)
    got = cf.sample(np.random.default_rng(0), 2000)
    share = sum(p.table == "small" for p in got) / len(got)
    assert 0.45 < share < 0.55
    signs = [p.sign for p in cf.pairs if p.table == "small"]
    assert signs.count(0.0) == 8 and signs.count(1.0) == 2


def test_pair_loss_ignores_the_training_batch_hidden_mask(monkeypatch):
    """Regression (arm 2's crash, 24 Nov): genome-train leaves the main batch's hidden-block mask on the model; the
    pair windows have another number of bins, so pair_loss must run without it (and without decoding through the
    predictor), and put both back afterwards."""
    import kron_core.blocks
    from kron_core.testing import CausalMixer
    import test_kron_dna_jepa_block as JB
    from kron_dna import genome as G
    from kron_dna import xheads as XH
    monkeypatch.setattr(kron_core.blocks, "kronlstm_mixer", CausalMixer)
    cfg = G.KronGenomeConfig(d_model=32, n_heads=2, n_layers=1, ff_units=64, stem_channels=8, n_down=7, arch="v2",
                             jepa=True, jepa_pred_kind="context", jepa_pred_layers=1, xheads=[["h", 3]])
    m = JB.CpuCoreGenome(cfg).train()
    stale = torch.zeros(1, 64, dtype=torch.bool)
    m.jepa_hidden, m.jepa_decode_pred = stale, True
    rng = np.random.default_rng(0)
    genome = rng.integers(0, 4, 20000).astype(np.uint8)
    contigs = pl.DataFrame({"chrom": ["c1"], "start": [0], "end": [20000], "offset": [0]})
    ref = LETTERS[int(genome[5000])]
    p = pair(chrom="c1", pos=5000, ref=ref, alt="A" if ref != "A" else "C", read_pos=5100, head="h",
             channels=np.array([0, 2]), sign=1.0)
    loss, st = CF.pair_loss(m, [p], contigs, lambda a, b: genome[a:b], {"h": None}, XH.signal_of, 2048, 0.1,
                            torch.device("cpu"), torch.autocast("cpu", enabled=False))
    assert loss is not None and torch.isfinite(loss) and st["pairs"] == 1
    loss.backward()
    assert m.jepa_hidden is stale and m.jepa_decode_pred is True


class _Flat(torch.nn.Module):
    """A stand-in whose head predicts one value per row at ``res`` bases a row: 1 on every reference window's rows,
    1 + ``step`` on every alternative's, whatever the resolution."""

    def __init__(self, res: int, step: float) -> None:
        super().__init__()
        self.config = type("C", (), dict(n_down=5, n_contexts=0))()
        self.res, self.step = res, step
        self.w = torch.nn.Parameter(torch.ones(()))
        self.x_active, self.x_span, self.last_x = None, None, {}

    def forward(self, seqs, seg, ctx):
        lo, hi = self.x_span
        alt = (torch.arange(len(seqs)) % 2).float().view(-1, 1, 1)
        self.last_x = {h: self.w * (1 + self.step * alt).expand(len(seqs), (hi - lo) // self.res, 2)
                       for h in self.x_active}


@pytest.mark.parametrize("sign", [1.0, 0.0])
def test_pair_loss_has_one_scale_at_every_head_resolution(sign):
    """A head on a 32-bp store reads four rows where a 128-bp head reads one: for the same predicted change per
    base the loss is the same (the mean over the read, not the sum, which was four times the change at 32 bp), and
    the stats name the head that took the term."""
    rng = np.random.default_rng(0)
    genome = rng.integers(0, 4, 20000).astype(np.uint8)
    contigs = pl.DataFrame({"chrom": ["c1"], "start": [0], "end": [20000], "offset": [0]})
    ref = LETTERS[int(genome[5000])]
    p = pair(chrom="c1", pos=5000, ref=ref, alt="A" if ref != "A" else "C", read_pos=5100, head="h",
             channels=np.array([0, 1]), sign=sign)
    got = {}
    for res in (128, 32):
        loss, st = CF.pair_loss(_Flat(res, 0.05), [p], contigs, lambda a, b: genome[a:b], {"h": None}, None, 2048,
                                0.1, torch.device("cpu"), torch.autocast("cpu", enabled=False))
        got[res] = float(loss)
        assert st["heads"] == ["h"] and st["pairs"] == 1
    assert got[32] == pytest.approx(got[128], rel=1e-4)         # float32 rounding; the sum was 4 to 16 times off
    want = 0.5 ** 2 / 2 if sign == 0 else math.log1p(math.exp(-0.5))        # a change of .05 at --cf-temp .1
    assert got[128] == pytest.approx(want, rel=1e-4)


def test_masked_base_loss_without_a_target_is_zero_not_nan():
    from kron_dna import genome as G
    logits = torch.randn(2, 6, 4, requires_grad=True)
    none = torch.full((2, 6), -100)
    loss = G.masked_base_loss(logits, none)
    assert float(loss) == 0.0
    loss.backward()
    assert torch.isfinite(logits.grad).all() and not logits.grad.abs().sum()
    assert torch.isnan(torch.nn.functional.cross_entropy(logits.reshape(-1, 4), none.reshape(-1), ignore_index=-100))
    some = none.clone()
    some[0, 1], some[1, 4] = 2, 0
    want = torch.nn.functional.cross_entropy(logits.reshape(-1, 4), some.reshape(-1), ignore_index=-100)
    assert torch.allclose(G.masked_base_loss(logits, some), want)


class _Peak(_Flat):
    """Rows of 128 bases whose alternative rises by ``step`` in the row at the read position and falls by twice
    that in the rows either side: the change at the read position and the change over a flank have opposite signs."""

    def forward(self, seqs, seg, ctx):
        lo, hi = self.x_span
        rows = torch.arange(lo, hi, 128)
        shape = torch.where(rows == self.at, 1.0, torch.where((rows - self.at).abs() == 128, -2.0, 0.0))
        alt = (torch.arange(len(seqs)) % 2).float().view(-1, 1, 1)
        self.last_x = {h: self.w * (2 + self.step * alt * shape.view(1, -1, 1)).expand(len(seqs), len(rows), 2)
                       for h in self.x_active}


def test_bench_readout_is_the_benchmarks_score():
    """--cf-readout bench: linear signal summed over the rows within the flank, log2((alt + 1) / (ref + 1)), which
    is what variant_bench ranks; on a change that rises at the read position and falls beside it the two readouts
    disagree in direction, and each loss follows its own."""
    rng = np.random.default_rng(0)
    genome = rng.integers(0, 4, 20000).astype(np.uint8)
    contigs = pl.DataFrame({"chrom": ["c1"], "start": [0], "end": [20000], "offset": [0]})
    ref = LETTERS[int(genome[5000])]
    p = pair(chrom="c1", pos=5000, ref=ref, alt="A" if ref != "A" else "C", read_pos=5056, head="h",
             channels=np.array([0, 1]), sign=1.0)
    lo = max(((5000 + 5056) // 2 // 128) * 128 - 1024, 0)
    m = _Peak(128, 0.3)
    m.at = ((5056 - lo) // 128) * 128
    args = ([p], contigs, lambda a, b: genome[a:b], {"h": (0, 0)}, lambda v, a, b: v, 2048, 0.1, torch.device("cpu"),
            torch.autocast("cpu", enabled=False))
    _, at_read = CF.pair_loss(m, *args)
    loss, bench = CF.pair_loss(m, *args, readout="bench", flank=192)
    assert at_read["agree"] == 1.0 and bench["agree"] == 0.0 and bench["heads"] == ["h"]
    sp = lambda v: math.log1p(math.exp(v))                                   # noqa: E731
    rows = range((5056 - lo - 192) // 128, (5056 - lo + 192) // 128 + 1)
    shape = {m.at // 128: 1.0, m.at // 128 - 1: -2.0, m.at // 128 + 1: -2.0}
    lin = lambda step: sum(math.expm1(sp(2 + step * shape.get(r, 0.0))) for r in rows)   # noqa: E731
    change = math.log2(lin(0.3) + 1) - math.log2(lin(0.0) + 1)
    assert change < 0 and float(loss) == pytest.approx(math.log1p(math.exp(-change / 0.1)), rel=1e-4)
    with pytest.raises(ValueError, match="readout"):
        CF.pair_loss(m, *args, readout="linear")
