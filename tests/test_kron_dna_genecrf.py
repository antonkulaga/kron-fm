"""kron_dna.genecrf: the gene decoder trained with the heads. Its log partition function, expected counts and best
path equal a sum, a count and a search over every path of a tiny chain, at any block size; a path with a move the
grammar lacks scores -inf and is never decoded; the reading frame is kept across introns; unknown bases are summed
over; the loss's gradient equals backpropagation through a plain forward pass; the minus strand is the mirror of
the plus strand; label stores become the states a path may take."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from kron_dna import genecrf as GC

S, E = GC.S, GC.E
OK = np.zeros((S, S), bool)
for _a, _b, _ in GC.EDGES:
    OK[_a, _b] = True


def every_path(t: int) -> torch.Tensor:
    return torch.tensor(list(itertools.product(range(S), repeat=t)))


def brute(em: torch.Tensor, tr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Every path of one chain and its score (em [T, S], tr [T, E])."""
    paths = every_path(em.shape[0])
    sc = GC.path_score(em[None].expand(len(paths), -1, -1), tr[None].expand(len(paths), -1, -1), paths)
    return paths, sc


def plain_log_z(em: torch.Tensor, tr: torch.Tensor) -> torch.Tensor:
    """The forward pass one base at a time with dense matrices, differentiable: the reference."""
    n, t, _ = em.shape
    eo = GC.tables(em.device).edge_of
    alpha = em[:, 0]
    for x in range(1, t):
        m = torch.full((n, S, S), float("-inf"), dtype=em.dtype)
        for a, b, _ in GC.EDGES:
            m[:, a, b] = tr[:, x, eo[a, b]]
        alpha = torch.logsumexp(alpha[:, :, None] + m, 1) + em[:, x]
    return torch.logsumexp(alpha, -1)


def is_legal(path: np.ndarray) -> bool:
    return bool(OK[path[:-1], path[1:]].all())


@pytest.mark.parametrize("t,block", [(1, 0), (2, 0), (5, 0), (5, 1), (5, 2), (5, 3), (5, 50), (6, 4)])
def test_partition_function_counts_and_best_path_equal_enumeration(t, block):
    torch.manual_seed(t * 10 + block)
    em, tr = torch.randn(3, t, S) * 2, torch.randn(3, t, E) * 2
    log_z, m0, m = GC.forward_backward(em, tr, block)
    best = GC.viterbi(em, tr, block)
    for n in range(3):
        paths, sc = brute(em[n], tr[n])
        assert log_z[n].item() == pytest.approx(torch.logsumexp(sc, 0).item(), abs=1e-4)
        p = torch.softmax(sc, 0)
        first = torch.stack([p[paths[:, 0] == s].sum() for s in range(S)])
        assert torch.allclose(m0[n], first, atol=1e-5)
        for x in range(1, t):
            for k, (a, b, _) in enumerate(GC.EDGES):
                want = p[(paths[:, x - 1] == a) & (paths[:, x] == b)].sum()
                assert m[n, x, k].item() == pytest.approx(want.item(), abs=1e-5)
        assert (m[n, 0] == 0).all()
        assert GC.path_score(em[n:n + 1], tr[n:n + 1], best[n:n + 1]).item() == pytest.approx(sc.max().item(), abs=1e-4)


def test_a_path_the_grammar_lacks_scores_minus_inf_and_is_never_decoded():
    em, tr = torch.zeros(1, 4, S), torch.zeros(1, 4, E)
    for bad in ([0, 2, 3, 1], [0, 4, 4, 1], [1, 2, 3, 2], [4, 5, 5, 5], [1, 0, 0, 0], [0, 1, 2, 0]):
        assert GC.path_score(em, tr, torch.tensor([bad])).item() == float("-inf"), bad
    assert GC.path_score(em, tr, torch.tensor([[0, 1, 2, 3]])).item() == 0.0
    # the scores pull towards paths the grammar lacks; the decoder still returns one it has
    torch.manual_seed(0)
    em = torch.randn(64, 301, S) * 4
    for block in (0, 7):
        path = GC.viterbi(em, torch.zeros(64, 301, E), block).numpy()
        assert all(is_legal(p) for p in path)
        assert len({tuple(p) for p in path}) == 64


def gene_path(t: int = 90) -> np.ndarray:
    """intergenic, ATG.. an exon of 10 bases, an intron of 20, an exon of 11 (the codon place kept), intergenic."""
    path = np.zeros(t, dtype=np.int64)
    place = 0
    for x in list(range(20, 30)) + list(range(50, 61)):
        path[x] = 1 + place
        place = (place + 1) % 3
    path[30:50] = 4 + (10 % 3)                    # the intron the coding base at place 1 follows
    return path


@pytest.mark.parametrize("block", [0, 1, 4, 200])
def test_one_hot_emissions_decode_to_the_labelled_path(block):
    path = gene_path()
    assert is_legal(path)
    em = 10.0 * torch.as_tensor(GC.path_labels(path[None])).float()
    assert np.array_equal(GC.viterbi(em, torch.zeros(1, len(path), E), block)[0].numpy(), path)
    assert GC.exons_of(path[None], "plus") == {(0, 20, 30), (0, 50, 61)}
    assert GC.exons_of(path[None], "minus") == {(0, 90 - 30, 90 - 20), (0, 90 - 61, 90 - 50)}


def test_the_frame_is_kept_across_introns_and_a_whole_gene_is_a_multiple_of_three():
    em, tr = torch.zeros(1, 90, S), torch.zeros(1, 90, E)
    good = gene_path()
    assert GC.path_score(em, tr, torch.as_tensor(good[None])).item() == 0.0
    wrong_phase = good.copy()
    wrong_phase[30:50] = 4                        # the intron of another place: the frame would shift across it
    assert GC.path_score(em, tr, torch.as_tensor(wrong_phase[None])).item() == float("-inf")
    short = good.copy()
    short[60] = 0                                 # 20 coding bases: the gene cannot close
    assert GC.path_score(em, tr, torch.as_tensor(short[None])).item() == float("-inf")
    # decoded from random scores: every gene that begins and ends inside the window has 3n coding bases
    torch.manual_seed(1)
    em = torch.randn(48, 400, S) * 3
    genes = 0
    for p in GC.viterbi(em, torch.zeros(48, 400, E)).numpy():
        out = np.flatnonzero(p == 0)
        for a, b in zip(out[:-1], out[1:]):
            if b > a + 1:
                seg = p[a + 1:b]
                assert ((seg >= 1) & (seg <= 3)).sum() % 3 == 0 and seg[0] == 1 and seg[-1] == 3
                genes += 1
    assert genes > 20


def tiny_crf(sites=True, motifs=True) -> GC.GeneCRF:
    torch.manual_seed(3)
    crf = GC.GeneCRF(["cds", "intron", "frame0", "frame1", "frame2"], sites=sites, motifs=motifs)
    with torch.no_grad():
        for p in crf.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    return crf


IDS = [f"{k}_{st}" for st in ("plus", "minus")
       for k in ("cds", "intron", "frame0", "frame1", "frame2", "donor", "acceptor")]


def test_masked_bases_are_summed_over_and_a_window_without_labels_costs_nothing():
    crf = tiny_crf()
    torch.manual_seed(4)
    t = 5
    logits, seq = torch.randn(2, t, len(IDS)) * 3, torch.randint(0, 5, (2, t))
    free = np.ones((2, 2, t, S), bool)
    loss, info = crf.nll(logits, IDS, free, seq)
    assert abs(loss.item()) < 1e-6 and info["bases"] == 0 and info["impossible"] == 0
    # two known bases on one strand of one window: the loss is -log of the share of the paths through them
    some = free.copy()
    some[0, 1, 1] = np.arange(S) == 1
    some[0, 1, 2] = np.arange(S) == 2
    loss, info = crf.nll(logits, IDS, some, seq)
    em, tr = crf.scores(logits, IDS, seq)
    paths, sc = brute(em[2].detach(), tr[2].detach())             # chain 2: window 0, minus strand
    held = sc[(paths[:, 1] == 1) & (paths[:, 2] == 2)]
    want = (torch.logsumexp(sc, 0) - torch.logsumexp(held, 0)) / 2
    assert info["bases"] == 2 and loss.item() == pytest.approx(want.item(), abs=1e-4)
    # labels no path can follow
    none = free.copy()
    none[1, 0, 1], none[1, 0, 2] = np.arange(S) == 0, np.arange(S) == 2
    loss, info = crf.nll(logits, IDS, none, seq)
    assert loss.item() == float("inf") and info["impossible"] == 1
    loss, info = crf.nll(logits, IDS, none, seq, drop_impossible=True)
    assert abs(loss.item()) < 1e-5 and info["impossible"] == 1 and info["bases"] == 0


@pytest.mark.parametrize("block", [0, 3])
def test_the_gradient_equals_backpropagation_through_a_plain_forward_pass(block):
    crf = tiny_crf().double()
    torch.manual_seed(5)
    t = 40
    logits = (torch.randn(2, t, len(IDS), dtype=torch.float64) * 3).requires_grad_()
    seq = torch.randint(0, 5, (2, t))
    path = np.stack([np.stack([gene_path(t + 50)[10:10 + t], np.zeros(t, np.int64)])] * 2)
    allowed = GC.path_labels(path)
    allowed[1, 0, 5:20] = True                    # a stretch of unknown bases
    loss, info = crf.nll(logits, IDS, allowed, seq, block=block)
    got = torch.autograd.grad(loss, [logits] + list(crf.parameters()))
    # the passes run in float32 whatever the module is; the reference runs on the same scores in float64
    em, tr = crf.scores(logits, IDS, seq)
    em, tr = em.double(), tr.double()
    mask = torch.where(torch.as_tensor(allowed).transpose(0, 1).reshape(4, t, S), 0.0, GC.NEG).double()
    ref = (plain_log_z(em, tr) - plain_log_z(em + mask, tr)).sum() / info["bases"]
    want = torch.autograd.grad(ref, [logits] + list(crf.parameters()))
    assert loss.item() == pytest.approx(ref.item(), rel=1e-4)
    assert len(got) == 7                          # logits, the states' weight and bias, trans, ends, site, motif
    for g, w in zip(got, want):
        assert g.abs().sum() > 0
        assert torch.allclose(g.double(), w, atol=2e-4, rtol=2e-3), (g - w).abs().max()


def honest(t: int = 600):
    """The fixed decoder's test gene as the heads would see it: a plus-strand gene on a background of C (ATG at
    100, exon to 160, intron GT..AG to 260, exon to the stop TAA ending at 323), calls blurred at every exon end."""
    code = {b: i for i, b in enumerate("ACGT")}
    seq = ["C"] * t
    seq[100:160] = list("ATG" + "GCC" * 19)
    seq[160:162], seq[258:260] = "GT", "AG"
    seq[260:323] = list("GCC" * 20 + "TAA")
    lg = np.full((1, t, len(IDS)), -5.0, np.float32)
    at = {i: k for k, i in enumerate(IDS)}
    lg[0, 93:168, at["cds_plus"]] = lg[0, 252:331, at["cds_plus"]] = 5
    lg[0, 155:266, at["intron_plus"]] = 5
    lg[0, 160, at["donor_plus"]] = lg[0, 259, at["acceptor_plus"]] = 9
    lab = np.zeros((1, t, len(IDS)), np.uint8)
    lab[0, 100:160, at["cds_plus"]] = lab[0, 260:323, at["cds_plus"]] = 1
    lab[0, 160:260, at["intron_plus"]] = 1
    for a, b in ((100, 160), (260, 323)):
        for x in range(a, b):
            lab[0, x, at[f"frame{(x - a) % 3}_plus"]] = 1
    return np.array([[code[c] for c in seq]], np.int64), lg, lab


def mirror(seq, *arrays):
    """The same window read on the other strand: positions reversed, plus and minus channels exchanged, bases
    complemented."""
    swap = [IDS.index(i[:-4] + "minus" if i.endswith("plus") else i[:-5] + "plus") for i in IDS]
    return (np.where(seq < 4, 3 - seq, seq)[:, ::-1].copy(), *[a[:, ::-1][..., swap].copy() for a in arrays])


EXONS = {(0, 100, 160), (0, 260, 323)}


def test_labels_become_the_states_a_path_may_take():
    seq, lg, lab = honest()
    allowed, info = GC.state_labels(lab, IDS)
    assert allowed.shape == (1, 2, 600, S) and info["undone"] == 0
    # every base known: one state each, but for the intron, whose place the labels leave to the grammar
    assert (np.delete(allowed[0, 0], np.s_[160:260], 0).sum(-1) == 1).all() and (allowed[0, 1].sum(-1) == 1).all()
    assert (allowed[0, 0, 160:260] == (np.arange(S) >= 4)).all()
    path = GC.viterbi(10.0 * torch.as_tensor(allowed[0]).float(), torch.zeros(2, 600, E)).numpy()[None]
    assert is_legal(path[0, 0]) and (path[0, 1] == 0).all()
    assert GC.exons_of(path[:, 0], "plus") == EXONS
    assert (path[0, 0, 160:260] == 4).all()       # 60 coding bases before it: the intron of place 0
    # an intron that no coding base bounds (a UTR intron) is intergenic; unknown and unsupervised bases allow all
    at = {i: k for k, i in enumerate(IDS)}
    lab2 = lab.copy()
    lab2[0, 400:450, at["intron_plus"]] = 1
    ok = np.ones((1, 600), np.float32)
    ok[0, 500:] = 0
    keep = np.ones(lab.shape, bool)
    keep[0, 20:25, at["cds_plus"]] = False
    a2, _ = GC.state_labels(torch.as_tensor(lab2), IDS, torch.as_tensor(ok), torch.as_tensor(keep))
    assert (a2[0, 0, 400:450].argmax(-1) == 0).all() and (a2[0, 0, 400:450].sum(-1) == 1).all()
    assert a2[0, 0, 500:].all() and a2[0, 0, 20:25].all() and a2[0, 1, :100].all()      # minus: reversed
    assert not a2[0, 1, 100:].all(-1).any()
    keep[0, 100:160, at["frame1_plus"]] = False   # frame values unknown: coding in any frame, the place left open
    a2f, _ = GC.state_labels(lab2, IDS, ok, keep)
    assert (a2f[0, 0, 100:160] == ((np.arange(S) >= 1) & (np.arange(S) <= 3))).all()
    assert (a2f[0, 0, 260:323] == a2[0, 0, 260:323]).all()
    assert GC.kinds_of(IDS + ["gA:cds_plus", "gA:cds_minus"]) == (["cds", "intron", "frame0", "frame1", "frame2"], True)
    # an intron cut by an unknown stretch may be either; a frame that does not fit loses its exon, not the window
    lab3 = lab.copy()
    for k in range(3):
        lab3[0, 260:323, at[f"frame{k}_plus"]] = np.arange(260, 323) % 3 == (k + 1) % 3      # 260 is not place 1
    a3, info3 = GC.state_labels(lab3, IDS)
    assert info3["undone"] > 0 and a3[0, 0, 260:323].all() and (a3[0, 0, :260] == allowed[0, 0, :260]).all()
    crf = tiny_crf()
    loss, info = crf.nll(torch.as_tensor(lg), IDS, a3, torch.as_tensor(seq))
    assert np.isfinite(loss.item()) and info["impossible"] == 0
    # without a frame store the place is left to the grammar: any exon state at a coding base
    ids2 = [i for i in IDS if not i.startswith("frame")]
    a4, _ = GC.state_labels(lab[..., [at[i] for i in ids2]], ids2)
    assert (a4[0, 0, 100:160].sum(-1) == 3).all() and a4[0, 0, 100, 1:4].all()


def test_the_minus_strand_is_the_mirror_of_the_plus_strand():
    seq, lg, lab = honest()
    seq_m, lg_m, lab_m = mirror(seq, lg, lab)
    crf = tiny_crf()
    a, _ = GC.state_labels(lab, IDS)
    a_m, _ = GC.state_labels(lab_m, IDS)
    assert np.array_equal(a[:, 0], a_m[:, 1]) and np.array_equal(a[:, 1], a_m[:, 0])
    em, tr = crf.scores(torch.as_tensor(lg), IDS, torch.as_tensor(seq))
    em_m, tr_m = crf.scores(torch.as_tensor(lg_m), IDS, torch.as_tensor(seq_m))
    assert torch.equal(em[0], em_m[1]) and torch.equal(tr[0], tr_m[1]) and torch.equal(em[1], em_m[0])
    loss, _ = crf.nll(torch.as_tensor(lg), IDS, a, torch.as_tensor(seq))
    loss_m, _ = crf.nll(torch.as_tensor(lg_m), IDS, a_m, torch.as_tensor(seq_m))
    assert loss.item() == pytest.approx(loss_m.item(), rel=1e-5)
    ex, ex_m = crf.exons(lg, IDS, list(seq)), crf.exons(lg_m, IDS, list(seq_m))
    assert ex_m["minus"] == {(w, 600 - b, 600 - a_) for w, a_, b in ex["plus"]}
    assert ex_m["plus"] == {(w, 600 - b, 600 - a_) for w, a_, b in ex["minus"]}


def test_trained_on_one_gene_it_decodes_its_exact_exons_on_both_strands():
    seq, lg, lab = honest()
    seq_m, lg_m, lab_m = mirror(seq, lg, lab)
    crf = GC.GeneCRF.from_ids(IDS)
    assert crf.kinds == ["cds", "intron", "frame0", "frame1", "frame2"] and crf.sites and crf.motifs
    x = torch.as_tensor(np.concatenate([lg, lg_m]))
    sq = torch.as_tensor(np.concatenate([seq, seq_m]))
    allowed, _ = GC.state_labels(np.concatenate([lab, lab_m]), IDS)
    want = dict(plus=EXONS, minus={(1, 600 - b, 600 - a) for _, a, b in EXONS})
    # as built it reads honest heads as the fixed decoder does
    assert crf.exons(x.numpy(), IDS, list(sq.numpy()), rows=1) == want
    with torch.no_grad():                         # from nothing: every score zero
        for p in crf.parameters():
            p.zero_()
    opt = torch.optim.Adam(crf.parameters(), lr=0.1)
    first = None
    for _ in range(200):
        loss, info = crf.nll(x, IDS, allowed, sq)
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert info["bases"] == 4 * 600 and first > 0.3 and loss.item() < 0.02 * first
    assert crf.exons(x.numpy(), IDS, list(sq.numpy()), rows=1) == want
    assert crf.exons([x.numpy()[..., :5], x.numpy()[..., 5:]], IDS, list(sq.numpy())) == want    # outputs in parts
    # without the sequence and without the splice channels it still runs (no exact ends are claimed)
    bare = GC.GeneCRF(["cds", "intron"], sites=False, motifs=False)
    assert sum(p.numel() for p in bare.parameters()) == 2 * 6 + 6 + len(GC.LEARNED) + 2 == 28
    assert set(bare.exons(lg, IDS)) == {"plus", "minus"}
    with pytest.raises(ValueError, match="missing"):
        crf.scores(x[..., :5], IDS[:5])
    with pytest.raises(ValueError, match="cds and intron"):
        GC.kinds_of(["donor_plus", "donor_minus"])


def test_binned_logits_are_repeated_to_single_bases():
    x = torch.arange(12.0).view(1, 3, 4)
    up = GC.upsample(x, 32)
    assert up.shape == (1, 96, 4) and torch.equal(up[0, 31], x[0, 0]) and torch.equal(up[0, 32], x[0, 1])
    assert GC.upsample(x, 1) is x


def test_attached_to_a_head_it_is_that_heads_part_and_absent_it_adds_nothing():
    heads = torch.nn.ModuleDict({"genes": torch.nn.Linear(4, 10), "splice": torch.nn.Linear(4, 4)})
    before = sum(p.numel() for p in heads.parameters())
    GC.attach(heads, [])
    assert sum(p.numel() for p in heads.parameters()) == before and not hasattr(heads["genes"], "crf")
    GC.attach(heads, [["genes", ["genes", "splice"], IDS, True]])
    keys = [k for k in heads.state_dict() if ".crf." in k]
    assert sorted(keys) == ["genes.crf.bias", "genes.crf.ends", "genes.crf.motif", "genes.crf.site",
                            "genes.crf.trans", "genes.crf.weight"]
    assert torch.equal(heads["genes"](torch.ones(4)), torch.nn.functional.linear(
        torch.ones(4), heads["genes"].weight, heads["genes"].bias))
    with pytest.raises(ValueError, match="once"):
        GC.attach(heads, [["genes", ["genes"], IDS, True]])


def test_a_run_that_is_another_isoforms_utr_claims_no_donor_and_no_acceptor():
    """Pooled isoforms: after a stop codon the bases are one isoform's 3' UTR and another's intron. The labels
    once made the path take a donor there (8.8 % of the claimed donors on human GENCODE basic)."""
    _, _, lab = honest()
    ids = IDS + ["utr3_plus", "utr3_minus", "utr5_plus", "utr5_minus"]
    wide = np.concatenate([lab, np.zeros(lab.shape[:2] + (4,), lab.dtype)], -1)
    at = {i: k for k, i in enumerate(ids)}
    same, info = GC.state_labels(wide, ids)
    plain, _ = GC.state_labels(lab, IDS)
    assert (same == plain).all() and info["utr_runs"] == 0          # the channels alone change nothing
    after_stop = wide.copy()
    after_stop[0, 160:200, at["utr3_plus"]] = 1                     # the run 160:260 begins on a 3' UTR base
    a, info = GC.state_labels(after_stop, ids)
    assert info["utr_runs"] == 1 and info["undone"] >= 63
    assert (a[0, 0, 160:260].argmax(-1) == 0).all() and (a[0, 0, 160:260].sum(-1) == 1).all()    # intergenic only
    assert a[0, 0, 260:323].all()                                   # the exon after it: unknown
    assert (a[0, 0, :160] == plain[0, 0, :160]).all() and (a[0, 1] == plain[0, 1]).all()
    path = GC.viterbi(10.0 * torch.as_tensor(a[0]).float(), torch.zeros(2, 600, E)).numpy()
    assert is_legal(path[0]) and not ((path[0, 160:260] >= 4).any())       # no intron, so no donor after the stop
    before_start = wide.copy()
    before_start[0, 240:260, at["utr5_plus"]] = 1                   # the run ends on a 5' UTR base
    b, info = GC.state_labels(before_start, ids)
    assert info["utr_runs"] == 1 and (b[0, 0, 160:260].argmax(-1) == 0).all() and b[0, 0, 100:160].all()
    assert (b[0, 0, 260:] == plain[0, 0, 260:]).all()
    inside = wide.copy()
    inside[0, 200:220, at["utr3_plus"]] = 1                         # a UTR inside the run, not at its first base
    c, info = GC.state_labels(inside, ids)
    assert info["utr_runs"] == 0 and (c == plain).all()
    # the minus strand is read 5' to 3': the mirrored labels give the mirrored states
    flip = {i: ids.index(i.replace("plus", "tmp").replace("minus", "plus").replace("tmp", "minus")) for i in ids}
    mirrored = after_stop[:, ::-1][..., [flip[i] for i in ids]].copy()
    m, info = GC.state_labels(mirrored, ids)
    assert info["utr_runs"] == 1 and (m[0, 1] == a[0, 0]).all()
