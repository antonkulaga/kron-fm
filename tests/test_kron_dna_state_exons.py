"""The decoder over a state head (genes_eval.state_exons): the labels' own states are a legal path on both strands
and give their exons back; a base called wrong inside an exon, or an exon end without its donor, is repaired by the
grammar; a lone coding call in intergenic sequence is not an exon."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1] / "scripts" / "kron_dna"
spec = importlib.util.spec_from_file_location("genes_eval_state", root / "genes_eval.py")
GE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(GE)
spec = importlib.util.spec_from_file_location("prep_gene_state_labels_dec", root / "prep_gene_state_labels.py")
GS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(GS)

CHAINS = [dict(strand="+", parts=[(100, 151, 0), (300, 348, 0)], whole_start=True, whole_stop=True),
          dict(strand="+", parts=[(500, 501, 0), (560, 562, 1), (640, 700, 0)], whole_start=True, whole_stop=True),
          dict(strand="-", parts=[(900, 950, 0), (700, 800, 2)], whole_start=True, whole_stop=True),
          dict(strand="-", parts=[(1100, 1160, 0)], whole_start=True, whole_stop=True)]
EXONS = {"plus": {(0, 100, 151), (0, 300, 348), (0, 500, 501), (0, 560, 562), (0, 640, 700)},
         "minus": {(0, 900, 950), (0, 700, 800), (0, 1100, 1160)}}


def logits(n=1300, big=8.0):
    plus, minus = GS.paint(CHAINS, n)
    one = lambda a: (np.eye(15, dtype=np.float32)[a] * 2 - 1) * big
    return plus, minus, {"plus": one(plus)[None], "minus": one(minus)[None]}


def test_the_names_are_the_label_scripts():
    assert GE.STATE_NAMES == GS.STATES


def test_the_labels_are_a_legal_path_and_give_their_exons():
    plus, minus, lg = logits()
    assert np.array_equal(GE.state_paths(lg["plus"])[0], plus)
    assert np.array_equal(GE.state_paths(lg["minus"][:, ::-1])[0], minus[::-1])
    for st in ("plus", "minus"):
        assert GE.state_exons(lg[st], st) == EXONS[st]


def test_the_grammar_repairs_single_wrong_calls():
    plus, minus, lg = logits()
    x = lg["plus"].copy()
    x[0, 120] = -8.0
    x[0, 120, 0] = 8.0                              # one base inside an exon called intergenic
    x[0, 150] = -8.0
    x[0, 150, 4 + (150 - 100) % 3] = 8.0            # the donor base called a plain exon base
    assert GE.state_exons(x, "plus") == EXONS["plus"]
    y = lg["minus"].copy()
    y[0, 1000] = -8.0
    y[0, 1000, 5] = 8.0                             # a lone coding base far from any gene
    assert GE.state_exons(y, "minus") == EXONS["minus"]


def test_windows_are_decoded_independently():
    _, _, lg = logits()
    empty = np.full_like(lg["plus"], -8.0)
    empty[..., 0] = 8.0
    both = np.concatenate([empty, lg["plus"]])
    assert GE.state_exons(both, "plus") == {(1, a, b) for _, a, b in EXONS["plus"]}


def test_finish_scores_a_state_heads_exons(tmp_path):
    """Logits that are the labels' own states give exact exons 1.0 under the key cds_exon_f1_state, and the state
    logits are saved for a later rescore."""
    import json
    L = GE.WIN
    plus, minus = GS.paint(CHAINS, L)
    state = np.concatenate([(np.eye(15, dtype=np.float32)[a] * 2 - 1) * 8.0 for a in (plus, minus)], -1)[None].astype(np.float16)
    ids = ["cds_plus", "cds_minus", "intron_plus", "intron_minus"]
    y = np.stack([plus >= 4, minus >= 4, (plus >= 1) & (plus <= 3), (minus >= 1) & (minus <= 3)], -1)[None]
    pred = np.where(y, 5.0, -5.0).astype(np.float16)
    GE.finish(tmp_path, dict(label="m", genome="toy"), pred, {"ann": y}, ids, state=state)
    assert (tmp_path / "m.state.npy").exists()
    text = json.dumps(json.loads((tmp_path / "m.genes.json").read_text()))
    res = json.loads(text)
    found = []
    def walk(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == "cds_exon_f1_state":
                    found.append(v)
                walk(v)
    walk(res)
    assert found == [1.0]


# --- the sequence rules (state_rules): the labels' chains written into a sequence that carries their signals ----

def sequence(n=1300):
    """Base codes (A C G T = 0..3) of a toy chromosome that is C everywhere (no ATG, GT, AG or stop codon on either
    strand) except for the signals of CHAINS: ATG at each start, GT after each donor, AG before each acceptor, TAA at
    each stop, written on the chain's own strand."""
    seq = np.ones(n, dtype=np.uint8)
    code = dict(A=0, C=1, G=2, T=3)

    def put(strand, first, letters):                  # letters in the transcript's direction, from base `first`
        for k, ch in enumerate(letters):
            if strand == "+":
                seq[first + k] = code[ch]
            else:
                seq[first - k] = 3 - code[ch]

    put("+", 100, "ATG"); put("+", 151, "GT"); put("+", 298, "AG"); put("+", 345, "TAA")
    put("+", 500, "A"); put("+", 501, "GT"); put("+", 558, "AG"); put("+", 560, "TG"); put("+", 562, "GT")
    put("+", 638, "AG"); put("+", 697, "TAA")
    put("-", 949, "ATG"); put("-", 899, "GT"); put("-", 801, "AG"); put("-", 702, "TAA")
    put("-", 1159, "ATG"); put("-", 1102, "TAA")
    return seq


def head_of(chains, n=1300, big=8.0):
    plus, minus = GS.paint(chains, n)
    one = lambda a: (np.eye(15, dtype=np.float32)[a] * 2 - 1) * big
    return {"plus": one(plus)[None], "minus": one(minus)[None]}


def test_the_rules_allow_the_labels_own_path():
    _, _, lg = logits()
    seq = sequence()
    for st in ("plus", "minus"):
        assert GE.state_exons(lg[st], st, [seq]) == EXONS[st]
        assert GE.state_exons(lg[st], st, [seq], rule=20.0) == EXONS[st]


def test_a_donor_called_three_bases_early_moves_to_the_gt():
    """The head ends the first exon at 148, in frame, where no GT follows: the grammar alone returns the head's
    exon, the rules return the annotated one. The same on the minus strand, where the sequence is read turned."""
    seq = sequence()
    early = [dict(CHAINS[0], parts=[(100, 148, 0), (300, 348, 0)]), CHAINS[1],
             dict(CHAINS[2], parts=[(903, 950, 0), (700, 800, 2)]), CHAINS[3]]
    lg = head_of(early)
    assert (0, 100, 148) in GE.state_exons(lg["plus"], "plus")
    assert GE.state_exons(lg["plus"], "plus", [seq]) == EXONS["plus"]
    assert (0, 903, 950) in GE.state_exons(lg["minus"], "minus")
    assert GE.state_exons(lg["minus"], "minus", [seq]) == EXONS["minus"]


def test_a_start_called_three_bases_early_moves_to_the_atg():
    seq = sequence()
    early = [dict(CHAINS[0], parts=[(97, 151, 0), (300, 348, 0)])] + CHAINS[1:]
    lg = head_of(early)
    assert (0, 97, 151) in GE.state_exons(lg["plus"], "plus")
    assert GE.state_exons(lg["plus"], "plus", [seq]) == EXONS["plus"]


def test_a_stop_codon_inside_an_exon_is_not_read_through():
    """An in-frame TGA written into the last exon of the first chain: the labels' path would read through it, so
    with the rules the decoder does not return that exon as the head calls it."""
    _, _, lg = logits()
    seq = sequence()
    seq[318:321] = (3, 2, 0)                          # TGA at codon place 0..2 of the exon that begins at 300
    assert (0, 300, 348) in GE.state_exons(lg["plus"], "plus")
    assert (0, 300, 348) not in GE.state_exons(lg["plus"], "plus", [seq])
    assert (0, 100, 151) in GE.state_exons(lg["plus"], "plus", [seq])   # the exon before it stands


def test_a_finite_cost_lets_a_confident_head_break_a_rule():
    """With a cost of 1 a call the head is sure of stands against the sequence; with an infinite cost it does not."""
    seq = sequence()
    early = [dict(CHAINS[0], parts=[(100, 148, 0), (300, 348, 0)])] + CHAINS[1:]
    lg = head_of(early)
    assert (0, 100, 148) in GE.state_exons(lg["plus"], "plus", [seq], rule=1.0)
    assert (0, 100, 148) not in GE.state_exons(lg["plus"], "plus", [seq])


def test_finish_scores_the_state_head_under_the_rules_too(tmp_path):
    import json
    L = GE.WIN
    seq = sequence(L)
    plus, minus = GS.paint(CHAINS, L)
    early = [dict(CHAINS[0], parts=[(100, 148, 0), (300, 348, 0)])] + CHAINS[1:]
    hp, hm = GS.paint(early, L)
    state = np.concatenate([(np.eye(15, dtype=np.float32)[a] * 2 - 1) * 8.0 for a in (hp, hm)], -1)[None].astype(np.float16)
    ids = ["cds_plus", "cds_minus", "intron_plus", "intron_minus"]
    y = np.stack([plus >= 4, minus >= 4, (plus >= 1) & (plus <= 3), (minus >= 1) & (minus <= 3)], -1)[None]
    pred = np.where(y, 5.0, -5.0).astype(np.float16)
    GE.finish(tmp_path, dict(label="m", genome="toy"), pred, {"ann": y}, ids, seqs=[seq], state=state)
    an = json.loads((tmp_path / "m.genes.json").read_text())["annotations"]["ann"]
    assert an["cds_exon_f1_state_rules"] == 1.0
    assert an["cds_exon_f1_state"] < 1.0
