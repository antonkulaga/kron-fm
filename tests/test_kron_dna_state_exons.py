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
