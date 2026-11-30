"""encode_select.py: the file chosen per experiment does not follow the order of ENCODE's listing."""
from __future__ import annotations

import importlib.util
import itertools
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "encode_select", Path(__file__).parents[1] / "scripts" / "kron_dna" / "encode_select.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)

P, M = "plus strand signal of unique reads", "minus strand signal of unique reads"


def f(acc, reps, ot, run="A", date="2020", pref=False):
    return dict(accession=acc, biological_replicates=reps, output_type=ot, analyses=[{"@id": run}],
                date_created=date, preferred_default=pref)


def test_the_choice_is_the_same_in_every_order_of_the_listing():
    fs = [f("ENCFF003", [1, 2], P), f("ENCFF004", [1, 2], M), f("ENCFF001", [1, 2], P), f("ENCFF002", [1, 2], M),
          f("ENCFF000", [1], P)]                                # replicate 1 alone has no minus file
    want = None
    for order in itertools.permutations(fs):
        r, d = sel.choose(list(order), [P, M])
        got = (r, d[P]["accession"], d[M]["accession"])
        want = want or got
        assert got == want == ((1, 2), "ENCFF001", "ENCFF002")


def test_the_most_replicates_win_and_an_incomplete_experiment_gives_none():
    fs = [f("ENCFF010", [1], P), f("ENCFF011", [1], M), f("ENCFF020", [1, 2], P), f("ENCFF021", [1, 2], M)]
    assert sel.choose(fs, [P, M])[0] == (1, 2)
    assert sel.choose(fs[:1], [P, M]) is None


def test_both_strands_come_from_one_run_the_preferred_then_the_newest():
    old = [f("ENCFF001", [1], P, "old", "2015"), f("ENCFF004", [1], M, "old", "2015")]
    new = [f("ENCFF003", [1], P, "new", "2021"), f("ENCFF002", [1], M, "new", "2021")]
    r, d = sel.choose(old + new, [P, M])
    assert (d[P]["accession"], d[M]["accession"]) == ("ENCFF003", "ENCFF002")       # never ENCFF001 with ENCFF002
    old[0]["preferred_default"] = True
    r, d = sel.choose(new + old, [P, M])
    assert (d[P]["accession"], d[M]["accession"]) == ("ENCFF001", "ENCFF004")
    half = [f("ENCFF005", [1], P, "x"), f("ENCFF006", [1], M, "y")]                 # no run holds both strands
    assert sel.choose(half, [P, M]) is None
