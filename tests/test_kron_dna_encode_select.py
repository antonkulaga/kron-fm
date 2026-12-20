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


def accs(d):
    return {ot: [x["accession"] for x in fs] for ot, fs in d.items()}


def test_every_replicate_of_the_run_is_listed_per_strand_in_every_order():
    fs = [f("ENCFF001", [1], P), f("ENCFF002", [1], M), f("ENCFF003", [2], P), f("ENCFF004", [2], M)]
    for order in itertools.permutations(fs):
        r, d = sel.choose_all(list(order), [P, M])
        assert r == (1, 2) and accs(d) == {P: ["ENCFF001", "ENCFF003"], M: ["ENCFF002", "ENCFF004"]}


def test_a_replicate_sequenced_twice_enters_with_both_files():
    # ENCSR799DGV's shape: two files per replicate and strand, all of one run
    fs = [f(f"ENCFF{k:03d}", [1 + k // 4], P if k % 2 == 0 else M) for k in range(8)]
    r, d = sel.choose_all(fs, [P, M])
    assert r == (1, 2) and len(d[P]) == 4 and len(d[M]) == 4


def test_a_pooled_file_stands_for_its_replicates():
    fs = [f("ENCFF001", [1], P), f("ENCFF002", [1], M), f("ENCFF003", [2], P), f("ENCFF004", [2], M),
          f("ENCFF005", [1, 2], P), f("ENCFF006", [1, 2], M)]
    r, d = sel.choose_all(fs, [P, M])
    assert r == (1, 2) and accs(d) == {P: ["ENCFF005"], M: ["ENCFF006"]}
    # pooled on one strand only: the strands must rest on the same replicate sets, so the single files are taken
    r, d = sel.choose_all(fs[:5], [P, M])
    assert r == (1, 2) and accs(d) == {P: ["ENCFF001", "ENCFF003"], M: ["ENCFF002", "ENCFF004"]}


def test_a_replicate_with_one_strand_only_is_left_out_and_runs_are_never_mixed():
    fs = [f("ENCFF001", [1], P), f("ENCFF002", [1], M), f("ENCFF003", [2], P)]          # replicate 2 has no minus
    r, d = sel.choose_all(fs, [P, M])
    assert r == (1,) and accs(d) == {P: ["ENCFF001"], M: ["ENCFF002"]}
    old = [f("ENCFF010", [1], P, "old", "2015"), f("ENCFF011", [1], M, "old", "2015"),
           f("ENCFF012", [2], P, "old", "2015"), f("ENCFF013", [2], M, "old", "2015")]
    new = [f("ENCFF020", [1], P, "new", "2021"), f("ENCFF021", [1], M, "new", "2021")]
    r, d = sel.choose_all(new + old, [P, M])                                             # more replicates win
    assert r == (1, 2) and accs(d) == {P: ["ENCFF010", "ENCFF012"], M: ["ENCFF011", "ENCFF013"]}
    new += [f("ENCFF022", [2], P, "new", "2021"), f("ENCFF023", [2], M, "new", "2021")]
    r, d = sel.choose_all(old + new, [P, M])                                             # then the newest run
    assert accs(d) == {P: ["ENCFF020", "ENCFF022"], M: ["ENCFF021", "ENCFF023"]}
    assert sel.choose_all([f("ENCFF030", [1], P, "x"), f("ENCFF031", [1], M, "y")], [P, M]) is None


def test_a_pinned_experiment_keeps_its_run_against_the_newest_and_a_reversed_one_exchanges_its_strands():
    """The two corrections that a rule cannot find (each measured, see the module): ENCSR192NBO stays on its 2018
    run though a newer one exists, and ENCSR916YUR's plus-labelled file is the minus channel. Any other
    experiment is untouched by either."""
    old = [f("ENCFF793LGY", [1], P, "/analyses/ENCAN314FIB/", "2018", True),
           f("ENCFF319RAC", [1], M, "/analyses/ENCAN314FIB/", "2018", True)]
    new = [f("ENCFF046XIT", [1], P, "/analyses/ENCAN407QPI/", "2021", True),
           f("ENCFF151QTK", [1], M, "/analyses/ENCAN407QPI/", "2021", True)]
    for pick in (sel.choose, sel.choose_all):
        newest = pick(sel.pinned("ENCSR000AAA", old + new), [P, M])[1]
        kept = pick(sel.pinned("ENCSR192NBO", new + old), [P, M])[1]
        one = lambda d: {k: [x["accession"] for x in (v if isinstance(v, list) else [v])] for k, v in d.items()}
        assert one(newest) == {P: ["ENCFF046XIT"], M: ["ENCFF151QTK"]}
        assert one(kept) == {P: ["ENCFF793LGY"], M: ["ENCFF319RAC"]}
    assert (sel.strand_of("ENCSR916YUR", P), sel.strand_of("ENCSR916YUR", M)) == ("M", "P")
    assert (sel.strand_of("ENCSR000AAA", P), sel.strand_of("ENCSR000AAA", M)) == ("P", "M")
