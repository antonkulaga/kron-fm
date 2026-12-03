"""genome_file.py: the shares of hundreds of further genomes by clade group."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "genome_file", Path(__file__).parents[1] / "scripts" / "kron_dna" / "genome_file.py")
GF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(GF)


def test_a_group_four_times_as_large_gets_twice_the_windows():
    groups = {f"m{i}": "mammals" for i in range(16)} | {f"a{i}": "amphibians" for i in range(4)}
    sh = GF.shares(groups, 0.12)
    assert sum(sh.values()) == pytest.approx(0.12)
    mam, amp = sum(v for k, v in sh.items() if k[0] == "m"), sum(v for k, v in sh.items() if k[0] == "a")
    assert mam == pytest.approx(2 * amp) and sh["m0"] == pytest.approx(sh["m15"])
    assert sh["a0"] == pytest.approx(2 * sh["m0"])             # a genome of the small group is drawn more often
    w = GF.shares(groups, 0.12, {"mammals": 2.0})
    assert sum(w.values()) == pytest.approx(0.12)
    assert sum(v for k, v in w.items() if k[0] == "m") == pytest.approx(4 * sum(v for k, v in w.items() if k[0] == "a"))


def test_every_group_of_the_manifest_has_a_context_in_the_species_range():
    import tomllib
    m = tomllib.loads((Path(GF.HERE) / "sources-wide.toml").read_text())["genome"]
    ids = {GF.CLADE_CONTEXT.get(e["group"], GF.OTHER) for e in m.values()}
    assert all(87 <= i < 192 for i in ids) and len(set(GF.CLADE_CONTEXT.values())) == len(GF.CLADE_CONTEXT)
    assert {GF.clade_of(e["group"]) for e in m.values()} <= set(GF.CLADE_CONTEXT) | {"other invertebrates"}


def test_sequence_only_is_named_by_genome_or_by_species():
    latin = {"hgla_x": "Heterocephalus glaber", "mluc_a": "Myotis lucifugus", "eafr_b": "Loxodonta africana africana"}
    known = dict.fromkeys(latin, "mammals") | {"extra_y": "mammals"}
    got = GF.seq_only_names(["Heterocephalus glaber", "extra_y", "", "# a comment", "Loxodonta africana  # elephant"],
                            latin, known)
    assert got == {"hgla_x", "extra_y", "eafr_b"}
    with pytest.raises(Exception):
        GF.seq_only_names(["Balaena mysticetus"], latin, known)


def test_a_genomes_own_factor_moves_windows_inside_and_between_groups():
    groups = {"m0": "mammals", "m1": "mammals", "f0": "fish", "f1": "fish"}
    even = GF.shares(groups, 0.2)
    sh = GF.shares(groups, 0.2, factor={"m0": 3.0})
    assert sum(sh.values()) == pytest.approx(0.2)
    assert sh["m0"] == pytest.approx(3 * sh["m1"]) and sh["f0"] == pytest.approx(sh["f1"]) == pytest.approx(sh["m1"])
    assert sh["m0"] > even["m0"] and sh["f0"] < even["f0"]      # the fish give windows to the favoured mammal
    assert GF.steps("0.95=1.5, 0.97=2") == [(0.97, 2.0), (0.95, 1.5)]
    table = GF.steps("0.97=2,0.95=1.5")
    assert [GF.step_factor(v, table) for v in (0.99, 0.97, 0.96, 0.9, None)] == [2.0, 2.0, 1.5, 1.0, 1.0]
