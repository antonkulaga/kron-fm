"""contact_pair_runs.py: two contact-head runs compared window by window rather than by separate intervals."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "contact_pair_runs", Path(__file__).resolve().parents[1] / "scripts" / "kron_dna" / "contact_pair_runs.py")
PR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PR)


def test_runs_are_matched_on_the_window_not_on_its_place_in_the_list():
    """Two stores drop different windows, so pairing by position would compare different places in the
    genome and report a difference that is partly geography."""
    a, b, at = PR.paired([10, 20, 30], [0.1, 0.2, 0.3], [20, 30, 40], [0.9, 0.8, 0.7])
    assert at == [20, 30]
    assert np.allclose(a, [0.2, 0.3]) and np.allclose(b, [0.9, 0.8])


def test_no_window_in_common_is_reported_as_nothing_rather_than_a_number():
    a, b, at = PR.paired([1], [0.5], [2], [0.5])
    assert at == [] and a.size == 0
    d = PR.difference(a, b)
    assert d["windows"] == 0 and np.isnan(d["difference"])


def test_a_difference_present_on_every_window_is_resolved_although_the_runs_overlap_widely():
    """The reason for pairing: both runs spread from 0.50 to 0.70, so their separate intervals overlap
    almost entirely, while one is ahead on every single window."""
    base = np.linspace(0.50, 0.70, 24)
    a, b = base + 0.02, base
    d = PR.difference(a, b, draws=1000)
    assert np.isclose(d["difference"], 0.02)
    assert d["ci95"][0] > 0 and d["share_of_draws_a_ahead"] == 1.0
    assert a.std() > 5 * (a - b).std(), "the window dominates the spread, which is what pairing removes"


def test_two_runs_that_are_the_same_show_no_difference_and_no_width():
    v = np.array([0.4, 0.6, 0.55])
    d = PR.difference(v, v, draws=200)
    assert d["difference"] == 0.0 and d["ci95"] == [0.0, 0.0]


def test_bands_are_matched_on_the_separation_in_bases_not_on_the_diagonal():
    """A 5 kb store and a 100 kb store number their diagonals differently, so only the separation can
    match them."""
    a = dict(ranking_by_separation=[dict(first_offset=1, last_offset=2, first_bases=100_000, last_bases=200_000),
                                    dict(first_offset=8, last_offset=10, first_bases=800_000, last_bases=1_000_000)])
    b = dict(ranking_by_separation=[dict(first_offset=20, last_offset=40, first_bases=100_000, last_bases=200_000),
                                    dict(first_offset=160, last_offset=200, first_bases=800_000, last_bases=900_000)])
    got = PR.bands_shared(a, b)
    assert len(got) == 1
    assert got[0][0]["first_offset"] == 1 and got[0][1]["first_offset"] == 20


def test_the_whole_run_writes_the_paired_difference_per_band(tmp_path: Path):
    def run(name, cell, offs, vals, band_vals):
        return dict(stores=name, cell=cell, held_out_window_at=offs, ranking_per_window=vals,
                    ranking_by_separation=[dict(first_offset=1, last_offset=2, first_bases=800_000,
                                                last_bases=1_000_000, window_at=offs, per_window=band_vals)])
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(run("100kb", 100_000, [5, 6, 7], [0.60, 0.62, 0.58], [0.70, 0.72, 0.68])))
    b.write_text(json.dumps(run("5kb", 5_000, [5, 6, 7], [0.55, 0.57, 0.53], [0.50, 0.52, 0.48])))
    out = tmp_path / "out.json"
    PR.main([str(a), str(b), str(out)])
    got = json.loads(out.read_text())
    assert np.isclose(got["overall_ranking"]["difference"], 0.05)
    assert got["overall_ranking"]["ci95"][0] > 0
    assert len(got["by_separation"]) == 1
    assert np.isclose(got["by_separation"][0]["difference"], 0.20)
    assert got["by_separation"][0]["first_bases"] == 800_000
    assert got["windows_only_one_run_scored"] == 0
