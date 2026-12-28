"""The ways a fused JEPA step may hide columns: a whole assay, a cell type, or one assay of one cell type."""
from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import numpy as np
import pytest

from kron_dna import jtrack as J


@pytest.fixture(scope="module")
def recipe():
    spec = importlib.util.spec_from_file_location(
        "jepa_tracks_hide_by", Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SPEC = dict(name="human", genome="hg38", stores=["dnase:/nowhere/dnase", "rna:/nowhere/rna"])
TABLE = types.SimpleNamespace(channels=[3, 4], subs=[1, 1])
LABELS = {("hg38", "dnase", 0): "liver", ("hg38", "dnase", 1): "lung", ("hg38", "dnase", 2): "lung",
          ("hg38", "rna", 0): "liver", ("hg38", "rna", 1): "liver", ("hg38", "rna", 2): "lung"}   # rna 3: no label


def test_one_assay_of_one_cell_type_is_a_group_of_its_own(recipe):
    out, line = recipe.groupings_of(SPEC, TABLE, LABELS, ("cell-assay",))
    assert len(out) == 1
    g = out[0]
    assert g[1] == g[2] and g[3] == g[4]                          # lung's DNase, liver's RNA
    assert len({g[0], g[1], g[3], g[5], g[6]}) == 5               # five groups: the unlabelled channel has its own
    assert "5 groups of one assay of one cell type" in line and "hidden by cell-assay" in line
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(200):
        vis = J.hide_mask(out, rng, dna_only=0.0)
        assert vis[1] == vis[2] and vis[3] == vis[4] and vis.any() and not vis.all()
        seen.add((bool(vis[0]), bool(vis[3])))                    # liver's DNase and liver's RNA
    assert (True, False) in seen and (False, True) in seen        # a cell type shown one assay and hidden the other


def test_the_default_is_the_two_earlier_ways_and_a_wrong_name_is_refused(recipe):
    out, line = recipe.groupings_of(SPEC, TABLE, LABELS)
    assert len(out) == 2 and len(np.unique(out[0])) == 2 and "hidden by store, cell" in line
    with pytest.raises(Exception, match="store, cell, cell-assay"):
        recipe.groupings_of(SPEC, TABLE, LABELS, ("assay",))
    with pytest.raises(Exception, match="needs cell-type labels"):
        recipe.groupings_of(SPEC, TABLE, {}, ("cell-assay",))


def test_a_readout_hides_one_assay_of_a_cell_type_and_shows_its_others(recipe):
    signed = np.zeros(7, dtype=bool)
    rng = np.random.default_rng(0)
    hidden, chosen, line, what = recipe.hidden_groups(SPEC, TABLE, LABELS, "cell-assay", 1, signed, rng)
    assert what == "groups of one assay of one cell type" and len(chosen) == 1
    cols = np.flatnonzero(hidden)
    by_cell = recipe.groupings_of(SPEC, TABLE, LABELS, ("cell",))[0][0]
    cell = by_cell[cols[0]]
    assert (by_cell[cols] == cell).all() and (by_cell[~hidden] == cell).any()     # its other assay stays shown
    assert 6 not in cols                                                            # never the unlabelled channel
    whole, chosen, _, what = recipe.hidden_groups(SPEC, TABLE, LABELS, "cell", 1, signed, rng)
    assert what == "cell types" and not (by_cell[~whole] == by_cell[np.flatnonzero(whole)[0]]).any()
    with pytest.raises(Exception, match="cell or cell-assay"):
        recipe.hidden_groups(SPEC, TABLE, LABELS, "store", 1, signed, rng)


def test_no_function_of_the_script_reads_a_name_that_nothing_defines():
    """A readout once ran twelve minutes and died writing its result on a name left behind by a change
    (``by_cell``): every name a function loads must be its own, an enclosing function's, the module's or a builtin."""
    import ast
    import builtins
    src = (Path(__file__).parents[1] / "scripts" / "kron_dna" / "jepa_tracks.py").read_text()
    tree = ast.parse(src)
    top = set(dir(builtins)) | {"__file__", "__name__", "__doc__"}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n in tree.body:
            top.add(n.name)
    for n in tree.body:
        for m in ast.walk(n) if not isinstance(n, (ast.FunctionDef, ast.ClassDef)) else []:
            if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store):
                top.add(m.id)
            if isinstance(m, ast.alias):
                top.add((m.asname or m.name).split(".")[0])

    def bound(fn):
        names = {a.arg for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs}
        names |= {a.arg for a in (fn.args.vararg, fn.args.kwarg) if a}
        for m in ast.walk(fn):
            if isinstance(m, ast.Name) and isinstance(m.ctx, (ast.Store, ast.Del)):
                names.add(m.id)
            elif isinstance(m, (ast.FunctionDef, ast.ClassDef, ast.Lambda)) and m is not fn:
                if not isinstance(m, ast.Lambda):
                    names.add(m.name)
                names |= {a.arg for a in m.args.args + m.args.kwonlyargs + m.args.posonlyargs} if not isinstance(m, ast.ClassDef) else set()
                names |= {a.arg for a in (m.args.vararg, m.args.kwarg) if a} if not isinstance(m, ast.ClassDef) else set()
            elif isinstance(m, ast.alias):
                names.add((m.asname or m.name).split(".")[0])
            elif isinstance(m, ast.ExceptHandler) and m.name:
                names.add(m.name)
            elif isinstance(m, (ast.Global, ast.Nonlocal)):
                names |= set(m.names)
        return names

    missing = {}
    for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
        own = bound(fn)
        bad = sorted({m.id for m in ast.walk(fn) if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Load)
                      and m.id not in own and m.id not in top})
        if bad:
            missing[fn.name] = bad
    assert not missing, missing
