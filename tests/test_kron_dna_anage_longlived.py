"""anage_longlived.py: long-lived for its kind, from maximum longevity against body weight within a class."""
from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "anage_longlived", Path(__file__).parents[1] / "scripts" / "kron_dna" / "anage_longlived.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def rows():
    out = {}
    for k in range(40):                                       # a class whose longevity is 2 * weight ** 0.2 years
        w = 10.0 * 1.5 ** k
        out[f"Genus{k} typical"] = dict(cls="Mammalia", age=2 * w ** 0.2, weight=w, ok=True, common="")
    out["Small old"] = dict(cls="Mammalia", age=3 * 2 * 30.0 ** 0.2, weight=30.0, ok=True, common="")      # 3x its size's
    out["Huge plain"] = dict(cls="Mammalia", age=45.0, weight=1e7, ok=True, common="")   # old in years, typical for size
    out["No weight"] = dict(cls="Mammalia", age=100.0, weight=None, ok=True, common="")
    out["Lone thing"] = dict(cls="Rarea", age=5.0, weight=3.0, ok=True, common="")
    return out


def test_longevity_quotient_and_the_two_fallbacks():
    r = rows()
    fits, med = A.class_fits(r)
    assert set(fits) == {"Mammalia"} and abs(fits["Mammalia"][1] - 0.2) < 0.02
    q, long_ = A.grade(r["Genus5 typical"], fits, med, 1.5, 40)
    assert 0.8 < q < 1.2 and not long_
    q, long_ = A.grade(r["Small old"], fits, med, 1.5, 40)
    assert q > 2.5 and long_                                  # long-lived for its size, though only 12 years
    assert A.grade(r["Huge plain"], fits, med, 1.5, 40)[1]    # 45 years: long-lived whatever its size
    q, long_ = A.grade(r["No weight"], fits, med, 1.5, 40)
    assert q is None and long_
    q, long_ = A.grade(r["Lone thing"], fits, med, 1.5, 40)   # no fit for its class, not twice its class's median
    assert q is None and not long_
