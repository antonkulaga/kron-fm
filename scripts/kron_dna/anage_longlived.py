"""Which species of a genome manifest are long-lived for their kind? From AnAge (the Human Ageing Genomic Resources'
table of maximum longevity; genomics.senescence.info, CC BY).

    uv run python scripts/kron_dna/anage_longlived.py ANAGE.txt MANIFEST.toml OUT.tsv [--lq 1.5] [--years 40]

Per taxonomic class with at least 30 species that have both an adult weight and a maximum longevity of acceptable
data quality, log10(longevity) is fitted on log10(adult weight) (least squares); a species' longevity quotient (LQ)
is its recorded maximum over the fitted value for its weight. A species is called long-lived when its LQ is at
least ``--lq``, or its maximum is at least ``--years`` whatever its size; without a weight or a class fit, when its
maximum is at least twice its class's median. Species are matched by Latin binomial (genus and species; a
subspecies takes its species' row). OUT.tsv has every manifest genome with what was found; the names with
``long_lived = yes`` are what ``genome_file.py --factor-list`` reads (column 1).
"""
from __future__ import annotations

import csv
import math
import statistics
import tomllib
from pathlib import Path

import typer


def read_anage(path: Path) -> dict:
    rows = {}
    with open(path, encoding="latin-1") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                age = float(r["Maximum longevity (yrs)"])
            except ValueError:
                continue
            w = r["Adult weight (g)"] or r["Body mass (g)"]
            rows[f"{r['Genus']} {r['Species']}"] = dict(
                cls=r["Class"], age=age, weight=float(w) if w else None,
                ok=r["Data quality"] not in ("low", "questionable"), common=r["Common name"])
    return rows


def class_fits(rows: dict, least: int = 30) -> dict:
    """class -> (intercept, slope) of log10(age) on log10(weight), and class -> median age."""
    by: dict = {}
    for r in rows.values():
        if r["ok"] and r["weight"] and r["age"] > 0:
            by.setdefault(r["cls"], []).append((math.log10(r["weight"]), math.log10(r["age"])))
    fits = {}
    for c, pts in by.items():
        if len(pts) < least:
            continue
        mx, my = statistics.fmean(x for x, _ in pts), statistics.fmean(y for _, y in pts)
        sxx = sum((x - mx) ** 2 for x, _ in pts)
        slope = sum((x - mx) * (y - my) for x, y in pts) / sxx
        fits[c] = (my - slope * mx, slope)
    med: dict = {}
    for r in rows.values():
        if r["ok"]:
            med.setdefault(r["cls"], []).append(r["age"])
    return fits, {c: statistics.median(v) for c, v in med.items()}


def grade(r: dict, fits: dict, med: dict, lq: float, years: float) -> tuple[float | None, bool]:
    q = None
    if r["weight"] and r["cls"] in fits:
        a, b = fits[r["cls"]]
        q = r["age"] / 10 ** (a + b * math.log10(r["weight"]))
    long_ = r["age"] >= years or (q >= lq if q is not None else r["age"] >= 2 * med.get(r["cls"], math.inf))
    return q, bool(long_)


def main(anage: Path, manifest: Path, out: Path, lq: float = 1.5, years: float = 40.0) -> None:
    rows = read_anage(anage)
    fits, med = class_fits(rows)
    table = tomllib.loads(manifest.read_text())["genome"]
    n = found = longs = 0
    with open(out, "w") as f:
        f.write("genome\tlatin\tcommon_name\tclass\tmax_longevity_years\tadult_weight_g\tlongevity_quotient\tlong_lived\n")
        for name, e in table.items():
            latin = " ".join(str(e.get("latin", "")).split()[:2])
            r = rows.get(latin)
            n += 1
            if r is None:
                f.write(f"{name}\t{latin}\t\t\t\t\t\tunknown\n")
                continue
            found += 1
            q, long_ = grade(r, fits, med, lq, years)
            longs += long_
            f.write(f"{name}\t{latin}\t{r['common']}\t{r['cls']}\t{r['age']:g}\t{r['weight'] or ''}\t"
                    f"{'' if q is None else f'{q:.2f}'}\t{'yes' if long_ else 'no'}\n")
    typer.echo(f"{found} of {n} genomes' species are in AnAge; {longs} long-lived (LQ >= {lq} or {years:g} years); "
               f"class fits: " + ", ".join(f"{c} slope {b:.2f}" for c, (a, b) in sorted(fits.items())))


if __name__ == "__main__":
    typer.run(main)
