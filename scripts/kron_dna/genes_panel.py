"""Gene-structure scores of our model and of projected annotations (gene finders, protein and annotation transfer) on
one shared panel: per species the same windows and the same annotated exons, or the species is not compared.

    uv run python scripts/kron_dna/genes_panel.py OUT.json OUT.md --ours LABEL --decoder hmm
        --baseline NAME=GLOB [--baseline NAME=GLOB ...] SPECIES_DIR [SPECIES_DIR ...]

``SPECIES_DIR`` holds ``<LABEL>.genes.json`` (``genes_eval.py score``) and ``*.projected.json`` (a projected
annotation scored on the same windows). A baseline is the files matching its glob, at most one per species; where a
glob matches several the first in sorted order is taken and named in the output.

Per species and method: genic F1 (per base) and the F1 of exact coding exons over isoforms (ours with ``--decoder``,
key ``cds_exon_variants.<decoder>.isoforms``). A method is on the panel of a species only if its count of annotated
isoform exons and its windows equal ours there: another count means other windows or another answer key, and the
row says ``other panel`` instead of a score. Means are given over the species where every listed method is on the
panel, and say which those are.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def ours_row(j: dict, decoder: str) -> dict:
    a = next(iter(j["annotations"].values()))
    iso = a["cds_exon_variants"][decoder]["isoforms"]
    return dict(genic_f1=a["genic_f1"], exon_f1=iso["f1"], annotated=int(iso["annotated"]), windows=int(j["n_windows"]))


def projected_row(j: dict) -> dict:
    return dict(genic_f1=j["genic_f1"], exon_f1=j["isoforms"]["f1"], annotated=int(j["isoforms"]["annotated"]),
                windows=int(j["windows"]))


def panel(dirs: list[Path], label: str, decoder: str, baselines: dict) -> dict:
    out = {}
    for d in dirs:
        f = d / f"{label}.genes.json"
        if not f.exists():
            continue
        me = ours_row(json.loads(f.read_text()), decoder)
        rows = {"ours": me | dict(file=f.name, same_panel=True)}
        for name, pattern in baselines.items():
            hits = sorted(d.glob(pattern))
            if not hits:
                continue
            r = projected_row(json.loads(hits[0].read_text()))
            rows[name] = r | dict(file=hits[0].name, others=[h.name for h in hits[1:]],
                                  same_panel=(r["annotated"], r["windows"]) == (me["annotated"], me["windows"]))
        out[d.name] = rows
    return out


def means(p: dict, methods: list[str]) -> dict:
    sp = [s for s, rows in p.items() if all(m in rows and rows[m]["same_panel"] for m in methods)]
    return dict(species=sp, **{m: {k: sum(p[s][m][k] for s in sp) / len(sp) for k in ("genic_f1", "exon_f1")}
                                for m in methods}) if sp else dict(species=[])


def table(p: dict, methods: list[str], mean: dict) -> str:
    def cell(r):
        return "" if r is None else "other panel" if not r["same_panel"] else f"{r['genic_f1']:.3f} / {r['exon_f1']:.3f}"
    lines = ["| Species | Annotated exons | " + " | ".join(methods) + " |", "|---|---|" + "---|" * len(methods)]
    for s, rows in p.items():
        lines.append(f"| {s} | {rows['ours']['annotated']} | " + " | ".join(cell(rows.get(m)) for m in methods) + " |")
    if mean["species"]:
        lines.append(f"| **mean of {len(mean['species'])}** | | " + " | ".join(
            f"{mean[m]['genic_f1']:.3f} / {mean[m]['exon_f1']:.3f}" for m in methods) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> None:
    out_json, out_md, rest = Path(argv[0]), Path(argv[1]), argv[2:]
    label, decoder, baselines, dirs = "", "hmm", {}, []
    while rest:
        a = rest.pop(0)
        if a == "--ours":
            label = rest.pop(0)
        elif a == "--decoder":
            decoder = rest.pop(0)
        elif a == "--baseline":
            n, _, g = rest.pop(0).partition("=")
            baselines[n] = g
        else:
            dirs.append(Path(a))
    p = panel(dirs, label, decoder, baselines)
    methods = ["ours"] + list(baselines)
    mean = means(p, methods)
    out_json.write_text(json.dumps(dict(ours=label, decoder=decoder, baselines=baselines, species=p, mean=mean,
                                        cells="genic F1 / exact coding-exon F1 over isoforms"), indent=1))
    out_md.write_text(table(p, methods, mean))
    print(f"{len(p)} species with {label}; all methods on one panel in {len(mean['species'])}: {mean['species']}")


if __name__ == "__main__":
    main(sys.argv[1:])
