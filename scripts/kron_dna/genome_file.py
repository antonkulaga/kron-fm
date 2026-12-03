"""The table of further genomes ``genome-train --genome-file`` reads, from a manifest of prepared genomes.

    uv run python scripts/kron_dna/genome_file.py OUT.tsv --total 0.10 [--manifest sources-wide.toml] \
        [--weight mammals=4] [--also amex_ukyamexf1=amphibians --also cpic_asm1138683v2="turtles and crocodilians"]

Shares: ``--total`` (of all training windows) is divided between the clade groups in proportion to the square root
of each group's number of genomes, and equally between a group's genomes. So a group with four times the genomes
gets twice the windows, not four times: mammals and fish do not crowd out amphibians and sharks, and a 20-Gb newt
gets no more than a 1-Gb bird of its group. ``--weight GROUP=FACTOR`` multiplies a group's part. Context: one id per clade group (``CLADE_CONTEXT``), not per genome:
the species range has 128 ids, and a species met only at inference has none of its own but does have a clade.
``--sequence-only`` names genomes (by manifest name or Latin binomial; ``--sequence-only-file``: one per line) that
train on their sequence alone: no gene labels and nothing held out, for species we mean to re-annotate, whose own
annotation would teach its gaps; ``--min-busco`` adds every genome whose annotation scores under it. Only genomes whose genome (and, unless sequence-only, gene labels and split) exist
are written; the others are listed on stderr.
"""
from __future__ import annotations

import math
import sys
import tomllib
from pathlib import Path

import typer

from kron_core.paths import interim_dir

HERE = Path(__file__).resolve().parent
# ids in the species range (64..191); 64-86 are single species of the first sets
CLADE_CONTEXT = {"mammals": 100, "birds": 101, "turtles and crocodilians": 102, "lizards and snakes": 103,
                 "amphibians": 104, "ray-finned fish": 105, "sharks and rays": 106, "other chordates": 107,
                 "insects": 108, "other invertebrates (Arthropoda)": 109, "other invertebrates (Mollusca)": 110}
OTHER = 111                                           # every other invertebrate phylum


def clade_of(group: str) -> str:
    return group if group in CLADE_CONTEXT else "other invertebrates"


def shares(groups: dict[str, str], total: float, weight: dict[str, float] | None = None,
           factor: dict[str, float] | None = None) -> dict[str, float]:
    """``{genome: group}`` -> ``{genome: share}``. A group's part is sqrt(count) times the group's ``weight``
    (default 1), divided equally between its genomes; each genome's part is then multiplied by its own ``factor``
    (default 1: quality, long life, a model organism) and everything is scaled so the shares sum to ``total``.
    So factors move windows inside a group and between groups: a group of high-factor genomes gains."""
    count: dict[str, int] = {}
    for g in groups.values():
        count[g] = count.get(g, 0) + 1
    raw = {name: math.sqrt(count[g]) * (weight or {}).get(g, 1.0) / count[g] * (factor or {}).get(name, 1.0)
           for name, g in groups.items()}
    norm = sum(raw.values())
    return {name: total * v / norm for name, v in raw.items()}


def steps(text: str) -> list[tuple[float, float]]:
    """``"0.97=2,0.95=1.5"`` -> [(0.97, 2.0), (0.95, 1.5)], highest threshold first."""
    out = [(float(a), float(b)) for a, b in (t.split("=", 1) for t in text.split(",") if t.strip())]
    return sorted(out, reverse=True)


def step_factor(value, table: list[tuple[float, float]]) -> float:
    """The factor of the highest threshold ``value`` reaches; 1 below all of them or without a value."""
    if value is None:
        return 1.0
    return next((f for t, f in table if float(value) >= t), 1.0)


def seq_only_names(tokens: list[str], latin: dict[str, str], known: dict) -> set[str]:
    """Manifest names for tokens that are a name or a Latin binomial (a binomial matches every assembly and
    subspecies of it); a token that matches nothing is an error. Empty lines and ``#`` comments are skipped."""
    out = set()
    for t in (x.split("#")[0].strip() for x in tokens):
        if not t:
            continue
        hit = {t} if t in known else {n for n, l in latin.items() if l == t or l.startswith(t + " ")}
        if not hit:
            raise typer.BadParameter(f"--sequence-only {t!r}: no genome of the manifest has that name or species")
        out |= hit
    return out


def main(out: Path, total: float = typer.Option(...), manifest: Path = HERE / "sources-wide.toml",
         also: list[str] = typer.Option([], help="NAME=GROUP: a prepared genome of another manifest"),
         weight: list[str] = typer.Option([], help="GROUP=FACTOR: that clade group's windows times FACTOR against "
                                                   "the square-root rule (e.g. mammals=4)"),
         sequence_only: list[str] = typer.Option([], help="a genome (manifest name or Latin binomial) that trains "
                                                          "on sequence alone, nothing held out"),
         sequence_only_file: Path = typer.Option(None, help="such genomes, one per line"),
         min_busco: float = typer.Option(0.0, help="genomes whose annotation's BUSCO completeness (the manifest's "
                                                   "busco) is under this are sequence-only too; one without a "
                                                   "value counts as under it"),
         hint: str = typer.Option("", help="a glob under each genome's track folder (e.g. "
                                           "'gene-structure-miniprot-*'): where exactly one store matches, it is "
                                           "written as the row's hint"),
         factor_n50: str = typer.Option("", help="THRESHOLD=FACTOR[,...] on the manifest's n50 (contig N50, Mb): a "
                                                 "genome reaching a threshold gets that factor, e.g. 10=2"),
         factor_busco: str = typer.Option("", help="the same on the annotation's BUSCO completeness, e.g. "
                                                   "0.97=2,0.95=1.5"),
         factor_list: list[str] = typer.Option([], help="FILE=FACTOR: genomes named in FILE's first column (manifest "
                                                        "name or Latin binomial; a header or '#' lines are skipped "
                                                        "when they match nothing) get FACTOR; repeat for several "
                                                        "lists (long-lived, model organisms); factors multiply"),
         head: str = "genes", store: str = "gene-structure-refseq", split: str = "split-orthologs-v1/split.u8") -> None:
    table = {n: e for n, e in tomllib.loads(manifest.read_text())["genome"].items() if e.get("role") == "train"}
    entries = {n: e["group"] for n, e in table.items()}
    entries.update(dict(a.split("=", 1) for a in also))
    bare = seq_only_names(list(sequence_only) + (sequence_only_file.read_text().splitlines() if sequence_only_file
                                                else []), {n: e.get("latin", "") for n, e in table.items()}, entries)
    if min_busco > 0:
        bare |= {n for n, e in table.items() if float(e.get("busco", 0.0)) < min_busco}
    ready, missing = {}, []
    for n, g in entries.items():
        files = [interim_dir("genome", n) / "bases.u8"]
        if n not in bare:
            files += [interim_dir("tracks", n) / store / "labels.json", interim_dir("tracks", n) / split]
        (ready.__setitem__(n, clade_of(g)) if all(f.exists() for f in files) else missing.append(n))
    if not ready:
        raise typer.Exit("no genome of the manifest is prepared")
    factors = {k: float(v) for k, v in (w.split("=", 1) for w in weight)}
    if set(factors) - set(ready.values()):
        raise typer.BadParameter(f"--weight names no group of the prepared genomes: {sorted(set(factors) - set(ready.values()))}")
    per = {n: 1.0 for n in ready}
    n50_t, busco_t = steps(factor_n50), steps(factor_busco)
    for n in ready:
        e = table.get(n, {})
        per[n] *= step_factor(e.get("n50"), n50_t) * step_factor(e.get("busco"), busco_t)
    latin = {n: e.get("latin", "") for n, e in table.items()}
    for item in factor_list:
        path_, _, f_ = item.rpartition("=")
        names_ = set()
        for line in Path(path_).read_text().splitlines():
            t = line.split("\t")[0].split("#")[0].strip()
            if t:
                names_ |= {t} if t in ready else {n for n, l in latin.items() if l == t or l.startswith(t + " ")}
        for n in names_ & set(ready):
            per[n] *= float(f_)
        typer.echo(f"{Path(path_).name}: factor {float(f_):g} for {len(names_ & set(ready))} genomes")
    sh = shares(ready, total, factors, per)
    rows = ["genome\tshare\tcontext\theld\thead\tstore\tsplit" + ("\thint" if hint else "") + "\taccession\tfactor"]
    hinted = 0
    for n in sorted(ready, key=lambda n: (ready[n], n)):
        ctx = CLADE_CONTEXT.get(entries[n], OTHER)
        row = (f"{n}\t{sh[n]:.6g}\t{ctx}\tnone\t-\t-\t-" if n in bare
               else f"{n}\t{sh[n]:.6g}\t{ctx}\t-\t{head}\t{store}\t{split}")
        if hint:
            found = [p_ for p_ in sorted(interim_dir("tracks", n).glob(hint)) if (p_ / "labels.json").exists()]
            row += "\t" + (found[0].name if len(found) == 1 and n not in bare else "-")
            hinted += len(found) == 1 and n not in bare
        acc = "_".join(str(table.get(n, {}).get("accession", "-")).split("_")[:2]) or "-"
        rows.append(f"{row}\t{acc}\t{per[n]:g}")
    if hint:
        typer.echo(f"with a hint store: {hinted} of {len(ready)} genomes")
    typer.echo(f"sequence only: {sum(n in bare for n in ready)} of {len(ready)} genomes")
    out.write_text(f"# {len(ready)} genomes, {total:g} of all training windows; scripts/kron_dna/genome_file.py\n"
                   + "\n".join(rows) + "\n")
    by_group: dict[str, list] = {}
    for n, g in ready.items():
        by_group.setdefault(g, []).append(sh[n])
    for g, v in sorted(by_group.items(), key=lambda kv: -sum(kv[1])):
        typer.echo(f"{g}: {len(v)} genomes, {sum(v):.4f} of all windows, {min(v):.6f} to {max(v):.6f} each")
    if missing:
        print(f"not prepared, left out ({len(missing)}): {' '.join(missing)}", file=sys.stderr)


if __name__ == "__main__":
    typer.run(main)
