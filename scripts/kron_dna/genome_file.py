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


def shares(groups: dict[str, str], total: float, weight: dict[str, float] | None = None) -> dict[str, float]:
    """``{genome: group}`` -> ``{genome: share}``: ``total`` split between groups by sqrt(count) times the group's
    ``weight`` (default 1), equally inside a group."""
    count: dict[str, int] = {}
    for g in groups.values():
        count[g] = count.get(g, 0) + 1
    w = {g: math.sqrt(n) * (weight or {}).get(g, 1.0) for g, n in count.items()}
    norm = sum(w.values())
    return {name: total * w[g] / norm / count[g] for name, g in groups.items()}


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
    sh = shares(ready, total, factors)
    rows = ["genome\tshare\tcontext\theld\thead\tstore\tsplit" + ("\thint" if hint else "")]
    hinted = 0
    for n in sorted(ready, key=lambda n: (ready[n], n)):
        ctx = CLADE_CONTEXT.get(entries[n], OTHER)
        row = (f"{n}\t{sh[n]:.6g}\t{ctx}\tnone\t-\t-\t-" if n in bare
               else f"{n}\t{sh[n]:.6g}\t{ctx}\t-\t{head}\t{store}\t{split}")
        if hint:
            found = [p_ for p_ in sorted(interim_dir("tracks", n).glob(hint)) if (p_ / "labels.json").exists()]
            row += "\t" + (found[0].name if len(found) == 1 and n not in bare else "-")
            hinted += len(found) == 1 and n not in bare
        rows.append(row)
    if hint:
        typer.echo(f"with a hint store: {hinted} of {len(ready)} genomes")
    typer.echo(f"sequence only: {sum(n in bare for n in ready)} of {len(ready)} genomes")
    out.write_text(f"# {len(ready)} genomes, {total:g} of all training windows; scripts/kron_dna/genome_file.py\n"
                   + "\n".join(rows) + "\n")
    per: dict[str, list] = {}
    for n, g in ready.items():
        per.setdefault(g, []).append(sh[n])
    for g, v in sorted(per.items(), key=lambda kv: -sum(kv[1])):
        typer.echo(f"{g}: {len(v)} genomes, {sum(v):.4f} of all windows, {v[0]:.6f} each")
    if missing:
        print(f"not prepared, left out ({len(missing)}): {' '.join(missing)}", file=sys.stderr)


if __name__ == "__main__":
    typer.run(main)
