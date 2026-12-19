"""Every measured track set on disk against what a launch trains on (Anton, 18 Dec 2026: "if we hold so much data
why ... is not yet used for training": cattle, rat and 14 liver sets had sat unused for two to four weeks because
nothing compared the disk with the recipe).

    python scripts/kron_dna/runs/store_audit.py RUN_DIR [...] [--args-file FILE] [--held-out NAME ...]

Disk: every folder under ``interim/tracks/<genome>/`` that holds measured signal (``binned.json``, ``methyl.json``,
``dense.json`` or ``values.json``; gene and splice label sets are not tracks), and the NTv3 collection's per-base
sets under ``interim/genome/<genome>/ntv3``. A set counts as used when its path is in the last ``args:`` line of a
run's ``manifest.txt`` (or in ``--args-file``, a recipe not yet launched), or in a genome table that line names
(``--genome-file``); an NTv3 per-base set also when a binned copy of it (``tracks/<genome>/ntv3-*``) is. Per genome: sets on disk, sets used, and
for a genome with none used its largest set. ``--held-out``: genomes left out on purpose (a test), reported apart.
Exit status 1 when a genome with measured tracks is used by no run and is not held out: run it before a launch and
put its table in the launch post.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import typer

from kron_core.paths import interim_dir

MEASURED = ("binned.json", "methyl.json", "dense.json", "values.json")


def channels(store: Path) -> int:
    for f in MEASURED:
        if (store / f).exists():
            d = json.load(open(store / f))
            return len(d.get("ids", [])) or int(d.get("n_tracks") or 0)
    return 0


def on_disk(tracks: Path, genomes: Path) -> dict[str, list[Path]]:
    """``{genome: [store, ...]}`` of the measured track sets; an NTv3 set's genome is named ``<genome> (NTv3)``."""
    out: dict[str, list[Path]] = {}
    for g in sorted(p for p in tracks.iterdir() if p.is_dir()):
        st = sorted(p for p in g.iterdir() if p.is_dir() and any((p / f).exists() for f in MEASURED))
        if st:
            out[g.name] = st
    for p in sorted(genomes.glob("*/ntv3")):
        if (p / "dense.json").exists():
            out.setdefault(f"{p.parent.name} (NTv3)", []).append(p)
    return out


def used_paths(text: str) -> set[str]:
    """Every path in ``text`` (a launch's arguments), with what precedes it (``name=genome:``) cut off."""
    return {m.rstrip("'\"") for m in re.findall(r"/[^\s:='\"]+", text)}


def table_paths(text: str, tracks: Path) -> set[str]:
    """The stores a launch reads through its genome tables (``--genome-file FILE``: tab-separated rows with a
    ``genome`` and a ``store`` column, several stores comma-separated, ``-`` for none): a store named without a
    folder is that genome's ``tracks/<genome>/<name>``. Without this a set that enters by the table reads as
    unused (19 Dec: the 14 liver sets and the binned NTv3 sets of cattle and rat did)."""
    out: set[str] = set()
    for f in re.findall(r"--genome-file[ =]+['\"]?([^\s'\"]+)", text):
        head = None
        for line in Path(f).read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            c = line.split("\t")
            if c[0] == "genome":
                head = c
                continue
            if head is None or "store" not in head:
                continue
            r = dict(zip(head, c + [""] * (len(head) - len(c))))
            for st in r["store"].split(","):
                if st and st != "-":
                    out.add(st if st.startswith("/") else str(tracks / r["genome"] / st))
    return out


def audit(disk: dict[str, list[Path]], used: set[str], held_out: set[str]) -> tuple[list[tuple], list[str]]:
    rows, missing = [], []
    for g, stores in disk.items():
        n_used = sum(str(s) in used for s in stores)
        name = g.split(" ")[0]
        if g.endswith(" (NTv3)") and not n_used:        # the per-base set counts when a binned copy of it is read
            n_used = sum("/" + name + "/ntv3-" in u for u in used)
        state = "used" if n_used else ("held out" if name in held_out else "NOT USED")
        big = max(stores, key=channels)
        rows.append((g, len(stores), n_used, state, "" if n_used else f"{big.name} ({channels(big)} channels)"))
        if state == "NOT USED":
            missing.append(g)
    return rows, missing


def main(runs: list[Path] = typer.Argument(None, help="run directories (their last manifest args line)"),
         args_file: Path = typer.Option(None, help="a file with a recipe's arguments, for a run not yet launched"),
         held_out: list[str] = typer.Option([], help="genomes left out of training on purpose")) -> None:
    text = ""
    for r in runs or []:
        text += [l for l in open(r / "manifest.txt") if l.startswith("args: ")][-1]
    if args_file:
        text += args_file.read_text()
    if not text:
        raise typer.BadParameter("give a run directory or --args-file")
    disk = on_disk(interim_dir("tracks"), interim_dir("genome"))
    rows, missing = audit(disk, used_paths(text) | table_paths(text, interim_dir("tracks")), set(held_out))
    print("| genome | track sets on disk | used | state | largest unused set |\n|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print(f"\n{len(rows)} genomes with measured tracks; {sum(r[3] == 'used' for r in rows)} used, "
          f"{sum(r[3] == 'held out' for r in rows)} held out, {len(missing)} not used: {', '.join(missing) or 'none'}")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    typer.run(main)
