"""Does training's data side start with hundreds of further genomes? CPU only, no model.

    uv run python scripts/kron_dna/diag/loader_check.py GENOME_FILE.tsv OUT.json --primary-store STORE \
        [--windows 1000] [--length 1048576] [--take 65536]

Opens what ``genome-train --genome-file`` opens for the further genomes: each genome (``multigenome``), each head's
stores as one ``SpeciesStores`` over the primary's store, each per-base split; then draws ``--windows`` training
windows as the trainer does (a genome by its share, a contig by length, a start inside it) and reads the bases, the
head's labels on ``--take`` bases and the split there. Reports the start-up time, the time per window, the process's
resident memory and open files after opening and after drawing, and the address space mapped. It does not run the
trainer's own loop: a genome that opens here but breaks a later step of the trainer is not caught.
"""
from __future__ import annotations

import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import typer

from kron_core.paths import interim_dir
from kron_dna import multigenome as MG
from kron_dna import xheads as XH


def usage() -> dict:
    rss = vm = 0
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            rss = int(line.split()[1]) * 1024
        if line.startswith("VmSize:"):
            vm = int(line.split()[1]) * 1024
    return dict(resident_gb=round(rss / 2 ** 30, 2), mapped_gb=round(vm / 2 ** 30, 1),
                open_files=len(os.listdir("/proc/self/fd")),
                open_files_limit=resource.getrlimit(resource.RLIMIT_NOFILE)[0])


def main(genome_file: Path, out: Path, primary_store: list[str] = typer.Option(..., help="HEAD=STORE of the primary "
                                                                               "genome, per head the file names"),
         windows: int = 1000, length: int = 1 << 20, take: int = 1 << 16, seed: int = 0) -> None:
    t0 = time.time()
    g_txt, s_txt, p_txt = MG.read_genome_file(genome_file, lambda n: interim_dir("tracks", n))
    genomes = MG.load_further_genomes(MG.parse_genome_specs(g_txt), lambda n: interim_dir("genome", n))
    by_name = {g.name: g for g in genomes}
    primary = {h: XH.open_store(p) for h, p in (t.split("=", 1) for t in primary_store)}
    extra: dict = {h: {} for h in primary}
    for t in s_txt:
        h, _, rest = t.partition("=")
        g, _, path = rest.partition(":")
        st = XH.open_store(path)
        if st.dense.shape[0] != len(by_name[g].bases):
            raise typer.BadParameter(f"{h}={g}: the store covers {st.dense.shape[0]:,} bases, the genome "
                                     f"{len(by_name[g].bases):,}")
        extra[h][g] = st
    stores = {h: XH.SpeciesStores(primary[h], extra[h]) for h in primary}
    splits = {}
    for t in p_txt:
        g, _, path = t.partition("=")
        splits[g] = np.memmap(path, dtype=np.uint8, mode="r")
        if len(splits[g]) != len(by_name[g].bases):
            raise typer.BadParameter(f"split of {g}: {len(splits[g]):,} bases, the genome {len(by_name[g].bases):,}")
    opened = dict(seconds=round(time.time() - t0, 1), **usage())
    typer.echo(f"opened {len(genomes)} genomes, {sum(map(len, extra.values()))} stores, {len(splits)} splits: {opened}")
    rng = np.random.default_rng(seed)
    share = np.array([g.share for g in genomes])
    t1, drawn, short, positives, supervised = time.time(), 0, 0, 0, 0
    for _ in range(windows):
        g = genomes[int(rng.choice(len(genomes), p=share / share.sum()))]
        row = g.train.row(int(rng.choice(g.train.height, p=g.train_p)), named=True)
        n = min(length, int(row["len"]))
        short += n < length
        at = int(row["offset"]) + int(rng.integers(0, int(row["len"]) - n + 1))
        x = np.asarray(g.bases[at:at + n])
        k = min(take, n)
        for h, st in stores.items():
            if g.name in extra[h]:
                positives += int(np.asarray(st.window(at, k, k, genome=g.name)).astype(bool).sum())
        if g.name in splits:
            supervised += int((np.asarray(splits[g.name][at:at + k]) == 1).sum())
        drawn += int(x.shape[0] > 0)
    dt = time.time() - t1
    after = usage()
    res = dict(genomes=len(genomes), stores=sum(map(len, extra.values())), splits=len(splits), opened=opened,
               windows=drawn, shorter_than_asked=int(short), seconds_per_window=round(dt / max(drawn, 1), 4),
               after_drawing=after, label_positives=positives, supervised_bases=supervised,
               outputs={h: len(st.ids) for h, st in stores.items()})
    out.write_text(json.dumps(res, indent=1))
    typer.echo(json.dumps(res))


if __name__ == "__main__":
    typer.run(main)
