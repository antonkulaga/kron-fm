"""One signal bigWig per ENCODE experiment for an assembly, as the selection ``encode_fetch.py`` downloads.

    uv run python scripts/kron_dna/encode_select.py OUT.tsv --assembly mm10

Per assay, one output type (the human selections' choice): ChIP-seq and ATAC-seq ``fold change over control``,
DNase-seq ``read-depth normalized signal``, RNA-seq (total and polyA plus) the two strands of ``signal of unique
reads``. Per experiment, the file (for RNA-seq, the plus and minus pair, both of one processing run) over the most
biological replicates (the pooled one when there is one), then ENCODE's preferred run, then the newest. Released files only; single-cell, single-nucleus and
microRNA assays are not taken. PRO-cap, eCLIP, CAGE and RAMPAGE are stranded pairs like RNA-seq. ``--assays``
keeps only the named ones. Columns as the human selections: i, experiment, file, assay, biosample, target,
output_type, size, bio_reps, url, channel (the store's id: ``<experiment>_P`` / ``_M`` for a stranded pair).

``--all-replicates`` lists every file of the chosen processing run instead of one: ENCODE publishes no pooled
signal for PRO-cap, CAGE, RAMPAGE or RNA-seq, so one file per experiment is one biological replicate, a target
built from half or less of the experiment's reads (20 Dec 2026: 295 of 676 stranded experiments have two or more).
The table then has one row per file and the files of a channel share its ``channel`` id (``<experiment>_P`` /
``_M``, or the experiment for an unstranded assay); ``prep.py tracks binned`` stores the per-base mean of a
channel's files. ``bio_reps`` is each file's own replicate set. See :func:`choose_all` for the rule.
"""
from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from pathlib import Path

import polars as pl
import typer

API = "https://www.encodeproject.org"
WANT = {
    "ChIP-seq": ["fold change over control"],
    "ATAC-seq": ["fold change over control"],
    "DNase-seq": ["read-depth normalized signal"],
    "RNA-seq": ["plus strand signal of unique reads", "minus strand signal of unique reads"],
    "polyA plus RNA-seq": ["plus strand signal of unique reads", "minus strand signal of unique reads"],
    "total RNA-seq": ["plus strand signal of unique reads", "minus strand signal of unique reads"],
    # 5' end and RNA-binding assays: stranded pairs like RNA-seq (the trainer's request, 25 Nov 2026)
    "PRO-cap": ["plus strand signal of unique reads", "minus strand signal of unique reads"],
    "eCLIP": ["plus strand signal of unique reads", "minus strand signal of unique reads"],
    "CAGE": ["plus strand signal of unique reads", "minus strand signal of unique reads"],
    "RAMPAGE": ["plus strand signal of unique reads", "minus strand signal of unique reads"],
    # whole-genome reporter activity (genomic fragments in a plasmid), over the input library
    "STARR-seq": ["control normalized signal"],
}
STRAND = {"plus strand signal of unique reads": "P", "minus strand signal of unique reads": "M"}
# Experiments whose two strand files carry each other's label: the file ENCODE lists as plus follows the genes of
# the minus strand. Measured, never assumed: mean RNA-seq target at annotated splice sites of the channel's own
# strand over the other strand's (chr1 32-160 Mb), 0.05 and 0.03 for ENCSR916YUR as labelled, where the other 40
# channels of its store read 12 or more (20 Dec 2026). The correction was first made by hand in one table
# (28 Nov) and lost when the table was written again; it lives here so that no selection loses it.
REVERSED_STRAND = {"ENCSR916YUR"}
# Experiments held on one processing run against the rule's choice, each with its measured reason. ENCSR192NBO:
# the newer run's files (2021, ENCAN407QPI) hold signal on 0.4 % of bases, the 2018 run's on 13.6 %, same
# replicate, and the two correlate 0.64 in 32-base cells (20 Dec 2026).
PINNED_RUN = {"ENCSR192NBO": "ENCAN314FIB"}
FIELDS = ["accession", "dataset", "assay_term_name", "output_type", "file_size", "biological_replicates",
          "target.label", "biosample_ontology.term_name", "href", "status", "analyses.@id", "preferred_default",
          "date_created"]


def search(assembly: str) -> list[dict]:
    q = (f"{API}/search/?type=File&status=released&file_format=bigWig&assembly={assembly}&limit=all&format=json"
         + "".join(f"&field={f}" for f in FIELDS))
    out = subprocess.run(["curl", "-sS", "--fail", "--retry", "5", "--retry-all-errors", "--max-time", "900",
                          "-H", "Accept: application/json", q], capture_output=True, text=True, check=True).stdout
    return json.loads(out)["@graph"]


def analysis_of(f: dict) -> tuple:
    return tuple(sorted(x["@id"] if isinstance(x, dict) else x for x in (f.get("analyses") or [])))


def pinned(experiment: str, fs: list[dict]) -> list[dict]:
    """An experiment's files, cut to its pinned processing run where it has one (:data:`PINNED_RUN`)."""
    run = PINNED_RUN.get(experiment)
    if run is None:
        return fs
    return [f for f in fs if any(a.strip("/").split("/")[-1] == run for a in analysis_of(f))]


def strand_of(experiment: str, output_type: str) -> str:
    """``P`` or ``M`` for a stranded output type: the label's, exchanged for :data:`REVERSED_STRAND`."""
    s = STRAND[output_type]
    return {"P": "M", "M": "P"}[s] if experiment in REVERSED_STRAND else s


def choose(fs: list[dict], want: list[str]) -> tuple[tuple, dict] | None:
    """Of one experiment's files, one processing run's files for one replicate set, one per wanted output type.
    An experiment processed more than once holds several files of a replicate set and output type; the files of a
    stranded pair must come from one run (``analyses``), or the two strands differ in pipeline version. Among the
    complete groups (run, replicate set): the most replicates, then a run with a file ENCODE marks
    ``preferred_default``, then the newest (``date_created``), then the lowest accession. The answer does not
    follow the order of ENCODE's listing."""
    groups = defaultdict(dict)               # (run, replicate set) -> {output_type: file}
    for f in sorted(fs, key=lambda f: f["accession"]):
        key = (analysis_of(f), tuple(sorted(f.get("biological_replicates") or [])))
        groups[key].setdefault(f["output_type"], f)
    whole = [(k[1], d) for k, d in groups.items() if len(d) == len(want)]
    if not whole:
        return None

    def rank(x):
        d = x[1].values()
        return (-len(x[0]), -int(any(f.get("preferred_default") for f in d)),
                tuple(-ord(c) for c in max(f.get("date_created") or "" for f in d)), min(f["accession"] for f in d))

    return sorted(whole, key=rank)[0]


def choose_all(fs: list[dict], want: list[str]) -> tuple[tuple, dict] | None:
    """Of one experiment's files, every file of one processing run that the channel's mean is taken over: per
    wanted output type a list of files, and the biological replicates they cover.

    Within a run, the replicate sets present for every wanted output type are kept (so the two strands of a pair
    rest on the same replicates), and of those a set that lies inside a larger one is dropped: a pooled file stands
    for its replicates and is never averaged with them. Every file of a kept set is taken, so a replicate
    sequenced twice (ENCSR799DGV holds a second file per replicate and strand, submitted as ``reseq2``: the same
    library sequenced again) enters with both files. The mean over files weighs each file alike; for signal that
    is a count of reads it is the pooled count over the number of files. Among the runs: the most replicates
    covered, then a run with a file ENCODE marks ``preferred_default``, then the newest, then the lowest
    accession. The answer does not follow the order of ENCODE's listing."""
    runs: dict = defaultdict(lambda: defaultdict(list))        # run -> output type -> files
    for f in sorted(fs, key=lambda f: f["accession"]):
        runs[analysis_of(f)][f["output_type"]].append(f)
    reps = lambda f: tuple(sorted(f.get("biological_replicates") or []))
    whole = []
    for by in runs.values():
        if any(ot not in by for ot in want):
            continue
        common = set.intersection(*[{reps(f) for f in by[ot]} for ot in want])
        top = {s for s in common if not any(set(s) < set(o) for o in common)}
        if top:
            whole.append((tuple(sorted({r for s in top for r in s})), {ot: [f for f in by[ot] if reps(f) in top] for ot in want}))
    if not whole:
        return None

    def rank(x):
        d = [f for fs_ in x[1].values() for f in fs_]
        return (-len(x[0]), -int(any(f.get("preferred_default") for f in d)),
                tuple(-ord(c) for c in max(f.get("date_created") or "" for f in d)), min(f["accession"] for f in d))

    return sorted(whole, key=rank)[0]


def main(out: Path, assembly: str = typer.Option(...),
         assays: str = typer.Option("", help="'+'-joined assays to keep (default: all of WANT), e.g. PRO-cap+CAGE"),
         all_replicates: bool = typer.Option(False, "--all-replicates", help="every file of the chosen run, one row "
                                             "each, a channel's files sharing its channel id: the store holds their mean")
         ) -> None:
    files = search(assembly)
    keep = set(assays.split("+")) if assays else set(WANT)
    if keep - set(WANT):
        raise typer.BadParameter(f"no output type chosen for {sorted(keep - set(WANT))}; known: {sorted(WANT)}")
    by_exp: dict = defaultdict(list)
    for f in files:
        a = f.get("assay_term_name")
        a = "/".join(a) if isinstance(a, list) else a
        if a in keep and f.get("output_type") in WANT[a]:
            by_exp[(a, f["dataset"])].append(f)
    rows = []
    for (assay, exp), fs in sorted(by_exp.items()):
        e = exp.strip("/").split("/")[-1]
        got = (choose_all if all_replicates is True else choose)(pinned(e, fs), WANT[assay])
        if got is None:
            continue
        r, d = got
        for ot in WANT[assay]:
            for f in (d[ot] if all_replicates is True else [d[ot]]):
                own = ",".join(map(str, sorted(f.get("biological_replicates") or []))) if all_replicates is True else ",".join(map(str, r))
                rows.append(dict(experiment=e, file=f["accession"], assay=assay,
                                 biosample=(f.get("biosample_ontology") or {}).get("term_name", ""),
                                 target=(f.get("target") or {}).get("label", ""), output_type=ot,
                                 size=int(f.get("file_size") or 0), bio_reps=own,
                                 url=f"{API}{f['href']}",
                                 # the store's channel id: a stranded pair is <experiment>_P and _M, else the file
                                 # (with every replicate listed, the experiment: its files share the channel)
                                 channel=(e + "_" + strand_of(e, ot)) if ot in STRAND else (e if all_replicates is True else f["accession"])))
    df = pl.DataFrame(rows).with_row_index("i")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(out, separator="\t")
    summ = df.group_by("assay").agg(pl.len().alias("files"), pl.col("experiment").n_unique().alias("experiments"),
                                    pl.col("channel").n_unique().alias("channels"),
                                    (pl.col("size").sum() / 1e9).round(1).alias("GB")).sort("assay")
    typer.echo(summ)
    typer.echo(f"{df.height} files, {df['size'].sum() / 1e12:.2f} TB -> {out}")


if __name__ == "__main__":
    typer.run(main)
