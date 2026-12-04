"""One verdict on a new track store: every quality check a reviewer has applied to realigned tracks, as functions.

    uv run python scripts/kron_dna/reads_t2t/track_screen.py screen STORE OUT.json [--work X --tag TAG] \
        [--samples SHEET.tsv] [--declare cancer --declare "cell line"] [--promoter H3K4me3]
    uv run python scripts/kron_dna/reads_t2t/track_screen.py runs X/prescreen.tsv OUT.json [--least 0.8]
    uv run python scripts/kron_dna/reads_t2t/track_screen.py table VERDICT.json [VERDICT.json ...]

``screen`` reads what the pipeline left beside a store and in its work folder, measures the rest, and writes one
record: a list of checks, each ``pass``, ``warn`` or ``fail`` with its value and its bar, and the store's verdict
(the worst of them). It exits 2 on a ``fail``. A reviewer, human or model, reads this record; it is meant to make a
second analysis of the same store unnecessary, not to replace reading the sample sheet with judgement.

The checks (each a function below, each with a test):

==================  ========================================================  ==========================
check               what it reads                                             bars (fail / warn)
==================  ========================================================  ==========================
placed              the aligner's log per library pool (work folder)          under 0.80 / under 0.90
inputs              all.bam.done: the alignment was made from the listed runs  another run list / -
runs                each run alone: share placed, mismatches of the placed    foreign reads land / under 0.90
source              source-check.json: the store against its bigWigs          Pearson under 0.99 / -
scale               binned.json: the scale did not fall back                  fallback / -
control             control-check-*.json: a channel against its own control   above 0.30 / above 0.20
gene_starts         gene-starts.json: signal at annotated gene starts         under 2 / under 6 (promoter marks)
signal_to_noise     the store: top 1 % of cells over the mean                 - / under 15 (promoter marks)
samples             the sample sheet: kind, health, treatment of each sample  undeclared condition / unknown
==================  ========================================================  ==========================

Where a bar comes from: the 14 liver stores of Villar 2015 and the 12 CHM13 ChIP channels (3 Dec 2026). They are
bars for histone ChIP over an input control; another assay needs its own.

``samples``: a tab-separated sheet with a header naming at least ``sample`` and ``kind`` (one of ``tissue``,
``primary cell``, ``cell line``, ``cancer line``, ``stem cell``, ``differentiated``, ``organoid``), optionally
``health`` (``healthy`` or a condition) and ``treatment`` (``none`` or what was done). A store built from a cancer
line, a diseased donor or a treated sample fails unless that condition is declared with ``--declare``: a model
that reads such a channel as healthy tissue learns the wrong thing (Anton, 3 Dec 2026). Without a sheet the check
warns: nobody recorded what the samples are.

``replicate`` (after ``run-starts``): each single library's enrichment at gene starts, from the prescreen's sampled
reads, against the best library of its mark; a library under half of it warns.

Not built yet, and named so in the record: a mark's identity against the same mark in a related species.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False)
ORDER = {"pass": 0, "warn": 1, "fail": 2}
KINDS = ("tissue", "primary cell", "cell line", "cancer line", "stem cell", "differentiated", "organoid")
#: sample kinds that are a condition of their own: they must be declared
CONDITION_KINDS = ("cell line", "cancer line", "organoid")


def check(name: str, status: str, value, bar: str, note: str = "") -> dict:
    return dict(check=name, status=status, value=value, bar=bar, note=note)


def graded(value: float, fail_under: float | None = None, warn_under: float | None = None,
           fail_over: float | None = None, warn_over: float | None = None) -> str:
    """``fail``, ``warn`` or ``pass`` of a number against lower and upper bars; a NaN fails."""
    if value != value:
        return "fail"
    if (fail_under is not None and value < fail_under) or (fail_over is not None and value > fail_over):
        return "fail"
    if (warn_under is not None and value < warn_under) or (warn_over is not None and value > warn_over):
        return "warn"
    return "pass"


def placed_share(log_text: str) -> float:
    """bowtie2's ``NN.NN% overall alignment rate`` as a share; NaN when the log has no such line (it did not end)."""
    m = re.findall(r"([0-9.]+)% overall alignment rate", log_text)
    return float(m[-1]) / 100 if m else float("nan")


def check_placed(logs: dict[str, str], fail: float = 0.80, warn: float = 0.90) -> list[dict]:
    """One check per library pool from its aligner log text."""
    out = []
    for name, text in sorted(logs.items()):
        v = placed_share(text)
        out.append(check(f"placed:{name}", graded(v, fail_under=fail, warn_under=warn), v,
                         f"fail under {fail:g}, warn under {warn:g}",
                         "the aligner's log has no final line" if v != v else ""))
    return out


def reads_signature(files: list[Path]) -> str:
    """What chip.sh records beside an alignment: the md5 of its read files' ``name size`` lines, in list order."""
    import hashlib
    text = "".join(f"{f} {f.stat().st_size}\n" for f in files)
    return hashlib.md5(text.encode()).hexdigest()


def check_inputs(work: Path, pools: list[str]) -> list[dict]:
    """Was each alignment made from the reads listed for it now? chip.sh writes ``all.bam.done`` last, holding the
    signature of the read files; a pool whose list changed since (a run dropped or added) or that has no record
    fails: its store was built from other reads than its run list says (4 Dec 2026: three stores 'rebuilt' without
    their contaminated runs were the old alignments)."""
    out = []
    for e in pools:
        sel = work / "fastq" / f"{e}.select.tsv"
        done = work / "aligned" / e / "all.bam.done"
        if not sel.exists() or not done.exists():
            out.append(check(f"inputs:{e}", "fail", None, "the alignment's record of its reads",
                             "no run list" if not sel.exists() else "no record: made before records, or not finished"))
            continue
        rows = [l.split("\t") for l in sel.read_text().splitlines()[1:] if l.strip()]
        files = [work / "fastq" / e / "files" / f"{r[1]}.gz" for r in rows if len(r) < 4 or r[3] != "2"]
        try:
            ok = reads_signature(files) == done.read_text().strip()
            note = "" if ok else "the run list changed since the alignment"
        except OSError as err:
            ok, note = False, f"a read file is missing ({err.filename})"
        out.append(check(f"inputs:{e}", "pass" if ok else "fail", len(files), "the alignment was made from the listed runs", note))
    return out


def own_reads_excuse(placed: list[dict], rows: list[dict], far_most: float = 0.05) -> list[dict]:
    """A pool that fails on its placed share only warns when every run of its mark was measured and its placed
    reads are the genome's own (``far`` at most ``far_most``): the pool's low share is then foreign DNA that does
    not place, which :func:`check_runs` already reports run by run."""
    out = []
    for c in placed:
        mark = c["check"].split(":", 1)[-1]
        mine = [r for r in rows if r.get("mark") == mark]
        if c["status"] == "fail" and c["value"] == c["value"] and mine and all(
                r.get("far") not in (None, "") and float(r["far"]) <= far_most for r in mine):
            c = dict(c, status="warn", note="foreign reads do not place: every run's placed reads are the genome's own")
        out.append(c)
    return out


def check_runs(rows: list[dict], fail: float = 0.80, warn: float = 0.90, far_most: float = 0.05) -> list[dict]:
    """The prescreen: each run's reads alone (rows: run, mark, placed[, far]). ``placed``: the share that places on
    the genome; ``far``: of the reads placed uniquely, the share with 3 or more mismatches.

    A run of which much does not place holds foreign DNA (another animal on the same sequencing lane). That alone
    does not spoil a track: what does not place never reaches it. It spoils it when foreign reads do land, on
    sequence conserved between the two species, and such reads carry mismatches. So a run under ``fail`` placed
    fails only when ``far`` is above ``far_most`` or was not measured; with few mismatches it warns, and the run
    stays (4 Dec 2026: marmoset ERR572280 places 67 %, its unplaced reads are 40 % mouse, and 0.7 % of its placed
    reads at gene starts have 3 or more mismatches, as in a clean library; it was also the best-enriched replicate).
    A run whose placed reads are ``far`` fails whatever its placed share."""
    out = []
    for r in rows:
        v = float(r["placed"])
        far = float(r["far"]) if r.get("far") not in (None, "") else None
        note = f"mark {r.get('mark', '?')}"
        if far is not None and far > far_most:
            st, note = "fail", note + f"; {far:.1%} of its placed reads have 3 or more mismatches: foreign reads land"
        elif v != v or v < fail:
            if far is None:
                st, note = "fail", note + "; mismatches of its placed reads not measured"
            else:
                st, note = "warn", note + f"; foreign reads do not place ({far:.1%} of placed reads have 3 or more mismatches)"
        else:
            st = "warn" if v < warn else "pass"
        out.append(check(f"run:{r['run']}", st, v, f"fail under {fail:g} unless its placed reads are the genome's own "
                                                    f"(3+ mismatches in at most {far_most:g}), warn under {warn:g}", note))
    return out


def check_source(source: list[dict], least: float = 0.99) -> list[dict]:
    return [check(f"source:{t['id']}", graded(float(t["pearson"]), fail_under=least), float(t["pearson"]),
                  f"fail under {least:g}") for t in source]


def check_scale(tracks: list[dict]) -> list[dict]:
    """The binning's fallback scale (log 2) means no calibration window was found: every ratio above 1 is stored as
    1 (an assembly with no 100 kb training window)."""
    return [check(f"scale:{t['id']}", "fail" if abs(float(t["log1p_scale"]) - math.log(2)) < 1e-6 else "pass",
                  float(t["log1p_scale"]), "fail at the fallback log 2") for t in tracks]


def check_control(records: dict[str, float], fail: float = 0.30, warn: float = 0.20) -> list[dict]:
    """A channel's Pearson with its own control's coverage: a ratio that mirrors its control is far from 0."""
    return [check(f"control:{i}", graded(abs(v), fail_over=fail, warn_over=warn), v,
                  f"fail beyond {fail:g}, warn beyond {warn:g} (absolute)") for i, v in sorted(records.items())]


def is_promoter(channel: str, promoter: list[str]) -> bool:
    return any(channel == p or channel == p + "multi" for p in promoter)


def check_gene_starts(ratios: dict[str, float], promoter: list[str], fail: float = 2.0, warn: float = 6.0) -> list[dict]:
    """Signal at annotated gene starts over the genome average. Every mark must clear ``fail``; a promoter mark
    under ``warn`` is a weak experiment (the strong H3K4me3 stores stand at 10 to 17, the weak at 3.5 to 5.5)."""
    out = []
    for i, v in sorted(ratios.items()):
        w = warn if is_promoter(i, promoter) else None
        out.append(check(f"gene_starts:{i}", graded(v, fail_under=fail, warn_under=w), v,
                         f"fail under {fail:g}" + (f", warn under {warn:g}" if w else "")))
    return out


def top_share(x: np.ndarray, top: float = 0.01) -> float:
    """The mean of the highest ``top`` share of cells over the mean of all cells: how far peaks stand above the
    background (NaN for a flat or empty track)."""
    x = np.asarray(x, dtype=np.float64)
    k = max(1, int(len(x) * top))
    mu = x.mean() if len(x) else 0.0
    return float(np.partition(x, -k)[-k:].mean() / mu) if mu > 0 else float("nan")


def check_signal_to_noise(values: dict[str, float], promoter: list[str], warn: float = 15.0) -> list[dict]:
    """Peaks over background per channel (:func:`top_share`). Only a warning, and only for promoter marks: the weak
    H3K4me3 stores read 8 to 12, the strong 27 to 45; other marks have no bar yet."""
    out = []
    for i, v in sorted(values.items()):
        w = warn if is_promoter(i, promoter) else None
        out.append(check(f"signal_to_noise:{i}", graded(v, warn_under=w) if v == v else "fail", v,
                         f"warn under {warn:g}" if w else "no bar for this mark"))
    return out


def read_samples(text: str) -> list[dict]:
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    head = [h.strip().lower() for h in lines[0].split("\t")]
    if "sample" not in head or "kind" not in head:
        raise ValueError("the sample sheet needs the columns sample and kind")
    return [dict(zip(head, (c.strip() for c in l.split("\t")))) for l in lines[1:]]


def check_samples(samples: list[dict] | None, declared: list[str]) -> list[dict]:
    """What the samples are. A condition (a cell line, a cancer line, an organoid, a named disease, a treatment) must
    be declared for the store, or the store fails; an unknown kind fails; no sheet at all warns."""
    if samples is None:
        return [check("samples", "warn", None, "a sample sheet", "no sheet: nobody recorded what the samples are")]
    said = {d.strip().lower() for d in declared}
    out = []
    for s in samples:
        kind = s.get("kind", "").lower()
        health = (s.get("health") or "").lower()
        treat = (s.get("treatment") or "").lower()
        found = []
        if kind not in KINDS:
            out.append(check(f"samples:{s['sample']}", "fail", kind, f"kind one of {', '.join(KINDS)}", "unknown kind"))
            continue
        if kind in CONDITION_KINDS:
            found.append(kind)
        if health not in ("", "healthy", "normal"):
            found.append(health)
        if treat not in ("", "none", "untreated"):
            found.append(treat)
        missing = [c for c in found if c not in said]
        note = "" if health or kind in CONDITION_KINDS else "health not recorded"
        status = "fail" if missing else ("warn" if note else "pass")
        out.append(check(f"samples:{s['sample']}", status, "; ".join([kind] + found[kind in CONDITION_KINDS:]) or kind,
                         "conditions declared with --declare",
                         ("undeclared: " + ", ".join(missing)) if missing else note))
    return out


def verdict(checks: list[dict]) -> str:
    return max((c["status"] for c in checks), key=ORDER.get, default="pass")


def store_checks(store: Path, work: Path | None, tag: str, samples: list[dict] | None, declared: list[str],
                 promoter: list[str], cells: int = 1 << 21) -> list[dict]:
    """Every check of one store, from its records, its work folder and its values."""
    j = json.loads((store / "binned.json").read_text())
    out: list[dict] = []
    if work is not None:
        logs = {p.parent.name[len(tag) + 1:] if tag and p.parent.name.startswith(tag + "_") else p.parent.name:
                p.read_text() for p in sorted((work / "aligned").glob(f"{tag}_*/bowtie2.log" if tag else "*/bowtie2.log"))}
        placed = check_placed(logs) if logs else [check("placed", "fail", None, "aligner logs", f"none under {work}/aligned")]
        out += check_inputs(work, sorted(p.parent.name for p in (work / "aligned").glob(f"{tag}_*/bowtie2.log" if tag else "*/bowtie2.log")))
        pre = work / f"prescreen-{tag}.tsv"
        if pre.exists():
            rows = [dict(zip(("run", "mark", "placed", "far"), l.split("\t"))) for l in pre.read_text().splitlines() if l.strip()]
            placed = own_reads_excuse(placed, rows)
            out += placed + check_runs(rows)
        else:
            out += placed
            out.append(check("runs", "warn", None, "a prescreen of each run", "not run: one bad library can hide in a pool"))
    else:
        out.append(check("placed", "warn", None, "the work folder", "not given: alignment was not looked at"))
    sc = store / "source-check.json"
    out += check_source(json.loads(sc.read_text())) if sc.exists() else [check("source", "fail", None, "source-check.json", "missing")]
    out += check_scale(j["tracks"])
    ctl = {p.name[len("control-check-"):-len(".json")]: json.loads(p.read_text())["channels"][0]["control_pearson"]
           for p in sorted(store.glob("control-check-*.json"))}
    lacking = [i for i in j["ids"] if i not in ctl]
    out += check_control(ctl)
    out += [check(f"control:{i}", "fail", None, "its control check", "not run") for i in lacking]
    gs = store / "gene-starts.json"
    if gs.exists():
        out += check_gene_starts({c["channel"]: c["ratio"] for c in json.loads(gs.read_text())["channels"]}, promoter)
    else:
        out.append(check("gene_starts", "fail", None, "gene-starts.json", "the gene-start check was not run"))
    m = np.memmap(store / "log1p.f16", dtype=np.float16, mode="r").reshape(-1, len(j["ids"]))[:cells]
    x = np.expm1(np.asarray(m, dtype=np.float32))
    out += check_signal_to_noise({i: top_share(x[:, k]) for k, i in enumerate(j["ids"])}, promoter)
    out += check_samples(samples, declared)
    rep_file = (work / f"run-starts-{tag}.tsv") if work is not None else None
    if rep_file is not None and rep_file.exists():
        gone = work / f"replicates-left-out-{tag}.tsv"
        out += check_replicates(read_run_starts(rep_file),
                                left_out=[l.split("\t")[0] for l in gone.read_text().splitlines()] if gone.exists() else ())
    else:
        out.append(check("replicates", "warn", None, "each run's gene-start enrichment (run-starts)", "not run"))
    out.append(check("mark_identity", "warn", None, "the mark against a related species", "not built"))
    return out


@app.command()
def screen(store: Path, out: Path, work: Path = typer.Option(None, help="the genome's work folder (aligner logs)"),
           tag: str = typer.Option("", help="the store's work name there (species_chip.sh's tag)"),
           samples: Path = typer.Option(None, help="the sample sheet (sample, kind[, health, treatment])"),
           declare: list[str] = typer.Option([], help="a condition this store is declared to hold (repeatable)"),
           promoter: list[str] = typer.Option(["H3K4me3"], help="channels that are promoter marks")) -> None:
    sheet = read_samples(samples.read_text()) if samples else None
    checks = store_checks(store, work, tag, sheet, declare, promoter)
    v = verdict(checks)
    rec = dict(store=str(store), verdict=v, counts={s: sum(c["status"] == s for c in checks) for s in ORDER},
               declared=declare, checks=checks)
    out.write_text(json.dumps(rec, indent=1))
    for c in checks:
        if c["status"] != "pass":
            val = "" if c["value"] is None else (f" {c['value']:.3f}" if isinstance(c["value"], float) else f" {c['value']}")
            typer.echo(f"{c['status'].upper():4s} {c['check']}{val} ({c['bar']}) {c['note']}".rstrip())
    typer.echo(f"{store.parent.name}/{store.name}: {v.upper()} ({rec['counts']['pass']} pass, {rec['counts']['warn']} "
               f"warn, {rec['counts']['fail']} fail)")
    if v == "fail":
        raise typer.Exit(2)


@app.command()
def runs(prescreen: Path, out: Path, least: float = 0.80, warn: float = 0.90) -> None:
    """The prescreen alone, before a store is built: exits 2 when a run's reads do not place on the genome."""
    rows = [dict(zip(("run", "mark", "placed", "far"), l.split("\t"))) for l in prescreen.read_text().splitlines() if l.strip()]
    checks = check_runs(rows, least, warn)
    out.write_text(json.dumps(dict(verdict=verdict(checks), checks=checks), indent=1))
    for c in checks:
        typer.echo(f"{c['status'].upper():4s} {c['check']} {c['value']:.3f} {c['note']}")
    if verdict(checks) == "fail":
        raise typer.Exit(2)


def start_enrichment_of_reads(read_cells: np.ndarray, starts: np.ndarray) -> float:
    """The share of a library's reads that fall in cells holding a gene start, over the share of such cells among
    all cells: 1 for reads spread evenly (an input control), several for a promoter or enhancer mark (NaN without
    reads or without gene starts)."""
    if len(read_cells) == 0 or not starts.any():
        return float("nan")
    return float(starts[read_cells].mean() / starts.mean())


def best_of_marks(rows: list[dict]) -> dict[str, float]:
    """The highest gene-start enrichment among the runs of each mark (inputs and runs without a value apart)."""
    best: dict[str, float] = {}
    for r in rows:
        if r["mark"] != "input" and r["enrichment"] == r["enrichment"]:
            best[r["mark"]] = max(best.get(r["mark"], 0.0), r["enrichment"])
    return best


def weak_replicates(rows: list[dict], least: float = 0.5) -> list[str]:
    """The runs to leave out of their mark's pool: those under ``least`` of the mark's best run. The best run of a
    mark always stays; an input, or a run without a value (the check fails it), is never named here."""
    best = best_of_marks(rows)
    return [r["run"] for r in rows if r["mark"] in best and r["enrichment"] == r["enrichment"]
            and r["enrichment"] < least * best[r["mark"]]]


def check_replicates(rows: list[dict], weakest: float = 0.5, left_out: tuple[str, ...] | list[str] = ()) -> list[dict]:
    """Do the libraries of one mark agree? Each run's gene-start enrichment (rows: run, mark, enrichment) against
    the best run of its mark: a run under ``weakest`` of the best warns (a weak or failed replicate drags the
    pooled track down); inputs are reported and not judged. A run in ``left_out`` is not in the pool (the driver's
    REPLICATE_LEAST): it is reported as passing, with a note. This is replicate agreement without a second
    alignment: it reads the prescreen's sampled reads."""
    best = best_of_marks(rows)
    out = []
    for r in rows:
        v = r["enrichment"]
        if r["mark"] == "input":
            out.append(check(f"replicate:{r['run']}", graded(v, warn_over=2.0), v, "an input stands near 1 (warn over 2)", "input"))
            continue
        ref = best.get(r["mark"], float("nan"))
        gone = r["run"] in left_out
        st = "pass" if gone else "fail" if v != v else ("warn" if ref > 0 and v < weakest * ref else "pass")
        out.append(check(f"replicate:{r['run']}", st, v, f"warn under {weakest:g} of its mark's best run ({ref:.1f})",
                         f"mark {r['mark']}" + ("; left out of the pool" if gone else "")))
    return out


def read_run_starts(path: Path) -> list[dict]:
    return [dict(run=a, mark=b, enrichment=float(e)) for a, b, _, _, e in
            (l.split("\t") for l in path.read_text().splitlines() if l.strip())]


@app.command(name="weak-replicates")
def weak_replicates_command(run_starts: Path, out: Path, least: float = 0.5) -> None:
    """Writes OUT: the runs of RUN_STARTS (the table of run-starts) under LEAST of their mark's best run, one per
    line as run and mark; the driver leaves them out of the pool, and the store's verdict reads OUT."""
    rows = read_run_starts(run_starts)
    weak = set(weak_replicates(rows, least))
    out.write_text("".join(f"{r['run']}\t{r['mark']}\n" for r in rows if r["run"] in weak))
    best = best_of_marks(rows)
    for r in rows:
        if r["run"] in weak:
            typer.echo(f"left out: {r['run']} ({r['mark']}, {r['enrichment']:.2f} against the best {best[r['mark']]:.2f})")


@app.command(name="run-starts")
def run_starts(work: Path, tag: str, labels: Path, out: Path, name: str = typer.Option(..., help="the prepared genome"),
               bin_: int = typer.Option(128, "--bin"),
               prescreen: Path = typer.Option(None, help="the prescreen table (default: WORK/prescreen-TAG.tsv)")) -> None:
    """Each run's gene-start enrichment from the prescreen's sampled reads (X/prescreen/TAG-RUN.pos.gz): writes
    OUT (run, mark, placed, reads, enrichment) and prints the replicate check."""
    import gzip

    import polars as pl

    from kron_core.paths import interim_dir
    from kron_dna import xheads as XH
    contigs = pl.read_parquet(interim_dir("genome", name) / "contigs.parquet").sort("offset")
    lab = XH.open_store(labels)
    ids = list(lab.ids)
    n = lab.dense.shape[0] // bin_ * bin_
    starts = np.zeros(n // bin_, dtype=bool)
    step = 1 << 26                                             # the labels in pieces: a genome's worth at once is tens of GB
    for a in range(0, n, step):
        b = min(n, a + step)
        w = lab.window(a, b - a, b - a)[:, [ids.index("tss_plus"), ids.index("tss_minus")]]
        starts[a // bin_:b // bin_] = (w.sum(1) > 0).reshape(-1, bin_).any(1)
    by: dict[str, list] = {}
    for r in contigs.iter_rows(named=True):
        by.setdefault(r["chrom"], []).append((int(r["start"]), int(r["end"]), int(r["offset"])))
    rows = []
    for line in (prescreen or work / f"prescreen-{tag}.tsv").read_text().splitlines():
        run, mark, placed = line.split("\t")[:3]
        cells = []
        with gzip.open(work / "prescreen" / f"{tag}-{run}.pos.gz", "rt") as f:
            for l in f:
                c, p = l.split("\t")[:2]
                p = int(p) - 1
                for s_, e_, off in by.get(c, ()):
                    if s_ <= p < e_:
                        cell = (off + p - s_) // bin_
                        if cell < len(starts):
                            cells.append(cell)
                        break
        e = start_enrichment_of_reads(np.asarray(cells, dtype=np.int64), starts)
        rows.append(dict(run=run, mark=mark, placed=float(placed), reads=len(cells), enrichment=e))
    out.write_text("".join(f"{r['run']}\t{r['mark']}\t{r['placed']:.4f}\t{r['reads']}\t{r['enrichment']:.3f}\n" for r in rows))
    for c in check_replicates(rows):
        typer.echo(f"{c['status'].upper():4s} {c['check']} {c['value']:.2f} {c['note']} ({c['bar']})")


@app.command()
def table(verdicts: list[Path]) -> None:
    """One line per store from its verdict files: the verdict and every check that is not a pass."""
    for p in verdicts:
        r = json.loads(p.read_text())
        bad = [f"{c['check']} {c['status']}" for c in r["checks"] if c["status"] != "pass"
               and c["check"] not in ("replicates", "mark_identity")]
        typer.echo(f"{Path(r['store']).parent.name}\t{r['verdict']}\t{'; '.join(bad)}")


if __name__ == "__main__":
    app()
