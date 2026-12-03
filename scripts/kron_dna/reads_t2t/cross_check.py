"""Do realigned tracks agree with tracks someone else aligned? The check that found the ChIP control artefact
(1 Dec), as a step of the pipeline.

    uv run python scripts/kron_dna/reads_t2t/cross_check.py marks STORE REFERENCE_STORE OUT.json --same CTCF \
        [--other H3K4me3 --other H3K9me3] [--cells 4000000] [--least 0.2]
    uv run python scripts/kron_dna/reads_t2t/cross_check.py pair STORE OTHER_STORE OUT.json [--cells 4000000]

Both read binned stores on one genome and grid (``binned.json`` + ``log1p.f16``) at the same random cells.

``marks``: each channel of STORE against the channels of REFERENCE_STORE by their ``target`` (a ChIP mark; an
independent alignment, e.g. the T2T consortium's ``chip-t2t-v1-bin128``): the median Pearson with the reference
channels of the mark ``--same``, and of each ``--other`` mark. A channel passes when its ``--same`` value is at least
``--least`` and above every ``--other`` value; the command exits 2 when a channel fails, so a pipeline stops.
For an assay with no mark of its own (DNase, ATAC, CAGE) name the mark it should follow (H3K4me3) as ``--same`` and
an unrelated one (H3K9me3) as ``--other``.

``pair``: channel by channel (same position in both stores), the Pearson between STORE and OTHER_STORE: two versions
of one store, or two assays of one cell line (DNase against ATAC). No gate: the number is the result.

``control``: each channel of a ChIP STORE against the coverage of its own control library (a bigWig of the control's
reads) on one chromosome:

    uv run --with pyBigWig python scripts/kron_dna/reads_t2t/cross_check.py control STORE CONTROL.bigWig OUT.json \
        [--chrom chr1] [--channel ID] [--most 0.3] [--contigs CONTIGS.parquet]

(the layout is the prepared genome's ``contigs.parquet``, found by the store's genome name unless given).

A signal-over-control track that mirrors its control's noise correlates negatively with it (the 1 Dec artefact:
-0.15 to -0.58 with a plain ratio, -0.19 to +0.19 with the smoothed background). With ``--most`` the command exits 2
when a channel's absolute Pearson is above it; without, the number is the result.

``genes``: is a store higher at the genome's own annotated gene starts?

    uv run python scripts/kron_dna/reads_t2t/cross_check.py genes STORE GENE_LABELS OUT.json [--bases 268435456] \
        [--least 2]

Per channel, the mean signal of the cells that hold a transcription start (the label store's ``tss_plus`` and
``tss_minus``) over the mean of all cells, on the first ``--bases`` of the layout. A promoter mark (H3K4me3) or an
open-chromatin assay should stand several times above 1 (sei whale liver, Villar 2015: H3K4me3 11, H3K27ac 5); a
track aligned to the wrong genome or with shifted coordinates stands at 1. The check for a species nobody else has
aligned, where ``marks`` and ``lift_check`` have no reference. With ``--least`` the command exits 2 under it; with
``--above A>B`` also unless channel A stands higher than channel B (H3K4me3 above H3K27ac in every species measured:
without it two marks swapped in a run list pass every other check).

None of these replaces looking at the tracks; they catch a track that follows something other than its own biology.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(add_completion=False)


def open_store(path: Path) -> tuple[dict, np.memmap]:
    j = json.loads((path / "binned.json").read_text())
    return j, np.memmap(path / "log1p.f16", dtype=np.float16, mode="r").reshape(-1, len(j["ids"]))


def sample(n_cells: int, cells: int, seed: int = 1) -> np.ndarray:
    """Sorted random cells (all of them when the store has no more than asked)."""
    if cells >= n_cells:
        return np.arange(n_cells)
    return np.sort(np.random.default_rng(seed).choice(n_cells, cells, replace=False))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson of two vectors; nan when either is constant."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else float("nan")


def by_mark(x: np.ndarray, ref: np.ndarray, targets: list[str], mark: str) -> tuple[float, int]:
    """(median Pearson of ``x`` with the reference channels whose target is ``mark``, how many there are)."""
    r = [pearson(x, ref[:, k]) for k, t in enumerate(targets) if t == mark]
    r = [v for v in r if v == v]
    return (float(np.median(r)) if r else float("nan")), len(r)


def verdict(same: float, others: dict[str, float], least: float) -> bool:
    """A channel passes when it follows its own mark (``same`` >= ``least``) more than any other given."""
    return bool(same == same and same >= least and all(not (v == v) or same > v for v in others.values()))


@app.command()
def marks(store: Path, reference: Path, out: Path, same: str = typer.Option(...), other: list[str] = typer.Option([]),
          cells: int = 4_000_000, least: float = 0.2) -> None:
    js, ms = open_store(store)
    jr, mr = open_store(reference)
    if (js["genome"], js["bin"], ms.shape[0]) != (jr["genome"], jr["bin"], mr.shape[0]):
        raise typer.BadParameter("the two stores are not on the same genome and grid")
    idx = sample(ms.shape[0], cells)
    ref = np.asarray(mr[idx], dtype=np.float32)
    targets = [t.get("target") or t.get("assay") for t in jr["tracks"]]
    rows, bad = [], 0
    for k, cid in enumerate(js["ids"]):
        x = np.asarray(ms[idx, k], dtype=np.float32)
        s, n = by_mark(x, ref, targets, same)
        o = {m: by_mark(x, ref, targets, m)[0] for m in other}
        ok = verdict(s, o, least)
        bad += not ok
        rows.append(dict(channel=cid, same=same, same_pearson=s, reference_channels=n, others=o, passes=ok))
        typer.echo(f"{cid}: {same} {s:.3f} ({n} reference channels)" + "".join(f", {m} {v:.3f}" for m, v in o.items())
                   + ("" if ok else "  FAILS"))
    out.write_text(json.dumps(dict(store=store.name, reference=reference.name, cells=int(len(idx)), least=least,
                                   channels=rows), indent=1))
    if bad:
        typer.echo(f"{bad} of {len(rows)} channels do not follow {same}", err=True)
        raise typer.Exit(2)


@app.command()
def pair(store: Path, other: Path, out: Path, cells: int = 4_000_000) -> None:
    ja, ma = open_store(store)
    jb, mb = open_store(other)
    if (ja["genome"], ja["bin"], ma.shape) != (jb["genome"], jb["bin"], mb.shape):
        raise typer.BadParameter("the two stores are not on the same genome, grid and number of channels")
    idx = sample(ma.shape[0], cells)
    rows = []
    for k, (a, b) in enumerate(zip(ja["ids"], jb["ids"])):
        r = pearson(np.asarray(ma[idx, k], dtype=np.float32), np.asarray(mb[idx, k], dtype=np.float32))
        rows.append(dict(channel=a, other_channel=b, pearson=r))
        typer.echo(f"{a} | {b}: {r:.3f}")
    out.write_text(json.dumps(dict(store=store.name, other=other.name, cells=int(len(idx)), channels=rows), indent=1))


def chrom_cells(contigs, chrom: str, bin_: int) -> list[tuple[int, int, int]]:
    """The whole cells of a chromosome's layout pieces: ``[(first store cell, cells, chromosome position of the first
    cell's first base)]``, one per piece that holds at least one whole cell. A chromosome is one piece from position
    0 in a gapless assembly and many in one with gaps; a cell that straddles two pieces is left out."""
    c = contigs.filter(contigs["chrom"] == chrom).sort("start")
    if c.is_empty():
        raise typer.BadParameter(f"{chrom} is not in the layout")
    out = []
    for r in c.iter_rows(named=True):
        first = -(-int(r["offset"]) // bin_)                               # the first cell that starts inside
        n = (int(r["offset"]) + int(r["end"]) - int(r["start"])) // bin_ - first
        if n > 0:
            out.append((first, n, int(r["start"]) + first * bin_ - int(r["offset"])))
    if not out:
        raise typer.BadParameter(f"{chrom} holds no whole cell of {bin_} bases")
    return out


def coverage_cells(values: np.ndarray, bin_: int) -> np.ndarray:
    """log1p of the mean coverage per cell; bases without a value count as 0."""
    n = len(values) // bin_
    return np.log1p(np.nan_to_num(values[:n * bin_].astype(np.float32)).reshape(n, bin_).mean(1))


@app.command()
def control(store: Path, coverage: Path, out: Path, chrom: str = "chr1",
            contigs: Path = typer.Option(None, help="the genome's layout (default: by the store's genome name)"),
            channel: str = typer.Option("", help="only the channel with exactly this id (default: every channel)"),
            most: float = typer.Option(None, help="exit 2 when a channel's absolute Pearson is above this")) -> None:
    import polars as pl
    import pyBigWig
    j, m = open_store(store)
    if contigs is None:
        from kron_core.paths import interim_dir
        contigs = interim_dir("genome", j["genome"]) / "contigs.parquet"
    b_ = int(j["bin"])
    pieces = chrom_cells(pl.read_parquet(contigs), chrom, b_)
    bw = pyBigWig.open(str(coverage))
    if chrom not in bw.chroms():
        raise typer.BadParameter(f"{coverage.name} has no {chrom}")
    size = bw.chroms()[chrom]
    cells, ctl = [], []
    for first, n_, pos in pieces:
        n_ = min(n_, (size - pos) // b_)
        if n_ <= 0:
            continue
        ctl.append(coverage_cells(np.asarray(bw.values(chrom, pos, pos + n_ * b_, numpy=True)), b_))
        cells.append(np.arange(first, first + n_))
    bw.close()
    cells, ctl = np.concatenate(cells), np.concatenate(ctl)
    n = len(cells)
    rows, bad = [], 0
    for k, i in enumerate(j["ids"]):
        if channel and i != channel:
            continue
        r = pearson(np.asarray(m[cells, k], dtype=np.float32), ctl)
        ok = most is None or (r == r and abs(r) <= most)
        bad += not ok
        rows.append(dict(channel=i, control_pearson=r, passes=bool(ok)))
        typer.echo(f"{i}: {r:.3f} with its control on {chrom}" + ("" if ok else "  FAILS"))
    if not rows:
        raise typer.BadParameter(f"the store has no channel {channel!r}")
    out.write_text(json.dumps(dict(store=store.name, control=coverage.name, chrom=chrom, cells=n, most=most,
                                   channels=rows), indent=1))
    if bad:
        typer.echo(f"{bad} of {len(rows)} channels follow their control", err=True)
        raise typer.Exit(2)


def start_enrichment(signal: np.ndarray, starts: np.ndarray) -> tuple[float, int]:
    """(mean of ``signal`` over the cells where ``starts`` is set, divided by its mean over all cells; cells set)."""
    n = int(starts.sum())
    base = float(signal.mean())
    return (float(signal[starts].mean()) / base if n and base > 0 else float("nan")), n


@app.command()
def genes(store: Path, labels: Path, out: Path, bases: int = 1 << 28,
          least: float = typer.Option(None, help="exit 2 when a channel's ratio is under this"),
          above: list[str] = typer.Option([], help="A>B: exit 2 unless channel A stands higher at gene starts than "
                                                   "channel B (a promoter mark above an enhancer mark: "
                                                   "H3K4me3>H3K27ac; it catches two marks swapped in the run list)")
          ) -> None:
    from kron_dna import xheads as XH
    j, m = open_store(store)
    lab = XH.open_store(labels)
    b_ = int(j["bin"])
    n = min(bases, lab.dense.shape[0], m.shape[0] * b_) // b_ * b_
    ids = list(lab.ids)
    w = lab.window(0, n, n)[:, [ids.index("tss_plus"), ids.index("tss_minus")]]
    starts = (w.sum(1) > 0).reshape(-1, b_).any(1)
    x = np.expm1(np.asarray(m[: n // b_], dtype=np.float32))
    rows, bad = [], 0
    for k, i in enumerate(j["ids"]):
        r, cells = start_enrichment(x[:, k], starts)
        ok = least is None or (r == r and r >= least)
        bad += not ok
        rows.append(dict(channel=i, ratio=r, passes=bool(ok)))
        typer.echo(f"{i}: {r:.1f} times the average at {cells:,} cells with a gene start" + ("" if ok else "  FAILS"))
    ratio = {r_["channel"]: r_["ratio"] for r_ in rows}
    order = []
    for item in above:
        hi, _, lo = item.partition(">")
        if hi not in ratio or lo not in ratio:
            raise typer.BadParameter(f"--above {item}: the store's channels are {sorted(ratio)}")
        ok = ratio[hi] > ratio[lo]
        bad += not ok
        order.append(dict(higher=hi, lower=lo, holds=bool(ok)))
        if not ok:
            typer.echo(f"{hi} ({ratio[hi]:.1f}) is not above {lo} ({ratio[lo]:.1f}) at gene starts  FAILS")
    out.write_text(json.dumps(dict(store=store.name, labels=labels.name, bases=int(n), least=least, channels=rows,
                                   order=order), indent=1))
    if bad:
        typer.echo(f"{bad} gene-start checks failed", err=True)
        raise typer.Exit(2)


if __name__ == "__main__":
    app()
