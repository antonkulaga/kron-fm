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

Neither replaces looking at the tracks; they catch a track that follows something other than its own biology.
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


if __name__ == "__main__":
    app()
