"""A copy of a pre-binned track store in which named channels supervise nothing.

    uv run python scripts/kron_dna/mask_channels.py OLD_STORE NEW_STORE CHANNELS.txt --reason TEXT

The new store's cells are hard links to the old store's (no bytes are copied); only the record is written anew. In
it every placed stretch of the genome's layout is listed under ``unobserved_contigs`` of each named channel, so
``BinnedTrackStore.covered`` is false for it in every window and a head's channel mask leaves it out of the loss
and of the held-out score. Channel ids, their order, scales and non-zero means are the old store's, so a head
trained on the old store goes on with ``--xhead-rebuilt``.

Written on 21 Dec 2026 for the 121 channels of the human ``dnase-rest`` stores that are ENCODE imputations
(a model's predictions) and not experiments.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import typer

RECORDS = ("binned.json",)


def masked_record(record: dict, channels: list[str], layout: list[str], reason: str, old_name: str) -> dict:
    """``record`` with every channel of ``channels`` unobserved over the whole ``layout`` (names
    ``chrom:start-end``); what a channel had listed before is kept under ``unobserved_contigs_before``."""
    ids = list(record["ids"])
    unknown = sorted(set(channels) - set(ids))
    if unknown:
        raise ValueError(f"channels the store does not have: {unknown[:5]}")
    if len(set(channels)) != len(channels):
        raise ValueError("a channel is named twice")
    if not record.get("tracks") or len(record["tracks"]) != len(ids):
        raise ValueError("the record has no track entry per channel")
    take = set(channels)
    tracks = []
    for i, t in zip(ids, record["tracks"]):
        if i in take:
            t = dict(t, unobserved_contigs=list(layout), unobserved_contigs_before=list(t.get("unobserved_contigs") or []),
                     masked=reason)
        tracks.append(t)
    return dict(record, tracks=tracks, masked_from=old_name, masked_channels=len(channels), masked_reason=reason)


def link_tree(old: Path, new: Path, skip: tuple[str, ...]) -> int:
    """Every file of ``old`` hard-linked at the same place under ``new``, but those named in ``skip`` at its top."""
    n = 0
    for folder, _, names in os.walk(old):
        rel = Path(folder).relative_to(old)
        (new / rel).mkdir(parents=True, exist_ok=True)
        for name in names:
            if rel == Path(".") and name in skip:
                continue
            os.link(Path(folder) / name, new / rel / name)
            n += 1
    return n


def main(old: Path, new: Path, channels: Path,
         reason: str = typer.Option(..., help="why these channels supervise nothing, written into the record"),
         layout: Path = typer.Option(None, help="the genome's contigs.parquet; default: the prepared genome's")) -> None:
    import polars as pl

    record = json.loads((old / "binned.json").read_text())
    if new.exists():
        raise typer.BadParameter(f"{new} exists; a store is never written over")
    if layout is None:
        from kron_core.paths import interim_dir
        layout = interim_dir("genome", str(record["genome"])) / "contigs.parquet"
    names = [f"{r['chrom']}:{r['start']}-{r['end']}" for r in pl.read_parquet(layout).sort("offset").iter_rows(named=True)]
    ids = [line.strip() for line in channels.read_text().splitlines() if line.strip()]
    out = masked_record(record, ids, names, reason, old.name)
    linked = link_tree(old, new, RECORDS)
    (new / "binned.json").write_text(json.dumps(out, indent=1))
    typer.echo(f"{new}: {len(ids)} of {len(record['ids'])} channels unobserved over {len(names)} stretches; "
               f"{linked} files linked from {old.name}")


if __name__ == "__main__":
    typer.run(main)
