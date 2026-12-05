"""Several label stores of one genome joined into one, so that one head predicts all their channels (gene structure,
splice sites and reading frame as one per-base gene head: ``genome-train --xhead genes:OUT_DIR``).

    uv run python scripts/kron_dna/merge_label_stores.py OUT_DIR STORE [STORE ...]

The stores are read as the training code reads them (``xheads.open_store``: ``labels.json`` or ``splice.json``), must
be binary label stores of the same genome and length, and must not share a channel name. ``OUT_DIR/labels.uN`` (N =
8, 16 or 32, the smallest that holds every channel) has bit k = channel k, the channels in the order the stores
were given and, within a store, in its own order; ``labels.json`` carries each channel's counts as its store
recorded them (so the head's class weights are the ones each store alone would give), the stores' paths and record
checksums, and the definitions joined.
"""
from __future__ import annotations

import hashlib
import json
import os
import socket
from pathlib import Path

import numpy as np
import typer

from kron_dna import xheads as X


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main(out: Path, stores: list[Path], step: int = typer.Option(1 << 26, help="bases per pass")) -> None:
    if len(stores) < 2:
        raise typer.BadParameter("give at least two stores")
    parts = [X.open_store(p) for p in stores]
    recs = []
    for p, st in zip(stores, parts):
        if getattr(st, "kind", "") != "binary" or not hasattr(st, "labels"):
            raise typer.BadParameter(f"{p} is not a binary label store")
        stem = "labels" if (p / "labels.json").exists() else "splice"
        recs.append(json.loads((p / f"{stem}.json").read_text()))
    if len({st.genome for st in parts}) != 1 or len({len(st.labels) for st in parts}) != 1:
        raise typer.BadParameter("the stores are of different genomes or lengths: "
                                 + ", ".join(f"{st.genome} {len(st.labels):,}" for st in parts))
    ids = [i for st in parts for i in st.ids]
    if len(set(ids)) != len(ids):
        raise typer.BadParameter(f"channel names repeat across the stores: {sorted({i for i in ids if ids.count(i) > 1})}")
    if len(ids) > 32:
        raise typer.BadParameter(f"{len(ids)} channels do not fit 32 bits")
    dtype = np.dtype(np.uint8 if len(ids) <= 8 else np.uint16 if len(ids) <= 16 else np.uint32)
    total = len(parts[0].labels)
    out.mkdir(parents=True, exist_ok=True)
    name = f"labels.u{8 * dtype.itemsize}"
    part = out / f"{name}.part.{socket.gethostname()}.{os.getpid()}"
    with open(part, "wb") as f:
        for a in range(0, total, step):
            acc = np.zeros(min(step, total - a), dtype=dtype)
            shift = 0
            for st in parts:
                acc |= np.asarray(st.labels[a:a + step]).astype(dtype) << dtype.type(shift)
                shift += len(st.ids)
            acc.tofile(f)
    os.replace(part, out / name)
    check = {i: rec["check"][i] for st, rec in zip(parts, recs) for i in st.ids}
    train = {int(rec["train_bases"]) for rec in recs if rec.get("train_bases")}
    meta = dict(
        genome=parts[0].genome, total_bases=total, dtype=dtype.name, bits={i: k for k, i in enumerate(ids)},
        definition=" | ".join(f"[{', '.join(st.ids[:2])}, ...] {rec.get('definition', '')}" for st, rec in zip(parts, recs)),
        other_strand="reverse the window and exchange each _plus channel with its _minus partner",
        merged_from=[dict(path=str(p), channels=len(st.ids), record_sha256=st.identity.get("record_sha256"),
                          labels_sha256=st.identity.get("labels_sha256")) for p, st in zip(stores, parts)],
        check=check, **({"train_bases": train.pop()} if len(train) == 1 else {}),
        labels_sha256=sha256(out / name))
    (out / "labels.json").write_text(json.dumps(meta, indent=1))
    typer.echo(f"{len(ids)} channels of {len(parts)} stores, {total:,} bases -> {out / name}")


if __name__ == "__main__":
    typer.run(main)
