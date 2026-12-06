"""One manifest of the stores a run reads: per store its kind, genome, channels and the checksums its own record
carries, so a run's inputs can be frozen before its first step and compared afterwards.

    uv run python scripts/kron_dna/store_manifest.py OUT.tsv STORE [STORE ...] [--list FILE] [--root DIR]

Stores are given as arguments and/or one per line in ``--list`` (``#`` comments and empty lines skipped). Each is
opened as training opens it (``xheads.open_store``); nothing is recomputed: the checksums are those the store's
record states (its data file's, where the builder recorded one) plus the SHA-256 of the record itself, which
changes whenever anything in the store's description changes. Paths are written relative to ``--root`` when they
lie under it, so the manifest carries no machine's folders. A path that is no store (a split file, a folder of
them) is listed by its files' names and sizes and the JSON records beside them. ``OUT.tsv.sha256`` gets the manifest's own checksum:
the one line to put in a run record.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import typer

from kron_dna import xheads as X

COLUMNS = ["store", "kind", "genome", "channels", "record_sha256", "data_sha256"]


def is_store(path: Path) -> bool:
    return path.is_dir() and any((path / n).exists() for n in ("binned.json", "dense.json", "methyl.json",
                                                              "splice.json", "labels.json"))


def plain_row(path: Path, root: Path | None) -> dict:
    """A path that is no store (a split file, a folder of them): its files' names and sizes and the contents of the
    JSON records beside them, not the contents of the data files (a split is as long as its genome)."""
    folder = path if path.is_dir() else path.parent
    files = sorted(folder.iterdir()) if path.is_dir() else [path] + sorted(folder.glob("*.json"))
    if not path.exists() or not files:
        raise typer.BadParameter(f"{path}: nothing there")
    h = hashlib.sha256()
    for f in sorted(set(files)):
        if f.is_file():
            h.update(f"{f.name}\t{f.stat().st_size}\n".encode())
            if f.suffix == ".json":
                h.update(f.read_bytes())
    shown = path.resolve()
    if root is not None and root.resolve() in shown.parents:
        shown = shown.relative_to(root.resolve())
    return dict(store=str(shown), kind="files (names and sizes)", genome="", channels=0, record_sha256=h.hexdigest(),
                data_sha256="")


def row(path: Path, root: Path | None) -> dict:
    if not is_store(path):
        return plain_row(path, root)
    st = X.open_store(path)
    ident = getattr(st, "identity", {}) or {}
    data = next((v for k, v in sorted(ident.items()) if k.endswith("_sha256") and k != "record_sha256" and v), "")
    rec = ident.get("record_sha256") or hashlib.sha256(b"".join(
        p.read_bytes() for p in sorted(path.glob("*.json")))).hexdigest()
    shown = path.resolve()
    if root is not None and root.resolve() in shown.parents:
        shown = shown.relative_to(root.resolve())
    return dict(store=str(shown), kind=getattr(st, "kind", type(st).__name__), genome=str(getattr(st, "genome", "")),
                channels=len(st.ids), record_sha256=rec, data_sha256=data)


def main(out: Path, stores: list[Path] = typer.Argument(None),
         list_file: Path = typer.Option(None, "--list", help="more stores, one path per line"),
         root: Path = typer.Option(None, help="write paths relative to this folder")) -> None:
    paths = list(stores or [])
    if list_file is not None:
        paths += [Path(l.strip()) for l in list_file.read_text().splitlines() if l.strip() and not l.startswith("#")]
    if not paths:
        raise typer.BadParameter("no store given")
    if len({p.resolve() for p in paths}) != len(paths):
        raise typer.BadParameter("a store is listed twice")
    rows = sorted((row(p, root) for p in paths), key=lambda r: r["store"])
    text = "\t".join(COLUMNS) + "\n" + "".join("\t".join(str(r[c]) for c in COLUMNS) + "\n" for r in rows)
    out.write_text(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    out.with_name(out.name + ".sha256").write_text(digest + "\n")
    typer.echo(f"{len(rows)} stores -> {out}; manifest sha256 {digest}")


if __name__ == "__main__":
    typer.run(main)
