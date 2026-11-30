"""Track stores to and from a Hugging Face dataset repository.

    uv run --with huggingface_hub python scripts/kron_dna/hf_tracks.py push REPO TRACKS_ROOT GENOME STORE [STORE...] [--public]
    uv run --with huggingface_hub python scripts/kron_dna/hf_tracks.py pull REPO GENOME/STORE OUT_DIR
    uv run --with huggingface_hub python scripts/kron_dna/hf_tracks.py verify REPO TRACKS_ROOT

A store's tables (``target.f16`` and ``log1p.f16``; ``fraction.f16`` and ``reads.f16`` for methylation), each
``[cells, tracks]`` float16, can be over 100 GB, more than one file may be in a repository. ``push`` sends each as
parts of ``PART`` cells in row order (``<genome>/<store>/<table>/part-0000.f16`` ...), read straight from the table,
so no copy is written; ``parts.json`` lists the parts with their cell ranges and byte sizes, and the store's record
(``binned.json`` or ``methyl.json``) goes beside it, with the store's side files when it has them (``multi_mask.u8``
and ``multi_mask.json``, ``share.json``). The per-track caches (``cells/``) are left out. A store whose
``parts.json`` is in the repository already is skipped. The repository is private unless ``--public``.

``pull`` fetches one store and writes the tables back whole, checked against the sizes ``parts.json`` states: the
folder it leaves is the store as ``xheads.open_store`` reads it. ``verify`` compares every store in the repository
with the one on disk (each part present with its stated size, the parts of a table adding up to the table).
The login is the one ``huggingface_hub`` finds on the machine; nothing of it is printed.
"""
from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import typer

PART = 1_000_000
app = typer.Typer(add_completion=False)


class Slice(io.RawIOBase):
    """Bytes ``[lo, hi)`` of a file as a seekable binary file."""

    def __init__(self, path: Path, lo: int, hi: int) -> None:
        self.f, self.lo, self.hi, self.at = open(path, "rb"), lo, hi, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, pos: int, whence: int = 0) -> int:
        size = self.hi - self.lo
        self.at = max(0, min({0: pos, 1: self.at + pos, 2: size + pos}[whence], size))
        return self.at

    def readinto(self, b) -> int:
        n = min(len(b), self.hi - self.lo - self.at)
        if n <= 0:
            return 0
        self.f.seek(self.lo + self.at)
        got = self.f.readinto(memoryview(b)[:n])
        self.at += got
        return got

    def close(self) -> None:
        self.f.close()
        super().close()


def tables_of(record: Path) -> list[str]:
    return ["target", "log1p"] if record.name == "binned.json" else ["fraction", "reads"]


def plan_parts(table: str, cells: int, tracks: int, part: int = PART) -> list[dict]:
    """The parts of one ``[cells, tracks]`` float16 table: file name, first cell, cells, bytes."""
    return [dict(file=f"{table}/part-{k:04d}.f16", first_cell=a, cells=min(a + part, cells) - a,
                 bytes=(min(a + part, cells) - a) * tracks * 2)
            for k, a in enumerate(range(0, cells, part))]


def assemble(parts: dict, src: Path, out: Path) -> None:
    """The tables of ``parts`` (a ``parts.json``) written whole into ``out`` from their part files under ``src``;
    a part that is missing or not of its stated size is an error, and no table is left half written."""
    for table, ps in parts["tables"].items():
        tmp = out / f"{table}.f16.part"
        with open(tmp, "wb") as f:
            for p in ps:
                path = src / p["file"]
                if not path.exists() or path.stat().st_size != p["bytes"]:
                    raise ValueError(f"{p['file']}: missing, or not the {p['bytes']} bytes parts.json states")
                with open(path, "rb") as g:
                    shutil.copyfileobj(g, f, 1 << 24)
        if tmp.stat().st_size != parts["cells"] * parts["tracks"] * 2:
            raise ValueError(f"{table}: the parts do not add up to {parts['cells']} cells x {parts['tracks']} tracks")
        tmp.rename(out / f"{table}.f16")


SIDE = ("multi_mask.u8", "multi_mask.json", "share.json")


def side_files(src: Path) -> list[Path]:
    """What a store holds beside its record and tables and a reader needs: the mask of cells where a track's
    unique and multi versions disagree (with its description), and how its channels are shared on a head."""
    return [src / n for n in SIDE if (src / n).exists()]


BINARY = ("*.f16", "*.u8")


def binary_rules(text: str) -> str:
    """``.gitattributes`` with a large-file rule for every pattern of ``BINARY`` it lacks. Without the rule the
    hub decides per file from a sample, takes a small part that is mostly one value for text, and then refuses the
    commit as holding a binary file."""
    lines = text.splitlines()
    known = {ln.split()[0] for ln in lines if ln.split()}
    return "\n".join(lines + [f"{b} filter=lfs diff=lfs merge=lfs -text" for b in BINARY if b not in known]) + "\n"


def mark_binary(api, repo: str) -> None:
    from huggingface_hub import CommitOperationAdd, hf_hub_download

    try:
        old = Path(hf_hub_download(repo, ".gitattributes", repo_type="dataset")).read_text()
    except Exception:
        old = ""
    new = binary_rules(old)
    if new != old:
        api.create_commit(repo, repo_type="dataset", commit_message="tables and masks are large files",
                          operations=[CommitOperationAdd(".gitattributes", new.encode())])


@app.command()
def push(repo: str, root: Path, genome: str, stores: list[str], public: bool = False) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=not public, exist_ok=True)
    have = set(api.list_repo_files(repo, repo_type="dataset"))
    mark_binary(api, repo)
    for s in stores:
        src, dst = root / genome / s, f"{genome}/{s}"
        if f"{dst}/parts.json" in have:
            typer.echo(f"{dst}: already there")
            continue
        record = next(p for p in (src / "binned.json", src / "methyl.json") if p.exists())
        meta = json.loads(record.read_text())
        cells, t = int(meta["cells"]), len(meta["ids"])
        parts = {}
        for table in tables_of(record):
            path = src / f"{table}.f16"
            if path.stat().st_size != cells * t * 2:
                raise ValueError(f"{path}: not {cells} cells x {t} tracks")
            parts[table] = plan_parts(table, cells, t)
            ops = [CommitOperationAdd(f"{dst}/{p['file']}", io.BufferedReader(
                Slice(path, p["first_cell"] * t * 2, (p["first_cell"] + p["cells"]) * t * 2), 1 << 20)) for p in parts[table]]
            for a in range(0, len(ops), 8):                       # a few parts per commit: a failure costs little
                api.create_commit(repo, operations=ops[a:a + 8], repo_type="dataset",
                                  commit_message=f"{dst}: {table} parts {a} to {min(a + 8, len(ops)) - 1}")
            typer.echo(f"{dst}: {table} sent in {len(ops)} parts")
        listing = dict(layout="each table is [cells, tracks] float16, little-endian, rows in cell order; its parts "
                              "concatenated in order are the table", cells=cells, tracks=t, part_cells=PART, tables=parts,
                       side=[p.name for p in side_files(src)])
        api.create_commit(repo, repo_type="dataset", commit_message=f"{dst}: record and parts list", operations=[
            CommitOperationAdd(f"{dst}/{record.name}", str(record)),
            *[CommitOperationAdd(f"{dst}/{p.name}", str(p)) for p in side_files(src)],
            CommitOperationAdd(f"{dst}/parts.json", json.dumps(listing, indent=1).encode())])
        typer.echo(f"{dst}: done")
    typer.echo(f"private: {api.dataset_info(repo).private}")


@app.command()
def pull(repo: str, store: str, out: Path) -> None:
    from huggingface_hub import snapshot_download

    got = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{store}/*"])) / store
    out.mkdir(parents=True, exist_ok=True)
    for record in ("binned.json", "methyl.json") + SIDE:
        if (got / record).exists():
            shutil.copyfile(got / record, out / record)
    assemble(json.loads((got / "parts.json").read_text()), got, out)
    typer.echo(f"{store} -> {out}")


@app.command()
def verify(repo: str, root: Path) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(repo, files_metadata=True)
    size = {s.rfilename: s.size for s in info.siblings}
    typer.echo(f"private: {info.private} | files: {len(size)} | total GB: {sum(v or 0 for v in size.values()) / 1e9:.1f}")
    bad = 0
    for s in sorted({"/".join(f.split("/")[:2]) for f in size if f.count("/") >= 2}):
        if f"{s}/parts.json" not in size:
            typer.echo(f"{s}: no parts.json")
            bad += 1
            continue
        parts = json.loads(Path(hf_hub_download(repo, f"{s}/parts.json", repo_type="dataset")).read_text())
        for table, ps in parts["tables"].items():
            on_disk = (root / s / f"{table}.f16").stat().st_size
            wrong = [p["file"] for p in ps if size.get(f"{s}/{p['file']}") != p["bytes"]]
            ok = not wrong and sum(p["bytes"] for p in ps) == on_disk
            bad += not ok
            typer.echo(f"{s} {table}: {len(ps)} parts, {'OK' if ok else 'MISMATCH ' + str(wrong[:3])}")
    typer.echo(f"tables or stores that do not match: {bad}")
    if bad:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
