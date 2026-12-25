"""Data lists for hold-out experiments of the genome-and-tracks JEPA (``jepa_tracks.py train --sources FILE``).

    python scripts/kron_dna/jepa_hold_out_lists.py channels SOURCES.json OUT.tsv
    python scripts/kron_dna/jepa_hold_out_lists.py labels CHANNELS.tsv OUT.tsv
    python scripts/kron_dna/jepa_hold_out_lists.py biosamples CHANNELS.tsv OUT_DIR --benchmark MAP.json
    python scripts/kron_dna/jepa_hold_out_lists.py mask OLD_STORE NEW_STORE CHANNELS.txt --reason TEXT
    python scripts/kron_dna/jepa_hold_out_lists.py readback OLD_STORE NEW_STORE CHANNELS.txt
    python scripts/kron_dna/jepa_hold_out_lists.py swap-stores SOURCES.json OUT.json --store OLD=NEW ...
    python scripts/kron_dna/jepa_hold_out_lists.py drop-source SOURCES.json OUT.json NAME
    python scripts/kron_dna/jepa_hold_out_lists.py diff SOURCES.json OTHER.json

``channels`` writes one row per channel of every store a source list names, from the stores' own records
(``binned.json`` or ``dense.json`` with ``tracks.json``) and their ``samples.json``. The other commands read that
table. Nothing here writes into a store that exists: ``mask`` makes a new folder whose cell files are hard links.
"""
from __future__ import annotations

import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)
FIELDS = ["source", "genome", "store", "folder", "path", "channel", "id", "assay", "target", "biosample",
          "description", "biosample_term", "biosample_class", "role", "measured", "observed"]


def norm(name: str) -> str:
    """A biosample's name as the trainer compares it (``groupings_of``: stripped, lower case)."""
    return (name or "").strip().lower()


def rows_of(spec: dict) -> list[dict]:
    out = []
    for st in spec["stores"]:
        name, path = st.split(":", 1)
        p = Path(path)
        rec = next((json.loads((p / f).read_text()) for f in ("binned.json", "dense.json") if (p / f).exists()), None)
        if rec is None:
            raise typer.BadParameter(f"{p}: no binned.json or dense.json")
        ids, assays = list(rec["ids"]), list(rec.get("assays") or [""] * len(rec["ids"]))
        tracks = rec.get("tracks") or [{}] * len(ids)
        extra = json.loads((p / "tracks.json").read_text())["tracks"] if (p / "tracks.json").exists() else None
        sam = json.loads((p / "samples.json").read_text())["channels"] if (p / "samples.json").exists() else None
        if sam is not None and [c["id"] for c in sam] != ids:
            raise typer.BadParameter(f"{p}: samples.json does not list the record's channels in order")
        if extra is not None and [t["file_id"] for t in extra] != ids:
            raise typer.BadParameter(f"{p}: tracks.json does not list the record's channels in order")
        for k, (i, a, t) in enumerate(zip(ids, assays, tracks)):
            s = sam[k] if sam else {}
            # a per-base store's tracks.json has a description ("spleen_gene_expression"), no biosample field
            out.append(dict(source=spec["name"], genome=spec["genome"], store=name, folder=p.name, path=str(p),
                            channel=k, id=i, assay=t.get("assay") or a, target=t.get("target") or "",
                            biosample=t.get("biosample") or "", description=extra[k].get("description", "") if extra else "",
                            biosample_term=s.get("biosample_term", ""),
                            biosample_class=s.get("biosample_class", ""), role=s.get("role", ""),
                            measured=s.get("measured", ""), observed="no" if t.get("unobserved_contigs") else "yes"))
    return out


def read_table(path: Path) -> list[dict]:
    return list(csv.DictReader(open(path), delimiter="\t"))


def write_table(path: Path, rows: list[dict], fields: list[str]) -> None:
    if path.exists():
        raise typer.BadParameter(f"{path} exists; a list is never written over")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields, delimiter="\t", extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@app.command()
def channels(sources: Path, out: Path) -> None:
    """One row per channel of every store of ``sources``."""
    rows = [r for sp in json.loads(sources.read_text()) for r in rows_of(sp)]
    write_table(out, rows, FIELDS)
    typer.echo(f"{out}: {len(rows)} channels of {len({(r['source'], r['store']) for r in rows})} stores")


@app.command()
def labels(table: Path, out: Path) -> None:
    """The trainer's ``--labels`` file (store, channel, biosample, genome; id and assay for the reader) for every
    channel whose store names a biosample."""
    rows = [r for r in read_table(table) if r["biosample"].strip()]
    write_table(out, rows, ["store", "channel", "biosample", "genome", "id", "assay", "target"])
    by = Counter(r["source"] for r in rows)
    typer.echo(f"{out}: {len(rows)} channels labelled; " + ", ".join(f"{k} {v}" for k, v in by.items()))


def assay_kind(r: dict) -> str:
    """The assay as a kind of measurement: a ChIP-seq channel by its target's class (histone mark or factor)."""
    a = r["assay"]
    if a == "ChIP-seq":
        return "histone ChIP-seq" if re.match(r"H\d|H2A|H2B", r["target"]) else "TF ChIP-seq"
    return {"polyA plus RNA-seq": "RNA-seq", "total RNA-seq": "RNA-seq"}.get(a, a)


def words(name: str) -> frozenset:
    return frozenset(re.findall(r"[a-z0-9']+", norm(name)))


def member(r: dict, b: str) -> str:
    """How a channel belongs to the biosample ``b`` ('' if it does not): by its ``name``; as a tissue sample
    that is a ``part`` of it (the record's name holds ``b`` as a phrase, or its ontology term is ``b``: 'spleen,
    fetal', 'upper lobe of left lung' for 'lung'); or by the same ``words`` in another order ('Nerve - Tibial')."""
    n = norm(r["biosample"])
    if n == b:
        return "name"
    if r["biosample_class"] in ("tissue", "tissues") and (re.search(rf"(^|[^a-z]){re.escape(b)}($|[^a-z])", n)
                                                         or norm(r["biosample_term"]) == b):
        return "part"
    return "words" if words(n) == words(b) else ""


@app.command()
def biosamples(table: Path, out_dir: Path,
               benchmark: Path = typer.Option(..., help="the benchmark's map.json (head, channel per track)"),
               source: str = "human", min_assays: int = 4, per_group: int = 1, max_groups: int = 10,
               groups: Path = typer.Option(None, help="TSV biosample, group: the tissue group of each candidate; "
                                                      "without it the candidates are listed and nothing is chosen"),
               ) -> None:
    """Candidates and, with ``--groups``, the choice of biosamples to hold out whole.

    A biosample is a name the stores give (``norm``). Candidates: measured by at least ``min_assays`` kinds of
    assay under that name, no channel in the benchmark, and no channel that is a control or a prediction. Choice:
    in each tissue group of ``--groups``, the ``per_group`` candidates with the most kinds of assay (ties: more
    channels, then the name); of the groups, the ``max_groups`` whose choice has the most kinds. Held out with a
    chosen biosample: every channel of ``source`` that is a :func:`member` of it."""
    rows = [r for r in read_table(table) if r["source"] == source]
    bench = {(m["head"], int(m["channel"])) for m in json.loads(benchmark.read_text())["map"]}
    by = defaultdict(list)
    for r in rows:
        if norm(r["biosample"]):
            by[norm(r["biosample"])].append(r)
    in_bench = {b for b, rs in by.items() if any((r["store"], int(r["channel"])) in bench for r in rs)}
    cands = []
    for b, rs in by.items():
        kinds = sorted({assay_kind(r) for r in rs if r["observed"] == "yes"})
        bad = b in in_bench or any(r["role"] == "control" or r["measured"] not in ("", "yes") for r in rs)
        cands.append(dict(biosample=b, kinds=len(kinds), channels=len(rs), stores=len({r["store"] for r in rs}),
                          classes="|".join(sorted({r["biosample_class"] for r in rs if r["biosample_class"]})),
                          in_benchmark="yes" if b in in_bench else "no",
                          candidate="yes" if len(kinds) >= min_assays and not bad else "no",
                          assays="|".join(kinds)))
    cands.sort(key=lambda c: (-c["kinds"], -c["channels"], c["biosample"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    write_table(out_dir / "biosample-candidates.tsv", cands, list(cands[0]))
    typer.echo(f"{len(by)} biosamples, {len(in_bench)} behind the benchmark, "
               f"{sum(c['candidate'] == 'yes' for c in cands)} candidates")
    if groups is None:
        return
    group = {norm(r["biosample"]): r["group"] for r in read_table(groups)}
    missing = [c["biosample"] for c in cands if c["candidate"] == "yes" and c["biosample"] not in group]
    if missing:
        raise typer.BadParameter(f"candidates without a group: {missing}")
    chosen, seen = [], Counter()
    for c in cands:                                   # sorted: the first of a group is its best
        g = group.get(c["biosample"])
        if c["candidate"] == "yes" and seen[g] < per_group and (g in seen or len(seen) < max_groups):
            seen[g] += 1
            chosen.append(dict(c, group=g))
    take = [c["biosample"] for c in chosen]
    held = []
    for r in rows:
        how = [(b, member(r, b)) for b in take if member(r, b)]
        if len(how) > 1:
            raise typer.BadParameter(f"{r['store']} {r['channel']} belongs to two held-out biosamples: {how}")
        if how:
            if (r["store"], int(r["channel"])) in bench:
                raise typer.BadParameter(f"{r['store']} {r['channel']} ({r['biosample']}) is a benchmark channel")
            held.append(dict(r, held_out=how[0][0], match=how[0][1], kind=assay_kind(r)))
    left = Counter()                                  # other channels that name a chosen biosample's last word
    for r in rows:
        for b in take:
            if not member(r, b) and re.search(rf"(^|[^a-z]){re.escape(b.split()[-1])}($|[^a-z])",
                                             norm(r["biosample"]) + " | " + norm(r["biosample_term"])):
                left[b] += 1
    for c in chosen:
        mine = [r for r in held if r["held_out"] == c["biosample"]]
        c.update(held_channels=len(mine), by_name=sum(r["match"] == "name" for r in mine),
                 by_part=sum(r["match"] == "part" for r in mine), by_words=sum(r["match"] == "words" for r in mine),
                 held_observed=sum(r["observed"] == "yes" for r in mine), related_left_in_training=left[c["biosample"]])
    write_table(out_dir / "biosamples-held-out.tsv", chosen, ["biosample", "group"] + list(chosen[0])[1:-7]
                + ["held_channels", "by_name", "by_part", "by_words", "held_observed", "related_left_in_training"])
    write_table(out_dir / "held-out-channels.tsv", held,
                ["store", "channel", "assay", "biosample", "held_out", "match", "id", "target", "kind", "folder",
                 "genome", "biosample_class", "observed"])
    for folder in sorted({r["folder"] for r in held}):
        f = out_dir / f"mask-{folder}.txt"
        if f.exists():
            raise typer.BadParameter(f"{f} exists")
        f.write_text("".join(r["id"] + "\n" for r in held if r["folder"] == folder))
    typer.echo(f"{len(chosen)} biosamples held out: {len(held)} channels of "
               f"{len({r['folder'] for r in held})} stores")


def layout_names(genome: str, layout: Path | None) -> list[str]:
    import polars as pl

    if layout is None:
        from kron_core.paths import interim_dir
        layout = interim_dir("genome", genome) / "contigs.parquet"
    return [f"{r['chrom']}:{r['start']}-{r['end']}" for r in pl.read_parquet(layout).sort("offset").iter_rows(named=True)]


@app.command()
def mask(old: Path, new: Path, channels: Path,
         reason: str = typer.Option(..., help="why these channels supervise nothing, written into the record"),
         layout: Path = typer.Option(None, help="the genome's contigs.parquet; default: the prepared genome's")) -> None:
    """A copy of a pre-binned store by hard links in which the named channels are unobserved everywhere: every
    placed stretch of the layout goes under their ``unobserved_contigs``, so ``BinnedTrackStore.covered`` is false
    for them in every window (as ``mask_channels.py`` of the main branch does; this code's branch lacks it)."""
    record = json.loads((old / "binned.json").read_text())
    if new.exists():
        raise typer.BadParameter(f"{new} exists; a store is never written over")
    ids = [line.strip() for line in channels.read_text().splitlines() if line.strip()]
    unknown = sorted(set(ids) - set(record["ids"]))
    if unknown or len(set(ids)) != len(ids):
        raise typer.BadParameter(f"channels the store does not have, or named twice: {unknown[:5]}")
    names = layout_names(str(record["genome"]), layout)
    take, tracks = set(ids), []
    for i, t in zip(record["ids"], record["tracks"]):
        if i in take:
            t = dict(t, unobserved_contigs=list(names), unobserved_contigs_before=list(t.get("unobserved_contigs") or []),
                     masked=reason)
        tracks.append(t)
    out = dict(record, tracks=tracks, masked_from=old.name, masked_channels=len(ids), masked_reason=reason)
    linked = 0
    for folder, _, files in os.walk(old):
        rel = Path(folder).relative_to(old)
        (new / rel).mkdir(parents=True, exist_ok=True)
        for name in files:
            if rel == Path(".") and name == "binned.json":
                continue
            os.link(Path(folder) / name, new / rel / name)
            linked += 1
    (new / "binned.json").write_text(json.dumps(out, indent=1))
    typer.echo(f"{new.name}: {len(ids)} of {len(record['ids'])} channels unobserved over {len(names)} stretches; "
               f"{linked} files linked from {old.name}")


@app.command()
def readback(old: Path, new: Path, channels: Path, windows: int = 6, window: int = 131072, cell: int = 64,
             finest: int = 8, seed: int = 0) -> None:
    """Reads ``windows`` windows of both stores through the trainer's own reader (``TrackTable.read``): in the
    new store the named channels must be unobserved and read zero, every other channel must be covered as in the
    old one and read the same values; the named channels must hold signal in the old store."""
    import numpy as np

    from kron_dna import jtrack as J

    ids = [line.strip() for line in channels.read_text().splitlines() if line.strip()]
    rec = json.loads((old / "binned.json").read_text())
    f = None if finest >= cell else finest
    a, b = J.TrackTable.open([f"s:{old}"], cell=cell, finest=f), J.TrackTable.open([f"s:{new}"], cell=cell, finest=f)
    hidden = np.isin(np.array(rec["ids"]), ids)
    cols = np.tile(hidden, a.subs[0])
    rng = np.random.default_rng(seed)
    total, grid, signal = int(rec["total_bases"]), int(np.lcm(a.grid, cell)), 0.0
    for k in range(windows):
        at = int(rng.integers(0, (total - window) // grid)) * grid
        flip = bool(k % 2)
        xa, ca = a.read(at, window, flip)
        xb, cb = b.read(at, window, flip)
        if cb[cols].any() or np.abs(xb[:, cols]).max(initial=0) != 0:
            raise typer.Exit(typer.echo(f"FAIL window {at}: a held-out channel is covered or reads a value") or 1)
        if not (cb[~cols] == ca[~cols]).all() or not np.array_equal(xb[:, ~cols], xa[:, ~cols]):
            raise typer.Exit(typer.echo(f"FAIL window {at}: another channel differs from the old store") or 1)
        signal += float(np.abs(xa[:, cols]).sum())
    if signal <= 0:
        raise typer.Exit(typer.echo("FAIL: the held-out channels read zero in the old store too") or 1)
    same = all(os.stat(old / n).st_ino == os.stat(new / n).st_ino for n in ("target.f16", "log1p.f16"))
    typer.echo(f"OK {new.name}: {windows} windows, {int(hidden.sum())} of {len(hidden)} channels unobserved and zero "
               f"({int(cols.sum())} columns), {int((~cols).sum())} other columns equal to {old.name}; "
               f"old signal in the held-out columns {signal:.1f}; cell files hard links: {same}")




@app.command("swap-stores")
def swap_stores(sources: Path, out: Path, store: list[str] = typer.Option(..., help="OLD_PATH=NEW_PATH")) -> None:
    """``sources`` with some stores' paths replaced (names, order, shares and all else kept)."""
    if out.exists():
        raise typer.BadParameter(f"{out} exists")
    swap = dict(s.split("=", 1) for s in store)
    specs, done = json.loads(sources.read_text()), set()
    for sp in specs:
        new = []
        for st in sp["stores"]:
            name, path = st.split(":", 1)
            if path in swap:
                done.add(path)
                path = swap[path]
            new.append(f"{name}:{path}")
        sp["stores"] = new
    if done != set(swap):
        raise typer.BadParameter(f"not in the list: {sorted(set(swap) - done)}")
    out.write_text(json.dumps(specs, indent=1) + "\n")
    typer.echo(f"{out}: {len(done)} stores replaced")


@app.command("drop-source")
def drop_source(sources: Path, out: Path, name: str,
                shares: str = typer.Option("renormalise", help="renormalise (the others' shares divided by their "
                                                               "sum, so they add up to what the full list adds up "
                                                               "to) | keep (left as they are; the trainer divides "
                                                               "by the sum itself)")) -> None:
    """``sources`` without the source ``name``. The trainer draws a source with probability share / sum of shares,
    so both choices of ``--shares`` train the same; ``renormalise`` writes the probabilities out."""
    if out.exists():
        raise typer.BadParameter(f"{out} exists")
    specs = json.loads(sources.read_text())
    total = sum(float(sp["share"]) for sp in specs)
    rest = [sp for sp in specs if sp["name"] != name]
    if len(rest) != len(specs) - 1:
        raise typer.BadParameter(f"{name}: not one source of the list")
    gone = total - sum(float(sp["share"]) for sp in rest)
    if shares == "renormalise":
        for sp in rest:
            sp["share"] = round(float(sp["share"]) * total / (total - gone), 6)
    out.write_text(json.dumps(rest, indent=1) + "\n")
    typer.echo(f"{out}: {name} removed (share {gone / total:.4f} of the steps); the others' shares x "
               f"{total / (total - gone):.4f}: " + ", ".join(f"{sp['name']} {sp['share']:g}" for sp in rest[:4]) + ", ...")


@app.command()
def diff(sources: Path, other: Path) -> None:
    """Every difference between two source lists, field by field; ends with the two sums of shares."""
    a = {sp["name"]: sp for sp in json.loads(sources.read_text())}
    b = {sp["name"]: sp for sp in json.loads(other.read_text())}
    n = 0
    for name in list(a) + [k for k in b if k not in a]:
        if name not in b or name not in a:
            typer.echo(f"{name}: only in {'the first' if name in a else 'the second'}")
            n += 1
            continue
        for key in sorted(set(a[name]) | set(b[name])):
            va, vb = a[name].get(key), b[name].get(key)
            if va == vb:
                continue
            if key == "stores":
                da, db = dict(s.split(":", 1) for s in va), dict(s.split(":", 1) for s in vb)
                if list(da) != list(db):
                    typer.echo(f"{name}.stores: names or order differ: {list(da)} | {list(db)}")
                    n += 1
                for s in da:
                    if s in db and da[s] != db[s]:
                        typer.echo(f"{name}.stores.{s}: {da[s]} -> {db[s]}")
                        n += 1
            else:
                typer.echo(f"{name}.{key}: {va} -> {vb}")
                n += 1
    order = [k for k in a if k in b] == [k for k in b if k in a]
    typer.echo(f"{n} differences; common sources in the same order: {order}; shares add up to "
               f"{sum(float(s['share']) for s in a.values()):g} and {sum(float(s['share']) for s in b.values()):g}")


if __name__ == "__main__":
    app()
