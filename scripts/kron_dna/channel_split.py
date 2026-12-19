"""Split our track channels into what a model may read and what it is scored on, with nothing shared between them.

    uv run python scripts/kron_dna/channel_split.py OUT.json OUT.csv NAME=STORE [NAME=STORE ...]
        [--by assay-biosample|biosample] [--score-share 0.3] [--seed 0]

A comparison that asks "does reading measured tracks help?" is a tautology if the encoder is fed a channel that
the evaluation scores. It is still a tautology one step removed if the encoder reads the *same measurement* under
another accession: the strand partner of a stranded experiment, the same assay of the same biosample from another
lab, the same biosample in another store. So channels are grouped first and whole groups are dealt to a side.

``--by assay-biosample`` (the default) keeps every channel of one assay in one biosample together: the encoder
never sees the measurement being scored, but may see a *different* assay of the same biosample, so the comparison
can still ask whether one assay informs another. ``--by biosample`` is stricter: a biosample is wholly on one
side, so nothing of that cell type is readable while it is scored. The stricter split answers a narrower question
and leaves fewer channels to score; which one to use is a judgement, so both are offered and the choice recorded.

Writes the two lists with each channel's head, id (its source accession), assay, biosample and target, the group
it was dealt with, and counts per side and per assay. A channel whose group is empty on either side cannot occur:
the deal is over groups, so a group is wholly read or wholly scored.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path


def low(s) -> str:
    return str(s if s is not None else "").strip().lower()


def fold(s) -> str:
    """A biosample name with case, punctuation and spacing removed, so the forms our sources use for one tissue
    meet: ``Heart - Left Ventricle`` and ``heart left ventricle`` both give ``heartleftventricle``, and
    ``amygdala, adult`` meets ``amygdala - adult``.

    Lower-casing alone is not enough and shipping it was a real leak: the stricter split put GTEx's and ENCODE's
    spellings of one tissue on opposite sides (astra's review, 18 Dec). Folding too hard would merge two things
    that differ, but for holding a tissue out that errs towards holding out more, which is the safe direction.
    """
    return re.sub(r"[^a-z0-9]", "", low(s))


def group_key(row: dict, by: str) -> str:
    """The unit dealt to one side. Everything measuring the same thing must share a key, or the split leaks."""
    bios = fold(row.get("biosample"))
    if by == "biosample":
        return bios
    if by != "assay-biosample":
        raise ValueError(f"--by must be assay-biosample or biosample, not {by!r}")
    return f"{fold(row.get('assay'))}|{bios}|{fold(row.get('target'))}"


def channels(stores: dict) -> list[dict]:
    """One row per channel of every store, in store order."""
    out = []
    for head, rec in stores.items():
        tracks = rec.get("tracks") or [{}] * len(rec["ids"])
        for k, (i, t) in enumerate(zip(rec["ids"], tracks)):
            out.append(dict(head=head, channel=k, id=str(i), assay=str(t.get("assay", "")),
                            biosample=str(t.get("biosample", "")), target=str(t.get("target", "")),
                            experiment=str(t.get("experiment") or ""), file=str(t.get("file") or "")))
    return out


def deal(rows: list[dict], by: str, score_share: float, seed: int) -> dict:
    """``{group: 'read' | 'score'}``: whole groups to one side, about ``score_share`` of the groups scored.

    Groups are dealt in a fixed order after sorting by name, so the split is the same on every machine and can be
    checked from the record alone; the seed only chooses which groups fall on which side.
    """
    import random

    if not 0 < score_share < 1:
        raise ValueError(f"--score-share must be between 0 and 1, not {score_share}")
    names = sorted({group_key(r, by) for r in rows})
    rng = random.Random(seed)
    order = list(names)
    rng.shuffle(order)
    cut = max(1, min(len(order) - 1, round(len(order) * score_share)))
    scored = set(order[:cut])
    return {g: ("score" if g in scored else "read") for g in names}


def check(rows: list[dict], side: dict, by: str) -> None:
    """Refuse a split where one id, or one group, appears on both sides."""
    where: dict = {}
    for r in rows:
        s = side[group_key(r, by)]
        if where.setdefault(r["id"], s) != s:
            raise ValueError(f"accession {r['id']} would be both read and scored: group it first")
    for g, s in side.items():
        if s not in ("read", "score"):
            raise ValueError(f"group {g!r} has no side")


def main(argv: list[str]) -> None:
    opts = {"--by": "assay-biosample", "--score-share": "0.3", "--seed": "0"}
    pos = []
    while argv:
        a = argv.pop(0)
        if a in opts:
            opts[a] = argv.pop(0)
        else:
            pos.append(a)
    out_json, out_csv, specs = Path(pos[0]), Path(pos[1]), pos[2:]
    stores = {}
    for s in specs:
        name, _, path = s.partition("=")
        d = Path(path)
        rec = next(f for f in ("binned.json", "dense.json", "methyl.json", "cpg.json") if (d / f).exists())
        stores[name] = json.loads((d / rec).read_text())
    rows = channels(stores)
    by, share, seed = opts["--by"], float(opts["--score-share"]), int(opts["--seed"])
    side = deal(rows, by, share, seed)
    check(rows, side, by)
    for r in rows:
        r["group"] = group_key(r, by)
        r["side"] = side[r["group"]]
    counts: dict = {}
    for r in rows:
        c = counts.setdefault(r["assay"] or "(none)", {"read": 0, "score": 0})
        c[r["side"]] += 1
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["side", "head", "channel", "id", "experiment", "file", "assay", "biosample",
                                      "target", "group"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["side"], r["head"], r["channel"])):
            w.writerow(r)
    out_json.write_text(json.dumps(dict(
        by=by, score_share=share, seed=seed, channels=len(rows), groups=len(side),
        read=sum(1 for r in rows if r["side"] == "read"), score=sum(1 for r in rows if r["side"] == "score"),
        by_assay=counts, heads={h: len(s["ids"]) for h, s in stores.items()},
        rule="whole groups to one side; an accession may never appear on both"), indent=1))
    print(f"{len(rows)} channels in {len(side)} groups by {by}: "
          f"{sum(1 for r in rows if r['side'] == 'read')} read, {sum(1 for r in rows if r['side'] == 'score')} scored")
    for a, c in sorted(counts.items()):
        print(f"  {a}: read {c['read']}, scored {c['score']}")


if __name__ == "__main__":
    main(sys.argv[1:])
