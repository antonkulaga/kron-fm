"""How much of our track output AlphaGenome 1 can be compared on: every channel of our heads matched to its tracks.

    uv run python scripts/kron_dna/ag_channel_match.py AG_TRACKS.parquet OUT.json OUT.md NAME=STORE [NAME=STORE ...]

``AG_TRACKS.parquet`` is AlphaGenome 1's human track dump (``index_in_output``, ``output_type``, ``Assay title``,
``biosample_name``, ``transcription_factor``, ``histone_mark``, ``strand``). A ``STORE`` is one of our binned track
stores (``binned.json`` with ``ids`` and ``tracks``: ``assay``, ``biosample``, ``target``). A channel matches when
AlphaGenome has a track of the same kind of assay in the same biosample, and, for ChIP, of the same factor or
histone mark.

**Strand is matched.** A channel of a store that says ``stranded pairs by channel id`` is the plus strand when its
id ends ``_P`` and the minus strand when it ends ``_M``, and takes only AlphaGenome's tracks of that strand; a
channel of an ``unstranded`` store takes AlphaGenome's unstranded tracks, or both strands where it has no unstranded
one. Until 20 Dec 2026 strand was not matched ("both sides carry the pair, and either can be read on the other"),
so every strand-specific channel was handed AlphaGenome's plus and minus tracks together and the scorer's writer
averaged them: on the narrow panel's ten PRO-cap tracks AlphaGenome reads 0.709 by strand and 0.559 as that
average, which is what the wide benchmark then showed. A store that does not say what its strands are gets no
match where AlphaGenome's tracks differ in strand, rather than a guess.

**An assay title both sides name is matched too**: a ``polyA plus RNA-seq`` channel takes only AlphaGenome's polyA
tracks and a ``total RNA-seq`` one only its total tracks; a channel called just ``RNA-seq`` names neither and takes
both. Each row records how it matched (``strand``, ``ag_strands``, ``ag_titles``, ``match``), so a table built on
the map can be cut by it.

Writes a count per head (channels, matched, the distinct AlphaGenome tracks they use) and the map itself, which a
wider benchmark would score on. Nothing is predicted here; this only says how large such a benchmark could be.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

#: the kind of AlphaGenome output each of our assays belongs to; None: AlphaGenome 1 has no such output
OUTPUT = {"dnase-seq": "DNASE", "atac-seq": "ATAC", "rna-seq": "RNA_SEQ", "polya plus rna-seq": "RNA_SEQ",
          "total rna-seq": "RNA_SEQ", "cage": "CAGE", "pro-cap": "PROCAP", "splice-donor": "SPLICE_SITE_USAGE",
          "splice-acceptor": "SPLICE_SITE_USAGE", "eclip": None, "wgbs": None, "rampage": None,
          "methylation state at cpg": None}
#: an assay of ours that OUTPUT does not name is reported as ``unknown``, not as "AlphaGenome has none"
UNKNOWN = "unknown"
#: the assay titles both sides can name; a channel carrying one takes only AlphaGenome's tracks of that title
TITLES = ("polya plus rna-seq", "total rna-seq")
#: what a store's ``strand`` says when each channel is one strand, named by its id
PAIRS = "stranded pairs by channel id"
HISTONE = ("h2a", "h2b", "h3k", "h3f", "h4k", "h3.3")


def low(s) -> str:
    return str(s if s is not None else "").strip().lower()


def kind_of(assay: str, target: str) -> str | None:
    """The AlphaGenome output type our (assay, target) belongs to; None where AlphaGenome has none for that assay,
    and :data:`UNKNOWN` where our assay is not in :data:`OUTPUT` at all (so a missing counterpart is never read as
    AlphaGenome's absence when it is our own table that is short)."""
    a, t = low(assay), low(target)
    if a == "chip-seq":
        return "CHIP_HISTONE" if t.startswith(HISTONE) else "CHIP_TF" if t else UNKNOWN
    return OUTPUT[a] if a in OUTPUT else UNKNOWN


def ag_index(rows: list[dict]) -> dict:
    """``{(output type, biosample, factor or mark): [(track index, strand, assay title), ...]}`` from AlphaGenome's
    dump; the factor is "" for the assays that have none, the strand ``+``, ``-`` or ``.``."""
    out: dict = {}
    for r in rows:
        o = str(r["output_type"])
        who = low(r.get("transcription_factor")) if o == "CHIP_TF" else low(r.get("histone_mark")) if o == "CHIP_HISTONE" else ""
        strand = str(r.get("strand") or ".")
        if strand not in ("+", "-", "."):
            raise ValueError(f"AlphaGenome track {r['index_in_output']} of {o}: strand {strand!r}")
        out.setdefault((o, low(r.get("biosample_name")), who), []).append(
            (int(r["index_in_output"]), strand, low(r.get("Assay title"))))
    return out


def strand_of(store: dict, channel_id: str) -> str | None:
    """A channel's strand as its store declares it: ``+`` or ``-`` for a store of stranded pairs (``_P`` plus,
    ``_M`` minus), ``.`` for an unstranded one, None where the store says nothing. A declaration this does not
    know, or a channel of a paired store whose id names no strand, is refused: guessing a strand is how one
    strand gets scored against the other."""
    said = low(store.get("strand"))
    if not said:
        return None
    if said == "unstranded":
        return "."
    if said.startswith(PAIRS):
        if channel_id.endswith("_P"):
            return "+"
        if channel_id.endswith("_M"):
            return "-"
        raise ValueError(f"{channel_id}: its store holds stranded pairs and the id ends neither _P nor _M")
    raise ValueError(f"a store whose strand is {store.get('strand')!r} is not known here")


def pick(cands: list[tuple], strand: str | None, assay: str) -> tuple[list[tuple], str]:
    """AlphaGenome's tracks for one channel of ours, out of those of its kind, biosample and factor, and how they
    were chosen: by ``strand`` (see the module's text), then by the assay title where ours names one of
    :data:`TITLES`. Nothing is returned, with the reason, where the choice would be a guess."""
    if not cands:
        return [], "none"
    if strand is None:
        if len({c[1] for c in cands}) > 1:
            return [], "strand not declared by the store"
        got, how = cands, "strand not declared, one strand offered"
    elif strand in "+-":
        got, how = [c for c in cands if c[1] == strand], "same strand"
        if not got:
            return [], "no track of this strand"
    else:
        got = [c for c in cands if c[1] == "."]
        how = "unstranded" if got else "both strands for an unstranded channel"
        got = got or cands
    if low(assay) in TITLES:
        got = [c for c in got if c[2] == low(assay)]
        if not got:
            return [], "no track of this assay title"
        how += ", same title"
    elif len({c[2] for c in got}) > 1:
        how += ", titles mixed"
    return got, how


def match_store(store: dict, index: dict) -> list[dict]:
    """One row per channel of the store: its id, the output type it would be scored in, AlphaGenome's tracks, and
    how they were chosen (``strand`` of ours, ``ag_strands`` and ``ag_titles`` of theirs, ``match``)."""
    rows = []
    tracks = store.get("tracks") or [{}] * len(store["ids"])
    for k, (i, t) in enumerate(zip(store["ids"], tracks)):
        kind = kind_of(t.get("assay", ""), t.get("target", ""))
        who = low(t.get("target")) if kind in ("CHIP_TF", "CHIP_HISTONE") else ""
        cands = index.get((kind, low(t.get("biosample")), who), []) if kind and kind != UNKNOWN else []
        strand = strand_of(store, str(i)) if cands else None
        got, how = pick(cands, strand, t.get("assay", ""))
        rows.append(dict(channel=k, id=str(i), kind=kind, biosample=str(t.get("biosample", "")), factor=who,
                         ag_tracks=[c[0] for c in got], strand=strand, ag_strands="".join(c[1] for c in got),
                         ag_titles=sorted({c[2] for c in got}), match=how))
    return rows


def summary(by_head: dict) -> dict:
    out = {}
    for head, rows in by_head.items():
        used = {i for r in rows for i in r["ag_tracks"]}
        kinds: dict = {}
        for r in rows:
            k = kinds.setdefault(str(r["kind"]), [0, 0])
            k[0] += 1
            k[1] += bool(r["ag_tracks"])
        out[head] = dict(channels=len(rows), matched=sum(1 for r in rows if r["ag_tracks"]),
                         ag_tracks_used=len(used), by_kind={k: dict(channels=v[0], matched=v[1]) for k, v in sorted(kinds.items())})
    return out


def main(argv: list[str]) -> None:
    import polars as pl

    ag, out_json, out_md, specs = Path(argv[0]), Path(argv[1]), Path(argv[2]), argv[3:]
    index = ag_index(pl.read_parquet(ag).to_dicts())
    by_head = {}
    for s in specs:
        name, _, path = s.partition("=")
        d = Path(path)
        rec = next(f for f in ("binned.json", "dense.json", "methyl.json") if (d / f).exists())
        by_head[name] = match_store(json.loads((d / rec).read_text()), index)
    sm = summary(by_head)
    out_json.write_text(json.dumps(dict(summary=sm, map={h: r for h, r in by_head.items()}), indent=1))
    tot = dict(channels=sum(v["channels"] for v in sm.values()), matched=sum(v["matched"] for v in sm.values()))
    lines = ["| Head | Channels | With an AlphaGenome 1 counterpart | Its tracks used |", "|---|---|---|---|"]
    for h, v in sm.items():
        lines.append(f"| {h} | {v['channels']} | {v['matched']} | {v['ag_tracks_used']} |")
    lines.append(f"| **total** | **{tot['channels']}** | **{tot['matched']}** | |")
    out_md.write_text("\n".join(lines) + "\n")
    print(f"{tot['matched']} of {tot['channels']} channels have an AlphaGenome 1 counterpart")
    for h, v in sm.items():
        kinds = ", ".join(f"{k} {d['matched']}/{d['channels']}" for k, d in v["by_kind"].items())
        print(f"  {h}: {v['matched']}/{v['channels']} ({kinds})")


if __name__ == "__main__":
    main(sys.argv[1:])
