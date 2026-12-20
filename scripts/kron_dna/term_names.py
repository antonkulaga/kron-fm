"""Every biosample name our stores use, in one table, so a term map can be written against a fixed target.

    uv run python scripts/kron_dna/term_names.py OUT.tsv [genomes=hg38,mm39 ...]

The conditioning gap is **form, not absence** (Anton, 651857713): every channel we hold names its tissue, but
in two different ways and with no ontology id. Our own stores carry a free-text ``biosample`` per channel;
the NTv3 stores put the tissue inside ``description`` with the assay suffixed (``spleen_gene_expression``).
Before 1,200-odd names can be mapped to UBERON and Cell Ontology ids, the list of names has to exist and be
exact — it is the thing a reviewer checks the map against, and the thing that says how much work the map is.

**The NTv3 suffix is not one rule.** Read off the 185 tracks in the twelve manifests, it depends on the assay,
and for ChIP and eCLIP the trailing token is the *target*, not an assay word:

| assay | what follows the biosample | example |
|---|---|---|
| RNA-seq | ``_gene_expression``, optionally ``_2``, ``_3`` | ``spleen_gene_expression`` |
| ATAC-seq | ``_chromatin_accessibility`` | ``GM18861_chromatin_accessibility`` |
| ribo-seq | ``_riboseq``, optionally ``_2`` | ``flower_mature_riboseq`` |
| PRO-cap | ``_PROcap_minus`` / ``_PROcap_plus`` | ``A673_PROcap_plus`` |
| eCLIP | ``_<TARGET>_eCLIP_minus`` / ``_plus`` | ``K562_HNRNPC_eCLIP_minus`` |
| TF ChIP-seq | ``_<TARGET>`` | ``renal_medulla_CTCF`` |
| Histone ChIP-seq | ``_<MARK>`` | ``motor_neuron_H3K27ac`` |

So a single "strip the suffix" rule would have taken ``CTCF`` off ``renal_medulla_CTCF`` and also taken
``medulla`` off something else. The marks themselves are spelled inconsistently (``H3K4Me3`` beside
``H3K4me3``), which is the same folding problem as the biosamples and is why the table records the spellings
it folded together rather than only the folded key.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ASSAY_TAIL = {
    "RNA-seq": ("gene_expression",),
    "ATAC-seq": ("chromatin_accessibility",),
    "ribo-seq": ("riboseq",),
    "DNase-seq": ("dnase", "dnase_hypersensitivity"),
    "CAGE": ("cage",),
}


def ntv3_biosample(assay: str, description: str) -> str:
    """The biosample part of an NTv3 ``description``, with what the assay appends taken off.

    A replicate number (``_2``, ``_3``) goes first, then the assay's own words; for the assays whose tail is
    a target rather than a word (ChIP, eCLIP, PRO-cap) the trailing token or tokens are dropped by shape, not
    by a word list, since the targets are open-ended. A description that does not end the way its assay says
    is returned whole: a name we do not understand is better left intact than silently truncated."""
    d = description.strip()
    d = re.sub(r"_[0-9]+$", "", d)                                 # a replicate number
    low = d.lower()
    for tail in ASSAY_TAIL.get(assay, ()):                          # a word the assay appends
        if low.endswith("_" + tail):
            return d[: -(len(tail) + 1)]
    if assay == "PRO-cap":
        return re.sub(r"_PROcap_(minus|plus)$", "", d, flags=re.I)
    if assay == "eCLIP":
        return re.sub(r"_[^_]+_eCLIP_(minus|plus)$", "", d, flags=re.I)
    if assay in ("TF ChIP-seq", "Histone ChIP-seq", "ChIP-seq"):
        return d.rsplit("_", 1)[0] if "_" in d else d               # the trailing token is the target
    return d


def is_ntv3_store(name: str) -> bool:
    """Whether a folder under ``tracks/`` is a copy of a genome's NTv3 benchmark tracks.

    The same 185 tracks sit in two places: as ``tracks/<genome>/ntv3-v1-bin32``, whose manifest carries no
    per-track records, and as ``genome/<genome>/ntv3/tracks.json``, which names every one of them. Counting
    both gives every NTv3 track twice and reports 185 channels as unnamed when none of them is — a figure
    that looked like a fact about our stores and was an artifact of reading one set twice (caught 19 Dec,
    when the count of unnamed channels came out exactly equal to the number of NTv3 tracks)."""
    return name.startswith("ntv3-")


def fold(s) -> str:
    """A name with case, punctuation and spacing removed, so our sources' spellings of one tissue meet:
    ``Heart - Left Ventricle`` and ``heart left ventricle`` both give ``heartleftventricle``. The same
    function `channel_split.py` splits by, and for the same reason."""
    return re.sub(r"[^a-z0-9]", "", str(s if s is not None else "").strip().lower())


def names_of_store(meta: dict) -> list[str]:
    """One biosample per channel of one of our own stores, in channel order. A store whose manifest has no
    per-track records, or whose tracks carry no biosample, contributes empty strings, which the table counts
    separately rather than dropping: an unnamed channel is a fact about the store."""
    tracks = meta.get("tracks")
    if not tracks:
        return [""] * int(meta.get("n_tracks", len(meta.get("ids", []))))
    return [str(t.get("biosample") or "") for t in tracks]


def names_of_ntv3(meta: dict) -> list[str]:
    """One biosample per track of an NTv3 manifest, the assay's tail removed."""
    return [ntv3_biosample(t.get("assay", ""), t.get("description", "")) for t in meta.get("tracks", [])]


def genome_of(source: str) -> str:
    """The genome a source string names.

    Our own stores are recorded as ``<genome>/<store>``; the NTv3 tracks as ``ntv3/<genome>``, because they
    are read from a genome's own manifest rather than from a store under it. **The parts are the other way
    round**, so splitting on the slash and taking the first part makes ``ntv3`` a genome and loses the four
    that NTv3 actually covers."""
    a, _, b = source.partition("/")
    return b if a == "ntv3" else a


def inventory(rows: list[tuple[str, str, str]]) -> dict:
    """``(source, assay, name)`` rows -> folded key -> what the table reports: the spellings folded together,
    how many channels carry each, which sources use it, and **which genomes**.

    The genomes are what makes the table answer a question worth asking: a name held in more than one genome
    is a biosample we could train one head on across species, and a name held in one is not."""
    out: dict = {}
    for source, assay, name in rows:
        key = fold(name)
        rec = out.setdefault(key, dict(spellings={}, channels=0, sources=set(), assays=set(), genomes=set()))
        rec["spellings"][name] = rec["spellings"].get(name, 0) + 1
        rec["channels"] += 1
        rec["sources"].add(source)
        rec["assays"].add(assay)
        rec["genomes"].add(genome_of(source))
    return out


def main(argv: list[str]) -> None:
    out_tsv = Path(argv[0])
    o = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    # The interim tree is found the way every other script finds it -- $KRON_FM_DATA, else `data/` beside
    # the repository -- so no machine's account or layout is written into a public file. `root=` overrides.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from kron_core.paths import interim_dir                                     # noqa: E402
    root = Path(o["root"]) if "root" in o else interim_dir()
    rows: list[tuple[str, str, str]] = []
    skipped = 0
    for store in sorted((root / "tracks").glob("*/*")):
        meta_f = next((f for f in (store / "binned.json", store / "dense.json") if f.exists()), None)
        if meta_f is None:
            continue
        if is_ntv3_store(store.name):      # read from the genome's own manifest instead, which names them
            skipped += 1
            continue
        meta = json.loads(meta_f.read_text())
        assays = meta.get("assays") or []
        for k, name in enumerate(names_of_store(meta)):
            rows.append((f"{store.parent.name}/{store.name}", assays[k] if k < len(assays) else "", name))
    for manifest in sorted((root / "genome").glob("*/ntv3/tracks.json")):
        meta = json.loads(manifest.read_text())
        for t, name in zip(meta.get("tracks", []), names_of_ntv3(meta)):
            rows.append((f"ntv3/{manifest.parent.parent.name}", t.get("assay", ""), name))
    inv = inventory(rows)
    named = {k: v for k, v in inv.items() if k}
    blank = inv.get("", dict(channels=0))["channels"]
    with open(out_tsv, "w") as f:
        f.write("folded\tchannels\tspellings\tn_spellings\tsources\tgenomes\tassays\n")
        for key, rec in sorted(named.items(), key=lambda kv: (-kv[1]["channels"], kv[0])):
            assays = ",".join(sorted(a for a in rec["assays"] if a))
            genomes = ",".join(sorted(g for g in rec["genomes"] if g))
            f.write(f"{key}\t{rec['channels']}\t{' | '.join(sorted(rec['spellings']))}\t"
                    f"{len(rec['spellings'])}\t{len(rec['sources'])}\t{genomes}\t{assays}\n")
    multi = sum(1 for r in named.values() if len(r["spellings"]) > 1)
    shared = {k: v for k, v in named.items() if len(v["genomes"]) > 1}
    print(f"skipped {skipped} NTv3 copies under tracks/: the same tracks are read from each genome's "
          f"ntv3/tracks.json, which names them")
    print(f"{len(rows):,} channels from {len({r[0] for r in rows})} stores -> {len(named):,} distinct folded "
          f"names ({sum(len(r['spellings']) for r in named.values()):,} spellings; {multi} names written more "
          f"than one way); {blank:,} channels name no biosample")
    print(f"{len(shared):,} names are held in more than one genome "
          f"({sum(v['channels'] for v in shared.values()):,} channels): what a head could be trained on "
          f"across species")
    print(f"wrote {out_tsv}")


if __name__ == "__main__":
    main(sys.argv[1:])
