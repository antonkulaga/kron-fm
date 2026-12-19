"""Our biosample names against UBERON, the Cell Ontology and EFO, matched only where the match is exact.

    uv run python scripts/kron_dna/term_map.py NAMES.tsv OUT.tsv OBO [OBO ...]

`term_names.py` built the list of names our stores use (`docs/terms/biosample-names.tsv`: 1,649 folded names
over 37,276 channels). This puts an ontology id beside a name **when the ontology says the same thing**, and
leaves the rest unmatched and counted, because an ontology id is used downstream as an identity -- to join a
human track with a mouse one, to say two assays measured the same tissue -- and a wrong one is worse than
none. The names are a mix of three kinds, which is why three ontologies: cell lines (``K562``, ``GM12878``,
``HEK293``) are EFO's, cell types (``macrophage``) the Cell Ontology's, tissues and parts (``liver``, ``left
cerebral cortex``) UBERON's.

**What counts as a match, and what does not.**

- **A label**, folded the way `term_names.fold` folds ours, so ``Adrenal Gland`` and ``adrenal gland`` meet.
- **An `EXACT` synonym**, and only `EXACT`. OBO also carries `BROAD`, `NARROW` and `RELATED` synonyms, and
  none of those is identity: ``blood`` is a `BROAD` synonym of several things that are not blood.
- **Nothing else.** No stemming, no edit distance, no "contains". A name this does not match is reported as
  unmatched, which is a fact about the name and the input to whatever is done by hand next.

**Three refusals carry the weight.**

- **An obsolete term never matches**, on a label or anything else. OBO keeps obsolete terms with their old
  labels, so a plain label index silently hands out ids that have been withdrawn; where the stanza names a
  ``replaced_by`` that is reported, so the replacement can be looked at, but it is not applied here.
- **A folded string that two live terms answer to is `ambiguous`**, and gets no id. It is the same judgement
  as the copy-number filter's: a locus with no call is unknown, not neutral.
- **A label beats a synonym.** An exact label is the ontology's own name for the thing; a synonym is a
  spelling someone recorded. So a name that is one term's label and another's synonym takes the label, and
  that is not counted as ambiguity.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from term_names import fold                                                     # noqa: E402

SYN = re.compile(r'^synonym:\s*"((?:[^"\\]|\\.)*)"\s+([A-Z]+)')
CURIE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9]*:)?([A-Za-z][A-Za-z0-9]*)_([0-9]+)$")


def normalise_id(raw: str) -> str:
    """An OBO id in the one form the rest of this file uses, ``ONTOLOGY:NUMBER``.

    EFO writes its own terms as ``efo:EFO_0002067`` while the terms it imports keep their native
    ``UBERON:0002107``, and a prefix filter written for one form silently drops the other: with
    ``EFO:`` wanted and ``efo:EFO_`` on disk, **every cell line in our table went unmatched** --
    K562, HepG2, GM12878, HEK293, the four largest channel counts we hold -- and the run reported a
    clean 393 of 1,649 with nothing to say an ontology had been ignored."""
    raw = raw.strip()
    m = CURIE.match(raw)
    return f"{m.group(1).upper()}:{m.group(2)}" if m else raw


def parse_obo(path: str | Path):
    """Each ``[Term]`` stanza as ``{id, name, exact synonyms, obsolete, replaced_by}``, in file order.

    Only the fields this needs are read, and ``[Typedef]`` and other stanzas are skipped: an OBO file of 93
    MB (EFO) is read once, line by line, with nothing held but the terms."""
    term: dict | None = None
    in_term = False
    with open(path, "rt", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("["):
                if term is not None:
                    yield term
                in_term = line.strip() == "[Term]"
                term = dict(id="", name="", synonyms=[], obsolete=False, replaced_by="") if in_term else None
                continue
            if term is None:
                continue
            if line.startswith("id: "):
                term["id"] = normalise_id(line[4:])
            elif line.startswith("name: "):
                term["name"] = line[6:].strip()
            elif line.startswith("is_obsolete: "):
                term["obsolete"] = line[13:].strip().lower() == "true"
            elif line.startswith("replaced_by: "):
                term["replaced_by"] = normalise_id(line[13:])
            elif line.startswith("synonym: "):
                m = SYN.match(line)
                if m and m.group(2) == "EXACT":
                    term["synonyms"].append(m.group(1).replace('\\"', '"'))
    if term is not None:
        yield term


def index(terms, prefixes: tuple = ()) -> dict:
    """``{"label": {folded: {id}}, "synonym": {...}, "name": {id: label}, "obsolete": {folded: {id}}}``.

    ``prefixes``: keep only ids starting with one of these (``("UBERON:", "CL:")``), since an OBO file
    imports terms from other ontologies and an import is not this file's to speak for. Obsolete terms are
    kept apart so an unmatched name can be told from one whose only match is withdrawn."""
    out: dict = dict(label={}, synonym={}, name={}, obsolete={}, replaced_by={})
    for t in terms:
        if not t["id"] or not t["name"]:
            continue
        if prefixes and not t["id"].startswith(prefixes):
            continue
        out["name"][t["id"]] = t["name"]
        if t["obsolete"]:
            out["obsolete"].setdefault(fold(t["name"]), set()).add(t["id"])
            if t["replaced_by"]:
                out["replaced_by"][t["id"]] = t["replaced_by"]
            continue
        out["label"].setdefault(fold(t["name"]), set()).add(t["id"])
        for s in t["synonyms"]:
            out["synonym"].setdefault(fold(s), set()).add(t["id"])
    return out


def merge(*indexes: dict) -> dict:
    """Several ontologies' indexes as one. A folded string that two ontologies answer to is ambiguous for
    the same reason two terms of one ontology are: nothing here chooses between them."""
    out: dict = dict(label={}, synonym={}, name={}, obsolete={}, replaced_by={})
    for ix in indexes:
        for key in ("label", "synonym", "obsolete"):
            for k, v in ix[key].items():
                out[key].setdefault(k, set()).update(v)
        out["name"].update(ix["name"])
        out["replaced_by"].update(ix["replaced_by"])
    return out


def match(folded: str, ix: dict) -> tuple[str, str, str]:
    """``(id, label, how)`` for one folded name. ``how``: ``label``, ``exact synonym``, ``ambiguous label``,
    ``ambiguous synonym``, ``obsolete only`` or ``none``; only the first two carry an id."""
    if not folded:
        return ("", "", "none")
    for key, how in (("label", "label"), ("synonym", "exact synonym")):
        ids = ix[key].get(folded)
        if ids:
            if len(ids) == 1:
                one = next(iter(ids))
                return (one, ix["name"].get(one, ""), how)
            return ("", " | ".join(sorted(ids)), f"ambiguous {how.split()[-1]}")
    gone = ix["obsolete"].get(folded)
    if gone:
        by = sorted(ix["replaced_by"].get(g, "") for g in gone)
        return ("", " | ".join(sorted(gone)), "obsolete only"
                + (f", replaced by {' | '.join(b for b in by if b)}" if any(by) else ""))
    return ("", "", "none")


def release_of(path: str | Path) -> str:
    """An OBO file's ``data-version``, or its ``date``, or ``unstated``.

    A term map is only as reproducible as the ontologies behind it, and those move: a label that is one
    term's today may be its synonym next release. So the release of every file goes beside the table."""
    with open(path, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("["):
                break
            for key in ("data-version: ", "date: "):
                if line.startswith(key):
                    return line[len(key):].strip()
    return "unstated"


def main(argv: list[str]) -> None:
    names_tsv, out_tsv = Path(argv[0]), Path(argv[1])
    obos = [Path(a) for a in argv[2:] if not a.startswith("prefixes=")]
    o = dict(a.split("=", 1) for a in argv[2:] if "=" in a and a.startswith("prefixes="))
    want = tuple(p for p in o.get("prefixes", "UBERON:,CL:,EFO:,BTO:,CLO:").split(",") if p)
    for p in obos:
        print(f"{p.name}: {release_of(p)}", flush=True)
    ix = merge(*[index(parse_obo(p), want) for p in obos])
    print(f"{len(ix['label']):,} labels, {len(ix['synonym']):,} exact synonyms, "
          f"{len(ix['obsolete']):,} obsolete labels, from {len(obos)} file(s)", flush=True)

    rows = [r.rstrip("\n").split("\t") for r in names_tsv.read_text().splitlines()]
    head, body = rows[0], rows[1:]
    col = {c: i for i, c in enumerate(head)}
    counts: dict = {}
    out = ["\t".join(["folded", "channels", "spellings", "term_id", "term_label", "how"])]
    for r in body:
        folded = r[col["folded"]]
        tid, label, how = match(folded, ix)
        counts[how.split(",")[0]] = counts.get(how.split(",")[0], 0) + 1
        out.append("\t".join([folded, r[col["channels"]], r[col["spellings"]], tid, label, how]))
    out_tsv.write_text("\n".join(out) + "\n")
    done = counts.get("label", 0) + counts.get("exact synonym", 0)
    chan = {h: 0 for h in counts}
    for r, line in zip(body, out[1:]):
        chan[line.split("\t")[5].split(",")[0]] = chan.get(line.split("\t")[5].split(",")[0], 0) + int(
            r[col["channels"]])
    print(f"{done:,} of {len(body):,} names matched "
          f"({sum(v for k, v in chan.items() if k in ('label', 'exact synonym')):,} of "
          f"{sum(chan.values()):,} channels)")
    for h in sorted(counts, key=lambda k: -counts[k]):
        print(f"  {h}: {counts[h]:,} names, {chan.get(h, 0):,} channels")
    print(f"wrote {out_tsv}")


if __name__ == "__main__":
    main(sys.argv[1:])
