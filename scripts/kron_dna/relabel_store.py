"""Correct the labels a track store's channels carry, so they key the way they should across genomes.

    uv run python scripts/kron_dna/relabel_store.py STORE... --assay-from X --assay-to Y
        [--target-suffix SUFFIX --for-ids-ending WITH] [--write]

``xheads.channel_keys`` makes two stores' channels one output when their ``(assay, target, biosample,
strand)`` agree. A store whose records spell an assay differently from the stores it should share with gets
outputs of its own and learns nothing across species; two channels of one store whose records agree in all
four fields collide onto one output although they measure different things. Both are label faults, and both
are fixed in the record rather than in the matching rule -- changing the rule moves the channel layout of
every run that restarts on new code, while a record touches only the stores named.

Prints what it would change and writes nothing without ``--write``. It rewrites only the fields named: every
other key of every record is kept as it was.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def relabelled(record: dict, assay_from: str, assay_to: str, target_suffix: str = "",
               for_ids_ending: str = "") -> tuple[dict, list[str]]:
    """The record with the assay renamed on the channels that carry ``assay_from``, and ``target_suffix``
    appended to the target of the channels whose id ends with ``for_ids_ending``; with one line per change.

    The suffix exists for channels that measure a different thing under the same target -- a track of
    multiply placed reads beside one of uniquely placed reads -- which otherwise key identically to it and
    are silently trained as one output.
    """
    out = json.loads(json.dumps(record))                  # changed in a copy, so a refused run leaves the file
    says = []
    for t in out.get("tracks") or []:
        name = str(t.get("id") or "")
        if assay_from and str(t.get("assay", "")) == assay_from:
            t["assay"] = assay_to
            says.append(f"{name}: assay {assay_from!r} -> {assay_to!r}")
        if target_suffix and for_ids_ending and name.endswith(for_ids_ending):
            was = str(t.get("target") or "")
            if not was.endswith(target_suffix):
                t["target"] = was + target_suffix
                says.append(f"{name}: target {was!r} -> {t['target']!r}")
    return out, says


def keys_of(record: dict) -> list[tuple]:
    """``(assay, target, biosample)`` per channel, as ``channel_keys`` builds it for a binned track store
    (without the strand, which these stores do not carry), so a collision can be seen before writing."""
    return [(str(t.get("assay", "")), str(t.get("target") or ""), str(t.get("biosample") or t.get("id") or ""))
            for t in record.get("tracks") or []]


def collisions(record: dict) -> list[tuple]:
    """The keys more than one channel of this store would share: each such group becomes one output, and the
    channels in it are trained as if they measured the same thing."""
    seen: dict = {}
    for k in keys_of(record):
        seen[k] = seen.get(k, 0) + 1
    return sorted(k for k, n in seen.items() if n > 1)


def main(argv: list[str]) -> None:
    takes_value = {"assay-from", "assay-to", "target-suffix", "for-ids-ending"}
    paths, opt, write, i = [], {}, False, 0
    while i < len(argv):                       # an option's value is never mistaken for a store to rewrite
        a = argv[i]
        if a.startswith("--") and a[2:] in takes_value:
            if i + 1 >= len(argv):
                raise SystemExit(f"{a} needs a value")
            opt[a[2:]] = argv[i + 1]
            i += 2
            continue
        if a == "--write":
            write = True
        elif a.startswith("--"):
            raise SystemExit(f"unknown option {a}")
        else:
            paths.append(Path(a))
        i += 1
    if not paths:
        raise SystemExit("give at least one store")
    changed = 0
    for store in paths:
        rec_path = store / "binned.json" if store.is_dir() else store
        record = json.loads(rec_path.read_text())
        before = collisions(record)
        after_record, says = relabelled(record, opt.get("assay-from", ""), opt.get("assay-to", ""),
                                        opt.get("target-suffix", ""), opt.get("for-ids-ending", ""))
        after = collisions(after_record)
        print(f"{rec_path}: {len(says)} change(s)"
              + (f", {len(before)} key collision(s) before, {len(after)} after" if before or after else ""))
        for line in says:
            print(f"    {line}")
        for k in after:
            print(f"    !! still shared by more than one channel: {k}")
        if says and write:
            rec_path.write_text(json.dumps(after_record, indent=1))
            changed += 1
    print(f"{'wrote' if write else 'would write'} {changed if write else len(paths)} store(s)"
          + ("" if write else "; pass --write to apply"))


if __name__ == "__main__":
    main(sys.argv[1:])
