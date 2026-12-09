"""A minimap2 whole-genome alignment (PAF with CIGARs, ``minimap2 -cx asm5 OLD.fa NEW.fa``: the old assembly as the
target, the new as the query) as an ``<old>To<New>`` chain file for ``--chain`` of the store scripts.

    uv run python scripts/kron_dna/paf_to_chain.py ALIGNMENT.paf[.gz] OUT.over.chain.gz [--min-mapq 5] [--min-block 1000]

Writes the chain (longest alignment first) and ``OUT.json``: what was kept and left out, and how much of the new
assembly the chain covers, in all and inverted (``kron_dna.prep.lift``).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import typer

from kron_dna.prep.lift import ChainMap, paf_to_chain


def main(paf: Path, out: Path, min_mapq: int = 5, min_block: int = 1000) -> None:
    with (gzip.open if str(paf).endswith(".gz") else open)(paf, "rt") as f:
        text, counts = paf_to_chain(f, min_mapq, min_block)
    out.parent.mkdir(parents=True, exist_ok=True)
    with (gzip.open if str(out).endswith(".gz") else open)(out, "wt") as f:
        f.write(text)
    m = ChainMap(out)
    total = sum(m.sizes.values())
    note = dict(paf=paf.name, min_mapq=min_mapq, min_block=min_block, **counts, new_bases_in_aligned_sequences=total,
                covered_bases=int(m.covered_bases), inverted_bases=int(m.inverted_bases),
                covered_share=m.covered_bases / max(total, 1))
    Path(str(out) + ".json").write_text(json.dumps(note, indent=1))
    typer.echo(f"wrote {out}: {note}")


if __name__ == "__main__":
    typer.run(main)
