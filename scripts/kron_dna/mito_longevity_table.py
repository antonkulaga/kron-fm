"""One row per MitoAge species with its sequence in the mitochondrial store: where it lies, lifespan, base composition.

    uv run python scripts/kron_dna/mito_longevity_table.py OUT.tsv [--store mito] [--species species.parquet]

For the mitochondrial longevity comparison (Anton, 20 Dec 2026): a species' maximum lifespan against what a model
reads from its whole mitogenome, with plain base composition as the baseline a model has to beat. The join is by
MitoAge's RefSeq accession with its version, exact; a species whose accession the store lacks is counted and left
out. Retired MitoAge records are left out.

Columns: mitoage_id, scientific_name, common_name, class, order, family, max_longevity_years, lifespan_quality,
adult_weight_g, record_status, ncbi_species_taxid, accession, offset (the sequence's first base in the store's
``bases.u8``), length, code (genetic code table), circular, held_out (the store's own flag), a, c, g, t, n
(counts), gc (of A, C, G, T), gc_skew ((G - C) / (G + C)) and at_skew ((A - T) / (A + T)).

**The skews are of the deposited strand.** A record gives one strand, and which one is the depositor's choice, so
a skew compares species only where the records follow one convention; ``gc`` does not depend on the strand.
``OUT.json`` beside the table: the counts, and the inputs with their md5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path


def composition(codes) -> dict:
    """Counts of the store's base codes (0..3 = A, C, G, T; 4 and over = N) and the three ratios; a ratio whose
    denominator is zero is None."""
    import numpy as np

    n = np.bincount(np.minimum(np.asarray(codes, dtype=np.uint8), 4), minlength=5)
    a, c, g, t = (int(x) for x in n[:4])
    ratio = lambda x, y: None if y == 0 else round(x / y, 6)            # noqa: E731
    return dict(a=a, c=c, g=g, t=t, n=int(n[4]), gc=ratio(g + c, a + c + g + t), gc_skew=ratio(g - c, g + c),
                at_skew=ratio(a - t, a + t))


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path(os.environ.get("KRON_FM_DATA", "data")))
    p.add_argument("--store", default="mito")
    p.add_argument("--species", type=Path, default=None)
    a = p.parse_args()
    import numpy as np
    import polars as pl

    store_dir = a.data / "interim" / "genome" / a.store
    species = a.species or a.data / "input" / "mitoage" / "species.parquet"
    store = pl.read_parquet(store_dir / "contigs.parquet").select("chrom", "start", "end", "offset", "code", "circular",
                                                                  "held_out")
    bases = np.memmap(store_dir / "bases.u8", dtype=np.uint8, mode="r")
    sp = pl.read_parquet(species)
    live = sp.filter(pl.col("record_status") != "retired")
    t = (live.select(pl.col("id").alias("mitoage_id"), "scientific_name", "common_name", "class", "order", "family",
                     "max_longevity_years", "lifespan_quality", "adult_weight_g", "record_status", "ncbi_species_taxid",
                     pl.col("refseq").alias("accession"))
         .join(store, left_on="accession", right_on="chrom", how="inner")
         .with_columns(length=pl.col("end") - pl.col("start")).drop("start", "end"))
    comp = [composition(bases[o:o + n]) for o, n in zip(t["offset"].to_list(), t["length"].to_list())]
    t = pl.concat([t, pl.DataFrame(comp)], how="horizontal").sort("class", "order", "scientific_name")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.write_csv(a.out, separator="\t")
    summary = {
        "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "store": str(store_dir),
        "store_contigs_md5": md5(store_dir / "contigs.parquet"), "species": str(species), "species_md5": md5(species),
        "mitoage_species": sp.height, "retired_left_out": sp.height - live.height,
        "without_their_accession_in_the_store": live.height - t.height, "rows": t.height,
        "with_adult_weight": t.filter(pl.col("adult_weight_g").is_not_null()).height,
        "held_out": int(t["held_out"].sum()),
        "by_class": dict(t.group_by("class").len().sort("len", descending=True).head(12).iter_rows()),
        "records_with_n": t.filter(pl.col("n") > 0).height,
    }
    a.out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
