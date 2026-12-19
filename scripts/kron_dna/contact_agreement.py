"""How much of a contact map any sequence model could predict: what the maps agree on, at a fixed separation.

    uv run python scripts/kron_dna/contact_agreement.py CONTIGS STORES.txt OUT.json [chroms=chr8,chr9] ...

A model reads DNA. Whatever two contact maps of different biosamples disagree about at one place is either
biology the DNA does not carry on its own or measurement noise, and either way a sequence model cannot predict
it. So the agreement **between** maps is a ceiling on the agreement between any such model and one map.

Per band of diagonals, the mean Pearson correlation over pairs of maps between their targets along that
diagonal, across the cells of a held-out window. **The separation is held fixed inside each correlation**, so
the shared decay with distance cannot inflate it -- that is the whole point, and it is what makes the number a
ceiling rather than a restatement of the distance law.

Read it beside `contact_bench.py`: a head whose ranking is far below this has room to improve, one that sits
near it has learned what the data can teach, and a band where the maps agree on nothing is a band where no
training run will help.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl


def correlations_on(target: np.ndarray, lo: int, hi: int, min_cells: int = 20) -> np.ndarray:
    """Every pair of maps' Pearson correlation on one window's diagonals ``lo .. hi - 1``: the values along one
    diagonal, across cells, of map a against map b, pooled over the diagonals of the band. A diagonal with fewer
    than ``min_cells`` usable cells, or with no spread in either map, gives nothing."""
    out = []
    k = target.shape[2]
    for d in range(lo, min(hi, target.shape[1])):
        v = target[:, d, :]                                           # [cells, maps]
        ok = ~np.isnan(v)
        for a in range(k):
            for b in range(a + 1, k):
                m = ok[:, a] & ok[:, b]
                if int(m.sum()) < min_cells:
                    continue
                x, y = v[m, a], v[m, b]
                if x.std() == 0 or y.std() == 0:
                    continue
                out.append(float(np.corrcoef(x, y)[0, 1]))
    return np.asarray(out, dtype=np.float64)


def bands_of(diagonals: int, count: int) -> list[tuple[int, int]]:
    """``count`` bands of equal width over the diagonals, the first starting at 1 -- diagonal 0 is a cell with
    itself, which every map agrees on trivially."""
    edges = np.linspace(1, diagonals, count + 1).astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def main(argv: list[str]) -> None:
    contigs_path, stores_file, out_json = Path(argv[0]), Path(argv[1]), Path(argv[2])
    opts = dict(a.split("=", 1) for a in argv[3:] if "=" in a)
    chroms = opts.get("chroms", "chr8,chr9").split(",")
    take, bin = int(opts.get("take", 1 << 20)), int(opts.get("bin", 128))
    count, seed = int(opts.get("windows", 8)), int(opts.get("seed", 0))
    bands = int(opts.get("bands", 8))

    here = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(here / "src"))
    sys.path.insert(0, str(here / "scripts" / "kron_dna"))
    from kron_dna.contacts import ContactStores                                  # noqa: E402
    import contact_null as CN                                                    # noqa: E402

    contigs = pl.read_parquet(contigs_path)
    stores = ContactStores([Path(l.strip()) for l in open(stores_file) if l.strip()], contigs)
    reach = stores.cell * (stores.diagonals - 1)
    print(f"{len(stores.names)} maps, {stores.cell:,}-base cells, {stores.diagonals} diagonals "
          f"(reach {reach:,} bases), {len(stores.names) * (len(stores.names) - 1) // 2} map pairs")
    if take < stores.cell * 4:
        raise SystemExit(f"a window of {take:,} bases holds too few {stores.cell:,}-base cells to correlate")

    targets = CN.targets_of(stores, CN.windows_on(contigs, chroms, take, count, seed), take, bin)
    print(f"{len(targets)} held-out windows ({','.join(chroms)})")

    rows = []
    for lo, hi in bands_of(stores.diagonals, bands):
        r = np.concatenate([correlations_on(t, lo, hi) for t in targets]) if targets else np.asarray([])
        rows.append(dict(first_offset=lo, last_offset=hi - 1,
                         first_bases=lo * stores.cell, last_bases=(hi - 1) * stores.cell,
                         map_pairs_scored=int(r.size),
                         agreement=float(r.mean()) if r.size else float("nan"),
                         agreement_median=float(np.median(r)) if r.size else float("nan")))
        print(f"  offsets {lo:3d}-{hi - 1:3d} = {lo * stores.cell / 1e6:6.2f}-{(hi - 1) * stores.cell / 1e6:6.2f} Mb "
              f"apart: maps agree {rows[-1]['agreement']:+.3f} (median {rows[-1]['agreement_median']:+.3f}) "
              f"over {r.size:,} map pairs")

    out_json.write_text(json.dumps(dict(
        maps=len(stores.names), names=stores.names, cell=stores.cell, diagonals=stores.diagonals, reach=reach,
        held_out_chroms=chroms, windows=len(targets), take=take, bands=rows,
        note="Pearson between two maps' targets along one diagonal across the cells of a window, pooled over "
             "the diagonals of a band and over window and map pairs. The separation is fixed inside each "
             "correlation, so the shared distance decay cannot inflate it. This is a ceiling on what a model "
             "reading DNA alone can agree with one map about."), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
