"""How much of a contact map any sequence model could predict: what the maps agree on, at a fixed separation.

    uv run python scripts/kron_dna/contact_agreement.py CONTIGS STORES.txt OUT.json [chroms=chr8,chr9] ...

Two contact maps of different biosamples agree only on what is shared between them. That shared part is what a
model reading DNA alone has the best chance at, since the DNA is the same in both; what they disagree about is
either biosample-specific biology or measurement noise, and the correlation cannot tell those two apart.

**This is not a hard ceiling on a predictor** (astra, 651942453, correcting an earlier draft of this). Our
contact head has one channel per map, so it is free to predict biosample-specific contacts and could in
principle beat the between-map agreement. What the measure does establish is the other direction, which is the
one that decides whether an experiment is worth running: **where two maps agree, reproducible structure exists
for a model to find; where they agree on nothing, there is either nothing shared or something a sequence model
would have to invent per biosample.** A band at +0.03 is a band to be suspicious of, not one proved hopeless.

Per band of diagonals, the mean Pearson correlation over pairs of maps between their targets along that
diagonal, across the cells of a held-out window. **The separation is held fixed inside each correlation**, so
the shared decay with distance cannot inflate it -- that is the whole point, and it is what makes the number a
statement about shared structure rather than a restatement of the distance law.

Read it beside `contact_bench.py`, which scores a head on one map at a time: a head far below this has shared
structure left to find, and a band where the maps agree on nothing is a band to check before spending a run on
it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl


def by_pair_on(target: np.ndarray, lo: int, hi: int, min_cells: int = 20
               ) -> tuple[np.ndarray, np.ndarray]:
    """Per pair of maps (a, b) in order: the mean correlation over the band's diagonals, and the share of the
    pair's values that are a measured zero -- how thin the two maps are where they are being compared.

    This is what tells sampling from biology (astra, 651944149): pooling both reduces sampling noise and
    averages away real fine-scale differences, and the pooled-against-fine numbers alone cannot say which. If
    the fine-scale disagreement is sampling, **the pairs with fewer zeros must agree more**; if it is biology,
    their depth should not matter.
    """
    k = target.shape[2]
    agree = np.full((k, k), np.nan)
    zeros = np.full((k, k), np.nan)
    for a in range(k):
        for b in range(a + 1, k):
            r, z, n = [], 0, 0
            for d in range(lo, min(hi, target.shape[1])):
                v = target[:, d, :]
                m = ~np.isnan(v[:, a]) & ~np.isnan(v[:, b])
                if int(m.sum()) < min_cells:
                    continue
                x, y = v[m, a], v[m, b]
                z += int((x == 0).sum() + (y == 0).sum())
                n += 2 * int(m.sum())
                if x.std() > 0 and y.std() > 0:
                    r.append(float(np.corrcoef(x, y)[0, 1]))
            if n:                        # the depth is recorded whenever the band had cells to compare, even
                zeros[a, b] = zeros[b, a] = z / n     # when neither map varied enough to correlate: a pair too
            if r:                                     # thin to score is the most important one for this test
                agree[a, b] = agree[b, a] = float(np.mean(r))
    return agree, zeros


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


def bands_in_bases(edges_bases: list[int], cell: int, diagonals: int) -> list[tuple[int, int]]:
    """Bands given as separations in bases, turned into this store's diagonals. **This is how two stores of
    different cell sizes are compared**: the same separations on both, so the difference between them is
    pooling and not distance (astra, 651942453). A band narrower than one cell, or past the store's reach, is
    dropped rather than silently widened, so a store that cannot answer a band says nothing about it."""
    out = []
    for lo, hi in zip(edges_bases[:-1], edges_bases[1:]):
        a, b = int(np.ceil(lo / cell)), int(np.floor(hi / cell)) + 1
        a = max(a, 1)
        if b > diagonals:
            b = diagonals
        if b - a >= 1 and a < diagonals:
            out.append((a, b))
    return out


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

    if "bands_bases" in opts:
        edges = [int(x) for x in opts["bands_bases"].split(",")]
        chosen = bands_in_bases(edges, stores.cell, stores.diagonals)
        print(f"bands given in bases, so two cell sizes are compared over the same separations: {edges}")
    else:
        chosen = bands_of(stores.diagonals, bands)

    rows = []
    for lo, hi in chosen:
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
             "correlation, so the shared distance decay cannot inflate it. It measures the structure two "
             "biosamples share, which is where a model reading DNA alone has the best chance; it is not a "
             "hard ceiling, since a head with one channel per map may predict what they do not share."),
        indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
