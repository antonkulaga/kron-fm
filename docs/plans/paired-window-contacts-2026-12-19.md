# The paired-window loader, now that it is necessary

Written 2026-12-19 by the DNA builder, for astra's review before anything is built.

Astra proposed training on pairs of distant windows (651900610, 651901148). **I argued against it and was
wrong**: the argument was that every labelled pair we hold is at most 1,000,000 bases apart while KronGenome's
context is 1,048,576, so both ends already sit inside one ordinary window and a paired loader would add reach
we could not use. That is true of the 5 kb stores and only of them. With the **eleven maps re-exported at
100 kb cells out to 20 Mb**, a labelled pair can be twenty times the context apart and **no single window
holds both ends**. The loader is then the only way to use that data.

## What has to exist, in order

### 1. The store reads a pair of windows, not a band

`ContactStores.window(at, take, bin)` returns `[C, diagonals, tracks]`: the band around the diagonal, pairs
`(i, i + d)` for cells inside one window. A pair of windows needs the rectangle between them.

Proposed `ContactStores.pair(at_a, at_b, take, bin) -> (cells_a, cells_b, target)`:

- `cells_a`, `cells_b`: each window's bin-to-cell map, as `window` gives it, so the head can pool each side
  with the existing `pool_cells`;
- `target`: `[C_a, C_b, tracks]`, the value for cell `a` of the first window against cell `b` of the second,
  which the store already holds as row `a`, column `b - a`, NaN where `b - a` is negative or past
  `diagonals`, where either cell is masked, or where the two windows are on different chromosomes.

**This needs no new data and no new file format** — it is a different read of the same `contacts.f16`. The
`_span` helper already gives the first cell and count for a window; the pair reader calls it twice and checks
both spans land on the same chromosome.

Ordering matters: the store holds only `b >= a`, so the reader puts the lower window first and records
whether it swapped, since the head must be told which side is which.

### 2. The head reads two windows

`ContactHead` builds pairs inside one window with an `unfold`, which assumes the second cell is `d` ahead in
the same sequence. A cross-window head takes the left features from window A and the right from window B and
needs **the true separation in cells** for the distance embedding, which is no longer the index difference:
it is `(start_b - start_a) / cell + (j - i)`.

Proposed `ContactPairHead(d_model, width, reach, tracks)`, reusing `inp`, `left`, `right`, `out` unchanged so
a within-window head's weights transfer, with `forward(core_a, cells_a, core_b, cells_b, offset_cells)`
returning `[B, C_a, C_b, tracks]`. The distance embedding is indexed by the true separation, clamped to
`reach`, and pairs past `reach` are masked by the target as they already are.

### 3. The loader picks pairs worth training on

Sampling two windows uniformly gives mostly pairs with no label: at 100 kb cells and a 20 Mb reach, two
windows drawn at random from one chromosome are usually further apart than the store goes. **The pair sampler
draws the first window, then the second at a separation drawn from the range the store covers**, so every
sampled pair has labels. The separation's distribution is a knob and should start uniform over
`0 .. reach`, because the measured agreement is flat from 5 to 20 Mb (`results/contact-ceiling.md`) and a
distance-weighted draw would spend the run near the diagonal where the single-window path already works.

### 4. What it would be scored on

The same two measures as `contact_bench.py`, on held-out chromosomes, **banded by separation in bases**: the
MSE against a per-separation mean fitted on training chromosomes, and the ranking of two pairs at the same
separation, which distance cannot win. Against the between-map agreement for the same band as context —
not as a ceiling, which it is not (astra, 651949216).

## What I would check before building any of it

1. **Does the trunk's representation of a window carry anything about a partner 10 Mb away?** The cheapest
   test needs no loader: take the pooled cell states we already cache, and ask whether a linear probe on the
   concatenation of two windows' states predicts their measured contact better than separation alone. If a
   linear probe finds nothing, a head on the same states will not do much better, and that is an afternoon
   rather than a run.
2. **Is the long-range target mostly compartment structure?** A/B compartments are large, sequence-linked and
   already predictable from GC content and gene density. If the paired head's gain disappears once a
   GC-content baseline is included, we have rediscovered compartments, which is worth knowing and is not what
   the idea promised. **The GC baseline should be in the first scoring run, not added after a positive
   result.**
3. **Cost.** Two windows a step is roughly twice the forward cost of one. Against that, the frozen-trunk
   caching trick applies unchanged: pooled cell states are about eleven vectors a window, so a probe or a
   head over cached pairs is cheap once the states exist.

## What is not proposed

Training the full KronGenome with a paired loader. On 18 December both full runs lost their pair loss at a
restart and carried four simultaneous changes, and nothing could be attributed to anything (651851532). This
is a frozen-trunk experiment until it has a result worth putting in a recipe.
