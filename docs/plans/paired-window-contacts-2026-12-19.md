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
  NaN where the separation is past `diagonals`, where either cell is masked, or where the two windows are on
  different chromosomes.

**This needs no new data and no new file format** — it is a different read of the same `contacts.f16`. The
`_span` helper already gives the first cell and count for a window; the pair reader calls it twice and checks
both spans land on the same chromosome.

**Indexing is per cell, not per window** (astra, 651962000). The store holds only `b >= a`, and my first
draft said to put the lower window first — **which fails whenever the two windows overlap**, since then a
cell of the earlier window can sit above a cell of the later one. Take the absolute chromosome-bin id of
each endpoint from `_span` and read `m[min(a, b), abs(b - a)]` elementwise over the rectangle, returning the
result in the caller's order. **Test: reversing the two windows transposes the rectangle, missing values
included.**

### 2. The head reads two windows

`ContactHead` builds pairs inside one window with an `unfold`, which assumes the second cell is `d` ahead in
the same sequence. A cross-window head takes the left features from window A and the right from window B and
needs **the true separation in cells** for the distance embedding, which is no longer the index difference:
it is `(start_b - start_a) / cell + (j - i)`.

Proposed `ContactPairHead(d_model, width, reach, tracks)`, reusing `inp`, `left`, `right`, `out` unchanged so
a within-window head's weights transfer, with `forward(core_a, cells_a, core_b, cells_b, offset_cells)`
returning `[B, C_a, C_b, tracks]`.

**The embedding's bounds are a real hazard, not a detail** (astra, 651962000). With 201 diagonals the last
valid index is **200**, and a paired sampler will routinely produce separations beyond it — that is the point
of the loader. So the distance is **masked before the lookup, or clamped to 200 with the mask kept**; a bare
lookup on an out-of-range index is a crash at best and a silently wrong embedding at worst. Tests: exactly
20 Mb, one bin beyond it, unaligned starts, and a sample where every pair is masked.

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

**The result past 1 Mb is reported on its own** (astra, 651962000). A paired run also sees pairs inside the
ordinary context, where the single-window path already works, and pooling those into one number would let
them carry the headline for a loader whose entire reason to exist is the range beyond them.

## The screen has been run, and it passes (2026-12-19 05:30, job 6937289)

`results/contact-partner-probe.md` in the paper repo. On 20,074 held-out cell pairs more than 1 Mb apart,
one map (`intact-gm12878-100kb`), frozen trunk, ranking at a fixed separation:

| | additive | **interaction** | shuffled partner |
|---|---|---|---|
| past 1 Mb | 0.6266 | **0.6735** | 0.5309 |

The interaction model beats both, in every band out to 20 Mb, which is the condition for building the head.

**Two things this changes in the plan below.**

1. **The head's baseline is the additive model, not chance.** 0.627 of the 0.674 is available without any
   interaction between the two ends: most of what is predictable is per-cell propensity. A cross-window head
   that scores 0.65 would be worse than a linear probe on one end at a time.
2. **The measure to build against is "pick the partner", not "score the pair"** (astra, 652005145). The
   ranking above compares two pairs whose A cells differ, so A's own propensity helps it. Holding A fixed and
   giving it its true partner against a decoy at the same separation removes that, and is the question a
   loader has to answer to be worth anything. It is measured in the same script and reported beside the rest.

## What I would check before building any of it

1. **Does the trunk's representation of a window carry anything about a partner 10 Mb away?** The cheapest
   test needs no loader: it runs on the pooled cell states already cached.

   **But the obvious form of it is unsound, and my first draft got this wrong** (astra, 651962000). A linear
   probe on the *concatenation* of two windows' states is **additive** — it computes `w_a·x_a + w_b·x_b` and
   can represent no interaction between the two sides at all. A contact between A and B *is* an interaction,
   so such a probe cannot detect one, and **a null result from it would be no reason whatever to drop the
   paired test.** I had written that it would be.

   The sound form compares three things on the same held-out pairs:
   - an **additive** probe (the one above), which says what each side predicts alone;
   - a **symmetric interaction** probe — products of the two sides' features, the form the head itself uses —
     which is what can carry a partner effect;
   - a **distance-matched partner shuffle**: the same cell against a different partner at the same
     separation, as the null that neither probe can beat by knowing distance.

   Only the interaction probe beating both the additive one and the shuffle is evidence for the idea.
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
