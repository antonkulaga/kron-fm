# A contact head on the existing window

Written 2026-12-19 by the DNA builder, after Anton asked (Zulip 651900345, 651902489) whether the model can be
taught that distant pieces of DNA interact, and astra proposed a paired-window loader (651900610, 651901148).
This is the specification for the smaller experiment that answers the same question, with the facts it rests on.

## Corrections, 2026-12-19, the first two from astra's review

**1. A contact head already exists.** `src/kron_dna/contacts.py` defines `ContactStores`, `pool_cells`,
`ContactHead`, `ContactProfileHead`, `contact_target`, `contact_loss` and `contact_correlation`, with
`tests/test_kron_dna_contacts.py` beside it. This plan was written as though the head had to be built. What is
actually missing is not the head but its place in a recipe. Read everything below as a specification for **how
to run and score what exists**, not for what to write.

**3. A contact head is already trained, and this plan's "no run trains it" was wrong** (astra, 651912640;
checked against the run itself). The 8 December 32 bp run (job 6792655,
`scratch32f-h50-s3.sbatch`) carries `--contact-stores` over **116 maps** at `--contact-weight 0.5`, and its log
reports `contact head: train MSE 0.2432 over 306 micro-batches` at about step 100k. The last kept checkpoint is
`checkpoint-step115000.pt`.

**That number is not yet a result, in either direction.** It is a *training* MSE on `log1p(observed / expected)`
with no reference beside it, which is the same fault as reporting the CRISPRi baselines without an interval. The
loss is also flat from step 89k to 100k (0.2398-0.2472, no trend), which is what a head that has stopped learning
and a head that learned a lookup table both look like. So the first measurement is **the reference, not the
model**: `scripts/kron_dna/contact_null.py` scores two predictors that use no model at all on held-out chr8/9 --
one constant, one the mean of the target at each separation, fitted on chr1-3 -- with a paired bootstrap over
windows. **A head that does not beat the distance null has learned nothing a lookup table does not hold.** Only
then is it worth spending the card on scoring the checkpoint itself.

**2. The 1 Mb limit is ours, not the data's.** `prep_hic.py` takes `--reach`, and 1,000,000 is only its
default; the 122 source `.hic` files are still on disk (479 GB in the build scratch). Passing 1 Mb is a
re-export, not a fetch — no download and no licence question. The real obstacle at long range is sparsity: at
5 Mb separation, `observed / expected` in 5 kb bins is mostly empty cells, and `prep_hic.py` already refuses
with "too sparse for this cell size and reach". **Proposal: re-export at 25 kb bins out to 5 Mb** — 201
diagonals, the same storage as today's 5 kb 1 Mb maps — and keep both, since near and far want different
resolutions. The statement below that "past 1 Mb there is no label" is true only of what we have prepared.

## The long-range stores exist, 2026-12-19 02:45 CET

**Eleven human maps are now exported at 100 kb cells out to 20 Mb**, beside their 5 kb ones, nothing
overwritten: `intact-{gm12878,hct116,hepg2,imr90,k562,mcf7}-100kb` and
`microc-{h1,h1-definitive-endoderm,hela-s3,hffc6,wtc-11}-100kb` under `contacts/hg38/`. They are the deepest
maps we hold, which is the right subset for a long-range question.

**Only eleven, and that is the whole story of the re-export.** The 122 `.hic` files on disk are not the 116
the stores were built from: the deep intact and micro-C files were kept, the ENCODE Hi-C files were deleted
after their 5 kb stores were written. Re-exporting those 105 means downloading **4.27 TB** again (median
37.7 GB a file), which is not a thing to start without the person's word. A 5 kb store cannot be pooled up to
a longer reach either — it holds 1 Mb and the reach has to come from the `.hic`.

**Quality control, all eleven:** 30,321 cells each, 201 diagonals, 100 kb bins, 20 Mb reach, every value
finite, median `observed / expected` 0.75–0.92. `microc-hela-s3` is the one to watch: 28.7% of its values are
a measured zero against 1.8–7.4% for the others, so it is far thinner than its neighbours.

**Validated against the store it replaces at long range,** which is the test that the new export reads the
same data. Pooling the 5 kb values of `intact-k562` chr8 into 100 kb blocks and correlating with the 100 kb
store at the same separation:

| Separation | Pearson, pooled 5 kb against 100 kb |
|---|---|
| 0.1 Mb | 0.734 |
| 0.2 Mb | 0.768 |
| 0.5 Mb | 0.875 |

Rising with separation is the right shape: at short range the 100 kb cell blurs structure the 5 kb one
resolves, and the two converge as the structure coarsens.

### Two traps for whoever trains on these

1. **`ContactStores` refuses a mixed set.** It takes the cell size and diagonal count from the first store and
   raises on any store that disagrees, so the 100 kb maps are their own `--contact-stores` list, never
   appended to the 5 kb one.
2. **A 5 kb head and a 100 kb head have the same shape and different meanings.** `contact_reach` is
   `cstores.diagonals`, which is 201 either way, so a checkpoint's contact head will load into a run on the
   other store without complaint and silently predict the wrong separations. Resuming across cell sizes needs
   the head dropped, not grown.

## Why not the paired-window loader, yet

Checked in `data/interim/contacts`: **207 human maps and 37 mouse maps, every one 5 kb bins, every one reaching
1 Mb**, values stored as `observed / expected of normalised counts`, 201 diagonals (`d = 0 … 200`).

Every pair we hold a label for is therefore at most 1,000,000 bases apart, and KronGenome's context is
1,048,576. **Both bins of every labelled pair already sit inside one ordinary window.** A two-window loader
would add reach we do not need and cannot use: past 1 Mb there is no label at all, so the 5 Mb case cannot be
trained or scored from anything on disk. That is a data limit, not a modelling one, and it is the honest answer
to the question as asked.

The paired loader becomes necessary the day we hold contacts past 1 Mb. Keep the design; do not build it now.

## What the head predicts

For one window, the window's own contact matrix as the maps store it: for each 5 kb bin `i` of the window and
each offset `d`, the `observed / expected` value of the pair `(i, i + d)`, in the map of the biosample the
channel names. One channel per contact map, as track heads have one channel per experiment.

## The grid, which does not line up by itself

**5,000 divides neither 2^20 nor 2^17.** Contact bins sit on a 5 kb grid and our windows on powers of two, so a
window does not contain a whole number of bins and does not start on a bin boundary. This is the same defect
that stopped the first wide-benchmark run on the 32-base store grid, and it must be built in rather than found
in a log: **the head's windows are snapped to a 5 kb boundary and span a whole number of bins**, with the
snapped start, the bin count and the leftover bases recorded beside the predictions.

Aligned that way:

| Window | Whole 5 kb bins | Offsets | Largest separation in window | Limit |
|---|---|---|---|---|
| KronGenome, 1,048,576 b | 209 (1,045,000 b) | 0–208 | 1,040,000 | the map's 201 diagonals, so **1,000,000** |
| JEPA / benchmark, 131,072 b | 26 (130,000 b) | 0–25 | **125,000** | the window |

So a KronGenome window can score every diagonal we hold; a 131,072-base window reaches an eighth of the
labelled range, which is the figure to quote whenever the JEPA is the model under test.

## The controls, without which a score means nothing

Contact frequency falls steeply with distance, and a model that learns only that near things touch will score
well. The stored values are already `observed / expected`, which divides out the **mean** at each distance —
**and nothing else**. The fraction of zeros and the variance both remain distance-dependent (astra, 651904898),
so a model can still win on distance through them. Therefore:

1. **The distance-matched comparison stays**: given two candidate partners at the same offset from one bin, does
   the model rank the stronger measured contact first? This is the headline measure, not the raw correlation.
2. **Report the zero fraction and the variance per offset** beside any score, so a reader can see what the
   normalisation left behind.
3. **Report the in-window range** of whatever model is scored, never "1 Mb" as a blanket claim.

## How it is run, and why not bolted onto a training model

On a frozen trunk, or in a short run of its own. On 18 December both full runs lost their pair loss at a restart
and carried four simultaneous changes, and nothing could be attributed to anything (Zulip 651851532). A head
added to a running model would repeat that. The experiment is cheap enough not to need the shortcut.

## What would make it worth keeping

Predicting contacts is not what we are scored on. The optimistic case is that enhancer–promoter contact is the
mechanism behind distal regulation, so a trunk that represents it should predict distal effects better; the
pessimistic case is that `observed / expected` at 5 kb is largely CTCF and cohesin loop anatomy, already readable
from CTCF motifs and their orientation, in which case our track, variant and gene scores barely move. **The two
are told apart by whether the gain appears on distal variant effects and not only on contacts**, which is the
measurement to make before this earns a place in the recipe.

## Also on disk and unused

The mouse maps (37, same 5 kb bins and 1 Mb reach) give a cross-species check at no cost, and are the only
non-human contact data we hold.
