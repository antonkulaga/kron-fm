# KronLSTM inspection of the kron-ppg encoders, 2026-12-14

**Each head of the released PPG encoder uses about half of its 64 output directions. Of its 24 heads, six carry
most of the prediction, and the slow-memory heads are kept but barely used.** This is the inspection promised in
#kron-fm > brainstorming (the KronLSTM paper's methods, arXiv 2610.26834), run on the encoder behind the
GlucoPhone wrist-age model (`c1p`, permissive sources only) and on `c1` (the same recipe with five more sources),
with no training.

Script: `scripts/kron_ppg_inspect_heads.py`. Data: 944 held-out windows of 30 s from the pretraining's
subject-level val split, about 170 from each permissive source (UTSA-PPG has 94). The split is a hash of each
subject's id, so no window was seen in training by either model. One run on a 2080 Ti took 4 minutes. The
loss is the pretraining's held-out next-patch loss: the mean L1 error over the next 1 s, in scaled units, where
**lower is better**. Baselines: `c1p` 0.3269, `c1` 0.3226. A rerun gives the same loss to five digits.

## 1. Half of each head's output directions can go

Removing a head's 32 weakest output directions (of 64, by the SVD of its slice of `o_proj`) costs almost
nothing. In the heads that matter, removing 32 random directions costs 10 to 60 times more.

| Model | Head | Head muted (↓ better) | Weakest 32 removed | Random 32 removed (mean of 3) |
|---|---|---|---|---|
| c1p | layer 0, head 0 | +0.0885 | +0.0003 | +0.0191 |
| c1p | layer 5, head 2 | +0.0587 | +0.0017 | +0.0266 |
| c1p | layer 1, head 0 | +0.0245 | +0.0008 | +0.0096 |
| c1 | layer 0, head 0 | +0.1085 | +0.0008 | +0.0345 |
| c1 | layer 5, head 2 | +0.0447 | +0.0024 | +0.0257 |

Over all 24 heads of `c1p`, removing the weakest 32 costs at most +0.0017 (median +0.0002). The random draws
spread by about 0.0008. The weight spectra say the same thing more weakly. The effective rank of a head's output
projection is 26 to 46 of 64. Keeping 99 % of the squared weight still needs 50 to 60 directions, because the
tail is flat, so the 99 % count overstates what a head uses. This counts each head's output directions only. It
does not predict how well a model trained at width 32 would do.

## 2. A few heads do the work

| Layer muted (c1p) | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Loss change (↓ better) | +0.087 | +0.037 | +0.013 | +0.012 | +0.031 | +0.083 |

The first and last layers carry most of the mixing, and the middle two the least. Within layers, two heads
dominate: layer 0 head 0 and layer 5 head 2. **Muting layer 5 head 0 costs +0.0001 in both models**: it is
retained but unused.

## 3. Memory: most heads remember a few seconds; the slow ones are barely used

Two measures per head, on real PPG. The first is the decay's timescale −1/g, in seconds: the median, and the
slow channels' 90th percentile. The second follows one association k₀v₀ᵀ written at a step and asks how much of
it a read with the same key finds later. It is reported under decay alone and under the full recurrence, which
adds the erase that later writes make. These are equation 5's two terms, computed with the vendored naive
recurrence in float64 on the gates the trained layer produced, over 64 windows.

| c1p head | Decay timescale (median / slow 90th pct) | Left after 6 s: decay alone / full | Left after 24 s: decay alone / full | Head muted (↓ better) |
|---|---|---|---|---|
| layer 3, head 1 | 404 s / 11,053 s | 0.81 / 0.52 | 0.63 / 0.32 | +0.0006 |
| layer 3, head 2 | 94 s / 2,226 s | 0.71 / 0.29 | 0.55 / 0.19 | +0.0009 |
| layer 2, head 3 | 32 s / 677 s | 0.47 / 0.22 | 0.39 / 0.15 | +0.0004 |
| layer 4, head 1 | 11 s / 179 s | 0.52 / 0.24 | 0.33 / 0.12 | +0.0004 |
| layer 5, head 0 | 13 s / 276 s | 0.45 / 0.28 | 0.26 / 0.13 | +0.0001 |
| layer 0, head 0 (most used) | 1.9 s / 22 s | 0.04 / 0.02 | 0.005 / 0.001 | +0.0885 |
| layer 5, head 2 (2nd most used) | 4.2 s / 26 s | 0.20 / 0.07 | 0.06 / 0.02 | +0.0587 |

- **Most heads forget within a few seconds**: the median decay timescale is 1 to 7 s in 19 of 24 heads, about one
  to five heartbeats.
- **The five slow heads (11 to 400 s) lose half or more of what decay leaves to overwriting by later writes.** In the
  fast heads, decay alone accounts for most of the loss.
- **The slow heads matter least**: muting any one of them costs at most +0.0009. That fits the objective, which
  predicts only the next second. Whether they carry what the age head reads (a person-level, slow property) is
  not measured here.
- The app recipe zeroes the recurrent state at every 30 s window, so in the app no head's memory reaches past
  30 s anyway.

## 4. c1 and c1p have the same structure

The same heads are slow in both models: layer 3 heads 1 and 2 at about 400 s and 92 s, then layer 2 head 3,
layer 4 head 1 and layer 5 head 0. The same heads dominate, and the same head is unused. Both were trained from
seed 0, which draws the same initial decay rates (`A_log`, `dt_bias`). The head roles therefore follow the
initialisation more than the five extra sources. A second seed would tell.

## What it suggests (not run)

1. **Age-head ablation.** Mute each slow head and the unused layer 5 head 0, refit the wrist ridge head, and
   read the Aurora and DREAMT MAE. This shows whether the slow heads carry age even though the loss ignores
   them. It needs no training, about 30 minutes on one card.
2. **Width 32.** With half of each head's output spare, a 32-wide head (about 4.6 M parameters instead of 5.8 M)
   might keep the loss at lower phone cost. Only a training run settles that: 17 h on a 2080 Ti.
3. **Second seed.** One more pretraining with another seed would show whether the head roles come from the data
   or from the initialisation: 17 h.

Files: `spectra.tsv` (per head: directions for 99 % of squared weight and effective rank, for query, key, value
and output), `memory.tsv` (timescales, gate means, association left after 1, 6 and 24 s) and `ablation.tsv`
(every ablation, with the loss and its change).
