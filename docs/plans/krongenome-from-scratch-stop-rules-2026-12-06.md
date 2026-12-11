# From-scratch run: stop rules, margins, read points, sealed test (6 Dec 2026)

Checklist item 10 of the from-scratch plan (builder's `docs/plans/krongenome-from-scratch-2026-12.md`). Written by the
trainer before step 0 so that no rule is chosen after seeing a result. Changes after step 0 are dated below the line,
with the reason.

## Noise used for every call (measured on today's runs)

| measure | noise | source |
|---|---|---|
| binding, binding chr8/9 | ±.01 | panel repeats, 25 Nov |
| HAR, HAR chr8/9 | ±.03 | panel repeats; HAR chr8/9 swings ±.05 checkpoint to checkpoint on single runs |
| Vex-seq | ±.2 | separates nothing |
| eQTL | – | separates no models |
| genes, 6 short-lived species (genic F1) | ±.021 (SD) | builder, 5 Dec |
| exact CDS exon F1 | ±.025 (spread) | builder, 5 Dec |
| held-out loss, fixed windows | ±.003-.0045 (SD of step-to-step change) | ledger, 5 Dec |

A difference counts only past noise, or as a trend of three checkpoints in one direction. A single checkpoint past
noise is reported, never acted on. Decisions use three-checkpoint means but keep the single-checkpoint noise above (the
cautious choice; a mean of three is tighter, but checkpoints are not independent).

## Read points

- Every 10k steps: held-out loss, panel, genes (6 species), exact exons, mouse columns every 20k, protein-head
  readout every 20k.
- **The exon number read is frozen now** (builder, 6 Dec): the better of `cds_exon_f1_terminal` and
  `cds_exon_f1_hmm_frame`, as named today, both from the scorer at commit 9048e95 with no setting changed after step 0.
  Both are compared on the same five species (shrew left out: the new decoder's settings were tuned there); the
  six-species terminal number is given beside them. A decoder improved later is reported beside it, never in its
  place.
- Decision reads at **30k, 60k, 100k, 150k, 200k**, each on the mean of the three checkpoints ending there.

## Stop rules (the run is stopped and the card returned)

1. **Broken:** loss NaN, or held-out loss above its own value 3 evaluations earlier by more than .05 bits, twice in a
   row.
2. **No better than the trunk it replaces, at matched steps:** at the 100k read, the run is behind **one named
   opponent**, the 64bp 9x8h 4n-2m-2s line (its plain run's checkpoints to 170k, then the frame + protein run), at the
   same step (three-checkpoint means), past noise on at least two of: binding chr8/9, HAR chr8/9,
   6-species genes, with no gain past noise elsewhere. Stopping then costs about 4 card-days; continuing to 380k costs
   about 15.
3. **The control arm** (32 bp, same recipe, 30k steps, per the builder's advice) stops at 30k to free its card, not
   on a verdict. Its result is stated as an early comparison with the main run at 20-30k (three-checkpoint means): "no
   early difference" or "an early difference of X", never "32 bp is worse".

The other current runs are listed beside the named opponent in every read, for context only.

## Success margins (what counts as the new recipe winning)

- **Against today's runs at matched steps:** ahead past noise on 6-species genes or exact exons, with binding and
  HAR within noise or ahead.
- **Against D (released, 328k):** binding within .01 of D (.678) and HAR chr8/9 within .03 of D (.734) by 200k.
- **Against outside tools (gene annotation):** exact exons with the alignment hint above the pooled alignment alone
  (.776) on the six species; Tiberius (.872) is the stretch line, not a stop line. The hint's form (today the
  alignment's coding bases only; its splice sites and frame may be added) may change until step 0, then is frozen with
  the scorer commit.

## Sealed test

Today every benchmark is read at every checkpoint, so none is sealed. Four RefSeq species, picked by the builder (6
Dec), each genus absent from the 829-genome table, the 19 launcher species and the nine benchmark species, and never
scored by us. The builder prepares them (genome, RefSeq labels, 96 windows each, alignment hints from proteomes of other
genera); nobody scores a model on them until the run's last checkpoint or a stop. Genes and exact exons only.

| species | group | assembly |
|---|---|---|
| barn owl, *Tyto alba* | bird | GCF_018691265.1 |
| elephant shark, *Callorhinchus milii* | cartilaginous fish | GCF_018977255.1 |
| Burmese python, *Python bivittatus* | reptile | GCF_059951505.1 |
| whiteleg shrimp, *Penaeus vannamei* | crustacean | GCF_042767895.1 |

No mammal: the free-genus mammals' assemblies are in pieces shorter than one scoring window. Only genera are checked,
not families. The chr8/chr9 variant panels stay development numbers (read every checkpoint).

**Scored at the same single moment on the four sealed species:** the from-scratch run (final checkpoint) with and
without the alignment hint, the old-data control (150k), the 64bp 9x8h 4n-2m-2s line's latest checkpoint, D, the
pooled protein alignment alone, and Tiberius. **Margin:** the from-scratch run wins the sealed test if its mean genic F1
is above the old-data control's by more than .021, and its exact exons (frozen metric above) are above the old-data
control's by more than .025.

## Undecided (Anton's)

- One card or two (the second seed), the protein side arm, which current runs stop.
- Whether stop rule 2's 100k read is early enough (earlier = cheaper, noisier).

## Recipe as launched (6 Dec, 08:20 CET; recorded before the first evaluation)

Launched on Anton's word (6 Dec, 08:1x CET: "stop one of our worse branches to run new recipe with 96 per head in one A100
and other goodies, if it will fail we resume old one"), on the card of the paused 32bp 10x6h + KronLSTM 2/4/8/16bp run.

- 64-bp bins, 9 core layers, 8 heads per layer and direction, **96 numbers per head** (memory 768 wide inside each layer),
  stream 384 between layers; 71.7M parameters (today's 64bp 9x8h run: 56.3M).
- Memory by depth: layers 1-3 ordinary; 4-6 two heads at 3-30 kb; 7-9 two at 3-30 kb and two at 30-300 kb (started
  about 1.5x above the plan's 2-20 / 20-200 kb, for the shrinking of long heads measured on 5 Dec); trainable.
- Hidden blocks 0.2 (1-8 kb, heads scored inside), no latent loss; repeat loss 0.1; contact loss 0.5.
- Heads: today's track heads; genes (14 channels), splice and reading frame (6) as three heads, with an F1 term (0.25)
  on the genes head's coding channels and on the frame head; protein-feature head (64 dims, weight 0.1, centred
  target) on human and mouse.
- Training table: 826 genomes (the 831 of today's runs minus the five Falco genomes); mouse, CHM13 and the 16 named
  species as today.
- 1 Mb windows, one per step; 380k steps; one card; one seed. Memory 34 GiB of 40 at the first steps.
- Departures from the builder's plan: 8 heads in every layer (plan: 6 low, 8 high); three gene heads (plan: one
  24-channel head); one card and one seed (plan: two).
- Its named opponent under stop rule 2 stays the 64bp 9x8h 4n-2m-2s line.

---
Changes after step 0 (date, rule, why):

- 2026-12-06, new rule, **stage 2 at 30k, one batch** (first written as 100k in 172371b; Anton chose 30k the same
  day, before any panel was read). All new training data (individual genomes with their own tracks, natural variants
  with expression effects, from high-quality genomes only, reviewed by Astra) enters together at step 30,000, resumed
  from the 30k checkpoint, which is kept. The 30k decision read is made on the stage-1 checkpoints (20k-30k), before
  the switch. Data not built and checked by 30k waits for a later named stage or stays out; nothing enters between
  named stages. Every read after 30k is reported as stage 2. Stop rule 2's 100k read therefore compares a stage-2
  model with the named opponent, which never had this data; a loss there is read with that in mind. Why: Anton (6 Dec)
  wants the new tracks added in one batch so the paper can state a schedule fixed in advance.
- 2026-12-06, recipe, **128 per head, every head every step, mouse 0.12**, restarted from step 0 before any panel was
  read. Anton chose a wider head (647478029: 96 to 128 per head, once it fitted with the output heads), no head rotation
  (647478711: "rotation adds complexity"), and mouse up from 0.10 to 0.12, with human down by the same (647479108).
  Measured at step 1,000: card peak 33.4 GiB of 40, 4.5 s per step; 30k falls about 23:50 CET on 7 Dec, 380k about
  26 Dec (one resume past the 14-day job limit). The 32-bp arm was restarted the same day with the same three changes,
  so the pair stays matched.
- 2026-12-07, new rule, **stage 3: sharp tracks at 32 bp.** DNase, ATAC, TF ChIP, CAGE/TSS and PRO-cap, rebuilt from their reads at
  32-bp bins (the 64-bp run reads them by pairing bins), replace their 128-bp stores in one batch, at the first decision
  read (60k, 100k, 150k) after the whole batch is built and checked. The checkpoint before the switch is kept; reads after it
  are reported as stage 3. Why: Anton (7 Dec) pointed out that the track labels stayed at 128 bp while the model moved
  to 64 and 32, discarding resolution the binding and variant benchmarks test.
- 2026-12-07, rule dropped, **one batch per named stage.** Anton (7 Dec, 647684731): "ignore one branch rule, as we failed
  to make things clean anyways". New data now enters when built and checked, not only at a decision read; each switch is
  dated in the run record and every read after it says which data were in. Stage 2 (mouse strains) stays at 30k as built;
  the 32-bp sharp tracks (stage 3) enter when ready.

## Second run: 8-bp core on 524 kb windows (written 8 Dec 2026, before its step 0)

Anton's go 647962797 (8 Dec): job 6762907, `N-SCRATCH8-524-C15`, launcher `denovo/scratch8-524.sbatch`, code e8677c6.
It is the main run of 8 Dec (`N-SCRATCH32F-H50-C15`, 32-bp core, 1 Mb windows) with two changes: core at 8 bp
(`--n-down 3`) and 524 kb windows, one per step. Its control is that main run, at the same step.

- **Common evaluation.** Held-out bits are read on each run's own window (524 kb against 1 Mb), so they are compared
  only within a run. The decision reads per-head held-out scores and the benchmarks on one shared setting: the panel's
  fixed 131 kb scoring context and the same chr8/9 loci for both runs.
- **Pass at 20k** (Astra's rule, consult-astra-fine-core): reading-frame AP on chr8/9 at least .03 above the control at
  20k, with TF ChIP, splice usage and RNA each no more than .01 lower. DNase checked at 15k (no more than .01 lower).
- **On pass:** splice variants (MFASS) compared at 30k; the run continues and the two-stage 8/16-bp core is written.
- **On fail at 20k:** the run stops (checkpoints kept) and its card returns; the two-stage core is not written on
  this evidence alone.
- **Cost recorded:** time per step against the control, measured at 1k and 10k.
- **Amended 8 Dec, 02:40 CET, before any result (two launch failures):** the run also differs from its control in
  the track heads' KronLSTM step (8 bases against 32; the code refuses a step longer than the core bin) and in the
  pair loss (2 pairs per step against 4; 4 ran out of memory at step 6). The stop rule reads reading frame, which
  neither should move much; binding, HAR and MFASS between the two runs are not a clean comparison.

## Rule for every test that decides (8 Dec 2026, after the core switch-off; Anton 648082364)

No benchmark decides a model or architecture question until it has passed a sensitivity check: the same checkpoint
scored with the part in question switched off (`diag/head_rank_cut.py` rank 0 for the core mixers,
`diag/ablate_parts.py core` for the whole core, `ablate_parts.py skips` for the decoder's skip connections). A test
that stays within its noise when the part is off cannot judge that part. Each rule below names the part its tests see.

What the check found (frame + protein 210k unless named; higher is better):

| test | as trained | core mixers off | whole core off | skips off | sees the core? |
|---|---|---|---|---|---|
| binding chr8/9 | .665 | .663 | – | – | no (also 30k, F, old64) |
| HAR chr8/9 | .731 | .711 | .728 | .353 | no; carried by convolutions via skips |
| MFASS | .380 | .405 | – | – | no |
| DNase tracks, chr8 / chr9 | .702 / .682 | .644 / .632 | – | – | yes |
| splice sites, chr8 / chr9 | .484 / .404 | .395 / .314 | – | – | yes |

So core decisions (window, memory speeds, head width, the 8-bp core) are read on held-out bits, genes and the track
heads; binding, HAR and MFASS stay on the board as local variant tests. The 8-bp run's rule (reading frame and track
heads) stands; its MFASS follow-up is a local test only.

## 20k rule: stop the 6 Dec stage-2 runs if the 8 Dec main run holds (written 8 Dec 23:2x, before its 20k; Anton 648316245)

At matched 20k, the 8 Dec main run (`N-SCRATCH32F-H50-C15`) against the 6 Dec stage-2 runs (`N-SCRATCH128A-S2-C14`,
`N-SCRATCH128A-32F-S2-C14`, their 20k checkpoints scored on the same track bench):
- splice sites (mean AP, chr8 and chr9 fold windows) higher than both by more than .02 on both chromosomes;
- DNase (mean Pearson, same windows) not lower than either by more than .02;
- held-out bits below the matched 32bp run's.
If all hold, both stage-2 runs stop (checkpoints kept) and their two cards go to new experiments. Binding, HAR and
MFASS are reported but do not decide (they do not see the core; rule of 8 Dec above). At 10k the main run met two of
the three: on chr9 splice sites it led the 6 Dec 64bp run by only .004 (.191 vs .187), short of the .02 margin
(corrected 8 Dec 23:5x; first written as "met all three"). Splice chr8 .274 vs .191/.156; DNase .577/.531 vs
.537/.529 and .548/.540; bits 1.776 vs 1.800.

## Correction (9 Dec 2026, 07:3x): the reporter head's HAR gain, measured cleanly

The 8 Dec figure "a lentiMPRA reporter head lifts HAR on held-out chr8/9 from .731 to .873" came from a test in which
the decoder was refitted with the head (`--freeze-core`) and the store kept lentiMPRA elements that overlap HAR
fragments. Measured cleanly (210k model, `--train-only xheads.reporter`, store `reporter-lentimpra-v2-nohar-bin32`
without elements within 1 kb of any HAR fragment), HAR direction AUROC: chr8/9 .800 [.718-.879], chr3/10/16 .717
[.656-.773], all differential fragments .693 [.665-.721], against the DNase head's .731 / .749 / .668. The readout
alone gives a small, uncertain gain; most of the .873 came from the decoder refit and the overlap. The head's effect
inside training is read on the 8 Dec runs at 20k.

## Rule and finding (9 Dec 2026, afternoon): ClinVar claims are read within missense and against consequence

The hEVO-style allele refit (base head only, 1000 Genomes carried alleles, 3k steps) raised the base head's masked
marginal on ClinVar from .503 to .624 on variants absent from the panel and on unseen chromosomes. The consequence
class (ClinVar MC) with substitution type × CpG, cross-validated by chromosome, gives .980 on coding variants, and the
refit's score adds nothing on top; within missense the gain is +.04 [-.011, +.088] (804 / 250), not significant. The
refit learned population tolerance (the genetic code), not variant effect beyond annotation.
**Rule:** a ClinVar or zero-shot variant result is quoted only with (1) the within-missense AUROC, (2) what the score
adds to consequence + type × CpG in a chromosome-CV fit, (3) the subset absent from training panels and chromosomes.

## 20k read (10 Dec 2026, 05:2x CET): the rule is not met; the 6 Dec stage-2 runs continue

At 20k, track bench on AlphaGenome's fold-held-out windows (scored together in one bench folder): 32bp, 8 Dec splice AP chr8
.351 vs .330 (64bp, 6 Dec) / .310 (32bp, 6 Dec), met; chr9 .261 vs .267 / .259, **not met** (needs > .02 over both);
DNase r chr8 .644 vs .583 / .577, chr9 .609 vs .566 / .558, met; held-out bits 1.738 vs 1.763 (32bp, 6 Dec), met.
Reported, not deciding: binding chr8/9 .628 vs .568 / .518, HAR chr8/9 .665 vs .612 / .615, genes6 .494 vs .501 / .532.

## 8-bp run, 20k read (10 Dec 2026, ~10:50 CET): fails; run stopped, card returned

Matched in-run held-out evaluations (same chr8/9 positions, identical n per step; "32bp, 8 Dec" logged no 20k head lines
as its stage 2 stopped after the 20k checkpoint). Reading-frame AP, 32bp vs 8bp: 18k .233 vs .186 (−.047), 19k .179 vs
.158 (−.021); the rule needs +.03. TF ChIP / splice usage / RNA swing ±.08 between evaluations and do not change the
verdict. Panel at 20k (local tests): binding chr8/9 .563 vs .628, HAR chr8/9 .627 vs .665, MFASS .303 vs .316, genes6
.428 vs .494. Job 6779304 stopped; checkpoints kept (15k, 20k, latest). The two-stage 8/16-bp core is not written.

## Decoder control: "32bp U-Net, 10 Dec" (written 10 Dec 2026, 12:00 CET, before its step 1k)

Anton's yes on 9 Dec (20:51 CET), card freed by the 8-bp run's stop: job 6801803, `N-SCRATCH32U-H50-C15`, launcher
`denovo/scratch32u-h50.sbatch`, code e8677c6, gpu13 card 1. It is "32bp, 8 Dec" (`N-SCRATCH32F-H50-C15`) with one
change, `--decoder unet` in place of `--decoder fuse` (manifests differ in that word only). Its control is that run at
the same step, read from stage 1 and 2 (to 20k; stage 3 changed stores and is not a control).

- **What it asks:** does a U-Net decoder, trained from step 0, beat the fused readout on what the decoder test says it
  carries (splice sites, reading frame), without losing gene structure or held-out bits? The quick fit on the 20k
  checkpoint gave splice AP .160 vs .116, genes level (a late decoder: a lower bound).
- **Sensitivity:** splice-site and DNase track reads see the core and the decoder (switch-off table above); binding, HAR
  and MFASS are local tests and decide nothing here.
- **Pass at 20k:** track-bench splice-site AP above the control by more than .02 on both chr8 and chr9, genes F1 on six
  species no more than .02 lower, held-out bits no more than .02 higher.
- **On pass:** the from-scratch design keeps a U-Net decoder at 32 bp; the run continues. **On fail:** the run stops
  (checkpoints kept) and its card returns; the design keeps the fused readout.
- **Read at 10k** for direction only (no stop): the same three lines.
- **Cost recorded:** time per step against the control at 1k and 10k.

## Withdrawn 10 Dec 12:05 CET: the decoder control above; replaced by "32bp full, 10 Dec" (written before its step 1k)

Anton (648849737, 648849864): "all possible improvements", "I can't spend a week just to run same but with one decoder
added". Job 6801803 stopped after 4 minutes, no result read. Its card runs job 6802095, `N-SCRATCH32FULL-C15`, launcher
`denovo/scratch32full.sbatch`, code 6386b3b (dna-builder head), from step 0: the stage-3 setup of "32bp, 8 Dec" with
a U-Net decoder, every track head at 32 bp except histone and bench9 (rna462b now included; its T2T PRO-seq species
entry dropped, 128-bp only), reporter v2-nohar, mouse on mm39 with methylation, progress line every 100 steps.

- **Control:** "32bp, 8 Dec" at the same step (stages 1-2 to 20k), same 1 Mb windows. It differs in several parts at
  once, so a pass says the package is better; it does not say which part.
- **Pass at 20k:** track-bench splice-site AP above the control by more than .02 on both chr8 and chr9; DNase r, genes
  F1 on six species, and held-out bits each no more than .02 worse.
- **On pass:** it becomes the 32-bp line and "32bp, 8 Dec" stage 3 gives its card back. **On fail:** it stops,
  checkpoints kept, card returns.
- **10k:** the same lines for direction only.
