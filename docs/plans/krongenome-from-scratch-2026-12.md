# KronGenome from scratch: one design, compiled from two independent designers (5 Dec 2026)

Draft for the owner's decision. Nothing here is started.

**How it was made.** Three inputs: the trainer's evidence ledger (every arm since November with control, numbers,
noise and verdict), the builder's list of data and modules that exist, and the writer's literature brief (77
sources to 2 Dec 2026, most 2026 preprints read as abstracts). Two designers, Claude Fable and GPT Astra, each
answered the same ten-part brief without seeing the other, then read each other's answer, checked disputed facts
in the code and revised. This file is the builder's compilation: where they agree it follows them; where they
still disagree it says so, picks one, and names the measurement that would settle it.

## 1. The design

One model for tracks, variant effects and gene annotation, trained once from scratch on a frozen recipe, with a
second seed.

| Part | Choice | Both agree? | Evidence |
|---|---|---|---|
| Bins, encoder, decoder | 64-bp bins, the current lean conv encoder and decoder, 1-bp skip kept | yes | removing the 1-bp skip costs 0.197 bits; bin ladder within noise |
| Core | KronLSTM, width 384, 9 layers (the trunk of the current 64-bp 9x8 run), heads by depth: 6 wide heads (64 each) in layers 1-3, 8 heads (48 each) in layers 4-9 | width and depth yes; head count by depth is the owner's and the writer's addition after the draft | 6 wide all-normal heads gave the lowest loss and best genes, 8 narrower heads with set speeds the best binding (not a clean pair) |
| Time scales | graded by depth, set by initialisation, trainable, logged at every checkpoint: layers 1-3 ordinary; 4-6 two of eight heads at 5-50 kb; 7-9 two at 20-100 kb and two at 60-300 kb. Starts are set so that after the measured shrinking a rung lands at 10-50 kb, where half the enhancer-gene pairs lie (median 31 kb); today's run has no head between 6 and 50 kb | no: Astra wants only one 10-100 kb head in layers 7-9 | measured 5 Dec: over 170k steps slow heads shorten by 1.5 to 3 times (166 kb to a median of 90), most in the lower and middle layers (49 to 94 kb) and least in the top layer (126 kb); none lengthens. So long memory is placed high, and started above the 10-100 kb where enhancers lie |
| Parameters | about 57 million | yes | |
| Track heads | KronLSTM heads, one output per track, cycled in four groups | yes | +0.074 DNase over MLP heads |
| Tracks in | DNase, ATAC, core histone marks, TF ChIP, stranded RNA, TSS, splice usage, methylation; mouse and CHM13 equivalents | yes | breadth; TF ChIP is what the binding test scores |
| Tracks out | other histone marks, eCLIP, FANTOM CAGE, STARR, PRO-cap alone, remaining RNA | yes | not in any measured run |
| Gene head | ONE per-base head with 24 outputs (gene structure 14, splice sites 4, reading frame 6), trained on every window that has labels, from step 0 | yes | cycling one in four skipped three quarters of gene windows |
| Gene loss | cross-entropy per channel plus an F1 term, as Tiberius's released code has it: per coding class with the three frames kept apart, per sequence, with a penalty for coding called where there is none | yes (the exact form from the code, read 5 Dec) | Tiberius: the F1-type loss is worth 2 to 9 points by its own ablations |
| Gene decoding | a frame-aware hidden Markov decoder after the network with FIXED, hand-set transitions and codon rules (start, splice signals, stops), as in Tiberius's code: nothing to train, written and tested before launch with no card. It reads the learned frame channels. Protein alignment enters the decoder as multipliers on its probabilities (a Tiberius branch does this), not the network | yes on a decoder after the network; fixed-not-fitted and evidence-in-the-decoder come from the released code | Tiberius: frame-aware classes 11.8 points; our hint input learned no more than a merge (0.666 vs 0.664) |
| Sequence loss | 15 % masked bases, repeats weighted 0.1, reverse-complement augmentation | yes | |
| Hidden blocks | kept as they run today: 20 % of each window hidden in blocks of 1 to 8 kb, track heads scored inside them; no latent-prediction term | **no: both designers left them out; the owner and all three seats keep them** (see below) | every current run trains with them, so dropping them is the untested change |
| Contact loss | Hi-C pair head at 0.5 | yes | head learned (0.394 vs 0.047 for distance); task effect within noise |
| Species mix | 50 % human hg38, 10 % CHM13, 15 % mouse, 20 % other animals by clade, 5 % mitochondria; benchmark species and their genera removed from training | yes | protects human track exposure; fixes relatives of test species in training |
| Schedule | AdamW, peak 4e-4, 2k warm-up, cosine, weight average 0.999, no curriculum | yes | |

**Left out, by both designers, each on our own evidence:**

- **Latent prediction (JEPA)**: never helped a task at equal everything; collapsed twice.
- **Protein-feature target in the trunk**: our one arm was on a faulty target and says nothing; the one published DNA
  model distilled from a protein model left its DNA task flat. A bet, not a result.
- **Alignment hint as model input**: trained hint equals a plain merge after prediction, and no gene finder feeds
  evidence in.
- **Conditioning on cell kind (cancer / primary / other)**: kept as labels for evaluation only in this run; it is the
  largest possible change and has no arm of ours behind it.
- **Fine-bin side branches, coarse blocks, learned chunking, depth growth, a new core family, a new optimiser.**

**Hidden blocks: overruled after the draft (5 Dec, owner).** Both designers dropped them because the DNA letters
inside a block are predicted no better than base composition (1.96 to 1.97 bits; the core adds 0.005). That
argument covers the letters only. Since 29 Nov the track heads are also scored inside the blocks, and that is
learned: DNase Pearson 0.275 inside hidden blocks against 0.359 on visible DNA, predicted from the surrounding
DNA. The enhancer-gene score rose after they were switched on (0.308 at 30k to 0.368 at 40k on chr3/10/16; all
pairs 0.207 to 0.219, interval -0.019 to +0.043), with no run without them beside it, so the rise cannot be told
from the run's own climb. They stay in; a blocks-off side arm of 30k steps would give the first clean number, at
about 1.2 card-days, though the enhancer-gene test's own noise (0.04) may be too large to read it.

## 2. What the two designers still disagree on, and what I chose

| Question | Fable | Astra | Chosen | What settles it, and when |
|---|---|---|---|---|
| Bases per step | about 1 Mb (two 524 kb windows) | 262 kb, one window | **about 1 Mb** | score the 64-bp run near 95k against 170k: what a quarter of the data costs on this trunk. Before step 0 |
| Window length | 524 kb, or 262 kb if a crop test allows | 262 kb | **decided by the crop test**, default 2 x 524 kb | same model scored on windows cropped to 262 kb, 524 kb, 1 Mb. Before step 0 |
| Long heads | 18 of 72 per direction, by depth | 3 of 72 | **Fable's**, cut back if the reach check says lower layers do not use them | per-layer reach on two existing checkpoints before step 0; no-tiers arm at 30k |
| Steps | 380k | 300k | **380k** | budget choice; 380k keeps matched-step comparison with today's runs |
| Second seed | in parallel, may stop at 150k | both seeds to the end, one after the other on one card | **in parallel; stops at 150k only if the seeds agree within noise** | owner's call on cards |
| Side arms | no tiers; width 512; a convolution change | no tiers only | **one control: today's trunk, 8 heads and one mix in every layer** (width 512 if a card is idle). It reads head count and speeds by depth together, not each alone | 30k steps, read at 10k, 20k, 30k |
| Extra local convolutions in the gene head | yes | no | **no** | the conv head probe was not better than the KronLSTM head (0.378 vs 0.384 splice AP) |

## 3. Cost and what it displaces

| Item | Card-days (A100) |
|---|---|
| Seed A, 380k steps at the measured 0.95 h per 1k | 15.0 |
| Seed B to 150k (to the end: +9) | 5.9 |
| No-tiers side arm, 30k | 1.2 |
| Pre-launch timing and decoder fitting | 1.0 |
| **Total** | **about 23** (32 if seed B runs to the end) |

Two cards for 15 days and a third for two days. Lines that would stop: the 64-bp run with latent prediction (behind
its twin), and the two runs with fine-bin side branches (lowest rows of the panel). The 64-bp 9x8 run with the frame
head continues as the comparator for annotation.

Astra's alternative fits one card (9 to 14 card-days, two full seeds, only the latent-prediction run stops) by
training on a quarter of the bases per seed. Nothing in our evidence says a quarter is enough, and nothing says it
is not: that is the 95k-against-170k check.

## 4. How it is judged (written before launch)

- **Read** at 10k / 20k / 30k for defects and the side arm; at 130k / 140k / 150k; at 360k / 370k / 380k. Always the
  mean of three checkpoints, on the averaged weights.
- **Primary measure**: exact coding-exon F1 over the nine benchmark species from DNA alone, against today's model
  rescored with the same decoder. Success is a gain of at least 0.03 in both seeds. Outside bars: protein alignment
  0.789, Tiberius 0.875.
- **Guardrails**: tracks, binding and human-accelerated-region scores not below the named historical controls by
  more than the measured noise (0.01 binding, 0.03 HAR).
- **Dropped from decisions** because they separate nothing: Vex-seq, the eQTL score, the moving-window loss,
  single-checkpoint enhancer rankings.

## 5. Before step 0

No card, or under one card-day in total. All must pass.

| # | Check | Whose |
|---|---|---|
| 1 | Reading-frame stores for every training genome: frame equals the coding label per strand; no stops inside frames | builder (rebuild running 5 Dec) |
| 2 | Training table: benchmark species and their genera out; held-out regions out; clade shares | builder |
| 3 | One manifest of every store with version and checksum | builder |
| 4 | Exact-exon score of today's model: exists for the six newer species (0.487, spread 0.025; section 6); to add: the three older species, and the same checkpoints under the new decoder | builder |
| 5 | New code with tests: the 24-output gene head's loader, the F1 loss term, head count and time scales per layer (today one count and one mix for all layers), an option to freeze the slow heads' rates, the frame-aware decoder | builder |
| 6 | Crop test, and 95k against 170k | trainer |
| 7 | Per-layer reach on two existing checkpoints | trainer |
| 8 | 2k-step run of the final recipe: step time per group, memory, updates per head and species | trainer |
| 9 | Save, stop, resume gives the same stream | trainer |
| 10 | Stop rules, margins, read checkpoints and the sealed test loci in one dated file | trainer |

## 6. What the designers found wrong in our own records

- **"We have no exact-exon number for our model" was wrong** (the designers', and mine in the first draft). The
  scorer has written one for every scored checkpoint since November, from its frame-aware chain decoder (frame read
  from stop codons in the sequence, first and last exons from start and stop codons). Mean over the six newer
  benchmark species, CDS exon F1 with both ends exact: the 64-bp 9x8 run 0.489, 0.470, 0.522, 0.468 at 150k, 155k,
  160k, 170k (mean 0.487, spread 0.025); its old-data control 0.507 at 150k; 64-bp 10x6 all normal 0.490 at 160k
  and 180k; D 0.209, F 0.302, A3 0.318. On the same six species Tiberius has 0.872 and pooled protein alignment
  0.776. So the gap to close is about 0.38, the baseline exists, and the noise of this measure is about 0.025 between
  checkpoints: the success margin in section 4 (0.03) must be read on three-checkpoint means.
- **"Time scales stay where initialised" holds for the first 15k steps only.** The trainer measured the weights on
  5 Dec: over 170k steps the slow heads lost about half their range and are still shortening; normal heads did not
  move; no head lengthened. Slow heads have their input map set to zero and that map is weight-decayed, while the
  rates are not (checked in the code by both designers).
- **The half-precision worry is refuted**: the recurrent state and its decay are computed in full precision.
- **The published "range grew with depth"** is a profile across layers, not growth during training; it was compared
  with ours as if like for like.
- **"More species helped genes"** is 0.576 against 0.568 with a noise of 0.021: not shown.
- **The frame-aware decoder we have** reads frame from stop codons in the sequence, never from a frame head, and its
  settings were tuned on beluga.
- **The six current runs have no track-correlation row** in the ledger, only the variant panel and genes.
- **The mitochondrial slice** is about 20 % of the loss as configured, not 5 %.

## 6b. From the released code of six 2026 models (writer, 5 Dec; nothing installed or run)

- **Tiberius**: about 8M parameters, 10 kb training windows, 15 output states with the frame inside the state; its
  Markov layer is fixed by hand and only the network learns, fine-tuned through it after a first stage without it.
  Our six separate frame outputs differ from its states; the decoder tests must show whether that matters.
- **Cerberus**: 786 kb in, 32-bp bins, 8 recurrent state-space blocks, no U-net, no attention, 138M parameters, human
  and mouse in one model: our kind of core at larger scale.
- **OrionGeno**: a new bar for annotation by its own table (gene F1 75.1 against 64.7 for Tiberius on 20 species),
  about 195M parameters, 640 kb window; weak on whole transcripts (41.8; human 12.2). To add to our nine-species
  benchmark it needs the owner's word and a trust-register row.
- **None of the six feeds evidence into the network during training.**

## 7. Decisions for the owner

1. **Cards**: two cards for 15 days plus a third for two (this design), or one card with a quarter of the bases per
   seed (Astra's alternative)?
2. **Proteins**: out of the trunk and merged after prediction (both designers), or one or both 30k side arms from
   step 0, about 1.2 card-days each: (a) protein alignment as an input to the gene head, which has our own evidence
   behind it (with the hint the model beats alignment alone and Tiberius on shrew and quail, 0.816 and 0.712, and
   fails on frog and silkworm, 0.538 and 0.465; the pilot started at 150k and ran 10k steps, too late and too short to
   judge); needs protein alignments for the training species, CPU only; (b) the corrected protein-feature target,
   which has no result of ours and one flat published result; needs a fetch of features for the training species.
3. **Which lines stop**: the three named in section 3, or others?

## 8. As launched, and a second arm (6 Dec)

**The run as launched** (trainer, 6 Dec 08:20 CET, on the owner's word; the card of the paused 32-bp run with
KronLSTM at 2/4/8/16 bp): 64-bp bins, 9 layers, **8 heads of 96 in every layer** (`--head-dim 96`, the 384 stream
between layers kept; 71.7M parameters, 34 of 40 GB), long memory by depth (layers 4-6 two heads at 3-30 kb; 7-9 two
at 3-30 kb and two at 30-300 kb), hidden blocks, no latent loss, reading-frame head on the fixed labels, protein
head on human and mouse, the F1 term on coding and frame channels, the five falcon genomes out. It differs from
sections 1 to 3 in three places: head width 96 (the owner's idea: narrow heads may be what held the long-memory
heads back), 8 heads in every layer instead of 6 low and 8 high, and genes, splice and frame as three heads instead
of one joint head. The stop rules are the trainer's pre-registered file (branch `trainer-prereg`, 3de96c8).

**A second arm, proposed** (the owner, 6 Dec: "talk with astra about your idea ... test it in parallel"; Astra's
answer the same morning): the same recipe with two changes, **32-bp bins and no decoder half** (`--n-down 5
--decoder fuse`). Astra's verdict: run it, but keep a single-base path, since the letters need one (0.197 bits
without the 1-bp shortcut) and nobody has shown that splice ends can be read from 32-bp states. As built
(`BaseFusion`): each base's features are the stem's 1-bp features plus its bin's core state plus a learned term
for its place in the bin, in the shape the decoder gave, so every head reads it unchanged.

| | Main run | Second arm |
|---|---|---|
| Bins | 64 bp | 32 bp |
| Decoder half | convolutional U-Net | none; single-base features from the stem and the bin's state |
| Core, heads, memory by depth, losses, data | as launched | the same |

- **Cost, estimated, not measured**: Astra's arithmetic from the ledger gives 19 to 34 GB and about 4.2 s per step
  (30k steps in 1.5 card-days, 380k in about 18). A 50-step trial on the card decides; above 36 GB the arm stops.
  My build keeps single-base features for the whole window, which Astra's estimate did not assume, so the memory
  may sit at the upper end.
- **What it can say**: whether 32 bp without a decoder matches or beats the main run at matched steps on exact
  exons with tracks, binding and HAR inside their margins. With the head width equal in both, the arm does not test
  width; it cannot separate 32 bp from the missing decoder.
- **Read as**: "drop the decoder next time" on a gain of 0.03 in exact-exon F1 held at 150k, or on level scores with
  at least 15 % less memory or card time; "the decoder earns its memory" on a reproducible loss of 0.03 or a
  breached guardrail.
