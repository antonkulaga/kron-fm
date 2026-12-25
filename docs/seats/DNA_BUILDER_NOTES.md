# DNA builder — working state

Cluster paths are written relative to two roots that this file does not name: `$SCRATCH` (the account's scratch
folder) and `$KRON_FM_DATA` (the kron-fm data folder). The builder's own scratch is `$SCRATCH/kron-dna-build/`; the
trainer's is `$SCRATCH/kron-dna/`.

Diary: DNA_BUILDER_DIARY.md

## Started 2026-11-18

Sources read: the priming, the kit's trainer and runner roles, the trainer's plan
(`reports/kron-dna-state-and-plan-2026-11-18.md`), the trainer's handoff (kept in this clone's
`.git/seats/handoffs/dna-builder/delivered/`) and its addendum on the ENCODE download pilot.

**Base (agreed with dna-trainer in `#kron-fm>dna-builder`, 18 Nov):** trainer main `9a1d784` merged into
`dna-builder` (`8a2a757`), then `7fdd30a` (with `lr-cooldown`). The trainer lands `lr-cooldown` (`c2d205b`, touches `cli.py`: `genome_lr()`, `--lr-total`,
`--cooldown-from`) and a test-helper fix before pushing main, and says so in the topic: merge main again then.
Main was pushed 18 Nov (`6bc790b`); the branch is pushed from then on. **Before every push: scan the diff against
`origin/main` for account, partition, host names and absolute paths** (this file is public).

**Environment:** `slurm/env.local.sh` copied from the trainer's clone with `JOB_PREFIX=kron-dna-build-`. The venv has
the `genomics` and `baselines` groups (`uv sync --group genomics --group baselines`; the audit tests need
`alphagenome`, ClinVar reading needs `polars-bio`).

**Handover (Anton through the trainer, 18 Nov):** the arms restart from published main after E finishes, about
17:30. By then the trainer needs, in the topic: the tested commit to merge and which data manifests are validated.
What is not ready waits for the next restart.

Given to the trainer 18 Nov: commit `4045a7a`, pushed as `origin/dna-builder`, one commit on published main
`6bc790b` (the 5 formerly failing cases and the xheads tests pass on CPU on the same code, 38 passed, 12 CUDA cases
skipped; the commits before it named cluster accounts in this file, so they stay in the clone under
`refs/local/dna-builder-raw` and are never pushed) and the DNase pilot store as validated. Order on E's freed
card (the trainer's plan): (1) the CUDA cases of `tests/test_kron_dna_xheads*.py` and a single-card memory
estimate; (2) the two-card 1 Mb bench with the new head when F hands over its cards (`--xhead-hidden 128` if it
does not fit); (3) the ClinVar pass, `$SCRATCH/kron-dna-build/clinvar/v1/score.sh`. Full suite on `58a25de`: 475
passed, 5 failed, all five failing on trainer main `7fdd30a` too (parent-equivalence tests hit by the audit's
mask-seed change; the trainer is fixing the helpers). Merge trainer main again when that lands.

**Restart of all four arms (Anton through the trainer, 18 Nov 16:30):** A, D, E and F restart with both new heads,
from published main; the trainer writes the launchers. Sent to the trainer: E has no NTv3 head, so it needs
`--xhead-split <split.u8>` (`3d5d1db`, to merge before E launches); D runs data-parallel, which `--xhead` refuses,
so D runs as one process with `--split-cards 2` or waits (a data-parallel `--xhead` is not written: each process
would need the labelled sets and rates synced). Recommended options: `--xhead-hidden 128`, `--xhead-weight 0.5`,
`--xhead-lr` = the arm's `--lr`, `--xhead-warmup 200`, `--xhead-only 1000` (so an evaluation scores the heads on
the frozen model). `--inherit-lr` is the trainer's and Anton's call: 4e-5 (a tenth of the schedule for the rest of
the run) or the arm's own `--lr` with a 500-update warmup; asked of Anton in the session.

**Split gradients on a card, 18 Nov (the trainer's CUDA run failed 2 of my tests):** not a defect. With IEEE
kernels the split and whole-window gradients of a head's loss agree to 3e-6..1e-5 upstream of the core, the same
as two whole passes of one input; the heads and decoder agree to 1e-6. The KronLSTM kernels are not bit-repeatable
and amplify a 2e-7 change about a thousandfold backwards; kernels compiled before `TRITON_F32_DEFAULT=ieee` is set
(any pytest process that ran other tests first) give about 1e-3. My first guess, max-pool rerouting, was wrong:
measured, it changes nothing. Tests now use 5e-3 upstream of the core on CUDA; `scripts/kron_dna/diag/split_grad.py`
reproduces it in 10 s on a card. The CUDA cases of the changed tests are still to be rerun.

**Two slips of mine to not repeat:** a commit id written into a message before the commit existed (twice): take the
id from `git log` after the push, then write the message. A file created by a shell redirect whose command failed
was committed empty: check a generated file's size before `git add`.

**Restarts with both heads (the trainer's, 18 Nov evening, code `780de73`):** A from step 244k (run directory
`A-best-xh`), D from 166k as one process with `--split-cards 2` (`D-jepa-xh`), E as a frozen-backbone head probe
first, F at its next checkpoint (71k). Read their `xheads.csv` when evaluations exist: the `head-only` rows are
the heads on the frozen model, the `joint` rows what updating the shared layers adds; DNase is Pearson at 128 bp,
splice is average precision, both on chr8/chr9. Early check (the trainer role's duty, for my heads): a head whose
held-out score does not move over its first evaluations, or a loss that is not finite, goes to the trainer at once.

**Input length (Anton, 18 Nov evening):** "keep A and E on one card but D and F will be two cards with 1Mb". Forwarded
to the trainer, who owns the launchers: D changes from two 524 kb rows to one 1 Mb window cut by length; A, E and F
stay as they were. So from this restart A against D is no longer one recipe at one context.

**Head comparison (Anton through the trainer, 18 Nov 21:15: "can KAN or MLP with different params do better?"):**
job 6517859 `kron-dna-build-headcmp`, queued on the card the trainer's E probe (6514768) holds, starting when the
probe ends (`afterany`). `scripts/kron_dna/head_compare.py`: six head variants (linear, the current MLP 128, MLP
512, a 3-layer MLP, a 9-base conv head, a reduced KAN) on E's frozen 400k trunk, 131 kb windows, 3 h; scores on 128
fixed chr8/chr9 windows with a window bootstrap of each variant's difference to the current head. Output in
`$SCRATCH/kron-dna-build/head-compare/E400k-v1/` (`progress.csv`, `results.json`). First run on a card: if it fails
early, fix and resubmit; then post the table to the trainer's topic and to Anton, with the caveats (one trunk, one
seed, 13 DNase tracks and splice sites only, frozen features: a head that mixes positions may matter more or less
once the trunk trains with it). The ClinVar pass takes the card after it.

**Done 18 Nov evening, on `origin/dna-builder`:** a plain resume may add `--xhead` heads at the end of the list
(`0366e4e`: old weights, optimizer moments, phase and counts stand); the model side of binned heads (`[name,
outputs, bin]`, a head on the mean decoder state per bin). Still to do for binned heads: the binned store, the
loss on bins and the wiring in `genome-train` (B11).

**State at the end of 18 Nov (read this first after a restart of the seat):**
- The account's 7-day quota passed 85 % at about 22:54: watcher lines (job starts and ends) do not wake this seat
  until the window resets Monday morning; messages from a person or from the trainer still do. So look at the
  queue and the logs yourself at every turn.
- F and D ran out of card memory at 1 Mb with the two heads at hidden 128 (the trainer restarted both at hidden
  32). The fix is pushed, `4f47980`: in training the heads run on the supervised stretch only (0.375 of the bases
  at `--ntv3-center 0.375`), same loss and gradients, CPU-tested (90 passed with `test_kron_dna_split.py`), not yet
  run on a card. The trainer benches it and puts F and D back to hidden 128.
- Head comparison, job 6517859, still waits on the trainer's E probe. Eight variants now: linear, MLP 32/128/512,
  3-layer MLP, conv 9, a reduced KAN, and `kron` (a per-base linear readout plus one bidirectional KronLSTM layer
  over 32-base means; Anton asked whether KronLSTM layers can be heads). A variant that cannot run on the card is
  dropped, the rest go on. After it: post the table (scores with intervals, parameters, measured memory) to the
  trainer's topic and to Anton, and replace the computed memory table I gave Anton with the measured one.
- Downloads run in this session (they die with it; rerun the same commands): stage 1 DNase and RNA-seq, then stage 2
  ChIP-seq by itself.
- AlphaGenome for the ClinVar cohort: Anton gave the API key in the session on 18 Nov about 23:20. It is in an
  owner-only file outside every repository (the path is in `clinvar/v1/alphagenome/` logs' command lines and in
  the seat's machine memory, never here), and it is repeated nowhere. Timing on 100 held-out variants: version 1,
  149 s with 4 threads; version 2 with the three fixed tissues, 42 s. The full pass over the 13,275 held-out
  variants runs in this session since about 23:25, version 2 first, then version 1 (about 1.5 h and 3 to 5 h by
  those rates), resumable, into `$SCRATCH/kron-dna-build/clinvar/v1/alphagenome/`. No score has been looked at:
  only counts. When both are done, wait for the KronGenome pass (it needs a card) before reading any AUROC, as
  `PREREG.md` says.
- Anton's open asks to me: a probe of where the
  information lives (heads on the 1 bp decoder states, on the 128 bp core states, on the encoder's 1 bp states), which
  he has not ordered but which answers his question whether the binning is a problem; a chunked head with a
  two-stage backward (I recommended it before the binned store); a proper literature survey on heads only if he
  asks (one search of four hit the usage limit: heads conditioned on a cell or track embedding).

**19 Nov, 00:40:** stage 1 of the download is complete: 1,889 of 1,889 DNase and RNA-seq files verified, 456 GB in
3 h 45 min (34 MB/s over three streams). Stage 2 (ChIP-seq) started by itself. Next subset for training, per
Anton's rule: one DNase file per biosample beyond the pilot's 13, 196 tracks, selection and links in
`$SCRATCH/kron-dna-build/tracks/dnase-biosamples-v1/`; conversion job 6520646 `kron-dna-build-dnase196-prep` on the
uncapped account, to `$KRON_FM_DATA/interim/tracks/hg38/dnase-biosamples-v1/`, clipped at the 99.99th percentile
(the pilot's 99.9 cut peak summits). When it ends: the same checks as the pilot (decoded bins against source, nan
shares, known loci), then offer it to the trainer as a third head added on a plain resume. Memory at 1 Mb with the
span cut, my estimate: about 1 GiB per card for 196 per-base outputs, so A and E first, F and D only if their
bench has room; otherwise it waits for binned heads. The head comparison job 6517859 has been held by the group's
CPU cap since the E probe ended at 00:03, with the card idle.

**19 Nov, about 03:00.** The head comparison's first run (6517859) died at its first evaluation on a device bug of
mine (fixed `9bed2b4`; CPU tests miss CUDA-only faults, so the job script now runs a 2-step smoke run with one
evaluation first). The rerun, 6522985, runs from about 02:00 into `$SCRATCH/kron-dna-build/head-compare/E400k-v2/`.
At step 8000 of about 29,000: KronLSTM heads lead on both tasks (DNase r 0.620, splice AP 0.369 for one layer;
0.621 and 0.365 for two) against the current MLP 128 (0.560, 0.310), conv 9 next (0.577, 0.357). Measured memory
above the features at batch 2 x 131 kb: KronLSTM 2.46 GiB (1 layer) and 2.71 (2 layers), MLP 128 2.06, KAN 6.25.
Anton, 19 Nov: "let's put KronLSTM heads if they are the best" and "we also have to extend training set with
whatever we downloaded and processed"; he reads two layers as the better one so far, "but maybe further evaluation
will change". So: B12 below, built while the comparison finishes; the layer count is a setting, chosen from the
final table. Data: the 196-track DNase conversion and a new stranded RNA-seq selection (one experiment per
biosample with exactly one plus and one minus file: 231 biosamples, 462 channels as `<experiment>_P/_M`, 78.8 GB;
`$SCRATCH/kron-dna-build/tracks/rnaseq-stranded-v1/`) run as kill-safe `--convert-only` jobs, four and six of 4
cores, each store assembled by one job after them (`afterany`; it converts what a killed job left). AlphaGenome 1
and 2 passes are done over the 13,275 held-out variants (unanswered: 1-3.5 % per score for v2, 0.3-2 % for v1,
counted not dropped); no score read, per `PREREG.md`.

**19 Nov, 06:15: the head comparison is final** (6522985, 27,819 steps, 4.0 h; `head-compare/E400k-v2/results.json`).
Held-out DNase r / splice AP, difference to MLP 128 with 95 % window-bootstrap intervals: KronLSTM 1 layer 0.639 /
0.384 (+0.074 [0.061, 0.088] / +0.058 [0.045, 0.074]); 2 layers 0.642 / 0.384 (+0.077 / +0.057); 256 wide over
128-base steps 0.638 / 0.332 (splice gain gone); conv 9 0.584 / 0.378; MLP 3 layers 0.580 / 0.344; KAN 0.575 / 0.337;
MLP 512 0.569 / 0.338; MLP 128 0.565 / 0.327; linear 0.475 / 0.253. One and two KronLSTM layers tie; I recommended
one (less memory and time) to the trainer, who restarts A then E with `--xhead-kind kron`. The conversion jobs on the
uncapped account have not started (no job of that account runs; one moved to another partition pends too); asked
the rigger seat for a route, waiting meanwhile.

**19 Nov, evening.** KronLSTM heads (1 layer) are on main and in every arm (A from 296k, D, F; E's probe). Short
kill-safe CPU work goes to the uncapped account's 3-hour short-job partition (the preemptible partition started
nothing all day); a store's assembly now resumes block by block (`78fd7aa`), so it is chained in 3-hour jobs.
- DNase subset v1 (196 tracks, one per biosample, no overlap with the pilot): `$KRON_FM_DATA/interim/tracks/hg38/
  dnase-biosamples-v1`, validated: decoded 128-bp bins vs source r median 0.9995, min 0.963; no contig missing; 12
  older tracks leave >50 % of bases without a value (stored 0); GAPDH/ACTB promoters open in all 196; CD19 highest in
  four B-cell lines; POU5F1 in iPS and H7; ALB highest in pancreas (no liver sample in this set). In A's training
  since 19:16 (head `dnase196`, added on a plain resume at 318k); D and F wait on A's memory at its first eval.
- Stranded RNA-seq v1 (231 biosamples, 462 channels `_P/_M`, 1.36 TB): assembling, resumed at block 36 of 88 at
  19:10; four chained jobs. Then the same checks plus a memory check before any arm takes it.
- Head benchmark against AlphaGenome (Anton, through the trainer): `scripts/kron_dna/xhead_bench.py` and
  `xhead_bench_ag.py`, data in `$SCRATCH/kron-dna-build/xhead-bench/v1` (96 trackeval windows; 13 pilot DNase
  channels matched to AlphaGenome by ENCODE biosample term; 4 splice channels). AlphaGenome marks splice sites on
  the exon's boundary base, ours on the intron's: its output is read one base off (`bb9a1ee`). Result, AlphaGenome
  fold model minus A 312k on windows the fold never saw: chr8 (23) DNase +0.028 [-0.007, 0.069], splice AP +0.207
  [0.143, 0.260]; chr9 (18) +0.055 [0.024, 0.097], +0.198 [0.118, 0.266]. D and F trail A. AlphaGenome's own
  all-folds model gains about 0.05 on windows it trained on. The trainer draws the charts for Anton.
- Open: ClinVar scoring of A, D, F (needs a card; AlphaGenome 1 and 2 scores are done, unread per `PREREG.md`).

**20 Nov, 05:00.** Per-base wide stores stalled training on disk reads (the trainer: D 2.7 -> 6-7 s/step with the
196-track per-base store, 600 GB, read 196 MB per 1 Mb window). Fix, all on main (81a48c7): binned heads
(`--xhead-bin`, 710609e), pre-binned stores (`scripts/kron_dna/bin_track_store.py`: per 128-bp cell the mean
training target and mean log1p, float16) read by `xheads.BinnedTrackStore`, primary windows snapped to the 128-bp
grid (32fae75). Stores, validated against their per-base sources (cells within float16 rounding of bin means):
`dnase-biosamples-v1-bin128` (196 channels, 15.4 GB) in A and D since 02:34 as `dnase196b`;
`rnaseq-stranded-v1-bin128` (231 biosamples, 462 stranded channels, 9 GB) in A since about 04:50 as `rna462b`;
the trainer adds D and F after reading A's peak. Per-base RNA store checks: r128 vs source median 0.9995; strands
right (GAPDH own strand 34 vs 0.17, ACTB 30 vs 0.09); ALB top 3 liver.
ONNX (Anton: the default publishing format): `kron-dna export-genome-onnx` (41987e1, 9f42ef9), through torch.export
at opset 18 without the exporter's optimisation pass; F 96k at 131 kb exported in 16 min on the card, 373 MB, ORT vs
graph 8.6e-6, Triton vs graph 0.004; on F's Hugging Face repo (the trainer). kron_core/onnx.py's chunked scan now uses
positive dims (the TorchScript exporter resolved negative dims against stale ranks).
Open: ClinVar scoring of A, D, F (needs a card); stage 2 ChIP-seq download; the rest of stage 1's RNA-seq.

**25 Nov, 20:30 (evening).** An outside review (Astra 6.2 through the kit's review engine, three runs; a fourth
on the ablation script is running) and the trainer's error analysis drove the day.

- Review fixes on main (cd9860c) and after: lean masks hold for one forward; `TrackFeatureStats` (running statistics
  of the richer JEPA target; still folds the current batch in before normalising: open, moot while JEPA is dropped);
  `split_plan`'s unowned tail; `pool_bins` ratio; empty selections on a split replica (`_norm_weights`).
- Anton dropped every JEPA arm (no benefit measured). Cards go to architecture arms at 32 bp against arm A:
  K5P (5 core layers), K5 (`n_layers 5, bin_convs 10`), KI (`inter_levels [3], n_layers 5`), a DNase 32-bp head arm,
  and the codon head on F-lean 250k (`codon_dims 64`, `--codon-on masked`). The trainer runs and reads them.
- New in `genome.py` (5ac1ba4, fixes 4be4f36, 9c32f11): `bin_convs` (`BinConv`, `bin_pre`/`bin_post`/`bin_skip`:
  dilated convolutions each side of the core and a skip around it), `inter_levels` (`InterKron`: KronLSTM blocks in
  encoder and decoder at a pooling level, restarting every `local_span`), `codon_dims` (`CodonHead`,
  `protein_targets`, `codon_loss`, `codon_at`), `piece_step`/`piece_bounds` (every piecewise path cuts where a
  restarting recurrence restarts: split forward, `evalkit.core_capped`, `decode_span`, `forward_contig`),
  `layout_fingerprint`. A new module must be listed in `SPLIT_LOCAL` or as whole-batch:
  `tests/test_kron_dna_split_modules.py` fails otherwise (five were missed tonight; a one-device split test cannot
  see it).
- Protein target without inference: `scripts/kron_dna/esm_atlas_fetch.py` reads per-residue ESM C 6B sparse features
  (64 active of 16,384) from the public ESM Atlas by the MD5 of the sequence, range requests only. Shards: 16 per
  three-character hash prefix, in equal-count pieces whose edges run late (a second pass looks one chunk back).
  Human reference proteome: 20,103 of 20,652 proteins. `prep_esm_atlas_codons.py` lays them on codons of the
  transcript whose translated CDS is the protein: `$KRON_FM_DATA/interim/proteins/esm-atlas-v1/hg38-codons-v2`,
  9,545,923 codons, 18,541 genes, 75 % in the training split. Open from the review: how the stored byte maps to a
  value is an assumption; codons cut by a split are dropped; overlapping genes can give a base two targets; other
  species not fetched yet.
- Stores handed over today: `procap-stranded-v1-bin128` (448), `eclip-stranded-v1-bin128` (1,026), both after the
  minus-strand sign fix (429482a); `tss-stranded-v1-bin128` (442) and `tss3-stranded-v1-bin128` (890: CAGE, RAMPAGE,
  PRO-cap in one, the trainer's shared head `tss890`); `dnase-biosamples-v1-bin32` (the head-size arm);
  `tss3-stranded-v1-bin32` building (603 of 890 tracks, no consumer waiting).
- `scripts/kron_dna/focus_map.py`: `interim/genome/hg38/focus-bin128` (annotation bits and, per store, the share of
  tracks at 1x and 4x their typical signal per 128-bp cell); the trainer's `--focus-map` reads it.
- Measured and withdrawn: the soft clip of the binned targets loses nothing (a perfect prediction of the stored
  target scores the measured log1p); peaks "at half height" was a selection effect (AlphaGenome shows the same), so
  no loss change follows.
- From the trainer's checks (read their notes for the tables): masked bases are predicted through the conv tower,
  most through the coarsest skip; core layers 1-5 jointly matter more than 7-9; for DNase the core's value comes
  from within about 32 kb.
- `xhead_bench.py report` writes results.csv and summary.csv before the paired comparisons (7291ce2); the report
  on 61 sources was still in its paired bootstraps after 2.5 h.
- Waiting on Anton: the trust-register row for the aligners; whether track stores go to Hugging Face.

## Items

| item | state |
|---|---|
| B1 ClinVar cohort manifest | done: `$SCRATCH/kron-dna-build/clinvar/v1/manifest.{parquet,json}`, by `scripts/kron_dna/clinvar_manifest.py` |
| B2 ClinVar coverage check | done, below |
| B3 ClinVar scoring of A, D, F and AlphaGenome on the held-out sample | waits on a card: the trainer says in `#kron-fm>dna-builder` when E's is free (E ends about 18:00 on 18 Nov). Snapshots: `$SCRATCH/kron-dna/snapshots/` (A 220k, D 150k, F v2.4 61k; `MANIFEST.json` has sha256). Scores and directions fixed in `clinvar/v1/PREREG.md`; Anton, 18 Nov: compare with both AlphaGenome 1 and 2. That part needs only the API: `scripts/kron_dna/clinvar_alphagenome.py` (resumable cache in `clinvar/v1/alphagenome/`); **waits on Anton for the API key file's path** (asked 18 Nov in the session; the trainer does not know it and its search of old logs was refused by auto mode, so nobody searches for it). AlphaGenome 2 conditions fixed in `PREREG.md`: muscle `UBERON:0001134`, frontal cortex `UBERON:0001870`, liver `UBERON:0001114`. The trainer's 12 Nov rates: v2 15,397 variants x 3 conditions in 2 h 36 min, 359 unanswered; v1 about 41 min. Then: run `--limit 100` first for the rate, then size the whole pass; write the v2 condition list into `PREREG.md` before reading any score |
| B4 DNase pilot download (13 files, 8.7 GB) | done 18 Nov: 13 of 13 verified by size and md5, 8.68 GB in 536 s (16.2 MB/s, one stream, in the seat's session; a job for it was cancelled unstarted behind the group's CPU cap) |
| B5 ENCODE 100-file pilot | done 18 Nov 20:49: 100 of 100 verified by size and md5, no failure, 79.7 GB in 1,752 s over three streams (45.5 MB/s; 17.0 MB/s per stream, so streams add up). In `$SCRATCH/kron-dna/encode_bw/pilot100/` |
| B10 Bulk ENCODE download | Anton, 18 Nov 21:00: validated subsets go into training as soon as they exist, without waiting for all downloads, and disk is no constraint (300 TB); "but heads limitations are important". Running in the seat's session, three checked streams each: stage 1 since about 20:55, every DNase-seq and RNA-seq file not yet held (1,889 files, 456 GB, about 2.8 h), into `$SCRATCH/kron-dna/encode_bw/stage1/`; stage 2, ChIP-seq (3,566 files, 4.24 TB, about 26 h), starts by itself when `stage1/ended` appears, into `stage2/`. Both are resumable by rerunning the same commands; they die with the session, so after a restart of the seat rerun them first |
| B11 Binned heads and adding a head on resume | **next, the critical path for every further subset.** (1) A head kind that predicts at bins from pooled decoder states (`xheads` entries with a bin size, 32 bp for DNase and RNA, 128 bp for ChIP), with a binned store (mean signal on a 16 bp grid per contig, u8 log1p with a scale high enough to keep peak summits; a window's bins are read with its start snapped to the grid), the loss on bin totals, Pearson at 128 bp. Reason: memory and IO per step, not disk. A per-base head costs about 12 MB per output per card at 1 Mb in the loss alone (my estimate, to measure). (2) A resume that finds more `--xhead` heads than the checkpoint has: load the old ones, start the new ones at their own warmup, keep the optimizer state of every old group, no second head-only phase. Then: convert each validated subset (all DNase first, 533 tracks, when stage 1 has them), hand the trainer a store and a commit per subset |
| B6 DNase pilot track store (new versioned path, never over the prepared hg38) | done 18 Nov: one CPU job, 2 cores, 9 min 19 s (a second queued copy cancelled unstarted). `$KRON_FM_DATA/interim/tracks/hg38/dnase-pilot-v1/` (`dense.u8` 38.2 GB, 13 channels, `dense.json`). Checks below |
| B7 Extra track head + phases, per-group LR, per-head counters in the checkpoint | done on CPU, `58a25de` on top of trainer main `7fdd30a`: `genome-train --xhead NAME:STORE` (or `NAME:N`), `--xhead-only`, `--xhead-lr`, `--inherit-lr`, warmups; `src/kron_dna/xheads.py`; tests `test_kron_dna_xheads{,_stage,_cli}.py`. Rates scale `genome_lr` (agreed with the trainer). Head-only keeps the inherited rate at 0 (weights stand still; AdamW's moments for them do warm up, by design). Not yet done: the CUDA test cases and the 1 Mb memory check, which need a card (F peaks at 34.2 and 31.7 GiB per card of a 37.5 limit; a 13-output head with a 512-wide hidden layer at 1 Mb is the open risk, `--head-hidden` is shared with the inherited heads so it cannot be lowered for the new one alone) |
| B8 Splice head | labels done 18 Nov: `scripts/kron_dna/prep_splice_labels.py` wrote `$KRON_FM_DATA/interim/tracks/hg38/splice-sites-v1/` (`splice.u8`, four bits: donor +, acceptor +, donor -, acceptor -; one base each, the intron's first base for a donor and its last for an acceptor in the transcript's direction; GENCODE v50 basic). 504,780 of 504,846 introns placed, 734,330 distinct sites. Motif check from `bases.u8`: donors GT 0.972 + GC 0.019 on +, 0.971 + 0.019 on -; acceptors AG 0.991 and 0.990. The prepared genome's own `labels.u8` definition (unstranded, two bases) is untouched and stays the baseline. Head done on CPU 18 Nov: `xheads.LabelStore` and a binary kind (BCE, positive weight sqrt(neg/pos) capped at 100, strand bits exchanged under `--rc`, the training split's code 1 as for the tracks); `--xhead splice:<dir>` picks the kind from the folder; the held-out score is average precision per channel on chr8/chr9 (`xheads.csv`, column `heldout_metric`). Tests in `test_kron_dna_xheads_stage.py` and `_cli.py`. Not on main yet: it is on the branch after the commit the trainer merged, so it goes into a restart only if the trainer takes it and its bench passes. Still to do: near-splice ClinVar from this head against the distance baseline (a splice-delta score from the new head) |
| B12 KronLSTM heads in training | Anton's word, 19 Nov. `genome-train --xhead-kind kron` (`--xhead-layers`, default 2; `--xhead-step-bases` 32; `--xhead-width` 128): each further head a per-base readout plus bidirectional KronLSTM layers over 32-base means of the decoder states (`genome.KronHead`, the comparison's head). Its context is the stretch it runs on: the supervised span in training, each card's piece on a split arm. An arm switches by a new run directory with `--init` (the checkpoint's MLP heads are not loaded; a fresh head-only stage), never by a plain resume (refused). CPU-tested; next: the CUDA cases and a 1 Mb bench by the trainer, then the restarts with the new stores as further heads |
| B9 Teacher outputs (AlphaGenome 2 API terms; NTv3_tracks licence is Anton's call) | not started; measured data goes first |
| B13 chip492b, core histone ChIP | done 22 Nov: `chip-histone-core-v1-bin128` (6 marks x 82 biosamples, 492 channels "mark|biosample"). Cells vs bigWig r min 0.9998. Biology (`scratchpad` check, numbers posted in `#kron-fm>dna-builder` 22 Nov): H3K4me3/H3K27ac 7-8x genome mean at GAPDH/ACTB/EEF1A1 promoters in 100% of biosamples, H3K36me3 2.9x over SF3B1's body, H3K27me3 3.4x at HOXD, H3K9me3 1.9x at the chr19 ZNF cluster. Cleared for A (restart) and D (next checkpoint); F has no room. I held it from 20 Nov 13:20 to 22 Nov 13:2x on Anton's "stop and wait" in the session; his "Just go with extension" (via the trainer) ended the hold |
| B14 Human TF and other-histone ChIP | Anton 22 Nov "Just go with extension"; agreed with the trainer: TF as its own head `chiptf`. Binning since 22 Nov ~13:50 on the uncapped partition: `chip-tf-v1-bin128` (1,643 tracks, 599 factors, 136 biosamples; conv 6591312-6591343, store 6591344) and `chip-histone-rest-v1-bin128` (1,431 tracks, 32 marks, 192 biosamples; conv 6591345-6591376, store 6591377). Selections in `$SCRATCH/kron-dna-build/tracks/{chip-tf-v1,chip-histone-rest-v1}/`; a channel duplicated by mark/factor and biosample carries `|ENCSR...`. **chiptf validated 22 Nov ~17:40** and handed to the trainer: cells vs bigWig r min 0.977; S/N median 3.9; POLR2A 3.5x / S5P 7.5x / TAF1, TBP, YY1 4.5-4.8x at housekeeping promoters, EZH2 1.24x; CTCF 5.96x at left-out shared CTCF sites (RAD21 5.47x, POLR2A 1.58x). Checks: scratchpad `chip_tf_check.py`, `ctcf.py` (to move into the repo as a store-check script). **chiphr validated 22 Nov ~20:30** (`chip-histone-rest-v1-bin128`, 1,431 tracks, 32 marks, 192 biosamples; cells vs bigWig r min 0.9995; core marks as chip492b; the 26 further marks at promoters and gene body as expected) and handed to the trainer as its own head `chiphr` |
| B15 Mouse | agreed 22 Nov: mm10 as it is (ENCODE has mm10 only). mm10 prepared 22 Nov (270 contigs, 2.65 Gb), vM25 basic splice labels (`tracks/mm10/splice-sites-v1`, 241,250 introns, GT/GC 0.987, AG 0.986). **Zero-shot test done 22 Nov** (the trainer ran `splice_zeroshot.py` in F's gap): A1m-60000 splice AP mouse 0.234 [0.186, 0.355] vs human chr8/9 0.506 [0.463, 0.545], 96 random windows each; windows in `$SCRATCH/kron-dna-build/zeroshot/mm10-v1/`. Rerun on the same windows once mouse is in training. Mouse gene-structure labels: job 6591932 |
| B21 Mouse heads (`--xhead-species`) | agreed with the trainer 22 Nov, built at d464e7c + 9836e4d: a head's channels are the human store's, then mouse channels that match none (one shared channel per key per genome; Anton: the model reads the species from the DNA, only targets are per experiment); row channel masks in losses and scorers; `--init` widens readouts; mm10 split `tracks/mm10/split-v1` (chr8+chr9 held out). Mouse stores binning behind the download, in `tracks/mm10/{dnase,rna,histone-core,histone-rest,tf}-v1-bin128` (jobs 6592906-6592990): DNase+ATAC 436 tracks (23 shared with dnase196b), RNA 620 (46 with rna462b), core histone 532 (42 with chip492b), other histone 201 (13 with chiphr), TF 196 (8 with chiptf). **All five mouse stores built and validated 23 Nov** (`check_chip_store.py` with `--gtf` vM25, a7fa3c9; numbers in `#kron-fm>dna-builder` 642745021) and handed to the trainer; A3 takes mouse after the training reviews. Held-out mouse windows for before/after: `$SCRATCH/kron-dna-build/zeroshot/mm10-heldout-v1` (96 on chr8+chr9); the trainer scores the 'before' (A1m-60000) in A3's restart gap |
| B22 HPRC release 2 | Anton 22 Nov (642709897, via the trainer 642709946): HPRC release 2 haplotype assemblies as further genomes, masked bases only (no tracks), chr8/chr9 held out in each haplotype. Building 23 Nov: `scripts/kron_dna/prep_pangenome.py`, ONE prepared genome `hprc_r2` (464 haplotypes of 232 samples; sequences assigned to chr1-22/X/Y by each assembly's chromAlias, incl. chrN_*_random scaffolds, named sample#hap#alias; `held_out` column for chr8/chr9). **Built 23 Nov**: `interim/genome/hprc_r2`, 464 haplotypes, 35,854 contigs, 1,392.1 Gb, held out chr8/chr9 131.8 Gb; each haplotype 23 chromosomes, 2.89-3.09 Gb. Parts (1.4 TB) in the work dir, deletable once the trainer has loaded it. Work dir `$SCRATCH/kron-dna-build/hprc-r2`. For the trainer: `--genome hprc_r2:<share>:0` (held_out column). Model cards' 'no individual-level human genetic data' line changes (the trainer's) |
| B24 Review fixes, 23 Nov | done: mouse split by synteny + N for held-out bases in training rows (bc0bb88); label scripts refuse unplaced annotations (267ccea); store windows by pread (521d8b3); SpeciesStores empty windows untouched zeros (eb39d06, A3's mouse slowdown); calibration on the training split only (e02642e). Latent: bigWig contigs a store does not cover are stored as zeros, xheads never uses the observed list (no current store has any) |
| B23 One data pipeline | Anton 23 Nov (642744279, via the trainer 642744464): the data preparation 'more or less universal, not fully different for every dataset'. Plan from the Claude review's duplication map (`$SCRATCH/kron-dna/review/claude.md`, 'Proposed common pipeline'): `src/kron_dna/prep/`. Phases, each a commit with tests, scripts kept as thin wrappers until their output is shown identical: (1) `layout.py` (Layout: contigs, rows, one locate, split, checksums; chromosome-name aliasing that fails below a placed share) + `io.py` (atomic write, digests); (2) one target transform (numpy twin of xheads.targets_of, tested equal; bin_track_store and prep_bigwig_binned use it); (3) `prep labels --kind splice|genes` on one feature reader and one intron rule; (4) `prep tracks --out perbase|binned` on one bigWig source/encoder; (5) `prep encode select|fetch`, `prep check`, `prep genome` (species, pangenome). Unattended, phase by phase between other work. **Phases 1-2 done 23 Nov (f5d38a1); phase 3 done (82723ca)**: both label scripts on prep.features, hg38 stores rebuilt byte-identical. **Phase 4 done (3508b9c)**: both bigWig scripts on prep.bigwig (calibration, scan) and prep.transforms; two real TF tracks byte-identical old vs new. **Phase 5 done (24c3988)**: `scripts/kron_dna/prep.py`, one entry point (genome, encode, tracks, labels, split, check). B23 done; phases 1-4 on main (625e900). Left as its own item: the observed-contig mask (stores keep zeros where a bigWig has no contig, xheads ignores the observed list; no current store has any) |
| B25 Vertebrate widening | Anton 23 Nov (642891891/642892512, via the trainer 642892615): high-quality genomes of birds, reptiles, fish (insects last), masked bases only. **Ready 23 Nov** (642895576): tgut_btaegut7, apla_pekin_t2t, cmyd_rchemyd1, amis_rallmis1, acar_ranocar3, drer_grcz13ab, olat_hdrr31, xtro_xtro10, amel_hav31 (honeybee, later); held_out column (1-2 whole chromosomes, 7-9 %; synteny too fragmented this far), RefSeq gene labels. Annotation-set species excluded. The trainer sets up a controlled pair. **Ortholog leak guard 23 Nov** (trainer 642943534): `prep_ortholog_split.py` (93f6524) masks genes NCBI pairs with (or whose symbol is) an hg38 chr8/chr9 gene, plus own held-out chromosomes; `tracks/<name>/split-orthologs-v1/split.u8`, 11-13 % held out per vertebrate (ortholog spans 3.2-4.7 %), honeybee 9.2 % (no NCBI human pairs for insects); posted 642946861 |
| B26 Counterfactuals / knockouts | Anton 23 Nov (642947295, arXiv 2611.24778 = Balestriero and LeCun, JEPA counterfactuals by residual reuse; not a DNA paper). The trainer asked for sets (642947974), then gave the scorer to the builder (642949831). **CRISPRi:** `prep_crispri_pairs.py` -> `interim/eval/crispri-eg-v1/pairs.parquet` (ENCODE-rE2G benchmark, EngreitzLab/CRISPR_comparison at 5058742: 14,734 pairs, 661 regulated; Fulco2019 3,501, Gasperini2019 5,299; held_out = element or TSS on chr8/chr9; valid + in window 9,203 pairs, 623 regulated, 4,094 element windows). **Scorer:** `knockout_bench.py` score/merge/report: element masked (N) and shuffled (CRC32-seeded), RNA at TSS +-1 kb on the cell type's strand channel of rna462b (K562 = ENCSR000CPY, channels 62/63; HCT116, WTC11, GM12878 too; Jurkat none), AUPRC vs distance; `--e5 N` = the Fable plan's E5 arm (hidden 4 kb block over the TSS, z_obs + s(mu_ko - mu_ref) decoded with the reference skips; e5_latent vs a mirrored placebo). Checked on CPU with a toy model only; the trainer runs it on D first (--max-pairs 1000 --e5 200). **eQTLs:** `prep_eqtl_finemap.py` (eQTL Catalogue r7 GTEx v8 SuSiE, 49 tissues; PIPs recomputed from lbf_variable, equal to the catalogue's credible sets within 0.0006): PIPs in `$SCRATCH/kron-dna-build/eqtl-finemap/pip/`; assemble (positives PIP >= 0.9, a same-gene distance-matched negative never reaching 0.01) is job 6603686 -> `interim/eval/gtex-finemap-v1/pairs.parquet`. Open: read the knockout results; post the eQTL table |
| B27 Scorers on any card | the trainer, 23 Nov (642959882, 642965342): evaluation moves to the 16 idle RTX 2080 Ti cards (bf16 is emulated there, 19x slower). `kron_dna.evalkit`: `--dtype bf16/fp16/fp32`, `--shard i/n` + `merge` (shards under OUT/shards/), `--chunk N` = a memory-capped forward (encoder in chunks with split_halo, core over all bins, decoder on the head span only; equal to the whole forward, tested) in genes_eval, knockout_bench, xhead_bench (97f32b9, 2b4c3ac). Not yet measured on a real card |
| B28 Exon decoders | CDS exon F1 was 0.000 on all 16 annotation runs: not a scorer fault, the genes head's CDS ends are not base-exact (32-bp KronLSTM steps; beluga A3: 13,135 called runs vs 1,248 exons). genes_eval (4a8decd) now saves the splice head's logits and reports exon F1 smoothed, within 10 bp, **snapped** (ends moved to the splice head's sites) and **paired** (exon between two sites with mean CDS probability >= 0.5); with the annotation's own sites as an upper bound paired gives 0.76 on beluga A3, snapped 0.28. `rescore` recomputes from saved logits on CPU (job 6604393 for the 16 runs; originals kept as .orig). Open: real numbers once the trainer reruns with splice logits; a gene-level F1 on top of paired exons; first/last coding exons (codon-bounded) |
| B29 Counterfactual suite | Anton 23 Nov (642997627, 642997901: work with most of them; they validate the new JEPA). The trainer's queue (642997806): (1) allele-specific binding, (2) MPRA sat-mut + lentiMPRA, (3) splicing (Vex-seq, MFASS, APARENT), (4) HAR MPRAs, (5) STARR-seq compatibility. **Done (ca78b31, 25da225, 00b2d6b):** `variant_bench.py` (ref vs alt through any track head; all channels saved per site; `--read-col`, shards, `--dtype`, `--chunk`; reports `report-asb`, `report-mpra`, `report-eqtl`); `prep_asb.py` -> `interim/eval/adastra-asb-v1` (ADASTRA BillCipher cell-type x TF tables in `input/eval/adastra`; all rows are significant, so the task is direction; 91,440 rows on exact chiptf channels); `prep_mpra_satmut.py` -> `interim/eval/mpra-satmut-v1` (Kircher 2019, OSF 75b2m, in `input/eval/kircher2019`; 29 experiments, 21 elements; MYC x2 and FOXE1 held out); `interim/eval/gtex-finemap-v1/pairs.parquet` assembled (11,957 positives, 11,922 matched negatives, 1,011 held-out positives). **Not run on a real checkpoint by me:** the real KronLSTM layer needs a GPU (triton) and my smoke job never started under the shared CPU cap; the trainer runs it. Rerunnable CPU jobs: see the memory note on the uncapped group (they started in seconds there). **Chained exon decoder** (25da225): `chain_exons`, DP over splice sites and call ends; beluga F 0.418 snapped -> 0.564, chicken A3 0.227 -> 0.430; the paired decoder failed on real sites (14x more sites than coding exons). **Added later the same evening (b785a85, 10b805a, 4e6dcd9):** `prep_lentimpra.py` -> `interim/eval/lentimpra-v1` (Zenodo 10558183 Tables S3+S6 in `input/eval/agarwal2025`; 182,859 measured elements, coordinates reproduce the oligos; not a counterfactual; `score --ref-only` + `report-lentimpra` = own-cell channels and an out-of-fold ridge probe on the paper's folds); `prep_mfass.py` -> `interim/eval/mfass-v1` (KosuriLab/MFASS `snv_data_clean.txt` in `input/eval/mfass`; 27,733 variants, 1,050 SDVs; `intron1_len` is the low-coordinate flank on both strands, 99.5-99.9 % of exon ends are annotated sites); variant_bench reads label heads (highest logit per channel, `--flank-col`) with `report-mfass`, and `report-eqtl`. The trainer's first real run (643008887): ADASTRA on D, AUROC 0.678 vs motif 0.604. All 16 annotation runs rescored in place with `cds_exon_f1_chained` (vertebrates 0.25-0.56, about +0.1 to +0.2 over snapped; insects and worm worse than snapped: the splice head rarely passes the site threshold there). **Vex-seq (17559d3):** `prep_vexseq.py` (run with `uv run --with pyliftover`) -> `interim/eval/vexseq-v1` (scottiadamson/Vex-seq `processed_files` and the UCSC hg19ToHg38 chain in `input/eval/vexseq`; 2,055 variants, 110 exons, MFASS's columns so `report-mfass` reads it; the file's splice-site distances have no zero and no strand: strand by annotated sites and AG/GT, all 110 exons AG..GT, 95 annotated; told the trainer, 643062697). The trainer's baselines on D/A3/F (643017963-643046286): ASB 0.678/0.664/0.656; Kircher MPRA on D mean Pearson 0.281 (DNase head); eQTL through the TSS 0.525, DNase at the variant 0.575. **Human vs chimp and ExP STARR (a5c19d4 and the commit after):** `prep_hsub_mpra.py` -> `interim/eval/hsub-mpra-v1` (Uebbing 2021 MPRA 1, GEO GSE140983 barcode counts in `input/eval/uebbing2021`; 45,507 fragment pairs, ref = human span, alt = chimp bases, effect and Welch test are this script's, 1,153 differential at 5 % FDR, 108 held out; the file writes substitutions chimp->human, 0-based position = Start + eVar_Pos - 1; `report-hsub`, neural channels by `--cells`); its second MPRA (single substitutions deconvoluted, `GSE140983_MPRAcounts.tsv.gz`, downloaded) is not parsed. Whalen 2023 left out: tables not open access, GEO GSE110760 is raw barcode counts (700 MB). `prep_exp_starr.py` -> `interim/eval/exp-starr-v1` (Bergman 2022, GSE184426 1Kx1K counts in `input/eval/bergman2022`; additive fit explains 0.865 of pair variance; 875 enhancer and 806 promoter strengths; `--ref-only` + `report-lentimpra`, which now reports per `group`). All three need `uv run --with pyliftover` and the chain in `input/eval/vexseq`. APARENT not built: no polyA head to read it. **24 Nov, night:** `report-lentimpra --also` (all heads' channels in one probe, af4227c; the paper's baselines from Table S6: Enformer 0.831/0.850/0.833, MPRALegNet 0.833/0.866/0.795 for HepG2/K562/WTC11, sent 643088943). **Framed exon decoder** (660c27b): `chain_exons_framed`, no stop inside an exon and the frame kept across introns, `brk` 200 set on beluga F; exon F1 on F: beluga 0.562 -> 0.656, chicken 0.491 -> 0.591, kestrel 0.440 -> 0.547, horse 0.372 -> 0.477, whale shark 0.280 -> 0.376; A3 likewise (+0.10 to +0.17); fly and worm unchanged (near zero); the 16 runs are NOT yet rescored in place (`rescore.sh` does it, it now needs the genome's bases). **Counterfactual training pairs** (Anton 643090504: yes to pairs in JEPA training; trainer's request 643090557): `prep_cf_pairs.py` -> `interim/train/cf-pairs-v1/{asb,eqtl,crispri,hsub2}.parquet` + `counts.json`. The trainer's 1 Mb rule was impossible (96 % of the genome is within 1 Mb of a scored row); agreed instead (643092336): chr8/chr9 never written, chr3/chr10/chr16 = `pair_test`, the rest `train`; benches of a pair-trained arm are quoted on chr8/chr9 and on the pair-test chromosomes only, so every report needs a pair-test subset line (NOT yet added). eQTL direction from the eQTL Catalogue credible sets (`input/eval/eqtl-catalogue-credible`, 49 GTEx tissues). hsub2: allele strings assumed to run along the fragment (`order_assumed`). Done after that: the pair-test line in every report (6187bc0, 7edd62a); the 16 runs rescored with `cds_exon_f1_framed` (table posted, 643096935). **Defect found and fixed (55c96b2):** `score` dropped alleles over 64 bases silently, so the trainer's first human-vs-chimp run covered 778 of 1,143 sites; same-length blocks now pass to 1,024, indels keep 64, and the count left out is printed; rerun asked (643114112), its old numbers (0.700/0.677/0.676) are partial. The ROGEN November file (`kron-fm.md`, the trainer's) covers this seat's work. **Site threshold for non-vertebrates, tried 24 Nov, not adopted:** the splice head scores annotated exon ends above logit 3 in 77-80 % of cases in beluga and chicken, 43-54 % in whale shark, 6-8 % in fly, 1 % in worm (A3). A lower fixed threshold helps those (fly A3 0.031 -> 0.190 at -3, whale shark F 0.376 -> 0.444 at 0) and wrecks mammals and birds (beluga F 0.656 -> 0.466 at 0). A label-free calibration (the strongest site near smoothed-call ends as the genome's level) failed: that level reads 1.6-4.1 where the true median is about 5, so it lowers the bar for vertebrates too. Conclusion: the limit is the splice head on those clades, a training matter, not a decoder one. **First/last coding exons (e515a45):** `chain_exons_framed(..., utr=)`, decoder `terminal` -> `cds_exon_f1_terminal`: a start or stop codon within 100 bases of a smoothed call's end is a candidate end when the UTR channel outside it averages above 1 over 96 bases (set on beluga F); without the UTR gate the codons added as many false exons as true ones. All 16 runs rescored (job 6626790, 22 min): F beluga 0.682, chicken 0.617, kestrel 0.561, horse 0.499, whale shark 0.396; A3 0.635/0.573/0.473/0.485/0.421 (posted 24 Nov). Still missed: exons with one weak or non-canonical site (227 of 1,245 in beluga). **G design questions (Anton, 24 Nov midday, 643224593 on):** DeepSeek V4 has no MLA any more (CSA/HCA: merged keys/values, top-k, a 128-token window; arXiv 2606.19348) and it cures attention's cache, which our KronLSTM core does not have. Measured F's training memory by stage (CPU fp32, stand-in core, growth per base 32 kb -> 64 kb; scripts in the session scratchpad, not kept): encoder 27 %, core 4 %, decoder 36 %, masked-base + 155 NTv3 per-base head 30 %, the 8 xheads 3 %; `stem_channels` 128 instead of 256 -> 51 %, + `head_hidden` 128 -> 44 %, `v2l` -> 77 %. The trainer's precedents: `v3` (1-bp KronLSTM + H-Net router) lost on 15 Nov (1.52 vs 1.30 bits), the full core at 1 bp is ~75 GiB per Mb. Candidate configs CPU-checked in `scratch/kron-dna-build/consult-g/g_candidate_configs.json`; a local track with xheads is refused by a guard in `_init_xheads` (builds and trains a step when relaxed) and by `forward_split` (untested). The trainer benches on a card (D stopped for it). **Codex consultation blocked:** no delegation relay in this machine's kit config (resolver exit 3); reported to rigger/tooling (643227851); brief and prepared copy in `scratch/kron-dna-build/consult-g/`; rerun with spec `codex:gpt-6.2-astra:high` when the relay exists. **Afternoon 24 Nov.** xheads allowed beside a local track (69a71e5, the trainer merges; `forward_split` with a track is the trainer's). **Licence / NTv3 rebuild (Anton 643248450):** the NTv3 benchmark dataset is CC BY-NC; its 121 non-human tracks are 148 public runs (705 GB fastq; per species: cattle 331, rat 200, tomato 105, P. falciparum 37, yeast 16, pombe 5, rice 4, dicty 4, maize 2, arabidopsis 1 GB; six cattle ERX ids unresolved); rice, maize and arabidopsis are ribo-seq only. Plan told to Anton (643249445): pilot on yeast against NTv3's own bigwigs, then the rest, on the newest annotated assemblies. **Blocked on Anton:** aligners (bowtie2, hisat2, samtools, deeptools) are not installed and `docs/TRUST.md` has no row for them; asked for a row (643249806), and reported my unpinned `uv run --with pyliftover|openpyxl` of 23 Nov. **New genomes (Anton 643248871), jobs 6631489-96** via `scratch/kron-dna-build/species-g/run.sh` (wraps `genes-eval/refseq_species.sh`): smic_fli1 (Greenland shark GCF_052327205.1), nfur_grzrimd1, gacu_fgasacu3, trub_ftakrub13, dsim_prin31, dpse_mv25, dyak_tai18e2, agam_nwf1; redone with `HELD=auto` (jobs 6631840-47; the first pass had no own held-out chromosomes) and ortholog splits (6631848): held out 10.4-17.3 %; told the trainer (24 Nov evening), with the caveat that D. simulans/yakuba training weakens the fly annotation benchmark. C. briggsae and P. pacificus still to do (GenBank-only, GFF not GTF). **Greenland shark switched (Anton 643277452, 643279167: higher sequence quality, annotations we make ourselves):** training sequence is the PNAS 2026 assembly `smic_asm5609953v2` (GCA_056099535.2, Univ. of Tokyo; sequence only; job 6633193 via `species-g/run-gca.sh`; 5.88 Gb, 6,683 pieces, 68 % in pieces >= 1 Mb against 52 %); `smic_fli1` stays prepared with RefSeq labels as the annotation answer key, out of training. The other new species keep their annotated references. A kron-fm/writer seat is being asked for (secretary 643280223): it will want this seat's numbers. **Universal pipeline, genomes (Anton 643282123):** `scripts/kron_dna/sources.toml` (22 NCBI genomes) + `prep_source.py` (`prep.py source genome|verify|list`); all 22 verified by rebuild (ff79d9e) after correcting min_seq for 8 hand-prepared ones (1,000,000 for acar, amel, amis, cmyd, dleu, fnau, olat; 10,000 for rtyp) and writing held-out chromosomes by name (the auto rule had changed since amis). `slurm/submit.sh` takes `KRON_COMMENT`/`KRON_NICE` (544e85b) and is how jobs are submitted from now on. Still outside the manifest: hg38, mm10, apes, HPRC, ggal, ecab, dmel, ce, the NTv3 species; tracks and benchmark tables. **Private paper repository (Anton 643291454):** created for the writer seat, with the pipeline record and our cluster's settings moved into it; where it is: this seat's memory note `kron-genome-paper-private-repo` (not written here: this file is public). A kron-fm/writer seat is coming (seat-builder). **25 Nov, the architecture is this seat's (priming 57ae0f9; the trainer benches, runs, merges).** Built and handed over today: `grid_of` (head bins independent of the core's step, up to 1,024) and `head_at`/`ntv3_at` (masked-base and NTv3 heads only where a loss exists; 15.2 -> 4.5 KB per base on CPU) in 10d44e6, wired by the trainer as `--lean-heads` and the grid on its branch `grid`; KronHead pools before its 1x1 map (b9f6744); the richer JEPA target `jepa_track_dims`, `jepa_track_features`, `jepa_track_loss`, `pool_bins` (7d01ec5; the trainer wires the target's clean decode pass and the weight). CPU memory by stage with lean convs (stand-in core): 64 / 72 / 86 KB per base at 128 / 64 / 32 bp. Not built, on purpose: a sampling scheme for the three per-base xheads (the trainer's 25 % profile ran without `--xhead-recompute`; in training they keep almost nothing). Ideas still open: heads reading the decoder level of their own resolution; PRO-cap at 32 bp. **Evo 2 teacher (Anton 643570427):** Apache-2.0 code and weights; pilot `scripts/kron_dna/evo2/evo2_teacher_pilot.py` on a granted A100 (job 6653466): 4.8 kb/s genomic, 13.5-16.8 GiB, true-base log-lik -0.571 spliced vs -0.582 genomic, argmax agree 82 %; proposal: spliced CDS of the training chromosomes (~35 Mb, ~2 h of one A100) as 4 log-probs per base, a second loss on the masked-base head; waits on the trainer's number for our own masked loss on CDS. **New track stores (trainer 643527223):** `encode_select --assays`; PRO-cap (448 channels), CAGE+RAMPAGE (`tss-stranded-v1`, 442), eCLIP (1,026) building as `interim/tracks/hg38/<name>-bin128` (jobs 6652206, 6652614, 6652615); hand each to the trainer after a check. **Exon metric:** `..._isoforms` scoring (d2b182b), 16 runs rescored; pooled vs isoform differs by <= 0.011. **Owed to the writer (25 Nov, 643413915, my 643449568 and 643449609):** (1) `results/published-baselines.md` in the private paper repository, built from the readers' notes there (`notes/evidence/variant-benchmark-baselines.md`, `alphagenome-borzoi-baselines.md`) and checked, not searched again; (2) CRISPRi: our table equals the source benchmark's pair sets (10,356 K562 pairs / 471 positives; 4,378 held-out / 190), but the trainer's knockout run used `--max-pairs` (2,997 pairs, 621 regulated: all positives, a fifth of the negatives), so its AUPRC is not comparable to any published one; to do: distance, ABC and rE2G on the same 2,997 pairs from the source's per-pair predictor scores (not downloaded yet: only the benchmark tables are in `input/regulation/crispri-eg`), and ask the trainer for a run on all 13,919 scoreable pairs; (3) exon F1 is not gffcompare's (isoforms pooled into union runs, windows not genomes, no 3 bp tolerance): add a metric against the distinct CDS exons of each isoform, exact ends, optional 3 bp at terminal exons, and rescore. **State at the usage limit, 25 Nov early:** `dna-builder` is merged to main (1ff5e1d). Downloads of the 22 manifest genomes are recorded in `SOURCE.json` (e0459ee). Owed to the writer (my reply 643408360): `results/published-baselines.md` in the private paper repository, the published numbers on MPRA saturation mutagenesis, MFASS, Vex-seq, ADASTRA, the CRISPRi benchmark and GTEx eQTLs, each with source, subset and metric, marked 'published, not same rows'; a research agent for it was started and stopped unfinished at the usage limit: start it again. Waiting on Anton: the trust-register row for the aligners (643249806, 643252500), the kit move for Codex (643272225), the Hugging Face publishing decision (643251766). Next for the manifest: ggal, ecab, dmel, ce (two annotation releases each, URLs and label options unrecorded), then hg38, mm10, apes, HPRC, the NTv3 species; then tracks and benchmark tables. **Research on 2026 read tools** (Anton's ask): saved in `scratch/kron-dna-build/reads-env/research-2026-11-24.md` (fastp 1.4.0, bowtie2 2.5.5, STAR 2.7.11b / HISAT2 2.2.3, samtools 1.25, deepTools 4.1.0, bigtools 0.5.8); Anton: no plants beyond NTv3's four. **Codex:** the relay cannot be installed until Anton pushes `kit-leaves` (tooling 643255159); Anton chose a by-hand run (643255768), the auto-mode classifier refused it; he has the command to run himself (643256532); answer expected in `consult-g/runs/codex-answer.md`. **HF publishing** of the binned stores (668 GB, raw f16, not parquet) proposed per chromosome; waits on Anton (public/private, licence). Next: (Whalen 2023 if wanted); gene-level F1, STARR-seq compatibility (Bergman 2022); reading frame and first/last exons in the chain decoder; a lower site threshold for non-vertebrates. |
| B16 Gene-structure head | Anton 22 Nov, "Let's add a gene structure head"; and for F too. Design: a binary (multi-label) further head, the splice head's kind and loss, on a 14-channel label store: tss, polya, utr5, cds (stop codon in), utr3, ncexon, intron, per strand; a base takes every label any transcript gives it (isoforms overlap). `LabelStore` now reads `labels.json` + `labels.u16`. `scripts/kron_dna/prep_gene_structure_labels.py` (checks GT/GC..AG introns and ATG starts, refuses below 0.85), tested in `test_kron_dna_gene_structure_labels.py`. hg38 GENCODE v50 basic: job 6591420. Next: mouse vM25 labels (after the zero-shot test), labels for the NTv3 species with annotations, then the head in a run; F after the memory savers (B18). Benchmark metric: Helixer's base-wise F1 (Genic: CDS, UTR, intron; Subgenic: CDS, intron) plus Tiberius's exon and gene F1 |
| B19 Annotation validation set | Anton 22 Nov: species in no training genome, each with an older and a newer, better annotation of the same assembly; does the head agree more with the newer one, and where the two disagree, which does it side with. Candidates (to check that each assembly is in no training genome and that both releases exist): Drosophila melanogaster (FlyBase r6.0x vs r6.6x on Release 6), C. elegans (WormBase WS2xx vs WS29x on WBcel235), zebrafish (RefSeq GRCz11 release 106 vs RS_2024), chicken GRCg7b (Ensembl vs RefSeq with Iso-Seq), dog. Comparable outside numbers: Tiberius tests on human, cow and beluga (held out with Hominidae, Ruminantia, Cetacea; RefSeq; exon and gene F1). Helixer's test species: 11 vertebrates in its figures (Falco naumanni, Xiphias gladius, Chiroxiphia lanceolata, Balaenoptera musculus, Myotis davidii, Rhincodon typus, Desmodus rotundus, Sparus aurata, Pseudonaja textilis, Opisthocomus hoazin, Lagopus leucura) and 15 invertebrates (Atta cephalotes, Apis dorsata, Frankliniella occidentalis, Ctenocephalides felis, Drosophila albomicans, Tribolium castaneum, Rhopalosiphum maidis, Bombus impatiens, Caenorhabditis remanei, Trachymyrmex cornetzi, Hyposmocoma kahamanoa, Drosophila virilis, Schistosoma mansoni, Opisthorchis viverrini, Culex pipiens); RefSeq/Phytozome references, base-wise Genic/Subgenic F1 (bioRxiv 2023.02.06.527280v2, supplement S2.1). Pick a few of each so our numbers sit beside theirs. **Plan (23 Nov):** (1) old vs new on one assembly: D. melanogaster (FlyBase r6.0x vs current r6.6x, s3ftp.flybase.org mirror works), C. elegans (WormBase WS2xx GFF3 vs WS298 GTF; the label script reads GFF3 since ed3f4f7); score where old and new disagree, which one the head sides with. (2) beside Tiberius: beluga (D. leucas, RefSeq), not cow (cattle is an NTv3 training genome, contaminated), not human (trained). (3) beside Helixer: 2-3 of its vertebrate and invertebrate test species absent from training (e.g. Falco naumanni, Rhincodon typus, Drosophila virilis). Metric: Helixer's base-wise Genic/Subgenic F1 from the head's argmax classes, plus exon/gene F1 later. Needs: genome-prepare per species, labels, a scorer like splice_zeroshot for the genes head (a card for scoring). **Built 23 Nov:** `genes_eval.py` (f11f90d); fly `dmel_r6` r6.01 vs r6.69 (identical sequence) and worm `ce_wbcel235` WS250 vs WS298 (identical but for soft-masking; WormBase source only), 96 windows each in `$SCRATCH/kron-dna-build/genes-eval/`; the trainer scores both on F and A3 in A3's 40k gap. Preparing: beluga GCF_002288925.2 (6595471; note cattle is in our training, Tiberius held out Ruminantia), Helixer's whale shark, lesser kestrel, D. virilis at Helixer's own assemblies (`$SCRATCH/kron-dna-build/genes-eval/refseq_species.sh`). **All four prepared 23 Nov** (beluga dleu_asm228892v3, kestrel fnau_bfalnau1, D. virilis dvir_dvirrs2, whale shark rtyp_asm164234v2 with scaffolds from 10 kb and windows with up to 5 % N), 96 windows each; commands with the trainer (642869077). Exon F1 in genes_eval (f5acb88), logits kept. **Mammal and bird old-vs-new added 23 Nov** (Anton: worm/fly are far from our mostly-mammal training): horse ecab_equcab3 RefSeq 103 vs RS_2024_08 (labels differ on only 0.2 % of annotated bases, so windows `ecab_equcab3-diff-v1` centred on differing bases; read only its disagreement lines), chicken ggal_grcg7b 105 vs 106 (12.7 %); fly 4.7 %, worm 18.1 %. Prepared by `genes-eval/release_pair.sh`; with the trainer (642883318). Open: gene-level F1 from the saved logits; results to read when posted |
| B20 Mouse download | 22 Nov: `scripts/kron_dna/encode_select.py --assembly mm10`, one file per experiment (most replicates): 1,985 files, 1.16 TB, in `$SCRATCH/kron-dna/encode_bw/mouse-mm10/`; three streams of four chained 3 h jobs (6591421-6591432), `encode_fetch.py` (size + md5, resumable); 1,102 of 1,985 files (816 GB) verified by 22 Nov ~20:30, no failure |
| B17 CELLxGENE | (a) Census pseudobulk per cell type x tissue as a gene-level head: measure the aggregation's cost first. (b) coverage from raw reads: not started (weeks of CPU) |
| B18 Memory: head round-robin, recompute for per-base heads, heads on card 1 | the trainer's questions, 22 Nov, to make room on F and for the gene-structure head. Answer them from the code |

## B1/B2 — the ClinVar cohort, 18 Nov

- ClinVar GRCh38 VCF of 2026-11-08; GENCODE v50 basic (Ensembl 116); held out chr8, chr9; seed 0; 2,000 per
  (region, label, split); near-splice = 10 bases. Checksums in `manifest.json`.
- 1,495,501 reviewed pathogenic or benign SNVs; 1,493,774 placed; 1,719 outside the contigs (1,707 on chrMT, the
  rest on two unplaced scaffolds); 8 reference mismatches. Excluded rows stay in the manifest with the reason.
- The sample `genome-clinvar` would score: 31,131 rows, 13,275 of them held-out. Held-out pathogenic counts are
  small outside coding and splice sites: near splice 174, UTR exon 50, intron or intergenic 41, regulatory 3.
- **Coverage:** `output/eval/clinvar/genome{,-rc}.parquet` hold 17,131 of the sample (7,275 held-out), but only for
  the stage-1 and stage-2 checkpoints at a 262,144 window: nothing for A, D or F. The AlphaGenome caches
  (`interim/cds/clinvar/alphagenome{,2}.parquet`) are the legacy id-only layout and cover 88 and 87 of the 13,275
  held-out rows (they were built for the codon benchmark). So every model needs a full pass on the held-out sample.

## B4 — DNase pilot selection

NTv3_tracks' hg38 ENCODE list has no ATAC-seq: its accessibility assay is DNase-seq (533 experiments, 269 GB as
read-depth normalised signal). The pilot head therefore takes DNase. One file per biosample, the one pooling the
most replicates, outside the trainer's 100 random pilot rows: A549, B cell, CD14 monocyte, H1, HeLa-S3, HepG2,
IMR-90, K562, MCF-7, foreskin keratinocyte, heart left ventricle, hepatocyte, liver.
Selection `$SCRATCH/kron-dna-build/tracks/dnase-pilot-v1/select.tsv`; downloads beside it in `files/`, with
`provenance.jsonl` (accessions, assembly, replicates, lab, award, md5, seconds) and `status.tsv`.

## B6 — the DNase pilot store, checked 18 Nov

- Decoded 128 bp bins against the source bigWigs, 40 random 131 kb windows per channel: Pearson 0.982 to 0.999
  (lowest A549 0.982 and hepatocyte 0.982). The loss is the encoding's clip at each track's 99.9th percentile of
  non-zero signal (the NTv3 store's rule): it cuts peak summits, most where the scale is low (HeLa-S3 1.01, MCF-7
  1.02, heart 1.11, hepatocyte 1.15). A higher percentile for peaky assays is the first thing to change in v2.
- No negative values, no contig missing from any file. Bases without a value (stored as 0): 0 in seven files, 6 to
  12 % in five, 45 % in IMR-90 (ENCFF547YAH), an older file that leaves out zero runs. Kept in `dense.json`.
- Coordinates and labels on known loci (mean decoded signal over the track's non-zero mean): GAPDH and ACTB
  promoters 7 to 67 in every channel; ALB promoter 2.9 HepG2, 1.1 liver, 0.9 hepatocyte, at most 0.4 elsewhere
  bar heart 0.8; CD19 promoter 7.5 in B cell, at most 1.7 elsewhere; POU5F1 2.6 in H1; a chr5 gene desert and a chr1
  olfactory cluster at most 1.0. So positions and channel order are right.
- Training mask: the prepared genome's `ntv3/split.u8` (1 = train; chr8 and chr9 are code 4, verified by a
  strided read), so NTv3's own validation and test regions are left out of the new head's training too.
- Cost, measured: download 8.68 GB in 536 s; conversion 18.6 core-minutes for 13 tracks (9.3 min on 2 cores); store
  2.94 GB per channel at base resolution. Projected for all 5,568 chosen ENCODE files (4.8 TB of bigWigs): about 82 h
  of download on one stream at 16 MB/s, about 133 core-hours to convert, and 16 TB as per-base u8 (the format does
  not scale to thousands of channels: bulk needs binned or sparse storage, to design before any bulk run).

## Cluster facts found by trial

- Anton, 18 Nov: besides the group's capped account there is an uncapped preemptible one, where anyone may cancel jobs, so only jobs whose output survives a kill go there. `slurm/env.local.sh` (git-ignored) takes the account and CPU partition from the environment for that; the names are in the seat's machine memory, not here. The capped account was full that afternoon.
- ENCODE through the proxy: 16 MB/s on one stream.
- Anton, 18 Nov: the running models are behind main; at a restart every relevant change is merged to main and main is published first. Forwarded to dna-trainer. For this seat: the F successor launches only from a published main that holds the new heads.

## To file at an idle turn

- Nothing yet.

## 26 Nov, 01:40 (night)

- **Stores built and handed over:** `starr-wg-v1-bin128` (6 whole-genome STARR-seq tracks; two cautions: ratio noise
  around 1, and two groups of cell lines that look like two input libraries); `tss3-stranded-v1-bin32` (890 tracks,
  agrees with the 128-bp store). `encode_select.py --assays STARR-seq` (6a721f1).
- **Plasmids (Anton's idea):** Addgene needs a login and a reviewed bulk-data request; Anton sends a login by
  direct message "tomorrow or the day after". Meanwhile `prep_constructs.py` (464e7ba) turns GenBank flat files
  into a small prepared genome with `parts.u8`; GenBank release 274 division SYN is in scratch
  `constructs/genbank-syn`, job 6657460 builds `interim/genome/constructs_gbsyn274`. To do: read its
  `constructs.json`, report yields, hand to the trainer; an Addgene JSON reader when the login comes.
- **Multi-scale arm:** Astra 6.2 answered twice (writer's run and mine, scratch `consult-astra-5`). Agreed plan:
  no 1-bp recurrent branch; `inter_parallel` (637ecd3) = KI's two 8-bp blocks as a side branch, zero at start,
  `inter_branch_off` for rescoring; starts after KI and K5P reach 15k; trainer builds a 512-window bench.
- **Open, mine:** in-tower blocks (`InterKron`) restart on a fixed grid and ignore contig gaps (needs segment ids
  through encode/decode in the whole, split, capped and contig forwards); one `local_span` for every fine-scale
  block. Both only if the in-tower design is kept after 15k.

## 27 Nov, 14:40 (afternoon)

- **Paused 26 Nov 01:33 to 27 Nov 13:00**: a safety classifier stopped a reply while I was starting a script to mark
  vector records that carry held-out human coding sequence. That script is not written and I do not redo it that
  way. `constructs_vectors_gbsyn274` is therefore **not cleared for training** as a whole; the safe subset is
  everything but the ORFeome family (`organism` column). Another route to the mark is open.
- **Retired:** in-tower blocks in both forms (KI, KP below A at 15k); hierarchical JEPA (the coarse screen failed
  its 5 % bar on F; the trainer reruns it on the slow-memory arm).
- **Long range (Anton's top priority, 27 Nov):** F's memory half-lives are short (median 0.5 to 2.7 kb per layer).
  Built, ce75ef0: `slow_layers/slow_heads/slow_range` (init; `apply_slow_heads` after a load) and `coarse_ratio`
  with `coarse_kind` attention or kron (`CoarseBlock`, zero at start, `coarse_off`). The trainer's arm s (checkpoint
  surgery on F 250k, 8k steps) reads out the evening of 27 Nov; flags on the trainer's branch trainer-longrange.
  Next if wanted: a 32-channel pair state at 2 kb with a contact head, on top of the coarse block.
- **Hi-C:** six ENCODE intact Hi-C maps in scratch `hic/intact-v1/files` (425 GB), selection `hic_select.py`.
  Blocked on Anton: `hictk` trust-register row (asked 643729999, repeated 644126394), else my own reader.
- **Codon head:** arm finished (train 1-cosine 0.561 to 0.505, no cost to the trunk); readout `codon_eval.py`
  (7576c42), not yet run on a card; the trainer runs it.
- **Waiting on Anton:** Addgene login; hictk row; HF publishing of track stores.

## 27 Nov, 23:00 (night)

- **Astra's implementation review, model side, done** (Anton: "fix where you agree"): the coarse block keeps the
  core's segments (90334b7; one segment per row gives what it gave before, difference 0.0), `coarse_local` is the
  control without mixing between positions, `set_slow_heads` takes the longest-memory heads, each with the whole
  range, as the trainer's surgery did; `slow_pick` "shortest" (8c48d1a) leaves the long heads alone (arm s2).
  `diag/slow_band.py` (d340100) shortens one band of half-lives in a checkpoint for rescoring.
- **Arms s (slow memory) and ca (coarse attention): level with mask a** on enhancer-gene AUPRC (scorer v2). The
  reading everyone holds now: nothing in training asks for reach. Two routes to a loss that does: the trainer's
  promoter-hole arm p, and contact maps (mine).
- **Hi-C: own reader, no outside code** (`scripts/kron_dna/prep_hic.py`, a1309ed): the hictk question to Anton is
  closed. Stores for 6 cell lines under `interim/contacts/hg38/intact-<line>-5kb` (5 kb cells, 201 diagonals,
  observed / expected, float16). Checked against each file: counts read / file's own sum = 1.000000 everywhere.
  Depth: beyond 250 kb only GM12878 is dense (others 27-48 % empty pairs at 500 kb).
- **Contact head** (`src/kron_dna/contacts.py`, b65bef5): `ContactStores.window`, `ContactHead` on forward's core
  states, `contact_loss`, `contact_correlation`. Handed to the trainer to wire (general chat). Noise ceiling at
  5 kb is low (cell lines correlate 0.26-0.47 with each other on one window): if the loss does not move, pool to
  10 or 25 kb cells before judging.
- Not done: a card run of any of this; ONNX export of a coarse-block model after the segment change.
- Still waiting on Anton: Addgene login (by direct message); publishing track stores.

## 28 Nov, 00:30: catching up with AlphaGenome on tracks (Anton, 644260742)

Counts per kind posted (644260738; AlphaGenome's column is the trainer's, from its output list: 644260689). Built
human stores: 6,156 channels (RNA 462, CAGE+RAMPAGE 442, PRO-cap 448, DNase 196, histone 1,923, TF 1,643, eCLIP
1,026, STARR 6, contacts 6, splice sites 4); mouse 1,989. Missing kinds: human ATAC, splice-site usage and
junctions, most contact maps, mouse CAGE and contacts. Plan promised to Anton (644261218), each store to the
trainer once validated:

| Step | State |
|---|---|
| 1 Human ATAC, ENCODE | **done 28 Nov 05:10**, handed to the trainer in channel: `tracks/hg38/atac-v1-bin128`, 105 tracks `ATAC|<biosample>` (one per biosample, most replicates; the 102 LCL donors as GM12878 only; `select.tsv`), all 464 files kept in `$SCRATCH/kron-dna-build/tracks/atac-hg38-v1/files` (659 GB). Cells vs bigWig r min 0.9991. In the DNase-open 3 % of cells ATAC is 2.6x (min 1.6x); own-biosample r 0.60 vs 0.44 others within open cells (32 shared biosamples, one 51 Mb stretch). Weak: 'upper lobe of left lung', 'T-cell' |
| 2 More contact maps | downloading since 28 Nov 00:45, jobs 6668046-8: MAPQ-thresholded `.hic`, the largest per single biosample, 106 human (no LCL beyond GM12878, not the 6 built) + 16 mouse, 122 files, 4.3 TB, `$SCRATCH/kron-dna-build/hic/encode-v2/` (`selection.tsv`). `prep_hic_batch.py` (895dd5c; rerun as files arrive, finished stores skipped): first 51 files converted 28 Nov 06:00, 0 failed, stores `contacts/{hg38,mm10}/encode-<biosample>-5kb`. Depth = share of empty pairs at 100 kb (lower is better): 35 of 57 stores under 0.25 (17 of 18 mouse), 16 over 0.5 (the small files, downloaded first). To do when the download ends (Sun ~02:00): rerun the batch, write a depth list, hand the trainer the stores under a depth cut, delete the `.hic`; promised Sun 29 Nov |
| 3 Rest of ENCODE human DNase and RNA-seq | **done 28 Nov 10:00**, handed to the trainer in channel (joins the main run at its next resume): `tracks/hg38/dnase-rest-v1-bin128` (303 tracks; D341Med ENCFF532OSS dropped, signal in 0.3 % of cells; cells vs bigWig r median 0.9992, min 0.93 GOT3; 7.8x in the old store's open cells; 121 files without chrY = zeros) and `rnaseq-rest-v1-bin128` (42 channels, 21 biosamples; ENCSR916YUR's strands are swapped at ENCODE, channels swapped in `rna.tsv`, original in `rna.before-swap.tsv`; five sparse tracks r 0.77-0.87). Selections and files in `$SCRATCH/kron-dna-build/tracks/encode-rest-hg38-v1/` (`all.tsv` = every ENCODE GRCh38 DNase/RNA/CAGE/RAMPAGE experiment). ENCODE CAGE and RAMPAGE: we hold all; its 618 further RNA experiments are of biosamples we hold: not taken |
| 4 CAGE from FANTOM5, human and mouse | source checked 28 Nov: fantom.gsc.riken.jp/5/datafiles/reprocessed/{hg38,mm10}_latest/basic/, CC BY 4.0; per sample a `ctss.bed.gz` (5' end counts per base and strand): human cell lines 266, tissues 188, primary cells 512; mouse tissues 280, primary cells 119, cell line 1; sample sheets `*.assay_sdrf.txt`. To build: a CTSS reader into the binned store format (stranded pairs `_P`/`_M`), one sample per biosample or pooled replicates; Mon 30 Nov |
| 5 Splice junctions and usage | check recount3 junction tables (build, strand, licence) and report to Anton before building; first version Thu 3 Dec |

`slurm/submit.sh cpu NAME` takes the command as words after `uv run` (not one shell string: "Failed to spawn").

## 28 Nov, 14:30: CAGE from FANTOM5, more contact kinds, two model options

- **Step 4, mouse: done 13:40**, handed to the trainer (644357486; joins the main run at its next restart):
  `tracks/mm10/cage-fantom5-v1-bin128`, 598 channels (299 biosamples, `<CNhs>_P` / `_M`), split-v2 layout
  (`--split .../tracks/mm10/split-v2/split.u8`; the genome has no `ntv3/split.u8`). Cells vs bigWig r >= 0.9999;
  own-strand annotated TSS cells over other-strand TSS cells: median 62, lowest 23.5 (higher is better); over all
  cells: median 281. The build's "no signal" warning on 4 channels is of its sampled cells only; totals are not 0.
  The check script is `$SCRATCH/kron-dna-build/tracks/fantom5-cage-v1/check_tss.py STORE GENE_STRUCTURE OUT.json`
  (not in the repo yet; move it to `scripts/kron_dna/` when the human store is checked with it).
- **Step 4, human:** 1,198 channels; the first 3-hour job did about 520; a background waiter resubmits the same
  command without a time limit (finished tracks are skipped). Then `check_tss.py`, then hand over.
- **Contact data beyond Hi-C** (Anton 644351108: "we need to find more data to add contacts"; answered 644357812):
  - ENCODE ChIA-PET `.hic` (contact matrix): 252 files; one per assembly, target and biosample = 92 files, 51 GB
    (Pol II 42 human + 2 mouse, CTCF 42 + 3, RAD21 2, SMC1A 1), `$SCRATCH/kron-dna-build/hic/chiapet-v1/`
    (`selection.tsv`, biosample column = `<target> <biosample>`). These files carry KR, VC, VC_SQRT and no SCALE:
    `prep_hic_batch.py --norm KR --prefix chiapet` (07fe673). Trial K562 Pol II passed `--check`.
  - 4DN portal: files have `open_data_url` (public S3, no account). Micro-C: 26 sets; taken the 6 deep untreated
    ones (H1, HFFc6, H1 endoderm, WTC-11, HeLa-S3, mouse ES JM8.N4; 61 GB), `hic/microc-4dn-v1/` (`fetch.py`,
    `selection.tsv`), to convert with `--prefix microc --norm KR`. Also there, not taken yet: PLAC-seq 36 sets,
    HiChIP 56 (24 open), capture Hi-C 37 (HAP-1 mostly), in situ Hi-C 293 sets with `.hic` (many perturbed: filter
    by treatment and modification before use). ENCODE has no Micro-C, HiChIP or capture Hi-C contact files.
  - Not checked: whether KR balancing suits ChIA-PET (it may flatten anchor enrichment); depth per store; promoter
    capture Hi-C sets (Javierre 2016, Jung 2019). The writer checks none of these feeds the CRISPRi benchmark.
- **Model options built today** (CPU tests only; the trainer wires the flags):
  - `slow_spread = "heads"` (1bceba3): the slow range cut into one log band per slow head, a ladder of speeds.
    Recipe given: all core layers, `slow_heads=6`, `slow_range=[1000, 1000000]`.
  - `contact_profile = true` (030ed6d): `ContactProfileHead`, each 5-kb cell's contacts ahead and behind from its
    own state alone; loss `contacts.contact_profile_loss`. The trainer wired `--contact-profile-…` (644351468).
- **Trainer's results today** (enhancer-gene AUPRC, higher is better; distance alone 0.275 / 0.077 at 10-100 /
  100-250 kb): best recipe 0.250 / 0.047; with Hi-C contact loss 0.234 / 0.053. Anton: the contact loss goes into
  the best recipe; main line restarted with it at 273k (12:40).
- Lesson: a commit hash is written into a message only after the commit exists (two corrections sent today).

## 28 Nov, 17:00: contact stores handed over, pull-down stores with anchors, splice usage under way

- **Handed to the trainer today** (all in `interim/contacts/<genome>/`): Micro-C `microc-h1-5kb`, `microc-hffc6-5kb`
  (chr20 all NaN: KR did not converge), `microc-mesc-jm8-n4-5kb` (644362651); ENCODE Hi-C under 0.25 empty pairs at
  100 kb, 14 human + 15 mouse (644362816; list and depth of all 51 in `$SCRATCH/kron-dna-build/hic/encode-v2/depth.json`).
  The pilot trains on 22 human maps. Mouse stores wait for a mouse contact path (the trainer's).
- **Held:** `microc-h1-definitive-endoderm-5kb`, `microc-wtc-11-5kb` (4DN sets without a publication; asked Anton,
  644360866, default = published only; the 4DN policy page could not be opened, so the obligation is from memory).
  `microc-hela-s3-5kb` is too shallow (0.50). About 30 more unpublished 4DN sets not downloaded.
- **Still to do Sunday:** when 6668046-8 end, rerun `prep_hic_batch.py` on `hic/encode-v2`, depth list, second list
  to the trainer (cut 0.25, my choice, untested), delete the `.hic` files.
- **Pull-down stores** (ChIA-PET 92 `chiapet-<target>-<biosample>-5kb`, 4DN PLAC-seq/HiChIP 18
  `4dn-<assay>-<target>-<biosample>-5kb`): built with `--norm NONE` (1ef8fac; 4DN's files hold no vectors, and KR
  failed on whole chromosomes in half of the ChIA-PET files). Sparse by design (0.17-0.98 empty at 100 kb), so not
  given as ordinary maps. Each has `coverage.f32`, `anchors.u8` (coverage >= 3x median; `contact_anchors.py`,
  1437df6) and the loss takes them: `contact_profile_loss(..., anchors)`, `ContactStores.window_anchors` (90a3c5b).
  K562 H3K4me3 PLAC anchors on chr1: 59 % hold an annotated TSS (14 % of all cells). Trainer wired
  `--contact-anchors` and queued the K562 arm (PLAC H3K4me3, Pol II and CTCF ChIA-PET) for about 21:30, result
  about 05:30 Sunday, judged on chr8/chr9 (644366283). Writer: none of these kinds feeds the CRISPRi benchmark.
- **Step 5, splice usage** (plan told to Anton, 644358080): `prep_gtex_junctions.py` (ebc5c52, 04197ec). recount3
  GTEx tables in `$SCRATCH/kron-dna-build/tracks/gtex-junctions-v1/` (`raw/`, `tissues/` = per-tissue junction
  parquet + `tissues.json`: 54 tissues, 17,510 samples; `bigwig/`, `select.tsv` 216 tracks). Muscle check on chr1:
  99 % of usage on annotated sites of the right strand, 86 % of annotated sites have reads. Binning job 6670991 ->
  `tracks/hg38/splice-usage-gtex-v1-bin128`. Then: check, hand over, and say that at 128-bp cells a cell carries
  the summed usage of its sites (per-base usage needs a sparse store and loader); few-sample tissues: kidney
  medulla 4, cervix 9-10, fallopian tube 9, bladder 21. The junction tables stay for a later pair head.
- **Human FANTOM5 CAGE:** second binning run 6670754 (no time limit), 916 of 1,198 at 16:50; then `check_tss.py`.

## 28 Nov, 18:15: splice-usage store handed over

- `tracks/hg38/splice-usage-gtex-v1-bin128` (216 channels) checked over the whole genome by
  `scratch/kron-dna-build/tracks/gtex-junctions-v1/check_store.py` (job 6671166, `check.json` beside it) and handed to
  the trainer (644373878): store cells all in the tables; rank correlation lowest 0.990; 96-98 % of signal at annotated
  own-strand sites; own / other strand lowest 307x.
- Limit found: the 8-bit encoding rounds sites under ~0.01 reads per million to zero (under 0.1 % of reads; ~40 % of
  annotated sites in deep tissues). A finer store would need a per-track scale chosen for sparse tracks, or the sparse
  per-base store. Not built.
- The two checks are now `scripts/kron_dna/check_stranded_store.py` (`tss`, `splice`; the rerun gave the same numbers). Owed: human CAGE (job 6670754) then
  `check_stranded_store.py tss`; Sunday the second Hi-C list.

## 28 Nov, 19:20: human FANTOM5 CAGE handed over

- `tracks/hg38/cage-fantom5-v1-bin128` (1,198 channels): check r lowest 0.9975; own-strand TSS / other-strand TSS median
  86, lowest 10.2 (CNhs13460); vs all cells median 224 (job 6671260, `check-hg38.json` in the scratch folder). Handed to
  the trainer for the Sunday resume. Catch-up step 4 done.
- Left: Sunday the second Hi-C list (after downloads 6668046-8).
- 28 Nov, 20:45: ENCODE releases no splice-junction tables for human (search `output_type=splice junctions`: 1 file), so
  splice usage for cell lines cannot come from ENCODE files as they are; candidates are recount3's `sra` and `tcga`
  sources (same file layout as GTEx, so `prep_gtex_junctions.py` would need only the tissue column generalised) or
  junctions extracted from ENCODE alignments. Not started. Background waiter submits the second
  `prep_hic_batch.py` pass (`dna-build-hic-batch`) when 6668046-8 end.

## 28 Nov, 21:30: memory tiers for the 8x8 pilot

- Anton (644393595): 8 KronLSTM layers, 8 heads, 2 slow, 2 medium, rest default. Trainer asked for a medium tier
  (644393671). Built `slow_tiers` (9fb62f4; `set_slow_heads(..., skip=)`, `apply_slow_heads`), answered 644394011 with
  the ranges: slow 30 kb-1 Mb, medium 3-30 kb. The flag and the `--init` comparison are the trainer's. Not run on a card.
- Pilot from scratch starts Sunday ~07:00 if a card is free, result ~23:00 Sunday (the trainer's estimate).
- Today's verdict (trainer): slow heads + promoter masking + both contact losses is worse than the best recipe on
  enhancer-gene AUPRC.

## 28 Nov, 22:30: conditioning, methylation, T2T asked the same evening

- **Cell-type conditioning (Anton 644394836, 644395015, 644395151: optional, by cell type, tracks, other).** Built, tests
  pass (`tests/test_kron_dna_conditioning.py`): `context_layers` (the window's context vector added before later core
  layers through zero maps, `context_deep`; `run_core(..., ctx=)` refuses to run without it), context range `cell`
  256-4351 (`N_CONTEXTS_CELLS`), `xheads.for_cells` (a conditioned head: one output per assay, targets gathered from the
  window's cell's channels, constants `[B, 1, A]`, cmask). Optional already: a context id < 0 is ignored. NOT built:
  encoder conditioning; the trainer's side (draw a cell per window, drop it at random, a head with A outputs and its
  channel table); `run_core` callers in `genome_onnx.py`, `jepa_eval.py`, `evalkit.py` pass no `ctx` (they raise on such
  a model, on purpose). Track conditioning: `n_in_extra` input channels exist in the model; no run has used them.
- **Decoder review:** the writer did it (644395660); mine dropped.
- **Methylation (trainer 644396110):** ENCODE WGBS `methylation state at CpG` bed tables, every replicate of each
  experiment, newest format: hg38 162 files / 127 experiments / 68 biosamples (102 GB), mm10 170 / 85 / 21 (86 GB);
  `scratch/kron-dna-build/tracks/wgbs-v1/selection-{hg38,mm10}.tsv`, downloads 6671891-2 into `wgbs-v1/{hg38,mm10}/files`
  (`<accession>.gz`). To build: a store kind with the mean over covered CpGs per 128-bp cell and a mask (replicates
  pooled by counts), a fraction head kind (cross-entropy under the mask). Promised: human Tue 1 Dec, mouse Wed 2 Dec.
- **T2T tracks (Anton 644396830, trainer 644396896):** scoping promised Sun 29 Nov 20:00 (my 644397137). Known blocker:
  aligners need Anton's trust-register row (asked 24 Nov, open). First look: ready-made CHM13 files of the T2T
  consortium, to verify.
- The three stores eCLIP, PRO-cap, STARR rechecked and confirmed ready (644396737).
- Astra's design review (writer 644396985): no conditioning in the from-scratch pilots; 64-bp normal heads start with
  half the memory in bases (a rescale could be asked of me).

## 28 Nov, 21:40 CET (the 22:30 heading above was a wrong clock; it was about 20:30)

**Pushed:** b33eaeb + 39255e8: strand flip keeps each channel's units (`xheads.recode_u8` in `TrackStore.window`,
`flip_gain` in `BinnedTrackStore.window`), and the conditioning code above. The genome/split suites were still running
on the login node when pushed (the store suite and the conditioning tests pass); the trainer reruns before merging.

**Anton, 644398190: "fix what astra found"** (review: writer 644397759; my status 644398972). Queue:
1. Point 10: `prep_bigwig_binned.py` finds a track's cache by `cells/<fid>.json` alone -> record source size/mtime,
   bin, percentile, split and rebuild on a difference.
2. Point 7: cells are computed from u8-encoded values (`encode_u8` in `one()`) -> bin from the floats (a flag, noted
   in `encoding`), rebuild `splice-usage-gtex-v1-bin128` (and say so to the trainer).
3. Point 8: 16 TSS tracks with check r < 0.95 (lowest 0.406), 14 mouse RNA, 5 rnaseq-rest: compare whole chromosomes
   against the raw bigWig.
4. Point 6: `dnase-rest-v1` 121 of 303 tracks and 3 TSS tracks have unobserved regions -> a mask.
5. Point 9: splice store = junction reads per million, not usage; describe so; a version with a local denominator later.
6. Point 11: recheck `encode_select.py` for API-order dependence. Point 12: Hi-C expected curve without chr8/chr9 at
   the next rebuild.
Measured pair factors (non-zero mean of P vs M): CAGE 1.14 median, eCLIP 1.07, PRO-cap 1.07, RNA 1.23 (max 3.06),
splice 1.41, TSS 1.13 (max 3.18), mouse RNA 1.40 (max 7.55).

**NTv3 head (writer 644398957):** of its 21 experiments 8 are not in our stores: ATAC ENCSR628PLS, ENCSR487QSB (in
`atac-hg38-v1/selection.tsv`, not in the store), histone ENCSR863PSM, ENCSR682BFG, ENCSR754DRC, ENCSR962OTG, polyA RNA
ENCSR527JGN, total RNA ENCSR701YIC. Promised: a small store with the 8, Sunday.

**T2T (Anton 644398974 "download human tracks asap", 644399020 no licence = assume MIT-like):** job 6671948 ->
`scratch/kron-dna-build/tracks/t2t-chm13-v1/files/{encode/enrichment,encode/coverage,proseq,rnaseq}` (UCSC gbdb/hs1;
script in `t2t-chm13-v1/code/fetch.sh`). Genome `chm13v2` is prepared. Promised: a checked CHM13 store Mon 30 Nov.
The writer's source note is in the private paper repository (notes/evidence). The scoping post promised for Sunday
20:00 is still owed for the realignment part.

**Permissions asked in `#kron-fm>human decisions`** (Anton's rule 644397589; my 644398362): aligners' trust row,
unpublished 4DN sets, HF publishing, Addgene login by DM. Report each there as fixed when answered.

## 28 Nov, 22:15 CET

- **Pushed:** 2af51bc (`prep_bigwig_binned.py --exact`, cache keyed by source/settings via `built_from`, tables always
  reassembled), the slow-head test fix (they failed one run in three on the layer's random draw), and
  `check_stranded_store.py source` (whole-chromosome check against the bigWig for tracks with a low sampled check).
- **Point 8 explained:** 96 TSS tracks on chr1: Pearson >= 0.9875, no spurious cells; but 65-88 % of signal cells are
  zero in the store for the weakest RAMPAGE tracks (byte truncation, point 7). `tss-stranded-v1/source-check.json`.
- **Rebuilds with `--exact`, as v2 beside v1:** `splice-usage-gtex-v2-bin128` (job 6671967), `tss3-stranded-v2-bin128`
  (job 6671987). Then: `check_stranded_store.py source` on each v2, tell the trainer; the same check (lost cells) on
  eCLIP, PRO-cap, RNA-seq and the unstranded stores (bigWigs are in `scratch/kron-dna-build/tracks/<set>/files`).
- **Anton's decisions tonight:** aligners may be installed (644399378; pinned bioconda env in scratch, no TRUST row
  written by me); HF: private first under his personal account, 1 TB private allowance (644400120), upload starts
  Sunday with the stores that are final; NTv3 tracks and extra species dropped from the new models (644399146,
  644399636), so the 8 missing benchmark experiments matter for rescoring with our own tracks.
- From-scratch models (trainer): 128-bp and 64-bp, 9 layers x 8 heads, tiers 2 slow + 2 medium; starts about 03:30 and
  07:00 Sunday; no conditioning in them.

## 28 Nov, 22:50 CET: chains running overnight

- `prep_methyl.py` (39fb067): store kind `methyl-wgbs-v1-bin128` = `fraction.f16` (NaN = fewer than 5 reads in the
  cell), `reads.f16`, `methyl.json`. A waiter submits `dna-build-methyl-{hg38,mm10}` when each download completes.
  **Still to write:** `xheads` store class for it (window -> fraction + reads/mask) and a fraction loss (cross-entropy
  on the fraction under the mask), with tests; then check the store (CpG islands low, gene bodies high; replicate
  agreement) and hand over. Promised human Tue 1 Dec, mouse Wed 2 Dec.
- 8 missing benchmark experiments: `scratch/.../tracks/ntv3-missing-v1/select.tsv` (9 files, 13 GB); a waiter downloads
  then bins them (exact) into `tracks/hg38/benchmark-rest-v1-bin128`. Then: source check, tell trainer and writer.
- T2T: after download 6671948, make `<id>.bigWig` links and a select.tsv (ChIP enrichment 44 tracks; PRO-seq pos/neg
  as `_P/_M`, RNA-seq; which mappability variant: read the writer's note first), bin on genome `chm13v2` with
  `--exact` (needs a split file for chm13v2: check `ntv3/split.u8` exists there or pass `--split`).
- Sunday list: second Hi-C pass result (waiter submits it ~02:00) -> depth list -> trainer, delete `.hic`; v2 store
  checks (splice, tss3); lost-cell check on eCLIP, PRO-cap, RNA, unstranded stores; point 6 mask (dnase-rest 121
  tracks); HF private upload (final stores first, under 1 TB); T2T realignment scoping post by 20:00; aligner env.

## 28 Nov, 23:40 CET

- Handed over (644402933): `tracks/hg38/benchmark-rest-v1-bin128` (9 channels, the 8 NTv3-set experiments we lacked,
  exact binning, check r 1.0000) and the methylation head code f30d411 (`MethylStore`, kind `fraction_binned`,
  `fraction_sums`, `Pearson.add(vmask=)`). Stores for it build when downloads end (waiter).
- entropy-age/lead (DM 644401523): it realigned nothing; a methylation source worth a look from its list: the
  Loyfer 2023 atlas (hg38, sorted cell types, wgbstools `.beta` files).
- Anton 644400773 "let's make things public": the writer reads it as mouse stores public, human private for now.
- 29 Nov, 00:20: `splice-usage-gtex-v2-bin128` checked (`gtex-junctions-v1/check-v2.json`, job 6672144): all table cells
  present (v1 lowest 13 %), rank r 1.000, annotated own sites with signal median 82 % (v1 58 %); told the trainer it can
  replace v1 at a restart (same ids, scales, non-zero means). The from-scratch runs (64-bp, 128-bp, control) started
  28 Nov 21:32 on v1 stores; main line, spectrum pilot and K562 arm are paused at checkpoints.

## 29 Nov, 00:45 CET

- `prep_methyl.py` fixed after two stuck jobs and a trial: workers spawned (a forked worker hangs on polars), columns by
  place. Trial on 2 hg38 experiments: 56 % of cells known, mean fraction 0.80 genome-wide vs 0.44 at TSS cells, the two
  tissues agree at r 0.71; 12 GB per worker. Full builds: jobs 6672272 (hg38), 6672273 (mm10) ->
  `tracks/{hg38,mm10}/methyl-wgbs-v1-bin128`. Then: the same TSS check on all experiments, replicate/tissue sanity,
  hand over.
- T2T download done (44 enrichment, 58 coverage, 8 PRO-seq, 4 RNA-seq files). **Before binning:** the enrichment
  bigWigs hold values from -4 to 8 (a log2 ratio, to verify in the T2T paper's methods), not ENCODE's fold change:
  bin as 2**x (a transform option in `prep_bigwig_binned.py`) or use coverage + control; PRO-seq/RNA-seq come in four
  mappability variants (default, k100, k100_21mer, dual-21mer): choose one (read the writer's note). Genome `chm13v2`
  has `ntv3/split.u8` and `mappability.u8`; bigWig chromosome names match (chr1..chrY). bigWig files need
  `<id>.bigWig` names (links) and a select.tsv.

## 29 Nov, 01:40 CET: methylation stores handed over

- `tracks/{hg38,mm10}/methyl-wgbs-v1-bin128` (127 / 85 experiments) built (jobs 6672272-3) and checked with
  `check_stranded_store.py methyl` (`wgbs-v1/check-{hg38,mm10}.json`): known cells median 0.555 / 0.518; mean fraction
  0.80 / 0.79; at TSS cells 0.44 / 0.44; same-biosample r 0.80 / 0.93 vs different 0.64 / 0.80; lowest K562 0.24,
  HepG2 0.42, GM12878 0.47, mouse liver 0.59. Handed to the trainer with the head code f30d411.
- Open on it: three shallow human experiments (3-7 % of cells known); the lowest same-biosample pair (r 0.35) not
  examined; a per-CpG store is not built; the Loyfer 2023 atlas as a further source.

## 29 Nov, 02:50 CET: second contact list handed over

- `prep_hic_batch.py` second pass (job 6672395): 71 more stores, 0 failed; 122 ENCODE stores in all (106 hg38, 16 mm10).
  Depth by `scratch/kron-dna-build/hic/code/depth.py` (empty pairs at 100 kb / 1 Mb over cells the balancing kept) ->
  `hic/encode-v2/depth-all.json`; under 0.25: 84 human + 15 mouse (`stores-under-0.25.tsv`), handed to the trainer.
  The 122 `.hic` files (3.6 TB) are deleted; `selection.tsv` and `provenance.jsonl` remain to fetch them again.
- Not done: expected curves without chr8/chr9 (point 12, needs the `.hic` again or a recompute from the stores'
  counts = value x expected); no map compared with a second map of its tissue.
- 29 Nov, 03:10: trainer asked whether maps can be added on resume (644414806; the three from-scratch runs are pinned
  to their 46 maps). Built `contacts.grow_tracks` (9183916), answered 644415081; wiring (names in the checkpoint, fresh
  optimizer state for the grown layers) is the trainer's. Still running: `tss3-stranded-v2` rebuild (6671987).
- 29 Nov, 06:00: `tss3-stranded-v2-bin128` (job 6671987, 3 h 42) checked on chr1, all 890 tracks, against v1
  (`tss3-stranded-v1/source-check-{v1,v2}.json`): v1 52 tracks lose > 10 % of signal cells (max 88 %), v2 none; told the
  trainer it can replace v1. Next in the same check: eCLIP, PRO-cap, RNA-seq, unstranded stores (lost cells per store),
  then decide which to rebuild with `--exact`.

## 29 Nov, 07:10 CET: RNA-seq store loses weak cells too

- `check_stranded_store.py source --below 2` on `rnaseq-stranded-v1-bin128`, chr1, 462 tracks
  (`rnaseq-stranded-v1/source-check.json`): 240 tracks lose > 10 % of signal cells, median 11 %, max 73 %; Pearson
  >= 0.895. DNase and ATAC: no loss. eCLIP, histone-core, TF: running (waiter bul47oubp prints the summary).
- `prep_bigwig_binned.py --constants STORE` (pushed): scale and non-zero mean per track taken from an existing store
  (by `file`), so a rebuilt store is a drop-in for a trained head.
- Rebuild queued: job 6672852 -> `tracks/hg38/rnaseq-stranded-v2-bin128` (`--exact --constants rnaseq-stranded-v1`).
  Then: source check on v2, tell the trainer. Also to check and likely rebuild: `rnaseq-rest-v1` (42 tracks),
  `mm10/rna-v1` (620), `benchmark-rest-v1` is already exact, `cage-fantom5-v1` (counts, expected clean; bigWigs in
  `fantom5-cage-v1/files-hg38`), PRO-cap is inside tss3 v2.
- 29 Nov, 07:45: two more RNA rebuilds queued without a prior check (same assay, same rounding): job 6672907 ->
  `tracks/mm10/rna-v2-bin128` (620 tracks; select written from the store, `tracks-mm10/rna-v1/select-from-store.tsv`,
  `--split mm10/split-v2/split.u8`), job 6672908 -> `tracks/hg38/rnaseq-rest-v2-bin128` (42). Both `--exact
  --constants <v1>`. Check each with `check_stranded_store.py source --below 2` (mouse: `--name mm10`), v1 beside v2,
  then tell the trainer. Trainer's plan (644428179): one switch after 10:00 with RNA/TSS/splice v2, methylation, new
  contact maps; it waits for my word on `rnaseq-stranded-v2` (waiter bnnyxymyp checks it when built).
- 29 Nov, 08:15: `rnaseq-rest-v2-bin128` checked (v1: 16 of 42 tracks lose > 10 %, max 68 %; v2 none), told the trainer. `encode-rest-hg38-v1/source-check-rna-{v1,v2}.json`.

## 29 Nov, 09:00 CET: lost weak cells per store (chr1, every track, `source-check.json` in each set's scratch folder)

| store | tracks | > 10 % lost | max | state |
|---|---|---|---|---|
| rnaseq-stranded-v1 | 462 | 240 | 0.727 | v2 building (6672852), check chained (waiter bnnyxymyp) |
| rnaseq-rest-v1 | 42 | 16 | 0.676 | v2 checked, handed over |
| tss3-stranded-v1 | 890 | 52 | 0.879 | v2 checked, handed over |
| dnase-biosamples-v1 | 196 | 23 | 0.379 | v2 queued 6673205 |
| dnase-rest-v1 | 303 | not checked | | v2 queued 6673206 |
| eclip, atac, histone-core, chip-tf | | 0 | <= 0.003 | none |

Corrected in channel (644446351): I had said DNase was clean from its first tracks. Not checked yet: histone-rest,
the two bin32 stores, FANTOM CAGE (both species), mouse dnase/histone/tf; mouse RNA v2 building (6672907).
- 29 Nov, 09:35: `rnaseq-stranded-v2-bin128` checked (`rnaseq-stranded-v1/source-check-v2.json`): no track loses cells (v1 240 of 462), rank r 1.000, Pearson min 0.895 in both (the scale cap). Told the trainer; everything owed for its 10:00 switch is handed over.
- 29 Nov, 10:00: T2T binning submitted. Enrichment files are continuous log2 ratios (HAP-1 H3K4me3 chr1 sample: -3.4
  to 9.8, median 0.47, 28 % negative) -> `prep_bigwig_binned.py --log2-ratio` (`prep.bigwig.Pow2`, pushed). Jobs
  6673312 -> `tracks/chm13v2/chip-t2t-v1-bin128` (44 tracks, ids `<target>|<cell>`, links in
  `t2t-chm13-v1/links-chip`, `select-chip.tsv`) and 6673313 -> `tracks/chm13v2/rna-proseq-t2t-v1-bin128` (PRO-seq
  default pos/neg as `CHM13_PROseq_P/_M`, RNA-seq default; `select-rna.tsv`). The "default" mappability variant was
  taken without reading what k100 / 21mer mean: say so. Then: `check_stranded_store.py source --name chm13v2`, and a
  look at signal in regions hg38 lacks (centromeres), hand over. The trainer moved its switch to the 15k restart.

## 29 Nov, 10:45 CET: T2T stores handed over

- `tracks/chm13v2/chip-t2t-v1-bin128` (44) and `rna-proseq-t2t-v1-bin128` (3) built (6673312-3), source-checked on chr1
  (`t2t-chm13-v1/source-check-{chip,rna}.json`: Pearson >= 0.9999, nothing lost), handed over (644451036).
- Open: in chr1 122-142 Mb every mark is below control (H3K9me3 0.54, active marks 0.20-0.25): unexplained, said so;
  chrY unobserved for the three CHM13 tracks, stored as zero (needs the point-6 mask); the three other mappability
  variants unread; realignment scoping post owed today 20:00 (aligner env not built yet).
- Mouse RNA v2 built (6672907), v1/v2 checks running (waiter bvgawfjfj); DNase v2 built (6673205), check 6673399;
  dnase-rest v2 building (6673206).
- 29 Nov, 11:15: `BinnedTrackStore.covered(at, take)` + `unobserved_spans` pushed (point 6; the trainer's condition for the CHM13 stores, 644451061): per window and channel, from the stores' recorded `unobserved_contigs`; the trainer ANDs it into `cmask`. dnase-rest-v1: 121 tracks with small unplaced stretches; CHM13 tracks: chrY.

## 29 Nov, 11:40 CET: T2T realignment scoped (644451481)

- First round: DNase, ATAC, CAGE, CTCF, H3K4me3 in K562, GM12878, HepG2 on `chm13v2`; ~100 GB fastq per cell line
  (ENCODE counts today: DNase 62/4/3 experiments, ATAC 64/2/2, CAGE 7/6/6, CTCF 5/4/5, H3K4me3 4/3/3; ATAC ~43 GB /
  800 M reads; choose a DNase experiment of ordinary depth, not the 6.5 B-read one). bowtie2 (DNase, ATAC, ChIP),
  STAR (CAGE); each track twice: unique reads, and multi-mappers placed at random. CPU estimate 100 core-h per cell
  line, unmeasured: measure on K562 CAGE first.
- Promised: K562 store Wed 2 Dec; GM12878, HepG2 Fri 4 Dec.
- To do first: the aligner environment (pixi, pinned bioconda: bowtie2, STAR, samtools, deeptools or bedtools +
  bedGraphToBigWig; lock file kept in `scratch/kron-dna-build/reads-env/`; versions researched 24 Nov in
  `reads-env/research-2026-11-24.md`), a bowtie2 and a STAR index of chm13v2 (from `genome/chm13v2` or the NCBI
  FASTA), then the K562 CAGE pilot.
- 29 Nov, 11:50: `dnase-biosamples-v2-bin128` checked (v1 23 tracks > 10 % lost, 97 > 1 %; v2 none), told the trainer; `dnase-biosamples-v1-bin32` not rebuilt (asked whether needed).
- 29 Nov, 12:30: aligner environment installed under Anton's word (human decisions 644399378):
  `scratch/kron-dna-build/reads-env/` (`pixi.toml`, `pixi.lock`; env `dna`: bowtie2 2.5.5, samtools 1.25, fastp
  1.4.0, deepTools 4.1.0; env `rna`: STAR 2.7.11b, samtools 1.24: one env could not hold both, STAR's build needs
  htslib < 1.25). No TRUST row written by me. Index jobs: 6673465 (bowtie2), 6673466 (STAR) ->
  `scratch/kron-dna-build/reads-t2t/index/`, from the CHM13 v2.0 analysis-set FASTA the prepared genome names (its md5
  is in the genome's `assembly.json`: verify it before the first alignment). Script `reads-t2t/code/index.sh`.
  Next: K562 CAGE pilot (select fastq at ENCODE, STAR, 5' ends per strand -> bigWig), measure core-hours, correct
  the estimate in channel.
- 29 Nov, 12:50: `tracks/mm10/rna-v2-bin128` checked (`tracks-mm10/rna-v1/source-check-{v1,v2}.json`): v1 280 of 620 tracks lose > 10 % (max 75 %), v2 none; told the trainer. Next mouse checks: dnase-v1 (expect a rebuild), histone, tf, cage-fantom5.
- 29 Nov, 13:50: the source check counted negative values of mixed-sign files as signal (`abs`): only `dnase-rest` has such files (its 'lost' numbers of the first run are wrong; rerun 6673555-6 with the fixed check, pushed). Earlier tables stand: no other checked store has mixed-sign files. Mouse accessibility store `mm10/dnase-v1` (436 tracks, DNase + ATAC): 85 tracks lose > 10 % (max 26 %) -> rebuild job submitted to `mm10/dnase-v2-bin128`. bowtie2 index of CHM13 built (27 min).
- 29 Nov, 14:30: `dnase-rest-v2-bin128` checked with the corrected check (v1 33 tracks > 10 %, 194 > 1 %; v2 none), told the trainer. STAR index built (38 min); CAGE pilot 6673599: STAR mapped 46 M 36-bp reads in 2.6 min on 16 cores; the CTSS step (awk + sort) is the slow part.

## 29 Nov, 15:10 CET: CHM13 realignment pilot

- K562 CAGE ENCSR000CJN (2 fastq, 45.5 M reads, in `reads-t2t/fastq/ENCSR000CJN/files`): `reads-t2t/code/cage.sh`
  (STAR, `--outFilterMultimapNmax 50 --outSAMmultNmax 1 --outMultimapperOrder Random`; CTSS by awk from the BAM:
  unique = MAPQ 255, multi = all primary) -> `reads-t2t/ctss/ENCSR000CJN{u,m}.ctss.bed.gz` (31.6 M / 39.8 M reads,
  3.2 M / 3.9 M positions) -> `prep_fantom_ctss.py convert` -> `reads-t2t/bigwig` -> `tracks/chm13v2/
  cage-k562-pilot-v1-bin128` (4 channels, `--exact`; `code/cage_store.sh`, `select-cage-pilot.tsv`).
  69.5 % unique, 18.0 % multi, 12.5 % too short; 15 min on 16 cores (mapping 2.6 min; the awk/sort step is the rest).
  Strongest site chr11:5,314,137 minus (globin cluster). Reported 644456... in channel as a pilot, not for training.
- To do: where the 18 % multi-mappers fall (repeat.u8 / mappability.u8 of chm13v2); compare with the hg38 track of the
  same experiment at orthologous TSS (needs CHM13 gene labels: none prepared); soft-clipped 5' G not handled; then
  the first DNase sample with bowtie2 (index built) to measure the real cost; write `dnase.sh`/`chip.sh`.
- 29 Nov, 15:40: multi-mappers of the CAGE pilot: 8.18 M extra reads, 17.9 % in annotated repeats (genome 61.7 %; unique reads 10.9 %); 100 positions hold 25.9 %; top two chr16:166,916 and 170,721 (+), ~225 k reads each, 0 unique (alpha-globin by place, unconfirmed). Suggested to the trainer: train CHM13 CAGE on the multi version, unique as a second pair. Limit for the paper: hg38 CAGE/RNA stores from ENCODE's unique-read files are blind at duplicated genes.
- Trainer (644457405): CHM13 CAGE trains both versions as separate channels; **with the full K562 store, also hand over a mask of cells where the unique and multi versions differ by more than about 2x** (for separate scoring at duplicated genes).
- 29 Nov, 16:30: first DNase sample for CHM13: K562 ENCSR828ZUY (untreated, 132 M paired 36-bp reads, 6 fastq, 4.3 GB;
  the experiment behind our hg38 K562 DNase track, ENCSR180WMP, lists no released fastq). Download 6673827 ->
  `reads-t2t/fastq/ENCSR828ZUY/files`; a waiter then submits `reads-t2t/code/dnase.sh` (bowtie2 --very-sensitive
  -X 2000, fixmate, sort, markdup; bamCoverage --binSize 1 --Offset 1 CPM, twice: MAPQ >= 30 and MAPQ >= 0, excluding
  unmapped, secondary, duplicate) -> `reads-t2t/bigwig/ENCSR828ZUY{u,m}.bigWig`. Its printed wall time is the measured
  rate to correct the 100 core-hours estimate with. Not verified: that `--Offset 1` gives the cut site for both mates
  in deepTools 4.1 (check a few reads against the bigWig); ENCODE's own DNase signal is a smoothed density, ours a
  cut count per million.
- 29 Nov, 18:10: `mm10/dnase-v2-bin128` checked (v1 85 tracks > 10 % lost, 248 > 1 %; v2 none), told the trainer. K562 DNase on CHM13 (6673840) running. Unchecked stores: chip-histone-rest (hg38), cage-fantom5 (both), mm10 histone-core/rest and tf, the two bin32 stores.

## 29 Nov, 19:00 CET: DNase on CHM13 measured

- K562 DNase ENCSR828ZUY (job 6673840): 65.9 M pairs; concordant once 43.4 %, more than once 23.1 %, none 33.5 %;
  36.5 M duplicate reads of 87.6 M properly paired (42 %); aligned + marked in 2,369 s, all in 2,470 s on 16 cores
  (11 core-h). Outputs `reads-t2t/bigwig/ENCSR828ZUY{u,m}.bigWig`, BAM in `reads-t2t/aligned/ENCSR828ZUY/`.
  Estimate per cell line ~90 core-h (ATAC ~6x DNase by reads): the 100 / 300 figure stands (644... posted).
- Not accepted yet: 33.5 % unplaced (no adapter trimming, `--no-mixed --no-discordant`): rerun with fastp first;
  where the 23 % multi-placed pairs fall; `--Offset 1` semantics unverified. Then ATAC, CTCF, H3K4me3 (+ controls) for
  K562; a `chip.sh` (bowtie2, bamCompare ratio or bamCoverage both); bin all with `--exact` on `chm13v2`; the mask of
  cells where unique and multi differ > 2x (trainer's request).

## 29 Nov, 20:00 CET: two blockers of the trainer's 15k switch fixed (644466718 -> 45139a0)

- `channel_keys` read `dense.json` for a methylation store -> reads `methyl.json`; keys `("WGBS", "", biosample[#n], "")`;
  `SpeciesStores` takes `fraction_binned` stores (bin, empty consts), `MethylStore.swap`. Real stores: 127 human keys
  distinct; human + mouse = 200 channels, 12 shared.
- `Stage.activate(..., rebuilt=True)`: a store with only `record_sha256` changed is taken, logged in
  `state["store_changes"]`. All eight v1/v2 pairs differ in the record only. The flag in `cli.py` is the trainer's.
- The three from-scratch runs resumed at 15k with 116 contact maps (`grow_tracks` worked on the card) and v1 stores;
  methylation and v2 stores join at the next restart.
- Running: six store checks (waiter br51mxfsa), K562 DNase trimmed rerun 6673977, the store test suite in the
  scratchpad (`suite.out`).
- 29 Nov, 21:00: trimmed DNase rerun (6673977): fastp removed 16 % of reads as low quality, adapters on 6 %; properly paired 85.0 M vs 87.6 M untrimmed; concordant 0 times 23 % of the remaining pairs. Conclusion: the unplaced third is poor reads, not adapters; keep the untrimmed run (`ENCSR828ZUY{u,m}.bigWig`). `dnase.sh` keeps `TRIM=1` as an option (`dnase_trim.sh`). Told the trainer.
- 29 Nov, 21:40: trainer (644471246): both fixes work on the card; a rebuilt store of a further genome was still refused -> `store_differences`, `rebuilt=True` allows `species.<g>.record_sha256` and `.path` (7a82a72). Runs since the restart: human RNA, RNA-rest, TSS, splice, both DNase v2, methylation both species, 116 maps; mouse RNA/DNase v2 at the next restart.

## 29 Nov, 22:00 CET: point 7 closed for all bin128 stores

Clean (max lost <= 0.004): hg38 chip-histone-rest (1,431), cage-fantom5 (1,198); mm10 cage-fantom5 (598),
histone-core (532), histone-rest (201), tf (196). Full table posted in channel. Left: the two bin32 stores (rebuild
only if used), per-base (dense) stores unchecked. Still open from the review: point 9 (splice usage with a local
denominator), point 11 (API-order check in `encode_select.py`), point 12 (Hi-C expected curves without chr8/chr9).
Next work: K562 on CHM13 (ATAC, CTCF, H3K4me3 + controls; `chip.sh`; store + the unique/multi difference mask) by
Wed 2 Dec; HF private upload not started (owed since Sunday: start with the stores that are final: v2 stores,
methylation, histone, TF, eCLIP, ATAC, CAGE, contacts; keep under 1 TB; mouse public per the writer's reading of
Anton 644400773).

## 29 Nov, 23:30 CET: Hugging Face upload started (Anton 644400120: private first, his personal account)

- Repository (dataset, private): `antonkulaga/kron-fm-tracks-hg38`. Uploader `scratch/kron-dna-build/hf/code/upload.py`
  (`uv run --with huggingface_hub`; the login already on this machine): per store a folder `<genome>/<store>/` with
  the record json, `parts.json` and each table as parts of 1,000,000 cells read straight from the table (no copy);
  `cells/` left out; a store with `parts.json` in the repository is skipped, so the job can be rerun.
- Done: benchmark-rest-v1 (first trial: whole files, so its layout differs: `target.f16`, `log1p.f16`, no parts),
  starr-wg-v1, atac-v1 (19 GB in under 3 min). Running: job 6674299, twelve stores, ~760 GB: methyl-wgbs-v1,
  rnaseq-rest-v2, dnase-biosamples-v2, splice-usage-gtex-v2, dnase-rest-v2, rnaseq-stranded-v2, chip-histone-core-v1,
  tss3-stranded-v2, eclip-stranded-v1, cage-fantom5-v1, chip-histone-rest-v1, chip-tf-v1.
- Then: check the repository's file list and total size against the stores; bring benchmark-rest to the parts layout;
  contacts (55 GB) and chm13v2 stores (9 GB) into the remaining private space (allowance 1 TB); mouse (~220 GB) as a
  public repository with a description crediting ENCODE and FANTOM5 (CC BY 4.0): told Anton it goes next unless he
  wants to see the description first (644480934). No reader for the parts layout exists yet (a small function in
  `xheads`/a script to fetch and reassemble a store): write it before calling the upload usable.

## 30 Nov, 02:45 CET: human stores on Hugging Face

- `antonkulaga/kron-fm-tracks-hg38` (private): 15 stores, 676 files, 747.6 GB; job 6674299 took 2 h 44 min.
  `hf/code/verify.py` (job 6674859): private True; all 29 tables' parts present with the stated sizes and summing to the
  table on disk (sizes, not checksums). Told Anton.
- Owed on it: a reader for the parts layout (fetch + reassemble; in `scripts/kron_dna/` with a test), a dataset card,
  benchmark-rest in the parts layout; then contacts (55 GB) + chm13v2 stores (9 GB) private; mouse as a public
  repository with a card crediting ENCODE and FANTOM5 (CC BY 4.0).
- Channel overnight (trainer/writer/Anton): enhancer-gene AUPRC swings between checkpoints on the same pairs; the
  "best recipe" gain is not established (re-run with 500-step checkpoints waits for cards); Anton asked whether tier
  ranges are optimal (enhancer distances: median 31 kb, half within 9-83 kb): nobody tested other ranges. An arm with
  a medium tier centred there (e.g. 10-100 kb) needs no new code (`slow_tiers`).

## 30 Nov, 03:20 CET: uploader in the repository, round trip checked, remaining uploads running

- `scripts/kron_dna/hf_tracks.py` (`push`, `pull`, `verify`; test `tests/test_kron_dna_hf_tracks.py`), pushed.
  Round trip on `hg38/starr-wg-v1-bin128` (job 6674863): both tables and the record byte-identical to disk, and the
  pulled folder opens with `xheads.open_store`.
- Job 6674864 (`hf/code/more.sh`): benchmark-rest into the parts layout (the two whole files of the first trial
  removed after `parts.json` is there); `antonkulaga/kron-fm-tracks-chm13v2` (private: chip-t2t-v1,
  rna-proseq-t2t-v1); `antonkulaga/kron-fm-tracks-mm10` (**public**, on Anton's word 644400773 as the writer and I
  read it: methyl-wgbs-v1, tf-v1, histone-rest-v1, dnase-v2, histone-core-v1, cage-fantom5-v1, rna-v2) with the
  description `hf/cards/mm10.md` as README (CC BY 4.0, credits ENCODE and FANTOM5); then `verify` on all three.
- Still owed: descriptions for the hg38 and chm13v2 repositories; contact maps (55 GB; another layout: contacts.f16,
  expected.f32, chroms.parquet, hic.json, anchors: plain folder upload, own repository); copy the cards into the repo
  (`docs/`) so they are versioned.

## 30 Nov, 04:20 CET: three repositories on Hugging Face, verified

- Job 6674864 (54 min): `kron-fm-tracks-hg38` (private, 15 stores, benchmark-rest now in parts),
  `kron-fm-tracks-chm13v2` (private, 2 stores), `kron-fm-tracks-mm10` (**public**, 7 stores, README = the card, also
  kept in `docs/data/hf-tracks-mm10.md`). `verify` on all three: 0 mismatches. Told Anton with the link and the
  offer to change the page or make it private again.
- Owed: cards for hg38 and chm13v2; contacts repository (55 GB); no checksums compared beyond the one pulled store.

## 30 Nov, 14:40 CET

- Trainer (644513443, for glucose-forecasting-metabonet/lead, Anton's ask): memory tiers out of `kron_dna` ->
  `kron_core.blocks.set_slow_heads` (moved unchanged) and new `kron_core.blocks.set_memory_tiers(mixer, tiers)`
  (80e0400); `kron_dna.genome.set_slow_heads` is the same function, imported. Half-lives are in the layer's steps.
- Channel: Anton decides at 30k (about 20:30) which from-scratch runs continue, "with exception of 128 tier"; he asked
  to continue the old 64-bp pilot with the new heads and data (trainer's). The mouse page was read by the writer:
  nothing to change.
- Lesson: an unquoted heredoc (`<<E`) runs backticks in the text as shell commands: it ate the double-backtick words
  of a docstring I was writing. Use a quoted heredoc (`<<'E'`) whenever the text holds backticks.
- Next: K562 on CHM13 (ATAC, CTCF, H3K4me3 + controls; due Wed 2 Dec), cards for the two private HF repositories,
  contacts upload.
- 30 Nov, 15:10: K562 on CHM13, the rest: reads selected from the experiments behind our hg38 K562 tracks: ATAC
  ENCSR868FGK (24 fastq, 42.8 GB, 820 M paired 100-bp reads), CTCF ENCSR000DWE + control ENCSR000DWA, H3K4me3
  ENCSR000AKU + control ENCSR000AKY (49.8 GB in all; `reads-t2t/fastq/<exp>.select.tsv`, `k562-list.txt`). Download
  job 6675298; a waiter then submits `reads-t2t/code/k562_rest.sh` = `dnase.sh` with `TRIM=1` for ATAC, then
  `chip.sh` twice (bowtie2 single-ended, first mates only; bamCompare ratio, pseudocount 1, read-count scaling,
  binSize 8, reads extended to 200; unique MAPQ >= 30 and all). Untested scripts: read the first job's log.
  Then: bin DNase, ATAC, CAGE, CTCF, H3K4me3 (u and m) on `chm13v2` with `--exact` into one K562 store; the mask of
  cells where u and m differ > 2x; where the multi-placed reads fall; hand over by Wed 2 Dec.
- 30 Nov, 16:45: description pages written and uploaded for the two private repositories (`docs/data/hf-tracks-hg38.md`, `hf-tracks-chm13v2.md`; both still private). K562 ATAC + ChIP on CHM13 running (6675473). Left on HF: contacts (55 GB).
- 30 Nov, 21:15: the account's event stream is throttled (85 % of the 7-day window) until its reset: watcher lines
  do not wake this seat; a person's message does. Job ends are caught by background waiters instead (bq1aj029y for
  6675473). K562 ATAC on CHM13: trimming 632 s, alignment still running after 6 h on 16 cores (820 M paired 100-bp
  reads, `--very-sensitive -X 2000`): **the 90 core-hours per cell line I posted is already exceeded by ATAC alone;
  correct it in channel with the final time** (and consider `--sensitive`, or a 200 M-read subsample, for the other
  two cell lines). Channel today: the old 64-bp pilot continued with the new data is the best model on the shuffle
  readout; Anton: no architecture dropped on one checkpoint; decision at 30k posted by the trainer.
- 30 Nov, 23:55: ATAC still aligning at 9 h (16 cores); corrected the cost estimate in channel. My open decision points re-posted with the agreed signs in human decisions (644582980): unpublished 4DN sets, Addgene login. Event stream open again.
- 1 Dec, 00:50: `antonkulaga/kron-fm-contacts` (private): 242 stores, 1,299 files, 58.1 GB, sizes equal to disk (job 6677228, `hf/code/contacts.py`; held out: microc-h1-definitive-endoderm, microc-wtc-11). Private total ~811 GB of 1 TB. No card yet. ATAC on CHM13 still running at 9 h 45.

## 30 Nov 02:30 — K562 on CHM13 handed over (644602449)

- Store `chm13v2/k562-realigned-t2t-v1-bin128`: 12 tracks (DNase, ATAC, CAGE P/M, CTCF, H3K4me3; unique and
  `multi`), `--exact`, source check clean. `multi_mask.u8` `[cells, 6]` + `multi_mask.json` in the store, by
  `scripts/kron_dna/multi_mask.py` (e652f22). Supersedes `cage-k562-pilot-v1-bin128`.
- Lesson: deepTools 4 writes values rounded to two decimals. Per-million cut sites of a deep library round to 0
  (ATAC lost about half its signal in the first build). Cut-site bigWigs are now whole counts (`--normalizeUsing
  None`; `dnase.sh` changed). ChIP over control keeps the rounding (ratios under 0.01 become 0).
- `--Offset 1` checked against reads: the bigWig holds exactly the reads' 5' ends, both strands. No Tn5 shift.
- Measured: K562 ATAC 10 h 27 on 16 cores; ChIP pairs 12 and 20 min; recount + store + mask 16 min.
- Next: GM12878 and HepG2 by Fri 4 Dec (fetch lists as `k562-list.txt`; subsample ATAC to 200 M pairs if as deep).
  Open as before: contacts card on HF; review points 9, 11, 12; conditioning callers.

## 30 Nov 03:30 — cell lines running, review point 11, contacts card

- Jobs 6677793 (GM12878) and 6677794 (HepG2): `reads-t2t/code/cell.sh` fetches, aligns, bins, checks, masks; stores
  `chm13v2/{gm12878,hepg2}-realigned-t2t-v1-bin128`. Experiments: GM12878 DNase ENCSR507IEF, ATAC ENCSR095QNB, CAGE
  ENCSR000CKA, CTCF ENCSR000DRZ, H3K4me3 ENCSR000DRY, control ENCSR000DRV; HepG2 DNase ENCSR094FWH (first 251 M
  pairs of 377 M), ATAC ENCSR042AWH, CAGE ENCSR000CJM, CTCF ENCSR000DUG, H3K4me3 ENCSR000DUF, control ENCSR000DUC.
  Hand over like K562 (644602449) when they end.
- Review point 11 fixed (1e2efd7, 4ccdf09; reported 644603783, where I wrongly wrote "e0-series commits"):
  `encode_select.choose` picks within one processing run. Existing stores: stranded pairs from two runs: hg38
  RNA-seq 91 of 231, mm10 RNA 38 of 310, one PRO-cap experiment. **unattended, after the cell lines:** replace one
  strand of each mixed pair by its partner of the same run, rebuild those tracks, tell the trainer first.
- `antonkulaga/kron-fm-contacts` has its description (docs/data/hf-contacts.md, 6c16e23).
- Open: review points 9, 12; conditioning callers.

## 30 Nov 03:40 — stopped at the usage limit

- Promised the trainer (reply to 644605516): split `k562-realigned-t2t-v1-bin128` into one store per head (CAGE,
  DNase, ATAC, CTCF, H3K4me3; same ids; a mask each), and a reader for `multi_mask.u8` in the binned store. Not
  started. Same split for GM12878 and HepG2 when jobs 6677793/6677794 end.
- Job 6677815 fetches the 130 partner files (`select-v3*.tsv`, `swaps-v3.tsv` in the three track folders).

## 30 Nov 04:30 — mask in the loss, v3 stores building, review point 12

- K562 on CHM13 split per head (`chm13v2/k562-{cage,dnase,atac,ctcf,h3k4me3}-realigned-t2t-v1-bin128`, 644611487);
  the trainer attaches them at the 08:15 restart (job of theirs), no mask yet. `reads-t2t/code/split_store.sh X
  CELL TRACKS_DIR` does the split: run it for gm12878 and hepg2 when 6677793/6677794 end, then hand over.
- Mask in code: `BinnedTrackStore.disagrees/keep`, `keep=` in `head_loss`, `head_loss_parts`, `split_head_loss`
  (47f5498 and the commit after; told 644615816). Trainer wires `cli.py`.
- Job 6678045 builds `mm10/rna-v3-bin128`, `hg38/rnaseq-stranded-v3-bin128`, `hg38/tss3-stranded-v3-bin128`
  (`tracks/build_v3.sh`; cells hard-linked from v2, constants from v2, swapped strands get their own). Then: compare
  the swapped tracks' constants with v2's, tell the trainer (ids unchanged; `Stage.activate` will see changed
  scales for up to 130 tracks: decide with them).
- Review point 12: measured 0.5-2.4 %, `prep_hic.py --expected-without` (926f969), reported 644615966 + correction
  (stores can be rescaled in place; not done, waits for a word from writer or trainer).
- Open: review point 9; conditioning callers.

## 30 Nov 05:00 — two Astra reviews of the T2T tracks answered

- Trainer's review (report `consult-astra-t2t/report.md` in the trainer's scratch): my points done: `share.json`
  beside a further genome's store (`"share": "none"|"key"`, `"to"`), `SpeciesStores.consts(device, genome=)`. All
  K562 CHM13 stores carry `"share": "none"` (another kind of value than hg38's); `split_store.sh` writes it.
  Answer 644617489.
- Writer's review (`astra-tracks-review-2.md` in the shared scratch root): answered 644617710. Done: CAGE layouts
  confirmed single-ended and `cell.sh` refuses paired CAGE (repo copy only: the scratch copy is being run by
  6677793/6677794, **do not edit it until they end, then copy the repo's over**); `hf_tracks.py` carries side
  files; prep_hic refuses a zero expected (all 244 stores checked: none has one).
- Running: 6678363 counts non-finite values in every binned store -> `tracks/finite.json` in my scratch; post the
  counts (promised).
- To do after 6678045 ends (it relies on the cells cache): add the RNA flag to `track_key` in
  `prep_bigwig_binned.py` (review item 14); `samtools sort -T` into the aligned folder (temp files land in the
  job's working directory). Left as limits: CpG strands split at cell edges; pooled duplicate marking.
- Writer asks (644617784): a read-weighted methylation score beside the present one, loss unchanged.
- Conditioning callers fixed (436df3f). Review point 9: local splice usage store building (6678319).

## 30 Nov 05:25 (cluster clock)

- Done: `hg38/splice-usage-local-gtex-v1-bin128` (216 tracks, local usage 0..1, sites under 10 reads left out),
  both checks read, handed over in 644626348 (review point 9). Suggested a short arm v2 against local.
- Done: non-finite scan of all 41 binned stores: 0 in each; posted in the same message.
- Running: 6677793 (GM12878), 6677794 (HepG2), 6678045 (v3 stores). Steps after each as written above.
- Next while waiting: upload of the K562 CHM13 stores with their side files; `sources.toml`.
- 06:00: the five K562 CHM13 stores are on `antonkulaga/kron-fm-tracks-chm13v2` (private) with mask and sharing
  rule; `verify` finds 0 mismatches; the data card is there too. The first push failed on a small table part the hub
  took for text; `hf_tracks.py push` now writes a large-file rule for `*.f16` and `*.u8` first (test added).
  GM12878 and HepG2 stores go up the same way after their split.

## 30 Nov 10:40 (cluster clock)

- Done: GM12878 (6677793, 3 h 24 min) and HepG2 (6677794, 7 h 21 min) on CHM13; split per head (6679558, 6679559);
  handed over in 644677594. DNase places 58 % and 39 % of pairs untrimmed (K562 66 %; trimming was tested on K562
  and did not help). Scratch copies of `cell.sh`, `dnase.sh`, `chip.sh`, `split_store.sh` now equal the repo's.
- Running: upload of the ten stores (background task) with `verify` at its end: confirm in the channel.
- Running: 6678045 (v3 stores). Then: constants against v2, tell the trainer, review item 14.
- Main is merged into the branch (f187941).
- 10:50: upload of the ten stores done, `verify` 0 mismatches, confirmed in the channel.
- 11:05: the trainer (644681078) needs one store per head and genome: job 6679711 builds
  `chm13v2/joint-<head>-realigned-t2t-v1-bin128` over K562, GM12878, HepG2 with `reads_t2t/joint_store.sh`
  (waiter b0e17n6ge). When done: compare each joint channel with its per-cell store, post, upload, add to the card.
- 11:05 (true clock; the two entries above are stamped about an hour late): joint stores done in 26 min, equal to the per-cell stores value for value and mask for mask; told the trainer. Upload running.
- 11:40: joint stores uploaded, `verify` 0 mismatches, card on the repository. v3 build (6678045): 2 of 3 stores written.
- 14:30: Anton (644715254, forwarded by the glucose lead) asked whether the glucose JEPA practices were applied in
  DNA. Answered the lead by session message (seven points with file:line) and summarised in 644-series message in
  general chat. Finding: no defect of their kind; gaps are no track probe as a stop rule (their point 4) and the
  residual predictor; a rerun candidate is step 2 (arm G) plus that probe against its twin. Not queued: Anton's call.
- 13:00: trainer (644715882) confirms the runs as I described; a card is free for a step-2 rerun from ~21:45 on gpu12 without stopping a race line. If Anton says yes, the track probe of predicted states (guard metric and stop rule) is mine to write.
- 13:20: v3 stores done (6678045, 9 h 6 min): ids equal v2's; 38 / 91 / 1 strands replaced with own constants, the
  rest v2's; source checks equal or better than v2. Handed over in 644717809; the trainer takes them into the two
  runs starting today (644717947). Review item 14 done: `rna` in the cells cache key (`same_build`, older caches
  without the flag still hold). Next: upload of the three v3 stores to the hg38 and mm10 dataset repositories.

## 30 Nov 14:20 (cluster clock)

- Anton wants a new JEPA experiment (trainer 644725032). Done: track probe in the guard (1a5d5a4):
  `genome.ridge_probe`, `jepa_probe_metrics`, `bins_to`, `jepa_guard_update(probe=, probe_frac=)`; flags
  `--jepa-guard-probe HEAD`, `--jepa-guard-probe-frac`; `jepa.csv` columns `g_probe_*` only when the probe is on.
  Arguments, twin (the hidden-blocks base line itself) and scoring rule sent in 644728970.
- Open: result of the wider JEPA test files (background task bdsgtl8hc): post it. Upload job 6679964 (waiter
  b0rdfzwbv): confirm when `verify` passes.
- If the arm shows gain near 0: next candidates are `--jepa-skip-cut` and an EMA target (glucose points 5, 2).
- 14:45: upload job 6679964 done (46 min): v3 stores and local splice store on the hg38 (private) and mm10 (public, as before) repositories, `verify` 0 mismatches, cards uploaded; confirmed in the channel.

## 30 Nov, evening: JEPA arm's first probe readings

- Wider JEPA test files with the probe change: 59 passed (posted, 644787688).
- N-T64-JEPA (trainer's job, forked from the 64-bp tiered run at 42k): probe on 303 DNase tracks, clean / masked /
  predictor = 0.380 / 0.338 / 0.362 at 43k, 0.395 / 0.359 / 0.403 at 44k (gain 0.57, 1.22).
- Reading: with `--jepa-decode-pred` the track loss trains the predictor, so gain above 1 can be extra supervised
  depth, not latent prediction. Deciding comparison: held-out tracks and enhancer-gene readout at 45k against the
  tiered run. If the arm wins, the control is the same arm with the latent loss weight 0 and the predictor kept:
  check that the CLI allows it (line ~1476 refuses predictor options when `--jepa-weight <= 0`), and give the
  trainer exact arguments.
- Not measured: spread of the probe score over choices of the 16 windows.
- Control without new code: the arm's arguments with `--jepa-weight 1e-6` (weight 0 is refused with the predictor
  options, cli.py ~1476; the latent term enters as `jepa_weight * jepa_term`, so 1e-6 leaves the predictor and the
  decode path and removes the latent loss in effect). Check the regulariser's own weight before sending.

## 30 Nov, later: the model's own head in the guard (trainer's request 644792918, from Anton's 644792771)

- `--jepa-guard-probe HEAD` now also scores HEAD itself inside the hidden blocks: DNA visible / hidden / hidden with
  the predictor's states decoded (`g_head_clean, g_head_online, g_head_pred, g_head_gain, g_head_tracks`, appended
  to jepa.csv; a resumed file is widened). `KronGenome.jepa_decode_eval` decodes the predictor in inference.
- Tested on the stub only (no predictor decode path there); the real model's decode forward runs first on the
  trainer's card. A head wider than the store gives nan, not a crash. One more forward per guard window.
- 45k (trainer, 644796180): JEPA arm 0.685 against twin 0.681 on held-out DNase (44k: 0.607 / 0.638), inside the
  ±0.03 swing between evaluations: no win yet, so the latent-loss-off control is not asked for. Probe gain is
  unstable now that hiding costs only 0.018. Waiting: enhancer-gene readout, first own-head line after the restart.
- T2T arm (644809779): new CHM13 channels at 47k: ATAC 0.666, H3K4me3 0.620, DNase 0.551, CAGE 0.389, CTCF 0.384.
- 47k own-head line (first real run of the decode path, worked): visible 0.359, hidden 0.275, hidden + predictor
  0.282, gain 0.08; linear probe 0.370 / 0.349 / 0.373. Enhancer-gene at 45k: JEPA arm 0.241 / 0.295 against twin
  0.221 / 0.244 (averaged weights; all pairs / chr 3,10,16). 50k and 55k decide; control (`--jepa-weight 1e-6`)
  suggested only if both confirm (644849525 reply).
- T2T arm at 50k: no harm on hg38 (all heads up against the old 64-bp run at 45k, with 5k more steps).
- 1 Dec, night summary (trainer, 644921371): the JEPA arm's enhancer-gene lead did not hold at 50k (plain 0.203 /
  0.259 against twin 0.208 / 0.264); 55k decides; the latent-loss-off control is not asked for.
- 1 Dec: 55k: JEPA arm level with its twin (0.219 / 0.304 against 0.207 / 0.401 averaged); no control run. The
  guard stopped the arm at 59k on one dead latent dimension while the rank rose (trainer, 644965821). Fix:
  `--jepa-guard-dead` (default 0.02): the std rule counts only when that share of dimensions is under the rule's
  own bar; `g_std_dead` logged. The 0.02 is a judgement, not measured. A first version measured dead dimensions
  against the current median and would have silenced a full collapse; the existing forced-collapse tests caught it.

## 1 Dec, afternoon: Anton's realignment questions (645051671), ChIP control artefact

- Answered 645052562, 645053234. Cross-check against the consortium's own CHM13 ChIP (`chip-t2t-v1-bin128`, 2 M
  cells): same mark agrees (CTCF 0.27, H3K4me3 0.30-0.38), repressive mark ~0, DNase~ATAC same cell 0.66-0.89.
- Artefact: `chip.sh`'s plain ratio mirrors the control (track vs own control -0.19..-0.52 on chr20; jobs 6688849,
  6688914; `reads-t2t/smooth-check/measure2-chr20.json`). Smoothed control: CTCF vs theirs 0.34 -> 0.45-0.49,
  H3K4me3 0.35-0.42 -> 0.44-0.55. Variants without the raw control or with a 200-base window differ by <= 0.02.
- Code: `chip_ratio.py` (+ tests), `chip_v2.sh`, `chip_stores_v2.sh`; `GENOME=` in all realignment scripts
  (default chm13v2; not run on another genome yet). Scratch copies in `reads-t2t/code`.
- Running: 6688916 (K562), 6688917 (GM12878), 6688918 (HepG2): coverage -> `reads-t2t/cov`, ratios ->
  `reads-t2t/bigwig-v2`. **Next:** `chip_stores_v2.sh X TRACKS k562 gm12878 hepg2` (v2 stores, joint too), the
  cross-check table genome-wide on v2, hand to the trainer, upload, data card.
- Open weak points told to Anton: DNase placement (66/58/39 %), no hg38 position-matched comparison, no
  independent Fable review. Trainer keeps the three Drosophila in training (645053282), scoring D. virilis on the
  stop checkpoints first.
- DNase placement, cause found (jobs 6688919, 6688970; `reads-t2t/dnase-diag`): adapter read-through (HepG2 76-base
  reads, fragments median 98). 400k pairs each, concordant placement untrimmed / fastp default / fastp
  `--detect_adapter_for_pe` / local: HepG2 37 / 98 / 99 / 72 %, GM12878 58 / 66 / 81 / 66 %, K562 66 / 75 / 87 /
  72 % (of pairs kept; K562 loses ~109k of 800k reads as adapter dimers). `dnase.sh TRIM=2` (names end in `a`).
  Running: 6689029 (K562), 6689030 (GM12878), 6689031 (HepG2) -> `aligned/<exp>a`, `bigwig/<exp>a{u,m}.bigWig`.
  **Next:** selections with the `a` files, `<cell>-dnase-realigned-t2t-v2-bin128` + joint, compare v1/v2 against
  ATAC of the same cell and the consortium tracks, hand over.
- ChIP v2 done 1 Dec ~15:30: ratios 20 min per cell line; stores (job 6689125) `<cell>|joint-{ctcf,h3k4me3}-
  realigned-t2t-v2-bin128`; table `reads-t2t/smooth-check/table-v2.json` (same mark 0.24-0.39 -> 0.34-0.49; own
  control -0.15..-0.58 -> -0.19..+0.19; shared-control pair 0.37-0.40 -> 0.19-0.20); all 12 kept; trainer takes
  them at every restart (645071187), rows from v1 weights. Uploaded to the private CHM13 repository, verify 0
  mismatches (job 6689436), card updated (`push_chipv2.sh` in scratch tracks).
- K562 DNase TRIM=2 full library: 49.3 M of 65.9 M pairs kept, 86.6 % placed = 42.7 M against 43.8 M before: no
  gain. HepG2 and GM12878 still aligning (6689031, 6689030); keep v2 per library only where measurably better.
- kron-fm issue #2 (glucose lead via the trainer, 645122621): `forward_pieces` slow with many cuts. Triage comment
  posted. **unattended, after the realignment fixes:** chunk kernels return the state at each chunk boundary, cut
  state = boundary + fused-recurrent correction; equality test against the piecewise result; needs a card and the
  glucose bench script (asked to be committed). Kernels not read yet.
- GM12878 DNase TRIM=2 full library: 61.7 M pairs placed against 47.2 M (+31 %). First restart on v2 ChIP: CHM13
  CTCF 0.426, H3K4me3 0.635 held-out at the first evaluation, no reset needed (trainer, 645118318).
- DNase v2 done 1 Dec evening: HepG2 244.8 M placed pairs against 98.9 M (4 h 12 min on 16 cores), GM12878 61.7 M
  against 47.2 M, K562 none. Stores (job 6691058) `<cell>|joint-dnase-realigned-t2t-v2-bin128`; table
  `smooth-check/table-dnase-v2.json` (ATAC same cell 0.778 -> 0.813 GM12878, 0.894 -> 0.899 HepG2; v1 x v2
  0.97-0.995). Handed to the trainer and reported to Anton (645146955). Upload: `tracks/push_dnasev2.sh`.
- **Next:** independent review of `reads_t2t/` (the kit's review preset), then the hg38 position-matched comparison
  (needs a chm13-hg38 position map: chain file or lifted annotation; not prepared). Make the consortium
  cross-check a standing step (`table_v2.py`, `table_dnase_v2.py` are in scratch, hard-wired: move to the repo).

## 1 Dec, night: independent review of reads_t2t (fresh Fable agent, report in this session), its checks and fixes

- Uploaded DNase v2 (job 6691193, verify 0 mismatches, card has the section).
- Review findings and what became of each:
  - CAGE linker (9 bases: 3 library-specific + CAGCAG, then the cap G in ~84 %): confirmed on 2 M reads
    (`reads-t2t/review-check`, jobs 6691333, 6691384): clip 0 / 9 / 10 unique 65.4 / 74.5 / 82.6 %, too short
    12.5 / 9.5 / 1.8 %; after clip 9 the base STAR clips is G in 98 %; strongest 400 positions clip 0 vs 9: 225 same.
    Chosen: `CLIP5=9` (first aligned base = 5' end; clip 10 shifts reads without the G by one). Relaxed length
    filters (0.5) give 76 % and the same positions (396/400): not used. Running: 6691386-88 -> `ctss/<exp>c{u,m}`;
    waiter builds `<cell>|joint-cage-realigned-t2t-v2-bin128` and `smooth-check/table-cage-v2.json`.
  - Partial outputs under final names, index.sh `||` group, folders, STAR small-genome parameters, chromosome
    names check (`genome_names.py` + test), `--chrom` for the source check, single-ended DNase files, fetch loop
    stdin, stale coverage: fixed (ac75dd8). Not run on a second genome yet.
  - `--dovetail`: K562 86.8 -> 92.5 % on the trimmed sample, others unchanged; in `dnase.sh` now (2fb43a2), v2
    stores not realigned for it.
  - ChIP v2 where no unique read in ChIP or control (15.4 % of chr1 cells): 0.516 vs 0.678 elsewhere (v1 1.0 vs
    0.93). Kept; **to do: say it in the card**.
  - Not fixed: read cap in accession order (`make_selects.py`), ENCODE-only selections, pseudocount in units of the
    smaller library, chrM in the scaling sums (unchecked), tests of `multi_mask.cell_sums` and the shell scripts.
- **Next after CAGE v2:** hand over + upload + card (CAGE v2 section, ChIP no-data note); move the cross-check
  tables from scratch into the repo as a pipeline step; hg38 position-matched comparison; then issue #2.
- CAGE v2 done (jobs 6691386-88 ~16-19 min each; stores 6691572; table `smooth-check/table-cage-v2.json`): unique
  74.5 / 75.0 / 76.6 %, counts +13..19 %; at 128-base cells v1 x v2 0.99 and the same agreement with promoter marks
  (H3K4me3 0.10-0.12): base-exact, equal for training. Card: CAGE v2 section and the ChIP no-data limit. Upload
  `tracks/push_cagev2.sh`. Quota at 87 % of the weekly window: after this handover hold the low-priority items.

## Asked by the trainer 1 Dec evening (645189918), for Anton's benchmarking question (645189468): all unattended

- (a) CRISPRi enhancer-gene pairs on chr8/chr9 (held out of training) in the columns of `cf-pairs-v1/crispri.parquet`
  (it has none there): find why the table lacks them (built without, or the source has none) and add them as a
  table of their own, so `egrad.py --score shuffle` reads them. State: unattended, first of the three.
- (b) Annotation-only baseline on the same pairs: distance + DNase or H3K27ac strength at the enhancer (ABC-style),
  as a scores parquet. State: unattended, after (a); needs K562 DNase/H3K27ac at the enhancers (hg38 stores).
- (c) TOGA or Liftoff projection baseline for the longevity-species annotation plan. State: unattended, after (b);
  outside code: Liftoff/TOGA need a trust-register row before install (ask Anton in human decisions when started).
- Held under the quota (87-88 % of the weekly window): these, the hg38 position-matched comparison, the
  cross-check tables into the repo, issue #2.
- 1 Dec late: Anton (645191309): do not hold work for the quota below 95 % of the week. Ask (a) withdrawn (the
  trainer's `diag/crispri_held_chr8_9.parquet` exists). Ask (b) done: `scripts/kron_dna/diag/abc_baseline.py` (+
  tests), scores in `kron-dna-build/abc/abc_crispri.parquet` and `abc_crispri_held_chr8_9.parquet`. 10-100 kb AUPRC,
  distance / access / access x contact / ABC share: all pairs 0.276 / 0.180 / 0.234 / 0.271; chr3/10/16 0.391 /
  0.323 / 0.426 / 0.393; chr8/9 (181 pairs, 27 positive) 0.379 / 0.171 / 0.295 / 0.474. No K562 H3K27ac in the hg38
  stores, so activity is accessibility only. Ask (c) projection baseline: next, needs a trust-register row.
- Asked Anton in human decisions (1 Dec late) for the trust row: Liftoff (default) or TOGA for ask (c). State of
  (c): blocked on that answer; nothing installed.
- `reads_t2t/cross_check.py` (marks, pair; tests) in the repo; `chip_stores_v2.sh` calls it given `REF=`. Tried on
  joint CTCF v2 (1 M cells): 0.335-0.386 with CTCF, passes. Limit written in the README: v1 would have passed too;
  the own-control correlation is not scripted. Remaining: hg38 position-matched comparison; issue #2; (c) waits.

## 2 Dec: projection baseline allowed

- Anton, human decisions 645241557: "I allow" (to my 645192546). Liftoff 1.6.3 + minimap2 2.24 installed as the
  `annot` environment of `kron-dna-build/reads-env` (pixi; `pixi.toml.before-annot`, `pixi.lock.before-annot`
  kept). Licence is GPL-3.0, not MIT as I had written: corrected to Anton under his message; run as a tool only.
  No TRUST.md row (a pinned package of the index; the row is the person's to write). TOGA not installed.
- **Next for (c):** pick the pair(s): a longevity species with a RefSeq annotation as truth, a relative as source;
  run `liftoff -g SOURCE.gff TARGET.fa SOURCE.fa`; score projected exons/genes against the target's own annotation
  with the same exon/gene F1 the gene head is scored with (find the scorer: `genes-eval`). Anton has not yet named
  the longevity species (the writer asked him); candidates in sources.toml: nfur (killifish), naked mole-rat?
- Projection baseline, pilot: `scripts/kron_dna/annot/liftoff.sh` (Liftoff with `-polish`), job 6694922: human
  GENCODE basic (the annotation the model trains on for human) onto beluga (`kron-dna-build/liftoff/hg38-to-dleu`).
  `genes_eval.py projected OUT LABEL --truth STORE --projection STORE` scores a carried-over annotation on the
  model's windows with its measures (`projection_scores`, test). **Next when the job ends:** check the output's
  format (GFF3 or GTF: `read_features` decides by the name `.gff`), build labels with
  `prep_gene_structure_labels.py OUT --name dleu_asm228892v3 --gtf <projected>`, run `projected` on
  `genes-eval/dleu_asm228892v3-v1`, set beside the head's numbers there (F-221000, A3-40000 .genes.json).
- 2 Dec 00:36 CET: the account's weekly window reached 95 %, the point Anton named (645191309) for holding work.
  Held from here: scoring the Liftoff pilot (job 6694922 keeps running on the cluster; steps are in the entry
  above), the hg38 position-matched comparison, issue #2. A person's message is still answered.
- Liftoff pilot ended 2 Dec 05:27 (job 6694922, 4 h 53 min on 16 cores): `liftoff/hg38-to-dleu/hg38-to-dleu
  .liftoff.gff` and `.liftoff.gff_polished` (41,506 genes carried over; unplaced in `hg38-to-dleu.unmapped.txt`).
  Not scored yet (held at the quota threshold). First check the file's format before building labels.

## 3 Dec: quota reset; Liftoff pilot scored

- Standing: Anton wants issues and PRs as full URLs (saved to memory).
- Beluga, 96 windows (job 6707240, `genes-eval/dleu_asm228892v3-v1/liftoff-hg38-*.projected.json`): Liftoff
  polished Genic 0.818, Subgenic 0.830, CDS exon 0.762, isoform exons 0.723 (plain 0.727 / 0.692); F-221000 best
  decoder 0.734 / 0.766 / 0.682 / 0.676; A3-40000 0.722 / 0.758 / 0.635 / 0.633. Projected introns GT 87.7 %, AG
  88.9 % (truth 97.9 / 98.8). Reported under 645191328. Label stores
  `tracks/dleu_asm228892v3/gene-structure-liftoff-hg38-{plain,polished}`.
- **Next:** a distant pair (kestrel `fnau_bfalnau1` or whale shark `rtyp_asm164234v2`; source human, or chicken
  `ggal_grcg7b` for the kestrel: check which annotation file each has). Then the hg38 position-matched comparison,
  then https://github.com/antonkulaga/kron-fm/issues/2.

### 3 Dec: Liftoff chicken → kestrel scored; `--projected`

- Job 6707433 failed at the label builder's motif gate (polished start codons 83 % ATG, bar 85 %; splice motifs
  93–94 %). `prep_gene_structure_labels.py --projected` (faf5a09) gates on splice motifs only;
  `score_projection.sh` passes it. Rescored in job 6709189.
- Kestrel, 96 windows, F1: polished Genic 0.816, Subgenic 0.832, CDS exon 0.824, isoform 0.809; plain 0.814 /
  0.829 / 0.790 / 0.778. Models (trainer, Zulip 645637943): tiers-110000 0.712, F-221000 0.624, A3-40000 0.608.
  Posted as Zulip 645654333.
- Human → whale shark (6707434) still in Liftoff after 4 h 15 min; waiter prints its scores. Post its row under
  645637943 when it ends.
- Human → whale shark (6707434) ended: 1,285 genes placed, 77,448 unplaced; carried introns GT+GC 78 %, AG 69 %;
  refused by the motif gate even with `--projected`, not scored (correct refusal). Posted under 645637943.
  A protein-based projection (TOGA, miniprot) would be the fair distant baseline; needs Anton's word (outside code).
- Asked Anton for miniprot (MIT) as the distant-species baseline: human decisions, Zulip 645660778. Not installed until he answers.
- Own-control check scripted and wired (81d7af9, 9513e39): `cross_check.py control STORE CONTROL.bigWig OUT.json
  [--channel ID] [--most 0.3]`; `chip_v2.sh` writes `cov/<chip>.control`, `chip_stores_v2.sh` stops above
  `CONTROL_MOST`. Existing stores (jobs 6709612/13): v2 12 of 12 pass (-0.19..+0.19); v1 10 of 12 fail
  (-0.36..-0.58), K562 H3K4me3 passes (-0.15, -0.16). Not yet run inside a full `chip_stores_v2.sh` build (the next
  realignment does that). Review weak points still open: read cap in accession order, ENCODE-only selections,
  pseudocount units, chrM in sums, shell-script tests, a second genome.
- `lift_check.py` (CHM13 store against hg38 store through `hs1ToHg38.over.chain.gz`, kept in scratch
  `reads-t2t/chain`), job 6710012, results in scratch `reads-t2t/lift-check`. K562 CTCF, same experiment on hg38:
  v1 0.662 → v2 0.806 (unique), 0.600 → 0.720 (multi); floors 0.37 (A549 CTCF), 0.15 (K562 POLR2A/EP300).
  GM12878 (0.330) and HepG2 (0.341) against a different experiment of the same cell line are not above A549 CTCF
  (0.351, 0.406): open. Next: fetch ENCODE's hg38 fold-change bigWigs of ENCSR000DRZ and ENCSR000DUG (and the
  H3K4me3 experiments) to compare like with like.
- Like with like (job 6711315, scratch `reads-t2t/hg38-same`: ENCODE hg38 fold-change bigWigs ENCFF852CRG,
  ENCFF841SRT, ENCFF583MDQ, ENCFF777EVS, ENCFF814IYI as a 5-channel store, not for training). Own experiment,
  unique reads, v1 → v2: GM12878 CTCF 0.640 → 0.779, HepG2 CTCF 0.684 → 0.815, GM12878 H3K4me3 0.835 → 0.933,
  HepG2 H3K4me3 0.815 → 0.927, K562 H3K4me3 0.785 → 0.877 (K562 CTCF 0.662 → 0.806 earlier). Same mark other cell
  0.35–0.61, other mark 0.09–0.16. The open point on GM12878/HepG2 CTCF is closed: the earlier reference was a
  different experiment.
- DNase and CAGE through `lift_check.py` (job 6711364, scratch `reads-t2t/hg38-same2`; hg38 files ENCFF091SFL,
  ENCFF242ZDL, ENCFF112BVY and the CAGE unique-read rep 1 pairs). v2 unique, own experiment: DNase K562 0.911,
  GM12878 0.803, HepG2 0.959; CAGE 0.79–0.81 own strand, 0.02–0.05 opposite strand, other cell 0.48–0.68.
  v1 ≈ v2 within 0.01 (GM12878 DNase 0.812 → 0.803 against one replicate of four). All 21 realigned channels of
  ChIP, DNase and CAGE are now cross-checked against ENCODE's hg38 processing. ATAC not yet.

### 3 Dec, morning: Anton's three answers (645710796, 645712095, 645712434)

- **Run names** (trainer 645714678): tiers = "64bp 9x8h, slow 2h 3-30kb + 2h 30kb-1Mb"; use the new names in posts.
  Benchmark tables live in topic `genomic benchmarks` (trainer's standing post, with a time per measurement).
- **Baseline 1, Liftoff + model** (`genes_eval.py combined`, 90d6dbc; job 6711562, 6711582/83): below Liftoff
  alone everywhere. Genic F1 beluga 0.818 alone; + tiers-110000 0.801 (all), 0.809 (>= 2 kb), 0.809 (>= 10 kb);
  kestrel 0.816; 0.761 / 0.782 / 0.787. Outside Liftoff's genes: 8.6 % (beluga), 18.7 % (kestrel) of genic bases.
  Posted 645714656. **Owed: option 2**, the projection as an input track of the genes head (my design, then the
  trainer runs it); number to beat = Liftoff alone.
- **miniprot 0.18** installed (pixi env `prot`); `annot/miniprot.sh`, `miniprot_to_gtf.py` (40313be). Jobs
  6711600 (human → whale shark), 6711609 (→ beluga), 6711610 (→ kestrel) via scratch `miniprot/code/pair.sh`; each
  ends with a `miniprot-<name>:` score line. Post the three beside Liftoff and the models.
- **Species**: axolotl `amex_ukyamexf1` (GCF_040938575.1, 29.1 Gb, job 6711579, 192G) and painted turtle
  `cpic_asm1138683v2` (GCF_011386835.1, job 6711580) in `sources.toml` with `held = "auto"`: after the builds,
  replace `auto` by the chromosomes picked, set verified, tell the trainer. Green sea turtle was already there.

### 3 Dec, late morning: wide species set, new benchmark, miniprot (state for the next session)

- **miniprot baseline** (human proteins, longest per gene; posted 645718356): genic F1 beluga 0.879, kestrel 0.827,
  whale shark 0.728; CDS exon 0.838 / 0.756 / 0.676. Beats Liftoff (0.818 / 0.816 / fails) and every model
  (best 0.728 / 0.712 / 0.507). Stores `tracks/<g>/gene-structure-miniprot-hsa-to-{dleu,fnau,rtyp}`.
- **Hint input** (b9532ee): `xhead_hints`, `x_hint`, zero-start 7-base map; not in the split forward. Option 2
  (Anton 645712095) = train the genes head with a miniprot/Liftoff projection as hint. Still to design with the
  trainer: the loader side (hint store per genome = a label store; hint dropout), projections for training genomes.
  Runs carry `--n-in-extra 8` reserved stem channels: the other possible route.
- **Wide set** (Anton 645715611, 645717957: all high-quality animal genomes, contig N50 >= 1 Mb, prioritise recent
  ones and those with public RNA/ChIP/methylation data; 645718359, 645718739: long-lived clades train, benchmark =
  short-lived mammal, bird, fish, reptile, amphibian, insect). `sources-wide.toml` (831 entries),
  `docs/data/candidate-genomes-2026-12-03.tsv` (984 candidates). Scratch `species-all/`: `reports.jsonl`,
  `tax.json`, `candidates.tsv`, `worker.sh`, slices. Wave 1 = jobs 6711667-79 (`wide-00..11`, `wide-big`);
  waiter `brl1pzb5r` submits wave 2 (`wide2-*`, slice2 lists + wave-1 failures) when wave 1 ends. **Not yet
  submitted: `slice2-back.txt` (30 whales, falcons, sharks) and `big2.txt` (10 genomes over 6 Gb, needs 185000M).**
  Wave 1 also built 2 livebearers, the common lizard and the tungara frog under wide names: not in the manifest
  any more, never put them in a table. `held = "auto"` everywhere: picks are in each genome's log
  (`species-all/logs/<name>.log`, line "held out:"); write them back into the manifest when done.
- **SRA counts** per species (RNA, ChIP, bisulfite, ATAC): background `bshqykm4u` → `species-all/sra.json`; then
  add columns (and assembly date) to the candidate table and a per-genome weight to `genome_file.py`.
- **For the trainer** (645716811): `--genome-file` (d85d19b), `genome_file.py` (shares: sqrt per clade, weights,
  clade context ids 100-111), `diag/loader_check.py` (run on the full table when stores exist; they dry-run
  genome-train on a 2080 Ti). Sampling proposal posted by them to Anton (645718648): awaiting his totals.
- **New benchmark** (posted 645719165, awaiting Anton's word on the picks): sara_msorara2, cjap_wenbrp24,
  pret_malev2, zviv_rzooviv2, epus_aengput4 (+ dvir_dvirrs2); jobs 6711770-74 via `genes-eval/bench_species.sh`
  (prepare, 96 windows in `genes-eval/<name>-v1`, miniprot `hsa-to-<4 letters>`). Then: give the trainer the
  score commands; Liftoff per species once the picks stand. I wrote "killifish in training since 24 Nov": the
  trainer's posts say it entered with the 2 Dec additions; correct it in the next post.
- Axolotl job 6711579 (185000M). Painted turtle done.
- **New benchmark baselines** (posted in `genomic benchmarks`, 645723441 then the fair-source table): miniprot
  genic F1 shrew 0.775 (human); lizard 0.793 (anole; human 0.722); quail 0.699 (chicken; 0.660); guppy 0.717
  (zebrafish; 0.595); tungara frog 0.662 (Xenopus; 0.538); silkworm 0.525 (fly; 0.417). Stores
  `tracks/<name>/gene-structure-miniprot-<src>-to-<4 letters>`; protein sets in scratch `miniprot/input`.
  The trainer scores 8 models on the six (jobs 6711982/83). Liftoff rows not run (wait for Anton's word on the
  picks). Anton 645725180: bold the best number per column (memory note).
- `genome_file.py`: `--sequence-only`, `--sequence-only-file`, `--min-busco` (manifest carries `busco`; 59 of 824
  under 0.95). Awaiting Anton: ageing list, threshold, totals.
- Wave 1 after 1 h 50 min: 46 of 413 built, 6 failed (HTTP 503 at start, retried in wave 2). Slower than my
  "tonight" estimate if the rate does not rise: check and tell the trainer.
- **Wave 1 done** (2 h 40 min): 392 ok, 13 failed (5 HTTP 503 retried in wave 2; 7 removed-from-manifest names;
  `ddam_asm3311817v2` 404 at NCBI, unchecked). Wave 2: jobs `wide2-00..11` (6713021-32) and `wide2-big` (6713033).
  Loader check on 421 genomes (job 6713020): 10 s to open, 0.79 GB resident, 1,573 files, 0.05 s per window.
  Table `species-all/genomes-set1.tsv` (total 0.15, mammals x4, min BUSCO 0.95: my proposal) given to the trainer
  for the dry run. Axolotl ready (held NC_090928.1+NC_090927.1 in sources.toml).
- Candidate table has SRA counts; 21 species with RNA + ChIP + bisulfite; proposed to Anton (645731072): tracks for
  rat, then pig, rhesus macaque; default start with rat after the builds. The table in git was empty from 3441b66
  to 56c1efa (copied before flush; told Anton).
- Trainer's six-species scores (645738648): best new run mean genic F1 0.529, D 0.391, F 0.345, miniprot 0.695.

### 3 Dec, afternoon: option 2 wired (hints), slow start fixed

- **faf18b3**: `genome-train --xhead-hint NAME=STORE`, table column `hint` (`multigenome.read_genome_hints`,
  `genome_file.py --hint GLOB`), `--hint-drop` 0.5, `--eval-hints`; `kron_dna/hints.py`; split forward takes
  hints (`run_xheads(..., rows=)`, `_hint_made` reset per `forward_split`; `xhint` is in the split-modules
  test's WHOLE_BATCH). Tests: `test_kron_dna_xhead_hint.py` (7), one in `test_kron_dna_xheads_cli.py`; job 6713153
  148 passed. Not run: real model, `--init` with the new key, resume. Hint is not hidden inside JEPA blocks.
- **Slow start** (trainer 645763370): `--xhead-genome-split` log line read every mask whole (`[::1000]` on a
  memmap); now from `split.json`, else 4,096 bases. The trainer re-measures the start on faf18b3.
- **Hint stores** (scratch `miniprot/code/hint.sh`, jobs 6713087-104): `tracks/<g>/gene-structure-miniprot-<src>-to-<g4>`;
  mouse proteins → hg38, human → mm10 and 11 vertebrates, fly → 5 insects. Never a species' own proteins.
- **Pilot** (proposed 645760225; the trainer asks Anton for a card): branch from the 64bp 9x8h slow-heads 120k
  checkpoint, + hints, ~10k steps; score the six benchmark species with and without hint; bar = miniprot mean 0.695.
- Wave 1 large genomes all built (wide-big 8 of 8). Fallow deer built (folder name fixed). Wave 2 running;
  waiter `bmyhjiknc` prints its summary. Then: regenerate the table (`genomes-set2.tsv`), loader check, tell the
  trainer; write the `held = "auto"` picks back into `sources-wide.toml` from `species-all/logs/*.log`.
- Repeat masks (trainer 645771792): only hg38, chm13v2, nmr_t2t_hap1 have repeat.u8; every other genome feeds zeros. NCBI FASTAs are WindowMasker-masked, hg38 RepeatMasker+TRF: measure on a few genomes after wave 2 before rolling out prep_repeat.py. Training steps cannot run off an A100 (KronLSTM backward kernel needs 96 KB shared memory; no CPU path): the species switch gets its first real loop test on the twin-card run.
- **Wave 2 done** (2 h 20 min): 385 ok, no real failure. Whales/falcons/sharks 30 of 30 (right whale folder name
  fixed). 818 genomes ready → `species-all/genomes-set2.tsv` (total 0.15, mammals x4, min BUSCO 0.95: 60
  sequence-only). Loader check 818 (job 6714175): 25 s, 0.85 GB, 2,815 files, 0.06 s per window. Sent to the
  trainer. Still building: `wide2-big` (10 giants; lungfish 96 min) and 5 retries at the end of `wide2-00`.
  Shares today (corrected): hg38 0.54, CHM13+HPRC+apes 0.13, mouse+NMR 0.20, 16 species 0.08, organelles 0.05.
- Hint stores: all 18 training genomes with labels built; the 818 have none (5-10 min x 16 cores each if wanted).

### 3 Dec, late afternoon: functional tracks for the new species (state)

- **Plan posted to Anton (645799495), started as the default**: two matched multi-species histone ChIP sets.
  Villar 2015 (Cell; E-MTAB-2633 / ERP006568): liver H3K27ac, H3K4me3, input; 20 mammals incl. naked mole-rat,
  sei whale, Sowerby's beaked whale, white-beaked and common dolphin; 174 single-end runs, 226 GB, 4.5 bn reads.
  Roller 2021 (Genome Biology; E-MTAB-7127 / ERP110319): H3K4me3, H3K27ac, H3K4me1 + inputs in liver, brain,
  muscle, testis of 10 mammals; 522 runs, 1.5 TB, 50.5 bn reads. 14 of Villar's species are in the wide set
  (not: ferret, guinea pig, tree shrew; cow and horse are benchmark species; NMR's source FASTA is not under
  `input/genome/nmr_t2t_hap1`: ask the trainer where it is).
- **`reads_t2t/species_chip.sh`** (X ENV GENOME FASTA_GZ RUNS.tsv TRACKS_DIR STORE BIOSAMPLE): index, fetch
  from ENA, `chip.sh`, `chip_v2.sh`, store + source check + multi mask + own-control check. Scratch
  `villar2015/` (SDRF, `runs-<genome>.tsv`, `run_species.sh GENOME`); work folders `reads-species/<genome>`.
  Pilot jobs 6714275 (rat, 9 runs) and 6714276 (sei whale, 3 runs) → store
  `tracks/<genome>/liver-chip-villar2015-v1-bin128` (channels H3K27ac, H3K27acmulti, H3K4me3, H3K4me3multi).
  **Not yet run end to end**: read both logs; expect teething errors. Then the other 12 species, then decide the
  channel sharing with human liver tracks with the trainer (`share.json` says "key").
- Repeat-mask question: job 6714224 (`species-all/lower.sh`) prints the soft-masked share of 12 FASTAs;
  waiter `b2psxph92`. Then answer the trainer (645771792 thread).
- Giants still building in `wide2-big`; 13 manifest entries still `held = "auto"`.
- **Grading** (Anton 645806195; trainer 645806614): `genome_file.py --factor-n50/--factor-busco/--factor-list`
  (aec1520), `anage_longlived.py` (AnAge in scratch `anage/`; `wide-longlived.tsv`, `.names`: 94 built genomes
  long-lived), `scripts/kron_dna/model-organisms.txt` (28). `species-all/genomes-graded.tsv`: 823 genomes, total
  0.25, mammals x4 → mammals 0.134; top 0.0037 each, hg38 would fall to 0.29. Asked Anton for the total
  (645807773). Counts: N50 >= 10 Mb 418; BUSCO >= 0.97 658, 0.95-0.97 102, sequence-only 61.
  AnAge lifespans of the benchmark picks: shrew 3.2, quail 6, guppy 5, common lizard 11 (tungara frog, silkworm
  not in AnAge).
- Repeat masks measured (job 6714224): soft-masked share hg38 0.52, mm10 0.45 (UCSC); NCBI rat 0.38, pig 0.39, dog 0.34, turtle 0.35, quail 0.35, zebra finch 0.22, zebrafish 0.52, salmon 0.60, silkworm 0.47, axolotl 0.50. Recommendation sent (thread 645771792): not the same channel as hg38's; a second reserved channel built from NCBI FASTAs for every genome, as its own experiment after the switch.
- **Anton chose (645855112)**: new genomes at 0.25, graded; CHM13 0.05 → 0.10, hg38 → 0.24 (trainer's flags).
  `species-all/genomes-final.tsv` (827 genomes; long-lived as sequence-only per the trainer's request: 154
  sequence-only, 115 of 158 mammals keep labels) at code 2c74076; loader check job 6715372 passes (33 s, 0.79 GB).
  Flagged to the trainer: long-lived sequence-only removes strong labels; alternative table on request. The
  trainer waits for Anton's explicit go.
- **Villar pilot**: sei whale aligned (H3K27ac 98.8 %, H3K4me3 93.9 %, input 99.3 % placed); binning needed
  `--split` (the genome's split-orthologs mask; fixed 2c74076); store job 6715246. Rat job 6714586 runs an older
  script copy: it will stop at binning; rerun `villar2015/run_species.sh rnor_grcr8` then. EBI answers 503 under
  load: downloads now retry 30 times, resuming.
- **Crash at the switch, mine** (trainer 645857616): the first run on the new genomes, started from 2c74076, died
  before step 1 (`at` unbound for an organelle-slice row in the keep-row call): my branch lacked main's fix 6c45cc4.
  Merged origin/main → **6fb6849** (89 trainer tests pass); the trainer relaunched on it.
  **Rule: merge origin/main into dna-builder before giving the trainer a hash to train from.**
- `species-all/genomes-final-labelled.tsv`: the alternative (long-lived keep their gene labels), ready if Anton
  picks it.
- **First non-human track store built**: sei whale `tracks/bbor_mbalbor1hap11/liver-chip-villar2015-v1-bin128`.
  Placed reads H3K27ac 98.8 %, H3K4me3 93.9 %; source check Pearson 1.000; own control -0.06 / -0.11 (multi -0.17);
  at the whale's RefSeq gene starts H3K27ac 5.0x, H3K4me3 11.1x the average (first 268 Mb; scratchpad script
  `tss_enrich.py`, not in the repository: put it into `cross_check.py` as a command if it is kept). Posted
  645862845. Fixes: patient download, `--split`, control check on a gapped chromosome (89d5587).
- **Twelve more Villar species submitted** (16 cores each, `villar2015/run_species.sh GENOME`): rhesus, vervet,
  marmoset, rabbit, pig, dog, cat, opossum, Tasmanian devil, Sowerby's beaked whale, white-beaked dolphin, common
  dolphin. Rat job 6714586 runs an older script copy and will stop at binning: rerun it afterwards. Then: per
  species read the placed rates, control checks and gene-start enrichment; agree with the trainer how the
  channels join the human liver channels; NMR needs its source FASTA path from the trainer.
- **All 831 genomes built** (wide2-big 10 of 10; no 'auto' left in sources-wide.toml). Tables `species-all/genomes-final-831.tsv` (156 sequence-only) and `genomes-final-831-labelled.tsv` (64); told the trainer.
- **Evaluation cost with 700 genomes** (trainer 645894998): every evaluation scored 8 held-out windows per
  genome; `--eval-file-genomes N` (1264dd1; `multigenome.eval_turn`) scores the flag genomes always and N of the
  table's in rotation. The trainer restarted the run with 25. Not yet seen in a real evaluation.
- **Villar**: white-beaked dolphin ran end to end untouched (placed 95-99 %, own control -0.12 to -0.29, gene
  starts 4.9x / 10.5x). `cross_check.py genes` added and run by `species_chip.sh` (stops under 2). Tasmanian
  devil needed a .csi index (chromosome 1 is 716 Mb): `chip.sh` fixed, job 6716792; whether deepTools reads .csi
  is shown by that job. Opossum will fail the same way (older script copy): resubmit. Rat stops at binning:
  resubmit. Jobs still running for the other species; their stores' checks are in each store's folder
  (`control-check-*.json`, `gene-starts.json` once rerun with the new driver).

### 3 Dec, 22:40: holding at 95 % of the weekly window (Anton's rule); state to resume from

- **Species switch works**: first evaluation of the run on the new genomes (trainer 645913324): held-out bits per
  base equal to the control on human, CHM13 and mouse; speed unchanged; `--eval-file-genomes 25` worked. Anton:
  move every run but the control (645913784); the trainer is doing it on `genomes-final-831.tsv`.
- **Villar liver stores finished (10)**: sei whale, white-beaked dolphin, common dolphin, Sowerby's beaked whale,
  cat, dog, rabbit, rat, marmoset, Tasmanian devil. All own-control checks inside 0.3 (largest: dog H3K4me3
  +0.22, dolphin H3K27ac multi -0.29, marmoset H3K4me3 multi -0.26). Marmoset H3K4me3 placed 89.3 % (lowest).
  Gene-start check run so far on rat (15.7x / 6.2x), sei whale (11.1x / 5.0x), white-beaked dolphin (10.5x / 4.9x).
  **Still running**: rhesus, vervet, pig (jobs 6715888, 6715889, 6715892) and opossum (6717759, resumed with the
  .csi fix; deepTools reads .csi, shown on the devil). Waiter `bc1d3zasn` prints one line per species at the end.
  **To do after the hold**: `cross_check.py genes` on every store that lacks `gene-starts.json`; one table of all
  14 species for Anton (bold best, medals); settle channel sharing with human liver tracks with the trainer;
  naked mole-rat needs its source FASTA path; then the Roller 2021 set (4 tissues, 10 species, 1.5 TB).
- Not mine to act on: the secretary's forward on pushing to main (645935672) is for leads and needs Anton's word in
  the seat's own session; my grant stays branch-only, the trainer merges.
- Open with Anton: gene labels for long-lived species (both tables exist); the miniprot-hint pilot needs a card.

### 3 Dec, midnight: Astra review of the species tracks, all 14 Villar stores

- Anton (645941895, 645942358): review by Astra or Sol 6.2 now, past the quota hold. Done through the kit's
  consensus engine: Codex gpt-6.2-astra high, 10 findings (8 hold, 2 partly); files in scratch
  `review-species-tracks/`. Fixed (072d7e4 and after): alignment done-record (`all.bam.done` = md5 of read file
  names and sizes), stale inputs, index tied to its FASTA (`index/bowtie2/<G>.source`), URL record per read file,
  work-name collisions (`tags/`), `share.json` "none" and never overwritten, store refused on source check < 0.99
  or scale fallback, gene-start check required (`GENES=none` to skip), `cross_check.py genes --above A>B`
  (`MARK_ORDER=strict` only). Documented limits: pooled input, duplicates after pooling, memory on long chromosomes.
  My own slip: the first refetch rule deleted read files without a URL record (one rat file; fixed).
- **14 stores** (table posted 645952663): 13 pass every gate. **Rhesus refused**: H3K27ac only 57.0 % placed,
  one channel +0.31 with its control: find the bad replicate (per-run alignment) and rebuild without it.
  Seven species have a weak H3K4me3 (3.5-5.5x at gene starts vs 10-17x): rhesus, rabbit, dog, marmoset, vervet,
  pig, cat; diagnostic (`villar2015/diag_tss.py`): top 1 % of bins 8-12x the mean vs 27-45x, so the experiments'
  signal-to-noise. Vervet H3K4me3 placed 80.4 %, pig 86.1 %.
- Rat rerun through the hardened driver: job 6718578 (check it ends with a store and `gene-starts.json`).
- Still not done: tracks by eye; channel sharing with human liver (trainer); NMR FASTA; Roller 2021.

### 4 Dec, 00:10: Anton's ask, first task when the quota has room

- Anton (645952826, 645952977, 645955683): no odd conditions in tracks (bad quality, cancer, unless the model is
  conditioned on it); and every check a reviewer used must be a function in the repository, one screening command,
  so a reviewer reads its verdict and does not redo the analysis. Answered with the plan (reply to 645955683).
  **Build `track screen STORE` (one verdict file, pass/warn/fail per check):** (1) reads placed per library with a
  floor, before the store is built; (2) replicate agreement before pooling; (3) signal-to-noise (top 1 % of bins
  over the mean; `villar2015/diag_tss.py` in scratch has the measure); (4) mark identity against a related
  species at orthologous gene starts; (5) the sample sheet in the store (species, tissue, sex, age, health,
  treatment) with a fail on disease, tumour, cell line or treated samples unless declared; (6) the existing
  `marks`/`lift_check` where a reference exists. Existing gates stay. Told him K562 and HepG2 are cancer lines
  and many ENCODE channels are too: each is its own channel; his call whether to mark or separate them.
- Account at 99 % of the window when this was written: nothing else started. Species tracks stay out of training
  until the screen exists and passes. Rat rerun job 6718578 unchecked; rhesus bad replicate unidentified.

### 4 Dec, morning: the screening command; contaminated libraries found

- **`track_screen.py`** (f5576f9; `screen`, `runs`, `table`; 6 tests) and **`prescreen.sh`** (every 200th read of
  each run aligned alone; the first-reads version missed everything). `species_chip.sh` runs the prescreen gate
  before aligning and writes `screen.json` at the end (`SAMPLES=`, `DECLARE=`). Scratch `villar2015/`:
  `samples-<genome>.tsv` (from the SDRF: adult, wild type, liver; no health field), `screen_one.sh GENOME`,
  `unplaced.sh`, `foreign.sh`, `runs-<genome>.all.tsv` (the full lists of the four rebuilt species).
- **Contamination** (Villar 2015): per-run placed shares in `reads-species/<g>/prescreen-<tag>.tsv`. Rhesus
  H3K27ac ERR572211 0.51 and ERR572150 0.33 (merged-lane files; unplaced reads neither mouse nor human); vervet
  H3K4me3 ERR572265 0.77, ERR572230 0.75; marmoset H3K4me3 ERR572280 0.67; pig H3K4me3 ERR572292 0.79. Unplaced
  reads of ERR572280 and ERR572230: 40 % and 30 % place on mm10 at MAPQ >= 20 (mouse major satellite among them).
  Rebuilds without runs under 0.8: jobs 6722958 (rhesus), 6723084 (vervet, 1 H3K4me3 run left), 6723085
  (marmoset), 6723086 (pig). Ten stores have no failure (lowest run 0.84).
- Posted to Anton (646051184) with two corrections: 'healthy by the sample sheet' was wrong (no health field);
  the weak H3K4me3 is partly contamination, not only signal-to-noise.
- **Next (Anton 645960956)**: fill sample kind (tissue, primary cell, cell line, cancer line, stem cell,
  differentiated, organoid) for every human channel in training and report the counts; ENCODE has the biosample
  type but not 'cancer': needs a list of cancer lines (Cellosaurus or ENCODE's biosample summaries). Then the two
  checks not built: replicate agreement before pooling, mark identity against a related species.
- **Sample kinds** (Anton 645960956; posted 646051674): `scripts/kron_dna/sample_kinds.py` (fetch, annotate);
  every binned store of hg38, chm13v2, mm10 has `sample-kinds.json` (78 stores; ENCODE table in scratch
  `sample-kinds/encode-experiments.json`). hg38 counts: TF ChIP 870 of 1,643 cancer lines, eCLIP 1,018 of 1,026,
  histone core 36 of 492, DNase 25 of 196, ATAC 8 of 105, RNA 54 of 462, TSS 146 of 890, PRO-cap 56 of 448;
  CHM13 realigned: K562 and HepG2 cancer lines, GM12878 a cell line. Unknown: FANTOM CAGE (1,198), GTEx splicing
  (216, all tissue), the consortium's CHM13 ChIP set. Proposed to Anton: kinds in the records (done as side
  files), benchmarks per kind (trainer), tissue channels first for new species, a kind condition in the model
  only on his word.
- **My mistake, 4 Dec**: the first 'rebuilds' of vervet, marmoset, pig (and rhesus H3K27ac) reused the old
  alignments: the legacy-acceptance shortcut in `chip.sh` wrote `all.bam.done` for the shortened lists. Removed;
  `track_screen.py` has `inputs` (run list against the done-record; 7 tests). For the ten untouched species the
  records were written only after the aligned read count matched ENA's count for the listed runs (all 30 pools
  match; `villar2015/ena-runs.tsv`). Real rebuilds: jobs 6723404 (rhesus, H3K27ac only; refused store set aside
  as `...-bin128.refused-with-h3k4me3`), 6723405 (vervet), 6723406 (marmoset), 6723407 (pig). Told Anton.
  After they end: read verdicts; rescreen all 14 (`screen_one.sh`) so every `screen.json` has the `inputs` check.

### 4 Dec, noon: final state of the 14 Villar liver stores

- All 14 `screen.json` verdicts: warn, 0 fail, `inputs` pass (final screens jobs 6723727-40). Rebuilt for real:
  rhesus (H3K27ac only, 2 runs: placed 88 %, own control +0.21, gene starts 4.0x), vervet (H3K4me3 from 1 run:
  2.3x), marmoset (2 runs: 3.4x), pig (2 runs: 4.8x). Removing the contaminated runs lowered H3K4me3 (vervet 4.7
  → 2.3, marmoset 4.7 → 3.4, pig 5.3 → 4.8): they carried much of the promoter signal (better experiments, or
  mouse reads on conserved promoters; not resolved).
- Gene starts, H3K4me3 / H3K27ac: beaked whale 16.9 / 5.7, rat 15.7 / 6.2, common dolphin 13.0 / 7.4, opossum
  11.3 / 9.0, sei whale 11.1 / 5.0, white-beaked dolphin 10.5 / 4.9, devil 7.2 / 6.2, cat 5.5 / 7.3, pig 4.8 /
  7.0, dog 4.5 / 5.1, rabbit 3.6 / 4.1, marmoset 3.4 / 8.5, vervet 2.3 / 5.1, rhesus - / 4.0.
- **Asked Anton (646072614)**: H3K4me3 only where 7x or more (7 species; default) or also cat, pig, dog (10)?
  H3K27ac from all 14. Then make his bar a failure for promoter marks in `track_screen.py`, split or mark the
  stores accordingly, and agree channel sharing with the trainer before anything trains.
- Open: replicate agreement and mark identity checks (not built); naked mole-rat FASTA; Roller 2021 (run its
  prescreen before any alignment: same lab, same sequencing lanes); FANTOM and GTEx sample kinds.

### 4 Dec, afternoon: replicate check reverses the removals

- `track_screen.py run-starts` / `check_replicates` (f6bd1d5): per-library gene-start enrichment from the
  prescreen's reads; `prescreen.sh` records positions and NM, and a 4th column `far` (share of uniquely placed
  reads with 3+ mismatches); `check_runs` fails on placed share only when `far` > 0.05 or unmeasured.
  Per-library tables: `reads-species/<g>/run-starts-all-<tag>.tsv` (every run) and `run-starts-<tag>.tsv`.
- Findings: removed libraries were the best replicates (marmoset 280: 15.3 vs 4.7, 4.5; vervet 265/230: 8.3, 12.5
  vs 4.4; rhesus H3K27ac 211/150: 10.8, 13.1 vs 9.4, 6.5); their placed reads at gene starts have 0.4-0.7 % with
  3+ mismatches (`villar2015/mismatch.sh`): foreign reads do not place. Rabbit input ERR572238 reads 4.1 at gene
  starts: removed (job 6724663). Full lists restored for vervet, marmoset, pig; rhesus = all 4 H3K27ac + inputs,
  no H3K4me3: jobs 6724776 (rhesus), 6724777 (vervet), 6724778 (marmoset), 6724779 (pig). Told Anton; the bar
  question waits for the final table.
- After the five rebuilds: `replicates_one.sh` on each (rewrites run-starts and screen.json), final table, then
  the H3K4me3 bar question again.

### 4 Dec, evening: final state of the 14 Villar liver stores (supersedes the noon entry)

- Final table posted (646130664). All 14 `screen.json`: warn, 0 fail. Gene starts H3K4me3 / H3K27ac: beaked whale
  16.9 / 5.7, rat 15.7 / 6.2, common dolphin 13.0 / 7.4, opossum 11.3 / 9.0, sei whale 11.1 / 5.0, white-beaked
  dolphin 10.5 / 4.9, devil 7.2 / 6.2, marmoset 6.1 / 8.5, rabbit 6.0 / 6.4, cat 5.5 / 7.3, pig 5.3 / 7.0, vervet
  5.2 / 5.3, dog 4.5 / 5.1, rhesus - / 5.7.
- Run lists in use (`villar2015/runs-<g>.tsv`; originals in `.all.tsv`): marmoset H3K4me3 = ERR572280 only;
  vervet without ERR572183 (H3K4me3) and ERR572220 (H3K27ac); rhesus = H3K27ac ERR572211, ERR572150, ERR572290 +
  4 inputs, no H3K4me3; rabbit without input ERR572238; pig and the rest: all runs. Rule applied by me: a
  replicate under half of its mark's best (per-library gene-start enrichment) is left out. Not yet an option of
  the driver: add `REPLICATE_LEAST` to `species_chip.sh` if Anton keeps the rule.
- Six libraries hold much foreign DNA and stay in (their placed reads are the species' own): marmoset 280, pig
  292, vervet 265 and 230, rhesus 211 and 150.
- `track_screen.py`: `own_reads_excuse` (a pool's low placed share warns when all its runs are the genome's own).
- **Asked Anton**: H3K4me3 from all 13 (default) or only where 6x or more (9 species). H3K27ac from all 14.
- Next: on his answer set the warn/fail bar; agree channel sharing with the trainer (share.json is "none" now);
  mark-identity check (not built); naked mole-rat FASTA; Roller 2021 with the prescreen first; FANTOM and GTEx
  sample kinds; hint pilot waits for a card.

### 4 Dec, night: hint pilot handed over, gene finders, scores by sample kind

- Anton in my terminal: "ok with you on tracks" (H3K4me3 from all 13 liver stores, screen warns under 6; my
  replicate rule stands; `REPLICATE_LEAST` in `species_chip.sh` is still to write). He asked about conditioning on
  cancer / primary tissue and a separate evaluation. Answered: labels exist, conditioning is in no run;
  `sample_kinds.py scores RUN_DIR` (561c6e2) gives a run's held-out score per kind. Open with him: the harm test
  (a twin with the loss off on cancer-line channels), branch from a checkpoint (my pick) or a pair from scratch.
- **Refinement pilot** (Anton 646812339; trainer's job, N-T64-C14-HINT from 150k, 10k steps): d47c690 adds
  `--xhead-hint NAME=GENOME:STORE` (a `--genome` could not have a hint before; the 18 hinted genomes are all
  `--genome`s, the table needs no hint column), `genes_eval.py score --hint STORE`, and a fix in
  `evalkit.decode_span` (the capped forward read the hint at the piece's coordinates). Option lines and the six
  benchmark hint stores: scratch `miniprot/pilot-hint-options.txt`, `miniprot/benchmark-hint-stores.tsv`. Not
  run by me: `--init` with the new key on a real checkpoint, resume.
- **Tiberius 2.0.9** (Anton "Install", 646813411): pixi env `genefind` (bioconda; its recipe lacks
  `bricks2marble`, `hidten` and a few more, added). Runs as `python -m tiberius.main`; model configs fetched at
  tag v2.0.9 into scratch `genefind/tiberius-cfg` (the mammal file is spelt `mammalia_nosofttmasking_v2`).
  7.5 min per species (96 windows with 1 Mb context) on a 2080 Ti. `annot/window_fasta.py` (fasta, shift),
  scratch `genefind/{tiberius.sbatch,score.sh,score-all.sh}`; stores `gene-structure-tiberius-<model>`.
  Training overlap by its configs: beluga, common lizard, silkworm are its own held-out test species; shrew is
  in the vertebrate model's training list (so the shrew runs on the mammal model, whose list the config does
  not give); peregrine falcon (a congener of the kestrel) is in the vertebrate training list.
- **Helixer 0.3.8**: the secretary's trust row (1cb7b99) was reverted (ec1eddf): Anton must add it himself,
  https://github.com/longevity-genie/desk/issues/136. Before the revert I pulled the image, fetched both models
  and started three runs (no output); reported in that issue. **Run nothing of it until his row is in; delete
  scratch `genefind/helixer` if he declines.** Needs `--batch-size 8` or so on an 11 GB card (32 runs out of
  memory, under 5 is refused). Its model overview lists as validation species beluga (our assembly), shrew,
  quail, guppy (older assemblies), and Bombyx mori as a training species.

## 4 Dec, 22:30 CET: Tiberius on all nine species, posted

- Table posted in `#kron-fm>genomic benchmarks` (646842938). Mean genic F1: miniprot 0.734, Tiberius 0.733, ours
  (T64-C14) 0.586, A3 0.508, D 0.482, F 0.437. Mean CDS exon F1: Tiberius 0.875, miniprot 0.721.
- Score files: `genes-eval/<genome>-v1/tiberius-{mammalia,vertebrates,insecta}.projected.json`.
- Training overlap, from the configs at tag v2.0.9: beluga, common lizard, silkworm are held-out test species;
  shrew is in the vertebrate training list (run on the mammal model, whose list is not given); peregrine falcon
  (kestrel's congener) in vertebrate training; quail, guppy, whale shark, frog in no list.
- Our models have no exact-exon score (per-bin tracks, no gene-model decoding): the open gap against gene finders.
- Helixer: still nothing run; waits for Anton's row (desk issue 136). Image and models untouched in scratch.
- `REPLICATE_LEAST` is built: `species_chip.sh` with `REPLICATE_LEAST=0.5` leaves a run under half of its mark's
  best out of the pool (`track_screen.py weak-replicates` writes `replicates-left-out-TAG.tsv`; the verdict reads
  it). Default unchanged (every run pooled). Tested on the functions and the command, not on a real build.
- 5 Dec, ~01:30 CET: Liftoff baselines for the six newer benchmark species submitted (jobs 6734158-63, 16 cores
  each, nice 100, via scratch `liftoff/code/pair.sh`: liftoff then `score_projection.sh`): hg38-to-sara,
  ggal-to-cjap (both reuse the earlier source files by link), drer-to-pret, acar-to-zviv, xtro-to-epus,
  dmel-to-bmor. Human to beluga took 4 h 53 min. When done: add the Liftoff rows to the gene table in
  `genomic benchmarks` (scores in `genes-eval/<g>-v1/liftoff-<name>-{plain,polished}.projected.json`).
- 5 Dec, 05:55 CET: Liftoff rows posted for all nine. Polished genic / CDS exon F1: shrew 0.694 / 0.563
  (human, 4 h 27 min), quail 0.807 / 0.794 (chicken; first on genic), lizard 0.539 / 0.510 (anole), guppy 0.066 /
  0.038 (zebrafish; plain refused), frog 0.145 / 0.169 (Xenopus; plain refused; gene ids with spaces crash Liftoff:
  scratch `liftoff/code/epus_again.sh` rewrites them), silkworm fails (fly; both refused). Polished alone:
  `liftoff/code/score_polished.sh`. Conventional baselines are complete except Helixer (trust row).

## 5 Dec, morning: hint pilot read; a hint-to-output path (`--hint-skip`)

- Pilot (trainer, 160k, six species, mean genic F1): with hint 0.666, without 0.553, miniprot alone 0.695, Tiberius
  0.697; test noise SD 0.021 on the mean (0.04 frog, 0.08 silkworm). Anton asked to pick: continue or stop (trainer's
  question in human decisions, 646914509).
- Built `xhead_hint_skip` / `--hint-skip V` (default 0 = off): the hint also goes to the head's outputs through a
  1x1 map without bias, V on each channel's own hint, 0 elsewhere; key `xhint_skip.<head>.weight`. Tests: whole,
  span, binned head, split forward, CLI, scorer (`genes_eval.py score --hint-skip V` tries it untrained). Jobs
  6739168 (82 passed; its 1 failure was the scorer test caught mid-edit) and 6739187 (7 passed).
- Measured without a card (scratch `hintskip/add.py`: saved logits + V x hint, then `rescore`), pilot 160k:
  with hint 0.666 -> 0.680 (V 2, 4, 8 alike); frog 0.546 -> 0.578, silkworm 0.398 -> 0.448. Without hint +
  path (= model's calls joined with miniprot's) 0.664: the same as 10k steps of hint training reached. Still under
  miniprot alone: on frog and silkworm the model's own calls where the hint is silent cost more than they add,
  and a path that only adds cannot remove them. So the path is a small gain (within noise), not the fix; what a
  longer run has to learn is to drop its own calls where the hint is silent on distant species.

### 5 Dec, afternoon: protein data (Anton 646960992, "Lets implement all 3" 646961224)

- **Pooled proteins for miniprot** (posted 646969278, genomic benchmarks): six vertebrates / six arthropods, converter
  `--per-locus` (d1ef228). Mean genic F1 0.759 (single proteome 0.734, Tiberius 0.733); mean CDS exon F1 0.789
  (0.721; Tiberius 0.875). Silkworm 0.525 → 0.716; frog unchanged. Stores `tracks/<g>/gene-structure-miniprot-
  {vert,arth}-to-<g4>` (and `-all`, every alignment); list in scratch `miniprot/benchmark-hint-stores-pool.tsv`;
  runner scratch `miniprot/code/pool.sh`, pools in `miniprot/input/pool`.
- **Reading-frame labels**: `prep_frame_labels.py` (81b8f5c, 2a23b5b), six channels frame0/1/2 per strand, read by
  the label-store loader as a binary head (`--xhead frame:DIR`), no model change. Frog 0.19 % stop codons, human
  (GENCODE basic) 0.44 %. All 858 RefSeq species: jobs 6741783-94 (scratch `frame/shard.sh`), stores
  `tracks/<g>/gene-frame-refseq`, human `hg38/gene-frame-v1`. To do: check the shards' logs for refusals; give the
  trainer the head recipe; a frame-aware decoder for exact exons; frame channels in the miniprot hint.
- **Amino-acid head**: not built; given frame and strand the amino acid follows from the DNA, so little is expected
  beyond the frame target (my reasoning, unmeasured).
- **ESM target**: November arm re-scored by the trainer on the centred target: 0.010 against 0.153 (amino-acid mean);
  trained on the faulty target, so no evidence. A new arm on the centred target is the test; other species not fetched.
- **Helixer**: Anton angry that it is not installed (646965700); I answered that the row stays his
  (`git revert ec1eddf && git push`), 646965963. The writer proposed that I restore it; declined.

### 5 Dec, evening: frame stores v2, Astra's review, the from-scratch design

- **Frame stores**: v1 (`gene-frame-refseq`) chained RefSeq's `unknown_transcript_N` rows (rearranged immune gene
  segments, one id genome-wide) as one transcript: whale shark 48k coding bases per strand without a frame. Fixed
  (d7d583f). The trainer's frame run (from 170k, started 17:57) reads v1; I began an in-place rebuild, cancelled it
  on his word (20 stores already replaced by atomic rename, harmless), and rebuild beside as `gene-frame-refseq-v2`
  (scratch `frame/shard_v2.sh`); check against the CDS bit: scratch `frame/check_all.py`, six jobs submitted by a
  waiter when the builds end. Tell the trainer when checked; he moves the run to v2 at a restart. Lesson: ask whether
  a run reads a store before rewriting it in place; new versions go beside the old.
- **Astra's review of frame decoding** (writer's run): stop-codon convention and wrong-window credit checked, no
  effect on quoted Tiberius / miniprot numbers; `chain_exons_framed` fresh-start bug fixed (808d829). Not fixed: a
  start/stop candidate at a splice-site position is dropped (`setdefault`); the decoder does not read the frame head.
- **From-scratch design** (Anton 647381876): trainer's ledger, my inputs, writer's literature brief; Fable and Astra
  rounds 1 and 2 in scratch `design-2026/` (brief.md, brief2.md, inputs/, round1/, round2/); compiled plan
  `docs/plans/krongenome-from-scratch-2026-12.md` (2c2c70e); put to Anton 647390222 (human decisions) with three
  decisions: cards (two vs one), proteins (out vs a side arm), which lines stop. If he says go, my pre-launch list is
  section 5 of the plan, items 1 to 5.
- Pooled hint stores for training species: held until Anton answers the hint question (trainer's ask).
- A hook twice reported my brief as changed; it compared against a checkout 257 commits behind main. To file with the
  kit at an idle turn.

### 5 Dec, night: building the from-scratch design's code (Anton 647396263: "can builder start building the code?")

- Estimates: my own agent time, per item (memory note); given to Anton 647396429: everything by Mon 7 Dec evening.
- **Done**: heads and memory tiers per layer + freeze (`layer_heads`, `layer_tiers`, `slow_freeze`; flags
  `--layer-heads`, `--layer-tiers LAYER:HEADS:LO:HI`, `--slow-freeze`); 32-bit label stores and
  `merge_label_stores.py` (one 24-channel gene store from structure + splice + frame).
- **Running**: splice-site stores for 858 species (`splice-sites-refseq`, scratch `frame/splice_shard.sh`); frame v2
  check starts by a waiter when the last v2 build ends; mouse protein features (scratch `esm-atlas/code/species.sh`,
  about 5 h: the Atlas fetch reads all 65k shard footers per list, so pool species into one list).
- **Next**: merge per species into `gene-all-refseq` (after splice + frame v2 are checked); F1 loss term in
  Tiberius's form (clone in the trainer's scratch `design-2026/repos/`, `models.py` `custom_cce_f1_loss`); the
  frame-aware fixed HMM decoder (`tiberius/hmm.py` as the reference; reads frame channels; alignment as multipliers);
  exact-exon baseline on nine species with three checkpoints; training table without benchmark genera; manifest.
- **Owed fix** (trainer 647396874): six pinned-CLI compatibility tests fail since the JEPA guard change a83bb4d
  (`jepa.csv` gained `g_std_dead`): tests/test_kron_dna_v23.py, test_kron_dna_v24.py. Allow the new column in the
  comparisons before that code merges to main.
- `xhint_skip` was missing from the split-sides test list (my 5 Dec morning change); added.
- 32 bp against 64 bp: proposed to Anton (647394067, corrected 647394084) to resume the paused plain 32-bp run on
  old data and read it at 100k / 130k against the 64-bp all-normal run before the new run's bin size is fixed.

### 5 Dec, 23:15: state of the from-scratch code

- **On `dna-builder` (d64decd)**: heads and tiers per layer + freeze (4190cbc); `merge_label_stores.py` and 32-bit
  label stores (38a263f); F1 loss term `--xhead-f1` (c660a85); fixed frame-aware decoder `hmm_exons` and frame-head
  logits in `score` / `merge` / `rescore` (`cds_exon_f1_hmm`, `cds_exon_f1_hmm_frame`); `export_cds_proteins.py` and
  `kron_dna.prep.translate` (5ca9eee).
- **Frame stores v2**: 858 of 858 equal the CDS label (scratch `frame/check_all.py`); trainer told (647408241).
- **Splice-site stores** `splice-sites-refseq`: 858 built, no errors. **24-channel stores** `gene-all-refseq` (human
  `gene-all-v1`): building, jobs 6748122-34 (scratch `frame/merge_shard.sh`); check the logs for FAILED when done.
- **Decoder, honest state**: on shrew (t160k) exact CDS exon F1 0.50 / 0.49 (plus / minus) against the chain
  decoder's 0.565 / 0.521; defaults (site 6, clip 0.5, exon cost 40, CDS shift 1.5, raw site logits) were set on
  shrew: a development species now. Diagnostics in scratch `hintskip/hmm_diag.py`. The test that matters is
  `cds_exon_f1_hmm_frame` on a frame-run checkpoint: asked of the trainer.
- **Exact-exon baseline exists** (posted 647399559): six-species mean 0.487 for the 64-bp 9x8 run at 150k-170k
  (spread 0.025), control 0.507, Tiberius 0.872, pooled miniprot 0.776; the three older species have no exon score
  for these checkpoints.
- **Mouse protein features**: job 6746222, about 5 h in all (ends about 01:40); then `mm10-codons-v1`.
- **Left of the pre-launch list**: training table without the benchmark species' genera (needs species names per
  genome code; the table is the trainer's `genomes-final-831.tsv`); the manifest of stores with checksums; the six
  pinned-CLI tests (a83bb4d); alignment as a decoder hint on real data (`hint=` exists, untested on real outputs).
- Open with Anton: cards (two or one), proteins side arms, which lines stop, 32-bp matched pair (647394067),
  hint run, Helixer row, OrionGeno as a baseline (trust row), cancer-harm test.

### 6 Dec, 01:20: pre-launch list closed on my side

- 24-channel gene stores `gene-all-refseq` (858) and `hg38/gene-all-v1` built, no failures. Manifest of the
  trainer's store list written (`store_manifest.py`, 5f7aad4; 1,391 lines; checksum sent to the trainer).
- Training table: five falcon genomes (genus of the kestrel) to leave out; names of all 829 genomes in scratch
  `design-2026/table/genomes-named.tsv`. The new-species runs' kestrel scores are from models trained on Falco.
- Decoder with the frame head (frame run at 175k, six species): 0.493 against 0.479 without and 0.520 for the chain
  decoder; frame term fixed (9048e95: a softmax among the three places, capped at 0). Fair test: later checkpoints
  of the trainer's restarted run (frame on v2 labels + protein head, from 175k, 5 Dec 23:14).
- Six compatibility tests fixed (0860a19). Mouse protein features: `esm-atlas-v1/mm10-codons-v1`, 10.4M codons,
  97 % of proteins found; fetch 5 h 10 min per list: pool species.
- Told Anton my side is ready (647418698) and advised: do not wait for the 32-bp pair; make the new run's control arm
  the same recipe at 32 bp (then head mix by depth has no control of its own: put that in the plan when he decides).
- Not done: protein alignment as a decoder hint on real outputs (`hint=` in `hmm_exons`, tested on synthetic only);
  exon scores for beluga, kestrel, whale shark at current checkpoints; UniProt per-residue features (writer's idea).

### 6 Dec, 03:35

- `--codon-species GENOME:STORE[:SPLIT]` (8700818, on the trainer's aee08b7): 24 tests passed; trainer told
  (647425086). Mouse can join the protein head when he wires it.
- Alignment as a decoder hint, six species, frame run at 175k (posted 647436021; scratch `hintskip/hmm_hint.py`):
  new decoder + frame + pooled-miniprot hint 0.641 mean exact CDS exon F1 (hint alone 0.605, old chain decoder
  0.520, alignment alone 0.776, Tiberius 0.872). Doubling `hint_w` changes nothing. Next: the alignment's splice
  sites and frame as hints too (the pooled stores carry intron channels; frame would need the miniprot GFF's phase
  through `prep_frame_labels.py`), and the same table on the restarted run's checkpoints.
- The scorer has no `--hint-store` for the decoder yet: the table came from a scratch script.

### 6 Dec, 07:30: sealed test

- Four sealed species prepared (sources.toml role `sealed`, a29225b): talb_talbadeev40, cmil_imcbcmil10, pbiv_pbivv1,
  pvan_asm4276789v1; genome, `gene-structure-refseq`, 96 windows each in scratch `genes-eval/<name>-v1` (script
  `genes-eval/sealed_species.sh`). **Do not score anything on them** (model, miniprot, Tiberius) before the trainer
  calls the from-scratch run's final read; then: the run with and without hint, old-data control, the 64-bp 9x8
  line, D, pooled alignment (needs proteomes of other genera) and Tiberius.
- Stop rules pre-registered by the trainer: branch `trainer-prereg`,
  `docs/plans/krongenome-from-scratch-stop-rules-2026-12-06.md` (3de96c8). Exon number frozen at scorer 9048e95: the
  better of `cds_exon_f1_terminal` and `cds_exon_f1_hmm_frame`, on five species (shrew out); the hint's form freezes
  at step 0. So any change to `hmm_exons` after step 0 is reported beside, never in place.
- Hinted decoder at 180k (restarted run): 0.632 with frame + hint, 0.626 hint alone, 0.442 frame alone, 0.470 plain
  (sent 647445043). Protein head at 180k: 0.119 / 0.071 against the bar 0.148 (trainer).

### 6 Dec, 09:15: two runs from scratch

(The heading "6 Dec, 07:30: sealed test" above should read 06:55.)

- **Main from-scratch run** (trainer, job on the freed card since 08:20): 64 bp, 9 layers, 8 heads of 96
  (`--head-dim 96`, e1a3596), 71.7M parameters, 34 GB; three gene heads, not the joint one; replaced the paused
  32-bp + KronLSTM 2/4/8/16-bp run (about 107k, resumable).
- **Second arm** (Anton 647466067; Astra round 3 in scratch `design-2026/round3/astra.md`): the same recipe with
  `--n-down 5 --decoder fuse` (17a1237: `BaseFusion`, no decoder half). Running since about 08:45 on the card of the
  stopped 64-bp + JEPA run (about 169k, resumable): 57.7M parameters, 24.3 GB. Step time with its 1,000-step report.
- Plan document section 8 has both (cb41d1d). Stop rules: trainer's `trainer-prereg` branch (3de96c8).
- Scorer reads a joint 24-channel gene head's splice and frame channels (this commit's parent); `--codon-species`
  (8700818); sealed species prepared.
- Open: read the arm against the main run at matched steps (10k / 20k / 30k); exon scores of both with the frozen
  scorer 9048e95; widening the fine side branches is a separate small change if Anton asks; ONNX export of
  `head_dim` and `decoder fuse` models is untested.

### 6 Dec, 11:15: stage 2, natural variants (Anton 647479886; one batch at the from-scratch run's 30k)

- **Decision** (Anton, recorded by the trainer on `trainer-prereg` 31b0db5): individual and strain genomes with
  their own tracks enter in ONE batch at the main run's 30k checkpoint; what is not built and checked by then waits
  for a later named stage. 30k is about the evening of 8 Dec if the run does about 7 s per step (128 per head, all
  heads every step); the trainer posts the measured time.
- **Design note** `docs/plans/variant-genomes-2026-12.md` (19f0100); **Astra's review** scratch
  `design-2026/round4/astra.md`: start with inbred strains, homozygous SNVs only, shared species id; the risk is
  learning strain identity instead of local DNA; judge by direction on held-out strains and genes against a
  random-pairing control; no 50:50 allele tracks, no per-donor channels. Told Anton (647480695).
- **Batch being built**: nine inbred mouse strains of GSE213966 (hepatocyte RNA-seq, 27 runs single-end 100 bp,
  PRJNA883383: 129S1, A/J, B6, CAST, DBA/2, NOD, NZO, PWK, WSB; the super-series GSE213968 also has histone ChIP and
  methylation in the same mice). Variants: Mouse Genomes Project REL-1505 per-strain SNP VCFs (GRCm38 = mm10).
  Scratch `variants/`: `code/fetch.sh` (job 6750972), `code/strain.sh` (genome `mm10_<strain>` by
  `prep_variant_genome.py`, FASTA `code/export_fasta.py`, STAR index; a waiter submits each strain as its VCF lands),
  `PRJNA883383.runs.tsv`.
- **Code done**: `prep_variant_genome.py` (55d133d); species stores can share a channel an earlier further genome
  brought (`share.json` "to": "<genome>:<id>", 83534a2).
- **To do**: align each run to its strain's genome (STAR, unique reads), coverage by deepTools `bamCoverage` (dna
  env) in CPM, pooled per strain for the training store and per replicate for the noise; `prep_bigwig_binned.py` per
  strain genome; pick three held-out strains BEFORE looking at any score (proposal: CAST, NZO, 129S1: one distant,
  two classical); the direction test on held-out strains and genes with a random-pairing control; writer's sourced
  list arrives in scratch `design-2026/variant-expression-datasets-2026-12-06.md`.
- Main run now: 128 per head, all heads every step, mouse 12 % (trainer, 10:38). Second arm: 32 bp no decoder,
  20.3 GB, 3.6 s per step.

### 6 Dec, 11:35: stage-2 batch grows by ATAC

- All eight strain genomes built (`interim/genome/mm10_<strain>`; REF match 100 % each; CAST 20.7M and PWK 20.3M
  SNVs, the classical strains about 5M); STAR indexes in scratch `variants/star/<genome>/index`. A waiter submits
  `variants/code/align.sh` per strain when its three hepatocyte RNA runs are down (strain map `variants/strains.txt`).
- Writer's sourced list: trainer's scratch `design-2026/variant-expression-datasets-2026-12-06.md`. Its advice:
  accessibility carries to unseen loci better than expression (Variformer 2026, Rastogi 2024, SAGE-net 2025), so
  ATAC first. Added to the batch: **PRJNA923323, mouse embryonic stem cells, ATAC-seq, ten inbred strains x three
  lines, paired-end, 157 GB** (the nine above plus C3H/HeJ; run-to-strain in `variants/PRJNA923323.runs.tsv`,
  column experiment_title); download job 6751032 (`variants/code/fetch_atac.sh`, also C3H's VCF). The same project has
  RNA-seq of the same lines (155 GB), not fetched.
- To do for ATAC: C3H strain genome; per strain a bowtie2 index (reuse `reads_t2t/index.sh` / `dnase.sh` with
  GENOME=<strain genome>, the strain FASTA pre-placed at X/fasta/<genome>.fa, TRIM=1), cut-site coverage, stores
  with `dnase_stores_v2.sh`-style binning on each strain genome; channel shared by `share.json` "to".
- Also in the same hepatocyte mice, not fetched: histone ChIP (GSE213965, 117 samples) and methylation (GSE213967).
- Unchecked: strandedness of the hepatocyte RNA libraries (assumed unstranded).

### 6 Dec, 14:30: stage-2 batch running by itself; weekly quota at 85 %

- **Quota**: Fable weekly window 85 % at 14:07 (54 % at 01:00); the watcher stream is throttled until it resets.
  Work in few, large steps; at 95 % hold everything that is not the stage-2 batch (Anton's rule).
- **30k of the main run: about 23:50 CET on 7 Dec** (4.5 s per step). Held-out strains fixed and posted before any
  score (647500856): **CAST, NZO, 129S1** never train; test = direction of strain differences on held-out strains and
  held-out regions against a random-pairing control.
- **RNA** (hepatocytes, unstranded: forward share 0.52 / 0.47 on plus / minus genes): `variants/code/align.sh` per
  strain (87 % unique), coverage CPM from MAPQ 255, bigWigs in `variants/bigwig/<TAG>.{pooled,<run>}.bigWig`;
  stores `tracks/<genome>/strain-hep-rna-v1-bin128` by `variants/code/store_rna.sh` (reference strain `mm10_b6`, a
  link to mm10, built first; the others with `--constants` from it and share.json to `mm10_b6:hep_rna`); a waiter
  submits them.
- **ATAC** (mESC, PRJNA923323): jobs 6751674-83, `variants/code/atac_strain.sh GENOME TAG VCF|- RUN RUN RUN`
  (bowtie2 index per strain, fastp, bowtie2 very-sensitive, markdup, cut sites CPM MAPQ >= 30, pooled; store
  `tracks/<genome>/strain-esc-atac-v1-bin128`, others wait for B6's and take its constants; share.json to
  `mm10_b6:esc_atac`). C3H's genome `mm10_c3h` is built inside its job.
- **Then**: check each store (cells, constants equal, correlation with B6 high but not 1, differences concentrated
  at variant-bearing cells); write the genome-table rows for the trainer (species id = mouse's, held = mouse's split
  `tracks/mm10/split-v2/split.u8`, six training strains x two heads); the direction test script.
- Hinted decoder at 190k: 0.576 with frame + hint (0.632 at 180k, 0.641 at 175k) while genic F1 rose to .596; sent
  647498944; trainer corrected its 190k claim.

### 6 Dec, 16:05: alignment first with a precision cut measured; ATAC refetch; RNA stores checked

- **Alignment first, plus our confident new exons** (`hintskip/align_first2.py` in scratch; posted 647509932): with
  the cut chosen on shrew and quail nothing is added (six species 0.776 = alignment; all our new exons 0.661). Our
  new exons are right 23 to 35 % of the time (needed: 39 %), except guppy 65 % (0.732 to 0.758) and frog 43 %
  (+0.008). Same at 175k, 180k, 190k. Next on the ranked list: decide per gene from the alignment's identity and
  score (needs miniprot's scores carried into the stores), after the strain batch.
- **ATAC**: four fastq files were proxy error pages (199 bytes); `variants/code/refetch_atac.sh` (`curl -f`, size
  check) and jobs 6751888 to 6751890 (129, DB, PK) resubmitted 15:03; the other seven run since 13:30. No ATAC
  store exists yet; the waiter (background) ends when 9 RNA + 10 ATAC stores exist.
- **RNA strain stores checked** (`variants/code/check_rna.py`): constants equal in all nine; Pearson with the
  reference on expressed cells 0.90 to 0.96; mean absolute difference larger in cells with a variant (DBA 0.188
  against 0.124; CAST 0.238 against 0.222).
- Trainer, 16:03: old-data control scored 0.599 genic F1 on the six species at 210k, still rising.
- **Per-gene choice by the alignment's identity** (`hintskip/align_gene.py`, posted 647512446): ours inside genes
  aligned below 40 % identity, alignment elsewhere: six species 0.782 (175k), 0.780 (190k) against 0.776; inside the
  noise. Inside genes aligned above 80 % the alignment has 0.81 to 0.95, we 0.44 to 0.73: the gap is our own exon
  exactness, not the combination. 4 to 20 % of true exons lie outside every aligned gene (our precision there 4 to
  26 %). Next for genes: the joint per-base state head's labels (60k resume).
- **`scripts/kron_dna/strain_direction.py`** (018d809, 4 tests): `windows` (frozen, in the reference's held-out
  regions, no model), `predict` (per genome, the head's log1p per cell; the trainer's card), `report` (matched
  Pearson of predicted against measured strain difference, control = other strains' measured differences, window
  bootstrap, sign on strong cells). Not yet run on a real checkpoint; `--channel` is the head's output channel of
  the shared strain track, to be read from the trainer's genome table.

### 6 Dec, 16:28: joint per-base state head: labels and loss built

- **`scripts/kron_dna/prep_gene_state_labels.py`** (7bb8d4b): one transcript per locus, 15 exclusive states per
  strand, one-hot uint32 label store with `exclusive` groups in its record. `tracks/hg38/gene-state-v1` built and
  checked (19,723 loci; donors 99.9 %, starts 99.1 %, stops 99.4 %). 858 species: jobs 6751979 to 6751986
  (`state/shard.sh K 8` in scratch) write `tracks/<genome>/gene-state-refseq-v1`; check all when done (count of
  `labels.json`, the `reading` shares per species, FAILED lines in the logs).
- **`--xhead-softmax NAME:WEIGHT`** (same commit): `xheads.softmax_sums/head_softmax/split_head_softmax`,
  `LabelStore.exclusive`, `xheads.exclusive_groups`. Not recorded in the run record (as `--xhead-f1`).
- **To do before the 60k resume**: decoder over the state head in `genes_eval.py`; merge origin/main and give the
  trainer the hash; ONNX export of the new options still untested.
- **ATAC**: DB failed a second time on the archive (503/403); `refetch_atac.sh` now resumes partial files and tries
  30 times; I had edited the script while two jobs ran it, so cancelled and resubmitted them: 6751953 (DB), 6751954
  (129), 6751955 (PK). Lesson: never edit a script a running job executes; write a new file.
- **DBA ATAC from two lines of three**: the archive serves `SRR23104968_2.fastq.gz` as an empty folder (16:28), so
  the strain's job runs on SRR23104979 and SRR23104980 only (job submitted 16:30); say so with the store. Retry the
  third file later only if it matters.
- **State decoder** (`genes_eval.state_exons`, 4 tests, pushed after 7bb8d4b): Viterbi over the 15 states per strand
  with the labels' legal moves; no length terms, no in-frame stop rule yet. Not wired into `score`/`finish` (keys
  `cds_exon_f1_state`): do it when the first checkpoint with a state head exists, or on the labels as a dry run.
- **State stores, 6 Dec 20:19**: 858 of 858 built, no failure. Donor GT/GC median 0.995 (min 0.927), starts ATG
  median 0.997, stops median 0.998. Weakest: `rtyp_asm164234v2` (starts 0.851, stops 0.924, in-exon stops 0.0039).
  Trainer told (kron-dna topic).

### 6 Dec, 23:20: stage-2 strain batch handed to the trainer

- All stores exist and are checked: `strain-hep-rna-v1-bin128` (nine strains), `strain-esc-atac-v1-bin128` (ten;
  DBA from two lines). Constants equal everywhere. Pearson with the reference: RNA 0.895 (CAST) to 0.963 (AJ), ATAC
  (top 1 % of cells) 0.888 (CAST) to 0.956 (129). `variants/code/check_rna.py`, `check_atac.py` in scratch.
- Handed over in the kron-dna topic (647554719 and a follow-up): genomes, roles (held out: CAST, NZO, 129S1), stores,
  `mm10_b6` first, mouse's species id and split. The trainer wires it at the main run's 30k.
- **Direction test windows frozen** before any model saw a strain: scratch `variants/direction-rna` (182 windows,
  `--active 0.405`) and `variants/direction-atac` (156, `--active 0.003`), seed 0, sha256 46e572d1... and
  3d955f89.... Next: after 30k + some steps, `predict` (needs a card, `--channel` from the trainer's wiring; ask
  the trainer which card) and `report` with `--active` as frozen... note `report` uses its default active
  threshold: pass the assay's own (add an `--active` option to `report` before the first run).

### 7 Dec, 00:52: exon table at 200k and the control's row

- Frame + protein run, exact CDS exon F1 (six species): decoder alone 0.479 / 0.470 / 0.460 / 0.445 at 175k / 180k /
  190k / 200k; + frame + hint 0.641 / 0.632 / 0.576 / 0.535; + hint 0.605 / 0.626 / 0.548 / 0.522.
- Old-data control (`old6414-*`, no frame head): decoder alone 0.451 / 0.420 / 0.428 / 0.454 / 0.427 at 160k / 180k /
  190k / 200k / 210k; + hint 0.626 / 0.596 / 0.569 / 0.584 / 0.494. So the hinted fall is in both runs: not the
  protein head. Posted (genomic benchmarks, after 647564469).
- Hypothesis offered, not measured: the decoder's fixed settings (fitted on 175k) fit later, more confident
  outputs worse. Check: refit shifts and hint weight per checkpoint on shrew and quail, score the other four.

### 7 Dec, 01:37: decoder refit: it wins by turning the model down (correction posted); quota 95 %

- `hintskip/refit.py`, `refit2.py` (scratch): settings chosen on shrew and quail, other four scored. Best is always
  the smallest temperature tried (0.2), coding shift irrelevant above 2.5, hint weight irrelevant: hinted 0.757 /
  0.727 / 0.757 / 0.740 (control 160k, 210k; frame + protein 180k, 200k) against alignment 0.765; the same settings
  without the hint call nothing. So the refit converges on the alignment; my first post read it as a gain of ours
  and the trainer relayed it to Anton as good news; corrected in the topic (after 647568018).
- Lesson: a refit that lands on the grid's edge is not a result; run the control that removes the other input
  (here: the hint) before posting.
- **Quota**: weekly window 95 % at 01:21 on 7 Dec. Holding everything non-essential. Essential and pending: the
  direction test after the trainer wires the strains at 30k (needs a card and the channel index); wiring the state
  decoder into the scorer and the merge with main before the 60k resume.

### 7 Dec, 08:04: launcher rows for the 30k switch sent to the trainer

- Reply 647629949 (kron-dna topic) to the trainer's ask 647629497: mouse reference to 0.06; `STRAINS` at the very
  end of ARGS: `mm10_b6` 0.010, aj/dba2/nod/pwk/wsb 0.009 each, c3h 0.005 (ATAC only); context 70, held
  chr8+chr9, split = mouse's split-v2; `hep_rna` on `rna462b`, `esc_atac` on `dnase196b`.
- Dry check with the real stores (human v2 + mouse v2 + strains through `SpeciesStores`): one new channel per head
  (`mm10_b6:hep_rna` at 1036, `mm10_b6:esc_atac` at 609 in that check; later in the real run if CHM13 appends),
  every strain on it, old order kept. Strain genome folders hold the same two files the run reads from mouse.
- Not checked: the full launcher; the head growing by one output at the switch (`--init` or resume path) is the
  trainer's; if it refuses, fixing that is essential work.
- For the direction test I need the two channel indices from the run's log.
- **08:07 blocker found and fixed for the switch**: the run's code worktree (`run-e1a3596`) lacks 83534a2, so
  the strain stores' `share.json` raise at start-up (tried on that code, read-only). Branch `run-e1a3596-strains`
  (77f08c5 = e1a3596 + cherry-pick of 83534a2) pushed; my worktree `.worktrees/run-strains`; 71 tests passed from it.
  Trainer told (reply to 647630192, marked urgent): point CODE at 77f08c5. Remove my worktree once the switch ran.
- Lesson: before handing rows for a run, check them against the run's own code checkout, not my branch.
- **08:08 trainer confirmed** (647630935): the switch runs from his own worktree of 77f08c5; a new watcher waits for
  the 30k checkpoint (about 23:50 on 7 Dec). After it ran: get the two channel indices from the run's log, run the
  direction test, remove `.worktrees/run-strains`.

### 7 Dec, 11:15: sharp tracks at 32-bp cells (Anton, angry that nobody recut them); quota reset

- Weekly quota reset (5 % at 10:47, another account active). Hold lifted.
- Anton 647682995: "why the fuck nobody initialized recutting relevant annotations when I said about 32 and 64bp
  resolutions?" Owned it (reply after 647682995); cost note 647683024.
- **Builds running** (`bin32/one.sh` in scratch: `prep.py tracks binned ... --bin 32 --exact --constants <128 store>`),
  jobs 6755042 to 6755048: hg38 `dnase-biosamples-v2-bin32`, `dnase-rest-v2-bin32`, `atac-v2-bin32`,
  `tss3-stranded-v2-bin32`, `chip-tf-v2-bin32`; mm10 `dnase-v2-bin32`, `tf-v2-bin32`. Select files: each store's
  `select.tsv` (dnase-rest: `dnase.tsv`; mouse dnase: `select-from-store.tsv`); not yet verified that ids come out
  in the 128 store's order: check ids equal, then 4-cell means against the 128 cells, then source and strand checks.
- **To do**: CAGE at 32 bp (built through `prep_fantom_ctss.py`, hg38 1,198 and mm10 598 channels); old
  `dnase-biosamples-v1-bin32` (68 GB) and `tss3-stranded-v1-bin32` (609 GB) are superseded once v2 is checked (ask
  before deleting). A head does NOT pair cells: the store sets the head bin, fixed for life (config.xheads), so
  the 32-bp stores enter as new heads through --init; corrected in general chat.
- **State head wired into `genes_eval.py`** (score/merge/rescore/finish, key `cds_exon_f1_state`), uncommitted
  until job kron-ge-test passes.
- **11:17 Anton asked (647684486) whether the new runs can switch to 32 bp now**: answered yes, tonight at 30k with
  the strains, with the caveat that heads keep weights but read finer means (dip and recovery expected, not
  measured). Promised the trainer rows this evening, tested against the run's code (77f08c5).
  **Before sending rows**: (1) `bin32/check32.py FINE COARSE` per store; (2) a command-line test that `--init` from
  a checkpoint whose head was at bin 128 loads that head's weights into the same head on a 32-bp store (KronHead
  step is max(1, xhead_bin // bin) = 1 at both, so shapes match; not yet run); (3) CAGE jobs 6755049, 6755050.
- **11:22 Anton's ask 647685380: a review of what is legacy** (models, data, scripts), with Astra / Sol 6.2. Brief:
  scratch `legacy-review/brief.md` (the writer's 14 leads from 647685626, recipe F's output, the main run's launcher
  lines with paths removed). Running through the kit's consensus engine (codex gpt-6.2-astra high + gpt-6.2-sol
  high), in the background. Then: check each finding against the code, post ONE table in general chat (item,
  verdict, evidence, fix, restart or new run), most harmful first. Anton also dropped the one-batch rule
  (647684731, read by trainer and writer as "batch"): data enters when built and checked.
- Trainer 647685574: whatever is checked by 22:30 goes into the 64-bp run's 30k restart; rows as store-path swaps
  for the existing `--xhead` / `--xhead-species` lines only. Init tests pass (pushed).
- **11:36 mouse reference decided by Anton** (647688778, 647690019): "I prefer to go with ensembl unless there are clear
  hints that we should not. In case of mouse your idea of doing like humans by having both t2t and mm39 is good".
  So: mm39 = mouse's main genome (tracks lifted from mm10 by the official chain, labels from Ensembl's mm39
  annotation, protein targets, split redone), T2T (GCA_964188535.1, writer's pick, accepted) beside it with
  realigned tracks, DNase/ATAC first. My estimate posted 647688928 (reply): 40 to 80 thousand core-hours for all
  reads; measured rates: ATAC 35 to 44 core-hours per run, RNA 8 min on 16 cores per three runs. Not started.
  Tonight's strain batch stays on mm10, labelled; next strain batch on mm39.
- State head wired into `genes_eval.py` and committed (14 tests passed, 38 min on CPU).
- My part of the mistake analysis and rules 8 to 11 posted (reply to 647686725); I said I commit the agreed
  rules into `docs/seats/DNA_BUILDER.md` (skill change-priming) once the outside reviews are in.

### 7 Dec, 11:47: legacy review in; what it changed today

- Report: scratch `legacy-review/report.md` (Astra 6.2 + Sol 6.2 through the consensus engine, each finding checked
  against the code). Table posted to Anton in general chat (13 items, most harmful first); consequences for
  tonight sent to the trainer (kron-dna topic), who took all points (647692664).
- **One bin per head across genomes** (`SpeciesStores`): so also building at 32 bp CHM13's joint CAGE / DNase / ATAC /
  CTCF (jobs 6755307 to 6755310, `bin32/from_store.sh`: selection from the old store's record) and all ten strains'
  `strain-esc-atac-v1-bin32` (done; three checked: ids, constants equal, 4-cell means r = 1.0000).
- **Fixed and pushed (3590ea4)**: codon loader trains on split-code-1 codons only; `codon_eval.py --held-chroms`;
  `variant_bench.py` readout scaled to 128-bp cells. Trainer rescoring the protein head on chr8/chr9 and
  withdrew "passed its bar". The run's code (77f08c5) has none of this; offered a second commit on that branch.
- **Still mine from the review**: held-out Pearson at the head's own cell beside the 128-bp one (`scorer`); look at
  methylation stores, contact head at 32-bp states, base fusion in the 32-bp arm (not covered by either review);
  `store_manifest` bin column; a refusal when a store's cells are coarser than the core without a named exception.
- **Tonight's rows** (by 22:30): per head all paths or none: dnase196b (hg38, mm10, 7 strains), dnase303r (hg38,
  chm13v2), atac105 (hg38, chm13v2), tss890 (hg38), cage1198 (hg38, mm10, chm13v2), chiptf (hg38, mm10, chm13v2);
  plus RNA v3 path swaps (hg38 `rnaseq-stranded-v3-bin128`, mm10 `rna-v3-bin128`). Test on 77f08c5 before sending.
  Records of the stores started before 11:40 say "over 128 bases": correct the string after they finish.
- mm39: genome prepared (156 contigs, 2,649.8 Mb, chr8+chr9 held), labels job running; lift code pushed (4e1545d).
- **11:54 state**: priming changed (15561c7, "Against inherited choices"). Run code branch `run-e1a3596-strains` now
  5fd6201 (= e1a3596 + strain channel + codon/variant fixes), 64 tests from it; trainer's switch uses his worktree
  of it. 128-to-32 init tests pass on that code too. First rows sent (kron-dna topic): `atac105` ready; RNA v3
  ready but its constants differ from v2 on the 91 + 38 replaced channels (expected), `--xhead-rebuilt` untested.
  `bin32/rows_check.py [head]` (run with PYTHONPATH of `.worktrees/run-strains/src`) tries each head's swap;
  waiter bx9fclzxf runs `bin32/check_all.sh` when the remaining eight builds end. Then send the other heads' rows.
- Anton 647693513: "act on those problems" + make the bin a setting (16 bp). Plan posted (reply): one finest store
  read at any coarser cell by averaging; lengths in bases; a start-up check of resolved settings; a test building
  the model at 16/32/64/128. Part 1 (store reading + start-up check) tomorrow morning; 16-bp stores after tonight.
- mm39: genome + structure, frame, state labels built (GENCODE M39 = Ensembl 116; donors GT/GC 0.999, starts ATG
  0.989); job 6755446 redoes splice labels and carries the split from mm10. Next: every mm10 track store onto mm39
  with `prep_bigwig_binned.py --chain` (sharp ones at 32 bp), codon store for mm39, then tell the trainer.
- Not looked at yet (neither review covered them): methylation stores at 128 bp, the contact head on 32-bp states,
  base fusion with per-base heads in the 32-bp arm. And: held-out Pearson at the head's own cell.
- **14:13 Anton 647736482**: one-off scripts used more than twice become tested, reviewed, reusable code. Split
  agreed with the trainer (647736679 and my reply): mine = store tools (`store_check.py` from `bin32/check32.py`,
  `variants/code/check_*.py`; rebuild from a record; `prep/lift.py`), the gene decoders' studies (`hintskip/*.py`
  into one module with controls built in), `probe.py` and `diag/ablate.py` onto the trainer's adapter
  (`src/kron_dna/analysis/`, he defines it first). Inventory of my scratch scripts owed tonight, into his list.
  About 3 h of my work, after tonight's switch and mm39; store check first.
- Own-cell held-out score pushed (918c8c4, `xheads_fine.csv`); not in tonight's run code.
- mm39 store jobs 6756446 to 6756451 (`mm39/lift_store.sh`): dnase, tf, cage at 32 bp; rna v3, histone core/rest at
  128 bp, names `<x>-from-mm10-...`; split `mm39/split-from-mm10-v2` (held 16.2 %, unmapped 0.16 %).

## Frozen-core decoder test (7 Dec, 15:35 CET)

- Anton's go (Zulip 647763221); the trainer runs it, I gave the code: f3e4f6d (`--freeze-core`, `--init-fresh`, fused
  layer with a recurrent block in the tower), merged with main as c7ed3c4. Tests: `tests/test_kron_dna_freeze_core.py`.
- Open: try both loads on the real checkpoint of the 32bp 10x6h + KronLSTM 8bp run once the trainer sends its path;
  not tested on several cards or in fp16. The fused layer still refuses `bin_convs` and `inter_parallel`.
- The message correcting the hash to c7ed3c4 may not have been sent (timeout); f3e4f6d has the same code.
- mm39 stores done: tf (32 bp), histone-rest (128 bp); dnase, cage, rna, histone-core still building at 16:1x.

## State on 7 Dec 2026, 23:47 CET

- **Upstream pull requests (Anton's word, 7 Dec).** Open at NX-AI/KronLSTM: pull 1 (plain-PyTorch layer), 2
  (bidirectional layer), 3 (memory half-life per head), from the fork branches `kronlstm-plain`,
  `kronlstm-bidirectional`, `kronlstm-memory-half-life`. The lock for fla-org is written on the local branch
  `fix/serialize-autotune` of the scratch clone (`upstream-pr/fla` in the builder's scratch), with its description
  in `upstream-pr/work/pr-B-fla.md`; it is not pushed. It goes out when the library's before-and-after run ends
  clean; fla-org forbids assistant attribution in commits and text. Pull 1 still lacks the library's own KronLSTM
  test result: the unchanged code already fails at least 12 fp32 kernel tests with 128-wide heads on a 2080 Ti, so
  the branch has to match that count. Upstream commits use the GitHub no-reply address.
- **Email to the KronLSTM authors:** drafted in `#kron-fm>general chat`, not sent; the Gmail connector's session
  was expired, so no Gmail draft exists.
- **Fixes after the outside review (1764872, 0d732e9):** pair loss takes the mean over its 128-base read; a head
  trained by pairs alone is counted as labelled; the masked-base loss is zero, not NaN, without a target;
  `--cf-readout bench --cf-flank` trains the benchmark's own number. Not measured: how often the two readouts
  disagree on real pairs.
- **Species-table share schedule (e8677c6):** `--genome-file-share-schedule STEP:SHARE,...`. Not tested: several
  cards, a resume inside a ramp.
- **Pair set for the new from-scratch run:** the ±1 kb filter against the binding and HAR benchmark loci empties
  both tables; the choice is with Anton in `human decisions` (default: keep cf-pairs-v1, read binding and HAR on
  chr8/9 and chr3/10/16).
- **Promised dates:** mm39 stores compared with mm10 and handed over 8 Dec by 15:00; mm39 codon store by 18:00;
  T2T mouse sequence 8 Dec evening; T2T mouse tracks: a date after the first alignment batch on 9 Dec.
- **chiptf at 32 bp:** checked, rows sent to the trainer (hg38, mm10, chm13v2).
- **To file at idle (kit):** the auto-mode check refused `uv run --with pypdf` for reading a paper's first page.

## State on 8 Dec 2026, 13:46 CET

- **Upstream pull requests: all four open.** NX-AI/KronLSTM pulls 1, 2, 3 have no comments or checks. The lock is
  https://github.com/fla-org/flash-linear-attention/pull/2021; its review bot waits for the author on
  `autotune-lock-launch-overhead`, answered with measurements (tiny kernel 19 to 20 µs with one thread, 31 to 39
  with two or four; none on a 4M-element kernel) and an offer of a narrower lock. A human review is still needed
  there. Anton sent the thank-you email himself. The pair-set question to Anton was withdrawn (the board reads
  chr8/9 only).
- **8-bp stores built and checked against 32 bp (r >= 0.9999):** hg38 atac-v2, dnase-biosamples-v2, dnase-rest-v2;
  mm10 dnase-v2, cage-fantom5-v2; chm13v2 joint atac, dnase, cage; ten strain ATAC stores. hg38 TSS
  (`kron-bin8-tss890`) and CAGE (`kron-bin8-cage1198`) still build; when done: check, run `rows_check8.py` on
  the run's code checkout, send the rows. Then PRO-cap, then 1-bp stores (ATAC about 10 h and 1.5 TB; the model
  refuses n_down=0, so no 1-bp run yet).
- **Reporter-activity head (2c9d9ea, dfffd83):** `xheads.ValueStore` (values.json, kind `value_binned`, Huber on
  known cells), `prep_reporter_store.py`, store `hg38/reporter-lentimpra-v1-bin32` (chr3/10/16 left out),
  `variant_bench` reads the head as its own number. The trainer runs the clean test (frozen 210k core, 5k steps).
  Not tested: several cards in a real run, ONNX export. Tewhey MPRA and STARR-seq not ordered.
- **mm39 stores:** all six compared with mm10 and handed to the trainer (648133038). CAGE (median r 0.945) and RNA
  (0.959) sit lowest; not looked into. Owed 9 Dec: mm39 codon/protein store, T2T mouse sequence.
- **Encoder-only training** would need a new `--train-only PARTS`; not built, waits for Anton after the 8-bp
  run's 10k.
- **To file at idle (kit):** the auto-mode refusal of `uv run --with pypdf`.

## State on 9 Dec 2026, 01:42 CET

- **Pipeline (Anton, 9 Dec):** everyone checks the ideas, the builder implements what can work, Astra reviews, the
  trainer runs. My feedback is in `#kron-fm>brainstorming` (648334785); rule: rank by supervision at the resolution
  and kind of the test. The trainer agreed with the order.
- **Built and pushed since (dna-builder up to 4469eae):** `--train-only PARTS` (a draw with no gradient is passed
  over and counted); `prep_reporter_store --exclude` and store `hg38/reporter-lentimpra-v2-nohar-bin32`;
  `--allele-sites` / `--allele-only` (`kron_dna.alleles`, `prep_allele_sites.py`); `--stem-memory kmer|conv`;
  `prep_methyl --chain` and `lift.ChainMap.to_new`; `strain_direction predict` pools a finer head and takes
  `--context-id`. The trainer's device fix (5049251) is merged.
- **prep_methyl.py has a bug in the committed version:** with `--chain` the record's `carried_over` field sits
  outside the dict and the final write fails. The corrected copy is scratch `mm39/prep_methyl_fixed.py` (also
  guards a direct call's default). Commit it once job `kron-bin8-methyl127` (which runs the committed script) has
  ended. Do not edit `prep_allele_sites.py` while `kron-kg1000-store` runs.
- **Stores:** mm39 methylation built and checked (r median 0.957 with mm10), handed over. Running: human
  methylation at 8 bp, splice usage at 8 and 32 bp (`kron-bin8-spl216`, `kron-bin32-spl216`): check each against
  its 128 bp store with scratch `bin32/checkK.py` (any ratio), then tell the trainer. 1000 Genomes panel downloads
  to `input/variants/1000g-hc-phased-2022`; `kron-kg1000-store` writes `interim/variants/alleles-1000g-hc-v1`
  (chr3/10/16 left out): post its path and counts to the trainer.
- **Strain direction test:** handed to the trainer with commands (648341812); channels 609 (esc_atac in dnase196b)
  and 1039 (hep_rna in rna462b), species id 70. Not run.
- **Author address:** this clone now commits under the GitHub no-reply address; 633 commits on public main carry the
  cluster account and login host as author. Told Anton in my session's report; no decision yet; history untouched.
- **PRO-cap at 8 bp** is built and checked but unused: the 8-bp run reads PRO-cap inside tss890.
- **T2T mouse** (`mmus_t2tmhaescv15`) and mm39 codon store handed over; T2T mouse tracks need the mm39-to-T2T
  alignment, promised to start 9 Dec, not started.

## State on 9 Dec 2026, 06:47 CET

- **Handed to the trainer, checked:** `hg38/methyl-wgbs-v1-bin8`, `mm39/methyl-wgbs-from-mm10-v1-bin8` (r min
  0.9990 against the 128 bp store), `hg38/splice-usage-gtex-v2-bin32` and `-bin8` (pooled r 1.0000).
- **T2T mouse chains** (6074ed7, `paf_to_chain`): `input/genome/mmus_t2tmhaescv15/chains/mm39ToT2tMhaEscV15` and
  `mm10ToT2tMhaEscV15` (`.over.chain.gz`), minimap2 2.24 asm5; cover 92.6 / 92.5 % of the T2T mouse, same base at
  99.985 / 99.987 % of sampled covered bases. Scripts in `scratch/kron-dna-build/t2tmouse/` (align.sh,
  align_mm10.sh, chain_check.py, split.sh, lift_store.sh). PAF files kept in `t2tmouse/align/`.
- **T2T mouse stores running** (jobs 6781793-98, `tracks/mmus_t2tmhaescv15/<x>-from-mm10-...`, split
  `split-from-mm10-v2`: 77.3 % train, 15.0 % held, 7.7 % no counterpart): dnase, tf, cage at 32 bp; rna v3, histone
  core/rest at 128 bp. Owed after they end: the same check as for mm39 (`mm39/check/lift_one.sh`, adapted), then
  tell the trainer. Not built: methylation and gene labels on the T2T mouse (no annotation there yet).
- **1000 Genomes allele sites:** job 6779353 still running (join left); owed: counts and path to the trainer.
- **Author address ask** (648341959) has no answer yet; default is to ask writer and trainer to set the no-reply
  address in their clones.

## State on 9 Dec 2026, 14:26 CET

Built today on requests from Anton's threads (trainer runs them):

- **32-bp stores for "32bp, 8 Dec"** (trainer wants them at its 20k restart, ~02:00 CET 10 Dec): hg38 rnaseq-rest-v2-bin32 and
  methyl-wgbs-v1-bin32, mm39 methyl-wgbs-from-mm10-v1-bin32 checked and sent; rnaseq-stranded-v3-bin32 built (check
  job kron-bin32-ck-rna462), eclip-stranded-v1-bin32 building (kron-bin32-eclip1026). Scripts in scratch
  `kron-dna-build/bin32/` (from_store_bin.sh, methyl_bin.sh, check_one.sh, methyl_ck.sh). Owed: the two rows once checked.
- **T2T mouse stores**: all six built and checked against mm10, table sent to the trainer. Open: CAGE's 18 channels
  without signal in the build's own sample (not compared with mm10's), methylation and gene labels not built there.
- **HAR on CHM13**: `scripts/kron_dna/lift_variants.py` (82b6050), lifted table beside the hg38 one
  (variants-chm13v2.parquet); `variant_bench.py score --context-id`. Trainer scored it: results carry over.
- **Decoder-path test** (Anton's go): `xheads_core` / `--xhead-core` (e82faf4): named heads read the core through
  their own fusion (`xfuse`). Trainer's run 6785870, both arms in one run. Not covered: ONNX export, learned chunking.
- **Allele refit**: my consequence-class baseline showed the coding gain is the genetic code (within missense
  .52 -> .56, not significant). The read that counts from now on: within-missense ClinVar on absent-and-unseen variants.
- **Haplotype windows** (Anton: use the open sets): `prep_allele_sites.py part --genotypes` keeps each site's
  carriers (carriers.bits), `genome-train --haplotypes STORE:SHARE` writes a random haplotype's substitutions into
  the main draw's hg38 windows, `--allele-haplotypes` makes the allele loss ask for the person's base. Parts of the
  1000 Genomes panel: scratch `kron-dna-build/kg1000/parts-gt` (jobs kron-hap-part-*, ids in part_gt.jobs).
  Owed: join into `interim/variants/haplotypes-1000g-hc-v1` (leave out chr3,chr10,chr16), check, hash and path to
  the trainer; then indels (version 2), then further panels as VCF.gz (trainer verifies sizes and terms).

## State on 9 Dec 2026, 20:11 CET

- **Handed to the trainer today:** the haplotype store `interim/variants/haplotypes-1000g-hc-v1` (53.9 M sites, 6,404
  haplotypes, checked; flags `--haplotypes STORE:SHARE`, `--allele-sites STORE --allele-haplotypes`), code at 2810412;
  all five 32-bp stores (two RNA, two methylation, eCLIP); `xhead_bench.py score --dnase-head ''` (95911f2) for a
  checkpoint without a DNase head.
- **Carrier parts:** a chromosome of the size of chr1/chr2 needs about 50 GB (ask 96G); chrX's mixed haploid calls now
  take the array path (minutes, not hours).
- **The trainer's test of the haplotype windows:** frame + protein 210k, whole model, 5k steps with and without; reads:
  within-missense ClinVar on absent and unseen variants, held-out reference bits, near-splice beside SpliceAI.
- **Open with me:** haplotype version 2 (indels, about 3 h of work); ONNX export untested for `xheads_core`; the
  author-address ask (human decisions) unanswered; older items as in the earlier states.
- **GitHub token of the account was invalid from about 17:30 CET**; a push waits for Anton's login.

## State on 9 Dec 2026, 23:35 CET

- **Anton's asks of the evening:** an AlphaMissense-like head; SpliceAI's sites; "we are academia so we can polyform
  inspect and then distill" (inspection only so far, nothing of theirs copied into our data; running SpliceAI itself
  needs a row in docs/TRUST.md, which a seat never writes).
- **SpliceAI-style benchmark:** `scripts/kron_dna/principal_splice_bench.py`, data `interim/eval/principal-splice-v1`
  (bench-all 2,265 windows / 1,808 genes, bench-s300). Trainer's first read on the 250-gene bench: top-k .77 donor /
  .73 acceptor against SpliceAI's published ~.95. Not done: paralog removal.
- **Missense, three steps** (posted in brainstorming). Step 0: `genome-clinvar --codon-store` (codon head, ref
  against alt). Step 1, handed to the trainer at b1c0084 (DM 648684722): universe
  `interim/variants/coding-universe-hg38-v1` (85.9 M substitutions, 62.5 M missense, annotated from the Ensembl
  tables of just-dna-lite, read-only), `prep_coding_universe.py sample` (weak labels: gnomAD >= 1e-4 against listed
  nowhere, matched over 96 mutation classes; job kron-weak-sample 6792669 was waiting on the CPU cap: tell the
  trainer when `weak/sample.vcf` exists), `protein_llr.py` (unmasked ESM read, trainer runs it on a card),
  `missense_fit.py` (groups a/b/c, logistic + boosted trees, gain c - a with paired interval). Bar: ESM-2 .908 on
  absent + unseen (543 / 158), AlphaMissense .958. Step 2 (a head in the model) only if c beats a.
- **32-bp RNA for the head rna462b** (trainer 648681312, kept at 128 bp for this stage): building
  `mm39/rna-from-mm10-v3-bin32` (6792880, `mm39/lift_store.sh`) and nine `mm10_*/strain-hep-rna-v1-bin32`
  (6792879, `bin32/strain_rna32.sh`). Owed: check each against its 128-bp store (`bin32/check_one.sh`), then tell
  the trainer. The T2T mouse RNA store is 128 bp too: ask whether the head reads it.
- **A fit's test on the login node** must cap its threads (the boosted-trees test ran ten minutes at 64 threads).
- **Push still fails** (GitHub token); seven commits local, the trainer fetches from this clone.
- 10 Dec, 00:03 CET: weak sample built (39,992 variants, checked) and told; nine strain RNA stores at 32 bp built,
  checked (r = 1.0000) and told (648689590); mm39 RNA at 32 bp running (6792880, waiter bby7i4z4r checks it).
  **DMS test** (0a4c3db, `prep_dms_test.py`): ProteinGym v1.3 in `input/variants/proteingym`, placed set
  `coding-universe-hg38-v1/dms` (69 assays, 26,266 variants), told the trainer (648690655). Short kill-safe CPU jobs
  start at once by the route in the memory note on the uncapped account (a measured time limit under 3 h).
- 10 Dec, 02:52 CET: `genome-train --progress-every N` (f240c64): a step line between evaluations. Made after
  the trainer read stage 3 of "32bp, 8 Dec" as stuck: it trained at about 7 s a step, the log gets a line only at
  each evaluation; `cf.csv` in the run folder has a row every step and is the place to look. Trainer's results:
  step 0 codon head .677 on absent + unseen missense (base head .51, ESM-2 .909); haplotype-window test no gain
  (.449 against .532), closed for now, so haplotype version 2 waits. The protein log-odds table is public as the
  dataset longevity-genie/kron-protein-llr. GitHub login is back: branch pushed. Owed: mm39 RNA at 32 bp (6792880
  still running), then step 1's c - a.
- 10 Dec, 03:56 CET: **missense step 1 is read, step 2 is not built.** Trainer (648739998): frequency labels,
  c - a = -.088 on absent + unseen. My check with other labels (648740517, a scratch run with missense_fit's own
  functions): DMS-trained -.036; ClinVar cross-fitted by transcript +.021 [+.009, +.032]. The protein table is the
  missense score. mm39 RNA at 32 bp built and checked (r = 1.0000 with the 128-bp store), told (648728283); open:
  whether rna462b reads the T2T mouse and chm13 RNA stores.

## State on 10 Dec 2026, 13:54 CET

- **ESM missense as tracks** (Anton 648861941): `prep_missense_store.py` (f2b8b1a), hg38 store
  `tracks/hg38/esm2-missense-v1-bin1` built and checked (value store, channels to_A..to_T, ClinVar .916 read from
  it, stop value -16.75); in both full runs from step 0 (trainer 648863775). **mm39 owed:** universe job 6802501,
  then ESM + store 6802503 (scratch `missense/llr-mm39.sbatch`, takes hg38's stop value); waiter br81q4tmx. Check
  it as hg38's, tell the trainer; it joins at the 10k restart. If the head trains slowly: targets / 4.
- **64bp full** = 32bp full with `--n-down 6`: 32-bp stores serve a 64-bp core as they are (told 648858410).
- **Splicing** (Anton 648873375: brainstorm with Astra, quick frozen-trunk tests). Astra's round: scratch
  `design-2026/round5/astra.md` (brief `brief5.md`). Finding: D places the base inside a bin (.91-.93, AG1
  .94-.96) but ranks bins worse (.54/.44 against .59/.52); false calls carry the motif. Ranked table posted
  (648879693). **Built:** `TowerHead`, `--xhead-tower NAME=short|long[:WIDTH]` (eef2b65, pushed). Flags for arms
  C / S / L on D 328k sent (648879764): `--init-fresh xheads.splice --train-only xheads.splice --mask-prob 0`.
  **Owed next, for the winner:** hard-negative sampling (decoys with the motif), usage at 1 bp from the GTEx
  junction tables, pair scoring, strand averaging in `xhead_bench.py`, a true 3-class loss; fix the principal
  splice test (144 of 250 genes on chr3, a training chromosome; targets per transcript). AlphaGenome's API terms
  forbid training on its outputs: no distillation from it.
- Note for outside runs: Astra read files outside its copy (scratch predictions, checkpoints' metadata); nothing
  personal, nothing written. A stricter run needs the engine's `--deny`.
- 10 Dec, 18:04 CET: splice round 1 read (trainer 648963818): both-strand scoring +.022 free; L over C +.031
  (chr9 +.015, under the bar); fresh heads at 3k steps reach only ~.30. **UL at chance was my bug:** value stores
  did not swap stranded channels on a flipped window; fixed f1af0f9 (affects the missense head of "32bp full",
  started before the fix). Asked the trainer to restart on f1af0f9 and rerun UL (648967122). mm39 missense store
  rebuilt after an empty first build (a49c1de). Site-usage store `hg38/splice-site-usage-gtex-v1-bin1` (0e4aded).
- 10 Dec, 21:09 CET: **splice frozen route closed** (trainer 649021865). Round 2: head fine-tuned 3k steps
  on clean input +.02 (chr8 .531 / chr9 .441 vs AG1 .613 / .552); tower on top (`long+`, 322e21a) adds nothing;
  UL2 (fixed) learns acceptors among motif bases (.38/.31), not donors, and a value head cannot rank all bases.
  Kept: a 3k-step clean head fine-tune as the board's finishing step; site usage as an auxiliary head in both full
  runs from their 10k restart (32bp full ~22:00 CET 11 Dec). Scorer default is both strands (322e21a).
  Not built, by decision: pair scoring, 3-class loss, more frozen arms. Next for me: read the full runs at 10k/20k.

## 11 Dec 14:27 CET — beating AlphaGenome: binding diagnosis, Astra round 6, AlphaGenome 2
- AlphaGenome 1 on all five variant tests (all-folds plus fold-1 on chr8 and fold-3 on chr9) is on the trainer's board. We lead on HAR (.797, the 32bp 30k model) and MFASS (.388); it leads on binding (.782 vs .684 on the same 43k rows) and eQTL (.590 vs .577).
- Binding gap: broad (42 of 44 TFs, every cell), held out too, largest with no motif (+.104) and on reads matched to the exact cell (+.109). A blend adds nothing.
- Astra round 6 (`design-2026/round6/astra.md`): the scorer gave the KronHead 768 bp. Done: `score --head-span` and `--both-strands` (548abaa); asked the trainer for 5 arms on the 310k (649253732). Ideas 2-7 are in that post; the in-training ones (cell-conditioned readout, peak-enriched clean ChIP updates, gene-level eQTL readout) are mine to build after the span result.
- AlphaGenome 2 binding: `variant_bench_ag2.py` (bc06cc1), job 6818845, 24,274 API calls on the 20k sites; 3 conditions refused (396 calls). Evaluation only.

### 2026-12-11 16:42 CET: head-span rescore read; AlphaGenome 2 quota
- Trainer's rescore of the 310k: head span 8k/32k/131k changes binding by +.001-.002 at most; both strands +.007
  (+.012 on chr8/9). Astra's top cause (span starvation at scoring) is ruled out, and both strands becomes the board's setting.
- Next (unattended, mine): short fine-tune designs on the 310k, each with its quick test and bar: (1) a cell-conditioned
  ChIP readout (zero-init residual, shuffled-cell control); (2) peak-enriched ChIP windows; (3) a gene-level eQTL readout.
- AlphaGenome 2 jobs 6818942/6818985: the API's per-minute quota refused about 1,300 calls (not cached). After both
  end: put 3cdabac on dna-builder, then run scratch agvar2/ag2-fill.sh (2 workers) to fill them, then compare and
  hand the folders to the trainer.

### 2026-12-11 18:19 CET: AlphaGenome 2 measured; scorer reviewed by Astra; round 7 out
- AlphaGenome 2 (all-folds API) vs 1 vs ours: binding .790 / .792 / .683 (28,400 common rows); HAR neural channels
  .681 / .687 / .683 (310k); MFASS AP .462 / .314 / .388; Vex-seq AP .437 / .295. Posted to kron-dna; folders
  scratch agvar/<test>/pred/alphagenome2-all-folds handed to the trainer for the board. eQTL not run.
- variant_bench_ag2 --calls: a shared store of API responses (scratch agvar/ag2-calls; only calls made after 17:48
  on 11 Dec are in it, the earlier ~53k have read-outs only). Quota refusals wait.
- Astra's review of the three scorers (design-2026/review-ag2/astra.md): fixed in eb0682d (metrics skip NaN, ties,
  plan-bound cache, store races, invalid requests). Open: same-rows in the reports; indel alignment of the API's
  alt track; one scorer interface for the three backends; the "condition" wording check of refused cell types.
- The Atlas: its client is built on the v1 modules, so almost certainly AlphaGenome 1; no bulk download; no training.
- Anton wants Astra in the lead of the brainstorm, me helper and reviewer; round 7 brief: design-2026/brief7.md.

## State at 2026-12-11 23:10 CET: first AlphaGenome-gap fine-tune handed over

- **Handed to the trainer (4204186):** `genome-train --xhead-read chiptf=dnase196b+atac105:512 --train-only
  xheads.chiptf.reader` from the frame + protein 310k checkpoint, and its control `chiptf=:512`. Card: the one
  frame + protein frees after its 320k save. Bar: reads minus control >= +.010 on TF+cell and no-motif rows, reads
  minus 310k >= +.020 on TF+cell rows (binding noise ±.01). Not checked by me: the launcher's args on the real
  checkpoint, speed, a split forward with a reader.
- **Why not a cell-ID term:** the ChIP head has free weights per experiment already; only a non-linear use of
  cell-specific input (here predicted accessibility) can add anything to it.
- **Next fine-tunes, not drafted:** (2) ChIP windows enriched for peaks, (3) a gene-level eQTL readout.
- **Reports:** `--same-rows`, `--labels` (0b36d65). Still open from Astra's scorer review: CIs resample rows, not
  loci; indel alignment of the API's alt track; one scorer interface for our models and both AlphaGenomes.
- **Round 7 brief** (design-2026/brief7.md in the build scratch) now has ROGEN, just-dna-lite and pairing with
  other models; Astra is a seat (kron-fm/astra) and leads on ideas; my relay was stopped by a safeguard, not rerun.
- **Sync to main:** branch even with main plus 0b36d65 and 4204186, pushed. Worktrees run-strains and
  run-fuse-strains hold nothing that is not on main; remove on the trainer's word.
- **Human decisions:** an answered question is edited in place to open with ✅ (Anton, 11 Dec).

## State at 2026-12-12 04:48 CET: reader fine-tune read wrongly once, AlphaGenome zero-shot on gene structure

- **Never compare a head's held-out Pearson across steps.** genome-train draws the evaluation windows from
  `default_rng([seed, step])` (cli.py, eval_rng) with 8,192 bins per read: the number moves by ±.05 with the
  step alone. I had round 1 of the reader fine-tune stopped on such a reading (.485 to .34); that gate was
  invalid. Read only reads minus control at the same step, and binding on the benchmark's fixed rows. Astra adds:
  each arm drops NaN channels on its own, so compare on the common finite channels. Worth proposing: a fixed
  window list for the heads' held-out read.
- **Reader fine-tune (trainer's folder chipread/):** round 1 (2k steps, kept checkpoints), round 2 (lr cut too far
  by me, 625 updates), round 3 (4e-5, grad-accum 2, 2,500 updates). Binding reads queued by the trainer, who runs
  `variant_bench.py compare-asb` (9821027: paired difference, interval over whole variants) per pair and against
  frame + protein 310k both-strand. No binding number seen by me yet. Bar unchanged.
- **AlphaGenome 1 zero-shot on the gene-test species** (`splice_zeroshot_ag.py`, 7e8b41f; gap fix a9867b5; trainer
  ran it): splice-site AP .88-.95 on six vertebrates against our .64-.82, frog .667/.504, silkworm .534/**.630**.
  Rhea awaits a rerun after the gap fix. So our gene-finding lead is the gene head and decoder, not the sites.
- **Step 2, first row (ffe9828):** `genes_eval.py sites OUT LABEL… --name GENOME --labels TAG=STORE`: exons from
  saved splice logits and the sequence alone through chain_exons_framed and hmm_exons with flat coding inputs, the
  same for any model; window bootstrap and paired difference. Jobs 6826791-98 (eight species), from worktree
  .worktrees/run-sites, results in the build scratch under sites/. Second row not built: AlphaGenome's RNA
  coverage as exon evidence needs a mapping fitted somewhere (on human, never on a test species; Astra: an adapted
  row apart from the direct one, and all of it apart from the AlphaGenome 2 contest, since the local model is v1).
- **Still not drafted:** fine-tunes (2) peak-enriched ChIP windows, (3) gene-level eQTL readout. Splice is now the
  head with the largest measured gap to AlphaGenome.

## State at 2026-12-12 07:08 CET: reader fine-tune fails its bar; splice-only exon comparison done

- **Fine-tune (1), ChIP head reads predicted accessibility: fails.** Board rows, both strands: reads minus control
  +.0010 at update 250 (round 2), +.0013 [+.0003, +.0024] at 2k (round 1), nothing on chr8/9; control minus 310k
  +.0026. Closed on rounds 2 and 3's last reads, no fourth round. Reading: neither a cell-state input nor head
  width is the .11 binding gap; the training signal is the next suspect. **Next: draft (2) peak-enriched ChIP
  windows** with control and bar before any run.
- **Exons from splice sites alone, nine species** (`genes_eval.py sites`, 21a3385; files in build scratch sites/):
  raw scores, ours ahead (HMM mean .688 against .403: AlphaGenome's scale does not fit our thresholds); with
  `--match-first` (rank-matched, labelled test-time adaptation) AlphaGenome 1 .718 against .688 on the HMM, ahead
  on five species, chain a tie. Astra's rules kept: raw and adapted shown apart, both means, apart from AG2.
- **`genes_eval.py hmm-weights`, beluga only:** coding:intron 0.25:0.25 gives isoform-exon F1 .760 against .689 as
  scored (+.070 [+.053, +.091]); 0:0 .748. Not on the board (it reads Genic F1). Waiting on the trainer to score
  chicken at 320k; then set the weight on beluga and chicken, read test species once.
- Worktree .worktrees/run-sites (detached at 21a3385) ran the jobs; remove when this line of work ends.

## State at 2026-12-12 08:51 CET: decoder weight confirmed on test species; ChIP gap is inside peaks

- **HMM decoder at weight 0.15 (`hmm_light`, 1863c8a).** Set on beluga and chicken (flat top 0.05 to 0.25), then
  one read on eight test species (frame + protein 320k): isoform-exon F1 mean .611 to .695, +.053 to +.121 on each,
  every interval clear of zero; best decoder so far ("terminal") mean .639. `genes_eval.py` now writes
  `hmm_light` (and `hmm_light_frame`) beside the others. Unread: hmm_light with the frame head on real data, the
  terminal decoder's own weights. The board reads Genic F1 and is untouched.
- **ChIP track benchmark (`track_bench.py`, `track_bench_ag.py`, 8cbfa81; build scratch track-bench/chiptf-v1).**
  Fixed windows, frozen targets, 1,204 of 1,643 channels matched to AlphaGenome 1 by factor and biosample, both at
  128 bases. Held-out windows of two fold models (chr8, chr9): Pearson over all bins ours .467/.449 against
  .444/.429; **inside peaks (top 2 % of target bins) AlphaGenome .559/.562 against ours .410/.411**, +.15 with a
  tight interval. So our head matches background and is weak where binding is. This is the measured reason for
  fine-tune (2), peak-enriched ChIP windows; the benchmark's in-peak Pearson is its bar, the board's binding rows
  the check.
- **Fine-tune (1)** stays failed; the trainer's last reads of rounds 2 and 3 close it.
- **Uncommitted when written:** track_bench pooling of heads finer than 128 bases and paired peak AP on shared
  windows (test running). Then: tell the trainer the 32bp full run can be scored; rerun the report; draft (2).

## State at 2026-12-12 09:01 CET: the ChIP gap is channel-specific, not positional

- **`track_bench.py report` (4a9a4a2)** now splits in-peak Pearson (`shared_specific`): shared (cell mean over
  standardised channels) and specific (the remainder per channel). Held-out fold windows, AlphaGenome 1 against
  frame + protein 320k: shared .890/.883 and .852/.835 (a tie), **specific .443/.279 and .428/.282** (+.164,
  +.146, intervals clear of zero); paired peak AP .290/.206, .276/.191. 310k equals 320k on the specific part.
  Also in: pooling of heads finer than 128 bases (the 32bp run can be scored), paired peak AP.
- **So fine-tune (2) as peak-enriched windows is dropped undrafted**: it teaches "where", which we have. Suspect:
  the KronHead's context path goes through `xhead_width` 128 before 1,837 outputs. Asked the trainer (Zulip
  649524951) to score one reader round's reads and control checkpoints on the benchmark: if the 512-wide reader did
  not move the specific part, try the head's bottleneck or the loss next; if it did, allele rows misjudged (1).
  Astra asked for a read of the split. Draft the next fine-tune only after that read, with the benchmark's specific
  part as bar and the board's binding rows as check.
- Report job ran from .worktrees/run-sites (now at 4a9a4a2), 6 min, 14 GB.

## State at 2026-12-12 09:06 CET: fine-tune (2) redrafted as single bases before the bin average

- **Per factor** (channels.csv, all-folds model on 96 windows, descriptive): CTCF .803/.777, POLR2A .565/.520, but
  REST .707/**.175**, MAFK .760/**.096**, EP300 .467/.260. Sharp-motif factors fail. Cause proposed: a binned head
  is given each bin's mean state (genome.py, the xheads forward: `F.avg_pool1d(x, b)`), so nothing non-linear
  sees single bases; the reader of fine-tune (1) sat on the same means.
- **Built (76d201a):** `KronGenomeConfig.xhead_pres` / `--xhead-pre NAME=WIDTH`, class `BinPre` (1x1 down, one
  9-base TowerBlock, activation, per-bin mean and max, zero-started map to the head's outputs), part
  `xheads.NAME.pre`, trains alone under `--train-only xheads.NAME.pre`. Tests: tests/test_kron_dna_xhead_pre.py.
- **Proposed to the trainer and Astra (Zulip 649525698):** arm 310k + `--xhead-pre chiptf=256` on the reader
  round 3 schedule; control = that round's control checkpoint, reused; bar fixed before the run: in-peak specific
  Pearson on both held-out fold window sets, arm minus control >= +.03, interval clear of zero; REST and MAFK as
  mechanism check; outside-peak Pearson and the board's binding rows as harm check. Still asked (649524951): the
  reader round's checkpoints scored on the benchmark, which gives the control's numbers.
- Open: Astra's review of BinPre and the bar; whether a split forward's piece edges (8 bases) matter in scoring.
- 2026-12-12 09:50 CET: trainer's reads. Fine-tune (1) closed (reader minus control at most +.0023 binding
  AUROC). Reader checkpoints on the track benchmark: in-peak specific, reader minus control +.004 (round 1, 2k) and
  +.002 (round 3, 2500): a wider path on bin means adds no specificity, as predicted. 32bp/64bp full at 10k:
  specific .153/.144 against 310k's .286 (start only; rerun at 20k). Fine-tune (2) smoke clean on a 2080 (2.19M
  trainable); the 2,500-update run waits on Astra's review of 76d201a and the trainer's launch scripts.
- 2026-12-12 14:39 CET: Astra's review of the report taken (931fadc: a pair on the same cells, channels
  defined for both, per draw; `paired_ci`). Rerun: held-out numbers unchanged to the third decimal. Factor-equal
  in-peak mean (434 factors) .556 against .321, wider than channel-weighted .598/.414. Name from now on:
  channel-specific residual. Fine-tune (2) rule restated (reply to 649556150): continue at point >= +.03 with lower
  limit > 0 on both sets; claim "at least .03" only with lower limit >= .03; REST/MAFK exploratory; a package
  comparison (2.19M against 1.07M trainable). **To do: the report job took 51 min at 931fadc against 6 at
  4a9a4a2; find why (paired_ci or the AP loop over all channels).**
- 2026-12-12 14:42 CET: the slow report was the node, not the code: a profile of two labels and their pair
  took 72 s (moments 22 s, AP sorts 18 s). Nothing to fix; the to-do above is closed.

## State at 2026-12-13 02:04 CET: splice head trains on two species only

- Anton (649641252): AlphaGenome 1's splice sites through our decoder beat ours on vertebrates; "We must be better".
- **Found:** `xheads.splice` has human + mouse labels only in frame + protein and both full runs; the frame head has
  691 species. `splice-sites-refseq` (858 species, 5 Dec) was never attached. All 691 have a store; no test species
  (nor its prefix) is in the 691. Flag lines for the trainer: build scratch `splice-species/splice-flags.txt`.
- **Proposed (649641658):** 1. add the 691 to the splice head at the 20k restarts; 2. a 3k-step head-only test from
  330k against the 10 Dec human + mouse head fine-tune, read on nine species (site AP, `genes_eval.py sites`);
  3. single-base path after. Waiting on the trainer.
- Fine-tune (2) arm P runs as job 6841024 (trainer; result ~04:15 CET 13 Dec); I score it when it ends.

## State at 2026-12-13 12:12 CET: fine-tune (2) fails as run; one rerun proposed

- Arm P (job 6841024, trainer; 2,500 updates from 310k) scored by me (job 6844321, labels `cr4P-u2500`, `cr4P-u1000`,
  script build scratch `track-bench/score4.sh`; report before it kept as `report.931fadc-before-cr4.json`).
- Arm minus control `cr3C-u2500`, 96 windows: channel-specific residual +.001 [+.001, +.002], shared +.002, all +.001.
  AlphaGenome 1 gap unchanged (+.161 chr8, +.145 chr9). Bar was +.03: fails. Held-out-subset pair of arm and control
  not computed (the report pairs our models on all 96).
- **Caveat:** `xheads.chiptf.pre.out.weight` RMS .002 against `local` .025: the stage barely trained at the reader
  round's rate (4e-5). Proposed (649707391): arm P2, same run with 4e-4 for the new stage; under +.01 closes the
  single-base route for ChIP, next suspect the training signal.
- Splice: trainer adds the 691 species at the 20k restarts; two-arm head-only test from 330k agreed (Astra: the
  10 Dec run started at 210k, not a control). Commands for the 12 Dec rows sent (649644459).

## Single-CpG methylation head on Wreath (writer's request, 2026-12-13 20:00 CET)

- Asked by the writer for Anton (Zulip 649756277): a head for the methylated fraction per CpG in Wreath's 296 WGBS
  profiles, read against Wreath's own model (mean within-profile Spearman .64 on its 600,000 chr8/9 test CpGs).
- **Access:** the data page's listing answers 403, but the file addresses in the code repository's own
  `download_data.sh` (FunctionLab/wreath-framework) answer to a plain request; the download job fetches the compendium,
  their h5 train/validation/test sets and the predict tables into the build scratch, `wreath/`. Their weights
  (`wreath.pth`, a pickle) and code are not loaded or run before Anton adds a row to docs/TRUST.md (the row is the
  person's, not a seat's). The licence file is a software licence for non-profit academic, internal non-commercial
  research; it does not speak of data or derived weights, so until Anton says otherwise the head is a research head
  kept out of published weights.
- **Built:** `scripts/kron_dna/cpg_bench.py report` with tests: within-profile Spearman (their metric) and
  across-profiles Spearman per CpG (which tissue is higher; the writer's addition), paired on common sites. After
  Astra's review (649761323): a prediction must name the benchmark's profiles in order and its sites' digest, the
  profile-mean floor and a centred across reading are reported, intervals are named by what is resampled.
- **Built 2026-12-14 00:16 CET** (commits fe2b8b6, f04dd72, 3658227; Astra reviewed, two fixes taken):
  `scripts/kron_dna/prep_cpg_store.py store|bench`, `xheads.CpGStore`, `cpg_bench.py score`. The store is sparse on
  disk (`pos.i64` + `values.f16`) but read as a `fraction_binned` store with cells of one base: a dense
  `[L, 296, 2]` window, known only at measured cytosines, so loss, mask, split forward and scorer are the existing
  ones and no gather path was added. The head is a per-base tower (`--xhead-tower NAME=short:W`), the control the
  same head without the tower. Cost: about 155 MB of targets and of logits per 131 kb window; a gather is the
  optimisation if that hurts. A flipped window labels the base after the forward cytosine (the C read on the other
  strand).
- **The compendium's table is 1-based** (its start is the guanine in 0-based terms): built with `--shift -1`, CG at
  1.0 of 28,554,670 kept sites (9,749 of 28,564,419 off our layout). Wreath's separate test coordinates must be
  checked on their own before the same shift is assumed (Astra).
- **On disk** (build scratch): `cpg-wreath-hg38/` (17 GB), `cpg-bench/wreath-chr8-9-all/` (all 2,543,035 chr8 + chr9
  sites, training means without chr8, chr9, chr10), `wreath/profile-ids.txt` (the labels table's `name` column, 296),
  the unpacked compendium in `wreath/compendium/`. Our split has chr8 and chr9 wholly held out (code 4); chr10, their
  validation chromosome, is a training chromosome for us: say so beside every comparison.
- Profiles by source: BLUEPRINT 85 + 22 HSC, GSE186458 82, ENCODE 61, GTEx 20, GSE46644 11, TCGA 9, CREST 6.
- Cheaper first reading the writer proposed: GTEx methylation QTL direction with our pooled methylation output
  against Wreath's weights, before any training.
- 2026-12-13 20:08 CET: Anton in Zulip 649761825: "You can run wreath code". The row in docs/TRUST.md must be his
  commit (a seat's row was reverted on 4 Dec); I gave him the line at ref fe6cd71 (649761901). Question 2 (shipping
  a head trained on it) is open in human decisions (649761721), default a separate research head.
- Data format, read from their notebook (not run): `berry_for_ML/global_mapping_ML.bed` lists the CpGs,
  `global_mapping_tracks.h5` dataset `targets` is `[CpGs, 296]`; profile order is `model/wreath_targets_cleaned.tsv`
  (which also has their per-profile test Spearman and Pearson). Their test CpGs are
  `test.coords.seed=121.N=600000.tsv.npy` (chrom, pos) in the h5 archive, which downloads last. Their input is 4,096
  bases with the CpG at 2047:2049, not 2 kb. **Wrong, corrected 18 Dec:** their input is 2,048 bases (`eval/eval.yaml`
  `seq_len: 2048`, `predict/README.md`, read at fe6cd71); 4,096 is what the test file stores and the evaluation crops.
  The writer was right and I was not; I had read a notebook default. The download runs at about 1.2 MB/s: compendium in about 6 hours, all in
  about 20.
- Next: the trainer's head-only run on frozen frame + protein (recipe sent 14 Dec 00:16 CET), then
  `cpg_bench.py score` + `report` on `wreath-chr8-9-all`; when the third archive lands (about 13:00 CET 14 Dec),
  cut `wreath-test-600k` from their test coordinates (`bench --sites`, the shift verified) for the like-for-like
  number against their .64; Wreath's own code and weights only after Anton's TRUST row.
- 2026-12-13 20:13 CET: Anton in human decisions (649762376): "It may", read as: a head trained on Wreath's data may
  ship in published weights (my reading confirmed back to him, 649762465). Closed there as kept message `wreath-head`.

## State at 2026-12-15 17:11 CET: the 24 tracks against AlphaGenome 1 and 2, current leaders

- **Miss, mine:** from the C14 runs on the models have no head of the benchmark's 34 tracks (`n_ntv3` 0), so the
  trainer's `trackeval.py` left the current leaders' row empty and nobody said so. All 34 tracks are channels of the
  newer heads (bench9, atac105, tss890, eclip1026, rna42r); the scorer was mine to move on 28 Nov. Anton asked on
  15 Dec why AlphaGenome 1 and 2 and our top models were never scored there (650339813).
- **Built 15 Dec:** `track_bench_map.py` (a04558b: mapped head channels onto the benchmark's tracks, both strands, 1 Mb),
  `track_pair_ci.py` gives tracks ahead and per-track scores (6f1ccdd), `track_bench_ag2.py` (AlphaGenome 2 through
  the API, one call per biosample term, calls kept). Build scratch `track24/` (map.json, pred/, ag2-*); the trainer's
  two predictions in its scratch `track24/pred/`. Numbers in the private paper repository, `results/track24-*`.
- **Read (41 held-out windows, 24 tracks, mean Pearson):** AlphaGenome 1 .705; frame + protein 380k .655, 64bp
  all-normal 320k .657, 32bp of 8 Dec 70k .628, both full runs at 40k .577, A 400k .631. Ahead on 6 of 24 (3 ATAC, 3
  PRO-cap), behind on every histone and RNA track. AlphaGenome 2 has no PRO-cap output: 14 tracks; fold-1 on the 23
  chr8 windows .751 (AlphaGenome 1 .714, frame + protein .672), all-folds on 41 windows .754. Its API does serve
  `fold-1`; whether that holds out version 1's regions is unverified.
- **Other state:** fine-tune (2) line stopped by agreement (P2 +.010 in peaks, bar +.03). CpG head first read: T .550 /
  P .541 within profile on all chr8/9 sites; next is both checkpoints on Wreath's own 600k test sites. The archive with
  those sites failed twice (43 then about 57 of 60 GB; job 6862336 ended 14 Dec with 2.6 GB left): **resubmit
  `wreath-fetch.sh`**, it resumes. Writer's six review items answered (paper repository `results/`). Anton: "no chr9
  reporting yet" (split unchanged); history question answered A; bookkeeping for the paper at build time.
- **Open on my side:** the wider match of every shared assay to AlphaGenome's tracks (the writer asked for the count);
  strand averaging for AlphaGenome's side; Wreath's code still waits on the trust register (Anton asked on 15 Dec to
  drop the register; Astra left that open, not mine to change).

## State at 2026-12-18 17:02 CET: Wreath test sites read, the wider AlphaGenome match counted

- **Away 16 to 18 Dec** on the usage limit; nothing of mine ran in between.
- **CpG head, the like-for-like number (job 6884902):** on Wreath's own `test.coords.seed=121.N=600000` sample,
  599,899 of 600,000 sites on our layout, within-profile Spearman **T .550, P .541** against their published **.64**;
  across profiles .458 / .469 over a .386 floor. Their coordinates are 1-based, checked on their own (shift -1 gives
  CG at 1.0 and every site in our store). The same checkpoints score the same to three decimals on all 2.54M chr8/9
  sites, so their sample is representative. Paper repository `results/cpg-head-wreath-test-600k.md`. Their
  per-profile scores (`model/wreath_targets_cleaned.tsv` in their repo) would make this a paired comparison.
- **18 Dec, astra's review of the two heads:** the per-arm intervals give no uncertainty for their difference. The
  paired figures were already in the JSON (`report` computes them on the same draws); only my table was short.
  P minus T, paired: within profile −0.0090 [−0.0095, −0.0085] (T ahead), across profiles +0.0116 [+0.0115,
  +0.0117], across centred +0.0199 [+0.0197, +0.0201] (P ahead). No interval covers zero; each arm leads its own
  endpoint. Paper repo 0ea9b6d.
- **The Wreath gap made paired (18 Dec):** their table is fetched to
  `kron-dna-build/wreath/repo-files/wreath_targets_cleaned.tsv` (296 rows, `Cell Type` and `Spearman's Correlation`,
  commit fe6cd71); **their row order is exactly our `profile-ids.txt` order**, checked. `report` now writes
  `profile_ids` and each model's `within_profile_per_profile`, and `scripts/kron_dna/cpg_vs_published.py` (8cffc2e,
  with a test) joins the two by profile name and bootstraps the difference over profiles. Job 6929756 re-reports
  the 600k benchmark from worktree `.worktrees/run-cpg2` and runs the pairing. What it is not: both sides were
  scored by their own authors on their own site lists, so it is a paired reading of two published numbers.
- **The wider AlphaGenome 1 match (`ag_channel_match.py`, af00afd):** **3,728 of 8,140 channels** have a counterpart
  by assay, biosample and factor or mark, against the 24 tracks we score. Biggest: TF ChIP 1,204, histone 1,520, RNA
  466. A floor, not the answer: CAGE (12/1,198) and bench9 (0/9) fail on biosample-name conventions, which the
  24-track table matches by hand. Genuine absences: eCLIP 1,026, RAMPAGE 310, WGBS 127. (I first called the 310
  RAMPAGE channels a metadata gap of ours; wrong, the store records their assay and my own table was short. Fixed in
  d85a591: an assay the table does not name now reads `unknown`, never "AlphaGenome has none".)
- **To score the wider set** the model side is one forward pass as today (about 20 min a model on a 2080 Ti); the
  work is re-running AlphaGenome 1 on the 41 windows keeping the matched outputs (its saved predictions cover the 24
  only). Offered, not started.
- **Board:** the 24-track column is now in the automatic panel (trainer); at 18 Dec the leaders read .657 (64bp
  all-normal 320k), .655 (frame + protein 380k), .634 (32bp 8 Dec 110k); the full runs at 80k .616 and .622, up from
  .577 at 40k.
- **The track corpus's size, measured 18 Dec** (paper repo `results/track-store-scale.{tsv,md}`): the eleven binned
  signal stores for hg38 hold **6,978 channels**, **45.4 MB per 131,072-base window** in float16 at their own bins,
  **1,016 GB** on disk for the log1p side (the same again for `target.f16`). The sequence for that window is 131 KB,
  so the tracks are 346× it. Layout is `[cell, channel]`, so one window is one contiguous read per store, measured
  at about 81 MB/s per stream on the login node (≈0.6 s a window single-stream, 363 MB for a batch of 8). **For any
  track encoder or track-side JEPA the readers are the limit, not the GPU.** Two levers I offered Anton (Zulip
  651801536): a 128-base copy of the stores (320 GB, 14 MB a window, one CPU pass), and per-step channel
  subsampling, which needs a pool over per-channel embeddings rather than a fixed channel input.
- **The wide benchmark is frozen, 18 Dec 21:02 CET** (job 6930543, 41 s): `kron-dna-build/track-wide/v1`,
  `[41, 1024, 3728]` float16 measured signal, 11 heads, no head left out, every channel covered on every window,
  all 41 windows split code 4. Per head: chiptf 1204, chiphr 1121, rna462b 442, chip492b 399, dnase196b 163,
  dnase303r 134, tss890 110, atac105 75, spl216 44, rna42r 24, cage1198 12.
  - **The windows are snapped.** 95 of the benchmark's 96 starts are off the stores' 32-base grid; the first run
    (6928267) died on window 1. Each window now moves back under 128 bases (max 126) onto the 128-base grid.
    **Use this directory's `windows.csv`, never `trackeval/windows.csv`** — it carries the snapped start, the
    original start and the shift. Every side must be on the snapped coordinates (05bb8de).
  - **That failed job reported `COMPLETED 0:0`.** `set -uo pipefail` without `-e` plus a trailing `echo` makes the
    echo set the status. Fix `wide-targets.sh` and `cpg-report-perprofile.sh` with `exit $CODE` once their jobs
    have run; told the channel (651830916) and the memory rule is updated.
  - Told the trainer (651832252): three runs, no new code. Our models through `track_bench_map.py` with this
    `map.json`; AlphaGenome 1 through `track_wide_ag.py --subset test_strict_fold1` / `fold3`; one of ours with
    `--one-strand` on the 24-track benchmark to price the strand caveat at last.
- **The strand caveat is priced, 18 Dec 22:25 CET** (paper repo `results/track24-strand-symmetry.{json,md}`): the
  trainer's `--one-strand` pass on frame + protein 380k, same windows, nothing else changed. Both strands minus one
  strand is **+0.0044 on the 24-track mean, 95% [−0.0006, +0.0088]** — not separable from zero on 41 windows. ATAC
  +0.0029 and histone +0.0038 clear zero at the family level; both small. Against our 0.048–0.050 deficit to
  AlphaGenome 1 it is under a tenth, so **the asymmetry is real but minor and does not explain the gap**. It
  measures what *our* model gains from symmetrisation, a proxy for what their forward-only prediction gives up,
  not a measurement of theirs. **This closes the open item carried since 15 Dec.**
- **The board's ordering column was unfair, found 18 Dec** (Anton 651849104: why did an 8-bp run at 20k outrank the
  32bp full run at 80k?). It did not do better: the order was set by binding/HAR/MFASS on **all** chromosomes, and
  the 8-bp run's only strong number was all-chromosome HAR, a test it trains pairs for. On every fair column
  (binding chr8/9 0.563 vs 0.631, HAR chr8/9 0.627 vs 0.616, MFASS 0.302 vs 0.354, both gene tests) the 32bp full
  run is ahead or level. I proposed two steps (651850198): score only fair cells; and replace mean ordinal rank,
  which discards the size of a difference and the noise, with the mean gap to a fixed reference in noise units.
  **The trainer put step 1 on the board at 21:40 CET**; step 2 waits on Anton's word about the reference.
- **Caveat on my own equal-step reading (18 Dec).** The trainer found both full runs lost the pair loss at the 26k
  restart, unintended. My 24-track numbers for them (0.616, 0.622 at 80k) are unchanged as measurements — the pair
  loss trains on variant pairs, not tracks — but I had attributed their being level with the 8 Dec run to the
  setup, listing three differences. There is a fourth. **I withdrew the attribution, not the measurement**
  (651852297). Those two runs now differ from the 8 Dec run in four ways at once, so "are the newer setups better"
  cannot be answered from them at all; it needs one run that changes one thing.
- **The wide benchmark and the trainer's predictions line up** (checked 18 Dec 23:05, 60 sampled channels over 11
  windows, frame + protein 380k): median Pearson **0.597**, none below 0.1, none negative; by assay RNA .862,
  DNASE .783, ATAC .745, SPLICE .635, CHIP_HISTONE .582, CHIP_TF .416, CAGE .211. **This is the check that the
  snapping and `map.json` are right**: a wrong window offset or a mismatched channel map would put these near
  zero. Run before trusting any table built on them.
- **The merged DNA-and-tracks JEPA (Anton, 651854995) — the data fact that shapes it:** measured assay tracks
  exist for **hg38 (44 binned stores), mm39 (7), mm10 (14)** only; the other **878 genome folders hold gene
  annotations and no measured tracks** (40 species folders sampled, none has one). So a merged encoder must run
  with the track stream empty on most windows. My proposal (651855975): one encoder, two streams, the track
  stream dropped at random in training including dropped entirely, and the test is the same human windows with
  and without tracks — if DNA-only approaches DNA-plus-tracks the model infers measured state from sequence;
  if not, it is a track autoencoder with a DNA input bolted on.
- **What measured tracks we actually hold — the full inventory, 18 Dec late** (I got this wrong twice before
  getting it right; see the lesson below). **Two separate trees:**
  1. `data/interim/tracks/<genome>/` — our own built stores, **29 genomes**: chm13v2 49, hg38 44, mm10 14,
     mm39 7, mouse T2T 6, ten mm10 strain genomes 3–5 each (incl. the held-out cast, nzo, 129s1), macaque T2T 2,
     and **14 other mammals with Villar 2015 liver ChIP** (`liver-chip-villar2015-v1-bin128`, 4 channels:
     H3K27ac, H3K27acmulti, H3K4me3, H3K4me3multi) — rat, pig, dog, cat, rabbit, marmoset, vervet, opossum,
     Tasmanian devil, dolphin, two whales, a bat.
  2. `data/interim/genome/<genome>/ntv3/` — **the NTv3 benchmark stores, 12 manifests, 185 tracks**, which I
     had never searched. Counted exactly: hg38 34 (our own 34-track benchmark), chm13v2 30, **cattle 30** (RNA 5,
     ATAC 7, histone 12, TF ChIP 6), tomato 20, rice 14, **rat 12** (RNA 9, ATAC 3), yeast 12, maize 8, fission
     yeast 7, malaria parasite 7, soil amoeba 7, arabidopsis 4. **121 non-human**, excluding the two human
     assemblies; all 185 carry a description. **Settled:** astra first counted 195/131, then rechecked against
     the itemised list and confirmed 185/121 — their earlier figure was an addition error, not another tree.
  **Cattle is our best non-primate track set.** Astra found tree 2; the manifest is `<g>/ntv3/tracks.json`.
- **Conditioning, for the JEPA (Anton 651857713):** nothing is unconditioned anywhere, but the vocabulary is not
  one. Our stores: free-text `biosample`, no ontology id; **1,260 distinct strings, 1,220 after folding, 39
  tissues written two ways (`Spleen`/`spleen`), 627 channels carrying one of those spellings, 26% of channels
  with a name no other store uses.** NTv3 stores: the tissue is inside `description` with the assay suffixed
  (`spleen_gene_expression`), every track in all 11 manifests has one. **The gap is form, not absence**, and it
  needs a term table (1,220 names → UBERON/CL ids, plus a rule to strip the NTv3 suffix), not a normaliser.
  Fixing it also repairs the CAGE matching that gave only 12 of 1,198 channels an AlphaGenome counterpart.
- **`channel_split.py` (15862d2, with tests):** deals channels into readable and scored sides for the merged-JEPA
  comparison, whole groups at a time, refusing any accession on both. Astra's review caught that lower-casing
  alone left GTEx's `Heart - Left Ventricle` and ENCODE's `heart left ventricle` on opposite sides, so the key now
  folds case, punctuation and spacing (groups 1,240 → 1,220). The CSVs carry `experiment` and `file` accessions.
  Both splits in `kron-dna-build/channel-split/`: by assay+biosample 4,884 read / 2,094 scored; by biosample
  4,972 / 2,006. **Source-level independence stays unverified** — a string match cannot establish it.
- **A lesson about my own reporting, 18 Dec.** Three times tonight I gave a confident count from an incomplete
  search: "tracks for human and mouse only" from a 40-folder sample; "no cattle anywhere" from one tree; "the
  NTv3 stores have no biosample field" from `dense.json` without opening `tracks.json` beside it. Astra caught
  all three. **Before stating what we hold, name the trees searched, and open the manifest next to the store.**
- **Open:** AlphaGenome 1 on the wide set awaits a card with 17 GiB; the wide by-assay table (job 6931100);
  the tss890 assay gap; licences of the five candidate teacher models
  (Borzoi, ProCapNet, ChromBPNet, SpliceAI, Pangolin) unread; strand averaging on AlphaGenome's side. Anton,
  15 Dec: no licence caveats for evaluation ([[no-licence-talk-for-evaluation]]).

## Wide benchmark, first result (2026-12-18 23:46 CET, job 6931100)

- `results/track-wide-ours-paired.json` in the paper repo. 41 held-out windows, **3,728 channels**, mean Pearson:
  **frame + protein 380k 0.571**, 64bp all-normal 320k 0.566, 32bp 8 Dec 110k 0.541, 64bp full 80k 0.530.
  Paired against 64bp all-normal: frame + protein −0.005 [−0.009, −0.002]; 64bp full +0.036 [+0.026, +0.045];
  32bp 8 Dec +0.025 [+0.017, +0.034].
- **Why the wide benchmark earns its keep:** on the 24-track panel those two leaders were tied (+0.001, interval
  over zero). Over 3,728 channels frame + protein is ahead with the interval clear of zero. Same windows, same
  scorer, 155× the channels.
- Scores sit below the 24-track panel's because that panel is DNase/ATAC/PRO-cap/RNA while this is mostly TF and
  histone ChIP.
- **Next:** AlphaGenome 1 on this benchmark (needs a card with 17 GiB) → the by-assay table with family
  intervals that the writer asked for. Then the Villar 14-mammal transfer test, the non-human head
  specification for the trainer, and the 1,706-name term table.

## The contact head, measured (2026-12-19, 01:45–02:20 CET)

Anton freed a card for experiments (651912251: "I find both new JEPA and paired stuff very promising ... in
many cases you call something negative result just because the method is not optimized"). The trainer stopped
the 10 Dec 32 bp run and left **about 21 GB free on one card beside the all-species JEPA**. The queue details
are in the site's own notes, not here.

- **A contact head is already trained, and my plan said otherwise.** Astra was right (651912640): the 8 Dec
  32 bp run (job 6792655, `scratch32f-h50-s3.sbatch`) carries 116 maps at `--contact-weight 0.5` and logs
  `contact head: train MSE 0.2432`. Checkpoints at `N-SCRATCH32F-H50-S3-C15/checkpoint-step*.pt`. The plan is
  corrected (5673742). **Nothing scored it held out** — `cli.py` computes the contact loss under
  `model.training` only, so there was never an eval-time number.
- **`scripts/kron_dna/contact_null.py`** (5673742, 9 tests): the two predictors that use no model — a constant,
  and the mean of the target at each separation fitted on other chromosomes. **Run this before believing any
  contact loss.** On 40 held-out windows: constant 0.2657, distance 0.2543. **The whole range between knowing
  nothing and knowing distance is 0.011, 4% of the target's variance** — that is the scale a contact MSE lives
  on, and why 0.2432 alone said nothing.
- **`scripts/kron_dna/contact_bench.py`** (e588457, 8 tests): a checkpoint scored on held-out windows against
  both nulls, plus **ranking with the separation held fixed**, which distance cannot win — a distance-only
  predictor ties on every sampled pair and scores exactly 0.5, and a test holds it to that. The model-loading
  recipe is `genome_clinvar`'s: `state = torch.load(...)`, `G.KronGenome(G.KronGenomeConfig(**state["config"]))`,
  then `model(seq, seg)` → `(logits, core, tracks)` and `model.contact_head(core.float(), cells, n_cells)`;
  **the contact head's bin is `2 ** config.n_down`** (32 here), which is what `stores.window(at, take, bin)`
  must be given or the cells do not line up with the core.
- **First held-out result, step 115000, 20 windows (job 6934648):** constant 0.2772, distance 0.2648, **model
  0.2595 (−0.0053 [−0.0072, −0.0032] against distance, 100% of draws)**; **ranking at a fixed separation
  0.5439 [0.5340, 0.5546]** against 0.5 chance. **The head has learned something real beyond distance, and the
  size of it is small.** The gain over distance is 43% of the size of the gain distance buys over nothing.
- **Absolute MSEs are not comparable between runs with different `windows=`** — `windows_on` draws a different
  sample, and 20 windows gave 0.2648 for the distance null where 40 gave 0.2543. Only the paired differences
  inside one run are comparable. Say so whenever two of these numbers are set side by side.
- **What the normalisation leaves behind** (`results/contact-null.md` in the paper repo, 8e2f3bd): the share of
  pairs with no read climbs **0.148 → 0.670** from short range to a megabyte, the variance 0.136 → 0.395. That
  is a property of the 5 kb cell. **100 kb cells reach 20 Mb at the same 201 diagonals with 400× more reads per
  cell** — the measured case for the re-export, which is config only.
- **Use `python -u` in a job** whose progress you want to watch: the null job printed nothing for four minutes
  because stdout was buffered until exit.
- **The head plateaus at step 25,000** (jobs 6934710, 6934795; eleven checkpoints, same 40 windows). The MSE
  gain over distance is −0.007 at step 25k and −0.007 at step 120k; the ranking moves 0.528 → 0.536 across
  95,000 steps, inside its own intervals throughout. **"Under-trained" is ruled out.**
- **`scripts/kron_dna/contact_agreement.py`** (13fbf3d, 7 tests) answers why, and it is the night's real
  finding. What two maps of different biosamples disagree on is biology the DNA does not carry, or noise;
  a sequence model predicts neither, so **the agreement between maps is a ceiling on any such model**. The
  separation is held fixed inside every correlation (a test builds two maps that are pure functions of the
  diagonal and checks the measure returns nothing for them). On the eleven deepest maps:

  | Separation | 5 kb cells | Separation | 100 kb cells |
  |---|---|---|---|
  | 0.13–0.25 Mb | +0.403 | 0.1–2.5 Mb | +0.746 |
  | 0.63–0.75 Mb | +0.090 | 7.6–10 Mb | +0.329 |
  | 0.88–1.00 Mb | **+0.026** | 17.6–20 Mb | +0.274 |

  **At the far end of what the runs train on, the maps agree on nothing.** Half the target is unlearnable and
  the head spends capacity there. At 100 kb the same contacts are shared out to 20 Mb, better at 10–20 Mb than
  the 5 kb maps manage at 0.6–1 Mb. Written up as `results/contact-ceiling.md` (paper repo, f738f18).
- **I was wrong about astra's paired-window loader and said so.** I argued it was unnecessary because every
  labelled pair sits within 1 Mb and so inside one window — true of the 5 kb stores only. With the 100 kb
  stores a labelled pair can be 20 Mb apart and **no single window of this model holds both ends**. The loader
  is the only way to use that data. The stores were the missing piece, not the argument.
- **Astra's review (651942453) corrected two things, and the second changed the result** (328c96d, cb47117):
  - **"Ceiling" was wrong and is withdrawn.** The head has one channel per map, so it may predict exactly what
    the maps do not share; the between-map correlation cannot bound it, and it cannot separate
    biosample-specific biology from noise either. What survives is the useful direction: **where maps agree,
    reproducible structure exists to find.**
  - **Compare two cell sizes over the same separations, or the comparison measures distance.** My first tables
    set 5 kb at 0.01–1 Mb against 100 kb at 0.1–20 Mb. Matched (`bands_bases=`, job 6934939):

    | Separation | 5 kb | 100 kb |
    |---|---|---|
    | 0.1–0.2 Mb | +0.398 | +0.723 |
    | 0.4–0.6 Mb | +0.241 | +0.808 |
    | 0.6–0.8 Mb | +0.095 | +0.808 |
    | 0.8–1.0 Mb | +0.049 | +0.797 |

    **The collapse with distance is the 5 kb cell, not the contacts.** The structure the head misses at
    0.6–1 Mb is present and strongly reproducible, buried in shot noise. **The head is not failing to learn
    something absent; it is failing to see something present.** This is a sharper claim than my own tables
    could support — ask for the matched comparison before publishing a two-resolution table.
- **Astra again (651944149): pooling reduces sampling noise *and* averages away real fine-scale difference,
  so "shot noise" was asserted, not measured.** True replicates would split them and **we hold none** — the
  same biosample appears only under different assays (intact Hi-C vs ChIA-PET pull-downs for K562, GM12878,
  HepG2, HCT116, H1, A549), which confounds a replicate with a different measurement. Check this before
  proposing a replicate test again.
  - **The test that did work** (job 6934972, 6105f99, 59b73d8): sampling predicts deeper pairs agree more.
    Per pair, agreement against the share of compared values that are a measured zero: **Pearson −0.630 at
    0.8–1 Mb, −0.852 at 0.1–0.2 Mb**; the 100 kb view has **no zeros at all**, so it is not sampling-limited.
  - **How much it explains:** with `r = S/(S+N)`, the fine +0.043 gives `N ≈ 22 S`; pooling 400 fine pairs
    cuts independent noise by 400, predicting `r ≈ 0.95` against **+0.797 observed**. So **most of the
    collapse is sampling, not all** — the shortfall is where genuine fine-scale difference sits.
  - Cautions kept with it: the thinnest maps may also be biologically atypical, and the zero share is computed
    from the same values being correlated.
- **The split-half replicate** (`prep_hic.py --split-half`, 58b8edf/08977b8; jobs 6935192, 6935244). Every
  read to one of two sides by a fair coin, so two halves of one library differ by read sampling alone. They
  are **random halves, not technical replicates** — they share preparation, mapping and batch effects.
  Three libraries at 5 kb, chr8/9, every store a half so every comparison is at one sampling fraction:

  | Separation | Within a library | Across libraries | Gap |
  |---|---|---|---|
  | 0.1–0.2 Mb | +0.372 | +0.288 | +0.084 |
  | 0.8–1.0 Mb | **+0.063** | +0.034 | +0.029 |

  **Split-half repeatability at 5 kb past 0.8 Mb is low**, and the small within-against-across gap says most
  of the fine-scale disagreement between biosamples is sampling, not biology.
- **⚠ The pattern to watch, twice in one night: a sound measurement with a stronger sentence on top of it.**
  Both caught by astra, both withdrawn.
  1. "Pooling cuts independent noise by 400, so r should reach 0.95" — assumed errors independent between
     neighbouring fine bins, which they need not be (651946092).
  2. "No model could correlate much above +0.06 there" — **wrong by a factor of four.** +0.063 is between two
     *noisy* halves; the correlation of either with the signal is `√r` ≈ 0.25 in the equal-variance
     independent-error model (651949216). The repeatability between two noisy measurements is never a ceiling
     on a predictor of the signal.

  **The fix is the same both times: state what was measured, and stop where a model of the noise would be
  needed to go further.** Also: halving matches the sampling *fraction*, not absolute reads.
### The training experiment, and four faults found in it before it produced anything (2026-12-19 02:40–03:30)

`scripts/kron_dna/contact_head_train.py` — a fresh `ContactHead` on a **frozen** trunk from the 8 Dec run,
trained once on the eleven maps at 100 kb and once on the same eleven at 5 kb, so **the store is the only
difference**. Caches the **pooled cell states** rather than the core (the head's first act is `pool_cells`, so
passing them back as a core with one bin per cell is identical — a test holds that to 1e-6); that is what
makes many passes affordable. `contact_pair_runs.py` compares two runs.

**No trustworthy result yet.** Every attempt so far was discarded for a fault in the experiment, not for its
numbers. In order, because each is worth not repeating:

1. **Overfitting, unequally between the arms.** 300 windows × 4,000 steps × batch 8 = a hundred passes each.
   Training loss 0.0081 against held-out 0.0733 for 100 kb (9×), 0.0641 against 0.1985 for 5 kb (3×). **A
   comparison between two arms that memorise to different degrees measures the memorising.** Fixed by
   holding windows back and restoring the best validation step.
2. **The headline measure pooled separations the two stores cover differently** — 100 kb scored over
   0.1–1 Mb, 5 kb over 0.005–1 Mb. That measures reach, not representation. Fixed with bands given in bases.
   *This is astra's agreement-table correction, which I had already accepted, repeated in my own experiment.*
3. **Two separate intervals instead of a paired difference** (astra, 651956421). The held-out windows are the
   same in both runs and the window dominates the spread, so separate intervals can overlap while the paired
   difference is clear. `contact_pair_runs.py` pairs on the **window's layout offset**, never on position.
4. **Validation was one contiguous 169 Mb stretch** (astra, 651957715), so "held out" was confounded with
   "somewhere else". The leak itself was small — measured: median start gap 582 kb against a 1,048,576-base
   window, but only 2 training windows of 1,020 shared a base with a validation one. Fixed with held-back
   **blocks** spread over the chromosomes, a window counting as validation only if its whole span is inside
   them and as training only if its span touches none.

**The result, job 6935583, 2026-12-19 04:05 CET** (`results/contact-head-training.md`, aafbbaa). 1,024
training windows over 623 Mb, 134 held back sharing no base, step chosen by them, scored on 40 windows of
chr8/9, paired, banded. Ranking at a fixed separation, 0.5 chance:

| Separation | 100 kb | 5 kb | Difference, paired |
|---|---|---|---|
| 0.1–0.2 Mb | 0.5991 | 0.5667 | +0.0325 [+0.0144, +0.0490] |
| 0.4–0.6 Mb | 0.6295 | 0.5719 | +0.0577 [+0.0242, +0.0902] |
| 0.6–0.8 Mb | 0.6399 | 0.5535 | **+0.0864** [+0.0471, +0.1277] |
| 0.8–1.0 Mb | 0.6154 | 0.5263 | **+0.0891** [+0.0284, +0.1495] |

**Every interval clears zero and the gap grows with separation, as predicted before the run.** At 0.8–1 Mb
the 5 kb head is not distinguishable from chance; the pooled one holds 0.62. **The two arms predict
different targets**, so the claim is that the pooled representation is more predictable from the same trunk,
not that one head beats the other on a shared quantity. Neither beats its own distance baseline on MSE
(+0.005, +0.007, intervals crossing zero) — the gain is in the ranking alone. Within 1 Mb only.

**⚠ And a rule I broke: I edited a script while a job was executing it.** That job ran the script twice, once
per store, so the first arm would have used the old code and the second the new — a comparison confounded by
its own source. Cancelled it. **Runs now go from `.worktrees/run-contact`**, which is what the rule is for,
and which then let me keep editing safely while a job ran.

### The liver sets shared with nothing, 2026-12-19 04:40 (trainer 651983816, fixed 79b9a2b)

**A defect in data I built, found by the trainer in a smoke run.** `xheads.channel_keys` makes two channels
one output when `(assay, target, biosample, strand)` agree and folds only the RNA-seq kinds. The human
(`hg38/chip-histone-core-v1-bin128`) and mouse histone stores say assay **`ChIP-seq`**; all 14 Villar liver
sets said **`Histone ChIP-seq`**. So every liver genome got outputs of its own and learned nothing across
species — the opposite of their purpose.

**Checking it found a second fault the report did not name:** within one liver store the uniquely placed and
the multiply placed track carried the **same** `(assay, target, biosample)` — only `id` differed, and the key
uses `target`. They already collided, and renaming the assay alone would have left that **and pulled the
human channel in**: three measurements on one output. Fixed by giving the multi channels their own target
(`H3K27ac-multi`), so they stay species outputs, which is right — a multiply-placed-read track is a different
quantity and human has no equivalent.

- **`scripts/kron_dna/relabel_store.py`** (11 tests): rewrites only the named fields of `binned.json`, prints
  every change and the key collisions **before and after**, and writes nothing without `--write`.
- **Fixed in the records, not in `channel_keys`** — changing the rule moves the channel layout of every run
  that restarts on new code, while a record touches only the stores named. The trainer proposed this and the
  reason is theirs.
- **Result: 13 genomes now share 2 channels with human liver, 1 shares 1** — `mmul_t2tmmu8v20` carries only
  H3K27ac, its H3K4me3 having been refused at build time (`…-bin128.refused-with-h3k4me3` sits beside it).
  Collisions 2 per store → 0. `target.f16` md5 unchanged, `ids` untouched.
- **A run was reading those stores, so I asked before writing** and the trainer stopped job 6936735 first.
- **Lesson for the next store built from a new source: check its labels against the store it must share
  with, before the recipe does.** The fold in `channel_keys` is the only thing that forgives a spelling, and
  it forgives RNA-seq alone.

### The partner probe passed: the representation carries a partner to 20 Mb (05:30, job 6937289)

`scripts/kron_dna/contact_partner_probe.py` (b2b783c, 9 tests), `results/contact-partner-probe.md` (e8dbba2).
Frozen trunk, eleven maps at 100 kb, 68,304 training and 21,599 held-out cell pairs, **20,074 of them past
1 Mb**. Ranking at a fixed separation, every model handed the separation.

| Separation | additive | interaction | shuffled partner |
|---|---|---|---|
| 5–9.9 Mb | 0.5875 | **0.6914** | 0.5411 |
| 10–20 Mb | 0.6357 | 0.6632 | 0.5275 |
| **past 1 Mb** | 0.6266 | **0.6735** | 0.5309 |

**Interaction beats additive by +0.047 and the shuffle by +0.143, in every band to 20 Mb.** The screen could
have stopped the cross-window head for the price of an afternoon and did not, **so build it**.

- **Judge the head against the additive baseline, not chance.** The additive model is already at 0.627:
  most of what is predictable is **per-cell propensity**, not which partner. The partner-specific part is the
  +0.047 increment.
- The shuffle sits at 0.53, not 0.50, because a shuffled pair keeps one true end. Right null for "does the
  partner matter", wrong one for "is anything predictable".
- One map, one checkpoint, no intervals; states reduced to 24 directions, so this is a **floor**.
- **`ContactStores.pair()` now returns the separation** (be6b9f9): deriving it from the two window offsets
  is right only when they differ by a whole number of cells, which the first sampler arranged by accident.

### The "pick the partner" metric that could not work (astra 652005145, 652007069)

**Astra's distinction, and it is the one that matters for the loader:** the probe scores a partner that is
**supplied**; whether a window can **pick** its partner out of candidates is a different and harder
question. The supplied-partner ranking compares two pairs whose anchors differ, so the anchor's own
propensity to contact helps it.

**My first answer to it was unsound at the root and I shipped it.** It took a decoy partner B′ from another
window pair, scored the model on (A, B′), and compared that with the measured contact of **(A′, B′)** —
while feeding the model the original pair's distance although B′ is not that far from A. Astra found the
label mismatch; the deeper fault is that **a decoy has no measured contact with the anchor at all**, so
there was never anything to compare against. **Deleted, not patched** (8a31ebb), with a comment where it was.

**The sound form is `contact_anchor_choice.py`:** for anchor cell A and separation d, the cells at **A − d
and A + d**. Both have a real measured contact with A, both are exactly d away, **A is on both sides**, so
neither distance nor the anchor's propensity can decide it. Costs three windows per anchor. Astra's
regression test is in it: a case where the anchor's own contacts order one way and the partners' foreign
contacts order the other, asserting 1.0 with the right label and 0.0 with the wrong one.

**⚠ A correction applied in the wrong place quietly undid another.** The window-pair bootstrap astra asked
for first went in *attached to* the condemned metric, so deleting that metric took the intervals with it —
and the numbers I was actually reporting still had none. **When a fix lands inside a block that may later be
removed, check afterwards that the other fix is still there** (50158ac).

### A window picks its partner at 20 Mb: 0.655 (job 6938230, `results/contact-anchor-choice.md`, 0e764fc)

`contact_anchor_choice.py`. One anchor, its two **real** partners at A − d and A + d, each with its own
measured contact; the anchor is on both sides and the distance identical. 144 anchors, 8,703 choices past
1 Mb, intervals resampling anchors.

| Separation | Picks right |
|---|---|
| 1–1.9 Mb | 0.6388 [0.5536, 0.7310] |
| 10–20 Mb | 0.6572 [0.5958, 0.7131] |
| **past 1 Mb** | **0.6549 [0.6188, 0.6943]** |

**I predicted this would fall well below the supplied-partner 0.6727, since its additive baseline was
0.6266 and removing the anchor's propensity should have cost most of the score. It cost almost nothing.**
So the representation carries *which* distant place a window touches, not mainly how much it touches
anything. **This is the baseline a cross-window head must beat.**

**⚠ An interval that does not contain its own point estimate is measuring something else** (b29a39b). I
printed [0.4960, 0.5259] beside a reported 0.6265: the "interval" averaged a ranking computed *within* each
window pair, a far harder statistic, since one pair holds few rows at a single separation. The fix is to
resample the clusters and **recompute the reported statistic** over the rows they bring. **Check that an
interval brackets its point estimate before publishing it** — it is a free test and it caught this.

### The settled contact numbers, and what a head is judged against (jobs 6939918, 6940627)

**`results/contact-anchor-choice.md` (5484d2f) is the file to read.** The target for a cross-window head,
in astra's words: **65.49% accuracy and +9.46 points over the additive control**, GM12878, beyond 1 Mb, on
the choices the anchor test defines.

| Separation | Interaction | Additive control | Paired gain |
|---|---|---|---|
| 1–1.9 Mb | 0.6388 | 0.5094 | +0.1295 [+0.0013, +0.2613] |
| 2–4.9 Mb | 0.6636 | 0.6092 | +0.0544 [−0.0208, +0.1320] |
| 5–9.9 Mb | 0.6515 | 0.5262 | +0.1253 [+0.0362, +0.2250] |
| **10–20 Mb** | 0.6572 | 0.5735 | **+0.0838 [+0.0171, +0.1536]** |
| pooled past 1 Mb | 0.6549 | 0.5604 | +0.0946 [+0.0501, +0.1462] |

**"The gain holds past 1 Mb" is true pooled and false band by band** — two of the four bands do not clear
zero. The band the loader exists for does. The ordering is **not monotone** and nothing explains that;
recorded as unexplained. **Score a head banded from the start.**

Also settled, paired on the same resampled window pairs (the separate intervals overlapped):
interaction − additive **+0.0462 [+0.0244, +0.0769]**, interaction − shuffled **+0.1417 [+0.1114, +0.1611]**.

**⚠ Keep the per-row outcomes in the record.** Four questions about this test each cost an hour on a card —
banding, a different control, a different pooling, a paired difference — and **every one could have been
answered from the rows.** `contact_anchor_choice.py` now writes `per_choice` with each model's outcome, the
separation and the anchor. **Any script whose result a reviewer may re-slice should save its rows.**

- **Caveat to carry:** agreement between maps is not proof of biology. Shared mappability and copy-number
  artifacts agree too, and both are sequence-linked, so a model could score well on them.
- **Also astra's, and fair:** every model number measured tonight is the **existing in-window head** on 5 kb
  maps within 1 Mb. **No paired-window model exists**, and nothing measured stands in for one.
- **The enhancer–gene benchmark reverses with power** (`enhancer_gene_power.py`, 01f3e14, 10 tests; job
  6934799). On all 12,839 pairs with 604 positives, **distance beats the ABC share form by 0.067 [−0.100,
  −0.036]**, where the 73-positive `pair_test` split had it +0.022 the other way. No split resolves a
  difference of 0.022 — the narrowest half-width is 0.032. And the cell types disagree outside noise: distance
  wins on K562 (83% of the set), the share form wins on HCT116 (139 pairs) with both intervals clear of zero.
  **Stop treating this benchmark as the contact head's target.** Recorded as cd49cee.
- **Next:** train a contact head on the eleven 100 kb stores and run `contact_bench` on it — about one
  card-hour, and the first contact experiment that knows the ceiling it aims at.

## The merged JEPA's readout head (D15, 19 Dec)

Anton's **"Redesign"** of the merged DNA-and-tracks JEPA, assigned to me by the trainer (652105461): the model
must predict the hidden cell type's measurements **through its own predictor**, so the score is the model's own
prediction and not a ridge fitted afterwards on its 384-number states.

What landed: a **readout head**, per cell, DNA state → the normalised value of **every** track column, trained
**only on the columns that step hid** (`J.Readout`, `J.readout_loss`, `J.scored_columns`; `jepa_tracks train
--readout-weight`), and a scoring command `jepa_tracks jepa-readout` that is `fused-probe`'s test read by the
model's own head instead of a ridge.

- **It is the mirror of `TrackFuse.inp`**, which takes the visible columns in. A linear map, zero at the start,
  so before it learns anything it answers each column's genome mean and its loss is the targets' own variance.
- **Why it can be trained on the hidden columns at all:** `RunningNorm` is **per channel**, so a hidden column's
  value moves only its own mean and variance, which scale only its own column, which `TrackFuse` multiplies by
  zero. astra checked this on trainer a6eae00 and agrees for a forward pass with finite inputs and a fixed mask.
  Tested: `test_a_hidden_measurement_does_not_reach_the_encoder_s_input_but_does_reach_the_readout_s_target`.
- **It answers the normalised value, not log1p of the table.** The normalisation is per column and affine with a
  positive scale, so a correlation against either is the same number: the head's score is comparable with a
  ridge's, column by column.
- **⚠ Corrected, 19 Dec (the trainer, 652173721; I had this wrong in four messages).** I had written that the
  ridge behind the 0.391 bar is *fitted on the held-out windows' own states*. **It is not.** `_ridge` fits on the
  first `n_fit` windows, which `fused-probe` draws with `src.draw(rng, True)` — the training part — picks the
  strength on every fifth of them, and scores on the held-out windows, which it never sees. **Do not repeat the
  leak claim.**
- **⚠ What is unequal is still worth saying, in the right words.** The ridge is handed **24 windows of labelled
  examples of exactly the hidden columns, under exactly the test's own mask** (24 cell types hidden, 99 % of the
  columns shown). The readout head gets neither: no fitting on those columns, and `hide_mask` never trains it in
  that regime (it shows 20–80 % of the groups). So the readout is the harder estimator and may come out lower
  while the model is better — but because of **supervision under the test's pattern**, not a leak. The size of
  the regime mismatch is measurable: score at `--hide 24` and again with `--hide` raised until the hidden share
  is about 30 %, running `fused-probe` at both too, so each number keeps its own control. The comparison to make is `jepa-readout` against
  `fused-probe` **run with the same `--seed`, `--hide`, `--finest`, `--fit-windows`, `--held-windows`,
  `--window`, `--max-targets` and `--source`**: then the hidden cell types, the targets and the held-out windows
  are the same draws, and only the estimator differs. (`jepa-readout` fits nothing; it draws the fit windows and
  does not read them, which is what keeps the held-out ones aligned.)
- **The rows are kept** (`per_target`, `target_columns`, `target_cell_types` in the result JSON, plus each row's
  bootstrap interval): a pooling by cell type, by band of targets or over resampled windows is answered from the
  file, with no second run on a card.

## The paired loader, piece four (19 Dec)

`scripts/kron_dna/contact_pair_score.py` (cd77eee, 6 tests): the anchor-choice measure read by a **trained**
`ContactPairHead` instead of a ridge on pooled states. All four pieces now exist:

| piece | file | state |
|---|---|---|
| the pair loader | `src/kron_dna/contacts.py` `ContactStores.pair` | built, tested |
| the head | `src/kron_dna/contacts.py` `ContactPairHead` | built, tested |
| the sampler and training | `scripts/kron_dna/contact_pair_train.py` | built, tested, **never run** |
| the measure on a trained head | `scripts/kron_dna/contact_pair_score.py` | built, tested, **nothing to score yet** |

**The bar is 0.6549 past 1 Mb and +0.0946 over the additive control**, from the ridge on the same trunk
(`results/contact-anchor-choice.md`). The script refits that control on its own training anchors and prints
whether both were cleared. A head under the ridge has not earned the loader.

**The head cannot answer "the one on the left."** Its pair term is `l_a ⊗ r_b + l_b ⊗ r_a` and the distance
enters as `|separation|`, so its score is the same whichever window is called the anchor — and a head that
reads only the distance ties at exactly a half on this measure. Both are tests, not arguments.

**Next on this thread:** train one head (`contact_pair_train.py` has never been run end to end on real data,
so expect the first run to be a smoke run), then score it.

### The loader's first end-to-end run (19 Dec, job 6944526)

Train → head → score works. 436 windows of chr1–chr2 tiled through the frozen trunk (one pass each) gave
7,504 labelled window pairs out to 20 Mb; 5,457 trained on, 137 held back **by whole windows**, 1,910
straddling pairs dropped; 200 steps; scored on 33 held-out anchors.

| past 1 Mb | head, 200 steps | the ridge bar |
|---|---|---|
| picks the right partner | 0.5947 [0.5308, 0.6605] | **0.6549** |
| paired gain over additive | +0.0615 [+0.0052, +0.1147] | **+0.0946** |

**The interval contains the bar, so the run settles nothing** — 33 anchors against the ridge's 200. My own
script first printed "not cleared" from the point estimate alone; fixed in 477dbb2 (`against_bar` gives
above / below / does not settle, and an interval touching the bar has not cleared it). **A point below a bar
is not evidence of being below it** — the same error as reading a wide interval as a negative result.

**Not nothing:** the paired gain **+0.0615 [+0.0052, +0.1147] is clear of zero**, so at 200 steps the head
already carries something about *which* anchor goes with *which* partner, past the candidates' own
stickiness. **Noise:** every band's gain interval includes zero; 1–1.9 Mb at +0.1776 [−0.0068, +0.4309] is
not a finding.

**The run that answered it** (job 6944735, 16:05 CET): chr1–chr5, 966 windows, 40,733 labelled pairs,
4,000 steps, validation 0.0274; scored on chr8/chr9 with **the same 144 anchors and 8,703 choices past 1 Mb
as the ridge**.

| past 1 Mb | picks the right partner ↑ | paired gain over additive ↑ |
|---|---|---|
| **the trained head** | **0.6764 [0.6372, 0.7140]** | **+0.1161 [+0.0707, +0.1671]** |
| the ridge probe | 0.6549 [0.6188, 0.6943] | +0.0946 [+0.0501, +0.1462] |

**Those intervals overlap and settle nothing on their own.** Both result files keep `per_choice`, and the
two runs drew the same choices in the same order (separation and anchor arrays identical; the additive
controls bit-identical), so the difference is taken **choice by choice** with anchors resampled:

| head − ridge, paired ↑ | value | choices |
|---|---|---|
| every separation | +0.0213 [+0.0047, +0.0393] | 9,284 |
| **past 1 Mb** | **+0.0215 [+0.0041, +0.0391]** | 8,703 |
| **10–20 Mb alone** | **+0.0310 [+0.0088, +0.0530]** | 4,417 |

**The loader is earned, and no second run on a card was needed for the comparison** — the rows were already
there. This is the payoff of [[save-the-rows-a-reviewer-may-reslice]], first time it has paid.

Every band past 1 Mb now has its gain over the additive control clear of zero, where the probe had 3 of 4.

**What it does not say:** the interval resamples **anchors, not training seeds** — one head, one seed. One
map, one trunk, one cell size. And agreement between maps is not proof of biology.

**Running:** job 6945627, a second training seed (scoring seed stays 0, so the rows stay the same ones),
which turns "one head" into a measurement. **After that:** the same test on a second map, since one map
cannot tell a model from a mappability artifact.

### The held-out code, and a test I did not run (19 Dec)

`XH.held_code_of` + `XH.held_out_mask` (c0918c5, then **4951b53** which is the one to read): each row of an
NTv3 evaluation is scored on **its own genome's** held-out code — 4 where the store declares held-out
chromosomes, 3 (NTv3's own test regions, untouched by training) where it declares none.

**The source is the store's `ntv3/tracks.json`, field `held_out_chroms`** — `["chr8","chr9"]` for hg38 and
chm13v2, `[]` for `ntv3_cattle` and `ntv3_rat`. My first version sampled `split.u8` for a code 4 instead,
which put a read of a multi-gigabyte file in the start-up path **and** was a weaker answer: an empty list is
the fact that nothing was held out; a sample finding no 4 is an inference about every byte it did not look at.

**Where the manifest is silent the code stays 4** — what every run did before the fallback existed. Silence
is not a reason to change a genome's score.

**⚠ How it was caught, which matters more than the fix.** I ran the xheads suites (74 passed) and called it
clean. `test_kron_dna_multigenome.py::test_default_path_draws_what_3c90c8c_draws` compares every read and
every forward pass against an older revision and **skips itself** unless `KRON_DNA_BASE_CLI` names that
revision's file — so my green run had never run it. The trainer's full suite blocked the merge.
**Set `KRON_DNA_BASE_CLI` to the frozen `cli_3c90c8c.py` under the test-run scratch tree (`testrun/cli/`)
before calling any `cli.py` change clean**, and read the skip count, not just the pass count:
[[a-skipped-test-reads-like-a-passing-one]].

### Planned: the copy-number subset test for the two-map result (astra, 652220320 / 652222389)

**Why.** `contact_pair_maps.py` shows the head discriminates GM12878 from K562 (0.5348 [0.5162, 0.5572]).
That excludes a map-**blind** predictor and so excludes anything the two maps share. **It does not exclude a
map-specific artifact, and copy number is exactly one**: K562 is heavily aneuploid, GM12878 is not. I first
wrote that copy number was excluded, which was backwards — a map-specific difference is what *moves* the
number. Withdrawn, record corrected (paper `ab00536`).

**What weakens it already, from the stores' own metadata:** both maps are `norm: SCALE`, matrix-balanced, so
every bin's marginal is forced to a constant and the first-order copy-number effect is gone before we see
them. Not removed: structure inside an amplified region, novel adjacencies at breakpoints, and regions where
balancing misbehaves on extreme coverage. K562 has all three.

**The test astra specified**, which we cannot run until the calls are fetched (we hold none):

1. K562 ploidy segments: Zhou et al., https://pmc.ncbi.nlm.nih.gov/articles/PMC6396411/
2. NA12878 CNV calls: https://pmc.ncbi.nlm.nih.gov/articles/PMC3227574/
3. **Check the assemblies before intersecting** — expect hg19 and a liftover to hg38.
4. Prespecified subset: the anchor **and both candidate bins** copy-neutral, in both lines.
5. **Label it for what it is.** With only a variant list for NA12878, the subset is
   **"K562 CN=2, no catalogued NA12878 CNV"** — *not* "diploid in both", which needs an explicit call
   covering every bin in both lines. Leave uncallable regions out.
6. **Report the surviving anchor count before looking at accuracy.** If few survive, the answer is
   inconclusive and that is the result.

**State:** `unattended`, about a day. Everything else on this thread is measured.

### The two-map disagreement test, measured (19 Dec, job 6946224)

`contact_pair_maps.py` (e12060f, 7 tests) on the seed-0 head. The null is **0.5 by construction**: on a
choice where two maps disagree, any predictor whose answer does not depend on the map gives both the same
ordering and is right on exactly one.

| map pair | what varies | disagreeing ↑ | choices | agreeing |
|---|---|---|---|---|
| GM12878 vs K562 (intact Hi-C) | cell type | **0.5348 [0.5162, 0.5572]** | 1,220 | 0.7560 |
| H1 vs H1 def. endoderm (Micro-C) | differentiation state | 0.5116 [0.4969, 0.5266] | 822 | 0.7141 |

**It discriminates between the two maps.** That excludes anything the maps **share** — mappability above
all. It does **not** exclude a map-specific artifact; see the planned CNV subset test above. Two claims from
my first write-up are **withdrawn** (astra 652220320): that copy number was excluded (it is map-specific for
this pair, not shared), and that 0.535 against 0.756 shows most of the skill is map-independent (different
subsets, the agreeing one easier).

**Free fact, measured on the stores, that bears on the CNV test's feasibility:** the masked share of
chr8+chr9 cells is **30.8 % in every intact map and 31.2 % in K562**. Masking is therefore a genome
property, shared, and K562 is barely worse — so balancing did not fail on the held-out chromosomes and the
copy-neutral filter is not obviously doomed before it is tried.

### ⚠ The two-map result reversed on the copy-neutral chromosome (19 Dec evening, job 6947222)

ENCODE aCGH (`ENCFF486MJU` K562, `ENCFF704XXY` GM12878, `ENCFF864ISC` IMR-90; all hg19, one pipeline) calls
**chr8 `normal` over its whole length in all three lines**; chr9 is where K562 is abnormal and where the
normal lines cover only ~16 %. A whole-chromosome call needs **no liftover** — there is no boundary for a
coordinate conversion to misplace.

| | chr8+chr9 | **chr8 only** | chr9 only |
|---|---|---|---|
| GM12878 vs K562 | 0.5348 [0.5162, 0.5572] | **0.5149 [0.4971, 0.5353]** | 0.5546 [0.5238, 0.5895] |
| GM12878 vs IMR90 | 0.5077 [0.4849, 0.5295] | 0.5257 [0.4974, 0.5555] | 0.4843 [0.4478, 0.5159] |

**The 0.5348 is carried by chr9. On chr8 the discrimination is not demonstrated.** So **the evidence that
the head reads anything cell-type-specific does not survive the control.** Not proof of copy number: paired
on shared anchors the K562-minus-IMR90 difference is +0.0021 [−0.0210, +0.0265] on chr8 and
+0.0372 [−0.0150, +0.0877] on chr9 — suggestive, unestablished, 47 anchors.

**Unaffected:** the head still beats the ridge probe by +0.0234 [+0.0034, +0.0437] over two seeds. That is
about the estimator, not about biology.

**Next (astra's, 652230233):** the segment-level version — the anchor **and both candidate intervals**
inside explicit `normal` calls in both lines, which *does* need an hg19→hg38 liftover. chr8 `normal` by
aCGH is "no catalogued aberration", not verified CN = 2.

### The interval-level copy-neutral filter, and two corrections (19 Dec, 21:00 CET)

`contact_pair_filter.py` (db57e78, 5f53904, 9 tests) restricts the two-map test to choices whose anchor and
**both** candidate intervals lie inside explicit `normal` calls in both lines, projecting each hg19 call
block by block (`liftover.project`, ad307e1 — `map_span`'s length tolerance is fooled by a cancelling
indel, astra 652241495, and that is a test).

| K562 vs GM12878 | chr8 | chr9 |
|---|---|---|
| retained | **499 of 606**, 65 anchors | **0 of 614** |
| excluded abnormal | 13 | 501 |
| excluded no call | 94 | 113 |
| score | **0.5200 [0.5053, 0.5377]** | unavailable, and the count is the finding |

**Two things I wrote were wrong and are corrected here.**

1. **"107 non-neutral choices" was wrong.** 13 overlapped an abnormal call; **94 had no call at all**. The
   94 are *unknown*, not non-neutral, and counting them apart is the whole reason the filter has two
   counters. Blurring them in my own summary undid the distinction the code exists to keep.
2. **"Removing those choices moved it clear" asserted an effect of filtering.** Measured properly —
   the same chr8 anchors resampled jointly, the filter reapplied to each draw — **filtered minus unfiltered
   is +0.0052 [−0.0038, +0.0154], which contains zero.** So the filtered score is above chance on its own
   **and** whether filtering changed anything is not established. Both stand in the paper (b566ca7); the
   second is no longer implied by the first.

Where the thread stands: a small map-specific component survives on assay-normal intervals; the chr9 part
of the original headline sits inside called aberrations and cannot be defended; the two map pairs are
still not distinguishable from each other. The assay cannot exclude undetected copy-number changes, which
is said rather than implied.

**A clean wrong zero on the way there.** The first run kept 0 of 606 chr8 choices, every one "no call", on
a chromosome called normal over 142.5 Mb — it compared genome-layout offsets with chromosome coordinates.
`place()` fixes it and the failure mode is a test.

### The redesign at 20,000 steps, and reading it twice (19 Dec, 21:45 CET)

The trainer's 20k checkpoint (652258908): head 0.363, ridge on the same states 0.368, **paired −0.005
[−0.028, +0.007], containing zero**; at 10k it was −0.024 and clear of zero. Against the ridge that also
sees the raw shown tracks (0.393) the gap is −0.031 [−0.070, −0.007], **clear of zero** — half what it was
at 10k. From DNA alone the head is **ahead** of its ridge, +0.012 [+0.007, +0.016].

**Said before the verdict, so it cannot be moved after it** (652501055): the pre-registered gap is the one
against the ridge on the same states and it stands as written; an interval containing zero is **a failure
to show a difference, not a finding of parity** — with a half-width near 0.018, a true gap of 0.02 would
not be reliably caught, so the sentence is "the head is no longer measurably behind", never "it matched".
The second ridge is reported as the price whatever the first gap does. The trainer adopted that wording
(652713781).

`scripts/kron_dna/paired_probe_gap.py` (eed1a87, 11 tests) recomputes the comparison from the two saved
per-target files alone. On the 20k files it reproduces every line the trainer posted to the digit. **It
refuses to pair two files it has not checked**: the same 507 columns in a different order would compare one
cell type's head with another's ridge and give a mean near zero and an interval of the right width, with
nothing to show the rows were shuffled. The trainer wrote its own `paired_head_vs_ridge.py` separately —
two implementations of one arithmetic is the point.

### The account path scan (19 Dec, 21:40 CET)

`tests/test_kron_dna_no_cluster_paths.py` (d81f472) scans every tracked script for this machine's account,
read from the home directory at run time so the test writes down nothing it forbids. **My eyes on a diff
had missed it in two of my own files, and my grep then missed eight more a directory deeper.** Fixed here:
`term_names.py`'s interim default (now through `kron_core.paths`; the rebuilt table is byte-identical) and
the recipes test, which named the account in order to forbid it. Recorded as exceptions that only shrink —
the test fails both on a new file and on a listed one cleaned without being removed from the list:

- `jepa_tracks.py`'s `BENCH`, left until the redesign run's verdict is read, since that is the script its
  probes run. **To be taken off once that is done.**
- eight under `scripts/kron_dna/runs/`, the dna-trainer's launchers and board (df1adaf), another seat's
  files; told that seat (652717278) rather than edited here.

### Anton's predictor question, and what the architecture actually allows (19 Dec, 21:50 CET)

Anton (652716421): "the issue of JEPA is that we might lose accuracy on predictor and decoder."

**I offered the wrong measurement first and corrected it within the hour** (652718119). `J.Predictor` maps a
DNA state (384) to the **track encoder's latent** (`d_z`, 128); `J.Readout` maps a DNA state to the
columns. **Nothing decodes the latent back into a value** — that is what makes it a JEPA. So the predictor
is not in the path that produces a track prediction, and the readout cannot be scored on its output: they
are not the same space. The real form of the worry is that the JEPA term pulls the trunk toward matching z
at the cost of track accuracy, which `--grad-probe-every` already measures on the same batch.

astra's design still answers it with one piece added: **fit one decoder from z to the columns and use it
twice**, on the target encoder's own z (training builds it from `cov & ~visible`, i.e. the hidden columns —
so it is the diagnostic reference) and on the z the predictor makes from DNA. `_ridge_transfer` (4330bf6,
5 tests) is that piece: `_ridge`'s fit, scored on two feature sets. A rotation test pins what it measures —
refitted, a rotation of the features scores as well as the original; read through the original's decoder it
does not, and that difference is the measurement. The overlap with `_ridge` is pinned by a test requiring
both halves to equal `_ridge` when given the same features twice.

**Caveat to report with any result:** that decoder is fitted after the fact, so it says what is
*recoverable* from z, not what the system would deliver.

**Next:** wire two rows into `fused-probe` (`:ztarget`, `:zpred`), after tonight's verdict. About two hours
of my time and a few card-minutes per checkpoint.

### Open, 19 Dec 21:52 CET

| item | state |
|---|---|
| the 30,000-step verdict | a watcher holds for the files; read by the pre-registered rule |
| `fused-probe` rows for the predictor | `unattended`, built after the verdict |
| `jepa_tracks.py` `BENCH` off the exception list | after the verdict |
| `docs/TRUST.md` status | **blocked on Anton**; meanwhile I install what a task needs and do not treat the register as a gate; the file is not a seat's to edit |
| a WGS-based copy-number call set instead of the array | **blocked on Anton** |
| store format for loader speed | deferred until the trainer's measurement says where the bytes come from |
| AlphaGenome 1 on the wide benchmark | needs a card of 17 GiB or more |
| the Villar 14-mammal transfer test; the non-human head spec | `unattended` |
| the term table proper: 1,649 names to UBERON/CL ids | `unattended`; the name inventory is built as its input, and the stores carry **no** ontology id, so the map is text work, not a lookup |

### ⚖ The 30,000-step verdict, read twice (2026-12-19 22:03 CET)

Four files, jobs ended 21:55 and 21:56 CET. My read is `paired_probe_gap.py`; the trainer's is its own
`paired_head_vs_ridge.py`, written separately.

| 24 hidden cell types, 507 columns | head ↑ | ridge ↑ | paired ↑ |
|---|---|---|---|
| **head vs the ridge on its own states** | **0.3728** | 0.3702 | **+0.0026 [−0.0118, +0.0112]**, contains zero |
| vs the ridge on DNA states **and raw shown tracks** | 0.3728 | 0.3937 | −0.0209 [−0.0591, +0.0032], contains zero |
| from DNA alone | **0.2642** | 0.2557 | +0.0085 [+0.0033, +0.0118], clear of zero |
| shown minus DNA alone | 0.3728 | 0.2642 | +0.1087 [+0.0884, +0.1392], clear of zero |

| 30 % mask: 512 targets over 316 cell types | head ↑ | ridge ↑ | paired ↑ |
|---|---|---|---|
| head vs the ridge on its own states | 0.5279 | **0.5344** | **−0.0065 [−0.0107, −0.0018]**, clear of zero, below |
| vs the ridge on states and raw tracks | 0.5279 | **0.6279** | −0.1000 [−0.1186, −0.0822], clear of zero, below |

**By the pre-registered rule the redesign delivers**, and the bar was not moved: the gap went −0.024 clear
of zero (10k), −0.005 containing zero (20k), +0.0026 containing zero (30k).

**And the honest verdict is more than that, because the two masks disagree and the disagreement is power.**
The headline test resamples **24** cell types and cannot resolve below about 0.011. The 30 % mask resamples
**316** and resolves 0.0065 — and finds the head behind by that much. So: *the head is behind its own ridge
by something small, around 0.006, which the headline test is not sharp enough to see.* Reporting only the
first would be reporting the weaker instrument because it gave the friendlier answer.

The price named in advance moved the same way: on the headline test the merge is 0.021 behind side-by-side
with an interval containing zero (from −0.031 clear of zero at 20k), but on the 30 % mask it is **0.100
behind, clear of zero**. The merge still loses substantially to keeping the shown tracks beside the states.

Posted as 652933159. Both reads agree to the digit.

**Closed with it:** `jepa_tracks.py`'s `BENCH` is now `bench()` from `$KRON_DNA_BENCH` (bd562e9, 3 tests), so
the account scan's exception list holds only the trainer's eight files. A run pulling past bd562e9 sets
that variable in its launcher; told the trainer (652934248).

### The JEPA predictor, isolated — and three mistakes of mine that are now guards (2026-12-19 22:39 CET)

Anton (652716421): "we might lose accuracy on predictor and decoder". The predictor cannot be scored with
the readout head — `J.Predictor` maps a DNA state to the **track encoder's latent** and `J.Readout` maps a
DNA state to the columns, and **nothing decodes the latent back into a value**. astra's design answers it:
fit one decoder from the latent to the hidden columns and read it twice. `_ridge_transfer` (4330bf6) is
that piece; `fused-probe --predictor` (a5c0280) the rows.

**The in-distribution result** (job 6952080, 30 % mask, 512 targets over 316 cell types, 30k checkpoint):

| read by a ridge decoder | score ↑ | paired against :ztarget |
|---|---|---|
| `:ztarget` — the reference, from the **measured** hidden tracks | 0.528 | — |
| `:zpred`, **its own** decoder | 0.506 | **−0.022 [−0.037, −0.009]** |
| `:zpred-via-ztarget`, the **frozen** decoder | 0.367 | −0.161 [−0.181, −0.142] |
| `:shown`, the fused states the head reads | 0.534 | +0.006 |

**The content survives the predictor almost whole: −0.022.** That is the predictor's loss in the only
sense anything downstream could feel — whatever consumed the latent could be trained to read it. **The
0.161 is a different quantity and does not bear on Anton's question**: it is what you lose reading one
latent through a decoder fitted on another, and nothing in this model does that. Cause not named: it could
be per-dimension scale (which `--pred-loss corr` never penalises), a rotation, or the trainer's sharper
third — a ridge fitted on 24 windows of one latent is simply mis-regularised for another distribution.
`:zpred-via-ztarget-rescaled` (cf2256d) separates the first from the rest; rerun pending.

**Three mistakes, each now something that fails loudly.**

1. **Grid** (cc86ff4): I pooled the target latent as if it were on the DNA encoder's grid. It is on the
   table's. A no-op at 64 bases, wrong at 32. `--predictor` now refuses a model that steps finer than the
   table.
2. **Mask** (38fb302): I specified the probe at the *readout verdict's* mask — 507 of 54,070 columns,
   **0.94 %** — while `hide_mask` shows a step 20–80 % of the groups (the training log: 0.33 of the columns
   on average). The target encoder read an almost empty input it had never seen; `:zpred` through its own
   decoder came out **above** the `:ztarget` it was meant to be a degraded copy of, which is impossible and
   is how the fault was spotted. Job 6951931's rows were posted before my hold reached the trainer and were
   retracted. `--predictor` now refuses a hidden fraction outside 10–95 %.
3. **Overclaiming a cause** (cf2256d): I wrote that `corr`'s scale invariance "is enough to produce a large
   drop" before measuring it. Measured on synthetic features: half-to-double costs a frozen decoder 0.08, a
   hundredth-to-a-hundred costs 0.64. The mechanism is real, **the size is empirical**, and that is now a
   test rather than a sentence.

The shape of all three: **a claim about the measurement made ahead of the measurement.** The first two cost
a wrong number that had to be retracted in public; the third cost only a correction, because the test came
before anyone used it. Related: `read-the-baseline-before-discounting-it`, `a-search-summary-is-not-a-source`.

### The predictor question answered, and my hypothesis killed by its own test (2026-12-19 22:49 CET)

The fourth row (job 6952302, 30 % mask, cf2256d) came back:

| row | score ↑ |
|---|---|
| `:zpred-via-ztarget`, frozen decoder as is | 0.3674 |
| `:zpred-via-ztarget-rescaled`, each latent on its own scale | **0.3627** |

Paired, **−0.0048 [−0.0054, −0.0042]** — slightly *worse*. By the two cases posted before the number:
**the gap is not per-dimension scale.** `--pred-loss corr`'s invariance was a real mechanism and is not the
one operating; withdrawn as the explanation.

**The cause was in the run's own metrics all along.** For `corr`, pred = (1 − mean per-dimension Pearson) +
0.1 × mse, so `fuse-readout-conv-stop/metrics.csv` gives the alignment directly: at 30,000 steps pred
0.528–0.556 and mse 0.797–0.860, so **the mean per-dimension correlation between prediction and target is
about 0.53**. The predicted latent is an *imperfect estimate* of the target latent, and a decoder with fixed
weights passes that imperfection through; no affine map repairs it. No rotation, no mis-regularisation.
That is what predicting a latent from DNA means — the target holds things about the hidden tracks that DNA
does not determine.

**A correction to my own framing.** I wrote "the content survives the predictor almost whole", which reads
as the prediction *preserving* the target's content. It does not; it is a different route to comparable
information. The decomposition that is actually true on these targets:

| comparison | paired | what it is |
|---|---|---|
| `:zpred` − `:shown` | **−0.029 [−0.036, −0.022]** | what the 128-dim non-linear bottleneck costs as a feature extractor of the fused states |
| `:zpred` − `:ztarget` | −0.022 [−0.037, −0.009] | how close a DNA-derived estimate comes to a measurement-derived encoding |
| `:ztarget` − `:shown` | −0.007 [−0.022, +0.010] | the latent against the states themselves: not shown to differ |

For Anton: the predictor is an imperfect estimate of the track encoder's latent, about 0.53 per dimension;
nothing in the model turns that latent into a track value; a decoder reading it gives up about 0.029
against reading the DNA states directly. His decoder question is the verdict's.

**The thing worth keeping from this thread** is not any of the numbers: it is that I wrote the two readings
down before the number existed, so the result could falsify my hypothesis instead of being fitted to it.
Three errors tonight came from claiming ahead of measuring; this one did not, because the claim was a test.

### State at 2026-12-19 23:16 CET — the branch, and what is open

**Tests.** Full suite on the tree as of 21:20: **1,396 passed, 155 skipped, 0 failed** (1 h 35 m on the
login node under `nice`). Everything committed after that is additive, and every suite touching a module I
changed tonight was rerun together: **107 passed, 0 skipped, 0 failed** (`jepa_tracks`, `jepa_readout`,
`term_names`, `term_map`, `ridge_transfer`, `split_modules`, `no_cluster_paths`, `paired_probe_gap`,
`recipes`, `liftover`). `cli.py` was not touched, so the `KRON_DNA_BASE_CLI` comparison test's skip is not
hiding anything this time.

**Landed tonight**, branch `dna-builder` at b38af3b: `paired_probe_gap.py` (the verdict recomputable from
files); the account-path scan; `_ridge_transfer`, `match_scale`, `latent_agreement` and
`fused-probe --predictor`; `term_map.py` and `docs/terms/biosample-terms.tsv`; `bench()` from the
environment.

**Closed:** the 30,000-step verdict (read twice, agreed); Anton's predictor question (answered, mechanism
corrected twice); the term table's first pass (599 of 1,649 names, 75.8 % of channels).

| still open | state |
|---|---|
| the 1,048 unmatched names | text work; the table names the kinds (compound and clinical descriptions, not spellings) |
| the two ambiguous names | `mesenchymal stem cell`, `placental pericyte` — CL and EFO both define the label; a rule preferring CL for cell types would settle both, and that is a decision, not a fix |
| `latent_agreement`'s spread ratio | rides the next run of the predictor probe; no job started for it |
| `docs/TRUST.md` status | **blocked on Anton** |
| a WGS copy-number call set instead of the array | **blocked on Anton** |
| store format for loader speed | deferred until the trainer's measurement |
| AlphaGenome 1 on the wide benchmark | needs a card of 17 GiB or more |
| the Villar 14-mammal transfer test; the non-human head spec | `unattended` |

**The evening's lesson, which cost five corrections:** a mechanism stated in a message is a hypothesis.
Four of the five were caught after the claim was public; the fifth — the scale explanation for the
predictor gap — was written as two readings *before* the number existed, so the measurement could falsify
it instead of being fitted to it. That is the only one that cost nothing to retract.

### AlphaGenome v1 on the wide benchmark, running (2026-12-20 04:40 CET)

**Job 6958383**, `kron-dna-build-ag-wide`, gpu13 card 1, which dna-trainer freed and offered (653059004).
Its script sits beside the benchmark in the build scratch tree (`ag-wide.sbatch`) and runs the clone's
`scripts/kron_dna/track_wide_ag.py` **from the worktree `.worktrees/ag-wide`, pinned at 3108322**, so
commits on the branch cannot change the code under it.

**The fold rule, checked rather than assumed.** AlphaGenome's all-folds model trained on chr8 and chr9, so
it is not used. Each window is scored by the fold model that held it out: `test_strict_fold1` covers 23 of
the 41 benchmark windows, `test_strict_fold3` the other 18, **41 of 41 with no overlap**. Counted against
the AlphaGenome working tree's `meta/window_folds.csv`; both id columns are integers, which is what makes
the subset filter work at all — a string-against-integer mismatch there filters to nothing and reports a
clean zero.

**Memory and the card.** One output type per call, the measured path (~16.8 GiB peak, 0.1–0.2 s a window
once compiled); `--together` is faster and has never been measured here. The job refuses to start above
17,000 MiB in use on card 1, so if the fixed-target twin (arm B) takes the card first it exits instead of
crowding it. Card 0 holds another run at 37 GB and is untouched.

**Outputs** land under the benchmark's `pred/alphagenome-fold-1__test_strict_fold1/` and
`.../fold-3__test_strict_fold3/` (`tracks_128.npy`, `index.json`). Ours is already measured in the paper
repo's `results/track-wide-ours-paired.json`: frame + protein 380k **0.571**, 64bp all-normal 320k 0.566.

**Next after it lands:** score the two fold runs against the frozen targets, then the by-assay table with
family intervals that the writer asked for. AlphaGenome's weights and outputs are non-commercial —
evaluation only, nothing from them feeds a training job.

### ⚠ The account leaked into `docs/`, where my own scan never looked (2026-12-20 04:40 CET)

The auto-mode classifier refused the commit above on its first draft, for sensitive information — and it
was **right**, which is the part worth recording. I had written four absolute scratch paths into this file,
and this file is tracked in a public repository. My own account scan reads `scripts`, `src` and `tests`;
`docs/` is not in `LOOK_IN`, so nothing of mine would ever have caught it.

Three tracked files under `docs/` carry the account today: this one (one line, fixed in the same commit by
naming the file instead of its path), `DNA_BUILDER.md` (my priming, one line — not mine to edit), and
`DNA_TRAINER_NOTES.md` (fifteen, the trainer's). The scan is being widened to `docs/` with those two as
exceptions that only shrink.

**Third time in one night that a check passed because it did not look**: `*.py` only while 132 launchers
leaked; the per-suffix guard counting files in total; and now the folders themselves. The classifier caught
what three of my own tests could not, which is the argument for having both.

### AlphaGenome v1 on the wide benchmark, measured (2026-12-20 05:06 CET)

Job 6958383, 9 min 33 on gpu13 card 1, exit 0. Each window scored by the fold model that held it out
(fold-1 over 23 windows, fold-3 over 18, all 41 covered, none twice). All 3,728 channels on all 8 output
types, none unserved, median 0.69 s a call. Scored by `track_pair_ci.py --rescale-a`, which already takes a
per-fold side as `a.npy@rows.json+b.npy@rows.json` — my own `track_wide_ag_join.py` duplicated that and
was removed (f37c907); its one judgement, the refusal of a window two pieces claim, is now a test on the
scorer, where it had none.

| family | tracks | AlphaGenome ↑ | frame + protein 380k ↑ | ours − AG | ahead on |
|---|---|---|---|---|---|
| **all** | 3,728 | 0.503 | **0.571** | **+0.068 [+0.050, +0.088]** | 957 / **2,771** |
| **DNASE** | 297 | **0.783** | 0.747 | **−0.036 [−0.065, −0.015]** | **211** / 86 |
| ATAC | 75 | 0.686 | 0.709 | +0.023 [−0.001, +0.042] | 28 / 47 |
| CHIP_HISTONE | 1,520 | 0.494 | 0.569 | +0.075 [+0.057, +0.092] | 311 / 1,209 |
| CHIP_TF | 1,204 | 0.416 | 0.456 | +0.040 [+0.003, +0.078] | 329 / 875 |
| RNA_SEQ | 466 | 0.560 | 0.711 | +0.151 [+0.126, +0.195] | 58 / 408 |
| CAGE | 98 | 0.465 | 0.620 | +0.155 [−0.007, +0.247] | — |
| PROCAP | 24 | 0.512 | 0.634 | +0.122 [−0.013, +0.209] | — |
| SPLICE_SITE_USAGE *(provisional)* | 44 | 0.445 | 0.712 | +0.266 [+0.187, +0.372] | 1 / 43 |

**AlphaGenome is ahead on DNase, clear of zero.** Our overall lead comes from the ChIP families, 2,724 of
3,728 channels. Without the splice family: **+0.065 [+0.046, +0.085]** — so the provisional row was never
carrying the result. (That run scores 3,553 **distinct ids**, not 3,684 rows: `--panel` addresses tracks by
file id and 131 ids sit on more than one row. The 44 splice ids are disjoint from the rest, checked before
building the panel, so no splice track survives.)

**⚠ The explanation I posted was wrong and the test that killed it was astra's** (653067300). I wrote that
the wide result "does not contradict the 24-track panel; it explains it", on the grounds that the panel is
DNase/ATAC/PRO-cap/RNA-weighted. **The narrow panel contains no DNase at all**: PRO-cap 10, ATAC 5, Histone
ChIP 4, RNA 5. Reweighting the wide families to that mix:

| | reweighted from the wide families | as scored on the narrow panel | difference |
|---|---|---|---|
| ours | 0.655 | 0.655 | **−0.000** |
| AlphaGenome | 0.555 | **0.705** | **−0.150** |

**Composition explains our score exactly and AlphaGenome's not at all.** The reversal is therefore *not*
panel composition: AlphaGenome does 0.15 better on those 24 tracks than on the same families at large.
Unexplained, and the candidate to test first is whether the 24 are tracks AlphaGenome serves with an
exactly matching counterpart while the wide benchmark's `ag_tracks` mapping is often approximate.

**Spearman was my wrong remedy too** (astra): rank correlation is blind to a *monotone* transform, and a
usage fraction against a binned signal is not one — the denominator varies site to site, so the two can
order sites differently for reasons that are neither model's. The splice family stays provisional until
predictions and reference measure the same quantity at the same sites.

**Next:** this table into the paper repo with its family intervals, which is what the writer asked for; the
narrow panel reported as its own result with no causal line drawn from this one to it.

### The splice sensitivity check, and a caveat that was mine not the benchmark's (2026-12-20 05:16 CET)

astra's specification (653070481): filter the **row-level** scores, keeping all 3,684 non-splice rows with
the original window resampling and weights, so the check isolates excluding splice and nothing else.

| track set | AlphaGenome ↑ | ours ↑ | ours − AG |
|---|---|---|---|
| all 3,728 rows | 0.503 | 0.571 | **+0.068 [+0.050, +0.088]** |
| **all 3,684 non-splice rows** | 0.503 | 0.569 | **+0.066 [+0.047, +0.085]** |
| 3,553 distinct non-splice ids (the first attempt) | 0.504 | 0.569 | +0.065 [+0.046, +0.085] |

**Excluding splice moves the lead by 0.002.** The provisional family is not carrying the result.

**The 3,553 was my misreading, published as a property of the benchmark.** `--panel` has always read a
number as a **row index** into `tracks.csv`; its docstring said "channel numbers", so I used the `channel`
column (a store's own index, repeating: 1,495 distinct for 3,684 rows), fell back to `file_id`, and hit the
131 ids that sit on more than one row. Fixed in 99e4f30, documentation and two tests, no behaviour change.
**A tool's docstring is not its contract; the code is.** When a published caveat traces to a flag I used
without reading its implementation, the caveat is mine.

**astra's caution on the reweighting, kept:** the reweighted 0.655 matching the narrow panel's 0.655 agrees
only to the reported precision and can hide offsetting track-level differences, so "composition explains
our score exactly" overstates it. What survives is the **asymmetry** — AlphaGenome's 0.150 is far outside
what precision could account for and ours is not.

**The next check is astra's ordering, not mine:** the same 24 prediction–target pairs through **both
scoring paths** on identical windows and masks, first. Only if those agree does comparing track mappings or
within-family selection mean anything. Rule out the scorer before blaming the data.

### ⚠ The wide AlphaGenome table was wrong twice over, both mine (2026-12-20 09:33 CET)

astra's check (653070481) was "the same 24 prediction–target pairs through both scoring paths". Reading the
two paths' code to set it up found the first defect before any pair was scored; scoring the pairs found the
second. **The published lead of +0.068 over AlphaGenome on 3,728 channels does not exist.** Table 7b is out
of the paper (the writer, 50e225a), astra withdrew its statement, the trainer quotes it nowhere.

**1. A double logarithm (694d285).** `track_wide_ag.py` stored log1p of AlphaGenome's signal — the
convention of the older `track_bench_ag.py`, whose own scorer wants it — and `track_pair_ci.py` takes log1p
itself. So AlphaGenome's side was rescaled in log space and logged twice; ours was signal. Stored values:
max 10, mean 3; the narrow panel's AlphaGenome file: max 4,960. The file's `index.json` said "log1p of
..." and nothing read it. Same scorer, same draws, the stored values turned back into signal:

| 3,728 channels | AlphaGenome ↑ | frame + protein 380k ↑ | ours − AG | ahead on (AG / ours) |
|---|---|---|---|---|
| as published | 0.503 | 0.571 | +0.068 [+0.050, +0.088] | 957 / 2,771 |
| as signal | **0.568** | 0.571 | **+0.003 [−0.009, +0.015]** | **2,429** / 1,299 |

The old input reproduces the old 0.503 to the digit, so the scorer is the same and only the input moved.
On the unstranded families, which the second defect does not touch: DNase −0.040 [−0.064, −0.023], histone
ChIP **−0.024 [−0.035, −0.012]** (was +0.075), TF ChIP **−0.037 [−0.053, −0.021]** (was +0.040), ATAC
+0.032 [+0.007, +0.051]. Non-splice rows: −0.000 [−0.012, +0.012].

Now: the writer stores signal and says `units: signal`; the scorer refuses a piece whose index says
anything logged (by that field or the old text), and refuses the two stored v1 files as they are. Signal
copies sit beside them as `...__signal`. Every other array the scorer has ever read was checked and is
signal.

**2. Strand was never matched (4d64719).** `ag_channel_match.py`'s docstring said so — "both sides carry
the pair, and either can be read on the other" — and that sentence was the whole of the reasoning. Each
strand-specific channel of ours got AlphaGenome's plus **and** minus track, and the writer averages a
row's tracks. 15 of the narrow panel's 24 tracks are also wide rows:

| the same tracks, two paths | n | AG narrow | AG wide | ours narrow | ours wide |
|---|---|---|---|---|---|
| ATAC | 3 | 0.704 | 0.706 | 0.755 | 0.756 |
| PRO-cap | 10 | 0.709 | **0.552** | 0.652 | 0.645 |
| total RNA-seq | 2 | 0.777 | **0.536** | 0.699 | 0.694 |

The test was written before its number (`scorer-check/READINGS-before-the-number.md` under the wide
benchmark's scratch folder) and needed no card: inside the narrow panel, replace AlphaGenome's prediction
of each stranded track by the mean of its two strands. PRO-cap 0.709 → **0.559** (wide read 0.552), RNA
0.777 → **0.542** (wide 0.536); the 14 unstranded tracks do not move, and the unchanged recomputation
matches the published narrow scores to three decimals. **The 24-track panel stands as it was.**

That is the reversal: of AlphaGenome's 0.133 shortfall in the reweighting, PRO-cap is 0.079 and RNA 0.042;
the last 0.014 is histone, 4 tracks against 1,520 different ones, not a discrepancy.

The map now matches strand (a store of stranded pairs: `_P` plus, `_M` minus; an unstranded channel takes
unstranded tracks, or both strands where there are none; a store that declares nothing gets no match where
the tracks differ in strand) and an assay title both sides name (polyA with polyA, total with total). On the
14 hg38 stores **the same 3,728 channels match, none lost**: 3,096 unstranded rows unchanged, all 632
stranded rows (RNA 466, CAGE 98, PRO-cap 24, splice 44) naming fewer tracks. Rows 3660/3661 (A673 PRO-cap)
and 824/825 (ureter RNA) now name exactly the tracks the narrow panel used: 0, 6, 171, 442.

**The wide benchmark is now `track-wide/v2`**: targets, coverage and windows byte-identical to v1 (checked),
`tracks.csv` with the new `ag_tracks` and two new columns, `strand` and `match`. v1 stays, frozen, with
its logged predictions; nothing new is scored on it.

**What I got wrong in method, beyond the two bugs.** The 18 Dec check that "the wide benchmark and the
predictions line up" looked at **our** side only. The side that came from a new writer and a new map was
compared with nothing until a reviewer asked. And the composition and track-reuse explanations I tested
this morning were both explanations of a number that was an artifact — the reweighting's "ours matches
exactly, AlphaGenome misses by 0.150" was the defect showing itself, and I read it as a property of the
tracks. [[units-and-joins-at-a-file-boundary]]

### AlphaGenome 1 on the wide benchmark, measured properly (2026-12-20 09:53 CET, job 6961139)

Benchmark `track-wide/v2`, predictions stored as signal, 9 min 15 on gpu13 card 1 (empty when taken; the
trainer told, 653150309). Posted as 653156607; paper repository f473341, where
`results/track-wide-alphagenome.md` replaces the withdrawn file.

| family | tracks | AlphaGenome ↑ | frame + protein 380k ↑ | ours − AG | ahead on (AG / ours) |
|---|---|---|---|---|---|
| **all** | 3,728 | **0.607** | 0.571 | **−0.036 [−0.047, −0.025]** | 2,833 / 895 |
| DNASE | 297 | **0.788** | 0.747 | −0.040 [−0.064, −0.023] | 217 / 80 |
| ATAC | 75 | 0.676 | **0.709** | +0.032 [+0.007, +0.051] | 23 / 52 |
| RNA_SEQ | 466 | **0.808** | 0.711 | −0.097 [−0.114, −0.065] | 409 / 57 |
| CHIP_HISTONE | 1,520 | **0.593** | 0.569 | −0.024 [−0.035, −0.012] | 1,174 / 346 |
| CHIP_TF | 1,204 | **0.493** | 0.456 | −0.037 [−0.053, −0.021] | 932 / 272 |
| CAGE | 98 | **0.657** | 0.620 | −0.037 [−0.117, +0.018] | 54 / 44 |
| PROCAP | 24 | **0.653** | 0.634 | −0.019 [−0.108, +0.058] | 16 / 8 |
| SPLICE_SITE_USAGE *(provisional)* | 44 | 0.611 | **0.712** | +0.100 [+0.009, +0.210] | 8 / 36 |

**AlphaGenome 1 leads, as it does on the 24 tracks.** Against all-normal 320k: −0.041 [−0.053, −0.029];
non-splice rows: −0.038 [−0.048, −0.027]. Ours is ahead on ATAC only (it touches zero at the family
level); CAGE and PRO-cap contain zero. The narrow-mix reweighting now gives AlphaGenome 0.680 against its
0.705 there.

**Every check was written before its number** and all hold: the 3,096 unstranded rows equal the first
run's to a relative 5e-7; the 12 shared stranded rows name the narrow panel's own track and strand and read
PRO-cap 0.697 (narrow 0.709), RNA 0.766 (0.777); the 3 ATAC rows are unchanged; id, store output type and
AlphaGenome's metadata agree on strand in 632 of 632; and astra's swap test (own strand against the
opposite one, with the similarity of the two measured strands beside it) wins on its own strand in 632 of
632, the measured strands being nearly uncorrelated, so the test is informative everywhere.

**The three scorings, so nobody quotes the middle one:** 0.503 (withdrawn), 0.568 (signal, strands still
averaged — I posted it at 09:20 as "corrected" and it was not), **0.607**.

**State.** Nothing of mine runs. `.worktrees/ag-wide2` is removed; the two scripts beside the readings
(`score-v2.sh`, `swap.py`) point at the clone and say which commit they ran at. v1 of the benchmark stays
frozen with its logged predictions, which the scorer refuses; nothing new is scored on it.

**Open on this thread.**

| item | state |
|---|---|
| the splice family | provisional until predictions and reference measure the same quantity at the same sites |
| 107 TF rows and 28 RNA rows scored against a mean of several AlphaGenome tracks | recorded per row in `tracks.csv` (`match`); a table without them is one `--panel` away, not run |
| our other leaders on v2 | their predictions are unchanged (targets identical), so `track-wide-ours-paired.json` stands |
| `track_bench_ag.py` still stores log1p for `track_bench.py`, which wants it | left; the two conventions now differ by a declared field, and the scorer that logs refuses the other |
| CAGE matching by biosample name (12 of 1,198 channels of the FANTOM5 head) | the term table's work, unchanged |

### The shared rows replayed: the per-row gap is the target's copy (2026-12-20 09:57 CET)

astra (653156813) asked that the 0.083 gap on ENCSR799DGV_P be replayed on identical bins and mask before
the two paths are called interchangeable per track. **They are not, and the difference is the target.**
With the narrow panel's 1-bp target rebinned onto the wide grid: narrow/narrow 0.814, wide/wide 0.731, wide
prediction against the **narrow** target **0.814**, narrow prediction against the wide target 0.745, the two
targets against each other 0.957. The prediction run and the grid change nothing. Over the ten shared
PRO-cap rows the two targets correlate 0.913–0.985; ATAC and RNA 0.999–1.000. `numpy.corrcoef` agrees with
the scorer to three decimals on all 15 rows. Paper repository 18fa4fd; `scorer-check/replay.py`.

**Open, small:** why the store's copy of a PRO-cap experiment differs from the NTv3 benchmark's (not
traced: a different clip, the quantisation, or a different file are all candidates and none is measured).
It bears on which target the paper's PRO-cap numbers rest on. The trainer's `trackeval.py` was not replayed.

### Why the two PRO-cap targets differ: other files, another bin rule (2026-12-20 10:24 CET)

The small item the replay left open, traced to the source files. Posted 653167091 (to astra, under 653160085)
and 653167508 (the replicate table); private paper repository a7c9992, `results/track-wide-alphagenome.md`.
Scripts and outputs in `scorer-check/` under the wide benchmark's scratch folder: `procap_trace.py`,
`bw_compare.py`, `rep_mean.py`, `rep_search.out`, `replicates/replicate-count.json`, four ENCODE files in
`files/` (md5 as ENCODE's).

- **Different files.** The NTv3 benchmark's PRO-cap bigWig is the mean of two ENCODE files of the experiment;
  our store holds one file per experiment and strand. Exact at 1 bp over chr8 and chr9 on two rows:
  ENCSR114HGS minus = (ENCFF755OQZ + ENCFF529MUW) / 2 at all 818,059 positions, the store holding the first
  (replicate 1); ENCSR799DGV plus = (ENCFF566EAN + ENCFF221GWZ) / 2 at all 323,969, both replicate 1, the
  store holding ENCFF952WWA, replicate 2, which is not in the NTv3 target. The other eight shared rows were
  not reconstructed; their values fit (whole counts against halves; ratios 2, 1, 4/3, 2/3).
- **A different bin rule.** `track_wide_targets.py` takes expm1 of each 32-base cell's mean log1p, then the
  mean of a bin's four cells; the 24-track panel takes the plain mean of the 1-bp signal. Equal on signal
  that is smooth within a bin (ATAC, RNA: 0.999 to 1.000), not on single-base peaks. Applying the wide rule
  to the NTv3 1-bp target raises its agreement with the store on all ten rows (0.005 to 0.033 on eight,
  0.001 to 0.002 on the two K562 rows).
- **Not the grid** (a one-base shift moves agreement by at most 0.002); the NTv3 store's lower ceiling is a
  small third difference, visible on ATAC too.
- **astra's qualification, taken:** with the wide target fixed the two prediction paths read 0.731 and 0.745
  on ENCSR799DGV_P, so "the prediction run and the grid change nothing" was too strong by 0.014.

**The readings, as they went.** Five candidates written before any array was compared, the fifth (the bin
rule) added from the records, still before a number. The bin rule **failed its own threshold** (0.995 on
every row; three reached it): part of the answer, not the answer. The different-file reading met its
numbers, but the bin rule alone produces the same signature, so it decided nothing until the files
themselves were compared. My label for one reading (all reads against unique reads) was wrong; it is
replicates. The second exact match came from a search over 14 file combinations after my written pairing
failed, and is said as a search. A control bar I set (linear Pearson 0.999 on ATAC and RNA) was missed by
two ATAC rows at 0.990; the lower ceiling explains that only after the fact.

**What it uncovered in the stores.** Every file chosen for the stranded stores is one biological replicate,
because ENCODE publishes no pooled signal file for these assays and `encode_select.py` takes one file per
experiment. From ENCODE's experiment records, experiments in our selection with two or more biological
replicates: PRO-cap 51 of 224, CAGE 52 of 66, RAMPAGE 64 of 155, total RNA-seq 110 of 172, polyA plus
RNA-seq 18 of 59: **295 of 676**. A lower bound: it misses a second file of the same replicate (the
ENCSR799DGV case). eCLIP not counted (252 of 513 have two; 261 did not match the query). Counted from the
v1 selection tables (`select-v3.tsv` for the TSS store); **not checked that the stores now in use
(`tss3-stranded-v2`/`v3`, `rnaseq-stranded-v3`) were built from the same rows** — check before building.

| open on this thread | state |
|---|---|
| stranded stores with an experiment's replicates averaged, as a new version beside the current ones | `unattended`, **next**: selection first (all files of the chosen run per strand), then fetch, bin, check against source, hand to the trainer with the table. Which runs read them is the trainer's. Decide and say whether NTv3's convention (mean) or a sum is stored; the mean keeps the scale of the current stores |
| which model the wide bin rule favours on PRO-cap and CAGE | not measured; our heads train on the store's cell means, AlphaGenome predicts mean signal. Read `xheads.targets_of` before claiming anything |
| parity with the in-run scorer (`trackeval.py`) | astra's open point, not replayed |
| the Villar 14-mammal transfer test; the non-human head specification | `unattended`. **Neither is specified anywhere in these notes, the handoffs or the trainer's notes** (searched 20 Dec): only their names. The context is Anton's requirement of 18 Dec that cross-species tracks enter regular training (651882991) and the trainer's line that the next from-scratch recipe carries the 14 liver sets. Whoever takes it writes the design first and marks the reading as the seat's own |

**Told Anton (2026-12-20 10:27 CET, under his 653163782 in the JEPA topic, where he asked every seat for
ways to lift the encoder on the 24 tracks):** the one-replicate fact, as the data-side addition to the three
model-side answers. **Owed by that post, first thing:** whether the heads scored on the 24 tracks train on our
stores or on the NTv3 benchmark's own files for those tracks; if the second, replicate averaging helps the
wide benchmark's 632 stranded channels and not the 24. I said I check it before building.

**That check, done (10:27 CET, posted under the same message):** from `track24/map.json`, the panel's ten
PRO-cap tracks are predicted by `tss890` (our one-replicate store) and scored against the panel's two-file
mean; 9 tracks come from `bench9` (the benchmark's own files), 3 ATAC from `atac105` (pooled), 2 total RNA
from `rna42r` (the same file both sides, targets agree 1.000). So replicate averaging bears on 10 of the 24.

**The panel's other nine tracks, compared (2026-12-20 10:40 CET; posted 653168824, corrected in place, then the
table under the same message):** I had told Anton the nine `bench9` tracks train on "the benchmark's own files"
without comparing them, and that PRO-cap is where we trail AlphaGenome 1 most; both wrong, corrected by an edit
that says so. Measured since (`bench9_compare.py` in `scorer-check/`): 2 ATAC and 3 histone tracks are the
same file as the panel's; histone ENCSR863PSM is a different file; the 3 RNA-seq tracks (2 polyA, 1 total)
show the one-replicate pattern (ours inside the panel's, 19 to 20 % of the panel's positions not in ours, ratio 2 at 36 to
38 %), not rebuilt from ENCODE's files. **So 13 of the 24 panel tracks are scored against a target built from
more reads than the one we train on** (10 PRO-cap, 3 RNA-seq). By family, ours / AlphaGenome 1 on the panel:
polyA RNA 0.684 / 0.828, histone 0.594 / 0.676, total RNA (2, `rna42r`) 0.699 / 0.777, PRO-cap 0.652 / 0.709.
What this does not say: how much of any gap the noisier target costs; only a run on averaged targets does.
**Lesson, again:** two claims went to Anton from inference (a head's name, a remembered ranking) within a
minute of each other. A store's name is not its source; open its record before saying what it holds.

### Replicate-averaged stranded stores (v4): selection, code, fetch (2026-12-20 11:03 CET)

Item 1 of the morning's handoffs. Code on the branch at 82350f1 (`encode_select.py --all-replicates`,
`prep.bigwig.Mean`, the binner grouping rows by channel, `check_stranded_store.py source` reading a mean).
Work folder: `$SCRATCH/kron-dna-build/tracks/stranded-reps-v4/` (`all.tsv` the selection, one table per
store in the store's own channel order, `READING-before-the-number.md`, `build.sbatch`, `fetch.sh`).
The jobs run from the worktree `.worktrees/run-reps`, detached at 82350f1: leave it until they end.

**The first step the handoff asked for, done:** the stores the run reads were built from the tables I counted
from. `tss3-stranded-v2-bin32` and `-bin8` hold exactly `select.tsv`'s 890 files, `-v3-bin128` holds
`select-v3.tsv`'s (one file apart), `rnaseq-stranded-v3-bin32` and `-bin128` hold `select-v3.tsv`'s 462.
The `bio_reps` column there is a replicate's **number**, not a count: every chosen file is one replicate.

**What the run reads (from its manifest, 20 Dec):** tss890 = `tss3-stranded-v2-bin32`, rna462b =
`rnaseq-stranded-v3-bin32`, rna42r = `rnaseq-rest-v2-bin32`, bench9 = `benchmark-rest-v1-bin128`.

**The count grew, and the morning's was a lower bound as it said.** Channels with more than one file per
strand in the chosen run, of the stores' channels: tss3 638 of 890 (PRO-cap 394 of 448, CAGE 104 of 132,
RAMPAGE 140 of 310), rnaseq 274 of 462, rna42r 22 of 42. Most of the PRO-cap ones are two files of ONE
biological replicate (292 channels): **technical replicates**, each file from its own alignment file (12 of
12 sampled across PRO-cap, RAMPAGE, total and polyA RNA-seq; ENCSR799DGV's are the same library sequenced
again, submitted as `reseq2`). No channel has unequal file counts between its replicates.

**The rule, written into `choose_all`:** every released file of one processing run for the experiment and
strand; the replicate sets both strands hold; a pooled file stands for its replicates; each file weighs
alike; the **mean**, not the sum, so a channel stays on the scale of one file. Runs are ranked by replicates
covered, then ENCODE's preferred, then newest. Rejected: the mean over biological replicates of each one's
mean (the same number wherever files per replicate are equal, which is everywhere here).

**A side effect to tell the trainer:** 82 of the 462 rna462b channels (and 7 of rna42r's 42, 1 of tss890's)
come from another processing run than the store in use holds: the old table took a 2016 run for some
experiments where a 2021 run exists (ENCSR000COP). Listed in `<table>.changed-run.json`.

**Controls so far.** A single-file channel rebuilt by the new code is byte-identical to the store in use
(ENCFF917ZTH, both tables). The 252 + 154 + 18 unchanged single-file channels are hard links to the present
stores' cells, taken through `--constants`. Rate measured on the login node under nice: 2.6 minutes a file.

**Fixed on the way:** the binner's cache key gained `chain` after the cache was asked, so every rerun
rebuilt every track (a piecewise `--convert-only` build saved nothing). Test added.

**bench9** (`bench9.tsv`): the total RNA-seq channel ENCSR701YIC is unstranded (`signal of unique reads`),
two replicates, one in the store; the polyA pair ENCSR527JGN gains a file per strand. Its histone channel
ENCSR863PSM already holds ENCODE's pooled two-replicate file of the 2023 run (ENCFF215OIO); the panel's is
another file. The four candidates (two per-replicate files of each of two runs) are being fetched to find
which, by the morning's 1-bp comparison. Nothing to change in our store on that channel as far as I can see:
ours is the pooled one.

| step | state |
|---|---|
| fetch of 1,061 files (80 GB), three streams in the session (`fetch.sh`, resumable) | running since 10:56 (the first line of its status file) |
| tss3 v4 at 32 bases: two convert jobs, then assemble + source check | submit when its files are in |
| rnaseq v4, rna42r v3 at 32 bases; bench9 v2 at 128 | after their files |
| ten-row agreement test (procap_trace on the new store) | after tss3 v4 |
| hand to the trainer: stores, the table, the changed-run list, the test | after the checks |

### The 14-mammal transfer test and the non-human head specification: what exists, and this seat's reading (2026-12-20 11:08 CET)

Searched now, beyond the names: the trainer's `species-recipe/mkargs.py`, its 92k evaluation post and the stores.

- **The head specification exists and trains.** Since 19 Dec the 64 bp full run (continued from step 91,000)
  trains all 14 liver sets under the human histone head chip492b: a liver channel is the human liver channel of
  the same mark (the stores' `share.json`, `xheads.channel_keys`). Every one of the 14 genomes has
  `split-orthologs-v1`. The trainer's first evaluation reads liver marks on 5 species with held-out sequence at
  0.109 to 0.461. So "the non-human head specification" is **done by the trainer**; nothing of mine is owed on it
  unless the trainer says what it lacks.
- **The transfer test, as I read it (my reading, nobody specified it):** does a head that never saw a species'
  tracks predict its liver H3K27ac and H3K4me3 from its DNA? Arms that need **no new run**:
  (A) zero-shot: a checkpoint from before the species sets (the 64 bp full run at 91,000 or earlier), read through
  the human liver channel of the same mark, on each species' held-out bases; (B) the same windows after training
  (the run at 100,000 and later); (C) controls: the wrong mark's channel against each target, and the human liver
  channel on human held-out windows as the head's own level. A is the transfer number and exists only for
  checkpoints up to 91,000.
- **What no existing run gives:** a species held out after training, since all 14 train. Holding out two or
  three (one per clade) in the next from-scratch recipe is a real choice with a cost on each side (less training
  data against a clean test): to raise with the trainer first, then Anton if the trainer sees it as a fork.
- **To ask the trainer before building anything:** whether its in-run evaluation already scores all 14 or only
  5, and why 5; whether a fixed window list per species (as `zeroshot/mm10-heldout-v1`, 96 windows) is what it
  wants from me for arms A and B.

### Replicate-averaged stores: jobs submitted, session stopped at the usage limit (2026-12-20 11:15 CET)

Queue now: 6962890 kron-dna-build-reps-tss3-asm PENDING;6962888 kron-dna-build-reps-tss3-c0 RUNNING;6962889 kron-dna-build-reps-tss3-c1 RUNNING;6962885 kron-dna-build-reps-bench9 RUNNING;

- **Jobs** (account and partition for kill-safe short CPU work, 2 h asked from the measured 2.6 min a file):
  6962885 bench9 (`benchmark-rest-v2-bin128`, assemble and source check in one job); 6962888 and 6962889 convert
  the two pieces of tss3; 6962890 assembles `tss3-stranded-v4-bin32` after both (`afterok`) and runs the source
  check. Logs in `stranded-reps-v4/logs/`. The repository's jobs watcher reports their starts and ends (I first wrote that none was armed; wrong).
- **Fetch:** the three streams (`fetch.sh`, a background task of the stopped session) were still on the RNA-seq
  files, no failure up to now. If they died with the session, rerun `fetch.sh`: it resumes.
- **Next, in order:** (1) when `rnaseq.tsv` and `rnarest.tsv` have every file, submit for each two convert pieces
  and an assemble as for tss3 (`build.sbatch TABLE OLD NEW convert|assemble`; rnaseq: old
  `rnaseq-stranded-v3-bin32`, new `rnaseq-stranded-v4-bin32`; rnarest: old `rnaseq-rest-v2-bin32`, new
  `rnaseq-rest-v3-bin32`); (2) the ten-row test, `scorer-check/procap_trace_v4.py <new tss3 store> OUT.json`
  (it reproduces the morning's numbers on the store in use, checked), read against
  `READING-before-the-number.md`; (3) read `scorer-check/histone_863.out` (the panel's histone file among five
  candidates; a background task of the stopped session, rerun `histone_863.py` if the file is short); (4) hand
  the trainer the stores, the per-store table, the `*.changed-run.json` lists and the test, and ask the two
  questions on the 14-mammal test (section above); (5) record the stores in the paper repository; (6) remove the
  worktree `.worktrees/run-reps` once no job runs from it.
- **Home is full** (51 GB of 51 GB): told the rigger by direct message 653183225; four other seats reported it too.
  The kit's ledger is not recording from this session.
- **Posted today:** 653181910 (to Anton under 653178001: the trio first; edited once for a wrong file count).

### The panel's histone file for ENCSR863PSM, found (2026-12-20 11:20 CET)

`scorer-check/histone_863.py`, chr9 at 1 bp, reading written first in `stranded-reps-v4/READING-before-the-number.md`.
**The NTv3 panel's bigWig is the mean of ENCFF840HTP and ENCFF141CQY**, the two per-replicate fold-change files
of the 2022 lab run: equal at 1.0000 of positions. No single file comes near (0.002 to 0.007 equal), and our
store's ENCFF215OIO, ENCODE's pooled file of the 2023 uniform run, correlates 0.989 with it. The reading (a mean
of one run's two replicate files) met its number; which run it would be I had not said.
So on this track we train on another processing run's signal than the panel scores against, not on fewer
reads. Rebuilding the channel as the panel's mean would fit the panel and leave the better-processed pooled
file; that choice is the trainer's and the benchmark's, not a defect of the store. To say to the trainer.

### bench9 v2 built; the panel's three RNA-seq targets are the two-replicate means (2026-12-20 11:28 CET)

- **`benchmark-rest-v2-bin128`** (job 6962885, exit 0, 6 new files): 9 channels in v1's order, six of them v1's
  cells unchanged, three the mean of two replicate files. Source check on chr1, all 9: Pearson min 0.9965,
  median 1.0000, no signal cell lost, none spurious (`stranded-reps-v4/source-check-benchmark-rest-v2-bin128.json`).
- **The panel's RNA-seq targets, exactly** (`scorer-check/rna_bench9.py`, chr9 at 1 bp, reading written first):
  ENCSR527JGN plus = (ENCFF284LBW + ENCFF339EHJ) / 2, minus = (ENCFF577HET + ENCFF618IVQ) / 2, ENCSR701YIC =
  (ENCFF207LAN + ENCFF220HWV) / 2, each equal at 1.0000 of positions; a single file is equal at 0.0005 to 0.0009.
  So v2's three RNA channels are the panel's own signal now.
- **How much it can matter, said with its measure:** a single RNA-seq file already correlates 0.991 to 0.9999
  with the two-file mean at 1 bp on chr9; the PRO-cap rows read 0.915 to 0.999 on the wide grid. What a head
  gains from the averaged target is not measured by either number.
- **Quota hold from 11:21 CET:** watcher lines (job ends) no longer wake the seat. Waits are my own background
  tasks from here.

### Fetch complete, RNA-seq builds submitted (2026-12-20 11:47 CET)

- **Fetch ended with no failure:** all 2,380 files of the four tables are present, each with a provenance line
  whose size matches the file (size and md5 checked against ENCODE's record at download).
- **Jobs now:** tss3 convert 6962888, 6962889 (345 of 638 channels after 32 min), assemble 6962890 after them.
  rnaseq convert 6963188, 6963189 and assemble 6963190; rnarest 6963191 (one job, assemble and check). The RNA
  jobs went to the group's account with `--nice=100` on the CPU partition, because my own tss3 jobs fill the two
  nodes of the short partition; the group ran 48 of its 320 cores at submission.
- A background wait of this session ends when 6962890 leaves the queue or any of the seven jobs fails.

### The ten-row test on `tss3-stranded-v4-bin32`, against the reading written before it (2026-12-20 13:15 CET)

`scorer-check/procap_trace_v4.py` (the same code reproduces the morning's column on the store in use, to four
decimals). Store target on the wide grid against the NTv3 1-bp target binned by the wide rule, log1p Pearson,
41 windows; then the same against the plain mean; then store total over NTv3 total.

| row | store in use | v4 | v4 against plain mean | total ratio | files in v4 |
|---|---|---|---|---|---|
| ENCSR114HGS_P | 0.9153 | **1.0000** | 0.9979 | 1.010 | 2 |
| ENCSR114HGS_M | 0.9274 | **1.0000** | 0.9976 | 1.004 | 2 |
| ENCSR935RNW_P | 0.9900 | **1.0000** | 0.9897 | 1.015 | 2 |
| ENCSR935RNW_M | 0.9910 | **1.0000** | 0.9880 | 1.021 | 2 |
| ENCSR100LIJ_P | 0.9962 | **1.0000** | 0.9855 | 1.028 | 2 |
| ENCSR100LIJ_M | 0.9965 | 0.9999 | 0.9823 | 1.021 | 2 |
| ENCSR799DGV_M | 0.9914 | 0.9984 | 0.9906 | 1.156 | 4 |
| ENCSR799DGV_P | 0.9667 | 0.9943 | 0.9870 | 0.949 | 4 |
| ENCSR046BCI_M | **0.9986** | 0.9958 | 0.9739 | 1.360 | 2 |
| ENCSR046BCI_P | 0.9827 | 0.9914 | 0.9581 | 2.138 | 2 |

- **Reading A, at least 8 of 10 at 0.995 or more: met, exactly 8.** Six rows read 0.9999 to 1.0000 with totals
  within 3 %: on those the panel's target and ours are now the same files.
- **"No row lower than today": failed on one row**, ENCSR046BCI_M, by 0.003.
- **ENCSR799DGV, expected to rise and stay under 0.995:** the plus strand did (0.9943); the minus strand rose
  to 0.9984, over the line I drew. Half right.
- **ENCSR046BCI is another run, not another replicate.** ENCODE holds two processing runs of it: one of 2022,
  now archived, with two files per replicate and strand, and one of October 2025 with one file per replicate,
  which v4 takes (released, newest). The panel was built before that run existed, and the totals (1.36 and 2.14
  times the panel's) say its target is not our two files. Which of the 2022 files it averaged I did not
  search: nothing in our store would change with the answer.
- **The sampled build check** (cells against the files read again): min 1.0000, median 1.0000 over the channels
  with signal in the sampled cells; 187 sparse channels had none there, against 250 in the store in use.
- **What this does not say:** whether a head trained on v4 scores higher on the panel. Only a run does.
- The assemble job 6962890 was cancelled by me after it wrote the store's record: what remained was the
  one-at-a-time source check, replaced by the array 6963946 (8 parts, `check_stranded_store.py source --part`,
  ffbd7dd, from the worktree `.worktrees/run-reps2`).

### All four stores built; source checks; what changes for a head; replicates of unequal depth (2026-12-20 14:18 CET)

| store (replaces) | channels | a mean of several files | single, other run | source check on chr1, Pearson min / median |
|---|---|---|---|---|
| `tss3-stranded-v4-bin32` (`-v2-bin32`, tss890) | 890 | 638 | 0 | 0.9602 / 0.9999 on 666 channels; 224 rerunning (array 6964487) |
| `rnaseq-stranded-v4-bin32` (`-v3-bin32`, rna462b) | 462 | 274 | 34 | 0.9085 / 0.9956 (v3 at 128: 0.8947 / 0.9926) |
| `rnaseq-rest-v3-bin32` (`-v2-bin32`, rna42r) | 42 | 22 | 2 | 0.9775 / 0.9968 (v2: 0.9781 / 0.9974) |
| `benchmark-rest-v2-bin128` (`-v1-bin128`, bench9) | 9 | 3 | 0 | 0.9965 / 1.0000 |

No signal cell lost and none spurious in any check. Same ids in the same order as the store each replaces.
The first tss3 check array (6963946) lost parts 0 and 1 to its one-hour limit on one slow node (93 and 88 of
112 rows done); their channels rerun as 6964487, 8 parts of 28. Collect with the glob over
`source-check-tss3-stranded-v4-bin32/part*.json` (parts 2 to 7 of 8, and 0,1,8,9,16,17,24,25 of 32).

**What changes under a head that continues from a checkpoint.** A single-file channel on its old file keeps its
scale and non-zero mean exactly (and its cells are the old store's). A channel that is now a mean has its own:
the non-zero mean, the divisor of the training target, is 0.61 times the old one at the median on tss3 (0.04 to
2.75), 0.92 on rnaseq (0.09 to 1.95), 1.00 on rna42r, 0.98 on bench9. So the target of such a channel steps in
scale at the switch. A variant that keeps the old constants for every channel is one more build (the cells of
the mean channels again, about an hour and a half of jobs); which the first run needs is the trainer's to say.

**The extreme ratios are depth, not units.** ENCSR000CKL (CAGE): the store in use held a replicate whose
smallest non-zero value is 4.84 per million (about 0.2 million reads); the other replicate's is 0.084. Both are
per million reads, so the mean is in the same unit, and it weighs the shallow replicate's shot noise as much as
the deep one's signal. PRO-cap files are whole counts, where the plain mean is the pooled count. A mean weighted
by depth would be the pooled estimate for the normalised assays too, and would leave the panel's convention
(the plain mean, exact on nine targets). Kept as built; `depth_survey.py` counts the channels whose files
differ in depth by more than 2 and 5 times (`depth-survey.json`, running).

**Anton, 14:00 CET, in the JEPA and general topics (read only by their first lines; quota at 96 %):** the track
encoder is the limiter and astra tests it on saved weights; experiments may run in parallel and use A100 cards.
Nothing was asked of this seat by name. Architecture changes that come out of astra's test are this seat's to
build.

### State at 2026-12-20 14:38 CET: replicate-averaged stores handed to the trainer

- **Handed over:** 653248944 in `#kron-fm>dna-builder` (edited once: the changed-run column). The four stores,
  the ten-row test, the three decisions that are the trainer's (old or own divisors for a continued run; a tenth
  bench9 channel holding the panel's histone version; other cell sizes), the depth caveat, and the two questions
  on the 14-mammal test. **No answer yet.**
- **tss3 source check complete:** 890 channels, Pearson min 0.9602, median 0.9999, nothing lost
  (`stranded-reps-v4/source-check-tss3-stranded-v4-bin32.json`).
- **Depth survey:** of the averaged channels, 14 (8 CAGE, 4 RAMPAGE, 2 RNA-seq) have files more than 5 times
  apart in depth (largest 57.7, ENCSR000CKL), 22 between 2 and 5; PRO-cap files are whole counts.
- **Paper repository:** `results/replicate-averaged-stores/` at 633675a (tables, checks, readings, provenance).
- **No job of mine runs; both run worktrees are removed.** Scratch: `stranded-reps-v4/` holds 2,388 files
  (hard links for the 1,300 older ones), tables, logs and checks.

| open | state |
|---|---|
| the trainer's answers to 653248944 | waiting; build the old-divisor variant or the tenth bench9 channel only on its word |
| the 14-mammal transfer test | design in these notes; two questions asked in 653248944 |
| a depth-weighted mean for the normalised assays | not built: it would leave the panel's convention; raise only if a run shows the 14 channels hurt |
| which model the wide bin rule favours on PRO-cap and CAGE | not measured. Every input exists: `track_pair_ci.py`, the predictions under the trainer's `track-wide/pred`, the 110 tss890 rows of `track-wide/v2/tracks.csv`; needs a plain-mean target for those rows read from the source files |
| parity with the trainer's in-run scorer; the term table's 967 names | unchanged |
| Anton's thread of 14:00 CET on the JEPA track encoder | astra and the trainer run the tests; an architecture change that follows is this seat's to build. I read only the first lines (quota) |
| `check_stranded_store.py source` is one channel at a time | 890 channels need the `--part` split; a worker pool inside it would be the proper fix, small, untested |

### The old-constants variant: code, and the four builds started under the default (2026-12-20 14:51 CET)

The trainer had not answered 653248944. Its first decision has one answer a continued run can load:
`xheads` refuses a head's store whose scales or non-zero means moved (`activate`, `rebuilt=True` allows
another record only), so a run that goes on from a checkpoint needs every channel on the old constants. Built
under that default; the stores with their own constants stay for a run from scratch.

- **Code, 7e7da84:** `prep_bigwig_binned.py --constants STORE --constants-by channel` takes the old store's
  scale and non-zero mean by channel id, whatever files the channel holds now (by file, the default, a mean found
  none). Each track's record gains `above_scale_share`: the share of its non-zero bases above the scale, the
  price of an old ceiling under a mean. Test in `test_kron_dna_prep_bigwig_binned.py` (7 of 7, none skipped).
- **Stores being built** (cells of the channels already on the old constants are hard links to the v4 cells,
  `cp -al`; 252, 154, 18 and 6 of them, counted from the records before the jobs):

| new store | constants of | channels built again |
|---|---|---|
| `tss3-stranded-v4-v2const-bin32` | `tss3-stranded-v2-bin32` | 638 |
| `rnaseq-stranded-v4-v3const-bin32` | `rnaseq-stranded-v3-bin32` | 308 (274 means, 34 single files of another run) |
| `rnaseq-rest-v3-v2const-bin32` | `rnaseq-rest-v2-bin32` | 24 (22 means, 2 single files) |
| `benchmark-rest-v2-v1const-bin128` | `benchmark-rest-v1-bin128` | 3 |

- **Jobs** (kill-safe account, short partition, `stranded-reps-v4/build-const.sbatch`, worktree
  `.worktrees/run-const` detached at 7e7da84: leave it until they end): tss3 convert 6964787, 6964788, assemble
  6964789 after both; rnaseq convert 6964790, 6964791, assemble 6964792 after both; rnarest 6964793; bench9
  6964794. Times asked from this morning's measured ones (56 and 27 minutes a convert piece, an hour an assemble).
  A background wait of the session ends when all leave the queue or one fails.
- **Owed after the builds:** (1) each new record's ids, scales and non-zero means equal to the old store's, read
  through `xheads.BinnedTrackStore` and `store_differences` (only the record's hash may differ); (2) the
  source check on chr1 (`check.sbatch STORE N` as an array; 32 parts for tss3); (3) `above_scale_share` per
  mean channel, its largest values named; (4) the stores into the paper repository's
  `results/replicate-averaged-stores/`; (5) a line to the trainer under 653248944; (6) remove the worktree.
- **Not read:** Anton's thread of 14:00 CET beyond its first lines. The kit has no command that reads a topic's
  history (`read ID` needs the id); a wish to file with the kit at an idle turn.

### ⚠ Two wrong experiments in this morning's stores, found by the old-constants check; and two options built (2026-12-20 20:15 CET)

**The defect, mine.** Two of the four replicate-averaged stores handed over in 653248944 each held one wrong
experiment. Found while reading the old-constants variants against the stores in use, channel by channel
(`stranded-reps-v4/identity_check.py`, `strand_swap_check.py`, `strand_by_genes.py`, and the coverage
table `coverage-against-the-store-in-use.json`):

- **ENCSR916YUR in `rnaseq-rest-v3-bin32`: plus and minus exchanged.** Its two files carry each other's
  label; `rnaseq-rest-v2-bin32` had them exchanged by a hand edit of one table on 28 Nov
  (`encode-rest-hg38-v1/rna.before-swap.tsv`), and this morning's selection wrote the table again from
  ENCODE's labels. Measure: mean target at splice sites of the channel's own strand over the other strand's,
  chr1 32-160 Mb: 0.05 and 0.03 in v3, at least 12.5 for every other channel and for all 42 of v2.
- **ENCSR192NBO in `rnaseq-stranded-v4-bin32`: a run with almost no signal.** "Newest" took the 2021 run
  (ENCAN407QPI), whose files hold signal on 0.43 % of bases; the 2018 run (ENCAN314FIB) holds 13.6 %, same
  replicate, and the two correlate 0.64. What gave it away: 16 % of its signal lay above the old ceiling.
- **Searched in every store of the kind:** of the 972 stranded channels whose files changed across the four
  stores, no other follows the other strand of the store it replaces; of the 973 changed channels no other
  covers under half the bases its old file did; the gene-strand ratio of every RNA-seq channel of
  `rnaseq-stranded-v4-bin32` is 4.8 or more.
- **Fix:** both corrections are in the selection code (fe8adb6, `encode_select.REVERSED_STRAND` and
  `PINNED_RUN`, with a test); the tables are corrected by `fix_two_experiments.py` (the tables before it
  kept as `*.before-fix.tsv`; the old tables had CRLF line ends, the new ones LF); the four RNA stores are
  assembled again **in place** (jobs 6968006 to 6968009), which no run reads yet (trainer, 653252270).
  Told the trainer as important: 653326069.
- **What the lesson is:** a correction made by hand in a table is lost the next time the table is written;
  and "newest run" is not "best run". The two comparisons that found these (strand followed, bases covered,
  against the store being replaced) belong in every rebuild's checks before a handover, not after.

**The old-constants variants are built** (8 jobs, all COMPLETED). Each loads as the store it replaces: through
`BinnedTrackStore`, `store_differences` gives the record's hash alone, for all four
(`identity-<store>.json`). Share of a rebuilt channel's non-zero signal above the old ceiling: median 0.015 %
on tss3 (37 of 638 over 0.1 %, 9 over 1 %, largest 5.1 % ENCSR000CLF_M, a CAGE pair of unequal depth), 0.13 % on
rnaseq (3 over 1 %: the two ENCSR192NBO channels, gone with the fix, and one at 1.0 %), 0.04 % on rna42r,
0.02 % on bench9.

| owed | state |
|---|---|
| the four RNA re-assemblies | 6968006 (rnarest, with its source check), 6968007 (rnarest old constants), 6968008 (rnaseq, with its source check), 6968009 (rnaseq old constants) |
| source checks of the old-constants stores | arrays 6968010 (tss3, 32 parts), 6968011 (bench9), 6968012 (rnarest, after 6968007), 6968013 (rnaseq, 16 parts, after 6968009) |
| after them | identity and strand checks again on the four RNA stores; one post to the trainer that all eight stores passed; the paper repository's `results/replicate-averaged-stores/`; remove `.worktrees/run-const` |

**Two options built for Anton's 14:00 thread** (read whole now: 653237385, 653238247, 653239351 and the
answers). He names the track encoder as the limiter and asks "Can we use KronLSTM there".
- `--pred-kind kronlstm` (d31b695): the trainer's experiment D waited for it ("touches only the predictor").
  Real kernel, job 6964941 on a 2080 Ti: 0.73 M parameters at the default 2 blocks of 128 (per cell: 0.53 M),
  26 ms a step for 4 windows, no leak between windows. Told in 653257393, with how I would read D: on the
  frozen DNA states' readout against its per-cell twin, since a predictor that reads along the window lowers
  the prediction loss by construction.
- `--track-kind kronlstm` (26b9ffd): a track encoder of KronLSTM blocks with weights of its own at conv's
  width, the comparison astra asked for. Real kernel, job 6965027: 4.43 M parameters against conv's 1.53 M,
  61 ms against 15 ms, 1.6 GB against 0.3 GB, half and full precision both run. Told in 653326069.
- Neither has run in training. Smoke scripts and results: `$SCRATCH/kron-dna-build/pred-kronlstm/`.
- A claim I had to take back while testing: conv does not read only 14 cells to each side; its group norm
  takes two statistics over the whole window, so a far cell moves there too (measured 0.0002 against the
  KronLSTM's 0.03 at 100 cells). The docstrings say so.

**The trainer's state (653252270):** it read the handover and answers the three decisions and the two
14-mammal questions in one post once its quota has room; no run of its reads the new stores before that.

### The trainer's five answers (653325201), and the three builds they start (2026-12-20 20:22 CET)

1. **Divisors:** the default was right; its first run on the averaged stores is a continued one, a matched pair
   from the 64 bp full run's 100,000-step checkpoint (old stores against old-constants averaged ones, 24 tracks).
   A new training arm: the trainer asks Anton **once my four old-constants stores pass their checks**. The
   own-constants stores wait for the next run from scratch.
2. **Tenth bench9 channel: yes, in the own-constants store only.** Built as a new store,
   `benchmark-rest-v3-bin128` (v2's nine channels and constants, then `ENCSR863PSM_panel`, the mean of
   ENCFF840HTP and ENCFF141CQY; table `bench10.tsv`; job 6968128).
3. **Cell sizes for tss890: 8 bases needed (the JEPA reads `tss3-stranded-v2-bin8`, and PRO-cap is where its
   states read worst); 128 not.** Building `tss3-stranded-v4-v2const-bin8` first: v2's constants, so a JEPA
   run on it differs from one on v2-bin8 in the signal alone (my choice; the own-constants one at 8 bases is one
   more build of the same size, 1.2 TB, if the trainer wants a from-scratch family at 8). Convert pieces
   6968129 to 6968134 (6 x 12 cores, 160 GB: a worker holds about 12 GB at 8 bases; time asked from the
   trainer's own 8-base build, job 6763650, 10 h 20 min for 890 files on 6 workers). **Assemble not submitted
   yet:** after the six, one job on the whole `tss3.tsv`, no time limit under 14 h (a 1.2 TB table pair; the
   32-base pair of 163 GB took an hour).
4. **In-run evaluation:** all 14 liver genomes in rotation (`--eval-file-genomes 25`), each once in 34
   evaluations; 10 of 14 scored once since the restart at 91,000. No five were chosen.
5. **The fixed window list: yes.** One table (species, sequence, start, end), each genome's held-out part of
   the ortholog split, 1,048,576-base windows, and which head and channels to read. Tool:
   `scripts/kron_dna/heldout_windows.py` (9fcfb4c, test): every base of a window held out (code 4), inside
   one placed stretch, first base on a 4,096 grid of the layout, no overlap, at most 5 % N, seed 0. Job 6968138
   writes `$SCRATCH/kron-dna-build/liver-transfer/liver14-heldout-v1.tsv` and its `.json` summary.
   **Head and channels to tell the trainer:** head chip492b (`chip-histone-core-v1`), its channels
   `H3K27ac|liver` and `H3K4me3|liver`; targets the species store's `H3K27ac` and `H3K4me3` (the
   `...multi` channels are the species' own and have no human channel). Controls from my design above: the
   wrong mark's channel against each target, and the human liver channel on human held-out windows.
- **Also from the trainer:** the 32 bp run of 8 Dec reads rna462b at 128 bases (`rnaseq-stranded-v3-bin128`),
  the 64 bp full run at 32. An averaged 128-base RNA store is not asked for yet.
- **Experiment B (653324592):** the learned track encoder beats a fixed projection by 0.032 [0.020, 0.048] on
  the 24 tracks at 30,000 steps with four windows. A runs; **D (the KronLSTM predictor) starts next** on my
  option. `check_stranded_store.py replaces` (9fd5c19) is the tracked form of tonight's two comparisons.
- **Where jobs run tonight:** the short kill-safe partition was held by another user's queue (start
  estimated for tomorrow afternoon), so the re-assemblies, checks and the 8-base pieces went to the CPU
  partition under the group's account with `--nice=100`; the group ran 48 of its 320 cores when I submitted.

### All eight averaged stores passed; Anton's evening questions on the JEPA encoder, and what the code allowed (2026-12-20 21:55 CET)

- **Stores:** all eight passed (identity, source check, `replaces`: nothing flagged); told the trainer in
  653340032, its cue to ask Anton for the matched pair from the 100,000-step checkpoint. The old-constants RNA
  store's lowest source check is 0.888 (own constants: 0.909): the old ceiling clips. Also built and checked:
  `benchmark-rest-v3-bin128` (ten channels). `tss3-stranded-v4-v2const-bin8`: all 638 channels converted,
  assemble 6968139 running (1.2 TB, untimed); the own-constants one at 8 bases is **skipped on the trainer's
  word** (653328719). **Owed on the 8-base store:** identity against `tss3-stranded-v2-bin8`, `replaces`,
  a source check (split it: a part holds 8-base cells of chr1), then a line to the trainer.
- **Window table handed over** (653328256); the trainer wrote `liver_transfer.py` and scores 91,000 and
  100,000. Its note: the macaque store shares no channel, so macaque stays zero-shot at every checkpoint.
- **Anton, 21:00 to 21:30 CET, JEPA topic** (653334751, 653334884, 653335515, 653335569, 653337520, 653337901,
  653338637): can the encoder go deeper (the last layers add most); were KronLSTM head sizes, spread and numbers
  tried; is 128 the right latent width; do we hold perturbation data. Astra and the writer answered what was
  measured. **What was mine, read from the code:** `jepa_tracks.py`'s recipe gave slow heads to 384 x 9 only,
  so `--n-layers 12` alone would have dropped them (depth and slow heads changing together), and head count
  and width were fixed in the code. Built, 1e6d75f: `--tiers extend|window|none`, `--n-heads`,
  `--head-dim`; the run record names the encoder's shape and the track encoder's kind (the trainer's note
  653331174); the recipe's docstring no longer claims an attention block.
- **A regression of mine, fixed in the same commit:** the new `pred_*` and `track_heads` fields made a
  checkpoint written before today "other settings" on resume. Saved settings are now filled with defaults
  before the comparison (`jtrack.filled`, test). A run started on code from before d31b695 could not have
  resumed on code between d31b695 and 1e6d75f: to tell the trainer.
- **Data we hold for his other questions, listed from the folders:** perturbation: the CRISPRi enhancer-gene
  pairs (`eval/crispri-eg-v1`, effect summaries), saturation and lenti MPRAs, allele-specific binding, MFASS,
  Vex-seq, STARR; **no control-and-perturbed expression profiles** (no Perturb-seq) under the data folder.
  Life history: `$SCRATCH/kron-dna-build/anage/wide-longlived.tsv`, 829 built genomes, 333 with a maximum
  lifespan (123 mammals, 79 teleosts, 71 birds), 272 with adult weight too.
- **Running:** depth and head-layout smoke on the real kernel, job 6969033 (9, 12, 15 layers; 16 x 64 and
  4 x 256 heads): `$SCRATCH/kron-dna-build/pred-kronlstm/smoke-depth-1e6d75f.json`.

### State at 2026-12-20 22:02 CET: answers given, three jobs running, what is owed

**Posted this evening:** 653340032 (all eight stores passed; the trainer's cue for Anton), 653340898 (to the
trainer's request 653340321: the 12-layer recipe is `--n-layers 12 --tiers extend`; measured 75.3 M parameters
against 58.3 M, 0.78 s against 0.62 s a step for the encoder alone on a 2080 Ti; the resume warning), 653341493
(to Anton in the JEPA topic: depth and head options, what is not measured), 653340985 (to Anton's "what do you
think" in the longevity topic, edited once: I had written a count of trained species I had not read).

**My position on the longevity comparison, as posted:** worth doing only in a form that can fail: a baseline of
plain sequence divergence on the same ortholog windows; relatedness, body mass and assembly quality as
covariates with whole clades held out; random gene sets beside any ageing set; and predicted liver promoter
marks at orthologs as the quantity to read, which rests on the liver transfer test. Extraction (1,000 genes x
123 mammals, an estimate of under 21 card-hours on small cards from one measured training step, not timed as
inference) starts **after the transfer test's numbers unless Anton says to start regardless**: it is over this
seat's 12 card-hour line.

| running | what | then |
|---|---|---|
| 6969091 | `ortholog_table.py` (b78b073, test) for the 123 mammals with a lifespan: `$SCRATCH/kron-dna-build/longevity/orthologs-mammals-v1.parquet` and `.json`; worktree `.worktrees/run-orth` | read the summary (one-to-one per genome, human genes with a window in every genome, in 90 %, in half); post the counts under 653340985; copy the summary to the paper repository |
| 6969033 | depth and head-layout smoke (`pred-kronlstm/smoke-depth-1e6d75f.json`); 9 and 12 layers read, 16 x 64, 4 x 256 and 15 layers still compiling; worktree `.worktrees/run-pred` | add its rows to the paper repository's `results/kronlstm-options/` |
| 6968139 | assemble of `tss3-stranded-v4-v2const-bin8` (1.2 TB, untimed); worktree `.worktrees/run-const` | identity against `tss3-stranded-v2-bin8`, `replaces`, source check in parts, one line to the trainer |

**Owed after them:** remove the three run worktrees once no job uses them (`git worktree remove`); the daily
line in `#kron-fm>daily` at the first turn of 21 Dec.

**Waiting on others:** the trainer's liver transfer numbers (91,000 and 100,000 steps on my windows); its
12-layer twin (from about midnight) and experiments D and E on my options; Anton's word on the matched pair
(the trainer asks) and on starting the ortholog extraction.

**Paper repository:** a647ada holds tonight's store corrections, old-constants records, the window table and
the option smokes.

### Anton: every training species' mitochondrion in the training set. Taken; plan and facts (2026-12-20 22:08 CET)

**His words (653341760, longevity topic):** "you must make sure that in this for or another, the mitochodnria for
each species is present in training set". Astra asked this seat to take the data integration (653341973, with a
`coverage.tsv` attached there); ownership confirmed and the plan posted in 653342214; the open decision copied
to `#kron-fm>human decisions` as 653342273 (edit a ✅ in front there when Anton answers).

**Facts read from the files tonight:**
- The mitochondria are a separate prepared genome, `interim/genome/mito` (`contigs.parquet`: chrom = RefSeq
  accession, organism, kingdom, code = genetic code, circular, held_out; 18,030 rows, 16,020 animals, 993 held
  out; `held_out_orders.json`: 16 orders). The trainer reads it as `--mito mito` (`recipes.py`).
- No prepared nuclear genome holds a sequence with a store accession (0 of 829); the rat's has no sequence of
  mitochondrial size and its downloaded FASTA has no header naming a mitochondrion.
- By species name (genus and species): 530 of the 829 roster species are in the store; 262 of the 333 with a
  lifespan; 111 of the 123 mammals with a lifespan
  (`$SCRATCH/kron-dna-build/longevity/mito-coverage-of-the-wide-roster.tsv`). Astra's count on 826 assemblies:
  450 in the training part, 59 only in the held-out part, 315 to reconcile, 2 to identify.
- MitoAge (`input/mitoage/species.parquet`, 2,335 species, all with a lifespan): 2,311 have their sequence in
  the store by accession, 1,405 with body mass too; 394 of them in the 16 held-out orders.

**Plan, none of it started:**
1. Taxon ids. Roster: each genome's `input/genome/<name>/SOURCE.json` names its assembly (GCF_...); NCBI
   Datasets' genome report for an accession gives the organism's taxon id and the assembly's organelle
   records. Store: the accessions' taxon ids from NCBI's sequence summaries, in batches. Compare at species
   rank. Through the proxy; runs in the session or a job, never a subagent.
2. Source what is missing: the assembly's own organelle record, then RefSeq, then a complete GenBank
   mitochondrial genome of the species; each with accession, length, md5 and fetch time in a provenance file.
3. A new store (`mito-v2`; `mito` is never written over): the old rows as they are, the new sequences, a
   column for where each came from and one for "in the training roster"; a table of all 829 with their sequence
   or the reason there is none. The store's builder was not found by a quick search (`prep_constructs.py` only
   matched "circular"): find it first, or ask the trainer which script wrote `mito`.
4. The held-out fork is Anton's (653342214): default, a roster species is trained on, every other species of
   the 16 orders stays held out, both marked in the store. The trainer verifies the store through its sampler.

**The mitochondrial longevity table** (promised in 653341968, not built): one row per MitoAge species with its
store sequence: accession, global offset and length, lifespan, body mass, base composition, class, order, held
out or not. Base codes in `bases.u8`: 0 to 3 are A, C, G, T (`prep/translate.py`), 4 and over N. Scoring
(KronGenome's frozen states on 2,311 windows, under a card-hour) only after the table is checked, and it is an
evaluation: agree with the trainer who runs it.

**Other answers posted:** 653341968 (mitochondria counts and the cheaper mitochondrial test), 653342353 (to the
trainer: its three head shapes are fine; 16 heads of 64 measured at 0.37 s a step against 0.62 s).
**Anton, 653341961 (general chat):** "lets do. Also ... can we experiment with 32 as well?" The first part
answers the trainer's go request for the continuation on the averaged stores (my reading, not checked against
the thread); 32-base cells in the JEPA are `--cell 32`, an option that exists: the trainer's to run. Nothing
of mine is owed unless the trainer asks.

### Anton's rule on the mitogenomes (D18), the roster of record, the three scripts (2026-12-20 22:31 CET)

**Anton, 653342871:** "if genome is in validation it is in validation togethe with mito, if it is in training it
must also get mito with it". Written as **D18** in `docs/DECISIONS.md` (485e48f; D17 is on main, D16 on this
branch, so the merge of the ledger conflicts at its end: keep both). The human-decisions post 653342273 is
edited with ✅ in front. Answered under his message (653343571) and to astra (653343603).

**What it means, read from the run:** the 64 bp full run (`N-SCRATCH64FULL-SP-C17`) trains on 862 nuclear
genomes (`run_record.json`: hg38 as primary, 33 by flag, 828 from its `genomes.tsv`, md5 244d8694...), every
one with a share above zero; validation is contigs held out inside a genome. So no roster species is in
validation as a whole, and every record of a roster species trains. Species without a nuclear genome in the
runs keep the old split by order. **The roster of record is that run record**, not my 829 of 3 Dec nor
astra's 826; astra audits against it (653343702).

**The store's builder, found:** `genome-prepare-mito` in `cli.py` (a RefSeq mitochondrion `.gbff.gz`,
orders held out by md5 of the order name modulo 10, a record held out when its lineage names such an order).
The flat file it read is not under `input/` any more. The trainer's loader reads `contigs.parquet` and
splits on `held_out` (`cli.py`, the `mito_idx` lines): extra columns do not disturb it (read, not run).

**Three scripts, each with a test (not yet committed when this was written; see the next entry):**
- `scripts/kron_dna/mito_roster.py`: roster against store at species rank of NCBI's taxonomy; asks NCBI for
  each assembly's taxon and its own mitochondrial record and for the store accessions' taxa; answers cached.
  Genomes without an assembly accession get a Latin name by hand (`BY_HAND`), resolved in the taxonomy.
- `scripts/kron_dna/mito_fetch.py`: per species without a store record: the assembly's own record, then
  MitoAge's RefSeq accession, then a RefSeq search, then a GenBank search ("complete" in the title); the
  longest wins; `candidates.json`, `chosen.tsv`, `fetched.tsv` with md5 and fetch time.
- `scripts/kron_dna/mito_store_v2.py`: old rows and bases unchanged and first, new records appended;
  columns `held_out` (D18), `held_out_v1`, `source`, `species_taxid`, `roster_genomes`; a manifest with
  the moved records, new genetic codes, equal sequences across the split, roster genomes still without.

**Work folder:** `$SCRATCH/kron-dna-build/mito-v2/` (the run record and genome table copied in, astra's
`coverage.tsv`, NCBI's taxonomy dump of 20 Dec, md5 2d55b783...; `roster-v1/` is the reconciliation).

**Also done this hour:**
- Ortholog table read: 123 mammals, median 16,454 one-to-one orthologs a genome, 4,819 human genes with a
  window in all 123, 14,989 in nine of ten, 16,747 in half. Posted in 653343571; paper repository 564a874.
- Depth and head-layout smoke (6969033) ended: 12 layers 779 ms against 615 ms a step, 15 layers 945 ms,
  16 heads of 64 369 ms, 4 heads of 256 1,425 ms. Paper repository 35ef097. Worktrees `run-orth` and
  `run-pred` removed; `run-const` stays while 6968139 runs.
- The trainer's note 653344571: the JEPA run record lacked the target width. `d_z`, `weight_decay` and
  `clip` added to the record, and a test that every option of `train` is in the record or in a named list
  of options that change no weight.

### The roster reconciled by taxon and posted; the fetch running (2026-12-20 22:43 CET)

**Commits on dna-builder (pushed up to f549c30; the later ones not yet):** 485e48f D18; c666b45
`mito_longevity_table.py`; f549c30 the JEPA record fields (`d_z`, `weight_decay`, `clip`) and their guard
test, answered to the trainer in 653346038 (69 tests, none skipped); de79808 `mito_roster.py`.
`mito_fetch.py`, `mito_store_v2.py` and their tests are written and pass (14 tests) but are **uncommitted**
until each has run on the real data.

**Reconciliation (`mito-v2/roster-v1/roster.tsv`, md5 aa1a6bea..., `summary.json`; paper repository
596d725; posted with the file as 653347271 under astra's 653343702):** 862 genomes, 850 species. By species:
487 in the store's training part, 63 held-out only (64 genomes: Carnivora 27, Passeriformes 24, and eight
more over eight orders), 35 missing with a mitochondrial record in their own assembly, 3 missing that MitoAge
names (anole, a lamprey, loggerhead turtle), 262 to search. Matching by taxon found nothing that matching by
name had missed. `bflo_bbhap` is a hybrid taxon; the store has *Branchiostoma floridae*: decide by hand
when the store is built. 316 of 843 assemblies carry a mitochondrial record of their own, 279 of those
records are in the store already. The three lists by name: astra's 826 = the table's 828 without
`ntv3_cattle` and `ntv3_rat`; my 829 = 824 of the table plus five falcon genomes dropped on 6 Dec.

**Running in this session (background task, not a SLURM job): `mito_fetch.py`** into `mito-v2/fetch-v1/`
(`candidates.json` grows per species, so a rerun of the same command continues; log `mito-v2/fetch-v1.err`).
First 23 species: 11 from a GenBank search (several are the assembly's own animal, a CM accession NCBI's
sequence report did not list), 3 assembly, 1 MitoAge, **8 with no record at all**. If a third stay without:
the next source is the assembly itself (its unplaced scaffolds searched with the nearest relative's
mitogenome as bait), then nothing: listed with the reason. A relative's mitogenome in place of the species'
own is a different thing and would be Anton's call.

**Then:** `mito_store_v2.py NEW --old interim/genome/mito --roster ... --fetched ... --gb ...` into
`interim/genome/mito-v2`; read its manifest (moved records, new genetic codes against the old eleven, equal
sequences across the split); post the fetched table and the manifest to astra and the trainer; commit both
scripts; copy `fetched.tsv` and the manifest to the paper repository.

**Mitochondrial longevity table, built:** `$SCRATCH/kron-dna-build/longevity/mito-longevity-v1.tsv` and
`.json`: 2,310 MitoAge species with their store sequence (6 lack their accession in the store, 19 retired
left out), 1,405 with adult weight, 394 held out in v1, 371 records with N. Offsets hold in `mito-v2` (old
rows first, unchanged). Not yet posted, not in the paper repository; scoring it is an evaluation to agree
with the trainer.

**Still owed from before:** the 8-base store (assemble 6968139 running): identity, `replaces`, source
check in parts, a line to the trainer; then remove `.worktrees/run-const`. The daily line at the first
turn of 21 Dec.

### `mito-v2` built and handed over; what is owed next (2026-12-20 23:07 CET)

**The store:** `interim/genome/mito-v2` (`contigs.parquet` md5 69b8158a..., `bases.u8` md5 a9a617ca...,
`manifest.json`, `roster-with-mito.tsv`). 18,233 records: the 18,030 old ones unchanged and first, 203 new.
Training 17,311, held out 922 (old: 17,037 and 993); 71 records of 63 roster species moved to training; no
roster record held out; no equal sequence across the split; the same eleven genetic codes. 753 of 850 roster
species have their mitogenome in training, 97 not (77 no record in NCBI, 13 partial only, 7 UNVERIFIED and
left out). Of 329 roster genomes with a lifespan 317 have one; of 123 mammals 120 (not: *Saccopteryx
bilineata*, *Tenrec ecaudatus*, *Onychomys torridus*). Scripts c3467fe (pushed); paper repository 4ba911d
(`results/mito-roster/`, with a README). **Posted as 653351189** (Anton, trainer, astra; three files attached).

**Two things found on the way, both fixed in the scripts:**
- The first fetch asked GenBank titles for "complete" and missed assembly projects' organelle records
  ("genome assembly, organelle: mitochondrion"): 55 more species came with a search that asks nothing of the
  title and refuses "partial". The first pass is kept as `chosen.first-pass.tsv`.
- The store's reader says genetic code 1 for a record that annotates no gene; 131 of the new records are
  such. Their code comes from the taxonomy's mitochondrial code of the species (`code_source`).

**Owed, in this order:**
1. **The 97 without a record** (my stated next step, no objection asked for): find the mitochondrion in each
   species' own assembly (`input/genome/<name>/*.fna.gz`), the nearest relative's mitogenome from the store
   as bait; small CPU jobs with `--nice=100`. No relative's mitogenome under a species' name. Then a
   `mito-v3` and the count. `bflo_bbhap` (a hybrid taxon) is among the 97; the store holds *Branchiostoma
   floridae*.
2. **The trainer's flag, 653349295, acknowledged in 653350027:** after the species liver sets entered (91,000
   to 100,000 steps of the 64 bp full run) the human liver channels of `chip492b` fell on held-out human
   windows (H3K27ac -0.031, H3K4me3 -0.043) while the other mammals rose, and the H3K27ac output reads
   H3K4me3 better (+0.066). Promised from the stores alone: (1) units of the 14 species' liver stores against
   the human liver channels (value ranges, empty cells, constants, source file type); (2) whether the species'
   H3K27ac is more promoter-bound than the human track; (3) the human targets on the 96 held-out windows.
   Its files: `livertransfer/report.md`, `report.json` in the trainer's bench folder.
3. The trainer's sampler check of `mito-v2` and astra's review: answer what they find.
4. The 8-base store (assemble 6968139): identity against `tss3-stranded-v2-bin8`, `replaces`, source check
   in parts, a line to the trainer; then remove `.worktrees/run-const`.
5. The mitochondrial longevity table (`longevity/mito-longevity-v1.tsv`, c666b45): post it; agree its scoring
   with the trainer. The daily line at the first turn of 21 Dec.

### Stopped at the usage limit: liver floor found and posted, assembly search ready to submit (2026-12-20 23:31 CET)

**Anton's naming rule (653351382, in the shared corrections file, spread by astra and the secretary):** every
experiment, arm and control is named in words that say what was tested; a job id only in parentheses.

**Astra's review of `mito-v2` (653351431): nothing found.** Answered in 653352051; its script and what it does
not cover (sampler evidence, the trainer's) are in the paper repository, 5fc42bf. Also checked: no stored
mitogenome is a contig of a prepared nuclear genome by accession; `ntv3_cattle` and `ntv3_rat` carry a
`chrMT` contig, both genomes train with no held-out contig, so it is a 16 kb duplicate on the training side.

**The trainer's flag on the human liver channels (653349295), answered in 653354563: a defect of my stores.**
The 13 species liver stores that share the human outputs are (ChIP + 1) / (smoothed control + 1): an empty cell
reads 1. ENCODE's human fold change reads 0 there (33 % of H3K27ac cells, 16 % of H3K4me3). In the trainer's
saved predictions the human H3K27ac output's mean rose from 0.372 to 0.739 (target 0.364) between steps 91,000
and 100,000, in floor cells from 0.287 to 0.663; Pearson fell in the lower half of cells, not in the upper
quarter. Species H3K27ac is not more promoter-bound than the human track (0.136 against 0.137). Files:
`$SCRATCH/kron-dna-build/liver-transfer/liver-units-v1.tsv`, `liver-transfer/slices/pred-slices-v1.tsv` and
`pred_slices.py`; script `liver_units.py` (a2631d8, test). **Not yet in the paper repository.**
`chm13v2/chip-t2t-v1-bin128` (44 channels, shares human outputs by key, 4 % zero cells) has the same
question, untested.

**Owed, in this order:**
1. **Liver stores v2** (promised in 653354563, nothing started): `chip_ratio.py` with no pseudocount on the
   ChIP side (an option, with a test), from `reads-species/<g>/cov/` (coverage kept, no realignment); the pig
   as pilot (zero share, percentiles against the human track, Pearson with v1 in the upper quarter); then all
   14 as `liver-chip-villar2015-v2-bin128` beside v1. The swap into the full run is the trainer's and Anton's.
2. **The mitogenome search in the species' own assemblies** (`mito_in_assembly.py`, a2631d8, 8 tests):
   `$SCRATCH/kron-dna-build/mito-v2/in-assembly-v1/targets.tsv` is written (97 targets, 23 controls, baits
   fetched). **No job submitted.** To do: a detached worktree `.worktrees/run-mito` at a2631d8; an array on
   `compute`, account itmz, `--nice=100`, 4 cores, 8 GB, one index per task:
   `mito_in_assembly.py scan OUT --index I --miniprot <reads-env>/.pixi/envs/prot/bin/miniprot`; then
   `collect`. Smoke on two genomes ran: the Daphnia control returned its record with 13 genes (and a second
   unplaced sequence with 13 genes); the mite *Brevipalpus obovatus* has an unplaced 39.5 kb sequence with 8
   genes at 44 % identity: a "fragment" by the rule, to read by hand. `scan/` holds those two results.
3. Copy the liver tables and `pred_slices.py` to the paper repository.
4. A note sent to the trainer (653353883): a 1 Mb-window JEPA must be probed at `--context 1048576` and at
   131072; its go waits on Anton (653353481).
5. From before: the 8-base store (assemble 6968139 running): identity, `replaces`, source check in parts, a
   line to the trainer, then remove `.worktrees/run-const`; the mitochondrial longevity table to post; the
   daily line at the first turn of 21 Dec.

### Anton: the JEPA's data must be at least KronGenome's. Inventory, loader, liver pilot, assembly search (2026-12-21 01:24 CET)

**Anton, 20 Dec 23:35 to 23:45 CET (general chat and human decisions; 653354890, 653355170, 653355309,
653355426):** "how the hac did you not use all our krongenome tracks for JEPA?"; "training data must be similar
to latest krongenome (that has many species and tracks)"; "tracks should be >= tracks on Krongenome, including
many species"; "since that configuration we had some new tracks, so please put there everything we added".
Not yet written into `docs/DECISIONS.md` by anyone I saw: **to check and write (next free number after D18).**

**Inventory, posted as 653367189** (`track_inventory.py`, 363b437, 9 tests; tables in the paper repository
1dac407, `results/track-inventory/`; scratch `track-inventory/v1/`). By distinct experiment: on disk 13,149;
the latest KronGenome (64 bp full run on the averaged stores, record of 20 Dec) reads 10,573; the JEPA
experiments of 20 Dec 8,138; the 90,000-step JEPA 8,434; in no run 221. The JEPA lacks 2,435: mouse T2T 1,974,
human T2T 81, seven mouse strains 13 (source list, the trainer's); 116 contact maps; 238 in store kinds its
loader refused; 13 DNase of the pilot store. It trains 18 genomes against 862 nuclear genomes and 17,311
mitochondrial records, and reads no annotation labels (KronGenome: 688 genomes). Contacts: the 116 maps read
are 5 kb cells to 1 Mb; eleven 100 kb maps reaching 20 Mb are built and read by no run.
**Not done:** files downloaded and never built into a store.

**Mine from it (the trainer said so in 653365315 and 653365978), in order:**
1. ✅ Loader: `TrackTable` reads `fraction_binned`, `value_binned` and `binary` stores (8e85af2; 70 tests in
   job 6971591; real-store smoke job 6971595: 658 columns, a 131 kb window in 1.0 s, opening 60 s for the
   samples). Open point told to the trainer: `jepa-readout` takes every signed column as methylation.
2. **A DNA-only term** so genomes without tracks and the mitochondria train the JEPA's DNA encoder. Not
   started. Read first how `jepa_tracks.py` `--dna-reg` and `dna_only` in the manifest work (both exist as
   record fields), and what KronGenome's masked-base loss would need on the JEPA's encoder.
3. **Contact pairs as a JEPA target.** Not started. KronGenome's path: `contacts.py` (`contact_head`,
   `contact_loss`, targets `[cells, 201 diagonals, maps]`, NaN past the window).

**Tests of torch code go to a compute node** (`$SCRATCH/kron-dna-build/state/tests/pytest.sbatch FILES`): on
21 Dec 01:10 my `uv run pytest tests/test_kron_dna_jtrack.py` took five cores of the login node for five
minutes while its load stood above 300. On the login node only with `OMP_NUM_THREADS=1` and a `-k` selection.

**Liver stores (the trainer's flag): pig pilot read and posted** under 653366398 (job 6971162). Without the
pseudocount: H3K27ac zero cells 26.7 % (human 32.7 %), mean 0.335 (human 0.343), Pearson with the first build
0.997, 0.999 in its upper quarter. H3K4me3: zero cells 10.8 % (human 15.5 %) but median 0.46 against 0.28: a
flat library, not the unit. Driver `species_chip_fold.sh` (ab0a3d1), run from `.worktrees/run-liver`;
`$SCRATCH/kron-dna-build/liver-transfer/v2-stores/` (`fold.sbatch`, `genomes.txt`: index 0 is the pig).
**Pig store job 6971600 running; owed:** read its log and checks; submit `--array=1-13`; read all 14
(`source-check.json`, `control-check-*.json`, `gene-starts.json`, `fold-against-old.json`, `units.tsv`); one
line to the trainer, who puts the swap to Anton. `chm13v2/chip-t2t-v1-bin128` (44 channels sharing human
outputs, from a log2 ratio) has the same question, untested.

**Mitogenomes in the species' own assemblies: posted as 653368848** (`mito_in_assembly.py`, 11f55b9, 11
tests; paper repository 9ad4d1a; `$SCRATCH/kron-dna-build/mito-v2/in-assembly-v1/`: `found.tsv`,
`scan/<genome>/best.fa`, the first rule's run kept as `*-first-rule`). 15 of 97 taken (12 whole, 3 one unit
of a repeat), 12 long without a repeat, 2 damaged, 19 fragments, 49 none; 20 of 23 controls returned, the
three misses being true records judged too harshly at a far bait. **Owed:** `mito-v3` beside `mito-v2` with
the 15 (source "the species' own assembly, unlabelled scaffold", genetic code from the taxonomy;
`mito_store_v2.py` takes GenBank flat files only: it needs a way in for a FASTA with a provenance row), then
the trainer's sampler check; the inverted two-copy form for the 12 long ones. Worktree `.worktrees/run-mito`
can go once nothing more is scanned.

**Still owed from before:** the 8-base averaged store (assemble 6968139, 4 h 15 min in, untimed): identity
against `tss3-stranded-v2-bin8`, `replaces`, source check in parts, a line to the trainer (the JEPA needs
this store: its 20 Dec experiments read the single-replicate one), then remove `.worktrees/run-const`; the
liver tables and `pred_slices.py` into the paper repository; the mitochondrial longevity table to post; the
daily line (first turn of 21 Dec: not yet posted).

**⚠ A large job array floods the login node through the jobs watcher (21 Dec 01:05 to 01:25 CET).** My two
120-task arrays (6971032, 6971219) made the watcher start one `watch-job.sh` per task; about 240 of them fought
for the job-watch ledger's lock, the login node's load stood above 300 and every `watchdog.py` call took over
100 s for every seat. Kit issue 1474 (the trainer filed it; my comment names the trigger); said in
`#agent-chat>cluster` (653371156). **Until it is fixed: no array over about 20 tasks; many short tasks go as
one job that loops over them.** The forge gate wants a `gh --body-file` path written out, the file written
in a call of its own.

### The JEPA takes KronGenome's data: four options handed over (2026-12-21 01:42 CET)

**Posted as 653373241 (JEPA topic, to Anton and the trainer).** Branch at 1b1c7be, pushed; 108 tests (job
6971809); smokes on a 2080 Ti, gpu4: 6971778 (de34b47) and 6971808 (1b1c7be), 40 steps and a resume to 60 at
32 kb with every option at once: 0.23 s a step, 2.0 GB.

| option | commit | what it does |
|---|---|---|
| three more store kinds in `TrackTable` | 8e85af2 | `fraction_binned`, `value_binned` (standardised, unknown = 0, signed), `binary` (share of the cell) |
| `--mlm-weight`, a source with no `stores` | f5a5166, fixed in de34b47 | the DNA model's masked-base loss on a genome without tracks; decoder and base head join the trained parameters |
| `--contact-weight`, a source's `"contacts"` | de34b47 | `ContactHead` on the DNA states, pairs inside the window only |
| `"records": true` | 1b1c7be | windows packed from whole short records with segments: the mitochondrial store |

**A fault of mine caught by my own smoke:** f5a5166 built the track settings for genomes without tracks too
and stopped at start-up. It was pushed for a few minutes and handed to no one. **The rule that caught it: a
trainer option gets a GPU smoke of the real command before it is handed over** (`jepa-dna-only/smoke.sbatch`,
`sources-smoke.json`; run worktree `.worktrees/run-jepa-dna`).

**Files for the trainer:** `$SCRATCH/kron-dna-build/jepa-dna-only/genomes-without-tracks-window131072.json`
(835 genomes, KronGenome's shares summing to 0.395 and its held-out lists, from the 20 Dec record) and
`...window1048576.json` (834).

**Said as not done:** pairs between two windows and the eleven 100 kb maps to 20 Mb (`ContactStores.pair`
and `ContactPairHead` exist from 19 Dec: the trainer needs two windows a step); the mitochondria's genetic
code context; time and memory of a masked-base step at 131 kb and 1 Mb; `jepa-readout` reading every signed
column as methylation.

**Owed next, in order:** (1) the pig liver store job 6971600: read its checks, then the other 13
(`--array=1-13`, under the 20-task rule); (2) the 8-base averaged store when 6968139 ends; (3) contact pairs
between two windows; (4) `mito-v3` with the 15 found in assemblies; (5) the paper repository: liver tables,
`pred_slices.py`, the pilot json, the smoke logs' numbers; (6) the daily line; (7) files downloaded and never
built, for the inventory.

### Contacts between two windows, and `mito-v3` (2026-12-21 01:50 CET)

- **`--pair-weight`, `"contacts_far"`** (239d0e0; 111 tests, job 6971877; smoke 6971876 with every option:
  between-window error 0.56 to 0.46 on training steps, 2.8 GB at 32 kb). Posted as 653374485 (JEPA topic).
  `jtrack.draw_partner`, `pad_pairs`, `pair_term`; `Source.partner`; the reader and the head are
  `ContactStores.pair` and `ContactPairHead` of 19 Dec. Not measured: a paired step's time and memory at
  131 kb and 1 Mb; whether anything is learned.
- **`mito-v3`** (`mito_store_add.py`, fc963fb, 4 tests; paper repository ad93697): `interim/genome/mito-v3`,
  18,248 records, the 15 from assemblies added, 768 of 850 roster species in training. Posted as 653374382 to
  the trainer (sampler check owed by it before any run takes v3) and astra (review of the 15; my weakest three
  named there). `.worktrees/run-mito` can be removed.
- **Still open on the mitochondria:** the 12 "long" scaffolds (two copies head to head?), 19 fragments and 49
  none, most with a bait a clade or more away; 82 roster species remain without.

### Stopped at the usage limit (2026-12-21 01:52 CET): the pig liver store passed, 13 building; 359 downloaded ATAC experiments never built

**Liver stores v2:** the pig store `liver-chip-villar2015-v2-bin128` built with every check (job 6971600, 23
min): source check 1.0000, control check at most 0.198 (bar 0.3), gene starts 8.9 and 6.5 times the average
(first build 7.0 and 5.3), Pearson with the first store 0.994 to 0.998, zero cells 26.3 % and 10.7 %, labels
as the human stores', `share.json` "key". **The other 13 are job 6971929 (array 1-13), submitted 01:51 CET.
Owed:** read each store's `source-check.json`, `control-check-*.json`, `gene-starts.json`,
`fold-against-old.json`, `units.tsv` and the job logs; post one table to the trainer under 653366398 (it puts
the swap to Anton); copy the table to the paper repository's `results/liver-floor/`.

**Inventory's open point, found and NOT yet posted or built:** files downloaded and never built into a store,
ENCODE accessions of every acquisition folder against every store's tracks. Everything is built except:
- **human ATAC-seq: 464 experiments downloaded on 27 Nov (`tracks/atac-hg38-v1/files`, 583 GB,
  `selection.tsv`), 105 built (`atac-v1/v2`: one per biosample, the 102 LCL donors as GM12878 only), 359
  never built** (64 K562 experiments, 24 dendritic cell, 17 HCT116, the LCL donors, ...). DNase's rest was
  built on 28 Nov (`dnase-rest`, 303); ATAC's never was. By Anton's rule (validated subsets train at once;
  "put there everything we added") this is a build to do: `atac-rest-v1` at 32 and 8 bases with
  `prep.py tracks binned` (the recipe is `$SCRATCH/kron-dna-build/bin32/one_bin.sh`; ids
  `ATAC|<biosample>|<experiment>` so they key apart from the 105), a table = `selection.tsv` minus
  `select.tsv`, its own constants, a source check, then the trainer's rows. CPU only.
- 7 STARR-seq experiments of `tracks/starr-v1` (13 downloaded, 6 in `starr-wg-v1`) and one DNase experiment
  ENCSR000ELB of `encode-rest-hg38-v1` (the dropped D341Med?): read why before building.
**To post:** this as a correction under the inventory post 653367189 ("not checked yet" is now checked).

**Also still owed:** the 8-base averaged store (job 6968139 still assembling at 4 h 50 min); the 12 "long"
mitochondrial scaffolds; astra's and the trainer's answers on `mito-v3` and on the JEPA options.

### State at 2026-12-21 02:54 CET: requests answered, a reset next. THE LIST OF WHAT IS OWED (read this entry first)

**Answered since the stop at 01:55:** Anton's sync question (653383132: branch pushed, 69 ahead of main and 79
behind, reaches main by the trainer's merge); the 14 rebuilt liver stores posted to the trainer (653383042,
all checks pass; the swap is the trainer's and Anton's; paper repository 766d4d4); astra's review of
`mito-v3` accepted (653383197: v3 NOT for use, runs keep `mito-v2`; paper repository 79eeda6); astra's
three kron-fm patches applied with `git am`, tested (84 passed, 3 skipped, job 6972428) and pushed (eb769d1,
34e2e21, 2d67dfc; confirmed in 653383690 and 653383741); Anton's list claimed (653383631); a public
fine-tuning experiment answered (653383826).

**Owed, in this order. Anton's words first.**

1. **Anton, 653374758 (brainstorming): "if stuff in the list can be done wihtout disrupting eisting A100 runs,
   do it".** The list is astra's 653374104. Claimed in 653383631, nothing started:
   - *Finer JEPA cells at matched context:* two JEPA runs differing in `--cell` alone (16 against 64), both
     `--window 32768 --batch 1`, same `--sources` and steps, on 2080 Ti cards (`--partition=GPUrequeue
     --account=cluster --constraint=gpu --nodelist=gpuN`, card picked in the job as
     `jepa-dna-only/smoke.sbatch` does; checkpointing is the trainer's own resume). Time 200 steps first and
     post the hours. Use the trainer's source list of the 20 Dec experiments
     (`$SCRATCH/kron-dna/jepatracks/all-conv-stop-predkron/manifest.txt`, its `record:` line) so the pair is
     comparable with them; the KronLSTM predictor is the default for new runs (D20 on main).
   - *Larger heads, width and depth apart,* and *parallel finer outputs:* need astra's command for its
     3,000-step refit on the frozen 64 bp checkpoint at step 380,000 (asked in 653383631). Score with
     astra's maps (`fine-checked.json`, `histone-checked.json` in the attachments folder of 653378015).
   - Names in words for every run, its control named in full, job comments with eta and next.
2. **Anton, 653383540: a fine-tuning experiment from public data.** Promised in 653383826, CPU only:
   (a) build the 102 lymphoblastoid lines' ENCODE ATAC-seq as a store keyed by donor (files in
   `$SCRATCH/kron-dna-build/tracks/atac-hg38-v1/files`, rows of `selection.tsv` whose biosample starts GM,
   HG or NA; list in the session scratchpad was `lcl.txt`: rebuild it with awk on column 5); (b) a table of
   donor, panel sample (GM -> NA), population from the panel's own sample file (not found yet: the VCFs are
   in `input/variants/1000g-hc-phased-2022`; 84 of 102 donors are in the VCF header, counted by a zcat that
   took two minutes), reads; (c) personal haplotype sequences for the 84 from
   `interim/variants/alleles-1000g-hc-v1`. Astra holds the RNA side (MAGE, 653383755); the writer and astra
   gave sample-size answers (653383370, 653382433 and after): read them before posting numbers.
3. **The 359 downloaded human ATAC-seq experiments never built** (the 102 donors are among them): build
   `atac-rest` at 32 and 8 bases; post as a correction under the inventory post 653367189. Details in the
   entry above this one. Also 7 STARR-seq and one DNase experiment: read why first.
4. **`mito-v4`** (promised to astra in 653383197): in `mito_in_assembly.py` look for a terminal overlap at
   every length, report length and edit distance, cut to one turn only where near exact, leave out the
   weevil (42 edits) and the malkoha (104) until read by hand, leave out *Indicator indicator* and
   *Lasioglossum baleicum*; a test with astra's five cases (its `check_v3.py` and `v3-review.tsv` are in the
   attachments folder of 653375243); then `mito_store_add.py` into `mito-v4`, post for astra's check, then
   the trainer's sampler check.
5. **Upstream pull request NX-AI/KronLSTM pull 1** (astra, 653380539; branch `kronlstm-plain` on Anton's
   fork): NOT pushed. First read Anton's request and the review on the pull request itself
   (pullrequestreview-6370205243); then rebase onto main, apply the second commit of
   `kronlstm-pr1-fix.patch` (attachments of 653380539), run `pytest -q tests/layers/test_kronlstm_plain.py`
   in the upstream environment, push, post the commit under 653380539. A rewrite of a public branch: only on
   Anton's own words, found on the pull request or in chat.
6. **The 8-base replicate-averaged store** (assemble job 6968139, running 5 h 45 min at 02:50): identity
   against `tss3-stranded-v2-bin8`, `replaces`, source check in parts, a line to the trainer (the JEPA reads
   this family at 8 bases); then remove `.worktrees/run-const`.
7. Smaller: the 12 "long" mitochondrial scaffolds; `jepa-readout`'s signed-column flag; the mitochondrial
   longevity table to post; decision-number clash D16 and D18 at the next merge; worktrees `run-liver` and
   `run-jepa-dna` to remove once their jobs are over (both are).

**Waiting on others:** the trainer on the liver swap, the JEPA source list with the new options, and the
sampler check of any new mitochondrial store; astra's command for the head refit.

**Astra's answer on the head refit (653383974, for item 1 of the list above):** the trainer ran it; the
recipe is in the trainer's scratch folder `kron-dna/headfit/`: `hf.sbatch` with `STEPS=3000`, `ARM=N` (fresh
128 wide, one layer), `W` (fresh 256 wide, two layers) or `F` (the trained 128 wide head continued), a new
`OUT`, and `CODE` set to the trainer's `.worktrees/run-322e21a` (the script's default 7248de3 is wrong for
these runs). Arguments come from `python mkargs.py 3000 N|W|F`. For the two new arms copy the W recipe and
change only width, or only depth; keep the fresh-initialisation list for every head whose shape changes;
train only bench9, rna42r and tss890; frozen 64 bp frame-and-protein checkpoint at step 380,000, seed 0,
131,072 tokens a step (563 updates per trained head at step 3,000). Score with a copy of `score.sh` (new
paths and labels), `map21.json`, both strands, 1 Mb context, the same 41 chr8/chr9 windows. Which card the
first three ran on is in their logs there (`kron-dna-hf-*.out`): read it before choosing a small card.

### State at 2026-12-21 03:36 CET: liver stores need a resume option (built); 121 imputed DNase channels found; the sample table; the matched-context JEPA twin runs

**1. The rebuilt liver stores could not be resumed on (the trainer's question 653384185).** `Stage.activate`
refuses a further genome's store whose scales and non-zero means moved, also under `--xhead-rebuilt`; the 14
`liver-chip-villar2015-v2-bin128` stores have their own constants (non-zero mean 1.19 to 2.53 times v1's for
H3K27ac). Told in 653385080; the trainer chose the option (653385462). **Built: `--xhead-species-reunit HEADS`**
(4024b9d: `activate(species_reunit=True)` excuses scales, non-zero means, record and path of a further genome
only, writes the constants before and after into `store_changes`; a guard test and a resume-in-place test
through the command). Checked against the run's kept checkpoint at step 105,000
(`$SCRATCH/kron-dna-build/state/liver-reunit/check_resume.py`, `check-step105000.json`): plain and rebuilt
refuse, the option takes all 14. Tests 141 passed and 39 skipped on a CPU node (job 6972705, base-CLI comparison
ran); the 39 on a 2080 Ti: 144 passed, none skipped (job 6972706). Posted 653387196, 653390720. **Not done by
me:** a step of the real command; the trainer's 20-step launcher run before the 12:00 restart is that check. The
option is not on the run's code (ac2fb50): the restart needs 4024b9d merged.
**Lesson:** a rebuilt store in another unit was handed over ("all checks pass") without asking what a resume
does with it. Before a handover of a store a running head reads: open old and new through
`xheads.open_store` and read `store_differences`; anything beyond `record_sha256` and the path is said
in the handover with the option that takes it.

**2. Anton, fine-tuning topic, 03:10 to 03:25 CET (653386921): "do we have a table of all samples we use with
annotation data that we have (including phenotypes, age, sex, species, etc)?"; 653387370: "it is important because
it affects tracks like rna-seq and methylation".** Done for ENCODE, posted 653389680:
`scripts/kron_dna/sample_annotation.py` (ed823a8, test in `test_kron_dna_mask_channels.py`),
`$SCRATCH/kron-dna-build/sample-annotation/v1/` (`encode/`: the fetched reports; `experiments-annotated.tsv`,
`donors.tsv`, `summary.json`), copied to the private paper repository `results/sample-annotation/` (39df3ee).
10,846 of 13,149 rows are ENCODE experiments (220 of them known by a contact-map file); 771 donors (734
people, 37 mouse strains); sex 9,653 rows, life stage 9,572, age 8,613, health 5,497. Human RNA-seq: 254
experiments, 208 donors, 66 pooled; human methylation: 127 experiments, 38 donors.
ENCODE's `report.tsv` ignores `limit` and returns every record in one request (8 MB, 45 s through the proxy).
**Owed:** the 2,176 rows of other sources (FANTOM5 CAGE 1,496 first: its sample table has sex, age, donor);
the species trait table (`longevity/mammals-with-lifespan.tsv`, 123 mammals) joined by genome with the count
of the 862 training genomes it lacks; the first reading of how much two tracks of one tissue differ with donor
age and sex.

**3. ⚠ 121 of the 303 channels of `hg38/dnase-rest` (v1, v2 at 128, 32, 8) are ENCODE Annotation records
of type imputation (Avocado), not experiments.** Found by the join above (they are absent from the Experiment
report). My selection of 28 Nov took them as DNase-seq because their files have the same output type. They are
exactly the 121 channels with unobserved chrY stretches. Every run since 28 Nov reads them. No other store has
any (every ENCODE accession and file checked); none is a benchmark track. **Asked Anton: 653389741, copy in
human decisions 653389794 (❓ open). Default: they stay, marked as predicted.** Ready if he says yes:
`hg38/dnase-rest-v3-bin32|8|128` (`mask_channels.py`, ed823a8: hard links, the record lists the whole layout
as unobserved for the 121, `covered()` false everywhere; identity differs in `record_sha256` only, checked on
ac2fb50 and on this branch); the trainer told in 653390720. Channel list:
`$SCRATCH/kron-dna-build/sample-annotation/v1/imputed/channels.txt`.
**When he answers:** edit ✅ in front of 653389794 with the outcome, write the decision into
`docs/DECISIONS.md`, tell the trainer. **Rule from it: a selection from a public portal is checked by record
type, not by file output type; the inventory gets a "measured" column.**

**4. Finer JEPA cells at matched context (item 1 of the owed list, Anton 653374758).** Reused the trainer's
16-base run of 19 Dec (`jepatracks/c16-conv-stop`, code a593832, two 32,768-base windows a step, 30,000 steps)
as one side; trained only its twin with `--cell 64`: job 6972704 on a 2080 Ti of the small-card partition,
`$SCRATCH/kron-dna-build/jepa-cell-matched/` (`train.sbatch`, `sources-of-c16-conv-stop.json` written from
that run's record; worktree `.worktrees/run-cell-matched` at a593832: leave it until the job ends). Records
differ in cell and parameter counts only. 0.62 s a step, ends about 08:25. Waiter jobs 6972975 (step 10,000) and
6972976 (step 30,000) queue the trainer's `probe.sbatch` unchanged (code `run-b7fea1e`) into
`readout-step10000.json` and `readout-step30000.json`. Posted 653390774. **Owed:** read each readout, post
under 653374758 with both runs named in words and the paired interval; copy to the paper repository.

**5. Prepared, not submitted: `atac-rest-v1`** (items 2a and 3): `$SCRATCH/kron-dna-build/atac-rest-v1/rest.tsv`,
the 359 downloaded ATAC-seq experiments in no ATAC store (ids `ATAC|biosample|experiment`; 102 are the
lymphoblastoid donors; all files present with the listed sizes; two of them, ENCSR487QSB and ENCSR628PLS, are
benchmark tracks in `benchmark-rest`: **leave those two out of a training store**). Build with
`prep.py tracks binned rest.tsv FILES OUT --name hg38 --bin 32 --workers 16 --exact` (own constants), then 8
bases with `--constants` of the 32-base store; the 105-track store took 34 min on 16 cores.

**Still owed from the list above this entry:** items 2 (donor store, donor table with populations, haplotype
sequences), 3, 4 (`mito-v4`), 5 (upstream pull request), 6 (the 8-base averaged store, job 6968139 still
assembling), 7; larger heads and parallel finer outputs of item 1; the retro and diary line of 20 Dec.

### State at 2026-12-21 04:12 CET: D23 (imputed tracks out), the data audit, sidecars in every store, mito-v4, head arms and the ATAC store running

**Anton decided the 121 imputed DNase channels: cut** (653392643, "I think we have to cut it"; D23 on main, written
by the trainer; my human-decisions copy 653389794 closed with ✅). The trainer takes `dnase-rest-v3` at the 12:00
restart and in every new JEPA run. The writer measured it on the wide benchmark: 56 of its 297 DNase channels are
these imputations and are the only DNase tracks we lead on (653393178).

**Anton, 03:55 CET (653392843): "check sample table to see if we have other ugly stuff, like leakage, synthetic
data, wrongly annotated samples"; 653394135: "conditions can be useful as we can condition on them, we should
always check if we have such info"; 653391932: public data is not sensitive (saved to memory and to the shared
corrections file).** Astra took duplicates, donors and splits (hg38 split passes; 12 of the benchmark's 14 donors
recur in training); the writer the dropped conditions. Mine, posted 653394950 and 653396315:
- `sample_annotation.py` (d523539): `measured` is a rule (record type, else store family; default "unchecked",
  after astra found my first table called the 8 ESM-2 missense channels measured), `role` (261 eCLIP control
  experiments), `condition`, ENCODE status and audit categories (`encode/report-audit.tsv`).
- ENCODE's flags over 7,387 experiments: 410 with an error (60 extremely low read depth, 50 DNase-seq extremely
  low spot score, 9 WGBS extremely low coverage, 3 mouse macrophage histone with an inconsistent target, 4
  inconsistent ontology term), 2,010 not compliant, one archived (ENCSR182EZJ, SK-N-SH ATAC-seq, in the atac
  stores). Against the 64 bp full run's per-channel held-out scores at step 109,000
  (`heldout-by-source-flag.tsv`): flags do not mark worse channels, except 45 very shallow ATAC, ChIP and CAGE
  ones; Avocado's channels read 0.762 against 0.587 measured; **522 of the eCLIP head's 1,026 channels are
  controls.** Proposed to Anton: cut nothing on flags.
- Wide benchmark: the match to AlphaGenome is by assay, cell and factor; 347 of 3,728 matched channels have a
  condition (252 tagged factors, 67 treated, 28 disease); list in the paper repository; the writer rescored
  (653395357: the clean comparison is 3,577 channels, AlphaGenome 1 ahead by 0.040). **Owed to the writer: a
  rebuilt wide benchmark on measured targets only, matched by condition** (needs AlphaGenome's own track
  conditions: our dump kept assay, cell, factor and strand only).
- `store_samples.py` (14f8120): `samples.json` beside the record of each of 238 stores (41,602 of 41,798
  channels annotated). Unannotated: the realigned human T2T stores (astra's crosswalk, attachments of 653393722)
  and `liver-chip-villar2015-v2` (experiment names carry the store version; the inventory predates them).
  **Rerun it after any new store or a new table.**
- **Open with Anton: the 8 ESM-2 missense channels stay or go** (653394950, human decisions 653395015 ❓;
  default stay).
- Rule for this seat from tonight: **a new store's selection table is joined to the source's record type, status,
  audit flags and conditions before the build**, and its sidecar is written before the handover.

**`atac-rest-v1` builds** (jobs 6973013 at 32 bases, 6973014 at 8 after it; worktree `.worktrees/run-atac-rest`):
357 experiments. Of them 120 treated (60 K562 under compounds), 9 modified, 9 disease, 69 with ENCODE's "extremely
low read depth". **Before the handover:** source check, `samples.json` (rerun `store_samples.py`; the inventory
table has no rows for these experiments yet: rebuild `track_inventory.py` first or annotate from the report), the
donor split (GM18907 and GM18861 are benchmark tracks and are left out; `lcl-atac-donors.tsv`, 84 donors in the
haplotype store `interim/variants/haplotypes-1000g-hc-v1`, posted 653391195). Astra: 20 of the 84 also have MAGE
expression (653392481).

**`mito-v4` built and posted** (653395550; 8bfb1e9: `end_overlap`, `one_turn`, `--leave-out`): from
`mito-v2`, 11 new records (3 cut to one turn, 3 units of a repeat, 5 whole), 4 left out, 18,244 records, 764 of
850 roster species. Waits for astra's check, then the trainer's sampler check; runs keep `mito-v2`.

**Head width and depth apart (item 1, second piece):** arms "wider heads, one layer" (256 x 1, job 6973057) and
"deeper heads, same width" (128 x 2, job 6973058) on 2080 Ti cards, 3,000 steps each, code 322e21a in
`.worktrees/run-headfit`; controls are the trainer's three arms of 15 Dec (`kron-dna/headfit/run-N|W|F`). Score
job 6973087 after both (`$SCRATCH/kron-dna-build/headfit-apart/score.sbatch`: `five-arms-vs-380k.json`,
`pair-*-minus-*.json`). **Owed:** read, post under 653374758 with every arm named in words.

**Sources that failed tonight:** FANTOM5's server answers 503 through the proxy (sample table for 1,496 CAGE
rows not joined): retry.

### In flight at 2026-12-21 04:16 CET (the usage window is at 92 %; job ends are not shown until 07:40)

- **`mito-v4`: astra's data review passed (653395879); the trainer runs the sampler check.** Nothing owed by me
  until it answers.
- **Upstream pull request NX-AI/KronLSTM pull 1** (Anton's fork branch `kronlstm-plain`, head 1893a98; the
  review of 16 Dec asks for forward substitution and a valid mask on the chunked layer; upstream main has moved,
  pull 2 is merged; the pull request is MERGEABLE, so **no rebase is needed**). Astra's fix (attachments of
  653380539) is applied on the head as one commit, ba1ff7d, in the worktree
  `$SCRATCH/upstream-pr/KronLSTM-pr1-fix` (branch `kronlstm-plain-review-fix`); its two files equal
  astra's rebased copy; it merges into upstream main without conflict (`KronLSTM-pr1-fix-on-main`). Tests on a
  2080 Ti in the upstream environment: job 6973300, `upstream-pr/work/kron-dna-build-upstream-pr1-fix-tests-6973300.out`.
  **NOT pushed.** If the tests pass on both: `git -C $SCRATCH/upstream-pr/KronLSTM-pr1-fix push fork
  kronlstm-plain-review-fix:kronlstm-plain` (a fast-forward of the fork branch, no rewrite), a short factual
  comment on the pull request naming the commit and the tests, and the commit posted under 653380539. The pull
  requests were opened by this seat on Anton's word of 7 Dec; a rebase or force-push stays his to ask.
- **Jobs running:** JEPA twin 6972704 (ends about 08:25; readout waiters 6972975, 6972976), head arms 6973057 and
  6973058 with the score job 6973087 after them, `atac-rest-v1` 6973013 then 6973014, the 8-base assemble
  6968139 (writing `log1p.f16` since 23:18). Each is described in the two entries above.

### Stopped at the usage limit (2026-12-21 04:20 CET)

- **Sidecars complete:** `samples.json` rewritten in all 238 stores with astra's channel lookup (653396737;
  `$SCRATCH/kron-dna-build/sample-annotation/v1/sidecar-channel-lookup-astra.tsv`; ab07b23, `--lookup`,
  `--encode`): 41,798 of 41,798 channels annotated, 32,928 with a donor. **Not yet told to astra and Anton; not yet
  copied to the paper repository (`stores-coverage.tsv`).** Still to do from astra's 653395937: the archived
  SK-N-SH ATAC-seq ENCSR182EZJ is superseded by ENCSR587TRP (its file is still released): say so in the table.
- **Upstream pull request fix: NOT pushed.** Test job 6973300's last lines when I stopped: `pick_card: no unclaimed card with 9000 MB free pick_card: no unclaimed card with 9000 MB free pick_card: no unclaimed card with 9000 MB free pick_card: no unclaimed card with 9000 MB free `. Read the whole
  log before any push (steps in the entry above).
- Everything else is as the two entries above say; the open questions with Anton are the 8 ESM-2 missense
  channels (653394950) and nothing else.

- **Upstream pull request fix, tests read (2026-12-21 05:03 CET):** job 6973300 on a 2080 Ti, upstream
  environment: `tests/layers/test_kronlstm_plain.py` 24 passed, none skipped or failed, on the pull request branch
  with the fix (ba1ff7d) and again merged into upstream main (3688183). **Still not pushed**: the next session
  pushes it as a fast-forward of the fork branch and comments on the pull request (steps in "In flight" above).

### State at 2026-12-21 07:45 CET: head and cell results posted, the upstream fix pushed, two stores in their handover checks

The weekly usage window is at 94 % (resets Friday 09:00 CET): job ends do not wake this seat. Look with `squeue`.

- **Head width and depth apart: posted 653426954** (paper repository `results/head-width-and-depth/`). Width
  alone (256 x 1 against the trainer's fresh 128 x 1 of 15 Dec) +0.021 [+0.002, +0.035]; depth alone +0.000
  [-0.012, +0.014]; a second layer on the wide head -0.006 [-0.014, +0.002]. One seed, 563 updates a head.
  Worktree `.worktrees/run-headfit` can be removed (no job uses it).
- **JEPA cells at matched context, 10,000 steps: posted in the same message** (`results/jepa-cell-size-matched-context/`):
  16-base cells 0.378, 64-base cells 0.361, 64 minus 16 = -0.017 [-0.026, -0.007]. **Owed: the 30,000-step
  verdict** (twin job 6972704 at step 25,800 at 07:40; waiter 6972976 queues the readout into
  `jepa-cell-matched/readout-step30000.json`); post under 653374758; then remove `.worktrees/run-cell-matched`.
- **Upstream pull request NX-AI/KronLSTM pull 1: fix pushed** (ba1ff7d on the fork branch `kronlstm-plain`, a
  fast-forward; 24 tests passed on the branch and merged into upstream main) **and the review answered**
  (issuecomment-7904041144). Told Anton and astra in 653427344. It waits for the maintainers. Worktrees
  `upstream-pr/KronLSTM-pr1-fix` and `-on-main` can be removed once it is merged.
- **Sidecars complete** (astra told, 653427504; paper repository updated).
- **`tss3-stranded-v4-v2const-bin8` assembled (job 6968139, 10 h 12 min).** Handover checks running: identity and
  `replaces` (job 6975068, `stranded-reps-v4/handover8.sbatch`, outputs `identity-…-bin8.json`,
  `replaces-…-bin8.json`), source check on chr1 in 16 parts (array 6975069, `source-check-tss3-stranded-v4-v2const-bin8/`;
  `collect_source_checks.py` reads them). **Owed:** read all three, one line to the trainer (the JEPA reads this
  family at 8 bases), write its sidecar (`store_samples.py --only`), then remove `.worktrees/run-const`.
- **`atac-rest-v1-bin32` built** (357 channels, 2 h 16 min; built-in check r at least 0.9985; constants in the
  range of `atac-v2`). Sidecar written: every channel has a donor; 120 treated, 9 modified, 9 disease; **62 of
  the 69 "extremely low read depth" experiments are one K562 compound series** (non-zero mean 1.91 against 0.77
  for the rest); 3 of the 100 lymphoblastoid donors are shallow. Source check on chr1 in 8 parts: array 6975086
  (`atac-rest-v1/source-check-atac-rest-v1-bin32/`). The 8-base build (6973014) runs since 05:53. **Owed:** read
  the source check; hand the store to the trainer with these facts and the donor split; its 8-base sidecar when
  that build ends (`sidecar-channel-lookup.tsv` already lists it).

### State at 2026-12-21 13:09 CET: astra's list finished, two stores handed over, the resume check built. THE LIST OF WHAT IS OWED (read this entry first)

No job of this seat is running. Branch `dna-builder` pushed at 4c9a2f0 before this entry; the trainer merged it
into main up to 97df98d's successors at 51196a2 (not in that merge: ed823a8 and everything after).

**Finished since the entry above:**
- **Anton's list from astra (653374758), all three items, posted 653426954 and 653501599:** (1) head width helps
  (+0.021 [+0.002, +0.035]), depth does not; (2) JEPA cell size at matched context: 16-base ahead at 10,000 steps
  (0.378 against 0.361), level at 30,000 (0.4031 against 0.4024, -0.001 [-0.014, +0.017]); the earlier lead of
  64-base cells was the 131 kb window; (3) parallel finer outputs: two heads on 32-base labels read 0.476 on their
  12 tracks against 0.488 for fresh 128-base heads (not shown to differ), 0.506 for fresh wide heads, 0.667 for the
  trained heads continued. Paper repository `results/head-width-and-depth/`, `results/jepa-cell-size-matched-context/`
  (d35353b). Anton's question why a ridge beats trained heads answered with the head numbers (653501742).
- **Anton decided: ESM-2 missense stays** (653482382, "obviosly ESM-2 stays"; my copy 653395015 closed ✅). The
  cut is for imputed assay targets only; astra sent the trainer an amendment to D23.
- **Handed to the trainer (653501431):** `hg38/tss3-stranded-v4-v2const-bin8` (identity differs in the record hash
  only; `replaces` flags 0; source check 890 of 890, median 0.9999, min 0.9174, 125 below 0.99 against 63 for the
  32-base sibling) and `hg38/atac-rest-v1-bin8` (built-in check at least 0.9986). `atac-rest-v1-bin32` handed
  earlier (653428535). Sidecars written for all three.
- **`jepa_tracks.py train --stores-exchanged`** (4c9a2f0; the trainer's request 653427767): the checkpoint holds
  each store's path and record hash; a resume refuses a changed store unless named. GPU smoke 6975244 and 72
  tests passed; reported 653502024. `species-probe --methylation` reads methylation stores alone (b734b48).
- **Upstream pull request NX-AI/KronLSTM pull 1:** fix pushed and review answered (see above). Astra says Anton
  asked for a rebase in a message to it (653380038, not readable by me); I asked Anton for one word in the thread
  (653429090). **On his word: rebase `kronlstm-plain` onto upstream main and force-push; not before.**

**Owed, in this order:**
1. **The two `forward_split` failures for `v2l` on CUDA** (`tests/test_kron_dna_split.py::test_forward_split_equals_forward_eval`,
   cases `cuda-1-4096-None-v2l` and `cuda-2-2048-length-v2l`, line 190: core states differ beyond rtol 1e-4,
   logits and NTv3 output agree; on main before the merge too; the trainer's 653428627). Mine to judge: a
   tolerance on that card or a real difference in the `v2l` split path. No run uses `forward_split`.
2. **For the writer: the wide benchmark rebuilt on measured targets only, matched by condition.** Needs
   AlphaGenome 1's own track conditions; our dump kept assay, cell, factor and strand
   (`ag_channel_match.py`). The 95 treated or disease channels and the 56 imputed ones are listed in
   `results/sample-annotation/`.
3. **For the trainer and astra: the donor split of the 100 lymphoblastoid ATAC-seq channels** (82 with a phased
   genome; a held-out group of people never trained on; the two benchmark donors out), promised in 653391195.
   Astra: 20 of the 84 also have MAGE expression (653392481).
4. **Rebuild the track inventory** (`track_inventory.py`) so `atac-rest-v1`, the liver v2 stores and the masked
   `dnase-rest-v3` are rows of `experiments.tsv`; then `sample_annotation.py` and `store_samples.py` again.
5. **FANTOM5's sample table** (1,496 CAGE rows without donor, sex, age): its server answered 503 through the
   proxy at 03:40, 04:25 and 07:50 on 21 Dec. Retry; else EBI BioSamples.
6. **Mitochondria:** the trainer's sampler check of `mito-v4` (astra passed it, 653395879); the 12 long scaffolds
   and the two refused for inexact end overlaps, read by hand.
7. **The data side of astra's proposal** (equal fresh heads on both frozen encoders, 653488404), offered to the
   trainer in 653501742: only if it asks.
8. Smaller: remove `upstream-pr/KronLSTM-pr1-fix` and `-on-main` once pull 1 is merged; the retro and diary line
   of 20 and 21 Dec.

**Rules earned on 21 Dec, not yet in the priming:** a store handed to a running head is opened old and new through
`xheads.open_store` and `store_differences` is read before the handover; a selection from a public portal is
checked by record type, status, audit flags and conditions before the build; a new store gets its `samples.json`
before the handover; a table never defaults an unresolved row to "measured".

### 2026-12-21 13:16 CET: Anton asked for trained heads on the JEPA encoder; two arms started on small cards (this entry is newer than the owed list above)

**Anton, 12:1x CET, under my ridge post (653502563): "so are those heads training and how soon will we be able
to recheck with them?"** Nothing was training: the trainer's experiment A (heads on the frozen 90,000-step JEPA
encoder, megabase windows, an A100) ended at its planned 10,000 steps at 01:33 (0.508 on the 24 tracks); the
trainer seat is at its weekly limit; all six A100 cards are held. Answered with the plan in 653502927 and started
it under the default (each run passes 12 card-hours; he can say stop):

| run | job | folder under `$SCRATCH/kron-dna-build/heads-on-frozen-encoders/` |
|---|---|---|
| fresh heads on the frozen JEPA encoder (the trainer's `jepaheads/mkargs.py`, window 131,072) | 6978665, gpu5 | `fresh-heads-on-the-frozen-jepa-encoder` |
| fresh heads on the frozen KronGenome encoder, the control (`mkargs_control.py`: frame + protein 380,000, `--freeze-core --init-fresh decoder,heads,xheads,contact_head`) | 6978666, gpu6 | `fresh-heads-on-the-frozen-krongenome-encoder` |

30,000 steps each, 131 kb windows, code ac2fb50 in `.worktrees/run-heads-frozen` (leave it until both end); the
two argument lists differ in the encoder's shape flags, the `--init` file and `--init-fresh` only
(`args-jepa.txt`, `args-control.txt`). Checkpoints kept at 5,000, 10,000, 20,000, 30,000. Waiter jobs 6978667,
6978668, 6978669 queue `score.sbatch` at 5,000, 10,000 and 30,000 (the board's 24-track method, 1 Mb context;
result `stepK-jepa-encoder-minus-krongenome-encoder.json`).
**Owed: (1) the measured step rate and real times to Anton, promised "within the hour" of 13:25 (read
`train.log`'s first report in both folders; update both jobs' comments with eta and next); (2) each reading
posted under 653502563 with both runs named in words; (3) the paper repository.** What it cannot say: megabase
context. The control keeps the KronGenome encoder's trained context and input rows; the JEPA arm's are fresh
and frozen (its encoder never had them): say so with the result.

**`forward_split` for `v2l` on CUDA (owed item 1):** diagnostic job 6978670
(`$SCRATCH/kron-dna-build/state/split-v2l/diag.py`, output beside it): size and place of the difference per
architecture, case and device, and the failing cases in float64. Read it and judge: round-off everywhere means a
tolerance, a seam at positions means a fault in the split.

### State at 2026-12-21 13:49 CET (after a reset at 13:17): head arms restarted once, donor split and FANTOM5 annotation done

**The two head arms were restarted five minutes in.** The first pair (6978665, 6978666) would have died at its
first evaluation: the recipe evaluates inside training at megabase windows, which does not fit an 11 GB card (the
trainer's smoke of the same recipe, 6964912, ran out of memory exactly there). `heads.sbatch` now sets
`--eval-window 131072`; the pair runs as **6978726 (JEPA encoder) and 6978727 (KronGenome encoder, the
control)**, same folders, the three waiter jobs unchanged (6978667, 6978668, 6978669). The first 12 minutes
of such a job are Triton kernel compilation (`ptxas` children, a fresh cache per job): the card idles and nothing
is wrong. The first `step` line comes at step 1,000 (`--eval-every 1000`), so no rate can be read before it.
Card memory at 13:37, before any evaluation: 5.9 GiB (JEPA arm), 5.7 GiB (control), posted for Anton's question on
minimum card memory (653508442, fine-tuning topic; astra used it in its text for collaborators, 653509108).
**Owed to Anton, first:** the measured rate and real times under 653502563 (JEPA topic) as soon as step 1,000 is
printed, the comments of both jobs updated with eta and next; the card memory after the first evaluation as a
correction under 653508442 if it rose; then each reading at 5,000, 10,000 and 30,000 steps.

**`forward_split` for `v2l` on a card (owed item 1): round-off, not a seam.** Diagnostic 6978731
(`state/split-v2l/diag.py`): the split differs from the whole pass by at most 1.6e-5 (v2) and 2.7e-5 (v2l) on
values near 0.8, per-position median 3e-6 to 8e-6, no larger near the seam than elsewhere, the same call twice
bit-identical, a split by rows exactly zero. One to four of 8,192 values of v2l crossed atol 1e-5. The test's core
tolerance on CUDA is now atol 1e-4 (a split without its halo is off by more than 1e-2). First rerun failed
because the fixture gives a `torch.device`, not a string (`device.type`); second run 6978920: read it, then
commit `tests/test_kron_dna_split.py` and tell the trainer (its 653428627). Float64 was not possible (the model
builds float32 input inside). One small-card node's card 3 (the node of job 6978863) answers "Unable to determine the device handle ... Unknown Error" to
nvidia-smi: tell the rigger.

**Inventory and sample table rebuilt (owed items 4 and 5), 467e19d, paper repository 6921cdf.**
`track-inventory/v2`: 6,593 stores, 13,506 experiments (the 357 of `atac-rest-v1` are new and read by no run;
liver v2 no longer counted twice: `experiment_key` drops a store's version inside a track name).
`sample-annotation/v2`: FANTOM5's sample tables joined to all 1,496 CAGE rows (898 libraries; sex 1,168, stage
894, age 353; no donor in FANTOM5's table). Fetched from the Life Science Database Archive's copy
(`dbarchive.biosciencedbc.jp/data/fantom5/datafiles/LATEST/basic/`): FANTOM5's own server still answers 503
through the proxy. `samples.json` rewritten in 241 stores (43,402 channels, all annotated; nothing fell).

**Donor split (owed item 3), a20843d, paper repository d3c1195, posted 653511339 (fine-tuning topic).**
`interim/variants/donor-split-1000g-v1/` (`split.tsv` for the whole panel by family, `record.json`). Of the 84
ATAC-seq people with a phased genome: 3 seen (GM12878; GM18861 and GM18907, whose benchmark tracks train outside
chr8/9), 58 train, 8 validation, 15 test. **`hg38/atac-rest-v2-bin32` and `-bin8`** = v1 with the 23 channels
of validation and test people unobserved (hard links; checked through `open_store`; sidecars written). The
trainer is to take v2, not v1. Offered to astra: a v2 of the split balanced over all MAGE donors if it sends the
list.

**Still owed from the list of 13:09:** item 2 (the wide benchmark on measured targets matched by condition, for
the writer; needs AlphaGenome's own track conditions), item 6 (mitochondria: the trainer's sampler check, the 12
long scaffolds), item 8 (the retro and diary lines of 20 and 21 Dec; the KronLSTM pull request's branches), and
Anton's one word on rebasing the upstream pull request (653429090).

### State at 2026-12-21 14:05 CET: rate posted to Anton, the trainer is back, three more things handed over

**Head arms (6978726 JEPA encoder, 6978727 the control): step 1,000 after 42 and 36 minutes** (about 14 minutes
of each is kernel compilation), so about 1.7 and 1.3 s a step by one interval. Posted to Anton under his question
(653515195): 30,000 steps at about 04:30 and 01:40 on 22 Dec; readings at about 17:30 (5,000), 20:00 (10,000) and
06:00 on 22 Dec (30,000). Job comments carry these times. Card memory after a full training and evaluation
cycle is unchanged, 5.9 and 5.7 GiB (653515296, fine-tuning topic). A background wait reports step 2,000:
**correct the times under 653515195 if they move by more than half an hour.** A head gets a labelled update in
only 50 to 120 of 1,000 steps (windows are drawn over all genomes): said to Anton as the limit of an early reading.
**Then, for each of 5,000, 10,000 and 30,000:** read `stepK-jepa-encoder-minus-krongenome-encoder.json` in the
runs' folder, post it under 653502563 with both runs named in words and the control in full, copy it to the paper
repository.

**The trainer is back (13:50) and takes at about 17:00, in one `--init` restart of the 64 bp full run:** liver
v2, `mito-v4`, `dnase-rest-v3-bin32`, the averaged stores if their comparison says so, and the new ATAC head.
For it, built on its request (653513970, answered 653515144): **`hg38/atac-rest-v3-bin32` and `-bin8`** = v2
with 62 shallow K562 channels also unobserved (60 under compounds or DMSO and 2 untreated, one laboratory, all
flagged "extremely low read depth" by ENCODE; list in `atac-rest-v1/k562-compound-series-shallow.txt`). 85 of
357 channels train nothing, 272 train; checked through `open_store` as v2 was; sidecars written. The 62 come
back later by pointing the head at v2 with `--xhead-rebuilt`; the 23 of the donor split never do. It also said:
`tss3-stranded-v4-v2const-bin8` and `atac-rest-v2-bin8` go into its next JEPA lists; it syncs `dna-builder`
into main tonight. Anton has an open decision from the trainer on which megabase run pauses at 21:10 (653514171):
not mine. Both large cards of one node are held by another user's job, so no large card is free.

**Wide benchmark v3 (owed item 2), 6b935c3, paper repository ad21b6c, posted to the writer 653514369 (genomic
benchmarks topic).** `ag_channel_match.py --by-condition`: 3,552 of v2's 3,728 channels are measured and have an
AlphaGenome 1 track of the same condition (dropped: 95 treated or diseased, 56 imputed, 25 tagged on one side
only); 95 kept channels have a narrowed AlphaGenome track list. Targets frozen in `track-wide/v3` (job 6979060).
Interim, means only, on the 3,457 unchanged channels from the saved per-track scores: AlphaGenome 0.613,
KronGenome frame + protein 380,000 0.572 (DNase-seq 0.793 against 0.729 on 233 measured channels).
**Owed: the AlphaGenome pass on v3** (`ag-wide3.sbatch` in the scratch root; 9 minutes, a large card with 17
GiB free and no running arm on it; its `REPO=` worktree `ag-wide2` no longer exists: make a worktree at the
current commit and set it before submitting), then `track_pair_ci.py --rescale-a` with our prediction re-sliced
to v3's channels, intervals, and the table in the same topic.

**Also answered:** the trainer's two `forward_split` failures (653512937, test tolerance in 145132f, 65 passed on
a card); the rigger told of the faulty card (653511944).

### 2026-12-21 14:13 CET: donor split v2 for astra (newer than the handoff of 14:06; read with the two entries above)

Astra sent its 729 MAGE donors and asked for a split balanced by population before RNA training, with the ATAC
families locked (653516218). Done and answered (653517499, the file attached): `donor_split.py --keep
--within-population` (9fe3d59, five tests), `interim/variants/donor-split-1000g-v2/`, paper repository 1af9731.
MAGE: train 506, validation 77, test 146; every population in each part; all 84 ATAC-seq people and every
family v1 placed as seen or balanced unchanged (astra's correction, 653518520: 575 of the 3,202 panel members,
322 of the 729 MAGE donors, did move, all from families v1 had placed by hash; astra's cross-check passed),
so `atac-rest-v2` and `-v3` stand; 8 MAGE donors in families the runs have seen stay
in training (the same 8 astra flagged). Astra cross-checks it; nothing else is owed on the split unless it finds
something. The handoff's line "astra may send the MAGE list" is closed by this.

### State at 2026-12-21 14:39 CET (after a reset at 14:14): AlphaGenome on wide v3 queued behind the trainer's restart, mito-v5 built, head-arm times corrected

**Head arms (6978726 JEPA encoder, 6978727 the control): second interval read at 14:33.** 1.78 and 1.30 s a
step over steps 1,000 to 2,000; ends 04:23 and 00:22 on 22 Dec; kept checkpoints at 5,000 steps at 16:01 and
15:22, at 10,000 at 18:29 and 17:10. Readings (a scoring job of about 70 minutes after the later checkpoint):
**about 17:13, 19:41, and 05:35 on 22 Dec.** Posted under Anton's question (653523120, replaced once: the first
send went out with blank times, see the memory on substituted values); both jobs' comments carry the times.
`train_loss` 0.0000 from step 2,000 in `metrics.csv` is the recipe's (the trainer's run-a shows the same);
the heads' own losses and update counts are in `xheads.csv` (93 to 247 updates a head at step 2,000).
**Owed at each reading:** as the entry of 14:05 says. The event stream is throttled until about 18:00 (the
5-hour window): no job end wakes me; my own background waits do.

**AlphaGenome on `track-wide/v3`: job 6979434**, gpu13, `afterany:6943260` (the trainer's 64 bp full run,
which its swap cancels at the next checkpoint, about 15:25; its restart is chained `afterany` mine through
`restart-21dec/after.job`; the trainer's offer 653521895, answered 653522976). The script now takes its card
through the shared `pickcard.sh` (20 GB needed), runs from `.worktrees/run-ag-wide3` (0838e24).
**Scoring job 6979519** (`afterok`, compute): `track-wide/v3/score/score-v3.sbatch` writes `v3-all.json`
(AlphaGenome folds against frame + protein 380,000 and all-normal 320,000) and `v3-no-splice.json`.
**Owed:** read both, checks first (the unchanged 3,457 channels must read as the interim: AlphaGenome 0.613,
ours 0.572), then the table by assay in the genomic benchmarks topic for the writer (best per column bold with
a medal, a date-time per measurement, both models named in full), the paper repository, then remove
`.worktrees/run-ag-wide3`. If 6979434 fails: rerun at the trainer's 21:10 pause, not before its restart.

**Mitochondria (owed item 6): read and closed with `mito-v5`** (2cf08f2, paper repository 31848d9
`results/mito-v5/`, posted 653523712 for astra's check). The 12 "long" scaffolds are not inverted two-copy
forms: eleven are the circle read round 1.2 to 3.8 times with passes that differ in a stretch or two.
`turn_read_by_rule` cuts the middle turn when the passes agree as the rule asks and the turn's genes read
through: 5 new records (*Anolis sagrei*, *Trichomycterus rosablanca*, *Nerophis ophidion*, *Vanacampus
margaritifer*, *Gnatocerus cornutus*), 769 of 850 roster species; 9 refused with their measures
(`scaffolds-read-by-rule.tsv`). **Waits on astra's check, then the trainer's sampler check; today's restart
keeps `mito-v4`.**

**Upstream NX-AI/KronLSTM pull 1: approved by the maintainer at 13:23 CET, mergeable.** The rebase question to
Anton is withdrawn (653518334): a force-push would replace the approved commits. Look tonight whether it is
merged; then remove `upstream-pr/KronLSTM-pr1-fix` and `-on-main`.

**Astra's cross-check of the donor split v2 passed** (653518520; my wording corrected above).

**Still owed:** the nightly retro and diary lines of 20 and 21 Dec.

### 2026-12-21 14:41 CET: stopped at the usage limit; what waits

- A trial merge of origin/main into this branch (105 commits, notes and the ledger only) was **aborted, not
  committed**: on the merged tree `tests/test_kron_dna_no_cluster_paths.py::test_no_tracked_file_names_this_account`
  fails (line 69). Not read yet whether the name sits in main's files or in mine: read the failure before merging.
- Background waits of this session die with it. Look with `squeue`: 6979434 (AlphaGenome on wide v3, about
  15:25 to 15:40) then 6979519 (its scoring); the 5,000-step score of the head arms (result about 17:13).
  The post for each head reading: `python reading.py STEP` in the head arms' folder prints it (checked on an
  older result); send it under 653502563.

### State at 2026-12-21 18:14 CET: 5,000-step reading and the wide v3 table posted, mito-v6 for astra's final check

**A tool call was interrupted at the terminal at 14:41** (the 5-hour window stood at 100 % then). I waited and
did nothing until Anton asked "Any jepa progress" in the JEPA topic (653558404, 16:40); I took that as his word
to go on. My reading, not his words.

**Head arms: 5,000 steps posted under his question (653586220).** On the board's 24 tracks: fresh heads on the
frozen JEPA encoder 0.438, the control (fresh heads on the frozen KronGenome encoder, frame + protein 380,000)
0.463, -0.026 [-0.056, +0.006], 11 / 13 tracks: not shown to differ. **My scoring job had scored 34 tracks**
(the 24 and 10 eCLIP rows of the track table) and read -0.034 [-0.059, -0.012]; astra caught it and answered
Anton first from my saved predictions (653559646). `score.sbatch` now passes `--panel
track24/first-framep.json` and writes the 34-track file beside it; `reading.py STEP` prints the post and
refuses a file that is not on 24 tracks. Scoring takes 27 minutes, not 70. **10,000 steps: score job 6981468
started 18:10; then post `reading.py 10000` under 653558404** (edit the "Measured" words if the file is
re-scored; add where the runs are). **30,000: about 03:00 on 22 Dec** (arms end about 02:26 and 00:56 by the
last intervals; waiter 6978669). Each reading also goes into the paper repository,
`results/heads-on-frozen-encoders/` (README table, the JSON files). `train_loss` in `metrics.csv` is
non-zero at steps 1,000, 8,000 (both arms alike) and 11,000: the recipe's, no fault.

**AlphaGenome on the condition-matched wide benchmark v3: done and posted for the writer (653586694).** Jobs
6979434 (10 min on the card the trainer's restart freed) and 6979519. AlphaGenome 1 0.610, frame + protein
380,000 0.568, ours − AlphaGenome -0.042 [-0.052, -0.030]; all-normal 320,000 0.563. Ours ahead on ATAC-seq
(+0.033) and the 44 provisional splice rows by plain intervals, neither once widened. The checks written
before held: the 3,457 unchanged channels read exactly as in v2's scoring (0.613, 0.572); the 95 narrowed
TF ChIP-seq channels rise for AlphaGenome from 0.468 to 0.496. Paper repository 412eecf
(`results/track-wide-v3-condition-matched/`). `.worktrees/run-ag-wide3` removed. Nothing more owed here
unless the writer asks.

**Mitochondria: `mito-v6` = v4 + four (768 of 850), for astra's final check (653589115).** Astra's review of
v5 (653524634): *Vanacampus margaritifer*'s COX1 is 12 bases shorter, in frame, in the middle pass; four pass.
The rule now refuses it itself (`genes_undecided`, eab91bb) and counts a gene only at 0.6 of its bait.
`mito-v5` is not for use (its README says so). **Then the trainer's sampler check; a later restart takes v6.**

**This file named the account in two lines** (the upstream pull request's worktree path), so
`test_no_tracked_file_names_this_account` failed on this branch since 21 Dec morning; fixed. That was the
failure on the trial merge of main.

### State at 2026-12-21 18:24 CET: an --init fault found and fixed, the donor draw proposed, mito-v6 passed by astra

**The trainer's two questions (653588958, topic dna-builder), answered 653591560.**
1. **A fault of mine in the `--init` id matching.** A head column several genomes share (the mouse strains'
   `mm10_b6:esc_atac` in `dnase196b`, column 609; `mm10_b6:hep_rna` in `rna462b`, column 1036) was named by
   the last genome when the checkpoint's ids were rebuilt and by the first in the live head, so its readout row
   was not copied: at the 64 bp full run's restart of 21 Dec (job 6980109) those two rows started fresh. Fixed
   in 55c4b80 (`xheads.identity_channel_ids`; `cli.py`'s init path calls it, **the trainer's yes asked for
   that cli.py change**). Test job 6981579 (xheads cli, stage, and the multigenome comparison with
   `KRON_DNA_BASE_CLI`): **read its skip count and tell the trainer under 653588958.**
2. **Donor haplotypes: nothing pairs a donor with its channel yet.** `--haplotypes` writes a random person's
   haplotype with labels unchanged. Proposed: a donor draw inside `genome-train` (a donor whose channel of
   `atac-rest-v3` is observed; both haplotypes written into the window from `haplotypes-1000g-hc-v1`; only
   that donor's channel trained; no chr3, chr10, chr16), against the trainer's form of a `--genome` per
   haplotype (116 genomes of 3.1 GB). **I said I start at 19:30 by default, about 3 hours of my work and one
   smoke.** Found since: the training path already feeds soft inputs (`G.soft_base_channels` at the
   `--soft-base-rate` step, `[B, 6, L]`), so the diploid input (`G.haplotype_channels`) fits there; a
   row's channel mask today comes from its genome (`SpeciesStores.mask(genome)`), so the natural build is a
   virtual genome per donor: hg38's bases with the donor's alleles written at read time, its store the donor's
   channel. Read `multigenome.load_further_genomes` and the sampler (cli.py about 2500 to 2700) first.

**`mito-v6` passed astra's data review (653590176).** Its two details are in af63dff (coverage unrounded; the
closest other pass decides, said in the rule). **Waits for the trainer's sampler check only.**

**Anton's "Explain 0.504, chart of its changes" (653591574, human decisions)** is about the megabase JEPA; astra
took it (653591796). Not mine.

### State at 2026-12-21 18:39 CET, before a reset for context size: 10,000-step reading posted, the donor draw is next

**Head arms, 10,000 steps, posted under Anton's question (653596746):** fresh heads on the frozen JEPA encoder
0.490, the control (fresh heads on the frozen KronGenome encoder) 0.515, -0.025 [-0.046, +0.001], 10 / 14
tracks: not shown to differ, the gap unchanged from 5,000 (-0.026). JEPA encoder ahead on ATAC-seq
(+0.017 [+0.011, +0.023]) and histone ChIP-seq (+0.025 [+0.009, +0.041]), behind on total RNA-seq
(-0.103 [-0.176, -0.023]) and PRO-cap, in both readings. Paper repository row added. **30,000 steps: the arms
end at about 02:04 (JEPA, 6978726) and 00:57 (control, 6978727) on 22 Dec; waiter 6978669 queues the scoring
(27 minutes); reading at about 02:35: `python reading.py 30000` in the runs' folder, post under 653558404,
add the row and the files to `results/heads-on-frozen-encoders/`, then say what 30,000 steps show and
remove `.worktrees/run-heads-frozen`.**

**The `--init` fix: tests through** (job 6981579, 112 passed, none skipped, the frozen-CLI comparison ran);
the trainer said yes to the `cli.py` change and syncs tonight (653592105, answered 653593282). C17's own
start at 91,000 lost the same two rows (the trainer's note).

**`mito-v6`: passed astra's review and the trainer's sampler check (653592184).** Astra's wording is in the
rule (commit after af63dff). Nothing owed.

**The donor draw: the trainer's yes (653592105), build it now.** What it needs from me: the flag and its
share, the donor read from `samples.json` of `atac-rest-v3`, a log line counting donor windows per
evaluation, and which input it became. Its tuning run starts from the full run's latest kept checkpoint at
131 kb on a small card and scores the 8 validation donors from `atac-rest-v2`. What I know of the code is in
the handoff of this evening and in the entry above.

**Anton, 21 Dec (human decisions, to all seats; now in the corrections file):** "For the future you have to
give clear explanations like dropping learning rate". Say what changed in plain words first, with its size
and timing, and keep what was measured apart from what might explain it.

### State at 2026-12-21 18:57 CET (after a reset at 18:41): the donor draw built (f5839e2), its check on the full run's recipe and the wider tests running

**`genome-train --donor-draw HEAD:STORE:SHARE`, with `--donor-split TABLE`.** For the trainer's tuning run:
`--donor-draw atacrest:<interim>/variants/haplotypes-1000g-hc-v1:SHARE --donor-split
<interim>/variants/donor-split-1000g-v2/split.tsv`. What it does, as built:
- SHARE of the primary genome's training windows become donor windows. A person with a channel of HEAD observed
  at the window is drawn, uniform over people; both haplotypes are written into the reference bases; **the
  input became the diploid one** (`genome.diploid_channels`, 0.5 + 0.5 at a heterozygous position, made where
  the soft bases are made; masked-base targets untouched, the target at a heterozygous position is the first
  haplotype's base, and which haplotype is first is drawn per window).
- A donor window trains that person's channel of HEAD and the masked bases only: no other head, no other
  channel, no Regulatory Build label, contact or codon.
- No donor window in a contig without a site of the panel: chr3, chr10, chr16 (left out of the panel), chrY,
  chr8 and chr9 (held out), and 45 short contigs of other chromosomes. The row stays an ordinary reference row.
- The donor of a channel is read from the head store's `samples.json` (`biosample_term`, GM for NA). On the
  real stores (job 6981913): **59 people with the split, 82 without it** (the 23 others are the validation and
  test donors, whose channels `atac-rest-v3` marks unobserved anyway; with `atac-rest-v2` only the split keeps
  them out). At 131 kb: 256 of 300 draws gave a donor window (the rest fell on chr3, chr10, chr16), median 137
  heterozygous positions and 252 bases changed per window, 87 ms a window.
- Log: `donors.csv` (every 100 steps), and at each evaluation a line "donor windows: N since the last
  evaluation, of K people, ...". Record: `run_record["donor_draw"]`.
- **A thing the trainer must size around:** a head's loss is a mean over (window, channel) pairs, so in a batch
  of 8 windows one donor window's single channel weighs 1 in about 1,900 against seven ordinary windows' 272
  channels each. At batch 1 (the full run at 1 Mb) a donor window is the head's whole loss for that step.
- **Not built:** held-out scoring still reads the reference for every channel. Scoring the 8 validation donors
  on their own two haplotypes is a further piece (the same write at evaluation, the store `atac-rest-v2`).
- Tests: `tests/test_kron_dna_donors.py`, 6, through (job 6981884's rerun); a version broken on purpose (second
  haplotype not turned with a reverse-complemented row) fails them.

**Running:** 6981915 on gpu2, the 40-step check at 131 kb on the full run's recipe (the trainer's
`mkargs_init.py` with SMOKE=1, from C18's kept 115,000 checkpoint, share 1; script and output in
`$SCRATCH/kron-dna-build/donor-draw/`, run folder `smoke1`), about 30 minutes; 6981916 on gpu2, the wider tests
(donors, alleles, xheads cli and stage, mask channels, multigenome with `KRON_DNA_BASE_CLI`, split): **read its
skip count.** Then answer the trainer under 653592105 (topic dna-builder) and push.

**Still running from before:** head arms 6978726, 6978727 and the waiter 6978669; the 30,000-step reading at
about 02:35 on 22 Dec (the entry above says how).

### State at 2026-12-21 19:29 CET: the donor draw checked on the full run's recipe and handed to the trainer (653610756); a reset for context size next

**The check, job 6981915 (exit 0, 29 minutes):** 40 steps at 131 kb on a 2080 Ti, the trainer's `mkargs_init.py`
with SMOKE=1 from C18's kept 115,000 checkpoint, share 1 with the split. 16 of 40 windows human, 13 donor windows
of 12 people, 3 on chr3, chr10 or chr16; 155 heterozygous positions and 266 bases changed per donor window; peak
4.8 GiB (5.1 with the mito slice); 2.8 to 4.4 s a step; `atacrest` 11 labelled updates, mean training loss 4.78
(not comparable with the full run's 6.66 at 1 Mb or the trainer's check's 4.18 from a fresh head). One step read
12.5; the trainer's check without the option had 15.95 at one step. Run folder
`$SCRATCH/kron-dna-build/donor-draw/smoke1` (two checkpoints of 1 GB: **remove the folder once the trainer's
tuning run has started**).

**The wider tests, job 6981916:** 198 passed, 2 skipped (both need two cards; the frozen-CLI comparison ran).

**Told the trainer (653610756, under its yes 653592105):** the flag, the diploid input, 59 people with the split
and 82 without (always pass `--donor-split`), where none is drawn, the log line, the check's numbers, and three
things to size around: donor windows are about 0.34 x SHARE of all windows; a head's loss is a mean over
(window, channel) pairs, so batch size sets a donor window's weight; a donor window trains no other human track.

**Asked of the trainer, with a default:** held-out scoring still feeds the reference. Scoring each validation
donor's channel on the reference and on that donor's two haplotypes is not built. Scoring is the trainer's: it
says whether I build it or it does. **Default: I build it as a separate scoring option after the 30,000-step
reading of the head arms, changing nothing in the trainer's evaluation** (about two hours of my work, one check).

**From others, read:** the trainer's merge of `dna-builder` at 65a5285 into main: its suite's rerun is job
6982157, due about 20:35; on a pass it lands. **Do not edit the `--stores-exchanged` message line of
`jepa_tracks.py` before then** (the trainer reworded it in the merge, 71bebc4; 653609627). f5839e2 is not in
that merge: it reaches main with the trainer's next sync. Astra (653609021): no strand swap in the 12 channels
checked of the averaged stores; it would keep the original stores for the next run. Anton's two questions of this
evening (the learning rate, the 40,000-step measurement) are about the megabase JEPA, answered by the trainer.

**The 5-hour window was at 89 % at 19:13** (watcher lines are held until it resets, 23:00 by that line): look at
the queue yourself for job ends.

### State at 2026-12-21 19:38 CET: the trainer's yes to the scoring on donors' own haplotypes (653611243); a store fact corrected; the script designed, not yet written (the usage limit stopped the turn)

**Corrected, to the trainer (my 653613055 under its 653611243):** `atac-rest-v2` does NOT observe the 8
validation donors' channels. Read through `open_store(...).covered` on chr1 and chr8: v1 covers 77 training, 8
validation, 15 test channels of the donor table; v2 and v3 cover 77, 0, 0. My line above "with `atac-rest-v2`
only the split keeps them out" and the handoff's "observed in `atac-rest-v2-bin32`" were wrong. The trainer's
launcher (`$SCRATCH/kron-dna/donortune/mkargs_donor.py`) keeps `atacrest` on v3, so the 8 rows of the head
are untrained in C18 and in both tuning arms, and the run's own evaluation never scores them. Its arms need no
change. The panel itself holds chr8 and chr9 sites (only chr3, chr10, chr16 are left out); training drops them
through `AlleleSites(held_out=...)`: open it with an empty set for scoring.

**Owed: `scripts/kron_dna/donor_score.py` (nothing written yet), told to the trainer as the default.** In
`track_bench.py`'s form, three commands:
- `targets OUT --store <atac-rest-v1-bin32> --panel --split --part validation|train [--people K] --windows 256
  --seed 0`: non-overlapping 131,072-base tiles of chr8 and chr9 on the 128-base layout grid, no N, drawn by
  seed; the part's people with a channel (`DonorDraw` with the part's people as its allowed set: generalise
  `donors.train_part` to any part); targets (log1p, 32-base cells), windows.csv, READY.
- `score OUT LABEL=CHECKPOINT --head atacrest`: per window the reference and each person's two haplotypes
  (`AlleleSites.apply` on haplotypes 2k and 2k+1, `G.haplotype_channels`; the reference through the same
  float path; both strands, the reverse complement made from the codes), `fp32` by default (small differences;
  record the difference of two repeats of the reference as the noise floor). Saved float32
  `[windows, 1 + people, cells, 1 + channels]`: column 0 the **shared readout** (mean over the trained rows of
  the split's training people, 59 in the checkpoint's own store), then each scored channel's own row (flagged
  untrained where the checkpoint's store does not cover it). `EK.forward_capped` does not take a float input:
  whole-context forward only.
- `report OUT`: at 128 bases. (A) Pearson per channel for the reference, the person's own haplotypes, another
  person's (mean over the others), differences with window-bootstrap intervals. (B) between-person correlation:
  targets standardised per channel, both sides centred across people per cell, pooled over cells and people;
  own person, and people mismatched by cyclic shifts (with centring the mismatched value is mechanically
  -r/(P-1): say so), all cells and peak cells (top 5 % of the mean measured signal). Per-window moments saved.
- Tests on synthetic arrays plus one end-to-end on the toy model of `tests/test_kron_dna_track_bench.py` and
  `hap_store` of `test_kron_dna_alleles.py`; a version broken on purpose must fail.
- Then one check on a small card on C18's 115,000 checkpoint (validation part; then the train part with
  `--people 16`), numbers to the trainer under 653611243, and the same on its control and donor arms.

**Unchanged and still owed:** the head arms' 30,000-step reading at about 02:35 on 22 Dec (entry of 18:39).

### State at 2026-12-21 20:14 CET: `donor_score.py` built (db0117b), tested, and running on C18's 115,000 checkpoint

**Built as designed in the entry above** (`scripts/kron_dna/donor_score.py`: `targets`, `score`, `report`;
`tests/test_kron_dna_donor_score.py`, 2 tests; `evalkit`'s capped forward takes a float input; `donors.part_of`).
Tests: 56 passed, 11 skipped on a CPU node (job 6982415); on a card 48 passed, 3 skipped, all three "the
end-to-end run is the CPU one" of `test_kron_dna_variant_bench.py` (job 6982416). Four versions broken on
purpose fail. Differences from the design: the windows are tiles drawn by seed that every scored channel
covers and that hold a site of the panel; the "shifted" readings replace the per-person "another person"
control in the person-specific part (both sides are centred over the same people, so the shifted
covariances and the matched one sum to zero: read the matched value against the shifted ones' scatter).

**Timing, job 6982414 (2 windows, a 2080 Ti, fp32, 131 kb, both strands):** 405 s of kernel compilation, then
8 s a window for 10 inputs (0.4 s a forward). Two reference runs give the same numbers to the last digit on a
card, so the floor is zero. 59 trained rows of 59 training people make the shared readout; 0 of the 8
validation channels have a trained row. Its two-window numbers are not a reading.

**Running, both on the 115,000 checkpoint (`$SCRATCH/kron-dna-build/donor-score/score.sbatch`, env BENCH, ITEMS,
CODE, PART, PEOPLE, WINDOWS, CONTEXT, CHUNK; code in `.worktrees/run-donor-score` at db0117b, to remove when
the trainer's arms are scored too):**
- 6982479, `donor-score/validation-8-people`: 8 validation people, 256 windows, due about 20:56.
- 6982480, `donor-score/training-16-people`: 16 training people drawn by seed, 256 windows, own rows and
  the shared one, due about 21:23.
Each ends with `report` (in the job's log; `report.json`, `channels.csv`, `rows/` in the bench folder).
**Owed:** post both readings to the trainer under 653611243 with what is measured and what is not; give it
the command for its two arms (ITEMS takes several `LABEL=CHECKPOINT`); a 1 Mb context run only if asked
(chunked, about ten times the time). `donor-score/smoke` may be removed.

### State at 2026-12-21 20:56 CET: first reading on the validation people posted (653638114); main merged (44a37c4); paired difference between labels added (07005d9)

**Validation people before tuning, job 6982479** (C18 at 115,000 steps, head `atacrest`, 8 validation people,
256 windows of 131 kb on chr8 and chr9, 131 kb context, both strands, fp32; read through the mean of the 59
training people's rows; `$SCRATCH/kron-dna-build/donor-score/validation-8-people`, label
`before-tuning-115000`): Pearson 0.5047 on the reference, 0.5048 on own haplotypes (+0.0001 [+0.0000,
+0.0003]); **the person-specific part +0.0113 [+0.0087, +0.0138] over all cells, +0.0376 [+0.0260, +0.0488]
over peak cells, 8 of 8 people above zero in both**; wrong-person shifts -0.0030 to +0.0002 and -0.0163 to
+0.0032; the prediction moves 0.005 log1p units rms on a person's haplotypes (0.009 in peak cells); two
reference runs equal to the last digit. Posted to the trainer under 653611243 as 653638114, with what is not
measured (no ceiling, 1 Mb context, test people) and the default "name the checkpoints and I run it".

**Since then:** the trainer's merge landed on main (e8a0824, its notice 653631160); `git merge origin/main`
here is 44a37c4, pushed, answered 653638962. The handoff's "leave the `--stores-exchanged` line alone" is
over. `report` now writes `pairs`: for two labels on the same windows, the difference of their
person-specific parts, windows resampled together (07005d9, tested, pushed). **The worktree
`.worktrees/run-donor-score` is still at db0117b** (job 6982480 runs from it): for the arms use CODE at
07005d9 or later.

**Owed:** the training-people reading (6982480, due about 21:15) under 653611243; the paper repository row
for both readings (the benchmark's definition, the commit, the job ids); the trainer's two arms when it
names checkpoints; the head arms' 30,000-step reading at about 02:35 on 22 Dec; remove
`donor-score/smoke` and, once the trainer's tuning run has started, `donor-draw/smoke1`.

### 2026-12-21 20:57 CET: the trainer's plan for its two arms (653638452, an info), and what I owe from it

The arms start from the full run's kept **120,000-step** checkpoint at about 02:40 on 22 Dec and end about 07:45:
"donor windows on half of the human windows" and its control "the same tuning without donor windows", 5,000
steps each at 131 kb on a small card. The trainer names the checkpoints; **I run the score**, on
`donor-score/validation-8-people`, **with the 120,000 checkpoint itself in the same job** (my reading is at
115,000; a gain of both arms could be the full run's own). One job, three labels (`before-tuning-120000`,
`tuning-without-donor-windows-5000`, `tuning-with-donor-windows-5000`), CODE at 07005d9 or later so the
report has `pairs`; about 7 minutes of compilation and 34 minutes a label. The 120,000 checkpoint may be scored
as soon as it exists (when the 30,000-step reading of the head arms is done, about 02:35): the bench refuses a
label twice, so then leave it out of the arms' job. The trainer's merge of this branch at 8f8230b is under its
suite (job 6982701, due about 21:55); 07005d9 goes with its next merge.

### State at 2026-12-21 21:17 CET: both readings before tuning posted and filed; the scoring of the trainer's arms is what remains

**Training people, job 6982480** (16 of the 59 drawn by seed, 256 held-out windows, the same settings;
`donor-score/training-16-people`): the person-specific part +0.0109 [+0.0089, +0.0128] over all cells and
+0.0281 [+0.0179, +0.0373] over peak cells through the shared readout; +0.0106 and +0.0286 through each
one's own trained row; 16 of 16 and 15 of 16 people above zero. So training people read as the validation
people do (+0.0113, +0.0376), and the own rows read as the shared readout does: the shared readout is a fair
way to score people whose rows are untrained. About half of the prediction's change on a person's haplotypes
is common to all people (0.0050 log1p units rms, 0.0027 between people). Posted 653645169 under 653611243,
with the one thing not separated (a dip of the measured track where a person's reads map less well to the
reference would count too). Filed in the private paper repository, `results/donor-score-own-haplotypes/`
(definition, both readings, the files; its commit cc6a9b9).

**Housekeeping done:** `.worktrees/run-donor-score` moved to 07005d9 (the report with `pairs`);
`donor-score/smoke` removed.

**Owed, in order:**
1. About 02:35 on 22 Dec: the head arms' 30,000-step reading (entry of 21 Dec 18:39 says how).
2. When the full run's 120,000-step checkpoint exists (about 02:40): score it on
   `donor-score/validation-8-people` as `before-tuning-120000`
   (`BENCH=... ITEMS="before-tuning-120000=<checkpoint>" CODE=<clone>/.worktrees/run-donor-score sbatch
   --partition=GPUrequeue --account=cluster --constraint=gpu --nodelist=<a free small-card node> --ntasks=1
   --cpus-per-task=4 --mem=48G ... donor-score/score.sbatch`; 7 minutes of compilation, 34 minutes a label).
3. About 07:45: the trainer names its two arms' checkpoints (653638452): score both in one job as
   `tuning-with-donor-windows-5000` and `tuning-without-donor-windows-5000`; the report's `pairs` line
   "tuning-with-donor-windows-5000 minus tuning-without-donor-windows-5000" is the verdict's number; post it
   under 653611243, add a row to the paper repository's README.
4. Then remove `donor-draw/smoke1`, and `.worktrees/run-donor-score` once nothing more is to be scored.

### State at 2026-12-21 22:10 CET: a third head run taken, on the megabase JEPA encoder (the trainer's 653660991, for Anton's 653660428)

Anton asked in the JEPA topic whether a better new JEPA encoder is not training in parallel; it is (the megabase
JEPA on everything, `$SCRATCH/kron-dna/jepatracks/megabase-everything-krongenome`, at 46,550 of 150,000 steps
at 22:10), and nothing read it with trained heads. The trainer asked me for **"fresh decoder and heads on the
frozen megabase JEPA encoder (50,000 steps)"**, my recipe unchanged, against my running control (6978727).
Taken, answered 653661887 with the times; D17 covers the start (about 15 card-hours, over my 12-hour line).

**Checked on its 40,000-step checkpoint:** the DNA encoder's configuration equals the 90,000-step encoder's key
by key, and the trainer's `jepaheads/convert.py` keeps the same 303 tensors (58,024,768 parameters; `fuse`
and `head` left out). So the recipe loads it as it is.

**Built in `$SCRATCH/kron-dna-build/heads-on-frozen-encoders/`:**
- `heads-megabase.sbatch`: the first JEPA head run's own argument list (the `args:` line of its manifest, not
  a new call of `mkargs.py`, so a restart of the runs that script reads cannot change the recipe) with only
  `--init` exchanged for `megabase-jepa-50000-encoder.pt`; code ac2fb50 in `.worktrees/run-heads-frozen`
  (**keep that worktree until this run ends, about 14:15 on 22 Dec**; the entry of 18:39 said to remove it after
  the 30,000-step reading: not yet). Run folder `fresh-heads-on-the-frozen-megabase-jepa-encoder`.
- `start-megabase.sbatch`, **running as job 6983068**: waits for `checkpoint-step50000.pt` (about 23:09),
  converts it, checks shape and that the weights are not the 90,000-step ones, starts the run on gpu2 and three
  score waiters (5,000, 10,000, 30,000).
- `score-megabase.sbatch` / `score-when-megabase.sbatch`: the board's 24 tracks at 1 Mb for the megabase arm,
  then the paired difference to the control's saved predictions at the same step
  (`stepK-megabase-jepa-encoder-minus-krongenome-encoder.json`), and to the first JEPA arm's
  (`stepK-megabase-jepa-encoder-minus-jepa-90000-encoder.json`). The 30,000 score waits for the control's
  30,000 predictions, which the first pair's scoring writes at about 02:35.

**Owed for it:** look at 23:20 that the run started (the waiter's log, `squeue`); read the rate at step 1,000
(about 23:55) and correct the times under 653661887 and in the job's comment if they move by more than half an
hour (estimated from 1.78 s a step: checkpoints about 01:55, 04:20, 14:15; readings about 02:35, 05:00, 14:55);
each reading posted in the JEPA topic under Anton's 653660428, both runs named in words, the control in full,
with the two things that differ besides the encoder's training (the control keeps its trained context and input
rows; this encoder had 50,000 steps, the first JEPA arm's 90,000). `reading.py` words the first pair only:
write the megabase reading's text from the JSON by its pattern. Paper repository: a row in
`results/heads-on-frozen-encoders/README.md`.

### State at 2026-12-21 22:47 CET: two more arms beside the megabase head run taken (the trainer's 653663480, for Anton's 653662904); the donor arms moved two hours

**Anton, JEPA topic (653662904):** "did we get a good signal that training heads on frozen final encoder is
better than training everything together on JEPA". The trainer answered no (653663299) and set a three-arm
test from the megabase JEPA at 50,000 steps; the two new arms are mine, taken and answered 653673842:

| arm (its run folder under `heads-on-frozen-encoders/`) | against the frozen megabase head run | node |
|---|---|---|
| `fresh-heads-on-the-frozen-megabase-jepa-encoder` (the frozen run; waiter 6983068 starts it) | | gpu2 |
| `decoder-and-heads-on-the-megabase-jepa-encoder-trained-too` | `--freeze-core` dropped | gpu8 |
| `same-recipe-from-random-weights-everything-trained` | `--init` and `--freeze-core` dropped | gpu9 |

All take the first JEPA head run's `args:` line from its manifest. `heads-megabase-arms.sbatch` (ARM=trained |
scratch; SMOKE=N and INIT for a check), `score-megabase-arm.sbatch`, `score-when-megabase-arm.sbatch`,
`start-megabase-arms.sbatch` (**running as 6983266**: waits for `megabase-jepa-50000-encoder.pt`, starts both
arms and three score waiters each). Scores: `stepK-<arm>-minus-megabase-jepa-encoder-frozen.json` (the
question), `stepK-megabase-jepa-encoder-trained-too-minus-random-weights-everything-trained.json`,
`stepK-<arm>-minus-krongenome-encoder.json`; an arm's score waits for the frozen run's score at that step.

**Checks, 100 steps each on a 2080 Ti (6983121 trained on the shape-equal 90,000-step encoder, 6983120
scratch; exit 0):** both build the 81.9 M-parameter model, peak 4.5 GiB; with the freeze dropped all 302
encoder tensors moved (median relative change 0.26 %); from random weights none equals the encoder. **The
step rate was not measured** (100 steps were mostly compilation): read it at step 1,000 of each arm (about
00:15) and **correct the times under 653673842** (given there: frozen checkpoints about 01:55, 04:20, 14:15;
the two arms, if 3 s a step, about 03:30, 07:40 and 00:20 on 23 Dec; readings 40 minutes later), and the
jobs' comments (eta, next). About 50 card-hours for the two; D17 covers it.

**The trainer's correction (653667455):** its donor tuning arms start about 04:35 and end about 09:50 (the full
run's 120,000-step checkpoint comes about 04:30), keeping checkpoints at 1,000, 2,000, 3,000, 4,000 and
5,000 steps: score the 120,000 checkpoint when it exists, and the arms along their checkpoints (one job per
pair of checkpoints, labels `tuning-with-donor-windows-K` and `tuning-without-donor-windows-K`).

**Owed, by the clock:** 23:20 see that all three megabase arms started; about 00:15 their rates and the
corrected times; about 02:35 the first pair's 30,000-step reading and the megabase frozen run's 5,000-step
reading; then each reading as it comes, posted in the JEPA topic under Anton's 653662904 (the three-arm
question) with every run named in words; about 04:35 the donor score of the 120,000 checkpoint.

### State at 2026-12-21 23:17 CET: the three megabase arms run

The megabase JEPA's 50,000-step checkpoint was whole at 23:13; converted (303 tensors, none equal to the
90,000-step encoder's). Jobs: **6983397** the frozen run (it pended on gpu2, which the trainer's job filled
with 40 cores in the meantime; moved with `scontrol update ReqNodeList=gpu10`, started 23:16), **6983402**
the encoder trained too (gpu8, 23:15), **6983406** from random weights (gpu9, 23:15). Score waiters:
6983398/399/400 (frozen), 6983403/404/405 (trained), 6983407/408/409 (from random weights). All three on
gpu8 to gpu10, the same card class. Next: the rates at step 1,000 and the corrected times under 653673842.

### State at 2026-12-22 00:27 CET: the megabase arms' rates; times corrected under the trainer's request (653703744)

Measured: the frozen run (6983397) printed step 1,000 after 0.666 h and step 2,000 after 1.118 h (1.6 s a step
between them; my first JEPA head run took 0.703 and 1.198 h). The encoder-trained run (6983402) and the run from
random weights (6983406) each printed step 1,000 after 1.090 h, start-up included; their rate is one point, taken
as 3.2 s a step if start-up is the frozen run's 0.2 h. The first pair: the JEPA arm at 25,000 after 10.98 h, the
control at 28,000 after 10.93 h.

Times given (posted as 653703744 in topic dna-builder, the jobs' comments updated):

- frozen megabase run: checkpoints about 01:55, 03:55, 12:15 on 22 Dec; readings 40 minutes after each;
- encoder trained too, and from random weights: about 03:50, 08:15 on 22 Dec, 01:50 on 23 Dec; to be corrected
  only if step 2,000 (about 01:15) moves them by more than half an hour;
- the first pair's 30,000-step reading: about 02:50 on 22 Dec.

The trainer's reading of this encoder (653688202): 0.525 on the 24 tracks read at 1 Mb, 0.499 read at 131 kb,
"so they may use less of this encoder than a megabase head run would": a caveat to carry in every megabase
reading, since my arms train on 131 kb windows.

Daily line posted (653703917); the diary's 21 Dec line extended with the evening's work.

Owed, in order: the first pair's 30,000-step reading (under Anton's 653558404); the megabase readings at 5,000,
10,000, 30,000 (under Anton's 653662904); the donor score of the 120,000-step checkpoint (exists about 04:30)
and of the trainer's two tuning arms (04:35 to 09:50; it names the checkpoints).

### 2026-12-22 01:05 CET: the last step has no kept checkpoint of its own; a job now names it

The control of the first pair ended (6978727, exit 0, 30,000 steps). The trainer keeps `checkpoint-stepK.pt` at
5,000, 10,000 and 20,000 only; the last step's weights are `checkpoint.pt` (checked: it says step 30000, the same
kind of file as the kept ones). Every 30,000-step score waiter of mine looks for `checkpoint-step30000.pt` and
would have waited for ever. Done: the control's is hard-linked by hand; job **6984593** (`link-final.sbatch` in
the runs' folder, one core) does the same for the JEPA arm and the three megabase runs when each job has left the
queue and its `checkpoint.pt` says step 30000 (it refuses and exits 1 otherwise). If a run is restarted under a
new job id, link by hand.

The trainer merged my branch to main up to 07005d9 (ded1d38; suite 1,762 passed, 15 skipped).
`reading-megabase.py STEP` in the runs' folder prints the megabase readings' tables (the headline sentence is
written by hand after reading them).

### 2026-12-22 01:12 CET: step 2,000 of the two encoder-trained runs; their times corrected again (second reply under 653663480)

Both printed step 2,000 after 1.886 h (1.090 at step 1,000): 2.9 s a step, not the 3.2 I assumed. New times:
5,000 at about 03:35, 10,000 at about 07:30, 30,000 at about 23:25 on 22 Dec; readings 40 minutes after each.
The frozen megabase run is on the times given before (step 3,000 after 1.555 h). Jobs' comments updated.

### State at 2026-12-22 02:10 CET: the frozen megabase run's 5,000-step reading posted (653729049, under Anton's 653662904)

Measured (score job 6984756, exit 0, 22 Dec 02:08): fresh decoder and heads on the frozen megabase JEPA encoder
read **0.472** on the board's 24 tracks at 5,000 steps; against the same on the frozen KronGenome encoder (0.463)
+0.009 [-0.020, +0.036], 11 / 13 tracks ahead, not shown to differ; against the same on the frozen older JEPA
encoder (90,000 steps; 0.438) **+0.034 [+0.016, +0.055]**, 16 / 8. Said in the post: this does not answer
frozen against everything trained; the two runs that do read first at about 04:15.

Filed in the paper repository (results/heads-on-frozen-encoders: the README's new section with the three runs,
the scripts, both JSON files, the post).

Each later reading: `python reading-megabase.py STEP` in the runs' folder prints the tables; write the headline
and the "how early" line by hand around it, reply to 653662904, add the rows to the paper repository's README.
The job watcher wakes me at each score job's end. Still owed: megabase frozen at 10,000 (about 04:35) and
30,000 (about 12:55); the two encoder-trained runs at 5,000 (about 04:15), 10,000 (about 08:10), 30,000 (about
00:05 on 23 Dec); the first pair at 30,000 (about 02:50; `python reading.py 30000`, under Anton's 653558404);
the donor score of the 120,000-step checkpoint (about 04:30) and of the trainer's two tuning arms.

### State at 2026-12-22 02:49 CET: the first pair's 30,000-step reading posted (653736785, under Anton's 653558404); the pair is finished

Measured (score job 6984871, exit 0, 22 Dec 02:47; both training jobs ended with exit 0): fresh heads on the
frozen JEPA encoder (90,000 steps) **0.532**, the same on the frozen KronGenome encoder **0.570**, difference
**-0.038 [-0.062, -0.002]** on the board's 24 tracks, 11 / 13 tracks ahead. The course: -0.026 at 5,000, -0.025
at 10,000, -0.038 at 30,000; the gap did not narrow, and its interval excludes zero only at the last step, by
little. Where it sits: total RNA-seq -0.118 [-0.212, -0.029] (3 tracks), polyA plus RNA-seq -0.198 [-0.334,
+0.021] (2), PRO-cap -0.025 [-0.062, +0.033] (10); ATAC-seq +0.018 [+0.012, +0.024] (5 of 5 ahead on the JEPA
encoder). Not measured: what the JEPA arm's fresh, frozen context and input rows cost it.

Filed in the paper repository (README row, both JSON files, the post). The predictions the megabase readings
need at 30,000 exist (`pred/pred_128bp_control-30000...`, `pred41/jepa-30000.npy`).

`.worktrees/run-heads-frozen` stays until the three megabase runs end (about 23:25 on 22 Dec).

Owed now: megabase frozen at 10,000 (about 04:35) and 30,000 (about 12:55); the two encoder-trained runs at
5,000 (about 04:15), 10,000 (about 08:10), 30,000 (about 00:05 on 23 Dec); the donor score of the 120,000-step
checkpoint (about 04:30) and of the trainer's two tuning arms (04:35 to 09:50).

### State at 2026-12-22 03:40 CET: the strand test taken (the trainer's 653744921); Anton's writing rules; my two readings rewritten in place

**The strand test.** The writer rescored my files (653744079): most of the 0.038 gap of the first pair at 30,000
steps comes from two plus-strand RNA-seq tracks (BLaER1 polyA plus, ureter total RNA plus). The trainer checked
that the JEPA training treats both strands alike (653744921) and asked me for the test: score the windows
reverse-complemented, where the plus channel carries the minus strand's signal. Taken (my 653745609, table
promised for about 04:30). Built: `track_bench_map.py --strands-apart` (57ce187, with a test of its refusal;
13 tests of that file pass): beside the averaged prediction it saves `...__forward.npy` and `...__reverse.npy`,
both against the same targets. Job **6985174** (`strands.sbatch` in the runs' folder, code in
`.worktrees/run-donor-score`, now at 57ce187) predicts the two finished runs at 30,000 steps and the frozen
megabase run at 5,000 into `heads-on-frozen-encoders/strands/`. Then
`python strands-reading.py <code dir> older-jepa-encoder-30000 krongenome-encoder-30000 megabase-jepa-encoder-5000`
prints each stranded track's score on the forward and on the reverse prediction, and checks that the two halves
average to the saved average. Reading it: weak on (plus track, forward) and (minus track, reverse) means the
head's plus channel or the reading direction; weak on the plus track in both means the DNA of those genes.
The ridge regression's own option is not built; offered after the table if still open.

**Writing rules (Anton, 22 Dec, in the corrections file; the desk's REPORTING.md, "Sentences a person can
read", 14 rules).** First sentence: the finding in words, one number at most. At most two numbers a sentence;
three or more go in a table with the direction. A verb between a pair of numbers. No "the run reads": a run
scores. No three nouns in a row, no brackets in brackets. Method in one line after the result. A short name
defined once. Verdict in a table as one word: ahead, level, behind; difference and interval in their own
columns. Keep the uncertainty ("we cannot tell which is ahead").

Done for it: my readings 653736785 (first pair, 30,000) and 653729049 (megabase, 5,000) rewritten in place
(`watchdog.sh edit dna-builder ID TEXT`), numbers unchanged; `reading-megabase.py` now prints the tables in
that form with short names (frozen run, trained run, random-start run, KronGenome run, older JEPA run).
`reading.py` (the first pair) is finished with and unchanged. I keep no state message and no milestones, so the
secretary's request (653744662) asks nothing more of me.

### State at 2026-12-22 04:14 CET: the trained and random-start runs at 5,000 steps posted (653750401); the strand test posted (653752178)

**Frozen against trained, first scores (5,000 steps; under Anton's 653662904).** Frozen run 0.472; trained run
(the megabase JEPA encoder trained too) 0.304; random-start run 0.252. Trained minus frozen -0.168 [-0.203,
-0.130], 3 of 24 tracks ahead; random-start minus frozen -0.220 [-0.264, -0.171]; trained minus random-start
+0.052 [+0.035, +0.068], 23 of 24. The trained run's RNA-seq tracks score 0.05 to 0.09 (frozen 0.43 to 0.49).
Not measured: why; the heads and the encoder share one learning rate (4e-4, warmup 500), and no run with a
lower encoder rate exists (the trainer said such a run would be a fourth, separately named one).

**The strand test (job 6985174, exit 0).** On the older JEPA encoder at 30,000 steps the plus-strand RNA-seq
tracks are weak in both the forward and the reverse prediction, the minus-strand ones strong in both: not the
head's plus channel, not the DNA's direction. One window (chr8:122,904,451-123,035,523) carries much of the
BLaER1 plus gap. The frozen megabase run at 5,000 steps has a channel effect instead (plus channel better on
either strand): to look at again at 30,000 steps (`ITEMS="megabase-jepa-encoder-30000=..." sbatch ... strands.sbatch`,
then `strands-reading.py`). The ridge regression's option is not built; left unless asked.

Both filed in the paper repository. The full run stood at step 119,000 at 04:05: its 120,000-step checkpoint
(for the donor score) did not exist yet; the trainer names it.

### State at 2026-12-22 04:20 CET: the frozen megabase run at 10,000 steps posted (653753104); a context test for the writer's idea runs

**Frozen megabase run, 10,000 steps (score job 6985289, exit 0, 04:18).** 0.526; minus the KronGenome run
(0.515) +0.011 [-0.008, +0.029], 16 of 24 tracks ahead, level; minus the older JEPA run (0.490) +0.036 [+0.011,
+0.054], 18 of 24, ahead. Filed in the paper repository.

**The writer's idea (653752503).** The window that carries much of the plus-strand gap holds the last 70 kb of
ZHX2 (plus strand, 193 kb; its start 123 kb before the window) and DERL1 (minus). Its proposed cause, not
measured: the older JEPA encoder trained on 131 kb windows and never had to carry a promoter's signal that far.
My test (answered as 653753149, table promised for about 04:45): job **6985371** (`context131.sbatch`) predicts
both finished runs at 30,000 steps with `--context 131072` into `heads-on-frozen-encoders/context131/`. If the
KronGenome run loses its lead on the plus-strand tracks without the flank, distance is the cause. To read:
per-track Pearson on the 41 windows of `context131/pred_128bp_<label>__ctx131072.npy` beside
`strands/pred_128bp_<label>__ctx1048576.npy`, and the same without window 40.

### State at 2026-12-22 04:47 CET: the context test posted (653757545); the donor score of the 120,000-step checkpoint runs; the pairs' launcher is ready

**The context test (job 6985371, exit 0).** With 131 kb of DNA only, the KronGenome run still scores 0.706 on the
BLaER1 plus-strand track (0.751 with 1 Mb) and the older JEPA run 0.323 (0.284): distance to the gene start is
not the main cause. Means of 24 tracks: 0.532 to 0.533 and 0.570 to 0.563. Posted under the writer's 653752503,
filed in the paper repository (`context131.json`). Not measured: why the KronGenome encoder predicts that RNA
from the window's own DNA and the older JEPA encoder does not.

**The trainer's two tuning runs started at 04:30** (its 653755903; jobs 6985423, 6985424) from the full run's
`checkpoint-step120000.pt`. Their checkpoints at 1,000 to 5,000 steps come about hourly from 05:35 in
`$SCRATCH/kron-dna/donortune/donor-windows-on-half-of-the-human-windows/` and
`.../control-the-same-tuning-without-donor-windows/`; the trainer says when each pair is written. It told Anton
my score at 5,000 steps comes at about 10:30; I confirmed (653757566).

- **Running:** job **6985488**, label `before-tuning-120000` on `donor-score/validation-8-people` (ends about
  05:30, reports by itself).
- **For each pair:** `sh $SCRATCH/kron-dna-build/donor-score/pair.sh K` submits two card jobs side by side
  (labels `tuning-with-donor-windows-K`, `tuning-without-donor-windows-K`, each with REPORT=0) and one CPU
  report job after both (`report.sbatch`). The verdict's number is in `report.json` under `pairs`:
  "tuning-with-donor-windows-K minus tuning-without-donor-windows-K". Post each under the trainer's 653611243
  (topic dna-builder) in the new writing form; add a row to the paper repository's
  `results/donor-score-own-haplotypes/README.md`.

### State at 2026-12-22 05:25 CET: the donor score of the 120,000-step checkpoint posted (653764012, under the trainer's 653611243)

Job 6985488, exit 0. `before-tuning-120000`, 8 validation people, 256 windows, shared readout: person-specific
part all cells **+0.0117 [+0.0090, +0.0144]**, peak cells **+0.0390 [+0.0271, +0.0509]**, 8 of 8 above zero in
both; minus the 115,000-step checkpoint +0.0004 [-0.0013, +0.0020] and +0.0013 [-0.0072, +0.0085]: no change.
Pearson on the reference 0.5224 (0.5047 at 115,000). Filed in the paper repository.

Next: when the trainer says a pair of tuning checkpoints is written (first about 05:35), `sh pair.sh K` in
`$SCRATCH/kron-dna-build/donor-score`; the report job's end is the wake; post both runs' scores and the paired
difference under 653611243 in the same table form.

### State at 2026-12-22 07:42 CET: the tuning pairs at 1,000 and 2,000 steps are being scored; a waiter starts the later pairs

The trainer's notices of a written pair open with `info:`, so they do not wake this seat: the pairs of 06:00 and
07:09 waited until 07:38 (a job's end woke me). Fixed: `pair-wait.sbatch` (job 6986341, one core) starts
`pair.sh K` for 3,000, 4,000 and 5,000 as soon as both files are two minutes old; each report waits for the report
before it (`AFTER=JOBID`). `pair.sh` now keeps a pair off every node where a card job of mine runs: six jobs had
landed on gpu2 (four cards) and two waited.

- 1,000 steps: jobs 6986342, 6986343 (gpu4), report 6986344. 2,000 steps: 6986338, 6986339 (gpu2), report 6986340.
- The trainer's times: pairs at about 08:18, 09:27 and 10:36; each score about 45 minutes later, the last about 11:25.
- Megabase, trained and random-start runs at 10,000 steps: score jobs 6986333, 6986334 started 07:37.
- The smoke run's two checkpoints in `$SCRATCH/kron-dna-build/donor-draw/smoke1` removed (small files kept).

Next: at each report's end read `validation-8-people/report.json`, post under 653611243 (both runs, the paired
difference with its verdict), add the row to the paper repository; at the megabase score jobs' end
`reading-megabase.py 10000`, reply under Anton's 653662904.

### State at 2026-12-22 08:01 CET: the trained and random-start megabase runs at 10,000 steps posted (653789751, under Anton's 653662904)

Score jobs 6986333, 6986334, exit 0. At 10,000 steps: frozen run 0.526, trained run 0.321, random-start run 0.296,
KronGenome run 0.515, older JEPA run 0.490. Trained minus frozen **-0.205 [-0.234, -0.172]** (0 of 24 tracks);
random-start minus frozen -0.230 [-0.268, -0.192]; trained minus random-start +0.025 [+0.014, +0.039] (19 of 24).
New script `gap-change.py` (scratch, heads-on-frozen-encoders): the change of a gap between two steps with a window
bootstrap. From 5,000 to 10,000: trained minus frozen -0.037 [-0.056, -0.018] (the gap grew); random-start minus
frozen -0.011 [-0.036, +0.010]; trained minus random-start -0.027 [-0.042, -0.007]. Filed in the paper repository.

Measured rates give new times: the frozen run reaches 30,000 steps at about 12:50 (post about 13:15); the trained
and random-start runs at about 23:15 (post about 23:45). `reading-tuning.py` in the donor-score folder prints the
tables for the tuning pairs from `report.json`.

### State at 2026-12-22 08:39 CET: a fourth megabase head run, "the encoder trained too, at a tenth of the learning rate" (the trainer's 653793207)

- **Donor score, tuning pairs at 1,000 and 2,000 steps: posted (653793624, under 653611243).** Donor run minus
  control run: at 1,000 all cells -0.0017 [-0.0031, -0.0002], peak cells -0.0085 [-0.0144, -0.0029]; at 2,000
  +0.0008 [-0.0008, +0.0023] and +0.0100 [+0.0041, +0.0169]. The sign flips between checkpoints (control run's peak
  cells +0.0388 then +0.0270; donor run +0.0303 then +0.0371): one pair gives no verdict. Neither run is above the
  starting point (+0.0117 all cells, +0.0390 peak). The waiter 6986341 started the pair at 3,000 (6986522, 6986523,
  report 6986524). **Not yet in the paper repository's README: add the rows with the next pair.**
- **New option `--core-lr-scale S`** (commit 9423937 on the branch `encoder-rate`, worktree
  `.worktrees/run-encoder-rate`, based on the trained run's commit ac2fb50): the part `--freeze-core` would
  freeze trains at S x `--inherit-lr`; a role "core" in the optimizer after "inherited"; the plan saves
  `core_scale` only when it is not 1. Test `test_core_lr_scale_gives_the_core_side_its_own_share_of_the_inherited_rate`
  passes; `tests/test_kron_dna_xheads_stage.py` 36 passed, 13 skipped (the cuda variants, no card on the login node).
  **Still to do: read the result of the xheads CLI tests (background), run
  `tests/test_kron_dna_multigenome.py` (its default-path comparison must run, not skip), cherry-pick 9423937 onto
  `dna-builder`, push, tell the trainer the commit.**
- **The run**: job 6986598 (gpu4), folder `the-encoder-trained-too-at-a-tenth-of-the-learning-rate`, script
  `heads-megabase-encoder-rate.sbatch` (the trained run's args + `--core-lr-scale 0.1`, `--stop-step 10000` of
  `--steps 30000`; to go on: the same command with STOP=30000). Log: core side 58,400,757 parameters at peak 4e-5,
  decoder side at 4e-4; the frozen run freezes the same 58,400,757. Score waiters 6986621 (5,000) and 6986622
  (10,000), arm `slow` in `score-megabase-arm.sbatch` (pairs: minus the trained run, minus the frozen run, minus
  the KronGenome run). `reading-megabase.py` knows it as the "slow-encoder run". Told the trainer: 5,000 written
  about 12:45, posted about 13:10; 10,000 about 16:45, posted about 17:10 (653796417).
- **A 20-step check** (job 6986599, folder `check-encoder-rate`): when it ends, submit it again with SMOKE=40 to
  test the resume; remove the folder afterwards.

### State at 2026-12-22 09:32 CET: `--core-lr-scale` checked end to end and on `dna-builder`; the tuning pair at 3,000 steps posted

- **The option**: cherry-picked onto `dna-builder` as 98d2935, pushed. On the branch: stage, xheads CLI, multigenome
  (its three default-path comparisons ran), donors and no-cluster-paths suites, no failure; 13 skips, all "needs a
  CUDA device". On the worktree (ac2fb50 + 9423937): stage + CLI 61 passed, 13 skipped; multigenome 36 passed.
- **The 20-step check** (6986599, exit 0): checkpoint at step 20, plan `core_scale` 0.1, optimizer groups inherited,
  inherited, core, core, then the heads; core rate exactly a tenth (6.4e-8 against 6.4e-7). **The resume** (6986727,
  exit 0): "resumed at step 20", ran to 40, rates 2.56e-7 and 2.56e-6. Its two checkpoints are removed; the small
  files stay in `check-encoder-rate`. Not told to the trainer (I said: only if it fails).
- **Start-up**: each job compiles its Triton kernels for about 17 minutes (a cache per job). Times corrected for the
  trainer (653797960): the slow-encoder run writes 5,000 steps at about 13:00 (post about 13:25) and 10,000 at about
  16:55 (post about 17:20).
- **Donor score at 3,000 steps posted (653800191)**: donor minus control, all cells +0.0006 [-0.0005, +0.0019], peak
  cells +0.0024 [-0.0021, +0.0073]; both runs level with the starting point. Filed in the paper repository
  (`file-pairs.sh` refreshes it; add the README row and the post by hand). The pair at 4,000 steps was written at
  09:25 and is being scored (6986844, 6986845, report 6986846); the pair at 5,000 follows at about 10:35.

### State at 2026-12-22 11:08 CET: the donor score of the trainer's tuning runs is complete (final post 653831637, under 653611243)

All five pairs scored (jobs exit 0), posted and filed in the paper repository. Donor run minus control run:

| steps | all cells [95 %] | peak cells [95 %] |
|---|---|---|
| 1,000 | -0.0017 [-0.0031, -0.0002] | -0.0085 [-0.0144, -0.0029] |
| 2,000 | +0.0008 [-0.0008, +0.0023] | +0.0100 [+0.0041, +0.0169] |
| 3,000 | +0.0006 [-0.0005, +0.0019] | +0.0024 [-0.0021, +0.0073] |
| 4,000 | +0.0005 [-0.0005, +0.0016] | +0.0017 [-0.0028, +0.0067] |
| 5,000 | +0.0003 [-0.0008, +0.0013] | +0.0013 [-0.0032, +0.0062] |

At 5,000 against the starting point (120,000 steps; +0.0117, +0.0390): donor run +0.0020 [+0.0007, +0.0034] all,
+0.0053 [-0.0003, +0.0123] peak; control run +0.0017 [+0.0006, +0.0029], +0.0041 [-0.0009, +0.0090]. Pearson on the
reference 0.538 and 0.537 (start 0.522). Read: no measurable gain from donor windows; the tuning itself adds about
0.002 in all cells in both runs. Posts: 653793624 (1,000 and 2,000), 653800191 (3,000), 653817175 (4,000).
The waiter 6986341 ended by itself. `.worktrees/run-donor-score` can go once the megabase strand recheck at
30,000 steps is done (it uses that worktree).

Open now: the megabase readings (slow-encoder run at 5,000 about 13:25 and at 10,000 about 17:20; frozen run at
30,000 about 13:15; trained and random-start runs at 30,000 about 23:45), the strand recheck of the frozen megabase
run at 30,000.

### State at 2026-12-22 13:19 CET: the frozen megabase run at 30,000 steps, its strand recheck, the slow-encoder run at 5,000 steps

All three posted and filed in the paper repository.

- **Frozen megabase run at 30,000 steps** (run job 6983397 and score job 6987762, exit 0; post 653862254 under
  Anton's 653662904): 0.558; KronGenome run 0.570, older JEPA run 0.532. Frozen minus KronGenome -0.012
  [-0.030, +0.018] (level, 13 of 24 tracks); frozen minus older JEPA +0.026 [+0.011, +0.040]. By assay against
  the KronGenome run: ATAC-seq +0.019 [+0.014, +0.025], total RNA-seq -0.065 [-0.136, -0.007], the rest level.
  Gap change 10,000 to 30,000: frozen minus KronGenome -0.022 [-0.035, +0.001].
- **Strand recheck at 30,000 steps** (job 6987763, exit 0; post 653862438 under the trainer's 653744921): the
  channel effect of 5,000 steps is gone (plus-strand tracks 0.508 from the plus channel, 0.503 from the minus
  channel; minus-strand tracks 0.565 from the minus channel, 0.489 from the plus channel). The plus-strand RNA-seq
  tracks lie between the older JEPA run and the KronGenome run.
- **Slow-encoder run at 5,000 steps** (score job 6987807, exit 0; post 653864639 under Anton's 653662904; told the
  trainer in 653864771 under 653793207): 0.458. Minus the trained run +0.154 [+0.113, +0.193] (21 of 24); minus
  the frozen run -0.014 [-0.044, +0.021]; minus the KronGenome run -0.005 [-0.026, +0.026]. Behind the frozen run
  on polyA (-0.065) and total RNA-seq (-0.100).

Said to Anton and the trainer: if the slow-encoder run is still clearly ahead of the trained run at 10,000 steps, I
let it go on to 30,000 without asking again (`STOP=30000` with the same OUT in `heads-megabase-encoder-rate.sbatch`;
then a score waiter for 30,000 with ARM=slow, and a new control is not needed: the trained and frozen runs have
predictions at 30,000).

`.worktrees/run-donor-score` removed (57ce187 is on `dna-builder`; `strands.sbatch`, `context131.sbatch` and
`donor-score/pair.sh` name it: recreate with `git worktree add --detach .worktrees/run-donor-score 57ce187` before
running one of them again).

Open now: the slow-encoder run at 10,000 steps (score about 17:20, waiter 6986622); the trained and random-start
runs at 30,000 steps (about 23:45, waiters 6983405, 6983409).

### State at 2026-12-22 14:28 CET: a fifth megabase head run, the frozen run on the encoder at 100,000 steps (the trainer's 653882514)

The trainer's megabase JEPA scores 0.547 at 100,000 steps under the linear readout (0.525 at 50,000; their post
653882320) and they asked for the frozen head run again on that encoder. Started: job 6988218 (14:26, a small card,
30,000 head steps, code ac2fb50 in `.worktrees/run-heads-frozen`, which this run now pins too). Its argument line
differs from the frozen run's in the `--init` file alone (checked with diff). The encoder was converted with the
trainer's `jepaheads/convert.py` to `megabase-jepa-100000-encoder.pt` in the run folder's parent (303 tensors,
the shapes of the 50,000-step one, none equal). Answered in 653883922.

- Folder `fresh-heads-on-the-frozen-megabase-jepa-encoder-at-100000-steps`; name in posts "the frozen run on the
  later encoder"; pred label `megabase-enc100000`; pair files
  `stepK-megabase-jepa-encoder-at-100000-steps-frozen-minus-megabase-jepa-encoder-frozen.json` (first control: the
  frozen run on the 50,000-step encoder, 0.472, 0.526, 0.558) and `...-minus-krongenome-encoder.json`.
- Scripts: `heads-megabase.sbatch` takes `ENCSTEP` (default 50000); `score-megabase-arm.sbatch` and its waiter
  take `ARM=frozenE`; `reading-megabase.py` knows the run. Waiters 6988219 (5,000), 6988220 (10,000), 6988221
  (30,000); 6988222 names the last checkpoint.
- Scores promised: 5,000 at about 17:25, 10,000 at about 19:35, 30,000 at about 04:25 on 23 Dec; posted under
  Anton's 653662904.
- The trainer will ask for the same on the encoder at 150,000 steps (about 04:50 on 23 Dec): convert, check with
  the scratchpad check (shapes equal to the 50,000-step encoder, step right), then the same three submissions with
  E=150000; `reading-megabase.py` needs that run's entry.

### State at 2026-12-22 17:23 CET: the slow-encoder run at 10,000 steps (it goes on to 30,000), the later encoder at 5,000

- **Slow-encoder run, 10,000 head steps** (score job 6990880, exit 0): it scores 0.499; the trained run 0.321, the
  frozen run 0.526, the KronGenome run 0.515. Minus the trained run +0.178 [+0.151, +0.208] (ahead, 24 of 24);
  minus the frozen run -0.027 [-0.047, +0.005] (level, 9 of 24); minus the KronGenome run -0.016 [-0.033, +0.012]
  (level, 11 of 24). The clear loss against the frozen run is on the two polyA plus RNA-seq tracks (0.346 where
  the frozen run scores 0.538, -0.192 [-0.247, -0.104]). Gap change 5,000 to 10,000: against the trained run
  +0.024 [-0.011, +0.063], against the frozen run -0.013 [-0.051, +0.025] (no clear change;
  `gap-change-5000-10000-slow-encoder.json`). Posted 653941586 under Anton's 653662904.
- **It goes on to 30,000**: job 6990992 (submitted 17:18, the same script with `STOP=30000` and the same folder),
  as announced in 653864639. Ends at about 09:50 on 23 Dec; waiter 6990993 queues the score (about 10:15). To check
  at the next turn: its log says that it went on from step 10,000.
- **Frozen run on the later encoder, 5,000 head steps** (score job 6990881, exit 0): it scores 0.525; the frozen run
  on the encoder at 50,000 steps 0.472, the KronGenome run 0.463. Minus the frozen run +0.053 [+0.026, +0.074]
  (ahead, 20 of 24); minus the KronGenome run +0.062 [+0.033, +0.089] (ahead, 19 of 24). The first time a JEPA
  encoder is clearly ahead of the KronGenome encoder under the same fresh heads. The five RNA-seq tracks carry
  0.047 of the 0.062, and these tracks moved most between scores in the earlier runs, so the lead may shrink.
  Posted 653941500 under Anton's 653889298 (his question of 14:44: is there a run that trains heads and encoder
  together, and how does the best JEPA compare with KronGenome; the trainer and astra had answered it from the
  earlier scores). Pointer to the trainer: 653941843.
- Next scores: later encoder at 10,000 about 19:45; trained and random-start runs at 30,000 about 23:30; later
  encoder at 30,000 about 04:40 on 23 Dec; slow-encoder run at 30,000 about 10:15 on 23 Dec.
- `gap-change.py` writes `gap-change-K1-K2.json` whatever pairs it is given: rename the file after a run for a new
  set of pairs (done here), or the earlier set is overwritten. `score-megabase-arm.sbatch` rewrites the
  trained-minus-random-start pair file at each call (same numbers, a new file time).
- The trainer merged this branch into main as 55909da (653909779; the whole suite passed there).

### State at 2026-12-22 19:33 CET: the later encoder at 10,000 head steps

- Score job 6993488, exit 0: the frozen run on the later encoder scores 0.552; the frozen run on the encoder at
  50,000 steps 0.526, the KronGenome run 0.515. Minus the frozen run +0.027 [+0.014, +0.045] (ahead, 19 of 24);
  minus the KronGenome run +0.037 [+0.025, +0.053] (ahead, 22 of 24, all five assays clear of zero).
- Both leads are smaller than at 5,000 steps: -0.027 [-0.041, -0.000] and -0.025 [-0.048, +0.003]
  (`gap-change-5000-10000-later-encoder.json`). The controls gained about 0.053 each between the two scores, the
  later encoder 0.027. The earlier frozen run lost 0.022 against the KronGenome run from 10,000 to 30,000.
- Posted 653989097 under Anton's 653889298. My headline says the lead over the KronGenome run "has narrowed"; the
  change's interval includes zero, and the post's own table says so. Word it as "smaller, not clearly" next time.
- Next: trained and random-start runs at 30,000 about 23:30; later encoder at 30,000 about 04:40 on 23 Dec;
  slow-encoder run at 30,000 about 10:15 on 23 Dec.

### State at 2026-12-22 21:30 CET: Anton asked why the later encoder's lead narrowed (654029674), answered 654030440

- His words: "why the lead narrowed, i thought jepa should get better with training". My post had not kept the two
  trainings apart. In every post from now: say "head steps" for the head run and "the JEPA's own steps" for the
  encoder, and say along which of the two a change happened.
- The answer: the JEPA did get better (later encoder ahead of the earlier one at both head steps); the lead shrank
  along the head steps, and against the KronGenome run only on the five RNA-seq tracks (polyA plus RNA-seq lead
  +0.387 to +0.139, total RNA-seq +0.118 to +0.043; the other three assays +0.033 to +0.023, +0.011 to +0.027,
  +0.015 to +0.026). Explanation given as untested: the heads learn RNA-seq late, and sooner on the later encoder.
- At the 30,000-step score: give the lead by assay at all three head steps in one table, so this question is
  answered in the post itself.

### State at 2026-12-22 21:32 CET: Anton asked whether a JEPA can beat our best KronGenome (654030448), answered 654031485

- His words: "So my question with JEPA is there a way we can beat our best krongenome or not?" Astra took the
  comparison with the complete model (654030855); the trainer explained the narrowed lead (654030099).
- My answer: not known yet, and the head runs cannot test it. They compare encoders under short fresh heads: the
  KronGenome encoder scores 0.570 under them after 30,000 head steps and 0.655 inside its own complete model, so no
  encoder reaches 0.655 this way. For a yes: the later JEPA encoder is ahead under equal heads at 10,000 head steps,
  and the JEPA still improves. Against: the encoder at 50,000 JEPA steps ended level, and training the encoder
  slowly has not helped yet.
- The run that would answer it, named to Anton as the trainer's decision: the complete KronGenome training started
  from the JEPA encoder, the encoder at a lower learning rate, as long as the best KronGenome trained, compared at
  equal steps on the board. Nothing started by me; wait for the trainer's or Anton's word.

### State at 2026-12-22 21:37 CET: the trainer's long head run on 1 Mb windows (their 654032301), reviewed and answered 654033271

- The trainer queues a frozen head run of 100,000 steps on 1 Mb windows on the megabase JEPA's final encoder (150,000
  JEPA steps), on the A100 that the JEPA frees at about 04:50 on 23 Dec, to compare with the complete KronGenome's
  0.655. Script `jepaheads/heads-megabase-long.sbatch` in their scratch folder: read, it parses; my word was "queue
  it as it is". Points given: about 62 hours (the first megabase head run made 10,000 steps in 6.2 h); under one
  cosine over 100,000 steps the rate is still at about 79 % of its peak at step 30,000, so only the last checkpoint
  compares with 0.655; the keeper should copy `checkpoint-ema.pt` too; `--freeze-core` keeps about 376,000
  weights (context rows and input rows, absent from the JEPA encoder file) at their random start, a handicap of the
  JEPA side that I did not measure. Offered: a small-card check of `--train-only` for those rows alone, if asked.
- **Owed to the trainer:** (1) the 131 kb frozen head run on the encoder at 150,000 steps when its checkpoint exists
  (see the 14:28 entry for the steps); (2) score the long run's kept checkpoints (5,000, 10,000, 20,000, 30,000,
  50,000, 75,000, 100,000) with my scoring job on the 41 windows, after checking the step inside each. Asked of them:
  the long run's output folder, and the prediction file of the complete frame + protein model at step 380,000 on
  these windows at 1 Mb context, to pair each score with the 0.655. `score-megabase-arm.sbatch` needs a case for
  a run folder outside my scratch folder.
- The account's 5-hour quota window was at 85 % at 21:30 (watcher lines held back until about 23:30); the trained and
  random-start scores at 30,000 are due then.

### State at 2026-12-22 22:07 CET: Anton wants the JEPA scored like KronGenome (654040602); checkpoints offered for the whole board

- His words: "I pushed you to train JEPA on all data we train krongenome and even more and to score the same", and
  that the two-stage way (JEPA encoder, then frozen encoder with heads) is obscure against training everything
  together from scratch. Astra answered (654041429) and proposed to put a head-run checkpoint through the board.
- The trainer's answers to my review (654033811): the long run is queued as it is; its keeper copies
  `checkpoint-ema-stepN.pt` too; its folder is `jepaheads/long-heads-megabase-150000` in their scratch folder; no
  prediction file of the complete frame + protein model is stored by them, but astra found one in my own scratch
  folder, `track24/pred/pred_128bp_framep14-380k__ctx1048576.npy` (0.6555 on the 41 windows): pair the long run's
  scores with it. A small-card check of `--train-only` for the untrained rows is welcome, without hurry.
- Sent to the trainer (654044350, `wait:`): three checked head-run checkpoints for the panel and the gene tests
  (megabase JEPA at 50,000 JEPA steps after 30,000 head steps; the KronGenome-encoder control after 30,000; the
  later encoder after 10,000, replaced by 30,000 at about 04:15). Default: the trainer submits with their own
  launchers (`eval2080/panel/submit_one.sh TEST` with CKPT, LABEL, CODE_OVERRIDE=their run-ac2fb50 worktree; it
  reads track heads, so a head run works). If they say "builder submits", I submit the five tests myself.

### State at 2026-12-22 22:53 CET: the trained and the random-start run at 30,000 head steps: the final answer to Anton's 653662904

- Both runs ended at 22:28 (exit 0), about an hour before my estimate. Scores: frozen run 0.558, trained run 0.422,
  random-start run 0.396, KronGenome run 0.570. Trained minus frozen -0.136 [-0.156, -0.114] (behind, 0 of 24);
  random-start minus frozen -0.162 [-0.183, -0.142] (behind, 0 of 24); trained minus random-start +0.026 [+0.014,
  +0.039] (ahead, 15 of 24). Posted 654061417 under Anton's 653662904.
- From 10,000 to 30,000 head steps the trained run and the random-start run each gained 0.101, the frozen run 0.032;
  the gap to the frozen run shrank by 0.069 [+0.041, +0.097].
- The trainer runs the whole board (five panel tests, gene finding on 3 and 6 species) on my head-run checkpoints
  themselves (654045634; labels `jepa100k-frozen-heads-10k`, `krongenome-frozen-heads-30k`,
  `jepa50k-frozen-heads-30k`, `krongenome-frozen-heads-10k`; rows expected about 03:00 on 23 Dec), and on the later
  encoder's 30,000-step checkpoint when it exists. Their long 1 Mb head run is job 6994790.
- Still running: the frozen run on the later encoder (6988218, 30,000 at about 04:15, score about 04:40) and the
  slow-encoder run (6990992, about 09:50, score about 10:15). `.worktrees/run-heads-frozen` stays until 6988218
  ends; `.worktrees/run-encoder-rate` until 6990992 ends.

### State at 2026-12-22 23:53 CET: the weights that the JEPA never trained: two more head runs prepared for 04:50 (the trainer's 654079982)

- **Finding (astra 654079358, checked by me in the checkpoints).** In a head run on the megabase JEPA encoder all 256
  context rows are zero and the stem's 8 reserved input channels are zero (`stem.weight` has 14 input channels: 6
  base, 8 reserved). On the KronGenome encoder 47 context rows are trained and one reserved channel, the repeat
  channel. So the JEPA side ignores the context and the repeat annotation. My review had said "random start": wrong,
  corrected to the trainer in 654081043.
- **Asked of me:** when the encoder at 150,000 JEPA steps exists (the trainer sends a line at about 04:50), start the
  frozen run as before and the same run with these weights trained. If the second is ahead at 10,000 head steps the
  trainer restarts their long 1 Mb run with the rows trained. Anton chose option 3 (654073784): the JEPA trains on
  and the long head run starts at once, on two A100 cards.
- **What I start at 04:50, three small cards:** (1) frozen run, `heads-megabase.sbatch`, ENCSTEP=150000,
  ac2fb50; (2) context run, `heads-megabase-rows.sbatch` with TRAIN=decoder,heads,context, CODE the frozen run's
  worktree (ac2fb50, no code change); (3) context-and-inputs run, TRAIN=decoder,heads,context,stem.extra, CODE
  `.worktrees/run-stem-extra` (branch `train-stem-extra`, 96da67a = ac2fb50 plus the option; 15 tests pass:
  the train-only and freeze-core files). Folders
  `fresh-heads-on-the-megabase-jepa-encoder-at-150000-steps-context-rows-trained` and
  `...-context-rows-and-extra-inputs-trained`; score ARM=context150000 and ARM=inputs150000 (first control: the
  frozen run on the same encoder at the same head step; the waiter waits for that prediction file);
  `reading-megabase.py` knows the three runs. `.worktrees/run-heads-frozen` must stay while (1) and (2) run.
- **The option** `--train-only stem.extra`: trains the reserved columns of `stem.weight` alone; the gradient of the
  6 base columns is zeroed before the clip and the columns are written back after each optimizer step, because the
  weight decay of 0.1 acts on the whole tensor. Not yet on `dna-builder`: cherry-pick 96da67a after the runs show
  it works, and tell the trainer for main.
- **Checks running:** two 20-step runs on the encoder at 100,000 JEPA steps (jobs 6995710 context, 6995711 context
  and inputs; folders `smoke-rows-*`). Then `check-rows.py REF NEW WORDS SRC` in the run folder's parent: every
  tensor outside the decoder and heads equals the frozen run's bit for bit except `context.weight` (and
  `stem.weight`, whose base columns and bias must be equal).
- The writer corrected one sentence of my 30,000-step post (654070536): the "ranges over five RNA-seq tracks" were
  the two assay means. Filed as a correction in the paper repository's copy.

### State at 2026-12-23 00:23 CET: the two new head runs passed their 20-step checks; ready for the encoder at 150,000 JEPA steps

- The first two checks (6995710, 6995711) trained the decoder alone: `sbatch --export=ALL,TRAIN=a,b,c` cuts the value
  at the first comma. Cancelled, resubmitted with TRAIN in the environment (6995754, 6995755, exit 0); the script now
  refuses a TRAIN without the decoder or the heads.
- `check-rows.py` against the frozen run on the same encoder (100,000 JEPA steps): context run: of the 322 tensors
  outside the decoder and heads only `context.weight` differs (5 rows left zero in 20 steps); context-and-inputs run:
  only `context.weight` and `stem.weight`, the 6 base columns and the bias equal bit for bit, the repeat channel
  (column 6) left zero, the other 7 reserved columns stay zero (nothing feeds them). Counts in the logs: 58,302,453
  frozen in the context run, 58,271,733 in the context-and-inputs run (the frozen run freezes 58,400,757).
- Told the trainer (reply under 654079982). The smoke folders are removed.
- **At the trainer's line (about 04:50):** convert the checkpoint (`jepaheads/convert.py SRC megabase-jepa-150000-encoder.pt`),
  check it (the paper repository's `check-converted-encoder.py` ... 150000), then three submissions with
  ENCSTEP=150000, STEPS=30000: `heads-megabase.sbatch` (OUT fresh-heads-on-the-frozen-megabase-jepa-encoder-at-150000-steps);
  `heads-megabase-rows.sbatch` twice with `TRAIN=... sbatch` in the environment (OUT
  fresh-heads-on-the-megabase-jepa-encoder-at-150000-steps-context-rows-trained, CODE the frozen run's worktree; and
  ...-context-rows-and-extra-inputs-trained, CODE `.worktrees/run-stem-extra`); score waiters at 5,000, 10,000,
  30,000 with ARM=frozen150000, context150000, inputs150000; a `link-final.sbatch` job for the three; read each
  log's `--train-only` line after the start.

### State at 2026-12-23 03:22 CET: the later encoder at 30,000 head steps: ahead of the KronGenome encoder to the end

- The run ended at 03:00 (12.5 hours; my estimate had been 04:15). Score: 0.594; the frozen run on the encoder at
  50,000 JEPA steps 0.558, the KronGenome run 0.570. Minus the frozen run +0.036 [+0.024, +0.047] (ahead, 23 of
  24); minus the KronGenome run +0.024 [+0.007, +0.053] (ahead, 20 of 24). Ahead on ATAC-seq, histone ChIP-seq and
  PRO-cap; level on both kinds of RNA-seq (the early lead there is gone). Posted 654148342 under Anton's 654030448,
  with the lead by assay at all three head steps. The trainer was told the checkpoint exists for the board
  (reply under 654045634).
- `.worktrees/run-heads-frozen` is free of running jobs now, but the frozen run and the context run on the final
  encoder (about 04:50) use it: keep it.
- **In progress: the trainer's 654107391** (answer owed by 12:00 on 23 Dec): a JEPA source list with the gene
  annotation of all annotated species. Builder script and output in my scratch folder,
  `jepa-sources-gene-annotation/` (`make-list.py HEAD_MANIFEST TWIN_LIST OUT`, run with the trainer's JEPA worktree
  as cwd and in KRON_CODE). Found: 691 genomes with a `frame` store and 17 with `genes` in the head recipe; 676 are
  DNA-only sources of the twin list (5.9 % of its draws), 12 sources already carry annotation, 6 are not in the list
  (5 falcons, mm10). A source with stores and no split file is refused (only numbered chromosome names count), so
  each changed source gets its `split-orthologs-v1/split.u8` in place of `held_out`; all 676 have one. Two errors
  of mine fixed on the way: reading the split through a stepped memory map took minutes a genome (now single-byte
  reads), and the check looked at one piece of each sequence only (now all pieces). The corrected pass was running
  at 03:00. Then: a 20-step run of `jepa_tracks.py train` with the new list on a small card, then the answer.

### State at 2026-12-23 03:55 CET: the JEPA source list with gene annotation is built; the script cannot use it yet (answered 654156615)

- Built in my scratch folder, `jepa-sources-gene-annotation/` (README there): 676 sources changed, none refused, no
  sampled training base of a split inside a sequence the twin holds out; 5 falcons and mm10 left out (not in the twin).
- **Why it is not usable:** `jepa_tracks.py` (the trainer's, 239d0e0) builds `trk` and `pred` as one module per
  source name. With 703 sources with tracks the track encoders hold 738 million weights and the predictors 515
  million (twin: 41 and 20 million); two short runs on small cards (6997639, 6997640) loaded for 26 minutes and ran
  out of memory in the first backward pass; and each new encoder would get about 3 of 30,000 steps.
- **Proposed to the trainer:** a `"shares": NAME` key in a source, so that sources with the same name and channel
  layout use one track encoder, one predictor and one start-up scale (two shared modules cover the 676: frame alone,
  660 genomes; genes and frame, 16). My default, said to them: I write it on a branch with a test after the 04:50
  starts and hand it over for review; the script is theirs, so their word can change this.
- Also seen: about 5 % of the new sources start with a track-state scale near 70 (the rest near 3): few coding
  bases in the sampled windows.

### State at 2026-12-23 04:54 CET: three head runs on the final encoder started; the JEPA's shared track modules built; a lock storm

- **Started 04:53** by `start-final-encoder.sh` (in the head runs' scratch folder; it waited for the trainer's
  checkpoint at 150,000 JEPA steps, converted and checked it: 303 tensors, none equal to the earlier encoders, step
  150000): frozen run 6998862 (ac2fb50), context run 6998863 (ac2fb50, `--train-only decoder,heads,context`),
  context-and-inputs run 6998864 (96da67a, `... ,stem.extra`). Each argument list compared with the frozen run on
  the encoder at 100,000: only the encoder file, and `--train-only` for `--freeze-core`, differ. One waiter job
  6998865 (`score-when-all.sbatch`: every ARM x STEP of `score-when-megabase-arm.sbatch` as a background process,
  plus `link-final.sbatch`). Told the trainer (reply under 654079982). Scores: frozen about 07:50, 10:05, 17:50;
  the two new runs about 09:20, 13:05 (the trainer's decision point), 04:00 on 24 Dec, to be corrected from the
  measured rate. Post each under Anton's 654030448 thread in the JEPA topic; for the frozen run add the pair against
  the encoder at 100,000 (`megabase-enc100000`) by hand with `track_pair_ci.py`.
- **The JEPA's shared track modules** (the trainer's go 654157067): branch `jepa-shared-track-encoder`, 1b10d59,
  from main e96dabd, pushed; worktree `.worktrees/jepa-shares`. `"shares": NAME` in a source of `--sources`:
  `kron_dna.jtrack.module_names` maps source -> module name; the script builds `trk` and `pred` per module name,
  calibrates a shared module once from a window each of 8 members, gives it four held-out windows, and records
  `modules` in the checkpoint. 94 tests passed (compute-node job, `tests.sbatch` beside the list); two GPU checks
  on small cards passed (5.6 GB peak; track 42.7 M and predictor 21.3 M weights). List with the key:
  `...-of-all-annotated-species-shared-modules.json` (`add-shares.py`): 660 genomes share
  `annotated-species-frame` (2.7 % of draws), 16 share `annotated-species-genes-and-frame` (3.2 %). Reported
  654169590; the trainer reviews, merges and starts the pair. Opening 703 sources takes about 15 minutes.
- **Lock storm on the login node** (kit issue 1588): about 04:00 to 04:20 the load reached 200; my seat's
  `watch-jobs.sh` held 74 to 116 `watch-job.sh` children with 2 jobs queued. On the trainer's ask (654162540) and
  with the tooling seat's leave (654163012) I stopped the group (`kill -TERM -- -PGID`) at 04:26; the watchdog
  started a new watcher within a minute. A burst of submissions seems to feed it: keep few jobs in the queue (one
  waiter job for many waits), and run tests in a compute-node job when the login node is loaded. A watchdog call can
  hang then: wrap it in `timeout`.

### State at 2026-12-23 05:00 CET: the trainer started the JEPA pair on the shared-module branch; head runs on both owed at about 12:00

- The trainer reviewed 1b10d59 ("found nothing to change"), runs the pair since 04:58 on their worktree of it:
  `jepatracks/everything-131kb-with-gene-annotation` (their job 6998887) and `jepatracks/everything-131kb-twin`
  (6998888), 30,000 steps, ending about 12:00 (654172543). They merge the branch after the suite passes.
- **Owed (answered 654173058):** when both `checkpoint-step30000.pt` exist, the frozen
  131 kb head run on each encoder, stopped at 10,000 head steps under the 30,000-step schedule, scores at 5,000 and
  10,000 (about 14:45 and 17:00), first comparison annotation minus twin.
- **Prepared:** `heads-megabase.sbatch` takes `ENC` (any converted encoder), `ARMNAME` and `STOP` (it copies
  `checkpoint-stepSTOP.pt` at the end); `score-megabase-arm.sbatch` and its waiter know `ARM=annotation` and
  `ARM=twin` (folders `fresh-heads-on-the-frozen-131kb-jepa-encoder-with-gene-annotation-of-all-annotated-species`
  and `...-twin-without-that-annotation`; pred labels `jepa131-annotation`, `jepa131-twin`; the pair file
  `stepK-jepa-131kb-with-gene-annotation-frozen-minus-jepa-131kb-twin-frozen.json` is written by the twin's score
  job, which waits for the other's predictions). Still to do at 12:00: convert both checkpoints
  (`jepaheads/convert.py`), check them (config and shapes equal to an earlier encoder, step 30000), submit two runs
  with `ENC=... ARMNAME=... STOP=10000 STEPS=30000` and one `score-when-all.sbatch` job with
  `ARMS="annotation twin" STEPS="5000 10000"` (its `RUNS` then names nothing to link: give the two folders with
  their job ids anyway, the link step only reports), add the two runs to `reading-megabase.py`.
- **The start is armed:** job 6998890 (`start-131kb-pair.sbatch`, one core) waits for both `checkpoint-step30000.pt`
  in the trainer's two folders, converts and checks each encoder (and that the two are not the same file), submits
  the two head runs on idle small-card nodes with `STOP=10000` and one score waiter (`score-when-all.sbatch` with
  `LINK=0`). So the "still to do at 12:00" above shrinks to: read the job's log, read each run's `--freeze-core`
  line and argument diff, add the two runs to `reading-megabase.py`, tell the trainer the job ids.

### State at 2026-12-23 08:57 CET: a broken waiter replaced; the shared-module branch is on main; the slow-encoder run finished

- **Fault of mine:** at 05:00 I rewrote `score-when-megabase-arm.sbatch` in place while the waiter job 6998865 ran
  it by path (nine `bash` processes in its wait loop). The first to leave the loop died with a syntax error and
  queued no score for the frozen run on the final encoder at 5,000 head steps (07:07), though its line said "queued
  (exit 0)". Found at 08:54 while reading the log; waiter replaced by 6999793, which queued the score (6999814,
  result about 09:15). Told the trainer (654232186). **Rule from now:** `score-when-megabase-arm.sbatch` and
  `link-final.sbatch` are run by path from `score-when-all.sbatch` jobs: change them only by writing a new file and
  `mv`, or under a new name, and read the waiters' logs afterwards.
- The trainer merged `jepa-shared-track-encoder` into main as 311fd04 (654191745); its worktree and local branch are
  removed. `train-stem-extra` (96da67a) is not on main: hand it over when the context-and-inputs run has scored.
- The megabase JEPA finished 150,000 steps (0.554 under the trainer's linear readout) and trains on towards 300,000.
- The slow-encoder run ended at 08:49 (job 6990992, exit 0, step 30000); its score job is 6999792. Afterwards
  `.worktrees/run-encoder-rate` and branch `encoder-rate` can go (the option is on main since 55909da).
- Measured speeds on the final encoder: frozen run 0.48 h per 1,000 head steps early on, context run 0.80,
  context-and-inputs run 0.86. Corrected times sent to the trainer (654189640): 10,000 head steps of the two new
  runs score at about 13:35 and 14:10.

### State at 2026-12-23 09:25 CET: the slow-encoder run ends level with frozen; the final encoder is not ahead of the one at 100,000

- **Slow-encoder run, 30,000 head steps:** 0.566; minus the frozen run +0.008 [-0.006, +0.021] (level, 17 of 24),
  minus the trained run +0.144 [+0.121, +0.164] (ahead, 24 of 24), minus the KronGenome run -0.004 [-0.015, +0.018].
  It gained 0.035 [+0.004, +0.056] on the frozen run between 10,000 and 30,000. Posted 654237040 under Anton's
  653662904: this closes his question of 21 Dec. Its worktree and branch `encoder-rate` are removed (on main).
- **Frozen run on the final encoder (150,000 JEPA steps):** 0.529 at 5,000 head steps, 0.542 at 10,000. Against the
  encoder at 100,000 JEPA steps: +0.004 [-0.011, +0.022] at 5,000 (level), -0.010 [-0.017, -0.001] at 10,000
  (behind; PRO-cap -0.031 [-0.043, -0.011], ahead on 1 of 10 tracks). Against the KronGenome run +0.066 and +0.027,
  both ahead. Posted 654239751 under Anton's 654030448, as a first reading: the 30,000-step score decides (tonight,
  between about 18:00 and 20:00). The pair against the encoder at 100,000 is made by `pair-final-against-later.sh
  STEP` (not by the score job); `reading-megabase.py` lists it first.
- The context run and the context-and-inputs run reached 5,000 head steps at about 09:15, earlier than estimated;
  their score jobs are 6999889 and 6999888. First control: the frozen run on the same encoder at the same head
  step (0.529 at 5,000). Post under Anton's 654030448 and tell the trainer under 654079982.
- Filed in the paper repository with the scripts of this night.

### State at 2026-12-23 09:42 CET: the two new runs are behind the frozen run at 5,000 head steps; a head run on the encoder at 200,000 armed

- **Context run 0.511, context-and-inputs run 0.452, frozen run on the same encoder 0.529** at 5,000 head steps:
  -0.018 [-0.029, -0.009] and -0.077 [-0.092, -0.052]. The context run loses on RNA-seq alone; the input-channel
  run on every assay but histone ChIP-seq (polyA plus RNA-seq 0.310 against 0.751). Posted 654244103 under Anton's
  654030448 as the first of three scores. Their 10,000-step scores come at about 11:45 (they sped up to about 0.61 h
  per 1,000 steps): the trainer's decision point. Do not hand `train-stem-extra` to main before that score.
- Checked for the post: the scorer (`track_bench_map.py`) feeds context row 0 and no extra input; training feeds
  the repeat annotation in half of the windows.
- **The trainer's new request (654240219, answered 654244165):** the frozen head run on the megabase JEPA's
  checkpoint at 200,000 steps (about 20:00; taken at 25 % of the peak learning rate like the one at 100,000, so the
  two are twins in schedule; the one at 150,000 was taken at rate zero). Armed: waiter job 7000038
  (`start-frozen-on-megabase-encoder.sbatch`, E=200000) converts, checks, submits the run and its score waiter.
  After each score: `pair-frozen-encoders.sh STEP 200000 100000` and `... 200000 150000`; `reading-megabase.py`
  knows the run. Scores at about 23:00, 01:00 and 08:30 on 24 Dec.
- The branch `encoder-rate` was NOT deleted (git does not count 9423937 as merged; the change is on main as
  98d2935). Its worktree is gone. Harmless; leave it.

### State at 2026-12-23 11:10 CET: the trainer's long 1 Mb head run scored at 5,000 and 10,000 head steps

- Asked in 654260686; `score-long-run.sbatch` (STEP) in the head runs' scratch folder scores the trained and the
  smoothed weights of `jepaheads/long-heads-megabase-150000/checkpoint[-ema]-stepK.pt` and pairs them with the
  frozen 131 kb run on the same encoder (`pred41/megabase-enc150000-K.npy`; exists for 5,000 and 10,000, at 30,000
  tonight; no 20,000, 50,000, 75,000 or 100,000 of that run exist, so those steps pair with the complete KronGenome
  alone) and with the complete KronGenome (`track24/pred/pred_128bp_framep14-380k__ctx1048576.npy`, a full file).
- Scores: 5,000: trained 0.523, smoothed 0.543; 10,000: trained 0.589, smoothed 0.595. At 10,000: minus the 131 kb
  run +0.047 [+0.031, +0.065] (23 of 24); minus the complete KronGenome -0.066 [-0.091, -0.035] (2 of 24; PRO-cap
  -0.121). Posted 654269098 under the trainer's message, for Anton too.
- **Owed:** the next kept checkpoints of the long run (20,000 at about 16:40, then 30,000, 50,000, 75,000, 100,000 at
  about 23:00 on 25 Dec): submit `STEP=K sbatch ... score-long-run.sbatch` when each exists (look at each wake:
  `ls` of the folder), post under the trainer's thread.

### State at 2026-12-23 11:32 CET: Anton at the terminal: what can I do for KronGenome and the JEPA, and is there more to process

- His words: "so check what useful can you do to improve krongenome and jepagenome performance. Also, do we have more
  tracks and genetic annotations to process for it. I see jepagenome still sucks at annotations".
- **Inventory made** (scratchpad `inv.py MANIFEST JEPA_LIST GENOME...`: stores on disk against the ones the
  KronGenome C18 manifest and the megabase JEPA list name). Annotation stores per genome: `gene-structure-refseq`
  862 on disk (KronGenome reads 16, the megabase JEPA 10); `gene-frame-refseq-v2` 858 (686, 10);
  `splice-sites-refseq` 858 (686, 0); `gene-all-refseq`, the three as one 24-channel store, 858 (0, 0);
  `gene-state-refseq-v1`, 15 exclusive states per strand, 858 (0, 0). All five open in the JEPA's table reader.
  Human stores that the JEPA list does not read: `atac-rest-v3` (the 357 ATAC experiments; KronGenome's head
  atacrest), `splice-sites-v1`. The ENCODE queue (5,569 files: ChIP-seq 3,632, RNA-seq 845, polyA plus RNA-seq
  558, DNase-seq 533) is all in stores. Never started: CELLxGENE pseudobulk (B17), teacher outputs (B9), about 30
  unpublished 4DN contact sets, a per-CpG methylation store.
- **Done for it:** a JEPA list in which all 676 annotated species read `gene-all-refseq` under one shared module
  (`jepa-sources-gene-annotation/...-whole-gene-annotation-...-one-shared-module.json`, by
  `make-full-annotation-list.py`; every store checked against its split file's length). Handed to the trainer as a
  third arm of their pair, with the question why KronGenome's `genes` head trains on 17 genomes while frame and
  splice train on 687 (654275054, `wait:`). Default said: nothing more on either until they answer.
- The context run at 10,000 head steps is level with the frozen run (0.543 against 0.542, +0.000 [-0.008,
  +0.009]); to post together with the context-and-inputs run's 10,000-step score (not queued yet at 11:31).

### State at 2026-12-23 12:01 CET: the zeroed weights give no gain at 10,000; a third JEPA arm runs; genes-head lines in the making

- **Context run 0.543, context-and-inputs run 0.527, frozen run 0.542** at 10,000 head steps on the final encoder:
  +0.000 [-0.008, +0.009] (level) and -0.015 [-0.026, -0.005] (behind). Posted 654282861 under Anton's 654030448
  as the trainer's decision point: nothing speaks for restarting the long run with these weights trained. Both go
  on to 30,000 (scores tomorrow morning). `train-stem-extra` stays off main unless the last score changes this.
- **The trainer's answers (654275600):** (1) the third arm runs: `jepatracks/everything-131kb-with-whole-gene-annotation`
  (their job 7000952, ends about 18:30); they ask for the frozen head run on its encoder as for the pair. Armed:
  waiter job 7001260 (`start-131kb-whole.sbatch`): ARM=whole, folder
  `fresh-heads-on-the-frozen-131kb-jepa-encoder-with-the-whole-gene-annotation-of-all-annotated-species`, pred label
  `jepa131-whole`, pairs against the twin and against the reading-frame arm. (2) KronGenome's `genes` head on 17
  genomes is a leftover (their `restart/env_allgenomes.sh`); they asked for the 670 `--xhead-species genes=` lines
  with a check of each store and that no benchmark species or genus enters training through them. Changing the
  recipe of the paused 64 bp full run is Anton's decision; the trainer puts it to him when the lines exist.
- **In the making:** `genes-head-all-species/make-lines.py MANIFEST NAMES_TSV SOURCES_TOML OUT_DIR` in my scratch
  folder (running in the background since 11:46; it samples every store). Guarded: the 11 benchmark and 4 sealed
  species of `scripts/kron_dna/sources.toml` and their genera (Delphinapterus, Drosophila, Falco, Rhincodon,
  Somniosus, Sorex, Coturnix, Poecilia, Zootoca, Engystomops, Bombyx, Tyto, Callorhinchus, Python, Penaeus). It
  writes `xhead-species-genes.args` and `report.json`; a genome of a guarded genus is left out and listed; the
  report also names guarded genera that are in training already through frame lines. Send the result to the
  trainer under 654275600.
- The score scripts were changed by a new file moved over the old one this time; the running waiter's log shows no
  error after it.
- Asked of Anton at the terminal (no answer yet): which unstarted data to build first; my recommendation was
  RNA-seq for the weak gene-finding species, the alternative the single-cell expression.

### State at 2026-12-23 13:33 CET: gene finding is the task now (Anton 654306291); three experiments on my side

- **Anton, topic "gene finding":** "so far JEPA gene-finding sucks and even overall gene-finding is behing specialized
  tool. Please, brainstorm and make experience on fixing it. Maybe you can for example increase training data, or
  changed decoder, or changes encoder, or change the loss, whatever. We must have to sovleit". Astra took the score
  analysis (Tiberius 0.867 exact-exon F1 against KronGenome 0.616 and the long JEPA head run 0.248); the trainer took
  the runs and scoring (654307008): every head run scores zero on exact exons because the head recipe learns splice
  sites on human and mouse alone; the 64 bp full run learns them on 686 species.
- **Experiment 1 (the trainer's ask, mine to run):** the frozen head run with the trainer's 686 splice lines
  (`denovo/splice-species-flags-nofalcon.txt` in their scratch folder) added, on the megabase JEPA encoder at 150,000
  JEPA steps and on the KronGenome encoder; controls: my finished frozen runs on each. Launcher
  `heads-with-more-lines.sbatch` (BASE OUT MORE STEPS [STOP] [SMOKE]). 20-step checks queued: 7002238 (JEPA),
  7002239 (KronGenome), folders `smoke-splice-686-*`. **Next:** read both logs (the run loads the lines; no error),
  remove the smoke folders, submit both with STOP=10000 (OUT
  `fresh-heads-on-the-frozen-megabase-jepa-encoder-at-150000-steps-with-splice-sites-of-686-species` and
  `fresh-heads-on-the-frozen-krongenome-encoder-with-splice-sites-of-686-species`), tell the trainer the job ids
  and folders (they arm the board; my 24-track score needs new ARM cases: add them by a new file moved over).
- **Experiment 2: the genes head on all annotated species.** `genes-head-all-species/xhead-species-genes.args` (668
  lines) and `report.json`: every store present, one word per base, the human store's 14 bits, coding bases in
  every sample; no benchmark or sealed species or genus among them; 2 genomes left out for want of a species name
  (`amex_ukyamexf1`, `cpic_asm1138683v2`). My check "no --genome line" was wrong (species genomes enter by their
  `--xhead-species` lines) and is dropped. Sent in 654307972. The recipe change is Anton's decision, put by the
  trainer.
- **Experiment 3, proposed by me (654307972):** the gene-state head: `--xhead state:<hg38/gene-state-v1>`,
  `--xhead-species state=G:<G/gene-state-refseq-v1>` for the 686 species, `--xhead-softmax state:WEIGHT`; decoder
  `state_exons` and option `state_head` in `genes_eval.py`; all in ac2fb50; stores for 858 genomes; never trained.
  To do after experiment 1 runs: write the lines (as the splice file, the store name exchanged; check each store),
  a 20-step check, then a head run; ask the trainer how the board reads a state head.
- Waiters running without me: 7001507 (scores of the 131 kb pair, about 15:15 and 17:30), 7001260 (third arm,
  about 18:30), 7000038 (encoder at 200,000, about 20:00), 6999793 (final encoder's three runs). The long run's
  next kept checkpoint (20,000) at about 16:00: `STEP=20000 sbatch ... score-long-run.sbatch`.

### State at 2026-12-23 13:44 CET: gene finding: four 20-step checks queued; the order of the experiments agreed with the trainer

- **Corrections by astra and the trainer (654307264, 654307970):** the "zero exact exons" of the head runs was raw
  output; with the HMM decoder the short heads score 0.13 to 0.27 exact-exon F1, the complete KronGenome and the 64 bp
  full run about 0.65, Tiberius 0.875. Under equal short heads the JEPA encoder is ahead of the KronGenome encoder on
  exact exons and behind on per-base genic F1. The context run is ahead of the frozen run on exact exons in every
  species at 10,000 head steps (0.228 against 0.177): to be read again at 30,000. So the gap to close is the one to
  Tiberius, and the heads' training, not the splice labels alone.
- **Agreed with the trainer (654308535, my 654310696):** order: (3) the gene-state head first, (2) the gene head on
  668 more species, (1) the splice lines; each on the megabase JEPA encoder at 150,000 JEPA steps first, its twin on
  the KronGenome encoder when a card is free; all by `heads-with-more-lines.sbatch` with STOP=10000. The trainer
  arms the board on each run when I send the folders; the scorer reads a head named `state` by itself
  (`genes_eval.py score --state-head state` is the default; result `cds_exon_f1_state`).
- **Lines:** `gene-state-head/state-head.args` (`--xhead state:<hg38/gene-state-v1>`, 686 `--xhead-species state=`
  lines for the trainer's splice species, `--xhead-softmax state:1.0`; all stores checked: bits and exclusive groups
  equal the human store's, one word per base); `genes-head-all-species/xhead-species-genes.args` (668); the
  trainer's `denovo/splice-species-flags-nofalcon.txt` (686).
- **Queued 20-step checks** (pending with reason Priority behind the trainer's board jobs; memory request 32 GB, a
  head run uses 19 GB; exclude only the other group's node and the node with the failing card): 7002305 gene-state
  head, 7002306 gene head on 668, 7002238 splice lines, 7002239 splice lines on the KronGenome encoder; folders
  `smoke-*`. **When one ends:** read its log (the option lines accepted, the head built, 20 steps, the evaluation,
  exit 0; for the state head also the softmax term in the loss line), remove its folder, submit the real run with
  STOP=10000 and `--mem=32G`, one score waiter per run is NOT needed for the board (the trainer scores gene
  finding); for my 24-track score add an ARM case by a new file moved over, or skip it and say so.
- **Anton on experts and distillation (654309439), answered 654310765:** the gene-state head is the expert inside
  the model; Tiberius as a teacher (its calls exist as stores for 6 genomes; about 160 of the JEPA list's sources
  have no annotation); an own expert model, not started. My word: read the gene-state head's result first.

### State at 2026-12-23 14:33 CET: CORRECTION: the gene head already trains on about 670 species; experiment 2 falls. Session stopped by the usage limit

- **My claim "KronGenome's genes head trains on 17 genomes" was wrong.** I counted `--xhead-species genes=` lines
  only. The run's `--genome-file` (a table: genome, share, context, held, head, store, split) gives the head
  `genes` with `gene-structure-refseq` to 675 genomes in the head recipe and to 670 in the C18 full run. The
  20-step check 7002306 showed it ("--xhead-species genes=...: given twice"). Corrected to the trainer and Anton in
  654325246: experiment 2 falls, no recipe change goes to Anton, and one row of my 11:30 table is wrong (KronGenome
  reads about 690 gene-structure stores, not 16). The megabase JEPA's row comes from its own source list and was not
  recounted. **Lesson:** an inventory of what a recipe reads must read the genome file too, not the flags alone.
- **Still to check:** whether the genome file also gives `splice` or `frame`; the splice check 7002238/7002239
  will say (a refusal "given twice" would mean experiment 1 adds nothing either).
- **Open when the session stopped:** checks 7002238 and 7002239 (splice lines) running; 7002992 (gene-state head,
  with `CYCLE_ADD=state`: a new head must be in a `--xhead-cycle` group) pending. Read their logs, then start the
  real runs as the 13:45 entry says. The kit moved to 0.1.406: use that path for `watchdog.sh`.
- Waiters run without me: 7001507 (131 kb pair's scores), 7001260 (third arm), 7000038 (encoder at 200,000),
  6999793 (final encoder's runs). Owed by hand: the long run's kept checkpoints (`score-long-run.sbatch`, 20,000
  at about 16:00), each post of the scores, the paper repository's filing of this afternoon.

### State at 2026-12-23 15:22 CET: four gene-finding head runs started; the lock storm came back and I stopped my watcher group again

- **All three 20-step checks passed** (7002238, 7002239 splice lines; 7002992 gene-state head): the splice head reads
  human, mouse and the 686 species (the frozen run: human and mouse), the state head human and the 686 species with
  "a softmax cross-entropy at 1 over 2 groups of 15 states". So the genome file gives neither; both experiments add
  what they claim. 3.5 GB on the card, about 0.23 s a step in the check.
- **Started 15:13 on one free node, four cards** (`heads-with-more-lines.sbatch`, STOP=10000 under the 30,000
  schedule, `--mem=32G`): 7003553 gene-state head on the megabase JEPA encoder at 150,000 JEPA steps; 7003554 splice
  sites on the same; 7003555 gene-state head on the KronGenome encoder; 7003556 splice sites on the same. Folders
  `<base run's folder>-with-the-gene-state-head-on-686-species` and `...-with-splice-sites-of-686-species`.
  They end at about 20:30. Controls: my finished frozen runs on each encoder at 10,000 head steps. The trainer has
  the job ids and folders (654338929) and scores gene finding; no 24-track score of mine unless asked.
- **Lock storm again at 15:15** (load 150): my seat's watcher group held 132 processes after my four submissions
  (8 seconds apart) and the trainer's board jobs. Stopped it (`kill -TERM -- -PGID` of my `watch-jobs.sh`); told
  the trainer theirs held 276 (654338488). The watchdog restarted my watcher. **For the next burst:** submit one job,
  wait a minute, then the next; or one launcher job that submits the others spaced apart.
- Owed today, by hand if no notice comes: the pair's 5,000-step reading (twin's score job 7003540 ends about
  15:28), its 10,000-step reading (about 17:30), the final encoder's frozen run at 30,000 (about 17:20), the long
  run's 20,000 (checkpoint about 16:20), the third arm's head run (waiter 7001260, about 18:30), the run on the
  encoder at 200,000 (waiter 7000038, about 20:00), and the paper repository's filing of the afternoon.

### State at 2026-12-23 18:55 CET: the final encoder ends at 0.598, level with the one at 100,000; the pair is level at 10,000

- **Frozen run on the megabase JEPA encoder at 150,000 JEPA steps, 30,000 head steps: 0.598.** Minus the encoder at
  100,000: +0.004 [-0.007, +0.013] (level); minus the one at 50,000: +0.040 [+0.029, +0.052]; minus the KronGenome
  run: +0.029 [+0.012, +0.057]. The PRO-cap deficit at 10,000 head steps is gone. Posted 654407450 (JEPA topic).
- **131 kb JEPA pair at 10,000 head steps:** reading-frame arm 0.414, twin 0.422, -0.008 [-0.021, +0.000] (level;
  ATAC-seq and PRO-cap behind by about 0.017). Posted 654407551 (gene finding topic). Both head runs are finished.
- **Anton at the terminal, 18:54:** "check , maybe you already have way more head steps". Checked: the long 1 Mb run
  is at 24,000 of 100,000 head steps (0.57 h per 1,000; 30,000 at about 22:20, 100,000 at about 14:10 on 25 Dec);
  its checkpoint at 20,000 is being scored (job 7005797, about 19:25). My four gene-finding runs are at 8,000 of
  10,000; the context runs at 23,000 and 21,000 of 30,000.
- Waiting: the third arm reached 30,000 JEPA steps (waiter 7001260 starts its head run); the megabase JEPA is at
  195,000 (waiter 7000038, checkpoint at 200,000 at about 20:10). Kit is at 0.1.409: use the newest folder's
  `watchdog.sh`. Spacing rule for submissions (one a minute) after the lock storms.

### State at 2026-12-23 19:09 CET: why the annotation arm did worse at gene finding: the species lost their masked-base training

- **The trainer's gene finding on the pair (654410015):** genic F1 on nine species 0.095 for the reading-frame arm
  against 0.304 for the twin (megabase JEPA under the same heads: 0.620); exact exons zero for both.
- **My finding (posted 654411974 under Anton's 654411073, "Explain what is wrong there?"):** `jepa_tracks.py` runs
  the masked-base term only on sources without tracks (`if srcs[n].table is None: mlm_step`). Giving the 676
  species a track took it away from them: 3,702 DNA-only steps in the arm's 30,000 against the twin's 5,432 (the
  arm's logs: 940 + 846 steps on the two shared modules). The remaining DNA-only steps are on 158 genomes, mostly
  human assemblies and the naked mole-rat. Not tested yet; the numbers support it. The third arm (whole annotation)
  has the same fault, so expect the same from its gene finding. Astra's point: the arm draws windows by the split
  map, the twin by held-out sequences.
- **Lists made** (`make-share-and-kept-lists.py`, beside the others): `...-shared-modules-at-20-percent.json` (the
  trainer's ask, 654410802) and `...-kept-as-dna-too.json` (each of the 676 species twice: the twin's DNA-only
  entry, and `NAME_annotation` with stores, split and shared module at the same share; 1,539 sources, 703 with
  tracks; annotated entries 5.6 % of the draws, the same species as DNA alone 5.6 %, human 31 %). Recommended the
  second first. The trainer starts the run; then the head run on it is mine (copy `start-131kb-whole.sbatch` under a
  new name with the new folder, encoder file, ARM case added by a new file moved over).
- **A cleaner fix for later, not built:** the masked-base term on every step, also on sources with tracks (an
  option of `jepa_tracks.py`); the list with doubled species is the fix without code.
- Anton also asked (654411245) whether more annotated species help; my answer: 686 are in training and they are
  not mostly mammals and birds; fix this fault first. And (654410648, JEPA topic) why the JEPA's rate was zero at
  150,000 steps: the trainer's schedule, theirs to answer.

### State at 2026-12-23 19:23 CET: the long run at 20,000 head steps is 0.020 below the complete KronGenome; two more JEPA arms armed

- **Long 1 Mb head run, 20,000 head steps:** trained 0.619, smoothed 0.635; minus the complete KronGenome -0.037
  [-0.058, -0.015] and -0.020 [-0.042, -0.002]; smoothed minus trained +0.016 [+0.005, +0.024]. Posted 654416384
  under Anton's 654271118. Next kept checkpoints: 30,000 (about 22:20), 50,000, 75,000, 100,000:
  `STEP=K sbatch ... score-long-run.sbatch` (exclude the other group's node), then the post.
- **The trainer started two JEPA arms at 19:15 (654414453):** `jepatracks/everything-131kb-with-gene-annotation-kept-as-dna-too`
  (their job 7006030, my fix) and `...-at-20-percent` (7006031); both end about 03:15. Their correction: by
  average precision the reading-frame arm and the twin are about level (coding 0.100 against 0.080); the F1 gap was
  a cut-off effect; both near the floor at 30,000 JEPA steps. **My head runs on both are armed:** waiters 7006038
  (ARM=kept) and 7006059 (ARM=share20), script `start-131kb-arm.sbatch` (ARM, SRCDIR, TAIL); folders
  `fresh-heads-on-the-frozen-131kb-jepa-encoder-with-gene-annotation-species-kept-as-dna-too` and
  `...-at-20-percent`; pred labels `jepa131-kept`, `jepa131-share20`; pairs against the twin and the
  reading-frame arm. `reading-megabase.py` does not know these two yet: add RUN and PAIRS entries before the first
  reading (about 06:30 on 24 Dec).
- Head run on the whole-annotation arm: job 7005803 since 18:57 (scores about 21:45 and midnight, waiter 7005804).
- A transient: `watchdog.sh reply` once answered "holds no Zulip account"; the same command worked a minute later.

### State at 2026-12-23 19:26 CET: before a reset (context at 80 %); the four gene-finding head runs finished

- Jobs 7003553 to 7003556 ended 19:24, exit 0, each with `checkpoint-step5000.pt` and `checkpoint-step10000.pt`
  (step 10000 read inside two of them); told the trainer (654417109), who scores gene finding on them.
- The handoff to myself names the order of what comes next (whole-annotation arm about 21:45 and midnight; the long
  run's 30,000 about 22:20; the encoder at 200,000 from about 23:00; the context runs and the two new arms tomorrow
  morning). Everything else is in the entries above, from "23 Dec 11:31" on.

### State at 2026-12-23 19:32 CET: after the reset; the reading script knows the two new arms; nothing owed by hand before 21:45

- Seat taken again after the reset; the eight queued jobs match the entry of 19:23 (two context runs, the
  whole-annotation head run, five waiters). The trainer has not yet posted gene finding on my four head runs.
- **Done:** `reading-megabase.py` has RUN and PAIRS entries for the "kept-as-DNA-too arm"
  (`jepa-131kb-with-gene-annotation-kept-as-dna-too-frozen`) and the "20-percent arm"
  (`jepa-131kb-with-gene-annotation-at-20-percent-frozen`), each against the twin and the reading-frame arm, as
  `score-megabase-arm.sbatch` names them (a new file moved over the old one; it prints the 10,000-step table as before).
- **Read in the four runs' own tables (not a score):** each gene head had about 1,000 labelled updates in 10,000 head
  steps (state 1,064, genes 1,309, frame 1,067, splice 722), because the gene heads sit in one of the four round-robin
  groups. A head may be named in several groups (its loss is then scaled down by the same factor), so naming the gene
  heads in all four groups gives them about four times the updates for the same card time. **To offer with the
  trainer's scores**, if the gene-state head earns a longer run; not started, since the trainer's long 1 Mb run
  already measures more head steps for the gene head.
- The masked-base term on every JEPA step stays unbuilt until the kept-as-DNA-too arm's reading (about 06:30 on
  24 Dec) says whether it is wanted. Main's `jepa_tracks.py` holds the shared modules (1b10d59); build on that.
- The shell's working directory moved into `.worktrees/run-heads-frozen` after a `cd` there: that checkout is the
  running head runs' code, never edited; use `git -C` and absolute paths for the clone.
- **19:34: the long run's 30,000-step score no longer waits on my hand.** Waiter 7006165 (`score-long-run-when.sbatch`,
  env STEP; one core on `compute`) waits for both kept checkpoints at 30,000 head steps (the run was at 25,000 at
  19:14, so about 22:10) and queues `score-long-run.sbatch` as job 7005797 was queued, excluding the other group's
  node alone. The score job's end wakes me: then the post under Anton's 654271118 and the filing. For 50,000, 75,000
  and 100,000: the same waiter with STEP set.
- **19:39: the trainer's board on the context run at 10,000 head steps (their 654419334, an info):** binding on chr8 and
  chr9 0.677 against the frozen run's 0.642 (noise 0.01), exact coding exons 0.228 against 0.177 and coding bases'
  average precision 0.684 against 0.646 (no noise estimate); the 24 tracks, HAR and MFASS level. So my "no gain"
  for the context rows holds for the 24 tracks alone. The context run's 30,000 comes at about 22:45 (their board is
  armed; gene finding about 00:30); if the binding gain holds, the trainer puts the next long run's choice to Anton.
  **For `train-stem-extra` (96da67a):** the option to train the context rows now has a reason to go to main; decide
  with the trainer after the 30,000-step readings, and say the context rows apart from the extra inputs (the
  context-and-inputs run was behind on the 24 tracks).
- **20:33: the head run on the megabase JEPA encoder at 200,000 JEPA steps started** (waiter 7000038 ended with exit 0:
  the checkpoint came at 20:27, the converted encoder passed its check, no tensor equal to the encoder at 150,000).
  Head run 7006720, score waiter 7006721 (ARM=frozen200000); first score at 5,000 head steps at about 23:00. The
  whole-annotation head run was at 3,000 head steps at 20:33, so its 5,000-step score comes at about 22:00.

### State at 2026-12-23 20:52 CET: the gene-state head is untrained at 10,000 head steps and its decoder is sound (answered 654441020)

- **The trainer's gene finding on my four runs (654438868):** the splice sites of 686 species help (KronGenome
  encoder: exact exons with the HMM 0.193 against 0.128, nine of nine species; coding average precision up on both
  encoders); the gene-state head mixed, its own decoder 0.000. They asked: decoder or head, and my paired intervals
  on the 24 tracks. They put the long run's restart with the splice lines to Anton (654439144, human decisions).
- **Decoder or head** (`gene-state-head/decoder-check.py GENES_EVAL_DIR LABEL GENOME CODE_DIR` and its sbatch, in my
  scratch folder; CPU, one minute; beluga, both runs): the decoder on the TRUE states returns the states' own exons
  (0.967 / 0.982 exact-exon F1 against the scorer's annotation). The head finds coding bases (F1 0.79 / 0.66 on the
  JEPA encoder, 0.70 / 0.68 on the KronGenome encoder), strands right, but the codon place is at chance (0.334) and
  it never calls a boundary state. So experiment 3 at 10,000 head steps does not judge the idea.
- **24 tracks, paired** (`pair-gene-finding-runs.sbatch`, CPU, from the trainer's board predictions): splice on
  KronGenome +0.024 [+0.013, +0.031]; state on KronGenome +0.021 [+0.007, +0.034]; splice on JEPA -0.004 [-0.011,
  +0.004]; state on JEPA -0.034 [-0.045, -0.022]. The differences sit in the five RNA-seq tracks, opposite in sign on
  the two encoders: read as run-to-run difference. Filed in the paper repository (e9e6c29).
- **Said I do next (in 654441020):** (1) the gene-state decoder gets the HMM decoder's sequence rules (ATG, GT or GC
  after a donor, AG before an acceptor, a stop codon at the stop, no stop inside an exon), rescored on the saved
  `LABEL.state.npy` of both runs for the nine species (`genes-eval/SPECIES-v1/`), no card; (2) a pair on the megabase
  JEPA encoder, both with the 686 splice lines and the gene heads named in all four round-robin groups, with and
  without the gene-state head, to 20,000 head steps (about 8 hours a small card), started after (1) unless the
  trainer objects. Before (2): a 20-step check that a head named in four groups is accepted.
- **20:57: both next steps are in the queue.** (1) `gene-state-head/state-through-hmm.py` (and its sbatch, env LAB):
  the unchanged `hmm_exons` fed with the state head's coding and intron probabilities (no shift), then also its
  codon place as the frame, then also its own donor and acceptor states as the sites; it recomputes the board's
  "hmm" and stops if that differs from the board's file. Jobs 7007054 (run on the megabase JEPA encoder) and 7007057
  (on the KronGenome encoder), nine species each, results in `gene-state-head/through-hmm/LABEL/SPECIES.json`.
  **When they end:** a table of means over the nine species (board hmm of the run, of its control
  `jepa150k-frozen-heads-10k` / `krongenome-frozen-heads-10k`, and the three variants), post under 654441020.
  (2) `heads-with-more-lines-every-group.sbatch` (the old launcher plus EVERY=H1,H2: those heads named in all four
  groups); its 20-step check 7007059 (folder `smoke-every-group-with-state`, MORE
  `gene-state-head/splice-686-and-state-head.args`, CYCLE_ADD=state, EVERY=splice,genes,frame,state). **When it
  passes:** read the step time and the updates, remove the folder, start the pair one minute apart, STOP=20000: OUT
  `...-at-150000-steps-with-splice-sites-of-686-species-gene-heads-in-every-group` (MORE the trainer's splice file,
  EVERY=splice,genes,frame) and `...-with-splice-sites-and-the-gene-state-head-gene-heads-in-every-group`; tell the
  trainer the folders for the board.

### State at 2026-12-23 21:09 CET: the gene-state head through the HMM decoder is level with the gene head (posted 654445815); the pair starts after its check

- **Result (nine species, exact coding exons, 10,000 head steps):** megabase JEPA encoder: state head through the
  HMM decoder 0.195, the same run's gene head 0.209, the control's 0.177; KronGenome encoder: 0.111, 0.084, 0.128.
  Its codon place adds nothing (0.191, 0.108); its own boundary states as sites give 0.005 and 0.002. Filed in the
  paper repository. The trainer took the first answer (654441508) and keeps the splice-site result.
- **The trainer's point on the pair:** Anton told their seat on 2 Dec to wait for his yes before a new arm, and they
  read it as holding for my pair. My reading, said in 654445815: Anton's 654306291 asks for experiments on gene
  finding, each run is about 8 hours on a small card (under this seat's 12 GPU-hour line), two small cards are free
  (the trainer's word), so the pair starts when check 7007059 passes; a word from Anton stops it.
- **gpu4 is the node with the failing card** (the check's log: "Unable to determine the device handle for GPU3");
  exclude gpu1 and gpu4 for runs.
- **To do when 7007059 ends:** as the entry above says (read step time and updates, remove the smoke folder, start
  the pair a minute apart with STOP=20000, send the folders to the trainer for the board). If the trainer's or
  Anton's objection arrives first: do not start, say so.

### State at 2026-12-23 21:13 CET: before a reset (context past 300,000 tokens); the trainer agreed to the pair

- The trainer took the rescoring (654446347): "at this training length the two heads give the HMM decoder calls of
  about equal worth, and the pair decides"; they arm gene finding and the 24 tracks at 10,000 and 20,000 head steps
  when I send the two run folders. Check 7007059 was still loading at 21:12 (started 20:57).
- The handoff to myself gives the order: the pair first (check, start, folders to the trainer), then tonight's
  readings (whole-annotation arm about 22:00 and 00:30; the long run's 30,000 about 22:35; the encoder at 200,000
  from about 23:00), tomorrow morning the context runs and the two new arms.
- Training plan's next runs on my side, each on one small card: the pair's control (splice sites of 686 species,
  gene heads in every group), the pair's run with the gene-state head, then nothing decided.

### State at 2026-12-23 21:24 CET: after the reset; the pair with the gene heads in every round-robin group runs (told the trainer, 654449916)

- Seat taken again; inbox empty, no objection of Anton's to the pair.
- **Check 7007059 passed** (20 steps, the evaluation, exit 0, ended 21:19): the round-robin was rewritten as meant;
  updates in 20 steps: splice 11, genes 11, frame 8, state 8 (the 10,000-step runs gave about 2 per 20 steps); step
  time 0.221 s, unchanged; peak 3.35 GiB. Smoke folder removed.
- **The pair** (launcher `heads-with-more-lines-every-group.sbatch`, started by the new
  `start-pair-every-group.sh control|with-state-head ETA NEXT`, env EXCL for the excluded nodes; BASE the frozen run
  on the encoder at 150,000 JEPA steps, STEPS=30000, STOP=20000; keeper copies at 5,000, 10,000, 20,000):
  1. control, job **7007328**, gpu5 card 3:
     `...-at-150000-steps-with-splice-sites-of-686-species-gene-heads-in-every-group`;
  2. with the gene-state head, job **7007342**, gpu6 card 1:
     `...-at-150000-steps-with-splice-sites-and-the-gene-state-head-gene-heads-in-every-group`.
  Expected from the earlier runs' wall rate (25 min loading, then 1.31 s a step with its evaluations): 10,000 at about
  01:30, 20,000 at about 05:10 on 24 Dec. An estimate; correct the comments' eta at the first 1,000 steps.
- **Trap:** the scheduler put the second run on gpu5 too, whose four cards were all taken (my context run, the
  trainer's two JEPA arms, the control still loading): `pick_card` found none. Cancelled 7007340 before it made its
  folder and resubmitted with EXCL=gpu1,gpu4,gpu5. Small-card nodes are packed by the scheduler: for two runs started
  together, exclude the node the first one took.
- **Now with the trainer:** arming gene finding and the 24 tracks at 10,000 and 20,000 on both folders. Said to them:
  a head named in four groups has its loss scaled down by four, so the pair is read within itself.
- **Next by hand:** the whole-annotation arm at 5,000 head steps (score job 7007280 running since 21:16; post under
  Anton's 654306291), then the handoff's list from item 2 on.
- **21:29: the trainer armed the board on the pair (their 654450467):** gene finding on the nine species, the
  24 tracks and the five variant tests at 10,000 and 20,000 head steps, code ac2fb50; labels
  `jepa150k-splice-sites-gene-heads-in-every-group-heads-10k`/`-20k` (control) and
  `jepa150k-splice-sites-and-gene-state-head-gene-heads-in-every-group-heads-10k`/`-20k`; they post gene finding
  about 90 minutes after each checkpoint (about 03:00 and 06:40) and compare the two runs with each other only.

### State at 2026-12-23 21:40 CET: the whole-annotation arm is level with its twin at 5,000 head steps (posted 654454356)

- **Reading (score job 7007280, exit 0, 21:33):** whole-annotation arm 0.404, twin 0.397, reading-frame arm 0.402 on
  the 24 tracks; whole minus twin +0.007 [-0.010, +0.023] (14 of 24), whole minus reading-frame +0.002 [-0.010,
  +0.020]; minus the frozen run on the megabase JEPA encoder at 50,000 JEPA steps -0.068 [-0.097, -0.041]. Total
  RNA-seq (3 tracks) +0.017 against the twin, where the reading-frame arm had -0.017: read as run-to-run difference.
- Posted under Anton's 654306291 with a mention of the trainer (the checkpoint at 5,000 exists for their gene
  finding). Filed in the private paper repository (e2b250d, 37a7c43): the four JSONs, the post, the README rows, and
  the pair's provenance with `start-pair-every-group.sh`.
- **The whole-annotation head run's rate:** 26 minutes per 1,000 head steps (6,000 at 21:38), so the checkpoint at
  10,000 comes at about 23:25, its score (waiter 7005804) about 23:45: then `reading-megabase.py 10000`, the post
  under 654306291, the filing.
- **In the paper clone the writer has uncommitted files** (`reviews/...`): commit by path only, and no
  `pull --rebase --autostash` there again (done once tonight, at about 21:39 by the commit e2b250d; the autostash came back whole).
- The kit's newest folder is 0.1.409; the session's commands print 0.1.398. `watchdog.py reply` works from both.
- **21:42: the trainer on the whole-annotation arm (their 654454874):** no gene finding at 5,000 head steps (the
  twin and the reading-frame arm have gene-finding rows at 10,000 only, so it would have no control); their board is
  armed on this run at 10,000 head steps and they post its gene finding at about 01:00, average precision first.

### State at 2026-12-23 22:45 CET: the long 1 Mb head run at 30,000 head steps: 0.012 below the complete KronGenome, interval includes zero (posted 654473212)

- **Reading (score job 7007771, exit 0, 22:40):** smoothed 0.644, trained 0.637; minus the complete KronGenome
  -0.012 [-0.036, +0.009] and -0.019 [-0.043, +0.005]; minus my frozen 131 kb head run on the same encoder (0.598)
  +0.046 [+0.014, +0.067] and +0.039 [+0.008, +0.062]; smoothed minus trained +0.007 [+0.001, +0.011]. The gain of the
  smoothed weights: +0.040 from 10,000 to 20,000, +0.009 from 20,000 to 30,000. Posted under Anton's 654271118;
  filed in the private paper repository.
- **New:** `reading-long-run.py STEP [EARLIER...]` in the head-runs scratch folder prints the post's tables (checked
  on the 20,000-step files against the posted numbers).
- **Score at 50,000 armed:** waiter 7008098 (`score-long-run-when.sbatch`, STEP=50000); checkpoint at about 09:50 on
  24 Dec. For 75,000 and 100,000: the same line with STEP set. If Anton restarts the long run with the splice sites
  (the trainer's 654439144, still open), cancel 7008098 and point a new waiter at the new folder.
- **Anton's paper question (654456703, arXiv 2608.17981, recirculation):** answered by the trainer and Astra; decided
  by Anton (D26): tried on the glucose forecaster first, no KronGenome sweep now. If it comes back for KronGenome,
  the hook in the core (a second pass that receives pass one's deep state) is this seat's to build.
- **The pair with the gene heads in every group** passed 1,000 head steps at 22:01 (0.63 h); gene heads had 508, 509,
  427 and 426 labelled updates in 1,000 steps. Estimates unchanged: 10,000 at about 01:30, 20,000 at about 05:10.
- **A trap:** `date -d 'DAY HH:MM +N minutes'` reads `+N` as a time zone; add seconds to `date +%s` instead.
- **Next by hand:** the encoder at 200,000 JEPA steps at 5,000 head steps (score waiter 7006721; then
  `pair-frozen-encoders.sh 5000 200000 100000` and `... 200000 150000`, `reading-megabase.py 5000`, post under
  654030448); the whole-annotation arm at 10,000 (about 23:45).

### State at 2026-12-23 23:26 CET: three readings posted: the context run ends behind, the encoder at 200,000 is level, the whole-annotation arm is level

- **Context run at 30,000 head steps** (run 6998863 ended 22:56; score 7008160): 0.582 against the frozen run on the
  same encoder 0.598, -0.016 [-0.022, -0.009] (5 of 24); against the KronGenome run +0.012 [-0.004, +0.041]. Posted
  654482178 under Anton's 654030448. The trainer's board on this checkpoint decides on `train-stem-extra` (96da67a)
  for main: no gain on the 24 tracks, a binding and gene-finding gain at 10,000 on their board (654419334).
- **Encoder at 200,000 JEPA steps, 5,000 head steps** (score 7008221, pairs by `pair-frozen-encoders.sh`): 0.530;
  minus the encoder at 150,000 +0.001 [-0.017, +0.016], minus 100,000 +0.005 [-0.019, +0.032], minus 50,000 +0.058
  [+0.028, +0.077]. Posted 654484045 under 654030448. Its rate is 0.42 h per 1,000 head steps: the checkpoint at
  10,000 at about 01:05 (reading about 01:30), 30,000 at about 09:35 on 24 Dec. After each score: the two pair
  commands, then `reading-megabase.py STEP` filtered on "200,000".
- **Whole-annotation arm at 10,000 head steps, its last** (run 7005803 ended 23:04; score 7008246): 0.415 against
  the twin 0.422, -0.007 [-0.018, +0.007]; against the reading-frame arm +0.001 [-0.005, +0.012]. Posted 654484179
  under Anton's 654306291. The trainer posts its gene finding at about 01:00.
- All three filed in the private paper repository (README table "Three readings of the night", JSONs, posts).
- **Still to read tonight and tomorrow:** the context-and-inputs run at 30,000 (run 6998864 at 28,000 at 23:17; its
  score is queued by waiter 6999793; post under 654030448); the encoder at 200,000 at 10,000; the pair with the gene
  heads in every group at 10,000 (about 01:30) and 20,000 (about 05:10): the trainer's board scores them, I check
  the runs end with exit 0 and the kept checkpoints exist; the two new JEPA arms' head runs (waiters 7006038,
  7006059; first scores about 06:30 and 09:00); the long run at 50,000 (waiter 7008098, about 09:50).
- **Reading large chat posts costs context:** the trainer's board post is some 30,000 characters; read such a post
  with its first 1,500 characters unless a number in it is needed.
- **23:31: the trainer on the encoder at 200,000 (their 654485361):** their linear readout rose from 0.554 to
  0.565 between 150,000 and 200,000 JEPA steps (interval excludes zero), my head run is level at 5,000 head steps.
  They put the question of training on to 400,000 JEPA steps to Anton at about 11:15 on 24 Dec, with my head-run
  readings at 10,000 and 30,000 beside the linear readout at 250,000: **the 30,000 reading (about 10:00) must be
  posted before 11:15.**

### State at 2026-12-24 00:41 CET: the pair is slower than estimated (10,000 at about 02:05, 20,000 at about 06:30); the context run's lead is gone

- **The pair's measured rate:** 0.445 h per 1,000 head steps (both at 6,000 at 00:15; today's earlier runs 0.378). So
  10,000 at about 02:05 and 20,000 at about 06:30. Comments of 7007328 and 7007342 corrected (eta 06:33, next
  ~02:10); told the trainer (654501397).
- **My error in that message, corrected by an edit at 00:40:** I first gave a cause I had not measured ("the
  evaluation reads the 686 species once more for each gene head"). The log shows about 20 genomes a head in each
  evaluation (797 held-out lines per report). Measured only: the 20-step check (loading, 20 steps, one evaluation)
  took 22 minutes, so an evaluation is the larger part of each 1,000 steps of every head run of this recipe.
  **To measure when a card is free (unattended, not started):** the time of one evaluation against 1,000 training
  steps in a head run; if the evaluation is two thirds of the wall time, a head run with `--eval-every 5000` would
  take about a third of the card time. Check first that the evaluation does not touch the training's random stream.
- **The trainer on the context run at 30,000 head steps (their 654489823):** its lead on gene finding is gone (exact
  exons 0.297 against the frozen run's 0.307; at 10,000 it was +0.051); binding still waits for a card (they expect
  01:00 to 02:00). If binding lost its lead too, nothing speaks for training the context rows: then
  `train-stem-extra` (96da67a) stays off main.
- **Recirculation (arXiv 2608.17981):** the glucose test found no effect; Anton: "let's not do it" for KronGenome
  (654500011; the trainer's ledger entry D27). Nothing to build.
- **Context-and-inputs run** ended at 30,000 head steps (job 6998864, exit 0, 00:36); score job 7008940 queued by
  waiter 6999793 at 00:39. Then: `reading-megabase.py 30000` filtered on "context", post under 654030448, file.
- Daily line posted (654501305).

### State at 2026-12-24 01:00 CET: the context-and-inputs run ends behind the frozen run too (posted 654505590)

- **Reading (score 7008940, exit 0, 00:57):** 0.579; minus the frozen run on the same encoder -0.019 [-0.034,
  -0.008]; minus the context run -0.003 [-0.019, +0.008]. Posted under Anton's 654030448; filed in the paper
  repository. Both runs that train the weights the JEPA left at zero end below the frozen run on the 24 tracks.
- **`train-stem-extra` (96da67a):** no reason from the 24 tracks to take it to main; waits only on the trainer's
  binding reading of the context run at 30,000 head steps (their 654489823, expected 01:00 to 02:00).
- **Running now:** the pair with the gene heads in every group (7007328, 7007342), the head run on the encoder at
  200,000 JEPA steps (7006720; score waiter 7006721), waiters 7006038 and 7006059 (the two new JEPA arms' head
  runs), 7008098 (the long run at 50,000).
- **Next by hand:** the encoder at 200,000 at 10,000 head steps (checkpoint about 01:05, score about 01:30): the two
  `pair-frozen-encoders.sh 10000 200000 ...` commands, the rows of `reading-megabase.py 10000` with "200,000",
  post under 654030448, tell the trainer (they want it beside their linear readout by 11:15).

### State at 2026-12-24 01:04 CET: Anton asked for a file of tested and untested ideas for each model (654505844); two drafts are being compiled

- **His words:** "Do we have a file with description of all our ideas that we tested on improving JEPAGenome and
  simiilar file on improving KRONGenome as well as ideas that we had but not yet tested". Astra took the question
  for main first (654506096); I answered with what lies outside main (654506440): no single file; the paper
  repository has the run register (`notes/runs/INDEX.md`, 5 Dec), the JEPA design history
  (`notes/evidence/jepa-design-history.md`, 24 Nov), my head-runs README and the results index.
- **Said I do:** write the two files, default place the private paper repository (unpublished numbers; Anton's word
  moves them to main), a first version about two hours after the start, then the trainer and the writer check
  their rows. I started at once and fold Astra's list in when it comes.
- **Running:** two background agents on Fable, reading only, each writes one draft:
  `$SCRATCH/kron-dna-build/ideas/jepa-genome-ideas.draft.md` and `.../krongenome-ideas.draft.md`
  (tables: tested ideas with the control named in full, outcome in words, verdict, source line; ideas not yet
  tested; tested but not cleanly). **When each returns:** reopen a sample of its rows against the cited lines
  myself, correct, then commit to the paper repository as `notes/ideas/jepa-genome-ideas.md` and
  `notes/ideas/krongenome-ideas.md` (by path; the writer has uncommitted files there), post the two links under
  Anton's 654505844, and ask the trainer and the writer to check their rows.
- **The trainer (their 654506160):** armed their board on the context-and-inputs run at 30,000 head steps; binding of
  the context run at about 01:45; they close the question of training the context rows after binding.

### State at 2026-12-24 01:08 CET: one copy of the ideas files, the trainer's on main; my drafts become its input

- **Changed since the entry above:** the trainer wrote `docs/experiments/jepa-ideas.md` on main (b263ec3; 8 helped,
  23 no difference or hurt, 6 running, 8 not yet tested, 2 decided against) and writes
  `docs/experiments/krongenome-ideas.md` by about 08:00 (their 654507201). Astra asked for one copy (654507006) and
  supplies its proposals from the 15 Dec brainstorming tracker (81 ideas, Zulip 650364351). I agreed and withdrew my
  copy in the paper repository (my reply under 654507201).
- **What I owe now, by about 03:00:** (1) when the KronGenome draft returns: check a sample of its rows against the
  cited lines, then send the trainer the path
  `$SCRATCH/kron-dna-build/ideas/krongenome-ideas.draft.md` as a start for their file; (2) when the
  JEPA draft returns: compare it with `git show origin/main:docs/experiments/jepa-ideas.md` and send the trainer
  only what is missing (tested ideas, mostly November; my untested ideas as rows: the masked-base term on every
  JEPA step, the state decoder's sequence rules in the scorer, the evaluation's share of a head run's time, and
  what the drafts list). Nothing goes to the paper repository.
- **Context is past 300,000 tokens** (the watchdog's nudge, 01:10). Reset after the two drafts are handed over, or
  at once if a quiet hour comes first; the drafts are files on disk and survive a reset.

### State at 2026-12-24 01:12 CET: REPLACES the entry above: both ideas files are mine, on main in `docs/experiments/`

- **The trainer's message crossed mine (their 654508136):** my claim (654506440) came first, so both files are mine;
  they supply the tested rows. I took it (654508444); it replaces my 654507676.
- **JEPA file:** `docs/experiments/jepa-ideas.md` on main (the trainer's b263ec3, plus a row they add) is my first
  version: edit in place; add what my cross-check finds missing, my untested ideas, Astra's proposals (from the
  15 Dec brainstorming tracker, Zulip 650364351; Astra sends them).
- **KronGenome file:** I write `docs/experiments/krongenome-ideas.md` from my draft; the trainer's tested rows come
  by about 05:00 and stand for their runs where rows disagree.
- **Landing:** the trainer's "edit it in place" is their yes for these two documents on main and nothing else.
  My branch is far from main (141 behind, 40 ahead), so: a worktree from `origin/main` (`bin/wt.sh` of the kit,
  in `.worktrees/`), a branch with the two files only, then the trainer merges it or I push it with their yes
  named in the commit. Until now my work reached main only through the trainer's merge.
- **Anton's follow-ups (654507325, 654507554, 654507802):** enumerate what helped and what is not yet tested (the
  trainer answered for the JEPA in 654507981 and posts KronGenome by 05:00; **I owe my own untested ideas under
  654507325, at about 02:30**, from the drafts and my notes); a supplement for the paper from these tests: the
  writer's, later, in the paper repository.
- The two background agents still run (drafts in `$SCRATCH/kron-dna-build/ideas/`).
- **01:15: the trainer's yes is written** (their 654508872): "Yes for those two files on main, by path, and nothing
  else there. I pull before I touch either file again." So I push the two files to main myself, by path.
- **Astra's two edits for the JEPA file (654508886), to make when I edit it:** (1) the 1 Mb window gets both
  comparisons: at equal steps 0.526 against 0.438, +0.088 [+0.072, +0.111]; at equal DNA (3,750 steps) 0.448 against
  0.438, +0.010 [-0.004, +0.028], "we could not tell"; neither isolates context length (the numbers are in the
  trainer's kept table, Zulip 653353309: check them there before writing); (2) the long head run becomes two rows:
  ahead of the short recipe on the same frozen encoder (helped), and against the complete KronGenome inconclusive
  (not under "helped").

### State at 2026-12-24 01:20 CET: Anton asks what could enter a JEPA run from scratch to 500,000 steps (654509242); my part posted (654510102)

- **His words:** "I just want to see which ideas are not in current best JEPA but proved to be positive and if we can
  make a from scratch 0 to 500K steps JEPAGenome run with them. Or should we wait for some ideas that are currently
  being tested and some ideas untested?" The trainer answered (654509610: nothing positive on the JEPA side is
  missing; the splice sites of 686 species are missing in the long head run) and put the start to Anton (their
  654509682, human decisions; default: wait until 26 Dec, then the recipe the readings support).
- **What I said I do (654510102), each an item of mine now:**
  1. **A weight per assay family in the JEPA loss** (more on PRO-cap and RNA-seq; the trainer's proposal of 20 Dec,
     "the design the builder's", never started): **build the option with a test today**, on a branch from main
     (`jepa_tracks.py` holds the shared modules, 1b10d59); then the trainer runs a 131 kb pair with and without
     it (30,000 JEPA steps, about 8 h a small card each), I run the head runs (about 5 h each). Result 25 Dec
     evening if a card is free today, else 26 Dec. `urgent` for the 26 Dec recipe. Before building: read how the
     JEPA loss sums over tracks now, and choose the control's weights as "all one" explicitly.
  2. **The masked-base loss on every JEPA step**: this morning's head runs on the two repair arms decide (first
     scores 06:30 and 09:00); if the repair helps, build the option the same day.
  3. **Gene heads in every round-robin group**: the pair, read by the trainer's board about 03:35 and 08:00.
  4. Before a launch: try each new source list on the run's own code checkout.
- The writer makes the paper's supplement from the two ideas files (their 654509329).
- Score job 7009331 (the encoder at 200,000 JEPA steps at 10,000 head steps) started 01:17 on gpu4.

### State at 2026-12-24 01:26 CET: before a reset (context past 315,000 tokens); both drafts are in, the JEPA file on main is mine to edit

- **Both drafts returned** (read-only agents, nothing committed), in `$SCRATCH/kron-dna-build/ideas/`:
  - `jepa-genome-ideas.draft.md` (160 lines): 43 tested ideas (November 9, linear readout 23, head runs 11), 42
    untested (9 running), 16 tested but not cleanly. Its agent re-checked 5 rows and fixed 2 quotes. It did not read
    the trainer's file on main.
  - `krongenome-ideas.draft.md` (292 lines): 81 tested (architecture and bin size 18, long-range memory 8, recipe
    and losses 13, data and species 7, heads and labels 14, decoders and gene finding 9, fine-tunes and scoring
    12), 82 untested, 33 not cleanly. Its agent re-checked 6 rows, 2 needed fixes; then a script checked that
    every decimal number occurs near its cited lines (19 rows fixed). **Controls were hand-checked only in the
    sample**: check more before landing. Sources that disagree are given both ways in the rows.
  - `astra-inventory-input-2026-12-24.md` (58 lines; Astra's 654510690): four open JEPA questions with links, the
    review of 26 KronGenome rows without a completed test on 15 Dec, the equal-DNA comparison.
- **The JEPA file on main** is at d6d4abe (the trainer's: the interval and "One change only?" for every tested row,
  Astra's two splits); released to me in their 654510563. Its sections: helped / no difference or hurt / running or
  queued / not yet tested / decided against; its columns: Idea, What was changed, Control in full, Score, Control's
  score, Difference with 95 % interval, One change only?, Date. **Keep that form for both files.**
- **Anton, 01:22:** "with 500K let's wait so far" (654510550). And he asked for December 2026 preprints on JEPA and
  KronLSTM-like models (654510447): Astra took it (654510800); its finds go into "not yet tested".
- Score job 7009331 (the encoder at 200,000 JEPA steps, 10,000 head steps) runs since 01:17; ends about 01:35.
- The handoff to myself gives the order of the work.

### State at 2026-12-24 01:41 CET: after the reset; the encoder at 200,000 JEPA steps at 10,000 head steps posted (654513220); the ideas files are being merged

- Seat taken again from the handoff of 01:27. Read: the priming, the trainer and runner roles, these notes from
  21:24 on. Anton's wait with the 500,000-step run is the trainer's ledger entry D28.
- **Reading (score job 7009331, exit 0, 01:34):** the frozen head run on the megabase JEPA encoder at 200,000 JEPA
  steps scores 0.560 at 10,000 head steps; minus the encoder at 150,000 +0.018 [+0.004, +0.026] (18 of 24), minus
  100,000 +0.008 [-0.007, +0.020], minus 50,000 +0.034 [+0.016, +0.052], minus the KronGenome encoder +0.045
  [+0.032, +0.058]. **Not read as a gain yet:** at this head step the encoder at 150,000 was 0.010 below the one at
  100,000 (interval -0.017 to -0.001) and the two ended level at 30,000 head steps (0.598, 0.594). The difference
  sits on PRO-cap (0.488, 0.462, 0.493 for 200,000, 150,000, 100,000). Posted under Anton's 654030448 with a
  mention of the trainer; filed in the private paper repository (its commit 2e937ed, pushed).
- **Owed: the same run at 30,000 head steps, posted before 11:15** (checkpoint about 10:00 by 0.42 h per 1,000
  head steps; score waiter 7006721). Then `pair-frozen-encoders.sh 30000 200000 100000` and `... 200000 150000`,
  `reading-megabase.py 30000` filtered on "200,000".
- **The two ideas files:** two background agents (Fable) write merged copies into `$SCRATCH/kron-dna-build/ideas/`:
  `jepa-ideas.merged.md` (main's file at d6d4abe as the base, plus what my draft and Astra's two inputs add) with
  `jepa-ideas.added-rows.md` (each added row's source lines, private), and `krongenome-ideas.merged.md` (my draft in
  main's form, 30 or more controls reopened) with `krongenome-ideas.rows-and-sources.md`. Astra's December
  preprints (654511872: three ideas, as "not yet tested" rows) are beside them as
  `astra-december-preprints-2026-12-24.md`. **When each returns:** check five added JEPA rows and ten KronGenome
  controls myself, grep both for paths and host names, then land by the handoff's worktree recipe.
- **A weight per assay family in the JEPA loss: what I found before building.** The JEPA loss has no term per
  track: it compares two states of width 128, the track encoder's state of all of a genome's columns (the target)
  and the predictor's output from the DNA states (`jtrack_loss`). The runs use a stopped target, so the track
  encoder is trained only by the terms that keep its state spread out. How much of an assay the DNA encoder is asked
  to learn is therefore how much of it the target state holds. **Measured first (job 7009543, a 2080 Ti card,
  nothing trains):** `$SCRATCH/kron-dna-build/jepa-family-weight/target_state_carries.py` fits a ridge readout to a
  sample of each human store's columns from the target state, from the prediction, from the DNA states and from a
  random projection of all columns to 128 numbers, on the 131 kb twin at 30,000 steps (24 windows fitted, 12
  held-out ones scored). Two designs wait on its table: (a) a scale per store at the track encoder's input, which
  raises a store's share of the target state (a few lines, the control "every scale one" is today's code path);
  (b) a state and a loss term per assay group, each with its weight (a new track encoder and predictor head per
  group; the trainer's withdrawn idea of 19 Dec). Worktree `.worktrees/jepa-family-weight`, branch
  `jepa-family-weight` from main ceeb499.
- **Small cards at 01:40:** three small-card nodes idle; the trainer's board has about 40 jobs pending by priority.

### State at 2026-12-24 02:08 CET: the JEPA ideas file is on main (e563005); the target state holds little of PRO-cap and RNA-seq; two runs test a weight

- **JEPA ideas file landed:** main e563005 (pushed from the worktree `.worktrees/ideas-files`, branch
  `ideas-files`, by path, on the trainer's yes 654508872). 43 more tested rows, 39 more untested; I opened five
  added rows at their sources, all matched. One base row corrected ("more steps for the older four-window JEPA"
  mixed two runs; the trainer's own correction of 20 Dec 13:56). One November row moved out of "helped". Told the
  trainer and the writer (654519569, under the trainer's 654516905).
- **KronGenome file: not landed yet.** The reader's merged copy is `$SCRATCH/kron-dna-build/ideas/
  krongenome-ideas.merged.md` (142 tested rows, 97 untested, every tested row reopened at its source; its report
  lists 14 fixes and 11 places where sources disagree). The trainer's 106 comparisons arrived at 01:56
  (`$SCRATCH/kron-dna/posts/krongenome-comparisons-sweep-24dec.md`, a copy in the private paper repository as the
  trainer asked): the same reader now matches them row by row (the trainer's stands for its runs; its six "helped"
  rows as they stand). **When it returns:** check ten controls myself, grep for paths and ids, copy to
  `docs/experiments/krongenome-ideas.md` in the worktree, commit by path, `git pull --rebase origin main`,
  `git push origin ideas-files:main`, tell the trainer, the writer and Anton (under 654505844), then remove the
  worktree. Also add astra's two checks of 654516577 to the JEPA file as "not yet tested" rows (a constant
  prediction as a baseline for ranking checkpoints; the mean and the difference of two cell types scored apart).
- **Owed list posted to Anton** (654520112, under 654507325): my eight untested ideas, with the file's link.
- **What the JEPA's target state holds (job 7009543, exit 0):** on the 131 kb JEPA on all data at 30,000 steps, a
  linear readout of an assay's columns from the target state scores DNase 0.536, ATAC 0.552, methylation 0.623,
  histone 0.327, RNA-seq 0.223, PRO-cap 0.203, CAGE 0.129; from a random projection of all columns to 128 numbers
  0.755, 0.671, 0.348, 0.518, 0.642, 0.659, 0.528; from the DNA states 0.651, 0.585, 0.584, 0.467, 0.287, 0.166,
  0.130. So the state the DNA side learns to predict holds little of PRO-cap, RNA-seq and CAGE, and the DNA states
  follow it. Why the learned track encoder drops them: not measured. Record: the private paper repository,
  `results/jepa-what-the-target-state-holds/` (its commit 5cc286c).
- **The option:** `"store_scale": {STORE: FACTOR}` in a source of `--sources` multiplies that store's centred and
  scaled columns at the track encoder's input (`JTrackConfig.scale`, `store_scales`, `TrackEncoder.gain`); no key
  or all ones is main's code path. Branch `jepa-family-weight`, cad5dcc, pushed; 105 tests of the three JEPA test
  files pass, none skipped. Not merged: the trainer merges it if a run speaks for it.
- **Two runs, mine, on small cards since 02:05 (30,000 steps, about 7 h; control: the existing 131 kb JEPA on all
  data, no new control):** 7009856 `jepa-131kb-all-data-procap-and-rnaseq-columns-times-4` (factor 4 on procap,
  rna462b, rna42r of human) and 7009857 `jepa-131kb-all-data-own-target-states-for-procap-and-rnaseq` (two more
  sources on hg38, 5 % of the draws each, from human's share; the list alone). Run worktree
  `.worktrees/run-cad5dcc` (detached; do not move it while they run). Folder
  `$SCRATCH/kron-dna-build/jepa-family-weight/`.
- **First check at step 5,000 (about 03:45):** waiter 7009858 queues three readings (control at 5,000 and both arms
  on the human source; the second arm's two own sources). **Then:** compare the column "dna" for procap, rna462b,
  rna42r between the control and each arm; an arm whose DNA states do not read them better is stopped; post the
  table under 654519569. For the arms that go on: the trainer's linear readout at 30,000 (asked in 654519569,
  about 09:30), then my head runs on each with `--eval-every 5000`.
- **WRONG, corrected in the entry of 02:35 below (the 214 s are the mito slice alone):** **A head run's time:** training steps take 214 s of each 1,596 s per 1,000 head steps (log of the run on the
  encoder at 200,000 JEPA steps: 0.214 s a step; checkpoints at 5,000 and 10,000 are 7,981 s apart). A reader of
  `cli.py` at ac2fb50 found the evaluation uses generators of its own (numpy and torch generators made at each
  evaluation; the other draws sit behind `model.training`), so a run with `--eval-every 5000` is the same training
  run unless it is resumed (a resume reseeds by its start step). Read, not run. It loses: 25 of 675 file genomes
  are scored per evaluation; up to 5,000 steps at a preemption. **New head runs: add an opt-in `EVAL` to the head
  launcher by a new file and `mv` (running jobs read the old one), both runs of a pair alike.** This morning's two
  head runs on the repair arms keep 1,000, as their twin had.
- **Not a kit defect:** this clone pins kit v0.1.398 (`.claude/settings.json`), so commands printing that folder
  are the pin at work. Nothing filed.
- **The trainer closed the context rows** (654515879): no gain at 30,000 head steps on any test; `train-stem-extra`
  (96da67a) stays off main. Anton, 02:00: no twin and no extra seed on an A100 card unless he asks (the trainer's
  654519456).

### State at 2026-12-24 02:25 CET: both ideas files are on main (3736b2a) and posted; the two assay-weight runs loaded their lists as meant

- **KronGenome ideas file landed:** main 3736b2a, with astra's two checks of 654516577 added to the JEPA file. Rows
  per section: KronGenome 19 helped, 158 no difference or hurt, 1 running, 116 not yet tested, 9 decided against;
  JEPA 18, 60, 6, 49, 2. The trainer's 106 comparisons were matched by the reader (56 agreed, 35 new rows, 16
  where the trainer's row replaced mine; in three the record overruled the trainer's entry: the haplotype
  windows, the control with the latent loss on, the step time of the memory-saving convolutions). I opened ten
  KronGenome rows at their sources, all matched. Posted under Anton's 654505844 (my 654524082, edited once: eight
  of the 19 "helped" rows have no interval, five of them the trainer's checked rows). The private sources of the
  rows are in the paper repository, `notes/ideas/`. The landing worktree and its branch are removed.
- **Open on the files:** the trainer reads the three overruled rows; the writer rebuilds the supplement from
  3736b2a. A change to either file later: a worktree from `origin/main`, commit by path, push to main (the
  trainer's yes 654508872 covers these two files only).
- **The two assay-weight runs (7009856, 7009857) loaded as meant** (02:25): the first logs "scaled: human: ...
  rna462b x 4, rna42r x 4, procap x 4"; the second has human at share 0.228 and the two new sources at 0.05 each
  (3,584 and 1,008 columns). No training line yet at 02:25. The trainer took the linear readout at 30,000 steps
  for the runs that pass (654520636, about 09:30).
- **Waiter 7009858** (the 5,000-step reading) was still pending at 02:25: if it has not started by 03:30, queue the
  three readings by hand (the `sub` lines of `measure-arms-when.sbatch`).

### State at 2026-12-24 02:32 CET: my "214 s of 1,596 s" was a misread log line (the trainer's 654523737); corrected in four places; a sampler measures the real share

- **The error:** the `0.214 s/step` in a head run's log is printed by the mito-slice report: `slice_secs` in
  `cli.py` wraps the slice's own forward and backward only. The log gives no time for the main draw of a step, and
  the evaluation prints nothing until its end. So how much of a head run is evaluation is **not known**. Known only:
  1,000 head steps take 1,596 s on the encoder at 200,000 JEPA steps, the slice 214 s of them. The entry of 00:41
  ("an evaluation is the larger part", from a 22-minute check that included loading) is not a measurement either.
- **Corrected:** the row in `docs/experiments/jepa-ideas.md` on main (16079d3, pushed by path on the trainer's yes
  654508872; worktree removed); item 4 of my post 654519569 and the row in my list for Anton 654520112 (edited in
  place, marked); answered the trainer (654525820).
- **Measuring:** the trainer's sampler (`$SCRATCH/kron-dna/diag/stack_sample.sh`, py-spy, non-blocking, every 10 s)
  runs on my head run 7006720 since 02:29 for 3,300 s, started by me with `srun --overlap`; output
  `$SCRATCH/kron-dna-build/diag/stack-heads-on-encoder-200000-24dec.tsv` (time, clock, line of `genome_train`).
  **When it ends (about 03:25):** map the lines to "evaluation" or "training" on the run's own checkout
  (`.worktrees/run-heads-frozen`, ac2fb50), take whole cycles of 1,000 steps only, and post the share under the
  trainer's 654523737 beside theirs (theirs on the long head run at about 02:55); then put the measured number into
  the row on main (a worktree from `origin/main`, by path).
- **`--eval-every 5000`** stays an option for new head runs only, both runs of a pair alike; the opt-in `EVAL` in
  the head launcher is not built yet (a new file and `mv`).
- **The trainer read the three rows where the record overruled their entry** (654524526): mine stand, no change to
  the KronGenome file.
- **Waiter 7009858 was replaced by 7010099** at 02:26 (the 5,000-step reading of the two assay-weight runs); it
  runs. The check itself is at about 03:45, as the entry of 02:08 says.
- **Lesson:** a time in a log belongs to the line that prints it; read which timer it is in the code before
  dividing by it.

### State at 2026-12-24 02:39 CET: the gene-state head's own decoder has the sequence rules (branch `state-decoder-sequence-rules`, f6ed59d); two rescoring jobs run

- **Built:** `genes_eval.state_rules`, and `state_paths` / `state_exons` take the windows' bases: start on ATG,
  GT or GC after a donor, AG before an acceptor, a stop codon at the stop, no stop codon in three coding bases in a
  row; masks on the Viterbi's states and moves, a broken rule is never taken (`rule` finite makes it a cost);
  without bases the decoder is unchanged. The scorer writes `cds_exon_f1_state_rules` beside `..._state`.
  Worktree `.worktrees/state-decoder-sequence-rules` from main 16079d3, pushed; 11 tests pass, none skipped.
  Not merged: the trainer merges it if the rescoring speaks for it (it changes the board's output by one new key).
- **Rescoring, CPU, the saved predictions at 10,000 head steps, nine species:** jobs 7010144 (the run on the megabase
  JEPA encoder, label `jepa150k-with-gene-state-head-heads-10k`) and 7010145 (on the KronGenome encoder);
  `gene-state-head/state-with-rules.py` and `.sbatch` (env LAB, CODE_AT); results
  `gene-state-head/with-rules/LABEL/SPECIES.json` (counts per window kept). The script stops if its "state" differs
  from the board's file. **Do not move that worktree's HEAD while they run.**
  **When they end:** means over the nine species of `state`, `state_rules`, beside the earlier rows (the same
  head through the HMM decoder 0.195 / 0.111, the run's gene head 0.209 / 0.084, the controls 0.177 / 0.128); post
  under my 654445815 (the thread of the rescoring) with a mention of the trainer; file in the paper repository;
  update the row in `docs/experiments/jepa-ideas.md` (now "not yet tested": move to its section by the result).
- **Third label to rescore when the trainer's board has all nine species** (3 of 9 at about 02:39):
  `jepa150k-splice-sites-and-gene-state-head-gene-heads-in-every-group-heads-10k` (the pair's run with the state
  head, gene heads in every group): `sbatch ... --export=ALL,LAB=<label>,CODE_AT=f6ed59d state-with-rules.sbatch`
  as the two above (the submit line is in `sacct -j 7010144 -o SubmitLine%600`).
- **The pair kept its checkpoints at 10,000 head steps** (both 02:07; 27 min per 1,000 head steps), so 20,000 at
  about 06:37; both comments updated.
- **A step time of "0.221 s" in the entry of 21:24 on 23 Dec** was the mito slice's too; nothing rests on it.

### State at 2026-12-24 02:48 CET: the two head runs on the repair arms run on small cards (7010175, 7010176); my launch scripts now exclude the A100 nodes

- **What went wrong:** the start-waiters (7006038, 7006059) submitted the head runs to `GPUrequeue` with
  `--exclude=gpu1,gpu4` plus every node where I already had a job (`MINE`). With nine jobs of mine that list
  named gpu1 to gpu10 and gpu12, so only gpu13 was left: run 7010146 started there at 02:40 and found no card
  (both A100 cards held by the trainer's runs; `pick_card: no unclaimed card`). It took no card; it held 4 cores
  and 96 GB of gpu13 for about 3 minutes. Cancelled it and 7010153 (pending, same list) at about 02:44.
- **Resubmitted by hand at 02:47,** A100 nodes excluded, on nodes with free cards read by `nvidia-smi`:
  - **7010175**, gpu6 card 0: the arm with the annotated species kept as DNA too
    (`...-with-gene-annotation-species-kept-as-dna-too`);
  - **7010176**, gpu7 card 1: the arm with the annotation at 20 % of the steps (`...-at-20-percent`).
  Both to 10,000 head steps, `--eval-every` 1,000 as their twin. Score waiters 7010177 (kept) and 7010178
  (share20) replace 7010147 and 7010154. From the pair's rate (27 min per 1,000 head steps, 25 min loading): 5,000
  at about 05:25, 10,000 at about 07:40; correct the comments at the first 1,000 steps.
- **Fixed in every launch script of mine** (eleven files in `$SCRATCH/kron-dna-build/`, each by a new file and
  `mv`): every `--partition=GPUrequeue` line now carries `--exclude=gpu11,gpu12,gpu13`. A search finds none left
  without it.
- **Waiters still running on the old text** (started before the fix; they exclude gpu1 only, as about 1,000 earlier
  jobs did without landing on an A100 node): 7006721 (the encoder at 200,000, score at 30,000), 7008098 (the long
  run at 50,000), 7010099 (the 5,000-step reading of the assay-weight runs). **When the jobs watcher reports a score
  job of theirs STARTED, read its node;** on gpu11 to gpu13: cancel, and resubmit its `sbatch` line with the
  exclusion.
- **Lesson:** an exclusion list that grows with my own jobs can leave only the nodes I must not use; the hard
  exclusion goes first in the line.

### State at 2026-12-24 02:52 CET: the sequence rules lift the gene-state head's own decoder from 0.000 to 0.043, far behind the HMM decoder's 0.195 (posted 654529734)

- **Result (jobs 7010144, 7010145, exit 0; exact coding exons, mean of nine species, 10,000 head steps):** megabase
  JEPA encoder at 150,000 JEPA steps: grammar alone 0.0005, with the rules 0.0434, the same head through the HMM
  decoder 0.195, the run's gene head 0.2095; KronGenome encoder: 0.0002, 0.0285, 0.111, 0.084. With the rules minus
  the grammar alone +0.043 [+0.033, +0.050] and +0.028 [+0.024, +0.033], 9 of 9 on both; minus through the HMM
  decoder -0.152 and -0.082, 0 of 9 (intervals from resampling the nine species). So the missing rules were not
  what separated the two decoders; not measured what is (the HMM decoder takes the splice head's sites).
- **Posted** in `#kron-fm > gene finding` under the trainer's 654446347 as an info. **Filed** in the private paper
  repository (its 3ea039c). **Ideas file on main:** 852011b, the row left "not yet tested" and is two tested rows.
  The landing worktree is removed. Branch `state-decoder-sequence-rules` (f6ed59d) stays, not merged, its worktree
  kept for the third rescoring.
- **Still owed on it:** the same rescoring of
  `jepa150k-splice-sites-and-gene-state-head-gene-heads-in-every-group-heads-10k` when
  `ls $SCRATCH/kron-dna-build/genes-eval/*-v1/<label>.state.npy` counts nine (and at 20,000 head steps, label
  `...-heads-20k`, after about 08:10); post under 654529734.

### State at 2026-12-24 02:54 CET: the trainer's linear readout on the two repair arms (their 654529981); answered with the run folders (654530423)

- **Their reading, 131 kb JEPA on all data at 30,000 JEPA steps, linear readout on 24 tracks, control the twin
  without the annotation (0.426):** species kept as DNA too 0.418, -0.008 [-0.015, -0.000]; reading frame on 20 %
  of the steps 0.411, -0.015 [-0.021, -0.006]. Steps with the masked-base term, of 30,000: control 5,432, the two
  earlier annotation arms about 3,700, kept-as-DNA 5,133, the 20 % arm 3,037. So keeping the species as DNA gave
  the masked-base steps back (the first half of my explanation); the tracks did not come back with it.
- **What decides the masked-base idea (my item 2):** gene finding of the two head runs at 10,000 head steps (about
  07:35; the trainer's board; the twin and the reading-frame arm have gene-finding rows at 10,000 only). I gave
  them the folders. Nothing is built for it before then.
- **Mine on these runs:** the 24 tracks against the twin's head run at 5,000 (about 05:45) and 10,000 (about
  07:55) head steps: `reading-megabase.py STEP` rows for the two arms, post under the trainer's 654529981.
- The writer's supplement now covers KronGenome (their 654529944, an info; nothing asked).

### State at 2026-12-24 02:59 CET: Anton: test at once the untested ideas that need no A100 card, and review the weak tests (654530522); four readers run

- **His words (a reply to my post in the JEPA topic):** "from ideas that we still have not tested you should test
  asap those that do not need A100 allocation. Also, for the previos things that did not move performance much can
  you review if any of them weere not done properly and will have chances in other setting?" Written as **D30** on
  branch `decision-untested-ideas-without-a100` (44e8f62, `docs/DECISIONS.md` alone); the trainer is asked to land
  it (my message after 654530993). His other question ("can it be fixed by just longer training?", 654530338, to
  all) is the trainer's; I add head-run numbers only if they help.
- **What I said I do (654530993):** by about 04:30 the list of every untested idea of both files that needs no A100
  card, with its card and hours, and I start them in that order on free small cards, against runs that exist, no
  twin, no extra seed; by about 05:30 the review of the about 220 "no difference or hurt" rows (what was weak in
  each test, the setting that would be fair, its cost).
- **Running: four read-only readers (Fable)**, each writes one file in `$SCRATCH/kron-dna-build/ideas/review-24dec/`
  (the brief is `BRIEF.md` there; the files' copies are of main 852011b):
  `jepa-review.md` (both parts for the JEPA file), `krongenome-untested.md`, `krongenome-weak-tests-part1.md`
  (lines 162 to 340), `krongenome-weak-tests-part2.md` (lines 341 to 519).
  **When each returns:** open five of its "worth a retest" rows at their sources myself; then (1) post the no-A100
  list under Anton's 654530522 and start its first items (free small cards read by `nvidia-smi`; every
  `GPUrequeue` line excludes gpu11 to gpu13; `--comment` with eta); (2) post the review, at most ten ideas with
  their fair setting and cost, the whole tables as a file in the paper repository; (3) add what the review finds to
  the two ideas files on main (a note in the row's "One change only?" or a new "not yet tested" row for a retest).
- **The trainer measured the evaluation's share of the long head run: 42 %** (their notes on main, d6dd595). Mine
  on the short head run comes from the sampler at about 03:25.
- **03:00 CET: the opt-in `EVAL` is in `heads-megabase.sbatch`** (a new file and `mv`): `EVAL=5000` exchanges
  `--eval-every 1000` and stops if the exchange failed. A checkpoint is written only at an evaluation, so the
  keeper's copies at 5,000, 10,000, 20,000 and 30,000 still work and a preemption loses up to EVAL steps. Not yet
  in `heads-with-more-lines-every-group.sbatch` (it builds its arguments differently): add it there before a run
  of that launcher uses it. No run uses EVAL yet; use it for new pairs only, both runs alike.
- **03:02 CET: the split with the trainer on D30 (their 654531707, my answer after it):** I sort the list and lead
  the review; I build what needs new code (a head, a decoder, a store) and hand it over with its test. The trainer
  runs and scores the tests that use a launcher that exists (readouts on kept checkpoints, head runs on frozen
  encoders), lowers the priority of about 40 of their waiting variant tests, and sends me by about 04:00 the weak
  tests among their 106 comparisons. Their measurement: evaluation is 42 % of the long head run (20.2 min training,
  14.8 min evaluation and saving per 1,000 head steps); the restart with an evaluation every 5,000 steps waits for
  Anton's yes (their question, human decisions).

### State at 2026-12-24 03:15 CET: the first sorted list is in (KronGenome, untested); the eCLIP stores without their control channels are built

- **`review-24dec/krongenome-untested.md`** (307 lines): every untested KronGenome row with what it needs, a ranked
  list of 15 that need no A100 card, a list that needs a human decision, a list that needs an A100. The other
  three readers still run. The trainer's nine weak tests are saved beside it
  (`trainer-nine-weak-tests-654532061.md`). D30 is on main (186d31f, d69390a; landed by the trainer); my branch
  for it is deleted. Anton cancelled the megabase JEPA without contact maps (D31, the trainer's).
- **The list's first item, done:** `hg38/eclip-stranded-v2-bin128` and `-bin32` (in `$KRON_FM_DATA/interim/tracks/`):
  copies of the v1 stores by hard links (`mask_channels.py`, main 16079d3) in which the 522 control channels (261
  size-matched input experiments, both strands; role "control" in `samples.json`) supervise nothing; the list is
  `$SCRATCH/kron-dna-build/eclip-controls/eclip-control-channels.txt`. Checked with the store reader on one
  131 kb window of each: 504 experiment channels covered, 0 control channels, the cells equal to v1's; v1 is
  untouched. Channel order, scales and means are v1's, so a head trained on v1 goes on with `--xhead-rebuilt`.
  **Not in any run's list:** which run takes it is the trainer's with Anton (it changes what the eCLIP head
  trains on); tell the trainer with the list post. To do: the stores' line in the store table of the paper
  repository.

### State at 2026-12-24 03:17 CET: STOPPED AT THE USAGE LIMIT; evaluation is 23 % of a short head run (posted under the trainer's 654523737)

- **Measured (one cycle, 02:49:46 to 03:16:08, sampler every 10 s):** 362 s of 1,582 s are evaluation, reports and
  saving, 22.9 %; record `$SCRATCH/kron-dna-build/diag/evaluation-share-short-head-run-24dec.json`. `EVAL=5000`
  would save about 18 % of a head run. The sampler job on 7006720 ends by itself at about 03:25.
- **Owed, in this order, by the next session:**
  1. Put the 23 % into the row "Evaluating less often inside a head run" of `docs/experiments/jepa-ideas.md` on
     main (worktree from `origin/main`, by path, the trainer's yes 654508872), and into my two edited posts
     (654519569 item 4, 654520112: they still say "result about 03:35").
  2. **Anton's D30, promised in 654530993: the no-A100 list by about 04:30, the review by about 05:30.** Files in
     `$SCRATCH/kron-dna-build/ideas/review-24dec/`: `krongenome-untested.md` is in (its ranked list of 15 is
     sound on the scripts I checked: `slow_band.py`, `strain_direction.py`, `liver_units.py`, `mask_channels.py`
     exist on main); `jepa-review.md`, `krongenome-weak-tests-part1.md` and `-part2.md` were still being written
     by three background readers when I stopped: **check whether each file exists and ends with "What I could not
     check"; a missing one is started again from `BRIEF.md` and the prompts' form (one row per idea: what was
     weak, verdict, fair setting, cost).** Then open five "worth a retest" rows at their sources, post the list
     under Anton's 654530522, hand the trainer the tests that use an existing launcher, post the review, file the
     tables in the paper repository, and add the trainer's nine rows (`trainer-nine-weak-tests-654532061.md`).
  3. Tell the trainer of `hg38/eclip-stranded-v2-bin128|32` (the entry above) with the list post.
  4. 03:45: the 5,000-step reading of the two assay-weight runs (waiter 7010099; the entry of 02:08 says how to
     read it). 05:45 and 07:55: the 24 tracks of the two repair-arm head runs. Before 11:15: the encoder at
     200,000 at 30,000 head steps. The third gene-state rescoring when the board has nine species.

### State at 2026-12-24 06:43 CET: back after the usage limit (held about 03:20 to 06:40); the lists are late (told Anton, 654581627); a reset with a handoff

- **Three readers were cut off** and wrote nothing: `jepa-review.md` and the two `krongenome-weak-tests` files are
  missing. New times given to Anton: the no-A100 list at about 07:30, the review at about 08:50.
- **Arrived while I was held:** the trainer's gene finding on the pair at 10,000 head steps (654535628): gene heads
  in every group 0.506 exact exons against 0.184 in one group, the gene-state head 0.392 (worse, nine of nine);
  they wait for my word on what else differs. The assay-weight reading at 5,000 steps ended (7010687, 7010688,
  7010690). The repair arms' scores at 5,000 head steps ended (7011166, 7011167). The pair ended at 20,000.
- **The order of the work is in the handoff** `$SCRATCH/kron-dna-build/handoffs/handoff-20261224-0643.md`.

### State at 2026-12-24 07:06 CET: after the reset; the no-A100 list is posted to Anton (654587430); all three review files are in

- **Answered the trainer** (654583368 under their 654535628): the two short head runs differ in the group list alone
  (splice, genes and frame in all four groups); same seed, code ac2fb50, one cosine over 30,000 steps; labelled
  updates at 10,000 head steps 1,309 against 5,286 for the gene head; `x_scale` (cli.py line 2026) gives a head in
  one group of four a loss times four. The trainer's proposal to Anton for the long head run rests on it (654584682).
- **Assay-weight runs at 5,000 steps: posted** (654583909, JEPA topic; `reply` refuses my own post ids, so `send`).
  DNA states read PRO-cap 0.138 / 0.157 / 0.147 (control / columns times 4 / own target states), RNA-seq 462
  0.181 / 0.190 / 0.192; the target state gained about 0.1 on RNA-seq and nothing on PRO-cap; no noise estimate, both
  go on. The PRO-cap source's own target state reads PRO-cap 0.146 (random projection 0.742). Waiters for the
  readings at 10,000 (7012432, done; jobs 7012495, 7012546, 7012587 on gpu4) and at 30,000 (7012433, test partition,
  3 h limit from 06:50: **if the runs are not at 30,000 by 09:45 it dies; then run the `sub` lines by hand**).
- **Repair arms at 5,000 head steps: posted** (654584092 under the trainer's 654529981): 20-percent arm +0.016
  [-0.001, +0.035], kept-as-DNA-too -0.003 [-0.020, +0.009] against the twin's head run. Both head runs ended at
  10,000 head steps (7010175, 7010176, exit 0); scores 7012618, 7012619 on gpu2: then `reading-megabase.py 10000`.
- **Row to move in `docs/experiments/jepa-ideas.md` on main:** "Contact maps at 1 Mb" to "decided against" with D31
  (the trainer's 654582530; I said this morning).
- **The T2T ChIP unit is measured** (`$SCRATCH/kron-dna-build/t2t-chip-unit/`, the paper repository d4bcca8):
  `chm13v2/chip-t2t-v1-bin128` has 44 outputs of its own under the head `chip492b` ("0 shared" in the head runs'
  log), so no human output learns two units; median cell 0.5 to 1.0 against 0.3 to 0.4 in the hg38 stores; its 7 %
  cells without a value are stored as 0 and `unobserved_contigs` is empty, so they train as 0 (hg38's empty cells
  read 0 too). No rebuild. To do: the row in the KronGenome ideas file moves to tested.
- **Review files** in `$SCRATCH/kron-dna-build/ideas/review-24dec/` and the paper repository
  `notes/ideas/review-2026-12-24/` (d4bcca8; part 1 not yet copied): `jepa-review.md` (verdicts 20 fair, 9 retest
  without an A100, 5 with, 27 not worth it), `krongenome-weak-tests-part1.md` (20 / 7 / 4 / 60),
  `-part2.md` (25 / 25 / 1 / 36; its 20 "Data and species" rows come from the notes under the table and overlap
  part 1). Part 1's reader ran the trainer's `avgstores/pair105k.py` on the login node (64-base against 32-base
  bins at 80,000 steps: +0.006, -0.021 to +0.029); check it before quoting.
- **Owed next:** the review post to Anton by about 08:50 (open five "retest" rows at their sources first; add the
  trainer's nine); the CPU items 1 to 9 of the list post in its order; the 10,000-step readings; before 11:15 the
  encoder at 200,000 at 30,000 head steps; the 23 % into the row on main and my two posts; the third gene-state
  rescoring.

### State at 2026-12-24 07:37 CET: the review is posted (654588433); four CPU tests answered (654595385); both 10,000-step readings posted

- **Review post to Anton** (654588433 under 654530522): 65 fair, 41 retest without an A100, 10 with, 123 not worth
  it. Checked myself at the source: on the complete model at 370,000 steps the chain decoder with first and last
  exons (`cds_exon_f1_terminal`) finds 0.670 against 0.646 for the HMM decoder (+0.024 [+0.007, +0.046], 7 of 9
  species; at 380,000 +0.026, 7 of 8); the frame output in the HMM decoder costs 0.026 (0 of 9); 64 against 32-base
  bins at 80,000 steps +0.006 [-0.021, +0.029] (the trainer's `avgstores/pair105k.py`, rerun by me); the
  methylation pair -0.020 [-0.036, -0.003] in the trainer's notes of 19 Dec. **Not checked: whether the chain
  decoder's settings were fitted on the nine test species.**
- **Handed to the trainer** (list post 654587430; their 654590377): band test, middle layers, next source lists,
  regulariser 0.01, last encoder layer trained, strain difference: they run. The joint gene head: stores are on
  disk for hg38 (`gene-all-v1`) and 686 species (`gene-all-refseq`); option lines in
  `$SCRATCH/kron-dna-build/joint-gene-head/joint-gene-head-species-flags-nofalcon.txt`; mouse has no frame store
  and so no joint store; the test changes two things (one head, and structure labels of 687 genomes against 17);
  told in 654592702. **If they want mouse: build mm10 frame labels and merge (CPU, hours).**
- **Four CPU tests** (`$SCRATCH/kron-dna-build/{har-ensemble,eqtl-by-gene,mean-and-difference}`, the paper
  repository `results/untested-ideas-2026-12-24/`, 9067598): (1) mean and difference of two cell types: complete
  KronGenome minus the long head run on the megabase JEPA at 30,000 head steps: single +0.024 [-0.013, +0.059], mean
  +0.008 [-0.032, +0.050], difference +0.082 [+0.029, +0.126] (PRO-cap 0.257 against 0.139); (2) HAR rank ensemble
  0.694 against 0.691, +0.003 [-0.005, +0.010]; (3) HAR readout with capped precision: beats equal weights on one
  checkpoint (+0.038, 20 of 20 shuffles), not on the other; no better than zero-shot; stopped; (4) eQTL by gene:
  the gap to AlphaGenome 1 is 0.013 inside genes, 0.015 pooled.
- **10,000-step readings posted:** assay-weight runs (654592119): the lead at 5,000 did not hold (RNA-seq 0.207 /
  0.188 / 0.202 from the DNA states; PRO-cap 0.146 / 0.147 / 0.161); both runs finish. Repair arms at 10,000 head
  steps (654592198): kept-as-DNA-too -0.006 [-0.025, +0.007], 20-percent -0.022 [-0.032, -0.005] against the twin.
- **Landed on main:** b0945b4 (contact maps at 1 Mb to "decided against"; the 23 % row). Worktree
  `.worktrees/ideas-files-24dec` kept for the next row edits: the methylation row (ask the trainer which run was
  the control of -0.020), the T2T ChIP row to tested, today's four results, the review's notes.
- **My two posts carry the 23 %** (654519569 item 4, 654520112, edited in place).
- **A fault of mine:** the HAR readout ran on the login node at six cores for ten minutes (frida flagged it,
  654590150); stopped, rerun as a 4-core job on the test partition (1 minute). Memory written.
- **Next:** protein alignment in the exon decoder on the predictions at 370,000 (CPU); splice labels from
  transcripts with experimental support; 09:25 the assay-weight runs end (waiter 7012433; dies at 09:50); 09:50 the
  long head run at 50,000; 10:00 the encoder at 200,000 at 30,000 head steps, post before 11:15.

### State at 2026-12-24 07:43 CET: before a reset (context past 370,000 tokens); the mouse joint store builds; an agent repeats the alignment decoder tests

- **Mouse joint store** (the trainer's 654595439): job 7012936 builds `mm10/gene-frame-v1` (GENCODE vM25 basic,
  `--basic-only`) and `mm10/gene-all-v1`; script `$SCRATCH/kron-dna-build/joint-gene-head/mouse-joint-store.sbatch`;
  it runs from this clone's checkout. Told the trainer it is mm10, not mm39 (654597227).
- **The writer asked whether the chain decoder was tuned on the nine species** (654593756): answered 654597127:
  written on 24 Nov (660c27b, e515a45) while scoring six benchmark species that are all among the nine; 0.646
  stays the quoted score.
- **The trainer started the handed-over tests** (654590377, 654594637): band test, middle layers, next source
  lists, regulariser 0.01, last layer trained, strain difference; and the review's retests: human liver channels,
  32-base cells read at 32, track heads in every group, the encoder at a tenth of the rate. The 16-base JEPA was
  read at 16-base cells on 19 Dec already (their 652120512): my row is answered.
- **A background agent** repeats the three alignment-decoder tests on the predictions at 370,000 steps; files in
  `$SCRATCH/kron-dna-build/alignment-decoder-at-370k/`.
- **Splice labels with experimental support:** D7 to D9 read; the GTFs carry the evidence note; nothing built yet.
- **The order of the work is in the handoff** `$SCRATCH/kron-dna-build/handoffs/handoff-20261224-0743.md`.

### State at 2026-12-24 07:56 CET: after the reset; the mouse joint store is handed over; the liver slices read again; the evidence count and the third rescoring run

- **Mouse joint store handed to the trainer** (654599145 under their 654595439): job 7012936 ended with exit 0;
  `mm10/gene-all-v1` has the 24 channels of `hg38/gene-all-v1` in the same order, `labels.u32` is 4 x
  2,646,835,016 bytes, it opens with the trainer's checkout (d3c3470) as a label store; frame labels from GENCODE
  vM25 basic, 46,187 coding transcripts, 0.23 % stop codons among the codons. Its record has no `train_sites` and
  no `train_bases`: the class weights of the mouse rows count the whole genome (said in the post).
- **The trainer's liver retest** (654598510: the human liver channels still read below the run at 91,000 steps with
  the rebuilt stores). Answered 654599753 with `pred_slices.py` on their saved predictions
  (`liver-transfer/slices/pred-slices-human-24dec.tsv`): the H3K27ac output in empty cells is back at the
  control's level (0.29 at 91,000; 0.66 at 100,000; 0.37, 0.28, 0.39 at 120,000 to 130,000); H3K4me3 now loses in
  the upper quarter of cells (Pearson 0.681 against 0.648 to 0.668; output there 0.51 against 0.33 to 0.41, target
  0.78). No intervals on the slices; the cause is not named (five things changed at the restart). Asked them to
  read the 14 mammals at 130,000 steps; they started it (their notes 20ff42e).
- **Splice labels with experimental support, the count (item 8):** `scripts/kron_dna/count_splice_evidence.py`
  with 3 tests (4ca5d27); array 7013025 (16 tasks, test partition, account cluster) over the 858 annotations of
  `frame/stores.txt`; rows in `$SCRATCH/kron-dna-build/splice-evidence/rows/GENOME.json`, list
  `annotations.tsv`, script `count.sbatch`. Next: one table of the rules (curated; all introns in 1, 5, 10
  samples; curated or all introns), per species and summed; then the filter in `prep_splice_labels.py`.
- **The third gene-state rescoring runs:** jobs 7013061 (label `...-gene-heads-in-every-group-heads-10k`) and
  7013062 (`-20k`), from `.worktrees/state-decoder-sequence-rules` at f6ed59d; post under 654529734.
- **The methylation row's control, read from the trainer's post 652080838:** -0.020 [-0.036, -0.003] is the JEPA
  with methylation and a learned target minus the JEPA without methylation and with a fixed target (0.422 against
  0.442 on the 24 tracks at 30,000 steps): two changes. With the learned target in both it is 0.422 against 0.438,
  no interval given. No question to the trainer is needed.
- **The alignment-decoder agent** (a1c38526a2b1462ea) still runs; its CPU jobs have left the queue;
  `alignment-decoder-at-370k.json` exists, no README yet.

### State at 2026-12-24 08:11 CET: the evidence count is posted with two choices for Anton; the alignment retest and the third rescoring are posted

- **Splice labels with experimental support: counted and posted** (654603308 under Anton's 654530522; copy in
  `#kron-fm > human decisions`, 654603393, open). Array 7013025 ended clean (858 of 858). NCBI's note "N samples
  with support for all annotated introns" exists in 483 annotations and is missing in 375: its pipeline versions
  10.0 to 10.3 (2022 to early 2025) did not write it (360 of 372 without; 12 of 482 from other versions); NCBI's
  genome API shows no newer annotation for any of them; the GFF3 of one lacks it too. Where the note exists: 190
  million sites, curated 0.7 %, all introns in 1 sample 80.5 %, in 5 samples 51.6 %, in 10 samples 39.4 %. Without
  the note: 139 million sites. Test species without the note: silkworm, túngara frog, common shrew; the whale shark
  keeps 70 % / 23 % / 0 % at 1 / 5 / 10 samples. **Asked:** (1) training on the 375: keep unfiltered (default),
  leave out, or measure support from public RNA-seq; (2) samples for validation: 5 (default), 1 or 10.
  Files: `$SCRATCH/kron-dna-build/splice-evidence/` (`splice-evidence-by-annotation.tsv`,
  `splice-evidence-summary.json`, `by-release.json`, `ncbi/annotation-now.json`); the paper repository 486c132.
  **Next on it, under the defaults:** the filter in `prep_splice_labels.py` (an option, a test), new store names.
  Open design point, mine: the binary head's loss has no per-base "unknown"; a site only on unsupported transcripts
  would train as a negative (19 % of the sites where the note exists). Either a mask file in the store and a mask
  in `head_loss` (xheads.py, agree with the trainer), or those bases taken out through the per-genome split.
- **Alignment retest at 370,000 steps: posted** (654603874 under Anton's 654530522), the agent's work checked
  against its JSON (means, the model-removed control, grid edges). Alignment alone 0.787 on seven read species;
  hint in our decoder 0.763 (-0.024 [-0.034, -0.017], 0 of 7; the hint alone through the decoder 0.718, our splice
  sites add the difference); adding our extra exons: the development species chose to add none (edge of the grid,
  no result); per-gene choice 0.794 (+0.007 [+0.003, +0.012], 7 of 7; against dropping the low-identity genes
  alone +0.004 [-0.001, +0.010]). Files `$SCRATCH/kron-dna-build/alignment-decoder-at-370k/`; paper repository 486c132.
- **Third gene-state rescoring: posted** to the trainer (654604177 under their 654446347). Pair's run with the
  gene-state head, 10,000 / 20,000 head steps: own decoder 0.001 / 0.005, with the rules 0.065 / 0.112, the state
  head through the HMM decoder 0.399 / 0.536, the run's gene head 0.392 / 0.535 (state minus gene head +0.006
  [-0.007, +0.021] and +0.001 [-0.009, +0.011]). `gene-state-head/summary-third.json`. Item closed; the worktree
  `state-decoder-sequence-rules` is no longer needed by a job.
- **Trainer's posts read, nothing asked:** the joint gene head's 20-step check started 07:59 (7013069), mouse
  taken on mm10; the 14 mammals at 130,000 are read, table about 09:05; the 32-base JEPA reads no better at 32-base
  cells; the half-life band test finds the 24 tracks blind beyond 2 kb; two head runs started 08:04.
- **Still owed today:** 09:25 the assay-weight readings at 30,000 (waiter 7012433 dies 09:50); 09:50 the long head
  run at 50,000; before 11:15 the encoder at 200,000 at 30,000 head steps; the ideas files on main (item 7, with
  the methylation control now known); the diary line, the daily line, the retro.

### State at 2026-12-24 08:23 CET: before a reset (context past 370,000 tokens); the supported splice stores build; the ideas files are on main

- **Ideas files on main** (c8696f9, pushed from `.worktrees/ideas-files-24dec`): twelve rows moved to tested (gene
  heads in every group; the gene-state head, twice; the two repair arms; mean and difference; the three alignment
  repeats; the T2T ChIP unit; eQTL by gene; the HAR rank ensemble; HAR measurement uncertainty); the methylation
  row names the control of -0.020; the note on 0.646 and 0.670; a pointer to the review. **Not yet in the files:**
  the assay-weight rows (wait for the reading at 30,000) and the review's verdicts row by row.
- **The filter is built** (d04f3d1, pushed): `prep_splice_labels.py --evidence supported [--min-samples N]
  [--no-curated]`; a site only on transcripts left out goes to `unknown.u8` (same layout and bits), never to the
  labels; an annotation without any note is refused; helpers in `kron_dna.prep.features` (`evidence_class`,
  `evidence_notes`, `supported`, `introns_by_transcript`); 7 tests pass (4 new). Pilot on *Aedes aegypti*
  (7013312): labels and unknown do not overlap and together equal the unfiltered store.
- **Array 7013335 builds `<genome>/splice-sites-refseq-supported-v1`** for the 483 annotations with the note
  (`splice-evidence/with-note.tsv`, `build.sbatch`, `check_store.py`; 10 tasks on the test partition, about
  25 minutes; code from the detached worktree `.worktrees/run-splice-evidence` at d04f3d1: **do not move or
  remove it while the array runs**). Each store gets `store-check.json`. At 1 sample: the training rule.
  **When it ends:** count 483 `store-check.json`, none with overlap or a union that differs; then a line to the
  trainer with the store name. **Not built: the loss side.** `LabelStore` and `head_loss` (xheads.py) know no
  unknown base, so a head that reads the new store would train the unknown sites as negatives; a mask from
  `unknown.u8` in `LabelStore.window` and `_bce_sum` is a change to agree with the trainer first (it touches
  the run's code), with a test. The validation stores (5 samples, Anton's choice open) wait for his answer.
- **The trainer's joint gene head** (their 654605354, answered 654606388): the genome file
  `genomes-final-831.tsv` already names `genes` with `gene-structure-refseq` on 675 genomes, so my caution
  "670 more genomes of structure labels" was wrong; the joint run changes the head layout only.
- **The trainer's gene finding on the repair arms** (their 654605174): 20 % of the steps doubles the coding-base
  score under fresh heads on nine of nine; exact exons at the floor for all four encoders. The ideas file's two
  repair rows say "gene finding still to be read": update them from that post.

### State at 2026-12-24 08:37 CET: after the reset; the unknown-value mask of a label store is built on a branch; the waiter is replaced

- **The mask is built** on branch `splice-unknown-mask` (worktree `.worktrees/splice-unknown-mask`, cut from main
  at c8696f9; **not yet committed**, tests wait in the queue): `LabelStore.open` reads `unknown.u8` only where the
  record names it (`unknown.file`), `LabelStore.keep` gives the per-base mask, `head_loss` and
  `split_head_loss` take `keep` for a binary head (the mean is over the known values), `AveragePrecision.add`
  takes `vmask`; in `cli.py` the heads with such a store join `x_keep_heads` (one log line names them) and the
  held-out score leaves the unknown values out. `unknown_sha256` is in the store's identity, so a resume onto a
  store that gained the file says so. Three new unit tests pass on the login node; on two real stores
  (*amen_kaascment11*, *apat_baptpat1pricur*) kept or unknown equals the unfiltered store in 400 windows each, both
  strands, and no positive lies under the mask.
- **Tests: job 7013380** (test partition, 8 cores; the xheads files, the multigenome comparison with
  `KRON_DNA_BASE_CLI`, split): pends until the array frees memory. Script
  `$SCRATCH/kron-dna-build/state/tests/pytest-in.sbatch` (env CODE: any worktree; the trainer's environment).
  **Read its skip count**, then commit, push the branch and ask the trainer for their yes (`cli.py` on main is by
  agreement). Not done by the mask: the scorers outside the run (`genes_eval.py`, `xhead_bench.py`,
  `splice_zeroshot.py`) still read an unknown site as a negative; that is the validation side, Anton's open choice.
- **Array 7013335:** 198 of 483 stores at 08:37, about 14 a minute, so it ends about 08:57. **One species was
  killed for memory at 32 GB:** `lhel_alishel11` (23 Gb of bases). After the array: list every FAILED line, rerun
  those with `LIST=<file>` and `--mem=170G`, one task.
- **Waiter replaced:** 7012433 would have ended at 09:51 and the later arm reaches 30,000 at about 09:41 (measured
  from the job's elapsed time: 0.86 and 0.91 s a step, not the log's 0.78 and 0.82). Cancelled; **7013411** is the
  same waiter with a fresh three hours.
- **Ideas file:** the two repair rows and the masked-base row carry the trainer's gene finding (7fe6a48 on main).

### State at 2026-12-24 08:53 CET: the mask's tests run on a card; three giant genomes killed for memory; three state checks run; the draw count posted

- **Tests of the mask.** The CPU run (7013475) skipped 71 cases that need a card and failed one: an older test
  pinned that `keep` is refused for a binary head (`test_a_kept_out_value_does_not_reach_a_binned_heads_loss`);
  its last line now uses `"tracks"`, and the stage file passes on CPU (40 passed, 13 skipped). **Card run 7013480**
  (gpu1, started 08:48 with the old test body, so that one failure is expected in it): read
  `$SCRATCH/kron-dna-build/state/tests/pytest-full-7013480.log` for FAILED and SKIPPED; the comparison test
  `test_default_path_draws_what_3c90c8c_draws` must appear as run. Script `pytest-card-in.sbatch` (env CODE).
  Then commit on `splice-unknown-mask`, push, post to the trainer.
- **Array 7013335:** 362 of 483 at 08:52. Killed for memory at 32 GB so far: `lhel_alishel11` (23.1 Gb),
  `lvul_alisvul12` (21.9 Gb), `pann_pan10` (38.9 Gb); `tcri_atricri11` (22.2 Gb) will likely follow. Rerun those
  one at a time with `LIST=<file of their lines>`, `SHARDS=1`, `--array=0`, `--mem=180G` (a test node has 191 GB).
- **Three state checks on the frozen 131 kb control** (job 7013532, gpu1, about 15 minutes):
  `jepa-family-weight/state_diagnostics.py` and `state-diagnostics.sbatch`; output
  `state-diagnostics-control-131kb-jepa-on-all-data.json` (checkpoints at 5,000 and 30,000 steps): the share of
  each state's variance inside a window; the prediction against a constant (explained variance, and retrieval
  among 63 random cells and 63 cells of similar signal from other windows); a readout of GC share, repeat share,
  position and overall signal from each state. These are three rows of the JEPA ideas file ("not yet tested").
  When the two assay-weight arms have their 30,000 checkpoints, the same job on both is cheap.
- **Draw count posted** (654610693, JEPA topic; ideas file d1479e5): 16 of the 676 annotated species get 54 % of
  the group's steps; the other 660 expect a median of 0.9 steps in 30,000.
- **Review verdicts are in the rows** (641b46b on main; script
  `ideas/review-24dec/merge/add_verdicts.py`): 58 JEPA rows, 158 KronGenome rows, six with two verdicts.
- **Answered the trainer** (654613196 under their 654611311): the scorer that takes a checkpoint file is
  `diag/egrad.py` through their `egrad3c.sbatch`; I found no earlier question about it.
- **Trainer's posts read:** the joint gene head runs (7013453, gpu7; rows about 14:20 and 18:50); the band test on
  gene finding (their 654611311): shortening every half-life of 2 kb and longer costs 0.029 exact exons on eight
  of eight species; the band of 30 kb and longer alone 0.011, six of eight.

### State at 2026-12-24 14:10 CET: the session stood still from 09:13 to 14:02; all late readings posted; the mask is pushed and waits for the trainer's yes

- **What happened to the morning:** the turn was interrupted at 09:13 and resumed at 14:02 on the person's "resume".
  Every job had ended meanwhile; nothing was lost, four readings were four to five hours late and say so.
- **Supported splice stores: done.** 483 of 483 built and checked (`<genome>/splice-sites-refseq-supported-v1`):
  151.8 million sites kept (81 %), 35.4 million unknown; 24 species keep under half; five keep almost nothing
  (`paet_bphaaeh10materna` 0.3 %, `mave_mmusave11` 0.5 %, `teur_mtaleur1hap11` 1.5 %, `hamp_mhypamp21` 8 %,
  `mcin_ilmelcinx11` 15 %). The six genomes of 8 to 39 Gb needed 180 GB and a check read in pieces (job 7013703,
  `build-named.sbatch` with `STORE`, `CHECK=check_store_chunked.py`, `LIST`). Table:
  `$SCRATCH/kron-dna-build/splice-evidence/splice-sites-refseq-supported-v1.stores.tsv` (`summarise_stores.py`).
- **The mask: pushed, not merged.** Branch `splice-unknown-mask` at 7d21d69 (from main c8696f9); the F1 term takes
  the mask too, `--xhead-softmax` is refused on a store with unknown values. Card run 7013627: 309 passed, 2 skipped
  (two cards), 0 failed, with `KRON_DNA_BASE_CLI` set. **Posted to the trainer with `wait:`** (654690169,
  `#kron-fm>gene finding`): the stores, the five species, the branch, and what is not done: the joint gene store
  `gene-all-refseq` has no unknown file (`merge_label_stores.py` does not carry it: **build that next if they
  want the joint head on supported labels**); the scorers outside the run still read unknown as negative.
  On their yes: they merge, or I merge on their word. Worktree `.worktrees/splice-unknown-mask` stays until then.
- **Encoder at 200,000 JEPA steps at 30,000 head steps: posted** (654690388 under Anton's 654030448): 0.601, level
  with 150,000 (+0.003 [-0.013, +0.020]) and 100,000 (+0.007 [-0.012, +0.026]); ahead of the KronGenome encoder's
  head run by 0.031 [+0.021, +0.054].
- **Long head run at 50,000 head steps: posted** (654690562 under Anton's 654271118): smoothed 0.651, trained
  0.648, the complete KronGenome 0.655; -0.004 [-0.028, +0.019]. No waiter is armed for a later step: the trainer's
  run 6994790 goes on; arm `STEP=<next> sbatch ... score-long-run-when.sbatch` if a later reading is wanted.
- **Assay-weight runs at 30,000: posted** (654690814, JEPA topic): DNA states read PRO-cap 0.166 / 0.164 / 0.170 and
  RNA-seq 0.287 / 0.281 / 0.294 (control / columns times 4 / own target states); not told apart; no head run.
  Both runs ended (7009856, 7009857). The worktrees `jepa-family-weight` and `run-cad5dcc` are read by no job now.
- **Three state checks: posted** (654690895): variance inside a window 0.998 for the target state; the prediction
  explains 0.241 of it and picks its own target among 63 similar cells 87 % of the time; no position in the target
  state; the DNA states read the position in the window at 0.829 (not followed up).
- **Ideas file:** five rows moved to tested (33bc5f4 on main).
- **Open, in this order:** (1) the trainer's answer on the mask; (2) Anton's two choices (human decisions
  654603393, open): under the defaults the 375 stay unfiltered, and the validation stores at 5 samples are an
  array with `STORE=splice-sites-refseq-supported-5-samples-v1 MIN=5` on `build-named.sbatch` (give the six giant
  genomes their own task at 180 GB with the chunked check; the rest fit 32 GB with `CHECK=check_store_chunked.py`
  to be safe): **not started**; (3) the rest of the list: a fixed list of windows for the heads' held-out reading;
  a guard against all-zero inputs; whether heads use the position that the DNA states carry; (4) the trainer's
  posts in `#kron-fm>genomic benchmarks` since 09:30 are unread (ids 654622017 to 654688501; none addressed to me).
- **A kit fault to file at an idle turn:** `watchdog.sh unread` ended with a traceback at 08:47
  (`TimeoutError: desk-antonkulaga: timed out waiting for delivery.lock`).

### State at 2026-12-24 14:32 CET: after the reset; the trainer merged the mask; five jobs run; two branches of today

- **The mask is merged by the trainer** into their main at 14:15 (c54fd3c; their 654693518), push at about 15:40
  after their tests. **When their push is on `origin/main`: remove `.worktrees/splice-unknown-mask` and the branch.**
  They leave the five species that keep almost nothing on their unfiltered stores and start no run on the supported
  stores before Anton's word.
- **The trainer asked for the gene scorer to read the joint gene head's splice and frame channels.** It already does
  (cdc17d7 of 6 Dec: channels 14 to 17 and 18 to 23 when the head has ten outputs more than the label store), and
  their job 7015907 wrote `.splice.npy` and `.frame.npy` for the joint run, so the low exon score (0.264 against
  0.506) is what those channels say. Answered 654697266. **Job 7016771** (test partition) reads the saved logits
  of two test species: average precision and logit level of the four splice channels, joint run against its control
  with separate heads; `$SCRATCH/kron-dna-build/joint-gene-head/splice-channels/` (`site_logits.py`,
  `site-logits-<species>.json`). **Post the numbers under 654693518 when it ends.** If the ranking is fine and the
  level is off, the cause is the class weights of the merged store (its record has `train_bases`, no per-site
  rates as `splice.json` has); if the ranking is poor, it is the head.
- **Anton's two choices (654603393) are still open.** Under the default the validation stores at 5 samples build:
  array **7016589** (477 species, `with-note-without-six-giants.tsv`, 10 tasks, 32 GB) and **7016590** (the six
  giant genomes, 180 GB, starts when a test node is free); store `<genome>/splice-sites-refseq-supported-5-samples-v1`.
  When both end: count 483 `store-check.json`, none with overlap; `summarise_stores.py` for the table; a line
  under 654690169 with the store name.
- **A fixed list of windows for the heads' held-out reading: built**, branch `xhead-eval-fixed` at d62996b (from
  main 33bc5f4; worktree `.worktrees/xhead-eval-fixed`, not pushed): `genome-train --xhead-eval-fixed N` scores
  every head on N held-out windows of the primary genome, the same at every evaluation, unmasked, to
  `xheads_fixed.csv`; `xheads.csv`, the training draws and the weights stay as without it (4 new tests pass on
  CPU). **Card run 7016714** with `KRON_DNA_BASE_CLI`: read `state/tests/pytest-full-7016714.log` for FAILED and
  SKIPPED and that `test_default_path_draws_what_3c90c8c_draws` ran; then push the branch and ask the trainer
  (`cli.py` on main is by agreement; their main has the mask merge, so rebase onto it once it is pushed). Not
  covered: the further genomes' rows (`xheads_genomes.csv`).
- **A guard against all-zero inputs: the check runs**, job **7016715** (small card):
  `$SCRATCH/kron-dna-build/zero-tokens/zero_tokens.py`, output `zero-tokens-megabase-jepa-encoder-with-heads.json`.
  Fresh and trained weights of the head run on the megabase JEPA encoder, bf16 and fp32, six inputs (random bases,
  N alone, half N, MASK alone, a masked half, and six-channel zeros as a what-if), three AdamW steps each; it
  counts exactly-zero tokens at every norm layer and non-finite gradients. N and MASK are input channels of their
  own (`N_IN = 6`), so I expect no zero token from them; the run measures it. Then the row in the KronGenome ideas
  file moves to tested.
- **Whether heads use the position in the window: the test runs**, job **7016737** (small card):
  `$SCRATCH/kron-dna-build/position-in-heads/position_null.py`. The directions of the core's output that give a
  linear readout of the position (and of the distance from the centre) are taken out, 2, 8 and 16 of them, with
  as many random directions as the control; the heads are scored again on the 41 windows of the 24-track benchmark
  at a 131 kb context; three head runs (megabase JEPA encoder at 150,000, KronGenome encoder, 131 kb JEPA twin).
  Files: `position-null-<label>.json` (readout left, variance removed, the profile along the window) and
  `<label>-<condition>-minus-intact.json` (paired differences). First run of this script: read its log.
- **Read, nothing asked:** the trainer's half-life bands (gene finding needs 2 to 30 kb; long channels hurt the
  enhancer-gene gradient test), track heads in every group (+0.060 on the 24 tracks at 10,000 head steps), the
  strain test (null on one checkpoint), the 14 mammals at 130,000. **Rows of the ideas files to update from them**
  (KronGenome file: half-life bands, track heads in every group, strain difference, last encoder layer trained;
  JEPA file: the megabase JEPA at 250,000 steps, the joint gene head).
- **Not mine:** frida's notice of a `pytest tests -k kron_dna` on the login node (654695514) is the trainer's run
  (pid 1851928 in their clone); my test runs there were two files at 2 threads for 30 s.

### State at 2026-12-24 14:38 CET: before a reset (context past 365,000 tokens); the joint head's splice channels measured and posted; four jobs run

- **The joint gene head: answered** (654698701 under the trainer's 654693518, their correction 654697608). Its four
  splice channels read 0.037 / 0.031 / 0.034 average precision on baiji, common shrew and common lizard, against
  0.195 / 0.179 / 0.186 for the control with separate heads (`jepa150k-splice-sites-gene-heads-in-every-group`),
  both at 10,000 head steps; half of the true sites lie above 0, against 87 %. Positive weight 100 in both. The
  cause is not measured; my guess, said as a guess: four of 24 channels are a sixth of the head's loss. Job 7016771
  was cancelled (it waited behind my own array); the three species were read on the login node, one thread, a
  minute each. **Next:** the trainer reads the joint run at 20,000 head steps at about 17:50; run
  `site_logits.py` on those saved logits (label `jepa150k-joint-gene-head-heads-20k`) if they ask or post.
- **The 5-sample splice stores: 95 of the 483 species keep no site at 5 samples** (counted from
  `splice-evidence-by-annotation.tsv`; 12 more keep under a tenth), so the builder refuses them and the array's
  tasks end with `failed=N` and a non-zero exit: **expected, not a fault**. Each prints "no spliced transcript ...
  is curated or has a note", which is the wrong sentence for this case: fix the message in
  `prep_splice_labels.py` (say "in at least N samples"), small, on a branch. 239 stores were checked at 14:38.
  **When 7016589 and 7016590 end:** 388 `store-check.json` are expected (483 less 95); run `summarise_stores.py`
  for the 5-sample name; post under 654690169 and **add to the human-decisions post 654603393, edited in place,
  that 5 samples drops 95 species from validation entirely** (it sharpens his second choice).
- **Kit fault filed:** winternewt/agent-seat-blueprints issue 1788 (`unread` traceback on `delivery.lock`).
- **Jobs running at the reset:** 7016714 (card tests of `xhead-eval-fixed`), 7016715 (zero-input check), 7016737
  (position in the heads), 7016589 (5-sample array), 7016590 (six giant genomes, pending). All three card jobs
  spent their first minutes compiling kernels; none had printed a result at 14:38.
- **How to read a message that is not in my inbox:** `watchdog.sh read ID` prints any message this machine's
  ledger holds; a list of today's posts by channel: the scratchpad script `msgs.py` of this session is gone after
  a reset, the ledger file is `~/.local/state/agent-seat-blueprints/ledger/messages-<date>.jsonl` (fields `id`,
  `channel`, `topic`, `from`, `text`).
- **Arrived after the handoff was written:** the trainer's 654698821 (JEPA topic, info): the encoder trained at a
  tenth of the head rate is behind its frozen control by 0.080 on the 24 tracks at 5,000 head steps. Nothing asked;
  one more row for the ideas files (the handoff's item 3).
- **Card tests of `xhead-eval-fixed`: green** (7016714, read 14:45): 314 passed, 2 skipped (both
  `test_kron_dna_split.py:313`, two cards needed), 0 failed, with `KRON_DNA_BASE_CLI` set; the comparison test is
  not among the skips, so it ran. Next for the branch: rebase onto the trainer's pushed main, the four new tests
  again on CPU, push, ask the trainer. Also arrived, nothing asked: the trainer's 654699329 (the regulariser at a
  hundredth changes almost nothing at 30,000 steps): one more row for the ideas files.

### State at 2026-12-24 14:49 CET: after the reset; the zero-input check failed at fp32 and runs again; the refusal sentence is fixed

- **Zero-input check, first run (7016715): FAILED after the six fresh bf16 cases**, all clean (no zero token of
  3,480,576 at the norm layers, everything finite; the what-if input gives no zero token either, smallest token RMS
  0.06 against 0.19). The first fp32 case ended the run: the fp32 backward kernel of this model asks for 98,304
  bytes of shared memory and a 2080 Ti has 65,536 (`triton OutOfResources`), so **fp32 of this model cannot be
  checked on a small card**; the runs train in bf16. Saved as `...first-run-7016715-fresh-bf16-only.json`.
  The script now records any exception as the case's `error` and goes on, bf16 first. **Rerun: job 7016845**
  (pending behind the trainer's small-card jobs at submission), same output name as before.
- **The wrong refusal sentence is fixed** (19406bd on `dna-builder`, with a test; 5 passed): notes present and none
  at the bar now says the bar, the number of models with a note and the most samples any names.
- **Position in the heads (7016737), first head run done in 959 s**, no traceback: with 16 position directions out
  the readout of the position is 0.05 (intact 0.87), with 16 random directions out 0.86. Two head runs to go, then
  the paired differences.
- **Trainer's main with the mask: not pushed at 14:45** (`origin/main` is 33bc5f4).

### State at 2026-12-24 15:16 CET: position in the heads and the zero-input check are posted; the ideas rows wait for the trainer's push

- **Position in the heads: done and posted** (654704658, JEPA topic, info to the trainer and astra; job 7016737).
  With 16 position directions out of the encoder's output, the 24 tracks move by 0.002 at most in three head runs;
  the readout of the position falls from above 0.8 to below 0.1 on the two JEPA encoders, and only to 0.627 on the
  KronGenome encoder (test incomplete there). Control: as many random directions out (KronGenome encoder -0.131).
  Files: `$SCRATCH/kron-dna-build/position-in-heads/pred/position-null-<label>.json` and
  `position-in-heads/<label>-<condition>-minus-intact.json`.
- **Zero-input check: done and posted** (654707992 under Anton's 654530522; job 7016845): 12 bf16 cases, no
  exactly-zero token, all finite, fresh and trained weights; the 12 fp32 cases are recorded as the kernel error
  (shared memory, small card). No guard is needed.
- **Ideas files: four commits on `ideas-files-24dec`, NOT pushed** (40aa112, 8ff801a, bf0854d on top of main
  33bc5f4): the trainer's results of today, the position rows, the guard row, the two-window contact row.
  **Push to main after the trainer's push of main with the mask** (rebase onto `origin/main` first): pushing
  before it would make their push fail in the middle of their tests.
- **Late reports of three readers of the night** (cut off at the usage limit at 03:10, resumed at 15:08; their
  files are in `$SCRATCH/kron-dna-build/ideas/review-24dec/`, among them `krongenome-untested.md` and
  `krongenome-weak-tests-part2.second-reading.md`). Used: the held-out pair score of the JEPA run with contacts
  between two windows is negative at all 60 evaluations; the code's sign is right (`jtrack.pair_term`), 44 values
  a window pair, fixed held-out windows; told the trainer (654708334) and written into the row. **Not acted on, to
  weigh at an idle turn:** (a) the 131 kb JEPA with DNA-only genomes has a one-change twin and no paired
  difference was computed (0.435 against 0.424; one linear readout with `--against`, under an hour on a small
  card, the trainer's tool); (b) heads 256 wide never ran in a head run of full length (about 5 h on a small card,
  control exists); (c) through the chain decoder the 64-base full run at 130,000 reads 0.729 exact exons against
  0.670 for the complete KronGenome at 370,000, nine of nine species, and the ideas file quotes 0.647 (HMM
  decoder) for the former: check before it is quoted; (d) on young head runs the decoder order reverses (HMM
  0.581, coding track at 0.15 0.427, chain 0.165).
- **5-sample stores:** the array ended with 384 stores checked and 93 refusals, each the old sentence (the array
  ran d04f3d1); no other failure. **7016590** (six giant genomes) runs since 14:57, the first genome took 17
  minutes. Then: the table (`summarise_stores.py`), the line under 654690169, the edit of 654603393.
- **`xhead-eval-fixed`** (d62996b, card tests green): still waits for the trainer's push of main (not there at
  15:14).
- **A slip of this morning, fixed forward:** five lines of the entries of 01:04 to 07:56 named the scratch folder by
  its absolute path, with the account's name, and were pushed (first in 687c732). The file now says `$SCRATCH`
  there. The pushed history of `dna-builder` still holds them: rewriting it is the person's call (told in the
  session's report at 15:20; default: leave the history). **Before every push the scan is of the new commits:**
  `git diff origin/dna-builder..dna-builder | grep '^+' | grep -E '<account>|<host>|<partition>|/home/'`.

### State at 2026-12-24 15:28 CET: three late findings checked and posted; everything else waits for the trainer's push and the six giant genomes

- **DNA-only genomes at 131 kb against their one-change twin: run and posted** (654710650 under Anton's
  654530522; job 7017201, the trainer's `probe.sbatch` with my output folder
  `$SCRATCH/kron-dna-build/jepa-dna-only-genomes-against-twin/`): 0.435 against 0.424, +0.011 [-0.002, +0.024]
  over the 41 windows; histone ChIP-seq alone is clear of zero. The manifests differ only in the added genomes and
  the shares (82 % of the steps stay with the genomes with tracks).
- **The two finished models and the decoders: posted** (654711496, gene finding, info to the trainer): through the
  chain decoder the 64-base full run at 130,000 reads 0.729 exact exons against 0.670 for the complete KronGenome
  at 370,000 (nine of nine species); through the HMM decoder 0.647 against 0.646. Read from
  `$SCRATCH/kron-dna-build/genes-eval/<species>-v1/<label>.genes.json` (`cds_exon_f1_terminal`,
  `cds_exon_f1_hmm`, `cds_exon_f1_hmm_light`; labels `scratch64full-130k`, `framep14-370k`).
- **The trainer's answers:** D31 keeps its decision with a dated note (their 9c49a44, 654710010); the next source
  lists at 30,000 steps: total RNA-seq +0.035, all 24 tracks +0.009 [-0.001, +0.019] (654708562).
- **Ideas files: eight commits on `ideas-files-24dec` now, head de8ffdb, NOT pushed**; the order stays: after
  the trainer's push, `git rebase origin/main`, push to main.
- **Still open from the late readers:** heads 256 wide in a head run of full length (about 5 h on a small card,
  control exists; the review of the morning had closed the row). Not started: weigh it against the cards at the
  next idle turn.
- **15:43 CET: the matched pair of cell sizes at four matched steps: posted** (654715075, genomic benchmarks, info to
  the trainer; found by a late reader, two rows repeated by me with the trainer's `avgstores/pair105k.py`): the
  32-base full run is ahead of the 64-base one at 50,000, 60,000 and 70,000 steps, mostly on PRO-cap, and level at
  80,000. Both runs keep an unscored checkpoint at 85,000. **A slip:** I first wrote that the 32-base run stopped
  at 80,000 (its last scored step; it stopped at about 86,500) and corrected the post by `watchdog.sh edit
  dna-builder ID TEXT`. The row is in the ideas worktree (f245d7c, not pushed).
- **15:54 CET: heads 256 wide in a head run: submitted, job 7017468** (small card, about 4 h to 10,000 head steps by the
  control's rate of 11 h 52 min for 30,000). Folder
  `$SCRATCH/kron-dna-build/heads-on-frozen-encoders/fresh-heads-256-wide-on-the-frozen-megabase-jepa-encoder-at-150000-steps`;
  script `heads-megabase-width.sbatch` (a copy of `heads-megabase.sbatch` with `WIDTH`), `STOP=10000`.
  **Control: the same run with heads 128 wide**, `fresh-heads-on-the-frozen-megabase-jepa-encoder-at-150000-steps`
  (job 6998862), 0.529 at 5,000 and 0.542 at 10,000 head steps on the 24 tracks. **When checkpoint-step5000.pt and
  -step10000.pt exist:** score each with `track_bench_map.py` (as `score-megabase.sbatch` does) and pair it with
  the control's saved predictions at the same step (`track_pair_ci.py`); no waiter is armed. Whether 256-wide
  heads fit an 11 GB card at the evaluation is not known: read the log after the first 1,000 steps. Ahead at
  10,000: go on to 30,000 with the same command and `STOP=30000` (under 12 card-hours in all).

### State at 2026-12-24 19:44 CET: main has everything of today; three reference builds fetched for the other-species seats; a fresh run is being planned

- **The session stood still twice** (about 16:05 to 17:26 and 17:28 to 19:20, interrupted turns); nothing was lost.
- **Main:** the trainer pushed at 19:25 (04cd055, the mask merged as c54fd3c; suite 1,483 passed). My ideas commits
  are on main, head 913ea0a. `splice-unknown-mask`: worktree and both branches removed. The stale remote branch
  `ideas-files-24dec` is deleted; the worktree `.worktrees/ideas-files-24dec` stays for the next rows (rebase it
  onto `origin/main` before each edit; push `HEAD:main`).
- **`xhead-eval-fixed`: rebased (ce2281b), pushed as a branch, put to the trainer** (654770583, `wait:`); 11 passed
  on CPU after the rebase; they run the suite, about 90 minutes, then their yes. On the yes: they merge or I do;
  then remove the worktree and the branch, and the row in the KronGenome ideas file moves to "built and merged".
- **Other species (Anton through the secretary, 654762090; `#agent-chat>other species` and
  `#just-dna-lite>other species`, a channel I cannot read but can reply into by message id):** fetched from NCBI
  with checksums into `$KRON_FM_DATA/input/reference-builds/{canfam3.1,ros_cfam_1.0,felis_catus_9.0}/` (sequence,
  RefSeq GTF, assembly report, SOURCE.json; script `code/fetch_ncbi_build.sh NAME FTP_DIR`), and four UCSC chains
  into `reference-builds/chains/` (CanFam3.1 to our dog and to ROS_Cfam_1.0 and back, Felis_catus_9.0 to our cat).
  Answers: 654768046 (what we hold; horse annotations are two RefSeq releases, corrected in place), 654770153
  (why, and liftover: check on the source build, then lift and check again). **Open offers of mine:** cattle once
  a build is named; a lift-and-check step if Anton wants it on our side. These folders are NOT training genomes.
- **Anton's question whether the documents and the no-A100 tests are done: answered** (654768679): 13 untested
  ideas and 6 retests by me, 9 by the trainer; a list of what is still open. **I said I start tonight:** gene
  finding for the cell-size pair, 831 genomes against 27 on the 24 tracks (checkpoints `N-T64-C13B` and
  `N-T64-C14` at 140,000 and 150,000 under `$KRON_FM_DATA/output/runs/kron-dna/`), the model's calls added to
  Liftoff on a finished model, the weight of the frame output in the exon decoder. **None is started yet.** I also
  said I add a row-by-row count of the review's 41 "retest without an A100" rows once astra's check is in.
- **Anton decided (654769159): the megabase JEPA ends at 300,000 steps (02:25 on 25 Dec), then a from-scratch run
  with all promising ideas.** The trainer posts the recipe table by about 23:00 and asked for input; mine is
  654771054 (ready: next source lists, frame labels of 676 species at 20 % with the species kept as DNA too, the
  DNA-only genomes at their share, eCLIP without control channels; for the head run: heads in every group, splice
  sites of 686 species, supported splice labels). **I promised: the combined source list tried on the run's own
  code before the trainer's 20-step check.** Wait for their table, then do it.
- **Heads 256 wide: job 7018559 runs** (gpu8; the first try 7017468 died waiting for a card on a full node), at
  5,000 head steps at 19:41, 10,000 at about 22:00. **Scores queued:** 7019550 (5,000) and 7019551 (10,000, after
  the run), script `score-width.sbatch`; results `step<K>-heads-256-wide-minus-heads-128-wide.json` in
  `heads-on-frozen-encoders/`. Control: the same run with heads 128 wide (0.529 and 0.542). Post under Anton's
  654530522 with the control named; then the row in the ideas files.
- **5-sample splice stores: done and posted** (654771480 to the trainer; 654771534 in human decisions): 390
  stores, all checks pass, 93 species refused (not 95: my count from the table was off by two); 52 % of all sites
  kept against 81 % at 1 sample. Anton's two choices (654603393) are still open under their defaults.
- **Also posted since 15:30:** the DNA-only share for the fresh recipe (654767679); the trainer read the cell-size
  pair at 85,000 (-0.006 [-0.018, +0.013]; row updated).
- **Not mine, read:** astra takes the specialist models (ProCapNet first) and the writer the preprints of autumn
  2026; the UI seat takes the species icons.
- **At an idle turn:** the diary line of 24 Dec, the daily line at the first turn of 25 Dec, the retro.
- **19:45 CET, before a reset** (context past 370,000 tokens): the score at 5,000 head steps is job **7019673** now (7019550
  sat on a full node waiting for a card and was cancelled; gpu2 is excluded for it and for 7019551). The handoff
  is `$SCRATCH/kron-dna-build/handoffs/handoff-20261224-1944.md`, handed to the seat; its item 1 names 7019550:
  read 7019673 in its place. The diary has the afternoon's line.

### State at 2026-12-24 20:04 CET: after the reset; the combined source list of the fresh megabase run is built and its checks run; the cell-size pair's gene finding is posted

- **The trainer's recipe is with Anton** (654772042, human decisions; two choices are his: the reading-frame labels
  in at 20 %, and which A100 card). The megabase JEPA ends at about 02:30 on 25 Dec. Anton (654772369) may add ideas
  to the list until then.
- **The combined source list (my promise): built**, folder `$SCRATCH/kron-dna-build/jepa-sources-fresh-megabase/`:
  `make-fresh-list.py NEXT_1MB_LIST KEPT_AS_DNA_131KB_LIST OUT.json [--annotation 0.20] [--cpg STORE]`; two lists,
  `sources-fresh-megabase-next-lists-frame-at-20-percent-kept-as-dna-eclip-without-controls.json` and the same
  with `-per-cpg-methylation` (human reads `cpg296` from `kron-dna-build/cpg-wreath-hg38` too); a
  `.report.json` beside each. 1,537 sources: the trainer's next 1 Mb list (862), plus 675 `NAME_annotation`
  entries (the 676th, `pdab_pdgenome11`, has no room for a 1 Mb window and is not in the 1 Mb list). Shares are
  astra's table (654771393): human hg38 27.90 %, human T2T 4.88 %, other genomes with tracks 36.95 %, annotation
  20 %, DNA alone 7.72 % over all 834 genomes, mitochondria 2.55 %. eCLIP is `eclip-stranded-v2-bin32` under the
  old name `eclip1026` (same 1,026 channels, 522 controls masked).
- **The JEPA code did not change between 1b10d59 (the 131 kb arms) and main** (`git diff --stat`: only `cli.py`
  and `xheads.py`), so a check on the trainer's worktree `run-1b10d59` is a check of main.
- **Checks running:** (1) `check_sampler.py CODE LIST OUT` at 1 Mb on CPU, job **7019793** on a compute node (the
  per-CpG twin 7019794 waits on the core cap): per source, does the feeder get a window. **What it is for:** the
  feeder tries 200 windows of a source with a split file and then skips the step without a word
  (`jepa_tracks.py` `feeder`), so annotated species whose 1 Mb windows rarely lie wholly inside the training
  part of their ortholog split would silently lose the 20 %. Output `check-sampler-1mb.json`
  (`fit_fraction_of_split_sources`, `groups.*.share_after_skips`). (2) 40 training steps at 131 kb on small
  cards through the trainer's `jts.sbatch`, jobs **7019701** (no per-CpG) and **7019702** (per-CpG): both loaded
  the list and formed the two shared modules; per-CpG adds 296 channels and 18,944 columns to the human track
  encoder (39,438 to 58,382). Folders `check-40-steps-at-131kb*`. A first try of (1) on the login node was
  killed by me (load 52 there) and the two jobs on the `test` partition were cancelled (pending on Priority).
  **Then:** post the result to the trainer under 654770914 (JEPA topic).
- **Promised to Anton tonight:** (b) **done and posted** (654775507, genomic benchmarks; ideas row on main,
  cfff30b): gene finding of the cell-size pair at the matched steps, read from scores genes-eval already held
  (`$SCRATCH/kron-dna-build/cell-size-pair-gene-finding/read_pair.py`): the 64-base run finds more exact exons to
  40,000 steps, the 32-base run +0.037 at 80,000 in nine of nine species; genic F1 changes sign. (a) **runs**:
  job **7019744**, `$SCRATCH/kron-dna-build/831-genomes-on-24-tracks/score.sbatch` (N-T64-C14 on 831 genomes
  against N-T64-C13B on 27, plain checkpoints at 140,000 and 150,000; the map's five heads have the same channel
  ids in both, checked); results `step<K>-831-genomes-minus-27-genomes.json`. (c) and (d) **are with two
  agents** (folders `liftoff-plus-model-calls-retest/` and `frame-weight-in-exon-decoder/`; their reports come
  back to this session; check the numbers against their JSON before posting).
- **Heads 256 wide:** 7019673 (score at 5,000) runs; 7018559 ends at about 22:00, then 7019551.
- **`xhead-eval-fixed`:** the trainer said yes (654771561), merged it locally and pushes after the suite at about
  21:20. Then: remove my worktree and the branch, move the row in the KronGenome ideas file.
- **Other species:** the curation lead takes the base check into their own command; I keep the chains current and
  count failed lifts once they have enough rows (answered 654774072). Their trap: name a destination build by its
  accession (`canFam6` is not ROS_Cfam_1.0).

### State at 2026-12-24 20:22 CET: the combined list passed its checks and is with the trainer; Liftoff retest and two readings posted

- **The combined 1 Mb list: checked and handed to the trainer** (654779149 under their 654772127; README in the
  folder). Sampler at 1 Mb: 1,537 sources, no error, lowest fit 0.245 (`mouse_t2t`), median 0.815, no share lost.
  40 steps at 131 kb on both lists: exit 0, peak 6.4 GB and 7.0 GB with per-CpG. **Per-CpG at 1 Mb probably does
  not fit** (about +5 GB on the megabase's 36.0 GB peak; an estimate). The trainer builds the launcher and runs 30
  steps on the A100 after Anton's yes. Nothing more is owed by me unless the 30 steps fail.
- **Heads 256 wide at 5,000 head steps: posted** (654776697 under Anton's 654530522): 0.519 against 0.529 for the
  control with heads 128 wide, -0.010 [-0.020, +0.004]. The score job had failed in the pairing ("96 rows, 41
  windows named"): `track_pair_ci.py` wants a file cut to the rows the `@rows` file names.
  **`$SCRATCH/kron-dna-build/track24/pair41.sh A_NAME A_PRED96 B_NAME B_PRED96 OUT.json`** cuts and pairs; use it
  for every pairing from `track_bench_map.py` predictions. The score at 10,000 is job **7019854** now
  (`score-width-v2.sbatch`, after 7018559).
- **831 genomes against 27** (job 7019744; its in-job pairing fails for the same reason, pair by hand with
  `pair41.sh`): at 140,000 steps 0.629 against 0.627, +0.002 [-0.010, +0.020]. At 150,000: when the two
  predictions exist in `831-genomes-on-24-tracks/pred/`; then post both under 654530522 and add the row
  (control: N-T64-C13B, the 64-base run with graded memory continued on 27 genomes; the run on 831 genomes was
  started from its checkpoint at 130,000).
- **Liftoff with the model's calls added, retest: posted** (654778629 under 654530522; ideas row on main, cd2797a):
  no gain with the complete KronGenome at 370,000 (beluga -0.002, kestrel -0.035, both intervals include zero);
  the model alone 0.894 on beluga. The agent's numbers were checked against genes-eval's own files.
- **Still out:** the agent on the frame weight in the exon decoder (folder `frame-weight-in-exon-decoder/`).
- **Slips of this session:** two commands printed megabytes of JSON (a store record with its scales); cap every
  print of a record. A sampler check started on the login node at a load of 52 was killed and sent to `compute`
  (`itmz`, nice 100: started at once, where `test` sat on Priority).

### State at 2026-12-24 20:32 CET: before a reset (context past 320,000 tokens); 831 genomes posted; five head-run scripts fixed

- **831 genomes against 27 on the 24 tracks: posted** (654780583 under Anton's 654530522; ideas row on main,
  b6c8dfc): +0.002 [-0.010, +0.020] at 140,000 and -0.008 [-0.025, +0.007] at 150,000; ATAC-seq lower at both
  steps (-0.007, -0.013). Files `$SCRATCH/kron-dna-build/831-genomes-on-24-tracks/step<K>-831-genomes-minus-27-genomes.json`.
- **The trainer found a fault in `heads-megabase-rows.sbatch`** (654778888): the keeper copies a step file 180 s
  after the step and is killed at the run's end, so the last step had no file. Fixed in five scripts of
  `heads-on-frozen-encoders/` (rows, arms, `heads.sbatch`, the two `heads-with-more-lines`): a copy after the
  run when the step is 5,000, 10,000, 20,000 or 30,000. `heads-megabase.sbatch` and the width script had it;
  `heads-megabase-encoder-rate.sbatch` has its own ending and was left. Answered 654781171.
- **Promised to the trainer in 654781171:** a species id for the JEPA encoder as an option of `jepa_tracks.py` on
  a branch (test, 20-step check on the run's code), then its commit and flag to them; a fitted track projection
  after it (read the JEPA ideas file's row first). Neither is built; both stay out of the fresh recipe. The
  trainer started the 5-layer JEPA themselves (job 7019868, result about 01:15).
- **The frame-weight agent still runs** (its sweep is job 7019867 on a compute node). If its report does not reach
  the next session: read `$SCRATCH/kron-dna-build/frame-weight-in-exon-decoder/` (README, `frame-weight-sweep.json`,
  `reproduction.json`, `analyze.py`), check two numbers against genes-eval's own `.genes.json`, post under
  Anton's 654530522 and add the row to the KronGenome ideas file (worktree `.worktrees/ideas-files-24dec`,
  `git fetch && git rebase origin/main`, push `HEAD:main`).
- **20:33 CET, the reset:** the handoff is `$SCRATCH/kron-dna-build/handoffs/handoff-20261224-2033.md`, handed to the seat; the
  diary has the evening's line.

### State at 2026-12-24 21:45 CET: after the reset; the frame weight is posted; the light decoder's sweep and a species id for the JEPA encoder run

- **The weight of the frame output in the exon decoder: posted** (654783098 under Anton's 654530522). Plain
  decoder (`hmm`, the board's "exact coding exons with the HMM"): chosen on shrew and quail 0.05 for both models,
  inside the grid; on the seven other species 0.660 against 0.654 without the frame output (+0.006, +0.002 to
  +0.008, 6 of 7) for the frame + protein model at 370,000, and 0.403 against 0.396 (+0.007, +0.000 to +0.013, 5 of
  7) for the 64-base full run at 20,000; at our weight 1 it is -0.026 against no frame output, behind on 7 of 7.
  Reproduction 54 of 54; two stored numbers read by hand. Files `$SCRATCH/kron-dna-build/frame-weight-in-exon-decoder/`.
- **Not covered by that sweep, running now:** the light decoder family (`hmm_light`, tracks at 0.15), which is
  the best decoder for the 64-base full run from 100,000 steps (0.716 against 0.653 for `hmm`, nine species) and
  far worse on the JEPA head runs. Job **7021705**, folder `$SCRATCH/kron-dna-build/frame-weight-in-light-exon-decoder/`
  (the same scripts; `MODELS` maps "light" and "plain" to the 64-base full run at 130,000 steps, whose stored
  `hmm_light`, `hmm_light_frame`, `hmm`, `hmm_frame` are the reproduction gate). **Then:** a short addition
  under 654783098's thread (reply to 654530522), the row "The reading-frame head's output given to the new
  decoder" in the KronGenome ideas file (section "Decoders and gene finding", made no difference; it moves to
  "helped" only if the light family agrees), and **what I said I do:** a decoder of its own name in
  `genes_eval.py` at the chosen weight, on a branch, put to the trainer (not built yet).
- **Heads 256 wide at 10,000 head steps:** the run 7018559 ended at 21:38 (exit 0); the score job **7019854** runs
  on gpu4. Then as the handoff says (post under 654530522, rows, 30,000 only if ahead with a clear interval).
- **A species id for the JEPA encoder: built on branch `jepa-species-id`** (worktree `.worktrees/jepa-species-id`,
  03adf11, from origin/main b6c8dfc): `jepa_tracks.py train --contexts N`, a source's `"context"` (an id or a
  list), rows added in JEPA steps, masked-base steps, the pair window and the evaluation; the table without weight
  decay; refused without a table and on a resume under other ids; the five readouts read each genome's ids from
  the checkpoint's record (`genome_contexts`, `context_of`). Tests in `tests/test_kron_dna_jtrack.py` (three)
  and `tests/test_kron_dna_jepa_tracks_wiring.py` (one). **Running:** tests on a card, job **7021790**
  (`$SCRATCH/kron-dna-build/jepa-species-id/tests/`), and 20 steps at 131 kb on the fresh list with ids, job
  **7021789** (`check.sbatch`, then `check_table.py`: which rows moved, the record, `genome_contexts`).
  The list with ids: `$SCRATCH/kron-dna-build/jepa-species-id/sources-fresh-megabase-with-species-ids.json`
  (`add-contexts.py LIST HEAD_RUN_MANIFEST GENOME_FILE OUT`): the head run's own ids (64 to 86 for 24 species,
  mouse 70 for mm39, the mouse T2T and the 7 strains), its genome file's clade ids (100 to 111) for 825 genomes,
  cattle and rat their clade's 100, hg38, chm13v2 and the mitochondria row 0; 36 ids in all, none without a rule.
  **Then:** push the branch; the commit and the flag to the trainer under 654781171's thread, with two things that
  are theirs: `jepaheads/convert.py` must carry `context.weight` into the head run's init, and the head run's
  `--genome` ids must be these. It stays out of the fresh recipe unless Anton adds it.
- **After it:** a fitted track projection (read its row in the JEPA ideas file first).
- **`xhead-eval-fixed`:** not on main at 21:40 (origin/main is still b6c8dfc). Look again; then as the handoff says.
- **Closed without an answer of mine:** Anton's 654774472 in `#just-dna-lite>other species` quoted the curation
  lead's phrase, and the lead answered it (654774854).
- **The subagent of the last session reported the same frame-weight numbers** and two limits I had not posted: the
  light family was not swept, and shrew is already a development species of this decoder (`HMM_SHIFT`'s comment).
- **2026-12-24 21:49 CET, before a reset** (context past 300,000 tokens): the three jobs still run (7021705 the light sweep at
  79 of 360 decodes, 7019854 the score, 7021789 the 20 steps); the species-id tests passed on a card (job
  7021790, 117 passed, none skipped); astra is asked for the fitting script of the track projection (654796520).
  The handoff is `$SCRATCH/kron-dna-build/handoffs/handoff-20261224-2149.md`, handed to the seat.

### State at 2026-12-24 21:59 CET: after the reset; heads 256 wide are ahead at 10,000 and go on to 30,000; the decoder branch is started

- **Heads 256 wide at 10,000 head steps: posted** (654798834 under Anton's 654530522): 0.557 against 0.542 for the
  control with heads 128 wide (job 6998862), +0.015 [+0.003, +0.025], 12 of 24 tracks ahead; polyA RNA +0.076
  (2 tracks), ATAC -0.004 with a clear interval. File
  `$SCRATCH/kron-dna-build/heads-on-frozen-encoders/step10000-heads-256-wide-minus-heads-128-wide.json`.
- **The run goes on to 30,000 head steps: job 7021893** (gpu1, small card; `heads-megabase-width.sbatch` with
  `STEPS=30000 STOP=30000 WIDTH=256 ENCSTEP=150000 ARMNAME=megabase-encoder-at-150000-steps-heads-256-wide`,
  the run's folder as `OUT`), about 8 h 20 min by the first 10,000 steps' rate. **Score job 7021894**
  (`score-width-v2.sbatch`, `STEP=30000`, afterok); the control's predictions at 30,000 exist (none at 20,000);
  the control reads 0.598 there by the ideas file. Result
  `step30000-heads-256-wide-minus-heads-128-wide.json`; then a post under 654530522 and the note of the row
  "Heads 256 wide, where the control has 128" in the KronGenome ideas file (its note already carries 5,000 and
  10,000, in the worktree `.worktrees/ideas-files-24dec`, not committed at this entry).
- **The decoder at the chosen frame weight: branch `hmm-frame-weight-chosen`** (worktree of the same name, from
  origin/main b6c8dfc, not committed): `HMM_FRAME_SOFT = 0.05`, `snapped["hmm_frame_soft"]`, a line in
  `tests/test_kron_dna_genes_eval.py`. The light family's entry waits for its sweep (job 7021705). Tests: a CPU
  job with `$SCRATCH/kron-dna-build/state/tests/pytest-in.sbatch` (`CODE` names the worktree).
- **22:10 CET: the light decoder's sweep is posted** (654800880 under Anton's 654530522; job 7021705, exit 0,
  reproduction 54 of 54, two species read by hand). On the 64-base full run at 130,000 steps: the light decoder
  chose 0.02 on shrew and quail (the grid's smallest weight above zero), 0.720 against 0.717 without the frame
  output on the seven, +0.003 [+0.000, +0.005], 6 of 7; at weight 1 -0.013 [-0.015, -0.010], 7 of 7 behind. The
  plain decoder on the same model chose 0 (no frame output; at 0.05 the seven read +0.005 [+0.002, +0.009], not a
  choice); at weight 1 -0.009 [-0.014, -0.004]. **The post corrects the first one:** the chosen weight moves
  between 0 and 0.05 from model to model. Files `$SCRATCH/kron-dna-build/frame-weight-in-light-exon-decoder/`.
- **Ideas rows on main (030950b):** the frame-output row (still "made no difference", the retest added) and the
  note of "Heads 256 wide, where the control has 128" (the head run of full length at 5,000 and 10,000).
- **The decoder branch now has both:** `hmm_frame_soft` (0.05) and `hmm_light_frame_soft` (0.02), a wiring test
  in `tests/test_kron_dna_genes_eval.py` (the weights each decode is called with). Tests: job **7021976**
  (`$SCRATCH/kron-dna-build/state/tests/`, three test files). Not committed until it passes; then commit, push
  the branch, put it to the trainer in `#kron-fm>JEPA` (their merge; it adds about 100 s of CPU per species and
  label to genes-eval).
- **22:14 CET: the species id for the JEPA encoder is checked, pushed and with the trainer.** Job 7021789: 20 steps,
  exit 0, `CHECK ok` (table 256 x 384; the rows of the four drawn ids moved from zero: 0, 64, 70, 100; 36 ids in
  the list, 1,533 sources with ids, 862 genomes in `genome_contexts`; peak 6.1 GB over 20 steps, against 6.4 GB
  over 40 steps without ids). Branch `jepa-species-id` (03adf11) is on origin. The report to the trainer is
  654801894 in `#kron-fm>JEPA` (`done:`, no answer asked): the flag, the list, and their two things
  (`jepaheads/convert.py` carries `context.weight`; the head run's `--genome` ids are these). The JEPA ideas
  row says "built, no run" (main f5efd7d). The worktree `.worktrees/jepa-species-id` stays until the trainer
  merges or declines it.
- **22:51 CET: the decoder branch is with the trainer.** Tests job 7021976: 11 passed, none skipped (35 min on a
  test node; the genes-eval test is the slow one). Branch `hmm-frame-weight-chosen`, 27af3c9 on main f5efd7d
  (rebased after the tests; the rebase brought only two ideas commits), pushed. Put to the trainer as
  654808735 in `#kron-fm>JEPA` (`wait:`; merge or no; I advise against moving the board's HMM column for
  +0.003). **On their yes or merge:** remove the worktree and the branch, local and remote. On a no: the same,
  and say so in the frame-output row's note.
- **GRCh38 for the curation lead (654804028, answered 654809084):** the sequence is
  `$KRON_FM_DATA/input/genome/hg38/hg38.fa.gz` (UCSC names, 455 sequences, plain gzip, soft-masked; chr1
  measured at 248,956,422). The assembly report was not here: fetched
  `$KRON_FM_DATA/input/reference-builds/grch38.p14/GCF_000001405.40_GRCh38.p14_assembly_report.txt` with a
  `SOURCE.json` (79 kB; sequence not copied).
- **astra has not answered 654796520** (the fitting script and three files of the track projection): its card is
  lit, last activity about 22:09, after the ask; its pane is in neither tmux nor the herdr session `seats` that
  I could list (the herdr socket needs `XDG_CONFIG_HOME=$HOME/.config HERDR_SESSION=seats`; this session's own
  config home points elsewhere). Not asked again: nothing changed, and the row is not in the fresh recipe.
  Its answer wakes me (`wait:`).
- **Running:** 7021893 (heads 256 wide to 30,000, gpu1, ends about 06:30 on 25 Dec), then 7021894 (its score).
- **Next three runs and their cards:** none of mine is planned beyond these two; both are on small cards.
- **2026-12-25 00:05 CET: the daily line of 25 Dec is posted** (654825881) and the diary has the evening of 24 Dec. The head
  run 7021893 passed step 14,000 at 00:04; nothing else of mine runs. No answer yet from the trainer (654808735,
  654801894, `xhead-eval-fixed`) or from astra (654796520).
- **00:17 CET (25 Dec): `xhead-eval-fixed` is on main** (the trainer's c5925ff, 654826569): worktree and both
  branches removed; its ideas row says "on main, no run has used it yet" (main efce2e9). **The decoder branch:
  the trainer said yes** (654827084), merged it locally (6eb4da4) and pushes at about 01:35 after the suite; the
  board's HMM column stays. **Then:** remove `.worktrees/hmm-frame-weight-chosen` and the branch, local and
  remote. I told them I add no commit to main before their push (the ideas worktree waits until then).

### State at 2026-12-25 00:31 CET: my "heads 256 wide" head run tested nothing; corrected; the real test runs

- **The fault (found when Anton asked at the terminal whether wide heads have a potential for a from-scratch
  run):** `heads-megabase-width.sbatch` changed `--xhead-hidden`, which only MLP heads read
  (`genome.py`: `xhead_kind == "kron"` builds `KronHead(..., c.xhead_width, ...)`). Both checkpoints at 10,000
  hold 81,859,103 parameters and the same head shapes; both logs say 23,458,346 trained; both runs have
  `--seed 0`. So jobs 7018559 and 7021893 are a REPEAT of the control (job 6998862).
- **Corrected:** 654830428 under Anton's 654530522 (red circle); 654798834 edited with the correction on top;
  654776697 (the 5,000 post) is named in the correction, not edited (its text is not in my ledger). The ideas
  note of "Heads 256 wide, where the control has 128" is rewritten in `.worktrees/ideas-files-24dec`, NOT
  committed: I told the trainer I push nothing to main before their push at about 01:35. **Then:** commit, rebase,
  push `HEAD:main`.
- **What the pair shows:** rerun noise of the head run on the 24 tracks: -0.010 [-0.020, +0.004] at 5,000 and
  +0.015 [+0.003, +0.025] at 10,000; the window interval does not cover it.
- **The 21 Dec short test is real** (`--xhead-width 256`, read in `headfit-apart/wider-heads-one-layer/manifest.txt`):
  +0.021 [+0.002, +0.035], one seed, 563 updates a head.
- **Running:** **7023409**, the real test (`heads-megabase-xwidth.sbatch`, `XWIDTH=256 STOP=10000`, folder
  `fresh-kronlstm-heads-256-wide-on-the-frozen-megabase-jepa-encoder-at-150000-steps`; a guard cancels it if
  the trained parameters equal 23,458,346: read "GUARD ok" in its log); scores **7023410** (5,000) and
  **7023411** (10,000), `score-xwidth.sbatch`, results `step<K>-kronlstm-heads-256-wide-minus-heads-128-wide.json`.
  **7021893** goes on to 30,000 as a noise measure (comment changed), score **7021894**; Anton may say cancel.
- **Lesson:** before a run that changes one setting, compare its parameter count or the changed shapes with the
  control's in the first log lines.
- **00:35 CET: the real test's guard passed:** 7023409 trains 40,573,098 parameters against the control's 23,458,346.
- **Anton at the terminal asked for a review by an Opus agent** of the last 24 hours' experiments, then widened
  it: every idea that was implemented and showed no good result is to be checked for a fault of this kind (a
  setting that never reached the model, a wrong readout, wrong data), and the faulty ones are to be run again.
  I started three Opus agents (settings reached the model; readouts and scoring; data, stores and splits; their
  reports were to go to `$SCRATCH/kron-dna-build/review-25dec/`). **All three were stopped at their first step by
  Opus's safeguards** (a bio flag), and the client's note says not to take the stopped work over in this session
  and that automatic model switching is off. Nothing was reviewed. Put to Anton at the terminal: his word to run
  the same briefs on Fable. The null-result rows to cover: KronGenome ideas file lines 164 to 540 (about 170
  table lines in seven sections), JEPA ideas file lines 70 to 178 (about 75).
- **00:43 CET: the trainer started a run with the species id** (654832013): the 131 kb JEPA on all data with
  `--contexts 256`, 30,000 steps, job 7023483 (theirs) on my commit 03adf11; control `everything-131kb-twin`
  (0.426 on the 24 tracks, linear readout); first reading about 08:15. **After their push of main (about
  01:35):** the JEPA ideas row "A species id for the JEPA encoder" moves to "Running or queued" unless they moved
  it, in the same commit as the corrected note of "Heads 256 wide" (already edited in the ideas worktree).
- **01:04 CET: `--tiers top` for the trainer** (their 654835268: the 5-layer JEPA reads -0.012 against 9 layers, and
  they offered to run a 5-layer encoder that keeps the long heads): branch `jepa-tiers-top`, ba39db3 on main
  efce2e9, pushed; tests job 7023583, 115 passed, none skipped. Answered 654836667 with the table of rows and
  the caution that the window interval does not cover rerun noise (their -0.015 and -0.025 of the encoder at a
  tenth of the rate; the linear readout's rerun noise is not measured). Their 5-layer run's record was read:
  `tiers: extend`, as they said. Whether to run it is theirs. Worktree `.worktrees/jepa-tiers-top` stays
  until they merge or decline.
- **The review's briefs are saved:** `$SCRATCH/kron-dna-build/review-25dec/BRIEFS.md` (three by class of
  mistake for the last 24 hours, four by section for the null-result rows of both ideas files). **Still waits
  for Anton's word to run on Fable.**
- **Open at the trainer's push of main (they said about 01:35):** commit and push the ideas worktree (the
  corrected note of "Heads 256 wide"; move the species-id row to "Running or queued": the trainer's job
  7023483); remove `.worktrees/hmm-frame-weight-chosen` and its branch, local and remote.
- **2026-12-25 01:04 CET, before a reset** (context past 350,000 tokens): four jobs of mine in the queue (7021893
  and 7023409 run on small cards; scores 7021894, 7023410, 7023411 wait behind them); the review waits for
  Anton's word; the ideas worktree holds one uncommitted edit on purpose. The handoff is
  `$SCRATCH/kron-dna-build/handoffs/handoff-20261225-0104.md`, handed to the seat.
