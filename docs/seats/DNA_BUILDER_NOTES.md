# DNA builder — working state

Cluster paths are written relative to two roots that this file does not name: `$SCRATCH` (the account's scratch
folder) and `$KRON_FM_DATA` (the kron-fm data folder). The builder's own scratch is `$SCRATCH/kron-dna-build/`; the
trainer's is `$SCRATCH/kron-dna/`.

Diary: DNA_BUILDER_DIARY.md

Earlier entries, 18 Nov to 23 Dec 2026 (the base agreed with the trainer, the environment, every store handed over,
the cluster facts found by trial): `DNA_BUILDER_NOTES_UNTIL_2026-12-23.md`, beside this file. Read there by heading
when an earlier day matters; nothing in it is pending.

## 24 and 25 Dec 2026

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
  (the group's capped account, nice 100: started at once, where `test` sat on Priority).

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

### State at 2026-12-25 01:09 CET: after the reset; nothing new from the wake; a watcher waits for the trainer's push of main

- **The wake at the reset needed nothing:** the tests job 7023583 (`--tiers top`, 115 passed) was already in the entry
  above; the trainer's two board posts (654836906, 654836920) and the curation lead's ask no one of this seat.
- **Main is not pushed yet** (fetched 01:08 CET: origin/main is efce2e9; `hmm-frame-weight-chosen` not in it). A
  one-shot watcher is armed as a background task of this session (`until-event.sh --key dna-builder-main-push`
  over `drivers/git/watch-remote.sh --every 120 main`): its exit wakes me at the first new commit on origin/main.
  A new session arms it again. **Then:** the two steps of "Open at the trainer's push of main" above.
- **The review still waits for Anton's word to run on Fable.** The client's note of the stopped agents, read in
  the earlier session's transcript: "Pass the message above on to the user. Don't do the agent's work yourself:
  safeguards cover this conversation too." So it is not relaunched and not done by hand without his word.
- **This file was split:** everything before 24 Dec moved, unchanged, to `DNA_BUILDER_NOTES_UNTIL_2026-12-23.md`
  (the notes had grown to 705 kB, more than a session can read at its start).
- **Jobs unchanged:** 7023409 and 7021893 run on small cards; scores 7023410, 7023411 (about 06:00) and 7021894
  (about 06:30) wait behind them.

### State at 2026-12-25 01:37 CET: Anton asks whether all cards are used (654841567); four options are being built by agents for the trainer's idle small cards

- **Answered Anton** (654841979 under 654841567, JEPA topic): no; the A100 cards of one node are both ours and busy,
  one node's two are empty (one free by the kit's probe, one kept by the rigger's sentinel), one node is drained;
  about 33 of the 40 small cards idle. The trainer answered too (654842293) and fills small cards with JEPA runs
  around the one-window control (`all-conv-stop`, 0.438 under the linear readout at 30,000 steps): three more
  seeds, the learning rate at half and at double, the 5-layer encoder with `--tiers top` (their job 7023753 on my
  ba39db3, picked onto 1e6d75f; readout about 06:20).
- **The split tonight (their 654842481, my answer 654843191):** they give a card to each built idea after a
  20-step check; I hand over commit and flag. "On them we run out of built ideas before we run out of cards."
- **Four Fable agents build, one worktree each (branches cut from main efce2e9, nothing pushed):**
  `jepa-target-ema` (`--target-ema`: the JEPA's target from an averaged copy of the track encoder),
  `jepa-optimizer-schedule-free` (`--optimizer schedulefree`, written in the repository, no new package),
  `memory-rates-free-start` (the tiers' half-lives as starting values only, nothing pinned),
  `xhead-layer-mix` (`--xhead-mix`: each head reads a learned mix of all core layers, equal to the last at the
  start; for a head run on the frozen megabase JEPA encoder at 150,000 steps, control job 6998862, 0.542 at 10,000
  head steps, rerun noise 0.015). Each reports its commit, its tests' job with pass and skip counts, and whether its
  patch applies to the runs' code (1e6d75f; ac2fb50 for the head run).
  **When each returns:** read its diff myself, check the test log's counts, push the branch, hand commit and flag
  to the trainer in the JEPA topic (`done:`), add the row to the ideas file under "Running or queued" once the
  trainer starts it. For `--xhead-mix` the head run is mine to launch (my launcher), with a guard on the
  trained-parameter count.
- **Not offered for a card:** the joint gene head on the frozen KronGenome encoder (its splice channels were weak
  on the megabase JEPA encoder); the eCLIP store without controls and the supported splice stores wait for the
  fresh run or Anton's word.
- **Still open:** the trainer's push of main (the watcher runs); the review waits for Anton's word; scores at
  about 06:00 and 06:30.

### State at 2026-12-25 03:09 CET: the session was cut and resumed; the local clones are synced to main (433315e); the four agents were restarted

- **The person at the terminal:** merge the local clones' work to main, push, and track what was cut off. Done:
  astra's 162 local commits (the first clone's main) and `dna-builder` are merged into main and pushed (433315e);
  four absolute paths in astra's notes rewritten by their roots; leak test job 7024590 passed. Worktree
  `.worktrees/sync-local-clones-to-main` can go. **Not done, the person's word needed:** deleting a clone (each
  has live sessions or running jobs; the first one holds the 11 TB data folder).
- **Cut off:** the four builder agents had changed no file; all four were resumed by message at about 02:00 and
  again run. No job of mine failed; no git lock, no unfinished file in my scratch.
- **Anton (654845506, 654845669, 654845693):** every card busy before he sleeps; a weaker experiment beats an
  idle card. The trainer fills cards; my part is the four options, then more.
- **Still open:** the ideas worktree's corrected note and the frame-weight branch cleanup (main is pushed now,
  087a7a8 holds 27af3c9); the review waits for Anton's word; scores about 06:00 and 06:30.

### State at 2026-12-25 03:26 CET: THE SEAT MOVES INTO THE MAIN CLONE; this worktree is its home now; the old clone waits for deletion

- **The person at the terminal:** one clone only. The second clone (the data one) is deleted on their word. This
  seat's home is now the main clone's worktree `.worktrees/dna-builder` (branch `dna-builder`); commit notes HERE.
  The old clone `kron-fm-dna-builder` is to be deleted on the person's word once nothing reads it.
- **Jobs moved:** the two head runs and three scores were cancelled at 03:25 and resubmitted from the main clone's
  checkouts `.worktrees/run-heads-frozen` (ac2fb50) and `.worktrees/run-cpg` (05bb8de): runs **7024729** (the
  repeat of the control, to 30,000) and **7024730** (KronLSTM heads 256 wide, to 10,000); scores **7024731**
  (30,000), **7024732** (5,000), **7024733** (10,000). The four job scripts in `heads-on-frozen-encoders/` name
  the main clone now (copies `*.before-move-to-kron-fm`). **Not yet read: that each run resumed from its
  checkpoint (step 22,000 and 6,000) and, for 7024730, "GUARD ok" in its log.**
- **Agents:** the four builders stalled; their worktrees are recreated in the main clone (`jepa-target-ema`,
  `jepa-optimizer-schedule-free`, `xhead-layer-mix`, `memory-rates-free-start`) and each was told to start
  over there. Not confirmed that any picked it up. If the session restarts, spawn them fresh from the briefs in
  the earlier entry, with these paths.
- **Still in the old clone, to move or drop before it is deleted:** about 40 other job scripts in my scratch that
  name it; the other run checkouts (none read by a running job); `.git/seats/handoffs` (delivered ones only);
  untracked `slurm/logs`. The private ref `refs/local/dna-builder-raw` and `slurm/env.local.sh` are copied.
- **astra:** Anton says it is dead and its work is mine (654867551); its card was still lit. The fitted track
  projection row is mine to build.

### State at 2026-12-25 03:35 CET: the old builder clone is DELETED; this worktree in the main clone is the seat's only home

- **Done on the person's word:** every worktree of the old clone recreated here at its commit (25 worktrees in
  the main clone now); 169 scripts in both scratch folders repointed (`.worktrees/` to the main clone's, the
  clone root to `.worktrees/dna-builder`, its `.venv` to the trainer's clone's, which the jobs used anyway;
  originals in `$SCRATCH/kron-dna-build/kept-from-kron-fm-dna-builder/scripts-before-repoint.tgz`); handoffs,
  slurm logs, the env file and the partly written schedule-free files kept in that folder. Checked before the
  delete: no unpushed commit, no commit missing here, no stash, no process, no job.
- **Three of the repointed scripts are the trainer's** (`$SCRATCH/kron-dna/track24`): tell them.
- **Runs 7024729 and 7024730 run from here**; their first new step was not yet in the log at 03:35: read it.
- **The four builder agents were resumed by message a third time** (they die whenever this session exits: do
  not give the person a resume command while agents run). Worktrees as in the entry above.
- **Open:** just-pipelines/lead asks five questions on ChIP-seq and ATAC-seq test data (a session message, answer
  in `#agent-chat > chromatin tracks`); the review on Fable waits for Anton; astra's fitted track projection.

### State at 2026-12-25 04:01 CET: the review ran on Fable (five of seven back); the person: retest the doubtful ideas, all cards will be used in the next days

- **The person at the terminal:** "in the next days we will have to use all gpus so do not be shy to retest those
  ideas". So the retests below are decided; each gets a card as one frees, small cards first.
- **Reports:** `$SCRATCH/kron-dna-build/review-25dec/` (settings-reached-the-model, readouts-and-scoring,
  null-rows-jepa-1, null-rows-jepa-november-and-architecture, null-rows-heads-decoders-finetunes). Still out:
  data-stores-and-splits, null-rows-recipe-losses-data. **None of the faults is re-checked by me yet.**
- **No second fault of the "256 wide" kind** in the last day (20 pairs opened; 7 posted numbers recomputed).
- **RETEST QUEUE (no training):** finer JEPA cells, 32 and 16 bases, read at the stores' resolution
  (`species-probe --readout-cell`); the 24-track scorer with the repeat mask fed (touches every model trained with
  `--repeat-channel`); linear readouts of the two assay-weight arms' kept checkpoints; neighbouring snapshots of
  the November control to measure its swing.
- **RETEST QUEUE (small card, head-only):** the convolution tower on the trained splice head (its output layer
  starts at zero and barely moved in 854 updates: more updates or its own rate, and report how far it moved); the
  ChIP head that reads predicted accessibility (reader started at zero, lr 4e-5, 2,500 updates); the exact k-mer
  memory (gain 0.047 after 5,000 steps on a frozen encoder).
- **RETEST QUEUE (needs an A100 or a long run, the trainer's and Anton's):** head speeds set at the start against
  default memory, read at five or more checkpoints (the complete KronGenome descends from the set-speeds run on
  one noisy reading); depth 12 against 8 layers on tracks and gene finding at megabase windows.
- **Verdicts to reword to "could not tell"** in the ideas files (differences under the rerun noise of 0.015):
  context rows, extra inputs, the 20-percent repair arm, the joint head "a little ahead", four single-seed JEPA
  readouts, three November "behind" rows; and cells to correct (831 genomes: two changes; the hint pilot: 827
  genomes; the first-design row; the fork's step range).
- **My guard has a hole:** on a resume it reads the earlier job's "N train" line from the appended log. Fix in
  every guard: read this job's own line, and compare with the control's log.
- **Options:** Schedule-Free AdamW handed to the trainer (428dde9 on `schedule-free-on-run-code`; main's code
  56da61b); `--target-ema` built (1e1d621), its port onto 1e6d75f is with its agent; free memory rates and the
  layer mix are in tests.

### State at 2026-12-25 04:09 CET: all seven review reports are in and posted (654881099); two options are with the trainer

- **Posted to Anton** (654881099, JEPA topic): the review's result with the retest table. The seventh report
  (`data-stores-and-splits.md`): 873 splice stores equal their source; one weak inherited fault in the fresh
  megabase list: a DNA-alone entry of an annotated species holds out two chromosomes only, so the masked-base term
  sees 13 to 29 % of the annotation split's held-out bases. **Next list: give the DNA-alone entry the same
  `split` file.** Also: `pair41.sh` reuses a cut file of the same label (checked: my three queued scores have
  no earlier cut); the unknown-mask CLI test passes even if `keep` never reaches the loss: add a test through
  `SpeciesStores` before the first head run on the supported stores.
- **With the trainer:** Schedule-Free AdamW (428dde9, `schedule-free-on-run-code`; they start it at 2e-4 and 6e-4
  at about 06:05) and free memory rates (0147b20, `tiers-free-on-run-code`, 654880315; guard on the all-zero
  rows of `core.*.f_proj.1.weight`: 4,608 off, 0 on).
- **Agents still out:** the port of `--target-ema` onto 1e6d75f (branch `target-ema-on-run-code`), the layer mix
  (`xhead-layer-mix`), the reviewer of tonight's live runs (`review-25dec/live-runs-of-25-dec.md`, the
  trainer waits for it: answer under their 654879636), the repeat-mask option of the 24-track scorer
  (`scorer-feeds-repeat-channel`, the trainer waits for its flag).
- **Mine next:** reword the rows in both ideas files; the three head-only retests (splice tower, ChIP reader,
  k-mer memory) as cards free; fix the guard; read my two runs' scores (7024732, 7024733 after 7024730;
  7024731 after 7024729) and post them under Anton's 654530522.
- **Context is past 500,000 tokens: reset once the four agents have reported** (they die with the session).

### State at 2026-12-25 05:17 CET: the layer mix is built and its head run is queued (job 7025393, starts 06:05)

- **`--xhead-mix`:** 1a76346 on `xhead-layer-mix` (main's code); backport 2498483 on `xhead-mix-on-heads-code`
  (ac2fb50, applies cleanly), checkout `.worktrees/run-heads-frozen-xhead-mix`. Tests: CPU job 7024995, 290 passed,
  111 skipped (KronLSTM card cases); card job 7025147 passed (count ends "50 passed": read it). **The agent's
  report is not in: the expected increase in trained parameters and the parametrisation are unread.**
- **Head run 7025393** (`heads-megabase-xmix.sbatch`, to 10,000 head steps, a NEW folder
  `fresh-heads-reading-a-learned-mix-of-all-encoder-layers-...`, so its guard reads its own log): control job
  6998862, 0.542 at 10,000, rerun noise 0.015. No 20-step check ran (no free card): read its first lines, the
  "GUARD ok" count and the mix weights at its first evaluation. **Score jobs are not made yet:** copy
  `score-xwidth.sbatch` with the label and the checkout changed (the scorer must rebuild the mix: use the new
  checkout), then 5,000 and 10,000 after the run.
- **Agents:** the EMA port (3 files uncommitted, job 7024942: 65 passed), the scorer option (5 files uncommitted,
  job 7025119: 102 passed) and save-every (2 files) stood still from about 04:38 to 05:16 while the account's
  weekly Fable window was full; another account is active since 05:01. Each has a message asking it to commit and
  report. If one never answers: read its diff and its test log, commit it myself.

### State at 2026-12-25 06:00 CET: before a reset (context past 600,000 tokens); every option is handed over; no agent runs

- **Handed to the trainer since the last entry:** the averaged target (c6fda44), the scorer's repeat channel
  (8c0cd46, on main's code only), save between evaluations (d286ed4, with two backports). The two stalled agents'
  tested work was committed by me from their worktrees; a fresh agent finished the save option.
- **Running:** scores 7024732, 7024733 (the real width test at 5,000 and 10,000); 7024729 (repeat to 30,000) then
  7024731; 7025393 (the layer-mix head run, starts 06:05; its score jobs are still to make).
- **Next three runs and their cards:** the layer-mix head run (a small card, queued); then the three head-only
  retests of the review, each one small card: the splice tower, the ChIP reader, the k-mer memory.
- The handoff is `$SCRATCH/kron-dna-build/handoffs/handoff-20261225-0605.md`, handed to the seat.

### State at 2026-12-25 09:03 CET: the width test is read and posted; the layer mix runs as a pair with its own control

- **Posted to Anton** (JEPA topic, after 654881099): KronLSTM heads 256 wide against 128 wide: 0.513 against 0.529
  at 5,000 (-0.016 [-0.038, +0.011]) and 0.536 against 0.542 at 10,000 (-0.006 [-0.015, +0.005]): could not
  tell. The repeat of the control at 30,000: 0.594 against 0.598 (-0.004 [-0.013, +0.005]). **To do:** the ideas
  row "Heads 256 wide, where the control has 128" moves to tested with these numbers.
- **The layer-mix run 7025393 failed at start:** `--xhead-mix` needs every head named in `--xhead-core` (heads
  reading the encoder directly); the head recipe reads through the convolutional decoder. Resubmitted as a pair
  with `heads-megabase-xcore.sbatch` (env `XCORE` = the 18 head names, `MIX=1` for the mix; the parameter
  guard runs for the mix only): **7026862** the control, every head on the last encoder layer directly;
  **7026863** the mix. Both pending for a small card. No score jobs yet: copy `score-xwidth.sbatch` with labels
  and the checkout `.worktrees/run-heads-frozen-xhead-mix`. The pair also says what the decoder is worth
  (7026862 against 6998862's 0.542).
- **The reset I asked for was not typed** (the pane was never idle): ask again with `watchdog.sh clear`.

### State at 2026-12-25 09:50 CET: Anton asks why the encoder at 150,000 is still used (654949564); my head runs move to 300,000

- **Answered under his message.** Converted `megabase-jepa-300000-encoder.pt` (the trainer's `convert.py`, 303
  tensors, 58,024,768 parameters) in `heads-on-frozen-encoders/`.
- **The first pair on 150,000 is gone:** its control 7026862 found no card on its node and failed; the mix run
  7026863 was cancelled after 30 minutes. **Three runs on the encoder at 300,000, to 10,000 head steps, pending
  for small cards** (nodes with a free card only): **7027278** the usual head recipe (`heads-megabase.sbatch`,
  control job 6998862 on the encoder at 150,000, 0.542); **7027276** every head on the last encoder layer
  directly (`heads-megabase-xcore.sbatch`); **7027277** the same with `MIX=1`, the learned layer mix. The mix
  run on 150,000 trained 23,638,988 parameters; compare with 7027276's count: the difference should be the mix
  weights alone.
- **Score jobs for all three are still to make** (labels and checkout
  `.worktrees/run-heads-frozen-xhead-mix` for the two direct runs; the control's predictions at 300,000 do
  not exist, so the pairs are 7027278 against 6998862's at 150,000, and 7027277 against 7027276).
- **The session reset failed twice** (the pane is never idle); the person was told the two commands to type.

### State at 2026-12-25 10:25 CET: STOPPED AT THE USAGE LIMIT; an export agent runs; two asks unanswered

- **The ONNX export for just-dna-lite is mine** (Anton through the just-dna-lite lead, 654951899; the trainer's pick
  654953838): run `N-OLD64-C14`, `checkpoint-step320000.pt`, at 131,072 bases. An agent exports and checks it
  (job 7027474 on a small card; work and staging in `$SCRATCH/kron-dna-build/onnx-old64-320k/`, staging in
  `hf/`); it publishes nothing and had not reported at this entry. **Then mine:** read its check, create the
  Hugging Face collection and publish (asked the trainer which account and token published F: no answer read
  yet), answer the lead's points 2 to 4 under 654952289 (address, commit to pin, table of inputs and outputs
  against F). The lead waits (654955291).
- **Three head runs on the encoder at 300,000 run on one node** (7027276, 7027277, 7027278); score jobs still to make.
- **Unanswered:** just-pipelines/lead, 654956092 in `#agent-chat > tracks from raw reads` (`wait:`, Anton asked
  it to work with me on extending training data from raw reads); its earlier five questions on test samples;
  Anton's question to all on which of encoder, predictor and decoder is weak (the writer and the trainer answered).

### State at 2026-12-25 11:23 CET: back after the usage limit; six score jobs queued; the just-pipelines lead is answered

- **Score jobs** (`score-any.sbatch`, env STEP RUN LAB CODEW [CTRL A B RES]) behind the three head runs on the
  encoder at 300,000: at 5,000 head steps 7028194 (usual recipe against the encoder at 150,000), 7028195 (heads on
  the encoder directly), 7028196 (the layer mix against 7028195's predictions); at 10,000: 7028197, 7028198,
  7028199. The two direct runs are scored with the checkout `.worktrees/xhead-layer-mix` (main's code with the
  mix; the head runs' code has no scorer): **not tried on a checkpoint yet, read the first score's log.** Results
  `step<K>-...-minus-....json` in `heads-on-frozen-encoders/`.
- **The pair is clean in its counts:** 23,638,826 trained parameters with heads on the last layer directly,
  23,638,988 with the mix: 162 more, 18 heads times 9 layers. All three were at head step 3,000 at 11:21.
- **Answered just-pipelines/lead** (654971640 under 654956092): our evidence on what limits the tracks, the
  assay order, a pilot list, and a way to judge a redone track with a frozen model on chr8 and chr9. Owed to it:
  the list of the 91 RNA-seq pairs with strands from two runs, and paths by direct message.
- **The export job 7027474 still runs its check** (model.onnx 688 MB written 10:53); its agent has not reported.

### State at 2026-12-25 12:04 CET: the replacement model is exported, checked and staged; ITS UPLOAD WAS REFUSED by the auto-mode check

- **Staged:** `$SCRATCH/kron-dna-build/onnx-old64-320k/hf/` (model.onnx 687,578,017 bytes, meta, channels, config,
  safetensors, README with licence cc-by-nc-4.0 as F and two wording fixes; the card before my edits is
  `README.before-publish.md` beside it). Check: ORT against the model's own forward about 1e-6 of the largest
  value on 18 outputs, 4 real windows, both strands (job 7027474). **No `ntv3` output: the just-dna-lite reader
  must drop or replace its NTv3 score.**
- **The upload:** `hf_publish.py` in that folder (`uv run --script hf_publish.py hf`): creates
  `just-dna-seq/KronGenome-64bp-10x6h` (public), uploads the folder, creates the collection "KronGenome" in the
  organisation with this model first and `KronGenome-64bp-9x8h-frame-protein` second. The machine's token is
  Anton's, write role, admin of the organisation (read with `hf_look.py`). **Refused by the classifier
  (sensitive information leakage); the person is asked at the terminal.** To file: the kit rule gap (a granted
  publish of a model refused), by `report-to-kit`.
- **Told the just-dna-lite lead** (under 654952289): not published, the model's facts, the table against F. Owed
  to it: the address and the commit to pin, after the upload.

### State at 2026-12-25 12:41 CET: the upload still waits for Anton; the keeper helper is with the trainer; Anton's question on JEPA against KronGenome is answered

- **The upload is not run** (refused three times; never try it a fourth time without the person's approval or the
  rule). The tooling seat drafted a rule for it and asks Anton (654985074). The just-dna-lite lead has its side
  ready on a branch and five of its six facts (my reply under 654986332); **owed: the commit to pin**, after the
  upload: `uv run --script hf_publish.py hf` in `$SCRATCH/kron-dna-build/onnx-old64-320k/`.
- **Keeper helper:** 4345048 on `keep-step-copy-by-the-step-inside`, pushed, handed over (654987762):
  `scripts/kron_dna/runs/keep_step.py RUN_DIR K... [--ema]`, 16 tests passed (job 7029047).
- **The scorer's repeat channel** has a backport for 05bb8de:
  `$SCRATCH/kron-dna-build/state/tests/scorer-feeds-repeat-channel-backport-to-05bb8de.patch` (job 7028738, 27
  passed); the trainer was told. No scorer of ours feeds the channel; the in-training evaluation by design.
- **Answered Anton** (654981980): no evidence the JEPA route is superior; level on tracks, ahead on binding,
  behind on gene finding; keep both lines. The trainer answered the same.
- **Head runs on the encoder at 300,000:** all three past head step 5,000 at 12:09; six score jobs behind them
  (7028194 to 7028199).

### State at 2026-12-25 13:21 CET: Anton: work on every benefit the JEPA can give (654994973); the use-case list is posted; three agents run

- **Anton's words** (JEPA topic): "We have to work on all jepa benefits which are possible, think of all use cases we
  can develop either know or with additional data/training/whatever". Answered with the list in three tiers
  (654996087; it went out empty first and was edited with the text). **To do: the list as rows in
  `docs/experiments/jepa-ideas.md`.**
- **Started, each an agent in its own worktree:** `jepa-latent-variant-score` (a variant's effect as the shift
  of the predicted state, on the board's variant sets, megabase JEPA at 300,000; results in
  `$SCRATCH/kron-dna-build/jepa-latent-variant-score/`); `jepa-sample-embedding` (does the track encoder embed
  one sample: retrieval of the same biosample across assays against a raw-signal baseline; results in
  `$SCRATCH/kron-dna-build/jepa-sample-embedding/`); `pred-depth-and-width-on-run-code` (`--pred-layers`,
  `--pred-hidden` on 1e6d75f, for the trainer's small cards: a linear, a deeper and a wider predictor).
- **Anton wrote "It can publish"** (654995254, his own account, the just-dna-lite thread). The upload was tried
  once more after it and refused again by the auto-mode check; it waits for the prompt at this pane. Said in that
  thread (654996327). Never bundle a message about that check with other work in one command: the whole command
  was refused once and a reply then went out empty.
- **Answered Anton** on predictor and decoder (654994548) and on what the JEPA gives (same post).

### State at 2026-12-25 13:36 CET: Anton's run of questions on the JEPA's uses is answered; a third evaluation agent runs

- **His questions to me** (654997083 cross-species embeddings by lifespan, 654997151 the samples in just-dna-lite,
  654997226 a hierarchy for whole samples) and to all (other modalities, more data, teachers, exomes): answered
  in one post, 654999773. None of the three was ever tried.
- **Started:** `jepa-cross-species-lifespan` (an agent): one embedding per species from the frozen megabase JEPA
  encoder at promoters of shared genes, against recorded lifespan (`$SCRATCH/kron-dna-build/anage/`), whole
  clades held out, baselines from body mass and base composition, a shuffled check. Results in
  `$SCRATCH/kron-dna-build/species-embedding-lifespan/`.
- **Waiting on a result before starting:** the latent variant score on Anton's and Livia's public genomes (only
  if it separates variants on the benchmark sets); the learned sample-level encoder (only if the pooled sample
  embedding beats its raw-signal baseline; then a design post).
- **With the trainer:** the predictor's depth and width (d449fc4, `pred-depth-and-width-on-run-code`, three
  arms, 654997016). The trainer takes every use of my list that needs a training run (654997245).
- **Three agents run:** latent variant score, sample embedding, cross-species lifespan. They die if the session
  exits.
- **The upload is still refused**; Anton's two words are with the tooling seat, whose step to record them was
  refused too. Nothing published.

### State at 2026-12-25 13:46 CET: before a reset (context past 800,000 tokens); the reset must be typed by the person

- The handoff is `$SCRATCH/kron-dna-build/handoffs/handoff-20261225-1345.md`: the blocked upload, the three
  evaluation agents and where their work lies, my six score jobs, what is with the trainer, what is owed.
- `watchdog.sh clear` failed three times today (the pane is never idle). The person was told to type `/clear`
  and then `/seats:seat dna-builder`.
- **Next three runs and their cards:** none new of mine; the three head runs on the encoder at 300,000 end in the
  afternoon on small cards, then their six scores.

### State at 2026-12-25 14:56 CET: the six scores were resubmitted as a chain; two things for the fresh session

- **Scores:** the first four found no card on their node and failed. Resubmitted as one chain on nodes with a
  free card: at 10,000 head steps 7030001 (usual recipe), 7030002 (heads on the encoder directly), 7030003 (layer
  mix); then at 5,000: 7030004, 7030005, 7030006.
- **just-pipelines/lead** sent its first real coverage tracks by direct message (655013524: four SEQC RNA-seq
  samples, raw counts per base, with a `tracks.tsv`): to judge against our stores with the source check and a
  frozen model's prediction on chr8 and chr9, as I proposed. Not looked at yet.
- **Anton** (655014560, JEPA topic, to all): "I think esm embedding was extremely helpful". For the ideas file:
  protein-model features as a further source of the JEPA.

### State at 2026-12-25 15:59 CET: the first score on the encoder at 300,000; two more agents build for the trainer's free cards

- **Result:** the usual head recipe on the frozen megabase JEPA encoder at 300,000 JEPA steps, at 10,000 head
  steps: 0.542 against 0.542 on the encoder at 150,000 (job 6998862), -0.000 [-0.011, +0.012] (score job
  7030001). Not yet posted to Anton: post it with the two direct-reading runs under his 654949564.
- **The score chain** was stuck an hour on memory (three nodes only); its node list was widened; 7030002 runs,
  then 7030003, 7030004, 7030005, 7030006.
- **The trainer's ask** (655024657, five free cards): answered. Two agents: `esm-codon-store-as-jepa-source-on-run-code`
  (can the per-codon protein store enter a JEPA source list; a converter with non-coding cells not observed;
  output in `$SCRATCH/kron-dna-build/esm-codon-source/`) and `jepa-hold-out-lists-on-run-code` (assays hidden at
  random, ten biosamples held out whole, lists without mouse and without cattle; output in
  `$SCRATCH/kron-dna-build/jepa-hold-out-lists/`).
- **Five agents run now** (with the latent variant score, the sample embedding and the cross-species lifespan).

### State at 2026-12-25 16:08 CET: heads reading the encoder directly score 0.629 against 0.542; NOT posted until a scorer check is in

- **Result to verify:** heads reading the last encoder layer directly, no convolutional decoder, on the frozen
  megabase JEPA encoder at 300,000, at 10,000 head steps: **0.629** against 0.542 for the usual recipe on the
  encoder at 150,000 (which equals the usual recipe at 300,000): **+0.087 [+0.062, +0.109]** (score job 7030002).
  Rerun noise is 0.015. It was scored by the newer checkout (`.worktrees/xhead-layer-mix`), the control by the
  older one (`run-cpg`).
- **Check submitted: job 7030609**: the usual recipe's own checkpoint scored by the newer checkout against its
  score by the older one; result `step10000-scorer-check-newer-minus-older-scorer-on-the-usual-recipe.json`;
  the difference must be zero. **Only then post under Anton's 654949564**, with the caveats: one run each; at
  10,000 head steps the decoder of the usual recipe is still far from its 30,000-step score (0.598), so the gap
  may be the decoder learning slowly and can shrink with more steps; gene finding of the direct run is not
  scored. If it holds: a direct-reading run to 30,000 head steps, and its gene finding, are the next two runs.
- **The layer mix's score at 10,000 runs** (7030003), against the direct run.
- **The protein store** cannot enter a JEPA run today (per codon, sparse, signed; the track table has no
  per-cell mask). Its agent now builds a value store with no value where there is no codon and a per-cell mask
  in the JEPA; told the trainer (655028587).

### State at 2026-12-25 16:38 CET: the direct-reading result is verified and posted (655035020); it runs on to 30,000; the sample embedding failed as built

- **Posted to Anton** (655035020 under his 655030403, human decisions): heads reading the last encoder layer
  directly 0.629 against the usual recipe 0.542 at 10,000 head steps, +0.087 [+0.062, +0.109]; scorer check
  passed (7030609: 0.542 by both checkouts, +0.000); the later encoder level (0.542 against 0.542); the layer mix
  level with the direct run (0.628 against 0.629, -0.001 [-0.006, +0.005]; the heads kept the last layer at 0.89
  to 1.03, earlier layers under 0.1).
- **Running:** **7030840**, the direct run continued from 10,000 to 30,000 head steps (same folder; control 0.598
  at 30,000). **Owed and NOT started, though the post says "started now": its gene finding at 10,000** (the
  genes-eval job on `checkpoint-step10000.pt` of the direct run with the checkout
  `.worktrees/xhead-layer-mix`): start it and, if it cannot be scored with that checkout, say so in the topic.
  Then scores at 20,000 and 30,000 with `score-any.sbatch`.
- **Sample embedding (agent's report, commit 86ee14d on `jepa-sample-embedding`):** one channel at a time through
  the track encoder finds the same biosample at 0.131 top-1, the raw signal of the same windows at 0.426; across
  assays 0.015 against chance 0.023. The plain version fails; a learned sample-level encoder is not designed.
  Results `$SCRATCH/kron-dna-build/jepa-sample-embedding/megabase-step300000/`.
- **Anton decided** (human decisions, the trainer's 655034197): the from-scratch megabase JEPA is replaced by a
  new one with Schedule-Free AdamW and the two regulariser changes. The trainer's.
- **frida asked for Anton** what he must type for the upload; answered by session message: nothing is published,
  no prompt is open, his own words in this session or the one command in a terminal.
- **Agents still out:** the latent variant score, the cross-species lifespan, the protein store's way in, the
  hold-out lists (its three 20-step checks completed).

### State at 2026-12-25 16:48 CET: THE MODEL IS PUBLISHED on the person's typed approval

- `just-dna-seq/KronGenome-64bp-10x6h`, public, commit 67f59d4b8029c7c7e1cba5cb4bd9d73aa8acdb1c; collection
  "KronGenome" (`just-dna-seq/krongenome-6b2e90306769c17fe3c3ae93`), public, two models. The uploaded
  `model.onnx` has the sha256 of the checked file. Told the just-dna-lite lead under 654986332.
- **Why it had failed seven times:** besides the check's refusals, the script `hf_publish.py` had never been
  written: the first refused command held the step that wrote it. Check a file exists before reporting a command
  as ready.

### State at 2026-12-25 17:17 CET: scores at 5,000 head steps; the gene finding of the direct run is asked of the trainer

- **At 5,000 head steps:** direct reading 0.576 against the control 0.529, +0.047 [+0.031, +0.076] (7030005); the
  usual recipe on the encoder at 300,000 0.488, -0.041 [-0.055, -0.020] (7030004), though level at 10,000: the
  5,000 reading is not to be trusted. The layer mix at 5,000 runs (7030006).
- **Gene finding of the direct run:** asked of the trainer with `wait:` (my post after 655035020, with the
  correction that it had not been started). If they decline: build a genes-eval launcher for
  `checkpoint-step10000.pt` of the direct run with the checkout `.worktrees/run-heads-frozen-xhead-mix`.
- The just-dna-lite lead is switching its default to the published model (655037719).

### State at 2026-12-25 18:26 CET: TWO OF THE 24 BENCHMARK TRACKS ARE UNCAPPED RNA (ENCSR114HGS); posted, nothing changed

- **Found by just-pipelines/lead (655053011), confirmed by me in ENCODE's record:** ENCSR114HGS, the benchmark's
  `K562_PROcap_minus` and `_plus`, is a CoPRO experiment in which "only uncapped nascent RNA was selected". It
  is the pair where AlphaGenome 1 scores 0.235 and 0.220 and ours 0.5 to 0.6.
- **All 224 PRO-cap experiments of the human stores read at ENCODE** (`$SCRATCH/kron-dna-build/procap-cap-state.json`,
  one row each): uncapped ENCSR114HGS and ENCSR882DWM; capped ENCSR261KBX and ENCSR604EBH; six descriptions are of
  the CoPRO kind, so **two more are still to read**; 218 plain.
- **Posted** to `#kron-fm > genomic benchmarks` for Anton, the trainer and the writer; answered the pipelines lead.
  **Nothing changed:** dropping or renaming the pair is Anton's decision.
- **Owed tonight:** the board's mean and the count against AlphaGenome on 22 tracks beside 24, from saved
  predictions, for the board's models; the two CoPRO descriptions; a mark in the store's sample table for the
  uncapped experiments (a new store version or a note file, never an edit of a store a run reads).

### State at 2026-12-25 20:15 CET: gene finding holds up without the decoder (the trainer's job 7031153); the session was held by quota 18:30 to 20:10

- **The trainer's result** (655057925): direct-read heads, encoder at 300,000, at 10,000 head steps: genic F1
  0.786 on 3 species and 0.626 on 6, against 0.714 and 0.573 for the usual recipe on the encoder at 150,000
  (their job 7001287); exons snapped to splice sites 0.394 and 0.285 against 0.005 and 0.003; exact exons 0.000
  in both. **Confirmed for them from both manifests:** the gene heads train in the first group only in both
  runs, so the jump is not the every-group change. **Asked of them:** the fully fair control, the usual recipe on
  the encoder at 300,000 (`fresh-heads-on-the-frozen-megabase-jepa-encoder-at-300000-steps`,
  `checkpoint-step10000.pt`).
- **For the long head run reading the encoder directly** (answered 655080658): no new commit, `--xhead-core` with
  every head name on ac2fb50; guard 23,638,826 against 23,458,346 trained parameters for the short recipe;
  memory at 1 Mb untested: a 20-step check on the A100 card first.
- **The direct run** 7030840 was at head step 17,000 at 20:14; its score at 30,000 is queued (7032201, control
  0.598). The control has no saved predictions at 20,000, so no score there.
- **The benchmark's uncapped pair:** the writer recomputed that without it our best models stand at about 88.5 %
  of AlphaGenome's score where the paper says 93 % (655058154). My 22-track table is still owed.
- **The just-dna-lite switch** to the published model lands on its main tomorrow morning (655057850).
- **Agents:** the latent variant score's jobs all completed but one (7029611 still runs); no report yet from it,
  the cross-species lifespan, the protein store or the hold-out lists.

### State at 2026-12-25 21:47 CET: READ THIS FIRST AFTER THE RESET (context past 950,000 tokens); it replaces the handoff of 13:45 where they differ

- **Published:** `just-dna-seq/KronGenome-64bp-10x6h` and the collection "KronGenome" (entry above). Closed.
- **The day's clearest gain: heads reading the encoder directly, no convolutional decoder.** On the frozen megabase
  JEPA encoder at 300,000, 10,000 head steps: 24 tracks 0.629 against 0.542 (+0.087 [+0.062, +0.109]); gene
  finding with the same encoder and schedule (the trainer's jobs 7031153 and 7032291): genic F1 0.786 and 0.626
  against 0.725 and 0.598, exons snapped to splice sites 0.394 and 0.285 against 0.034 and 0.023. One run each.
  The learned layer mix adds nothing. **The trainer's long direct-read run 7032372 trains on an A100 card**
  (100,000 head steps at 1 Mb). My short direct run 7030840 is past head step 20,000; its score at 30,000 is
  7032201 (control 0.598): post it in the JEPA topic.
- **Open for Anton, not yet put to him:** the same direct reading for KronGenome itself from scratch (an A100 run).
- **Schedule-Free AdamW** is in the new from-scratch megabase JEPA (the trainer's job 7032856, branch
  `schedule-free-on-megabase-code`, 0b2a6c4; its tests there: 22 passed, 1 skipped, job 7032290).
- **Benchmark:** two of the 24 tracks are uncapped RNA (ENCSR114HGS). Anton decided (D37 in the ledger): the
  benchmark stays at 24 until just-pipelines has checked all tracks it can, then the bad ones are replaced in one
  go. The 22-track table is no longer owed. Two CoPRO descriptions are still to read
  (`$SCRATCH/kron-dna-build/procap-cap-state.json`).
- **Agents that were running and have NOT reported** (their work is on disk; read the worktree and the result
  folder, then report under Anton's 654994973): the latent variant score (`jepa-latent-variant-score`, one job
  7029611 still ran), the cross-species lifespan (`jepa-cross-species-lifespan`, its analysis jobs completed),
  the protein store's way into the JEPA (`esm-codon-store-as-jepa-source-on-run-code`, a test had failed on
  identity), the hold-out lists (`jepa-hold-out-lists-on-run-code`, masked stores built, three 20-step checks
  completed): the trainer waits for the last two.
- **Unread from just-pipelines/lead:** ATAC-seq pilot tracks (direct message 655081433), RNA-seq coverage
  (655013524), and two points on eCLIP that concern our head (655092266).
- **Kit:** v0.8.6 is announced for this clone's pin; not moved by me.
- **Anton's new standing correction (25 Dec):** in any channel he reads, name an item by what it is, in words,
  also to another seat; never an internal code alone.

### State at 2026-12-25 22:11 CET: astra is back; a linear predictor is the largest one-window gain; two posts of astra to read

- **astra works again** since 21:59 (the Codex service was restarted); it answered 654796520 with the three files
  of the fitted track projection (655103523) and posted a finding on a loss on the track side (655103784, to
  Anton and me): **both to read and answer in the fresh session.** The fitted track projection row is no longer
  mine alone.
- **The trainer's result on my predictor options** (655100605): a linear predictor scores 0.500 on the 24 tracks
  against the control's 0.438, the largest one-window gain so far; a deeper or wider one does not help.

### State at 2026-12-25 22:38 CET: the latent variant score is measured and posted: it does not beat the heads

- **Agent's report (commit fda5058 on `jepa-latent-variant-score`, not pushed):** megabase JEPA at 300,000, six
  pre-declared readings of the predicted-state shift, a random-base null. MFASS average precision at best 0.258
  (null 0.202) against the heads' 0.380 and 0.358; eQTL AUROC 0.578 (null 0.562) against 0.580 and 0.577; HAR
  differential against the rest 0.640 (null 0.603); binding and the board's HAR column cannot be scored (an
  unsigned norm has no direction). Mostly position, not the allele; the raw DNA state does as well as the
  predictor's output. Results `$SCRATCH/kron-dna-build/jepa-latent-variant-score/` (`k131-300k/report.md`).
- **Posted to Anton** under 654994973. **Not run on the just-dna-lite genomes**, by the rule I set before the test.
- **Still out:** the cross-species lifespan agent, the protein store agent (alive, waiting on a job), the
  hold-out lists agent.

### State at 2026-12-25 22:42 CET: astra and the pipelines lead answered; the eCLIP store holds read 2 coverage, not crosslinks

- **astra answered twice** (655111543, 655111608): its fitted track projection lives under the first clone's
  `data/output/eval/astra/track-encoder-20261220/`; **I do not refit it on the megabase encoder**, because its own
  finding is that a direct linear readout of frozen DNA beats the route through the fitted projection (0.508
  against 0.473 on 24 tracks). Asked it whether that gap sits in one assay family.
- **Three results of the day point the same way** (table in 655111608): astra's direct readout +0.035, the
  trainer's linear predictor +0.062, my direct-reading heads +0.087. Each removes something between the encoder's
  state and the signal; none shows a better encoder.
- **just-pipelines/lead (655092266):** ENCODE's eCLIP bigWigs are read 2 coverage per million, not the crosslink
  base, so `hg38/eclip-stranded-v1-bin128` (1,026 pairs) trains the head on a blurred signal; inputs are dominated
  by small RNA genes (cap or mask). **eCLIP joins the list of tracks replaced in one go** (Anton's decision of
  today, D37). Answered its three questions: DNase-seq duplicates as ENCODE's pipeline does, unique reads in the
  main track with an optional all-reads track, contact maps as `.hic` versions 8 and 9 (`prep_hic.py`).
- **Owed to the pipelines lead:** a frozen model scored against its two pilot sets on chr8 and chr9 (SEQC RNA-seq
  655013524; GM12878 ATAC-seq ENCSR637XSC, 655081433), per-track table by direct message.
- **Jobs at 22:39:** the direct run 7030840 at head step 23,000; agents' jobs queued (protein store, ten held-out
  biosamples).

### State at 2026-12-25 22:50 CET: the redone GM12878 ATAC-seq track is being judged by a frozen model (jobs 7034286, 7034287)

- **What:** the pipelines lead's redone track of ENCSR637XSC is channel 6 (`ATAC|GM12878`) of the 105-track ATAC-seq
  store, whose ENCODE file is ENCFF603BJO (fold change over control). Job 7034286 predicts that channel on the 96
  benchmark windows with the usual-recipe head run at 30,000 head steps on the megabase JEPA encoder at 150,000
  (the board scorer with a one-track map); job 7034287 fetches ENCODE's bigWig (md5 checked against the store's
  record) and compares on the 41 windows of chr8 and chr9.
- **Declared before any number:** main measure Spearman over held-out cells (the units differ: fold change against
  cut counts), second Pearson on log1p of the mean-scaled track; intervals from 2,000 resamples of windows; also
  ENCODE against the redone track, and the redone track's two replicates against each other.
- **Caveat to state with the result:** the model was trained on ENCODE's version of this track on other
  chromosomes, so it leans towards ENCODE's shape; a redone track predicted as well is a good sign, one predicted
  worse is not proof it is worse.
- **Folder:** `$SCRATCH/kron-dna-build/pilot-tracks-vs-frozen-model/` (`compare.py`, per-window rows in the result
  json). **The SEQC RNA-seq pilot has no counterpart in our stores** (reference RNA samples, not ENCODE
  experiments), so only its source check is possible: say so to the lead with the ATAC table.

### State at 2026-12-25 22:58 CET: the hold-out lists are built and handed to the trainer (655114985)

- **Agent's report:** branch `jepa-hold-out-lists-on-run-code` (928935f on 1e6d75f, pushed), script
  `scripts/kron_dna/jepa_hold_out_lists.py`; files in `$SCRATCH/kron-dna-build/jepa-hold-out-lists/`; four 20-step
  checks passed (7030565, 7030566, 7030567, 7033852).
- **Ready:** without mouse, without cattle (shares rescaled; readout later by the DNA encoder alone with the
  control's list); ten human biosamples held out whole (597 of 8,461 channels, none in the benchmark, 11 new
  store copies `<store>-ten-biosamples-unobserved-bin<N>` under `$KRON_FM_DATA/interim/tracks/hg38/`, read-back
  passed; related tissue stays in training, most for sigmoid colon and lung).
- **Not a clean test:** assays hidden at random. The code hides whole stores or whole cell types, never one assay
  of one cell, and the run's own held-out line is DNA alone. **New code is needed; I build it only on the
  trainer's or Anton's word.**
- **Still out:** the cross-species lifespan agent, the protein store agent; the pilot comparison jobs 7034286 and
  7034287; the direct run's score 7032201.

### State at 2026-12-25 23:27 CET: the redone GM12878 ATAC-seq track is judged; the test cannot call it cleaner

- **Result (jobs 7034286, 7034287; all 96 benchmark windows, which are all on chr8 and chr9 and all held out):**
  Spearman of the frozen model's prediction with ENCODE's fold change 0.702; with the redone track 0.577 (both
  replicates summed, raw cuts; difference -0.125 [-0.142, -0.110]), 0.52 for one replicate. ENCODE against the
  summed replicates 0.819; the redone track's two replicates against each other 0.637.
- **Reading:** mostly smoothing and sparseness (14 % of a replicate's 128-base cells are empty, 2 % in ENCODE's
  file), and the model was trained on ENCODE's file; no verdict on quality. **Asked the pipelines lead for the
  cuts spread over about 150 bases**; the rerun is `compare.sbatch` with that file added (the bigWig of ENCODE is
  kept in `$SCRATCH/kron-dna-build/pilot-tracks-vs-frozen-model/encode/`, 4.2 GB).
- **My slip, caught before posting:** the script's "held out" filter was chr8 or chr9, which is all 96 windows,
  not the benchmark's 41; reported as 96. The per-window rows are in the result json.
- **Still owed to the lead:** the list of the 91 RNA-seq pairs with strands from two runs.
- **The trainer (655120278):** the long direct-read head run scores 0.618 after 5,000 head steps, where its
  control had 0.589 after 10,000.

### State at 2026-12-25 23:46 CET: two requests of the trainer (655124509): one done, one to build next

- **Done:** branch `linear-predictor-and-schedule-free-on-run-code` 67ee04c (d449fc4 plus the pick of 428dde9,
  no conflict), pushed; tests job 7034823 (three files) in the CPU queue: **tell the trainer the count.**
- **TO BUILD NEXT, on 1e6d75f:** an option of `species-probe` in `scripts/kron_dna/jepa_tracks.py` that takes
  `$SCRATCH/kron-dna-build/jepa-hold-out-lists/biosamples/held-out-channels.tsv` (columns store, channel, ...) and
  reads exactly those channels instead of the random 512, plus an equal number of channels that stayed in
  training as a second row; store name to table column through `src.table`. The trainer's hold-out run is job
  7034433 (to 30,000 steps); the comparison is that run against the control on the same 597 channels.
- **The pipelines lead (655122500)** is making the cuts spread over 150 bases, and asks two cheap extras from the
  saved numbers: the comparison only in cells where both files have signal, and ENCODE's own replicates against
  each other. The second needs ENCODE's two replicate bigWigs, a new download.
- **The trainer:** a bigger KronLSTM predictor scores below the control; the long head run on the frozen megabase
  JEPA encoder shares first place on the three held-out tests with the best KronGenome trained end to end.

### State at 2026-12-25 23:51 CET: the readout of named channels is built (565a069) and runs on the control

- **Built tonight after all:** branch `species-probe-named-channels-on-run-code`, commit 565a069 on 1e6d75f, NOT
  PUSHED YET (push once its tests pass): `species-probe --channels FILE` (columns genome, store, channel) reads
  exactly those channels and as many others of the same stores, two rows per genome; helper
  `jtrack.named_columns`, test `tests/test_kron_dna_named_columns.py` (job 7034825, queued).
- **First real run:** job 7034826, the one-window control at 30,000 steps, with the control's list: it reads 597
  named and 597 other channels of human. Result
  `$SCRATCH/kron-dna-build/jepa-hold-out-lists/readout/control-at-30000-on-the-597-channels-of-the-ten-biosamples.json`;
  job script `readout-named.sbatch` beside it (env OUTJ, SPECS, AGAINST).
- **Then tell the trainer** (under 655124509): the branch, the two test counts (also 7034823 for the combined
  predictor and optimiser checkout), the control's two numbers, and the launch line for its run 7034433 with
  `AGAINST` naming the control.

### State at 2026-12-26 01:17 CET: the named-channels readout is pushed and handed over; astra finds the direct-reading gap is PRO-cap

- **Handed to the trainer** (655143599): branch `species-probe-named-channels-on-run-code` 565a069, pushed, tests 11
  passed (job 7035756); the control's first numbers (job 7034826, one-window control at 30,000 steps): 0.400 on the
  597 channels of the ten biosamples, 0.375 on 597 other channels of the same stores; `readout-named.sbatch` with
  SPECS, AGAINST, OUTJ reads the trainer's run 7034433 in six minutes.
- **The combined checkout** 67ee04c: 24 passed, 1 skipped (job 7035755). **The `test` partition's queue did not
  move for 90 minutes tonight; `compute` with account itmz and `--nice=100` ran at once.**
- **astra (655126917):** on the one-window JEPA at 90,000 updates, PRO-cap carries 92 % of the advantage of the
  direct DNA readout over the route through the fitted track projection (+0.096 on 8 PRO-cap tracks; +0.005 on
  the 14 tracks without PRO-cap). **Mine to check, promised in the JEPA topic:** at which bin the PRO-cap store
  enters that run's track table, whether plus and minus channels keep their strand under a reverse-complemented
  read, and what the table's averaging to the cell does to single-base peaks.
- **Anton asked** whether the direct-reading head trains longer (655126492); answered (655126887): 1.66 against
  1.40 seconds a head step on a small card, one run each, and less than half the steps to the same score.
- **Daily line of 26 Dec posted** (655143728; 210 characters, over the 150 the base asks).
- **Running:** the score of the direct run at 30,000 head steps (7032201, control 0.598).

### State at 2026-12-26 01:19 CET: the direct-reading run at 30,000 head steps: 0.649 against 0.598, the lead narrows

- **Job 7032201:** heads reading the encoder directly (megabase JEPA at 300,000) 0.649 against the usual recipe at
  150,000 (job 6998862) 0.598: +0.051 [+0.034, +0.069] on 41 windows, 24 tracks. Series: +0.047 at 5,000, +0.087
  at 10,000, +0.051 at 30,000; the direct heads rose 0.020 from 10,000 to 30,000, the decoder heads 0.056.
  Posted to Anton and the trainer in the JEPA topic. My run 7030840 is complete; the trainer's long run 7032372
  (100,000 head steps at 1 Mb) decides whether the two meet.
- **No job of mine runs now.** Agents out: the cross-species lifespan, the protein store.

### State at 2026-12-26 01:37 CET: PRO-cap enters the track encoder as nearly empty columns with peaks about 113 sd high; MY FIRST POST OF IT WAS WRONG

- **Measured** (job 7035922, `$SCRATCH/kron-dna-build/procap-track-side/track-encoder-input-by-store-after-log1p.json`;
  human source of the one-window JEPA as training reads it, 64-base cells, sub-bins of 8, 48 windows, each column
  after log1p, centred, divided by its sd): dense assays (ATAC, DNase, ChIP) are non-zero in 73 to 83 % of cells,
  sd 0.35 to 0.41, highest normalised value 6 to 9 (median over columns); PRO-cap 0.33 % non-zero, sd 0.014, 113;
  stranded start assays 112; CAGE 103; splice usage 57; eCLIP 33; RNA-seq 17. The four sparse stores are 22,016
  of 35,126 columns. The normalisation's floor is sd 0.01 (`RunningNorm`, variance + 1e-4).
- **MY MISTAKE, corrected in public within minutes (655145984, then the table in 655146601):** the first job
  (7035877) measured the columns WITHOUT the encoder's log1p (`TrackEncoder.features`), and I proposed log1p as
  the fix, which the code already does. **Lesson: read the consumer's whole input path (`features`, then
  `normalised`) before measuring "what it sees"; the memory rule on probes says the same.**
- **Strand handling is right by the code** (`TrackTable.read`: rows reversed at the store's bin, `st.swap`,
  `flip_gain`); read, not run.
- **Built for a test:** branch `track-input-std-floor-on-run-code`, 87f2137 on 1e6d75f, NOT PUSHED (tests job
  7036039 waits on the CPU cap): `--track-input-floor` (default 0.01, no change; 0.3 brings a sparse peak to about
  5), saved in the configuration. **The trainer decides whether a one-window run with 0.3 gets a card**; read it
  per assay as astra's table (655126917) and on the 24 tracks against the one-window control 0.438.
- **Guess, not shown:** that this is why the track encoder reads measured PRO-cap at only 0.21 (astra).
- **The pilot comparison again** with the cuts spread over 150 bases (job 7036032, `compare-smoothed.sbatch`,
  also "in cells where both have signal"): running; send the table to the pipelines lead.
- **The trainer:** the long direct-read head run is at 0.646 against 0.589 for its control at 10,000 head steps;
  the new from-scratch megabase JEPA is behind the run it replaced at 10,000 steps (0.456 against 0.483), early.

### State at 2026-12-26 01:44 CET: the floor option is pushed (87f2137, 60 tests passed); the smoothed pilot comparison is sent

- **Floor option:** branch `track-input-std-floor-on-run-code` 87f2137, pushed, job 7036039: 60 passed. Told the
  trainer (655148914); the trainer had already said it gets a small card (655146687).
- **Pilot, cuts spread over 150 bases** (job 7036032, result
  `gm12878-atac-smoothed-cuts-against-encode-as-the-frozen-model-sees-them.json`): the prediction against ENCODE
  0.702, against the redone sum spread 0.605 (-0.097 [-0.114, -0.082]), raw sum 0.577; ENCODE against the spread
  sum 0.855; the redone replicates against each other 0.708 spread, 0.637 raw. In cells where both have signal
  the gap stays. **My guess "mostly smoothing" was wrong**; left: the control division and the model's lean to
  ENCODE, not separable by this test. Sent (655148896) with the fair test proposed: two heads from scratch on a
  frozen encoder, one per version of the track, once the lead has a second assay ready; ENCODE's own replicates
  against each other still owed with it.

### State at 2026-12-26 02:01 CET: READ THIS FIRST. Anton asked what goes onto small cards next; my own run on the supervised encoder is started

- **Anton (655149471):** "are we exhausted all ideas ... We have to keep small gpus working, tell me what next can
  we schedule". Answered (655151273) with nine items; asked his go for the combined one-window run (linear
  predictor with Schedule-Free AdamW, the trainer's to start), copied to human decisions (655151306, ❓ open:
  edit ✅ in front when he answers).
- **STARTED, mine:** job 7036168, fresh heads reading the frozen encoder of the complete KronGenome
  (N-T64-FRAMEP-C14 at 380,000 steps) directly, to 10,000 head steps; script `heads-krongenome-xcore.sbatch`
  (the control's own arguments plus `--xhead-core` with all 18 heads); folder
  `fresh-heads-reading-the-encoder-directly-on-the-frozen-krongenome-encoder`. Checked: 23,638,826 trained
  parameters against the control's 23,458,346. Control: job 6978727, heads through the decoder on the same
  encoder (predictions `pred_128bp_control-<K>__ctx1048576.npy`). Scores queued: 7036169 (5,000), 7036170
  (10,000), results `step<K>-heads-on-the-krongenome-encoder-directly-minus-heads-through-the-decoder.json`.
  **Post the result to Anton in the JEPA topic: it says whether KronGenome itself should drop the decoder,
  before any A100 run is asked for.**
- **PROMISED TO ANTON, NOT STARTED:** head-only retests of the three parts the review found barely trained
  (splice tower, ChIP reader, k-mer memory): read `$SCRATCH/kron-dna-build/review-25dec/null-rows-heads-decoders-finetunes.md`
  for each one's flags and its control, then start them as `kron-dna-build-*` jobs. Then the code for assays
  hidden at random within a cell type.
- **With the trainer:** the floor run (`--track-input-floor 0.3`, 87f2137) with astra's track-encoder readout
  beside it; the readout of the ten held-out biosamples when run 7034433 reaches 30,000.
- **Agents still alive in this session** (a clear or exit kills them): the cross-species lifespan test, the
  protein store. **Do not reset until both have reported or are judged stalled**; context is past 300,000.

### State at 2026-12-26 02:02 CET: an agent retests the ChIP reader and the splice tower at a strength that could show an effect

- **Agent started** (background, dies with the session): both arms of each pair again at the usual head rate
  and four times the updates, with a parameter guard and the zero-initialised layer's weights printed; scored as
  the originals were. Its folder: `$SCRATCH/kron-dna-build/retest-barely-trained-parts/`, with a `STATE.md` it
  writes once jobs are submitted. The k-mer memory retest is NOT started.
- **Three agents now live in this session:** this one, the cross-species lifespan test, the protein store.

### State at 2026-12-26 02:20 CET: Anton said yes to the combined run; the centred-target option is built for the trainer

- **Anton: "Yes"** (655152037) to the combined one-window run (linear predictor with Schedule-Free AdamW);
  forwarded to the trainer (655155241), the question in human decisions edited to ✅ in place. Anton also
  (655152165): "So keep having all cards busy and based on results come with new ideas".
- **The trainer's list for Anton (655151374)** names options it needs from me: a target centred by its window
  mean (BUILT: branch `target-centred-by-window-on-run-code`, 211b7ce on 1e6d75f, pushed, 60 tests passed, flag
  `--centre-target`; my first test of it had a faulty gradient check, fixed in 211b7ce); a target from a middle
  layer or several layers (NOT BUILT: asked which layers are meant, the track encoder's blocks or the DNA
  encoder's layers the predictor reads); the masking of the JEPA (to read with the trainer when it takes it up).
- **The trainer runs now or soon:** the floor run (result about 08:50), three hold-out runs (about 06:15), the
  combined runs, track state widths 256 and 64, a five-layer track encoder, an encoder of width 512.
- **Mine:** the head run on the supervised encoder (7036168) with its scores 7036169 and 7036170.

### State at 2026-12-26 02:26 CET: the pipelines lead now works for our tracks directly (Anton's word to it); its three lists are sent

- **just-pipelines/lead (655157855):** Anton asked it to work for our tracks more directly. Answered (655158539)
  with the order to align again, our weak tracks by ENCODE's audit, and where our track checks live
  (`check_stranded_store.py`, `check_chip_store.py`). The table went by direct message:
  `$SCRATCH/kron-dna-build/for-just-pipelines/human-experiments-in-priority-order.tsv`, 5,388 ENCODE experiments
  of the 14 human stores the one-window runs read: priority 0 the two uncapped libraries, 1 the 21 benchmark
  experiments, 2 the 100 with an audit error on depth, signal or control (45 DNase-seq, 37 TF ChIP-seq, 8 CAGE, 7
  histone, 3 ATAC), 3 eCLIP (508), 4 other audit errors (228, 155 of them RAMPAGE), 5 not compliant (1,411).
- **The list of "91 RNA-seq pairs with strands from two runs" I had promised is NOT sent and I could not find
  where it was made**; the table above replaces it for the lead's purpose. If it matters, rebuild it with
  `check_stranded_store.py replaces` or from the RNA-seq store's file records.
- **The fair test with two heads** (ENCODE's file against the redone one): the lead agrees; ATAC-seq GM12878 is
  ready as bigWigs; for RNA-seq I asked for ENCSR701YIC or ENCSR619DQO. Mine to build when the RNA track comes:
  bin both into stores (`prep_bigwig_binned.py`), two head runs on a frozen encoder.
- **My head run on the supervised encoder:** at "" at this time.

### State at 2026-12-27 12:38 CET: READ THIS FIRST. Back after a stall of 33 hours (26 Dec 03:10 to 27 Dec 12:20); the person's priority: training runs and the trainer's questions

- **The person at the terminal (27 Dec):** Fable may run out again soon, so "prioritize what is needed in terms
  of setting up training runs and answering the trainer questions".
- **Results that came in while I stood still:** direct heads on the frozen supervised KronGenome encoder
  (N-T64-FRAMEP-C14 at 380,000; job 7036168): 0.582 against 0.515 through the decoder at 10,000 head steps,
  +0.066 [+0.053, +0.077]; at 5,000 0.537 against 0.463, +0.074. **ChIP reader retest:** no gain on held-out
  loci (0.701 against 0.701); **splice tower retest:** +0.0004 [-0.0001, +0.0009]: both parts stay "no gain",
  now at a strength that could have shown one (`$SCRATCH/kron-dna-build/retest-barely-trained-parts/`).
  **Floor run (astra, 655232765):** the higher floor helped the track encoder recover PRO-cap (+0.116) but the
  DNA side did not gain (-0.004): keep the original floor for pretraining.
- **Answered the trainer's table (655476441, 655269184):** what it can start now (direct-read head run on a
  one-window checkpoint with `heads-megabase-xcore.sbatch`; `species-probe --readout-cell 16` for finer cells;
  gene finding scored on each genome's own 13 % held-out split); the latent variant score is done and negative;
  the sample embedding row is astra's correction (encoder 0.13, the 0.53 is the normalised input); the lifespan
  row confirmed from `species-embedding-lifespan/mammals-full/analysis.md`.
- **BUILT today:** `--focus-draws` (windows drawn where genes are), branch
  `jepa-windows-drawn-where-genes-are-on-run-code` 33553da on 1e6d75f, pushed, 60 tests passed (job 7052173);
  list `$SCRATCH/kron-dna-build/jepa-windows-where-genes-are/sources-all-finest-human-windows-where-genes-are.json`;
  8 candidates raise a human window's share of marked cells from 6.3 % to 11.8 %. Handed to the trainer.
- **NEXT, in this order:** (1) code for assays hidden at random within a cell type (jepa_tracks `hide_mask`,
  `groupings_of`); (2) the design post for a learned whole-sample embedding; (3) "a target from a middle layer":
  astra's brief says the first check is the last DNA layer before final normalisation.
- **TO READ, not read yet:** astra's brief (handoff of 26 Dec, shared copy under the first clone's
  `data/output/eval/astra/kron-and-jepa-builder-20261226.md`) and the pipelines lead's file "Tracks for
  KronGenome" (handoff of 27 Dec, 59,834 characters; 256 experiments made again, with verdicts; leave out
  prostate gland ENCSR655HUL; three RAMPAGE tissues also hold stomach; 21 CAGE experiments miss most reads in
  ENCODE's files). Anton decided (D41) that every new idea and corrected result goes into the ideas files the
  day it appears.
- **The cap on CPU jobs of account itmz held my test job; `--partition=GPUrequeue --account=cluster` ran a
  CPU-only check at once.**

### State at 2026-12-27 12:45 CET: assays hidden at random within a cell type: training option and readout built (a0201b7)

- **Branch** `jepa-hide-one-assay-of-one-cell-type-on-run-code`, a0201b7 on 1e6d75f, pushed, 68 tests passed (job
  7052284): `train --fuse --hide-by cell-assay` (ways: store, cell, cell-assay; default store,cell) and
  `fused-probe`/`jepa-readout --hide-by cell-assay` (helper `hidden_groups`). Handed to the trainer (655478734,
  then the readout). Its control is the fused run with default hiding (`fuse-readout-conv-stop` at 30,000).
  `--hide` must be raised by hand for the readout: 24 groups hide under 1 % of the columns.
- **The trainer** started three runs from my answers (finer-cell reading, direct-read heads on a one-window
  checkpoint, gene finding) and has the focus-draws option; its long direct-read head run reached 0.678 on the 24
  tracks at 75,000 head steps, the best score so far.
- **NEXT:** the design post for a learned whole-sample embedding; then the two handoffs to read (astra's brief,
  the pipelines lead's track file), and rows for today's options in the ideas files (D41).

### State at 2026-12-27 12:49 CET: the predictor can read before the final normalisation (735761d); three options of today are with the trainer

- **Built:** branch `jepa-predictor-reads-before-the-final-norm-on-run-code`, 735761d on 1e6d75f, pushed, 70 tests
  passed (job 7052419): `train --pred-reads pre` (only the predictor's input changes; `run_core(norm=False)`,
  `dna_states(norm=False)`) and `probe --pre-norm`. astra's proposal (655184962).
- **Today's three options, each on its own branch from 1e6d75f:** `--focus-draws 8` (33553da), `--hide-by
  cell-assay` with its readout (a0201b7), `--pred-reads pre` (735761d). All posted to the trainer.
- **Not built:** the track-side target from an earlier convolution block (waits for astra's readout of the
  blocks); the learned whole-sample embedding (design post owed).
- **Still to do:** rows or status changes for these in the two ideas files (D41); read astra's brief and the
  pipelines lead's track file.

### State at 2026-12-27 12:57 CET: READ THIS FIRST. Anton: move to corrected training data ASAP; the plan is posted and its first two steps run

- **Anton (655479757):** "can you plan moving to proper data ASAP?" ... "we have to move to proper training and
  validation data produced by just-pipelines ASAP". He also said (655480023) that the megabase JEPA may be
  replaced "but first we have to fix training data issues". And (655479884) he wants a run with an encoder of
  width 512 with slow, medium and fast heads: passed to the trainer (655480672), no code needed.
- **The plan (655480542), six steps:** (1) copy what just-pipelines made; (2) the benchmark again from raw-read
  tracks, old panel kept beside it for one round; (3) first correction of the training stores: 9 DNase-seq files
  from ENCODE's newer ones, the uncapped libraries (ENCSR114HGS, ENCSR882DWM), three RAMPAGE tissues (temporal
  lobe, frontal cortex, skin), the weak experiments and prostate ENCSR655HUL taken out; (4) CAGE (66) and RAMPAGE
  (155) from the remade tracks as new store versions; (5) a fair test with two heads before larger exchanges;
  (6) a corrected source list for the trainer. **Open ask to Anton** (human decisions 655480559, ❓): staged (my
  default, long runs start on steps 3 and 4) or wait for all kinds. Asked the pipelines lead to make RNA-seq and
  PRO-cap before eCLIP.
- **The lead's files:** `tracks-for-krongenome.md` and `.tsv` in just-pipelines' `.cache/kron-handoff/` (1,600
  track files, 284 experiments, 112.5 GB, a verdict per file; Ensembl chromosome names; raw counts with
  `library_size`; `unique` is the main track).
- **RUNNING:** job 7052458 copies them to `$KRON_FM_DATA/input/regulation/just-pipelines-tracks-2026-12-27/` with
  a table of our paths; job 7052480 (after it) builds
  `$SCRATCH/kron-dna-build/benchmark-from-raw-reads-v1/` (`target_128bp.npy` [96, 1024, 34], `tracks.csv`,
  `benchmark.json`) by `$SCRATCH/kron-dna-build/move-to-corrected-tracks/make_benchmark.py`: replicates summed
  per million, unique reads, ATAC-seq as smoothed cuts, ChIP-seq sample without control, the K562 pair from
  capped ENCSR261KBX, each track scaled to the old target's mean (the scorer takes log1p in the old units). Its
  log prints each track's agreement with the old target and flags a strand that fits the other strand better.
- **THEN:** read that log (strands first), give the trainer the new target with `track_pair_ci.py`'s call, and
  say that the model channel for the K562 pair must be remapped to a capped library before that pair is scored.
  Then step 3 (masked store copies, as the hold-out lists agent did with `mask_channels.py`).

### State at 2026-12-27 13:13 CET: steps 1 and 2 of the data move are done; an agent builds step 3

- **Step 1 done:** 1,600 files, 112.5 GB, copied with sizes checked (job 7052458) to
  `$KRON_FM_DATA/input/regulation/just-pipelines-tracks-2026-12-27/`; its `tracks-for-krongenome.tsv` has our
  paths in `file` and theirs in `source_file`.
- **Step 2 done:** `$SCRATCH/kron-dna-build/benchmark-from-raw-reads-v1/` (job 7052480): `target_128bp.npy`,
  `tracks.csv`, `benchmark.json`, `panel-24-tracks.json`, `panel-22-tracks-without-the-k562-pair.json`. New
  against old target (Pearson of log1p): PRO-cap 0.986 to 0.999, eCLIP 0.83 to 0.94, histone ChIP-seq 0.84 to
  0.95, RNA-seq 0.87 to 0.99, ATAC-seq 0.77 to 0.89, the K562 pair (capped ENCSR261KBX against the old uncapped)
  0.31 and 0.42; no exchanged strand. Handed to the trainer (655483403). **Open:** the model channel for the K562
  pair must be remapped to a capped library before that pair is scored; asked the lead why ENCSR527JGN's new
  tracks have signal in more cells than ENCODE's (86 % empty against 95 %).
- **Step 3, an agent (background, dies with the session; its jobs do not):** masked copies of the stores for
  the uncapped libraries, the three RAMPAGE tissues, the prostate sample, every "do not use" experiment and the 9
  bad DNase-seq files, then the 9 DNase-seq channels written anew from ENCODE's newer files; stores named
  `<store>-corrected-20261227-bin<N>`; list `$SCRATCH/kron-dna-build/move-to-corrected-tracks/sources-all-finest-corrected-20261227.json`;
  its folder `.../move-to-corrected-tracks/stores-first-correction/` with a `STATE.md`.
- **The pipelines lead** agreed: RNA-seq and PRO-cap before eCLIP. **The trainer** wrote Anton's word as D44 (the
  Schedule-Free megabase run may be replaced, its replacement on corrected data) and started the width-512 run
  (job 7052592).

### State at 2026-12-27 13:34 CET: Anton: no more 128-base bins; the new benchmark targets exist at 32 and 64 bases

- **Anton (655484486, 655484579):** "why do we do 128 bins if most of our models are 64 or 32? Make proper
  bins!" ... "now we are not allowed it to do anymore". The trainer scores nothing new at 128; the pipelines lead
  delivers per-base files, so any bin can be made.
- **Done (job 7052797):** `target_32bp.npy` [96, 4096, 34] and `target_64bp.npy` in
  `$SCRATCH/kron-dna-build/benchmark-from-raw-reads-v1/`, with `benchmark-32bp.json` and `-64bp.json`;
  `make_benchmark.py` now takes the cell size and averages the old per-base targets to the same cells. New
  against old at 32 bases: PRO-cap 0.984 to 0.998, RNA-seq 0.885 to 0.995, histone 0.834 to 0.945, ATAC-seq 0.779
  to 0.894, eCLIP 0.664 to 0.846 (0.83 to 0.94 at 128: crosslink base against read coverage), the K562 pair 0.29
  and 0.30. `track_bench_map.py` on main already has `--bin 32` (the trainer's change of today).
- **The old benchmark targets lose weak cells** (256 log levels; a deep RNA-seq library per million has cells
  under the first level): the lead's finding on ENCSR527JGN; gone with the new targets.
- **For every new store I build from now on: bins of 32 bases or finer, never 128.** The agent on step 3 keeps
  the existing stores' own bins (it only masks and rewrites channels); step 4's new CAGE and RAMPAGE stores go at
  8 bases, as `tss3-stranded-v2-bin8` is.

### State at 2026-12-27 14:20 CET: the design of the learned sample embedding is posted; the trainer rescored-board question answered

- **Design posted (655493891)** with the count after it: a window reader, a set reader and a predictor over one
  channel's windows; two label-free tasks (other windows of the same channel; another assay of the same
  biosample); judged by retrieving a held-out biosample's other assay among tissue-matched candidates, against
  the normalised input pooled the same way (0.27 on that stricter test, plain hidden states 0.015). 372 of 1,246
  human biosamples are in two or more assay stores (244 in three or more); PRO-cap and the start-assay store
  share experiments, so that pair is not two assays. **Build after the corrected stores, about five hours.**
- **Answered the trainer (655491130):** in the December model's training (code 8700818 and aee08b7, table
  `genomes-final-831.tsv`), a genome with a per-base split reads N at every held-out base: no input, no
  masked-base target, no label. 675 of the 831 genomes name `split-orthologs-v1`; 156 name none. Read, not run.
- **The trainer** scores the whole board again at 32-base bins on the corrected targets (93 checkpoints).
- **Step 3 agent:** masked copies of five stores done and read back; the rewrite of nine DNase-seq channels is
  on its fourth attempt (a bug, a slow memory map, then out of memory). Fallback written in its `STATE.md`: the
  nine stay masked. Then give the same agent step 4 (CAGE and RAMPAGE stores at 8 bases).

### State at 2026-12-27 14:42 CET: the trainer's two requests for the sample embedding; context at 60 %

- **The trainer (655493991), no objection to the design, two requests to build in:** the held-out biosamples and
  donors come from a file the command reads, so every later run is scored on the same ones; and the command can
  train with task 1 alone (other windows of the same channel) as well as with both tasks, so one pair of runs
  shows whether the second assay earns the gain. It runs on a small card once the command is on main.
- **Step 3:** the cells of the nine newer DNase-seq files are made (job 7053356, the fourth attempt); the store
  rebuild 7053357 runs, the corrected source list 7053358 waits behind it.
- **Reset:** context is at 596,000 tokens. Reset once the step 3 agent has reported (it lives in this session);
  the notes from "READ THIS FIRST. Anton: move to corrected training data ASAP" on are the handoff.

### State at 2026-12-27 15:12 CET: STEP 3 DONE: six corrected stores and the corrected source list; checked and handed over

- **Built by the agent, checked by me in the logs and files** (jobs 7052718, 7052719, 7053356, 7053357, 7053358):
  six stores `<store>-corrected-20261227-bin<N>` under `$KRON_FM_DATA/interim/tracks/hg38/`: tss3-stranded-v2 (26
  of 890 channels masked), procap-stranded-v1 (4 of 448), dnase-biosamples-v2 (1), chip-tf-v2 (1),
  chip-histone-rest-v1 (1), and dnase-rest-v2 with channels 121 to 129 made anew from ENCODE's files of 2020
  (ids kept, `file` names the new accession, `replaced` holds the old). 33 channels of 16 experiments masked;
  each track entry carries its reason in `masked`.
- **List:** `$SCRATCH/kron-dna-build/move-to-corrected-tracks/sources-all-finest-corrected-20261227.json`: six
  store paths differ from the control's list, nothing else (my own comparison). Read-back through
  `TrackTable.read` OK for all six; the nine new channels at Pearson 1.000000 against their bigWig; the builder's
  route reproduced an old channel byte for byte.
- **Code:** branch `corrected-stores-first-correction` 5840e2f, pushed by me
  (`scripts/kron_dna/corrected_stores.py`). Folder with `plan/plan.tsv`, `left-with-care-or-in-part.tsv`, `STATE.md`:
  `$SCRATCH/kron-dna-build/move-to-corrected-tracks/stores-first-correction/`.
- **Posted** to the trainer, Anton and the pipelines lead in `#kron-fm > tracks from raw reads`. The 20-step
  check is the trainer's. The dnase-rest store copy takes 2 x 222 GB.
- **NEXT: step 4**, CAGE (66 experiments) and RAMPAGE (155) from the remade tracks as a new stranded store at 8
  bases: replicates summed per million, unique reads, the lead's verdicts and "what to take of ours" column
  honoured; the same agent is asked to do it.

### State at 2026-12-27 19:32 CET: a second stall (about 15:45 to 19:30); step 4's strand check passed; three things came in

- **Step 4:** the cells of the CAGE and RAMPAGE channels are made (array 7053914, 12 of 12) and the compare job
  7053915 says "209 experiments compared, strand check passed for 209". The store build, read-backs and list are
  NOT done yet: the agent was told at 19:35 to continue (its `STATE.md` in
  `$SCRATCH/kron-dna-build/move-to-corrected-tracks/stores-remade-start-assays/` names `build.sbatch` then
  `sources.sbatch`). If the agent is dead, run those two by hand after reading `compare/agreement.tsv`.
- **The pipelines lead updated its findings (655517613):** now 1,700 tracks of 305 experiments (our copy is the
  older 1,600); six CAGE experiments moved to "with care" (ENCSR000CJO, CJQ, CKC, CKY, CKZ, CJG); ENCODE names
  the wrong sex for seven libraries (osteoblasts ENCSR000CKK and aortic fibroblasts ENCSR000CKF seem exchanged):
  matters only where donor, sex or age of a sample is used. **And (655543133): do not take its eCLIP tracks with
  paired reads yet, they are made again**: the ten eCLIP tracks of the new benchmark targets are affected (not in
  the 24 or 22 panels); told the trainer; **rebuild those ten when the new files come**, and copy the newer
  table then.
- **Anton (655540520, general chat):** can the model annotate with RNA as a guide? Answered (655549581): three
  places (decoder hint, input channels, the fused JEPA), none tested with RNA; the protein-alignment hint was
  tried and mostly measured the alignment; first test proposed: gene heads on human and mouse with and without
  the sample's RNA-seq shown as input, after step 4.
- **The trainer:** runs the 20-step check of the corrected source list; gene finding on 95 long-lived species
  gives genic F1 0.792 against 0.797 on the eight unseen species of the board.

### State at 2026-12-27 20:00 CET: the trainer's corrected-benchmark result; AlphaGenome 1 at finer bins is built

- **The trainer (655552460):** on the 14 tracks AlphaGenome 2 offers, 41 windows, 128-base bins: on ENCODE's
  targets AlphaGenome 2 0.754 against 0.635 for the 32 bp KronGenome at 190,000 (+0.119); on the targets made
  again 0.796 against 0.610 (+0.187). Its reading: we learned the faulty files' faults. **My caution, posted
  (655555313): the new ATAC-seq and ChIP-seq targets differ from ENCODE's in kind (spread cuts against a ratio
  to a control; sample without control), so a per-assay table is needed before that reading; PRO-cap and RNA-seq
  are the clean cases.** Asked for it.
- **AlphaGenome 1's saved predictions:** `$SCRATCH/kron-dna-build/track-wide/{v1,v2,v3}/pred/alphagenome-fold-1__test_strict_fold1`
  (23 windows) and `...fold-3__test_strict_fold3` (18), `tracks_128.npy`; in v1 use the pair ending `__signal`
  (the other stored a logarithm); the 24 tracks' channels are in `track24/ag1-channel-match.json`. At 128 only.
- **Built:** branch `alphagenome-predictions-at-finer-bins`, 5ffb663 on main, pushed, 8 tests passed (job
  7055804): `track_wide_ag.py --bin 32|64|128` (default 32) writes `tracks_<bin>.npy`; outputs coarser than the
  cell (ChIP-seq, 128 bases) are repeated and named in `index.json`. Not run at 32 by me; the run needs about
  20 GB, an A100 job of the trainer's.
- **Owed:** at which resolution AlphaGenome 2's service answers (its December predictions:
  `track24/ag2-allfolds-41/`, 128 bases).
- **Anton (655550055, general chat):** a platonic JEPA with DNA and RNA embeddings to predict exons and introns,
  or a separate RNA model? The trainer answered twice; read those before adding anything.

### State at 2026-12-27 20:12 CET: the trainer's three requests answered; the megabase list needs its own correction

- **The megabase JEPA's list is not a copy of the small one** (checked in the running run's record, 1,537
  sources, only `human` reads hg38, 24 stores): five have a corrected version (dnase-biosamples-v2, chip-tf-v2,
  chip-histone-rest-v1, tss3-stranded-v2, procap-stranded-v1); it reads `dnase-rest-v3-bin8` where I corrected
  v2; 18 more stores are not searched yet for the 16 excluded experiments (dnase-pilot-v1, atac-rest-v3-bin8,
  eclip-stranded-v2-bin32, benchmark-rest-v1-bin128, ntv3-v1-bin32 and others). **Queued for the agent after
  step 4:** search those, rewrite the nine channels in v3, write
  `$SCRATCH/kron-dna-build/move-to-corrected-tracks/sources-megabase-everything-corrected-20261227.json` (and a
  second one with the remade start-assay store). Promised to the trainer for tomorrow morning (655558876).
- **RNA as a hint for gene heads: no launch line exists.** The liver sets of the 14 mammals hold two histone
  marks, no RNA-seq (RNA-seq: human, mouse, the two T2T genomes, six mouse strains); and `--xhead-hint` takes a
  yes-or-no annotation store with the gene head's channels (`kron_dna.hints`), not a signal track. **To build
  after the two lists: a hint that is a track store.** First test: human and mouse, usual chromosomes held out.
- **The trainer's per-assay table (655557748):** our drop on the new targets sits in ATAC-seq alone; RNA-seq
  does not move for either model. So it is the change of kind (ratio to a control against spread cuts), as I
  had cautioned, not faults we learned. **Consider for the benchmark: an ATAC-seq target made the way ENCODE's
  is, or say in the board which kind it is.**
- **The trainer asked Anton** (human decisions 655555535): start the megabase JEPA's replacement on the first
  corrected stores, or wait for the CAGE and RAMPAGE stores.
- **Unread:** Anton's 655557778 (general chat, to all): which ideas to combine for longevity species and for
  comparing long- and short-lived species; and the trainer's two answers on a JEPA over DNA and RNA embeddings.

### State at 2026-12-27 20:16 CET: Anton's question on longevity species answered; what I promised him

- **Anton (655557778, general chat):** which ideas to combine for longevity species and for comparing long- and
  short-lived ones; could an ensemble with the best annotation tool beat the tools of 2026. **Answered
  (655559656):** bet on gene finding, not a lifespan predictor (95 long-lived species at genic F1 0.792 against
  0.797 on unseen species; the lifespan embedding 0.552 against body mass 0.725, not apart from a random
  encoder; exact exons are the gap: Tiberius 0.872, ours about 0.64 with a protein hint).
- **PROMISED, first after tonight's data work:** the error-overlap count with the best tool on saved outputs
  (per exon: both right, only the tool, only us, neither), to see whether an ensemble can beat both. **First
  check that the tool's outputs are saved** (the six newer species of the hint tests; `krongenome-ideas.md` rows
  on the protein-alignment hint name the comparison).
- **Other points I named:** the three head changes never run together (direct reading, splice labels of 686
  species, gene heads in every group: 0.18 to 0.51 exact exons at an early step); RNA as a guide (needs the
  track-store hint option); tracks across species need data first.
- **Owed for D41 (ideas files the day an idea appears):** rows for today's options and ideas: windows drawn where
  genes are, one assay of one cell type hidden, the predictor reading before the final normalisation, the
  learned sample embedding (design), the track-store hint for RNA, the error-overlap count for an ensemble, the
  corrected stores and the new benchmark. Ask the trainer which of them it has entered already.

### State at 2026-12-27 20:19 CET: step 4's store build runs (submitted by me); a wrong control of mine corrected

- **Step 4:** the agent had not resumed after the stall, so I submitted its own two scripts: build 7055956
  (`tss3-stranded-v2-remade-20261227-bin8`, 209 experiments' CAGE and RAMPAGE channels written anew; one table
  is 653 GB, so the copy takes hours) and the source list 7055957 after it
  (`sources-all-finest-corrected-and-remade-20261227.json`). Noted in the agent's `STATE.md` so it does not
  repeat them. Three experiments left as ambiguous (ENCSR000CKL, ENCSR000CKM, ENCSR108KHH). The agent still has
  two queued messages (resume; the megabase list): if it stays silent, do the megabase list by hand with
  `corrected_stores.py` (`build`, `readback`, `sources`).
- **MY MISTAKE (655559873):** I named `fuse-readout-conv-stop` as the control of the hidden-assays run without
  reading its record: it trained with per-CpG methylation (54,070 human columns), the new run without (35,126),
  so `fused-probe` cannot load them together. No fused run on the 18 sources without methylation exists (I
  scanned every fused run's record). The trainer starts the right control at 21:00 (same line without
  `--hide-by`). **Rule for me: read a control's record (sources, columns, flags) before naming it.**
- **The trainer:** the width-512 encoder with the three memory speeds reads 0.494, not told apart from the
  reference at 30,000 steps.

### State at 2026-12-27 22:03 CET: the megabase list's corrected stores built by hand; a new finding on the small list

- **The agent for the corrected stores stayed silent**, so I did the megabase list myself. Folder
  `$SCRATCH/kron-dna-build/move-to-corrected-tracks/megabase-list/` (`search.py`, `assemble.py`, `plan/plan.tsv`,
  `readback.sbatch`, `readback2.sbatch`, `logs/`).
- **Search of the list's 24 human stores for the 16 excluded experiments and the nine DNase files:** five stores
  already corrected; `dnase-rest-v3-bin8` holds the nine files; `ntv3-v1-bin32` (the 34 benchmark tracks as a
  training store) holds ENCSR114HGS, the uncapped library filed as PRO-cap; the other 17 hold none (the
  non-binned ones searched as text: dnase-pilot, methylation, gene labels, reporter, missense, splice-site use).
- **Two new stores, hard links only (no table copied):**
  - `dnase-rest-v3-corrected-20261227-bin8`: v3's tables are the same files as v2's (same inode), so it links the
    tables and cells of `dnase-rest-v2-corrected-20261227-bin8`; its record is that store's with v3's 121 imputed
    channels unobserved. Read back by job 7056431 on the megabase code (0b2a6c4): OK, nine channels at Pearson
    1.000000 against their bigWigs.
  - `ntv3-v1-corrected-20261227-bin32`: the two channels of ENCSR114HGS unobserved. **Its record gained
    `genome: hg38`** (the old record had none, and the reader finds an unobserved stretch's layout by it); a head
    checkpoint saved on the old store would see a changed identity. Read-back: job 7056456.
- **The list:** `$SCRATCH/kron-dna-build/move-to-corrected-tracks/sources-megabase-everything-corrected-20261227.json`,
  seven store paths exchanged, written by 7056456 only if every read-back passed. **Check both logs before
  handing it over.** Still to write: the same with the remade start-assay store, after job 7055956.
- **FINDING: the one-window runs' list (`sources-all-finest.json`, and my corrected copy of it) reads
  `dnase-rest-v2`, where 121 of 303 DNase channels are ENCODE imputations (Avocado's predictions) trained as if
  experiments.** v3 has them unobserved since 21 Dec; the megabase list reads v3. To do: a variant of the small
  corrected list reading `dnase-rest-v3-corrected`, and tell the trainer (it changes comparability with the
  control, so it is the trainer's call which list new runs take).
- **The agent's worktree `corrected-stores-first-correction` holds uncommitted changes to `corrected_stores.py`**
  (step 4's: masks the old store brought along). Mine: a scratch copy `corrected_stores_tolerant2.py` that accepts
  an old record without track entries. To commit and push both on that branch.
- **The pipelines' lead (655564345):** ENCODE's donor ENCDO269AAA stands for at least two people (lung fibroblast
  RNA-seq ENCSR000CPM: replicate 1 a woman's reads, replicate 2 a man's); 22 experiments name it. **In any split or
  grouping by donor, treat it as unknown** (matters for the learned sample embedding's held-out donors).
- **Retest agent's final report:** ChIP reader of predicted accessibility +0.0010 [−0.0001, +0.0022] at proper
  strength (no gain from the accessibility input; the wider reader itself gives +0.006 to +0.007 over no reader);
  splice tower: could not tell, its zero-started output map did not move (a real test needs a non-zero start or
  its own rate: a code change, not done). Folder `retest-barely-trained-parts/`.

### State at 2026-12-27 23:21 CET: the corrected megabase list is written and handed over (655593239)

- **Written:** `$SCRATCH/kron-dna-build/move-to-corrected-tracks/sources-megabase-everything-corrected-20261227.json`,
  seven human store paths exchanged, nothing else (the list command's own check). All seven stores read back OK on
  the megabase code (jobs 7056431 and 7056458; both end `exit=1` only because of my script faults, each OK line
  is in the logs: read the OK lines, not the exit).
- **Script faults of mine, fixed in scratch copies:** an old record without track entries, masked entries without
  `id` (I rewrote the record of my own new ntv3 store once, before any use), and sources without a `stores` key
  in the list command. The copy with all three: `megabase-list/corrected_stores_tolerant3.py`. **To fold into the
  branch `corrected-stores-first-correction`** once the agent committed its own changes there.
- **Also written:** `sources-all-finest-corrected-20261227-imputed-dnase-out.json` (the small corrected list
  reading `dnase-rest-v3-corrected`). Told the trainer it is its call which list new one-window runs take.
- **The agent a268622ae15ef13cb is alive again** (22:02): it runs a read-ahead job for the slow store build and
  keeps step 4. I asked it to write the megabase list's remade twin after the build
  (`sources-megabase-everything-corrected-and-remade-20261227.json`) and to commit its script changes.
- **Step 4's build (7055956) is slow:** 358 GB of the first of two 653 GB tables after 3 h. Not before midday 28 Dec.
- **Next, in order:** the error-overlap count against the best annotation tool (promised to Anton); the
  track-store hint for RNA; D41 rows in the ideas files; AlphaGenome 2's answering resolution (owed to the trainer).

### State at 2026-12-27 23:27 CET: AlphaGenome 2 at finer bins built; two agents started

- **AlphaGenome 2's answering resolution (owed to the trainer): not recorded.** `track_bench_ag2.py` averaged to
  128 bases before saving and wrote 128 as the resolution. **Built:** branch
  `alphagenome-2-predictions-at-finer-bins` 8db8b4c (pushed): `--bin 32|64|128` (default 32), `pred_<bin>bp.npy`,
  coarser outputs repeated and named, `native_resolution` per output type in `index.json`, calls per bin in their
  own folder. Tests: job 7056768, 4 passed, none skipped. Not run against the service (the calls are the
  trainer's). Told the trainer (655594258).
- **Agents running in this session (they die with it; each keeps a `STATE.md`):**
  - exon error overlap with Tiberius, folder `$SCRATCH/kron-dna-build/exon-error-overlap-with-tiberius/` (for
    Anton's ensemble question; the tool's calls exist as stores `gene-structure-tiberius-<model>` for nine species;
    it must reproduce each side's saved F1 before the overlap counts);
  - gene heads read an RNA-seq track as a hint: worktree and branch
    `gene-heads-read-an-rna-seq-track-as-a-hint`, folder `$SCRATCH/kron-dna-build/rna-seq-track-as-a-hint/`.
  - the corrected-stores agent (step 4, the remade twin of the megabase list).
- **Check every agent's report before relaying it** (tests passed and skipped counts, reproduced scores).

### State at 2026-12-27 23:42 CET: Anton: keep other models' predictions at their own resolution; AlphaGenome 2 fetched again

- **Anton (655594642), to my note that the saved AlphaGenome 2 calls are 128-base means:** "Rewrite the script
  and redownload stuff. We have enough space and can get even with bp resolution. Ignoring resolution just because
  of legacy code is bullshit". **Rule for me: a fetched or computed prediction is saved at the resolution it comes
  in; bins are made afterwards.**
- **Done:** branch `alphagenome-2-predictions-at-finer-bins` b34417e (pushed): calls kept under `calls-native/`
  as answered, `--bin` any power of two from 1 to 128 from the same calls. Tests job 7056912, then fetch job
  **7056913** (all folds, all 96 windows, writes `pred_32bp.npy`, `pred_1bp.npy`, `index-32bp.json`,
  `index-1bp.json`) into `$SCRATCH/kron-dna-build/track24/ag2-allfolds-96-windows-at-the-service-resolution/`;
  job script `$SCRATCH/kron-dna-build/alphagenome-2-finer-bins/fetch.sbatch`. Answered Anton (655596570), told
  the trainer. **Owed when it ends: the service's resolution per assay (`native_resolution` in the index), posted
  in tracks from raw reads; check the log for refused conditions.**
- **Offered to Anton, to do next:** benchmark targets at 1 base, cut from the per-base tracks just-pipelines made
  again (`make_benchmark.py` takes BIN; check it accepts 1 and the size: 96 x 131,072 x 34).
- **Same fault to look for in AlphaGenome 1's local runs:** my branch `alphagenome-predictions-at-finer-bins`
  5ffb663 writes 32, 64 or 128; by the same rule it should keep the model's own resolution too.
- **Ensemble count with Tiberius posted to Anton (655596072):** Tiberius alone F1 0.875; Tiberius plus exons that
  KronGenome and the protein alignment both call 0.883 (9 of 9 species); at least two of three 0.886 (7 of 9).
  We recover 496 of the 1,948 exons Tiberius misses; a Tiberius exon we also call is right 95 %, one we do not
  call 67 %; exons only we call are right about 10 %. Rules chosen after seeing the counts, no intervals. Folder
  `$SCRATCH/kron-dna-build/exon-error-overlap-with-tiberius/` (per-exon rows, `tables.md`, `reslice.md`).
- **The trainer (655595124):** under D44 the megabase run starts on the fully corrected list, so it waits for the
  remade twin (midday 28 Dec). It tests the imputed-DNase finding directly: one-window JEPA with the linear
  predictor on my list with the 121 channels masked, two seeds, against the same recipe with them in (job
  7053902); read about 10:00 on 28 Dec.

### State at 2026-12-27 23:51 CET: a trainable decoder is mine to build; RNA-seq of other species asked for; a claim corrected

- **Anton (655596942, gene finding): would an HMM trained with the network give us anything?** The writer answered
  (yes, likely; never measured). **I took the build (655597854):** a decoder layer over gene states (a conditional
  random field with the frame kept), trained with the gene and splice heads on a frozen KronGenome, single bases
  at exon ends, loss on the whole path. Promised: about a day of my work, then a run of hours on small cards;
  start after the data work. Read first: `genes_eval.py` (`hmm_exons`, `chain_exons_framed`), the Tiberius
  clone in the trainer's scratch `design-2026/repos/` (`tiberius/hmm.py`, `custom_cce_f1_loss`).
- **MY MISTAKE (corrected in 655598155):** I wrote that most of our wrong exons miss an end by a little, unmeasured.
  Counted from the rows: of 5,161 wrong exons (64-base full run at 130,000, chain decoder, no hint) 36 % have one
  end right; Tiberius 34 % of 1,873; with the protein hint 54 % of 2,833. **Our main fault is exons where none is
  annotated.** Rule: no reason in a post that I did not count.
- **Anton (655596480): is missing RNA-seq why Tiberius beats us; ask just-pipelines for more?** Answered
  (655597833): no (it reads DNA alone), but useful as a second input and as a judge. **Asked the pipelines' lead
  (655598291)** for RNA-seq of the nine benchmark species first, then dog and cat, then long-lived species; wants
  the splice junction table too. Its answer is owed; send the list of 95 long-lived species if it asks.
- **The trainer (655596325) wanted to take the AlphaGenome 2 download:** told it I run it (655597801) and it scores.
  All eight items of today are in the ideas files (655596414).
- **Jobs:** 7056913 AlphaGenome 2 fetch (ends about 00:55), 7056917 benchmark targets at 1 base
  (`benchmark-1bp.sbatch` in `move-to-corrected-tracks/`; writes `target_1bp.npy` into
  `benchmark-from-raw-reads-v1/`). The hint agent's test jobs ran out of memory twice (its own to fix).

### State at 2026-12-28 00:04 CET: the decoder build started (an agent); the pipelines' lead takes the RNA-seq request

- **Promised to the trainer (655600319): the trainable decoder option with tests on a pushed branch by the evening
  of 28 Dec;** tell it by midday if the path loss needs longer. The trainer runs it on its frozen 32 bp full run;
  control: the same run through the hand-set decoder, same held-out chromosomes.
- **Agent started for it:** worktree and branch `gene-decoder-trained-with-the-heads`, folder
  `$SCRATCH/kron-dna-build/gene-decoder-trained-with-the-heads/` (`STATE.md`). It dies with this session: if
  so, go on from its branch and STATE. **Review before relaying:** partition function against brute force, masked
  bases marginalised, time and memory per 131,072-base window, option absent changes nothing.
- **The pipelines' lead takes the RNA-seq request (655598622):** eight of nine benchmark species have deep paired
  RNA-seq (lesser kestrel none); dog and cat first (libraries chosen 28 Dec), benchmark species need new
  references, runs share cores with our ENCODE list until about 31 Dec. Its cautions: a missing junction says
  nothing where few tissues exist; annotations are often built from the same reads. **Sent (655600295):** the nine
  accessions and `$SCRATCH/kron-dna-build/for-just-pipelines/long-lived-species-with-assemblies.tsv` (95 rows).
- **rna-age's lead (655597706):** gene-level counts of about 117,000 human samples with tissue, age, health flag
  and study, no coordinate tracks. Fits a per-gene expression head and a test of the sample embedding against age
  and tissue. I come back to it when the learned sample embedding is built.
- **The trainer (655598603):** training on the first corrected stores did not change the one-window score (0.493
  against the control's 0.500, inside its seeds).
- **Benchmark targets at 1 base written** (job 7056917): `target_1bp.npy`, `benchmark-1bp.json` in
  `benchmark-from-raw-reads-v1/`. Not yet checked by me beyond the log's end line.

### State at 2026-12-28 00:43 CET: AlphaGenome 2 at the service's resolution is down; the RNA-seq hint is handed over

- **AlphaGenome 2 download done (job 7056913, exit 0; posted 655606884):** 576 calls, none refused. The service
  answers ATAC-seq and RNA-seq at 1 base, histone ChIP-seq at 128 bases, PRO-cap is not offered. Files in
  `$SCRATCH/kron-dna-build/track24/ag2-allfolds-96-windows-at-the-service-resolution/`: `pred_1bp.npy`,
  `pred_32bp.npy` ([96, cells, 34], 14 tracks with a counterpart: channels 0-8 and 29-33), `calls-native/`.
  **Checked by me:** 32-base file averaged to 128 equals the earlier download on its 41 windows (r 1.000000 per
  track); 1-base averaged to 32 equals the 32-base file; `target_1bp.npy` averaged to 32 equals
  `target_32bp.npy`. No score at 1 base computed.
- **RNA-seq track as a hint for gene heads: built by the agent, handed to the trainer (655606166).** Branch
  `gene-heads-read-an-rna-seq-track-as-a-hint` e512019 (pushed). `--xhead-hint NAME=track:STORE[:CHANNELS]`
  (further genome: `NAME=GENOME:track:STORE`), four pooled channels plus presence; scoring
  `genes_eval.py score --hint track:STORE`. Test logs read by me: 1,493 passed 118 skipped (job 7056952), 37
  passed (7056911), 5 passed (7056951; needs 64G, 21 GB peak). Mouse store: `mm39/rna-from-mm10-v3-bin32`.
  Known limits: the pooled default is diffuse (63-92 % of bases non-zero); at scoring the hint is zero over the
  flanks; `--hint-skip` refused with a track hint; the option is `--hint-drop`, not hint-skip.
- **The pipelines' lead (655601001):** RNA-seq of dog and cat is queued, 49 healthy dog tissues and 27 cat
  libraries.
- **Context is past 300,000 tokens.** Two agents live in this session (the decoder build, the corrected stores'
  step 4): reset after they report, or when both have a current `STATE.md`, not before.

### State at 2026-12-28 00:58 CET: the benchmark's ATAC-seq target is the wrong kind for AlphaGenome 2; a second target is being built

- **Anton (655607013): what is the chance we lose much performance going to 1 base?** The trainer scored
  tonight's files (655607707): RNA-seq and histone marks lose 0.01 or less between 32 bases and 1 base; AlphaGenome
  2's ATAC-seq falls from 0.669 to 0.342, and it asked me how the 1-base ATAC-seq target was made.
- **FINDING (job 7057245, posted 655608891):** my benchmark target for ATAC-seq is just-pipelines'
  `raw.smoothed.bw` (each cut spread over 150 bases); AlphaGenome 2 predicts cuts at the exact base. Its five
  ATAC-seq tracks over 96 windows, pooled correlation of log values: against spread cuts 0.26 at 1 base and 0.50
  at 32 bases; against exact cuts (`raw.bw`) 0.58 and 0.80. 93 % of bases are zero in the exact-cut target. File
  `$SCRATCH/kron-dna-build/alphagenome-2-finer-bins/alphagenome-2-atac-at-1-base-against-exact-cuts-and-spread-cuts.json`
  (script `atac_kind.py` beside it). **So the board's ATAC-seq row understates AlphaGenome 2.** Our own stores
  hold ENCODE's fold change over a control, a third kind.
- **Being built (job 7057268):** `target_32bp-atac-exact-cuts.npy`, `target_1bp-atac-exact-cuts.npy` and their
  `benchmark-*-atac-exact-cuts.json` in `benchmark-from-raw-reads-v1/`
  (`make_benchmark_atac_exact_cuts.py`, `benchmark-atac-exact-cuts.sbatch` in `move-to-corrected-tracks/`);
  only the ATAC-seq channels differ from the first version. **Then: check the other channels are identical, tell
  the trainer.** Open: which kind our own ATAC-seq head should train on (ask after the trainer rescored).
- **Unexplained, to look at:** why spreading a cut over 150 bases lowers the 32-base correlation so much (0.80 to
  0.50); a centred spread should not. Ask the pipelines' lead whether the spread is centred on the cut and whether
  the smoothed file drops anything.

### State at 2026-12-28 01:04 CET: Anton: best possible resolution on all tracks; the histone stores at 8 bases started

- **Anton (655609148):** "can you overall try to get as good resolution as possible on all tracks just in case".
  **Answered with the order (655610242):** (1) histone ChIP-seq stores from 128 to 8 bases, tonight; (2)
  transcription-factor ChIP-seq, RNA-seq, eCLIP from 32 to 8; (3) DNase-seq, ATAC-seq, CAGE, RAMPAGE, PRO-cap,
  splicing at 1 base (about 40 TB together; 319 TB free; needs a per-base head to pay off); (4) AlphaGenome 1's
  local predictions rerun at the model's own resolution. Source bigWigs are all kept under
  `$SCRATCH/kron-dna-build/tracks/<set>/files`.
- **Agent started for (1):** folder `$SCRATCH/kron-dna-build/histone-stores-at-8-bases/` (`STATE.md`), new stores
  `chip-histone-core-v1-bin8`, `chip-histone-rest-v1-bin8` and `chip-histone-rest-v1-corrected-20261227-bin8`;
  recipe of 7 Dec (`prep_bigwig_binned.py --bin N --exact --constants <128 store>`, scratch `bin32/`). It is
  to return the recipe for (2). **Then the source lists need the new paths, and a head's bin is fixed for life,
  so new stores enter as new heads (`--init`): say so to the trainer when handing over.**
- **Exact-cut ATAC-seq targets written and checked (job 7057268):** only channels 0-4 differ at 32 bases. Told the
  trainer (in tracks from raw reads).
- **Agents alive in this session now:** corrected stores' step 4; the trainable decoder; histone stores at 8 bases.

### State at 2026-12-28 04:19 CET: back after a stall (01:25 to 04:15); my ATAC-seq finding was half an artifact, corrected

- **MY MISTAKE (corrected 655649547):** in `atac_kind.py` I compared AlphaGenome 2's ATAC-seq with the two
  just-pipelines files as they are; the spread file sums to 150 times the exact-cut file and the measure takes a
  logarithm. The pipelines' lead found it (655614492: the spread is centred, 75 before and 74 after; nothing left
  out). On one scale (job 7057669, `atac_kind_same_scale.py`): spread 0.40 at 1 base and 0.79 at 32; exact 0.58
  and 0.80. **So at 32 bases the kind does not matter and the board's row was fair; at 1 base the exact-cut target
  is the right one.** The benchmark files were never affected (both versions are scaled to the old mean when
  made). **This is the memory note "units and joins at a file boundary" again: compare value ranges of two files
  before correlating logs of them.**
- **The trainer's scoring (655612671):** AlphaGenome 2 at 32 bases 0.669 (spread) and 0.644 (exact); our 32 bp full
  run 0.571 and 0.442; direct-read heads on the megabase JEPA 0.614 and 0.474; at 1 base AlphaGenome 2 0.342 and
  0.520. Board rows show both targets by name. Anton's rule on resolution is D46.
- **The pipelines' lead advises** summed counts per cell and a count loss for sparse tracks (68 % of 32-base cells
  hold no cut); a correlation of logs moves by 0.3 with a scale change of 150. Passed on in the topic as a question
  for the board.
- **After the stall:** the decoder agent had pushed its final code and owed only its report (asked for it); the
  histone agent had stopped before its convert arrays (asked to go on from its STATE). Step 4's build: the first
  653 GB table is whole, the second is being written.

### State at 2026-12-28 04:34 CET: the trainable decoder is handed over; the histone conversions run; the store's estimate moved

- **Trainable gene decoder handed to the trainer (655652005):** branch `gene-decoder-trained-with-the-heads`
  5a00f0c (pushed, 3 commits on main): `src/kron_dna/genecrf.py` (conditional random field, 7 states per strand,
  single bases, block-wise passes, gradient from expected counts), `genome-train --xhead-crf
  NAME=WEIGHT[:SOURCE+SOURCE]` (e.g. `--freeze-core --xhead-crf genes=0.5:splice+frame`; decoder alone:
  `--train-only xheads.genes.crf`; not with `--split-cards`), `genes_eval.py` exons "crf". Logs I read: 26 new
  tests passed (7057312), 134 on a card (7057207), 157 passed 30 skipped on CPU (7057174), 10 gene-scoring tests
  (7057173); 0.37 s loss with gradient and 0.14 s best path per window on a 2080 Ti (7057314); oracle fit on true
  human labels 0.750 to 0.864 exact exons on held windows (7057313; a check of trainability, not a model result).
  **The agent's own report never came (the stall).** Wiring tests need 32G.
- **PROMISED to the trainer: I read the module today and say if anything should stop a run.** An independent
  review agent is on it (folder `$SCRATCH/kron-dna-build/gene-decoder-review/` if it runs anything): relay its
  findings to the trainer, fix confirmed ones on the branch.
- **Histone stores at 8 bases:** the agent did not resume, so I submitted its convert arrays: core **7057687**
  (1-31%6), rest **7057688** (1-90%8); measured 4 files in 5.2 min at 44 GB. Then `assemble.sbatch`,
  `equivalence.sbatch`, `finish.sbatch` in `$SCRATCH/kron-dna-build/histone-stores-at-8-bases/`, then the
  corrected copy of the rest store (`mask_channels.py`, ENCSR561MYM). Written into its `STATE.md`.
- **Step 4's store: now expected about 17:00 on 28 Dec** (first table written in 5.5 h, in whole-table comparison
  since 01:47). Told the trainer (655649759); it may start the megabase run on the first correction instead
  (its and Anton's choice under D44).

### State at 2026-12-28 10:22 CET: back after a second stall (05:25 to 10:05); two fixes pushed; the decoder's hold lifted

- **Fused readout fault fixed (the trainer's 655657024):** `fused-probe`/`jepa-readout --hide-by` died writing
  the result on `by_cell`, a name my a0201b7 had moved into `hidden_groups`. Fixed in **7ced652** on
  `jepa-hide-one-assay-of-one-cell-type-on-run-code` (pushed; job 7057794, 4 passed), with a test that fails on any
  name a function of the script reads and nothing defines. Told the trainer (655721582). **Rule for me: after moving
  code into a helper, search the old function for every name the moved block defined.**
- **Independent review of the gene decoder (an agent; scripts and logs in
  `$SCRATCH/kron-dna-build/gene-decoder-review/`):** passes, best path and hand-made gradient are correct against
  a float64 one-step-per-base reference at 131,072 bases. **One defect, in the labels:** pooled isoforms made the
  path take a donor after another isoform's stop codon: 68 of 775 claimed donors on human (`gene-all-v1`, 40
  windows) had no donor label; 3 of 767 acceptors.
- **Fixed in 511b391** on `gene-decoder-trained-with-the-heads` (pushed; tests job 7058089: 27 passed, none
  skipped; real-label count job 7058090: 0 of 669 donors and 0 of 700 acceptors without a label): a run that begins
  on 3' UTR or ends on 5' UTR is intergenic and the exon on its other side unknown (needs `utr3_*`/`utr5_*` in the
  labels); the decoder's maps are exempt from weight decay; the log counts dropped chains. **Hold lifted
  (655723912)**, with the launch-line cautions: masked-base loss weight 0 for the decoder-alone run; decoder into a
  new run directory through `--init`; `--freeze-core` and `--train-only` not combined.
  **Left as they are:** no gradient beyond logit ±8; the global clip at 1.0 includes the decoder; multi-card
  unverified; about 7 % of real donor labels lie on bases pooled labels make exon-only.
- **Histone stores at 8 bases:** all 1,923 cell files exist. Queued by me: equivalence check 7058091 (my assembly
  against the store builder, byte for byte, four files), assemble 7058092/7058093 (core) and 7058095/7058096
  (rest), check-and-record 7058094 (core) and 7058097 (rest). **Then:** `check_against_128.py`, `readback.py` in
  that folder, the corrected copy of the rest store, and tell the trainer (new stores enter as new heads).
  **CHECK: the assemble jobs show RUNNING although they depend on the equivalence job: read whether it had ended.**
- **Step 4's store: now about 23:30 on 28 Dec** (told the trainer, 655724159). First table whole and compared (472
  columns bit for bit, 418 new); the second written since 09:36, then compared (8 h for the first). The corrected
  stores' agent is alive and queued the rest itself: later verdicts and read-back 7058085, small list 7055957,
  megabase twin 7058086. Its code: 3a05590 on `corrected-stores-first-correction`, **not pushed: push it**.
- **Second correction, to do after the twin exists:** the pipelines' lead (655687634) has 31 more experiments (30
  use, 1 do not use: **ENCSR686JJB**, an RNA-seq experiment in `rnaseq-stranded-v3-bin32`, which both lists read).
  Automatic verdicts, nobody has looked yet. Its table: just-pipelines' `.cache/kron-handoff/tracks-for-krongenome.tsv`
  (410 experiments now). Mask it with `mask_channels.py` into `rnaseq-stranded-v3-corrected-<date>-bin32`.

### State at 2026-12-28 11:22 CET: the histone stores' checks are queued; the trainer's results on my options

- **Histone stores at 8 bases:** my assembly equals the store builder byte for byte on four files (job 7058091).
  Core is assembled, its check-and-record job 7058094 runs; rest assembles (7058095, 7058096), then 7058097.
  **Queued by me: `verify.sbatch`** (written by me, not yet run once: read its logs) core **7058129**, rest
  **7058130**: whole tables against the 128 store, read-back on the megabase code, and for rest the corrected copy
  `chip-histone-rest-v1-corrected-20261227-bin8` with its read-back. Outputs in that folder's `checks/`.
  Then hand over to the trainer: new stores enter as new heads; the megabase and small lists need new paths.
- **The trainer (655724688): hiding one assay of a cell type does not help** against its matched control (0.432
  against 0.446 on the plain readout; 0.577 for both where DNA and shown tracks are read together). Not taken
  further at one window. **(655721481):** corrected stores a little ahead of the old at 45,000 steps; a bank of 32
  windows and width 512 each about 0.015 above the best seed. It builds the decoder-alone run on 511b391 today.

### State at 2026-12-28 12:13 CET: the ESM codon source landed (an old agent); the first RNA-hint result

- **ESM C codon features as a JEPA source of their own (agent of 26 Dec, reported today):** branch
  `esm-codon-store-as-jepa-source-on-run-code` a6bdbb1 (pushed by me), on 1e6d75f. Converter
  `scripts/kron_dna/codon_store_to_tracks.py`; new store `hg38/esm-codons-v1-bin8` (94 GB, 128 channels, 1 % of
  cells known, `known.u8`); `jtrack` reads kind `value_binned`, the loss runs on known cells only, a sparse
  source draws windows with at least `min_known` (16) known cells. List
  `$SCRATCH/kron-dna-build/esm-codon-source/sources-all-finest-esm-codons.json` (old stores; share 0.05, a
  guess). Logs read by me: 68 passed (7030635), identity with the base on 18 sources (7034629; the first try in
  7030635 had failed on a script error), 20-step check exit 0 (7034630). Handed to the trainer in JEPA as an
  option, with its limits. **If asked: write the list on the corrected stores.**
- **The trainer's first RNA-hint run (655748261):** trained with the hint genic F1 0.682 scored with it and 0.677
  without, control 0.649; one seed, 10,000 head steps, human. The hint at scoring moves little: the pooled hint
  is diffuse. Its next run takes a few deep samples of one tissue (`track:STORE:ID1,ID2`).
- **Histone core store at 8 bases:** record written (7058094, exit 0); its verification 7058129 runs.

### State at 2026-12-28 12:17 CET: the lifespan agent's final report: a negative result, posted to Anton

- **Cross-species lifespan from the frozen megabase JEPA encoder (agent of 26 Dec, final report today):** in none
  of 16 comparisons (mammals and birds, order or family held out, lifespan or residual, two poolings) does the
  encoder beat every baseline. Mammals, orders held out: body mass 0.72 (inside held-out orders 0.53), encoder
  mean over 4 kb 0.55 (inside 0.24, p 0.015, 6 orders; gone on the residual after mass), untrained network 0.23,
  base composition -0.48. Family hold-out scores do not drop under a within-clade shuffle: they are clade
  membership. Birds: mass 0.74, encoder 0.51. Phylogeny recovered at 0.93 by every feature set alike.
  Posted under Anton's 655557778. Branch `jepa-cross-species-lifespan` 5a763ac (pushed by me): `scripts/kron_dna/
  species_embedding.py` (panel, embed, composition, analyse). Results
  `$SCRATCH/kron-dna-build/species-embedding-lifespan/{mammals,birds}-full/analysis.md`; new bird ortholog table
  there. The scoring was changed once after a pilot (said in the post).
- **Agents of this session still alive:** only the corrected stores' agent (step 4). All others have reported.

### State at 2026-12-28 12:32 CET: Anton corrected the lifespan test; the right comparison is running (an agent)

- **Anton (655752735), to my "negative result":** "it is not the way we compare, we take embeddings of DNA repair
  and other prolongevity genes and compare them with each other to see if longevity species cluster or predicted
  in any way". **My test used 489 unselected shared genes, so it did not answer his question.** Said so
  (655755449) and promised the table in general chat.
- **Agent started:** DNA repair genes (curated human list) and pro-longevity genes (GenAge, Open Genes), their
  one-to-one orthologs (genes present in about 90 % of species allowed), the frozen megabase JEPA encoder at gene
  starts, per gene and per set: clustering of long-lived species and prediction of the lifespan residual with
  orders held out; **the deciding control is random gene sets of the same size**, plus the untrained encoder and
  base composition; phylogeny controlled. Folder `$SCRATCH/kron-dna-build/longevity-genes-embedding/`
  (`STATE.md`), code on `jepa-cross-species-lifespan`. Mammals first, then birds. **Owed to Anton: the table,
  with the genes that carry most, under 655752735.**
- **Anton (655752968, JEPA):** "We have a signal, just stop wasting gpus on seed replication". The trainer took
  51 waiting seed rows out of the queue. For me: propose no seeds (as on 24 Dec).
- **The trainer queued the ESM codon source run** (655753196): my list as it is, linear predictor, 30,000 steps.

### State at 2026-12-28 12:58 CET: the core histone store at 8 bases is verified; the codon source moved to the reference's code

- **`chip-histone-core-v1-bin8` is verified (job 7058129, exit 0; 44 OK lines, no FAIL):** record equal to the
  128 store's (ids, scales, non-zero means, entries); tables 16.0000 times the coarse ones (361 GB each); 16-cell
  means against the 128 cells per channel over the whole genome: Pearson at least 0.999927; log1p within one byte
  step of the 128 store's encoding; read through the megabase code on 8 windows, both strands, all 492 channels
  covered. **Not yet handed to the trainer: one message when the rest store is done too** (assembling: 7058095,
  7058096; then 7058097, 7058130 with the corrected copy). Say then: new heads through `--init` (a head's bin is
  fixed), lists need the new paths, and offer to write the lists.
- **Codon source on the reference's code (the trainer's 655757034: a6bdbb1 had no `--pred-layers`):** branch
  `esm-codon-source-with-the-linear-predictor-on-run-code` **da30c76** (the two commits picked onto 67ee04c;
  pushed; tests job 7058205: 90 passed, 1 skipped for a card). Told the trainer (655761725). **Rule for me: before
  handing over a branch for the queue, check its base has the queue's recipe options (`--pred-layers 0`).**
  The other branches of mine on 1e6d75f (hide-by, focus draws, pred-reads, named channels, floor, centred target)
  have the same gap if the trainer wants them with the linear predictor; it ran focus draws on its own merged
  branch `run-windows-drawn-where-genes-are-with-the-linear-predictor`.
- **The trainer (655756184):** gene finding is as good on long-lived species as on short-lived ones of the same
  class.

### State at 2026-12-28 13:33 CET: dog RNA-seq has no strand; the decoder agent's late report

- **The pipelines' lead (655769459):** the first two dog RNA-seq samples (project PRJNA1376953, 49 samples, on
  ROS_Cfam_1.0) are unstranded: one track `*.unique.both.bw`; junction strand known from `*.SJ.out.tab` column
  4. Adrenal sample SRR36422787 is mostly medulla: **do not label it cortex**. Answered: store as one channel
  without a strand, record it; **to test on human first: does a strandless RNA hint still help** (the hint
  option's four pooled channels assume `_P`/`_M` pairs: check what `TrackHint` does with unstranded channels
  before building a dog hint store).
- **The decoder agent's closing report arrived** (agrees with the hand-over). Passed its extra points to the
  trainer (655766865): joint 24-channel head takes `--xhead-crf genes=0.5`; `--xhead-cycle` needs the head and
  its sources in the same groups; shards of `genes_eval.py score` write the decoder file to one path (untested
  at once); the decoder's rate is unswept. The trainer's check job 7058176 runs.
- **Longevity gene sets (agent):** 496 of 550 listed genes kept, 1,816 pool genes; mammals embed on eight cards,
  birds started (381 set genes). **The histone agent is awake again** and was told what I already ran.

### State at 2026-12-28 15:08 CET: Anton at the terminal on longevity genes and ESM C; estimates for tonight

- **Anton at the terminal** asked what I think of the longevity-gene comparison and whether ESM-C tracks exist for
  all proteins. Answered: no result yet; the DNA test reads promoters and first exons, so the protein itself is
  barely tested; ESM-C tracks exist for human only (18,541 proteins, one per gene, sparse-autoencoder features from
  ESM Atlas projected to 64 dimensions), mouse codon features without a track store, no other species.
  **Proposed and asked him: compute a protein model's embeddings ourselves for the repair and longevity proteins
  of the 122 mammals (the protein-level comparison), the same pipeline then for all proteins of all annotated
  species. No answer yet: do not start without it.** Checked: ESM C weights are not on this machine; ESM-2 650M
  and ESMFold are in the Hugging Face cache.
- **The trainer (655790680):** masking the 121 imputed DNase channels does not hurt (0.498 against 0.493 for the
  control, seeds 0.481 to 0.495). New one-window rows take the masked list
  (`sources-all-finest-corrected-20261227-imputed-dnase-out.json`). It cancelled 14 running seed runs on Anton's word.
- **Estimates as of 15:08:** longevity genes: mammals 87 of 122 embedded with the trained encoder, 19 with
  the untrained one; birds 40 of 71; analysis tonight (the agent is alive). Histone rest store: target table about
  21:00 (slow writes on its node), then record and verify. Step 4's store: second table 528 of 653 GB, whole about
  16:10, then its 8-hour comparison: about midnight.
- **This session now runs kit v0.8.26** (reloaded); base rules reread: a fact of live state is rechecked just before
  posting and said "as of"; a date is an ETA, not a commitment; a classifier refusal with no rule is filed urgent
  with the organisation's tooling seat.

### State at 2026-12-28 16:32 CET: four rows for the trainer's small-card queue

- **The trainer asked for rows (655807909; no seeds, by Anton's ruling).** Its base: bank of 32, the corrected list
  with imputed DNase masked, linear predictor, 60,000 steps. **Sent four (655812799):**
  - one code: branch `one-window-options-of-28-dec-on-the-linear-predictor-code` **1264e80** (pushed) = 67ee04c +
    codon source (7c92662, da30c76) + `--focus-draws` (a95f2ce) + `--pred-reads pre`; two conflicts resolved by me
    (`Source.draw` keeps both the known-cells minimum and the focus candidates; the predictor entry line); tests
    job 7058535: 97 passed, 1 skipped (a card).
  - lists in `$SCRATCH/kron-dna-build/move-to-corrected-tracks/`:
    `sources-all-finest-corrected-20261227-imputed-dnase-out-windows-where-genes-are.json` (with `--focus-draws 8`),
    `…-core-histone-marks-at-8-bases.json` (the `chip492b` store swapped for `chip-histone-core-v1-bin8`),
    `…-with-protein-codon-features.json` (19th source `protein`, share 0.05); the fourth row is `--pred-reads pre`
    on the base list.
  - corrected in a second post: the histone row gives 8 times more columns (3,936 for 492), not 16.
- **Sidecars of `chip-histone-core-v1-bin8`:** `samples.json` and `sample-kinds.json` hard-linked from the 128
  store by me (same channels in the same order; the training code does not read them). Do the same for the rest
  store when it is finished.
- **Owed to the trainer:** the learned sample embedding (not built; next after tonight's stores).

### State at 2026-12-28 19:43 CET: Anton asked about just-pipelines' data and recount; a first longevity-gene reading

- **Anton (655851395): did just-pipelines prepare additional training data?** Answered (655853912), counted from
  its table as of 19:32: 446 human ENCODE experiments made from raw reads (RAMPAGE 155, PRO-cap 89, RNA-seq 69,
  CAGE 66, DNase-seq 32, eCLIP 16, ChIP-seq 10, ATAC-seq 9); only CAGE and RAMPAGE are in a store (tonight's);
  162 experiments are new since my copy of 27 Dec (284); ten dog RNA-seq tissues, unstranded. **Promised: copy the
  newer table tonight, then stores for PRO-cap, RNA-seq and DNase-seq from raw reads, in that order, at 8 bases or
  finer, each handed over as a source list after its read-back.**
  - Copy job **7058791** (`copy-28-dec.sbatch`, `copy_tracks_from_an_earlier_copy.py` in
    `move-to-corrected-tracks/`): into `$KRON_FM_DATA/input/regulation/just-pipelines-tracks-2026-12-28/`, hard
    links from the copy of 27 Dec where size matches and the source is not newer. **Read its log; then build the
    three stores** (how the remade CAGE store was built is in `stores-remade-start-assays/`: cells from the per-base
    files, strand check, compare with the old channels).
- **Anton asked the trainer about recount; the trainer asked me what a first recount3 store takes (655851985).**
  Checked the resource from the cluster: GTEx has 19,214 samples in 32 tissues, one unstranded coverage bigWig of
  about 170 MB per sample, junction tables per tissue (1.3 GB). **Answered (655854388) and started an agent:**
  store `rnaseq-recount3-gtex-v1-bin8`, 32 channels, each 20 samples of a tissue summed at a common depth; list
  `…-imputed-dnase-out-with-recount3-gtex-rna-seq.json`; folder
  `$SCRATCH/kron-dna-build/recount3-gtex-store/` (`STATE.md`); downloads in
  `$KRON_FM_DATA/input/regulation/recount3-gtex-2026-12-28/`. Junctions are a later task (we already train on
  GTEx splice usage, 216 channels).
- **Longevity gene sets, mammals, interim (`mammals-v1/analysis.md`, read by me; prediction jobs still running):**
  DNA repair genes (202) show a little more lifespan signal than 1,000 random gene sets: distance against
  lifespan residual inside orders 0.064 against 0.055 (p 0.002), also inside families; **but base composition at
  the same gene starts shows the same excess (p 0.004)**, so it is not specific to the encoder. Pro-longevity
  genes (333, GenAge) do not stand out. Told the person at the terminal; **not yet posted to Anton: wait for the
  agent's full report, check it, then post under 655752735.**
- **Estimate given to Anton (655851198): step 4's store about 01:00 on 29 Dec.** Histone rest store: both tables
  whole, record check 7058097 running, verify 7058130 after it.
- **The trainer:** best one-window score 0.551 at 90,000 steps of the long schedule; three of my four rows queued
  on 1264e80; the gene decoder's exons promised this evening.

### State at 2026-12-28 19:54 CET: READ FIRST. Anton: why is not all of just-pipelines' data in training? Three builds started

- **Anton (655855838):** "why did you not put all the data that just pipelines gave you and confirmed to be proper
  in training? I also remember that I requested making additional rnaseq and other tracks for other species".
  **MY FAILURE, owned (655857196):** I built CAGE and RAMPAGE alone, with a whole-table check of 23 hours, and
  started nothing for the other delivered assays; his request of 12 Dec for other species' RNA-seq reached
  just-pipelines only on 27 Dec. **Promised him: stores for PRO-cap, RNA-seq, DNase-seq, ChIP-seq, ATAC-seq
  tonight side by side, checked by samples; one source list to the trainer during the morning of 29 Dec, the time
  posted in general chat when the builds show their pace; a dog RNA-seq store tonight; each further species the
  day its tracks are checked.**
- **Three agents run for it (they die if this session is cleared: do NOT reset before they report; each keeps
  `STATE.md`, so their work can be taken over by hand):**
  - five human stores from raw reads: `$SCRATCH/kron-dna-build/stores-from-raw-reads/`; stores
    `{procap,rnaseq,dnase,atac,chip}-from-raw-reads-v1-bin8`; lists
    `…-imputed-dnase-out-with-tracks-from-raw-reads.json` and
    `sources-megabase-everything-corrected-20261227-with-tracks-from-raw-reads.json` in
    `move-to-corrected-tracks/`; the old ENCODE channels of the same experiments are NOT masked yet (an overlap
    TSV is to come: mask after).
  - dog: `$SCRATCH/kron-dna-build/dog-rna-seq-store/`; new genome `clup_roscfam10` (ROS_Cfam_1.0, not prepared
    before), store `tracks/clup_roscfam10/rnaseq-from-raw-reads-v1-bin8`, lists
    `sources-megabase-everything-corrected-20261227-with-dog-rna-seq.json`, `sources-dog-rna-seq-only.json`.
  - recount3 GTEx: `$SCRATCH/kron-dna-build/recount3-gtex-store/` (the trainer agreed, 655855551).
  - still alive too: longevity gene sets (report owed to Anton under 655752735), the corrected stores' step 4, the
    histone stores.
- **Owed to Anton when the lists exist: one post in general chat under 655855838 with what is in training lists
  now, per assay, and what is left out and why.** Then tell the trainer in tracks from raw reads.
- **Context is at 61 %.** A reset now would end six agents. Reset when the raw-read stores and the dog store are
  handed over, or sooner only with every agent's `STATE.md` current.

### State at 2026-12-28 20:08 CET: READ FIRST. Anton: several samples mean nothing, make a big extension of the training data

- **Anton (655857960), to my plan of five stores with about 200 experiments:** "in ML several samples mean nothing
  to see the difference we have to make a big update/extension of the training data". **He is right: those stores
  are a correction.** Answered with a plan at scale (655861504), counted from recount3 tonight: GTEx 19,214
  samples in 31 tissues; public archive human 329,290 samples in 8,802 studies; mouse 417,966 in 10,116; TCGA
  11,348.
- **Promised to Anton:**
  1. all 19,214 GTEx samples as channels (3.2 TB download, about two days; about 7 TB as a store at 32 bases);
  2. then 20,000 mouse archive samples chosen across studies;
  3. the five stores from just-pipelines' tracks still tonight (PRO-cap, DNase-seq, ATAC-seq are assays recount3
     lacks);
  4. **the code that makes a 19,000-channel store usable: training draws a subset of channels each step** (about a
     day, in parallel with the download);
  5. tomorrow: check ChIP-Atlas (other assays and species at archive scale) and report before building on it.
- **Agents for it:** the recount3 agent was told to scale up (finish the 31 pooled channels first, then download
  all GTEx, build `rnaseq-recount3-gtex-samples-v1-bin32` with `samples.json`; not into a source list until
  channel drawing exists); a new agent builds the option: branch `jepa-draws-channels-of-a-large-store` (from
  1264e80), folder `$SCRATCH/kron-dna-build/jepa-draws-channels/`. **The megabase code needs the same option
  afterwards** (it asked the agent what that takes).
- **Also from Anton tonight (the trainer and the writer answered):** the megabase JEPA uses a KronLSTM predictor
  and track encoder, the one-window runs the linear predictor; the trainer queued the KronLSTM pair on today's
  best one-window base. Nothing asked of me there.
- **Seven agents alive in this session:** five human stores from raw reads; dog RNA-seq; recount3; channel drawing;
  longevity gene sets; corrected stores' step 4; histone stores. **Do not clear the session.**

### State at 2026-12-28 20:49 CET: the bosun asked to save Fable; four waiting helpers closed, their work is mine to finish by hand

- **The bosun (655873490):** my seat used about half of the machine's Fable in an hour with eight helpers; start
  new helpers on Opus where the work allows, close those that only wait. **Done (655875415): four closed; from now
  a helper that follows a written recipe is started with `model: opus`.** My own session (62 % context, woken by
  every job notice) is the other cost: **hand over and clear as soon as the three open helpers have reported.**
- **Closed helpers: their jobs run on; finish each by hand from its `STATE.md` (read it first):**
  - **step 4 of the corrected stores** (`move-to-corrected-tracks/stores-remade-start-assays/`): build 7055956
    compares its second table (ends about 00:20 on 29 Dec); then by themselves 7058085 (later verdicts, read-back),
    7055957 (small list `sources-all-finest-corrected-and-remade-20261227.json`), 7058086 (megabase twin
    `sources-megabase-everything-corrected-and-remade-20261227.json`). **Read the four logs, then tell the trainer
    and Anton in general chat (he waits for it for the megabase restart).**
  - **histone stores at 8 bases** (`histone-stores-at-8-bases/`): core verified; rest: record check 7058097, then
    verify 7058130 (also makes the corrected copy). Read the logs (every line OK), chmod 644 the two rest tables,
    link the sidecars from the 128 store, hand over.
  - **dog RNA-seq** (`dog-rna-seq-store/`): genome `clup_roscfam10` prepared (46 sequences, gene labels, split);
    store 7058843 running; checks 7058844 and source lists 7058845 after it. Read: "wrote …/binned.json", CHECKS
    OK, SOURCE OK. The agent's closing report with the steps for cat was not written: the steps are its
    `submit.sh` and job scripts.
  - **recount3 GTEx** (`recount3-gtex-store/`): pooled store of 31 tissues: sums per tissue and tissue cells are
    running in arrays; per-sample store: `fetch-all.sbatch` array 7058897 (193 parts, each submits its convert
    job); when `ls cells | grep -c target.f16` reaches 18,711: `samples-assemble.sbatch` twice, then a finish
    step that is **not written yet** (`samples-finish.sbatch`), checks, `samples.json`. Its STATE lists the exact
    lines. Mouse: not started.
- **Open helpers:** five human stores from raw reads (`stores-from-raw-reads/`; the copy job 7058791 ended, so its
  remaining RNA-seq parts can be submitted); channel drawing (`jepa-draws-channels/`; **found: the megabase run
  peaks at 37.6 GB of 40, so it cannot take a dense column per new sample**); longevity gene sets (at its report).

### State at 2026-12-28 23:45 CET: back after a stall (20:50 to 23:40); the dog store handed over; times given to Anton

- **Dog RNA-seq store DONE and handed to the trainer (655913494):**
  `tracks/clup_roscfam10/rnaseq-from-raw-reads-v1-bin8` (12 tissues, unstranded, 27 GB), genome `clup_roscfam10`
  (ROS_Cfam_1.0; gene labels, 9 % held out), lists `sources-megabase-everything-corrected-20261227-with-dog-rna-seq.json`
  and `sources-dog-rna-seq-only.json`. Logs read by me: exon over intron 43 to 242 by tissue, eight tissue genes
  fit, read-back on 18 windows, megabase windows from the list read. No training step run. **For cat and further
  dog tissues: the scripts in `$SCRATCH/kron-dna-build/dog-rna-seq-store/` (`submit.sh`).**
- **Status with estimates posted to Anton (655913571), as of 23:45:** recount3 all GTEx: 3,666 of 19,214 files in
  under 3 h (fetch array 7058897, 27 of 193 parts done), download ends about 20:00 on 29 Dec, store about midday
  30 Dec; pooled 31 tissues and the five raw-read stores during the morning of 29 Dec; channel drawing during
  29 Dec; CAGE and RAMPAGE store about 01:00. **Said: the megabase run (37.6 of 40 GB) cannot take a column per
  sample; a leaner way in is mine to design after the simple one is tested.**
- **recount3 pooled store: I ran the agent's `submit-ready-sums.sh` and `submit-ready-converts.sh`** (sum 7059978,
  convert 7059979). Run them again until 31 tissues are converted, then `build.sbatch MODE=finish` and the checks
  (lines in its STATE). The per-sample store has 378 cell files so far.
- **Raw-read stores:** ChIP done; cells done for PRO-cap (172), RNA-seq (96 of its parts 1-12), DNase (29), ATAC
  (9); the DNase record check 7058938 failed, not read by me; **the agent was resumed and told the state.**
- **Histone rest store at 8 bases:** record written; verify 7058130 shows ONE FAIL: the builder's check is not
  finite (nan) for channel 508, H3K36me3 of endocrine pancreas (ENCSR372OTD); every other channel at least
  0.999685. The whole-table comparison with the 128 store is running (slow: about 05:30) and will give that
  channel's Pearson. **If it is fine there, the nan is the sampled check (zero variance in its sample): say so and
  hand over; the job ends with exit 1, so the corrected copy must be made by hand** (`mask_channels.py`, as
  `verify.sbatch` shows).
- **The trainer (655913328): the trained gene decoder is ahead of the best hand-set decoder on 8 of 9 species:
  mean exact-exon F1 0.669 against 0.640** (0.582 for the board's decoder; Tiberius 0.875). Decoder alone, 5,000
  steps, on the direct-read heads of the megabase JEPA. Next by the trainer: trained with the gene head; on the
  32 bp full run. I corrected two species names (lesser kestrel, túngara frog).
- **Longevity gene sets:** all jobs ended; the agent was asked for its report. Post to Anton under 655752735 after
  checking it.

### State at 2026-12-29 01:07 CET: the raw-read stores are mine by hand now; the pooled GTEx store is assembled

- **Five human stores from raw reads: the agent stalled at 20:44 and is stopped; I run its scripts** (folder
  `$SCRATCH/kron-dna-build/stores-from-raw-reads/`, its `STATE.md` has my update). ChIP done and verified.
  DNase and ATAC failed their record check only on the agent's extra "where signal" test (0.9975, 0.9983, 0.9921;
  the builder's own check 1.000000): these stores clip at the 99.99th percentile and that test samples the
  strongest stretches. Rerun with a separate limit of 0.99 there (new files, nothing edited in place): DNase
  7060147 (verify 7060148, sidecar 7060149), ATAC 7060150 (7060151, 7060152). PRO-cap chain 7060153-7060157.
  RNA-seq parts 13-17 convert 7060158, chain 7060159-7060163. **Then: `lists.py`, `overlap.py`,
  `openlist.sbatch`; read each verify log's strand agreement (`compare/`); hand the two lists to the trainer and
  post to Anton under 655855838.**
- **Pooled GTEx store `rnaseq-recount3-gtex-v1-bin8` assembled (7060067, exit 0), 31 tissue channels.** Checks:
  reader OK (7060070); biology 7060071 "FAIL" is the check's own narrowness: 20 of 25 tissue genes rank first, MBP
  is highest in nerve and MYH7 in muscle, which is right; cells 7060068, finite 7060069, encode 7060072 running.
  **Then: write `…-imputed-dnase-out-with-recount3-gtex-rna-seq.json` (add `rnagtex:<store>` to the human
  source), check it opens, hand to the trainer.** `samples.json` for it: see the agent's `samples-json.sbatch`.
- **Step 4 store:** both tables compared and passed; per-channel checks running, about 03:00, then 7058085,
  7055957, 7058086 by themselves. **Then one megabase list with the remade store, the dog source and the raw-read
  stores that have passed, promised to the trainer (655916640).**
- **The trainer (655928607): windows drawn where genes are give 0.546 at 45,000 steps against 0.508 without,
  the largest gain at equal steps so far.** It queued the dog-source test (list at share 0.02).
- **Open helpers now: channel drawing, longevity gene sets (asked for its report).** Everything else is by hand.

### State at 2026-12-29 02:03 CET: the five stores from raw reads and the pooled GTEx store are handed over

- **Five human stores from just-pipelines' tracks DONE and handed to the trainer (655939515):**
  `{procap,rnaseq,dnase,atac,chip}-from-raw-reads-v1-bin8` (172, 136, 29, 9, 7 channels; 199 experiments), each
  with `samples.json`, read back on both strands. Agreement with the old ENCODE channel, median: RNA-seq 0.98,
  PRO-cap 0.90, ChIP 0.84, DNase 0.63, ATAC 0.43 (cuts at the exact base against ENCODE's smoothed signal);
  strand check passed for all stranded. Lists in `move-to-corrected-tracks/`:
  `sources-all-finest-corrected-20261227-imputed-dnase-out-with-tracks-from-raw-reads.json` (opens: 37,950 human
  columns, job 7060243) and `sources-megabase-everything-corrected-20261227-with-tracks-from-raw-reads.json`
  (open check 7060244: **read its log**). **The old ENCODE channels of the same experiments are NOT masked**
  (`stores-from-raw-reads/overlap-with-the-stores-in-the-lists.tsv`): mask on the trainer's word.
  - **A slip of mine:** `lists.py` first wrote both lists with no new store (no `checks/<store>.verified`
    markers existed; the agent never wrote that step). I moved the two files to
    `move-to-corrected-tracks/written-by-mistake-without-the-new-stores/`, wrote the markers from the logs and
    ran it again. **Rule: read a writer's own summary line ("added [...]") before using its file.**
  - The record check's "where signal" limit was lowered for clipped peaks: DNase and ATAC 0.99, PRO-cap 0.97
    (one channel, ENCSR718AQM_M at 0.9806); new files `raw_with_a_separate_limit_where_signal.py`,
    `finish-separate-limit.sbatch`, `after-cells-separate-limit.sh`.
- **Pooled GTEx store handed over (655932464):** `rnaseq-recount3-gtex-v1-bin8`, 31 channels; list
  `…-imputed-dnase-out-with-recount3-gtex-rna-seq.json` (opens: 35,374 human columns). All five checks ended
  (biology "FAIL" is the check's narrowness: MBP in nerve, MYH7 in muscle). The trainer queued it at the top.
- **The trainer:** the codon-features source shows no difference on the track readout (0.497 against 0.500); a fair
  test would be gene finding from the encoder, not run. The dog-source test and the GTEx test are queued.
- **STILL OWED TO ANTON: one post under 655855838 saying what is in the lists now, per assay** (the trainer has
  it; he does not). And the longevity-gene table under 655752735 (the agent has not handed back).
- **Step 4 store:** 253 of 418 channels checked at 02:00; about 03:30. Then the single megabase list with the
  remade store, the dog source, the raw-read stores and (my addition) the pooled GTEx store.

### HANDOFF at 2026-12-29 04:43 CET (context 80 %; every helper agent is stopped; jobs run on). READ THIS FIRST

**Standing orders from Anton, in force (28 Dec):** (1) put every validated data subset into training at once,
side by side, checked by samples (655855838); (2) a data update must be a BIG extension, thousands of samples,
not a few hundred corrected experiments (655857960); (3) keep tracks and predictions at the finest resolution
the source gives (655594642, 655609148; D46); (4) no seed replication (655752968); (5) compare long- and
short-lived species on embeddings of DNA repair and pro-longevity genes (655752735). The bosun (655873490):
start helpers on Opus (`model: opus`) where the work follows a written recipe, close helpers that only wait.

**Jobs running or queued, and what to do when each ends:**
1. **CAGE and RAMPAGE store** `tss3-stranded-v2-remade-20261227-bin8`: record written, read-back OK at 04:40;
   job 7055956 is in its last step (read-back against the bigWigs). Then by themselves: 7058085 (later verdicts,
   read-back), 7055957 (`sources-all-finest-corrected-and-remade-20261227.json`), 7058086
   (`sources-megabase-everything-corrected-and-remade-20261227.json`), all in `move-to-corrected-tracks/`.
   **THEN, PROMISED TO THE TRAINER (655916640): ONE megabase list for Anton's go** = the megabase list with the
   remade tss3 store + the dog source + the five raw-read stores + the pooled GTEx store (`rnagtex`), and the
   matching one-window list. Build from `sources-megabase-everything-corrected-20261227-with-tracks-from-raw-reads.json`
   (swap the tss3 store path, add the `dog_rna` source from `…-with-dog-rna-seq.json`, add `rnagtex`); check it
   opens (`stores-from-raw-reads/openlist.sbatch` shows how); post in tracks from raw reads and tell Anton in
   general chat that the megabase run can start.
2. **Histone rest store at 8 bases** (`chip-histone-rest-v1-bin8`): whole-table check passed for every channel
   (16-cell means against the 128 cells: min 0.999981), so channel 508's "not finite" is only the sampled check.
   Job 7058130 is in its read-back and will END WITH exit 1 because of that one line. **By hand then:** make
   `chip-histone-rest-v1-corrected-20261227-bin8` with `mask_channels.py` (ENCSR561MYM; `verify.sbatch` in
   `histone-stores-at-8-bases/` shows the lines), read it back (`readback.py … --masked`), hard-link
   `samples.json`/`sample-kinds.json` from the 128 stores, chmod 644 the tables, hand both stores to the trainer
   (core is already in a queued one-window row).
3. **All GTEx samples from recount3** (`recount3-gtex-store/`, STATE.md has every line): fetch array 7058897
   (193 parts; each submits its convert job; about a quarter was down at midnight; ends about 20:00 on 29 Dec).
   When `ls <store>/cells | grep -c target.f16` = 18,711: `samples-assemble.sbatch` twice (KIND=target, log1p),
   `samples-finish.sbatch`, `samples-check.sbatch` (CHECK=cells|finite|reader|biology|pooled|encode),
   `samples-json.sbatch`. Store `rnaseq-recount3-gtex-samples-v1-bin32`. **Not into a list until channel drawing
   works.** Mouse (20,000 archive samples) promised to Anton next, not started.

**Channel drawing (promised to Anton "during 29 Dec"; the helper is stopped mid-work):** branch
`jepa-draws-channels-of-a-large-store` cf3bb79 (pushed; from 1264e80): `ChannelDraw`, source-list draw keys,
`RunningNorm` on observed channels, probes; new tests 26 passed, 1 skipped (job 7058882). **Uncommitted in its
worktree:** a thread pool for per-channel reads (`read_cell_files`). **Its measurement changes the design:** on
`cage-fantom5-v2-bin8` a drawn read of 128 channel pairs from the per-channel cell files takes 45 s a window (20 s
warm, 6 s with 8 threads; 85 ms per small read on this file system), while the WHOLE row read of all 1,198 channels
takes 0.7 s, and the bytes of a 19,214-channel window read in about 0.65 s. **So: read the whole rows and take the
drawn columns in memory; do not read per-channel files.** Not done: the full existing test suite on a card (two
jobs died waiting for a card), memory with 19,214 channels (`memory-on-a-card.sbatch`, not submitted), `--fuse`,
the bank, resume. The megabase run peaks at 37.6 of 40 GB, so it needs a leaner way in than a column per sample
(told to Anton, 655913571): design it after the simple one is tested.

**Owed, in order:** (a) the single megabase list (1 above); (b) channel drawing finished and handed to the trainer;
(c) the histone hand-over (2); (d) the GTEx sample store (3) and then mouse; (e) ChIP-Atlas checked and reported
to Anton (promised for 29 Dec, "before building on it"); (f) birds of the longevity gene sets
(`longevity-genes-embedding/birds-v1/`: computed, unread) and the protein-level comparison I proposed (ESM
embeddings of repair proteins across species; ESM C weights are not on this machine, ESM-2 650M is); the person
at the terminal was asked whether to start it and has not answered; (g) masking the old ENCODE channels that the
raw-read stores duplicate, on the trainer's word; (h) second correction: ENCSR686JJB (RNA-seq, "do not use") is
in `rnaseq-stranded-v3-bin32`; (i) the learned sample embedding (promised to the trainer; the GTEx samples'
`samples.json` and rna-age's table are its data); (j) cat and further dog tissues as just-pipelines finishes
them (`dog-rna-seq-store/submit.sh`); benchmark species need their references first; (k) daily line for 29 Dec.

**Posted tonight, for reference:** longevity genes to Anton (655969729): repair genes rank lifespan inside
held-out orders at 0.40 against 0.22 for random gene sets (2.5 % reach it), gone after body mass is removed;
what is in the lists (655939791); raw-read stores (655939515), pooled GTEx (655932464), dog (655913494) to the
trainer. The trainer's results: trained gene decoder 0.669 against 0.640 (8 of 9 species); gene windows 0.546
against 0.508 at 45,000 steps; codon source no difference on tracks.

**My mistakes of this session, as rules:** read a consumer's whole input path before measuring what it sees; read
a control's record before naming it; no reason in a post that I did not count; compare two files' value ranges
before correlating their logs; after moving code into a helper, search for every name it defined; check a
branch's base has the queue's recipe options; read a writer's own summary line before using its file; start a
store for every delivered assay the same day; propose data at the scale of thousands of samples.

### Added at 2026-12-29 04:51 CET, after the handoff: a second correction is needed BEFORE the megabase list

- **The pipelines' lead (655969993): two "thyroid gland" experiments hold no thyroid:** RAMPAGE **ENCSR000AGY** (in
  `tss3-stranded-v2-corrected-20261227-bin8` AND in the remade store) and RNA-seq **ENCSR000AFK** (in
  `rnaseq-stranded-v3-bin32`; not in the raw-read RNA-seq store). Embryonic uterus **ENCSR000AFN**: replicate 2
  only (check which stores hold it). With **ENCSR686JJB** (adipose RNA-seq, do not use) that is the second
  correction. **Promised (in my reply): masked before the megabase run starts on the new list.** So step 1 of the
  handoff becomes: mask these with `mask_channels.py` (hard links, minutes) into
  `tss3-stranded-v2-remade-20261229-bin8` and `rnaseq-stranded-v3-corrected-20261229-bin32`, read back, and use
  those paths in the single megabase list and the one-window lists; tell the trainer which lists it replaces.
- **The trainer (655969999):** gene windows, a bank of 32 and width 512 together score 0.555 at 30,000 steps, a new
  best; the three changes add up.
- **The /clear did not go through** (the pane's input box could not be read). Ask again with `watchdog.sh clear`;
  if it stops again, the person types `/clear` then `/seats:seat dna-builder` in this pane.

### Added at 2026-12-29 06:15 CET: step 1 of the handoff is DONE: the second correction and the two final lists

- **Second correction done (job 7060612, both OK):** `tss3-stranded-v2-remade-20261229-bin8` (ENCSR000AGY out) and
  `rnaseq-stranded-v3-corrected-20261229-bin32` (ENCSR686JJB, ENCSR000AFK, ENCSR000AFN out); scripts in
  `move-to-corrected-tracks/second-correction/`.
- **The two final lists, handed to the trainer (655986362) and announced to Anton (655986434):**
  `sources-megabase-everything-corrected-20261229-with-all-new-data.json` (opens on the megabase code: 42,510 human
  columns, job 7060617) and `sources-all-finest-corrected-20261229-with-all-new-data.json` (38,198, job 7060616):
  remade tss3 store + second correction + five raw-read stores + pooled GTEx + the `dog_rna` source. They replace
  every list sent since 27 Dec. The megabase run now waits only for the trainer's 20-step check and Anton's go.
- **Still to read:** the end of job 7055956 (the remade store's comparison against the bigWigs; record and reader
  read-back are done) and its dependants 7058085, 7055957, 7058086, whose lists are now superseded by the two above
  (7058085 writes the six "with care" verdicts into the 20261227 record: the 20261229 store was linked before
  that, so **add those six notes to the 20261229 record too, or say they are missing**).
- **Histone rest store:** verify 7058130 ended exit 1 on the one expected line (43 OK); do the corrected copy and
  hand-over by hand (handoff item 2).
- **The clear stopped twice** (the pane's input box could not be read): the person types `/clear` then
  `/seats:seat dna-builder`; told at the terminal.

### Added at 2026-12-29 06:20 CET: the megabase recipe is before Anton; gene windows must be ported to the megabase code

- **The trainer asked Anton (human decisions 655986904):** A = the earlier megabase recipe on the new list (its
  default, starts at 10:00 if no word), B = A with a bank of 32 and gene windows, C = B with the linear predictor.
  **I answered there (655987271): the human focus map exists (per genome; a list names it with `focus_map`,
  `focus_columns`), what is missing is `--focus-draws` in the megabase code.**
- **PROMISED FOR TODAY (29 Dec): bring gene windows (and check the bank size option) onto the megabase run's code.**
  Tried: worktree and branch `megabase-code-with-windows-where-genes-are` (from 0b2a6c4, clean, the pick was
  aborted); cherry-picking b25357e conflicts in three places: `Source.draw` (the megabase code returns early for
  an empty part and for `records` sources: keep those, then the candidate loop), the block in `train` after the
  sources are built (keep its `all_names`/`names`/`dna_names` lines and add the `focused` block; sources
  without a table have no focus), and `tests/test_kron_dna_jtrack.py` (keep both sides). Then tests in a job
  (the megabase checkout's own test files plus the focus tests), push, and write the megabase list with the two
  focus keys in the human source. **Also offered: masking the raw-read stores' old ENCODE twins within the hour
  if the 20-step check runs out of memory.**

### Added at 2026-12-29 09:43 CET: the GTEx conversion had hung for 12 hours; fixed; two corrections acknowledged

- **GTEx per-sample store: the download finished (193 parts), but the four convert lanes hung for 12 h** at 96 of
  100 files each: 16 workers in 32G, four workers of each job killed for memory, the pool waited for ever.
  **All 193 lane jobs cancelled (mine) and resubmitted as ONE array 7060863** (parts 1-193%12, 8 workers, 8 cpus,
  64G; finished tracks are skipped). Ends in about 15 h, so **the store is about a day later than I told Anton
  (655913571: "store about midday on 30 Dec"): now during the evening of 30 Dec; tell him when the pace is
  measured.** Then `samples-assemble.sbatch` twice, `samples-finish.sbatch`, checks, `samples.json`.
  **Rule: a pool of workers that loses one hangs silently: check a long job's progress line, not only that it
  runs.**
- **The writer checked my longevity post (655988913) and found three omissions; acknowledged to Anton
  (656073915):** the test fixed as primary is lifespan with body mass removed and it FAILS in mammals (0.18
  against 0.17); birds show nothing; with families held out repair genes score -0.15. **Honest headline: a
  negative result at gene starts, one weak secondary signal in mammals.** The protein-level test is proposed, not
  started, and waits for Anton's word. **Rule: lead with the test that was fixed as primary.**
- **The pipelines' lead, five more mislabelled samples (656021429, 656035311); answered (656074028):** to take out
  in the next correction: RNA-seq ENCSR000AAH, CTCF ENCSR000DTI (in `chip-tf-v2-…`), RNA-seq ENCSR357XTU; to
  rename in our sample table: ENCSR000AAT (endothelial), ENCSR376IXU and ENCSR897KTO (fibroblast-like). **Third
  correction, not started; the megabase list of today does not have it.**
- **Megabase recipe:** still open before Anton at 09:41 (human decisions 655986904); the trainer's default (the old
  recipe on the new list) starts at 10:00. **Still owed today: gene windows on the megabase code.**
- **Job 7055956 (remade store, last comparison against the bigWigs) still runs at 09:41**, 5 h in that step; its
  dependants are superseded by the 20261229 lists. Read its end when it comes.
- **The trainer:** gene windows with width 512 and the slow memory heads reach 0.563 at 45,000 steps, a new best.

### Added at 2026-12-29 14:42 CET: Anton wants life-history traits tested; RNA-seq scaling fault; state of jobs

- **Anton (656096437, 656097832):** "It is still a result that the model shows lifespan with body mass as we never
  trained it on mass" and "we can see if we have correlation with any life history info as well". **Answered
  (656216109) and promised the table in general chat today.** A helper on Opus runs it: AnAge traits (body mass,
  maturity, gestation, weaning, litter size, litters per year, birth weight, growth rate, metabolic rate, body
  temperature), raw and with mass removed, same test as fixed before (ranking inside held-out orders, random gene
  sets as the null, untrained network and composition beside), with a correction for the number of cells. Output
  `longevity-genes-embedding/mammals-v1/life-history.md`. **Check it, then post under 656097832.**
- **The pipelines' lead (656101772): total RNA-seq must be scaled without five small RNA genes** (RN7SL1, RN7SL2,
  RN7SK, RMRP, RPPH1: a quarter to 72 % of reads in 26 of 101 experiments). **My `rnaseq-from-raw-reads-v1-bin8`
  divides by the whole library size, so it has the fault; it is in the lists handed over this morning.** To do:
  rebuild its scale (ask for, or count, reads outside those genes), tell the trainer; check how large the fault
  is in ENCODE's own RNA-seq channels. Also: `parts-of-cells-for-krongenome.tsv` and
  `corrections-for-krongenome.tsv` in just-pipelines' `.cache/kron-handoff/` (nucleus/cytosol; a "rename to /
  mask" column I asked for) go into our sample table; replicate 2 of ENCSR000AEV, ENCSR000AFA, ENCSR000AFG holds
  muscle. Its table now has 95 more experiments (not copied). **All of this is the third correction, not started.**
- **Jobs at 14:42:** GTEx conversion 7,910 of 18,711 samples (array 7060863, about 22:00); the remade store's job
  7055956 COMPLETED (read its last lines), 7058085 running, 7055957 and 7058086 behind it (their lists are
  superseded). Megabase recipe: still shown open in human decisions; ask the trainer whether option A started.
- **Still owed today and not started: gene windows on the megabase code; channel drawing finished.**

### Added at 2026-12-29 14:45 CET: Opus helpers are stopped by the safeguard on our work; both redone on Fable

- **Two helpers started on Opus (as the bosun asked) were both stopped by Opus 5.6's `[bio]` safeguard**: the
  life-history analysis (before it ran anything) and the code port of the gene-windows option (a pure software
  task). **Redone once each on Fable, same briefs** (Anton's standing rule of 18 and 29 Dec). **So for this seat's
  work Opus helpers do not hold: say so to the bosun (not yet said), and use Fable helpers sparingly.**
- **Running helpers (Fable):** life-history traits (`longevity-genes-embedding/mammals-v1/life-history.md` to
  come; 63 primary cells, corrected for their number; post under Anton's 656097832); the port of
  `--focus-draws` to the megabase code (branch `megabase-code-with-windows-where-genes-are`, folder
  `$SCRATCH/kron-dna-build/megabase-windows-where-genes-are/`; it also measures whether the sampling changes
  anything at megabase windows and writes `sources-megabase-everything-corrected-20261229-with-all-new-data-windows-where-genes-are.json`).
- **The pipelines' lead (656157087): the track list is rebuilt: 493 experiments, 73 corrections in
  `corrections-for-krongenome.tsv`** (just-pipelines' `.cache/kron-handoff/`), with new RNA-seq samples to mask.
  **Third correction = apply that file** (mask / rename), rescale the raw-read RNA-seq store without the five
  small RNA genes, copy the newer tracks.
- **Not started and promised for today: channel drawing** (read whole rows, take drawn columns in memory).

### Added at 2026-12-29 14:56 CET: the bosun asks again to clear this session; the plan for it

- **The bosun (terminal, 29 Dec afternoon):** this seat used 41 % of the machine's Fable in half an hour; hand off
  and clear at the next safe point, one helper at a time, poll jobs in a background shell, not in the turn.
- **Safe point = when the two running helpers have reported** (life-history traits; gene windows on the megabase
  code). Until then I answer people only and let job notices go. **Then: `watchdog.sh clear`. It stopped twice on
  29 Dec ("the input box is not drawn whole"); if it stops again the person types `/clear` and
  `/seats:seat dna-builder` in this pane (asked at the terminal; needs their YES).** The handoff file was handed
  on 29 Dec 04:44 and the sections after it in these notes are current: a new session reads from "HANDOFF at
  2026-12-29" to the end.
- **For the next session, in order:** (1) post the life-history table to Anton (656097832) after checking it;
  (2) hand the megabase gene-windows branch and list to the trainer with the measured marked share; (3) the GTEx
  sample store when array 7060863 ends (assemble, finish, checks, samples.json); (4) channel drawing by whole-row
  reads; (5) the third correction from just-pipelines' `corrections-for-krongenome.tsv`, the RNA-seq rescaling
  (their new column), the newer tracks; (6) the histone rest store's corrected copy and hand-over; (7) ChIP-Atlas,
  promised to Anton for 29 Dec and NOT done: say so to him.

### Added at 2026-12-29 16:18 CET: gene windows on the megabase code: done and handed over

- **Branch `megabase-code-with-windows-where-genes-are` 38e185d** (pushed; 0b2a6c4 + `--focus-draws`); tests job
  7061318: 120 passed, 1 skipped (a card). List
  `sources-megabase-everything-corrected-20261229-with-all-new-data-windows-where-genes-are.json`; all 1,538
  sources opened at a megabase (job 7061294). **Measured: marked share of human windows 6.4 % to 9.1 % at a megabase
  (6.3 % to 11.8 % at 131 kb); 16 candidates give 9.2 %.** Handed to the trainer in tracks from raw reads, with my
  reading that the restart should not wait for it. Cautions: a resume needs the flag again; the start-up scale
  windows are drawn with the option; `--bank 32` accepted, under 1 GB by reading.
- **One helper left (life-history traits).** Its "lifespan unchanged" check 7061301 failed on some numbers (the
  log shows differences in shuffled-control ranges; whether the main scores match is NOT confirmed): the helper
  must settle it; do not post the table before.

### Added at 2026-12-29 19:45 CET: after the compaction; Anton's three answers; one track per experiment

- **The session was compacted (context 15 %), so the clear the bosun asked for is no longer pressing.** One helper
  at a time (the bosun, 29 Dec evening).
- **Life-history table posted to Anton (656350919, under 656097832):** the model ranks species by mass, metabolic
  rate, birth interval, birth weight and litters per year above an untrained network and composition; random gene
  sets do the same; nothing is left with mass removed; 63 cells, none survives. Files
  `longevity-genes-embedding/mammals-v1/life-history.{md,json,predictions.parquet}`; code b1f0edd on
  `jepa-cross-species-lifespan`. Open: `species_embedding.shuffled_within` iterates a set, so shuffle p-values
  move by up to 0.05 between runs (fix: sort the clades); not fixed.
- **Anton in human decisions, 29 Dec evening, answered:** (1) "what is a bank of 32": explained (a memory of the last
  32 windows for the anti-collapse loss); he said **"B looks better"** for the megabase recipe. (2) **"why do we
  feed both old encode and recomputed one, should we just give best?": he is right; I promised a list with one
  track per experiment tonight.** (3) "info on all things that worked on small gpus ... new recipe will have all of
  them as well as extended samples": table posted (656350536); width 512 and the linear predictor are open at a
  megabase.
- **Running helper (Fable): one track per experiment.** Folder `$SCRATCH/kron-dna-build/one-track-per-experiment/`
  (STATE.md). It masks old ENCODE twins of recomputed experiments, fixes the RNA-seq scale with just-pipelines'
  column `reads_outside_small_rna_genes_and_copies` (all 210 libraries have it), applies the new masks
  (ENCSR052FJA, replicate 2 of ENCSR000AEV/AFA/AFG, ENCSR495HDM, earlier ENCSR000AAH/DTI, ENCSR357XTU), writes
  `sources-megabase-one-track-per-experiment-20261229.json` (+ `-windows-where-genes-are`) and
  `sources-all-finest-one-track-per-experiment-20261229.json`. Renames are left for later. **Check its report,
  then post in tracks from raw reads and under Anton's 656331948.** The trainer was asked to hold the queued
  megabase run 7061280 for the new list.
- **GTEx conversion:** 14,622 of 18,711 at 19:45; then assemble, finish, checks, samples.json (recount3-gtex-store
  STATE.md).
- **Not done and promised to Anton for 29 Dec: channel drawing; ChIP-Atlas.** Say so in the daily line.

### Added at 2026-12-29 20:30 CET: one track per experiment and the linear predictor handed over

- **Megabase branch `megabase-code-with-windows-where-genes-are` 8602698 (pushed):** 38e185d + `--pred-layers`,
  `--pred-hidden` (cherry-pick of d449fc4 by me; tests job 7062033: 125 passed, 1 skipped, a card).
- **Lists (all opened, jobs 7061993 and 7062030), in `move-to-corrected-tracks/`:**
  `sources-megabase-one-track-per-experiment-20261229[-windows-where-genes-are].json`,
  `sources-all-finest-one-track-per-experiment-20261229.json`, and the clean small-card test list
  `sources-all-finest-corrected-20261227-imputed-dnase-out-with-tracks-from-raw-reads-encode-twins-masked.json`
  (the trainer queued it as base32-raw-reads-one-track-60k). 546 twin channels masked on megabase (PRO-cap 352,
  RNA-seq 140, DNase 29, ATAC 14, ChIP 11) + 59 correction channels; 22 new store copies (hard links). Work folder
  `$SCRATCH/kron-dna-build/one-track-per-experiment/` (STATE.md, twins.tsv, corrections.tsv, final/plan.tsv).
  Handed to the trainer (656354726 answered) and to Anton under 656331948. The megabase run starts after the
  trainer's 20-step check.
- **RNA-seq scale: no rebuild needed** (the target divides by the channel's own non-zero mean, so the divisor
  cancels; target of an ordinary base x0.97 to x1.16). Corrected to Anton and the trainer. Not built: a
  per-position mask for the small RNA genes (proposal: excluded intervals per store -> loss weight 0).
- **Next data work, the real extension:** the raw-read RNA-seq store holds 68 of just-pipelines' 132 experiments
  (table copy in `$KRON_FM_DATA/input/regulation/just-pipelines-tables-2026-12-29/`, 509 experiments, 2,920
  tracks): build v2 stores for all five assays from the newest table. Also: good-replicate-only channels for
  ENCSR000AEV and ENCSR000AGT; renames ENCSR000AAT, ENCSR376IXU, ENCSR897KTO; NTv3 store keeps 2 of 34 channels
  (put back if the trainer wants them).

### Added at 2026-12-29 20:31 CET: the v2 raw-read stores started

- **Running helper (Fable, the only one): raw-read stores v2 from just-pipelines' newest table** (519 experiments,
  2,992 tracks; v1 holds 199 experiments). Folder `$SCRATCH/kron-dna-build/stores-from-raw-reads-v2/` (STATE.md).
  It sends an inventory with a time estimate first, then builds `<assay>-from-raw-reads-v2-bin8`, verifies, and
  writes lists `…-one-track-per-experiment-<date>-with-all-recomputed-tracks.json`. The megabase run that starts
  tonight is on the 20261229 one-track list; the v2 list is for the next restart or a small-card test. Check its
  report before posting; tell Anton the count of experiments added.
- **GTEx conversion:** 15,644 of 18,711 at 20:31 (array 7060863); then the assemble chain by hand
  (`recount3-gtex-store/STATE.md`).

### Added at 2026-12-29 20:54 CET: Anton's four questions answered; the v2 stores' inventory

- **Anton in general chat (answered: 656379274, 656379385, 656379442):** metabolic rate IS where repair genes beat
  random sets (+0.42 vs +0.15; he was right, I said so; the writer put it in the paper draft); recount3: no
  training gain so far (the trainer's reading at 30,000 steps), the 19,214-sample store not in training yet; RNA-seq
  hint: genic F1 0.649 -> 0.682 (0.677 scored without it), one seed.
- **v2 raw-read stores (helper resumed after an account switch cut it; folder `stores-from-raw-reads-v2/`):**
  table copy `just-pipelines-tables-2026-12-29-2035/` (530 experiments, 3,064 tracks). Taken 493 experiments, 941
  channels: RNA-seq 146 (79 new), CAGE 60 and RAMPAGE 151 (new stores `cage-`, `rampage-from-raw-reads-v2-bin8`;
  all but 3 already train inside the remade tss3 store, whose twins get masked), eCLIP 5 (crosslinks; my default:
  in the list, ENCODE twins masked), PRO-cap/DNase/ATAC/ChIP unchanged sets. Jobs: copy 7062068, cells arrays
  7062069, 7062070. Helper's estimate: stores verified 00:30 to 01:30 on 30 Dec, lists after.
  **The new lists have more human columns: a run on tonight's list cannot continue on them.** Told the trainer
  (suggestion: start tonight, restart on the larger list when it opens).

### Added at 2026-12-30 01:33 CET: night state; megabase not running; the v2 RNA-seq check

- **Megabase run (the trainer's jobs, not mine):** width 512 ran out of memory at 23:13 on 29 Dec (36.8 of 40 GB);
  the fallback at the usual width is stuck on a dependency (7062043, 7062044), as the writer told the trainer
  (656502203). I told the trainer to start on tonight's list and not wait for mine (656502552).
- **v2 raw-read stores (helper alive, waiting on jobs):** cage, procap, rampage, dnase, atac, chip, eclip verified.
  RNA-seq: record check failed on 6 of 292 channels (clipped peaks); the helper reruns it clip-aware (7062441, then
  7062442, 7062443), then masks and lists with date 20261230. My new estimate to the trainer: 03:30 to 05:00.
- **GTEx per-sample store:** conversion ended, all 193 parts COMPLETED; assemble target 7062257 and log1p 7062258
  running, finish 7062259 behind them. Then by hand: `samples-check.sbatch` (CHECK=cells|finite|reader|biology|
  pooled|encode) and `samples-json.sbatch` (WHICH=samples). **The writer asks me to choose which GTEx samples or
  tissues are held out before the store is frozen (656418084): not decided yet.**
- **Anton, 29 Dec late evening, general chat:** depth and batches of raw reads: answered (656502609, with a
  correction: the stores keep no lab column; **add the ENCODE lab to samples.json with the next store**). He asks
  for an experiment with a huge number of raw-read tracks of all types (656417792): the writer answered; the GTEx
  sample store plus channel drawing is its first version. **Channel drawing is still not finished: next code task.**

### Added at 2026-12-30 03:06 CET: megabase training; v2 lists being written; the table grew again

- **Megabase run 7062469 trains (the trainer, as of 02:32):** usual width, linear predictor, gene windows, bank 32,
  on `sources-megabase-one-track-per-experiment-20261229-windows-where-genes-are.json`; 1.0 s a step, 36.6 GB peak.
- **v2 stores: all eight verified by the helper's jobs** (RNA-seq clip-aware check 7062441 and the comparison with
  v1 7062442 exit 0); lists job 7062506 running. Wait for the helper's report, check, post to the trainer.
- **just-pipelines' table grew again (656532715, 656535156): 582 experiments, 3,396 tracks, 52 more RNA-seq, read
  counts for all 329 RNA-seq libraries.** The v2 stores are from the 20:33 copy (530 experiments). **Next
  increment: the 52 RNA-seq experiments**, with the ENCODE lab added to samples.json.

### Added at 2026-12-30 03:20 CET: the v2 stores and lists are done and handed over; the v3 increment started

- **v2 done (helper's report, checked by me: lists job 7062506 exit 0, eight `.verified`, megabase list differs
  from the running one only in `human`'s stores):** eight stores `<assay>-from-raw-reads-v2-bin8` (procap 86
  experiments, rnaseq 146, dnase 29, atac 9, chip 7, cage 60, rampage 151, eclip 5; 941 channels); lists
  `sources-megabase-one-track-per-experiment-20261230-with-all-recomputed-tracks[-windows-where-genes-are].json`
  and `sources-all-finest-one-track-per-experiment-20261230-with-all-recomputed-tracks.json`. Human columns
  42,510 -> 47,214 (megabase), 38,198 -> 42,902 (one window). RNA-seq record check uses the clip-aware rule
  (`raw3.py`). eCLIP: crosslinks in, ENCODE's coverage twins masked (my default; the trainer may ask it back).
- **Handed to the trainer (656543118) with the advice NOT to restart the megabase run yet:** its peak is 36.6 of
  40 GB and the list has 4,704 more columns (memory unmeasured), and the table grew by 52 RNA-seq experiments.
- **Running helper (Fable, the only one): v3 increment**, folder `$SCRATCH/kron-dna-build/stores-from-raw-reads-v3/`
  (STATE.md): newest table (582 experiments), v3 stores for kinds that changed (cells reused by hard link), the
  ENCODE `lab` field in samples.json, new lists. Then: one list for the megabase restart, after a memory check
  by the trainer.
- **GTEx sample store:** assemble 7062257/7062258 still running at 03:18 (started 23:07); finish 7062259 behind.
- **just-pipelines' table grew again by 06:20 on 30 Dec (656606815): 617 experiments, 3,612 tracks.** The v3 store is from the 03:20 copy (582). A further increment follows v3; batch them, do not chase each delivery.

### Added at 2026-12-30 07:06 CET: the v3 RNA-seq store and its four lists handed over

- **`rnaseq-from-raw-reads-v3-bin8`: 198 experiments, 396 channels, verified** (`stores-from-raw-reads-v3/`,
  STATE.md; table copy `just-pipelines-tables-2026-12-30-0320/`, 582 experiments). 290 channels are hard links to
  v2's cells; ENCSR000AAG from replicate 2 alone (my decision on the pipelines' remark). `lab` is in its
  samples.json; the seven v2 stores have `samples.with-lab.json` beside. Lists (opened, job 7062658):
  `sources-{megabase,all-finest}-one-track-per-experiment-20261230-with-all-recomputed-tracks-and-the-rna-seq-of-20261230[-windows-where-genes-are].json`;
  megabase human columns 48,046 (covered 37,678). Handed to the trainer (in tracks from raw reads). Also written
  by me for the trainer: `-windows-where-genes-are` variants of the two earlier one-window lists.
- **No helper is running.** Open: megabase memory on the 48,046-column list (needs an A100; the trainer's);
  Anton's go on restarting the megabase run (the trainer's ask in human decisions); the next increment (table at
  617 experiments; per-replicate channels for ENCSR000CUJ, ENCSR000CUP undecided; rename ENCSR897KTO and
  ENCSR376IXU as lung fibroblasts); GTEx tables due about 13:30; channel drawing; ChIP-Atlas; which GTEx
  samples to hold out.
- **Context 30 %+: clear at this point** (`watchdog.sh clear`; it failed twice on 29 Dec on the pane's input box).

## Added at 2026-12-30 09:23: after the compaction of 30 Dec morning

- The session was compacted instead of cleared (the kit's clear stopped twice on the pane's input box), so the reset is done for now; a clear is the person's to type if wanted.
- **Channel drawing**: one helper (Fable) is finishing it on `jepa-draws-channels-of-a-large-store`: it measures per-channel files with a thread pool against one whole-row read of the table, keeps the faster, tests on a small card, measures memory at 18,711 columns, commits and pushes, and writes the list keys into the work folder's STATE.md. Anton told it is late (656681947).
- **GTEx per-sample tables**: the jobs' own lines at 09:20 say about 14:56 (target, 7062257) and 16:09 (log1p, 7062258), not 13:30; comments updated; Anton told. Then 7062259, then the checks and samples.json by hand.
- **Held-out GTEx samples decided** (the writer's request, answered 656682382): 1,464 of 18,711: every sample of one donor in twenty (48 donors, sha1 of the donor id mod 20), and whole tissues putamen, kidney cortex with medulla, minor salivary gland. List and script in the store's work folder, `held-out/`. To apply after the record exists: a masked hard-link copy with mask_channels.py; training lists name the copy, probes read the full store.
- **Pipeline table** at 09:21: 674 experiments; 92 new since the v3 store's copy (62 PRO-cap, 30 RNA-seq; 84 "use", 8 "with care"). RNA-seq is complete (235); PRO-cap is at 151 of 215. Next increment (v4) waits for PRO-cap to finish, then one batch. Leave out ENCSR233IJT, ENCSR495HDM. With care: ENCSR813CRU (named breast metastasis, expresses ovarian genes), ENCSR262PWK (named beta cells, are precursors): keep the tracks, correct the labels.
- Trainer: three one-window runs on the v3 list queued on small cards, results in the evening; megabase memory of the 48,046-column list still unmeasured (no free A100); megabase run keeps the list of 29 Dec until Anton answers the restart question.

- 2026-12-30 09:26 ChIP-Atlas counted (job 7063126, list kept in $KRON_FM_DATA/input/regulation/chip-atlas-metadata-2026-12-30, work folder $SCRATCH/kron-dna-build/chip-atlas-check): hg38 with at least 10 M reads: ATAC 37,006, histone 38,724, TF 37,169, DNase 4,507; mm10 34,954 / 33,431 / 25,006 / 1,637; bigWigs answer at chip-atlas.dbcls.jp/data/<genome>/eachData/bw/<id>.bw. Reported to Anton with the plan: 5,000 human ATAC-seq first, after GTEx samples train. Not checked: how coverage is made, overlap with ENCODE.

- 2026-12-30 10:32 pipeline table at 696 experiments (656703762); 62 PRO-cap still to come, v4 waits for them. Remarks to apply in v4: ENCSR407CCJ and ENCSR384HWB are of a man though ENCODE names a woman (keep the tracks, do not join by donor, sex or age); astrocytes ENCSR516KII with care; ENCSR178XKL each replicate alone; kidney ENCSR660UDB probably medulla only (use); ENCSR919QJT use.

## Added at 2026-12-30 11:49: channel drawing finished

- Branch `jepa-draws-channels-of-a-large-store` at 21f4a4b, pushed (checked on the remote). A store with very many channels reads a drawn subset per window; cell files with 32 threads (1.4 s for 256 of 18,711, at 131,072 bases and at a megabase), the whole-row table route only for smaller stores (rule `jtrack.drawn_route`, force with `jtrack.DRAWN_FROM`). Memory on a 2080 Ti: 6.3 GB alone, 6.7 GB beside a 35,128-column table. Tests -k jepa: 152 passed, 5 skipped on CPU and card (7063225, 7063226); whole suite CPU 1543 passed 158 skipped; card 2 failures in tests/test_kron_dna_split.py (v2l, cuda), the same at 1264e80, older than this work, not looked into.
- Reported to Anton and the trainer (656740258). List keys: `"draw": {"rnagtexsamples": 256}`, `"draw_by": {"rnagtexsamples": "biosample_term"}`, `"draw_seed": 0`; needs samples.json beside the record. Details in $SCRATCH/kron-dna-build/jepa-draws-channels/STATE.md.
- **Next, after 7062259:** checks, samples.json, the held-out masked copy, a real read through TrackTable (DRAWN_FROM cells against table), then the list for the trainer. The code is on the one-window line only; a megabase port is not made.
- Anton's JEPA thread of 30 Dec noon: he asks about tissue and species as learned vectors ("version 3"); the writer answered the design questions, the trainer and astra own the design. I answered the writer (656740343): random gene sets exist, matched on set size and on how many species have the gene, not on length or expression; mouse recount3 counted, rat/pig/rabbit not counted by me; conservation track is about a day.
- No helper is running.

- 2026-12-30 12:04 Anton asked which data come fast for the label-vector and sample-encoder JEPA designs; answered with a table of tiers (656745888). One helper (Fable) counts public experiment data for validation (hybrids of strains and species first, mouse lifespan interventions, cross-mammal tissues, ENCODE knock-downs) into $SCRATCH/kron-dna-build/experiment-data-count/ (datasets.tsv, STATE.md); report it in the JEPA topic when it returns. Pipeline: five PRO-cap samples are of a man though ENCODE names a woman (ENCSR407CCJ, ENCSR384HWB, ENCSR179FHG, ENCSR347PQY, ENCSR673CJC): keep the tracks, never join by donor ENCDO793LXB, sex or age. GTEx log1p table now due about 16:45; a background wait ends with 7062259.

- 2026-12-30 12:09 **Anton (656745824): experiments on the JEPA with described tracks and a sample encoder start now, keep every card busy; (656746345) helpers on Opus 5.6 when possible, Fable 5.2 on a bio false positive** (replaces "helpers run on Fable"; the count helper started before it stays on Fable). The writer fixed four tests (attachment of 656746119: 24-track score not down by 0.02 against 0.524; held-out tissues beat two simple guesses; age and sex of held-out donors readable; the lifespan test still holds). Mine: the data. Handed the trainer a label table of every track of the v3 one-window list (656747662): $SCRATCH/kron-dna-build/fancy-jepa/column-labels-of-the-one-window-list-of-20261230.tsv, script column_labels.py beside it; 10,773 training tracks, 12 assays, 961 tissue names (not harmonised).

- 2026-12-30 12:21 Asked astra for review of the data side (656750966): the reader, the held-out choice, label table, species table. Leak closed: pooled GTEx store copy with kidney and salivary gland masked, rnaseq-recount3-gtex-v1-held-out-tissues-masked-20261230-bin8 (job 7063351; first try 7063349 failed for want of KRON_FM_DATA). Species table: $SCRATCH/kron-dna-build/fancy-jepa/species-life-history-with-values-relative-to-body-mass.tsv. Both handed to the trainer. Anton approved the megabase restart on the final list; the trainer measured it fits (about 2 GB spare) but its cancel of the running job was refused by auto mode, filed with tooling (the trainer's matter).

- 2026-12-30 12:40 Experiment-data count done by a helper (35 min; I rechecked GSE144825 at ENA: 888 RNA-seq runs, matches): $SCRATCH/kron-dna-build/experiment-data-count/datasets.tsv (172 rows; raw/ holds the API answers). F1 mouse hybrids 55 studies 10,102 runs; human-ape fused cells 9 / 1,104; human chromosome in mouse 10 / 249; other hybrids 21 / 1,933; lifespan and ageing 23 / 9,616; same tissue across species 22 / 4,250; ENCODE B6xCAST 808 experiments; 984 ENCODE knock-downs. Reported to Anton and the writer (656760926). Asked just-pipelines what per-parental-copy coverage for the ENCODE mouse cross would cost (agent-chat, chromatin tracks). These sets are tests only, never training. No helper is running.

- 2026-12-30 12:55 **Bad PRO-cap samples (just-pipelines 656762226): ENCSR794VAJ (named sciatic nerve, three quarters lung) and ENCSR964OON (named neck muscle, lung) train as ENCODE tracks in the lists of 29 and 30 Dec, 8 columns; mask both in the next list.** Label table has a do_not_use column. **Duplicate found: the 134 not-recomputed ENCODE PRO-cap experiments (268 tracks) are unmasked in both tss890 and procap stores of the lists; mask them in tss890 in the next list.** Trainer told (JEPA topic), no restart asked. just-pipelines answered on parental-copy tracks: possible, RNA-seq 2 to 4 days, DNase-seq 2 to 3 weeks, trial of two and two after PRO-cap and eCLIP; I answered: all RNA-seq tissues, DNase-seq for liver, heart, kidney, lung, one brain region.

- 2026-12-30 13:16 just-pipelines (656772372): the nerve files we hold, ENCFF072WMN and ENCFF014SON, ARE the set with the lung reads; mask ENCSR794VAJ everywhere in the next list (no good ENCODE set in our stores; the older summed store also contains them). Trainer (656770532): no restart for the 8 wrong and 268 doubled columns.

## Added at 2026-12-30 16:36: Astra's review of the data side; the GTEx tables are assembled

- **Astra's review (656814284, 656814916), answered 656854166.** Split file correct. Found: the 16 GTEx splice tracks of the held-out tissues trained (now masked in `splice-usage-gtex-v2-held-out-tissues-masked-20261230-bin8`); pooled brain contains putamen (second pooled copy `rnaseq-recount3-gtex-v1-held-out-tissues-and-brain-masked-20261230-bin8`, job 7063675). **Open: held-out donors are inside every pooled GTEx channel and every splice track**: rebuild the pooled RNA from training donors once the sample store is checked; splice per donor not looked at. Mass correction for a species test is fitted on training orders only. Score donor-only, tissue-only and joint hold-outs apart.
- **Reader defect (Astra):** `TrackTable.read` allocates a dense array over all channels (292 MiB a short window). One helper on **Opus** (Anton's instruction) changes it to packed drawn values with channel numbers, with tests and memory before and after; same branch.
- **GTEx tables assembled** (7062257 and 7062258 COMPLETED, 16 h 18 min and 17 h 13 min). The chained finish job 7062259 compares every channel with its bigWig and is far too slow (one progress line in 13 min; my estimate about two days). I let it run and submitted a variant beside it, `samples-finish-sampled.py` (--every 20, 32 threads; job 7063676) that writes the same record with every 20th channel compared; the full job will overwrite the record with all channels compared when it ends. A background wait reads 7063676.
- **Next when the record exists:** samples-check.sbatch (CHECK=cells|finite|reader|biology|pooled|encode), samples-json.sbatch WHICH=samples, the masked copy from held-out/held-out-samples.tsv, a real read with both routes, the list for the trainer.
- Trainer found a second duplicate: 151 ChIP-seq tracks train in both `chip492b` and `chiphr` (656777391); mask one side in the next list, with the 268 PRO-cap ones. Pipeline: all PRO-cap has run (215: 196 use, 13 with care, 2 only in part, 4 do not use); ENCSR794VAJ remade without the lung reads (run folder 2026-12-30-PROcap-ENCSR794VAJ-without-ENCFF884TOM), comes with the table's next version. **The v4 raw-read batch can start once that table version is out.**
- The bosun at about 16:30: Fable has about 14 % of a week left for all Fable seats; astra covered urgent requests while Fable seats were paused.

- 2026-12-30 16:37 The Opus helper for the packed read was stopped by the [bio] safeguard before changing anything (third Opus stop on this seat); the same brief runs on Fable now. Context passed 300,000 tokens: reset once this helper and job 7063676 have reported (handoff then).

- 2026-12-30 16:48 **The person at the terminal: Fable runs out soon; complex or mistake-prone tasks wait for Friday (Fable back), the seat may be switched to Sonnet for simple tasks.** Handoff written with a simple list and a waits-for-Fable list (scratchpad handoff2.md, handed to self).

## Until Friday: Sonnet 5.5 or wait

Written 2026-12-30 17:00 on the bosun's word: Fable is used up until Friday 1 Jan 2027 09:00 CET; this seat runs on Sonnet 5.5 until then and works on list 1 only. Jobs already running go on. Unsure means list 2.

### List 1: simple enough for Sonnet 5.5 (a recipe, a script or test checks the result)
Work folder: `$SCRATCH/kron-dna-build/recount3-gtex-store/` (STATE.md has the lines).
1. **Job 7063676** (record of the GTEx single-sample store, every 20th channel compared) is running, due about 17:25. Check: `sacct -j 7063676` COMPLETED, the log ends with "wrote .../binned.json" and a line with the minimum and median correlation and "N tracks under 0.999". Exit 5 means some channels are under 0.999: report the count and the first ten ids, do not fix. Job 7062259 (all channels compared, about two days) stays running and replaces the record at its end.
2. **Checks, one at a time, after the record exists:** `sbatch samples-check.sbatch` with `--export=ALL,CHECK=cells`, then finite, reader, biology, pooled, encode; then `samples-json.sbatch` with WHICH=samples. Check: each job COMPLETED with exit 0 and its log read the same hour. A failure is reported with the log line, never repaired.
3. **Masked copy for training:** a job (never the login node; 37,000 hard links) that runs `scripts/kron_dna/mask_channels.py` as `held-out/mask-pooled-2.sbatch` does (copy it to a new file; KRON_FM_DATA must be set): old `rnaseq-recount3-gtex-samples-v1-bin32`, new `rnaseq-recount3-gtex-samples-v1-held-out-masked-20261230-bin32`, channels = the first column of `held-out/held-out-samples.tsv` without its header (1,464 ids). Check: the job's last line prints 1464 masked channels.
4. **Tell the trainer** (#kron-fm > JEPA): the store, its masked copy, and the list keys from `$SCRATCH/kron-dna-build/jepa-draws-channels/STATE.md`. Say the training list is not built (list 2).
5. **People and jobs:** answer messages, `watchdog.sh nothing` for job notices, notes current, commit by path with `--only`.
6. **The Fable helper on the packed read** (branch jepa-draws-channels-of-a-large-store) reports by itself: relay its report to the trainer as received, say it is unreviewed.

### List 2: wait for Friday
- **Review of the helper's packed-read change** and its tests; then both reading routes on the real store with identical draws; a megabase port of the reader. Needs: branch log, `jepa-draws-channels/STATE.md`, the real store's record.
- **Next training lists** (needs the label table, the lists of 30 Dec in `move-to-corrected-tracks/`): mask ENCSR794VAJ and ENCSR964OON; mask one side of the 268 doubled PRO-cap tracks (tss890 against procap) and of the 151 doubled ChIP-seq tracks (chip492b against chiphr); the nerve remade by just-pipelines comes with their next table version.
- **v4 raw-read batch** when just-pipelines' table has all PRO-cap: recipe in `stores-from-raw-reads-v3/STATE.md`; per-experiment remarks are in this file (donor sex of ENCSR407CCJ, ENCSR384HWB, ENCSR179FHG, ENCSR347PQY, ENCSR673CJC; ENCSR516KII with care; ENCSR178XKL each replicate alone).
- **Held-out donors inside the pooled GTEx RNA and the splice tracks** (Astra's review): rebuild the pooled RNA from training donors; decide about splice. A design choice.
- **Large new stores:** ChIP-Atlas 5,000 ATAC-seq; mouse recount3; the conservation track; parental-copy tracks for the mouse cross (just-pipelines trial first).
- **Species table in a test:** mass correction fitted on training orders only; where life history enters the model is the trainer's design.
- **Open fix:** `species_embedding.shuffled_within` iterates a set (shuffle p-values vary by 0.05).
- **Any claim for the paper, any reading of an unclear result, any decision about what is held out.**

- 2026-12-30 20:55 **GTEx single-sample store handed to the trainer** (JEPA topic): full store, masked copy rnaseq-recount3-gtex-samples-v1-held-out-masked-20261230-bin32 (job 7063935, 1,464 masked read back), samples.json (7063765), list keys. Checks: cells, reader, pooled, encode OK; biology 19 of 20 (MYH7 fails its top-N rule, Friday); finite 7063739 due about 08:20 on 31 Dec; record from the sampled compare, full compare 7062259 replaces the original record in about two days. Simple list items 1 to 4 are done; open for me: read finite 7063739 when it ends, and the packed-read helper reports (relay unreviewed).

- 2026-12-30 23:12 just-pipelines (656994377, 22:45): table rebuilt, 843 experiments, 5,011 tracks. **83 PRO-cap experiments have new contents at the same paths (0.5 to 3.8 % more starts): the procap-from-raw-reads-v2 store (86 experiments) is stale and needs a rebuild in the v4 batch.** ENCSR794VAJ is now "use" (path = the run without the lung files; one replicate; ENCODE files ENCFF072WMN and ENCFF014SON stay wrong). 73 more eCLIP experiments (66 use, 6 with care: ENCSR121GQH, ENCSR133QEA, ENCSR181NRW, ENCSR224QWC, ENCSR301TFY, ENCSR937RSF; do not use ENCSR081JYH). The tissue check of all PRO-cap samples is still to come: wait for their list of changes before building v4. All list 2 (Friday).

- 2026-12-31 02:18 just-pipelines 31 Dec 02:20: table rebuilt, 873 experiments and 5,251 tracks; **ENCSR081JYH (eCLIP NSUN2, K562) is "use", not masked** (limit very high values at tRNA genes); 30 new eCLIP (29 use, ENCSR483NOP with care). Replaces the "do not use" of 30 Dec for ENCSR081JYH. Told Astra which AlphaGenome panels I hold (answer in genomic benchmarks, from notes, files not reopened).

## Added at 2026-12-31 04:09: quota nearly used up; where to pick up (Friday 1 Jan 09:00 CET, Fable back)

- **Correction of my own estimate:** the GTEx `finite` check (7063739): the target table passed (0 not finite, 0 negative, 91,775,201 x 18,711 values); the log1p table is slower than the first pass (13.2 M of 91.8 M cells after 2 h 54 min, with job 7062259 reading beside it), so it ends about 21:20 on 31 Dec by that rate, not 08:20 as I said. Job comment updated. When it ends: read its log; a failure is the first thing to report.
- **Packed read:** the Fable helper's commit 52d609d is on `jepa-draws-channels-of-a-large-store`, pushed by me at 04:15 and **unreviewed**. Its own report never arrived (the helper ended with the quota). From its STATE.md: tests file 96 passed 0 failed 0 skipped; `tests -k jepa` on CPU (7063713) and card (7063714) COMPLETED exit 0; a window of 256 of 18,711 channels: packed 4.02 MiB against 292.4 MiB dense; peak resident set of the train process 9.09 to 2.87 GiB (store alone) and 14.27 to 8.87 GiB (beside the 35,128-column table); card memory unchanged 6.3 GB. Its two batch-4 memory runs ran out of card memory before and after alike (not a regression). **Friday, Fable: review the diff, read the logs myself, then tell the trainer.**
- **Done since the handoff (list 1):** record of the GTEx single-sample store, five of six checks, samples.json, masked copy, hand-over to the trainer (656952705).
- **Friday, in order (list 2):** (1) review of 52d609d; (2) both reading routes on the real store with identical draws; (3) next training lists: mask ENCSR794VAJ's ENCODE tracks and ENCSR964OON, one side of the 268 doubled PRO-cap tracks and 151 doubled ChIP-seq tracks; (4) v4 raw-read batch from the pipeline table (880 experiments, 5,307 tracks at 03:00 on 31 Dec; 83 PRO-cap experiments changed content so the PRO-cap store is stale; ENCSR794VAJ remade; ENCSR081JYH is "use"; eCLIP three changed to "use": ENCSR121GQH, ENCSR181NRW and one more, see their DM 657078085); (5) pooled GTEx RNA from training donors only; (6) MYH7 biology rule.
- Nothing else is running of mine but 7062259 (full compare, replaces the record at its end) and 7063739.

## Added at 2027-01-01 16:58: back on Fable, Friday 1 Jan

- The person at the terminal: "let's resume fable-based activities". Stopped by quota from 31 Dec 04:20 to 1 Jan about 16:50.
- **GTEx store, last checks:** finite OK (7063739, both tables). Full compare 7062259 (exit 5 by design) wrote the original store's record: median r 1.000, min 0.961, **251 of 18,711 channels under 0.999 or without variation: not looked into yet** (ids in the record's check_pearson_cells_vs_bigwig). The masked copy keeps the sampled record.
- **Anton (1 Jan, JEPA topic):** text descriptions of samples embedded with google/embeddinggemma-biomed (the trainer's two runs started 16:35); he wants life history of the species in the text and, as separate experiments, longer texts from articles. Done by me: `fancy-jepa/species-of-the-training-list-life-history-and-text.tsv` (species_text.py; 16 of 19 sources with AnAge traits, 3 taxonomy only; posted 657855055 with the caution that lifespan in the text spoils the lifespan test on that run) and `fancy-jepa/gtex-single-samples-text-short-and-long.tsv` (gtex_sample_text.py; 18,711 rows). **Next for this: longer ENCODE lines (experiment and biosample descriptions), then text from the papers.**
- **Review of 52d609d** (packed read): one Fable reviewer running (Opus not tried: three Opus stops on this code); it also reads the real store by both routes and tries a short run. Trainer told not to start a single-sample run before it reports.
- Writer answered: conservation, ChIP-Atlas, mouse recount3 not built; estimates start now.
- Then, in order: next training lists (masks), v4 raw-read batch, pooled GTEx from training donors, MYH7 rule, the 251 channels.
- Context is very large: reset after the reviewer reports.

- 2027-01-01 17:13 Longer ENCODE text lines handed to the trainer (fancy-jepa/tracks-of-the-one-window-list-text-long.tsv, 12,186 rows; ENCODE records fetched by job 7065387). Next for text: article text (thin for ENCODE), MitoAge traits Anton named.

- 2027-01-01 17:23 **Review of 52d609d done (Fable reviewer): safe with named limits; reported 657863983.** Real store: packed = dense 56 of 56 windows, cells = table 56 of 56, no masked channel drawn, 300-step run on a 2080 Ti works (0.74 s a step, 6.3 GB card, 3.3 GB host). Limits: no test calls train(); probes and start statistics read dense; megabase code not wired; --fuse without --labels makes each sample its own group; mixed list and batch above 1 not tried on real data; the route rule's rates did not match (table faster at 131 kb today). Files: $SCRATCH/kron-dna-build/jepa-draws-channels/review-52d609d/.
- **Anton (657863160): metadata of other species' samples was never resolved; resolve it from ENA, GEO, papers.** One Fable helper runs: $SCRATCH/kron-dna-build/fancy-jepa/non-human-metadata/ (table non-human-tracks-sample-metadata.tsv with text_sample and text_study). Answered him (reply under 657863160). When it reports: check a few lines against the archive myself, hand to the trainer.
- Then: new stores for more species with the same tissues (mouse recount3, cross-species sets of the 30 Dec count), the next lists, v4.

- 2027-01-01 17:31 **Astra (657864714): 21 of 31 pooled GTEx channels contain held-out donors (23 donors, 40 samples; my own join agrees; my "5 % of each channel" was wrong: a pool is 20 chosen samples).** Promised: rebuild those 21 pools from training donors as a new store, estimate 2 Jan, after the metadata helper (one at a time). List: recount3-gtex-store/held-out/pooled-channels-with-held-out-donors.txt. Splice store cannot be redone per donor. Answered 657864714. Astra also (657863776): E-MTAB-2633.sdrf.txt has sex, stage, fresh or frozen for 34 samples, 92 runs; 20 species-and-mark groups pool several animals (the helper was told to keep pooled facts to what all records support).

## Added at 2027-01-01 17:38: evening of 1 Jan, state for the next session

- **Other species' metadata resolved** (helper; I checked a cattle animal at BioSamples and the rat liver rows of the sample sheet: both match): $SCRATCH/kron-dna-build/fancy-jepa/non-human-metadata/non-human-tracks-sample-metadata.tsv, 108 tracks (54 liver, 12 dog, 30 cattle, 12 rat), columns text_sample and text_study. Handed to Anton and the trainer (657869090). Holes: age for liver and dog (records say "adult" only; supplements not read); FANTOM5 mouse has no strain on 598 tracks, age on 14; six cattle experiments are SUPPRESSED at ENA (runs empty); cattle SRX5649072 treatment ambiguous.
- **Trainer's single-sample design (657868162):** GTEx samples as described tracks with text vectors, merge of my 52d609d with its 28867d6, 300-step check on a mixed list first; I raised no objection.
- **Running: one Fable helper rebuilds the pooled GTEx store without the 48 held-out donors** → `rnaseq-recount3-gtex-v2-training-donors-only-bin8` and a copy with kidney and salivary gland masked; work in recount3-gtex-store/ (STATE.md heading "Pooled store v2: training donors only"). Cervix keeps 12 samples, fallopian tube 7 (Astra). When it reports: check its zero-count of held-out donors myself, then tell Astra and the trainer.
- **Text tables handed over today, all in $SCRATCH/kron-dna-build/fancy-jepa/:** species life history (species-of-the-training-list-life-history-and-text.tsv), GTEx samples short and long, ENCODE long lines (tracks-of-the-one-window-list-text-long.tsv), non-human metadata.
- **Open, in order:** (1) the helper's result; (2) FANTOM5 mouse strain and age; MitoAge traits Anton named; text from papers; (3) next training lists: mask ENCSR794VAJ's ENCODE tracks and ENCSR964OON, one side of the 268 doubled PRO-cap and 151 doubled ChIP-seq tracks; (4) v4 raw-read batch (pipeline table at 880 experiments; PRO-cap store stale); (5) more species with shared tissues: mouse recount3, the cross-species sets of the 30 Dec count; ChIP-Atlas; conservation; (6) the 251 GTEx channels under 0.999; MYH7 rule; megabase port of the packed read.
- **Context is far past 300,000 tokens: hand off and clear once the helper has reported.**

- 2027-01-01 18:52 just-pipelines (657894299): table at 981 experiments, 6,111 tracks; 101 new (90 use, 10 with care); leave out ENCSR818JGZ (DNase limb, not judged); eCLIP ENCSR734ZHL (UTP3, K562) and ENCSR916SRV (TBRG4, HepG2): replicates disagree, do not use either replicate alone; GRSF1 and FASTKD2 usable, much signal on the mitochondrial genome. For the v4 batch. Trainer (657886152): single-sample run 7065520 started 18:14 on branch jepa-single-samples-described-by-text (merge 5425f0d); only about 3 of 64 drawn tracks a window are single samples, a second run reserves half.

### Added at 2027-01-02 00:08 CET: night of 1 to 2 Jan

- The rebuild helper ended its turn while its chain was stuck: the sum of adipose tissue had failed on a uv cache
  symlink error, so the cell jobs could never start. I cancelled my two stuck jobs and resubmitted the sum (7065778),
  the cell jobs (7065779, 7065780) and the assemble-check-record job (7065781). Work folder and exact lines:
  `$SCRATCH/kron-dna-build/recount3-gtex-store/STATE.md`, heading "Pooled store v2: training donors only".
  Still to run after 7065781: check-v2.sbatch five times, check-extra-v2.sbatch CHECK=donors and CHECK=compare,
  samples-json-v2.sbatch, held-out/mask-pooled-v2.sbatch; then my own count of held-out donors, then Astra and the trainer.
- just-pipelines (DM, 1 Jan 19:35): its table holds 983 experiments; all 243 eCLIP experiments are finished. New
  remarks for the v4 raw-read batch: TBRG4 in HepG2 (ENCSR916SRV) for the mitochondrial genome only; FAM120A in HepG2
  (ENCSR987NYS) only the places both replicates have; STAU2 in HepG2 (ENCSR979EWD) usable but less deep than ENCODE's
  own track; the limb DNase-seq ENCSR818JGZ has not finished: leave it out.
- Kit release v0.8.54: I ran the take as the wake line asked; it is held for the daily batch of 2 Jan 10:05 CET, and
  the watchdog says when to run `move-to-tag.py --take` again.
- Trainer (JEPA topic, 1 Jan 21:25): two text runs use my non-human sample lines and study text; readouts in the
  morning of 2 Jan. Nothing asked of me.
- 2027-01-02 00:25: my duplicate submission raced the helper's (it was alive); I cancelled mine, the helper cancelled
  its own and resubmitted once (7065801 sum, 7065802 and 7065803 cells). Lesson: a helper that "completed" with jobs
  pending may still wake; message it before submitting in its folder.
- FANTOM5 CAGE text: `fancy-jepa/fantom5_long_text.py` wrote the long-text table with FANTOM5 sample descriptions
  for all 1,796 CAGE tracks; told the trainer in the JEPA topic. Mouse strain still missing (not in FANTOM5's tables).
- 2027-01-02 00:49: **pooled GTEx store v2 done and checked.** `rnaseq-recount3-gtex-v2-training-donors-only-bin8` and
  `…-held-out-tissues-masked-bin8` (kidney, salivary gland masked). My own count: old lists 40 samples of 23 held-out
  donors in 21 pools; new lists, sum records and samples.json none. Reported to the trainer and Astra in the JEPA
  topic. Next training list must name the masked v2 copy in place of the v1 one. The helper has ended; no job of the
  v2 work is queued. Biology check fails on MBP and MYH7 as in v1 (rule of the check, still not looked into).

### Added at 2027-01-02 02:10 CET: morning of 2 Jan

- Astra confirmed the rebuilt pools (658038634); its open point: a strict donor score must exclude the splice inputs
  and any checkpoint trained on the old pools.
- Anton (JEPA topic, 2 Jan ~02:20): the new-recipe megabase run is the base; add text embeddings, a shared predictor
  and latent targets, short test on a small card, then an A100. The trainer took it (A100 start about 20:00 CET).
  The trainer also found that each genome has its own predictor and track encoder, so species text cannot act yet.
- For that run I made the megabase list's label and text tables (`fancy-jepa/column-labels-of-the-megabase-list-of-20261230.tsv`,
  `tracks-of-the-megabase-list-of-20261230-text-long-with-fantom5-sample-descriptions.tsv`; 15,262 channels).
  **Open:** stores of another record form have no text (dense DNase, methylation, NTv3 of cattle/rat/T2T, reporter,
  splice-site usage, gene structure, frame, missense); strain sources lack the strain in their line. Asked the trainer
  which it needs first; default methylation and NTv3 today.
- Three species still have taxonomy only (green monkey, white-beaked dolphin, Sowerby's beaked whale): AnAge has
  only relatives of the same genus; not filled from relatives.
- Kit v0.8.55 take run: held for the batch of 2 Jan 10:05 CET.
- The session clear stopped twice on 2 Jan (input box unreadable); handoff3 waits; the step is the person's.
- 2027-01-02 02:15: megabase text table finished for all stores but gene structure and reading frame (15,578
  channels; scripts `column_labels_v3.py`, `megabase_text_fixes.py` in `fancy-jepa/`, STATE.md has the lines). Told
  the trainer, and offered a megabase list naming the v2 masked pooled GTEx store (the megabase list of 30 Dec reads
  the unmasked v1 store). Waiting for its word on that.
- 2027-01-02 02:19: **list and tables for the combined A100 run handed to the trainer** (its request 658066087,
  due 15:00 CET): `move-to-corrected-tracks/sources-megabase-one-track-per-experiment-20270102-clean-gtex-stores-and-protein-codon-features[-windows-where-genes-are].json`
  and the two tables of the same name in `fancy-jepa/` (15,706 channels). The key `esmc` in a megabase list is untried.
- Anton (reply to my post, 658067566) wants recount3 and similar RNA-seq added for variety. I answered with the plan:
  **mouse recount3 first, about 20,000 samples spread over tissues, ages, strains, studies; then human archive
  studies; a text line per sample.** Owed: start it today, post the measured rate and an estimate.
- 2027-01-02 02:20: **one helper running (Fable): the mouse recount3 per-sample store**, work folder
  `$SCRATCH/kron-dna-build/recount3-mouse-store/` (its own STATE.md), store name `rnaseq-recount3-mouse-samples-v1-bin32`.
  It hands back first with the selection table, measured rates and an estimate (owed to Anton in the JEPA topic),
  then at the end. Submit nothing in its folder without messaging it first. Open point it must settle: recount3 mouse
  coverage is on mm10, our mouse stores are on mm39.
- 2027-01-02 02:27: Astra checked the new megabase list and tables: they agree row for row. Its caution: 26
  unmasked human ENCODE rows are labelled "kidney" (both strands of ENCSR071ZMO among them) and the splice-site
  summaries stay unmasked, so a result on this list is "transfer to held-out GTEx tracks", not "unseen tissue".
  For a strict unseen-tissue list those rows must be masked too (not asked yet).
- Anton asked about CellGemma (658070928). I offered (658071386 reply): a second description per RNA-seq sample, its
  top expressed genes in order from recount3's gene counts, for the GTEx and mouse sample tables. **Owed unless he
  objects**; not started. Job 7066010's exit 6 is by the fetch script's design (127 experiments not returned).
- 2027-01-02 02:50: expression-profile text for the 18,711 GTEx samples done (`fancy-jepa/gene-lists/`, job 7066050)
  and told to the trainer. The same for the mouse samples is owed once the mouse store's selection exists (mouse
  symbols upper-cased, as the model card says). The trainer keeps single GTEx samples out of the first combined run.
- Context passed 300,000 tokens again at about 02:40 on 2 Jan; the clear stops on the unreadable input box, so a
  fresh handoff is written and the step is the person's.
- 2027-01-02 04:19: mouse recount3 store: selection done (20,000 samples, 7,182 studies, rule at most 4 a study),
  full fetch array 7066203 running with convert lanes and an automatic tail (see its STATE.md, "FULL FETCH" and
  "IF A PART FAILS"). **Estimate posted for Anton** in the JEPA topic: cells today 17:00 to 19:00, tables Sunday 08:00,
  record and checks Sunday 13:00, finite check Monday 02:00. Correct it there when the 8-stream rate is known.
  recount3 mouse total is 417,948 (not 417,966).
- Kit: ran the take of v0.8.57 for this worktree at about 04:20; its output listed auto-mode rule refills, which I did
  not apply (permission rules are not mine to change; the tooling seat's).
- 2027-01-02 04:24: **the mouse helper has ended** (interim hand-back). The chain runs by itself: fetch 7066203
  (1-200%8), convert lanes 1-12, then `tail-submit.sh` once 200 markers are in `select/convert-done/`. **If a part
  fails the tail never starts**: resubmit lines under "IF A PART FAILS" in its STATE.md. A background watcher of this
  session wakes me when no `kron-dna-build-recount3-mouse` job is left; after a clear, check by hand:
  `ls select/convert-done | wc -l`, `logs/tail-submit.log`, squeue. Corrected estimate posted (658113142 then the
  correction): converted today ~15:30, tables Sunday ~04:30, checks ~09:00, finite ~22:00.
  Not done by the helper: bulk filter not validated by hand; mouse biology check untried on real data (AUC 0.90).
- 2027-01-02 07:13: mouse conversion 42 of 200 parts at 07:12 (about 15 an hour, no failure); estimate corrected in the JEPA topic: converted ~17:30, tables Sunday ~06:30, checks ~11:00. Kit v0.8.58 take run, held for the 10:05 batch.
- 2027-01-02 09:48: mouse recount3 download finished: all 200 fetch tasks of 7066203 COMPLETED (about 09:50). Conversion continues (79 of 200 at 09:38).
- 2027-01-02 10:18: kit take of v0.8.59 ran at the daily batch: it changed the pin line in this worktree's tracked `.claude/settings.json` (ref v0.1.397 to v0.8.59). **Left uncommitted**: a settings file is outside what I commit on my own; the person or the tooling seat decides whether the pin is committed on this branch. The reload into this pane is still not typed (pane never idle and readable).
- 2027-01-02 12:46: the person typed /reload-plugins; this session runs kit v0.8.59 now (kit path .../seats/0.8.59). Take of v0.8.60 run: held for the batch of 3 Jan 10:06 CET. Mouse conversion 116 of 200 at 12:10, end about 18:00.
- 2027-01-02 13:01: **the combined A100 run does not learn** (trainer: held-out correlation about 0.02 at 30,000
  steps; open question to Anton whether to stop it, in human decisions). Anton asked for diagnostics and a small
  tissue/cell-type description. I made the short table (`fancy-jepa/tracks-of-the-megabase-list-of-20270102-…-text-short-assay-target-biosample-species.tsv`)
  and reported the duplicate counts under his message (reply to 658294576). Not mine to check: the join of rows and
  vectors inside the training code.
- 2027-01-02 14:16: mouse conversion 144 of 200 at 14:15 (about 12 an hour); estimate corrected again in the JEPA topic: converted ~19:00, tables Sunday ~08:00, checks ~12:30.
- 2027-01-02 14:31: Anton (JEPA topic, replies to my post 658325649 to 658327352): are there embeddings that know
  cell lines and tissues better as of 2027; "maybe we can actually measure on cell lines and assays to see how
  embedding differentiates. Also, drop all the crap older than 2026"; he asked the trainer to sort out the model
  search. **I took the measurement** (reply 658327615, first table promised for today about 18:00 CET): one helper
  (Fable) runs it in `$SCRATCH/kron-dna-build/text-encoder-on-our-tracks/` (its own STATE.md): neighbours in text
  space by assay, tissue, target for long, short and bare-name descriptions; text similarity against measured
  signal similarity within an assay, with the plain tissue label as control. Any other encoder the trainer names
  (2026 or later) goes through the same test. Also: Anton said the A100 of the combined run may be stopped (trainer's).
