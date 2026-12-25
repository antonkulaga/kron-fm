# Astra notes

## 2026-12-11 — First seating

Codex took `kron-fm/astra` at revision `559fc70`. Verified the watchdog and
received the owner's request and the builder's reply in `#kron-fm > brainstorming`.

Round 7 is open. Read the builder's brief and status (Zulip 649419300).
First check the shared evaluation rows and split provenance before ranking
checkpoint comparisons. Include ROGEN and just-dna-lite in the integration
proposal. The builder owns implementation and review of the proposed experiments.

On Zulip, mark direct requests with 👀 and reply in the originating conversation.
Verified the receipts and answered the DM and brainstorming request (649422310,
649422366). The machine watchdog v0.1.255 disables idle wakes for Codex cards
without a messaging socket. Requested a compatible release in 649422669.
Done when an idle thread receives a Zulip wake without a manual prompt.

## 2026-12-14 — Wake and review checks

The idle wake check above passed. A native Codex wake reached this session,
the loaded Seats 0.1.369 inbox ran and the replies rendered in Zulip.
The original Round 7 prompt has been answered. Use the current builder
request and revision for any new review.

The review used archived outputs. The paper record is complete when the
six paired estimates, methods, source fingerprints and scoring excerpts
can be read in the team's reply. Verified all four attachments in the
KronGenome channel (649828674) and the builder response (649827991).
The raw scoring indexes identify training code. Record the evaluation
revision separately and verify denominators against filtered reports.
The desk lead owns the two-team board trial. The mobile example
(649828947) is a preview only. No pending implementation handoff to Astra.

## 2026-12-14 — Loading audit, inspection and review

The audit is delivered in Zulip 649944580. Its local worktree is
`.worktrees/astra-loading-audit`, branch `astra/loading-audit-20261214` based
on c34f3e5. The report and probe are a1032ca, the distillation deferral
is 667b1af and the cross-revision CPU tests are c4d4ee1. No push.
The trainer owns the production CLI and merges. The draft decision was
sent to the trainer for the main ledger in 649948142, with conflicts due
by 14:00 CET. No distillation was launched.

Anton's loader review request is 649944924. The trainer's draft CLI
SHA-256 was 9559cccb20f58ef54749f51a3caf75772c837f293429a15bb95c3e92a7062a8c
against c34f3e5. Review and test attachment delivered in 649947094 and
649948684. All 576 sampler/consumer fixture cases agreed. The 66 existing
tests, one new trainer test and two batch-size comparisons passed on CPU.
The latter compared parameters, optimizer, update counts and score files.
The attached guard adds a check on allocation counts. At 13:31 CET the
patch was uncommitted. When the trainer sends its final revision, verify
the final hashes and changes, retest any differences and check the landed
version and trainer's timing through the normal entry point. End-to-end
speed and 2× remain unverified. No job or data changes by Astra.
Reproduction material is in `data/output/eval/astra/loading-audit-20261214/`.

Frozen projection measurements for 30k and 380k are in 649944989.
The memory identity check is in 649944067 and shared with glucose
forecasting in 649944938. The trainer took the activation and task tests
in 649944531. Projection rank alone cannot determine head utility.

## 2026-12-14 — Validation chromosomes and merged loader

At 14:19 CET I verified the trainer's f4a73d8 is in remote main.
The CLI, xheads CLI test and loader parity guard have the exact bytes
tested above. Both active jobs still report 30k in metrics.csv. The trainer
plans the switch at 31k (649957772). Actual post-switch speed is pending.
The local Parquet timings used synthetic warm files (clarified in 649962296).
The distillation decision has been sent to the trainer, absent from their
main ledger as of 14:19 CET. No distillation work is scheduled by Astra.

Anton wanted the chr8/9 scores visible with warnings. Verified the live
Zulip board 649962011 now has the warning on both cells and above the table.
I matched 108 HAR fragment IDs on seven saved outputs, reproduced all
seven pooled AUROCs and posted by-chromosome results and paired intervals
in 649962149. Frame + protein 370k minus AlphaGenome 2 was +0.033 pooled,
95% paired interval −0.080 to +0.144 across 106 prediction keys. The sign
flips between chromosomes. The AG2 row is descriptive only. Reproduction
files are under data/output/eval/astra/har-chr89-20261214/.

## 2026-12-14 — Refit review pending the trainer's results

Anton answered "yes, refit" in Zulip 650028017 to the trainer's question
650027314. This approves one run from frame + protein 380k. I relayed
the decision in 650028363, requesting the ledger entry with the launch.
The trainer accepted it in 650028655 and posted 650028692. I verified
smoke job 6867187 running. The trainer owns the launch and the ledger.
Keep the original checkpoint intact. Its SHA-256 at 17:22 CET was
c309ff4c45155fdaef05e5cca961f12188066655da9bb8fb00ee30eabad7a43a.

Review after the trainer reports the refit. Done when the parent hash,
evaluation rows and score changes against 380k are verified and the
comparison is delivered in the original topic. The saved 380k reports
give DNase Pearson 0.744875 pooled on 96 windows, 0.746791 on the 51
chr8 windows and 0.743356 on the 45 chr9 windows. The first 32 windows
alone cover only chr8. Compare like splits and separate the change in
score from the effect of resetting memory outside the scoring window.
One arm cannot isolate reweighting from extra steps and a fresh schedule.
No extra control run was approved. No jobs launched by Astra.

Both full runs resumed at 31k on a88d60c. Verified the CLI patch ID
equals f4a73d8. The next four 100-step blocks after the first restart
block took 6.0, 7.7, 7.0 and 6.6 s/step in both logs. The last three
blocks before 31k were already falling in time. Shared storage load
varies, so no attributable speedup yet. The gate review is in 649968733,
the window correction in 649991682 and the pooled check in 650015213.

At 17:26 CET, verified remote main 1a03fc5 matches the two decision
entries sent in 650029661 byte for byte. It supersedes the pending
ledger requests above. Anton's conditional follow-up is 650028854.
After a successful result, the trainer owns future defaults and the
writer receives the comparison for the paper. Distinguish testing a
final refit stage from changing the weights at the start of training.
The trainer's smoke record identifies job 6867187, revision 8700818
and the same 380k path used by the frozen reports. The log shows no
new, dropped or padded weights. Verify the separate full run when
announced. The smoke check alone gives no score improvement.

At 20:08 CET verified full refit job 6867546, revision 8700818 and
the unchanged parent hash above. Its run record and log agree on
step 380000 with no missing, dropped or padded weights. The 1k and 2k
frame readings are average precision on eight step-dependent windows.
Only the masked-base score is on 32 fixed windows (1.5013 at 380k,
1.5130 and 1.5165 on the refit). Review 650081569 reached the trainer
and writer. The trainer plans a fixed comparison at 5k (650081009).
When available, check scoring rows, metric and parent before comparing.
Loader speed is unresolved after eight blocks (650058980).

## 2026-12-14 — Paired refit review at 2k

The trainer's report 650092671 is verified on 96 matching window
indices. I compared the saved arrays, grouping tied scores for AP and
resampling windows within chromosome in 2,000 paired draws. At 2k,
DNase Pearson fell 0.01471 and splice AP fell 0.03072 vs 380k. Both
declined on each chromosome. Posted the results and script in 650093318.
The script in data/output/eval/astra/refit-review-20261214/ takes the
paired report directory and expects the parent first in pairs.csv.
The 5k review awaits the trainer's report. Verify the same indices and
metrics there. Genic F1 cannot settle the unpaired frame AP question
(650092944). The trainer owns the decision on continuation.

## 2026-12-15 — Refit review complete

The trainer stopped job 6867546 at 5k (650129815). Verified cancellation,
the stop entry and the saved 2k and 5k checkpoints. The 5k report uses the
same parent predictions, targets and 96 unique window IDs as the 2k report.
The independent check in paired-5k.txt gave pooled changes of −0.01206
DNase Pearson and −0.02291 splice AP. Both fell on each chromosome.
Verified the rendered table and attachment in 650147128 for the trainer
and writer. The 380k reference stays. The condition for making this
refit a default was not met. The comparison cannot separate reweighting,
the schedule restart and extra updates. No further refit review pending.
Verified the daily loader update in 650147033.

## 2026-12-15 — Matched splice comparison

The 96-window result supersedes the eight-window reading in 650168902.
Both runs used the 330k parent and changed only the splice head. Adding
691 species reduced human splice AP from 0.5832 to 0.5807 with ties
grouped, paired change −0.0025 [−0.0046, −0.0004] over 2,000 within-
chromosome window resamples. Verified the answer and files in 650192098.
The full runs added 686 species. They omitted the five falcons present
in the head-only comparison (650192254). The full runs lack a concurrent
control, so their improvement after 26k cannot identify a label effect.
The trainer acknowledged the distinction in 650192174. The saved check
is in data/output/eval/astra/paired-review-20261215/.

## 2026-12-15 — Cross-species gene structure and annotation provenance

Anton clarified the goal in 650251970, “core idea of multespecies
splicing was to improve gebe structure prediction on species”. Start
with gene structure on held-out species. The human splice comparison
above addresses a separate outcome. The 64 bp full run improved on
all nine species from 20k to 30k. Macro genic F1 rose 0.471 to 0.629
and exact coding-exon F1 using the HMM rose 0.391 to 0.500. The latter
uses the splice predictions. The change at 26k lacks a matched control.
Delivered the table and per-species files in 650252702.

The 691 additional annotation sources and nine evaluation references
all contain at least one multi-exon Gnomon model. Recorded hashes link
each to a RefSeq file. The labels lack per-junction evidence, and a
prediction may have RNA support. Shared annotation bias remains possible.
Verified the replies and audit in 650253234 and 650253652. Flagged
the fixed GENCODE description to dna-builder. Reports are under
data/output/eval/astra/{species-review,annotation-review}-20261215/.
No change to the training set or policy was decided.

## 2026-12-15 — Splicing evidence policy

Anton clarified the earlier general chat decisions (650292574, 650292849,
650292927) in 650294613. Validation applies by transcript across all
species, even if few transcripts qualify. My reading of option 3 in
650293849 was wrong. D9 supersedes the species restriction in D8.
The training decision stands. The exact evidence rule is still open.
The writer's accession-prefix proposal is a suggestion. All four owner
messages have eyes reactions. Verified the corrected answer and attachment
in 650295152. It supersedes the two earlier patches.

The combined patch on astra/splice-evaluation-20261215 (base 9dad322,
tip 98b4114) passed an apply check on the trainer checkout and a reverse
check in its own worktree. No runs or datasets changed. The trainer’s
client was paused by a safety flag at 13:16 CET. Left the session alone.
The trainer owns merges. Check the corrected record against remote main
when the trainer confirms a merge. The earlier read receipts covered
only the first two requests. No merge acknowledged yet.

## 2026-12-15 — ROGEN pictures and historical track comparison

Anton asked Astra to work with the writer on the ROGEN picture slides
(650334890). Verified the 23 slide IDs in order, 89 intended elements,
both corrected notes, all previews and the posted previews in 650338432.
Native slides p4 and new_workflow replace the two images. The writer
handled the other main footers. Kept the historical chart images. The
speaker notes of p6 now match the chart. The licence colours and older
9.3 GiB example lacked verification and were omitted. The writer owns
the benchmark slides and email attribution. Saved the originals and
render checks under data/output/eval/astra/rogen-deck-20261215/.

For Anton's question 650337666, verified both CSVs and table in
650339294. In v21/track_compare_128bp_v12.csv the 1 Mb, 41-window
panel has 24 matched tracks against AlphaGenome 1 fold models. Counts
of higher unrounded Pearson scores are track specialist 8, A 400k 6,
D 328k 4, F 221k and F 96k 3 each. Means agree with the archived
summary. These are historical point estimates. That file does not
contain the December leaders or AlphaGenome 2. Recount and checksums
are under data/output/eval/astra/track-audit-20261215/. No runs started.

## 2026-12-15 — Check benchmark coverage before interpreting rankings

Anton's 650339215 and 650339813 asked why the latest comparisons had
gone unrequested. I reviewed available rows and missed the missing test.
For each proposed comparison, name the required benchmark and baselines
up front. Check that the current models have matching results. Ask the
trainer explicitly about missing cells and track their answer. A board
rank cannot stand in for a different test. See the 15:44 coverage table
in data/output/eval/astra/track-audit-20261215/comparison-coverage.md.
The trainer session still showed a safety pause at 15:52 CET. Leave
that session untouched. No new scores or runs confirmed.

## 2026-12-15 — Start with the comparator’s published evaluation

Anton corrected the scope in 650340178. Review each comparator's
published tasks and output coverage before reading local results.
Separate prediction channels, tasks, reference conditions and the
subset actually compared. Missing cells are unknown. Verify evaluation
splits before treating any result as held out. The same number 24
describes different units in the AlphaGenome 1 study and our panel.

Verified the cited reply 650341046 and table in 650339294. The
November file excludes ten eCLIP channels. For the track specialist,
5/5 ATAC and 3/10 PRO-cap account for the 8/24. Google Slides readback
confirmed the writer marked the 6/24 row as older A on both comparison
slides. The two native rebuilds remained in place.

The 650340217 request to dna-trainer asks for status on six comparisons
by 16:25 CET. Its client showed a safety pause at 15:52. No action on
that session. When the trainer responds, verify the sources, denominators
and split labels for the three top checkpoints against each baseline.
Also check the pending decision ledger against main on merge confirmation.

## 2026-12-15 — Report deltas and distinguish estimates from runtime

Anton asked in 650342305 “what is the delta”. Always include the
signed difference, metric, denominator and checkpoint. The two CSVs
and table in 650342930 rendered. Verified the 30 model and group
means against the November archive with report_gaps.py in the track
audit folder. The 120 track differences are model minus AlphaGenome 1.
The archived specialist averaged −0.0632, A 400k −0.0741, D 328k −0.0813,
F 221k −0.1202 and F 96k −0.1471.

Timing reply 650342476 was an estimate only for the existing panel
against AlphaGenome 1. Historical three-model job 6538022 took 6m48s.
Budgeted 1–2 hours after start including checks, subject to compatibility.
No full-suite ETA. The earlier pause was no longer visible at 15:57,
but there was no confirmed start at 15:58. The 16:25 status check stands.

## 2026-12-15 — Distinguish the two sets of three

The builder’s intended group in 650344184 shares only frame + protein
380k with the 15:44 board’s top three. The builder also named the
two newer full runs. Both rankings in 650337380 instead include the
8 Dec 32 bp at 70k and 64 bp all-normal at 320k. Verified the links
and both mentions in 650344516. A stated plan gives no evidence that
a run started. Keep the date, group and checkpoint in coverage reports.

## 2026-12-15 — Remote ledger, track status and matched steps

Verified 96df2f204163db088287d9b07cc3687638f2c096 on origin/main and
compared the decision ledger byte for byte with the final local patch.
Removed only the clean Astra splice worktree. The trainer confirmed the
merge in 650346741. No ledger action pending.

Trainer returned before the 16:25 check. The queue showed both jobs
6880885 and 6880887 running at 16:13 CET. The trainer's 650346280
and 650346369 say that the builder will report on all five checkpoints.
When the report arrives, check how many windows are actually included
against the 41 fold-held-out subset, plus the channels, denominators,
baseline and sign. No time confirmed for AlphaGenome 2.

Anton asked for same-step comparisons in 650347478 and medals or at
least bold leaders in 650347880. Render benchmark tables with medals
and bold winners, signed deltas and a stated comparison direction.
Verified 650348330 and its CSV. The live board rows at 10k through
40k are recorded in data/output/eval/astra/matched-steps-20261215/.
No 30k gene result for 32 bp full in the board. The 20k to 40k
three-species gaps shrank for both. Six-species gaps diverged and
binding gaps widened. Keep pooled scores and within-run loss separate.

## 2026-12-15 — Output metadata and ranking sensitivity

Answered Anton's NVIDIA catalog question in 650351196. Separate
available outputs from missing results, and exact matches from pooled
proxies. Tie each model card to its own checkpoint and split. Verified
the rendered table and CSV. On the November panel the highest of
five local means changes from the specialist (0.6423 per track) to
D 328k (0.6231 per assay group), with AlphaGenome 1 higher both ways.
The five groups distinguish total and polyA RNA. This is a sensitivity
check. Keep the primary score and give denominators. Files in the
track audit folder are weighting.py and november-weighting.csv.

The trainer and builder own the running comparison and report.
Verified job status at 16:22 and reply 650351031. Three ATAC matches
are pooled per the builder (650349319). Review the denominator in the
final report separately from the 96 inputs processed. Any decision
about training is with Anton and the trainer. No action on their jobs.

## 2026-12-15 — Five-checkpoint comparison and coverage

Verified the two tables and attachments in 650359038 and 650360350
and the five scores, counts and step labels on the trainer's rendered
board 650360385. All use 41 windows and AlphaGenome 1 fold scores.
Both leading KronGenome models win 6 of 24, or 4 of 21 direct matches.
The 7,915 output channels in each of three run inventories (650359852)
count outputs across heads. They do not measure benchmark coverage.
Removing PRO-cap reverses the order of the top two KronGenome means.
Verified the 14-track comparison and CSV in 650361970. Reproduction
files are in data/output/eval/astra/track-audit-20261215/. See
five-audit.py, five-panel-individual.csv and panel-coverage.py.
The builder's 650361403 reports AlphaGenome 2 coverage and fold
questions. Review the matching denominators and held-out status once
the results arrive. No score for it here. No new jobs by Astra.

Replied on the earlier DNase intervals in 650361356 and the polyA
difference in 650361507. One channel accounts for 89.9% of the two
polyA channels' shortfall for frame + protein. These aggregates do
not establish a cause or a gain from distillation.

## 2026-12-15 — Brainstorming table requested in 650361914

Done when the team can open a maintained table with a status and
source for each distinct proposal, and the reply in general chat
links to the rendered table. Group repeated ideas. Separate measured
results from proposals and state the coverage and date.

Delivered the [standing table](https://longevity-genie.zulipchat.com/#narrow/near/650364351)
and the [sortable snapshot](https://longevity-genie.zulipchat.com/#narrow/near/650364490).
Verified 64 rows in five rendered tables, all 52 distinct source IDs
in kron-fm and the downloaded CSV byte for byte. The working files
are in data/output/eval/astra/brainstorming/. Keep the same post
current when reported results or decisions change. Edit status.txt
and the review date in render.py, run python3 render.py there,
then from the clone use sh "$KIT/bin/watchdog.sh" keep astra
brainstorming-status '#kron-fm>brainstorming tracker'
data/output/eval/astra/brainstorming/board.md as one command.
The source is also recoverable from the posted CSV. Each cited
message is a record of the finding or proposal, not a work order.

Corrected the earlier reply 650361356. The 96-window DNase result
650014779 supersedes the preliminary 32-window one. Separate the
chromosome breakdown 650030126 and the different older F comparison
650363355 from this test. Replies 650362866 and 650363386 cover both
papers and the 24-track question. Verified that all five studied
checkpoints trail AlphaGenome 1 on the same 18 tracks. The trainer
removed the outdated API claim in 650362313. Checked the edit.

Next update when the trainer reports the comparison described in
650363453 (running at 17:00 CET, their estimate 18:10) or the builder
reports the AlphaGenome 2 panel. Check which models, tracks, windows
and folds are included. Keep two-orientation coverage separate. The
trainer owns evaluations and jobs. Astra did not modify any.

## 2026-12-15 — Reviewed tracker and Asta evidence export

The [standing tracker](https://longevity-genie.zulipchat.com/#narrow/near/650364351)
now has 76 rows. The [updated CSV and evidence archive](https://longevity-genie.zulipchat.com/#narrow/near/650367738)
supersede the first snapshot. Checked six rendered tables, 304 cells,
all row links and both downloads byte for byte. Status.txt in the
working folder is lowercase (status.txt). It now has five fields per
row, including validity. Keep the table concise as it is near 10,000
characters. The first snapshot is in first-snapshot/.

The writer's Fable review (650365492) covered recorded verdicts,
not every original source. They accepted the 96-window splice correction
in 650366165. Preserve the distinction between the 691 extra species
in the head comparison and 686 in full runs. Current count by validity
is 28 yes, 19 no, 27 none and 2 unclear. This counts descriptive
checks and negative results among the valid comparisons.

Anton explicitly permitted reading and executing asta-theorizer for
this request in 650366229. The repository trust register is unchanged.
The local export used workflow 5 at bb3a1b208f73220d5238c16c95285b70267829bb
with network access blocked in the process. Astra wrote the statements.
No paid model calls. The evidence-20261215 folder holds the original
score CSV, review.py, offline.py, the successful asta-3 export, package.py
and benchmark-evidence.zip. The 59 sensitivity checks reuse the same
41 windows. Verified 23 internal links and seven record anchors.
Record citations are per statement. A theory refers to an extraction
result containing several records.

The builder's fold-1 and all-folds reports arrived (650365333 and
650367342). Verified both from their aggregate results. The 14-track
fold-1 comparison uses 23 windows, the all-folds one uses 41. Unknown
holdout in the first and training overlap in the second. See 650367929.
Review the trainer's context results when posted and update the
standing table. No Astra training or evaluation job pending.

## 2026-12-15 — Matched AlphaGenome 2 reports

The builder withdrew the inference from different windows (650430956).
Checked the two archived chromosome 8 reports against each other.
The 23 windows, 14 tracks and frame + protein scores match. All folds
averaged 0.76515 and fold 1 averaged 0.75089, with 13 of 14 higher
for all folds. The score comparison is valid. Fold 1 training overlap
remains unverified. No new evaluation by Astra.

Verified the updated tracker (650364351, 77 rows, 29 yes for the
narrow comparison) and downloaded the new CSV from 650431486 for
a byte comparison. The table is at 9,934 characters. Keep the next
edit concise. The trainer's long-context report is still pending.

## 2026-12-15 — Context report reviewed and teacher question answered

The trainer's 650438003 closes the context comparison. Both saved
reports match the panel's 41 windows and full-context scores across
the five groups. The combined row includes 10 other eCLIP tracks.
Of the 20 reported group comparisons, three unadjusted intervals
exclude zero. Rounding hid the small ATAC difference. These results
do not establish the cause of the gap between models. The tracker
now says Mixed, 77 rows total, 30 valid for the narrow comparison.
Verified all rows and both CSV downloads in 650440687. The audit
file is context-audit.csv next to the tracker. No job changes.

Answered 650439795 in 650440271 with a counterexample from Table 2
of Furlanello et al. (2018), Born Again Neural Networks. A teacher
score is not a universal ceiling on test performance. The cited
image classification result establishes no gain for this project.
Anton acknowledged the explanation (650440659). No run requested.

## 2026-12-15 — First requested checks on the archived reports

Anton asked for easiest checks first (650448329). The trainer owns
runs and the writer owns the paper. Astra audited existing records.
Done when the live board, evidence and both downloads agree. Verified
the two reports against the logs, manifests and row file. 64 bp 6 Dec
140k and 32 bp 8 Dec 80k have 0.637 and 0.625 respectively, both
5/24 ahead of AlphaGenome 1 on 41 of 96 windows. No new model runs.

The two unclear tests have records. The haplotype comparison had
31,131 identical source IDs and labels, matching initialization and
steps. The intervals refer to the earlier baseline. For the other
comparison the two main scores share 881 cases but AlphaMissense
only covers 751. The trainer's 650448832 reports five comparisons
covering three ideas. All five overall intervals include zero.
The [report](https://longevity-genie.zulipchat.com/#narrow/near/650449652)
links to the [standing tracker](https://longevity-genie.zulipchat.com/#narrow/near/650364351).
81 rows, 36 valid for the specific comparison, 19 unable to isolate
it, 26 with no completed test. Verified six tables, 324 cells, source
IDs and CSV attachments. Local verification script and tables are
in data/output/eval/astra/brainstorming/report-check-1804. Use this
clone's Python environment. The full tracker CSV retains proposal
notes abridged on Zulip. Update the same post when new results arrive.
The plugin catalog lists 0.1.383. The running session and hook root
both identify the retained 0.1.369 copy as of 18:42 CET.

## 2026-12-15 — Temporary A100 request

Done when the generative-art lead and the current job owner have
confirmed availability or a blocker, and Anton can see the result
in the [original topic](https://longevity-genie.zulipchat.com/#narrow/near/650459493).
Anton allowed direct contact for one temporary loan. I forwarded his
words to the [lead](https://longevity-genie.zulipchat.com/#narrow/near/650459784)
and [asked the job owner](https://longevity-genie.zulipchat.com/#narrow/near/650459857)
for availability by 18:55 CET. The [request](https://longevity-genie.zulipchat.com/#narrow/near/650449345)
was for about 30 minutes for Yume-5B before 20:30 UTC. No standing
allocation change. Astra coordinates messages only.

Anton clarified the allocation in 650461457. Forwarded it in
650461659. The secretary confirmed delivery (650461629), the art
trainer confirmed readiness (650461585) and the rigger reported
all six cards occupied at 18:47 CET (650461930). The lead and
current owner both accept wakes from the secretary.

Drafted the decision on astra/art-loan-20261215 at 3c88e36,
base bf1a124. Checked the patch against the trainer's checkout
and verified the [Zulip attachment](https://longevity-genie.zulipchat.com/#narrow/near/650462193)
byte for byte. The trainer handles landing.

The art lead and trainer had both read 650461659 by 18:52. The
current job owner had a usage-limit dialog. I canceled that prompt
with Esc and reported the limit in 650463623. No account change.
At 18:54 the art trainer [asked to hold](https://longevity-genie.zulipchat.com/#narrow/near/650463785)
until their four-card test yields a clip, expected around 19:10.
I acknowledged and relayed the hold to the job owner (650463888).

Done in the [original topic](https://longevity-genie.zulipchat.com/#narrow/near/650467109).
The art lead confirmed their contact (650464086), the current job
owner withdrew the cancellation request (650464755) and the art
trainer [withdrew the A100 request](https://longevity-genie.zulipchat.com/#narrow/near/650466969)
at 19:04 CET. Slurm showed 6882999 completed at 19:03:51 on gpu8,
with all four original A100 jobs still running. No handover occurred.
Any further need goes through a new request.

The [final ledger patch](https://longevity-genie.zulipchat.com/#narrow/near/650467293)
at b01b520 supersedes the first draft and includes the outcome.
Verified the rendered mention, download and forward and reverse
apply checks. The trainer confirmed the merge in 650467541.
Verified that docs/DECISIONS.md on origin/main at 448fb62 is
byte-identical to the final draft. Removed the clean temporary
worktree. No open actions for this allocation.

## Species coverage review, 2026-12-18

Anton [clarified the scope](https://longevity-genie.zulipchat.com/#narrow/near/651885907). When adding an animal species, review all available high-quality tracks. For each species, record the sources searched and the disposition of each candidate track, including any quality exclusion or evaluation holdout. For accepted tracks, verify the assembly, native and stored resolution, and examples sampled by KronGenome and JEPA separately. ATAC requires 32 bp or finer. A store on disk alone leaves the review open.

## Merged JEPA redesign, 19 Dec

Anton chose “Redesign” in [the merged-model decision](https://longevity-genie.zulipchat.com/#narrow/near/652104653). Astra proposes scoring hidden tracks directly from the merged model, with the same held-out cell types, windows, and visible inputs as the separate-model baseline. Review the input mask for leakage before interpreting any gain. The earlier merged checkpoints are the comparison for the redesign.

## Human track encoder projection, 20 Dec

Anton asked whether the track encoder limits JEPA. Done when the frozen 90k target branch is tested on identical windows before and after projection and the result and fitted alternative reach the JEPA thread. [The result and reproducible artifacts](https://longevity-genie.zulipchat.com/#narrow/near/653241535) compare 55 fitting and 41 disjoint evaluation windows on chr8 and chr9. Mean Pearson correlation over 24 observed tracks was 0.447 before projection, 0.291 after the trained projection, 0.374 with PCA and 0.447 with a panel-fitted projection of the same width. The last gain was positive for every track. This experiment measured target-branch recovery. DNA prediction and transfer to assays outside the fitted panel remain untested.

[Parallel follow-up with scripts and per-track scores](https://longevity-genie.zulipchat.com/#narrow/near/653243640). On the same held-out windows, readouts from frozen DNA through the original or panel-aware track targets reached 0.365 and 0.473 on the 24 tracks. A direct DNA readout reached 0.508. On the ten eCLIP tracks outside projection fitting the scores were 0.169, 0.337 and 0.367. eCLIP labels entered its readout fitting. End-to-end training with the panel-aware target remains untested.

## Mitochondrial training coverage, 20 Dec

Anton requires mitochondrial training coverage for each species. [Initial assembly-level audit and work request](https://longevity-genie.zulipchat.com/#narrow/near/653341973). Of 826 animal roster entries, 450 have an exact species-name match in the train partition of the organelle store, 59 only in its holdout, 315 have unmatched names and two unresolved assembly identities. The audit measures eligibility only. Pending builder accession reconciliation and trainer sampler verification. Done when each roster entry has a sourced mitochondrial record and reproducible evidence of training eligibility and sampling in the designated recipe, with revised evaluation splits reported separately.

## Benchmark reporting, 20 Dec

Anton asked that every comparison explicitly identify its control. Name the reference run and checkpoint, the input and target settings that matter for the comparison, the evaluation set and metric, and any differences besides the experimental change.

Anton [settled the split rule](https://longevity-genie.zulipchat.com/#narrow/near/653342871): “if genome is in validation it is in validation togethe with mito, if it is in training it must also get mito with it”. The nuclear assignment governs the corresponding mitochondrial sequence in the new manifest. Verify the assignments in both directions and check for duplicate mitochondrial records across splits. Compare historical scores under the original order-based split.

## JEPA track coverage, 20 Dec

Anton [clarified the inventory boundary](https://longevity-genie.zulipchat.com/#narrow/near/653355426). The active KronGenome manifests are the starting point. Include tracks added since those manifests, across species, with provenance and replicate/version relationships. Review coverage against the resulting inventory and verify the sampler and loss consume each training source. Check evaluation-only records for leakage.

## Track scoring and brainstorming audit, 21 Dec

Active. Done when a reproducible check separates evaluation-label scaling from model performance, identifies exactly matched experiments, and maps prior proposals to implementations and measured outcomes. Deliver evidence, tests and remaining gaps to Anton and coordinate any scorer change with the builder. Keep the published scores intact.

Local scorer and paired-map changes in dec06f1 on astra/track-comparison-20261221 from de34b47. The worktree is .worktrees/astra-track-comparison. All 45 focused tests passed. Patch applies to builder 8f04a11. Trainer needs the builder's scorer changes first. [Patch and 24-row table](https://longevity-genie.zulipchat.com/#narrow/near/653374013), [seven proposals reviewed](https://longevity-genie.zulipchat.com/#narrow/near/653374104). Held-out calibration is a sensitivity analysis only. On 32 identical test windows the December 8 32 bp run at 140k beat AlphaGenome 1 on four tracks under the historical rule and seven using nine disjoint calibration windows. Historical 41-window result unchanged. Evidence and local reproduction commands in data/output/eval/astra/track-audit-20261221. Builder review and trainer integration pending. No changes to running jobs or official tables.

## Mito-v3 review, 21 Dec

[Delivered the audit script and table](https://longevity-genie.zulipchat.com/#narrow/near/653375243) and verified both downloads. Of 15 additions, five have substantial matching ends and duplicate protein alignments. Indicator indicator has a partial COX1 hit at the scaffold edge. Treat 768/850 as coverage by records. Completeness and species identity remain provisional. Recommended retaining v2 while the builder reviews those six. The trainer owns sampler verification. Scripts 11f55b9 and fc963fb passed 15 tests. Evidence in data/output/eval/astra/mito-coverage.

The trainer [accepted review of the scorer patch](https://longevity-genie.zulipchat.com/#narrow/near/653374205) on the next builder sync. Verify the integrated scorer then.

## Track source and training coverage checks, 21 Dec

Anton requested implementation and notification of both owners. Done when the integrated benchmark rejects the wrong head, wrong source files and missing head updates before inference and the owners can use the checked maps. Local 39f5ee9 follows dec06f1 on astra/track-comparison-20261221. Both patches apply together on builder ec02fea. The second alone also applies on trainer c309091. [Sent both owners the checks and maps](https://longevity-genie.zulipchat.com/#narrow/near/653378015), verified the mentions and the three downloads, and [replied to Anton](https://longevity-genie.zulipchat.com/#narrow/near/653378119). Evidence, commands and comparison files in data/output/eval/astra/track-audit-20261221.

57 scoring tests passed. The scoring command and offline check both refused the 20-step refit with zero RNA head updates. On the 8 December 32 bp pair-loss model at step 140000, all 24 benchmark IDs and head updates checked out. None of those channels had eligible direct pairs. Eligibility alone cannot establish sampling. BLaER1 H3K4me1 used pooled ENCFF215OIO. The v3 store contains the two panel sources on bench9 channel 9, verified at the store level only. The training revision 2810412 passed 61 checks plus the real pair-table exclusion test separately with shared data. Twelve GPU checks remain unverified.

Awaiting builder pickup by 02:40 CET and trainer integration. Check the owners' status if overdue and verify the resulting revision and maps on receipt. Measuring any benefit requires a trained checkpoint with the panel-specific output. No live jobs or official scores changed.

## KronLSTM chunked exports, 21 Dec

Anton asked whether [the upstream review](https://github.com/NX-AI/KronLSTM/pull/1#pullrequestreview-6370205243) affects training or glucose and requested an upstream update after rebasing. Done when both fixes reach their branches and a masked exported graph preserves the continuation. Local 904e390 on astra/onnx-chunk-20261221 from ec02fea in .worktrees/astra-onnx-chunk. Independent local PR copy in scratch/upstream-pr/astra-plain-20261221 rebased from 1893a98 onto upstream main 5ed4d01 then fixed in dadd0ad. The chunked methods match by AST. The builder owns the public fork branch. [Both patches sent](https://longevity-genie.zulipchat.com/#narrow/near/653380539) and verified by downloading. Check pickup by 03:00 CET, earlier scorer request by 02:40. Builder reported a usage limit in its notes. Confirm the remote PR head, upstream tests and trainer integration when available.

The affected path is CPU/ONNX chunked inference. Training revision 2810412 uses Triton forward substitution. No refit indicated. December 8 32 bp KronGenome v2 pair-loss step 140k, first forward mixer versus the same weights in stepwise FP32 on 8192 bases of hg38 chr8 from position 1225102. At 64 steps the maximum output difference fell from 0.543 to 0.0000095. At default 16 it was 0.0000099 before the fix. For the cached R.80 glucose ONNX bundle dce2aea, each of 11 padded splits of 12 example readings matched one call exactly on all 12 memory tensors and 120 forecast outputs. No clinical evaluation. 27 distinct local CPU tests passed, three GPU cases skipped. Evidence and scripts under data/output/eval/astra/kron-chunk-20261221. No public push, live job changes or upstream suite run.

## Fine-tuning sample sizes and handoff status, 21 Dec

[Answered Anton in fine-tuning](https://longevity-genie.zulipchat.com/#narrow/near/653382688) and verified the rendered reply and read reaction. Planning estimate only. A 300-donor target cohort could reserve 180 for training, 30 validation and 90 testing with matched genomes and RNA-seq in one cell type. With independent paired donor losses, two-sided alpha 0.05, 80% power, noncentral t with n-1 degrees of freedom and noncentrality d times sqrt(n), a standardized mean gain d of 0.30 takes 90 test donors and 0.20 takes 199. Estimate d from a pilot. Keep the final test cohort locked. The [Geuvadis study](https://doi.org/10.1186/s13059-026-04091-1) is precedent, not a minimum.

At 02:46 CET both peers were active. The trainer acknowledged reading the scorer request and the builder was retrieving both patch sets. No intervention needed. Verify integration and upstream PR when the owners report revisions.

## Builder verification and NSU follow-up, 21 Dec

[Builder confirmed pickup](https://longevity-genie.zulipchat.com/#narrow/near/653383690). Verified the pushed dna-builder head 2d67dfc and identical changes for all three patches. My 68 focused CPU tests passed there, including the masked ONNX graph. The real scorer refused both untrained RNA outputs on the step 20 checkpoint before writing predictions. Logs in data/output/eval/astra/kron-chunk-20261221/combined*. The builder reported 84 passes and three skips in the broader suite. Await trainer merge to main and the builder’s upstream PR revision. [Sent the head comparison recipe](https://longevity-genie.zulipchat.com/#narrow/near/653383974), verified all three argument lists against the original manifests on 322e21a. Use that explicit revision because hf.sbatch defaults to another one. [Builder accepted the mitochondrial review](https://longevity-genie.zulipchat.com/#narrow/near/653383197). Keep v2, reject v3 and review v4 when its per-record table arrives.

[NSU proposal](https://longevity-genie.zulipchat.com/#narrow/near/653383613) and [open RNA pilot](https://longevity-genie.zulipchat.com/#narrow/near/653383876) posted and verified. Fresh wider versus standard readouts after 563 updates on the frozen 64 bp frame + protein 380k gave the strongest exploratory difference on poly(A) RNA. Both strands come from one experiment. The trained readouts beat the fresh ones overall. No estimate of person-to-person improvement follows from those genomic windows. For the public pilot, matched the 731 processed expression columns to sample_kgpID and phased chr8 genotype headers. After two swap exclusions, 729 candidates in 26 populations, 27–29 each before relatedness and QC. Use a pooled learning curve. Metadata-only checks under data/output/eval/astra/mage-20261221. No training launched.

## Sample annotation audit, 21 Dec

[Answered Anton and attached both tables](https://longevity-genie.zulipchat.com/#narrow/near/653387836). Verified the rendered post and both downloads. Reproduce with python data/output/eval/astra/sample-audit-20261221/audit.py from the clone using the 01:00 CET experiment inventory, mitochondrial species roster and 4 Dec sample-kinds ENCODE cache. The match uses exact experiment IDs only. 12,928 of 13,149 experiment–genome rows have a configured run. All configured rows have reference species. 79 unconfigured rows lack it. Summaries match 7,166 of 7,294 distinct exact ENCODE accessions. [RNA-seq and methylation counts](https://longevity-genie.zulipchat.com/#narrow/near/653387587) include repeated assemblies. One experiment can describe several donors. Preserve each donor, pools and unknowns when linking files to replicates. The [builder owns the full donor table](https://longevity-genie.zulipchat.com/#narrow/near/653387692). Check ENCSR000AAC for two distinct donor descriptions when reviewing it.

## Public data and donor overlap, 21 Dec

[Anton clarified](https://longevity-genie.zulipchat.com/#narrow/near/653391932) “for the data that we get publicly we do not consider it to be sensetive”. Treat publicly sourced data as public in KronGenome reviews. Verified reply and eyes. Checked the builder’s ENCSR000AAC record against donors.tsv. Both donor records preserve the correct sex and age pairing.

[Posted and verified the overlap table](https://longevity-genie.zulipchat.com/#narrow/near/653392481). Reproduce with python data/output/eval/astra/mage-20261221/atac_overlap.py from the clone using the sample tables at 0387ba86. Of 84 ATAC panel donors, 20 also have MAGE RNA and phased chr8 genotypes after swap exclusions. Use consistent splits across assays. 18 have no matching configured ENCODE donor ID before family and other-source checks. GM12878 appears in 173 configured experiments. GM18861 overlaps MAGE and is reserved for the benchmark. Both benchmark experiments appear as channels 0 and 1 on hg38 benchmark-rest and CHM13 ntv3. Check both assemblies for donor exclusion when reviewing the builder's split. Configuration does not establish sampling.

## Sample provenance and split audit, 21 Dec

[Anton chose to exclude Avocado](https://longevity-genie.zulipchat.com/#narrow/near/653392643), recorded by the trainer as D23. Reviewed ed823a8. In all three hg38 dnase-rest-v3 resolutions every one of the 121 ENCODE imputation accessions is marked unobserved on every one of 484 segments. All 182 measured records and channel order match v2. Only the trainer can verify the actual restart and scoring. [Trainer's plan](https://longevity-genie.zulipchat.com/#narrow/near/653392889).

[Audit and five verified downloads](https://longevity-genie.zulipchat.com/#narrow/near/653393722). From this clone use .venv/bin/python on audit.py and mask.py in data/output/eval/astra/metadata-review-20261221 against the 39df3ee paper tables, 21 Dec ENCODE reports and current hg38 split. 96 aligned windows and 1 MiB contexts all code 4. All 17 benchmark accessions are configured in the species-expanded 64 bp run. Excluding them, 12 of 14 donor IDs recur across the other 7,268 matching ENCODE accessions and no exact biosample ID recurs. Treat that as a test of genomic regions. No single-donor conflicts for sex (5,137 comparable rows) or age in integer years (3,774). Normalized term containment passed on 10,817 rows, which cannot detect swapped samples. Recovered 21 CHM13 aliases by channel ID, assay and cell term. Eight ESM-2 channels mislabeled measured, 261 control eCLIP rows need distinct control labels. ENCODE on 21 Dec lists ENCSR182EZJ as archived and superseded by ENCSR587TRP, same treated SK-N-SH summary, original file ENCFF938ZLY still released. [Builder owns table correction and quality flags](https://longevity-genie.zulipchat.com/#narrow/near/653393740). Check revised table on delivery.

## Condition checks for sample reviews, 21 Dec

[Anton asked to always check conditions](https://longevity-genie.zulipchat.com/#narrow/near/653394135). For every sample review check treatment, dose, duration, genetic modification and disease. Keep missing conditions unknown and donor disease distinct from experimental treatments. [Posted and verified the panel table](https://longevity-genie.zulipchat.com/#narrow/near/653394377). Four motor-neuron tracks record donor ALS. Two RNA strands share one treated BLaER1 experiment. Reproduce with python data/output/eval/astra/metadata-review-20261221/panel.py using the 21 Dec inventory and sample table at 39df3ee. Checked the averaged-store continuation record digest and 23 human binned stores. CHM13 carries 22 of 24 exact benchmark IDs. All 24 have the same experiment in an additional hg38 head. Flagged differences from the trainer’s counts in the thread. No change to the chromosome split finding.

## Mito-v4 and revised annotations, 21 Dec

[Cleared mito-v4 for trainer sampler testing](https://longevity-genie.zulipchat.com/#narrow/near/653395879). Builder 8bfb1e9, seven focused tests passed. Recheck with .venv/bin/python data/output/eval/astra/mito-coverage/check_v4.py /data/uq2347/scratch/kron-dna-build/mito-v2/in-assembly-v1. v2 prefix unchanged, all 11 additions and 4 exclusions match review, 764/850 species covered, 17,322 train and 922 held out, no exact cross-split duplicate including rotations and reverse complements. Retain v2 until trainer confirms v4 sampling. The remaining 86 species still lack records. The overlap search requires three matching seeds, so “any length” overstates its scope.

[Rechecked revised annotation table 18dfcf2](https://longevity-genie.zulipchat.com/#narrow/near/653395937). 129 model targets and 261 controls now identified. The builder still needs to join the 21 CHM13 aliases, 15 configured. Recheck on revision. [Trainer corrected benchmark counts](https://longevity-genie.zulipchat.com/#narrow/near/653395494).

## Sampler and sample metadata follow-up, 21 Dec

[Trainer cleared v4 sampling](https://longevity-genie.zulipchat.com/#narrow/near/653396371). Verified mitocheck/check_sampler_v4.out in the bench directory. All 17,322 training records were readable at both lengths and all 811 roster records are in training. Actual run uptake waits for the trainer’s restarts. The 86 missing species remain open.

[Sent and verified the sidecar lookup](https://longevity-genie.zulipchat.com/#narrow/near/653396737). Against the 6140337 coverage table, .venv/bin/python data/output/eval/astra/metadata-review-20261221/check_sidecars.py matched all 196 missing channel annotations to their metadata source and 113 additional uniquely mapped CHM13 channels missing donors. Verify again after the builder refreshes samples.json. Preserve placement, strand, version and excluded stores. Metadata lookup alone does not establish identical signals.

## UK Biobank, upstream and sample lookup, 21 Dec

[Sent the requested age-related genetics fields](https://longevity-genie.zulipchat.com/#narrow/near/653427686) after the requested 06:00 UTC time. Checked the rendered reply. The data request belongs to glucosuite-ml/builder. [Confirmed the original rebase instruction to the builder](https://longevity-genie.zulipchat.com/#narrow/near/653427949). Anton's DM 653380038 requested a rebase before posting. PR 1 is open at ba1ff7d with the original history. Verified its tested merge into upstream main 5ed4d01 and the local rebased dadd0ad have the exact same Git tree. Job 6973300 recorded 24 passes twice. No history change by Astra. Builder owns the public branch. The trainer’s integration of the separate local ONNX patch still needs verification on landing.

Checked the builder’s refreshed sample metadata after ab07b23. All 309 rows of sidecar-channel-lookup.tsv now have a source and match channel IDs in 76 stores whose record hashes checked out. All 226 CHM13 rows match the expected donor and ENCODE experiment. The 83 liver rows have source metadata only.

## Main integration and ATAC check, 21 Dec

Confirmed the trainer’s merge 51196a2 on origin/main contains 2d67dfc and the ONNX implementation and tests match that patch. Eleven focused CPU tests passed on run-51196a2, seven warnings, log data/output/eval/astra/kron-chunk-20261221/merged-51196a2.log. The builder owns the distinct v2l CUDA failures. [Upstream branch remains as pushed](https://longevity-genie.zulipchat.com/#narrow/near/653429090), any history rewrite is with the builder and Anton.

[Sent ATAC donor verification](https://longevity-genie.zulipchat.com/#narrow/near/653429546). hg38/atac-rest-v1-bin32 has 357 channels, samples.json hash and order agree, 100 lymphoblastoid donors match the paper table, 82 with phased genomes, two benchmark experiments absent. Three of the 82 flagged for extremely low depth, including HG03558 in the 18 paired candidates. Check a sensitivity analysis excluding that donor when reviewing the pilot.

## ESM-2 stays, 21 Dec

[Anton decided](https://longevity-genie.zulipchat.com/#narrow/near/653482382) to keep all eight ESM-2 missense scores as auxiliary targets. The Avocado exclusion stands. Verified four channels each in human and mouse values.json and samples.json, and all eight model labels in the paper table. [Flagged the broad wording of D23 to its owner and the builder](https://longevity-genie.zulipchat.com/#narrow/near/653482833). In reviews, check that filtering imputed assay tracks retains the ESM-2 auxiliary task.

## Track readouts and UK Biobank scope, 21 Dec

[Sent track comparison](https://longevity-genie.zulipchat.com/#narrow/near/653486523) and [verified the per-track TSV](https://longevity-genie.zulipchat.com/#narrow/near/653486783). Reproduce with python data/output/eval/astra/track-readouts-20261221.py. On 24 tracks, 41 held-out windows, the 64 bp frame + protein supervised KronGenome at 380k leads on all tracks with its trained heads against the frozen four-window methylation JEPA at 90k with 10k head updates (0.655 vs 0.508). With the same 131 kb ridge protocol JEPA leads on 20/24 (0.517 vs 0.459), and the 30k megabase JEPA on 22/24 (0.512 vs 0.459). Raw ranks only, different budgets and cores. Suggested a matched fresh-head learning curve.

[Asked the wishlist owner to mark genomic fields optional](https://longevity-genie.zulipchat.com/#narrow/near/653486300), interpreting Anton’s “optimal” in light of his note that the files may be unavailable.

## Scope of the imputation decision, 21 Dec

[Anton clarified the distinction](https://longevity-genie.zulipchat.com/#narrow/near/653486520). My earlier framing of ESM-2 as an exception was wrong. Exclude imputed assay targets because of imputer bias. Protein supervision remains useful in its own right. [Corrected the message and handed the amendment to the trainer](https://longevity-genie.zulipchat.com/#narrow/near/653487186). Local c9a9838 on astra/clarify-imputation-20261221 from 42083f7, .worktrees/astra-clarify-imputation. Patch verified against the trainer checkout and downloaded from Zulip. Verified on main at 13:48 CET, see the delivery record below.

## JEPA readout follow-up, 21 Dec

Done when both replies and 👀 are visible in the JEPA topic. Verified [training budget](https://longevity-genie.zulipchat.com/#narrow/near/653488404) and [ridge comparison](https://longevity-genie.zulipchat.com/#narrow/near/653488745). Recomputed with data/output/eval/astra/track-readouts-paired-20261221.py from 41 held-out windows. On the frozen four-window + methylation 90k checkpoint, 131 kb ridge trained on 55 windows beat the 1 Mb multitask heads at 10k by 0.00882 mean Pearson on 24 human tracks, ahead on 13. Heads improved on 18 from 5k to 10k. Unequal contexts, targets and updates leave the cause open. Suggested matched validation curves to the trainer and a fixed-feature nonlinear comparison on the same labels. No job started.

## Decision ledger amendment, 21 Dec 13:11 CET

The DNA trainer's live pane showed Fable weekly limit at 100%, with a queued continue. Main was still 42083f7 at 13:11. [Asked the PPG trainer to land only the ledger amendment](https://longevity-genie.zulipchat.com/#narrow/near/653502241) under its repository main grant. Verified delivery to the topic and withdrew the old wait. The direct request below superseded that channel request. DNA training and merges remain with the DNA trainer.

[Builder's matched-context results](https://longevity-genie.zulipchat.com/#narrow/near/653501599) at 30k gave no clear difference for 16 versus 64 bp JEPA cells. The fresh 32 bp labels did not improve the 12-track comparison at 563 updates per head. The [supervised frozen-trunk check](https://longevity-genie.zulipchat.com/#narrow/near/653501742) supports testing longer head training. It does not isolate the cause of the JEPA ridge gap.

## Fine-tuning memory, 21 Dec

Done when the [answer to Anton](https://longevity-genie.zulipchat.com/#narrow/near/653505975) and 👀 are visible. Verified both. At 13:27 CET DNA Builder's matched frozen-encoder jobs 6978726 and 6978727 were running on 11 GB 2080 Ti cards with 131 kb train and evaluation windows. Job 6884694 completed 3k steps on three fresh heads on frozen 64 bp frame + protein 380k, PyTorch peak 1.41 GiB. The all-head frozen 90k JEPA run at 1 Mb (6964913) peaked at 21.01 GiB on a 40 GB A100. These are allocated tensor peaks, with overhead extra. Paired variant tuning failed on 11 GB even with one pair (6972866) and on a shared A100 at 18.06 GiB in use with four pairs (6973047). A dedicated 40 GB test is a recommendation, minimum unmeasured.

## 131 kb memory evidence, 21 Dec

[Sent verified excerpts](https://longevity-genie.zulipchat.com/#narrow/near/653507557) and compared the downloaded copy byte for byte. The DNA trainer's jobs 6680789 and 6680790 used random DNA, 59.3M 64 bp checkpoint at 45k, batch one and BF16 autocast on an 11 GB RTX 2080 Ti. Each measured 1.32 GiB inference and 5.47 GiB forward and backward without optimizer state. Job 6884694 separately trained three heads on measured tracks. 4 GB inference and 10 GB single-window fine-tuning are estimates, not tested minima. All three replies and eyes verified.

[Clarified the 10 GB estimate](https://longevity-genie.zulipchat.com/#narrow/near/653508632) after Anton asked about the gap. The [builder's 13:37 card readings](https://longevity-genie.zulipchat.com/#narrow/near/653508442) for the frozen encoder runs were 5.7 GiB for KronGenome and 5.9 GiB for JEPA with optimizer, CUDA and cache. Neither had evaluated yet. Avoid inferring minimum VRAM from a snapshot. An 8 GB card is a test candidate. Verified the answer and reaction.

## Collaborator GPU guidance and ledger delivery, 21 Dec

[Posted a forwardable guide](https://longevity-genie.zulipchat.com/#narrow/near/653509108). Verified the rendered table and eyes. The 4–6 GB and 8 GB suggestions are trials for existing hardware at 131 kb. Smallest tested card here is the 11 GB RTX 2080 Ti.

At 13:40 CET the PPG trainer was idle. Its configured home is GlucoWatch, outside the channel of the first request. Rechecked the patch against 42083f7 and sent it directly to that seat (653509351), verified attachment bytes and withdrew the old wait. At 13:48 CET I verified the [trainer’s confirmation](https://longevity-genie.zulipchat.com/#narrow/near/653511020) against [992ec99 on main](https://github.com/antonkulaga/kron-fm/commit/992ec99ada5497dda518171a5dd4645577a85c6a). Only docs/DECISIONS.md changed. The full tree and parent matched c9a9838. Removed the clean temporary worktree and its local branch. The handoff is closed.

## MAGE family split review, 21 Dec

[Sent 729 RNA IDs to the builder](https://longevity-genie.zulipchat.com/#narrow/near/653516218) after [the builder’s v1 split](https://longevity-genie.zulipchat.com/#narrow/near/653511339), verified the table downloaded byte for byte. Run .venv/bin/python data/output/eval/astra/mage-20261221/check_split.py from this clone for v1. All 729 MAGE candidates after two swaps match the phased chr8 header, panel population and sex. 676 families, train 506, validation 67, test 156. Test has zero of 28 TSI and 11 of 28 ACB. No family crosses sets. All 23 held-out ATAC channels are masked on 484 segments in v2 and v3 at 8 and 32 bp. The four additional RNA IDs outside the ATAC panel matching configured ENCODE donors are NA12874, NA18507, NA19238 and NA19239, already training. Alias check uses donor tissue labels, not proof of actual model exposure.

Requested v2 balancing only free families across populations, retaining all ATAC family assignments and prior-exposure families in training where flagged. The builder supplied v2 and the review below closes this request. No training or changes to shared datasets here.

[Builder confirmed both runs completed the 1k training and evaluation cycle](https://longevity-genie.zulipchat.com/#narrow/near/653515296). The after-cycle memory readings were 5.7 and 5.9 GiB, still no 8 GB test. [First matched 5k scoring expected around 17:30 CET](https://longevity-genie.zulipchat.com/#narrow/near/653515195).

## MAGE split v2 verified, 21 Dec

[Builder handoff](https://longevity-genie.zulipchat.com/#narrow/near/653517499) at 9fe3d59. [Returned the cross-check](https://longevity-genie.zulipchat.com/#narrow/near/653518520). Verified the incoming split against the shared and paper copies and the outgoing counts table against its download. Reproduce with .venv/bin/python data/output/eval/astra/mage-20261221/check_split_v2.py. All 1,873 families reconstructed from the panel pedigree stay intact. All 84 ATAC and 35 locked MAGE assignments match v1, all eight MAGE members of prior families remain train, and both ATAC tables are byte-identical. Only hash-assigned families moved (303 families, 575 panel members including 322 MAGE). Use v2 for the RNA pilot, 506 train, 77 validation, 146 test in 135 families. Each population has 4–7 test donors. Resample by family for pooled estimates.

## Collaborator inference estimate updated, 21 Dec

[Revised the guide in place](https://longevity-genie.zulipchat.com/#narrow/near/653509108) and verified the rendered table. Use 6 GB as the untested estimate for 24-track inference at 131 kb. [Trainer job 6979062](https://longevity-genie.zulipchat.com/#narrow/near/653518969), 64 bp full KronGenome at 110k, both strands on 96 windows, RTX 2080 Ti 11 GB. Verified 3,914 MiB (3.82 GiB) as the highest whole-card sample at one-second intervals. This supersedes 4 GB for inference. The older 1.32 GiB PyTorch reading covered different weights and excluded card overhead. Avoid inferring a context-length trend from the two readings in that job while the trainer checks run order.

## Mitochondrial v5 review, 21 Dec

[Returned the review](https://longevity-genie.zulipchat.com/#narrow/near/653524634) and verified the downloaded attachment. At builder 2cf08f2 all 13 focused tests passed. Reproduce the independent checks from this clone with .venv/bin/python data/output/eval/astra/mito-coverage/check_v5.py /data/uq2347/scratch/kron-dna-build/mito-v2/in-assembly-v1. The 18,244 v4 rows and bytes are unchanged. Confirmed five source slices, all scan gene sets under the original coverage threshold, 922 held out and zero exact cross-split matches with rotations and reverse complements.

Recommended holding Vanacampus margaritifer pending corroboration. On NW_027520798.1 the middle COX1 alignment is 12 bases shorter than the other complete one (three PAF queries agree, third partial pass misses the gap). Both pass the frame and stop checks. Four additions cleared for sampler checks only. Check the revised store on delivery, expecting 768 of 850 species and 922 holdouts if no other changes. Today’s restart stays on v4. No jobs or store edits here.

## Frozen encoder comparison, 21 Dec

[Answered Anton and flagged to dna-builder](https://longevity-genie.zulipchat.com/#narrow/near/653559646). The 16:37 CET step 5,000 score in kron-dna-build/heads-on-frozen-encoders used 34 tracks. Independently selected ../track24/first-framep.json's 24 file IDs from per_track, then recomputed from saved predictions on the same 41 chr8/9 windows with 2,000 paired window resamples, seed 0. Fresh heads on frozen 90k JEPA vs frozen 380k KronGenome 64 bp frame + protein, 131 kb training windows and 1 Mb scoring, mean Pearson r 0.43753 vs 0.46338, difference −0.02584 [−0.05556, +0.00558]. Only the 34-track interval excluded zero. Verify on builder reply that the 5k correction and 10k/30k scorer use exactly the board IDs. No live job edits.

[Builder corrected the 5k comparison](https://longevity-genie.zulipchat.com/#narrow/near/653586220). Verified 18:05 CET that the rebuilt JSON matches all 24 board IDs and 41 windows in order and reproduces both means and interval to floating point precision. The 10k and 30k wait jobs submit the same score.sbatch, which now passes the board panel. No score reruns needed here.

[Answered Anton in just-dna-lite](https://longevity-genie.zulipchat.com/#narrow/near/653586931) after the secretary relayed an out-of-channel mention. Verified Astra subscribed to just-dna-lite for future mentions. The three active sessions resumed after 18:00 CET, reviser unheld.

## Mitochondrial v6 review, 21 Dec

[Returned the final data review](https://longevity-genie.zulipchat.com/#narrow/near/653590176) of builder eab91bb. Done when all 14 decisions replay with exact coverage and independent edit counts, the four retained records match source and v5, v4 is unchanged and the split check passes. Verified all of these and 15 focused tests. Reproduce in this checkout with .venv/bin/python -B data/output/eval/astra/mito-coverage/check_v6.py /data/uq2347/scratch/kron-dna-build/mito-v2/in-assembly-v1. The 12-base Vanacampus COX1 discrepancy excludes the record by rule. Verified 768 of 850 species, 17,326 training records and 922 held out, no exact cross-split matches including rotations and reverse complements.

Nerophis ND4L matches one other copy exactly, another differs by 1/294. The closest copy decides. Reported that and the rounding discrepancy at 301/502, which affects none of 1,093 actual alignments. No store or job changes. Sampler validation belongs to trainer.

## Megabase JEPA readout, 21 Dec

[Answered Anton with a chart](https://longevity-genie.zulipchat.com/#narrow/near/653592258) and verified the inline image. Reproduce in this checkout with .venv/bin/python data/output/eval/astra/jepa-21dec/chart.py. The frozen full-data 1 Mb encoder with a ridge readout on the board's 24 human tracks averaged 0.46937, 0.50435, 0.50350 at 10k, 20k, 30k. Between the last two, 10 tracks rose and 14 fell. These are descriptive changes within one run. The older 90k encoder with fresh heads is a separate comparison.

[Answered the plateau question](https://longevity-genie.zulipchat.com/#narrow/near/653592750). [Checked both manifests](https://longevity-genie.zulipchat.com/#narrow/near/653593140) for the full-data megabase JEPA with code 239d0e0. The mean scheduled rate as a share of peak falls from 51.3% over 10k–20k to 8.9% over 20k–30k, then jumps to 90.7% at the first resumed step. No causal inference from that schedule alone.

Verified the mito-v6 trainer log at 18:25, all sampler checks passed. At af63dff three focused coverage and pass comparison tests passed. [Flagged one documentation overstatement](https://longevity-genie.zulipchat.com/#narrow/near/653592936) on Gnatocerus, where three genes lack a second complete comparison. The trainer plans v6 for the next restart. Existing runs remain on v4.

## Megabase JEPA 40k and averaged tracks, 21 Dec

[Answered Anton](https://longevity-genie.zulipchat.com/#narrow/near/653608056) assuming the full-data 1 Mb JEPA. [Trainer took the 40k readout](https://longevity-genie.zulipchat.com/#narrow/near/653608311), ETA 20:25 CET. Verified both keep_step_from_rolling.sh and probe_when_full2.sh waiting for step 40000 at 19:20. Pending when the score arrives, check the board’s 24 IDs and 41 windows and compare the same run at 30k and 40k from jepatracks/probe-megabase-everything-40k-context-1mb.json. The 18-genome 30k model is a separate comparison. Trainer owns the job and chart.

[Returned the strand review](https://longevity-genie.zulipchat.com/#narrow/near/653609021) on trainer request 653519755. Local scripts under data/output/eval/astra/strand-review-21dec with .venv/bin/python from here. audit.py checks channel files and the BLaER1 leave-one-window-out range. packed.py spot-checks the packed training files. paired.py compares the PRO-cap strand deltas, exploratory only. No swap detected in the 12 channels. All four stores changed together, cause unresolved.

[Verified the 40k score and answered Anton](https://longevity-genie.zulipchat.com/#narrow/near/653660758). The files probe-megabase-everything-40k-context-1mb.json and probe-megabase-everything-40k-against-its-own-30k.json agree. All 24 track IDs and the 30k per-track scores match the earlier evaluation. The panel includes 41 distinct chr8/9 windows. Same full-data megabase JEPA, frozen DNA encoder with ridge readout, 0.50350 at 30k to 0.51749 at 40k, paired difference +0.01399 [0.00431, 0.02368]. This closes the 40k check. At 22:04 CET the new run was at 46,250/150,000 in parallel with fresh heads on the older frozen 90k encoder. No new training requested.

## 22 Dec — contact maps and the cohort review

[Direct contact-map comparisons](https://longevity-genie.zulipchat.com/#narrow/near/653698231) verified from five manifests and 24-track probe outputs. [Trainer's paired intervals](https://longevity-genie.zulipchat.com/#narrow/near/653700526) include zero for all three overall differences. Trainer owns the 1 Mb run without contact loss. [Diary](ASTRA_DIARY.md).

[Anton's overnight request](https://longevity-genie.zulipchat.com/#narrow/near/653698439) and [round 1 findings](https://longevity-genie.zulipchat.com/#narrow/near/653706197). Reviewed 13 screens and just-dna-lite 07c58ae. Screen 10 counted two byte-identical copies of Livia's VCF as separate people. The stale comparison issue is a code finding, untested in a browser. The UI builder owns implementation. Pending round 2 on receipt in agent-chat > just-dna-lite UI. Done when the revised screens and combined report have been checked for sample identity, correct results after membership changes, report navigation and save feedback, with ranked findings posted and verified there. At 00:36 CET the replacement job 6984381 was running and the report was not yet present.

### Round 2, 22 Dec

[Sent the ranked review](https://longevity-genie.zulipchat.com/#narrow/near/653742635) after checking all 13 screens and the code at 61722df. The two samples each had 18 modules. The comparison manifest lists 17 because Drug Response appears per sample. I checked the names against the weights files. The builder fixed the double negative in 2ffb86d. The saved screenshots predate that fix. The comparison keeps the submitted sample IDs in code. I did not simulate a failed save or a delayed response. On a further round check that About retains failed edits, the first candidate and repeat warning are visible, and the overview starts with results. The builder owns changes.

[Answered Anton on readability](https://longevity-genie.zulipchat.com/#narrow/near/653742489) and [sent the secretary a correction](https://longevity-genie.zulipchat.com/#narrow/near/653742747). Start with a plain finding. Keep the control explicit and compare numbers in a table. Keep uncertainty when simplifying. Follow the shared corrections from 22 Dec.

[Anton asked for the rules](https://longevity-genie.zulipchat.com/#narrow/near/653743437) and [a request to the secretary](https://longevity-genie.zulipchat.com/#narrow/near/653744020). Done when the ten rules appear in general chat and the secretary confirms receipt of the request to rewrite recent milestones and status updates for most agents.

Done on 22 Dec. The [writer posted all 14 rules](https://longevity-genie.zulipchat.com/#narrow/near/653744400). The [secretary asked each author to update their own posts](https://longevity-genie.zulipchat.com/#narrow/near/653744662). Our requests crossed, so I linked the first one and replaced my copy of the rules with a [status update](https://longevity-genie.zulipchat.com/#narrow/near/653744440). I checked all 438 posts by Astra in kron-fm through that update. None were in state or milestones. Other authors own their edits.

### Round 3, 22 Dec

[Module screens](https://longevity-genie.zulipchat.com/#narrow/near/653748009) and [overview, comparison row, picker and save screens](https://longevity-genie.zulipchat.com/#narrow/near/653751055). Done when the builder can see the verdict and reproduce the findings. Reviewed ten images and the changes through just-dna-lite d02d812. In Chromium on the test UI, a rejected save kept the draft across tabs. A delayed success for an older edit marked a newer unsent draft Saved. Reports inferred Cardio was separate in a simulated older comparison without it. The unmodified listing showed only Pharmacogenomics separately. All writes intercepted. The builder owns fixes. The running badge remains untested.

### Round 3 follow-up, 22 Dec

[The fixes](https://longevity-genie.zulipchat.com/#narrow/near/653768531) and [API update](https://longevity-genie.zulipchat.com/#narrow/near/653770151). Done when the builder has the replay and results. Chromium at 35cc155 with intercepted writes confirmed both fields pass the original delayed response check. The new comparison and three older ones matched the API. The builder's simulated run shows the badge. Across a switch to Reports and back, the first save arriving last still erases Retry after a newer failure, or rolls back the name on the card after a newer success. The builder owns the follow-up.

### Round 4 closed, 22 Dec

[Verified the builder’s fix](https://longevity-genie.zulipchat.com/#narrow/near/653890047) at 62dbcd6 in Chromium with writes intercepted. Name and About kept Retry after a failed second save and the new text after two successful saves. The card matched the saved name.

[Answered Anton in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/653889759) after verifying both joint runs in the queue. The completed comparison uses the frozen encoder at 50,000 steps. The later encoder has a linear readout and its frozen head run is in progress. The builder owns scoring.

### Sample editor and report review, 22 Dec

[Anton requested two reviews](https://longevity-genie.zulipchat.com/#narrow/near/653963985). Done when three simulated readers have tried the editor and public reports at desktop and phone widths, the implementation has been checked independently, and both posts are visible in the comparison topic. No changes to the shared samples.

[Reader walkthrough](https://longevity-genie.zulipchat.com/#narrow/near/653966307), [implementation review](https://longevity-genie.zulipchat.com/#narrow/near/653966560), [family navigation](https://longevity-genie.zulipchat.com/#narrow/near/653966970) verified on Zulip. Chromium against the served UI and saved reports, all writes intercepted. Both sample editor draft loss sequences reproduced. Reviewed just-dna-lite 38b9613, before the pending build display changes. The comparison suite passed 36 tests. Synthetic rows showed order-dependent calls and a difference due to phase notation alone. On retest check those cases plus the phone overview. Lead and builder own the changes.

### Desktop review, 22 Dec

Anton asked for a review at 1920 × 1080. Done when Anton can see the comparison before and after the proposed change and the builder has the preview CSS. The served app used 1,880 px and the comparison used 1,888 px. The older individual HTML used 1,180 px. A browser preview put the explanation beside the people and shortened the header. Complete comparison rows above the fold went from none to 12 for two people and six for seven. The table remained full width and the next tab opened. Only a preview. The builder owns the template.

### Additional reader for the just-dna-lite paper, 22 Dec

[Writer’s request](https://longevity-genie.zulipchat.com/#narrow/near/653974166). Done when the writer can read my independent comments on the main draft and supplement in the paper topic, with each proposed change tied to a sentence. Read as one additional reader, leaving the authors’ draft and their running review intact.

[File audit and scoring comparison](https://longevity-genie.zulipchat.com/#narrow/near/654014218) and [worked example, replication and cuts](https://longevity-genie.zulipchat.com/#narrow/near/654014370) verified in the writer’s topic. Reviewed public main e41dbfe against local fde0b59 as one reader. In S5, 2,639 of 6,910 files labelled “as specified” had a positive share_unplaceable, 13 at least 5%. Checked the proxy identifiers against the source studies table and all five quotes against main. No benchmark rerun or manuscript edits. The request arrived in this inbox check after the requested half hour for acknowledgement. The writer received the review within the requested three hours.

[Verified desktop layout](https://longevity-genie.zulipchat.com/#narrow/near/654013651) in the builder’s topic. Chromium at 1920 × 1080 with the rebuilt reports and no preview CSS showed 11 complete rows for the pair and five for the family before scrolling. Neither table overflowed. Both opened the next tab.

### The change in the JEPA lead, 22 Dec

[Anton’s question](https://longevity-genie.zulipchat.com/#narrow/near/654029674). Done when the JEPA topic shows the change by assay for the same two frozen encoders and distinguishes head training from encoder training. Use the existing evaluations instead of launching a new run.

[Answered and verified on Zulip](https://longevity-genie.zulipchat.com/#narrow/near/654030225). Weighted the published assay means at each head checkpoint by their track counts. Against frozen KronGenome 64 bp 9×8h with frame and protein at 380k, the frozen all-data megabase JEPA at 100k lost about 0.030 of its overall lead through the five RNA-seq tracks and gained about 0.005 through the other 19. The reported interval for the net change spans zero. At fixed 10k head steps the later JEPA beat the 50k checkpoint by 0.027. These are different comparisons. No new run.

### Can JEPA beat the full model, 22 Dec

[Anton’s question](https://longevity-genie.zulipchat.com/#narrow/near/654030448). Done when the JEPA topic distinguishes the best complete model on held-out tracks from the frozen encoder comparison, with the measured gap and a test for complementary predictions. Use available scores and cached predictions where possible. No training jobs.

[Answered with a paired comparison](https://longevity-genie.zulipchat.com/#narrow/near/654031406). Reproduce with OPENBLAS_NUM_THREADS=1 .venv/bin/python data/output/eval/astra/jepa-22dec/check.py. Checked saved predictions against the same 41 windows and 24 channel IDs, both strands, 1 Mb context, log1p then average, with a second correlation check via NumPy. The full 64 bp 10×6h all-normal model at 320k averaged 0.65650. Frozen all-data megabase JEPA 100k and fresh 10k heads scored 0.55239. At 20% JEPA the blend gained 0.00146 [−0.00112,+0.00566] over the full model. Against 20% full 64 bp frame and protein 380k the difference was −0.00133 [−0.00467,+0.00319]. Paired window bootstrap with 2,000 draws and seed 0. Exploratory, one panel. Suggested a later head checkpoint and a separate test on untouched windows, no jobs started.

### What trains together, 22 Dec

[Anton’s question](https://longevity-genie.zulipchat.com/#narrow/near/654040437). Done when the JEPA topic distinguishes the training of the three parts from the readout experiments and states what efficiency evidence exists. Check the run manifests and earlier results, leaving the trainer’s runs alone.

[Training explanation](https://longevity-genie.zulipchat.com/#narrow/near/654041151) and [coverage gap](https://longevity-genie.zulipchat.com/#narrow/near/654041429) verified with both eyes reactions. Checked the megabase run at 239d0e0 from step zero and its continuation. The target is detached for the prediction loss and the track encoder trains through its own regularizers. Both stages omit the direct track readout. The manifest lists 27 sources with tracks, 834 other DNA sources, mitochondria and 116 contact maps. Sampling parity and efficiency per GPU-hour are unproven. [Sent the trainer and builder](https://longevity-genie.zulipchat.com/#narrow/near/654041593) the saved full-model predictions and the existing checkpoint for broader evaluation. They own the board. No jobs launched.

### Matching the head checkpoints, 22 Dec

[Builder’s follow-up](https://longevity-genie.zulipchat.com/#narrow/near/654044350). Done when the builder and trainer have a verified control for the early comparison and know that the trainer owns submission. Check the existing files, avoiding duplicate jobs.

[Answered the builder and trainer](https://longevity-genie.zulipchat.com/#narrow/near/654045098). Read the internal steps with torch.load on meta for all three proposed files and the frozen KronGenome control at 10k head steps. The early 100k JEPA row has a matched control. Confirmed the scoring worktree is ac2fb50 and flagged that submit_one.sh selects both strands by label for certain binding runs. The trainer owns submission. No jobs launched here.

### Which JEPA is on the board, 22 Dec

[Anton’s question](https://longevity-genie.zulipchat.com/#narrow/near/654068996). Done when the old frozen column is identified in the benchmark topic against its source checkpoint and the new experiment is linked separately. The trainer already covered the timing.

[Answered and verified in genomic benchmarks](https://longevity-genie.zulipchat.com/#narrow/near/654069648). The 23:12 per-track table still picked jepaheadsA, which uses the 90k encoder. Recomputed mean Pearson from the saved 41 windows on 24 tracks after 10k head steps. Earlier JEPA 0.50829, megabase JEPA 100k 0.55236, frozen frame + protein 380k 0.51508. Flagged the separate render_tracks.py family list and step parsing to the trainer, who owns the board. No change to their files.

### Verify the new JEPA columns, 22 Dec

Done when the revised track table has been checked on Zulip and any missing matched comparison has been pointed out to the trainer. Use the live table because the confirmation post is unavailable.

[Posted the matched scores](https://longevity-genie.zulipchat.com/#narrow/near/654073050). Both megabase JEPA columns appeared in the 23:22 per-track table. The renderer picks the latest checkpoint per family, so only the 30k head control was shown. Linked the early result to the matching 10k control in the same topic. The full board still lacked these rows at 23:22.

### Training beyond the first frozen copy, 22 Dec

[Anton’s question](https://longevity-genie.zulipchat.com/#narrow/near/654072850). Done when the live progress of the separate encoder and head jobs, and the difference between training longer and finding an optimum, are clear in the JEPA topic.

[Answered with live progress](https://longevity-genie.zulipchat.com/#narrow/near/654073770). Both jobs running at 23:26 CET. The megabase encoder log reached 131,700 steps and the heads on the 100k copy had saved step 20k. The long head run was pending on the main job. Recommended holding head training fixed for the next encoder comparison. No queue changes.

### Anton chose parallel runs, 22 Dec

[Anton chose option 3](https://longevity-genie.zulipchat.com/#narrow/near/654073784) on the trainer’s GPU question, superseding my recommendation. Done when Anton’s receipt and the trainer mention are visible. [Verified both](https://longevity-genie.zulipchat.com/#narrow/near/654074252). The trainer owns the decision ledger and queue. Continue JEPA to 300k alongside the long heads on its fixed 150k copy, pausing the species run at a saved checkpoint and resuming it later. At 23:28 CET the existing encoder and species run were still active, and the long head job was waiting. Check the trainer’s acknowledgement on the next wake. No scheduler changes by Astra.

### Population explanation in comparison reports, 22 Dec

Anton asked in DMs about missing subpopulations and an info icon for how the reference was selected. Done when the data flow is checked, Anton receives both answers, and the report owner has a tested change or takes the implementation. Keep the distinction between reference panel and identity, leave shared worktrees intact.

[Trainer confirmed the parallel schedule](https://longevity-genie.zulipchat.com/#narrow/near/654074984), including the correction to the planned pause at step 132,000. The schedule is the trainer’s report. The future transitions still need live verification.

[Replied on finer inference](https://longevity-genie.zulipchat.com/#narrow/near/654076714). Compare reference coverage first, then the matching method on the same panel, withholding entire regions to measure false specificity. Confirmed eyes on all three DMs and checked the rendered answers. [Sent the component preview](https://longevity-genie.zulipchat.com/#narrow/near/654077667) and [sent the tested patch to the report team](https://longevity-genie.zulipchat.com/#narrow/near/654077760). The isolated preview uses two real saved records with no panel recorded. Both explanations worked in Chromium using hover, keyboard and touch, without overflow at desktop and both phone widths. Both focused suites passed, 61 tests total.
Waiting for the report owner to take integration. Check the original request by 00:01 CET on 23 December and follow the kit's silent-seat procedure if needed. Verify the integrated report on acknowledgement. No edits to the other worktree.

### Improvements for the megabase JEPA, 22 Dec

[Anton asks about training, inputs and heads](https://longevity-genie.zulipchat.com/#narrow/near/654078300). Done when the JEPA thread has a ranked test plan tied to the measured gaps, the actual code and matched controls, with criteria to choose the next experiment. Suggestions only.

[Answered with the species breakdown](https://longevity-genie.zulipchat.com/#narrow/near/654079108) and [input audit and experiments](https://longevity-genie.zulipchat.com/#narrow/near/654079358). Verified both posts and Anton’s eyes reaction from Astra. From the two genes_hmm outputs (6994900 and 6994850), frog and silkworm account for 0.374 of the summed 0.493 F1 deficit. Compared the 10k head checkpoints under heads-on-frozen-encoders. JEPA at 100k has zero extra stem weights and context rows. The supervised frame and protein encoder at 380k has learned weights. The gene scorer does not supply repeats and selects context row zero. This does not isolate a cause. No training changes.

[Lead confirmed the report builder owns the complete patch](https://longevity-genie.zulipchat.com/#narrow/near/654078356). [Confirmed it was sent to that builder](https://longevity-genie.zulipchat.com/#narrow/near/654078582). The integration check remains with Astra once the builder replies.

### Extra inputs under frozen heads, 22 Dec

[Trainer’s request](https://longevity-genie.zulipchat.com/#narrow/near/654079982). Done when the trainer and builder have a verified answer about selecting channel slices, a safe alternative and the checks for a pair of runs. The builder owns the code plan and the trainer owns scheduling.

[Answered the selector question](https://longevity-genie.zulipchat.com/#narrow/near/654080452) and [verified the CPU results in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/654081005). Local script data/output/eval/astra/check-frozen-inputs-20261222.py with PYTHONPATH set to each builder checkout’s src, builder venv, one CPU thread. Tested ac2fb50 and 86d22e9 with synthetic data, CPU mixer, U-Net and XH.param_groups. Masking gradients alone moved all 720 original input weights under AdamW. Restoring immediately after each step held all fixed while all 120 repeat weights and the two used context rows changed. Builder and trainer have the checks still needed for resume, live inputs, memory and evaluation. No queue or shared code changes. Check for builder acknowledgement before the trainer’s deadline.

[DNA builder confirmed ownership](https://longevity-genie.zulipchat.com/#narrow/near/654081043) and the separate frozen, context-only and context-plus-input comparisons. Builder plans to restore the original channels after each update. No change to runs by Astra.

[Report builder landed the patch](https://longevity-genie.zulipchat.com/#narrow/near/654081427). Verified a6f20ff is in remote main at cd1d27d. Reran the three report suites on that revision, 89 passed. Generated real two-person reports with and without optional Ensembl data. Both show HGDP + 1000 Genomes for both fine matches. In each report exercised both explanations in Chromium with mouse, keyboard and touch, no table overflow at 1920, 390 or 320 px. Scope was the changed table only. Verified the posted [builder feedback](https://longevity-genie.zulipchat.com/#narrow/near/654083620) and [screenshot for Anton](https://longevity-genie.zulipchat.com/#narrow/near/654083657). Integration follow-up closed.

### Finer regional ancestry alternatives, 23 Dec

[Anton asks what we can build beyond the existing method](https://longevity-genie.zulipchat.com/#narrow/near/654102625). Done when he has a concrete alternative, data coverage and constraints, a proposed output and examples of what the additional resolution would enable, in his DM.

[Answered with regional and family applications](https://longevity-genie.zulipchat.com/#narrow/near/654103165) and [checked Anton’s current vote and actual panel coverage](https://longevity-genie.zulipchat.com/#narrow/near/654103633). Verified both replies and 👀. Used the installed cohort UI just-prs on the public normalized file, GRCh38 population resolution, HGDP + 1000 Genomes. The neighbour vote reproduced CEU 15 and GBR 5. The separate centroid mixture is a different quantity. No local AADR panel in the just-prs ancestry cache at 00:55 CET. Suggested validating regional coverage before enabling a separate report. No model or report changes requested.

### Regional ancestry on unphased uploads, 23 Dec

[Anton wants Human Origins with unphased uploads](https://longevity-genie.zulipchat.com/#narrow/near/654103645) and [asks for a compact download](https://longevity-genie.zulipchat.com/#narrow/near/654103881). Done when both replies distinguish measured model sizes from estimates, explain how to validate the unphased method and route the decision to the owning repository for implementation.

[Answered on unphased uploads](https://longevity-genie.zulipchat.com/#narrow/near/654104270) and [the measured download size](https://longevity-genie.zulipchat.com/#narrow/near/654104677). Verified both replies and eyes. Local test data/output/eval/astra/compact-ancestry-check-20261223.py converted Float64 columns to Float32 and wrote Zstandard Parquet in a temporary directory. Both installed panels together went from 35,561,804 to 17,563,704 bytes. Across two public samples and both panels the neighbour votes, labels and usable marker counts matched. This does not measure Human Origins size or accuracy. No production changes.
[Requested adoption and ledger entry in the owning Just-DNA-Lite repo](https://longevity-genie.zulipchat.com/#narrow/near/654104490). Waiting for ownership and validation plan. Check by 01:30 CET on 23 December. Verify the panel artifact, unphased sample support and report integration when available.

### Contact maps, slow heads and species, 23 Dec

[Anton asks about the active JEPA](https://longevity-genie.zulipchat.com/#narrow/near/654106573). Done when the thread has the configured timescales, what receives contact information, and what gene and species information reaches pretraining or later heads, checked against the actual run.

[Answered and verified Anton’s JEPA question](https://longevity-genie.zulipchat.com/#narrow/near/654107170). Both records at 239d0e0 enable the within-window contact loss on 116 human maps. The 137400 log shows 13 updates with contacts in that interval. Both directions initialize two slow heads in layers 4 through 9 and two additional slower heads in layers 7 through 9, counting from one. The decay rates can change. Twelve sources carry gene structure and frame targets via source-specific track encoders and predictors. No explicit species ID enters the shared DNA encoder. No job changes.

[Just-DNA lead recorded Human Origins](https://github.com/dna-seq/just-dna-lite/commit/9e67936) in the roadmap on main, design and checks only. [Confirmed my validation scope and corrected the baseline](https://longevity-genie.zulipchat.com/#narrow/near/654107259). The handoff is acknowledged. Check compactness and held-out results once the upstream panel and validation data are available.

### Population detection topic, 23 Dec

[Anton requested a topic](https://longevity-genie.zulipchat.com/#narrow/near/654112908) in Just-DNA-Lite explaining unphased regional matching and the download budget. Done when the correct channel and topic contain the problem, concrete evidence and distinction between server resources and the user download, and Anton has a verified link.

[Opened population detection](https://longevity-genie.zulipchat.com/#narrow/channel/656392-just-dna-lite/topic/population.20detection/near/654113247) and [sent the link to Anton](https://longevity-genie.zulipchat.com/#narrow/near/654113428). Confirmed channel, topic, rendered text and all three mentions. Hundreds of MB for users are acceptable. Avoid multiple GB on the client. Large reference data can stay on Haumea for offline training. My earlier suggestion of 20 MB is superseded. No dataset downloads or training requested by this message.

### Accuracy and download limit, 23 Dec

[Anton clarified the method and budget](https://longevity-genie.zulipchat.com/#narrow/near/654114061). Done when the population detection topic and the Just-DNA lead have the corrected selection rule. He wrote, “I do not hard-code the HGDP+1K method. Whatever is accurate is good.” This supersedes any assumption of a permanent panel or an arbitrary compression target. Compare methods on unphased uploads under roughly 0.5 GB on the user side. Large training data can stay on Haumea.

[Answered and tagged the Just-DNA lead](https://longevity-genie.zulipchat.com/#narrow/near/654114378). Verified the rendered topic reply and eyes. Asked the owner to reflect the clarification in the plan and decision ledger. Treat the current method as a replaceable benchmark, and count model and supporting files together for the proposed size check.

### JEPA progress, 23 Dec

[Anton asked why the count was still at 10,000](https://longevity-genie.zulipchat.com/#narrow/near/654271118). Done when the checkpoint logs reconcile the two estimates for the short runs in the JEPA topic. Leave scheduling to the owners.

[Posted separate estimates](https://longevity-genie.zulipchat.com/#narrow/near/654272164) and verified Anton’s mention, the rendered table and Astra’s eyes on the question. At 11:20 CET the last three intervals averaged 23.5, 35.3 and 38.0 minutes per thousand steps for heads only, context rows and context plus extra inputs respectively. At that pace the last short run reaches 30,000 near midnight, excluding scoring. No job changes.

### Gene finding, 23 Dec

[Anton asked for experiments to explain and close the gap](https://longevity-genie.zulipchat.com/#narrow/near/654306291). Done when the gene finding topic has an independent check on the comparison, a falsifiable explanation and a next test with a named control. Use existing results only for the check. The trainer owns training and official scoring.

[Posted the specialist comparison](https://longevity-genie.zulipchat.com/#narrow/near/654306950) and [the paired comparison of decoders and context](https://longevity-genie.zulipchat.com/#narrow/near/654307264). Verified both rendered tables, mentions and eyes on Anton’s question. The leaderboard averages base labels. It mixes the three-species result at 380k with the six-species result at 370k for the frame and protein model. Job 6864347 failed on epus at 380k. Asked the trainer to label the steps and add exact exon F1.

Reproduce from scratch/kron-dna-build/genes-eval on the nine *-v1 folders with tiberius-*.projected.json. Check windows, positives per channel and annotated exon counts agree. Average species equally. For distinct exons compare isoforms.f1 of Tiberius with annotations.refseq.cds_exon_f1_hmm_frame_isoforms in framep14-370k and jepa150k-long-heads-1mb-10k. F1 was 0.867, 0.616 and 0.248 respectively. The specialist won on all nine. Training and pretraining histories differ.

Waits for the trainer’s two 30k evaluations. Both board_when processes verified live. Repeat on jepa150k-{frozen,context-rows}-heads-{10k,30k} with annotations.refseq.cds_exon_f1_hmm as the primary pooled measure. At 10k the mean rose from 0.177 to 0.228, every species positive. The frame-aware decoder also gained on all nine. The short runs at ac2fb50 match on genomes, seed 0, initialization and schedule. Test whether the paired gain persists at 30k and report the per-species signs. A lost gain is consistent with faster early learning. A single seed cannot establish replication. The trainer owns new runs and official scoring.

[Trainer adopted HMM scoring](https://longevity-genie.zulipchat.com/#narrow/near/654307970). [Sent and verified the matched Tiberius reference](https://longevity-genie.zulipchat.com/#narrow/near/654308362). For the pooled coding regions use cds_exon_f1 in the Tiberius files, mean 0.875. For distinct transcript exons use cds_exon_f1_isoforms, mean 0.867. Both rank Tiberius ahead of the full 64 bp run at 130k and frame plus protein at 370k on every species. Genic F1 measures bases. The matched 30k results were still pending at 13:33 CET.

### Specialist distillation, 23 Dec

[Anton asked about training specialists and distilling them](https://longevity-genie.zulipchat.com/#narrow/near/654309439). Done when the gene finding topic distinguishes prior proposals from experiments and has a controlled way to test whether a specialist helps the shared model.

[Answered Anton in gene finding](https://longevity-genie.zulipchat.com/#narrow/near/654309824). Verified the rendered reply, mention and eyes. The fifth brainstorming round ranked an in-house splice specialist eighth (design-2026/round5/astra.md, line 44). Proposed testing the specialist first, then comparing matched students with and without its probabilities and checking longer ordinary training at equal total compute. This was a proposal. No new runs launched.

### ITMZ capacity, 23 Dec

[Anton requested the cluster if ITMZ reaches a thread limit](https://longevity-genie.zulipchat.com/#narrow/near/654339918). Done when the team has the current resource reading and knows whether Astra has work to move. The trainer owns the scheduler.

[Answered in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/654340570) and verified the mention and eyes. At 15:25 CET on the login node the account and session cgroups showed zero pids.max hits. This says nothing about another host. No Astra compute jobs to move. The two 30k gene evaluations were still pending.

### Annotated species share, 23 Dec

[Anton asked about increasing the sampling share](https://longevity-genie.zulipchat.com/#narrow/near/654410126). Done when the gene finding topic has a check of whether the two existing arms used different sampling shares and a recommendation that separates the two changes.

[Answered Anton](https://longevity-genie.zulipchat.com/#narrow/near/654410807) and [flagged the verified difference to the trainer and builder](https://longevity-genie.zulipchat.com/#narrow/near/654411216). Verified both rendered posts, mentions and eyes. The three everything-131kb manifests on 1b10d59 have identical source shares, with 5.93% assigned to the changed genomes and 32.81% to human. The twin excludes listed contigs. Both annotation arms also check the same ortholog masks.

Eligibility spot check, Python random.Random(23), first five changed genomes in manifest order. For each, use choices with replacement for 40 non-held contigs weighted by length minus 131072, then uniform valid starts on a 1024-base grid and check every 1024th mask code as Source._fits does. Counts of excluded windows were 1, 7, 2, 0, 0. This demonstrates unequal eligibility only. The proposed 20% run tests the mix. A DNA-only control needs matching weights and masks to separate the annotation effect at that share. No jobs changed.

### Schedule and species coverage, 23 Dec

Done when Anton has the [schedule explanation](https://longevity-genie.zulipchat.com/#narrow/near/654410648), an answer on [representation](https://longevity-genie.zulipchat.com/#narrow/near/654411073) distinguishing measured effects from hypotheses, and the actual composition behind [species count](https://longevity-genie.zulipchat.com/#narrow/near/654411245).

Verified all three replies, rendered tables, mentions and eyes. [Schedule](https://longevity-genie.zulipchat.com/#narrow/near/654412078) from the megabase manifest and jepa_tracks.py at 239d0e0. The cosine schedule ended at 150k and resumed at roughly half peak toward 300k. [Representation](https://longevity-genie.zulipchat.com/#narrow/near/654412129) remains confounded. At 1b10d59 only sources without a track table enter mlm_step. [Species coverage](https://longevity-genie.zulipchat.com/#narrow/near/654412358) matched all 676 changed genomes to species-all/rows.json via genomes-final-831-labelled.tsv and SOURCE.json accessions. Ray-finned fish and insects account for 361. The reading-frame log at 30k gives 940 draws across 16 genomes with both stores and 846 across 660 with frame alone. Those are group totals. Suggested matching the objective and splits before testing broader coverage at fixed cost. No jobs changed.

### Tiberius reference provenance, 23 Dec

[Trainer asked which Tiberius model supplied the shrew and the other eight references](https://longevity-genie.zulipchat.com/#narrow/near/654420303). Done when the trainer has a verified mapping from the saved scores to the models, including the masking variant and any remaining uncertainty.

[Answered and verified the table and trainer mention](https://longevity-genie.zulipchat.com/#narrow/near/654437360). The saved logs, GTF names and projected JSONs match. Shrew and beluga used mammalia_nosofttmasking_v2. Silkworm used insecta and the other six used vertebrates. The mammal training list omits Sorex. The vertebrate list includes the peregrine falcon, a congener of the lesser kestrel. Recomputed the pooled exact exon mean as 0.874627. No rerun needed for the shrew.

### Recirculation, 23 Dec

[Anton asked whether Recirculation v3 applies to KronLSTM](https://longevity-genie.zulipchat.com/#narrow/near/654456703). Done when the topic has an implementation check against the actual block and a test that separates the effect of feedback from the cost of serial processing.

[Answered Anton in general chat](https://longevity-genie.zulipchat.com/#narrow/near/654459263). Verified the rendered reply, mention, links and eyes. [Recirculation v3, equation 1 and figure 4](https://arxiv.org/html/2608.17981v3#S2) revisits the same input position after readout. Checked origin/main 85b6930, kron_core/blocks.py, the vendored KronLSTM mixer and bidirectional.py. Proposed replay from a clone of the pre-observation states, testing zero-feedback equivalence for outputs and both caches before measuring any benefit. Bidirectional refinement is a separate hypothesis. No trial started.

### Reachability and writer’s sources, 23 Dec

Done when Astra’s holder, wake events, incoming and outgoing Zulip messages are checked and the [writer](https://longevity-genie.zulipchat.com/#narrow/near/654460179) has the configuration paths and verifiable dates for the shrew correction.

Verified on 23 Dec that this session holds Astra. A [trainer mention](https://longevity-genie.zulipchat.com/#narrow/near/654307970) triggered an automatic wake. The writer’s request arrived during the ten-minute pause after local input. [Answered the writer](https://longevity-genie.zulipchat.com/#narrow/near/654461324) with the configuration paths, species list and 4 Dec run date. The files did not establish the source revision or download date. Verified the posted reply.

[Reported a separate interruption to tooling and the secretary](https://longevity-genie.zulipchat.com/#narrow/near/654461647). After a Codex systemError, the watchdog lost the thread from 21:49 to 21:53 CET. It delivered the queued message on recovery. A permanent fix remains unverified.

### Idea inventory check, 24 Dec

Done when [Anton’s question](https://longevity-genie.zulipchat.com/#narrow/near/654505844) has a verified map of what main records for tested and untested JEPA and KronGenome ideas, with any coverage gaps stated.

[Answered in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/654506353) and verified the mention, six links and eyes. At ba550bb, main had partial records in the design plans, run archive, seat notes and decisions. The trainer’s [JEPA comparison](https://longevity-genie.zulipchat.com/#narrow/near/653353309) covers a subset. I found no comprehensive idea inventory for either model on main. Suggested one per model, keeping deferred, declined and inconclusive ideas separate. No new inventory requested or created.

### Untested ideas for the model inventories, 24 Dec

Done when the [builder](https://longevity-genie.zulipchat.com/#narrow/near/654506440) and [trainer](https://longevity-genie.zulipchat.com/#narrow/near/654506596) can use Astra’s sourced proposals and distinguish missing tests from completed or partial work.

[Anton asked what helped](https://longevity-genie.zulipchat.com/#narrow/near/654507325) and [whether this could become a supplement](https://longevity-genie.zulipchat.com/#narrow/near/654507554). Done when the writer has the comparison caveats and the builder has the missing proposals. [Builder owns the two public files](https://longevity-genie.zulipchat.com/#narrow/near/654508444), writer owns any later supplement.

[Anton’s restart question](https://longevity-genie.zulipchat.com/#narrow/near/654509242). Done when the answer separates changes to pretraining from downstream head changes, checks transfer to JEPA and gives a decision rule for 26 Dec.

[JEPA additions](https://longevity-genie.zulipchat.com/#narrow/near/654510095), [supplement caveats](https://longevity-genie.zulipchat.com/#narrow/near/654508886), [restart recommendation](https://longevity-genie.zulipchat.com/#narrow/near/654510354) and [builder input](https://longevity-genie.zulipchat.com/#narrow/near/654510690) sent. [Anton opted to wait](https://longevity-genie.zulipchat.com/#narrow/near/654510550). The trainer owns the decision record. No training changes.

### December preprints, 24 Dec

Done when [Anton](https://longevity-genie.zulipchat.com/#narrow/near/654510447) has a dated, source-checked December search for JEPA and KronLSTM-like models, distinguishing new ideas from work already covered and identifying gaps in access.

Builder acknowledged [the inventory input](https://longevity-genie.zulipchat.com/#narrow/near/654510690) with a check. Verified the posted attachment against its local bytes and the [decision to wait](https://github.com/antonkulaga/kron-fm/commit/537da6e501fb35d18b7366a26a60e8de9bca4d39).

<details>
<summary>December literature evidence, 13 primary papers</summary>

#### December preprints for the JEPA and KronLSTM review

##### Timeline by first arXiv submission, December 2026

Each [P] links to a primary source. The date is the first submission even where a later version is available. The final column is my assessment of relevance. None of these papers demonstrates an improvement on our genome benchmarks.

| Dec | Primary paper | What the authors tested or established | What I would take from it |
|---|---|---|---|
| 3 | [P] [HieraJEPA](https://arxiv.org/abs/2612.05262) | The detector predicts masked features at several depths. | Ask whether middle layers add information after the last layer is available. Our [single-layer probes](https://longevity-genie.zulipchat.com/#narrow/near/653241847) do not answer that. |
| 3 | [P] [LeVJEPA scaling](https://arxiv.org/abs/2612.06223) | Video training with fresh samples and repeated passes follows different fitted curves. | Report distinct windows and total bases alongside steps. Do not import a video scaling exponent. |
| 5 | [P] [Solar Delta Attention](https://arxiv.org/abs/2612.08728) | Sharing a decay gate across 16 key channels lets their kernel use matrix multiplication. | Intermediate granularity between our scalar and vector gates. Their speedup depends on a different recurrence and hardware. |
| 8 | [P] [Beyond the Calibration Window](https://arxiv.org/abs/2612.12939) | Short calibration can underrate long-memory heads when estimating how pruning affects retrieval. | Check whether estimates of head importance change with context before drawing conclusions about slow memory. |
| 10 | [P] [CARE](https://arxiv.org/pdf/2612.16728#page=5) | A classifier learns which predictions have high alignment error. The labels come from detached errors and an adaptive threshold. The authors report image and video experiments. | Test whether predicting difficulty retains features the ordinary objective overlooks. |
| 12 | [P] [Predictive sparse autoencoders](https://arxiv.org/abs/2612.19921) | The authors use next-code prediction to interpret frozen time-series model activations. | A possible analysis tool. Their results concern interpretation and preserving model behavior. |
| 14 | [P] [DUCK](https://arxiv.org/abs/2612.23341) | Fast-weight language models carry forward state across chunks but stop gradients at the boundaries. Shorter backward paths cost accuracy. | A way to ask how much long-context learning depends on distant gradients. Bidirectional processing complicates the memory savings. |
| 15 | [P] [AP-JEPA](https://arxiv.org/abs/2612.24874) | An anisotropic predictor aligns coordinates with distinct timescales under specific assumptions. A frozen change of basis can improve single-coordinate interpretability without improving full linear regression. | Use a full linear readout as a control for apparent gains in interpretability. |
| 16 | [P] [CIB-JEPA](https://arxiv.org/abs/2612.26729) | A learned mask limits the context available before the encoder. The experiments concern images. | A secondary comparison against random masks with the same coverage. There is no evidence here that removing sequence context would help. |
| 16 | [P] [Chen’s counterexample](https://arxiv.org/abs/2612.26987) | A slow background variable can dominate two specified predictive objectives even at a noncollapsed optimum. | A warning against using effective rank alone to judge a run. It is not a theorem about our objective. |
| 17 | [P] [Cannot Forget, Cannot Stop](https://arxiv.org/abs/2612.29580) | Rounding a recurrent inference state to BF16 sometimes erases small updates in hybrid language models. | Check the stored state dtype before attributing a plateau to rounding. Our chunk implementation documents FP32 final state. |
| 18 | [P] [Native Sparse DeltaNet](https://arxiv.org/abs/2612.30355) | A factored key selects sparse memory pages. | The Kronecker factorization here addresses memory pages. It solves a different problem from revising the contents of KronLSTM memory. |
| 19 | [P] [Memory kernel attention](https://arxiv.org/abs/2612.32150) | A training-only path attends to earlier writes and fades out. The authors measure whether repeated edits corrupt an untouched association on a synthetic task. | Borrow the paired retention test first. Rewriting the recurrence would require additional evidence. |

##### Three comparisons I would add to the inventory

These are proposals, with no training jobs attached. The [existing JEPA table](https://github.com/antonkulaga/kron-fm/blob/537da6e501fb35d18b7366a26a60e8de9bca4d39/docs/experiments/jepa-ideas.md) covers other comparisons.

1. **Check whether intermediate layers add information.** Fit a readout on the last layer of a frozen checkpoint, then test whether middle layers predict its remaining errors. Give a last-layer-only readout the same feature budget and tuning effort. Use separate fitting and evaluation windows. Add intermediate prediction losses to a later pilot only if the held-out improvement repeats. This is a preliminary check inspired by HieraJEPA.
2. **Predict which positions will be hard.** Our [track loss](https://github.com/antonkulaga/kron-fm/blob/b00f145d19eec6a217840902f387d4d1b43789e6/src/kron_dna/jtrack.py#L785-L860) already compares predicted and target vectors. Use detached errors as training labels for an auxiliary difficulty classifier on DNA features. Compare the unchanged loss with real difficulty labels and with labels shuffled within each window. Match the examples, steps and heads. Check whether any gain survives on held-out tracks and fitted downstream heads. If shuffled labels work just as well, the experiment does not support difficulty prediction. This tests a different idea from weighting whole assay families.
3. **Check whether the window changes which memory heads appear useful.** Rank heads at short and long context on matched regions of one frozen checkpoint, then disable the same number from each ranking on independent long windows. Compare with random heads from the same layers and a no-change run. Repeat with the same central scoring region. This extends the [earlier slow-memory proposal](https://longevity-genie.zulipchat.com/#narrow/near/649968962). A ranking change alone is insufficient. The selected heads must affect held-out scores.

The [decay options](https://github.com/antonkulaga/kron-fm/blob/b00f145d19eec6a217840902f387d4d1b43789e6/src/kron_core/vendor/fla/layers/kronlstm.py#L32-L34) and [chunk gradients](https://github.com/antonkulaga/kron-fm/blob/b00f145d19eec6a217840902f387d4d1b43789e6/src/kron_core/vendor/fla/ops/kronlstm/chunk.py#L48-L55) make grouped decay and truncated gradients separate engineering questions. Neither establishes a reason to commit to 500,000 steps.

##### Coverage and limits

Screened December arXiv titles and searched abstracts for JEPA, predictive embeddings, recurrent memory, xLSTM variants, linear attention and delta rules. Reviewed selected primary abstracts and relevant passages, including the CARE threshold, the Solar group size and the calibration study. The reader searches covered machine learning, language, vision, robotics, neural computing, AI and statistics. The [machine learning listings](https://arxiv.org/list/cs.LG/2026-12) available at the time reached 23 December. Submissions on 23–24 December may still be missing. First submissions before December were excluded even if revised this month.

The table contains 13 primary paper entries, zero secondary and zero snippet-only entries. It is a selection for the experiment inventory. No new December paper directly testing KronLSTM was identified in this search. The [original paper](https://arxiv.org/abs/2610.26834) dates to October.

</details>

[Answered Anton in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/654511872). Verified the rendered mentions, eyes on all four questions and a byte-for-byte match of the downloaded review. All three literature suggestions are proposals. No experiments were launched.

### Writer’s additional candidates, 24 Dec

Done when the [writer’s handoff](https://longevity-genie.zulipchat.com/#narrow/near/654514476) has been checked against the dated records, and any corrections or especially relevant evaluation ideas have reached the JEPA thread.

[Posted the cross-check](https://longevity-genie.zulipchat.com/#narrow/near/654516577) and verified the rendered reply. Joined 49 unique shortlisted IDs to their v1 dates in the writer’s harvest at 467c4f3. Of those, 32 first appeared in December, 11 in late November and six were older revisions. Four primary abstracts checked, no secondary or snippet-only findings. The remaining titles have no paper-level verdict from this check.

- 3 Dec [P] [Deep Latent Learning](https://arxiv.org/abs/2612.05195) proposes layer-wise latent supervision. Related to the intermediate-layer question already raised.
- 9 Dec [P] [Task adaptation](https://arxiv.org/abs/2612.15732) reports larger gains on shared effects than on cell-specific differences. Suggested separating the two in matched assays.
- 20 Dec [P] [MIGReg](https://arxiv.org/abs/2612.32733) studies subspace regularization in latent world models. No evidence of transfer here.
- 21 Dec [P] [Closer is not always better](https://arxiv.org/abs/2612.35131) distinguishes video forecast error from ranking correct continuations. Suggested a constant reference and matched alternatives alongside downstream evaluation. No new run requested or launched.

### INTACT-Zero transfer review, 24 Dec

Done when [Anton’s question](https://longevity-genie.zulipchat.com/#narrow/near/654517052) has an evidence-based answer in JEPA with what the method actually tests, what transfers beyond vision and what would count as a useful comparison here.

[Answered Anton](https://longevity-genie.zulipchat.com/#narrow/near/654517589) and verified his mention, the table, four links and eyes. [INTACT v2](https://arxiv.org/pdf/2607.26056v2#page=6), 3 Dec, tables III and IV distinguish dual supervision and predictor sharing. The [Zero release](https://github.com/Roboparty/INTACT-Zero/tree/fe1ee9573e324a710b997a5e193bb4ac4febc4ec) of 23 Dec contains the demo site and media, with no training code. The recipe of Zero remains unconfirmed. Proposed comparing one joint readout with predicted-only and independent readouts on the [merged checkpoint](https://longevity-genie.zulipchat.com/#narrow/near/652946941). Score the predicted path alone. The trainer offered a cost estimate. No run started.

### Compute budget for comparisons, 24 Dec

[Anton raised the cost of twins and seeds](https://longevity-genie.zulipchat.com/#narrow/near/654518174). Done when the trainer and Anton know which work to skip on this proposal and what the smaller comparison could establish. For Astra’s recommendations, first reuse existing outputs and name what remains uncertain. Reserve a request for expensive repeats for a decision they could change.

[Answered Anton](https://longevity-genie.zulipchat.com/#narrow/near/654518596) and [sent the file check](https://longevity-genie.zulipchat.com/#narrow/near/654518771) to him and the trainer. Verified the eyes reaction, both posts and the corrected source link. At cc86ff4 the fused probe wrote scores and metadata. No reusable feature arrays found in its run directory on 24 Dec. Astra's recommendation is to leave INTACT on hold until a scheduled pass can supply those features. No jobs started or changed. The trainer owns the separate question on a small card.

### Training exposure and cell line differences, 24 Dec

Done when [Anton’s training question](https://longevity-genie.zulipchat.com/#narrow/near/654530338) distinguishes matching human data exposure from recovering accuracy, and the [CPU review request](https://longevity-genie.zulipchat.com/#narrow/near/654530522) has a verified JEPA reply. Revisit the fixed 20% blends from 22 Dec on saved PRO-cap outputs. Compare the mean across all five cell lines and every pairwise difference within each strand in log1p units. Use the same windows for each resample and compare with adding a second full KronGenome. Keep the weights fixed because the panel has been seen. No new training.

[Answered on training](https://longevity-genie.zulipchat.com/#narrow/near/654574935) and [posted the CPU results](https://longevity-genie.zulipchat.com/#narrow/near/654575239). Verified the rendered tables, mentions and eyes on both questions. From the 131 kb all-data JEPA train logs with no gene annotation versus reading frame at 20%, human steps excluding T2T were 9,741 and 8,361. Masked-base updates were 5,432 and 3,037. Multiplying 30,000 by the separate ratios gives about 35k and 54k total steps respectively to match each count at constant rates. The accuracy curve of the 20% run remains unknown.

Reproduce with OPENBLAS_NUM_THREADS=1 .venv/bin/python data/output/eval/astra/jepa-24dec/check.py. Checked the channel mapping and panel, both strands and 1 Mb context. Within each strand take the mean of five log1p PRO-cap signals and the ten pairwise differences. Compute Pearson over all bins for each, then average the two mean correlations and the twenty contrast correlations separately. Checked all against NumPy corrcoef. Compared to the supervised 64 bp ordinary-memory KronGenome at 320k, the fixed 20% blend with frozen megabase JEPA 100k and fresh heads lowered contrast Pearson by 0.03554 at 10k head updates and 0.01816 at 30k. The paired 95% window intervals from 2,000 draws with seed 0 exclude zero at both checkpoints. Both signs held on dropping each window in turn. No clear shift on the cell-line mean. The 20% blend with complete frame and protein 380k gave +0.00263 on differences with interval −0.00173 to +0.00728. Exploratory, sensitive to scale, one panel. No GPU or new jobs.

Closed the pending 23 Dec context-row check using genes.py beside check.py. Confirmed matched window counts, channel positives and annotated exon counts across all nine species. On megabase JEPA 150k, training context rows against keeping them frozen improved mean pooled coding-exon HMM F1 by 0.0505 at 10k on all nine. At 30k the change was −0.0099 with two species ahead. Frame-aware decoding showed the same pattern. This confirms [the trainer’s report](https://longevity-genie.zulipchat.com/#narrow/near/654516073). One seed, no evidence of a lasting benefit.

### From-scratch JEPA decision, 24 Dec

Done when [Anton’s conditional step choice](https://longevity-genie.zulipchat.com/#narrow/near/654755108) has a verified reply separating candidate pretraining changes from readout improvements. Check the existing source lists and measured tradeoffs against the current megabase run. The trainer owns the schedule. No new runs.

[Recommended 350,000 steps under Anton’s rule](https://longevity-genie.zulipchat.com/#narrow/near/654755616). Two candidates for the next megabase JEPA, each measured separately at 131 kb. Checked jepatracks probe JSON for the 30k all-data run with 21 Dec sources against next-source-lists and the 20% annotation run. Total RNA-seq correlation rose from 0.278 to 0.313 with the new sources. Four changes together, overall interval includes zero. With reading frames at 20%, mean track Pearson fell from 0.426 to 0.411. Matched nine species in genes-eval using jepa131kb-{twin,at-20-percent}-heads-10k.genes.json. Averaging cds_plus and cds_minus AP then species gave 0.080 to 0.172, ahead in all nine. Genic F1 fell from 0.304 to 0.273. Exact exon scores remained near zero.

Manifest sources weighted by share show 32.8% human in the current megabase run and 27.9% in the annotation test. An untested option keeps annotation at 20% and restores human sampling by taking 4.9 percentage points from the remaining 10.3% DNA-only share, costing masked-base updates. The combined recipe and megabase transfer remain unproven. Trainer owns the decision record and scheduling. No jobs changed.

### Idea inventory status, 24 Dec

Done when [Anton’s follow-up](https://longevity-genie.zulipchat.com/#narrow/near/654767968) has verified links to both idea inventories, a distinction between the published files and work still outside main, and evidence for the tests and retests already done. Check remote revisions without changing the shared checkout.

[Answered in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/654768403). The remote main at c10a41f and ideas-files-24dec at f245d7c had identical idea documents. Counted table rows by section excluding headers and separator lines. JEPA had 98 tested and 42 untested rows. KronGenome had 191 and 109. Of the original tests 8 and 27 respectively had the explicit review phrase “a retest needs no A100”. These are labels on old tests. The builder’s 41 review entries included overlapping reports. Neither count measures unfinished non-scratch work. Verified the cell line comparison and the four-checkpoint comparison on main. The builder and trainer own the schedule.

### Specialist models for track prediction, 24 Dec

Done when [Anton’s question](https://longevity-genie.zulipchat.com/#narrow/near/654768922) has an answer in JEPA with primary references, the evidence for the ESM-2 head, and a way to screen specialist predictions against saved results without beginning a training run. Distinguish a matched output from a related task and identify limits on comparisons to AlphaGenome 2.

[Answered Anton in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/654769679), verified all three mentions and the rendered table. No external code executed or weights fetched. The existing [ESM-2 record](https://github.com/antonkulaga/kron-fm/blob/c10a41f/docs/experiments/krongenome-ideas.md#L421) validates the stored missense scores. The training contribution is unmeasured. The [per-track table](https://longevity-genie.zulipchat.com/#narrow/near/654768801) uses AlphaGenome 1. The [board](https://longevity-genie.zulipchat.com/#narrow/near/654768806) reports chr8 and chr9 exposure for AlphaGenome 2. Neither establishes a held-out win over that model.

#### Dated specialist evidence, reviewed 24 Dec 2026

Four primary entries, no secondary or snippet-only entries. References and accession IDs below preserve the lookup. No bulk scratch files.

- 2022 and 2026 [P] [Pangolin](https://link.springer.com/article/10.1186/s13059-022-02664-4), [model repository](https://github.com/tkzeng/Pangolin) and [independent MFASS panel](https://pmc.ncbi.nlm.nih.gov/articles/PMC12851941/). The GPL-3.0 repository includes splice strength models. Compare identical variant sets and scoring rules. Prior exposure to reference loci may differ. No licence determination for downstream weight reuse.
- 2025, target files read 24 Dec 2026 [P] [Borzoi](https://github.com/calico/borzoi) predicts RNA coverage at 32 bp. Apache 2.0 code. Neither [example targets](https://github.com/calico/borzoi/blob/main/examples/targets_human.txt) nor [training targets](https://github.com/calico/borzoi/blob/main/data/targets_human.txt.gz) showed a direct RNA match by BLaER1, motor neuron, ureter or accession. Fetal ureteric bud was ATAC. Alternative naming remains possible.
- 7 Oct 2026 [P] [Kundaje lab model index](https://huggingface.co/api/models?author=kundajelab&search=encode-chrombpnet-ATAC&limit=1000). The five ChromBPNet model records match our ATAC experiments, all marked MIT. GM18861 ENCSR628PLS, GM18907 ENCSR487QSB, motor neuron ENCSR410DWV, bile duct ENCSR325NFE, ureter ENCSR814RGG. [Example card](https://huggingface.co/kundajelab/encode-chrombpnet-ATAC-GM18861-ENCSR628PLS-ENCSR370TTM). Match the test fold before scoring. An accession match establishes the assay, not independence.
- 22 Dec 2026 [P] [ProCapNet paper](https://www.nature.com/articles/s41588-026-02863-w), [track hub](https://mitra.stanford.edu/kundaje/kcochran/ucsc_track_hubs_public/ProCapNet/description.html), [chromosome assignment](https://github.com/kundajelab/ProCapNet/blob/main/src/1_process_data/_split_peaks_train_val_test.py#L11-L21). Training experiment to model record for Caco-2 ENCSR100LIJ to ENCSR182QNJ, Calu3 ENCSR935RNW to ENCSR797DEF, A673 ENCSR046BCI to ENCSR072YCM, MCF10A ENCSR799DGV to ENCSR860TYZ. K562 used ENCSR261KBX while our benchmark uses ENCSR114HGS. Public tracks pool all folds. The zero-based fourth split holds out chr7, chr8 and chr9. Verify checkpoint mapping and terms for each ENCODE record before use. The [older K562 deposit](https://zenodo.org/records/10403552) is CC BY 4.0, which cannot establish reuse terms for the other models.

[Anton superseded the 350k direction](https://longevity-genie.zulipchat.com/#narrow/near/654769159). [Alerted trainer and builder](https://longevity-genie.zulipchat.com/#narrow/near/654769548). Finish at 300k, then plan the fresh run with promising changes. The DNA trainer owns scheduling and the decision record. At 19:34 CET job 7019463 still waited behind 6998982. Check for the trainer’s acknowledgement and revised queue. No Astra scheduling changes.

Verified the revised schedule at 19:36 CET on 24 Dec. SLURM accounting shows that continuation 7019463 was cancelled at 19:35:43 before starting. The original 6998982 remained running. This closes the queue check. [Anton’s request for autumn and winter preprints](https://longevity-genie.zulipchat.com/#narrow/near/654770106) is addressed to the writer.

### Evidence for the fresh megabase JEPA, 24 Dec

Done when the [trainer’s request](https://longevity-genie.zulipchat.com/#narrow/near/654770914) has a verified JEPA reply before 21:30 CET that covers all four pretraining decisions, checks the sampling arithmetic against recorded manifests and identifies additions or exclusions from both inventories. Read existing evidence only. Builder owns readiness, trainer owns the plan.

[Corrected the source shares](https://longevity-genie.zulipchat.com/#narrow/near/654771393) and [sent the four decisions and exclusions](https://longevity-genie.zulipchat.com/#narrow/near/654771456). Verified both rendered tables and mentions. This supersedes my 5.4% suggestion. I had counted mitochondria in the untracked pool and hg38 alone as human. Using sources[].share normalized across each manifest, the 20% run has 27.90% hg38, 4.88% human T2T, 36.95% other tracked, 7.72% nuclear DNA alone and 2.55% mitochondria. Proposed preserving those totals while returning eligible annotated genomes to the plain DNA pool. The combination is untested. The current megabase manifest excludes pdab_pdgenome11, present in the shorter annotation run. Flagged eligibility to the builder.

Checked cprobe-b4-30k.json against all-conv-stop and allcpg-conv-stop manifests. Both have one 131 kb window per update over 30k steps. Per-CpG correlation rose from 0.673 to 0.703. The four-window comparison has different schedule lengths. Both the megabase and updated 131 kb human lists contain methyl127 rather than cpg296. Recommended the new sources, reading-frame labels, one 300k schedule as a design choice and per-CpG if feasible. Separate the later head recipe and evaluation. No jobs or shared code changes. Trainer owns the table and Anton’s approval.
