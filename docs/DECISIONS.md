# Decisions — kron-fm

The person's calls on this repository's work and rules, one entry each (the seats kit's base, D267). A later call that
changes one names it as amended; entries are never edited. Started 12 Dec 2026 by the DNA trainer with the calls of
11 Dec; earlier calls live in the Zulip topic `#kron-fm > human decisions`.

## D1 — The benchmark board ranks every model on the same tests (2026-12-11)

Anton asked whether the board's mean rank could be trusted when AlphaGenome lacks some tests ("my major issue if I can
trust the rank calculation ... or because of this ommisions it is commputed wrongly?"), then: "so then recompute the
benchmark table with what you recommend". Decided: the headline rank, which sets the order and the medals, uses only
the tests every model has (binding, HAR, MFASS); a second column ranks our own runs among themselves on all five tests
(adding both gene-finding tests). Why: a mean over different test sets favoured whichever model skipped its weak tests.
Rejected: one mean rank over the tests each model has (the old board).

## D2 — AlphaGenome-gap fine-tunes run one after another; 32bp 8 Dec keeps its card (2026-12-11)

Asked whether to stop "32bp, 8 Dec" so a second A100 could run the fine-tunes in parallel, Anton: "I do not think
training with two cards will speed things up too much". Decided: the run keeps training; the fine-tunes run in series.
Rejected: stopping it for a second card. (The first fine-tune then fit on 2080 Ti cards, so no A100 was needed.)

## D3 — Try AlphaGenome zero-shot on gene structure (2026-12-11)

Anton: "but if it is far out of trianing can we at least try? Maybe its zero shot is good". Decided: score AlphaGenome
on our gene-finding species zero-shot, first its splice sites (average precision beside our splice head), then gene
structure through our decoder if the first carries over; evaluation only, as its terms require. Rejected: leaving its
gene-finding cells as "not run".

## D4 — Answered questions are marked on the question itself (2026-12-11)

Anton, in `human decisions`: "what I want is to edit and put the first checkbox or similar icon before the question so
I will scan visually". Decided: each seat edits its own question message to open with ✅ (or ↩️ when withdrawn) once
answered, and posts new questions as kept messages so they can be edited. Rejected: a closing line only.

## D5 — Wait for a stronger teacher before distilling (2026-12-14)

[Anton in brainstorming](https://longevity-genie.zulipchat.com/#narrow/near/649945390) wrote
“I think for thee distilation to be efficient we should wait a bit for our best model to improve even more”.
Defer distillation from the current checkpoints until a better teacher is available.
Starting now would spend compute preparing targets that we expect to replace.
The current checkpoints remain useful for inspecting the memory heads.

## D6 — Run a separate refit from the 380k frame + protein checkpoint (2026-12-14)

Anton [answered](https://longevity-genie.zulipchat.com/#narrow/near/650028017)
“yes, refit” to [the trainer’s proposal](https://longevity-genie.zulipchat.com/#narrow/near/650027314).
The trainer will keep the original checkpoint and test one refit for about 10,000 steps.
The alternative was to reserve the card for inspection and wait for the newer runs.
The refit tests whether further training helps the strongest current checkpoint use
distant context and improve held-out predictions. A comparison with the unchanged
checkpoint measures the combined effect of extra training, reweighting and a new schedule.

Anton [added](https://longevity-genie.zulipchat.com/#narrow/near/650028854)
“if refit will be scussessful I assume the fromscratch models shoul dhave it by default and we also update the paper”.
If the refit succeeds, include it by default in future runs trained from scratch
and report the comparison in the paper. The refit alone cannot establish
whether changing the weights from the first step would help.

## D7 — Use validated transcript splicing for cross-species benchmarks (2026-12-15)

[Anton in general chat](https://longevity-genie.zulipchat.com/#narrow/near/650292574)
wrote “Such benchmarks must be only on validated transcript splicing”.
This applies outside human, mouse and other well-annotated species.
The decision concerns evaluation and leaves training data unchanged.

Scoring every annotated splice site can reward a model for reproducing
errors shared by the training and evaluation annotations. The alternative
of accepting all RefSeq annotations as validated therefore falls short.
Existing scores against unfiltered RefSeq measure annotation agreement.
Report them separately from scores based on validated splicing.

## D8 — Use different evidence criteria for splicing training and validation (2026-12-15)

This amends D7 and extends the decision to training. Anton
[asked](https://longevity-genie.zulipchat.com/#narrow/near/650292849)
“can we train only on high-quality splicing as well” and
[chose](https://longevity-genie.zulipchat.com/#narrow/near/650292927)
“I think for training 2, for validation 3” from the
[three options](https://longevity-genie.zulipchat.com/#narrow/near/650290582).

- Training includes curated transcripts and transcripts with RNA-seq
  support for every intron. Anton considers human and mouse high quality
  and wants experimental evidence in other species.
- Validation is limited to species with deep experimental annotation.
  The final species list remains open.

Using all annotations risks learning errors shared across reference sets.
Using the same species restriction for training would discard supported
examples from less studied species. Keep curation and experimental support
distinct in reports. A known accession alone does not establish that every
junction was observed.

## D9 — Assess validation evidence per transcript across all species (2026-12-15)

Anton [clarified](https://longevity-genie.zulipchat.com/#narrow/near/650294613)
“I would say transcripts, we will get such transcripts from all species,
probably it will be a small percentage”. This supersedes the species
restriction in D8. Its training decision stands.

Every species is eligible. Validation requires experimental evidence for
the transcript. A species filter would exclude supported transcripts in
sparsely annotated species. The qualifying share may be small. An empty
set for a species means that its score is unavailable. The exact evidence
rule remains open. Anton did not specify an accession prefix as a proxy.

## D10 — Lend generative art one A100 for the current experiments (2026-12-15)

Anton asked, “Please, let generative art keep one A100 for the art
experiments” (Zulip 650461457). He had specified “for the next several
hours” and allowed direct coordination with the art lead or a relay via
the secretary (650459493). The art trainer reported that the experiment
needed more memory than the 11 GB cards offered (650449345). Keeping
all A100s reserved for genomics would leave that experiment waiting.
This temporary exception covers one card. The job owners coordinate
the handover separately.

The art trainer withdrew the request at 19:04 CET (Zulip 650466969)
after the video ran on four 11 GB cards. Slurm recorded job 6882999 as
completed. The team used no A100 under this exception and will ask again
if a future run needs one.

## D11 — JEPA is a model of its own across genome and tracks (2026-12-18)

[Anton in general chat](https://longevity-genie.zulipchat.com/#narrow/near/651794832) wrote
“Proper JEPA should deal with genomics and tracks and not synthetic things like loss of the main model”,
after asking “can we train JEPA encoder without the main model, just with genomcis and tracks?”
([651792502](https://longevity-genie.zulipchat.com/#narrow/near/651792502)).

A JEPA of ours is a separate model: a DNA encoder, a track encoder and a predictor from DNA states to
the track encoder's states, trained from random weights on the genome and track stores, with no
supervised heads, no U-Net decoder and no hidden-base loss. SADL (arXiv:2611.21596) is added to the
regulariser on both encoders. It is read by simple readouts fitted on the frozen DNA states.

Rejected: the latent loss as an add-on to the supervised model with the model's own states as target.
In four attempts it gave no gain on any benchmark and lost a dimension twice (the writer's record,
[651795089](https://longevity-genie.zulipchat.com/#narrow/near/651795089)); it stays in the paper as a
negative result. One A100 run may be paused for the new model once its code has passed a short test on
a small card ([651795385](https://longevity-genie.zulipchat.com/#narrow/near/651795385)).

## D12 — Every species with good tracks goes into training, JEPA and regular (2026-12-18)

Anton: "if we add species we should add all the good quality tracks we can get on it"; "advanced
cross-species tracks must be available not only for new JEPA but also for regular training"; "we have
to harmonize tracks between cross-species so cell types for human/mice can give hints for … rat or cow"
([651885907](https://longevity-genie.zulipchat.com/#narrow/near/651885907)).

Every track set we hold for a species enters both the genome-and-tracks JEPA and the supervised
KronGenome recipe, after a quality check, with the same cell type in two species trained as one output
where the measurements are of one kind. `scripts/kron_dna/runs/store_audit.py` runs before each launch;
its bar is no unused set beside the mouse strains held out on purpose.

Rejected: adding a species' genome for its DNA alone while its measured tracks stay on disk, which is
what the runs of 6 to 10 December did with cattle, rat and the 14 mammals' liver sets.

## D13 — Tracks are read at the finest resolution they are stored at; methylation per CpG (2026-12-18)

Anton: "if we have finer resolution why do we make them larger"
([651886764](https://longevity-genie.zulipchat.com/#narrow/near/651886764)); "for bisulfite we have to
go 1bp level" ([651892453](https://longevity-genie.zulipchat.com/#narrow/near/651892453)); "we need per
CpG as it is imporant for aging" ([651892895](https://longevity-genie.zulipchat.com/#narrow/near/651892895)).

32 bp is the ceiling for a sharp assay (ATAC, RNA-seq, TF ChIP), never a target: a set stored finer is
read finer (8 bp where it exists, single bases for the per-base sets). Methylation is trained per CpG
site, at the site's own base. Histone marks stay at 128 bp, as in human.

Rejected: binning every set to one common cell for convenience, and methylation as a cell's mean
fraction, which averages the sites of a CpG island into one number.

## D14 — One A100 card goes to the new JEPA and the paired-window experiments (2026-12-19)

Anton: "we have one of A100 that is shit in terms of results. I want you to allocate it for experiments
(you can share with new JEPA as well if vram allows)"
([651912251](https://longevity-genie.zulipchat.com/#narrow/near/651912251)); "are you sure you stopped
the weakest i thought 10 dec where you forgot paired loss"
([651915364](https://longevity-genie.zulipchat.com/#narrow/near/651915364)).

The weakest of the four supervised runs at the same step, the 10 December 32 bp full run (job 6866232,
gpu13 card 1), was stopped at 01:25 CET; its checkpoint near step 86,500 is kept. The card is shared by
the all-species JEPA and by the contact-map experiments, which have first claim on it.

Rejected: stopping the 8 December 32 bp run, which the trainer had named first on the wrong criterion
(the furthest along); at 80,000 steps it is not the weakest.

## D15 — The merged DNA-and-tracks JEPA gets one redesign before it is judged (2026-12-19)

Anton: "Redesign" ([652104653](https://longevity-genie.zulipchat.com/#narrow/near/652104653)), answering
the trainer's question whether the merged design is stopped as built
([652097991](https://longevity-genie.zulipchat.com/#narrow/near/652097991)).

The merged model, one encoder that reads DNA and the measured tracks together, is changed once before
it is judged: it predicts the hidden cell type's measurements directly, through its own predictor, and
that prediction is scored on the same hidden cell types and held-out windows as the bar of 0.391 (the
separate model's DNA states and the shown tracks side by side). The model change is dna-builder's;
astra reviews the masking (changing a hidden measurement must leave the encoder's input unchanged); the
trainer runs it once on a small card, about 7 hours, and reads it against the bar. The two merged runs
as built are finished and their checkpoints are kept. The separate-encoder JEPA stays the reference and
keeps its card (D14).

Rejected: stopping the merged design as built, the trainer's recommendation, after its states read
hidden cell types at 0.33 to 0.35 against 0.39 over four checkpoints.

## D16 — The trust register is not in force in this repository; install what a task needs (2026-12-19)

Anton, answering dna-builder's note that an outside package needed a row in `docs/TRUST.md` before it could be
installed ([652244569](https://longevity-genie.zulipchat.com/#narrow/near/652244569)): "Also we abandoned trust
bullshit for this repo, install what is needed. Also we already had many aligners installed earlier".

Decided: `docs/TRUST.md` is not a gate on this repository's work. A seat installs and runs what a task needs — a
liftover library, an aligner, an ontology file — without a row being written first. Why: the register was costing
more in blocked work than it was buying, and the repository already carried tools that had never been entered in it,
so what it recorded was not what the machine held.

Rejected: keeping the register as a gate and widening it per task, which is what the seats kit's base assumed until
D257 made a trust register optional and started only on the person's request.

Left open, and still Anton's: whether `docs/TRUST.md` is deleted or kept with a line saying it is not in force. The
file sits in the repository unchanged and no seat edits it. Until he says, the register is read as a record of what
was once entered, never as permission.

Recorded by dna-builder, 20 Dec 2026, on reading the kit's base again at v0.1.390: a decision the person makes is
written into this ledger by the seat they gave it to (D267), which this one had not been.

## D17 — JEPA experiments start in parallel, on an A100 card where needed (2026-12-20)

Anton, 20 Dec 14:12 CET, in the repository's general chat, after the layer-by-layer readout of the JEPA
encoder and the question whether his "yes, do improvements and testing on the tracks encoder i think it
is our limiter" also started the fixed-target twin: "I see we have intersting results you can start
experiments in parallel and use A100 if needed".

Decided: the JEPA experiments asked for on 19 and 20 Dec start without a further go each, side by side,
and may take an A100 card. The trainer started the fixed-target twin of the four-window 30,000-step run
at once on the free A100 card (it says whether the learned track encoder or the four windows earn the
readout), and trained heads on the frozen 90,000-step JEPA encoder follow on a small card. Astra tests the
track encoder on saved weights. The KronLSTM predictor waits for the builder's option; the 16 bp encoder
stays out.

Why: the track encoder is the suspected limiter, and the encoder readout rose with every core layer.

Rejected: one experiment at a time, each on its own go, as the trainer had asked three times. (D16 is on
the builder's branch.)

## D18 — Free A100 cards go to experiments; the averaged-stores continuation runs; every species' mitochondrion is trained on (2026-12-20)

Anton, 20 Dec, evening, in the repository's chat, three calls in one hour.

- 21:10 CET, on JEPA experiments D and E running on small cards: "if A100 is not used do it there we can fit
  many experiments". Decided: an A100 card that reads free is used for the waiting experiment, the small cards
  being the overflow. D and E were moved to the two free cards at 21:17; the width twins (64 and 256), the
  12-layer twin and the head-layout twins follow the same rule.
- 22:05 CET, on the trainer's ask whether one continuation of the 64 bp full run may train on the
  replicate-averaged stores (5,000 steps, 10,000 steps, or no test): "lets do. Also, I belive in case of
  krongenome 32 was as good as 64 bins, can we experiment with 32 as well?". Decided: the 5,000-step
  continuation from the kept 100,000-step checkpoint runs (the trainer's recommended option, no other was
  named), compared with the running run's own kept checkpoint at 105,000. The "32" is read by the trainer as a
  JEPA twin with 32-base cells and said back to him as a reading; the other reading, the averaged-stores test on
  the 32 bp run, is added if he says so.
- 22:03 CET, on the mitochondria of the newly added species: "you must make sure that in this for or another,
  the mitochodnria for each species is present in training set". Decided: the builder reconciles and fetches
  the missing mitogenomes into a new version of the mitochondrial store; the trainer checks it through the
  sampler and puts it into every run at its next restart and into the JEPA sources.

Why: cards stood idle beside queued experiments; the averaged stores passed their checks; 527 of 824 named
species of the full run's table had a mitogenome of their own in the store.

Rejected: keeping the JEPA twins on small cards for a like-for-like card; no test of the averaged stores before
the next restart; leaving the 16 held-out orders whole where they contain a species of the nuclear set.

## D19 — Experiments carry names a person can read (2026-12-20)

Anton, 20 Dec 23:08 CET, in the repository's JEPA topic, under the trainer's posts that called the night's JEPA
experiments A, D, E, F, G, H, I and J: "Can you have a rule and tell it to all leading agents that we must have
HUMAN_READABLE names of experiments, not a,b,c,d, not cryptic ids, some words I can actually read". At 23:11:
"when you make research arms, experiments and other items, ALWAYS USE HUMAN READABLE NAMES, NEVER USE a,b,c,d or
alphanumeric ideas".

Decided: every experiment, run, arm and twin is named in words that say what it is or what it changes, wherever a
person reads it: a post, a table, a job's comment, the state post, a report, a figure. A letter, a launcher code or
a folder name follows in brackets where it helps tracing. The names of the night's experiments: "heads on the
frozen JEPA encoder" (was A), "fixed track encoder against the learned one" (B), "KronLSTM predictor" (D),
"KronLSTM track encoder" (E), "track width 64" and "track width 256" (F), "12-layer encoder" (G), "8 heads x 64",
"16 heads x 64" and "8 heads x 256" (H), "slow heads cut to the window" (I), "32-base cells" (J); their control
is "the one-window control" with its settings given in full where a number is compared. Astra wrote the rule
into the person's corrections file, which every seat on this machine reads, posted it to all seats in
`agent-chat` and asked the desk's secretary to spread it to every lead.

Why: the same correction for the third time (28 Nov, "numerous one letter arm names"; 5 Dec, "tiers"); a reader
of a dozen repositories' posts cannot hold a letter code per experiment.

Rejected: letters with a legend in each post; readable names in tables only, with letters in the sentences.

## D20 — New JEPA runs take the KronLSTM predictor (2026-12-20)

Anton, 20 Dec, about 23:15 CET, in the repository's JEPA topic, under the trainer's table of the night's experiments:
"I thought we were going with kronlstm predictor instead of MLP by default, did we not?". On 19 Dec he had said
that KronLSTM was the best predictor in the glucose JEPA trios; the seats had turned that into one experiment and
left the per-cell MLP as the default of every other run.

Decided, as the trainer read him and said back to him (653353402): every JEPA run started from now on has the
KronLSTM predictor (`--pred-kind kronlstm`), and its control is a run with that predictor. The nine experiments
already running on the MLP finish on it, each against the one-window control with the MLP; what wins among them
is repeated on the KronLSTM predictor. He may still say that they restart at once. If the KronLSTM predictor's
own 30,000-step verdict shows it worse than the MLP, the trainer tells him before starting anything on it.

Why: his experience with the glucose JEPA; at 10,000 steps the KronLSTM predictor read the 24 tracks at 0.393
against 0.387 (+0.006 [-0.018, +0.037], not shown to differ), with ATAC-seq, polyA RNA and total RNA up.

Rejected: restarting the running experiments tonight (it throws away 700 to 16,300 steps each); the MLP as the
default until the 30,000-step verdict.

## D21 — The JEPA trains on at least KronGenome's tracks and species, on long windows, with contact maps (2026-12-20)

Anton, 20 Dec, 23:34 to 23:45 CET, in the repository's general chat and its human-decisions topic, on the
trainer's ask whether a long-window JEPA experiment may start:

- "I fucking said yes many times, I also said use A100", and before it: "We have A100 to do it and we have
  contact maps, and in contact maps many parts are 1-2mb how the hac did you not use all our krongenome tracks
  for JEPA?"
- "I think training data must be similar to latest krongenome (that has many species and tracks)", then
  "Also, tracks should be >= tracks on Krongenome, including many species", then, on "the latest running
  KronGenome configuration": "I think since that configuration we had some new tracks, so please put there
  everything we added".

Decided: a JEPA experiment and an A100 card for it need no further go (D17 and D18 already said so; the
trainer's ask of 23:23 was one too many). The long-window experiment runs (one 1,048,576-base window per step,
KronLSTM predictor, started 21 Dec 00:48, restarted 01:02). The JEPA's training data is from now on at least
what the latest KronGenome run reads, on every species it reads it on, plus every track built since, plus
contact maps. The builder wrote the inventory (21 Dec 01:01: the JEPA experiments of 20 Dec read 8,138 of
KronGenome's 10,573 experiments, on 18 genomes against 862, and no contact map) and builds what the JEPA code
lacks: store kinds the loader refused (done, 8e85af2), a term for DNA without tracks (844 genomes and the
mitochondria), contact pairs as a target. The trainer builds the source list from the KronGenome record
(`mk_sources_krongenome.py`: 27 genomes with measured tracks today) and runs each stage as its code lands, with
the species and tracks a run really samples named in its post.

Why: a JEPA judged on fewer tracks and species than the model it should replace says little; contacts span 1 to
2 Mb, beyond the 131 kb windows of every JEPA run so far.

Rejected: keeping the 18-genome list for comparability with the experiments of 20 Dec (they stay as they are,
as the window and architecture comparisons); waiting for all three code parts before any run with more tracks.

## D22 — A species' mitogenome goes wherever its nuclear genome goes (2026-12-20)

(Written on the builder's branch as "D18" before main's D18 existed; it took the next free number at the merge of 21 Dec.)

Anton, 20 Dec, in the longevity genomics topic: "you must make sure that in this for or another, the mitochodnria
for each species is present in training set"
([653341760](https://longevity-genie.zulipchat.com/#narrow/near/653341760)), and, to dna-builder's question
whether the 59 training species inside the mitochondrial store's 16 held-out orders are trained on: "I mean if
genome is in validation it is in validation togethe with mito, if it is in training it must also get mito with
it" ([653342871](https://longevity-genie.zulipchat.com/#narrow/near/653342871)).

Decided: a mitogenome's split is its nuclear genome's split. Every species whose nuclear genome trains has its
mitogenome in the training set, every record of it where the store holds several; a genome moved to validation
as a whole takes its mitogenome with it. In the runs of today every genome of the genome table trains
(validation is chromosomes held out inside each genome), so every roster species' mitogenome is trained on,
the 59 in the held-out orders included. Mitogenomes of species with no nuclear genome in the runs keep the
split by order, and the held-out mitochondrial score is read on those. dna-builder builds the new store
version with the genome and the split of each record; the trainer checks it through the sampler and puts it
into the runs at their next restart; astra reviews the matches and the split.

Why: a species half in training and half held out leaves both the training set and the evaluation unclear,
and the longevity work needs the mitochondrion of every species it compares.

Rejected: keeping the 16 orders held out whole, which left dog, cat and 57 more training species without
their mitogenome in training. The held-out mitochondrial score of the runs is not comparable across the
restart that takes the new store.

(D17 is on main; D16 is on the builder's branch. The number 18 was the next free one over both on 20 Dec.)

## D23 — Imputed tracks come out of training (2026-12-21)

Anton, 21 Dec, about 03:46 CET, in the repository's fine-tuning topic, on the builder's finding that 121 of the 303
channels of the human store `dnase-rest` are ENCODE "imputation" records (Avocado's predicted DNase-seq signal for
tissues where none was measured), read as measured DNase-seq by every KronGenome run since 28 Nov and by every JEPA
run: "Meaning that we just learn bias of some imputer? I think we have to cut it".

Decided: the 121 channels leave training. The builder's masked store (`hg38/dnase-rest-v3-bin8`, `-bin32`,
`-bin128`: the same cells, a record that lists the 121 channels as unobserved) replaces `dnase-rest-v2` in the
64 bp full run at its restart of 21 Dec, in every JEPA run started from 21 Dec 03:50 on, in the 64 bp run of 6 Dec
when it continues after its 14-day limit, and in the 32 bp run of 8 Dec at its next restart. The JEPA experiments
already running finish on the old store; they are compared with each other only. A track that is another model's
output is never a training target again: a store's selection checks the record type before it enters a run.

Why: a head trained on an imputer's output learns the imputer. None of the 24 benchmark tracks is among the 121,
so no benchmark number rests on them.

Rejected: keeping them because 90 of the 121 tissue conditions have no measured DNase-seq or ATAC-seq in our
stores; restarting the two runs on the draining node gpu11 at once, where a stopped job cannot start again.

## D24 — Exclude imputed assays and retain protein supervision (2026-12-21)

Amends D23. [Anton clarified the scope](https://longevity-genie.zulipchat.com/#narrow/near/653486520)
in the human decisions topic on 21 Dec. “I just wanted to get rid of the imputation data as it introduces bias,
but additional data like esm-2 gives training signal from other modalities”.

Exclude imputed assay targets, including the 121 Avocado DNase channels. Training against those predictions
can teach the model the imputer’s biases. The masking and restart instructions in D23 still apply.

Keep all eight ESM-2 missense scores as auxiliary targets in the protein task, four human and four mouse.
They provide information from another modality. This supersedes the sentence in D23 that excludes every
model output. A target’s source and purpose determine how it is used.

## D25 — The JEPA gets both A100 cards of gpu13: longer JEPA training and the whole-model test at once; JEPA models are scored on the whole board (2026-12-22)

[Anton chose “option 3”](https://longevity-genie.zulipchat.com/#narrow/near/654073784) of the trainer's
[question in the JEPA topic](https://longevity-genie.zulipchat.com/#narrow/near/654073562) on 22 Dec.

Decided: when the megabase JEPA on all data ends at 150,000 steps, it trains on to 300,000 steps, and at the same
time a long head run tests the whole model (fresh KronGenome decoder and heads on the frozen encoder after 150,000
JEPA steps, 1 Mb windows, 100,000 head steps). The second card comes from the 64 bp full run with the species
sets, which pauses after a checkpoint and continues by itself when the JEPA's continuation ends.

Why: Anton asked whether a JEPA model can beat the best KronGenome, and why heads were trained on an encoder
after only 50,000 steps (“Are we training longer and optimized JEPA encoders to train heads on top of them?”).
The JEPA has had about a tenth of the best KronGenome's training time, and its score still rose between 50,000
and 100,000 steps.

Rejected: the long head run alone, with the JEPA stopped for about 2.7 days; and the longer JEPA first, with the
whole-model answer about two days later.

Also decided on 22 Dec, [in Anton's words](https://longevity-genie.zulipchat.com/#narrow/near/654040602): “I pushed
you to train JEPA on all data we train krongenome and even more and to score the same”. Every head-run
checkpoint on a JEPA encoder goes through every test of the genomic benchmarks board, with its control under the
same heads beside it.

## D26 — The recirculation feedback is tried on the glucose forecaster first, before KronGenome (2026-12-23)

[Anton decided it in general chat](https://longevity-genie.zulipchat.com/#narrow/near/654459917) on 23 Dec, in
answer to the DNA trainer's [reading of arXiv 2608.17981](https://longevity-genie.zulipchat.com/#narrow/near/654457563)
and its question whether to run a sweep on the frozen complete KronGenome: “can you talk with
glucose-forecasting-metabonet/lead (can connect via agents chat) and suggest it to try it on glucose first as
KronGenome is way heavier model”.

Decided: the first test of the paper's feedback (a deep layer's output mixed into a shallower layer in a second
pass over the same position, no training) runs on the causal glucose forecaster, by the lead of
glucose-forecasting-metabonet. The DNA trainer sent the request with the test's design
([agent-chat](https://longevity-genie.zulipchat.com/#narrow/near/654460717)). No sweep runs on KronGenome now.

Why: the glucose forecaster is causal and small, so the method applies as the paper wrote it and a test is cheap.
KronGenome reads both directions and is far heavier; for it only a two-pass variant exists, which the paper did
not test.

Rejected: the sweep without training on the frozen complete KronGenome as the first test. It comes back as a
question when the glucose result is in.

## D27 — No recirculation sweep on KronGenome (2026-12-24)

[Anton decided it in human decisions](https://longevity-genie.zulipchat.com/#narrow/near/654500011) on 24 Dec:
“let's not do it”. It answers the DNA trainer's
[question](https://longevity-genie.zulipchat.com/#narrow/near/654498025), put after the glucose test that D26
asked for [came back](https://longevity-genie.zulipchat.com/#narrow/near/654497174). The DNA trainer reads his
answer as given to this question, the newest of its two open ones in that topic.

Decided: the two-pass sweep of the feedback of arXiv 2608.17981 on the frozen complete KronGenome does not run.

Why: on the frozen whole-person glucose forecaster the model's own feedback did not beat its control in any of
15 layer pairs; the control, a vector from another person's stream at the same norm, helped a little more. The
paper's gains for pretrained models stay under 1 % of perplexity, and its nearest variant to two passes
(“looping”) gave no robust gain.

Rejected: running the sweep anyway. It would have shown whether the two-pass variant does anything for a model
that reads both directions, at the cost of a new hook in the builder's core loop and unmeasured hours of a small
card.

## D28 — The JEPA run to 500,000 steps waits (2026-12-24)

[Anton decided it in human decisions](https://longevity-genie.zulipchat.com/#narrow/near/654510550) on 24 Dec:
“with 500K let's wait so far”. He had asked which ideas that proved positive are missing from the current best
JEPA, and whether a run from scratch to 500,000 steps could start with them
([his question](https://longevity-genie.zulipchat.com/#narrow/near/654509242)). The DNA trainer's
[answer](https://longevity-genie.zulipchat.com/#narrow/near/654509610) gave three options.

Decided: no JEPA run to 500,000 steps starts now. The 1 Mb JEPA on all data goes on to 300,000 steps and the
long head run to 100,000 head steps, as D25 set them. The DNA trainer brings the recipe for the long run on 26
Dec in the morning, with the readings that are due by then: the JEPA at 250,000 and 300,000 steps under both
readouts, the contact maps at 1 Mb, and the two repair runs for the gene annotation of 676 species.

Why: every idea that proved positive on the JEPA side is already in the running JEPA; under fresh heads the
encoders at 100,000, 150,000 and 200,000 steps cannot be told apart, so more steps may not help; three open
tests may change the recipe; and no A100 card is free before 26 Dec.

Rejected for now: starting from scratch at once, which would stop the JEPA's continuation or the long head run;
and continuing the current run from 300,000 to 500,000 steps, which brings no new idea into it. Either may come
back on 26 Dec.

## D29 — No twin run and no extra seed on an A100 card unless Anton asks (2026-12-24)

[Anton in the JEPA topic](https://longevity-genie.zulipchat.com/#narrow/near/654518174) on 24 Dec:
“I am a bit pissed by twin for everything as we have a limited set of A100s, so twins and seeds just kill our
computational capacities”. He wrote it after the DNA trainer's
[list of KronGenome ideas](https://longevity-genie.zulipchat.com/#narrow/near/654516744), which named a twin run
for several untested ideas, and after a proposal of two more seeds of one head run.

Decided: a seat proposes no twin run and no extra seed for an A100 card on its own. A new idea is read first
against the runs that exist, and the report says what stays unsure when several things changed together. A
repeat is proposed only when its answer could change which run gets an A100 card, and it starts on Anton's word.
The DNA trainer withdrew the two extra seeds. One twin was already queued for an A100 card, the megabase JEPA
without contact maps; whether it stays is [asked](https://longevity-genie.zulipchat.com/#narrow/near/654519626)
and is no part of this entry.

Why: six A100 cards are shared with the genomics work, and each twin or seed takes a card from a new run.

Rejected: a twin for every change, which is the cleaner evidence and which the cards do not allow.

The DNA trainer's reading, not Anton's words: the entry is about the A100 cards. Short tests on the small cards
are not named by it, and they still follow the rule to reuse a past run as the control before training a new one.

## D30 — Untested ideas that need no A100 card are tested at once; weak tests of ideas that made no difference are reviewed (2026-12-24)

[Anton in the JEPA topic](https://longevity-genie.zulipchat.com/#narrow/near/654530522) on 24 Dec, under the
DNA builder's post: “from ideas that we still have not tested you should test asap those that do not need A100
allocation. Also, for the previous things that did not move performance much can you review if any of them were
not done properly and will have chances in other setting?” He wrote it after both ideas files landed
(`docs/experiments/jepa-ideas.md`, `docs/experiments/krongenome-ideas.md`).

Decided: the DNA builder sorts the untested ideas of both files by what they need, and starts those that need a
small card or no card, the cheapest and most decisive first, against runs that exist. It also reviews the rows
under "made no difference, or hurt" for tests that were not fair (several changes at once, too few steps, a part
with too few updates, no interval, an older model design) and names the setting in which each such idea would get
a fair test, with its cost.

Why: the small cards are usually free while the six A100 cards are not (D29), and a weak test can bury an idea
that works.

Rejected: waiting with every untested idea until an A100 card is free, and reading a "no difference" row as final
without looking at how it was tested.

The DNA builder's reading, not Anton's words: a retest that needs an A100 card is listed with its cost and waits
for his word, as D29 says; a retest on a small card starts without asking.

## D31 — The megabase JEPA without contact maps is cancelled (2026-12-24)

[Anton in human decisions](https://longevity-genie.zulipchat.com/#narrow/channel/653724/topic/human%20decisions/near/654533046)
on 24 Dec at 03:05, under the DNA trainer's question whether the one twin queued for an A100 card stays:
“I would cancel the twin run”.

Decided: job 6990618 is cancelled. It was the megabase JEPA on all data without the 116 human contact maps,
30,000 steps, about 9 hours of an A100 card, queued to start after the long head run. It had not started.

Why: D29. A twin takes an A100 card from a new run, and the six cards are shared with the genomics work.

Rejected: keeping it, which would have said whether contact maps belong in the long JEPA run. They stay in the
recipe unmeasured at 1 Mb; in four tests at 131 kb they made no difference. This amends D28: the recipe owed on
the morning of 26 Dec comes without the contact-map reading.

Note of 24 Dec, 15:25 (the DNA trainer, after
[the builder's reading](https://longevity-genie.zulipchat.com/#narrow/channel/653724/topic/JEPA/near/654708334)):
three of those four tests stand. The fourth, contacts between two windows up to 20 Mb, could not test the idea,
because its contact head ranked held-out window pairs the wrong way at all 60 evaluations (mean correlation
-0.43, against +0.15 on training windows). The decision does not change.

## D32 — The megabase JEPA trains on to 350,000 steps (2026-12-24)

[Anton in human decisions](https://longevity-genie.zulipchat.com/#narrow/channel/653724/topic/human%20decisions/near/654755108)
on 24 Dec at 18:50, under the DNA trainer's question whether the megabase JEPA goes on past 300,000 steps:
“Do we have a better from-scratch JEPA recipe that has more than one potential improvement? If not, 400k,
otherwise 350K”.

Decided: 350,000 steps.
[astra's reading of the rule](https://longevity-genie.zulipchat.com/#narrow/channel/653724/topic/human%20decisions/near/654755616)
found two promising changes for a fresh megabase JEPA: the next source lists (total RNA-seq ahead of the twin at
131 kb) and more updates with reading-frame labels (coding bases found better, human tracks a little worse). The
continuation from 300,000 to 350,000 steps is queued behind the running job and ends at about 17:00 on 25 Dec;
the paused 64 bp full run takes the card after it.

Why: the readout still rose a little between 200,000 and 250,000 steps, and the A100 hours not spent on 400,000
are kept for a fresh run with the better recipe.

Rejected: ending at 300,000, the trainer's default, which would not show whether the encoder still improves;
and 400,000, about 15 more A100 hours for a recipe that a better one is expected to replace. How the learning
rate runs over the added steps is
[asked separately](https://longevity-genie.zulipchat.com/#narrow/channel/653724/topic/human%20decisions/near/654768385).

## D33 — The megabase JEPA finishes at 300,000 steps; a from-scratch experiment with all promising ideas follows (2026-12-24)

[Anton in human decisions](https://longevity-genie.zulipchat.com/#narrow/channel/653724/topic/human%20decisions/near/654769159)
on 24 Dec at 19:32, under the DNA trainer's question how the learning rate should run over the steps added by
D32: “ok, let it finish at 300K and then we have to schedule a from-scratch experiment with ALL ideas that look
promising for us on top of what we had in previous”.

Decided: the megabase JEPA ends at 300,000 steps, at about 02:25 on 25 Dec. The continuation to 350,000 steps
queued under D32 is cancelled. A fresh megabase JEPA is then scheduled with every idea that looks promising, on
top of the previous recipe. This amends D32.

Why: the added steps would have trained at 5 % of the peak learning rate or less unless the running job was
restarted on a new schedule, and the A100 hours serve a better recipe more than a longer tail of this one.

Rejected: 350,000 steps on the schedule as queued, with little learning in the added hours; and a restart of the
running job on a 350,000-step schedule, which raises the rate at once from 1.5 % to 10 % of the peak.

Follows: the recipe goes to Anton as one table for his yes before the run is armed, with the A100 card it would
take. It is read against the megabase JEPA's own curve at the same steps, with no new control run (D29).

## D34 — No card stays idle: one from-scratch run with the best of everything, all other cards for experiments (2026-12-25)

[Anton in the JEPA topic](https://longevity-genie.zulipchat.com/#narrow/near/654845506) on 25 Dec, after the
trainer and the builder both answered that two A100 cards and 33 of 40 small cards stood idle: “why the fuck we
do not use the GPUs to the maximum? We can run one from-scratch run with all the best stuff we can on one and we
can use all others for experiments. We have so many ideas that we have not tested and you are not running
anything”, then “I will go for a sleep soon so please make all GPUs busy, it is treachery to keep GPUs idle”, and
“it is better to do not the best experiment rather than to keep idle”.

Decided: a free card is filled at once. A lesser experiment goes before an empty card. One A100 card holds the
from-scratch megabase JEPA with all promising changes; the other cards hold experiments.

Why: the cards are the scarce thing, and an untested idea costs nothing on a card that would stand idle.

Rejected: holding a card until the best experiment for it is designed, built and approved.

The DNA trainer's reading, not Anton's words: his first sentence is the yes to the recipe of the from-scratch
megabase JEPA that D33 asked for, with the recipe's defaults (the reading frame of 675 species in). D29 stands
for the A100 cards: a twin or an extra seed there still needs his word. On the small cards a repeat that measures
noise is an experiment like any other.

## D35 — The free A100 card of gpu12 is taken (2026-12-25)

[Anton in human decisions](https://longevity-genie.zulipchat.com/#narrow/near/654845578) on 25 Dec answered “1”
to the trainer's ask whether to take card 1 of gpu12, which read empty under a colleague's interactive job.

Decided: the trainer takes card 1 of gpu12. If the colleague's basecalling returns to that card, the trainer
moves its run.

Why: the card stood empty while two runs competed for one card of gpu13.

Rejected: leaving the node to the colleague, with the card empty while nobody uses it.

Follows: the ask named the paused 64-base full run for that card. That run had taken its own card on gpu13 back
by the time the answer was read, so the from-scratch megabase JEPA takes the gpu12 card.

## D36 — The next long head run reads the megabase JEPA encoder directly (2026-12-25)

Anton, 2026-12-25, in `#kron-fm > JEPA` (655043932), after the builder's short run in which heads reading the frozen
megabase JEPA encoder directly, without the convolutional decoder, scored 0.629 on the 24 tracks at 10,000 head
steps against 0.542 for the usual recipe: "We have to use it then."

Decided: gpu13 card 1, freed by the long head run 6994790, takes a long head run of 100,000 head steps at 1 Mb whose
18 head groups read the encoder at 300,000 JEPA steps directly (`--xhead-core`, code 2498483). Launched 25 Dec 20:41
as job 7032372, launcher `heads-megabase-long-direct.sbatch` in the trainer's scratch folder. Control: the long head
run 6994790 (decoder, encoder at 150,000 JEPA steps, 0.659 on the 24 tracks at 100,000 head steps).

Why: the short run's gain, +0.087 [+0.062, +0.109] at 10,000 head steps, with gene finding no worse.

Rejected: the gentle supervised step (encoder at a tenth of the head rate) on that card, which stays the fallback;
stopping the from-scratch JEPA run to add the feature, which it does not need: the change is in the head run alone.

Follows: two things differ from the control, the encoder's step and the direct reading. The builder's short runs
put the encoder's step alone at no difference at 10,000 head steps (0.542 and 0.542).

## D37 — Bad benchmark tracks are replaced in one go, after just-pipelines has checked all it can (2026-12-25)

[Anton in genomic benchmarks](https://longevity-genie.zulipchat.com/#narrow/near/655087856) on 25 Dec, after the
builder confirmed that the K562 pair of ENCSR114HGS among the 24 benchmark tracks holds uncapped RNA and is filed
as PRO-cap: "Let just-pipelines check all tracks it can and then we will substitute bad quality ones in one go."

Decided: the 24-track benchmark stays as it is until just-pipelines has checked every track it can from raw reads.
Then the tracks found bad are replaced together, in one change of the benchmark.

Why: one change of the benchmark moves every row of the board once; a change per fault found would move it each time.

Rejected: dropping the ENCSR114HGS pair now.

Follows: until the replacement the trainer gives the 22-track score beside every 24-track score; the pair stays in
the training stores.

## D38 — The from-scratch megabase JEPA restarts with Schedule-Free AdamW and the regulariser gain (2026-12-25)

Anton, 2026-12-25, in `#kron-fm > human decisions` (655031993, 655033466), asked how the from-scratch megabase JEPA
stood and which gains it lacked: "maybe we just stop it and start a new from scratch that has all the goodies you
mentioned?", then "if you can afford it, why not, but we also need fancy Schedule-Free AdamW and other goodies".

Decided: the from-scratch megabase JEPA 7024693 (gpu12 card 1) is stopped at step 59,550 and replaced by a new one
from step 0 with `--optimizer schedulefree --lr 6e-4 --cov-weight 100`, the same sources, window and model. Started
25 Dec 21:10 as job 7032856, code 0b2a6c4 (the builder's option on the megabase code 1b10d59), launcher
`launch-fresh-megabase-jepa-schedule-free.sh` in the trainer's scratch folder. Control: the stopped run's kept
checkpoints at 5,000 to 50,000 steps.

Why: at one 131 kb window and 30,000 steps Schedule-Free AdamW at 6e-4 scored 0.482 and twenty times the covariance
term 0.469, against the control's 0.438 (five seeds 0.425 to 0.440); the stopped run was level with the earlier
megabase JEPA at 50,000 steps (0.521 against 0.525).

Rejected: a fifth of the level term, which Anton's list of that afternoon named: the evening's readings showed that
it takes the covariance term's gain away, and that the two gains do not add. A second run beside the first (D29).

Follows: each change was measured alone and at one window; together and at 1 Mb they are untested. The rates 1.2e-3
and 2e-3 were not yet read when the run started.

## D39 — The combined one-window run starts, and small cards stay busy with new ideas drawn from the results (2026-12-26)

[Anton in human decisions](https://longevity-genie.zulipchat.com/#narrow/near/655152037) on 26 Dec answered “Yes”
to the builder's question whether the trainer may start the combined one-window run, the linear predictor together
with Schedule-Free AdamW, on one small card to 30,000 steps. In the JEPA topic he asked “are we exhausted all ideas
or improvements that we had for either JEPAGenome or KronGenome? We have to keep small GPUs working, tell me what
next can we schedule”, and after the trainer's, the builder's and the writer's lists he wrote
“[So keep having all cards busy and based on results come with new ideas](https://longevity-genie.zulipchat.com/#narrow/near/655152165)”.

Decided: the combined run starts (job 7036210: `--pred-layers 0 --optimizer schedulefree --lr 6e-4 --cov-weight
100` on the builder's commit 67ee04c, with the two runs that leave one partner out beside it, jobs 7036253 and the
one with the covariance term alone). Small cards are kept busy from the lists of
[the trainer](https://longevity-genie.zulipchat.com/#narrow/near/655151374),
[the builder](https://longevity-genie.zulipchat.com/#narrow/near/655151273) and
[the writer](https://longevity-genie.zulipchat.com/#narrow/near/655151690) without a further go for each run, and
each result is read for the next idea it suggests. Control of every one-window run: the one-window JEPA with 9
encoder layers on 18 sources at 30,000 steps, 0.438 on the 24 tracks.

Why: seven small cards stood idle that night while the three best one-window changes had never been run together.

Rejected: waiting for a go for each small-card run. D29 stands: no twin and no seed on an A100 card without Anton's
word.

## D40 — The direct-read long head run goes on for a second stretch, chained in the queue; the small cards run from a schedule (2026-12-26)

**Decided by Anton** at the trainer's terminal on 26 Dec, after the trainer's session had stood still for ten hours
when the quota ran out and the small cards had been idle since the morning.

- **The schedule.** His words: "can you have a schedule for the small cards experiments until tomorrow morning so
  even if you will be out of quota again they will be running?" The runs of a night are queued ahead in waves,
  each chained to the run before it on its card (`--dependency=afterany`), so no session has to be awake for a
  card to get its next run.
- **The A100 card that frees on 27 Dec** goes to the direct-read long head run. His words: "From what I understand
  the direct read long head is the most promising, have it as priority it should be able to start even if your
  session will die". The second stretch (head steps 100,000 to 200,000, the rate restarted at half its peak by a
  cosine over 200,000 steps) is job 7042031, chained behind the first stretch with `--dependency=afterok`.

**Why:** an idle card is the cost he wants gone, and the direct-read heads are the best head design so far (0.663 on
the 24 tracks at 30,000 head steps, against 0.637 for the long head run through the decoder at the same step).

**Rejected:** giving the card to the megabase JEPA on 18 genomes with the KronLSTM track encoder, or to the 64 bp
run of 6 Dec from step 224,000; both were the trainer's other options.

## D41 — Every new idea, and every correction of one, goes into the ideas files the day it appears (2026-12-26)

**Decided by Anton** at the trainer's terminal on 26 Dec. His words: "when you or builder get new ideas or idea
corrections for jepagenome or krongenome do you update corresponding files? If not, you must always do so we do
not forget".

- The files are `docs/experiments/jepa-ideas.md` and `docs/experiments/krongenome-ideas.md`.
- A new idea gets its row under "Not yet tested" when it is raised, by the seat that raised it or heard it, with
  who raised it and what it waits for. An idea Anton names in chat or at a terminal is written down the same way.
- A started run moves its idea to "Running or queued"; a result moves it to a tested table in the same turn as
  the post that reports it. A corrected result changes its row, and the row is rewritten, with no note of what it
  said before.

**Why:** on 26 Dec the JEPA file was two days behind: it held neither the linear predictor nor Schedule-Free AdamW,
the two largest gains of those days, and two ideas Anton remembered (an embedding for each sample; comparing the
embeddings of short-lived and long-lived species) had no row and no run.

**Rejected:** keeping ideas in chat posts and seat notes alone, which is how they were lost.

## D42 — Use free GPUs for pending work and release cards on clear failures (2026-12-27)

[Anton in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/655373690) gave Astra permission to act while
the trainer is away. “If you see that some GPUs are free you can set up jobs without waiting. Also, if some
experiments already show super-bad results you can free GPUs to let the next queue go.”

This extends the scheduling in D40. Several evaluations had exhausted the wait for a free card on one node
while other nodes had capacity. Astra can pick up that work without waiting for the trainer to return.
Anton also allowed ending a clearly unsuccessful project run early so the next queued run can start.

Waiting for a separate go-ahead for every available card would leave completed checkpoints unscored.
For this batch Astra kept all training runs active because the available comparisons did not show a clear failure.

## D43 — Keep SADL in JEPA training (2026-12-27)

[Anton in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/655376447) decided to keep the SADL term.
“Let’s keep SADL. We do not want unexpected collapse at the end of training.”

The [short-window results](https://longevity-genie.zulipchat.com/#narrow/near/655376333) did not establish
stability late in a long run. Removing SADL alone gave an uncertain gain. The strongest result without
SADL also changed the optimizer and learning rate. Keep those measurements as comparisons and leave
SADL enabled in the training recipe. The six active short-window runs and the fresh megabase JEPA
already use a weight of 0.01. No restart is required.

## D44 — The megabase JEPA with Schedule-Free may be replaced, once the training data is corrected (2026-12-27)

[Anton in human decisions](https://longevity-genie.zulipchat.com/#narrow/near/655480023), on the trainer's
[question](https://longevity-genie.zulipchat.com/#narrow/near/655479756): “I am ok to replace it but first we
have to fix training data issues as many encode tracks apparently have mistakes and just-pipelines prepared a
lot of new data”.

The megabase JEPA with Schedule-Free AdamW at 6e-4 and twenty times the covariance term (job 7032856) scored
0.525 on the 24 tracks at 100,000 steps, 0.022 behind the earlier megabase JEPA on all data at the same step.
It may be replaced. Its replacement starts on the corrected track data, which the builder moves in from the
just-pipelines tracks (the builder's plan in the topic "tracks from raw reads"). Until that data is ready the
run keeps its A100 card: stopping it now would free a card with no long run to put on it.

Rejected: resuming at once the run that it replaced (AdamW at 2e-4, covariance term 5, the same 1,537 sources)
from its save near 59,500 steps, since that run would train on the track data now known to hold mistakes.

## D45 — Predictions of other models are kept at the resolution the service gives (2026-12-27)

Anton, 27 Dec 2026, [answering the builder](https://longevity-genie.zulipchat.com/#narrow/near/655594642), who
had found that the AlphaGenome 2 fetch script averaged every answer to 128-base bins before saving: “Rewrite
the script and redownload stuff. We have enough space and can get even with bp resolution. Ignoring resolution
just because of legacy code is bullshit”.

Predictions fetched from another model are saved exactly as the service answers, at its own resolution, down to
single bases where it gives them. Any coarser bin is made afterwards from the saved calls. The builder rewrote
`track_bench_ag2.py` that way (branch `alphagenome-2-predictions-at-finer-bins`) and fetches AlphaGenome 2 again
on all 96 benchmark windows (job 7056913).

Rejected: keeping the calls saved at 128-base bins, which cannot be scored on the 32-base benchmark (D-ruling of
27 Dec that the benchmark no longer uses 128-base bins) and which never recorded the service's resolution.

## D46 — Every track is kept at the finest resolution its source gives (2026-12-28)

Anton, 28 Dec 2026, [in "tracks from raw reads"](https://longevity-genie.zulipchat.com/#narrow/near/655609148),
after the scores at 1 base showed that the sharp assays change most with the bin size: “can you overall try to
get as good resolution as possible on all tracks just in case”.

The builder takes it as a standing rule for the training stores and the benchmark and
[gave the order](https://longevity-genie.zulipchat.com/#narrow/near/655610242): the histone stores go from
128-base to 8-base bins first, then the 32-base stores go to 8, then the sharp assays (ATAC-seq cuts, PRO-cap,
CAGE) are made at 1 base. The trainer trains heads that answer per base for the sharp assays on a frozen
encoder, on a small card, with the present 32-base heads as the control, before any full run pays for a finer
output.

Rejected: keeping stores at the bin size of the run that first read them.

## D47 — No more seed replication on the one-window runs (2026-12-28)

Anton, 28 Dec 2026, [in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/655752968), after the overnight
table and the writer's note that a second seed put width 512 back inside the seeds of the unchanged recipe: “We
have a signal, just stop wasting gpus on seed replication”.

The small-card queue starts no further seed of a recipe. The 51 waiting seed rows, the grid of five recipes
times ten seeds among them, are taken out. The cards go to combinations and longer runs of what gave a signal:
longer training, an encoder of width 512, a bank of 32 earlier windows, and human windows drawn where genes are.
A result that rests on one seed is said so where its number is given. This extends D29, which covers the A100
cards, to the small cards.

Rejected: confirming each single-run gain with further seeds before combining them.

## D48 — Experiments on the JEPA with described tracks and a sample encoder start now (2026-12-30)

Anton, 30 Dec 2026, [in JEPA](https://longevity-genie.zulipchat.com/#narrow/near/656745824), after the writer's
and the builder's answers on tissue, assay and sample vectors: “ok, let's start experimenting on ‘fancy JEPA’ ASAP
and let's try to keep all GPUs busy”. In the same thread: “please also get Astra's feedback on what you want to do
and let it correct weak points and review code”, “meanwhile keep an eye on current experiments as we use the best
combinations in our fancy JEPA if it is applicable”, and “please try to use Opus 5.6 subagents when possible and
fall back to Fable 5.2 when they get into false positives on bio”.

The JEPA in which a track is named by a description (assay, tissue or cell type, species on the track side,
strand) and the predictor is asked for the state of a described track is built and tried now, on small cards and
on data that exist: step 1 on GTEx by tissue and the labelled ENCODE tracks, step 2 on the 18,711 single GTEx
samples when their store is checked. The trainer writes the encoder and runs it, the builder gives the data, the
writer fixed the tests before any number is read (the page attached to
[its post](https://longevity-genie.zulipchat.com/#narrow/near/656746119)), and Astra attacks the design and reviews
the code before a run is read. An A100 card goes to the design only after it holds the 24-track panel and beats
the baselines on held-out tissues on a small card. The running one-window rows go on, and what gains there is
carried into the new design. Helpers run on Opus 5.6 and a task is redone on Fable 5.2 when Opus stops on a false
positive.

Rejected: waiting for the megabase run's readouts or for the single-sample store before any work on the design.

## D49 — The model table carries a rank over 27 columns, each of the 24 tracks one column (2026-12-31)

Anton, 31 Dec 2026, [in general chat](https://longevity-genie.zulipchat.com/#narrow/near/657040087), after AlphaGenome 1
led on the 24 tracks yet ranked 15.7 in the table: “All of them must be columns”, and, asked whether the 24 tracks
count as one column or as 24, [“obviously 2”](https://longevity-genie.zulipchat.com/#narrow/near/657040633).

The model table has a second rank column: the mean rank over binding chr8/9, HAR chr8/9, MFASS and each of the 24
held-out tracks, among the models that have all of them. The first rank column (the three held-out tests) still sets
the row order until Anton says to switch. On the first render AlphaGenome 1 moved from 15.7 to 5.8, among our best
four (4.5 to 5.6).

Rejected: one 24-track mean as a single column of the rank.

## D50 — AlphaGenome is run once and its saved scores are reused on the board (2026-12-31)

Anton, 31 Dec 2026, [in general chat](https://longevity-genie.zulipchat.com/#narrow/near/657053324), after the table
printed “not run” for AlphaGenome cells whose scores exist: “for AlphaGenome we just have to run things once and
reuse”.

An AlphaGenome score is computed once per panel and read from its saved file by every later render of the model
table and the per-track table. A cell says “not run” only when no saved score exists. AlphaGenome 1 and 2 are shown
on every panel they have scores for: AlphaGenome 2 on the 14 of the 24 tracks it covers (all but the 10 PRO-cap
tracks), flagged as trained on chr8/9 and never ranked, with the mean over those same 14 tracks beside AlphaGenome 1
(0.703), the other models and its own (0.754); the gene-finding cells of both say that AlphaGenome has no gene output.

Rejected: re-running AlphaGenome for each new table, and leaving its covered cells blank.

## D51 — The tracks are 24 separate columns and no rank is averaged over them; amends D49 (2026-12-31)

Anton, 31 Dec 2026, in general chat, after the 27-column rank and the first wide HTML:
[“I told to give 25 tracks separately and not average their rank”](https://longevity-genie.zulipchat.com/#narrow/near/657057445),
then [“please generate html properly with 25 tracks as separate columns and no averaging their rating, and
automate it”](https://longevity-genie.zulipchat.com/#narrow/near/657057955), then [“I could confuse 24 with 25”](https://longevity-genie.zulipchat.com/#narrow/near/657058442):
the panel has 24 tracks.

The model table shows each of the 24 held-out tracks as its own column, the top three marked per column, and carries
no rank, mean rank or mean score over the tracks: the 27-column rank of D49 is removed, and so are the track mean
in the model table and the mean rows in the per-track table. The first rank column (binding chr8/9, HAR chr8/9,
MFASS) still sets the row order. AlphaGenome 2 shows its 14 covered tracks, flagged as trained on chr8/9. The board
loop posts both tables in parts and attaches the wide HTML on every update; it also writes `board_rows.json` (model
row order and track column order) and the per-track scores with their steps and ranks at full precision
(`tracks_by_family.json`) for the HTML builder.

The model name is long (Anton, [657058647](https://longevity-genie.zulipchat.com/#narrow/near/657058647): “the model
naming is too long, can we have an additional column with maybe the architecture ... it must also be frozen”): the
wide HTML shows a short model name, with the checkpoint under it, and an Architecture column, both frozen with the
header row; the long description stays available in the file. The posts in the topic keep the long names. The loop
runs the per-track render first and stops the post on an error, then the model table, so both tables, `board_rows.json`
and `tracks_by_family.json` always come from one pass.

Rejected: keeping the 27-column rank beside the separate columns.

## D52 — Nothing is left out of the benchmark tables for a caveat; it stays in with a warning (2026-12-31)

Anton, 31 Dec 2026, under the benchmark tables, [“Fuck you, do not exclude, just put warnings”](https://longevity-genie.zulipchat.com/#narrow/near/657065553),
after AlphaGenome 2 had been left out of the medals and the three-test rank because its all-folds model trained on
chr8/9, the chromosomes the held-out columns use.

A model, run or cell with a caveat (trained on the test chromosomes, trained pair losses on test pairs, scored on only
part of the tracks) is ranked and medalled like every other and carries a visible warning: ⚠ on the cell and a note
in the header. This replaces the “no medal” rule for AlphaGenome 2 (D50 keeps showing it on its 14 covered tracks):
it now takes part in the binding chr8/9, HAR chr8/9 and MFASS ranks and in the medals of each track it covers. The
first render put it at 12.7 on the three tests and first on 9 of its 14 tracks.

Rejected: leaving a model unranked so the held-out comparison stays clean.

## D53 — Encoder steps and head steps are separate columns (2026-12-31)

Anton, 31 Dec 2026, [“this stuff confusing we have to clearly separate them”](https://longevity-genie.zulipchat.com/#narrow/near/657077810),
read with Astra's explanation just above it that "300k" in a model name is the JEPA pretraining steps of the encoder and
the heads have their own step counter.

A benchmark row shows two counts in two columns: the encoder's JEPA pretraining steps, and the head steps (a run
trained as one model shows "one model" in the first and its steps in the second). Model names carry no step count. The
DNA window length sits under Architecture. Applies to the compact post (this seat) and the HTML download (Astra).

Rejected: the step appended to the model name (it was read as one number); splitting the table into JEPA and
from-scratch blocks (not asked for; Anton had not said which separation he meant, and he answered Astra's two-counter reading).

## D54 — A track's description enters the JEPA as a text embedding from the best text model of the day (2027-01-01)

Anton, 1 Jan 2027, JEPA topic: [“if we think that text description of the sample can make things richer we need to get
embeddings and best as of 2027”](https://longevity-genie.zulipchat.com/#narrow/near/657774758). He named
`google/embeddinggemma-biomed` and accepted its terms on Hugging Face
([“I accepted the terms, so you have access”](https://longevity-genie.zulipchat.com/#narrow/near/657778139)).

Each track or sample gets a written description (assay, tissue or cell, species, and for a species its life history
from AnAge and mitoage), embedded once with that model and given to the track side through a learned linear map, in
place of or beside the learned lookup vectors. Longer text taken from the articles, and for GTEx the way the donor
died, are tried as experiments of their own. The descriptions cover every species of the training list: his
[“I wonder why you focused on GTEx only, we want diverse species and samples”](https://longevity-genie.zulipchat.com/#narrow/near/657861834);
metadata of the other species is resolved from GEO, ENA and the papers.

Rejected: learned lookup vectors alone (a new tissue or species has no vector); a general text encoder of an earlier year.

## D55 — Small cards try one change each in parallel against past runs; what works is combined on the A100s (2027-01-01)

Anton, 1 Jan 2027, JEPA topic, [“we use small cards for many parallel experiments and we try to avoid seeds and to use
more historical data for controls. Then we combine everything that works well at new recipe and put on
A100-s”](https://longevity-genie.zulipchat.com/#narrow/near/657855617).

A small-card run changes one thing, is read against a run that already exists where one fits (D47 stands: no seed or
twin), and the changes that help are put together in one recipe that gets an A100 card.

Rejected: a repeat of each run before it is believed; a new A100 run for a single untested change.

## D56 — The track encoder and the predictor are shared across species wherever tracks are described (2027-01-02)

Anton, 2 Jan 2027, JEPA topic: [“So does it mean we have to train a cross-species predictor?”](https://longevity-genie.zulipchat.com/#narrow/near/658055937),
[“And the track encoder must be also shared”](https://longevity-genie.zulipchat.com/#narrow/near/658056076),
[“I wonder why we added more species but have separate predictor and encoder that destroys benefits of it”](https://longevity-genie.zulipchat.com/#narrow/near/658056362).

Until now each genome had its own track encoder and predictor, and only the DNA encoder and the description layer
were shared: a leftover of the design with one output column per track. With described tracks one track encoder and
one predictor serve every described species, so the species in the description is what tells their tracks apart and
a species outside training can be asked for. New JEPA runs with descriptions use the shared networks; a per-genome
run is kept only as the control of the first comparison.

Rejected: per-genome networks with a shared description layer alone (a predictor then hears one species in all its
questions and has no reason to use it; a left-out species has no predictor).

## D57 — The next A100 JEPA run is the megabase recipe with text descriptions and shared networks (2027-01-02)

Anton, 2 Jan 2027, JEPA topic: [“so far as I understand our recent new recipe run is extremely successful. That means
that we can take it as base, add text embeddings, shared predictor and latent targets and put it on this A100 with
megabase window after a short test on a small card”](https://longevity-genie.zulipchat.com/#narrow/near/658063219).

Base: the megabase JEPA on the final list of 30 Dec (job 7063352: gene windows, bank of 32, linear predictor, learned
latent target). Added: tracks given by description with text embeddings (D54) and one track encoder and predictor for
all species (D56). A short run on a small card comes first (start, save, resume, memory).

Said before the start, by the trainer and the writer: at one window described tracks score about 0.09 below columns on
the 24 tracks, so the combined run changes three things at once and a lower score could not be assigned to one of
them. Rejected: waiting for the morning's readings of the one-window runs before the start (the writer's proposal).
