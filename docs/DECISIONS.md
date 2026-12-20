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

## D18 — A species' mitogenome goes wherever its nuclear genome goes (2026-12-20)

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
