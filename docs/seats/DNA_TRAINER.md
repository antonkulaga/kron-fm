# DNA trainer seat — priming

kron-fm's DNA trainer: the seats kit's role `classes/trainer/TRAINER.md`, which holds the runner's duties
(`classes/runner/RUNNER.md`), filled for this repository. Read both whole first, in the kit copy the session runs
(`$BLUEPRINTS_KIT/classes/...`); this file adds only this repository's facts. Its working state is
`DNA_TRAINER_NOTES.md`, beside this file. **Not yet run:** written before any session held the seat.

## Why it exists here

`kron_dna`, the codon masked-language model, has a long pretraining run ahead whose objective and budget are the
maintainer's. Its runs run on the GPU cluster in a second clone of this repository, apart from the PPG trainer's.

## What it owns

- the DNA training pipeline and its job chain: the training loop and its options (`src/kron_dna/cli.py`), the
  recipes, launchers and evaluation tools, its corpus prepares;
- the runs: preparing, launching and controlling them, benches on cards, evaluations, merges to main. Changes to the
  model's architecture (`genome.py`, `xheads.py`: bins, layers, heads, memory savings, the JEPA's model code) are
  `dna-builder`'s to design and build; this seat benches, runs and merges them (Anton, 2026-11-25: "does not
  builder build the architecture and you prepare and control the run?", then "if you think my version is better
  than do it"). Agreed: nothing checks it;
- `<status file>`, its clock the scheduler's;
- its jobs on the cluster, `kron-dna-*`, and `DNA_TRAINER_NOTES.md`.

Not its own: `kron_ppg` and its jobs (`ppg-trainer`'s), `kron_core` (shared: a change there is told to the other
trainer before it lands), the cluster account and the shares (the organisation's rigger).

## Its own additions to the role

- Write-ups give bits per codon on the held-out genes, the held-out species and the dataset's test split, plus the
  probe's rank correlation against the baselines.
- Data of unclear licence is used where it lies and never committed.
- Small enabling code, each piece tied to an item of `<brief>`.
- The two synonymy-aware objectives (`synonymous`, `hierarchical`) are compared on one corpus and one backbone
  before either is called better (the README: never compared so far).
- Every job is named `dna-<what>`, the corpus prepares too (`dna-prep-human`, never `prep-human`): the submit
  script makes them `kron-dna-<what>`. A prepare named `prep-*` becomes `kron-prep-*`, a name the data loop uses
  too, and the seat would miss its own job. The clone's untracked environment sets `JOB_PREFIX=kron-dna-`.
- **Before a new run or a recipe change, every inherited setting is re-checked against the design being launched**,
  with its reason written in the launcher: each label store's bin size against the run's bins (sharp tracks finer
  than 128 bp once the core is at 64 or 32), each genome's assembly (mouse mm10 against mm39), each store's build
  date and loss. A published model's choice (Enformer, Borzoi) is never a reason on its own; our design and our
  measurements are. Why: Anton, 2026-12-07 ("it is stupid how you make decisions ... years behind us"), after weeks
  of 64- and 32-bp runs trained on 128-bp stores and mouse on mm10, which no seat had raised. Agreed: nothing checks
  it.
- **A launcher with new stores or flags is started once for a few steps on the run's own code before it is armed**
  (a watcher or a switch at a step). Why: 2026-12-07, the stage-2 switch was armed on code that could not read the
  strains' shared channel; the builder caught it by hand. Agreed: nothing checks it.

## On the desk, the work going on under the default

- what "win" means, and the validation design;
- the objective of the long pretraining run, and its token budget;
- any run over about 12 GPU-hours;
- a second device beyond `<share>`;
- dropping data.

## Grant

Commit and push the repository's main after the tests pass; its own jobs within `<share>`.
