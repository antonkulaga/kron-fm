# KronGenome runs: launchers, panels and the benchmark board

The scripts the DNA trainer seat used to launch, evaluate and rank the KronGenome runs, copied from the cluster's
scratch folder (`/data/uq2347/scratch/kron-dna`) so each number on the genomic-benchmarks board can be traced to a
script and a commit. They are SLURM jobs for the haumea cluster and carry its paths; each file's header comments say
what it is for and when it changed (dated, with the message that asked for it).

| folder | what |
|---|---|
| `launchers/` | one `.sbatch` per training run (the `ARGS` line is the run's whole configuration; the run's `manifest.txt` records the args as run); `next-restart.md` the planned changes at the next restart |
| `panel/` | the variant panel run on every checkpoint: `auto_panel8.sh` watches the runs, `submit_one.sh` submits one test (binding, HAR, Vex-seq, eQTL, MFASS) on 2080 Ti nodes via `vb_node4.sbatch`, `report_one.sh` merges and scores it, `genes_hmm.sbatch` the gene-finding F1 |
| `board/` | `board_loop.sh` adds each finished panel to `results.tsv` / `genes6.tsv` and reposts the table (`render.py`) as the last message of #kron-fm>genomic benchmarks (`newest.py`) |
| `trackbench/` | track benchmarks (DNase, splice-site AP per chromosome) on chosen checkpoints |
| `splicetower/` | the frozen-trunk splice-head tests of 10 Dec (`mkargs.py` builds each arm's args from a run's manifest) |
| `headspan/` | the 11 Dec rescore of the binding head's span and both strands |
| `agboard/` | AlphaGenome 1 predictions merged into the board's format (evaluation only, non-commercial terms) |

Stop rules for the from-scratch runs: `docs/plans/krongenome-from-scratch-stop-rules-2026-12-06.md`.
