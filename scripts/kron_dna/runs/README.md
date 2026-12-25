# KronGenome runs: launchers, panels and the benchmark board

The scripts the DNA trainer seat used to launch, evaluate and rank the KronGenome runs, copied from the cluster's
scratch folder so each number on the genomic-benchmarks board can be traced to a script and a commit. They are SLURM
jobs written for one cluster; each file's header comments say what it is for and when it changed (dated, with the
message that asked for it).

## The folders the scripts read

No script names a machine's account or home directory (`tests/test_kron_dna_no_cluster_paths.py` scans this folder).
A script that needs a folder reads it from the environment and stops at its first command when it is missing:

| variable | what it points to |
|---|---|
| `KRON_FM_DATA` | kron-fm's data folder, the one `kron_core.paths` reads: `interim/` holds the genomes and track stores, `output/runs/kron-dna/` the runs |
| `KRON_DNA_BENCH` | the scratch folder of the launchers, panels and benchmark outputs (`denovo/`, `eval2080/`, `agboard/`); its sibling `${KRON_DNA_BENCH}-build` holds the builds |
| `KRON_DNA_REPO` | the kron-fm checkout the jobs run from: its `.venv` and the per-commit code under `.worktrees/run-<commit>` |

`#SBATCH --output` reads no variable, so each log path is written relative to `$KRON_DNA_BENCH`: submit from that
folder, or pass `--output=$KRON_DNA_BENCH/<path>` to `sbatch`. The lists under `launchers/` (`contacts-*.txt`,
`frame-species-flags*.txt`, `cf-s2.txt`) carry the text `$KRON_FM_DATA` in each path, and a launcher fills it in
as it reads a list.

| folder | what |
|---|---|
| `launchers/` | one `.sbatch` per training run (the `ARGS` line is the run's whole configuration; the run's `manifest.txt` records the args as run); `next-restart.md` the planned changes at the next restart |
| `panel/` | the variant panel run on every checkpoint: `auto_panel8.sh` watches the runs, `submit_one.sh` submits one test (binding, HAR, Vex-seq, eQTL, MFASS) on 2080 Ti nodes via `vb_node4.sbatch`, `report_one.sh` merges and scores it, `genes_hmm.sbatch` the gene-finding F1 |
| `board/` | `board_loop.sh` adds each finished panel to `results.tsv` / `genes6.tsv` and reposts the table (`render.py`) as the last message of #kron-fm>genomic benchmarks (`newest.py`) |
| `trackbench/` | track benchmarks (DNase, splice-site AP per chromosome) on chosen checkpoints |
| `splicetower/` | the frozen-trunk splice-head tests of 10 Dec (`mkargs.py` builds each arm's args from a run's manifest) |
| `headspan/` | the 11 Dec rescore of the binding head's span and both strands |
| `agboard/` | AlphaGenome 1 predictions merged into the board's format (evaluation only, non-commercial terms) |

## Keeping a checkpoint at chosen steps

`keep_step.py RUN_DIR K [K ...] [--ema]` copies `checkpoint.pt` to `checkpoint-step<K>.pt` only when the `step`
inside the file equals K (with `--ema` also `checkpoint-ema.pt` to `checkpoint-ema-step<K>.pt`, judged by its own
step). It reads the step from the zip's `data.pkl` entry without torch, copies from one open handle through a `.part`
file, reads the copy's step back before naming it, never overwrites and always exits 0. The older launchers' loop
(the last `step N` of `train.log`, `sleep 180`, `cp`) could put a later step's weights under the step-K name when
`checkpoint.pt` had moved on; a launcher's keeper is now this loop, which says a kept, missed or failed copy once:

```bash
( declare -A said; while sleep 120; do
    while IFS= read -r line; do
      set -- $line; key="$1 $2 ${line##* }"
      case $1 in kept|missed:|failed:) [ -n "${said[$key]:-}" ] || { echo "$line"; said[$key]=1; } ;; esac
    done < <($P $W/scripts/kron_dna/runs/keep_step.py $OUT $(seq 175000 5000 380000) --ema)
  done ) &
KEEP=$!
```

`missed: checkpoint.pt holds step S > K` means that copy can no longer be made (checkpoints written less than about
two minutes apart, or a restart past K). The file imports nothing of the package, so `$W` may be any checkout.

Stop rules for the from-scratch runs: `docs/plans/krongenome-from-scratch-stop-rules-2026-12-06.md`.
