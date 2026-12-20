#!/bin/bash
# (10 Dec, Anton 648873375; builder 648879764) frozen-trunk splice-head test: ARM=C (own head, fresh) | S (short tower) | L (long tower);
# only xheads.splice trains, decoder frozen. env RUN CKPT STEPS ARM OUT.
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=splicetower/%x-%j.out
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 POLARS_MAX_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KRON_FM_DATA
W=${CODE:-$KRON_DNA_REPO/.worktrees/run-7248de3}; export PYTHONPATH=$W/src; cd $W
mkdir -p /tmp/kron-triton-$SLURM_JOB_ID; export TRITON_CACHE_DIR=/tmp/kron-triton-$SLURM_JOB_ID
P=$KRON_DNA_REPO/.venv/bin/python; OUT=${OUT:?}
ARGS=$($P $KRON_DNA_BENCH/splicetower/mkargs.py ${RUN:?} ${CKPT:?} ${STEPS:?} ${ARM:?})
mkdir -p $OUT; { echo "code $(git -C $W rev-parse --short HEAD), job $SLURM_JOB_ID, card $CARD, $(date '+%F %T')"; echo "args: $ARGS"; } > $OUT/manifest.txt
eval "$P -m kron_dna.cli genome-train $OUT $ARGS" 2>&1 | grep --line-buffered -vE "Warning|warn\(" | tee -a $OUT/train.log
rc=${PIPESTATUS[0]}; rm -rf /tmp/kron-triton-$SLURM_JOB_ID; echo "done $(date +%T), exit $rc"; exit $rc
