#!/bin/bash
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=xbench-h50-20k-%j.out
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=$KRON_DNA_REPO/.worktrees/run-e8677c6; export PYTHONPATH=$WT/src; cd $WT
P=$KRON_DNA_REPO/.venv/bin/python; B=$KRON_DNA_BENCH/xbench-fp210
$P scripts/kron_dna/xhead_bench.py score $B H50-20000=$KRON_FM_DATA/output/runs/kron-dna/N-SCRATCH32F-H50-S2-C15/checkpoint-step20000.pt S128-20000=$KRON_FM_DATA/output/runs/kron-dna/N-SCRATCH128A-C14/checkpoint-step20000.pt S128F-20000=$KRON_FM_DATA/output/runs/kron-dna/N-SCRATCH128A-32F-C14/checkpoint-step20000.pt --dtype fp16 --chunk 131072 2>&1 | grep -vE "Warning|rms_norm"
$P scripts/kron_dna/xhead_bench.py report $B --n-boot 20 --n-boot-ap 20 2>&1 | grep -vE "Warning"
echo "done $(date +%T)"
