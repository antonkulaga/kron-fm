#!/bin/bash
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=xbench-corepath-%j.out
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=$KRON_DNA_REPO/.worktrees/run-95911f2; export PYTHONPATH=$WT/src; cd $WT
P=$KRON_DNA_REPO/.venv/bin/python; B=$KRON_DNA_BENCH/xbench-corepath
$P scripts/kron_dna/xhead_bench.py score $B-c path-c=$KRON_DNA_BENCH/corepath/run-3k/checkpoint.pt --splice-head splice_c --dnase-head '' --dtype fp16 --chunk 131072 2>&1 | grep -vE "Warning|rms_norm"
$P scripts/kron_dna/xhead_bench.py score $B-d path-d=$KRON_DNA_BENCH/corepath/run-3k/checkpoint.pt --splice-head splice_d --dnase-head '' --dtype fp16 --chunk 131072 2>&1 | grep -vE "Warning|rms_norm"
$P scripts/kron_dna/xhead_bench.py report $B-c --n-boot 20 --n-boot-ap 20 2>&1 | grep -vE "Warning"
$P scripts/kron_dna/xhead_bench.py report $B-d --n-boot 20 --n-boot-ap 20 2>&1 | grep -vE "Warning"
echo "done $(date +%T)"
