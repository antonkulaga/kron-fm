#!/bin/bash
#SBATCH --output=/data/uq2347/scratch/kron-dna/xbench-corepath-%j.out
set -uo pipefail
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=/data/uq2347/sources/kron-fm-dna/.worktrees/run-95911f2; export PYTHONPATH=$WT/src; cd $WT
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python; B=/data/uq2347/scratch/kron-dna/xbench-corepath
$P scripts/kron_dna/xhead_bench.py score $B-c path-c=/data/uq2347/scratch/kron-dna/corepath/run-3k/checkpoint.pt --splice-head splice_c --dnase-head '' --dtype fp16 --chunk 131072 2>&1 | grep -vE "Warning|rms_norm"
$P scripts/kron_dna/xhead_bench.py score $B-d path-d=/data/uq2347/scratch/kron-dna/corepath/run-3k/checkpoint.pt --splice-head splice_d --dnase-head '' --dtype fp16 --chunk 131072 2>&1 | grep -vE "Warning|rms_norm"
$P scripts/kron_dna/xhead_bench.py report $B-c --n-boot 20 --n-boot-ap 20 2>&1 | grep -vE "Warning"
$P scripts/kron_dna/xhead_bench.py report $B-d --n-boot 20 --n-boot-ap 20 2>&1 | grep -vE "Warning"
echo "done $(date +%T)"
