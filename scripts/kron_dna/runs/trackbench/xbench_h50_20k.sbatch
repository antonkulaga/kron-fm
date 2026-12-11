#!/bin/bash
#SBATCH --output=/data/uq2347/scratch/kron-dna/xbench-h50-20k-%j.out
set -uo pipefail
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=/data/uq2347/sources/kron-fm-dna/.worktrees/run-e8677c6; export PYTHONPATH=$WT/src; cd $WT
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python; B=/data/uq2347/scratch/kron-dna/xbench-fp210
$P scripts/kron_dna/xhead_bench.py score $B H50-20000=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna/N-SCRATCH32F-H50-S2-C15/checkpoint-step20000.pt S128-20000=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna/N-SCRATCH128A-C14/checkpoint-step20000.pt S128F-20000=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna/N-SCRATCH128A-32F-C14/checkpoint-step20000.pt --dtype fp16 --chunk 131072 2>&1 | grep -vE "Warning|rms_norm"
$P scripts/kron_dna/xhead_bench.py report $B --n-boot 20 --n-boot-ap 20 2>&1 | grep -vE "Warning"
echo "done $(date +%T)"
