#!/bin/bash
# (10 Dec) track bench of the frozen-trunk splice arms C/S/L (+ UL on the site-usage head), same 96 / fold windows as FP-210000-kron
#SBATCH --output=/data/uq2347/scratch/kron-dna/xbench-st-%j.out
set -uo pipefail
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=/data/uq2347/sources/kron-fm-dna/.worktrees/run-a49c1de; export PYTHONPATH=$WT/src; cd $WT
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python; B=/data/uq2347/scratch/kron-dna/xbench-fp210
$P scripts/kron_dna/xhead_bench.py score $B ST-C=/data/uq2347/scratch/kron-dna/splicetower/run-C/checkpoint.pt ST-S=/data/uq2347/scratch/kron-dna/splicetower/run-S/checkpoint.pt ST-L=/data/uq2347/scratch/kron-dna/splicetower/run-L/checkpoint.pt --chunk 131072 --dtype fp16 --dnase-head ''
$P scripts/kron_dna/xhead_bench.py score $B ST-UL=/data/uq2347/scratch/kron-dna/splicetower/run-UL/checkpoint.pt --chunk 131072 --dtype fp16 --dnase-head '' --splice-head siteuse --splice-as-is
echo "scored $(date +%T)"
