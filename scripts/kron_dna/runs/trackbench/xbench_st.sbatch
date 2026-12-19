#!/bin/bash
# (10 Dec) track bench of the frozen-trunk splice arms C/S/L (+ UL on the site-usage head), same 96 / fold windows as FP-210000-kron
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=xbench-st-%j.out
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=$KRON_DNA_REPO/.worktrees/run-a49c1de; export PYTHONPATH=$WT/src; cd $WT
P=$KRON_DNA_REPO/.venv/bin/python; B=$KRON_DNA_BENCH/xbench-fp210
$P scripts/kron_dna/xhead_bench.py score $B ST-C=$KRON_DNA_BENCH/splicetower/run-C/checkpoint.pt ST-S=$KRON_DNA_BENCH/splicetower/run-S/checkpoint.pt ST-L=$KRON_DNA_BENCH/splicetower/run-L/checkpoint.pt --chunk 131072 --dtype fp16 --dnase-head ''
$P scripts/kron_dna/xhead_bench.py score $B ST-UL=$KRON_DNA_BENCH/splicetower/run-UL/checkpoint.pt --chunk 131072 --dtype fp16 --dnase-head '' --splice-head siteuse --splice-as-is
echo "scored $(date +%T)"
