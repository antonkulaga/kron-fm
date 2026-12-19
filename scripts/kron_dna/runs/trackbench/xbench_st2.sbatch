#!/bin/bash
# (10 Dec) track bench of the frozen-trunk splice arms C/S/L (+ UL on the site-usage head), same 96 / fold windows as FP-210000-kron
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=xbench-st2-%j.out
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=$KRON_DNA_REPO/.worktrees/run-322e21a; export PYTHONPATH=$WT/src; cd $WT
P=$KRON_DNA_REPO/.venv/bin/python; B=$KRON_DNA_BENCH/xbench-fp210
$P scripts/kron_dna/xhead_bench.py score $B R2-F=$KRON_DNA_BENCH/splicetower/run-F/checkpoint.pt R2-T=$KRON_DNA_BENCH/splicetower/run-T/checkpoint.pt R2-TT=$KRON_DNA_BENCH/splicetower/run-TT/checkpoint.pt --chunk 131072 --dtype fp16 --dnase-head ''
$P scripts/kron_dna/xhead_bench.py score $B UL2=$KRON_DNA_BENCH/splicetower/run-UL/checkpoint.pt --chunk 131072 --dtype fp16 --dnase-head '' --splice-head siteuse --splice-as-is
echo "scored $(date +%T)"
