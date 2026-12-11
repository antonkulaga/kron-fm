#!/bin/bash
#SBATCH --output=/data/uq2347/scratch/kron-dna/xbench-fp210-onelayer-%j.out
set -uo pipefail
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=/data/uq2347/sources/kron-fm-dna/.worktrees/run-cb41d1d; export PYTHONPATH=$WT/src; cd $WT
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python; B=/data/uq2347/scratch/kron-dna/xbench-fp210
$P scripts/kron_dna/xhead_bench.py score $B  FP-210000-off0=/data/uq2347/scratch/kron-dna/rankcut/fp210-off0.pt FP-210000-off1=/data/uq2347/scratch/kron-dna/rankcut/fp210-off1.pt FP-210000-off2=/data/uq2347/scratch/kron-dna/rankcut/fp210-off2.pt FP-210000-off3=/data/uq2347/scratch/kron-dna/rankcut/fp210-off3.pt FP-210000-off4=/data/uq2347/scratch/kron-dna/rankcut/fp210-off4.pt FP-210000-off5=/data/uq2347/scratch/kron-dna/rankcut/fp210-off5.pt FP-210000-off6=/data/uq2347/scratch/kron-dna/rankcut/fp210-off6.pt FP-210000-off7=/data/uq2347/scratch/kron-dna/rankcut/fp210-off7.pt FP-210000-off8=/data/uq2347/scratch/kron-dna/rankcut/fp210-off8.pt FP-210000-noskip=/data/uq2347/scratch/kron-dna/rankcut/fp210-noskip.pt --dtype fp16 --chunk 131072 2>&1 | grep -vE "Warning|rms_norm"
$P scripts/kron_dna/xhead_bench.py report $B --n-boot 20 --n-boot-ap 20 2>&1 | grep -vE "Warning"
echo "done $(date +%T)"
