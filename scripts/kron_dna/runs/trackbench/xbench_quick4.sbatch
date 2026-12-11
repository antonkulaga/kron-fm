#!/bin/bash
#SBATCH --partition=compute
#SBATCH --account=itmz
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/data/uq2347/scratch/kron-dna/xbench-quick4-%j.out
# xhead bench quick report (20 boots) for A3-40000, F-221000, D-328000 beside A1m-60k, F-170k and AlphaGenome (bench now10, 23 Nov)
set -uo pipefail
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 POLARS_MAX_THREADS=8 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data
WT=/data/uq2347/sources/kron-fm-dna/.worktrees/run-625e900
cd $WT && PYTHONPATH=$WT/src /data/uq2347/sources/kron-fm-dna/.venv/bin/python scripts/kron_dna/xhead_bench.py report /data/uq2347/scratch/kron-dna/xbench-quick4 --n-boot 20 --n-boot-ap 20 2>&1 | grep -vE "Warning"
echo "done $(date +%T)"
