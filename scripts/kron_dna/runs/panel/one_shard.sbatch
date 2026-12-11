#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --constraint=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/data/uq2347/scratch/kron-dna/eval2080/vb/%x-%j.out
# (2 Dec) one variant_bench shard on one 2080 Ti: env OUT, SARGS, I, N, EW
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data CUDA_VISIBLE_DEVICES=0
mkdir -p /tmp/kron-triton-$SLURM_JOB_ID; export TRITON_CACHE_DIR=/tmp/kron-triton-$SLURM_JOB_ID
export PYTHONPATH=$EW/src; cd $EW
/data/uq2347/sources/kron-fm-dna/.venv/bin/python scripts/kron_dna/variant_bench.py score $OUT $SARGS --shard $I/$N > $OUT/shard-$I.log 2>&1; echo "shard $I exit $?"
rm -rf /tmp/kron-triton-$SLURM_JOB_ID
