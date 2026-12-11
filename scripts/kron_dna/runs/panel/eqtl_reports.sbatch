#!/bin/bash
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nice=100
#SBATCH --output=/data/uq2347/scratch/kron-dna/eval2080/panel/eqtl_reports-%j.out
# (2 Dec) report-eqtl for every scored model (slow LOCO probe: off the login node)
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 POLARS_MAX_THREADS=8 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data
cd /data/uq2347/sources/kron-fm-dna/.worktrees/run-headprobe; export PYTHONPATH=$PWD/src
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python; VB=/data/uq2347/scratch/kron-dna/eval2080/vb
for d in eqtl-local-D-328000 eqtl-local-F-221000 eqtl-local-A3-40000 eqtl-A-400k eqtl-tiers95k eqtl-jepa85k eqtl-spectrum60k eqtl-side60k eqtl-old64-95k eqtl-kpall4-55k eqtl-old32-45k eqtl-untrained; do
  L=${d#eqtl-}; L=${L#local-}; [ -d $VB/$d ] || { echo "== $d: not scored"; continue; }
  ls $VB/$d/pred 2>/dev/null | grep -q . || $P scripts/kron_dna/variant_bench.py merge $VB/$d $L --shards 8 >/dev/null 2>&1
  echo "== $d $(date +%T)"; $P scripts/kron_dna/variant_bench.py report-eqtl $VB/$d 2>&1 | grep -vE "Warn|rms_norm|warnings.warn"
done; echo DONE
