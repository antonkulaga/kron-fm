#!/bin/bash
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --nice=100
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=eval2080/panel/eqtl_reports-%j.out
# (2 Dec) report-eqtl for every scored model (slow LOCO probe: off the login node)
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 POLARS_MAX_THREADS=8 KRON_FM_DATA
cd $KRON_DNA_REPO/.worktrees/run-headprobe; export PYTHONPATH=$PWD/src
P=$KRON_DNA_REPO/.venv/bin/python; VB=$KRON_DNA_BENCH/eval2080/vb
for d in eqtl-local-D-328000 eqtl-local-F-221000 eqtl-local-A3-40000 eqtl-A-400k eqtl-tiers95k eqtl-jepa85k eqtl-spectrum60k eqtl-side60k eqtl-old64-95k eqtl-kpall4-55k eqtl-old32-45k eqtl-untrained; do
  L=${d#eqtl-}; L=${L#local-}; [ -d $VB/$d ] || { echo "== $d: not scored"; continue; }
  ls $VB/$d/pred 2>/dev/null | grep -q . || $P scripts/kron_dna/variant_bench.py merge $VB/$d $L --shards 8 >/dev/null 2>&1
  echo "== $d $(date +%T)"; $P scripts/kron_dna/variant_bench.py report-eqtl $VB/$d 2>&1 | grep -vE "Warn|rms_norm|warnings.warn"
done; echo DONE
