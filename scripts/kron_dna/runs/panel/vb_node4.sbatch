#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=eval2080/vb/%x-%j.out
# (24 Nov, copy of vb_node3.sbatch: code worktree from EW, default run-55c96b2 with the long-allele fix) variant_bench shards on one 2080 Ti node: 4 shards (cards 0-3) of N; env: OUT, SARGS, FIRST, N
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA
P=$KRON_DNA_REPO/.venv/bin/python; EW=${EW:-$KRON_DNA_REPO/.worktrees/run-55c96b2}
export PYTHONPATH=$EW/src; cd $EW
for k in 0 1 2 3; do i=$((FIRST + k)); [ $i -lt $N ] || continue
  ( mkdir -p /tmp/kron-triton-$SLURM_JOB_ID-$k
    for try in 1 2; do  # (3 Dec) one retry when the shared filesystem briefly loses a file (FileNotFoundError seen twice; 5 Dec also triton "@jit functions should be defined in a Python file", twice)
      TRITON_CACHE_DIR=/tmp/kron-triton-$SLURM_JOB_ID-$k CUDA_VISIBLE_DEVICES=$k $P scripts/kron_dna/variant_bench.py score $OUT $SARGS --shard $i/$N > $OUT/shard-$i.log 2>&1; rc=$?
      [ $rc -ne 0 ] && [ $try -eq 1 ] && grep -qE "FileNotFoundError|should be defined in a Python file" $OUT/shard-$i.log && { cp $OUT/shard-$i.log $OUT/shard-$i.try1.log; sleep 60; continue; }
      break; done
    echo "shard $i exit $rc $(date +%T)" ) &
done
wait; rm -rf /tmp/kron-triton-$SLURM_JOB_ID-*; echo "node done $(date +%T)"
