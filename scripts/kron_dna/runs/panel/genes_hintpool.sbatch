#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --constraint=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/data/uq2347/scratch/kron-dna/eval2080/panel/genes_hintpool-%j.out
# (5 Dec) the hint pilot at STEP with the builder's pooled-protein hint stores (clade-wide proteins, benchmark-hint-stores-pool.tsv)
# in place of the nearest-relative stores; no training. env STEP, SPS, CARD (pinned; else the card with most free memory).
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
CARD=${CARD:-}; [ -n "$CARD" ] || CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1); echo "card $CARD"
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=/data/uq2347/sources/kron-fm-dna/.worktrees/run-hint; export PYTHONPATH=$W/src; cd $W
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python; S=/data/uq2347/scratch/kron-dna-build; T=/data/uq2347/sources/kron-fm/data/interim/tracks
R=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna; H=$S/miniprot/benchmark-hint-stores-pool.tsv
for sp in $SPS; do
  hs=$(awk -v g=$sp '$1==g{print $2}' $H)
  echo "== $sp pool-hint $(date +%T) $hs"; $P scripts/kron_dna/genes_eval.py score $S/genes-eval/$sp-v1 --name $sp --labels refseq=$T/$sp/gene-structure-refseq --dtype fp16 --chunk 131072 --hint $hs "hint-$((STEP/1000))k+pool=$R/N-T64-C14-HINT/checkpoint-step$STEP.pt" 2>&1 | grep -vE "Warn|rms_norm"
done
echo DONE
