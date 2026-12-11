#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --constraint=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/data/uq2347/scratch/kron-dna/eval2080/panel/genes_hint-%j.out
# (4 Dec, Anton: "I need refinement to be benchmarked") six-species genes for the hint pilot at STEP: the pilot without hint, the
# pilot with miniprot's hint (the refinement), and the plain T64-C14 at the same step when it exists. env STEP, SPS, CARD.
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
# (4 Dec) no GRES: take the card with the most free memory on this node (a pinned card 0 was full of another job)
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1); echo "card $CARD"
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=/data/uq2347/sources/kron-fm-dna/.worktrees/run-hint; export PYTHONPATH=$W/src; cd $W
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python; S=/data/uq2347/scratch/kron-dna-build; T=/data/uq2347/sources/kron-fm/data/interim/tracks
R=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna; H=$S/miniprot/benchmark-hint-stores.tsv
PILOT="hint-$((STEP/1000))k=$R/N-T64-C14-HINT/checkpoint-step$STEP.pt"
PLAIN=""; [ -e $R/N-T64-C14/checkpoint-step$STEP.pt ] && PLAIN="tiers14-$((STEP/1000))k=$R/N-T64-C14/checkpoint-step$STEP.pt"
for sp in $SPS; do
  hs=$(awk -v g=$sp '$1==g{print $2}' $H)
  echo "== $sp no-hint $(date +%T)"; $P scripts/kron_dna/genes_eval.py score $S/genes-eval/$sp-v1 --name $sp --labels refseq=$T/$sp/gene-structure-refseq --dtype fp16 --chunk 131072 $PILOT $PLAIN 2>&1 | grep -vE "Warn|rms_norm"
  echo "== $sp with-hint $(date +%T)"; $P scripts/kron_dna/genes_eval.py score $S/genes-eval/$sp-v1 --name $sp --labels refseq=$T/$sp/gene-structure-refseq --dtype fp16 --chunk 131072 --hint $hs ${PILOT/=/+hint=} 2>&1 | grep -vE "Warn|rms_norm"
done
echo DONE
