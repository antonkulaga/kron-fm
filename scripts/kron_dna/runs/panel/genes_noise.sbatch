#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --constraint=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/data/uq2347/scratch/kron-dna/eval2080/panel/genes_noise-%j.out
# (5 Dec) the genes test noise band: tiers14 at 135k/140k/145k on the six species (150k/155k already scored), run-species code.
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1); echo "card $CARD"
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python; S=/data/uq2347/scratch/kron-dna-build; T=/data/uq2347/sources/kron-fm/data/interim/tracks
R=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna/N-T64-C14
W=/data/uq2347/sources/kron-fm-dna/.worktrees/run-species; export PYTHONPATH=$W/src; cd $W
for sp in $SPS; do
  echo "== $sp $(date +%T)"
  $P scripts/kron_dna/genes_eval.py score $S/genes-eval/$sp-v1 --name $sp --labels refseq=$T/$sp/gene-structure-refseq --dtype fp16 --chunk 131072 \
    t135k=$R/checkpoint-step135000.pt t140k=$R/checkpoint-step140000.pt t145k=$R/checkpoint-step145000.pt 2>&1 | grep -vE "Warn|rms_norm"
done
echo DONE
