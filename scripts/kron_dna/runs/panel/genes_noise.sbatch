#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --constraint=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=eval2080/panel/genes_noise-%j.out
# (5 Dec) the genes test noise band: tiers14 at 135k/140k/145k on the six species (150k/155k already scored), run-species code.
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1); echo "card $CARD"
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 KRON_FM_DATA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=$KRON_DNA_REPO/.venv/bin/python; S=${KRON_DNA_BENCH}-build; T=$KRON_FM_DATA/interim/tracks
R=$KRON_FM_DATA/output/runs/kron-dna/N-T64-C14
W=$KRON_DNA_REPO/.worktrees/run-species; export PYTHONPATH=$W/src; cd $W
for sp in $SPS; do
  echo "== $sp $(date +%T)"
  $P scripts/kron_dna/genes_eval.py score $S/genes-eval/$sp-v1 --name $sp --labels refseq=$T/$sp/gene-structure-refseq --dtype fp16 --chunk 131072 \
    t135k=$R/checkpoint-step135000.pt t140k=$R/checkpoint-step140000.pt t145k=$R/checkpoint-step145000.pt 2>&1 | grep -vE "Warn|rms_norm"
done
echo DONE
