#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --constraint=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=eval2080/panel/silk_check-%j.out
# (5 Dec, the writer's check) tiers14 silkworm genic F1 fell 0.416 (150k, run-species code) -> 0.257 (155k, run-hint code):
# score 145k/150k/155k under both code trees to tell a code difference from checkpoint-to-checkpoint noise.
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1); echo "card $CARD"
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 KRON_FM_DATA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=$KRON_DNA_REPO/.venv/bin/python; S=${KRON_DNA_BENCH}-build; T=$KRON_FM_DATA/interim/tracks
R=$KRON_FM_DATA/output/runs/kron-dna/N-T64-C14; sp=bmor_asm3026992v2
for w in run-hint run-species; do
  W=$KRON_DNA_REPO/.worktrees/$w; export PYTHONPATH=$W/src; cd $W
  echo "== $w $(git rev-parse --short HEAD) $(date +%T)"
  $P scripts/kron_dna/genes_eval.py score $S/genes-eval/$sp-v1 --name $sp --labels refseq=$T/$sp/gene-structure-refseq --dtype fp16 --chunk 131072 \
    t145k=$R/checkpoint-step145000.pt t150k=$R/checkpoint-step150000.pt t155k=$R/checkpoint-step155000.pt 2>&1 | grep -vE "Warn|rms_norm"
done
echo DONE
