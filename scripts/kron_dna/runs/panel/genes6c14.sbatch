#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --constraint=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=eval2080/panel/genes6c14-%j.out
# (4 Dec, new-species checkpoints; copy of genes6.sbatch) (3 Dec) gene annotation on the six short-lived held-out species (Anton: one per clade); env SPS = species names (space separated)
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
export CUDA_VISIBLE_DEVICES=${CARD:-0} OMP_NUM_THREADS=4 KRON_FM_DATA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=$KRON_DNA_REPO/.worktrees/run-species; export PYTHONPATH=$W/src; cd $W
P=$KRON_DNA_REPO/.venv/bin/python; S=${KRON_DNA_BENCH}-build; T=$KRON_FM_DATA/interim/tracks
R=$KRON_FM_DATA/output/runs/kron-dna; B=$KRON_DNA_BENCH/snapshots/bench-20261123b
CK="tiers14-150000=$R/N-T64-C14/checkpoint-step150000.pt jepa14-135000=$R/N-T64-JEPA-C14/checkpoint-step135000.pt old6414-160000=$R/N-OLD64-C14/checkpoint-step160000.pt spectrum14-115000=$R/N-SPECC-C14/checkpoint-step115000.pt side14-115000=$R/N-KP-C14/checkpoint-step115000.pt kpall414-85000=$R/N-KP-ALL4-C14/checkpoint-step85000.pt"
for sp in $SPS; do
  echo "== $sp $(date +%T)"; $P scripts/kron_dna/genes_eval.py score $S/genes-eval/$sp-v1 --name $sp --labels refseq=$T/$sp/gene-structure-refseq --dtype fp16 --chunk 131072 $CK 2>&1 | grep -vE "Warn|rms_norm"
done
echo DONE
