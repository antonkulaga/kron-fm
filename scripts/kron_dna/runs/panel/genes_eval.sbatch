#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --constraint=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=eval2080/panel/genes_eval-%j.out
# (3 Dec) gene annotation on held-out species (builder's genes_eval.py score; 96-window lists in its genes-eval/ folders)
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 KRON_FM_DATA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=$KRON_DNA_REPO/.worktrees/run-headprobe; export PYTHONPATH=$W/src; cd $W
P=$KRON_DNA_REPO/.venv/bin/python; S=${KRON_DNA_BENCH}-build; T=$KRON_FM_DATA/interim/tracks
R=$KRON_FM_DATA/output/runs/kron-dna
NEW="tiers-110000=$R/N-T64-C13B/checkpoint-step110000.pt old64-110000=$R/N-OLD64-C13B/checkpoint-step110000.pt jepa-100000=$R/N-T64-JEPA-C13/checkpoint-step100000.pt spectrum-70000=$R/N-SPECC-C13B/checkpoint-step70000.pt side-70000=$R/N-KP-C13B/checkpoint-step70000.pt kpall4-60000=$R/N-KP-ALL4-C13/checkpoint-step60000.pt"
for sp in dleu_asm228892v3 fnau_bfalnau1 rtyp_asm164234v2; do
  echo "== $sp $(date +%T)"; $P scripts/kron_dna/genes_eval.py score $S/genes-eval/$sp-v1 --name $sp --labels refseq=$T/$sp/gene-structure-refseq --dtype fp16 --chunk 131072 $NEW 2>&1 | grep -vE "Warn|rms_norm"
done
# D. virilis: before the fly labels (tiers 75k) and after (tiers 110k)
echo "== dvir $(date +%T)"; $P scripts/kron_dna/genes_eval.py score $S/genes-eval/dvir_dvirrs2-v1 --name dvir_dvirrs2 --labels refseq=$T/dvir_dvirrs2/gene-structure-refseq --dtype fp16 --chunk 131072 tiers-75000=$R/N-T64-T2T/checkpoint-step75000.pt tiers-110000=$R/N-T64-C13B/checkpoint-step110000.pt 2>&1 | grep -vE "Warn|rms_norm"
echo DONE
