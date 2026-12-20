#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --constraint=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=eval2080/panel/genes_hmm-%j.out
# (5 Dec, builder 647408241) the frame run scored with the frame-aware decoder (dna-builder 96407d1): cds_exon_f1_hmm_frame against cds_exon_f1_terminal. env RUN LAB STEP SPS CARD.
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
CARD=${CARD:-}; [ -n "$CARD" ] || CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1); echo "card $CARD"
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 KRON_FM_DATA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=$KRON_DNA_REPO/.venv/bin/python; S=${KRON_DNA_BENCH}-build; T=$KRON_FM_DATA/interim/tracks
R=${RUN:?}
W=$KRON_DNA_REPO/.worktrees/scorer-hmm; export PYTHONPATH=$W/src; cd $W
case $LAB in scratch8bp*|scratch32h50*) W=$KRON_DNA_REPO/.worktrees/run-e8677c6; export PYTHONPATH=$W/src; cd $W ;; scratch*) W=$KRON_DNA_REPO/.worktrees/run-cb41d1d; export PYTHONPATH=$W/src; cd $W ;; esac   # (6 Dec) the from-scratch runs save --head-dim (e1a3596), which 9048e95 cannot load; cb41d1d holds 9048e95's scorer unchanged (no scorer file differs) plus that model code
case $LAB in scratch32h50-2[1-9]k|scratch32h50-[3-9][0-9]k|scratch32h50-[1-9][0-9][0-9]k) W=$KRON_DNA_REPO/.worktrees/run-2810412; export PYTHONPATH=$W/src; cd $W ;; scratch32full*|scratch64full*) W=$KRON_DNA_REPO/.worktrees/run-f8e601a; export PYTHONPATH=$W/src; cd $W ;; esac   # (11 Dec) stage-3 and full-run configs need their own code
for sp in $SPS; do
  echo "== $sp $(date +%T)"
  $P scripts/kron_dna/genes_eval.py score $S/genes-eval/$sp-v1 --name $sp --labels refseq=$T/$sp/gene-structure-refseq --dtype fp16 --chunk 131072 \
    ${LAB:?}=$R/checkpoint-step${STEP:?}.pt 2>&1 | grep -vE "Warn|rms_norm"
done
echo DONE
