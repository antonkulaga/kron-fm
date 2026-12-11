#!/bin/bash
#SBATCH --partition=GPUrequeue
#SBATCH --account=cluster
#SBATCH --constraint=gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/data/uq2347/scratch/kron-dna/eval2080/panel/genes_eval-%j.out
# (3 Dec) gene annotation on held-out species (builder's genes_eval.py score; 96-window lists in its genes-eval/ folders)
set -uo pipefail
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 KRON_FM_DATA=/data/uq2347/sources/kron-fm/data PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=/data/uq2347/sources/kron-fm-dna/.worktrees/run-headprobe; export PYTHONPATH=$W/src; cd $W
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python; S=/data/uq2347/scratch/kron-dna-build; T=/data/uq2347/sources/kron-fm/data/interim/tracks
R=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna
NEW="tiers-110000=$R/N-T64-C13B/checkpoint-step110000.pt old64-110000=$R/N-OLD64-C13B/checkpoint-step110000.pt jepa-100000=$R/N-T64-JEPA-C13/checkpoint-step100000.pt spectrum-70000=$R/N-SPECC-C13B/checkpoint-step70000.pt side-70000=$R/N-KP-C13B/checkpoint-step70000.pt kpall4-60000=$R/N-KP-ALL4-C13/checkpoint-step60000.pt"
for sp in dleu_asm228892v3 fnau_bfalnau1 rtyp_asm164234v2; do
  echo "== $sp $(date +%T)"; $P scripts/kron_dna/genes_eval.py score $S/genes-eval/$sp-v1 --name $sp --labels refseq=$T/$sp/gene-structure-refseq --dtype fp16 --chunk 131072 $NEW 2>&1 | grep -vE "Warn|rms_norm"
done
# D. virilis: before the fly labels (tiers 75k) and after (tiers 110k)
echo "== dvir $(date +%T)"; $P scripts/kron_dna/genes_eval.py score $S/genes-eval/dvir_dvirrs2-v1 --name dvir_dvirrs2 --labels refseq=$T/dvir_dvirrs2/gene-structure-refseq --dtype fp16 --chunk 131072 tiers-75000=$R/N-T64-T2T/checkpoint-step75000.pt tiers-110000=$R/N-T64-C13B/checkpoint-step110000.pt 2>&1 | grep -vE "Warn|rms_norm"
echo DONE
