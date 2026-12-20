#!/bin/bash
# (2 Dec 00:xx, Anton: "benchmark everything to see which of the models is the most promising") the variant panel
# A, D and F got on 23-24 Nov (same SARGS as then), for the current kept checkpoint of every run + the untrained net.
# usage: submit_panel.sh BENCH  (asb | eqtl | har | vexseq); values reach sbatch through the environment (no --export
# with commas: 1 Dec lesson).
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -euo pipefail
B=$1
R=$KRON_FM_DATA/output/runs/kron-dna; V=$KRON_FM_DATA/interim/eval
S=$KRON_DNA_BENCH/snapshots
declare -A CK=(
 [tiers75k]=$R/N-T64-T2T/checkpoint-step75000.pt
 [jepa65k]=$R/N-T64-JEPA-T2T/checkpoint-step65000.pt
 [side45k]=$R/N-KP-T2T/checkpoint-step45000.pt
 [spectrum45k]=$R/N-SPECC-T2T/checkpoint-step45000.pt
 [old64-75k]=$R/N-OLD64-T2T/checkpoint-step75000.pt
 [old32-45k]=$R/N-OLD32-T2T/checkpoint-step45000.pt
 [untrained]=$S/baselines/T64-untrained.pt
 [kpall4-50k]=$R/N-KP-ALL4-C13/checkpoint-step50000.pt
 [F-221k]=$S/bench-20261123b/F-221000.pt
 [A3-40k]=$S/bench-20261123b/A3-40000.pt
 [A-400k]=$S/bench-20261121/A-400k.pt
 [F-75k]=$S/F-1mb-xh32-75k-20261119.pt
 [tiers95k]=$R/N-T64-C13/checkpoint-step95000.pt
 [jepa85k]=$R/N-T64-JEPA-C13/checkpoint-step85000.pt
 [spectrum60k]=$R/N-SPECC-C13/checkpoint-step60000.pt
 [side60k]=$R/N-KP-C13/checkpoint-step60000.pt
 [old64-95k]=$R/N-OLD64-C13/checkpoint-step95000.pt
 [kpall4-55k]=$R/N-KP-ALL4-C13/checkpoint-step55000.pt )
export EW=$KRON_DNA_REPO/.worktrees/run-headprobe
sub() { # LABEL N SARGS-tail
  local L=$1 n=$2; shift 2
  export OUT=$KRON_DNA_BENCH/eval2080/vb/$B-$L N=$n SARGS="$L=${CK[$L]} $*"; mkdir -p $OUT
  for ((f = 0; f < n; f += 4)); do
    FIRST=$f sbatch --parsable --exclusive --export=ALL --job-name=kron-dna-$B-$L --constraint=gpu \
      --comment "seat=kron-fm/dna-trainer; what=variant panel $B, $L, shards $f-$((f+3)) of $n, 4 x 2080 Ti; eta=?; cuda=0-3" \
      $KRON_DNA_BENCH/eval2080/vb_node4.sbatch
  done; }
for L in ${ONLY:-${!CK[@]}}; do
  case $B in
    asb)    sub $L 8 --variants $V/adastra-asb-v1/variants.parquet --head chiptf --where "match='tf_cell'" --dtype fp16 ;;
    eqtl)   sub $L 8 --variants $V/gtex-finemap-v1/pairs.parquet --head dnase196b --read-col pos --flank 320 --dtype fp16 ;;
    har)    sub $L 4 --variants $V/hsub-mpra-v1/variants.parquet --head dnase196b --where differential --read-col centre --flank-col half --dtype fp16 ;;
    vexseq) sub $L 4 --variants $V/vexseq-v1/variants.parquet --head splice --read-col exon_mid --flank-col half --dtype fp16 ;;
  esac
done
