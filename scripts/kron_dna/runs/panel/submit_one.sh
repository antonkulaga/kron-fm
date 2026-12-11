#!/bin/bash
# one model through one panel test (env CKPT, LABEL); same SARGS as submit_panel.sh
set -euo pipefail
B=$1; V=/data/uq2347/sources/kron-fm/data/interim/eval
export EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-headprobe
case $LABEL in *14-*) EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-species ;; esac   # (4 Dec) C14 checkpoints carry xhead_hints, which the older code cannot load
case $LABEL in scratch8bp*|scratch32h50*) EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-e8677c6 ;; framep14-*|scratch*) EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-cb41d1d ;; esac   # (6 Dec) checkpoints from 8700818 on save layer_heads (4190cbc), which the run-species code cannot load; cb41d1d contains it
case $LABEL in scratch32h50-2[1-9]k|scratch32h50-[3-9][0-9]k|scratch32h50-[1-9][0-9][0-9]k) EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-2810412 ;; scratch32full*|scratch64full*) EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-548abaa ;; esac   # (11 Dec pm) 548abaa contains f8e601a and has --both-strands   # (11 Dec) 32bp 8 Dec stage 3 (from 20k) trained on 2810412, 32bp full on f8e601a: e8677c6 cannot load their configs
case $B in
  asb)    n=8; A="--variants $V/adastra-asb-v1/variants.parquet --head chiptf --where match='tf_cell' --dtype fp16" ;;
  eqtl)   n=8; A="--variants $V/gtex-finemap-v1/pairs.parquet --head dnase196b --read-col pos --flank 320 --dtype fp16" ;;
  har)    n=4; A="--variants $V/hsub-mpra-v1/variants.parquet --head dnase196b --where differential --read-col centre --flank-col half --dtype fp16" ;;
  mfass)  n=8; A="--variants $V/mfass-v1/variants.parquet --head splice --read-col exon_mid --flank-col half --dtype fp16" ;;   # (7 Dec) 27,733 exon variants, 1,050 splice-disrupting (Vex-seq has 31)
  vexseq) n=4; A="--variants $V/vexseq-v1/variants.parquet --head splice --read-col exon_mid --flank-col half --dtype fp16" ;;
esac
# (11 Dec, head-span rescore + builder 649303193) binding read on both strands from the 32bp / 64bp full runs on; for one round
# the one-strand read too, in asb1s-LABEL (reported by hand beside the board's)
BS=""; case $LABEL in scratch32full*|scratch64full*) [ $B = asb ] && { BS=" --both-strands"; ONE=1; } ;; esac
if [ "${ONE:-0}" = 1 ] && [ "${ONESTRAND_DONE:-0}" = 0 ]; then
  ONESTRAND_DONE=1 OUTB=asb1s bash "$0" "$B"; fi
[ "${OUTB:-}" = asb1s ] && BS=""
A="$A$BS"
export OUT=/data/uq2347/scratch/kron-dna/eval2080/vb/${OUTB:-$B}-$LABEL N=$n SARGS="$LABEL=$CKPT $A"; mkdir -p $OUT
for ((f = 0; f < n; f += 4)); do
  FIRST=$f sbatch --parsable --exclusive --export=ALL --job-name=kron-dna-$B-$LABEL --constraint=gpu --nice=50 \
    --comment "seat=kron-fm/dna-trainer; what=auto variant panel $B, $LABEL, shards $f-$((f+3)) of $n, 4 x 2080 Ti; eta=?; cuda=0-3" \
    /data/uq2347/scratch/kron-dna/eval2080/vb_node4.sbatch
done
