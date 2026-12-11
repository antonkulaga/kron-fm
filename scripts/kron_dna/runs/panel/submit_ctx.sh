#!/bin/bash
# one model through one panel test (env CKPT, LABEL); same SARGS as submit_panel.sh
set -euo pipefail
B=$1; V=/data/uq2347/sources/kron-fm/data/interim/eval
export EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-headprobe
case $LABEL in *14-*) EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-species ;; esac   # (4 Dec) C14 checkpoints carry xhead_hints, which the older code cannot load
case $LABEL in scratch32h50*) EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-e8677c6 ;; framep14-*|scratch*) EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-cb41d1d ;; esac   # (6 Dec) checkpoints from 8700818 on save layer_heads (4190cbc), which the run-species code cannot load; cb41d1d contains it
case $B in
  asb)    n=8; A="--variants $V/adastra-asb-v1/variants.parquet --head chiptf --where match='tf_cell' --dtype fp16" ;;
  eqtl)   n=8; A="--variants $V/gtex-finemap-v1/pairs.parquet --head dnase196b --read-col pos --flank 320 --dtype fp16" ;;
  har)    n=4; A="--variants $V/hsub-mpra-v1/variants.parquet --head dnase196b --where differential --read-col centre --flank-col half --dtype fp16" ;;
  mfass)  n=8; A="--variants $V/mfass-v1/variants.parquet --head splice --read-col exon_mid --flank-col half --dtype fp16" ;;   # (7 Dec) 27,733 exon variants, 1,050 splice-disrupting (Vex-seq has 31)
  vexseq) n=4; A="--variants $V/vexseq-v1/variants.parquet --head splice --read-col exon_mid --flank-col half --dtype fp16" ;;
esac
export OUT=/data/uq2347/scratch/kron-dna/eval2080/vb/$B-$LABEL N=$n SARGS="$LABEL=$CKPT $A ${XA:-}"; mkdir -p $OUT
for ((f = 0; f < n; f += 4)); do
  FIRST=$f sbatch --parsable --exclusive --export=ALL --job-name=kron-dna-$B-$LABEL --constraint=gpu --nice=50 \
    --comment "seat=kron-fm/dna-trainer; what=auto variant panel $B, $LABEL, shards $f-$((f+3)) of $n, 4 x 2080 Ti; eta=?; cuda=0-3" \
    /data/uq2347/scratch/kron-dna/eval2080/vb_node4.sbatch
done
