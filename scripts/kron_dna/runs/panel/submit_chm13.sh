#!/bin/bash
# one model through one panel test (env CKPT, LABEL); same SARGS as submit_panel.sh
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -euo pipefail
B=$1; V=$KRON_FM_DATA/interim/eval
export EW=$KRON_DNA_REPO/.worktrees/run-82b6050
case $B in
  asb)    n=8; A="--variants $V/adastra-asb-v1/variants.parquet --head chiptf --where match='tf_cell' --dtype fp16" ;;
  eqtl)   n=8; A="--variants $V/gtex-finemap-v1/pairs.parquet --head dnase196b --read-col pos --flank 320 --dtype fp16" ;;
  har)    n=4; A="--variants $V/hsub-mpra-v1/variants-chm13v2.parquet --name chm13v2 --head ${HEAD:-dnase196b} --where differential --read-col centre --flank-col half --dtype fp16" ;;
  mfass)  n=8; A="--variants $V/mfass-v1/variants.parquet --head splice --read-col exon_mid --flank-col half --dtype fp16" ;;   # (7 Dec) 27,733 exon variants, 1,050 splice-disrupting (Vex-seq has 31)
  vexseq) n=4; A="--variants $V/vexseq-v1/variants.parquet --head splice --read-col exon_mid --flank-col half --dtype fp16" ;;
esac
export OUT=$KRON_DNA_BENCH/eval2080/vb/$B-$LABEL N=$n SARGS="$LABEL=$CKPT $A"; mkdir -p $OUT
for ((f = 0; f < n; f += 4)); do
  FIRST=$f sbatch --parsable --exclusive --export=ALL --job-name=kron-dna-$B-$LABEL --constraint=gpu --nice=50 \
    --comment "seat=kron-fm/dna-trainer; what=auto variant panel $B, $LABEL, shards $f-$((f+3)) of $n, 4 x 2080 Ti; eta=?; cuda=0-3" \
    $KRON_DNA_BENCH/eval2080/vb_node4.sbatch
done
