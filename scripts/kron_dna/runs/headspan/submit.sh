#!/bin/bash
# (11 Dec, dna-builder 649253732, Astra round 6) frame + protein 310k rescored with variant_bench --head-span / --both-strands (548abaa)
# usage: submit.sh BENCH ARM EXTRA...   (ARM names the output folder; EXTRA goes after the board's own args)
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -euo pipefail
B=$1; ARM=$2; shift 2; V=$KRON_FM_DATA/interim/eval
export EW=$KRON_DNA_REPO/.worktrees/run-548abaa
CKPT=$KRON_FM_DATA/output/runs/kron-dna/N-T64-FRAMEP-C14/checkpoint-step310000.pt; LABEL=framep14-310k
case $B in
  asb) n=8; A="--variants $V/adastra-asb-v1/variants.parquet --head chiptf --where match='tf_cell' --dtype fp16" ;;
  har) n=4; A="--variants $V/hsub-mpra-v1/variants.parquet --head dnase196b --where differential --read-col centre --flank-col half --dtype fp16" ;;
esac
export OUT=$KRON_DNA_BENCH/hspan/vb/$B-$ARM N=$n SARGS="$LABEL=$CKPT $A $*"; mkdir -p $OUT
for ((f = 0; f < n; f += 4)); do
  FIRST=$f sbatch --parsable --exclusive --export=ALL --job-name=kron-dna-hspan-$B-$ARM --constraint=gpu --nice=50 \
    --comment "seat=kron-fm/dna-trainer; what=head-span test $B $ARM, framep14 310k, shards $f-$((f+3)) of $n, 4 x 2080 Ti; eta=$(TZ=Europe/Berlin date -d '+75 min' +%FT%H:%M%:z); cuda=0-3" \
    $KRON_DNA_BENCH/eval2080/vb_node4.sbatch
done
