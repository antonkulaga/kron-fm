#!/bin/bash
# (11 Dec, dna-builder 649253732, Astra round 6) frame + protein 310k rescored with variant_bench --head-span / --both-strands (548abaa)
# usage: submit.sh BENCH ARM EXTRA...   (ARM names the output folder; EXTRA goes after the board's own args)
set -euo pipefail
B=$1; ARM=$2; shift 2; V=/data/uq2347/sources/kron-fm/data/interim/eval
export EW=/data/uq2347/sources/kron-fm-dna/.worktrees/run-548abaa
CKPT=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna/N-T64-FRAMEP-C14/checkpoint-step310000.pt; LABEL=framep14-310k
case $B in
  asb) n=8; A="--variants $V/adastra-asb-v1/variants.parquet --head chiptf --where match='tf_cell' --dtype fp16" ;;
  har) n=4; A="--variants $V/hsub-mpra-v1/variants.parquet --head dnase196b --where differential --read-col centre --flank-col half --dtype fp16" ;;
esac
export OUT=/data/uq2347/scratch/kron-dna/hspan/vb/$B-$ARM N=$n SARGS="$LABEL=$CKPT $A $*"; mkdir -p $OUT
for ((f = 0; f < n; f += 4)); do
  FIRST=$f sbatch --parsable --exclusive --export=ALL --job-name=kron-dna-hspan-$B-$ARM --constraint=gpu --nice=50 \
    --comment "seat=kron-fm/dna-trainer; what=head-span test $B $ARM, framep14 310k, shards $f-$((f+3)) of $n, 4 x 2080 Ti; eta=$(TZ=Europe/Berlin date -d '+75 min' +%FT%H:%M%:z); cuda=0-3" \
    /data/uq2347/scratch/kron-dna/eval2080/vb_node4.sbatch
done
