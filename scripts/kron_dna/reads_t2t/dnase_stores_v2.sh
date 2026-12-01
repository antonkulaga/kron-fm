#!/bin/bash
# The DNase stores again from the adapter-trimmed alignments (dnase.sh with TRIM=2: files <experiment>a{u,m}), as
# version 2 beside version 1: per cell line, then the joint store; same channel ids, a source check and a mask each.
#   dnase_stores_v2.sh X TRACKS_DIR CELL_LOWER [CELL_LOWER...]
set -euo pipefail
G=${GENOME:-chm13v2}
X=$1; T=$2; shift 2
# stops when the aligned FASTA and the prepared genome differ in chromosome names; C: the chromosome the source check reads
C=$(uv run python scripts/kron_dna/reads_t2t/genome_names.py "$(ls $X/fasta/*.fai | head -1)" --name $G)
build() {      # build SELECT OUT
  uv run --with pyBigWig python scripts/kron_dna/prep.py tracks binned $1 $X/bigwig $2 --name $G --bin 128 --workers 6 --exact
  uv run --with pyBigWig python scripts/kron_dna/check_stranded_store.py source $2 $X/bigwig $2/source-check.json --below 2 --name $G --chrom $C
  uv run --with pyBigWig python scripts/kron_dna/multi_mask.py $2 $X/bigwig --workers 6
}
joint=$X/select-joint-dnase-v2.tsv
head -1 $X/select-$1-dnase-v1.tsv > $joint
for lc in "$@"; do
  s=$X/select-$lc-dnase-v2.tsv      # the experiment and file columns end in u or m: the trimmed files are au, am
  awk -F'\t' 'BEGIN{OFS="\t"} NR>1 {$2=substr($2,1,length($2)-1) "a" substr($2,length($2)); $3=substr($3,1,length($3)-1) "a" substr($3,length($3))} {print}' $X/select-$lc-dnase-v1.tsv > $s
  out=$T/$lc-dnase-realigned-t2t-v2-bin128
  build $s $out
  printf '{\n "share": "none"\n}\n' > $out/share.json
  tail -n +2 $s >> $joint
done
awk -F'\t' 'BEGIN{OFS="\t"} NR>1 {$1=n++} {print}' $joint > $joint.part && mv $joint.part $joint
out=$T/joint-dnase-realigned-t2t-v2-bin128
build $joint $out
printf '{\n "share": "none",\n "cells": "%s"\n}\n' "$*" > $out/share.json
