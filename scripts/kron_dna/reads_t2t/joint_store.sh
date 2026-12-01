#!/bin/bash
# One store per head over several cell lines (a head takes one store per genome): the cell lines' rows of one assay
# in the order given, same channel ids as the per-cell stores, one mask over all pairs.
#   joint_store.sh X TRACKS_DIR CELL_LOWER [CELL_LOWER...]      -> TRACKS_DIR/joint-<head>-realigned-t2t-v1-bin128
set -euo pipefail
G=${GENOME:-chm13v2}      # the prepared genome reads are placed on (one work folder X per genome)
X=$1; T=$2; shift 2
for pair in "cage:CAGE" "dnase:DNase-seq" "atac:ATAC-seq" "ctcf:TF ChIP-seq" "h3k4me3:Histone ChIP-seq"; do
  k=${pair%%:*}; a=${pair#*:}
  s=$X/select-joint-$k-v1.tsv
  head -1 $X/select-$1-v1.tsv > $s
  for lc in "$@"; do awk -F'\t' -v a="$a" '$4==a' $X/select-$lc-v1.tsv; done | awk -F'\t' 'BEGIN{OFS="\t"} {$1=n++; print}' >> $s
  out=$T/joint-$k-realigned-t2t-v1-bin128
  uv run --with pyBigWig python scripts/kron_dna/prep.py tracks binned $s $X/bigwig $out --name $G --bin 128 --workers 6 --exact
  uv run --with pyBigWig python scripts/kron_dna/multi_mask.py $out $X/bigwig --workers 6
  printf '{\n "share": "none",\n "cells": "%s"\n}\n' "$*" > $out/share.json
done
