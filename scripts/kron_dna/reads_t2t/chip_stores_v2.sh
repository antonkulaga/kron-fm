#!/bin/bash
# The ChIP stores again from chip_v2.sh's ratios, as version 2 beside version 1: per cell line and per head (CTCF,
# H3K4me3), then the joint store per head; same selections and channel ids, a source check and a mask each.
#   chip_stores_v2.sh X TRACKS_DIR CELL_LOWER [CELL_LOWER...]
set -euo pipefail
G=${GENOME:-chm13v2}
X=$1; T=$2; shift 2
# stops when the aligned FASTA and the prepared genome differ in chromosome names; C: the chromosome the source check reads
C=$(uv run python scripts/kron_dna/reads_t2t/genome_names.py "$(ls $X/fasta/*.fai | head -1)" --name $G)
build() {      # build SELECT OUT
  uv run --with pyBigWig python scripts/kron_dna/prep.py tracks binned $1 $X/bigwig-v2 $2 --name $G --bin 128 --workers 6 --exact
  uv run --with pyBigWig python scripts/kron_dna/check_stranded_store.py source $2 $X/bigwig-v2 $2/source-check.json --below 2 --name $G --chrom $C
  uv run --with pyBigWig python scripts/kron_dna/multi_mask.py $2 $X/bigwig-v2 --workers 6
}
for k in ctcf h3k4me3; do
  for lc in "$@"; do
    out=$T/$lc-$k-realigned-t2t-v2-bin128
    build $X/select-$lc-$k-v1.tsv $out
    printf '{\n "share": "none"\n}\n' > $out/share.json
  done
  out=$T/joint-$k-realigned-t2t-v2-bin128
  build $X/select-joint-$k-v1.tsv $out
  printf '{\n "share": "none",\n "cells": "%s"\n}\n' "$*" > $out/share.json
done
