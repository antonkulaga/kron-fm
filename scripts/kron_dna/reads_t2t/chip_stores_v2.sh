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
# REF: a store of the same marks aligned by someone else (CHM13: the consortium's chip-t2t-v1-bin128). When given,
# each store must follow its own mark there more than the other one and an unrelated one, or the script stops.
check() {      # check STORE MARK OTHER
  [ -z "${REF:-}" ] || uv run python scripts/kron_dna/reads_t2t/cross_check.py marks $1 $REF $1/cross-check.json --same $2 --other $3 --other H3K9me3
}
# Each channel against the coverage of its own control on chromosome C: a ratio that mirrors its control's noise is
# strongly negative there (version 1: -0.15 to -0.58; version 2: -0.19 to +0.19 over the 12 CHM13 channels). The
# script stops above CONTROL_MOST in absolute value.
own_control() {      # own_control STORE
  local id e v
  for id in $(uv run python -c 'import json,sys; print(*json.load(open(sys.argv[1]))["ids"])' $1/binned.json); do
    e=${id%multi}; v=$([ $id = $e ] && echo u || echo m)
    [ -s $X/cov/$e.control ] || { echo "no control recorded for $e ($X/cov/$e.control, written by chip_v2.sh)" >&2; exit 1; }
    uv run --with pyBigWig python scripts/kron_dna/reads_t2t/cross_check.py control $1 $X/cov/$(cat $X/cov/$e.control)$v.bigWig \
        $1/control-check-$id.json --chrom $C --channel $id --most ${CONTROL_MOST:-0.3}
  done
}
for k in ctcf h3k4me3; do
  mark=$([ $k = ctcf ] && echo CTCF || echo H3K4me3); other=$([ $k = ctcf ] && echo H3K4me3 || echo CTCF)
  for lc in "$@"; do
    out=$T/$lc-$k-realigned-t2t-v2-bin128
    build $X/select-$lc-$k-v1.tsv $out
    printf '{\n "share": "none"\n}\n' > $out/share.json
    own_control $out
    check $out $mark $other
  done
  out=$T/joint-$k-realigned-t2t-v2-bin128
  build $X/select-joint-$k-v1.tsv $out
  printf '{\n "share": "none",\n "cells": "%s"\n}\n' "$*" > $out/share.json
done
