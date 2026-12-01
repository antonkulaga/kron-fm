#!/bin/bash
# One store per head from a cell line's selection: CAGE, DNase, ATAC, CTCF, H3K4me3; same channel ids; a mask each.
#   split_store.sh X CELL_LOWER TRACKS_DIR
set -euo pipefail
G=${GENOME:-chm13v2}      # the prepared genome reads are placed on (one work folder X per genome)
X=$1; lc=$2; T=$3
sel=$X/select-$lc-v1.tsv
for pair in "cage:CAGE" "dnase:DNase-seq" "atac:ATAC-seq" "ctcf:TF ChIP-seq" "h3k4me3:Histone ChIP-seq"; do
  k=${pair%%:*}; a=${pair#*:}
  s=$X/select-$lc-$k-v1.tsv
  ( head -1 $sel; awk -F'\t' -v a="$a" 'BEGIN{OFS="\t"} $4==a {$1=n++; print}' $sel ) > $s
  out=$T/$lc-$k-realigned-t2t-v1-bin128
  uv run --with pyBigWig python scripts/kron_dna/prep.py tracks binned $s $X/bigwig $out --name $G --bin 128 --workers 4 --exact
  uv run --with pyBigWig python scripts/kron_dna/multi_mask.py $out $X/bigwig --workers 4
  # another kind of value than the hg38 tracks of the same name: every channel is its own output of the head
  printf '{\n "share": "none"\n}\n' > $out/share.json
done
