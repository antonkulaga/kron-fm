#!/bin/bash
# One cell line on CHM13: fetch reads, align (unique and multi versions), bin into one store, check, mask.
#   cell.sh X ENV CELL DNASE ATAC CAGE CTCF CTCF_CONTROL H3K4ME3 H3K4ME3_CONTROL OUT
set -euo pipefail
G=${GENOME:-chm13v2}      # the prepared genome reads are placed on (one work folder X per genome)
X=$1; ENV=$2; cell=$3; dnase=$4; atac=$5; cage=$6; ctcf=$7; ctcfc=$8; k4=$9; k4c=${10}; OUT=${11}
# stops when the aligned FASTA and the prepared genome differ in chromosome names; C: the chromosome the source check reads
C=$(uv run python scripts/kron_dna/reads_t2t/genome_names.py "$(ls $X/fasta/*.fai | head -1)" --name $G)
lc=$(echo "$cell" | tr A-Z a-z)
while read -r e; do uv run python scripts/kron_dna/encode_fetch.py $X/fastq/$e.select.tsv $X/fastq/$e < /dev/null | tail -1; done < $X/fastq/$cell-list.txt
if awk -F'\t' 'NR>1 && $4!=""' $X/fastq/$cage.select.tsv | grep -q .; then
  echo "$cage has paired reads: cage.sh counts every read's 5' end, so the second mates would count as 5' ends" >&2; exit 2
fi
[ -s $X/ctss/${cage}m.ctss.bed.gz ] || bash $X/code/cage.sh $cage $X $ENV $(awk -F'\t' -v d="$X/fastq/$cage/files" 'NR>1 {printf "%s/%s.gz ", d, $2}' $X/fastq/$cage.select.tsv)
bash $X/code/chip.sh $ctcf $ctcfc $X $ENV
bash $X/code/chip.sh $k4 $k4c $X $ENV
[ -s $X/bigwig/${dnase}m.bigWig ] || bash $X/code/dnase.sh $dnase $X $ENV $X/fastq/$dnase.select.tsv
[ -s $X/bigwig/${atac}tm.bigWig ] || TRIM=1 bash $X/code/dnase.sh $atac $X $ENV $X/fastq/$atac.select.tsv
sel=$X/select-$lc-v1.tsv
( head -1 $sel; awk -F'\t' '$4=="CAGE"' $sel ) > $X/select-$lc-cage.tsv
uv run --with pyBigWig python scripts/kron_dna/prep_fantom_ctss.py convert $X/select-$lc-cage.tsv $X/ctss $X/bigwig --name $G
uv run --with pyBigWig python scripts/kron_dna/prep.py tracks binned $sel $X/bigwig $OUT --name $G --bin 128 --workers 12 --exact
uv run --with pyBigWig python scripts/kron_dna/check_stranded_store.py source $OUT $X/bigwig $X/source-check-$lc-v1.json --below 2 --name $G --chrom $C
uv run --with pyBigWig python scripts/kron_dna/multi_mask.py $OUT $X/bigwig --workers 12
