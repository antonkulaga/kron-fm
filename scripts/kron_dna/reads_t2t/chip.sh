#!/bin/bash
# ChIP reads and their control -> ChIP over control on CHM13 (the ratio of read-depth-scaled coverage, as ENCODE's
# fold change over control), twice: uniquely placed reads (MAPQ >= 30), and all placed reads (a read with several
# equally good places put at one of them at random). Reads are aligned single-ended (the first mate of a pair).
#   chip.sh CHIP CONTROL X ENV
set -euo pipefail
G=${GENOME:-chm13v2}      # the prepared genome reads are placed on (one work folder X per genome)
chip=$1; ctl=$2; X=$3; ENV=$4
export PATH=$ENV/dna/bin:$PATH
n=${SLURM_CPUS_PER_TASK:-4}
start=$(date +%s)
mkdir -p "$X/bigwig"
for e in $chip $ctl; do
  out=$X/aligned/$e; mkdir -p "$out"
  [ -s "$out/all.bam.bai" ] && continue
  u=$(awk -F'\t' -v d="$X/fastq/$e/files" 'NR>1 && $4!=2 {printf "%s%s/%s.gz", s, d, $2; s=","}' "$X/fastq/$e.select.tsv")
  bowtie2 -p "$n" --very-sensitive -x "$X/index/bowtie2/$G" -U "$u" 2> "$out/bowtie2.log" \
    | samtools sort -@ 4 -m 2G -T "$out/sort" -u - | samtools markdup -@ 4 - "$out/all.bam"
  samtools index -@ 4 "$out/all.bam"
  echo "$e: $(tail -1 "$out/bowtie2.log"); aligned exactly once $(grep 'exactly 1 time' "$out/bowtie2.log" | awk '{print $2}'), more than once $(grep '>1 times' "$out/bowtie2.log" | awk '{print $2}')"
done
for v in u m; do
  q=$([ $v = u ] && echo 30 || echo 0)
  bamCompare -b1 "$X/aligned/$chip/all.bam" -b2 "$X/aligned/$ctl/all.bam" -o "$X/bigwig/${chip}${v}.bigWig.part" -of bigwig -p "$n" \
      --operation ratio --pseudocount 1 --scaleFactorsMethod readCount --binSize 8 --extendReads 200 \
      --minMappingQuality $q --samFlagExclude 1284
  mv "$X/bigwig/${chip}${v}.bigWig.part" "$X/bigwig/${chip}${v}.bigWig"
done
echo "wall seconds $(( $(date +%s) - start )) on $n cores"
