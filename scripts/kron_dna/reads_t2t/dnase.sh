#!/bin/bash
# Paired DNase or ATAC reads -> cut-site coverage per base on CHM13, twice: from uniquely placed pairs (MAPQ >= 30)
# and from all placed pairs (bowtie2 puts a pair with several equally good places at one of them at random).
#   [TRIM=1|2] dnase.sh NAME X ENV SELECT.tsv     (SELECT: experiment, file, url, paired_end, paired_with, replicate)
set -euo pipefail
G=${GENOME:-chm13v2}      # the prepared genome reads are placed on (one work folder X per genome)
name=$1; X=$2; ENV=$3; sel=$4
export PATH=$ENV/dna/bin:$PATH
n=${SLURM_CPUS_PER_TASK:-4}
fq=$X/fastq/$name/files; out=$X/aligned/$name; mkdir -p "$out" "$X/bigwig"
start=$(date +%s)
single=$(awk -F'\t' 'NR>1 && $4==""' "$sel" | wc -l)
[ "$single" = 0 ] || { echo "$name: $single single-ended files in $sel; this script places pairs only and would leave them out" >&2; exit 2; }
r1=$(awk -F'\t' -v d="$fq" 'NR>1 && $4==1 {printf "%s%s/%s.gz", s, d, $2; s=","}' "$sel")
r2=$(awk -F'\t' -v d="$fq" 'NR>1 && $4==1 {printf "%s%s/%s.gz", s, d, $5; s=","}' "$sel")
# --dovetail: after trimming, the mates of a fragment shorter than the reads can overhang each other by a base, and
# bowtie2 otherwise refuses the pair (400k trimmed pairs: K562 86.8 % -> 92.5 % placed, GM12878 and HepG2 unchanged).
# The version 2 stores of 1 Dec were aligned without it.
# TRIM=1: adapters off each pair first (fastp finds them from the pair's overlap; enough for ATAC). TRIM=2: fastp
# also detects each mate's adapter from the reads (needed for DNase: fragments shorter than the reads run into the
# adapter and the pair then fails end-to-end alignment; on 400k pairs TRIM=2 placed 99 / 81 / 87 % of the kept
# pairs of HepG2 / GM12878 / K562 against 37 / 58 / 66 % untrimmed and 98 / 66 / 75 % with TRIM=1). Names get t or a.
if [ "${TRIM:-0}" != 0 ]; then
  tag=$([ "$TRIM" = 2 ] && echo a || echo t); extra=$([ "$TRIM" = 2 ] && echo --detect_adapter_for_pe || true)
  tr=$X/fastq/$name/trimmed$([ "$TRIM" = 2 ] && echo -a || true); mkdir -p "$tr"; t1=""; t2=""
  IFS=, read -ra A <<< "$r1"; IFS=, read -ra B <<< "$r2"
  for i in "${!A[@]}"; do
    b=$(basename "${A[$i]}" .gz)
    fastp -w "$n" $extra -i "${A[$i]}" -I "${B[$i]}" -o "$tr/$b.1.fq.gz" -O "$tr/$b.2.fq.gz" -l 20 -j "$tr/$b.json" -h "$tr/$b.html" 2> "$tr/$b.log"
    t1="$t1${t1:+,}$tr/$b.1.fq.gz"; t2="$t2${t2:+,}$tr/$b.2.fq.gz"
  done
  r1=$t1; r2=$t2; out=$X/aligned/${name}$tag; mkdir -p "$out"; name=${name}$tag
  echo "trimmed in $(( $(date +%s) - start )) s"
fi
bowtie2 -p "$n" --very-sensitive -X 2000 --no-mixed --no-discordant --dovetail -x "$X/index/bowtie2/$G" -1 "$r1" -2 "$r2" 2> "$out/bowtie2.log" \
  | samtools fixmate -m -u - - | samtools sort -@ 4 -m 2G -T "$out/sort" -u - | samtools markdup -@ 4 - "$out/all.bam"
samtools index -@ 4 "$out/all.bam"
echo "aligned and marked in $(( $(date +%s) - start )) s"
tail -6 "$out/bowtie2.log"
samtools flagstat -@ 4 "$out/all.bam" | grep -E "primary$|duplicates|properly paired"
for v in u m; do
  q=$([ $v = u ] && echo 30 || echo 0)
  bamCoverage -b "$out/all.bam" -o "$X/bigwig/${name}${v}.bigWig.part" -of bigwig -p "$n" --binSize 1 --Offset 1 \
      --normalizeUsing None --minMappingQuality $q --samFlagExclude 1284
  mv "$X/bigwig/${name}${v}.bigWig.part" "$X/bigwig/${name}${v}.bigWig"       # a killed job leaves no half file under the final name
done
echo "wall seconds $(( $(date +%s) - start )) on $n cores"
