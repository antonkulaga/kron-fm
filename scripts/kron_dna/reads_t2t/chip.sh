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
# A .bai index cannot hold positions from 2^29 on (marsupial and salamander chromosomes are longer): then .csi
fai=$X/fasta/$G.fa.fai; [ "$G" = chm13v2 ] && fai=$X/fasta/chm13v2.0.fa.fai
long=$(awk '$2 >= 536870912 {n++} END {print n + 0}' "$fai")
ix=bai; iflag=""; [ "$long" -gt 0 ] && { ix=csi; iflag="-c"; }
for e in $chip $ctl; do
  out=$X/aligned/$e; mkdir -p "$out"
  u=$(awk -F'\t' -v d="$X/fastq/$e/files" 'NR>1 && $4!=2 {printf "%s%s/%s.gz", s, d, $2; s=","}' "$X/fastq/$e.select.tsv")
  # What an alignment was made from: its read files by name and size. An alignment counts as done only with this
  # record beside it (written last), so a run that died partway, or reads added or replaced since, is aligned again
  # (review of 3 Dec: a BAM closed by sort and markdup after bowtie2 died looked whole to a retry).
  sig=$(for f in ${u//,/ }; do stat -c '%n %s' "$f"; done | md5sum | cut -d' ' -f1)
  if [ -s "$out/all.bam" ] && ! [ -e "$out/all.bam.done" ] && [ -s "$out/all.bam.$ix" ] \
     && tail -1 "$out/bowtie2.log" 2> /dev/null | grep -q "overall alignment rate"; then
    echo "$sig" > "$out/all.bam.done"            # made before the record existed: bowtie2's last line says it ended
  fi
  if [ -s "$out/all.bam" ] && [ "$(cat "$out/all.bam.done" 2> /dev/null)" = "$sig" ]; then
    [ -s "$out/all.bam.$ix" ] || samtools index $iflag -@ 4 "$out/all.bam"
    continue
  fi
  rm -f "$out/all.bam.done" "$out/all.bam.bai" "$out/all.bam.csi"
  bowtie2 -p "$n" --very-sensitive -x "$X/index/bowtie2/$G" -U "$u" 2> "$out/bowtie2.log" \
    | samtools sort -@ 4 -m 2G -T "$out/sort" -u - | samtools markdup -@ 4 - "$out/all.bam.part"
  tail -1 "$out/bowtie2.log" | grep -q "overall alignment rate" || { echo "$e: bowtie2 did not finish" >&2; exit 1; }
  mv "$out/all.bam.part" "$out/all.bam"
  samtools index $iflag -@ 4 "$out/all.bam"
  echo "$sig" > "$out/all.bam.done"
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
