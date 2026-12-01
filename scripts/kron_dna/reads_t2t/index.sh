#!/bin/bash
# bowtie2 or STAR index of a genome's FASTA (GENOME, default chm13v2: CHM13 v2.0, the analysis set the prepared
# genome chm13v2 was made from)
set -euo pipefail
G=${GENOME:-chm13v2}      # the prepared genome reads are placed on (one work folder X per genome)
kind=$1; X=$2; ENV=$3; FA_GZ=$4
n=${SLURM_CPUS_PER_TASK:-4}
fa=$X/fasta/$G.fa; [ "$G" = chm13v2 ] && fa=$X/fasta/chm13v2.0.fa
mkdir -p "$X/fasta" "$X/index/bowtie2" "$X/index/star"
if ! [ -s "$fa" ]; then zcat "$FA_GZ" > "$fa.part.$kind"; mv -n "$fa.part.$kind" "$fa"; fi
if [ "$kind" = bowtie2 ]; then
  export PATH=$ENV/dna/bin:$PATH
  bowtie2-build --threads "$n" "$fa" "$X/index/bowtie2/$G"
  samtools faidx "$fa"
else
  export PATH=$ENV/rna/bin:$PATH
  # STAR's manual: the suffix array's index length is min(14, log2(genome length) / 2 - 1) (14 is right for human;
  # a yeast-sized genome needs about 10), and many small contigs need fewer bits per bin
  read -r sa bits < <(awk '!/^>/ {l+=length($0)} /^>/ {c++} END {s=int(log(l)/log(2)/2-1); if (s>14) s=14; b=int(log(l/c)/log(2)); if (b>18) b=18; if (b<8) b=8; print s, b}' "$fa")
  STAR --runMode genomeGenerate --runThreadN "$n" --genomeDir "$X/index/star" --genomeFastaFiles "$fa" --outFileNamePrefix "$X/index/star/log." \
       --genomeSAindexNbases "$sa" --genomeChrBinNbits "$bits"
fi
echo "done $kind"
