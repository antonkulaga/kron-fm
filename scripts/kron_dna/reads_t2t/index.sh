#!/bin/bash
# bowtie2 or STAR index of CHM13 v2.0 (the analysis set the prepared genome chm13v2 was made from)
set -euo pipefail
kind=$1; X=$2; ENV=$3; FA_GZ=$4
n=${SLURM_CPUS_PER_TASK:-4}
fa=$X/fasta/chm13v2.0.fa
[ -s "$fa" ] || { zcat "$FA_GZ" > "$fa.part.$kind" && mv -n "$fa.part.$kind" "$fa"; }
if [ "$kind" = bowtie2 ]; then
  export PATH=$ENV/dna/bin:$PATH
  bowtie2-build --threads "$n" "$fa" "$X/index/bowtie2/chm13v2"
  samtools faidx "$fa"
else
  export PATH=$ENV/rna/bin:$PATH
  STAR --runMode genomeGenerate --runThreadN "$n" --genomeDir "$X/index/star" --genomeFastaFiles "$fa" --outFileNamePrefix "$X/index/star/log."
fi
echo "done $kind"
