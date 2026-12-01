#!/bin/bash
# CAGE reads -> 5' end counts per base and strand on CHM13 (FANTOM's CTSS table layout), twice: from uniquely
# placed reads (STAR MAPQ 255), and from all reads with a read of several equally good places put at one at random.
#   cage.sh NAME X ENV FASTQ_GZ [FASTQ_GZ...]
set -euo pipefail
name=$1; X=$2; ENV=$3; shift 3
export PATH=$ENV/rna/bin:$PATH
n=${SLURM_CPUS_PER_TASK:-4}
out=$X/aligned/$name; mkdir -p "$out"
start=$(date +%s)
reads=$(IFS=,; echo "$*")
STAR --runThreadN "$n" --genomeDir "$X/index/star" --readFilesIn "$reads" --readFilesCommand zcat \
     --outFilterMultimapNmax 50 --outSAMmultNmax 1 --outMultimapperOrder Random --runRNGseed 7 \
     --outSAMtype BAM Unsorted --outSAMattributes NH --outFileNamePrefix "$out/"
ctss() {   # $1: samtools filter options; $2: output
  samtools view $1 "$out/Aligned.out.bam" | awk 'BEGIN{OFS="\t"}
    { pos=$4-1; if (and($2,16)) { len=0; c=$6; while (match(c,/^[0-9]+[MIDNSHP=X]/)) { k=substr(c,1,RLENGTH-1); o=substr(c,RLENGTH,1); if (o ~ /[MDN=X]/) len+=k; c=substr(c,RLENGTH+1) } print $3, pos+len-1, "-" } else print $3, pos, "+" }' \
  | sort -S 4G -k1,1 -k2,2n -k3,3 | uniq -c | awk 'BEGIN{OFS="\t"}{print $2,$3,$3+1,".",$1,$4}' | gzip > "$2.part" && mv "$2.part" "$2"
}
mkdir -p "$X/ctss"
ctss "-F 0x904 -q 255" "$X/ctss/${name}u.ctss.bed.gz"
ctss "-F 0x904" "$X/ctss/${name}m.ctss.bed.gz"
grep -E "Number of input reads|Uniquely mapped reads %|% of reads mapped to multiple loci|% of reads mapped to too many loci|% of reads unmapped: too short" "$out/Log.final.out"
echo "wall seconds $(( $(date +%s) - start )) on $n cores"
