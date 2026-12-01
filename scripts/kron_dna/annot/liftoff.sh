#!/bin/bash
# A relative's gene annotation projected onto a target genome with Liftoff: the baseline a model that annotates a
# new species has to beat (no model: the source's genes are aligned to the target and their exons carried over).
#   liftoff.sh ENV WORK NAME SOURCE_FASTA_GZ SOURCE_GTF_GZ TARGET_FASTA_GZ
# ENV: the pixi environments (annot holds liftoff and minimap2). Writes WORK/NAME.liftoff.gff (and, with polishing,
# WORK/NAME.liftoff.gff_polished: exons realigned so start and stop codons and reading frames hold where they can).
set -euo pipefail
ENV=$1; W=$2; name=$3; sfa=$4; sgtf=$5; tfa=$6
export PATH=$ENV/annot/bin:$PATH
n=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$W/$name"; cd "$W/$name"
start=$(date +%s)
unz() { if ! [ -s "$2" ]; then zcat "$1" > "$2.part"; mv "$2.part" "$2"; fi; }      # liftoff reads plain files
unz "$sfa" source.fa; unz "$tfa" target.fa
if ! [ -s source.gtf ]; then zcat "$sgtf" > source.gtf.part; mv source.gtf.part source.gtf; fi
liftoff -g source.gtf -o "$name.liftoff.gff.part" -u "$name.unmapped.txt" -dir work -p "$n" -polish target.fa source.fa
mv "$name.liftoff.gff.part" "$name.liftoff.gff"
[ -s "$name.liftoff.gff.part_polished" ] && mv "$name.liftoff.gff.part_polished" "$name.liftoff.gff_polished"
echo "genes not placed: $(wc -l < "$name.unmapped.txt")"
head -4 "$name.liftoff.gff" | cut -c1-200
awk -F'\t' '!/^#/ {c[$3]++} END {for (k in c) print k, c[k]}' "$name.liftoff.gff" | sort
echo "wall seconds $(( $(date +%s) - start )) on $n cores"
