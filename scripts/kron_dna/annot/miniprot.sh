#!/bin/bash
# A relative's proteins aligned to a target genome with miniprot: the annotation baseline for species too far apart
# for a DNA projection (Liftoff placed 1.6 % of human genes on whale shark). No model.
#   miniprot.sh ENV WORK NAME PROTEINS_FA_GZ TARGET_FASTA_GZ
# ENV: the pixi environments (prot holds miniprot). PROTEINS_FA_GZ: GENCODE's pc_translations, or any protein FASTA;
# the longest protein per gene is used (GENCODE headers: the third |-field is the gene; other FASTAs: every protein).
# Writes WORK/NAME/NAME.miniprot.gff and NAME.miniprot.gtf (miniprot_to_gtf.py: best place per protein only).
set -euo pipefail
ENV=$1; W=$2; name=$3; prot=$4; tfa=$5
HERE=$(cd "$(dirname "$0")" && pwd)
export PATH=$ENV/prot/bin:$PATH
n=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$W/$name"; cd "$W/$name"
start=$(date +%s)
if ! [ -s proteins.fa ]; then
  zcat "$prot" | awk 'BEGIN {RS=">"; ORS=""} NR > 1 {h = substr($0, 1, index($0, "\n") - 1); s = substr($0, index($0, "\n") + 1); gsub("\n", "", s)
      split(h, f, "|"); g = (f[3] != "") ? f[3] : h; if (length(s) > len[g]) {len[g] = length(s); hd[g] = f[1]; sq[g] = s}}
      END {for (g in len) print ">" hd[g] "\n" sq[g] "\n"}' > proteins.fa.part
  mv proteins.fa.part proteins.fa
fi
echo "proteins: $(grep -c '>' proteins.fa)"
if ! [ -s target.mpi ]; then miniprot -t "$n" -d target.mpi.part <(zcat "$tfa"); mv target.mpi.part target.mpi; fi
if ! [ -s "$name.miniprot.gff" ]; then
  miniprot -t "$n" --gff target.mpi proteins.fa > "$name.miniprot.gff.part"
  mv "$name.miniprot.gff.part" "$name.miniprot.gff"
fi
(cd "$REPO" && uv run python "$HERE/miniprot_to_gtf.py" "$W/$name/$name.miniprot.gff" "$W/$name/$name.miniprot.gtf")
awk -F'\t' '!/^#/ {c[$3]++} END {for (k in c) print k, c[k]}' "$name.miniprot.gff" | sort
echo "wall seconds $(( $(date +%s) - start )) on $n cores"
