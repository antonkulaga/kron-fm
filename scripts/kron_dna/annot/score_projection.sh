#!/bin/bash
# A Liftoff projection (liftoff.sh's NAME under WORK) as label stores of the target genome, scored on the gene
# head's windows against the target's own annotation: plain and polished.
#   score_projection.sh WORK NAME TARGET_GENOME TRUTH_STORE EVAL_DIR TRACKS_DIR
set -euo pipefail
W=$1; name=$2; g=$3; truth=$4; O=$5; T=$6
for v in plain polished; do
  src=$W/$name/$name.liftoff.gff; [ $v = polished ] && src=${src}_polished
  ln -sf "$src" "$W/$name/liftoff-$v.gtf"        # GTF content under a name the feature reader takes as GTF
  out=$T/gene-structure-liftoff-$name-$v
  [ -s "$out/labels.json" ] || uv run python scripts/kron_dna/prep_gene_structure_labels.py "$out" --name "$g" --gtf "$W/$name/liftoff-$v.gtf" --projected
  uv run python scripts/kron_dna/genes_eval.py projected "$O" "liftoff-$name-$v" --truth "$truth" --projection "$out"
done
