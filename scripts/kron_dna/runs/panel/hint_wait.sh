#!/bin/bash
# (4 Dec) waits for the hint pilot's kept checkpoints (155k, 160k), stable 3 min, then submits genes_hint.sbatch on 3 2080 Ti cards (each takes the freest card of its node; submissions 2 min apart)
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
R=$KRON_FM_DATA/output/runs/kron-dna/N-T64-C14-HINT; cd $KRON_DNA_BENCH/eval2080/panel
for K in 155000 160000; do
  F=$R/checkpoint-step$K.pt
  until [ -e $F ] && [ "$(stat -c %s $F)" = "$(stat -c %s $R/checkpoint.pt)" ]; do sleep 60; done
  s0=$(stat -c %s.%Y $F); sleep 180; until [ "$s0" = "$(stat -c %s.%Y $F)" ]; do s0=$(stat -c %s.%Y $F); sleep 180; done
  i=0; for sps in "sara_msorara2 zviv_rzooviv2" "cjap_wenbrp24 epus_aengput4" "pret_malev2 bmor_asm3026992v2"; do
    j=$(STEP=$K SPS="$sps" sbatch --parsable --export=ALL --job-name=kron-dna-genes-hint \
      --comment "seat=kron-fm/dna-trainer; what=six-species genes, hint pilot $((K/1000))k with and without miniprot hint ($sps); eta=?; next=genic F1, ~45 min; cuda=free card" genes_hint.sbatch); sleep 120   # stagger, so each job sees the card the one before took
    echo "$(date '+%F %T') $K: $sps job $j"; i=$((i+1))
  done
done
