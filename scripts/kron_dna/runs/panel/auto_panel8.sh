#!/bin/bash
# (2 Dec, Anton: "why in the benchmark I see old 50k-s") submit the variant panel (asb, har, vexseq, eqtl) by itself for
# (3 Dec) + the C14 runs (new species), labels <run>14
# (5 Dec, Anton 647382930) + genes on all nine species with each panel; + the frame run (frame14)
# (6 Dec) + the relaunched from-scratch pair at 128 per head (scratch128, scratch128f)
# every run's newly kept checkpoint at each 10k step. State: auto_panel.done (one label per line).
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
R=$KRON_FM_DATA/output/runs/kron-dna; D=$KRON_DNA_BENCH/eval2080/panel
declare -A NAME=([N-T64-C13B]=tiers [N-T64-JEPA-C13B]=jepa [N-OLD64-C13B]=old64 [N-SPECC-C13B]=spectrum [N-KP-C13C]=side [N-T64-C14]=tiers14 [N-T64-FRAME-C14]=frame14 [N-T64-FRAMEP-C14]=framep14 [N-SCRATCH96-C14]=scratch96 [N-SCRATCH96-32F-C14]=scratch32f [N-SCRATCH128A-C14]=scratch128 [N-SCRATCH128A-32F-C14]=scratch128f [N-SCRATCH128A-S2-C14]=scratch128 [N-SCRATCH128A-32F-S2-C14]=scratch128f [N-SCRATCH32F-H50-C15]=scratch32h50 [N-SCRATCH8-524-C15]=scratch8bp [N-SCRATCH32F-H50-S2-C15]=scratch32h50 [N-SCRATCH32F-H50-S3-C15]=scratch32h50 [N-SCRATCH8-524-S2-C15]=scratch8bp [N-SCRATCH32FULL-C15]=scratch32full [N-SCRATCH64FULL-C15]=scratch64full [N-T64-JEPA-C14]=jepa14 [N-SPECC-C14]=spectrum14 [N-OLD64-C14]=old6414 [N-KP-C14]=side14 [N-KP-ALL4-C14]=kpall414 [N-KP-ALL4-C13C]=kpall4 [N-KP-C13B]=side [N-KP-ALL4-C13]=kpall4 [N-KP-ALL4-C13B]=kpall4 [N-T64-C13]=tiers [N-T64-JEPA-C13]=jepa [N-OLD64-C13]=old64 [N-SPECC-C13B]=spectrum [N-SPECC-C13]=spectrum)
touch $D/auto_panel.done
while true; do
  for dir in "${!NAME[@]}"; do
    for f in $(ls $R/$dir/checkpoint-step*0000.pt 2>/dev/null); do
      s=$(basename $f .pt); s=${s#checkpoint-step}; [ $((s % 10000)) -eq 0 ] || continue
      L=${NAME[$dir]}-$((s / 1000))k; grep -qx "$L" $D/auto_panel.done && continue
      # kept fully: the keeper writes the EMA after the checkpoint; (6 Dec) the frame launchers' keeper writes no EMA copy,
      # so there a checkpoint unchanged for 10 min counts as kept
      if [ ! -e $R/$dir/checkpoint-ema-step$s.pt ]; then [[ $dir == *FRAME* || $dir == *SCRATCH* ]] && [ $(( $(date +%s) - $(stat -c %Y $f) )) -gt 600 ] || continue; fi
      for b in asb har vexseq eqtl mfass; do CKPT=$f LABEL=$L $D/submit_one.sh $b >/dev/null; done
      RUN=$R/$dir LAB=$L STEP=$s SPS="dleu_asm228892v3 fnau_bfalnau1 rtyp_asm164234v2 sara_msorara2 zviv_rzooviv2 cjap_wenbrp24 epus_aengput4 pret_malev2 bmor_asm3026992v2" \
        sbatch --parsable --export=ALL --job-name=kron-dna-genes-$L --comment "seat=kron-fm/dna-trainer; what=genes on 3+6 species for $L; eta=$(date -d "+45 min" +%FT%T%:z); next=-; cuda=auto" $( [[ $dir == *FRAME* || $dir == *SCRATCH* ]] && echo $D/genes_hmm.sbatch || echo $D/genes_latest.sbatch ) >/dev/null   # (5 Dec, builder 647412068) frame runs: the frame-aware decoder
      echo "$L" >> $D/auto_panel.done; echo "$(date +%F' '%T) submitted panel for $L ($f)"
    done
  done; sleep 600
done
