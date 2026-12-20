#!/bin/bash
# (2 Dec, Anton: "why in the benchmark I see old 50k-s") submit the variant panel (asb, har, vexseq, eqtl) by itself for
# (3 Dec) + the C14 runs (new species), labels <run>14
# every run's newly kept checkpoint at each 10k step. State: auto_panel.done (one label per line).
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
R=$KRON_FM_DATA/output/runs/kron-dna; D=$KRON_DNA_BENCH/eval2080/panel
declare -A NAME=([N-T64-C13B]=tiers [N-T64-JEPA-C13B]=jepa [N-OLD64-C13B]=old64 [N-SPECC-C13B]=spectrum [N-KP-C13C]=side [N-T64-C14]=tiers14 [N-T64-JEPA-C14]=jepa14 [N-SPECC-C14]=spectrum14 [N-OLD64-C14]=old6414 [N-KP-C14]=side14 [N-KP-ALL4-C14]=kpall414 [N-KP-ALL4-C13C]=kpall4 [N-KP-C13B]=side [N-KP-ALL4-C13]=kpall4 [N-KP-ALL4-C13B]=kpall4 [N-T64-C13]=tiers [N-T64-JEPA-C13]=jepa [N-OLD64-C13]=old64 [N-SPECC-C13B]=spectrum [N-SPECC-C13]=spectrum)
touch $D/auto_panel.done
while true; do
  for dir in "${!NAME[@]}"; do
    for f in $(ls $R/$dir/checkpoint-step*0000.pt 2>/dev/null); do
      s=$(basename $f .pt); s=${s#checkpoint-step}; [ $((s % 10000)) -eq 0 ] || continue
      L=${NAME[$dir]}-$((s / 1000))k; grep -qx "$L" $D/auto_panel.done && continue
      [ -e $R/$dir/checkpoint-ema-step$s.pt ] || continue     # kept fully (the keeper writes the EMA after the checkpoint)
      for b in asb har vexseq eqtl; do CKPT=$f LABEL=$L $D/submit_one.sh $b >/dev/null; done
      echo "$L" >> $D/auto_panel.done; echo "$(date +%F' '%T) submitted panel for $L ($f)"
    done
  done; sleep 600
done
