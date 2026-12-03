#!/bin/bash
# ChIP over a smoothed control (chip_ratio.py) from the alignments chip.sh left, twice (unique, multi):
# coverage of both at 8 bases -> X/cov, the ratio -> X/bigwig-v2 under chip.sh's file names.
#   chip_v2.sh CHIP CONTROL X ENV
set -euo pipefail
chip=$1; ctl=$2; X=$3; ENV=$4
export PATH=$ENV/dna/bin:$PATH
n=${SLURM_CPUS_PER_TASK:-4}
start=$(date +%s)
mkdir -p "$X/cov" "$X/bigwig-v2"
echo "$ctl" > "$X/cov/$chip.control"        # chip_stores_v2.sh checks each channel against this control's coverage
for v in u m; do
  q=$([ $v = u ] && echo 30 || echo 0)
  for e in $chip $ctl; do
    [ -s "$X/cov/$e$v.bigWig" ] && [ "$X/cov/$e$v.bigWig" -nt "$X/aligned/$e/all.bam" ] && continue
    bamCoverage -b "$X/aligned/$e/all.bam" -o "$X/cov/$e$v.bigWig.part" -of bigwig -p "$n" --binSize 8 --extendReads 200 \
        --normalizeUsing None --minMappingQuality $q --samFlagExclude 1284
    mv "$X/cov/$e$v.bigWig.part" "$X/cov/$e$v.bigWig"
  done
  uv run --with pyBigWig python scripts/kron_dna/reads_t2t/chip_ratio.py "$X/cov/$chip$v.bigWig" "$X/cov/$ctl$v.bigWig" "$X/bigwig-v2/$chip$v.bigWig"
done
echo "$chip over $ctl: wall seconds $(( $(date +%s) - start )) on $n cores"
