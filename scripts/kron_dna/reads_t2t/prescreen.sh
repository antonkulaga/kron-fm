#!/bin/bash
# Does each run's library belong to this genome? The first reads of every run are aligned alone, before the runs
# are pooled: a pool of three good libraries and one foreign or contaminated one still places most of its reads,
# and only this names the bad run (rhesus liver H3K27ac, Villar 2015: the pool placed 57 %).
#   prescreen.sh X ENV GENOME TAG RUNS.tsv [READS]
# Reads the runs already fetched under X/fastq/TAG_MARK/files and writes X/prescreen-TAG.tsv: run, mark, share placed.
set -euo pipefail
X=$1; ENV=$2; G=$3; tag=$4; runs=$5; reads=${6:-200000}
export PATH=$ENV/dna/bin:$PATH
n=${SLURM_CPUS_PER_TASK:-4}
out=$X/prescreen-$tag.tsv; : > "$out.part"; mkdir -p "$X/prescreen"
while IFS=$'\t' read -r r m url; do
  f=$X/fastq/${tag}_$m/files/$r.fastq.gz
  [ -s "$f" ] || { echo "prescreen: $f is missing" >&2; exit 1; }
  log=$X/prescreen/$tag-$r.log
  # the reader stops after the first reads: its broken pipe is expected, bowtie2's own exit decides
  set +o pipefail
  zcat "$f" 2> /dev/null | awk -v n=$((reads * 4)) 'NR <= n' | bowtie2 -p "$n" -x "$X/index/bowtie2/$G" -U - 2> "$log" > /dev/null
  rc=${PIPESTATUS[2]}
  set -o pipefail
  [ "$rc" = 0 ] || { echo "prescreen: bowtie2 failed on $r" >&2; exit 1; }
  rate=$(grep -o '[0-9.]*% overall alignment rate' "$log" | awk '{sub("%", "", $1); printf "%.4f", $1 / 100}')
  [ -n "$rate" ] || { echo "prescreen: no alignment rate for $r" >&2; exit 1; }
  printf '%s\t%s\t%s\n' "$r" "$m" "$rate" >> "$out.part"
done < "$runs"
mv "$out.part" "$out"
cat "$out"
