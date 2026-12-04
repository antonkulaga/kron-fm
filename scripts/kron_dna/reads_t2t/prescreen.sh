#!/bin/bash
# Does each run's library belong to this genome? Every EVERY-th read of every run is aligned alone, before the runs
# are pooled: a pool of three good libraries and one foreign or contaminated one still places most of its reads,
# and only this names the bad run. The reads are taken through the whole file, not from its start: a run file
# merged from several lanes can begin with good reads and go on with others (rhesus liver H3K27ac, Villar 2015:
# the first 200,000 reads of every run placed at 99 %, the pool at 57 %).
#   prescreen.sh X ENV GENOME TAG RUNS.tsv [EVERY [OUT.tsv]]
# Reads the runs already fetched under X/fastq/TAG_MARK/files and writes X/prescreen-TAG.tsv: run, mark, share placed,
# share of uniquely placed reads with 3 or more mismatches;
# and X/prescreen/TAG-RUN.pos.gz, the positions and mismatch counts of the sampled reads placed uniquely.
set -euo pipefail
X=$1; ENV=$2; G=$3; tag=$4; runs=$5; every=${6:-200}
export PATH=$ENV/dna/bin:$PATH
n=${SLURM_CPUS_PER_TASK:-4}
out=${7:-$X/prescreen-$tag.tsv}; : > "$out.part"; mkdir -p "$X/prescreen"      # 7th argument: another table to write
while IFS=$'\t' read -r r m url; do
  f=$X/fastq/${tag}_$m/files/$r.fastq.gz
  [ -s "$f" ] || { echo "prescreen: $f is missing" >&2; exit 1; }
  log=$X/prescreen/$tag-$r.log
  # the placed reads' positions are kept (chromosome, position; uniquely placed only): track_screen.py run-starts
  # reads from them how much of each single library falls at gene starts, replicate by replicate
  zcat "$f" | awk -v s="$every" 'int((NR - 1) / 4) % s == 0' | bowtie2 -p "$n" -x "$X/index/bowtie2/$G" -U - 2> "$log" \
    | samtools view -q 30 -F 4 - \
    | awk -F'\t' '{nm = "NA"; for (i = 12; i <= NF; i++) if ($i ~ /^NM:i:/) nm = substr($i, 6); print $3 "\t" $4 "\t" nm}' \
    | gzip > "$X/prescreen/$tag-$r.pos.gz"
  rate=$(grep -o '[0-9.]*% overall alignment rate' "$log" | awk '{sub("%", "", $1); printf "%.4f", $1 / 100}')
  [ -n "$rate" ] || { echo "prescreen: no alignment rate for $r" >&2; exit 1; }
  # of the reads placed uniquely, the share with 3 or more mismatches: reads of another species that land on
  # conserved sequence carry many; a library of the species itself, few (under 1 % in clean runs)
  far=$(zcat "$X/prescreen/$tag-$r.pos.gz" | awk -F'\t' '$3 != "NA" {n++; if ($3 >= 3) k++} END {printf "%.4f", n ? k / n : 1}')
  printf '%s\t%s\t%s\t%s\n' "$r" "$m" "$rate" "$far" >> "$out.part"
done < "$runs"
mv "$out.part" "$out"
cat "$out"
