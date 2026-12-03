#!/bin/bash
# ChIP-seq of one tissue of one species from the public read archive -> a version 2 store on the species' prepared
# genome: the same steps as the human cell lines (chip.sh, chip_v2.sh, the stores' checks), for any genome.
#   species_chip.sh X ENV GENOME FASTA_GZ RUNS.tsv TRACKS_DIR STORE_NAME BIOSAMPLE
# X: the genome's own work folder. RUNS.tsv: tab-separated, no header: run id, mark (e.g. H3K27ac, H3K4me3, or
# "input" for the control), fastq URL (single-ended). Runs of one mark are pooled (replicates), every mark is
# divided by the pooled input. Writes TRACKS_DIR/STORE_NAME (channels MARK and MARKmulti) with a source check, a
# multi-read mask and each channel's correlation with its own control (stops above CONTROL_MOST, default 0.3).
# SPLIT: the genome's per-base split (default TRACKS_DIR/split-orthologs-v1/split.u8).
set -euo pipefail
X=$1; ENV=$2; G=$3; FA=$4; runs=$5; T=$6; store=$7; bio=$8
export GENOME=$G
HERE=$X/code; [ -d "$HERE" ] || HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$X/fastq" "$X/aligned" "$X/logs"
[ -s "$X/index/bowtie2/$G.1.bt2" ] || [ -s "$X/index/bowtie2/$G.1.bt2l" ] || bash "$HERE/index.sh" bowtie2 "$X" "$ENV" "$FA"
C=$(uv run python scripts/kron_dna/reads_t2t/genome_names.py "$X/fasta/$G.fa.fai" --name "$G")
tag=$(echo "$store" | tr -c 'A-Za-z0-9\n' '_')
marks=$(awk -F'\t' '$2 != "input" {print $2}' "$runs" | sort -u)
[ -n "$marks" ] && grep -q $'\tinput\t' "$runs" || { echo "RUNS needs at least one mark and one input run" >&2; exit 1; }
for m in $marks input; do                      # an experiment per mark: its runs fetched, its read list written
  e=${tag}_$m; mkdir -p "$X/fastq/$e/files"
  printf 'experiment\tfile\turl\tpaired_end\tpaired_with\treplicate\trun_type\n' > "$X/fastq/$e.select.tsv"
  awk -F'\t' -v m="$m" '$2 == m {print $1 "\t" $3}' "$runs" | while IFS=$'\t' read -r r url; do
    f=$X/fastq/$e/files/$r.fastq.gz
    if ! [ -s "$f" ]; then curl -sS -f -L --retry 30 --retry-delay 60 --retry-all-errors -C - -o "$f.part" "${url/ftp:\/\//https://}"; gzip -t "$f.part"; mv "$f.part" "$f"; fi
    printf '%s\t%s.fastq\t%s\t\t\t1\tsingle-ended\n' "$e" "$r" "$url" >> "$X/fastq/$e.select.tsv"
  done
done
sel=$X/select-$tag.tsv
printf 'i\texperiment\tfile\tassay\tbiosample\ttarget\toutput_type\tchannel\n' > "$sel"
i=0
for m in $marks; do
  e=${tag}_$m
  bash "$HERE/chip.sh" "$e" "${tag}_input" "$X" "$ENV"
  bash "$HERE/chip_v2.sh" "$e" "${tag}_input" "$X" "$ENV"
  printf '%s\t%su\t%su\tHistone ChIP-seq\t%s\t%s\tChIP over control, uniquely placed reads\t%s\n' $i "$e" "$e" "$bio" "$m" "$m" >> "$sel"; i=$((i + 1))
  printf '%s\t%sm\t%sm\tHistone ChIP-seq\t%s\t%s\tChIP over control, with multiply placed reads\t%smulti\n' $i "$e" "$e" "$bio" "$m" "$m" >> "$sel"; i=$((i + 1))
done
out=$T/$store
# the genome's own per-base split (1 = training): the tracks' scale and non-zero mean are calibrated there only
split=${SPLIT:-$T/split-orthologs-v1/split.u8}
[ -s "$split" ] || { echo "no split at $split: give SPLIT=" >&2; exit 1; }
uv run --with pyBigWig python scripts/kron_dna/prep.py tracks binned "$sel" "$X/bigwig-v2" "$out" --name "$G" --bin 128 --workers 6 --exact --split "$split"
uv run --with pyBigWig python scripts/kron_dna/check_stranded_store.py source "$out" "$X/bigwig-v2" "$out/source-check.json" --below 2 --name "$G" --chrom "$C"
uv run --with pyBigWig python scripts/kron_dna/multi_mask.py "$out" "$X/bigwig-v2" --workers 6
printf '{\n "share": "key"\n}\n' > "$out/share.json"
for m in $marks; do for v in u m; do
  id=$m$([ $v = m ] && echo multi || true)
  uv run --with pyBigWig python scripts/kron_dna/reads_t2t/cross_check.py control "$out" "$X/cov/${tag}_input$v.bigWig" \
      "$out/control-check-$id.json" --chrom "$C" --channel "$id" --most "${CONTROL_MOST:-0.3}"
done; done
uv run python scripts/kron_dna/reads_t2t/cross_check.py pair "$out" "$out" "$out/self.json" > /dev/null   # readable end to end
# the biological check where no one else's alignment exists: the marks stand above average at the genome's own
# annotated gene starts (GENES: its gene label store; skipped with a line when there is none)
genes=${GENES:-$T/gene-structure-refseq}
if [ -s "$genes/labels.json" ]; then
  uv run python scripts/kron_dna/reads_t2t/cross_check.py genes "$out" "$genes" "$out/gene-starts.json" --least "${GENES_LEAST:-2}"
else
  echo "no gene labels at $genes: the gene-start check was not run"
fi
for m in $marks input; do echo "${tag}_$m: $(tail -1 "$X/aligned/${tag}_$m/bowtie2.log")"; done
echo "store $out"
