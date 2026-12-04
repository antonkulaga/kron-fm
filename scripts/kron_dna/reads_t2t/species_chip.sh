#!/bin/bash
# ChIP-seq of one tissue of one species from the public read archive -> a version 2 store on the species' prepared
# genome: the same steps as the human cell lines (chip.sh, chip_v2.sh, the stores' checks), for any genome.
#   species_chip.sh X ENV GENOME FASTA_GZ RUNS.tsv TRACKS_DIR STORE_NAME BIOSAMPLE
# X: the genome's own work folder. RUNS.tsv: tab-separated, no header: run id, mark (e.g. H3K27ac, H3K4me3, or
# "input" for the control), fastq URL (single-ended). Runs of one mark are pooled (replicates), every mark is
# divided by the pooled input. Writes TRACKS_DIR/STORE_NAME (channels MARK and MARKmulti) with a source check, a
# multi-read mask and each channel's correlation with its own control (stops above CONTROL_MOST, default 0.3).
# The last step is track_screen.py: one verdict (screen.json) over every check; the build fails when it does.
# SPLIT: the genome's per-base split (default TRACKS_DIR/split-orthologs-v1/split.u8). GENES: its gene label store
# for the gene-start check (default TRACKS_DIR/gene-structure-refseq; "none" to go without).
# Limits (review by a second model, 3 Dec 2026): one pooled input serves every mark, so a mark whose matched control
# is another donor's still gets the pool, and the own-control check cannot see that; duplicates are marked after
# the replicates are pooled; a repressive mark fails GENES_LEAST by design (lower it for one).
# REPLICATE_LEAST=0.5 leaves a weak replicate out of its mark's pool (default: every run is pooled).
set -euo pipefail
X=$1; ENV=$2; G=$3; FA=$4; runs=$5; T=$6; store=$7; bio=$8
export GENOME=$G
HERE=$X/code; [ -d "$HERE" ] || HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$X/fastq" "$X/aligned" "$X/logs"
# names become file names and loop words: letters, digits, dot, underscore, hyphen only
for w in "$store" "$bio" $(cut -f2 "$runs" | sort -u); do
  case $w in *[!A-Za-z0-9._-]*|"") echo "name '$w' may hold only letters, digits, '.', '_' and '-'" >&2; exit 1;; esac
done
# the index belongs to one FASTA: a work folder reused with another file of the same genome name stops here
src="$FA $(stat -c '%s %Y' "$FA")"
if [ -s "$X/index/bowtie2/$G.source" ] && [ "$(cat "$X/index/bowtie2/$G.source")" != "$src" ]; then
  echo "the index in $X was built from another FASTA ($(cat "$X/index/bowtie2/$G.source")): use a new work folder" >&2; exit 1
fi
[ -s "$X/index/bowtie2/$G.1.bt2" ] || [ -s "$X/index/bowtie2/$G.1.bt2l" ] || bash "$HERE/index.sh" bowtie2 "$X" "$ENV" "$FA"
mkdir -p "$X/index/bowtie2"; echo "$src" > "$X/index/bowtie2/$G.source"
C=$(uv run python scripts/kron_dna/reads_t2t/genome_names.py "$X/fasta/$G.fa.fai" --name "$G")
tag=$(echo "$store" | tr -c 'A-Za-z0-9\n' '_')
mkdir -p "$X/tags"                              # two store names that give one tag would share reads and alignments
if [ -s "$X/tags/$tag" ] && [ "$(cat "$X/tags/$tag")" != "$store" ]; then
  echo "store '$store' and '$(cat "$X/tags/$tag")' give the same work name $tag in $X" >&2; exit 1
fi
echo "$store" > "$X/tags/$tag"
marks=$(awk -F'\t' '$2 != "input" {print $2}' "$runs" | sort -u)
[ -n "$marks" ] && grep -q $'\tinput\t' "$runs" || { echo "RUNS needs at least one mark and one input run" >&2; exit 1; }
for m in $marks input; do                      # an experiment per mark: its runs fetched, its read list written
  e=${tag}_$m; mkdir -p "$X/fastq/$e/files"
  printf 'experiment\tfile\turl\tpaired_end\tpaired_with\treplicate\trun_type\n' > "$X/fastq/$e.select.tsv"
  awk -F'\t' -v m="$m" '$2 == m {print $1 "\t" $3}' "$runs" | while IFS=$'\t' read -r r url; do
    f=$X/fastq/$e/files/$r.fastq.gz
    [ -s "$f" ] && ! [ -e "$f.url" ] && echo "$url" > "$f.url"     # fetched before URLs were recorded: taken as this one
    [ "$(cat "$f.url" 2> /dev/null)" = "$url" ] || rm -f "$f"      # a corrected URL under the same run id: fetch again
    if ! [ -s "$f" ]; then curl -sS -f -L --retry 30 --retry-delay 60 --retry-all-errors -C - -o "$f.part" "${url/ftp:\/\//https://}"; gzip -t "$f.part"; mv "$f.part" "$f"; echo "$url" > "$f.url"; fi
    printf '%s\t%s.fastq\t%s\t\t\t1\tsingle-ended\n' "$e" "$r" "$url" >> "$X/fastq/$e.select.tsv"
  done
done
# each run's first reads alone, before the pool is aligned: a foreign or contaminated library stops the build here
[ -s "$X/prescreen-$tag.tsv" ] || bash "$HERE/prescreen.sh" "$X" "$ENV" "$G" "$tag" "$runs"
uv run python scripts/kron_dna/reads_t2t/track_screen.py runs "$X/prescreen-$tag.tsv" "$X/prescreen-$tag.json" --least "${PRESCREEN_LEAST:-0.8}"
# each single library's enrichment at the genome's gene starts, for the verdict's replicate check
gl=${GENES:-$T/gene-structure-refseq}
[ "$gl" = none ] || ! [ -s "$gl/labels.json" ] || uv run python scripts/kron_dna/reads_t2t/track_screen.py run-starts "$X" "$tag" "$gl" "$X/run-starts-$tag.tsv" --name "$G"
# REPLICATE_LEAST (e.g. 0.5): a run under that share of its mark's best run is left out of the pool (its row
# leaves the mark's read list); the verdict names it. A work folder aligned with the run fails the verdict's
# inputs check: use a new one.
rm -f "$X/replicates-left-out-$tag.tsv"
if [ -n "${REPLICATE_LEAST:-}" ]; then
  [ -s "$X/run-starts-$tag.tsv" ] || { echo "REPLICATE_LEAST needs the genome's gene labels (GENES)" >&2; exit 1; }
  uv run python scripts/kron_dna/reads_t2t/track_screen.py weak-replicates "$X/run-starts-$tag.tsv" "$X/replicates-left-out-$tag.tsv" --least "$REPLICATE_LEAST"
  while IFS=$'\t' read -r r m; do
    l=$X/fastq/${tag}_$m.select.tsv
    awk -F'\t' -v f="$r.fastq" '$2 != f' "$l" > "$l.kept"; mv "$l.kept" "$l"
  done < "$X/replicates-left-out-$tag.tsv"
fi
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
# every channel its own output, as the human version 2 stores: the unique and the multi channel of a mark have the
# same key (assay, target, biosample), so sharing by key would pair them with a human channel by the store's order.
# A hand-written share.json (a "to" map onto human channels) is kept.
[ -s "$out/share.json" ] || printf '{\n "share": "none"\n}\n' > "$out/share.json"
# the binning and the source check print but do not stop: stop here on a store that does not hold its source, or
# whose scale fell back for want of a 100 kb training window (a very fragmented assembly; every ratio above 1
# would be stored as 1)
uv run python - "$out" <<'PY'
import json, math, sys
out = sys.argv[1]
bad = [f"{t['id']}: source check Pearson {t['pearson']:.4f}" for t in json.load(open(out + "/source-check.json"))
       if not t["pearson"] >= 0.99]
bad += [f"{t['id']}: scale fell back to log 2 (no calibration window)" for t in json.load(open(out + "/binned.json"))["tracks"]
        if abs(t["log1p_scale"] - math.log(2)) < 1e-6]
if bad:
    sys.exit("store refused: " + "; ".join(bad))
PY
for m in $marks; do for v in u m; do
  id=$m$([ $v = m ] && echo multi || true)
  uv run --with pyBigWig python scripts/kron_dna/reads_t2t/cross_check.py control "$out" "$X/cov/${tag}_input$v.bigWig" \
      "$out/control-check-$id.json" --chrom "$C" --channel "$id" --most "${CONTROL_MOST:-0.3}"
done; done
uv run python scripts/kron_dna/reads_t2t/cross_check.py pair "$out" "$out" "$out/self.json" > /dev/null   # readable end to end
# the biological check where no one else's alignment exists: the marks stand above average at the genome's own
# annotated gene starts (GENES: its gene label store; skipped with a line when there is none)
genes=${GENES:-$T/gene-structure-refseq}
if [ "$genes" = none ]; then
  echo "GENES=none: the gene-start check was not run (say so wherever this store is handed on)"
elif [ -s "$genes/labels.json" ]; then
  # MARK_ORDER=strict: also ask that H3K4me3 stand above H3K27ac at gene starts, which would catch the two marks
  # swapped in a run list. Not the default: in 7 of the 14 liver stores of Villar 2015 it does not hold (rhesus
  # 3.5 against 5.4, marmoset 4.7 against 8.5), in the other 7 it holds, mostly by a factor of two: those 7 have a weaker H3K4me3 experiment (lower peaks against background), not a swap.
  order=""
  if [ "${MARK_ORDER:-}" = strict ] && echo " $marks " | tr '\n' ' ' | grep -q " H3K4me3 " && echo " $marks " | tr '\n' ' ' | grep -q " H3K27ac "; then
    order="--above H3K4me3>H3K27ac --above H3K4me3multi>H3K27acmulti"
  fi
  uv run python scripts/kron_dna/reads_t2t/cross_check.py genes "$out" "$genes" "$out/gene-starts.json" --least "${GENES_LEAST:-2}" $order
else
  echo "no gene labels at $genes: give GENES=STORE, or GENES=none to go without the gene-start check" >&2; exit 1
fi
for m in $marks input; do echo "${tag}_$m: $(tail -1 "$X/aligned/${tag}_$m/bowtie2.log")"; done
# the store's verdict, every check in one record (screen.json): what a reviewer reads. SAMPLES: the sample sheet
# (sample, kind, health, treatment); DECLARE: conditions this store is declared to hold, comma-separated.
decl=""; for d in $(echo "${DECLARE:-}" | tr ',' '\n' | tr ' ' '_'); do decl="$decl --declare ${d//_/ }"; done
uv run python scripts/kron_dna/reads_t2t/track_screen.py screen "$out" "$out/screen.json" --work "$X" --tag "$tag" \
    ${SAMPLES:+--samples "$SAMPLES"} $decl
echo "store $out"
