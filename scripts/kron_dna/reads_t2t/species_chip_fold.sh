#!/bin/bash
# A species' ChIP store again as fold enrichment with no pseudocount, from the coverage files species_chip.sh
# left: no read is aligned again. An empty cell is then 0, as in ENCODE's "fold change over control" files; the
# first stores ((chip + 1) / (control + 1)) never read 0, and thirteen of them pulled the human liver outputs
# they share up to their floor (trainer's flag, 20 Dec 2026).
#   species_chip_fold.sh X GENOME TRACKS_DIR OLD_STORE NEW_STORE BIOSAMPLE
# X: the genome's work folder (cov/<old tag>_<mark>{u,m}.bigWig and <old tag>_input{u,m}.bigWig).
# Writes X/bigwig-fold/ and TRACKS_DIR/NEW_STORE with the channels of OLD_STORE in its order, labelled as the
# human stores are (assay "ChIP-seq"; a track of multiply placed reads has target "<mark>-multi" and so keeps an
# output of its own), OLD_STORE's share.json, a source check, the multi-read mask, each channel against its
# control, the gene-start check where OLD_STORE has one, and old-against-new per channel (fold-against-old.json).
# OLD_STORE is never written.
set -euo pipefail
X=$1; G=$2; T=$3; old=$4; new=$5; bio=$6
export GENOME=$G
HERE=$(cd "$(dirname "$0")" && pwd)
otag=$(echo "$old" | tr -c 'A-Za-z0-9\n' '_'); tag=$(echo "$new" | tr -c 'A-Za-z0-9\n' '_')
[ -s "$T/$old/binned.json" ] || { echo "no store at $T/$old" >&2; exit 1; }
[ ! -e "$T/$new/binned.json" ] || { echo "$T/$new exists: a store is never written over" >&2; exit 1; }
C=$(uv run python scripts/kron_dna/reads_t2t/genome_names.py "$X/fasta/$G.fa.fai" --name "$G")
mkdir -p "$X/bigwig-fold"
sel=$X/select-$tag.tsv
printf 'i\texperiment\tfile\tassay\tbiosample\ttarget\toutput_type\tchannel\n' > "$sel"
i=0
marks=$(uv run python -c "import json,sys; print(' '.join(t['id'] for t in json.load(open(sys.argv[1]))['tracks'] if not t['id'].endswith('multi')))" "$T/$old/binned.json")
for m in $marks; do
  for v in u m; do
    chip=$X/cov/${otag}_$m$v.bigWig; ctl=$X/cov/${otag}_input$v.bigWig; out=$X/bigwig-fold/${tag}_$m$v.bigWig
    [ -s "$chip" ] && [ -s "$ctl" ] || { echo "coverage missing: $chip or $ctl" >&2; exit 1; }
    [ -s "$out" ] || uv run --with pyBigWig python scripts/kron_dna/reads_t2t/chip_ratio.py "$chip" "$ctl" "$out" --pseudo 0
  done
  printf '%s\t%su\t%su\tChIP-seq\t%s\t%s\tfold enrichment over the smoothed control, no pseudocount, uniquely placed reads\t%s\n' $i "${tag}_$m" "${tag}_$m" "$bio" "$m" "$m" >> "$sel"; i=$((i + 1))
  printf '%s\t%sm\t%sm\tChIP-seq\t%s\t%s-multi\tfold enrichment over the smoothed control, no pseudocount, with multiply placed reads\t%smulti\n' $i "${tag}_$m" "${tag}_$m" "$bio" "$m" "$m" >> "$sel"; i=$((i + 1))
done
out=$T/$new
split=${SPLIT:-$T/split-orthologs-v1/split.u8}
[ -s "$split" ] || { echo "no split at $split: give SPLIT=" >&2; exit 1; }
n=${SLURM_CPUS_PER_TASK:-4}; w=$(( n > 2 ? n - 2 : 1 ))
uv run --with pyBigWig python scripts/kron_dna/prep.py tracks binned "$sel" "$X/bigwig-fold" "$out" --name "$G" --bin 128 --workers $w --exact --split "$split"
uv run --with pyBigWig python scripts/kron_dna/check_stranded_store.py source "$out" "$X/bigwig-fold" "$out/source-check.json" --below 2 --name "$G" --chrom "$C"
uv run --with pyBigWig python scripts/kron_dna/multi_mask.py "$out" "$X/bigwig-fold" --workers $w
cp "$T/$old/share.json" "$out/share.json"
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
  uv run --with pyBigWig python scripts/kron_dna/reads_t2t/cross_check.py control "$out" "$X/cov/${otag}_input$v.bigWig" \
      "$out/control-check-$id.json" --chrom "$C" --channel "$id" --most "${CONTROL_MOST:-0.3}"
done; done
genes=${GENES:-$T/gene-structure-refseq}
if [ -s "$T/$old/gene-starts.json" ] && [ -s "$genes/labels.json" ]; then
  uv run python scripts/kron_dna/reads_t2t/cross_check.py genes "$out" "$genes" "$out/gene-starts.json" --least "${GENES_LEAST:-2}"
fi
uv run python scripts/kron_dna/reads_t2t/cross_check.py pair "$out" "$T/$old" "$out/fold-against-old.json"
uv run python scripts/kron_dna/liver_units.py "$out/units.tsv" --store "$G=$out" > /dev/null
echo "built $out"
