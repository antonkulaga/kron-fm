#!/bin/bash
# (30 Nov, Anton: "extend training set with human T2T tracks") oldpilot.sbatch + K562 on CHM13 (builder, one store per head), split lifted from hg38
# (writer: held-out hg38 sequence held out in CHM13 too); tries T2T=full, then cage only, then none, if a level fails before training moves
#SBATCH --partition=gpu1024
# (29 Nov) the 10:00 switch: v2 stores (unrounded binning) + later methylation and grown contact maps; denovo.sbatch keeps the start inputs for same-config resumes
# (29 Nov 08:45) mouse rna/dnase stay v1: the rebuilt check refuses a head whose species record changed too; mouse v2 waits for that fix
#SBATCH --account=itmz
#SBATCH --constraint=A100
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=denovo/%x-%j.out
# (29 Nov, Anton) The old 64-bp pilot (10 layers x 6 heads, 20 % hidden blocks, repeats at full weight) continued from
# its 15k checkpoint with the new data: every new track head and v2 store, methylation, 116 contact maps, no NTv3.
# The new heads start untrained; the trunk keeps what it learned. To 30k, scored beside the from-scratch runs.
# (28 Nov, Anton) From-scratch models with everything that looked promising: 9 KronLSTM layers x 8 heads, memory tiers
# 2 slow (30 kb-1 Mb) + 2 medium (3-30 kb) + 4 normal in every layer and direction, the best recipe's training (no JEPA,
# no hidden blocks, repeats 0.1), every track store we own (no NTv3 tracks, no NTv3 extra species: Anton, license),
# tss3 only (it holds tss + PRO-cap), and the pair contact loss on all 46 whole-genome maps (intact, ENCODE in situ,
# Micro-C). ARM: T128 (128-bp bins), T64 (64-bp bins), C128 (128-bp control, all heads normal). Stops at STOP (15k).
# Astra design review (notes/evidence/astra-denovo-design.md): checkpoints kept at 1k/5k/10k/15k, manifest written first.
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
: "${ARM:=OLD64}"
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 POLARS_MAX_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KRON_FM_DATA
W=${CODE:?}; export PYTHONPATH=$W/src; cd $W
mkdir -p /tmp/kron-triton-$SLURM_JOB_ID; export TRITON_CACHE_DIR=/tmp/kron-triton-$SLURM_JOB_ID
P=$KRON_DNA_REPO/.venv/bin/python
D=$KRON_FM_DATA/interim
T=$D/tracks/hg38
TIERS="--slow-layers 0,1,2,3,4,5,6,7,8 --slow-pick shortest --slow-tiers 2:30000:1000000,2:3000:30000"
ND=6; S=""
# the F recipe without NTv3 (its tracks, its extra species, its loss options)
BASE=$($P -m kron_dna.recipes F --genomes all --cards 2 --xonly 0 --jepa none | $P -c "
import sys, shlex
a = shlex.split(sys.stdin.read()); out = []; i = 0
while i < len(a):
    if a[i].startswith('--ntv3'):
        i += 2; continue
    out.append(a[i]); i += 1
print(shlex.join(out))")
BASE=${BASE//rnaseq-stranded-v1-bin128/rnaseq-stranded-v2-bin128}   # RNA v2 (unrounded), same constants
BASE=${BASE//dnase-biosamples-v1-bin128/dnase-biosamples-v2-bin128}   # DNase v2 (unrounded), same constants
BASE=${BASE//mm10\/rna-v1-bin128/mm10\/rna-v2-bin128}   # mouse RNA v2 (needs the species-aware rebuilt check, e3edd08)
BASE=${BASE//mm10\/dnase-v1-bin128/mm10\/dnase-v2-bin128}   # mouse DNase/ATAC v2
CONTACTS=$(sed "s#\$KRON_FM_DATA#$KRON_FM_DATA#g" $KRON_DNA_BENCH/denovo/contacts-v2.txt | paste -sd, -)   # the start 46 + 70 deep ENCODE Hi-C (builder, 29 Nov); grown in by name
HEADS="--xhead tss890:$T/tss3-stranded-v2-bin128 --xhead atac105:$T/atac-v1-bin128 --xhead dnase303r:$T/dnase-rest-v2-bin128 \
 --xhead rna42r:$T/rnaseq-rest-v2-bin128 --xhead cage1198:$T/cage-fantom5-v1-bin128 --xhead spl216:$T/splice-usage-gtex-v2-bin128 \
 --xhead eclip1026:$T/eclip-stranded-v1-bin128 --xhead bench9:$T/benchmark-rest-v1-bin128 --xhead methyl127:$T/methyl-wgbs-v1-bin128 --xhead-species methyl127=mm10:$D/tracks/mm10/methyl-wgbs-v1-bin128 --xhead-species cage1198=mm10:$D/tracks/mm10/cage-fantom5-v1-bin128"
CYCLE='dnase,splice,genes,dnase303r,spl216;dnase196b,rna462b,atac105,cage1198;chip492b,chiphr,rna42r,eclip1026;chiptf,tss890,bench9,methyl127'
OUT=$KRON_FM_DATA/output/runs/kron-dna/N-OLD64
mkdir -p $OUT
ARGS="$BASE --xhead-split $D/genome/hg38/ntv3/split.u8 $HEADS --xhead-cycle '$CYCLE' --n-layers 10 --n-heads 6 --n-down $ND \
 --jepa-weight 0 --jepa-block-share 0.2 --jepa-block-heads include --contact-stores $CONTACTS --contact-weight 0.5 --weight-ema ${WEMA:-0.999} \
 --seed 0 --eval-fixed 32 --init $KRON_DNA_BENCH/snapshots/pilot15k/P-nd6-A-15000.pt --start-step 15000 --stop-step ${STOP:-30000}"
{ echo "arm $ARM, n_down $ND, code $(git -C $W rev-parse --short HEAD), job $SLURM_JOB_ID, $(date '+%F %T')"
  echo "contact maps: $(echo $CONTACTS | tr , '\n' | wc -l)"; echo "args: $ARGS"; } | tee -a $OUT/manifest.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
true   # the stop checkpoint, kept before training moves on
( last=0; while sleep 60; do                      # keep the checkpoints at 1k, 5k, 10k and 15k (Astra)
    s=$(grep -oE '^step [0-9]+ ' $OUT/train.log 2>/dev/null | tail -1 | awk '{print $2}')
    for k in 1000 5000 10000 15000 20000 25000 30000 35000 40000 45000; do
      if [ -n "$s" ] && [ "$s" -ge $k ] && [ "$s" -lt $((k + 1000)) ] && [ $last -lt $k ] && [ -f $OUT/checkpoint.pt ] && [ ! -e $OUT/checkpoint-step$k.pt ]; then
        sleep 180; cp $OUT/checkpoint.pt $OUT/checkpoint-step$k.pt; last=$k; echo "kept checkpoint-step$k.pt"
      fi
    done
  done ) &
KEEP=$!
C2=$D/tracks/chm13v2; GS="--xhead-genome-split chm13v2=$D/genome/chm13v2/ntv3/split.u8"
T2T_CAGE="--xhead-species cage1198=chm13v2:$C2/k562-cage-realigned-t2t-v1-bin128 $GS"
T2T_FULL="$T2T_CAGE --xhead-species dnase196b=chm13v2:$C2/k562-dnase-realigned-t2t-v1-bin128 --xhead-species atac105=chm13v2:$C2/k562-atac-realigned-t2t-v1-bin128 \
 --xhead-species chiptf=chm13v2:$C2/k562-ctcf-realigned-t2t-v1-bin128 --xhead-species chip492b=chm13v2:$C2/k562-h3k4me3-realigned-t2t-v1-bin128"
for lvl in FULL CAGE NONE; do
  case $lvl in FULL) EX="$T2T_FULL";; CAGE) EX="$T2T_CAGE";; NONE) EX="";; esac
  s0=$(grep -oE '^step [0-9]+ ' $OUT/train.log | tail -1 | awk '{print $2}')
  echo "T2T level $lvl from step $s0: $EX" | tee -a $OUT/manifest.txt
  eval "$P -m kron_dna.cli genome-train $OUT $ARGS $EX" 2>&1 | grep --line-buffered -vE "Warning|warn\(" | tee -a $OUT/train.log; rc=$?
  s1=$(grep -oE '^step [0-9]+ ' $OUT/train.log | tail -1 | awk '{print $2}')
  [ $rc -eq 0 ] && break; [ "$s1" != "$s0" ] && break   # it trained: a later failure is not the T2T attach
  echo "T2T level $lvl failed before training moved (rc $rc)" | tee -a $OUT/manifest.txt
done
kill $KEEP 2>/dev/null; rm -rf /tmp/kron-triton-$SLURM_JOB_ID; echo "done $(date +%T)"
