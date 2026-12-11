#!/bin/bash
# (3 Dec) C14 = the C13 data plus the new species (--genome-file GF, graded, 0.25 of windows) and CHM13 at 0.10; written by make_c14.py
#SBATCH --partition=gpu1024
# (29 Nov) the 10:00 switch: v2 stores (unrounded binning) + later methylation and grown contact maps; denovo.sbatch keeps the start inputs for same-config resumes
# (29 Nov 08:45) mouse rna/dnase stay v1: the rebuilt check refuses a head whose species record changed too; mouse v2 waits for that fix
#SBATCH --account=itmz
# (30 Nov, Anton: "spectrum ... obviously with all new data and output heads") the spectrum pilot (32-bp, 10x6, every head its own
# speed 1 kb-1 Mb, hidden blocks 0.2) continued from its 15k checkpoint the way the old pilots were: every new head, v2 stores,
# methylation, the 116 contact maps. Two stages: --init with its own 22 maps for 50 steps (no order risk), then a resume that grows
# the contact heads to 116 by name. CARD: one card (default) or 0,1 with NCARDS=2.
#SBATCH --constraint=A100
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
# (1 Dec) T2T fork written by make_t2t_fork.py from oldpilot-specc.sbatch
# (1 Dec) CHM13-tracks continuation written by make_c13.py from t2tfork-specc.sbatch
#SBATCH --output=/data/uq2347/scratch/kron-dna/denovo/%x-%j.out
# (29 Nov, Anton) The old 64-bp pilot (10 layers x 6 heads, 20 % hidden blocks, repeats at full weight) continued from
# its 15k checkpoint with the new data: every new track head and v2 store, methylation, 116 contact maps, no NTv3.
# The new heads start untrained; the trunk keeps what it learned. To 30k, scored beside the from-scratch runs.
# (28 Nov, Anton) From-scratch models with everything that looked promising: 9 KronLSTM layers x 8 heads, memory tiers
# 2 slow (30 kb-1 Mb) + 2 medium (3-30 kb) + 4 normal in every layer and direction, the best recipe's training (no JEPA,
# no hidden blocks, repeats 0.1), every track store we own (no NTv3 tracks, no NTv3 extra species: Anton, license),
# tss3 only (it holds tss + PRO-cap), and the pair contact loss on all 46 whole-genome maps (intact, ENCODE in situ,
# Micro-C). ARM: T128 (128-bp bins), T64 (64-bp bins), C128 (128-bp control, all heads normal). Stops at STOP (15k).
# Astra design review (notes/evidence/astra-denovo-design.md): checkpoints kept at 1k/5k/10k/15k, manifest written first.
set -uo pipefail
: "${ARM:=SPECC}"
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
export CUDA_VISIBLE_DEVICES=${CARD:-1} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 POLARS_MAX_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KRON_FM_DATA=/data/uq2347/sources/kron-fm/data
W=${CODE:?}; export PYTHONPATH=$W/src; cd $W
mkdir -p /tmp/kron-triton-$SLURM_JOB_ID; export TRITON_CACHE_DIR=/tmp/kron-triton-$SLURM_JOB_ID
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python
D=/data/uq2347/sources/kron-fm/data/interim
T=$D/tracks/hg38
TIERS="--slow-layers 0,1,2,3,4,5,6,7,8 --slow-pick shortest --slow-tiers 2:30000:1000000,2:3000:30000"
ND=5; S="--slow-layers 0,1,2,3,4,5,6,7,8,9 --slow-heads 6 --slow-range 1000,1000000 --slow-spread heads --contact-profile-weight 0.5"
# the F recipe without NTv3 (its tracks, its extra species, its loss options)
BASE=$($P -m kron_dna.recipes F --genomes all --cards ${NCARDS:-1} --xonly 0 --jepa none | $P -c "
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
BASE=${BASE//chm13v2:0.05:/chm13v2:0.10:}   # (3 Dec, Anton option 2) CHM13 0.05 -> 0.10
GF=${GF:?}   # the builder's graded genome table
CONTACTS=$(paste -sd, /data/uq2347/scratch/kron-dna/denovo/contacts-v2.txt)   # the start 46 + 70 deep ENCODE Hi-C (builder, 29 Nov); grown in by name
HEADS="--xhead tss890:$T/tss3-stranded-v2-bin128 --xhead atac105:$T/atac-v1-bin128 --xhead dnase303r:$T/dnase-rest-v2-bin128 \
 --xhead rna42r:$T/rnaseq-rest-v2-bin128 --xhead cage1198:$T/cage-fantom5-v1-bin128 --xhead spl216:$T/splice-usage-gtex-v2-bin128 \
 --xhead eclip1026:$T/eclip-stranded-v1-bin128 --xhead bench9:$T/benchmark-rest-v1-bin128 --xhead methyl127:$T/methyl-wgbs-v1-bin128 --xhead-species methyl127=mm10:$D/tracks/mm10/methyl-wgbs-v1-bin128 --xhead-species cage1198=mm10:$D/tracks/mm10/cage-fantom5-v1-bin128"
CYCLE='dnase,splice,genes,dnase303r,spl216;dnase196b,rna462b,atac105,cage1198;chip492b,chiphr,rna42r,eclip1026;chiptf,tss890,bench9,methyl127'
OUT=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna/N-SPECC
R0=$OUT-C13B; OUT=$OUT-C14   # (2 Dec, Anton: "resume normal training of everything") continued from the C13 stop
FROM=${FROM:?}; SRC=$R0/checkpoint-step$FROM.pt
if [ ! -e $SRC ]; then s0=$(grep -oE '^step [0-9]+ ' $R0/train.log | tail -1 | awk '{print $2}'); [ "$s0" = "$FROM" ] || { echo "source run at step $s0, not $FROM"; exit 2; }; cp $R0/checkpoint.pt $SRC; fi; [ -e $R0/checkpoint-ema-step$FROM.pt ] || cp $R0/checkpoint-ema.pt $R0/checkpoint-ema-step$FROM.pt
C2=$D/tracks/chm13v2
T2T="--xhead-genome-split chm13v2=$D/genome/chm13v2/ntv3/split.u8 --xhead-species cage1198=chm13v2:$C2/joint-cage-realigned-t2t-v2-bin128 \
 --xhead-species dnase303r=chm13v2:$C2/joint-dnase-realigned-t2t-v2-bin128 --xhead-species atac105=chm13v2:$C2/joint-atac-realigned-t2t-v1-bin128 \
 --xhead-species chiptf=chm13v2:$C2/joint-ctcf-realigned-t2t-v2-bin128 --xhead-species chiphr=chm13v2:$C2/joint-h3k4me3-realigned-t2t-v2-bin128 \
 --xhead-species chip492b=chm13v2:$C2/chip-t2t-v1-bin128 --xhead-species rna462b=chm13v2:$C2/rna-proseq-t2t-v1-bin128"
# (T2T fork) SRC is the source run checkpoint at $FROM, set above
C22=/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/intact-gm12878-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/intact-k562-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/intact-hepg2-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/intact-imr90-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/intact-hct116-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/intact-mcf7-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/microc-h1-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/microc-hffc6-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-ramos-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-ectodermal-cell-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-panc1-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-htert-rpe-1-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-hues64-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-hap-1-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-keratinocyte-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-kbm-7-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-hl-60-s4-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-mcf-10a-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-pc-3-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-jurkat-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-motor-neuron-5kb,/data/uq2347/sources/kron-fm/data/interim/contacts/hg38/encode-endodermal-cell-5kb
MORE="--genome agam_nwf1:0.005:80 --xhead-species genes=agam_nwf1:/data/uq2347/sources/kron-fm/data/interim/tracks/agam_nwf1/gene-structure-refseq --xhead-genome-split agam_nwf1=/data/uq2347/sources/kron-fm/data/interim/tracks/agam_nwf1/split-orthologs-v1/split.u8 \
 --genome dpse_mv25:0.005:81 --xhead-species genes=dpse_mv25:/data/uq2347/sources/kron-fm/data/interim/tracks/dpse_mv25/gene-structure-refseq --xhead-genome-split dpse_mv25=/data/uq2347/sources/kron-fm/data/interim/tracks/dpse_mv25/split-orthologs-v1/split.u8 \
 --genome dsim_prin31:0.005:82 --xhead-species genes=dsim_prin31:/data/uq2347/sources/kron-fm/data/interim/tracks/dsim_prin31/gene-structure-refseq --xhead-genome-split dsim_prin31=/data/uq2347/sources/kron-fm/data/interim/tracks/dsim_prin31/split-orthologs-v1/split.u8 \
 --genome dyak_tai18e2:0.005:83 --xhead-species genes=dyak_tai18e2:/data/uq2347/sources/kron-fm/data/interim/tracks/dyak_tai18e2/gene-structure-refseq --xhead-genome-split dyak_tai18e2=/data/uq2347/sources/kron-fm/data/interim/tracks/dyak_tai18e2/split-orthologs-v1/split.u8 \
 --genome gacu_fgasacu3:0.005:84 --xhead-species genes=gacu_fgasacu3:/data/uq2347/sources/kron-fm/data/interim/tracks/gacu_fgasacu3/gene-structure-refseq --xhead-genome-split gacu_fgasacu3=/data/uq2347/sources/kron-fm/data/interim/tracks/gacu_fgasacu3/split-orthologs-v1/split.u8 \
 --genome nfur_grzrimd1:0.005:85 --xhead-species genes=nfur_grzrimd1:/data/uq2347/sources/kron-fm/data/interim/tracks/nfur_grzrimd1/gene-structure-refseq --xhead-genome-split nfur_grzrimd1=/data/uq2347/sources/kron-fm/data/interim/tracks/nfur_grzrimd1/split-orthologs-v1/split.u8 \
 --genome trub_ftakrub13:0.005:86 --xhead-species genes=trub_ftakrub13:/data/uq2347/sources/kron-fm/data/interim/tracks/trub_ftakrub13/gene-structure-refseq --xhead-genome-split trub_ftakrub13=/data/uq2347/sources/kron-fm/data/interim/tracks/trub_ftakrub13/split-orthologs-v1/split.u8 \
 --xhead-species genes=amel_hav31:/data/uq2347/sources/kron-fm/data/interim/tracks/amel_hav31/gene-structure-refseq --xhead-genome-split amel_hav31=/data/uq2347/sources/kron-fm/data/interim/tracks/amel_hav31/split-orthologs-v1/split.u8"   # (1 Dec, Anton: more species for gene annotation) the 8 train-role genomes with RefSeq gene labels and ortholog splits not yet in the recipe (7 new genomes + honeybee labels)
mkdir -p $OUT
ARGS="$BASE --xhead-split $D/genome/hg38/ntv3/split.u8 $HEADS --xhead-cycle '$CYCLE' --n-layers 10 --n-heads 6 --n-down $ND $S \
 --jepa-weight 0 --jepa-block-share 0.2 --jepa-block-heads include --contact-weight 0.5 --weight-ema ${WEMA:-0.999} \
 --seed 0 --eval-fixed 32"
A1="$ARGS --contact-stores $C22 --init $SRC --start-step $FROM --stop-step 15050"   # stage 1: its own 22 maps
A2="$ARGS --contact-stores $CONTACTS --init $SRC --start-step $FROM --stop-step ${STOP:-30000} $T2T $MORE --genome-file $GF --eval-file-genomes ${EVALFG:-25}"   # (T2T fork) one stage: the source already has the 116 maps   # stage 2: resume, contact heads grown to 116 by name
{ echo "arm $ARM, n_down $ND, code $(git -C $W rev-parse --short HEAD), job $SLURM_JOB_ID, $(date '+%F %T')"
  echo "contact maps: $(echo $CONTACTS | tr , '\n' | wc -l)"; echo "args stage 1: $A1"; echo "args stage 2: $A2"; } | tee -a $OUT/manifest.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
true   # (T2T fork) the source's stop checkpoint is kept above
( last=0; while sleep 60; do                      # keep the checkpoints at 1k, 5k, 10k and 15k (Astra)
    s=$(grep -oE '^step [0-9]+ ' $OUT/train.log 2>/dev/null | tail -1 | awk '{print $2}')
    for k in 5000 10000 15000 20000 25000 30000 35000 40000 45000 50000 55000 60000 65000 70000 75000 80000 85000 90000 95000 100000 105000 110000 115000 120000 125000 130000 135000 140000 145000 150000; do
      if [ -n "$s" ] && [ "$s" -ge $k ] && [ "$s" -lt $((k + 1000)) ] && [ $last -lt $k ] && [ -f $OUT/checkpoint.pt ] && [ ! -e $OUT/checkpoint-step$k.pt ]; then
        sleep 180; cp $OUT/checkpoint.pt $OUT/checkpoint-step$k.pt; last=$k; echo "kept checkpoint-step$k.pt"
      fi
    done
  done ) &
KEEP=$!
if false; then   # (T2T fork) no stage 1
  eval "$P -m kron_dna.cli genome-train $OUT $A1" 2>&1 | grep --line-buffered -vE "Warning|warn\(" | tee -a $OUT/train.log || exit 1
fi
eval "$P -m kron_dna.cli genome-train $OUT $A2" 2>&1 | grep --line-buffered -vE "Warning|warn\(" | tee -a $OUT/train.log
kill $KEEP 2>/dev/null; rm -rf /tmp/kron-triton-$SLURM_JOB_ID; echo "done $(date +%T)"
