#!/bin/bash
# (7 Dec) the 32-bp arm kept past 30k (default on Anton 647760328): the same stage-2 restart, 32 bp and the fused layer, code 0459905.
# Inherited (7 Dec, priming rule ddac099): every setting taken over from stage 1 / older runs, with why it holds or what changed
#  - track stores: dnase196b, dnase303r, atac105, tss890, cage1198 -> 32 bp (model bins 64; sharp tracks finer, Anton 7 Dec); chiptf
#    stay 128 bp tonight (32-bp stores not checked yet; next restart); rna*, chip492b/chiphr, methyl, eclip stay 128 (broad signals)
#  - RNA v2 -> v3 (repaired strand pairs); hg38 genome and split, chr8/9 held out: unchanged (benchmarks read chr8/9)
#  - mouse mm10: kept tonight (strains built on mm10); mm39 + T2T replaces it at a later restart (Anton 7 Dec)
#  - species table 0.25 -> 0.125 of windows (human share ~0.24 -> ~0.36: 20k HAR gap vs older runs, which trained human-heavy)
#  - hidden blocks 0.2 kept for distance learning; heads excluded inside them (were included: binding sites trained blind)
#  - head width 128, all heads every step, 9x8 layers, tiers: Anton's choices of 6 Dec, unchanged
#  - loss weights (F1 0.25 genes/frame, codon 0.1, repeat 0.1, JEPA weight 0): unchanged from the recipe; re-check at 60k
#  - protein head: trains on training-split codons only (5fd6201 fix)
# (7 Dec) variant-effect fix (20k HAR chr8/9 .61 vs .72 for the older run): track heads not scored inside hidden blocks (--jepa-block-heads exclude, blocks kept), species table share halved.
# (7 Dec) stage 2 of the from-scratch run (stop rules 31b0db5): resumed from its 30k checkpoint with the mouse strains (builder 647629949).
# (6 Dec, Anton 647478711: "we have to have all together at new run, rotation adds complexity") no --xhead-cycle: every head trains every step.
# (6 Dec, Anton 647478029: "If wide heads cost nothing can we restart at 128 per head?") as scratch96.sbatch with --head-dim 128.
# (6 Dec, Anton 647465494: "stop one of our worse branches to run new recipe with 96 per head in one A100 and other goodies,
# if it will fail we resume old one") the from-scratch recipe on one card: 64bp, 9 layers, 8 heads of 96 per layer (--head-dim 128,
# stream 384), long-range heads graded by depth (layers 1-3 normal; 4-6 two at 3-30 kb; 7-9 two at 3-30 kb + two at 30-300 kb,
# started ~1.5x above the plan's 2-20/20-200 kb for the drift seen 5 Dec), hidden blocks 0.2 as today, no JEPA, frame head on fixed
# labels, protein head human + mouse, F1 term on coding and frame channels, the five falcons out (sealed/benchmark genus rule),
# every track store of today's runs. Stop rules: docs/plans/krongenome-from-scratch-stop-rules-2026-12-06.md (trainer-prereg 3de96c8).
# (6 Dec) same run resumed in place with mouse added to the protein head (builder 8700818, --codon-species). (5 Dec, Anton 647392745: protein heads on current models) frame run continued with the fixed frame labels (gene-frame-refseq-v2) and the protein-feature head (ESM Atlas, human, centred target, weight 0.1, 64 dims), from N-T64-FRAME-C14 at FROM.
# (5 Dec, Anton 647375156: "1") the 64bp 9x8h slow-heads run with the reading-frame head (builder 2a23b5b: six channels, codon place on each strand, every RefSeq species + GENCODE human), restarted from its C14 checkpoint FROM into N-T64-FRAME-C14.
# (3 Dec) C14 = the C13 data plus the new species (--genome-file GF, graded, 0.25 of windows) and CHM13 at 0.10; written by make_c14.py
#SBATCH --partition=gpu1024
# (29 Nov) the 10:00 switch: v2 stores (unrounded binning) + later methylation and grown contact maps; denovo.sbatch keeps the start inputs for same-config resumes
# (29 Nov 22:xx, Anton) the tiers run with hidden blocks (20 % of each window, heads scored inside): are blocks and long heads synergistic?
# (29 Nov 08:45) mouse rna/dnase stay v1: the rebuilt check refuses a head whose species record changed too; mouse v2 waits for that fix
#SBATCH --account=itmz
# (30 Nov, Anton: "put our smallest model to one card so we can get spectrum or other as second card") one card, CARD picks it, no --split-cards
#SBATCH --constraint=A100
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
# (1 Dec) T2T fork written by make_t2t_fork.py from denovo-v2-blocks-1card.sbatch
# (1 Dec) CHM13-tracks continuation written by make_c13.py from t2tfork-t64.sbatch
#SBATCH --output=/data/uq2347/scratch/kron-dna/denovo/%x-%j.out
# (28 Nov, Anton) From-scratch models with everything that looked promising: 9 KronLSTM layers x 8 heads, memory tiers
# 2 slow (30 kb-1 Mb) + 2 medium (3-30 kb) + 4 normal in every layer and direction, the best recipe's training (no JEPA,
# no hidden blocks, repeats 0.1), every track store we own (no NTv3 tracks, no NTv3 extra species: Anton, license),
# tss3 only (it holds tss + PRO-cap), and the pair contact loss on all 46 whole-genome maps (intact, ENCODE in situ,
# Micro-C). ARM: T128 (128-bp bins), T64 (64-bp bins), C128 (128-bp control, all heads normal). Stops at STOP (15k).
# Astra design review (notes/evidence/astra-denovo-design.md): checkpoints kept at 1k/5k/10k/15k, manifest written first.
set -uo pipefail
: "${ARM:?}"
set +u; source ~/.bashrc >/dev/null 2>&1; set -u
export CUDA_VISIBLE_DEVICES=${CARD:?} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 POLARS_MAX_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KRON_FM_DATA=/data/uq2347/sources/kron-fm/data
W=${CODE:?}; export PYTHONPATH=$W/src; cd $W
mkdir -p /tmp/kron-triton-$SLURM_JOB_ID; export TRITON_CACHE_DIR=/tmp/kron-triton-$SLURM_JOB_ID
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python
D=/data/uq2347/sources/kron-fm/data/interim
T=$D/tracks/hg38
TIERS="--slow-layers 0,1,2,3,4,5,6,7,8 --slow-pick shortest --slow-tiers 2:30000:1000000,2:3000:30000"
case $ARM in
  T128) ND=7; S="$TIERS" ;;
  T64)  ND=6; S="$TIERS" ;;
  C128) ND=7; S="" ;;
  *) echo "unknown ARM $ARM"; exit 2 ;;
esac
# the F recipe without NTv3 (its tracks, its extra species, its loss options)
BASE=$($P -m kron_dna.recipes F --genomes all --cards 1 --xonly 0 --jepa none | $P -c "
import sys, shlex
a = shlex.split(sys.stdin.read()); out = []; i = 0
while i < len(a):
    if a[i].startswith('--ntv3') or a[i] == '--xhead-cycle':   # (6 Dec, Anton 647478711: no rotation) every head every step
        i += 2; continue
    out.append(a[i]); i += 1
print(shlex.join(out))")
BASE=${BASE//rnaseq-stranded-v1-bin128/rnaseq-stranded-v3-bin128}   # (7 Dec) RNA v3 (strand pairs repaired; constants differ on 91 channels, builder 647695868)
BASE=${BASE//dnase-biosamples-v1-bin128/dnase-biosamples-v2-bin32}   # (7 Dec) DNase v2 at 32 bp (builder 647738324)
BASE=${BASE//mm10\/rna-v1-bin128/mm10\/rna-v3-bin128}   # mouse RNA v2 (needs the species-aware rebuilt check, e3edd08)
BASE=${BASE//mm10\/dnase-v1-bin128/mm10\/dnase-v2-bin32}   # mouse DNase/ATAC v2
BASE=${BASE//chm13v2:0.05:/chm13v2:0.10:}   # (3 Dec, Anton option 2) CHM13 0.05 -> 0.10
BASE=${BASE//mm10:0.10:/mm10:0.06:}   # (7 Dec, stage 2 at 30k, 31b0db5) mouse reference 0.06; the strains below take 0.06, total 0.12   # (6 Dec, Anton 647479108) mouse 0.10 -> 0.12; hg38, the remainder, drops by the same
GF=${GF:?}   # the builder's graded genome table
CONTACTS=$(paste -sd, /data/uq2347/scratch/kron-dna/denovo/contacts-v2.txt)   # the start 46 + 70 deep ENCODE Hi-C (builder, 29 Nov); grown in by name
HEADS="--xhead tss890:$T/tss3-stranded-v2-bin32 --xhead atac105:$T/atac-v2-bin32 --xhead dnase303r:$T/dnase-rest-v2-bin32 \
 --xhead rna42r:$T/rnaseq-rest-v2-bin128 --xhead cage1198:$T/cage-fantom5-v2-bin32 --xhead spl216:$T/splice-usage-gtex-v2-bin128 \
 --xhead eclip1026:$T/eclip-stranded-v1-bin128 --xhead bench9:$T/benchmark-rest-v1-bin128 --xhead methyl127:$T/methyl-wgbs-v1-bin128 --xhead-species methyl127=mm10:$D/tracks/mm10/methyl-wgbs-v1-bin128 --xhead-species cage1198=mm10:$D/tracks/mm10/cage-fantom5-v2-bin32 --xhead frame:$T/gene-frame-v1"
CYCLE='dnase,splice,genes,frame,dnase303r,spl216;dnase196b,rna462b,atac105,cage1198;chip492b,chiphr,rna42r,eclip1026;chiptf,tss890,bench9,methyl127'
OUT=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna/N-$ARM
GF=/data/uq2347/scratch/kron-dna-build/species-all/genomes-final-826-nofalcon-half.tsv   # (7 Dec, Anton 647756814/647757946) species table at 0.125 of windows (was 0.25): human share ~0.24 -> ~0.36
SRC=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna/N-SCRATCH128A-32F-C14/checkpoint-step30000.pt   # stage 1, kept
OUT=/data/uq2347/sources/kron-fm/data/output/runs/kron-dna/N-SCRATCH128A-32F-S2-C14   # all heads every step (Anton 647478711); (6 Dec) from scratch, 128 per head (Anton 647478029)
FRAME=$(tr "\n" " " < /data/uq2347/scratch/kron-dna/denovo/frame-species-flags-nofalcon-v2.txt)   # frame head on the 16 recipe/MORE species and the 675 table species with gene labels (no mouse store)
n=$(echo "$FRAME" | grep -o -- "--xhead-species frame=" | wc -l); [ "$n" = 686 ] || { echo "frame flags: $n, want 686 (691 minus 5 falcons)"; exit 2; }
C2=$D/tracks/chm13v2
T2T="--xhead-genome-split chm13v2=$D/genome/chm13v2/ntv3/split.u8 --xhead-species cage1198=chm13v2:$C2/joint-cage-realigned-t2t-v2-bin32 \
 --xhead-species dnase303r=chm13v2:$C2/joint-dnase-realigned-t2t-v2-bin32 --xhead-species atac105=chm13v2:$C2/joint-atac-realigned-t2t-v1-bin32 \
 --xhead-species chiptf=chm13v2:$C2/joint-ctcf-realigned-t2t-v2-bin128 --xhead-species chiphr=chm13v2:$C2/joint-h3k4me3-realigned-t2t-v2-bin128 \
 --xhead-species chip492b=chm13v2:$C2/chip-t2t-v1-bin128 --xhead-species rna462b=chm13v2:$C2/rna-proseq-t2t-v1-bin128"
MORE="--genome agam_nwf1:0.005:80 --xhead-species genes=agam_nwf1:/data/uq2347/sources/kron-fm/data/interim/tracks/agam_nwf1/gene-structure-refseq --xhead-genome-split agam_nwf1=/data/uq2347/sources/kron-fm/data/interim/tracks/agam_nwf1/split-orthologs-v1/split.u8 \
 --genome dpse_mv25:0.005:81 --xhead-species genes=dpse_mv25:/data/uq2347/sources/kron-fm/data/interim/tracks/dpse_mv25/gene-structure-refseq --xhead-genome-split dpse_mv25=/data/uq2347/sources/kron-fm/data/interim/tracks/dpse_mv25/split-orthologs-v1/split.u8 \
 --genome dsim_prin31:0.005:82 --xhead-species genes=dsim_prin31:/data/uq2347/sources/kron-fm/data/interim/tracks/dsim_prin31/gene-structure-refseq --xhead-genome-split dsim_prin31=/data/uq2347/sources/kron-fm/data/interim/tracks/dsim_prin31/split-orthologs-v1/split.u8 \
 --genome dyak_tai18e2:0.005:83 --xhead-species genes=dyak_tai18e2:/data/uq2347/sources/kron-fm/data/interim/tracks/dyak_tai18e2/gene-structure-refseq --xhead-genome-split dyak_tai18e2=/data/uq2347/sources/kron-fm/data/interim/tracks/dyak_tai18e2/split-orthologs-v1/split.u8 \
 --genome gacu_fgasacu3:0.005:84 --xhead-species genes=gacu_fgasacu3:/data/uq2347/sources/kron-fm/data/interim/tracks/gacu_fgasacu3/gene-structure-refseq --xhead-genome-split gacu_fgasacu3=/data/uq2347/sources/kron-fm/data/interim/tracks/gacu_fgasacu3/split-orthologs-v1/split.u8 \
 --genome nfur_grzrimd1:0.005:85 --xhead-species genes=nfur_grzrimd1:/data/uq2347/sources/kron-fm/data/interim/tracks/nfur_grzrimd1/gene-structure-refseq --xhead-genome-split nfur_grzrimd1=/data/uq2347/sources/kron-fm/data/interim/tracks/nfur_grzrimd1/split-orthologs-v1/split.u8 \
 --genome trub_ftakrub13:0.005:86 --xhead-species genes=trub_ftakrub13:/data/uq2347/sources/kron-fm/data/interim/tracks/trub_ftakrub13/gene-structure-refseq --xhead-genome-split trub_ftakrub13=/data/uq2347/sources/kron-fm/data/interim/tracks/trub_ftakrub13/split-orthologs-v1/split.u8 \
 --xhead-species genes=amel_hav31:/data/uq2347/sources/kron-fm/data/interim/tracks/amel_hav31/gene-structure-refseq --xhead-genome-split amel_hav31=/data/uq2347/sources/kron-fm/data/interim/tracks/amel_hav31/split-orthologs-v1/split.u8"   # (1 Dec, Anton: more species for gene annotation) the 8 train-role genomes with RefSeq gene labels and ortholog splits not yet in the recipe (7 new genomes + honeybee labels)
mkdir -p $OUT
M=$D/tracks/mm10/split-v2/split.u8
STRAINS="--genome mm10_b6:0.010:70:chr8+chr9 --xhead-genome-split mm10_b6=$M --xhead-species rna462b=mm10_b6:$D/tracks/mm10_b6/strain-hep-rna-v1-bin128 --xhead-species dnase196b=mm10_b6:$D/tracks/mm10_b6/strain-esc-atac-v1-bin32 \
 --genome mm10_aj:0.009:70:chr8+chr9 --xhead-genome-split mm10_aj=$M --xhead-species rna462b=mm10_aj:$D/tracks/mm10_aj/strain-hep-rna-v1-bin128 --xhead-species dnase196b=mm10_aj:$D/tracks/mm10_aj/strain-esc-atac-v1-bin32 \
 --genome mm10_dba2:0.009:70:chr8+chr9 --xhead-genome-split mm10_dba2=$M --xhead-species rna462b=mm10_dba2:$D/tracks/mm10_dba2/strain-hep-rna-v1-bin128 --xhead-species dnase196b=mm10_dba2:$D/tracks/mm10_dba2/strain-esc-atac-v1-bin32 \
 --genome mm10_nod:0.009:70:chr8+chr9 --xhead-genome-split mm10_nod=$M --xhead-species rna462b=mm10_nod:$D/tracks/mm10_nod/strain-hep-rna-v1-bin128 --xhead-species dnase196b=mm10_nod:$D/tracks/mm10_nod/strain-esc-atac-v1-bin32 \
 --genome mm10_pwk:0.009:70:chr8+chr9 --xhead-genome-split mm10_pwk=$M --xhead-species rna462b=mm10_pwk:$D/tracks/mm10_pwk/strain-hep-rna-v1-bin128 --xhead-species dnase196b=mm10_pwk:$D/tracks/mm10_pwk/strain-esc-atac-v1-bin32 \
 --genome mm10_wsb:0.009:70:chr8+chr9 --xhead-genome-split mm10_wsb=$M --xhead-species rna462b=mm10_wsb:$D/tracks/mm10_wsb/strain-hep-rna-v1-bin128 --xhead-species dnase196b=mm10_wsb:$D/tracks/mm10_wsb/strain-esc-atac-v1-bin32 \
 --genome mm10_c3h:0.005:70:chr8+chr9 --xhead-genome-split mm10_c3h=$M --xhead-species dnase196b=mm10_c3h:$D/tracks/mm10_c3h/strain-esc-atac-v1-bin32"
ARGS="$BASE --xhead-split $D/genome/hg38/ntv3/split.u8 $HEADS --n-layers 9 --n-heads 8 --n-down 5 --decoder fuse --head-dim 128 --layer-tiers 3:2:3000:30000,4:2:3000:30000,5:2:3000:30000,6:2:3000:30000,6:2:30000:300000,7:2:3000:30000,7:2:30000:300000,8:2:3000:30000,8:2:30000:300000 \
 --jepa-weight 0 --jepa-block-share 0.2 --jepa-block-heads exclude --repeat-loss-weight 0.1 --xhead-rebuilt rna462b,dnase196b,tss890,spl216,rna42r,dnase303r --contact-stores $CONTACTS --contact-names-saved /data/uq2347/scratch/kron-dna/denovo/contact-names-46.txt --contact-weight 0.5 --weight-ema ${WEMA:-0.999} \
 --seed 0 --eval-fixed 32 --stop-step ${STOP:-380000} --xhead-f1 genes:0.25:cds --xhead-f1 frame:0.25:frame $T2T $MORE $FRAME --codon-dims 64 --codon-weight 0.1 --codon-store $D/proteins/esm-atlas-v1/hg38-codons-v2 --codon-species mm10:$D/proteins/esm-atlas-v1/mm10-codons-v1:$D/tracks/mm10/split-v2/split.u8 --genome-file $GF --eval-file-genomes ${EVALFG:-25} --init $SRC --start-step 30000 $STRAINS"   # (7 Dec) stage 2: builder rows 647629949
{ echo "arm $ARM, n_down $ND, code $(git -C $W rev-parse --short HEAD), job $SLURM_JOB_ID, $(date '+%F %T')"
  echo "contact maps: $(echo $CONTACTS | tr , '\n' | wc -l)"; echo "args: $ARGS"; } | tee -a $OUT/manifest.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
true   # (T2T fork) the source's stop checkpoint is kept above
( last=0; while sleep 60; do                      # keep the checkpoints at 1k, 5k, 10k and 15k (Astra)
    s=$(grep -oE '^step [0-9]+ ' $OUT/train.log 2>/dev/null | tail -1 | awk '{print $2}')
    for k in $(seq 5000 5000 380000); do   # keepers
      if [ -n "$s" ] && [ "$s" -ge $k ] && [ "$s" -lt $((k + 1000)) ] && [ $last -lt $k ] && [ -f $OUT/checkpoint.pt ] && [ ! -e $OUT/checkpoint-step$k.pt ]; then
        sleep 180; cp $OUT/checkpoint.pt $OUT/checkpoint-step$k.pt; last=$k; echo "kept checkpoint-step$k.pt"
      fi
    done
  done ) &
KEEP=$!
eval "$P -m kron_dna.cli genome-train $OUT $ARGS" 2>&1 | grep --line-buffered -vE "Warning|warn\(" | tee -a $OUT/train.log
rc=${PIPESTATUS[0]}
kill $KEEP 2>/dev/null; rm -rf /tmp/kron-triton-$SLURM_JOB_ID; echo "done $(date +%T), trainer exit $rc"; exit $rc
