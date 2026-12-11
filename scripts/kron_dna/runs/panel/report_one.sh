#!/bin/bash
# (2 Dec) merge + report the variant panel for one LABEL: binding on D's 20,000 sites, HAR, Vex-seq, eQTL (DNase at the
# variant). Prints one line: LABEL binding chr89 | HAR chr89 | VEX | EQTL chr89
L=$1; cd /data/uq2347/sources/kron-fm-dna/.worktrees/run-headprobe
export PYTHONPATH=$PWD/src KRON_FM_DATA=/data/uq2347/sources/kron-fm/data OMP_NUM_THREADS=4
P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python; VB=/data/uq2347/scratch/kron-dna/eval2080/vb; D=/data/uq2347/scratch/kron-dna/eval2080/panel
for b in asb:8 eqtl:8 har:4 vexseq:4 mfass:8; do t=${b%:*}; n=${b#*:}; [ -d $VB/$t-$L/pred ] || $P scripts/kron_dna/variant_bench.py merge $VB/$t-$L $L --shards $n >/dev/null 2>&1 || echo "merge fail $t $L" >&2; done
$P - $L <<'PY'
import polars as pl, numpy as np, shutil, os, sys
VB="/data/uq2347/scratch/kron-dna/eval2080/vb"; k=['chrom','pos','ref','alt']; L=sys.argv[1]
d=pl.read_parquet(f"{VB}/asb-D-328000/pred/D-328000/sites.parquet").select(k)
src=f"{VB}/asb-{L}/pred/{L}"; dst=f"{VB}/asb20k-{L}/pred/{L}"; os.makedirs(dst,exist_ok=True)
s=pl.read_parquet(f"{src}/sites.parquet").with_row_index("i"); j=s.join(d,on=k,how="inner").sort("i"); idx=j["i"].to_numpy()
for f in ("ref.npy","alt.npy"): np.save(f"{dst}/{f}", np.load(f"{src}/{f}", mmap_mode="r")[idx])
j=j.drop("i"); j=j.with_columns(pl.Series("site",np.arange(len(idx)))) if "site" in j.columns else j
j.write_parquet(f"{dst}/sites.parquet"); shutil.copy(f"{src}/index.json", f"{dst}/index.json")
PY
a=$($P scripts/kron_dna/variant_bench.py report-asb $VB/asb20k-$L 2>&1 | grep -E "^[^ ]+ +tf( |, chr8)" | grep -oE "model=[0-9.]+" | cut -d= -f2 | tr '\n' ' ')
h=$($P scripts/kron_dna/variant_bench.py report-hsub $VB/har-$L 2>&1 | grep -E "differential +n|chr8/chr9" | grep -oE "all: r=[^ ]+ rho=[^ ]+ auroc=[0-9.]+" | grep -oE "auroc=[0-9.]+" | cut -d= -f2 | tr '\n' ' ')
v=$($P scripts/kron_dna/variant_bench.py report-mfass $VB/vexseq-$L 2>&1 | grep -E " all " | grep -oE "ap=[0-9.]+" | cut -d= -f2)
e=$($P -W ignore $D/eqtl_local.py eqtl-$L | awk '{print $2, $3}')
m=$([ -d $VB/mfass-$L/pred ] && $P scripts/kron_dna/variant_bench.py report-mfass $VB/mfass-$L 2>&1 | grep -E " all " | grep -oE "ap=[0-9.]+" | cut -d= -f2)
echo "$L binding $a| HAR $h| VEX $v | MFASS $m | EQTL $e"
