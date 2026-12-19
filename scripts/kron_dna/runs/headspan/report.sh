#!/bin/bash
# (11 Dec) one head-span arm: merge shards, keep D's 20,000 board sites, report binding as the board does, and on
# AlphaGenome 1's channels (report-asb --same-channels-as, 581f9f7) with its preds beside ours. usage: report.sh ARM
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
A=$1; L=framep14-310k; H=$KRON_DNA_BENCH/hspan/vb; VB=$KRON_DNA_BENCH/eval2080/vb
P=$KRON_DNA_REPO/.venv/bin/python; export KRON_FM_DATA OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
cd $KRON_DNA_REPO/.worktrees/run-581f9f7; export PYTHONPATH=$PWD/src
[ -d $H/asb-$A/pred ] || $P scripts/kron_dna/variant_bench.py merge $H/asb-$A $L --shards 8 >/dev/null 2>&1 || { echo "merge fail $A"; exit 1; }
R=$H/rep-$A; mkdir -p $R/pred/$A
$P - $H/asb-$A/pred/$L $R/pred/$A $VB/asb-D-328000/pred/D-328000/sites.parquet <<'PY'
import polars as pl, numpy as np, shutil, sys
src, dst, dsites = sys.argv[1:]; k = ['chrom','pos','ref','alt']
d = pl.read_parquet(dsites).select(k); s = pl.read_parquet(f"{src}/sites.parquet").with_row_index("i")
j = s.join(d, on=k, how="inner").sort("i"); idx = j["i"].to_numpy()
for f in ("ref.npy", "alt.npy"): np.save(f"{dst}/{f}", np.load(f"{src}/{f}", mmap_mode="r")[idx])
j = j.drop("i"); j = j.with_columns(pl.Series("site", np.arange(len(idx)))) if "site" in j.columns else j
j.write_parquet(f"{dst}/sites.parquet"); shutil.copy(f"{src}/index.json", f"{dst}/index.json")
PY
echo "== $A board (D's 20k)"; $P scripts/kron_dna/variant_bench.py report-asb $R 2>&1 | grep -E "^[^ ]+ +tf( |, chr8)"
ln -sfn $KRON_DNA_BENCH/agboard/asb20k/pred/alphagenome-all-folds $R/pred/alphagenome-all-folds
echo "== $A on AlphaGenome 1's channels"; $P scripts/kron_dna/variant_bench.py report-asb $R --same-channels-as alphagenome-all-folds 2>&1 | grep -E "^[^ ]+ +tf( |, chr8)"
rm $R/pred/alphagenome-all-folds
