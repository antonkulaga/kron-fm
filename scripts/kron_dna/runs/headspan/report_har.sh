#!/bin/bash
# (11 Dec) HAR for one head-span arm: merge, report-hsub (all and chr8/chr9 AUROC, as the board). usage: report_har.sh ARM
A=$1; L=framep14-310k; H=/data/uq2347/scratch/kron-dna/hspan/vb; P=/data/uq2347/sources/kron-fm-dna/.venv/bin/python
export KRON_FM_DATA=/data/uq2347/sources/kron-fm/data OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
cd /data/uq2347/sources/kron-fm-dna/.worktrees/run-548abaa; export PYTHONPATH=$PWD/src
[ -d $H/har-$A/pred ] || $P scripts/kron_dna/variant_bench.py merge $H/har-$A $L --shards 4 >/dev/null 2>&1 || { echo "merge fail $A"; exit 1; }
echo "== HAR $A"; $P scripts/kron_dna/variant_bench.py report-hsub $H/har-$A 2>&1 | grep -E "differential +n|chr8/chr9" | grep -oE "all: r=[^ ]+ rho=[^ ]+ auroc=[0-9.]+"
