#!/bin/bash
# (11 Dec) HAR for one head-span arm: merge, report-hsub (all and chr8/chr9 AUROC, as the board). usage: report_har.sh ARM
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
A=$1; L=framep14-310k; H=$KRON_DNA_BENCH/hspan/vb; P=$KRON_DNA_REPO/.venv/bin/python
export KRON_FM_DATA OMP_NUM_THREADS=4 POLARS_MAX_THREADS=4
cd $KRON_DNA_REPO/.worktrees/run-548abaa; export PYTHONPATH=$PWD/src
[ -d $H/har-$A/pred ] || $P scripts/kron_dna/variant_bench.py merge $H/har-$A $L --shards 4 >/dev/null 2>&1 || { echo "merge fail $A"; exit 1; }
echo "== HAR $A"; $P scripts/kron_dna/variant_bench.py report-hsub $H/har-$A 2>&1 | grep -E "differential +n|chr8/chr9" | grep -oE "all: r=[^ ]+ rho=[^ ]+ auroc=[0-9.]+"
