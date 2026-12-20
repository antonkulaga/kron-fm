#!/bin/bash
# the log's path is relative to $KRON_DNA_BENCH (a directive reads no variable): submit from there, or pass --output
#SBATCH --output=xbench-fp210-onelayer-%j.out
: "${KRON_FM_DATA:?}" "${KRON_DNA_BENCH:?}" "${KRON_DNA_REPO:?}"   # the folders this script reads: scripts/kron_dna/runs/README.md
set -uo pipefail
CARD=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
export CUDA_VISIBLE_DEVICES=$CARD OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 POLARS_MAX_THREADS=4 PYTHONDONTWRITEBYTECODE=1 KRON_FM_DATA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WT=$KRON_DNA_REPO/.worktrees/run-cb41d1d; export PYTHONPATH=$WT/src; cd $WT
P=$KRON_DNA_REPO/.venv/bin/python; B=$KRON_DNA_BENCH/xbench-fp210
$P scripts/kron_dna/xhead_bench.py score $B  FP-210000-off0=$KRON_DNA_BENCH/rankcut/fp210-off0.pt FP-210000-off1=$KRON_DNA_BENCH/rankcut/fp210-off1.pt FP-210000-off2=$KRON_DNA_BENCH/rankcut/fp210-off2.pt FP-210000-off3=$KRON_DNA_BENCH/rankcut/fp210-off3.pt FP-210000-off4=$KRON_DNA_BENCH/rankcut/fp210-off4.pt FP-210000-off5=$KRON_DNA_BENCH/rankcut/fp210-off5.pt FP-210000-off6=$KRON_DNA_BENCH/rankcut/fp210-off6.pt FP-210000-off7=$KRON_DNA_BENCH/rankcut/fp210-off7.pt FP-210000-off8=$KRON_DNA_BENCH/rankcut/fp210-off8.pt FP-210000-noskip=$KRON_DNA_BENCH/rankcut/fp210-noskip.pt --dtype fp16 --chunk 131072 2>&1 | grep -vE "Warning|rms_norm"
$P scripts/kron_dna/xhead_bench.py report $B --n-boot 20 --n-boot-ap 20 2>&1 | grep -vE "Warning"
echo "done $(date +%T)"
