#!/bin/bash
# Official evaluator wrapper: python3 DLBlas/benchmarks/ks/auto_bench.py
set -e
cd "$(dirname "$0")/.."
DLBLAS=${DLBLAS:-/workspace/DLBlas}
WARMUP=${WARMUP:-10}
REPEAT=${REPEAT:-30}
python3 $DLBLAS/benchmarks/ks/auto_bench.py   --v0_file reference/SparseAttention.py --v1_file ModelNew.py   --warmup $WARMUP --repeat $REPEAT
