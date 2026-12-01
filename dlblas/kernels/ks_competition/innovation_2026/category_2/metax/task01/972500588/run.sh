#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "$ROOT" && pwd)

export MACA_PATH="${MACA_PATH:-/opt/maca-3.7.2/}"
export LD_LIBRARY_PATH="$MACA_PATH/mxgpu_llvm/lib:$MACA_PATH/lib:${LD_LIBRARY_PATH:-}"

make -C "$ROOT"
python "$PROJECT/tools/auto_bench.py" \
  --v0_file "$PROJECT/references/task01_engram_hash.py" \
  --v1_file "$ROOT/solution.py" \
  --warmup 200 --repeat 500 --atol 1e-2 --rtol 1e-2
