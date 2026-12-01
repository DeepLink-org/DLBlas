#!/usr/bin/env bash
set -euo pipefail

solution_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$solution_dir" && pwd)"

export MACA_PATH="${MACA_PATH:-/opt/maca-3.7.2/}"
export LD_LIBRARY_PATH="$MACA_PATH/mxgpu_llvm/lib:$MACA_PATH/lib:${LD_LIBRARY_PATH:-}"

make -C "$solution_dir"
python "$repo_dir/tools/auto_bench.py" \
    --v0_file "$repo_dir/references/task03_norm_fn.py" \
    --v1_file "$solution_dir/solution.py" \
    --warmup 200 \
    --repeat 500
