#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT=$(cd "$ROOT" && pwd)

export MACA_PATH="${MACA_PATH:-/opt/maca-3.7.2/}"
export LD_LIBRARY_PATH="$MACA_PATH/mxgpu_llvm/lib:$MACA_PATH/lib:${LD_LIBRARY_PATH:-}"

# 官方 auto_bench.py 的模块加载器会丢弃 Task02 参考实现末尾的
# `args = ModelArgs(...)`（非字面量的模块级赋值），导致加载 v0 即报
# "name 'args' is not defined"。随包附带的 loader 仅放宽这一处，计时与
# 比对逻辑未改。详见 tools/auto_bench_task02_loader.py 头部。
make -C "$ROOT"
python "$PROJECT/tools/auto_bench_task02_loader.py" \
  --v0_file "$PROJECT/references/task02_indexer.py" \
  --v1_file "$ROOT/solution.py" \
  --warmup 200 --repeat 500 --atol 1e-2 --rtol 1e-2
