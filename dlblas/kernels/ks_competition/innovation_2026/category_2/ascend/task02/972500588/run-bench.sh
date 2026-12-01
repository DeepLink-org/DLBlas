#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)

cd "${repo_dir}"
python tools/auto_bench.py \
    --v0_file references/task02_indexer.py \
    --v1_file ./solution.py \
    --warmup 200 \
    --repeat 500 \
    --atol 0 \
    --rtol 0 \
    --full-traceback
