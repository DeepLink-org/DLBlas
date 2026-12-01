#!/usr/bin/env bash
set -euo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh

repo_dir=$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)

cd "${repo_dir}"
python tools/auto_bench.py \
    --v0_file references/task03_sinkhorn.py \
    --v1_file ./solution.py \
    --warmup 200 \
    --repeat 500
