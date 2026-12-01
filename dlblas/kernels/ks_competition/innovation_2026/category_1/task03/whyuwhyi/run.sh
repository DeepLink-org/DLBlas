#!/usr/bin/env bash
set -euo pipefail

task_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root_dir="${task_dir}"
chip="${1:-}"

if [ -z "${chip}" ]; then
    echo "用法: $0 <芯片目录名> [auto_bench 参数...]" >&2
    exit 2
fi
shift

solution="${task_dir}/solutions/${chip}/solution.py"
if [ ! -f "${solution}" ]; then
    echo "未找到该芯片的实现: ${solution}" >&2
    exit 3
fi

exec python3 "${root_dir}/tools/auto_bench.py" \
    --v0_file "${task_dir}/reference.py" \
    --v1_file "${solution}" \
    "$@"
