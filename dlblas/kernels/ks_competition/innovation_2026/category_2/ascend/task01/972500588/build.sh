#!/usr/bin/env bash
set -euo pipefail

base_dir=$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)

make -C "${base_dir}" "$@"
