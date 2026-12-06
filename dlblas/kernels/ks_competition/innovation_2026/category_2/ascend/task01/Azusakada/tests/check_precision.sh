#!/bin/bash
set -e
cd "$(dirname "$0")/.."
python3 tests/precision_check.py --v0_file reference/SparseAttention.py --v1_file ModelNew.py
