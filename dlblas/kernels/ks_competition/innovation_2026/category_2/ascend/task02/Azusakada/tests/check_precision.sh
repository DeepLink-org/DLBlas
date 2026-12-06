#!/bin/bash
set -e
cd "$(dirname "$0")/.."
python3 tests/precision_check.py --v0_file reference/ref_v0.py --v1_file ModelNew.py
