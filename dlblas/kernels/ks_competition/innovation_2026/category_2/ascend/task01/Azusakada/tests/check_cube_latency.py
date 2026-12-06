#!/usr/bin/env python3
"""Profiler gate for aggregate QK and AV AIC work on Ascend 910B."""

import csv
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch_npu


TASK_DIR = Path(__file__).resolve().parents[1]
os.environ["SPA_CAPTURE"] = "0"  # profile the underlying kernels, not RI replay
TRACE_DIR = Path("/tmp/sparse_attn_cube_latency_test")
EXPECTED_QK = 1
EXPECTED_AV = 1
MAX_TOTAL_AIC_US = 910.0
sys.path.insert(0, str(TASK_DIR))

from ModelNew import ModelNew, get_init_inputs, get_inputs  # noqa: E402


def newest_kernel_details(root: Path) -> Path:
    deadline = time.time() + 30
    while time.time() < deadline:
        matches = list(root.glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv"))
        if matches:
            return max(matches, key=lambda path: path.stat().st_mtime)
        time.sleep(0.2)
    raise AssertionError("profiler did not produce kernel_details.csv")


def main() -> None:
    model = ModelNew(*get_init_inputs()).npu().eval()
    inputs = [value.npu() if isinstance(value, torch.Tensor) else value
              for value in get_inputs()]
    with torch.no_grad():
        model(*inputs)
    torch.npu.synchronize()

    if TRACE_DIR.exists():
        shutil.rmtree(TRACE_DIR)
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1
    )
    with torch.no_grad(), torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(TRACE_DIR)),
        experimental_config=experimental_config,
        schedule=torch_npu.profiler.schedule(
            wait=0, warmup=1, active=1, repeat=1, skip_first=0
        ),
    ) as prof:
        for _ in range(2):
            model(*inputs)
            prof.step()
    torch.npu.synchronize()

    with newest_kernel_details(TRACE_DIR).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    qk = [float(row["aicore_time(us)"]) for row in rows
          if row["Name"] == "spa_v17h_qk_f16"][-EXPECTED_QK:]
    av = [float(row["aicore_time(us)"]) for row in rows
          if row["Name"] == "spa_v15_av"][-EXPECTED_AV:]
    assert len(qk) == EXPECTED_QK and len(av) == EXPECTED_AV, (
        f"expected {EXPECTED_QK} QK and {EXPECTED_AV} AV launches; qk={qk}, av={av}"
    )
    total_us = sum(qk) + sum(av)
    assert total_us <= MAX_TOTAL_AIC_US, (
        f"QK+AV AIC total {total_us:.3f} us exceeds {MAX_TOTAL_AIC_US:.1f} us; "
        f"qk={qk}, av={av}"
    )
    print(f"PASS: QK+AV AIC total {total_us:.3f} us; qk={qk}, av={av}")


if __name__ == "__main__":
    main()
