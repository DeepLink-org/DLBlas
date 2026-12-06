#!/usr/bin/env python3
"""Profiler regression gate for the cached-mask softmax stage on Ascend 910B."""

import csv
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch_npu


TASK_DIR = Path(__file__).resolve().parents[1]
os.environ["SPA_CAPTURE"] = "0"  # profile the underlying kernel, not RI replay
TRACE_DIR = Path("/tmp/sparse_attn_soft_latency_test")
# The captured default uses one full-batch softmax launch. Gate the aggregate
# AIV work per profiled forward; capture is disabled above for kernel details.
EXPECTED_LAUNCHES = 1
MAX_TOTAL_AIV_US = 350.0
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
        rows = [row for row in csv.DictReader(handle) if row["Name"] == "spa_v17h_soft"]
    assert rows, "profiler did not capture spa_v17h_soft"
    all_times = [float(row["aiv_time(us)"]) for row in rows]
    assert len(all_times) >= EXPECTED_LAUNCHES, (
        f"expected at least {EXPECTED_LAUNCHES} softmax launches, got {len(all_times)}"
    )
    # Depending on profiler schedule boundaries the CSV can retain one warmup
    # launch. The final launch belongs to the active forward.
    times = all_times[-EXPECTED_LAUNCHES:]
    total_us = sum(times)
    assert total_us <= MAX_TOTAL_AIV_US, (
        f"softmax AIV total {total_us:.3f} us exceeds {MAX_TOTAL_AIV_US:.1f} us; "
        f"samples={times}"
    )
    print(f"PASS: softmax AIV total {total_us:.3f} us; samples={times}")


if __name__ == "__main__":
    main()
