#!/usr/bin/env python3
"""Fixed-910B regression gate for the fused Sinkhorn device kernel."""

import csv
import shutil
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu


TASK_DIR = Path(__file__).resolve().parents[1]
TRACE_DIR = Path("/tmp/sinkhorn_kernel_latency_test")
MAX_MEAN_US = 42.0
sys.path.insert(0, str(TASK_DIR))

from ModelNew import ModelNew  # noqa: E402


def newest_kernel_details(root: Path) -> Path:
    deadline = time.time() + 30
    while time.time() < deadline:
        matches = list(root.glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv"))
        if matches:
            return max(matches, key=lambda path: path.stat().st_mtime)
        time.sleep(0.2)
    raise AssertionError("profiler did not produce kernel_details.csv")


def main() -> None:
    model = ModelNew().npu().eval()
    x = torch.randn(1, 1024, 4, 4, device="npu")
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
            wait=0, warmup=5, active=5, repeat=1, skip_first=0
        ),
    ) as prof:
        for _ in range(10):
            model(x)
            prof.step()
    torch.npu.synchronize()

    with newest_kernel_details(TRACE_DIR).open(newline="", encoding="utf-8-sig") as handle:
        durations = [
            float(row["Duration(us)"])
            for row in csv.DictReader(handle)
            if row["Name"] == "sinkhorn_v3"
        ]
    assert len(durations) == 5, f"expected 5 active kernels, found {len(durations)}"
    mean_us = statistics.mean(durations)
    assert mean_us <= MAX_MEAN_US, (
        f"sinkhorn_v3 mean {mean_us:.3f} us exceeds {MAX_MEAN_US:.1f} us target"
    )
    print(f"PASS: sinkhorn_v3 mean={mean_us:.3f} us <= {MAX_MEAN_US:.1f} us")


if __name__ == "__main__":
    main()
