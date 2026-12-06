#!/usr/bin/env python3
"""Regression check: steady-state Sinkhorn forward must not allocate output."""

import shutil
import sys
import time
from pathlib import Path

import torch
import torch_npu


TASK_DIR = Path(__file__).resolve().parents[1]
TRACE_DIR = Path("/tmp/sinkhorn_no_alloc_test")
sys.path.insert(0, str(TASK_DIR))

from ModelNew import ModelNew  # noqa: E402


def reference(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    y = x.softmax(-1) + eps
    y = y / (y.sum(-2, keepdim=True) + eps)
    for _ in range(9):
        y = y / (y.sum(-1, keepdim=True) + eps)
        y = y / (y.sum(-2, keepdim=True) + eps)
    return y


def newest_operator_details(root: Path) -> Path:
    deadline = time.time() + 30
    while time.time() < deadline:
        matches = list(root.glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT/operator_details.csv"))
        if matches:
            return max(matches, key=lambda path: path.stat().st_mtime)
        time.sleep(0.2)
    raise AssertionError("profiler did not produce operator_details.csv")


def main() -> None:
    torch.manual_seed(1234)
    model = ModelNew().npu().eval()
    x0 = torch.randn(1, 1024, 4, 4, device="npu")
    x1 = torch.randn(1, 1024, 4, 4, device="npu")

    with torch.no_grad():
        y0 = model(x0).clone()
        y1 = model(x1).clone()
        ref0 = reference(x0)
        ref1 = reference(x1)
    torch.npu.synchronize()
    torch.testing.assert_close(y0, ref0, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(y1, ref1, atol=1e-2, rtol=1e-2)

    if TRACE_DIR.exists():
        shutil.rmtree(TRACE_DIR)
    experimental_config = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1
    )
    with torch.no_grad(), torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(TRACE_DIR)),
        experimental_config=experimental_config,
        schedule=torch_npu.profiler.schedule(
            wait=0, warmup=1, active=1, repeat=1, skip_first=0
        ),
    ) as prof:
        for _ in range(2):
            model(x0)
            prof.step()
    torch.npu.synchronize()

    details = newest_operator_details(TRACE_DIR).read_text(encoding="utf-8")
    assert "aten::empty_like" not in details, (
        "steady-state forward still calls aten::empty_like; output allocation remains in the hot path"
    )
    print("PASS: consecutive-input precision and allocation-free steady-state forward")


if __name__ == "__main__":
    main()
