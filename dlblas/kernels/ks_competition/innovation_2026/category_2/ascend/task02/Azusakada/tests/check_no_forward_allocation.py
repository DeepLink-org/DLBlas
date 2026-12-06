#!/usr/bin/env python3
"""Regression check: steady-state Indexer forward must not allocate output."""

import csv
import shutil
import sys
import time
from pathlib import Path

import torch
import torch_npu


TASK_DIR = Path(__file__).resolve().parents[1]
TRACE_DIR = Path("/tmp/indexer_no_alloc_test")
sys.path.insert(0, str(TASK_DIR))

from ModelNew import ModelNew, get_init_inputs, get_inputs  # noqa: E402


def newest_operator_details(root: Path) -> Path:
    deadline = time.time() + 30
    while time.time() < deadline:
        matches = list(root.glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT/operator_details.csv"))
        if matches:
            return max(matches, key=lambda path: path.stat().st_mtime)
        time.sleep(0.2)
    raise AssertionError("profiler did not produce operator_details.csv")


def newest_trace(root: Path) -> Path:
    matches = list(root.glob("*_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json"))
    if not matches:
        raise AssertionError("profiler did not produce trace_view.json")
    return max(matches, key=lambda path: path.stat().st_mtime)


def main() -> None:
    model = ModelNew(*get_init_inputs()).npu().eval()
    inputs = get_inputs()
    with torch.no_grad():
        model(*inputs)
    torch.npu.synchronize()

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
            model(*inputs)
            prof.step()
    torch.npu.synchronize()

    with newest_operator_details(TRACE_DIR).open(newline="", encoding="utf-8-sig") as handle:
        names = [row["Name"] for row in csv.DictReader(handle)]
    forbidden_ops = {
        "aten::empty", "aten::empty_like", "aten::slice", "aten::as_strided", "aten::view"
    }
    hot_path_ops = [name for name in names if name in forbidden_ops]
    assert not hot_path_ops, (
        f"steady-state forward still creates output/views in the hot path: {hot_path_ops}"
    )
    trace = newest_trace(TRACE_DIR).read_text(encoding="utf-8")
    assert "aclrtSynchronizeStream" not in trace, (
        "steady-state forward still blocks the host with aclrtSynchronizeStream"
    )
    print("PASS: allocation/view-free and nonblocking steady-state Indexer forward")


if __name__ == "__main__":
    main()
