#!/usr/bin/env python3
"""Regression checks for the default Runtime Instance capture fast path."""

import os
import sys
from pathlib import Path

import torch


TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR))

from ModelNew import ModelNew, get_init_inputs, get_inputs  # noqa: E402


def main() -> None:
    os.environ.pop("SPA_CAPTURE", None)
    torch.manual_seed(1234)
    model = ModelNew(*get_init_inputs()).npu().eval()
    inputs = [value.npu() for value in get_inputs()]

    with torch.no_grad():
        # First call refreshes the cached duplicate mask, second call captures
        # and executes the RI, and the remaining calls replay it.
        first = model(*inputs).clone()
        captured = model(*inputs).clone()
        replay1 = model(*inputs).clone()
        replay2 = model(*inputs).clone()
    torch.npu.synchronize()

    assert torch.equal(first, captured), "capture-build output differs from normal execution"
    assert torch.equal(first, replay1), "first RI replay differs from normal execution"
    assert torch.equal(first, replay2), "second RI replay differs from normal execution"
    assert bool(torch.isfinite(replay2.float()).all().cpu()), "RI replay produced non-finite output"

    # RI stores addresses and commands, not results: changing data in-place at
    # the captured q address must affect replay and match an uncaptured run.
    inputs[0].mul_(0.5)
    with torch.no_grad():
        mutated_replay = model(*inputs).clone()
        os.environ["SPA_CAPTURE"] = "0"
        mutated_normal = model(*inputs).clone()
    torch.npu.synchronize()
    assert torch.equal(mutated_replay, mutated_normal), "RI replay reused stale output after in-place q update"

    # A new q allocation must not replay a graph captured with the old q
    # address.  Compare the pointer-mismatch path against capture disabled.
    changed_inputs = list(inputs)
    changed_inputs[0] = (inputs[0].float() * 0.5).to(torch.bfloat16)
    with torch.no_grad():
        os.environ.pop("SPA_CAPTURE", None)
        mismatch = model(*changed_inputs).clone()
        os.environ["SPA_CAPTURE"] = "0"
        uncaptured = model(*changed_inputs).clone()
    torch.npu.synchronize()
    assert torch.equal(mismatch, uncaptured), "pointer mismatch incorrectly reused the captured RI"

    print("PASS: RI capture build/replay and pointer-mismatch fallback are bit-exact")


if __name__ == "__main__":
    main()
