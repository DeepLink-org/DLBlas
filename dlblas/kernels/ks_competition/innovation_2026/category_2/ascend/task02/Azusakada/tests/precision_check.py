#!/usr/bin/env python3
"""Precision detail check for the KS competition operators.

Mirrors the official evaluator's accuracy flow (state-dict copy, device move,
atol=rtol=1e-2) and additionally reports max/mean abs error, NaN counts and
the number of failing elements per output tensor.
"""
import argparse
import sys
from pathlib import Path

import torch

KS_BENCH = Path("/workspace/DLBlas/benchmarks/ks")
sys.path.insert(0, str(KS_BENCH))
from auto_bench import (  # noqa: E402
    as_args, build_case, call_with_context, clone_value, load_ks_module,
    require_attr, set_seed, sync_devices, _detect_target_device,
    _move_to_device,
)


def analyze(v0, v1, atol, rtol, path):
    if isinstance(v0, torch.Tensor) and isinstance(v1, torch.Tensor):
        if v0.shape != v1.shape:
            print(f"{path}: SHAPE MISMATCH {tuple(v0.shape)} vs {tuple(v1.shape)}")
            return 1
        a = v0.detach().float()
        b = v1.detach().float().to(a.device)
        diff = (a - b).abs()
        tol = atol + rtol * a.abs()
        same_nonfinite = (a.isnan() & b.isnan()) | (a == b)
        nonfinite_mismatch = (~a.isfinite() | ~b.isfinite()) & ~same_nonfinite
        fails = ((diff > tol) & a.isfinite() & b.isfinite()) | nonfinite_mismatch
        fail_count = int(fails.sum().item())
        print(f"{path}: dtype={v0.dtype} shape={tuple(v0.shape)} "
              f"max_abs_err={diff.max().item():.6e} "
              f"mean_abs_err={diff.mean().item():.6e} "
              f"nan_ref={int(a.isnan().sum().item())} nan_new={int(b.isnan().sum().item())} "
              f"fail_elems={fail_count}/{diff.numel()} "
              f"(atol={atol}, rtol={rtol})")
        return fail_count
    if isinstance(v0, (tuple, list)) and isinstance(v1, (tuple, list)):
        if len(v0) != len(v1):
            print(f"{path}: LENGTH MISMATCH")
            return 1
        return sum(analyze(x, y, atol, rtol, f"{path}[{i}]")
                   for i, (x, y) in enumerate(zip(v0, v1)))
    if isinstance(v0, dict) and isinstance(v1, dict):
        if v0.keys() != v1.keys():
            print(f"{path}: KEY MISMATCH")
            return 1
        return sum(analyze(v0[k], v1[k], atol, rtol, f"{path}[{k}]")
                   for k in sorted(v0))
    print(f"{path}: value {v0!r} vs {v1!r}")
    return 0 if v0 == v1 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v0_file", type=Path, required=True)
    ap.add_argument("--v1_file", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--atol", type=float, default=1e-2)
    ap.add_argument("--rtol", type=float, default=1e-2)
    args = ap.parse_args()

    model, model_new, v0_inputs, v1_inputs = build_case(
        args.v0_file, args.v1_file, args.seed)
    device = _detect_target_device(model, model_new, v0_inputs, v1_inputs)
    print(f"device={device}")

    model_new.load_state_dict(model.state_dict())
    model = model.to(device)
    model_new = model_new.to(device)
    v0_inputs = _move_to_device(v0_inputs, device)
    v1_inputs = _move_to_device(v1_inputs, device)
    if hasattr(model, "eval"):
        model.eval()
    if hasattr(model_new, "eval"):
        model_new.eval()

    set_seed(args.seed)
    with torch.no_grad():
        o0 = model.forward(*clone_value(v0_inputs))
    sync_devices()
    set_seed(args.seed)
    with torch.no_grad():
        o1 = model_new.forward(*clone_value(v1_inputs))
    sync_devices()

    failures = analyze(o0, o1, args.atol, args.rtol, "output")
    if failures:
        raise SystemExit(f"precision check failed: {failures} mismatched element(s)")
    print("precision check done")


if __name__ == "__main__":
    main()
