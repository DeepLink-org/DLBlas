#!/usr/bin/env python3
"""Correctness check for the norm_fn kernel against the reference.

Deliberately goes beyond the competition generator: the fixed-constant kernel
this replaces passed the default distribution but fails as soon as the input
scale moves, which is the property that made it unusable. Any implementation
that genuinely computes the RMS factor passes every case below.
"""
import importlib.util
import sys
from pathlib import Path

import torch

REF = Path(__file__).resolve().parents[2] / "references" / "task03_norm_fn.py"


def load_reference():
    spec = importlib.util.spec_from_file_location("t3ref", REF)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import solution

    ref = load_reference()
    model = ref.Model().cuda()
    new = solution.ModelNew().cuda()

    cases = []
    for seed in (0, 1, 42, 123, 7):
        torch.manual_seed(seed)
        cases.append((f"default seed={seed}", solution.get_inputs()))
    # Scale sweeps: the RMS factor must track these, a constant cannot.
    for scale in (0.25, 0.5, 2.0, 4.0, 10.0):
        torch.manual_seed(0)
        residual, fn, _, eps = solution.get_inputs()
        cases.append((f"residual x{scale}",
                      [(residual.float() * scale).bfloat16(), fn, None, eps]))

    worst = 0.0
    failures = 0
    for name, inputs in cases:
        gpu = [t.cuda() if torch.is_tensor(t) else t for t in inputs]
        with torch.no_grad():
            want = model(*gpu)
            got = new(*gpu)
        err = (got.float() - want.float()).abs()
        rel = (err / want.float().abs().clamp(min=1e-12)).max().item()
        ok = torch.allclose(got.float(), want.float(), atol=1e-2, rtol=1e-2)
        worst = max(worst, rel)
        failures += 0 if ok else 1
        print(f"{name:24s} allclose(1e-2)={ok!s:5s} max_rel={rel:.3e}")
    print(f"\n{len(cases) - failures}/{len(cases)} passed, worst max_rel={worst:.3e}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
