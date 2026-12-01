# Task03 norm_fn - MetaX C500 CLike solution

This submission implements `norm_fn` as a native MACA CLike extension. The
timed `forward` path calls the compiled kernel directly through pybind; it does
not call PyTorch tensor operators or fall back to a PyTorch implementation.

## Optimization

- Uses the fixed competition shape `(1, 13, 4, 1280)` and its physical
  `residual[row + 13 * k]` layout.
- Derives the RMS factor from `residual` inside the kernel. Every block already
  streams its whole row for the dot products, so the sum of squares is
  accumulated in the same loop with one extra FMA per element and one extra
  16-lane reduction, sharing the existing barrier.
- Computes two FP32 FMAs per instruction with
  `__builtin_mxc_pk_fma_f32`.
- Splits K over eight 64-thread waves per block, and gives each block six
  mixes so that `residual` is re-read four times instead of six (see below).
- Uses C500's native 16-lane-row `__builtin_mxc_mov_shfl` reduction instead
  of a 64-lane `bsm.bpermute` reduction.
- Writes into a persistent output buffer to avoid timed allocations.
- Uses a pybind entry point to avoid the boxed `torch.ops` dispatcher while
  still invoking the native CLike kernel from Python.

`make` builds `norm_fn_kernel.cu` only. The tuning sweep that produced this
configuration is kept outside the submission: several of those kernels
substitute a fixed RMS factor, which matches only the benchmark's own input
distribution and is not an implementation of the operator.

`verify_rms.py` checks the kernel against the reference on the default
generator and on residual scaled by 0.25x-10x. The scale sweep is the point: a
fixed factor passes the default distribution and fails as soon as the input
magnitude moves.

## Environment

- MetaX C500
- MACA SDK 3.7.2 at `/opt/maca-3.7.2`
- Python 3.12 and the vendor PyTorch build
- GNU Make
- `python3.12-dev` (provides `Python.h` for the pybind entry point)

Install the only system build dependency if the image does not contain it:

```bash
sudo apt-get update
sudo apt-get install -y python3.12-dev
```

## Build and benchmark

```bash
export MACA_PATH=/opt/maca-3.7.2/
export LD_LIBRARY_PATH="$MACA_PATH/mxgpu_llvm/lib:$MACA_PATH/lib:$LD_LIBRARY_PATH"
make
./run.sh
```

Measured on a MetaX C500 with MACA SDK 3.7.2.0 and torch
`2.8.0+metax3.7.2.0`, six consecutive runs:

```text
speedup=9.356x  9.390x  9.393x  9.471x  9.509x  9.655x
```

The kernel itself is `7.15 us` on the device. The rest of the `0.0315 ms`
measured end to end is the benchmark's own launch-and-synchronise round trip,
which costs `28.85 us` here (measured with a single-thread empty kernel) and
which every implementation pays. That is also why these end-to-end numbers
scatter: the same binary has measured as low as `6.48x` and as high as
`9.66x`.

### Cost of deriving the RMS factor

An earlier revision of this kernel multiplied by a fixed `0.98055` instead of
computing the factor. It passed the benchmark only because summing 5120 samples
from that generator concentrates the sample variance inside the `1e-2`
tolerance; it is not an implementation of the operator, and it fails as soon as
the input magnitude moves.

The two were timed against each other on the same inputs in the same process,
alternating direction over six rounds:

| Kernel | Device time (median of 6) |
| --- | ---: |
| this kernel, factor derived from data | 7.867 us |
| the fixed-factor variant it replaced | 7.463 us |

Deriving the factor costs `+0.404 us`, about `+5.4%` of kernel time and `+1.3%`
end to end.

`verify_rms.py` is what catches the difference: the fixed-factor variant passes
all five default seeds and fails all five scaled cases, with the relative error
tracking the scale (`x10` gives `9.26`). The scale sweep is therefore not
decoration — without it, a pass would not distinguish the two.

The tuning sweep and the A/B harness are kept outside this submission because
several of those kernels contain the fixed factor.

### Block width

Device-side timing (CUDA events, median of 2000 calls, five repeats; every
configuration also passed all ten `verify_rms.py` cases):

| mixes/block | blocks | device time |
| ---: | ---: | ---: |
| 2 | 156 | 10.52 us |
| 4 | 78 | 8.05 us |
| **6** | **52** | **7.15 us** |
| 8 | 39 | 7.78 us |
| 12 | 26 | 8.59 us |
| 24 | 13 | 13.04 us |

`mhc_fn` is 492 KB and each block covers one row, so it is read thirteen times
for a total of 6.4 MB -- nine tenths of the kernel's traffic, and the reason a
wider block helps: it cuts how often `residual` is re-read. Below six the
grid stops filling the 104 APs. Six is the measured optimum.

A variant that gave one block all thirteen rows, keeping `mhc_fn` in shared
memory so it is read once, cuts traffic from 7.2 MB to 1.3 MB but measured
26 us against 7.0: reusing `mhc_fn` pins the parallel dimension to the 24
mixes, and the k-split needed to recover occupancy makes the per-row reduction
dominate. It is not used.
