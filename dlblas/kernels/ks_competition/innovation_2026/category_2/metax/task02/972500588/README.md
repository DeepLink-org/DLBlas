# Task02 Indexer - MetaX C500

This checkpoint integrates the complete competition forward path in one native
extension call. Projection and QK matrix products use the vendor MCBLAS API;
RoPE, weighting, causal handling, and top-k selection use MACA CLike kernels.
The timed path does not fall back to PyTorch operators.

The Q projection writes head-major output directly. The QK GEMMs consequently
use contiguous `ldb=64` and `ldc=650` matrices without a full Q transpose.
Top-k uses six causal-range-specialized CLike radix-sort kernels.

## Build and benchmark

```bash
export MACA_PATH=/opt/maca-3.7.2/
export LD_LIBRARY_PATH="$MACA_PATH/mxgpu_llvm/lib:$MACA_PATH/lib:$LD_LIBRARY_PATH"
make
./run.sh
```

Final C500 result with 200 warmups and 500 repeats, reported as the median level
of five independent runs:

```text
PASS accuracy; v0=6.47 ms, v1=1.766 ms, speedup=3.66x
```

The INT64 output passed bitwise comparison for seeds 42, 123 and 7.

## Optimization notes

The default Makefile flags are the measured best configuration. Disabled
research paths remain behind compile-time macros. Notable rejected variants:

- 64-thread, 8-bit radix: `11.305 ms` total.
- 128-thread, 6-bit radix: `2.666 ms` total.
- Shared top-k weight staging: `1.988 ms` total.
- Fused 16x16x16 BF16 WMMA QK/aggregation prototype: `2.336 ms` for that
  kernel alone and 23 mismatched top-k indices, so it is not enabled.
- Four-pass BF16 radix selection was exact after restoring the stable
  candidate-index tie break, but measured `2.061-2.109 ms`; enabling it only
  for the final two stages measured `2.012 ms` with the official script.
- Head-outer score accumulation increased live registers and regressed to
  `2.360 ms`. Per-thread caching of all 16 weights caused a severe spill or
  occupancy regression and was stopped before completing the timing sweep.
- Adaptive positive-only radix sorting was exact but noise-level: thresholds
  3 and 4 measured `1.9408 ms` and `1.9374 ms`, respectively, versus the
  stable `1.9424 ms` checkpoint. It is not enabled without a repeatable gain.
- Four causal QK chunks reduced arithmetic but changed 23 output positions
  and regressed to `3.228 ms` because of the extra MCBLAS launches.
- Corrected head-major pointer-batched QK was exact but measured `3.416 ms`.
  Grouped-batched QK and plain MCBLASLt were exact but tied the default path;
  MCBLASLt with a ReLU epilogue selected a slow kernel and measured
  `3.370 ms`.

The scoped hardware trace attributes approximately `0.826 ms` to the eight
QK GEMMs and `0.664 ms` to top-k. The six top-k stages take roughly 93, 107,
124, 143, 165, and 30 us. Further material improvement therefore requires a
better fused QK/aggregation design, not another launch or radix-width tweak.
