# Task03 Sinkhorn - Ascend A2

This solution fuses all ten Sinkhorn rounds into one Ascend C Vector Core
kernel for Ascend 910B4 (`dav-c220`). Thirty-two AIV cores split the 1024 fixed `[4, 4]`
matrices. Each core gathers the 16 matrix positions into contiguous SoA lanes,
keeps them in UB for every normalization round, and writes the final matrices
with no PyTorch fallback. The output is packed back to matrix-major layout by
one vector `Gather`; there are no scalar `GetValue`/`SetValue` operations in
the production path. Repeat/stride vector instructions batch the four row or
column operations while preserving the reference arithmetic order.
`torch_launcher.cpp` retrieves torch-npu's current NPU stream for every call,
so Python `data_ptr()` and ctypes conversions are outside the timed path.

## Requirements

- CANN 9.0.0 at `/usr/local/Ascend/cann-9.0.0`
- Python 3.10 or 3.11
- PyTorch and torch-npu 2.7.1
- GNU Make

## Build

```bash
make all
```

`build.sh` invokes the same Makefile. The compiler target is `dav-c220` and
the production core count is 32.

## Benchmark

Run from the `ascend-a2` directory after setting the CANN and driver runtime
library paths:

```bash
python tools/auto_bench.py \
  --v0_file references/task03_sinkhorn.py \
  --v1_file ./solution.py \
  --warmup 200 \
  --repeat 500 \
  --full-traceback
```

Final 910B4 runs of the current batched 32-core build measured:

| Run A | Run B | Run C | Run D | Isolated package reproduction |
| ---: | ---: | ---: | ---: | ---: |
| 14.785x | 15.774x | 13.639x | 13.756x | 13.901x |

The earlier unbatched device profile reported `17.34 us` for `ks_sinkhorn`;
most remaining end-to-end time is launch and framework overhead.
Correctness passes both official and strict tolerances. See
`VENDOR_REFERENCES.md` for the CANN manuals, fixed-shape mapping, rejected
layouts, and core-count sweep.

## Originality and attribution

The submitted Ascend C kernel and its integration code were developed for this
competition entry. Huawei manuals, installed headers, and public samples used
as technical references are identified in `VENDOR_REFERENCES.md`; no external
kernel implementation is presented as original work.
