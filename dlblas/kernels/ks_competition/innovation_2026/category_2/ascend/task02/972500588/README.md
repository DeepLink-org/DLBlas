# Task02 Indexer - Ascend A2

This solution preserves the reference Model and replaces its dominant index
score and stable causal TopK stages with one fused Ascend C kernel on Ascend
910B4 (`dav-c220`).
The model's two PyTorch linear projections and rotary embedding remain in the
required Python Model path; every evaluated forward executes the custom device
kernel, with no exception fallback.

The mixed AIC/AIV kernel assigns one 16-token tile to each AIC/AIV pair. Cube
loads Q once, walks the causal KV tiles, and computes BF16-rounded QK blocks.
The vector side applies BF16-rounded weights, reduces the 16 heads in FP32,
retains every BF16-rounded causal score in UB, and performs one stable custom
Top-128 after the KV traversal. Sorting scratch reuses an idle reduction
buffer, and transpose/cast scheduling is batched across each eight-token AIV
tile. Source indices are generated once per AIV, the five sorted Top-128 groups
use native multiway `MrgSort4` merges, and expanded BF16 weights are cached
once per token tile. The kernel writes exact INT64 indices directly, so the
former 54 MB FP32 score tensor and separate TopK launch are gone.

## Requirements

- CANN 9.0.0 at `/usr/local/Ascend/cann-9.0.0`
- Python 3.10 or 3.11
- PyTorch and torch-npu 2.7.1
- GNU Make and an AArch64 C++ compiler

## Build

```bash
make all
```

The default target builds only `ks_index_fused_defer_batch.o` and the ACL
launcher. Optional tuning and legacy comparison binaries use
`make experiments`.

## Benchmark

```bash
python tools/auto_bench.py \
  --v0_file references/task02_indexer.py \
  --v1_file ./solution.py \
  --warmup 200 \
  --repeat 500 \
  --atol 0 \
  --rtol 0 \
  --full-traceback
```

The current deferred-TopK build passed exact INT64 index comparison in both
short and official-length runs:

| Run A | Run B | Run C | Run D | Isolated package reproduction |
| ---: | ---: | ---: | ---: | ---: |
| 7.381x | 7.214x | 7.164x | 7.475x | 7.207x |

The INT64 top-k indices also passed bitwise comparison for seeds 42, 123 and 7.

See `VENDOR_REFERENCES.md` for the CANN manuals, production kernel sources,
stage measurements, and rejected variants.

## Originality and attribution

The submitted Ascend C kernel and its integration code were developed for this
competition entry. Huawei manuals, installed headers, and public samples used
as technical references are identified in `VENDOR_REFERENCES.md`; no external
kernel implementation is presented as original work.
