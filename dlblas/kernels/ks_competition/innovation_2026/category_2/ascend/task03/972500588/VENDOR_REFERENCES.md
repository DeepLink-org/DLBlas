# Ascend A2 vendor references

Target verified on 2026-08-20:

- Device: Ascend 910B3 (Atlas A2 family)
- CANN: 9.0.0
- Ascend C target: `dav-c220`

## Official sources

1. Huawei CANN 9.0.X, Ascend C API index:
   <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0003.html>
   - `Exp`: `atlasascendc_api_07_0025.html`
   - `Div`: `atlasascendc_api_07_0038.html`
   - `WholeReduceMax`: `atlasascendc_api_07_0079.html`
   - `WholeReduceSum`: `atlasascendc_api_07_0081.html`
   - `Brcb`: `atlasascendc_api_07_0836.html`
   - `DataCopyPad`: `atlasascendc_api_07_0265.html`
   - `Gather`: `atlasascendc_api_07_0092.html`
2. Huawei CANN 9.0.X, Ascend C performance best practices:
   <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0010.html>
   - 32-byte UB alignment and vector repeat/stride rules
   - strided copy instead of scalar copy loops
   - low-latency reduction selection
   - UB bank-conflict model for NPU architecture 220x
3. Huawei `cann-ops-adv`, production MoE gating TopK softmax:
   `src/transformer/moe_gating_top_k_softmax_v2/`
   `moe_gating_top_k_softmax_v2_perf.h`
   - `WholeReduceMax`/`WholeReduceSum` over padded rows
   - `Brcb` of compact row reductions
   - row-strided `Sub`, `Exp`, and `Div`
4. Installed CANN 9.0.0 implementation headers:
   - `asc/impl/adv_api/detail/activation/softmax/membase/v220/`
   - `basic_api/interface/kernel_operator_vec_reduce_intf.h`
   - `basic_api/interface/kernel_operator_data_copy_intf.h`
   - `basic_api/interface/kernel_operator_vec_gather_intf.h`
   - `basic_api/interface/kernel_operator_vec_scatter_intf.h`
5. Installed torch-npu 2.7.1 public stream header:
   - `torch_npu/csrc/core/npu/NPUStream.h`
   - `c10_npu::getCurrentNPUStream()` supplies the active stream to the
     regular PyTorch C++ extension on each forward call.

## Mapping to the fixed competition shape

The input is 1024 independent FP32 matrices of shape `[4, 4]`. A four-element
row is only 16 bytes, while A2 vector operands and repeat strides are based on
32-byte UB blocks. The selected kernel avoids a short-axis reduction entirely:

1. Each core copies its contiguous matrices to UB.
2. Sixteen documented `Gather` calls form one aligned SoA lane for every
   fixed `(row, column)` position. Offsets are byte-addressed, as required by
   the CANN API.
3. Row max/sum and column sum are expressed as three ordinary elementwise
   `Max` or `Add` instructions across matrices. `Sub`, `Exp`, `Adds`, and
   `Div` then operate on contiguous lanes.
4. All ten rounds remain in UB. Only the final AoS packing and GM write occur
   after the iterations.
5. Production creates vector indices `p = 0..elementCount-1`, derives
   `matrix = p >> 4` and `lane = p - (matrix << 4)`, and forms the documented
   byte offset `(lane * laneStride + matrix) << 2`. One `Gather` then packs all
   valid SoA lanes back to contiguous `[matrix, 4, 4]` order.
6. The four row or column operations are issued with documented repeat/stride
   parameters. Row reductions advance source lanes by 16 FP32 blocks and
   compact destinations by four blocks; row division reuses one denominator
   lane with zero source-1 repeat stride. Column operations use four-block
   lane strides, while column division advances rows by 16 blocks. The
   arithmetic dependency and rounding order for every matrix element are
   unchanged.

This mapping turns every arithmetic instruction into a contiguous vector over
25 or 26 independent matrices and removes every scalar operation from the
ten-round hot loop. The arithmetic order remains softmax-plus-epsilon, column
normalization, then nine row/column normalization iterations.

## Rejected layouts

- The upstream work-buffer implementation performs `GetValue`/`SetValue`
  around every four-element reduction. It passed correctness but measured
  about `0.551 ms` in the official harness.
- A 32-byte padded-row implementation used repeated short-axis
  `WholeReduceMax`/`WholeReduceSum` followed by `Brcb`. On `dav-c220`, results
  ceased to map one-to-one at the eight-result packing boundary. It was
  rejected on correctness before performance measurement.
- Extending a row to 32 FP32 values via `DataCopyPad.rightPadding=28` raised
  device error `507035`: `DataCopyPad` pads a transfer to its legal block
  boundary; it is not an arbitrary 128-byte layout-expansion operation.
- Level-2 `Scatter` was tested for the final SoA-to-AoS conversion, but the
  result contained unwritten and overwritten regions under this standalone
  shared-kernel launch.
- A one-time scalar `GetValue`/`SetValue` pack passed and was retained during
  early tuning, but it serialized the tail of the kernel. The final
  vector-index construction plus `Gather` is exact and removes that scalar
  path entirely.
- Passing a precomputed 512-element pack-offset tensor removed seven per-core
  vector instructions and remained bitwise exact, but a 5000-repeat
  direction-alternating A/B measured `0.030160` versus `0.030220 ms`. The
  `0.20%` difference is noise, so production keeps the self-contained kernel.

## Measured validation

All core-count variants produced bit-identical outputs. A same-process sweep
with 50 warmups and 300 repeats measured:

| AIV cores | Median kernel call |
| ---: | ---: |
| 16 | `0.05019 ms` |
| 24 | `0.04790 ms` |
| 32 | `0.04310 ms` |
| 40 | `0.04405 ms` |

That sweep applied to the earlier one-instruction-per-lane implementation.
After batching row and column operations, a 2000-repeat 32-versus-40 A/B
measured `0.066180` versus `0.067730 ms`; a 5000-repeat confirmation measured
`0.063395` versus `0.067535 ms`. Production therefore uses 32 AIV cores.

The batched 40-core kernel was bit-identical and measured `0.064275 ms`
versus `0.071090 ms` for the unbatched kernel in a 2000-repeat same-process
comparison (`9.59%` faster). All core-count comparisons were also bitwise
exact.

Official competition runs with `warmup=200`, `repeat=500` passed for the
current batched 32-core build:

| Run | PyTorch reference | Ascend C solution | Speedup |
| ---: | ---: | ---: | ---: |
| official tolerance | `1.313000-1.326190 ms` | `0.088235-0.089790 ms` | `14.770-14.881x` |
| `atol=1e-5`, `rtol=1e-5` | `1.237695-1.321375 ms` | `0.089105-0.094040 ms` | `13.890-14.051x` |

The `17.34 us` device task measurement belongs to the earlier unbatched
kernel. The selected regular torch-npu C++ launcher measured `0.031720 ms`
versus `0.064350 ms` for ctypes, with exact output. A permanently bound-stream
probe reached `0.028960 ms` but was rejected because it would not preserve
current-stream semantics. Two independent model instances on two NPU streams
passed strict comparison with maximum errors below `1.8e-7`.
