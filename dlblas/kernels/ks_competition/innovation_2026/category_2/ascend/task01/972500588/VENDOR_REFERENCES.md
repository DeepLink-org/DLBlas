# Ascend A2 vendor references

Target verified on 2026-08-20:

- Device: Ascend 910B3 (Atlas A2 family)
- CANN: 9.0.0
- AscendC compiler target: `dav-c220`

## Official sources

1. Huawei CANN 9.0.X, Ascend C operator development guide
   - <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_map_10_0002.html>
2. Huawei CANN 9.0.X, Ascend C API index
   - <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0003.html>
   - `Cast`: `atlasascendc_api_07_0073.html`
   - `Exp`: `atlasascendc_api_07_0025.html`
   - `Div`: `atlasascendc_api_07_0038.html`
   - `WholeReduceMax`: `atlasascendc_api_07_0079.html`
   - `WholeReduceSum`: `atlasascendc_api_07_0081.html`
   - `ExpSub`: `atlasascendc_api_07_00254.html`
   - `CreateVecIndex`: `atlasascendc_api_07_0090.html`
   - `Gather`: `atlasascendc_api_07_0092.html`
   - `DataCopy`: `atlasascendc_api_07_0101.html`
   - basic `Transpose`: `atlasascendc_api_07_0199.html`
   - `Mmad`: `atlasascendc_api_07_0249.html`
   - `Fixpipe`: `atlasascendc_api_07_0251.html`
   - `SoftmaxFlashV2`: `atlasascendc_api_07_0758.html`
   - high-level `Transpose`: `atlasascendc_api_07_0865.html`
3. Huawei Ascend Samples, `20_mmad_kernellaunch`
   - Overview and A2 support statement:
     <https://gitee.com/ascend/samples/tree/master/operator/ascendc/0_introduction/20_mmad_kernellaunch>
   - Cube-only MMAD implementation:
     <https://gitee.com/ascend/samples/blob/master/operator/ascendc/0_introduction/20_mmad_kernellaunch/MmadInvocation/mmad_custom_cube_only.h>
   - Kernel entry:
     <https://gitee.com/ascend/samples/blob/master/operator/ascendc/0_introduction/20_mmad_kernellaunch/MmadInvocation/mmad_custom.cpp>
   - Bare mixed AIC/AIV launch and cross-core synchronization:
     <https://gitee.com/ascend/samples/tree/master/operator/ascendc/0_introduction/22_baremix_kernellaunch/BareMixInvocation>
   - Pipelined group matmul with mode-2 cross-core flags:
     <https://gitee.com/ascend/samples/blob/master/operator/ascendc/4_best_practices/6_group_matmul/KernelLaunch/quant_group_matmul_custom.cpp>
4. Huawei Ascend Samples, ACLRT kernel invocation
   - <https://gitee.com/ascend/samples/blob/master/operator/ascendc/0_introduction/3_add_kernellaunch/AddKernelInvocationAcl/main.cpp>
5. Huawei CANN 9.0.X Runtime API, kernel loading and execution
   - Concepts and call flow:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1830.html>
   - System-managed argument initialization, `aclrtKernelArgsInit`:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1831.html>
   - User-managed argument initialization, `aclrtKernelArgsInitByUserMem`:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1832.html>
   - Argument-memory size, `aclrtKernelArgsGetMemSize`:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1833.html>
   - Handle-memory size, `aclrtKernelArgsGetHandleMemSize`:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1834.html>
   - Append/update/finalize:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1835.html>
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1838.html>
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1839.html>
   - Asynchronous launch, `aclrtLaunchKernelWithConfig`:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_1793.html>
   - General kernel loading and execution guide:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/runtimeapi/aclcppdevg_03_0145.html>
6. Huawei `cann-ops-adv`, production FlashAttentionScore implementation
   - <https://gitee.com/ascend/cann-ops-adv/tree/master/src/transformer/flash_attention_score>
   - This is the reference for A2 MTE/vector event synchronization and
   `SoftmaxFlashV2` usage. It is not copied into the submission.
7. Huawei CANN 9.0.X, Ascend C performance best practices
   - Optimization checklist:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0010.html>
   - Core count and AIC/AIV kernel type:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00012.html>
   - Double buffering:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0033.html>
   - Large-copy recommendation:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0013.html>
   - 512-byte GM alignment on Atlas A2:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0014.html>
   - Strided `DataCopy` instead of scalar copy loops:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0015.html>
   - Avoiding concurrent access to one 512-byte GM region:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00013.html>
   - L2 cache mode selection:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00014.html>
   - UB bank-conflict model for NPU architecture 220x:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0025.html>
   - Low-latency reduction choices:
     <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_0031.html>
8. Huawei CANN 9.0.X, operator profiler
   - `msprof op` exposes `PipeUtilization`, `Memory`, `MemoryL0`,
     `L2Cache`, `ResourceConflictRatio`, `Roofline`, and `Source` metrics on
     the installed CANN 9.0.0 target.

Source revisions inspected on 2026-08-20:

- `ascend/cann-ops-adv`: `e0f6933182bcc757ebcde538fbd635bbc7deadfb`
- `ascend/samples`: `6511a5f4a45a1f68bd5e617989e68560f2f35cd6`

The fixed-size vector softmax follows the instruction sequence and strides in:

- `src/transformer/moe_gating_top_k_softmax_v2/`
  `moe_gating_top_k_softmax_v2_perf.h`
  - `ReduceMaxFP32Perf`: `WholeReduceMax(..., colBytesAlign, rows, 1, 1,
    colBytesAlign / 8)`
  - `SubInlineBrcFP32Perf`: `Brcb` followed by row-strided `Sub`
  - `ReduceSumFP32Perf`: the corresponding `WholeReduceSum`
  - `DivInlineBrcFP32Perf`: `Brcb` followed by row-strided `Div`

The AIV-only entry declaration follows:

- `operator/ascendc/0_introduction/25_simple_add/add_custom.asc`
  - plain `__global__ __aicore__` entry
  - `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` inside the entry

## Rules taken from the manuals

- `Gather.srcOffset` is byte-addressed relative to the source UB base.
- Every LocalTensor address passed to a Vector instruction must satisfy the
  documented 32-byte alignment rule. Individual values inside an aligned
  block are updated with scalar `LocalTensor::SetValue`; an unaligned
  `Duplicate`/`Copy` destination is invalid.
- GM-to-UB data consumed by vector instructions requires an `MTE2_V` event;
  UB vector results written to GM require a `V_MTE3` event.
- Basic A2 `Transpose` uses the 16x16 B16 path. Wider or FP32 layout changes
  must use a documented high-level transpose mode or explicit tiled copies.
- A2 Cube input/output layout conversion follows the documented
  `ND -> NZ -> ZZ/ZN -> L0C -> ND` path.
- On Atlas A2, GM-to-local transfers reach their best bandwidth region at
  roughly 16 KiB or more per transfer, and 512-byte-aligned GM addresses are
  preferred. Task01's score tensor is 8 KiB per token, so a two-token AIV
  tile is the first tile that reaches the documented transfer size.
- MTE2, MTE3, and Scalar GM requests are handled at 512-byte granularity.
  Concurrent cores accessing one such region serialize; token assignment
  and small top-k loads must therefore be checked with the profiler rather
  than inferred from element counts alone.
- NPU architecture 220x has a 192 KiB UB split into 16 bank groups, each
  containing three 4 KiB banks. UB allocation and operand offsets must be
  checked for bank conflicts when multiple Vector operands are active.
- The installed CANN 9.0 `kernel_utils_constants.h` and
  `matmul_config_utils.h` define the 2201/A2 local capacities used by the
  compiler as 512 KiB L1, 64 KiB each for L0A and L0B, and 128 KiB L0C.
  Queue depth must be sized per memory position; a uniform depth can compile
  but still exceed the physical L0 range at execution time.
- `WholeReduceMax` and `WholeReduceSum` accept at most 255 repeats. Larger
  token tiles must split row operations into legal repeat groups.
- On Atlas A2, `Exp`, `Div`, `WholeReduceMax`, and `WholeReduceSum` support
  `half` and `float`, but not `bfloat16_t`. `Cast` table 6 permits
  `float -> half`, `half -> float`, and `float -> bfloat16_t`; it does not
  permit `half -> bfloat16_t`, so that conversion requires an FP32 bridge.
- `ExpSub` appears in the public CANN 9.0 headers, but its product-support
  table explicitly excludes Atlas A2 and only enables Atlas 350. It must not
  be used as an A2 fused replacement for `Sub` followed by `Exp`.
- `SoftmaxFlashV2` supports Atlas A2, but its documented FP32 basic-block fast
  path requires a last axis of at least 64 and a multiple of 64. Task01's
  dense score row has length 32 and also requires multiplicity weighting, so
  the production FlashAttention call pattern is not directly applicable.
- A2 `FixpipeParamsV220::quantPre = QuantMode_t::F322F16` is the documented
  CO1 FP32 to GM FP16 conversion. It is retained only in the isolated,
  non-default experiment described below.
- The installed CANN 9.0 `kernel_operator_vec_brcb_intf.h` defines one `Brcb`
  repeat as fetching exactly eight b16/b32 scalars and broadcasting each to a
  32-byte block. The repeat count remains `rows / 8` for both FP16 and FP32;
  it must not be inferred from the number of elements in a destination block.

## Rejected documented FP16 score experiment

An isolated `SCORE_FP16=1` variant used only documented A2 paths:

1. score `Fixpipe` with `QuantMode_t::F322F16`;
2. FP16 `Muls`, `WholeReduceMax`, `Exp`, `WholeReduceSum`, and `Div`;
3. the required `half -> float -> bfloat16_t` bridge for the output-MMAD
   weights, because A2 Cast table 6 does not support a direct
   `half -> bfloat16_t` conversion.

The repeated-index/random-sink/all-invalid probe passed with
`max_abs_diff=0.015625`, `mean_abs_diff=0.0005164444`, and an exactly zero
all-invalid row. A same-process launch comparison with 100 warmups and 500
repeats measured FP32 at `0.631705 ms` and FP16 at `0.643399 ms`; FP16 was
about 1.85% slower. The extra conversion chain cancels the smaller score
workspace and wider FP16 vector operations, so the submitted kernel remains
FP32 for score accumulation and softmax.
- Huawei's optimization flow uses `msprof op` pipeline, memory, L2, and
  resource-conflict metrics to identify the limiting pipeline before
  changing tiling or instruction selection.
- For `KERNEL_TYPE_MIX_AIC_1_2`, each AIV maps its block index back to the
  paired AIC with `GetBlockIdx() / GetTaskRation()` and distinguishes the two
  vector sub-blocks with `GetSubBlockIdx()`. Huawei's group-matmul sample uses
  `CrossCoreSetFlag<2, ...>` for group synchronization: the AIC sends once to
  both paired AIVs, and their mode-2 completion is consumed by one AIC wait.
  The same sample queues multiple notifications on fixed flag IDs while
  pipelining tiles.

## Applied mapping for selected-score softmax

The score tensor for one token is FP32 ND `[64, 32]`. `Gather` is invoked once
per head with an aligned row destination, a byte offset tensor derived from the
16 indices, and `srcBaseAddr = head * 32 * sizeof(float)`. This directly forms
the first 16 columns of an aligned FP32 `[64, 32]` logits tensor; no transpose
API is involved.

The sink is installed at column 16. Columns 17 through 31 contain the finite
FP32 minimum value, which behaves as negative infinity for the subsequent
exponential. The per-row softmax is the same fixed-shape sequence used by the
official MoE top-k softmax implementation:

1. `WholeReduceMax`, mask 32, 64 repeats, source repeat stride 4 blocks.
2. `Brcb` the 64 row maxima into one FP32 block per row.
3. Row-strided `Sub`, then contiguous `Exp`.
4. `WholeReduceSum` with the same row geometry.
5. `Brcb` the sums and row-strided `Div`.

The first 16 columns are cast with the documented FP32-to-BF16
`RoundMode::CAST_ROUND` path. The sink therefore contributes to the softmax
denominator but is not emitted as an attention weight.

## Applied mapping for the score GEMM

The official Cube-only sample defines the A2 path as:

1. GM ND to L1 NZ via `Nd2NzParams` and `DataCopy`.
2. L1 NZ to L0A ZZ / L0B ZN via `LoadData`.
3. BF16 matrix multiplication with FP32 accumulation via `Mmad`.
4. L0C to GM ND via `FixpipeParamsV220` and `Fixpipe`.

Task01 substitutes the competition dimensions into that path:

| Parameter | Value |
| --- | ---: |
| M (heads) | 64 |
| N (KV positions) | 32 |
| K (head dimension) | 128 |
| A `Nd2NzParams.nValue/dValue` | 64 / 128 |
| B `Nd2NzParams.nValue/dValue` | 128 / 32 |
| A `LoadData.repeatTimes/srcStride` | 8 / 4 |
| B `LoadData.repeatTimes/srcStride` | 2 / 8 |
| `Fixpipe.nSize/mSize` | 32 / 64 |
| `Fixpipe.srcStride/dstStride` | 64 / 32 |

The ACLRT launch sequence follows the official invocation sample:

`aclrtBinaryLoadFromFile` -> `aclrtBinaryGetFunction` ->
`aclrtKernelArgsInit` -> `aclrtKernelArgsAppend` ->
`aclrtKernelArgsFinalize` -> `aclrtLaunchKernelWithConfig`.

The runtime guide defines `aclrtLaunchKernelWithConfig` as asynchronous. The
official ACL kernel invocation sample constructs a parameter list with
`Init -> Append -> Finalize` for its launch. On this CANN 9.0.0 target, both
launching the same finalized list twice and trying to refresh it with
`ParaUpdate -> Finalize` made the second AIV task consume invalid runtime
state. Repeating the sample's complete parameter-list construction for each
launch passed the repeated AIV probe. `acl_launcher.cpp` keeps that exact
sequence but performs all eight `Append` calls and the launch behind one
Python-to-C call, reducing host FFI overhead without changing device
execution.

The final Python boundary is a regular PyTorch C++ extension. It uses the
installed public torch-npu header
`torch_npu/csrc/core/npu/NPUStream.h` and
`c10_npu::getCurrentNPUStream()` for every forward call; it does not cache a
stream or bypass the ACL argument sequence. Direction-swapped same-process A/B
measured `0.622760 ms` for this path versus `0.662510 ms` for Python ctypes,
with bitwise-identical custom-kernel output. A direct Bisheng host-stub launch
was also exact but measured `0.624315 ms` versus `0.623911 ms` for the selected
C++ ACL path, so it was rejected as noise.

The CANN 9.0 user-managed argument API has a distinct, documented memory
layout:

1. Sum the sizes of the explicit kernel parameters after aligning every
   parameter to 8 bytes. For this submission every parameter is one 8-byte
   device pointer.
2. Pass that sum to `aclrtKernelArgsGetMemSize`; the returned
   `actualArgsSize` covers the complete launch argument area, including
   Runtime-managed internal data.
3. Obtain the opaque handle storage size from
   `aclrtKernelArgsGetHandleMemSize`.
4. Keep both Host allocations alive and initialize them with
   `aclrtKernelArgsInitByUserMem`.
5. The programming guide explicitly permits `ParaUpdate` after `Finalize`,
   provided `Finalize` is called again before the next launch.

The installed target header
`/usr/local/Ascend/cann-9.0.0/aarch64-linux/include/acl/acl_rt.h` was checked
against those pages. In particular, `aclrtKernelArgsInitByUserMem` receives
the caller-allocated handle storage as an `aclrtArgsHandle` value, not as an
output pointer.

An isolated user-managed probe was rejected by CANN 9.0.0 before launch. The
fatbin's `__CCE_KernelArgSize` section records a 32-byte explicit argument
area, and `.ascend.meta` records four parameters, but Runtime initialized the
user-managed handle with zero allowed user parameters. The first `Append`
returned `107000`, and the Runtime log stated `max user para num is 0`.
Because neither the public manual nor the official sample provides a working
`InitByUserMem` example for a standalone fatbin, this path is not used by
`solution.py`.

The older five-argument `aclrtLaunchKernel` API was also checked against the
installed CANN 9.0.0 `acl_rt.h`. Its public contract names `argsData` and
`argsSize`, but does not document the argument-area ABI required by a
Bisheng-produced standalone fatbin. Passing the eight 8-byte device pointers
as a packed 64-byte array allowed the asynchronous launch call itself to
return successfully, but the kernel subsequently raised AIC error `507015`
while `Fixpipe` accessed its destination. The direct packed-pointer path is
therefore invalid for this binary. The submitted path retains the documented
system-managed `Init -> Append -> Finalize -> LaunchKernelWithConfig`
sequence used by Huawei's invocation sample.

## Applied mapping for multiplicity-weighted dense softmax

For a top-k index appearing `c` times, all `c` selected logits are identical.
Their denominator and output contributions can therefore be combined as
`c * exp(score)`. The optimized AIV stage builds one FP32 multiplicity vector
of length 32, computes a stable exponential over the already available dense
scores, and multiplies every head row by that vector. The sink exponential is
then added to each row denominator.

The row broadcast follows `VecAddMat`/`MatDivVec` in the pinned
`incre_flash_attention/ifa_public_define.h`: the 32-element source vector uses
`src1RepStride = 0`, while the `[64, 32]` source and destination use a repeat
stride of four FP32 blocks. This removes selected-score `Gather`, all layout
transposes, and the FP16 duplicate-index scatter from the previous stage.

## Measured validation

On the target 910B3, the score kernel result against an FP32-accumulating
`torch.bmm` reference has:

- maximum absolute error: `1.52587890625e-05`
- mean absolute error: `3.3977747193603136e-07`

The multiplicity-weighted dense stage was tested with repeated indices and an
all-`-1` row:

- maximum absolute error against the BF16 dense-weight reference:
  `0.0009765625`
- mean absolute error: `1.6964398774632627e-09`
- all-invalid output: exactly zero

Synchronized stage timing with identical system-managed launch overhead:

| AIV implementation | Median time |
| --- | ---: |
| transpose/scatter `weights_dense` | `2.013615 ms` |
| multiplicity `weights_count` | `0.938810 ms` |

Application-replay `msprof op` data for the original two-slot fused mixed
kernel measured `841.44 us`. Representative per-core results were:

- AIC total: `851-864 us`; wait on AIV flag 3: `642-650 us`.
- AIV total: `850-863 us`; wait on AIC flag 5: `432-474 us`.
- AIC MTE2: about `340 us`; AIC Fixpipe: `238-256 us`.
- AIV Vector: about `448 us`.

This identified fine-grained cross-core synchronization as the dominant
limit. The same mode-2 flag queueing pattern used by Huawei's production
group-matmul sample permits multiple in-flight tiles. A Makefile sweep of
pipeline depths 2, 3, 4, 5, 6, 7, and 8 selected depth 6 using the official
benchmark. Every depth passed the same accuracy and all-invalid-row checks.

The rebuilt depth sweep against depth 6, using identical outputs and
same-process alternating launches, measured:

| Pipeline depth | Time relative to depth 6 |
| ---: | ---: |
| 2 | `31.5%` slower |
| 3 | `5.9%` slower |
| 4 | about `0.5%` slower |
| 5 | about `0.25%` slower |
| 7 | about `0.3%` slower |
| 8 | about `0.2%` faster, within noise |

Depths 4 through 8 are a performance plateau, so depth 6 remains the stable
production choice. Two documented AIV prefetch schedules were exact but both
measured about `33-34%` slower. A vector histogram for top-k multiplicities
was also exact but measured `0.765815 ms` versus `0.623830 ms` for scalar
counts, or `22.8%` slower. Neither experiment is enabled in production.

Before applying explicit L2 cache modes, the selected depth-6 `msprof op` run
measured `646.5 us` at `1800 MHz`.
Representative per-core pipeline totals were:

- AIC total `631-636 us`, Cube about `87.7 us`, MTE2 `456-465 us`, Fixpipe
  `285-295 us`, and flag-3 wait `198-211 us`.
- AIV total `630-633 us`, Vector about `449 us`, MTE2 `147-170 us`, MTE3
  `61-77 us`, and flag-5 wait `54-79 us`.
- The reported AIV vector conflict ratio was about `9.9%`; the AIV MTE3 wait
  ratio was about `66%`.

## Applied L2 cache-mode optimization

Huawei's A2 memory-access guide recommends disabling L2 allocation for
one-pass streams so that they do not evict repeatedly accessed data. Task01
therefore marks only the large, one-pass `q` input and final `output` as
`CACHE_MODE_DISABLE`. The small KV tensors and the AIC-to-AIV score/weight
workspaces remain in the normal cache mode because they are reused or
immediately consumed by another core type.

The same change binds the full GM tensors once in `Init` and uses documented
GlobalTensor offsets per tile instead of resetting their bases in every
iteration. A same-process, alternating 200-warmup/500-repeat comparison was
bit-identical and measured `0.662530 ms` with the cache modes versus
`0.695965 ms` without them.

Matched `msprof op` runs showed the expected memory-path effect:

| Representative per-core metric | Normal L2 | Stream bypass |
| --- | ---: | ---: |
| AIC L2 write miss-allocate count | `34177` | `384` |
| AIC MTE2 time | `417.78 us` | `350.86 us` |
| AIC Fixpipe time | `251.53 us` | `193.57 us` |
| AIV MTE2 time | `141.76 us` | `94.78 us` |

The stream-bypass profile measured `600.64 us`; a matched normal-L2 profile
measured `620.20 us`. The earlier `646.5 us` profile is retained above as the
pre-optimization baseline from a separate run.

The pipeline-depth sweep was rebuilt after enabling the L2 modes. Alternating
100-warmup/300-repeat comparisons against depth 6 remained bit-identical:
depth 2 was `26.7%` slower, while depths 3, 4, 5, 7, and 8 were all within
`0.5%` of depth 6. The cache change therefore widens the performance plateau
but does not justify changing the stable production depth.

Three further documented vector paths were rejected:

- Replacing 4096 FP32 `vdiv` elements with 128 `vrec` elements followed by
  4096 `vmul` elements passed accuracy, but measured `0.663335 ms` versus
  `0.662480 ms` for direct division.
- Using A2 `vmadd` to fuse score scaling and row-max subtraction was
  bit-identical, but measured `0.660565 ms` versus `0.661055 ms`, a `0.07%`
  difference inside the noise floor.
- Staging independent sink-exp and score-exp instructions across two fewer
  explicit Vector barriers was bit-identical, but measured `0.662910 ms`
  versus `0.662630 ms`.

Three later floor scans were also rejected. Prefetching the next 64 KiB Q
tile into a dedicated A1 queue before the current output stage was
bit-identical but measured `0.663601` versus `0.663770 ms`, only `0.026%`
inside noise. Doubling the cross-core tile to eight tokens, while retaining
legal four-token MMAD and two-token vector subtiles, was exact but `4.93%`
slower (`0.692265` versus `0.659725 ms`) because the split MMAD/Fixpipe cost
exceeded the saved flags. Finally, 512/1024/2048/4096-byte UB padding was
swept against the documented 220x bank model. Only 2048 bytes showed a small
initial gain; two 1000-repeat direction-swapped tests reduced it to
`0.01-0.12%`, so production keeps the unpadded allocation.

The installed `dav-c220` headers confirm that `ExpConfig` precision modes are
not available on A2, and that FP32-to-FP32 Fixpipe requires `NoQuant`; neither
API provides another legal fast mode for this kernel. `msprof op` Source
replay could not reconstruct this mixed kernel's ACLRT argument list, so all
accepted changes remain gated by PipeUtilization, Memory, L2Cache, official
accuracy, and same-process timing rather than unavailable source replay data.

Official competition command (`warmup=200`, `repeat=500`) for the selected
depth-6 kernel and torch-npu C++ ACL launcher:

| Implementation | Median time |
| --- | ---: |
| PyTorch reference | `7.991361 ms` |
| Ascend C solution | `0.663180 ms` |
| Speedup | `12.050x` |

An independent forced rebuild and repeat of the same official command measured
`7.966675 ms`, `0.662505 ms`, and `12.025x`. Both runs passed. Two independent
model instances were also launched with different inputs on two NPU streams;
both passed the official tolerance, confirming that the launcher uses the
active torch-npu stream rather than a cached default stream.

These values are probe results, not vendor guarantees. The competition's
`tools/auto_bench.py` remains the only final correctness and performance gate.

## Final log-multiplicity formulation

The selected production kernel replaces `count * exp(score)` with the
mathematically equivalent `exp(score + log(count))`. A documented
`FusedMulAdd` forms `score * softmax_scale + log(count)` in one vector pass,
which removes the former full-tile scale and post-exponential multiplicity
multiplies. Counts are positive integers for valid gathered positions; invalid
positions remain explicitly masked.

Same-process direction-swapped timing measured `0.653595 ms` versus
`0.662941 ms`, and `0.655960 ms` versus `0.664660 ms` over 5000 repeats, a
stable `1.3-1.4%` improvement. Seeds 47 through 50, random attention sinks,
repeated indices, and all-invalid rows passed. The largest observed absolute
difference was `0.015625`, and all-invalid output was exactly zero.

The final official 200-warmup/500-repeat run measured:

| Implementation | Median time |
| --- | ---: |
| PyTorch reference | `7.961575 ms` |
| Ascend C solution | `0.652030 ms` |
| Speedup | `12.210x` |

Removing the remaining count duplicate, computing logarithms with a scalar
switch, and gathering from a UB log table were all rejected by timing.
Rechecking pipeline depths 5 and 6 found no stable gain over the retained
depth 6 configuration.
