# Task02 Indexer vendor references

Target: Ascend 910B3, CANN 9.0.0, `dav-c220`.

Primary sources:

- Ascend C API index:
  <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0003.html>
- TopK API and stable equal-value ordering:
  <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0836.html>
- TopK Tiling:
  <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0837.html>
- MMAD and Fixpipe:
  <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0249.html>
  <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0251.html>
- Cross-core set/wait synchronization:
  <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0273.html>
  <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0274.html>
- DataCopy and non-aligned DataCopyPad:
  <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0101.html>
  <https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0265.html>
- Official Cube-only MMAD sample in the pinned Ascend samples snapshot:
  `operator/ascendc/0_introduction/20_mmad_kernellaunch/`
- Official mixed-kernel synchronization samples:
  `operator/ascendc/0_introduction/22_baremix_kernellaunch/` and
  `operator/ascendc/4_best_practices/6_group_matmul/`
- Huawei production attention operators in pinned `cann-ops-adv`:
  `src/transformer/flash_attention_score/` and
  `src/transformer/incre_flash_attention/`.

The installed CANN 9.0.0 headers are the source of truth for the compiler ABI:

- `aarch64-linux/asc/include/basic_api/kernel_operator_data_copy_intf.h`
- `aarch64-linux/asc/include/basic_api/kernel_struct_data_copy.h`
- `aarch64-linux/asc/include/basic_api/kernel_operator_fixpipe_intf.h`
- `aarch64-linux/asc/include/basic_api/kernel_struct_fixpipe.h`
- `aarch64-linux/asc/include/basic_api/kernel_operator_block_sync_intf.h`
- `aarch64-linux/asc/include/adv_api/sort/topk.h`
- `aarch64-linux/asc/include/adv_api/sort/topk_tiling.h`

The corresponding A2 implementation files must also be checked before using
an API mode that is shared across multiple architectures:

- `aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_fixpipe_v2_impl.h`
- `aarch64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_reduce_impl.h`
- `aarch64-linux/asc/impl/basic_api/kernel_operator_fixpipe_intf_impl.h`

CANN 9.0.0 also ships production kernels that exercise the same paths:

- `opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/quant_batch_matmul_v4/quant_batch_matmul_v4_msd.h`
  uses `CrossCoreSetFlag<2, PIPE_FIX>`, default `CrossCoreWaitFlag`, and
  `CrossCoreSetFlag<2, PIPE_MTE2>` for an AIC/AIV producer-consumer loop.
- `opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/nsa_compress_attention/nsa_compress_attention_s1s2_bn2gs1_sab.h`
  uses FP32 `TopK<TOPK_NORMAL>` and shows the corresponding temporary-buffer
  and tiling layout.
- `opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/lightning_indexer/lightning_indexer_vector.h`
  is the closest shipped analogue to this task. It encodes FP32 negative
  infinity as `0xFF800000` and writes it through an `int32_t` reinterpret cast
  before sorting; the custom TopK kernel follows that exact device-side idiom.
- `opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/interleave_rope/interleave_rope_split_s.h`
  defines the BF16 interleaved RoPE reference sequence used by the custom
  rotary kernel: GatherMask real/imag, FP32 Mul/Add, and BF16 `CAST_RINT`.

Verified A2 constraints that affect this implementation:

- `Mmad` requires CO1 to start at a 256-element boundary and A2/B2 operands
  to start at a 512-byte boundary. Queue allocations satisfy these alignment
  requirements.
- A2 accepts `FixpipeParamsV220`; the output conversion used here is
  `F322BF16` on the CO1-to-GM path.
- `FixpipeParamsV220::srcStride` is the L0C stride consumed by the hardware
  matrix-copy instruction. `dstStride` is an element stride only when the A2
  implementation enables NZ-to-ND; otherwise it is a 32-byte-block stride.
- On `dav-c220`, only `CFG_ROW_MAJOR` enables NZ-to-ND and programs
  `ND_PARA`. Both `CFG_NZ` and `CFG_COLUMN_MAJOR` take the non-ND branch of
  `FixpipeL0cToOut`. Therefore the presence of the generic
  `CFG_COLUMN_MAJOR` constant is not evidence that A2 can directly emit a
  transposed ND `[N, M]` result. Production `CFG_COLUMN_MAJOR` examples under
  `arch35` target a different architecture and cannot be copied to 910B3.
- Cross-core mode 2 is the documented AIC-to-two-AIV synchronization mode.
  A2 flag IDs are limited to 0 through 10, and one flag counter may have at
  most 15 outstanding sets. The depth-2 pipeline consumes every set before a
  slot is reused.
- A2 TopK uses stable `MERGE_SORT`; `RADIX_SELECT` is Atlas 350-only. For the
  merge implementation, input is half or float, the inner axis is 32-aligned,
  and the result index is int32. The final kernel must convert it to the
  reference's int64 output.
- The CANN 9.0 `topk.h` implementation makes the dtype restriction explicit:
  `MERGE_SORT` has a compile-time `SupportType<T, half, float>()` check. A BF16
  score workspace can reduce GM traffic, but 910B3 must cast each causal-valid
  BF16 prefix to FP32 in UB before calling TopK; direct BF16 TopK is not a
  supported A2 path.
- `WholeReduceSum(dst, src, mask, repeatTime, dstRepStride, srcBlkStride,
  srcRepStride)` emits one reduced value per repeat. For contiguous FP32 rows
  of width `W`, the shipped-kernel pattern is `dstRepStride=1`,
  `srcBlkStride=1`, and `srcRepStride=W/8`. The destination results are compact:
  `kv_rms_norm_rope_cache` immediately applies contiguous `Muls`, `Adds`, and
  `Sqrt` to exactly `rows` outputs after this call. Ordinary vector source
  strides are 32-byte-block based, but treating the reduction destination
  stride as a block gap is incorrect on `dav-c220`.
- CANN's A2 `CumSumLastDim` implementation provides the exact B16
  `TransDataTo5HD` construction needed to make a 16-element axis contiguous.
  For an aligned outer dimension of 16 and inner dimension of 128 it sets
  `repeatTimes=128/16=8`, `dstRepStride=16`, and `srcRepStride=1`. The score
  reduction reinterprets BF16 products as `uint16_t` for this bit-preserving
  layout operation, then casts the resulting `[128, 16]` tile to FP32 before
  `WholeReduceSum`.
- A2 `Brcb` reads eight BF16/FP32 values per repeat and broadcasts each value
  into one 32-byte block. A binary vector op can reuse such a block across a
  row with `src1BlkStride=0`, then advance one block per row with
  `src1RepStride=1`. The old standalone score kernel found this slower than a
  materialized `BroadCast`, but the fused kernel amortizes it over an
  eight-token chunk and removes an entire second chunk pass. In that structure
  it is the measured production choice.
- `dav-c220` basic vector `Mul` supports half, float, int16, and int32, but not
  BF16. Its `MulCast` is restricted to half inputs with int8/uint8 outputs.
  Therefore the reference's BF16 product rounding cannot be implemented as a
  direct BF16 multiply on A2; the production path multiplies in FP32 and
  explicitly applies BF16 `CAST_RINT` at the required boundary.
- A2 vector instructions require their UB base address to be 32-byte aligned.
  A causal boundary such as `(sequence + 1) / 4` cannot be used directly as a
  FP32 `Duplicate` offset. The TopK input is therefore initialized at aligned
  row bases and valid prefixes are restored with non-aligned `DataCopyPad`.
- `DataCopyExtParams` is not interchangeable with legacy `DataCopyParams`:
  its aligned-copy `blockLen`, `srcStride`, and `dstStride` fields are byte
  counts on `dav-c220`. The custom rotary kernel uses 64-byte row gaps in both
  directions when operating on the last 32 BF16 values of a 64-wide head.
- The `dav-c220` `DataCopyPadGm2UBImpl` dispatches BF16 through the B16 copy
  instruction and requires the destination UB base to be 32-byte aligned.
  `DataCopyPadExtParams<bfloat16_t>` stores an actual BF16 padding value. For
  the 650-element score rows, a six-element right pad produces a 656-element,
  32-byte-aligned UB row while the GM source remains tightly packed.
- On the B32 path, right padding is a within-32-byte-block operation: FP32
  padding must remain in the range 0 through 7. Attempting to use
  `rightPadding` to extend a causal row directly to the next 32-element sort
  block triggers an A2 MTE illegal-configuration fault. Larger regions must be
  initialized separately before the aligned prefix copy.
- In the `dav-c220` tensor-tensor `vsel` implementation, a true compare-mask
  bit selects the latter tensor argument. The first attempted post-TopK
  invalid-index replacement used the generic call as if the former argument
  were selected and was incorrect. The final kernel avoids this fragile path
  and writes the deterministic invalid tail at aligned addresses.
- `pipe_barrier(PIPE_V)` only orders the vector pipeline. A Cast result that is
  consumed by GM DataCopy needs an explicit V-to-MTE3 dependency. The final
  int32-to-int64 conversion uses a dedicated `TQue<VECOUT>` so EnQue/DeQue
  provides the required synchronization without colliding with queue-owned
  event IDs.
- Fixed event IDs must not be mixed casually with `TQue`-owned dependencies.
  Huawei production kernels allocate manual event IDs with
  `GetTPipePtr()->AllocEventID<HardEvent::...>()` when a real cross-pipeline
  dependency exists. The FP32 TopK path needs such a `V_MTE2` event because
  `Duplicate(-inf)` and the following causal-prefix `DataCopyPad` both access
  the score UB. The BF16-input experiment uses disjoint score/input buffers
  and needs no artificial event at that point.

The competition reference required two device-neutrality fixes before the
published `auto_bench.py` could execute it on Ascend: `.cuda()` was changed to
`.npu()`, and non-literal global objects removed by the evaluator's AST filter
were reconstructed inside `get_inputs`/`get_init_inputs`. These changes do not
alter the mathematical expression, shapes, seed, or timing procedure.

Reference stage profiling on 910B3 showed:

| Stage | Median time | Output dtype |
| --- | ---: | --- |
| Q projection | 0.121245 ms | BF16 |
| rotary | 0.418455 ms | BF16 |
| weight projection | 0.128645 ms | BF16 |
| QK einsum | 1.989395 ms | BF16 |
| ReLU, weight, head reduction | 2.942530 ms | BF16 |
| causal mask | 0.124640 ms | FP32 |
| top-k indices | 0.576405 ms | INT64 |

## Production fused score and TopK

The final kernel follows the installed CANN 9.0 `lightning_indexer` design
principle: keep each S1 row's leading candidates in UB while walking S2 tiles.
It specializes that construction to the competition's fixed
`[8, 2600, 16, 64]` Q and `[8, 650, 64]` KV shapes and preserves every BF16
rounding boundary in the PyTorch expression.

Each AIC/AIV pair owns a 16-token tile. AIC loads its 256 Q rows once and
computes only causal 128-position KV tiles through MMAD and relu-enabled
Fixpipe. The two AIV sub-blocks each consume eight tokens. They use `Brcb` plus
strided FP32 Mul for the BF16 weights, `TransDataTo5HD<uint16_t>` to make the
16-head axis contiguous, and `WholeReduceSum` for the head reduction. The
reduced score is rounded through BF16 before sorting, exactly as in the
reference.

For each token, `Sort32` creates stable 32-entry runs and `MrgSort` merges the
current KV tile into a persistent Top-128 accumulator. Only the causal-valid
prefix is restored into an otherwise negative-infinity sort block. The first
KV tile is already globally ordered, so production writes it directly into
the accumulator instead of merging it with an all-negative-infinity list.
For sequence positions at or beyond 512, that first tile overwrites all 128
entries, so the redundant accumulator initialization is also skipped. Final
indices are extracted with `GatherMask`, invalid tails are set to -1 at
aligned addresses, and a `VECOUT` queue orders the exact INT32-to-INT64 cast
before GM output.

The first fused version measured `1.800405 ms` as a standalone kernel and
passed exact comparison. Same-process synchronized A/B measurements then
accepted three changes:

- eight-token `Brcb`: `1.759765` versus `1.800695 ms` (`2.27%` faster);
- direct first-tile write: `1.709790` versus `1.750540 ms` (`2.33%` faster);
- skip fully overwritten initialization: `1.718680` versus `1.739035 ms`
  (`1.17%` faster).

The profile of the first fused version reported `1733.46 us` task duration.
AIV vector time was `1511.08 us`, while AIC Cube time was only `60.83 us` and
AIC spent most of the interval waiting for the vector consumer. This is why
the accepted follow-up changes target vector work rather than MMAD tiling.

Official `auto_bench.py` 200/500 runs for the final optimization sequence all
passed exact INT64 comparison:

- `6.903895 / 2.257625 ms = 3.058x`;
- `6.932630 / 2.215145 ms = 3.130x`;
- final `6.880135 / 2.216640 ms = 3.104x`.

The submitted kernel advances that sequence with deferred sorting. Each AIV
keeps the full causal row of BF16-rounded scores in UB, walks all KV tiles,
then runs one stable custom Top-128. The sort reuses `roundBuffer_` after the
head reduction finishes; a separate scratch allocation exceeded the usable UB
budget and corrupted candidates. Transposes for all eight local tokens and
their BF16-to-FP32 casts are scheduled together before eight legal
`WholeReduceSum(..., repeatTime=128)` calls. The reductions remain separate
because the installed A2 implementation limits `repeatTime` to 255.

Same-process comparison measured the deferred kernel at `1.600600 ms` versus
`1.723799 ms` for the prior production path, with exact INT64 output. Batched
transpose/cast scheduling added a further `0.4-0.7%`. Official results are:

- `6.946286 / 2.084340 ms = 3.333x` at 40/120;
- `6.918225 / 2.066870 ms = 3.347x` at 200/500.

Three later UB/sort changes were accepted only after exact INT64 checks and
direction-swapped A/B tests:

- cache the `0..671` TopK source indices once per AIV core:
  `1.563420` versus `1.583640 ms`;
- merge two to four already-sorted Top-128 groups with native `MrgSort4`:
  `1.538680` versus `1.563740 ms`;
- cast and expand the invariant `[8, 16]` BF16 weights once per token tile:
  `1.531030` versus `1.545871 ms`.

After a forced default rebuild with all three macros present, the official
200/500 evaluator at `atol=0`, `rtol=0` measured
`6.935220 / 2.045080 ms = 3.391x` and passed exact INT64 comparison.

A regular torch-npu C++ launcher using
`c10_npu::getCurrentNPUStream()` saved about `38 us` for an isolated
ready-input kernel call. Full-forward direction-swapped A/B, including the two
asynchronous Linear projections and RoPE, measured `2.077495` versus
`2.078835 ms`; the difference is noise because host setup overlaps preceding
device work. The submitted Task02 path therefore retains the simpler ctypes
ACL launcher.

Rejected follow-ups include FP32 retained scores (`1.610810` versus
`1.594115 ms`), the high-level TopK API (`1.922925` versus `1.717655 ms`),
token tiles 12, 20, 24, 28, and 32, and full-width batch-row Sort32
(`1.589190` versus `1.552210 ms`). A dynamic maximum-causal-width batch
preparation was neutral (`1.546230` versus `1.546580 ms`). A fused RoPE variant used the
installed group-matmul mode-2 AIV-to-AIC completion protocol and produced
exact output, but its kernel cost was `1.981820` versus `1.584760 ms` and the
official end-to-end result regressed to `2.195990 ms`; Python RoPE therefore
remains outside the submitted fused kernel.

A raw-weight experiment moved the reference's exact `1/32` weight scale into
the custom kernel. It stayed exact, but the extra vector `Muls` made the fused
kernel `1.821234 ms`, and official end-to-end timing regressed from
`2.285885 ms` to `2.321525 ms`; it remains an experiment.

## Legacy standalone score path

The first custom mixed-kernel probe therefore targets the QK and head-reduce
stages together. It preserves the reference's BF16 QK output and BF16 product
rounding, accumulates the 16 products in FP32, rounds the reduction to BF16,
and promotes it back to FP32 before TopK. Fully causal-future tiles are not
computed.

The best legacy standalone score reduction transposes each BF16-rounded
`[16 heads, 128 positions]` token tile to `[128 positions, 16 heads]` with
the documented A2 `TransDataTo5HD<uint16_t>` construction, casts it to FP32,
and uses one `WholeReduceSum` over the contiguous head axis. Same-process
alternating synchronized A/B tests passed with `mismatch=0` and measured:

- transpose first: 3.023 ms versus 3.323 ms for the Add tree;
- identities reversed: 3.134 ms versus 3.505 ms for the Add tree.

The former tree-reduction binary remains available as
`ks_index_score_mix.o` for reproducible comparison; the pre-fusion solution
used `ks_index_score_mix_transpose.o`.

Two official end-to-end `auto_bench.py` runs with 200 warmups and 500 repeats
both passed accuracy. They measured 6.862960/4.383110 ms (1.566x) and
6.851975/4.565215 ms (1.501x) for reference/solution respectively. The wider
solution variance, despite stable adjacent score-kernel A/B results, is
treated as device-frequency noise rather than an optimization delta.

A later submission-audit run after a forced Makefile rebuild also passed exact
INT64 comparison and measured 6.907425/4.824735 ms (1.432x). The full observed
long-run range is retained rather than selecting only the fastest sample.

## Rejected Brcb eight-token score experiment

The documented `Brcb` construction was retested after the transpose reduction
reduced UB pressure. It broadcasts each token/head weight to one 32-byte
block, uses `src1BlkStride=0` and `src1RepStride=1` for two 64-element Mul
calls per row, and increases the chunk from four to eight tokens. The probe
passed exactly (`mismatch=0`), but same-process alternating synchronized A/B
measured 3.281 ms versus 3.134 ms for the production contiguous-Broadcast
path. The two strided Mul instructions remain more expensive than the saved
chunk overhead, so `ks_index_score_mix_transpose_brcb_t8.o` is retained only
as an experimental Makefile target.

## Legacy standalone stable sparse TopK

The legacy standalone TopK follows the shipped `lightning_indexer` construction
instead of invoking the generic high-level TopK over all 672 elements:

1. `Sort32` creates stable value/index runs with the original 0..671 index
   progression.
2. Groups of four runs are merged with `MrgSort` into 128-element candidates.
3. Candidate groups are merged in original index order while retaining only
   the leading 128 entries.
4. Only `ceil(valid / 32)` source runs are sorted for each causal row; future
   positions cannot enter that row's candidate set.
5. `GatherMask` extracts the stable indices, invalid output slots are set to
   -1, and the final indices are cast to INT64 through a `VECOUT` queue.

Random FP32 and BF16-quantized FP32 probes both pass with `mismatch=0`. Under
the evaluator's per-call synchronization policy, the dynamic causal version
measured about 0.485--0.492 ms versus 0.528--0.532 ms for the fixed-672 sparse
merge and about 0.607 ms for generic CANN TopK. A 40-row UB tile was neutral to
slightly slower than 32 rows, so the production tile remains 32.

## Rejected BF16 score-workspace experiment

The score mix kernel can write the final reduced score as BF16 with exact
agreement at the reference's BF16 rounding boundary. A matching TopK variant
copies packed 650-element BF16 rows into 656-element aligned UB rows, casts
only each causal-valid prefix to FP32, and then invokes the supported FP32
merge-sort TopK. Independent probes passed exactly:

- score valid positions: `mismatch=0`;
- TopK output for random and BF16-quantized inputs: `mismatch=0`, INT64;
- standalone BF16-input TopK: about 0.619 ms, versus about 0.606 ms for the
  production FP32-input TopK.

Matched official long benchmarks (`warmup=200`, `repeat=500`) measured the
FP32 production path at `v1=4.158560 ms` and the BF16 workspace path at
`v1=4.663435 ms`. The required BF16-to-FP32 prefix casts cost more than the
reduced GM traffic saves, so this variant remains an experimental Makefile
target and is not selected by `solution.py`.
