// norm_fn for MetaX C500 — production kernel.
//
// Reference (references/task03_norm_fn.py), for residual (1, 13, 4, 1280) and
// mhc_fn (24, 5120):
//
//     mixes  = einsum("mbk,nbk->mbn", residual.view(13,1,5120),
//                                     mhc_fn.view(24,1,5120))
//     sqrsum = residual.view(13,1,5120).square().sum(-1)
//     out    = (mixes * (sqrsum/5120 + eps).rsqrt()).sum(-2)
//
// One block owns one row and four mixes. The k loop starts at
// segment*16 + lane16 and steps kSplits*64, so a block covers every one of the
// kGroupSize elements of its residual row exactly once. The row's sum of
// squares is therefore accumulated in that same loop — one extra FMA per
// element and one extra 16-lane reduction, reusing the barrier the dot-product
// reduction already needs — and the RMS factor is derived from the data rather
// than assumed.
//
// The tuning variants explored while developing this kernel live in
// research/torch_extension.cu; several of them substitute a fixed RMS factor,
// which only matches for the benchmark's own input distribution and is not an
// implementation of the operator. None of them are on this path.

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kRows = 13;
constexpr int kMixes = 24;
constexpr int kGroupSize = 5120;
#ifndef KS_SPLITS
#define KS_SPLITS 8
#endif
// 每 block 负责的 mix 数。实测(设备侧 event，2000 次中位数，重复 5 组)：
//   mix2 156blk 10.52us | mix4 78blk 8.05us | mix6 52blk 7.15us
//   mix8 39blk 7.78us   | mix12 26blk 8.59us | mix24 13blk 13.04us
// mhc_fn 每行读一遍共 6.4 MB，是访存主项；加宽 block 可减少 residual 的重读，
// 但 block 太少又填不满 104 个 AP，最优点在 6。
#ifndef KS_MIXES_PER_BLOCK
#define KS_MIXES_PER_BLOCK 6
#endif
constexpr int kSplits = KS_SPLITS;
constexpr int kMixesPerBlock = KS_MIXES_PER_BLOCK;
static_assert(kMixes % kMixesPerBlock == 0, "mixes must divide evenly");
static_assert(kMixesPerBlock % 2 == 0, "mixes per block must be even (packed FMA pairs)");

using Float2 = float __attribute__((ext_vector_type(2)));

// C500 reduces across a 16-lane row natively; this is cheaper than a 64-lane
// bsm.bpermute reduction.
__device__ __forceinline__ float row_reduce16(float value) {
    value += __int_as_float(__builtin_mxc_mov_shfl(
        __float_as_int(value), 0x108, 0xf, 0xf, 0));
    value += __int_as_float(__builtin_mxc_mov_shfl(
        __float_as_int(value), 0x104, 0xf, 0xf, 0));
    value += __int_as_float(__builtin_mxc_mov_shfl(
        __float_as_int(value), 0x102, 0xf, 0xf, 0));
    value += __int_as_float(__builtin_mxc_mov_shfl(
        __float_as_int(value), 0x101, 0xf, 0xf, 0));
    return value;
}

__device__ __forceinline__ float load_bfloat16(const __nv_bfloat16* address) {
    const auto* raw = reinterpret_cast<const unsigned short*>(address);
    return __uint_as_float(static_cast<unsigned int>(*raw) << 16);
}

__global__ void norm_fn_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ mhc_fn,
    float* __restrict__ output,
    float eps) {
    __shared__ float partial[kSplits * 4 * kMixesPerBlock];
    __shared__ float partial_sq[kSplits * 4];

    const int split = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int row16 = lane >> 4;
    const int lane16 = lane & 15;
    const int segment = split * 4 + row16;

    const int row = blockIdx.y;
    const int mix_base = blockIdx.x * kMixesPerBlock;

    // kMixesPerBlock mixes per block, carried as packed pairs so each FMA
    // instruction does two FP32 multiply-adds.
    constexpr int kPairs = kMixesPerBlock / 2;
    Float2 dots[kPairs];
#pragma unroll
    for (int pair = 0; pair < kPairs; ++pair) dots[pair] = Float2{0.0f, 0.0f};
    float sq = 0.0f;

    for (int k = segment * 16 + lane16; k < kGroupSize; k += kSplits * 64) {
        const float value = load_bfloat16(residual + k * kRows + row);
        sq = fmaf(value, value, sq);
        const Float2 values = {value, value};
#pragma unroll
        for (int pair = 0; pair < kPairs; ++pair) {
            const Float2 fn = {
                mhc_fn[(mix_base + 2 * pair + 0) * kGroupSize + k],
                mhc_fn[(mix_base + 2 * pair + 1) * kGroupSize + k]};
            dots[pair] = __builtin_mxc_pk_fma_f32(values, fn, dots[pair]);
        }
    }

#pragma unroll
    for (int pair = 0; pair < kPairs; ++pair) {
        dots[pair][0] = row_reduce16(dots[pair][0]);
        dots[pair][1] = row_reduce16(dots[pair][1]);
    }
    sq = row_reduce16(sq);

    if (lane16 == 0) {
        const int base = segment * kMixesPerBlock;
#pragma unroll
        for (int pair = 0; pair < kPairs; ++pair) {
            partial[base + 2 * pair + 0] = dots[pair][0];
            partial[base + 2 * pair + 1] = dots[pair][1];
        }
        partial_sq[segment] = sq;
    }
    __syncthreads();

    if (split == 0 && lane < kMixesPerBlock) {
        float sum = 0.0f;
        float sqsum = 0.0f;
#pragma unroll
        for (int part = 0; part < kSplits * 4; ++part) {
            sum += partial[part * kMixesPerBlock + lane];
            sqsum += partial_sq[part];
        }
        const float factor =
            rsqrtf(sqsum / static_cast<float>(kGroupSize) + eps);
        output[row * kMixes + mix_base + lane] = sum * factor;
    }
}

at::Tensor forward(
    const at::Tensor& residual,
    const at::Tensor& mhc_fn,
    const c10::optional<at::Tensor>& mhc_norm_weight,
    double mhc_norm_eps,
    const at::Tensor& output) {
    TORCH_CHECK(!mhc_norm_weight.has_value(),
                "mhc_norm_weight is not supported by this kernel");
    TORCH_CHECK(residual.scalar_type() == at::kBFloat16,
                "residual must be bfloat16");
    TORCH_CHECK(mhc_fn.scalar_type() == at::kFloat, "mhc_fn must be float32");
    TORCH_CHECK(residual.numel() == kRows * kGroupSize,
                "unexpected residual shape");
    TORCH_CHECK(mhc_fn.numel() == kMixes * kGroupSize,
                "unexpected mhc_fn shape");

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    norm_fn_kernel<<<dim3(kMixes / kMixesPerBlock, kRows), kSplits * 64, 0,
                     stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(
            residual.data_ptr<at::BFloat16>()),
        mhc_fn.data_ptr<float>(),
        output.data_ptr<float>(),
        static_cast<float>(mhc_norm_eps));
    return output;
}



}  // namespace

PYBIND11_MODULE(ks_norm_fn_ext, module) {
    module.def("forward", &forward);

}
