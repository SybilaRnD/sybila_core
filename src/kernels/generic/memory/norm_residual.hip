// ============================================================================
// sybila_core: 100% Portable Pure-HIP Generic Norms, Activations, Clamped
// Embeddings, 3-Stream Wide Residual (NemoChonk), 4-Stream HC (Qwen4) &
// 4-Stream mHC (DSV4.1)
//
// Targets: CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), RDNA3/4 (gfx11/12)
// Wave32 + Wave64 safe, STRICT IEEE-754 RNE (NO -ffast-math, NO FTZ),
// ZERO inline ASM, ZERO MFMA intrinsics, ZERO hardcoded Wave64!
//
// Exports (25 ops in namespace sybila::kernels::generic):
//   - sybila_rmsnorm_bf16, sybila_gemma_rmsnorm_bf16, sybila_layernorm_bf16
//   - sybila_residual_add_rmsnorm_bf16, sybila_clamped_relu2_bf16, sybila_swiglu_bf16
//   - sybila_embed_init_wide_3x, sybila_embed_widen_4x_norm, sybila_vocab_parallel_embed_bf16
//   - sybila_wide_read_rmsnorm, sybila_wide_dual_read_rmsnorm, sybila_wide_write,
//     sybila_mtp_input_shard_norm
//   - sybila_hc_mix_down_inj, sybila_hc_mix_up_reduce, sybila_hc_mix_down_inj_post_gemm,
//     sybila_hc_inj_4row_bf16, sybila_hc_mix_up_reduce_post_gemm
//   - sybila_qwen4_mtp_input_fuse, sybila_qwen4_mtp_pre_fc_norms,
//     sybila_qwen4_mtp_broadcast_add_norm
//   - sybila_mhc_broadcast_and_rmsnorm, sybila_mhc_prenorm_sinkhorn,
//     sybila_mhc_post_only_bf16, sybila_mhc_aux_mean_store_bf16
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila_gen_norm_res {

namespace core = sybila::kernels::core;

using U32x4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void unpack_u4_bf16_to_f32(uint4 v, float out[8]) {
    out[0] = core::bf16_lo_to_f32(v.x); out[1] = core::bf16_hi_to_f32(v.x);
    out[2] = core::bf16_lo_to_f32(v.y); out[3] = core::bf16_hi_to_f32(v.y);
    out[4] = core::bf16_lo_to_f32(v.z); out[5] = core::bf16_hi_to_f32(v.z);
    out[6] = core::bf16_lo_to_f32(v.w); out[7] = core::bf16_hi_to_f32(v.w);
}

__device__ __forceinline__ uint4 pack_f32_to_u4_bf16(const float in[8]) {
    return make_uint4(
        core::f32x2_to_bf16x2_rne(in[0], in[1]),
        core::f32x2_to_bf16x2_rne(in[2], in[3]),
        core::f32x2_to_bf16x2_rne(in[4], in[5]),
        core::f32x2_to_bf16x2_rne(in[6], in[7]));
}

__device__ __forceinline__ float dot8_f32_bf16_u4(const float w[8], uint4 a, float acc) {
    acc = fmaf(core::bf16_lo_to_f32(a.x), w[0], acc);
    acc = fmaf(core::bf16_hi_to_f32(a.x), w[1], acc);
    acc = fmaf(core::bf16_lo_to_f32(a.y), w[2], acc);
    acc = fmaf(core::bf16_hi_to_f32(a.y), w[3], acc);
    acc = fmaf(core::bf16_lo_to_f32(a.z), w[4], acc);
    acc = fmaf(core::bf16_hi_to_f32(a.z), w[5], acc);
    acc = fmaf(core::bf16_lo_to_f32(a.w), w[6], acc);
    acc = fmaf(core::bf16_hi_to_f32(a.w), w[7], acc);
    return acc;
}

__device__ __forceinline__ uint4 nt_load_u4(const uint4* p) {
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float4 nt_load_f4(const float4* p) {
    return make_float4(
        __builtin_nontemporal_load(&p->x),
        __builtin_nontemporal_load(&p->y),
        __builtin_nontemporal_load(&p->z),
        __builtin_nontemporal_load(&p->w));
}

__device__ __forceinline__ float safe_rcp_pos(float x) {
    if (!(x > 0.0f) || !isfinite(x)) return 0.0f;
    return 1.0f / x;
}

__device__ __forceinline__ int32_t clamp_vocab_id(int32_t tok, int32_t vocab_size) {
    if (tok < 0) return 0;
    if (vocab_size > 0 && tok >= vocab_size) return vocab_size - 1;
    return tok;
}

// 16-lane sub-warp reduction (16 divides both Wave32 and Wave64!)
__device__ __forceinline__ float subwarp16_sum_f32(float v) {
    v += __shfl_xor(v, 8, core::kWarpSize);
    v += __shfl_xor(v, 4, core::kWarpSize);
    v += __shfl_xor(v, 2, core::kWarpSize);
    v += __shfl_xor(v, 1, core::kWarpSize);
    return v;
}

__device__ __forceinline__ void load_bf16_12(const uint16_t* __restrict__ src, int tid, float out[12]) {
    const uint2* p = reinterpret_cast<const uint2*>(src);
    const uint2 a = p[tid * 3 + 0];
    const uint2 b = p[tid * 3 + 1];
    const uint2 c = p[tid * 3 + 2];
    out[0]  = core::bf16_lo_to_f32(a.x); out[1]  = core::bf16_hi_to_f32(a.x);
    out[2]  = core::bf16_lo_to_f32(a.y); out[3]  = core::bf16_hi_to_f32(a.y);
    out[4]  = core::bf16_lo_to_f32(b.x); out[5]  = core::bf16_hi_to_f32(b.x);
    out[6]  = core::bf16_lo_to_f32(b.y); out[7]  = core::bf16_hi_to_f32(b.y);
    out[8]  = core::bf16_lo_to_f32(c.x); out[9]  = core::bf16_hi_to_f32(c.x);
    out[10] = core::bf16_lo_to_f32(c.y); out[11] = core::bf16_hi_to_f32(c.y);
}

__device__ __forceinline__ void store_bf16_12(uint16_t* __restrict__ dst, int tid, const float in[12]) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[tid * 3 + 0] = make_uint2(core::f32x2_to_bf16x2_rne(in[0],  in[1]),  core::f32x2_to_bf16x2_rne(in[2],  in[3]));
    p[tid * 3 + 1] = make_uint2(core::f32x2_to_bf16x2_rne(in[4],  in[5]),  core::f32x2_to_bf16x2_rne(in[6],  in[7]));
    p[tid * 3 + 2] = make_uint2(core::f32x2_to_bf16x2_rne(in[8],  in[9]),  core::f32x2_to_bf16x2_rne(in[10], in[11]));
}

__device__ __forceinline__ void load_read_factors(const uint16_t* __restrict__ read_logit, float f[3]) {
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const float r = core::safe_sigmoid_f32(core::bf16_to_f32(read_logit[s]));
        f[s] = core::bf16_to_f32(core::f32_to_bf16_rne(r));
    }
}

__device__ __forceinline__ void load_write_ret_factors(
    const uint16_t* __restrict__ write_logit,
    const uint16_t* __restrict__ retention_logit,
    float max_forget,
    float w[3],
    float ret[3]
) {
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        w[s]   = 2.0f * core::safe_sigmoid_f32(core::bf16_to_f32(write_logit[s]));
        ret[s] = fmaf(-max_forget, core::safe_sigmoid_f32(-core::bf16_to_f32(retention_logit[s])), 1.0f);
    }
}

// ============================================================================
// 1. RMSNorm, Grouped Gemma RMSNorm, LayerNorm & Residual+RMSNorm
// ============================================================================

__global__ __launch_bounds__(64)
void rmsnorm_bf16_768_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t num_tokens, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<64>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    float x[12], w[12];
    load_bf16_12(x_bf16 + int64_t(t) * 768LL, tid, x);
    load_bf16_12(w_bf16, tid, w);

    float lsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) lsq += x[i] * x[i];
    const float inv_rms = rsqrtf(core::block_sum_f32<64>(lsq, s_wave) * (1.0f / 768.0f) + eps);

    float y[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) y[i] = (x[i] * inv_rms) * w[i];
    store_bf16_12(out_bf16 + int64_t(t) * 768LL, tid, y);
}

__global__ __launch_bounds__(384)
void rmsnorm_bf16_3072_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ w_bf16,
    uint4*       __restrict__ out_bf16,
    int32_t num_tokens, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<384>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const int64_t row_off = int64_t(t) * 384LL + tid;
    float x[8], w[8];
    unpack_u4_bf16_to_f32(x_bf16[row_off], x);
    unpack_u4_bf16_to_f32(w_bf16[tid], w);

    float lsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) lsq += x[i] * x[i];
    const float inv_rms = rsqrtf(core::block_sum_f32<384>(lsq, s_wave) * (1.0f / 3072.0f) + eps);

    float y[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = (x[i] * inv_rms) * w[i];
    out_bf16[row_off] = pack_f32_to_u4_bf16(y);
}

__global__ __launch_bounds__(256)
void rmsnorm_bf16_generic_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t dim, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const uint16_t* xr   = x_bf16   + int64_t(t) * dim;
    uint16_t*       orow = out_bf16 + int64_t(t) * dim;

    const bool vec8 = ((dim & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u);

    float lsq = 0.0f;
    if (vec8) {
        const int d8 = dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        for (int i = tid; i < d8; i += 256) {
            float xf[8];
            unpack_u4_bf16_to_f32(x4[i], xf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) lsq += xf[k] * xf[k];
        }
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(lsq, s_wave) / float(dim) + eps);
        const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16);
        uint4*       o4 = reinterpret_cast<uint4*>(orow);
        for (int i = tid; i < d8; i += 256) {
            float xf[8], wf[8], yf[8];
            unpack_u4_bf16_to_f32(x4[i], xf);
            unpack_u4_bf16_to_f32(w4[i], wf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) yf[k] = (xf[k] * inv_rms) * wf[k];
            o4[i] = pack_f32_to_u4_bf16(yf);
        }
    } else {
        for (int d = tid; d < dim; d += 256) {
            const float v = core::bf16_to_f32(xr[d]);
            lsq += v * v;
        }
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(lsq, s_wave) / float(dim) + eps);
        for (int d = tid; d < dim; d += 256) {
            const float v = core::bf16_to_f32(xr[d]);
            orow[d] = core::f32_to_bf16_rne((v * inv_rms) * core::bf16_to_f32(w_bf16[d]));
        }
    }
}

__global__ __launch_bounds__(64)
void gemma_rmsnorm_g128_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t total_dim, int32_t num_groups, int64_t total_blocks, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<64>];
    const int tid = int(threadIdx.x);
    for (int64_t bid = int64_t(blockIdx.x); bid < total_blocks; bid += int64_t(gridDim.x)) {
        const int64_t t     = bid / num_groups;
        const int64_t g     = bid - t * num_groups;
        const int64_t g_off = g * 128;
        const int64_t x_off = t * total_dim + g_off;
        const uint32_t xv = reinterpret_cast<const uint32_t*>(x_bf16 + x_off)[tid];
        const uint32_t wv = reinterpret_cast<const uint32_t*>(weight_bf16 + g_off)[tid];
        const float x0 = core::bf16_lo_to_f32(xv);
        const float x1 = core::bf16_hi_to_f32(xv);
        const float inv_rms = rsqrtf(core::block_sum_f32<64>(x0 * x0 + x1 * x1, s_wave) * (1.0f / 128.0f) + eps);
        const float y0 = (x0 * inv_rms) * (1.0f + core::bf16_lo_to_f32(wv));
        const float y1 = (x1 * inv_rms) * (1.0f + core::bf16_hi_to_f32(wv));
        reinterpret_cast<uint32_t*>(out_bf16 + x_off)[tid] = core::f32x2_to_bf16x2_rne(y0, y1);
    }
}

__global__ __launch_bounds__(64)
void gemma_rmsnorm_g256_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t total_dim, int32_t num_groups, int64_t total_blocks, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<64>];
    const int tid = int(threadIdx.x);
    for (int64_t bid = int64_t(blockIdx.x); bid < total_blocks; bid += int64_t(gridDim.x)) {
        const int64_t t     = bid / num_groups;
        const int64_t g     = bid - t * num_groups;
        const int64_t g_off = g * 256;
        const int64_t x_off = t * total_dim + g_off;
        const uint2 xv = reinterpret_cast<const uint2*>(x_bf16 + x_off)[tid];
        const uint2 wv = reinterpret_cast<const uint2*>(weight_bf16 + g_off)[tid];
        const float x0 = core::bf16_lo_to_f32(xv.x), x1 = core::bf16_hi_to_f32(xv.x);
        const float x2 = core::bf16_lo_to_f32(xv.y), x3 = core::bf16_hi_to_f32(xv.y);
        const float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        const float inv_rms = rsqrtf(core::block_sum_f32<64>(sq, s_wave) * (1.0f / 256.0f) + eps);
        uint2 ov;
        ov.x = core::f32x2_to_bf16x2_rne((x0 * inv_rms) * (1.0f + core::bf16_lo_to_f32(wv.x)),
                                         (x1 * inv_rms) * (1.0f + core::bf16_hi_to_f32(wv.x)));
        ov.y = core::f32x2_to_bf16x2_rne((x2 * inv_rms) * (1.0f + core::bf16_lo_to_f32(wv.y)),
                                         (x3 * inv_rms) * (1.0f + core::bf16_hi_to_f32(wv.y)));
        reinterpret_cast<uint2*>(out_bf16 + x_off)[tid] = ov;
    }
}

__global__ __launch_bounds__(256)
void gemma_rmsnorm_g2048_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t total_dim, int32_t num_groups, int64_t total_blocks, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int tid = int(threadIdx.x);
    for (int64_t bid = int64_t(blockIdx.x); bid < total_blocks; bid += int64_t(gridDim.x)) {
        const int64_t t     = bid / num_groups;
        const int64_t g     = bid - t * num_groups;
        const int64_t g_off = g * 2048;
        const int64_t x_off = t * total_dim + g_off;
        float xf[8], wf[8], yf[8];
        unpack_u4_bf16_to_f32(reinterpret_cast<const uint4*>(x_bf16 + x_off)[tid], xf);
        unpack_u4_bf16_to_f32(reinterpret_cast<const uint4*>(weight_bf16 + g_off)[tid], wf);
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq += xf[i] * xf[i];
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(sq, s_wave) * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) yf[i] = (xf[i] * inv_rms) * (1.0f + wf[i]);
        reinterpret_cast<uint4*>(out_bf16 + x_off)[tid] = pack_f32_to_u4_bf16(yf);
    }
}

__global__ __launch_bounds__(256)
void gemma_rmsnorm_g8192_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t total_dim, int32_t num_groups, int64_t total_blocks, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int tid = int(threadIdx.x);
    for (int64_t bid = int64_t(blockIdx.x); bid < total_blocks; bid += int64_t(gridDim.x)) {
        const int64_t t     = bid / num_groups;
        const int64_t g     = bid - t * num_groups;
        const int64_t g_off = g * 8192;
        const int64_t x_off = t * total_dim + g_off;
        const uint4* xp = reinterpret_cast<const uint4*>(x_bf16 + x_off);
        const uint4* wp = reinterpret_cast<const uint4*>(weight_bf16 + g_off);
        uint4*       op = reinterpret_cast<uint4*>(out_bf16 + x_off);

        uint4 xv[4];
        float sq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            xv[c] = xp[c * 256 + tid];
            float xf[8];
            unpack_u4_bf16_to_f32(xv[c], xf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq += xf[i] * xf[i];
        }
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(sq, s_wave) * (1.0f / 8192.0f) + eps);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float xf[8], wf[8], yf[8];
            unpack_u4_bf16_to_f32(xv[c], xf);
            unpack_u4_bf16_to_f32(wp[c * 256 + tid], wf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = (xf[i] * inv_rms) * (1.0f + wf[i]);
            op[c * 256 + tid] = pack_f32_to_u4_bf16(yf);
        }
    }
}

__global__ __launch_bounds__(256)
void gemma_rmsnorm_generic_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t total_dim, int32_t group_size, int32_t num_groups, int64_t total_blocks, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int tid = int(threadIdx.x);
    for (int64_t bid = int64_t(blockIdx.x); bid < total_blocks; bid += int64_t(gridDim.x)) {
        const int64_t t     = bid / num_groups;
        const int64_t g     = bid - t * num_groups;
        const int64_t g_off = g * group_size;
        const int64_t x_off = t * total_dim + g_off;
        float sq = 0.0f;
        for (int d = tid; d < group_size; d += 256) {
            const float f = core::bf16_to_f32(x_bf16[x_off + d]);
            sq += f * f;
        }
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(sq, s_wave) / float(group_size) + eps);
        for (int d = tid; d < group_size; d += 256) {
            const float x = core::bf16_to_f32(x_bf16[x_off + d]);
            const float w = core::bf16_to_f32(weight_bf16[g_off + d]);
            out_bf16[x_off + d] = core::f32_to_bf16_rne((x * inv_rms) * (1.0f + w));
        }
    }
}

__global__ __launch_bounds__(256)
void layernorm_bf16_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t dim, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const uint16_t* xr   = x_bf16   + int64_t(t) * dim;
    uint16_t*       orow = out_bf16 + int64_t(t) * dim;
    const float inv_dim  = 1.0f / float(dim);

    float lsum = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        lsum += core::bf16_to_f32(xr[d]);
    }
    const float mean = core::block_sum_f32<256>(lsum, s_wave) * inv_dim;

    float lvar = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float diff = core::bf16_to_f32(xr[d]) - mean;
        lvar += diff * diff;
    }
    const float rstd = rsqrtf(core::block_sum_f32<256>(lvar, s_wave) * inv_dim + eps);

    for (int d = tid; d < dim; d += 256) {
        float y = (core::bf16_to_f32(xr[d]) - mean) * rstd;
        if (weight_bf16 != nullptr) y *= core::bf16_to_f32(weight_bf16[d]);
        if (bias_bf16   != nullptr) y += core::bf16_to_f32(bias_bf16[d]);
        orow[d] = core::f32_to_bf16_rne(y);
    }
}

__global__ __launch_bounds__(384)
void residual_add_rmsnorm_3072_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ extra_bf16,
    const uint4* __restrict__ res_in_bf16,
    const uint4* __restrict__ w_bf16,
    uint4*                    res_out_bf16,
    uint4*       __restrict__ normed_out_bf16,
    int32_t num_tokens, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<384>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int64_t row_off = int64_t(t) * 384LL + tid;

    float xv[8], rv[8];
    unpack_u4_bf16_to_f32(x_bf16[row_off], xv);
    unpack_u4_bf16_to_f32(res_in_bf16[row_off], rv);

    if (extra_bf16 != nullptr) {
        float ev[8];
        unpack_u4_bf16_to_f32(extra_bf16[row_off], ev);
        #pragma unroll
        for (int i = 0; i < 8; ++i) rv[i] = rv[i] + xv[i] + ev[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) rv[i] = rv[i] + xv[i];
    }

    const uint4 res_packed = pack_f32_to_u4_bf16(rv);
    res_out_bf16[row_off] = res_packed;

    if (normed_out_bf16 != nullptr && w_bf16 != nullptr) {
        float rn[8], wv[8];
        unpack_u4_bf16_to_f32(res_packed, rn);
        unpack_u4_bf16_to_f32(w_bf16[tid], wv);
        float lsq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) lsq += rn[i] * rn[i];
        const float inv_rms = rsqrtf(core::block_sum_f32<384>(lsq, s_wave) * (1.0f / 3072.0f) + eps);
        float y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = (rn[i] * inv_rms) * wv[i];
        normed_out_bf16[row_off] = pack_f32_to_u4_bf16(y);
    }
}

__global__ __launch_bounds__(256)
void residual_add_rmsnorm_generic_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ extra_bf16,
    const uint16_t*              res_in_bf16,
    const uint16_t* __restrict__ w_bf16,
    uint16_t*                    res_out_bf16,
    uint16_t*       __restrict__ normed_out_bf16,
    int32_t num_tokens, int32_t hidden_size, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const int64_t row_base = int64_t(t) * hidden_size;
    float lsq = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
        float v = core::bf16_to_f32(res_in_bf16[row_base + d]) + core::bf16_to_f32(x_bf16[row_base + d]);
        if (extra_bf16 != nullptr) v += core::bf16_to_f32(extra_bf16[row_base + d]);
        const uint16_t rb = core::f32_to_bf16_rne(v);
        res_out_bf16[row_base + d] = rb;
        const float rf = core::bf16_to_f32(rb);
        lsq += rf * rf;
    }

    if (normed_out_bf16 != nullptr && w_bf16 != nullptr) {
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(lsq, s_wave) / float(hidden_size) + eps);
        for (int d = tid; d < hidden_size; d += 256) {
            const float rf = core::bf16_to_f32(res_out_bf16[row_base + d]);
            normed_out_bf16[row_base + d] = core::f32_to_bf16_rne((rf * inv_rms) * core::bf16_to_f32(w_bf16[d]));
        }
    }
}

// ============================================================================
// 2. Activations: Clamped ReLU^2 & SwiGLU (Unclamped or Clamped Limit)
// ============================================================================

__device__ __forceinline__ uint16_t clamped_relu2_elem(uint16_t xb, float clamp_scale, float inv_scale) {
    const float x = core::bf16_to_f32(xb);
    if (isnan(x)) return static_cast<uint16_t>(xb | 0x0040u);
    if (x <= 0.0f) return 0u;
    const float c = clamp_scale * tanhf(x * inv_scale);
    const float r = (c > 0.0f) ? c : (isnan(c) ? c : 0.0f);
    return core::f32_to_bf16_rne(r * r);
}

__device__ __forceinline__ uint32_t clamped_relu2_u32(uint32_t pair, float clamp_scale, float inv_scale) {
    const uint16_t lo = clamped_relu2_elem(static_cast<uint16_t>(pair & 0xFFFFu), clamp_scale, inv_scale);
    const uint16_t hi = clamped_relu2_elem(static_cast<uint16_t>(pair >> 16),     clamp_scale, inv_scale);
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__global__ __launch_bounds__(256, 4)
void clamped_relu2_bf16_vec8_kernel(
    const uint4* x_in,
    uint4*       out,
    int64_t num_vec8,
    float clamp_scale, float inv_scale
) {
    const int64_t idx    = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < num_vec8; i += stride) {
        const uint4 v = x_in[i];
        uint4 r;
        r.x = clamped_relu2_u32(v.x, clamp_scale, inv_scale);
        r.y = clamped_relu2_u32(v.y, clamp_scale, inv_scale);
        r.z = clamped_relu2_u32(v.z, clamp_scale, inv_scale);
        r.w = clamped_relu2_u32(v.w, clamp_scale, inv_scale);
        out[i] = r;
    }
}

__global__ __launch_bounds__(256, 4)
void clamped_relu2_bf16_scalar_kernel(
    const uint16_t* x_in,
    uint16_t*       out,
    int64_t start, int64_t num_elements,
    float clamp_scale, float inv_scale
) {
    const int64_t idx    = start + int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < num_elements; i += stride) {
        out[i] = clamped_relu2_elem(x_in[i], clamp_scale, inv_scale);
    }
}

__device__ __forceinline__ float swiglu_elem(float g, float u, bool clamp_on, float limit) {
    if (clamp_on) {
        if (g > limit)  g = limit;
        if (u > limit)  u = limit;
        if (u < -limit) u = -limit;
    }
    return core::safe_silu_f32(g) * u;
}

__global__ __launch_bounds__(256, 4)
void swiglu_bf16_vec8_kernel(
    const uint16_t* __restrict__ gate_up,
    uint16_t*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t inter_dim, float swiglu_limit
) {
    const int64_t inter8 = inter_dim >> 3;
    const int64_t total  = int64_t(num_tokens) * inter8;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    const bool clamp_on  = (swiglu_limit > 0.0f);

    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int64_t tok = idx / inter8;
        const int64_t j8  = idx - tok * inter8;
        const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_up + tok * (2 * inter_dim));
        const uint4* u_ptr = reinterpret_cast<const uint4*>(gate_up + tok * (2 * inter_dim) + inter_dim);
        uint4*       o_ptr = reinterpret_cast<uint4*>(out_bf16 + tok * inter_dim);

        const uint4 gv = g_ptr[j8];
        const uint4 uv = u_ptr[j8];
        uint4 ov;
        ov.x = core::f32x2_to_bf16x2_rne(swiglu_elem(core::bf16_lo_to_f32(gv.x), core::bf16_lo_to_f32(uv.x), clamp_on, swiglu_limit),
                                         swiglu_elem(core::bf16_hi_to_f32(gv.x), core::bf16_hi_to_f32(uv.x), clamp_on, swiglu_limit));
        ov.y = core::f32x2_to_bf16x2_rne(swiglu_elem(core::bf16_lo_to_f32(gv.y), core::bf16_lo_to_f32(uv.y), clamp_on, swiglu_limit),
                                         swiglu_elem(core::bf16_hi_to_f32(gv.y), core::bf16_hi_to_f32(uv.y), clamp_on, swiglu_limit));
        ov.z = core::f32x2_to_bf16x2_rne(swiglu_elem(core::bf16_lo_to_f32(gv.z), core::bf16_lo_to_f32(uv.z), clamp_on, swiglu_limit),
                                         swiglu_elem(core::bf16_hi_to_f32(gv.z), core::bf16_hi_to_f32(uv.z), clamp_on, swiglu_limit));
        ov.w = core::f32x2_to_bf16x2_rne(swiglu_elem(core::bf16_lo_to_f32(gv.w), core::bf16_lo_to_f32(uv.w), clamp_on, swiglu_limit),
                                         swiglu_elem(core::bf16_hi_to_f32(gv.w), core::bf16_hi_to_f32(uv.w), clamp_on, swiglu_limit));
        o_ptr[j8] = ov;
    }
}

__global__ __launch_bounds__(256, 4)
void swiglu_bf16_scalar_kernel(
    const uint16_t* __restrict__ gate_up,
    uint16_t*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t inter_dim, float swiglu_limit
) {
    const int64_t total  = int64_t(num_tokens) * inter_dim;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    const bool clamp_on  = (swiglu_limit > 0.0f);

    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int64_t tok = idx / inter_dim;
        const int64_t d   = idx - tok * inter_dim;
        const uint16_t* row = gate_up + tok * (2 * inter_dim);
        out_bf16[idx] = core::f32_to_bf16_rne(
            swiglu_elem(core::bf16_to_f32(row[d]), core::bf16_to_f32(row[inter_dim + d]), clamp_on, swiglu_limit));
    }
}

// ============================================================================
// 3. Clamped Embeddings (Audit Q8: ALL token IDs strictly in [0, vocab_size))
// ============================================================================

__global__ __launch_bounds__(384)
void embed_init_wide_3x_3072_kernel(
    const int32_t* __restrict__ input_ids,
    const uint4*   __restrict__ embed_weight,
    const uint4*   __restrict__ visual_embeds,
    const int32_t* __restrict__ vis_map,
    uint4*         __restrict__ streams_out,
    int32_t num_tokens, int32_t vocab_size
) {
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    uint4 val;
    const int32_t v_idx = (visual_embeds != nullptr && vis_map != nullptr) ? vis_map[t] : -1;
    if (v_idx >= 0) {
        val = visual_embeds[int64_t(v_idx) * 384LL + tid];
    } else {
        const int32_t tok = clamp_vocab_id(input_ids[t], vocab_size);
        val = embed_weight[int64_t(tok) * 384LL + tid];
    }

    uint4* dst = streams_out + int64_t(t) * (3LL * 384LL);
    dst[0 * 384 + tid] = val;
    dst[1 * 384 + tid] = val;
    dst[2 * 384 + tid] = val;
}

__global__ __launch_bounds__(256)
void embed_init_wide_3x_generic_kernel(
    const int32_t*  __restrict__ input_ids,
    const uint16_t* __restrict__ embed_weight,
    const uint16_t* __restrict__ visual_embeds,
    const int32_t*  __restrict__ vis_map,
    uint16_t*       __restrict__ streams_out,
    int32_t num_tokens, int32_t hidden_size, int32_t vocab_size
) {
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const int32_t v_idx = (visual_embeds != nullptr && vis_map != nullptr) ? vis_map[t] : -1;
    const uint16_t* src = (v_idx >= 0)
        ? (visual_embeds + int64_t(v_idx) * hidden_size)
        : (embed_weight  + int64_t(clamp_vocab_id(input_ids[t], vocab_size)) * hidden_size);
    uint16_t* dst = streams_out + int64_t(t) * 3 * hidden_size;

    for (int d = tid; d < hidden_size; d += 256) {
        const uint16_t v = src[d];
        dst[0 * hidden_size + d] = v;
        dst[1 * hidden_size + d] = v;
        dst[2 * hidden_size + d] = v;
    }
}

__global__ __launch_bounds__(256)
void embed_widen_4x_norm_2048_kernel(
    const int32_t* __restrict__ input_ids,
    const uint4*   __restrict__ embed_weight,
    const uint4*   __restrict__ visual_embeds,
    const int32_t* __restrict__ vis_map,
    uint4*         __restrict__ h_out_bf16,
    const uint4*   __restrict__ l0_hc_norm_w,
    uint4*         __restrict__ h_norm_out,
    int32_t num_tokens, int32_t vocab_size, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    uint4 e_u4;
    const int32_t v_idx = (visual_embeds != nullptr && vis_map != nullptr) ? vis_map[t] : -1;
    if (v_idx >= 0) {
        e_u4 = visual_embeds[int64_t(v_idx) * 256LL + tid];
    } else {
        const int32_t tok = clamp_vocab_id(input_ids[t], vocab_size);
        e_u4 = embed_weight[int64_t(tok) * 256LL + tid];
    }

    const int64_t h_base = int64_t(t) * 1024LL;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        h_out_bf16[h_base + s * 256 + tid] = e_u4;
    }

    if (l0_hc_norm_w != nullptr && h_norm_out != nullptr) {
        float xf[8];
        unpack_u4_bf16_to_f32(e_u4, xf);
        float local_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) local_sq += xf[i] * xf[i];
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(local_sq, s_wave) * (1.0f / 2048.0f) + eps);

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float wf[8], yf[8];
            unpack_u4_bf16_to_f32(l0_hc_norm_w[s * 256 + tid], wf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = (xf[i] * inv_rms) * (1.0f + wf[i]);
            h_norm_out[h_base + s * 256 + tid] = pack_f32_to_u4_bf16(yf);
        }
    }
}

__global__ __launch_bounds__(256)
void embed_widen_4x_norm_generic_kernel(
    const int32_t*  __restrict__ input_ids,
    const uint16_t* __restrict__ embed_weight,
    const uint16_t* __restrict__ visual_embeds,
    const int32_t*  __restrict__ vis_map,
    uint16_t*       __restrict__ h_out_bf16,
    const uint16_t* __restrict__ l0_hc_norm_w,
    uint16_t*       __restrict__ h_norm_out,
    int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const int32_t v_idx = (visual_embeds != nullptr && vis_map != nullptr) ? vis_map[t] : -1;
    const uint16_t* src = (v_idx >= 0)
        ? (visual_embeds + int64_t(v_idx) * hidden_size)
        : (embed_weight  + int64_t(clamp_vocab_id(input_ids[t], vocab_size)) * hidden_size);
    uint16_t* dst = h_out_bf16 + int64_t(t) * 4 * hidden_size;

    float local_sq = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
        const uint16_t v = src[d];
        dst[0 * hidden_size + d] = v;
        dst[1 * hidden_size + d] = v;
        dst[2 * hidden_size + d] = v;
        dst[3 * hidden_size + d] = v;
        const float f = core::bf16_to_f32(v);
        local_sq += f * f;
    }

    if (l0_hc_norm_w != nullptr && h_norm_out != nullptr) {
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(local_sq, s_wave) / float(hidden_size) + eps);
        uint16_t* hn = h_norm_out + int64_t(t) * 4 * hidden_size;
        for (int s = 0; s < 4; ++s) {
            for (int d = tid; d < hidden_size; d += 256) {
                const float x = core::bf16_to_f32(src[d]);
                const float w = core::bf16_to_f32(l0_hc_norm_w[int64_t(s) * hidden_size + d]);
                hn[int64_t(s) * hidden_size + d] = core::f32_to_bf16_rne((x * inv_rms) * (1.0f + w));
            }
        }
    }
}

__global__ __launch_bounds__(256)
void vocab_parallel_embed_bf16_kernel(
    const int32_t*  __restrict__ input_ids,
    const uint16_t* __restrict__ embed_w,
    uint16_t*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t hidden_size,
    int32_t vocab_start, int32_t vocab_end
) {
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int32_t id = input_ids[t];
    const bool in_range = (id >= vocab_start && id < vocab_end);

    uint16_t*       dst = out_bf16 + int64_t(t) * hidden_size;
    const uint16_t* src = in_range ? (embed_w + int64_t(id - vocab_start) * hidden_size) : nullptr;

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                      (!in_range || (reinterpret_cast<uintptr_t>(src) & 15u) == 0u);
    if (vec8) {
        const int h8 = hidden_size >> 3;
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
        if (in_range) {
            const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src);
            for (int i = tid; i < h8; i += 256) dst4[i] = src4[i];
        } else {
            for (int i = tid; i < h8; i += 256) dst4[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    } else if (in_range) {
        for (int i = tid; i < hidden_size; i += 256) dst[i] = src[i];
    } else {
        for (int i = tid; i < hidden_size; i += 256) dst[i] = uint16_t(0u);
    }
}

// ============================================================================
// 4. 3-Stream Wide Residual (NemoChonk) & MTP Input Shard Norm
// ============================================================================

__global__ __launch_bounds__(384)
void wide_read_rmsnorm_3072_kernel(
    const uint4*    __restrict__ streams_bf16,
    const uint16_t* __restrict__ read_logit_bf16,
    const uint4*    __restrict__ norm_w_bf16,
    uint4*          __restrict__ out_bf16,
    int32_t num_tokens, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<384>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    float rf[3];
    load_read_factors(read_logit_bf16, rf);

    const uint4* s_base = streams_bf16 + int64_t(t) * (3LL * 384LL);
    float s0[8], s1[8], s2[8];
    unpack_u4_bf16_to_f32(s_base[0 * 384 + tid], s0);
    unpack_u4_bf16_to_f32(s_base[1 * 384 + tid], s1);
    unpack_u4_bf16_to_f32(s_base[2 * 384 + tid], s2);

    float x[8];
    float local_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float mix = fmaf(rf[2], s2[i], fmaf(rf[1], s1[i], rf[0] * s0[i]));
        const float xb  = core::bf16_to_f32(core::f32_to_bf16_rne(mix));
        x[i] = xb;
        local_sq += xb * xb;
    }

    float nw[8];
    unpack_u4_bf16_to_f32(norm_w_bf16[tid], nw);

    const float inv_rms = rsqrtf(core::block_sum_f32<384>(local_sq, s_wave) * (1.0f / 3072.0f) + eps);
    float y[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = (x[i] * inv_rms) * nw[i];
    out_bf16[int64_t(t) * 384LL + tid] = pack_f32_to_u4_bf16(y);
}

__global__ __launch_bounds__(256)
void wide_read_rmsnorm_generic_kernel(
    const uint16_t* __restrict__ streams_bf16,
    const uint16_t* __restrict__ read_logit_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t hidden_size, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    float rf[3];
    load_read_factors(read_logit_bf16, rf);

    const uint16_t* sb = streams_bf16 + int64_t(t) * 3 * hidden_size;
    float local_sq = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
        const float mix = fmaf(rf[2], core::bf16_to_f32(sb[2 * hidden_size + d]),
                          fmaf(rf[1], core::bf16_to_f32(sb[1 * hidden_size + d]),
                               rf[0] * core::bf16_to_f32(sb[d])));
        const float xb = core::bf16_to_f32(core::f32_to_bf16_rne(mix));
        local_sq += xb * xb;
    }
    const float inv_rms = rsqrtf(core::block_sum_f32<256>(local_sq, s_wave) / float(hidden_size) + eps);
    uint16_t* dst = out_bf16 + int64_t(t) * hidden_size;
    for (int d = tid; d < hidden_size; d += 256) {
        const float mix = fmaf(rf[2], core::bf16_to_f32(sb[2 * hidden_size + d]),
                          fmaf(rf[1], core::bf16_to_f32(sb[1 * hidden_size + d]),
                               rf[0] * core::bf16_to_f32(sb[d])));
        const float xb = core::bf16_to_f32(core::f32_to_bf16_rne(mix));
        dst[d] = core::f32_to_bf16_rne((xb * inv_rms) * core::bf16_to_f32(norm_w_bf16[d]));
    }
}

__global__ __launch_bounds__(384)
void wide_dual_read_rmsnorm_3072_kernel(
    const uint4*    __restrict__ streams_bf16,
    const uint16_t* __restrict__ read_logit1_bf16,
    const uint4*    __restrict__ norm_w1_bf16,
    uint4*          __restrict__ out1_bf16,
    const uint16_t* __restrict__ read_logit2_bf16,
    const uint4*    __restrict__ norm_w2_bf16,
    uint4*          __restrict__ out2_bf16,
    int32_t num_tokens, float eps
) {
    constexpr int kWaves = core::kWavesPerBlock<384>;
    __shared__ float s_wave1[kWaves];
    __shared__ float s_wave2[kWaves];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;

    float rf1[3], rf2[3];
    load_read_factors(read_logit1_bf16, rf1);
    load_read_factors(read_logit2_bf16, rf2);

    const uint4* s_base = streams_bf16 + int64_t(t) * (3LL * 384LL);
    float s0[8], s1[8], s2[8];
    unpack_u4_bf16_to_f32(s_base[0 * 384 + tid], s0);
    unpack_u4_bf16_to_f32(s_base[1 * 384 + tid], s1);
    unpack_u4_bf16_to_f32(s_base[2 * 384 + tid], s2);

    float x1[8], x2[8];
    float sq1 = 0.0f, sq2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float m1  = fmaf(rf1[2], s2[i], fmaf(rf1[1], s1[i], rf1[0] * s0[i]));
        const float xb1 = core::bf16_to_f32(core::f32_to_bf16_rne(m1));
        x1[i] = xb1; sq1 += xb1 * xb1;

        const float m2  = fmaf(rf2[2], s2[i], fmaf(rf2[1], s1[i], rf2[0] * s0[i]));
        const float xb2 = core::bf16_to_f32(core::f32_to_bf16_rne(m2));
        x2[i] = xb2; sq2 += xb2 * xb2;
    }

    float nw1[8], nw2[8];
    unpack_u4_bf16_to_f32(norm_w1_bf16[tid], nw1);
    unpack_u4_bf16_to_f32(norm_w2_bf16[tid], nw2);

    const float ws1 = core::warp_sum_f32(sq1);
    const float ws2 = core::warp_sum_f32(sq2);
    if (lane == 0) { s_wave1[wave] = ws1; s_wave2[wave] = ws2; }
    __syncthreads();

    float tot1 = 0.0f, tot2 = 0.0f;
    #pragma unroll
    for (int w = 0; w < kWaves; ++w) {
        tot1 += s_wave1[w];
        tot2 += s_wave2[w];
    }

    const float inv1 = rsqrtf(tot1 * (1.0f / 3072.0f) + eps);
    const float inv2 = rsqrtf(tot2 * (1.0f / 3072.0f) + eps);

    float y1[8], y2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        y1[i] = (x1[i] * inv1) * nw1[i];
        y2[i] = (x2[i] * inv2) * nw2[i];
    }
    const int64_t row_off = int64_t(t) * 384LL + tid;
    out1_bf16[row_off] = pack_f32_to_u4_bf16(y1);
    out2_bf16[row_off] = pack_f32_to_u4_bf16(y2);
}

__global__ __launch_bounds__(384)
void wide_write_3072_kernel(
    const uint4*    streams_in_bf16,
    const uint4*    __restrict__ update_bf16,
    const uint4*    __restrict__ extra_update_bf16,
    const uint16_t* __restrict__ write_logit_bf16,
    const uint16_t* __restrict__ retention_logit_bf16,
    uint4*          streams_out_bf16,
    int32_t num_tokens, float max_forget
) {
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    float wf[3], rf[3];
    load_write_ret_factors(write_logit_bf16, retention_logit_bf16, max_forget, wf, rf);

    const int64_t row_off = int64_t(t) * 384LL + tid;
    float u[8];
    unpack_u4_bf16_to_f32(update_bf16[row_off], u);
    if (extra_update_bf16 != nullptr) {
        float ex[8];
        unpack_u4_bf16_to_f32(extra_update_bf16[row_off], ex);
        #pragma unroll
        for (int i = 0; i < 8; ++i) u[i] += ex[i];
    }

    const uint4* si_base = streams_in_bf16  + int64_t(t) * (3LL * 384LL);
    uint4*       so_base = streams_out_bf16 + int64_t(t) * (3LL * 384LL);

    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        float sv[8], nv[8];
        unpack_u4_bf16_to_f32(si_base[s * 384 + tid], sv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) nv[i] = fmaf(u[i], wf[s], sv[i] * rf[s]);
        so_base[s * 384 + tid] = pack_f32_to_u4_bf16(nv);
    }
}

__global__ __launch_bounds__(256)
void wide_write_generic_kernel(
    const uint16_t* streams_in_bf16,
    const uint16_t* __restrict__ update_bf16,
    const uint16_t* __restrict__ extra_update_bf16,
    const uint16_t* __restrict__ write_logit_bf16,
    const uint16_t* __restrict__ retention_logit_bf16,
    uint16_t*       streams_out_bf16,
    int32_t num_tokens, int32_t hidden_size, float max_forget
) {
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    float wf[3], rf[3];
    load_write_ret_factors(write_logit_bf16, retention_logit_bf16, max_forget, wf, rf);

    const uint16_t* urow = update_bf16 + int64_t(t) * hidden_size;
    const uint16_t* erow = (extra_update_bf16 != nullptr) ? (extra_update_bf16 + int64_t(t) * hidden_size) : nullptr;
    const uint16_t* si   = streams_in_bf16  + int64_t(t) * 3 * hidden_size;
    uint16_t*       so   = streams_out_bf16 + int64_t(t) * 3 * hidden_size;

    for (int d = tid; d < hidden_size; d += 256) {
        float u = core::bf16_to_f32(urow[d]);
        if (erow != nullptr) u += core::bf16_to_f32(erow[d]);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const float sv = core::bf16_to_f32(si[s * hidden_size + d]);
            so[s * hidden_size + d] = core::f32_to_bf16_rne(fmaf(u, wf[s], sv * rf[s]));
        }
    }
}

__global__ __launch_bounds__(384)
void mtp_input_shard_norm_3072_kernel(
    const int32_t* __restrict__ next_ids,
    const uint4*   __restrict__ embed_weight,
    const uint4*   __restrict__ visual_embeds,
    const int32_t* __restrict__ vis_map,
    const uint4*   __restrict__ target_hidden,
    const uint4*   __restrict__ norm_e_w,
    const uint4*   __restrict__ norm_h_w,
    uint4*         __restrict__ out_local,
    int32_t num_tokens, int32_t vocab_size,
    int32_t start_u4, int32_t end_u4, int32_t shard_u4, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<384>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    uint4* out_row = out_local + int64_t(t) * shard_u4;

    if (start_u4 < 384) {
        uint4 e_raw;
        const int32_t v_idx = (visual_embeds != nullptr && vis_map != nullptr) ? vis_map[t] : -1;
        if (v_idx >= 0) {
            e_raw = visual_embeds[int64_t(v_idx) * 384LL + tid];
        } else {
            const int32_t tok = clamp_vocab_id(next_ids[t], vocab_size);
            e_raw = embed_weight[int64_t(tok) * 384LL + tid];
        }
        float ef[8], wf[8];
        unpack_u4_bf16_to_f32(e_raw, ef);
        unpack_u4_bf16_to_f32(norm_e_w[tid], wf);
        float lsq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) lsq += ef[i] * ef[i];
        const float inv_rms = rsqrtf(core::block_sum_f32<384>(lsq, s_wave) * (1.0f / 3072.0f) + eps);
        if (tid >= start_u4 && tid < end_u4) {
            float y[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = (ef[i] * inv_rms) * wf[i];
            out_row[tid - start_u4] = pack_f32_to_u4_bf16(y);
        }
    }

    if (end_u4 > 384) {
        float hf[8], wf[8];
        unpack_u4_bf16_to_f32(target_hidden[int64_t(t) * 384LL + tid], hf);
        unpack_u4_bf16_to_f32(norm_h_w[tid], wf);
        float lsq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) lsq += hf[i] * hf[i];
        const float inv_rms = rsqrtf(core::block_sum_f32<384>(lsq, s_wave) * (1.0f / 3072.0f) + eps);
        const int g_u4 = 384 + tid;
        if (g_u4 >= start_u4 && g_u4 < end_u4) {
            float y[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = (hf[i] * inv_rms) * wf[i];
            out_row[g_u4 - start_u4] = pack_f32_to_u4_bf16(y);
        }
    }
}

__global__ __launch_bounds__(256)
void mtp_input_shard_norm_generic_kernel(
    const int32_t*  __restrict__ next_ids,
    const uint16_t* __restrict__ embed_weight,
    const uint16_t* __restrict__ visual_embeds,
    const int32_t*  __restrict__ vis_map,
    const uint16_t* __restrict__ target_hidden,
    const uint16_t* __restrict__ norm_e_w,
    const uint16_t* __restrict__ norm_h_w,
    uint16_t*       __restrict__ out_local,
    int32_t num_tokens, int32_t hidden_size, int32_t vocab_size,
    int32_t start_c, int32_t end_c, int32_t shard_k, float eps
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    uint16_t* out_row = out_local + int64_t(t) * shard_k;

    if (start_c < hidden_size) {
        const int32_t v_idx = (visual_embeds != nullptr && vis_map != nullptr) ? vis_map[t] : -1;
        const uint16_t* esrc = (v_idx >= 0)
            ? (visual_embeds + int64_t(v_idx) * hidden_size)
            : (embed_weight  + int64_t(clamp_vocab_id(next_ids[t], vocab_size)) * hidden_size);
        float lsq = 0.0f;
        for (int d = tid; d < hidden_size; d += 256) {
            const float f = core::bf16_to_f32(esrc[d]);
            lsq += f * f;
        }
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(lsq, s_wave) / float(hidden_size) + eps);
        for (int d = tid; d < hidden_size; d += 256) {
            if (d >= start_c && d < end_c) {
                out_row[d - start_c] = core::f32_to_bf16_rne(
                    (core::bf16_to_f32(esrc[d]) * inv_rms) * core::bf16_to_f32(norm_e_w[d]));
            }
        }
    }

    if (end_c > hidden_size) {
        const uint16_t* hsrc = target_hidden + int64_t(t) * hidden_size;
        float lsq = 0.0f;
        for (int d = tid; d < hidden_size; d += 256) {
            const float f = core::bf16_to_f32(hsrc[d]);
            lsq += f * f;
        }
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(lsq, s_wave) / float(hidden_size) + eps);
        for (int d = tid; d < hidden_size; d += 256) {
            const int g = hidden_size + d;
            if (g >= start_c && g < end_c) {
                out_row[g - start_c] = core::f32_to_bf16_rne(
                    (core::bf16_to_f32(hsrc[d]) * inv_rms) * core::bf16_to_f32(norm_h_w[d]));
            }
        }
    }
}

// ============================================================================
// 5. 4-Stream HyperConnection (Qwen4) & Qwen4 MTP Input Fusion (Pure HIP!)
// ============================================================================

__global__ __launch_bounds__(256, 4)
void hc_mix_down_inj_tiled_kernel(
    const uint4* __restrict__ h_norm,
    const uint4* __restrict__ w_down_inj,
    uint16_t*    __restrict__ d_out_bf16,
    float*       __restrict__ inj_out_f32,
    int32_t num_tokens
) {
    constexpr int K8     = 1024;
    constexpr int TM     = 8;
    constexpr int kWaves = core::kWavesPerBlock<256>;

    const int m_base = int(blockIdx.x) * TM;
    const int n      = int(blockIdx.y); // 0..255 or 0..259
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> core::kWarpShift;
    const int lane   = tid & core::kWarpMask;

    const int m_cnt = min(TM, num_tokens - m_base);
    if (m_cnt <= 0) return;

    const uint4* w_row = w_down_inj + int64_t(n) * K8;
    uint4 w_cur = nt_load_u4(w_row + tid);

    float acc[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint4 w_next = (c + 1 < 4)
            ? nt_load_u4(w_row + (c + 1) * 256 + tid)
            : make_uint4(0u, 0u, 0u, 0u);
        const int kc = c * 256 + tid;
        float wf[8];
        unpack_u4_bf16_to_f32(w_cur, wf);
        for (int m = 0; m < m_cnt; ++m) {
            acc[m] = dot8_f32_bf16_u4(wf, h_norm[int64_t(m_base + m) * K8 + kc], acc[m]);
        }
        w_cur = w_next;
    }

    __shared__ float smem[kWaves * TM];
    for (int m = 0; m < m_cnt; ++m) {
        const float wsum = core::warp_sum_f32(acc[m]);
        if (lane == 0) smem[wave * TM + m] = wsum;
    }
    __syncthreads();

    if (tid < m_cnt) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) tot += smem[w * TM + tid];
        const int row = m_base + tid;
        if (n < 256) {
            d_out_bf16[int64_t(row) * 256 + n] = core::f32_to_bf16_rne(core::safe_silu_f32(tot * 0.25f));
        } else if (inj_out_f32 != nullptr) {
            inj_out_f32[int64_t(row) * 4 + (n - 256)] = 2.0f * core::safe_sigmoid_f32(tot * 0.25f);
        }
    }
}

__global__ __launch_bounds__(64, 8)
void hc_mix_up_reduce_tiled_kernel(
    const uint4*    __restrict__ d_bf16,
    const uint16_t* __restrict__ h_norm_bf16,
    const uint4*    __restrict__ w_up_bf16,
    uint16_t*       __restrict__ mixed_out_bf16,
    int32_t num_tokens
) {
    constexpr int K8 = 32;
    constexpr int TM = 4;

    const int m_base      = int(blockIdx.x) * TM;
    const int tid         = int(threadIdx.x);
    const int row_in_blk  = tid >> 4; // 0..3
    const int k_sub       = tid & 15; // 0..15
    const int col         = int(blockIdx.y) * 4 + row_in_blk;

    const int m_cnt = min(TM, num_tokens - m_base);
    if (m_cnt <= 0) return;

    uint4 d0[TM], d1[TM];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        if (tm < m_cnt) {
            const int64_t m = int64_t(m_base + tm);
            d0[tm] = d_bf16[m * K8 + k_sub];
            d1[tm] = d_bf16[m * K8 + 16 + k_sub];
        } else {
            d0[tm] = make_uint4(0u, 0u, 0u, 0u);
            d1[tm] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float sum_out[TM];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) sum_out[tm] = 0.0f;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4* w_row = w_up_bf16 + int64_t(s * 2048 + col) * K8;
        const uint4 w0 = w_row[k_sub];
        const uint4 w1 = w_row[16 + k_sub];

        float wf0[8], wf1[8];
        unpack_u4_bf16_to_f32(w0, wf0);
        unpack_u4_bf16_to_f32(w1, wf1);

        for (int tm = 0; tm < m_cnt; ++tm) {
            float dot = dot8_f32_bf16_u4(wf0, d0[tm], 0.0f);
            dot = dot8_f32_bf16_u4(wf1, d1[tm], dot);
            dot = subwarp16_sum_f32(dot);
            if (k_sub == 0) {
                const float hn = core::bf16_to_f32(
                    h_norm_bf16[int64_t(m_base + tm) * 8192 + s * 2048 + col]);
                sum_out[tm] += core::safe_sigmoid_f32(dot) * hn;
            }
        }
    }

    if (k_sub == 0) {
        for (int tm = 0; tm < m_cnt; ++tm) {
            mixed_out_bf16[int64_t(m_base + tm) * 2048 + col] =
                core::f32_to_bf16_rne(sum_out[tm] * 0.25f);
        }
    }
}

__global__ __launch_bounds__(256)
void hc_mix_down_inj_post_gemm_kernel(
    const uint16_t* down_inj_gemm_bf16,
    int32_t stride_n,
    uint16_t* d_out_bf16,
    float* __restrict__ inj_out_f32
) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const uint16_t* row = down_inj_gemm_bf16 + int64_t(t) * stride_n;

    if (tid < stride_n) {
        const float v = core::bf16_to_f32(row[tid]);
        d_out_bf16[int64_t(t) * 256 + tid] = core::f32_to_bf16_rne(core::safe_silu_f32(v * 0.25f));
    }
    if (inj_out_f32 != nullptr && tid < 4 && stride_n >= 260) {
        const float iv = core::bf16_to_f32(row[256 + tid]);
        inj_out_f32[int64_t(t) * 4 + tid] = 2.0f * core::safe_sigmoid_f32(iv * 0.25f);
    }
}

__global__ __launch_bounds__(256, 4)
void hc_inj_4row_bf16_kernel(
    const uint4* __restrict__ h_u4,
    const uint4* __restrict__ w_u4,
    float*       __restrict__ inj_out_f32
) {
    constexpr int kWaves = core::kWavesPerBlock<256>;
    const int t    = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;

    const uint4* h_tok = h_u4 + int64_t(t) * 1024;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k_off = s * 256 + tid;
        float xf[8];
        unpack_u4_bf16_to_f32(h_tok[k_off], xf);
        acc[0] = dot8_f32_bf16_u4(xf, w_u4[0 * 1024 + k_off], acc[0]);
        acc[1] = dot8_f32_bf16_u4(xf, w_u4[1 * 1024 + k_off], acc[1]);
        acc[2] = dot8_f32_bf16_u4(xf, w_u4[2 * 1024 + k_off], acc[2]);
        acc[3] = dot8_f32_bf16_u4(xf, w_u4[3 * 1024 + k_off], acc[3]);
    }

    __shared__ float s_w[4][kWaves];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float wsum = core::warp_sum_f32(acc[r]);
        if (lane == 0) s_w[r][wave] = wsum;
    }
    __syncthreads();

    if (tid < 4) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) tot += s_w[tid][w];
        inj_out_f32[int64_t(t) * 4 + tid] = 2.0f * core::safe_sigmoid_f32(tot * 0.25f);
    }
}

__global__ __launch_bounds__(256)
void hc_mix_up_reduce_post_gemm_kernel(
    const uint4* __restrict__ up_gemm_bf16,
    const uint4* __restrict__ h_norm_bf16,
    uint4*       __restrict__ mixed_out_bf16
) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    const uint4* up_t = up_gemm_bf16 + int64_t(t) * 1024;
    const uint4* hn_t = h_norm_bf16  + int64_t(t) * 1024;

    float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float uf[8], hf[8];
        unpack_u4_bf16_to_f32(up_t[s * 256 + tid], uf);
        unpack_u4_bf16_to_f32(hn_t[s * 256 + tid], hf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] += core::safe_sigmoid_f32(uf[i]) * hf[i];
    }

    float out_f[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_f[i] = sum[i] * 0.25f;
    mixed_out_bf16[int64_t(t) * 256 + tid] = pack_f32_to_u4_bf16(out_f);
}

__global__ __launch_bounds__(256)
void qwen4_mtp_pre_fc_norms_kernel(
    const int32_t* __restrict__ next_ids,
    const uint4*   __restrict__ embed_weight,
    const uint4*   __restrict__ visual_embeds,
    const int32_t* __restrict__ vis_map,
    const uint4*   __restrict__ hc_hidden_bf16,
    const uint4*   __restrict__ norm_embed_w,
    const uint4*   __restrict__ norm_hidden_w,
    uint4*         __restrict__ out_embed_norm_bf16,
    uint4*         __restrict__ out_hn_norm_bf16,
    int32_t vocab_size
) {
    __shared__ float s_wave[core::kWavesPerBlock<256>];
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    if (blockIdx.y == 0) {
        uint4 xv;
        const int32_t v_idx = (visual_embeds != nullptr && vis_map != nullptr) ? vis_map[t] : -1;
        if (v_idx >= 0) {
            xv = visual_embeds[int64_t(v_idx) * 256LL + tid];
        } else {
            const int32_t tok = clamp_vocab_id(next_ids[t], vocab_size);
            xv = embed_weight[int64_t(tok) * 256LL + tid];
        }
        float xf[8], wf[8], yf[8];
        unpack_u4_bf16_to_f32(xv, xf);
        unpack_u4_bf16_to_f32(norm_embed_w[tid], wf);
        float sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) sq += xf[i] * xf[i];
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(sq, s_wave) * (1.0f / 2048.0f) + 1.0e-6f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) yf[i] = (xf[i] * inv_rms) * (1.0f + wf[i]);
        out_embed_norm_bf16[int64_t(t) * 256LL + tid] = pack_f32_to_u4_bf16(yf);
    } else {
        const uint4* xp = hc_hidden_bf16  + int64_t(t) * 1024LL;
        uint4*       op = out_hn_norm_bf16 + int64_t(t) * 1024LL;
        uint4 xv[4];
        float sq = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            xv[c] = xp[c * 256 + tid];
            float xf[8];
            unpack_u4_bf16_to_f32(xv[c], xf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sq += xf[i] * xf[i];
        }
        const float inv_rms = rsqrtf(core::block_sum_f32<256>(sq, s_wave) * (1.0f / 8192.0f) + 1.0e-6f);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float xf[8], wf[8], yf[8];
            unpack_u4_bf16_to_f32(xv[c], xf);
            unpack_u4_bf16_to_f32(norm_hidden_w[c * 256 + tid], wf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = (xf[i] * inv_rms) * (1.0f + wf[i]);
            op[c * 256 + tid] = pack_f32_to_u4_bf16(yf);
        }
    }
}

__global__ __launch_bounds__(256, 2)
void qwen4_mtp_fc_embed_hidden_add_kernel(
    const uint4* __restrict__ scratch_embed_bf16,
    const uint4* __restrict__ scratch_hn_bf16,
    const uint4* __restrict__ fc_embed_w,
    const uint4* __restrict__ fc_hidden_w,
    uint16_t*    __restrict__ h_out_bf16,
    int32_t num_tokens
) {
    constexpr int TM     = 4;
    constexpr int kWaves = core::kWavesPerBlock<256>;

    const int m_base = int(blockIdx.x) * TM;
    const int col    = int(blockIdx.y); // 0..2047
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> core::kWarpShift;
    const int lane   = tid & core::kWarpMask;

    const int m_cnt = min(TM, num_tokens - m_base);
    if (m_cnt <= 0) return;

    float fe_w[8], fh_w[8];
    unpack_u4_bf16_to_f32(nt_load_u4(fc_embed_w  + int64_t(col) * 256 + tid), fe_w);
    unpack_u4_bf16_to_f32(nt_load_u4(fc_hidden_w + int64_t(col) * 256 + tid), fh_w);

    __shared__ float s_red[20][kWaves];

    for (int tm = 0; tm < m_cnt; ++tm) {
        const int64_t mr = int64_t(m_base + tm);
        const float ae = core::warp_sum_f32(
            dot8_f32_bf16_u4(fe_w, scratch_embed_bf16[mr * 256 + tid], 0.0f));
        if (lane == 0) s_red[tm][wave] = ae;

        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float ah = core::warp_sum_f32(
                dot8_f32_bf16_u4(fh_w, scratch_hn_bf16[mr * 1024 + st * 256 + tid], 0.0f));
            if (lane == 0) s_red[4 + tm * 4 + st][wave] = ah;
        }
    }
    __syncthreads();

    if (tid < m_cnt) {
        float tot_e = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) tot_e += s_red[tid][w];
        const float e_bf = core::bf16_to_f32(core::f32_to_bf16_rne(tot_e));
        const int64_t row = int64_t(m_base + tid);
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            float tot_h = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) tot_h += s_red[4 + tid * 4 + st][w];
            const float enc = core::bf16_to_f32(core::f32_to_bf16_rne(tot_h));
            h_out_bf16[row * 8192 + st * 2048 + col] = core::f32_to_bf16_rne(e_bf + enc);
        }
    }
}

__global__ __launch_bounds__(256)
void qwen4_mtp_broadcast_add_norm_kernel(
    const uint4* __restrict__ fc_embed_out_bf16,
    const uint4*              fc_hidden_out_bf16,
    uint4*                    h_out_bf16,
    const uint4* __restrict__ mtp_attn_hc_norm_w,
    uint4*                    h_norm_out_bf16
) {
    constexpr int kWaves = core::kWavesPerBlock<256>;
    __shared__ float s_wave4[4 * kWaves];
    const int t    = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;

    float ef[8];
    unpack_u4_bf16_to_f32(fc_embed_out_bf16[int64_t(t) * 256 + tid], ef);

    const bool do_norm = (mtp_attn_hc_norm_w != nullptr && h_norm_out_bf16 != nullptr);
    const uint4* hi_t  = fc_hidden_out_bf16 + int64_t(t) * 1024;
    uint4*       ho_t  = h_out_bf16 + int64_t(t) * 1024;

    uint4 h_next_u4[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float hf[8], sumf[8];
        unpack_u4_bf16_to_f32(hi_t[s * 256 + tid], hf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sumf[i] = hf[i] + ef[i];
        const uint4 ov = pack_f32_to_u4_bf16(sumf);
        ho_t[s * 256 + tid] = ov;
        h_next_u4[s] = ov;

        if (do_norm) {
            float xf[8];
            unpack_u4_bf16_to_f32(ov, xf);
            float local_sq = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) local_sq += xf[i] * xf[i];
            const float wsum = core::warp_sum_f32(local_sq);
            if (lane == 0) s_wave4[s * kWaves + wave] = wsum;
        }
    }

    if (do_norm) {
        __syncthreads();
        uint4* hn_t = h_norm_out_bf16 + int64_t(t) * 1024;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float tot_sq = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) tot_sq += s_wave4[s * kWaves + w];
            const float inv_rms = rsqrtf(tot_sq * (1.0f / 2048.0f) + 1.0e-6f);
            float xf[8], wf[8], yf[8];
            unpack_u4_bf16_to_f32(h_next_u4[s], xf);
            unpack_u4_bf16_to_f32(mtp_attn_hc_norm_w[s * 256 + tid], wf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = (xf[i] * inv_rms) * (1.0f + wf[i]);
            hn_t[s * 256 + tid] = pack_f32_to_u4_bf16(yf);
        }
    }
}

// ============================================================================
// 6. 4-Stream mHC (DSV4.1) — 0-Spill Broadcast & Wave32+Wave64 Portable Sinkhorn
// ============================================================================

__global__ __launch_bounds__(256)
void mhc_broadcast_and_rmsnorm_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t*       __restrict__ residual_4h,
    uint16_t*       __restrict__ out_normed_bf16,
    float*          __restrict__ pre_mix_out,
    int32_t num_tokens, int32_t hidden_size, float eps
) {
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    if (pre_mix_out != nullptr && tid < 4) {
        pre_mix_out[int64_t(t) * 4 + tid] = (tid == 0) ? 1.0f : 0.0f;
    }

    const bool do_norm = (norm_w_bf16 != nullptr && out_normed_bf16 != nullptr);
    const uint16_t* x_row  = x_bf16 + int64_t(t) * hidden_size;
    uint16_t*       r_base = residual_4h + int64_t(t) * 4 * hidden_size;
    uint16_t*       o_row  = do_norm ? (out_normed_bf16 + int64_t(t) * hidden_size) : nullptr;

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(r_base) & 15u) == 0u) &&
                      (!do_norm || ((reinterpret_cast<uintptr_t>(norm_w_bf16) & 15u) == 0u &&
                                    (reinterpret_cast<uintptr_t>(o_row) & 15u) == 0u));

    __shared__ float s_sum[core::kWavesPerBlock<256>];
    float local_sq = 0.0f;

    if (vec8) {
        const int h8 = hidden_size >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        uint4*       r4 = reinterpret_cast<uint4*>(r_base);

        if (h8 <= 768) {
            uint4 x_reg[3];
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int i = u * 256 + tid;
                if (i < h8) {
                    const uint4 xv = x4[i];
                    x_reg[u] = xv;
                    r4[0 * h8 + i] = xv;
                    r4[1 * h8 + i] = xv;
                    r4[2 * h8 + i] = xv;
                    r4[3 * h8 + i] = xv;
                    if (do_norm) {
                        float xf[8];
                        unpack_u4_bf16_to_f32(xv, xf);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) local_sq += xf[k] * xf[k];
                    }
                } else {
                    x_reg[u] = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            if (do_norm) {
                const float tot_sq = core::block_sum_f32<256>(local_sq, s_sum);
                const float rstd   = rsqrtf(tot_sq / float(hidden_size) + eps);
                const uint4* w4 = reinterpret_cast<const uint4*>(norm_w_bf16);
                uint4*       o4 = reinterpret_cast<uint4*>(o_row);

                #pragma unroll
                for (int u = 0; u < 3; ++u) {
                    const int i = u * 256 + tid;
                    if (i < h8) {
                        float xf[8], wf[8], yf[8];
                        unpack_u4_bf16_to_f32(x_reg[u], xf);
                        unpack_u4_bf16_to_f32(w4[i], wf);
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) yf[k] = (xf[k] * rstd) * wf[k];
                        o4[i] = pack_f32_to_u4_bf16(yf);
                    }
                }
            }
        } else {
            for (int i = tid; i < h8; i += 256) {
                const uint4 xv = x4[i];
                r4[0 * h8 + i] = xv;
                r4[1 * h8 + i] = xv;
                r4[2 * h8 + i] = xv;
                r4[3 * h8 + i] = xv;
                if (do_norm) {
                    float xf[8];
                    unpack_u4_bf16_to_f32(xv, xf);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) local_sq += xf[k] * xf[k];
                }
            }
            if (do_norm) {
                const float tot_sq = core::block_sum_f32<256>(local_sq, s_sum);
                const float rstd   = rsqrtf(tot_sq / float(hidden_size) + eps);
                const uint4* w4 = reinterpret_cast<const uint4*>(norm_w_bf16);
                uint4*       o4 = reinterpret_cast<uint4*>(o_row);
                for (int i = tid; i < h8; i += 256) {
                    float xf[8], wf[8], yf[8];
                    unpack_u4_bf16_to_f32(x4[i], xf);
                    unpack_u4_bf16_to_f32(w4[i], wf);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) yf[k] = (xf[k] * rstd) * wf[k];
                    o4[i] = pack_f32_to_u4_bf16(yf);
                }
            }
        }
    } else {
        for (int i = tid; i < hidden_size; i += 256) {
            const uint16_t v = x_row[i];
            r_base[0 * hidden_size + i] = v;
            r_base[1 * hidden_size + i] = v;
            r_base[2 * hidden_size + i] = v;
            r_base[3 * hidden_size + i] = v;
            if (do_norm) {
                const float f = core::bf16_to_f32(v);
                local_sq += f * f;
            }
        }
        if (do_norm) {
            const float tot_sq = core::block_sum_f32<256>(local_sq, s_sum);
            const float rstd   = rsqrtf(tot_sq / float(hidden_size) + eps);
            for (int i = tid; i < hidden_size; i += 256) {
                o_row[i] = core::f32_to_bf16_rne(
                    (core::bf16_to_f32(x_row[i]) * rstd) * core::bf16_to_f32(norm_w_bf16[i]));
            }
        }
    }
}

__device__ __forceinline__ void sinkhorn_token_16lane(
    const float* mx, float sq_val,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int t, int sub,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int sinkhorn_repeat
) {
    const float safe_reps = fmaxf(rms_eps, 1.0e-12f);
    const float safe_seps = fmaxf(hc_sinkhorn_eps, 1.0e-12f);
    const float rs = rsqrtf(sq_val * inv_rms_numel + safe_reps);
    if (sub < 4) {
        const float v = mx[sub] * (hc_scale[0] * rs) + hc_base[sub];
        pre_out[int64_t(t) * 4 + sub] = core::safe_sigmoid_f32(v) + hc_pre_eps;
    } else if (sub < 8) {
        const int i = sub - 4;
        const float v = mx[4 + i] * (hc_scale[1] * rs) + hc_base[4 + i];
        post_out[int64_t(t) * 4 + i] = core::safe_sigmoid_f32(v) * hc_post_mult;
    }
    const float sc2   = hc_scale[2] * rs;
    const float v_raw = mx[8 + sub] * sc2 + hc_base[8 + sub];
    const float v     = isfinite(v_raw) ? v_raw : 0.0f;

    float rmax = fmaxf(v, __shfl_xor(v, 1, core::kWarpSize));
    rmax = fmaxf(rmax, __shfl_xor(rmax, 2, core::kWarpSize));
    const float e = expf(v - rmax);
    float rsum = e + __shfl_xor(e, 1, core::kWarpSize);
    rsum += __shfl_xor(rsum, 2, core::kWarpSize);
    float m = e * safe_rcp_pos(rsum) + safe_seps;

    float csum = m + __shfl_xor(m, 4, core::kWarpSize);
    csum += __shfl_xor(csum, 8, core::kWarpSize);
    m *= safe_rcp_pos(csum + safe_seps);

    for (int it = 1; it < sinkhorn_repeat; ++it) {
        float rs_it = m + __shfl_xor(m, 1, core::kWarpSize);
        rs_it += __shfl_xor(rs_it, 2, core::kWarpSize);
        m *= safe_rcp_pos(rs_it + safe_seps);
        float cs_it = m + __shfl_xor(m, 4, core::kWarpSize);
        cs_it += __shfl_xor(cs_it, 8, core::kWarpSize);
        m *= safe_rcp_pos(cs_it + safe_seps);
    }
    comb_out[int64_t(t) * 16 + sub] = m;
}

// 384 threads = 24 groups of 16 lanes (1 group per fn_w row -> Wave32 & Wave64 identical!)
template <int T_MAX>
__global__ __launch_bounds__(384)
void mhc_prenorm_sinkhorn_zlds_kernel(
    const uint2*  __restrict__ x_u2,
    const float4* __restrict__ fn_f4,
    const float*  __restrict__ hc_scale,
    const float*  __restrict__ hc_base,
    float*        __restrict__ partial,
    uint32_t*     __restrict__ done_cnt,
    float*        __restrict__ pre_out,
    float*        __restrict__ post_out,
    float*        __restrict__ comb_out,
    int32_t T, int32_t K, int32_t g_sp,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int32_t sinkhorn_repeat
) {
    const int sp   = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int row  = tid >> 4; // 0..23
    const int sub  = tid & 15; // 0..15

    const int K4       = K >> 2;
    const int n_chunks = (K4 + 15) >> 4;
    const int c_lo     = (sp * n_chunks) / g_sp;
    const int c_hi     = ((sp + 1) * n_chunks) / g_sp;

    float acc[T_MAX], sq[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        acc[t] = 0.0f;
        sq[t]  = 0.0f;
    }

    const float4* fn_r = fn_f4 + int64_t(row) * K4;
    for (int c = c_lo; c < c_hi; ++c) {
        const int off = (c << 4) + sub;
        if (off < K4) {
            const float4 f = nt_load_f4(&fn_r[off]);
            #pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (t < T) {
                    const uint2 xv = x_u2[int64_t(t) * K4 + off];
                    const float x0 = core::bf16_lo_to_f32(xv.x);
                    const float x1 = core::bf16_hi_to_f32(xv.x);
                    const float x2 = core::bf16_lo_to_f32(xv.y);
                    const float x3 = core::bf16_hi_to_f32(xv.y);
                    acc[t] = fmaf(x0, f.x, fmaf(x1, f.y, fmaf(x2, f.z, fmaf(x3, f.w, acc[t]))));
                    if (row == 0) {
                        sq[t] = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq[t]))));
                    }
                }
            }
        }
    }

    const int T25     = T * 25;
    const int base_sp = sp * T25;
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const float s_acc = subwarp16_sum_f32(acc[t]);
            if (sub == 0) partial[base_sp + t * 25 + row] = s_acc;
            if (row == 0) {
                const float s_sq = subwarp16_sum_f32(sq[t]);
                if (sub == 0) partial[base_sp + t * 25 + 24] = s_sq;
            }
        }
    }

    // Portable device fence before __syncthreads() ahead of done_cnt atomic (Audit D1)
    core::device_fence();
    __syncthreads();

    __shared__ int s_is_last;
    if (tid == 0) {
        if (g_sp <= 1) {
            s_is_last = 1;
        } else {
            const uint32_t prev = __hip_atomic_fetch_add(done_cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == static_cast<uint32_t>(g_sp)) {
                __hip_atomic_store(done_cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    __shared__ float s_tot[16][25];
    for (int idx = tid; idx < T25; idx += 384) {
        float sum = __hip_atomic_load(&partial[idx], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        for (int g = 1; g < g_sp; ++g) {
            sum += __hip_atomic_load(&partial[g * T25 + idx], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        const int t = idx / 25;
        const int c = idx - t * 25;
        s_tot[t][c] = sum;
    }
    __syncthreads();

    for (int tok = row; tok < T; tok += 24) {
        sinkhorn_token_16lane(
            s_tot[tok], s_tot[tok][24], hc_scale, hc_base,
            pre_out, post_out, comb_out, tok, sub,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat);
    }
}

__global__ __launch_bounds__(384)
void mhc_prenorm_sinkhorn_generic_kernel(
    const uint16_t* __restrict__ x_4h,
    const float*    __restrict__ fn_w,
    const float*    __restrict__ hc_scale,
    const float*    __restrict__ hc_base,
    float*          __restrict__ pre_out,
    float*          __restrict__ post_out,
    float*          __restrict__ comb_out,
    int32_t T, int32_t K,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int32_t sinkhorn_repeat
) {
    const int t = int(blockIdx.x);
    if (t >= T) return;
    const int tid = int(threadIdx.x);
    const int row = tid >> 4; // 0..23
    const int sub = tid & 15; // 0..15

    const uint16_t* xr   = x_4h + int64_t(t) * K;
    const float*    fn_r = fn_w + int64_t(row) * K;

    float acc = 0.0f, sq = 0.0f;
    for (int k = sub; k < K; k += 16) {
        const float x = core::bf16_to_f32(xr[k]);
        acc = fmaf(x, fn_r[k], acc);
        if (row == 0) sq = fmaf(x, x, sq);
    }

    __shared__ float s_tot[25];
    const float s_acc = subwarp16_sum_f32(acc);
    if (sub == 0) s_tot[row] = s_acc;
    if (row == 0) {
        const float s_sq = subwarp16_sum_f32(sq);
        if (sub == 0) s_tot[24] = s_sq;
    }
    __syncthreads();

    if (row == 0) {
        sinkhorn_token_16lane(
            s_tot, s_tot[24], hc_scale, hc_base,
            pre_out, post_out, comb_out, t, sub,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat);
    }
}

__global__ __launch_bounds__(256)
void mhc_post_only_bf16_kernel(
    const uint16_t* residual_in,
    const uint16_t* __restrict__ sublayer_out,
    const float*    __restrict__ post_mix,
    const float*    __restrict__ comb_mix,
    uint16_t*       residual_out,
    int32_t num_tokens, int32_t hidden_size
) {
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const float* pm = post_mix + int64_t(t) * 4;
    const float* cm = comb_mix + int64_t(t) * 16;
    const float p0 = pm[0], p1 = pm[1], p2 = pm[2], p3 = pm[3];
    const float c00 = cm[0], c01 = cm[4], c02 = cm[8],  c03 = cm[12];
    const float c10 = cm[1], c11 = cm[5], c12 = cm[9],  c13 = cm[13];
    const float c20 = cm[2], c21 = cm[6], c22 = cm[10], c23 = cm[14];
    const float c30 = cm[3], c31 = cm[7], c32 = cm[11], c33 = cm[15];

    const uint16_t* r_in  = residual_in  + int64_t(t) * 4 * hidden_size;
    uint16_t*       r_out = residual_out + int64_t(t) * 4 * hidden_size;
    const uint16_t* x_in  = sublayer_out + int64_t(t) * hidden_size;

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(r_in) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(r_out) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u);
    if (vec8) {
        const int h8 = hidden_size >> 3;
        const uint4* ri4 = reinterpret_cast<const uint4*>(r_in);
        uint4*       ro4 = reinterpret_cast<uint4*>(r_out);
        const uint4* xi4 = reinterpret_cast<const uint4*>(x_in);
        for (int i = tid; i < h8; i += 256) {
            float f0[8], f1[8], f2[8], f3[8], xt[8];
            unpack_u4_bf16_to_f32(ri4[0 * h8 + i], f0);
            unpack_u4_bf16_to_f32(ri4[1 * h8 + i], f1);
            unpack_u4_bf16_to_f32(ri4[2 * h8 + i], f2);
            unpack_u4_bf16_to_f32(ri4[3 * h8 + i], f3);
            unpack_u4_bf16_to_f32(xi4[i], xt);
            float g0[8], g1[8], g2[8], g3[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                g0[k] = p0 * xt[k] + c00 * f0[k] + c01 * f1[k] + c02 * f2[k] + c03 * f3[k];
                g1[k] = p1 * xt[k] + c10 * f0[k] + c11 * f1[k] + c12 * f2[k] + c13 * f3[k];
                g2[k] = p2 * xt[k] + c20 * f0[k] + c21 * f1[k] + c22 * f2[k] + c23 * f3[k];
                g3[k] = p3 * xt[k] + c30 * f0[k] + c31 * f1[k] + c32 * f2[k] + c33 * f3[k];
            }
            ro4[0 * h8 + i] = pack_f32_to_u4_bf16(g0);
            ro4[1 * h8 + i] = pack_f32_to_u4_bf16(g1);
            ro4[2 * h8 + i] = pack_f32_to_u4_bf16(g2);
            ro4[3 * h8 + i] = pack_f32_to_u4_bf16(g3);
        }
    } else {
        for (int i = tid; i < hidden_size; i += 256) {
            const float f0 = core::bf16_to_f32(r_in[0 * hidden_size + i]);
            const float f1 = core::bf16_to_f32(r_in[1 * hidden_size + i]);
            const float f2 = core::bf16_to_f32(r_in[2 * hidden_size + i]);
            const float f3 = core::bf16_to_f32(r_in[3 * hidden_size + i]);
            const float xt = core::bf16_to_f32(x_in[i]);
            r_out[0 * hidden_size + i] = core::f32_to_bf16_rne(p0 * xt + c00 * f0 + c01 * f1 + c02 * f2 + c03 * f3);
            r_out[1 * hidden_size + i] = core::f32_to_bf16_rne(p1 * xt + c10 * f0 + c11 * f1 + c12 * f2 + c13 * f3);
            r_out[2 * hidden_size + i] = core::f32_to_bf16_rne(p2 * xt + c20 * f0 + c21 * f1 + c22 * f2 + c23 * f3);
            r_out[3 * hidden_size + i] = core::f32_to_bf16_rne(p3 * xt + c30 * f0 + c31 * f1 + c32 * f2 + c33 * f3);
        }
    }
}

__global__ __launch_bounds__(256)
void mhc_aux_mean_store_bf16_kernel(
    const uint16_t* __restrict__ residual_4h,
    uint16_t*       __restrict__ aux_staging_3h,
    int32_t num_tokens, int32_t hidden_size, int32_t aux_slot
) {
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const uint16_t* r_in = residual_4h + int64_t(t) * 4 * hidden_size;
    uint16_t*       dst  = aux_staging_3h + (int64_t(t) * 3 + aux_slot) * hidden_size;

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(r_in) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (vec8) {
        const int h8 = hidden_size >> 3;
        const uint4* ri4  = reinterpret_cast<const uint4*>(r_in);
        uint4*       dst4 = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < h8; i += 256) {
            float f0[8], f1[8], f2[8], f3[8], m[8];
            unpack_u4_bf16_to_f32(ri4[0 * h8 + i], f0);
            unpack_u4_bf16_to_f32(ri4[1 * h8 + i], f1);
            unpack_u4_bf16_to_f32(ri4[2 * h8 + i], f2);
            unpack_u4_bf16_to_f32(ri4[3 * h8 + i], f3);
            #pragma unroll
            for (int k = 0; k < 8; ++k) m[k] = 0.25f * (f0[k] + f1[k] + f2[k] + f3[k]);
            dst4[i] = pack_f32_to_u4_bf16(m);
        }
    } else {
        for (int i = tid; i < hidden_size; i += 256) {
            const float m = 0.25f * (core::bf16_to_f32(r_in[0 * hidden_size + i]) +
                                     core::bf16_to_f32(r_in[1 * hidden_size + i]) +
                                     core::bf16_to_f32(r_in[2 * hidden_size + i]) +
                                     core::bf16_to_f32(r_in[3 * hidden_size + i]));
            dst[i] = core::f32_to_bf16_rne(m);
        }
    }
}

} // namespace sybila_gen_norm_res

// ============================================================================
// Portable Generic Entry Points (25 ops in namespace sybila::kernels::generic)
// ============================================================================

namespace sybila::kernels::generic {

void sybila_rmsnorm_bf16(
    const void* x_bf16, const void* weight_bf16, void* out_bf16,
    int32_t num_tokens, int32_t dim, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(x_bf16) |
                            reinterpret_cast<uintptr_t>(weight_bf16) |
                            reinterpret_cast<uintptr_t>(out_bf16);
    if (dim == 768 && (align & 7u) == 0u) {
        sybila_gen_norm_res::rmsnorm_bf16_768_kernel<<<static_cast<unsigned int>(num_tokens), 64, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16),
            reinterpret_cast<const uint16_t*>(weight_bf16),
            reinterpret_cast<uint16_t*>(out_bf16), num_tokens, eps);
    } else if (dim == 3072 && (align & 15u) == 0u) {
        sybila_gen_norm_res::rmsnorm_bf16_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_bf16),
            reinterpret_cast<const uint4*>(weight_bf16),
            reinterpret_cast<uint4*>(out_bf16), num_tokens, eps);
    } else {
        sybila_gen_norm_res::rmsnorm_bf16_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16),
            reinterpret_cast<const uint16_t*>(weight_bf16),
            reinterpret_cast<uint16_t*>(out_bf16), num_tokens, dim, eps);
    }
}

void sybila_gemma_rmsnorm_bf16(
    const void* x_bf16, const void* weight_bf16, void* out_bf16,
    int32_t num_tokens, int32_t total_dim, int32_t group_size,
    float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || total_dim <= 0 || group_size <= 0) return;
    const int32_t num_groups = total_dim / group_size;
    if (num_groups <= 0) return;
    const int64_t total_blocks = int64_t(num_tokens) * int64_t(num_groups);
    const unsigned int blocks  = static_cast<unsigned int>((total_blocks > 262140LL) ? 262140LL : total_blocks);
    const float safe_eps       = (eps > 1.0e-12f) ? eps : 1.0e-12f;

    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16);
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(weight_bf16);
    uint16_t*       op = reinterpret_cast<uint16_t*>(out_bf16);
    const uintptr_t align = reinterpret_cast<uintptr_t>(xp) |
                            reinterpret_cast<uintptr_t>(wp) |
                            reinterpret_cast<uintptr_t>(op);

    if (group_size == 128 && (align & 3u) == 0u) {
        sybila_gen_norm_res::gemma_rmsnorm_g128_kernel<<<blocks, 64, 0, stream>>>(xp, wp, op, total_dim, num_groups, total_blocks, safe_eps);
    } else if (group_size == 256 && (align & 7u) == 0u) {
        sybila_gen_norm_res::gemma_rmsnorm_g256_kernel<<<blocks, 64, 0, stream>>>(xp, wp, op, total_dim, num_groups, total_blocks, safe_eps);
    } else if (group_size == 2048 && (align & 15u) == 0u) {
        sybila_gen_norm_res::gemma_rmsnorm_g2048_kernel<<<blocks, 256, 0, stream>>>(xp, wp, op, total_dim, num_groups, total_blocks, safe_eps);
    } else if (group_size == 8192 && (align & 15u) == 0u) {
        sybila_gen_norm_res::gemma_rmsnorm_g8192_kernel<<<blocks, 256, 0, stream>>>(xp, wp, op, total_dim, num_groups, total_blocks, safe_eps);
    } else {
        sybila_gen_norm_res::gemma_rmsnorm_generic_kernel<<<blocks, 256, 0, stream>>>(xp, wp, op, total_dim, group_size, num_groups, total_blocks, safe_eps);
    }
}

void sybila_layernorm_bf16(
    const void* x_bf16, const void* weight_bf16, const void* bias_bf16,
    void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    sybila_gen_norm_res::layernorm_bf16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint16_t*>(weight_bf16),
        reinterpret_cast<const uint16_t*>(bias_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        num_tokens, dim, eps);
}

void sybila_residual_add_rmsnorm_bf16(
    const void* x_bf16, const void* extra_bf16, const void* residual_in_bf16,
    const void* weight_bf16, void* residual_out_bf16, void* normed_out_bf16,
    int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(x_bf16) |
                            reinterpret_cast<uintptr_t>(extra_bf16) |
                            reinterpret_cast<uintptr_t>(residual_in_bf16) |
                            reinterpret_cast<uintptr_t>(weight_bf16) |
                            reinterpret_cast<uintptr_t>(residual_out_bf16) |
                            reinterpret_cast<uintptr_t>(normed_out_bf16);
    if (hidden_size == 3072 && (align & 15u) == 0u) {
        sybila_gen_norm_res::residual_add_rmsnorm_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_bf16),
            reinterpret_cast<const uint4*>(extra_bf16),
            reinterpret_cast<const uint4*>(residual_in_bf16),
            reinterpret_cast<const uint4*>(weight_bf16),
            reinterpret_cast<uint4*>(residual_out_bf16),
            reinterpret_cast<uint4*>(normed_out_bf16),
            num_tokens, eps);
    } else {
        sybila_gen_norm_res::residual_add_rmsnorm_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16),
            reinterpret_cast<const uint16_t*>(extra_bf16),
            reinterpret_cast<const uint16_t*>(residual_in_bf16),
            reinterpret_cast<const uint16_t*>(weight_bf16),
            reinterpret_cast<uint16_t*>(residual_out_bf16),
            reinterpret_cast<uint16_t*>(normed_out_bf16),
            num_tokens, hidden_size, eps);
    }
}

void sybila_clamped_relu2_bf16(
    const void* x_bf16, void* out_bf16, int64_t num_elements,
    float clamp_scale, hipStream_t stream
) {
    if (num_elements <= 0) return;
    const float cs        = (clamp_scale > 0.0f) ? clamp_scale : 16.0f;
    const float inv_scale = 1.0f / cs;
    const uintptr_t align = reinterpret_cast<uintptr_t>(x_bf16) | reinterpret_cast<uintptr_t>(out_bf16);

    if ((align & 15u) == 0u && num_elements >= 8) {
        const int64_t num_vec8 = num_elements >> 3;
        int64_t blocks = (num_vec8 + 255) / 256;
        if (blocks > 4096) blocks = 4096;
        sybila_gen_norm_res::clamped_relu2_bf16_vec8_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_bf16), reinterpret_cast<uint4*>(out_bf16),
            num_vec8, cs, inv_scale);
        const int64_t tail_start = num_vec8 << 3;
        if (tail_start < num_elements) {
            sybila_gen_norm_res::clamped_relu2_bf16_scalar_kernel<<<1, 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(x_bf16), reinterpret_cast<uint16_t*>(out_bf16),
                tail_start, num_elements, cs, inv_scale);
        }
    } else {
        int64_t blocks = (num_elements + 255) / 256;
        if (blocks > 4096) blocks = 4096;
        sybila_gen_norm_res::clamped_relu2_bf16_scalar_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), reinterpret_cast<uint16_t*>(out_bf16),
            0, num_elements, cs, inv_scale);
    }
}

void sybila_swiglu_bf16(
    const void* gate_up_bf16, void* out_bf16, int32_t num_tokens,
    int32_t inter_dim, float swiglu_limit, hipStream_t stream
) {
    if (num_tokens <= 0 || inter_dim <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(gate_up_bf16) | reinterpret_cast<uintptr_t>(out_bf16);
    if ((inter_dim & 7) == 0 && (align & 15u) == 0u) {
        const int64_t total_vec = int64_t(num_tokens) * (inter_dim >> 3);
        int64_t blocks = (total_vec + 255) / 256;
        if (blocks > 65535) blocks = 65535;
        sybila_gen_norm_res::swiglu_bf16_vec8_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(gate_up_bf16),
            reinterpret_cast<uint16_t*>(out_bf16),
            num_tokens, inter_dim, swiglu_limit);
    } else {
        const int64_t total = int64_t(num_tokens) * inter_dim;
        int64_t blocks = (total + 255) / 256;
        if (blocks > 65535) blocks = 65535;
        sybila_gen_norm_res::swiglu_bf16_scalar_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(gate_up_bf16),
            reinterpret_cast<uint16_t*>(out_bf16),
            num_tokens, inter_dim, swiglu_limit);
    }
}

void sybila_embed_init_wide_3x(
    const int32_t* input_ids, const void* embed_weight,
    const void* visual_embeds_bf16, const int32_t* vis_map,
    void* streams_out_bf16, int32_t num_tokens, int32_t hidden_size,
    int32_t vocab_size, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_size <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(embed_weight) |
                            reinterpret_cast<uintptr_t>(visual_embeds_bf16) |
                            reinterpret_cast<uintptr_t>(streams_out_bf16);
    if (hidden_size == 3072 && (align & 15u) == 0u) {
        sybila_gen_norm_res::embed_init_wide_3x_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            input_ids,
            reinterpret_cast<const uint4*>(embed_weight),
            reinterpret_cast<const uint4*>(visual_embeds_bf16),
            vis_map,
            reinterpret_cast<uint4*>(streams_out_bf16),
            num_tokens, vocab_size);
    } else {
        sybila_gen_norm_res::embed_init_wide_3x_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            input_ids,
            reinterpret_cast<const uint16_t*>(embed_weight),
            reinterpret_cast<const uint16_t*>(visual_embeds_bf16),
            vis_map,
            reinterpret_cast<uint16_t*>(streams_out_bf16),
            num_tokens, hidden_size, vocab_size);
    }
}

void sybila_embed_widen_4x_norm(
    const int32_t* input_ids, const void* embed_weight,
    const void* visual_embeds_bf16, const int32_t* vis_map,
    void* h_out_bf16, const void* l0_hc_norm_w, void* h_norm_out_bf16,
    int32_t num_tokens, int32_t hidden_size, int32_t vocab_size,
    float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_size <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(embed_weight) |
                            reinterpret_cast<uintptr_t>(visual_embeds_bf16) |
                            reinterpret_cast<uintptr_t>(h_out_bf16) |
                            reinterpret_cast<uintptr_t>(l0_hc_norm_w) |
                            reinterpret_cast<uintptr_t>(h_norm_out_bf16);
    if (hidden_size == 2048 && (align & 15u) == 0u) {
        sybila_gen_norm_res::embed_widen_4x_norm_2048_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            input_ids,
            reinterpret_cast<const uint4*>(embed_weight),
            reinterpret_cast<const uint4*>(visual_embeds_bf16),
            vis_map,
            reinterpret_cast<uint4*>(h_out_bf16),
            reinterpret_cast<const uint4*>(l0_hc_norm_w),
            reinterpret_cast<uint4*>(h_norm_out_bf16),
            num_tokens, vocab_size, eps);
    } else {
        sybila_gen_norm_res::embed_widen_4x_norm_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            input_ids,
            reinterpret_cast<const uint16_t*>(embed_weight),
            reinterpret_cast<const uint16_t*>(visual_embeds_bf16),
            vis_map,
            reinterpret_cast<uint16_t*>(h_out_bf16),
            reinterpret_cast<const uint16_t*>(l0_hc_norm_w),
            reinterpret_cast<uint16_t*>(h_norm_out_bf16),
            num_tokens, hidden_size, vocab_size, eps);
    }
}

void sybila_vocab_parallel_embed_bf16(
    const int32_t* input_ids, const void* embed_weight_bf16, void* out_bf16,
    int32_t num_tokens, int32_t hidden_size, int32_t vocab_start, int32_t vocab_end,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    sybila_gen_norm_res::vocab_parallel_embed_bf16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        input_ids,
        reinterpret_cast<const uint16_t*>(embed_weight_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        num_tokens, hidden_size, vocab_start, vocab_end);
}

void sybila_wide_read_rmsnorm(
    const void* streams_bf16, const void* read_logit_bf16, const void* norm_w_bf16,
    void* out_bf16, int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(streams_bf16) |
                            reinterpret_cast<uintptr_t>(norm_w_bf16) |
                            reinterpret_cast<uintptr_t>(out_bf16);
    if (hidden_size == 3072 && (align & 15u) == 0u) {
        sybila_gen_norm_res::wide_read_rmsnorm_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            reinterpret_cast<const uint4*>(streams_bf16),
            reinterpret_cast<const uint16_t*>(read_logit_bf16),
            reinterpret_cast<const uint4*>(norm_w_bf16),
            reinterpret_cast<uint4*>(out_bf16),
            num_tokens, eps);
    } else {
        sybila_gen_norm_res::wide_read_rmsnorm_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(streams_bf16),
            reinterpret_cast<const uint16_t*>(read_logit_bf16),
            reinterpret_cast<const uint16_t*>(norm_w_bf16),
            reinterpret_cast<uint16_t*>(out_bf16),
            num_tokens, hidden_size, eps);
    }
}

void sybila_wide_dual_read_rmsnorm(
    const void* streams_bf16,
    const void* read_logit1_bf16, const void* norm_w1_bf16, void* out1_bf16,
    const void* read_logit2_bf16, const void* norm_w2_bf16, void* out2_bf16,
    int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(streams_bf16) |
                            reinterpret_cast<uintptr_t>(norm_w1_bf16) |
                            reinterpret_cast<uintptr_t>(out1_bf16) |
                            reinterpret_cast<uintptr_t>(norm_w2_bf16) |
                            reinterpret_cast<uintptr_t>(out2_bf16);
    if (hidden_size == 3072 && (align & 15u) == 0u) {
        sybila_gen_norm_res::wide_dual_read_rmsnorm_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            reinterpret_cast<const uint4*>(streams_bf16),
            reinterpret_cast<const uint16_t*>(read_logit1_bf16),
            reinterpret_cast<const uint4*>(norm_w1_bf16),
            reinterpret_cast<uint4*>(out1_bf16),
            reinterpret_cast<const uint16_t*>(read_logit2_bf16),
            reinterpret_cast<const uint4*>(norm_w2_bf16),
            reinterpret_cast<uint4*>(out2_bf16),
            num_tokens, eps);
    } else {
        sybila::kernels::generic::sybila_wide_read_rmsnorm(streams_bf16, read_logit1_bf16, norm_w1_bf16, out1_bf16, num_tokens, hidden_size, eps, stream);
        sybila::kernels::generic::sybila_wide_read_rmsnorm(streams_bf16, read_logit2_bf16, norm_w2_bf16, out2_bf16, num_tokens, hidden_size, eps, stream);
    }
}

void sybila_wide_write(
    const void* streams_in_bf16, const void* update_bf16, const void* extra_update_bf16,
    const void* write_logit_bf16, const void* retention_logit_bf16,
    void* streams_out_bf16, int32_t num_tokens, int32_t hidden_size,
    float max_forget, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(streams_in_bf16) |
                            reinterpret_cast<uintptr_t>(update_bf16) |
                            reinterpret_cast<uintptr_t>(extra_update_bf16) |
                            reinterpret_cast<uintptr_t>(streams_out_bf16);
    if (hidden_size == 3072 && (align & 15u) == 0u) {
        sybila_gen_norm_res::wide_write_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            reinterpret_cast<const uint4*>(streams_in_bf16),
            reinterpret_cast<const uint4*>(update_bf16),
            reinterpret_cast<const uint4*>(extra_update_bf16),
            reinterpret_cast<const uint16_t*>(write_logit_bf16),
            reinterpret_cast<const uint16_t*>(retention_logit_bf16),
            reinterpret_cast<uint4*>(streams_out_bf16),
            num_tokens, max_forget);
    } else {
        sybila_gen_norm_res::wide_write_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(streams_in_bf16),
            reinterpret_cast<const uint16_t*>(update_bf16),
            reinterpret_cast<const uint16_t*>(extra_update_bf16),
            reinterpret_cast<const uint16_t*>(write_logit_bf16),
            reinterpret_cast<const uint16_t*>(retention_logit_bf16),
            reinterpret_cast<uint16_t*>(streams_out_bf16),
            num_tokens, hidden_size, max_forget);
    }
}

void sybila_mtp_input_shard_norm(
    const int32_t* next_ids, const void* embed_weight,
    const void* visual_embeds_bf16, const int32_t* vis_map,
    const void* target_hidden_bf16, const void* norm_e_w_bf16, const void* norm_h_w_bf16,
    void* out_local_bf16, int32_t num_tokens, int32_t hidden_size, int32_t vocab_size,
    int32_t tp_rank, int32_t tp_size, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_size <= 0 || tp_size <= 0) return;
    const int32_t total_k = 2 * hidden_size;
    const int32_t shard_k = total_k / tp_size;
    const int32_t start_c = tp_rank * shard_k;
    const int32_t end_c   = start_c + shard_k;

    const uintptr_t align = reinterpret_cast<uintptr_t>(embed_weight) |
                            reinterpret_cast<uintptr_t>(visual_embeds_bf16) |
                            reinterpret_cast<uintptr_t>(target_hidden_bf16) |
                            reinterpret_cast<uintptr_t>(norm_e_w_bf16) |
                            reinterpret_cast<uintptr_t>(norm_h_w_bf16) |
                            reinterpret_cast<uintptr_t>(out_local_bf16);
    if (hidden_size == 3072 && (shard_k & 7) == 0 && (start_c & 7) == 0 && (align & 15u) == 0u) {
        sybila_gen_norm_res::mtp_input_shard_norm_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            next_ids,
            reinterpret_cast<const uint4*>(embed_weight),
            reinterpret_cast<const uint4*>(visual_embeds_bf16),
            vis_map,
            reinterpret_cast<const uint4*>(target_hidden_bf16),
            reinterpret_cast<const uint4*>(norm_e_w_bf16),
            reinterpret_cast<const uint4*>(norm_h_w_bf16),
            reinterpret_cast<uint4*>(out_local_bf16),
            num_tokens, vocab_size, start_c >> 3, end_c >> 3, shard_k >> 3, eps);
    } else {
        sybila_gen_norm_res::mtp_input_shard_norm_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            next_ids,
            reinterpret_cast<const uint16_t*>(embed_weight),
            reinterpret_cast<const uint16_t*>(visual_embeds_bf16),
            vis_map,
            reinterpret_cast<const uint16_t*>(target_hidden_bf16),
            reinterpret_cast<const uint16_t*>(norm_e_w_bf16),
            reinterpret_cast<const uint16_t*>(norm_h_w_bf16),
            reinterpret_cast<uint16_t*>(out_local_bf16),
            num_tokens, hidden_size, vocab_size, start_c, end_c, shard_k, eps);
    }
}

void sybila_hc_mix_down_inj(
    const void* h_norm_bf16, const void* w_down_inj, void* d_out_bf16,
    float* inj_out_f32, int32_t num_tokens, hipStream_t stream
) {
    if (num_tokens <= 0) return;
    const unsigned int gx = static_cast<unsigned int>((num_tokens + 7) / 8);
    const unsigned int gy = (inj_out_f32 != nullptr) ? 260u : 256u;
    sybila_gen_norm_res::hc_mix_down_inj_tiled_kernel<<<dim3(gx, gy), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(h_norm_bf16),
        reinterpret_cast<const uint4*>(w_down_inj),
        reinterpret_cast<uint16_t*>(d_out_bf16),
        inj_out_f32,
        num_tokens);
}

void sybila_hc_mix_up_reduce(
    const void* d_bf16, const void* h_norm_bf16, const void* w_up_bf16,
    void* mixed_out_bf16, int32_t num_tokens, hipStream_t stream
) {
    if (num_tokens <= 0) return;
    const unsigned int gx = static_cast<unsigned int>((num_tokens + 3) / 4);
    sybila_gen_norm_res::hc_mix_up_reduce_tiled_kernel<<<dim3(gx, 512u), 64, 0, stream>>>(
        reinterpret_cast<const uint4*>(d_bf16),
        reinterpret_cast<const uint16_t*>(h_norm_bf16),
        reinterpret_cast<const uint4*>(w_up_bf16),
        reinterpret_cast<uint16_t*>(mixed_out_bf16),
        num_tokens);
}

void sybila_hc_mix_down_inj_post_gemm(
    const void* down_inj_gemm_bf16, int32_t stride_n, void* d_out_bf16,
    float* inj_out_f32, int32_t num_tokens, hipStream_t stream
) {
    if (num_tokens <= 0 || stride_n <= 0) return;
    sybila_gen_norm_res::hc_mix_down_inj_post_gemm_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(down_inj_gemm_bf16),
        stride_n, reinterpret_cast<uint16_t*>(d_out_bf16), inj_out_f32);
}

void sybila_hc_inj_4row_bf16(
    const void* h_norm_bf16, const void* w_inj_4x8192_bf16,
    float* inj_out_f32, int32_t num_tokens, hipStream_t stream
) {
    if (num_tokens <= 0 || h_norm_bf16 == nullptr || w_inj_4x8192_bf16 == nullptr || inj_out_f32 == nullptr) return;
    sybila_gen_norm_res::hc_inj_4row_bf16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(h_norm_bf16),
        reinterpret_cast<const uint4*>(w_inj_4x8192_bf16), inj_out_f32);
}

void sybila_hc_mix_up_reduce_post_gemm(
    const void* up_gemm_bf16, const void* h_norm_bf16,
    void* mixed_out_bf16, int32_t num_tokens, hipStream_t stream
) {
    if (num_tokens <= 0) return;
    sybila_gen_norm_res::hc_mix_up_reduce_post_gemm_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(up_gemm_bf16),
        reinterpret_cast<const uint4*>(h_norm_bf16),
        reinterpret_cast<uint4*>(mixed_out_bf16));
}

void sybila_qwen4_mtp_pre_fc_norms(
    const int32_t* next_ids, const void* embed_weight,
    const void* visual_embeds_bf16, const int32_t* vis_map,
    const void* hc_hidden_bf16, const void* norm_embed_w, const void* norm_hidden_w,
    void* out_embed_norm_bf16, void* out_hn_norm_bf16,
    int32_t num_tokens, int32_t vocab_size, hipStream_t stream
) {
    if (num_tokens <= 0 || vocab_size <= 0) return;
    sybila_gen_norm_res::qwen4_mtp_pre_fc_norms_kernel<<<dim3(static_cast<unsigned int>(num_tokens), 2u), 256, 0, stream>>>(
        next_ids,
        reinterpret_cast<const uint4*>(embed_weight),
        reinterpret_cast<const uint4*>(visual_embeds_bf16),
        vis_map,
        reinterpret_cast<const uint4*>(hc_hidden_bf16),
        reinterpret_cast<const uint4*>(norm_embed_w),
        reinterpret_cast<const uint4*>(norm_hidden_w),
        reinterpret_cast<uint4*>(out_embed_norm_bf16),
        reinterpret_cast<uint4*>(out_hn_norm_bf16),
        vocab_size);
}

void sybila_qwen4_mtp_broadcast_add_norm(
    const void* fc_embed_out_bf16, const void* fc_hidden_out_bf16,
    void* h_out_bf16, const void* mtp_attn_hc_norm_w, void* h_norm_out_bf16,
    int32_t num_tokens, hipStream_t stream
) {
    if (num_tokens <= 0) return;
    sybila_gen_norm_res::qwen4_mtp_broadcast_add_norm_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(fc_embed_out_bf16),
        reinterpret_cast<const uint4*>(fc_hidden_out_bf16),
        reinterpret_cast<uint4*>(h_out_bf16),
        reinterpret_cast<const uint4*>(mtp_attn_hc_norm_w),
        reinterpret_cast<uint4*>(h_norm_out_bf16));
}

void sybila_qwen4_mtp_input_fuse(
    const int32_t* next_ids, const void* embed_weight,
    const void* visual_embeds_bf16, const int32_t* vis_map,
    const void* hc_hidden_bf16, const void* norm_embed_w, const void* norm_hidden_w,
    const void* fc_embed_w, const void* fc_hidden_w,
    void* scratch_embed_bf16, void* scratch_hn_bf16, void* h_out_bf16,
    const void* mtp_attn_hc_norm_w, void* h_norm_out_bf16,
    int32_t num_tokens, int32_t vocab_size, hipStream_t stream
) {
    if (num_tokens <= 0 || vocab_size <= 0) return;
    sybila::kernels::generic::sybila_qwen4_mtp_pre_fc_norms(
        next_ids, embed_weight, visual_embeds_bf16, vis_map,
        hc_hidden_bf16, norm_embed_w, norm_hidden_w,
        scratch_embed_bf16, scratch_hn_bf16, num_tokens, vocab_size, stream);

    const unsigned int gx = static_cast<unsigned int>((num_tokens + 3) / 4);
    sybila_gen_norm_res::qwen4_mtp_fc_embed_hidden_add_kernel<<<dim3(gx, 2048u), 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(scratch_embed_bf16),
        reinterpret_cast<const uint4*>(scratch_hn_bf16),
        reinterpret_cast<const uint4*>(fc_embed_w),
        reinterpret_cast<const uint4*>(fc_hidden_w),
        reinterpret_cast<uint16_t*>(h_out_bf16),
        num_tokens);

    if (mtp_attn_hc_norm_w != nullptr && h_norm_out_bf16 != nullptr) {
        sybila::kernels::generic::sybila_gemma_rmsnorm_bf16(
            h_out_bf16, mtp_attn_hc_norm_w, h_norm_out_bf16,
            num_tokens, 8192, 2048, 1.0e-6f, stream);
    }
}

void sybila_mhc_broadcast_and_rmsnorm(
    const void* x_bf16, const void* norm_w_bf16,
    void* residual_4h_bf16, void* out_normed_bf16, float* pre_mix_out,
    int32_t num_tokens, int32_t hidden_size, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    sybila_gen_norm_res::mhc_broadcast_and_rmsnorm_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint16_t*>(norm_w_bf16),
        reinterpret_cast<uint16_t*>(residual_4h_bf16),
        reinterpret_cast<uint16_t*>(out_normed_bf16),
        pre_mix_out, num_tokens, hidden_size, eps);
}

void sybila_mhc_prenorm_sinkhorn(
    const void* x_4h_bf16, const float* fn_w_f32,
    const float* hc_scale_f32, const float* hc_base_f32,
    float* partial_f32, uint32_t* done_cnt,
    float* pre_out, float* post_out, float* comb_out,
    int32_t num_tokens, int32_t k_dim, int32_t g_sp,
    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
    float hc_post_mult, int32_t sinkhorn_repeat, hipStream_t stream
) {
    if (num_tokens <= 0 || k_dim <= 0) return;
    const float inv_rms = 1.0f / float(k_dim);
    const int32_t sr    = (sinkhorn_repeat > 0) ? sinkhorn_repeat : 1;

    const bool fast_zlds = (num_tokens <= 16) && ((k_dim & 3) == 0) &&
                           (partial_f32 != nullptr) && (done_cnt != nullptr) &&
                           ((reinterpret_cast<uintptr_t>(x_4h_bf16) & 7u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(fn_w_f32) & 15u) == 0u);
    if (fast_zlds) {
        int32_t sp = (g_sp > 0) ? g_sp : 20;
        const int32_t max_chunks = ((k_dim >> 2) + 15) >> 4;
        if (sp > max_chunks) sp = max_chunks;
        if (sp < 1) sp = 1;
        const uint2*  x2  = reinterpret_cast<const uint2*>(x_4h_bf16);
        const float4* fn4 = reinterpret_cast<const float4*>(fn_w_f32);
        if (num_tokens <= 6) {
            sybila_gen_norm_res::mhc_prenorm_sinkhorn_zlds_kernel<6><<<static_cast<unsigned int>(sp), 384, 0, stream>>>(
                x2, fn4, hc_scale_f32, hc_base_f32, partial_f32, done_cnt,
                pre_out, post_out, comb_out, num_tokens, k_dim, sp,
                inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sr);
        } else if (num_tokens <= 12) {
            sybila_gen_norm_res::mhc_prenorm_sinkhorn_zlds_kernel<12><<<static_cast<unsigned int>(sp), 384, 0, stream>>>(
                x2, fn4, hc_scale_f32, hc_base_f32, partial_f32, done_cnt,
                pre_out, post_out, comb_out, num_tokens, k_dim, sp,
                inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sr);
        } else {
            sybila_gen_norm_res::mhc_prenorm_sinkhorn_zlds_kernel<16><<<static_cast<unsigned int>(sp), 384, 0, stream>>>(
                x2, fn4, hc_scale_f32, hc_base_f32, partial_f32, done_cnt,
                pre_out, post_out, comb_out, num_tokens, k_dim, sp,
                inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sr);
        }
        return;
    }

    sybila_gen_norm_res::mhc_prenorm_sinkhorn_generic_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_4h_bf16), fn_w_f32,
        hc_scale_f32, hc_base_f32, pre_out, post_out, comb_out,
        num_tokens, k_dim, inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sr);
}

void sybila_mhc_post_only_bf16(
    const void* residual_in, const void* sublayer_out,
    const float* post_mix, const float* comb_mix, void* residual_out,
    int32_t num_tokens, int32_t hidden_size, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    sybila_gen_norm_res::mhc_post_only_bf16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(residual_in),
        reinterpret_cast<const uint16_t*>(sublayer_out),
        post_mix, comb_mix,
        reinterpret_cast<uint16_t*>(residual_out),
        num_tokens, hidden_size);
}

void sybila_mhc_aux_mean_store_bf16(
    const void* residual_4h_bf16, void* aux_staging_3h_bf16,
    int32_t num_tokens, int32_t hidden_size, int32_t aux_slot, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || aux_slot < 0 || aux_slot >= 3) return;
    sybila_gen_norm_res::mhc_aux_mean_store_bf16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(residual_4h_bf16),
        reinterpret_cast<uint16_t*>(aux_staging_3h_bf16),
        num_tokens, hidden_size, aux_slot);
}

__global__ __launch_bounds__(256)
void transpose_groups_bf16_vec8_kernel(
    const uint4* __restrict__ src,
    uint4*       __restrict__ dst,
    int32_t T, int32_t G, int32_t D8, int32_t to_group_major
) {
    const int t = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    if (t >= T || g >= G) return;
    const int64_t tg_off = (int64_t(t) * G + g) * D8;
    const int64_t gt_off = (int64_t(g) * T + t) * D8;
    const uint4* s = src + (to_group_major ? tg_off : gt_off);
    uint4*       d = dst + (to_group_major ? gt_off : tg_off);
    for (int i = static_cast<int>(threadIdx.x); i < D8; i += 256) {
        d[i] = s[i];
    }
}

__global__ __launch_bounds__(256)
void transpose_groups_bf16_scalar_kernel(
    const uint16_t* __restrict__ src,
    uint16_t*       __restrict__ dst,
    int32_t T, int32_t G, int32_t D, int32_t to_group_major
) {
    const int t = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    if (t >= T || g >= G) return;
    const int64_t tg_off = (int64_t(t) * G + g) * D;
    const int64_t gt_off = (int64_t(g) * T + t) * D;
    const uint16_t* s = src + (to_group_major ? tg_off : gt_off);
    uint16_t*       d = dst + (to_group_major ? gt_off : tg_off);
    for (int i = static_cast<int>(threadIdx.x); i < D; i += 256) {
        d[i] = s[i];
    }
}

void sybila_transpose_groups_bf16(
    const void* src_bf16, void* dst_bf16,
    int32_t T, int32_t G, int32_t D, int32_t to_group_major, hipStream_t stream
) {
    if (T <= 0 || G <= 0 || D <= 0 || !src_bf16 || !dst_bf16) return;
    const dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(G));
    if (((D & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(src_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_bf16) & 15u) == 0u)) {
        transpose_groups_bf16_vec8_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint4*>(src_bf16),
            static_cast<uint4*>(dst_bf16),
            T, G, D >> 3, to_group_major);
    } else {
        transpose_groups_bf16_scalar_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(src_bf16),
            static_cast<uint16_t*>(dst_bf16),
            T, G, D, to_group_major);
    }
}

__global__ __launch_bounds__(256)
void overlay_visual_embeds_vec8_kernel(
    const uint4*   __restrict__ visual_embeds,
    const int32_t* __restrict__ vis_map,
    uint4*         __restrict__ hidden,
    int32_t num_tokens, int32_t H8
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_tokens) return;
    const int32_t vidx = vis_map[t];
    if (vidx < 0) return;
    const uint4* src = visual_embeds + static_cast<int64_t>(vidx) * H8;
    uint4*       dst = hidden        + static_cast<int64_t>(t)    * H8;
    for (int i = static_cast<int>(threadIdx.x); i < H8; i += 256) {
        dst[i] = src[i];
    }
}

__global__ __launch_bounds__(256)
void overlay_visual_embeds_scalar_kernel(
    const uint16_t* __restrict__ visual_embeds,
    const int32_t*  __restrict__ vis_map,
    uint16_t*       __restrict__ hidden,
    int32_t num_tokens, int32_t hidden_size
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= num_tokens) return;
    const int32_t vidx = vis_map[t];
    if (vidx < 0) return;
    const uint16_t* src = visual_embeds + static_cast<int64_t>(vidx) * hidden_size;
    uint16_t*       dst = hidden        + static_cast<int64_t>(t)    * hidden_size;
    for (int i = static_cast<int>(threadIdx.x); i < hidden_size; i += 256) {
        dst[i] = src[i];
    }
}

void sybila_overlay_visual_embeds_bf16(
    const void* visual_embeds_bf16, const int32_t* vis_map, void* hidden_bf16,
    int32_t num_tokens, int32_t hidden_size, hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || !visual_embeds_bf16 || !vis_map || !hidden_bf16) return;
    if (((hidden_size & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(visual_embeds_bf16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(hidden_bf16) & 15u) == 0u)) {
        overlay_visual_embeds_vec8_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            static_cast<const uint4*>(visual_embeds_bf16),
            vis_map,
            static_cast<uint4*>(hidden_bf16),
            num_tokens, hidden_size >> 3);
    } else {
        overlay_visual_embeds_scalar_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            static_cast<const uint16_t*>(visual_embeds_bf16),
            vis_map,
            static_cast<uint16_t*>(hidden_bf16),
            num_tokens, hidden_size);
    }
}

} // namespace sybila::kernels::generic
