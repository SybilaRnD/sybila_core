// ============================================================================
// sybila_core: Unified gfx90a Norms, Activations, Clamped Embeddings,
// 3-Stream Wide Residual (NemoChonk), 4-Stream HC (Qwen4) & 4-Stream mHC (DSV4.1)
//
// Exports (include/sybila/ops.h Section A4):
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
//
// Audit Fixes Enforced Permanently:
//   - Audit D1:  `asm volatile("s_waitcnt vmcnt(0)" ::: "memory");` BEFORE `__syncthreads()`
//                ahead of `done_cnt` atomic in `sybila_mhc_prenorm_sinkhorn`!
//   - Audit D10: `#pragma unroll` fixed-index register array in `sybila_mhc_broadcast_and_rmsnorm`
//                -> 0 VGPR/SGPR spills & 0 B scratch!
//   - Audit Q8:  ALL embedding lookups clamp `tok` strictly to `[0, vocab_size - 1]`!
//   - Bank-free `STR = 132` LDS with `uint2` stores in Qwen4 HC/MTP MFMA kernels!
// ============================================================================

#include "sybila/ops.h"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace sybila_norm_res {

using Bf16x4 = short    __attribute__((ext_vector_type(4)));
using Float2 = float    __attribute__((ext_vector_type(2)));
using Float4 = float    __attribute__((ext_vector_type(4)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using Bf16x8_g950 = __bf16 __attribute__((ext_vector_type(8)));
#endif

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t u) {
    uint32_t bits = u << 16;
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t u) {
    uint32_t bits = u & 0xFFFF0000u;
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    uint32_t ua = __builtin_bit_cast(uint32_t, a);
    uint32_t ub = __builtin_bit_cast(uint32_t, b);
    uint32_t ha = ((ua & 0x7FFFFFFFu) > 0x7F800000u)
                      ? (ua | 0x00400000u)
                      : (ua + 0x7FFFu + ((ua >> 16) & 1u));
    uint32_t hb = ((ub & 0x7FFFFFFFu) > 0x7F800000u)
                      ? (ub | 0x00400000u)
                      : (ub + 0x7FFFu + ((ub >> 16) & 1u));
    return __builtin_amdgcn_perm(hb, ha, 0x07060302u);
}

__device__ __forceinline__ void unpack_u4_bf16_to_f32(uint4 v, float out[8]) {
    out[0] = bf16_lo_to_f32(v.x); out[1] = bf16_hi_to_f32(v.x);
    out[2] = bf16_lo_to_f32(v.y); out[3] = bf16_hi_to_f32(v.y);
    out[4] = bf16_lo_to_f32(v.z); out[5] = bf16_hi_to_f32(v.z);
    out[6] = bf16_lo_to_f32(v.w); out[7] = bf16_hi_to_f32(v.w);
}

__device__ __forceinline__ uint4 pack_f32_to_u4_bf16(const float in[8]) {
    return make_uint4(
        f32x2_to_bf16x2_rne(in[0], in[1]),
        f32x2_to_bf16x2_rne(in[2], in[3]),
        f32x2_to_bf16x2_rne(in[4], in[5]),
        f32x2_to_bf16x2_rne(in[6], in[7]));
}

__device__ __forceinline__ Float2 unpack_u32_bf16x2_f2(uint32_t w) {
    uint32_t u0 = w << 16;
    uint32_t u1 = w & 0xFFFF0000u;
    return {__builtin_bit_cast(float, u0), __builtin_bit_cast(float, u1)};
}

// 2x-throughput packed FP32 FMA (v_pk_fma_f32 on CDNA2/3; native v_dot2_f32_bf16 on CDNA4/gfx950!)
__device__ __forceinline__ Float2 dot8_bf16_u4_pk(uint4 a, uint4 b, Float2 acc) {
#if defined(__gfx950__)
    float s0 = acc[0];
    float s1 = acc[1];
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s0) : "v"(a.x), "v"(b.x));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s1) : "v"(a.y), "v"(b.y));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s0) : "v"(a.z), "v"(b.z));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s1) : "v"(a.w), "v"(b.w));
    return {s0, s1};
#else
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.x), unpack_u32_bf16x2_f2(b.x), acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.y), unpack_u32_bf16x2_f2(b.y), acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.z), unpack_u32_bf16x2_f2(b.z), acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.w), unpack_u32_bf16x2_f2(b.w), acc);
    return acc;
#endif
}

__device__ __forceinline__ Float2 dot8_bf16_u4_preunpacked_pk(
    uint4 a, Float2 w0, Float2 w1, Float2 w2, Float2 w3, Float2 acc
) {
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.x), w0, acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.y), w1, acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.z), w2, acc);
    acc = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(a.w), w3, acc);
    return acc;
}

__device__ __forceinline__ Float4 mfma_bf16_k32(
    uint2 a0, uint2 a1, uint2 b0, uint2 b1, Float4 acc
) {
#if defined(__gfx950__)
    const uint4 au = make_uint4(a0.x, a0.y, a1.x, a1.y);
    const uint4 bu = make_uint4(b0.x, b0.y, b1.x, b1.y);
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(
        __builtin_bit_cast(Bf16x8_g950, au),
        __builtin_bit_cast(Bf16x8_g950, bu),
        acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
        __builtin_bit_cast(Bf16x4, a0), __builtin_bit_cast(Bf16x4, b0), acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
        __builtin_bit_cast(Bf16x4, a1), __builtin_bit_cast(Bf16x4, b1), acc, 0, 0, 0);
    return acc;
#endif
}

__device__ __forceinline__ uint4 nt_load_u4(const uint4* p) {
    U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

template <bool NT_LOAD>
__device__ __forceinline__ uint4 load_u4_opt(const uint4* p) {
    if constexpr (NT_LOAD) return nt_load_u4(p);
    return *p;
}

__device__ __forceinline__ float4 nt_load_f4(const float4* p) {
    Float4 v = __builtin_nontemporal_load(reinterpret_cast<const Float4*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void store_u4_as_u2_lds(uint16_t* dst, uint4 v) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[0] = make_uint2(v.x, v.y);
    p[1] = make_uint2(v.z, v.w);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return sybila::kernels::core::safe_sigmoid_f32(x);
}

__device__ __forceinline__ float fast_rcp_nr(float x) {
    if (!(x > 0.0f) || !isfinite(x)) return 0.0f;
    float r = __builtin_amdgcn_rcpf(x);
    return r * (2.0f - x * r);
}

__device__ __forceinline__ int32_t clamp_vocab_id(int32_t tok, int32_t vocab_size) {
    if (tok < 0) return 0;
    if (vocab_size > 0 && tok >= vocab_size) return vocab_size - 1;
    return tok;
}

__device__ __forceinline__ float shfl_xor1_dpp(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    uint32_t r  = __builtin_amdgcn_mov_dpp(vi, 0xB1, 0xF, 0xF, true);
    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__ float shfl_xor2_dpp(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    uint32_t r  = __builtin_amdgcn_mov_dpp(vi, 0x4E, 0xF, 0xF, true);
    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__ float shfl_xor4_swz(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    uint32_t r  = __builtin_amdgcn_ds_swizzle(vi, (4 << 10) | 0x1F);
    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__ float shfl_xor8_swz(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    uint32_t r  = __builtin_amdgcn_ds_swizzle(vi, (8 << 10) | 0x1F);
    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__ float readlane_f32(float v, int src_lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), src_lane));
}

__device__ __forceinline__ int readlane_i32(int v, int src_lane) {
    return __builtin_amdgcn_readlane(v, src_lane);
}

// 1-cycle DPP 16-lane row reduction (ZERO ds_bpermute / ds_swizzle; bijection -> all 16 lanes agree!)
__device__ __forceinline__ float row16_sum_dpp(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x0B1, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x04E, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xF, 0xF, true));
    return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    v = row16_sum_dpp(v);
    return (readlane_f32(v, 0) + readlane_f32(v, 16)) +
           (readlane_f32(v, 32) + readlane_f32(v, 48));
}

// Numerically stable Chan's parallel Welford combine for 1-pass LayerNorm
__device__ __forceinline__ void welford_combine(
    int& na, float& ma, float& m2a,
    int nb,  float mb,  float m2b
) {
    if (nb == 0) return;
    if (na == 0) { na = nb; ma = mb; m2a = m2b; return; }
    const int   n     = na + nb;
    const float delta = mb - ma;
    const float ratio = float(nb) / float(n);
    ma  = fmaf(delta, ratio, ma);
    m2a = fmaf(delta * delta, float(na) * ratio, m2a + m2b);
    na  = n;
}

template <int DppCtrl>
__device__ __forceinline__ void welford_dpp_step(int& n, float& m, float& m2) {
    const int   nb  = __builtin_amdgcn_mov_dpp(n, DppCtrl, 0xF, 0xF, true);
    const float mb  = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, m),  DppCtrl, 0xF, 0xF, true));
    const float m2b = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, m2), DppCtrl, 0xF, 0xF, true));
    welford_combine(n, m, m2, nb, mb, m2b);
}

__device__ __forceinline__ void block_welford_256(
    int n, float m, float m2,
    int s_n[4], float s_m[4], float s_m2[4],
    float& out_mean, float& out_m2
) {
    const int wave = int(threadIdx.x) >> 6;
    const int lane = int(threadIdx.x) & 63;
    welford_dpp_step<0x0B1>(n, m, m2);
    welford_dpp_step<0x04E>(n, m, m2);
    welford_dpp_step<0x141>(n, m, m2);
    welford_dpp_step<0x140>(n, m, m2);

    int   n0 = readlane_i32(n,  0),  n1 = readlane_i32(n, 16);
    int   n2 = readlane_i32(n, 32),  n3 = readlane_i32(n, 48);
    float m0 = readlane_f32(m,  0),  m1 = readlane_f32(m, 16);
    float m2_r = readlane_f32(m, 32), m3 = readlane_f32(m, 48);
    float v0 = readlane_f32(m2, 0),  v1 = readlane_f32(m2, 16);
    float v2 = readlane_f32(m2, 32), v3 = readlane_f32(m2, 48);
    welford_combine(n0, m0, v0, n1, m1, v1);
    welford_combine(n2, m2_r, v2, n3, m3, v3);
    welford_combine(n0, m0, v0, n2, m2_r, v2);

    if (lane == 0) {
        s_n[wave]  = n0;
        s_m[wave]  = m0;
        s_m2[wave] = v0;
    }
    __syncthreads();

    int   bn0 = s_n[0],  bn2 = s_n[2];
    float bm0 = s_m[0],  bm2 = s_m[2];
    float bv0 = s_m2[0], bv2 = s_m2[2];
    welford_combine(bn0, bm0, bv0, s_n[1], s_m[1], s_m2[1]);
    welford_combine(bn2, bm2, bv2, s_n[3], s_m[3], s_m2[3]);
    welford_combine(bn0, bm0, bv0, bn2, bm2, bv2);
    out_mean = bm0;
    out_m2   = (bv0 < 0.0f) ? 0.0f : bv0;
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    constexpr float kLog2E = 1.4426950408889634f;
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp2f(-kLog2E * x));
    }
    const float e = exp2f(kLog2E * x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float fast_silu_f32(float x) {
    constexpr float kLog2E = 1.4426950408889634f;
    if (x >= 0.0f) {
        return x / (1.0f + exp2f(-kLog2E * x));
    }
    const float e = exp2f(kLog2E * x);
    return (x * e) / (1.0f + e);
}

__device__ __forceinline__ float sum6_deterministic(const float s[6]) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + (s[4] + s[5]);
}

template <bool SECOND_BARRIER = true>
__device__ __forceinline__ float block_sum_384(float v, float s_wave[6]) {
    const int wave = int(threadIdx.x) >> 6;
    const int lane = int(threadIdx.x) & 63;
    float wsum = warp_sum_f32(v);
    if (lane == 0) s_wave[wave] = wsum;
    __syncthreads();
    float tot = sum6_deterministic(s_wave);
    if constexpr (SECOND_BARRIER) __syncthreads();
    return tot;
}

template <bool SECOND_BARRIER = true>
__device__ __forceinline__ float block_sum_256(float v, float s_wave[4]) {
    const int wave = int(threadIdx.x) >> 6;
    const int lane = int(threadIdx.x) & 63;
    float wsum = warp_sum_f32(v);
    if (lane == 0) s_wave[wave] = wsum;
    __syncthreads();
    float tot = (s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3]);
    if constexpr (SECOND_BARRIER) __syncthreads();
    return tot;
}

__device__ __forceinline__ void load_bf16_12(const uint16_t* __restrict__ src, int lane, float out[12]) {
    const uint2* p = reinterpret_cast<const uint2*>(src);
    const uint2 a = p[lane * 3 + 0];
    const uint2 b = p[lane * 3 + 1];
    const uint2 c = p[lane * 3 + 2];
    out[0]  = bf16_lo_to_f32(a.x); out[1]  = bf16_hi_to_f32(a.x);
    out[2]  = bf16_lo_to_f32(a.y); out[3]  = bf16_hi_to_f32(a.y);
    out[4]  = bf16_lo_to_f32(b.x); out[5]  = bf16_hi_to_f32(b.x);
    out[6]  = bf16_lo_to_f32(b.y); out[7]  = bf16_hi_to_f32(b.y);
    out[8]  = bf16_lo_to_f32(c.x); out[9]  = bf16_hi_to_f32(c.x);
    out[10] = bf16_lo_to_f32(c.y); out[11] = bf16_hi_to_f32(c.y);
}

__device__ __forceinline__ void store_bf16_12(uint16_t* __restrict__ dst, int lane, const float in[12]) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[lane * 3 + 0] = make_uint2(f32x2_to_bf16x2_rne(in[0],  in[1]),  f32x2_to_bf16x2_rne(in[2],  in[3]));
    p[lane * 3 + 1] = make_uint2(f32x2_to_bf16x2_rne(in[4],  in[5]),  f32x2_to_bf16x2_rne(in[6],  in[7]));
    p[lane * 3 + 2] = make_uint2(f32x2_to_bf16x2_rne(in[8],  in[9]),  f32x2_to_bf16x2_rne(in[10], in[11]));
}

__device__ __forceinline__ void load_read_factors(const uint16_t* __restrict__ read_logit, float f[3]) {
    #pragma unroll
    for (int s = 0; s < 3; ++s) {
        const float r = sigmoid_f32(bf16_to_f32(read_logit[s]));
        f[s] = bf16_to_f32(f32_to_bf16_rne(r));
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
        w[s]   = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[s]));
        ret[s] = fmaf(-max_forget, sigmoid_f32(-bf16_to_f32(retention_logit[s])), 1.0f);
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
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int lane = int(threadIdx.x);

    float x[12], w[12];
    load_bf16_12(x_bf16 + int64_t(t) * 768LL, lane, x);
    load_bf16_12(w_bf16, lane, w);

    float lsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 12; ++i) lsq += x[i] * x[i];
    const float inv_rms = rsqrtf(warp_sum_f32(lsq) * (1.0f / 768.0f) + eps);

    float y[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) y[i] = (x[i] * inv_rms) * w[i];
    store_bf16_12(out_bf16 + int64_t(t) * 768LL, lane, y);
}

__global__ __launch_bounds__(384)
void rmsnorm_bf16_3072_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ w_bf16,
    uint4*       __restrict__ out_bf16,
    int32_t num_tokens, float eps
) {
    __shared__ float s_wave[6];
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
    const float inv_rms = rsqrtf(block_sum_384<false>(lsq, s_wave) * (1.0f / 3072.0f) + eps);

    float y[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = (x[i] * inv_rms) * w[i];
    out_bf16[row_off] = pack_f32_to_u4_bf16(y);
}

template <int MAX_CHUNKS>
__global__ __launch_bounds__(256)
void rmsnorm_bf16_vec8_reg_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ w_bf16,
    uint4*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t dim, float eps
) {
    __shared__ float s_wave[4];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int d8  = dim >> 3;

    const uint4* x4 = x_bf16   + int64_t(t) * d8;
    uint4*       o4 = out_bf16 + int64_t(t) * d8;

    uint4 x_reg[MAX_CHUNKS];
    float lsq = 0.0f;
    #pragma unroll
    for (int u = 0; u < MAX_CHUNKS; ++u) {
        const int i = u * 256 + tid;
        if (i < d8) {
            const uint4 xv = x4[i];
            x_reg[u] = xv;
            float xf[8];
            unpack_u4_bf16_to_f32(xv, xf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) lsq = fmaf(xf[k], xf[k], lsq);
        } else {
            x_reg[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const float inv_rms = rsqrtf(block_sum_256<false>(lsq, s_wave) / float(dim) + eps);

    #pragma unroll
    for (int u = 0; u < MAX_CHUNKS; ++u) {
        const int i = u * 256 + tid;
        if (i < d8) {
            float xf[8], wf[8], yf[8];
            unpack_u4_bf16_to_f32(x_reg[u], xf);
            unpack_u4_bf16_to_f32(w_bf16[i], wf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) yf[k] = (xf[k] * inv_rms) * wf[k];
            o4[i] = pack_f32_to_u4_bf16(yf);
        }
    }
}

__global__ __launch_bounds__(256)
void rmsnorm_bf16_generic_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t dim, float eps
) {
    __shared__ float s_wave[4];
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
            for (int k = 0; k < 8; ++k) lsq = fmaf(xf[k], xf[k], lsq);
        }
        const float inv_rms = rsqrtf(block_sum_256(lsq, s_wave) / float(dim) + eps);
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
            const float v = bf16_to_f32(xr[d]);
            lsq = fmaf(v, v, lsq);
        }
        const float inv_rms = rsqrtf(block_sum_256(lsq, s_wave) / float(dim) + eps);
        for (int d = tid; d < dim; d += 256) {
            const float v = bf16_to_f32(xr[d]);
            orow[d] = f32_to_bf16_rne((v * inv_rms) * bf16_to_f32(w_bf16[d]));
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
    const int lane = int(threadIdx.x);
    for (int64_t bid = int64_t(blockIdx.x); bid < total_blocks; bid += int64_t(gridDim.x)) {
        const int64_t t     = bid / num_groups;
        const int64_t g     = bid - t * num_groups;
        const int64_t g_off = g * 128;
        const int64_t x_off = t * total_dim + g_off;
        const uint32_t xv = reinterpret_cast<const uint32_t*>(x_bf16 + x_off)[lane];
        const uint32_t wv = reinterpret_cast<const uint32_t*>(weight_bf16 + g_off)[lane];
        const float x0 = bf16_lo_to_f32(xv);
        const float x1 = bf16_hi_to_f32(xv);
        const float inv_rms = rsqrtf(warp_sum_f32(x0 * x0 + x1 * x1) * (1.0f / 128.0f) + eps);
        const float y0 = (x0 * inv_rms) * (1.0f + bf16_lo_to_f32(wv));
        const float y1 = (x1 * inv_rms) * (1.0f + bf16_hi_to_f32(wv));
        reinterpret_cast<uint32_t*>(out_bf16 + x_off)[lane] = f32x2_to_bf16x2_rne(y0, y1);
    }
}

__global__ __launch_bounds__(64)
void gemma_rmsnorm_g256_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t total_dim, int32_t num_groups, int64_t total_blocks, float eps
) {
    const int lane = int(threadIdx.x);
    for (int64_t bid = int64_t(blockIdx.x); bid < total_blocks; bid += int64_t(gridDim.x)) {
        const int64_t t     = bid / num_groups;
        const int64_t g     = bid - t * num_groups;
        const int64_t g_off = g * 256;
        const int64_t x_off = t * total_dim + g_off;
        const uint2 xv = reinterpret_cast<const uint2*>(x_bf16 + x_off)[lane];
        const uint2 wv = reinterpret_cast<const uint2*>(weight_bf16 + g_off)[lane];
        const float x0 = bf16_lo_to_f32(xv.x), x1 = bf16_hi_to_f32(xv.x);
        const float x2 = bf16_lo_to_f32(xv.y), x3 = bf16_hi_to_f32(xv.y);
        const float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        const float inv_rms = rsqrtf(warp_sum_f32(sq) * (1.0f / 256.0f) + eps);
        uint2 ov;
        ov.x = f32x2_to_bf16x2_rne((x0 * inv_rms) * (1.0f + bf16_lo_to_f32(wv.x)),
                                   (x1 * inv_rms) * (1.0f + bf16_hi_to_f32(wv.x)));
        ov.y = f32x2_to_bf16x2_rne((x2 * inv_rms) * (1.0f + bf16_lo_to_f32(wv.y)),
                                   (x3 * inv_rms) * (1.0f + bf16_hi_to_f32(wv.y)));
        reinterpret_cast<uint2*>(out_bf16 + x_off)[lane] = ov;
    }
}

__global__ __launch_bounds__(256)
void gemma_rmsnorm_g2048_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t total_dim, int32_t num_groups, int64_t total_blocks, float eps
) {
    __shared__ float s_wave[4];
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
        const float inv_rms = rsqrtf(block_sum_256<false>(sq, s_wave) * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) yf[i] = (xf[i] * inv_rms) * (1.0f + wf[i]);
        reinterpret_cast<uint4*>(out_bf16 + x_off)[tid] = pack_f32_to_u4_bf16(yf);
        if (bid + int64_t(gridDim.x) < total_blocks) __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void gemma_rmsnorm_g8192_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t total_dim, int32_t num_groups, int64_t total_blocks, float eps
) {
    __shared__ float s_wave[4];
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
        const float inv_rms = rsqrtf(block_sum_256<false>(sq, s_wave) * (1.0f / 8192.0f) + eps);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float xf[8], wf[8], yf[8];
            unpack_u4_bf16_to_f32(xv[c], xf);
            unpack_u4_bf16_to_f32(wp[c * 256 + tid], wf);
            #pragma unroll
            for (int i = 0; i < 8; ++i) yf[i] = (xf[i] * inv_rms) * (1.0f + wf[i]);
            op[c * 256 + tid] = pack_f32_to_u4_bf16(yf);
        }
        if (bid + int64_t(gridDim.x) < total_blocks) __syncthreads();
    }
}

// Single-pass register-cached vectorized Gemma RMSNorm for any aligned group_size % 8 == 0 <= 8192
template <int MAX_CHUNKS>
__global__ __launch_bounds__(256)
void gemma_rmsnorm_vec8_reg_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t total_dim, int32_t group_size, int32_t num_groups, int64_t total_blocks, float eps
) {
    __shared__ float s_wave[4];
    const int tid = int(threadIdx.x);
    const int g8  = group_size >> 3;
    for (int64_t bid = int64_t(blockIdx.x); bid < total_blocks; bid += int64_t(gridDim.x)) {
        const int64_t t     = bid / num_groups;
        const int64_t g     = bid - t * num_groups;
        const int64_t g_off = g * group_size;
        const int64_t x_off = t * total_dim + g_off;
        const uint4* xp = reinterpret_cast<const uint4*>(x_bf16 + x_off);
        const uint4* wp = reinterpret_cast<const uint4*>(weight_bf16 + g_off);
        uint4*       op = reinterpret_cast<uint4*>(out_bf16 + x_off);

        uint4 x_reg[MAX_CHUNKS];
        float sq = 0.0f;
        #pragma unroll
        for (int u = 0; u < MAX_CHUNKS; ++u) {
            const int i = u * 256 + tid;
            if (i < g8) {
                const uint4 xv = xp[i];
                x_reg[u] = xv;
                float xf[8];
                unpack_u4_bf16_to_f32(xv, xf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq = fmaf(xf[k], xf[k], sq);
            } else {
                x_reg[u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const float inv_rms = rsqrtf(block_sum_256<false>(sq, s_wave) / float(group_size) + eps);
        #pragma unroll
        for (int u = 0; u < MAX_CHUNKS; ++u) {
            const int i = u * 256 + tid;
            if (i < g8) {
                float xf[8], wf[8], yf[8];
                unpack_u4_bf16_to_f32(x_reg[u], xf);
                unpack_u4_bf16_to_f32(wp[i], wf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) yf[k] = (xf[k] * inv_rms) * (1.0f + wf[k]);
                op[i] = pack_f32_to_u4_bf16(yf);
            }
        }
        if (bid + int64_t(gridDim.x) < total_blocks) __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void gemma_rmsnorm_generic_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t total_dim, int32_t group_size, int32_t num_groups, int64_t total_blocks, float eps
) {
    __shared__ float s_wave[4];
    const int tid = int(threadIdx.x);
    const bool vec8 = ((group_size & 7) == 0) && ((total_dim & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(weight_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    for (int64_t bid = int64_t(blockIdx.x); bid < total_blocks; bid += int64_t(gridDim.x)) {
        const int64_t t     = bid / num_groups;
        const int64_t g     = bid - t * num_groups;
        const int64_t g_off = g * group_size;
        const int64_t x_off = t * total_dim + g_off;
        float sq = 0.0f;
        if (vec8) {
            const int g8 = group_size >> 3;
            const uint4* xp = reinterpret_cast<const uint4*>(x_bf16 + x_off);
            const uint4* wp = reinterpret_cast<const uint4*>(weight_bf16 + g_off);
            uint4*       op = reinterpret_cast<uint4*>(out_bf16 + x_off);
            for (int i = tid; i < g8; i += 256) {
                float xf[8];
                unpack_u4_bf16_to_f32(xp[i], xf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) sq = fmaf(xf[k], xf[k], sq);
            }
            const float inv_rms = rsqrtf(block_sum_256<false>(sq, s_wave) / float(group_size) + eps);
            for (int i = tid; i < g8; i += 256) {
                float xf[8], wf[8], yf[8];
                unpack_u4_bf16_to_f32(xp[i], xf);
                unpack_u4_bf16_to_f32(wp[i], wf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) yf[k] = (xf[k] * inv_rms) * (1.0f + wf[k]);
                op[i] = pack_f32_to_u4_bf16(yf);
            }
        } else {
            for (int d = tid; d < group_size; d += 256) {
                const float f = bf16_to_f32(x_bf16[x_off + d]);
                sq += f * f;
            }
            const float inv_rms = rsqrtf(block_sum_256<false>(sq, s_wave) / float(group_size) + eps);
            for (int d = tid; d < group_size; d += 256) {
                const float x = bf16_to_f32(x_bf16[x_off + d]);
                const float w = bf16_to_f32(weight_bf16[g_off + d]);
                out_bf16[x_off + d] = f32_to_bf16_rne((x * inv_rms) * (1.0f + w));
            }
        }
        if (bid + int64_t(gridDim.x) < total_blocks) __syncthreads();
    }
}

template <int MAX_CHUNKS>
__global__ __launch_bounds__(256)
void layernorm_bf16_vec8_welford_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ weight_bf16,
    const uint4* __restrict__ bias_bf16,
    uint4*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t dim, float eps
) {
    __shared__ int   s_n[4];
    __shared__ float s_m[4];
    __shared__ float s_m2[4];

    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int d8  = dim >> 3;

    const uint4* x4 = x_bf16   + int64_t(t) * d8;
    uint4*       o4 = out_bf16 + int64_t(t) * d8;

    uint4 x_reg[MAX_CHUNKS];
    int   n_loc  = 0;
    float m_loc  = 0.0f;
    float m2_loc = 0.0f;

    #pragma unroll
    for (int u = 0; u < MAX_CHUNKS; ++u) {
        const int i = u * 256 + tid;
        if (i < d8) {
            const uint4 xv = x4[i];
            x_reg[u] = xv;
            float xf[8];
            unpack_u4_bf16_to_f32(xv, xf);
            const float c_mean = (((xf[0] + xf[1]) + (xf[2] + xf[3])) +
                                  ((xf[4] + xf[5]) + (xf[6] + xf[7]))) * 0.125f;
            float c_m2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float d = xf[k] - c_mean;
                c_m2 = fmaf(d, d, c_m2);
            }
            welford_combine(n_loc, m_loc, m2_loc, 8, c_mean, c_m2);
        } else {
            x_reg[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float mean = 0.0f, total_m2 = 0.0f;
    block_welford_256(n_loc, m_loc, m2_loc, s_n, s_m, s_m2, mean, total_m2);
    const float rstd = rsqrtf(total_m2 / float(dim) + eps);

    const bool has_w = (weight_bf16 != nullptr);
    const bool has_b = (bias_bf16   != nullptr);

    #pragma unroll
    for (int u = 0; u < MAX_CHUNKS; ++u) {
        const int i = u * 256 + tid;
        if (i < d8) {
            float xf[8], yf[8];
            unpack_u4_bf16_to_f32(x_reg[u], xf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) yf[k] = (xf[k] - mean) * rstd;
            if (has_w) {
                float wf[8];
                unpack_u4_bf16_to_f32(weight_bf16[i], wf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) yf[k] *= wf[k];
            }
            if (has_b) {
                float bf[8];
                unpack_u4_bf16_to_f32(bias_bf16[i], bf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) yf[k] += bf[k];
            }
            o4[i] = pack_f32_to_u4_bf16(yf);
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
    __shared__ int   s_n[4];
    __shared__ float s_m[4];
    __shared__ float s_m2[4];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const uint16_t* xr   = x_bf16   + int64_t(t) * dim;
    uint16_t*       orow = out_bf16 + int64_t(t) * dim;

    const bool vec8 = ((dim & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(xr) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(orow) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(weight_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(bias_bf16) & 15u) == 0u);

    if (vec8) {
        const int d8 = dim >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr);
        int   n_loc  = 0;
        float m_loc  = 0.0f;
        float m2_loc = 0.0f;
        for (int i = tid; i < d8; i += 256) {
            float xf[8];
            unpack_u4_bf16_to_f32(x4[i], xf);
            const float c_mean = (((xf[0] + xf[1]) + (xf[2] + xf[3])) +
                                  ((xf[4] + xf[5]) + (xf[6] + xf[7]))) * 0.125f;
            float c_m2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float d = xf[k] - c_mean;
                c_m2 = fmaf(d, d, c_m2);
            }
            welford_combine(n_loc, m_loc, m2_loc, 8, c_mean, c_m2);
        }
        float mean = 0.0f, total_m2 = 0.0f;
        block_welford_256(n_loc, m_loc, m2_loc, s_n, s_m, s_m2, mean, total_m2);
        const float rstd = rsqrtf(total_m2 / float(dim) + eps);
        const uint4* w4 = reinterpret_cast<const uint4*>(weight_bf16);
        const uint4* b4 = reinterpret_cast<const uint4*>(bias_bf16);
        uint4*       o4 = reinterpret_cast<uint4*>(orow);
        for (int i = tid; i < d8; i += 256) {
            float xf[8], yf[8];
            unpack_u4_bf16_to_f32(x4[i], xf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) yf[k] = (xf[k] - mean) * rstd;
            if (w4 != nullptr) {
                float wf[8];
                unpack_u4_bf16_to_f32(w4[i], wf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) yf[k] *= wf[k];
            }
            if (b4 != nullptr) {
                float bf[8];
                unpack_u4_bf16_to_f32(b4[i], bf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) yf[k] += bf[k];
            }
            o4[i] = pack_f32_to_u4_bf16(yf);
        }
    } else {
        int   n_loc  = 0;
        float m_loc  = 0.0f;
        float m2_loc = 0.0f;
        for (int d = tid; d < dim; d += 256) {
            const float x = bf16_to_f32(xr[d]);
            ++n_loc;
            const float delta = x - m_loc;
            m_loc  += delta / float(n_loc);
            m2_loc = fmaf(delta, x - m_loc, m2_loc);
        }
        float mean = 0.0f, total_m2 = 0.0f;
        block_welford_256(n_loc, m_loc, m2_loc, s_n, s_m, s_m2, mean, total_m2);
        const float rstd = rsqrtf(total_m2 / float(dim) + eps);
        for (int d = tid; d < dim; d += 256) {
            float y = (bf16_to_f32(xr[d]) - mean) * rstd;
            if (weight_bf16 != nullptr) y *= bf16_to_f32(weight_bf16[d]);
            if (bias_bf16   != nullptr) y += bf16_to_f32(bias_bf16[d]);
            orow[d] = f32_to_bf16_rne(y);
        }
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
    __shared__ float s_wave[6];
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
        const float inv_rms = rsqrtf(block_sum_384<false>(lsq, s_wave) * (1.0f / 3072.0f) + eps);
        float y[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = (rn[i] * inv_rms) * wv[i];
        normed_out_bf16[row_off] = pack_f32_to_u4_bf16(y);
    }
}

template <int MAX_CHUNKS>
__global__ __launch_bounds__(256)
void residual_add_rmsnorm_vec8_reg_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ extra_bf16,
    const uint4*              res_in_bf16,
    const uint4* __restrict__ w_bf16,
    uint4*                    res_out_bf16,
    uint4*       __restrict__ normed_out_bf16,
    int32_t num_tokens, int32_t hidden_size, float eps
) {
    __shared__ float s_wave[4];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int h8  = hidden_size >> 3;

    const int64_t row_off = int64_t(t) * h8;
    const uint4* x4   = x_bf16      + row_off;
    const uint4* ri4  = res_in_bf16 + row_off;
    const uint4* ex4  = (extra_bf16 != nullptr) ? (extra_bf16 + row_off) : nullptr;
    uint4*       ro4  = res_out_bf16 + row_off;
    const bool do_norm = (normed_out_bf16 != nullptr && w_bf16 != nullptr);

    uint4 res_reg[MAX_CHUNKS];
    float lsq = 0.0f;

    #pragma unroll
    for (int u = 0; u < MAX_CHUNKS; ++u) {
        const int i = u * 256 + tid;
        if (i < h8) {
            float xv[8], rv[8];
            unpack_u4_bf16_to_f32(x4[i], xv);
            unpack_u4_bf16_to_f32(ri4[i], rv);
            if (ex4 != nullptr) {
                float ev[8];
                unpack_u4_bf16_to_f32(ex4[i], ev);
                #pragma unroll
                for (int k = 0; k < 8; ++k) rv[k] = rv[k] + xv[k] + ev[k];
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) rv[k] = rv[k] + xv[k];
            }
            const uint4 res_packed = pack_f32_to_u4_bf16(rv);
            ro4[i] = res_packed;
            res_reg[u] = res_packed;
            if (do_norm) {
                float rn[8];
                unpack_u4_bf16_to_f32(res_packed, rn);
                #pragma unroll
                for (int k = 0; k < 8; ++k) lsq = fmaf(rn[k], rn[k], lsq);
            }
        } else {
            res_reg[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    if (do_norm) {
        const float inv_rms = rsqrtf(block_sum_256<false>(lsq, s_wave) / float(hidden_size) + eps);
        uint4* no4 = normed_out_bf16 + row_off;
        #pragma unroll
        for (int u = 0; u < MAX_CHUNKS; ++u) {
            const int i = u * 256 + tid;
            if (i < h8) {
                float rn[8], wv[8], y[8];
                unpack_u4_bf16_to_f32(res_reg[u], rn);
                unpack_u4_bf16_to_f32(w_bf16[i], wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = (rn[k] * inv_rms) * wv[k];
                no4[i] = pack_f32_to_u4_bf16(y);
            }
        }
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
    __shared__ float s_wave[4];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const int64_t row_base = int64_t(t) * hidden_size;
    const bool do_norm = (normed_out_bf16 != nullptr && w_bf16 != nullptr);
    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x_bf16 + row_base) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(res_in_bf16 + row_base) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(res_out_bf16 + row_base) & 15u) == 0u) &&
                      (extra_bf16 == nullptr || (reinterpret_cast<uintptr_t>(extra_bf16 + row_base) & 15u) == 0u) &&
                      (!do_norm || ((reinterpret_cast<uintptr_t>(w_bf16) & 15u) == 0u &&
                                    (reinterpret_cast<uintptr_t>(normed_out_bf16 + row_base) & 15u) == 0u));

    float lsq = 0.0f;
    if (vec8) {
        const int h8 = hidden_size >> 3;
        const uint4* x4  = reinterpret_cast<const uint4*>(x_bf16 + row_base);
        const uint4* ri4 = reinterpret_cast<const uint4*>(res_in_bf16 + row_base);
        const uint4* ex4 = (extra_bf16 != nullptr) ? reinterpret_cast<const uint4*>(extra_bf16 + row_base) : nullptr;
        uint4*       ro4 = reinterpret_cast<uint4*>(res_out_bf16 + row_base);
        for (int i = tid; i < h8; i += 256) {
            float xv[8], rv[8];
            unpack_u4_bf16_to_f32(x4[i], xv);
            unpack_u4_bf16_to_f32(ri4[i], rv);
            if (ex4 != nullptr) {
                float ev[8];
                unpack_u4_bf16_to_f32(ex4[i], ev);
                #pragma unroll
                for (int k = 0; k < 8; ++k) rv[k] = rv[k] + xv[k] + ev[k];
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) rv[k] = rv[k] + xv[k];
            }
            const uint4 res_packed = pack_f32_to_u4_bf16(rv);
            ro4[i] = res_packed;
            if (do_norm) {
                float rn[8];
                unpack_u4_bf16_to_f32(res_packed, rn);
                #pragma unroll
                for (int k = 0; k < 8; ++k) lsq = fmaf(rn[k], rn[k], lsq);
            }
        }
        if (do_norm) {
            const float inv_rms = rsqrtf(block_sum_256(lsq, s_wave) / float(hidden_size) + eps);
            const uint4* w4  = reinterpret_cast<const uint4*>(w_bf16);
            uint4*       no4 = reinterpret_cast<uint4*>(normed_out_bf16 + row_base);
            for (int i = tid; i < h8; i += 256) {
                float rn[8], wv[8], y[8];
                unpack_u4_bf16_to_f32(ro4[i], rn);
                unpack_u4_bf16_to_f32(w4[i], wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = (rn[k] * inv_rms) * wv[k];
                no4[i] = pack_f32_to_u4_bf16(y);
            }
        }
    } else {
        for (int d = tid; d < hidden_size; d += 256) {
            float v = bf16_to_f32(res_in_bf16[row_base + d]) + bf16_to_f32(x_bf16[row_base + d]);
            if (extra_bf16 != nullptr) v += bf16_to_f32(extra_bf16[row_base + d]);
            const uint16_t rb = f32_to_bf16_rne(v);
            res_out_bf16[row_base + d] = rb;
            const float rf = bf16_to_f32(rb);
            lsq = fmaf(rf, rf, lsq);
        }
        if (do_norm) {
            const float inv_rms = rsqrtf(block_sum_256(lsq, s_wave) / float(hidden_size) + eps);
            for (int d = tid; d < hidden_size; d += 256) {
                const float rf = bf16_to_f32(res_out_bf16[row_base + d]);
                normed_out_bf16[row_base + d] = f32_to_bf16_rne((rf * inv_rms) * bf16_to_f32(w_bf16[d]));
            }
        }
    }
}

// ============================================================================
// 2. Activations: Clamped ReLU^2 & SwiGLU (Unclamped or Clamped Limit)
// ============================================================================

__device__ __forceinline__ uint16_t clamped_relu2_elem(uint16_t xb, float clamp_scale, float inv_scale) {
    float x = bf16_to_f32(xb);
    if (isnan(x)) return static_cast<uint16_t>(xb | 0x0040u);
    if (x <= 0.0f) return 0u;
    float c = clamp_scale * tanhf(x * inv_scale);
    float r = (c > 0.0f) ? c : (isnan(c) ? c : 0.0f);
    return f32_to_bf16_rne(r * r);
}

__device__ __forceinline__ uint32_t clamped_relu2_u32(uint32_t pair, float clamp_scale, float inv_scale) {
    uint16_t lo = clamped_relu2_elem(static_cast<uint16_t>(pair & 0xFFFFu), clamp_scale, inv_scale);
    uint16_t hi = clamped_relu2_elem(static_cast<uint16_t>(pair >> 16),     clamp_scale, inv_scale);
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
    return fast_silu_f32(g) * u;
}

__global__ __launch_bounds__(256, 4)
void swiglu_bf16_vec8_kernel(
    const uint16_t* __restrict__ gate_up,
    uint16_t*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t inter_dim, float swiglu_limit
) {
    const int64_t tok = int64_t(blockIdx.x);
    if (tok >= num_tokens) return;
    const int64_t inter8 = inter_dim >> 3;
    const int64_t stride = int64_t(gridDim.y) * 256LL;
    const bool clamp_on  = (swiglu_limit > 0.0f);

    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_up + tok * (2LL * inter_dim));
    const uint4* u_ptr = reinterpret_cast<const uint4*>(gate_up + tok * (2LL * inter_dim) + inter_dim);
    uint4*       o_ptr = reinterpret_cast<uint4*>(out_bf16 + tok * inter_dim);

    for (int64_t j8 = int64_t(blockIdx.y) * 256LL + int64_t(threadIdx.x);
         j8 < inter8; j8 += stride) {
        const uint4 gv = g_ptr[j8];
        const uint4 uv = u_ptr[j8];
        uint4 ov;
        ov.x = f32x2_to_bf16x2_rne(swiglu_elem(bf16_lo_to_f32(gv.x), bf16_lo_to_f32(uv.x), clamp_on, swiglu_limit),
                                   swiglu_elem(bf16_hi_to_f32(gv.x), bf16_hi_to_f32(uv.x), clamp_on, swiglu_limit));
        ov.y = f32x2_to_bf16x2_rne(swiglu_elem(bf16_lo_to_f32(gv.y), bf16_lo_to_f32(uv.y), clamp_on, swiglu_limit),
                                   swiglu_elem(bf16_hi_to_f32(gv.y), bf16_hi_to_f32(uv.y), clamp_on, swiglu_limit));
        ov.z = f32x2_to_bf16x2_rne(swiglu_elem(bf16_lo_to_f32(gv.z), bf16_lo_to_f32(uv.z), clamp_on, swiglu_limit),
                                   swiglu_elem(bf16_hi_to_f32(gv.z), bf16_hi_to_f32(uv.z), clamp_on, swiglu_limit));
        ov.w = f32x2_to_bf16x2_rne(swiglu_elem(bf16_lo_to_f32(gv.w), bf16_lo_to_f32(uv.w), clamp_on, swiglu_limit),
                                   swiglu_elem(bf16_hi_to_f32(gv.w), bf16_hi_to_f32(uv.w), clamp_on, swiglu_limit));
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
        out_bf16[idx] = f32_to_bf16_rne(
            swiglu_elem(bf16_to_f32(row[d]), bf16_to_f32(row[inter_dim + d]), clamp_on, swiglu_limit));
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

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (vec8) {
        const int h8 = hidden_size >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4*       dst4 = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < h8; i += 256) {
            const uint4 v = src4[i];
            dst4[0 * h8 + i] = v;
            dst4[1 * h8 + i] = v;
            dst4[2 * h8 + i] = v;
        }
    } else {
        for (int d = tid; d < hidden_size; d += 256) {
            const uint16_t v = src[d];
            dst[0 * hidden_size + d] = v;
            dst[1 * hidden_size + d] = v;
            dst[2 * hidden_size + d] = v;
        }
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
    __shared__ float s_wave[4];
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
        const float inv_rms = rsqrtf(block_sum_256<false>(local_sq, s_wave) * (1.0f / 2048.0f) + eps);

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

template <int MAX_CHUNKS>
__global__ __launch_bounds__(256)
void embed_widen_4x_norm_vec8_reg_kernel(
    const int32_t* __restrict__ input_ids,
    const uint4*   __restrict__ embed_weight,
    const uint4*   __restrict__ visual_embeds,
    const int32_t* __restrict__ vis_map,
    uint4*         __restrict__ h_out_bf16,
    const uint4*   __restrict__ l0_hc_norm_w,
    uint4*         __restrict__ h_norm_out,
    int32_t num_tokens, int32_t hidden_size, int32_t vocab_size, float eps
) {
    __shared__ float s_wave[4];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int h8  = hidden_size >> 3;

    const int32_t v_idx = (visual_embeds != nullptr && vis_map != nullptr) ? vis_map[t] : -1;
    const uint4* src4 = (v_idx >= 0)
        ? (visual_embeds + int64_t(v_idx) * h8)
        : (embed_weight  + int64_t(clamp_vocab_id(input_ids[t], vocab_size)) * h8);
    uint4* dst4 = h_out_bf16 + int64_t(t) * 4LL * h8;
    const bool do_norm = (l0_hc_norm_w != nullptr && h_norm_out != nullptr);

    uint4 e_reg[MAX_CHUNKS];
    float local_sq = 0.0f;
    #pragma unroll
    for (int u = 0; u < MAX_CHUNKS; ++u) {
        const int i = u * 256 + tid;
        if (i < h8) {
            const uint4 ev = src4[i];
            e_reg[u] = ev;
            dst4[0 * h8 + i] = ev;
            dst4[1 * h8 + i] = ev;
            dst4[2 * h8 + i] = ev;
            dst4[3 * h8 + i] = ev;
            if (do_norm) {
                float xf[8];
                unpack_u4_bf16_to_f32(ev, xf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) local_sq = fmaf(xf[k], xf[k], local_sq);
            }
        } else {
            e_reg[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    if (do_norm) {
        const float inv_rms = rsqrtf(block_sum_256<false>(local_sq, s_wave) / float(hidden_size) + eps);
        uint4* hn4 = h_norm_out + int64_t(t) * 4LL * h8;
        #pragma unroll
        for (int u = 0; u < MAX_CHUNKS; ++u) {
            const int i = u * 256 + tid;
            if (i < h8) {
                float xf[8];
                unpack_u4_bf16_to_f32(e_reg[u], xf);
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    float wf[8], yf[8];
                    unpack_u4_bf16_to_f32(l0_hc_norm_w[int64_t(s) * h8 + i], wf);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) yf[k] = (xf[k] * inv_rms) * (1.0f + wf[k]);
                    hn4[int64_t(s) * h8 + i] = pack_f32_to_u4_bf16(yf);
                }
            }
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
    __shared__ float s_wave[4];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    const int32_t v_idx = (visual_embeds != nullptr && vis_map != nullptr) ? vis_map[t] : -1;
    const uint16_t* src = (v_idx >= 0)
        ? (visual_embeds + int64_t(v_idx) * hidden_size)
        : (embed_weight  + int64_t(clamp_vocab_id(input_ids[t], vocab_size)) * hidden_size);
    uint16_t* dst = h_out_bf16 + int64_t(t) * 4 * hidden_size;
    const bool do_norm = (l0_hc_norm_w != nullptr && h_norm_out != nullptr);

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                      (!do_norm || ((reinterpret_cast<uintptr_t>(l0_hc_norm_w) & 15u) == 0u &&
                                    (reinterpret_cast<uintptr_t>(h_norm_out + int64_t(t) * 4 * hidden_size) & 15u) == 0u));

    float local_sq = 0.0f;
    if (vec8) {
        const int h8 = hidden_size >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4*       dst4 = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < h8; i += 256) {
            const uint4 ev = src4[i];
            dst4[0 * h8 + i] = ev;
            dst4[1 * h8 + i] = ev;
            dst4[2 * h8 + i] = ev;
            dst4[3 * h8 + i] = ev;
            if (do_norm) {
                float xf[8];
                unpack_u4_bf16_to_f32(ev, xf);
                #pragma unroll
                for (int k = 0; k < 8; ++k) local_sq = fmaf(xf[k], xf[k], local_sq);
            }
        }
        if (do_norm) {
            const float inv_rms = rsqrtf(block_sum_256(local_sq, s_wave) / float(hidden_size) + eps);
            const uint4* nw4 = reinterpret_cast<const uint4*>(l0_hc_norm_w);
            uint4*       hn4 = reinterpret_cast<uint4*>(h_norm_out + int64_t(t) * 4 * hidden_size);
            for (int i = tid; i < h8; i += 256) {
                float xf[8];
                unpack_u4_bf16_to_f32(src4[i], xf);
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    float wf[8], yf[8];
                    unpack_u4_bf16_to_f32(nw4[int64_t(s) * h8 + i], wf);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) yf[k] = (xf[k] * inv_rms) * (1.0f + wf[k]);
                    hn4[int64_t(s) * h8 + i] = pack_f32_to_u4_bf16(yf);
                }
            }
        }
    } else {
        for (int d = tid; d < hidden_size; d += 256) {
            const uint16_t v = src[d];
            dst[0 * hidden_size + d] = v;
            dst[1 * hidden_size + d] = v;
            dst[2 * hidden_size + d] = v;
            dst[3 * hidden_size + d] = v;
            const float f = bf16_to_f32(v);
            local_sq = fmaf(f, f, local_sq);
        }
        if (do_norm) {
            const float inv_rms = rsqrtf(block_sum_256(local_sq, s_wave) / float(hidden_size) + eps);
            uint16_t* hn = h_norm_out + int64_t(t) * 4 * hidden_size;
            for (int s = 0; s < 4; ++s) {
                for (int d = tid; d < hidden_size; d += 256) {
                    const float x = bf16_to_f32(src[d]);
                    const float w = bf16_to_f32(l0_hc_norm_w[int64_t(s) * hidden_size + d]);
                    hn[int64_t(s) * hidden_size + d] = f32_to_bf16_rne((x * inv_rms) * (1.0f + w));
                }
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
    __shared__ float s_wave[6];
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
        const float xb  = bf16_to_f32(f32_to_bf16_rne(mix));
        x[i] = xb;
        local_sq += xb * xb;
    }

    float nw[8];
    unpack_u4_bf16_to_f32(norm_w_bf16[tid], nw);

    const float inv_rms = rsqrtf(block_sum_384<false>(local_sq, s_wave) * (1.0f / 3072.0f) + eps);
    float y[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = (x[i] * inv_rms) * nw[i];
    out_bf16[int64_t(t) * 384LL + tid] = pack_f32_to_u4_bf16(y);
}

template <int MAX_CHUNKS>
__global__ __launch_bounds__(256)
void wide_read_rmsnorm_vec8_reg_kernel(
    const uint4*    __restrict__ streams_bf16,
    const uint16_t* __restrict__ read_logit_bf16,
    const uint4*    __restrict__ norm_w_bf16,
    uint4*          __restrict__ out_bf16,
    int32_t num_tokens, int32_t hidden_size, float eps
) {
    __shared__ float s_wave[4];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int h8  = hidden_size >> 3;

    float rf[3];
    load_read_factors(read_logit_bf16, rf);

    const uint4* s_base = streams_bf16 + int64_t(t) * (3LL * h8);
    uint4 x_reg[MAX_CHUNKS];
    float local_sq = 0.0f;

    #pragma unroll
    for (int u = 0; u < MAX_CHUNKS; ++u) {
        const int i = u * 256 + tid;
        if (i < h8) {
            float s0[8], s1[8], s2[8], m[8];
            unpack_u4_bf16_to_f32(s_base[0 * h8 + i], s0);
            unpack_u4_bf16_to_f32(s_base[1 * h8 + i], s1);
            unpack_u4_bf16_to_f32(s_base[2 * h8 + i], s2);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                m[k] = fmaf(rf[2], s2[k], fmaf(rf[1], s1[k], rf[0] * s0[k]));
            }
            const uint4 xp = pack_f32_to_u4_bf16(m);
            x_reg[u] = xp;
            float xb[8];
            unpack_u4_bf16_to_f32(xp, xb);
            #pragma unroll
            for (int k = 0; k < 8; ++k) local_sq = fmaf(xb[k], xb[k], local_sq);
        } else {
            x_reg[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const float inv_rms = rsqrtf(block_sum_256<false>(local_sq, s_wave) / float(hidden_size) + eps);
    uint4* dst4 = out_bf16 + int64_t(t) * h8;

    #pragma unroll
    for (int u = 0; u < MAX_CHUNKS; ++u) {
        const int i = u * 256 + tid;
        if (i < h8) {
            float xb[8], nw[8], y[8];
            unpack_u4_bf16_to_f32(x_reg[u], xb);
            unpack_u4_bf16_to_f32(norm_w_bf16[i], nw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) y[k] = (xb[k] * inv_rms) * nw[k];
            dst4[i] = pack_f32_to_u4_bf16(y);
        }
    }
}

__global__ __launch_bounds__(256)
void wide_read_rmsnorm_generic_kernel(
    const uint16_t* __restrict__ streams_bf16,
    const uint16_t* __restrict__ read_logit_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t num_tokens, int32_t hidden_size, float eps
) {
    __shared__ float s_wave[4];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);

    float rf[3];
    load_read_factors(read_logit_bf16, rf);

    const uint16_t* sb  = streams_bf16 + int64_t(t) * 3 * hidden_size;
    uint16_t*       dst = out_bf16     + int64_t(t) * hidden_size;
    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(sb) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(norm_w_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);

    float local_sq = 0.0f;
    if (vec8) {
        const int h8 = hidden_size >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(sb);
        for (int i = tid; i < h8; i += 256) {
            float s0[8], s1[8], s2[8];
            unpack_u4_bf16_to_f32(s4[0 * h8 + i], s0);
            unpack_u4_bf16_to_f32(s4[1 * h8 + i], s1);
            unpack_u4_bf16_to_f32(s4[2 * h8 + i], s2);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mix = fmaf(rf[2], s2[k], fmaf(rf[1], s1[k], rf[0] * s0[k]));
                const float xb  = bf16_to_f32(f32_to_bf16_rne(mix));
                local_sq = fmaf(xb, xb, local_sq);
            }
        }
        const float inv_rms = rsqrtf(block_sum_256(local_sq, s_wave) / float(hidden_size) + eps);
        const uint4* nw4  = reinterpret_cast<const uint4*>(norm_w_bf16);
        uint4*       dst4 = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < h8; i += 256) {
            float s0[8], s1[8], s2[8], nw[8], y[8];
            unpack_u4_bf16_to_f32(s4[0 * h8 + i], s0);
            unpack_u4_bf16_to_f32(s4[1 * h8 + i], s1);
            unpack_u4_bf16_to_f32(s4[2 * h8 + i], s2);
            unpack_u4_bf16_to_f32(nw4[i], nw);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mix = fmaf(rf[2], s2[k], fmaf(rf[1], s1[k], rf[0] * s0[k]));
                const float xb  = bf16_to_f32(f32_to_bf16_rne(mix));
                y[k] = (xb * inv_rms) * nw[k];
            }
            dst4[i] = pack_f32_to_u4_bf16(y);
        }
    } else {
        for (int d = tid; d < hidden_size; d += 256) {
            const float mix = fmaf(rf[2], bf16_to_f32(sb[2 * hidden_size + d]),
                              fmaf(rf[1], bf16_to_f32(sb[1 * hidden_size + d]),
                                   rf[0] * bf16_to_f32(sb[d])));
            const float xb = bf16_to_f32(f32_to_bf16_rne(mix));
            local_sq = fmaf(xb, xb, local_sq);
        }
        const float inv_rms = rsqrtf(block_sum_256(local_sq, s_wave) / float(hidden_size) + eps);
        for (int d = tid; d < hidden_size; d += 256) {
            const float mix = fmaf(rf[2], bf16_to_f32(sb[2 * hidden_size + d]),
                              fmaf(rf[1], bf16_to_f32(sb[1 * hidden_size + d]),
                                   rf[0] * bf16_to_f32(sb[d])));
            const float xb = bf16_to_f32(f32_to_bf16_rne(mix));
            dst[d] = f32_to_bf16_rne((xb * inv_rms) * bf16_to_f32(norm_w_bf16[d]));
        }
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
    __shared__ float s_wave1[6];
    __shared__ float s_wave2[6];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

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
        const float xb1 = bf16_to_f32(f32_to_bf16_rne(m1));
        x1[i] = xb1; sq1 += xb1 * xb1;

        const float m2  = fmaf(rf2[2], s2[i], fmaf(rf2[1], s1[i], rf2[0] * s0[i]));
        const float xb2 = bf16_to_f32(f32_to_bf16_rne(m2));
        x2[i] = xb2; sq2 += xb2 * xb2;
    }

    float nw1[8], nw2[8];
    unpack_u4_bf16_to_f32(norm_w1_bf16[tid], nw1);
    unpack_u4_bf16_to_f32(norm_w2_bf16[tid], nw2);

    const float ws1 = warp_sum_f32(sq1);
    const float ws2 = warp_sum_f32(sq2);
    if (lane == 0) { s_wave1[wave] = ws1; s_wave2[wave] = ws2; }
    __syncthreads();

    const float inv1 = rsqrtf(sum6_deterministic(s_wave1) * (1.0f / 3072.0f) + eps);
    const float inv2 = rsqrtf(sum6_deterministic(s_wave2) * (1.0f / 3072.0f) + eps);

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

// Single-launch, single-pass register-cached dual-read Wide RMSNorm for any aligned hidden_size <= 8192
// Bit-exact with wide_read_rmsnorm_vec8_reg_kernel!
template <int MAX_CHUNKS>
__global__ __launch_bounds__(256)
void wide_dual_read_rmsnorm_vec8_reg_kernel(
    const uint4*    __restrict__ streams_bf16,
    const uint16_t* __restrict__ read_logit1_bf16,
    const uint4*    __restrict__ norm_w1_bf16,
    uint4*          __restrict__ out1_bf16,
    const uint16_t* __restrict__ read_logit2_bf16,
    const uint4*    __restrict__ norm_w2_bf16,
    uint4*          __restrict__ out2_bf16,
    int32_t num_tokens, int32_t hidden_size, float eps
) {
    __shared__ float s_wave1[4];
    __shared__ float s_wave2[4];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int h8   = hidden_size >> 3;

    float rf1[3], rf2[3];
    load_read_factors(read_logit1_bf16, rf1);
    load_read_factors(read_logit2_bf16, rf2);

    const uint4* s_base = streams_bf16 + int64_t(t) * (3LL * h8);
    uint4 x1_reg[MAX_CHUNKS];
    uint4 x2_reg[MAX_CHUNKS];
    float sq1 = 0.0f, sq2 = 0.0f;

    #pragma unroll
    for (int u = 0; u < MAX_CHUNKS; ++u) {
        const int i = u * 256 + tid;
        if (i < h8) {
            float s0[8], s1[8], s2[8], m1[8], m2[8];
            unpack_u4_bf16_to_f32(s_base[0 * h8 + i], s0);
            unpack_u4_bf16_to_f32(s_base[1 * h8 + i], s1);
            unpack_u4_bf16_to_f32(s_base[2 * h8 + i], s2);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                m1[k] = fmaf(rf1[2], s2[k], fmaf(rf1[1], s1[k], rf1[0] * s0[k]));
                m2[k] = fmaf(rf2[2], s2[k], fmaf(rf2[1], s1[k], rf2[0] * s0[k]));
            }
            const uint4 xp1 = pack_f32_to_u4_bf16(m1);
            const uint4 xp2 = pack_f32_to_u4_bf16(m2);
            x1_reg[u] = xp1;
            x2_reg[u] = xp2;
            float xb1[8], xb2[8];
            unpack_u4_bf16_to_f32(xp1, xb1);
            unpack_u4_bf16_to_f32(xp2, xb2);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sq1 = fmaf(xb1[k], xb1[k], sq1);
                sq2 = fmaf(xb2[k], xb2[k], sq2);
            }
        } else {
            x1_reg[u] = make_uint4(0u, 0u, 0u, 0u);
            x2_reg[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const float ws1 = warp_sum_f32(sq1);
    const float ws2 = warp_sum_f32(sq2);
    if (lane == 0) { s_wave1[wave] = ws1; s_wave2[wave] = ws2; }
    __syncthreads();

    const float inv1 = rsqrtf(((s_wave1[0] + s_wave1[1]) + (s_wave1[2] + s_wave1[3])) / float(hidden_size) + eps);
    const float inv2 = rsqrtf(((s_wave2[0] + s_wave2[1]) + (s_wave2[2] + s_wave2[3])) / float(hidden_size) + eps);
    uint4* dst1 = out1_bf16 + int64_t(t) * h8;
    uint4* dst2 = out2_bf16 + int64_t(t) * h8;

    #pragma unroll
    for (int u = 0; u < MAX_CHUNKS; ++u) {
        const int i = u * 256 + tid;
        if (i < h8) {
            float xb1[8], xb2[8], nw1[8], nw2[8], y1[8], y2[8];
            unpack_u4_bf16_to_f32(x1_reg[u], xb1);
            unpack_u4_bf16_to_f32(x2_reg[u], xb2);
            unpack_u4_bf16_to_f32(norm_w1_bf16[i], nw1);
            unpack_u4_bf16_to_f32(norm_w2_bf16[i], nw2);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                y1[k] = (xb1[k] * inv1) * nw1[k];
                y2[k] = (xb2[k] * inv2) * nw2[k];
            }
            dst1[i] = pack_f32_to_u4_bf16(y1);
            dst2[i] = pack_f32_to_u4_bf16(y2);
        }
    }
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

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(urow) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(si) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(so) & 15u) == 0u) &&
                      (erow == nullptr || (reinterpret_cast<uintptr_t>(erow) & 15u) == 0u);

    if (vec8) {
        const int h8 = hidden_size >> 3;
        const uint4* u4  = reinterpret_cast<const uint4*>(urow);
        const uint4* e4  = (erow != nullptr) ? reinterpret_cast<const uint4*>(erow) : nullptr;
        const uint4* si4 = reinterpret_cast<const uint4*>(si);
        uint4*       so4 = reinterpret_cast<uint4*>(so);
        for (int i = tid; i < h8; i += 256) {
            float u[8];
            unpack_u4_bf16_to_f32(u4[i], u);
            if (e4 != nullptr) {
                float ex[8];
                unpack_u4_bf16_to_f32(e4[i], ex);
                #pragma unroll
                for (int k = 0; k < 8; ++k) u[k] += ex[k];
            }
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                float sv[8], nv[8];
                unpack_u4_bf16_to_f32(si4[s * h8 + i], sv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) nv[k] = fmaf(u[k], wf[s], sv[k] * rf[s]);
                so4[s * h8 + i] = pack_f32_to_u4_bf16(nv);
            }
        }
    } else {
        for (int d = tid; d < hidden_size; d += 256) {
            float u = bf16_to_f32(urow[d]);
            if (erow != nullptr) u += bf16_to_f32(erow[d]);
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const float sv = bf16_to_f32(si[s * hidden_size + d]);
                so[s * hidden_size + d] = f32_to_bf16_rne(fmaf(u, wf[s], sv * rf[s]));
            }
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
    __shared__ float s_wave[6];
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
        const float inv_rms = rsqrtf(block_sum_384(lsq, s_wave) * (1.0f / 3072.0f) + eps);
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
        const float inv_rms = rsqrtf(block_sum_384(lsq, s_wave) * (1.0f / 3072.0f) + eps);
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
    __shared__ float s_wave[4];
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
            const float f = bf16_to_f32(esrc[d]);
            lsq += f * f;
        }
        const float inv_rms = rsqrtf(block_sum_256(lsq, s_wave) / float(hidden_size) + eps);
        for (int d = tid; d < hidden_size; d += 256) {
            if (d >= start_c && d < end_c) {
                out_row[d - start_c] = f32_to_bf16_rne((bf16_to_f32(esrc[d]) * inv_rms) * bf16_to_f32(norm_e_w[d]));
            }
        }
    }

    if (end_c > hidden_size) {
        const uint16_t* hsrc = target_hidden + int64_t(t) * hidden_size;
        float lsq = 0.0f;
        for (int d = tid; d < hidden_size; d += 256) {
            const float f = bf16_to_f32(hsrc[d]);
            lsq += f * f;
        }
        const float inv_rms = rsqrtf(block_sum_256(lsq, s_wave) / float(hidden_size) + eps);
        for (int d = tid; d < hidden_size; d += 256) {
            const int g = hidden_size + d;
            if (g >= start_c && g < end_c) {
                out_row[g - start_c] = f32_to_bf16_rne((bf16_to_f32(hsrc[d]) * inv_rms) * bf16_to_f32(norm_h_w[d]));
            }
        }
    }
}

// ============================================================================
// 5. 4-Stream HyperConnection (Qwen4) & Qwen4 MTP Input Fusion
//    (Bank-free STR=132 LDS + uint2 stores in MFMA + clamped vocab IDs!)
// ============================================================================

// Multi-T weight-reuse HC4 down+inj (8192 -> 256+4): streams w_down_inj ONCE from HBM (nt_load_u4),
// unpacks ONCE on CDNA2/3, accumulates Float2 acc[M_FIXED] via v_pk_fma_f32 (v_dot2_f32_bf16 on gfx950)!
template <int M_FIXED>
__global__ __launch_bounds__(256, 4)
void hc_mix_down_inj_small_m_kernel(
    const uint4* __restrict__ h_norm,
    const uint4* __restrict__ w_down_inj,
    uint16_t*    __restrict__ d_out_bf16,
    float*       __restrict__ inj_out_f32,
    int32_t num_tokens
) {
    static_assert(M_FIXED >= 1 && M_FIXED <= 8, "M_FIXED in 1..8");
    (void)num_tokens;
    constexpr int K8 = 1024;
    const int n     = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;

    const uint4* w_row = w_down_inj + int64_t(n) * K8;
    uint4 w_cur = nt_load_u4(w_row + tid);

    Float2 acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = {0.0f, 0.0f};

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint4 w_next = (c + 1 < 4) ? nt_load_u4(w_row + (c + 1) * 256 + tid) : make_uint4(0u, 0u, 0u, 0u);
        const int kc = c * 256 + tid;
#if defined(__gfx950__)
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            acc[m] = dot8_bf16_u4_pk(h_norm[int64_t(m) * K8 + kc], w_cur, acc[m]);
        }
#else
        const Float2 w0 = unpack_u32_bf16x2_f2(w_cur.x);
        const Float2 w1 = unpack_u32_bf16x2_f2(w_cur.y);
        const Float2 w2 = unpack_u32_bf16x2_f2(w_cur.z);
        const Float2 w3 = unpack_u32_bf16x2_f2(w_cur.w);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            acc[m] = dot8_bf16_u4_preunpacked_pk(h_norm[int64_t(m) * K8 + kc], w0, w1, w2, w3, acc[m]);
        }
#endif
        w_cur = w_next;
    }

    __shared__ float smem[4 * M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float wsum = warp_sum_f32(acc[m][0] + acc[m][1]);
        if (lane == 0) smem[wave * M_FIXED + m] = wsum;
    }
    __syncthreads();

    if (tid < M_FIXED) {
        const float tot = (smem[0 * M_FIXED + tid] + smem[1 * M_FIXED + tid])
                        + (smem[2 * M_FIXED + tid] + smem[3 * M_FIXED + tid]);
        if (n < 256) {
            d_out_bf16[int64_t(tid) * 256 + n] = f32_to_bf16_rne(fast_silu_f32(tot * 0.25f));
        } else if (inj_out_f32 != nullptr) {
            inj_out_f32[int64_t(tid) * 4 + (n - 256)] = 2.0f * fast_sigmoid_f32(tot * 0.25f);
        }
    }
}

template <bool NT_LOAD>
__global__ __launch_bounds__(64, 2)
void hc_mix_down_inj_1w_kernel(
    const uint4* __restrict__ h_norm,
    const uint4* __restrict__ w_down_inj,
    uint16_t*    __restrict__ d_out_bf16,
    float*       __restrict__ inj_out_f32,
    int32_t num_tokens
) {
    constexpr int K8  = 1024;
    constexpr int BK8 = 16;
    constexpr int STR = 132; // Bank-conflict-free LDS stride (264B = 8B aligned -> use uint2 stores!)

    const int lane   = int(threadIdx.x);
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int m_base = int(blockIdx.x) * 16; // grid.x -> safe for >65535 tokens!
    const int n_tile = int(blockIdx.y);      // 0..16
    const int n_w    = n_tile * 16;

    __shared__ uint16_t s_x[16][STR];
    __shared__ uint16_t s_w[16][STR];

    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 w_pref[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int wr = n_w + s * 4 + r4;
        w_pref[s] = (wr < 260) ? load_u4_opt<NT_LOAD>(w_down_inj + int64_t(wr) * K8 + k16) : make_uint4(0u, 0u, 0u, 0u);
    }

    for (int kb = 0; kb < K8; kb += BK8) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int xr = s * 4 + r4;
            const int mr = m_base + xr;
            const uint4 xv = (mr < num_tokens) ? h_norm[int64_t(mr) * K8 + kb + k16] : make_uint4(0u, 0u, 0u, 0u);
            store_u4_as_u2_lds(&s_x[xr][k16 * 8], xv);
            store_u4_as_u2_lds(&s_w[xr][k16 * 8], w_pref[s]);
        }
        __builtin_amdgcn_wave_barrier();

        if (kb + BK8 < K8) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int wr = n_w + s * 4 + r4;
                w_pref[s] = (wr < 260)
                    ? load_u4_opt<NT_LOAD>(w_down_inj + int64_t(wr) * K8 + kb + BK8 + k16)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        #pragma unroll
        for (int ks2 = 0; ks2 < 4; ++ks2) {
            const uint2 a0 = *reinterpret_cast<const uint2*>(&s_x[lcol][ks2 * 32 + lgrp * 4]);
            const uint2 a1 = *reinterpret_cast<const uint2*>(&s_x[lcol][ks2 * 32 + 16 + lgrp * 4]);
            const uint2 b0 = *reinterpret_cast<const uint2*>(&s_w[lcol][ks2 * 32 + lgrp * 4]);
            const uint2 b1 = *reinterpret_cast<const uint2*>(&s_w[lcol][ks2 * 32 + 16 + lgrp * 4]);
            acc = mfma_bf16_k32(a0, a1, b0, b1, acc);
        }
        __builtin_amdgcn_wave_barrier();
    }

    if (n_tile < 16) {
        const int col = n_w + lcol;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = m_base + lgrp * 4 + i;
            if (row < num_tokens) {
                d_out_bf16[int64_t(row) * 256 + col] = f32_to_bf16_rne(fast_silu_f32(acc[i] * 0.25f));
            }
        }
    } else if (inj_out_f32 != nullptr && lcol < 4) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = m_base + lgrp * 4 + i;
            if (row < num_tokens) {
                inj_out_f32[int64_t(row) * 4 + lcol] = 2.0f * fast_sigmoid_f32(acc[i] * 0.25f);
            }
        }
    }
}

// Multi-T weight-reuse HC4 up+reduce (256 -> 8192 -> 2048) for T in {1..8}:
// Streams w_up_bf16 (4.19 MB) ONCE from HBM (nt_load_u4, software-prefetched across s=0..3),
// unpacks ONCE on CDNA2/3, accumulates via Float2 v_pk_fma_f32 (v_dot2_f32_bf16 on gfx950)!
// Grid: dim3(512), Block: 64 -> 512 waves saturating MI250/MI300X/MI355X with 0 LDS, 0 barriers, 0 spills!
template <int T_FIXED>
__global__ __launch_bounds__(64, 4)
void hc_mix_up_reduce_small_t_kernel(
    const uint4*    __restrict__ d_bf16,
    const uint16_t* __restrict__ h_norm_bf16,
    const uint4*    __restrict__ w_up_bf16,
    uint16_t*       __restrict__ mixed_out_bf16
) {
    static_assert(T_FIXED >= 1 && T_FIXED <= 8, "T_FIXED in 1..8");
    constexpr int K8 = 32;
    const int lane        = int(threadIdx.x);
    const int row_in_wave = lane >> 4;
    const int k_sub       = lane & 15;
    const int col         = int(blockIdx.x) * 4 + row_in_wave;

    [[maybe_unused]] uint4 d0_reg[(T_FIXED <= 3) ? T_FIXED : 1];
    [[maybe_unused]] uint4 d1_reg[(T_FIXED <= 3) ? T_FIXED : 1];
    if constexpr (T_FIXED <= 3) {
        #pragma unroll
        for (int t = 0; t < T_FIXED; ++t) {
            d0_reg[t] = d_bf16[int64_t(t) * K8 + k_sub];
            d1_reg[t] = d_bf16[int64_t(t) * K8 + 16 + k_sub];
        }
    }

    float sum_out[T_FIXED];
    #pragma unroll
    for (int t = 0; t < T_FIXED; ++t) sum_out[t] = 0.0f;

    const uint4* w_row0 = w_up_bf16 + int64_t(col) * K8;
    uint4 w0_cur = nt_load_u4(w_row0 + k_sub);
    uint4 w1_cur = nt_load_u4(w_row0 + 16 + k_sub);

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 w0_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (s + 1 < 4) {
            const uint4* w_row_n = w_up_bf16 + int64_t((s + 1) * 2048 + col) * K8;
            w0_nxt = nt_load_u4(w_row_n + k_sub);
            w1_nxt = nt_load_u4(w_row_n + 16 + k_sub);
        }

#if !defined(__gfx950__)
        const Float2 w0_0 = unpack_u32_bf16x2_f2(w0_cur.x), w0_1 = unpack_u32_bf16x2_f2(w0_cur.y);
        const Float2 w0_2 = unpack_u32_bf16x2_f2(w0_cur.z), w0_3 = unpack_u32_bf16x2_f2(w0_cur.w);
        const Float2 w1_0 = unpack_u32_bf16x2_f2(w1_cur.x), w1_1 = unpack_u32_bf16x2_f2(w1_cur.y);
        const Float2 w1_2 = unpack_u32_bf16x2_f2(w1_cur.z), w1_3 = unpack_u32_bf16x2_f2(w1_cur.w);
#endif

        #pragma unroll
        for (int t = 0; t < T_FIXED; ++t) {
            uint4 d0, d1;
            if constexpr (T_FIXED <= 3) {
                d0 = d0_reg[t];
                d1 = d1_reg[t];
            } else {
                d0 = d_bf16[int64_t(t) * K8 + k_sub];
                d1 = d_bf16[int64_t(t) * K8 + 16 + k_sub];
            }
            Float2 acc = {0.0f, 0.0f};
#if defined(__gfx950__)
            acc = dot8_bf16_u4_pk(d0, w0_cur, acc);
            acc = dot8_bf16_u4_pk(d1, w1_cur, acc);
#else
            acc = dot8_bf16_u4_preunpacked_pk(d0, w0_0, w0_1, w0_2, w0_3, acc);
            acc = dot8_bf16_u4_preunpacked_pk(d1, w1_0, w1_1, w1_2, w1_3, acc);
#endif
            const float dot = row16_sum_dpp(acc[0] + acc[1]);
            if (k_sub == 0) {
                const float hn = bf16_to_f32(h_norm_bf16[int64_t(t) * 8192 + s * 2048 + col]);
                sum_out[t] = fmaf(fast_sigmoid_f32(dot), hn, sum_out[t]);
            }
        }
        w0_cur = w0_nxt;
        w1_cur = w1_nxt;
    }

    if (k_sub == 0) {
        #pragma unroll
        for (int t = 0; t < T_FIXED; ++t) {
            mixed_out_bf16[int64_t(t) * 2048 + col] = f32_to_bf16_rne(sum_out[t] * 0.25f);
        }
    }
}

template <bool NT_LOAD>
__global__ __launch_bounds__(64, 4)
void hc_mix_up_reduce_1w_kernel(
    const uint4*    __restrict__ d_bf16,
    const uint16_t* __restrict__ h_norm_bf16,
    const uint4*    __restrict__ w_up_bf16,
    uint16_t*       __restrict__ mixed_out_bf16,
    int32_t num_tokens
) {
    constexpr int K8  = 32;
    constexpr int STR = 132;

    const int lane   = int(threadIdx.x);
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int m_base = int(blockIdx.x) * 16;
    const int j0     = int(blockIdx.y) * 16;

    __shared__ uint16_t s_buf[16][STR];

    uint2 a_reg0[8], a_reg1[8];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int xr = s * 4 + r4;
        const int mr = m_base + xr;
        store_u4_as_u2_lds(&s_buf[xr][k16 * 8],
            (mr < num_tokens) ? d_bf16[int64_t(mr) * K8 + k16] : make_uint4(0u, 0u, 0u, 0u));
    }
    __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        a_reg0[ks] = *reinterpret_cast<const uint2*>(&s_buf[lcol][ks * 16 + lgrp * 4]);
    }
    __builtin_amdgcn_wave_barrier();

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int xr = s * 4 + r4;
        const int mr = m_base + xr;
        store_u4_as_u2_lds(&s_buf[xr][k16 * 8],
            (mr < num_tokens) ? d_bf16[int64_t(mr) * K8 + 16 + k16] : make_uint4(0u, 0u, 0u, 0u));
    }
    __builtin_amdgcn_wave_barrier();
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        a_reg1[ks] = *reinterpret_cast<const uint2*>(&s_buf[lcol][ks * 16 + lgrp * 4]);
    }
    __builtin_amdgcn_wave_barrier();

    float sum_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int col = j0 + lcol;

    uint4 w_pref0[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        w_pref0[s] = load_u4_opt<NT_LOAD>(w_up_bf16 + int64_t(j0 + s * 4 + r4) * K8 + k16);
    }

    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const int w_base = st * 2048 + j0;
        Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            store_u4_as_u2_lds(&s_buf[s * 4 + r4][k16 * 8], w_pref0[s]);
        }
        __builtin_amdgcn_wave_barrier();

        uint4 w_pref1[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            w_pref1[s] = load_u4_opt<NT_LOAD>(w_up_bf16 + int64_t(w_base + s * 4 + r4) * K8 + 16 + k16);
        }

        #pragma unroll
        for (int ks2 = 0; ks2 < 4; ++ks2) {
            const uint2 b0 = *reinterpret_cast<const uint2*>(&s_buf[lcol][ks2 * 32 + lgrp * 4]);
            const uint2 b1 = *reinterpret_cast<const uint2*>(&s_buf[lcol][ks2 * 32 + 16 + lgrp * 4]);
            acc = mfma_bf16_k32(a_reg0[ks2 * 2], a_reg0[ks2 * 2 + 1], b0, b1, acc);
        }
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            store_u4_as_u2_lds(&s_buf[s * 4 + r4][k16 * 8], w_pref1[s]);
        }
        __builtin_amdgcn_wave_barrier();

        if (st + 1 < 4) {
            const int next_w_base = (st + 1) * 2048 + j0;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                w_pref0[s] = load_u4_opt<NT_LOAD>(w_up_bf16 + int64_t(next_w_base + s * 4 + r4) * K8 + k16);
            }
        }

        #pragma unroll
        for (int ks2 = 0; ks2 < 4; ++ks2) {
            const uint2 b0 = *reinterpret_cast<const uint2*>(&s_buf[lcol][ks2 * 32 + lgrp * 4]);
            const uint2 b1 = *reinterpret_cast<const uint2*>(&s_buf[lcol][ks2 * 32 + 16 + lgrp * 4]);
            acc = mfma_bf16_k32(a_reg1[ks2 * 2], a_reg1[ks2 * 2 + 1], b0, b1, acc);
        }
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = m_base + lgrp * 4 + i;
            if (row < num_tokens) {
                const float wm = fast_sigmoid_f32(acc[i]);
                const float hn = bf16_to_f32(h_norm_bf16[int64_t(row) * 8192 + st * 2048 + col]);
                sum_out[i] = fmaf(wm, hn, sum_out[i]);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m_base + lgrp * 4 + i;
        if (row < num_tokens) {
            mixed_out_bf16[int64_t(row) * 2048 + col] = f32_to_bf16_rne(sum_out[i] * 0.25f);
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
        const float v = bf16_to_f32(row[tid]);
        d_out_bf16[int64_t(t) * 256 + tid] = f32_to_bf16_rne(fast_silu_f32(v * 0.25f));
    }
    if (inj_out_f32 != nullptr && tid < 4 && stride_n >= 260) {
        const float iv = bf16_to_f32(row[256 + tid]);
        inj_out_f32[int64_t(t) * 4 + tid] = 2.0f * fast_sigmoid_f32(iv * 0.25f);
    }
}

template <bool NT_LOAD>
__global__ __launch_bounds__(256, 4)
void hc_inj_4row_bf16_kernel(
    const uint4* __restrict__ h_u4,
    const uint4* __restrict__ w_u4,
    float*       __restrict__ inj_out_f32
) {
    const int t    = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const uint4* h_tok = h_u4 + int64_t(t) * 1024;
    Float2 acc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int k_off = s * 256 + tid;
        const uint4 hv = h_tok[k_off];
#if defined(__gfx950__)
        acc[0] = dot8_bf16_u4_pk(hv, load_u4_opt<NT_LOAD>(w_u4 + 0 * 1024 + k_off), acc[0]);
        acc[1] = dot8_bf16_u4_pk(hv, load_u4_opt<NT_LOAD>(w_u4 + 1 * 1024 + k_off), acc[1]);
        acc[2] = dot8_bf16_u4_pk(hv, load_u4_opt<NT_LOAD>(w_u4 + 2 * 1024 + k_off), acc[2]);
        acc[3] = dot8_bf16_u4_pk(hv, load_u4_opt<NT_LOAD>(w_u4 + 3 * 1024 + k_off), acc[3]);
#else
        const Float2 h0 = unpack_u32_bf16x2_f2(hv.x);
        const Float2 h1 = unpack_u32_bf16x2_f2(hv.y);
        const Float2 h2 = unpack_u32_bf16x2_f2(hv.z);
        const Float2 h3 = unpack_u32_bf16x2_f2(hv.w);
        acc[0] = dot8_bf16_u4_preunpacked_pk(load_u4_opt<NT_LOAD>(w_u4 + 0 * 1024 + k_off), h0, h1, h2, h3, acc[0]);
        acc[1] = dot8_bf16_u4_preunpacked_pk(load_u4_opt<NT_LOAD>(w_u4 + 1 * 1024 + k_off), h0, h1, h2, h3, acc[1]);
        acc[2] = dot8_bf16_u4_preunpacked_pk(load_u4_opt<NT_LOAD>(w_u4 + 2 * 1024 + k_off), h0, h1, h2, h3, acc[2]);
        acc[3] = dot8_bf16_u4_preunpacked_pk(load_u4_opt<NT_LOAD>(w_u4 + 3 * 1024 + k_off), h0, h1, h2, h3, acc[3]);
#endif
    }

    __shared__ float s_w[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float wsum = warp_sum_f32(acc[r][0] + acc[r][1]);
        if (lane == 0) s_w[r][wave] = wsum;
    }
    __syncthreads();

    if (tid < 4) {
        const float tot = (s_w[tid][0] + s_w[tid][1]) + (s_w[tid][2] + s_w[tid][3]);
        inj_out_f32[int64_t(t) * 4 + tid] = 2.0f * fast_sigmoid_f32(tot * 0.25f);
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
        for (int i = 0; i < 8; ++i) sum[i] = fmaf(fast_sigmoid_f32(uf[i]), hf[i], sum[i]);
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
    __shared__ float s_wave[4];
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
        const float inv_rms = rsqrtf(block_sum_256<false>(sq, s_wave) * (1.0f / 2048.0f) + 1.0e-6f);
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
        const float inv_rms = rsqrtf(block_sum_256<false>(sq, s_wave) * (1.0f / 8192.0f) + 1.0e-6f);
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

template <bool NT_LOAD>
__global__ __launch_bounds__(64, 2)
void qwen4_mtp_fc_embed_hidden_add_1w_kernel(
    const uint4* __restrict__ scratch_embed_bf16,
    const uint4* __restrict__ scratch_hn_bf16,
    const uint4* __restrict__ fc_embed_w,
    const uint4* __restrict__ fc_hidden_w,
    uint16_t*    __restrict__ h_out_bf16,
    int32_t num_tokens
) {
    constexpr int K8  = 256;
    constexpr int BK8 = 16;
    constexpr int STR = 132;

    const int lane   = int(threadIdx.x);
    const int r4     = lane >> 4;
    const int k16    = lane & 15;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int m_base = int(blockIdx.x) * 16;
    const int n_w    = int(blockIdx.y) * 16;

    __shared__ uint16_t s_x[16][STR];
    __shared__ uint16_t s_w[16][STR];

    Float4 acc_e = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 w_pref[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        w_pref[s] = load_u4_opt<NT_LOAD>(fc_embed_w + int64_t(n_w + s * 4 + r4) * K8 + k16);
    }
    for (int kb = 0; kb < K8; kb += BK8) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int xr = s * 4 + r4;
            const int mr = m_base + xr;
            store_u4_as_u2_lds(&s_x[xr][k16 * 8],
                (mr < num_tokens) ? scratch_embed_bf16[int64_t(mr) * K8 + kb + k16] : make_uint4(0u, 0u, 0u, 0u));
            store_u4_as_u2_lds(&s_w[xr][k16 * 8], w_pref[s]);
        }
        __builtin_amdgcn_wave_barrier();
        if (kb + BK8 < K8) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                w_pref[s] = load_u4_opt<NT_LOAD>(fc_embed_w + int64_t(n_w + s * 4 + r4) * K8 + kb + BK8 + k16);
            }
        }
        #pragma unroll
        for (int ks2 = 0; ks2 < 4; ++ks2) {
            const uint2 a0 = *reinterpret_cast<const uint2*>(&s_x[lcol][ks2 * 32 + lgrp * 4]);
            const uint2 a1 = *reinterpret_cast<const uint2*>(&s_x[lcol][ks2 * 32 + 16 + lgrp * 4]);
            const uint2 b0 = *reinterpret_cast<const uint2*>(&s_w[lcol][ks2 * 32 + lgrp * 4]);
            const uint2 b1 = *reinterpret_cast<const uint2*>(&s_w[lcol][ks2 * 32 + 16 + lgrp * 4]);
            acc_e = mfma_bf16_k32(a0, a1, b0, b1, acc_e);
        }
        __builtin_amdgcn_wave_barrier();
    }

    float e_bf[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) e_bf[i] = bf16_to_f32(f32_to_bf16_rne(acc_e[i]));

    Float4 acc_h[4];
    #pragma unroll
    for (int st = 0; st < 4; ++st) acc_h[st] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        w_pref[s] = load_u4_opt<NT_LOAD>(fc_hidden_w + int64_t(n_w + s * 4 + r4) * K8 + k16);
    }

    for (int kb = 0; kb < K8; kb += BK8) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            store_u4_as_u2_lds(&s_w[s * 4 + r4][k16 * 8], w_pref[s]);
        }
        __builtin_amdgcn_wave_barrier();
        if (kb + BK8 < K8) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                w_pref[s] = load_u4_opt<NT_LOAD>(fc_hidden_w + int64_t(n_w + s * 4 + r4) * K8 + kb + BK8 + k16);
            }
        }
        uint2 b_reg[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            b_reg[ks] = *reinterpret_cast<const uint2*>(&s_w[lcol][ks * 16 + lgrp * 4]);
        }
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int xr = s * 4 + r4;
                const int mr = m_base + xr;
                store_u4_as_u2_lds(&s_x[xr][k16 * 8],
                    (mr < num_tokens) ? scratch_hn_bf16[int64_t(mr) * 1024 + st * 256 + kb + k16]
                                      : make_uint4(0u, 0u, 0u, 0u));
            }
            __builtin_amdgcn_wave_barrier();
            #pragma unroll
            for (int ks2 = 0; ks2 < 4; ++ks2) {
                const uint2 a0 = *reinterpret_cast<const uint2*>(&s_x[lcol][ks2 * 32 + lgrp * 4]);
                const uint2 a1 = *reinterpret_cast<const uint2*>(&s_x[lcol][ks2 * 32 + 16 + lgrp * 4]);
                acc_h[st] = mfma_bf16_k32(a0, a1, b_reg[ks2 * 2], b_reg[ks2 * 2 + 1], acc_h[st]);
            }
            __builtin_amdgcn_wave_barrier();
        }
    }

    const int col = n_w + lcol;
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = m_base + lgrp * 4 + i;
            if (row < num_tokens) {
                const float enc = bf16_to_f32(f32_to_bf16_rne(acc_h[st][i]));
                h_out_bf16[int64_t(row) * 8192 + st * 2048 + col] = f32_to_bf16_rne(e_bf[i] + enc);
            }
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
    __shared__ float s_wave4[16];
    const int t    = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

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
            const float wsum = warp_sum_f32(local_sq);
            if (lane == 0) s_wave4[s * 4 + wave] = wsum;
        }
    }

    if (do_norm) {
        __syncthreads();
        uint4* hn_t = h_norm_out_bf16 + int64_t(t) * 1024;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float tot_sq = (s_wave4[s * 4 + 0] + s_wave4[s * 4 + 1])
                               + (s_wave4[s * 4 + 2] + s_wave4[s * 4 + 3]);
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
// 6. 4-Stream mHC (DSV4.1)
//    - Audit D10 FIX: `#pragma unroll` fixed-index register array -> 0 spills!
//    - Audit D1  FIX: `s_waitcnt vmcnt(0)` BEFORE `__syncthreads()` ahead of `done_cnt`!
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
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    if (pre_mix_out != nullptr && tid < 4) {
        pre_mix_out[int64_t(t) * 4 + tid] = (tid == 0) ? 1.0f : 0.0f;
    }

    const bool do_norm = (norm_w_bf16 != nullptr && out_normed_bf16 != nullptr);
    const uint16_t* x_row = x_bf16 + int64_t(t) * hidden_size;
    uint16_t*       r_base = residual_4h + int64_t(t) * 4 * hidden_size;
    uint16_t*       o_row  = do_norm ? (out_normed_bf16 + int64_t(t) * hidden_size) : nullptr;

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(r_base) & 15u) == 0u) &&
                      (!do_norm || ((reinterpret_cast<uintptr_t>(norm_w_bf16) & 15u) == 0u &&
                                    (reinterpret_cast<uintptr_t>(o_row) & 15u) == 0u));

    __shared__ float s_sum[4];
    float local_sq = 0.0f;

    if (vec8) {
        const int h8 = hidden_size >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
        uint4*       r4 = reinterpret_cast<uint4*>(r_base);

        if (h8 <= 768) {
            // Audit D10 FIX: compile-time constant indexing u in {0, 1, 2} -> 0 B scratch!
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
                const float wsum = warp_sum_f32(local_sq);
                if (lane == 0) s_sum[wave] = wsum;
                __syncthreads();
                const float tot_sq = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]);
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
                const float wsum = warp_sum_f32(local_sq);
                if (lane == 0) s_sum[wave] = wsum;
                __syncthreads();
                const float tot_sq = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]);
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
                const float f = bf16_to_f32(v);
                local_sq += f * f;
            }
        }
        if (do_norm) {
            const float wsum = warp_sum_f32(local_sq);
            if (lane == 0) s_sum[wave] = wsum;
            __syncthreads();
            const float tot_sq = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3]);
            const float rstd   = rsqrtf(tot_sq / float(hidden_size) + eps);
            for (int i = tid; i < hidden_size; i += 256) {
                o_row[i] = f32_to_bf16_rne((bf16_to_f32(x_row[i]) * rstd) * bf16_to_f32(norm_w_bf16[i]));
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
    constexpr float kLog2E = 1.4426950408889634f;
    const float safe_reps = fmaxf(rms_eps, 1.0e-12f);
    const float safe_seps = fmaxf(hc_sinkhorn_eps, 1.0e-12f);
    const float rs = rsqrtf(sq_val * inv_rms_numel + safe_reps);
    if (sub < 4) {
        const float v = mx[sub] * (hc_scale[0] * rs) + hc_base[sub];
        pre_out[int64_t(t) * 4 + sub] = fast_rcp_nr(1.0f + exp2f(-v * kLog2E)) + hc_pre_eps;
    } else if (sub < 8) {
        const int i = sub - 4;
        const float v = mx[4 + i] * (hc_scale[1] * rs) + hc_base[4 + i];
        post_out[int64_t(t) * 4 + i] = fast_rcp_nr(1.0f + exp2f(-v * kLog2E)) * hc_post_mult;
    }
    const float sc2 = hc_scale[2] * rs;
    const float v_raw = mx[8 + sub] * sc2 + hc_base[8 + sub];
    const float v   = isfinite(v_raw) ? v_raw : 0.0f;
    float rmax = fmaxf(v, shfl_xor1_dpp(v));
    rmax = fmaxf(rmax, shfl_xor2_dpp(rmax));
    const float e = exp2f((v - rmax) * kLog2E);
    float rsum = e + shfl_xor1_dpp(e);
    rsum += shfl_xor2_dpp(rsum);
    float m = e * fast_rcp_nr(rsum) + safe_seps;

    float csum = m + shfl_xor4_swz(m);
    csum += shfl_xor8_swz(csum);
    m *= fast_rcp_nr(csum + safe_seps);

    for (int it = 1; it < sinkhorn_repeat; ++it) {
        float rs_it = m + shfl_xor1_dpp(m);
        rs_it += shfl_xor2_dpp(rs_it);
        m *= fast_rcp_nr(rs_it + safe_seps);
        float cs_it = m + shfl_xor4_swz(m);
        cs_it += shfl_xor8_swz(cs_it);
        m *= fast_rcp_nr(cs_it + safe_seps);
    }
    comb_out[int64_t(t) * 16 + sub] = m;
}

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
    const int w    = tid >> 6; // 0..5 (4 rows of fn per wave -> 24 rows total)
    const int lane = tid & 63;

    const int K4       = K >> 2;
    const int n_chunks = (K4 + 63) >> 6;
    const int c_lo     = (sp * n_chunks) / g_sp;
    const int c_hi     = ((sp + 1) * n_chunks) / g_sp;

    float acc0[T_MAX], acc1[T_MAX], acc2[T_MAX], acc3[T_MAX], sq[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f; sq[t] = 0.0f;
    }

    const float4* fn0 = fn_f4 + int64_t(4 * w + 0) * K4;
    const float4* fn1 = fn_f4 + int64_t(4 * w + 1) * K4;
    const float4* fn2 = fn_f4 + int64_t(4 * w + 2) * K4;
    const float4* fn3 = fn_f4 + int64_t(4 * w + 3) * K4;

    for (int c = c_lo; c < c_hi; ++c) {
        const int off = (c << 6) + lane;
        if (off < K4) {
            const float4 f0 = nt_load_f4(&fn0[off]);
            const float4 f1 = nt_load_f4(&fn1[off]);
            const float4 f2 = nt_load_f4(&fn2[off]);
            const float4 f3 = nt_load_f4(&fn3[off]);
            #pragma unroll
            for (int t = 0; t < T_MAX; ++t) {
                if (t < T) {
                    const uint2 xv = x_u2[int64_t(t) * K4 + off];
                    const float x0 = bf16_lo_to_f32(xv.x);
                    const float x1 = bf16_hi_to_f32(xv.x);
                    const float x2 = bf16_lo_to_f32(xv.y);
                    const float x3 = bf16_hi_to_f32(xv.y);
                    acc0[t] = fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f0.z, fmaf(x3, f0.w, acc0[t]))));
                    acc1[t] = fmaf(x0, f1.x, fmaf(x1, f1.y, fmaf(x2, f1.z, fmaf(x3, f1.w, acc1[t]))));
                    acc2[t] = fmaf(x0, f2.x, fmaf(x1, f2.y, fmaf(x2, f2.z, fmaf(x3, f2.w, acc2[t]))));
                    acc3[t] = fmaf(x0, f3.x, fmaf(x1, f3.y, fmaf(x2, f3.z, fmaf(x3, f3.w, acc3[t]))));
                    if (w == 0) {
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
            const float s0 = warp_sum_f32(acc0[t]);
            const float s1 = warp_sum_f32(acc1[t]);
            const float s2 = warp_sum_f32(acc2[t]);
            const float s3 = warp_sum_f32(acc3[t]);
            if (lane == 0) {
                partial[base_sp + t * 25 + 4 * w + 0] = s0;
                partial[base_sp + t * 25 + 4 * w + 1] = s1;
                partial[base_sp + t * 25 + 4 * w + 2] = s2;
                partial[base_sp + t * 25 + 4 * w + 3] = s3;
            }
            if (w == 0) {
                const float ss = warp_sum_f32(sq[t]);
                if (lane == 0) partial[base_sp + t * 25 + 24] = ss;
            }
        }
    }

    // Audit D1 FIX: Per-wave s_waitcnt vmcnt(0) BEFORE __syncthreads() so ALL 6 waves'
    // `partial` stores reach L2 BEFORE Wave 0 executes the ACQ_REL `done_cnt` atomic!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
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

    sybila::kernels::core::cdna_inv_l1();
    __shared__ float s_tot[16][25];
    for (int idx = tid; idx < T25; idx += 384) {
        float sum = partial[idx];
        for (int g = 1; g < g_sp; ++g) sum += partial[g * T25 + idx];
        const int t = idx / 25;
        const int c = idx - t * 25;
        s_tot[t][c] = sum;
    }
    __syncthreads();

    const int sub = tid & 15;
    for (int tok = tid >> 4; tok < T; tok += 24) {
        sinkhorn_token_16lane(
            s_tot[tok], s_tot[tok][24], hc_scale, hc_base,
            pre_out, post_out, comb_out, tok, sub,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat);
    }
}

// 2D Split-K Batched mHC Prenorm+Sinkhorn for 17 <= T <= 128 (48..64 CTAs saturating all CUs!)
// Uses per-group done_cnt[g_id] (up to 16 groups) and partial[(g_id * sp + sp_id) * 200] (<= 12,800 floats).
__global__ __launch_bounds__(384, 2)
void mhc_prenorm_sinkhorn_batched8_splitk_kernel(
    const uint2*  __restrict__ x_4h_u2,
    const float4* __restrict__ fn_w_f4,
    const float*  __restrict__ hc_scale,
    const float*  __restrict__ hc_base,
    float*        __restrict__ partial,
    uint32_t*     __restrict__ done_cnt,
    float*        __restrict__ pre_out,
    float*        __restrict__ post_out,
    float*        __restrict__ comb_out,
    int32_t T, int32_t K, int32_t sp,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int32_t sinkhorn_repeat
) {
    const int sp_id = int(blockIdx.x);
    const int g_id  = int(blockIdx.y);
    const int t0    = g_id * 8;
    const int n_t   = (T - t0 < 8) ? (T - t0) : 8;
    if (n_t <= 0) return;

    const int tid      = int(threadIdx.x);
    const int w        = tid >> 6; // 0..5 (4 rows of fn_w per wave -> 24 rows total)
    const int lane     = tid & 63;
    const int k4       = K >> 2;
    const int n_chunks = (k4 + 63) >> 6;
    const int c_lo     = (sp_id * n_chunks) / sp;
    const int c_hi     = ((sp_id + 1) * n_chunks) / sp;

    const float4* fn0 = fn_w_f4 + int64_t(4 * w + 0) * k4;
    const float4* fn1 = fn_w_f4 + int64_t(4 * w + 1) * k4;
    const float4* fn2 = fn_w_f4 + int64_t(4 * w + 2) * k4;
    const float4* fn3 = fn_w_f4 + int64_t(4 * w + 3) * k4;

    float a0[8], a1[8], a2[8], a3[8], sq[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f; sq[i] = 0.0f;
    }

    for (int c = c_lo; c < c_hi; ++c) {
        const int off = (c << 6) + lane;
        if (off < k4) {
            const float4 w0 = nt_load_f4(&fn0[off]);
            const float4 w1 = nt_load_f4(&fn1[off]);
            const float4 w2 = nt_load_f4(&fn2[off]);
            const float4 w3 = nt_load_f4(&fn3[off]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < n_t) {
                    const uint2 xv = x_4h_u2[int64_t(t0 + i) * k4 + off];
                    const float x0 = bf16_lo_to_f32(xv.x);
                    const float x1 = bf16_hi_to_f32(xv.x);
                    const float x2 = bf16_lo_to_f32(xv.y);
                    const float x3 = bf16_hi_to_f32(xv.y);
                    a0[i] = fmaf(x0, w0.x, fmaf(x1, w0.y, fmaf(x2, w0.z, fmaf(x3, w0.w, a0[i]))));
                    a1[i] = fmaf(x0, w1.x, fmaf(x1, w1.y, fmaf(x2, w1.z, fmaf(x3, w1.w, a1[i]))));
                    a2[i] = fmaf(x0, w2.x, fmaf(x1, w2.y, fmaf(x2, w2.z, fmaf(x3, w2.w, a2[i]))));
                    a3[i] = fmaf(x0, w3.x, fmaf(x1, w3.y, fmaf(x2, w3.z, fmaf(x3, w3.w, a3[i]))));
                    if (w == 0) {
                        sq[i] = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq[i]))));
                    }
                }
            }
        }
    }

    const int base_slot = (g_id * sp + sp_id) * 200; // 8 * 25
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < n_t) {
            const float s0 = warp_sum_f32(a0[i]);
            const float s1 = warp_sum_f32(a1[i]);
            const float s2 = warp_sum_f32(a2[i]);
            const float s3 = warp_sum_f32(a3[i]);
            if (lane == 0) {
                partial[base_slot + i * 25 + 4 * w + 0] = s0;
                partial[base_slot + i * 25 + 4 * w + 1] = s1;
                partial[base_slot + i * 25 + 4 * w + 2] = s2;
                partial[base_slot + i * 25 + 4 * w + 3] = s3;
            }
            if (w == 0) {
                const float ss = warp_sum_f32(sq[i]);
                if (lane == 0) partial[base_slot + i * 25 + 24] = ss;
            }
        }
    }

    // Audit D1: drain all 6 waves' stores to L2 strictly BEFORE __syncthreads() & ACQ_REL atomic!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    __shared__ int s_is_last;
    if (tid == 0) {
        if (sp <= 1) {
            s_is_last = 1;
        } else {
            const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[g_id], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == static_cast<uint32_t>(sp)) {
                __hip_atomic_store(&done_cnt[g_id], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    sybila::kernels::core::cdna_inv_l1();
    __shared__ float s_tot[8][25];
    const int n_elems   = n_t * 25;
    const int grp_base  = g_id * sp * 200;
    for (int idx = tid; idx < n_elems; idx += 384) {
        float sum = partial[grp_base + idx];
        for (int s = 1; s < sp; ++s) sum += partial[grp_base + s * 200 + idx];
        const int i = idx / 25;
        const int c = idx - i * 25;
        s_tot[i][c] = sum;
    }
    __syncthreads();

    const int tok_i = tid >> 4;
    const int sub16 = tid & 15;
    if (tok_i < n_t) {
        sinkhorn_token_16lane(
            s_tot[tok_i], s_tot[tok_i][24], hc_scale, hc_base,
            pre_out, post_out, comb_out, t0 + tok_i, sub16,
            inv_rms_numel, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sinkhorn_repeat);
    }
}

// Generic per-token fallback for T > 16 or K % 4 != 0 (0 scratch needed!)
// Batched Prefill mHC Prenorm+Sinkhorn (8 tokens/CTA, float4 fn_w reuse = 8x less HBM traffic, 0 spills!)
__global__ __launch_bounds__(384, 2)
void mhc_prenorm_sinkhorn_batched8_kernel(
    const uint2*  __restrict__ x_4h_u2,
    const float4* __restrict__ fn_w_f4,
    const float*  __restrict__ hc_scale,
    const float*  __restrict__ hc_base,
    float*        __restrict__ pre_out,
    float*        __restrict__ post_out,
    float*        __restrict__ comb_out,
    int32_t T, int32_t K,
    float inv_rms_numel, float rms_eps,
    float hc_pre_eps, float hc_sinkhorn_eps, float hc_post_mult, int32_t sinkhorn_repeat
) {
    const int t0   = int(blockIdx.x) * 8;
    const int n_t  = (T - t0 < 8) ? (T - t0) : 8;
    if (n_t <= 0) return;

    const int tid  = int(threadIdx.x);
    const int w    = tid >> 6; // 0..5 (each handles 4 of the 24 fn_w rows)
    const int lane = tid & 63;
    const int k4   = K >> 2;

    const float4* fn0 = fn_w_f4 + int64_t(4 * w + 0) * k4;
    const float4* fn1 = fn_w_f4 + int64_t(4 * w + 1) * k4;
    const float4* fn2 = fn_w_f4 + int64_t(4 * w + 2) * k4;
    const float4* fn3 = fn_w_f4 + int64_t(4 * w + 3) * k4;

    float a0[8], a1[8], a2[8], a3[8], sq[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f; sq[i] = 0.0f;
    }

    for (int c = lane; c < k4; c += 64) {
        const float4 w0 = fn0[c];
        const float4 w1 = fn1[c];
        const float4 w2 = fn2[c];
        const float4 w3 = fn3[c];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < n_t) {
                const uint2 xv = x_4h_u2[int64_t(t0 + i) * k4 + c];
                const float x0 = bf16_to_f32(uint16_t(xv.x & 0xFFFFu));
                const float x1 = bf16_to_f32(uint16_t(xv.x >> 16));
                const float x2 = bf16_to_f32(uint16_t(xv.y & 0xFFFFu));
                const float x3 = bf16_to_f32(uint16_t(xv.y >> 16));
                a0[i] = fmaf(x0, w0.x, fmaf(x1, w0.y, fmaf(x2, w0.z, fmaf(x3, w0.w, a0[i]))));
                a1[i] = fmaf(x0, w1.x, fmaf(x1, w1.y, fmaf(x2, w1.z, fmaf(x3, w1.w, a1[i]))));
                a2[i] = fmaf(x0, w2.x, fmaf(x1, w2.y, fmaf(x2, w2.z, fmaf(x3, w2.w, a2[i]))));
                a3[i] = fmaf(x0, w3.x, fmaf(x1, w3.y, fmaf(x2, w3.z, fmaf(x3, w3.w, a3[i]))));
                if (w == 0) {
                    sq[i] = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq[i]))));
                }
            }
        }
    }

    __shared__ float s_tot[8][25];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < n_t) {
            const float s0 = warp_sum_f32(a0[i]);
            const float s1 = warp_sum_f32(a1[i]);
            const float s2 = warp_sum_f32(a2[i]);
            const float s3 = warp_sum_f32(a3[i]);
            if (lane == 0) {
                s_tot[i][4 * w + 0] = s0;
                s_tot[i][4 * w + 1] = s1;
                s_tot[i][4 * w + 2] = s2;
                s_tot[i][4 * w + 3] = s3;
            }
            if (w == 0) {
                const float ss = warp_sum_f32(sq[i]);
                if (lane == 0) s_tot[i][24] = ss;
            }
        }
    }
    __syncthreads();

    const int tok_i = tid >> 4;
    const int sub16 = tid & 15;
    if (tok_i < n_t) {
        sinkhorn_token_16lane(
            s_tot[tok_i], s_tot[tok_i][24], hc_scale, hc_base,
            pre_out, post_out, comb_out, t0 + tok_i, sub16,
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
    const int tid  = int(threadIdx.x);
    const int w    = tid >> 6; // 0..5
    const int lane = tid & 63;

    const uint16_t* xr = x_4h + int64_t(t) * K;
    const float* fn0 = fn_w + int64_t(4 * w + 0) * K;
    const float* fn1 = fn_w + int64_t(4 * w + 1) * K;
    const float* fn2 = fn_w + int64_t(4 * w + 2) * K;
    const float* fn3 = fn_w + int64_t(4 * w + 3) * K;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, sq = 0.0f;
    for (int k = lane; k < K; k += 64) {
        const float x = bf16_to_f32(xr[k]);
        a0 = fmaf(x, fn0[k], a0);
        a1 = fmaf(x, fn1[k], a1);
        a2 = fmaf(x, fn2[k], a2);
        a3 = fmaf(x, fn3[k], a3);
        if (w == 0) sq = fmaf(x, x, sq);
    }

    __shared__ float s_tot[25];
    const float s0 = warp_sum_f32(a0);
    const float s1 = warp_sum_f32(a1);
    const float s2 = warp_sum_f32(a2);
    const float s3 = warp_sum_f32(a3);
    if (lane == 0) {
        s_tot[4 * w + 0] = s0;
        s_tot[4 * w + 1] = s1;
        s_tot[4 * w + 2] = s2;
        s_tot[4 * w + 3] = s3;
    }
    if (w == 0) {
        const float ss = warp_sum_f32(sq);
        if (lane == 0) s_tot[24] = ss;
    }
    __syncthreads();

    if (tid < 16) {
        sinkhorn_token_16lane(
            s_tot, s_tot[24], hc_scale, hc_base,
            pre_out, post_out, comb_out, t, tid,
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
            const float f0 = bf16_to_f32(r_in[0 * hidden_size + i]);
            const float f1 = bf16_to_f32(r_in[1 * hidden_size + i]);
            const float f2 = bf16_to_f32(r_in[2 * hidden_size + i]);
            const float f3 = bf16_to_f32(r_in[3 * hidden_size + i]);
            const float xt = bf16_to_f32(x_in[i]);
            r_out[0 * hidden_size + i] = f32_to_bf16_rne(p0 * xt + c00 * f0 + c01 * f1 + c02 * f2 + c03 * f3);
            r_out[1 * hidden_size + i] = f32_to_bf16_rne(p1 * xt + c10 * f0 + c11 * f1 + c12 * f2 + c13 * f3);
            r_out[2 * hidden_size + i] = f32_to_bf16_rne(p2 * xt + c20 * f0 + c21 * f1 + c22 * f2 + c23 * f3);
            r_out[3 * hidden_size + i] = f32_to_bf16_rne(p3 * xt + c30 * f0 + c31 * f1 + c32 * f2 + c33 * f3);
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
            const float m = 0.25f * (bf16_to_f32(r_in[0 * hidden_size + i]) +
                                     bf16_to_f32(r_in[1 * hidden_size + i]) +
                                     bf16_to_f32(r_in[2 * hidden_size + i]) +
                                     bf16_to_f32(r_in[3 * hidden_size + i]));
            dst[i] = f32_to_bf16_rne(m);
        }
    }
}

} // namespace sybila_norm_res

// ============================================================================
// C ABI Entry Points (include/sybila/ops.h Section A4)
// ============================================================================

namespace sybila::kernels::cdna {

void sybila_rmsnorm_bf16(
    const void* x_bf16, const void* weight_bf16, void* out_bf16,
    int32_t num_tokens, int32_t dim, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(x_bf16) |
                            reinterpret_cast<uintptr_t>(weight_bf16) |
                            reinterpret_cast<uintptr_t>(out_bf16);
    if (dim == 768 && (align & 7u) == 0u) {
        sybila_norm_res::rmsnorm_bf16_768_kernel<<<static_cast<unsigned int>(num_tokens), 64, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16),
            reinterpret_cast<const uint16_t*>(weight_bf16),
            reinterpret_cast<uint16_t*>(out_bf16), num_tokens, eps);
    } else if (dim == 3072 && (align & 15u) == 0u) {
        sybila_norm_res::rmsnorm_bf16_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_bf16),
            reinterpret_cast<const uint4*>(weight_bf16),
            reinterpret_cast<uint4*>(out_bf16), num_tokens, eps);
    } else if ((dim & 7) == 0 && dim <= 16384 && (align & 15u) == 0u) {
        const auto* x4 = reinterpret_cast<const uint4*>(x_bf16);
        const auto* w4 = reinterpret_cast<const uint4*>(weight_bf16);
        auto*       o4 = reinterpret_cast<uint4*>(out_bf16);
        const unsigned int grid = static_cast<unsigned int>(num_tokens);
        if (dim <= 2048) {
            sybila_norm_res::rmsnorm_bf16_vec8_reg_kernel<1><<<grid, 256, 0, stream>>>(x4, w4, o4, num_tokens, dim, eps);
        } else if (dim <= 4096) {
            sybila_norm_res::rmsnorm_bf16_vec8_reg_kernel<2><<<grid, 256, 0, stream>>>(x4, w4, o4, num_tokens, dim, eps);
        } else if (dim <= 8192) {
            sybila_norm_res::rmsnorm_bf16_vec8_reg_kernel<4><<<grid, 256, 0, stream>>>(x4, w4, o4, num_tokens, dim, eps);
        } else {
            sybila_norm_res::rmsnorm_bf16_vec8_reg_kernel<8><<<grid, 256, 0, stream>>>(x4, w4, o4, num_tokens, dim, eps);
        }
    } else {
        sybila_norm_res::rmsnorm_bf16_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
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
        sybila_norm_res::gemma_rmsnorm_g128_kernel<<<blocks, 64, 0, stream>>>(xp, wp, op, total_dim, num_groups, total_blocks, safe_eps);
    } else if (group_size == 256 && (align & 7u) == 0u) {
        sybila_norm_res::gemma_rmsnorm_g256_kernel<<<blocks, 64, 0, stream>>>(xp, wp, op, total_dim, num_groups, total_blocks, safe_eps);
    } else if (group_size == 2048 && (align & 15u) == 0u) {
        sybila_norm_res::gemma_rmsnorm_g2048_kernel<<<blocks, 256, 0, stream>>>(xp, wp, op, total_dim, num_groups, total_blocks, safe_eps);
    } else if (group_size == 8192 && (align & 15u) == 0u) {
        sybila_norm_res::gemma_rmsnorm_g8192_kernel<<<blocks, 256, 0, stream>>>(xp, wp, op, total_dim, num_groups, total_blocks, safe_eps);
    } else if ((group_size & 7) == 0 && (total_dim & 7) == 0 && group_size <= 8192 && (align & 15u) == 0u) {
        if (group_size <= 2048) {
            sybila_norm_res::gemma_rmsnorm_vec8_reg_kernel<1><<<blocks, 256, 0, stream>>>(xp, wp, op, total_dim, group_size, num_groups, total_blocks, safe_eps);
        } else if (group_size <= 4096) {
            sybila_norm_res::gemma_rmsnorm_vec8_reg_kernel<2><<<blocks, 256, 0, stream>>>(xp, wp, op, total_dim, group_size, num_groups, total_blocks, safe_eps);
        } else {
            sybila_norm_res::gemma_rmsnorm_vec8_reg_kernel<4><<<blocks, 256, 0, stream>>>(xp, wp, op, total_dim, group_size, num_groups, total_blocks, safe_eps);
        }
    } else {
        sybila_norm_res::gemma_rmsnorm_generic_kernel<<<blocks, 256, 0, stream>>>(xp, wp, op, total_dim, group_size, num_groups, total_blocks, safe_eps);
    }
}

void sybila_layernorm_bf16(
    const void* x_bf16, const void* weight_bf16, const void* bias_bf16,
    void* out_bf16, int32_t num_tokens, int32_t dim, float eps, hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    const uintptr_t align = reinterpret_cast<uintptr_t>(x_bf16) |
                            reinterpret_cast<uintptr_t>(weight_bf16) |
                            reinterpret_cast<uintptr_t>(bias_bf16) |
                            reinterpret_cast<uintptr_t>(out_bf16);
    const unsigned int grid = static_cast<unsigned int>(num_tokens);
    if ((dim & 7) == 0 && dim <= 16384 && (align & 15u) == 0u) {
        const auto* x4 = reinterpret_cast<const uint4*>(x_bf16);
        const auto* w4 = reinterpret_cast<const uint4*>(weight_bf16);
        const auto* b4 = reinterpret_cast<const uint4*>(bias_bf16);
        auto*       o4 = reinterpret_cast<uint4*>(out_bf16);
        if (dim <= 2048) {
            sybila_norm_res::layernorm_bf16_vec8_welford_kernel<1><<<grid, 256, 0, stream>>>(x4, w4, b4, o4, num_tokens, dim, eps);
        } else if (dim <= 4096) {
            sybila_norm_res::layernorm_bf16_vec8_welford_kernel<2><<<grid, 256, 0, stream>>>(x4, w4, b4, o4, num_tokens, dim, eps);
        } else if (dim <= 8192) {
            sybila_norm_res::layernorm_bf16_vec8_welford_kernel<4><<<grid, 256, 0, stream>>>(x4, w4, b4, o4, num_tokens, dim, eps);
        } else {
            sybila_norm_res::layernorm_bf16_vec8_welford_kernel<8><<<grid, 256, 0, stream>>>(x4, w4, b4, o4, num_tokens, dim, eps);
        }
    } else {
        sybila_norm_res::layernorm_bf16_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16),
            reinterpret_cast<const uint16_t*>(weight_bf16),
            reinterpret_cast<const uint16_t*>(bias_bf16),
            reinterpret_cast<uint16_t*>(out_bf16),
            num_tokens, dim, eps);
    }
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
    const unsigned int grid = static_cast<unsigned int>(num_tokens);
    if (hidden_size == 3072 && (align & 15u) == 0u) {
        sybila_norm_res::residual_add_rmsnorm_3072_kernel<<<grid, 384, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_bf16),
            reinterpret_cast<const uint4*>(extra_bf16),
            reinterpret_cast<const uint4*>(residual_in_bf16),
            reinterpret_cast<const uint4*>(weight_bf16),
            reinterpret_cast<uint4*>(residual_out_bf16),
            reinterpret_cast<uint4*>(normed_out_bf16),
            num_tokens, eps);
    } else if ((hidden_size & 7) == 0 && hidden_size <= 16384 && (align & 15u) == 0u) {
        const auto* x4  = reinterpret_cast<const uint4*>(x_bf16);
        const auto* ex4 = reinterpret_cast<const uint4*>(extra_bf16);
        const auto* ri4 = reinterpret_cast<const uint4*>(residual_in_bf16);
        const auto* w4  = reinterpret_cast<const uint4*>(weight_bf16);
        auto*       ro4 = reinterpret_cast<uint4*>(residual_out_bf16);
        auto*       no4 = reinterpret_cast<uint4*>(normed_out_bf16);
        if (hidden_size <= 2048) {
            sybila_norm_res::residual_add_rmsnorm_vec8_reg_kernel<1><<<grid, 256, 0, stream>>>(x4, ex4, ri4, w4, ro4, no4, num_tokens, hidden_size, eps);
        } else if (hidden_size <= 4096) {
            sybila_norm_res::residual_add_rmsnorm_vec8_reg_kernel<2><<<grid, 256, 0, stream>>>(x4, ex4, ri4, w4, ro4, no4, num_tokens, hidden_size, eps);
        } else if (hidden_size <= 8192) {
            sybila_norm_res::residual_add_rmsnorm_vec8_reg_kernel<4><<<grid, 256, 0, stream>>>(x4, ex4, ri4, w4, ro4, no4, num_tokens, hidden_size, eps);
        } else {
            sybila_norm_res::residual_add_rmsnorm_vec8_reg_kernel<8><<<grid, 256, 0, stream>>>(x4, ex4, ri4, w4, ro4, no4, num_tokens, hidden_size, eps);
        }
    } else {
        sybila_norm_res::residual_add_rmsnorm_generic_kernel<<<grid, 256, 0, stream>>>(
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
        sybila_norm_res::clamped_relu2_bf16_vec8_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(x_bf16), reinterpret_cast<uint4*>(out_bf16),
            num_vec8, cs, inv_scale);
        const int64_t tail_start = num_vec8 << 3;
        if (tail_start < num_elements) {
            sybila_norm_res::clamped_relu2_bf16_scalar_kernel<<<1, 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(x_bf16), reinterpret_cast<uint16_t*>(out_bf16),
                tail_start, num_elements, cs, inv_scale);
        }
    } else {
        int64_t blocks = (num_elements + 255) / 256;
        if (blocks > 4096) blocks = 4096;
        sybila_norm_res::clamped_relu2_bf16_scalar_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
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
        const int64_t inter8 = inter_dim >> 3;
        int64_t gy = (inter8 + 255) / 256;
        if (gy > 65535) gy = 65535;
        if (gy < 1) gy = 1;
        const dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>(gy));
        sybila_norm_res::swiglu_bf16_vec8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(gate_up_bf16),
            reinterpret_cast<uint16_t*>(out_bf16),
            num_tokens, inter_dim, swiglu_limit);
    } else {
        const int64_t total = int64_t(num_tokens) * inter_dim;
        int64_t blocks = (total + 255) / 256;
        if (blocks > 65535) blocks = 65535;
        sybila_norm_res::swiglu_bf16_scalar_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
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
        sybila_norm_res::embed_init_wide_3x_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            input_ids,
            reinterpret_cast<const uint4*>(embed_weight),
            reinterpret_cast<const uint4*>(visual_embeds_bf16),
            vis_map,
            reinterpret_cast<uint4*>(streams_out_bf16),
            num_tokens, vocab_size);
    } else {
        sybila_norm_res::embed_init_wide_3x_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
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
    const unsigned int grid = static_cast<unsigned int>(num_tokens);
    if (hidden_size == 2048 && (align & 15u) == 0u) {
        sybila_norm_res::embed_widen_4x_norm_2048_kernel<<<grid, 256, 0, stream>>>(
            input_ids,
            reinterpret_cast<const uint4*>(embed_weight),
            reinterpret_cast<const uint4*>(visual_embeds_bf16),
            vis_map,
            reinterpret_cast<uint4*>(h_out_bf16),
            reinterpret_cast<const uint4*>(l0_hc_norm_w),
            reinterpret_cast<uint4*>(h_norm_out_bf16),
            num_tokens, vocab_size, eps);
    } else if ((hidden_size & 7) == 0 && hidden_size <= 16384 && (align & 15u) == 0u) {
        const auto* ew4 = reinterpret_cast<const uint4*>(embed_weight);
        const auto* ve4 = reinterpret_cast<const uint4*>(visual_embeds_bf16);
        auto*       ho4 = reinterpret_cast<uint4*>(h_out_bf16);
        const auto* nw4 = reinterpret_cast<const uint4*>(l0_hc_norm_w);
        auto*       hn4 = reinterpret_cast<uint4*>(h_norm_out_bf16);
        if (hidden_size <= 2048) {
            sybila_norm_res::embed_widen_4x_norm_vec8_reg_kernel<1><<<grid, 256, 0, stream>>>(input_ids, ew4, ve4, vis_map, ho4, nw4, hn4, num_tokens, hidden_size, vocab_size, eps);
        } else if (hidden_size <= 4096) {
            sybila_norm_res::embed_widen_4x_norm_vec8_reg_kernel<2><<<grid, 256, 0, stream>>>(input_ids, ew4, ve4, vis_map, ho4, nw4, hn4, num_tokens, hidden_size, vocab_size, eps);
        } else if (hidden_size <= 8192) {
            sybila_norm_res::embed_widen_4x_norm_vec8_reg_kernel<4><<<grid, 256, 0, stream>>>(input_ids, ew4, ve4, vis_map, ho4, nw4, hn4, num_tokens, hidden_size, vocab_size, eps);
        } else {
            sybila_norm_res::embed_widen_4x_norm_vec8_reg_kernel<8><<<grid, 256, 0, stream>>>(input_ids, ew4, ve4, vis_map, ho4, nw4, hn4, num_tokens, hidden_size, vocab_size, eps);
        }
    } else {
        sybila_norm_res::embed_widen_4x_norm_generic_kernel<<<grid, 256, 0, stream>>>(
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
    sybila_norm_res::vocab_parallel_embed_bf16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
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
    const unsigned int grid = static_cast<unsigned int>(num_tokens);
    if (hidden_size == 3072 && (align & 15u) == 0u) {
        sybila_norm_res::wide_read_rmsnorm_3072_kernel<<<grid, 384, 0, stream>>>(
            reinterpret_cast<const uint4*>(streams_bf16),
            reinterpret_cast<const uint16_t*>(read_logit_bf16),
            reinterpret_cast<const uint4*>(norm_w_bf16),
            reinterpret_cast<uint4*>(out_bf16),
            num_tokens, eps);
    } else if ((hidden_size & 7) == 0 && hidden_size <= 16384 && (align & 15u) == 0u) {
        const auto* s4 = reinterpret_cast<const uint4*>(streams_bf16);
        const auto* rl = reinterpret_cast<const uint16_t*>(read_logit_bf16);
        const auto* nw = reinterpret_cast<const uint4*>(norm_w_bf16);
        auto*       o4 = reinterpret_cast<uint4*>(out_bf16);
        if (hidden_size <= 2048) {
            sybila_norm_res::wide_read_rmsnorm_vec8_reg_kernel<1><<<grid, 256, 0, stream>>>(s4, rl, nw, o4, num_tokens, hidden_size, eps);
        } else if (hidden_size <= 4096) {
            sybila_norm_res::wide_read_rmsnorm_vec8_reg_kernel<2><<<grid, 256, 0, stream>>>(s4, rl, nw, o4, num_tokens, hidden_size, eps);
        } else if (hidden_size <= 8192) {
            sybila_norm_res::wide_read_rmsnorm_vec8_reg_kernel<4><<<grid, 256, 0, stream>>>(s4, rl, nw, o4, num_tokens, hidden_size, eps);
        } else {
            sybila_norm_res::wide_read_rmsnorm_vec8_reg_kernel<8><<<grid, 256, 0, stream>>>(s4, rl, nw, o4, num_tokens, hidden_size, eps);
        }
    } else {
        sybila_norm_res::wide_read_rmsnorm_generic_kernel<<<grid, 256, 0, stream>>>(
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
        sybila_norm_res::wide_dual_read_rmsnorm_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            reinterpret_cast<const uint4*>(streams_bf16),
            reinterpret_cast<const uint16_t*>(read_logit1_bf16),
            reinterpret_cast<const uint4*>(norm_w1_bf16),
            reinterpret_cast<uint4*>(out1_bf16),
            reinterpret_cast<const uint16_t*>(read_logit2_bf16),
            reinterpret_cast<const uint4*>(norm_w2_bf16),
            reinterpret_cast<uint4*>(out2_bf16),
            num_tokens, eps);
    } else if ((hidden_size & 7) == 0 && hidden_size <= 8192 && (align & 15u) == 0u) {
        const auto* s4  = reinterpret_cast<const uint4*>(streams_bf16);
        const auto* rl1 = reinterpret_cast<const uint16_t*>(read_logit1_bf16);
        const auto* nw1 = reinterpret_cast<const uint4*>(norm_w1_bf16);
        auto*       o1  = reinterpret_cast<uint4*>(out1_bf16);
        const auto* rl2 = reinterpret_cast<const uint16_t*>(read_logit2_bf16);
        const auto* nw2 = reinterpret_cast<const uint4*>(norm_w2_bf16);
        auto*       o2  = reinterpret_cast<uint4*>(out2_bf16);
        const unsigned int grid = static_cast<unsigned int>(num_tokens);
        if (hidden_size <= 2048) {
            sybila_norm_res::wide_dual_read_rmsnorm_vec8_reg_kernel<1><<<grid, 256, 0, stream>>>(s4, rl1, nw1, o1, rl2, nw2, o2, num_tokens, hidden_size, eps);
        } else if (hidden_size <= 4096) {
            sybila_norm_res::wide_dual_read_rmsnorm_vec8_reg_kernel<2><<<grid, 256, 0, stream>>>(s4, rl1, nw1, o1, rl2, nw2, o2, num_tokens, hidden_size, eps);
        } else {
            sybila_norm_res::wide_dual_read_rmsnorm_vec8_reg_kernel<4><<<grid, 256, 0, stream>>>(s4, rl1, nw1, o1, rl2, nw2, o2, num_tokens, hidden_size, eps);
        }
    } else {
        cdna::sybila_wide_read_rmsnorm(streams_bf16, read_logit1_bf16, norm_w1_bf16, out1_bf16, num_tokens, hidden_size, eps, stream);
        cdna::sybila_wide_read_rmsnorm(streams_bf16, read_logit2_bf16, norm_w2_bf16, out2_bf16, num_tokens, hidden_size, eps, stream);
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
        sybila_norm_res::wide_write_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
            reinterpret_cast<const uint4*>(streams_in_bf16),
            reinterpret_cast<const uint4*>(update_bf16),
            reinterpret_cast<const uint4*>(extra_update_bf16),
            reinterpret_cast<const uint16_t*>(write_logit_bf16),
            reinterpret_cast<const uint16_t*>(retention_logit_bf16),
            reinterpret_cast<uint4*>(streams_out_bf16),
            num_tokens, max_forget);
    } else {
        sybila_norm_res::wide_write_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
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
        sybila_norm_res::mtp_input_shard_norm_3072_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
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
        sybila_norm_res::mtp_input_shard_norm_generic_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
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
    const uint4* h4 = reinterpret_cast<const uint4*>(h_norm_bf16);
    const uint4* w4 = reinterpret_cast<const uint4*>(w_down_inj);
    uint16_t*   d16 = reinterpret_cast<uint16_t*>(d_out_bf16);
    if (num_tokens <= 8) {
        const dim3 grid((inj_out_f32 != nullptr) ? 260u : 256u);
        switch (num_tokens) {
            case 1: sybila_norm_res::hc_mix_down_inj_small_m_kernel<1><<<grid, 256, 0, stream>>>(h4, w4, d16, inj_out_f32, 1); return;
            case 2: sybila_norm_res::hc_mix_down_inj_small_m_kernel<2><<<grid, 256, 0, stream>>>(h4, w4, d16, inj_out_f32, 2); return;
            case 3: sybila_norm_res::hc_mix_down_inj_small_m_kernel<3><<<grid, 256, 0, stream>>>(h4, w4, d16, inj_out_f32, 3); return;
            case 4: sybila_norm_res::hc_mix_down_inj_small_m_kernel<4><<<grid, 256, 0, stream>>>(h4, w4, d16, inj_out_f32, 4); return;
            case 5: sybila_norm_res::hc_mix_down_inj_small_m_kernel<5><<<grid, 256, 0, stream>>>(h4, w4, d16, inj_out_f32, 5); return;
            case 6: sybila_norm_res::hc_mix_down_inj_small_m_kernel<6><<<grid, 256, 0, stream>>>(h4, w4, d16, inj_out_f32, 6); return;
            case 7: sybila_norm_res::hc_mix_down_inj_small_m_kernel<7><<<grid, 256, 0, stream>>>(h4, w4, d16, inj_out_f32, 7); return;
            default: sybila_norm_res::hc_mix_down_inj_small_m_kernel<8><<<grid, 256, 0, stream>>>(h4, w4, d16, inj_out_f32, 8); return;
        }
    }
    const unsigned int gx = static_cast<unsigned int>((num_tokens + 15) / 16);
    const unsigned int gy = (inj_out_f32 != nullptr) ? 17u : 16u;
    if (num_tokens <= 16) {
        sybila_norm_res::hc_mix_down_inj_1w_kernel<true><<<dim3(gx, gy), 64, 0, stream>>>(h4, w4, d16, inj_out_f32, num_tokens);
    } else {
        sybila_norm_res::hc_mix_down_inj_1w_kernel<false><<<dim3(gx, gy), 64, 0, stream>>>(h4, w4, d16, inj_out_f32, num_tokens);
    }
}

void sybila_hc_mix_up_reduce(
    const void* d_bf16, const void* h_norm_bf16, const void* w_up_bf16,
    void* mixed_out_bf16, int32_t num_tokens, hipStream_t stream
) {
    if (num_tokens <= 0) return;
    const uint4*    d4  = reinterpret_cast<const uint4*>(d_bf16);
    const uint16_t* h16 = reinterpret_cast<const uint16_t*>(h_norm_bf16);
    const uint4*    w4  = reinterpret_cast<const uint4*>(w_up_bf16);
    uint16_t*       o16 = reinterpret_cast<uint16_t*>(mixed_out_bf16);
    if (num_tokens <= 4) {
        switch (num_tokens) {
            case 1: sybila_norm_res::hc_mix_up_reduce_small_t_kernel<1><<<dim3(512u), 64, 0, stream>>>(d4, h16, w4, o16); return;
            case 2: sybila_norm_res::hc_mix_up_reduce_small_t_kernel<2><<<dim3(512u), 64, 0, stream>>>(d4, h16, w4, o16); return;
            case 3: sybila_norm_res::hc_mix_up_reduce_small_t_kernel<3><<<dim3(512u), 64, 0, stream>>>(d4, h16, w4, o16); return;
            default: sybila_norm_res::hc_mix_up_reduce_small_t_kernel<4><<<dim3(512u), 64, 0, stream>>>(d4, h16, w4, o16); return;
        }
    }
    const unsigned int gx = static_cast<unsigned int>((num_tokens + 15) / 16);
    if (num_tokens <= 16) {
        sybila_norm_res::hc_mix_up_reduce_1w_kernel<true><<<dim3(gx, 128u), 64, 0, stream>>>(d4, h16, w4, o16, num_tokens);
    } else {
        sybila_norm_res::hc_mix_up_reduce_1w_kernel<false><<<dim3(gx, 128u), 64, 0, stream>>>(d4, h16, w4, o16, num_tokens);
    }
}

void sybila_hc_mix_down_inj_post_gemm(
    const void* down_inj_gemm_bf16, int32_t stride_n, void* d_out_bf16,
    float* inj_out_f32, int32_t num_tokens, hipStream_t stream
) {
    if (num_tokens <= 0 || stride_n <= 0) return;
    sybila_norm_res::hc_mix_down_inj_post_gemm_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(down_inj_gemm_bf16),
        stride_n, reinterpret_cast<uint16_t*>(d_out_bf16), inj_out_f32);
}

void sybila_hc_inj_4row_bf16(
    const void* h_norm_bf16, const void* w_inj_4x8192_bf16,
    float* inj_out_f32, int32_t num_tokens, hipStream_t stream
) {
    if (num_tokens <= 0 || h_norm_bf16 == nullptr || w_inj_4x8192_bf16 == nullptr || inj_out_f32 == nullptr) return;
    if (num_tokens == 1) {
        sybila_norm_res::hc_inj_4row_bf16_kernel<true><<<1u, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(h_norm_bf16),
            reinterpret_cast<const uint4*>(w_inj_4x8192_bf16), inj_out_f32);
    } else {
        sybila_norm_res::hc_inj_4row_bf16_kernel<false><<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(h_norm_bf16),
            reinterpret_cast<const uint4*>(w_inj_4x8192_bf16), inj_out_f32);
    }
}

void sybila_hc_mix_up_reduce_post_gemm(
    const void* up_gemm_bf16, const void* h_norm_bf16,
    void* mixed_out_bf16, int32_t num_tokens, hipStream_t stream
) {
    if (num_tokens <= 0) return;
    sybila_norm_res::hc_mix_up_reduce_post_gemm_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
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
    sybila_norm_res::qwen4_mtp_pre_fc_norms_kernel<<<dim3(static_cast<unsigned int>(num_tokens), 2u), 256, 0, stream>>>(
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
    sybila_norm_res::qwen4_mtp_broadcast_add_norm_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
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
    cdna::sybila_qwen4_mtp_pre_fc_norms(
        next_ids, embed_weight, visual_embeds_bf16, vis_map,
        hc_hidden_bf16, norm_embed_w, norm_hidden_w,
        scratch_embed_bf16, scratch_hn_bf16, num_tokens, vocab_size, stream);

    const unsigned int gx = static_cast<unsigned int>((num_tokens + 15) / 16);
    if (num_tokens <= 16) {
        sybila_norm_res::qwen4_mtp_fc_embed_hidden_add_1w_kernel<true><<<dim3(gx, 128u), 64, 0, stream>>>(
            reinterpret_cast<const uint4*>(scratch_embed_bf16),
            reinterpret_cast<const uint4*>(scratch_hn_bf16),
            reinterpret_cast<const uint4*>(fc_embed_w),
            reinterpret_cast<const uint4*>(fc_hidden_w),
            reinterpret_cast<uint16_t*>(h_out_bf16),
            num_tokens);
    } else {
        sybila_norm_res::qwen4_mtp_fc_embed_hidden_add_1w_kernel<false><<<dim3(gx, 128u), 64, 0, stream>>>(
            reinterpret_cast<const uint4*>(scratch_embed_bf16),
            reinterpret_cast<const uint4*>(scratch_hn_bf16),
            reinterpret_cast<const uint4*>(fc_embed_w),
            reinterpret_cast<const uint4*>(fc_hidden_w),
            reinterpret_cast<uint16_t*>(h_out_bf16),
            num_tokens);
    }

    if (mtp_attn_hc_norm_w != nullptr && h_norm_out_bf16 != nullptr) {
        cdna::sybila_gemma_rmsnorm_bf16(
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
    sybila_norm_res::mhc_broadcast_and_rmsnorm_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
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
        const int32_t max_chunks = ((k_dim >> 2) + 63) >> 6;
        if (sp > max_chunks) sp = max_chunks;
        if (sp < 1) sp = 1;
        const uint2*  x2  = reinterpret_cast<const uint2*>(x_4h_bf16);
        const float4* fn4 = reinterpret_cast<const float4*>(fn_w_f32);
        if (num_tokens <= 6) {
            sybila_norm_res::mhc_prenorm_sinkhorn_zlds_kernel<6><<<static_cast<unsigned int>(sp), 384, 0, stream>>>(
                x2, fn4, hc_scale_f32, hc_base_f32, partial_f32, done_cnt,
                pre_out, post_out, comb_out, num_tokens, k_dim, sp,
                inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sr);
        } else if (num_tokens <= 12) {
            sybila_norm_res::mhc_prenorm_sinkhorn_zlds_kernel<12><<<static_cast<unsigned int>(sp), 384, 0, stream>>>(
                x2, fn4, hc_scale_f32, hc_base_f32, partial_f32, done_cnt,
                pre_out, post_out, comb_out, num_tokens, k_dim, sp,
                inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sr);
        } else {
            sybila_norm_res::mhc_prenorm_sinkhorn_zlds_kernel<16><<<static_cast<unsigned int>(sp), 384, 0, stream>>>(
                x2, fn4, hc_scale_f32, hc_base_f32, partial_f32, done_cnt,
                pre_out, post_out, comb_out, num_tokens, k_dim, sp,
                inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sr);
        }
        return;
    }

    if (num_tokens > 16 && num_tokens <= 128 && ((k_dim & 3) == 0) &&
        (partial_f32 != nullptr) && (done_cnt != nullptr) && (g_sp >= 16) &&
        ((reinterpret_cast<uintptr_t>(x_4h_bf16) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(fn_w_f32) & 15u) == 0u)) {
        const int32_t n_groups   = (num_tokens + 7) >> 3; // 3..16
        const int32_t max_chunks = ((k_dim >> 2) + 63) >> 6;
        int32_t sp = 64 / n_groups;
        if (sp > 16) sp = 16;
        if (sp > max_chunks) sp = max_chunks;
        if (sp < 1) sp = 1;
        sybila_norm_res::mhc_prenorm_sinkhorn_batched8_splitk_kernel
            <<<dim3(static_cast<unsigned int>(sp), static_cast<unsigned int>(n_groups)), 384, 0, stream>>>(
                reinterpret_cast<const uint2*>(x_4h_bf16),
                reinterpret_cast<const float4*>(fn_w_f32),
                hc_scale_f32, hc_base_f32, partial_f32, done_cnt,
                pre_out, post_out, comb_out, num_tokens, k_dim, sp,
                inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sr);
        return;
    }

    if (((k_dim & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(x_4h_bf16) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(fn_w_f32) & 15u) == 0u)) {
        sybila_norm_res::mhc_prenorm_sinkhorn_batched8_kernel
            <<<static_cast<unsigned int>((num_tokens + 7) / 8), 384, 0, stream>>>(
                reinterpret_cast<const uint2*>(x_4h_bf16),
                reinterpret_cast<const float4*>(fn_w_f32),
                hc_scale_f32, hc_base_f32, pre_out, post_out, comb_out,
                num_tokens, k_dim, inv_rms, rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult, sr);
        return;
    }

    sybila_norm_res::mhc_prenorm_sinkhorn_generic_kernel<<<static_cast<unsigned int>(num_tokens), 384, 0, stream>>>(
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
    sybila_norm_res::mhc_post_only_bf16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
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
    sybila_norm_res::mhc_aux_mean_store_bf16_kernel<<<static_cast<unsigned int>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(residual_4h_bf16),
        reinterpret_cast<uint16_t*>(aux_staging_3h_bf16),
        num_tokens, hidden_size, aux_slot);
}

} // namespace sybila::kernels::cdna
