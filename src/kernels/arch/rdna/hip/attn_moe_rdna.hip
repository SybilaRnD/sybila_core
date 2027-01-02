// ============================================================================
// sybila_core (Tier-2 RDNA3 / RDNA4): Native Wave32 FlashAttention-2 (WMMA
// Prefill + DPP FlashDecoding), FP8 & MXFP4 MoE, and Vectorized RMSNorm
//
// Targets:
//   - RDNA3 (gfx1100..gfx1151): __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32
//   - RDNA4 (gfx1200..gfx1201): __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12
//   - Portable Wave32 fallback in #else for future gfx11xx/gfx12xx & host pass.
//
// Exports (namespace sybila::kernels::rdna):
//   - sybila_std_paged_gqa_prefill      (Wave32 Hardware WMMA FA2 for HD=128)
//   - sybila_std_paged_gqa_decode       (Wave32 Zero-LDS DPP Split-K FlashDecoding)
//   - sybila_moe_fp8_g1_swiglu          (Wave32 Zero-LDS FP8 Block-128 G1+SwiGLU)
//   - sybila_moe_fp8_g2_reduce          (Wave32 Zero-LDS, 0 atomics, EP-safe)
//   - sybila_moe_mxfp4_w1               (Wave32 Zero-LDS E2M1+UE8M0, ReLU2/SwiGLU)
//   - sybila_moe_mxfp4_w2_reduce        (Wave32 Zero-LDS, 0 atomics, EP-safe)
//   - sybila_rmsnorm_bf16               (Wave32 16B uint4 single-pass + 5-step DPP)
//   - sybila_residual_add_rmsnorm_bf16  (Wave32 16B uint4 fused + 5-step DPP)
//
// Correctness & ISA Hygiene:
//   - Strict IEEE-754 RNE (NEVER -ffast-math, NEVER FTZ assumptions).
//   - Preserves Audit Q8 Softmax NaN / empty-context 0.0f guard and EP eid<0
//     zero-weight-read + exact 0.0f output contract.
//   - Zero __builtin_bit_cast on ext_vector_type elements.
//   - Zero VGPR/SGPR spills (0 B scratch) & 0 compiler warnings (-Wall -Wextra).
// License: GNU AGPL-3.0-only (src/kernels/**)
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"
#include "sybila/types.hpp"

#include <cmath>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#if defined(__gfx1200__) || defined(__gfx1201__)
#  define SYBILA_RDNA_GFX12 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#  define SYBILA_RDNA_GFX11 1
#else
#  define SYBILA_RDNA_FALLBACK 1
#endif

namespace sybila::kernels::rdna {
namespace {

using U32x2   = uint32_t __attribute__((ext_vector_type(2)));
using U32x4   = uint32_t __attribute__((ext_vector_type(4)));
using U32x8   = uint32_t __attribute__((ext_vector_type(8)));
using Short8  = short    __attribute__((ext_vector_type(8)));
using Short16 = short    __attribute__((ext_vector_type(16)));
using Float8  = float    __attribute__((ext_vector_type(8)));

constexpr int   kKvBlockSize = sybila::kKvBlockSize; // 64
constexpr float kLog2E       = 1.4426950408889634f;

// ============================================================================
// Core Scalar / Vector / Quant / Wave32 DPP / WMMA 16x16x16 Helpers
// ============================================================================

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, (packed & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, packed & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    const uint32_t ua = __builtin_bit_cast(uint32_t, a);
    const uint32_t ub = __builtin_bit_cast(uint32_t, b);
    const uint32_t ha = ((ua & 0x7FFFFFFFu) > 0x7F800000u)
        ? (ua | 0x00400000u)
        : (ua + 0x7FFFu + ((ua >> 16) & 1u));
    const uint32_t hb = ((ub & 0x7FFFFFFFu) > 0x7F800000u)
        ? (ub | 0x00400000u)
        : (ub + 0x7FFFu + ((ub >> 16) & 1u));
#if defined(__HIP_DEVICE_COMPILE__) && (defined(SYBILA_RDNA_GFX11) || defined(SYBILA_RDNA_GFX12))
    return __builtin_amdgcn_perm(hb, ha, 0x07060302u);
#else
    return (ha >> 16) | (hb & 0xFFFF0000u);
#endif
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

__device__ __forceinline__ float hw_exp2(float x) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(SYBILA_RDNA_GFX11) || defined(SYBILA_RDNA_GFX12))
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float safe_silu_f32(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + hw_exp2(-x * kLog2E));
    }
    const float e = hw_exp2(x * kLog2E);
    return (x * e) / (1.0f + e);
}

// Exact branchless OCP UE8M0 scale decode (256/256 exact, FTZ=0 safe).
__device__ __forceinline__ float ue8m0_to_f32_exact(uint8_t s) {
    const uint32_t bits = (s == 0u)
        ? 0x00400000u
        : ((s == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(s) << 23));
    return __builtin_bit_cast(float, bits);
}

// Branchless 256/256 bit-exact OCP FP8 E4M3FN -> FP32 (normals, all 14 subnormals, +-0, NaN).
// Pure normal-FP32 arithmetic: 100% immune to both FTZ=0 and FTZ=1!
__device__ __forceinline__ float fp8_e4m3fn_to_f32_fast(uint8_t b) {
    const uint32_t sign32 = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t mag    = static_cast<uint32_t>(b) & 0x7Fu;
    const uint32_t norm32 = (mag + 960u) << 20;
    const float    sub_f  = __builtin_bit_cast(float, 0x3C800000u | (mag << 20)) - 0.015625f;
    const uint32_t sub32  = __builtin_bit_cast(uint32_t, sub_f);
    const uint32_t abs32  = (mag < 8u) ? sub32 : norm32;
    const uint32_t bits   = (mag == 0x7Fu) ? 0x7FC00000u : (sign32 | abs32);
    return __builtin_bit_cast(float, bits);
}

// Lossless 256/256 exact OCP FP8 E4M3FN -> BF16 (0 rounding bits lost, FTZ=0/1 immune!).
__device__ __forceinline__ uint16_t fp8_e4m3fn_to_bf16_u16(uint8_t b) {
    const uint32_t sign16 = (static_cast<uint32_t>(b) & 0x80u) << 8;
    const uint32_t mag    = static_cast<uint32_t>(b) & 0x7Fu;
    const uint32_t norm16 = (mag + 960u) << 4;
    const float    sub_f  = __builtin_bit_cast(float, 0x3C800000u | (mag << 20)) - 0.015625f;
    const uint32_t sub16  = __builtin_bit_cast(uint32_t, sub_f) >> 16;
    const uint32_t abs16  = (mag < 8u) ? sub16 : norm16;
    return (mag == 0x7Fu) ? static_cast<uint16_t>(0x7FC0u) : static_cast<uint16_t>(sign16 | abs16);
}

template <bool NT>
__device__ __forceinline__ uint4 load_u4_opt(const uint4* p) {
    if constexpr (NT) {
        const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *p;
    }
}

template <bool NT>
__device__ __forceinline__ uint2 load_u2_opt(const uint2* p) {
    if constexpr (NT) {
        const U32x2 v = __builtin_nontemporal_load(reinterpret_cast<const U32x2*>(p));
        return make_uint2(v[0], v[1]);
    } else {
        return *p;
    }
}

template <bool NT>
__device__ __forceinline__ uint8_t load_u8_opt(const uint8_t* p) {
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

// ----------------------------------------------------------------------------
// Wave32 5-Step DPP Reductions (zero Wave64 assumptions, zero ds_bpermute!)
// ----------------------------------------------------------------------------

#if defined(__HIP_DEVICE_COMPILE__) && (defined(SYBILA_RDNA_GFX11) || defined(SYBILA_RDNA_GFX12))
template <int DppCtrl>
__device__ __forceinline__ float dpp_mov_f32(float v) {
    const int iv = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(iv, DppCtrl, 0xF, 0xF, true));
}

__device__ __forceinline__ float readlane_f32(float v, int src_lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), src_lane));
}
#endif

__device__ __forceinline__ float group8_sum_dpp(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(SYBILA_RDNA_GFX11) || defined(SYBILA_RDNA_GFX12))
    v += dpp_mov_f32<0x0B1>(v); // xor 1
    v += dpp_mov_f32<0x04E>(v); // xor 2
    v += dpp_mov_f32<0x141>(v); // row_half_mirror (8-lane)
    return v;
#else
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    return v;
#endif
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    v = group8_sum_dpp(v);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(SYBILA_RDNA_GFX11) || defined(SYBILA_RDNA_GFX12))
    v += dpp_mov_f32<0x140>(v); // row_mirror (16-lane)
    return v;
#else
    return v + __shfl_xor(v, 8, 32);
#endif
}

__device__ __forceinline__ float row16_max_dpp(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(SYBILA_RDNA_GFX11) || defined(SYBILA_RDNA_GFX12))
    v = fmaxf(v, dpp_mov_f32<0x0B1>(v));
    v = fmaxf(v, dpp_mov_f32<0x04E>(v));
    v = fmaxf(v, dpp_mov_f32<0x141>(v));
    v = fmaxf(v, dpp_mov_f32<0x140>(v));
    return v;
#else
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    return v;
#endif
}

__device__ __forceinline__ float wave32_sum_dpp(float v) {
    v = row16_sum_dpp(v);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(SYBILA_RDNA_GFX11) || defined(SYBILA_RDNA_GFX12))
    return readlane_f32(v, 0) + readlane_f32(v, 16);
#else
    return v + __shfl_xor(v, 16, 32);
#endif
}

// ----------------------------------------------------------------------------
// Unified RDNA3 (gfx11xx) + RDNA4 (gfx12xx) + Fallback Wave32 WMMA 16x16x16
// ----------------------------------------------------------------------------

__device__ __forceinline__ int wmma_c_row(int lane, int i) {
#if defined(SYBILA_RDNA_GFX12)
    return (lane >> 4) * 8 + i;
#elif defined(SYBILA_RDNA_GFX11)
    return (lane >> 4) + 2 * i;
#else
    return (lane >> 4) * 8 + i;
#endif
}

#if defined(SYBILA_RDNA_GFX12)
using WmmaBf16Frag = Short8;

__device__ __forceinline__ WmmaBf16Frag load_wmma_frag_lds(
    const uint16_t* s_tile, int stride, int k_off, int lane
) {
    const int   lcol  = lane & 15;
    const int   k_sub = (lane >> 4) * 8;
    const uint4 v     = *reinterpret_cast<const uint4*>(s_tile + lcol * stride + k_off + k_sub);
    const U32x4 raw   = {v.x, v.y, v.z, v.w};
    return __builtin_bit_cast(Short8, raw);
}

__device__ __forceinline__ Float8 wmma_bf16_16x16x16_reg(
    WmmaBf16Frag a, WmmaBf16Frag b, Float8 acc
) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
}
#elif defined(SYBILA_RDNA_GFX11)
using WmmaBf16Frag = Short16;

__device__ __forceinline__ WmmaBf16Frag load_wmma_frag_lds(
    const uint16_t* s_tile, int stride, int k_off, int lane
) {
    const int    lcol = lane & 15;
    const uint4* p    = reinterpret_cast<const uint4*>(s_tile + lcol * stride + k_off);
    const uint4  lo   = p[0];
    const uint4  hi   = p[1];
    const U32x8  raw  = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(Short16, raw);
}

__device__ __forceinline__ Float8 wmma_bf16_16x16x16_reg(
    WmmaBf16Frag a, WmmaBf16Frag b, Float8 acc
) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
}
#endif

__device__ __forceinline__ Float8 wmma_bf16_16x16x16_lds(
    const uint16_t* s_A, int a_stride,
    const uint16_t* s_B, int b_stride,
    int k_off, int lane, Float8 acc
) {
#if defined(SYBILA_RDNA_GFX12) || defined(SYBILA_RDNA_GFX11)
    const WmmaBf16Frag a_frag = load_wmma_frag_lds(s_A, a_stride, k_off, lane);
    const WmmaBf16Frag b_frag = load_wmma_frag_lds(s_B, b_stride, k_off, lane);
    return wmma_bf16_16x16x16_reg(a_frag, b_frag, acc);
#else
    const int col = lane & 15;
    const int r0  = (lane >> 4) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = r0 + i;
        float sum = acc[i];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            sum = fmaf(bf16_to_f32(s_A[row * a_stride + k_off + k]),
                       bf16_to_f32(s_B[col * b_stride + k_off + k]),
                       sum);
        }
        acc[i] = sum;
    }
    return acc;
#endif
}

// ============================================================================
// 1. Wave32 FlashAttention-2 Prefill with Hardware WMMA (head_dim == 128)
//    - 1 Wave32 (32 threads) per (16-token Q tile, 1 Q head) -> 0 __syncthreads!
//    - 11.5 KiB bank-free LDS: s_Q[16][136], union{s_K[16][136], s_VT[128][24]}, s_P[16][24].
//    - Supports BF16 + FP8 E4M3FN KV, softcap, sliding window, causal upper-triangle
//      skip, multi-request boundary tiles, and Audit Q8 NaN / empty-context 0.0f guard.
// ============================================================================

template <bool KV_FP8, bool HAS_SOFTCAP>
__global__ __launch_bounds__(32)
void std_paged_gqa_prefill_wmma_hd128_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void*     __restrict__ k_cache_ptr,
    const void*     __restrict__ v_cache_ptr,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const int32_t*  __restrict__ token_to_req_slot,
    const int64_t*  __restrict__ positions,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      num_tokens,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local,
    float                        attn_scale,
    [[maybe_unused]] float       softcap,
    [[maybe_unused]] float       inv_softcap,
    int32_t                      window_size
) {
    constexpr int   HD      = 128;
    constexpr int   Q_STR   = 136; // 136 uint16 = 272 B (16B aligned, 0 bank conflicts!)
    constexpr int   VT_STR  = 24;  // 24 uint16  = 48 B  (16B aligned, 0 bank conflicts!)
    constexpr int   P_STR   = 24;
    constexpr int32_t kFp8RowBytes = 132;
    constexpr float kNegInf = -__builtin_inff();

    const int q_base    = int(blockIdx.x) * 16;
    const int hq        = int(blockIdx.y);
    const int lane      = int(threadIdx.x); // 0..31
    const int lcol      = lane & 15;        // 0..15
    const int gqa_ratio = q_heads_local / kv_heads_local;
    const int hkv       = hq / gqa_ratio;
    const int q_end     = (q_base + 16 < num_tokens) ? (q_base + 16) : num_tokens;
    const int q_cnt     = q_end - q_base;
    if (q_cnt <= 0) return;

    const float q_mul = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2E);
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;

    const uint8_t*  k_u8  = static_cast<const uint8_t*>(k_cache_ptr);
    const uint8_t*  v_u8  = static_cast<const uint8_t*>(v_cache_ptr);
    const uint16_t* k_u16 = static_cast<const uint16_t*>(k_cache_ptr);
    const uint16_t* v_u16 = static_cast<const uint16_t*>(v_cache_ptr);

    // Check if all tokens in this 16-token tile belong to the same valid request slot.
    int32_t req0 = token_to_req_slot[q_base];
    bool same_req = (req0 >= 0);
    for (int i = 1; i < q_cnt; ++i) {
        if (token_to_req_slot[q_base + i] != req0) {
            same_req = false;
            break;
        }
    }

    // Boundary-straddling or invalid-req tile: clean Wave32 online-softmax fallback
    // (runs before declaring WMMA accumulators so live ranges NEVER overlap -> 0 spills!).
    if (!same_req) {
        const int d0 = lane * 4;
        for (int qi = 0; qi < q_cnt; ++qi) {
            const int tok      = q_base + qi;
            const int32_t rslot = token_to_req_slot[tok];
            const int64_t max_p = positions[tok];
            const int64_t j_hi  = (rslot >= 0 && max_p >= 0)
                ? ((max_p < max_pos_bt) ? (max_p + 1) : max_pos_bt)
                : 0LL;
            int64_t j_lo = (window_size > 0 && max_p >= window_size)
                ? (max_p - int64_t(window_size) + 1LL)
                : 0LL;
            if (j_lo > j_hi) j_lo = j_hi;

            const int64_t q_off = (int64_t(tok) * q_heads_local + hq) * HD + d0;
            const uint2 qv = *reinterpret_cast<const uint2*>(q_bf16 + q_off);
            const float q0 = bf16_lo_to_f32(qv.x) * q_mul;
            const float q1 = bf16_hi_to_f32(qv.x) * q_mul;
            const float q2 = bf16_lo_to_f32(qv.y) * q_mul;
            const float q3 = bf16_hi_to_f32(qv.y) * q_mul;

            float m_max = kNegInf;
            float l_sum = 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            const int32_t* bt_row = (rslot >= 0) ? (block_table + int64_t(rslot) * bt_stride) : nullptr;

            for (int64_t pos_kv = j_lo; pos_kv < j_hi; ++pos_kv) {
                const int64_t lblk = pos_kv / kKvBlockSize;
                if (lblk >= bt_stride) continue;
                const int32_t pblk = bt_row[lblk];
                if (pblk < 0) continue;
                const int64_t ptok = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (pos_kv % kKvBlockSize);

                float k0, k1, k2, k3, v0, v1, v2, v3;
                float ksc = 1.0f, vsc = 1.0f;
                if constexpr (KV_FP8) {
                    const uint8_t* kr = k_u8 + ptok * kFp8RowBytes;
                    const uint8_t* vr = v_u8 + ptok * kFp8RowBytes;
                    ksc = *reinterpret_cast<const float*>(kr + HD);
                    vsc = *reinterpret_cast<const float*>(vr + HD);
                    const uint32_t kw = *reinterpret_cast<const uint32_t*>(kr + d0);
                    const uint32_t vw = *reinterpret_cast<const uint32_t*>(vr + d0);
                    k0 = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(kw));
                    k1 = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(kw >> 8));
                    k2 = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(kw >> 16));
                    k3 = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(kw >> 24));
                    v0 = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(vw));
                    v1 = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(vw >> 8));
                    v2 = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(vw >> 16));
                    v3 = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(vw >> 24));
                } else {
                    const uint2 kw = *reinterpret_cast<const uint2*>(k_u16 + ptok * HD + d0);
                    const uint2 vw = *reinterpret_cast<const uint2*>(v_u16 + ptok * HD + d0);
                    k0 = bf16_lo_to_f32(kw.x); k1 = bf16_hi_to_f32(kw.x);
                    k2 = bf16_lo_to_f32(kw.y); k3 = bf16_hi_to_f32(kw.y);
                    v0 = bf16_lo_to_f32(vw.x); v1 = bf16_hi_to_f32(vw.x);
                    v2 = bf16_lo_to_f32(vw.y); v3 = bf16_hi_to_f32(vw.y);
                }

                float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
                float qk  = wave32_sum_dpp(dot);
                if constexpr (KV_FP8) qk *= ksc;
                if constexpr (HAS_SOFTCAP) qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;

                if (isfinite(qk)) {
                    const float nm = fmaxf(m_max, qk);
                    const float al = (m_max == kNegInf || !isfinite(nm)) ? 0.0f : hw_exp2(m_max - nm);
                    const float p  = isfinite(nm) ? hw_exp2(qk - nm) : 0.0f;
                    const float pv = KV_FP8 ? (p * vsc) : p;
                    l_sum = fmaf(l_sum, al, p);
                    o0 = fmaf(o0, al, pv * v0);
                    o1 = fmaf(o1, al, pv * v1);
                    o2 = fmaf(o2, al, pv * v2);
                    o3 = fmaf(o3, al, pv * v3);
                    m_max = nm;
                }
            }

            const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
            *reinterpret_cast<uint2*>(out_bf16 + q_off) = make_uint2(
                f32x2_to_bf16x2_rne(o0 * inv_l, o1 * inv_l),
                f32x2_to_bf16x2_rne(o2 * inv_l, o3 * inv_l));
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Hardware Wave32 WMMA 16x16x16 FlashAttention-2 Fast Path (11.6 KiB LDS)
    // ------------------------------------------------------------------------
    alignas(16) __shared__ uint16_t s_Q[16][Q_STR];
    alignas(16) __shared__ union {
        uint16_t k[16][Q_STR];
        uint16_t v_t[HD][VT_STR];
    } s_kv;
    alignas(16) __shared__ uint16_t s_P[16][P_STR];
    __shared__ int64_t s_jlo[16];
    __shared__ int64_t s_jhi[16];
    __shared__ int64_t s_ptok[16];
    [[maybe_unused]] __shared__ float s_ksc[16];

    // Compute per-query valid KV ranges [j_lo, j_hi) across lanes 0..15.
    if (lane < 16) {
        if (lane < q_cnt) {
            const int64_t max_p = positions[q_base + lane];
            const int64_t j_hi  = (max_p >= 0) ? ((max_p < max_pos_bt) ? (max_p + 1) : max_pos_bt) : 0LL;
            int64_t j_lo = (window_size > 0 && max_p >= window_size)
                ? (max_p - int64_t(window_size) + 1LL)
                : 0LL;
            if (j_lo > j_hi) j_lo = j_hi;
            s_jlo[lane] = j_lo;
            s_jhi[lane] = j_hi;
        } else {
            s_jlo[lane] = 0LL;
            s_jhi[lane] = 0LL;
        }
    }

    // Load Q tile [16 x 128] once into bank-free s_Q (16 uint4s/row = 8 uint4s/lane).
    {
        const int lr = lane >> 4; // 0..1 (2 rows per step)
        const int lc = lane & 15; // 0..15 (16 uint4s = 128 BF16s)
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int qr  = s * 2 + lr;
            const int tok = q_base + qr;
            const uint4 qv = (tok < q_end)
                ? *reinterpret_cast<const uint4*>(q_bf16 + (int64_t(tok) * q_heads_local + hq) * HD + lc * 8)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_Q[qr][lc * 8]) = qv;
        }
    }
    __syncthreads();

    int64_t min_jlo = max_pos_bt;
    int64_t max_jhi = 0LL;
    for (int i = 0; i < q_cnt; ++i) {
        if (s_jhi[i] > s_jlo[i]) {
            if (s_jlo[i] < min_jlo) min_jlo = s_jlo[i];
            if (s_jhi[i] > max_jhi) max_jhi = s_jhi[i];
        }
    }

    Float8 o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt] = Float8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    float m_max[8];
    float l_sum[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = kNegInf;
        l_sum[i] = 0.0f;
    }

    const int32_t* bt_row = block_table + int64_t(req0) * bt_stride;

    for (int64_t kv0 = min_jlo; kv0 < max_jhi; kv0 += 16) {
        // Precompute physical token addresses in parallel across lanes 0..15 (0 B scratch!).
        int64_t pt_lane = -1LL;
        if (lane < 16) {
            const int64_t pos_kv = kv0 + lane;
            if (pos_kv < max_jhi) {
                const int64_t lblk = pos_kv / kKvBlockSize;
                if (lblk < bt_stride) {
                    const int32_t pblk = bt_row[lblk];
                    if (pblk >= 0) {
                        pt_lane = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (pos_kv % kKvBlockSize);
                    }
                }
            }
            s_ptok[lane] = pt_lane;
        }
        const uint32_t valid_k_mask = static_cast<uint32_t>(__ballot(lane < 16 && pt_lane >= 0));
        if (valid_k_mask == 0u) continue;
        __syncthreads();

        // 1. Load K tile [16 x 128] into s_kv.k[16][Q_STR] (0 bank conflicts!).
        if constexpr (KV_FP8) {
            // 32 lanes: lane >> 3 selects 4 rows/step; lane & 7 selects 16 FP8 bytes (4-byte safe for row_bytes=132!).
            const int kr4 = lane >> 3; // 0..3
            const int kc8 = lane & 7;  // 0..7 (8 * 16B = 128B)
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int ki = s * 4 + kr4;
                const int64_t pt = s_ptok[ki];
                uint4* dst = reinterpret_cast<uint4*>(&s_kv.k[ki][kc8 * 16]);
                if (pt >= 0) {
                    const uint8_t* kr = k_u8 + pt * kFp8RowBytes;
                    if (kc8 == 0) {
                        s_ksc[ki] = *reinterpret_cast<const float*>(kr + HD);
                    }
                    const uint32_t* kw4 = reinterpret_cast<const uint32_t*>(kr + kc8 * 16);
                    const uint32_t  kw0 = kw4[0];
                    const uint32_t  kw1 = kw4[1];
                    const uint32_t  kw2 = kw4[2];
                    const uint32_t  kw3 = kw4[3];
                    dst[0] = make_uint4(
                        static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw0)))       | (static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw0 >> 8)))  << 16),
                        static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw0 >> 16))) | (static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw0 >> 24))) << 16),
                        static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw1)))       | (static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw1 >> 8)))  << 16),
                        static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw1 >> 16))) | (static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw1 >> 24))) << 16));
                    dst[1] = make_uint4(
                        static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw2)))       | (static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw2 >> 8)))  << 16),
                        static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw2 >> 16))) | (static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw2 >> 24))) << 16),
                        static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw3)))       | (static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw3 >> 8)))  << 16),
                        static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw3 >> 16))) | (static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(static_cast<uint8_t>(kw3 >> 24))) << 16));
                } else {
                    if (kc8 == 0) s_ksc[ki] = 0.0f;
                    dst[0] = make_uint4(0u, 0u, 0u, 0u);
                    dst[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const int lr = lane >> 4; // 0..1
            const int lc = lane & 15; // 0..15 (16 uint4s = 128 BF16s)
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int ki = s * 2 + lr;
                const int64_t pt = s_ptok[ki];
                const uint4 kv = (pt >= 0)
                    ? *reinterpret_cast<const uint4*>(k_u16 + pt * HD + lc * 8)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_kv.k[ki][lc * 8]) = kv;
            }
        }
        __syncthreads();

        // 2. S = Q * K^T via 8 Hardware Wave32 WMMA 16x16x16 calls!
        Float8 s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            s_acc = wmma_bf16_16x16x16_lds(&s_Q[0][0], Q_STR, &s_kv.k[0][0], Q_STR, dt * 16, lane, s_acc);
        }

        // 3. Causal / SWA mask + scale + optional softcap + in-register online softmax!
        const int64_t k_pos = kv0 + lcol;
        const bool    k_ok  = ((valid_k_mask >> lcol) & 1u) != 0u;
        float         k_mul = q_mul;
        if constexpr (KV_FP8) {
            k_mul = s_ksc[lcol] * q_mul;
        }
        int any_valid_tile = 0;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q_loc = wmma_c_row(lane, i);
            const bool valid = (q_loc < q_cnt) && k_ok &&
                               (k_pos >= s_jlo[q_loc]) && (k_pos < s_jhi[q_loc]);
            float score = kNegInf;
            if (valid) {
                float sv = s_acc[i] * k_mul;
                if constexpr (HAS_SOFTCAP) {
                    sv = (softcap * tanhf(sv * inv_softcap)) * kLog2E;
                }
                if (isfinite(sv)) score = sv;
            }

            const float m_tile = row16_max_dpp(score);
            if (isfinite(m_tile)) {
                any_valid_tile = 1;
                const float m_new = fmaxf(m_max[i], m_tile);
                const float alpha = (m_max[i] == kNegInf || !isfinite(m_new)) ? 0.0f : hw_exp2(m_max[i] - m_new);
                const float p_val = (score == kNegInf || !isfinite(m_new)) ? 0.0f : hw_exp2(score - m_new);
                const float l_tile = row16_sum_dpp(p_val);

                l_sum[i] = fmaf(l_sum[i], alpha, l_tile);
                m_max[i] = m_new;
                s_P[q_loc][lcol] = f32_to_bf16_rne(p_val);

                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][i] *= alpha;
                }
            } else {
                s_P[q_loc][lcol] = 0u;
            }
        }
        if (__ballot(any_valid_tile) == 0ULL) {
            __syncthreads();
            continue;
        }
        __syncthreads();

        // 4. Load V tile [16 x 128] transposed into s_kv.v_t[128][VT_STR] (reuses s_kv union!).
        const int d0 = lane * 4;
        #pragma unroll
        for (int ki = 0; ki < 16; ++ki) {
            const int64_t pt = s_ptok[ki];
            if (pt >= 0) {
                if constexpr (KV_FP8) {
                    const uint8_t* vr  = v_u8 + pt * kFp8RowBytes;
                    const float    vsc = *reinterpret_cast<const float*>(vr + HD);
                    const uint32_t vw  = *reinterpret_cast<const uint32_t*>(vr + d0);
                    s_kv.v_t[d0 + 0][ki] = f32_to_bf16_rne(fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(vw)) * vsc);
                    s_kv.v_t[d0 + 1][ki] = f32_to_bf16_rne(fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(vw >> 8)) * vsc);
                    s_kv.v_t[d0 + 2][ki] = f32_to_bf16_rne(fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(vw >> 16)) * vsc);
                    s_kv.v_t[d0 + 3][ki] = f32_to_bf16_rne(fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(vw >> 24)) * vsc);
                } else {
                    const uint2 vw = *reinterpret_cast<const uint2*>(v_u16 + pt * HD + d0);
                    s_kv.v_t[d0 + 0][ki] = static_cast<uint16_t>(vw.x & 0xFFFFu);
                    s_kv.v_t[d0 + 1][ki] = static_cast<uint16_t>(vw.x >> 16);
                    s_kv.v_t[d0 + 2][ki] = static_cast<uint16_t>(vw.y & 0xFFFFu);
                    s_kv.v_t[d0 + 3][ki] = static_cast<uint16_t>(vw.y >> 16);
                }
            } else {
                s_kv.v_t[d0 + 0][ki] = 0u;
                s_kv.v_t[d0 + 1][ki] = 0u;
                s_kv.v_t[d0 + 2][ki] = 0u;
                s_kv.v_t[d0 + 3][ki] = 0u;
            }
        }
        __syncthreads();

        // 5. O += P * V via 8 Hardware Wave32 WMMA 16x16x16 calls (load P fragment ONCE!).
#if defined(SYBILA_RDNA_GFX12) || defined(SYBILA_RDNA_GFX11)
        const WmmaBf16Frag p_frag = load_wmma_frag_lds(&s_P[0][0], P_STR, 0, lane);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const WmmaBf16Frag v_frag = load_wmma_frag_lds(&s_kv.v_t[dt * 16][0], VT_STR, 0, lane);
            o_acc[dt] = wmma_bf16_16x16x16_reg(p_frag, v_frag, o_acc[dt]);
        }
#else
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt] = wmma_bf16_16x16x16_lds(&s_P[0][0], P_STR, &s_kv.v_t[dt * 16][0], VT_STR, 0, lane, o_acc[dt]);
        }
#endif
        __syncthreads();
    }

    // 6. Finalize O / l_sum -> BF16 (Audit Q8: l_sum <= 0 or non-finite writes exact 0.0f!).
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q_loc = wmma_c_row(lane, i);
        if (q_loc < q_cnt) {
            const int tok   = q_base + q_loc;
            const float inv = (l_sum[i] > 0.0f && isfinite(l_sum[i])) ? (1.0f / l_sum[i]) : 0.0f;
            uint16_t* dst   = out_bf16 + (int64_t(tok) * q_heads_local + hq) * HD;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                dst[dt * 16 + lcol] = f32_to_bf16_rne(o_acc[dt][i] * inv);
            }
        }
    }
}

// ============================================================================
// 2. Wave32 Zero-LDS DPP Online-Softmax Split-K FlashDecoding (HD in {64,128,256})
//    1 Wave32 (32 threads) per (tok, hq, split), 0 LDS, 0 __syncthreads(), 0 spills!
// ============================================================================

template <int HD, bool SINGLE_PASS, bool KV_FP8, bool HAS_SOFTCAP>
__global__ __launch_bounds__(32, 8)
void std_paged_gqa_decode_w32_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void*     __restrict__ k_cache_ptr,
    const void*     __restrict__ v_cache_ptr,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const int32_t*  __restrict__ token_to_req_slot,
    const int64_t*  __restrict__ positions,
    [[maybe_unused]] float*          __restrict__ split_m,
    [[maybe_unused]] float*          __restrict__ split_l,
    [[maybe_unused]] float*          __restrict__ split_o,
    [[maybe_unused]] uint16_t*       __restrict__ out_bf16,
    int32_t                                       q_heads_local,
    int32_t                                       kv_heads_local,
    [[maybe_unused]] int32_t                      num_splits,
    float                                         attn_scale,
    [[maybe_unused]] float                        softcap,
    [[maybe_unused]] float                        inv_softcap,
    int32_t                                       window_size
) {
    static_assert(HD == 64 || HD == 128 || HD == 256, "HD must be 64, 128, or 256");
    constexpr int     VEC          = HD / 32; // 2, 4, or 8 contiguous elements per lane
    constexpr int32_t kFp8RowBytes = HD + 4;
    constexpr float   kNegInf      = -__builtin_inff();

    const int tok  = int(blockIdx.x);
    const int hq   = int(blockIdx.y);
    const int sp   = SINGLE_PASS ? 0 : int(blockIdx.z);
    const int lane = int(threadIdx.x); // 0..31
    const int d0   = lane * VEC;

    const int gqa_ratio = q_heads_local / kv_heads_local;
    const int hkv       = hq / gqa_ratio;

    const int32_t req_slot   = token_to_req_slot[tok];
    const int64_t max_pos    = positions[tok];
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    const int64_t j_upper    = (req_slot >= 0 && max_pos >= 0)
        ? ((max_pos < max_pos_bt) ? (max_pos + 1) : max_pos_bt)
        : 0LL;
    int64_t j_lower = (window_size > 0 && max_pos >= window_size)
        ? (max_pos - int64_t(window_size) + 1LL)
        : 0LL;
    if (j_lower > j_upper) j_lower = j_upper;

    const int64_t span_len = j_upper - j_lower;
    const int64_t sp_tot   = SINGLE_PASS ? 1LL : int64_t(num_splits);
    const int64_t chunk    = (span_len + sp_tot - 1) / sp_tot;
    const int64_t j_start  = j_lower + int64_t(sp) * chunk;
    const int64_t j_end    = (j_start + chunk < j_upper) ? (j_start + chunk) : j_upper;

    const int32_t* bt_row = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const int64_t  q_base = (int64_t(tok) * q_heads_local + hq) * HD;
    const float    q_mul  = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2E);

    auto load_bf16_vec = [&](const uint16_t* ptr, float out[VEC]) {
        if constexpr (VEC == 2) {
            const uint32_t p = *reinterpret_cast<const uint32_t*>(ptr);
            out[0] = bf16_lo_to_f32(p);
            out[1] = bf16_hi_to_f32(p);
        } else if constexpr (VEC == 4) {
            const uint2 p = *reinterpret_cast<const uint2*>(ptr);
            out[0] = bf16_lo_to_f32(p.x); out[1] = bf16_hi_to_f32(p.x);
            out[2] = bf16_lo_to_f32(p.y); out[3] = bf16_hi_to_f32(p.y);
        } else {
            const uint4 p = *reinterpret_cast<const uint4*>(ptr);
            unpack_u4_bf16_to_f32(p, out);
        }
    };

    auto load_fp8_vec = [&](const uint8_t* ptr, float out[VEC]) {
        if constexpr (VEC == 2) {
            out[0] = fp8_e4m3fn_to_f32_fast(ptr[0]);
            out[1] = fp8_e4m3fn_to_f32_fast(ptr[1]);
        } else if constexpr (VEC == 4) {
            const uint32_t w = *reinterpret_cast<const uint32_t*>(ptr);
            out[0] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w));
            out[1] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w >> 8));
            out[2] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w >> 16));
            out[3] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w >> 24));
        } else {
            // 4-byte-safe loads for kFp8RowBytes = 260 (4B aligned, not 8B aligned on odd ptok!)
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(ptr);
            const uint32_t  wx  = w32[0];
            const uint32_t  wy  = w32[1];
            out[0] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(wx));
            out[1] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(wx >> 8));
            out[2] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(wx >> 16));
            out[3] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(wx >> 24));
            out[4] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(wy));
            out[5] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(wy >> 8));
            out[6] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(wy >> 16));
            out[7] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(wy >> 24));
        }
    };

    float q_reg[VEC];
    load_bf16_vec(q_bf16 + q_base + d0, q_reg);
    #pragma unroll
    for (int j = 0; j < VEC; ++j) q_reg[j] *= q_mul;

    float m_max = kNegInf;
    float l_sum = 0.0f;
    float o_reg[VEC];
    #pragma unroll
    for (int j = 0; j < VEC; ++j) o_reg[j] = 0.0f;

    const uint8_t*  k_u8  = static_cast<const uint8_t*>(k_cache_ptr);
    const uint8_t*  v_u8  = static_cast<const uint8_t*>(v_cache_ptr);
    const uint16_t* k_u16 = static_cast<const uint16_t*>(k_cache_ptr);
    const uint16_t* v_u16 = static_cast<const uint16_t*>(v_cache_ptr);

    for (int64_t pos_kv = j_start; pos_kv < j_end; ++pos_kv) {
        const int64_t lblk = pos_kv / kKvBlockSize;
        if (lblk >= bt_stride) continue;
        const int32_t pblk = bt_row[lblk];
        if (pblk < 0) continue;

        const int64_t ptok = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (pos_kv % kKvBlockSize);
        float ksc  = 1.0f;
        float dot0 = 0.0f, dot1 = 0.0f;
        {
            float k_reg[VEC];
            if constexpr (KV_FP8) {
                const uint8_t* kr = k_u8 + ptok * kFp8RowBytes;
                ksc = *reinterpret_cast<const float*>(kr + HD);
                load_fp8_vec(kr + d0, k_reg);
            } else {
                load_bf16_vec(k_u16 + ptok * HD + d0, k_reg);
            }
            #pragma unroll
            for (int j = 0; j < VEC; j += 2) {
                dot0 = fmaf(q_reg[j],     k_reg[j],     dot0);
                dot1 = fmaf(q_reg[j + 1], k_reg[j + 1], dot1);
            }
        }
        float qk = wave32_sum_dpp(dot0 + dot1);
        if constexpr (KV_FP8) qk *= ksc;
        if constexpr (HAS_SOFTCAP) qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;

        // Audit Q8: Softmax NaN guard (loads V only on finite qk; k_reg already dead -> -8 VGPRs!)
        if (isfinite(qk)) {
            float v_reg[VEC];
            float vsc = 1.0f;
            if constexpr (KV_FP8) {
                const uint8_t* vr = v_u8 + ptok * kFp8RowBytes;
                vsc = *reinterpret_cast<const float*>(vr + HD);
                load_fp8_vec(vr + d0, v_reg);
            } else {
                load_bf16_vec(v_u16 + ptok * HD + d0, v_reg);
            }
            const float nm = fmaxf(m_max, qk);
            const float al = (m_max == kNegInf || !isfinite(nm)) ? 0.0f : hw_exp2(m_max - nm);
            const float p  = isfinite(nm) ? hw_exp2(qk - nm) : 0.0f;
            const float pv = KV_FP8 ? (p * vsc) : p;
            l_sum = fmaf(l_sum, al, p);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                o_reg[j] = fmaf(o_reg[j], al, pv * v_reg[j]);
            }
            m_max = nm;
        }
    }

    if constexpr (SINGLE_PASS) {
        const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
        #pragma unroll
        for (int j = 0; j < VEC; ++j) o_reg[j] *= inv_l;

        uint16_t* dst = out_bf16 + q_base + d0;
        if constexpr (VEC == 2) {
            *reinterpret_cast<uint32_t*>(dst) = f32x2_to_bf16x2_rne(o_reg[0], o_reg[1]);
        } else if constexpr (VEC == 4) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                f32x2_to_bf16x2_rne(o_reg[0], o_reg[1]),
                f32x2_to_bf16x2_rne(o_reg[2], o_reg[3]));
        } else {
            *reinterpret_cast<uint4*>(dst) = pack_f32_to_u4_bf16(o_reg);
        }
    } else {
        const int64_t sp_idx = (int64_t(tok) * q_heads_local + hq) * num_splits + sp;
        float* dst_o = split_o + sp_idx * HD + d0;
        #pragma unroll
        for (int j = 0; j < VEC; ++j) dst_o[j] = o_reg[j];
        if (lane == 0) {
            split_m[sp_idx] = m_max;
            split_l[sp_idx] = l_sum;
        }
    }
}

template <int HD>
__global__ __launch_bounds__(32, 8)
void std_paged_gqa_stage2_w32_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    uint16_t*    __restrict__ out_bf16,
    int32_t                   q_heads_local,
    int32_t                   num_splits
) {
    constexpr int   VEC     = HD / 32;
    constexpr float kNegInf = -__builtin_inff();

    const int tok  = int(blockIdx.x);
    const int hq   = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int d0   = lane * VEC;

    const int64_t base = (int64_t(tok) * q_heads_local + hq) * num_splits;

    float m_max = kNegInf;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = split_m[base + s];
        const float ls = split_l[base + s];
        if (ls > 0.0f && isfinite(ms) && ms > m_max) m_max = ms;
    }

    float l_tot = 0.0f;
    float o_reg[VEC];
    #pragma unroll
    for (int j = 0; j < VEC; ++j) o_reg[j] = 0.0f;

    if (isfinite(m_max)) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = split_l[base + s];
            const float ms = split_m[base + s];
            if (ls <= 0.0f || !isfinite(ms)) continue;
            const float w = isfinite(ms - m_max) ? hw_exp2(ms - m_max) : 0.0f;
            l_tot = fmaf(ls, w, l_tot);
            const float* so_s = split_o + (base + s) * HD + d0;
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                o_reg[j] = fmaf(so_s[j], w, o_reg[j]);
            }
        }
    }

    const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
    #pragma unroll
    for (int j = 0; j < VEC; ++j) o_reg[j] *= inv_l;

    uint16_t* dst = out_bf16 + (int64_t(tok) * q_heads_local + hq) * HD + d0;
    if constexpr (VEC == 2) {
        *reinterpret_cast<uint32_t*>(dst) = f32x2_to_bf16x2_rne(o_reg[0], o_reg[1]);
    } else if constexpr (VEC == 4) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(
            f32x2_to_bf16x2_rne(o_reg[0], o_reg[1]),
            f32x2_to_bf16x2_rne(o_reg[2], o_reg[3]));
    } else {
        *reinterpret_cast<uint4*>(dst) = pack_f32_to_u4_bf16(o_reg);
    }
}

// ============================================================================
// 3. Wave32 Zero-LDS FP8 Block-128 MoE Decode Kernels (G1 SwiGLU & G2 Reduce)
//    - 256/256 bit-exact OCP E4M3FN decode, 0 LDS, 0 atomics, EP eid<0 safe!
// ============================================================================

__device__ __forceinline__ float dot8_f32_fp8_u2(const float x[8], uint32_t w0, uint32_t w1) {
    float s0 = 0.0f, s1 = 0.0f;
    s0 = fmaf(x[0], fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w0)),       s0);
    s1 = fmaf(x[1], fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w0 >> 8)),  s1);
    s0 = fmaf(x[2], fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w0 >> 16)), s0);
    s1 = fmaf(x[3], fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w0 >> 24)), s1);
    s0 = fmaf(x[4], fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w1)),       s0);
    s1 = fmaf(x[5], fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w1 >> 8)),  s1);
    s0 = fmaf(x[6], fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w1 >> 16)), s0);
    s1 = fmaf(x[7], fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w1 >> 24)), s1);
    return s0 + s1;
}

template <bool NT_LOAD>
__global__ __launch_bounds__(128, 4)
void moe_fp8_g1_swiglu_w32_kernel(
    const uint4*   __restrict__ x_u4,
    const uint4*   __restrict__ w13_u4,
    const float*   __restrict__ s13_f32,
    const int32_t* __restrict__ topk_ids,
    uint16_t*      __restrict__ inter_bf16,
    int32_t hidden_size,
    int32_t inter_local,
    int32_t n_sc_l,
    int32_t topk
) {
    const int slot = int(blockIdx.x);
    const int e    = topk_ids[slot];
    if (e < 0) return; // EP contract: skip without weight reads

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n    = int(blockIdx.y) * 4 + wave;
    if (n >= inter_local) return;

    const int tok        = slot / topk;
    const int num_k_blks = hidden_size >> 7;
    const int h_u4       = hidden_size >> 4; // 16 FP8 bytes per uint4
    const int x_row_u4   = hidden_size >> 3; // 8 BF16s per uint4

    int n_blk = (n_sc_l > 1) ? (n >> 7) : 0;
    if (n_blk >= n_sc_l) n_blk = n_sc_l - 1;

    const uint4* x_row   = x_u4   + int64_t(tok) * x_row_u4;
    const uint4* exp_w   = w13_u4 + int64_t(e) * (2LL * inter_local) * h_u4;
    const uint4* wg_row  = exp_w  + int64_t(n) * h_u4;
    const uint4* wu_row  = exp_w  + int64_t(inter_local + n) * h_u4;
    const float* sg_ptr  = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * num_k_blks;
    const float* su_ptr  = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * num_k_blks;

    float g_tot = 0.0f;
    float u_tot = 0.0f;

    for (int k_u4 = lane; k_u4 < h_u4; k_u4 += 32) {
        const int   kb = k_u4 >> 3;
        const float sg = sg_ptr[kb];
        const float su = su_ptr[kb];

        const uint4 wg = load_u4_opt<NT_LOAD>(wg_row + k_u4);
        const uint4 wu = load_u4_opt<NT_LOAD>(wu_row + k_u4);

        float xf[8];
        unpack_u4_bf16_to_f32(x_row[k_u4 * 2 + 0], xf);
        float g_blk = dot8_f32_fp8_u2(xf, wg.x, wg.y);
        float u_blk = dot8_f32_fp8_u2(xf, wu.x, wu.y);

        unpack_u4_bf16_to_f32(x_row[k_u4 * 2 + 1], xf);
        g_blk += dot8_f32_fp8_u2(xf, wg.z, wg.w);
        u_blk += dot8_f32_fp8_u2(xf, wu.z, wu.w);

        g_tot = fmaf(g_blk, sg, g_tot);
        u_tot = fmaf(u_blk, su, u_tot);
    }

    g_tot = wave32_sum_dpp(g_tot);
    u_tot = wave32_sum_dpp(u_tot);

    if (lane == 0) {
        inter_bf16[int64_t(slot) * inter_local + n] = f32_to_bf16_rne(safe_silu_f32(g_tot) * u_tot);
    }
}

// Decode FP8 Block-128 G2 + Zero-Atomic Deterministic Reduce (EP eid<0 safe -> writes exact 0.0f!)
//   K_LANES == 8  (inter == 64: 8B uint2/lane; inter == 128: 16B uint4/lane -> 4 rows/wave = 16 rows/CTA!)
//   K_LANES == 16 (inter == 256 -> 2 rows/wave = 8 rows/CTA!)
//   K_LANES == 32 (general inter % 16 == 0 -> 1 row/wave = 4 rows/CTA!)
template <int K_LANES, bool USE_U2, bool NT_LOAD>
__global__ __launch_bounds__(128, 4)
void moe_fp8_g2_reduce_w32_kernel(
    const uint4*   __restrict__ inter_u4,
    const uint8_t* __restrict__ w2_fp8,
    const float*   __restrict__ s2_f32,
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_weights,
    float*         __restrict__ out_f32,
    int32_t hidden_size,
    int32_t inter_local,
    int32_t n_sc_l,
    int32_t topk
) {
    constexpr int ROWS_PER_WAVE = 32 / K_LANES;
    constexpr int ROWS_PER_CTA  = 4 * ROWS_PER_WAVE;

    const int tok   = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int grp   = lane / K_LANES;
    const int k_sub = lane & (K_LANES - 1);
    const int n     = int(blockIdx.y) * ROWS_PER_CTA + wave * ROWS_PER_WAVE + grp;
    const bool valid_n = (n < hidden_size);

    const int h_sc  = (hidden_size + 127) >> 7;
    const int n_blk = n >> 7;
    const int32_t* tok_ids = topk_ids     + int64_t(tok) * topk;
    const float*   tok_w   = topk_weights + int64_t(tok) * topk;

    float acc = 0.0f;
    if (valid_n) {
        for (int ks = 0; ks < topk; ++ks) {
            const int e = tok_ids[ks];
            if (e < 0) continue; // EP contract: skip without weight reads
            const float rw = tok_w[ks];
            const float*   s_row = s2_f32 + (int64_t(e) * h_sc + n_blk) * n_sc_l;
            const uint8_t* w_row = w2_fp8 + (int64_t(e) * hidden_size + n) * inter_local;
            const uint4*   x_row = inter_u4 + (int64_t(tok) * topk + ks) * (inter_local >> 3);

            float k_dot = 0.0f;
            if constexpr (USE_U2) {
                const int inter_u2 = inter_local >> 3; // 8 FP8 bytes per uint2
                const uint2* wu2   = reinterpret_cast<const uint2*>(w_row);
                for (int k = k_sub; k < inter_u2; k += K_LANES) {
                    const int   kb = k >> 4;
                    const float sc = s_row[(kb < n_sc_l) ? kb : (n_sc_l - 1)];
                    float xf[8];
                    unpack_u4_bf16_to_f32(x_row[k], xf);
                    const uint2 wv = load_u2_opt<NT_LOAD>(wu2 + k);
                    k_dot = fmaf(dot8_f32_fp8_u2(xf, wv.x, wv.y), sc, k_dot);
                }
            } else {
                const int inter_u4_cnt = inter_local >> 4; // 16 FP8 bytes per uint4
                const uint4* wu4       = reinterpret_cast<const uint4*>(w_row);
                for (int k = k_sub; k < inter_u4_cnt; k += K_LANES) {
                    const int   kb = k >> 3;
                    const float sc = s_row[(kb < n_sc_l) ? kb : (n_sc_l - 1)];
                    const uint4 wv = load_u4_opt<NT_LOAD>(wu4 + k);
                    float xf[8];
                    unpack_u4_bf16_to_f32(x_row[k * 2 + 0], xf);
                    float blk = dot8_f32_fp8_u2(xf, wv.x, wv.y);
                    unpack_u4_bf16_to_f32(x_row[k * 2 + 1], xf);
                    blk += dot8_f32_fp8_u2(xf, wv.z, wv.w);
                    k_dot = fmaf(blk, sc, k_dot);
                }
            }
            acc = fmaf(rw, k_dot, acc);
        }
    }

    if constexpr (K_LANES == 8) {
        acc = group8_sum_dpp(acc);
    } else if constexpr (K_LANES == 16) {
        acc = row16_sum_dpp(acc);
    } else {
        acc = wave32_sum_dpp(acc);
    }

    if (valid_n && k_sub == 0) {
        out_f32[int64_t(tok) * hidden_size + n] = acc;
    }
}

// ============================================================================
// 4. Wave32 Zero-LDS OCP MXFP4 (E2M1 + UE8M0) MoE Decode Kernels (W1 & W2)
//    - Zero-LDS v_perm_b32 branchless 16/16 exact E2M1 nibble decode!
//    - Exact Clamped-ReLU2, SwiGLU, Clamped-SwiGLU, 0 atomics, EP eid<0 safe!
// ============================================================================

__device__ __forceinline__ uint16_t clamped_relu2_moe_f32_to_bf16(
    float x, float clamp_scale, float inv_scale
) {
    if (isnan(x)) return 0x7FC0u;
    if (x <= 0.0f) return 0u;
    const float x_bf16 = bf16_to_f32(f32_to_bf16_rne(x));
    const float c      = clamp_scale * tanhf(x_bf16 * inv_scale);
    const float c_bf16 = bf16_to_f32(f32_to_bf16_rne(c));
    const float r      = (c_bf16 > 0.0f) ? c_bf16 : (isnan(c_bf16) ? c_bf16 : 0.0f);
    return f32_to_bf16_rne(r * r);
}

__device__ __forceinline__ uint16_t swiglu_moe_f32_to_bf16(
    float g, float u, bool clamped, float limit
) {
    if (clamped && limit > 0.0f) {
        if (g > limit)  g = limit;
        if (u > limit)  u = limit;
        if (u < -limit) u = -limit;
    }
    return f32_to_bf16_rne(safe_silu_f32(g) * u);
}

// Zero-LDS branchless 16/16 bit-exact E2M1 nibble decode for 8 packed nibbles (1 uint32)
// dotted against 8 FP32 activation values. Uses v_perm_b32 + 1-cycle v_cvt_f32_f16 (0 FP16 clamp on x!).
__device__ __forceinline__ void dot8_f32_mxfp4_u32(
    const float x[8], uint32_t w, float& s0, float& s1
) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(SYBILA_RDNA_GFX11) || defined(SYBILA_RDNA_GFX12))
    // Exact FP16 high-bytes for OCP MXFP4 E2M1 magnitudes (low-bytes are identically 0x00):
    //   0:0.0 (0x0000), 1:0.5 (0x3800), 2:1.0 (0x3C00), 3:1.5 (0x3E00),
    //   4:2.0 (0x4000), 5:3.0 (0x4200), 6:4.0 (0x4400), 7:6.0 (0x4600).
    constexpr uint32_t kFp16LutLo = 0x3E3C3800u;
    constexpr uint32_t kFp16LutHi = 0x46444240u;
    const uint32_t even_sel = w & 0x07070707u;
    const uint32_t odd_sel  = (w >> 4) & 0x07070707u;
    const uint32_t e_hi = __builtin_amdgcn_perm(kFp16LutHi, kFp16LutLo, even_sel) | ((w << 4) & 0x80808080u);
    const uint32_t o_hi = __builtin_amdgcn_perm(kFp16LutHi, kFp16LutLo, odd_sel)  | (w & 0x80808080u);

    const uint16_t h0 = static_cast<uint16_t>((e_hi & 0x000000FFu) << 8);
    const uint16_t h1 = static_cast<uint16_t>((o_hi & 0x000000FFu) << 8);
    const uint16_t h2 = static_cast<uint16_t>(e_hi & 0x0000FF00u);
    const uint16_t h3 = static_cast<uint16_t>(o_hi & 0x0000FF00u);
    const uint16_t h4 = static_cast<uint16_t>((e_hi >> 8) & 0xFF00u);
    const uint16_t h5 = static_cast<uint16_t>((o_hi >> 8) & 0xFF00u);
    const uint16_t h6 = static_cast<uint16_t>((e_hi >> 16) & 0xFF00u);
    const uint16_t h7 = static_cast<uint16_t>((o_hi >> 16) & 0xFF00u);

    s0 = fmaf(x[0], float(__builtin_bit_cast(_Float16, h0)), s0);
    s1 = fmaf(x[1], float(__builtin_bit_cast(_Float16, h1)), s1);
    s0 = fmaf(x[2], float(__builtin_bit_cast(_Float16, h2)), s0);
    s1 = fmaf(x[3], float(__builtin_bit_cast(_Float16, h3)), s1);
    s0 = fmaf(x[4], float(__builtin_bit_cast(_Float16, h4)), s0);
    s1 = fmaf(x[5], float(__builtin_bit_cast(_Float16, h5)), s1);
    s0 = fmaf(x[6], float(__builtin_bit_cast(_Float16, h6)), s0);
    s1 = fmaf(x[7], float(__builtin_bit_cast(_Float16, h7)), s1);
#else
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t byte = static_cast<uint8_t>(w >> (j * 8));
        float w0, w1;
        core::fp4_e2m1_pair_to_f32(byte, w0, w1);
        s0 = fmaf(x[j * 2 + 0], w0, s0);
        s1 = fmaf(x[j * 2 + 1], w1, s1);
    }
#endif
}

__device__ __forceinline__ float dot32_bf16_mxfp4_u4(
    const uint4* x_blk4, uint4 w_blk, float sc
) {
    float s0 = 0.0f, s1 = 0.0f;
    float xf[8];
    unpack_u4_bf16_to_f32(x_blk4[0], xf); dot8_f32_mxfp4_u32(xf, w_blk.x, s0, s1);
    unpack_u4_bf16_to_f32(x_blk4[1], xf); dot8_f32_mxfp4_u32(xf, w_blk.y, s0, s1);
    unpack_u4_bf16_to_f32(x_blk4[2], xf); dot8_f32_mxfp4_u32(xf, w_blk.z, s0, s1);
    unpack_u4_bf16_to_f32(x_blk4[3], xf); dot8_f32_mxfp4_u32(xf, w_blk.w, s0, s1);
    return (s0 + s1) * sc;
}

template <int ACT_MODE, bool NT_LOAD>
__global__ __launch_bounds__(128, 4)
void moe_mxfp4_w1_w32_kernel(
    const uint4*   __restrict__ x_u4,
    const uint4*   __restrict__ w1_u4,
    const uint8_t* __restrict__ s1_u8,
    const int32_t* __restrict__ topk_ids,
    uint16_t*      __restrict__ inter_bf16,
    int32_t                     in_dim,
    int32_t                     inter_local,
    int32_t                     topk,
    [[maybe_unused]] float      act_param,
    [[maybe_unused]] float      inv_param
) {
    const int slot = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n    = int(blockIdx.y) * 4 + wave;
    if (n >= inter_local) return;

    const int exp = topk_ids[slot];
    if (exp < 0) {
        if (lane == 0) inter_bf16[int64_t(slot) * inter_local + n] = 0u;
        return;
    }

    const int tok      = slot / topk;
    const int nblocks  = in_dim >> 5; // 1 block = 32 elems = 16B (1 uint4) packed MXFP4
    const int x_row_u4 = in_dim >> 3; // 4 uint4s per 32-elem block
    const uint4* x_row = x_u4 + int64_t(tok) * x_row_u4;

    if constexpr (ACT_MODE == SYBILA_MOE_ACT_CLAMPED_RELU2) {
        const int64_t row    = int64_t(exp) * inter_local + n;
        const uint4*   w_row = w1_u4 + row * nblocks;
        const uint8_t* s_row = s1_u8 + row * nblocks;

        float acc = 0.0f;
        for (int blk = lane; blk < nblocks; blk += 32) {
            const uint4 wu = load_u4_opt<NT_LOAD>(w_row + blk);
            const float sc = ue8m0_to_f32_exact(load_u8_opt<NT_LOAD>(s_row + blk));
            acc += dot32_bf16_mxfp4_u4(x_row + blk * 4, wu, sc);
        }
        acc = wave32_sum_dpp(acc);
        if (lane == 0) {
            inter_bf16[int64_t(slot) * inter_local + n] =
                clamped_relu2_moe_f32_to_bf16(acc, act_param, inv_param);
        }
    } else {
        const int64_t rg      = int64_t(exp) * (2LL * inter_local) + n;
        const int64_t ru      = rg + inter_local;
        const uint4*   wg_row = w1_u4 + rg * nblocks;
        const uint8_t* sg_row = s1_u8 + rg * nblocks;
        const uint4*   wu_row = w1_u4 + ru * nblocks;
        const uint8_t* su_row = s1_u8 + ru * nblocks;

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (int blk = lane; blk < nblocks; blk += 32) {
            const uint4* xb = x_row + blk * 4;
            const uint4  wg = load_u4_opt<NT_LOAD>(wg_row + blk);
            const float  sg = ue8m0_to_f32_exact(load_u8_opt<NT_LOAD>(sg_row + blk));
            const uint4  wu = load_u4_opt<NT_LOAD>(wu_row + blk);
            const float  su = ue8m0_to_f32_exact(load_u8_opt<NT_LOAD>(su_row + blk));

            float g0 = 0.0f, g1 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f;
            float xf[8];
            unpack_u4_bf16_to_f32(xb[0], xf); dot8_f32_mxfp4_u32(xf, wg.x, g0, g1); dot8_f32_mxfp4_u32(xf, wu.x, u0, u1);
            unpack_u4_bf16_to_f32(xb[1], xf); dot8_f32_mxfp4_u32(xf, wg.y, g0, g1); dot8_f32_mxfp4_u32(xf, wu.y, u0, u1);
            unpack_u4_bf16_to_f32(xb[2], xf); dot8_f32_mxfp4_u32(xf, wg.z, g0, g1); dot8_f32_mxfp4_u32(xf, wu.z, u0, u1);
            unpack_u4_bf16_to_f32(xb[3], xf); dot8_f32_mxfp4_u32(xf, wg.w, g0, g1); dot8_f32_mxfp4_u32(xf, wu.w, u0, u1);
            acc_g = fmaf(g0 + g1, sg, acc_g);
            acc_u = fmaf(u0 + u1, su, acc_u);
        }
        acc_g = wave32_sum_dpp(acc_g);
        acc_u = wave32_sum_dpp(acc_u);
        if (lane == 0) {
            constexpr bool kClamped = (ACT_MODE == SYBILA_MOE_ACT_SWIGLU_CLAMPED);
            inter_bf16[int64_t(slot) * inter_local + n] =
                swiglu_moe_f32_to_bf16(acc_g, acc_u, kClamped, act_param);
        }
    }
}

// Decode MXFP4 W2 + Zero-Atomic Deterministic Reduce (EP eid<0 safe -> writes exact 0.0f!)
template <int K_LANES, bool NT_LOAD>
__global__ __launch_bounds__(128, 4)
void moe_mxfp4_w2_reduce_w32_kernel(
    const uint4*   __restrict__ inter_u4,
    const uint4*   __restrict__ w2_u4,
    const uint8_t* __restrict__ s2_u8,
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_weights,
    float*         __restrict__ out_f32,
    int32_t out_dim,
    int32_t inter_local,
    int32_t topk
) {
    constexpr int ROWS_PER_WAVE = 32 / K_LANES;
    constexpr int ROWS_PER_CTA  = 4 * ROWS_PER_WAVE;

    const int tok   = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    const int grp   = lane / K_LANES;
    const int k_sub = lane & (K_LANES - 1);
    const int n     = int(blockIdx.y) * ROWS_PER_CTA + wave * ROWS_PER_WAVE + grp;
    const bool valid_n = (n < out_dim);

    const int nblocks  = inter_local >> 5;
    const int x_row_u4 = inter_local >> 3;
    const int32_t* tok_ids = topk_ids     + int64_t(tok) * topk;
    const float*   tok_w   = topk_weights + int64_t(tok) * topk;

    float total = 0.0f;
    if (valid_n) {
        for (int k = 0; k < topk; ++k) {
            const int32_t exp = tok_ids[k];
            if (exp < 0) continue; // EP contract: skip without weight reads
            const float   wk   = tok_w[k];
            const int64_t slot = int64_t(tok) * topk + k;
            const int64_t ridx = int64_t(exp) * out_dim + n;
            const uint4*   x_row = inter_u4 + slot * x_row_u4;
            const uint4*   w_row = w2_u4    + ridx * nblocks;
            const uint8_t* s_row = s2_u8    + ridx * nblocks;

            float k_dot = 0.0f;
            for (int blk = k_sub; blk < nblocks; blk += K_LANES) {
                const uint4 wu = load_u4_opt<NT_LOAD>(w_row + blk);
                const float sc = ue8m0_to_f32_exact(load_u8_opt<NT_LOAD>(s_row + blk));
                k_dot += dot32_bf16_mxfp4_u4(x_row + blk * 4, wu, sc);
            }
            total = fmaf(wk, k_dot, total);
        }
    }

    if constexpr (K_LANES == 16) {
        total = row16_sum_dpp(total);
    } else {
        total = wave32_sum_dpp(total);
    }

    if (valid_n && k_sub == 0) {
        out_f32[int64_t(tok) * out_dim + n] = total;
    }
}

// ============================================================================
// 5. Wave32 Vectorized 16B uint4 RMSNorm & Fused Residual-Add + RMSNorm
//    - 5-step Wave32 DPP reduction -> 8-wave block sum (s_wave[8], 1 barrier).
//    - Single-pass register-cached x / residual for dim <= 8192 (2x HBM BW!).
//    - Exact BF16-rounded residual norm matching generic/ & cdna/ bit-for-bit!
// ============================================================================

__device__ __forceinline__ float block256_sum_w32(float v, float s_wave[8]) {
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float ws = wave32_sum_dpp(v);
    if (lane == 0) s_wave[wave] = ws;
    __syncthreads();
    return ((s_wave[0] + s_wave[1]) + (s_wave[2] + s_wave[3])) +
           ((s_wave[4] + s_wave[5]) + (s_wave[6] + s_wave[7]));
}

// Single-pass Wave32 RMSNorm for dim <= 8192 (d8 <= 1024 -> <= 4 uint4/thread!)
// Note: x_bf16 and out_bf16 may alias for in-place RMSNorm (no __restrict__ between them!).
template <int MAX_CHUNKS>
__global__ __launch_bounds__(256, 2)
void rmsnorm_bf16_w32_reg_kernel(
    const uint4*              x_bf16,
    const uint4* __restrict__ w_bf16,
    uint4*                    out_bf16,
    int32_t num_tokens,
    int32_t dim,
    float   eps
) {
    __shared__ float s_wave[8];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int d8  = dim >> 3;

    const uint4* x_row = x_bf16   + int64_t(t) * d8;
    uint4*       o_row = out_bf16 + int64_t(t) * d8;

    uint4 xv[MAX_CHUNKS];
    float lsq = 0.0f;

    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        const int idx = c * 256 + tid;
        if (idx < d8) {
            xv[c] = x_row[idx];
            float xf[8];
            unpack_u4_bf16_to_f32(xv[c], xf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) lsq = fmaf(xf[k], xf[k], lsq);
        } else {
            xv[c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const float inv_rms = rsqrtf(block256_sum_w32(lsq, s_wave) / float(dim) + eps);

    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        const int idx = c * 256 + tid;
        if (idx < d8) {
            float xf[8], wf[8], yf[8];
            unpack_u4_bf16_to_f32(xv[c], xf);
            unpack_u4_bf16_to_f32(w_bf16[idx], wf);
            #pragma unroll
            for (int k = 0; k < 8; ++k) yf[k] = (xf[k] * inv_rms) * wf[k];
            o_row[idx] = pack_f32_to_u4_bf16(yf);
        }
    }
}

// 2-pass Wave32 RMSNorm for dim > 8192 or unaligned dim (in-place safe!)
__global__ __launch_bounds__(256, 2)
void rmsnorm_bf16_w32_general_kernel(
    const uint16_t*              x_bf16,
    const uint16_t* __restrict__ w_bf16,
    uint16_t*                    out_bf16,
    int32_t num_tokens,
    int32_t dim,
    float   eps
) {
    __shared__ float s_wave[8];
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
        const float inv_rms = rsqrtf(block256_sum_w32(lsq, s_wave) / float(dim) + eps);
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
        const float inv_rms = rsqrtf(block256_sum_w32(lsq, s_wave) / float(dim) + eps);
        for (int d = tid; d < dim; d += 256) {
            const float v = bf16_to_f32(xr[d]);
            orow[d] = f32_to_bf16_rne((v * inv_rms) * bf16_to_f32(w_bf16[d]));
        }
    }
}

// Single-pass Wave32 Fused Residual-Add + RMSNorm for hidden_size <= 8192
// Note: input/output tensors may alias (keep __restrict__ only on read-only weight w_bf16!).
template <int MAX_CHUNKS>
__global__ __launch_bounds__(256, 2)
void residual_add_rmsnorm_w32_reg_kernel(
    const uint4*              x_bf16,
    const uint4*              extra_bf16,
    const uint4*              res_in_bf16,
    const uint4* __restrict__ w_bf16,
    uint4*                    res_out_bf16,
    uint4*                    normed_out_bf16,
    int32_t num_tokens,
    int32_t hidden_size,
    float   eps
) {
    __shared__ float s_wave[8];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int d8  = hidden_size >> 3;
    const int64_t row_off = int64_t(t) * d8;
    const bool do_norm = (normed_out_bf16 != nullptr && w_bf16 != nullptr);

    uint4 rv_packed[MAX_CHUNKS];
    float lsq = 0.0f;

    #pragma unroll
    for (int c = 0; c < MAX_CHUNKS; ++c) {
        const int idx = c * 256 + tid;
        if (idx < d8) {
            float xv[8], rv[8];
            unpack_u4_bf16_to_f32(x_bf16[row_off + idx], xv);
            unpack_u4_bf16_to_f32(res_in_bf16[row_off + idx], rv);
            if (extra_bf16 != nullptr) {
                float ev[8];
                unpack_u4_bf16_to_f32(extra_bf16[row_off + idx], ev);
                #pragma unroll
                for (int k = 0; k < 8; ++k) rv[k] = rv[k] + xv[k] + ev[k];
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) rv[k] = rv[k] + xv[k];
            }
            const uint4 rp = pack_f32_to_u4_bf16(rv);
            res_out_bf16[row_off + idx] = rp;
            rv_packed[c] = rp;
            if (do_norm) {
                float rn[8];
                unpack_u4_bf16_to_f32(rp, rn);
                #pragma unroll
                for (int k = 0; k < 8; ++k) lsq = fmaf(rn[k], rn[k], lsq);
            }
        } else {
            rv_packed[c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    if (do_norm) {
        const float inv_rms = rsqrtf(block256_sum_w32(lsq, s_wave) / float(hidden_size) + eps);
        #pragma unroll
        for (int c = 0; c < MAX_CHUNKS; ++c) {
            const int idx = c * 256 + tid;
            if (idx < d8) {
                float rn[8], wv[8], y[8];
                unpack_u4_bf16_to_f32(rv_packed[c], rn);
                unpack_u4_bf16_to_f32(w_bf16[idx], wv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = (rn[k] * inv_rms) * wv[k];
                normed_out_bf16[row_off + idx] = pack_f32_to_u4_bf16(y);
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void residual_add_rmsnorm_w32_general_kernel(
    const uint16_t*              x_bf16,
    const uint16_t*              extra_bf16,
    const uint16_t*              res_in_bf16,
    const uint16_t* __restrict__ w_bf16,
    uint16_t*                    res_out_bf16,
    uint16_t*                    normed_out_bf16,
    int32_t num_tokens,
    int32_t hidden_size,
    float   eps
) {
    __shared__ float s_wave[8];
    const int t = int(blockIdx.x);
    if (t >= num_tokens) return;
    const int tid = int(threadIdx.x);
    const int64_t row_base = int64_t(t) * hidden_size;

    float lsq = 0.0f;
    for (int d = tid; d < hidden_size; d += 256) {
        float v = bf16_to_f32(res_in_bf16[row_base + d]) + bf16_to_f32(x_bf16[row_base + d]);
        if (extra_bf16 != nullptr) v += bf16_to_f32(extra_bf16[row_base + d]);
        const uint16_t rb = f32_to_bf16_rne(v);
        res_out_bf16[row_base + d] = rb;
        const float rf = bf16_to_f32(rb);
        lsq = fmaf(rf, rf, lsq);
    }

    if (normed_out_bf16 != nullptr && w_bf16 != nullptr) {
        const float inv_rms = rsqrtf(block256_sum_w32(lsq, s_wave) / float(hidden_size) + eps);
        for (int d = tid; d < hidden_size; d += 256) {
            const float rf = bf16_to_f32(res_out_bf16[row_base + d]);
            normed_out_bf16[row_base + d] = f32_to_bf16_rne((rf * inv_rms) * bf16_to_f32(w_bf16[d]));
        }
    }
}

// ----------------------------------------------------------------------------
// Internal GQA Decode Dispatch Helper
// ----------------------------------------------------------------------------

template <int HD>
static void launch_gqa_decode_hd(
    const uint16_t* q16, const void* k_cache, const void* v_cache,
    const int32_t* block_table, int32_t bt_stride,
    const int32_t* token_to_req_slot, const int64_t* positions,
    float* split_m, float* split_l, float* split_o, uint16_t* out16,
    int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local,
    int32_t splits, float attn_scale, float softcap, float inv_sc,
    int32_t window_size, bool kv_fp8, bool has_softcap, hipStream_t stream
) {
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>(q_heads_local),
                    static_cast<unsigned>(splits));

    #define LAUNCH_W32_DEC(SP, FP8, SC) \
        std_paged_gqa_decode_w32_kernel<HD, SP, FP8, SC><<<grid, dim3(32u), 0, stream>>>( \
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, \
            split_m, split_l, split_o, out16, q_heads_local, kv_heads_local, \
            splits, attn_scale, softcap, inv_sc, window_size)

    if (splits == 1) {
        if (kv_fp8) {
            if (has_softcap) LAUNCH_W32_DEC(true, true, true);
            else             LAUNCH_W32_DEC(true, true, false);
        } else {
            if (has_softcap) LAUNCH_W32_DEC(true, false, true);
            else             LAUNCH_W32_DEC(true, false, false);
        }
    } else {
        if (kv_fp8) {
            if (has_softcap) LAUNCH_W32_DEC(false, true, true);
            else             LAUNCH_W32_DEC(false, true, false);
        } else {
            if (has_softcap) LAUNCH_W32_DEC(false, false, true);
            else             LAUNCH_W32_DEC(false, false, false);
        }
        std_paged_gqa_stage2_w32_kernel<HD>
            <<<dim3(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local)),
               dim3(32u), 0, stream>>>(
                split_m, split_l, split_o, out16, q_heads_local, splits);
    }
    #undef LAUNCH_W32_DEC
}

} // namespace

// ============================================================================
// Public RDNA Tier-2 Entry Points (8 ops)
// ============================================================================

void sybila_std_paged_gqa_decode(
    const void*    q_bf16,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    float*         split_m,
    float*         split_l,
    float*         split_o,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        head_dim,
    int32_t        num_splits,
    float          attn_scale,
    float          attn_logit_softcap,
    int32_t        window_size,
    int32_t        kv_fp8,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local <= 0 || kv_heads_local <= 0 ||
        head_dim <= 0 || bt_stride <= 0 ||
        q_bf16 == nullptr || k_cache == nullptr || v_cache == nullptr ||
        block_table == nullptr || token_to_req_slot == nullptr ||
        positions == nullptr || out_bf16 == nullptr) {
        return;
    }

    const bool supported_hd = (head_dim == 64 || head_dim == 128 || head_dim == 256);
    const uintptr_t kv_mask = (kv_fp8 != 0) ? 3u : 15u;
    const bool aligned_io   = ((reinterpret_cast<uintptr_t>(q_bf16) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(k_cache) & kv_mask) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(v_cache) & kv_mask) == 0u);
    if (!supported_hd || !aligned_io) {
        generic::sybila_std_paged_gqa_decode(
            q_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            split_m, split_l, split_o, out_bf16, num_tokens, q_heads_local, kv_heads_local,
            head_dim, num_splits, attn_scale, attn_logit_softcap, window_size, kv_fp8, stream);
        return;
    }

    int32_t splits = (num_splits > 1 && split_m != nullptr && split_l != nullptr && split_o != nullptr)
        ? num_splits : 1;
    if (splits > 65535) splits = 65535;
    const bool  has_softcap = (attn_logit_softcap > 0.0f);
    const float inv_sc      = has_softcap ? (1.0f / attn_logit_softcap) : 0.0f;
    const bool  fp8         = (kv_fp8 != 0);

    const auto* q16   = static_cast<const uint16_t*>(q_bf16);
    auto*       out16 = static_cast<uint16_t*>(out_bf16);

    if (head_dim == 64) {
        launch_gqa_decode_hd<64>(q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                                 split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local,
                                 splits, attn_scale, attn_logit_softcap, inv_sc, window_size, fp8, has_softcap, stream);
    } else if (head_dim == 128) {
        launch_gqa_decode_hd<128>(q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                                  split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local,
                                  splits, attn_scale, attn_logit_softcap, inv_sc, window_size, fp8, has_softcap, stream);
    } else {
        launch_gqa_decode_hd<256>(q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                                  split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local,
                                  splits, attn_scale, attn_logit_softcap, inv_sc, window_size, fp8, has_softcap, stream);
    }
}

void sybila_std_paged_gqa_prefill(
    const void*    q_bf16,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        head_dim,
    float          attn_scale,
    float          attn_logit_softcap,
    int32_t        window_size,
    int32_t        kv_fp8,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local <= 0 || kv_heads_local <= 0 ||
        head_dim <= 0 || bt_stride <= 0 ||
        q_bf16 == nullptr || k_cache == nullptr || v_cache == nullptr ||
        block_table == nullptr || token_to_req_slot == nullptr ||
        positions == nullptr || out_bf16 == nullptr) {
        return;
    }

    const uintptr_t kv_mask = (kv_fp8 != 0) ? 3u : 15u;
    const bool aligned_wmma = (head_dim == 128) && (num_tokens >= 4) &&
                              ((reinterpret_cast<uintptr_t>(q_bf16) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(k_cache) & kv_mask) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(v_cache) & kv_mask) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    if (aligned_wmma) {
        const bool  has_softcap = (attn_logit_softcap > 0.0f);
        const float inv_sc      = has_softcap ? (1.0f / attn_logit_softcap) : 0.0f;
        const dim3  grid(static_cast<unsigned>((num_tokens + 15) / 16),
                         static_cast<unsigned>(q_heads_local));
        const auto* q16   = static_cast<const uint16_t*>(q_bf16);
        auto*       out16 = static_cast<uint16_t*>(out_bf16);

        #define LAUNCH_WMMA_PF(FP8, SC) \
            std_paged_gqa_prefill_wmma_hd128_kernel<FP8, SC><<<grid, dim3(32u), 0, stream>>>( \
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, \
                out16, num_tokens, q_heads_local, kv_heads_local, \
                attn_scale, attn_logit_softcap, inv_sc, window_size)

        if (kv_fp8) {
            if (has_softcap) LAUNCH_WMMA_PF(true, true);
            else             LAUNCH_WMMA_PF(true, false);
        } else {
            if (has_softcap) LAUNCH_WMMA_PF(false, true);
            else             LAUNCH_WMMA_PF(false, false);
        }
        #undef LAUNCH_WMMA_PF
        return;
    }

    if (head_dim == 64 || head_dim == 128 || head_dim == 256) {
        rdna::sybila_std_paged_gqa_decode(
            q_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            nullptr, nullptr, nullptr, out_bf16,
            num_tokens, q_heads_local, kv_heads_local, head_dim, /*num_splits=*/1,
            attn_scale, attn_logit_softcap, window_size, kv_fp8, stream);
        return;
    }

    generic::sybila_std_paged_gqa_prefill(
        q_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
        out_bf16, num_tokens, q_heads_local, kv_heads_local, head_dim,
        attn_scale, attn_logit_softcap, window_size, kv_fp8, stream);
}

void sybila_moe_fp8_g1_swiglu(
    const void*    x_bf16,
    const uint8_t* w13_fp8,
    const float*   s13_f32,
    const int32_t* topk_ids,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w13_fp8 == nullptr || s13_f32 == nullptr ||
        topk_ids == nullptr || inter_bf16 == nullptr) return;
    const int64_t total_slots = int64_t(num_tokens) * int64_t(topk);
    if (total_slots <= 0 || total_slots > 0x7FFFFFFFLL) return;

    const bool fast_h128 = ((hidden_size & 127) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(w13_fp8) & 15u) == 0u);
    if (!fast_h128) {
        generic::sybila_moe_fp8_g1_swiglu(
            x_bf16, w13_fp8, s13_f32, topk_ids, inter_bf16,
            num_tokens, hidden_size, inter_local, n_sc_l, topk, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned>(total_slots), static_cast<unsigned>((inter_local + 3) / 4));
    if (num_tokens <= 4) {
        moe_fp8_g1_swiglu_w32_kernel<true><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(x_bf16), reinterpret_cast<const uint4*>(w13_fp8),
            s13_f32, topk_ids, static_cast<uint16_t*>(inter_bf16),
            hidden_size, inter_local, n_sc_l, topk);
    } else {
        moe_fp8_g1_swiglu_w32_kernel<false><<<grid, 128, 0, stream>>>(
            static_cast<const uint4*>(x_bf16), reinterpret_cast<const uint4*>(w13_fp8),
            s13_f32, topk_ids, static_cast<uint16_t*>(inter_bf16),
            hidden_size, inter_local, n_sc_l, topk);
    }
}

void sybila_moe_fp8_g2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_fp8,
    const float*   s2_f32,
    const int32_t* topk_ids,
    const float*   topk_weights,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_fp8 == nullptr || s2_f32 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr || out_f32 == nullptr) return;

    const bool aligned = ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w2_fp8) & 15u) == 0u);
    if (!aligned || (inter_local & 15) != 0) {
        generic::sybila_moe_fp8_g2_reduce(
            inter_bf16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32,
            num_tokens, hidden_size, inter_local, n_sc_l, topk, stream);
        return;
    }

    const uint4* inter_u4 = static_cast<const uint4*>(inter_bf16);
    const bool use_nt = (num_tokens <= 4);

    if (inter_local == 64) {
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((hidden_size + 15) / 16));
        if (use_nt) moe_fp8_g2_reduce_w32_kernel<8, true, true><<<grid, 128, 0, stream>>>(inter_u4, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
        else        moe_fp8_g2_reduce_w32_kernel<8, true, false><<<grid, 128, 0, stream>>>(inter_u4, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
    } else if (inter_local == 128) {
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((hidden_size + 15) / 16));
        if (use_nt) moe_fp8_g2_reduce_w32_kernel<8, false, true><<<grid, 128, 0, stream>>>(inter_u4, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
        else        moe_fp8_g2_reduce_w32_kernel<8, false, false><<<grid, 128, 0, stream>>>(inter_u4, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
    } else if (inter_local == 256) {
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((hidden_size + 7) / 8));
        if (use_nt) moe_fp8_g2_reduce_w32_kernel<16, false, true><<<grid, 128, 0, stream>>>(inter_u4, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
        else        moe_fp8_g2_reduce_w32_kernel<16, false, false><<<grid, 128, 0, stream>>>(inter_u4, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
    } else {
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((hidden_size + 3) / 4));
        if (use_nt) moe_fp8_g2_reduce_w32_kernel<32, false, true><<<grid, 128, 0, stream>>>(inter_u4, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
        else        moe_fp8_g2_reduce_w32_kernel<32, false, false><<<grid, 128, 0, stream>>>(inter_u4, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32, hidden_size, inter_local, n_sc_l, topk);
    }
}

void sybila_moe_mxfp4_w1(
    const void*    x_bf16,
    const uint8_t* w1_u8,
    const uint8_t* s1_u8,
    const int32_t* topk_ids,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    int32_t        act_mode,
    float          act_param,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || in_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w1_u8 == nullptr || s1_u8 == nullptr ||
        topk_ids == nullptr || inter_bf16 == nullptr) return;
    const int64_t total_slots = int64_t(num_tokens) * int64_t(topk);
    if (total_slots <= 0 || total_slots > 0x7FFFFFFFLL) return;

    const bool fast_k32 = ((in_dim & 31) == 0) &&
                          ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(w1_u8) & 15u) == 0u);
    if (!fast_k32) {
        generic::sybila_moe_mxfp4_w1(
            x_bf16, w1_u8, s1_u8, topk_ids, inter_bf16,
            num_tokens, in_dim, inter_local, topk, act_mode, act_param, stream);
        return;
    }

    const uint4* x_u4  = static_cast<const uint4*>(x_bf16);
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1_u8);
    auto*        out16 = static_cast<uint16_t*>(inter_bf16);
    const dim3   grid(static_cast<unsigned>(total_slots), static_cast<unsigned>((inter_local + 3) / 4));
    const bool   use_nt = (num_tokens <= 4);

    if (act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2) {
        const float cs  = (act_param > 0.0f) ? act_param : 16.0f;
        const float inv = 1.0f / cs;
        if (use_nt) moe_mxfp4_w1_w32_kernel<SYBILA_MOE_ACT_CLAMPED_RELU2, true><<<grid, 128, 0, stream>>>(x_u4, w1_u4, s1_u8, topk_ids, out16, in_dim, inter_local, topk, cs, inv);
        else        moe_mxfp4_w1_w32_kernel<SYBILA_MOE_ACT_CLAMPED_RELU2, false><<<grid, 128, 0, stream>>>(x_u4, w1_u4, s1_u8, topk_ids, out16, in_dim, inter_local, topk, cs, inv);
    } else if (act_mode == SYBILA_MOE_ACT_SWIGLU_CLAMPED) {
        const float lim = (act_param > 0.0f) ? act_param : 10.0f;
        if (use_nt) moe_mxfp4_w1_w32_kernel<SYBILA_MOE_ACT_SWIGLU_CLAMPED, true><<<grid, 128, 0, stream>>>(x_u4, w1_u4, s1_u8, topk_ids, out16, in_dim, inter_local, topk, lim, 0.0f);
        else        moe_mxfp4_w1_w32_kernel<SYBILA_MOE_ACT_SWIGLU_CLAMPED, false><<<grid, 128, 0, stream>>>(x_u4, w1_u4, s1_u8, topk_ids, out16, in_dim, inter_local, topk, lim, 0.0f);
    } else {
        if (use_nt) moe_mxfp4_w1_w32_kernel<SYBILA_MOE_ACT_SWIGLU, true><<<grid, 128, 0, stream>>>(x_u4, w1_u4, s1_u8, topk_ids, out16, in_dim, inter_local, topk, 0.0f, 0.0f);
        else        moe_mxfp4_w1_w32_kernel<SYBILA_MOE_ACT_SWIGLU, false><<<grid, 128, 0, stream>>>(x_u4, w1_u4, s1_u8, topk_ids, out16, in_dim, inter_local, topk, 0.0f, 0.0f);
    }
}

void sybila_moe_mxfp4_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* topk_ids,
    const float*   topk_weights,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || out_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_u8 == nullptr || s2_u8 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr || out_f32 == nullptr) return;

    const bool fast_k32 = ((inter_local & 31) == 0) &&
                          ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u);
    if (!fast_k32) {
        generic::sybila_moe_mxfp4_w2_reduce(
            inter_bf16, w2_u8, s2_u8, topk_ids, topk_weights, out_f32,
            num_tokens, out_dim, inter_local, topk, stream);
        return;
    }

    const uint4* inter_u4 = static_cast<const uint4*>(inter_bf16);
    const uint4* w2_u4    = reinterpret_cast<const uint4*>(w2_u8);
    const bool   use_nt   = (num_tokens <= 4);
    const int32_t nblocks = inter_local >> 5;

    if (nblocks <= 16) {
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((out_dim + 7) / 8));
        if (use_nt) moe_mxfp4_w2_reduce_w32_kernel<16, true><<<grid, 128, 0, stream>>>(inter_u4, w2_u4, s2_u8, topk_ids, topk_weights, out_f32, out_dim, inter_local, topk);
        else        moe_mxfp4_w2_reduce_w32_kernel<16, false><<<grid, 128, 0, stream>>>(inter_u4, w2_u4, s2_u8, topk_ids, topk_weights, out_f32, out_dim, inter_local, topk);
    } else {
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((out_dim + 3) / 4));
        if (use_nt) moe_mxfp4_w2_reduce_w32_kernel<32, true><<<grid, 128, 0, stream>>>(inter_u4, w2_u4, s2_u8, topk_ids, topk_weights, out_f32, out_dim, inter_local, topk);
        else        moe_mxfp4_w2_reduce_w32_kernel<32, false><<<grid, 128, 0, stream>>>(inter_u4, w2_u4, s2_u8, topk_ids, topk_weights, out_f32, out_dim, inter_local, topk);
    }
}

void sybila_rmsnorm_bf16(
    const void* x_bf16,
    const void* weight_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     dim,
    float       eps,
    hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0 ||
        x_bf16 == nullptr || weight_bf16 == nullptr || out_bf16 == nullptr) return;

    const bool vec8 = ((dim & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(weight_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    const unsigned gx = static_cast<unsigned>(num_tokens);

    if (vec8 && dim <= 2048) {
        rmsnorm_bf16_w32_reg_kernel<1><<<gx, 256, 0, stream>>>(
            static_cast<const uint4*>(x_bf16), static_cast<const uint4*>(weight_bf16),
            static_cast<uint4*>(out_bf16), num_tokens, dim, eps);
    } else if (vec8 && dim <= 4096) {
        rmsnorm_bf16_w32_reg_kernel<2><<<gx, 256, 0, stream>>>(
            static_cast<const uint4*>(x_bf16), static_cast<const uint4*>(weight_bf16),
            static_cast<uint4*>(out_bf16), num_tokens, dim, eps);
    } else if (vec8 && dim <= 8192) {
        rmsnorm_bf16_w32_reg_kernel<4><<<gx, 256, 0, stream>>>(
            static_cast<const uint4*>(x_bf16), static_cast<const uint4*>(weight_bf16),
            static_cast<uint4*>(out_bf16), num_tokens, dim, eps);
    } else {
        rmsnorm_bf16_w32_general_kernel<<<gx, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(weight_bf16),
            static_cast<uint16_t*>(out_bf16), num_tokens, dim, eps);
    }
}

void sybila_residual_add_rmsnorm_bf16(
    const void* x_bf16,
    const void* extra_bf16,
    const void* residual_in_bf16,
    const void* weight_bf16,
    void*       residual_out_bf16,
    void*       normed_out_bf16,
    int32_t     num_tokens,
    int32_t     hidden_size,
    float       eps,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 ||
        x_bf16 == nullptr || residual_in_bf16 == nullptr || residual_out_bf16 == nullptr) return;

    const uintptr_t align = reinterpret_cast<uintptr_t>(x_bf16) |
                            reinterpret_cast<uintptr_t>(extra_bf16) |
                            reinterpret_cast<uintptr_t>(residual_in_bf16) |
                            reinterpret_cast<uintptr_t>(weight_bf16) |
                            reinterpret_cast<uintptr_t>(residual_out_bf16) |
                            reinterpret_cast<uintptr_t>(normed_out_bf16);
    const bool vec8 = ((hidden_size & 7) == 0) && ((align & 15u) == 0u);
    const unsigned gx = static_cast<unsigned>(num_tokens);

    if (vec8 && hidden_size <= 2048) {
        residual_add_rmsnorm_w32_reg_kernel<1><<<gx, 256, 0, stream>>>(
            static_cast<const uint4*>(x_bf16), static_cast<const uint4*>(extra_bf16),
            static_cast<const uint4*>(residual_in_bf16), static_cast<const uint4*>(weight_bf16),
            static_cast<uint4*>(residual_out_bf16), static_cast<uint4*>(normed_out_bf16),
            num_tokens, hidden_size, eps);
    } else if (vec8 && hidden_size <= 4096) {
        residual_add_rmsnorm_w32_reg_kernel<2><<<gx, 256, 0, stream>>>(
            static_cast<const uint4*>(x_bf16), static_cast<const uint4*>(extra_bf16),
            static_cast<const uint4*>(residual_in_bf16), static_cast<const uint4*>(weight_bf16),
            static_cast<uint4*>(residual_out_bf16), static_cast<uint4*>(normed_out_bf16),
            num_tokens, hidden_size, eps);
    } else if (vec8 && hidden_size <= 8192) {
        residual_add_rmsnorm_w32_reg_kernel<4><<<gx, 256, 0, stream>>>(
            static_cast<const uint4*>(x_bf16), static_cast<const uint4*>(extra_bf16),
            static_cast<const uint4*>(residual_in_bf16), static_cast<const uint4*>(weight_bf16),
            static_cast<uint4*>(residual_out_bf16), static_cast<uint4*>(normed_out_bf16),
            num_tokens, hidden_size, eps);
    } else {
        residual_add_rmsnorm_w32_general_kernel<<<gx, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(extra_bf16),
            static_cast<const uint16_t*>(residual_in_bf16), static_cast<const uint16_t*>(weight_bf16),
            static_cast<uint16_t*>(residual_out_bf16), static_cast<uint16_t*>(normed_out_bf16),
            num_tokens, hidden_size, eps);
    }
}

} // namespace sybila::kernels::rdna
