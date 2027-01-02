// ============================================================================
// sybila_core (Tier-2 RDNA3 / RDNA4): Native Wave32 + Hardware WMMA GEMM,
// OCP MXFP8 GEMM & FP32 LM-Head Kernels
//
// Targets:
//   - RDNA3 (gfx1100..gfx1151): __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32
//     (Short16 A/B replicated across half-waves; Float8 C row = (l>>4) + 2*i)
//   - RDNA4 (gfx1200..gfx1201): __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12
//     (Short8 A/B split k=0..7 / 8..15; Float8 C row = (l>>4)*8 + i)
//   - Portable Wave32 fallback in #else for future gfx11xx/gfx12xx & host pass.
//
// Exports (namespace sybila::kernels::rdna):
//   - sybila_gemm_bf16_small_m
//   - sybila_gemm_bf16_small_m_strided
//   - sybila_lm_head_greedy_argmax_f32
//   - sybila_lm_head_logits_f32
//   - sybila_gemm_mxfp8_small_m
//
// Numerical & ISA Hygiene:
//   - Strict IEEE-754 RNE (NEVER -ffast-math, NEVER FTZ assumptions).
//   - 256/256 bit-exact OCP FP8 E4M3FN (normals, all 14 subnormals, +-0, NaN)
//     & UE8M0 (s==0 -> 2^-127, s==255 -> qNaN, s in 1..254 -> 2^(s-127)).
//   - Zero __builtin_bit_cast on ext_vector_type elements.
//   - Zero VGPR/SGPR spills (0 B scratch) & 0 compiler warnings (-Wall -Wextra).
//   - Token/M dimensions mapped to grid.x; grid.y grid-strided (<= 65535 safe).
// License: GNU AGPL-3.0-only (src/kernels/**)
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"

#include <cmath>
#include <cstdint>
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

using U32x4   = uint32_t __attribute__((ext_vector_type(4)));
using U32x8   = uint32_t __attribute__((ext_vector_type(8)));
using Short8  = short    __attribute__((ext_vector_type(8)));
using Short16 = short    __attribute__((ext_vector_type(16)));
using Float8  = float    __attribute__((ext_vector_type(8)));

// ============================================================================
// Scalar / Vector / Wave32 DPP / WMMA 16x16x16 Primitives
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

// Lossless 256/256 exact OCP FP8 E4M3FN -> BF16 (every E4M3FN normal/subnormal has <=3 mantissa bits
// and exponent in [-9, +8], so its exact FP32 bit representation always has lower 16 bits == 0!).
// Pure normal-FP32 arithmetic: 100% immune to both FTZ=0 and FTZ=1!
__device__ __forceinline__ uint16_t fp8_e4m3fn_to_bf16_u16(uint8_t b) {
    const uint32_t sign16 = (static_cast<uint32_t>(b) & 0x80u) << 8;
    const uint32_t mag    = static_cast<uint32_t>(b) & 0x7Fu;
    const uint32_t norm16 = (mag + 960u) << 4;
    const float    sub_f  = __builtin_bit_cast(float, 0x3C800000u | (mag << 20)) - 0.015625f;
    const uint32_t sub16  = __builtin_bit_cast(uint32_t, sub_f) >> 16;
    const uint32_t abs16  = (mag < 8u) ? sub16 : norm16;
    return (mag == 0x7Fu) ? static_cast<uint16_t>(0x7FC0u) : static_cast<uint16_t>(sign16 | abs16);
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_u32(uint8_t b0, uint8_t b1) {
    return static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(b0)) |
           (static_cast<uint32_t>(fp8_e4m3fn_to_bf16_u16(b1)) << 16);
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
__device__ __forceinline__ uint8_t load_u8_opt(const uint8_t* p) {
    if constexpr (NT) {
        return __builtin_nontemporal_load(p);
    } else {
        return *p;
    }
}

// Dual-accumulator BF16x8 dot product (maps cleanly to RDNA3/4 VOPD v_dual_fmac_f32!)
__device__ __forceinline__ void unpack_bf16_u4_f32(uint4 v, float out[8]) {
    out[0] = bf16_lo_to_f32(v.x); out[1] = bf16_hi_to_f32(v.x);
    out[2] = bf16_lo_to_f32(v.y); out[3] = bf16_hi_to_f32(v.y);
    out[4] = bf16_lo_to_f32(v.z); out[5] = bf16_hi_to_f32(v.z);
    out[6] = bf16_lo_to_f32(v.w); out[7] = bf16_hi_to_f32(v.w);
}

__device__ __forceinline__ void dot8_bf16_preunpacked(
    uint4 a, const float b[8], float& s0, float& s1
) {
    s0 = fmaf(bf16_lo_to_f32(a.x), b[0], s0);
    s1 = fmaf(bf16_hi_to_f32(a.x), b[1], s1);
    s0 = fmaf(bf16_lo_to_f32(a.y), b[2], s0);
    s1 = fmaf(bf16_hi_to_f32(a.y), b[3], s1);
    s0 = fmaf(bf16_lo_to_f32(a.z), b[4], s0);
    s1 = fmaf(bf16_hi_to_f32(a.z), b[5], s1);
    s0 = fmaf(bf16_lo_to_f32(a.w), b[6], s0);
    s1 = fmaf(bf16_hi_to_f32(a.w), b[7], s1);
}

__device__ __forceinline__ void unpack_fp8_u2_f32(uint32_t w0, uint32_t w1, float out[8]) {
    out[0] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w0));
    out[1] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w0 >> 8));
    out[2] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w0 >> 16));
    out[3] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w0 >> 24));
    out[4] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w1));
    out[5] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w1 >> 8));
    out[6] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w1 >> 16));
    out[7] = fp8_e4m3fn_to_f32_fast(static_cast<uint8_t>(w1 >> 24));
}

// ----------------------------------------------------------------------------
// Wave32 5-Step DPP Reductions (4x 1-cycle DPP16 + 1x readlane(0)/readlane(16))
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

template <int DppCtrl>
__device__ __forceinline__ uint64_t dpp_max_u64(uint64_t a) {
    const uint32_t lo  = static_cast<uint32_t>(a);
    const uint32_t hi  = static_cast<uint32_t>(a >> 32);
    const uint32_t olo = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(lo), DppCtrl, 0xF, 0xF, true));
    const uint32_t ohi = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(hi), DppCtrl, 0xF, 0xF, true));
    const uint64_t b   = (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo);
    return (b > a) ? b : a;
}
#endif

__device__ __forceinline__ float row16_sum_dpp(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(SYBILA_RDNA_GFX11) || defined(SYBILA_RDNA_GFX12))
    v += dpp_mov_f32<0x0B1>(v); // quad_perm [1,0,3,2] (xor 1)
    v += dpp_mov_f32<0x04E>(v); // quad_perm [2,3,0,1] (xor 2)
    v += dpp_mov_f32<0x141>(v); // row_half_mirror (8-lane)
    v += dpp_mov_f32<0x140>(v); // row_mirror (16-lane)
    return v;
#else
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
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

__device__ __forceinline__ uint64_t row16_max_u64_dpp(uint64_t v) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(SYBILA_RDNA_GFX11) || defined(SYBILA_RDNA_GFX12))
    v = dpp_max_u64<0x0B1>(v);
    v = dpp_max_u64<0x04E>(v);
    v = dpp_max_u64<0x141>(v);
    v = dpp_max_u64<0x140>(v);
    return v;
#else
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        const uint32_t lo  = static_cast<uint32_t>(v);
        const uint32_t hi  = static_cast<uint32_t>(v >> 32);
        const uint32_t olo = static_cast<uint32_t>(__shfl_xor(static_cast<int>(lo), off, 32));
        const uint32_t ohi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(hi), off, 32));
        const uint64_t o   = (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo);
        if (o > v) v = o;
    }
    return v;
#endif
}

// Bit-exact argmax key packing: NaN -> 0ULL (never beats finite), -0.0 -> +0.0, lowest ID wins ties.
__device__ __forceinline__ uint64_t pack_argmax_u64(float v, uint32_t global_id) {
    if (isnan(v)) return 0ULL;
    if (v == 0.0f) v = 0.0f;
    const uint32_t u   = __builtin_bit_cast(uint32_t, v);
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - global_id);
}

// Exact BF16-rounded clamped_relu2 matching generic/ & PyTorch bit-for-bit.
__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale, float inv_scale) {
    if (isnan(x)) return x;
    if (x <= 0.0f) return 0.0f;
    const float x_bf16 = bf16_to_f32(f32_to_bf16_rne(x));
    const float c      = clamp_scale * tanhf(x_bf16 * inv_scale);
    const float c_bf16 = bf16_to_f32(f32_to_bf16_rne(c));
    const float r      = (c_bf16 > 0.0f) ? c_bf16 : (isnan(c_bf16) ? c_bf16 : 0.0f);
    return r * r;
}

__device__ __forceinline__ uint16_t clamped_relu2_f32_to_bf16(float x, float clamp_scale, float inv_scale) {
    if (isnan(x)) return 0x7FC0u;
    if (x <= 0.0f) return 0u;
    return f32_to_bf16_rne(clamped_relu2_f32(x, clamp_scale, inv_scale));
}

template <int OUT_F32, int FUSE_RELU2>
__device__ __forceinline__ void store_gemm_elem(
    void* C_out, int64_t idx, float val, float clamp_scale, float inv_scale
) {
    if constexpr (OUT_F32) {
        static_cast<float*>(C_out)[idx] =
            FUSE_RELU2 ? clamped_relu2_f32(val, clamp_scale, inv_scale) : val;
    } else {
        static_cast<uint16_t*>(C_out)[idx] =
            FUSE_RELU2 ? clamped_relu2_f32_to_bf16(val, clamp_scale, inv_scale)
                       : f32_to_bf16_rne(val);
    }
}

// ----------------------------------------------------------------------------
// Unified RDNA3 (gfx11xx) + RDNA4 (gfx12xx) + Fallback Wave32 WMMA 16x16x16
//   Computes C[row, col] += sum_{k=0..15} A[row, k] * B[col, k]
//   where col = lane & 15, row = wmma_c_row(lane, i) for i = 0..7.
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
// 1. BF16 Small-M Multi-M Wave32 GEMV (M <= 3, 16B uint4 coalesced + Wave32 DPP)
// ============================================================================

template <int M_FIXED, int OUT_F32, bool NT_LOAD>
__global__ __launch_bounds__(128, 4)
void gemm_bf16_gemv_w32_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t N,
    int32_t K8
) {
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5; // 0..3
    const int lane = tid & 31; // 0..31
    const int row  = int(blockIdx.x) * 4 + wave;
    if (row >= N) return;

    float s0[M_FIXED];
    float s1[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        s0[m] = 0.0f;
        s1[m] = 0.0f;
    }

    const uint4* b_row = B + int64_t(row) * K8;
    int k = lane;
    for (; k + 32 < K8; k += 64) {
        const uint4 bv0 = load_u4_opt<NT_LOAD>(b_row + k);
        const uint4 bv1 = load_u4_opt<NT_LOAD>(b_row + k + 32);
        float bf0[8], bf1[8];
        unpack_bf16_u4_f32(bv0, bf0);
        unpack_bf16_u4_f32(bv1, bf1);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4* a_row = A + int64_t(m) * a_stride8 + a_col_off8;
            dot8_bf16_preunpacked(a_row[k],      bf0, s0[m], s1[m]);
            dot8_bf16_preunpacked(a_row[k + 32], bf1, s0[m], s1[m]);
        }
    }
    if (k < K8) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
        float bf[8];
        unpack_bf16_u4_f32(bv, bf);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4 av = A[int64_t(m) * a_stride8 + a_col_off8 + k];
            dot8_bf16_preunpacked(av, bf, s0[m], s1[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float sum = wave32_sum_dpp(s0[m] + s1[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) {
                static_cast<float*>(C_out)[int64_t(m) * N + row] = sum;
            } else {
                static_cast<uint16_t*>(C_out)[int64_t(m) * N + row] = f32_to_bf16_rne(sum);
            }
        }
    }
}

// Small-N / Large-K 4-Wave32 Split-K GEMV (N <= 256, K >= 1024, M <= 3)
template <int M_FIXED, int OUT_F32, bool NT_LOAD>
__global__ __launch_bounds__(128, 4)
void gemm_bf16_gemv_splitk4_w32_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t N,
    int32_t K8
) {
    const int row = int(blockIdx.x);
    if (row >= N) return;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float s0[M_FIXED];
    float s1[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        s0[m] = 0.0f;
        s1[m] = 0.0f;
    }

    const uint4* b_row = B + int64_t(row) * K8;
    for (int k = tid; k < K8; k += 128) {
        const uint4 bv = load_u4_opt<NT_LOAD>(b_row + k);
        float bf[8];
        unpack_bf16_u4_f32(bv, bf);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4 av = A[int64_t(m) * a_stride8 + a_col_off8 + k];
            dot8_bf16_preunpacked(av, bf, s0[m], s1[m]);
        }
    }

    __shared__ float s_red[4][M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float ws = wave32_sum_dpp(s0[m] + s1[m]);
        if (lane == 0) s_red[wave][m] = ws;
    }
    __syncthreads();

    if (tid < M_FIXED) {
        const float sum = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
        if constexpr (OUT_F32) {
            static_cast<float*>(C_out)[int64_t(tid) * N + row] = sum;
        } else {
            static_cast<uint16_t*>(C_out)[int64_t(tid) * N + row] = f32_to_bf16_rne(sum);
        }
    }
}

// ============================================================================
// 2. BF16 Hardware Wave32 WMMA 16x16x16 GEMM (M >= 4, 4-Wave 128-thr, Bank-Free LDS)
//    TILE_M in {16, 32}, TILE_N = 64 (4 waves x 16 cols), BK = 64 (STR = 72, 16B aligned).
//    Total LDS: 11.5 KiB (TILE_M=16) / 13.8 KiB (TILE_M=32) -> 0 bank conflicts, 0 spills!
// ============================================================================

template <int TILE_M, int OUT_F32, bool NT_LOAD>
__global__ __launch_bounds__(128)
void gemm_bf16_wmma_4w_bk64_kernel(
    const uint4* __restrict__ A,
    int32_t a_stride8,
    int32_t a_col_off8,
    const uint4* __restrict__ B,
    void*        __restrict__ C_out,
    int32_t M,
    int32_t N,
    int32_t K8
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M must be 16 or 32");
    constexpr int BK8 = 8;  // 64 BF16s per K-tile
    constexpr int STR = 72; // 72 uint16 = 36 dwords = 144 B (16B aligned, 0 bank conflicts!)

    const int tid    = int(threadIdx.x); // 0..127
    const int wave   = tid >> 5;         // 0..3
    const int lane   = tid & 31;         // 0..31
    const int lcol   = lane & 15;        // 0..15
    const int ar     = tid >> 3;         // 0..15 (A row in tile)
    const int ac8    = tid & 7;          // 0..7  (A uint4 col in BK8)
    const int br4    = lane >> 3;        // 0..3  (B row group)
    const int bc8    = lane & 7;         // 0..7  (B uint4 col in BK8)
    const int m_base = int(blockIdx.x) * TILE_M;
    if (m_base >= M) return;

    alignas(16) __shared__ uint16_t s_A[TILE_M][STR];
    alignas(16) __shared__ uint16_t s_B[4][16][STR];

    const int n_tiles = (N + 63) / 64;
    for (int nt = int(blockIdx.y); nt < n_tiles; nt += int(gridDim.y)) {
        const int n_wave = nt * 64 + wave * 16;

        Float8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        [[maybe_unused]] Float8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int kb8 = 0; kb8 < K8; kb8 += BK8) {
            const bool k_valid = (kb8 + ac8 < K8);
            const int  mr0     = m_base + ar;
            const uint4 av0 = (mr0 < M && k_valid)
                ? A[int64_t(mr0) * a_stride8 + a_col_off8 + kb8 + ac8]
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_A[ar][ac8 * 8]) = av0;

            if constexpr (TILE_M == 32) {
                const int mr1 = m_base + 16 + ar;
                const uint4 av1 = (mr1 < M && k_valid)
                    ? A[int64_t(mr1) * a_stride8 + a_col_off8 + kb8 + ac8]
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_A[16 + ar][ac8 * 8]) = av1;
            }

            const bool kb_valid = (kb8 + bc8 < K8);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int br = s * 4 + br4;
                const int gn = n_wave + br;
                const uint4 bv = (gn < N && kb_valid)
                    ? load_u4_opt<NT_LOAD>(B + int64_t(gn) * K8 + kb8 + bc8)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_B[wave][br][bc8 * 8]) = bv;
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = ks * 16;
#if defined(SYBILA_RDNA_GFX12) || defined(SYBILA_RDNA_GFX11)
                const WmmaBf16Frag b_frag  = load_wmma_frag_lds(&s_B[wave][0][0], STR, k_off, lane);
                const WmmaBf16Frag a0_frag = load_wmma_frag_lds(&s_A[0][0], STR, k_off, lane);
                acc0 = wmma_bf16_16x16x16_reg(a0_frag, b_frag, acc0);
                if constexpr (TILE_M == 32) {
                    const WmmaBf16Frag a1_frag = load_wmma_frag_lds(&s_A[16][0], STR, k_off, lane);
                    acc1 = wmma_bf16_16x16x16_reg(a1_frag, b_frag, acc1);
                }
#else
                acc0 = wmma_bf16_16x16x16_lds(&s_A[0][0], STR, &s_B[wave][0][0], STR, k_off, lane, acc0);
                if constexpr (TILE_M == 32) {
                    acc1 = wmma_bf16_16x16x16_lds(&s_A[16][0], STR, &s_B[wave][0][0], STR, k_off, lane, acc1);
                }
#endif
            }
            __syncthreads();
        }

        const int col = n_wave + lcol;
        if (col < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m_base + wmma_c_row(lane, i);
                if (row < M) {
                    if constexpr (OUT_F32) {
                        static_cast<float*>(C_out)[int64_t(row) * N + col] = acc0[i];
                    } else {
                        static_cast<uint16_t*>(C_out)[int64_t(row) * N + col] = f32_to_bf16_rne(acc0[i]);
                    }
                }
            }
            if constexpr (TILE_M == 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_base + 16 + wmma_c_row(lane, i);
                    if (row < M) {
                        if constexpr (OUT_F32) {
                            static_cast<float*>(C_out)[int64_t(row) * N + col] = acc1[i];
                        } else {
                            static_cast<uint16_t*>(C_out)[int64_t(row) * N + col] = f32_to_bf16_rne(acc1[i]);
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. BF16 LM-Head Greedy Argmax (Wave32 Coalesced 16B GEMV + Wave32 WMMA)
// ============================================================================

// Path L1 (T <= 3): Coalesced 16B uint4 NT-weight streaming + Wave32 DPP reduction!
__global__ __launch_bounds__(128, 4)
void lm_head_bf16_argmax_gemv_w32_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ lm_head_bf16,
    uint64_t*    __restrict__ row_best_u64,
    int32_t T,
    int32_t H8,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    const int tok = int(blockIdx.x);
    if (tok >= T) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const uint4* x_row = x_bf16 + int64_t(tok) * H8;
    uint64_t best = 0ULL;

    const int v_start  = int(blockIdx.y) * 4 + wave;
    const int v_stride = int(gridDim.y) * 4;

    for (int v = v_start; v < vocab_local; v += v_stride) {
        const uint4* w_row = lm_head_bf16 + int64_t(v) * H8;
        float s0 = 0.0f, s1 = 0.0f;
        int k = lane;
        for (; k + 32 < H8; k += 64) {
            const uint4 w0 = load_u4_opt<true>(w_row + k);
            const uint4 w1 = load_u4_opt<true>(w_row + k + 32);
            float wf0[8], wf1[8];
            unpack_bf16_u4_f32(w0, wf0);
            unpack_bf16_u4_f32(w1, wf1);
            dot8_bf16_preunpacked(x_row[k],      wf0, s0, s1);
            dot8_bf16_preunpacked(x_row[k + 32], wf1, s0, s1);
        }
        if (k < H8) {
            const uint4 wv = load_u4_opt<true>(w_row + k);
            float wf[8];
            unpack_bf16_u4_f32(wv, wf);
            dot8_bf16_preunpacked(x_row[k], wf, s0, s1);
        }
        const float logit = wave32_sum_dpp(s0 + s1);
        if (lane == 0) {
            const uint64_t cand = pack_argmax_u64(logit, static_cast<uint32_t>(vocab_offset + v));
            if (cand > best) best = cand;
        }
    }

    __shared__ uint64_t s_best[4];
    if (lane == 0) s_best[wave] = best;
    __syncthreads();

    if (tid == 0) {
        uint64_t g = s_best[0];
        if (s_best[1] > g) g = s_best[1];
        if (s_best[2] > g) g = s_best[2];
        if (s_best[3] > g) g = s_best[3];
        if (g > __hip_atomic_load(&row_best_u64[tok], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
            atomicMax(reinterpret_cast<unsigned long long*>(&row_best_u64[tok]),
                      static_cast<unsigned long long>(g));
        }
    }
}

// Path L2 (T >= 4): Hardware Wave32 WMMA 16x16x16 + In-Register 16-Lane DPP Argmax!
__global__ __launch_bounds__(128)
void lm_head_bf16_argmax_wmma_w32_kernel(
    const uint4* __restrict__ x_bf16,
    const uint4* __restrict__ lm_head_bf16,
    uint64_t*    __restrict__ row_best_u64,
    int32_t T,
    int32_t H8,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    constexpr int BK8 = 8;  // 64 BF16s per K-step
    constexpr int STR = 72; // 16B aligned, 0 bank conflicts

    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int lcol   = lane & 15;
    const int ar     = tid >> 3;
    const int ac8    = tid & 7;
    const int br4    = lane >> 3;
    const int bc8    = lane & 7;
    const int m_base = int(blockIdx.x) * 16;
    if (m_base >= T) return;

    alignas(16) __shared__ uint16_t s_A[16][STR];
    alignas(16) __shared__ uint16_t s_B[4][16][STR];
    __shared__ uint64_t s_best[4][16];

    uint64_t best[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) best[i] = 0ULL;

    const int v_tiles = (vocab_local + 63) / 64;
    for (int vt = int(blockIdx.y); vt < v_tiles; vt += int(gridDim.y)) {
        const int v_wave = vt * 64 + wave * 16;
        Float8 acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int kb8 = 0; kb8 < H8; kb8 += BK8) {
            const int  mr = m_base + ar;
            const bool kv = (kb8 + ac8 < H8);
            const uint4 av = (mr < T && kv)
                ? x_bf16[int64_t(mr) * H8 + kb8 + ac8]
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_A[ar][ac8 * 8]) = av;

            const bool kbv = (kb8 + bc8 < H8);
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int br = s * 4 + br4;
                const int gv = v_wave + br;
                const uint4 bv = (gv < vocab_local && kbv)
                    ? load_u4_opt<true>(lm_head_bf16 + int64_t(gv) * H8 + kb8 + bc8)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_B[wave][br][bc8 * 8]) = bv;
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                acc = wmma_bf16_16x16x16_lds(&s_A[0][0], STR, &s_B[wave][0][0], STR, ks * 16, lane, acc);
            }
            __syncthreads();
        }

        const int gv = v_wave + lcol;
        if (gv < vocab_local) {
            const uint32_t gid = static_cast<uint32_t>(vocab_offset + gv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint64_t cand = pack_argmax_u64(acc[i], gid);
                if (cand > best[i]) best[i] = cand;
            }
        }
    }

    // Reduce across 16 vocab lanes in each half-wave via 4-step DPP!
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint64_t wb = row16_max_u64_dpp(best[i]);
        if (lcol == 0) {
            s_best[wave][wmma_c_row(lane, i)] = wb;
        }
    }
    __syncthreads();

    if (tid < 16 && (m_base + tid) < T) {
        uint64_t g = s_best[0][tid];
        if (s_best[1][tid] > g) g = s_best[1][tid];
        if (s_best[2][tid] > g) g = s_best[2][tid];
        if (s_best[3][tid] > g) g = s_best[3][tid];
        const int tok = m_base + tid;
        if (g > __hip_atomic_load(&row_best_u64[tok], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
            atomicMax(reinterpret_cast<unsigned long long*>(&row_best_u64[tok]),
                      static_cast<unsigned long long>(g));
        }
    }
}

// ============================================================================
// 4. OCP MXFP8 (E4M3FN + UE8M0) Wave32 GEMV (M <= 3) & Hardware WMMA (M >= 4)
// ============================================================================

// Path M1 (M <= 3, K % 32 == 0): 4 Wave32s/CTA, 16B coalesced FP8 loads (2 lanes/scale-blk)!
template <int M_FIXED, int OUT_F32, int FUSE_RELU2, bool NT_LOAD>
__global__ __launch_bounds__(128, 4)
void gemm_mxfp8_gemv_w32_kernel(
    const uint4*   __restrict__ A_u4,
    const uint4*   __restrict__ W_u4,
    const uint8_t* __restrict__ W_scale,
    void*          __restrict__ C_out,
    int32_t N,
    int32_t K,
    float clamp_scale,
    float inv_scale
) {
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row  = int(blockIdx.x) * 4 + wave;
    if (row >= N) return;

    const int k_u4_total = K >> 4; // number of 16-byte FP8 chunks per row
    const int n_blk      = K >> 5; // number of 32-element UE8M0 scale blocks per row

    const uint4*   w_row = W_u4    + int64_t(row) * k_u4_total;
    const uint8_t* s_row = W_scale + int64_t(row) * n_blk;

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (int k_u4 = lane; k_u4 < k_u4_total; k_u4 += 32) {
        const uint4   wu = load_u4_opt<NT_LOAD>(w_row + k_u4);
        const uint8_t su = load_u8_opt<NT_LOAD>(s_row + (k_u4 >> 1));
        const float   sc = ue8m0_to_f32_exact(su);

        const int a_u4_off = k_u4 * 2;
        const int a_row_u4 = K >> 3;

        float s0[M_FIXED], s1[M_FIXED];
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            s0[m] = 0.0f;
            s1[m] = 0.0f;
        }

        float wf[8];
        unpack_fp8_u2_f32(wu.x, wu.y, wf);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4 av = A_u4[int64_t(m) * a_row_u4 + a_u4_off];
            dot8_bf16_preunpacked(av, wf, s0[m], s1[m]);
        }
        unpack_fp8_u2_f32(wu.z, wu.w, wf);
        #pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4 av = A_u4[int64_t(m) * a_row_u4 + a_u4_off + 1];
            dot8_bf16_preunpacked(av, wf, s0[m], s1[m]);
            acc[m] = fmaf(s0[m] + s1[m], sc, acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float sum = wave32_sum_dpp(acc[m]);
        if (lane == 0) {
            store_gemm_elem<OUT_F32, FUSE_RELU2>(C_out, int64_t(m) * N + row, sum, clamp_scale, inv_scale);
        }
    }
}

// Path M2 (M >= 4, K % 32 == 0): 4-Wave32 Hardware WMMA 16x16x16 MXFP8 GEMM!
//   BK = 32 (1 exact UE8M0 scale block per iteration!), STR = 40 uint16 (16B aligned, 0 bank conflicts!).
//   Losslessly promotes OCP E4M3FN -> BF16 (0 rounding bits lost for all 256/256 codes!) in LDS
//   and multiplies each block's WMMA output by exact FP32 UE8M0 scale in registers!
template <int TILE_M, int OUT_F32, int FUSE_RELU2, bool NT_LOAD>
__global__ __launch_bounds__(128)
void gemm_mxfp8_wmma_4w_bk32_kernel(
    const uint4*   __restrict__ A_u4,
    const uint4*   __restrict__ W_u4,
    const uint8_t* __restrict__ W_scale,
    void*          __restrict__ C_out,
    int32_t M,
    int32_t N,
    int32_t K,
    float clamp_scale,
    float inv_scale
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M must be 16 or 32");
    constexpr int STR = 40; // 40 uint16 = 20 dwords = 80 B (16B aligned, 0 bank conflicts!)

    const int tid    = int(threadIdx.x); // 0..127
    const int wave   = tid >> 5;         // 0..3
    const int lane   = tid & 31;         // 0..31
    const int lcol   = lane & 15;        // 0..15
    const int m_base = int(blockIdx.x) * TILE_M;
    if (m_base >= M) return;

    const int a_row_u4 = K >> 3;
    const int w_row_u4 = K >> 4;
    const int n_blk    = K >> 5;

    // 6.4 KiB (TILE_M=16) / 7.7 KiB (TILE_M=32) bank-free LDS!
    alignas(16) __shared__ uint16_t s_A[TILE_M][STR];
    alignas(16) __shared__ uint16_t s_B[4][16][STR];

    const int wr   = lane >> 1; // 0..15
    const int wh   = lane & 1;  // 0..1 (16 FP8 bytes each -> 32 elements/row)
    const int ar   = tid >> 2;  // 0..31
    const int ac8  = tid & 3;   // 0..3 (4 uint4s = 32 BF16s/row)

    const int n_tiles = (N + 63) / 64;
    for (int nt = int(blockIdx.y); nt < n_tiles; nt += int(gridDim.y)) {
        const int n_wave = nt * 64 + wave * 16;
        const int gn_out = n_wave + lcol;
        const uint8_t* s_row_out = (gn_out < N) ? (W_scale + int64_t(gn_out) * n_blk) : nullptr;
        const int gn_w = n_wave + wr;

        Float8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        [[maybe_unused]] Float8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int kb = 0; kb < n_blk; ++kb) {
            if (ar < TILE_M) {
                const int mr = m_base + ar;
                const uint4 av = (mr < M)
                    ? A_u4[int64_t(mr) * a_row_u4 + kb * 4 + ac8]
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_A[ar][ac8 * 8]) = av;
            }

            // 1 coalesced 16B FP8 load per lane -> lossless promotion to 16 BF16s in LDS!
            const uint4 wu = (gn_w < N)
                ? load_u4_opt<NT_LOAD>(W_u4 + int64_t(gn_w) * w_row_u4 + kb * 2 + wh)
                : make_uint4(0u, 0u, 0u, 0u);
            uint4* b_dst = reinterpret_cast<uint4*>(&s_B[wave][wr][wh * 16]);
            b_dst[0] = make_uint4(
                fp8x2_to_bf16x2_u32(static_cast<uint8_t>(wu.x),       static_cast<uint8_t>(wu.x >> 8)),
                fp8x2_to_bf16x2_u32(static_cast<uint8_t>(wu.x >> 16), static_cast<uint8_t>(wu.x >> 24)),
                fp8x2_to_bf16x2_u32(static_cast<uint8_t>(wu.y),       static_cast<uint8_t>(wu.y >> 8)),
                fp8x2_to_bf16x2_u32(static_cast<uint8_t>(wu.y >> 16), static_cast<uint8_t>(wu.y >> 24)));
            b_dst[1] = make_uint4(
                fp8x2_to_bf16x2_u32(static_cast<uint8_t>(wu.z),       static_cast<uint8_t>(wu.z >> 8)),
                fp8x2_to_bf16x2_u32(static_cast<uint8_t>(wu.z >> 16), static_cast<uint8_t>(wu.z >> 24)),
                fp8x2_to_bf16x2_u32(static_cast<uint8_t>(wu.w),       static_cast<uint8_t>(wu.w >> 8)),
                fp8x2_to_bf16x2_u32(static_cast<uint8_t>(wu.w >> 16), static_cast<uint8_t>(wu.w >> 24)));

            const float sc = (s_row_out != nullptr) ? ue8m0_to_f32_exact(load_u8_opt<NT_LOAD>(s_row_out + kb)) : 0.0f;
            __syncthreads();

            Float8 blk0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            [[maybe_unused]] Float8 blk1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = ks * 16;
#if defined(SYBILA_RDNA_GFX12) || defined(SYBILA_RDNA_GFX11)
                const WmmaBf16Frag b_frag  = load_wmma_frag_lds(&s_B[wave][0][0], STR, k_off, lane);
                const WmmaBf16Frag a0_frag = load_wmma_frag_lds(&s_A[0][0], STR, k_off, lane);
                blk0 = wmma_bf16_16x16x16_reg(a0_frag, b_frag, blk0);
                if constexpr (TILE_M == 32) {
                    const WmmaBf16Frag a1_frag = load_wmma_frag_lds(&s_A[16][0], STR, k_off, lane);
                    blk1 = wmma_bf16_16x16x16_reg(a1_frag, b_frag, blk1);
                }
#else
                blk0 = wmma_bf16_16x16x16_lds(&s_A[0][0], STR, &s_B[wave][0][0], STR, k_off, lane, blk0);
                if constexpr (TILE_M == 32) {
                    blk1 = wmma_bf16_16x16x16_lds(&s_A[16][0], STR, &s_B[wave][0][0], STR, k_off, lane, blk1);
                }
#endif
            }

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc0[i] = fmaf(blk0[i], sc, acc0[i]);
            }
            if constexpr (TILE_M == 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc1[i] = fmaf(blk1[i], sc, acc1[i]);
                }
            }
            __syncthreads();
        }

        if (gn_out < N) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = m_base + wmma_c_row(lane, i);
                if (row < M) {
                    store_gemm_elem<OUT_F32, FUSE_RELU2>(C_out, int64_t(row) * N + gn_out, acc0[i], clamp_scale, inv_scale);
                }
            }
            if constexpr (TILE_M == 32) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m_base + 16 + wmma_c_row(lane, i);
                    if (row < M) {
                        store_gemm_elem<OUT_F32, FUSE_RELU2>(C_out, int64_t(row) * N + gn_out, acc1[i], clamp_scale, inv_scale);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Internal Dispatch Helpers
// ----------------------------------------------------------------------------

template <int OUT_F32, bool NT_LOAD>
static void dispatch_bf16_gemm(
    const uint4* A, int32_t a_stride8, int32_t a_col_off8,
    const uint4* B, void* C_out,
    int32_t M, int32_t N, int32_t K8, hipStream_t stream
) {
    if (M <= 3) {
        const bool splitk = (N <= 256 && K8 >= 128);
        if (splitk) {
            const dim3 grid(static_cast<unsigned>(N));
            if (M == 1)      gemm_bf16_gemv_splitk4_w32_kernel<1, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(A, a_stride8, a_col_off8, B, C_out, N, K8);
            else if (M == 2) gemm_bf16_gemv_splitk4_w32_kernel<2, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(A, a_stride8, a_col_off8, B, C_out, N, K8);
            else             gemm_bf16_gemv_splitk4_w32_kernel<3, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(A, a_stride8, a_col_off8, B, C_out, N, K8);
        } else {
            const dim3 grid(static_cast<unsigned>((N + 3) / 4));
            if (M == 1)      gemm_bf16_gemv_w32_kernel<1, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(A, a_stride8, a_col_off8, B, C_out, N, K8);
            else if (M == 2) gemm_bf16_gemv_w32_kernel<2, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(A, a_stride8, a_col_off8, B, C_out, N, K8);
            else             gemm_bf16_gemv_w32_kernel<3, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(A, a_stride8, a_col_off8, B, C_out, N, K8);
        }
        return;
    }

    const int32_t n_tiles = (N + 63) / 64;
    const unsigned gy = static_cast<unsigned>((n_tiles > 65535) ? 65535 : n_tiles);
    if (M <= 16) {
        const dim3 grid(static_cast<unsigned>((M + 15) / 16), gy);
        gemm_bf16_wmma_4w_bk64_kernel<16, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(
            A, a_stride8, a_col_off8, B, C_out, M, N, K8);
    } else {
        const dim3 grid(static_cast<unsigned>((M + 31) / 32), gy);
        gemm_bf16_wmma_4w_bk64_kernel<32, OUT_F32, NT_LOAD><<<grid, 128, 0, stream>>>(
            A, a_stride8, a_col_off8, B, C_out, M, N, K8);
    }
}

template <int OUT_F32, int FUSE_RELU2, bool NT_LOAD>
static void dispatch_mxfp8_gemm(
    const uint4* A, const uint4* W, const uint8_t* S, void* C_out,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale, hipStream_t stream
) {
    if (M <= 3) {
        const dim3 grid(static_cast<unsigned>((N + 3) / 4));
        if (M == 1)      gemm_mxfp8_gemv_w32_kernel<1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 128, 0, stream>>>(A, W, S, C_out, N, K, clamp_scale, inv_scale);
        else if (M == 2) gemm_mxfp8_gemv_w32_kernel<2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 128, 0, stream>>>(A, W, S, C_out, N, K, clamp_scale, inv_scale);
        else             gemm_mxfp8_gemv_w32_kernel<3, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 128, 0, stream>>>(A, W, S, C_out, N, K, clamp_scale, inv_scale);
        return;
    }

    const int32_t n_tiles = (N + 63) / 64;
    const unsigned gy = static_cast<unsigned>((n_tiles > 65535) ? 65535 : n_tiles);
    if (M <= 16) {
        const dim3 grid(static_cast<unsigned>((M + 15) / 16), gy);
        gemm_mxfp8_wmma_4w_bk32_kernel<16, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 128, 0, stream>>>(
            A, W, S, C_out, M, N, K, clamp_scale, inv_scale);
    } else {
        const dim3 grid(static_cast<unsigned>((M + 31) / 32), gy);
        gemm_mxfp8_wmma_4w_bk32_kernel<32, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 128, 0, stream>>>(
            A, W, S, C_out, M, N, K, clamp_scale, inv_scale);
    }
}

} // namespace

// ============================================================================
// Public RDNA Tier-2 Entry Points (5 ops)
// ============================================================================

void sybila_gemm_bf16_small_m_strided(
    const void* A_bf16,
    int32_t     a_stride,
    int32_t     a_col_offset,
    const void* B_bf16,
    void*       C_out,
    int32_t     M, int32_t N, int32_t K,
    int32_t     out_is_f32,
    int32_t     nt_weights,
    hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || A_bf16 == nullptr || B_bf16 == nullptr || C_out == nullptr) return;

    const bool aligned8 = ((K & 7) == 0) && (a_stride >= 0) && (a_col_offset >= 0) &&
                          ((a_stride & 7) == 0) && ((a_col_offset & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(A_bf16) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(B_bf16) & 15u) == 0u);
    if (!aligned8) {
        generic::sybila_gemm_bf16_small_m_strided(
            A_bf16, a_stride, a_col_offset, B_bf16, C_out, M, N, K, out_is_f32, nt_weights, stream);
        return;
    }

    const uint4* A = static_cast<const uint4*>(A_bf16);
    const uint4* B = static_cast<const uint4*>(B_bf16);
    const int32_t a_stride8  = a_stride >> 3;
    const int32_t a_col_off8 = a_col_offset >> 3;
    const int32_t K8         = K >> 3;

    if (out_is_f32) {
        if (nt_weights) dispatch_bf16_gemm<1, true>(A, a_stride8, a_col_off8, B, C_out, M, N, K8, stream);
        else            dispatch_bf16_gemm<1, false>(A, a_stride8, a_col_off8, B, C_out, M, N, K8, stream);
    } else {
        if (nt_weights) dispatch_bf16_gemm<0, true>(A, a_stride8, a_col_off8, B, C_out, M, N, K8, stream);
        else            dispatch_bf16_gemm<0, false>(A, a_stride8, a_col_off8, B, C_out, M, N, K8, stream);
    }
}

void sybila_gemm_bf16_small_m(
    const void* A_bf16,
    const void* B_bf16,
    void*       C_out,
    int32_t     M, int32_t N, int32_t K,
    int32_t     out_is_f32,
    int32_t     nt_weights,
    hipStream_t stream
) {
    rdna::sybila_gemm_bf16_small_m_strided(
        A_bf16, K, 0, B_bf16, C_out, M, N, K, out_is_f32, nt_weights, stream);
}

void sybila_lm_head_greedy_argmax_f32(
    const void* x_bf16,
    const void* lm_head_bf16,
    uint64_t*   row_best_u64,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     vocab_local,
    int32_t     vocab_offset,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0 ||
        x_bf16 == nullptr || lm_head_bf16 == nullptr || row_best_u64 == nullptr) return;

    const bool aligned8 = ((hidden_size & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(lm_head_bf16) & 15u) == 0u);
    if (!aligned8) {
        generic::sybila_lm_head_greedy_argmax_f32(
            x_bf16, lm_head_bf16, row_best_u64, num_tokens, hidden_size, vocab_local, vocab_offset, stream);
        return;
    }

    const uint4* X = static_cast<const uint4*>(x_bf16);
    const uint4* W = static_cast<const uint4*>(lm_head_bf16);
    const int32_t H8 = hidden_size >> 3;

    if (num_tokens <= 3) {
        int32_t v_blocks = (vocab_local + 15) / 16;
        if (v_blocks > 4096) v_blocks = 4096;
        if (v_blocks < 1) v_blocks = 1;
        const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(v_blocks));
        lm_head_bf16_argmax_gemv_w32_kernel<<<grid, 128, 0, stream>>>(
            X, W, row_best_u64, num_tokens, H8, vocab_local, vocab_offset);
        return;
    }

    int32_t v_tiles = (vocab_local + 63) / 64;
    if (v_tiles > 4096) v_tiles = 4096;
    if (v_tiles < 1) v_tiles = 1;
    const dim3 grid(static_cast<unsigned>((num_tokens + 15) / 16), static_cast<unsigned>(v_tiles));
    lm_head_bf16_argmax_wmma_w32_kernel<<<grid, 128, 0, stream>>>(
        X, W, row_best_u64, num_tokens, H8, vocab_local, vocab_offset);
}

void sybila_lm_head_logits_f32(
    const void* x_bf16,
    const void* lm_head_bf16,
    float*      out_logits_f32,
    int32_t     num_tokens,
    int32_t     hidden_size,
    int32_t     vocab_local,
    hipStream_t stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0 ||
        x_bf16 == nullptr || lm_head_bf16 == nullptr || out_logits_f32 == nullptr) return;
    rdna::sybila_gemm_bf16_small_m(
        x_bf16, lm_head_bf16, out_logits_f32,
        num_tokens, vocab_local, hidden_size, /*out_is_f32=*/1, /*nt_weights=*/1, stream);
}

void sybila_gemm_mxfp8_small_m(
    const void*    A_bf16,
    const uint8_t* W_fp8_u8,
    const uint8_t* W_scale_u8,
    void*          C_out,
    int32_t        M, int32_t N, int32_t K,
    int32_t        out_is_f32,
    int32_t        act_mode,
    float          act_param,
    int32_t        nt_weights,
    hipStream_t    stream
) {
    if (M <= 0 || N <= 0 || K <= 0 ||
        A_bf16 == nullptr || W_fp8_u8 == nullptr || W_scale_u8 == nullptr || C_out == nullptr) return;

    const bool fast_k32 = ((K & 31) == 0) &&
                          ((reinterpret_cast<uintptr_t>(A_bf16) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(W_fp8_u8) & 15u) == 0u);
    if (!fast_k32) {
        generic::sybila_gemm_mxfp8_small_m(
            A_bf16, W_fp8_u8, W_scale_u8, C_out, M, N, K, out_is_f32, act_mode, act_param, nt_weights, stream);
        return;
    }

    const uint4* A = static_cast<const uint4*>(A_bf16);
    const uint4* W = reinterpret_cast<const uint4*>(W_fp8_u8);
    const float clamp_scale = (act_param > 0.0f) ? act_param : 16.0f;
    const float inv_scale   = 1.0f / clamp_scale;
    const bool  fuse        = (act_mode == 1);

    if (out_is_f32) {
        if (fuse) {
            if (nt_weights) dispatch_mxfp8_gemm<1, 1, true>(A, W, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else            dispatch_mxfp8_gemm<1, 1, false>(A, W, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        } else {
            if (nt_weights) dispatch_mxfp8_gemm<1, 0, true>(A, W, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else            dispatch_mxfp8_gemm<1, 0, false>(A, W, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        }
    } else {
        if (fuse) {
            if (nt_weights) dispatch_mxfp8_gemm<0, 1, true>(A, W, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else            dispatch_mxfp8_gemm<0, 1, false>(A, W, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        } else {
            if (nt_weights) dispatch_mxfp8_gemm<0, 0, true>(A, W, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else            dispatch_mxfp8_gemm<0, 0, false>(A, W, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        }
    }
}

} // namespace sybila::kernels::rdna
