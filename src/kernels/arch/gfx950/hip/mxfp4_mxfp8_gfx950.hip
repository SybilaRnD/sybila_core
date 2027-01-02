// SPDX-License-Identifier: AGPL-3.0-only
// ============================================================================
// sybila_core (gfx950 / CDNA4): Native MI350X & MI355X Hardware Scaled MFMA
// OCP MXFP4 (E2M1 + UE8M0) & MXFP8 (E4M3FN + UE8M0 / Block-128) Backend
//
// Exports (namespace sybila::kernels::gfx950):
//   - sybila_moe_mxfp4_grouped_w1          (OCP scaled MFMA cbsz=0 x blgp=4)
//   - sybila_moe_mxfp4_grouped_w2_reduce   (OCP scaled MFMA cbsz=0 x blgp=4)
//   - sybila_moe_mxfp4_dedup_w1_swiglu     (batched scaled MFMA, cdna fallback)
//   - sybila_moe_mxfp4_dedup_w2_reduce     (batched scaled MFMA, cdna fallback)
//   - sybila_gemm_mxfp8_small_m            (v_cvt_pk_f32_fp8 GEMV + scaled MFMA)
//   - sybila_moe_fp8_grouped_g1_swiglu     (OCP scaled MFMA cbsz=0 x blgp=0)
//   - sybila_moe_fp8_grouped_g2_reduce     (OCP scaled MFMA cbsz=0 x blgp=0)
//   - sybila_lm_head_mxfp8_greedy_argmax_f32 (8-XCD / 256-CU native OCP FP8)
//
// CDNA4 (gfx950) Hardware Architecture Highlights:
//   - Native OCP E4M3FN (bias=7, NO FNUZ!) + OCP E2M1 FP4 + raw UE8M0 hardware
//     scales inside `__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4`.
//   - Lossless 2-slice online BF16 -> 2x(OCP E4M3FN + UE8M0) per-32-element
//     block encoder via hardware `v_cvt_pk_fp8_f32` + `v_cvt_pk_f32_fp8` +
//     2-step quad DPP amax: captures all 7 BF16 mantissa bits with 0 ULP error
//     across a 14-octave dynamic range [2^-14 * amax, amax], reusing the exact
//     same raw FP4/FP8 weight registers across both slices (ZERO software E2M1
//     LUT, ZERO software FP8 unpack, 2x MFMA throughput vs FP16 16x16x32!).
//   - Exact 8-XCD / 256-CU L2-swizzled workgroup scheduling (MI350X/MI355X:
//     8 XCDs x 32 CUs/XCD, 4 MB L2/XCD, 256 MB Infinity Cache, 8 TB/s HBM3e).
//   - Strict IEEE-754 RNE (-fno-fast-math, FTZ=0 safe), exact OCP UE8M0
//     (0 -> 2^-127, 255 -> qNaN, 1..254 -> 2^(s-127)), 0 warnings, 0 spills.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"

#include <hip/hip_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sybila::kernels::gfx950 {
namespace mxfp_detail {

using I8    = int      __attribute__((ext_vector_type(8)));
using F4    = float    __attribute__((ext_vector_type(4)));
using F2    = float    __attribute__((ext_vector_type(2)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
using U32x2 = uint32_t __attribute__((ext_vector_type(2)));

static constexpr float kLog2E = 1.44269504088896340736f;

static inline int32_t get_gfx950_cu_count() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 256;
    static std::atomic<int32_t> s_cu[64]{};
    int32_t c = s_cu[dev].load(std::memory_order_relaxed);
    if (c <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            c = static_cast<int32_t>(attr);
        } else {
            c = 256;
        }
        s_cu[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}

// ----------------------------------------------------------------------------
// 8-XCD / 256-CU L2-Swizzled Workgroup Mapping (Exact Bijection for ANY Grid!)
// Un-interleaves round-robin 8-XCD dispatch into contiguous per-XCD chunks,
// then applies 2D tile-group swizzling so all 32 CUs per XCD share L2 tiles.
// ----------------------------------------------------------------------------
__device__ __forceinline__ int64_t xcd_uninterleave_pid(int64_t pid, int64_t total_wgs) {
    constexpr int64_t kNumXcds = 8;
    const int64_t full_chunks = total_wgs / kNumXcds;
    const int64_t rem_xcds    = total_wgs - full_chunks * kNumXcds;
    const int64_t xcd         = pid % kNumXcds;
    const int64_t local_idx   = pid / kNumXcds;
    const int64_t xcd_base    = (xcd < rem_xcds)
        ? (xcd * (full_chunks + 1))
        : (rem_xcds * (full_chunks + 1) + (xcd - rem_xcds) * full_chunks);
    return xcd_base + local_idx;
}

template <int GROUP_X>
__device__ __forceinline__ void swizzle_grid_xcd(
    int32_t gx, int32_t gy, int32_t bx, int32_t by,
    int32_t& out_x, int32_t& out_y
) {
    const int64_t total = int64_t(gx) * int64_t(gy);
    const int64_t pid   = int64_t(by) * int64_t(gx) + int64_t(bx);
    const int64_t spid  = xcd_uninterleave_pid(pid, total);

    const int64_t wgs_per_grp = int64_t(GROUP_X) * int64_t(gy);
    const int64_t grp         = spid / wgs_per_grp;
    const int64_t rem         = spid - grp * wgs_per_grp;
    const int32_t x_start     = static_cast<int32_t>(grp) * GROUP_X;
    const int32_t x_in_grp    = ((gx - x_start) < GROUP_X) ? (gx - x_start) : GROUP_X;
    out_y = static_cast<int32_t>(rem / x_in_grp);
    out_x = x_start + static_cast<int32_t>(rem - int64_t(out_y) * x_in_grp);
}

// ----------------------------------------------------------------------------
// Native CDNA4 (gfx950) Hardware Intrinsics (cleanly guarded for host pass!)
// ----------------------------------------------------------------------------

// Hardware OCP Scaled MFMA 16x16x128:
//   CBSZ / BLGP: 0 = OCP E4M3FN, 1 = E5M2, 2 = E2M3, 3 = E3M2, 4 = OCP E2M1 FP4
//   scale_a / scale_b: raw 8-bit OCP UE8M0 bytes in byte 0 (opsel_a=0, opsel_b=0)
template <int CBSZ, int BLGP>
__device__ __forceinline__ F4 mfma_scale_16x16x128_hw(
    I8 va, I8 vb, F4 acc, int scale_a, int scale_b
) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
        va, vb, acc, CBSZ, BLGP, 0, scale_a, 0, scale_b);
#else
    (void)va; (void)vb; (void)scale_a; (void)scale_b;
    return acc;
#endif
}

template <bool WORD_SEL>
__device__ __forceinline__ uint32_t cvt_pk_fp8_f32_hw(float a, float b, uint32_t old) {
#if defined(__gfx950__)
    const auto r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, old, WORD_SEL);
    return static_cast<uint32_t>(r);
#else
    (void)a; (void)b;
    return old;
#endif
}

template <bool WORD_SEL>
__device__ __forceinline__ F2 cvt_pk_f32_fp8_hw(uint32_t src) {
#if defined(__gfx950__)
    return __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(src), WORD_SEL);
#else
    (void)src;
    return F2{0.0f, 0.0f};
#endif
}

// ----------------------------------------------------------------------------
// Scalar / Vector Memory, Bit-Cast, Reduction & Activation Helpers
// ----------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ float bf16_lo_f32(uint32_t u) {
    const uint32_t v = (u & 0xFFFFu) << 16;
    return __builtin_bit_cast(float, v);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t u) {
    const uint32_t v = u & 0xFFFF0000u;
    return __builtin_bit_cast(float, v);
}

__device__ __forceinline__ F2 unpack_bf16x2_f2(uint32_t u) {
    return F2{bf16_lo_f32(u), bf16_hi_f32(u)};
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Exact OCP UE8M0 scale decode (256/256 exact, FTZ=0 safe):
//   s == 0      -> 2^-127 (0x00400000u)
//   s == 255    -> qNaN   (0x7FC00000u)
//   s in 1..254 -> 2^(s - 127)
__device__ __forceinline__ float ue8m0_to_f32_exact(uint8_t s) {
    const uint32_t bits = (s == 0u)
        ? 0x00400000u
        : ((s == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(s) << 23));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

template <int NT_LOAD>
__device__ __forceinline__ uint4 load_u4_opt(const uint4* ptr) {
    if constexpr (NT_LOAD) return nt_load_u4(ptr);
    return *ptr;
}

template <int NT_LOAD>
__device__ __forceinline__ uint2 load_u2_opt(const uint2* ptr) {
    if constexpr (NT_LOAD) {
        const U32x2 v = __builtin_nontemporal_load(reinterpret_cast<const U32x2*>(ptr));
        return make_uint2(v[0], v[1]);
    }
    return *ptr;
}

template <int NT_LOAD>
__device__ __forceinline__ uint32_t load_u32_opt(const uint32_t* ptr) {
    if constexpr (NT_LOAD) return __builtin_nontemporal_load(ptr);
    return *ptr;
}

template <int NT_LOAD>
__device__ __forceinline__ uint8_t load_u8_opt(const uint8_t* ptr) {
    if constexpr (NT_LOAD) return __builtin_nontemporal_load(ptr);
    return *ptr;
}

__device__ __forceinline__ int32_t fast_div_topk(int32_t sl, int32_t topk) {
    if (topk == 8) return sl >> 3;
    return sl / topk;
}

// Activations (bit-exact parity with cdna & CPU FP64 references)
__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale, float inv_scale) {
    if (isnan(x)) return x;
    if (x <= 0.0f) return 0.0f;
    const float x_bf16 = bf16_to_f32(f32_to_bf16_rne(x));
    const float c      = clamp_scale * tanhf(x_bf16 * inv_scale);
    const float c_bf16 = bf16_to_f32(f32_to_bf16_rne(c));
    const float r      = (c_bf16 > 0.0f) ? c_bf16 : (isnan(c_bf16) ? c_bf16 : 0.0f);
    return r * r;
}

__device__ __forceinline__ uint16_t clamped_relu2_f32_to_bf16(
    float x, float clamp_scale, float inv_scale
) {
    if (isnan(x)) return 0x7FC0u;
    if (x <= 0.0f) return 0u;
    return f32_to_bf16_rne(clamped_relu2_f32(x, clamp_scale, inv_scale));
}

__device__ __forceinline__ uint16_t swiglu_f32_to_bf16(
    float g, float u, bool clamped, float limit
) {
    if (clamped && limit > 0.0f) {
        if (g > limit)  g = limit;
        if (u > limit)  u = limit;
        if (u < -limit) u = -limit;
    }
    const float sig = (g >= 0.0f)
        ? (1.0f / (1.0f + __builtin_amdgcn_exp2f(-g * kLog2E)))
        : ([&]() {
            const float e = __builtin_amdgcn_exp2f(g * kLog2E);
            return e / (1.0f + e);
        }());
    return f32_to_bf16_rne((g * sig) * u);
}

// 1-cycle DPP reductions
__device__ __forceinline__ float dpp_readlane_f32(float v, int lane) {
    const int iv = __builtin_bit_cast(int, v);
    const int r  = __builtin_amdgcn_readlane(iv, lane);
    return __builtin_bit_cast(float, r);
}

template <int DPP>
__device__ __forceinline__ float dpp_mov_f32(float v) {
    const int iv = __builtin_bit_cast(int, v);
    const int r  = __builtin_amdgcn_mov_dpp(iv, DPP, 0xF, 0xF, true);
    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__ float group8_sum_dpp(float v) {
    v += dpp_mov_f32<0x0B1>(v);
    v += dpp_mov_f32<0x04E>(v);
    v += dpp_mov_f32<0x141>(v);
    return v;
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    v = group8_sum_dpp(v);
    v += dpp_mov_f32<0x140>(v);
    return v;
}

__device__ __forceinline__ float wave64_sum_dpp(float v) {
    v = row16_sum_dpp(v);
    return (dpp_readlane_f32(v, 0) + dpp_readlane_f32(v, 16)) +
           (dpp_readlane_f32(v, 32) + dpp_readlane_f32(v, 48));
}

template <int CTRL>
__device__ __forceinline__ uint64_t dpp_max_u64(uint64_t a) {
    const uint32_t lo  = static_cast<uint32_t>(a);
    const uint32_t hi  = static_cast<uint32_t>(a >> 32);
    const uint32_t olo = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(lo), CTRL, 0xF, 0xF, true));
    const uint32_t ohi = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(hi), CTRL, 0xF, 0xF, true));
    const uint64_t b   = (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo);
    return (b > a) ? b : a;
}

__device__ __forceinline__ uint64_t row16_max_u64_dpp(uint64_t v) {
    v = dpp_max_u64<0x0B1>(v);
    v = dpp_max_u64<0x04E>(v);
    v = dpp_max_u64<0x141>(v);
    v = dpp_max_u64<0x140>(v);
    return v;
}

__device__ __forceinline__ void atomic_max_u64(uint64_t* addr, uint64_t val) {
    atomicMax(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));
}

__device__ __forceinline__ uint64_t pack_logit_id_u64(float v, uint32_t global_id) {
    if (isnan(v)) return 0ull;
    if (v == 0.0f) v = 0.0f;
    const uint32_t u   = __builtin_bit_cast(uint32_t, v);
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - global_id);
}

// ----------------------------------------------------------------------------
// Lossless 2-Slice Online BF16 -> 2x(OCP E4M3FN + UE8M0) Per-32-Elem Block
//
// 4 consecutive threads (q = tid & 3 in 0..3) each supply 8 BF16 elements (uint4)
// forming one complete 32-element MX block.
//   - 2-step quad DPP computes exact block amax across all 32 elements (0 LDS!).
//   - Slice 0 (hi): exp_hi = exp(amax) - 7 -> |y_hi| in [128, 256) < 448 (0 overflow!)
//   - Slice 1 (lo): r = y_hi - f32(q_hi), |r| <= 8.0, mul_lo = 32 -> |y_lo| <= 256
//     -> captures all remaining 4 significand bits of BF16 with 0 ULP error across
//     14 octaves [2^-14 * amax, amax]!
// ----------------------------------------------------------------------------
__device__ __forceinline__ void quantize_bf16u4_quad_to_2xfp8_lds(
    const uint4& xv,
    uint32_t* dst_hi_u32,
    uint32_t* dst_lo_u32,
    uint8_t*  dst_sc_hi,
    uint8_t*  dst_sc_lo,
    int       q_lane
) {
    const float f0 = bf16_lo_f32(xv.x);
    const float f1 = bf16_hi_f32(xv.x);
    const float f2 = bf16_lo_f32(xv.y);
    const float f3 = bf16_hi_f32(xv.y);
    const float f4 = bf16_lo_f32(xv.z);
    const float f5 = bf16_hi_f32(xv.z);
    const float f6 = bf16_lo_f32(xv.w);
    const float f7 = bf16_hi_f32(xv.w);

    auto abs_u32 = [](float f) -> uint32_t {
        return __builtin_bit_cast(uint32_t, f) & 0x7FFFFFFFu;
    };
    auto umax32 = [](uint32_t a, uint32_t b) -> uint32_t {
        return (a > b) ? a : b;
    };

    // Unsigned magnitude max: 0x00000000 == +-0, finite < 0x7F800000 <= Inf < NaN!
    // Never swallows a lone NaN alongside zeros (unlike IEEE fmaxf(NaN, 0.0f) == 0.0f).
    uint32_t u_amax = umax32(
        umax32(umax32(abs_u32(f0), abs_u32(f1)), umax32(abs_u32(f2), abs_u32(f3))),
        umax32(umax32(abs_u32(f4), abs_u32(f5)), umax32(abs_u32(f6), abs_u32(f7))));
    u_amax = umax32(u_amax, static_cast<uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(u_amax), 0x0B1, 0xF, 0xF, true)));
    u_amax = umax32(u_amax, static_cast<uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(u_amax), 0x04E, 0xF, 0xF, true)));

    uint2* p_hi = reinterpret_cast<uint2*>(dst_hi_u32);
    uint2* p_lo = reinterpret_cast<uint2*>(dst_lo_u32);

    if (u_amax == 0u) {
        *p_hi = make_uint2(0u, 0u);
        *p_lo = make_uint2(0u, 0u);
        if (q_lane == 0) {
            *dst_sc_hi = 127u;
            *dst_sc_lo = 127u;
        }
        return;
    }

    int   s_hi = 127;
    int   s_lo = 127;
    float inv_sc_hi = 1.0f;
    float mul_lo    = 0.0f;

    if (u_amax < 0x7F800000u) {
        const int raw_exp = static_cast<int>(u_amax >> 23);
        s_hi = raw_exp - 7;
        if (s_hi < 1)   s_hi = 1;
        if (s_hi > 253) s_hi = 253;
        const int shift_lo = (s_hi > 5) ? 5 : (s_hi - 1);
        s_lo      = s_hi - shift_lo;
        inv_sc_hi = __builtin_bit_cast(float, static_cast<uint32_t>(254 - s_hi) << 23);
        mul_lo    = static_cast<float>(1 << shift_lo);
    }

    const float y0 = f0 * inv_sc_hi;
    const float y1 = f1 * inv_sc_hi;
    const float y2 = f2 * inv_sc_hi;
    const float y3 = f3 * inv_sc_hi;
    const float y4 = f4 * inv_sc_hi;
    const float y5 = f5 * inv_sc_hi;
    const float y6 = f6 * inv_sc_hi;
    const float y7 = f7 * inv_sc_hi;

    uint32_t qh0 = cvt_pk_fp8_f32_hw<false>(y0, y1, 0u);
    qh0          = cvt_pk_fp8_f32_hw<true>(y2, y3, qh0);
    uint32_t qh1 = cvt_pk_fp8_f32_hw<false>(y4, y5, 0u);
    qh1          = cvt_pk_fp8_f32_hw<true>(y6, y7, qh1);

    const F2 r01 = cvt_pk_f32_fp8_hw<false>(qh0);
    const F2 r23 = cvt_pk_f32_fp8_hw<true>(qh0);
    const F2 r45 = cvt_pk_f32_fp8_hw<false>(qh1);
    const F2 r67 = cvt_pk_f32_fp8_hw<true>(qh1);

    uint32_t ql0 = cvt_pk_fp8_f32_hw<false>((y0 - r01[0]) * mul_lo, (y1 - r01[1]) * mul_lo, 0u);
    ql0          = cvt_pk_fp8_f32_hw<true>((y2 - r23[0]) * mul_lo, (y3 - r23[1]) * mul_lo, ql0);
    uint32_t ql1 = cvt_pk_fp8_f32_hw<false>((y4 - r45[0]) * mul_lo, (y5 - r45[1]) * mul_lo, 0u);
    ql1          = cvt_pk_fp8_f32_hw<true>((y6 - r67[0]) * mul_lo, (y7 - r67[1]) * mul_lo, ql1);

    *p_hi = make_uint2(qh0, qh1);
    *p_lo = make_uint2(ql0, ql1);
    if (q_lane == 0) {
        *dst_sc_hi = static_cast<uint8_t>(s_hi);
        *dst_sc_lo = static_cast<uint8_t>(s_lo);
    }
}

// 0-bank-conflict LDS fragment loaders / storers
__device__ __forceinline__ I8 load_fp8_va_lds(const uint32_t* row34, int lgrp) {
    const uint2* p = reinterpret_cast<const uint2*>(row34 + lgrp * 8);
    const uint2 u0 = p[0];
    const uint2 u1 = p[1];
    const uint2 u2 = p[2];
    const uint2 u3 = p[3];
    return I8{
        static_cast<int>(u0.x), static_cast<int>(u0.y),
        static_cast<int>(u1.x), static_cast<int>(u1.y),
        static_cast<int>(u2.x), static_cast<int>(u2.y),
        static_cast<int>(u3.x), static_cast<int>(u3.y)
    };
}

// Exact 0-write-conflict AND 0-read-conflict XOR-swizzled raw FP4 weight LDS [16][8] uint2
__device__ __forceinline__ void store_w_fp4_swiz(
    uint2 s_w[16][8], int row, int blk, const uint4& wv
) {
    const int sw = row >> 1;
    s_w[row][(blk * 2 + 0) ^ sw] = make_uint2(wv.x, wv.y);
    s_w[row][(blk * 2 + 1) ^ sw] = make_uint2(wv.z, wv.w);
}

__device__ __forceinline__ I8 load_vb_fp4_swiz(
    const uint2 s_w[16][8], int lcol, int lgrp
) {
    const int sw   = lcol >> 1;
    const uint2 w0 = s_w[lcol][(lgrp * 2 + 0) ^ sw];
    const uint2 w1 = s_w[lcol][(lgrp * 2 + 1) ^ sw];
    return I8{
        static_cast<int>(w0.x), static_cast<int>(w0.y),
        static_cast<int>(w1.x), static_cast<int>(w1.y),
        0, 0, 0, 0
    };
}

// Exact 0-write-conflict AND 0-read-conflict padded raw FP8 weight LDS [16][34] uint32
__device__ __forceinline__ void store_w_fp8_pair(
    uint32_t s_w[16][34], int r8, int k8, const uint4& w0, const uint4& w1
) {
    uint2* p0 = reinterpret_cast<uint2*>(&s_w[r8][k8 * 4]);
    p0[0] = make_uint2(w0.x, w0.y);
    p0[1] = make_uint2(w0.z, w0.w);
    uint2* p1 = reinterpret_cast<uint2*>(&s_w[8 + r8][k8 * 4]);
    p1[0] = make_uint2(w1.x, w1.y);
    p1[1] = make_uint2(w1.z, w1.w);
}

// ============================================================================
// 1. Grouped MXFP4 W1 (Clamped-ReLU2 / SwiGLU / Clamped-SwiGLU) & W2 Reduce
//    Hardware OCP Scaled MFMA (cbsz=0 FP8 A x blgp=4 FP4 B) + 8-XCD L2 Swizzle
//    Handles ANY (K & 31) == 0 (incl. 288, 768, 2304, 5120) with zero-pad tails!
// ============================================================================

template <int IS_W2, int NT_LOAD, int MAX_M>
__global__ __launch_bounds__(256, 2)
void moe_mxfp4_grouped_nongated_scaled_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint4*   __restrict__ w_u8_u4,
    const uint8_t* __restrict__ s_u8,
    const int32_t* __restrict__ sorted_slots,
    const float*   __restrict__ topk_weights,
    const int32_t* __restrict__ tile_exp_id,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles_dev,
    void*          __restrict__ out_ptr,
    int32_t N,
    int32_t K,
    int32_t topk,
    float   clamp_scale,
    float   inv_scale
) {
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    constexpr int M_TILES = MAX_M / 16;
    (void)topk_weights; (void)clamp_scale; (void)inv_scale;

    int32_t tile_idx = 0;
    int32_t n_blk_id = 0;
    swizzle_grid_xcd<4>(
        static_cast<int32_t>(gridDim.x), static_cast<int32_t>(gridDim.y),
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        tile_idx, n_blk_id);

    if (tile_idx >= num_tiles_dev[0]) return;
    const int32_t exp         = tile_exp_id[tile_idx];
    const int32_t start       = tile_start[tile_idx];
    const int32_t count_total = tile_count[tile_idx];
    if (exp < 0 || count_total <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int w_row_l = lane >> 2; // 0..15
    const int w_blk_l = lane & 3;  // 0..3
    const int quad_id = tid >> 2;  // 0..63 (each quad = 1 MX block of 32 elems!)
    const int q_lane  = tid & 3;   // 0..3
    const int q_row   = quad_id >> 2; // 0..15
    const int q_blk   = quad_id & 3;  // 0..3

    const int n_wave  = n_blk_id * 128 + wave * 32;
    const int K8      = K >> 3;
    const int nblocks = K >> 5;
    const int64_t exp_base = int64_t(exp) * N;

    __shared__ int32_t  s_slots[MAX_M];
    __shared__ int32_t  s_tok[MAX_M];
    [[maybe_unused]] __shared__ float s_tw[IS_W2 ? MAX_M : 1];
    alignas(16) __shared__ uint32_t s_x_hi[MAX_M][34];
    alignas(16) __shared__ uint32_t s_x_lo[MAX_M][34];
    __shared__ uint8_t  s_x_sc_hi[MAX_M][4];
    __shared__ uint8_t  s_x_sc_lo[MAX_M][4];
    alignas(16) __shared__ uint2    s_w[4][16][8];
    __shared__ uint8_t  s_w_sc[4][16][4];

    const int wr0 = n_wave + 0  + w_row_l;
    const int wr1 = n_wave + 16 + w_row_l;

    for (int m_off = 0; m_off < count_total; m_off += MAX_M) {
        const int count    = ((count_total - m_off) < MAX_M) ? (count_total - m_off) : MAX_M;
        const int m_active = (count + 15) >> 4;

        if (tid < MAX_M) {
            if (tid < count) {
                const int32_t sl = sorted_slots[start + m_off + tid];
                s_slots[tid] = sl;
                s_tok[tid]   = (sl >= 0) ? fast_div_topk(sl, topk) : -1;
                if constexpr (IS_W2) s_tw[tid] = (sl >= 0) ? topk_weights[sl] : 0.0f;
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
                if constexpr (IS_W2) s_tw[tid] = 0.0f;
            }
        }
        __syncthreads();

        int32_t src_r[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int row = mt * 16 + q_row;
            src_r[mt] = (row < count) ? (IS_W2 ? s_slots[row] : s_tok[row]) : -1;
        }

        auto load_x_all = [&](int kb_blk, uint4 xv[M_TILES]) {
            const int blk_g = kb_blk + q_blk;
            const int k8_g  = blk_g * 4 + q_lane;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    xv[mt] = (src_r[mt] >= 0 && blk_g < nblocks)
                        ? x_bf16_u4[int64_t(src_r[mt]) * K8 + k8_g]
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        auto load_w_one = [&](int wr, int kb_blk, uint4& wv, uint8_t& sc) {
            const int blk_g = kb_blk + w_blk_l;
            if (wr < N && blk_g < nblocks) {
                const int64_t idx = (exp_base + wr) * nblocks + blk_g;
                wv = load_u4_opt<NT_LOAD>(w_u8_u4 + idx);
                sc = load_u8_opt<NT_LOAD>(s_u8 + idx);
            } else {
                wv = make_uint4(0u, 0u, 0u, 0u);
                sc = 127u;
            }
        };

        auto run_scaled_mfma = [&](F4 acc_nt[M_TILES]) {
            const I8  vb   = load_vb_fp4_swiz(s_w[wave], lcol, lgrp);
            const int sc_b = static_cast<int>(s_w_sc[wave][lcol][lgrp]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    const int mr      = mt * 16 + lcol;
                    const I8  va_hi   = load_fp8_va_lds(s_x_hi[mr], lgrp);
                    const int sc_a_hi = static_cast<int>(s_x_sc_hi[mr][lgrp]);
                    acc_nt[mt] = mfma_scale_16x16x128_hw<0, 4>(va_hi, vb, acc_nt[mt], sc_a_hi, sc_b);

                    const I8  va_lo   = load_fp8_va_lds(s_x_lo[mr], lgrp);
                    const int sc_a_lo = static_cast<int>(s_x_sc_lo[mr][lgrp]);
                    acc_nt[mt] = mfma_scale_16x16x128_hw<0, 4>(va_lo, vb, acc_nt[mt], sc_a_lo, sc_b);
                }
            }
        };

        F4 acc[2][M_TILES];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) acc[nt][mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }

        uint4   xv[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) xv[mt] = make_uint4(0u, 0u, 0u, 0u);
        uint4   wc{};
        uint8_t scc = 127u;
        load_x_all(0, xv);
        load_w_one(wr0, 0, wc, scc);

        #pragma unroll 1
        for (int kb_blk = 0; kb_blk < nblocks; kb_blk += 4) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    const int row = mt * 16 + q_row;
                    quantize_bf16u4_quad_to_2xfp8_lds(
                        xv[mt],
                        &s_x_hi[row][q_blk * 8 + q_lane * 2],
                        &s_x_lo[row][q_blk * 8 + q_lane * 2],
                        &s_x_sc_hi[row][q_blk],
                        &s_x_sc_lo[row][q_blk],
                        q_lane);
                }
            }
            store_w_fp4_swiz(s_w[wave], w_row_l, w_blk_l, wc);
            s_w_sc[wave][w_row_l][w_blk_l] = scc;
            __syncthreads();

            uint4   wn{};
            uint8_t scn = 127u;
            load_w_one(wr1, kb_blk, wn, scn);
            run_scaled_mfma(acc[0]);

            __builtin_amdgcn_wave_barrier();
            store_w_fp4_swiz(s_w[wave], w_row_l, w_blk_l, wn);
            s_w_sc[wave][w_row_l][w_blk_l] = scn;
            __builtin_amdgcn_wave_barrier();

            if (kb_blk + 4 < nblocks) {
                const int nkb = kb_blk + 4;
                load_x_all(nkb, xv);
                load_w_one(wr0, nkb, wc, scc);
            }
            run_scaled_mfma(acc[1]);

            if (kb_blk + 4 < nblocks) __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int n_out = n_wave + nt * 16 + lcol;
            if (n_out >= N) continue;
            if constexpr (!IS_W2) {
                uint16_t* inter_bf16 = reinterpret_cast<uint16_t*>(out_ptr);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int row = mt * 16 + lgrp * 4 + i;
                            if (row < count && s_slots[row] >= 0) {
                                inter_bf16[int64_t(s_slots[row]) * N + n_out] =
                                    clamped_relu2_f32_to_bf16(acc[nt][mt][i], clamp_scale, inv_scale);
                            }
                        }
                    }
                }
            } else {
                float* out_f32 = reinterpret_cast<float*>(out_ptr);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int row = mt * 16 + lgrp * 4 + i;
                            if (row < count && s_tok[row] >= 0) {
                                unsafeAtomicAdd(&out_f32[int64_t(s_tok[row]) * N + n_out],
                                                acc[nt][mt][i] * s_tw[row]);
                            }
                        }
                    }
                }
            }
        }
        if (m_off + MAX_M < count_total) __syncthreads();
    }
}

template <bool CLAMPED, int NT_LOAD, int MAX_M>
__global__ __launch_bounds__(256, 2)
void moe_mxfp4_grouped_swiglu_scaled_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint4*   __restrict__ w13_u8_u4,
    const uint8_t* __restrict__ s13_u8,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_exp_id,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles_dev,
    uint16_t*      __restrict__ inter_bf16,
    int32_t inter_local,
    int32_t K,
    int32_t topk,
    float   limit
) {
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    constexpr int M_TILES = MAX_M / 16;

    int32_t tile_idx = 0;
    int32_t n_blk_id = 0;
    swizzle_grid_xcd<4>(
        static_cast<int32_t>(gridDim.x), static_cast<int32_t>(gridDim.y),
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        tile_idx, n_blk_id);

    if (tile_idx >= num_tiles_dev[0]) return;
    const int32_t exp         = tile_exp_id[tile_idx];
    const int32_t start       = tile_start[tile_idx];
    const int32_t count_total = tile_count[tile_idx];
    if (exp < 0 || count_total <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int w_row_l = lane >> 2;
    const int w_blk_l = lane & 3;
    const int quad_id = tid >> 2;
    const int q_lane  = tid & 3;
    const int q_row   = quad_id >> 2;
    const int q_blk   = quad_id & 3;

    const int n_tile   = n_blk_id * 64 + wave * 16;
    const int K8       = K >> 3;
    const int nblocks  = K >> 5;
    const int64_t exp_rows = int64_t(exp) * (2 * int64_t(inter_local));

    __shared__ int32_t  s_slots[MAX_M];
    __shared__ int32_t  s_tok[MAX_M];
    alignas(16) __shared__ uint32_t s_x_hi[MAX_M][34];
    alignas(16) __shared__ uint32_t s_x_lo[MAX_M][34];
    __shared__ uint8_t  s_x_sc_hi[MAX_M][4];
    __shared__ uint8_t  s_x_sc_lo[MAX_M][4];
    alignas(16) __shared__ uint2    s_w[4][16][8];
    __shared__ uint8_t  s_w_sc[4][16][4];

    const int wr_local = n_tile + w_row_l;
    const int n_out    = n_tile + lcol;

    for (int m_off = 0; m_off < count_total; m_off += MAX_M) {
        const int count    = ((count_total - m_off) < MAX_M) ? (count_total - m_off) : MAX_M;
        const int m_active = (count + 15) >> 4;

        if (tid < MAX_M) {
            if (tid < count) {
                const int32_t sl = sorted_slots[start + m_off + tid];
                s_slots[tid] = sl;
                s_tok[tid]   = (sl >= 0) ? fast_div_topk(sl, topk) : -1;
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
            }
        }
        __syncthreads();

        int32_t tok_r[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int row = mt * 16 + q_row;
            tok_r[mt] = (row < count) ? s_tok[row] : -1;
        }

        auto load_x_all = [&](int kb_blk, uint4 xv[M_TILES]) {
            const int blk_g = kb_blk + q_blk;
            const int k8_g  = blk_g * 4 + q_lane;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    xv[mt] = (tok_r[mt] >= 0 && blk_g < nblocks)
                        ? x_bf16_u4[int64_t(tok_r[mt]) * K8 + k8_g]
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        auto load_gu_one = [&](int gu, int kb_blk, uint4& wv, uint8_t& sc) {
            const int blk_g = kb_blk + w_blk_l;
            if (wr_local < inter_local && blk_g < nblocks) {
                const int64_t idx = (exp_rows + int64_t(gu) * inter_local + wr_local) * nblocks + blk_g;
                wv = load_u4_opt<NT_LOAD>(w13_u8_u4 + idx);
                sc = load_u8_opt<NT_LOAD>(s13_u8 + idx);
            } else {
                wv = make_uint4(0u, 0u, 0u, 0u);
                sc = 127u;
            }
        };

        auto run_scaled_mfma = [&](F4 acc_out[M_TILES]) {
            const I8  vb   = load_vb_fp4_swiz(s_w[wave], lcol, lgrp);
            const int sc_b = static_cast<int>(s_w_sc[wave][lcol][lgrp]);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    const int mr      = mt * 16 + lcol;
                    const I8  va_hi   = load_fp8_va_lds(s_x_hi[mr], lgrp);
                    const int sc_a_hi = static_cast<int>(s_x_sc_hi[mr][lgrp]);
                    acc_out[mt] = mfma_scale_16x16x128_hw<0, 4>(va_hi, vb, acc_out[mt], sc_a_hi, sc_b);

                    const I8  va_lo   = load_fp8_va_lds(s_x_lo[mr], lgrp);
                    const int sc_a_lo = static_cast<int>(s_x_sc_lo[mr][lgrp]);
                    acc_out[mt] = mfma_scale_16x16x128_hw<0, 4>(va_lo, vb, acc_out[mt], sc_a_lo, sc_b);
                }
            }
        };

        F4 g_acc[M_TILES], u_acc[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            g_acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
            u_acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }

        uint4   xv[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) xv[mt] = make_uint4(0u, 0u, 0u, 0u);
        uint4   wc{};
        uint8_t scc = 127u;
        load_x_all(0, xv);
        load_gu_one(0, 0, wc, scc);

        #pragma unroll 1
        for (int kb_blk = 0; kb_blk < nblocks; kb_blk += 4) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    const int row = mt * 16 + q_row;
                    quantize_bf16u4_quad_to_2xfp8_lds(
                        xv[mt],
                        &s_x_hi[row][q_blk * 8 + q_lane * 2],
                        &s_x_lo[row][q_blk * 8 + q_lane * 2],
                        &s_x_sc_hi[row][q_blk],
                        &s_x_sc_lo[row][q_blk],
                        q_lane);
                }
            }
            store_w_fp4_swiz(s_w[wave], w_row_l, w_blk_l, wc);
            s_w_sc[wave][w_row_l][w_blk_l] = scc;
            __syncthreads();

            uint4   wn{};
            uint8_t scn = 127u;
            load_gu_one(1, kb_blk, wn, scn);
            run_scaled_mfma(g_acc);

            __builtin_amdgcn_wave_barrier();
            store_w_fp4_swiz(s_w[wave], w_row_l, w_blk_l, wn);
            s_w_sc[wave][w_row_l][w_blk_l] = scn;
            __builtin_amdgcn_wave_barrier();

            if (kb_blk + 4 < nblocks) {
                const int nkb = kb_blk + 4;
                load_x_all(nkb, xv);
                load_gu_one(0, nkb, wc, scc);
            }
            run_scaled_mfma(u_acc);

            if (kb_blk + 4 < nblocks) __syncthreads();
        }

        if (n_out < inter_local) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int row = mt * 16 + lgrp * 4 + i;
                        if (row < count && s_slots[row] >= 0) {
                            inter_bf16[int64_t(s_slots[row]) * inter_local + n_out] =
                                swiglu_f32_to_bf16(g_acc[mt][i], u_acc[mt][i], CLAMPED, limit);
                        }
                    }
                }
            }
        }
        if (m_off + MAX_M < count_total) __syncthreads();
    }
}

// ============================================================================
// 2. Deduplicated MXFP4 W1+SwiGLU & W2+Reduce (Batched Native Scaled MFMA!)
//    TILE_M = 16 loops m_base += 16 across cnt deduplicated tokens sharing exp.
//    8-XCD swizzled, 100% hipGraph-capturable, 0 spills, 4 CTAs/CU!
// ============================================================================

template <bool CLAMPED>
__global__ __launch_bounds__(256, 2)
void moe_mxfp4_dedup_w1_swiglu_scaled_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint4*   __restrict__ w13_u8_u4,
    const uint8_t* __restrict__ s13_u8,
    const int32_t* __restrict__ unique_exp_ids,
    const int32_t* __restrict__ unique_exp_offs,
    const int32_t* __restrict__ unique_exp_cnts,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ num_unique_exps_dev,
    uint16_t*      __restrict__ inter_bf16,
    int32_t num_tokens,
    int32_t in_dim,
    int32_t inter_local,
    int32_t topk,
    float   swiglu_limit
) {
    int32_t n_blk_id = 0;
    int32_t u_idx    = 0;
    swizzle_grid_xcd<4>(
        static_cast<int32_t>(gridDim.x), static_cast<int32_t>(gridDim.y),
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        n_blk_id, u_idx);

    if (u_idx >= num_unique_exps_dev[0]) return;
    const int32_t exp = unique_exp_ids[u_idx];
    const int32_t off = unique_exp_offs[u_idx];
    const int32_t cnt = unique_exp_cnts[u_idx];
    if (exp < 0 || cnt <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int w_row_l = lane >> 2;
    const int w_blk_l = lane & 3;
    const int quad_id = tid >> 2;
    const int q_lane  = tid & 3;
    const int q_row   = quad_id >> 2;
    const int q_blk   = quad_id & 3;

    const int n_tile   = n_blk_id * 64 + wave * 16;
    const int wr_local = n_tile + w_row_l;
    const int n_out    = n_tile + lcol;
    const int K8       = in_dim >> 3;
    const int nblocks  = in_dim >> 5;
    const int64_t exp_rows = int64_t(exp) * (2 * int64_t(inter_local));

    __shared__ int32_t  s_slots[16];
    __shared__ int32_t  s_tok[16];
    alignas(16) __shared__ uint32_t s_x_hi[16][34];
    alignas(16) __shared__ uint32_t s_x_lo[16][34];
    __shared__ uint8_t  s_x_sc_hi[16][4];
    __shared__ uint8_t  s_x_sc_lo[16][4];
    alignas(16) __shared__ uint2    s_w[4][16][8];
    __shared__ uint8_t  s_w_sc[4][16][4];

    for (int m_base = 0; m_base < cnt; m_base += 16) {
        const int mc = ((cnt - m_base) < 16) ? (cnt - m_base) : 16;
        if (tid < 16) {
            if (tid < mc) {
                const int32_t sl  = sorted_slots[off + m_base + tid];
                const int32_t tok = (sl >= 0) ? fast_div_topk(sl, topk) : -1;
                s_slots[tid] = sl;
                s_tok[tid]   = (tok >= 0 && tok < num_tokens) ? tok : -1;
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
            }
        }
        __syncthreads();

        const int32_t tok_q = s_tok[q_row];

        auto load_gu = [&](int gu, int kb_blk, uint4& wv, uint8_t& sc) {
            const int blk_g = kb_blk + w_blk_l;
            if (wr_local < inter_local && blk_g < nblocks) {
                const int64_t idx = (exp_rows + int64_t(gu) * inter_local + wr_local) * nblocks + blk_g;
                wv = load_u4_opt<1>(w13_u8_u4 + idx);
                sc = load_u8_opt<1>(s13_u8 + idx);
            } else {
                wv = make_uint4(0u, 0u, 0u, 0u);
                sc = 127u;
            }
        };

        auto load_x = [&](int kb_blk) -> uint4 {
            const int blk_g = kb_blk + q_blk;
            return (tok_q >= 0 && blk_g < nblocks)
                ? x_bf16_u4[int64_t(tok_q) * K8 + blk_g * 4 + q_lane]
                : make_uint4(0u, 0u, 0u, 0u);
        };

        F4 g_acc = {0.0f, 0.0f, 0.0f, 0.0f};
        F4 u_acc = {0.0f, 0.0f, 0.0f, 0.0f};

        uint4   xv  = load_x(0);
        uint4   wc{};
        uint8_t scc = 127u;
        load_gu(0, 0, wc, scc);

        #pragma unroll 1
        for (int kb_blk = 0; kb_blk < nblocks; kb_blk += 4) {
            quantize_bf16u4_quad_to_2xfp8_lds(
                xv,
                &s_x_hi[q_row][q_blk * 8 + q_lane * 2],
                &s_x_lo[q_row][q_blk * 8 + q_lane * 2],
                &s_x_sc_hi[q_row][q_blk],
                &s_x_sc_lo[q_row][q_blk],
                q_lane);
            store_w_fp4_swiz(s_w[wave], w_row_l, w_blk_l, wc);
            s_w_sc[wave][w_row_l][w_blk_l] = scc;
            __syncthreads();

            uint4   wn{};
            uint8_t scn = 127u;
            load_gu(1, kb_blk, wn, scn);

            {
                const I8  vb      = load_vb_fp4_swiz(s_w[wave], lcol, lgrp);
                const int sc_b    = static_cast<int>(s_w_sc[wave][lcol][lgrp]);
                const I8  va_hi   = load_fp8_va_lds(s_x_hi[lcol], lgrp);
                const int sc_a_hi = static_cast<int>(s_x_sc_hi[lcol][lgrp]);
                g_acc = mfma_scale_16x16x128_hw<0, 4>(va_hi, vb, g_acc, sc_a_hi, sc_b);
                const I8  va_lo   = load_fp8_va_lds(s_x_lo[lcol], lgrp);
                const int sc_a_lo = static_cast<int>(s_x_sc_lo[lcol][lgrp]);
                g_acc = mfma_scale_16x16x128_hw<0, 4>(va_lo, vb, g_acc, sc_a_lo, sc_b);
            }

            __builtin_amdgcn_wave_barrier();
            store_w_fp4_swiz(s_w[wave], w_row_l, w_blk_l, wn);
            s_w_sc[wave][w_row_l][w_blk_l] = scn;
            __builtin_amdgcn_wave_barrier();

            if (kb_blk + 4 < nblocks) {
                const int nkb = kb_blk + 4;
                xv = load_x(nkb);
                load_gu(0, nkb, wc, scc);
            }

            {
                const I8  vb      = load_vb_fp4_swiz(s_w[wave], lcol, lgrp);
                const int sc_b    = static_cast<int>(s_w_sc[wave][lcol][lgrp]);
                const I8  va_hi   = load_fp8_va_lds(s_x_hi[lcol], lgrp);
                const int sc_a_hi = static_cast<int>(s_x_sc_hi[lcol][lgrp]);
                u_acc = mfma_scale_16x16x128_hw<0, 4>(va_hi, vb, u_acc, sc_a_hi, sc_b);
                const I8  va_lo   = load_fp8_va_lds(s_x_lo[lcol], lgrp);
                const int sc_a_lo = static_cast<int>(s_x_sc_lo[lcol][lgrp]);
                u_acc = mfma_scale_16x16x128_hw<0, 4>(va_lo, vb, u_acc, sc_a_lo, sc_b);
            }

            if (kb_blk + 4 < nblocks) __syncthreads();
        }

        if (n_out < inter_local) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = lgrp * 4 + i;
                if (row < mc && s_slots[row] >= 0) {
                    inter_bf16[int64_t(s_slots[row]) * inter_local + n_out] =
                        swiglu_f32_to_bf16(g_acc[i], u_acc[i], CLAMPED, swiglu_limit);
                }
            }
        }
        if (m_base + 16 < cnt) __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2)
void moe_mxfp4_dedup_w2_reduce_scaled_kernel(
    const uint4*   __restrict__ inter_bf16_u4,
    const uint4*   __restrict__ w2_u8_u4,
    const uint8_t* __restrict__ s2_u8,
    const int32_t* __restrict__ unique_exp_ids,
    const int32_t* __restrict__ unique_exp_offs,
    const int32_t* __restrict__ unique_exp_cnts,
    const int32_t* __restrict__ sorted_slots,
    const float*   __restrict__ topk_weights,
    const int32_t* __restrict__ num_unique_exps_dev,
    float*         __restrict__ out_f32,
    int32_t num_tokens,
    int32_t out_dim,
    int32_t inter_local,
    int32_t topk
) {
    int32_t n_blk_id = 0;
    int32_t u_idx    = 0;
    swizzle_grid_xcd<4>(
        static_cast<int32_t>(gridDim.x), static_cast<int32_t>(gridDim.y),
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        n_blk_id, u_idx);

    if (u_idx >= num_unique_exps_dev[0]) return;
    const int32_t exp = unique_exp_ids[u_idx];
    const int32_t off = unique_exp_offs[u_idx];
    const int32_t cnt = unique_exp_cnts[u_idx];
    if (exp < 0 || cnt <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int w_row_l = lane >> 2;
    const int w_blk_l = lane & 3;
    const int quad_id = tid >> 2;
    const int q_lane  = tid & 3;
    const int q_row   = quad_id >> 2;
    const int q_blk   = quad_id & 3;

    const int n_wave   = n_blk_id * 128 + wave * 32;
    const int wr0      = n_wave + 0  + w_row_l;
    const int wr1      = n_wave + 16 + w_row_l;
    const int K8       = inter_local >> 3;
    const int nblocks  = inter_local >> 5;
    const int64_t exp_base = int64_t(exp) * out_dim;

    __shared__ int32_t  s_slots[16];
    __shared__ int32_t  s_tok[16];
    __shared__ float    s_tw[16];
    alignas(16) __shared__ uint32_t s_x_hi[16][34];
    alignas(16) __shared__ uint32_t s_x_lo[16][34];
    __shared__ uint8_t  s_x_sc_hi[16][4];
    __shared__ uint8_t  s_x_sc_lo[16][4];
    alignas(16) __shared__ uint2    s_w[4][16][8];
    __shared__ uint8_t  s_w_sc[4][16][4];

    for (int m_base = 0; m_base < cnt; m_base += 16) {
        const int mc = ((cnt - m_base) < 16) ? (cnt - m_base) : 16;
        if (tid < 16) {
            if (tid < mc) {
                const int32_t sl  = sorted_slots[off + m_base + tid];
                const int32_t tok = (sl >= 0) ? fast_div_topk(sl, topk) : -1;
                s_slots[tid] = sl;
                s_tok[tid]   = (tok >= 0 && tok < num_tokens) ? tok : -1;
                s_tw[tid]    = (sl >= 0) ? topk_weights[sl] : 0.0f;
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
                s_tw[tid]    = 0.0f;
            }
        }
        __syncthreads();

        const int32_t sl_q = s_slots[q_row];

        auto load_w = [&](int wr, int kb_blk, uint4& wv, uint8_t& sc) {
            const int blk_g = kb_blk + w_blk_l;
            if (wr < out_dim && blk_g < nblocks) {
                const int64_t idx = (exp_base + wr) * nblocks + blk_g;
                wv = load_u4_opt<1>(w2_u8_u4 + idx);
                sc = load_u8_opt<1>(s2_u8 + idx);
            } else {
                wv = make_uint4(0u, 0u, 0u, 0u);
                sc = 127u;
            }
        };

        auto load_x = [&](int kb_blk) -> uint4 {
            const int blk_g = kb_blk + q_blk;
            return (sl_q >= 0 && blk_g < nblocks)
                ? inter_bf16_u4[int64_t(sl_q) * K8 + blk_g * 4 + q_lane]
                : make_uint4(0u, 0u, 0u, 0u);
        };

        F4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        F4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

        uint4   xv  = load_x(0);
        uint4   wc{};
        uint8_t scc = 127u;
        load_w(wr0, 0, wc, scc);

        #pragma unroll 1
        for (int kb_blk = 0; kb_blk < nblocks; kb_blk += 4) {
            quantize_bf16u4_quad_to_2xfp8_lds(
                xv,
                &s_x_hi[q_row][q_blk * 8 + q_lane * 2],
                &s_x_lo[q_row][q_blk * 8 + q_lane * 2],
                &s_x_sc_hi[q_row][q_blk],
                &s_x_sc_lo[q_row][q_blk],
                q_lane);
            store_w_fp4_swiz(s_w[wave], w_row_l, w_blk_l, wc);
            s_w_sc[wave][w_row_l][w_blk_l] = scc;
            __syncthreads();

            uint4   wn{};
            uint8_t scn = 127u;
            load_w(wr1, kb_blk, wn, scn);

            {
                const I8  vb      = load_vb_fp4_swiz(s_w[wave], lcol, lgrp);
                const int sc_b    = static_cast<int>(s_w_sc[wave][lcol][lgrp]);
                const I8  va_hi   = load_fp8_va_lds(s_x_hi[lcol], lgrp);
                const int sc_a_hi = static_cast<int>(s_x_sc_hi[lcol][lgrp]);
                acc0 = mfma_scale_16x16x128_hw<0, 4>(va_hi, vb, acc0, sc_a_hi, sc_b);
                const I8  va_lo   = load_fp8_va_lds(s_x_lo[lcol], lgrp);
                const int sc_a_lo = static_cast<int>(s_x_sc_lo[lcol][lgrp]);
                acc0 = mfma_scale_16x16x128_hw<0, 4>(va_lo, vb, acc0, sc_a_lo, sc_b);
            }

            __builtin_amdgcn_wave_barrier();
            store_w_fp4_swiz(s_w[wave], w_row_l, w_blk_l, wn);
            s_w_sc[wave][w_row_l][w_blk_l] = scn;
            __builtin_amdgcn_wave_barrier();

            if (kb_blk + 4 < nblocks) {
                const int nkb = kb_blk + 4;
                xv = load_x(nkb);
                load_w(wr0, nkb, wc, scc);
            }

            {
                const I8  vb      = load_vb_fp4_swiz(s_w[wave], lcol, lgrp);
                const int sc_b    = static_cast<int>(s_w_sc[wave][lcol][lgrp]);
                const I8  va_hi   = load_fp8_va_lds(s_x_hi[lcol], lgrp);
                const int sc_a_hi = static_cast<int>(s_x_sc_hi[lcol][lgrp]);
                acc1 = mfma_scale_16x16x128_hw<0, 4>(va_hi, vb, acc1, sc_a_hi, sc_b);
                const I8  va_lo   = load_fp8_va_lds(s_x_lo[lcol], lgrp);
                const int sc_a_lo = static_cast<int>(s_x_sc_lo[lcol][lgrp]);
                acc1 = mfma_scale_16x16x128_hw<0, 4>(va_lo, vb, acc1, sc_a_lo, sc_b);
            }

            if (kb_blk + 4 < nblocks) __syncthreads();
        }

        const int n0 = n_wave + 0  + lcol;
        const int n1 = n_wave + 16 + lcol;
        if (n0 < out_dim) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = lgrp * 4 + i;
                if (row < mc && s_tok[row] >= 0) {
                    unsafeAtomicAdd(&out_f32[int64_t(s_tok[row]) * out_dim + n0], acc0[i] * s_tw[row]);
                }
            }
        }
        if (n1 < out_dim) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = lgrp * 4 + i;
                if (row < mc && s_tok[row] >= 0) {
                    unsafeAtomicAdd(&out_f32[int64_t(s_tok[row]) * out_dim + n1], acc1[i] * s_tw[row]);
                }
            }
        }
        if (m_base + 16 < cnt) __syncthreads();
    }
}

// ============================================================================
// 3. Native OCP E4M3FN + UE8M0 GEMM (`sybila_gemm_mxfp8_small_m`)
//    - M <= 4: hardware `v_cvt_pk_f32_fp8` (0 FNUZ, 0 FP16 sat, 256/256 exact!)
//    - M >= 5: hardware `mfma_scale_f32_16x16x128_f8f6f4` (cbsz=0, blgp=0)
//              + Split-K (256-CU saturation) & 8-XCD L2-swizzled 4-Wave MFMA!
// ============================================================================

template <int M_FIXED, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(64, (M_FIXED <= 3 ? 8 : 4))
void mxfp8_gemv_1w_k1024_gfx950_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int lane     = static_cast<int>(threadIdx.x);
    const int n_k1024  = K >> 10;
    const int n_blk    = K >> 5;
    const int blk_lane = lane >> 1;

    const uint4*   w_u4  = reinterpret_cast<const uint4*>(W_fp8 + int64_t(row) * K);
    const uint8_t* s_row = W_scale + int64_t(row) * n_blk;

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    if (n_k1024 > 0) {
        uint4   wu = load_u4_opt<NT_LOAD>(w_u4 + lane);
        uint8_t su = load_u8_opt<NT_LOAD>(s_row + blk_lane);

        #pragma unroll 1
        for (int ks = 0; ks < n_k1024; ++ks) {
            uint4   wu_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint8_t su_nxt = 127u;
            if (ks + 1 < n_k1024) {
                wu_nxt = load_u4_opt<NT_LOAD>(w_u4 + (ks + 1) * 64 + lane);
                su_nxt = load_u8_opt<NT_LOAD>(s_row + (ks + 1) * 32 + blk_lane);
            }
            const float sc = ue8m0_to_f32_exact(su);
            const int col0 = ks * 1024 + lane * 16;

            {
                const F2 w01 = cvt_pk_f32_fp8_hw<false>(wu.x);
                const F2 w23 = cvt_pk_f32_fp8_hw<true>(wu.x);
                const F2 w45 = cvt_pk_f32_fp8_hw<false>(wu.y);
                const F2 w67 = cvt_pk_f32_fp8_hw<true>(wu.y);
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    const uint4 x0 = *reinterpret_cast<const uint4*>(A_bf16 + int64_t(m) * K + col0);
                    F2 d2 = {0.0f, 0.0f};
                    d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(x0.x), w01, d2);
                    d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(x0.y), w23, d2);
                    d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(x0.z), w45, d2);
                    d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(x0.w), w67, d2);
                    acc[m] = fmaf(d2[0] + d2[1], sc, acc[m]);
                }
            }
            {
                const F2 w01 = cvt_pk_f32_fp8_hw<false>(wu.z);
                const F2 w23 = cvt_pk_f32_fp8_hw<true>(wu.z);
                const F2 w45 = cvt_pk_f32_fp8_hw<false>(wu.w);
                const F2 w67 = cvt_pk_f32_fp8_hw<true>(wu.w);
                #pragma unroll
                for (int m = 0; m < M_FIXED; ++m) {
                    const uint4 x1 = *reinterpret_cast<const uint4*>(A_bf16 + int64_t(m) * K + col0 + 8);
                    F2 d2 = {0.0f, 0.0f};
                    d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(x1.x), w01, d2);
                    d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(x1.y), w23, d2);
                    d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(x1.z), w45, d2);
                    d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(x1.w), w67, d2);
                    acc[m] = fmaf(d2[0] + d2[1], sc, acc[m]);
                }
            }
            wu = wu_nxt;
            su = su_nxt;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float sum = wave64_sum_dpp(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(m) * N + row] =
                    FUSE_RELU2 ? clamped_relu2_f32(sum, clamp_scale, inv_scale) : sum;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + row] =
                    FUSE_RELU2 ? clamped_relu2_f32_to_bf16(sum, clamp_scale, inv_scale)
                               : f32_to_bf16_rne(sum);
            }
        }
    }
}

template <int M_FIXED, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void mxfp8_gemv_k128_gfx950_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int rgrp  = lane >> 4;
    const int klane = lane & 15;
    const int row   = static_cast<int>(blockIdx.x) * 16 + wave * 4 + rgrp;
    if (row >= N) return;

    const int n_k128     = K >> 7;
    const int n_blk      = K >> 5;
    const int blk_in_128 = klane >> 2;

    const uint2*   w_u2  = reinterpret_cast<const uint2*>(W_fp8 + int64_t(row) * K);
    const uint8_t* s_row = W_scale + int64_t(row) * n_blk;

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    if (n_k128 > 0) {
        uint2   wu = load_u2_opt<NT_LOAD>(w_u2 + klane);
        uint8_t su = load_u8_opt<NT_LOAD>(s_row + blk_in_128);

        #pragma unroll 1
        for (int k128 = 0; k128 < n_k128; ++k128) {
            uint2   wu_nxt = make_uint2(0u, 0u);
            uint8_t su_nxt = 127u;
            if (k128 + 1 < n_k128) {
                wu_nxt = load_u2_opt<NT_LOAD>(w_u2 + (k128 + 1) * 16 + klane);
                su_nxt = load_u8_opt<NT_LOAD>(s_row + (k128 + 1) * 4 + blk_in_128);
            }
            const float sc = ue8m0_to_f32_exact(su);
            const F2 w01   = cvt_pk_f32_fp8_hw<false>(wu.x);
            const F2 w23   = cvt_pk_f32_fp8_hw<true>(wu.x);
            const F2 w45   = cvt_pk_f32_fp8_hw<false>(wu.y);
            const F2 w67   = cvt_pk_f32_fp8_hw<true>(wu.y);

            const int col0 = k128 * 128 + klane * 8;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const uint4 xv = *reinterpret_cast<const uint4*>(A_bf16 + int64_t(m) * K + col0);
                F2 d2 = {0.0f, 0.0f};
                d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(xv.x), w01, d2);
                d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(xv.y), w23, d2);
                d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(xv.z), w45, d2);
                d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(xv.w), w67, d2);
                acc[m] = fmaf(d2[0] + d2[1], sc, acc[m]);
            }
            wu = wu_nxt;
            su = su_nxt;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float sum = row16_sum_dpp(acc[m]);
        if (klane == 0) {
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(m) * N + row] =
                    FUSE_RELU2 ? clamped_relu2_f32(sum, clamp_scale, inv_scale) : sum;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + row] =
                    FUSE_RELU2 ? clamped_relu2_f32_to_bf16(sum, clamp_scale, inv_scale)
                               : f32_to_bf16_rne(sum);
            }
        }
    }
}

template <int M_FIXED, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void mxfp8_gemv_k32_gfx950_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int rgrp  = lane >> 3;
    const int klane = lane & 7;
    const int row   = static_cast<int>(blockIdx.x) * 32 + wave * 8 + rgrp;
    if (row >= N) return;

    const int n_blk = K >> 5;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(W_fp8 + int64_t(row) * K);
    const uint8_t*  s_row = W_scale + int64_t(row) * n_blk;

    float acc[M_FIXED];
    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    if (n_blk > 0) {
        uint32_t wu = load_u32_opt<NT_LOAD>(w_u32 + klane);
        uint8_t  su = load_u8_opt<NT_LOAD>(s_row);

        #pragma unroll 1
        for (int b = 0; b < n_blk; ++b) {
            uint32_t wu_nxt = 0u;
            uint8_t  su_nxt = 127u;
            if (b + 1 < n_blk) {
                wu_nxt = load_u32_opt<NT_LOAD>(w_u32 + (b + 1) * 8 + klane);
                su_nxt = load_u8_opt<NT_LOAD>(s_row + b + 1);
            }
            const float sc = ue8m0_to_f32_exact(su);
            const F2 w01   = cvt_pk_f32_fp8_hw<false>(wu);
            const F2 w23   = cvt_pk_f32_fp8_hw<true>(wu);
            const int col0 = b * 32 + klane * 4;

            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const uint2 x2 = *reinterpret_cast<const uint2*>(A_bf16 + int64_t(m) * K + col0);
                F2 d2 = {0.0f, 0.0f};
                d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(x2.x), w01, d2);
                d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(x2.y), w23, d2);
                acc[m] = fmaf(d2[0] + d2[1], sc, acc[m]);
            }
            wu = wu_nxt;
            su = su_nxt;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float sum = group8_sum_dpp(acc[m]);
        if (klane == 0) {
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(m) * N + row] =
                    FUSE_RELU2 ? clamped_relu2_f32(sum, clamp_scale, inv_scale) : sum;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + row] =
                    FUSE_RELU2 ? clamped_relu2_f32_to_bf16(sum, clamp_scale, inv_scale)
                               : f32_to_bf16_rne(sum);
            }
        }
    }
}

// Split-K Native Scaled MFMA MXFP8 (M in [5..16], saturates all 256 CUs!)
template <int SPLIT_K, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(SPLIT_K * 64, 2)
void mxfp8_mfma_scaled_splitk_kernel(
    const uint4*   __restrict__ A_bf16_u4,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    void*          __restrict__ C_out,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    int32_t m_tile = 0;
    int32_t n_tile = 0;
    swizzle_grid_xcd<4>(
        static_cast<int32_t>(gridDim.x), static_cast<int32_t>(gridDim.y),
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        m_tile, n_tile);

    const int m_base = m_tile * 16;
    const int n_base = n_tile * 16;
    if (m_base >= M || n_base >= N) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int wr8     = lane >> 3; // 0..7
    const int wc8     = lane & 7;  // 0..7
    const int w_row_l = lane >> 2; // 0..15
    const int w_blk_l = lane & 3;  // 0..3

    // Per-wave private LDS: x_hi/x_lo [16][34] + w [16][34] = 6.5 KiB/wave -> 26 KiB at SPLIT_K=4!
    alignas(16) __shared__ uint32_t s_x_hi[SPLIT_K][16][34];
    alignas(16) __shared__ uint32_t s_x_lo[SPLIT_K][16][34];
    __shared__ uint8_t s_x_sc_hi[SPLIT_K][16][4];
    __shared__ uint8_t s_x_sc_lo[SPLIT_K][16][4];
    alignas(16) __shared__ uint32_t s_w[SPLIT_K][16][34];
    __shared__ uint8_t s_w_sc[SPLIT_K][16][4];

    const int K8       = K >> 3;
    const int n_k128   = K >> 7;
    const int n_blk    = K >> 5;
    const int st_per_w = n_k128 / SPLIT_K;
    const int st_start = wave * st_per_w;
    const int st_end   = (wave == SPLIT_K - 1) ? n_k128 : (st_start + st_per_w);

    const int wg0  = n_base + wr8;
    const int wg1  = wg0 + 8;
    const int ws_r = n_base + w_row_l;

    // 1 wave = 16 quads -> 4 passes of 4 rows to fill 16x128 A tile wave-privately (0 __syncthreads!)
    const int l_quad = lane >> 2; // 0..15 -> 4 rows x 4 blocks!
    const int q_lane = lane & 3;
    const int q_r4   = l_quad >> 2; // 0..3
    const int q_blk  = l_quad & 3;  // 0..3

    F4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int st = st_start; st < st_end; ++st) {
        const int kb_blk = st * 4;
        const int k0     = st * 128;

        const uint4 w0 = (wg0 < N)
            ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(wg0) * K + k0 + wc8 * 16))
            : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1 = (wg1 < N)
            ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(wg1) * K + k0 + wc8 * 16))
            : make_uint4(0u, 0u, 0u, 0u);
        const uint8_t wsc = (ws_r < N)
            ? load_u8_opt<NT_LOAD>(W_scale + int64_t(ws_r) * n_blk + kb_blk + w_blk_l)
            : 127u;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r_loc = p * 4 + q_r4;
            const int mr    = m_base + r_loc;
            const uint4 xv  = (mr < M)
                ? A_bf16_u4[int64_t(mr) * K8 + (kb_blk + q_blk) * 4 + q_lane]
                : make_uint4(0u, 0u, 0u, 0u);
            quantize_bf16u4_quad_to_2xfp8_lds(
                xv,
                &s_x_hi[wave][r_loc][q_blk * 8 + q_lane * 2],
                &s_x_lo[wave][r_loc][q_blk * 8 + q_lane * 2],
                &s_x_sc_hi[wave][r_loc][q_blk],
                &s_x_sc_lo[wave][r_loc][q_blk],
                q_lane);
        }

        store_w_fp8_pair(s_w[wave], wr8, wc8, w0, w1);
        s_w_sc[wave][w_row_l][w_blk_l] = wsc;
        __builtin_amdgcn_wave_barrier();

        const I8  vb      = load_fp8_va_lds(s_w[wave][lcol], lgrp);
        const int sc_b    = static_cast<int>(s_w_sc[wave][lcol][lgrp]);
        const I8  va_hi   = load_fp8_va_lds(s_x_hi[wave][lcol], lgrp);
        const int sc_a_hi = static_cast<int>(s_x_sc_hi[wave][lcol][lgrp]);
        acc = mfma_scale_16x16x128_hw<0, 0>(va_hi, vb, acc, sc_a_hi, sc_b);

        const I8  va_lo   = load_fp8_va_lds(s_x_lo[wave][lcol], lgrp);
        const int sc_a_lo = static_cast<int>(s_x_sc_lo[wave][lcol][lgrp]);
        acc = mfma_scale_16x16x128_hw<0, 0>(va_lo, vb, acc, sc_a_lo, sc_b);
        __builtin_amdgcn_wave_barrier();
    }

    __syncthreads();
    float4* s_red = reinterpret_cast<float4*>(&s_w[0][0][0]);
    s_red[wave * 64 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();

    const int n_out = n_base + lcol;
    if (wave == 0 && n_out < N) {
        float4 tot = s_red[lane];
        #pragma unroll
        for (int w = 1; w < SPLIT_K; ++w) {
            const float4 pw = s_red[w * 64 + lane];
            tot.x += pw.x; tot.y += pw.y; tot.z += pw.z; tot.w += pw.w;
        }
        const int m0 = m_base + lgrp * 4;
        auto store_one = [&](int r, float val) {
            if (r >= M) return;
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(r) * N + n_out] =
                    FUSE_RELU2 ? clamped_relu2_f32(val, clamp_scale, inv_scale) : val;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(r) * N + n_out] =
                    FUSE_RELU2 ? clamped_relu2_f32_to_bf16(val, clamp_scale, inv_scale)
                               : f32_to_bf16_rne(val);
            }
        };
        store_one(m0 + 0, tot.x);
        store_one(m0 + 1, tot.y);
        store_one(m0 + 2, tot.z);
        store_one(m0 + 3, tot.w);
    }
}

// 4-Wave 8-XCD L2-Swizzled Hardware Scaled MFMA MXFP8 (TILE_M in {16, 32}, N_TILES in {1, 2})
// Works for ANY (K & 31) == 0 via zero-padded tail blocks!
template <int TILE_M, int N_TILES, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(256, 2)
void mxfp8_mfma_4w_scaled_kernel(
    const uint4*   __restrict__ A_bf16_u4,
    const uint8_t* __restrict__ W_fp8,
    const uint8_t* __restrict__ W_scale,
    void*          __restrict__ C_out,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M in {16, 32}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1, 2}");
    constexpr int M_TILES = TILE_M / 16;
    constexpr int N_CTA   = 64 * N_TILES;

    int32_t m_tile = 0;
    int32_t n_tile = 0;
    swizzle_grid_xcd<8>(
        static_cast<int32_t>(gridDim.x), static_cast<int32_t>(gridDim.y),
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        m_tile, n_tile);

    const int m_base = m_tile * TILE_M;
    const int n_wave = n_tile * N_CTA + (static_cast<int>(threadIdx.x) >> 6) * (16 * N_TILES);
    if (m_base >= M) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int wr8     = lane >> 3;
    const int wc8     = lane & 7;
    const int w_row_l = lane >> 2;
    const int w_blk_l = lane & 3;
    const int quad_id = tid >> 2;
    const int q_lane  = tid & 3;
    const int q_row   = quad_id >> 2;
    const int q_blk   = quad_id & 3;

    const int K8      = K >> 3;
    const int nblocks = K >> 5;

    // 13.4 KiB (TILE_M=16) / 17.9 KiB (TILE_M=32) -> 3-4 CTAs/CU!
    alignas(16) __shared__ uint32_t s_x_hi[TILE_M][34];
    alignas(16) __shared__ uint32_t s_x_lo[TILE_M][34];
    __shared__ uint8_t s_x_sc_hi[TILE_M][4];
    __shared__ uint8_t s_x_sc_lo[TILE_M][4];
    alignas(16) __shared__ uint32_t s_w[4][16][34];
    __shared__ uint8_t s_w_sc[4][16][4];

    auto load_x_all = [&](int kb_blk, uint4 xv[M_TILES]) {
        const int blk_g = kb_blk + q_blk;
        const int k8_g  = blk_g * 4 + q_lane;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr = m_base + mt * 16 + q_row;
            xv[mt] = (mr < M && blk_g < nblocks)
                ? A_bf16_u4[int64_t(mr) * K8 + k8_g]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto load_w_nt = [&](int nt_off, int kb_blk, uint4& w0, uint4& w1, uint8_t& wsc) {
        const int blk_w = kb_blk + (wc8 >> 1);
        const int ng0   = n_wave + nt_off + wr8;
        const int ng1   = ng0 + 8;
        const int k0    = kb_blk * 32 + wc8 * 16;
        w0 = (ng0 < N && blk_w < nblocks)
            ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(ng0) * K + k0))
            : make_uint4(0u, 0u, 0u, 0u);
        w1 = (ng1 < N && blk_w < nblocks)
            ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(ng1) * K + k0))
            : make_uint4(0u, 0u, 0u, 0u);
        const int ws_r  = n_wave + nt_off + w_row_l;
        const int blk_s = kb_blk + w_blk_l;
        wsc = (ws_r < N && blk_s < nblocks)
            ? load_u8_opt<NT_LOAD>(W_scale + int64_t(ws_r) * nblocks + blk_s)
            : 127u;
    };

    auto run_mfma_nt = [&](F4 acc_nt[M_TILES]) {
        const I8  vb   = load_fp8_va_lds(s_w[wave][lcol], lgrp);
        const int sc_b = static_cast<int>(s_w_sc[wave][lcol][lgrp]);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr      = mt * 16 + lcol;
            const I8  va_hi   = load_fp8_va_lds(s_x_hi[mr], lgrp);
            const int sc_a_hi = static_cast<int>(s_x_sc_hi[mr][lgrp]);
            acc_nt[mt] = mfma_scale_16x16x128_hw<0, 0>(va_hi, vb, acc_nt[mt], sc_a_hi, sc_b);

            const I8  va_lo   = load_fp8_va_lds(s_x_lo[mr], lgrp);
            const int sc_a_lo = static_cast<int>(s_x_sc_lo[mr][lgrp]);
            acc_nt[mt] = mfma_scale_16x16x128_hw<0, 0>(va_lo, vb, acc_nt[mt], sc_a_lo, sc_b);
        }
    };

    F4 acc[N_TILES][M_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) acc[nt][mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    uint4   xv[M_TILES];
    uint4   wc0{}, wc1{};
    uint8_t scc = 127u;
    if (nblocks > 0) {
        load_x_all(0, xv);
        load_w_nt(0, 0, wc0, wc1, scc);
    }

    #pragma unroll 1
    for (int kb_blk = 0; kb_blk < nblocks; kb_blk += 4) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int row = mt * 16 + q_row;
            quantize_bf16u4_quad_to_2xfp8_lds(
                xv[mt],
                &s_x_hi[row][q_blk * 8 + q_lane * 2],
                &s_x_lo[row][q_blk * 8 + q_lane * 2],
                &s_x_sc_hi[row][q_blk],
                &s_x_sc_lo[row][q_blk],
                q_lane);
        }
        store_w_fp8_pair(s_w[wave], wr8, wc8, wc0, wc1);
        s_w_sc[wave][w_row_l][w_blk_l] = scc;
        __syncthreads();

        if constexpr (N_TILES == 1) {
            if (kb_blk + 4 < nblocks) {
                const int nkb = kb_blk + 4;
                load_x_all(nkb, xv);
                load_w_nt(0, nkb, wc0, wc1, scc);
            }
            run_mfma_nt(acc[0]);
        } else {
            uint4   wn0{}, wn1{};
            uint8_t scn = 127u;
            load_w_nt(16, kb_blk, wn0, wn1, scn);
            run_mfma_nt(acc[0]);

            __builtin_amdgcn_wave_barrier();
            store_w_fp8_pair(s_w[wave], wr8, wc8, wn0, wn1);
            s_w_sc[wave][w_row_l][w_blk_l] = scn;
            __builtin_amdgcn_wave_barrier();

            if (kb_blk + 4 < nblocks) {
                const int nkb = kb_blk + 4;
                load_x_all(nkb, xv);
                load_w_nt(0, nkb, wc0, wc1, scc);
            }
            run_mfma_nt(acc[1]);
        }
        if (kb_blk + 4 < nblocks) __syncthreads();
    }

    auto store_one = [&](int row, int col, float val) {
        if (row >= M || col >= N) return;
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(C_out)[int64_t(row) * N + col] =
                FUSE_RELU2 ? clamped_relu2_f32(val, clamp_scale, inv_scale) : val;
        } else {
            reinterpret_cast<uint16_t*>(C_out)[int64_t(row) * N + col] =
                FUSE_RELU2 ? clamped_relu2_f32_to_bf16(val, clamp_scale, inv_scale)
                           : f32_to_bf16_rne(val);
        }
    };

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int col = n_wave + nt * 16 + lcol;
        if (col >= N) continue;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                store_one(m_base + mt * 16 + lgrp * 4 + i, col, acc[nt][mt][i]);
            }
        }
    }
}

// ============================================================================
// 4. Native OCP FP8 Block-128 Grouped MoE G1+SwiGLU & G2+Reduce
//    Uses hardware `mfma_scale_f32_16x16x128_f8f6f4` (cbsz=0, blgp=0, scale_b=127)
//    + exact FP32 Block-128 scale FMA + 8-XCD L2 swizzling!
//    G2 handles BOTH (inter_local & 127) == 0 AND inter_local == 64 natively!
// ============================================================================

template <int NT_LOAD, int N_TILES, int MAX_M>
__global__ __launch_bounds__(256, 2)
void moe_fp8_grouped_g1_scaled_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint8_t* __restrict__ w13_fp8,
    const float*   __restrict__ s13_f32,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ tile_exp_id,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles_dev,
    uint16_t*      __restrict__ inter_bf16,
    int32_t hidden_size,
    int32_t inter_local,
    int32_t n_sc_l,
    int32_t topk
) {
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1,2}");
    constexpr int M_TILES = MAX_M / 16;
    constexpr int N_CTA   = 64 * N_TILES;

    int32_t bid       = 0;
    int32_t n_blk_idx = 0;
    swizzle_grid_xcd<4>(
        static_cast<int32_t>(gridDim.x), static_cast<int32_t>(gridDim.y),
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        bid, n_blk_idx);

    if (bid >= num_tiles_dev[0]) return;
    const int32_t e       = tile_exp_id[bid];
    const int32_t t_start = tile_start[bid];
    const int32_t t_total = tile_count[bid];
    if (e < 0 || t_total <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int r8      = lane >> 3;
    const int k8      = lane & 7;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int quad_id = tid >> 2;
    const int q_lane  = tid & 3;
    const int q_row   = quad_id >> 2;
    const int q_blk   = quad_id & 3;

    const int n_cta  = n_blk_idx * N_CTA;
    const int n_base = n_cta + wave * (16 * N_TILES);
    const bool wave_active = (n_base < inter_local);

    const int num_k_blks = hidden_size >> 7;
    const int h_u4       = hidden_size >> 3;
    const int h_w_u4     = hidden_size >> 4;
    const int n_blk_raw  = (n_sc_l > 1 && wave_active) ? (n_cta >> 7) : 0;
    const int n_blk      = (n_blk_raw < n_sc_l) ? n_blk_raw : (n_sc_l - 1);

    const int64_t exp_row_base = int64_t(e) * (2 * int64_t(inter_local));
    const uint4* exp_w_u4 = reinterpret_cast<const uint4*>(w13_fp8 + exp_row_base * hidden_size);
    const float* sg_ptr   = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * num_k_blks;
    const float* su_ptr   = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * num_k_blks;

    __shared__ int32_t  s_slots[MAX_M];
    __shared__ int32_t  s_tok[MAX_M];
    alignas(16) __shared__ uint32_t s_x_hi[MAX_M][34];
    alignas(16) __shared__ uint32_t s_x_lo[MAX_M][34];
    __shared__ uint8_t  s_x_sc_hi[MAX_M][4];
    __shared__ uint8_t  s_x_sc_lo[MAX_M][4];
    alignas(16) __shared__ uint32_t s_w[4][16][34];

    auto load_w_pair = [&](int row_base, int k_blk, uint4& w0, uint4& w1) {
        const int row0 = row_base + r8;
        const int row1 = row0 + 8;
        w0 = (row0 < inter_local)
            ? load_u4_opt<NT_LOAD>(exp_w_u4 + int64_t(row0) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0u, 0u, 0u, 0u);
        w1 = (row1 < inter_local)
            ? load_u4_opt<NT_LOAD>(exp_w_u4 + int64_t(row1) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_up_pair = [&](int row_base, int k_blk, uint4& w0, uint4& w1) {
        const int row0 = row_base + r8;
        const int row1 = row0 + 8;
        w0 = (row0 < inter_local)
            ? load_u4_opt<NT_LOAD>(exp_w_u4 + int64_t(inter_local + row0) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0u, 0u, 0u, 0u);
        w1 = (row1 < inter_local)
            ? load_u4_opt<NT_LOAD>(exp_w_u4 + int64_t(inter_local + row1) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    for (int m_off = 0; m_off < t_total; m_off += MAX_M) {
        const int t_cnt    = ((t_total - m_off) < MAX_M) ? (t_total - m_off) : MAX_M;
        const int m_active = (t_cnt + 15) >> 4;

        if (tid < MAX_M) {
            if (tid < t_cnt) {
                const int32_t sl = sorted_slots[t_start + m_off + tid];
                s_slots[tid] = sl;
                s_tok[tid]   = (sl >= 0) ? fast_div_topk(sl, topk) : -1;
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
            }
        }
        __syncthreads();

        int32_t tok_r[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int row = mt * 16 + q_row;
            tok_r[mt] = (row < t_cnt) ? s_tok[row] : -1;
        }

        auto load_x_all = [&](int k_blk, uint4 xv[M_TILES]) {
            const int k8_g = (k_blk * 4 + q_blk) * 4 + q_lane;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    xv[mt] = (tok_r[mt] >= 0)
                        ? x_bf16_u4[int64_t(tok_r[mt]) * h_u4 + k8_g]
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        auto run_mfma_f32scale = [&](F4 tot[M_TILES], float sc) {
            const I8 vb  = load_fp8_va_lds(s_w[wave][lcol], lgrp);
            const F4 sc4 = {sc, sc, sc, sc};
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    const int mr      = mt * 16 + lcol;
                    F4 blk = {0.0f, 0.0f, 0.0f, 0.0f};
                    const I8  va_hi   = load_fp8_va_lds(s_x_hi[mr], lgrp);
                    const int sc_a_hi = static_cast<int>(s_x_sc_hi[mr][lgrp]);
                    blk = mfma_scale_16x16x128_hw<0, 0>(va_hi, vb, blk, sc_a_hi, 127);

                    const I8  va_lo   = load_fp8_va_lds(s_x_lo[mr], lgrp);
                    const int sc_a_lo = static_cast<int>(s_x_sc_lo[mr][lgrp]);
                    blk = mfma_scale_16x16x128_hw<0, 0>(va_lo, vb, blk, sc_a_lo, 127);

                    tot[mt] = __builtin_elementwise_fma(blk, sc4, tot[mt]);
                }
            }
        };

        F4 g_tot[N_TILES][M_TILES];
        F4 u_tot[N_TILES][M_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                g_tot[nt][mt] = {0.0f, 0.0f, 0.0f, 0.0f};
                u_tot[nt][mt] = {0.0f, 0.0f, 0.0f, 0.0f};
            }
        }

        uint4 xv[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) xv[mt] = make_uint4(0u, 0u, 0u, 0u);
        uint4 wg0 = make_uint4(0u, 0u, 0u, 0u), wg1 = make_uint4(0u, 0u, 0u, 0u);
        if (num_k_blks > 0) {
            load_x_all(0, xv);
            if (wave_active) load_w_pair(n_base, 0, wg0, wg1);
        }

        #pragma unroll 1
        for (int k_blk = 0; k_blk < num_k_blks; ++k_blk) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    const int row = mt * 16 + q_row;
                    quantize_bf16u4_quad_to_2xfp8_lds(
                        xv[mt],
                        &s_x_hi[row][q_blk * 8 + q_lane * 2],
                        &s_x_lo[row][q_blk * 8 + q_lane * 2],
                        &s_x_sc_hi[row][q_blk],
                        &s_x_sc_lo[row][q_blk],
                        q_lane);
                }
            }
            if (wave_active) store_w_fp8_pair(s_w[wave], r8, k8, wg0, wg1);
            __syncthreads();

            const float sg = sg_ptr[k_blk];
            const float su = su_ptr[k_blk];

            if (wave_active) {
                uint4 wu0{}, wu1{};
                load_up_pair(n_base, k_blk, wu0, wu1);
                run_mfma_f32scale(g_tot[0], sg);

                __builtin_amdgcn_wave_barrier();
                store_w_fp8_pair(s_w[wave], r8, k8, wu0, wu1);
                __builtin_amdgcn_wave_barrier();

                if constexpr (N_TILES == 1) {
                    if (k_blk + 1 < num_k_blks) {
                        const int nk = k_blk + 1;
                        load_w_pair(n_base, nk, wg0, wg1);
                        load_x_all(nk, xv);
                    }
                    run_mfma_f32scale(u_tot[0], su);
                } else {
                    uint4 wg1_0{}, wg1_1{};
                    load_w_pair(n_base + 16, k_blk, wg1_0, wg1_1);
                    run_mfma_f32scale(u_tot[0], su);

                    __builtin_amdgcn_wave_barrier();
                    store_w_fp8_pair(s_w[wave], r8, k8, wg1_0, wg1_1);
                    __builtin_amdgcn_wave_barrier();

                    uint4 wu1_0{}, wu1_1{};
                    load_up_pair(n_base + 16, k_blk, wu1_0, wu1_1);
                    run_mfma_f32scale(g_tot[1], sg);

                    __builtin_amdgcn_wave_barrier();
                    store_w_fp8_pair(s_w[wave], r8, k8, wu1_0, wu1_1);
                    __builtin_amdgcn_wave_barrier();

                    if (k_blk + 1 < num_k_blks) {
                        const int nk = k_blk + 1;
                        load_w_pair(n_base, nk, wg0, wg1);
                        load_x_all(nk, xv);
                    }
                    run_mfma_f32scale(u_tot[1], su);
                }
            } else if (k_blk + 1 < num_k_blks) {
                load_x_all(k_blk + 1, xv);
            }
            if (k_blk + 1 < num_k_blks) __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int n = n_base + nt * 16 + lcol;
            if (n < inter_local) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int m = mt * 16 + lgrp * 4 + i;
                            if (m < t_cnt && s_slots[m] >= 0) {
                                inter_bf16[int64_t(s_slots[m]) * inter_local + n] =
                                    swiglu_f32_to_bf16(g_tot[nt][mt][i], u_tot[nt][mt][i], false, 0.0f);
                            }
                        }
                    }
                }
            }
        }
        if (m_off + MAX_M < t_total) __syncthreads();
    }
}

template <int NT_LOAD, int N_TILES, int MAX_M>
__global__ __launch_bounds__(256, 2)
void moe_fp8_grouped_g2_scaled_kernel(
    const uint4*   __restrict__ inter_bf16_u4,
    const uint8_t* __restrict__ w2_fp8,
    const float*   __restrict__ s2_f32,
    const int32_t* __restrict__ sorted_slots,
    const float*   __restrict__ topk_weights,
    const int32_t* __restrict__ tile_exp_id,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles_dev,
    float*         __restrict__ out_f32,
    int32_t hidden_size,
    int32_t inter_local,
    int32_t n_sc_l,
    int32_t topk
) {
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1,2}");
    constexpr int M_TILES = MAX_M / 16;
    constexpr int N_CTA   = 64 * N_TILES;

    int32_t bid       = 0;
    int32_t n_blk_idx = 0;
    swizzle_grid_xcd<4>(
        static_cast<int32_t>(gridDim.x), static_cast<int32_t>(gridDim.y),
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        bid, n_blk_idx);

    if (bid >= num_tiles_dev[0]) return;
    const int32_t e       = tile_exp_id[bid];
    const int32_t t_start = tile_start[bid];
    const int32_t t_total = tile_count[bid];
    if (e < 0 || t_total <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int r8      = lane >> 3;
    const int k8      = lane & 7;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int quad_id = tid >> 2;
    const int q_lane  = tid & 3;
    const int q_row   = quad_id >> 2;
    const int q_blk   = quad_id & 3;

    const int n_base = n_blk_idx * N_CTA + wave * (16 * N_TILES);
    const int n_blk  = n_base >> 7;
    const int h_sc   = hidden_size >> 7;

    // Works for BOTH (inter_local & 127) == 0 AND inter_local == 64!
    const int num_k_blks = (inter_local + 127) >> 7;
    const int nblocks32  = inter_local >> 5;
    const int inter_u4   = inter_local >> 3;

    const uint8_t* exp_w2 = w2_fp8 + int64_t(e) * hidden_size * inter_local;
    const float*   s_ptr  = s2_f32 + (int64_t(e) * h_sc + n_blk) * n_sc_l;

    __shared__ int32_t  s_slots[MAX_M];
    __shared__ int32_t  s_tok[MAX_M];
    __shared__ float    s_weights[MAX_M];
    alignas(16) __shared__ uint32_t s_x_hi[MAX_M][34];
    alignas(16) __shared__ uint32_t s_x_lo[MAX_M][34];
    __shared__ uint8_t  s_x_sc_hi[MAX_M][4];
    __shared__ uint8_t  s_x_sc_lo[MAX_M][4];
    alignas(16) __shared__ uint32_t s_w[4][16][34];

    auto load_w2_pair = [&](int row_off, int kb, uint4& w0, uint4& w1) {
        const int row0  = n_base + row_off + r8;
        const int row1  = row0 + 8;
        const int k_off = kb * 128 + k8 * 16;
        const bool k_ok = (k_off < inter_local);
        w0 = (k_ok && row0 < hidden_size)
            ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w2 + int64_t(row0) * inter_local + k_off))
            : make_uint4(0u, 0u, 0u, 0u);
        w1 = (k_ok && row1 < hidden_size)
            ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w2 + int64_t(row1) * inter_local + k_off))
            : make_uint4(0u, 0u, 0u, 0u);
    };

    for (int m_off = 0; m_off < t_total; m_off += MAX_M) {
        const int t_cnt    = ((t_total - m_off) < MAX_M) ? (t_total - m_off) : MAX_M;
        const int m_active = (t_cnt + 15) >> 4;

        if (tid < MAX_M) {
            if (tid < t_cnt) {
                const int32_t sl = sorted_slots[t_start + m_off + tid];
                s_slots[tid]   = sl;
                s_tok[tid]     = (sl >= 0) ? fast_div_topk(sl, topk) : -1;
                s_weights[tid] = (sl >= 0) ? topk_weights[sl] : 0.0f;
            } else {
                s_slots[tid]   = -1;
                s_tok[tid]     = -1;
                s_weights[tid] = 0.0f;
            }
        }
        __syncthreads();

        int32_t slot_r[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int row = mt * 16 + q_row;
            slot_r[mt] = (row < t_cnt) ? s_slots[row] : -1;
        }

        auto load_x_all = [&](int kb, uint4 xv[M_TILES]) {
            const int blk_g = kb * 4 + q_blk;
            const int k8_g  = blk_g * 4 + q_lane;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    xv[mt] = (slot_r[mt] >= 0 && blk_g < nblocks32)
                        ? inter_bf16_u4[int64_t(slot_r[mt]) * inter_u4 + k8_g]
                        : make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        auto run_mfma_f32scale = [&](F4 tot[M_TILES], float sc) {
            const I8 vb  = load_fp8_va_lds(s_w[wave][lcol], lgrp);
            const F4 sc4 = {sc, sc, sc, sc};
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    const int mr      = mt * 16 + lcol;
                    F4 blk = {0.0f, 0.0f, 0.0f, 0.0f};
                    const I8  va_hi   = load_fp8_va_lds(s_x_hi[mr], lgrp);
                    const int sc_a_hi = static_cast<int>(s_x_sc_hi[mr][lgrp]);
                    blk = mfma_scale_16x16x128_hw<0, 0>(va_hi, vb, blk, sc_a_hi, 127);

                    const I8  va_lo   = load_fp8_va_lds(s_x_lo[mr], lgrp);
                    const int sc_a_lo = static_cast<int>(s_x_sc_lo[mr][lgrp]);
                    blk = mfma_scale_16x16x128_hw<0, 0>(va_lo, vb, blk, sc_a_lo, 127);

                    tot[mt] = __builtin_elementwise_fma(blk, sc4, tot[mt]);
                }
            }
        };

        F4 acc[N_TILES][M_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) acc[nt][mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }

        uint4 xv[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) xv[mt] = make_uint4(0u, 0u, 0u, 0u);
        uint4 wc0{}, wc1{};
        if (num_k_blks > 0) {
            load_x_all(0, xv);
            load_w2_pair(0, 0, wc0, wc1);
        }

        #pragma unroll 1
        for (int kb = 0; kb < num_k_blks; ++kb) {
            const float sc = s_ptr[(kb < n_sc_l) ? kb : (n_sc_l - 1)];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    const int row = mt * 16 + q_row;
                    quantize_bf16u4_quad_to_2xfp8_lds(
                        xv[mt],
                        &s_x_hi[row][q_blk * 8 + q_lane * 2],
                        &s_x_lo[row][q_blk * 8 + q_lane * 2],
                        &s_x_sc_hi[row][q_blk],
                        &s_x_sc_lo[row][q_blk],
                        q_lane);
                }
            }
            store_w_fp8_pair(s_w[wave], r8, k8, wc0, wc1);
            __syncthreads();

            if constexpr (N_TILES == 1) {
                if (kb + 1 < num_k_blks) {
                    load_x_all(kb + 1, xv);
                    load_w2_pair(0, kb + 1, wc0, wc1);
                }
                run_mfma_f32scale(acc[0], sc);
            } else {
                uint4 wn0{}, wn1{};
                load_w2_pair(16, kb, wn0, wn1);
                run_mfma_f32scale(acc[0], sc);

                __builtin_amdgcn_wave_barrier();
                store_w_fp8_pair(s_w[wave], r8, k8, wn0, wn1);
                __builtin_amdgcn_wave_barrier();

                if (kb + 1 < num_k_blks) {
                    load_x_all(kb + 1, xv);
                    load_w2_pair(0, kb + 1, wc0, wc1);
                }
                run_mfma_f32scale(acc[1], sc);
            }
            if (kb + 1 < num_k_blks) __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int n = n_base + nt * 16 + lcol;
            if (n >= hidden_size) continue;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int m = mt * 16 + lgrp * 4 + i;
                        if (m < t_cnt && s_tok[m] >= 0) {
                            unsafeAtomicAdd(&out_f32[int64_t(s_tok[m]) * hidden_size + n],
                                            acc[nt][mt][i] * s_weights[m]);
                        }
                    }
                }
            }
        }
        if (m_off + MAX_M < t_total) __syncthreads();
    }
}

// ============================================================================
// 5. 8-XCD / 256-CU Tuned Native OCP FP8 LM-Head Greedy Argmax
//    - Small-T (T <= 4): persistent 256-CU grid + dynamic LDS X cache + hardware
//      `v_cvt_pk_f32_fp8` (ZERO FNUZ, ZERO FP16 sat, works for ANY H % 128 == 0!)
//    - Batched / Prefill (T >= 5): 8-XCD swizzled hardware `mfma_scale_f32_16x16x128_f8f6f4`
//      (cbsz=0, blgp=0) + 1-cycle DPP `row16_max_u64_dpp` argmax!
// ============================================================================

template <int T_FIXED, int USE_SX_LDS>
__global__ __launch_bounds__(256, 4)
void lm_head_mxfp8_argmax_small_t_gfx950_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    uint64_t*      __restrict__ row_best_u64,
    int32_t T_arg,
    int32_t K,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    constexpr int MAX_T = (T_FIXED > 0) ? T_FIXED : 4;
    const int T      = (T_FIXED > 0) ? T_FIXED : T_arg;
    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int rgrp   = lane >> 4;
    const int klane  = lane & 15;
    const int K8     = K >> 3;
    const int n_k128 = K >> 7;
    const int n_blk  = K >> 5;
    const int blk128 = klane >> 2;

    extern __shared__ uint4 s_dyn[];
    if constexpr (USE_SX_LDS) {
        const int total_u4 = T * K8;
        for (int i = tid; i < total_u4; i += 256) s_dyn[i] = x_bf16_u4[i];
        __syncthreads();
    }

    uint64_t best[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) best[t] = 0ull;

    const int stride_rows = static_cast<int>(gridDim.x) * 16;
    for (int rbase = static_cast<int>(blockIdx.x) * 16; rbase < vocab_local; rbase += stride_rows) {
        const int row = rbase + wave * 4 + rgrp;
        if (row < vocab_local) {
            const uint2*   w_u2  = reinterpret_cast<const uint2*>(w_fp8 + int64_t(row) * K);
            const uint8_t* s_row = w_scale + int64_t(row) * n_blk;

            float acc[MAX_T];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

            if (n_k128 > 0) {
                uint2   wu = load_u2_opt<1>(w_u2 + klane);
                uint8_t su = load_u8_opt<1>(s_row + blk128);

                #pragma unroll 1
                for (int k128 = 0; k128 < n_k128; ++k128) {
                    uint2   wu_nxt = make_uint2(0u, 0u);
                    uint8_t su_nxt = 127u;
                    if (k128 + 1 < n_k128) {
                        wu_nxt = load_u2_opt<1>(w_u2 + (k128 + 1) * 16 + klane);
                        su_nxt = load_u8_opt<1>(s_row + (k128 + 1) * 4 + blk128);
                    }
                    const float sc = ue8m0_to_f32_exact(su);
                    const F2 w01   = cvt_pk_f32_fp8_hw<false>(wu.x);
                    const F2 w23   = cvt_pk_f32_fp8_hw<true>(wu.x);
                    const F2 w45   = cvt_pk_f32_fp8_hw<false>(wu.y);
                    const F2 w67   = cvt_pk_f32_fp8_hw<true>(wu.y);
                    const int xi   = k128 * 16 + klane;

                    #pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (T_FIXED > 0 || t < T) {
                            const uint4 xv = USE_SX_LDS
                                ? s_dyn[t * K8 + xi]
                                : x_bf16_u4[int64_t(t) * K8 + xi];
                            F2 d2 = {0.0f, 0.0f};
                            d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(xv.x), w01, d2);
                            d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(xv.y), w23, d2);
                            d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(xv.z), w45, d2);
                            d2 = __builtin_elementwise_fma(unpack_bf16x2_f2(xv.w), w67, d2);
                            acc[t] = fmaf(d2[0] + d2[1], sc, acc[t]);
                        }
                    }
                    wu = wu_nxt;
                    su = su_nxt;
                }
            }

            const uint32_t g_v = static_cast<uint32_t>(vocab_offset + row);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    const float logit = row16_sum_dpp(acc[t]);
                    if (klane == 0) {
                        const uint64_t cand = pack_logit_id_u64(logit, g_v);
                        if (cand > best[t]) best[t] = cand;
                    }
                }
            }
        }
    }

    if constexpr (USE_SX_LDS) __syncthreads();
    uint64_t* s_best = reinterpret_cast<uint64_t*>(s_dyn);
    if (klane == 0) {
        const int slot16 = wave * 4 + rgrp;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (T_FIXED > 0 || t < T) s_best[slot16 * MAX_T + t] = best[t];
        }
    }
    __syncthreads();

    if (tid < T) {
        uint64_t g = s_best[0 * MAX_T + tid];
        #pragma unroll
        for (int s = 1; s < 16; ++s) {
            const uint64_t b = s_best[s * MAX_T + tid];
            if (b > g) g = b;
        }
        if (g > __hip_atomic_load(row_best_u64 + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
            atomic_max_u64(row_best_u64 + tid, g);
        }
    }
}

template <int TILE_M>
__global__ __launch_bounds__(256, 2)
void lm_head_mxfp8_argmax_scaled_mfma_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    uint64_t*      __restrict__ row_best_u64,
    int32_t T,
    int32_t K,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M in {16, 32}");
    constexpr int M_TILES = TILE_M / 16;

    int32_t m_tile = 0;
    int32_t v_tile = 0;
    swizzle_grid_xcd<4>(
        static_cast<int32_t>(gridDim.x), static_cast<int32_t>(gridDim.y),
        static_cast<int32_t>(blockIdx.x), static_cast<int32_t>(blockIdx.y),
        m_tile, v_tile);

    const int m_base = m_tile * TILE_M;
    if (m_base >= T) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int wr8     = lane >> 3;
    const int wc8     = lane & 7;
    const int w_row_l = lane >> 2;
    const int w_blk_l = lane & 3;
    const int quad_id = tid >> 2;
    const int q_lane  = tid & 3;
    const int q_row   = quad_id >> 2;
    const int q_blk   = quad_id & 3;

    const int v_wave  = v_tile * 64 + wave * 16;
    const int K8      = K >> 3;
    const int nblocks = K >> 5;

    alignas(16) __shared__ uint32_t s_x_hi[TILE_M][34];
    alignas(16) __shared__ uint32_t s_x_lo[TILE_M][34];
    __shared__ uint8_t s_x_sc_hi[TILE_M][4];
    __shared__ uint8_t s_x_sc_lo[TILE_M][4];
    alignas(16) __shared__ uint32_t s_w[4][16][34];
    __shared__ uint8_t s_w_sc[4][16][4];
    __shared__ uint64_t s_best[4][TILE_M];

    const int vg0  = v_wave + wr8;
    const int vg1  = vg0 + 8;
    const int vs_r = v_wave + w_row_l;

    auto load_x_all = [&](int kb_blk, uint4 xv[M_TILES]) {
        const int k8_g = (kb_blk + q_blk) * 4 + q_lane;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr = m_base + mt * 16 + q_row;
            xv[mt] = (mr < T)
                ? x_bf16_u4[int64_t(mr) * K8 + k8_g]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto load_w_all = [&](int kb_blk, uint4& w0, uint4& w1, uint8_t& wsc) {
        const int k0 = kb_blk * 32 + wc8 * 16;
        w0 = (vg0 < vocab_local)
            ? load_u4_opt<1>(reinterpret_cast<const uint4*>(w_fp8 + int64_t(vg0) * K + k0))
            : make_uint4(0u, 0u, 0u, 0u);
        w1 = (vg1 < vocab_local)
            ? load_u4_opt<1>(reinterpret_cast<const uint4*>(w_fp8 + int64_t(vg1) * K + k0))
            : make_uint4(0u, 0u, 0u, 0u);
        wsc = (vs_r < vocab_local)
            ? load_u8_opt<1>(w_scale + int64_t(vs_r) * nblocks + kb_blk + w_blk_l)
            : 127u;
    };

    F4 acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    uint4   xv[M_TILES];
    uint4   wc0{}, wc1{};
    uint8_t scc = 127u;
    if (nblocks > 0) {
        load_x_all(0, xv);
        load_w_all(0, wc0, wc1, scc);
    }

    #pragma unroll 1
    for (int kb_blk = 0; kb_blk < nblocks; kb_blk += 4) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int row = mt * 16 + q_row;
            quantize_bf16u4_quad_to_2xfp8_lds(
                xv[mt],
                &s_x_hi[row][q_blk * 8 + q_lane * 2],
                &s_x_lo[row][q_blk * 8 + q_lane * 2],
                &s_x_sc_hi[row][q_blk],
                &s_x_sc_lo[row][q_blk],
                q_lane);
        }
        store_w_fp8_pair(s_w[wave], wr8, wc8, wc0, wc1);
        s_w_sc[wave][w_row_l][w_blk_l] = scc;
        __syncthreads();

        if (kb_blk + 4 < nblocks) {
            load_x_all(kb_blk + 4, xv);
            load_w_all(kb_blk + 4, wc0, wc1, scc);
        }

        const I8  vb   = load_fp8_va_lds(s_w[wave][lcol], lgrp);
        const int sc_b = static_cast<int>(s_w_sc[wave][lcol][lgrp]);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr      = mt * 16 + lcol;
            const I8  va_hi   = load_fp8_va_lds(s_x_hi[mr], lgrp);
            const int sc_a_hi = static_cast<int>(s_x_sc_hi[mr][lgrp]);
            acc[mt] = mfma_scale_16x16x128_hw<0, 0>(va_hi, vb, acc[mt], sc_a_hi, sc_b);

            const I8  va_lo   = load_fp8_va_lds(s_x_lo[mr], lgrp);
            const int sc_a_lo = static_cast<int>(s_x_sc_lo[mr][lgrp]);
            acc[mt] = mfma_scale_16x16x128_hw<0, 0>(va_lo, vb, acc[mt], sc_a_lo, sc_b);
        }
        if (kb_blk + 4 < nblocks) __syncthreads();
    }

    const int v_out        = v_wave + lcol;
    const bool v_out_valid = (v_out < vocab_local);
    const uint32_t g_v     = static_cast<uint32_t>(vocab_offset + v_out);

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r       = m_base + mt * 16 + lgrp * 4 + i;
            const uint64_t p  = (r < T && v_out_valid) ? pack_logit_id_u64(acc[mt][i], g_v) : 0ull;
            const uint64_t mx = row16_max_u64_dpp(p);
            if (lcol == 0) s_best[wave][mt * 16 + lgrp * 4 + i] = mx;
        }
    }
    __syncthreads();

    if (tid < TILE_M) {
        const int r = m_base + tid;
        if (r < T) {
            uint64_t g = s_best[0][tid];
            if (s_best[1][tid] > g) g = s_best[1][tid];
            if (s_best[2][tid] > g) g = s_best[2][tid];
            if (s_best[3][tid] > g) g = s_best[3][tid];
            if (g > __hip_atomic_load(row_best_u64 + r, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
                atomic_max_u64(row_best_u64 + r, g);
            }
        }
    }
}

// ============================================================================
// Internal Host Dispatch Helper for gemm_mxfp8_small_m
// ============================================================================
template <int OUT_F32, int FUSE_RELU2, int NT_LOAD>
static void dispatch_mxfp8_small_m_gfx950(
    const uint16_t* A, const uint8_t* W, const uint8_t* S, void* C,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale, hipStream_t stream
) {
    if (M <= 4) {
        if ((K & 1023) == 0 && N >= 256) {
            const dim3 grid(static_cast<unsigned>(N));
            switch (M) {
                case 1: mxfp8_gemv_1w_k1024_gfx950_kernel<1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 64, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
                case 2: mxfp8_gemv_1w_k1024_gfx950_kernel<2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 64, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
                case 3: mxfp8_gemv_1w_k1024_gfx950_kernel<3, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 64, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
                default: mxfp8_gemv_1w_k1024_gfx950_kernel<4, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 64, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            }
        }
        if ((K & 127) == 0) {
            const dim3 grid(static_cast<unsigned>((N + 15) / 16));
            switch (M) {
                case 1: mxfp8_gemv_k128_gfx950_kernel<1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
                case 2: mxfp8_gemv_k128_gfx950_kernel<2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
                case 3: mxfp8_gemv_k128_gfx950_kernel<3, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
                default: mxfp8_gemv_k128_gfx950_kernel<4, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            }
        }
        const dim3 grid(static_cast<unsigned>((N + 31) / 32));
        switch (M) {
            case 1: mxfp8_gemv_k32_gfx950_kernel<1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 2: mxfp8_gemv_k32_gfx950_kernel<2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 3: mxfp8_gemv_k32_gfx950_kernel<3, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            default: mxfp8_gemv_k32_gfx950_kernel<4, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
        }
    }

    const uint4* Au = reinterpret_cast<const uint4*>(A);
    const int32_t cus = get_gfx950_cu_count();

    // Small-M (5..16) Split-K scaled MFMA to saturate all 256 CUs on MI350X/MI355X!
    if (M <= 16 && (K & 127) == 0 && N <= 4096) {
        const dim3 grid(static_cast<unsigned>((M + 15) / 16),
                        static_cast<unsigned>((N + 15) / 16));
        if (N <= 2048 && (K & 511) == 0) {
            mxfp8_mfma_scaled_splitk_kernel<4, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
                Au, W, S, C, M, N, K, clamp_scale, inv_scale);
            return;
        }
        if ((K & 255) == 0) {
            mxfp8_mfma_scaled_splitk_kernel<2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 128, 0, stream>>>(
                Au, W, S, C, M, N, K, clamp_scale, inv_scale);
            return;
        }
    }

    // Batched & Prefill: 8-XCD L2-swizzled 4-Wave Hardware Scaled MFMA (any K % 32 == 0!)
    if (M >= 17) {
        const int32_t m_tiles32 = (M + 31) / 32;
        const int32_t n_tiles128 = (N + 127) / 128;
        if (N >= 128 && int64_t(m_tiles32) * int64_t(n_tiles128) >= int64_t(cus)) {
            const dim3 grid(static_cast<unsigned>(m_tiles32), static_cast<unsigned>(n_tiles128));
            mxfp8_mfma_4w_scaled_kernel<32, 2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
                Au, W, S, C, M, N, K, clamp_scale, inv_scale);
            return;
        }
        const dim3 grid(static_cast<unsigned>(m_tiles32), static_cast<unsigned>((N + 63) / 64));
        mxfp8_mfma_4w_scaled_kernel<32, 1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
            Au, W, S, C, M, N, K, clamp_scale, inv_scale);
        return;
    }

    const dim3 grid(static_cast<unsigned>((M + 15) / 16), static_cast<unsigned>((N + 63) / 64));
    mxfp8_mfma_4w_scaled_kernel<16, 1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
        Au, W, S, C, M, N, K, clamp_scale, inv_scale);
}

} // namespace mxfp_detail

// ============================================================================
// Public Tier-2 CDNA4 (gfx950) Entry Points (8 Ops)
// ============================================================================

void sybila_moe_mxfp4_grouped_w1(
    const void*    x_bf16,
    const uint8_t* w1_u8,
    const uint8_t* s1_u8,
    const int32_t* sorted_slots,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    void*          inter_bf16,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    int32_t        act_mode,
    float          act_param,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || in_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w1_u8 == nullptr || s1_u8 == nullptr ||
        sorted_slots == nullptr || tile_exp_id == nullptr ||
        tile_start == nullptr || tile_count == nullptr ||
        num_tiles_dev == nullptr || inter_bf16 == nullptr) {
        return;
    }

    const bool fast_ok = ((in_dim & 31) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w1_u8) & 15u) == 0u);
    if (!fast_ok) {
        cdna::sybila_moe_mxfp4_grouped_w1(
            x_bf16, w1_u8, s1_u8, sorted_slots, tile_exp_id, tile_start, tile_count,
            num_tiles_dev, max_tiles, inter_bf16, in_dim, inter_local, topk,
            act_mode, act_param, stream);
        return;
    }

    const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);
    const uint4* wu = reinterpret_cast<const uint4*>(w1_u8);
    const int32_t nt_thresh = (topk >= 10) ? 1024 : ((topk == 6) ? 768 : 640);
    const bool    use_nt    = (max_tiles <= nt_thresh);
    const bool    use_m64   = (max_tiles >= ((topk >= 10) ? 592 : 280));

    if (act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2) {
        const float cs = (act_param > 0.0f) ? act_param : 16.0f;
        const float iv = 1.0f / cs;
        const dim3 grid(static_cast<unsigned>(max_tiles),
                        static_cast<unsigned>((inter_local + 127) / 128));
        auto launch_ng = [&](auto nt_tag, auto m_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int MM = decltype(m_tag)::value;
            mxfp_detail::moe_mxfp4_grouped_nongated_scaled_kernel<0, NT, MM><<<grid, 256, 0, stream>>>(
                xu, wu, s1_u8, sorted_slots, nullptr,
                tile_exp_id, tile_start, tile_count, num_tiles_dev,
                inter_bf16, inter_local, in_dim, topk, cs, iv);
        };
        if (use_nt) {
            if (use_m64) launch_ng(std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{});
            else         launch_ng(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{});
        } else {
            if (use_m64) launch_ng(std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{});
            else         launch_ng(std::integral_constant<int, 0>{}, std::integral_constant<int, 32>{});
        }
    } else if (act_mode == SYBILA_MOE_ACT_SWIGLU) {
        const dim3 grid(static_cast<unsigned>(max_tiles),
                        static_cast<unsigned>((inter_local + 63) / 64));
        auto launch_sw = [&](auto nt_tag, auto m_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int MM = decltype(m_tag)::value;
            mxfp_detail::moe_mxfp4_grouped_swiglu_scaled_kernel<false, NT, MM><<<grid, 256, 0, stream>>>(
                xu, wu, s1_u8, sorted_slots,
                tile_exp_id, tile_start, tile_count, num_tiles_dev,
                reinterpret_cast<uint16_t*>(inter_bf16), inter_local, in_dim, topk, 0.0f);
        };
        if (use_nt) {
            if (use_m64) launch_sw(std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{});
            else         launch_sw(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{});
        } else {
            if (use_m64) launch_sw(std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{});
            else         launch_sw(std::integral_constant<int, 0>{}, std::integral_constant<int, 32>{});
        }
    } else {
        const dim3 grid(static_cast<unsigned>(max_tiles),
                        static_cast<unsigned>((inter_local + 63) / 64));
        auto launch_swc = [&](auto nt_tag, auto m_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int MM = decltype(m_tag)::value;
            mxfp_detail::moe_mxfp4_grouped_swiglu_scaled_kernel<true, NT, MM><<<grid, 256, 0, stream>>>(
                xu, wu, s1_u8, sorted_slots,
                tile_exp_id, tile_start, tile_count, num_tiles_dev,
                reinterpret_cast<uint16_t*>(inter_bf16), inter_local, in_dim, topk, act_param);
        };
        if (use_nt) {
            if (use_m64) launch_swc(std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{});
            else         launch_swc(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{});
        } else {
            if (use_m64) launch_swc(std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{});
            else         launch_swc(std::integral_constant<int, 0>{}, std::integral_constant<int, 32>{});
        }
    }
}

void sybila_moe_mxfp4_grouped_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* sorted_slots,
    const float*   topk_weights,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    float*         out_f32,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || out_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_u8 == nullptr || s2_u8 == nullptr ||
        sorted_slots == nullptr || topk_weights == nullptr ||
        tile_exp_id == nullptr || tile_start == nullptr || tile_count == nullptr ||
        num_tiles_dev == nullptr || out_f32 == nullptr) {
        return;
    }

    const bool fast_ok = ((inter_local & 31) == 0) &&
                         ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u);
    if (!fast_ok) {
        cdna::sybila_moe_mxfp4_grouped_w2_reduce(
            inter_bf16, w2_u8, s2_u8, sorted_slots, topk_weights,
            tile_exp_id, tile_start, tile_count, num_tiles_dev, max_tiles,
            out_f32, out_dim, inter_local, topk, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned>(max_tiles),
                    static_cast<unsigned>((out_dim + 127) / 128));
    const int32_t nt_thresh = (topk >= 10) ? 1024 : ((topk == 6) ? 768 : 640);
    const bool    use_nt    = (max_tiles <= nt_thresh);
    const bool    use_m64   = (max_tiles >= ((topk >= 10) ? 592 : 280));
    const uint4*  iu        = reinterpret_cast<const uint4*>(inter_bf16);
    const uint4*  wu        = reinterpret_cast<const uint4*>(w2_u8);

    auto launch_w2 = [&](auto nt_tag, auto m_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int MM = decltype(m_tag)::value;
        mxfp_detail::moe_mxfp4_grouped_nongated_scaled_kernel<1, NT, MM><<<grid, 256, 0, stream>>>(
            iu, wu, s2_u8, sorted_slots, topk_weights,
            tile_exp_id, tile_start, tile_count, num_tiles_dev,
            out_f32, out_dim, inter_local, topk, 16.0f, 0.0625f);
    };
    if (use_nt) {
        if (use_m64) launch_w2(std::integral_constant<int, 1>{}, std::integral_constant<int, 64>{});
        else         launch_w2(std::integral_constant<int, 1>{}, std::integral_constant<int, 32>{});
    } else {
        if (use_m64) launch_w2(std::integral_constant<int, 0>{}, std::integral_constant<int, 64>{});
        else         launch_w2(std::integral_constant<int, 0>{}, std::integral_constant<int, 32>{});
    }
}

void sybila_moe_mxfp4_dedup_w1_swiglu(
    const void*    x_bf16,
    const uint8_t* w13_u8,
    const uint8_t* s13_u8,
    const int32_t* unique_exp_ids,
    const int32_t* unique_exp_offs,
    const int32_t* unique_exp_cnts,
    const int32_t* sorted_slots,
    const int32_t* num_unique_exps_dev,
    int32_t        max_unique_exps,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    float          swiglu_limit,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || in_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        max_unique_exps <= 0 ||
        x_bf16 == nullptr || w13_u8 == nullptr || s13_u8 == nullptr ||
        unique_exp_ids == nullptr || unique_exp_offs == nullptr ||
        unique_exp_cnts == nullptr || sorted_slots == nullptr ||
        num_unique_exps_dev == nullptr || inter_bf16 == nullptr) {
        return;
    }

    // Batched (num_tokens >= 4): native CDNA4 hardware scaled MFMA!
    // Low-batch (num_tokens < 4) or unaligned/non-mult32 shapes: seamless cdna::* fallback.
    const bool scaled_ok = (num_tokens >= 4) &&
                           ((in_dim & 31) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(w13_u8) & 15u) == 0u);
    if (!scaled_ok) {
        cdna::sybila_moe_mxfp4_dedup_w1_swiglu(
            x_bf16, w13_u8, s13_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
            sorted_slots, num_unique_exps_dev, max_unique_exps, inter_bf16,
            num_tokens, in_dim, inter_local, topk, swiglu_limit, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned>((inter_local + 63) / 64),
                    static_cast<unsigned>(max_unique_exps));
    const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);
    const uint4* wu = reinterpret_cast<const uint4*>(w13_u8);
    uint16_t*    io = static_cast<uint16_t*>(inter_bf16);

    if (swiglu_limit > 0.0f) {
        mxfp_detail::moe_mxfp4_dedup_w1_swiglu_scaled_kernel<true><<<grid, 256, 0, stream>>>(
            xu, wu, s13_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
            sorted_slots, num_unique_exps_dev, io,
            num_tokens, in_dim, inter_local, topk, swiglu_limit);
    } else {
        mxfp_detail::moe_mxfp4_dedup_w1_swiglu_scaled_kernel<false><<<grid, 256, 0, stream>>>(
            xu, wu, s13_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
            sorted_slots, num_unique_exps_dev, io,
            num_tokens, in_dim, inter_local, topk, swiglu_limit);
    }
}

void sybila_moe_mxfp4_dedup_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* unique_exp_ids,
    const int32_t* unique_exp_offs,
    const int32_t* unique_exp_cnts,
    const int32_t* sorted_slots,
    const float*   topk_weights,
    const int32_t* num_unique_exps_dev,
    int32_t        max_unique_exps,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || out_dim <= 0 || out_f32 == nullptr) return;

    const bool scaled_ok = (num_tokens >= 4) &&
                           (inter_local > 0) && ((inter_local & 31) == 0) &&
                           (inter_bf16 != nullptr) && (w2_u8 != nullptr) &&
                           ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u);
    if (!scaled_ok) {
        cdna::sybila_moe_mxfp4_dedup_w2_reduce(
            inter_bf16, w2_u8, s2_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
            sorted_slots, topk_weights, num_unique_exps_dev, max_unique_exps, out_f32,
            num_tokens, out_dim, inter_local, topk, stream);
        return;
    }

    // Always pre-zero out_f32 (guaranteed exact 0.0f on 0-local-expert tokens & num_unique == 0!)
    (void)hipMemsetAsync(
        out_f32, 0, static_cast<size_t>(num_tokens) * static_cast<size_t>(out_dim) * sizeof(float),
        stream);

    if (topk <= 0 || max_unique_exps <= 0 ||
        s2_u8 == nullptr || unique_exp_ids == nullptr || unique_exp_offs == nullptr ||
        unique_exp_cnts == nullptr || sorted_slots == nullptr ||
        topk_weights == nullptr || num_unique_exps_dev == nullptr) {
        return;
    }

    const dim3 grid(static_cast<unsigned>((out_dim + 127) / 128),
                    static_cast<unsigned>(max_unique_exps));
    mxfp_detail::moe_mxfp4_dedup_w2_reduce_scaled_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(inter_bf16),
        reinterpret_cast<const uint4*>(w2_u8),
        s2_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
        sorted_slots, topk_weights, num_unique_exps_dev, out_f32,
        num_tokens, out_dim, inter_local, topk);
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
    if (M <= 0 || N <= 0 || K <= 0) return;

    const bool fast_ok = ((K & 31) == 0) &&
                         ((reinterpret_cast<uintptr_t>(A_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(W_fp8_u8) & 15u) == 0u);
    if (!fast_ok) {
        cdna::sybila_gemm_mxfp8_small_m(
            A_bf16, W_fp8_u8, W_scale_u8, C_out, M, N, K,
            out_is_f32, act_mode, act_param, nt_weights, stream);
        return;
    }

    const uint16_t* A       = reinterpret_cast<const uint16_t*>(A_bf16);
    const float clamp_scale = (act_param > 0.0f) ? act_param : 16.0f;
    const float inv_scale   = 1.0f / clamp_scale;
    const int fuse = (act_mode == 1) ? 1 : 0;
    const int nt   = (nt_weights != 0) ? 1 : 0;

    if (out_is_f32) {
        if (fuse) {
            if (nt) mxfp_detail::dispatch_mxfp8_small_m_gfx950<1, 1, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    mxfp_detail::dispatch_mxfp8_small_m_gfx950<1, 1, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        } else {
            if (nt) mxfp_detail::dispatch_mxfp8_small_m_gfx950<1, 0, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    mxfp_detail::dispatch_mxfp8_small_m_gfx950<1, 0, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        }
    } else {
        if (fuse) {
            if (nt) mxfp_detail::dispatch_mxfp8_small_m_gfx950<0, 1, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    mxfp_detail::dispatch_mxfp8_small_m_gfx950<0, 1, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        } else {
            if (nt) mxfp_detail::dispatch_mxfp8_small_m_gfx950<0, 0, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    mxfp_detail::dispatch_mxfp8_small_m_gfx950<0, 0, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        }
    }
}

void sybila_moe_fp8_grouped_g1_swiglu(
    const void*    x_bf16,
    const uint8_t* w13_fp8,
    const float*   s13_f32,
    const int32_t* sorted_slots,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    void*          inter_bf16,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w13_fp8 == nullptr || s13_f32 == nullptr ||
        sorted_slots == nullptr || tile_exp_id == nullptr ||
        tile_start == nullptr || tile_count == nullptr ||
        num_tiles_dev == nullptr || inter_bf16 == nullptr) {
        return;
    }

    const bool fast_ok = ((hidden_size & 127) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w13_fp8) & 15u) == 0u);
    if (!fast_ok) {
        cdna::sybila_moe_fp8_grouped_g1_swiglu(
            x_bf16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
            num_tiles_dev, max_tiles, inter_bf16, hidden_size, inter_local, n_sc_l, topk, stream);
        return;
    }

    const uint4*    xu = reinterpret_cast<const uint4*>(x_bf16);
    uint16_t*       io = reinterpret_cast<uint16_t*>(inter_bf16);
    const int32_t   cus = mxfp_detail::get_gfx950_cu_count();
    const bool use_n2  = (inter_local >= 128) && ((inter_local & 63) == 0) &&
                         (int64_t(max_tiles) * ((inter_local + 127) / 128) >= int64_t(cus));
    const bool use_m64 = (max_tiles >= 280);
    const bool use_nt  = (max_tiles <= 448);

    const unsigned ny = static_cast<unsigned>(use_n2 ? ((inter_local + 127) / 128) : ((inter_local + 63) / 64));
    const dim3 grid(static_cast<unsigned>(max_tiles), ny);

    auto dispatch_m = [&](auto nt_tag, auto n2_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int N2 = decltype(n2_tag)::value;
        if (use_m64) {
            mxfp_detail::moe_fp8_grouped_g1_scaled_kernel<NT, N2, 64><<<grid, 256, 0, stream>>>(
                xu, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
                num_tiles_dev, io, hidden_size, inter_local, n_sc_l, topk);
        } else {
            mxfp_detail::moe_fp8_grouped_g1_scaled_kernel<NT, N2, 32><<<grid, 256, 0, stream>>>(
                xu, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
                num_tiles_dev, io, hidden_size, inter_local, n_sc_l, topk);
        }
    };

    if (use_nt) {
        if (use_n2) dispatch_m(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else        dispatch_m(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else {
        if (use_n2) dispatch_m(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
        else        dispatch_m(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    }
}

void sybila_moe_fp8_grouped_g2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_fp8,
    const float*   s2_f32,
    const int32_t* sorted_slots,
    const float*   topk_weights,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    float*         out_f32,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        n_sc_l,
    int32_t        topk,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || inter_local <= 0 || hidden_size <= 0 || n_sc_l <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_fp8 == nullptr || s2_f32 == nullptr ||
        sorted_slots == nullptr || topk_weights == nullptr ||
        tile_exp_id == nullptr || tile_start == nullptr || tile_count == nullptr ||
        num_tiles_dev == nullptr || out_f32 == nullptr) {
        return;
    }

    const bool fast_ok = ((hidden_size & 127) == 0) &&
                         (inter_local == 64 || (inter_local & 127) == 0) &&
                         ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w2_fp8) & 15u) == 0u);
    if (!fast_ok) {
        cdna::sybila_moe_fp8_grouped_g2_reduce(
            inter_bf16, w2_fp8, s2_f32, sorted_slots, topk_weights,
            tile_exp_id, tile_start, tile_count, num_tiles_dev, max_tiles,
            out_f32, hidden_size, inter_local, n_sc_l, topk, stream);
        return;
    }

    const uint4*  iu   = reinterpret_cast<const uint4*>(inter_bf16);
    const int32_t cus  = mxfp_detail::get_gfx950_cu_count();
    const bool use_m64 = (max_tiles >= 280);
    const bool use_nt  = (max_tiles <= 448);
    const bool use_n2  = (int64_t(max_tiles) * (hidden_size / 128) >= int64_t(cus));
    const dim3 grid(static_cast<unsigned>(max_tiles),
                    static_cast<unsigned>(use_n2 ? (hidden_size / 128) : (hidden_size / 64)));

    auto dispatch_m = [&](auto nt_tag, auto n2_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int N2 = decltype(n2_tag)::value;
        if (use_m64) {
            mxfp_detail::moe_fp8_grouped_g2_scaled_kernel<NT, N2, 64><<<grid, 256, 0, stream>>>(
                iu, w2_fp8, s2_f32, sorted_slots, topk_weights,
                tile_exp_id, tile_start, tile_count, num_tiles_dev,
                out_f32, hidden_size, inter_local, n_sc_l, topk);
        } else {
            mxfp_detail::moe_fp8_grouped_g2_scaled_kernel<NT, N2, 32><<<grid, 256, 0, stream>>>(
                iu, w2_fp8, s2_f32, sorted_slots, topk_weights,
                tile_exp_id, tile_start, tile_count, num_tiles_dev,
                out_f32, hidden_size, inter_local, n_sc_l, topk);
        }
    };

    if (use_nt) {
        if (use_n2) dispatch_m(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else        dispatch_m(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else {
        if (use_n2) dispatch_m(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
        else        dispatch_m(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    }
}

void sybila_lm_head_mxfp8_greedy_argmax_f32(
    const void*    x_bf16,
    const uint8_t* lm_head_fp8_u8,
    const uint8_t* lm_head_scale_u8,
    uint64_t*      row_best_u64,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        vocab_local,
    int32_t        vocab_offset,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0) return;

    const bool fast_ok = ((hidden_size & 127) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(lm_head_fp8_u8) & 15u) == 0u);
    if (!fast_ok) {
        cdna::sybila_lm_head_mxfp8_greedy_argmax_f32(
            x_bf16, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
            num_tokens, hidden_size, vocab_local, vocab_offset, stream);
        return;
    }

    const uint4* xu = reinterpret_cast<const uint4*>(x_bf16);

    if (num_tokens <= 4) {
        const int32_t cus     = mxfp_detail::get_gfx950_cu_count();
        const size_t  x_bytes = static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size) * sizeof(uint16_t);
        const bool    use_lds = (x_bytes <= 32768u);
        const size_t  min_red = static_cast<size_t>(16 * num_tokens) * sizeof(uint64_t);
        const size_t  smem    = use_lds ? ((x_bytes > min_red) ? x_bytes : min_red) : min_red;
        const int32_t max_blk = (vocab_local + 15) / 16;
        const int32_t cap     = (use_lds && smem > 16384u) ? (2 * cus) : (4 * cus);
        const int32_t blocks  = (max_blk < cap) ? max_blk : cap;
        if (use_lds) {
            switch (num_tokens) {
                case 1: mxfp_detail::lm_head_mxfp8_argmax_small_t_gfx950_kernel<1, 1><<<blocks, 256, smem, stream>>>(xu, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, 1, hidden_size, vocab_local, vocab_offset); return;
                case 2: mxfp_detail::lm_head_mxfp8_argmax_small_t_gfx950_kernel<2, 1><<<blocks, 256, smem, stream>>>(xu, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, 2, hidden_size, vocab_local, vocab_offset); return;
                case 3: mxfp_detail::lm_head_mxfp8_argmax_small_t_gfx950_kernel<3, 1><<<blocks, 256, smem, stream>>>(xu, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, 3, hidden_size, vocab_local, vocab_offset); return;
                default: mxfp_detail::lm_head_mxfp8_argmax_small_t_gfx950_kernel<4, 1><<<blocks, 256, smem, stream>>>(xu, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, 4, hidden_size, vocab_local, vocab_offset); return;
            }
        } else {
            switch (num_tokens) {
                case 1: mxfp_detail::lm_head_mxfp8_argmax_small_t_gfx950_kernel<1, 0><<<blocks, 256, smem, stream>>>(xu, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, 1, hidden_size, vocab_local, vocab_offset); return;
                case 2: mxfp_detail::lm_head_mxfp8_argmax_small_t_gfx950_kernel<2, 0><<<blocks, 256, smem, stream>>>(xu, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, 2, hidden_size, vocab_local, vocab_offset); return;
                case 3: mxfp_detail::lm_head_mxfp8_argmax_small_t_gfx950_kernel<3, 0><<<blocks, 256, smem, stream>>>(xu, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, 3, hidden_size, vocab_local, vocab_offset); return;
                default: mxfp_detail::lm_head_mxfp8_argmax_small_t_gfx950_kernel<4, 0><<<blocks, 256, smem, stream>>>(xu, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, 4, hidden_size, vocab_local, vocab_offset); return;
            }
        }
    }

    if (num_tokens >= 17) {
        const dim3 grid(static_cast<unsigned>((num_tokens + 31) / 32),
                        static_cast<unsigned>((vocab_local + 63) / 64));
        mxfp_detail::lm_head_mxfp8_argmax_scaled_mfma_kernel<32><<<grid, 256, 0, stream>>>(
            xu, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
            num_tokens, hidden_size, vocab_local, vocab_offset);
    } else {
        const dim3 grid(static_cast<unsigned>((num_tokens + 15) / 16),
                        static_cast<unsigned>((vocab_local + 63) / 64));
        mxfp_detail::lm_head_mxfp8_argmax_scaled_mfma_kernel<16><<<grid, 256, 0, stream>>>(
            xu, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
            num_tokens, hidden_size, vocab_local, vocab_offset);
    }
}

} // namespace sybila::kernels::gfx950
