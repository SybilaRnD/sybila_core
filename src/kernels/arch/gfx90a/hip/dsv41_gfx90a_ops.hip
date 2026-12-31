// ============================================================================
// sybila_core: Tier-2 MI250 / MI250X (CDNA2 / gfx90a) Exclusive Kernels
//
// Powers the 124 self-contained AMDGCN .s -> .hsaco microkernels for DSV4.1:
//   1. sybila_prepack_mxfp8_nt2             (uint4[N/32,K/32,64] + u16[N/32,K/32,16])
//   2. sybila_dequant_mxfp8_packed_to_bf16  (zero-extra-VRAM prefill dequant NT1/NT2)
//   3. sybila_gemm_mxfp8_packed_medm        (17<=M<=128 MFMA directly on NT1/NT2!)
//   4. sybila_prepack_mxfp4_unified         (align=32 for dec_g1/g2 & mxfp4_g1/g2)
//   5. sybila_prepack_bf16_p16              (Zero-LDS router v22 MFMA-native prepack)
//   6. sybila_dsv41_router_topk_plan        (Pure-DPP TopK + tile_m=8/64 planner, -1 pad)
//   7. sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa (0-ULP fused split-K + Q/KV norm + SWA)
//   8. sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer (1-launch 3L DSpark SWA insert)
//   9. sybila_dspark_markov_step            (32-lane coalesced half-warp DPP Markov!)
//
// IRON gfx90a COMPILER & ISA RULES:
//   - Compiled ONLY for --offload-arch=gfx90a -fno-fast-math (FTZ=0!)
//   - 0 VGPR/SGPR spills & 0 B private_segment_fixed_size
// ============================================================================

#include "sybila/ops.h"
#include "kernels/api/kernel_ops.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <hip/hip_runtime.h>

namespace sybila::kernels::gfx90a {

namespace detail {

using Bf16x4 = short __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Exact IEEE-754 E4M3FN byte -> FP32 (handles normals, subnormals via FTZ=0 * 2^120, and NaN!)
__device__ __forceinline__ float fp8_e4m3fn_to_f32_exact(uint8_t b) {
    const uint32_t abs_b = static_cast<uint32_t>(b & 0x7Fu);
    if (abs_b == 0x7Fu) {
        return __builtin_bit_cast(float, 0x7FC00000u);
    }
    const uint32_t bits = (static_cast<uint32_t>(b & 0x80u) << 24) | (abs_b << 20);
    return __builtin_bit_cast(float, bits) * __builtin_bit_cast(float, 0x7B800000u);
}

// Fast branchless 4x E4M3FN bytes packed in u32 -> 4x BF16 (Bf16x4) for MFMA (0-ULP to .hsaco!)
__device__ __forceinline__ Bf16x4 unpack_4fp8_to_bf16x4(uint32_t p) {
    const float sc = __builtin_bit_cast(float, 0x7B800000u);
    const uint32_t b0 = (p)       & 0xFFu;
    const uint32_t b1 = (p >> 8)  & 0xFFu;
    const uint32_t b2 = (p >> 16) & 0xFFu;
    const uint32_t b3 = (p >> 24) & 0xFFu;
    const float f0 = __builtin_bit_cast(float, ((b0 & 0x80u) << 24) | ((b0 & 0x7Fu) << 20)) * sc;
    const float f1 = __builtin_bit_cast(float, ((b1 & 0x80u) << 24) | ((b1 & 0x7Fu) << 20)) * sc;
    const float f2 = __builtin_bit_cast(float, ((b2 & 0x80u) << 24) | ((b2 & 0x7Fu) << 20)) * sc;
    const float f3 = __builtin_bit_cast(float, ((b3 & 0x80u) << 24) | ((b3 & 0x7Fu) << 20)) * sc;
    const uint32_t u0 = (__builtin_bit_cast(uint32_t, f0) >> 16) |
                        (__builtin_bit_cast(uint32_t, f1) & 0xFFFF0000u);
    const uint32_t u1 = (__builtin_bit_cast(uint32_t, f2) >> 16) |
                        (__builtin_bit_cast(uint32_t, f3) & 0xFFFF0000u);
    return __builtin_bit_cast(Bf16x4, make_uint2(u0, u1));
}

__device__ __forceinline__ float ue8m0_to_f32_exact(uint8_t s) {
    const uint32_t bits = (s == 0u) ? 0x00400000u
                        : (s == 255u) ? 0x7FC00000u
                        : (static_cast<uint32_t>(s) << 23);
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float x) {
    const uint32_t u     = __builtin_bit_cast(uint32_t, x);
    const uint32_t sign  = (u >> 24) & 0x80u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
    if (abs_u < 0x3C800000u) {
        const float scaled = __builtin_bit_cast(float, abs_u) * 512.0f;
        const uint32_t m   = __builtin_bit_cast(uint32_t, scaled + 8388608.0f) & 0x7FFFFFu;
        if (m >= 8u) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | m);
    }
    const uint32_t exp_m   = abs_u - 0x3C000000u;
    const uint32_t lsb     = (exp_m >> 20) & 1u;
    const uint32_t rounded = exp_m + 0x7FFFFu + lsb;
    uint32_t code = rounded >> 20;
    if (code >= 0x7Eu) code = 0x7Eu;
    return static_cast<uint8_t>(sign | code);
}

template <int MASK>
__device__ __forceinline__ float shfl_xor_swz_f32(float v) {
    const int bits = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(bits, MASK));
}

template <int DPP_CTRL>
__device__ __forceinline__ float shfl_xor_dpp_f32(float v) {
    const int bits = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(bits, DPP_CTRL, 0xF, 0xF, true));
}

__device__ __forceinline__ float warp64_sum_f32(float v) {
    v += __shfl_xor(v, 32);
    v += shfl_xor_swz_f32<0x401F>(v);
    v += shfl_xor_swz_f32<0x201F>(v);
    v += shfl_xor_swz_f32<0x101F>(v);
    v += shfl_xor_dpp_f32<0x4E>(v);
    v += shfl_xor_dpp_f32<0xB1>(v);
    return v;
}

__device__ __forceinline__ float halfwarp32_sum_dpp(float v) {
    v += shfl_xor_dpp_f32<0xB1>(v);
    v += shfl_xor_dpp_f32<0x4E>(v);
    v += shfl_xor_swz_f32<0x101F>(v);
    v += shfl_xor_swz_f32<0x201F>(v);
    v += shfl_xor_swz_f32<0x401F>(v);
    return v;
}

__device__ __forceinline__ float hw_exp2(float x) {
    float r;
    asm volatile("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

__device__ __forceinline__ float hw_log2(float x) {
    float r;
    asm volatile("v_log_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

__device__ __forceinline__ float hw_sqrt(float x) {
    float r;
    asm volatile("v_sqrt_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

__device__ __forceinline__ float wave_max_f32_dpp(float v) {
    uint32_t vi = __builtin_bit_cast(uint32_t, v);
    uint32_t oi = __builtin_amdgcn_update_dpp(vi, vi, 0xB1, 0xF, 0xF, false);
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    vi = __builtin_bit_cast(uint32_t, v);
    oi = __builtin_amdgcn_update_dpp(vi, vi, 0x4E, 0xF, 0xF, false);
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    vi = __builtin_bit_cast(uint32_t, v);
    oi = __builtin_amdgcn_update_dpp(vi, vi, 0x114, 0xF, 0xF, false);
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    vi = __builtin_bit_cast(uint32_t, v);
    oi = __builtin_amdgcn_update_dpp(vi, vi, 0x118, 0xF, 0xF, false);
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    vi = __builtin_bit_cast(uint32_t, v);
    oi = __builtin_amdgcn_update_dpp(vi, vi, 0x142, 0xA, 0xF, false);
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    vi = __builtin_bit_cast(uint32_t, v);
    oi = __builtin_amdgcn_update_dpp(vi, vi, 0x143, 0xC, 0xF, false);
    v = fmaxf(v, __builtin_bit_cast(float, oi));
    vi = __builtin_bit_cast(uint32_t, v);
    const uint32_t res_u = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(vi), 63));
    return __builtin_bit_cast(float, res_u);
}

__device__ __forceinline__ uint32_t wave_min_u32_dpp(uint32_t v) {
    uint32_t o = __builtin_amdgcn_update_dpp(v, v, 0xB1, 0xF, 0xF, false);
    v = (v < o) ? v : o;
    o = __builtin_amdgcn_update_dpp(v, v, 0x4E, 0xF, 0xF, false);
    v = (v < o) ? v : o;
    o = __builtin_amdgcn_update_dpp(v, v, 0x114, 0xF, 0xF, false);
    v = (v < o) ? v : o;
    o = __builtin_amdgcn_update_dpp(v, v, 0x118, 0xF, 0xF, false);
    v = (v < o) ? v : o;
    o = __builtin_amdgcn_update_dpp(v, v, 0x142, 0xA, 0xF, false);
    v = (v < o) ? v : o;
    o = __builtin_amdgcn_update_dpp(v, v, 0x143, 0xC, 0xF, false);
    v = (v < o) ? v : o;
    return static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), 63));
}

__device__ __forceinline__ uint32_t dpp_wave_shr1_u32(uint32_t v) {
    return __builtin_amdgcn_mov_dpp(v, 0x138, 0xF, 0xF, true);
}

__device__ __forceinline__ uint32_t xor_u32_fast(uint32_t v, int j) {
    if (j == 1)      return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, true);
    if (j == 2)      return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, true);
    if (j == 4)      return __builtin_amdgcn_ds_swizzle(v, (4 << 10) | 0x1F);
    if (j == 8)      return __builtin_amdgcn_ds_swizzle(v, (8 << 10) | 0x1F);
    if (j == 16)     return __builtin_amdgcn_ds_swizzle(v, (16 << 10) | 0x1F);
    return __shfl_xor(v, 32);
}

__device__ __forceinline__ void swa_quant_store_block_u8(
    float xv, uint8_t* tok_data, uint8_t* tok_sc, int sub, int lane
) {
    float am = fabsf(xv);
    am = fmaxf(am, __shfl_xor(am, 32));
    am = fmaxf(am, shfl_xor_swz_f32<0x401F>(am));
    am = fmaxf(am, shfl_xor_swz_f32<0x201F>(am));
    am = fmaxf(am, shfl_xor_swz_f32<0x101F>(am));
    am = fmaxf(am, shfl_xor_dpp_f32<0x4E>(am));
    am = fmaxf(am, shfl_xor_dpp_f32<0xB1>(am));
    am = fmaxf(am, 1.0e-4f);

    const float raw_sc = am * (1.0f / 448.0f);
    const uint32_t ru  = __builtin_bit_cast(uint32_t, raw_sc);
    const int exp_i    = static_cast<int>((ru >> 23) & 0xFFu) - 127 + ((ru & 0x7FFFFFu) != 0u ? 1 : 0);
    int enc_i = exp_i + 127;
    if (enc_i < 0) enc_i = 0;
    if (enc_i > 255) enc_i = 255;

    const float inv_sc = (enc_i >= 254)
        ? 0.0f
        : __builtin_bit_cast(float, static_cast<uint32_t>(254 - enc_i) << 23);
    float scaled = xv * inv_sc;
    if (scaled > 448.0f)  scaled = 448.0f;
    if (scaled < -448.0f) scaled = -448.0f;
    tok_data[sub * 64 + lane] = f32_to_fp8_e4m3fn(scaled);
    if (lane == 0) tok_sc[sub] = static_cast<uint8_t>(enc_i);
}

__device__ __forceinline__ uint64_t pack_logit_id_u64(float v, uint32_t global_id) {
    if (isnan(v)) return 0ull;
    if (v == 0.0f) v = 0.0f;
    const uint32_t u   = __builtin_bit_cast(uint32_t, v);
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - global_id);
}

// ============================================================================
// 1. Prepack MXFP8 NT=2 (uint4[N/32, K/32, 64] + u16[N/32, K/32, 16])
// ============================================================================
__global__ __launch_bounds__(64)
void prepack_mxfp8_nt2_kernel(
    const uint8_t* __restrict__ w_in,
    const uint8_t* __restrict__ s_in,
    uint4*         __restrict__ w_out,
    uint16_t*      __restrict__ s_out,
    int32_t K
) {
    const int32_t kb       = static_cast<int32_t>(blockIdx.x);
    const int32_t ng32     = static_cast<int32_t>(blockIdx.y);
    const int32_t lane     = static_cast<int32_t>(threadIdx.x);
    const int32_t lcol     = lane & 15;
    const int32_t lgrp     = lane >> 4;
    const int32_t kb_total = K >> 5;
    const int32_t n0       = ng32 * 32 + lcol;
    const int32_t n1       = n0 + 16;

    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w_in + int64_t(n0) * K + int64_t(kb) * 32);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w_in + int64_t(n1) * K + int64_t(kb) * 32);
    const int64_t blk  = int64_t(ng32) * kb_total + kb;
    w_out[blk * 64 + lane] = make_uint4(p0[lgrp], p0[4 + lgrp], p1[lgrp], p1[4 + lgrp]);
    if (lgrp == 0) {
        const uint16_t s0 = static_cast<uint16_t>(s_in[int64_t(n0) * kb_total + kb]);
        const uint16_t s1 = static_cast<uint16_t>(s_in[int64_t(n1) * kb_total + kb]);
        s_out[blk * 16 + lcol] = static_cast<uint16_t>(s0 | (s1 << 8));
    }
}

// ============================================================================
// 2. Zero-Extra-VRAM Dequantize Packed MXFP8 (NT=1 or NT=2) -> BF16 [N, K]
// ============================================================================
__global__ __launch_bounds__(64)
void dequant_mxfp8_nt1_to_bf16_kernel(
    const uint2*   __restrict__ w_nt1,
    const uint8_t* __restrict__ s_nt1,
    uint16_t*      __restrict__ out_bf16,
    int32_t K
) {
    const int32_t kb       = static_cast<int32_t>(blockIdx.x);
    const int32_t ng16     = static_cast<int32_t>(blockIdx.y);
    const int32_t lane     = static_cast<int32_t>(threadIdx.x);
    const int32_t lcol     = lane & 15;
    const int32_t lgrp     = lane >> 4;
    const int32_t kb_total = K >> 5;
    const int32_t n0       = ng16 * 16 + lcol;
    const int64_t blk      = int64_t(ng16) * kb_total + kb;

    const uint2 w2 = w_nt1[blk * 64 + lane];
    const float sc = ue8m0_to_f32_exact(s_nt1[blk * 16 + lcol]);

    auto cvt4 = [&](uint32_t p) -> uint2 {
        const uint16_t b0 = f32_to_bf16_rne(fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(p)) * sc);
        const uint16_t b1 = f32_to_bf16_rne(fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(p >> 8)) * sc);
        const uint16_t b2 = f32_to_bf16_rne(fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(p >> 16)) * sc);
        const uint16_t b3 = f32_to_bf16_rne(fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(p >> 24)) * sc);
        return make_uint2(uint32_t(b0) | (uint32_t(b1) << 16), uint32_t(b2) | (uint32_t(b3) << 16));
    };

    uint16_t* dst = out_bf16 + int64_t(n0) * K + int64_t(kb) * 32;
    *reinterpret_cast<uint2*>(dst + lgrp * 4)      = cvt4(w2.x);
    *reinterpret_cast<uint2*>(dst + 16 + lgrp * 4) = cvt4(w2.y);
}

__global__ __launch_bounds__(64)
void dequant_mxfp8_nt2_to_bf16_kernel(
    const uint4*    __restrict__ w_nt2,
    const uint16_t* __restrict__ s_nt2,
    uint16_t*       __restrict__ out_bf16,
    int32_t K
) {
    const int32_t kb       = static_cast<int32_t>(blockIdx.x);
    const int32_t ng32     = static_cast<int32_t>(blockIdx.y);
    const int32_t lane     = static_cast<int32_t>(threadIdx.x);
    const int32_t lcol     = lane & 15;
    const int32_t lgrp     = lane >> 4;
    const int32_t kb_total = K >> 5;
    const int32_t n0       = ng32 * 32 + lcol;
    const int32_t n1       = n0 + 16;
    const int64_t blk      = int64_t(ng32) * kb_total + kb;

    const uint4 w4    = w_nt2[blk * 64 + lane];
    const uint16_t sp = s_nt2[blk * 16 + lcol];
    const float sc0   = ue8m0_to_f32_exact(static_cast<uint8_t>(sp & 0xFFu));
    const float sc1   = ue8m0_to_f32_exact(static_cast<uint8_t>(sp >> 8));

    auto cvt4 = [](uint32_t p, float sc) -> uint2 {
        const uint16_t b0 = f32_to_bf16_rne(fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(p)) * sc);
        const uint16_t b1 = f32_to_bf16_rne(fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(p >> 8)) * sc);
        const uint16_t b2 = f32_to_bf16_rne(fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(p >> 16)) * sc);
        const uint16_t b3 = f32_to_bf16_rne(fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(p >> 24)) * sc);
        return make_uint2(uint32_t(b0) | (uint32_t(b1) << 16), uint32_t(b2) | (uint32_t(b3) << 16));
    };

    uint16_t* dst0 = out_bf16 + int64_t(n0) * K + int64_t(kb) * 32;
    uint16_t* dst1 = out_bf16 + int64_t(n1) * K + int64_t(kb) * 32;
    *reinterpret_cast<uint2*>(dst0 + lgrp * 4)      = cvt4(w4.x, sc0);
    *reinterpret_cast<uint2*>(dst0 + 16 + lgrp * 4) = cvt4(w4.y, sc0);
    *reinterpret_cast<uint2*>(dst1 + lgrp * 4)      = cvt4(w4.z, sc1);
    *reinterpret_cast<uint2*>(dst1 + 16 + lgrp * 4) = cvt4(w4.w, sc1);
}

// ============================================================================
// 3. Fast Medium-M (17 <= M <= 128) 4-Wave Split-K MFMA GEMM on Packed NT=1 / NT=2!
//    - Zero BF16 dequant, zero rocBLAS, zero atomics, 100% deterministic!
//    - Grid: dim3(N / (16 * LAYOUT_NT), (M + 15) / 16) -> 72..512 CTAs saturating all 104 CUs!
//    - Block: 256 threads (WK = 4 waves splitting K across BK = 128 per step)
//    - LDS = 8 KiB union (s_x[16][132] + red[4][16][16*LAYOUT_NT]) -> 4 CTAs/CU, 0 spills!
// ============================================================================
template <int LAYOUT_NT, int OUT_F32>
__global__ __launch_bounds__(256, 4)
void gemm_mxfp8_packed_medm_kernel(
    const uint16_t* __restrict__ X,
    const void*     __restrict__ W_packed,
    const void*     __restrict__ S_packed,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K
) {
    constexpr int STR = 132; // 132 BF16 = 264 B -> 8B aligned, bank-conflict-free ds_read_b64!
    __shared__ union {
        uint16_t x[16][STR];
        float    red[4][16][16 * LAYOUT_NT];
    } smem;

    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 6; // 0..3 (K-split wave!)
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;

    const int m_cta  = static_cast<int>(blockIdx.y) * 16;
    const int n_grp  = static_cast<int>(blockIdx.x);
    const int n_w    = n_grp * (16 * LAYOUT_NT);
    const int kb_tot = K >> 5;
    if (n_w >= N) return;

    // Cooperative X load: 256 threads x 8 BF16 (uint4) = 16 rows x 128 cols per K-step!
    const int xr = tid >> 4;       // 0..15
    const int xc = (tid & 15) * 8; // 0, 8, ..., 120
    const bool x_valid = (m_cta + xr < M);

    Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
    Float4 acc1 = {0.f, 0.f, 0.f, 0.f};

    for (int kb4 = 0; kb4 < kb_tot; kb4 += 4) {
        const int k_base = (kb4 << 5) + xc;
        const uint4 xv = (x_valid && k_base < K)
            ? *reinterpret_cast<const uint4*>(X + int64_t(m_cta + xr) * K + k_base)
            : make_uint4(0u, 0u, 0u, 0u);
        uint2* xd = reinterpret_cast<uint2*>(&smem.x[xr][xc]);
        xd[0] = make_uint2(xv.x, xv.y);
        xd[1] = make_uint2(xv.z, xv.w);
        __syncthreads();

        const int kb = kb4 + wave;
        if (kb < kb_tot) {
            const int k_off = wave * 32 + lgrp * 4;
            const Bf16x4 a0 = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&smem.x[lcol][k_off]));
            const Bf16x4 a1 = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&smem.x[lcol][k_off + 16]));
            const int64_t blk = int64_t(n_grp) * kb_tot + kb;

            if constexpr (LAYOUT_NT == 1) {
                const uint2 w2 = reinterpret_cast<const uint2*>(W_packed)[blk * 64 + lane];
                const float sc = ue8m0_to_f32_exact(reinterpret_cast<const uint8_t*>(S_packed)[blk * 16 + lcol]);
                Float4 t0 = {0.f, 0.f, 0.f, 0.f};
                t0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, unpack_4fp8_to_bf16x4(w2.x), t0, 0, 0, 0);
                t0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1, unpack_4fp8_to_bf16x4(w2.y), t0, 0, 0, 0);
                acc0[0] = fmaf(t0[0], sc, acc0[0]);
                acc0[1] = fmaf(t0[1], sc, acc0[1]);
                acc0[2] = fmaf(t0[2], sc, acc0[2]);
                acc0[3] = fmaf(t0[3], sc, acc0[3]);
            } else {
                const uint4 w4    = reinterpret_cast<const uint4*>(W_packed)[blk * 64 + lane];
                const uint16_t sp = reinterpret_cast<const uint16_t*>(S_packed)[blk * 16 + lcol];
                const float sc0   = ue8m0_to_f32_exact(static_cast<uint8_t>(sp & 0xFFu));
                const float sc1   = ue8m0_to_f32_exact(static_cast<uint8_t>(sp >> 8));
                Float4 t0 = {0.f, 0.f, 0.f, 0.f};
                t0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, unpack_4fp8_to_bf16x4(w4.x), t0, 0, 0, 0);
                t0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1, unpack_4fp8_to_bf16x4(w4.y), t0, 0, 0, 0);
                Float4 t1 = {0.f, 0.f, 0.f, 0.f};
                t1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, unpack_4fp8_to_bf16x4(w4.z), t1, 0, 0, 0);
                t1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1, unpack_4fp8_to_bf16x4(w4.w), t1, 0, 0, 0);
                acc0[0] = fmaf(t0[0], sc0, acc0[0]);
                acc0[1] = fmaf(t0[1], sc0, acc0[1]);
                acc0[2] = fmaf(t0[2], sc0, acc0[2]);
                acc0[3] = fmaf(t0[3], sc0, acc0[3]);
                acc1[0] = fmaf(t1[0], sc1, acc1[0]);
                acc1[1] = fmaf(t1[1], sc1, acc1[1]);
                acc1[2] = fmaf(t1[2], sc1, acc1[2]);
                acc1[3] = fmaf(t1[3], sc1, acc1[3]);
            }
        }
        __syncthreads();
    }

    // Deterministic 4-wave LDS reduction (0 atomics, coalesced stores!)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem.red[wave][lgrp * 4 + i][lcol] = acc0[i];
        if constexpr (LAYOUT_NT == 2) {
            smem.red[wave][lgrp * 4 + i][16 + lcol] = acc1[i];
        }
    }
    __syncthreads();

    const int r_loc = tid >> 4; // 0..15
    const int c_loc = tid & 15; // 0..15
    const int r_glb = m_cta + r_loc;
    if (r_glb < M) {
        const float s0 = (smem.red[0][r_loc][c_loc] + smem.red[1][r_loc][c_loc]) +
                         (smem.red[2][r_loc][c_loc] + smem.red[3][r_loc][c_loc]);
        const int n0 = n_w + c_loc;
        if (n0 < N) {
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(r_glb) * N + n0] = s0;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(r_glb) * N + n0] = f32_to_bf16_rne(s0);
            }
        }
        if constexpr (LAYOUT_NT == 2) {
            const float s1 = (smem.red[0][r_loc][16 + c_loc] + smem.red[1][r_loc][16 + c_loc]) +
                             (smem.red[2][r_loc][16 + c_loc] + smem.red[3][r_loc][16 + c_loc]);
            const int n1 = n0 + 16;
            if (n1 < N) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(C_out)[int64_t(r_glb) * N + n1] = s1;
                } else {
                    reinterpret_cast<uint16_t*>(C_out)[int64_t(r_glb) * N + n1] = f32_to_bf16_rne(s1);
                }
            }
        }
    }
}

// ============================================================================
// 4. Prepack MXFP4 Unified (align=32: uint2[E, N/32, K/32, 64] + u8[E, N/32, K/32, 32])
// ============================================================================
__global__ __launch_bounds__(64)
void prepack_mxfp4_unified_kernel(
    const uint8_t* __restrict__ w_in,
    const uint8_t* __restrict__ s_in,
    uint2*         __restrict__ w_out,
    uint8_t*       __restrict__ s_out,
    int32_t N, int32_t K
) {
    const int32_t col = static_cast<int32_t>(threadIdx.x);
    if (col >= 32) return;
    const int32_t kb     = static_cast<int32_t>(blockIdx.x);
    const int32_t ng     = static_cast<int32_t>(blockIdx.y);
    const int32_t e      = static_cast<int32_t>(blockIdx.z);
    const int32_t kb_tot = K >> 5;
    const int32_t ng_tot = N >> 5;
    const int32_t k_half = K >> 1;
    const int32_t n      = ng * 32 + col;

    const int64_t row_idx = int64_t(e) * N + n;
    const uint16_t* src   = reinterpret_cast<const uint16_t*>(w_in + row_idx * k_half + int64_t(kb) * 16);
    const uint16_t s0 = src[0], s1 = src[1], s2 = src[2], s3 = src[3];
    const uint16_t s4 = src[4], s5 = src[5], s6 = src[6], s7 = src[7];

    const uint2 lo = make_uint2(uint32_t(s0) | (uint32_t(s2) << 16), uint32_t(s4) | (uint32_t(s6) << 16));
    const uint2 hi = make_uint2(uint32_t(s1) | (uint32_t(s3) << 16), uint32_t(s5) | (uint32_t(s7) << 16));

    const int64_t base = (int64_t(e) * ng_tot + ng) * kb_tot + kb;
    w_out[base * 64 + col]      = lo;
    w_out[base * 64 + 32 + col] = hi;
    s_out[base * 32 + col]      = s_in[row_idx * kb_tot + kb];
}

// ============================================================================
// 5. Prepack BF16 p16 ([N/16, K/32, 64] uint4) for Zero-LDS Router v22 .hsaco
// ============================================================================
__global__ __launch_bounds__(64)
void prepack_bf16_p16_kernel(
    const uint16_t* __restrict__ w_in,
    uint4*          __restrict__ w_out,
    int32_t K
) {
    const int32_t kb     = static_cast<int32_t>(blockIdx.x);
    const int32_t nt     = static_cast<int32_t>(blockIdx.y);
    const int32_t lane   = static_cast<int32_t>(threadIdx.x);
    const int32_t lcol   = lane & 15;
    const int32_t lgrp   = lane >> 4;
    const int32_t kb_tot = K >> 5;

    const uint16_t* row = w_in + int64_t(nt * 16 + lcol) * K + int64_t(kb) * 32;
    const uint2 lo = *reinterpret_cast<const uint2*>(row + lgrp * 4);
    const uint2 hi = *reinterpret_cast<const uint2*>(row + 16 + lgrp * 4);
    w_out[(int64_t(nt) * kb_tot + kb) * 64 + lane] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

// ============================================================================
// 6. DSV4.1 Pure-DPP Router Reduce + SqrtSoftplus + TopK + Tile Planner (-1 pad)
// ============================================================================
template <int E_FIXED, int TOPK, int SPLITS>
__global__ __launch_bounds__(E_FIXED)
void dsv41_router_reduce_topk_kernel(
    const float* __restrict__ partial_f32, // [splits, T, E]
    const float* __restrict__ bias_f32,    // [E] nullable
    int32_t*     __restrict__ topk_ids,    // [T, TOPK]
    float*       __restrict__ topk_weights,// [T, TOPK]
    int32_t T, int32_t n_splits, float routed_scale
) {
    constexpr int NWAVES = E_FIXED / 64;
    const int t    = static_cast<int>(blockIdx.x);
    const int e    = static_cast<int>(threadIdx.x);
    const int wave = e >> 6;
    const int lane = e & 63;
    if (t >= T) return;

    const int64_t sp_stride = int64_t(T) * E_FIXED;
    const float* p = partial_f32 + int64_t(t) * E_FIXED + e;
    float acc = p[0];
    if constexpr (SPLITS > 0) {
        #pragma unroll
        for (int s = 1; s < SPLITS; ++s) acc += p[int64_t(s) * sp_stride];
    } else {
        for (int s = 1; s < n_splits; ++s) acc += p[int64_t(s) * sp_stride];
    }

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    const float absx   = fabsf(acc);
    const float spv_lo = fmaf(hw_log2(1.0f + hw_exp2(-absx * LOG2E)), LN2, fmaxf(acc, 0.0f));
    const float spv    = (acc > 20.0f) ? acc : spv_lo;
    const float wt     = hw_sqrt(spv);
    const float bv     = (bias_f32 != nullptr) ? bias_f32[e] : 0.0f;
    float sc = wt + bv;
    if (sc != sc) sc = -1.0e30f;

    __shared__ float    s_wmax[NWAVES];
    __shared__ uint32_t s_widx[NWAVES];
    __shared__ int32_t  s_ids[TOPK];
    __shared__ float    s_wts[TOPK];

    float w_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        const float wmax = wave_max_f32_dpp(sc);
        const uint32_t cand = (sc == wmax) ? static_cast<uint32_t>(e) : 0xFFFFFFFFu;
        const uint32_t widx = wave_min_u32_dpp(cand);
        if (lane == 0) {
            s_wmax[wave] = wmax;
            s_widx[wave] = widx;
        }
        __syncthreads();

        float gmax = s_wmax[0];
        uint32_t gidx = s_widx[0];
        #pragma unroll
        for (int w = 1; w < NWAVES; ++w) {
            const float vm = s_wmax[w];
            const uint32_t vi = s_widx[w];
            if (vm > gmax || (vm == gmax && vi < gidx)) {
                gmax = vm;
                gidx = vi;
            }
        }
        if (static_cast<uint32_t>(e) == gidx) {
            s_ids[k] = e;
            s_wts[k] = wt;
            sc = -1.0e30f;
        }
        __syncthreads();
    }

    if (e == 0) {
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) w_sum += s_wts[k];
        const float inv = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            topk_ids[t * TOPK + k]     = s_ids[k];
            topk_weights[t * TOPK + k] = s_wts[k] * inv;
        }
    }
}

// 1-Wave 64-element bitonic planner (ZERO LDS, TL <= 64, tile_m = 8, pads exp_ids = -1!)
__global__ __launch_bounds__(64)
void plan_tiles_wave64_hsaco_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts,
    int32_t* __restrict__ order,
    int32_t TL, int32_t max_tiles
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int32_t raw = (lane < TL) ? topk_ids[lane] : -1;
    const uint32_t e_u = (lane < TL && raw >= 0) ? static_cast<uint32_t>(raw) : 0x7FFFFFu;
    uint32_t key = (e_u << 8) | static_cast<uint32_t>(lane);

    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint32_t partner = xor_u32_fast(key, j);
            const bool take_max = (((lane & k) == 0) == ((lane & j) != 0));
            const uint32_t mx = (key > partner) ? key : partner;
            const uint32_t mn = (key < partner) ? key : partner;
            key = take_max ? mx : mn;
        }
    }

    const uint32_t sorted_e = key >> 8;
    const int32_t sorted_sl = static_cast<int32_t>(key & 0xFFu);
    if (lane < TL) order[lane] = sorted_sl;

    const bool valid = (sorted_e < 0x7FFFFFu);
    const uint32_t prev_e = dpp_wave_shr1_u32(sorted_e);
    const bool is_start = valid && (lane == 0 || sorted_e != prev_e);

    const uint64_t valid_mask = __ballot(valid);
    const uint64_t start_mask = __ballot(is_start);
    const int n_valid  = __popcll(valid_mask);
    const int n_groups = __popcll(start_mask);

    int run_len = 0;
    if (is_start) {
        const uint64_t above_mask = (lane >= 63) ? 0ULL : (start_mask & ~((1ULL << (lane + 1)) - 1ULL));
        const int end_pos = above_mask ? (__ffsll(static_cast<unsigned long long>(above_mask)) - 1) : n_valid;
        run_len = end_pos - lane;
    }

    const bool need_split = (__ballot(is_start && run_len > 8) != 0ULL);
    int total_g = n_groups;
    if (!need_split) {
        if (is_start) {
            const uint64_t below_mask = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
            const int g = __popcll(start_mask & below_mask);
            if (g < max_tiles) {
                exp_ids[g]  = static_cast<int32_t>(sorted_e);
                grp_offs[g] = lane;
                grp_cnts[g] = run_len;
            }
        }
    } else {
        int ch = is_start ? ((run_len + 7) >> 3) : 0;
        int inc = ch;
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            const int tv = __shfl_up(inc, off);
            if (lane >= off) inc += tv;
        }
        total_g = __builtin_amdgcn_readlane(inc, 63);
        if (is_start) {
            const int g0 = inc - ch;
            for (int c = 0; c < ch; ++c) {
                if (g0 + c < max_tiles) {
                    exp_ids[g0 + c]  = static_cast<int32_t>(sorted_e);
                    grp_offs[g0 + c] = lane + c * 8;
                    grp_cnts[g0 + c] = min(8, run_len - c * 8);
                }
            }
        }
    }

    for (int g = total_g + lane; g < max_tiles; g += 64) {
        exp_ids[g]  = -1;
        grp_offs[g] = 0;
        grp_cnts[g] = 0;
    }
}

__device__ __forceinline__ int32_t scan512_exclusive(int32_t val, int32_t* s_wsums, int32_t& total_out) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    int32_t x = val;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const int32_t y = __shfl_up(x, off);
        if (lane >= off) x += y;
    }
    if (lane == 63) s_wsums[wave] = x;
    __syncthreads();
    if (wave == 0 && lane < 8) {
        int32_t w = s_wsums[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int32_t y = __shfl_up(w, off);
            if (lane >= off) w += y;
        }
        s_wsums[lane] = w;
    }
    __syncthreads();
    total_out = s_wsums[7];
    const int32_t w_off = (wave > 0) ? s_wsums[wave - 1] : 0;
    return (x - val) + w_off;
}

// Single-CTA 512-thread planner for E <= 512, arbitrary TL, tile_m = 8 or 64, pads unused exp_ids = -1!
__global__ __launch_bounds__(512, 1)
void plan_tiles_512_hsaco_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t TL, int32_t E, int32_t tile_m, int32_t max_tiles,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts,
    int32_t* __restrict__ order
) {
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_wsums_off[8];
    __shared__ int32_t s_wsums_tile[8];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < TL; i += 512) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int cnt = (tid < E) ? s_cnt[tid] : 0;
    int32_t total_valid = 0;
    const int off = scan512_exclusive(cnt, s_wsums_off, total_valid);

    const int n_tiles_e = (cnt > 0) ? ((cnt + tile_m - 1) / tile_m) : 0;
    int32_t total_tiles = 0;
    const int tile_base = scan512_exclusive(n_tiles_e, s_wsums_tile, total_tiles);

    if (tid < E) {
        if (exp_counts)  exp_counts[tid]  = cnt;
        if (exp_offsets) exp_offsets[tid] = off;
        s_cur[tid] = off;
        for (int t = 0; t < n_tiles_e; ++t) {
            const int idx = tile_base + t;
            if (idx < max_tiles) {
                const int rem = cnt - t * tile_m;
                exp_ids[idx]  = tid;
                grp_offs[idx] = off + t * tile_m;
                grp_cnts[idx] = (rem < tile_m) ? rem : tile_m;
            }
        }
    }
    if (tid == 0 && exp_offsets) exp_offsets[E] = total_valid;
    for (int idx = total_tiles + tid; idx < max_tiles; idx += 512) {
        exp_ids[idx]  = -1;
        grp_offs[idx] = 0;
        grp_cnts[idx] = 0;
    }
    __syncthreads();

    for (int i = tid; i < TL; i += 512) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E) {
            const int pos = atomicAdd(&s_cur[e], 1);
            order[pos] = i;
        }
    }
}

// ============================================================================
// 7. Fused Split-K Reduce + Split[1280|512] + Q/KV RMSNorm + Direct SWA Insert
// ============================================================================
template <int SPLITS>
__global__ __launch_bounds__(256)
void reduce_splitk_wqa_qkv_norm_swa_kernel(
    const float*    __restrict__ partial,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ kv_weight,
    uint16_t*       __restrict__ q_out,
    uint16_t*       __restrict__ kv_out,
    uint8_t*        __restrict__ swa_cache,
    const int64_t*  __restrict__ swa_slots,
    const int64_t*  __restrict__ positions,
    const float*    __restrict__ cos_sin,
    int32_t M, int32_t n_splits,
    int32_t block_size, int64_t blk_stride, int64_t cs_stride,
    float q_eps, float kv_eps
) {
    constexpr int TOTAL_N = 1792;
    constexpr int Q_DIM   = 1280;
    constexpr int KV_DIM  = 512;

    const int row  = static_cast<int>(blockIdx.x);
    const int kind = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int64_t sp_stride = int64_t(M) * TOTAL_N;

    __shared__ float    s_sum[4];
    __shared__ uint16_t s_kv[KV_DIM];

    if (kind == 0) {
        if (q_out == nullptr) return;
        uint16_t qw[5];
        #pragma unroll
        for (int u = 0; u < 5; ++u) qw[u] = q_weight[u * 256 + tid];

        const float* p_row = partial + int64_t(row) * TOTAL_N + tid;
        float acc[5];
        #pragma unroll
        for (int u = 0; u < 5; ++u) acc[u] = p_row[u * 256];

        if constexpr (SPLITS > 0) {
            #pragma unroll
            for (int s = 1; s < SPLITS; ++s) {
                const float* ps = p_row + int64_t(s) * sp_stride;
                acc[0] += ps[0];
                acc[1] += ps[256];
                acc[2] += ps[512];
                acc[3] += ps[768];
                acc[4] += ps[1024];
            }
        } else {
            for (int s = 1; s < n_splits; ++s) {
                const float* ps = p_row + int64_t(s) * sp_stride;
                acc[0] += ps[0];
                acc[1] += ps[256];
                acc[2] += ps[512];
                acc[3] += ps[768];
                acc[4] += ps[1024];
            }
        }

        float vals[5];
        float sq = 0.0f;
        #pragma unroll
        for (int u = 0; u < 5; ++u) {
            const float v_bf = bf16_to_f32(f32_to_bf16_rne(acc[u]));
            vals[u] = v_bf;
            sq += v_bf * v_bf;
        }
        const float ws = warp64_sum_f32(sq);
        if (lane == 0) s_sum[wave] = ws;
        __syncthreads();
        const float tot  = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        const float rstd = rsqrtf(tot * (1.0f / float(Q_DIM)) + q_eps);
        uint16_t* dst    = q_out + int64_t(row) * Q_DIM + tid;
        #pragma unroll
        for (int u = 0; u < 5; ++u) {
            dst[u * 256] = f32_to_bf16_rne((vals[u] * rstd) * bf16_to_f32(qw[u]));
        }
    } else {
        const uint16_t kw0 = kv_weight[tid];
        const uint16_t kw1 = kv_weight[256 + tid];
        const float* p_row = partial + int64_t(row) * TOTAL_N + Q_DIM + tid;
        float a0 = p_row[0];
        float a1 = p_row[256];
        if constexpr (SPLITS > 0) {
            #pragma unroll
            for (int s = 1; s < SPLITS; ++s) {
                const float* ps = p_row + int64_t(s) * sp_stride;
                a0 += ps[0];
                a1 += ps[256];
            }
        } else {
            for (int s = 1; s < n_splits; ++s) {
                const float* ps = p_row + int64_t(s) * sp_stride;
                a0 += ps[0];
                a1 += ps[256];
            }
        }
        const float v0 = bf16_to_f32(f32_to_bf16_rne(a0));
        const float v1 = bf16_to_f32(f32_to_bf16_rne(a1));

        const float ws = warp64_sum_f32(v0 * v0 + v1 * v1);
        if (lane == 0) s_sum[wave] = ws;
        __syncthreads();
        const float tot  = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
        const float rstd = rsqrtf(tot * (1.0f / float(KV_DIM)) + kv_eps);

        const uint16_t kv_b0 = f32_to_bf16_rne((v0 * rstd) * bf16_to_f32(kw0));
        const uint16_t kv_b1 = f32_to_bf16_rne((v1 * rstd) * bf16_to_f32(kw1));

        if (kv_out != nullptr) {
            uint16_t* dst = kv_out + int64_t(row) * KV_DIM + tid;
            dst[0]   = kv_b0;
            dst[256] = kv_b1;
        }

        if (swa_cache != nullptr && swa_slots != nullptr &&
            positions != nullptr && cos_sin != nullptr && block_size > 0) {
            const int64_t slot_idx = swa_slots[row];
            if (slot_idx >= 0) {
                s_kv[tid]       = kv_b0;
                s_kv[256 + tid] = kv_b1;
                __syncthreads();

                const int64_t blk_idx    = (block_size == 32) ? (slot_idx >> 5) : (slot_idx / block_size);
                const int     pos_in_blk = (block_size == 32) ? int(slot_idx & 31) : int(slot_idx - blk_idx * block_size);
                uint8_t* blk_ptr  = swa_cache + blk_idx * blk_stride;
                uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
                uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;

                swa_quant_store_block_u8(bf16_to_f32(s_kv[wave * 64 + lane]), tok_data, tok_sc, wave, lane);

                const int sub = wave + 4;
                const float xv = bf16_to_f32(s_kv[sub * 64 + lane]);
                if (sub < 7) {
                    swa_quant_store_block_u8(xv, tok_data, tok_sc, sub, lane);
                } else {
                    int64_t pos = positions[row];
                    if (pos < 0) pos = 0;
                    const int pair = lane >> 1;
                    const float c  = cos_sin[pos * cs_stride + pair];
                    const float s  = cos_sin[pos * cs_stride + 32 + pair];
                    const float partner = shfl_xor_dpp_f32<0xB1>(xv);
                    const float yv = (lane & 1) ? (xv * c + partner * s) : (xv * c - partner * s);
                    reinterpret_cast<uint16_t*>(tok_data + 448)[lane] = f32_to_bf16_rne(yv);
                    if (lane == 0) tok_sc[7] = 0;
                }
            }
        }
    }
}

// ============================================================================
// 8. Fused 3-Layer DSpark Context-KV Split-K Reduce + RMSNorm + SWA Insert
// ============================================================================
template <int SPLITS>
__global__ __launch_bounds__(256)
void reduce_splitk_dspark_ctx_kv_3layer_kernel(
    const float*    __restrict__ partial, // [splits, M, 1536]
    const uint16_t* __restrict__ kv_w0,
    const uint16_t* __restrict__ kv_w1,
    const uint16_t* __restrict__ kv_w2,
    uint8_t*        __restrict__ swa0,
    uint8_t*        __restrict__ swa1,
    uint8_t*        __restrict__ swa2,
    const int64_t*  __restrict__ swa_slots,
    const int64_t*  __restrict__ positions,
    const float*    __restrict__ cos_sin,
    int32_t M, int32_t n_splits,
    int32_t block_size, int64_t blk_stride, int64_t cs_stride,
    float eps
) {
    constexpr int TOTAL_N = 1536;
    constexpr int KV_DIM  = 512;

    const int row  = static_cast<int>(blockIdx.x);
    const int dl   = static_cast<int>(blockIdx.y); // 0, 1, 2
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int64_t slot_idx = swa_slots[row];
    if (slot_idx < 0) return;

    const uint16_t* kv_w = (dl == 0) ? kv_w0 : ((dl == 1) ? kv_w1 : kv_w2);
    uint8_t* swa_cache   = (dl == 0) ? swa0  : ((dl == 1) ? swa1  : swa2);
    if (!kv_w || !swa_cache) return;

    const int64_t sp_stride = int64_t(M) * TOTAL_N;
    const float* p_row = partial + int64_t(row) * TOTAL_N + dl * KV_DIM + tid;
    float a0 = p_row[0];
    float a1 = p_row[256];
    if constexpr (SPLITS > 0) {
        #pragma unroll
        for (int s = 1; s < SPLITS; ++s) {
            const float* ps = p_row + int64_t(s) * sp_stride;
            a0 += ps[0];
            a1 += ps[256];
        }
    } else {
        for (int s = 1; s < n_splits; ++s) {
            const float* ps = p_row + int64_t(s) * sp_stride;
            a0 += ps[0];
            a1 += ps[256];
        }
    }

    const float v0 = bf16_to_f32(f32_to_bf16_rne(a0));
    const float v1 = bf16_to_f32(f32_to_bf16_rne(a1));

    __shared__ float    s_sum[4];
    __shared__ uint16_t s_kv[KV_DIM];

    const float ws = warp64_sum_f32(v0 * v0 + v1 * v1);
    if (lane == 0) s_sum[wave] = ws;
    __syncthreads();
    const float tot  = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    const float rstd = rsqrtf(tot * (1.0f / float(KV_DIM)) + eps);

    s_kv[tid]       = f32_to_bf16_rne((v0 * rstd) * bf16_to_f32(kv_w[tid]));
    s_kv[256 + tid] = f32_to_bf16_rne((v1 * rstd) * bf16_to_f32(kv_w[256 + tid]));
    __syncthreads();

    const int64_t blk_idx    = (block_size == 32) ? (slot_idx >> 5) : (slot_idx / block_size);
    const int     pos_in_blk = (block_size == 32) ? int(slot_idx & 31) : int(slot_idx - blk_idx * block_size);
    uint8_t* blk_ptr  = swa_cache + blk_idx * blk_stride;
    uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
    uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;

    swa_quant_store_block_u8(bf16_to_f32(s_kv[wave * 64 + lane]), tok_data, tok_sc, wave, lane);

    const int sub = wave + 4;
    const float xv = bf16_to_f32(s_kv[sub * 64 + lane]);
    if (sub < 7) {
        swa_quant_store_block_u8(xv, tok_data, tok_sc, sub, lane);
    } else {
        int64_t pos = positions[row];
        if (pos < 0) pos = 0;
        const int pair = lane >> 1;
        const float c  = cos_sin[pos * cs_stride + pair];
        const float s  = cos_sin[pos * cs_stride + 32 + pair];
        const float partner = shfl_xor_dpp_f32<0xB1>(xv);
        const float yv = (lane & 1) ? (xv * c + partner * s) : (xv * c - partner * s);
        reinterpret_cast<uint16_t*>(tok_data + 448)[lane] = f32_to_bf16_rne(yv);
        if (lane == 0) tok_sc[7] = 0;
    }
}

// ============================================================================
// 9. Coalesced 32-Lane Half-Warp DPP Markov Step (Rank=256, ~12x faster!)
//    Each half-warp (32 lanes) loads 32 x uint4 = 512 B (full 256-dim row!)
//    in 1 coalesced transaction + 5-op pure DPP/swizzle reduction!
// ============================================================================
__global__ __launch_bounds__(256)
void dspark_markov_commit_only_kernel(
    const int32_t* __restrict__ prev_tokens,
    int32_t*       __restrict__ draft_tokens,
    int32_t num_reqs, int32_t spec_k, int32_t commit_col
) {
    const int r = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (r < num_reqs && commit_col >= 0 && commit_col < spec_k) {
        draft_tokens[r * spec_k + commit_col] = prev_tokens[r];
    }
}

__global__ __launch_bounds__(256, 4)
void dspark_markov_step_coalesced256_kernel(
    float*          __restrict__ local_logits_f32,
    const uint16_t* __restrict__ markov_embed_bf16,
    const uint16_t* __restrict__ markov_head_bf16,
    const int32_t*  __restrict__ prev_tokens,
    int32_t*        __restrict__ draft_tokens,
    uint64_t*       __restrict__ row_best_u64,
    int32_t num_reqs, int32_t spec_k, int32_t step_idx,
    int32_t vocab_size, int32_t vocab_local, int32_t vocab_offset,
    int32_t commit_prev_to_drafts, int32_t write_logits_only
) {
    const int r     = static_cast<int>(blockIdx.x);
    const int blk   = static_cast<int>(blockIdx.y);
    const int nblk  = static_cast<int>(gridDim.y);
    const int tid   = static_cast<int>(threadIdx.x); // 0..255
    const int hw    = tid >> 5;                      // 0..7 (8 half-warps/CTA)
    const int hlane = tid & 31;                      // 0..31 (each owns 8 dims of 256!)
    if (r >= num_reqs) return;

    int32_t prev_tok = prev_tokens[r];
    if (commit_prev_to_drafts && step_idx > 0 && blk == 0 && tid == 0 && draft_tokens != nullptr) {
        draft_tokens[r * spec_k + (step_idx - 1)] = prev_tok;
    }
    if (prev_tok < 0 || prev_tok >= vocab_size) prev_tok = 0;

    // Each hlane loads its 8 BF16 elements of embed[prev_tok] directly into registers (0 LDS!)
    float ef[8];
    const uint4 e_u4 = reinterpret_cast<const uint4*>(markov_embed_bf16 + int64_t(prev_tok) * 256)[hlane];
    ef[0] = bf16_to_f32(static_cast<uint16_t>(e_u4.x & 0xFFFFu));
    ef[1] = bf16_to_f32(static_cast<uint16_t>(e_u4.x >> 16));
    ef[2] = bf16_to_f32(static_cast<uint16_t>(e_u4.y & 0xFFFFu));
    ef[3] = bf16_to_f32(static_cast<uint16_t>(e_u4.y >> 16));
    ef[4] = bf16_to_f32(static_cast<uint16_t>(e_u4.z & 0xFFFFu));
    ef[5] = bf16_to_f32(static_cast<uint16_t>(e_u4.z >> 16));
    ef[6] = bf16_to_f32(static_cast<uint16_t>(e_u4.w & 0xFFFFu));
    ef[7] = bf16_to_f32(static_cast<uint16_t>(e_u4.w >> 16));

    float* row_logits = local_logits_f32 + int64_t(r * spec_k + step_idx) * vocab_local;
    const uint4* head_u4 = reinterpret_cast<const uint4*>(markov_head_bf16);

    uint64_t best = 0ull;
    const int stride = nblk * 8;
    for (int v = blk * 8 + hw; v < vocab_local; v += stride) {
        const uint4 w = head_u4[int64_t(v) * 32 + hlane];
        float dot = 0.0f;
        dot = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), ef[0], dot);
        dot = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x >> 16)),     ef[1], dot);
        dot = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), ef[2], dot);
        dot = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y >> 16)),     ef[3], dot);
        dot = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), ef[4], dot);
        dot = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z >> 16)),     ef[5], dot);
        dot = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), ef[6], dot);
        dot = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w >> 16)),     ef[7], dot);
        dot = halfwarp32_sum_dpp(dot);
        if (hlane == 0) {
            const float bias = bf16_to_f32(f32_to_bf16_rne(dot));
            const float sc   = bf16_to_f32(f32_to_bf16_rne(row_logits[v] + bias));
            if (write_logits_only) {
                row_logits[v] = sc;
            } else {
                const uint64_t cand = pack_logit_id_u64(sc, static_cast<uint32_t>(vocab_offset + v));
                if (cand > best) best = cand;
            }
        }
    }

    if (!write_logits_only && row_best_u64 != nullptr) {
        __shared__ uint64_t s_best[8];
        if (hlane == 0) s_best[hw] = best;
        __syncthreads();
        if (tid == 0) {
            uint64_t g = s_best[0];
            #pragma unroll
            for (int i = 1; i < 8; ++i) {
                if (s_best[i] > g) g = s_best[i];
            }
            if (g > 0ull) {
                const uint64_t cur = __hip_atomic_load(&row_best_u64[r], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (g > cur) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&row_best_u64[r]),
                              static_cast<unsigned long long>(g));
                }
            }
        }
    }
}

} // namespace detail

// ============================================================================
// Public Tier-2 gfx90a Entry Points
// ============================================================================

void sybila_prepack_mxfp8_nt2(
    const void* w_in, const void* s_in,
    void* w_out, void* s_out,
    int32_t N, int32_t K, hipStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 31) != 0 || (K & 31) != 0 ||
        !w_in || !s_in || !w_out || !s_out) return;
    dim3 grid(static_cast<unsigned>(K >> 5), static_cast<unsigned>(N >> 5));
    detail::prepack_mxfp8_nt2_kernel<<<grid, 64, 0, stream>>>(
        static_cast<const uint8_t*>(w_in),
        static_cast<const uint8_t*>(s_in),
        static_cast<uint4*>(w_out),
        static_cast<uint16_t*>(s_out),
        K);
}

void sybila_dequant_mxfp8_packed_to_bf16(
    const void* w_packed, const void* s_packed,
    void* out_bf16, int32_t N, int32_t K, int32_t layout_nt, hipStream_t stream
) {
    if (N <= 0 || K <= 0 || (K & 31) != 0 || !w_packed || !s_packed || !out_bf16) return;
    if (layout_nt == 1 && (N & 15) == 0) {
        dim3 grid(static_cast<unsigned>(K >> 5), static_cast<unsigned>(N >> 4));
        detail::dequant_mxfp8_nt1_to_bf16_kernel<<<grid, 64, 0, stream>>>(
            static_cast<const uint2*>(w_packed),
            static_cast<const uint8_t*>(s_packed),
            static_cast<uint16_t*>(out_bf16), K);
    } else if (layout_nt == 2 && (N & 31) == 0) {
        dim3 grid(static_cast<unsigned>(K >> 5), static_cast<unsigned>(N >> 5));
        detail::dequant_mxfp8_nt2_to_bf16_kernel<<<grid, 64, 0, stream>>>(
            static_cast<const uint4*>(w_packed),
            static_cast<const uint16_t*>(s_packed),
            static_cast<uint16_t*>(out_bf16), K);
    }
}

void sybila_gemm_mxfp8_packed_medm(
    const void* x_bf16, const void* w_packed, const void* s_packed,
    void* out_ptr, int32_t M, int32_t N, int32_t K,
    int32_t layout_nt, int32_t out_is_f32, hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 ||
        !x_bf16 || !w_packed || !s_packed || !out_ptr) return;
    const unsigned gy = static_cast<unsigned>((M + 15) / 16);
    if (layout_nt == 1 && (N & 15) == 0) {
        const unsigned gx = static_cast<unsigned>(N >> 4);
        if (out_is_f32) {
            detail::gemm_mxfp8_packed_medm_kernel<1, 1><<<dim3(gx, gy), 256, 0, stream>>>(
                static_cast<const uint16_t*>(x_bf16), w_packed, s_packed, out_ptr, M, N, K);
        } else {
            detail::gemm_mxfp8_packed_medm_kernel<1, 0><<<dim3(gx, gy), 256, 0, stream>>>(
                static_cast<const uint16_t*>(x_bf16), w_packed, s_packed, out_ptr, M, N, K);
        }
    } else if (layout_nt == 2 && (N & 31) == 0) {
        const unsigned gx = static_cast<unsigned>(N >> 5);
        if (out_is_f32) {
            detail::gemm_mxfp8_packed_medm_kernel<2, 1><<<dim3(gx, gy), 256, 0, stream>>>(
                static_cast<const uint16_t*>(x_bf16), w_packed, s_packed, out_ptr, M, N, K);
        } else {
            detail::gemm_mxfp8_packed_medm_kernel<2, 0><<<dim3(gx, gy), 256, 0, stream>>>(
                static_cast<const uint16_t*>(x_bf16), w_packed, s_packed, out_ptr, M, N, K);
        }
    }
}

void sybila_prepack_mxfp4_unified(
    const void* w_in, const void* s_in,
    void* w_out, void* s_out,
    int32_t E, int32_t N, int32_t K, hipStream_t stream
) {
    if (E <= 0 || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 31) != 0 ||
        !w_in || !s_in || !w_out || !s_out) return;
    dim3 grid(static_cast<unsigned>(K >> 5), static_cast<unsigned>(N >> 5), static_cast<unsigned>(E));
    detail::prepack_mxfp4_unified_kernel<<<grid, 64, 0, stream>>>(
        static_cast<const uint8_t*>(w_in),
        static_cast<const uint8_t*>(s_in),
        static_cast<uint2*>(w_out),
        static_cast<uint8_t*>(s_out),
        N, K);
}

void sybila_prepack_bf16_p16(
    const void* w_in, void* w_out,
    int32_t N, int32_t K, hipStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 31) != 0 || !w_in || !w_out) return;
    dim3 grid(static_cast<unsigned>(K >> 5), static_cast<unsigned>(N >> 4));
    detail::prepack_bf16_p16_kernel<<<grid, 64, 0, stream>>>(
        static_cast<const uint16_t*>(w_in),
        static_cast<uint4*>(w_out), K);
}

void sybila_dsv41_router_topk_plan(
    const float* router_partial_f32, const float* bias_f32,
    int32_t* topk_ids, float* topk_weights,
    int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order,
    int32_t* exp_counts, int32_t* exp_offsets,
    int32_t T, int32_t E, int32_t topk, int32_t n_splits,
    int32_t tile_m, int32_t max_tiles, float routed_scale, hipStream_t stream
) {
    if (T <= 0 || E <= 0 || topk <= 0 || n_splits <= 0 ||
        !router_partial_f32 || !topk_ids || !topk_weights) return;

    if (E == 384 && topk == 6) {
        if (n_splits == 8) {
            detail::dsv41_router_reduce_topk_kernel<384, 6, 8><<<dim3(static_cast<unsigned>(T)), 384, 0, stream>>>(
                router_partial_f32, bias_f32, topk_ids, topk_weights, T, 8, routed_scale);
        } else if (n_splits == 1) {
            detail::dsv41_router_reduce_topk_kernel<384, 6, 1><<<dim3(static_cast<unsigned>(T)), 384, 0, stream>>>(
                router_partial_f32, bias_f32, topk_ids, topk_weights, T, 1, routed_scale);
        } else {
            detail::dsv41_router_reduce_topk_kernel<384, 6, 0><<<dim3(static_cast<unsigned>(T)), 384, 0, stream>>>(
                router_partial_f32, bias_f32, topk_ids, topk_weights, T, n_splits, routed_scale);
        }
    } else if (E == 128 && topk == 3) {
        if (n_splits == 8) {
            detail::dsv41_router_reduce_topk_kernel<128, 3, 8><<<dim3(static_cast<unsigned>(T)), 128, 0, stream>>>(
                router_partial_f32, bias_f32, topk_ids, topk_weights, T, 8, routed_scale);
        } else if (n_splits == 1) {
            detail::dsv41_router_reduce_topk_kernel<128, 3, 1><<<dim3(static_cast<unsigned>(T)), 128, 0, stream>>>(
                router_partial_f32, bias_f32, topk_ids, topk_weights, T, 1, routed_scale);
        } else {
            detail::dsv41_router_reduce_topk_kernel<128, 3, 0><<<dim3(static_cast<unsigned>(T)), 128, 0, stream>>>(
                router_partial_f32, bias_f32, topk_ids, topk_weights, T, n_splits, routed_scale);
        }
    } else {
        generic::sybila_dsv41_router_topk_plan(
            router_partial_f32, bias_f32, topk_ids, topk_weights,
            exp_ids, grp_offs, grp_cnts, order, exp_counts, exp_offsets,
            T, E, topk, n_splits, tile_m, max_tiles, routed_scale, stream);
        return;
    }

    if (!exp_ids || !grp_offs || !grp_cnts || !order || max_tiles <= 0) return;
    const int32_t TL = T * topk;
    if (TL <= 64 && tile_m == 8) {
        detail::plan_tiles_wave64_hsaco_kernel<<<1, 64, 0, stream>>>(
            topk_ids, exp_ids, grp_offs, grp_cnts, order, TL, max_tiles);
    } else if (E <= 512) {
        detail::plan_tiles_512_hsaco_kernel<<<1, 512, 0, stream>>>(
            topk_ids, TL, E, (tile_m > 0 ? tile_m : 8), max_tiles,
            exp_counts, exp_offsets, exp_ids, grp_offs, grp_cnts, order);
    }
}

void sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa(
    const float* partial_f32, const void* q_norm_w, const void* kv_norm_w,
    void* q_out_bf16, void* kv_out_bf16,
    void* swa_cache, const int64_t* swa_slots,
    const int64_t* positions, const float* cos_sin,
    int32_t M, int32_t n_splits, int32_t block_size,
    int64_t blk_stride, int64_t cs_stride,
    float q_eps, float kv_eps, hipStream_t stream
) {
    if (M <= 0 || n_splits <= 0 || !partial_f32 || !q_norm_w || !kv_norm_w) return;
    dim3 grid(static_cast<unsigned>(M), 2u);
    auto launch = [&](auto tag) {
        constexpr int SP = decltype(tag)::value;
        detail::reduce_splitk_wqa_qkv_norm_swa_kernel<SP><<<grid, 256, 0, stream>>>(
            partial_f32,
            static_cast<const uint16_t*>(q_norm_w),
            static_cast<const uint16_t*>(kv_norm_w),
            static_cast<uint16_t*>(q_out_bf16),
            static_cast<uint16_t*>(kv_out_bf16),
            static_cast<uint8_t*>(swa_cache),
            swa_slots, positions, cos_sin,
            M, n_splits, block_size, blk_stride, cs_stride, q_eps, kv_eps);
    };
    if (n_splits == 10)      launch(std::integral_constant<int, 10>{});
    else if (n_splits == 8)  launch(std::integral_constant<int, 8>{});
    else if (n_splits == 1)  launch(std::integral_constant<int, 1>{});
    else                     launch(std::integral_constant<int, 0>{});
}

void sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer(
    const float* partial_f32,
    const void* kv_norm0, const void* kv_norm1, const void* kv_norm2,
    void* swa0, void* swa1, void* swa2,
    const int64_t* swa_slots, const int64_t* positions, const float* cos_sin,
    int32_t M, int32_t n_splits, int32_t block_size,
    int64_t blk_stride, int64_t cs_stride,
    float eps, hipStream_t stream
) {
    if (M <= 0 || n_splits <= 0 || !partial_f32 || !swa_slots || !positions || !cos_sin) return;
    dim3 grid(static_cast<unsigned>(M), 3u);
    auto launch = [&](auto tag) {
        constexpr int SP = decltype(tag)::value;
        detail::reduce_splitk_dspark_ctx_kv_3layer_kernel<SP><<<grid, 256, 0, stream>>>(
            partial_f32,
            static_cast<const uint16_t*>(kv_norm0),
            static_cast<const uint16_t*>(kv_norm1),
            static_cast<const uint16_t*>(kv_norm2),
            static_cast<uint8_t*>(swa0),
            static_cast<uint8_t*>(swa1),
            static_cast<uint8_t*>(swa2),
            swa_slots, positions, cos_sin,
            M, n_splits, block_size, blk_stride, cs_stride, eps);
    };
    if (n_splits == 8)       launch(std::integral_constant<int, 8>{});
    else if (n_splits == 10) launch(std::integral_constant<int, 10>{});
    else if (n_splits == 1)  launch(std::integral_constant<int, 1>{});
    else                     launch(std::integral_constant<int, 0>{});
}

void sybila_dspark_markov_step(
    float*         local_logits_f32,
    const void*    markov_embed_bf16,
    const void*    markov_head_bf16,
    const int32_t* prev_tokens,
    int32_t*       draft_tokens,
    uint64_t*      row_best_u64,
    int32_t        num_reqs,
    int32_t        spec_k,
    int32_t        step_idx,
    int32_t        vocab_size,
    int32_t        vocab_local,
    int32_t        vocab_offset,
    int32_t        markov_rank,
    int32_t        commit_prev_to_drafts,
    int32_t        write_logits_only,
    hipStream_t    stream
) {
    if (num_reqs <= 0 || spec_k <= 0) return;
    if (step_idx >= spec_k) {
        if (commit_prev_to_drafts && draft_tokens != nullptr && prev_tokens != nullptr) {
            const unsigned gr = static_cast<unsigned>((num_reqs + 255) / 256);
            detail::dspark_markov_commit_only_kernel<<<dim3(gr), dim3(256u), 0, stream>>>(
                prev_tokens, draft_tokens, num_reqs, spec_k, spec_k - 1);
        }
        return;
    }
    const bool fast_256 = (markov_rank == 256) &&
                          (markov_embed_bf16 != nullptr) &&
                          (markov_head_bf16 != nullptr) &&
                          ((reinterpret_cast<uintptr_t>(markov_embed_bf16) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(markov_head_bf16) & 15u) == 0u);
    if (!fast_256) {
#ifdef SYBILA_ENABLE_ARCH_CDNA
        cdna::sybila_dspark_markov_step(
            local_logits_f32, markov_embed_bf16, markov_head_bf16,
            prev_tokens, draft_tokens, row_best_u64,
            num_reqs, spec_k, step_idx, vocab_size, vocab_local, vocab_offset,
            markov_rank, commit_prev_to_drafts, write_logits_only, stream);
#else
        generic::sybila_dspark_markov_step(
            local_logits_f32, markov_embed_bf16, markov_head_bf16,
            prev_tokens, draft_tokens, row_best_u64,
            num_reqs, spec_k, step_idx, vocab_size, vocab_local, vocab_offset,
            markov_rank, commit_prev_to_drafts, write_logits_only, stream);
#endif
        return;
    }
    if (vocab_local <= 0 || local_logits_f32 == nullptr) return;
    if (!write_logits_only && row_best_u64 != nullptr) {
        (void)hipMemsetAsync(row_best_u64, 0, static_cast<size_t>(num_reqs) * sizeof(uint64_t), stream);
    }
    int32_t gy = (vocab_local + 7) / 8;
    if (gy > 104) gy = 104;
    if (gy < 1)   gy = 1;
    detail::dspark_markov_step_coalesced256_kernel
        <<<dim3(static_cast<unsigned>(num_reqs), static_cast<unsigned>(gy)), dim3(256u), 0, stream>>>(
            local_logits_f32,
            static_cast<const uint16_t*>(markov_embed_bf16),
            static_cast<const uint16_t*>(markov_head_bf16),
            prev_tokens, draft_tokens, row_best_u64,
            num_reqs, spec_k, step_idx, vocab_size, vocab_local, vocab_offset,
            commit_prev_to_drafts, write_logits_only);
}

} // namespace sybila::kernels::gfx90a
