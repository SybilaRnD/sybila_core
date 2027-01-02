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
#include "kernels/arch/gfx90a/hip/gfx90a_hsaco_cache.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <hip/hip_runtime.h>

namespace sybila::kernels::gfx90a {

namespace detail {

using Bf16x4 = short    __attribute__((ext_vector_type(4)));
using Float2 = float    __attribute__((ext_vector_type(2)));
using Float4 = float    __attribute__((ext_vector_type(4)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint2 nt_load_u2(const uint2* ptr) {
    const uint64_t v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr));
    return make_uint2(static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32));
}

template <int NT_LOAD>
__device__ __forceinline__ uint4 load_u4_opt(const uint4* ptr) {
    if constexpr (NT_LOAD) return nt_load_u4(ptr);
    return *ptr;
}

template <int NT_LOAD>
__device__ __forceinline__ uint2 load_u2_opt(const uint2* ptr) {
    if constexpr (NT_LOAD) return nt_load_u2(ptr);
    return *ptr;
}

__device__ __forceinline__ Float2 pk_fma_f32(Float2 a, Float2 b, Float2 c) {
#if defined(__has_builtin)
#if __has_builtin(__builtin_elementwise_fma)
    return __builtin_elementwise_fma(a, b, c);
#else
    return {fmaf(a[0], b[0], c[0]), fmaf(a[1], b[1], c[1])};
#endif
#else
    return {fmaf(a[0], b[0], c[0]), fmaf(a[1], b[1], c[1])};
#endif
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Fast branchless 4x E4M3FN bytes packed in u32 -> 4x BF16 (Bf16x4) for MFMA
// Matches build_mono_hsacos.py:424 (254/254 bit-exact via v_pk_mul_f32 + v_perm_b32, FTZ=0!)
__device__ __forceinline__ Bf16x4 unpack_4fp8_to_bf16x4(uint32_t w) {
    constexpr float kTwoPow120 = 1.3292279957849158729038070602803e36f; // 0x7B800000u
    const uint32_t f0 = ((w << 24) & 0x80000000u) | ((w << 20) & 0x07F00000u);
    const uint32_t f1 = ((w << 16) & 0x80000000u) | ((w << 12) & 0x07F00000u);
    const uint32_t f2 = ((w <<  8) & 0x80000000u) | ((w <<  4) & 0x07F00000u);
    const uint32_t f3 = ( w        & 0x80000000u) | ((w >>  4) & 0x07F00000u);
    Float2 v01 = { __builtin_bit_cast(float, f0), __builtin_bit_cast(float, f1) };
    Float2 v23 = { __builtin_bit_cast(float, f2), __builtin_bit_cast(float, f3) };
    const Float2 s2 = { kTwoPow120, kTwoPow120 };
    v01 *= s2;
    v23 *= s2;
    const uint2 u01 = __builtin_bit_cast(uint2, v01);
    const uint2 u23 = __builtin_bit_cast(uint2, v23);
    const uint2 r = make_uint2(
        __builtin_amdgcn_perm(u01.y, u01.x, 0x07060302u),
        __builtin_amdgcn_perm(u23.y, u23.x, 0x07060302u));
    return __builtin_bit_cast(Bf16x4, r);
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

__device__ __forceinline__ float dpp_readlane_f32(float v, int lane) {
    const int vi = __builtin_bit_cast(int, v);
    const int ro = __builtin_amdgcn_readlane(vi, lane);
    return __builtin_bit_cast(float, ro);
}

__device__ __forceinline__ uint64_t pack_router_key_exp(float key, int32_t e) {
    uint32_t ord;
    if (isnan(key)) {
        ord = 1u;
    } else {
        if (key == 0.0f) key = 0.0f;
        const uint32_t u = __builtin_bit_cast(uint32_t, key);
        ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        if (ord == 0u) ord = 1u;
    }
    return (static_cast<uint64_t>(ord) << 32) |
           static_cast<uint64_t>(0x7FFFFFFFu - static_cast<uint32_t>(e));
}

__device__ __forceinline__ int32_t unpack_router_exp(uint64_t packed) {
    return static_cast<int32_t>(0x7FFFFFFFu - static_cast<uint32_t>(packed));
}

template <int DPP>
__device__ __forceinline__ uint64_t dpp_max_step_u64(uint64_t x) {
    const int lo = static_cast<int>(static_cast<uint32_t>(x));
    const int hi = static_cast<int>(static_cast<uint32_t>(x >> 32));
    const uint32_t olo = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(lo, DPP, 0xF, 0xF, true));
    const uint32_t ohi = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(hi, DPP, 0xF, 0xF, true));
    const uint64_t o   = (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo);
    return (o > x) ? o : x;
}

__device__ __forceinline__ uint64_t wave64_max_u64_dpp(uint64_t v) {
    v = dpp_max_step_u64<0x0B1>(v);
    v = dpp_max_step_u64<0x04E>(v);
    v = dpp_max_step_u64<0x141>(v);
    v = dpp_max_step_u64<0x140>(v);
    auto rl64 = [](uint64_t x, int l) -> uint64_t {
        const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(static_cast<uint32_t>(x)), l));
        const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(static_cast<uint32_t>(x >> 32)), l));
        return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    };
    const uint64_t a = rl64(v, 0), b = rl64(v, 16), c = rl64(v, 32), d = rl64(v, 48);
    const uint64_t ab = (a > b) ? a : b;
    const uint64_t cd = (c > d) ? c : d;
    return (ab > cd) ? ab : cd;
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
//    - 100% branchless v_pk_mul_f32 + RNE + v_perm_b32 (65536/65536 bit-exact!)
//    - Wave-private XOR-swizzled LDS (0 bank conflicts, 0 __syncthreads(),
//      wave_barrier() only!) -> coalesced uint4 64B-sector / 256B-row bursts!
//    - Streaming nt_load (slc=1) on w_packed so L2 stays warm for out_bf16!
// ============================================================================
__device__ __forceinline__ uint2 dequant_fp8x4_to_bf16x4(uint32_t w, float sc) {
    constexpr float kTwoPow120 = 1.3292279957849158729038070602803e36f; // 0x7B800000u
    uint32_t f0 = ((w << 24) & 0x80000000u) | ((w << 20) & 0x07F00000u);
    uint32_t f1 = ((w << 16) & 0x80000000u) | ((w << 12) & 0x07F00000u);
    uint32_t f2 = ((w <<  8) & 0x80000000u) | ((w <<  4) & 0x07F00000u);
    uint32_t f3 = ( w        & 0x80000000u) | ((w >>  4) & 0x07F00000u);
    f0 = ((f0 & 0x07F00000u) == 0x07F00000u) ? 0x7FC00000u : f0;
    f1 = ((f1 & 0x07F00000u) == 0x07F00000u) ? 0x7FC00000u : f1;
    f2 = ((f2 & 0x07F00000u) == 0x07F00000u) ? 0x7FC00000u : f2;
    f3 = ((f3 & 0x07F00000u) == 0x07F00000u) ? 0x7FC00000u : f3;
    Float2 v01 = { __builtin_bit_cast(float, f0), __builtin_bit_cast(float, f1) };
    Float2 v23 = { __builtin_bit_cast(float, f2), __builtin_bit_cast(float, f3) };
    const Float2 s2p = { kTwoPow120, kTwoPow120 };
    const Float2 sc2 = { sc, sc };
    v01 = (v01 * s2p) * sc2;
    v23 = (v23 * s2p) * sc2;
    const uint2 u01 = __builtin_bit_cast(uint2, v01);
    const uint2 u23 = __builtin_bit_cast(uint2, v23);
    const uint32_t r0 = u01.x + 0x7FFFu + ((u01.x >> 16) & 1u);
    const uint32_t r1 = u01.y + 0x7FFFu + ((u01.y >> 16) & 1u);
    const uint32_t r2 = u23.x + 0x7FFFu + ((u23.x >> 16) & 1u);
    const uint32_t r3 = u23.y + 0x7FFFu + ((u23.y >> 16) & 1u);
    return make_uint2(
        __builtin_amdgcn_perm(r1, r0, 0x07060302u),
        __builtin_amdgcn_perm(r3, r2, 0x07060302u));
}

template <int LAYOUT_NT>
__global__ __launch_bounds__(256)
void dequant_mxfp8_packed_to_bf16_kernel(
    const void* __restrict__ w_packed,
    const void* __restrict__ s_packed,
    uint16_t*   __restrict__ out_bf16,
    int32_t K
) {
    // Wave-private 1 KiB/wave XOR-swizzled staging tile (4 KiB/CTA -> 32 waves/CU, 0 bank conflicts!)
    alignas(16) __shared__ uint2 s_tile[4][16][8];

    const int32_t tid      = static_cast<int32_t>(threadIdx.x);
    const int32_t wave     = tid >> 6;
    const int32_t lane     = tid & 63;
    const int32_t kb       = static_cast<int32_t>(blockIdx.x) * 4 + wave;
    const int32_t kb_total = K >> 5;
    if (kb >= kb_total) return;

    const int32_t ng      = static_cast<int32_t>(blockIdx.y);
    const int32_t lcol    = lane & 15;
    const int32_t lgrp    = lane >> 4;
    const int32_t lrow_sw = lcol >> 1;
    const int32_t wr_row  = lane >> 2; // 0..15 (4 adjacent lanes -> 64B burst per row!)
    const int32_t wr_col4 = lane & 3;  // 0..3
    const int32_t wrow_sw = wr_row >> 1;
    const int32_t rd_c0   = (wr_col4 * 2) ^ wrow_sw;
    const int32_t rd_c1   = (wr_col4 * 2 + 1) ^ wrow_sw;
    const bool aligned16  = ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    const int64_t blk     = int64_t(ng) * kb_total + kb;

    auto flush_tile = [&](int32_t row_base) {
        __builtin_amdgcn_wave_barrier();
        const uint2 lo = s_tile[wave][wr_row][rd_c0];
        const uint2 hi = s_tile[wave][wr_row][rd_c1];
        uint16_t* dst  = out_bf16 + int64_t(row_base + wr_row) * K + int64_t(kb) * 32 + wr_col4 * 8;
        if (aligned16) {
            *reinterpret_cast<uint4*>(dst) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            uint2* p2 = reinterpret_cast<uint2*>(dst);
            p2[0] = lo;
            p2[1] = hi;
        }
    };

    if constexpr (LAYOUT_NT == 1) {
        const uint2 w2 = nt_load_u2(static_cast<const uint2*>(w_packed) + blk * 64 + lane);
        const float sc = ue8m0_to_f32_exact(static_cast<const uint8_t*>(s_packed)[blk * 16 + lcol]);
        s_tile[wave][lcol][lgrp ^ lrow_sw]       = dequant_fp8x4_to_bf16x4(w2.x, sc);
        s_tile[wave][lcol][(4 + lgrp) ^ lrow_sw] = dequant_fp8x4_to_bf16x4(w2.y, sc);
        flush_tile(ng * 16);
    } else {
        const uint4 w4    = nt_load_u4(static_cast<const uint4*>(w_packed) + blk * 64 + lane);
        const uint16_t sp = static_cast<const uint16_t*>(s_packed)[blk * 16 + lcol];
        const float sc0   = ue8m0_to_f32_exact(static_cast<uint8_t>(sp & 0xFFu));
        const float sc1   = ue8m0_to_f32_exact(static_cast<uint8_t>(sp >> 8));

        s_tile[wave][lcol][lgrp ^ lrow_sw]       = dequant_fp8x4_to_bf16x4(w4.x, sc0);
        s_tile[wave][lcol][(4 + lgrp) ^ lrow_sw] = dequant_fp8x4_to_bf16x4(w4.y, sc0);
        flush_tile(ng * 32);

        const uint2 d2 = dequant_fp8x4_to_bf16x4(w4.z, sc1);
        const uint2 d3 = dequant_fp8x4_to_bf16x4(w4.w, sc1);
        __builtin_amdgcn_wave_barrier();
        s_tile[wave][lcol][lgrp ^ lrow_sw]       = d2;
        s_tile[wave][lcol][(4 + lgrp) ^ lrow_sw] = d3;
        flush_tile(ng * 32 + 16);
    }
}

// ============================================================================
// 3. Fast Medium-M (17 <= M <= 128) Software-Pipelined Double-Buffered TILE_M=32
//    4-Wave Split-K MFMA GEMM on Packed NT=1 / NT=2!
//    - Reuses unpacked W_packed across 2 MFMA M-tiles (2x less HBM weight BW &
//      2x less unpack VALU!) + branchless v_pk_mul_f32 + v_perm_b32 decode!
//    - XOR-swizzled double-buffered LDS (16.0 KiB exact -> 4 CTAs/CU, 0 bank
//      conflicts on ds_read_b64, 1 __syncthreads() per K-step!).
//    - Streaming nt_load (slc=1) on W_packed when M <= 32, cached when M > 32!
//    - VGPRs <= 128 (>= 3 waves/SIMD), 0 spills, 0 atomics, 100% deterministic!
// ============================================================================
template <int LAYOUT_NT, int OUT_F32, int NT_W>
__global__ __launch_bounds__(256, 3)
void gemm_mxfp8_packed_medm_kernel(
    const uint16_t* __restrict__ X,
    const void*     __restrict__ W_packed,
    const void*     __restrict__ S_packed,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K
) {
    // 16,384 B exact union: 2x [32][32] uint2 (XOR-swizzled, 0 bank conflicts) & [4][32][16*NT] float
    alignas(16) __shared__ union {
        uint2 x[2][32][32];
        float red[4][32][16 * LAYOUT_NT];
    } smem;

    const int tid    = static_cast<int>(threadIdx.x);
    const int wave   = tid >> 6; // 0..3 (K-split wave!)
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;

    const int m_cta  = static_cast<int>(blockIdx.y) * 32;
    const int n_grp  = static_cast<int>(blockIdx.x);
    const int n_w    = n_grp * (16 * LAYOUT_NT);
    const int kb_tot = K >> 5;
    if (n_w >= N || m_cta >= M) return;

    const bool has_m1 = (m_cta + 16 < M); // Uniform across CTA!

    // Cooperative X load: 256 threads x (1 or 2) uint4 = (16 or 32) rows x 128 BF16 per K-step
    const int xr       = tid >> 4;       // 0..15
    const int xc       = (tid & 15) * 8; // 0, 8, ..., 120
    const int xc_u2_0  = ((tid & 15) * 2) ^ xr;
    const int xc_u2_1  = ((tid & 15) * 2 + 1) ^ xr;
    const bool x_val0  = (m_cta + xr < M);
    const bool x_val1  = (m_cta + 16 + xr < M);

    // Precomputed XOR-swizzled LDS columns for ds_read_b64 (0 bank conflicts!)
    const int swz_c0 = (wave * 8 + lgrp) ^ lcol;
    const int swz_c1 = swz_c0 ^ 4;

    using WType = std::conditional_t<LAYOUT_NT == 1, uint2, uint4>;
    using SType = std::conditional_t<LAYOUT_NT == 1, uint8_t, uint16_t>;
    const WType* w_base_ptr = reinterpret_cast<const WType*>(W_packed) + int64_t(n_grp) * kb_tot * 64 + lane;
    const SType* s_base_ptr = reinterpret_cast<const SType*>(S_packed) + int64_t(n_grp) * kb_tot * 16 + lcol;

    auto load_x_step = [&](int kb4, uint4& xv0, uint4& xv1) {
        const int k_base = (kb4 << 5) + xc;
        const bool k_ok  = (k_base < K);
        xv0 = (x_val0 && k_ok)
            ? *reinterpret_cast<const uint4*>(X + int64_t(m_cta + xr) * K + k_base)
            : make_uint4(0u, 0u, 0u, 0u);
        if (has_m1) {
            xv1 = (x_val1 && k_ok)
                ? *reinterpret_cast<const uint4*>(X + int64_t(m_cta + 16 + xr) * K + k_base)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_x_lds = [&](int buf, const uint4& xv0, const uint4& xv1) {
        smem.x[buf][xr][xc_u2_0] = make_uint2(xv0.x, xv0.y);
        smem.x[buf][xr][xc_u2_1] = make_uint2(xv0.z, xv0.w);
        if (has_m1) {
            smem.x[buf][16 + xr][xc_u2_0] = make_uint2(xv1.x, xv1.y);
            smem.x[buf][16 + xr][xc_u2_1] = make_uint2(xv1.z, xv1.w);
        }
    };

    auto load_ws_step = [&](int kb, WType& wv, SType& sv) {
        if (kb < kb_tot) {
            if constexpr (LAYOUT_NT == 1) {
                wv = load_u2_opt<NT_W>(w_base_ptr + int64_t(kb) * 64);
            } else {
                wv = load_u4_opt<NT_W>(w_base_ptr + int64_t(kb) * 64);
            }
            sv = s_base_ptr[int64_t(kb) * 16];
        }
    };

    Float4 acc00 = {0.f, 0.f, 0.f, 0.f};
    Float4 acc10 = {0.f, 0.f, 0.f, 0.f};
    Float4 acc01 = {0.f, 0.f, 0.f, 0.f};
    Float4 acc11 = {0.f, 0.f, 0.f, 0.f};

    // Prologue: pre-issue kb4 = 0 (X -> LDS[0] & W/S -> VGPRs in parallel!)
    uint4 xv0, xv1 = make_uint4(0u, 0u, 0u, 0u);
    WType w_cur{};
    SType s_cur{};
    load_x_step(0, xv0, xv1);
    load_ws_step(wave, w_cur, s_cur);
    store_x_lds(0, xv0, xv1);
    __syncthreads();

    #pragma unroll 1
    for (int kb4 = 0; kb4 < kb_tot; kb4 += 4) {
        const int  buf      = (kb4 >> 2) & 1;
        const int  nbuf     = buf ^ 1;
        const bool has_next = (kb4 + 4 < kb_tot);

        // Issue next K-step global loads BEFORE current MFMAs (hides full HBM latency!)
        uint4 xv0_nxt, xv1_nxt = make_uint4(0u, 0u, 0u, 0u);
        WType w_nxt{};
        SType s_nxt{};
        if (has_next) {
            load_x_step(kb4 + 4, xv0_nxt, xv1_nxt);
            load_ws_step(kb4 + 4 + wave, w_nxt, s_nxt);
        }

        if (kb4 + wave < kb_tot) {
            const uint2 u_a00 = smem.x[buf][lcol][swz_c0];
            const uint2 u_a01 = smem.x[buf][lcol][swz_c1];
            const Bf16x4 a00  = __builtin_bit_cast(Bf16x4, u_a00);
            const Bf16x4 a01  = __builtin_bit_cast(Bf16x4, u_a01);

            if constexpr (LAYOUT_NT == 1) {
                const float  sc = ue8m0_to_f32_exact(s_cur);
                const Bf16x4 b0 = unpack_4fp8_to_bf16x4(w_cur.x);
                const Bf16x4 b1 = unpack_4fp8_to_bf16x4(w_cur.y);
                Float4 t0 = {0.f, 0.f, 0.f, 0.f};
                t0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a00, b0, t0, 0, 0, 0);
                if (has_m1) {
                    const uint2 u_a10 = smem.x[buf][16 + lcol][swz_c0];
                    const uint2 u_a11 = smem.x[buf][16 + lcol][swz_c1];
                    const Bf16x4 a10  = __builtin_bit_cast(Bf16x4, u_a10);
                    const Bf16x4 a11  = __builtin_bit_cast(Bf16x4, u_a11);
                    Float4 t1 = {0.f, 0.f, 0.f, 0.f};
                    t1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a10, b0, t1, 0, 0, 0);
                    t0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a01, b1, t0, 0, 0, 0);
                    t1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a11, b1, t1, 0, 0, 0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc00[i] = fmaf(t0[i], sc, acc00[i]);
                        acc10[i] = fmaf(t1[i], sc, acc10[i]);
                    }
                } else {
                    t0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a01, b1, t0, 0, 0, 0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc00[i] = fmaf(t0[i], sc, acc00[i]);
                }
            } else {
                const float sc0 = ue8m0_to_f32_exact(static_cast<uint8_t>(s_cur & 0xFFu));
                const float sc1 = ue8m0_to_f32_exact(static_cast<uint8_t>(s_cur >> 8));
                const Bf16x4 b0 = unpack_4fp8_to_bf16x4(w_cur.x);
                const Bf16x4 b1 = unpack_4fp8_to_bf16x4(w_cur.y);
                if (has_m1) {
                    const uint2 u_a10 = smem.x[buf][16 + lcol][swz_c0];
                    const uint2 u_a11 = smem.x[buf][16 + lcol][swz_c1];
                    const Bf16x4 a10  = __builtin_bit_cast(Bf16x4, u_a10);
                    const Bf16x4 a11  = __builtin_bit_cast(Bf16x4, u_a11);

                    Float4 t00 = {0.f, 0.f, 0.f, 0.f};
                    Float4 t10 = {0.f, 0.f, 0.f, 0.f};
                    t00 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a00, b0, t00, 0, 0, 0);
                    t10 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a10, b0, t10, 0, 0, 0);
                    t00 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a01, b1, t00, 0, 0, 0);
                    t10 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a11, b1, t10, 0, 0, 0);

                    const Bf16x4 b2 = unpack_4fp8_to_bf16x4(w_cur.z);
                    const Bf16x4 b3 = unpack_4fp8_to_bf16x4(w_cur.w);
                    Float4 t01 = {0.f, 0.f, 0.f, 0.f};
                    Float4 t11 = {0.f, 0.f, 0.f, 0.f};
                    t01 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a00, b2, t01, 0, 0, 0);
                    t11 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a10, b2, t11, 0, 0, 0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc00[i] = fmaf(t00[i], sc0, acc00[i]);
                        acc10[i] = fmaf(t10[i], sc0, acc10[i]);
                    }
                    t01 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a01, b3, t01, 0, 0, 0);
                    t11 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a11, b3, t11, 0, 0, 0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc01[i] = fmaf(t01[i], sc1, acc01[i]);
                        acc11[i] = fmaf(t11[i], sc1, acc11[i]);
                    }
                } else {
                    Float4 t00 = {0.f, 0.f, 0.f, 0.f};
                    t00 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a00, b0, t00, 0, 0, 0);
                    t00 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a01, b1, t00, 0, 0, 0);
                    const Bf16x4 b2 = unpack_4fp8_to_bf16x4(w_cur.z);
                    const Bf16x4 b3 = unpack_4fp8_to_bf16x4(w_cur.w);
                    Float4 t01 = {0.f, 0.f, 0.f, 0.f};
                    t01 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a00, b2, t01, 0, 0, 0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc00[i] = fmaf(t00[i], sc0, acc00[i]);
                    t01 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a01, b3, t01, 0, 0, 0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc01[i] = fmaf(t01[i], sc1, acc01[i]);
                }
            }
        }

        if (has_next) {
            store_x_lds(nbuf, xv0_nxt, xv1_nxt);
            w_cur = w_nxt;
            s_cur = s_nxt;
            __syncthreads();
        }
    }

    // Ensure all waves finished reading smem.x before reusing union as smem.red
    __syncthreads();

    // Deterministic 4-wave LDS reduction (0 atomics, coalesced stores!)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem.red[wave][lgrp * 4 + i][lcol] = acc00[i];
        if (has_m1) smem.red[wave][16 + lgrp * 4 + i][lcol] = acc10[i];
        if constexpr (LAYOUT_NT == 2) {
            smem.red[wave][lgrp * 4 + i][16 + lcol] = acc01[i];
            if (has_m1) smem.red[wave][16 + lgrp * 4 + i][16 + lcol] = acc11[i];
        }
    }
    __syncthreads();

    const int r_sub = tid >> 4; // 0..15
    const int c_loc = tid & 15; // 0..15
    const int n0    = n_w + c_loc;

    auto emit_row = [&](int r_loc) {
        const int r_glb = m_cta + r_loc;
        if (r_glb >= M) return;
        const float s0 = (smem.red[0][r_loc][c_loc] + smem.red[1][r_loc][c_loc]) +
                         (smem.red[2][r_loc][c_loc] + smem.red[3][r_loc][c_loc]);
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
    };

    emit_row(r_sub);
    if (has_m1) emit_row(16 + r_sub);
}

// ============================================================================
// 4. Prepack MXFP4 Unified (align=32: uint2[E, N/32, K/32, 64] + u8[E, N/32, K/32, 32])
//    Uses all 64/64 lanes per wave64 (4 waves/CTA = 8 half-waves = 8 blocks/CTA)
//    + 16B uint4 loads + 4x 1-cycle v_perm_b32 repack (2x+ faster prepack!)
// ============================================================================
__global__ __launch_bounds__(256)
void prepack_mxfp4_unified_kernel(
    const uint8_t* __restrict__ w_in,
    const uint8_t* __restrict__ s_in,
    uint2*         __restrict__ w_out,
    uint8_t*       __restrict__ s_out,
    int32_t N, int32_t K
) {
    const int32_t tid      = static_cast<int32_t>(threadIdx.x);
    const int32_t hw       = tid >> 5; // 0..7 (8 half-waves of 32 lanes = 100% 64/64 lane util!)
    const int32_t col      = tid & 31; // 0..31
    const int32_t kb_tot   = K >> 5;
    const int32_t ng_tot   = N >> 5;
    const int32_t ng_kb_n  = ng_tot * kb_tot;
    const int32_t ng_kb    = static_cast<int32_t>(blockIdx.x) * 8 + hw;
    if (ng_kb >= ng_kb_n) return;

    const int32_t e       = static_cast<int32_t>(blockIdx.y);
    const int32_t ng      = ng_kb / kb_tot;
    const int32_t kb      = ng_kb - ng * kb_tot;
    const int32_t k_half  = K >> 1;
    const int32_t n       = ng * 32 + col;
    const int64_t row_idx = int64_t(e) * N + n;
    const uint8_t* src_b  = w_in + row_idx * k_half + int64_t(kb) * 16;

    uint2 lo, hi;
    if ((reinterpret_cast<uintptr_t>(w_in) & 15u) == 0u) {
        const uint4 v = *reinterpret_cast<const uint4*>(src_b);
        lo = make_uint2(
            __builtin_amdgcn_perm(v.y, v.x, 0x05040100u),
            __builtin_amdgcn_perm(v.w, v.z, 0x05040100u));
        hi = make_uint2(
            __builtin_amdgcn_perm(v.y, v.x, 0x07060302u),
            __builtin_amdgcn_perm(v.w, v.z, 0x07060302u));
    } else {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(src_b);
        const uint16_t s0 = src[0], s1 = src[1], s2 = src[2], s3 = src[3];
        const uint16_t s4 = src[4], s5 = src[5], s6 = src[6], s7 = src[7];
        lo = make_uint2(uint32_t(s0) | (uint32_t(s2) << 16), uint32_t(s4) | (uint32_t(s6) << 16));
        hi = make_uint2(uint32_t(s1) | (uint32_t(s3) << 16), uint32_t(s5) | (uint32_t(s7) << 16));
    }

    const int64_t base = int64_t(e) * ng_kb_n + ng_kb;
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
// 6. DSV4.1 1-Wave64 Zero-Barrier Packed-u64 Pure-DPP Router Reduce + TopK
//    (Text & VL-Bias Unified!) + Tile Planner (-1 pad, exact exp_counts/offsets)
//    - Replaces 2 DPP trees + 12 __syncthreads() with 0 barriers & 0 LDS!
// ============================================================================
template <int E_FIXED, int TOPK_FIXED, int SPLITS, bool IS_VL>
__global__ __launch_bounds__(64)
void dsv41_router_reduce_topk_kernel(
    const float*   __restrict__ partial_f32, // [splits, T, E]
    const float*   __restrict__ bias_text_f32,
    const float*   __restrict__ bias_vl_f32,
    const int32_t* __restrict__ vis_map,
    int32_t*       __restrict__ topk_ids,    // [T, topk]
    float*         __restrict__ topk_weights,// [T, topk]
    int32_t T, int32_t E_arg, int32_t topk_arg, int32_t n_splits, float routed_scale
) {
    constexpr int NCHUNKS = (E_FIXED > 0) ? (E_FIXED / 64) : 8;

    const int t    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    const int E    = (E_FIXED > 0) ? E_FIXED : E_arg;
    const int topk = (TOPK_FIXED > 0) ? TOPK_FIXED : topk_arg;

    const float* bias = bias_text_f32;
    if constexpr (IS_VL) {
        if (vis_map != nullptr && vis_map[t] >= 0 && bias_vl_f32 != nullptr) {
            bias = bias_vl_f32;
        }
    }

    const int64_t sp_stride = int64_t(T) * E;
    const float*  p_tok     = partial_f32 + int64_t(t) * E;

    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

    float    wt_r[NCHUNKS];
    uint64_t pk_r[NCHUNKS];

    #pragma unroll
    for (int j = 0; j < NCHUNKS; ++j) {
        const int e = lane + j * 64;
        if (E_FIXED > 0 || e < E) {
            const float* pe = p_tok + e;
            float acc = pe[0];
            if constexpr (SPLITS > 0) {
                #pragma unroll
                for (int s = 1; s < SPLITS; ++s) acc += pe[int64_t(s) * sp_stride];
            } else {
                for (int s = 1; s < n_splits; ++s) acc += pe[int64_t(s) * sp_stride];
            }
            const float absx   = fabsf(acc);
            const float spv_lo = fmaf(hw_log2(1.0f + hw_exp2(-absx * LOG2E)), LN2, fmaxf(acc, 0.0f));
            const float spv    = (acc > 20.0f) ? acc : spv_lo;
            float wt           = hw_sqrt(spv);
            if (!isfinite(wt)) wt = 0.0f;
            const float bv     = (bias != nullptr) ? bias[e] : 0.0f;
            float sc           = wt + bv;
            if (!isfinite(sc)) sc = -1.0e30f;
            wt_r[j] = wt;
            pk_r[j] = pack_router_key_exp(sc, e);
        } else {
            wt_r[j] = 0.0f;
            pk_r[j] = 0ULL;
        }
    }

    int32_t my_sel_id = 0;
    float   my_sel_wt = 0.0f;
    float   w_sum     = 0.0f;

    auto pick_step = [&](int k) {
        uint64_t m = pk_r[0];
        #pragma unroll
        for (int j = 1; j < NCHUNKS; ++j) {
            if (pk_r[j] > m) m = pk_r[j];
        }
        const uint64_t g = wave64_max_u64_dpp(m);
        const int32_t be = (g != 0ULL) ? unpack_router_exp(g) : 0;
        float picked_w = 0.0f;
        #pragma unroll
        for (int j = 0; j < NCHUNKS; ++j) {
            if (pk_r[j] == g && g != 0ULL) {
                picked_w = wt_r[j];
                pk_r[j]  = 0ULL;
            }
        }
        const float bw = dpp_readlane_f32(picked_w, __builtin_amdgcn_readfirstlane(be & 63));
        if (lane == k) {
            my_sel_id = be;
            my_sel_wt = bw;
        }
        w_sum += bw;
    };

    if constexpr (TOPK_FIXED > 0) {
        #pragma unroll
        for (int k = 0; k < TOPK_FIXED; ++k) pick_step(k);
    } else {
        for (int k = 0; k < topk; ++k) pick_step(k);
    }

    if (lane < topk) {
        const float inv = (w_sum > 0.0f && isfinite(w_sum)) ? (routed_scale / w_sum) : 0.0f;
        const int64_t out_idx = int64_t(t) * topk + lane;
        topk_ids[out_idx]     = my_sel_id;
        const float wv        = my_sel_wt * inv;
        topk_weights[out_idx] = isfinite(wv) ? wv : 0.0f;
    }
}

// 1-Wave 64-element bitonic planner (ZERO __syncthreads(), TL <= 64, tile_m = 8, pads exp_ids = -1!)
// Also populates exact exp_counts[0..E-1] & exp_offsets[0..E] when non-null (0 atomics, wave_barrier only!).
__global__ __launch_bounds__(64)
void plan_tiles_wave64_hsaco_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts,
    int32_t* __restrict__ order,
    int32_t TL, int32_t E, int32_t max_tiles
) {
    __shared__ int32_t s_cnt[512];

    const int lane = static_cast<int>(threadIdx.x);
    const int32_t raw = (lane < TL) ? topk_ids[lane] : -1;
    const uint32_t e_u = (lane < TL && raw >= 0 && raw < E) ? static_cast<uint32_t>(raw) : 0x7FFFFFu;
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

    if ((exp_counts != nullptr || exp_offsets != nullptr) && E <= 512) {
        for (int e = lane; e < E; e += 64) s_cnt[e] = 0;
        __builtin_amdgcn_wave_barrier();
        if (is_start && sorted_e < static_cast<uint32_t>(E)) {
            s_cnt[sorted_e] = run_len;
        }
        __builtin_amdgcn_wave_barrier();
        int32_t running = 0;
        for (int base = 0; base < E; base += 64) {
            const int e = base + lane;
            const int32_t c = (e < E) ? s_cnt[e] : 0;
            if (exp_counts != nullptr && e < E) exp_counts[e] = c;
            if (exp_offsets != nullptr) {
                int32_t x = c;
                #pragma unroll
                for (int off = 1; off < 64; off <<= 1) {
                    const int32_t y = __shfl_up(x, off);
                    if (lane >= off) x += y;
                }
                if (e < E) exp_offsets[e] = running + (x - c);
                running += __builtin_amdgcn_readlane(x, 63);
            }
        }
        if (lane == 0 && exp_offsets != nullptr) exp_offsets[E] = n_valid;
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

template <int R_TILE>
__global__ __launch_bounds__(256, R_TILE <= 4 ? 4 : 2)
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
    const int r_base = static_cast<int>(blockIdx.x) * R_TILE;
    if (r_base >= num_reqs) return;
    const int r_cnt  = ((num_reqs - r_base) < R_TILE) ? (num_reqs - r_base) : R_TILE;
    const int blk    = static_cast<int>(blockIdx.y);
    const int nblk   = static_cast<int>(gridDim.y);
    const int tid    = static_cast<int>(threadIdx.x); // 0..255
    const int hw     = tid >> 5;                      // 0..7 (8 half-warps/CTA)
    const int hlane  = tid & 31;                      // 0..31 (each owns 8 dims of 256!)

    // Each hlane loads its 8 BF16 elements (as 4x Float2) for up to R_TILE requests into registers!
    Float2 ef[R_TILE][4];
    float* row_logits_p[R_TILE];
    uint64_t best[R_TILE];

    #pragma unroll
    for (int b = 0; b < R_TILE; ++b) {
        best[b] = 0ull;
        if (b < r_cnt) {
            const int r = r_base + b;
            int32_t prev_tok = prev_tokens[r];
            if (commit_prev_to_drafts && step_idx > 0 && blk == 0 && tid == 0 && draft_tokens != nullptr) {
                draft_tokens[r * spec_k + (step_idx - 1)] = prev_tok;
            }
            if (prev_tok < 0 || prev_tok >= vocab_size) prev_tok = 0;
            const uint4 e_u4 = reinterpret_cast<const uint4*>(
                markov_embed_bf16 + int64_t(prev_tok) * 256)[hlane];
            ef[b][0] = { bf16_to_f32(static_cast<uint16_t>(e_u4.x & 0xFFFFu)),
                         bf16_to_f32(static_cast<uint16_t>(e_u4.x >> 16)) };
            ef[b][1] = { bf16_to_f32(static_cast<uint16_t>(e_u4.y & 0xFFFFu)),
                         bf16_to_f32(static_cast<uint16_t>(e_u4.y >> 16)) };
            ef[b][2] = { bf16_to_f32(static_cast<uint16_t>(e_u4.z & 0xFFFFu)),
                         bf16_to_f32(static_cast<uint16_t>(e_u4.z >> 16)) };
            ef[b][3] = { bf16_to_f32(static_cast<uint16_t>(e_u4.w & 0xFFFFu)),
                         bf16_to_f32(static_cast<uint16_t>(e_u4.w >> 16)) };
            row_logits_p[b] = local_logits_f32 + int64_t(r * spec_k + step_idx) * vocab_local;
        } else {
            ef[b][0] = {0.0f, 0.0f};
            ef[b][1] = {0.0f, 0.0f};
            ef[b][2] = {0.0f, 0.0f};
            ef[b][3] = {0.0f, 0.0f};
            row_logits_p[b] = nullptr;
        }
    }

    const uint4* head_u4 = reinterpret_cast<const uint4*>(markov_head_bf16);
    const int stride     = nblk * 8;

    #pragma unroll 1
    for (int v = blk * 8 + hw; v < vocab_local; v += stride) {
        // Stream markov_head_bf16 with nt_load_u4 (slc=1: stops thrashing MI250's 8 MiB L2!)
        // and reuse unpacked weights across all r_cnt <= R_TILE requests in registers!
        const uint4 w = nt_load_u4(head_u4 + int64_t(v) * 32 + hlane);
        const Float2 wf0 = { bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)),
                             bf16_to_f32(static_cast<uint16_t>(w.x >> 16)) };
        const Float2 wf1 = { bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)),
                             bf16_to_f32(static_cast<uint16_t>(w.y >> 16)) };
        const Float2 wf2 = { bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)),
                             bf16_to_f32(static_cast<uint16_t>(w.z >> 16)) };
        const Float2 wf3 = { bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)),
                             bf16_to_f32(static_cast<uint16_t>(w.w >> 16)) };

        #pragma unroll
        for (int b = 0; b < R_TILE; ++b) {
            if (b < r_cnt) {
                Float2 d = wf0 * ef[b][0];
                d = pk_fma_f32(wf1, ef[b][1], d);
                d = pk_fma_f32(wf2, ef[b][2], d);
                d = pk_fma_f32(wf3, ef[b][3], d);
                const float dot = halfwarp32_sum_dpp(d[0] + d[1]);
                if (hlane == 0) {
                    const float bias = bf16_to_f32(f32_to_bf16_rne(dot));
                    const float sc   = bf16_to_f32(f32_to_bf16_rne(row_logits_p[b][v] + bias));
                    if (write_logits_only) {
                        row_logits_p[b][v] = sc;
                    } else {
                        const uint64_t cand = pack_logit_id_u64(sc, static_cast<uint32_t>(vocab_offset + v));
                        if (cand > best[b]) best[b] = cand;
                    }
                }
            }
        }
    }

    if (!write_logits_only && row_best_u64 != nullptr) {
        __shared__ uint64_t s_best[R_TILE][8];
        if (hlane == 0) {
            #pragma unroll
            for (int b = 0; b < R_TILE; ++b) {
                if (b < r_cnt) s_best[b][hw] = best[b];
            }
        }
        __syncthreads();
        if (tid < r_cnt) {
            uint64_t g = s_best[tid][0];
            #pragma unroll
            for (int i = 1; i < 8; ++i) {
                if (s_best[tid][i] > g) g = s_best[tid][i];
            }
            if (g > 0ull) {
                const int r = r_base + tid;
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
    const unsigned gx = static_cast<unsigned>(((K >> 5) + 3) >> 2);
    if (layout_nt == 1 && (N & 15) == 0) {
        dim3 grid(gx, static_cast<unsigned>(N >> 4));
        detail::dequant_mxfp8_packed_to_bf16_kernel<1><<<grid, 256, 0, stream>>>(
            w_packed, s_packed, static_cast<uint16_t*>(out_bf16), K);
    } else if (layout_nt == 2 && (N & 31) == 0) {
        dim3 grid(gx, static_cast<unsigned>(N >> 5));
        detail::dequant_mxfp8_packed_to_bf16_kernel<2><<<grid, 256, 0, stream>>>(
            w_packed, s_packed, static_cast<uint16_t*>(out_bf16), K);
    }
}

void sybila_gemm_mxfp8_packed_medm(
    const void* x_bf16, const void* w_packed, const void* s_packed,
    void* out_ptr, int32_t M, int32_t N, int32_t K,
    int32_t layout_nt, int32_t out_is_f32, hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 ||
        !x_bf16 || !w_packed || !s_packed || !out_ptr) return;
    const unsigned gy = static_cast<unsigned>((M + 31) / 32);
    const bool use_nt = (M <= 32);
    auto launch = [&](auto nt_tag, unsigned gx) {
        constexpr int LNT = decltype(nt_tag)::value;
        if (out_is_f32) {
            if (use_nt) {
                detail::gemm_mxfp8_packed_medm_kernel<LNT, 1, 1><<<dim3(gx, gy), 256, 0, stream>>>(
                    static_cast<const uint16_t*>(x_bf16), w_packed, s_packed, out_ptr, M, N, K);
            } else {
                detail::gemm_mxfp8_packed_medm_kernel<LNT, 1, 0><<<dim3(gx, gy), 256, 0, stream>>>(
                    static_cast<const uint16_t*>(x_bf16), w_packed, s_packed, out_ptr, M, N, K);
            }
        } else {
            if (use_nt) {
                detail::gemm_mxfp8_packed_medm_kernel<LNT, 0, 1><<<dim3(gx, gy), 256, 0, stream>>>(
                    static_cast<const uint16_t*>(x_bf16), w_packed, s_packed, out_ptr, M, N, K);
            } else {
                detail::gemm_mxfp8_packed_medm_kernel<LNT, 0, 0><<<dim3(gx, gy), 256, 0, stream>>>(
                    static_cast<const uint16_t*>(x_bf16), w_packed, s_packed, out_ptr, M, N, K);
            }
        }
    };
    if (layout_nt == 1 && (N & 15) == 0) {
        launch(std::integral_constant<int, 1>{}, static_cast<unsigned>(N >> 4));
    } else if (layout_nt == 2 && (N & 31) == 0) {
        launch(std::integral_constant<int, 2>{}, static_cast<unsigned>(N >> 5));
    }
}

void sybila_prepack_mxfp4_unified(
    const void* w_in, const void* s_in,
    void* w_out, void* s_out,
    int32_t E, int32_t N, int32_t K, hipStream_t stream
) {
    if (E <= 0 || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 31) != 0 ||
        !w_in || !s_in || !w_out || !s_out) return;
    const int32_t ng_kb_n = (N >> 5) * (K >> 5);
    dim3 grid(static_cast<unsigned>((ng_kb_n + 7) >> 3), static_cast<unsigned>(E));
    detail::prepack_mxfp4_unified_kernel<<<grid, 256, 0, stream>>>(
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

namespace detail {

template <bool IS_VL>
void launch_dsv41_router_topk_plan_impl(
    const float* router_partial_f32,
    const float* bias_text_f32, const float* bias_vl_f32, const int32_t* vis_map,
    int32_t* topk_ids, float* topk_weights,
    int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order,
    int32_t* exp_counts, int32_t* exp_offsets,
    int32_t T, int32_t E, int32_t topk, int32_t n_splits,
    int32_t tile_m, int32_t max_tiles, float routed_scale, hipStream_t stream
) {
    const dim3 rgrid(static_cast<unsigned>(T));
    if (E == 384 && topk == 6) {
        if (n_splits == 8) {
            dsv41_router_reduce_topk_kernel<384, 6, 8, IS_VL><<<rgrid, 64, 0, stream>>>(
                router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
                topk_ids, topk_weights, T, 384, 6, 8, routed_scale);
        } else if (n_splits == 1) {
            dsv41_router_reduce_topk_kernel<384, 6, 1, IS_VL><<<rgrid, 64, 0, stream>>>(
                router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
                topk_ids, topk_weights, T, 384, 6, 1, routed_scale);
        } else {
            dsv41_router_reduce_topk_kernel<384, 6, 0, IS_VL><<<rgrid, 64, 0, stream>>>(
                router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
                topk_ids, topk_weights, T, 384, 6, n_splits, routed_scale);
        }
    } else if (E == 128 && topk == 3) {
        if (n_splits == 8) {
            dsv41_router_reduce_topk_kernel<128, 3, 8, IS_VL><<<rgrid, 64, 0, stream>>>(
                router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
                topk_ids, topk_weights, T, 128, 3, 8, routed_scale);
        } else if (n_splits == 1) {
            dsv41_router_reduce_topk_kernel<128, 3, 1, IS_VL><<<rgrid, 64, 0, stream>>>(
                router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
                topk_ids, topk_weights, T, 128, 3, 1, routed_scale);
        } else {
            dsv41_router_reduce_topk_kernel<128, 3, 0, IS_VL><<<rgrid, 64, 0, stream>>>(
                router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
                topk_ids, topk_weights, T, 128, 3, n_splits, routed_scale);
        }
    } else {
        dsv41_router_reduce_topk_kernel<0, 0, 0, IS_VL><<<rgrid, 64, 0, stream>>>(
            router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
            topk_ids, topk_weights, T, E, topk, n_splits, routed_scale);
    }

    if (!exp_ids || !grp_offs || !grp_cnts || !order || max_tiles <= 0) return;
    const int32_t TL = T * topk;
    if (TL <= 64 && tile_m == 8) {
        plan_tiles_wave64_hsaco_kernel<<<1, 64, 0, stream>>>(
            topk_ids, exp_counts, exp_offsets, exp_ids, grp_offs, grp_cnts, order, TL, E, max_tiles);
    } else {
        plan_tiles_512_hsaco_kernel<<<1, 512, 0, stream>>>(
            topk_ids, TL, E, (tile_m > 0 ? tile_m : 8), max_tiles,
            exp_counts, exp_offsets, exp_ids, grp_offs, grp_cnts, order);
    }
}

} // namespace detail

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
    if (E > 512 || topk > 16) {
        generic::sybila_dsv41_router_topk_plan(
            router_partial_f32, bias_f32, topk_ids, topk_weights,
            exp_ids, grp_offs, grp_cnts, order, exp_counts, exp_offsets,
            T, E, topk, n_splits, tile_m, max_tiles, routed_scale, stream);
        return;
    }
    detail::launch_dsv41_router_topk_plan_impl<false>(
        router_partial_f32, bias_f32, nullptr, nullptr,
        topk_ids, topk_weights, exp_ids, grp_offs, grp_cnts, order,
        exp_counts, exp_offsets, T, E, topk, n_splits, tile_m, max_tiles, routed_scale, stream);
}

void sybila_dsv41_router_topk_vl(
    const float* router_partial_f32,
    const float* bias_text_f32, const float* bias_vl_f32, const int32_t* vis_map,
    int32_t* topk_ids, float* topk_weights,
    int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order,
    int32_t* exp_counts, int32_t* exp_offsets,
    int32_t T, int32_t E, int32_t topk, int32_t n_splits,
    int32_t tile_m, int32_t max_tiles, float routed_scale, hipStream_t stream
) {
    if (T <= 0 || E <= 0 || topk <= 0 || n_splits <= 0 ||
        !router_partial_f32 || !topk_ids || !topk_weights) return;
    if (E > 512 || topk > 16) {
        generic::sybila_dsv41_router_topk_vl(
            router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
            topk_ids, topk_weights, exp_ids, grp_offs, grp_cnts, order,
            exp_counts, exp_offsets, T, E, topk, n_splits, tile_m, max_tiles, routed_scale, stream);
        return;
    }
    const bool has_vl = (bias_vl_f32 != nullptr && vis_map != nullptr);
    if (has_vl) {
        detail::launch_dsv41_router_topk_plan_impl<true>(
            router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
            topk_ids, topk_weights, exp_ids, grp_offs, grp_cnts, order,
            exp_counts, exp_offsets, T, E, topk, n_splits, tile_m, max_tiles, routed_scale, stream);
    } else {
        detail::launch_dsv41_router_topk_plan_impl<false>(
            router_partial_f32, bias_text_f32, nullptr, nullptr,
            topk_ids, topk_weights, exp_ids, grp_offs, grp_cnts, order,
            exp_counts, exp_offsets, T, E, topk, n_splits, tile_m, max_tiles, routed_scale, stream);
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
    auto launch_markov = [&](auto r_tag) {
        constexpr int RT = decltype(r_tag)::value;
        const int32_t gx = (num_reqs + RT - 1) / RT;
        int32_t gy = (vocab_local + 7) / 8;
        const int32_t max_gy = (gx <= 1) ? 208 : 104;
        if (gy > max_gy) gy = max_gy;
        if (gy < 1)      gy = 1;
        detail::dspark_markov_step_coalesced256_kernel<RT>
            <<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), dim3(256u), 0, stream>>>(
                local_logits_f32,
                static_cast<const uint16_t*>(markov_embed_bf16),
                static_cast<const uint16_t*>(markov_head_bf16),
                prev_tokens, draft_tokens, row_best_u64,
                num_reqs, spec_k, step_idx, vocab_size, vocab_local, vocab_offset,
                commit_prev_to_drafts, write_logits_only);
    };
    if (num_reqs == 1)      launch_markov(std::integral_constant<int, 1>{});
    else if (num_reqs == 2) launch_markov(std::integral_constant<int, 2>{});
    else if (num_reqs <= 4) launch_markov(std::integral_constant<int, 4>{});
    else                    launch_markov(std::integral_constant<int, 8>{});
}

// ============================================================================
// Wave C4 Long-Context MLA Hand-Assembled AMDGCN `.hsaco` Dispatch
//   1. `dsv41_c4_mla_idx_logits_t1_kp` (T=1 4-wave zero-barrier FP16 MFMA)
//   2. `dsv41_c4_mla_mask_cand_kp`     (Multi-CTA 4-wave 16 KiB bitset mask)
// ============================================================================
namespace detail {

inline bool is_ptr_aligned_c4(const void* p, uintptr_t align) noexcept {
    return (p != nullptr) && ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

inline bool is_ptr_aligned_or_null_c4(const void* p, uintptr_t align) noexcept {
    return (p == nullptr) || ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

inline int32_t get_gfx90a_cu_count_c4(int dev) noexcept {
    if (dev < 0 || dev >= 64) return 104;
    static std::atomic<int32_t> s_cu[64];
    int32_t c = s_cu[dev].load(std::memory_order_relaxed);
    if (c <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            c = static_cast<int32_t>(attr);
        } else {
            (void)hipGetLastError();
            c = 104;
        }
        s_cu[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}

struct __attribute__((packed)) Dsv41C4MlaIdxLogitsT1Args {
    uint64_t q_fp8;        // 0x00: const u8*  [32, 128]
    uint64_t kv_val;       // 0x08: const u8*  [num_blocks, 4096] (16B aligned)
    uint64_t kv_sc;        // 0x10: const f32* [num_blocks, 32]
    uint64_t weights;      // 0x18: const f32* [32]
    uint64_t ctx_lens;     // 0x20: const i32* [1]
    uint64_t block_tables; // 0x28: const i32* [max_blocks]
    uint64_t out_logits;   // 0x30: f32*       [>= cap_len]
    uint64_t oob_flag;     // 0x38: i32*       [1], nullable
    int32_t  cap_len;      // 0x40: min(max_model_len, max_blocks * 32)
    int32_t  num_blocks;   // 0x44: > 0
    int32_t  step_subs;    // 0x48: grid_x * 4
    uint32_t _pad = 0u;    // 0x4C: pad to 80 B
};
static_assert(sizeof(Dsv41C4MlaIdxLogitsT1Args) == 80u, "Dsv41C4MlaIdxLogitsT1Args must be 80 bytes");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, q_fp8)        == 0x00u, "q_fp8 offset mismatch");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, kv_val)       == 0x08u, "kv_val offset mismatch");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, kv_sc)        == 0x10u, "kv_sc offset mismatch");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, weights)      == 0x18u, "weights offset mismatch");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, ctx_lens)     == 0x20u, "ctx_lens offset mismatch");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, block_tables) == 0x28u, "block_tables offset mismatch");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, out_logits)   == 0x30u, "out_logits offset mismatch");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, oob_flag)     == 0x38u, "oob_flag offset mismatch");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, cap_len)      == 0x40u, "cap_len offset mismatch");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, num_blocks)   == 0x44u, "num_blocks offset mismatch");
static_assert(offsetof(Dsv41C4MlaIdxLogitsT1Args, step_subs)    == 0x48u, "step_subs offset mismatch");

struct __attribute__((packed)) Dsv41C4MlaMaskCandArgs {
    uint64_t logits;      // 0x00: f32*       [num_rows, stride0] (16B aligned)
    uint64_t seq_lens;    // 0x08: const i32* [num_rows]
    uint64_t cand_blocks; // 0x10: const i32* [num_rows, topk_blocks]
    int64_t  stride0;     // 0x18: elements/row (% 4 == 0)
    int32_t  topk_blocks; // 0x20: 1..131072
    int32_t  grid_y;      // 0x24: >= 1
};
static_assert(sizeof(Dsv41C4MlaMaskCandArgs) == 40u, "Dsv41C4MlaMaskCandArgs must be 40 bytes");
static_assert(offsetof(Dsv41C4MlaMaskCandArgs, logits)      == 0x00u, "logits offset mismatch");
static_assert(offsetof(Dsv41C4MlaMaskCandArgs, seq_lens)    == 0x08u, "seq_lens offset mismatch");
static_assert(offsetof(Dsv41C4MlaMaskCandArgs, cand_blocks) == 0x10u, "cand_blocks offset mismatch");
static_assert(offsetof(Dsv41C4MlaMaskCandArgs, stride0)     == 0x18u, "stride0 offset mismatch");
static_assert(offsetof(Dsv41C4MlaMaskCandArgs, topk_blocks) == 0x20u, "topk_blocks offset mismatch");
static_assert(offsetof(Dsv41C4MlaMaskCandArgs, grid_y)      == 0x24u, "grid_y offset mismatch");

inline HsacoDeviceSlot& mla_idx_logits_t1_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

inline HsacoDeviceSlot& mla_mask_cand_slot() noexcept {
    static HsacoDeviceSlot s_slot;
    return s_slot;
}

} // namespace detail

void sybila_mla_decode_indexer_logits(
    const void* q_fp8,
    const void* kv_val,
    const void* kv_sc,
    const void* weights,
    const void* ctx_lens,
    const void* block_tables,
    void*       out_logits,
    void*       oob_flag,
    int64_t     stride_q_b,
    int64_t     stride_q_n,
    int64_t     stride_q_h,
    int64_t     stride_kv_blk,
    int64_t     stride_sc_blk,
    int64_t     stride_bt_b,
    int64_t     stride_out_row,
    int32_t     rows,
    int32_t     next_n,
    int32_t     block_size,
    int32_t     max_blocks,
    int32_t     max_model_len,
    int32_t     num_blocks,
    int32_t     ctx_per_row,
    hipStream_t stream
) {
    if (rows <= 0 || max_model_len <= 0 || max_blocks <= 0 || num_blocks <= 0) return;

    const bool fast_ok =
        (rows == 1) &&
        (next_n == 1) &&
        (block_size == 32) &&
        (ctx_per_row == 1) &&
        (stride_q_h == 128) &&
        (stride_kv_blk == 4096) &&
        (stride_sc_blk == 32) &&
        detail::is_ptr_aligned_c4(q_fp8, 4u) &&
        detail::is_ptr_aligned_c4(kv_val, 16u) &&
        detail::is_ptr_aligned_c4(kv_sc, 4u) &&
        detail::is_ptr_aligned_c4(weights, 4u) &&
        detail::is_ptr_aligned_c4(ctx_lens, 4u) &&
        detail::is_ptr_aligned_c4(block_tables, 4u) &&
        detail::is_ptr_aligned_c4(out_logits, 4u) &&
        detail::is_ptr_aligned_or_null_c4(oob_flag, 4u);

    if (fast_ok) {
        int dev = -1;
        hipFunction_t fn = get_cached_hsaco_fn(
            detail::mla_idx_logits_t1_slot(),
            "dsv41_c4_mla_idx_logits_t1_kp",
            stream,
            &dev);

        if (fn != nullptr && dev >= 0) {
            const int64_t cap_len64 = std::min<int64_t>(
                static_cast<int64_t>(max_model_len),
                static_cast<int64_t>(max_blocks) * 32LL);
            if (cap_len64 <= 0) return;

            const int32_t cap_len   = static_cast<int32_t>(cap_len64);
            const int64_t max_subs  = (cap_len64 + 15LL) >> 4;
            const int64_t max_ctas  = (max_subs + 3LL) >> 2;
            const int32_t cu        = detail::get_gfx90a_cu_count_c4(dev);
            const int32_t max_grid  = std::min<int32_t>(cu * 4, 65535);
            const int32_t grid_x    = static_cast<int32_t>(
                std::clamp<int64_t>(max_ctas, 1LL, static_cast<int64_t>(max_grid)));

            detail::Dsv41C4MlaIdxLogitsT1Args args{};
            args.q_fp8        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(q_fp8));
            args.kv_val       = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv_val));
            args.kv_sc        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv_sc));
            args.weights      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(weights));
            args.ctx_lens     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx_lens));
            args.block_tables = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(block_tables));
            args.out_logits   = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out_logits));
            args.oob_flag     = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(oob_flag));
            args.cap_len      = cap_len;
            args.num_blocks   = num_blocks;
            args.step_subs    = grid_x * 4;
            args._pad         = 0u;

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, static_cast<uint32_t>(grid_x), 1u, 1u, 256u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

#ifdef SYBILA_ENABLE_ARCH_CDNA
    cdna::sybila_mla_decode_indexer_logits(
        q_fp8, kv_val, kv_sc, weights, ctx_lens, block_tables, out_logits, oob_flag,
        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
        stride_bt_b, stride_out_row, rows, next_n, block_size,
        max_blocks, max_model_len, num_blocks, ctx_per_row, stream);
#else
    generic::sybila_mla_decode_indexer_logits(
        q_fp8, kv_val, kv_sc, weights, ctx_lens, block_tables, out_logits, oob_flag,
        stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
        stride_bt_b, stride_out_row, rows, next_n, block_size,
        max_blocks, max_model_len, num_blocks, ctx_per_row, stream);
#endif
}

void sybila_mla_mask_logits_candidates(
    float*         logits,
    const int32_t* seq_lens,
    const int32_t* cand_blocks,
    int64_t        num_rows,
    int64_t        stride0,
    int32_t        block_size,
    int32_t        topk_blocks,
    hipStream_t    stream
) {
    if (num_rows <= 0 || topk_blocks <= 0 || block_size <= 0 ||
        logits == nullptr || seq_lens == nullptr || cand_blocks == nullptr) {
        return;
    }

    const bool fast_ok =
        (block_size == 8) &&
        (num_rows <= 65535LL) &&
        (stride0 > 0LL) &&
        ((stride0 & 3LL) == 0LL) &&
        (topk_blocks <= 131072) &&
        detail::is_ptr_aligned_c4(logits, 16u) &&
        detail::is_ptr_aligned_c4(seq_lens, 4u) &&
        detail::is_ptr_aligned_c4(cand_blocks, 4u);

    if (fast_ok) {
        int dev = -1;
        hipFunction_t fn = get_cached_hsaco_fn(
            detail::mla_mask_cand_slot(),
            "dsv41_c4_mla_mask_cand_kp",
            stream,
            &dev);

        if (fn != nullptr && dev >= 0) {
            constexpr int64_t kMaxBitBlocks = 131072LL;
            const int64_t max_blocks_row = std::min<int64_t>(((stride0 - 1LL) >> 3) + 1LL, kMaxBitBlocks);
            const int64_t max_words      = (max_blocks_row + 31LL) >> 5;
            const int64_t max_word_ctas  = std::max<int64_t>(1LL, (max_words + 3LL) >> 2);
            const int32_t cu             = detail::get_gfx90a_cu_count_c4(dev);
            const int64_t target_gy      = std::max<int64_t>(
                1LL, (static_cast<int64_t>(cu) * 2LL + num_rows - 1LL) / num_rows);
            const int32_t grid_y         = static_cast<int32_t>(
                std::clamp<int64_t>(target_gy, 1LL, std::min<int64_t>(max_word_ctas, 65535LL)));

            detail::Dsv41C4MlaMaskCandArgs args{};
            args.logits      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(logits));
            args.seq_lens    = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(seq_lens));
            args.cand_blocks = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cand_blocks));
            args.stride0     = stride0;
            args.topk_blocks = topk_blocks;
            args.grid_y      = grid_y;

            if (sybila::hsaco::HsacoRegistry::launch(
                    fn, static_cast<uint32_t>(num_rows), static_cast<uint32_t>(grid_y), 1u,
                    256u, 1u, 1u, 0u, stream, args) == hipSuccess) {
                return;
            }
            (void)hipGetLastError();
        }
    }

#ifdef SYBILA_ENABLE_ARCH_CDNA
    cdna::sybila_mla_mask_logits_candidates(
        logits, seq_lens, cand_blocks, num_rows, stride0, block_size, topk_blocks, stream);
#else
    generic::sybila_mla_mask_logits_candidates(
        logits, seq_lens, cand_blocks, num_rows, stride0, block_size, topk_blocks, stream);
#endif
}

} // namespace sybila::kernels::gfx90a
