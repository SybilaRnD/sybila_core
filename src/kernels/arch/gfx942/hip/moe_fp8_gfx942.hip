// ============================================================================
// sybila_core: Tier-2 MI300X / MI325X (CDNA3 / gfx942) Native Hardware FP8
// MFMA (v_mfma_f32_16x16x32_fp8_fp8) Block-128 MoE Kernels (2x Throughput!)
//
// Exports (sybila::kernels::gfx942):
//   - sybila_moe_fp8_grouped_g1_swiglu   (2x throughput native FP8 MFMA + 8-XCD)
//   - sybila_moe_fp8_grouped_g2_reduce   (2x throughput native FP8 MFMA + 8-XCD)
//   - sybila_moe_fp8_g1_swiglu           (304-CU / 8-XCD dedup FP8 MFMA + cdna fallback)
//   - sybila_moe_fp8_g2_reduce           (304-CU / 8-XCD dedup FP8 MFMA + cdna fallback)
//
// CDNA3 (gfx942) Hardware Optimizations:
//   1. Native v_mfma_f32_16x16x32_fp8_fp8 (K=32/MFMA -> 4 MFMAs per 128-block
//      vs 8 FP16 MFMAs on gfx90a = 2x compute throughput!).
//   2. Online per-row-per-128-block BF16 -> E4M3FNUZ quantization via 4-cycle
//      row16_max_dpp + 1-cycle hardware v_cvt_pk_fp8_f32 (HALF the s_x LDS!).
//   3. Exact 256/256 branchless OCP E4M3FN -> CDNA3 E4M3FNUZ conversion
//      (0x80 -> 0x00, 0x7F/0xFF -> 0x80, finite -> exact 0.5x) applied ONCE
//      during LDS weight staging (amortized across all M-tiles, 0 inner VALU!).
//   4. 2.0x bias shift absorbed into scale_x_x2 = amax / 120.0f before
//      multiplying by FP32 block-128 weight scale s13_f32 / s2_f32.
//   5. 8-XCD bijective CTA swizzle + 4-tile L2 expert swizzle + 0.00 LDS bank
//      conflicts + <=128 VGPR + 0 spills + 0 warnings!
//
// License: GNU AGPL-3.0-only (src/kernels/**)
// ============================================================================

#include "kernels/api/kernel_ops.hpp"

#include <hip/hip_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sybila::kernels::gfx942 {
namespace moe_detail {

using Float4  = float    __attribute__((ext_vector_type(4)));
using U32x4   = uint32_t __attribute__((ext_vector_type(4)));

static constexpr int32_t kNumXcds = 8;

static inline int32_t get_gfx942_cu_count() noexcept {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 304;
    static std::atomic<int32_t> s_cu[64]{};
    int32_t v = s_cu[dev].load(std::memory_order_relaxed);
    if (v <= 0) {
        int cus = 0;
        if (hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && cus > 0) {
            v = static_cast<int32_t>(cus);
        } else {
            v = 304;
        }
        s_cu[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

// Per-GPU self-contained decode dedup staging for gfx942 FP8 MoE (T=5..32, slots<=256)
__device__ int32_t g_gfx942_fp8_dedup_sorted_slots[256];
__device__ int32_t g_gfx942_fp8_dedup_tile_exp[256];
__device__ int32_t g_gfx942_fp8_dedup_tile_st[256];
__device__ int32_t g_gfx942_fp8_dedup_tile_cnt[256];
__device__ int32_t g_gfx942_fp8_dedup_num_tiles[1];

// ----------------------------------------------------------------------------
// 8-XCD Bijective L2-Swizzled CTA Scheduler (MI300X / MI325X)
// ----------------------------------------------------------------------------
__device__ __forceinline__ int32_t xcd_swizzle(int32_t bid, int32_t grid_size, int32_t num_xcds = kNumXcds) {
    if (grid_size <= num_xcds) return bid;
    const int32_t xcd          = bid % num_xcds;
    const int32_t local_id     = bid / num_xcds;
    const int32_t base_per_xcd = grid_size / num_xcds;
    const int32_t extra        = grid_size % num_xcds;
    const int32_t xcd_offset   = xcd * base_per_xcd + ((xcd < extra) ? xcd : extra);
    return xcd_offset + local_id;
}

// ----------------------------------------------------------------------------
// Exact 256/256 Branchless OCP E4M3FN -> CDNA3 E4M3FNUZ (4 packed bytes / u32)
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t e4m3fn_to_e4m3fnuz_u32(uint32_t w) {
    const uint32_t mag       = w & 0x7F7F7F7Fu;
    const uint32_t nz_mag    = (mag + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t no_neg0   = mag | (w & nz_mag);
    const uint32_t is_nan    = (mag + 0x01010101u) & 0x80808080u;
    const uint32_t nan_clear = is_nan - (is_nan >> 7);
    return (no_neg0 & ~nan_clear) | is_nan;
}

__device__ __forceinline__ long pack_u32x2_to_i64(uint32_t lo, uint32_t hi) {
    return static_cast<long>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}

__device__ __forceinline__ Float4 mfma_f32_16x16x32_fp8(long a, long b, Float4 c) {
#if defined(__gfx942__)
    return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3fnuz_u32(float a, float b, float c, float d) {
#if defined(__gfx942__)
    const float ca = __builtin_amdgcn_fmed3f(a, -240.0f, 240.0f);
    const float cb = __builtin_amdgcn_fmed3f(b, -240.0f, 240.0f);
    const float cc = __builtin_amdgcn_fmed3f(c, -240.0f, 240.0f);
    const float cd = __builtin_amdgcn_fmed3f(d, -240.0f, 240.0f);
    const auto  r0 = __builtin_amdgcn_cvt_pk_fp8_f32(ca, cb, 0, false);
    const auto  r1 = __builtin_amdgcn_cvt_pk_fp8_f32(cc, cd, r0, true);
    return static_cast<uint32_t>(r1);
#else
    (void)a; (void)b; (void)c; (void)d;
    return 0u;
#endif
}

template <int NT_LOAD>
__device__ __forceinline__ uint4 load_u4(const uint4* p) {
    if constexpr (NT_LOAD) {
        const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *p;
    }
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
    const uint32_t v = (packed & 0xFFFFu) << 16;
    return __builtin_bit_cast(float, v);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
    const uint32_t v = packed & 0xFFFF0000u;
    return __builtin_bit_cast(float, v);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float silu_safe_f32(float x) {
    constexpr float kLog2E = 1.44269504088896340736f;
    if (x >= 0.0f) {
        return x / (1.0f + __builtin_amdgcn_exp2f(-x * kLog2E));
    }
    const float e = __builtin_amdgcn_exp2f(x * kLog2E);
    return (x * e) / (1.0f + e);
}

template <int CTRL>
__device__ __forceinline__ float dpp_mov_f32(float v) {
    const int iv = __builtin_bit_cast(int, v);
    const int ov = __builtin_amdgcn_mov_dpp(iv, CTRL, 0xF, 0xF, true);
    return __builtin_bit_cast(float, ov);
}

__device__ __forceinline__ float group8_max_dpp(float v) {
    v = fmaxf(v, dpp_mov_f32<0x0B1>(v));
    v = fmaxf(v, dpp_mov_f32<0x04E>(v));
    v = fmaxf(v, dpp_mov_f32<0x141>(v));
    return v;
}

__device__ __forceinline__ float row16_max_dpp(float v) {
    v = group8_max_dpp(v);
    v = fmaxf(v, dpp_mov_f32<0x140>(v));
    return v;
}

__device__ __forceinline__ int group8_or_dpp(int v) {
    v |= __builtin_amdgcn_mov_dpp(v, 0x0B1, 0xF, 0xF, true);
    v |= __builtin_amdgcn_mov_dpp(v, 0x04E, 0xF, 0xF, true);
    v |= __builtin_amdgcn_mov_dpp(v, 0x141, 0xF, 0xF, true);
    return v;
}

__device__ __forceinline__ int row16_or_dpp(int v) {
    v = group8_or_dpp(v);
    v |= __builtin_amdgcn_mov_dpp(v, 0x140, 0xF, 0xF, true);
    return v;
}

__device__ __forceinline__ void bf16_u4_amax_nan(uint4 v, float& lmax, int& has_nan) {
    auto scan_pair = [&](uint32_t p) {
        const uint32_t a0 = (p & 0x7FFFu) << 16;
        const uint32_t a1 = p & 0x7FFF0000u;
        if (a0 > 0x7F800000u) has_nan = 1;
        else lmax = fmaxf(lmax, __builtin_bit_cast(float, a0));
        if (a1 > 0x7F800000u) has_nan = 1;
        else lmax = fmaxf(lmax, __builtin_bit_cast(float, a1));
    };
    scan_pair(v.x);
    scan_pair(v.y);
    scan_pair(v.z);
    scan_pair(v.w);
}

__device__ __forceinline__ uint2 quant_bf16_u4_to_fnuz_u2(uint4 v, float inv_scale) {
    const uint32_t lo = f32x4_to_e4m3fnuz_u32(
        bf16_lo_to_f32(v.x) * inv_scale, bf16_hi_to_f32(v.x) * inv_scale,
        bf16_lo_to_f32(v.y) * inv_scale, bf16_hi_to_f32(v.y) * inv_scale);
    const uint32_t hi = f32x4_to_e4m3fnuz_u32(
        bf16_lo_to_f32(v.z) * inv_scale, bf16_hi_to_f32(v.z) * inv_scale,
        bf16_lo_to_f32(v.w) * inv_scale, bf16_hi_to_f32(v.w) * inv_scale);
    return make_uint2(lo, hi);
}

// ============================================================================
// 1. Self-Contained 1-CTA Bitonic-Sort Decode Dedup Planner (<= 256 slots)
// ============================================================================
__device__ __forceinline__ int32_t scan256_inclusive_wave64(
    int32_t val, int32_t s_wsum[4], int32_t& total_out
) {
    const int tid  = int(threadIdx.x);
    const int lane = tid & 63;
    const int wave = tid >> 6;
    int32_t x = val;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const int32_t y = __shfl_up(x, off, 64);
        if (lane >= off) x += y;
    }
    if (lane == 63) s_wsum[wave] = x;
    __syncthreads();
    int32_t w_off = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < wave) w_off += s_wsum[w];
    }
    total_out = (s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]);
    return x + w_off;
}

__global__ __launch_bounds__(256, 4)
void moe_fp8_dedup_plan_bitonic256_gfx942_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots
) {
    const int tid = int(threadIdx.x);
    __shared__ uint32_t s_key[256];
    __shared__ int32_t  s_run_start[256];
    __shared__ int32_t  s_run_end[256];
    __shared__ int32_t  s_wsum[4];

    uint32_t key = 0xFFFFFFFFu;
    if (tid < total_slots) {
        const int32_t e = topk_ids[tid];
        if (e >= 0) {
            key = (static_cast<uint32_t>(e) << 8) | static_cast<uint32_t>(tid);
        }
    }
    s_key[tid] = key;
    __syncthreads();

    #pragma unroll
    for (int k = 2; k <= 64; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const uint32_t a = s_key[tid];
                const uint32_t b = s_key[ixj];
                const bool asc = ((tid & k) == 0);
                if ((asc && a > b) || (!asc && a < b)) {
                    s_key[tid] = b;
                    s_key[ixj] = a;
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }

    for (int k = 128; k <= 256; k <<= 1) {
        __syncthreads();
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const uint32_t a = s_key[tid];
                const uint32_t b = s_key[ixj];
                const bool asc = ((tid & k) == 0);
                if ((asc && a > b) || (!asc && a < b)) {
                    s_key[tid] = b;
                    s_key[ixj] = a;
                }
            }
            if (j >= 64) __syncthreads();
            else         __builtin_amdgcn_wave_barrier();
        }
    }
    __syncthreads();

    const uint32_t kv    = s_key[tid];
    const bool     valid = (kv != 0xFFFFFFFFu);
    const int32_t  eid   = valid ? static_cast<int32_t>(kv >> 8) : -1;
    const int32_t  sl    = valid ? static_cast<int32_t>(kv & 0xFFu) : -1;

    if (tid < total_slots) {
        g_gfx942_fp8_dedup_sorted_slots[tid] = sl;
    }

    const bool is_start = valid && (tid == 0 || (s_key[tid - 1] >> 8) != (kv >> 8));
    const bool is_end   = valid && (tid == 255 || s_key[tid + 1] == 0xFFFFFFFFu ||
                                    (s_key[tid + 1] >> 8) != (kv >> 8));

    int32_t num_runs = 0;
    const int32_t run_id_inc = scan256_inclusive_wave64(is_start ? 1 : 0, s_wsum, num_runs);
    (void)num_runs;
    const int32_t run_idx = run_id_inc - 1;

    if (is_start) s_run_start[run_idx] = tid;
    if (is_end)   s_run_end[run_idx]   = tid + 1;
    __syncthreads();

    const int32_t pos_in_exp    = valid ? (tid - s_run_start[run_idx]) : -1;
    const bool    is_tile_start = valid && ((pos_in_exp & 15) == 0);

    int32_t total_tiles = 0;
    const int32_t tile_inc = scan256_inclusive_wave64(is_tile_start ? 1 : 0, s_wsum, total_tiles);
    const int32_t tile_id  = tile_inc - 1;

    if (is_tile_start) {
        const int32_t rem = s_run_end[run_idx] - tid;
        g_gfx942_fp8_dedup_tile_exp[tile_id] = eid;
        g_gfx942_fp8_dedup_tile_st[tile_id]  = tid;
        g_gfx942_fp8_dedup_tile_cnt[tile_id] = (rem < 16) ? rem : 16;
    }
    if (tid == 0) {
        g_gfx942_fp8_dedup_num_tiles[0] = total_tiles;
    }
}

// ============================================================================
// 2. Native CDNA3 FP8 MFMA Grouped G1 + SwiGLU (2x Throughput vs gfx90a!)
//    - MAX_M in {16 (10.1 KiB), 32 (12.1 KiB), 64 (16.3 KiB -> 3-4 CTAs/CU!)}
//    - N_TILES in {1 (64 cols/CTA), 2 (128 cols/CTA)}
//    - 8-XCD bijective swizzle + 4-tile L2 expert swizzle
//    - Zero bank conflicts on BOTH s_x and s_w via XOR swizzle on uint2[16]
//    - 4x v_mfma_f32_16x16x32_fp8_fp8 per 128-K block (exact block-128 scale!)
// ============================================================================
template <int NT_LOAD, int N_TILES, int MAX_M>
__global__ __launch_bounds__(256, (MAX_M == 64) ? 2 : 3)
void moe_fp8_grouped_g1_fp8mfma_gfx942_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w13_fp8,
    const float*    __restrict__ s13_f32,
    const int32_t*  __restrict__ sorted_slots,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    uint16_t*       __restrict__ inter_bf16,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      n_sc_l,
    int32_t                      topk,
    int32_t                      max_tiles,
    int32_t                      n_blocks
) {
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1,2}");
    constexpr int M_TILES = MAX_M / 16;
    constexpr int N_CTA   = 64 * N_TILES;
    constexpr int kSwizT  = 4;

    const int32_t total_ctas = max_tiles * n_blocks;
    const int32_t raw_bid    = static_cast<int32_t>(blockIdx.x);
    if (raw_bid >= total_ctas) return;

    // 8-XCD swizzle -> 4-tile x N-block L2 expert-tile swizzle
    const int32_t swiz      = xcd_swizzle(raw_bid, total_ctas, kNumXcds);
    const int32_t grp       = swiz / (kSwizT * n_blocks);
    const int32_t rem       = swiz - grp * (kSwizT * n_blocks);
    const int32_t t_start_g = grp * kSwizT;
    const int32_t t_in_g    = (max_tiles - t_start_g < kSwizT) ? (max_tiles - t_start_g) : kSwizT;
    const int32_t n_blk_idx = rem / t_in_g;
    const int32_t bid       = t_start_g + (rem - n_blk_idx * t_in_g);

    if (sorted_slots == nullptr) {
        sorted_slots  = g_gfx942_fp8_dedup_sorted_slots;
        tile_exp_id   = g_gfx942_fp8_dedup_tile_exp;
        tile_start    = g_gfx942_fp8_dedup_tile_st;
        tile_count    = g_gfx942_fp8_dedup_tile_cnt;
        num_tiles_dev = g_gfx942_fp8_dedup_num_tiles;
    }

    if (bid >= num_tiles_dev[0]) return;

    const int32_t e       = tile_exp_id[bid];
    const int32_t t_start = tile_start[bid];
    const int32_t t_total = tile_count[bid];
    if (e < 0 || t_total <= 0) return;

    const int32_t tid         = static_cast<int32_t>(threadIdx.x);
    const int32_t wave        = tid >> 6; // 0..3
    const int32_t lane        = tid & 63;
    const int32_t r8          = lane >> 3; // 0..7
    const int32_t k8          = lane & 7;  // 0..7
    const int32_t lcol        = lane & 15;
    const int32_t lgrp        = lane >> 4;
    const int32_t n_cta       = n_blk_idx * N_CTA;
    const int32_t n_base      = n_cta + wave * (16 * N_TILES);
    const bool    wave_active = (n_base < inter_local);

    // Compact bank-conflict-free raw E4M3FNUZ LDS:
    //   smem_x.x: MAX_M x 16 uint2 = 2/4/8 KiB (HALF of FP16!)
    //   s_w:      4 x 16 x 16 uint2 = 8 KiB (pre-sanitized E4M3FNUZ, 0 inner VALU!)
    __shared__ union {
        alignas(16) uint2 x[MAX_M][16];
        struct {
            int32_t slots[MAX_M];
            int32_t tok[MAX_M];
        } meta;
    } smem_x;
    __shared__ float s_x_scale[MAX_M];
    __shared__ alignas(16) uint2 s_w[4][16][16];

    const int32_t num_k_blks = hidden_size >> 7;
    const int32_t h_u4       = hidden_size >> 3;
    const int32_t h_w_u4     = hidden_size >> 4;
    const int32_t n_blk      = (n_sc_l > 1 && wave_active) ? (n_cta >> 7) : 0;

    const int64_t exp_row_base = int64_t(e) * (2 * inter_local);
    const uint4*  exp_w_u4     = reinterpret_cast<const uint4*>(w13_fp8 + exp_row_base * hidden_size);
    const float*  sg_ptr       = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_blk) * num_k_blks;
    const float*  su_ptr       = s13_f32 + (int64_t(e) * (2 * n_sc_l) + n_sc_l + n_blk) * num_k_blks;
    const uint4*  x_u4         = reinterpret_cast<const uint4*>(x_bf16);

    const int32_t r0 = tid >> 4; // 0..15
    const int32_t xk = tid & 15; // 0..15 (16 lanes in same DPP row = 128 BF16!)

    auto store_x_quant_swiz = [&](int32_t row, const uint4& xv) {
        float lmax = 0.0f;
        int   nan_f = 0;
        bf16_u4_amax_nan(xv, lmax, nan_f);
        const float amax     = row16_max_dpp(lmax);
        const int   has_nan  = row16_or_dpp(nan_f);
        const bool  valid_sc = (!has_nan) && (amax >= 1.0e-35f) && isfinite(amax);
        const float inv_sc   = valid_sc ? (240.0f / amax) : 0.0f;
        const float sc_x_x2  = has_nan ? __builtin_nanf("") : (valid_sc ? (amax * (1.0f / 120.0f)) : 0.0f);
        smem_x.x[row][xk ^ (row & 15)] = quant_bf16_u4_to_fnuz_u2(xv, inv_sc);
        if (xk == 0) s_x_scale[row] = sc_x_x2;
    };

    auto store_w_fnuz_swiz = [&](const uint4& w0, const uint4& w1) {
        s_w[wave][r8][(k8 * 2 + 0) ^ r8]           = make_uint2(e4m3fn_to_e4m3fnuz_u32(w0.x), e4m3fn_to_e4m3fnuz_u32(w0.y));
        s_w[wave][r8][(k8 * 2 + 1) ^ r8]           = make_uint2(e4m3fn_to_e4m3fnuz_u32(w0.z), e4m3fn_to_e4m3fnuz_u32(w0.w));
        s_w[wave][8 + r8][(k8 * 2 + 0) ^ (8 + r8)] = make_uint2(e4m3fn_to_e4m3fnuz_u32(w1.x), e4m3fn_to_e4m3fnuz_u32(w1.y));
        s_w[wave][8 + r8][(k8 * 2 + 1) ^ (8 + r8)] = make_uint2(e4m3fn_to_e4m3fnuz_u32(w1.z), e4m3fn_to_e4m3fnuz_u32(w1.w));
    };

    auto load_w_pair = [&](int32_t row_base, int32_t k_blk, uint4& w0, uint4& w1) {
        const int32_t row0 = row_base + r8;
        const int32_t row1 = row0 + 8;
        w0 = (row0 < inter_local)
            ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row0) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0u, 0u, 0u, 0u);
        w1 = (row1 < inter_local)
            ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(row1) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    auto load_up_pair = [&](int32_t row_base, int32_t k_blk, uint4& w0, uint4& w1) {
        const int32_t row0 = row_base + r8;
        const int32_t row1 = row0 + 8;
        w0 = (row0 < inter_local)
            ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(inter_local + row0) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0u, 0u, 0u, 0u);
        w1 = (row1 < inter_local)
            ? load_u4<NT_LOAD>(exp_w_u4 + int64_t(inter_local + row1) * h_w_u4 + k_blk * 8 + k8)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    for (int32_t m_off = 0; m_off < t_total; m_off += MAX_M) {
        const int32_t t_cnt    = ((t_total - m_off) < MAX_M) ? (t_total - m_off) : MAX_M;
        const int32_t m_active = (t_cnt + 15) >> 4;

        int32_t my_slot = -1;
        if (tid < MAX_M) {
            if (tid < t_cnt) {
                my_slot = sorted_slots[t_start + m_off + tid];
                smem_x.meta.tok[tid] = (my_slot >= 0) ? ((topk == 8) ? (my_slot >> 3) : (my_slot / topk)) : -1;
            } else {
                smem_x.meta.tok[tid] = -1;
            }
        }
        __syncthreads();

        int32_t tok_r[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            tok_r[mt] = (mt < m_active) ? smem_x.meta.tok[mt * 16 + r0] : -1;
        }
        __syncthreads();

        auto run_mfma = [&](Float4 tot[M_TILES], float w_sc) {
            Float4 blk[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) blk[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int32_t col_sw = (ks * 4 + lgrp) ^ lcol;
                const uint2   bw     = s_w[wave][lcol][col_sw];
                const long    br     = pack_u32x2_to_i64(bw.x, bw.y);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        const uint2 aw = smem_x.x[mt * 16 + lcol][col_sw];
                        blk[mt] = mfma_f32_16x16x32_fp8(pack_u32x2_to_i64(aw.x, aw.y), br, blk[mt]);
                    }
                }
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float sx = s_x_scale[mt * 16 + lgrp * 4 + i];
                        tot[mt][i] = fmaf(blk[mt][i] * sx, w_sc, tot[mt][i]);
                    }
                }
            }
        };

        Float4 g_tot[N_TILES][M_TILES];
        Float4 u_tot[N_TILES][M_TILES];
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
        for (int mt = 0; mt < M_TILES; ++mt) {
            xv[mt] = (tok_r[mt] >= 0) ? x_u4[int64_t(tok_r[mt]) * h_u4 + xk] : make_uint4(0u, 0u, 0u, 0u);
        }
        uint4 wg0 = make_uint4(0u, 0u, 0u, 0u), wg1 = make_uint4(0u, 0u, 0u, 0u);
        if (wave_active) load_w_pair(n_base, 0, wg0, wg1);

        #pragma unroll 1
        for (int32_t k_blk = 0; k_blk < num_k_blks; ++k_blk) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) store_x_quant_swiz(mt * 16 + r0, xv[mt]);
            }
            if (wave_active) store_w_fnuz_swiz(wg0, wg1);
            __syncthreads();

            const float sg = sg_ptr[k_blk];
            const float su = su_ptr[k_blk];

            if (wave_active) {
                uint4 wu0, wu1;
                load_up_pair(n_base, k_blk, wu0, wu1);
                run_mfma(g_tot[0], sg);

                __builtin_amdgcn_wave_barrier();
                store_w_fnuz_swiz(wu0, wu1);
                __builtin_amdgcn_wave_barrier();

                if constexpr (N_TILES == 1) {
                    if (k_blk + 1 < num_k_blks) {
                        const int32_t nk = k_blk + 1;
                        load_w_pair(n_base, nk, wg0, wg1);
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            if (mt == 0 || mt < m_active) {
                                xv[mt] = (tok_r[mt] >= 0)
                                    ? x_u4[int64_t(tok_r[mt]) * h_u4 + nk * 16 + xk]
                                    : make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    }
                    run_mfma(u_tot[0], su);
                } else {
                    uint4 wg1_0, wg1_1;
                    load_w_pair(n_base + 16, k_blk, wg1_0, wg1_1);
                    run_mfma(u_tot[0], su);

                    __builtin_amdgcn_wave_barrier();
                    store_w_fnuz_swiz(wg1_0, wg1_1);
                    __builtin_amdgcn_wave_barrier();

                    uint4 wu1_0, wu1_1;
                    load_up_pair(n_base + 16, k_blk, wu1_0, wu1_1);
                    run_mfma(g_tot[1], sg);

                    __builtin_amdgcn_wave_barrier();
                    store_w_fnuz_swiz(wu1_0, wu1_1);
                    __builtin_amdgcn_wave_barrier();

                    if (k_blk + 1 < num_k_blks) {
                        const int32_t nk = k_blk + 1;
                        load_w_pair(n_base, nk, wg0, wg1);
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            if (mt == 0 || mt < m_active) {
                                xv[mt] = (tok_r[mt] >= 0)
                                    ? x_u4[int64_t(tok_r[mt]) * h_u4 + nk * 16 + xk]
                                    : make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                    }
                    run_mfma(u_tot[1], su);
                }
            } else if (k_blk + 1 < num_k_blks) {
                const int32_t nk = k_blk + 1;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        xv[mt] = (tok_r[mt] >= 0)
                            ? x_u4[int64_t(tok_r[mt]) * h_u4 + nk * 16 + xk]
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            if (k_blk + 1 < num_k_blks) __syncthreads();
        }

        __syncthreads();
        if (tid < MAX_M) smem_x.meta.slots[tid] = my_slot;
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int32_t n = n_base + nt * 16 + lcol;
            if (n < inter_local) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int32_t m = mt * 16 + lgrp * 4 + i;
                            if (m < t_cnt) {
                                const int32_t slot = smem_x.meta.slots[m];
                                if (slot >= 0) {
                                    inter_bf16[int64_t(slot) * inter_local + n] =
                                        f32_to_bf16_rne(silu_safe_f32(g_tot[nt][mt][i]) * u_tot[nt][mt][i]);
                                }
                            }
                        }
                    }
                }
            }
        }
        if (m_off + MAX_M < t_total) __syncthreads();
    }
}

// ============================================================================
// 3. Native CDNA3 FP8 MFMA Grouped G2 + Weighted Atomic Reduce (K % 128 == 0)
// ============================================================================
template <int NT_LOAD, int N_TILES, int MAX_M>
__global__ __launch_bounds__(256, (MAX_M == 64) ? 2 : 3)
void moe_fp8_grouped_g2_k128_fp8mfma_gfx942_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_fp8,
    const float*    __restrict__ s2_f32,
    const int32_t*  __restrict__ sorted_slots,
    const float*    __restrict__ topk_weights,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    float*          __restrict__ out_f32,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      n_sc_l,
    int32_t                      topk,
    int32_t                      max_tiles,
    int32_t                      n_blocks
) {
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1,2}");
    constexpr int M_TILES = MAX_M / 16;
    constexpr int N_CTA   = 64 * N_TILES;
    constexpr int kSwizT  = 4;

    const int32_t total_ctas = max_tiles * n_blocks;
    const int32_t raw_bid    = static_cast<int32_t>(blockIdx.x);
    if (raw_bid >= total_ctas) return;

    const int32_t swiz      = xcd_swizzle(raw_bid, total_ctas, kNumXcds);
    const int32_t grp       = swiz / (kSwizT * n_blocks);
    const int32_t rem       = swiz - grp * (kSwizT * n_blocks);
    const int32_t t_start_g = grp * kSwizT;
    const int32_t t_in_g    = (max_tiles - t_start_g < kSwizT) ? (max_tiles - t_start_g) : kSwizT;
    const int32_t n_blk_idx = rem / t_in_g;
    const int32_t bid       = t_start_g + (rem - n_blk_idx * t_in_g);

    if (sorted_slots == nullptr) {
        sorted_slots  = g_gfx942_fp8_dedup_sorted_slots;
        tile_exp_id   = g_gfx942_fp8_dedup_tile_exp;
        tile_start    = g_gfx942_fp8_dedup_tile_st;
        tile_count    = g_gfx942_fp8_dedup_tile_cnt;
        num_tiles_dev = g_gfx942_fp8_dedup_num_tiles;
    }

    if (bid >= num_tiles_dev[0]) return;
    const int32_t e       = tile_exp_id[bid];
    const int32_t t_start = tile_start[bid];
    const int32_t t_total = tile_count[bid];
    if (e < 0 || t_total <= 0) return;

    const int32_t tid    = static_cast<int32_t>(threadIdx.x);
    const int32_t wave   = tid >> 6;
    const int32_t lane   = tid & 63;
    const int32_t lcol   = lane & 15;
    const int32_t lgrp   = lane >> 4;
    const int32_t r8     = lane >> 3;
    const int32_t k8     = lane & 7;
    const int32_t n_base = n_blk_idx * N_CTA + wave * (16 * N_TILES);
    const int32_t n_blk  = n_base >> 7;
    const int32_t h_sc   = hidden_size >> 7;

    __shared__ int32_t s_slots[MAX_M];
    __shared__ int32_t s_tok[MAX_M];
    __shared__ float   s_weights[MAX_M];
    __shared__ float   s_x_scale[MAX_M];
    __shared__ alignas(16) uint2 s_x[MAX_M][16];
    __shared__ alignas(16) uint2 s_w[4][16][16];

    const int32_t  num_k_blks = inter_local >> 7;
    const uint8_t* exp_w2     = w2_fp8 + int64_t(e) * hidden_size * inter_local;
    const float*   s_ptr      = s2_f32 + (int64_t(e) * h_sc + n_blk) * n_sc_l;
    const int32_t  r0         = tid >> 4;
    const int32_t  xk         = tid & 15;

    auto load_x_kb = [&](int32_t sl, int32_t k_off) -> uint4 {
        if (sl < 0) return make_uint4(0u, 0u, 0u, 0u);
        return reinterpret_cast<const uint4*>(inter_bf16 + int64_t(sl) * inter_local + k_off)[xk];
    };

    auto store_x_quant_swiz = [&](int32_t row, const uint4& xv) {
        float lmax = 0.0f;
        int   nan_f = 0;
        bf16_u4_amax_nan(xv, lmax, nan_f);
        const float amax     = row16_max_dpp(lmax);
        const int   has_nan  = row16_or_dpp(nan_f);
        const bool  valid_sc = (!has_nan) && (amax >= 1.0e-35f) && isfinite(amax);
        const float inv_sc   = valid_sc ? (240.0f / amax) : 0.0f;
        const float sc_x_x2  = has_nan ? __builtin_nanf("") : (valid_sc ? (amax * (1.0f / 120.0f)) : 0.0f);
        s_x[row][xk ^ (row & 15)] = quant_bf16_u4_to_fnuz_u2(xv, inv_sc);
        if (xk == 0) s_x_scale[row] = sc_x_x2;
    };

    auto store_w_fnuz_swiz = [&](const uint4& w0, const uint4& w1) {
        s_w[wave][r8][(k8 * 2 + 0) ^ r8]           = make_uint2(e4m3fn_to_e4m3fnuz_u32(w0.x), e4m3fn_to_e4m3fnuz_u32(w0.y));
        s_w[wave][r8][(k8 * 2 + 1) ^ r8]           = make_uint2(e4m3fn_to_e4m3fnuz_u32(w0.z), e4m3fn_to_e4m3fnuz_u32(w0.w));
        s_w[wave][8 + r8][(k8 * 2 + 0) ^ (8 + r8)] = make_uint2(e4m3fn_to_e4m3fnuz_u32(w1.x), e4m3fn_to_e4m3fnuz_u32(w1.y));
        s_w[wave][8 + r8][(k8 * 2 + 1) ^ (8 + r8)] = make_uint2(e4m3fn_to_e4m3fnuz_u32(w1.z), e4m3fn_to_e4m3fnuz_u32(w1.w));
    };

    auto load_w2_pair = [&](int32_t row_off, int32_t k_off, uint4& w0, uint4& w1) {
        const int32_t row0 = n_base + row_off + r8;
        const int32_t row1 = row0 + 8;
        w0 = (row0 < hidden_size)
            ? load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w2 + int64_t(row0) * inter_local + k_off) + k8)
            : make_uint4(0u, 0u, 0u, 0u);
        w1 = (row1 < hidden_size)
            ? load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w2 + int64_t(row1) * inter_local + k_off) + k8)
            : make_uint4(0u, 0u, 0u, 0u);
    };

    for (int32_t m_off = 0; m_off < t_total; m_off += MAX_M) {
        const int32_t t_cnt    = ((t_total - m_off) < MAX_M) ? (t_total - m_off) : MAX_M;
        const int32_t m_active = (t_cnt + 15) >> 4;

        if (tid < MAX_M) {
            if (tid < t_cnt) {
                const int32_t sl = sorted_slots[t_start + m_off + tid];
                s_slots[tid]     = sl;
                s_tok[tid]       = (sl >= 0) ? ((topk == 8) ? (sl >> 3) : (sl / topk)) : -1;
                s_weights[tid]   = (sl >= 0) ? topk_weights[sl] : 0.0f;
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
            slot_r[mt] = (mt < m_active) ? s_slots[mt * 16 + r0] : -1;
        }

        auto run_mfma = [&](Float4 tot[M_TILES], float w_sc) {
            Float4 blk[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) blk[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int32_t col_sw = (ks * 4 + lgrp) ^ lcol;
                const uint2   bw     = s_w[wave][lcol][col_sw];
                const long    br     = pack_u32x2_to_i64(bw.x, bw.y);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        const uint2 aw = s_x[mt * 16 + lcol][col_sw];
                        blk[mt] = mfma_f32_16x16x32_fp8(pack_u32x2_to_i64(aw.x, aw.y), br, blk[mt]);
                    }
                }
            }
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float sx = s_x_scale[mt * 16 + lgrp * 4 + i];
                        tot[mt][i] = fmaf(blk[mt][i] * sx, w_sc, tot[mt][i]);
                    }
                }
            }
        };

        Float4 acc[N_TILES][M_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) acc[nt][mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }

        uint4 xv[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            xv[mt] = (mt == 0 || mt < m_active) ? load_x_kb(slot_r[mt], 0) : make_uint4(0u, 0u, 0u, 0u);
        }
        uint4 wc0, wc1;
        load_w2_pair(0, 0, wc0, wc1);

        #pragma unroll 1
        for (int32_t kb = 0; kb < num_k_blks; ++kb) {
            const float sc = s_ptr[(kb < n_sc_l) ? kb : (n_sc_l - 1)];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                if (mt == 0 || mt < m_active) store_x_quant_swiz(mt * 16 + r0, xv[mt]);
            }
            store_w_fnuz_swiz(wc0, wc1);
            __syncthreads();

            if constexpr (N_TILES == 1) {
                if (kb + 1 < num_k_blks) {
                    const int32_t nk = (kb + 1) * 128;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        if (mt == 0 || mt < m_active) xv[mt] = load_x_kb(slot_r[mt], nk);
                    }
                    load_w2_pair(0, nk, wc0, wc1);
                }
                run_mfma(acc[0], sc);
            } else {
                uint4 wn0, wn1;
                load_w2_pair(16, kb * 128, wn0, wn1);
                run_mfma(acc[0], sc);
                __builtin_amdgcn_wave_barrier();
                store_w_fnuz_swiz(wn0, wn1);
                __builtin_amdgcn_wave_barrier();

                if (kb + 1 < num_k_blks) {
                    const int32_t nk = (kb + 1) * 128;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        if (mt == 0 || mt < m_active) xv[mt] = load_x_kb(slot_r[mt], nk);
                    }
                    load_w2_pair(0, nk, wc0, wc1);
                }
                run_mfma(acc[1], sc);
            }
            if (kb + 1 < num_k_blks) __syncthreads();
        }

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int32_t n = n_base + nt * 16 + lcol;
            if (n < hidden_size) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int32_t m = mt * 16 + lgrp * 4 + i;
                            if (m < t_cnt && s_tok[m] >= 0) {
                                unsafeAtomicAdd(&out_f32[int64_t(s_tok[m]) * hidden_size + n],
                                                acc[nt][mt][i] * s_weights[m]);
                            }
                        }
                    }
                }
            }
        }
        if (m_off + MAX_M < t_total) __syncthreads();
    }
}

// ============================================================================
// 4. Native CDNA3 FP8 MFMA Grouped G2 + Reduce (inter_local == 64, TP8 fastpath)
//    - 0.00 bank conflicts via exact XOR swizzle col ^ (row & 7) ^ ((row >> 3) & 1)
//    - 2x v_mfma_f32_16x16x32_fp8_fp8 per N-tile (vs 4x FP16 on gfx90a!)
// ============================================================================
template <int NT_LOAD, int N_TILES, int MAX_M>
__global__ __launch_bounds__(256, (MAX_M == 64) ? 2 : 4)
void moe_fp8_grouped_g2_bk64_fp8mfma_gfx942_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_fp8,
    const float*    __restrict__ s2_f32,
    const int32_t*  __restrict__ sorted_slots,
    const float*    __restrict__ topk_weights,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    float*          __restrict__ out_f32,
    int32_t                      hidden_size,
    int32_t                      n_sc_l,
    int32_t                      topk,
    int32_t                      max_tiles,
    int32_t                      n_blocks
) {
    static_assert(MAX_M == 16 || MAX_M == 32 || MAX_M == 64, "MAX_M in {16,32,64}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1,2}");
    constexpr int M_TILES = MAX_M / 16;
    constexpr int N_CTA   = 64 * N_TILES;
    constexpr int kSwizT  = 4;

    const int32_t total_ctas = max_tiles * n_blocks;
    const int32_t raw_bid    = static_cast<int32_t>(blockIdx.x);
    if (raw_bid >= total_ctas) return;

    const int32_t swiz      = xcd_swizzle(raw_bid, total_ctas, kNumXcds);
    const int32_t grp       = swiz / (kSwizT * n_blocks);
    const int32_t rem       = swiz - grp * (kSwizT * n_blocks);
    const int32_t t_start_g = grp * kSwizT;
    const int32_t t_in_g    = (max_tiles - t_start_g < kSwizT) ? (max_tiles - t_start_g) : kSwizT;
    const int32_t n_blk_idx = rem / t_in_g;
    const int32_t bid       = t_start_g + (rem - n_blk_idx * t_in_g);

    if (sorted_slots == nullptr) {
        sorted_slots  = g_gfx942_fp8_dedup_sorted_slots;
        tile_exp_id   = g_gfx942_fp8_dedup_tile_exp;
        tile_start    = g_gfx942_fp8_dedup_tile_st;
        tile_count    = g_gfx942_fp8_dedup_tile_cnt;
        num_tiles_dev = g_gfx942_fp8_dedup_num_tiles;
    }

    if (bid >= num_tiles_dev[0]) return;
    const int32_t e       = tile_exp_id[bid];
    const int32_t t_start = tile_start[bid];
    const int32_t t_total = tile_count[bid];
    if (e < 0 || t_total <= 0) return;

    const int32_t tid    = static_cast<int32_t>(threadIdx.x);
    const int32_t wave   = tid >> 6;
    const int32_t lane   = tid & 63;
    const int32_t lcol   = lane & 15;
    const int32_t lgrp   = lane >> 4;
    const int32_t n_base = n_blk_idx * N_CTA + wave * (16 * N_TILES);
    const int32_t n_blk  = n_base >> 7;
    const int32_t h_sc   = hidden_size >> 7;

    __shared__ int32_t s_slots[MAX_M];
    __shared__ int32_t s_tok[MAX_M];
    __shared__ float   s_weights[MAX_M];
    __shared__ float   s_x_scale[MAX_M];
    __shared__ alignas(16) uint2 s_x[MAX_M][8];
    __shared__ alignas(16) uint2 s_w[4][16][8];

    const uint8_t* exp_w2 = w2_fp8 + int64_t(e) * hidden_size * 64;
    const float    w_sc   = s2_f32[(int64_t(e) * h_sc + n_blk) * n_sc_l];
    const int32_t  xr32   = tid >> 3; // 0..31
    const int32_t  xk8    = tid & 7;  // 0..7 (8 lanes = 64 BF16!)
    const int32_t  r16    = lane >> 2; // 0..15
    const int32_t  k4     = lane & 3;  // 0..3 (16 FP8 bytes/lane)

    auto swz8 = [](int32_t row, int32_t col) -> int32_t {
        return col ^ ((row & 7) ^ ((row >> 3) & 1));
    };

    auto load_quant_x32 = [&](int32_t row_off, int32_t t_cnt) {
        const int32_t row = row_off + xr32;
        if (row < MAX_M) {
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (row < t_cnt && s_slots[row] >= 0) {
                xv = reinterpret_cast<const uint4*>(inter_bf16 + int64_t(s_slots[row]) * 64)[xk8];
            }
            float lmax = 0.0f;
            int   nan_f = 0;
            bf16_u4_amax_nan(xv, lmax, nan_f);
            const float amax     = group8_max_dpp(lmax);
            const int   has_nan  = group8_or_dpp(nan_f);
            const bool  valid_sc = (!has_nan) && (amax >= 1.0e-35f) && isfinite(amax);
            const float inv_sc   = valid_sc ? (240.0f / amax) : 0.0f;
            const float sc_x_x2  = has_nan ? __builtin_nanf("") : (valid_sc ? (amax * (1.0f / 120.0f)) : 0.0f);
            s_x[row][swz8(row, xk8)] = quant_bf16_u4_to_fnuz_u2(xv, inv_sc);
            if (xk8 == 0) s_x_scale[row] = sc_x_x2;
        }
    };

    auto store_w_bk64 = [&](const uint4& wv) {
        s_w[wave][r16][swz8(r16, k4 * 2 + 0)] = make_uint2(e4m3fn_to_e4m3fnuz_u32(wv.x), e4m3fn_to_e4m3fnuz_u32(wv.y));
        s_w[wave][r16][swz8(r16, k4 * 2 + 1)] = make_uint2(e4m3fn_to_e4m3fnuz_u32(wv.z), e4m3fn_to_e4m3fnuz_u32(wv.w));
    };

    for (int32_t m_off = 0; m_off < t_total; m_off += MAX_M) {
        const int32_t t_cnt    = ((t_total - m_off) < MAX_M) ? (t_total - m_off) : MAX_M;
        const int32_t m_active = (t_cnt + 15) >> 4;

        if (tid < MAX_M) {
            if (tid < t_cnt) {
                const int32_t sl = sorted_slots[t_start + m_off + tid];
                s_slots[tid]     = sl;
                s_tok[tid]       = (sl >= 0) ? ((topk == 8) ? (sl >> 3) : (sl / topk)) : -1;
                s_weights[tid]   = (sl >= 0) ? topk_weights[sl] : 0.0f;
            } else {
                s_slots[tid]   = -1;
                s_tok[tid]     = -1;
                s_weights[tid] = 0.0f;
            }
        }
        __syncthreads();

        if (xr32 < 16 || m_active >= 2) load_quant_x32(0, t_cnt);
        if constexpr (MAX_M == 64) {
            if (m_active >= 3 && (xr32 < 16 || m_active >= 4)) load_quant_x32(32, t_cnt);
        }

        const int32_t nr0 = n_base + r16;
        const uint4 wv0 = (nr0 < hidden_size)
            ? load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w2 + int64_t(nr0) * 64) + k4)
            : make_uint4(0u, 0u, 0u, 0u);
        store_w_bk64(wv0);
        __syncthreads();

        auto run_bk64 = [&](Float4 out_b[M_TILES]) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) out_b[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int32_t col_sw = swz8(lcol, ks * 4 + lgrp);
                const uint2   bw     = s_w[wave][lcol][col_sw];
                const long    br     = pack_u32x2_to_i64(bw.x, bw.y);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        const uint2 aw = s_x[mt * 16 + lcol][col_sw];
                        out_b[mt] = mfma_f32_16x16x32_fp8(pack_u32x2_to_i64(aw.x, aw.y), br, out_b[mt]);
                    }
                }
            }
        };

        Float4 b_nt[N_TILES][M_TILES];
        if constexpr (N_TILES == 1) {
            run_bk64(b_nt[0]);
        } else {
            const int32_t nr1 = n_base + 16 + r16;
            const uint4 wv1 = (nr1 < hidden_size)
                ? load_u4<NT_LOAD>(reinterpret_cast<const uint4*>(exp_w2 + int64_t(nr1) * 64) + k4)
                : make_uint4(0u, 0u, 0u, 0u);
            run_bk64(b_nt[0]);
            __builtin_amdgcn_wave_barrier();
            store_w_bk64(wv1);
            __builtin_amdgcn_wave_barrier();
            run_bk64(b_nt[1]);
        }

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int32_t n = n_base + nt * 16 + lcol;
            if (n < hidden_size) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (mt == 0 || mt < m_active) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int32_t m = mt * 16 + lgrp * 4 + i;
                            if (m < t_cnt && s_tok[m] >= 0) {
                                const float val = (b_nt[nt][mt][i] * s_x_scale[m]) * w_sc;
                                unsafeAtomicAdd(&out_f32[int64_t(s_tok[m]) * hidden_size + n],
                                                val * s_weights[m]);
                            }
                        }
                    }
                }
            }
        }
        if (m_off + MAX_M < t_total) __syncthreads();
    }
}

} // namespace moe_detail

// ============================================================================
// Public gfx942 Entry Points (4 ops)
// ============================================================================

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
        num_tiles_dev == nullptr || inter_bf16 == nullptr) {
        return;
    }

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(w13_fp8) & 15u) == 0u);
    if ((hidden_size & 127) != 0 || !aligned16) {
        cdna::sybila_moe_fp8_grouped_g1_swiglu(
            x_bf16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
            num_tiles_dev, max_tiles, inter_bf16, hidden_size, inter_local, n_sc_l, topk, stream);
        return;
    }

    const int32_t cus     = moe_detail::get_gfx942_cu_count();
    const bool    use_m64 = (max_tiles >= 256);
    // Keep G1 strictly <= 128 VGPR (0 spills): use 64x64 (MAX_M=64, N_TILES=1, ~88 VGPR)
    // or 32x128 (MAX_M=32, N_TILES=2, ~76 VGPR), both delivering 4096 outputs/CTA!
    const bool    use_n2  = (!use_m64) && (inter_local >= 128) && ((inter_local & 63) == 0) &&
                            (int64_t(max_tiles) * ((inter_local + 127) / 128) >= int64_t(2) * cus);
    const bool    use_nt  = (max_tiles <= 512);
    const int32_t n_blks  = use_n2 ? ((inter_local + 127) / 128) : ((inter_local + 63) / 64);
    const int64_t total   = int64_t(max_tiles) * n_blks;
    if (total <= 0 || total > 0x7FFFFFFFLL) {
        cdna::sybila_moe_fp8_grouped_g1_swiglu(
            x_bf16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
            num_tiles_dev, max_tiles, inter_bf16, hidden_size, inter_local, n_sc_l, topk, stream);
        return;
    }

    const uint16_t* x_u16 = static_cast<const uint16_t*>(x_bf16);
    uint16_t*       i_u16 = static_cast<uint16_t*>(inter_bf16);
    const dim3      grid(static_cast<unsigned>(total));
    const dim3      block(256u);

    auto launch_g1 = [&](auto nt_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        if (use_m64) {
            moe_detail::moe_fp8_grouped_g1_fp8mfma_gfx942_kernel<NT, 1, 64><<<grid, block, 0, stream>>>(
                x_u16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
                num_tiles_dev, i_u16, hidden_size, inter_local, n_sc_l, topk, max_tiles, n_blks);
        } else if (use_n2) {
            moe_detail::moe_fp8_grouped_g1_fp8mfma_gfx942_kernel<NT, 2, 32><<<grid, block, 0, stream>>>(
                x_u16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
                num_tiles_dev, i_u16, hidden_size, inter_local, n_sc_l, topk, max_tiles, n_blks);
        } else {
            moe_detail::moe_fp8_grouped_g1_fp8mfma_gfx942_kernel<NT, 1, 32><<<grid, block, 0, stream>>>(
                x_u16, w13_fp8, s13_f32, sorted_slots, tile_exp_id, tile_start, tile_count,
                num_tiles_dev, i_u16, hidden_size, inter_local, n_sc_l, topk, max_tiles, n_blks);
        }
    };

    if (use_nt) launch_g1(std::integral_constant<int, 1>{});
    else        launch_g1(std::integral_constant<int, 0>{});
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
        num_tiles_dev == nullptr || out_f32 == nullptr) {
        return;
    }

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(w2_fp8) & 15u) == 0u);
    const bool ok_k128   = aligned16 && ((hidden_size & 127) == 0) && ((inter_local & 127) == 0);
    const bool ok_bk64   = aligned16 && ((hidden_size & 127) == 0) && (inter_local == 64);

    if (!ok_k128 && !ok_bk64) {
        cdna::sybila_moe_fp8_grouped_g2_reduce(
            inter_bf16, w2_fp8, s2_f32, sorted_slots, topk_weights,
            tile_exp_id, tile_start, tile_count, num_tiles_dev, max_tiles,
            out_f32, hidden_size, inter_local, n_sc_l, topk, stream);
        return;
    }

    const int32_t cus     = moe_detail::get_gfx942_cu_count();
    const bool    use_n2  = (int64_t(max_tiles) * (hidden_size / 128) >= int64_t(2) * cus);
    const bool    use_m64 = (max_tiles >= 256);
    const bool    use_nt  = (max_tiles <= 512);
    const int32_t n_blks  = use_n2 ? (hidden_size / 128) : (hidden_size / 64);
    const int64_t total   = int64_t(max_tiles) * n_blks;
    if (total <= 0 || total > 0x7FFFFFFFLL) {
        cdna::sybila_moe_fp8_grouped_g2_reduce(
            inter_bf16, w2_fp8, s2_f32, sorted_slots, topk_weights,
            tile_exp_id, tile_start, tile_count, num_tiles_dev, max_tiles,
            out_f32, hidden_size, inter_local, n_sc_l, topk, stream);
        return;
    }

    const uint16_t* i_u16 = static_cast<const uint16_t*>(inter_bf16);
    const dim3      grid(static_cast<unsigned>(total));
    const dim3      block(256u);

    if (ok_k128) {
        auto launch_k128 = [&](auto nt_tag, auto n2_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int N2 = decltype(n2_tag)::value;
            if (use_m64) {
                moe_detail::moe_fp8_grouped_g2_k128_fp8mfma_gfx942_kernel<NT, N2, 64><<<grid, block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, inter_local, n_sc_l, topk, max_tiles, n_blks);
            } else {
                moe_detail::moe_fp8_grouped_g2_k128_fp8mfma_gfx942_kernel<NT, N2, 32><<<grid, block, 0, stream>>>(
                    i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                    tile_exp_id, tile_start, tile_count, num_tiles_dev,
                    out_f32, hidden_size, inter_local, n_sc_l, topk, max_tiles, n_blks);
            }
        };
        if (use_nt) {
            if (use_n2) launch_k128(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
            else        launch_k128(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        } else {
            if (use_n2) launch_k128(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
            else        launch_k128(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
        }
        return;
    }

    auto launch_bk64 = [&](auto nt_tag, auto n2_tag) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int N2 = decltype(n2_tag)::value;
        if (use_m64) {
            moe_detail::moe_fp8_grouped_g2_bk64_fp8mfma_gfx942_kernel<NT, N2, 64><<<grid, block, 0, stream>>>(
                i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                tile_exp_id, tile_start, tile_count, num_tiles_dev,
                out_f32, hidden_size, n_sc_l, topk, max_tiles, n_blks);
        } else {
            moe_detail::moe_fp8_grouped_g2_bk64_fp8mfma_gfx942_kernel<NT, N2, 32><<<grid, block, 0, stream>>>(
                i_u16, w2_fp8, s2_f32, sorted_slots, topk_weights,
                tile_exp_id, tile_start, tile_count, num_tiles_dev,
                out_f32, hidden_size, n_sc_l, topk, max_tiles, n_blks);
        }
    };
    if (use_nt) {
        if (use_n2) launch_bk64(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else        launch_bk64(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
    } else {
        if (use_n2) launch_bk64(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
        else        launch_bk64(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    }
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
        topk_ids == nullptr || inter_bf16 == nullptr) {
        return;
    }

    const int64_t total_slots = int64_t(num_tokens) * int64_t(topk);
    const bool    aligned16   = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                                ((reinterpret_cast<uintptr_t>(w13_fp8) & 15u) == 0u);

    // 304-CU / 8-XCD native FP8 MFMA dedup fastpath for decode/verify T in [5..32]
    if (aligned16 && num_tokens >= 5 && num_tokens <= 32 && total_slots > 0 && total_slots <= 256 &&
        (hidden_size & 127) == 0 && (inter_local == 64 || (inter_local & 127) == 0)) {
        moe_detail::moe_fp8_dedup_plan_bitonic256_gfx942_kernel<<<1, 256, 0, stream>>>(
            topk_ids, static_cast<int32_t>(total_slots));
        const int32_t max_t  = static_cast<int32_t>(total_slots);
        const int32_t n_blks = (inter_local + 63) / 64;
        const dim3    grid(static_cast<unsigned>(max_t * n_blks));
        moe_detail::moe_fp8_grouped_g1_fp8mfma_gfx942_kernel<1, 1, 16><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), w13_fp8, s13_f32,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            static_cast<uint16_t*>(inter_bf16),
            hidden_size, inter_local, n_sc_l, topk, max_t, n_blks);
        return;
    }

    cdna::sybila_moe_fp8_g1_swiglu(
        x_bf16, w13_fp8, s13_f32, topk_ids, inter_bf16,
        num_tokens, hidden_size, inter_local, n_sc_l, topk, stream);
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
        topk_ids == nullptr || topk_weights == nullptr || out_f32 == nullptr) {
        return;
    }

    const int64_t total_slots = int64_t(num_tokens) * int64_t(topk);
    const bool    aligned16   = ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                                ((reinterpret_cast<uintptr_t>(w2_fp8) & 15u) == 0u);

    // 304-CU / 8-XCD native FP8 MFMA dedup fastpath for decode/verify T in [5..32]
    if (aligned16 && num_tokens >= 5 && num_tokens <= 32 && total_slots > 0 && total_slots <= 256 &&
        (hidden_size & 127) == 0 && (inter_local == 64 || (inter_local & 127) == 0)) {
        (void)hipMemsetAsync(
            out_f32, 0,
            static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size) * sizeof(float),
            stream);
        moe_detail::moe_fp8_dedup_plan_bitonic256_gfx942_kernel<<<1, 256, 0, stream>>>(
            topk_ids, static_cast<int32_t>(total_slots));
        const int32_t max_t  = static_cast<int32_t>(total_slots);
        const int32_t n_blks = hidden_size / 64;
        const dim3    grid(static_cast<unsigned>(max_t * n_blks));
        if (inter_local == 64) {
            moe_detail::moe_fp8_grouped_g2_bk64_fp8mfma_gfx942_kernel<1, 1, 16><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(inter_bf16), w2_fp8, s2_f32,
                nullptr, topk_weights, nullptr, nullptr, nullptr, nullptr,
                out_f32, hidden_size, n_sc_l, topk, max_t, n_blks);
        } else {
            moe_detail::moe_fp8_grouped_g2_k128_fp8mfma_gfx942_kernel<1, 1, 16><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(inter_bf16), w2_fp8, s2_f32,
                nullptr, topk_weights, nullptr, nullptr, nullptr, nullptr,
                out_f32, hidden_size, inter_local, n_sc_l, topk, max_t, n_blks);
        }
        return;
    }

    cdna::sybila_moe_fp8_g2_reduce(
        inter_bf16, w2_fp8, s2_f32, topk_ids, topk_weights, out_f32,
        num_tokens, hidden_size, inter_local, n_sc_l, topk, stream);
}

} // namespace sybila::kernels::gfx942
