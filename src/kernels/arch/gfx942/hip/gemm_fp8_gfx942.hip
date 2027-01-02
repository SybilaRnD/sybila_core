// ============================================================================
// sybila_core: Tier-2 MI300X / MI325X (CDNA3 / gfx942) Native Hardware FP8
// MFMA (v_mfma_f32_16x16x32_fp8_fp8) + 8-XCD L2-Swizzled MXFP8 GEMM & LM-Head
//
// Exports (sybila::kernels::gfx942):
//   - sybila_gemm_mxfp8_small_m                  (M>=16 native FP8 MFMA + 8-XCD swizzle)
//   - sybila_gemm_mxfp8_packed_medm              (M>=16 direct NT1/NT2 FP8 MFMA + 8-XCD)
//   - sybila_lm_head_mxfp8_greedy_argmax_f32     (304-CU / 8-XCD persistent + FP8 MFMA)
//   - sybila_lm_head_mxfp8_logits_f32            (8-XCD FP8 MFMA streaming logits)
//
// CDNA3 (gfx942) Hardware FP8 Quirk & Exact 256/256 Bit-Level Conversion:
//   - Hardware v_mfma_f32_16x16x32_fp8_fp8 operates on E4M3FNUZ
//     (bias=8, max=240.0, 0x80=NaN, NO -0.0).
//   - sybila_core MXFP8 weights store OCP E4M3FN
//     (bias=7, max=448.0, 0x80=-0.0, 0x7F/0xFF=NaN).
//   - Every finite OCP E4M3FN byte b != 0x80 (BOTH normals and subnormals!)
//     has the EXACT SAME bit pattern in E4M3FNUZ with value 0.5x!
//   - Branchless 4-byte SWAR conversion e4m3fn_to_e4m3fnuz_u32 maps:
//       0x80 (-0.0)      -> 0x00 (+0.0, never E4M3FNUZ NaN!)
//       0x7F/0xFF (NaN)  -> 0x80 (E4M3FNUZ NaN)
//       all other 253    -> unchanged bit pattern (exact 0.5x value)
//   - Activations A are quantized online per-32-block directly into E4M3FNUZ
//     via 1-cycle hardware v_cvt_pk_fp8_f32 with scale_a_x2 = amax / 120.0f
//     (= 2.0f * amax / 240.0f), absorbing the 2.0f bias shift into scale_a
//     BEFORE multiplying by exact UE8M0 weight scale (0 overflow even at s=254!).
//
// Strict Numerical & Compiler Hygiene:
//   - NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero, FTZ=0 safe.
//   - Exact IEEE-754 RNE BF16 rounding, 0 warnings, <=128 VGPR, 0 spills.
//   - NEVER __builtin_bit_cast(uint32_t, ext_vec[1]) (Clang 23/24 safe).
// License: GNU AGPL-3.0-only (src/kernels/**)
// ============================================================================

#include "kernels/api/kernel_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sybila::kernels::gfx942 {
namespace gemm_detail {

using Fp16x2 = _Float16 __attribute__((ext_vector_type(2)));
using Float4 = float    __attribute__((ext_vector_type(4)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));

static constexpr int32_t kNumXcds = 8;

static inline int32_t get_gfx942_cu_count() noexcept {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 304;
    static std::atomic<int32_t> s_cu[64]{};
    int32_t c = s_cu[dev].load(std::memory_order_relaxed);
    if (c <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            c = static_cast<int32_t>(attr);
        } else {
            c = 304;
        }
        s_cu[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}

// ----------------------------------------------------------------------------
// 8-XCD Bijective L2-Swizzled CTA Scheduler for MI300X / MI325X (8 XCDs)
// Hardware CP assigns linear bid round-robin across 8 XCDs (bid % 8).
// This exact bijection remaps consecutive logical tiles onto the SAME XCD so
// tiles sharing weights/activations hit the local 4 MiB per-XCD L2 cache!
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
//   0x80 (-0.0)     -> 0x00 (+0.0, prevents E4M3FNUZ NaN!)
//   0x7F/0xFF (NaN) -> 0x80 (E4M3FNUZ NaN)
//   all other 253   -> bit-identical pattern (exact 0.5x value, normals+subnormals)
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

// Hardware CDNA3 16x16x32 FP8 MFMA wrapper (guarded for non-gfx942 host/cross passes)
__device__ __forceinline__ Float4 mfma_f32_16x16x32_fp8(long a, long b, Float4 c) {
#if defined(__gfx942__)
    return __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c, 0, 0, 0);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

// Hardware CDNA3 1-cycle RNE FP32x4 -> E4M3FNUZx4 (clamped to [-240, 240], 0 -0.0)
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

// ----------------------------------------------------------------------------
// Scalar / Vector / Memory / DPP Helpers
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

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

// Exact branchless OCP UE8M0 decode (FTZ=0 safe):
//   s == 0 -> 2^-127 (0x00400000), s == 255 -> qNaN (0x7FC00000), else s<<23
__device__ __forceinline__ float ue8m0_to_f32_exact(uint8_t s) {
    const uint32_t bits = (s == 0u) ? 0x00400000u
                                    : ((s == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(s) << 23));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ Fp16x2 f32x2_to_fp16x2_sat(float a, float b) {
    const float ca = __builtin_amdgcn_fmed3f(a, -65504.0f, 65504.0f);
    const float cb = __builtin_amdgcn_fmed3f(b, -65504.0f, 65504.0f);
    const auto  pk = __builtin_amdgcn_cvt_pkrtz(ca, cb);
    return __builtin_bit_cast(Fp16x2, pk);
}

__device__ __forceinline__ Fp16x2 bf16_pair_lo_fp16x2_sat(uint32_t a, uint32_t b) {
    return f32x2_to_fp16x2_sat(bf16_lo_f32(a), bf16_lo_f32(b));
}

__device__ __forceinline__ Fp16x2 bf16_pair_hi_fp16x2_sat(uint32_t a, uint32_t b) {
    return f32x2_to_fp16x2_sat(bf16_hi_f32(a), bf16_hi_f32(b));
}

__device__ __forceinline__ void unpack4_fp8_exact_evenodd(uint32_t W, Fp16x2& p02, Fp16x2& p13) {
    const uint32_t u02 = ((W & 0x007F007Fu) << 7) | ((W & 0x00800080u) << 8);
    const uint32_t u13 = ((W & 0x7F007F00u) >> 1) | (W & 0x80008000u);
    const Fp16x2   r02 = __builtin_bit_cast(Fp16x2, u02);
    const Fp16x2   r13 = __builtin_bit_cast(Fp16x2, u13);
    const Fp16x2   c256 = {(_Float16)256.0f, (_Float16)256.0f};
    p02 = r02 * c256;
    p13 = r13 * c256;
}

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

template <int NT_LOAD>
__device__ __forceinline__ uint8_t load_u8_opt(const uint8_t* ptr) {
    if constexpr (NT_LOAD) return __builtin_nontemporal_load(ptr);
    return *ptr;
}

template <int NT_LOAD>
__device__ __forceinline__ uint32_t load_sc4_opt(const uint8_t* sp) {
    if ((reinterpret_cast<uintptr_t>(sp) & 3u) == 0u) {
        if constexpr (NT_LOAD) return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(sp));
        return *reinterpret_cast<const uint32_t*>(sp);
    }
    return uint32_t(load_u8_opt<NT_LOAD>(sp + 0))
         | (uint32_t(load_u8_opt<NT_LOAD>(sp + 1)) << 8)
         | (uint32_t(load_u8_opt<NT_LOAD>(sp + 2)) << 16)
         | (uint32_t(load_u8_opt<NT_LOAD>(sp + 3)) << 24);
}

__device__ __forceinline__ void store_u4_fnuz_as_u2_lds(uint32_t* dst, uint4 v) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[0] = make_uint2(e4m3fn_to_e4m3fnuz_u32(v.x), e4m3fn_to_e4m3fnuz_u32(v.y));
    p[1] = make_uint2(e4m3fn_to_e4m3fnuz_u32(v.z), e4m3fn_to_e4m3fnuz_u32(v.w));
}

template <int CTRL>
__device__ __forceinline__ float dpp_mov_f32(float v) {
    const int iv = __builtin_bit_cast(int, v);
    const int ov = __builtin_amdgcn_mov_dpp(iv, CTRL, 0xF, 0xF, true);
    return __builtin_bit_cast(float, ov);
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    v += dpp_mov_f32<0x0B1>(v);
    v += dpp_mov_f32<0x04E>(v);
    v += dpp_mov_f32<0x141>(v);
    v += dpp_mov_f32<0x140>(v);
    return v;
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

__device__ __forceinline__ float clamped_relu2_dense_f32(float x, float clamp_scale, float inv_scale) {
    if (isnan(x)) return x;
    if (x <= 0.0f) return 0.0f;
    const float x_bf16 = bf16_to_f32(f32_to_bf16_rne(x));
    const float c      = clamp_scale * tanhf(x_bf16 * inv_scale);
    const float c_bf16 = bf16_to_f32(f32_to_bf16_rne(c));
    const float r      = (c_bf16 > 0.0f) ? c_bf16 : (isnan(c_bf16) ? c_bf16 : 0.0f);
    return r * r;
}

__device__ __forceinline__ uint16_t clamped_relu2_dense_f32_to_bf16(float x, float clamp_scale, float inv_scale) {
    if (isnan(x)) return 0x7FC0u;
    if (x <= 0.0f) return 0u;
    return f32_to_bf16_rne(clamped_relu2_dense_f32(x, clamp_scale, inv_scale));
}

// Compute max(|bf16|) and NaN flag over 8 BF16 elements packed in uint4 (zero float[8] array!)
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

// Quantize 8 BF16 elements in uint4 -> 8 E4M3FNUZ bytes in uint2 (4x hardware v_cvt_pk_fp8_f32!)
__device__ __forceinline__ uint2 quant_bf16_u4_to_fnuz_u2(uint4 v, float inv_scale) {
    const uint32_t lo = f32x4_to_e4m3fnuz_u32(
        bf16_lo_f32(v.x) * inv_scale, bf16_hi_f32(v.x) * inv_scale,
        bf16_lo_f32(v.y) * inv_scale, bf16_hi_f32(v.y) * inv_scale);
    const uint32_t hi = f32x4_to_e4m3fnuz_u32(
        bf16_lo_f32(v.z) * inv_scale, bf16_hi_f32(v.z) * inv_scale,
        bf16_lo_f32(v.w) * inv_scale, bf16_hi_f32(v.w) * inv_scale);
    return make_uint2(lo, hi);
}

// ============================================================================
// 1. Native CDNA3 Hardware FP8 MFMA (16x16x32) MXFP8 GEMM (M >= 16, K%128==0)
//    - 8-XCD bijective L2 swizzle + GROUP_M=8 2D tile swizzle
//    - Online per-32-block BF16 -> E4M3FNUZ quantization via quad-DPP + v_cvt_pk_fp8_f32
//    - Double-buffered bank-conflict-free LDS (13.4 KiB M16 / 18.25 KiB M32)
//    - 1 __syncthreads() per K=128 step, 1 MFMA per 32 K-elements (2x vs gfx90a!)
//    - Exact UE8M0 scale applied AFTER scale_a_x2 (0 overflow at s=254!)
// ============================================================================
template <int TILE_M, int N_TILES, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(256, (TILE_M == 16) ? 3 : 2)
void gemm_mxfp8_fp8mfma_gfx942_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K,
    int32_t m_tiles, int32_t n_tiles,
    float clamp_scale, float inv_scale
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M in {16, 32}");
    static_assert(N_TILES == 1 || N_TILES == 2, "N_TILES in {1, 2}");

    const int32_t total_ctas = m_tiles * n_tiles;
    const int32_t raw_bid    = static_cast<int32_t>(blockIdx.x);
    if (raw_bid >= total_ctas) return;

    // 8-XCD swizzle -> 2D GROUP_M=8 L2 swizzle (exact bijection on [0, m_tiles*n_tiles))
    const int32_t swiz_id      = xcd_swizzle(raw_bid, total_ctas, kNumXcds);
    constexpr int32_t kGroupM  = 8;
    const int32_t ctas_per_grp = kGroupM * n_tiles;
    const int32_t grp_id       = swiz_id / ctas_per_grp;
    const int32_t first_m      = grp_id * kGroupM;
    const int32_t grp_m        = (m_tiles - first_m < kGroupM) ? (m_tiles - first_m) : kGroupM;
    const int32_t rem          = swiz_id - grp_id * ctas_per_grp;
    const int32_t tm           = first_m + (rem % grp_m);
    const int32_t tn           = rem / grp_m;

    const int32_t m_base = tm * TILE_M;
    const int32_t n_cta  = tn * (64 * N_TILES);
    const int32_t tid    = static_cast<int32_t>(threadIdx.x);
    const int32_t wave   = tid >> 6; // 0..3
    const int32_t lane   = tid & 63;
    const int32_t lcol   = lane & 15;
    const int32_t lgrp   = lane >> 4;
    const int32_t wr8    = lane >> 3; // 0..7
    const int32_t wc8    = lane & 7;  // 0..7
    const int32_t n_wave = n_cta + wave * (16 * N_TILES);
    const int32_t n_k128 = K >> 7;
    const int32_t n_blk  = K >> 5;

    // Bank-conflict-free LDS:
    //   s_a:       34 dwords/row (= 2 mod 32 banks -> 0 R/W bank conflicts!)
    //   s_a_scale: 5 floats/row  (= 5 mod 32 banks -> 0 bank conflicts across 4 lgrps!)
    //   s_w:       34 dwords/row (wave-private, pre-sanitized E4M3FNUZ -> 0 conflicts!)
    alignas(16) __shared__ uint32_t s_a[2][TILE_M][34];
    alignas(16) __shared__ float    s_a_scale[2][TILE_M][5];
    alignas(16) __shared__ uint32_t s_w[4][16][34];

    // Cooperative online BF16 -> E4M3FNUZ per-32-block quantization into s_a[buf]
    auto load_quant_a = [&](int buf, int32_t k0) {
        if constexpr (TILE_M == 32) {
            // 256 threads = 128 blocks x 2 threads/block (each thread = 16 BF16 = 2 uint4)
            const int32_t blk_id = tid >> 1;      // 0..127
            const int32_t a_row  = blk_id >> 2;   // 0..31
            const int32_t a_sb   = blk_id & 3;    // 0..3
            const int32_t a_half = tid & 1;       // 0..1
            const int32_t mr     = m_base + a_row;
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
            if (mr < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(
                    A_bf16 + int64_t(mr) * K + k0 + a_sb * 32 + a_half * 16);
                x0 = xp[0];
                x1 = xp[1];
            }
            float lmax = 0.0f;
            int   nan_f = 0;
            bf16_u4_amax_nan(x0, lmax, nan_f);
            bf16_u4_amax_nan(x1, lmax, nan_f);
            // 1-cycle DPP quad-swap across (a_half=0, a_half=1) -> exact 32-elem amax!
            const float amax = fmaxf(lmax, dpp_mov_f32<0x0B1>(lmax));
            const int   has_nan = nan_f | __builtin_amdgcn_mov_dpp(nan_f, 0x0B1, 0xF, 0xF, true);

            const bool  valid_sc  = (!has_nan) && (amax >= 1.0e-35f) && isfinite(amax);
            const float inv_sc    = valid_sc ? (240.0f / amax) : 0.0f;
            const float sc_a_x2   = has_nan ? __builtin_nanf("") : (valid_sc ? (amax * (1.0f / 120.0f)) : 0.0f);

            uint2* dst = reinterpret_cast<uint2*>(&s_a[buf][a_row][a_sb * 8 + a_half * 4]);
            dst[0] = quant_bf16_u4_to_fnuz_u2(x0, inv_sc);
            dst[1] = quant_bf16_u4_to_fnuz_u2(x1, inv_sc);
            if (a_half == 0) {
                s_a_scale[buf][a_row][a_sb] = sc_a_x2;
            }
        } else {
            // TILE_M == 16: 256 threads = 64 blocks x 4 threads/block (each thread = 8 BF16 = 1 uint4)
            const int32_t blk_id = tid >> 2;      // 0..63
            const int32_t a_row  = blk_id >> 2;   // 0..15
            const int32_t a_sb   = blk_id & 3;    // 0..3
            const int32_t a_q    = tid & 3;       // 0..3
            const int32_t mr     = m_base + a_row;
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
            if (mr < M) {
                x0 = *reinterpret_cast<const uint4*>(
                    A_bf16 + int64_t(mr) * K + k0 + a_sb * 32 + a_q * 8);
            }
            float lmax = 0.0f;
            int   nan_f = 0;
            bf16_u4_amax_nan(x0, lmax, nan_f);
            float amax = fmaxf(lmax, dpp_mov_f32<0x0B1>(lmax));
            amax       = fmaxf(amax, dpp_mov_f32<0x04E>(amax));
            int has_nan = nan_f | __builtin_amdgcn_mov_dpp(nan_f, 0x0B1, 0xF, 0xF, true);
            has_nan    |= __builtin_amdgcn_mov_dpp(has_nan, 0x04E, 0xF, 0xF, true);

            const bool  valid_sc  = (!has_nan) && (amax >= 1.0e-35f) && isfinite(amax);
            const float inv_sc    = valid_sc ? (240.0f / amax) : 0.0f;
            const float sc_a_x2   = has_nan ? __builtin_nanf("") : (valid_sc ? (amax * (1.0f / 120.0f)) : 0.0f);

            *reinterpret_cast<uint2*>(&s_a[buf][a_row][a_sb * 8 + a_q * 2]) =
                quant_bf16_u4_to_fnuz_u2(x0, inv_sc);
            if (a_q == 0) {
                s_a_scale[buf][a_row][a_sb] = sc_a_x2;
            }
        }
    };

    auto load_w_tile = [&](int32_t n_sub, int32_t st, uint4& w0, uint4& w1, uint32_t& sc4) {
        const int32_t k0    = st << 7;
        const int32_t ng0   = n_wave + n_sub * 16 + wr8;
        const int32_t ng1   = ng0 + 8;
        const int32_t n_out = n_wave + n_sub * 16 + lcol;
        w0  = (ng0 < N) ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(ng0) * K + k0 + wc8 * 16))
                        : make_uint4(0u, 0u, 0u, 0u);
        w1  = (ng1 < N) ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(ng1) * K + k0 + wc8 * 16))
                        : make_uint4(0u, 0u, 0u, 0u);
        sc4 = (n_out < N) ? load_sc4_opt<NT_LOAD>(W_scale + int64_t(n_out) * n_blk + (st << 2)) : 0u;
    };

    auto run_nt_mfma = [&](int cur, uint32_t sc4, Float4& acc0, Float4& acc1) {
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint2 wu = *reinterpret_cast<const uint2*>(&s_w[wave][lcol][sb * 8 + lgrp * 2]);
            const long  br = pack_u32x2_to_i64(wu.x, wu.y);
            const float sw = ue8m0_to_f32_exact(static_cast<uint8_t>((sc4 >> (sb * 8)) & 0xFFu));

            const uint2 a0u = *reinterpret_cast<const uint2*>(&s_a[cur][lcol][sb * 8 + lgrp * 2]);
            const Float4 b0 = mfma_f32_16x16x32_fp8(
                pack_u32x2_to_i64(a0u.x, a0u.y), br, Float4{0.0f, 0.0f, 0.0f, 0.0f});
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sa0 = s_a_scale[cur][lgrp * 4 + i][sb];
                acc0[i] = fmaf(b0[i] * sa0, sw, acc0[i]);
            }

            if constexpr (TILE_M == 32) {
                const uint2 a1u = *reinterpret_cast<const uint2*>(&s_a[cur][16 + lcol][sb * 8 + lgrp * 2]);
                const Float4 b1 = mfma_f32_16x16x32_fp8(
                    pack_u32x2_to_i64(a1u.x, a1u.y), br, Float4{0.0f, 0.0f, 0.0f, 0.0f});
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float sa1 = s_a_scale[cur][16 + lgrp * 4 + i][sb];
                    acc1[i] = fmaf(b1[i] * sa1, sw, acc1[i]);
                }
            }
        }
    };

    Float4 acc0[N_TILES];
    Float4 acc1[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc0[nt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[nt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    if (n_k128 > 0) {
        load_quant_a(0, 0);
        uint4 w0_c, w1_c;
        uint32_t sc4_c;
        load_w_tile(0, 0, w0_c, w1_c, sc4_c);
        store_u4_fnuz_as_u2_lds(&s_w[wave][wr8][wc8 * 4],     w0_c);
        store_u4_fnuz_as_u2_lds(&s_w[wave][wr8 + 8][wc8 * 4], w1_c);
        __syncthreads();

        int cur = 0;
        #pragma unroll 1
        for (int32_t st = 0; st < n_k128; ++st) {
            const int nxt = cur ^ 1;
            uint4 w0_n = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_n = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sc4_n = 0u;

            if constexpr (N_TILES == 1) {
                if (st + 1 < n_k128) {
                    load_w_tile(0, st + 1, w0_n, w1_n, sc4_n);
                    load_quant_a(nxt, (st + 1) << 7);
                }
                run_nt_mfma(cur, sc4_c, acc0[0], acc1[0]);
            } else {
                uint4 w0_t1, w1_t1;
                uint32_t sc4_t1;
                load_w_tile(1, st, w0_t1, w1_t1, sc4_t1);
                run_nt_mfma(cur, sc4_c, acc0[0], acc1[0]);

                __builtin_amdgcn_wave_barrier();
                store_u4_fnuz_as_u2_lds(&s_w[wave][wr8][wc8 * 4],     w0_t1);
                store_u4_fnuz_as_u2_lds(&s_w[wave][wr8 + 8][wc8 * 4], w1_t1);
                __builtin_amdgcn_wave_barrier();

                if (st + 1 < n_k128) {
                    load_w_tile(0, st + 1, w0_n, w1_n, sc4_n);
                    load_quant_a(nxt, (st + 1) << 7);
                }
                run_nt_mfma(cur, sc4_t1, acc0[1], acc1[1]);
            }

            if (st + 1 < n_k128) {
                __builtin_amdgcn_wave_barrier();
                store_u4_fnuz_as_u2_lds(&s_w[wave][wr8][wc8 * 4],     w0_n);
                store_u4_fnuz_as_u2_lds(&s_w[wave][wr8 + 8][wc8 * 4], w1_n);
                sc4_c = sc4_n;
                __syncthreads();
            }
            cur = nxt;
        }
    }

    auto store_one = [&](int32_t row, int32_t col, float val) {
        if (row >= M || col >= N) return;
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(C_out)[int64_t(row) * N + col] =
                FUSE_RELU2 ? clamped_relu2_dense_f32(val, clamp_scale, inv_scale) : val;
        } else {
            reinterpret_cast<uint16_t*>(C_out)[int64_t(row) * N + col] =
                FUSE_RELU2 ? clamped_relu2_dense_f32_to_bf16(val, clamp_scale, inv_scale)
                           : f32_to_bf16_rne(val);
        }
    };

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int32_t col = n_wave + nt * 16 + lcol;
        if (col < N) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                store_one(m_base + lgrp * 4 + i, col, acc0[nt][i]);
            }
            if constexpr (TILE_M == 32) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    store_one(m_base + 16 + lgrp * 4 + i, col, acc1[nt][i]);
                }
            }
        }
    }
}

// ============================================================================
// 2. Native CDNA3 Hardware FP8 MFMA (16x16x32) Packed Med-M GEMM (NT=1 / NT=2)
//    - Direct zero-LDS W_packed consumption (exact {lgrp*4..+3, 16+lgrp*4..+3}
//      K-permutation match between A and W_packed -> 1 MFMA per 32 K-elements!)
//    - 4-wave Split-K, double-buffered quantized A in LDS (16 KiB union),
//      8-XCD L2 swizzle + deterministic 4-wave LDS reduction (0 atomics!)
// ============================================================================
template <int LAYOUT_NT, int OUT_F32, int NT_W>
__global__ __launch_bounds__(256, 3)
void gemm_mxfp8_packed_medm_fp8mfma_gfx942_kernel(
    const uint16_t* __restrict__ X,
    const void*     __restrict__ W_packed,
    const void*     __restrict__ S_packed,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K,
    int32_t m_tiles, int32_t n_groups
) {
    static_assert(LAYOUT_NT == 1 || LAYOUT_NT == 2, "LAYOUT_NT in {1, 2}");

    const int32_t total_ctas = m_tiles * n_groups;
    const int32_t raw_bid    = static_cast<int32_t>(blockIdx.x);
    if (raw_bid >= total_ctas) return;

    const int32_t swiz_id      = xcd_swizzle(raw_bid, total_ctas, kNumXcds);
    constexpr int32_t kGroupM  = 8;
    const int32_t ctas_per_grp = kGroupM * n_groups;
    const int32_t grp_id       = swiz_id / ctas_per_grp;
    const int32_t first_m      = grp_id * kGroupM;
    const int32_t grp_m        = (m_tiles - first_m < kGroupM) ? (m_tiles - first_m) : kGroupM;
    const int32_t rem          = swiz_id - grp_id * ctas_per_grp;
    const int32_t tm           = first_m + (rem % grp_m);
    const int32_t n_grp        = rem / grp_m;

    const int32_t m_cta  = tm * 32;
    const int32_t n_w    = n_grp * (16 * LAYOUT_NT);
    const int32_t kb_tot = K >> 5;
    if (n_w >= N || m_cta >= M) return;

    // 16 KiB max union (9984 B for double-buffered A+scale vs 8192/16384 B for epilogue reduce)
    alignas(16) __shared__ union {
        struct {
            uint32_t a[2][32][34];
            float    sc[2][32][5];
        } q;
        float red[4][32][16 * LAYOUT_NT];
    } smem;

    const int32_t tid   = static_cast<int32_t>(threadIdx.x);
    const int32_t wave  = tid >> 6; // 0..3 (K-split wave!)
    const int32_t lane  = tid & 63;
    const int32_t lcol  = lane & 15;
    const int32_t lgrp  = lane >> 4;
    const bool    has_m1 = (m_cta + 16 < M);

    using WType = std::conditional_t<LAYOUT_NT == 1, uint2, uint4>;
    using SType = std::conditional_t<LAYOUT_NT == 1, uint8_t, uint16_t>;
    const WType* w_base_ptr = reinterpret_cast<const WType*>(W_packed) + int64_t(n_grp) * kb_tot * 64 + lane;
    const SType* s_base_ptr = reinterpret_cast<const SType*>(S_packed) + int64_t(n_grp) * kb_tot * 16 + lcol;

    // Cooperative load + online per-32-block BF16 -> E4M3FNUZ quantization into smem.q[buf]
    auto load_quant_x_step = [&](int buf, int32_t kb4) {
        const int32_t blk_id = tid >> 1;      // 0..127
        const int32_t a_row  = blk_id >> 2;   // 0..31
        const int32_t a_sb   = blk_id & 3;    // 0..3
        const int32_t a_half = tid & 1;       // 0..1
        const int32_t mr     = m_cta + a_row;
        const int32_t kb     = kb4 + a_sb;
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
        if (mr < M && kb < kb_tot) {
            const uint4* xp = reinterpret_cast<const uint4*>(
                X + int64_t(mr) * K + (kb << 5) + a_half * 16);
            x0 = xp[0];
            x1 = xp[1];
        }
        float lmax = 0.0f;
        int   nan_f = 0;
        bf16_u4_amax_nan(x0, lmax, nan_f);
        bf16_u4_amax_nan(x1, lmax, nan_f);
        const float amax    = fmaxf(lmax, dpp_mov_f32<0x0B1>(lmax));
        const int   has_nan = nan_f | __builtin_amdgcn_mov_dpp(nan_f, 0x0B1, 0xF, 0xF, true);

        const bool  valid_sc = (!has_nan) && (amax >= 1.0e-35f) && isfinite(amax);
        const float inv_sc   = valid_sc ? (240.0f / amax) : 0.0f;
        const float sc_a_x2  = has_nan ? __builtin_nanf("") : (valid_sc ? (amax * (1.0f / 120.0f)) : 0.0f);

        uint2* dst = reinterpret_cast<uint2*>(&smem.q.a[buf][a_row][a_sb * 8 + a_half * 4]);
        dst[0] = quant_bf16_u4_to_fnuz_u2(x0, inv_sc);
        dst[1] = quant_bf16_u4_to_fnuz_u2(x1, inv_sc);
        if (a_half == 0) {
            smem.q.sc[buf][a_row][a_sb] = sc_a_x2;
        }
    };

    auto load_ws_step = [&](int32_t kb, WType& wv, SType& sv) {
        if (kb < kb_tot) {
            if constexpr (LAYOUT_NT == 1) {
                wv = load_u2_opt<NT_W>(w_base_ptr + int64_t(kb) * 64);
            } else {
                wv = load_u4_opt<NT_W>(w_base_ptr + int64_t(kb) * 64);
            }
            sv = s_base_ptr[int64_t(kb) * 16];
        }
    };

    Float4 acc00 = {0.0f, 0.0f, 0.0f, 0.0f};
    Float4 acc10 = {0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] Float4 acc01 = {0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] Float4 acc11 = {0.0f, 0.0f, 0.0f, 0.0f};

    WType w_cur{};
    SType s_cur{};
    load_quant_x_step(0, 0);
    load_ws_step(wave, w_cur, s_cur);
    __syncthreads();

    #pragma unroll 1
    for (int32_t kb4 = 0; kb4 < kb_tot; kb4 += 4) {
        const int  buf      = (kb4 >> 2) & 1;
        const int  nbuf     = buf ^ 1;
        const bool has_next = (kb4 + 4 < kb_tot);

        WType w_nxt{};
        SType s_nxt{};
        if (has_next) {
            load_ws_step(kb4 + 4 + wave, w_nxt, s_nxt);
            load_quant_x_step(nbuf, kb4 + 4);
        }

        if (kb4 + wave < kb_tot) {
            // Exact K-permutation match with prepack_mxfp8_nt1/nt2:
            //   lo32 = k[lgrp*4 .. +3]     -> smem.q.a[buf][row][wave*8 + lgrp]
            //   hi32 = k[16 + lgrp*4 .. +3] -> smem.q.a[buf][row][wave*8 + 4 + lgrp]
            const int32_t c_lo = wave * 8 + lgrp;
            const int32_t c_hi = c_lo + 4;
            const long a0_reg  = pack_u32x2_to_i64(smem.q.a[buf][lcol][c_lo], smem.q.a[buf][lcol][c_hi]);
            const long a1_reg  = has_m1
                ? pack_u32x2_to_i64(smem.q.a[buf][16 + lcol][c_lo], smem.q.a[buf][16 + lcol][c_hi])
                : 0L;

            if constexpr (LAYOUT_NT == 1) {
                const float sw = ue8m0_to_f32_exact(s_cur);
                const long  b0 = pack_u32x2_to_i64(e4m3fn_to_e4m3fnuz_u32(w_cur.x),
                                                   e4m3fn_to_e4m3fnuz_u32(w_cur.y));
                const Float4 t0 = mfma_f32_16x16x32_fp8(a0_reg, b0, Float4{0.0f, 0.0f, 0.0f, 0.0f});
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc00[i] = fmaf(t0[i] * smem.q.sc[buf][lgrp * 4 + i][wave], sw, acc00[i]);
                }
                if (has_m1) {
                    const Float4 t1 = mfma_f32_16x16x32_fp8(a1_reg, b0, Float4{0.0f, 0.0f, 0.0f, 0.0f});
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc10[i] = fmaf(t1[i] * smem.q.sc[buf][16 + lgrp * 4 + i][wave], sw, acc10[i]);
                    }
                }
            } else {
                const float sw0 = ue8m0_to_f32_exact(static_cast<uint8_t>(s_cur & 0xFFu));
                const float sw1 = ue8m0_to_f32_exact(static_cast<uint8_t>(s_cur >> 8));
                const long  b0  = pack_u32x2_to_i64(e4m3fn_to_e4m3fnuz_u32(w_cur.x),
                                                    e4m3fn_to_e4m3fnuz_u32(w_cur.y));
                const long  b1  = pack_u32x2_to_i64(e4m3fn_to_e4m3fnuz_u32(w_cur.z),
                                                    e4m3fn_to_e4m3fnuz_u32(w_cur.w));

                const Float4 t00 = mfma_f32_16x16x32_fp8(a0_reg, b0, Float4{0.0f, 0.0f, 0.0f, 0.0f});
                const Float4 t01 = mfma_f32_16x16x32_fp8(a0_reg, b1, Float4{0.0f, 0.0f, 0.0f, 0.0f});
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float sa0 = smem.q.sc[buf][lgrp * 4 + i][wave];
                    acc00[i] = fmaf(t00[i] * sa0, sw0, acc00[i]);
                    acc01[i] = fmaf(t01[i] * sa0, sw1, acc01[i]);
                }
                if (has_m1) {
                    const Float4 t10 = mfma_f32_16x16x32_fp8(a1_reg, b0, Float4{0.0f, 0.0f, 0.0f, 0.0f});
                    const Float4 t11 = mfma_f32_16x16x32_fp8(a1_reg, b1, Float4{0.0f, 0.0f, 0.0f, 0.0f});
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float sa1 = smem.q.sc[buf][16 + lgrp * 4 + i][wave];
                        acc10[i] = fmaf(t10[i] * sa1, sw0, acc10[i]);
                        acc11[i] = fmaf(t11[i] * sa1, sw1, acc11[i]);
                    }
                }
            }
        }

        if (has_next) {
            w_cur = w_nxt;
            s_cur = s_nxt;
            __syncthreads();
        }
    }

    __syncthreads();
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

    const int32_t r_sub = tid >> 4; // 0..15
    const int32_t c_loc = tid & 15; // 0..15
    const int32_t n0    = n_w + c_loc;

    auto emit_row = [&](int32_t r_loc) {
        const int32_t r_glb = m_cta + r_loc;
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
            const int32_t n1 = n0 + 16;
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
// 3. 8-XCD Streaming MXFP8 LM-Head Argmax:
//    - Small-T (T <= 4, H in {2048, 3072, 5120}): 8-XCD contiguous vocab shard
//      streaming across 304 CUs (5.3 TB/s HBM3!) with exact FP16 fdot2 parity
//    - Medium/Large-T (T >= 16, K % 128 == 0): 8-XCD swizzled native FP8 MFMA
// ============================================================================
template <int T_FIXED, int K_FIXED>
__global__ __launch_bounds__(256, ((((T_FIXED > 0) ? T_FIXED : 4) * K_FIXED) <= 8192) ? 4 : (((((T_FIXED > 0) ? T_FIXED : 4) * K_FIXED) <= 16384) ? 2 : 1))
void lm_head_mxfp8_argmax_small_t_xcd_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w_fp8,
    const uint8_t*  __restrict__ w_scale,
    uint64_t*       __restrict__ row_best_u64,
    int32_t T_arg,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    constexpr int K      = K_FIXED;
    constexpr int N_K128 = K / 128;
    constexpr int N_BLK  = K / 32;
    constexpr int MAX_T  = (T_FIXED > 0) ? T_FIXED : 4;
    const int T          = (T_FIXED > 0) ? T_FIXED : T_arg;
    if constexpr (T_FIXED > 0) (void)T_arg;
    const int tid        = int(threadIdx.x);
    const int wave       = tid >> 6;
    const int lane       = tid & 63;
    const int rgrp       = lane >> 4;
    const int klane      = lane & 15;

    // 8-XCD contiguous vocab-band swizzle so each XCD streams a contiguous HBM3 region
    const int32_t grid_n   = static_cast<int32_t>(gridDim.x);
    const int32_t swiz_bid = xcd_swizzle(static_cast<int32_t>(blockIdx.x), grid_n, kNumXcds);

    __shared__ union {
        Fp16x2   xe[MAX_T][K / 2];
        uint64_t best[16][MAX_T];
    } smem;

    for (int t = 0; t < T; ++t) {
        const uint2* xr_base = reinterpret_cast<const uint2*>(x_bf16 + int64_t(t) * K);
        for (int i = tid; i < K / 4; i += 256) {
            const uint2 xr = xr_base[i];
            smem.xe[t][i * 2 + 0] = bf16_pair_lo_fp16x2_sat(xr.x, xr.y);
            smem.xe[t][i * 2 + 1] = bf16_pair_hi_fp16x2_sat(xr.x, xr.y);
        }
    }
    __syncthreads();

    uint64_t best[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) best[t] = 0ull;

    const int32_t total_row_tiles = (vocab_local + 15) >> 4;
    const int32_t base_tiles      = total_row_tiles / grid_n;
    const int32_t extra_tiles     = total_row_tiles % grid_n;
    const int32_t tile_begin      = swiz_bid * base_tiles + ((swiz_bid < extra_tiles) ? swiz_bid : extra_tiles);
    const int32_t tile_end        = tile_begin + base_tiles + ((swiz_bid < extra_tiles) ? 1 : 0);
    const int blk_in_128          = klane >> 2;

    for (int32_t rt = tile_begin; rt < tile_end; ++rt) {
        const int32_t row = rt * 16 + wave * 4 + rgrp;
        if (row < vocab_local) {
            const uint2*   w_u2  = reinterpret_cast<const uint2*>(w_fp8 + int64_t(row) * K);
            const uint8_t* s_row = w_scale + int64_t(row) * N_BLK;

            float acc[MAX_T];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

            #pragma unroll 4
            for (int k128 = 0; k128 < N_K128; ++k128) {
                const uint2 wu = load_u2_opt<1>(w_u2 + k128 * 16 + klane);
                const float sc = ue8m0_to_f32_exact(load_u8_opt<1>(s_row + k128 * 4 + blk_in_128));

                Fp16x2 we0, wo0, we1, wo1;
                unpack4_fp8_exact_evenodd(wu.x, we0, wo0);
                unpack4_fp8_exact_evenodd(wu.y, we1, wo1);

                const int xi = (k128 * 16 + klane) * 4;
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (T_FIXED > 0 || t < T) {
                        float d = __builtin_amdgcn_fdot2(smem.xe[t][xi + 0], we0, 0.0f, false);
                        d = __builtin_amdgcn_fdot2(smem.xe[t][xi + 1], wo0, d, false);
                        d = __builtin_amdgcn_fdot2(smem.xe[t][xi + 2], we1, d, false);
                        d = __builtin_amdgcn_fdot2(smem.xe[t][xi + 3], wo1, d, false);
                        acc[t] = fmaf(d, sc, acc[t]);
                    }
                }
            }

            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (T_FIXED > 0 || t < T) {
                    const float logit = row16_sum_dpp(acc[t]);
                    if (klane == 0) {
                        const uint64_t cand = pack_logit_id_u64(logit, static_cast<uint32_t>(vocab_offset + row));
                        if (cand > best[t]) best[t] = cand;
                    }
                }
            }
        }
    }

    __syncthreads();
    if (klane == 0) {
        const int slot16 = wave * 4 + rgrp;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (T_FIXED > 0 || t < T) smem.best[slot16][t] = best[t];
        }
    }
    __syncthreads();

    if (tid < T) {
        uint64_t g = smem.best[0][tid];
        #pragma unroll
        for (int s = 1; s < 16; ++s) {
            const uint64_t b = smem.best[s][tid];
            if (b > g) g = b;
        }
        if (g > __hip_atomic_load(row_best_u64 + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
            atomic_max_u64(row_best_u64 + tid, g);
        }
    }
}

template <int TILE_M>
__global__ __launch_bounds__(256, (TILE_M == 16) ? 3 : 2)
void lm_head_mxfp8_argmax_fp8mfma_gfx942_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w_fp8,
    const uint8_t*  __restrict__ w_scale,
    uint64_t*       __restrict__ row_best_u64,
    int32_t T,
    int32_t K,
    int32_t vocab_local,
    int32_t vocab_offset,
    int32_t m_tiles,
    int32_t v_tiles
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M in {16, 32}");
    const int32_t total_ctas = m_tiles * v_tiles;
    const int32_t raw_bid    = static_cast<int32_t>(blockIdx.x);
    if (raw_bid >= total_ctas) return;

    // 8-XCD swizzle: group consecutive v_tiles for the SAME m_tile on the SAME XCD
    // so X stays resident in each XCD's 4 MiB L2 while W streams nontemporally!
    const int32_t swiz_id = xcd_swizzle(raw_bid, total_ctas, kNumXcds);
    const int32_t tm      = swiz_id / v_tiles;
    const int32_t tv      = swiz_id - tm * v_tiles;

    const int32_t n_k128 = K >> 7;
    const int32_t n_blk  = K >> 5;
    const int32_t tid    = static_cast<int32_t>(threadIdx.x);
    const int32_t wave   = tid >> 6;
    const int32_t lane   = tid & 63;
    const int32_t lcol   = lane & 15;
    const int32_t lgrp   = lane >> 4;
    const int32_t wr8    = lane >> 3;
    const int32_t wc8    = lane & 7;
    const int32_t m_base = tm * TILE_M;
    const int32_t v_wave = tv * 64 + wave * 16;

    alignas(16) __shared__ union {
        struct {
            uint32_t a[2][TILE_M][34];
            float    sc[2][TILE_M][5];
            uint32_t w[4][16][34];
        } g;
        uint64_t best[4][TILE_M];
    } smem;

    auto load_quant_x = [&](int buf, int32_t k0) {
        if constexpr (TILE_M == 32) {
            const int32_t blk_id = tid >> 1;
            const int32_t a_row  = blk_id >> 2;
            const int32_t a_sb   = blk_id & 3;
            const int32_t a_half = tid & 1;
            const int32_t mr     = m_base + a_row;
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 x1 = make_uint4(0u, 0u, 0u, 0u);
            if (mr < T) {
                const uint4* xp = reinterpret_cast<const uint4*>(
                    x_bf16 + int64_t(mr) * K + k0 + a_sb * 32 + a_half * 16);
                x0 = xp[0];
                x1 = xp[1];
            }
            float lmax = 0.0f;
            int   nan_f = 0;
            bf16_u4_amax_nan(x0, lmax, nan_f);
            bf16_u4_amax_nan(x1, lmax, nan_f);
            const float amax    = fmaxf(lmax, dpp_mov_f32<0x0B1>(lmax));
            const int   has_nan = nan_f | __builtin_amdgcn_mov_dpp(nan_f, 0x0B1, 0xF, 0xF, true);
            const bool  valid_sc = (!has_nan) && (amax >= 1.0e-35f) && isfinite(amax);
            const float inv_sc   = valid_sc ? (240.0f / amax) : 0.0f;
            const float sc_a_x2  = has_nan ? __builtin_nanf("") : (valid_sc ? (amax * (1.0f / 120.0f)) : 0.0f);
            uint2* dst = reinterpret_cast<uint2*>(&smem.g.a[buf][a_row][a_sb * 8 + a_half * 4]);
            dst[0] = quant_bf16_u4_to_fnuz_u2(x0, inv_sc);
            dst[1] = quant_bf16_u4_to_fnuz_u2(x1, inv_sc);
            if (a_half == 0) smem.g.sc[buf][a_row][a_sb] = sc_a_x2;
        } else {
            const int32_t blk_id = tid >> 2;
            const int32_t a_row  = blk_id >> 2;
            const int32_t a_sb   = blk_id & 3;
            const int32_t a_q    = tid & 3;
            const int32_t mr     = m_base + a_row;
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u);
            if (mr < T) {
                x0 = *reinterpret_cast<const uint4*>(
                    x_bf16 + int64_t(mr) * K + k0 + a_sb * 32 + a_q * 8);
            }
            float lmax = 0.0f;
            int   nan_f = 0;
            bf16_u4_amax_nan(x0, lmax, nan_f);
            float amax = fmaxf(lmax, dpp_mov_f32<0x0B1>(lmax));
            amax       = fmaxf(amax, dpp_mov_f32<0x04E>(amax));
            int has_nan = nan_f | __builtin_amdgcn_mov_dpp(nan_f, 0x0B1, 0xF, 0xF, true);
            has_nan    |= __builtin_amdgcn_mov_dpp(has_nan, 0x04E, 0xF, 0xF, true);
            const bool  valid_sc = (!has_nan) && (amax >= 1.0e-35f) && isfinite(amax);
            const float inv_sc   = valid_sc ? (240.0f / amax) : 0.0f;
            const float sc_a_x2  = has_nan ? __builtin_nanf("") : (valid_sc ? (amax * (1.0f / 120.0f)) : 0.0f);
            *reinterpret_cast<uint2*>(&smem.g.a[buf][a_row][a_sb * 8 + a_q * 2]) =
                quant_bf16_u4_to_fnuz_u2(x0, inv_sc);
            if (a_q == 0) smem.g.sc[buf][a_row][a_sb] = sc_a_x2;
        }
    };

    const int32_t vg0 = v_wave + wr8;
    const int32_t vg1 = vg0 + 8;
    const int32_t v_out = v_wave + lcol;
    const bool    v_out_valid = (v_out < vocab_local);
    const uint8_t* s_row = v_out_valid ? (w_scale + int64_t(v_out) * n_blk) : nullptr;

    Float4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] Float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

    if (n_k128 > 0) {
        load_quant_x(0, 0);
        uint4 w0_c = (vg0 < vocab_local) ? nt_load_u4(reinterpret_cast<const uint4*>(w_fp8 + int64_t(vg0) * K + wc8 * 16))
                                         : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_c = (vg1 < vocab_local) ? nt_load_u4(reinterpret_cast<const uint4*>(w_fp8 + int64_t(vg1) * K + wc8 * 16))
                                         : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sc4_c = (s_row != nullptr) ? load_sc4_opt<1>(s_row) : 0u;
        store_u4_fnuz_as_u2_lds(&smem.g.w[wave][wr8][wc8 * 4],     w0_c);
        store_u4_fnuz_as_u2_lds(&smem.g.w[wave][wr8 + 8][wc8 * 4], w1_c);
        __syncthreads();

        int cur = 0;
        #pragma unroll 1
        for (int32_t st = 0; st < n_k128; ++st) {
            const int nxt = cur ^ 1;
            uint4 w0_n = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_n = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sc4_n = 0u;
            if (st + 1 < n_k128) {
                const int32_t kn = (st + 1) << 7;
                w0_n  = (vg0 < vocab_local) ? nt_load_u4(reinterpret_cast<const uint4*>(w_fp8 + int64_t(vg0) * K + kn + wc8 * 16))
                                            : make_uint4(0u, 0u, 0u, 0u);
                w1_n  = (vg1 < vocab_local) ? nt_load_u4(reinterpret_cast<const uint4*>(w_fp8 + int64_t(vg1) * K + kn + wc8 * 16))
                                            : make_uint4(0u, 0u, 0u, 0u);
                sc4_n = (s_row != nullptr) ? load_sc4_opt<1>(s_row + ((st + 1) << 2)) : 0u;
                load_quant_x(nxt, kn);
            }

            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint2 wu = *reinterpret_cast<const uint2*>(&smem.g.w[wave][lcol][sb * 8 + lgrp * 2]);
                const long  br = pack_u32x2_to_i64(wu.x, wu.y);
                const float sw = ue8m0_to_f32_exact(static_cast<uint8_t>((sc4_c >> (sb * 8)) & 0xFFu));

                const uint2 a0u = *reinterpret_cast<const uint2*>(&smem.g.a[cur][lcol][sb * 8 + lgrp * 2]);
                const Float4 b0 = mfma_f32_16x16x32_fp8(
                    pack_u32x2_to_i64(a0u.x, a0u.y), br, Float4{0.0f, 0.0f, 0.0f, 0.0f});
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc0[i] = fmaf(b0[i] * smem.g.sc[cur][lgrp * 4 + i][sb], sw, acc0[i]);
                }

                if constexpr (TILE_M == 32) {
                    const uint2 a1u = *reinterpret_cast<const uint2*>(&smem.g.a[cur][16 + lcol][sb * 8 + lgrp * 2]);
                    const Float4 b1 = mfma_f32_16x16x32_fp8(
                        pack_u32x2_to_i64(a1u.x, a1u.y), br, Float4{0.0f, 0.0f, 0.0f, 0.0f});
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc1[i] = fmaf(b1[i] * smem.g.sc[cur][16 + lgrp * 4 + i][sb], sw, acc1[i]);
                    }
                }
            }

            if (st + 1 < n_k128) {
                __builtin_amdgcn_wave_barrier();
                store_u4_fnuz_as_u2_lds(&smem.g.w[wave][wr8][wc8 * 4],     w0_n);
                store_u4_fnuz_as_u2_lds(&smem.g.w[wave][wr8 + 8][wc8 * 4], w1_n);
                sc4_c = sc4_n;
                __syncthreads();
            }
            cur = nxt;
        }
    }

    __syncthreads();
    const uint32_t g_v = static_cast<uint32_t>(vocab_offset + v_out);
    const int32_t  m0  = m_base + lgrp * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t  r  = m0 + i;
        const uint64_t p  = (r < T && v_out_valid) ? pack_logit_id_u64(acc0[i], g_v) : 0ull;
        const uint64_t mx = row16_max_u64_dpp(p);
        if (lcol == 0) smem.best[wave][lgrp * 4 + i] = mx;
    }
    if constexpr (TILE_M == 32) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int32_t  r  = m0 + 16 + i;
            const uint64_t p  = (r < T && v_out_valid) ? pack_logit_id_u64(acc1[i], g_v) : 0ull;
            const uint64_t mx = row16_max_u64_dpp(p);
            if (lcol == 0) smem.best[wave][16 + lgrp * 4 + i] = mx;
        }
    }
    __syncthreads();

    if (tid < TILE_M) {
        const int32_t r = m_base + tid;
        if (r < T) {
            uint64_t g  = smem.best[0][tid];
            uint64_t b1 = smem.best[1][tid]; if (b1 > g) g = b1;
            uint64_t b2 = smem.best[2][tid]; if (b2 > g) g = b2;
            uint64_t b3 = smem.best[3][tid]; if (b3 > g) g = b3;
            if (g > __hip_atomic_load(row_best_u64 + r, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
                atomic_max_u64(row_best_u64 + r, g);
            }
        }
    }
}

template <int OUT_F32, int FUSE_RELU2, int NT_LOAD>
static void launch_gemm_mxfp8_fp8mfma(
    const uint16_t* A, const uint8_t* W, const uint8_t* S, void* C,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale, hipStream_t stream
) {
    const int32_t cus = get_gfx942_cu_count();
    if (M > 16) {
        const int32_t m_tiles = (M + 31) / 32;
        const int32_t n_t128  = (N + 127) / 128;
        if (N >= 128 && int64_t(m_tiles) * n_t128 >= int64_t(cus)) {
            const dim3 grid(static_cast<unsigned>(m_tiles * n_t128));
            gemm_mxfp8_fp8mfma_gfx942_kernel<32, 2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
                A, W, S, C, M, N, K, m_tiles, n_t128, clamp_scale, inv_scale);
        } else {
            const int32_t n_t64 = (N + 63) / 64;
            const dim3 grid(static_cast<unsigned>(m_tiles * n_t64));
            gemm_mxfp8_fp8mfma_gfx942_kernel<32, 1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
                A, W, S, C, M, N, K, m_tiles, n_t64, clamp_scale, inv_scale);
        }
    } else {
        const int32_t m_tiles = (M + 15) / 16;
        const int32_t n_t128  = (N + 127) / 128;
        if (N >= 128 && int64_t(m_tiles) * n_t128 >= int64_t(cus)) {
            const dim3 grid(static_cast<unsigned>(m_tiles * n_t128));
            gemm_mxfp8_fp8mfma_gfx942_kernel<16, 2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
                A, W, S, C, M, N, K, m_tiles, n_t128, clamp_scale, inv_scale);
        } else {
            const int32_t n_t64 = (N + 63) / 64;
            const dim3 grid(static_cast<unsigned>(m_tiles * n_t64));
            gemm_mxfp8_fp8mfma_gfx942_kernel<16, 1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
                A, W, S, C, M, N, K, m_tiles, n_t64, clamp_scale, inv_scale);
        }
    }
}

} // namespace gemm_detail

// ============================================================================
// Public gfx942 Entry Points (4 ops)
// ============================================================================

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
        A_bf16 == nullptr || W_fp8_u8 == nullptr || W_scale_u8 == nullptr || C_out == nullptr) {
        return;
    }

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(A_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(W_fp8_u8) & 15u) == 0u);
    const int64_t est_ctas = int64_t((M + 15) / 16) * int64_t((N + 63) / 64);

    if (M < 16 || !aligned16 || (K & 127) != 0 || N < 16 || est_ctas > 0x7FFFFFFFLL) {
        cdna::sybila_gemm_mxfp8_small_m(
            A_bf16, W_fp8_u8, W_scale_u8, C_out, M, N, K,
            out_is_f32, act_mode, act_param, nt_weights, stream);
        return;
    }

    const uint16_t* A = static_cast<const uint16_t*>(A_bf16);
    const float clamp_scale = (act_param > 0.0f) ? act_param : 16.0f;
    const float inv_scale   = 1.0f / clamp_scale;
    const int   fuse        = (act_mode == 1) ? 1 : 0;
    const int   nt          = (nt_weights != 0) ? 1 : 0;

    if (out_is_f32) {
        if (fuse) {
            if (nt) gemm_detail::launch_gemm_mxfp8_fp8mfma<1, 1, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    gemm_detail::launch_gemm_mxfp8_fp8mfma<1, 1, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        } else {
            if (nt) gemm_detail::launch_gemm_mxfp8_fp8mfma<1, 0, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    gemm_detail::launch_gemm_mxfp8_fp8mfma<1, 0, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        }
    } else {
        if (fuse) {
            if (nt) gemm_detail::launch_gemm_mxfp8_fp8mfma<0, 1, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    gemm_detail::launch_gemm_mxfp8_fp8mfma<0, 1, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        } else {
            if (nt) gemm_detail::launch_gemm_mxfp8_fp8mfma<0, 0, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    gemm_detail::launch_gemm_mxfp8_fp8mfma<0, 0, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        }
    }
}

void sybila_gemm_mxfp8_packed_medm(
    const void* x_bf16,
    const void* w_packed,
    const void* s_packed,
    void*       out_ptr,
    int32_t     M, int32_t N, int32_t K,
    int32_t     layout_nt,
    int32_t     out_is_f32,
    hipStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 ||
        x_bf16 == nullptr || w_packed == nullptr || s_packed == nullptr || out_ptr == nullptr) {
        return;
    }

    const bool valid_nt  = (layout_nt == 1 && (N & 15) == 0) || (layout_nt == 2 && (N & 31) == 0);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u);
    if (M < 16 || !valid_nt || !aligned16) {
        generic::sybila_gemm_mxfp8_packed_medm(
            x_bf16, w_packed, s_packed, out_ptr, M, N, K, layout_nt, out_is_f32, stream);
        return;
    }

    const int32_t m_tiles  = (M + 31) / 32;
    const int32_t n_groups = (layout_nt == 1) ? (N >> 4) : (N >> 5);
    const int64_t total    = int64_t(m_tiles) * int64_t(n_groups);
    if (total <= 0 || total > 0x7FFFFFFFLL) {
        generic::sybila_gemm_mxfp8_packed_medm(
            x_bf16, w_packed, s_packed, out_ptr, M, N, K, layout_nt, out_is_f32, stream);
        return;
    }

    const uint16_t* X   = static_cast<const uint16_t*>(x_bf16);
    const dim3      grid(static_cast<unsigned>(total));
    const bool      nt_w = (M <= 32);

    #define LAUNCH_PACKED_FP8(NT_L, F32, NTW) \
        gemm_detail::gemm_mxfp8_packed_medm_fp8mfma_gfx942_kernel<NT_L, F32, NTW><<<grid, 256, 0, stream>>>( \
            X, w_packed, s_packed, out_ptr, M, N, K, m_tiles, n_groups)

    if (layout_nt == 1) {
        if (out_is_f32) {
            if (nt_w) LAUNCH_PACKED_FP8(1, 1, 1);
            else      LAUNCH_PACKED_FP8(1, 1, 0);
        } else {
            if (nt_w) LAUNCH_PACKED_FP8(1, 0, 1);
            else      LAUNCH_PACKED_FP8(1, 0, 0);
        }
    } else {
        if (out_is_f32) {
            if (nt_w) LAUNCH_PACKED_FP8(2, 1, 1);
            else      LAUNCH_PACKED_FP8(2, 1, 0);
        } else {
            if (nt_w) LAUNCH_PACKED_FP8(2, 0, 1);
            else      LAUNCH_PACKED_FP8(2, 0, 0);
        }
    }
    #undef LAUNCH_PACKED_FP8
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
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0 ||
        x_bf16 == nullptr || lm_head_fp8_u8 == nullptr || lm_head_scale_u8 == nullptr || row_best_u64 == nullptr) {
        return;
    }

    const uint16_t* x = static_cast<const uint16_t*>(x_bf16);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(lm_head_fp8_u8) & 15u) == 0u);

    // 8-XCD contiguous vocab-band streaming for MI300X 304 CUs / 5.3 TB/s HBM3 decode (T <= 4)
    if (aligned16 && num_tokens <= 4 && (hidden_size == 2048 || hidden_size == 3072 || hidden_size == 5120)) {
        const int32_t cus    = gemm_detail::get_gfx942_cu_count();
        const int32_t cap    = 2 * cus; // 608 CTAs on MI300X = 76 CTAs/XCD (0 tail wave!)
        const int32_t n_rt   = (vocab_local + 15) / 16;
        const int32_t blocks = (n_rt < cap) ? n_rt : cap;
        if (hidden_size == 3072) {
            if (num_tokens == 1)      gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<1, 3072><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else if (num_tokens == 2) gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<2, 3072><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else if (num_tokens == 3) gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<3, 3072><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else                      gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<4, 3072><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            return;
        }
        if (hidden_size == 2048) {
            if (num_tokens == 1)      gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<1, 2048><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else if (num_tokens == 2) gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<2, 2048><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else if (num_tokens == 3) gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<3, 2048><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else                      gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<4, 2048><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            return;
        }
        if (num_tokens == 1)      gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<1, 5120><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
        else if (num_tokens == 2) gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<2, 5120><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
        else if (num_tokens == 3) gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<3, 5120><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
        else                      gemm_detail::lm_head_mxfp8_argmax_small_t_xcd_kernel<4, 5120><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
        return;
    }

    // Native FP8 MFMA + 8-XCD swizzled argmax for T >= 16
    if (aligned16 && num_tokens >= 16 && (hidden_size & 127) == 0) {
        const int32_t v_tiles = (vocab_local + 63) / 64;
        if (num_tokens > 16) {
            const int32_t m_tiles = (num_tokens + 31) / 32;
            const int64_t total   = int64_t(m_tiles) * v_tiles;
            if (total > 0 && total <= 0x7FFFFFFFLL) {
                gemm_detail::lm_head_mxfp8_argmax_fp8mfma_gfx942_kernel<32>
                    <<<dim3(static_cast<unsigned>(total)), 256, 0, stream>>>(
                        x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
                        num_tokens, hidden_size, vocab_local, vocab_offset, m_tiles, v_tiles);
                return;
            }
        } else {
            const int32_t m_tiles = (num_tokens + 15) / 16;
            const int64_t total   = int64_t(m_tiles) * v_tiles;
            if (total > 0 && total <= 0x7FFFFFFFLL) {
                gemm_detail::lm_head_mxfp8_argmax_fp8mfma_gfx942_kernel<16>
                    <<<dim3(static_cast<unsigned>(total)), 256, 0, stream>>>(
                        x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
                        num_tokens, hidden_size, vocab_local, vocab_offset, m_tiles, v_tiles);
                return;
            }
        }
    }

    cdna::sybila_lm_head_mxfp8_greedy_argmax_f32(
        x_bf16, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
        num_tokens, hidden_size, vocab_local, vocab_offset, stream);
}

void sybila_lm_head_mxfp8_logits_f32(
    const void*    x_bf16,
    const uint8_t* lm_head_fp8_u8,
    const uint8_t* lm_head_scale_u8,
    float*         out_logits_f32,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        vocab_local,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0 ||
        x_bf16 == nullptr || lm_head_fp8_u8 == nullptr || lm_head_scale_u8 == nullptr || out_logits_f32 == nullptr) {
        return;
    }

    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(lm_head_fp8_u8) & 15u) == 0u);
    const int64_t est_ctas = int64_t((num_tokens + 15) / 16) * int64_t((vocab_local + 63) / 64);

    if (aligned16 && num_tokens >= 16 && (hidden_size & 127) == 0 && vocab_local >= 64 && est_ctas <= 0x7FFFFFFFLL) {
        gemm_detail::launch_gemm_mxfp8_fp8mfma<1, 0, 1>(
            static_cast<const uint16_t*>(x_bf16), lm_head_fp8_u8, lm_head_scale_u8, out_logits_f32,
            num_tokens, vocab_local, hidden_size, 16.0f, 0.0625f, stream);
        return;
    }

    cdna::sybila_lm_head_mxfp8_logits_f32(
        x_bf16, lm_head_fp8_u8, lm_head_scale_u8, out_logits_f32,
        num_tokens, hidden_size, vocab_local, stream);
}

} // namespace sybila::kernels::gfx942
