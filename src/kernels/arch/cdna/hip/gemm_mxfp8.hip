// ============================================================================
// sybila_core: Unified gfx90a OCP MXFP8 (E4M3FN + UE8M0) GEMM, Dequant,
// Prepacker & Lossless Draft-Only LM-Head Kernels
//
// Exports (include/sybila/ops.h Section A2):
//   - sybila_gemm_mxfp8_small_m                  (254/254 bit-exact E4M3FN + Split-K MFMA + fused relu2)
//   - sybila_dequant_mxfp8_to_bf16               (1D [N, K/32] or 2D [N/32, K/32] UE8M0 -> BF16)
//   - sybila_prepack_mxfp8_nt1                   (NT=1 Level-3 HSACO prepacker)
//   - sybila_lm_head_mxfp8_greedy_argmax_f32     (persistent T<=4 + double-buffered BK=128 MFMA, any H)
//   - sybila_lm_head_mxfp8_logits_f32            (lossless draft-only FP32 logits, any H)
//
// Numerical & ISA Hygiene:
//   - NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero (FTZ=0 required!).
//   - 254/254 BIT-EXACT OCP E4M3FN via 1-cycle v_pk_mul_f16(..., 256.0h) BEFORE
//     hardware v_dot2_f32_f16 / v_mfma_f32_16x16x16f16 (0 HW subnormal FTZ flush!).
//   - Exact OCP UE8M0 [0..255]: s==0 -> 2^-127 (0x00400000, FTZ=0!), s==255 -> qNaN,
//     else s<<23 (zero +8 shift -> ZERO +Inf overflow for s in [247..254]!).
//   - Phase 2.5 Zero-s_x-LDS Split-K MFMA (SPLIT_K=8/4/2, 128B NT loads, 0 K-loop barriers).
//   - 0 VGPR/SGPR spills & 0 B private_segment_fixed_size across all kernels.
//   - Local scalar/POD temps before every __builtin_bit_cast (Clang 23/24 safe).
//   - All token/M dims mapped to grid.x (safe for >65535 tokens).
// ============================================================================

#include "sybila/ops.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <atomic>
#include <cstdint>
#include <cmath>

namespace sybila_gemm_mxfp8 {

using Fp16x2 = _Float16 __attribute__((ext_vector_type(2)));
using Fp16x4 = _Float16 __attribute__((ext_vector_type(4)));
using Float2 = float    __attribute__((ext_vector_type(2)));
using Float4 = float    __attribute__((ext_vector_type(4)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using Fp16x8_g950 = _Float16 __attribute__((ext_vector_type(8)));
#endif

static inline int32_t get_cdna_cu_count() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return 104;
    static std::atomic<int32_t> s_cu[64];
    int32_t c = s_cu[dev].load(std::memory_order_relaxed);
    if (c <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            c = static_cast<int32_t>(attr);
        } else {
            c = 104;
        }
        s_cu[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}

__device__ __forceinline__ Float4 mfma_fp16_k32(
    Fp16x4 a0, Fp16x4 a1, Fp16x4 b0, Fp16x4 b1, Float4 acc
) {
#if defined(__gfx950__)
    const uint2 au0 = __builtin_bit_cast(uint2, a0);
    const uint2 au1 = __builtin_bit_cast(uint2, a1);
    const uint2 bu0 = __builtin_bit_cast(uint2, b0);
    const uint2 bu1 = __builtin_bit_cast(uint2, b1);
    const uint4 au  = make_uint4(au0.x, au0.y, au1.x, au1.y);
    const uint4 bu  = make_uint4(bu0.x, bu0.y, bu1.x, bu1.y);
    return __builtin_amdgcn_mfma_f32_16x16x32_f16(
        __builtin_bit_cast(Fp16x8_g950, au),
        __builtin_bit_cast(Fp16x8_g950, bu),
        acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a0, b0, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a1, b1, acc, 0, 0, 0);
    return acc;
#endif
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __builtin_bit_cast(float, u);
}

__device__ __forceinline__ float bf16_lo_f32(uint32_t u) {
    uint32_t v = (u & 0xFFFFu) << 16;
    return __builtin_bit_cast(float, v);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t u) {
    uint32_t v = u & 0xFFFF0000u;
    return __builtin_bit_cast(float, v);
}

// Fast 3-cycle saturating FP32x2 -> FP16x2 via 2x v_med3_f32 + 1-cycle v_cvt_pkrtz_f16_f32!
// Bit-exact for all normal BF16 in [6.1e-5, 65504] and clamps |x| > 65504 / +-Inf cleanly to +-65504h!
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

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

// Fast 1-instruction CDNA BF16x2 pack via v_perm_b32 (exact IEEE-754 RNE, NaN-safe)
// Bit-cast the whole Float2 -> uint2 (NEVER __builtin_bit_cast(u32, v[1]) — Clang 23 bug!)
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_perm_rne(Float2 v) {
    const uint2    uv = __builtin_bit_cast(uint2, v);
    const uint32_t ua = uv.x;
    const uint32_t ub = uv.y;
    const uint32_t ha = ((ua & 0x7FFFFFFFu) > 0x7F800000u)
        ? (ua | 0x00400000u)
        : (ua + 0x7FFFu + ((ua >> 16) & 1u));
    const uint32_t hb = ((ub & 0x7FFFFFFFu) > 0x7F800000u)
        ? (ub | 0x00400000u)
        : (ub + 0x7FFFu + ((ub >> 16) & 1u));
    return __builtin_amdgcn_perm(hb, ha, 0x07060302u);
}

// Exact branchless OCP UE8M0 scale decode:
//   s == 0   -> 2^-127 (0x00400000u, exact subnormal FP32 with FTZ=0!)
//   s == 255 -> qNaN   (0x7FC00000u)
//   s in 1..254 -> 2^(s - 127) (s << 23, ZERO overflow up to 2^127!)
__device__ __forceinline__ float ue8m0_to_f32_exact(uint8_t s) {
    uint32_t bits = (s == 0u) ? 0x00400000u
                              : ((s == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(s) << 23));
    return __builtin_bit_cast(float, bits);
}

// Exact OCP FP8 E4M3FN -> FP32 (normals, subnormals, +-0, NaN 0x7F/0xFF; FTZ=0 safe).
__device__ __forceinline__ float fp8_e4m3fn_to_f32_exact(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) {
        uint32_t qnan = 0x7FC00000u;
        return __builtin_bit_cast(float, qnan);
    }
    constexpr float kTwoPow120 = 1.3292279957849158729038070602803e36f;
    uint32_t f = ((static_cast<uint32_t>(b) & 0x80u) << 24) |
                 ((static_cast<uint32_t>(b) & 0x7Fu) << 20);
    return __builtin_bit_cast(float, f) * kTwoPow120;
}

// Branchless OCP FP8 E4M3FN -> 254/254 BIT-EXACT normal FP16x2!
// Uses 1-cycle v_pk_mul_f16(..., {256.0h, 256.0h}) BEFORE v_dot2_f32_f16 / v_mfma_f32_16x16x16f16
// so all 14 E4M3FN subnormals (0x01..0x07, 0x81..0x87) become normal FP16 values with ZERO HW FTZ!
// Unpacks 4 consecutive bytes W = [b3|b2|b1|b0] into p02 = {b0, b2}, p13 = {b1, b3}.
__device__ __forceinline__ void unpack4_fp8_exact_evenodd(uint32_t W, Fp16x2& p02, Fp16x2& p13) {
    uint32_t u02 = ((W & 0x007F007Fu) << 7) | ((W & 0x00800080u) << 8);
    uint32_t u13 = ((W & 0x7F007F00u) >> 1) | (W & 0x80008000u);
    Fp16x2 r02 = __builtin_bit_cast(Fp16x2, u02);
    Fp16x2 r13 = __builtin_bit_cast(Fp16x2, u13);
    const Fp16x2 c256 = {(_Float16)256.0f, (_Float16)256.0f};
    p02 = r02 * c256;
    p13 = r13 * c256;
}

__device__ __forceinline__ void store_u4_as_u2_lds(uint32_t* dst, uint4 v) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[0] = make_uint2(v.x, v.y);
    p[1] = make_uint2(v.z, v.w);
}

__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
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
        uint64_t v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr));
        return make_uint2(static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32));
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

__device__ __forceinline__ float dpp_readlane_f32(float v, int lane) {
    int iv = __builtin_bit_cast(int, v);
    int r  = __builtin_amdgcn_readlane(iv, lane);
    return __builtin_bit_cast(float, r);
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    int i0 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i0, 0x0B1, 0xF, 0xF, true));
    int i1 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i1, 0x04E, 0xF, 0xF, true));
    int i2 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i2, 0x141, 0xF, 0xF, true));
    int i3 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i3, 0x140, 0xF, 0xF, true));
    return v;
}

__device__ __forceinline__ float wave64_reduce_sum(float v) {
    v = row16_sum_dpp(v);
    return (dpp_readlane_f32(v, 0) + dpp_readlane_f32(v, 16)) +
           (dpp_readlane_f32(v, 32) + dpp_readlane_f32(v, 48));
}

template <int CTRL>
__device__ __forceinline__ uint64_t dpp_max_u64(uint64_t a) {
    uint32_t lo = static_cast<uint32_t>(a);
    uint32_t hi = static_cast<uint32_t>(a >> 32);
    uint32_t olo = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(lo), CTRL, 0xF, 0xF, true));
    uint32_t ohi = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(hi), CTRL, 0xF, 0xF, true));
    uint64_t b = (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo);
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

// Exact BF16-rounded clamped_relu2(clamp_scale) matching MistralLarge5 / PyTorch bit-exact.
__device__ __forceinline__ float clamped_relu2_dense_f32(float x, float clamp_scale, float inv_scale) {
    if (isnan(x)) return x;
    if (x <= 0.0f) return 0.0f;
    float x_bf16 = bf16_to_f32(f32_to_bf16_rne(x));
    float c      = clamp_scale * tanhf(x_bf16 * inv_scale);
    float c_bf16 = bf16_to_f32(f32_to_bf16_rne(c));
    float r      = (c_bf16 > 0.0f) ? c_bf16 : (isnan(c_bf16) ? c_bf16 : 0.0f);
    return r * r;
}

__device__ __forceinline__ uint16_t clamped_relu2_dense_f32_to_bf16(float x, float clamp_scale, float inv_scale) {
    if (isnan(x)) return 0x7FC0u;
    if (x <= 0.0f) return 0u;
    return f32_to_bf16_rne(clamped_relu2_dense_f32(x, clamp_scale, inv_scale));
}

__device__ __forceinline__ uint64_t pack_logit_id_u64(float v, uint32_t global_id) {
    if (isnan(v)) return 0ull;
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - global_id);
}

// ============================================================================
// 1. Branchless 254/254 Bit-Exact OCP MXFP8 Small-M GEMM Kernels
// ============================================================================

// Path M1 (K % 1024 == 0, M <= 4): Zero-LDS 1-Wave64/row (64 * 16B = 1024B/step!)
template <int M_FIXED, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(64, 8)
void mxfp8_gemv_1w_k1024_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    const int row = int(blockIdx.x);
    if (row >= N) return;
    const int lane     = int(threadIdx.x);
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

        for (int ks = 0; ks < n_k1024; ++ks) {
            uint4   wu_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint8_t su_nxt = 0u;
            if (ks + 1 < n_k1024) {
                wu_nxt = load_u4_opt<NT_LOAD>(w_u4 + (ks + 1) * 64 + lane);
                su_nxt = load_u8_opt<NT_LOAD>(s_row + (ks + 1) * 32 + blk_lane);
            }
            const float sc = ue8m0_to_f32_exact(su);

            Fp16x2 we0, wo0, we1, wo1, we2, wo2, we3, wo3;
            unpack4_fp8_exact_evenodd(wu.x, we0, wo0);
            unpack4_fp8_exact_evenodd(wu.y, we1, wo1);
            unpack4_fp8_exact_evenodd(wu.z, we2, wo2);
            unpack4_fp8_exact_evenodd(wu.w, we3, wo3);

            const int col0 = ks * 1024 + lane * 16;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const uint4* xp = reinterpret_cast<const uint4*>(A_bf16 + int64_t(m) * K + col0);
                const uint4 x0 = xp[0], x1 = xp[1];
                Fp16x2 xe0 = bf16_pair_lo_fp16x2_sat(x0.x, x0.y);
                Fp16x2 xo0 = bf16_pair_hi_fp16x2_sat(x0.x, x0.y);
                Fp16x2 xe1 = bf16_pair_lo_fp16x2_sat(x0.z, x0.w);
                Fp16x2 xo1 = bf16_pair_hi_fp16x2_sat(x0.z, x0.w);
                Fp16x2 xe2 = bf16_pair_lo_fp16x2_sat(x1.x, x1.y);
                Fp16x2 xo2 = bf16_pair_hi_fp16x2_sat(x1.x, x1.y);
                Fp16x2 xe3 = bf16_pair_lo_fp16x2_sat(x1.z, x1.w);
                Fp16x2 xo3 = bf16_pair_hi_fp16x2_sat(x1.z, x1.w);

                float d = __builtin_amdgcn_fdot2(xe0, we0, 0.0f, false);
                d = __builtin_amdgcn_fdot2(xo0, wo0, d, false);
                d = __builtin_amdgcn_fdot2(xe1, we1, d, false);
                d = __builtin_amdgcn_fdot2(xo1, wo1, d, false);
                d = __builtin_amdgcn_fdot2(xe2, we2, d, false);
                d = __builtin_amdgcn_fdot2(xo2, wo2, d, false);
                d = __builtin_amdgcn_fdot2(xe3, we3, d, false);
                d = __builtin_amdgcn_fdot2(xo3, wo3, d, false);
                acc[m] = fmaf(d, sc, acc[m]);
            }
            wu = wu_nxt;
            su = su_nxt;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        const float sum = wave64_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(m) * N + row] =
                    FUSE_RELU2 ? clamped_relu2_dense_f32(sum, clamp_scale, inv_scale) : sum;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + row] =
                    FUSE_RELU2 ? clamped_relu2_dense_f32_to_bf16(sum, clamp_scale, inv_scale)
                               : f32_to_bf16_rne(sum);
            }
        }
    }
}

// Path M2 (K % 128 == 0, M <= 4): 4 waves/CTA, 16 lanes/row * 8B = 128B cachelines, 0 LDS!
template <int M_FIXED, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void mxfp8_gemv_k128_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int rgrp  = lane >> 4;
    const int klane = lane & 15;
    const int row   = int(blockIdx.x) * 16 + wave * 4 + rgrp;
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

        for (int k128 = 0; k128 < n_k128; ++k128) {
            uint2   wu_nxt = make_uint2(0u, 0u);
            uint8_t su_nxt = 0u;
            if (k128 + 1 < n_k128) {
                wu_nxt = load_u2_opt<NT_LOAD>(w_u2 + (k128 + 1) * 16 + klane);
                su_nxt = load_u8_opt<NT_LOAD>(s_row + (k128 + 1) * 4 + blk_in_128);
            }
            const float sc = ue8m0_to_f32_exact(su);

            Fp16x2 we0, wo0, we1, wo1;
            unpack4_fp8_exact_evenodd(wu.x, we0, wo0);
            unpack4_fp8_exact_evenodd(wu.y, we1, wo1);

            const int col0 = k128 * 128 + klane * 8;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(A_bf16 + int64_t(m) * K + col0);
                Fp16x2 xe0 = bf16_pair_lo_fp16x2_sat(xraw.x, xraw.y);
                Fp16x2 xo0 = bf16_pair_hi_fp16x2_sat(xraw.x, xraw.y);
                Fp16x2 xe1 = bf16_pair_lo_fp16x2_sat(xraw.z, xraw.w);
                Fp16x2 xo1 = bf16_pair_hi_fp16x2_sat(xraw.z, xraw.w);
                float d = __builtin_amdgcn_fdot2(xe0, we0, 0.0f, false);
                d = __builtin_amdgcn_fdot2(xo0, wo0, d, false);
                d = __builtin_amdgcn_fdot2(xe1, we1, d, false);
                d = __builtin_amdgcn_fdot2(xo1, wo1, d, false);
                acc[m] = fmaf(d, sc, acc[m]);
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
                    FUSE_RELU2 ? clamped_relu2_dense_f32(sum, clamp_scale, inv_scale) : sum;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + row] =
                    FUSE_RELU2 ? clamped_relu2_dense_f32_to_bf16(sum, clamp_scale, inv_scale)
                               : f32_to_bf16_rne(sum);
            }
        }
    }
}

// Path M2.5 (Phase 2.5 Turbo: M in [5..32], K % (SPLIT_K*128) == 0):
// Zero-s_x-LDS Software-Pipelined Split-K MXFP8 MFMA (SPLIT_K in {2, 4, 8})
// 128B full-cacheline NT loads, 0 __syncthreads() in K-loop, 62 VGPRs, 0 spills!
template <int SPLIT_K, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(SPLIT_K * 64, (SPLIT_K <= 4) ? 4 : 2)
void mxfp8_mfma_k128_splitk_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    const int m_base = int(blockIdx.x) * 16;
    const int n_base = int(blockIdx.y) * 16;
    if (m_base >= M || n_base >= N) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int lcol = lane & 15;
    const int lgrp = lane >> 4;
    const int wr8  = lane >> 3;
    const int wc8  = lane & 7;

    // 34 dwords = 2 mod 32 banks (8B aligned!) -> 0 read AND 0 write bank conflicts on s_w!
    alignas(16) __shared__ uint32_t s_w[SPLIT_K][16][34];

    const int n_k128   = K >> 7;
    const int n_blk    = K >> 5;
    const int st_per_w = n_k128 / SPLIT_K;
    const int st_start = wave * st_per_w;
    const int st_end   = (wave == SPLIT_K - 1) ? n_k128 : (st_start + st_per_w);

    const int mr_a = m_base + lcol;
    const uint16_t* a_row = (mr_a < M) ? (A_bf16 + int64_t(mr_a) * K + lgrp * 4) : nullptr;
    const int wg0 = n_base + wr8, wg1 = wg0 + 8;
    const int n_out = n_base + lcol;
    const uint8_t* s_row = (n_out < N) ? (W_scale + int64_t(n_out) * n_blk) : nullptr;

    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

    if (st_start < st_end) {
        const int k0_init = st_start << 7;
        uint4 w0_c = (wg0 < N) ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(wg0) * K + k0_init + wc8 * 16))
                               : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_c = (wg1 < N) ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(wg1) * K + k0_init + wc8 * 16))
                               : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sc4_c = (s_row != nullptr) ? load_sc4_opt<NT_LOAD>(s_row + (st_start << 2)) : 0u;
        store_u4_as_u2_lds(&s_w[wave][wr8][wc8 * 4],     w0_c);
        store_u4_as_u2_lds(&s_w[wave][wr8 + 8][wc8 * 4], w1_c);

        for (int st = st_start; st < st_end; ++st) {
            uint4 w0_n = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_n = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sc4_n = 0u;
            if (st + 1 < st_end) {
                const int kn = (st + 1) << 7;
                w0_n  = (wg0 < N) ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(wg0) * K + kn + wc8 * 16))
                                  : make_uint4(0u, 0u, 0u, 0u);
                w1_n  = (wg1 < N) ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(wg1) * K + kn + wc8 * 16))
                                  : make_uint4(0u, 0u, 0u, 0u);
                sc4_n = (s_row != nullptr) ? load_sc4_opt<NT_LOAD>(s_row + ((st + 1) << 2)) : 0u;
            }

            const int kc = st << 7;
            __builtin_amdgcn_wave_barrier();
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint32_t* w32 = &s_w[wave][lcol][sb * 8];
                Fp16x2 we0, wo0, we1, wo1;
                unpack4_fp8_exact_evenodd(w32[lgrp],     we0, wo0);
                unpack4_fp8_exact_evenodd(w32[4 + lgrp], we1, wo1);
                const uint2 b0u = make_uint2(__builtin_bit_cast(uint32_t, we0), __builtin_bit_cast(uint32_t, wo0));
                const uint2 b1u = make_uint2(__builtin_bit_cast(uint32_t, we1), __builtin_bit_cast(uint32_t, wo1));
                const Fp16x4 b0 = __builtin_bit_cast(Fp16x4, b0u);
                const Fp16x4 b1 = __builtin_bit_cast(Fp16x4, b1u);

                Fp16x4 a0 = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f};
                Fp16x4 a1 = {(_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f, (_Float16)0.0f};
                if (a_row != nullptr) {
                    const uint2 av0 = *reinterpret_cast<const uint2*>(a_row + kc + sb * 32 + 0);
                    const uint2 av1 = *reinterpret_cast<const uint2*>(a_row + kc + sb * 32 + 16);
                    const Fp16x2 a0e = bf16_pair_lo_fp16x2_sat(av0.x, av0.y);
                    const Fp16x2 a0o = bf16_pair_hi_fp16x2_sat(av0.x, av0.y);
                    const Fp16x2 a1e = bf16_pair_lo_fp16x2_sat(av1.x, av1.y);
                    const Fp16x2 a1o = bf16_pair_hi_fp16x2_sat(av1.x, av1.y);
                    const uint2 a0u = make_uint2(__builtin_bit_cast(uint32_t, a0e), __builtin_bit_cast(uint32_t, a0o));
                    const uint2 a1u = make_uint2(__builtin_bit_cast(uint32_t, a1e), __builtin_bit_cast(uint32_t, a1o));
                    a0 = __builtin_bit_cast(Fp16x4, a0u);
                    a1 = __builtin_bit_cast(Fp16x4, a1u);
                }

                Float4 blk_acc = {0.0f, 0.0f, 0.0f, 0.0f};
                blk_acc = mfma_fp16_k32(a0, a1, b0, b1, blk_acc);

                const float sc = ue8m0_to_f32_exact(static_cast<uint8_t>((sc4_c >> (sb * 8)) & 0xFFu));
                acc = __builtin_elementwise_fma(blk_acc, Float4{sc, sc, sc, sc}, acc);
            }

            if (st + 1 < st_end) {
                __builtin_amdgcn_wave_barrier();
                store_u4_as_u2_lds(&s_w[wave][wr8][wc8 * 4],     w0_n);
                store_u4_as_u2_lds(&s_w[wave][wr8 + 8][wc8 * 4], w1_n);
                sc4_c = sc4_n;
            }
        }
    }

    __syncthreads();
    float4* s_red = reinterpret_cast<float4*>(&s_w[0][0][0]);
    s_red[wave * 64 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();

    if (wave == 0 && n_out < N) {
        float4 tot = s_red[lane];
        #pragma unroll
        for (int w = 1; w < SPLIT_K; ++w) {
            float4 pw = s_red[w * 64 + lane];
            tot.x += pw.x; tot.y += pw.y; tot.z += pw.z; tot.w += pw.w;
        }
        const int m0 = m_base + lgrp * 4;
        auto store_one = [&](int r, float val) {
            if (r >= M) return;
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(r) * N + n_out] =
                    FUSE_RELU2 ? clamped_relu2_dense_f32(val, clamp_scale, inv_scale) : val;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(r) * N + n_out] =
                    FUSE_RELU2 ? clamped_relu2_dense_f32_to_bf16(val, clamp_scale, inv_scale)
                               : f32_to_bf16_rne(val);
            }
        };
        store_one(m0 + 0, tot.x);
        store_one(m0 + 1, tot.y);
        store_one(m0 + 2, tot.z);
        store_one(m0 + 3, tot.w);
    }
}

// Path M3 (any K % 32 == 0): 1-Wave v_mfma_f32_16x16x16f16 MXFP8 GEMM!
template <int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(64, 4)
void mxfp8_mfma_1w_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    const int lane   = int(threadIdx.x);
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int wr     = lane >> 2;
    const int wc     = lane & 3;
    const int m_base = int(blockIdx.x) * 16;
    const int n_base = int(blockIdx.y) * 16;
    const int n_blk  = K >> 5;

    alignas(8) __shared__ Fp16x2   s_x[16][34];
    alignas(8) __shared__ uint32_t s_w[16][18]; // 18 dwords = 2 mod 32 banks -> 0 read/write bank conflicts!
    __shared__ uint8_t s_s[16][2];

    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_row = n_base + wr;

    for (int kb = 0; kb < n_blk; kb += 2) {
        const int k0 = kb * 32;
        const int mr = m_base + wr;
        const int kc = k0 + wc * 16;
        uint2* sx_dst = reinterpret_cast<uint2*>(&s_x[wr][wc * 8]);
        if (mr < M && kc < K) {
            const uint4* xp = reinterpret_cast<const uint4*>(A_bf16 + int64_t(mr) * K + kc);
            const uint4 x0 = xp[0], x1 = xp[1];
            const Fp16x2 f0 = bf16_pair_lo_fp16x2_sat(x0.x, x0.y), f1 = bf16_pair_hi_fp16x2_sat(x0.x, x0.y);
            const Fp16x2 f2 = bf16_pair_lo_fp16x2_sat(x0.z, x0.w), f3 = bf16_pair_hi_fp16x2_sat(x0.z, x0.w);
            const Fp16x2 f4 = bf16_pair_lo_fp16x2_sat(x1.x, x1.y), f5 = bf16_pair_hi_fp16x2_sat(x1.x, x1.y);
            const Fp16x2 f6 = bf16_pair_lo_fp16x2_sat(x1.z, x1.w), f7 = bf16_pair_hi_fp16x2_sat(x1.z, x1.w);
            sx_dst[0] = make_uint2(__builtin_bit_cast(uint32_t, f0), __builtin_bit_cast(uint32_t, f1));
            sx_dst[1] = make_uint2(__builtin_bit_cast(uint32_t, f2), __builtin_bit_cast(uint32_t, f3));
            sx_dst[2] = make_uint2(__builtin_bit_cast(uint32_t, f4), __builtin_bit_cast(uint32_t, f5));
            sx_dst[3] = make_uint2(__builtin_bit_cast(uint32_t, f6), __builtin_bit_cast(uint32_t, f7));
        } else {
            sx_dst[0] = make_uint2(0u, 0u); sx_dst[1] = make_uint2(0u, 0u);
            sx_dst[2] = make_uint2(0u, 0u); sx_dst[3] = make_uint2(0u, 0u);
        }

        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (n_row < N && kc < K) {
            wv = load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(n_row) * K + kc));
        }
        store_u4_as_u2_lds(&s_w[wr][wc * 4], wv);
        if (wc < 2) {
            s_s[wr][wc] = (n_row < N && (kb + wc) < n_blk)
                ? load_u8_opt<NT_LOAD>(W_scale + int64_t(n_row) * n_blk + kb + wc)
                : 0u;
        }
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            if (kb + sb >= n_blk) break;
            const uint32_t* w32 = &s_w[lcol][sb * 8];
            Fp16x2 we0, wo0, we1, wo1;
            unpack4_fp8_exact_evenodd(w32[lgrp],     we0, wo0);
            unpack4_fp8_exact_evenodd(w32[4 + lgrp], we1, wo1);

            const uint2 b0u = make_uint2(__builtin_bit_cast(uint32_t, we0), __builtin_bit_cast(uint32_t, wo0));
            const uint2 b1u = make_uint2(__builtin_bit_cast(uint32_t, we1), __builtin_bit_cast(uint32_t, wo1));
            const Fp16x4 b0 = __builtin_bit_cast(Fp16x4, b0u);
            const Fp16x4 b1 = __builtin_bit_cast(Fp16x4, b1u);

            const int xi0 = sb * 16 + lgrp * 2;
            const int xi1 = xi0 + 8;
            const uint2 a0u = *reinterpret_cast<const uint2*>(&s_x[lcol][xi0]);
            const uint2 a1u = *reinterpret_cast<const uint2*>(&s_x[lcol][xi1]);
            const Fp16x4 a0 = __builtin_bit_cast(Fp16x4, a0u);
            const Fp16x4 a1 = __builtin_bit_cast(Fp16x4, a1u);

            Float4 blk_acc = {0.0f, 0.0f, 0.0f, 0.0f};
            blk_acc = mfma_fp16_k32(a0, a1, b0, b1, blk_acc);
            const float sc = ue8m0_to_f32_exact(s_s[lcol][sb]);
            acc = __builtin_elementwise_fma(blk_acc, Float4{sc, sc, sc, sc}, acc);
        }
        __builtin_amdgcn_wave_barrier();
    }

    const int col = n_base + lcol;
    if (col >= N) return;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = m_base + lgrp * 4 + i;
        if (row < M) {
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(row) * N + col] =
                    FUSE_RELU2 ? clamped_relu2_dense_f32(acc[i], clamp_scale, inv_scale) : acc[i];
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(row) * N + col] =
                    FUSE_RELU2 ? clamped_relu2_dense_f32_to_bf16(acc[i], clamp_scale, inv_scale)
                               : f32_to_bf16_rne(acc[i]);
            }
        }
    }
}

// Path M4 (M >= 17 && K % 128 == 0 && N >= 64): Software-Pipelined Double-Buffered 4-Wave BK=128 MXFP8 MFMA!
// Supports TILE_M in {16, 32} (TILE_M=32 cuts W HBM traffic 2x for M>=17!), 1 __syncthreads()/K128, 0 spills!
template <int TILE_M, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(256, (TILE_M == 16) ? 3 : 2)
void mxfp8_mfma_4w_bk128_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M in {16, 32}");
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int wr8    = lane >> 3;
    const int wc8    = lane & 7;
    const int xr     = tid >> 4;
    const int x8     = tid & 15;
    const int m_base = int(blockIdx.x) * TILE_M;
    const int n_wave = int(blockIdx.y) * 64 + wave * 16;
    const int n_k128 = K >> 7;
    const int n_blk  = K >> 5;

    // Bank-conflict-free strides: 66 dwords (2 mod 32) on s_x, 34 dwords (2 mod 32) on s_w!
    // Total: 16.75 KiB (TILE_M=16 -> 3 CTAs/CU!) / 25.0 KiB (TILE_M=32 -> 2 CTAs/CU!).
    alignas(8) __shared__ Fp16x2   s_x[2][TILE_M][66];
    alignas(8) __shared__ uint32_t s_w[4][16][34];

    const int mr0 = m_base + xr;
    [[maybe_unused]] const int mr1 = m_base + 16 + xr;
    const int ng0 = n_wave + wr8;
    const int ng1 = ng0 + 8;
    const int n_out = n_wave + lcol;
    const bool n_out_valid = (n_out < N);
    const uint8_t* s_row_out = n_out_valid ? (W_scale + int64_t(n_out) * n_blk) : nullptr;

    auto load_x_row = [&](int buf, int row_lds, int mr, int k0) {
        uint2* dst = reinterpret_cast<uint2*>(&s_x[buf][row_lds][x8 * 4]);
        if (mr < M) {
            const uint4 xv = *reinterpret_cast<const uint4*>(A_bf16 + int64_t(mr) * K + k0 + x8 * 8);
            const Fp16x2 f0 = bf16_pair_lo_fp16x2_sat(xv.x, xv.y);
            const Fp16x2 f1 = bf16_pair_hi_fp16x2_sat(xv.x, xv.y);
            const Fp16x2 f2 = bf16_pair_lo_fp16x2_sat(xv.z, xv.w);
            const Fp16x2 f3 = bf16_pair_hi_fp16x2_sat(xv.z, xv.w);
            dst[0] = make_uint2(__builtin_bit_cast(uint32_t, f0), __builtin_bit_cast(uint32_t, f1));
            dst[1] = make_uint2(__builtin_bit_cast(uint32_t, f2), __builtin_bit_cast(uint32_t, f3));
        } else {
            dst[0] = make_uint2(0u, 0u);
            dst[1] = make_uint2(0u, 0u);
        }
    };

    Float4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] Float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

    if (n_k128 > 0) {
        load_x_row(0, xr, mr0, 0);
        if constexpr (TILE_M == 32) load_x_row(0, 16 + xr, mr1, 0);
        uint4 w0_c = (ng0 < N) ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(ng0) * K + wc8 * 16))
                               : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_c = (ng1 < N) ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(ng1) * K + wc8 * 16))
                               : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sc4_c = n_out_valid ? load_sc4_opt<NT_LOAD>(s_row_out) : 0u;
        store_u4_as_u2_lds(&s_w[wave][wr8][wc8 * 4],     w0_c);
        store_u4_as_u2_lds(&s_w[wave][wr8 + 8][wc8 * 4], w1_c);
        __syncthreads();

        int cur = 0;
        for (int st = 0; st < n_k128; ++st) {
            const int nxt = cur ^ 1;
            uint4 w0_n = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_n = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sc4_n = 0u;
            if (st + 1 < n_k128) {
                const int kn = (st + 1) << 7;
                w0_n  = (ng0 < N) ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(ng0) * K + kn + wc8 * 16))
                                  : make_uint4(0u, 0u, 0u, 0u);
                w1_n  = (ng1 < N) ? load_u4_opt<NT_LOAD>(reinterpret_cast<const uint4*>(W_fp8 + int64_t(ng1) * K + kn + wc8 * 16))
                                  : make_uint4(0u, 0u, 0u, 0u);
                sc4_n = n_out_valid ? load_sc4_opt<NT_LOAD>(s_row_out + ((st + 1) << 2)) : 0u;
                load_x_row(nxt, xr, mr0, kn);
                if constexpr (TILE_M == 32) load_x_row(nxt, 16 + xr, mr1, kn);
            }

            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint32_t* w32 = &s_w[wave][lcol][sb * 8];
                Fp16x2 we0, wo0, we1, wo1;
                unpack4_fp8_exact_evenodd(w32[lgrp],     we0, wo0);
                unpack4_fp8_exact_evenodd(w32[4 + lgrp], we1, wo1);
                const uint2 b0u = make_uint2(__builtin_bit_cast(uint32_t, we0), __builtin_bit_cast(uint32_t, wo0));
                const uint2 b1u = make_uint2(__builtin_bit_cast(uint32_t, we1), __builtin_bit_cast(uint32_t, wo1));
                const Fp16x4 b0 = __builtin_bit_cast(Fp16x4, b0u);
                const Fp16x4 b1 = __builtin_bit_cast(Fp16x4, b1u);

                const int xi0 = sb * 16 + lgrp * 2;
                const int xi1 = xi0 + 8;
                const uint2 a00u = *reinterpret_cast<const uint2*>(&s_x[cur][lcol][xi0]);
                const uint2 a01u = *reinterpret_cast<const uint2*>(&s_x[cur][lcol][xi1]);
                Float4 blk0 = {0.0f, 0.0f, 0.0f, 0.0f};
                blk0 = mfma_fp16_k32(__builtin_bit_cast(Fp16x4, a00u), __builtin_bit_cast(Fp16x4, a01u), b0, b1, blk0);

                const float sc = ue8m0_to_f32_exact(static_cast<uint8_t>((sc4_c >> (sb * 8)) & 0xFFu));
                const Float4 sc4 = {sc, sc, sc, sc};
                acc0 = __builtin_elementwise_fma(blk0, sc4, acc0);

                if constexpr (TILE_M == 32) {
                    const uint2 a10u = *reinterpret_cast<const uint2*>(&s_x[cur][16 + lcol][xi0]);
                    const uint2 a11u = *reinterpret_cast<const uint2*>(&s_x[cur][16 + lcol][xi1]);
                    Float4 blk1 = {0.0f, 0.0f, 0.0f, 0.0f};
                    blk1 = mfma_fp16_k32(__builtin_bit_cast(Fp16x4, a10u), __builtin_bit_cast(Fp16x4, a11u), b0, b1, blk1);
                    acc1 = __builtin_elementwise_fma(blk1, sc4, acc1);
                }
            }

            if (st + 1 < n_k128) {
                store_u4_as_u2_lds(&s_w[wave][wr8][wc8 * 4],     w0_n);
                store_u4_as_u2_lds(&s_w[wave][wr8 + 8][wc8 * 4], w1_n);
                sc4_c = sc4_n;
                __syncthreads();
            }
            cur = nxt;
        }
    }

    if (!n_out_valid) return;
    auto store_one = [&](int row, float val) {
        if (row >= M) return;
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(C_out)[int64_t(row) * N + n_out] =
                FUSE_RELU2 ? clamped_relu2_dense_f32(val, clamp_scale, inv_scale) : val;
        } else {
            reinterpret_cast<uint16_t*>(C_out)[int64_t(row) * N + n_out] =
                FUSE_RELU2 ? clamped_relu2_dense_f32_to_bf16(val, clamp_scale, inv_scale)
                           : f32_to_bf16_rne(val);
        }
    };
    #pragma unroll
    for (int i = 0; i < 4; ++i) store_one(m_base + lgrp * 4 + i, acc0[i]);
    if constexpr (TILE_M == 32) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) store_one(m_base + 16 + lgrp * 4 + i, acc1[i]);
    }
}

// Generic scalar fallback for arbitrary K % 32 != 0
template <int OUT_F32, int FUSE_RELU2>
__global__ __launch_bounds__(64)
void mxfp8_generic_fallback_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t M, int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    const int lane = int(threadIdx.x);
    const int32_t n_blk = (K + 31) >> 5;
    const int64_t total = int64_t(M) * int64_t(N);
    for (int64_t idx = int64_t(blockIdx.x); idx < total; idx += int64_t(gridDim.x)) {
        const int row = int(idx / N);
        const int col = int(idx - int64_t(row) * N);
        const uint16_t* a_row = A_bf16  + int64_t(row) * K;
        const uint8_t*  w_row = W_fp8   + int64_t(col) * K;
        const uint8_t*  s_row = W_scale + int64_t(col) * n_blk;

        float acc = 0.0f;
        for (int k = lane; k < K; k += 64) {
            const float a  = bf16_to_f32(a_row[k]);
            const float w  = fp8_e4m3fn_to_f32_exact(w_row[k]);
            const float sc = ue8m0_to_f32_exact(s_row[k >> 5]);
            acc = fmaf(a, w * sc, acc);
        }
        const float sum = wave64_reduce_sum(acc);
        if (lane == 0) {
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(C_out)[int64_t(row) * N + col] =
                    FUSE_RELU2 ? clamped_relu2_dense_f32(sum, clamp_scale, inv_scale) : sum;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(row) * N + col] =
                    FUSE_RELU2 ? clamped_relu2_dense_f32_to_bf16(sum, clamp_scale, inv_scale)
                               : f32_to_bf16_rne(sum);
            }
        }
    }
}

// ============================================================================
// 2. Dequantize MXFP8 (E4M3FN + UE8M0) -> BF16 [N, K]
//    Vectorized uint4 (16B = 16 FP8 weights sharing 1 UE8M0 scale!) -> 2x uint4 BF16,
//    ZERO 64-bit integer div, 4x fewer scale loads, branchless v_pk_mul_f32 + v_perm_b32!
// ============================================================================
__device__ __forceinline__ float fp8_e4m3fn_raw_f32(uint32_t b) {
    const uint32_t mag  = b & 0x7Fu;
    const uint32_t bits = (mag == 0x7Fu) ? 0x7FC00000u : (((b & 0x80u) << 24) | (mag << 20));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ uint2 dequant_fp8x4_u32_to_bf16x4(
    uint32_t w32, Float2 sc_comb, Float2 sc_hi, bool fast_scale
) {
    Float2 p0 = {fp8_e4m3fn_raw_f32(w32 & 0xFFu),         fp8_e4m3fn_raw_f32((w32 >> 8) & 0xFFu)};
    Float2 p1 = {fp8_e4m3fn_raw_f32((w32 >> 16) & 0xFFu), fp8_e4m3fn_raw_f32(w32 >> 24)};
    if (fast_scale) {
        p0 = p0 * sc_comb;
        p1 = p1 * sc_comb;
    } else {
        const Float2 kTwoPow120 = {1.3292279957849158729038070602803e36f,
                                   1.3292279957849158729038070602803e36f};
        p0 = (p0 * kTwoPow120) * sc_hi;
        p1 = (p1 * kTwoPow120) * sc_hi;
    }
    return make_uint2(f32x2_to_bf16x2_perm_rne(p0), f32x2_to_bf16x2_perm_rne(p1));
}

__device__ __forceinline__ void dequant_mxfp8_u4_chunk(
    const uint4*   __restrict__ w_u4_row,
    const uint8_t* __restrict__ s_row,
    uint4*         __restrict__ out_u4_row,
    int32_t c
) {
    const uint4   wv = nt_load_u4(w_u4_row + c);
    const uint8_t s  = s_row[c >> 1];
    // For s <= 134, 2^120 * 2^(s - 127) = 2^(s - 7) is an exact normal FP32 power of 2 -> single v_pk_mul_f32!
    const bool   fast_sc = (s <= 134u);
    const float  sc_c    = fast_sc ? __builtin_bit_cast(float, static_cast<uint32_t>(s + 120u) << 23) : 0.0f;
    const float  sc_h    = fast_sc ? 0.0f : ue8m0_to_f32_exact(s);
    const Float2 sc_comb = {sc_c, sc_c};
    const Float2 sc_hi   = {sc_h, sc_h};

    const uint2 o0 = dequant_fp8x4_u32_to_bf16x4(wv.x, sc_comb, sc_hi, fast_sc);
    const uint2 o1 = dequant_fp8x4_u32_to_bf16x4(wv.y, sc_comb, sc_hi, fast_sc);
    const uint2 o2 = dequant_fp8x4_u32_to_bf16x4(wv.z, sc_comb, sc_hi, fast_sc);
    const uint2 o3 = dequant_fp8x4_u32_to_bf16x4(wv.w, sc_comb, sc_hi, fast_sc);

    out_u4_row[c * 2 + 0] = make_uint4(o0.x, o0.y, o1.x, o1.y);
    out_u4_row[c * 2 + 1] = make_uint4(o2.x, o2.y, o3.x, o3.y);
}

// Fast 16B-vectorized uint4 path for K >= 4096 (k16 >= 256): 1+ CTAs per row, ZERO division!
__global__ __launch_bounds__(256, 4)
void dequant_mxfp8_to_bf16_u4_largek_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ scale_e8m0,
    uint16_t*      __restrict__ out_bf16,
    int32_t N, int32_t K, int32_t scale_is_block2d
) {
    const int32_t n = static_cast<int32_t>(blockIdx.x);
    if (n >= N) return;
    const int32_t k16      = K >> 4;
    const int32_t kb_total = (K + 31) >> 5;
    const int32_t s_row_id = scale_is_block2d ? (n >> 5) : n;

    const uint4*   w_u4   = reinterpret_cast<const uint4*>(w_fp8 + int64_t(n) * K);
    const uint8_t* s_row  = scale_e8m0 + int64_t(s_row_id) * kb_total;
    uint4*         out_u4 = reinterpret_cast<uint4*>(out_bf16 + int64_t(n) * K);

    const int32_t stride = static_cast<int32_t>(gridDim.y) * 256;
    for (int32_t c = static_cast<int32_t>(blockIdx.y) * 256 + static_cast<int32_t>(threadIdx.x);
         c < k16; c += stride) {
        dequant_mxfp8_u4_chunk(w_u4, s_row, out_u4, c);
    }
}

// Fast 16B-vectorized uint4 path for K < 4096 (k16 < 256): packs multiple rows per 256-thread CTA, ZERO division!
template <int LOG2_TPR>
__global__ __launch_bounds__(256, 4)
void dequant_mxfp8_to_bf16_u4_smallk_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ scale_e8m0,
    uint16_t*      __restrict__ out_bf16,
    int32_t N, int32_t K, int32_t scale_is_block2d
) {
    constexpr int TPR          = 1 << LOG2_TPR;
    constexpr int ROWS_PER_CTA = 256 / TPR;
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t n = static_cast<int32_t>(blockIdx.x) * ROWS_PER_CTA + (tid >> LOG2_TPR);
    const int32_t c = tid & (TPR - 1);
    const int32_t k16 = K >> 4;
    if (n >= N || c >= k16) return;

    const int32_t kb_total = (K + 31) >> 5;
    const int32_t s_row_id = scale_is_block2d ? (n >> 5) : n;
    const uint4*   w_u4    = reinterpret_cast<const uint4*>(w_fp8 + int64_t(n) * K);
    const uint8_t* s_row   = scale_e8m0 + int64_t(s_row_id) * kb_total;
    uint4*         out_u4  = reinterpret_cast<uint4*>(out_bf16 + int64_t(n) * K);

    dequant_mxfp8_u4_chunk(w_u4, s_row, out_u4, c);
}

// Generic scalar fallback for arbitrary K % 16 != 0 or unaligned pointers
__global__ __launch_bounds__(256)
void dequant_mxfp8_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ scale_e8m0,
    uint16_t*      __restrict__ out_bf16,
    int32_t N, int32_t K, int32_t scale_is_block2d
) {
    const int32_t kb_total = (K + 31) >> 5;
    const int64_t total  = int64_t(N) * K;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const int32_t n     = int32_t(idx / K);
        const int32_t k     = int32_t(idx - int64_t(n) * K);
        const int32_t kb    = k >> 5;
        const int32_t s_row = scale_is_block2d ? (n >> 5) : n;
        const float   sc    = ue8m0_to_f32_exact(scale_e8m0[int64_t(s_row) * kb_total + kb]);
        out_bf16[idx] = f32_to_bf16_rne(fp8_e4m3fn_to_f32_exact(w_fp8[idx]) * sc);
    }
}

// ============================================================================
// 3. Exact NT=1 MXFP8 Weight Prepacker (matches Level-3 HSACO NT=1 layout)
// ============================================================================
__global__ __launch_bounds__(64)
void prepack_mxfp8_nt1_kernel(
    const uint8_t* __restrict__ w_in,
    const uint8_t* __restrict__ s_in,
    uint2*         __restrict__ w_out,
    uint8_t*       __restrict__ s_out,
    int32_t                     K
) {
    const int32_t kb       = static_cast<int32_t>(blockIdx.x);
    const int32_t ng16     = static_cast<int32_t>(blockIdx.y);
    const int32_t lane     = static_cast<int32_t>(threadIdx.x);
    const int32_t lcol     = lane & 15;
    const int32_t lgrp     = lane >> 4;
    const int32_t kb_total = K >> 5;
    const int32_t n0       = ng16 * 16 + lcol;

    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(
        w_in + int64_t(n0) * K + int64_t(kb) * 32);
    const int64_t blk = int64_t(ng16) * kb_total + kb;
    w_out[blk * 64 + lane] = make_uint2(p0[lgrp], p0[4 + lgrp]);
    if (lgrp == 0) {
        s_out[blk * 16 + lcol] = s_in[int64_t(n0) * kb_total + kb];
    }
}

// ============================================================================
// 4. Lossless Draft-Only MXFP8 LM-Head -> FP32 Local Greedy Argmax
//    (Generalized hidden_size: double-buffered pipelined BK=128 MFMA V3!)
// ============================================================================

template <int T_FIXED, int K_FIXED>
__global__ __launch_bounds__(256, ((((T_FIXED > 0) ? T_FIXED : 4) * K_FIXED) <= 8192) ? 4 : (((((T_FIXED > 0) ? T_FIXED : 4) * K_FIXED) <= 16384) ? 2 : 1))
void lm_head_mxfp8_argmax_small_t_kernel(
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
    const int T     = (T_FIXED > 0) ? T_FIXED : T_arg;
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int rgrp  = lane >> 4;
    const int klane = lane & 15;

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

    const int blk_in_128  = klane >> 2;
    const int stride_rows = int(gridDim.x) * 16;

    for (int rbase = int(blockIdx.x) * 16; rbase < vocab_local; rbase += stride_rows) {
        const int row = rbase + wave * 4 + rgrp;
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

// Double-buffered s_x + Software-Pipelined Draft MXFP8 LM-Head Argmax MFMA V3 (any K % 128 == 0!)
// Supports TILE_M in {16, 32}; cuts __syncthreads() in HALF and overlaps 128B NT loads behind MFMA!
template <int TILE_M>
__global__ __launch_bounds__(256, (TILE_M == 16) ? 3 : 2)
void lm_head_mxfp8_argmax_mfma_v3_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w_fp8,
    const uint8_t*  __restrict__ w_scale,
    uint64_t*       __restrict__ row_best_u64,
    int32_t T,
    int32_t K,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    static_assert(TILE_M == 16 || TILE_M == 32, "TILE_M in {16, 32}");
    const int n_k128 = K >> 7;
    const int n_blk  = K >> 5;

    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int wr8    = lane >> 3;
    const int wc8    = lane & 7;
    const int xr     = tid >> 4;
    const int x8     = tid & 15;
    const int m_base = int(blockIdx.x) * TILE_M;
    const int v_wave = int(blockIdx.y) * 64 + wave * 16;

    // Bank-conflict-free 66/34-dword strides -> 16.75 KiB (TILE_M=16 -> 3 CTAs/CU!) / 25.0 KiB (TILE_M=32 -> 2 CTAs/CU!)
    alignas(8) __shared__ union {
        struct {
            Fp16x2   x[2][TILE_M][66]; // 8.25 KiB (16) / 16.5 KiB (32) double-buffered
            uint32_t w[4][16][34];     // 8.5 KiB wave-private (0 read & 0 write bank conflicts!)
        } g;
        uint64_t best[4][TILE_M];
    } smem;

    const int mr0 = m_base + xr;
    [[maybe_unused]] const int mr1 = m_base + 16 + xr;
    const int vg0 = v_wave + wr8;
    const int vg1 = vg0 + 8;
    const int v_out = v_wave + lcol;
    const bool v_out_valid = (v_out < vocab_local);
    const uint8_t* s_row = v_out_valid ? (w_scale + int64_t(v_out) * n_blk) : nullptr;

    auto load_x_row = [&](int buf, int row_lds, int mr, int k0) {
        uint2* dst = reinterpret_cast<uint2*>(&smem.g.x[buf][row_lds][x8 * 4]);
        if (mr < T) {
            const uint4 xv = *reinterpret_cast<const uint4*>(x_bf16 + int64_t(mr) * K + k0 + x8 * 8);
            const Fp16x2 f0 = bf16_pair_lo_fp16x2_sat(xv.x, xv.y);
            const Fp16x2 f1 = bf16_pair_hi_fp16x2_sat(xv.x, xv.y);
            const Fp16x2 f2 = bf16_pair_lo_fp16x2_sat(xv.z, xv.w);
            const Fp16x2 f3 = bf16_pair_hi_fp16x2_sat(xv.z, xv.w);
            dst[0] = make_uint2(__builtin_bit_cast(uint32_t, f0), __builtin_bit_cast(uint32_t, f1));
            dst[1] = make_uint2(__builtin_bit_cast(uint32_t, f2), __builtin_bit_cast(uint32_t, f3));
        } else {
            dst[0] = make_uint2(0u, 0u);
            dst[1] = make_uint2(0u, 0u);
        }
    };

    Float4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    [[maybe_unused]] Float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};

    if (n_k128 > 0) {
        load_x_row(0, xr, mr0, 0);
        if constexpr (TILE_M == 32) load_x_row(0, 16 + xr, mr1, 0);
        uint4 w0_c = (vg0 < vocab_local) ? nt_load_u4(reinterpret_cast<const uint4*>(w_fp8 + int64_t(vg0) * K + wc8 * 16))
                                         : make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_c = (vg1 < vocab_local) ? nt_load_u4(reinterpret_cast<const uint4*>(w_fp8 + int64_t(vg1) * K + wc8 * 16))
                                         : make_uint4(0u, 0u, 0u, 0u);
        uint32_t sc4_c = (s_row != nullptr) ? load_sc4_opt<1>(s_row) : 0u;
        store_u4_as_u2_lds(&smem.g.w[wave][wr8][wc8 * 4],     w0_c);
        store_u4_as_u2_lds(&smem.g.w[wave][wr8 + 8][wc8 * 4], w1_c);
        __syncthreads();

        int cur = 0;
        for (int st = 0; st < n_k128; ++st) {
            const int nxt = cur ^ 1;
            uint4 w0_n = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_n = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sc4_n = 0u;
            if (st + 1 < n_k128) {
                const int kn = (st + 1) << 7;
                w0_n  = (vg0 < vocab_local) ? nt_load_u4(reinterpret_cast<const uint4*>(w_fp8 + int64_t(vg0) * K + kn + wc8 * 16))
                                            : make_uint4(0u, 0u, 0u, 0u);
                w1_n  = (vg1 < vocab_local) ? nt_load_u4(reinterpret_cast<const uint4*>(w_fp8 + int64_t(vg1) * K + kn + wc8 * 16))
                                            : make_uint4(0u, 0u, 0u, 0u);
                sc4_n = (s_row != nullptr) ? load_sc4_opt<1>(s_row + ((st + 1) << 2)) : 0u;
                load_x_row(nxt, xr, mr0, kn);
                if constexpr (TILE_M == 32) load_x_row(nxt, 16 + xr, mr1, kn);
            }

            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint32_t* w32 = &smem.g.w[wave][lcol][sb * 8];
                Fp16x2 we0, wo0, we1, wo1;
                unpack4_fp8_exact_evenodd(w32[lgrp],     we0, wo0);
                unpack4_fp8_exact_evenodd(w32[4 + lgrp], we1, wo1);
                const uint2 b0u = make_uint2(__builtin_bit_cast(uint32_t, we0), __builtin_bit_cast(uint32_t, wo0));
                const uint2 b1u = make_uint2(__builtin_bit_cast(uint32_t, we1), __builtin_bit_cast(uint32_t, wo1));
                const Fp16x4 b0 = __builtin_bit_cast(Fp16x4, b0u);
                const Fp16x4 b1 = __builtin_bit_cast(Fp16x4, b1u);

                const int xi0 = sb * 16 + lgrp * 2;
                const int xi1 = xi0 + 8;
                const uint2 a00u = *reinterpret_cast<const uint2*>(&smem.g.x[cur][lcol][xi0]);
                const uint2 a01u = *reinterpret_cast<const uint2*>(&smem.g.x[cur][lcol][xi1]);
                Float4 blk0 = {0.0f, 0.0f, 0.0f, 0.0f};
                blk0 = mfma_fp16_k32(__builtin_bit_cast(Fp16x4, a00u), __builtin_bit_cast(Fp16x4, a01u), b0, b1, blk0);

                const float sc = ue8m0_to_f32_exact(static_cast<uint8_t>((sc4_c >> (sb * 8)) & 0xFFu));
                const Float4 sc4 = {sc, sc, sc, sc};
                acc0 = __builtin_elementwise_fma(blk0, sc4, acc0);

                if constexpr (TILE_M == 32) {
                    const uint2 a10u = *reinterpret_cast<const uint2*>(&smem.g.x[cur][16 + lcol][xi0]);
                    const uint2 a11u = *reinterpret_cast<const uint2*>(&smem.g.x[cur][16 + lcol][xi1]);
                    Float4 blk1 = {0.0f, 0.0f, 0.0f, 0.0f};
                    blk1 = mfma_fp16_k32(__builtin_bit_cast(Fp16x4, a10u), __builtin_bit_cast(Fp16x4, a11u), b0, b1, blk1);
                    acc1 = __builtin_elementwise_fma(blk1, sc4, acc1);
                }
            }

            if (st + 1 < n_k128) {
                store_u4_as_u2_lds(&smem.g.w[wave][wr8][wc8 * 4],     w0_n);
                store_u4_as_u2_lds(&smem.g.w[wave][wr8 + 8][wc8 * 4], w1_n);
                sc4_c = sc4_n;
                __syncthreads();
            }
            cur = nxt;
        }
    }

    __syncthreads();
    const uint32_t g_v = static_cast<uint32_t>(vocab_offset + v_out);
    const int m0 = m_base + lgrp * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + i;
        uint64_t p  = (r < T && v_out_valid) ? pack_logit_id_u64(acc0[i], g_v) : 0ull;
        uint64_t mx = row16_max_u64_dpp(p);
        if (lcol == 0) smem.best[wave][lgrp * 4 + i] = mx;
    }
    if constexpr (TILE_M == 32) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = m0 + 16 + i;
            uint64_t p  = (r < T && v_out_valid) ? pack_logit_id_u64(acc1[i], g_v) : 0ull;
            uint64_t mx = row16_max_u64_dpp(p);
            if (lcol == 0) smem.best[wave][16 + lgrp * 4 + i] = mx;
        }
    }
    __syncthreads();

    if (tid < TILE_M) {
        const int r = m_base + tid;
        if (r < T) {
            uint64_t g = smem.best[0][tid];
            uint64_t b1 = smem.best[1][tid]; if (b1 > g) g = b1;
            uint64_t b2 = smem.best[2][tid]; if (b2 > g) g = b2;
            uint64_t b3 = smem.best[3][tid]; if (b3 > g) g = b3;
            if (g > __hip_atomic_load(row_best_u64 + r, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) {
                atomic_max_u64(row_best_u64 + r, g);
            }
        }
    }
}

// Generic MXFP8 LM-head greedy argmax fallback (arbitrary hidden_size)
__global__ __launch_bounds__(256)
void lm_head_mxfp8_argmax_generic_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w_fp8,
    const uint8_t*  __restrict__ w_scale,
    uint64_t*       __restrict__ row_best_u64,
    int32_t T,
    int32_t K,
    int32_t vocab_local,
    int32_t vocab_offset
) {
    const int tok   = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    if (tok >= T) return;

    const int n_blk = (K + 31) >> 5;
    const uint16_t* x_row = x_bf16 + int64_t(tok) * K;

    __shared__ uint64_t s_best[4];
    uint64_t best = 0ull;
    const int stride = int(gridDim.y) * 4;
    for (int row = int(blockIdx.y) * 4 + wave; row < vocab_local; row += stride) {
        const uint8_t* w_row = w_fp8   + int64_t(row) * K;
        const uint8_t* s_row = w_scale + int64_t(row) * n_blk;
        float acc = 0.0f;
        for (int k = lane; k < K; k += 64) {
            acc = fmaf(bf16_to_f32(x_row[k]),
                       fp8_e4m3fn_to_f32_exact(w_row[k]) * ue8m0_to_f32_exact(s_row[k >> 5]),
                       acc);
        }
        const float logit = wave64_reduce_sum(acc);
        if (lane == 0) {
            const uint64_t cand = pack_logit_id_u64(logit, static_cast<uint32_t>(vocab_offset + row));
            if (cand > best) best = cand;
        }
    }
    if (lane == 0) s_best[wave] = best;
    __syncthreads();
    if (tid == 0) {
        uint64_t g = s_best[0];
        if (s_best[1] > g) g = s_best[1];
        if (s_best[2] > g) g = s_best[2];
        if (s_best[3] > g) g = s_best[3];
        atomic_max_u64(row_best_u64 + tok, g);
    }
}

__device__ __forceinline__ float group8_sum_dpp(float v) {
    int i0 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i0, 0x0B1, 0xF, 0xF, true));
    int i1 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i1, 0x04E, 0xF, 0xF, true));
    int i2 = __builtin_bit_cast(int, v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(i2, 0x141, 0xF, 0xF, true));
    return v;
}

// Path M2b (K % 32 == 0, M <= 4, e.g. DSV4.1 shared_w2 [5120, 288]): 4 waves/CTA, 8 lanes/row, 0 LDS!
template <int M_FIXED, int OUT_F32, int FUSE_RELU2, int NT_LOAD>
__global__ __launch_bounds__(256, 4)
void mxfp8_gemv_k32_kernel(
    const uint16_t* __restrict__ A_bf16,
    const uint8_t*  __restrict__ W_fp8,
    const uint8_t*  __restrict__ W_scale,
    void*           __restrict__ C_out,
    int32_t N, int32_t K,
    float clamp_scale, float inv_scale
) {
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int rgrp  = lane >> 3; // 0..7 (8 rows/wave = 32 rows/CTA)
    const int klane = lane & 7;  // 0..7 (each reads 4 FP8 = 32 elems/block!)
    const int row   = int(blockIdx.x) * 32 + wave * 8 + rgrp;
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

        for (int b = 0; b < n_blk; ++b) {
            uint32_t wu_nxt = 0u;
            uint8_t  su_nxt = 0u;
            if (b + 1 < n_blk) {
                wu_nxt = load_u32_opt<NT_LOAD>(w_u32 + (b + 1) * 8 + klane);
                su_nxt = load_u8_opt<NT_LOAD>(s_row + b + 1);
            }
            const float sc = ue8m0_to_f32_exact(su);
            Fp16x2 we0, wo0;
            unpack4_fp8_exact_evenodd(wu, we0, wo0);

            const int col0 = b * 32 + klane * 4;
            #pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                const uint2 x2 = *reinterpret_cast<const uint2*>(A_bf16 + int64_t(m) * K + col0);
                Fp16x2 xe0 = bf16_pair_lo_fp16x2_sat(x2.x, x2.y);
                Fp16x2 xo0 = bf16_pair_hi_fp16x2_sat(x2.x, x2.y);
                float d = __builtin_amdgcn_fdot2(xe0, we0, 0.0f, false);
                d = __builtin_amdgcn_fdot2(xo0, wo0, d, false);
                acc[m] = fmaf(d, sc, acc[m]);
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
                    FUSE_RELU2 ? clamped_relu2_dense_f32(sum, clamp_scale, inv_scale) : sum;
            } else {
                reinterpret_cast<uint16_t*>(C_out)[int64_t(m) * N + row] =
                    FUSE_RELU2 ? clamped_relu2_dense_f32_to_bf16(sum, clamp_scale, inv_scale)
                               : f32_to_bf16_rne(sum);
            }
        }
    }
}

// ============================================================================
// 5. Host Dispatch Helpers
// ============================================================================

template <int OUT_F32, int FUSE_RELU2, int NT_LOAD>
static void dispatch_mxfp8_small_m_impl(
    const uint16_t* A, const uint8_t* W, const uint8_t* S, void* C,
    int32_t M, int32_t N, int32_t K, float clamp_scale, float inv_scale, hipStream_t stream
) {
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u);
    if (aligned16 && M <= 4 && (K & 1023) == 0 && N >= 256) {
        dim3 grid(N);
        switch (M) {
            case 1: mxfp8_gemv_1w_k1024_kernel<1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 64, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 2: mxfp8_gemv_1w_k1024_kernel<2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 64, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 3: mxfp8_gemv_1w_k1024_kernel<3, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 64, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 4: mxfp8_gemv_1w_k1024_kernel<4, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 64, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            default: break;
        }
    }
    if (aligned16 && M <= 4 && (K & 127) == 0) {
        dim3 grid((N + 15) / 16);
        switch (M) {
            case 1: mxfp8_gemv_k128_kernel<1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 2: mxfp8_gemv_k128_kernel<2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 3: mxfp8_gemv_k128_kernel<3, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 4: mxfp8_gemv_k128_kernel<4, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            default: break;
        }
    }
    if (aligned16 && M <= 4 && (K & 31) == 0) {
        dim3 grid((N + 31) / 32);
        switch (M) {
            case 1: mxfp8_gemv_k32_kernel<1, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 2: mxfp8_gemv_k32_kernel<2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 3: mxfp8_gemv_k32_kernel<3, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            case 4: mxfp8_gemv_k32_kernel<4, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(A, W, S, C, N, K, clamp_scale, inv_scale); return;
            default: break;
        }
    }
    // Software-Pipelined Double-Buffered TILE_M=32 4-Wave BK=128 MFMA (cuts W traffic 2x for M>=17!)
    if (aligned16 && M >= 17 && (K & 127) == 0 && N >= 64) {
        const int32_t n_tiles64 = (N + 63) / 64;
        const int32_t m_tiles32 = (M + 31) / 32;
        if (M > 32 || (n_tiles64 >= 32)) {
            dim3 grid(m_tiles32, n_tiles64);
            mxfp8_mfma_4w_bk128_kernel<32, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
                A, W, S, C, M, N, K, clamp_scale, inv_scale);
            return;
        }
    }
    // Phase 2.5 Zero-s_x-LDS Split-K MFMA (M in [5..32], K % (SPLIT_K*128) == 0):
    // 5x faster than 1w on Shared [768,3072], 3.7x faster on Dense [3072,3072]!
    if (aligned16 && M >= 5 && M <= 32 && (K & 127) == 0) {
        dim3 grid((M + 15) / 16, (N + 15) / 16);
        if (N <= 1024 && (K % 1024) == 0) {
            mxfp8_mfma_k128_splitk_kernel<8, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 512, 0, stream>>>(
                A, W, S, C, M, N, K, clamp_scale, inv_scale);
            return;
        }
        if (N <= 4096 && (K % 512) == 0) {
            mxfp8_mfma_k128_splitk_kernel<4, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
                A, W, S, C, M, N, K, clamp_scale, inv_scale);
            return;
        }
        if ((K % 256) == 0) {
            mxfp8_mfma_k128_splitk_kernel<2, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 128, 0, stream>>>(
                A, W, S, C, M, N, K, clamp_scale, inv_scale);
            return;
        }
    }
    if (aligned16 && M >= 5 && (K & 127) == 0 && N >= 64) {
        dim3 grid((M + 15) / 16, (N + 63) / 64);
        mxfp8_mfma_4w_bk128_kernel<16, OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 256, 0, stream>>>(
            A, W, S, C, M, N, K, clamp_scale, inv_scale);
        return;
    }
    if (aligned16 && (K & 31) == 0) {
        dim3 grid((M + 15) / 16, (N + 15) / 16);
        mxfp8_mfma_1w_kernel<OUT_F32, FUSE_RELU2, NT_LOAD><<<grid, 64, 0, stream>>>(
            A, W, S, C, M, N, K, clamp_scale, inv_scale);
        return;
    }
    const int64_t total = int64_t(M) * int64_t(N);
    dim3 grid(static_cast<unsigned>((total > 262140LL) ? 262140LL : total));
    mxfp8_generic_fallback_kernel<OUT_F32, FUSE_RELU2><<<grid, 64, 0, stream>>>(
        A, W, S, C, M, N, K, clamp_scale, inv_scale);
}

} // namespace sybila_gemm_mxfp8

// ============================================================================
// C ABI Entry Points (include/sybila/ops.h Section A2)
// ============================================================================
namespace sybila::kernels::cdna {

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
    const uint16_t* A = reinterpret_cast<const uint16_t*>(A_bf16);
    const float clamp_scale = (act_param > 0.0f) ? act_param : 16.0f;
    const float inv_scale   = 1.0f / clamp_scale;
    const int fuse = (act_mode == 1) ? 1 : 0;
    const int nt   = (nt_weights != 0) ? 1 : 0;

    if (out_is_f32) {
        if (fuse) {
            if (nt) sybila_gemm_mxfp8::dispatch_mxfp8_small_m_impl<1, 1, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    sybila_gemm_mxfp8::dispatch_mxfp8_small_m_impl<1, 1, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        } else {
            if (nt) sybila_gemm_mxfp8::dispatch_mxfp8_small_m_impl<1, 0, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    sybila_gemm_mxfp8::dispatch_mxfp8_small_m_impl<1, 0, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        }
    } else {
        if (fuse) {
            if (nt) sybila_gemm_mxfp8::dispatch_mxfp8_small_m_impl<0, 1, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    sybila_gemm_mxfp8::dispatch_mxfp8_small_m_impl<0, 1, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        } else {
            if (nt) sybila_gemm_mxfp8::dispatch_mxfp8_small_m_impl<0, 0, 1>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
            else    sybila_gemm_mxfp8::dispatch_mxfp8_small_m_impl<0, 0, 0>(A, W_fp8_u8, W_scale_u8, C_out, M, N, K, clamp_scale, inv_scale, stream);
        }
    }
}

void sybila_dequant_mxfp8_to_bf16(
    const uint8_t* w_fp8,
    const uint8_t* scale_e8m0,
    void*          out_bf16,
    int32_t        N,
    int32_t        K,
    int32_t        scale_is_block2d,
    hipStream_t    stream
) {
    if (N <= 0 || K <= 0) return;
    const bool fast16 = ((K & 15) == 0) &&
                        ((reinterpret_cast<uintptr_t>(w_fp8) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_bf16);
    if (fast16) {
        const int32_t k16 = K >> 4;
        if (k16 >= 256) {
            const int32_t gy = (k16 >= 512 && N < 256) ? ((k16 + 255) / 256) : 1;
            const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>((gy < 65535) ? gy : 65535));
            sybila_gemm_mxfp8::dequant_mxfp8_to_bf16_u4_largek_kernel<<<grid, 256, 0, stream>>>(
                w_fp8, scale_e8m0, out_u16, N, K, scale_is_block2d);
            return;
        }
        if (k16 <= 8) {
            dim3 grid(static_cast<unsigned>((N + 31) / 32));
            sybila_gemm_mxfp8::dequant_mxfp8_to_bf16_u4_smallk_kernel<3><<<grid, 256, 0, stream>>>(
                w_fp8, scale_e8m0, out_u16, N, K, scale_is_block2d);
        } else if (k16 <= 16) {
            dim3 grid(static_cast<unsigned>((N + 15) / 16));
            sybila_gemm_mxfp8::dequant_mxfp8_to_bf16_u4_smallk_kernel<4><<<grid, 256, 0, stream>>>(
                w_fp8, scale_e8m0, out_u16, N, K, scale_is_block2d);
        } else if (k16 <= 32) {
            dim3 grid(static_cast<unsigned>((N + 7) / 8));
            sybila_gemm_mxfp8::dequant_mxfp8_to_bf16_u4_smallk_kernel<5><<<grid, 256, 0, stream>>>(
                w_fp8, scale_e8m0, out_u16, N, K, scale_is_block2d);
        } else if (k16 <= 64) {
            dim3 grid(static_cast<unsigned>((N + 3) / 4));
            sybila_gemm_mxfp8::dequant_mxfp8_to_bf16_u4_smallk_kernel<6><<<grid, 256, 0, stream>>>(
                w_fp8, scale_e8m0, out_u16, N, K, scale_is_block2d);
        } else if (k16 <= 128) {
            dim3 grid(static_cast<unsigned>((N + 1) / 2));
            sybila_gemm_mxfp8::dequant_mxfp8_to_bf16_u4_smallk_kernel<7><<<grid, 256, 0, stream>>>(
                w_fp8, scale_e8m0, out_u16, N, K, scale_is_block2d);
        } else {
            dim3 grid(static_cast<unsigned>(N));
            sybila_gemm_mxfp8::dequant_mxfp8_to_bf16_u4_smallk_kernel<8><<<grid, 256, 0, stream>>>(
                w_fp8, scale_e8m0, out_u16, N, K, scale_is_block2d);
        }
        return;
    }

    const int64_t total  = int64_t(N) * K;
    int64_t blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    sybila_gemm_mxfp8::dequant_mxfp8_to_bf16_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
        w_fp8, scale_e8m0, out_u16, N, K, scale_is_block2d);
}

void sybila_prepack_mxfp8_nt1(
    const void* w_in,
    const void* s_in,
    void*       w_out,
    void*       s_out,
    int32_t     N,
    int32_t     K,
    hipStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 31) != 0) return;
    dim3 grid(static_cast<unsigned>(K >> 5), static_cast<unsigned>(N >> 4));
    sybila_gemm_mxfp8::prepack_mxfp8_nt1_kernel<<<grid, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_in),
        reinterpret_cast<const uint8_t*>(s_in),
        reinterpret_cast<uint2*>(w_out),
        reinterpret_cast<uint8_t*>(s_out),
        K);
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
    const uint16_t* x = reinterpret_cast<const uint16_t*>(x_bf16);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(lm_head_fp8_u8) & 15u) == 0u);

    if (aligned16 && num_tokens <= 4 && (hidden_size == 2048 || hidden_size == 3072 || hidden_size == 5120)) {
        const int cap    = 2 * sybila_gemm_mxfp8::get_cdna_cu_count();
        const int blocks = ((vocab_local + 15) / 16 < cap) ? ((vocab_local + 15) / 16) : cap;
        if (hidden_size == 3072) {
            if (num_tokens == 1)      sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<1, 3072><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else if (num_tokens == 2) sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<2, 3072><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else if (num_tokens == 3) sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<3, 3072><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else if (num_tokens == 4) sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<4, 3072><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else                      sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<0, 3072><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            return;
        }
        if (hidden_size == 2048) {
            if (num_tokens == 1)      sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<1, 2048><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else if (num_tokens == 2) sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<2, 2048><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else if (num_tokens == 3) sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<3, 2048><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else if (num_tokens == 4) sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<4, 2048><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            else                      sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<0, 2048><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
            return;
        }
        if (num_tokens == 1)      sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<1, 5120><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
        else if (num_tokens == 2) sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<2, 5120><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
        else if (num_tokens == 3) sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<3, 5120><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
        else if (num_tokens == 4) sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<4, 5120><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
        else                      sybila_gemm_mxfp8::lm_head_mxfp8_argmax_small_t_kernel<0, 5120><<<blocks, 256, 0, stream>>>(x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64, num_tokens, vocab_local, vocab_offset);
        return;
    }

    if (aligned16 && (hidden_size & 127) == 0) {
        if (num_tokens >= 17) {
            dim3 grid((num_tokens + 31) / 32, (vocab_local + 63) / 64);
            sybila_gemm_mxfp8::lm_head_mxfp8_argmax_mfma_v3_kernel<32><<<grid, 256, 0, stream>>>(
                x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
                num_tokens, hidden_size, vocab_local, vocab_offset);
        } else {
            dim3 grid((num_tokens + 15) / 16, (vocab_local + 63) / 64);
            sybila_gemm_mxfp8::lm_head_mxfp8_argmax_mfma_v3_kernel<16><<<grid, 256, 0, stream>>>(
                x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
                num_tokens, hidden_size, vocab_local, vocab_offset);
        }
        return;
    }

    const int gy = ((vocab_local + 3) / 4 < 128) ? ((vocab_local + 3) / 4) : 128;
    sybila_gemm_mxfp8::lm_head_mxfp8_argmax_generic_kernel<<<dim3(num_tokens, gy), 256, 0, stream>>>(
        x, lm_head_fp8_u8, lm_head_scale_u8, row_best_u64,
        num_tokens, hidden_size, vocab_local, vocab_offset);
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
    if (num_tokens <= 0 || hidden_size <= 0 || vocab_local <= 0) return;
    const uint16_t* x = reinterpret_cast<const uint16_t*>(x_bf16);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(lm_head_fp8_u8) & 15u) == 0u);
    // Use 4-wave BK=128 MFMA for large vocab (high N >= 64), TILE_M=32 for T >= 17
    if (aligned16 && num_tokens >= 5 && (hidden_size & 127) == 0 && vocab_local >= 64) {
        if (num_tokens >= 17) {
            dim3 grid((num_tokens + 31) / 32, (vocab_local + 63) / 64);
            sybila_gemm_mxfp8::mxfp8_mfma_4w_bk128_kernel<32, 1, 0, 1><<<grid, 256, 0, stream>>>(
                x, lm_head_fp8_u8, lm_head_scale_u8, out_logits_f32,
                num_tokens, vocab_local, hidden_size, 16.0f, 0.0625f);
        } else {
            dim3 grid((num_tokens + 15) / 16, (vocab_local + 63) / 64);
            sybila_gemm_mxfp8::mxfp8_mfma_4w_bk128_kernel<16, 1, 0, 1><<<grid, 256, 0, stream>>>(
                x, lm_head_fp8_u8, lm_head_scale_u8, out_logits_f32,
                num_tokens, vocab_local, hidden_size, 16.0f, 0.0625f);
        }
        return;
    }
    sybila_gemm_mxfp8::dispatch_mxfp8_small_m_impl<1, 0, 1>(
        x, lm_head_fp8_u8, lm_head_scale_u8, out_logits_f32,
        num_tokens, vocab_local, hidden_size, 16.0f, 0.0625f, stream);
}

} // namespace sybila::kernels::cdna
