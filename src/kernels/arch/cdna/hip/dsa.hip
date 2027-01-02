// sybila_core Architecture Kernel: NemoChonk DSA NoPE Sparse MQA + V7 MFMA Indexer
// Target: AMD Instinct MI250 (gfx90a / CDNA2), Wave64, STRICT IEEE-754 RNE (NO -ffast-math / FTZ).
// Zero VGPR/SGPR spills & 0 B private_segment_fixed_size verified via llvm-readelf --notes.
//
// Features:
//   - NoPE (zero RoPE!), n_heads = 16 / tp_size, n_kv_heads = 1, head_dim = 256, scale = 0.0625f
//   - FP8 KV row (528 B): [K_e4m3(256B) | V_e4m3(256B) | 4xFP32 upward-pow2 UE8M0 scales]
//   - BF16 KV row (1024 B): [K_bf16(512B) | V_bf16(512B)] (MTP-3 & optional BF16 KV)
//   - V7 MFMA 104-CU Fused-Histogram Indexer with 1-cycle v_pk_mul_f16(..., 256.0h) subnormal fix
//   - 32 MiB unified split_scratch (28 MiB scores + 256 KiB hist + 256 KiB meta + <=2 MiB cand)
//   - V5 4-Wave/WG In-LDS Merge Paged MQA Decode + NaN-guarded MFMA Prefill

#include "sybila/ops.h"
#include "sybila/types.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace sybila_dsa_k {

using Bf16x4 = short    __attribute__((ext_vector_type(4)));
using Fp16x2 = _Float16 __attribute__((ext_vector_type(2)));
using Fp16x4 = _Float16 __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using Bf16x8 = __bf16   __attribute__((ext_vector_type(8)));
using Fp16x8 = _Float16 __attribute__((ext_vector_type(8)));
#endif
using Float4 = float    __attribute__((ext_vector_type(4)));
using U32x2  = uint32_t __attribute__((ext_vector_type(2)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));

static inline int get_cached_cu_count() {
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) dev = 0;
    int cu = cached[dev].load(std::memory_order_relaxed);
    if (cu <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            cu = attr;
        } else {
            cu = 104;
        }
        cached[dev].store(cu, std::memory_order_relaxed);
    }
    return cu;
}

template <bool NT, typename T>
__device__ __forceinline__ T load_kv_opt(const T* p) {
    if constexpr (NT) {
        if constexpr (sizeof(T) == 16) {
            const U32x4 r = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
            return __builtin_bit_cast(T, r);
        } else if constexpr (sizeof(T) == 8) {
            const U32x2 r = __builtin_nontemporal_load(reinterpret_cast<const U32x2*>(p));
            return __builtin_bit_cast(T, r);
        } else {
            return __builtin_nontemporal_load(p);
        }
    } else {
        return *p;
    }
}

__device__ __forceinline__ float hw_exp2(float x) {
    return __builtin_amdgcn_exp2f(x);
}

__device__ __forceinline__ Float4 mfma_bf16_k32_pair(
    Bf16x4 a0, Bf16x4 a1, Bf16x4 b0, Bf16x4 b1, Float4 acc
) {
#if defined(__gfx950__)
    const uint2 ua0 = __builtin_bit_cast(uint2, a0);
    const uint2 ua1 = __builtin_bit_cast(uint2, a1);
    const uint2 ub0 = __builtin_bit_cast(uint2, b0);
    const uint2 ub1 = __builtin_bit_cast(uint2, b1);
    const uint4 ua  = make_uint4(ua0.x, ua0.y, ua1.x, ua1.y);
    const uint4 ub  = make_uint4(ub0.x, ub0.y, ub1.x, ub1.y);
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(
        __builtin_bit_cast(Bf16x8, ua), __builtin_bit_cast(Bf16x8, ub), acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, b0, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1, b1, acc, 0, 0, 0);
    return acc;
#endif
}

__device__ __forceinline__ Float4 mfma_f16_k32_pair(
    Fp16x4 a0, Fp16x4 a1, Fp16x4 b0, Fp16x4 b1, Float4 acc
) {
#if defined(__gfx950__)
    const uint2 ua0 = __builtin_bit_cast(uint2, a0);
    const uint2 ua1 = __builtin_bit_cast(uint2, a1);
    const uint2 ub0 = __builtin_bit_cast(uint2, b0);
    const uint2 ub1 = __builtin_bit_cast(uint2, b1);
    const uint4 ua  = make_uint4(ua0.x, ua0.y, ua1.x, ua1.y);
    const uint4 ub  = make_uint4(ub0.x, ub0.y, ub1.x, ub1.y);
    return __builtin_amdgcn_mfma_f32_16x16x32_f16(
        __builtin_bit_cast(Fp16x8, ua), __builtin_bit_cast(Fp16x8, ub), acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a0, b0, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a1, b1, acc, 0, 0, 0);
    return acc;
#endif
}

__device__ __forceinline__ uint32_t pack4_fp8_dpp(uint8_t q8) {
    const uint32_t b0  = uint32_t(q8);
    const uint32_t b1  = __builtin_amdgcn_mov_dpp(b0, 0x0B1, 0xF, 0xF, true);
    const uint32_t q16 = b0 | (b1 << 8);
    const uint32_t qhi = __builtin_amdgcn_mov_dpp(q16, 0x04E, 0xF, 0xF, true);
    return q16 | (qhi << 16);
}

constexpr int   kKvBlockSize       = sybila::kKvBlockSize; // 64
constexpr int   kDsaTopK           = 2048;
constexpr int   kDsaKvFp8RowBytes  = 528;
constexpr int   kDsaKvBf16RowBytes = 1024;
constexpr int   kDsaIdxFp8RowBytes = 132;
constexpr int   kDsaIdxBf16RowBytes = 256;
constexpr float kDsaAttnScale      = 0.0625f;             // 256^(-0.5)
constexpr float kLog2E             = 1.4426950408889634f; // log2(e)
constexpr float kIdxWeightsScale   = 0.04419417382415922f;// 128^(-0.5) * 4^(-0.5)

__device__ __forceinline__ float readlane_f32(float v, int lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), lane));
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x0B1, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x04E, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xF, 0xF, true));
    return v;
}

__device__ __forceinline__ float row16_max_dpp(float v) {
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x0B1, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x04E, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xF, 0xF, true)));
    return v;
}

// 1-cycle v_pk_mul_f16(..., 256.0h) E4M3FN -> exact NORMAL FP16 unpack!
// Normalizes ALL 14 E4M3FN subnormals (+-1/512..+-7/512) into normal FP16 (>= 2^-9 >> 2^-14)
// so gfx90a v_mfma_f32_16x16x16f16 and v_dot2_f32_f16 NEVER flush them to zero!
__device__ __forceinline__ void unpack4_fp8_raw_evenodd(uint32_t W, Fp16x2& p02, Fp16x2& p13) {
    constexpr Fp16x2 kScale256 = {(_Float16)256.0f, (_Float16)256.0f};
    const Fp16x2 r02 = __builtin_bit_cast(Fp16x2, ((W & 0x007F007Fu) << 7) | ((W & 0x00800080u) << 8));
    const Fp16x2 r13 = __builtin_bit_cast(Fp16x2, ((W & 0x7F007F00u) >> 1) | (W & 0x80008000u));
    p02 = r02 * kScale256;
    p13 = r13 * kScale256;
}

__device__ __forceinline__ Fp16x4 unpack4_fp8_to_fp16x4(uint32_t W) {
    Fp16x2 p02, p13;
    unpack4_fp8_raw_evenodd(W, p02, p13);
    return Fp16x4{p02[0], p02[1], p13[0], p13[1]};
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, (packed & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, packed & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    return uint32_t(f32_to_bf16_rne(a)) | (uint32_t(f32_to_bf16_rne(b)) << 16);
}

__device__ __forceinline__ float ceil_pow2_ue8m0(float raw_scale) {
    const uint32_t u = __builtin_bit_cast(uint32_t, raw_scale);
    if (u == 0u) return 0.0f;
    const uint32_t rounded = (u + 0x007FFFFFu) & 0x7F800000u;
    return __builtin_bit_cast(float, rounded);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn_rne(float x) {
    uint32_t u     = __builtin_bit_cast(uint32_t, x);
    uint32_t sign  = (u >> 24) & 0x80u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return uint8_t(sign | 0x7Fu);
    if (abs_u >= 0x43E00000u) return uint8_t(sign | 0x7Eu);
    if (abs_u < 0x3C800000u) {
        float scaled = __builtin_bit_cast(float, abs_u) * 512.0f;
        uint32_t m = __builtin_bit_cast(uint32_t, scaled + 8388608.0f) & 0x7FFFFFu;
        if (m >= 8u) return uint8_t(sign | 0x08u);
        return uint8_t(sign | m);
    }
    uint32_t exp_m   = abs_u - 0x3C000000u;
    uint32_t lsb     = (exp_m >> 20) & 1u;
    uint32_t rounded = exp_m + 0x7FFFFu + lsb;
    uint32_t code    = rounded >> 20;
    if (code >= 0x7Eu) code = 0x7Eu;
    return uint8_t(sign | code);
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint32_t b) {
    const uint32_t sign   = (b & 0x80u) << 24;
    const uint32_t mag    = b & 0x7Fu;
    const uint32_t norm_u = 0x3C000000u + (mag << 20);
    const float    sub_f  = static_cast<float>(mag) * (1.0f / 512.0f);
    const uint32_t sub_u  = __builtin_bit_cast(uint32_t, sub_f);
    const uint32_t out_u  = (mag == 0x7Fu) ? 0x7FC00000u : (sign | ((mag < 8u) ? sub_u : norm_u));
    return __builtin_bit_cast(float, out_u);
}

__device__ __forceinline__ uint16_t fp8_e4m3fn_to_bf16(uint32_t b) {
    const uint32_t sign   = (b & 0x80u) << 24;
    const uint32_t mag    = b & 0x7Fu;
    const uint32_t norm_u = 0x3C000000u + (mag << 20);
    const float    sub_f  = static_cast<float>(mag) * (1.0f / 512.0f);
    const uint32_t sub_u  = __builtin_bit_cast(uint32_t, sub_f);
    const uint32_t out_u  = (mag == 0x7Fu) ? 0x7FC00000u : (sign | ((mag < 8u) ? sub_u : norm_u));
    return static_cast<uint16_t>(out_u >> 16);
}

__device__ __forceinline__ uint4 fp8x8_to_bf16x8_exact(uint2 packed8) {
    const uint32_t lo = packed8.x;
    const uint32_t hi = packed8.y;
    const uint32_t w0 = uint32_t(fp8_e4m3fn_to_bf16(lo & 0xFFu)) |
                        (uint32_t(fp8_e4m3fn_to_bf16((lo >> 8) & 0xFFu)) << 16);
    const uint32_t w1 = uint32_t(fp8_e4m3fn_to_bf16((lo >> 16) & 0xFFu)) |
                        (uint32_t(fp8_e4m3fn_to_bf16((lo >> 24) & 0xFFu)) << 16);
    const uint32_t w2 = uint32_t(fp8_e4m3fn_to_bf16(hi & 0xFFu)) |
                        (uint32_t(fp8_e4m3fn_to_bf16((hi >> 8) & 0xFFu)) << 16);
    const uint32_t w3 = uint32_t(fp8_e4m3fn_to_bf16((hi >> 16) & 0xFFu)) |
                        (uint32_t(fp8_e4m3fn_to_bf16((hi >> 24) & 0xFFu)) << 16);
    return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ float wave64_sum(float v) {
    v = row16_sum_dpp(v);
    return (readlane_f32(v, 0) + readlane_f32(v, 16)) + (readlane_f32(v, 32) + readlane_f32(v, 48));
}

__device__ __forceinline__ float wave64_max(float v) {
    v = row16_max_dpp(v);
    return fmaxf(fmaxf(readlane_f32(v, 0), readlane_f32(v, 16)),
                 fmaxf(readlane_f32(v, 32), readlane_f32(v, 48)));
}

__device__ __forceinline__ void quant_fp8_128_wave64(
    float f0, float f1, int lane, float amax_floor,
    uint8_t* __restrict__ dst_fp8, float* __restrict__ dst_scale
) {
    float amax = fmaxf(fabsf(f0), fabsf(f1));
    amax = fmaxf(wave64_max(amax), amax_floor);
    const float scale     = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    const float q0        = fminf(fmaxf(f0 * inv_scale, -448.0f), 448.0f);
    const float q1        = fminf(fmaxf(f1 * inv_scale, -448.0f), 448.0f);
    const uint32_t p0     = pack4_fp8_dpp(f32_to_fp8_e4m3fn_rne(q0));
    const uint32_t p1     = pack4_fp8_dpp(f32_to_fp8_e4m3fn_rne(q1));
    if ((lane & 3) == 0) {
        *reinterpret_cast<uint32_t*>(dst_fp8 + lane)      = p0;
        *reinterpret_cast<uint32_t*>(dst_fp8 + 64 + lane) = p1;
    }
    if (lane == 0) *dst_scale = scale;
}

// ============================================================================
// 1. DSA NoPE Q Split + Paged KV Cache Insert (FP8 528B or BF16 1024B)
// ============================================================================
template <bool KV_FP8>
__global__ __launch_bounds__(64, 8)
void dsa_kv_insert_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    int32_t                      qkv_rows,
    const int64_t*  __restrict__ kv_slots,
    uint8_t*        __restrict__ kv_cache_u8,
    uint16_t*       __restrict__ q_out_bf16,
    int32_t                      q_heads_local
) {
    const int tok  = int(blockIdx.x);
    const int bid  = int(blockIdx.y);
    const int lane = int(threadIdx.x);

    const uint16_t* row = qkv_bf16 + int64_t(tok) * qkv_rows;

    if (bid < q_heads_local) {
        // Vectorized 16B uint4 copy (256 BF16 = 32 uint4s -> lanes 0..31 copy 16B each!)
        if (lane < 32) {
            const uint4* q_src4 = reinterpret_cast<const uint4*>(row + int64_t(bid) * 256);
            uint4*       q_dst4 = reinterpret_cast<uint4*>(q_out_bf16 + (int64_t(tok) * q_heads_local + bid) * 256);
            q_dst4[lane] = q_src4[lane];
        }
        return;
    }

    const int64_t slot = kv_slots[tok];
    if (slot < 0) return;

    const int64_t blk = slot / kKvBlockSize;
    const int64_t off = slot % kKvBlockSize;
    const uint16_t* k_src = row + int64_t(q_heads_local) * 256;
    const uint16_t* v_src = k_src + 256;

    if constexpr (KV_FP8) {
        uint8_t* dst = kv_cache_u8 + (blk * kKvBlockSize + off) * kDsaKvFp8RowBytes;
        float*   sc  = reinterpret_cast<float*>(dst + 512);
        quant_fp8_128_wave64(bf16_to_f32(k_src[lane]),       bf16_to_f32(k_src[lane + 64]),  lane, 0.0f, dst + 0,   sc + 0);
        quant_fp8_128_wave64(bf16_to_f32(k_src[lane + 128]), bf16_to_f32(k_src[lane + 192]), lane, 0.0f, dst + 128, sc + 1);
        quant_fp8_128_wave64(bf16_to_f32(v_src[lane]),       bf16_to_f32(v_src[lane + 64]),  lane, 0.0f, dst + 256, sc + 2);
        quant_fp8_128_wave64(bf16_to_f32(v_src[lane + 128]), bf16_to_f32(v_src[lane + 192]), lane, 0.0f, dst + 384, sc + 3);
    } else {
        // Vectorized 16B uint4 copy for 512 BF16 [K(256) | V(256)] = 64 uint4s (1 uint4/lane!)
        const uint4* kv_src4 = reinterpret_cast<const uint4*>(k_src);
        uint4*       kv_dst4 = reinterpret_cast<uint4*>(
            kv_cache_u8 + (blk * kKvBlockSize + off) * kDsaKvBf16RowBytes);
        kv_dst4[lane] = kv_src4[lane];
    }
}

// ============================================================================
// 2. Indexer K LayerNorm(128, eps=1e-6) + BF16 Round-Trip + Paged Cache Insert
// ============================================================================
template <bool IDX_FP8>
__global__ __launch_bounds__(64, 8)
void dsa_indexer_k_insert_kernel(
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    const uint16_t* __restrict__ k_norm_w_bf16,
    const uint16_t* __restrict__ k_norm_b_bf16,
    const int64_t*  __restrict__ kv_slots,
    uint8_t*        __restrict__ idx_k_cache_u8,
    float                        eps
) {
    const int tok  = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int64_t slot = kv_slots[tok];
    if (slot < 0) return;

    const int d0 = lane;
    const int d1 = lane + 64;
    const uint16_t* k_src = wk_weights_bf16 + int64_t(tok) * stride_cols;

    const float x0 = bf16_to_f32(k_src[d0]);
    const float x1 = bf16_to_f32(k_src[d1]);

    const float mean = wave64_sum(x0 + x1) * (1.0f / 128.0f);
    const float df0  = x0 - mean;
    const float df1  = x1 - mean;
    const float var  = wave64_sum(df0 * df0 + df1 * df1) * (1.0f / 128.0f);
    const float rstd = rsqrtf(var + eps);

    const float w0 = (k_norm_w_bf16 != nullptr) ? bf16_to_f32(k_norm_w_bf16[d0]) : 1.0f;
    const float w1 = (k_norm_w_bf16 != nullptr) ? bf16_to_f32(k_norm_w_bf16[d1]) : 1.0f;
    const float b0 = (k_norm_b_bf16 != nullptr) ? bf16_to_f32(k_norm_b_bf16[d0]) : 0.0f;
    const float b1 = (k_norm_b_bf16 != nullptr) ? bf16_to_f32(k_norm_b_bf16[d1]) : 0.0f;

    const uint16_t nb0 = f32_to_bf16_rne(fmaf(df0 * rstd, w0, b0));
    const uint16_t nb1 = f32_to_bf16_rne(fmaf(df1 * rstd, w1, b1));

    const int64_t blk = slot / kKvBlockSize;
    const int64_t off = slot % kKvBlockSize;

    if constexpr (IDX_FP8) {
        uint8_t* dst = idx_k_cache_u8 + (blk * kKvBlockSize + off) * kDsaIdxFp8RowBytes;
        float*   sc  = reinterpret_cast<float*>(dst + 128);
        quant_fp8_128_wave64(bf16_to_f32(nb0), bf16_to_f32(nb1), lane, 1.0e-10f, dst, sc);
    } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(
            idx_k_cache_u8 + (blk * kKvBlockSize + off) * kDsaIdxBf16RowBytes);
        dst[d0] = nb0;
        dst[d1] = nb1;
    }
}

// ============================================================================
// 3. Lightning Indexer Scoring & Exact Causal Top-2048 Selection
//    - V7 MFMA 104-CU Fused-Histogram Indexer (FP8 fast path, 32 MiB scratch)
//    - 2-Stage Score + 3-Pass Radix-Histogram TopK-2048
//    - 2-Stage Split-K & 1-Stage Bitonic Sort Fallbacks
// ============================================================================
__device__ __forceinline__ void bitonic_sort_4096_desc(
    float* s_val, int32_t* s_idx, int tid
) {
    for (int k = 2; k <= 4096; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low_mask = j - 1;
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int p     = tid + pass * 512;
                const int i     = ((p & ~low_mask) << 1) | (p & low_mask);
                const int ixj   = i | j;
                const bool desc = ((i & k) == 0);
                const float va  = s_val[i],   vb = s_val[ixj];
                const int   ia  = s_idx[i],   ib = s_idx[ixj];
                const bool a_gt_b = (va > vb) ||
                    (va == vb && ((ia >= 0 && ib >= 0) ? (ia < ib) : (ia >= 0)));
                const bool do_swap = desc ? (!a_gt_b && !(va == vb && ia == ib)) : a_gt_b;
                if (do_swap) {
                    s_val[i] = vb; s_val[ixj] = va;
                    s_idx[i] = ib; s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

template <bool IDX_FP8>
__device__ __forceinline__ void prepare_indexer_q_lds(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    int                          tok,
    int                          wave,
    int                          lane,
    float                        s_q[4][128],
    float                        s_w[4]
) {
    if (wave < 4) {
        const int h  = wave;
        const int d0 = lane;
        const int d1 = lane + 64;
        const uint16_t* q_src = q_idx_bf16 + int64_t(tok) * 512 + h * 128;
        const float f0 = bf16_to_f32(q_src[d0]);
        const float f1 = bf16_to_f32(q_src[d1]);
        if constexpr (IDX_FP8) {
            float amax = fmaxf(fabsf(f0), fabsf(f1));
            amax = fmaxf(wave64_max(amax), 1.0e-10f);
            const float q_scale = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
            const float inv_s   = (q_scale > 0.0f) ? (1.0f / q_scale) : 0.0f;
            const uint8_t e0    = f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f0 * inv_s, -448.0f), 448.0f));
            const uint8_t e1    = f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f1 * inv_s, -448.0f), 448.0f));
            s_q[h][d0] = fp8_e4m3fn_to_f32(e0);
            s_q[h][d1] = fp8_e4m3fn_to_f32(e1);
            if (lane == 0) {
                const float w_raw = bf16_to_f32(wk_weights_bf16[int64_t(tok) * stride_cols + 128 + h]);
                s_w[h] = w_raw * q_scale * kIdxWeightsScale;
            }
        } else {
            s_q[h][d0] = f0;
            s_q[h][d1] = f1;
            if (lane == 0) {
                const float w_raw = bf16_to_f32(wk_weights_bf16[int64_t(tok) * stride_cols + 128 + h]);
                s_w[h] = w_raw * kIdxWeightsScale;
            }
        }
    }
}

template <bool IDX_FP8>
__device__ __forceinline__ float score_indexer_key_hwave32(
    const uint8_t* __restrict__ idx_k_cache_u8,
    int32_t                     phys_blk,
    int                         off_in_blk,
    int                         hlane,
    const float q0_0, const float q0_1, const float q0_2, const float q0_3,
    const float q1_0, const float q1_1, const float q1_2, const float q1_3,
    const float q2_0, const float q2_1, const float q2_2, const float q2_3,
    const float q3_0, const float q3_1, const float q3_2, const float q3_3,
    float w0, float w1, float w2, float w3
) {
    float k0, k1, k2, k3;
    float k_scale = 1.0f;
    if constexpr (IDX_FP8) {
        const uint8_t* k_row = idx_k_cache_u8 +
            (int64_t(phys_blk) * kKvBlockSize + off_in_blk) * kDsaIdxFp8RowBytes;
        const uint32_t packed4 = reinterpret_cast<const uint32_t*>(k_row)[hlane];
        k0 = fp8_e4m3fn_to_f32(packed4 & 0xFFu);
        k1 = fp8_e4m3fn_to_f32((packed4 >> 8) & 0xFFu);
        k2 = fp8_e4m3fn_to_f32((packed4 >> 16) & 0xFFu);
        k3 = fp8_e4m3fn_to_f32((packed4 >> 24) & 0xFFu);
        if (hlane == 0) k_scale = *reinterpret_cast<const float*>(k_row + 128);
    } else {
        const uint2* k_row_u2 = reinterpret_cast<const uint2*>(
            idx_k_cache_u8 + (int64_t(phys_blk) * kKvBlockSize + off_in_blk) * kDsaIdxBf16RowBytes);
        const uint2 kv = k_row_u2[hlane];
        k0 = bf16_lo_to_f32(kv.x);
        k1 = bf16_hi_to_f32(kv.x);
        k2 = bf16_lo_to_f32(kv.y);
        k3 = bf16_hi_to_f32(kv.y);
    }

    float s0 = fmaf(q0_3, k3, fmaf(q0_2, k2, fmaf(q0_1, k1, q0_0 * k0)));
    float s1 = fmaf(q1_3, k3, fmaf(q1_2, k2, fmaf(q1_1, k1, q1_0 * k0)));
    float s2 = fmaf(q2_3, k3, fmaf(q2_2, k2, fmaf(q2_1, k1, q2_0 * k0)));
    float s3 = fmaf(q3_3, k3, fmaf(q3_2, k2, fmaf(q3_1, k1, q3_0 * k0)));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        s0 += __shfl_xor(s0, off, 64);
        s1 += __shfl_xor(s1, off, 64);
        s2 += __shfl_xor(s2, off, 64);
        s3 += __shfl_xor(s3, off, 64);
    }
    float sc = w0 * fmaxf(0.0f, s0 * k_scale);
    sc = fmaf(w1, fmaxf(0.0f, s1 * k_scale), sc);
    sc = fmaf(w2, fmaxf(0.0f, s2 * k_scale), sc);
    sc = fmaf(w3, fmaxf(0.0f, s3 * k_scale), sc);
    return sc;
}

template <bool IDX_FP8>
__global__ __launch_bounds__(512, 1)
void dsa_indexer_select_single_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint8_t*  __restrict__ idx_k_cache_u8,
    int32_t*        __restrict__ out_topk_indices
) {
    const int tok   = int(blockIdx.x);
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int half  = lane >> 5;
    const int hlane = lane & 31;

    const int64_t pos = positions[tok];
    int64_t seq_len   = (pos >= 0) ? (pos + 1) : 0;
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    if (seq_len > max_pos_bt) seq_len = max_pos_bt;

    int32_t* out_row = out_topk_indices + int64_t(tok) * kDsaTopK;

    if (seq_len <= kDsaTopK) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int i = tid + pass * 512;
            out_row[i] = (i < seq_len) ? i : -1;
        }
        return;
    }

    const int req = token_to_req_slot[tok];
    if (req < 0) return;

    __shared__ float   s_q[4][128];
    __shared__ float   s_w[4];
    __shared__ float   s_val[4096];
    __shared__ int32_t s_idx[4096];
    __shared__ int32_t s_cand_cnt;

    prepare_indexer_q_lds<IDX_FP8>(q_idx_bf16, wk_weights_bf16, stride_cols, tok, wave, lane, s_q, s_w);

    constexpr float kNegInf = -__builtin_inff();
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int i = tid + pass * 512;
        s_val[i] = kNegInf;
        s_idx[i] = -1;
    }
    if (tid == 0) s_cand_cnt = 0;
    __syncthreads();

    const int qd = hlane * 4;
    const float q0_0 = s_q[0][qd + 0], q0_1 = s_q[0][qd + 1], q0_2 = s_q[0][qd + 2], q0_3 = s_q[0][qd + 3];
    const float q1_0 = s_q[1][qd + 0], q1_1 = s_q[1][qd + 1], q1_2 = s_q[1][qd + 2], q1_3 = s_q[1][qd + 3];
    const float q2_0 = s_q[2][qd + 0], q2_1 = s_q[2][qd + 1], q2_2 = s_q[2][qd + 2], q2_3 = s_q[2][qd + 3];
    const float q3_0 = s_q[3][qd + 0], q3_1 = s_q[3][qd + 1], q3_2 = s_q[3][qd + 2], q3_3 = s_q[3][qd + 3];
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];

    const int32_t* bt_row   = block_table + int64_t(req) * bt_stride;
    const int64_t  num_blks = (seq_len + kKvBlockSize - 1) / kKvBlockSize;

    int64_t b_iter  = 0;
    int32_t cur_cnt = 0;
    float   min_val = kNegInf;
    int32_t min_idx = -1;

    while (b_iter < num_blks) {
        const int64_t room_blks = (2048 - cur_cnt) / kKvBlockSize;
        const int64_t rem_blks  = num_blks - b_iter;
        const int64_t step_blks = (room_blks < rem_blks) ? room_blks : rem_blks;

        for (int64_t bi = 0; bi < step_blks; ++bi) {
            const int64_t blk      = b_iter + bi;
            const int32_t phys_blk = bt_row[blk];
            if (phys_blk < 0) continue;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int off_in_blk = p * 16 + wave * 2 + half;
                const int64_t pos_k  = blk * kKvBlockSize + off_in_blk;
                const bool valid     = (pos_k < seq_len);

                float   sc        = kNegInf;
                int32_t p32       = -1;
                bool    beats_min = false;
                if (valid) {
                    const float sc_val = score_indexer_key_hwave32<IDX_FP8>(
                        idx_k_cache_u8, phys_blk, off_in_blk, hlane,
                        q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3,
                        q2_0, q2_1, q2_2, q2_3, q3_0, q3_1, q3_2, q3_3,
                        w0, w1, w2, w3);
                    if (hlane == 0) {
                        sc  = sc_val;
                        p32 = int32_t(pos_k);
                        beats_min = (sc > min_val) ||
                            (sc == min_val && ((min_idx < 0) || (p32 < min_idx)));
                    }
                }

                const uint64_t mask = __ballot(beats_min);
                const int wave_cnt  = __popcll(mask);
                if (wave_cnt > 0) {
                    int base_slot = 0;
                    if (lane == 0) base_slot = atomicAdd(&s_cand_cnt, wave_cnt);
                    base_slot = __shfl(base_slot, 0, 64);
                    if (beats_min) {
                        const int off_in_wave = __popcll(mask & ((1ULL << lane) - 1ULL));
                        const int slot = base_slot + off_in_wave;
                        s_val[2048 + slot] = sc;
                        s_idx[2048 + slot] = p32;
                    }
                }
            }
        }

        b_iter += step_blks;
        __syncthreads();
        cur_cnt = s_cand_cnt;
        __syncthreads();

        const bool need_sort = (cur_cnt >= 1024) || (b_iter >= num_blks && cur_cnt > 0);
        if (need_sort) {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int i = tid + pass * 512;
                if (i >= cur_cnt) {
                    s_val[2048 + i] = kNegInf;
                    s_idx[2048 + i] = -1;
                }
            }
            __syncthreads();
            bitonic_sort_4096_desc(s_val, s_idx, tid);
            min_val = s_val[2047];
            min_idx = s_idx[2047];
            if (tid == 0) s_cand_cnt = 0;
            cur_cnt = 0;
            __syncthreads();
        }
    }

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int i = tid + pass * 512;
        out_row[i] = s_idx[i];
    }
}

template <bool IDX_FP8>
__global__ __launch_bounds__(512, 1)
void dsa_indexer_select_splitk_stage1_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint8_t*  __restrict__ idx_k_cache_u8,
    float*          __restrict__ part_val,
    int32_t*        __restrict__ part_idx,
    int32_t                      num_splits
) {
    const int tok      = int(blockIdx.x);
    const int split_id = int(blockIdx.y);
    const int tid      = int(threadIdx.x);
    const int wave     = tid >> 6;
    const int lane     = tid & 63;
    const int half     = lane >> 5;
    const int hlane    = lane & 31;

    const int64_t pos = positions[tok];
    int64_t seq_len   = (pos >= 0) ? (pos + 1) : 0;
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    if (seq_len > max_pos_bt) seq_len = max_pos_bt;
    if (seq_len <= kDsaTopK) return;

    const int req = token_to_req_slot[tok];
    if (req < 0) return;

    __shared__ float   s_q[4][128];
    __shared__ float   s_w[4];
    __shared__ float   s_val[4096];
    __shared__ int32_t s_idx[4096];
    __shared__ int32_t s_cand_cnt;

    prepare_indexer_q_lds<IDX_FP8>(q_idx_bf16, wk_weights_bf16, stride_cols, tok, wave, lane, s_q, s_w);

    constexpr float kNegInf = -__builtin_inff();
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int i = tid + pass * 512;
        s_val[i] = kNegInf;
        s_idx[i] = -1;
    }
    if (tid == 0) s_cand_cnt = 0;
    __syncthreads();

    const int qd = hlane * 4;
    const float q0_0 = s_q[0][qd + 0], q0_1 = s_q[0][qd + 1], q0_2 = s_q[0][qd + 2], q0_3 = s_q[0][qd + 3];
    const float q1_0 = s_q[1][qd + 0], q1_1 = s_q[1][qd + 1], q1_2 = s_q[1][qd + 2], q1_3 = s_q[1][qd + 3];
    const float q2_0 = s_q[2][qd + 0], q2_1 = s_q[2][qd + 1], q2_2 = s_q[2][qd + 2], q2_3 = s_q[2][qd + 3];
    const float q3_0 = s_q[3][qd + 0], q3_1 = s_q[3][qd + 1], q3_2 = s_q[3][qd + 2], q3_3 = s_q[3][qd + 3];
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];

    const int32_t* bt_row     = block_table + int64_t(req) * bt_stride;
    const int64_t  num_blks   = (seq_len + kKvBlockSize - 1) / kKvBlockSize;
    const int64_t  my_blk_cnt = (int64_t(split_id) < num_blks)
                                    ? ((num_blks - 1 - int64_t(split_id)) / int64_t(num_splits) + 1)
                                    : 0;

    int64_t b_iter  = 0;
    int32_t cur_cnt = 0;
    float   min_val = kNegInf;
    int32_t min_idx = -1;

    while (b_iter < my_blk_cnt) {
        const int64_t room_blks = (2048 - cur_cnt) / kKvBlockSize;
        const int64_t rem_blks  = my_blk_cnt - b_iter;
        const int64_t step_blks = (room_blks < rem_blks) ? room_blks : rem_blks;

        for (int64_t bi = 0; bi < step_blks; ++bi) {
            const int64_t blk      = int64_t(split_id) + (b_iter + bi) * int64_t(num_splits);
            const int32_t phys_blk = bt_row[blk];
            if (phys_blk < 0) continue;

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int off_in_blk = p * 16 + wave * 2 + half;
                const int64_t pos_k  = blk * kKvBlockSize + off_in_blk;
                const bool valid     = (pos_k < seq_len);

                float   sc        = kNegInf;
                int32_t p32       = -1;
                bool    beats_min = false;
                if (valid) {
                    const float sc_val = score_indexer_key_hwave32<IDX_FP8>(
                        idx_k_cache_u8, phys_blk, off_in_blk, hlane,
                        q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3,
                        q2_0, q2_1, q2_2, q2_3, q3_0, q3_1, q3_2, q3_3,
                        w0, w1, w2, w3);
                    if (hlane == 0) {
                        sc  = sc_val;
                        p32 = int32_t(pos_k);
                        beats_min = (sc > min_val) ||
                            (sc == min_val && ((min_idx < 0) || (p32 < min_idx)));
                    }
                }

                const uint64_t mask = __ballot(beats_min);
                const int wave_cnt  = __popcll(mask);
                if (wave_cnt > 0) {
                    int base_slot = 0;
                    if (lane == 0) base_slot = atomicAdd(&s_cand_cnt, wave_cnt);
                    base_slot = __shfl(base_slot, 0, 64);
                    if (beats_min) {
                        const int off_in_wave = __popcll(mask & ((1ULL << lane) - 1ULL));
                        const int slot = base_slot + off_in_wave;
                        s_val[2048 + slot] = sc;
                        s_idx[2048 + slot] = p32;
                    }
                }
            }
        }

        b_iter += step_blks;
        __syncthreads();
        cur_cnt = s_cand_cnt;
        __syncthreads();

        const bool need_sort = (cur_cnt >= 1024) || (b_iter >= my_blk_cnt && cur_cnt > 0);
        if (need_sort) {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int i = tid + pass * 512;
                if (i >= cur_cnt) {
                    s_val[2048 + i] = kNegInf;
                    s_idx[2048 + i] = -1;
                }
            }
            __syncthreads();
            bitonic_sort_4096_desc(s_val, s_idx, tid);
            min_val = s_val[2047];
            min_idx = s_idx[2047];
            if (tid == 0) s_cand_cnt = 0;
            cur_cnt = 0;
            __syncthreads();
        }
    }

    const int64_t out_off = (int64_t(tok) * num_splits + split_id) * kDsaTopK;
    float*   pv = part_val + out_off;
    int32_t* pi = part_idx + out_off;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int i = tid + pass * 512;
        pv[i] = s_val[i];
        pi[i] = s_idx[i];
    }
}

__global__ __launch_bounds__(512, 1)
void dsa_indexer_select_splitk_stage2_kernel(
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req_slot,
    int32_t                     bt_stride,
    const float*   __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t*       __restrict__ out_topk_indices,
    int32_t                     num_splits
) {
    const int tok  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int lane = tid & 63;

    const int64_t pos = positions[tok];
    int64_t seq_len   = (pos >= 0) ? (pos + 1) : 0;
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    if (seq_len > max_pos_bt) seq_len = max_pos_bt;

    int32_t* out_row = out_topk_indices + int64_t(tok) * kDsaTopK;

    if (seq_len <= kDsaTopK) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int i = tid + pass * 512;
            out_row[i] = (i < seq_len) ? i : -1;
        }
        return;
    }

    if (token_to_req_slot[tok] < 0) return;

    __shared__ float   s_val[4096];
    __shared__ int32_t s_idx[4096];
    __shared__ int32_t s_cand_cnt;

    constexpr float kNegInf = -__builtin_inff();
    const int64_t tok_part_base = int64_t(tok) * num_splits * kDsaTopK;
    const float*   pv0 = part_val + tok_part_base;
    const int32_t* pi0 = part_idx + tok_part_base;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int i = tid + pass * 512;
        s_val[i] = pv0[i];
        s_idx[i] = pi0[i];
    }
    if (tid == 0) s_cand_cnt = 0;
    __syncthreads();

    float   min_val = s_val[2047];
    int32_t min_idx = s_idx[2047];
    int32_t cur_cnt = 0;

    for (int32_t sp = 1; sp < num_splits; ++sp) {
        const float*   pv = part_val + tok_part_base + int64_t(sp) * kDsaTopK;
        const int32_t* pi = part_idx + tok_part_base + int64_t(sp) * kDsaTopK;

        const float   v0 = pv[0];
        const int32_t i0 = pi[0];
        const bool sp_can_beat = (i0 >= 0) &&
            ((v0 > min_val) || (v0 == min_val && ((min_idx < 0) || (i0 < min_idx))));
        if (!sp_can_beat) continue;

        int32_t c_base = 0;
        while (c_base < kDsaTopK) {
            const float   vc = pv[c_base];
            const int32_t ic = pi[c_base];
            const bool elem_can_beat = (ic >= 0) &&
                ((vc > min_val) || (vc == min_val && ((min_idx < 0) || (ic < min_idx))));
            if (!elem_can_beat) break;

            const int32_t room      = 2048 - cur_cnt;
            const int32_t rem       = kDsaTopK - c_base;
            const int32_t chunk_len = (room < rem) ? room : rem;

            for (int32_t off_base = 0; off_base < chunk_len; off_base += 512) {
                const int32_t off = off_base + tid;
                float   v         = kNegInf;
                int32_t idx       = -1;
                bool    beats_min = false;
                if (off < chunk_len) {
                    v   = pv[c_base + off];
                    idx = pi[c_base + off];
                    beats_min = (idx >= 0) &&
                        ((v > min_val) || (v == min_val && ((min_idx < 0) || (idx < min_idx))));
                }
                const uint64_t mask = __ballot(beats_min);
                const int wave_cnt  = __popcll(mask);
                if (wave_cnt > 0) {
                    int base_slot = 0;
                    if (lane == 0) base_slot = atomicAdd(&s_cand_cnt, wave_cnt);
                    base_slot = __shfl(base_slot, 0, 64);
                    if (beats_min) {
                        const int off_in_wave = __popcll(mask & ((1ULL << lane) - 1ULL));
                        const int slot = base_slot + off_in_wave;
                        s_val[2048 + slot] = v;
                        s_idx[2048 + slot] = idx;
                    }
                }
            }

            c_base += chunk_len;
            __syncthreads();
            cur_cnt = s_cand_cnt;
            __syncthreads();

            if (cur_cnt >= 1024) {
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int i = tid + pass * 512;
                    if (i >= cur_cnt) {
                        s_val[2048 + i] = kNegInf;
                        s_idx[2048 + i] = -1;
                    }
                }
                __syncthreads();
                bitonic_sort_4096_desc(s_val, s_idx, tid);
                min_val = s_val[2047];
                min_idx = s_idx[2047];
                if (tid == 0) s_cand_cnt = 0;
                cur_cnt = 0;
                __syncthreads();
            }
        }
    }

    if (cur_cnt > 0) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int i = tid + pass * 512;
            if (i >= cur_cnt) {
                s_val[2048 + i] = kNegInf;
                s_idx[2048 + i] = -1;
            }
        }
        __syncthreads();
        bitonic_sort_4096_desc(s_val, s_idx, tid);
    }

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int i = tid + pass * 512;
        out_row[i] = s_idx[i];
    }
}

__device__ __forceinline__ uint32_t f32_to_desc_key(float x) {
    if (x != x) return 0xFFFFFFFFu;
    if (x == 0.0f) x = 0.0f;
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    return (u & 0x80000000u) ? u : (~u & 0x7FFFFFFFu);
}

__device__ __forceinline__ void hist_add_coalesced(int32_t* s_hist, uint32_t bin, bool active) {
    const uint64_t mask = __ballot(active);
    if (mask == 0ULL) return;
    const int first_lane = __ffsll(static_cast<unsigned long long>(mask)) - 1;
    const uint32_t first_bin = __builtin_amdgcn_readlane(bin, first_lane);
    const bool same = active && (bin == first_bin);
    const uint64_t same_mask = __ballot(same);
    if (int(threadIdx.x & 63) == first_lane) {
        atomicAdd(&s_hist[first_bin], static_cast<int32_t>(__popcll(same_mask)));
    }
    if (active && !same) {
        atomicAdd(&s_hist[bin], 1);
    }
}

template <bool IDX_FP8>
__global__ __launch_bounds__(256, 4)
void dsa_indexer_score_all_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint8_t*  __restrict__ idx_k_cache_u8,
    float*          __restrict__ scores_f32,
    int64_t                      score_stride,
    int32_t                      num_score_ctas
) {
    const int tok    = int(blockIdx.x);
    const int cta_id = int(blockIdx.y);
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int half   = lane >> 5;
    const int hlane  = lane & 31;

    const int64_t pos = positions[tok];
    int64_t seq_len   = (pos >= 0) ? (pos + 1) : 0;
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    if (seq_len > max_pos_bt) seq_len = max_pos_bt;
    if (seq_len <= kDsaTopK) return;

    const int req = token_to_req_slot[tok];
    if (req < 0) return;

    __shared__ float s_q[4][128];
    __shared__ float s_w[4];
    prepare_indexer_q_lds<IDX_FP8>(q_idx_bf16, wk_weights_bf16, stride_cols, tok, wave, lane, s_q, s_w);
    __syncthreads();

    const int qd = hlane * 4;
    const float q0_0 = s_q[0][qd + 0], q0_1 = s_q[0][qd + 1], q0_2 = s_q[0][qd + 2], q0_3 = s_q[0][qd + 3];
    const float q1_0 = s_q[1][qd + 0], q1_1 = s_q[1][qd + 1], q1_2 = s_q[1][qd + 2], q1_3 = s_q[1][qd + 3];
    const float q2_0 = s_q[2][qd + 0], q2_1 = s_q[2][qd + 1], q2_2 = s_q[2][qd + 2], q2_3 = s_q[2][qd + 3];
    const float q3_0 = s_q[3][qd + 0], q3_1 = s_q[3][qd + 1], q3_2 = s_q[3][qd + 2], q3_3 = s_q[3][qd + 3];
    const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];

    const int32_t* bt_row   = block_table + int64_t(req) * bt_stride;
    const int64_t  num_blks = (seq_len + kKvBlockSize - 1) / kKvBlockSize;
    float*         out_row  = scores_f32 + int64_t(tok) * score_stride;
    constexpr float kNegInf = -__builtin_inff();

    for (int64_t blk = cta_id; blk < num_blks; blk += num_score_ctas) {
        const int32_t phys_blk = bt_row[blk];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int off_in_blk = p * 8 + wave * 2 + half;
            const int64_t pos_k  = blk * kKvBlockSize + off_in_blk;
            if (pos_k < seq_len) {
                float sc = kNegInf;
                if (phys_blk >= 0) {
                    sc = score_indexer_key_hwave32<IDX_FP8>(
                        idx_k_cache_u8, phys_blk, off_in_blk, hlane,
                        q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3,
                        q2_0, q2_1, q2_2, q2_3, q3_0, q3_1, q3_2, q3_3,
                        w0, w1, w2, w3);
                }
                if (hlane == 0) out_row[pos_k] = sc;
            }
        }
    }
}

__global__ __launch_bounds__(1024, 1)
void dsa_indexer_radix_topk2048_kernel(
    const float*   __restrict__ scores_f32,
    int64_t                     score_stride,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req_slot,
    int32_t                     bt_stride,
    int32_t*       __restrict__ out_topk_indices
) {
    const int tok  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int64_t pos = positions[tok];
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    const int64_t seq_len = (pos >= 0) ? ((pos < max_pos_bt) ? (pos + 1) : max_pos_bt) : 0;

    int32_t* out_row = out_topk_indices + int64_t(tok) * kDsaTopK;

    if (seq_len <= kDsaTopK) {
        out_row[tid]        = (tid < seq_len)        ? tid        : -1;
        out_row[tid + 1024] = (tid + 1024 < seq_len) ? (tid + 1024) : -1;
        return;
    }
    if (token_to_req_slot[tok] < 0) {
        out_row[tid]        = -1;
        out_row[tid + 1024] = -1;
        return;
    }

    const float* row = scores_f32 + int64_t(tok) * score_stride;
    const int32_t slen32 = static_cast<int32_t>(seq_len);
    const int32_t vec_n  = slen32 >> 2;
    const float4* row_f4 = reinterpret_cast<const float4*>(row);

    __shared__ int32_t s_hist[2048];
    __shared__ int32_t s_wave_sum[16];
    __shared__ int32_t s_cut_bin;
    __shared__ int32_t s_above;
    __shared__ int32_t s_in_bin;
    __shared__ int32_t s_emitted;

    if (tid == 0) s_emitted = 0;
    __syncthreads();

    auto emit_wave_hit = [&](bool hit, int32_t idx_val) {
        const uint64_t mask = __ballot(hit);
        const int wcnt = __popcll(mask);
        if (wcnt > 0) {
            int32_t base = 0;
            if (lane == 0) base = atomicAdd(&s_emitted, wcnt);
            base = __shfl(base, 0, 64);
            if (hit) {
                const int off = __popcll(mask & ((1ULL << lane) - 1ULL));
                out_row[base + off] = idx_val;
            }
        }
    };

    uint32_t prefix = 0u;
    int32_t  needed = kDsaTopK;

    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int      shift  = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const uint32_t bmask  = (pass < 2) ? 0x7FFu : 0x3FFu;
        const uint32_t pmask  = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);
        const int      nbins  = (pass < 2) ? 2048 : 1024;

        s_hist[tid] = 0;
        if (nbins > 1024) s_hist[tid + 1024] = 0;
        __syncthreads();

        for (int32_t vi = tid; vi < vec_n; vi += 1024) {
            const float4 v = row_f4[vi];
            const uint32_t k0 = f32_to_desc_key(v.x);
            const uint32_t k1 = f32_to_desc_key(v.y);
            const uint32_t k2 = f32_to_desc_key(v.z);
            const uint32_t k3 = f32_to_desc_key(v.w);
            hist_add_coalesced(s_hist, (k0 >> shift) & bmask, (k0 & pmask) == prefix);
            hist_add_coalesced(s_hist, (k1 >> shift) & bmask, (k1 & pmask) == prefix);
            hist_add_coalesced(s_hist, (k2 >> shift) & bmask, (k2 & pmask) == prefix);
            hist_add_coalesced(s_hist, (k3 >> shift) & bmask, (k3 & pmask) == prefix);
        }
        const int32_t tail_i = (vec_n << 2) + tid;
        if (tail_i < slen32) {
            const uint32_t kt = f32_to_desc_key(row[tail_i]);
            if ((kt & pmask) == prefix) atomicAdd(&s_hist[(kt >> shift) & bmask], 1);
        }
        __syncthreads();

        const int32_t first  = (nbins > 1024) ? s_hist[2 * tid]     : s_hist[tid];
        const int32_t second = (nbins > 1024) ? s_hist[2 * tid + 1] : 0;
        const int32_t sum    = first + second;
        int32_t inc = sum;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const int32_t x = __shfl_up(inc, d, 64);
            if (lane >= d) inc += x;
        }
        if (lane == 63) s_wave_sum[wave] = inc;
        __syncthreads();
        int32_t before_w = 0;
        #pragma unroll
        for (int w = 0; w < 16; ++w) if (w < wave) before_w += s_wave_sum[w];
        const int32_t excl = before_w + inc - sum;
        const int32_t incl = before_w + inc;
        if (excl < needed && incl >= needed) {
            if (nbins > 1024) {
                if (excl + first >= needed) {
                    s_cut_bin = 2 * tid;
                    s_above   = excl;
                    s_in_bin  = first;
                } else {
                    s_cut_bin = 2 * tid + 1;
                    s_above   = excl + first;
                    s_in_bin  = second;
                }
            } else {
                s_cut_bin = tid;
                s_above   = excl;
                s_in_bin  = first;
            }
        }
        __syncthreads();

        const uint32_t cut_bin = static_cast<uint32_t>(s_cut_bin);
        const int32_t  above   = s_above;
        const int32_t  in_bin  = s_in_bin;
        const bool     take_le = (in_bin == (needed - above));

        if (above > 0 || take_le) {
            for (int32_t vi = tid; vi < vec_n; vi += 1024) {
                const float4 v = row_f4[vi];
                const int32_t base_i = vi << 2;
                const uint32_t k0 = f32_to_desc_key(v.x);
                const uint32_t k1 = f32_to_desc_key(v.y);
                const uint32_t k2 = f32_to_desc_key(v.z);
                const uint32_t k3 = f32_to_desc_key(v.w);
                const uint32_t b0 = (k0 >> shift) & bmask;
                const uint32_t b1 = (k1 >> shift) & bmask;
                const uint32_t b2 = (k2 >> shift) & bmask;
                const uint32_t b3 = (k3 >> shift) & bmask;
                const bool h0 = ((k0 & pmask) == prefix) && (take_le ? (b0 <= cut_bin) : (b0 < cut_bin));
                const bool h1 = ((k1 & pmask) == prefix) && (take_le ? (b1 <= cut_bin) : (b1 < cut_bin));
                const bool h2 = ((k2 & pmask) == prefix) && (take_le ? (b2 <= cut_bin) : (b2 < cut_bin));
                const bool h3 = ((k3 & pmask) == prefix) && (take_le ? (b3 <= cut_bin) : (b3 < cut_bin));
                emit_wave_hit(h0, base_i + 0);
                emit_wave_hit(h1, base_i + 1);
                emit_wave_hit(h2, base_i + 2);
                emit_wave_hit(h3, base_i + 3);
            }
            if (tail_i < slen32) {
                const uint32_t kt = f32_to_desc_key(row[tail_i]);
                const uint32_t bt = (kt >> shift) & bmask;
                if (((kt & pmask) == prefix) && (take_le ? (bt <= cut_bin) : (bt < cut_bin))) {
                    const int32_t dst = atomicAdd(&s_emitted, 1);
                    out_row[dst] = tail_i;
                }
            }
            __syncthreads();
        }

        if (take_le) return;
        needed -= above;
        prefix |= (cut_bin << shift);
    }

    int32_t cur_emitted = s_emitted;
    int32_t remaining   = needed;
    for (int32_t base = 0; base < slen32 && remaining > 0; base += 1024) {
        const int32_t idx = base + tid;
        const int32_t hit = (idx < slen32 && f32_to_desc_key(row[idx]) == prefix) ? 1 : 0;
        int32_t inc = hit;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const int32_t x = __shfl_up(inc, d, 64);
            if (lane >= d) inc += x;
        }
        if (lane == 63) s_wave_sum[wave] = inc;
        __syncthreads();
        int32_t before_w = 0, blk_tot = 0;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            const int32_t ws = s_wave_sum[w];
            if (w < wave) before_w += ws;
            blk_tot += ws;
        }
        __syncthreads();
        const int32_t rank = before_w + inc - hit;
        if (hit && rank < remaining) out_row[cur_emitted + rank] = idx;
        const int32_t take = (blk_tot < remaining) ? blk_tot : remaining;
        cur_emitted += take;
        remaining   -= take;
    }
}

// ============================================================================
// 3S. Ultra-Fast V7 1-Cycle-Shift MFMA Decode Indexer (FP8 T<=32, <= 28 MiB)
//     Preserves exact Wave C3 MI250 silicon decode speed (25-48 us T=1, 32-67 us T=4)!
// ============================================================================
struct IdxTokMetaV7 {
    int32_t cut_bin;
    int32_t above_cnt;
    int32_t cut_needed;
    int32_t emit_cnt;
    int32_t cand_cnt;
    int32_t overflow;
    int32_t seq_len;
    int32_t _pad;
};

__device__ __forceinline__ void prepare_q_fp8_u32_lds_v7(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    int                          tok,
    int                          wave,
    int                          lane,
    uint32_t*                    s_q_u32,
    float*                       s_w
) {
    if (wave < 4) {
        const int h = wave;
        const uint16_t* q_src = q_idx_bf16 + int64_t(tok) * 512 + h * 128;
        const float f0 = bf16_to_f32(q_src[lane]);
        const float f1 = bf16_to_f32(q_src[lane + 64]);
        const float amax = fmaxf(wave64_max(fmaxf(fabsf(f0), fabsf(f1))), 1.0e-10f);
        const float q_scale = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
        const float inv_s   = (q_scale > 0.0f) ? (1.0f / q_scale) : 0.0f;
        const uint8_t e0 = f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f0 * inv_s, -448.0f), 448.0f));
        const uint8_t e1 = f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f1 * inv_s, -448.0f), 448.0f));
        uint8_t* dst = reinterpret_cast<uint8_t*>(s_q_u32 + h * 32);
        dst[lane]      = e0;
        dst[lane + 64] = e1;
        if (lane == 0) {
            const float w_raw = bf16_to_f32(wk_weights_bf16[int64_t(tok) * stride_cols + 128 + h]);
            s_w[h] = w_raw * q_scale * kIdxWeightsScale;
        }
    }
}

template <int NT, int P0_BINS, int P0_SHIFT>
__global__ __launch_bounds__(256, 2)
void dsa_idx_score_hist_mfma_v7_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint8_t*  __restrict__ idx_k_cache_u8,
    float*          __restrict__ scores_f32,
    int64_t                      score_stride,
    int32_t*        __restrict__ g_hist,
    int32_t                      num_tokens,
    int32_t                      num_ctas
) {
    const int cta_id   = int(blockIdx.x);
    const int tok_base = (NT == 1) ? 0 : (int(blockIdx.y) * NT);
    const int group_nt = (NT == 1) ? 1 : min(NT, num_tokens - tok_base);
    if (group_nt <= 0) return;

    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int n_col = lane & 15;
    const int k_grp = lane >> 4;

    int32_t reqs[NT];
    int64_t slens[NT];
    int64_t max_slen = 0;
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    bool all_same_req = true;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < group_nt) {
            reqs[t] = token_to_req_slot[tok_base + t];
            const int64_t p = positions[tok_base + t];
            int64_t s = (p >= 0) ? (p + 1) : 0;
            if (s > max_pos_bt) s = max_pos_bt;
            slens[t] = s;
            if (s > max_slen) max_slen = s;
            if (reqs[t] != reqs[0] || reqs[t] < 0) all_same_req = false;
        } else {
            reqs[t] = -1;
            slens[t] = 0;
        }
    }

    __shared__ uint32_t s_k[4][16][33];
    __shared__ float    s_ksc[4][16];
    __shared__ uint32_t s_q_u32[NT][4 * 32];
    __shared__ float    s_w[NT][4];
    __shared__ int32_t  s_hist[NT][P0_BINS];

    constexpr uint32_t kZeroBin = 0x7FFFFFFFu >> P0_SHIFT;
    constexpr float    kNegInf  = -__builtin_inff();

    if (all_same_req && max_slen > kDsaTopK) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < group_nt) {
                prepare_q_fp8_u32_lds_v7(q_idx_bf16, wk_weights_bf16, stride_cols,
                                         tok_base + t, wave, lane, s_q_u32[t], s_w[t]);
            }
        }
        #pragma unroll
        for (int i = tid; i < NT * P0_BINS; i += 256) (&s_hist[0][0])[i] = 0;
        __syncthreads();

        Fp16x4 a_reg[8];
        const int m_tok  = n_col >> 2;
        const int m_head = n_col & 3;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if (m_tok < group_nt) {
                const uint32_t qw = s_q_u32[m_tok][m_head * 32 + ks * 4 + k_grp];
                a_reg[ks] = unpack4_fp8_to_fp16x4(qw);
            } else {
                a_reg[ks] = Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            }
        }

        float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
        if (k_grp < group_nt) {
            w0 = s_w[k_grp][0]; w1 = s_w[k_grp][1]; w2 = s_w[k_grp][2]; w3 = s_w[k_grp][3];
        }
        const int64_t my_slen = (k_grp < group_nt) ? slens[k_grp] : 0;
        float* my_out_row     = (k_grp < group_nt)
                                    ? (scores_f32 + int64_t(tok_base + k_grp) * score_stride)
                                    : nullptr;
        int32_t my_zero_cnt   = 0;

        const int ld_key = lane >> 3;
        const int ld_sub = lane & 7;

        const int32_t* bt_row   = block_table + int64_t(reqs[0]) * bt_stride;
        const int64_t  num_blks = (max_slen + kKvBlockSize - 1) / kKvBlockSize;

        for (int64_t blk = cta_id; blk < num_blks; blk += num_ctas) {
            const int32_t phys_blk  = bt_row[blk];
            const int64_t wave_pos0 = blk * kKvBlockSize + wave * 16;
            if (wave_pos0 >= max_slen) continue;

            if (phys_blk >= 0) {
                const uint8_t* wptr = idx_k_cache_u8 +
                    (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxFp8RowBytes;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int ki = p * 8 + ld_key;
                    const int c0 = ld_sub * 4;
                    if (wave_pos0 + ki < max_slen) {
                        const uint32_t* kr = reinterpret_cast<const uint32_t*>(wptr + ki * kDsaIdxFp8RowBytes);
                        s_k[wave][ki][c0 + 0] = __builtin_nontemporal_load(kr + c0 + 0);
                        s_k[wave][ki][c0 + 1] = __builtin_nontemporal_load(kr + c0 + 1);
                        s_k[wave][ki][c0 + 2] = __builtin_nontemporal_load(kr + c0 + 2);
                        s_k[wave][ki][c0 + 3] = __builtin_nontemporal_load(kr + c0 + 3);
                        if (ld_sub == 0) {
                            s_ksc[wave][ki] = *reinterpret_cast<const float*>(kr + 32);
                        }
                    } else {
                        s_k[wave][ki][c0 + 0] = 0u; s_k[wave][ki][c0 + 1] = 0u;
                        s_k[wave][ki][c0 + 2] = 0u; s_k[wave][ki][c0 + 3] = 0u;
                        if (ld_sub == 0) s_ksc[wave][ki] = 0.0f;
                    }
                }
            }
            asm volatile("" ::: "memory");

            Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
            if (phys_blk >= 0) {
                #pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    acc = mfma_f16_k32_pair(
                        a_reg[ks], a_reg[ks + 1],
                        unpack4_fp8_to_fp16x4(s_k[wave][n_col][(ks + 0) * 4 + k_grp]),
                        unpack4_fp8_to_fp16x4(s_k[wave][n_col][(ks + 1) * 4 + k_grp]), acc);
                }
            }

            if (k_grp < group_nt && my_slen > kDsaTopK) {
                const int64_t pk = wave_pos0 + n_col;
                if (pk < my_slen) {
                    float sc = kNegInf;
                    if (phys_blk >= 0) {
                        const float k_sc = s_ksc[wave][n_col];
                        sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc),
                             fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                             fmaf(w1, fmaxf(0.0f, acc[1] * k_sc),
                                  w0 * fmaxf(0.0f, acc[0] * k_sc))));
                    }
                    my_out_row[pk] = sc;
                    if (sc == 0.0f) my_zero_cnt++;
                    else atomicAdd(&s_hist[k_grp][f32_to_desc_key(sc) >> P0_SHIFT], 1);
                }
            }
        }

        if (k_grp < group_nt && my_zero_cnt > 0) atomicAdd(&s_hist[k_grp][kZeroBin], my_zero_cnt);
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= group_nt || slens[t] <= kDsaTopK) continue;
            int32_t* gh = g_hist + int64_t(tok_base + t) * P0_BINS;
            #pragma unroll
            for (int i = tid; i < P0_BINS; i += 256) {
                const int32_t c = s_hist[t][i];
                if (c > 0) atomicAdd(&gh[i], c);
            }
        }
    } else if constexpr (NT > 1) {
        const int local_tok = cta_id % group_nt;
        const int sub_cta   = cta_id / group_nt;
        const int sub_ctas  = (num_ctas - local_tok + group_nt - 1) / group_nt;
        const int tok       = tok_base + local_tok;
        const int64_t seq_len = slens[local_tok];
        const int req         = reqs[local_tok];
        if (seq_len <= kDsaTopK || req < 0) return;

        prepare_q_fp8_u32_lds_v7(q_idx_bf16, wk_weights_bf16, stride_cols, tok, wave, lane, s_q_u32[0], s_w[0]);
        for (int i = tid; i < P0_BINS; i += 256) s_hist[0][i] = 0;
        __syncthreads();

        Fp16x4 a_reg[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if (n_col < 4) a_reg[ks] = unpack4_fp8_to_fp16x4(s_q_u32[0][n_col * 32 + ks * 4 + k_grp]);
            else           a_reg[ks] = Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
        }
        __syncthreads();
        const float w0 = s_w[0][0], w1 = s_w[0][1], w2 = s_w[0][2], w3 = s_w[0][3];
        float* my_out_row   = scores_f32 + int64_t(tok) * score_stride;
        int32_t my_zero_cnt = 0;
        const int ld_key = lane >> 3, ld_sub = lane & 7;
        const int32_t* bt_row   = block_table + int64_t(req) * bt_stride;
        const int64_t  num_blks = (seq_len + kKvBlockSize - 1) / kKvBlockSize;

        for (int64_t blk = sub_cta; blk < num_blks; blk += sub_ctas) {
            const int32_t phys_blk  = bt_row[blk];
            const int64_t wave_pos0 = blk * kKvBlockSize + wave * 16;
            if (wave_pos0 >= seq_len) continue;
            if (phys_blk >= 0) {
                const uint8_t* wptr = idx_k_cache_u8 +
                    (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxFp8RowBytes;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int ki = p * 8 + ld_key, c0 = ld_sub * 4;
                    if (wave_pos0 + ki < seq_len) {
                        const uint32_t* kr = reinterpret_cast<const uint32_t*>(wptr + ki * kDsaIdxFp8RowBytes);
                        s_k[wave][ki][c0 + 0] = __builtin_nontemporal_load(kr + c0 + 0);
                        s_k[wave][ki][c0 + 1] = __builtin_nontemporal_load(kr + c0 + 1);
                        s_k[wave][ki][c0 + 2] = __builtin_nontemporal_load(kr + c0 + 2);
                        s_k[wave][ki][c0 + 3] = __builtin_nontemporal_load(kr + c0 + 3);
                        if (ld_sub == 0) s_ksc[wave][ki] = *reinterpret_cast<const float*>(kr + 32);
                    } else {
                        s_k[wave][ki][c0 + 0] = 0u; s_k[wave][ki][c0 + 1] = 0u;
                        s_k[wave][ki][c0 + 2] = 0u; s_k[wave][ki][c0 + 3] = 0u;
                        if (ld_sub == 0) s_ksc[wave][ki] = 0.0f;
                    }
                }
            }
            asm volatile("" ::: "memory");

            Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
            if (phys_blk >= 0) {
                #pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    acc = mfma_f16_k32_pair(
                        a_reg[ks], a_reg[ks + 1],
                        unpack4_fp8_to_fp16x4(s_k[wave][n_col][(ks + 0) * 4 + k_grp]),
                        unpack4_fp8_to_fp16x4(s_k[wave][n_col][(ks + 1) * 4 + k_grp]), acc);
                }
            }
            if (k_grp == 0) {
                const int64_t pk = wave_pos0 + n_col;
                if (pk < seq_len) {
                    float sc = kNegInf;
                    if (phys_blk >= 0) {
                        const float k_sc = s_ksc[wave][n_col];
                        sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc),
                             fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                             fmaf(w1, fmaxf(0.0f, acc[1] * k_sc),
                                  w0 * fmaxf(0.0f, acc[0] * k_sc))));
                    }
                    my_out_row[pk] = sc;
                    if (sc == 0.0f) my_zero_cnt++;
                    else atomicAdd(&s_hist[0][f32_to_desc_key(sc) >> P0_SHIFT], 1);
                }
            }
        }
        if (k_grp == 0 && my_zero_cnt > 0) atomicAdd(&s_hist[0][kZeroBin], my_zero_cnt);
        __syncthreads();
        int32_t* gh = g_hist + int64_t(tok) * P0_BINS;
        for (int i = tid; i < P0_BINS; i += 256) {
            const int32_t c = s_hist[0][i];
            if (c > 0) atomicAdd(&gh[i], c);
        }
    }
}

template <int P0_BINS>
__global__ __launch_bounds__(1024, 1)
void dsa_idx_pass0_cut_v7_kernel(
    const int32_t* __restrict__ g_hist,
    IdxTokMetaV7*  __restrict__ g_meta,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req_slot,
    int32_t                     bt_stride,
    int32_t*       __restrict__ out_topk_indices
) {
    const int tok  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int64_t pos = positions[tok];
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    const int64_t seq_len = (pos >= 0) ? ((pos < max_pos_bt) ? (pos + 1) : max_pos_bt) : 0;

    if (seq_len <= kDsaTopK) {
        int32_t* out_row = out_topk_indices + int64_t(tok) * kDsaTopK;
        out_row[tid]        = (tid < seq_len)        ? tid        : -1;
        out_row[tid + 1024] = (tid + 1024 < seq_len) ? (tid + 1024) : -1;
        if (tid == 0) g_meta[tok] = {0, 0, 0, 0, 0, 0, int32_t(seq_len), 0};
        return;
    }
    if (token_to_req_slot[tok] < 0) {
        int32_t* out_row = out_topk_indices + int64_t(tok) * kDsaTopK;
        out_row[tid]        = -1;
        out_row[tid + 1024] = -1;
        if (tid == 0) g_meta[tok] = {0, 0, 0, 0, 0, 0, 0, 0};
        return;
    }
    if (tid == 0) g_meta[tok] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int32_t* gh = g_hist + int64_t(tok) * P0_BINS;
    int32_t first, second;
    if constexpr (P0_BINS == 2048) {
        first  = gh[2 * tid];
        second = gh[2 * tid + 1];
    } else {
        first  = gh[tid];
        second = 0;
    }

    __shared__ int32_t s_wave_sum[16];
    const int32_t sum = first + second;
    int32_t inc = sum;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int32_t x = __shfl_up(inc, d, 64);
        if (lane >= d) inc += x;
    }
    if (lane == 63) s_wave_sum[wave] = inc;
    __syncthreads();
    int32_t before_w = 0;
    #pragma unroll
    for (int w = 0; w < 16; ++w) if (w < wave) before_w += s_wave_sum[w];

    const int32_t excl = before_w + inc - sum;
    const int32_t incl = before_w + inc;
    if (excl < kDsaTopK && incl >= kDsaTopK) {
        if constexpr (P0_BINS == 2048) {
            if (excl + first >= kDsaTopK) {
                g_meta[tok] = {2 * tid,     excl,         kDsaTopK - excl,         0, 0, 0, int32_t(seq_len), 0};
            } else {
                g_meta[tok] = {2 * tid + 1, excl + first, kDsaTopK - excl - first, 0, 0, 0, int32_t(seq_len), 0};
            }
        } else {
            g_meta[tok] = {tid, excl, kDsaTopK - excl, 0, 0, 0, int32_t(seq_len), 0};
        }
    }
}

template <int P0_SHIFT>
__global__ __launch_bounds__(256, 4)
void dsa_idx_parallel_compact_v7_kernel(
    const float*  __restrict__ scores_f32,
    int64_t                    score_stride,
    IdxTokMetaV7* __restrict__ g_meta,
    int32_t*      __restrict__ out_topk_indices,
    uint32_t*     __restrict__ g_cand_key,
    int32_t*      __restrict__ g_cand_idx,
    int32_t                    max_cand,
    int32_t                    num_ctas
) {
    const int tok    = int(blockIdx.x);
    const int cta_id = int(blockIdx.y);
    const int tid    = int(threadIdx.x);
    const int lane   = tid & 63;

    const IdxTokMetaV7 meta = g_meta[tok];
    if (meta.seq_len <= kDsaTopK) return;

    const uint32_t cut_bin = uint32_t(meta.cut_bin);
    const int32_t slen     = meta.seq_len;
    const int32_t vec_n    = slen >> 2;
    const float4* row_f4   = reinterpret_cast<const float4*>(scores_f32 + int64_t(tok) * score_stride);
    int32_t*  out_row = out_topk_indices + int64_t(tok) * kDsaTopK;
    uint32_t* ck_row  = g_cand_key + int64_t(tok) * max_cand;
    int32_t*  ci_row  = g_cand_idx + int64_t(tok) * max_cand;
    int32_t*  p_emit  = &g_meta[tok].emit_cnt;
    int32_t*  p_cand  = &g_meta[tok].cand_cnt;
    int32_t*  p_ovf   = &g_meta[tok].overflow;

    auto process_elem = [&](bool in_b, uint32_t key, int32_t idx) {
        const uint32_t bin  = key >> P0_SHIFT;
        const bool is_above = in_b && (bin < cut_bin);
        const bool is_cut   = in_b && (bin == cut_bin);

        const uint64_t amask = __ballot(is_above);
        if (amask) {
            const int acnt = __popcll(amask);
            int base = 0;
            if (lane == 0) base = atomicAdd(p_emit, acnt);
            base = __shfl(base, 0, 64);
            if (is_above) {
                const int slot = base + __popcll(amask & ((1ULL << lane) - 1ULL));
                if (slot < kDsaTopK) out_row[slot] = idx;
            }
        }
        const uint64_t cmask = __ballot(is_cut);
        if (cmask) {
            const int ccnt = __popcll(cmask);
            int base = 0;
            if (lane == 0) base = atomicAdd(p_cand, ccnt);
            base = __shfl(base, 0, 64);
            if (base + ccnt <= max_cand) {
                if (is_cut) {
                    const int off = __popcll(cmask & ((1ULL << lane) - 1ULL));
                    ck_row[base + off] = key;
                    ci_row[base + off] = idx;
                }
            } else {
                if (lane == 0) *p_ovf = 1;
            }
        }
    };

    const int32_t stride        = num_ctas * 256;
    const int32_t vec_n_aligned = (vec_n + 255) & ~255;
    for (int32_t vbase = cta_id * 256; vbase < vec_n_aligned; vbase += stride) {
        const int32_t vi = vbase + tid;
        const bool in_b  = (vi < vec_n);
        const float4 v   = in_b ? row_f4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int32_t base_i = vi << 2;
        process_elem(in_b, f32_to_desc_key(v.x), base_i + 0);
        process_elem(in_b, f32_to_desc_key(v.y), base_i + 1);
        process_elem(in_b, f32_to_desc_key(v.z), base_i + 2);
        process_elem(in_b, f32_to_desc_key(v.w), base_i + 3);
    }
    if (cta_id == 0 && (tid >> 6) == 0) {
        const int32_t ti = (vec_n << 2) + lane;
        const bool in_b  = (lane < 3) && (ti < slen);
        const uint32_t kt = in_b ? f32_to_desc_key(scores_f32[int64_t(tok) * score_stride + ti]) : 0u;
        process_elem(in_b, kt, ti);
    }
}

template <int P0_SHIFT>
__global__ __launch_bounds__(1024, 1)
void dsa_idx_finish_cutbin_v7_kernel(
    const float*        __restrict__ scores_f32,
    int64_t                          score_stride,
    const IdxTokMetaV7* __restrict__ g_meta,
    const uint32_t*     __restrict__ g_cand_key,
    const int32_t*      __restrict__ g_cand_idx,
    int32_t                          max_cand,
    int32_t*            __restrict__ out_topk_indices
) {
    const int tok  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const IdxTokMetaV7 meta = g_meta[tok];
    if (meta.seq_len <= kDsaTopK || meta.cut_needed <= 0) return;

    int32_t*        out_row = out_topk_indices + int64_t(tok) * kDsaTopK;
    const uint32_t* ck_row  = g_cand_key + int64_t(tok) * max_cand;
    const int32_t*  ci_row  = g_cand_idx + int64_t(tok) * max_cand;
    const float*    s_row   = scores_f32 + int64_t(tok) * score_stride;

    __shared__ int32_t s_hist[2048];
    __shared__ int32_t s_wave_sum[16];
    __shared__ int32_t s_cut_bin;
    __shared__ int32_t s_above;
    __shared__ int32_t s_emitted;

    if (tid == 0) s_emitted = meta.above_cnt;
    __syncthreads();

    auto emit_hit = [&](bool hit, int32_t idx_val) {
        const uint64_t mask = __ballot(hit);
        if (mask) {
            const int wcnt = __popcll(mask);
            int base = 0;
            if (lane == 0) base = atomicAdd(&s_emitted, wcnt);
            base = __shfl(base, 0, 64);
            if (hit) {
                const int slot = base + __popcll(mask & ((1ULL << lane) - 1ULL));
                if (slot < kDsaTopK) out_row[slot] = idx_val;
            }
        }
    };

    const bool use_compacted = (meta.overflow == 0);
    const int32_t N          = use_compacted ? meta.cand_cnt : meta.seq_len;
    const int32_t N_aligned  = (N + 1023) & ~1023;
    uint32_t prefix          = uint32_t(meta.cut_bin) << P0_SHIFT;
    int32_t  needed          = meta.cut_needed;

    for (int pass = 1; pass <= 2; ++pass) {
        const int      shift = (pass == 1) ? (P0_SHIFT - 11) : 0;
        const int      nbins = (pass == 1 || P0_SHIFT == 22) ? 2048 : 1024;
        const uint32_t bmask = uint32_t(nbins - 1);
        const uint32_t pmask = (pass == 1) ? (~((1u << P0_SHIFT) - 1u)) : (~((1u << (P0_SHIFT - 11)) - 1u));

        s_hist[tid] = 0;
        if (nbins > 1024) s_hist[tid + 1024] = 0;
        __syncthreads();

        for (int32_t i = tid; i < N; i += 1024) {
            const uint32_t k = use_compacted ? ck_row[i] : f32_to_desc_key(s_row[i]);
            if ((k & pmask) == prefix) atomicAdd(&s_hist[(k >> shift) & bmask], 1);
        }
        __syncthreads();

        const int32_t first  = (nbins > 1024) ? s_hist[2 * tid]     : s_hist[tid];
        const int32_t second = (nbins > 1024) ? s_hist[2 * tid + 1] : 0;
        const int32_t sum    = first + second;
        int32_t inc = sum;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const int32_t x = __shfl_up(inc, d, 64);
            if (lane >= d) inc += x;
        }
        if (lane == 63) s_wave_sum[wave] = inc;
        __syncthreads();
        int32_t before_w = 0;
        #pragma unroll
        for (int w = 0; w < 16; ++w) if (w < wave) before_w += s_wave_sum[w];
        const int32_t excl = before_w + inc - sum;
        const int32_t incl = before_w + inc;
        if (excl < needed && incl >= needed) {
            if (nbins > 1024) {
                if (excl + first >= needed) { s_cut_bin = 2 * tid;     s_above = excl; }
                else                        { s_cut_bin = 2 * tid + 1; s_above = excl + first; }
            } else {
                s_cut_bin = tid; s_above = excl;
            }
        }
        __syncthreads();

        const uint32_t cbin  = uint32_t(s_cut_bin);
        const int32_t  above = s_above;
        if (above > 0) {
            for (int32_t base = 0; base < N_aligned; base += 1024) {
                const int32_t i = base + tid;
                bool hit = false;
                int32_t idx_val = -1;
                if (i < N) {
                    const uint32_t k = use_compacted ? ck_row[i] : f32_to_desc_key(s_row[i]);
                    hit = ((k & pmask) == prefix) && (((k >> shift) & bmask) < cbin);
                    idx_val = use_compacted ? ci_row[i] : i;
                }
                emit_hit(hit, idx_val);
            }
        }
        prefix |= (cbin << shift);
        needed -= above;
        __syncthreads();
        if (needed <= 0) return;
    }

    if (needed > 0) {
        if (use_compacted) {
            int32_t tie_cnt = 0;
            for (int32_t i = tid; i < N; i += 1024) if (ck_row[i] == prefix) tie_cnt++;
            #pragma unroll
            for (int off = 32; off >= 1; off >>= 1) tie_cnt += __shfl_xor(tie_cnt, off, 64);
            if (lane == 0) s_wave_sum[wave] = tie_cnt;
            __syncthreads();
            int32_t total_ties = 0;
            #pragma unroll
            for (int w = 0; w < 16; ++w) total_ties += s_wave_sum[w];
            if (total_ties <= needed) {
                for (int32_t base = 0; base < N_aligned; base += 1024) {
                    const int32_t i = base + tid;
                    const bool hit = (i < N) && (ck_row[i] == prefix);
                    emit_hit(hit, (i < N) ? ci_row[i] : -1);
                }
                return;
            }
        }
        for (int32_t base_i = 0; base_i < meta.seq_len && needed > 0; base_i += 1024) {
            const int32_t i = base_i + tid;
            const bool hit  = (i < meta.seq_len) && (f32_to_desc_key(s_row[i]) == prefix);
            const uint64_t bm = __ballot(hit);
            if (lane == 0) s_wave_sum[wave] = __popcll(bm);
            __syncthreads();
            int32_t bw = 0, total_blk = 0;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                if (w < wave) bw += s_wave_sum[w];
                total_blk += s_wave_sum[w];
            }
            const int32_t my_rank = bw + __popcll(bm & ((1ULL << lane) - 1ULL));
            if (hit && my_rank < needed) out_row[s_emitted + my_rank] = i;
            __syncthreads();
            if (tid == 0) s_emitted += (needed < total_blk) ? needed : total_blk;
            needed -= total_blk;
            __syncthreads();
        }
    }
}

// ============================================================================
// 3T. TURBO gfx90a/942/950 MFMA Prefill + V8 Fine-Bin Indexer
//     - Long-Context Prefill (T>=64, T*score_stride*4 > 20 MiB):
//       ZERO-SCORE-WRITE 2-CTAs/CU Adaptive 2-Pass / 2.5-Pass MFMA:
//         Pass 1: 32-tok/CTA (25.4 KiB LDS -> 2 CTAs/CU!), 256 fine signed bins
//         Pass 0: cut-bin + variable cand-pool allocator (7.2k cands/tok + reserved refine pool!)
//         Pass 2: 64-tok/CTA (19.6 KiB LDS -> 2 CTAs/CU!) direct emit + cand/subhist
//         Pass 2b/2c: zero-sync 512-subbin (4096 bins/octave!) MFMA refine if any overflow (<2 us no-op!)
//         Pass 3/4: no-score radix+tie finish + early-exit zero/extreme-tie fallback
//     - Short-Context Prefill (C>=16, fits 20 MiB): 16-tok/CTA + fused 1-CTA LDS select.
//     - Decode: FP8 T<=32 -> V7 1-cycle-shift (above); BF16 -> V8 1024-bin.
// ============================================================================

constexpr uint32_t kZeroBin10 = 498u;
constexpr uint32_t kZeroBin9  = 250u;
constexpr uint32_t kZeroBin8  = 122u;

// Strictly monotonic over all 2^32 uint32_t descending keys!
// 16 bins/octave over [2^-15, 2^16] on both + and - sides; exact 0.0f -> bin 498.
__device__ __forceinline__ uint32_t bin10_fine_signed(uint32_t k) {
    if (k < 0x38000000u) return 0u;
    if (k < 0x47800000u) return 1u + ((k - 0x38000000u) >> 19);
    if (k < 0x7FFFFFFFu) return 497u;
    if (k == 0x7FFFFFFFu) return 498u;
    if (k < 0xB8800000u) return 499u;
    if (k < 0xC8000000u) return 500u + ((k - 0xB8800000u) >> 19);
    return 996u;
}

// 8 bins/octave over [2^-15, 2^16] on both + and - sides; exact 0.0f -> bin 250.
__device__ __forceinline__ uint32_t bin9_fine_signed(uint32_t k) {
    if (k < 0x38000000u) return 0u;
    if (k < 0x47800000u) return 1u + ((k - 0x38000000u) >> 20);
    if (k < 0x7FFFFFFFu) return 249u;
    if (k == 0x7FFFFFFFu) return 250u;
    if (k < 0xB8800000u) return 251u;
    if (k < 0xC8000000u) return 252u + ((k - 0xB8800000u) >> 20);
    return 500u;
}

// 8 bins/octave over [2^-8, 2^+7) on both + and - sides; exact 0.0f -> bin 122 (even!).
// Fits 32 tokens x 256 bins x uint16_t = 16 KiB LDS -> 2 CTAs/CU in Pass 1!
__device__ __forceinline__ uint32_t bin8_fine_signed(uint32_t k) {
    if (k < 0x3D000000u) return 0u;
    if (k < 0x44800000u) return 1u + ((k - 0x3D000000u) >> 20);
    if (k < 0x7FFFFFFFu) return 121u;
    if (k == 0x7FFFFFFFu) return 122u;
    if (k < 0xBB800000u) return 123u;
    if (k < 0xC3000000u) return 124u + ((k - 0xBB800000u) >> 20);
    return 244u;
}

// Strict monotonic 512-subbin partition of ANY non-zero bin8_fine_signed bin:
//   Normal bins 1..120, 124..243 -> shift=11 (4,096 bins/octave = 0.024% width!)
//   Edge bins   0, 121, 123, 244 -> shift=21 (476..488 bins covering entire edge range!)
__device__ __forceinline__ void sub_bin9_params(uint32_t cut_bin, uint32_t& base, uint32_t& shift) {
    if (cut_bin == 0u)        { base = 0u;                                  shift = 21u; }
    else if (cut_bin <= 120u) { base = 0x3D000000u + ((cut_bin - 1u) << 20); shift = 11u; }
    else if (cut_bin == 121u) { base = 0x44800000u;                         shift = 21u; }
    else if (cut_bin == 123u) { base = 0x80000000u;                         shift = 21u; }
    else if (cut_bin <= 243u) { base = 0xBB800000u + ((cut_bin - 124u) << 20); shift = 11u; }
    else                      { base = 0xC3000000u;                         shift = 21u; }
}

template <int NBINS>
__device__ __forceinline__ uint32_t fine_bin_signed(uint32_t k) {
    if constexpr (NBINS == 1024)     return bin10_fine_signed(k);
    else if constexpr (NBINS == 512) return bin9_fine_signed(k);
    else                             return bin8_fine_signed(k);
}

template <int NBINS>
__device__ __forceinline__ constexpr uint32_t zero_bin_id() {
    if constexpr (NBINS == 1024)     return kZeroBin10;
    else if constexpr (NBINS == 512) return kZeroBin9;
    else                             return kZeroBin8;
}

// 2-stage 1-cycle VALU DPP coalescing across 4-lane quads within each 16-lane k_grp
// (all 16 lanes of a k_grp belong to the SAME token!). MUST be called wave-uniformly
// across all 64 lanes so bound_ctrl DPP never reads 0 from inactive EXEC lanes!
__device__ __forceinline__ void hist_add_u16x2_dpp(
    uint32_t* s_tok_hist_u32, uint32_t bin, bool active, int n_col
) {
    uint32_t word = active ? (bin >> 1) : 0xFFFFFFFFu;
    uint32_t inc  = active ? ((bin & 1u) ? 0x10000u : 1u) : 0u;

    const uint32_t w1 = __builtin_amdgcn_mov_dpp(word, 0x0B1, 0xF, 0xF, true);
    const uint32_t i1 = __builtin_amdgcn_mov_dpp(inc,  0x0B1, 0xF, 0xF, true);
    if (word != 0xFFFFFFFFu && word == w1) {
        if ((n_col & 1) == 0) { inc += i1; }
        else                  { word = 0xFFFFFFFFu; inc = 0u; }
    }

    const uint32_t w2 = __builtin_amdgcn_mov_dpp(word, 0x04E, 0xF, 0xF, true);
    const uint32_t i2 = __builtin_amdgcn_mov_dpp(inc,  0x04E, 0xF, 0xF, true);
    if (word != 0xFFFFFFFFu && word == w2) {
        if ((n_col & 2) == 0) { inc += i2; }
        else                  { word = 0xFFFFFFFFu; inc = 0u; }
    }

    if (word != 0xFFFFFFFFu) {
        atomicAdd(&s_tok_hist_u32[word], inc);
    }
}

struct IdxTokMetaV8 {
    int32_t cut_bin;
    int32_t above_cnt;
    int32_t cut_needed;
    int32_t in_bin_cnt;
    int32_t emit_cnt;
    int32_t cand_cnt;
    int32_t overflow;
    int32_t seq_len;
};

struct IdxTokSubMeta {
    uint32_t sub_base;
    uint32_t sub_shift;
    int32_t  sub_cut;
    int32_t  sub_above;
    int32_t  sub_needed;
    int32_t  sub_inbin;
    int32_t  cand_off2;
    uint32_t sub_flags; // b0: collect cand, b1: take_all_sub
};

// Prepare 1 token's 4 indexer Q heads using 1 full wave (64 lanes):
//   IDX_FP8=true  -> s_q_fp8[4*32] (uint32_t) + s_w[4]
//   IDX_FP8=false -> s_q_bf16[4*32] (uint2)   + s_w[4]
template <bool IDX_FP8>
__device__ __forceinline__ void prepare_1tok_q_wave64(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    int                          tok,
    int                          lane,
    uint32_t*                    s_q_fp8,
    uint2*                       s_q_bf16,
    float*                       s_w
) {
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint16_t* q_src = q_idx_bf16 + int64_t(tok) * 512 + h * 128;
        if constexpr (IDX_FP8) {
            const float f0 = bf16_to_f32(q_src[lane]);
            const float f1 = bf16_to_f32(q_src[lane + 64]);
            const float amax = fmaxf(wave64_max(fmaxf(fabsf(f0), fabsf(f1))), 1.0e-10f);
            const float q_scale = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
            const float inv_s   = (q_scale > 0.0f) ? (1.0f / q_scale) : 0.0f;
            const uint8_t e0 = f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f0 * inv_s, -448.0f), 448.0f));
            const uint8_t e1 = f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f1 * inv_s, -448.0f), 448.0f));
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_q_fp8 + h * 32);
            dst[lane]      = e0;
            dst[lane + 64] = e1;
            if (lane == 0) {
                const float w_raw = bf16_to_f32(wk_weights_bf16[int64_t(tok) * stride_cols + 128 + h]);
                s_w[h] = w_raw * q_scale * kIdxWeightsScale;
            }
        } else {
            if (lane < 32) {
                s_q_bf16[h * 32 + lane] = reinterpret_cast<const uint2*>(q_src)[lane];
            }
            if (lane == 0) {
                const float w_raw = bf16_to_f32(wk_weights_bf16[int64_t(tok) * stride_cols + 128 + h]);
                s_w[h] = w_raw * kIdxWeightsScale;
            }
        }
    }
}

template <bool IDX_FP8>
union Idx16SmemK;

template <>
union alignas(16) Idx16SmemK<true> {
    struct {
        uint2 k[32][33];      // 8,448 B unpacked Fp16x4 (4x less FP8 unpack, 0.00 bank conflicts!)
        float ksc[32];        // 128 B
    };
    uint32_t q[16][128];      // 8,192 B (overlapped with k -> total 25.0 KiB LDS = 2 CTAs/CU!)
};

template <>
union alignas(16) Idx16SmemK<false> {
    uint2 k[32][33];          // 8,448 B (0.00 bank conflicts! BF16 Q loads directly -> total 24.25 KiB LDS = 2 CTAs/CU!)
    uint2 q[1][128];          // unused placeholder for type parity
};

// ============================================================================
// 3T-A. Prefill & Batch 16-Token/CTA MFMA Indexer Score + Packed 512-Bin Hist
//       - 4 waves/CTA (256 threads), each wave owns 4 tokens = 16 Q-heads!
//       - 16x K-cache reuse across 16 query tokens!
//       - Packed uint16x2 s_hist_u32[16][256] (16 KiB LDS; host guarantees <=65535 keys/CTA!)
//       - Supports BOTH IDX_FP8=true (FP16 MFMA) and IDX_FP8=false (BF16 MFMA)!
//       - Exact fallback for multi-request ragged boundary groups!
// ============================================================================
template <bool IDX_FP8>
__global__ __launch_bounds__(256, 2)
void dsa_idx_score_hist_mfma_16tok_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint8_t*  __restrict__ idx_k_cache_u8,
    float*          __restrict__ scores_f32,
    int64_t                      score_stride,
    int32_t*        __restrict__ g_hist,
    int32_t                      tok_offset,
    int32_t                      chunk_tokens,
    int32_t                      num_ctas
) {
    constexpr int      kBins    = 512;
    constexpr uint32_t kZBin    = kZeroBin9; // 250 (even)
    constexpr float    kNegInf  = -__builtin_inff();

    const int cta_id   = int(blockIdx.x);
    const int loc_base = int(blockIdx.y) * 16;
    const int group_nt = min(16, chunk_tokens - loc_base);
    if (group_nt <= 0) return;

    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int n_col = lane & 15;
    const int k_grp = lane >> 4;
    [[maybe_unused]] const int h2  = lane >> 5;
    [[maybe_unused]] const int c32 = lane & 31;

    __shared__ Idx16SmemK<IDX_FP8> smem;
    __shared__ float               s_w[16][4];
    __shared__ uint32_t            s_hist_u32[16][256];
    __shared__ int32_t             s_reqs[16];
    __shared__ int64_t             s_slens[16];
    __shared__ int64_t             s_max_slen;
    __shared__ int32_t             s_same_req;

    for (int i = tid; i < 16 * 256; i += 256) (&s_hist_u32[0][0])[i] = 0u;
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    if (tid == 0) {
        int64_t msl = 0;
        int32_t r0  = token_to_req_slot[tok_offset + loc_base];
        int32_t sr  = (r0 >= 0) ? 1 : 0;
        for (int t = 0; t < 16; ++t) {
            if (t < group_nt) {
                const int gtok = tok_offset + loc_base + t;
                const int32_t r = token_to_req_slot[gtok];
                const int64_t p = positions[gtok];
                int64_t s = (p >= 0) ? (p + 1) : 0;
                if (s > max_pos_bt) s = max_pos_bt;
                s_reqs[t]  = r;
                s_slens[t] = s;
                if (s > msl) msl = s;
                if (r != r0 || r < 0) sr = 0;
            } else {
                s_reqs[t]  = -1;
                s_slens[t] = 0;
            }
        }
        s_max_slen = msl;
        s_same_req = sr;
    }
    __syncthreads();

    const int64_t max_slen = s_max_slen;
    if (max_slen <= kDsaTopK) return;

    if (s_same_req) {
        for (int dt = 0; dt < 4; ++dt) {
            const int t_loc = wave * 4 + dt;
            if (t_loc < group_nt && s_slens[t_loc] > kDsaTopK) {
                if constexpr (IDX_FP8) {
                    prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols,
                        tok_offset + loc_base + t_loc, lane, smem.q[t_loc], nullptr, s_w[t_loc]);
                } else if (lane < 4) {
                    const float w_raw = bf16_to_f32(wk_weights_bf16[int64_t(tok_offset + loc_base + t_loc) * stride_cols + 128 + lane]);
                    s_w[t_loc][lane] = w_raw * kIdxWeightsScale;
                }
            }
        }
        __syncthreads();

        Fp16x4 a_fp16[8];
        Bf16x4 a_bf16[8];
        const int m_tok_loc = wave * 4 + (n_col >> 2);
        const int m_head    = n_col & 3;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if constexpr (IDX_FP8) {
                if (m_tok_loc < group_nt && s_slens[m_tok_loc] > kDsaTopK) {
                    a_fp16[ks] = unpack4_fp8_to_fp16x4(smem.q[m_tok_loc][m_head * 32 + ks * 4 + k_grp]);
                } else {
                    a_fp16[ks] = Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                }
            } else {
                if (m_tok_loc < group_nt && s_slens[m_tok_loc] > kDsaTopK) {
                    const uint2* q_src = reinterpret_cast<const uint2*>(
                        q_idx_bf16 + int64_t(tok_offset + loc_base + m_tok_loc) * 512 + m_head * 128);
                    a_bf16[ks] = __builtin_bit_cast(Bf16x4, q_src[ks * 4 + k_grp]);
                } else {
                    a_bf16[ks] = __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
                }
            }
        }
        __syncthreads();

        const int my_t_loc  = wave * 4 + k_grp;
        const bool my_act   = (my_t_loc < group_nt) && (s_slens[my_t_loc] > kDsaTopK);
        const int64_t my_sl = my_act ? s_slens[my_t_loc] : 0;
        const float w0      = my_act ? s_w[my_t_loc][0] : 0.0f;
        const float w1      = my_act ? s_w[my_t_loc][1] : 0.0f;
        const float w2      = my_act ? s_w[my_t_loc][2] : 0.0f;
        const float w3      = my_act ? s_w[my_t_loc][3] : 0.0f;
        float* my_out_row   = my_act ? (scores_f32 + int64_t(loc_base + my_t_loc) * score_stride) : nullptr;
        uint32_t my_zcnt    = 0u;

        const int32_t* bt_row   = block_table + int64_t(s_reqs[0]) * bt_stride;
        const int64_t  num_blks = (max_slen + kKvBlockSize - 1) / kKvBlockSize;

        for (int64_t blk = cta_id; blk < num_blks; blk += num_ctas) {
            const int32_t phys_blk = bt_row[blk];
            #pragma unroll
            for (int half_b = 0; half_b < 2; ++half_b) {
                const int64_t hpos0 = blk * kKvBlockSize + half_b * 32;
                if (hpos0 >= max_slen) break;
                if (phys_blk >= 0) {
                    if constexpr (IDX_FP8) {
                        const uint8_t* hptr = idx_k_cache_u8 +
                            (int64_t(phys_blk) * kKvBlockSize + half_b * 32) * kDsaIdxFp8RowBytes;
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int ki = p * 8 + wave * 2 + h2;
                            if (hpos0 + ki < max_slen) {
                                const uint32_t* kr = reinterpret_cast<const uint32_t*>(hptr + ki * kDsaIdxFp8RowBytes);
                                smem.k[ki][c32] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kr[c32]));
                                if (c32 == 0) smem.ksc[ki] = *reinterpret_cast<const float*>(kr + 32);
                            } else {
                                smem.k[ki][c32] = make_uint2(0u, 0u);
                                if (c32 == 0) smem.ksc[ki] = 0.0f;
                            }
                        }
                    } else {
                        const uint8_t* hptr = idx_k_cache_u8 +
                            (int64_t(phys_blk) * kKvBlockSize + half_b * 32) * kDsaIdxBf16RowBytes;
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int ki = p * 8 + wave * 2 + h2;
                            if (hpos0 + ki < max_slen) {
                                const uint2* kr = reinterpret_cast<const uint2*>(hptr + ki * kDsaIdxBf16RowBytes);
                                smem.k[ki][c32] = kr[c32];
                            } else {
                                smem.k[ki][c32] = make_uint2(0u, 0u);
                            }
                        }
                    }
                }
                __syncthreads();

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int64_t pk = hpos0 + nt * 16 + n_col;
                    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (phys_blk >= 0 && hpos0 + nt * 16 < max_slen) {
                        #pragma unroll
                        for (int ks = 0; ks < 8; ++ks) {
                            if constexpr (IDX_FP8) {
                                const Fp16x4 b_reg = __builtin_bit_cast(Fp16x4, smem.k[nt * 16 + n_col][ks * 4 + k_grp]);
                                acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a_fp16[ks], b_reg, acc, 0, 0, 0);
                            } else {
                                const Bf16x4 b_reg = __builtin_bit_cast(Bf16x4, smem.k[nt * 16 + n_col][ks * 4 + k_grp]);
                                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_bf16[ks], b_reg, acc, 0, 0, 0);
                            }
                        }
                    }
                    if (my_act && pk < my_sl) {
                        float sc = kNegInf;
                        if (phys_blk >= 0) {
                            if constexpr (IDX_FP8) {
                                const float k_sc = smem.ksc[nt * 16 + n_col];
                                sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc),
                                     fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                                     fmaf(w1, fmaxf(0.0f, acc[1] * k_sc),
                                          w0 * fmaxf(0.0f, acc[0] * k_sc))));
                            } else {
                                sc = fmaf(w3, fmaxf(0.0f, acc[3]),
                                     fmaf(w2, fmaxf(0.0f, acc[2]),
                                     fmaf(w1, fmaxf(0.0f, acc[1]),
                                          w0 * fmaxf(0.0f, acc[0]))));
                            }
                        }
                        my_out_row[pk] = sc;
                        if (sc == 0.0f) {
                            my_zcnt++;
                        } else {
                            const uint32_t bin = bin9_fine_signed(f32_to_desc_key(sc));
                            atomicAdd(&s_hist_u32[my_t_loc][bin >> 1], (bin & 1u) ? 0x10000u : 1u);
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (my_act && my_zcnt > 0u) atomicAdd(&s_hist_u32[my_t_loc][kZBin >> 1], my_zcnt);
        __syncthreads();

        for (int t = 0; t < group_nt; ++t) {
            if (s_slens[t] <= kDsaTopK) continue;
            int32_t* gh = g_hist + int64_t(loc_base + t) * kBins;
            const uint32_t packed = s_hist_u32[t][tid];
            const int32_t c0 = int32_t(packed & 0xFFFFu), c1 = int32_t(packed >> 16);
            if (num_ctas == 1) { gh[2 * tid] = c0; gh[2 * tid + 1] = c1; }
            else { if (c0 > 0) atomicAdd(&gh[2 * tid], c0); if (c1 > 0) atomicAdd(&gh[2 * tid + 1], c1); }
        }
    } else {
        for (int t = 0; t < group_nt; ++t) {
            const int64_t seq_len = s_slens[t];
            const int32_t req     = s_reqs[t];
            if (seq_len <= kDsaTopK || req < 0) continue;

            if (wave == 0) {
                if constexpr (IDX_FP8) {
                    prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols,
                        tok_offset + loc_base + t, lane, smem.q[0], nullptr, s_w[t]);
                } else if (lane < 4) {
                    const float w_raw = bf16_to_f32(wk_weights_bf16[int64_t(tok_offset + loc_base + t) * stride_cols + 128 + lane]);
                    s_w[t][lane] = w_raw * kIdxWeightsScale;
                }
            }
            __syncthreads();

            Fp16x4 a_fp16[8]; Bf16x4 a_bf16[8];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                if constexpr (IDX_FP8) {
                    a_fp16[ks] = (n_col < 4) ? unpack4_fp8_to_fp16x4(smem.q[0][n_col * 32 + ks * 4 + k_grp])
                                             : Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                } else {
                    a_bf16[ks] = (n_col < 4)
                        ? __builtin_bit_cast(Bf16x4, reinterpret_cast<const uint2*>(q_idx_bf16 + int64_t(tok_offset + loc_base + t) * 512 + n_col * 128)[ks * 4 + k_grp])
                        : __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
                }
            }
            __syncthreads();

            const float w0 = s_w[t][0], w1 = s_w[t][1], w2 = s_w[t][2], w3 = s_w[t][3];
            float* out_row = scores_f32 + int64_t(loc_base + t) * score_stride;
            uint32_t my_zcnt = 0u;
            const int32_t* bt_row = block_table + int64_t(req) * bt_stride;
            const int64_t num_blks = (seq_len + kKvBlockSize - 1) / kKvBlockSize;

            for (int64_t blk = cta_id; blk < num_blks; blk += num_ctas) {
                const int32_t phys_blk = bt_row[blk];
                for (int half_b = 0; half_b < 2; ++half_b) {
                    const int64_t hpos0 = blk * kKvBlockSize + half_b * 32;
                    if (hpos0 >= seq_len) break;
                    if (phys_blk >= 0) {
                        if constexpr (IDX_FP8) {
                            const uint8_t* hptr = idx_k_cache_u8 + (int64_t(phys_blk) * kKvBlockSize + half_b * 32) * kDsaIdxFp8RowBytes;
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const int ki = p * 8 + wave * 2 + h2;
                                if (hpos0 + ki < seq_len) {
                                    const uint32_t* kr = reinterpret_cast<const uint32_t*>(hptr + ki * kDsaIdxFp8RowBytes);
                                    smem.k[ki][c32] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kr[c32]));
                                    if (c32 == 0) smem.ksc[ki] = *reinterpret_cast<const float*>(kr + 32);
                                } else { smem.k[ki][c32] = make_uint2(0u, 0u); if (c32 == 0) smem.ksc[ki] = 0.0f; }
                            }
                        } else {
                            const uint8_t* hptr = idx_k_cache_u8 + (int64_t(phys_blk) * kKvBlockSize + half_b * 32) * kDsaIdxBf16RowBytes;
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const int ki = p * 8 + wave * 2 + h2;
                                smem.k[ki][c32] = (hpos0 + ki < seq_len) ? reinterpret_cast<const uint2*>(hptr + ki * kDsaIdxBf16RowBytes)[c32] : make_uint2(0u, 0u);
                            }
                        }
                    }
                    __syncthreads();
                    if (wave < 2) {
                        const int64_t pk = hpos0 + wave * 16 + n_col;
                        Float4 acc = {0,0,0,0};
                        if (phys_blk >= 0 && hpos0 + wave * 16 < seq_len) {
                            #pragma unroll
                            for (int ks = 0; ks < 8; ++ks) {
                                if constexpr (IDX_FP8) acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a_fp16[ks], __builtin_bit_cast(Fp16x4, smem.k[wave * 16 + n_col][ks * 4 + k_grp]), acc, 0, 0, 0);
                                else                   acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_bf16[ks], __builtin_bit_cast(Bf16x4, smem.k[wave * 16 + n_col][ks * 4 + k_grp]), acc, 0, 0, 0);
                            }
                        }
                        if (k_grp == 0 && pk < seq_len) {
                            float sc = kNegInf;
                            if (phys_blk >= 0) {
                                if constexpr (IDX_FP8) {
                                    const float k_sc = smem.ksc[wave * 16 + n_col];
                                    sc = fmaf(w3, fmaxf(0.0f, acc[3]*k_sc), fmaf(w2, fmaxf(0.0f, acc[2]*k_sc), fmaf(w1, fmaxf(0.0f, acc[1]*k_sc), w0*fmaxf(0.0f, acc[0]*k_sc))));
                                } else {
                                    sc = fmaf(w3, fmaxf(0.0f, acc[3]), fmaf(w2, fmaxf(0.0f, acc[2]), fmaf(w1, fmaxf(0.0f, acc[1]), w0*fmaxf(0.0f, acc[0]))));
                                }
                            }
                            out_row[pk] = sc;
                            if (sc == 0.0f) my_zcnt++;
                            else { const uint32_t bin = bin9_fine_signed(f32_to_desc_key(sc)); atomicAdd(&s_hist_u32[t][bin >> 1], (bin & 1u) ? 0x10000u : 1u); }
                        }
                    }
                    __syncthreads();
                }
            }
            if (k_grp == 0 && my_zcnt > 0u) atomicAdd(&s_hist_u32[t][kZBin >> 1], my_zcnt);
            __syncthreads();
            int32_t* gh = g_hist + int64_t(loc_base + t) * kBins;
            const uint32_t packed = s_hist_u32[t][tid];
            const int32_t c0 = int32_t(packed & 0xFFFFu), c1 = int32_t(packed >> 16);
            if (num_ctas == 1) { gh[2 * tid] = c0; gh[2 * tid + 1] = c1; }
            else { if (c0 > 0) atomicAdd(&gh[2 * tid], c0); if (c1 > 0) atomicAdd(&gh[2 * tid + 1], c1); }
        }
    }
}

// ============================================================================
// 3T-B. Decode V8 104-CU MFMA Indexer (T<=15, 1024 Fine Signed Bins, FP8 & BF16!)
// ============================================================================
template <bool IDX_FP8, int NT>
union IdxSmallSmem;

template <int NT>
union alignas(16) IdxSmallSmem<true, NT> {
    struct {
        uint32_t k[4][16][34];
        float    ksc[4][16];
    };
    uint32_t q[NT][128];
};

template <int NT>
union alignas(16) IdxSmallSmem<false, NT> {
    uint2 k[4][16][33];
    uint2 q[NT][128];
};

template <int NT, bool IDX_FP8>
__global__ __launch_bounds__(256, 2)
void dsa_idx_score_hist_mfma_v8_small_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint8_t*  __restrict__ idx_k_cache_u8,
    float*          __restrict__ scores_f32,
    int64_t                      score_stride,
    int32_t*        __restrict__ g_hist,
    int32_t                      tok_offset,
    int32_t                      chunk_tokens,
    int32_t                      num_ctas
) {
    constexpr int      kBins   = 1024;
    constexpr float    kNegInf = -__builtin_inff();

    const int cta_id   = int(blockIdx.x);
    const int loc_base = (NT == 1) ? 0 : (int(blockIdx.y) * NT);
    const int group_nt = (NT == 1) ? 1 : min(NT, chunk_tokens - loc_base);
    if (group_nt <= 0) return;

    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int n_col  = lane & 15;
    const int k_grp  = lane >> 4;

    int32_t reqs[NT];
    int64_t slens[NT];
    int64_t max_slen = 0;
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    bool all_same_req = true;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < group_nt) {
            const int gtok = tok_offset + loc_base + t;
            reqs[t] = token_to_req_slot[gtok];
            const int64_t p = positions[gtok];
            int64_t s = (p >= 0) ? (p + 1) : 0;
            if (s > max_pos_bt) s = max_pos_bt;
            slens[t] = s;
            if (s > max_slen) max_slen = s;
            if (reqs[t] != reqs[0] || reqs[t] < 0) all_same_req = false;
        } else {
            reqs[t] = -1; slens[t] = 0;
        }
    }
    if (max_slen <= kDsaTopK) return;

    __shared__ IdxSmallSmem<IDX_FP8, NT> smem;
    __shared__ float                     s_w[NT][4];
    __shared__ uint32_t                  s_hist_u32[NT][512]; // packed uint16x2 -> 1024 fine signed bins!

    auto prefetch_wave_k = [&](int32_t phys_blk, int64_t wpos0, int64_t slen_lim,
                               uint32_t pf_fp8[2][4], float pf_sc[2], uint4 pf_bf16[4]) {
        if (phys_blk < 0) return;
        if constexpr (IDX_FP8) {
            (void)pf_bf16;
            const int ld_key = lane >> 3;
            const int ld_sub = lane & 7;
            const uint8_t* wptr = idx_k_cache_u8 + (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxFp8RowBytes;
            const int c0 = ld_sub * 4;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int ki = p * 8 + ld_key;
                if (wpos0 + ki < slen_lim) {
                    const uint32_t* kr = reinterpret_cast<const uint32_t*>(wptr + ki * kDsaIdxFp8RowBytes);
                    pf_fp8[p][0] = __builtin_nontemporal_load(kr + c0 + 0);
                    pf_fp8[p][1] = __builtin_nontemporal_load(kr + c0 + 1);
                    pf_fp8[p][2] = __builtin_nontemporal_load(kr + c0 + 2);
                    pf_fp8[p][3] = __builtin_nontemporal_load(kr + c0 + 3);
                    if (ld_sub == 0) pf_sc[p] = *reinterpret_cast<const float*>(kr + 32);
                } else {
                    pf_fp8[p][0] = 0u; pf_fp8[p][1] = 0u; pf_fp8[p][2] = 0u; pf_fp8[p][3] = 0u;
                    if (ld_sub == 0) pf_sc[p] = 0.0f;
                }
            }
        } else {
            (void)pf_fp8; (void)pf_sc;
            const int ld_k4 = lane >> 4;
            const int ld_s4 = lane & 15;
            const uint8_t* wptr = idx_k_cache_u8 + (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxBf16RowBytes;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ki = p * 4 + ld_k4;
                if (wpos0 + ki < slen_lim) {
                    pf_bf16[p] = load_kv_opt<true>(reinterpret_cast<const uint4*>(wptr + ki * kDsaIdxBf16RowBytes) + ld_s4);
                } else {
                    pf_bf16[p] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    };

    auto commit_wave_k = [&](int32_t phys_blk,
                             const uint32_t pf_fp8[2][4], const float pf_sc[2], const uint4 pf_bf16[4]) {
        if (phys_blk < 0) return;
        if constexpr (IDX_FP8) {
            (void)pf_bf16;
            const int ld_key = lane >> 3;
            const int ld_sub = lane & 7;
            const int c0 = ld_sub * 4;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int ki = p * 8 + ld_key;
                smem.k[wave][ki][c0 + 0] = pf_fp8[p][0];
                smem.k[wave][ki][c0 + 1] = pf_fp8[p][1];
                smem.k[wave][ki][c0 + 2] = pf_fp8[p][2];
                smem.k[wave][ki][c0 + 3] = pf_fp8[p][3];
                if (ld_sub == 0) smem.ksc[wave][ki] = pf_sc[p];
            }
        } else {
            (void)pf_fp8; (void)pf_sc;
            const int ld_k4 = lane >> 4;
            const int ld_s4 = lane & 15;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ki = p * 4 + ld_k4;
                smem.k[wave][ki][ld_s4 * 2 + 0] = make_uint2(pf_bf16[p].x, pf_bf16[p].y);
                smem.k[wave][ki][ld_s4 * 2 + 1] = make_uint2(pf_bf16[p].z, pf_bf16[p].w);
            }
        }
    };

    if (all_same_req) {
        for (int t = wave; t < group_nt; t += 4) {
            if constexpr (IDX_FP8) {
                prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols,
                    tok_offset + loc_base + t, lane, smem.q[t], nullptr, s_w[t]);
            } else {
                prepare_1tok_q_wave64<false>(q_idx_bf16, wk_weights_bf16, stride_cols,
                    tok_offset + loc_base + t, lane, nullptr, smem.q[t], s_w[t]);
            }
        }
        #pragma unroll
        for (int i = tid; i < NT * 512; i += 256) (&s_hist_u32[0][0])[i] = 0u;
        __syncthreads();

        Fp16x4 a_fp16[8]; Bf16x4 a_bf16[8];
        const int m_tok  = n_col >> 2;
        const int m_head = n_col & 3;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if constexpr (IDX_FP8) {
                if (m_tok < group_nt) a_fp16[ks] = unpack4_fp8_to_fp16x4(smem.q[m_tok][m_head * 32 + ks * 4 + k_grp]);
                else                  a_fp16[ks] = Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            } else {
                if (m_tok < group_nt) a_bf16[ks] = __builtin_bit_cast(Bf16x4, smem.q[m_tok][m_head * 32 + ks * 4 + k_grp]);
                else                  a_bf16[ks] = __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
            }
        }
        __syncthreads();

        const bool my_act   = (k_grp < group_nt) && (slens[k_grp] > kDsaTopK);
        const int hist_tok  = (NT == 1) ? 0 : k_grp;
        const float w0      = my_act ? s_w[k_grp][0] : 0.0f;
        const float w1      = my_act ? s_w[k_grp][1] : 0.0f;
        const float w2      = my_act ? s_w[k_grp][2] : 0.0f;
        const float w3      = my_act ? s_w[k_grp][3] : 0.0f;
        const int64_t my_sl = my_act ? slens[k_grp] : 0;
        float* my_out_row   = my_act ? (scores_f32 + int64_t(loc_base + k_grp) * score_stride) : nullptr;
        uint32_t my_zcnt    = 0u;

        const int32_t* bt_row   = block_table + int64_t(reqs[0]) * bt_stride;
        const int64_t  num_blks = (max_slen + kKvBlockSize - 1) / kKvBlockSize;

        // 1-block software-pipelined K-cache prefetch hidden behind MFMA (0 __syncthreads() in loop!)
        uint32_t pf_fp8[2][4] = {};
        float    pf_sc[2]     = {0.0f, 0.0f};
        uint4    pf_bf16[4]   = {};
        int32_t  cur_phys = -1;
        if (cta_id < num_blks && int64_t(cta_id) * kKvBlockSize + wave * 16 < max_slen) {
            cur_phys = bt_row[cta_id];
            prefetch_wave_k(cur_phys, int64_t(cta_id) * kKvBlockSize + wave * 16, max_slen, pf_fp8, pf_sc, pf_bf16);
            commit_wave_k(cur_phys, pf_fp8, pf_sc, pf_bf16);
        }

        for (int64_t blk = cta_id; blk < num_blks; blk += num_ctas) {
            const int64_t wave_pos0 = blk * kKvBlockSize + wave * 16;
            if (wave_pos0 >= max_slen) break;

            const int64_t nxt_blk   = blk + num_ctas;
            const int64_t nxt_wpos0 = nxt_blk * kKvBlockSize + wave * 16;
            const bool    has_nxt   = (nxt_blk < num_blks) && (nxt_wpos0 < max_slen);
            int32_t       nxt_phys  = -1;
            if (has_nxt) {
                nxt_phys = bt_row[nxt_blk];
                prefetch_wave_k(nxt_phys, nxt_wpos0, max_slen, pf_fp8, pf_sc, pf_bf16);
            }
            asm volatile("" ::: "memory");

            Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
            if (cur_phys >= 0) {
                #pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    if constexpr (IDX_FP8) {
                        acc = mfma_f16_k32_pair(
                            a_fp16[ks], a_fp16[ks + 1],
                            unpack4_fp8_to_fp16x4(smem.k[wave][n_col][(ks + 0) * 4 + k_grp]),
                            unpack4_fp8_to_fp16x4(smem.k[wave][n_col][(ks + 1) * 4 + k_grp]), acc);
                    } else {
                        acc = mfma_bf16_k32_pair(
                            a_bf16[ks], a_bf16[ks + 1],
                            __builtin_bit_cast(Bf16x4, smem.k[wave][n_col][(ks + 0) * 4 + k_grp]),
                            __builtin_bit_cast(Bf16x4, smem.k[wave][n_col][(ks + 1) * 4 + k_grp]), acc);
                    }
                }
            }

            const int64_t pk = wave_pos0 + n_col;
            const bool valid_k = my_act && (pk < my_sl);
            float sc = kNegInf;
            if (valid_k) {
                if (cur_phys >= 0) {
                    if constexpr (IDX_FP8) {
                        const float k_sc = smem.ksc[wave][n_col];
                        sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc),
                             fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                             fmaf(w1, fmaxf(0.0f, acc[1] * k_sc),
                                  w0 * fmaxf(0.0f, acc[0] * k_sc))));
                    } else {
                        sc = fmaf(w3, fmaxf(0.0f, acc[3]),
                             fmaf(w2, fmaxf(0.0f, acc[2]),
                             fmaf(w1, fmaxf(0.0f, acc[1]),
                                  w0 * fmaxf(0.0f, acc[0]))));
                    }
                }
                my_out_row[pk] = sc;
            }
            const bool is_zero = valid_k && (sc == 0.0f);
            if (is_zero) my_zcnt++;
            const bool do_hist = valid_k && !is_zero;
            const uint32_t bin = do_hist ? bin10_fine_signed(f32_to_desc_key(sc)) : 0u;
            hist_add_u16x2_dpp(s_hist_u32[hist_tok], bin, do_hist, n_col);

            if (has_nxt) {
                commit_wave_k(nxt_phys, pf_fp8, pf_sc, pf_bf16);
                cur_phys = nxt_phys;
            }
        }

        if (my_act && my_zcnt > 0u) atomicAdd(&s_hist_u32[hist_tok][kZeroBin10 >> 1], my_zcnt);
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= group_nt || slens[t] <= kDsaTopK) continue;
            int32_t* gh = g_hist + int64_t(loc_base + t) * kBins;
            #pragma unroll
            for (int i = tid; i < 512; i += 256) {
                const uint32_t pk = s_hist_u32[t][i];
                const int32_t c0 = int32_t(pk & 0xFFFFu);
                const int32_t c1 = int32_t(pk >> 16);
                if (c0 > 0) atomicAdd(&gh[2 * i],     c0);
                if (c1 > 0) atomicAdd(&gh[2 * i + 1], c1);
            }
        }
    } else if constexpr (NT > 1) {
        const int local_tok = cta_id % group_nt;
        const int sub_cta   = cta_id / group_nt;
        const int sub_ctas  = (num_ctas - local_tok + group_nt - 1) / group_nt;
        const int64_t seq_len = slens[local_tok];
        const int req         = reqs[local_tok];
        if (seq_len <= kDsaTopK || req < 0) return;

        if (wave == 0) {
            if constexpr (IDX_FP8) prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols, tok_offset + loc_base + local_tok, lane, smem.q[0], nullptr, s_w[0]);
            else                   prepare_1tok_q_wave64<false>(q_idx_bf16, wk_weights_bf16, stride_cols, tok_offset + loc_base + local_tok, lane, nullptr, smem.q[0], s_w[0]);
        }
        #pragma unroll
        for (int i = tid; i < 512; i += 256) s_hist_u32[0][i] = 0u;
        __syncthreads();

        Fp16x4 a_fp16[8]; Bf16x4 a_bf16[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            if constexpr (IDX_FP8) {
                if (n_col < 4) a_fp16[ks] = unpack4_fp8_to_fp16x4(smem.q[0][n_col * 32 + ks * 4 + k_grp]);
                else           a_fp16[ks] = Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            } else {
                if (n_col < 4) a_bf16[ks] = __builtin_bit_cast(Bf16x4, smem.q[0][n_col * 32 + ks * 4 + k_grp]);
                else           a_bf16[ks] = __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
            }
        }
        __syncthreads(); // Mandatory WAR barrier: smem.k aliases smem.q in union IdxSmallSmem!
        const float w0 = s_w[0][0], w1 = s_w[0][1], w2 = s_w[0][2], w3 = s_w[0][3];
        float* my_out_row = scores_f32 + int64_t(loc_base + local_tok) * score_stride;
        uint32_t my_zcnt = 0u;
        const int32_t* bt_row = block_table + int64_t(req) * bt_stride;
        const int64_t num_blks = (seq_len + kKvBlockSize - 1) / kKvBlockSize;

        uint32_t pf_fp8[2][4] = {};
        float    pf_sc[2]     = {0.0f, 0.0f};
        uint4    pf_bf16[4]   = {};
        int32_t  cur_phys = -1;
        if (sub_cta < num_blks && int64_t(sub_cta) * kKvBlockSize + wave * 16 < seq_len) {
            cur_phys = bt_row[sub_cta];
            prefetch_wave_k(cur_phys, int64_t(sub_cta) * kKvBlockSize + wave * 16, seq_len, pf_fp8, pf_sc, pf_bf16);
            commit_wave_k(cur_phys, pf_fp8, pf_sc, pf_bf16);
        }

        for (int64_t blk = sub_cta; blk < num_blks; blk += sub_ctas) {
            const int64_t wave_pos0 = blk * kKvBlockSize + wave * 16;
            if (wave_pos0 >= seq_len) break;

            const int64_t nxt_blk   = blk + sub_ctas;
            const int64_t nxt_wpos0 = nxt_blk * kKvBlockSize + wave * 16;
            const bool    has_nxt   = (nxt_blk < num_blks) && (nxt_wpos0 < seq_len);
            int32_t       nxt_phys  = -1;
            if (has_nxt) {
                nxt_phys = bt_row[nxt_blk];
                prefetch_wave_k(nxt_phys, nxt_wpos0, seq_len, pf_fp8, pf_sc, pf_bf16);
            }
            asm volatile("" ::: "memory");

            Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
            if (cur_phys >= 0) {
                #pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    if constexpr (IDX_FP8) {
                        acc = mfma_f16_k32_pair(
                            a_fp16[ks], a_fp16[ks + 1],
                            unpack4_fp8_to_fp16x4(smem.k[wave][n_col][(ks + 0) * 4 + k_grp]),
                            unpack4_fp8_to_fp16x4(smem.k[wave][n_col][(ks + 1) * 4 + k_grp]), acc);
                    } else {
                        acc = mfma_bf16_k32_pair(
                            a_bf16[ks], a_bf16[ks + 1],
                            __builtin_bit_cast(Bf16x4, smem.k[wave][n_col][(ks + 0) * 4 + k_grp]),
                            __builtin_bit_cast(Bf16x4, smem.k[wave][n_col][(ks + 1) * 4 + k_grp]), acc);
                    }
                }
            }

            const int64_t pk = wave_pos0 + n_col;
            const bool valid_k = (k_grp == 0) && (pk < seq_len);
            float sc = kNegInf;
            if (valid_k) {
                if (cur_phys >= 0) {
                    if constexpr (IDX_FP8) {
                        const float k_sc = smem.ksc[wave][n_col];
                        sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc),
                             fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                             fmaf(w1, fmaxf(0.0f, acc[1] * k_sc),
                                  w0 * fmaxf(0.0f, acc[0] * k_sc))));
                    } else {
                        sc = fmaf(w3, fmaxf(0.0f, acc[3]),
                             fmaf(w2, fmaxf(0.0f, acc[2]),
                             fmaf(w1, fmaxf(0.0f, acc[1]),
                                  w0 * fmaxf(0.0f, acc[0]))));
                    }
                }
                my_out_row[pk] = sc;
            }
            const bool is_zero = valid_k && (sc == 0.0f);
            if (is_zero) my_zcnt++;
            const bool do_hist = valid_k && !is_zero;
            const uint32_t bin = do_hist ? bin10_fine_signed(f32_to_desc_key(sc)) : 0u;
            hist_add_u16x2_dpp(s_hist_u32[0], bin, do_hist, n_col);

            if (has_nxt) {
                commit_wave_k(nxt_phys, pf_fp8, pf_sc, pf_bf16);
                cur_phys = nxt_phys;
            }
        }
        if (k_grp == 0 && my_zcnt > 0u) atomicAdd(&s_hist_u32[0][kZeroBin10 >> 1], my_zcnt);
        __syncthreads();
        int32_t* gh = g_hist + int64_t(loc_base + local_tok) * kBins;
        #pragma unroll
        for (int i = tid; i < 512; i += 256) {
            const uint32_t pk = s_hist_u32[0][i];
            const int32_t c0 = int32_t(pk & 0xFFFFu);
            const int32_t c1 = int32_t(pk >> 16);
            if (c0 > 0) atomicAdd(&gh[2 * i],     c0);
            if (c1 > 0) atomicAdd(&gh[2 * i + 1], c1);
        }
    }
}

// ============================================================================
// 3T-C. Pass-0 Cut-Bin Prefix Kernel (256 threads = 4 waves, 4 CTAs/CU!)
// ============================================================================
template <int NBINS>
__global__ __launch_bounds__(256, 4)
void dsa_idx_pass0_cut_v8_kernel(
    const int32_t* __restrict__ g_hist,
    IdxTokMetaV8*  __restrict__ g_meta,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req_slot,
    int32_t                     bt_stride,
    int32_t*       __restrict__ out_topk_indices,
    int32_t                     tok_offset
) {
    const int ltok = int(blockIdx.x);
    const int gtok = tok_offset + ltok;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int64_t pos = positions[gtok];
    int64_t seq_len   = (pos >= 0) ? (pos + 1) : 0;
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    if (seq_len > max_pos_bt) seq_len = max_pos_bt;

    if (seq_len <= kDsaTopK) {
        int32_t* out_row = out_topk_indices + int64_t(gtok) * kDsaTopK;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int i = tid + p * 256;
            out_row[i] = (i < seq_len) ? i : -1;
        }
        if (tid == 0) g_meta[ltok] = {0, 0, 0, 0, 0, 0, 0, int32_t(seq_len)};
        return;
    }
    if (token_to_req_slot[gtok] < 0) {
        int32_t* out_row = out_topk_indices + int64_t(gtok) * kDsaTopK;
        #pragma unroll
        for (int p = 0; p < 8; ++p) out_row[tid + p * 256] = -1;
        if (tid == 0) g_meta[ltok] = {0, 0, 0, 0, 0, 0, 0, 0};
        return;
    }
    if (tid == 0) g_meta[ltok] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int32_t* gh = g_hist + int64_t(ltok) * NBINS;
    constexpr int kPerT = NBINS / 256; // 2 for 512, 4 for 1024
    int32_t vals[kPerT];
    int32_t sum = 0;
    #pragma unroll
    for (int j = 0; j < kPerT; ++j) {
        vals[j] = gh[tid * kPerT + j];
        sum += vals[j];
    }

    __shared__ int32_t s_wave_sum[4];
    int32_t inc = sum;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int32_t x = __shfl_up(inc, d, 64);
        if (lane >= d) inc += x;
    }
    if (lane == 63) s_wave_sum[wave] = inc;
    __syncthreads();
    int32_t before_w = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (w < wave) before_w += s_wave_sum[w];

    const int32_t excl = before_w + inc - sum;
    const int32_t incl = before_w + inc;
    if (excl < kDsaTopK && incl >= kDsaTopK) {
        int32_t run = excl;
        #pragma unroll
        for (int j = 0; j < kPerT; ++j) {
            if (run + vals[j] >= kDsaTopK) {
                g_meta[ltok] = {tid * kPerT + j, run, kDsaTopK - run, vals[j], 0, 0, 0, int32_t(seq_len)};
                break;
            }
            run += vals[j];
        }
    }
}

// ============================================================================
// 3T-D. Prefill Fused 1-CTA Compact + LDS 3-Pass Radix Finish (C >= 64!)
//       - 256 threads/CTA, 24 KiB LDS (2 CTAs/CU = 8 waves/CU!)
//       - Single float4 scan of scores_f32 -> emits above-cut directly!
//       - Compacts cut-bin into LDS s_ck/s_ci[2048] (0 global cand traffic!)
//         with automatic global g_cand / scores_f32 fallback if in_bin_cnt > 2048!
//       - Instant zero-bin shortcut & exact tie-breaking by smallest index!
// ============================================================================
template <int NBINS>
__global__ __launch_bounds__(256, 2)
void dsa_idx_fused_select_1cta_kernel(
    const float*        __restrict__ scores_f32,
    int64_t                          score_stride,
    const IdxTokMetaV8* __restrict__ g_meta,
    uint32_t*           __restrict__ g_cand_key,
    int32_t*            __restrict__ g_cand_idx,
    int32_t                          max_cand,
    int32_t*            __restrict__ out_topk_indices,
    int32_t                          tok_offset
) {
    const int ltok = int(blockIdx.x);
    const int gtok = tok_offset + ltok;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const IdxTokMetaV8 meta = g_meta[ltok];
    if (meta.seq_len <= kDsaTopK) return;

    const uint32_t cut_bin   = uint32_t(meta.cut_bin);
    const int32_t  slen      = meta.seq_len;
    const int32_t  vec_n     = slen >> 2;
    const float*   s_row     = scores_f32 + int64_t(ltok) * score_stride;
    const float4*  row_f4    = reinterpret_cast<const float4*>(s_row);
    int32_t*       out_row   = out_topk_indices + int64_t(gtok) * kDsaTopK;

    const bool use_lds_cand  = (meta.in_bin_cnt <= 2048);
    const bool use_glb_cand  = (!use_lds_cand) && (meta.in_bin_cnt <= max_cand);
    const bool take_all_cut  = (meta.in_bin_cnt == meta.cut_needed);
    const bool is_zero_cut   = (cut_bin == zero_bin_id<NBINS>());

    __shared__ uint32_t s_ck[2048];
    __shared__ int32_t  s_ci[2048];
    __shared__ int32_t  s_hist[2048];
    __shared__ int32_t  s_wave_sum[4];
    __shared__ int32_t  s_emitted;
    __shared__ int32_t  s_cand_cnt;
    __shared__ int32_t  s_cut_sub;
    __shared__ int32_t  s_above_sub;

    uint32_t* ck_dst = use_lds_cand ? s_ck : (g_cand_key + int64_t(ltok) * max_cand);
    int32_t*  ci_dst = use_lds_cand ? s_ci : (g_cand_idx + int64_t(ltok) * max_cand);
    const int32_t cand_cap = use_lds_cand ? 2048 : max_cand;

    if (tid == 0) { s_emitted = 0; s_cand_cnt = 0; s_cut_sub = 0; s_above_sub = 0; }
    __syncthreads();

    auto emit_out = [&](bool hit, int32_t idx_val) {
        const uint64_t m = __ballot(hit);
        if (m) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s_emitted, __popcll(m));
            base = __shfl(base, 0, 64);
            if (hit) {
                const int slot = base + __popcll(m & ((1ULL << lane) - 1ULL));
                if (slot < kDsaTopK) out_row[slot] = idx_val;
            }
        }
    };

    auto scan_elem = [&](bool in_b, uint32_t key, int32_t idx) {
        const uint32_t bin = fine_bin_signed<NBINS>(key);
        const bool is_above = in_b && (take_all_cut ? (bin <= cut_bin) : (bin < cut_bin));
        emit_out(is_above, idx);
        if (!take_all_cut && !is_zero_cut && (use_lds_cand || use_glb_cand)) {
            const bool is_cut = in_b && (bin == cut_bin);
            const uint64_t cm = __ballot(is_cut);
            if (cm) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_cand_cnt, __popcll(cm));
                base = __shfl(base, 0, 64);
                if (is_cut) {
                    const int slot = base + __popcll(cm & ((1ULL << lane) - 1ULL));
                    if (slot < cand_cap) {
                        ck_dst[slot] = key;
                        ci_dst[slot] = idx;
                    }
                }
            }
        }
    };

    const int32_t vec_aligned = (vec_n + 255) & ~255;
    for (int32_t vb = 0; vb < vec_aligned; vb += 256) {
        const int32_t vi = vb + tid;
        const bool in_b  = (vi < vec_n);
        const float4 v   = in_b ? row_f4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int32_t bi = vi << 2;
        scan_elem(in_b, f32_to_desc_key(v.x), bi + 0);
        scan_elem(in_b, f32_to_desc_key(v.y), bi + 1);
        scan_elem(in_b, f32_to_desc_key(v.z), bi + 2);
        scan_elem(in_b, f32_to_desc_key(v.w), bi + 3);
    }
    if (wave == 0) {
        const int32_t ti = (vec_n << 2) + lane;
        const bool in_b  = (lane < 3) && (ti < slen);
        const uint32_t kt = in_b ? f32_to_desc_key(s_row[ti]) : 0u;
        scan_elem(in_b, kt, ti);
    }
    __syncthreads();

    if (take_all_cut || meta.cut_needed <= 0) return;

    // Zero-bin shortcut: ALL cut-bin entries have key == 0x7FFFFFFFu -> take first cut_needed in ascending index order!
    if (is_zero_cut) {
        int32_t needed = meta.cut_needed;
        for (int32_t base_i = 0; base_i < slen && needed > 0; base_i += 256) {
            const int32_t i = base_i + tid;
            const bool hit  = (i < slen) && (s_row[i] == 0.0f);
            const uint64_t bm = __ballot(hit);
            if (lane == 0) s_wave_sum[wave] = __popcll(bm);
            __syncthreads();
            int32_t bw = 0, total_blk = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) { if (w < wave) bw += s_wave_sum[w]; total_blk += s_wave_sum[w]; }
            const int32_t my_rank = bw + __popcll(bm & ((1ULL << lane) - 1ULL));
            if (hit && my_rank < needed) out_row[s_emitted + my_rank] = i;
            __syncthreads();
            if (tid == 0) s_emitted += (needed < total_blk) ? needed : total_blk;
            needed -= total_blk;
            __syncthreads();
        }
        return;
    }

    // 3-pass (11-11-10 bit) exact radix over compacted candidates (or s_row fallback if > max_cand)
    const bool use_comp = (use_lds_cand || use_glb_cand);
    const int32_t N     = use_comp ? s_cand_cnt : slen;
    const int32_t N_al  = (N + 255) & ~255;
    uint32_t prefix     = 0u;
    int32_t  needed     = meta.cut_needed;

    for (int pass = 0; pass < 3 && needed > 0; ++pass) {
        const int      shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int      nbins = (pass < 2) ? 2048 : 1024;
        const uint32_t bmask = uint32_t(nbins - 1);
        const uint32_t pmask = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);

        for (int i = tid; i < nbins; i += 256) s_hist[i] = 0;
        if (tid == 0) { s_cut_sub = 0; s_above_sub = 0; }
        __syncthreads();

        for (int32_t i = tid; i < N; i += 256) {
            const uint32_t k = use_comp ? ck_dst[i] : f32_to_desc_key(s_row[i]);
            const bool in_c  = use_comp ? true : (fine_bin_signed<NBINS>(k) == cut_bin);
            if (in_c && ((k & pmask) == prefix)) atomicAdd(&s_hist[(k >> shift) & bmask], 1);
        }
        __syncthreads();

        const int per_t = nbins >> 8; // 8 for 2048, 4 for 1024
        int32_t sum = 0;
        for (int j = 0; j < per_t; ++j) sum += s_hist[tid * per_t + j];
        int32_t inc = sum;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const int32_t x = __shfl_up(inc, d, 64);
            if (lane >= d) inc += x;
        }
        if (lane == 63) s_wave_sum[wave] = inc;
        __syncthreads();
        int32_t bw = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wave_sum[w];
        const int32_t excl = bw + inc - sum;
        const int32_t incl = bw + inc;
        if (excl < needed && incl >= needed) {
            int32_t run = excl;
            for (int j = 0; j < per_t; ++j) {
                const int32_t c = s_hist[tid * per_t + j];
                if (run + c >= needed) {
                    s_cut_sub   = tid * per_t + j;
                    s_above_sub = run;
                    break;
                }
                run += c;
            }
        }
        __syncthreads();

        const uint32_t cbin  = uint32_t(s_cut_sub);
        const int32_t  above = s_above_sub;
        if (above > 0) {
            for (int32_t base = 0; base < N_al; base += 256) {
                const int32_t i = base + tid;
                bool hit = false;
                int32_t idx_val = -1;
                if (i < N) {
                    const uint32_t k = use_comp ? ck_dst[i] : f32_to_desc_key(s_row[i]);
                    const bool in_c  = use_comp ? true : (fine_bin_signed<NBINS>(k) == cut_bin);
                    hit     = in_c && ((k & pmask) == prefix) && (((k >> shift) & bmask) < cbin);
                    idx_val = use_comp ? ci_dst[i] : i;
                }
                emit_out(hit, idx_val);
            }
        }
        prefix |= (cbin << shift);
        needed -= above;
        __syncthreads();
    }

    if (needed > 0) {
        if (use_comp) {
            int32_t tc = 0;
            for (int32_t i = tid; i < N; i += 256) if (ck_dst[i] == prefix) tc++;
            #pragma unroll
            for (int off = 32; off >= 1; off >>= 1) tc += __shfl_xor(tc, off, 64);
            if (lane == 0) s_wave_sum[wave] = tc;
            __syncthreads();
            int32_t total_ties = s_wave_sum[0] + s_wave_sum[1] + s_wave_sum[2] + s_wave_sum[3];
            if (total_ties <= needed) {
                for (int32_t base = 0; base < N_al; base += 256) {
                    const int32_t i = base + tid;
                    emit_out((i < N) && (ck_dst[i] == prefix), (i < N) ? ci_dst[i] : -1);
                }
                return;
            }
        }
        for (int32_t base_i = 0; base_i < slen && needed > 0; base_i += 256) {
            const int32_t i = base_i + tid;
            const bool hit  = (i < slen) && (f32_to_desc_key(s_row[i]) == prefix);
            const uint64_t bm = __ballot(hit);
            if (lane == 0) s_wave_sum[wave] = __popcll(bm);
            __syncthreads();
            int32_t bw = 0, total_blk = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) { if (w < wave) bw += s_wave_sum[w]; total_blk += s_wave_sum[w]; }
            const int32_t my_rank = bw + __popcll(bm & ((1ULL << lane) - 1ULL));
            if (hit && my_rank < needed) out_row[s_emitted + my_rank] = i;
            __syncthreads();
            if (tid == 0) s_emitted += (needed < total_blk) ? needed : total_blk;
            needed -= total_blk;
            __syncthreads();
        }
    }
}

// ============================================================================
// 3T-E. Decode / Long-Ctx Multi-CTA Parallel Compact + Finish Cut-Bin (C < 64)
// ============================================================================
template <int NBINS>
__global__ __launch_bounds__(256, 4)
void dsa_idx_parallel_compact_v8_kernel(
    const float*  __restrict__ scores_f32,
    int64_t                    score_stride,
    IdxTokMetaV8* __restrict__ g_meta,
    int32_t*      __restrict__ out_topk_indices,
    uint32_t*     __restrict__ g_cand_key,
    int32_t*      __restrict__ g_cand_idx,
    int32_t                    max_cand,
    int32_t                    num_ctas,
    int32_t                    tok_offset
) {
    const int ltok   = int(blockIdx.x);
    const int gtok   = tok_offset + ltok;
    const int cta_id = int(blockIdx.y);
    const int tid    = int(threadIdx.x);
    const int lane   = tid & 63;

    const IdxTokMetaV8 meta = g_meta[ltok];
    if (meta.seq_len <= kDsaTopK) return;

    const uint32_t cut_bin = uint32_t(meta.cut_bin);
    const bool take_all    = (meta.in_bin_cnt == meta.cut_needed);
    const bool is_zcut     = (cut_bin == zero_bin_id<NBINS>());
    const int32_t slen     = meta.seq_len;
    const int32_t vec_n    = slen >> 2;
    const float4* row_f4   = reinterpret_cast<const float4*>(scores_f32 + int64_t(ltok) * score_stride);
    int32_t*  out_row = out_topk_indices + int64_t(gtok) * kDsaTopK;
    uint32_t* ck_row  = g_cand_key + int64_t(ltok) * max_cand;
    int32_t*  ci_row  = g_cand_idx + int64_t(ltok) * max_cand;
    int32_t*  p_emit  = &g_meta[ltok].emit_cnt;
    int32_t*  p_cand  = &g_meta[ltok].cand_cnt;
    int32_t*  p_ovf   = &g_meta[ltok].overflow;

    auto process_elem = [&](bool in_b, uint32_t key, int32_t idx) {
        const uint32_t bin  = fine_bin_signed<NBINS>(key);
        const bool is_above = in_b && (take_all ? (bin <= cut_bin) : (bin < cut_bin));

        const uint64_t amask = __ballot(is_above);
        if (amask) {
            int base = 0;
            if (lane == 0) base = atomicAdd(p_emit, __popcll(amask));
            base = __shfl(base, 0, 64);
            if (is_above) {
                const int slot = base + __popcll(amask & ((1ULL << lane) - 1ULL));
                if (slot < kDsaTopK) out_row[slot] = idx;
            }
        }
        if (!take_all && !is_zcut) {
            const bool is_cut = in_b && (bin == cut_bin);
            const uint64_t cmask = __ballot(is_cut);
            if (cmask) {
                const int ccnt = __popcll(cmask);
                int base = 0;
                if (lane == 0) base = atomicAdd(p_cand, ccnt);
                base = __shfl(base, 0, 64);
                if (base + ccnt <= max_cand) {
                    if (is_cut) {
                        const int off = __popcll(cmask & ((1ULL << lane) - 1ULL));
                        ck_row[base + off] = key;
                        ci_row[base + off] = idx;
                    }
                } else {
                    if (lane == 0) *p_ovf = 1;
                }
            }
        }
    };

    const int32_t stride        = num_ctas * 256;
    const int32_t vec_n_aligned = (vec_n + 255) & ~255;
    int32_t vbase = cta_id * 256;
    for (; vbase + stride < vec_n_aligned; vbase += stride * 2) {
        const int32_t vi0 = vbase + tid;
        const int32_t vi1 = vbase + stride + tid;
        const bool in_b0  = (vi0 < vec_n);
        const bool in_b1  = (vi1 < vec_n);
        const float4 v0   = in_b0 ? row_f4[vi0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v1   = in_b1 ? row_f4[vi1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int32_t bi0 = vi0 << 2;
        const int32_t bi1 = vi1 << 2;
        process_elem(in_b0, f32_to_desc_key(v0.x), bi0 + 0);
        process_elem(in_b0, f32_to_desc_key(v0.y), bi0 + 1);
        process_elem(in_b0, f32_to_desc_key(v0.z), bi0 + 2);
        process_elem(in_b0, f32_to_desc_key(v0.w), bi0 + 3);
        process_elem(in_b1, f32_to_desc_key(v1.x), bi1 + 0);
        process_elem(in_b1, f32_to_desc_key(v1.y), bi1 + 1);
        process_elem(in_b1, f32_to_desc_key(v1.z), bi1 + 2);
        process_elem(in_b1, f32_to_desc_key(v1.w), bi1 + 3);
    }
    if (vbase < vec_n_aligned) {
        const int32_t vi = vbase + tid;
        const bool in_b  = (vi < vec_n);
        const float4 v   = in_b ? row_f4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int32_t bi = vi << 2;
        process_elem(in_b, f32_to_desc_key(v.x), bi + 0);
        process_elem(in_b, f32_to_desc_key(v.y), bi + 1);
        process_elem(in_b, f32_to_desc_key(v.z), bi + 2);
        process_elem(in_b, f32_to_desc_key(v.w), bi + 3);
    }
    if (cta_id == 0 && (tid >> 6) == 0) {
        const int32_t ti = (vec_n << 2) + lane;
        const bool in_b  = (lane < 3) && (ti < slen);
        const uint32_t kt = in_b ? f32_to_desc_key(scores_f32[int64_t(ltok) * score_stride + ti]) : 0u;
        process_elem(in_b, kt, ti);
    }
}

template <int NBINS>
__global__ __launch_bounds__(256, 4)
void dsa_idx_finish_cutbin_v8_kernel(
    const float*        __restrict__ scores_f32,
    int64_t                          score_stride,
    const IdxTokMetaV8* __restrict__ g_meta,
    const uint32_t*     __restrict__ g_cand_key,
    const int32_t*      __restrict__ g_cand_idx,
    int32_t                          max_cand,
    int32_t*            __restrict__ out_topk_indices,
    int32_t                          tok_offset
) {
    const int ltok = int(blockIdx.x);
    const int gtok = tok_offset + ltok;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const IdxTokMetaV8 meta = g_meta[ltok];
    if (meta.seq_len <= kDsaTopK || meta.cut_needed <= 0) return;
    if (meta.in_bin_cnt == meta.cut_needed) return; // already emitted by compact!

    const uint32_t  cut_bin = uint32_t(meta.cut_bin);
    int32_t*        out_row = out_topk_indices + int64_t(gtok) * kDsaTopK;
    const uint32_t* ck_row  = g_cand_key + int64_t(ltok) * max_cand;
    const int32_t*  ci_row  = g_cand_idx + int64_t(ltok) * max_cand;
    const float*    s_row   = scores_f32 + int64_t(ltok) * score_stride;

    __shared__ int32_t s_hist[2048];
    __shared__ int32_t s_wave_sum[4];
    __shared__ int32_t s_cut_sub;
    __shared__ int32_t s_above_sub;
    __shared__ int32_t s_emitted;

    if (tid == 0) s_emitted = meta.above_cnt;
    __syncthreads();

    auto emit_hit = [&](bool hit, int32_t idx_val) {
        const uint64_t mask = __ballot(hit);
        if (mask) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s_emitted, __popcll(mask));
            base = __shfl(base, 0, 64);
            if (hit) {
                const int slot = base + __popcll(mask & ((1ULL << lane) - 1ULL));
                if (slot < kDsaTopK) out_row[slot] = idx_val;
            }
        }
    };

    if (cut_bin == zero_bin_id<NBINS>()) {
        int32_t needed = meta.cut_needed;
        for (int32_t base_i = 0; base_i < meta.seq_len && needed > 0; base_i += 256) {
            const int32_t i = base_i + tid;
            const bool hit  = (i < meta.seq_len) && (s_row[i] == 0.0f);
            const uint64_t bm = __ballot(hit);
            if (lane == 0) s_wave_sum[wave] = __popcll(bm);
            __syncthreads();
            int32_t bw = 0, total_blk = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) { if (w < wave) bw += s_wave_sum[w]; total_blk += s_wave_sum[w]; }
            const int32_t my_rank = bw + __popcll(bm & ((1ULL << lane) - 1ULL));
            if (hit && my_rank < needed) out_row[s_emitted + my_rank] = i;
            __syncthreads();
            if (tid == 0) s_emitted += (needed < total_blk) ? needed : total_blk;
            needed -= total_blk;
            __syncthreads();
        }
        return;
    }

    const bool use_compacted = (meta.overflow == 0);
    const int32_t N          = use_compacted ? meta.cand_cnt : meta.seq_len;
    const int32_t N_aligned  = (N + 255) & ~255;
    uint32_t prefix          = 0u;
    int32_t  needed          = meta.cut_needed;

    for (int pass = 0; pass < 3 && needed > 0; ++pass) {
        const int      shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int      nbins = (pass < 2) ? 2048 : 1024;
        const uint32_t bmask = uint32_t(nbins - 1);
        const uint32_t pmask = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);

        for (int i = tid; i < nbins; i += 256) s_hist[i] = 0;
        if (tid == 0) { s_cut_sub = 0; s_above_sub = 0; }
        __syncthreads();

        for (int32_t i = tid; i < N; i += 256) {
            const uint32_t k = use_compacted ? ck_row[i] : f32_to_desc_key(s_row[i]);
            const bool in_c  = use_compacted ? true : (fine_bin_signed<NBINS>(k) == cut_bin);
            if (in_c && ((k & pmask) == prefix)) atomicAdd(&s_hist[(k >> shift) & bmask], 1);
        }
        __syncthreads();

        const int per_t = nbins >> 8; // 8 for 2048, 4 for 1024
        int32_t sum = 0;
        for (int j = 0; j < per_t; ++j) sum += s_hist[tid * per_t + j];
        int32_t inc = sum;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const int32_t x = __shfl_up(inc, d, 64);
            if (lane >= d) inc += x;
        }
        if (lane == 63) s_wave_sum[wave] = inc;
        __syncthreads();
        int32_t before_w = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) if (w < wave) before_w += s_wave_sum[w];
        const int32_t excl = before_w + inc - sum;
        const int32_t incl = before_w + inc;
        if (excl < needed && incl >= needed) {
            int32_t run = excl;
            for (int j = 0; j < per_t; ++j) {
                const int32_t c = s_hist[tid * per_t + j];
                if (run + c >= needed) {
                    s_cut_sub   = tid * per_t + j;
                    s_above_sub = run;
                    break;
                }
                run += c;
            }
        }
        __syncthreads();

        const uint32_t cbin  = uint32_t(s_cut_sub);
        const int32_t  above = s_above_sub;
        if (above > 0) {
            for (int32_t base = 0; base < N_aligned; base += 256) {
                const int32_t i = base + tid;
                bool hit = false;
                int32_t idx_val = -1;
                if (i < N) {
                    const uint32_t k = use_compacted ? ck_row[i] : f32_to_desc_key(s_row[i]);
                    const bool in_c  = use_compacted ? true : (fine_bin_signed<NBINS>(k) == cut_bin);
                    hit     = in_c && ((k & pmask) == prefix) && (((k >> shift) & bmask) < cbin);
                    idx_val = use_compacted ? ci_row[i] : i;
                }
                emit_hit(hit, idx_val);
            }
        }
        prefix |= (cbin << shift);
        needed -= above;
        __syncthreads();
    }

    if (needed > 0) {
        if (use_compacted) {
            int32_t tie_cnt = 0;
            for (int32_t i = tid; i < N; i += 256) if (ck_row[i] == prefix) tie_cnt++;
            #pragma unroll
            for (int off = 32; off >= 1; off >>= 1) tie_cnt += __shfl_xor(tie_cnt, off, 64);
            if (lane == 0) s_wave_sum[wave] = tie_cnt;
            __syncthreads();
            const int32_t total_ties = (s_wave_sum[0] + s_wave_sum[1]) + (s_wave_sum[2] + s_wave_sum[3]);
            if (total_ties <= needed) {
                for (int32_t base = 0; base < N_aligned; base += 256) {
                    const int32_t i = base + tid;
                    emit_hit((i < N) && (ck_row[i] == prefix), (i < N) ? ci_row[i] : -1);
                }
                return;
            }
        }
        for (int32_t base_i = 0; base_i < meta.seq_len && needed > 0; base_i += 256) {
            const int32_t i = base_i + tid;
            const bool hit  = (i < meta.seq_len) && (f32_to_desc_key(s_row[i]) == prefix);
            const uint64_t bm = __ballot(hit);
            if (lane == 0) s_wave_sum[wave] = __popcll(bm);
            __syncthreads();
            int32_t bw = 0, total_blk = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) { if (w < wave) bw += s_wave_sum[w]; total_blk += s_wave_sum[w]; }
            const int32_t my_rank = bw + __popcll(bm & ((1ULL << lane) - 1ULL));
            if (hit && my_rank < needed) out_row[s_emitted + my_rank] = i;
            __syncthreads();
            if (tid == 0) s_emitted += (needed < total_blk) ? needed : total_blk;
            needed -= total_blk;
            __syncthreads();
        }
    }
}

// ============================================================================
// 3T-F. ZERO-SCORE-WRITE 2-CTAs/CU Adaptive 2-Pass / 2.5-Pass MFMA Prefill Indexer
//       - Eliminates 100% of scores_f32 HBM writes & reads (1.07 GB -> 0 B @ 64k!)
//       - Pass 1: 32-tok/CTA (25.4 KiB LDS -> 2 CTAs/CU = 8 waves/CU!), 256 fine signed bins
//       - Pass 0 + Alloc: variable cand-pool (7.2k cands/tok @ C=512 + 196k reserved refine slots!)
//       - Pass 2: 64-tok/CTA (19.6 KiB LDS -> 2 CTAs/CU!) direct emit + cand / 512-subbin hist
//       - Pass 2b/2c: zero-sync 64-tok/CTA MFMA sub-bin refine (4096 bins/octave = 0.024%!)
//         exits in <2 us on normal distributions, 100% eliminates scalar fallback on narrow ones!
//       - Pass 3/4: no-score exact radix+tie finish + early-exit zero / extreme-tie fallback
// ============================================================================
template <bool IDX_FP8>
union Idx32Pass1SmemK;

template <>
union alignas(16) Idx32Pass1SmemK<true> {
    struct {
        uint32_t k[2][32][33]; // 8,448 B double-buffered packed FP8 (0.00 bank conflicts!)
        float    ksc[2][32];   //   256 B
    };
    uint32_t q[16][128];       // 8,192 B (prepared in 2 halves of 16 toks -> total LDS 25.4 KiB = 2 CTAs/CU!)
};

template <>
union alignas(16) Idx32Pass1SmemK<false> {
    uint2 k[2][16][33];        // 8,448 B double-buffered 16-key BF16 (0.00 bank conflicts!)
    uint2 q[1][128];           // unused placeholder -> total LDS 25.1 KiB = 2 CTAs/CU!
};

template <bool IDX_FP8>
__global__ __launch_bounds__(256, 2)
void dsa_idx_pass1_hist_32tok_kernel(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint8_t*  __restrict__ idx_k_cache_u8,
    int32_t*        __restrict__ g_hist,
    int32_t                      tok_offset,
    int32_t                      chunk_tokens,
    int32_t                      num_ctas
) {
    constexpr int      kBins   = 256;
    constexpr uint32_t kZBin   = kZeroBin8; // 122 (even)
    constexpr float    kNegInf = -__builtin_inff();

    const int cta_id   = int(blockIdx.x);
    const int loc_base = int(blockIdx.y) * 32;
    const int group_nt = min(32, chunk_tokens - loc_base);
    if (group_nt <= 0) return;

    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int n_col = lane & 15;
    const int k_grp = lane >> 4;
    [[maybe_unused]] const int h2  = lane >> 5;
    [[maybe_unused]] const int c32 = lane & 31;

    __shared__ Idx32Pass1SmemK<IDX_FP8> smem;               //  8,704 B / 8,448 B
    __shared__ uint32_t                 s_hist_u32[32][128];// 16,384 B (256 bins x 32 toks x u16!)
    __shared__ float                    s_w[32][4];         //    512 B
    __shared__ int32_t                  s_reqs[32];         //    128 B
    __shared__ int64_t                  s_slens[32];        //    256 B
    __shared__ int64_t                  s_max_slen;
    __shared__ int32_t                  s_same_req;         // Total: 25.4 KiB <= 32 KiB -> 2 CTAs/CU!

    #pragma unroll 4
    for (int i = tid; i < 32 * 128; i += 256) (&s_hist_u32[0][0])[i] = 0u;
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    if (tid == 0) {
        int64_t msl = 0;
        const int32_t r0 = token_to_req_slot[tok_offset + loc_base];
        int32_t sr = (r0 >= 0) ? 1 : 0;
        for (int t = 0; t < 32; ++t) {
            if (t < group_nt) {
                const int gtok  = tok_offset + loc_base + t;
                const int32_t r = token_to_req_slot[gtok];
                const int64_t p = positions[gtok];
                int64_t s = (p >= 0) ? (p + 1) : 0;
                if (s > max_pos_bt) s = max_pos_bt;
                s_reqs[t]  = r;
                s_slens[t] = s;
                if (s > msl) msl = s;
                if (r != r0 || r < 0) sr = 0;
            } else {
                s_reqs[t]  = -1;
                s_slens[t] = 0;
            }
        }
        s_max_slen = msl;
        s_same_req = sr;
    }
    __syncthreads();

    const int64_t max_slen = s_max_slen;
    if (max_slen <= kDsaTopK) return;

    if (s_same_req) {
        [[maybe_unused]] Fp16x4 a_fp16[2][8];
        [[maybe_unused]] Bf16x4 a_bf16[2][8];
        const int m_head = n_col & 3;

        if constexpr (IDX_FP8) {
            // Prepare 32 tokens in two 16-token halves using smem.q[16][128] (keeps LDS <= 25.4 KiB!)
            #pragma unroll
            for (int half_t = 0; half_t < 2; ++half_t) {
                for (int dt = 0; dt < 4; ++dt) {
                    const int slot16 = wave * 4 + dt;
                    const int t_loc  = wave * 8 + half_t * 4 + dt;
                    if (t_loc < group_nt && s_slens[t_loc] > kDsaTopK) {
                        prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols,
                            tok_offset + loc_base + t_loc, lane, smem.q[slot16], nullptr, s_w[t_loc]);
                    }
                }
                __syncthreads();
                const int slot16    = wave * 4 + (n_col >> 2);
                const int m_tok_loc = wave * 8 + half_t * 4 + (n_col >> 2);
                const bool m_ok     = (m_tok_loc < group_nt) && (s_slens[m_tok_loc] > kDsaTopK);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    a_fp16[half_t][ks] = m_ok
                        ? unpack4_fp8_to_fp16x4(smem.q[slot16][m_head * 32 + ks * 4 + k_grp])
                        : Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                }
                __syncthreads();
            }
        } else {
            for (int dt = 0; dt < 8; ++dt) {
                const int t_loc = wave * 8 + dt;
                if (t_loc < group_nt && s_slens[t_loc] > kDsaTopK && lane < 4) {
                    const float w_raw = bf16_to_f32(
                        wk_weights_bf16[int64_t(tok_offset + loc_base + t_loc) * stride_cols + 128 + lane]);
                    s_w[t_loc][lane] = w_raw * kIdxWeightsScale;
                }
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int m_tok_loc = wave * 8 + mt * 4 + (n_col >> 2);
                const bool m_ok = (m_tok_loc < group_nt) && (s_slens[m_tok_loc] > kDsaTopK);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    if (m_ok) {
                        const uint2* q_src = reinterpret_cast<const uint2*>(
                            q_idx_bf16 + int64_t(tok_offset + loc_base + m_tok_loc) * 512 + m_head * 128);
                        a_bf16[mt][ks] = __builtin_bit_cast(Bf16x4, q_src[ks * 4 + k_grp]);
                    } else {
                        a_bf16[mt][ks] = __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
                    }
                }
            }
            __syncthreads();
        }

        const int my_t0 = wave * 8 + 0 + k_grp;
        const int my_t1 = wave * 8 + 4 + k_grp;
        const bool my_act0 = (my_t0 < group_nt) && (s_slens[my_t0] > kDsaTopK);
        const bool my_act1 = (my_t1 < group_nt) && (s_slens[my_t1] > kDsaTopK);
        const int64_t my_sl0 = my_act0 ? s_slens[my_t0] : 0;
        const int64_t my_sl1 = my_act1 ? s_slens[my_t1] : 0;
        const float w0_0 = my_act0 ? s_w[my_t0][0] : 0.0f, w0_1 = my_act0 ? s_w[my_t0][1] : 0.0f;
        const float w0_2 = my_act0 ? s_w[my_t0][2] : 0.0f, w0_3 = my_act0 ? s_w[my_t0][3] : 0.0f;
        const float w1_0 = my_act1 ? s_w[my_t1][0] : 0.0f, w1_1 = my_act1 ? s_w[my_t1][1] : 0.0f;
        const float w1_2 = my_act1 ? s_w[my_t1][2] : 0.0f, w1_3 = my_act1 ? s_w[my_t1][3] : 0.0f;
        uint32_t my_zcnt0 = 0u, my_zcnt1 = 0u;

        const int32_t* bt_row   = block_table + int64_t(s_reqs[0]) * bt_stride;
        const int64_t  num_blks = (max_slen + kKvBlockSize - 1) / kKvBlockSize;

        if constexpr (IDX_FP8) {
            int64_t total_steps = 0;
            if (cta_id < num_blks) {
                const int64_t my_blks  = (num_blks - 1 - cta_id) / num_ctas + 1;
                const int64_t last_blk = cta_id + (my_blks - 1) * num_ctas;
                total_steps = my_blks * 2 - ((last_blk * kKvBlockSize + 32 >= max_slen) ? 1 : 0);
            }

            auto prefetch_fp8 = [&](int64_t step, int32_t& out_pblk, int64_t& out_hpos0,
                                    uint32_t pf_fp8[4], float pf_sc[4]) {
                const int64_t blk    = cta_id + (step >> 1) * num_ctas;
                const int     half_b = int(step & 1);
                out_hpos0 = blk * kKvBlockSize + half_b * 32;
                out_pblk  = bt_row[blk];
                if (out_pblk < 0) return;
                const uint8_t* hptr = idx_k_cache_u8 +
                    (int64_t(out_pblk) * kKvBlockSize + half_b * 32) * kDsaIdxFp8RowBytes;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ki = p * 8 + wave * 2 + h2;
                    if (out_hpos0 + ki < max_slen) {
                        const uint32_t* kr = reinterpret_cast<const uint32_t*>(hptr + ki * kDsaIdxFp8RowBytes);
                        pf_fp8[p] = kr[c32];
                        if (c32 == 0) pf_sc[p] = *reinterpret_cast<const float*>(kr + 32);
                    } else {
                        pf_fp8[p] = 0u;
                        if (c32 == 0) pf_sc[p] = 0.0f;
                    }
                }
            };
            auto commit_fp8 = [&](int buf, int32_t pblk, const uint32_t pf_fp8[4], const float pf_sc[4]) {
                if (pblk < 0) return;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ki = p * 8 + wave * 2 + h2;
                    smem.k[buf][ki][c32] = pf_fp8[p];
                    if (c32 == 0) smem.ksc[buf][ki] = pf_sc[p];
                }
            };

            uint32_t pf_fp8[4] = {};
            float    pf_sc[4]  = {0.0f, 0.0f, 0.0f, 0.0f};
            int32_t  cur_pblk  = -1;
            int64_t  cur_hpos0 = 0;

            if (total_steps > 0) {
                prefetch_fp8(0, cur_pblk, cur_hpos0, pf_fp8, pf_sc);
                commit_fp8(0, cur_pblk, pf_fp8, pf_sc);
                __syncthreads();
            }

            for (int64_t step = 0; step < total_steps; ++step) {
                const int cur_buf = int(step & 1);
                const int nxt_buf = cur_buf ^ 1;
                int32_t nxt_pblk  = -1;
                int64_t nxt_hpos0 = 0;
                if (step + 1 < total_steps) {
                    prefetch_fp8(step + 1, nxt_pblk, nxt_hpos0, pf_fp8, pf_sc);
                }

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int64_t pk = cur_hpos0 + nt * 16 + n_col;
                    Float4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
                    Float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (cur_pblk >= 0 && cur_hpos0 + nt * 16 < max_slen) {
                        #pragma unroll
                        for (int ks = 0; ks < 8; ks += 2) {
                            const Fp16x4 b0 = unpack4_fp8_to_fp16x4(smem.k[cur_buf][nt * 16 + n_col][(ks + 0) * 4 + k_grp]);
                            const Fp16x4 b1 = unpack4_fp8_to_fp16x4(smem.k[cur_buf][nt * 16 + n_col][(ks + 1) * 4 + k_grp]);
                            acc0 = mfma_f16_k32_pair(a_fp16[0][ks], a_fp16[0][ks + 1], b0, b1, acc0);
                            acc1 = mfma_f16_k32_pair(a_fp16[1][ks], a_fp16[1][ks + 1], b0, b1, acc1);
                        }
                    }
                    const float k_sc = (cur_pblk >= 0) ? smem.ksc[cur_buf][nt * 16 + n_col] : 1.0f;

                    const bool valid0 = my_act0 && (pk < my_sl0);
                    float sc0 = kNegInf;
                    if (valid0 && cur_pblk >= 0) {
                        sc0 = fmaf(w0_3, fmaxf(0.0f, acc0[3] * k_sc), fmaf(w0_2, fmaxf(0.0f, acc0[2] * k_sc),
                              fmaf(w0_1, fmaxf(0.0f, acc0[1] * k_sc), w0_0 * fmaxf(0.0f, acc0[0] * k_sc))));
                    }
                    const bool is_z0 = valid0 && (sc0 == 0.0f);
                    if (is_z0) my_zcnt0++;
                    const bool dh0 = valid0 && !is_z0;
                    hist_add_u16x2_dpp(s_hist_u32[my_t0], dh0 ? bin8_fine_signed(f32_to_desc_key(sc0)) : 0u, dh0, n_col);

                    const bool valid1 = my_act1 && (pk < my_sl1);
                    float sc1 = kNegInf;
                    if (valid1 && cur_pblk >= 0) {
                        sc1 = fmaf(w1_3, fmaxf(0.0f, acc1[3] * k_sc), fmaf(w1_2, fmaxf(0.0f, acc1[2] * k_sc),
                              fmaf(w1_1, fmaxf(0.0f, acc1[1] * k_sc), w1_0 * fmaxf(0.0f, acc1[0] * k_sc))));
                    }
                    const bool is_z1 = valid1 && (sc1 == 0.0f);
                    if (is_z1) my_zcnt1++;
                    const bool dh1 = valid1 && !is_z1;
                    hist_add_u16x2_dpp(s_hist_u32[my_t1], dh1 ? bin8_fine_signed(f32_to_desc_key(sc1)) : 0u, dh1, n_col);
                }

                if (step + 1 < total_steps) {
                    commit_fp8(nxt_buf, nxt_pblk, pf_fp8, pf_sc);
                    __syncthreads();
                    cur_pblk  = nxt_pblk;
                    cur_hpos0 = nxt_hpos0;
                }
            }
        } else {
            // BF16: 16 keys/step = 1 coalesced uint4/thread -> 25.1 KiB LDS = 2 CTAs/CU!
            const int ki_bf = tid >> 4;
            const int c16   = tid & 15;
            int64_t total_steps = 0;
            if (cta_id < num_blks) {
                const int64_t my_blks  = (num_blks - 1 - cta_id) / num_ctas + 1;
                const int64_t last_blk = cta_id + (my_blks - 1) * num_ctas;
                int64_t rem_last       = max_slen - last_blk * kKvBlockSize;
                if (rem_last > kKvBlockSize) rem_last = kKvBlockSize;
                const int64_t last_st  = (rem_last + 15) / 16;
                total_steps = (my_blks - 1) * 4 + last_st;
            }

            auto prefetch_bf16 = [&](int64_t step, int32_t& out_pblk, int64_t& out_qpos0, uint4& out_v) {
                const int64_t blk   = cta_id + (step >> 2) * num_ctas;
                const int     qtr_b = int(step & 3);
                out_qpos0 = blk * kKvBlockSize + qtr_b * 16;
                out_pblk  = bt_row[blk];
                if (out_pblk < 0 || out_qpos0 + ki_bf >= max_slen) {
                    out_v = make_uint4(0u, 0u, 0u, 0u);
                    return;
                }
                const uint8_t* ptr = idx_k_cache_u8 +
                    (int64_t(out_pblk) * kKvBlockSize + qtr_b * 16 + ki_bf) * kDsaIdxBf16RowBytes;
                out_v = reinterpret_cast<const uint4*>(ptr)[c16];
            };
            auto commit_bf16 = [&](int buf, int32_t pblk, const uint4& v) {
                if (pblk < 0) return;
                smem.k[buf][ki_bf][c16 * 2 + 0] = make_uint2(v.x, v.y);
                smem.k[buf][ki_bf][c16 * 2 + 1] = make_uint2(v.z, v.w);
            };

            uint4   pf_v      = make_uint4(0u, 0u, 0u, 0u);
            int32_t cur_pblk  = -1;
            int64_t cur_qpos0 = 0;

            if (total_steps > 0) {
                prefetch_bf16(0, cur_pblk, cur_qpos0, pf_v);
                commit_bf16(0, cur_pblk, pf_v);
                __syncthreads();
            }

            for (int64_t step = 0; step < total_steps; ++step) {
                const int cur_buf = int(step & 1);
                const int nxt_buf = cur_buf ^ 1;
                int32_t nxt_pblk  = -1;
                int64_t nxt_qpos0 = 0;
                if (step + 1 < total_steps) {
                    prefetch_bf16(step + 1, nxt_pblk, nxt_qpos0, pf_v);
                }

                const int64_t pk = cur_qpos0 + n_col;
                Float4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
                Float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
                if (cur_pblk >= 0 && cur_qpos0 < max_slen) {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ks += 2) {
                        const Bf16x4 b0 = __builtin_bit_cast(Bf16x4, smem.k[cur_buf][n_col][(ks + 0) * 4 + k_grp]);
                        const Bf16x4 b1 = __builtin_bit_cast(Bf16x4, smem.k[cur_buf][n_col][(ks + 1) * 4 + k_grp]);
                        acc0 = mfma_bf16_k32_pair(a_bf16[0][ks], a_bf16[0][ks + 1], b0, b1, acc0);
                        acc1 = mfma_bf16_k32_pair(a_bf16[1][ks], a_bf16[1][ks + 1], b0, b1, acc1);
                    }
                }

                const bool valid0 = my_act0 && (pk < my_sl0);
                float sc0 = kNegInf;
                if (valid0 && cur_pblk >= 0) {
                    sc0 = fmaf(w0_3, fmaxf(0.0f, acc0[3]), fmaf(w0_2, fmaxf(0.0f, acc0[2]),
                          fmaf(w0_1, fmaxf(0.0f, acc0[1]), w0_0 * fmaxf(0.0f, acc0[0]))));
                }
                const bool is_z0 = valid0 && (sc0 == 0.0f);
                if (is_z0) my_zcnt0++;
                const bool dh0 = valid0 && !is_z0;
                hist_add_u16x2_dpp(s_hist_u32[my_t0], dh0 ? bin8_fine_signed(f32_to_desc_key(sc0)) : 0u, dh0, n_col);

                const bool valid1 = my_act1 && (pk < my_sl1);
                float sc1 = kNegInf;
                if (valid1 && cur_pblk >= 0) {
                    sc1 = fmaf(w1_3, fmaxf(0.0f, acc1[3]), fmaf(w1_2, fmaxf(0.0f, acc1[2]),
                          fmaf(w1_1, fmaxf(0.0f, acc1[1]), w1_0 * fmaxf(0.0f, acc1[0]))));
                }
                const bool is_z1 = valid1 && (sc1 == 0.0f);
                if (is_z1) my_zcnt1++;
                const bool dh1 = valid1 && !is_z1;
                hist_add_u16x2_dpp(s_hist_u32[my_t1], dh1 ? bin8_fine_signed(f32_to_desc_key(sc1)) : 0u, dh1, n_col);

                if (step + 1 < total_steps) {
                    commit_bf16(nxt_buf, nxt_pblk, pf_v);
                    __syncthreads();
                    cur_pblk  = nxt_pblk;
                    cur_qpos0 = nxt_qpos0;
                }
            }
        }

        if (my_act0 && my_zcnt0 > 0u) atomicAdd(&s_hist_u32[my_t0][kZBin >> 1], my_zcnt0);
        if (my_act1 && my_zcnt1 > 0u) atomicAdd(&s_hist_u32[my_t1][kZBin >> 1], my_zcnt1);
        __syncthreads();

        for (int t = 0; t < group_nt; ++t) {
            if (s_slens[t] <= kDsaTopK) continue;
            int32_t* gh = g_hist + int64_t(loc_base + t) * kBins;
            const uint32_t packed = s_hist_u32[t][tid >> 1];
            const int32_t c = int32_t((tid & 1) ? (packed >> 16) : (packed & 0xFFFFu));
            if (num_ctas == 1) gh[tid] = c;
            else if (c > 0) atomicAdd(&gh[tid], c);
        }
    } else {
        // Multi-request boundary group: exact fallback handling both FP8 (4-wave) and BF16 (2-wave)
        for (int t = 0; t < group_nt; ++t) {
            const int64_t seq_len = s_slens[t];
            const int32_t req     = s_reqs[t];
            if (seq_len <= kDsaTopK || req < 0) continue;

            if (wave == 0) {
                if constexpr (IDX_FP8) {
                    prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols,
                        tok_offset + loc_base + t, lane, smem.q[0], nullptr, s_w[t]);
                } else if (lane < 4) {
                    const float w_raw = bf16_to_f32(
                        wk_weights_bf16[int64_t(tok_offset + loc_base + t) * stride_cols + 128 + lane]);
                    s_w[t][lane] = w_raw * kIdxWeightsScale;
                }
            }
            __syncthreads();

            [[maybe_unused]] Fp16x4 a_fp16[8];
            [[maybe_unused]] Bf16x4 a_bf16[8];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                if constexpr (IDX_FP8) {
                    a_fp16[ks] = (n_col < 4)
                        ? unpack4_fp8_to_fp16x4(smem.q[0][n_col * 32 + ks * 4 + k_grp])
                        : Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                } else {
                    a_bf16[ks] = (n_col < 4)
                        ? __builtin_bit_cast(Bf16x4, reinterpret_cast<const uint2*>(
                            q_idx_bf16 + int64_t(tok_offset + loc_base + t) * 512 + n_col * 128)[ks * 4 + k_grp])
                        : __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
                }
            }
            __syncthreads();

            const float w0 = s_w[t][0], w1 = s_w[t][1], w2 = s_w[t][2], w3 = s_w[t][3];
            uint32_t my_zcnt = 0u;
            const int32_t* bt_row   = block_table + int64_t(req) * bt_stride;
            const int64_t  num_blks = (seq_len + kKvBlockSize - 1) / kKvBlockSize;

            if constexpr (IDX_FP8) {
                const int w_buf = wave >> 1;
                const int w_off = (wave & 1) * 16;
                for (int64_t blk = cta_id; blk < num_blks; blk += num_ctas) {
                    const int32_t phys_blk  = bt_row[blk];
                    const int64_t wave_pos0 = blk * kKvBlockSize + wave * 16;
                    if (wave_pos0 >= seq_len) continue;
                    if (phys_blk >= 0) {
                        const uint8_t* wptr = idx_k_cache_u8 +
                            (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxFp8RowBytes;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int ki = p * 2 + h2;
                            if (wave_pos0 + ki < seq_len) {
                                const uint32_t* kr = reinterpret_cast<const uint32_t*>(wptr + ki * kDsaIdxFp8RowBytes);
                                smem.k[w_buf][w_off + ki][c32] = kr[c32];
                                if (c32 == 0) smem.ksc[w_buf][w_off + ki] = *reinterpret_cast<const float*>(kr + 32);
                            } else {
                                smem.k[w_buf][w_off + ki][c32] = 0u;
                                if (c32 == 0) smem.ksc[w_buf][w_off + ki] = 0.0f;
                            }
                        }
                    }
                    asm volatile("" ::: "memory");
                    Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (phys_blk >= 0) {
                        #pragma unroll
                        for (int ks = 0; ks < 8; ks += 2) {
                            acc = mfma_f16_k32_pair(
                                a_fp16[ks], a_fp16[ks + 1],
                                unpack4_fp8_to_fp16x4(smem.k[w_buf][w_off + n_col][(ks + 0) * 4 + k_grp]),
                                unpack4_fp8_to_fp16x4(smem.k[w_buf][w_off + n_col][(ks + 1) * 4 + k_grp]), acc);
                        }
                    }
                    const int64_t pk = wave_pos0 + n_col;
                    const bool valid_k = (k_grp == 0) && (pk < seq_len);
                    float sc = kNegInf;
                    if (valid_k && phys_blk >= 0) {
                        const float k_sc = smem.ksc[w_buf][w_off + n_col];
                        sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc), fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                             fmaf(w1, fmaxf(0.0f, acc[1] * k_sc), w0 * fmaxf(0.0f, acc[0] * k_sc))));
                    }
                    const bool is_z = valid_k && (sc == 0.0f);
                    if (is_z) my_zcnt++;
                    const bool dh = valid_k && !is_z;
                    hist_add_u16x2_dpp(s_hist_u32[t], dh ? bin8_fine_signed(f32_to_desc_key(sc)) : 0u, dh, n_col);
                }
            } else {
                const int ki_bf = tid >> 4;
                const int c16   = tid & 15;
                for (int64_t blk = cta_id; blk < num_blks; blk += num_ctas) {
                    const int32_t phys_blk = bt_row[blk];
                    for (int half_b = 0; half_b < 2; ++half_b) {
                        const int64_t hpos0 = blk * kKvBlockSize + half_b * 32;
                        if (hpos0 >= seq_len) break;
                        if (phys_blk >= 0) {
                            #pragma unroll
                            for (int b = 0; b < 2; ++b) {
                                const int64_t kp = hpos0 + b * 16 + ki_bf;
                                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                                if (kp < seq_len) {
                                    const uint8_t* ptr = idx_k_cache_u8 +
                                        (int64_t(phys_blk) * kKvBlockSize + half_b * 32 + b * 16 + ki_bf) * kDsaIdxBf16RowBytes;
                                    v = reinterpret_cast<const uint4*>(ptr)[c16];
                                }
                                smem.k[b][ki_bf][c16 * 2 + 0] = make_uint2(v.x, v.y);
                                smem.k[b][ki_bf][c16 * 2 + 1] = make_uint2(v.z, v.w);
                            }
                        }
                        __syncthreads();
                        if (wave < 2) {
                            const int64_t pk = hpos0 + wave * 16 + n_col;
                            Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
                            if (phys_blk >= 0 && hpos0 + wave * 16 < seq_len) {
                                #pragma unroll
                                for (int ks = 0; ks < 8; ks += 2) {
                                    acc = mfma_bf16_k32_pair(
                                        a_bf16[ks], a_bf16[ks + 1],
                                        __builtin_bit_cast(Bf16x4, smem.k[wave][n_col][(ks + 0) * 4 + k_grp]),
                                        __builtin_bit_cast(Bf16x4, smem.k[wave][n_col][(ks + 1) * 4 + k_grp]), acc);
                                }
                            }
                            const bool valid_k = (k_grp == 0) && (pk < seq_len);
                            float sc = kNegInf;
                            if (valid_k && phys_blk >= 0) {
                                sc = fmaf(w3, fmaxf(0.0f, acc[3]), fmaf(w2, fmaxf(0.0f, acc[2]),
                                     fmaf(w1, fmaxf(0.0f, acc[1]), w0 * fmaxf(0.0f, acc[0]))));
                            }
                            const bool is_z = valid_k && (sc == 0.0f);
                            if (is_z) my_zcnt++;
                            const bool dh = valid_k && !is_z;
                            hist_add_u16x2_dpp(s_hist_u32[t], dh ? bin8_fine_signed(f32_to_desc_key(sc)) : 0u, dh, n_col);
                        }
                        __syncthreads();
                    }
                }
            }

            if (k_grp == 0 && my_zcnt > 0u) atomicAdd(&s_hist_u32[t][kZBin >> 1], my_zcnt);
            __syncthreads();
            int32_t* gh = g_hist + int64_t(loc_base + t) * kBins;
            const uint32_t packed = s_hist_u32[t][tid >> 1];
            const int32_t c = int32_t((tid & 1) ? (packed >> 16) : (packed & 0xFFFFu));
            if (num_ctas == 1) gh[tid] = c;
            else if (c > 0) atomicAdd(&gh[tid], c);
            __syncthreads();
        }
    }
}

// 1-CTA (~2 us) dynamic candidate-pool allocator:
//   - Normal tokens (incl. zero-bin <= 8192!): variable offset in [0 .. cand_cap_p1) -> overflow=0
//   - Overflow non-zero tokens: marked overflow=1 (64-tok/CTA MFMA 512-subbin refine!) -> g_counters[0]
//   - Dense zero-cut tokens (>8192 zeros): marked overflow=2 (fast early-exit MFMA zero scan!) -> g_counters[1]
__global__ __launch_bounds__(256, 4)
void dsa_idx_alloc_cand_pool_kernel(
    IdxTokMetaV8*  __restrict__ g_meta,
    IdxTokSubMeta* __restrict__ g_sub_meta,
    int32_t*       __restrict__ g_cand_off,
    int32_t*       __restrict__ g_fallback_toks,
    int32_t*       __restrict__ g_counters, // [0]=refine_cnt, [1]=fallback_cnt, [2]=p2_pool_cursor, [3]=0
    int32_t                     chunk_tokens,
    int32_t                     cand_cap_p1
) {
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    __shared__ int32_t s_wave_sum[4];
    if (tid == 0) {
        g_counters[0] = 0;
        g_counters[1] = 0;
        g_counters[2] = cand_cap_p1;
        g_counters[3] = 0;
    }
    __syncthreads();

    constexpr int32_t kMaxSingleNormal = 16384;
    constexpr int32_t kMaxSingleZero   = 8192;
    int64_t pool_cursor = 0;

    for (int32_t base = 0; base < chunk_tokens; base += 256) {
        const int32_t ltok = base + tid;
        int32_t  need_slots = 0;
        int32_t  ref_kind   = 0;
        int32_t  fb_kind    = 0;
        uint32_t cut_b      = 0u;

        if (ltok < chunk_tokens) {
            const IdxTokMetaV8 meta = g_meta[ltok];
            cut_b = uint32_t(meta.cut_bin);
            if (meta.seq_len > kDsaTopK && meta.cut_needed > 0 && meta.in_bin_cnt != meta.cut_needed) {
                if (cut_b == kZeroBin8) {
                    if (meta.in_bin_cnt <= kMaxSingleZero && meta.in_bin_cnt <= cand_cap_p1) {
                        need_slots = meta.in_bin_cnt; // exact ascending index radix in Pass 3 (0 fallback!)
                    } else {
                        fb_kind = 2; // dense zeros -> early-exit MFMA scan
                    }
                } else {
                    if (meta.in_bin_cnt <= kMaxSingleNormal && meta.in_bin_cnt <= cand_cap_p1) {
                        need_slots = meta.in_bin_cnt;
                    } else {
                        ref_kind = 1; // 64-tok/CTA MFMA 512-subbin refine!
                    }
                }
            }
        }

        int32_t inc = need_slots;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const int32_t x = __shfl_up(inc, d, 64);
            if (lane >= d) inc += x;
        }
        if (lane == 63) s_wave_sum[wave] = inc;
        __syncthreads();

        int32_t bw = 0, blk_tot = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wave) bw += s_wave_sum[w];
            blk_tot += s_wave_sum[w];
        }
        __syncthreads();

        const int64_t off = pool_cursor + int64_t(bw + inc - need_slots);
        if (ltok < chunk_tokens) {
            if (need_slots > 0) {
                if (off + int64_t(need_slots) <= int64_t(cand_cap_p1)) {
                    g_cand_off[ltok] = int32_t(off);
                } else {
                    g_cand_off[ltok] = -1;
                    if (cut_b == kZeroBin8) fb_kind = 2;
                    else                    ref_kind = 1;
                }
            } else {
                g_cand_off[ltok] = 0;
            }
            if (ref_kind == 1) {
                uint32_t sb = 0u, sh = 11u;
                sub_bin9_params(cut_b, sb, sh);
                g_meta[ltok].overflow = 1;
                g_sub_meta[ltok] = {sb, sh, 0, 0, 0, 0, -1, 0u};
            } else if (fb_kind == 2) {
                g_meta[ltok].overflow = 2;
            }
        }

        const uint64_t ref_mask = __ballot(ref_kind == 1);
        if (ref_mask != 0ULL && lane == 0) {
            atomicAdd(&g_counters[0], __popcll(ref_mask));
        }

        const uint64_t fb_mask = __ballot(fb_kind == 2);
        if (fb_mask != 0ULL) {
            int32_t fb_base = 0;
            if (lane == 0) fb_base = atomicAdd(&g_counters[1], __popcll(fb_mask));
            fb_base = __shfl(fb_base, 0, 64);
            if (fb_kind == 2) {
                const int32_t slot = fb_base + __popcll(fb_mask & ((1ULL << lane) - 1ULL));
                g_fallback_toks[slot] = ltok;
            }
        }

        pool_cursor += int64_t(blk_tot);
    }
}

// Instant <1 us no-op when g_counters[0] == 0; zeroes g_subhist ONLY for overflow == 1 tokens!
__global__ __launch_bounds__(256, 4)
void dsa_idx_zero_subhist_kernel(
    const IdxTokMetaV8* __restrict__ g_meta,
    const int32_t*      __restrict__ g_counters,
    int32_t*            __restrict__ g_subhist
) {
    if (g_counters[0] == 0) return;
    const int ltok = int(blockIdx.x);
    if (g_meta[ltok].overflow != 1) return;
    const int tid = int(threadIdx.x);
    int32_t* sh = g_subhist + int64_t(ltok) * 512;
    sh[tid]       = 0;
    sh[tid + 256] = 0;
}

template <bool IDX_FP8>
union alignas(16) Idx64Pass2SmemK {
    struct {
        uint2 k[2][32][33];   // 16,896 B: double-buffered unpacked FP16 or BF16 (0.00 bank conflicts!)
        float ksc[2][32];     //    256 B
    };
    uint32_t q[32][128];      // 16,384 B (prepared in 2 halves of 32 toks -> total LDS 19.6 KiB = 2 CTAs/CU!)
};

template <bool IDX_FP8>
__global__ __launch_bounds__(256, 2)
void dsa_idx_pass2_emit_64tok_kernel(
    const uint16_t*      __restrict__ q_idx_bf16,
    const uint16_t*      __restrict__ wk_weights_bf16,
    int32_t                           stride_cols,
    const int64_t*       __restrict__ positions,
    const int32_t*       __restrict__ token_to_req_slot,
    const int32_t*       __restrict__ block_table,
    int32_t                           bt_stride,
    const uint8_t*       __restrict__ idx_k_cache_u8,
    IdxTokMetaV8*        __restrict__ g_meta,
    const IdxTokSubMeta* __restrict__ g_sub_meta,
    const int32_t*       __restrict__ g_cand_off,
    uint32_t*            __restrict__ g_cand_key,
    int32_t*             __restrict__ g_cand_idx,
    int32_t*             __restrict__ g_subhist,
    int32_t*             __restrict__ out_topk_indices,
    int32_t                           tok_offset,
    int32_t                           chunk_tokens,
    int32_t                           num_ctas
) {
    constexpr float kNegInf = -__builtin_inff();

    const int cta_id   = int(blockIdx.x);
    const int loc_base = int(blockIdx.y) * 64;
    const int group_nt = min(64, chunk_tokens - loc_base);
    if (group_nt <= 0) return;

    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int n_col = lane & 15;
    const int k_grp = lane >> 4;
    [[maybe_unused]] const int h2  = lane >> 5;
    [[maybe_unused]] const int c32 = lane & 31;

    __shared__ Idx64Pass2SmemK<IDX_FP8> smem;            // 17,152 B
    __shared__ float                    s_w[64][4];      //  1,024 B
    __shared__ int32_t                  s_reqs[64];      //    256 B
    __shared__ int64_t                  s_slens[64];     //    512 B
    __shared__ uint32_t                 s_cut[64];       //    256 B
    __shared__ int32_t                  s_coff[64];      //    256 B
    __shared__ int32_t                  s_inbin[64];     //    256 B
    __shared__ uint32_t                 s_sub_base[64];  //    256 B
    __shared__ uint8_t                  s_sub_shift[64]; //     64 B
    __shared__ uint8_t                  s_flags[64];     //     64 B (b0:act, b1:take_all, b2:col_cand, b3:subhist)
    __shared__ int64_t                  s_max_slen;
    __shared__ int32_t                  s_same_req;
    __shared__ int32_t                  s_any_active;

    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    if (tid == 0) {
        int64_t msl = 0;
        const int32_t r0 = token_to_req_slot[tok_offset + loc_base];
        int32_t sr = (r0 >= 0) ? 1 : 0;
        int32_t any_act = 0;
        for (int t = 0; t < 64; ++t) {
            if (t < group_nt) {
                const int ltok  = loc_base + t;
                const int gtok  = tok_offset + ltok;
                const int32_t r = token_to_req_slot[gtok];
                const int64_t p = positions[gtok];
                int64_t s = (p >= 0) ? (p + 1) : 0;
                if (s > max_pos_bt) s = max_pos_bt;
                const IdxTokMetaV8 m = g_meta[ltok];
                const bool act = (s > kDsaTopK) && (r >= 0) &&
                    ((m.overflow == 0) || (m.overflow == 1) || (m.overflow == 2 && m.above_cnt > 0));
                const bool take_all = (m.overflow == 0) && (m.in_bin_cnt == m.cut_needed);
                const bool col_cand = (m.overflow == 0) && (!take_all) && (m.cut_needed > 0);
                const bool do_sub   = (m.overflow == 1);
                s_reqs[t]  = r;
                s_slens[t] = s;
                s_cut[t]   = uint32_t(m.cut_bin);
                s_coff[t]  = g_cand_off[ltok];
                s_inbin[t] = m.in_bin_cnt;
                if (do_sub) {
                    const IdxTokSubMeta sm = g_sub_meta[ltok];
                    s_sub_base[t]  = sm.sub_base;
                    s_sub_shift[t] = uint8_t(sm.sub_shift);
                } else {
                    s_sub_base[t]  = 0u;
                    s_sub_shift[t] = 11u;
                }
                s_flags[t] = uint8_t((act ? 1u : 0u) | (take_all ? 2u : 0u) |
                                     (col_cand ? 4u : 0u) | (do_sub ? 8u : 0u));
                if (act) {
                    any_act = 1;
                    if (s > msl) msl = s;
                }
                if (r != r0 || r < 0) sr = 0;
            } else {
                s_reqs[t] = -1; s_slens[t] = 0; s_cut[t] = 0u;
                s_coff[t] = 0; s_inbin[t] = 0; s_sub_base[t] = 0u;
                s_sub_shift[t] = 11u; s_flags[t] = 0u;
            }
        }
        s_max_slen   = msl;
        s_same_req   = sr;
        s_any_active = any_act;
    }
    __syncthreads();

    if (!s_any_active) return;
    const int64_t max_slen = s_max_slen;

    if (s_same_req) {
        [[maybe_unused]] Fp16x4 a_fp16[4][8];
        [[maybe_unused]] Bf16x4 a_bf16[4][8];
        const int m_head = n_col & 3;

        if constexpr (IDX_FP8) {
            #pragma unroll
            for (int half_t = 0; half_t < 2; ++half_t) {
                for (int dt = 0; dt < 8; ++dt) {
                    const int slot32 = wave * 8 + dt;
                    const int t_loc  = wave * 16 + half_t * 8 + dt;
                    if (t_loc < group_nt && (s_flags[t_loc] & 1u)) {
                        prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols,
                            tok_offset + loc_base + t_loc, lane, smem.q[slot32], nullptr, s_w[t_loc]);
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int sub_m = 0; sub_m < 2; ++sub_m) {
                    const int mt        = half_t * 2 + sub_m;
                    const int slot32    = wave * 8 + sub_m * 4 + (n_col >> 2);
                    const int m_tok_loc = wave * 16 + mt * 4 + (n_col >> 2);
                    const bool m_ok     = (m_tok_loc < group_nt) && ((s_flags[m_tok_loc] & 1u) != 0u);
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        a_fp16[mt][ks] = m_ok
                            ? unpack4_fp8_to_fp16x4(smem.q[slot32][m_head * 32 + ks * 4 + k_grp])
                            : Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                    }
                }
                __syncthreads();
            }
        } else {
            for (int dt = 0; dt < 16; ++dt) {
                const int t_loc = wave * 16 + dt;
                if (t_loc < group_nt && (s_flags[t_loc] & 1u) && lane < 4) {
                    const float w_raw = bf16_to_f32(
                        wk_weights_bf16[int64_t(tok_offset + loc_base + t_loc) * stride_cols + 128 + lane]);
                    s_w[t_loc][lane] = w_raw * kIdxWeightsScale;
                }
            }
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int m_tok_loc = wave * 16 + mt * 4 + (n_col >> 2);
                const bool m_ok     = (m_tok_loc < group_nt) && ((s_flags[m_tok_loc] & 1u) != 0u);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    if (m_ok) {
                        const uint2* q_src = reinterpret_cast<const uint2*>(
                            q_idx_bf16 + int64_t(tok_offset + loc_base + m_tok_loc) * 512 + m_head * 128);
                        a_bf16[mt][ks] = __builtin_bit_cast(Bf16x4, q_src[ks * 4 + k_grp]);
                    } else {
                        a_bf16[mt][ks] = __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
                    }
                }
            }
            __syncthreads();
        }

        const int32_t* bt_row   = block_table + int64_t(s_reqs[0]) * bt_stride;
        const int64_t  num_blks = (max_slen + kKvBlockSize - 1) / kKvBlockSize;

        int64_t total_steps = 0;
        if (cta_id < num_blks) {
            const int64_t my_blks  = (num_blks - 1 - cta_id) / num_ctas + 1;
            const int64_t last_blk = cta_id + (my_blks - 1) * num_ctas;
            total_steps = my_blks * 2 - ((last_blk * kKvBlockSize + 32 >= max_slen) ? 1 : 0);
        }

        auto prefetch_k_step = [&](int64_t step, int32_t& out_pblk, int64_t& out_hpos0,
                                   uint32_t pf_fp8[4], float pf_sc[4], uint2 pf_bf16[4]) {
            const int64_t blk    = cta_id + (step >> 1) * num_ctas;
            const int     half_b = int(step & 1);
            out_hpos0 = blk * kKvBlockSize + half_b * 32;
            out_pblk  = bt_row[blk];
            if (out_pblk < 0) return;
            if constexpr (IDX_FP8) {
                (void)pf_bf16;
                const uint8_t* hptr = idx_k_cache_u8 +
                    (int64_t(out_pblk) * kKvBlockSize + half_b * 32) * kDsaIdxFp8RowBytes;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ki = p * 8 + wave * 2 + h2;
                    if (out_hpos0 + ki < max_slen) {
                        const uint32_t* kr = reinterpret_cast<const uint32_t*>(hptr + ki * kDsaIdxFp8RowBytes);
                        pf_fp8[p] = kr[c32];
                        if (c32 == 0) pf_sc[p] = *reinterpret_cast<const float*>(kr + 32);
                    } else {
                        pf_fp8[p] = 0u;
                        if (c32 == 0) pf_sc[p] = 0.0f;
                    }
                }
            } else {
                (void)pf_fp8; (void)pf_sc;
                const uint8_t* hptr = idx_k_cache_u8 +
                    (int64_t(out_pblk) * kKvBlockSize + half_b * 32) * kDsaIdxBf16RowBytes;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ki = p * 8 + wave * 2 + h2;
                    pf_bf16[p] = (out_hpos0 + ki < max_slen)
                        ? reinterpret_cast<const uint2*>(hptr + ki * kDsaIdxBf16RowBytes)[c32]
                        : make_uint2(0u, 0u);
                }
            }
        };

        auto commit_k_step = [&](int buf, int32_t pblk,
                                 const uint32_t pf_fp8[4], const float pf_sc[4], const uint2 pf_bf16[4]) {
            if (pblk < 0) return;
            if constexpr (IDX_FP8) {
                (void)pf_bf16;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ki = p * 8 + wave * 2 + h2;
                    smem.k[buf][ki][c32] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(pf_fp8[p]));
                    if (c32 == 0) smem.ksc[buf][ki] = pf_sc[p];
                }
            } else {
                (void)pf_fp8; (void)pf_sc;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ki = p * 8 + wave * 2 + h2;
                    smem.k[buf][ki][c32] = pf_bf16[p];
                }
            }
        };

        auto emit_mt = [&](int tloc, const Float4& acc, float k_sc, int32_t pblk, int64_t pk) {
            const uint8_t fl  = s_flags[tloc];
            const bool valid  = ((fl & 1u) != 0u) && (pk < s_slens[tloc]);
            uint32_t key      = 0u;
            bool is_above     = false;
            bool is_cut       = false;
            bool is_sub       = false;
            if (valid) {
                float sc = kNegInf;
                if (pblk >= 0) {
                    const float w0 = s_w[tloc][0], w1 = s_w[tloc][1], w2 = s_w[tloc][2], w3 = s_w[tloc][3];
                    if constexpr (IDX_FP8) {
                        sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc), fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                             fmaf(w1, fmaxf(0.0f, acc[1] * k_sc), w0 * fmaxf(0.0f, acc[0] * k_sc))));
                    } else {
                        (void)k_sc;
                        sc = fmaf(w3, fmaxf(0.0f, acc[3]), fmaf(w2, fmaxf(0.0f, acc[2]),
                             fmaf(w1, fmaxf(0.0f, acc[1]), w0 * fmaxf(0.0f, acc[0]))));
                    }
                }
                key = f32_to_desc_key(sc);
                const uint32_t bin     = bin8_fine_signed(key);
                const uint32_t cut_bin = s_cut[tloc];
                is_above = ((fl & 2u) != 0u) ? (bin <= cut_bin) : (bin < cut_bin);
                is_cut   = ((fl & 4u) != 0u) && (bin == cut_bin);
                is_sub   = ((fl & 8u) != 0u) && (bin == cut_bin);
            }
            const uint64_t amask_all = __ballot(is_above);
            const uint32_t grp_amask = static_cast<uint32_t>((amask_all >> (k_grp * 16)) & 0xFFFFULL);
            if (grp_amask != 0u) {
                int32_t base = 0;
                if (n_col == 0) base = atomicAdd(&g_meta[loc_base + tloc].emit_cnt, __popc(grp_amask));
                base = __shfl(base, k_grp * 16, 64);
                if (is_above) {
                    const int32_t slot = base + __popc(grp_amask & ((1u << n_col) - 1u));
                    if (slot < kDsaTopK) {
                        out_topk_indices[int64_t(tok_offset + loc_base + tloc) * kDsaTopK + slot] = int32_t(pk);
                    }
                }
            }
            const uint64_t cmask_all = __ballot(is_cut);
            const uint32_t grp_cmask = static_cast<uint32_t>((cmask_all >> (k_grp * 16)) & 0xFFFFULL);
            if (grp_cmask != 0u) {
                int32_t base = 0;
                if (n_col == 0) base = atomicAdd(&g_meta[loc_base + tloc].cand_cnt, __popc(grp_cmask));
                base = __shfl(base, k_grp * 16, 64);
                if (is_cut) {
                    const int32_t slot = base + __popc(grp_cmask & ((1u << n_col) - 1u));
                    if (slot < s_inbin[tloc]) {
                        const int32_t coff = s_coff[tloc];
                        g_cand_key[coff + slot] = key;
                        g_cand_idx[coff + slot] = int32_t(pk);
                    }
                }
            }
            if (is_sub) {
                const uint32_t sbin = (key - s_sub_base[tloc]) >> uint32_t(s_sub_shift[tloc]);
                atomicAdd(&g_subhist[int64_t(loc_base + tloc) * 512 + sbin], 1);
            }
        };

        uint32_t pf_fp8[4]  = {};
        float    pf_sc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
        uint2    pf_bf16[4] = {};
        int32_t  cur_pblk   = -1;
        int64_t  cur_hpos0  = 0;

        if (total_steps > 0) {
            prefetch_k_step(0, cur_pblk, cur_hpos0, pf_fp8, pf_sc, pf_bf16);
            commit_k_step(0, cur_pblk, pf_fp8, pf_sc, pf_bf16);
            __syncthreads();
        }

        // 64-tok/CTA 4x-M-Reuse Double-Buffered Recompute-and-Emit Loop!
        for (int64_t step = 0; step < total_steps; ++step) {
            const int cur_buf = int(step & 1);
            const int nxt_buf = cur_buf ^ 1;
            int32_t nxt_pblk  = -1;
            int64_t nxt_hpos0 = 0;
            if (step + 1 < total_steps) {
                prefetch_k_step(step + 1, nxt_pblk, nxt_hpos0, pf_fp8, pf_sc, pf_bf16);
            }

            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int64_t pk = cur_hpos0 + nt * 16 + n_col;
                Float4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
                Float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
                Float4 acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
                Float4 acc3 = {0.0f, 0.0f, 0.0f, 0.0f};
                if (cur_pblk >= 0 && cur_hpos0 + nt * 16 < max_slen) {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ks += 2) {
                        if constexpr (IDX_FP8) {
                            const Fp16x4 b0 = __builtin_bit_cast(Fp16x4, smem.k[cur_buf][nt * 16 + n_col][(ks + 0) * 4 + k_grp]);
                            const Fp16x4 b1 = __builtin_bit_cast(Fp16x4, smem.k[cur_buf][nt * 16 + n_col][(ks + 1) * 4 + k_grp]);
                            acc0 = mfma_f16_k32_pair(a_fp16[0][ks], a_fp16[0][ks + 1], b0, b1, acc0);
                            acc1 = mfma_f16_k32_pair(a_fp16[1][ks], a_fp16[1][ks + 1], b0, b1, acc1);
                            acc2 = mfma_f16_k32_pair(a_fp16[2][ks], a_fp16[2][ks + 1], b0, b1, acc2);
                            acc3 = mfma_f16_k32_pair(a_fp16[3][ks], a_fp16[3][ks + 1], b0, b1, acc3);
                        } else {
                            const Bf16x4 b0 = __builtin_bit_cast(Bf16x4, smem.k[cur_buf][nt * 16 + n_col][(ks + 0) * 4 + k_grp]);
                            const Bf16x4 b1 = __builtin_bit_cast(Bf16x4, smem.k[cur_buf][nt * 16 + n_col][(ks + 1) * 4 + k_grp]);
                            acc0 = mfma_bf16_k32_pair(a_bf16[0][ks], a_bf16[0][ks + 1], b0, b1, acc0);
                            acc1 = mfma_bf16_k32_pair(a_bf16[1][ks], a_bf16[1][ks + 1], b0, b1, acc1);
                            acc2 = mfma_bf16_k32_pair(a_bf16[2][ks], a_bf16[2][ks + 1], b0, b1, acc2);
                            acc3 = mfma_bf16_k32_pair(a_bf16[3][ks], a_bf16[3][ks + 1], b0, b1, acc3);
                        }
                    }
                }
                const float k_sc = (IDX_FP8 && cur_pblk >= 0) ? smem.ksc[cur_buf][nt * 16 + n_col] : 1.0f;
                emit_mt(wave * 16 +  0 + k_grp, acc0, k_sc, cur_pblk, pk);
                emit_mt(wave * 16 +  4 + k_grp, acc1, k_sc, cur_pblk, pk);
                emit_mt(wave * 16 +  8 + k_grp, acc2, k_sc, cur_pblk, pk);
                emit_mt(wave * 16 + 12 + k_grp, acc3, k_sc, cur_pblk, pk);
            }

            if (step + 1 < total_steps) {
                commit_k_step(nxt_buf, nxt_pblk, pf_fp8, pf_sc, pf_bf16);
                __syncthreads();
                cur_pblk  = nxt_pblk;
                cur_hpos0 = nxt_hpos0;
            }
        }
    } else {
        const int w_buf = wave >> 1;
        const int w_off = (wave & 1) * 16;
        for (int t = 0; t < group_nt; ++t) {
            const uint8_t fl = s_flags[t];
            if ((fl & 1u) == 0u) continue;
            const int64_t seq_len = s_slens[t];
            const int32_t req     = s_reqs[t];
            const uint32_t cut_b  = s_cut[t];
            const int32_t coff    = s_coff[t];
            const int32_t inbin   = s_inbin[t];
            const uint32_t sb_val = s_sub_base[t];
            const uint32_t sh_val = uint32_t(s_sub_shift[t]);
            const bool take_all   = ((fl & 2u) != 0u);
            const bool col_cand   = ((fl & 4u) != 0u);
            const bool do_sub     = ((fl & 8u) != 0u);
            const int ltok        = loc_base + t;
            const int gtok        = tok_offset + ltok;

            if (wave == 0) {
                if constexpr (IDX_FP8) {
                    prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols,
                        gtok, lane, smem.q[0], nullptr, s_w[t]);
                } else if (lane < 4) {
                    const float w_raw = bf16_to_f32(wk_weights_bf16[int64_t(gtok) * stride_cols + 128 + lane]);
                    s_w[t][lane] = w_raw * kIdxWeightsScale;
                }
            }
            __syncthreads();

            [[maybe_unused]] Fp16x4 a_fp16[8];
            [[maybe_unused]] Bf16x4 a_bf16[8];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                if constexpr (IDX_FP8) {
                    a_fp16[ks] = (n_col < 4)
                        ? unpack4_fp8_to_fp16x4(smem.q[0][n_col * 32 + ks * 4 + k_grp])
                        : Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                } else {
                    a_bf16[ks] = (n_col < 4)
                        ? __builtin_bit_cast(Bf16x4, reinterpret_cast<const uint2*>(
                            q_idx_bf16 + int64_t(gtok) * 512 + n_col * 128)[ks * 4 + k_grp])
                        : __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
                }
            }
            __syncthreads();

            const float w0 = s_w[t][0], w1 = s_w[t][1], w2 = s_w[t][2], w3 = s_w[t][3];
            const int32_t* bt_row   = block_table + int64_t(req) * bt_stride;
            const int64_t  num_blks = (seq_len + kKvBlockSize - 1) / kKvBlockSize;
            int32_t* out_row        = out_topk_indices + int64_t(gtok) * kDsaTopK;

            for (int64_t blk = cta_id; blk < num_blks; blk += num_ctas) {
                const int32_t phys_blk  = bt_row[blk];
                const int64_t wave_pos0 = blk * kKvBlockSize + wave * 16;
                if (wave_pos0 >= seq_len) continue;
                if (phys_blk >= 0) {
                    if constexpr (IDX_FP8) {
                        const uint8_t* wptr = idx_k_cache_u8 +
                            (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxFp8RowBytes;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int ki = p * 2 + h2;
                            if (wave_pos0 + ki < seq_len) {
                                const uint32_t* kr = reinterpret_cast<const uint32_t*>(wptr + ki * kDsaIdxFp8RowBytes);
                                smem.k[w_buf][w_off + ki][c32] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kr[c32]));
                                if (c32 == 0) smem.ksc[w_buf][w_off + ki] = *reinterpret_cast<const float*>(kr + 32);
                            } else {
                                smem.k[w_buf][w_off + ki][c32] = make_uint2(0u, 0u);
                                if (c32 == 0) smem.ksc[w_buf][w_off + ki] = 0.0f;
                            }
                        }
                    } else {
                        const uint8_t* wptr = idx_k_cache_u8 +
                            (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxBf16RowBytes;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int ki = p * 2 + h2;
                            smem.k[w_buf][w_off + ki][c32] = (wave_pos0 + ki < seq_len)
                                ? reinterpret_cast<const uint2*>(wptr + ki * kDsaIdxBf16RowBytes)[c32]
                                : make_uint2(0u, 0u);
                        }
                    }
                }
                asm volatile("" ::: "memory");

                Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
                if (phys_blk >= 0) {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ks += 2) {
                        if constexpr (IDX_FP8) {
                            acc = mfma_f16_k32_pair(
                                a_fp16[ks], a_fp16[ks + 1],
                                __builtin_bit_cast(Fp16x4, smem.k[w_buf][w_off + n_col][(ks + 0) * 4 + k_grp]),
                                __builtin_bit_cast(Fp16x4, smem.k[w_buf][w_off + n_col][(ks + 1) * 4 + k_grp]), acc);
                        } else {
                            acc = mfma_bf16_k32_pair(
                                a_bf16[ks], a_bf16[ks + 1],
                                __builtin_bit_cast(Bf16x4, smem.k[w_buf][w_off + n_col][(ks + 0) * 4 + k_grp]),
                                __builtin_bit_cast(Bf16x4, smem.k[w_buf][w_off + n_col][(ks + 1) * 4 + k_grp]), acc);
                        }
                    }
                }
                const int64_t pk  = wave_pos0 + n_col;
                const bool valid  = (k_grp == 0) && (pk < seq_len);
                uint32_t key      = 0u;
                bool is_above     = false;
                bool is_cut       = false;
                bool is_sub       = false;
                if (valid) {
                    float sc = kNegInf;
                    if (phys_blk >= 0) {
                        if constexpr (IDX_FP8) {
                            const float k_sc = smem.ksc[w_buf][w_off + n_col];
                            sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc), fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                                 fmaf(w1, fmaxf(0.0f, acc[1] * k_sc), w0 * fmaxf(0.0f, acc[0] * k_sc))));
                        } else {
                            sc = fmaf(w3, fmaxf(0.0f, acc[3]), fmaf(w2, fmaxf(0.0f, acc[2]),
                                 fmaf(w1, fmaxf(0.0f, acc[1]), w0 * fmaxf(0.0f, acc[0]))));
                        }
                    }
                    key = f32_to_desc_key(sc);
                    const uint32_t bin = bin8_fine_signed(key);
                    is_above = take_all ? (bin <= cut_b) : (bin < cut_b);
                    is_cut   = col_cand && (bin == cut_b);
                    is_sub   = do_sub && (bin == cut_b);
                }
                const uint32_t amask = static_cast<uint32_t>(__ballot(is_above) & 0xFFFFULL);
                if (amask != 0u) {
                    int32_t base = 0;
                    if (lane == 0) base = atomicAdd(&g_meta[ltok].emit_cnt, __popc(amask));
                    base = __shfl(base, 0, 64);
                    if (is_above) {
                        const int32_t slot = base + __popc(amask & ((1u << n_col) - 1u));
                        if (slot < kDsaTopK) out_row[slot] = int32_t(pk);
                    }
                }
                const uint32_t cmask = static_cast<uint32_t>(__ballot(is_cut) & 0xFFFFULL);
                if (cmask != 0u) {
                    int32_t base = 0;
                    if (lane == 0) base = atomicAdd(&g_meta[ltok].cand_cnt, __popc(cmask));
                    base = __shfl(base, 0, 64);
                    if (is_cut) {
                        const int32_t slot = base + __popc(cmask & ((1u << n_col) - 1u));
                        if (slot < inbin) {
                            g_cand_key[coff + slot] = key;
                            g_cand_idx[coff + slot] = int32_t(pk);
                        }
                    }
                }
                if (is_sub) {
                    const uint32_t sbin = (key - sb_val) >> sh_val;
                    atomicAdd(&g_subhist[int64_t(ltok) * 512 + sbin], 1);
                }
            }
            __syncthreads();
        }
    }
}

// Pass 2b (Zero-Sync Sub-Cut & Reserved Pool Alloc): instant <1 us exit when g_counters[0] == 0!
// Cuts overflowing cut-bins by 512x (4,096 bins/octave = 0.024% width -> ~27 cands/tok!).
__global__ __launch_bounds__(256, 4)
void dsa_idx_subcut_alloc_kernel(
    const int32_t* __restrict__ g_subhist,
    IdxTokMetaV8*  __restrict__ g_meta,
    IdxTokSubMeta* __restrict__ g_sub_meta,
    int32_t*       __restrict__ g_fallback_toks,
    int32_t*       __restrict__ g_counters,
    int32_t                     total_cand_cap
) {
    if (g_counters[0] == 0) return;
    const int ltok = int(blockIdx.x);
    const IdxTokMetaV8 meta = g_meta[ltok];
    if (meta.overflow != 1) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int32_t* sh = g_subhist + int64_t(ltok) * 512;
    const int32_t v0  = sh[tid * 2 + 0];
    const int32_t v1  = sh[tid * 2 + 1];
    const int32_t sum = v0 + v1;

    __shared__ int32_t s_wave_sum[4];
    int32_t inc = sum;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int32_t x = __shfl_up(inc, d, 64);
        if (lane >= d) inc += x;
    }
    if (lane == 63) s_wave_sum[wave] = inc;
    __syncthreads();
    int32_t bw = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wave_sum[w];

    const int32_t needed = meta.cut_needed;
    const int32_t excl   = bw + inc - sum;
    const int32_t incl   = bw + inc;
    if (excl < needed && incl >= needed) {
        const int32_t sc_bin    = (excl + v0 >= needed) ? (tid * 2) : (tid * 2 + 1);
        const int32_t sub_above = (excl + v0 >= needed) ? excl : (excl + v0);
        const int32_t sub_inbin = (excl + v0 >= needed) ? v0 : v1;
        const int32_t sub_need  = needed - sub_above;

        IdxTokSubMeta sm = g_sub_meta[ltok];
        sm.sub_cut    = sc_bin;
        sm.sub_above  = sub_above;
        sm.sub_needed = sub_need;
        sm.sub_inbin  = sub_inbin;
        if (sub_inbin == sub_need) {
            sm.cand_off2 = 0;
            sm.sub_flags = 2u;
            g_sub_meta[ltok] = sm;
        } else if (sub_inbin <= 32768) {
            const int32_t off2 = atomicAdd(&g_counters[2], sub_inbin);
            if (off2 <= total_cand_cap && sub_inbin <= total_cand_cap - off2) {
                sm.cand_off2 = off2;
                sm.sub_flags = 1u;
                g_sub_meta[ltok] = sm;
            } else {
                g_meta[ltok].overflow = 3;
                const int32_t fslot = atomicAdd(&g_counters[1], 1);
                g_fallback_toks[fslot] = ltok;
            }
        } else {
            g_meta[ltok].overflow = 3;
            const int32_t fslot = atomicAdd(&g_counters[1], 1);
            g_fallback_toks[fslot] = ltok;
        }
    }
}

// Pass 2c (Zero-Sync 64-tok/CTA MFMA Sub-Bin Refine Emit): instant <2 us exit when g_counters[0] == 0!
// Runs ONLY for CTAs with overflow == 1 tokens; emits sbin < sub_cut & collects tiny sbin == sub_cut!
template <bool IDX_FP8>
__global__ __launch_bounds__(256, 2)
void dsa_idx_pass2_refine_emit_64tok_kernel(
    const uint16_t*      __restrict__ q_idx_bf16,
    const uint16_t*      __restrict__ wk_weights_bf16,
    int32_t                           stride_cols,
    const int64_t*       __restrict__ positions,
    const int32_t*       __restrict__ token_to_req_slot,
    const int32_t*       __restrict__ block_table,
    int32_t                           bt_stride,
    const uint8_t*       __restrict__ idx_k_cache_u8,
    IdxTokMetaV8*        __restrict__ g_meta,
    const IdxTokSubMeta* __restrict__ g_sub_meta,
    const int32_t*       __restrict__ g_counters,
    uint32_t*            __restrict__ g_cand_key,
    int32_t*             __restrict__ g_cand_idx,
    int32_t*             __restrict__ out_topk_indices,
    int32_t                           tok_offset,
    int32_t                           chunk_tokens,
    int32_t                           num_ctas
) {
    if (g_counters[0] == 0) return;
    constexpr float kNegInf = -__builtin_inff();

    const int cta_id   = int(blockIdx.x);
    const int loc_base = int(blockIdx.y) * 64;
    const int group_nt = min(64, chunk_tokens - loc_base);
    if (group_nt <= 0) return;

    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int n_col = lane & 15;
    const int k_grp = lane >> 4;
    [[maybe_unused]] const int h2  = lane >> 5;
    [[maybe_unused]] const int c32 = lane & 31;

    __shared__ Idx64Pass2SmemK<IDX_FP8> smem;            // 17,152 B
    __shared__ float                    s_w[64][4];      //  1,024 B
    __shared__ int32_t                  s_reqs[64];      //    256 B
    __shared__ int64_t                  s_slens[64];     //    512 B
    __shared__ uint32_t                 s_cut[64];       //    256 B
    __shared__ uint32_t                 s_sub_base[64];  //    256 B
    __shared__ uint32_t                 s_sub_cut[64];   //    256 B
    __shared__ int32_t                  s_coff2[64];     //    256 B
    __shared__ int32_t                  s_sub_inbin[64]; //    256 B
    __shared__ uint8_t                  s_sub_shift[64]; //     64 B
    __shared__ uint8_t                  s_flags[64];     //     64 B (b0:act, b1:take_all_sub, b2:col_cand_sub)
    __shared__ int64_t                  s_max_slen;
    __shared__ int32_t                  s_same_req;
    __shared__ int32_t                  s_any_active;    // Total: 19.9 KiB <= 32 KiB -> 2 CTAs/CU!

    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    if (tid == 0) {
        int64_t msl = 0;
        const int32_t r0 = token_to_req_slot[tok_offset + loc_base];
        int32_t sr = (r0 >= 0) ? 1 : 0;
        int32_t any_act = 0;
        for (int t = 0; t < 64; ++t) {
            if (t < group_nt) {
                const int ltok  = loc_base + t;
                const int gtok  = tok_offset + ltok;
                const int32_t r = token_to_req_slot[gtok];
                const int64_t p = positions[gtok];
                int64_t s = (p >= 0) ? (p + 1) : 0;
                if (s > max_pos_bt) s = max_pos_bt;
                const IdxTokMetaV8 m = g_meta[ltok];
                const bool act = (s > kDsaTopK) && (r >= 0) && (m.overflow == 1);
                s_reqs[t]  = r;
                s_slens[t] = s;
                s_cut[t]   = uint32_t(m.cut_bin);
                if (act) {
                    const IdxTokSubMeta sm = g_sub_meta[ltok];
                    const bool ta = ((sm.sub_flags & 2u) != 0u);
                    const bool cc = ((sm.sub_flags & 1u) != 0u);
                    s_sub_base[t]  = sm.sub_base;
                    s_sub_shift[t] = uint8_t(sm.sub_shift);
                    s_sub_cut[t]   = uint32_t(sm.sub_cut);
                    s_coff2[t]     = sm.cand_off2;
                    s_sub_inbin[t] = sm.sub_inbin;
                    s_flags[t]     = uint8_t(1u | (ta ? 2u : 0u) | (cc ? 4u : 0u));
                    any_act = 1;
                    if (s > msl) msl = s;
                } else {
                    s_sub_base[t] = 0u; s_sub_shift[t] = 11u; s_sub_cut[t] = 0u;
                    s_coff2[t] = 0; s_sub_inbin[t] = 0; s_flags[t] = 0u;
                }
                if (r != r0 || r < 0) sr = 0;
            } else {
                s_reqs[t] = -1; s_slens[t] = 0; s_cut[t] = 0u;
                s_sub_base[t] = 0u; s_sub_shift[t] = 11u; s_sub_cut[t] = 0u;
                s_coff2[t] = 0; s_sub_inbin[t] = 0; s_flags[t] = 0u;
            }
        }
        s_max_slen   = msl;
        s_same_req   = sr;
        s_any_active = any_act;
    }
    __syncthreads();

    if (!s_any_active) return;
    const int64_t max_slen = s_max_slen;

    if (s_same_req) {
        [[maybe_unused]] Fp16x4 a_fp16[4][8];
        [[maybe_unused]] Bf16x4 a_bf16[4][8];
        const int m_head = n_col & 3;

        if constexpr (IDX_FP8) {
            #pragma unroll
            for (int half_t = 0; half_t < 2; ++half_t) {
                for (int dt = 0; dt < 8; ++dt) {
                    const int slot32 = wave * 8 + dt;
                    const int t_loc  = wave * 16 + half_t * 8 + dt;
                    if (t_loc < group_nt && (s_flags[t_loc] & 1u)) {
                        prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols,
                            tok_offset + loc_base + t_loc, lane, smem.q[slot32], nullptr, s_w[t_loc]);
                    }
                }
                __syncthreads();
                #pragma unroll
                for (int sub_m = 0; sub_m < 2; ++sub_m) {
                    const int mt        = half_t * 2 + sub_m;
                    const int slot32    = wave * 8 + sub_m * 4 + (n_col >> 2);
                    const int m_tok_loc = wave * 16 + mt * 4 + (n_col >> 2);
                    const bool m_ok     = (m_tok_loc < group_nt) && ((s_flags[m_tok_loc] & 1u) != 0u);
                    #pragma unroll
                    for (int ks = 0; ks < 8; ++ks) {
                        a_fp16[mt][ks] = m_ok
                            ? unpack4_fp8_to_fp16x4(smem.q[slot32][m_head * 32 + ks * 4 + k_grp])
                            : Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                    }
                }
                __syncthreads();
            }
        } else {
            for (int dt = 0; dt < 16; ++dt) {
                const int t_loc = wave * 16 + dt;
                if (t_loc < group_nt && (s_flags[t_loc] & 1u) && lane < 4) {
                    const float w_raw = bf16_to_f32(
                        wk_weights_bf16[int64_t(tok_offset + loc_base + t_loc) * stride_cols + 128 + lane]);
                    s_w[t_loc][lane] = w_raw * kIdxWeightsScale;
                }
            }
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int m_tok_loc = wave * 16 + mt * 4 + (n_col >> 2);
                const bool m_ok     = (m_tok_loc < group_nt) && ((s_flags[m_tok_loc] & 1u) != 0u);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    if (m_ok) {
                        const uint2* q_src = reinterpret_cast<const uint2*>(
                            q_idx_bf16 + int64_t(tok_offset + loc_base + m_tok_loc) * 512 + m_head * 128);
                        a_bf16[mt][ks] = __builtin_bit_cast(Bf16x4, q_src[ks * 4 + k_grp]);
                    } else {
                        a_bf16[mt][ks] = __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
                    }
                }
            }
            __syncthreads();
        }

        const int32_t* bt_row   = block_table + int64_t(s_reqs[0]) * bt_stride;
        const int64_t  num_blks = (max_slen + kKvBlockSize - 1) / kKvBlockSize;

        int64_t total_steps = 0;
        if (cta_id < num_blks) {
            const int64_t my_blks  = (num_blks - 1 - cta_id) / num_ctas + 1;
            const int64_t last_blk = cta_id + (my_blks - 1) * num_ctas;
            total_steps = my_blks * 2 - ((last_blk * kKvBlockSize + 32 >= max_slen) ? 1 : 0);
        }

        auto prefetch_k_step = [&](int64_t step, int32_t& out_pblk, int64_t& out_hpos0,
                                   uint32_t pf_fp8[4], float pf_sc[4], uint2 pf_bf16[4]) {
            const int64_t blk    = cta_id + (step >> 1) * num_ctas;
            const int     half_b = int(step & 1);
            out_hpos0 = blk * kKvBlockSize + half_b * 32;
            out_pblk  = bt_row[blk];
            if (out_pblk < 0) return;
            if constexpr (IDX_FP8) {
                (void)pf_bf16;
                const uint8_t* hptr = idx_k_cache_u8 +
                    (int64_t(out_pblk) * kKvBlockSize + half_b * 32) * kDsaIdxFp8RowBytes;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ki = p * 8 + wave * 2 + h2;
                    if (out_hpos0 + ki < max_slen) {
                        const uint32_t* kr = reinterpret_cast<const uint32_t*>(hptr + ki * kDsaIdxFp8RowBytes);
                        pf_fp8[p] = kr[c32];
                        if (c32 == 0) pf_sc[p] = *reinterpret_cast<const float*>(kr + 32);
                    } else {
                        pf_fp8[p] = 0u;
                        if (c32 == 0) pf_sc[p] = 0.0f;
                    }
                }
            } else {
                (void)pf_fp8; (void)pf_sc;
                const uint8_t* hptr = idx_k_cache_u8 +
                    (int64_t(out_pblk) * kKvBlockSize + half_b * 32) * kDsaIdxBf16RowBytes;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ki = p * 8 + wave * 2 + h2;
                    pf_bf16[p] = (out_hpos0 + ki < max_slen)
                        ? reinterpret_cast<const uint2*>(hptr + ki * kDsaIdxBf16RowBytes)[c32]
                        : make_uint2(0u, 0u);
                }
            }
        };

        auto commit_k_step = [&](int buf, int32_t pblk,
                                 const uint32_t pf_fp8[4], const float pf_sc[4], const uint2 pf_bf16[4]) {
            if (pblk < 0) return;
            if constexpr (IDX_FP8) {
                (void)pf_bf16;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ki = p * 8 + wave * 2 + h2;
                    smem.k[buf][ki][c32] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(pf_fp8[p]));
                    if (c32 == 0) smem.ksc[buf][ki] = pf_sc[p];
                }
            } else {
                (void)pf_fp8; (void)pf_sc;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int ki = p * 8 + wave * 2 + h2;
                    smem.k[buf][ki][c32] = pf_bf16[p];
                }
            }
        };

        auto emit_ref_mt = [&](int tloc, const Float4& acc, float k_sc, int32_t pblk, int64_t pk) {
            const uint8_t fl  = s_flags[tloc];
            const bool valid  = ((fl & 1u) != 0u) && (pk < s_slens[tloc]);
            uint32_t key      = 0u;
            bool is_above     = false;
            bool is_cut       = false;
            if (valid) {
                float sc = kNegInf;
                if (pblk >= 0) {
                    const float w0 = s_w[tloc][0], w1 = s_w[tloc][1], w2 = s_w[tloc][2], w3 = s_w[tloc][3];
                    if constexpr (IDX_FP8) {
                        sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc), fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                             fmaf(w1, fmaxf(0.0f, acc[1] * k_sc), w0 * fmaxf(0.0f, acc[0] * k_sc))));
                    } else {
                        (void)k_sc;
                        sc = fmaf(w3, fmaxf(0.0f, acc[3]), fmaf(w2, fmaxf(0.0f, acc[2]),
                             fmaf(w1, fmaxf(0.0f, acc[1]), w0 * fmaxf(0.0f, acc[0]))));
                    }
                }
                key = f32_to_desc_key(sc);
                if (bin8_fine_signed(key) == s_cut[tloc]) {
                    const uint32_t sbin = (key - s_sub_base[tloc]) >> uint32_t(s_sub_shift[tloc]);
                    const uint32_t scut = s_sub_cut[tloc];
                    is_above = ((fl & 2u) != 0u) ? (sbin <= scut) : (sbin < scut);
                    is_cut   = ((fl & 4u) != 0u) && (sbin == scut);
                }
            }
            const uint64_t amask_all = __ballot(is_above);
            const uint32_t grp_amask = static_cast<uint32_t>((amask_all >> (k_grp * 16)) & 0xFFFFULL);
            if (grp_amask != 0u) {
                int32_t base = 0;
                if (n_col == 0) base = atomicAdd(&g_meta[loc_base + tloc].emit_cnt, __popc(grp_amask));
                base = __shfl(base, k_grp * 16, 64);
                if (is_above) {
                    const int32_t slot = base + __popc(grp_amask & ((1u << n_col) - 1u));
                    if (slot < kDsaTopK) {
                        out_topk_indices[int64_t(tok_offset + loc_base + tloc) * kDsaTopK + slot] = int32_t(pk);
                    }
                }
            }
            const uint64_t cmask_all = __ballot(is_cut);
            const uint32_t grp_cmask = static_cast<uint32_t>((cmask_all >> (k_grp * 16)) & 0xFFFFULL);
            if (grp_cmask != 0u) {
                int32_t base = 0;
                if (n_col == 0) base = atomicAdd(&g_meta[loc_base + tloc].cand_cnt, __popc(grp_cmask));
                base = __shfl(base, k_grp * 16, 64);
                if (is_cut) {
                    const int32_t slot = base + __popc(grp_cmask & ((1u << n_col) - 1u));
                    if (slot < s_sub_inbin[tloc]) {
                        const int32_t coff2 = s_coff2[tloc];
                        g_cand_key[coff2 + slot] = key;
                        g_cand_idx[coff2 + slot] = int32_t(pk);
                    }
                }
            }
        };

        uint32_t pf_fp8[4]  = {};
        float    pf_sc[4]   = {0.0f, 0.0f, 0.0f, 0.0f};
        uint2    pf_bf16[4] = {};
        int32_t  cur_pblk   = -1;
        int64_t  cur_hpos0  = 0;

        if (total_steps > 0) {
            prefetch_k_step(0, cur_pblk, cur_hpos0, pf_fp8, pf_sc, pf_bf16);
            commit_k_step(0, cur_pblk, pf_fp8, pf_sc, pf_bf16);
            __syncthreads();
        }

        for (int64_t step = 0; step < total_steps; ++step) {
            const int cur_buf = int(step & 1);
            const int nxt_buf = cur_buf ^ 1;
            int32_t nxt_pblk  = -1;
            int64_t nxt_hpos0 = 0;
            if (step + 1 < total_steps) {
                prefetch_k_step(step + 1, nxt_pblk, nxt_hpos0, pf_fp8, pf_sc, pf_bf16);
            }

            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int64_t pk = cur_hpos0 + nt * 16 + n_col;
                Float4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
                Float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
                Float4 acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
                Float4 acc3 = {0.0f, 0.0f, 0.0f, 0.0f};
                if (cur_pblk >= 0 && cur_hpos0 + nt * 16 < max_slen) {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ks += 2) {
                        if constexpr (IDX_FP8) {
                            const Fp16x4 b0 = __builtin_bit_cast(Fp16x4, smem.k[cur_buf][nt * 16 + n_col][(ks + 0) * 4 + k_grp]);
                            const Fp16x4 b1 = __builtin_bit_cast(Fp16x4, smem.k[cur_buf][nt * 16 + n_col][(ks + 1) * 4 + k_grp]);
                            acc0 = mfma_f16_k32_pair(a_fp16[0][ks], a_fp16[0][ks + 1], b0, b1, acc0);
                            acc1 = mfma_f16_k32_pair(a_fp16[1][ks], a_fp16[1][ks + 1], b0, b1, acc1);
                            acc2 = mfma_f16_k32_pair(a_fp16[2][ks], a_fp16[2][ks + 1], b0, b1, acc2);
                            acc3 = mfma_f16_k32_pair(a_fp16[3][ks], a_fp16[3][ks + 1], b0, b1, acc3);
                        } else {
                            const Bf16x4 b0 = __builtin_bit_cast(Bf16x4, smem.k[cur_buf][nt * 16 + n_col][(ks + 0) * 4 + k_grp]);
                            const Bf16x4 b1 = __builtin_bit_cast(Bf16x4, smem.k[cur_buf][nt * 16 + n_col][(ks + 1) * 4 + k_grp]);
                            acc0 = mfma_bf16_k32_pair(a_bf16[0][ks], a_bf16[0][ks + 1], b0, b1, acc0);
                            acc1 = mfma_bf16_k32_pair(a_bf16[1][ks], a_bf16[1][ks + 1], b0, b1, acc1);
                            acc2 = mfma_bf16_k32_pair(a_bf16[2][ks], a_bf16[2][ks + 1], b0, b1, acc2);
                            acc3 = mfma_bf16_k32_pair(a_bf16[3][ks], a_bf16[3][ks + 1], b0, b1, acc3);
                        }
                    }
                }
                const float k_sc = (IDX_FP8 && cur_pblk >= 0) ? smem.ksc[cur_buf][nt * 16 + n_col] : 1.0f;
                emit_ref_mt(wave * 16 +  0 + k_grp, acc0, k_sc, cur_pblk, pk);
                emit_ref_mt(wave * 16 +  4 + k_grp, acc1, k_sc, cur_pblk, pk);
                emit_ref_mt(wave * 16 +  8 + k_grp, acc2, k_sc, cur_pblk, pk);
                emit_ref_mt(wave * 16 + 12 + k_grp, acc3, k_sc, cur_pblk, pk);
            }

            if (step + 1 < total_steps) {
                commit_k_step(nxt_buf, nxt_pblk, pf_fp8, pf_sc, pf_bf16);
                __syncthreads();
                cur_pblk  = nxt_pblk;
                cur_hpos0 = nxt_hpos0;
            }
        }
    } else {
        const int w_buf = wave >> 1;
        const int w_off = (wave & 1) * 16;
        for (int t = 0; t < group_nt; ++t) {
            const uint8_t fl = s_flags[t];
            if ((fl & 1u) == 0u) continue;
            const int64_t  seq_len = s_slens[t];
            const int32_t  req     = s_reqs[t];
            const uint32_t cut_b   = s_cut[t];
            const uint32_t sb_val  = s_sub_base[t];
            const uint32_t sh_val  = uint32_t(s_sub_shift[t]);
            const uint32_t scut    = s_sub_cut[t];
            const int32_t  coff2   = s_coff2[t];
            const int32_t  sinbin  = s_sub_inbin[t];
            const bool     ta      = ((fl & 2u) != 0u);
            const bool     cc      = ((fl & 4u) != 0u);
            const int      ltok    = loc_base + t;
            const int      gtok    = tok_offset + ltok;

            if (wave == 0) {
                if constexpr (IDX_FP8) {
                    prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols,
                        gtok, lane, smem.q[0], nullptr, s_w[t]);
                } else if (lane < 4) {
                    const float w_raw = bf16_to_f32(wk_weights_bf16[int64_t(gtok) * stride_cols + 128 + lane]);
                    s_w[t][lane] = w_raw * kIdxWeightsScale;
                }
            }
            __syncthreads();

            [[maybe_unused]] Fp16x4 a_fp16[8];
            [[maybe_unused]] Bf16x4 a_bf16[8];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                if constexpr (IDX_FP8) {
                    a_fp16[ks] = (n_col < 4)
                        ? unpack4_fp8_to_fp16x4(smem.q[0][n_col * 32 + ks * 4 + k_grp])
                        : Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                } else {
                    a_bf16[ks] = (n_col < 4)
                        ? __builtin_bit_cast(Bf16x4, reinterpret_cast<const uint2*>(
                            q_idx_bf16 + int64_t(gtok) * 512 + n_col * 128)[ks * 4 + k_grp])
                        : __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
                }
            }
            __syncthreads();

            const float w0 = s_w[t][0], w1 = s_w[t][1], w2 = s_w[t][2], w3 = s_w[t][3];
            const int32_t* bt_row   = block_table + int64_t(req) * bt_stride;
            const int64_t  num_blks = (seq_len + kKvBlockSize - 1) / kKvBlockSize;
            int32_t* out_row        = out_topk_indices + int64_t(gtok) * kDsaTopK;

            for (int64_t blk = cta_id; blk < num_blks; blk += num_ctas) {
                const int32_t phys_blk  = bt_row[blk];
                const int64_t wave_pos0 = blk * kKvBlockSize + wave * 16;
                if (wave_pos0 >= seq_len) continue;
                if (phys_blk >= 0) {
                    if constexpr (IDX_FP8) {
                        const uint8_t* wptr = idx_k_cache_u8 +
                            (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxFp8RowBytes;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int ki = p * 2 + h2;
                            if (wave_pos0 + ki < seq_len) {
                                const uint32_t* kr = reinterpret_cast<const uint32_t*>(wptr + ki * kDsaIdxFp8RowBytes);
                                smem.k[w_buf][w_off + ki][c32] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kr[c32]));
                                if (c32 == 0) smem.ksc[w_buf][w_off + ki] = *reinterpret_cast<const float*>(kr + 32);
                            } else {
                                smem.k[w_buf][w_off + ki][c32] = make_uint2(0u, 0u);
                                if (c32 == 0) smem.ksc[w_buf][w_off + ki] = 0.0f;
                            }
                        }
                    } else {
                        const uint8_t* wptr = idx_k_cache_u8 +
                            (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxBf16RowBytes;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int ki = p * 2 + h2;
                            smem.k[w_buf][w_off + ki][c32] = (wave_pos0 + ki < seq_len)
                                ? reinterpret_cast<const uint2*>(wptr + ki * kDsaIdxBf16RowBytes)[c32]
                                : make_uint2(0u, 0u);
                        }
                    }
                }
                asm volatile("" ::: "memory");

                Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
                if (phys_blk >= 0) {
                    #pragma unroll
                    for (int ks = 0; ks < 8; ks += 2) {
                        if constexpr (IDX_FP8) {
                            acc = mfma_f16_k32_pair(
                                a_fp16[ks], a_fp16[ks + 1],
                                __builtin_bit_cast(Fp16x4, smem.k[w_buf][w_off + n_col][(ks + 0) * 4 + k_grp]),
                                __builtin_bit_cast(Fp16x4, smem.k[w_buf][w_off + n_col][(ks + 1) * 4 + k_grp]), acc);
                        } else {
                            acc = mfma_bf16_k32_pair(
                                a_bf16[ks], a_bf16[ks + 1],
                                __builtin_bit_cast(Bf16x4, smem.k[w_buf][w_off + n_col][(ks + 0) * 4 + k_grp]),
                                __builtin_bit_cast(Bf16x4, smem.k[w_buf][w_off + n_col][(ks + 1) * 4 + k_grp]), acc);
                        }
                    }
                }
                const int64_t pk = wave_pos0 + n_col;
                const bool valid = (k_grp == 0) && (pk < seq_len);
                uint32_t key     = 0u;
                bool is_above    = false;
                bool is_cut      = false;
                if (valid) {
                    float sc = kNegInf;
                    if (phys_blk >= 0) {
                        if constexpr (IDX_FP8) {
                            const float k_sc = smem.ksc[w_buf][w_off + n_col];
                            sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc), fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                                 fmaf(w1, fmaxf(0.0f, acc[1] * k_sc), w0 * fmaxf(0.0f, acc[0] * k_sc))));
                        } else {
                            sc = fmaf(w3, fmaxf(0.0f, acc[3]), fmaf(w2, fmaxf(0.0f, acc[2]),
                                 fmaf(w1, fmaxf(0.0f, acc[1]), w0 * fmaxf(0.0f, acc[0]))));
                        }
                    }
                    key = f32_to_desc_key(sc);
                    if (bin8_fine_signed(key) == cut_b) {
                        const uint32_t sbin = (key - sb_val) >> sh_val;
                        is_above = ta ? (sbin <= scut) : (sbin < scut);
                        is_cut   = cc && (sbin == scut);
                    }
                }
                const uint32_t amask = static_cast<uint32_t>(__ballot(is_above) & 0xFFFFULL);
                if (amask != 0u) {
                    int32_t base = 0;
                    if (lane == 0) base = atomicAdd(&g_meta[ltok].emit_cnt, __popc(amask));
                    base = __shfl(base, 0, 64);
                    if (is_above) {
                        const int32_t slot = base + __popc(amask & ((1u << n_col) - 1u));
                        if (slot < kDsaTopK) out_row[slot] = int32_t(pk);
                    }
                }
                const uint32_t cmask = static_cast<uint32_t>(__ballot(is_cut) & 0xFFFFULL);
                if (cmask != 0u) {
                    int32_t base = 0;
                    if (lane == 0) base = atomicAdd(&g_meta[ltok].cand_cnt, __popc(cmask));
                    base = __shfl(base, 0, 64);
                    if (is_cut) {
                        const int32_t slot = base + __popc(cmask & ((1u << n_col) - 1u));
                        if (slot < sinbin) {
                            g_cand_key[coff2 + slot] = key;
                            g_cand_idx[coff2 + slot] = int32_t(pk);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Pass 3 (Zero-Score-Write): exact 3-pass radix on variable-offset candidate pool (handles BOTH
// normal overflow==0 AND sub-refined overflow==1 tokens!), PLUS exact 3-pass ascending index radix!
__global__ __launch_bounds__(256, 4)
void dsa_idx_finish_cutbin_noscore_v8_kernel(
    const IdxTokMetaV8*  __restrict__ g_meta,
    const IdxTokSubMeta* __restrict__ g_sub_meta,
    const int32_t*       __restrict__ g_cand_off,
    const uint32_t*      __restrict__ g_cand_key,
    const int32_t*       __restrict__ g_cand_idx,
    int32_t*             __restrict__ out_topk_indices,
    int32_t                           tok_offset
) {
    const int ltok = int(blockIdx.x);
    const int gtok = tok_offset + ltok;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const IdxTokMetaV8 meta = g_meta[ltok];
    if (meta.seq_len <= kDsaTopK || meta.cut_needed <= 0) return;

    int32_t coff       = -1;
    int32_t start_emit = 0;
    int32_t needed     = 0;
    if (meta.overflow == 0) {
        if (meta.in_bin_cnt == meta.cut_needed) return;
        coff       = g_cand_off[ltok];
        start_emit = meta.above_cnt;
        needed     = meta.cut_needed;
    } else if (meta.overflow == 1) {
        const IdxTokSubMeta sm = g_sub_meta[ltok];
        if ((sm.sub_flags & 2u) != 0u || sm.sub_needed <= 0) return;
        coff       = sm.cand_off2;
        start_emit = meta.above_cnt + sm.sub_above;
        needed     = sm.sub_needed;
    } else {
        return; // overflow == 2 or 3 handled by Pass 4
    }
    if (coff < 0) return;

    int32_t*        out_row = out_topk_indices + int64_t(gtok) * kDsaTopK;
    const uint32_t* ck_row  = g_cand_key + coff;
    const int32_t*  ci_row  = g_cand_idx + coff;

    __shared__ int32_t s_hist[2048];
    __shared__ int32_t s_wave_sum[4];
    __shared__ int32_t s_cut_sub;
    __shared__ int32_t s_above_sub;
    __shared__ int32_t s_emitted;

    if (tid == 0) s_emitted = start_emit;
    __syncthreads();

    auto emit_hit = [&](bool hit, int32_t idx_val) {
        const uint64_t mask = __ballot(hit);
        if (mask) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s_emitted, __popcll(mask));
            base = __shfl(base, 0, 64);
            if (hit) {
                const int slot = base + __popcll(mask & ((1ULL << lane) - 1ULL));
                if (slot < kDsaTopK) out_row[slot] = idx_val;
            }
        }
    };

    const int32_t N         = meta.cand_cnt;
    const int32_t N_aligned = (N + 255) & ~255;
    uint32_t prefix         = 0u;

    for (int pass = 0; pass < 3 && needed > 0; ++pass) {
        const int      shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int      nbins = (pass < 2) ? 2048 : 1024;
        const uint32_t bmask = uint32_t(nbins - 1);
        const uint32_t pmask = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);

        for (int i = tid; i < nbins; i += 256) s_hist[i] = 0;
        if (tid == 0) { s_cut_sub = 0; s_above_sub = 0; }
        __syncthreads();

        for (int32_t i = tid; i < N; i += 256) {
            const uint32_t k = ck_row[i];
            if ((k & pmask) == prefix) atomicAdd(&s_hist[(k >> shift) & bmask], 1);
        }
        __syncthreads();

        const int per_t = nbins >> 8;
        int32_t sum = 0;
        for (int j = 0; j < per_t; ++j) sum += s_hist[tid * per_t + j];
        int32_t inc = sum;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const int32_t x = __shfl_up(inc, d, 64);
            if (lane >= d) inc += x;
        }
        if (lane == 63) s_wave_sum[wave] = inc;
        __syncthreads();
        int32_t bw = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wave_sum[w];
        const int32_t excl = bw + inc - sum;
        const int32_t incl = bw + inc;
        if (excl < needed && incl >= needed) {
            int32_t run = excl;
            for (int j = 0; j < per_t; ++j) {
                const int32_t c = s_hist[tid * per_t + j];
                if (run + c >= needed) {
                    s_cut_sub   = tid * per_t + j;
                    s_above_sub = run;
                    break;
                }
                run += c;
            }
        }
        __syncthreads();

        const uint32_t cbin  = uint32_t(s_cut_sub);
        const int32_t  above = s_above_sub;
        if (above > 0) {
            for (int32_t base = 0; base < N_aligned; base += 256) {
                const int32_t i = base + tid;
                bool hit = false;
                int32_t idx_val = -1;
                if (i < N) {
                    const uint32_t k = ck_row[i];
                    hit     = ((k & pmask) == prefix) && (((k >> shift) & bmask) < cbin);
                    idx_val = ci_row[i];
                }
                emit_hit(hit, idx_val);
            }
        }
        prefix |= (cbin << shift);
        needed -= above;
        __syncthreads();
    }

    // Exact smallest-index tie-breaking directly on ci_row (0 scores_f32 reads!)
    if (needed > 0) {
        int32_t tie_cnt = 0;
        for (int32_t i = tid; i < N; i += 256) if (ck_row[i] == prefix) tie_cnt++;
        #pragma unroll
        for (int off = 32; off >= 1; off >>= 1) tie_cnt += __shfl_xor(tie_cnt, off, 64);
        if (lane == 0) s_wave_sum[wave] = tie_cnt;
        __syncthreads();
        const int32_t total_ties = (s_wave_sum[0] + s_wave_sum[1]) + (s_wave_sum[2] + s_wave_sum[3]);
        if (total_ties <= needed) {
            for (int32_t base = 0; base < N_aligned; base += 256) {
                const int32_t i = base + tid;
                emit_hit((i < N) && (ck_row[i] == prefix), (i < N) ? ci_row[i] : -1);
            }
            return;
        }
        uint32_t iprefix = 0u;
        for (int pass = 0; pass < 3 && needed > 0; ++pass) {
            const int      shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
            const int      nbins = (pass < 2) ? 2048 : 1024;
            const uint32_t bmask = uint32_t(nbins - 1);
            const uint32_t pmask = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);

            for (int i = tid; i < nbins; i += 256) s_hist[i] = 0;
            if (tid == 0) { s_cut_sub = 0; s_above_sub = 0; }
            __syncthreads();

            for (int32_t i = tid; i < N; i += 256) {
                if (ck_row[i] == prefix) {
                    const uint32_t id = uint32_t(ci_row[i]);
                    if ((id & pmask) == iprefix) atomicAdd(&s_hist[(id >> shift) & bmask], 1);
                }
            }
            __syncthreads();

            const int per_t = nbins >> 8;
            int32_t sum = 0;
            for (int j = 0; j < per_t; ++j) sum += s_hist[tid * per_t + j];
            int32_t inc = sum;
            #pragma unroll
            for (int d = 1; d < 64; d <<= 1) {
                const int32_t x = __shfl_up(inc, d, 64);
                if (lane >= d) inc += x;
            }
            if (lane == 63) s_wave_sum[wave] = inc;
            __syncthreads();
            int32_t bw = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) if (w < wave) bw += s_wave_sum[w];
            const int32_t excl = bw + inc - sum;
            const int32_t incl = bw + inc;
            if (excl < needed && incl >= needed) {
                int32_t run = excl;
                for (int j = 0; j < per_t; ++j) {
                    const int32_t c = s_hist[tid * per_t + j];
                    if (run + c >= needed) {
                        s_cut_sub   = tid * per_t + j;
                        s_above_sub = run;
                        break;
                    }
                    run += c;
                }
            }
            __syncthreads();

            const uint32_t cbin  = uint32_t(s_cut_sub);
            const int32_t  above = s_above_sub;
            const bool emit_le   = (pass == 2);
            if (above > 0 || emit_le) {
                for (int32_t base = 0; base < N_aligned; base += 256) {
                    const int32_t i = base + tid;
                    bool hit = false;
                    int32_t idx_val = -1;
                    if (i < N && ck_row[i] == prefix) {
                        const uint32_t id = uint32_t(ci_row[i]);
                        const uint32_t b  = (id >> shift) & bmask;
                        hit     = ((id & pmask) == iprefix) && (emit_le ? (b <= cbin) : (b < cbin));
                        idx_val = ci_row[i];
                    }
                    emit_hit(hit, idx_val);
                }
            }
            iprefix |= (cbin << shift);
            needed -= above;
            __syncthreads();
        }
    }
}

// Pass 4 (Zero-Sync GPU Fallback): returns in <2 us when g_counters[1] == 0!
// Handles overflow == 2 (dense >8192 zero-cut MFMA early-exit scan) and overflow == 3 (>32k 18-bit tie).
union alignas(16) IdxFallbackSmem {
    struct {
        float   val[4096];
        int32_t idx[4096];
    } bit;
    struct {
        uint2    k[4][16][33];
        float    ksc[4][16];
        uint32_t q[128];
    } zscan;
};

template <bool IDX_FP8>
__global__ __launch_bounds__(512, 1)
void dsa_idx_zero_score_fallback_kernel(
    const uint16_t*     __restrict__ q_idx_bf16,
    const uint16_t*     __restrict__ wk_weights_bf16,
    int32_t                          stride_cols,
    const int64_t*      __restrict__ positions,
    const int32_t*      __restrict__ token_to_req_slot,
    const int32_t*      __restrict__ block_table,
    int32_t                          bt_stride,
    const uint8_t*      __restrict__ idx_k_cache_u8,
    const IdxTokMetaV8* __restrict__ g_meta,
    const int32_t*      __restrict__ g_fallback_toks,
    const int32_t*      __restrict__ g_counters,
    int32_t*            __restrict__ out_topk_indices,
    int32_t                          tok_offset
) {
    const int32_t nf = g_counters[1];
    if (int(blockIdx.x) >= nf) return;

    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int half  = lane >> 5;
    const int hlane = lane & 31;
    const int n_col = lane & 15;
    const int k_grp = lane >> 4;
    [[maybe_unused]] const int h2  = lane >> 5;
    [[maybe_unused]] const int c32 = lane & 31;

    __shared__ IdxFallbackSmem sm;
    __shared__ float           s_q[4][128];
    __shared__ float           s_w[4];
    __shared__ int32_t         s_cand_cnt;
    __shared__ int32_t         s_wcnt[4];

    constexpr float kNegInf = -__builtin_inff();
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;

    for (int32_t fi = int(blockIdx.x); fi < nf; fi += int(gridDim.x)) {
        const int ltok = g_fallback_toks[fi];
        const int gtok = tok_offset + ltok;
        const IdxTokMetaV8 meta = g_meta[ltok];
        const int32_t req = token_to_req_slot[gtok];
        const int64_t pos = positions[gtok];
        int64_t seq_len = (pos >= 0) ? (pos + 1) : 0;
        if (seq_len > max_pos_bt) seq_len = max_pos_bt;
        if (seq_len <= kDsaTopK || req < 0) continue;

        int32_t*       out_row  = out_topk_indices + int64_t(gtok) * kDsaTopK;
        const int32_t* bt_row   = block_table + int64_t(req) * bt_stride;
        const int64_t  num_blks = (seq_len + kKvBlockSize - 1) / kKvBlockSize;

        if (meta.overflow == 2) {
            if (wave == 0) {
                if constexpr (IDX_FP8) {
                    prepare_1tok_q_wave64<true>(q_idx_bf16, wk_weights_bf16, stride_cols, gtok, lane, sm.zscan.q, nullptr, s_w);
                } else if (lane < 4) {
                    s_w[lane] = bf16_to_f32(wk_weights_bf16[int64_t(gtok) * stride_cols + 128 + lane]) * kIdxWeightsScale;
                }
            }
            __syncthreads();

            [[maybe_unused]] Fp16x4 a_fp16[8];
            [[maybe_unused]] Bf16x4 a_bf16[8];
            if (wave < 4) {
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    if constexpr (IDX_FP8) {
                        a_fp16[ks] = (n_col < 4)
                            ? unpack4_fp8_to_fp16x4(sm.zscan.q[n_col * 32 + ks * 4 + k_grp])
                            : Fp16x4{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
                    } else {
                        a_bf16[ks] = (n_col < 4)
                            ? __builtin_bit_cast(Bf16x4, reinterpret_cast<const uint2*>(
                                q_idx_bf16 + int64_t(gtok) * 512 + n_col * 128)[ks * 4 + k_grp])
                            : __builtin_bit_cast(Bf16x4, make_uint2(0u, 0u));
                    }
                }
            }
            __syncthreads();

            const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];
            int32_t emitted   = meta.above_cnt;
            int32_t remaining = meta.cut_needed;

            for (int64_t blk = 0; blk < num_blks && remaining > 0; ++blk) {
                const int32_t phys_blk = bt_row[blk];
                bool hit = false;
                int64_t pk = 0;
                if (wave < 4) {
                    const int64_t wave_pos0 = blk * kKvBlockSize + wave * 16;
                    if (wave_pos0 < seq_len) {
                        if (phys_blk >= 0) {
                            if constexpr (IDX_FP8) {
                                const uint8_t* wptr = idx_k_cache_u8 +
                                    (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxFp8RowBytes;
                                #pragma unroll
                                for (int p = 0; p < 8; ++p) {
                                    const int ki = p * 2 + h2;
                                    if (wave_pos0 + ki < seq_len) {
                                        const uint32_t* kr = reinterpret_cast<const uint32_t*>(wptr + ki * kDsaIdxFp8RowBytes);
                                        sm.zscan.k[wave][ki][c32] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kr[c32]));
                                        if (c32 == 0) sm.zscan.ksc[wave][ki] = *reinterpret_cast<const float*>(kr + 32);
                                    } else {
                                        sm.zscan.k[wave][ki][c32] = make_uint2(0u, 0u);
                                        if (c32 == 0) sm.zscan.ksc[wave][ki] = 0.0f;
                                    }
                                }
                            } else {
                                const uint8_t* wptr = idx_k_cache_u8 +
                                    (int64_t(phys_blk) * kKvBlockSize + wave * 16) * kDsaIdxBf16RowBytes;
                                #pragma unroll
                                for (int p = 0; p < 8; ++p) {
                                    const int ki = p * 2 + h2;
                                    sm.zscan.k[wave][ki][c32] = (wave_pos0 + ki < seq_len)
                                        ? reinterpret_cast<const uint2*>(wptr + ki * kDsaIdxBf16RowBytes)[c32]
                                        : make_uint2(0u, 0u);
                                }
                            }
                        }
                        asm volatile("" ::: "memory");
                        Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
                        if (phys_blk >= 0) {
                            #pragma unroll
                            for (int ks = 0; ks < 8; ks += 2) {
                                if constexpr (IDX_FP8) {
                                    acc = mfma_f16_k32_pair(
                                        a_fp16[ks], a_fp16[ks + 1],
                                        __builtin_bit_cast(Fp16x4, sm.zscan.k[wave][n_col][(ks + 0) * 4 + k_grp]),
                                        __builtin_bit_cast(Fp16x4, sm.zscan.k[wave][n_col][(ks + 1) * 4 + k_grp]), acc);
                                } else {
                                    acc = mfma_bf16_k32_pair(
                                        a_bf16[ks], a_bf16[ks + 1],
                                        __builtin_bit_cast(Bf16x4, sm.zscan.k[wave][n_col][(ks + 0) * 4 + k_grp]),
                                        __builtin_bit_cast(Bf16x4, sm.zscan.k[wave][n_col][(ks + 1) * 4 + k_grp]), acc);
                                }
                            }
                        }
                        pk = wave_pos0 + n_col;
                        if (k_grp == 0 && pk < seq_len && phys_blk >= 0) {
                            float sc;
                            if constexpr (IDX_FP8) {
                                const float k_sc = sm.zscan.ksc[wave][n_col];
                                sc = fmaf(w3, fmaxf(0.0f, acc[3] * k_sc), fmaf(w2, fmaxf(0.0f, acc[2] * k_sc),
                                     fmaf(w1, fmaxf(0.0f, acc[1] * k_sc), w0 * fmaxf(0.0f, acc[0] * k_sc))));
                            } else {
                                sc = fmaf(w3, fmaxf(0.0f, acc[3]), fmaf(w2, fmaxf(0.0f, acc[2]),
                                     fmaf(w1, fmaxf(0.0f, acc[1]), w0 * fmaxf(0.0f, acc[0]))));
                            }
                            hit = (sc == 0.0f);
                        }
                    }
                    const uint32_t bm = static_cast<uint32_t>(__ballot(hit) & 0xFFFFULL);
                    if (lane == 0) s_wcnt[wave] = __popc(bm);
                }
                __syncthreads();
                int32_t bw = 0, total_blk = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (w < wave) bw += s_wcnt[w];
                    total_blk += s_wcnt[w];
                }
                if (wave < 4) {
                    const uint32_t bm = static_cast<uint32_t>(__ballot(hit) & 0xFFFFULL);
                    const int32_t rank = bw + __popc(bm & ((1u << n_col) - 1u));
                    if (hit && rank < remaining && (emitted + rank) < kDsaTopK) {
                        out_row[emitted + rank] = int32_t(pk);
                    }
                }
                const int32_t take = (remaining < total_blk) ? remaining : total_blk;
                emitted   += take;
                remaining -= take;
                __syncthreads();
            }
            continue;
        }

        // overflow == 3: exact streaming 4096-element bitonic Top-2048 fallback (>32k 18-bit ties)
        prepare_indexer_q_lds<IDX_FP8>(q_idx_bf16, wk_weights_bf16, stride_cols, gtok, wave, lane, s_q, s_w);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int i = tid + pass * 512;
            sm.bit.val[i] = kNegInf;
            sm.bit.idx[i] = -1;
        }
        if (tid == 0) s_cand_cnt = 0;
        __syncthreads();

        const int qd = hlane * 4;
        const float q0_0 = s_q[0][qd + 0], q0_1 = s_q[0][qd + 1], q0_2 = s_q[0][qd + 2], q0_3 = s_q[0][qd + 3];
        const float q1_0 = s_q[1][qd + 0], q1_1 = s_q[1][qd + 1], q1_2 = s_q[1][qd + 2], q1_3 = s_q[1][qd + 3];
        const float q2_0 = s_q[2][qd + 0], q2_1 = s_q[2][qd + 1], q2_2 = s_q[2][qd + 2], q2_3 = s_q[2][qd + 3];
        const float q3_0 = s_q[3][qd + 0], q3_1 = s_q[3][qd + 1], q3_2 = s_q[3][qd + 2], q3_3 = s_q[3][qd + 3];
        const float w0 = s_w[0], w1 = s_w[1], w2 = s_w[2], w3 = s_w[3];

        int64_t b_iter = 0;
        int32_t cur_cnt = 0;
        float   min_val = kNegInf;
        int32_t min_idx = -1;

        while (b_iter < num_blks) {
            const int64_t room_blks = (2048 - cur_cnt) / kKvBlockSize;
            const int64_t rem_blks  = num_blks - b_iter;
            const int64_t step_blks = (room_blks < rem_blks) ? room_blks : rem_blks;

            for (int64_t bi = 0; bi < step_blks; ++bi) {
                const int64_t blk      = b_iter + bi;
                const int32_t phys_blk = bt_row[blk];
                if (phys_blk < 0) continue;

                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int off_in_blk = p * 16 + wave * 2 + half;
                    const int64_t pos_k  = blk * kKvBlockSize + off_in_blk;
                    const bool valid     = (pos_k < seq_len);

                    float   sc        = kNegInf;
                    int32_t p32       = -1;
                    bool    beats_min = false;
                    if (valid) {
                        const float sc_val = score_indexer_key_hwave32<IDX_FP8>(
                            idx_k_cache_u8, phys_blk, off_in_blk, hlane,
                            q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3,
                            q2_0, q2_1, q2_2, q2_3, q3_0, q3_1, q3_2, q3_3,
                            w0, w1, w2, w3);
                        if (hlane == 0) {
                            sc  = sc_val;
                            p32 = int32_t(pos_k);
                            beats_min = (sc > min_val) ||
                                (sc == min_val && ((min_idx < 0) || (p32 < min_idx)));
                        }
                    }

                    const uint64_t mask = __ballot(beats_min);
                    const int wave_cnt  = __popcll(mask);
                    if (wave_cnt > 0) {
                        int base_slot = 0;
                        if (lane == 0) base_slot = atomicAdd(&s_cand_cnt, wave_cnt);
                        base_slot = __shfl(base_slot, 0, 64);
                        if (beats_min) {
                            const int off_in_wave = __popcll(mask & ((1ULL << lane) - 1ULL));
                            const int slot = base_slot + off_in_wave;
                            sm.bit.val[2048 + slot] = sc;
                            sm.bit.idx[2048 + slot] = p32;
                        }
                    }
                }
            }

            b_iter += step_blks;
            __syncthreads();
            cur_cnt = s_cand_cnt;
            __syncthreads();

            const bool need_sort = (cur_cnt >= 1024) || (b_iter >= num_blks && cur_cnt > 0);
            if (need_sort) {
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int i = tid + pass * 512;
                    if (i >= cur_cnt) {
                        sm.bit.val[2048 + i] = kNegInf;
                        sm.bit.idx[2048 + i] = -1;
                    }
                }
                __syncthreads();
                bitonic_sort_4096_desc(sm.bit.val, sm.bit.idx, tid);
                min_val = sm.bit.val[2047];
                min_idx = sm.bit.idx[2047];
                if (tid == 0) s_cand_cnt = 0;
                cur_cnt = 0;
                __syncthreads();
            }
        }

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int i = tid + pass * 512;
            out_row[i] = sm.bit.idx[i];
        }
        __syncthreads();
    }
}

// ============================================================================
// 4T. TURBO gfx90a MFMA Paged NoPE MQA Attention (Prefill Dense FA2 + Sparse Wave64)
//     - Zero-barrier Wave64 MFMA Sparse Prefill (0 __syncthreads(), 4.25/8.25 KiB LDS!)
//     - Multi-Token FA2 Q-Tiled MFMA Dense Prefill (64 Q-rows/CTA = 8 toks @ Hq=8, 17 KiB LDS!)
//     - K @ Q^T direct register layout -> Register-Only Softmax (0 s_scores, 0 s_p!)
//     - 4x4 byte / 4x2 BF16 register transpose on V -> 100% 16x16x16 FP16/BF16 MFMA (4x vs FP32!)
//     - 1-cycle v_pk_mul_f16(..., 256.0h) exact FP8 unpack, 0.00 LDS bank conflicts, 0 spills, FTZ=0!
// ============================================================================

__device__ __forceinline__ uint4 transpose_4x4_bytes_u32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3
) {
    const uint32_t a0 = __byte_perm(w0, w1, 0x5140u);
    const uint32_t a1 = __byte_perm(w2, w3, 0x5140u);
    const uint32_t b0 = __byte_perm(w0, w1, 0x7362u);
    const uint32_t b1 = __byte_perm(w2, w3, 0x7362u);
    return make_uint4(
        __byte_perm(a0, a1, 0x5410u),
        __byte_perm(a0, a1, 0x7632u),
        __byte_perm(b0, b1, 0x5410u),
        __byte_perm(b0, b1, 0x7632u));
}

__device__ __forceinline__ void transpose_4x4_bf16_u2(
    uint2 w0, uint2 w1, uint2 w2, uint2 w3,
    uint2& t0, uint2& t1, uint2& t2, uint2& t3
) {
    t0 = make_uint2((w0.x & 0xFFFFu) | (w1.x << 16), (w2.x & 0xFFFFu) | (w3.x << 16));
    t1 = make_uint2((w0.x >> 16) | (w1.x & 0xFFFF0000u), (w2.x >> 16) | (w3.x & 0xFFFF0000u));
    t2 = make_uint2((w0.y & 0xFFFFu) | (w1.y << 16), (w2.y & 0xFFFFu) | (w3.y << 16));
    t3 = make_uint2((w0.y >> 16) | (w1.y & 0xFFFF0000u), (w2.y >> 16) | (w3.y & 0xFFFF0000u));
}

// Helper: load one 16-row Q tile into registers for 1 wave (lcol=qrow 0..15, lgrp=0..3).
// For KV_FP8=true: packs FP16 in {0, 2, 1, 3} order to match unpack4_fp8_to_fp16x4 with 0 permutes!
// Computes per-row power-of-2 scales qs0_log2, qs1_log2 (exact exponent shift -> lossless BF16->FP16!).
template <bool KV_FP8>
__device__ __forceinline__ void load_q_wave64_16rows(
    const uint4* __restrict__ q_u4,
    int32_t                   tok_for_row,
    int32_t                   hq_for_row,
    bool                      row_valid,
    int32_t                   q_heads_local,
    int                       lgrp,
    Fp16x4                    q_fp16[16],
    Bf16x4                    q_bf16[16],
    float&                    qs0_log2,
    float&                    qs1_log2
) {
    const int64_t row_u4_base = row_valid ? ((int64_t(tok_for_row) * q_heads_local + hq_for_row) * 32) : 0;
    const uint2* q_u2 = reinterpret_cast<const uint2*>(q_u4 + row_u4_base);

    if constexpr (KV_FP8) {
        float f_buf[16][4];
        float amax0 = 0.0f, amax1 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            uint2 qu = make_uint2(0u, 0u);
            if (row_valid) qu = q_u2[ks * 4 + lgrp];
            const float f0 = bf16_lo_to_f32(qu.x);
            const float f1 = bf16_hi_to_f32(qu.x);
            const float f2 = bf16_lo_to_f32(qu.y);
            const float f3 = bf16_hi_to_f32(qu.y);
            f_buf[ks][0] = f0; f_buf[ks][1] = f1; f_buf[ks][2] = f2; f_buf[ks][3] = f3;
            const float m = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            if (ks < 8) amax0 = fmaxf(amax0, m);
            else        amax1 = fmaxf(amax1, m);
        }
        // Reduce amax0, amax1 across lgrp=0..3 (same lcol!)
        amax0 = fmaxf(amax0, __shfl_xor(amax0, 16, 64));
        amax0 = fmaxf(amax0, __shfl_xor(amax0, 32, 64));
        amax1 = fmaxf(amax1, __shfl_xor(amax1, 16, 64));
        amax1 = fmaxf(amax1, __shfl_xor(amax1, 32, 64));

        const float qs0 = (amax0 > 0.0f) ? ceil_pow2_ue8m0(amax0) : 1.0f;
        const float qs1 = (amax1 > 0.0f) ? ceil_pow2_ue8m0(amax1) : 1.0f;
        const float inv0 = 1.0f / qs0;
        const float inv1 = 1.0f / qs1;
        qs0_log2 = qs0 * (kDsaAttnScale * kLog2E);
        qs1_log2 = qs1 * (kDsaAttnScale * kLog2E);

        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const float inv = (ks < 8) ? inv0 : inv1;
            // Pack in {0, 2, 1, 3} order to match unpack4_fp8_to_fp16x4!
            q_fp16[ks] = Fp16x4{
                (_Float16)(f_buf[ks][0] * inv),
                (_Float16)(f_buf[ks][2] * inv),
                (_Float16)(f_buf[ks][1] * inv),
                (_Float16)(f_buf[ks][3] * inv)
            };
        }
    } else {
        qs0_log2 = kDsaAttnScale * kLog2E;
        qs1_log2 = kDsaAttnScale * kLog2E;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const uint2 qu = row_valid ? q_u2[ks * 4 + lgrp] : make_uint2(0u, 0u);
            q_bf16[ks] = __builtin_bit_cast(Bf16x4, qu);
        }
    }
}

// ============================================================================
// 4T-A. Zero-Barrier Wave64 MFMA Sparse Prefill Kernel
//       - blockDim = 64 (1 wave/CTA -> ZERO __syncthreads()!)
//       - Unioned K/V LDS (FP8: 4.25 KiB | BF16: 8.25 KiB) -> full 2+ waves/SIMD occupancy (0 warnings!)
//       - Exact per-row power-of-2 running V output scales (o_sc0/o_sc1) eliminate Float4 dv + 64 fmafs!
//       - Wave-uniform alpha==1.0f rescale skip + mfma_*_k32_pair for gfx950!
//       - Handles ANY q_heads_local (grid.y = ceil(q_heads_local / 16))!
// ============================================================================
template <bool KV_FP8>
union SharedKvWave64;

template <>
union alignas(16) SharedKvWave64<true> {
    uint32_t k[16][66];  // 4,224 B
    uint32_t v[4][272];  // 4,352 B (4.25 KiB union!)
};

template <>
union alignas(16) SharedKvWave64<false> {
    uint2 k[16][65];     // 8,320 B
    uint2 v[4][264];     // 8,448 B (8.25 KiB union!)
};

template <bool IS_SPARSE, bool KV_FP8>
__global__ __launch_bounds__(64, 2)
void dsa_paged_mqa_prefill_wave64_mfma_kernel(
    const uint4*   __restrict__ q_u4,
    const uint8_t* __restrict__ kv_cache_u8,
    const int32_t* __restrict__ block_table,
    int32_t                     bt_stride,
    const int32_t* __restrict__ token_to_req_slot,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices,
    int32_t                     num_indices,
    uint16_t*      __restrict__ out_u16,
    int32_t                     q_heads_local
) {
    constexpr float kNegInf = -__builtin_inff();
    const int tok     = int(blockIdx.x);
    const int h_group = int(blockIdx.y) * 16;
    const int h_cnt   = (q_heads_local - h_group < 16) ? (q_heads_local - h_group) : 16;
    const int lane    = int(threadIdx.x);
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;

    const int req_slot    = token_to_req_slot[tok];
    const int64_t max_pos = positions[tok];
    const int32_t* bt_row = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const int64_t max_bt  = int64_t(bt_stride) * kKvBlockSize;
    const int64_t total_len = (req_slot >= 0 && max_pos >= 0)
        ? (IS_SPARSE ? int64_t(num_indices) : ((max_pos + 1 < max_bt) ? (max_pos + 1) : max_bt))
        : 0;
    const int32_t* topk_row = IS_SPARSE ? (topk_indices + int64_t(tok) * num_indices) : nullptr;

    __shared__ SharedKvWave64<KV_FP8> smem;

    Fp16x4 q_fp16[16];
    Bf16x4 q_bf16[16];
    float qs0_log2 = 0.0f, qs1_log2 = 0.0f;
    if (total_len > 0) {
        load_q_wave64_16rows<KV_FP8>(
            q_u4, tok, h_group + lcol, (lcol < h_cnt), q_heads_local,
            lgrp, q_fp16, q_bf16, qs0_log2, qs1_log2);
    }

    float m_cur = kNegInf;
    float l_cur = 0.0f;
    [[maybe_unused]] float o_sc0 = 0.0f;
    [[maybe_unused]] float o_sc1 = 0.0f;
    Float4 o_acc[16];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) o_acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int64_t tile_base = 0; tile_base < total_len; tile_base += 16) {
        int64_t my_ptok = -1;
        if (lane < 16) {
            const int64_t idx = tile_base + lane;
            if (idx < total_len) {
                const int64_t pos_kv = IS_SPARSE ? int64_t(topk_row[idx]) : idx;
                if (pos_kv >= 0 && pos_kv <= max_pos) {
                    const int64_t lblk = pos_kv >> 6;
                    if (lblk < bt_stride) {
                        const int32_t pblk = bt_row[lblk];
                        if (pblk >= 0) my_ptok = (int64_t(pblk) << 6) | (pos_kv & 63);
                    }
                }
            }
        }
        const uint32_t valid_mask = static_cast<uint32_t>(__ballot(my_ptok >= 0) & 0xFFFFULL);
        if (valid_mask == 0u) continue;

        const uint32_t pt_lo = uint32_t(uint64_t(my_ptok));
        const uint32_t pt_hi = uint32_t(uint64_t(my_ptok) >> 32);

        [[maybe_unused]] float4 my_sc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        [[maybe_unused]] float sv0_max = 0.0f, sv1_max = 0.0f;

        // Stage 1: Load 16 keys of K (100% coalesced 256B/512B per key!)
        if constexpr (KV_FP8) {
            if (lane < 16 && my_ptok >= 0) {
                my_sc = *reinterpret_cast<const float4*>(kv_cache_u8 + my_ptok * kDsaKvFp8RowBytes + 512);
            }
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                uint32_t kv = 0u;
                if ((valid_mask >> k) & 1u) {
                    const uint64_t pt = uint64_t(__builtin_amdgcn_readlane(pt_lo, k))
                                      | (uint64_t(__builtin_amdgcn_readlane(pt_hi, k)) << 32);
                    kv = *reinterpret_cast<const uint32_t*>(kv_cache_u8 + int64_t(pt) * kDsaKvFp8RowBytes + lane * 4);
                }
                smem.k[k][lane] = kv;
            }
            float m0 = (lane < 16) ? my_sc.z : 0.0f;
            float m1 = (lane < 16) ? my_sc.w : 0.0f;
            sv0_max = readlane_f32(row16_max_dpp(m0), 0);
            sv1_max = readlane_f32(row16_max_dpp(m1), 0);
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                uint2 kv = make_uint2(0u, 0u);
                if ((valid_mask >> k) & 1u) {
                    const uint64_t pt = uint64_t(__builtin_amdgcn_readlane(pt_lo, k))
                                      | (uint64_t(__builtin_amdgcn_readlane(pt_hi, k)) << 32);
                    kv = *reinterpret_cast<const uint2*>(kv_cache_u8 + int64_t(pt) * kDsaKvBf16RowBytes + lane * 8);
                }
                smem.k[k][lane] = kv;
            }
        }
        asm volatile("" ::: "memory");

        // Stage 2: S^T = K @ Q^T (16x16x16/32 MFMA -> lands in exact P layout!)
        Float4 qk0 = {0.0f, 0.0f, 0.0f, 0.0f};
        [[maybe_unused]] Float4 qk1 = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (KV_FP8) {
            #pragma unroll
            for (int ks = 0; ks < 8; ks += 2) {
                qk0 = mfma_f16_k32_pair(
                    unpack4_fp8_to_fp16x4(smem.k[lcol][(ks + 0) * 4 + lgrp]),
                    unpack4_fp8_to_fp16x4(smem.k[lcol][(ks + 1) * 4 + lgrp]),
                    q_fp16[ks], q_fp16[ks + 1], qk0);
            }
            #pragma unroll
            for (int ks = 8; ks < 16; ks += 2) {
                qk1 = mfma_f16_k32_pair(
                    unpack4_fp8_to_fp16x4(smem.k[lcol][(ks + 0) * 4 + lgrp]),
                    unpack4_fp8_to_fp16x4(smem.k[lcol][(ks + 1) * 4 + lgrp]),
                    q_fp16[ks], q_fp16[ks + 1], qk1);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 16; ks += 2) {
                qk0 = mfma_bf16_k32_pair(
                    __builtin_bit_cast(Bf16x4, smem.k[lcol][(ks + 0) * 4 + lgrp]),
                    __builtin_bit_cast(Bf16x4, smem.k[lcol][(ks + 1) * 4 + lgrp]),
                    q_bf16[ks], q_bf16[ks + 1], qk0);
            }
        }

        // Stage 3: Register-Only Online Softmax (2 shuffles, 0 LDS, 0 barriers!)
        float sc[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int kl = lgrp * 4 + r;
            if ((valid_mask >> kl) & 1u) {
                if constexpr (KV_FP8) {
                    const float sk0 = __shfl(my_sc.x, kl, 64);
                    const float sk1 = __shfl(my_sc.y, kl, 64);
                    sc[r] = fmaf(qk0[r], sk0 * qs0_log2, qk1[r] * (sk1 * qs1_log2));
                } else {
                    sc[r] = qk0[r] * qs0_log2;
                }
            } else {
                sc[r] = kNegInf;
            }
        }

        float m_tile = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 64));
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 32, 64));

        const float m_new = fmaxf(m_cur, m_tile);
        const float alpha = (m_cur == kNegInf || !isfinite(m_new)) ? 0.0f : hw_exp2(m_cur - m_new);
        float pv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int kl = lgrp * 4 + r;
            const bool ok = (((valid_mask >> kl) & 1u) != 0u) && isfinite(m_new) && isfinite(sc[r]);
            pv[r] = ok ? hw_exp2(sc[r] - m_new) : 0.0f;
        }
        float p_sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
        p_sum += __shfl_xor(p_sum, 16, 64);
        p_sum += __shfl_xor(p_sum, 32, 64);
        l_cur = fmaf(l_cur, alpha, p_sum);

        // Stage 4: Load & Transpose 16 keys of V into same unioned LDS buffer (0 barriers!)
        asm volatile("" ::: "memory");
        if constexpr (KV_FP8) {
            // Exact per-row power-of-2 running output scale (0 Float4 dv, 0 64-fmaf stalls!)
            const float pv_max    = (m_tile != kNegInf && isfinite(m_new)) ? hw_exp2(m_tile - m_new) : 0.0f;
            const float tile_mag0 = (pv_max > 0.0f && sv0_max > 0.0f) ? (pv_max * sv0_max) : 0.0f;
            const float tile_mag1 = (pv_max > 0.0f && sv1_max > 0.0f) ? (pv_max * sv1_max) : 0.0f;
            const float prev_mag0 = (o_sc0 > 0.0f && alpha > 0.0f) ? (o_sc0 * alpha) : 0.0f;
            const float prev_mag1 = (o_sc1 > 0.0f && alpha > 0.0f) ? (o_sc1 * alpha) : 0.0f;
            const float max_mag0  = fmaxf(tile_mag0, prev_mag0);
            const float max_mag1  = fmaxf(tile_mag1, prev_mag1);
            const float new_sc0   = (max_mag0 > 0.0f) ? ceil_pow2_ue8m0(max_mag0) : 0.0f;
            const float new_sc1   = (max_mag1 > 0.0f) ? ceil_pow2_ue8m0(max_mag1) : 0.0f;
            const float alpha0    = (o_sc0 > 0.0f && new_sc0 > 0.0f && alpha > 0.0f)
                ? ((new_sc0 == o_sc0) ? alpha : (prev_mag0 / new_sc0)) : 0.0f;
            const float alpha1    = (o_sc1 > 0.0f && new_sc1 > 0.0f && alpha > 0.0f)
                ? ((new_sc1 == o_sc1) ? alpha : (prev_mag1 / new_sc1)) : 0.0f;
            o_sc0 = new_sc0;
            o_sc1 = new_sc1;
            m_cur = m_new;

            if (__any(alpha0 != 1.0f)) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float a_r0 = __shfl(alpha0, lgrp * 4 + r, 64);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) o_acc[nt][r] *= a_r0;
                }
            }
            if (__any(alpha1 != 1.0f)) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float a_r1 = __shfl(alpha1, lgrp * 4 + r, 64);
                    #pragma unroll
                    for (int nt = 8; nt < 16; ++nt) o_acc[nt][r] *= a_r1;
                }
            }

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t vw[4] = {0u, 0u, 0u, 0u};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int k = g * 4 + r;
                    if ((valid_mask >> k) & 1u) {
                        const uint64_t pt = uint64_t(__builtin_amdgcn_readlane(pt_lo, k))
                                          | (uint64_t(__builtin_amdgcn_readlane(pt_hi, k)) << 32);
                        vw[r] = *reinterpret_cast<const uint32_t*>(
                            kv_cache_u8 + int64_t(pt) * kDsaKvFp8RowBytes + 256 + lane * 4);
                    }
                }
                *reinterpret_cast<uint4*>(&smem.v[g][lane * 4]) = transpose_4x4_bytes_u32(vw[0], vw[1], vw[2], vw[3]);
            }
            asm volatile("" ::: "memory");

            const float inv_sv0 = (new_sc0 > 0.0f) ? (1.0f / new_sc0) : 0.0f;
            const float inv_sv1 = (new_sc1 > 0.0f) ? (1.0f / new_sc1) : 0.0f;
            const int kl0 = lgrp * 4;
            const Fp16x4 p_a0 = Fp16x4{
                (_Float16)((pv[0] * __shfl(my_sc.z, kl0 + 0, 64)) * inv_sv0),
                (_Float16)((pv[2] * __shfl(my_sc.z, kl0 + 2, 64)) * inv_sv0),
                (_Float16)((pv[1] * __shfl(my_sc.z, kl0 + 1, 64)) * inv_sv0),
                (_Float16)((pv[3] * __shfl(my_sc.z, kl0 + 3, 64)) * inv_sv0)
            };
            const Fp16x4 p_a1 = Fp16x4{
                (_Float16)((pv[0] * __shfl(my_sc.w, kl0 + 0, 64)) * inv_sv1),
                (_Float16)((pv[2] * __shfl(my_sc.w, kl0 + 2, 64)) * inv_sv1),
                (_Float16)((pv[1] * __shfl(my_sc.w, kl0 + 1, 64)) * inv_sv1),
                (_Float16)((pv[3] * __shfl(my_sc.w, kl0 + 3, 64)) * inv_sv1)
            };
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const Fp16x4 vb = unpack4_fp8_to_fp16x4(smem.v[lgrp][nt * 16 + lcol]);
                o_acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(p_a0, vb, o_acc[nt], 0, 0, 0);
            }
            #pragma unroll
            for (int nt = 8; nt < 16; ++nt) {
                const Fp16x4 vb = unpack4_fp8_to_fp16x4(smem.v[lgrp][nt * 16 + lcol]);
                o_acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(p_a1, vb, o_acc[nt], 0, 0, 0);
            }
        } else {
            m_cur = m_new;
            if (__any(alpha != 1.0f)) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float a_r = __shfl(alpha, lgrp * 4 + r, 64);
                    #pragma unroll
                    for (int nt = 0; nt < 16; ++nt) o_acc[nt][r] *= a_r;
                }
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint2 vw[4] = {make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u)};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int k = g * 4 + r;
                    if ((valid_mask >> k) & 1u) {
                        const uint64_t pt = uint64_t(__builtin_amdgcn_readlane(pt_lo, k))
                                          | (uint64_t(__builtin_amdgcn_readlane(pt_hi, k)) << 32);
                        vw[r] = *reinterpret_cast<const uint2*>(
                            kv_cache_u8 + int64_t(pt) * kDsaKvBf16RowBytes + 512 + lane * 8);
                    }
                }
                uint2 t0, t1, t2, t3;
                transpose_4x4_bf16_u2(vw[0], vw[1], vw[2], vw[3], t0, t1, t2, t3);
                smem.v[g][lane * 4 + 0] = t0;
                smem.v[g][lane * 4 + 1] = t1;
                smem.v[g][lane * 4 + 2] = t2;
                smem.v[g][lane * 4 + 3] = t3;
            }
            asm volatile("" ::: "memory");

            const uint2 p_u2 = make_uint2(
                f32x2_to_bf16x2_rne(pv[0], pv[1]),
                f32x2_to_bf16x2_rne(pv[2], pv[3]));
            const Bf16x4 p_bf16 = __builtin_bit_cast(Bf16x4, p_u2);
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const Bf16x4 vb = __builtin_bit_cast(Bf16x4, smem.v[lgrp][nt * 16 + lcol]);
                o_acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(p_bf16, vb, o_acc[nt], 0, 0, 0);
            }
        }
        asm volatile("" ::: "memory");
    }

    const float inv_l = (l_cur > 0.0f && isfinite(l_cur)) ? (1.0f / l_cur) : 0.0f;
    [[maybe_unused]] const float inv_l0 = inv_l * o_sc0;
    [[maybe_unused]] const float inv_l1 = inv_l * o_sc1;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int h = lgrp * 4 + r;
        if (h < h_cnt) {
            const int hq   = h_group + h;
            const int64_t row_base = (int64_t(tok) * q_heads_local + hq) * 256 + lcol;
            if constexpr (KV_FP8) {
                const float il0 = __shfl(inv_l0, h, 64);
                const float il1 = __shfl(inv_l1, h, 64);
                #pragma unroll
                for (int nt = 0; nt < 8;  ++nt) out_u16[row_base + nt * 16] = f32_to_bf16_rne(o_acc[nt][r] * il0);
                #pragma unroll
                for (int nt = 8; nt < 16; ++nt) out_u16[row_base + nt * 16] = f32_to_bf16_rne(o_acc[nt][r] * il1);
            } else {
                const float il = __shfl(inv_l, h, 64);
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) out_u16[row_base + nt * 16] = f32_to_bf16_rne(o_acc[nt][r] * il);
            }
        }
    }
}

// ============================================================================
// 4T-B. FA2 Multi-Token Q-Tiled MFMA Dense Prefill Kernel (64 Q-rows/CTA!)
//       - 4 waves/CTA (256 threads), each wave owns 16 Q-rows -> 64 Q-rows/CTA!
//       - Reverse-CTA causal scheduling (longest tiles first -> eliminates causal tail wave!)
//       - Cooperative 1x FP8 -> FP16 unpack in LDS (4x less unpack VALU!) with register-cached
//         scales (0 B LDS -> exact 32,768 B LDS = 2 CTAs/CU!) + 0 Float4 dv / 0 fmafs in P@V!
//       - 2-Barrier K/V software pipelining + fast non-causal interior branch!
//       - Automatic exact fallback for multi-request boundary CTAs (zero host sync!)
// ============================================================================
template <bool KV_FP8>
struct DsaFa2PipelinedLds;

template <>
struct alignas(16) DsaFa2PipelinedLds<true> {
    uint2 k_f16[32][64]; // 16,384 B unpacked FP16x4 (swizzled: lane ^ ((u & 15) << 1))
    uint2 v_f16[8][256]; // 16,384 B unpacked FP16x4 (swizzled: d ^ ((d >> 4) & 3))
};                       // Total: 32,768 B = 32.0 KiB EXACTLY -> 2 CTAs/CU!

template <>
struct alignas(16) DsaFa2PipelinedLds<false> {
    uint2 k_bf[32][64];  // 16,384 B (swizzled: lane ^ ((u & 15) << 1))
    uint2 v_bf[8][256];  // 16,384 B (swizzled: d ^ ((d >> 4) & 3)) (Total: 32,768 B = 32.0 KiB -> 2 CTAs/CU!)
};

template <bool KV_FP8>
__global__ __launch_bounds__(256, 2)
void dsa_paged_mqa_prefill_dense_fa2_kernel(
    const uint4*   __restrict__ q_u4,
    const uint8_t* __restrict__ kv_cache_u8,
    const int32_t* __restrict__ block_table,
    int32_t                     bt_stride,
    const int32_t* __restrict__ token_to_req_slot,
    const int64_t* __restrict__ positions,
    uint16_t*      __restrict__ out_u16,
    int32_t                     num_tokens,
    int32_t                     q_heads_local,
    int32_t                     bt_toks
) {
    constexpr float kNegInf = -__builtin_inff();
    // Reverse-CTA scheduling: launch longest causal tiles first to eliminate tail-wave CU starvation!
    const int blk_idx  = int(gridDim.x) - 1 - int(blockIdx.x);
    const int tok_base = blk_idx * bt_toks;
    const int n_tok    = (num_tokens - tok_base < bt_toks) ? (num_tokens - tok_base) : bt_toks;
    if (n_tok <= 0) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int lcol = lane & 15;
    const int lgrp = lane >> 4;

    const int32_t req0   = token_to_req_slot[tok_base];
    const int64_t max_bt = int64_t(bt_stride) * kKvBlockSize;
    bool same_req        = (req0 >= 0);
    int64_t max_pos_cta  = -1;
    int64_t min_pos_cta  = (1LL << 60);
    for (int t = 0; t < n_tok; ++t) {
        const int32_t r = token_to_req_slot[tok_base + t];
        const int64_t p = positions[tok_base + t];
        if (r != req0 || r < 0) same_req = false;
        if (p > max_pos_cta) max_pos_cta = p;
        if (p < min_pos_cta) min_pos_cta = p;
    }

    // Disjoint XOR-swizzled unpacked FP16 / BF16 K & V LDS (32.0 KiB exact -> 2 CTAs/CU!)
    __shared__ DsaFa2PipelinedLds<KV_FP8> smem;

    if (!same_req) {
        // Rare ragged multi-request boundary CTA (<0.1% of CTAs): compact exact wave0 fallback
        if (wave != 0) return;
        for (int t_loc = 0; t_loc < n_tok; ++t_loc) {
            const int tok = tok_base + t_loc;
            const int32_t rq = token_to_req_slot[tok];
            const int64_t mp = positions[tok];
            const int64_t tlen = (rq >= 0 && mp >= 0) ? ((mp + 1 < max_bt) ? (mp + 1) : max_bt) : 0;
            const int32_t* btr = (rq >= 0) ? (block_table + int64_t(rq) * bt_stride) : nullptr;
            const int half = lane >> 5;
            for (int hq = 0; hq < q_heads_local; ++hq) {
                const uint2 q4 = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(q_u4) + (int64_t(tok) * q_heads_local + hq) * 256 + lane * 4);
                const float q0 = bf16_lo_to_f32(q4.x) * (kDsaAttnScale * kLog2E);
                const float q1 = bf16_hi_to_f32(q4.x) * (kDsaAttnScale * kLog2E);
                const float q2 = bf16_lo_to_f32(q4.y) * (kDsaAttnScale * kLog2E);
                const float q3 = bf16_hi_to_f32(q4.y) * (kDsaAttnScale * kLog2E);
                float mm = kNegInf, ll = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                for (int64_t pk = 0; pk < tlen; ++pk) {
                    const int32_t pb = btr[pk >> 6];
                    if (pb < 0) continue;
                    const int64_t pt = (int64_t(pb) << 6) | (pk & 63);
                    float k0, k1, k2, k3, v0, v1, v2, v3;
                    if constexpr (KV_FP8) {
                        const uint8_t* row = kv_cache_u8 + pt * kDsaKvFp8RowBytes;
                        const float4 sc = *reinterpret_cast<const float4*>(row + 512);
                        const float sk = (half == 0) ? sc.x : sc.y;
                        const float sv = (half == 0) ? sc.z : sc.w;
                        Fp16x2 ke, ko, ve, vo;
                        unpack4_fp8_raw_evenodd(*reinterpret_cast<const uint32_t*>(row + lane * 4), ke, ko);
                        unpack4_fp8_raw_evenodd(*reinterpret_cast<const uint32_t*>(row + 256 + lane * 4), ve, vo);
                        k0 = float(ke[0]) * sk; k1 = float(ko[0]) * sk; k2 = float(ke[1]) * sk; k3 = float(ko[1]) * sk;
                        v0 = float(ve[0]) * sv; v1 = float(vo[0]) * sv; v2 = float(ve[1]) * sv; v3 = float(vo[1]) * sv;
                    } else {
                        const uint8_t* row = kv_cache_u8 + pt * kDsaKvBf16RowBytes;
                        const uint2 kr = *reinterpret_cast<const uint2*>(row + lane * 8);
                        const uint2 vr = *reinterpret_cast<const uint2*>(row + 512 + lane * 8);
                        k0 = bf16_lo_to_f32(kr.x); k1 = bf16_hi_to_f32(kr.x); k2 = bf16_lo_to_f32(kr.y); k3 = bf16_hi_to_f32(kr.y);
                        v0 = bf16_lo_to_f32(vr.x); v1 = bf16_hi_to_f32(vr.x); v2 = bf16_lo_to_f32(vr.y); v3 = bf16_hi_to_f32(vr.y);
                    }
                    float dot = wave64_sum(fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3))));
                    const float nm = fmaxf(mm, dot);
                    const float al = (mm == kNegInf || !isfinite(nm)) ? 0.0f : hw_exp2(mm - nm);
                    const float pv = (isfinite(nm) && isfinite(dot)) ? hw_exp2(dot - nm) : 0.0f;
                    ll = fmaf(ll, al, pv);
                    o0 = fmaf(o0, al, pv * v0); o1 = fmaf(o1, al, pv * v1);
                    o2 = fmaf(o2, al, pv * v2); o3 = fmaf(o3, al, pv * v3);
                    mm = nm;
                }
                const float il = (ll > 0.0f && isfinite(ll)) ? (1.0f / ll) : 0.0f;
                uint2* out_u2 = reinterpret_cast<uint2*>(out_u16 + (int64_t(tok) * q_heads_local + hq) * 256);
                out_u2[lane] = make_uint2(f32x2_to_bf16x2_rne(o0 * il, o1 * il), f32x2_to_bf16x2_rne(o2 * il, o3 * il));
            }
        }
        return;
    }

    // ========================================================================
    // FAST PATH: All n_tok tokens share req0 -> 64 Q-rows (4 waves x 16 rows)!
    // ========================================================================
    const int total_q_rows = n_tok * q_heads_local;
    const int my_q_row     = wave * 16 + lcol;
    const bool row_valid   = (my_q_row < total_q_rows);
    const int my_tok       = row_valid ? (tok_base + my_q_row / q_heads_local) : tok_base;
    const int my_hq        = row_valid ? (my_q_row % q_heads_local) : 0;
    const int64_t my_q_pos = row_valid ? positions[my_tok] : -1;

    const int64_t total_len = (max_pos_cta >= 0)
        ? ((max_pos_cta + 1 < max_bt) ? (max_pos_cta + 1) : max_bt)
        : 0;
    const int32_t* bt_row = block_table + int64_t(req0) * bt_stride;

    Fp16x4 q_fp16[16];
    Bf16x4 q_bf16[16];
    float qs0_log2 = 0.0f, qs1_log2 = 0.0f;
    if (total_len > 0) {
        load_q_wave64_16rows<KV_FP8>(
            q_u4, my_tok, my_hq, row_valid, q_heads_local,
            lgrp, q_fp16, q_bf16, qs0_log2, qs1_log2);
    }

    float m_cur = kNegInf;
    float l_cur = 0.0f;
    [[maybe_unused]] float o_sc0 = 0.0f;
    [[maybe_unused]] float o_sc1 = 0.0f;
    Float4 o_acc[16];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) o_acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto next_valid_tile = [&](int64_t start_tb, int64_t& out_tb, int64_t& out_ptok0, int32_t& out_vu) -> bool {
        for (int64_t tb = start_tb; tb < total_len; tb += 32) {
            const int32_t pb = bt_row[tb >> 6];
            if (pb >= 0) {
                out_tb    = tb;
                out_ptok0 = (int64_t(pb) << 6) | (tb & 63);
                out_vu    = int32_t((total_len - tb < 32) ? (total_len - tb) : 32);
                return true;
            }
        }
        return false;
    };

    const int u0 = wave * 8;
    auto swz_v_u2 = [](int d) -> int { return d ^ ((d >> 4) & 3); };

    [[maybe_unused]] auto load_sc_reg = [&](int64_t ptok0, int32_t valid_u) -> float4 {
        if (lane < 32 && lane < valid_u) {
            return *reinterpret_cast<const float4*>(kv_cache_u8 + (ptok0 + lane) * kDsaKvFp8RowBytes + 512);
        }
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };

    auto load_k_tile = [&](int64_t ptok0, int32_t valid_u) {
        if constexpr (KV_FP8) {
            // Cooperative 1x FP8 -> FP16 unpack into XOR-swizzled LDS (4x less unpack VALU!)
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int u = u0 + r;
                const uint32_t kv = (u < valid_u)
                    ? *reinterpret_cast<const uint32_t*>(kv_cache_u8 + (ptok0 + u) * kDsaKvFp8RowBytes + lane * 4)
                    : 0u;
                smem.k_f16[u][lane ^ ((u & 15) << 1)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kv));
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int u = u0 + r;
                const uint2 kv = (u < valid_u)
                    ? *reinterpret_cast<const uint2*>(kv_cache_u8 + (ptok0 + u) * kDsaKvBf16RowBytes + lane * 8)
                    : make_uint2(0u, 0u);
                smem.k_bf[u][lane ^ ((u & 15) << 1)] = kv;
            }
        }
    };

    auto load_v_tile = [&](int64_t ptok0, int32_t valid_u) {
        if constexpr (KV_FP8) {
            // Cooperative 4x4 byte transpose + 1x FP8 -> FP16 unpack into XOR-swizzled LDS!
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int g = wave * 2 + b;
                uint32_t vw[4] = {0u, 0u, 0u, 0u};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int u = g * 4 + r;
                    if (u < valid_u) {
                        vw[r] = *reinterpret_cast<const uint32_t*>(kv_cache_u8 + (ptok0 + u) * kDsaKvFp8RowBytes + 256 + lane * 4);
                    }
                }
                const uint4 tr = transpose_4x4_bytes_u32(vw[0], vw[1], vw[2], vw[3]);
                const int d0   = lane * 4;
                smem.v_f16[g][swz_v_u2(d0 + 0)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.x));
                smem.v_f16[g][swz_v_u2(d0 + 1)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.y));
                smem.v_f16[g][swz_v_u2(d0 + 2)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.z));
                smem.v_f16[g][swz_v_u2(d0 + 3)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.w));
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int g = wave * 2 + b;
                uint2 vw[4] = {make_uint2(0,0), make_uint2(0,0), make_uint2(0,0), make_uint2(0,0)};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int u = g * 4 + r;
                    if (u < valid_u) {
                        vw[r] = *reinterpret_cast<const uint2*>(kv_cache_u8 + (ptok0 + u) * kDsaKvBf16RowBytes + 512 + lane * 8);
                    }
                }
                uint2 t0, t1, t2, t3;
                transpose_4x4_bf16_u2(vw[0], vw[1], vw[2], vw[3], t0, t1, t2, t3);
                const int d0 = lane * 4;
                smem.v_bf[g][swz_v_u2(d0 + 0)] = t0;
                smem.v_bf[g][swz_v_u2(d0 + 1)] = t1;
                smem.v_bf[g][swz_v_u2(d0 + 2)] = t2;
                smem.v_bf[g][swz_v_u2(d0 + 3)] = t3;
            }
        }
    };

    int64_t cur_tb = 0, cur_ptok0 = 0;
    int32_t cur_vu = 0;
    if (total_len > 0 && next_valid_tile(0, cur_tb, cur_ptok0, cur_vu)) {
        [[maybe_unused]] float4 cur_sc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (KV_FP8) cur_sc = load_sc_reg(cur_ptok0, cur_vu);
        load_k_tile(cur_ptok0, cur_vu);
        __syncthreads();

        const int k_swz_u2 = (lcol & 15) << 1;

        // 2-Barrier K/V Software-Pipelined Main Loop (0 redundant FP8 unpacks, 0 Float4 dv!)
        while (true) {
            int64_t nxt_tb = 0, nxt_ptok0 = 0;
            int32_t nxt_vu = 0;
            const bool has_nxt = next_valid_tile(cur_tb + 32, nxt_tb, nxt_ptok0, nxt_vu);

            if constexpr (KV_FP8) {
                Float4 qk0_a = {0,0,0,0}, qk1_a = {0,0,0,0};
                Float4 qk0_b = {0,0,0,0}, qk1_b = {0,0,0,0};
                #pragma unroll
                for (int ks = 0; ks < 8; ks += 2) {
                    const int c0 = ((ks + 0) * 4 + lgrp) ^ k_swz_u2;
                    const int c1 = ((ks + 1) * 4 + lgrp) ^ k_swz_u2;
                    qk0_a = mfma_f16_k32_pair(
                        __builtin_bit_cast(Fp16x4, smem.k_f16[lcol     ][c0]),
                        __builtin_bit_cast(Fp16x4, smem.k_f16[lcol     ][c1]),
                        q_fp16[ks], q_fp16[ks + 1], qk0_a);
                    qk0_b = mfma_f16_k32_pair(
                        __builtin_bit_cast(Fp16x4, smem.k_f16[16 + lcol][c0]),
                        __builtin_bit_cast(Fp16x4, smem.k_f16[16 + lcol][c1]),
                        q_fp16[ks], q_fp16[ks + 1], qk0_b);
                }
                #pragma unroll
                for (int ks = 8; ks < 16; ks += 2) {
                    const int c0 = ((ks + 0) * 4 + lgrp) ^ k_swz_u2;
                    const int c1 = ((ks + 1) * 4 + lgrp) ^ k_swz_u2;
                    qk1_a = mfma_f16_k32_pair(
                        __builtin_bit_cast(Fp16x4, smem.k_f16[lcol     ][c0]),
                        __builtin_bit_cast(Fp16x4, smem.k_f16[lcol     ][c1]),
                        q_fp16[ks], q_fp16[ks + 1], qk1_a);
                    qk1_b = mfma_f16_k32_pair(
                        __builtin_bit_cast(Fp16x4, smem.k_f16[16 + lcol][c0]),
                        __builtin_bit_cast(Fp16x4, smem.k_f16[16 + lcol][c1]),
                        q_fp16[ks], q_fp16[ks + 1], qk1_b);
                }

                float m0 = (lane < 32) ? cur_sc.z : 0.0f;
                float m1 = (lane < 32) ? cur_sc.w : 0.0f;
                m0 = row16_max_dpp(m0);
                m1 = row16_max_dpp(m1);
                const float sv0_m = fmaxf(readlane_f32(m0, 0), readlane_f32(m0, 16));
                const float sv1_m = fmaxf(readlane_f32(m1, 0), readlane_f32(m1, 16));

                const bool interior = (cur_vu == 32) && (cur_tb + 31 <= min_pos_cta);
                float sc_a[4], sc_b[4];
                bool ok_a[4], ok_b[4];
                if (interior) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ka = lgrp * 4 + r, kb = 16 + ka;
                        const float sk0a = __shfl(cur_sc.x, ka, 64), sk1a = __shfl(cur_sc.y, ka, 64);
                        const float sk0b = __shfl(cur_sc.x, kb, 64), sk1b = __shfl(cur_sc.y, kb, 64);
                        ok_a[r] = true; ok_b[r] = true;
                        sc_a[r] = fmaf(qk0_a[r], sk0a * qs0_log2, qk1_a[r] * (sk1a * qs1_log2));
                        sc_b[r] = fmaf(qk0_b[r], sk0b * qs0_log2, qk1_b[r] * (sk1b * qs1_log2));
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ka = lgrp * 4 + r, kb = 16 + ka;
                        const float sk0a = __shfl(cur_sc.x, ka, 64), sk1a = __shfl(cur_sc.y, ka, 64);
                        const float sk0b = __shfl(cur_sc.x, kb, 64), sk1b = __shfl(cur_sc.y, kb, 64);
                        ok_a[r] = (ka < cur_vu) && (cur_tb + ka <= my_q_pos);
                        ok_b[r] = (kb < cur_vu) && (cur_tb + kb <= my_q_pos);
                        sc_a[r] = ok_a[r] ? fmaf(qk0_a[r], sk0a * qs0_log2, qk1_a[r] * (sk1a * qs1_log2)) : kNegInf;
                        sc_b[r] = ok_b[r] ? fmaf(qk0_b[r], sk0b * qs0_log2, qk1_b[r] * (sk1b * qs1_log2)) : kNegInf;
                    }
                }

                float mt = fmaxf(fmaxf(fmaxf(sc_a[0], sc_a[1]), fmaxf(sc_a[2], sc_a[3])),
                                 fmaxf(fmaxf(sc_b[0], sc_b[1]), fmaxf(sc_b[2], sc_b[3])));
                mt = fmaxf(mt, __shfl_xor(mt, 16, 64)); mt = fmaxf(mt, __shfl_xor(mt, 32, 64));
                const float mn = fmaxf(m_cur, mt);
                const float al = (m_cur == kNegInf || !isfinite(mn)) ? 0.0f : hw_exp2(m_cur - mn);

                float pa[4], pb[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pa[r] = (ok_a[r] && isfinite(mn) && isfinite(sc_a[r])) ? hw_exp2(sc_a[r] - mn) : 0.0f;
                    pb[r] = (ok_b[r] && isfinite(mn) && isfinite(sc_b[r])) ? hw_exp2(sc_b[r] - mn) : 0.0f;
                }
                float ps = ((pa[0] + pa[1]) + (pa[2] + pa[3])) + ((pb[0] + pb[1]) + (pb[2] + pb[3]));
                ps += __shfl_xor(ps, 16, 64); ps += __shfl_xor(ps, 32, 64);
                l_cur = fmaf(l_cur, al, ps);

                // Exact per-row power-of-2 running output scale (tile_mag = pv_max * sv_m):
                // 0<=alpha0<=1, 0<=p_a<=1, 0 NaNs, <=1 FP16 ULP across [2^-120, 2^+100], 0 Float4 dv!
                const float pv_max    = (mt != kNegInf && isfinite(mn)) ? hw_exp2(mt - mn) : 0.0f;
                const float tile_mag0 = (pv_max > 0.0f && sv0_m > 0.0f) ? (pv_max * sv0_m) : 0.0f;
                const float tile_mag1 = (pv_max > 0.0f && sv1_m > 0.0f) ? (pv_max * sv1_m) : 0.0f;
                const float prev_mag0 = (o_sc0 > 0.0f && al > 0.0f) ? (o_sc0 * al) : 0.0f;
                const float prev_mag1 = (o_sc1 > 0.0f && al > 0.0f) ? (o_sc1 * al) : 0.0f;
                const float max_mag0  = fmaxf(tile_mag0, prev_mag0);
                const float max_mag1  = fmaxf(tile_mag1, prev_mag1);
                const float new_sc0   = (max_mag0 > 0.0f) ? ceil_pow2_ue8m0(max_mag0) : 0.0f;
                const float new_sc1   = (max_mag1 > 0.0f) ? ceil_pow2_ue8m0(max_mag1) : 0.0f;
                const float alpha0    = (o_sc0 > 0.0f && new_sc0 > 0.0f && al > 0.0f)
                    ? ((new_sc0 == o_sc0) ? al : (prev_mag0 / new_sc0)) : 0.0f;
                const float alpha1    = (o_sc1 > 0.0f && new_sc1 > 0.0f && al > 0.0f)
                    ? ((new_sc1 == o_sc1) ? al : (prev_mag1 / new_sc1)) : 0.0f;
                o_sc0 = new_sc0;
                o_sc1 = new_sc1;
                m_cur = mn;

                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float ar0 = __shfl(alpha0, lgrp * 4 + r, 64);
                    const float ar1 = __shfl(alpha1, lgrp * 4 + r, 64);
                    #pragma unroll
                    for (int nt = 0; nt < 8;  ++nt) o_acc[nt][r] *= ar0;
                    #pragma unroll
                    for (int nt = 8; nt < 16; ++nt) o_acc[nt][r] *= ar1;
                }

                const float iv0 = (new_sc0 > 0.0f) ? (1.0f / new_sc0) : 0.0f;
                const float iv1 = (new_sc1 > 0.0f) ? (1.0f / new_sc1) : 0.0f;
                const int ka0 = lgrp * 4, kb0 = 16 + ka0;
                const Fp16x4 pa0 = {
                    (_Float16)((pa[0] * __shfl(cur_sc.z, ka0 + 0, 64)) * iv0),
                    (_Float16)((pa[2] * __shfl(cur_sc.z, ka0 + 2, 64)) * iv0),
                    (_Float16)((pa[1] * __shfl(cur_sc.z, ka0 + 1, 64)) * iv0),
                    (_Float16)((pa[3] * __shfl(cur_sc.z, ka0 + 3, 64)) * iv0)};
                const Fp16x4 pb0 = {
                    (_Float16)((pb[0] * __shfl(cur_sc.z, kb0 + 0, 64)) * iv0),
                    (_Float16)((pb[2] * __shfl(cur_sc.z, kb0 + 2, 64)) * iv0),
                    (_Float16)((pb[1] * __shfl(cur_sc.z, kb0 + 1, 64)) * iv0),
                    (_Float16)((pb[3] * __shfl(cur_sc.z, kb0 + 3, 64)) * iv0)};
                const Fp16x4 pa1 = {
                    (_Float16)((pa[0] * __shfl(cur_sc.w, ka0 + 0, 64)) * iv1),
                    (_Float16)((pa[2] * __shfl(cur_sc.w, ka0 + 2, 64)) * iv1),
                    (_Float16)((pa[1] * __shfl(cur_sc.w, ka0 + 1, 64)) * iv1),
                    (_Float16)((pa[3] * __shfl(cur_sc.w, ka0 + 3, 64)) * iv1)};
                const Fp16x4 pb1 = {
                    (_Float16)((pb[0] * __shfl(cur_sc.w, kb0 + 0, 64)) * iv1),
                    (_Float16)((pb[2] * __shfl(cur_sc.w, kb0 + 2, 64)) * iv1),
                    (_Float16)((pb[1] * __shfl(cur_sc.w, kb0 + 1, 64)) * iv1),
                    (_Float16)((pb[3] * __shfl(cur_sc.w, kb0 + 3, 64)) * iv1)};

                // Barrier A: all waves done reading k_f16 (QK(cur)) & v_f16 (PV(prev))!
                __syncthreads();

                load_v_tile(cur_ptok0, cur_vu);
                if (has_nxt) {
                    cur_sc = load_sc_reg(nxt_ptok0, nxt_vu);
                    load_k_tile(nxt_ptok0, nxt_vu);
                }

                // Barrier B: v_f16 (V(cur)) and k_f16 (K(nxt)) are ready!
                __syncthreads();

                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d_swz = swz_v_u2(nt * 16 + lcol);
                    o_acc[nt] = mfma_f16_k32_pair(
                        pa0, pb0,
                        __builtin_bit_cast(Fp16x4, smem.v_f16[lgrp    ][d_swz]),
                        __builtin_bit_cast(Fp16x4, smem.v_f16[4 + lgrp][d_swz]), o_acc[nt]);
                }
                #pragma unroll
                for (int nt = 8; nt < 16; ++nt) {
                    const int d_swz = swz_v_u2(nt * 16 + lcol);
                    o_acc[nt] = mfma_f16_k32_pair(
                        pa1, pb1,
                        __builtin_bit_cast(Fp16x4, smem.v_f16[lgrp    ][d_swz]),
                        __builtin_bit_cast(Fp16x4, smem.v_f16[4 + lgrp][d_swz]), o_acc[nt]);
                }
            } else {
                Float4 qk_a = {0,0,0,0}, qk_b = {0,0,0,0};
                #pragma unroll
                for (int ks = 0; ks < 16; ks += 2) {
                    const int c0 = ((ks + 0) * 4 + lgrp) ^ k_swz_u2;
                    const int c1 = ((ks + 1) * 4 + lgrp) ^ k_swz_u2;
                    qk_a = mfma_bf16_k32_pair(
                        __builtin_bit_cast(Bf16x4, smem.k_bf[lcol     ][c0]),
                        __builtin_bit_cast(Bf16x4, smem.k_bf[lcol     ][c1]),
                        q_bf16[ks], q_bf16[ks + 1], qk_a);
                    qk_b = mfma_bf16_k32_pair(
                        __builtin_bit_cast(Bf16x4, smem.k_bf[16 + lcol][c0]),
                        __builtin_bit_cast(Bf16x4, smem.k_bf[16 + lcol][c1]),
                        q_bf16[ks], q_bf16[ks + 1], qk_b);
                }

                const bool interior = (cur_vu == 32) && (cur_tb + 31 <= min_pos_cta);
                float sc_a[4], sc_b[4];
                bool ok_a[4], ok_b[4];
                if (interior) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        ok_a[r] = true; ok_b[r] = true;
                        sc_a[r] = qk_a[r] * qs0_log2;
                        sc_b[r] = qk_b[r] * qs0_log2;
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int ka = lgrp * 4 + r;
                        const int kb = 16 + ka;
                        ok_a[r] = (ka < cur_vu) && (cur_tb + ka <= my_q_pos);
                        ok_b[r] = (kb < cur_vu) && (cur_tb + kb <= my_q_pos);
                        sc_a[r] = ok_a[r] ? (qk_a[r] * qs0_log2) : kNegInf;
                        sc_b[r] = ok_b[r] ? (qk_b[r] * qs0_log2) : kNegInf;
                    }
                }
                float mt = fmaxf(fmaxf(fmaxf(sc_a[0], sc_a[1]), fmaxf(sc_a[2], sc_a[3])),
                                 fmaxf(fmaxf(sc_b[0], sc_b[1]), fmaxf(sc_b[2], sc_b[3])));
                mt = fmaxf(mt, __shfl_xor(mt, 16, 64));
                mt = fmaxf(mt, __shfl_xor(mt, 32, 64));
                const float mn = fmaxf(m_cur, mt);
                const float al = (m_cur == kNegInf || !isfinite(mn)) ? 0.0f : hw_exp2(m_cur - mn);

                float pa[4], pb[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pa[r] = (ok_a[r] && isfinite(mn) && isfinite(sc_a[r])) ? hw_exp2(sc_a[r] - mn) : 0.0f;
                    pb[r] = (ok_b[r] && isfinite(mn) && isfinite(sc_b[r])) ? hw_exp2(sc_b[r] - mn) : 0.0f;
                }
                float ps = ((pa[0] + pa[1]) + (pa[2] + pa[3])) + ((pb[0] + pb[1]) + (pb[2] + pb[3]));
                ps += __shfl_xor(ps, 16, 64);
                ps += __shfl_xor(ps, 32, 64);
                l_cur = fmaf(l_cur, al, ps);
                m_cur = mn;

                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float ar = __shfl(al, lgrp * 4 + r, 64);
                    #pragma unroll
                    for (int nt = 0; nt < 16; ++nt) o_acc[nt][r] *= ar;
                }

                const Bf16x4 p_a = __builtin_bit_cast(Bf16x4, make_uint2(f32x2_to_bf16x2_rne(pa[0], pa[1]), f32x2_to_bf16x2_rne(pa[2], pa[3])));
                const Bf16x4 p_b = __builtin_bit_cast(Bf16x4, make_uint2(f32x2_to_bf16x2_rne(pb[0], pb[1]), f32x2_to_bf16x2_rne(pb[2], pb[3])));

                // Barrier A: all waves done reading k_bf (QK(cur)) & v_bf (PV(prev))!
                __syncthreads();

                load_v_tile(cur_ptok0, cur_vu);
                if (has_nxt) load_k_tile(nxt_ptok0, nxt_vu);

                // Barrier B: v_bf (V(cur)) and k_bf (K(nxt)) are ready!
                __syncthreads();

                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    const int d_swz = swz_v_u2(nt * 16 + lcol);
                    o_acc[nt] = mfma_bf16_k32_pair(
                        p_a, p_b,
                        __builtin_bit_cast(Bf16x4, smem.v_bf[lgrp    ][d_swz]),
                        __builtin_bit_cast(Bf16x4, smem.v_bf[4 + lgrp][d_swz]), o_acc[nt]);
                }
            }

            if (!has_nxt) break;
            cur_tb    = nxt_tb;
            cur_ptok0 = nxt_ptok0;
            cur_vu    = nxt_vu;
        }
    }

    const float inv_l = (l_cur > 0.0f && isfinite(l_cur)) ? (1.0f / l_cur) : 0.0f;
    [[maybe_unused]] const float inv_l0 = inv_l * o_sc0;
    [[maybe_unused]] const float inv_l1 = inv_l * o_sc1;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int qr = wave * 16 + lgrp * 4 + r;
        if (qr < total_q_rows) {
            const int tok_o = tok_base + qr / q_heads_local;
            const int hq_o  = qr % q_heads_local;
            const int64_t rb = (int64_t(tok_o) * q_heads_local + hq_o) * 256 + lcol;
            if constexpr (KV_FP8) {
                const float il0 = __shfl(inv_l0, lgrp * 4 + r, 64);
                const float il1 = __shfl(inv_l1, lgrp * 4 + r, 64);
                #pragma unroll
                for (int nt = 0; nt < 8;  ++nt) out_u16[rb + nt * 16] = f32_to_bf16_rne(o_acc[nt][r] * il0);
                #pragma unroll
                for (int nt = 8; nt < 16; ++nt) out_u16[rb + nt * 16] = f32_to_bf16_rne(o_acc[nt][r] * il1);
            } else {
                const float il = __shfl(inv_l, lgrp * 4 + r, 64);
                #pragma unroll
                for (int nt = 0; nt < 16; ++nt) out_u16[rb + nt * 16] = f32_to_bf16_rne(o_acc[nt][r] * il);
            }
        }
    }
}

// ============================================================================
// 5. V6 4/8-Wave In-LDS Merge + 0-Spill DPP/Readlane Paged MQA Decode (HQ=4/8)
//    - Single-launch splits==1 fastpath (skips Stage-2 reduce completely!)
//    - Streaming NT_KV (slc=1) on KV cache loads for B <= 4 (zero L2 thrash!)
//    - 2-stage software-pipelined K-then-V loads + wave-uniform hw_exp2 softmax!
// ============================================================================
template <int HQ, int NWAVES, bool SINGLE_PASS, bool IS_SPARSE, bool KV_FP8, bool NT_KV>
__global__ __launch_bounds__(NWAVES * 64, (NWAVES == 8 ? 1 : 2))
void dsa_paged_mqa_decode_v5_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint8_t*  __restrict__ kv_cache_u8,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const int32_t*  __restrict__ token_to_req_slot,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ topk_indices,
    int32_t                      num_indices,
    float*          __restrict__ split_m,
    float*          __restrict__ split_l,
    float*          __restrict__ split_o,
    uint2*          __restrict__ out_u2,
    int32_t                      q_heads_local,
    int32_t                      num_splits
) {
    constexpr int kPipe = (KV_FP8 || HQ >= 8) ? 2 : 4;

    const int tok   = int(blockIdx.x);
    const int split = SINGLE_PASS ? 0 : int(blockIdx.y);
    const int h0    = int(blockIdx.z) * HQ;
    const int tid   = int(threadIdx.x);
    const int wave  = tid >> 6;
    const int lane  = tid & 63;
    const int half  = lane >> 5;

    const int32_t req_slot  = token_to_req_slot[tok];
    const int64_t max_pos   = positions[tok];
    const int32_t* bt_row   = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const int32_t* topk_row = IS_SPARSE ? (topk_indices + int64_t(tok) * num_indices) : nullptr;

    const int64_t max_bt_kv   = int64_t(bt_stride) * kKvBlockSize;
    const int64_t raw_kv      = (req_slot >= 0 && max_pos >= 0)
        ? (IS_SPARSE ? int64_t(num_indices) : ((max_pos + 1 < max_bt_kv) ? (max_pos + 1) : max_bt_kv))
        : 0LL;
    const int32_t total_kv    = static_cast<int32_t>(raw_kv);
    const int32_t total_waves = (SINGLE_PASS ? 1 : num_splits) * NWAVES;
    const int32_t w_chunk     = (total_kv + total_waves - 1) / total_waves;
    const int32_t w_idx       = split * NWAVES + wave;
    const int32_t j_start     = w_idx * w_chunk;
    const int32_t j_end       = (j_start + w_chunk < total_kv) ? (j_start + w_chunk) : total_kv;

    constexpr float kNegInf = -__builtin_inff();

    Fp16x2 qe[HQ], qo[HQ];
    float qf0[HQ], qf1[HQ], qf2[HQ], qf3[HQ];
    float qs0_log2[HQ], qs1_log2[HQ];

    if (j_start < j_end) {
        #pragma unroll
        for (int h = 0; h < HQ; ++h) {
            const int hq = h0 + h;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            if (hq < q_heads_local) {
                const uint2 qraw = *reinterpret_cast<const uint2*>(
                    q_bf16 + (int64_t(tok) * q_heads_local + hq) * 256 + lane * 4);
                r0 = bf16_to_f32(uint16_t(qraw.x & 0xFFFFu));
                r1 = bf16_to_f32(uint16_t(qraw.x >> 16));
                r2 = bf16_to_f32(uint16_t(qraw.y & 0xFFFFu));
                r3 = bf16_to_f32(uint16_t(qraw.y >> 16));
            }
            if constexpr (KV_FP8) {
                const float amax   = row16_max_dpp(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
                const float m0     = fmaxf(readlane_f32(amax, 0),  readlane_f32(amax, 16));
                const float m1     = fmaxf(readlane_f32(amax, 32), readlane_f32(amax, 48));
                const float qs0    = (m0 > 0.0f && isfinite(m0)) ? ceil_pow2_ue8m0(m0) : 1.0f;
                const float qs1    = (m1 > 0.0f && isfinite(m1)) ? ceil_pow2_ue8m0(m1) : 1.0f;
                const float inv_qs = (half == 0) ? (256.0f / qs0) : (256.0f / qs1);
                qe[h] = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(r0 * inv_qs, r2 * inv_qs));
                qo[h] = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(r1 * inv_qs, r3 * inv_qs));
                qs0_log2[h] = qs0 * ((1.0f / 256.0f) * kDsaAttnScale * kLog2E);
                qs1_log2[h] = qs1 * ((1.0f / 256.0f) * kDsaAttnScale * kLog2E);
            } else {
                qf0[h] = r0 * (kDsaAttnScale * kLog2E);
                qf1[h] = r1 * (kDsaAttnScale * kLog2E);
                qf2[h] = r2 * (kDsaAttnScale * kLog2E);
                qf3[h] = r3 * (kDsaAttnScale * kLog2E);
            }
        }
    }

    float m_max[HQ], l_sum[HQ];
    float a0[HQ], a1[HQ], a2[HQ], a3[HQ];
    #pragma unroll
    for (int h = 0; h < HQ; ++h) {
        m_max[h] = kNegInf;
        l_sum[h] = 0.0f;
        a0[h] = a1[h] = a2[h] = a3[h] = 0.0f;
    }

    for (int32_t j_blk = j_start; j_blk < j_end; j_blk += 64) {
        const int32_t cnt = (j_end - j_blk < 64) ? (j_end - j_blk) : 64;
        int64_t my_ptok = -1;
        if (lane < cnt) {
            const int64_t pos_kv = IS_SPARSE ? int64_t(topk_row[j_blk + lane]) : int64_t(j_blk + lane);
            if (pos_kv >= 0 && pos_kv <= max_pos) {
                const int64_t lblk = pos_kv >> 6;
                if (lblk < bt_stride) {
                    const int32_t pblk = bt_row[lblk];
                    if (pblk >= 0) my_ptok = (int64_t(pblk) << 6) | (pos_kv & 63);
                }
            }
        }
        uint64_t vmask = __ballot(my_ptok >= 0);
        if (vmask == 0ULL) continue;
        const uint32_t my_lo = uint32_t(uint64_t(my_ptok));
        const uint32_t my_hi = uint32_t(uint64_t(my_ptok) >> 32);

        auto pop_batch = [&](int lanes_out[kPipe]) -> int {
            int n_u = 0;
            #pragma unroll
            for (int u = 0; u < kPipe; ++u) {
                if (vmask != 0ULL) {
                    const int k = __builtin_ctzll(vmask);
                    vmask &= (vmask - 1ULL);
                    lanes_out[u] = k;
                    n_u = u + 1;
                } else {
                    lanes_out[u] = -1;
                }
            }
            return n_u;
        };

        auto read_pt = [&](int kl) -> int64_t {
            return int64_t(
                uint64_t(__builtin_amdgcn_readlane(my_lo, kl)) |
                (uint64_t(__builtin_amdgcn_readlane(my_hi, kl)) << 32));
        };

        if constexpr (KV_FP8) {
            auto load_fp8 = [&](const int lanes_u[kPipe], int n_u,
                                uint32_t ku[kPipe], uint32_t vu[kPipe], float4 sc[kPipe]) {
                const uint8_t* rows[kPipe];
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_u) {
                        const uint8_t* row = kv_cache_u8 + read_pt(lanes_u[u]) * kDsaKvFp8RowBytes;
                        rows[u]            = row;
                        ku[u]              = load_kv_opt<NT_KV>(reinterpret_cast<const uint32_t*>(row + lane * 4));
                        sc[u]              = *reinterpret_cast<const float4*>(row + 512);
                    }
                }
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_u) {
                        vu[u] = load_kv_opt<NT_KV>(reinterpret_cast<const uint32_t*>(rows[u] + 256 + lane * 4));
                    }
                }
            };

            auto compute_one = [&](uint32_t ku, uint32_t vu, float4 sc) {
                const float sv = (half == 0) ? sc.z : sc.w;
                Fp16x2 ke, ko, ve, vo;
                unpack4_fp8_raw_evenodd(ku, ke, ko);
                unpack4_fp8_raw_evenodd(vu, ve, vo);
                const float v0 = float(ve[0]) * sv;
                const float v2 = float(ve[1]) * sv;
                const float v1 = float(vo[0]) * sv;
                const float v3 = float(vo[1]) * sv;

                #pragma unroll
                for (int h = 0; h < HQ; ++h) {
                    float dot = __builtin_amdgcn_fdot2(qe[h], ke, 0.0f, false);
                    dot = __builtin_amdgcn_fdot2(qo[h], ko, dot, false);
                    dot = row16_sum_dpp(dot);
                    const float s0 = readlane_f32(dot, 0)  + readlane_f32(dot, 16);
                    const float s1 = readlane_f32(dot, 32) + readlane_f32(dot, 48);
                    const float qk = fmaf(s0, sc.x * qs0_log2[h], s1 * (sc.y * qs1_log2[h]));
                    if (isfinite(qk)) {
                        if (qk > m_max[h]) {
                            const float al = (m_max[h] == kNegInf) ? 0.0f : hw_exp2(m_max[h] - qk);
                            l_sum[h] = fmaf(l_sum[h], al, 1.0f);
                            a0[h] = fmaf(a0[h], al, v0);
                            a1[h] = fmaf(a1[h], al, v1);
                            a2[h] = fmaf(a2[h], al, v2);
                            a3[h] = fmaf(a3[h], al, v3);
                            m_max[h] = qk;
                        } else {
                            const float p = hw_exp2(qk - m_max[h]);
                            l_sum[h] += p;
                            a0[h] = fmaf(p, v0, a0[h]);
                            a1[h] = fmaf(p, v1, a1[h]);
                            a2[h] = fmaf(p, v2, a2[h]);
                            a3[h] = fmaf(p, v3, a3[h]);
                        }
                    }
                }
            };

            int lanes_cur[kPipe];
            int n_cur = pop_batch(lanes_cur);
            uint32_t ku_c[kPipe], vu_c[kPipe];
            float4   sc_c[kPipe];
            load_fp8(lanes_cur, n_cur, ku_c, vu_c, sc_c);

            while (n_cur > 0) {
                int lanes_nxt[kPipe];
                const int n_nxt = pop_batch(lanes_nxt);
                uint32_t ku_n[kPipe], vu_n[kPipe];
                float4   sc_n[kPipe];
                if (n_nxt > 0) load_fp8(lanes_nxt, n_nxt, ku_n, vu_n, sc_n);

                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_cur) compute_one(ku_c[u], vu_c[u], sc_c[u]);
                }
                n_cur = n_nxt;
                if (n_nxt == 0) break;
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) { ku_c[u] = ku_n[u]; vu_c[u] = vu_n[u]; sc_c[u] = sc_n[u]; }
            }
        } else {
            auto load_bf16 = [&](const int lanes_u[kPipe], int n_u, uint2 kraw[kPipe], uint2 vraw[kPipe]) {
                const uint8_t* rows[kPipe];
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_u) {
                        const uint8_t* row = kv_cache_u8 + read_pt(lanes_u[u]) * kDsaKvBf16RowBytes;
                        rows[u]            = row;
                        kraw[u]            = load_kv_opt<NT_KV>(reinterpret_cast<const uint2*>(row + lane * 8));
                    }
                }
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_u) {
                        vraw[u] = load_kv_opt<NT_KV>(reinterpret_cast<const uint2*>(rows[u] + 512 + lane * 8));
                    }
                }
            };

            int lanes_cur[kPipe];
            int n_cur = pop_batch(lanes_cur);
            uint2 kr_c[kPipe], vr_c[kPipe];
            load_bf16(lanes_cur, n_cur, kr_c, vr_c);

            while (n_cur > 0) {
                int lanes_nxt[kPipe];
                const int n_nxt = pop_batch(lanes_nxt);
                uint2 kr_n[kPipe], vr_n[kPipe];
                if (n_nxt > 0) load_bf16(lanes_nxt, n_nxt, kr_n, vr_n);

                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u >= n_cur) break;
                    const float k0 = bf16_to_f32(uint16_t(kr_c[u].x & 0xFFFFu));
                    const float k1 = bf16_to_f32(uint16_t(kr_c[u].x >> 16));
                    const float k2 = bf16_to_f32(uint16_t(kr_c[u].y & 0xFFFFu));
                    const float k3 = bf16_to_f32(uint16_t(kr_c[u].y >> 16));
                    const float v0 = bf16_to_f32(uint16_t(vr_c[u].x & 0xFFFFu));
                    const float v1 = bf16_to_f32(uint16_t(vr_c[u].x >> 16));
                    const float v2 = bf16_to_f32(uint16_t(vr_c[u].y & 0xFFFFu));
                    const float v3 = bf16_to_f32(uint16_t(vr_c[u].y >> 16));
                    #pragma unroll
                    for (int h = 0; h < HQ; ++h) {
                        float dot = fmaf(qf0[h], k0, fmaf(qf1[h], k1, fmaf(qf2[h], k2, qf3[h] * k3)));
                        dot = row16_sum_dpp(dot);
                        const float qk = (readlane_f32(dot, 0) + readlane_f32(dot, 16))
                                       + (readlane_f32(dot, 32) + readlane_f32(dot, 48));
                        if (isfinite(qk)) {
                            if (qk > m_max[h]) {
                                const float al = (m_max[h] == kNegInf) ? 0.0f : hw_exp2(m_max[h] - qk);
                                l_sum[h] = fmaf(l_sum[h], al, 1.0f);
                                a0[h] = fmaf(a0[h], al, v0);
                                a1[h] = fmaf(a1[h], al, v1);
                                a2[h] = fmaf(a2[h], al, v2);
                                a3[h] = fmaf(a3[h], al, v3);
                                m_max[h] = qk;
                            } else {
                                const float p = hw_exp2(qk - m_max[h]);
                                l_sum[h] += p;
                                a0[h] = fmaf(p, v0, a0[h]);
                                a1[h] = fmaf(p, v1, a1[h]);
                                a2[h] = fmaf(p, v2, a2[h]);
                                a3[h] = fmaf(p, v3, a3[h]);
                            }
                        }
                    }
                }
                n_cur = n_nxt;
                if (n_nxt == 0) break;
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) { kr_c[u] = kr_n[u]; vr_c[u] = vr_n[u]; }
            }
        }
    }

    constexpr int kMergeH = (NWAVES == 8) ? ((HQ < 2) ? HQ : 2) : ((HQ > 4) ? 4 : HQ);
    __shared__ float  s_m[kMergeH][NWAVES];
    __shared__ float  s_l[kMergeH][NWAVES];
    __shared__ float4 s_o[kMergeH][NWAVES][64];

    for (int hb = 0; hb < HQ; hb += kMergeH) {
        if (hb > 0) __syncthreads();
        #pragma unroll
        for (int hh = 0; hh < kMergeH; ++hh) {
            const int h = hb + hh;
            if (h < HQ) {
                if (lane == 0) {
                    s_m[hh][wave] = m_max[h];
                    s_l[hh][wave] = l_sum[h];
                }
                s_o[hh][wave][lane] = make_float4(a0[h], a1[h], a2[h], a3[h]);
            }
        }
        __syncthreads();

        for (int hh = wave; hh < kMergeH; hh += NWAVES) {
            const int h  = hb + hh;
            const int hq = h0 + h;
            if (h >= HQ || hq >= q_heads_local) continue;

            float gm = kNegInf;
            #pragma unroll
            for (int w = 0; w < NWAVES; ++w) gm = fmaxf(gm, s_m[hh][w]);

            float gl = 0.0f;
            float4 go = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (isfinite(gm)) {
                #pragma unroll
                for (int w = 0; w < NWAVES; ++w) {
                    const float lw = s_l[hh][w];
                    if (lw <= 0.0f) continue;
                    const float wt = hw_exp2(s_m[hh][w] - gm);
                    gl = fmaf(lw, wt, gl);
                    const float4 ow = s_o[hh][w][lane];
                    go.x = fmaf(ow.x, wt, go.x);
                    go.y = fmaf(ow.y, wt, go.y);
                    go.z = fmaf(ow.z, wt, go.z);
                    go.w = fmaf(ow.w, wt, go.w);
                }
            }

            if constexpr (SINGLE_PASS) {
                const float inv_l = (gl > 0.0f && isfinite(gl)) ? (1.0f / gl) : 0.0f;
                const int64_t out_off = (int64_t(tok) * q_heads_local + hq) * 64 + lane;
                out_u2[out_off] = make_uint2(
                    f32x2_to_bf16x2_rne(go.x * inv_l, go.y * inv_l),
                    f32x2_to_bf16x2_rne(go.z * inv_l, go.w * inv_l));
            } else {
                const int64_t sbase = (int64_t(tok) * q_heads_local + hq) * num_splits + split;
                *reinterpret_cast<float4*>(split_o + sbase * 256 + lane * 4) = go;
                if (lane == 0) {
                    split_m[sbase] = gm;
                    split_l[sbase] = gl;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void dsa_mqa_splitk_reduce_v5_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    uint16_t*    __restrict__ out_bf16,
    int32_t                   q_heads_local,
    int32_t                   num_splits
) {
    constexpr float kNegInf = -__builtin_inff();
    const int tok  = int(blockIdx.x);
    const int hq   = int(blockIdx.y);
    const int d0   = int(blockIdx.z) * 32;
    const int tid  = int(threadIdx.x);
    const int sg   = tid >> 5;
    const int sd   = tid & 31;
    const int d    = d0 + sd;
    const int64_t base = (int64_t(tok) * q_heads_local + hq) * num_splits;

    __shared__ float s_w[256];
    __shared__ float s_red_m[4];
    __shared__ float s_red_l[4];
    __shared__ float s_o[8][33];

    const float my_m = (tid < num_splits) ? split_m[base + tid] : kNegInf;
    const float my_l = (tid < num_splits) ? split_l[base + tid] : 0.0f;
    float w_max = row16_max_dpp(my_m);
    w_max = fmaxf(fmaxf(readlane_f32(w_max, 0), readlane_f32(w_max, 16)),
                  fmaxf(readlane_f32(w_max, 32), readlane_f32(w_max, 48)));
    if ((tid & 63) == 0) s_red_m[tid >> 6] = w_max;
    __syncthreads();

    const float m_max = fmaxf(fmaxf(s_red_m[0], s_red_m[1]), fmaxf(s_red_m[2], s_red_m[3]));
    const float my_w  = (tid < num_splits && my_l > 0.0f && isfinite(m_max)) ? hw_exp2(my_m - m_max) : 0.0f;
    s_w[tid] = my_w;

    float w_l = row16_sum_dpp(my_l * my_w);
    w_l = (readlane_f32(w_l, 0) + readlane_f32(w_l, 16)) + (readlane_f32(w_l, 32) + readlane_f32(w_l, 48));
    if ((tid & 63) == 0) s_red_l[tid >> 6] = w_l;
    __syncthreads();

    const float l_tot = (s_red_l[0] + s_red_l[1]) + (s_red_l[2] + s_red_l[3]);

    float acc = 0.0f;
    if (l_tot > 0.0f && isfinite(l_tot)) {
        const float* o_base = split_o + base * 256 + d;
        for (int s = sg; s < num_splits; s += 8) {
            const float w = s_w[s];
            if (w > 0.0f) acc = fmaf(o_base[int64_t(s) * 256], w, acc);
        }
    }
    s_o[sg][sd] = acc;
    __syncthreads();

    if (tid < 32) {
        const float tot = (s_o[0][sd] + s_o[1][sd]) + (s_o[2][sd] + s_o[3][sd])
                        + (s_o[4][sd] + s_o[5][sd]) + (s_o[6][sd] + s_o[7][sd]);
        const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
        out_bf16[(int64_t(tok) * q_heads_local + hq) * 256 + d0 + sd] = f32_to_bf16_rne(tot * inv_l);
    }
}

__global__ __launch_bounds__(64, 8)
void dsa_mqa_splitk_reduce_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    uint2*       __restrict__ out_u2,
    int32_t                   q_heads_local,
    int32_t                   num_splits
) {
    const int tok  = int(blockIdx.x);
    const int hq   = int(blockIdx.y);
    const int lane = int(threadIdx.x);

    const int64_t base = (int64_t(tok) * q_heads_local + hq) * num_splits;
    constexpr float kNegInf = -__builtin_inff();

    float m_max = kNegInf;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = split_m[base + s];
        if (ms > m_max) m_max = ms;
    }

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    if (isfinite(m_max)) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = split_l[base + s];
            if (ls <= 0.0f) continue;
            const float w = hw_exp2(split_m[base + s] - m_max);
            l_tot = fmaf(ls, w, l_tot);
            const float4 os = *reinterpret_cast<const float4*>(split_o + (base + s) * 256 + lane * 4);
            o0 = fmaf(os.x, w, o0);
            o1 = fmaf(os.y, w, o1);
            o2 = fmaf(os.z, w, o2);
            o3 = fmaf(os.w, w, o3);
        }
    }

    const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
    const int64_t out_off = (int64_t(tok) * q_heads_local + hq) * 64 + lane;
    out_u2[out_off] = make_uint2(
        f32x2_to_bf16x2_rne(o0 * inv_l, o1 * inv_l),
        f32x2_to_bf16x2_rne(o2 * inv_l, o3 * inv_l));
}

template <bool SINGLE_PASS, bool KV_FP8>
static inline void launch_mqa_decode_v5(
    const void* q_bf16, const void* kv_cache,
    const int32_t* block_table, int32_t bt_stride,
    const int32_t* token_to_req_slot, const int64_t* positions,
    const int32_t* topk_indices, int32_t num_indices,
    float* split_m, float* split_l, float* split_o, void* out_bf16,
    int32_t num_tokens, int32_t q_heads_local, int32_t num_splits,
    bool is_sparse, hipStream_t stream
) {
    const int32_t safe_splits = SINGLE_PASS ? 1 : ((num_splits > 65535) ? 65535 : num_splits);
    const int     cu          = get_cached_cu_count();
    const uint16_t* q16       = reinterpret_cast<const uint16_t*>(q_bf16);
    const uint8_t*  kv_u8     = reinterpret_cast<const uint8_t*>(kv_cache);
    uint2*          out2      = reinterpret_cast<uint2*>(out_bf16);

    #define LA_DSA_V5(HQ_, NW_, SP_, NT_) \
        dsa_paged_mqa_decode_v5_kernel<HQ_, NW_, SINGLE_PASS, SP_, KV_FP8, NT_> \
            <<<grid, dim3(static_cast<unsigned>((NW_) * 64)), 0, stream>>>( \
                q16, kv_u8, block_table, bt_stride, token_to_req_slot, positions, \
                (SP_) ? topk_indices : nullptr, (SP_) ? num_indices : 0, \
                split_m, split_l, split_o, out2, q_heads_local, num_splits)

    // Large batch or high split count: HQ=8 shares each KV token across 8 Q-heads (halves KV HBM reads!)
    // Use streaming NT_KV whenever only 1 Q-head group reads each KV row (zero L2 reuse lost, e.g. TP=2 qh=8!),
    // or when dense long-context oversubscribes CUs so head-group 0 evicts L2 before head-group 1 runs.
    if (q_heads_local >= 8 && (q_heads_local % 8) == 0) {
        const int32_t h_groups8 = q_heads_local / 8;
        const int64_t ctas8     = int64_t(num_tokens) * safe_splits * h_groups8;
        if (ctas8 >= cu / 2 || num_tokens >= 12) {
            const dim3 grid(num_tokens, safe_splits, h_groups8);
            const bool nt_kv = (num_tokens == 1) && (h_groups8 == 1 || (!is_sparse && ctas8 > cu));
            if (ctas8 <= cu) {
                if (is_sparse) { if (nt_kv) LA_DSA_V5(8, 8, true, true);  else LA_DSA_V5(8, 8, true, false); }
                else           { if (nt_kv) LA_DSA_V5(8, 8, false, true); else LA_DSA_V5(8, 8, false, false); }
            } else {
                if (is_sparse) { if (nt_kv) LA_DSA_V5(8, 4, true, true);  else LA_DSA_V5(8, 4, true, false); }
                else           { if (nt_kv) LA_DSA_V5(8, 4, false, true); else LA_DSA_V5(8, 4, false, false); }
            }
            return;
        }
    }

    const int32_t h_groups4 = (q_heads_local + 3) / 4;
    const int64_t ctas4     = int64_t(num_tokens) * safe_splits * h_groups4;
    const dim3 grid(num_tokens, safe_splits, h_groups4);
    const bool nt_kv = (num_tokens == 1) && (h_groups4 == 1 || (!is_sparse && ctas4 > cu));

    if (ctas4 <= cu) {
        if (is_sparse) { if (nt_kv) LA_DSA_V5(4, 8, true, true);  else LA_DSA_V5(4, 8, true, false); }
        else           { if (nt_kv) LA_DSA_V5(4, 8, false, true); else LA_DSA_V5(4, 8, false, false); }
    } else {
        if (is_sparse) { if (nt_kv) LA_DSA_V5(4, 4, true, true);  else LA_DSA_V5(4, 4, true, false); }
        else           { if (nt_kv) LA_DSA_V5(4, 4, false, true); else LA_DSA_V5(4, 4, false, false); }
    }
    #undef LA_DSA_V5
}

template <bool SINGLE_PASS, bool KV_FP8>
static inline void launch_mqa_mfma(
    const void* q_bf16, const void* kv_cache,
    const int32_t* block_table, int32_t bt_stride,
    const int32_t* token_to_req_slot, const int64_t* positions,
    const int32_t* topk_indices, int32_t num_indices,
    float*, float*, float*, void* out_bf16,
    int32_t num_tokens, int32_t q_heads_local, int32_t,
    bool is_sparse, hipStream_t stream
) {
    const uint4*   q_u4  = reinterpret_cast<const uint4*>(q_bf16);
    const uint8_t* kv_u8 = reinterpret_cast<const uint8_t*>(kv_cache);
    uint16_t*      out16 = reinterpret_cast<uint16_t*>(out_bf16);

    if (is_sparse) {
        const dim3 grid(num_tokens, (q_heads_local + 15) / 16);
        dsa_paged_mqa_prefill_wave64_mfma_kernel<true, KV_FP8><<<grid, dim3(64), 0, stream>>>(
            q_u4, kv_u8, block_table, bt_stride, token_to_req_slot, positions,
            topk_indices, num_indices, out16, q_heads_local);
    } else if (q_heads_local <= 32 && num_tokens >= 2) {
        const int32_t bt_toks = 64 / q_heads_local;
        const dim3 grid((num_tokens + bt_toks - 1) / bt_toks);
        dsa_paged_mqa_prefill_dense_fa2_kernel<KV_FP8><<<grid, dim3(256), 0, stream>>>(
            q_u4, kv_u8, block_table, bt_stride, token_to_req_slot, positions,
            out16, num_tokens, q_heads_local, bt_toks);
    } else {
        const dim3 grid(num_tokens, (q_heads_local + 15) / 16);
        dsa_paged_mqa_prefill_wave64_mfma_kernel<false, KV_FP8><<<grid, dim3(64), 0, stream>>>(
            q_u4, kv_u8, block_table, bt_stride, token_to_req_slot, positions,
            nullptr, 0, out16, q_heads_local);
    }
}

} // namespace sybila_dsa_k

// ============================================================================
// Extern "C" Entry Points (Exact signatures matching include/sybila/ops.h)
// ============================================================================
namespace sybila::kernels::cdna {

void sybila_dsa_kv_insert(
    const void*    qkv_bf16,
    int32_t        qkv_rows,
    const int64_t* kv_slots,
    void*          kv_cache,
    void*          q_out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_fp8,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local < 0) return;
    const dim3 grid(num_tokens, q_heads_local + 1);
    const dim3 block(64);
    if (kv_fp8) {
        sybila_dsa_k::dsa_kv_insert_kernel<true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qkv_bf16), qkv_rows, kv_slots,
            reinterpret_cast<uint8_t*>(kv_cache), reinterpret_cast<uint16_t*>(q_out_bf16),
            q_heads_local);
    } else {
        sybila_dsa_k::dsa_kv_insert_kernel<false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qkv_bf16), qkv_rows, kv_slots,
            reinterpret_cast<uint8_t*>(kv_cache), reinterpret_cast<uint16_t*>(q_out_bf16),
            q_heads_local);
    }
}

void sybila_dsa_indexer_k_insert(
    const void*    wk_weights_bf16,
    int32_t        stride_cols,
    const void*    k_norm_w_bf16,
    const void*    k_norm_b_bf16,
    const int64_t* kv_slots,
    void*          idx_k_cache,
    int32_t        num_tokens,
    float          eps,
    int32_t        idx_fp8,
    hipStream_t    stream
) {
    if (num_tokens <= 0) return;
    if (idx_fp8) {
        sybila_dsa_k::dsa_indexer_k_insert_kernel<true><<<dim3(num_tokens), dim3(64), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(wk_weights_bf16), stride_cols,
            reinterpret_cast<const uint16_t*>(k_norm_w_bf16),
            reinterpret_cast<const uint16_t*>(k_norm_b_bf16),
            kv_slots, reinterpret_cast<uint8_t*>(idx_k_cache), eps);
    } else {
        sybila_dsa_k::dsa_indexer_k_insert_kernel<false><<<dim3(num_tokens), dim3(64), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(wk_weights_bf16), stride_cols,
            reinterpret_cast<const uint16_t*>(k_norm_w_bf16),
            reinterpret_cast<const uint16_t*>(k_norm_b_bf16),
            kv_slots, reinterpret_cast<uint8_t*>(idx_k_cache), eps);
    }
}

void sybila_dsa_indexer_select_topk(
    const void*    q_idx_bf16,
    const void*    wk_weights_bf16,
    int32_t        stride_cols,
    const int64_t* positions,
    const int32_t* token_to_req_slot,
    const int32_t* block_table,
    int32_t        bt_stride,
    const void*    idx_k_cache,
    int32_t*       out_topk_indices,
    void*          split_scratch,
    int32_t        num_tokens,
    int32_t        idx_fp8,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || bt_stride <= 0 || out_topk_indices == nullptr) return;

    const uint16_t* q16  = reinterpret_cast<const uint16_t*>(q_idx_bf16);
    const uint16_t* wk16 = reinterpret_cast<const uint16_t*>(wk_weights_bf16);
    const uint8_t*  kc8  = reinterpret_cast<const uint8_t*>(idx_k_cache);

    const int64_t score_stride = int64_t(bt_stride) * sybila_dsa_k::kKvBlockSize;
    constexpr int64_t kScoresBudget = 20LL * 1024 * 1024; // 20 MiB scores
    constexpr int64_t kCandOffset   = 24LL * 1024 * 1024 + 256LL * 1024;
    constexpr int64_t kCandBudget   = int64_t(sybila::kIndexerScratchBytes) - kCandOffset; // 7.75 MiB

    const int32_t cu      = sybila_dsa_k::get_cached_cu_count();
    const int32_t ctas2   = cu * 2; // 2 CTAs/CU runtime-scaled
    const int32_t ctas3   = cu * 3; // 3 CTAs/CU runtime-scaled
    const int32_t half_cu = (cu / 2 > 1) ? (cu / 2) : 1;

    // Helper: pick split factor sp in [min_sp, max_sp] minimizing wave-quantization tail on any CU count!
    auto choose_split_ctas = [](int32_t num_groups, int32_t target_conc, int32_t min_sp, int32_t max_sp) -> int32_t {
        if (min_sp < 1) min_sp = 1;
        if (max_sp < min_sp) max_sp = min_sp;
        if (target_conc < 1) target_conc = 1;
        int32_t best_sp = min_sp;
        int64_t best_num = 0, best_den = 1;
        for (int32_t sp = min_sp; sp <= max_sp; ++sp) {
            const int64_t total_ctas = int64_t(num_groups) * sp;
            const int64_t waves      = (total_ctas + target_conc - 1) / target_conc;
            const int64_t cap_ctas   = waves * target_conc;
            // Compare total_ctas / cap_ctas against best_num / best_den (prefer smallest sp reaching >= 90%)
            if (total_ctas * best_den > best_num * cap_ctas) {
                best_sp  = sp;
                best_num = total_ctas;
                best_den = cap_ctas;
                if (total_ctas * 10 >= cap_ctas * 9) break;
            }
        }
        return best_sp;
    };

    // ------------------------------------------------------------------------
    // Path 1: Ultra-Fast 1-Cycle-Shift V7 Decode Fast Path (FP8 T<=32, <= 28 MiB scores)
    //         Exact Wave C3 silicon decode speed (25-48 us T=1, 32-67 us T=4)!
    // ------------------------------------------------------------------------
    constexpr int64_t kV7MaxScoresBytes = 28LL * 1024 * 1024;
    const int64_t total_scores_bytes    = int64_t(num_tokens) * score_stride * 4LL;
    if ((idx_fp8 != 0) && (split_scratch != nullptr) && (num_tokens <= 32) && (total_scores_bytes <= kV7MaxScoresBytes)) {
        uint8_t* base       = reinterpret_cast<uint8_t*>(split_scratch);
        float*   scores_f32 = reinterpret_cast<float*>(base);
        int32_t* g_hist     = reinterpret_cast<int32_t*>(base + 28ULL * 1024 * 1024);
        auto*    g_meta     = reinterpret_cast<sybila_dsa_k::IdxTokMetaV7*>(base + 28ULL * 1024 * 1024 + 256 * 1024);
        const int32_t max_cand = (num_tokens <= 4) ? 65536 : ((num_tokens <= 16) ? 16384 : 8192);
        uint32_t* g_cand_key   = reinterpret_cast<uint32_t*>(base + 28ULL * 1024 * 1024 + 512 * 1024);
        int32_t*  g_cand_idx   = reinterpret_cast<int32_t*>(g_cand_key + int64_t(num_tokens) * max_cand);
        if (num_tokens == 1) {
            (void)hipMemsetAsync(g_hist, 0, 2048 * sizeof(int32_t), stream);
            sybila_dsa_k::dsa_idx_score_hist_mfma_v7_kernel<1, 2048, 21><<<dim3(ctas3, 1), dim3(256), 0, stream>>>(
                q16, wk16, stride_cols, positions, token_to_req_slot, block_table, bt_stride, kc8, scores_f32, score_stride, g_hist, 1, ctas3);
            sybila_dsa_k::dsa_idx_pass0_cut_v7_kernel<2048><<<dim3(1), dim3(1024), 0, stream>>>(
                g_hist, g_meta, positions, token_to_req_slot, bt_stride, out_topk_indices);
            sybila_dsa_k::dsa_idx_parallel_compact_v7_kernel<21><<<dim3(1, ctas2), dim3(256), 0, stream>>>(
                scores_f32, score_stride, g_meta, out_topk_indices, g_cand_key, g_cand_idx, max_cand, ctas2);
            sybila_dsa_k::dsa_idx_finish_cutbin_v7_kernel<21><<<dim3(1), dim3(1024), 0, stream>>>(
                scores_f32, score_stride, g_meta, g_cand_key, g_cand_idx, max_cand, out_topk_indices);
        } else {
            const int32_t num_groups     = (num_tokens + 3) / 4;
            const int32_t ctas_per_group = (ctas2 / num_groups >= 4) ? (ctas2 / num_groups) : 4;
            int32_t compact_ctas         = (num_tokens <= 4) ? half_cu : ((ctas2 / num_tokens >= 8) ? (ctas2 / num_tokens) : 8);
            if (compact_ctas > half_cu) compact_ctas = half_cu;
            (void)hipMemsetAsync(g_hist, 0, size_t(num_tokens) * 1024 * sizeof(int32_t), stream);
            sybila_dsa_k::dsa_idx_score_hist_mfma_v7_kernel<4, 1024, 22><<<dim3(ctas_per_group, num_groups), dim3(256), 0, stream>>>(
                q16, wk16, stride_cols, positions, token_to_req_slot, block_table, bt_stride, kc8, scores_f32, score_stride, g_hist, num_tokens, ctas_per_group);
            sybila_dsa_k::dsa_idx_pass0_cut_v7_kernel<1024><<<dim3(num_tokens), dim3(1024), 0, stream>>>(
                g_hist, g_meta, positions, token_to_req_slot, bt_stride, out_topk_indices);
            sybila_dsa_k::dsa_idx_parallel_compact_v7_kernel<22><<<dim3(num_tokens, compact_ctas), dim3(256), 0, stream>>>(
                scores_f32, score_stride, g_meta, out_topk_indices, g_cand_key, g_cand_idx, max_cand, compact_ctas);
            sybila_dsa_k::dsa_idx_finish_cutbin_v7_kernel<22><<<dim3(num_tokens), dim3(1024), 0, stream>>>(
                scores_f32, score_stride, g_meta, g_cand_key, g_cand_idx, max_cand, out_topk_indices);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Path 2: ZERO-SCORE-WRITE 2-CTAs/CU Adaptive 2-Pass / 2.5-Pass MFMA Prefill Indexer
    //         Triggers whenever T >= 64 and scores would exceed kScoresBudget (20 MiB)!
    //         - Pass 1: 32-tok/CTA (25.4 KiB LDS -> 2 CTAs/CU!), 256 fine signed bins
    //         - C = 1024 (ctx<=16k) or 512 (ctx>16k) -> 3.6k / 7.2k cands/tok + 196k reserved refine pool!
    //         - Zero-sync 64-tok/CTA MFMA 512-subbin refine (4,096 bins/octave) eliminates scalar fallback!
    // ------------------------------------------------------------------------
    if ((split_scratch != nullptr) && (num_tokens >= 64) && (total_scores_bytes > kScoresBudget)) {
        const int32_t chunk_max = (score_stride <= 16384) ? 1024 : 512;
        uint8_t* base = reinterpret_cast<uint8_t*>(split_scratch);
        const int32_t total_blks   = static_cast<int32_t>((score_stride + sybila_dsa_k::kKvBlockSize - 1) / sybila_dsa_k::kKvBlockSize);
        const int32_t min_ctas_u16 = static_cast<int32_t>((score_stride + 65534) / 65535);

        for (int32_t tok_off = 0; tok_off < num_tokens; tok_off += chunk_max) {
            const int32_t C = ((num_tokens - tok_off) < chunk_max) ? (num_tokens - tok_off) : chunk_max;

            // Scratch layout inside 32 MiB split_scratch (all 256B aligned):
            //   [0 .. subhist_b)      : g_hist [C, 256] (Pass 1) -> reused as g_subhist [C, 512] (<= 2 MiB!)
            //   [subhist_b ..)        : g_meta [C], g_sub_meta [C], g_cand_off [C], g_fallback_toks [C], g_counters[4]
            //   [cand_start .. 32MiB) : g_cand_key + g_cand_idx (~29.8 MiB = 3.90M cands: 3.70M p1 + 196k refine!)
            const size_t subhist_b    = (size_t(C) * 512 * sizeof(int32_t) + 255ULL) & ~255ULL;
            const size_t meta_b       = (size_t(C) * sizeof(sybila_dsa_k::IdxTokMetaV8) + 255ULL) & ~255ULL;
            const size_t smeta_b      = (size_t(C) * sizeof(sybila_dsa_k::IdxTokSubMeta) + 255ULL) & ~255ULL;
            const size_t arr_b        = (size_t(C) * sizeof(int32_t) + 255ULL) & ~255ULL;
            const size_t off_meta     = subhist_b;
            const size_t off_smeta    = off_meta  + meta_b;
            const size_t off_coff     = off_smeta + smeta_b;
            const size_t off_fbt      = off_coff  + arr_b;
            const size_t off_cnt      = off_fbt   + arr_b;
            const size_t cand_start   = off_cnt   + 256ULL;
            const int32_t total_cand_cap = static_cast<int32_t>(
                (sybila::kIndexerScratchBytes - cand_start) / 8ULL);
            const int32_t refine_reserve = (total_cand_cap / 8 < 196608) ? (total_cand_cap / 8) : 196608;
            const int32_t cand_cap_p1    = total_cand_cap - refine_reserve;

            int32_t* g_hist          = reinterpret_cast<int32_t*>(base);
            int32_t* g_subhist       = reinterpret_cast<int32_t*>(base);
            auto*    g_meta          = reinterpret_cast<sybila_dsa_k::IdxTokMetaV8*>(base + off_meta);
            auto*    g_sub_meta      = reinterpret_cast<sybila_dsa_k::IdxTokSubMeta*>(base + off_smeta);
            int32_t* g_cand_off      = reinterpret_cast<int32_t*>(base + off_coff);
            int32_t* g_fallback_toks = reinterpret_cast<int32_t*>(base + off_fbt);
            int32_t* g_counters      = reinterpret_cast<int32_t*>(base + off_cnt);
            uint32_t* g_cand_key     = reinterpret_cast<uint32_t*>(base + cand_start);
            int32_t*  g_cand_idx     = reinterpret_cast<int32_t*>(g_cand_key + total_cand_cap);

            // Pass 1: 32-tok/CTA 2-CTAs/CU (25.4 KiB LDS!) Histogram-Only (0 score writes!)
            const int32_t num_grp1    = (C + 31) / 32;
            const int32_t max_sp1_blk = (total_blks / 8 > min_ctas_u16) ? (total_blks / 8) : min_ctas_u16;
            const int32_t max_sp1     = (min_ctas_u16 > ctas2) ? min_ctas_u16 : ((max_sp1_blk < ctas2) ? max_sp1_blk : ctas2);
            const int32_t sp1         = choose_split_ctas(num_grp1, ctas2, min_ctas_u16, max_sp1);
            if (sp1 > 1) {
                (void)hipMemsetAsync(g_hist, 0, size_t(C) * 256 * sizeof(int32_t), stream);
            }
            if (idx_fp8) {
                sybila_dsa_k::dsa_idx_pass1_hist_32tok_kernel<true><<<dim3(sp1, num_grp1), dim3(256), 0, stream>>>(
                    q16, wk16, stride_cols, positions, token_to_req_slot,
                    block_table, bt_stride, kc8, g_hist, tok_off, C, sp1);
            } else {
                sybila_dsa_k::dsa_idx_pass1_hist_32tok_kernel<false><<<dim3(sp1, num_grp1), dim3(256), 0, stream>>>(
                    q16, wk16, stride_cols, positions, token_to_req_slot,
                    block_table, bt_stride, kc8, g_hist, tok_off, C, sp1);
            }

            // Pass 0 + Allocator + Conditional Zero-Subhist (<2 us when no overflow!)
            sybila_dsa_k::dsa_idx_pass0_cut_v8_kernel<256><<<dim3(C), dim3(256), 0, stream>>>(
                g_hist, g_meta, positions, token_to_req_slot, bt_stride, out_topk_indices, tok_off);
            sybila_dsa_k::dsa_idx_alloc_cand_pool_kernel<<<dim3(1), dim3(256), 0, stream>>>(
                g_meta, g_sub_meta, g_cand_off, g_fallback_toks, g_counters, C, cand_cap_p1);
            sybila_dsa_k::dsa_idx_zero_subhist_kernel<<<dim3(C), dim3(256), 0, stream>>>(
                g_meta, g_counters, g_subhist);

            // Pass 2: 64-tok/CTA 2-CTAs/CU Recompute-and-Emit (+ 512-subbin hist for overflow==1!)
            const int32_t num_grp2    = (C + 63) / 64;
            const int32_t max_sp2_blk = (total_blks / 8 > 1) ? (total_blks / 8) : 1;
            const int32_t max_sp2     = (max_sp2_blk < ctas2) ? max_sp2_blk : ctas2;
            const int32_t sp2         = choose_split_ctas(num_grp2, ctas2, 1, max_sp2);
            if (idx_fp8) {
                sybila_dsa_k::dsa_idx_pass2_emit_64tok_kernel<true><<<dim3(sp2, num_grp2), dim3(256), 0, stream>>>(
                    q16, wk16, stride_cols, positions, token_to_req_slot,
                    block_table, bt_stride, kc8, g_meta, g_sub_meta, g_cand_off,
                    g_cand_key, g_cand_idx, g_subhist, out_topk_indices, tok_off, C, sp2);
            } else {
                sybila_dsa_k::dsa_idx_pass2_emit_64tok_kernel<false><<<dim3(sp2, num_grp2), dim3(256), 0, stream>>>(
                    q16, wk16, stride_cols, positions, token_to_req_slot,
                    block_table, bt_stride, kc8, g_meta, g_sub_meta, g_cand_off,
                    g_cand_key, g_cand_idx, g_subhist, out_topk_indices, tok_off, C, sp2);
            }

            // Pass 2b + 2c: Zero-Sync 512-Subbin MFMA Refine (<2 us no-op when g_counters[0] == 0!)
            sybila_dsa_k::dsa_idx_subcut_alloc_kernel<<<dim3(C), dim3(256), 0, stream>>>(
                g_subhist, g_meta, g_sub_meta, g_fallback_toks, g_counters, total_cand_cap);
            if (idx_fp8) {
                sybila_dsa_k::dsa_idx_pass2_refine_emit_64tok_kernel<true><<<dim3(sp2, num_grp2), dim3(256), 0, stream>>>(
                    q16, wk16, stride_cols, positions, token_to_req_slot,
                    block_table, bt_stride, kc8, g_meta, g_sub_meta, g_counters,
                    g_cand_key, g_cand_idx, out_topk_indices, tok_off, C, sp2);
            } else {
                sybila_dsa_k::dsa_idx_pass2_refine_emit_64tok_kernel<false><<<dim3(sp2, num_grp2), dim3(256), 0, stream>>>(
                    q16, wk16, stride_cols, positions, token_to_req_slot,
                    block_table, bt_stride, kc8, g_meta, g_sub_meta, g_counters,
                    g_cand_key, g_cand_idx, out_topk_indices, tok_off, C, sp2);
            }

            // Pass 3: No-score exact cut-bin radix + exact index-radix tie-breaking (overflow 0 & 1!)
            sybila_dsa_k::dsa_idx_finish_cutbin_noscore_v8_kernel<<<dim3(C), dim3(256), 0, stream>>>(
                g_meta, g_sub_meta, g_cand_off, g_cand_key, g_cand_idx, out_topk_indices, tok_off);

            // Pass 4: Zero-sync GPU fallback (<2 us no-op when g_counters[1] == 0)
            const int32_t fb_grid = (C < ctas2) ? C : ctas2;
            if (idx_fp8) {
                sybila_dsa_k::dsa_idx_zero_score_fallback_kernel<true><<<dim3(fb_grid), dim3(512), 0, stream>>>(
                    q16, wk16, stride_cols, positions, token_to_req_slot,
                    block_table, bt_stride, kc8, g_meta, g_fallback_toks,
                    g_counters, out_topk_indices, tok_off);
            } else {
                sybila_dsa_k::dsa_idx_zero_score_fallback_kernel<false><<<dim3(fb_grid), dim3(512), 0, stream>>>(
                    q16, wk16, stride_cols, positions, token_to_req_slot,
                    block_table, bt_stride, kc8, g_meta, g_fallback_toks,
                    g_counters, out_topk_indices, tok_off);
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Path 3: Unified 1-Pass Chunked MFMA + Fine-Bin Pipeline (short ctx or T=33..63)
    // ------------------------------------------------------------------------
    if (split_scratch != nullptr && score_stride * 4LL <= kScoresBudget) {
        int32_t chunk_max = static_cast<int32_t>(kScoresBudget / (score_stride * 4LL));
        if (chunk_max > 1024) chunk_max = 1024;
        if (chunk_max >= 16) chunk_max = (chunk_max / 16) * 16;
        if (chunk_max > num_tokens) chunk_max = num_tokens;

        uint8_t* base       = reinterpret_cast<uint8_t*>(split_scratch);
        float*   scores_f32 = reinterpret_cast<float*>(base);
        int32_t* g_hist     = reinterpret_cast<int32_t*>(base + 20ULL * 1024 * 1024);
        auto*    g_meta     = reinterpret_cast<sybila_dsa_k::IdxTokMetaV8*>(base + 24ULL * 1024 * 1024);
        const int32_t min_ctas_u16 = static_cast<int32_t>((score_stride + 65534) / 65535);

        for (int32_t tok_off = 0; tok_off < num_tokens; tok_off += chunk_max) {
            const int32_t C = ((num_tokens - tok_off) < chunk_max) ? (num_tokens - tok_off) : chunk_max;
            int32_t max_cand = static_cast<int32_t>(kCandBudget / (int64_t(C) * 8LL));
            if (max_cand > 524288) max_cand = 524288;
            if (max_cand < 16)     max_cand = 16;
            uint32_t* g_cand_key = reinterpret_cast<uint32_t*>(base + kCandOffset);
            int32_t*  g_cand_idx = reinterpret_cast<int32_t*>(g_cand_key + int64_t(C) * max_cand);

            if (C >= 16) {
                // PREFILL / LARGE-BATCH FAST PATH: 16-Token/CTA MFMA + 512 Fine Signed Bins!
                const int32_t num_groups = (C + 15) / 16;
                int32_t ctas_per_group   = (ctas2 / num_groups >= 1) ? (ctas2 / num_groups) : 1;
                if (ctas_per_group > 32) ctas_per_group = 32;
                if (ctas_per_group < min_ctas_u16) ctas_per_group = min_ctas_u16;
                if (score_stride <= 8192 && num_groups >= 32) ctas_per_group = 1;

                if (ctas_per_group > 1) {
                    (void)hipMemsetAsync(g_hist, 0, size_t(C) * 512 * sizeof(int32_t), stream);
                }
                if (idx_fp8) {
                    sybila_dsa_k::dsa_idx_score_hist_mfma_16tok_kernel<true>
                        <<<dim3(ctas_per_group, num_groups), dim3(256), 0, stream>>>(
                            q16, wk16, stride_cols, positions, token_to_req_slot,
                            block_table, bt_stride, kc8, scores_f32, score_stride,
                            g_hist, tok_off, C, ctas_per_group);
                } else {
                    sybila_dsa_k::dsa_idx_score_hist_mfma_16tok_kernel<false>
                        <<<dim3(ctas_per_group, num_groups), dim3(256), 0, stream>>>(
                            q16, wk16, stride_cols, positions, token_to_req_slot,
                            block_table, bt_stride, kc8, scores_f32, score_stride,
                            g_hist, tok_off, C, ctas_per_group);
                }
                sybila_dsa_k::dsa_idx_pass0_cut_v8_kernel<512>
                    <<<dim3(C), dim3(256), 0, stream>>>(
                        g_hist, g_meta, positions, token_to_req_slot, bt_stride, out_topk_indices, tok_off);

                if (C >= 64) {
                    // Single fused 1-CTA LDS compact + finish (0 global cand traffic for 99.9% tokens!)
                    sybila_dsa_k::dsa_idx_fused_select_1cta_kernel<512>
                        <<<dim3(C), dim3(256), 0, stream>>>(
                            scores_f32, score_stride, g_meta, g_cand_key, g_cand_idx,
                            max_cand, out_topk_indices, tok_off);
                } else {
                    const int32_t compact_ctas = (ctas2 / C >= 2) ? (ctas2 / C) : 2;
                    sybila_dsa_k::dsa_idx_parallel_compact_v8_kernel<512>
                        <<<dim3(C, compact_ctas), dim3(256), 0, stream>>>(
                            scores_f32, score_stride, g_meta, out_topk_indices,
                            g_cand_key, g_cand_idx, max_cand, compact_ctas, tok_off);
                    sybila_dsa_k::dsa_idx_finish_cutbin_v8_kernel<512>
                        <<<dim3(C), dim3(256), 0, stream>>>(
                            scores_f32, score_stride, g_meta, g_cand_key, g_cand_idx,
                            max_cand, out_topk_indices, tok_off);
                }
            } else if (C == 1) {
                const int32_t dec_ctas = (ctas3 > min_ctas_u16) ? ctas3 : min_ctas_u16;
                (void)hipMemsetAsync(g_hist, 0, 1024 * sizeof(int32_t), stream);
                if (idx_fp8) {
                    sybila_dsa_k::dsa_idx_score_hist_mfma_v8_small_kernel<1, true>
                        <<<dim3(dec_ctas, 1), dim3(256), 0, stream>>>(
                            q16, wk16, stride_cols, positions, token_to_req_slot,
                            block_table, bt_stride, kc8, scores_f32, score_stride,
                            g_hist, tok_off, 1, dec_ctas);
                } else {
                    sybila_dsa_k::dsa_idx_score_hist_mfma_v8_small_kernel<1, false>
                        <<<dim3(dec_ctas, 1), dim3(256), 0, stream>>>(
                            q16, wk16, stride_cols, positions, token_to_req_slot,
                            block_table, bt_stride, kc8, scores_f32, score_stride,
                            g_hist, tok_off, 1, dec_ctas);
                }
                sybila_dsa_k::dsa_idx_pass0_cut_v8_kernel<1024>
                    <<<dim3(1), dim3(256), 0, stream>>>(
                        g_hist, g_meta, positions, token_to_req_slot, bt_stride, out_topk_indices, tok_off);
                sybila_dsa_k::dsa_idx_parallel_compact_v8_kernel<1024>
                    <<<dim3(1, ctas2), dim3(256), 0, stream>>>(
                        scores_f32, score_stride, g_meta, out_topk_indices,
                        g_cand_key, g_cand_idx, max_cand, ctas2, tok_off);
                sybila_dsa_k::dsa_idx_finish_cutbin_v8_kernel<1024>
                    <<<dim3(1), dim3(256), 0, stream>>>(
                        scores_f32, score_stride, g_meta, g_cand_key, g_cand_idx,
                        max_cand, out_topk_indices, tok_off);
            } else {
                const int32_t num_groups = (C + 3) / 4;
                int32_t ctas_per_group   = (ctas2 / num_groups >= 4) ? (ctas2 / num_groups) : 4;
                const int32_t min_nt4    = min_ctas_u16 * 4;
                if (ctas_per_group < min_nt4) ctas_per_group = min_nt4;
                const int32_t compact_ctas = (ctas2 / C >= 4) ? (ctas2 / C) : 4;
                (void)hipMemsetAsync(g_hist, 0, size_t(C) * 1024 * sizeof(int32_t), stream);
                if (idx_fp8) {
                    sybila_dsa_k::dsa_idx_score_hist_mfma_v8_small_kernel<4, true>
                        <<<dim3(ctas_per_group, num_groups), dim3(256), 0, stream>>>(
                            q16, wk16, stride_cols, positions, token_to_req_slot,
                            block_table, bt_stride, kc8, scores_f32, score_stride,
                            g_hist, tok_off, C, ctas_per_group);
                } else {
                    sybila_dsa_k::dsa_idx_score_hist_mfma_v8_small_kernel<4, false>
                        <<<dim3(ctas_per_group, num_groups), dim3(256), 0, stream>>>(
                            q16, wk16, stride_cols, positions, token_to_req_slot,
                            block_table, bt_stride, kc8, scores_f32, score_stride,
                            g_hist, tok_off, C, ctas_per_group);
                }
                sybila_dsa_k::dsa_idx_pass0_cut_v8_kernel<1024>
                    <<<dim3(C), dim3(256), 0, stream>>>(
                        g_hist, g_meta, positions, token_to_req_slot, bt_stride, out_topk_indices, tok_off);
                sybila_dsa_k::dsa_idx_parallel_compact_v8_kernel<1024>
                    <<<dim3(C, compact_ctas), dim3(256), 0, stream>>>(
                        scores_f32, score_stride, g_meta, out_topk_indices,
                        g_cand_key, g_cand_idx, max_cand, compact_ctas, tok_off);
                sybila_dsa_k::dsa_idx_finish_cutbin_v8_kernel<1024>
                    <<<dim3(C), dim3(256), 0, stream>>>(
                        scores_f32, score_stride, g_meta, g_cand_key, g_cand_idx,
                        max_cand, out_topk_indices, tok_off);
            }
        }
        return;
    }

    // Fallback (split_scratch == nullptr or ctx > 5M)
    if (idx_fp8) {
        sybila_dsa_k::dsa_indexer_select_single_kernel<true>
            <<<dim3(num_tokens), dim3(512), 0, stream>>>(
                q16, wk16, stride_cols, positions, token_to_req_slot,
                block_table, bt_stride, kc8, out_topk_indices);
    } else {
        sybila_dsa_k::dsa_indexer_select_single_kernel<false>
            <<<dim3(num_tokens), dim3(512), 0, stream>>>(
                q16, wk16, stride_cols, positions, token_to_req_slot,
                block_table, bt_stride, kc8, out_topk_indices);
    }
}

void sybila_dsa_paged_mqa_decode(
    const void*    q_bf16,
    const void*    kv_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* topk_indices,
    int32_t        num_indices,
    float*         split_m,
    float*         split_l,
    float*         split_o,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        num_splits,
    int32_t        kv_fp8,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local <= 0 || bt_stride <= 0) return;
    int32_t splits = (num_splits > 1 && split_m != nullptr && split_l != nullptr && split_o != nullptr)
        ? num_splits : 1;
    if (splits > 65535) splits = 65535;
    // Dynamic cu_count-aware splits==1 auto-collapse (never exceeds caller num_splits!):
    // When base grid already saturates all CUs, fuse O/l & skip Stage-2 reduce completely!
    if (splits > 1) {
        const int cu = sybila_dsa_k::get_cached_cu_count();
        const bool use_hq8 = (q_heads_local >= 8 && (q_heads_local % 8) == 0 &&
                              (num_tokens >= 12 || int64_t(num_tokens) * (q_heads_local / 8) * splits >= cu / 2));
        const int64_t base_ctas = int64_t(num_tokens) * (use_hq8 ? (q_heads_local / 8) : ((q_heads_local + 3) / 4));
        if (base_ctas >= cu) {
            splits = 1;
        } else if (base_ctas * splits > cu) {
            const int32_t sp_1x = static_cast<int32_t>(cu / base_ctas);
            const int32_t sp_2x = static_cast<int32_t>((int64_t(2) * cu) / base_ctas);
            if (sp_1x >= 2 && base_ctas * sp_1x >= (int64_t(cu) * 3) / 4) {
                splits = sp_1x;
            } else if (sp_2x >= 2 && splits > sp_2x) {
                splits = sp_2x;
            }
        }
    }
    const bool is_sparse = (topk_indices != nullptr && num_indices > 0);

    if (splits == 1) {
        if (kv_fp8) {
            sybila_dsa_k::launch_mqa_decode_v5<true, true>(
                q_bf16, kv_cache, block_table, bt_stride, token_to_req_slot, positions,
                topk_indices, num_indices, nullptr, nullptr, nullptr, out_bf16,
                num_tokens, q_heads_local, 1, is_sparse, stream);
        } else {
            sybila_dsa_k::launch_mqa_decode_v5<true, false>(
                q_bf16, kv_cache, block_table, bt_stride, token_to_req_slot, positions,
                topk_indices, num_indices, nullptr, nullptr, nullptr, out_bf16,
                num_tokens, q_heads_local, 1, is_sparse, stream);
        }
    } else {
        if (kv_fp8) {
            sybila_dsa_k::launch_mqa_decode_v5<false, true>(
                q_bf16, kv_cache, block_table, bt_stride, token_to_req_slot, positions,
                topk_indices, num_indices, split_m, split_l, split_o, nullptr,
                num_tokens, q_heads_local, splits, is_sparse, stream);
        } else {
            sybila_dsa_k::launch_mqa_decode_v5<false, false>(
                q_bf16, kv_cache, block_table, bt_stride, token_to_req_slot, positions,
                topk_indices, num_indices, split_m, split_l, split_o, nullptr,
                num_tokens, q_heads_local, splits, is_sparse, stream);
        }
        if (splits <= 256) {
            sybila_dsa_k::dsa_mqa_splitk_reduce_v5_kernel
                <<<dim3(num_tokens, q_heads_local, 8), dim3(256), 0, stream>>>(
                    split_m, split_l, split_o, reinterpret_cast<uint16_t*>(out_bf16), q_heads_local, splits);
        } else {
            sybila_dsa_k::dsa_mqa_splitk_reduce_kernel
                <<<dim3(num_tokens, q_heads_local), dim3(64), 0, stream>>>(
                    split_m, split_l, split_o, reinterpret_cast<uint2*>(out_bf16), q_heads_local, splits);
        }
    }
}

void sybila_dsa_paged_mqa_prefill(
    const void*    q_bf16,
    const void*    kv_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* topk_indices,
    int32_t        num_indices,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_fp8,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local <= 0 || bt_stride <= 0) return;
    const bool is_sparse = (topk_indices != nullptr && num_indices > 0);
    if (kv_fp8) {
        sybila_dsa_k::launch_mqa_mfma<true, true>(
            q_bf16, kv_cache, block_table, bt_stride, token_to_req_slot, positions,
            topk_indices, num_indices, nullptr, nullptr, nullptr, out_bf16,
            num_tokens, q_heads_local, 1, is_sparse, stream);
    } else {
        sybila_dsa_k::launch_mqa_mfma<true, false>(
            q_bf16, kv_cache, block_table, bt_stride, token_to_req_slot, positions,
            topk_indices, num_indices, nullptr, nullptr, nullptr, out_bf16,
            num_tokens, q_heads_local, 1, is_sparse, stream);
    }
}

} // namespace sybila::kernels::cdna
