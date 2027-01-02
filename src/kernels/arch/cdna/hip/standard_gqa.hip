// ============================================================================
// sybila_core Architecture Kernel (CDNA Wave64): Universal Standard GQA,
// QK-Norm/RoPE/KV-Insert, FlashDecoding Split-K, FA2 MFMA Prefill, GeGLU,
// Scale/Bias, Logit Softcap & MFMA-Tiled BF16 MoE Kernels
//
// Target: AMD Instinct CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950)+
// Wave64, 1-cycle DPP reductions, vectorized loads, 0 VGPR/SGPR spills,
// STRICT IEEE-754 RNE (NEVER -ffast-math, NEVER -fgpu-flush-denormals-to-zero).
// Preserves Audit Q8 (Softmax NaN guard) and EP eid<0 zero-write contracts.
// License: GNU AGPL-3.0-only (src/kernels/**)
// ============================================================================

#include "sybila/ops.h"
#include "sybila/types.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/cdna_intrinsics.cuh"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace sybila_std_gqa_cdna {

using Bf16x4 = short    __attribute__((ext_vector_type(4)));
using Fp16x2 = _Float16 __attribute__((ext_vector_type(2)));
using Fp16x4 = _Float16 __attribute__((ext_vector_type(4)));
using Float2 = float    __attribute__((ext_vector_type(2)));
using Float4 = float    __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using Bf16x8 = __bf16   __attribute__((ext_vector_type(8)));
using Fp16x8 = _Float16 __attribute__((ext_vector_type(8)));
#endif

constexpr int   kKvBlockSize   = sybila::kKvBlockSize; // 64
constexpr float kLog2E         = 1.4426950408889634f;
constexpr float kSqrt2OverPi   = 0.7978845608028654f;
constexpr float kInvSqrt2      = 0.7071067811865475f;
constexpr float kGeluTanhCoeff = 0.044715f;

static inline int get_cached_cu_count() noexcept {
    static std::atomic<int> cached_cus[64]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) dev = 0;
    int cu = cached_cus[dev].load(std::memory_order_relaxed);
    if (cu <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            cu = attr;
        } else {
            cu = 104;
        }
        cached_cus[dev].store(cu, std::memory_order_relaxed);
    }
    return cu;
}

__host__ __device__ __forceinline__ int32_t kv_fp8_scale_off(int32_t head_dim) {
    return (head_dim + 3) & ~3;
}

__host__ __device__ __forceinline__ int32_t kv_fp8_row_bytes(int32_t head_dim) {
    return kv_fp8_scale_off(head_dim) + 4;
}

// ============================================================================
// Core Scalar / Vector / Wave64 DPP / FP8-FP16 & MFMA Primitives (CDNA2/3/4)
// ============================================================================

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
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    return sybila::kernels::cdna_core::f32x2_to_bf16x2_perm(a, b);
}

__device__ __forceinline__ uint32_t finite_f32x2_to_bf16x2_rne(float a, float b) {
    const uint32_t ua = __builtin_bit_cast(uint32_t, a);
    const uint32_t ub = __builtin_bit_cast(uint32_t, b);
    const uint32_t ha = ua + 0x7FFFu + ((ua >> 16) & 1u);
    const uint32_t hb = ub + 0x7FFFu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(hb, ha, 0x07060302u);
}

__device__ __forceinline__ float ceil_pow2_ue8m0(float raw_scale) {
    const uint32_t u = __builtin_bit_cast(uint32_t, raw_scale);
    if (u == 0u) return 0.0f;
    return __builtin_bit_cast(float, (u + 0x007FFFFFu) & 0x7F800000u);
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

// 1-instruction CDNA hardware exp2 (v_exp_f32: <=1 ULP on [-126,0], 0->1, -Inf->0)
__device__ __forceinline__ float hw_exp2(float x) {
    return __builtin_amdgcn_exp2f(x);
}

// Fast packed BF16x8 dot product: v_pk_fma_f32 on CDNA2/3, native v_dot2_f32_bf16 on CDNA4!
__device__ __forceinline__ Float2 unpack_bf16x2_f2(uint32_t u) {
    return Float2{bf16_lo_to_f32(u), bf16_hi_to_f32(u)};
}

__device__ __forceinline__ Float2 dot8_bf16_u4_pk(uint4 a, uint4 b, Float2 acc) {
#if defined(__gfx950__)
    float s0 = acc[0];
    float s1 = acc[1];
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s0) : "v"(a.x), "v"(b.x));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s1) : "v"(a.y), "v"(b.y));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s0) : "v"(a.z), "v"(b.z));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s1) : "v"(a.w), "v"(b.w));
    return Float2{s0, s1};
#else
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.x), unpack_bf16x2_f2(b.x), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.y), unpack_bf16x2_f2(b.y), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.z), unpack_bf16x2_f2(b.z), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.w), unpack_bf16x2_f2(b.w), acc);
    return acc;
#endif
}

// 1-cycle v_perm_b32 + v_pk_mul_f16(..., 256.0h) E4M3FN -> exact NORMAL FP16 unpack (6 VALU)!
// Promotes all 14 E4M3FN subnormals (+-1/512..+-7/512) into normal FP16 (>= 2^-9)
// so v_mfma_f32_16x16x16f16 and v_dot2_f32_f16 NEVER flush them to zero.
__device__ __forceinline__ Fp16x2 unpack2_fp8_to_fp16x2(uint32_t p2) {
    constexpr Fp16x2 kScale256 = {(_Float16)256.0f, (_Float16)256.0f};
    const uint32_t w   = __builtin_amdgcn_perm(0u, p2, 0x0C010C00u);
    const uint32_t raw = ((w & 0x00800080u) << 8) | ((w & 0x007F007Fu) << 7);
    return __builtin_bit_cast(Fp16x2, raw) * kScale256;
}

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

#if defined(__gfx942__)
// Branchless 3-op clear of -0.0 (0x80 -> 0x00) across 4 FP8 bytes for CDNA3 FNUZ MFMA safety.
__device__ __forceinline__ uint32_t sanitize_fp8_fnuz_u32(uint32_t w) {
    const uint32_t mag    = w & 0x7F7F7F7Fu;
    const uint32_t nz_mag = (mag + 0x7F7F7F7Fu) & 0x80808080u;
    return mag | (w & nz_mag);
}
#endif

// 4x4 byte & 4x4 BF16 register transposes for zero-scalar V LDS writes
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

// K-axis-order-invariant 16x16x32 MFMA pair helper (native x32 on CDNA4 gfx950, 2x 16x16x16 on CDNA2/3)
__device__ __forceinline__ Float4 mfma_bf16_k32_pair(
    Bf16x4 a0, Bf16x4 a1, Bf16x4 b0, Bf16x4 b1, Float4 acc
) {
#if defined(__gfx950__)
    const uint4 au = make_uint4(
        __builtin_bit_cast(uint2, a0).x, __builtin_bit_cast(uint2, a0).y,
        __builtin_bit_cast(uint2, a1).x, __builtin_bit_cast(uint2, a1).y);
    const uint4 bu = make_uint4(
        __builtin_bit_cast(uint2, b0).x, __builtin_bit_cast(uint2, b0).y,
        __builtin_bit_cast(uint2, b1).x, __builtin_bit_cast(uint2, b1).y);
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(
        __builtin_bit_cast(Bf16x8, au), __builtin_bit_cast(Bf16x8, bu), acc, 0, 0, 0);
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
    const Fp16x8 a8 = {a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]};
    const Fp16x8 b8 = {b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]};
    return __builtin_amdgcn_mfma_f32_16x16x32_f16(a8, b8, acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a0, b0, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16f16(a1, b1, acc, 0, 0, 0);
    return acc;
#endif
}

__device__ __forceinline__ float wave64_sum_dpp(float v) {
    return sybila::kernels::cdna_core::wave64_sum_dpp(v);
}

__device__ __forceinline__ float wave64_max_dpp(float v) {
    return sybila::kernels::cdna_core::wave64_max_dpp(v);
}

__device__ __forceinline__ float safe_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = hw_exp2(-x * kLog2E);
        return 1.0f / (1.0f + e);
    }
    const float e = hw_exp2(x * kLog2E);
    return e / (1.0f + e);
}

__device__ __forceinline__ float safe_silu_f32(float x) {
    return x * safe_sigmoid_f32(x);
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    const float x3    = x * x * x;
    const float inner = kSqrt2OverPi * fmaf(kGeluTanhCoeff, x3, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

// DPP-pack 4 consecutive FP8 bytes across lanes 4k..4k+3 and write 1 coalesced 4B word.
__device__ __forceinline__ void store_fp8_dpp_4b(uint8_t q_byte, int lane, uint8_t* __restrict__ dst) {
    const uint32_t b0  = uint32_t(q_byte);
    const uint32_t b01 = b0  | (uint32_t(__builtin_amdgcn_mov_dpp(int(b0),  0x0B1, 0xF, 0xF, true)) << 8);
    const uint32_t w32 = b01 | (uint32_t(__builtin_amdgcn_mov_dpp(int(b01), 0x04E, 0xF, 0xF, true)) << 16);
    if ((lane & 3) == 0) {
        reinterpret_cast<uint32_t*>(dst)[lane >> 2] = w32;
    }
}

// ============================================================================
// 1. Wave64 Fused QKV Bias + Optional QK-RMSNorm + RoPE + Paged KV Insert
//    1A. Fast ZERO-LDS Vectorized Register-Shuffle Kernel for HD in {64, 128, 256}:
//        - Contiguous uint2 (HD=256) / uint32 (HD=128) loads & stores
//        - Zero-LDS register/shuffle RoPE (interleaved AND NeoX rotate-half)
//        - DPP-packed 4B coalesced FP8 stores (zero 1-byte stores!)
//    1B. General LDS Fallback for arbitrary head_dim <= 512 / non-pow2 rotary_dim
// ============================================================================
template <int HD, bool HAS_BIAS, bool HAS_QKNORM, bool GEMMA_NORM, bool HAS_ROPE, bool INTERLEAVED, bool KV_FP8>
__global__ __launch_bounds__(64, 8)
void std_qkv_norm_rope_kv_insert_fast_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    int32_t                      qkv_stride,
    const uint16_t* __restrict__ qkv_bias_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ kv_slots,
    void*           __restrict__ k_cache_ptr,
    void*           __restrict__ v_cache_ptr,
    uint16_t*       __restrict__ q_out_bf16,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local,
    int32_t                      rotary_dim,
    float                        norm_eps
) {
    static_assert(HD == 64 || HD == 128 || HD == 256, "HD must be 64, 128, or 256");
    constexpr int VEC = HD / 64; // 1, 2, or 4 contiguous elements per lane
    [[maybe_unused]] constexpr int32_t kFp8RowBytes = HD + 4;

    const int tok  = int(blockIdx.x);
    const int bid  = int(blockIdx.y);
    const int lane = int(threadIdx.x); // 0..63
    [[maybe_unused]] const int d0 = lane * VEC;

    const uint16_t* row = qkv_bf16 + int64_t(tok) * qkv_stride;

    auto load_vec_bf16 = [&](const uint16_t* src, float out[VEC]) {
        if constexpr (VEC == 1) {
            out[0] = bf16_to_f32(src[lane]);
        } else if constexpr (VEC == 2) {
            const uint32_t p = reinterpret_cast<const uint32_t*>(src)[lane];
            out[0] = bf16_lo_to_f32(p);
            out[1] = bf16_hi_to_f32(p);
        } else {
            const uint2 p = reinterpret_cast<const uint2*>(src)[lane];
            out[0] = bf16_lo_to_f32(p.x);
            out[1] = bf16_hi_to_f32(p.x);
            out[2] = bf16_lo_to_f32(p.y);
            out[3] = bf16_hi_to_f32(p.y);
        }
    };

    auto store_vec_bf16 = [&](uint16_t* dst, const float in[VEC]) {
        if constexpr (VEC == 1) {
            const uint32_t lo = uint32_t(f32_to_bf16_rne(in[0]));
            const uint32_t hi = uint32_t(__builtin_amdgcn_mov_dpp(int(lo), 0x0B1, 0xF, 0xF, true));
            if ((lane & 1) == 0) {
                reinterpret_cast<uint32_t*>(dst)[lane >> 1] = lo | (hi << 16);
            }
        } else if constexpr (VEC == 2) {
            reinterpret_cast<uint32_t*>(dst)[lane] = f32x2_to_bf16x2_rne(in[0], in[1]);
        } else {
            reinterpret_cast<uint2*>(dst)[lane] = make_uint2(
                f32x2_to_bf16x2_rne(in[0], in[1]),
                f32x2_to_bf16x2_rne(in[2], in[3]));
        }
    };

    [[maybe_unused]] auto apply_rope_reg = [&]([[maybe_unused]] float v[VEC], [[maybe_unused]] const float* cs_row) {
        if constexpr (!HAS_ROPE) return;
        const int half = rotary_dim >> 1;
        if constexpr (INTERLEAVED) {
            if constexpr (VEC == 1) {
                const float partner = sybila::kernels::cdna_core::dpp_mov_f32<0x0B1>(v[0]);
                if (lane < rotary_dim) {
                    const int pair = lane >> 1;
                    const float c  = cs_row[pair];
                    const float s  = cs_row[half + pair];
                    v[0] = ((lane & 1) == 0) ? (v[0] * c - partner * s) : (v[0] * c + partner * s);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < VEC; j += 2) {
                    const int d = d0 + j;
                    if (d < rotary_dim) {
                        const int pair = d >> 1;
                        const float c  = cs_row[pair];
                        const float s  = cs_row[half + pair];
                        const float x0 = v[j];
                        const float x1 = v[j + 1];
                        v[j]     = x0 * c - x1 * s;
                        v[j + 1] = x1 * c + x0 * s;
                    }
                }
            }
        } else {
            // NeoX rotate-half: dispatcher guarantees half is power-of-2 >= VEC
            const int lane_xor = half / VEC;
            float part[VEC];
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                part[j] = __shfl_xor(v[j], lane_xor, 64);
            }
            if (d0 < rotary_dim) {
                const bool is_lo = (d0 < half);
                const int  ri0   = is_lo ? d0 : (d0 - half);
                #pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    const float c = cs_row[ri0 + j];
                    const float s = cs_row[half + ri0 + j];
                    v[j] = is_lo ? (v[j] * c - part[j] * s) : (v[j] * c + part[j] * s);
                }
            }
        }
    };

    [[maybe_unused]] auto store_vec_fp8 = [&](uint8_t* dst, const float vals[VEC], float scale, float inv_scale) {
        if constexpr (VEC == 1) {
            const uint8_t q0 = f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[0] * inv_scale, -448.0f), 448.0f));
            store_fp8_dpp_4b(q0, lane, dst);
        } else if constexpr (VEC == 2) {
            const uint32_t q0  = uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[0] * inv_scale, -448.0f), 448.0f)));
            const uint32_t q1  = uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[1] * inv_scale, -448.0f), 448.0f)));
            const uint32_t p16 = q0 | (q1 << 8);
            const uint32_t peer16 = uint32_t(__builtin_amdgcn_mov_dpp(int(p16), 0x0B1, 0xF, 0xF, true));
            if ((lane & 1) == 0) {
                reinterpret_cast<uint32_t*>(dst)[lane >> 1] = p16 | (peer16 << 16);
            }
        } else {
            const uint32_t q0 = uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[0] * inv_scale, -448.0f), 448.0f)));
            const uint32_t q1 = uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[1] * inv_scale, -448.0f), 448.0f)));
            const uint32_t q2 = uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[2] * inv_scale, -448.0f), 448.0f)));
            const uint32_t q3 = uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[3] * inv_scale, -448.0f), 448.0f)));
            reinterpret_cast<uint32_t*>(dst)[lane] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if (lane == 0) {
            *reinterpret_cast<float*>(dst + HD) = scale;
        }
    };

    // Branch A: Q head
    if (bid < q_heads_local) {
        const int hq       = bid;
        const int64_t col0 = int64_t(hq) * HD;
        float v[VEC];
        load_vec_bf16(row + col0, v);

        if constexpr (HAS_BIAS) {
            float b[VEC];
            load_vec_bf16(qkv_bias_bf16 + col0, b);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) v[j] = bf16_to_f32(f32_to_bf16_rne(v[j] + b[j]));
        }

        if constexpr (HAS_QKNORM) {
            float lsq = 0.0f;
            #pragma unroll
            for (int j = 0; j < VEC; ++j) lsq = fmaf(v[j], v[j], lsq);
            const float inv_rms = rsqrtf(wave64_sum_dpp(lsq) * (1.0f / float(HD)) + norm_eps);
            float w[VEC];
            load_vec_bf16(q_norm_w, w);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                const float wj = GEMMA_NORM ? (1.0f + w[j]) : w[j];
                v[j] = bf16_to_f32(f32_to_bf16_rne((v[j] * inv_rms) * wj));
            }
        }

        if constexpr (HAS_ROPE) {
            int64_t pos = positions[tok];
            if (pos < 0) pos = 0;
            apply_rope_reg(v, cos_sin + pos * rotary_dim);
        }

        store_vec_bf16(q_out_bf16 + (int64_t(tok) * q_heads_local + hq) * HD, v);
        return;
    }

    const int64_t slot = kv_slots[tok];
    if (slot < 0) return;

    const int64_t blk        = slot / kKvBlockSize;
    const int64_t off        = slot % kKvBlockSize;
    const int64_t k_col_base = int64_t(q_heads_local) * HD;

    // Branch B: K head
    if (bid < q_heads_local + kv_heads_local) {
        const int hkv      = bid - q_heads_local;
        const int64_t col0 = k_col_base + int64_t(hkv) * HD;
        float v[VEC];
        load_vec_bf16(row + col0, v);

        if constexpr (HAS_BIAS) {
            float b[VEC];
            load_vec_bf16(qkv_bias_bf16 + col0, b);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) v[j] = bf16_to_f32(f32_to_bf16_rne(v[j] + b[j]));
        }

        if constexpr (HAS_QKNORM) {
            float lsq = 0.0f;
            #pragma unroll
            for (int j = 0; j < VEC; ++j) lsq = fmaf(v[j], v[j], lsq);
            const float inv_rms = rsqrtf(wave64_sum_dpp(lsq) * (1.0f / float(HD)) + norm_eps);
            float w[VEC];
            load_vec_bf16(k_norm_w, w);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                const float wj = GEMMA_NORM ? (1.0f + w[j]) : w[j];
                v[j] = bf16_to_f32(f32_to_bf16_rne((v[j] * inv_rms) * wj));
            }
        }

        if constexpr (HAS_ROPE) {
            int64_t pos = positions[tok];
            if (pos < 0) pos = 0;
            apply_rope_reg(v, cos_sin + pos * rotary_dim);
        }

        const int64_t ptok = ((blk * kv_heads_local + hkv) * kKvBlockSize) + off;
        if constexpr (KV_FP8) {
            float lmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                v[j] = bf16_to_f32(f32_to_bf16_rne(v[j]));
                lmax = fmaxf(lmax, fabsf(v[j]));
            }
            const float amax      = wave64_max_dpp(lmax);
            const float scale     = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 0.0f;
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            store_vec_fp8(static_cast<uint8_t*>(k_cache_ptr) + ptok * kFp8RowBytes, v, scale, inv_scale);
        } else {
            store_vec_bf16(static_cast<uint16_t*>(k_cache_ptr) + ptok * HD, v);
        }
        return;
    }

    // Branch C: V head
    const int hkv       = bid - q_heads_local - kv_heads_local;
    const int64_t col0  = k_col_base + int64_t(kv_heads_local + hkv) * HD;
    const int64_t ptok  = ((blk * kv_heads_local + hkv) * kKvBlockSize) + off;

    if constexpr (KV_FP8) {
        float v[VEC];
        load_vec_bf16(row + col0, v);
        float lmax = 0.0f;
        if constexpr (HAS_BIAS) {
            float b[VEC];
            load_vec_bf16(qkv_bias_bf16 + col0, b);
            #pragma unroll
            for (int j = 0; j < VEC; ++j) {
                v[j] = bf16_to_f32(f32_to_bf16_rne(v[j] + b[j]));
                lmax = fmaxf(lmax, fabsf(v[j]));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < VEC; ++j) lmax = fmaxf(lmax, fabsf(v[j]));
        }
        const float amax      = wave64_max_dpp(lmax);
        const float scale     = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        store_vec_fp8(static_cast<uint8_t*>(v_cache_ptr) + ptok * kFp8RowBytes, v, scale, inv_scale);
    } else if constexpr (!HAS_BIAS) {
        // Direct vectorized copy (uint4 / uint2 / uint32)
        const uint16_t* src = row + col0;
        uint16_t* dst       = static_cast<uint16_t*>(v_cache_ptr) + ptok * HD;
        if constexpr (VEC == 4) {
            reinterpret_cast<uint2*>(dst)[lane] = reinterpret_cast<const uint2*>(src)[lane];
        } else if constexpr (VEC == 2) {
            reinterpret_cast<uint32_t*>(dst)[lane] = reinterpret_cast<const uint32_t*>(src)[lane];
        } else {
            if (lane < 32) {
                reinterpret_cast<uint32_t*>(dst)[lane] = reinterpret_cast<const uint32_t*>(src)[lane];
            }
        }
    } else {
        float v[VEC], b[VEC];
        load_vec_bf16(row + col0, v);
        load_vec_bf16(qkv_bias_bf16 + col0, b);
        #pragma unroll
        for (int j = 0; j < VEC; ++j) v[j] = v[j] + b[j];
        store_vec_bf16(static_cast<uint16_t*>(v_cache_ptr) + ptok * HD, v);
    }
}

template <bool HAS_BIAS, bool HAS_QKNORM, bool GEMMA_NORM, bool HAS_ROPE, bool INTERLEAVED, bool KV_FP8>
__global__ __launch_bounds__(64, 8)
void std_qkv_norm_rope_kv_insert_wave64_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    int32_t                      qkv_stride,
    const uint16_t* __restrict__ qkv_bias_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ kv_slots,
    void*           __restrict__ k_cache_ptr,
    void*           __restrict__ v_cache_ptr,
    uint16_t*       __restrict__ q_out_bf16,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local,
    int32_t                      head_dim,
    int32_t                      rotary_dim,
    float                        norm_eps
) {
    const int tok  = int(blockIdx.x);
    const int bid  = int(blockIdx.y);
    const int lane = int(threadIdx.x); // 0..63

    __shared__ float s_buf[512];

    const uint16_t* row = qkv_bf16 + int64_t(tok) * qkv_stride;

    // Branch A: Q head
    if (bid < q_heads_local) {
        const int hq       = bid;
        const int64_t col0 = int64_t(hq) * head_dim;
        const uint16_t* src = row + col0;

        float lsq = 0.0f;
        for (int d = lane; d < head_dim; d += 64) {
            float v = bf16_to_f32(src[d]);
            if constexpr (HAS_BIAS) {
                v = bf16_to_f32(f32_to_bf16_rne(v + bf16_to_f32(qkv_bias_bf16[col0 + d])));
            }
            s_buf[d] = v;
            if constexpr (HAS_QKNORM) lsq = fmaf(v, v, lsq);
        }

        if constexpr (HAS_QKNORM) {
            const float inv_rms = rsqrtf(wave64_sum_dpp(lsq) / float(head_dim) + norm_eps);
            for (int d = lane; d < head_dim; d += 64) {
                const float w = GEMMA_NORM ? (1.0f + bf16_to_f32(q_norm_w[d]))
                                           : bf16_to_f32(q_norm_w[d]);
                s_buf[d] = bf16_to_f32(f32_to_bf16_rne((s_buf[d] * inv_rms) * w));
            }
        }
        __syncthreads();

        const int half = rotary_dim >> 1;
        const float* cs_row = nullptr;
        if constexpr (HAS_ROPE) {
            int64_t pos = positions[tok];
            if (pos < 0) pos = 0;
            cs_row = cos_sin + pos * rotary_dim;
        }

        uint16_t* q_dst = q_out_bf16 + (int64_t(tok) * q_heads_local + hq) * head_dim;
        for (int d = lane; d < head_dim; d += 64) {
            float out_v = s_buf[d];
            if constexpr (HAS_ROPE) {
                if (d < rotary_dim) {
                    if constexpr (INTERLEAVED) {
                        const int pair      = d >> 1;
                        const float c       = cs_row[pair];
                        const float s       = cs_row[half + pair];
                        const float partner = s_buf[d ^ 1];
                        out_v = ((d & 1) == 0) ? (out_v * c - partner * s) : (out_v * c + partner * s);
                    } else {
                        const int ri        = (d < half) ? d : (d - half);
                        const float c       = cs_row[ri];
                        const float s       = cs_row[half + ri];
                        const float partner = (d < half) ? s_buf[d + half] : s_buf[d - half];
                        out_v = (d < half) ? (out_v * c - partner * s) : (out_v * c + partner * s);
                    }
                }
            }
            q_dst[d] = f32_to_bf16_rne(out_v);
        }
        return;
    }

    const int64_t slot = kv_slots[tok];
    if (slot < 0) return;

    const int64_t blk        = slot / kKvBlockSize;
    const int64_t off        = slot % kKvBlockSize;
    const int64_t k_col_base = int64_t(q_heads_local) * head_dim;

    // Branch B: K head
    if (bid < q_heads_local + kv_heads_local) {
        const int hkv      = bid - q_heads_local;
        const int64_t col0 = k_col_base + int64_t(hkv) * head_dim;
        const uint16_t* src = row + col0;

        float lsq = 0.0f;
        for (int d = lane; d < head_dim; d += 64) {
            float v = bf16_to_f32(src[d]);
            if constexpr (HAS_BIAS) {
                v = bf16_to_f32(f32_to_bf16_rne(v + bf16_to_f32(qkv_bias_bf16[col0 + d])));
            }
            s_buf[d] = v;
            if constexpr (HAS_QKNORM) lsq = fmaf(v, v, lsq);
        }

        if constexpr (HAS_QKNORM) {
            const float inv_rms = rsqrtf(wave64_sum_dpp(lsq) / float(head_dim) + norm_eps);
            for (int d = lane; d < head_dim; d += 64) {
                const float w = GEMMA_NORM ? (1.0f + bf16_to_f32(k_norm_w[d]))
                                           : bf16_to_f32(k_norm_w[d]);
                s_buf[d] = bf16_to_f32(f32_to_bf16_rne((s_buf[d] * inv_rms) * w));
            }
        }
        __syncthreads();

        const int half = rotary_dim >> 1;
        const float* cs_row = nullptr;
        if constexpr (HAS_ROPE) {
            int64_t pos = positions[tok];
            if (pos < 0) pos = 0;
            cs_row = cos_sin + pos * rotary_dim;
        }

        const int64_t ptok = ((blk * kv_heads_local + hkv) * kKvBlockSize) + off;
        if constexpr (KV_FP8) {
            float local_max = 0.0f;
            float vals[8];
            int cnt = 0;
            for (int d = lane; d < head_dim; d += 64) {
                float v = s_buf[d];
                if constexpr (HAS_ROPE) {
                    if (d < rotary_dim) {
                        if constexpr (INTERLEAVED) {
                            const int pair      = d >> 1;
                            const float c       = cs_row[pair];
                            const float s       = cs_row[half + pair];
                            const float partner = s_buf[d ^ 1];
                            v = ((d & 1) == 0) ? (v * c - partner * s) : (v * c + partner * s);
                        } else {
                            const int ri        = (d < half) ? d : (d - half);
                            const float c       = cs_row[ri];
                            const float s       = cs_row[half + ri];
                            const float partner = (d < half) ? s_buf[d + half] : s_buf[d - half];
                            v = (d < half) ? (v * c - partner * s) : (v * c + partner * s);
                        }
                    }
                }
                v = bf16_to_f32(f32_to_bf16_rne(v));
                vals[cnt++] = v;
                local_max = fmaxf(local_max, fabsf(v));
            }
            const float amax      = wave64_max_dpp(local_max);
            const float scale     = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 0.0f;
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            uint8_t* dst = static_cast<uint8_t*>(k_cache_ptr) + ptok * kv_fp8_row_bytes(head_dim);
            const bool aligned4 = ((head_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u);
            int idx = 0;
            for (int base = 0; base < head_dim; base += 64) {
                const int d = base + lane;
                const uint8_t qb = (d < head_dim)
                    ? f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[idx++] * inv_scale, -448.0f), 448.0f))
                    : 0u;
                if (aligned4 && (base + 64 <= head_dim || (d & ~3) + 4 <= head_dim)) {
                    const uint32_t b0  = uint32_t(qb);
                    const uint32_t b01 = b0  | (uint32_t(__builtin_amdgcn_mov_dpp(int(b0),  0x0B1, 0xF, 0xF, true)) << 8);
                    const uint32_t w32 = b01 | (uint32_t(__builtin_amdgcn_mov_dpp(int(b01), 0x04E, 0xF, 0xF, true)) << 16);
                    if ((lane & 3) == 0 && d < head_dim) {
                        reinterpret_cast<uint32_t*>(dst + base)[lane >> 2] = w32;
                    }
                } else if (d < head_dim) {
                    dst[d] = qb;
                }
            }
            if (lane == 0) {
                *reinterpret_cast<float*>(dst + kv_fp8_scale_off(head_dim)) = scale;
            }
        } else {
            uint16_t* dst = static_cast<uint16_t*>(k_cache_ptr) + ptok * head_dim;
            for (int d = lane; d < head_dim; d += 64) {
                float v = s_buf[d];
                if constexpr (HAS_ROPE) {
                    if (d < rotary_dim) {
                        if constexpr (INTERLEAVED) {
                            const int pair      = d >> 1;
                            const float c       = cs_row[pair];
                            const float s       = cs_row[half + pair];
                            const float partner = s_buf[d ^ 1];
                            v = ((d & 1) == 0) ? (v * c - partner * s) : (v * c + partner * s);
                        } else {
                            const int ri        = (d < half) ? d : (d - half);
                            const float c       = cs_row[ri];
                            const float s       = cs_row[half + ri];
                            const float partner = (d < half) ? s_buf[d + half] : s_buf[d - half];
                            v = (d < half) ? (v * c - partner * s) : (v * c + partner * s);
                        }
                    }
                }
                dst[d] = f32_to_bf16_rne(v);
            }
        }
        return;
    }

    // Branch C: V head
    const int hkv       = bid - q_heads_local - kv_heads_local;
    const int64_t col0  = k_col_base + int64_t(kv_heads_local + hkv) * head_dim;
    const uint16_t* src = row + col0;
    const int64_t ptok  = ((blk * kv_heads_local + hkv) * kKvBlockSize) + off;

    if constexpr (KV_FP8) {
        float local_max = 0.0f;
        float vals[8];
        int cnt = 0;
        for (int d = lane; d < head_dim; d += 64) {
            float v = bf16_to_f32(src[d]);
            if constexpr (HAS_BIAS) {
                v = bf16_to_f32(f32_to_bf16_rne(v + bf16_to_f32(qkv_bias_bf16[col0 + d])));
            }
            vals[cnt++] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
        const float amax      = wave64_max_dpp(local_max);
        const float scale     = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        uint8_t* dst = static_cast<uint8_t*>(v_cache_ptr) + ptok * kv_fp8_row_bytes(head_dim);
        const bool aligned4 = ((head_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u);
        int idx = 0;
        for (int base = 0; base < head_dim; base += 64) {
            const int d = base + lane;
            const uint8_t qb = (d < head_dim)
                ? f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[idx++] * inv_scale, -448.0f), 448.0f))
                : 0u;
            if (aligned4 && (base + 64 <= head_dim || (d & ~3) + 4 <= head_dim)) {
                const uint32_t b0  = uint32_t(qb);
                const uint32_t b01 = b0  | (uint32_t(__builtin_amdgcn_mov_dpp(int(b0),  0x0B1, 0xF, 0xF, true)) << 8);
                const uint32_t w32 = b01 | (uint32_t(__builtin_amdgcn_mov_dpp(int(b01), 0x04E, 0xF, 0xF, true)) << 16);
                if ((lane & 3) == 0 && d < head_dim) {
                    reinterpret_cast<uint32_t*>(dst + base)[lane >> 2] = w32;
                }
            } else if (d < head_dim) {
                dst[d] = qb;
            }
        }
        if (lane == 0) {
            *reinterpret_cast<float*>(dst + kv_fp8_scale_off(head_dim)) = scale;
        }
    } else {
        uint16_t* dst = static_cast<uint16_t*>(v_cache_ptr) + ptok * head_dim;
        for (int d = lane; d < head_dim; d += 64) {
            if constexpr (HAS_BIAS) {
                const float v = bf16_to_f32(src[d]) + bf16_to_f32(qkv_bias_bf16[col0 + d]);
                dst[d] = f32_to_bf16_rne(v);
            } else {
                dst[d] = src[d];
            }
        }
    }
}

// ============================================================================
// 2. CDNA Wave64 FlashDecoding Paged GQA Decode:
//    - Single-launch splits==1 fastpath (fuses O/l + BF16 RNE, skips Stage-2!)
//    - Streaming NT_KV (slc=1) on paged KV loads for B <= 4 (zero L2 weight thrash!)
//    - 2-stage software-pipelined K-then-V prefetch overlapping global_load w/ compute
//    - Wave-uniform online softmax via 1-cycle hw_exp2 (v_exp_f32) -> 2x fewer exp2 & V-FMA!
//    - 4/8-Wave In-LDS Merge (<= 16.5 KiB LDS), GQA Head Sharing HQ=1/2/4/8
//    - 1-cycle FP8->FP16 v_perm_b32 + v_pk_mul_f16(..., 256.0h) + v_dot2_f32_f16!
//    - 1-cycle DPP reductions, Specialized HD=64/128/256, 0 VGPR spills!
// ============================================================================
template <int HD, int HQ, int NWAVES, bool SINGLE_PASS, bool KV_FP8, bool HAS_SOFTCAP, bool NT_KV>
__global__ __launch_bounds__(NWAVES * 64, (NWAVES == 8 ? 1 : 2))
void std_paged_gqa_decode_cdna_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void*     __restrict__ k_cache_ptr,
    const void*     __restrict__ v_cache_ptr,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const int32_t*  __restrict__ token_to_req_slot,
    const int64_t*  __restrict__ positions,
    float*          __restrict__ split_m,
    float*          __restrict__ split_l,
    float*          __restrict__ split_o,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local,
    int32_t                      num_splits,
    int32_t                      groups_per_kv,
    float                        attn_scale,
    float                        softcap,
    float                        inv_softcap,
    int32_t                      window_size
) {
    static_assert(HD == 64 || HD == 128 || HD == 256, "Specialized HD must be 64, 128, or 256");
    constexpr int VEC   = HD / 64; // 1, 2, or 4 elems/lane
    constexpr int kPipe = 2;       // 2-token double-buffered software pipeline

    const int tok  = int(blockIdx.x);
    const int grp  = int(blockIdx.y);
    const int sp   = SINGLE_PASS ? 0 : int(blockIdx.z);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int hkv       = grp / groups_per_kv;
    const int sub_grp   = grp - hkv * groups_per_kv;
    const int gqa_ratio = q_heads_local / kv_heads_local;
    const int h_local0  = sub_grp * HQ;
    const int hq0       = hkv * gqa_ratio + h_local0;

    const int32_t  req_slot   = token_to_req_slot[tok];
    const int64_t  max_pos    = positions[tok];
    const int64_t  max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    const int64_t  j_upper    = (req_slot >= 0 && max_pos >= 0)
        ? ((max_pos < max_pos_bt) ? (max_pos + 1) : max_pos_bt)
        : 0LL;
    int64_t j_lower = (window_size > 0 && max_pos >= window_size)
        ? (max_pos - int64_t(window_size) + 1LL)
        : 0LL;
    if (j_lower > j_upper) j_lower = j_upper;

    const int64_t span_len    = j_upper - j_lower;
    const int64_t total_waves = int64_t(SINGLE_PASS ? 1 : num_splits) * NWAVES;
    const int64_t w_chunk     = (span_len + total_waves - 1) / total_waves;
    const int64_t w_idx       = int64_t(sp) * NWAVES + wave;
    const int64_t j_start     = j_lower + w_idx * w_chunk;
    const int64_t j_end       = (j_start + w_chunk < j_upper) ? (j_start + w_chunk) : j_upper;

    const int32_t* bt_row = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const float q_mul     = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2E);

    // FP16 Q pairs for FP8 KV fdot2 (VEC>=2), FP32 Q otherwise
    constexpr bool kUseFp8Dot2 = KV_FP8 && (VEC >= 2);
    [[maybe_unused]] Fp16x2 qe[kUseFp8Dot2 ? HQ : 1];
    [[maybe_unused]] Fp16x2 qo[(kUseFp8Dot2 && VEC == 4) ? HQ : 1];
    [[maybe_unused]] float  qsc[kUseFp8Dot2 ? HQ : 1];
    [[maybe_unused]] float  qf[kUseFp8Dot2 ? 1 : HQ][kUseFp8Dot2 ? 1 : VEC];

    float acc[HQ][VEC];
    float m_max[HQ], l_sum[HQ];
    constexpr float kNegInf = -__builtin_inff();

    #pragma unroll
    for (int h = 0; h < HQ; ++h) {
        m_max[h] = kNegInf;
        l_sum[h] = 0.0f;
        #pragma unroll
        for (int v = 0; v < VEC; ++v) acc[h][v] = 0.0f;
    }

    if (j_start < j_end) {
        #pragma unroll
        for (int h = 0; h < HQ; ++h) {
            const int hq = hq0 + h;
            const bool valid_h = (h_local0 + h < gqa_ratio && hq < q_heads_local);
            const uint16_t* q_row = valid_h ? (q_bf16 + (int64_t(tok) * q_heads_local + hq) * HD) : nullptr;
            if constexpr (kUseFp8Dot2) {
                if constexpr (VEC == 2) {
                    const uint32_t q2 = valid_h ? reinterpret_cast<const uint32_t*>(q_row)[lane] : 0u;
                    const float r0 = bf16_lo_to_f32(q2);
                    const float r1 = bf16_hi_to_f32(q2);
                    const float am = wave64_max_dpp(fmaxf(fabsf(r0), fabsf(r1)));
                    const float qs = (am > 0.0f && isfinite(am)) ? ceil_pow2_ue8m0(am) : 1.0f;
                    const float inv = 1.0f / qs;
                    qe[h]  = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(r0 * inv, r1 * inv));
                    qsc[h] = qs * q_mul;
                } else {
                    const uint2 q4 = valid_h ? reinterpret_cast<const uint2*>(q_row)[lane] : make_uint2(0u, 0u);
                    const float r0 = bf16_lo_to_f32(q4.x);
                    const float r1 = bf16_hi_to_f32(q4.x);
                    const float r2 = bf16_lo_to_f32(q4.y);
                    const float r3 = bf16_hi_to_f32(q4.y);
                    const float am = wave64_max_dpp(fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
                    const float qs = (am > 0.0f && isfinite(am)) ? ceil_pow2_ue8m0(am) : 1.0f;
                    const float inv = 1.0f / qs;
                    // Even/odd order {r0, r2} and {r1, r3} matches unpack4_fp8_raw_evenodd!
                    qe[h]  = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(r0 * inv, r2 * inv));
                    qo[h]  = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_cvt_pkrtz(r1 * inv, r3 * inv));
                    qsc[h] = qs * q_mul;
                }
            } else {
                if constexpr (VEC == 1) {
                    qf[h][0] = valid_h ? (bf16_to_f32(q_row[lane]) * q_mul) : 0.0f;
                } else if constexpr (VEC == 2) {
                    const uint32_t q2 = valid_h ? reinterpret_cast<const uint32_t*>(q_row)[lane] : 0u;
                    qf[h][0] = bf16_lo_to_f32(q2) * q_mul;
                    qf[h][1] = bf16_hi_to_f32(q2) * q_mul;
                } else {
                    const uint2 q4 = valid_h ? reinterpret_cast<const uint2*>(q_row)[lane] : make_uint2(0u, 0u);
                    qf[h][0] = bf16_lo_to_f32(q4.x) * q_mul;
                    qf[h][1] = bf16_hi_to_f32(q4.x) * q_mul;
                    qf[h][2] = bf16_lo_to_f32(q4.y) * q_mul;
                    qf[h][3] = bf16_hi_to_f32(q4.y) * q_mul;
                }
            }
        }
    }

    [[maybe_unused]] constexpr int32_t kFp8RowBytes = HD + 4; // 68, 132, or 260
    [[maybe_unused]] const uint8_t*  k_u8  = static_cast<const uint8_t*>(k_cache_ptr);
    [[maybe_unused]] const uint8_t*  v_u8  = static_cast<const uint8_t*>(v_cache_ptr);
    [[maybe_unused]] const uint16_t* k_u16 = static_cast<const uint16_t*>(k_cache_ptr);
    [[maybe_unused]] const uint16_t* v_u16 = static_cast<const uint16_t*>(v_cache_ptr);

    for (int64_t j_blk = j_start; j_blk < j_end; j_blk += 64) {
        const int32_t cnt = (j_end - j_blk < 64) ? int32_t(j_end - j_blk) : 64;
        int64_t my_ptok = -1;
        if (lane < cnt) {
            const int64_t pos_kv = j_blk + lane;
            const int64_t lblk   = pos_kv >> 6;
            if (lblk < bt_stride) {
                const int32_t pblk = bt_row[lblk];
                if (pblk >= 0) {
                    my_ptok = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (pos_kv & 63);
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
                    const int kl = __builtin_ctzll(vmask);
                    vmask &= (vmask - 1ULL);
                    lanes_out[u] = kl;
                    n_u = u + 1;
                } else {
                    lanes_out[u] = -1;
                }
            }
            return n_u;
        };

        auto read_pt = [&](int kl) -> int64_t {
            return int64_t(
                uint64_t(__builtin_amdgcn_readlane(int(my_lo), kl)) |
                (uint64_t(__builtin_amdgcn_readlane(int(my_hi), kl)) << 32));
        };

        if constexpr (KV_FP8) {
            auto load_fp8 = [&](const int lanes_u[kPipe], int n_u,
                                uint32_t kp[kPipe], uint32_t vp[kPipe],
                                float ksc[kPipe], float vsc[kPipe]) {
                int64_t pts[kPipe];
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_u) {
                        const int64_t pt  = read_pt(lanes_u[u]);
                        pts[u]            = pt;
                        const uint8_t* kr = k_u8 + pt * kFp8RowBytes;
                        ksc[u]            = *reinterpret_cast<const float*>(kr + HD);
                        if constexpr (VEC == 1) {
                            kp[u] = uint32_t(sybila::kernels::cdna_core::load_opt<NT_KV>(kr + lane));
                        } else if constexpr (VEC == 2) {
                            kp[u] = uint32_t(sybila::kernels::cdna_core::load_opt<NT_KV>(
                                reinterpret_cast<const uint16_t*>(kr) + lane));
                        } else {
                            kp[u] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                reinterpret_cast<const uint32_t*>(kr) + lane);
                        }
                    }
                }
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u < n_u) {
                        const uint8_t* vr = v_u8 + pts[u] * kFp8RowBytes;
                        vsc[u]            = *reinterpret_cast<const float*>(vr + HD);
                        if constexpr (VEC == 1) {
                            vp[u] = uint32_t(sybila::kernels::cdna_core::load_opt<NT_KV>(vr + lane));
                        } else if constexpr (VEC == 2) {
                            vp[u] = uint32_t(sybila::kernels::cdna_core::load_opt<NT_KV>(
                                reinterpret_cast<const uint16_t*>(vr) + lane));
                        } else {
                            vp[u] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                reinterpret_cast<const uint32_t*>(vr) + lane);
                        }
                    }
                }
            };

            int lanes_cur[kPipe];
            int n_cur = pop_batch(lanes_cur);
            uint32_t kp_c[kPipe], vp_c[kPipe];
            float    ksc_c[kPipe], vsc_c[kPipe];
            load_fp8(lanes_cur, n_cur, kp_c, vp_c, ksc_c, vsc_c);

            while (n_cur > 0) {
                int lanes_nxt[kPipe];
                const int n_nxt = pop_batch(lanes_nxt);
                uint32_t kp_n[kPipe], vp_n[kPipe];
                float    ksc_n[kPipe], vsc_n[kPipe];
                if (n_nxt > 0) {
                    load_fp8(lanes_nxt, n_nxt, kp_n, vp_n, ksc_n, vsc_n);
                }

                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    if (u >= n_cur) break;
                    if constexpr (VEC == 1) {
                        const Fp16x2 kv_h2 = unpack2_fp8_to_fp16x2(kp_c[u] | (vp_c[u] << 8));
                        const float kf0 = float(kv_h2[0]) * ksc_c[u];
                        const float vf0 = float(kv_h2[1]) * vsc_c[u];
                        #pragma unroll
                        for (int h = 0; h < HQ; ++h) {
                            float qk = wave64_sum_dpp(qf[h][0] * kf0);
                            if constexpr (HAS_SOFTCAP) qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;
                            if (isfinite(qk)) {
                                if (qk > m_max[h]) {
                                    const float al = (m_max[h] == kNegInf) ? 0.0f : hw_exp2(m_max[h] - qk);
                                    l_sum[h]  = fmaf(l_sum[h], al, 1.0f);
                                    acc[h][0] = fmaf(acc[h][0], al, vf0);
                                    m_max[h]  = qk;
                                } else {
                                    const float p = hw_exp2(qk - m_max[h]);
                                    l_sum[h] += p;
                                    acc[h][0] = fmaf(p, vf0, acc[h][0]);
                                }
                            }
                        }
                    } else if constexpr (VEC == 2) {
                        const Fp16x2 kh = unpack2_fp8_to_fp16x2(kp_c[u]);
                        const Fp16x2 vh = unpack2_fp8_to_fp16x2(vp_c[u]);
                        const float vf0 = float(vh[0]) * vsc_c[u];
                        const float vf1 = float(vh[1]) * vsc_c[u];
                        #pragma unroll
                        for (int h = 0; h < HQ; ++h) {
                            const float dot = __builtin_amdgcn_fdot2(qe[h], kh, 0.0f, false);
                            float qk = wave64_sum_dpp(dot) * (ksc_c[u] * qsc[h]);
                            if constexpr (HAS_SOFTCAP) qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;
                            if (isfinite(qk)) {
                                if (qk > m_max[h]) {
                                    const float al = (m_max[h] == kNegInf) ? 0.0f : hw_exp2(m_max[h] - qk);
                                    l_sum[h]  = fmaf(l_sum[h], al, 1.0f);
                                    acc[h][0] = fmaf(acc[h][0], al, vf0);
                                    acc[h][1] = fmaf(acc[h][1], al, vf1);
                                    m_max[h]  = qk;
                                } else {
                                    const float p = hw_exp2(qk - m_max[h]);
                                    l_sum[h] += p;
                                    acc[h][0] = fmaf(p, vf0, acc[h][0]);
                                    acc[h][1] = fmaf(p, vf1, acc[h][1]);
                                }
                            }
                        }
                    } else {
                        Fp16x2 ke, ko, ve, vo;
                        unpack4_fp8_raw_evenodd(kp_c[u], ke, ko);
                        unpack4_fp8_raw_evenodd(vp_c[u], ve, vo);
                        const float vf0 = float(ve[0]) * vsc_c[u];
                        const float vf1 = float(vo[0]) * vsc_c[u];
                        const float vf2 = float(ve[1]) * vsc_c[u];
                        const float vf3 = float(vo[1]) * vsc_c[u];
                        #pragma unroll
                        for (int h = 0; h < HQ; ++h) {
                            float dot = __builtin_amdgcn_fdot2(qe[h], ke, 0.0f, false);
                            dot       = __builtin_amdgcn_fdot2(qo[h], ko, dot, false);
                            float qk  = wave64_sum_dpp(dot) * (ksc_c[u] * qsc[h]);
                            if constexpr (HAS_SOFTCAP) qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;
                            if (isfinite(qk)) {
                                if (qk > m_max[h]) {
                                    const float al = (m_max[h] == kNegInf) ? 0.0f : hw_exp2(m_max[h] - qk);
                                    l_sum[h]  = fmaf(l_sum[h], al, 1.0f);
                                    acc[h][0] = fmaf(acc[h][0], al, vf0);
                                    acc[h][1] = fmaf(acc[h][1], al, vf1);
                                    acc[h][2] = fmaf(acc[h][2], al, vf2);
                                    acc[h][3] = fmaf(acc[h][3], al, vf3);
                                    m_max[h]  = qk;
                                } else {
                                    const float p = hw_exp2(qk - m_max[h]);
                                    l_sum[h] += p;
                                    acc[h][0] = fmaf(p, vf0, acc[h][0]);
                                    acc[h][1] = fmaf(p, vf1, acc[h][1]);
                                    acc[h][2] = fmaf(p, vf2, acc[h][2]);
                                    acc[h][3] = fmaf(p, vf3, acc[h][3]);
                                }
                            }
                        }
                    }
                }

                n_cur = n_nxt;
                if (n_nxt == 0) break;
                #pragma unroll
                for (int u = 0; u < kPipe; ++u) {
                    kp_c[u]  = kp_n[u];
                    vp_c[u]  = vp_n[u];
                    ksc_c[u] = ksc_n[u];
                    vsc_c[u] = vsc_n[u];
                }
            }
        } else {
            // BF16 KV with 2-stage software-pipelined K-then-V streaming prefetch
            if constexpr (VEC == 1) {
                auto load_bf1 = [&](const int lanes_u[kPipe], int n_u, uint16_t kr[kPipe], uint16_t vr[kPipe]) {
                    int64_t pts[kPipe];
                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) {
                        if (u < n_u) {
                            pts[u] = read_pt(lanes_u[u]);
                            kr[u]  = sybila::kernels::cdna_core::load_opt<NT_KV>(k_u16 + pts[u] * HD + lane);
                        }
                    }
                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) {
                        if (u < n_u) {
                            vr[u] = sybila::kernels::cdna_core::load_opt<NT_KV>(v_u16 + pts[u] * HD + lane);
                        }
                    }
                };
                int lanes_cur[kPipe];
                int n_cur = pop_batch(lanes_cur);
                uint16_t kr_c[kPipe], vr_c[kPipe];
                load_bf1(lanes_cur, n_cur, kr_c, vr_c);
                while (n_cur > 0) {
                    int lanes_nxt[kPipe];
                    const int n_nxt = pop_batch(lanes_nxt);
                    uint16_t kr_n[kPipe], vr_n[kPipe];
                    if (n_nxt > 0) load_bf1(lanes_nxt, n_nxt, kr_n, vr_n);

                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) {
                        if (u >= n_cur) break;
                        const float kf0 = bf16_to_f32(kr_c[u]);
                        const float vf0 = bf16_to_f32(vr_c[u]);
                        #pragma unroll
                        for (int h = 0; h < HQ; ++h) {
                            float qk = wave64_sum_dpp(qf[h][0] * kf0);
                            if constexpr (HAS_SOFTCAP) qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;
                            if (isfinite(qk)) {
                                if (qk > m_max[h]) {
                                    const float al = (m_max[h] == kNegInf) ? 0.0f : hw_exp2(m_max[h] - qk);
                                    l_sum[h]  = fmaf(l_sum[h], al, 1.0f);
                                    acc[h][0] = fmaf(acc[h][0], al, vf0);
                                    m_max[h]  = qk;
                                } else {
                                    const float p = hw_exp2(qk - m_max[h]);
                                    l_sum[h] += p;
                                    acc[h][0] = fmaf(p, vf0, acc[h][0]);
                                }
                            }
                        }
                    }
                    n_cur = n_nxt;
                    if (n_nxt == 0) break;
                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) { kr_c[u] = kr_n[u]; vr_c[u] = vr_n[u]; }
                }
            } else if constexpr (VEC == 2) {
                auto load_bf2 = [&](const int lanes_u[kPipe], int n_u, uint32_t kr[kPipe], uint32_t vr[kPipe]) {
                    int64_t pts[kPipe];
                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) {
                        if (u < n_u) {
                            pts[u] = read_pt(lanes_u[u]);
                            kr[u]  = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                reinterpret_cast<const uint32_t*>(k_u16 + pts[u] * HD) + lane);
                        }
                    }
                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) {
                        if (u < n_u) {
                            vr[u] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                reinterpret_cast<const uint32_t*>(v_u16 + pts[u] * HD) + lane);
                        }
                    }
                };
                int lanes_cur[kPipe];
                int n_cur = pop_batch(lanes_cur);
                uint32_t kr_c[kPipe], vr_c[kPipe];
                load_bf2(lanes_cur, n_cur, kr_c, vr_c);
                while (n_cur > 0) {
                    int lanes_nxt[kPipe];
                    const int n_nxt = pop_batch(lanes_nxt);
                    uint32_t kr_n[kPipe], vr_n[kPipe];
                    if (n_nxt > 0) load_bf2(lanes_nxt, n_nxt, kr_n, vr_n);

                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) {
                        if (u >= n_cur) break;
                        const float kf0 = bf16_lo_to_f32(kr_c[u]), kf1 = bf16_hi_to_f32(kr_c[u]);
                        const float vf0 = bf16_lo_to_f32(vr_c[u]), vf1 = bf16_hi_to_f32(vr_c[u]);
                        #pragma unroll
                        for (int h = 0; h < HQ; ++h) {
                            float qk = wave64_sum_dpp(fmaf(qf[h][1], kf1, qf[h][0] * kf0));
                            if constexpr (HAS_SOFTCAP) qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;
                            if (isfinite(qk)) {
                                if (qk > m_max[h]) {
                                    const float al = (m_max[h] == kNegInf) ? 0.0f : hw_exp2(m_max[h] - qk);
                                    l_sum[h]  = fmaf(l_sum[h], al, 1.0f);
                                    acc[h][0] = fmaf(acc[h][0], al, vf0);
                                    acc[h][1] = fmaf(acc[h][1], al, vf1);
                                    m_max[h]  = qk;
                                } else {
                                    const float p = hw_exp2(qk - m_max[h]);
                                    l_sum[h] += p;
                                    acc[h][0] = fmaf(p, vf0, acc[h][0]);
                                    acc[h][1] = fmaf(p, vf1, acc[h][1]);
                                }
                            }
                        }
                    }
                    n_cur = n_nxt;
                    if (n_nxt == 0) break;
                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) { kr_c[u] = kr_n[u]; vr_c[u] = vr_n[u]; }
                }
            } else {
                auto load_bf4 = [&](const int lanes_u[kPipe], int n_u, uint2 kr[kPipe], uint2 vr[kPipe]) {
                    int64_t pts[kPipe];
                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) {
                        if (u < n_u) {
                            pts[u] = read_pt(lanes_u[u]);
                            kr[u]  = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                reinterpret_cast<const uint2*>(k_u16 + pts[u] * HD) + lane);
                        }
                    }
                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) {
                        if (u < n_u) {
                            vr[u] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                reinterpret_cast<const uint2*>(v_u16 + pts[u] * HD) + lane);
                        }
                    }
                };
                int lanes_cur[kPipe];
                int n_cur = pop_batch(lanes_cur);
                uint2 kr_c[kPipe], vr_c[kPipe];
                load_bf4(lanes_cur, n_cur, kr_c, vr_c);
                while (n_cur > 0) {
                    int lanes_nxt[kPipe];
                    const int n_nxt = pop_batch(lanes_nxt);
                    uint2 kr_n[kPipe], vr_n[kPipe];
                    if (n_nxt > 0) load_bf4(lanes_nxt, n_nxt, kr_n, vr_n);

                    #pragma unroll
                    for (int u = 0; u < kPipe; ++u) {
                        if (u >= n_cur) break;
                        const float kf0 = bf16_lo_to_f32(kr_c[u].x), kf1 = bf16_hi_to_f32(kr_c[u].x);
                        const float kf2 = bf16_lo_to_f32(kr_c[u].y), kf3 = bf16_hi_to_f32(kr_c[u].y);
                        const float vf0 = bf16_lo_to_f32(vr_c[u].x), vf1 = bf16_hi_to_f32(vr_c[u].x);
                        const float vf2 = bf16_lo_to_f32(vr_c[u].y), vf3 = bf16_hi_to_f32(vr_c[u].y);
                        #pragma unroll
                        for (int h = 0; h < HQ; ++h) {
                            float qk = wave64_sum_dpp(fmaf(qf[h][0], kf0, fmaf(qf[h][1], kf1, fmaf(qf[h][2], kf2, qf[h][3] * kf3))));
                            if constexpr (HAS_SOFTCAP) qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;
                            if (isfinite(qk)) {
                                if (qk > m_max[h]) {
                                    const float al = (m_max[h] == kNegInf) ? 0.0f : hw_exp2(m_max[h] - qk);
                                    l_sum[h]  = fmaf(l_sum[h], al, 1.0f);
                                    acc[h][0] = fmaf(acc[h][0], al, vf0);
                                    acc[h][1] = fmaf(acc[h][1], al, vf1);
                                    acc[h][2] = fmaf(acc[h][2], al, vf2);
                                    acc[h][3] = fmaf(acc[h][3], al, vf3);
                                    m_max[h]  = qk;
                                } else {
                                    const float p = hw_exp2(qk - m_max[h]);
                                    l_sum[h] += p;
                                    acc[h][0] = fmaf(p, vf0, acc[h][0]);
                                    acc[h][1] = fmaf(p, vf1, acc[h][1]);
                                    acc[h][2] = fmaf(p, vf2, acc[h][2]);
                                    acc[h][3] = fmaf(p, vf3, acc[h][3]);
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
    }

    // Batched in-LDS wave merge (<= 16.5 KiB LDS for ALL HD/HQ/NWAVES, parallel across waves!)
    constexpr int kMaxB       = (NWAVES == 8 && HD == 256) ? 2 : 4;
    constexpr int kMergeBatch = (HQ < kMaxB) ? HQ : kMaxB;
    __shared__ float s_m[kMergeBatch][NWAVES];
    __shared__ float s_l[kMergeBatch][NWAVES];
    __shared__ float s_o[kMergeBatch][NWAVES][HD];

    #pragma unroll
    for (int hb = 0; hb < HQ; hb += kMergeBatch) {
        #pragma unroll
        for (int hi = 0; hi < kMergeBatch; ++hi) {
            const int h = hb + hi;
            if (h < HQ) {
                if (lane == 0) {
                    s_m[hi][wave] = m_max[h];
                    s_l[hi][wave] = l_sum[h];
                }
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    s_o[hi][wave][lane * VEC + v] = acc[h][v];
                }
            }
        }
        __syncthreads();

        for (int hi = wave; hi < kMergeBatch; hi += NWAVES) {
            const int h  = hb + hi;
            const int hq = hq0 + h;
            if (h >= HQ || h_local0 + h >= gqa_ratio || hq >= q_heads_local) continue;

            float gm = kNegInf;
            #pragma unroll
            for (int w = 0; w < NWAVES; ++w) {
                const float mw = s_m[hi][w];
                const float lw = s_l[hi][w];
                if (lw > 0.0f && isfinite(mw) && mw > gm) gm = mw;
            }
            float gl = 0.0f;
            float go[VEC];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) go[v] = 0.0f;
            if (isfinite(gm)) {
                #pragma unroll
                for (int w = 0; w < NWAVES; ++w) {
                    const float lw = s_l[hi][w];
                    const float mw = s_m[hi][w];
                    if (lw <= 0.0f || !isfinite(mw)) continue;
                    const float wt = isfinite(mw - gm) ? hw_exp2(mw - gm) : 0.0f;
                    gl = fmaf(lw, wt, gl);
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v) {
                        go[v] = fmaf(s_o[hi][w][lane * VEC + v], wt, go[v]);
                    }
                }
            }
            if constexpr (SINGLE_PASS) {
                const float inv_l = (gl > 0.0f && isfinite(gl)) ? (1.0f / gl) : 0.0f;
                uint16_t* o_row = out_bf16 + (int64_t(tok) * q_heads_local + hq) * HD;
                if constexpr (VEC == 1) {
                    o_row[lane] = f32_to_bf16_rne(go[0] * inv_l);
                } else if constexpr (VEC == 2) {
                    reinterpret_cast<uint32_t*>(o_row)[lane] =
                        f32x2_to_bf16x2_rne(go[0] * inv_l, go[1] * inv_l);
                } else {
                    reinterpret_cast<uint2*>(o_row)[lane] = make_uint2(
                        f32x2_to_bf16x2_rne(go[0] * inv_l, go[1] * inv_l),
                        f32x2_to_bf16x2_rne(go[2] * inv_l, go[3] * inv_l));
                }
            } else {
                const int64_t sp_idx = (int64_t(tok) * q_heads_local + hq) * num_splits + sp;
                if (lane == 0) {
                    split_m[sp_idx] = gm;
                    split_l[sp_idx] = gl;
                }
                float* so_row = split_o + sp_idx * HD;
                if constexpr (VEC == 1) {
                    so_row[lane] = go[0];
                } else if constexpr (VEC == 2) {
                    reinterpret_cast<float2*>(so_row)[lane] = make_float2(go[0], go[1]);
                } else {
                    reinterpret_cast<float4*>(so_row)[lane] = make_float4(go[0], go[1], go[2], go[3]);
                }
            }
        }
        if (hb + kMergeBatch < HQ) __syncthreads();
    }
}

// ============================================================================
// 2B. 16-Key MFMA FlashDecoding Paged GQA Decode (HD in {64, 128, 256}, HQ in {4, 8})
//     - Eliminates the per-token VALU bottleneck (16x fewer reductions & softmaxes!):
//       * Wave holds HQ Q-heads in MFMA registers across the entire KV loop
//       * Processes 16 contiguous KV tokens inside 1 physical 64-token block per iter
//         (1 block_table lookup per 64 tokens!)
//       * 128-bit coalesced uint4 K/V loads (NT slc=1 when B<=4) overlapped 100% with
//         compute via 2-stage K-then-V register prefetch
//       * Wave-private XOR-swizzled LDS (ZERO cross-wave __syncthreads() in KV loop!)
//       * Contiguous 16-row FP8 slab loads (100% 16B-aligned, loads K/V + scales in
//         the same coalesced uint4 instructions, odd-dword stride = natural bank spread!)
//       * Direct kVGain=1024 FP8 P@V MFMA accumulation (0 Float4 dv, 0 AGPR->VGPR stalls,
//         exact IEEE-754 fallback for extreme scales)
//       * Wave-uniform alpha==1.0f rescale skip (>99% of tiles keep o_acc in AGPRs!)
//       * Unioned KV + Epilogue Merge LDS (<=32 KiB for HD<=128, 0 VGPR/SGPR spills!)
// ============================================================================
template <int HD, int NWAVES, bool KV_FP8, int MERGE_BATCH>
union alignas(16) DecodeMfmaLds {
    struct alignas(16) WaveBf16 {
        union {
            uint2 k[16][HD / 4];  // 2 / 4 / 8 KiB (XOR-swizzled: col ^ key)
            uint2 vt[4][HD];      // 2 / 4 / 8 KiB (XOR-swizzled: d ^ (d >> 4))
        };
    };
    struct alignas(16) WaveFp8 {
        static constexpr int kStrideU32 = (HD / 4) + 1; // 17, 33, or 65 dwords
        union {
            uint32_t slab[16 * kStrideU32]; // 1,088 / 2,112 / 4,160 B (64B-aligned!)
            uint32_t vt[4][HD];             // 1,024 / 2,048 / 4,096 B transposed FP8
        };
    };
    struct alignas(16) MergeBuf {
        float m[MERGE_BATCH][NWAVES];
        float l[MERGE_BATCH][NWAVES];
        float o[MERGE_BATCH][NWAVES][HD];
    };
    WaveBf16 bf16[KV_FP8 ? 1 : NWAVES];
    WaveFp8  fp8[KV_FP8 ? NWAVES : 1];
    MergeBuf merge;
};

template <int HD, int HQ, int NWAVES, bool SINGLE_PASS, bool KV_FP8, bool HAS_SOFTCAP, bool NT_KV>
__global__ __launch_bounds__(NWAVES * 64, (NWAVES == 8 ? 1 : 2))
void std_paged_gqa_decode_mfma_cdna_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void*     __restrict__ k_cache_ptr,
    const void*     __restrict__ v_cache_ptr,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const int32_t*  __restrict__ token_to_req_slot,
    const int64_t*  __restrict__ positions,
    [[maybe_unused]] float*      __restrict__ split_m,
    [[maybe_unused]] float*      __restrict__ split_l,
    [[maybe_unused]] float*      __restrict__ split_o,
    [[maybe_unused]] uint16_t*   __restrict__ out_bf16,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local,
    [[maybe_unused]] int32_t     num_splits,
    int32_t                      groups_per_kv,
    float                        attn_scale,
    [[maybe_unused]] float       softcap,
    [[maybe_unused]] float       inv_softcap,
    int32_t                      window_size
) {
    static_assert(HD == 64 || HD == 128 || HD == 256, "MFMA decode HD must be 64, 128, or 256");
    static_assert(HQ == 4 || HQ == 8, "MFMA decode HQ must be 4 or 8");
    static_assert(NWAVES == 4 || NWAVES == 8, "MFMA decode NWAVES must be 4 or 8");

    constexpr int   kKS           = HD / 16; // 4, 8, or 16
    constexpr int   kNT           = HD / 16; // 4, 8, or 16
    constexpr int   VEC           = HD / 64; // 1, 2, or 4 (for epilogue merge)
    constexpr int   kMergeBatch   = (NWAVES == 8 && HD >= 128) ? 2 : 4;
    constexpr float kNegInf       = -__builtin_inff();
    [[maybe_unused]] constexpr int32_t kFp8RowB   = HD + 4;
    [[maybe_unused]] constexpr int     kStrideU32 = (HD / 4) + 1;
    [[maybe_unused]] constexpr int     kSlabU4    = 4 * kStrideU32; // 68, 132, or 260 uint4s
    [[maybe_unused]] constexpr int     kSlabIters = (kSlabU4 + 63) / 64; // 2, 3, or 5
    [[maybe_unused]] constexpr float   kVGain     = 1024.0f;
    [[maybe_unused]] constexpr float   kSvLo      = 0.25f / kVGain;
    [[maybe_unused]] constexpr float   kSvHi      = 32768.0f / kVGain;

    using LdsT = DecodeMfmaLds<HD, NWAVES, KV_FP8, kMergeBatch>;
    static_assert(sizeof(LdsT) <= 65536, "MFMA decode LDS must fit in 64 KiB");
    static_assert((sizeof(typename LdsT::WaveFp8) & 15u) == 0u, "WaveFp8 must be 16B aligned");

    const int tok  = int(blockIdx.x);
    const int grp  = int(blockIdx.y);
    const int sp   = SINGLE_PASS ? 0 : int(blockIdx.z);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int lcol = lane & 15;
    const int lgrp = lane >> 4;

    const int hkv       = grp / groups_per_kv;
    const int sub_grp   = grp - hkv * groups_per_kv;
    const int gqa_ratio = q_heads_local / kv_heads_local;
    const int h_local0  = sub_grp * HQ;
    const int hq0       = hkv * gqa_ratio + h_local0;

    const int32_t req_slot   = token_to_req_slot[tok];
    const int64_t max_pos    = positions[tok];
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    const int64_t j_upper    = (req_slot >= 0 && max_pos >= 0)
        ? ((max_pos < max_pos_bt) ? (max_pos + 1LL) : max_pos_bt)
        : 0LL;
    int64_t j_lower = (window_size > 0 && max_pos >= window_size)
        ? (max_pos - int64_t(window_size) + 1LL)
        : 0LL;
    if (j_lower > j_upper) j_lower = j_upper;

    // Partition across waves at whole 64-token KV-block granularity when num_blks >= total_waves
    // (eliminates cross-wave block splitting & improves DRAM row locality at sp=16/26/32!),
    // falling back to 16-key aligned tiles for shorter contexts.
    const int64_t tile_lo     = j_lower >> 4;
    const int64_t tile_hi     = (j_upper + 15LL) >> 4;
    const int64_t num_tiles   = (j_lower < j_upper) ? (tile_hi - tile_lo) : 0LL;
    const int64_t total_waves = int64_t(SINGLE_PASS ? 1 : num_splits) * NWAVES;
    const int64_t w_idx       = int64_t(sp) * NWAVES + wave;
    const int64_t blk_lo      = j_lower >> 6;
    const int64_t blk_hi      = (j_upper + 63LL) >> 6;
    const int64_t num_blks    = (j_lower < j_upper) ? (blk_hi - blk_lo) : 0LL;
    int64_t t_start, t_end;
    if (num_blks >= total_waves) {
        const int64_t base_b  = num_blks / total_waves;
        const int64_t rem_b   = num_blks - base_b * total_waves;
        const int64_t b_start = blk_lo + w_idx * base_b + ((w_idx < rem_b) ? w_idx : rem_b);
        const int64_t b_end   = b_start + base_b + ((w_idx < rem_b) ? 1LL : 0LL);
        t_start = ((b_start << 2) > tile_lo) ? (b_start << 2) : tile_lo;
        t_end   = ((b_end << 2) < tile_hi) ? (b_end << 2) : tile_hi;
        if (t_start > t_end) t_start = t_end;
    } else {
        const int64_t base_t = num_tiles / total_waves;
        const int64_t rem_t  = num_tiles - base_t * total_waves;
        t_start = tile_lo + w_idx * base_t + ((w_idx < rem_t) ? w_idx : rem_t);
        t_end   = t_start + base_t + ((w_idx < rem_t) ? 1LL : 0LL);
    }

    const int32_t* bt_row = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const float    q_mul  = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2E);

#if defined(__gfx942__) || defined(__gfx950__)
    constexpr bool kNativeFp8Mfma = KV_FP8;
#else
    constexpr bool kNativeFp8Mfma = false;
#endif

    __shared__ LdsT smem;

    Float4 o_acc[kNT];
    #pragma unroll
    for (int nt = 0; nt < kNT; ++nt) o_acc[nt] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_cur = kNegInf;
    float l_cur = 0.0f;

    if (t_start < t_end) {
        // Load HQ Q-rows into MFMA B-registers (padded to 16 rows with exact 0)
        [[maybe_unused]] Bf16x4  q_bf[KV_FP8 ? 1 : kKS];
        [[maybe_unused]] Fp16x4  q_fp[(KV_FP8 && !kNativeFp8Mfma) ? kKS : 1];
        [[maybe_unused]] int64_t q_f8[kNativeFp8Mfma ? (HD / 32) : 1];
        float q_scale = q_mul;

        {
            const bool h_valid = (lcol < HQ);
            const int  hq      = hq0 + lcol;
            const uint2* q_u2  = h_valid
                ? reinterpret_cast<const uint2*>(q_bf16 + (int64_t(tok) * q_heads_local + hq) * HD)
                : nullptr;
            if constexpr (!KV_FP8) {
                #pragma unroll
                for (int ks = 0; ks < kKS; ++ks) {
                    const uint2 qu = h_valid ? q_u2[ks * 4 + lgrp] : make_uint2(0u, 0u);
                    q_bf[ks] = __builtin_bit_cast(Bf16x4, qu);
                }
            } else if constexpr (kNativeFp8Mfma) {
                float f_buf[kKS][4];
                float amax = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < kKS; ++ks) {
                    const uint2 qu = h_valid ? q_u2[ks * 4 + lgrp] : make_uint2(0u, 0u);
                    f_buf[ks][0] = bf16_lo_to_f32(qu.x);
                    f_buf[ks][1] = bf16_hi_to_f32(qu.x);
                    f_buf[ks][2] = bf16_lo_to_f32(qu.y);
                    f_buf[ks][3] = bf16_hi_to_f32(qu.y);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f_buf[ks][0]), fabsf(f_buf[ks][1])),
                                             fmaxf(fabsf(f_buf[ks][2]), fabsf(f_buf[ks][3]))));
                }
                amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
                amax = fmaxf(amax, __shfl_xor(amax, 32, 64));
                const float qs  = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 1.0f;
                const float inv = (amax > 0.0f && isfinite(amax)) ? (1.0f / qs) : 0.0f;
#if defined(__gfx942__)
                q_scale = qs * q_mul * 4.0f;
#else
                q_scale = qs * q_mul;
#endif
                #pragma unroll
                for (int ks32 = 0; ks32 < HD / 32; ++ks32) {
                    const int k0 = ks32 * 2;
                    const int k1 = k0 + 1;
                    uint32_t w0 =
                        uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k0][0] * inv, -448.0f), 448.0f))) |
                        (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k0][1] * inv, -448.0f), 448.0f))) << 8) |
                        (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k0][2] * inv, -448.0f), 448.0f))) << 16) |
                        (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k0][3] * inv, -448.0f), 448.0f))) << 24);
                    uint32_t w1 =
                        uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k1][0] * inv, -448.0f), 448.0f))) |
                        (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k1][1] * inv, -448.0f), 448.0f))) << 8) |
                        (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k1][2] * inv, -448.0f), 448.0f))) << 16) |
                        (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k1][3] * inv, -448.0f), 448.0f))) << 24);
#if defined(__gfx942__)
                    w0 = sanitize_fp8_fnuz_u32(w0);
                    w1 = sanitize_fp8_fnuz_u32(w1);
#endif
                    q_f8[ks32] = int64_t(uint64_t(w0) | (uint64_t(w1) << 32));
                }
            } else {
                float f_buf[kKS][4];
                float amax = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < kKS; ++ks) {
                    const uint2 qu = h_valid ? q_u2[ks * 4 + lgrp] : make_uint2(0u, 0u);
                    f_buf[ks][0] = bf16_lo_to_f32(qu.x);
                    f_buf[ks][1] = bf16_hi_to_f32(qu.x);
                    f_buf[ks][2] = bf16_lo_to_f32(qu.y);
                    f_buf[ks][3] = bf16_hi_to_f32(qu.y);
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f_buf[ks][0]), fabsf(f_buf[ks][1])),
                                             fmaxf(fabsf(f_buf[ks][2]), fabsf(f_buf[ks][3]))));
                }
                amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
                amax = fmaxf(amax, __shfl_xor(amax, 32, 64));
                const float qs  = (amax > 0.0f && isfinite(amax)) ? ceil_pow2_ue8m0(amax) : 1.0f;
                const float inv = 1.0f / qs;
                q_scale = qs * q_mul;
                #pragma unroll
                for (int ks = 0; ks < kKS; ++ks) {
                    q_fp[ks] = Fp16x4{
                        (_Float16)(f_buf[ks][0] * inv),
                        (_Float16)(f_buf[ks][2] * inv),
                        (_Float16)(f_buf[ks][1] * inv),
                        (_Float16)(f_buf[ks][3] * inv)
                    };
                }
            }
        }

        auto find_next_valid_tile = [&](int64_t t, int32_t& out_pblk) -> int64_t {
            while (t < t_end) {
                const int64_t lblk = t >> 2;
                if (lblk < bt_stride) {
                    const int32_t pblk = bt_row[lblk];
                    if (pblk >= 0) {
                        out_pblk = pblk;
                        return t;
                    }
                }
                t = ((lblk + 1LL) << 2);
            }
            out_pblk = -1;
            return t_end;
        };

        auto advance_valid_tile = [&](int64_t cur_t, int32_t cur_pblk, int32_t& nxt_pblk) -> int64_t {
            const int64_t t = cur_t + 1LL;
            if (t < t_end && (t >> 2) == (cur_t >> 2)) {
                nxt_pblk = cur_pblk;
                return t;
            }
            return find_next_valid_tile(t, nxt_pblk);
        };

        int32_t cur_pblk = -1;
        int64_t cur_t    = find_next_valid_tile(t_start, cur_pblk);

        if (cur_t < t_end) {
            if constexpr (KV_FP8) {
                const uint8_t* k_u8 = static_cast<const uint8_t*>(k_cache_ptr);
                const uint8_t* v_u8 = static_cast<const uint8_t*>(v_cache_ptr);

                auto load_slab_regs = [&](const uint8_t* base_u8, uint4 out_r[kSlabIters]) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(base_u8);
                    #pragma unroll
                    for (int i = 0; i < kSlabIters; ++i) {
                        const int idx = i * 64 + lane;
                        if (idx < kSlabU4) {
                            out_r[i] = sybila::kernels::cdna_core::load_opt<NT_KV>(src4 + idx);
                        }
                    }
                };

                auto store_slab_lds = [&](uint32_t* dst_slab, const uint4 in_r[kSlabIters]) {
                    uint4* dst4 = reinterpret_cast<uint4*>(dst_slab);
                    #pragma unroll
                    for (int i = 0; i < kSlabIters; ++i) {
                        const int idx = i * 64 + lane;
                        if (idx < kSlabU4) {
                            dst4[idx] = in_r[i];
                        }
                    }
                };

                // Software-pipelined prologue: prefetch first tile's K slab
                const int64_t ptok0_init =
                    ((int64_t(cur_pblk) * kv_heads_local + hkv) * kKvBlockSize) + ((cur_t & 3LL) << 4);
                uint4 raw_buf[kSlabIters];
                load_slab_regs(k_u8 + ptok0_init * kFp8RowB, raw_buf);

                while (cur_t < t_end) {
                    const int64_t cur_ptok0 =
                        ((int64_t(cur_pblk) * kv_heads_local + hkv) * kKvBlockSize) + ((cur_t & 3LL) << 4);
                    const int64_t tb        = cur_t << 4;
                    const int     k_lo      = (tb < j_lower) ? int(j_lower - tb) : 0;
                    const int     k_hi      = (tb + 16LL > j_upper) ? int(j_upper - tb) : 16;
                    const bool    full_tile = (k_lo == 0 && k_hi == 16);

                    int32_t nxt_pblk = -1;
                    const int64_t nxt_t = advance_valid_tile(cur_t, cur_pblk, nxt_pblk);

                    // 1. Write K slab to wave-private LDS
                    store_slab_lds(smem.fp8[wave].slab, raw_buf);

                    // 2. Overlap cur tile's V slab HBM fetch with K@Q^T + Softmax!
                    load_slab_regs(v_u8 + cur_ptok0 * kFp8RowB, raw_buf);

                    // 3. Wave-local LDS wait (0 cross-wave barrier!)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    // 4. K @ Q^T (16 keys x HQ heads in HD/16 or HD/32 MFMAs!)
                    const bool k_in_row = full_tile || (lcol >= k_lo && lcol < k_hi);
                    Float4 qk = {0.0f, 0.0f, 0.0f, 0.0f};
                    if constexpr (kNativeFp8Mfma) {
#if defined(__gfx942__) || defined(__gfx950__)
                        #pragma unroll
                        for (int ks32 = 0; ks32 < HD / 32; ++ks32) {
                            const int c0 = ks32 * 8 + lgrp;
                            const int c1 = c0 + 4;
                            uint32_t ka0 = k_in_row ? smem.fp8[wave].slab[lcol * kStrideU32 + c0] : 0u;
                            uint32_t ka1 = k_in_row ? smem.fp8[wave].slab[lcol * kStrideU32 + c1] : 0u;
#if defined(__gfx942__)
                            ka0 = sanitize_fp8_fnuz_u32(ka0);
                            ka1 = sanitize_fp8_fnuz_u32(ka1);
#endif
                            const long la = static_cast<long>(uint64_t(ka0) | (uint64_t(ka1) << 32));
                            qk = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                                la, static_cast<long>(q_f8[ks32]), qk, 0, 0, 0);
                        }
#endif
                    } else {
                        #pragma unroll
                        for (int ks = 0; ks < kKS; ks += 2) {
                            const uint32_t w0 = k_in_row
                                ? smem.fp8[wave].slab[lcol * kStrideU32 + ks * 4 + lgrp] : 0u;
                            const uint32_t w1 = k_in_row
                                ? smem.fp8[wave].slab[lcol * kStrideU32 + (ks + 1) * 4 + lgrp] : 0u;
                            qk = mfma_f16_k32_pair(
                                unpack4_fp8_to_fp16x4(w0), unpack4_fp8_to_fp16x4(w1),
                                q_fp[ks], q_fp[ks + 1], qk);
                        }
                    }

                    // 5. Read ksc[0..3] from wave-private LDS + 16-key batched online softmax
                    float sc[4];
                    bool  ok[4];
                    float m_tile = kNegInf;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int  k_loc = lgrp * 4 + r;
                        const bool k_ok  = full_tile || (k_loc >= k_lo && k_loc < k_hi);
                        const float ksc  = k_ok
                            ? __builtin_bit_cast(float, smem.fp8[wave].slab[k_loc * kStrideU32 + (HD / 4)])
                            : 0.0f;
                        float s = (qk[r] * q_scale) * ksc;
                        if constexpr (HAS_SOFTCAP) {
                            s = (softcap * tanhf(s * inv_softcap)) * kLog2E;
                        }
                        ok[r] = (lcol < HQ) && k_ok && isfinite(s);
                        sc[r] = ok[r] ? s : kNegInf;
                        m_tile = fmaxf(m_tile, sc[r]);
                    }
                    m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 64));
                    m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 32, 64));

                    const float m_new = isfinite(m_tile) ? fmaxf(m_cur, m_tile) : m_cur;
                    const float alpha = (m_cur == kNegInf || !isfinite(m_new))
                        ? 0.0f
                        : (isfinite(m_cur - m_new) ? hw_exp2(m_cur - m_new) : 0.0f);

                    float p[4];
                    float sum_p = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        p[r] = (ok[r] && isfinite(m_new)) ? hw_exp2(sc[r] - m_new) : 0.0f;
                        sum_p += p[r];
                    }
                    sum_p += __shfl_xor(sum_p, 16, 64);
                    sum_p += __shfl_xor(sum_p, 32, 64);
                    if (lcol < HQ) {
                        l_cur = fmaf(l_cur, alpha, sum_p);
                        m_cur = m_new;
                    }

                    // Skip o_acc rescale on >99% of tiles (keeps o_acc in AGPRs!)
                    if (__any((lcol < HQ) && (alpha != 1.0f))) {
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float ah = __shfl(alpha, lgrp * 4 + r, 64);
                            #pragma unroll
                            for (int nt = 0; nt < kNT; ++nt) o_acc[nt][r] *= ah;
                        }
                    }

                    // 6. Drain K/ksc LDS reads before writing V slab
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    // 7. Write V slab to wave-private LDS
                    store_slab_lds(smem.fp8[wave].slab, raw_buf);

                    // 8. Overlap NEXT tile's K slab HBM fetch with V transpose + P@V!
                    if (nxt_t < t_end) {
                        const int64_t nxt_ptok0 =
                            ((int64_t(nxt_pblk) * kv_heads_local + hkv) * kKvBlockSize) + ((nxt_t & 3LL) << 4);
                        load_slab_regs(k_u8 + nxt_ptok0 * kFp8RowB, raw_buf);
                    }

                    // 9. Wait for V slab LDS write
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    // 10. Read vsc[0..3] + 4x4 byte transpose V from slab -> registers
                    float vs[4];
                    float sv_max = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int  k_loc = lgrp * 4 + r;
                        const bool k_ok  = full_tile || (k_loc >= k_lo && k_loc < k_hi);
                        vs[r]  = k_ok
                            ? __builtin_bit_cast(float, smem.fp8[wave].slab[k_loc * kStrideU32 + (HD / 4)])
                            : 0.0f;
                        sv_max = fmaxf(sv_max, vs[r]);
                    }
                    sv_max = fmaxf(sv_max, __shfl_xor(sv_max, 16, 64));
                    sv_max = fmaxf(sv_max, __shfl_xor(sv_max, 32, 64));

                    if constexpr (HD == 64) {
                        const int g  = lane >> 4;
                        const int c  = lane & 15;
                        const int d0 = c * 4;
                        uint32_t vw[4];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int u = g * 4 + r;
                            vw[r] = (full_tile || (u >= k_lo && u < k_hi))
                                ? smem.fp8[wave].slab[u * kStrideU32 + c] : 0u;
                        }
                        const uint4 tr = transpose_4x4_bytes_u32(vw[0], vw[1], vw[2], vw[3]);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        smem.fp8[wave].vt[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = tr.x;
                        smem.fp8[wave].vt[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = tr.y;
                        smem.fp8[wave].vt[g][(d0 + 2) ^ ((d0 + 2) >> 4)] = tr.z;
                        smem.fp8[wave].vt[g][(d0 + 3) ^ ((d0 + 3) >> 4)] = tr.w;
                    } else if constexpr (HD == 128) {
                        const int g_half = lane >> 5;
                        const int c      = lane & 31;
                        const int d0     = c * 4;
                        uint32_t vw0[4], vw1[4];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int u0 = g_half * 4 + r;
                            const int u1 = (g_half + 2) * 4 + r;
                            vw0[r] = (full_tile || (u0 >= k_lo && u0 < k_hi))
                                ? smem.fp8[wave].slab[u0 * kStrideU32 + c] : 0u;
                            vw1[r] = (full_tile || (u1 >= k_lo && u1 < k_hi))
                                ? smem.fp8[wave].slab[u1 * kStrideU32 + c] : 0u;
                        }
                        const uint4 tr0 = transpose_4x4_bytes_u32(vw0[0], vw0[1], vw0[2], vw0[3]);
                        const uint4 tr1 = transpose_4x4_bytes_u32(vw1[0], vw1[1], vw1[2], vw1[3]);
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        smem.fp8[wave].vt[g_half    ][(d0 + 0) ^ ((d0 + 0) >> 4)] = tr0.x;
                        smem.fp8[wave].vt[g_half    ][(d0 + 1) ^ ((d0 + 1) >> 4)] = tr0.y;
                        smem.fp8[wave].vt[g_half    ][(d0 + 2) ^ ((d0 + 2) >> 4)] = tr0.z;
                        smem.fp8[wave].vt[g_half    ][(d0 + 3) ^ ((d0 + 3) >> 4)] = tr0.w;
                        smem.fp8[wave].vt[g_half + 2][(d0 + 0) ^ ((d0 + 0) >> 4)] = tr1.x;
                        smem.fp8[wave].vt[g_half + 2][(d0 + 1) ^ ((d0 + 1) >> 4)] = tr1.y;
                        smem.fp8[wave].vt[g_half + 2][(d0 + 2) ^ ((d0 + 2) >> 4)] = tr1.z;
                        smem.fp8[wave].vt[g_half + 2][(d0 + 3) ^ ((d0 + 3) >> 4)] = tr1.w;
                    } else {
                        const int c  = lane;
                        const int d0 = c * 4;
                        uint4 tr[4];
                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            uint32_t vw[4];
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int u = g * 4 + r;
                                vw[r] = (full_tile || (u >= k_lo && u < k_hi))
                                    ? smem.fp8[wave].slab[u * kStrideU32 + c] : 0u;
                            }
                            tr[g] = transpose_4x4_bytes_u32(vw[0], vw[1], vw[2], vw[3]);
                        }
                        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            smem.fp8[wave].vt[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = tr[g].x;
                            smem.fp8[wave].vt[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = tr[g].y;
                            smem.fp8[wave].vt[g][(d0 + 2) ^ ((d0 + 2) >> 4)] = tr[g].z;
                            smem.fp8[wave].vt[g][(d0 + 3) ^ ((d0 + 3) >> 4)] = tr[g].w;
                        }
                    }

                    // 11. Wait for V_t LDS writes
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    // 12. P @ V (direct kVGain accumulation, 0 Float4 dv, 0 AGPR->VGPR stalls!)
                    if (sv_max >= kSvLo && sv_max <= kSvHi) {
                        const Fp16x4 pf = {
                            (_Float16)(p[0] * (vs[0] * kVGain)),
                            (_Float16)(p[2] * (vs[2] * kVGain)),
                            (_Float16)(p[1] * (vs[1] * kVGain)),
                            (_Float16)(p[3] * (vs[3] * kVGain))
                        };
                        #pragma unroll
                        for (int nt = 0; nt < kNT; ++nt) {
                            const int d  = nt * 16 + lcol;
                            const int ds = d ^ nt;
                            const Fp16x4 va = unpack4_fp8_to_fp16x4(smem.fp8[wave].vt[lgrp][ds]);
                            o_acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(pf, va, o_acc[nt], 0, 0, 0);
                        }
                    } else if (sv_max > 0.0f && isfinite(sv_max)) {
                        const float inv_sv = 1.0f / sv_max;
                        const float sc_out = sv_max * kVGain;
                        const Fp16x4 pf = {
                            (_Float16)(p[0] * (vs[0] * inv_sv)),
                            (_Float16)(p[2] * (vs[2] * inv_sv)),
                            (_Float16)(p[1] * (vs[1] * inv_sv)),
                            (_Float16)(p[3] * (vs[3] * inv_sv))
                        };
                        #pragma unroll
                        for (int nt = 0; nt < kNT; ++nt) {
                            const int d  = nt * 16 + lcol;
                            const int ds = d ^ nt;
                            const Fp16x4 va = unpack4_fp8_to_fp16x4(smem.fp8[wave].vt[lgrp][ds]);
                            Float4 dv = {0.0f, 0.0f, 0.0f, 0.0f};
                            dv = __builtin_amdgcn_mfma_f32_16x16x16f16(pf, va, dv, 0, 0, 0);
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) o_acc[nt][r] = fmaf(dv[r], sc_out, o_acc[nt][r]);
                        }
                    }

                    // 13. Drain P@V LDS reads before next iter overwrites wave-private LDS
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    cur_t    = nxt_t;
                    cur_pblk = nxt_pblk;
                }
            } else {
                // BF16 KV: 100% coalesced 128-bit uint4 K & V loads, register 4x4 transpose,
                // zero cross-wave barriers in the entire KV loop!
                constexpr int kCols4    = HD / 8;       // 8, 16, or 32 uint4s/row
                constexpr int kKPasses  = HD / 32;      // 2, 4, or 8 uint4s/lane for 16 keys
                const uint4* k_u4       = static_cast<const uint4*>(k_cache_ptr);
                [[maybe_unused]] const uint2* v_u2 = static_cast<const uint2*>(v_cache_ptr);
                [[maybe_unused]] const uint4* v_u4 = static_cast<const uint4*>(v_cache_ptr);

                auto load_k_regs = [&](int64_t ptok0, uint4 kr[kKPasses]) {
                    if constexpr (HD == 64) {
                        const int r_base = lane >> 3;
                        const int c4     = lane & 7;
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            kr[p] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                k_u4 + (ptok0 + p * 8 + r_base) * kCols4 + c4);
                        }
                    } else if constexpr (HD == 128) {
                        const int r_base = lane >> 4;
                        const int c4     = lane & 15;
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            kr[p] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                k_u4 + (ptok0 + p * 4 + r_base) * kCols4 + c4);
                        }
                    } else {
                        const int r_base = lane >> 5;
                        const int c4     = lane & 31;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            kr[p] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                k_u4 + (ptok0 + p * 2 + r_base) * kCols4 + c4);
                        }
                    }
                };

                auto store_k_lds = [&](const uint4 kr[kKPasses], bool full_tile, int k_lo, int k_hi) {
                    if constexpr (HD == 64) {
                        const int r_base = lane >> 3;
                        const int c2     = (lane & 7) * 2;
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int   k  = p * 8 + r_base;
                            const uint4 v  = (full_tile || (k >= k_lo && k < k_hi))
                                ? kr[p] : make_uint4(0u, 0u, 0u, 0u);
                            smem.bf16[wave].k[k][(c2 + 0) ^ k] = make_uint2(v.x, v.y);
                            smem.bf16[wave].k[k][(c2 + 1) ^ k] = make_uint2(v.z, v.w);
                        }
                    } else if constexpr (HD == 128) {
                        const int r_base = lane >> 4;
                        const int c2     = (lane & 15) * 2;
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int   k  = p * 4 + r_base;
                            const uint4 v  = (full_tile || (k >= k_lo && k < k_hi))
                                ? kr[p] : make_uint4(0u, 0u, 0u, 0u);
                            smem.bf16[wave].k[k][(c2 + 0) ^ k] = make_uint2(v.x, v.y);
                            smem.bf16[wave].k[k][(c2 + 1) ^ k] = make_uint2(v.z, v.w);
                        }
                    } else {
                        const int r_base = lane >> 5;
                        const int c2     = (lane & 31) * 2;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int   k  = p * 2 + r_base;
                            const uint4 v  = (full_tile || (k >= k_lo && k < k_hi))
                                ? kr[p] : make_uint4(0u, 0u, 0u, 0u);
                            smem.bf16[wave].k[k][(c2 + 0) ^ k] = make_uint2(v.x, v.y);
                            smem.bf16[wave].k[k][(c2 + 1) ^ k] = make_uint2(v.z, v.w);
                        }
                    }
                };

                // Software-pipelined prologue: prefetch first tile's K
                const int64_t ptok0_init =
                    ((int64_t(cur_pblk) * kv_heads_local + hkv) * kKvBlockSize) + ((cur_t & 3LL) << 4);
                uint4 k_raw[kKPasses];
                load_k_regs(ptok0_init, k_raw);

                while (cur_t < t_end) {
                    const int64_t cur_ptok0 =
                        ((int64_t(cur_pblk) * kv_heads_local + hkv) * kKvBlockSize) + ((cur_t & 3LL) << 4);
                    const int64_t tb        = cur_t << 4;
                    const int     k_lo      = (tb < j_lower) ? int(j_lower - tb) : 0;
                    const int     k_hi      = (tb + 16LL > j_upper) ? int(j_upper - tb) : 16;
                    const bool    full_tile = (k_lo == 0 && k_hi == 16);

                    int32_t nxt_pblk = -1;
                    const int64_t nxt_t = advance_valid_tile(cur_t, cur_pblk, nxt_pblk);

                    // 1. Write K to wave-private XOR-swizzled LDS
                    store_k_lds(k_raw, full_tile, k_lo, k_hi);

                    // 2. Overlap cur tile's V HBM fetch with K@Q^T + Softmax!
                    [[maybe_unused]] uint2 v_raw2[HD == 64 ? 4 : 1];
                    [[maybe_unused]] uint4 v_raw4[HD == 64 ? 1 : 4];
                    if constexpr (HD == 64) {
                        const int g  = lane >> 4;
                        const int c2 = lane & 15;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            v_raw2[r] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                v_u2 + (cur_ptok0 + g * 4 + r) * 16 + c2);
                        }
                    } else if constexpr (HD == 128) {
                        const int g  = lane >> 4;
                        const int c4 = lane & 15;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            v_raw4[r] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                v_u4 + (cur_ptok0 + g * 4 + r) * 16 + c4);
                        }
                    } else {
                        // HD == 256: prefetch first half (groups 0..1) into 16 VGPRs!
                        const int g  = lane >> 5;
                        const int c4 = lane & 31;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            v_raw4[r] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                v_u4 + (cur_ptok0 + g * 4 + r) * 32 + c4);
                        }
                    }

                    // 3. Wave-local LDS wait (0 cross-wave barrier!)
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    // 4. K @ Q^T (16 keys x HQ heads in HD/16 MFMAs!)
                    Float4 qk = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int ks = 0; ks < kKS; ks += 2) {
                        const uint2 ka0 = smem.bf16[wave].k[lcol][(ks * 4 + lgrp) ^ lcol];
                        const uint2 ka1 = smem.bf16[wave].k[lcol][((ks + 1) * 4 + lgrp) ^ lcol];
                        qk = mfma_bf16_k32_pair(
                            __builtin_bit_cast(Bf16x4, ka0), __builtin_bit_cast(Bf16x4, ka1),
                            q_bf[ks], q_bf[ks + 1], qk);
                    }

                    // 5. 16-key batched online softmax (all HQ heads simultaneously!)
                    float sc[4];
                    bool  ok[4];
                    float m_tile = kNegInf;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int  k_loc = lgrp * 4 + r;
                        const bool k_ok  = full_tile || (k_loc >= k_lo && k_loc < k_hi);
                        float s = qk[r] * q_scale;
                        if constexpr (HAS_SOFTCAP) {
                            s = (softcap * tanhf(s * inv_softcap)) * kLog2E;
                        }
                        ok[r] = (lcol < HQ) && k_ok && isfinite(s);
                        sc[r] = ok[r] ? s : kNegInf;
                        m_tile = fmaxf(m_tile, sc[r]);
                    }
                    m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 64));
                    m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 32, 64));

                    const float m_new = isfinite(m_tile) ? fmaxf(m_cur, m_tile) : m_cur;
                    const float alpha = (m_cur == kNegInf || !isfinite(m_new))
                        ? 0.0f
                        : (isfinite(m_cur - m_new) ? hw_exp2(m_cur - m_new) : 0.0f);

                    float p[4];
                    float sum_p = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        p[r] = (ok[r] && isfinite(m_new)) ? hw_exp2(sc[r] - m_new) : 0.0f;
                        sum_p += p[r];
                    }
                    sum_p += __shfl_xor(sum_p, 16, 64);
                    sum_p += __shfl_xor(sum_p, 32, 64);
                    if (lcol < HQ) {
                        l_cur = fmaf(l_cur, alpha, sum_p);
                        m_cur = m_new;
                    }

                    if (__any((lcol < HQ) && (alpha != 1.0f))) {
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float ah = __shfl(alpha, lgrp * 4 + r, 64);
                            #pragma unroll
                            for (int nt = 0; nt < kNT; ++nt) o_acc[nt][r] *= ah;
                        }
                    }

                    const Bf16x4 pb = __builtin_bit_cast(Bf16x4, make_uint2(
                        finite_f32x2_to_bf16x2_rne(p[0], p[1]),
                        finite_f32x2_to_bf16x2_rne(p[2], p[3])));

                    // 6. Drain K LDS reads before writing transposed V_t
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    // 7. 4x4 BF16 register transpose -> wave-private XOR-swizzled V_t LDS
                    if constexpr (HD == 64) {
                        const int g  = lane >> 4;
                        const int d0 = (lane & 15) * 4;
                        uint2 vw[4];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int u = g * 4 + r;
                            vw[r] = (full_tile || (u >= k_lo && u < k_hi)) ? v_raw2[r] : make_uint2(0u, 0u);
                        }
                        uint2 t0, t1, t2, t3;
                        transpose_4x4_bf16_u2(vw[0], vw[1], vw[2], vw[3], t0, t1, t2, t3);
                        smem.bf16[wave].vt[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = t0;
                        smem.bf16[wave].vt[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = t1;
                        smem.bf16[wave].vt[g][(d0 + 2) ^ ((d0 + 2) >> 4)] = t2;
                        smem.bf16[wave].vt[g][(d0 + 3) ^ ((d0 + 3) >> 4)] = t3;
                    } else if constexpr (HD == 128) {
                        const int g  = lane >> 4;
                        const int d0 = (lane & 15) * 8;
                        uint2 lo[4], hi[4];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int u = g * 4 + r;
                            const bool ok_u = full_tile || (u >= k_lo && u < k_hi);
                            lo[r] = ok_u ? make_uint2(v_raw4[r].x, v_raw4[r].y) : make_uint2(0u, 0u);
                            hi[r] = ok_u ? make_uint2(v_raw4[r].z, v_raw4[r].w) : make_uint2(0u, 0u);
                        }
                        uint2 t0, t1, t2, t3;
                        transpose_4x4_bf16_u2(lo[0], lo[1], lo[2], lo[3], t0, t1, t2, t3);
                        smem.bf16[wave].vt[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = t0;
                        smem.bf16[wave].vt[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = t1;
                        smem.bf16[wave].vt[g][(d0 + 2) ^ ((d0 + 2) >> 4)] = t2;
                        smem.bf16[wave].vt[g][(d0 + 3) ^ ((d0 + 3) >> 4)] = t3;
                        transpose_4x4_bf16_u2(hi[0], hi[1], hi[2], hi[3], t0, t1, t2, t3);
                        smem.bf16[wave].vt[g][(d0 + 4) ^ ((d0 + 4) >> 4)] = t0;
                        smem.bf16[wave].vt[g][(d0 + 5) ^ ((d0 + 5) >> 4)] = t1;
                        smem.bf16[wave].vt[g][(d0 + 6) ^ ((d0 + 6) >> 4)] = t2;
                        smem.bf16[wave].vt[g][(d0 + 7) ^ ((d0 + 7) >> 4)] = t3;
                    } else {
                        const int g0 = lane >> 5;
                        const int c4 = lane & 31;
                        const int d0 = c4 * 8;
                        // Store prefetched half 0 (groups 0..1)
                        {
                            uint2 lo[4], hi[4];
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int u = g0 * 4 + r;
                                const bool ok_u = full_tile || (u >= k_lo && u < k_hi);
                                lo[r] = ok_u ? make_uint2(v_raw4[r].x, v_raw4[r].y) : make_uint2(0u, 0u);
                                hi[r] = ok_u ? make_uint2(v_raw4[r].z, v_raw4[r].w) : make_uint2(0u, 0u);
                            }
                            uint2 t0, t1, t2, t3;
                            transpose_4x4_bf16_u2(lo[0], lo[1], lo[2], lo[3], t0, t1, t2, t3);
                            smem.bf16[wave].vt[g0][(d0 + 0) ^ ((d0 + 0) >> 4)] = t0;
                            smem.bf16[wave].vt[g0][(d0 + 1) ^ ((d0 + 1) >> 4)] = t1;
                            smem.bf16[wave].vt[g0][(d0 + 2) ^ ((d0 + 2) >> 4)] = t2;
                            smem.bf16[wave].vt[g0][(d0 + 3) ^ ((d0 + 3) >> 4)] = t3;
                            transpose_4x4_bf16_u2(hi[0], hi[1], hi[2], hi[3], t0, t1, t2, t3);
                            smem.bf16[wave].vt[g0][(d0 + 4) ^ ((d0 + 4) >> 4)] = t0;
                            smem.bf16[wave].vt[g0][(d0 + 5) ^ ((d0 + 5) >> 4)] = t1;
                            smem.bf16[wave].vt[g0][(d0 + 6) ^ ((d0 + 6) >> 4)] = t2;
                            smem.bf16[wave].vt[g0][(d0 + 7) ^ ((d0 + 7) >> 4)] = t3;
                        }
                        // Load + store half 1 (groups 2..3)
                        {
                            const int g1 = g0 + 2;
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                v_raw4[r] = sybila::kernels::cdna_core::load_opt<NT_KV>(
                                    v_u4 + (cur_ptok0 + g1 * 4 + r) * 32 + c4);
                            }
                            uint2 lo[4], hi[4];
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                const int u = g1 * 4 + r;
                                const bool ok_u = full_tile || (u >= k_lo && u < k_hi);
                                lo[r] = ok_u ? make_uint2(v_raw4[r].x, v_raw4[r].y) : make_uint2(0u, 0u);
                                hi[r] = ok_u ? make_uint2(v_raw4[r].z, v_raw4[r].w) : make_uint2(0u, 0u);
                            }
                            uint2 t0, t1, t2, t3;
                            transpose_4x4_bf16_u2(lo[0], lo[1], lo[2], lo[3], t0, t1, t2, t3);
                            smem.bf16[wave].vt[g1][(d0 + 0) ^ ((d0 + 0) >> 4)] = t0;
                            smem.bf16[wave].vt[g1][(d0 + 1) ^ ((d0 + 1) >> 4)] = t1;
                            smem.bf16[wave].vt[g1][(d0 + 2) ^ ((d0 + 2) >> 4)] = t2;
                            smem.bf16[wave].vt[g1][(d0 + 3) ^ ((d0 + 3) >> 4)] = t3;
                            transpose_4x4_bf16_u2(hi[0], hi[1], hi[2], hi[3], t0, t1, t2, t3);
                            smem.bf16[wave].vt[g1][(d0 + 4) ^ ((d0 + 4) >> 4)] = t0;
                            smem.bf16[wave].vt[g1][(d0 + 5) ^ ((d0 + 5) >> 4)] = t1;
                            smem.bf16[wave].vt[g1][(d0 + 6) ^ ((d0 + 6) >> 4)] = t2;
                            smem.bf16[wave].vt[g1][(d0 + 7) ^ ((d0 + 7) >> 4)] = t3;
                        }
                    }

                    // 8. Overlap NEXT tile's K HBM fetch with P@V!
                    if (nxt_t < t_end) {
                        const int64_t nxt_ptok0 =
                            ((int64_t(nxt_pblk) * kv_heads_local + hkv) * kKvBlockSize) + ((nxt_t & 3LL) << 4);
                        load_k_regs(nxt_ptok0, k_raw);
                    }

                    // 9. Wait for V_t LDS writes
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    // 10. P @ V (HD/16 MFMAs, 100% overlapped with next K fetch!)
                    #pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const int d  = nt * 16 + lcol;
                        const int ds = d ^ nt;
                        const uint2 va = smem.bf16[wave].vt[lgrp][ds];
                        o_acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                            pb, __builtin_bit_cast(Bf16x4, va), o_acc[nt], 0, 0, 0);
                    }

                    // 11. Drain P@V LDS reads before next iter overwrites wave-private LDS
                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    cur_t    = nxt_t;
                    cur_pblk = nxt_pblk;
                }
            }
        }
    }

    // Ensure ALL waves finished reading wave-private KV LDS before reusing unioned merge LDS!
    __syncthreads();

    constexpr float kInvVGain = KV_FP8 ? (1.0f / kVGain) : 1.0f;

    #pragma unroll
    for (int hb = 0; hb < HQ; hb += kMergeBatch) {
        if (lane >= hb && lane < hb + kMergeBatch && lane < HQ) {
            smem.merge.m[lane - hb][wave] = m_cur;
            smem.merge.l[lane - hb][wave] = l_cur;
        }
        if (lgrp == (hb >> 2)) {
            if constexpr (kMergeBatch == 4) {
                #pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const int d = nt * 16 + lcol;
                    smem.merge.o[0][wave][d] = o_acc[nt][0] * kInvVGain;
                    smem.merge.o[1][wave][d] = o_acc[nt][1] * kInvVGain;
                    smem.merge.o[2][wave][d] = o_acc[nt][2] * kInvVGain;
                    smem.merge.o[3][wave][d] = o_acc[nt][3] * kInvVGain;
                }
            } else {
                if ((hb & 2) == 0) {
                    #pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const int d = nt * 16 + lcol;
                        smem.merge.o[0][wave][d] = o_acc[nt][0] * kInvVGain;
                        smem.merge.o[1][wave][d] = o_acc[nt][1] * kInvVGain;
                    }
                } else {
                    #pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const int d = nt * 16 + lcol;
                        smem.merge.o[0][wave][d] = o_acc[nt][2] * kInvVGain;
                        smem.merge.o[1][wave][d] = o_acc[nt][3] * kInvVGain;
                    }
                }
            }
        }
        __syncthreads();

        for (int hi = wave; hi < kMergeBatch; hi += NWAVES) {
            const int h  = hb + hi;
            const int hq = hq0 + h;
            if (h >= HQ || h_local0 + h >= gqa_ratio || hq >= q_heads_local) continue;

            float gm = kNegInf;
            #pragma unroll
            for (int w = 0; w < NWAVES; ++w) {
                const float mw = smem.merge.m[hi][w];
                const float lw = smem.merge.l[hi][w];
                if (lw > 0.0f && isfinite(mw) && mw > gm) gm = mw;
            }
            float gl = 0.0f;
            float go[VEC];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) go[v] = 0.0f;
            if (isfinite(gm)) {
                #pragma unroll
                for (int w = 0; w < NWAVES; ++w) {
                    const float lw = smem.merge.l[hi][w];
                    const float mw = smem.merge.m[hi][w];
                    if (lw <= 0.0f || !isfinite(mw)) continue;
                    const float wt = isfinite(mw - gm) ? hw_exp2(mw - gm) : 0.0f;
                    gl = fmaf(lw, wt, gl);
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v) {
                        go[v] = fmaf(smem.merge.o[hi][w][lane * VEC + v], wt, go[v]);
                    }
                }
            }
            if constexpr (SINGLE_PASS) {
                const float inv_l = (gl > 0.0f && isfinite(gl)) ? (1.0f / gl) : 0.0f;
                uint16_t* o_row = out_bf16 + (int64_t(tok) * q_heads_local + hq) * HD;
                if constexpr (VEC == 1) {
                    o_row[lane] = f32_to_bf16_rne(go[0] * inv_l);
                } else if constexpr (VEC == 2) {
                    reinterpret_cast<uint32_t*>(o_row)[lane] =
                        f32x2_to_bf16x2_rne(go[0] * inv_l, go[1] * inv_l);
                } else {
                    reinterpret_cast<uint2*>(o_row)[lane] = make_uint2(
                        f32x2_to_bf16x2_rne(go[0] * inv_l, go[1] * inv_l),
                        f32x2_to_bf16x2_rne(go[2] * inv_l, go[3] * inv_l));
                }
            } else {
                const int64_t sp_idx = (int64_t(tok) * q_heads_local + hq) * num_splits + sp;
                if (lane == 0) {
                    split_m[sp_idx] = gm;
                    split_l[sp_idx] = gl;
                }
                float* so_row = split_o + sp_idx * HD;
                if constexpr (VEC == 1) {
                    so_row[lane] = go[0];
                } else if constexpr (VEC == 2) {
                    reinterpret_cast<float2*>(so_row)[lane] = make_float2(go[0], go[1]);
                } else {
                    reinterpret_cast<float4*>(so_row)[lane] = make_float4(go[0], go[1], go[2], go[3]);
                }
            }
        }
        if (hb + kMergeBatch < HQ) __syncthreads();
    }
}

// General Wave64 fallback for non-power-of-two head_dim (96, 192, ..., <=512)
template <bool SINGLE_PASS, bool KV_FP8, bool HAS_SOFTCAP>
__global__ __launch_bounds__(64, 4)
void std_paged_gqa_general_wave64_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void*     __restrict__ k_cache_ptr,
    const void*     __restrict__ v_cache_ptr,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const int32_t*  __restrict__ token_to_req_slot,
    const int64_t*  __restrict__ positions,
    float*          __restrict__ split_m,
    float*          __restrict__ split_l,
    float*          __restrict__ split_o,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local,
    int32_t                      head_dim,
    int32_t                      num_splits,
    float                        attn_scale,
    float                        softcap,
    float                        inv_softcap,
    int32_t                      window_size
) {
    const int tok  = int(blockIdx.x);
    const int hq   = int(blockIdx.y);
    const int sp   = SINGLE_PASS ? 0 : int(blockIdx.z);
    const int lane = int(threadIdx.x); // 0..63

    const int gqa_ratio = q_heads_local / kv_heads_local;
    const int hkv       = hq / gqa_ratio;

    const int32_t  req_slot   = token_to_req_slot[tok];
    const int64_t  max_pos    = positions[tok];
    const int64_t  max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    const int64_t  j_upper    = (req_slot >= 0 && max_pos >= 0)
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
    const int64_t  q_base = (int64_t(tok) * q_heads_local + hq) * head_dim;
    const float    q_mul  = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2E);

    float qv[8], ov[8];
    const int n_iters = (head_dim + 63) >> 6; // <= 8
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 64 + lane;
        qv[i] = (d < head_dim) ? (bf16_to_f32(q_bf16[q_base + d]) * q_mul) : 0.0f;
        ov[i] = 0.0f;
    }

    constexpr float kNegInf = -__builtin_inff();
    float m_max = kNegInf;
    float l_sum = 0.0f;

    [[maybe_unused]] const uint8_t*  k_u8  = static_cast<const uint8_t*>(k_cache_ptr);
    [[maybe_unused]] const uint8_t*  v_u8  = static_cast<const uint8_t*>(v_cache_ptr);
    [[maybe_unused]] const uint16_t* k_u16 = static_cast<const uint16_t*>(k_cache_ptr);
    [[maybe_unused]] const uint16_t* v_u16 = static_cast<const uint16_t*>(v_cache_ptr);
    [[maybe_unused]] const int32_t   fp8_rb = kv_fp8_row_bytes(head_dim);
    [[maybe_unused]] const int32_t   fp8_so = kv_fp8_scale_off(head_dim);

    for (int64_t pos_kv = j_start; pos_kv < j_end; ++pos_kv) {
        const int64_t lblk = pos_kv >> 6;
        if (lblk >= bt_stride) continue;
        const int32_t pblk = bt_row[lblk];
        if (pblk < 0) continue;

        const int64_t ptok = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (pos_kv & 63);
        float dot = 0.0f;
        float vv[8];
        if constexpr (KV_FP8) {
            const uint8_t* kr = k_u8 + ptok * fp8_rb;
            const uint8_t* vr = v_u8 + ptok * fp8_rb;
            const float ksc   = *reinterpret_cast<const float*>(kr + fp8_so);
            const float vsc   = *reinterpret_cast<const float*>(vr + fp8_so);
            for (int i = 0; i < n_iters; ++i) {
                const int d = i * 64 + lane;
                if (d < head_dim) {
                    const Fp16x2 kv_h2 = unpack2_fp8_to_fp16x2(uint32_t(kr[d]) | (uint32_t(vr[d]) << 8));
                    dot   = fmaf(qv[i], float(kv_h2[0]) * ksc, dot);
                    vv[i] = float(kv_h2[1]) * vsc;
                } else {
                    vv[i] = 0.0f;
                }
            }
        } else {
            const uint16_t* kr = k_u16 + ptok * head_dim;
            const uint16_t* vr = v_u16 + ptok * head_dim;
            for (int i = 0; i < n_iters; ++i) {
                const int d = i * 64 + lane;
                if (d < head_dim) {
                    dot   = fmaf(qv[i], bf16_to_f32(kr[d]), dot);
                    vv[i] = bf16_to_f32(vr[d]);
                } else {
                    vv[i] = 0.0f;
                }
            }
        }

        float qk = wave64_sum_dpp(dot);
        if constexpr (HAS_SOFTCAP) {
            qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;
        }
        if (isfinite(qk)) {
            if (qk > m_max) {
                const float al = (m_max == kNegInf) ? 0.0f : hw_exp2(m_max - qk);
                l_sum = fmaf(l_sum, al, 1.0f);
                for (int i = 0; i < n_iters; ++i) {
                    ov[i] = fmaf(ov[i], al, vv[i]);
                }
                m_max = qk;
            } else {
                const float p = hw_exp2(qk - m_max);
                l_sum += p;
                for (int i = 0; i < n_iters; ++i) {
                    ov[i] = fmaf(p, vv[i], ov[i]);
                }
            }
        }
    }

    if constexpr (SINGLE_PASS) {
        const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
        for (int i = 0; i < n_iters; ++i) {
            const int d = i * 64 + lane;
            if (d < head_dim) out_bf16[q_base + d] = f32_to_bf16_rne(ov[i] * inv_l);
        }
    } else {
        const int64_t sp_idx = (int64_t(tok) * q_heads_local + hq) * num_splits + sp;
        for (int i = 0; i < n_iters; ++i) {
            const int d = i * 64 + lane;
            if (d < head_dim) split_o[sp_idx * head_dim + d] = ov[i];
        }
        if (lane == 0) {
            split_m[sp_idx] = m_max;
            split_l[sp_idx] = l_sum;
        }
    }
}

// Vectorized Stage-2 Split-K Reduce:
//   - Parallel Wave64 DPP m_max + register-cached split weights (0 hw_exp2 in s-loop for splits<=64!)
//   - Full 128-bit float4 loads + 2-split-parallel (HD=128) & 4-split-parallel (HD=64) reduction!
__global__ __launch_bounds__(64, 8)
void std_paged_gqa_stage2_reduce_wave64_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    uint16_t*    __restrict__ out_bf16,
    int32_t                   q_heads_local,
    int32_t                   head_dim,
    int32_t                   num_splits
) {
    const int tok  = int(blockIdx.x);
    const int hq   = int(blockIdx.y);
    const int lane = int(threadIdx.x);

    const int64_t base = (int64_t(tok) * q_heads_local + hq) * num_splits;
    constexpr float kNegInf = -__builtin_inff();

    // Parallel Wave64 m_max & precomputed split weights for fast <=64 splits path!
    float local_m = kNegInf;
    float my_ms   = kNegInf;
    float my_ls   = 0.0f;
    if (num_splits <= 64) {
        if (lane < num_splits) {
            my_ms = split_m[base + lane];
            my_ls = split_l[base + lane];
            if (my_ls > 0.0f && isfinite(my_ms)) local_m = my_ms;
        }
    } else {
        for (int s = lane; s < num_splits; s += 64) {
            const float ms = split_m[base + s];
            const float ls = split_l[base + s];
            if (ls > 0.0f && isfinite(ms) && ms > local_m) local_m = ms;
        }
    }
    const float m_max = wave64_max_dpp(local_m);

    float w_lane = 0.0f;
    float l_fast = 0.0f;
    if (num_splits <= 64 && isfinite(m_max)) {
        if (lane < num_splits && my_ls > 0.0f && isfinite(my_ms)) {
            w_lane = isfinite(my_ms - m_max) ? hw_exp2(my_ms - m_max) : 0.0f;
        }
        l_fast = wave64_sum_dpp(my_ls * w_lane);
    }

    const int64_t out_base = (int64_t(tok) * q_heads_local + hq) * head_dim;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(split_o) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u);

    if (aligned16 && head_dim == 256) {
        float l_tot = 0.0f;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (isfinite(m_max)) {
            if (num_splits <= 64) {
                l_tot = l_fast;
                for (int s = 0; s < num_splits; ++s) {
                    const float w = sybila::kernels::cdna_core::readlane_f32(w_lane, s);
                    if (w <= 0.0f) continue;
                    const float4 so = reinterpret_cast<const float4*>(split_o + (base + s) * 256)[lane];
                    o.x = fmaf(so.x, w, o.x); o.y = fmaf(so.y, w, o.y);
                    o.z = fmaf(so.z, w, o.z); o.w = fmaf(so.w, w, o.w);
                }
            } else {
                for (int s = 0; s < num_splits; ++s) {
                    const float ls = split_l[base + s];
                    const float ms = split_m[base + s];
                    if (ls <= 0.0f || !isfinite(ms)) continue;
                    const float w = isfinite(ms - m_max) ? hw_exp2(ms - m_max) : 0.0f;
                    l_tot = fmaf(ls, w, l_tot);
                    const float4 so = reinterpret_cast<const float4*>(split_o + (base + s) * 256)[lane];
                    o.x = fmaf(so.x, w, o.x); o.y = fmaf(so.y, w, o.y);
                    o.z = fmaf(so.z, w, o.z); o.w = fmaf(so.w, w, o.w);
                }
            }
        }
        const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
        reinterpret_cast<uint2*>(out_bf16 + out_base)[lane] = make_uint2(
            f32x2_to_bf16x2_rne(o.x * inv_l, o.y * inv_l),
            f32x2_to_bf16x2_rne(o.z * inv_l, o.w * inv_l));
        return;
    }

    if (aligned16 && head_dim == 128) {
        // 2 splits in parallel with full 128-bit float4 loads (32 lanes/split)!
        const int half = lane >> 5; // 0 or 1
        const int d4   = lane & 31; // 0..31
        float l_tot = 0.0f;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (isfinite(m_max)) {
            if (num_splits <= 64) {
                l_tot = l_fast;
                for (int s0 = 0; s0 < num_splits; s0 += 2) {
                    const int s = s0 + half;
                    const float w = __shfl(w_lane, (s < num_splits) ? s : 0, 64);
                    if (s < num_splits && w > 0.0f) {
                        const float4 so = reinterpret_cast<const float4*>(split_o + (base + s) * 128)[d4];
                        o.x = fmaf(so.x, w, o.x); o.y = fmaf(so.y, w, o.y);
                        o.z = fmaf(so.z, w, o.z); o.w = fmaf(so.w, w, o.w);
                    }
                }
            } else {
                for (int s0 = 0; s0 < num_splits; s0 += 2) {
                    const int s = s0 + half;
                    if (s < num_splits) {
                        const float ls = split_l[base + s];
                        const float ms = split_m[base + s];
                        if (ls > 0.0f && isfinite(ms)) {
                            const float w = isfinite(ms - m_max) ? hw_exp2(ms - m_max) : 0.0f;
                            l_tot = fmaf(ls, w, l_tot);
                            const float4 so = reinterpret_cast<const float4*>(split_o + (base + s) * 128)[d4];
                            o.x = fmaf(so.x, w, o.x); o.y = fmaf(so.y, w, o.y);
                            o.z = fmaf(so.z, w, o.z); o.w = fmaf(so.w, w, o.w);
                        }
                    }
                }
                l_tot += __shfl_xor(l_tot, 32, 64);
            }
            o.x += __shfl_xor(o.x, 32, 64);
            o.y += __shfl_xor(o.y, 32, 64);
            o.z += __shfl_xor(o.z, 32, 64);
            o.w += __shfl_xor(o.w, 32, 64);
        }
        if (half == 0) {
            const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
            reinterpret_cast<uint2*>(out_bf16 + out_base)[d4] = make_uint2(
                f32x2_to_bf16x2_rne(o.x * inv_l, o.y * inv_l),
                f32x2_to_bf16x2_rne(o.z * inv_l, o.w * inv_l));
        }
        return;
    }

    if (aligned16 && head_dim == 64) {
        // 4 splits in parallel with full 128-bit float4 loads (16 lanes/split)!
        const int grp4 = lane >> 4; // 0..3
        const int d4   = lane & 15; // 0..15
        float l_tot = 0.0f;
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (isfinite(m_max)) {
            if (num_splits <= 64) {
                l_tot = l_fast;
                for (int s0 = 0; s0 < num_splits; s0 += 4) {
                    const int s = s0 + grp4;
                    const float w = __shfl(w_lane, (s < num_splits) ? s : 0, 64);
                    if (s < num_splits && w > 0.0f) {
                        const float4 so = reinterpret_cast<const float4*>(split_o + (base + s) * 64)[d4];
                        o.x = fmaf(so.x, w, o.x); o.y = fmaf(so.y, w, o.y);
                        o.z = fmaf(so.z, w, o.z); o.w = fmaf(so.w, w, o.w);
                    }
                }
            } else {
                for (int s0 = 0; s0 < num_splits; s0 += 4) {
                    const int s = s0 + grp4;
                    if (s < num_splits) {
                        const float ls = split_l[base + s];
                        const float ms = split_m[base + s];
                        if (ls > 0.0f && isfinite(ms)) {
                            const float w = isfinite(ms - m_max) ? hw_exp2(ms - m_max) : 0.0f;
                            l_tot = fmaf(ls, w, l_tot);
                            const float4 so = reinterpret_cast<const float4*>(split_o + (base + s) * 64)[d4];
                            o.x = fmaf(so.x, w, o.x); o.y = fmaf(so.y, w, o.y);
                            o.z = fmaf(so.z, w, o.z); o.w = fmaf(so.w, w, o.w);
                        }
                    }
                }
                l_tot += __shfl_xor(l_tot, 16, 64);
                l_tot += __shfl_xor(l_tot, 32, 64);
            }
            o.x += __shfl_xor(o.x, 16, 64); o.x += __shfl_xor(o.x, 32, 64);
            o.y += __shfl_xor(o.y, 16, 64); o.y += __shfl_xor(o.y, 32, 64);
            o.z += __shfl_xor(o.z, 16, 64); o.z += __shfl_xor(o.z, 32, 64);
            o.w += __shfl_xor(o.w, 16, 64); o.w += __shfl_xor(o.w, 32, 64);
        }
        if (grp4 == 0) {
            const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
            reinterpret_cast<uint2*>(out_bf16 + out_base)[d4] = make_uint2(
                f32x2_to_bf16x2_rne(o.x * inv_l, o.y * inv_l),
                f32x2_to_bf16x2_rne(o.z * inv_l, o.w * inv_l));
        }
        return;
    }

    if (aligned16 && ((head_dim & 3) == 0) && head_dim <= 512) {
        const int hd4 = head_dim >> 2;
        float l_tot = 0.0f;
        float4 o_acc[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
        if (isfinite(m_max)) {
            if (num_splits <= 64) {
                l_tot = l_fast;
                for (int s = 0; s < num_splits; ++s) {
                    const float w = sybila::kernels::cdna_core::readlane_f32(w_lane, s);
                    if (w <= 0.0f) continue;
                    const float4* so4 = reinterpret_cast<const float4*>(split_o + (base + s) * head_dim);
                    if (lane < hd4) {
                        const float4 v0 = so4[lane];
                        o_acc[0].x = fmaf(v0.x, w, o_acc[0].x); o_acc[0].y = fmaf(v0.y, w, o_acc[0].y);
                        o_acc[0].z = fmaf(v0.z, w, o_acc[0].z); o_acc[0].w = fmaf(v0.w, w, o_acc[0].w);
                    }
                    if (lane + 64 < hd4) {
                        const float4 v1 = so4[lane + 64];
                        o_acc[1].x = fmaf(v1.x, w, o_acc[1].x); o_acc[1].y = fmaf(v1.y, w, o_acc[1].y);
                        o_acc[1].z = fmaf(v1.z, w, o_acc[1].z); o_acc[1].w = fmaf(v1.w, w, o_acc[1].w);
                    }
                }
            } else {
                for (int s = 0; s < num_splits; ++s) {
                    const float ls = split_l[base + s];
                    const float ms = split_m[base + s];
                    if (ls <= 0.0f || !isfinite(ms)) continue;
                    const float w = isfinite(ms - m_max) ? hw_exp2(ms - m_max) : 0.0f;
                    l_tot = fmaf(ls, w, l_tot);
                    const float4* so4 = reinterpret_cast<const float4*>(split_o + (base + s) * head_dim);
                    if (lane < hd4) {
                        const float4 v0 = so4[lane];
                        o_acc[0].x = fmaf(v0.x, w, o_acc[0].x); o_acc[0].y = fmaf(v0.y, w, o_acc[0].y);
                        o_acc[0].z = fmaf(v0.z, w, o_acc[0].z); o_acc[0].w = fmaf(v0.w, w, o_acc[0].w);
                    }
                    if (lane + 64 < hd4) {
                        const float4 v1 = so4[lane + 64];
                        o_acc[1].x = fmaf(v1.x, w, o_acc[1].x); o_acc[1].y = fmaf(v1.y, w, o_acc[1].y);
                        o_acc[1].z = fmaf(v1.z, w, o_acc[1].z); o_acc[1].w = fmaf(v1.w, w, o_acc[1].w);
                    }
                }
            }
        }
        const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
        uint2* out2 = reinterpret_cast<uint2*>(out_bf16 + out_base);
        if (lane < hd4) {
            out2[lane] = make_uint2(
                f32x2_to_bf16x2_rne(o_acc[0].x * inv_l, o_acc[0].y * inv_l),
                f32x2_to_bf16x2_rne(o_acc[0].z * inv_l, o_acc[0].w * inv_l));
        }
        if (lane + 64 < hd4) {
            out2[lane + 64] = make_uint2(
                f32x2_to_bf16x2_rne(o_acc[1].x * inv_l, o_acc[1].y * inv_l),
                f32x2_to_bf16x2_rne(o_acc[1].z * inv_l, o_acc[1].w * inv_l));
        }
        return;
    }

    float l_tot = 0.0f;
    float o_acc[8];
    const int n_iters = (head_dim + 63) >> 6;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o_acc[i] = 0.0f;

    if (isfinite(m_max)) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = split_l[base + s];
            const float ms = split_m[base + s];
            if (ls <= 0.0f || !isfinite(ms)) continue;
            const float w = isfinite(ms - m_max) ? hw_exp2(ms - m_max) : 0.0f;
            l_tot = fmaf(ls, w, l_tot);
            const float* so_s = split_o + (base + s) * head_dim;
            for (int i = 0; i < n_iters; ++i) {
                const int d = i * 64 + lane;
                if (d < head_dim) o_acc[i] = fmaf(so_s[d], w, o_acc[i]);
            }
        }
    }

    const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
    for (int i = 0; i < n_iters; ++i) {
        const int d = i * 64 + lane;
        if (d < head_dim) out_bf16[out_base + d] = f32_to_bf16_rne(o_acc[i] * inv_l);
    }
}

// ============================================================================
// 3. True FlashAttention-2 MFMA Prefill Kernel (Bq=64/128 x Bkv=32, 4 Waves/CTA)
//    - Arbitrary GQA ratio (packs up to 128 Q-rows/CTA for HD<=128, 64 for HD=256)
//    - HD in {64, 128, 256}, BF16 & FP8 KV caches
//    - XOR-swizzled disjoint K & V_t LDS (0.00 bank conflicts, <= 32 KiB LDS ->
//      >= 2 CTAs/CU = >= 2 waves/SIMD!) with 2-barrier K/V software pipelining!
//    - Cooperative FP8->FP16 unpack ONCE during load_k_tile / load_v_tile (4x less
//      VALU on gfx90a; native k_fp8 16x16x32 FP8 MFMA kept on gfx942/gfx950!)
//    - Direct kVGain=1024 FP8 P@V MFMA accumulation (0 Float4 dv, 0 AGPR->VGPR stalls!)
//    - Hoisted branchless interior-tile fastpath + wave-uniform alpha==1.0f rescale skip
// ============================================================================
#if defined(__gfx942__) || defined(__gfx950__)
constexpr bool kPrefillNativeFp8 = true;
#else
constexpr bool kPrefillNativeFp8 = false;
#endif

template <int HD, bool KV_FP8>
struct Fa2StdLds;

template <int HD>
struct alignas(16) Fa2StdLds<HD, false> {
    uint2 k_u2[32][HD / 4];   // 4 / 8 / 16 KiB (XOR-swizzled: col ^ (u & 15))
    uint2 v_t_u2[8][HD];      // 4 / 8 / 16 KiB (XOR-swizzled: d ^ (d >> 4))
};

template <int HD>
struct alignas(16) Fa2StdLds<HD, true> {
#if defined(__gfx942__) || defined(__gfx950__)
    uint32_t k_fp8[32][HD / 4]; // 2 / 4 / 8 KiB raw FP8 (native 16x16x32 FP8 MFMA!)
    uint2    v_t_u2[8][HD];     // 4 / 8 / 16 KiB cooperatively unpacked FP16
    float    ksc[2][32];        // 256 B double-buffered K scales
    float    vsc[32];           // 128 B current tile V scales
#else
    uint2    k_u2[32][HD / 4];  // 4 / 8 KiB cooperatively unpacked FP16 (HD=64/128)
    uint2    v_t_u2[8][HD];     // 4 / 8 KiB cooperatively unpacked FP16 (HD=64/128)
    float    ksc[2][32];        // 256 B double-buffered K scales
    float    vsc[32];           // 128 B current tile V scales
#endif
};

#if !defined(__gfx942__) && !defined(__gfx950__)
// Specialization for gfx90a HD=256 FP8: exact 32,768 B (32 KiB) LDS -> 2 CTAs/CU!
// K and V scales are fetched directly from L1 into wave registers via __shfl!
template <>
struct alignas(16) Fa2StdLds<256, true> {
    uint2 k_u2[32][64];  // 16 KiB cooperatively unpacked FP16
    uint2 v_t_u2[8][256];// 16 KiB cooperatively unpacked FP16
};
#endif

template <int HD, int Q_TILES, bool KV_FP8, bool HAS_SOFTCAP>
__global__ __launch_bounds__(256, 2)
void std_paged_gqa_prefill_cdna_kernel(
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
    int32_t                      tok_per_cta,
    int32_t                      h_groups_per_kv,
    float                        attn_scale,
    [[maybe_unused]] float       softcap,
    [[maybe_unused]] float       inv_softcap,
    int32_t                      window_size
) {
    static_assert(HD == 64 || HD == 128 || HD == 256, "FA2 MFMA HD must be 64, 128, or 256");
    static_assert(Q_TILES == 1 || Q_TILES == 2, "FA2 MFMA Q_TILES must be 1 or 2");
    static_assert(sizeof(Fa2StdLds<HD, KV_FP8>) <= 32768, "FA2 LDS must stay <= 32 KiB for 2 CTAs/CU");

    constexpr int     kBq             = Q_TILES * 64; // 64 or 128 Q-rows/CTA
    constexpr int     kBkv            = 32;
    constexpr int     kKS             = HD / 16; // 4, 8, or 16
    constexpr int     kNT             = HD / 16; // 4, 8, or 16
    constexpr int32_t kFp8RowB        = HD + 4;
    constexpr float   kNegInf         = -__builtin_inff();
    constexpr bool    kNativeFp8Mfma  = KV_FP8 && kPrefillNativeFp8;
    constexpr bool    kUseLdsFp8Scales = KV_FP8 && (kPrefillNativeFp8 || (HD < 256));
    [[maybe_unused]] constexpr float kVGain = 1024.0f;
    [[maybe_unused]] constexpr float kSvLo  = 0.25f / kVGain;
    [[maybe_unused]] constexpr float kSvHi  = 32768.0f / kVGain;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6; // 0..3
    const int lane = tid & 63; // 0..63
    const int lcol = lane & 15;
    const int lgrp = lane >> 4;

    const int gqa_ratio = q_heads_local / kv_heads_local;
    const int by        = int(blockIdx.y);
    const int hkv       = by / h_groups_per_kv;
    const int h_sub     = by - hkv * h_groups_per_kv;
    const int h_base    = h_sub * kBq;
    const int h_span    = (gqa_ratio - h_base < kBq) ? (gqa_ratio - h_base) : kBq;

    // Reverse-CTA causal scheduling: launch longest causal CTAs first and shortest last
    // (eliminates causal triangle tail-wave imbalance with 0 extra regs/LDS, 100% bit-exact!).
    const int bx    = (int(gridDim.x) - 1) - int(blockIdx.x);
    const int tok0  = bx * tok_per_cta;
    const int n_tok = (num_tokens - tok0 < tok_per_cta) ? (num_tokens - tok0) : tok_per_cta;
    if (n_tok <= 0) return;

    const int     total_q_rows = n_tok * h_span;
    const int64_t max_pos_bt   = int64_t(bt_stride) * kKvBlockSize;

    int32_t my_req[Q_TILES];
    int64_t my_q_pos[Q_TILES];
    int64_t my_j_low[Q_TILES];
    bool    my_valid[Q_TILES];
    int     my_tok_q[Q_TILES];
    int     my_hq_q[Q_TILES];

    #pragma unroll
    for (int qt = 0; qt < Q_TILES; ++qt) {
        const int  qr  = wave * (Q_TILES * 16) + qt * 16 + lcol;
        const bool rv  = (qr < total_q_rows);
        const int  tl  = rv ? (qr / h_span) : 0;
        const int  hl  = rv ? (qr - tl * h_span) : 0;
        const int  tk  = tok0 + tl;
        const int  hq  = hkv * gqa_ratio + h_base + hl;
        const int32_t rq = rv ? token_to_req_slot[tk] : -1;
        const int64_t qp = (rv && rq >= 0) ? positions[tk] : -1LL;
        my_tok_q[qt] = tk;
        my_hq_q[qt]  = hq;
        my_req[qt]   = rq;
        my_q_pos[qt] = qp;
        my_valid[qt] = rv && (rq >= 0) && (qp >= 0);
        my_j_low[qt] = (window_size > 0 && qp >= window_size) ? (qp - int64_t(window_size) + 1LL) : 0LL;
    }

    // Inspect unique requests across [tok0 .. tok0 + n_tok - 1]
    const int32_t req0 = token_to_req_slot[tok0];
    bool all_same_req  = (req0 >= 0);
    int64_t cta_max_p  = -1LL;
    int64_t cta_min_p  = (1LL << 60);
    for (int t = 0; t < n_tok; ++t) {
        const int32_t r = token_to_req_slot[tok0 + t];
        const int64_t p = positions[tok0 + t];
        if (r != req0 || r < 0) all_same_req = false;
        if (p >= 0) {
            if (p > cta_max_p) cta_max_p = p;
            if (p < cta_min_p) cta_min_p = p;
        }
    }

    // Load wave's Q_TILES x 16 Q-rows directly into registers (0 LDS, 0 prologue barriers!)
    const float q_mul = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2E);

    [[maybe_unused]] Bf16x4  q_bf[Q_TILES][KV_FP8 ? 1 : kKS];
    [[maybe_unused]] Fp16x4  q_fp[Q_TILES][(KV_FP8 && !kNativeFp8Mfma) ? kKS : 1];
    [[maybe_unused]] int64_t q_f8[Q_TILES][kNativeFp8Mfma ? (HD / 32) : 1];
    float                    q_scale[Q_TILES];

    #pragma unroll
    for (int qt = 0; qt < Q_TILES; ++qt) {
        q_scale[qt] = q_mul;
        const uint2* q_u2 = my_valid[qt]
            ? reinterpret_cast<const uint2*>(q_bf16 + (int64_t(my_tok_q[qt]) * q_heads_local + my_hq_q[qt]) * HD)
            : nullptr;
        if constexpr (!KV_FP8) {
            #pragma unroll
            for (int ks = 0; ks < kKS; ++ks) {
                const uint2 qu = my_valid[qt] ? q_u2[ks * 4 + lgrp] : make_uint2(0u, 0u);
                q_bf[qt][ks] = __builtin_bit_cast(Bf16x4, qu);
            }
        } else if constexpr (kNativeFp8Mfma) {
            float f_buf[kKS][4];
            float amax = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < kKS; ++ks) {
                const uint2 qu = my_valid[qt] ? q_u2[ks * 4 + lgrp] : make_uint2(0u, 0u);
                f_buf[ks][0] = bf16_lo_to_f32(qu.x);
                f_buf[ks][1] = bf16_hi_to_f32(qu.x);
                f_buf[ks][2] = bf16_lo_to_f32(qu.y);
                f_buf[ks][3] = bf16_hi_to_f32(qu.y);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f_buf[ks][0]), fabsf(f_buf[ks][1])),
                                         fmaxf(fabsf(f_buf[ks][2]), fabsf(f_buf[ks][3]))));
            }
            amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
            amax = fmaxf(amax, __shfl_xor(amax, 32, 64));
            const float qs  = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 0.0f && isfinite(amax)) ? (1.0f / qs) : 0.0f;
#if defined(__gfx942__)
            q_scale[qt] = qs * q_mul * 4.0f;
#else
            q_scale[qt] = qs * q_mul;
#endif
            #pragma unroll
            for (int ks32 = 0; ks32 < HD / 32; ++ks32) {
                const int k0 = ks32 * 2;
                const int k1 = k0 + 1;
                uint32_t w0 =
                    uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k0][0] * inv, -448.0f), 448.0f))) |
                    (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k0][1] * inv, -448.0f), 448.0f))) << 8) |
                    (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k0][2] * inv, -448.0f), 448.0f))) << 16) |
                    (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k0][3] * inv, -448.0f), 448.0f))) << 24);
                uint32_t w1 =
                    uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k1][0] * inv, -448.0f), 448.0f))) |
                    (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k1][1] * inv, -448.0f), 448.0f))) << 8) |
                    (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k1][2] * inv, -448.0f), 448.0f))) << 16) |
                    (uint32_t(f32_to_fp8_e4m3fn_rne(fminf(fmaxf(f_buf[k1][3] * inv, -448.0f), 448.0f))) << 24);
#if defined(__gfx942__)
                w0 = sanitize_fp8_fnuz_u32(w0);
                w1 = sanitize_fp8_fnuz_u32(w1);
#endif
                q_f8[qt][ks32] = int64_t(uint64_t(w0) | (uint64_t(w1) << 32));
            }
        } else {
            float f_buf[kKS][4];
            float amax = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < kKS; ++ks) {
                const uint2 qu = my_valid[qt] ? q_u2[ks * 4 + lgrp] : make_uint2(0u, 0u);
                f_buf[ks][0] = bf16_lo_to_f32(qu.x);
                f_buf[ks][1] = bf16_hi_to_f32(qu.x);
                f_buf[ks][2] = bf16_lo_to_f32(qu.y);
                f_buf[ks][3] = bf16_hi_to_f32(qu.y);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f_buf[ks][0]), fabsf(f_buf[ks][1])),
                                         fmaxf(fabsf(f_buf[ks][2]), fabsf(f_buf[ks][3]))));
            }
            amax = fmaxf(amax, __shfl_xor(amax, 16, 64));
            amax = fmaxf(amax, __shfl_xor(amax, 32, 64));
            const float qs  = (amax > 0.0f && isfinite(amax)) ? ceil_pow2_ue8m0(amax) : 1.0f;
            const float inv = 1.0f / qs;
            q_scale[qt] = qs * q_mul;
            #pragma unroll
            for (int ks = 0; ks < kKS; ++ks) {
                q_fp[qt][ks] = Fp16x4{
                    (_Float16)(f_buf[ks][0] * inv),
                    (_Float16)(f_buf[ks][2] * inv),
                    (_Float16)(f_buf[ks][1] * inv),
                    (_Float16)(f_buf[ks][3] * inv)
                };
            }
        }
    }

    __shared__ Fa2StdLds<HD, KV_FP8> smem;

    Float4 o_acc[Q_TILES][kNT];
    float  m_cur[Q_TILES];
    float  l_cur[Q_TILES];
    #pragma unroll
    for (int qt = 0; qt < Q_TILES; ++qt) {
        m_cur[qt] = kNegInf;
        l_cur[qt] = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < kNT; ++nt) o_acc[qt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    [[maybe_unused]] const uint8_t* k_u8 = static_cast<const uint8_t*>(k_cache_ptr);
    [[maybe_unused]] const uint8_t* v_u8 = static_cast<const uint8_t*>(v_cache_ptr);
    [[maybe_unused]] const uint4*   k_u4 = static_cast<const uint4*>(k_cache_ptr);
    [[maybe_unused]] const uint2*   v_u2 = static_cast<const uint2*>(v_cache_ptr);

    // Cooperative K-tile loader for 32 contiguous KV tokens starting at ptok0 (within 1 physical block!)
    auto load_k_tile = [&](int64_t ptok0, int32_t valid_u, [[maybe_unused]] int sc_slot) {
        if constexpr (KV_FP8) {
            constexpr int kCols = HD / 4; // 16, 32, or 64 uint32s/row
            const int total_w = 32 * kCols;
            for (int idx = tid; idx < total_w; idx += 256) {
                const int u = idx / kCols;
                const int c = idx - u * kCols;
                uint32_t w = 0u;
                if (u < valid_u) {
                    const uint8_t* kr = k_u8 + (ptok0 + u) * kFp8RowB;
                    w = reinterpret_cast<const uint32_t*>(kr)[c];
#if defined(__gfx942__)
                    w = sanitize_fp8_fnuz_u32(w);
#endif
                }
#if defined(__gfx942__) || defined(__gfx950__)
                smem.k_fp8[u][c ^ (u & 15)] = w;
#else
                // Cooperative FP8->FP16 unpack ONCE into smem.k_u2 (4x less unpack VALU!)
                smem.k_u2[u][c ^ (u & 15)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(w));
#endif
            }
            if constexpr (kUseLdsFp8Scales) {
                if (tid < 32) {
                    smem.ksc[sc_slot][tid] = (tid < valid_u)
                        ? *reinterpret_cast<const float*>(k_u8 + (ptok0 + tid) * kFp8RowB + HD)
                        : 0.0f;
                }
            }
        } else {
            // 128-bit coalesced uint4 K loads (1/2/4 loads per thread for HD=64/128/256!)
            constexpr int kCols4 = HD / 8; // 8, 16, or 32 uint4s/row
            const int total_u4 = 32 * kCols4;
            for (int idx = tid; idx < total_u4; idx += 256) {
                const int u  = idx / kCols4;
                const int c4 = idx - u * kCols4;
                const uint4 v = (u < valid_u)
                    ? k_u4[(ptok0 + u) * kCols4 + c4]
                    : make_uint4(0u, 0u, 0u, 0u);
                const int c2  = c4 * 2;
                const int u15 = u & 15;
                smem.k_u2[u][(c2 + 0) ^ u15] = make_uint2(v.x, v.y);
                smem.k_u2[u][(c2 + 1) ^ u15] = make_uint2(v.z, v.w);
            }
        }
    };

    // (V-tile loader for HD<=128 is split into issue/commit around Softmax below;
    //  HD==256 writes directly in Step 2 to keep peak VGPRs well within 2-CTA/CU budget.)

    const int num_req_passes = all_same_req ? 1 : n_tok;

    for (int rp = 0; rp < num_req_passes; ++rp) {
        int32_t cur_req   = req0;
        int64_t cur_max_p = cta_max_p;
        int64_t cur_min_p = cta_min_p;
        if (!all_same_req) {
            const int tk_rp = tok0 + rp;
            cur_req = token_to_req_slot[tk_rp];
            if (cur_req < 0) continue;
            bool seen = false;
            for (int prev = 0; prev < rp; ++prev) {
                if (token_to_req_slot[tok0 + prev] == cur_req) seen = true;
            }
            if (seen) continue;
            cur_max_p = -1LL;
            cur_min_p = (1LL << 60);
            for (int t = rp; t < n_tok; ++t) {
                if (token_to_req_slot[tok0 + t] == cur_req) {
                    const int64_t p = positions[tok0 + t];
                    if (p >= 0) {
                        if (p > cur_max_p) cur_max_p = p;
                        if (p < cur_min_p) cur_min_p = p;
                    }
                }
            }
        }
        if (cur_req < 0 || cur_max_p < 0) continue;

        bool my_req_active[Q_TILES];
        #pragma unroll
        for (int qt = 0; qt < Q_TILES; ++qt) {
            my_req_active[qt] = my_valid[qt] && (my_req[qt] == cur_req);
        }

        const int32_t* bt_row        = block_table + int64_t(cur_req) * bt_stride;
        const int64_t  j_upper       = (cur_max_p < max_pos_bt) ? (cur_max_p + 1LL) : max_pos_bt;
        const int64_t  cur_max_j_low = (window_size > 0 && cur_max_p >= window_size)
            ? (cur_max_p - int64_t(window_size) + 1LL) : 0LL;
        const int64_t  unmasked_hi   = (cur_min_p < j_upper - 1LL) ? cur_min_p : (j_upper - 1LL);
        int64_t j_lower = (window_size > 0 && cur_min_p >= window_size)
            ? (cur_min_p - int64_t(window_size) + 1LL) : 0LL;
        if (j_lower > j_upper) j_lower = j_upper;

        auto find_next_valid_tile = [&](int64_t tb) -> int64_t {
            while (tb < j_upper) {
                const int64_t lblk = tb >> 6;
                if (lblk >= 0 && lblk < bt_stride && bt_row[lblk] >= 0) return tb;
                tb += kBkv;
            }
            return j_upper;
        };

        int64_t cur_tb = find_next_valid_tile(j_lower & ~31LL);
        if (cur_tb >= j_upper) continue;

        // Software-pipelined prologue: load first valid K tile
        [[maybe_unused]] int sc_cur = 0;
        {
            const int32_t pblk  = bt_row[cur_tb >> 6];
            const int64_t ptok0 = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (cur_tb & 63);
            const int32_t vu    = int32_t((j_upper - cur_tb < kBkv) ? (j_upper - cur_tb) : kBkv);
            load_k_tile(ptok0, vu, sc_cur);
        }
        __syncthreads();

        while (cur_tb < j_upper) {
            const int32_t pblk_cur  = bt_row[cur_tb >> 6];
            const int64_t ptok0_cur = ((int64_t(pblk_cur) * kv_heads_local + hkv) * kKvBlockSize) + (cur_tb & 63);
            const int32_t vu_cur    = int32_t((j_upper - cur_tb < kBkv) ? (j_upper - cur_tb) : kBkv);
            const int64_t nxt_tb    = find_next_valid_tile(cur_tb + kBkv);

            // 1. K @ Q^T (reads each K tile ONCE from LDS across all Q_TILES!)
            Float4 qk0[Q_TILES], qk1[Q_TILES];
            #pragma unroll
            for (int qt = 0; qt < Q_TILES; ++qt) {
                qk0[qt] = {0.f, 0.f, 0.f, 0.f};
                qk1[qt] = {0.f, 0.f, 0.f, 0.f};
            }
            if constexpr (!KV_FP8) {
                #pragma unroll
                for (int ks = 0; ks < kKS; ks += 2) {
                    const Bf16x4 ka0 = __builtin_bit_cast(Bf16x4, smem.k_u2[lcol     ][(ks * 4 + lgrp) ^ lcol]);
                    const Bf16x4 ka1 = __builtin_bit_cast(Bf16x4, smem.k_u2[lcol     ][((ks + 1) * 4 + lgrp) ^ lcol]);
                    const Bf16x4 kb0 = __builtin_bit_cast(Bf16x4, smem.k_u2[lcol + 16][(ks * 4 + lgrp) ^ lcol]);
                    const Bf16x4 kb1 = __builtin_bit_cast(Bf16x4, smem.k_u2[lcol + 16][((ks + 1) * 4 + lgrp) ^ lcol]);
                    #pragma unroll
                    for (int qt = 0; qt < Q_TILES; ++qt) {
                        qk0[qt] = mfma_bf16_k32_pair(ka0, ka1, q_bf[qt][ks], q_bf[qt][ks + 1], qk0[qt]);
                        qk1[qt] = mfma_bf16_k32_pair(kb0, kb1, q_bf[qt][ks], q_bf[qt][ks + 1], qk1[qt]);
                    }
                }
            } else {
#if defined(__gfx942__) || defined(__gfx950__)
                #pragma unroll
                for (int ks32 = 0; ks32 < HD / 32; ++ks32) {
                    const int c0 = ks32 * 8 + lgrp;
                    const int c1 = c0 + 4;
                    const uint32_t ka0 = smem.k_fp8[lcol     ][c0 ^ lcol];
                    const uint32_t ka1 = smem.k_fp8[lcol     ][c1 ^ lcol];
                    const uint32_t kb0 = smem.k_fp8[lcol + 16][c0 ^ lcol];
                    const uint32_t kb1 = smem.k_fp8[lcol + 16][c1 ^ lcol];
                    const long la = static_cast<long>(uint64_t(ka0) | (uint64_t(ka1) << 32));
                    const long lb = static_cast<long>(uint64_t(kb0) | (uint64_t(kb1) << 32));
                    #pragma unroll
                    for (int qt = 0; qt < Q_TILES; ++qt) {
                        qk0[qt] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(la, static_cast<long>(q_f8[qt][ks32]), qk0[qt], 0, 0, 0);
                        qk1[qt] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(lb, static_cast<long>(q_f8[qt][ks32]), qk1[qt], 0, 0, 0);
                    }
                }
#else
                // Cooperative FP8->FP16 already unpacked ONCE in load_k_tile! ZERO unpack VALU here!
                #pragma unroll
                for (int ks = 0; ks < kKS; ks += 2) {
                    const Fp16x4 ka0 = __builtin_bit_cast(Fp16x4, smem.k_u2[lcol     ][(ks * 4 + lgrp) ^ lcol]);
                    const Fp16x4 ka1 = __builtin_bit_cast(Fp16x4, smem.k_u2[lcol     ][((ks + 1) * 4 + lgrp) ^ lcol]);
                    const Fp16x4 kb0 = __builtin_bit_cast(Fp16x4, smem.k_u2[lcol + 16][(ks * 4 + lgrp) ^ lcol]);
                    const Fp16x4 kb1 = __builtin_bit_cast(Fp16x4, smem.k_u2[lcol + 16][((ks + 1) * 4 + lgrp) ^ lcol]);
                    #pragma unroll
                    for (int qt = 0; qt < Q_TILES; ++qt) {
                        qk0[qt] = mfma_f16_k32_pair(ka0, ka1, q_fp[qt][ks], q_fp[qt][ks + 1], qk0[qt]);
                        qk1[qt] = mfma_f16_k32_pair(kb0, kb1, q_fp[qt][ks], q_fp[qt][ks + 1], qk1[qt]);
                    }
                }
#endif
            }

            // 2. Issue current tile's V global loads (overlapped with Softmax for HD<=128!)
            [[maybe_unused]] uint32_t v_raw_u32[4] = {0u, 0u, 0u, 0u};
            [[maybe_unused]] uint2    v_raw_u2[4]  = {
                make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u)
            };
            [[maybe_unused]] float    v_sc_tmp = 0.0f;
            if constexpr (HD == 256) {
                if constexpr (KV_FP8) {
                    if constexpr (kUseLdsFp8Scales) {
                        if (tid < 32) {
                            smem.vsc[tid] = (tid < vu_cur)
                                ? *reinterpret_cast<const float*>(v_u8 + (ptok0_cur + tid) * kFp8RowB + HD)
                                : 0.0f;
                        }
                    }
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const int g = wave * 2 + b;
                        uint32_t vw[4] = {0u, 0u, 0u, 0u};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int u = g * 4 + r;
                            if (u < vu_cur) {
                                vw[r] = reinterpret_cast<const uint32_t*>(v_u8 + (ptok0_cur + u) * kFp8RowB)[lane];
                            }
                        }
                        const uint4 tr = transpose_4x4_bytes_u32(vw[0], vw[1], vw[2], vw[3]);
                        const int d0 = lane * 4;
                        smem.v_t_u2[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.x));
                        smem.v_t_u2[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.y));
                        smem.v_t_u2[g][(d0 + 2) ^ ((d0 + 2) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.z));
                        smem.v_t_u2[g][(d0 + 3) ^ ((d0 + 3) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.w));
                    }
                } else {
                    #pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        const int g = wave * 2 + b;
                        uint2 vw[4] = {make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u), make_uint2(0u, 0u)};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int u = g * 4 + r;
                            if (u < vu_cur) vw[r] = v_u2[(ptok0_cur + u) * 64 + lane];
                        }
                        uint2 t0, t1, t2, t3;
                        transpose_4x4_bf16_u2(vw[0], vw[1], vw[2], vw[3], t0, t1, t2, t3);
                        const int d0 = lane * 4;
                        smem.v_t_u2[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = t0;
                        smem.v_t_u2[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = t1;
                        smem.v_t_u2[g][(d0 + 2) ^ ((d0 + 2) >> 4)] = t2;
                        smem.v_t_u2[g][(d0 + 3) ^ ((d0 + 3) >> 4)] = t3;
                    }
                }
            } else if constexpr (KV_FP8) {
                if constexpr (kUseLdsFp8Scales) {
                    if (tid < 32 && tid < vu_cur) {
                        v_sc_tmp = *reinterpret_cast<const float*>(v_u8 + (ptok0_cur + tid) * kFp8RowB + HD);
                    }
                }
                if constexpr (HD == 128) {
                    const int g  = tid >> 5;
                    const int hl = tid & 31;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int u = g * 4 + r;
                        if (u < vu_cur) {
                            v_raw_u32[r] = reinterpret_cast<const uint32_t*>(v_u8 + (ptok0_cur + u) * kFp8RowB)[hl];
                        }
                    }
                } else {
                    if (tid < 128) {
                        const int g  = tid >> 4;
                        const int ql = tid & 15;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int u = g * 4 + r;
                            if (u < vu_cur) {
                                v_raw_u32[r] = reinterpret_cast<const uint32_t*>(v_u8 + (ptok0_cur + u) * kFp8RowB)[ql];
                            }
                        }
                    }
                }
            } else {
                if constexpr (HD == 128) {
                    const int g  = tid >> 5;
                    const int hl = tid & 31;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int u = g * 4 + r;
                        if (u < vu_cur) v_raw_u2[r] = v_u2[(ptok0_cur + u) * 32 + hl];
                    }
                } else {
                    const int g  = tid >> 5;
                    const int hl = tid & 31;
                    const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache_ptr);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int u = g * 4 + r;
                        if (u < vu_cur) v_raw_u32[r] = v_u32[(ptok0_cur + u) * 32 + hl];
                    }
                }
            }

            // 3. Register-Only Online Softmax (100% overlapped with V HBM loads for HD<=128!)
            //    Hoisted wave-uniform interior-tile fastpath skips all 64-bit mask ops on >99% tiles!
            const bool unmasked_tile = (cur_tb >= cur_max_j_low) && (cur_tb + 31LL <= unmasked_hi);
            const int64_t kv0_base   = cur_tb + lgrp * 4;
            const int64_t kv1_base   = cur_tb + 16 + lgrp * 4;

            [[maybe_unused]] float ks0[4], ks1[4];
            if constexpr (KV_FP8) {
                if constexpr (kUseLdsFp8Scales) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        ks0[r] = smem.ksc[sc_cur][lgrp * 4 + r];
                        ks1[r] = smem.ksc[sc_cur][16 + lgrp * 4 + r];
                    }
                } else {
                    const float ksc_lane = (lane < vu_cur)
                        ? *reinterpret_cast<const float*>(k_u8 + (ptok0_cur + lane) * kFp8RowB + HD)
                        : 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        ks0[r] = __shfl(ksc_lane, lgrp * 4 + r, 64);
                        ks1[r] = __shfl(ksc_lane, 16 + lgrp * 4 + r, 64);
                    }
                }
            }

            [[maybe_unused]] Bf16x4 pb0[Q_TILES], pb1[Q_TILES];
            [[maybe_unused]] float  pf_p0[KV_FP8 ? Q_TILES : 1][KV_FP8 ? 4 : 1];
            [[maybe_unused]] float  pf_p1[KV_FP8 ? Q_TILES : 1][KV_FP8 ? 4 : 1];

            #pragma unroll
            for (int qt = 0; qt < Q_TILES; ++qt) {
                float sc0[4], sc1[4];
                bool  ok0[4], ok1[4];
                float m_tile = kNegInf;

                if (unmasked_tile) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        float s0 = qk0[qt][r] * q_scale[qt];
                        float s1 = qk1[qt][r] * q_scale[qt];
                        if constexpr (KV_FP8) {
                            s0 *= ks0[r];
                            s1 *= ks1[r];
                        }
                        if constexpr (HAS_SOFTCAP) {
                            s0 = (softcap * tanhf(s0 * inv_softcap)) * kLog2E;
                            s1 = (softcap * tanhf(s1 * inv_softcap)) * kLog2E;
                        }
                        ok0[r] = my_req_active[qt] && isfinite(s0);
                        ok1[r] = my_req_active[qt] && isfinite(s1);
                        sc0[r] = ok0[r] ? s0 : kNegInf;
                        sc1[r] = ok1[r] ? s1 : kNegInf;
                        m_tile = fmaxf(m_tile, fmaxf(sc0[r], sc1[r]));
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        float s0 = qk0[qt][r] * q_scale[qt];
                        float s1 = qk1[qt][r] * q_scale[qt];
                        if constexpr (KV_FP8) {
                            s0 *= ks0[r];
                            s1 *= ks1[r];
                        }
                        if constexpr (HAS_SOFTCAP) {
                            s0 = (softcap * tanhf(s0 * inv_softcap)) * kLog2E;
                            s1 = (softcap * tanhf(s1 * inv_softcap)) * kLog2E;
                        }
                        ok0[r] = my_req_active[qt] && (kv0_base + r >= my_j_low[qt]) && (kv0_base + r <= my_q_pos[qt]) &&
                                 (kv0_base + r < j_upper) && isfinite(s0);
                        ok1[r] = my_req_active[qt] && (kv1_base + r >= my_j_low[qt]) && (kv1_base + r <= my_q_pos[qt]) &&
                                 (kv1_base + r < j_upper) && isfinite(s1);
                        sc0[r] = ok0[r] ? s0 : kNegInf;
                        sc1[r] = ok1[r] ? s1 : kNegInf;
                        m_tile = fmaxf(m_tile, fmaxf(sc0[r], sc1[r]));
                    }
                }

                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 64));
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 32, 64));

                const float m_new = isfinite(m_tile) ? fmaxf(m_cur[qt], m_tile) : m_cur[qt];
                const float alpha = (!my_req_active[qt])
                    ? 1.0f
                    : ((m_cur[qt] == kNegInf || !isfinite(m_new))
                        ? 0.0f
                        : (isfinite(m_cur[qt] - m_new) ? hw_exp2(m_cur[qt] - m_new) : 0.0f));

                float p0[4], p1[4];
                float sum_p = 0.0f;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    p0[r] = (ok0[r] && isfinite(m_new)) ? hw_exp2(sc0[r] - m_new) : 0.0f;
                    p1[r] = (ok1[r] && isfinite(m_new)) ? hw_exp2(sc1[r] - m_new) : 0.0f;
                    sum_p += p0[r] + p1[r];
                }
                sum_p += __shfl_xor(sum_p, 16, 64);
                sum_p += __shfl_xor(sum_p, 32, 64);
                if (my_req_active[qt]) {
                    l_cur[qt] = fmaf(l_cur[qt], alpha, sum_p);
                    m_cur[qt] = m_new;
                }

                // Skip o_acc AGPR->VGPR->AGPR rescale on >95% of tiles when all rows have alpha==1!
                if (__any(alpha != 1.0f)) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const float ah = __shfl(alpha, lgrp * 4 + r, 64);
                        #pragma unroll
                        for (int nt = 0; nt < kNT; ++nt) o_acc[qt][nt][r] *= ah;
                    }
                }

                if constexpr (KV_FP8) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        pf_p0[qt][r] = p0[r];
                        pf_p1[qt][r] = p1[r];
                    }
                } else {
                    pb0[qt] = __builtin_bit_cast(Bf16x4, make_uint2(
                        finite_f32x2_to_bf16x2_rne(p0[0], p0[1]),
                        finite_f32x2_to_bf16x2_rne(p0[2], p0[3])));
                    pb1[qt] = __builtin_bit_cast(Bf16x4, make_uint2(
                        finite_f32x2_to_bf16x2_rne(p1[0], p1[1]),
                        finite_f32x2_to_bf16x2_rne(p1[2], p1[3])));
                }
            }

            // 3b. Commit prefetched V into disjoint smem.v_t_u2 (HD<=128, data arrived during Softmax!)
            if constexpr (HD < 256) {
                if constexpr (KV_FP8) {
                    if constexpr (kUseLdsFp8Scales) {
                        if (tid < 32) smem.vsc[tid] = v_sc_tmp;
                    }
                    if constexpr (HD == 128) {
                        const int g  = tid >> 5;
                        const int d0 = (tid & 31) * 4;
                        const uint4 tr = transpose_4x4_bytes_u32(v_raw_u32[0], v_raw_u32[1], v_raw_u32[2], v_raw_u32[3]);
                        smem.v_t_u2[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.x));
                        smem.v_t_u2[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.y));
                        smem.v_t_u2[g][(d0 + 2) ^ ((d0 + 2) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.z));
                        smem.v_t_u2[g][(d0 + 3) ^ ((d0 + 3) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.w));
                    } else {
                        if (tid < 128) {
                            const int g  = tid >> 4;
                            const int d0 = (tid & 15) * 4;
                            const uint4 tr = transpose_4x4_bytes_u32(v_raw_u32[0], v_raw_u32[1], v_raw_u32[2], v_raw_u32[3]);
                            smem.v_t_u2[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.x));
                            smem.v_t_u2[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.y));
                            smem.v_t_u2[g][(d0 + 2) ^ ((d0 + 2) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.z));
                            smem.v_t_u2[g][(d0 + 3) ^ ((d0 + 3) >> 4)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(tr.w));
                        }
                    }
                } else {
                    if constexpr (HD == 128) {
                        const int g  = tid >> 5;
                        const int d0 = (tid & 31) * 4;
                        uint2 t0, t1, t2, t3;
                        transpose_4x4_bf16_u2(v_raw_u2[0], v_raw_u2[1], v_raw_u2[2], v_raw_u2[3], t0, t1, t2, t3);
                        smem.v_t_u2[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = t0;
                        smem.v_t_u2[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = t1;
                        smem.v_t_u2[g][(d0 + 2) ^ ((d0 + 2) >> 4)] = t2;
                        smem.v_t_u2[g][(d0 + 3) ^ ((d0 + 3) >> 4)] = t3;
                    } else {
                        const int g  = tid >> 5;
                        const int d0 = (tid & 31) * 2;
                        const uint2 t0 = make_uint2((v_raw_u32[0] & 0xFFFFu) | (v_raw_u32[1] << 16),
                                                    (v_raw_u32[2] & 0xFFFFu) | (v_raw_u32[3] << 16));
                        const uint2 t1 = make_uint2((v_raw_u32[0] >> 16) | (v_raw_u32[1] & 0xFFFF0000u),
                                                    (v_raw_u32[2] >> 16) | (v_raw_u32[3] & 0xFFFF0000u));
                        smem.v_t_u2[g][(d0 + 0) ^ ((d0 + 0) >> 4)] = t0;
                        smem.v_t_u2[g][(d0 + 1) ^ ((d0 + 1) >> 4)] = t1;
                    }
                }
            }

            // BARRIER #1: V_t + vsc ready, and all waves finished reading cur K!
            __syncthreads();

            // 4. Issue NEXT tile's K global loads (100% overlapped with P@V for HD<=128!)
            [[maybe_unused]] const int sc_nxt = sc_cur ^ 1;
            const bool has_nxt = (nxt_tb < j_upper);
            [[maybe_unused]] uint32_t k_raw_u32[4] = {0u, 0u, 0u, 0u};
            [[maybe_unused]] uint4    k_raw_u4[2]  = {
                make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)
            };
            [[maybe_unused]] float    k_sc_tmp = 0.0f;
            if (has_nxt) {
                const int32_t pblk_n  = bt_row[nxt_tb >> 6];
                const int64_t ptok0_n = ((int64_t(pblk_n) * kv_heads_local + hkv) * kKvBlockSize) + (nxt_tb & 63);
                const int32_t vu_n    = int32_t((j_upper - nxt_tb < kBkv) ? (j_upper - nxt_tb) : kBkv);
                if constexpr (HD == 256) {
                    load_k_tile(ptok0_n, vu_n, sc_nxt);
                } else if constexpr (KV_FP8) {
                    if constexpr (kUseLdsFp8Scales) {
                        if (tid < 32 && tid < vu_n) {
                            k_sc_tmp = *reinterpret_cast<const float*>(k_u8 + (ptok0_n + tid) * kFp8RowB + HD);
                        }
                    }
                    if constexpr (HD == 128) {
                        const int u_base = tid >> 5;
                        const int c      = tid & 31;
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int u = p * 8 + u_base;
                            if (u < vu_n) {
                                k_raw_u32[p] = reinterpret_cast<const uint32_t*>(k_u8 + (ptok0_n + u) * kFp8RowB)[c];
                            }
                        }
                    } else {
                        const int u_base = tid >> 4;
                        const int c      = tid & 15;
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int u = p * 16 + u_base;
                            if (u < vu_n) {
                                k_raw_u32[p] = reinterpret_cast<const uint32_t*>(k_u8 + (ptok0_n + u) * kFp8RowB)[c];
                            }
                        }
                    }
                } else {
                    if constexpr (HD == 128) {
                        const int u_base = tid >> 4;
                        const int c4     = tid & 15;
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int u = p * 16 + u_base;
                            if (u < vu_n) k_raw_u4[p] = k_u4[(ptok0_n + u) * 16 + c4];
                        }
                    } else {
                        const int u  = tid >> 3;
                        const int c4 = tid & 7;
                        if (u < vu_n) k_raw_u4[0] = k_u4[(ptok0_n + u) * 8 + c4];
                    }
                }
            }

            // 5. P @ V (reads each V_t tile ONCE from LDS across all Q_TILES; overlapped w/ next K!)
            if constexpr (KV_FP8) {
                float vs0[4], vs1[4];
                float sv_max = 0.0f;
                if constexpr (kUseLdsFp8Scales) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        vs0[r] = smem.vsc[lgrp * 4 + r];
                        vs1[r] = smem.vsc[16 + lgrp * 4 + r];
                        sv_max = fmaxf(sv_max, fmaxf(vs0[r], vs1[r]));
                    }
                } else {
                    const float vsc_lane = (lane < vu_cur)
                        ? *reinterpret_cast<const float*>(v_u8 + (ptok0_cur + lane) * kFp8RowB + HD)
                        : 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        vs0[r] = __shfl(vsc_lane, lgrp * 4 + r, 64);
                        vs1[r] = __shfl(vsc_lane, 16 + lgrp * 4 + r, 64);
                        sv_max = fmaxf(sv_max, fmaxf(vs0[r], vs1[r]));
                    }
                }
                sv_max = fmaxf(sv_max, __shfl_xor(sv_max, 16, 64));
                sv_max = fmaxf(sv_max, __shfl_xor(sv_max, 32, 64));

                if (sv_max >= kSvLo && sv_max <= kSvHi) {
                    // Direct accumulation into o_acc (0 Float4 dv, 0 fmaf, 0 unpack VALU!)
                    Fp16x4 pf0[Q_TILES], pf1[Q_TILES];
                    #pragma unroll
                    for (int qt = 0; qt < Q_TILES; ++qt) {
                        pf0[qt] = {
                            (_Float16)(pf_p0[qt][0] * (vs0[0] * kVGain)),
                            (_Float16)(pf_p0[qt][2] * (vs0[2] * kVGain)),
                            (_Float16)(pf_p0[qt][1] * (vs0[1] * kVGain)),
                            (_Float16)(pf_p0[qt][3] * (vs0[3] * kVGain))
                        };
                        pf1[qt] = {
                            (_Float16)(pf_p1[qt][0] * (vs1[0] * kVGain)),
                            (_Float16)(pf_p1[qt][2] * (vs1[2] * kVGain)),
                            (_Float16)(pf_p1[qt][1] * (vs1[1] * kVGain)),
                            (_Float16)(pf_p1[qt][3] * (vs1[3] * kVGain))
                        };
                    }
                    #pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const int d  = nt * 16 + lcol;
                        const int ds = d ^ nt;
                        const Fp16x4 va = __builtin_bit_cast(Fp16x4, smem.v_t_u2[lgrp    ][ds]);
                        const Fp16x4 vb = __builtin_bit_cast(Fp16x4, smem.v_t_u2[lgrp + 4][ds]);
                        #pragma unroll
                        for (int qt = 0; qt < Q_TILES; ++qt) {
                            o_acc[qt][nt] = mfma_f16_k32_pair(pf0[qt], pf1[qt], va, vb, o_acc[qt][nt]);
                        }
                    }
                } else if (sv_max > 0.0f && isfinite(sv_max)) {
                    const float inv_sv = 1.0f / sv_max;
                    const float sc_out = sv_max * kVGain;
                    Fp16x4 pf0[Q_TILES], pf1[Q_TILES];
                    #pragma unroll
                    for (int qt = 0; qt < Q_TILES; ++qt) {
                        pf0[qt] = {
                            (_Float16)(pf_p0[qt][0] * (vs0[0] * inv_sv)),
                            (_Float16)(pf_p0[qt][2] * (vs0[2] * inv_sv)),
                            (_Float16)(pf_p0[qt][1] * (vs0[1] * inv_sv)),
                            (_Float16)(pf_p0[qt][3] * (vs0[3] * inv_sv))
                        };
                        pf1[qt] = {
                            (_Float16)(pf_p1[qt][0] * (vs1[0] * inv_sv)),
                            (_Float16)(pf_p1[qt][2] * (vs1[2] * inv_sv)),
                            (_Float16)(pf_p1[qt][1] * (vs1[1] * inv_sv)),
                            (_Float16)(pf_p1[qt][3] * (vs1[3] * inv_sv))
                        };
                    }
                    #pragma unroll
                    for (int nt = 0; nt < kNT; ++nt) {
                        const int d  = nt * 16 + lcol;
                        const int ds = d ^ nt;
                        const Fp16x4 va = __builtin_bit_cast(Fp16x4, smem.v_t_u2[lgrp    ][ds]);
                        const Fp16x4 vb = __builtin_bit_cast(Fp16x4, smem.v_t_u2[lgrp + 4][ds]);
                        #pragma unroll
                        for (int qt = 0; qt < Q_TILES; ++qt) {
                            Float4 dv = {0.0f, 0.0f, 0.0f, 0.0f};
                            dv = mfma_f16_k32_pair(pf0[qt], pf1[qt], va, vb, dv);
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) o_acc[qt][nt][r] = fmaf(dv[r], sc_out, o_acc[qt][nt][r]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const int d  = nt * 16 + lcol;
                    const int ds = d ^ nt;
                    const Bf16x4 va = __builtin_bit_cast(Bf16x4, smem.v_t_u2[lgrp    ][ds]);
                    const Bf16x4 vb = __builtin_bit_cast(Bf16x4, smem.v_t_u2[lgrp + 4][ds]);
                    #pragma unroll
                    for (int qt = 0; qt < Q_TILES; ++qt) {
                        o_acc[qt][nt] = mfma_bf16_k32_pair(pb0[qt], pb1[qt], va, vb, o_acc[qt][nt]);
                    }
                }
            }

            // 5b. Commit prefetched NEXT K into disjoint smem.k (HD<=128, arrived during P@V!)
            if (has_nxt) {
                if constexpr (HD < 256) {
                    if constexpr (KV_FP8) {
                        if constexpr (kUseLdsFp8Scales) {
                            if (tid < 32) smem.ksc[sc_nxt][tid] = k_sc_tmp;
                        }
                        if constexpr (HD == 128) {
                            const int u_base = tid >> 5;
                            const int c      = tid & 31;
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const int u = p * 8 + u_base;
                                uint32_t w  = k_raw_u32[p];
#if defined(__gfx942__)
                                w = sanitize_fp8_fnuz_u32(w);
#endif
#if defined(__gfx942__) || defined(__gfx950__)
                                smem.k_fp8[u][c ^ (u & 15)] = w;
#else
                                smem.k_u2[u][c ^ (u & 15)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(w));
#endif
                            }
                        } else {
                            const int u_base = tid >> 4;
                            const int c      = tid & 15;
                            #pragma unroll
                            for (int p = 0; p < 2; ++p) {
                                const int u = p * 16 + u_base;
                                uint32_t w  = k_raw_u32[p];
#if defined(__gfx942__)
                                w = sanitize_fp8_fnuz_u32(w);
#endif
#if defined(__gfx942__) || defined(__gfx950__)
                                smem.k_fp8[u][c ^ (u & 15)] = w;
#else
                                smem.k_u2[u][c ^ (u & 15)] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(w));
#endif
                            }
                        }
                    } else {
                        if constexpr (HD == 128) {
                            const int u_base = tid >> 4;
                            const int c2     = (tid & 15) * 2;
                            #pragma unroll
                            for (int p = 0; p < 2; ++p) {
                                const int u   = p * 16 + u_base;
                                const int u15 = u & 15;
                                smem.k_u2[u][(c2 + 0) ^ u15] = make_uint2(k_raw_u4[p].x, k_raw_u4[p].y);
                                smem.k_u2[u][(c2 + 1) ^ u15] = make_uint2(k_raw_u4[p].z, k_raw_u4[p].w);
                            }
                        } else {
                            const int u   = tid >> 3;
                            const int c2  = (tid & 7) * 2;
                            const int u15 = u & 15;
                            smem.k_u2[u][(c2 + 0) ^ u15] = make_uint2(k_raw_u4[0].x, k_raw_u4[0].y);
                            smem.k_u2[u][(c2 + 1) ^ u15] = make_uint2(k_raw_u4[0].z, k_raw_u4[0].w);
                        }
                    }
                }
                // BARRIER #2: next K ready & all waves finished reading cur V!
                __syncthreads();
                sc_cur = sc_nxt;
            }
            cur_tb = nxt_tb;
        }
        if (rp + 1 < num_req_passes) __syncthreads();
    }

    // Epilogue (unconditional __shfl BEFORE row guard! Fold exact 1/kVGain pow2 for FP8!)
    constexpr float kOutGain = KV_FP8 ? kVGain : 1.0f;
    #pragma unroll
    for (int qt = 0; qt < Q_TILES; ++qt) {
        const float my_inv_l = (l_cur[qt] > 0.0f && isfinite(l_cur[qt]))
            ? (1.0f / (l_cur[qt] * kOutGain)) : 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int   m_loc = lgrp * 4 + r;
            const float inv_l = __shfl(my_inv_l, m_loc, 64);
            const int   qr    = wave * (Q_TILES * 16) + qt * 16 + m_loc;
            if (qr < total_q_rows) {
                const int t_loc = qr / h_span;
                const int h_loc = qr - t_loc * h_span;
                const int tk    = tok0 + t_loc;
                const int hq    = hkv * gqa_ratio + h_base + h_loc;
                uint16_t* o_row = out_bf16 + (int64_t(tk) * q_heads_local + hq) * HD + lcol;
                #pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    o_row[nt * 16] = f32_to_bf16_rne(o_acc[qt][nt][r] * inv_l);
                }
            }
        }
    }
}

// ============================================================================
// 4. Vectorized GeGLU & Wave64 + MFMA-Tiled BF16 MoE Kernels
// ============================================================================
template <bool APPROX_TANH>
__device__ __forceinline__ float geglu_elem(float g, float u) {
    return (APPROX_TANH ? gelu_tanh_f32(g) : gelu_erf_f32(g)) * u;
}

template <bool APPROX_TANH>
__global__ __launch_bounds__(256, 4)
void std_geglu_bf16_vec8_kernel(
    const uint16_t* __restrict__ gate_up,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      num_tokens,
    int32_t                      inter_dim
) {
    const int64_t inter8 = inter_dim >> 3;
    const int64_t total  = int64_t(num_tokens) * inter8;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t tok = idx / inter8;
        const int64_t j8  = idx - tok * inter8;
        const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_up + tok * (2LL * inter_dim));
        const uint4* u_ptr = reinterpret_cast<const uint4*>(gate_up + tok * (2LL * inter_dim) + inter_dim);
        uint4*       o_ptr = reinterpret_cast<uint4*>(out_bf16 + tok * inter_dim);
        const uint4 gv = g_ptr[j8];
        const uint4 uv = u_ptr[j8];
        uint4 ov;
        ov.x = f32x2_to_bf16x2_rne(geglu_elem<APPROX_TANH>(bf16_lo_to_f32(gv.x), bf16_lo_to_f32(uv.x)),
                                   geglu_elem<APPROX_TANH>(bf16_hi_to_f32(gv.x), bf16_hi_to_f32(uv.x)));
        ov.y = f32x2_to_bf16x2_rne(geglu_elem<APPROX_TANH>(bf16_lo_to_f32(gv.y), bf16_lo_to_f32(uv.y)),
                                   geglu_elem<APPROX_TANH>(bf16_hi_to_f32(gv.y), bf16_hi_to_f32(uv.y)));
        ov.z = f32x2_to_bf16x2_rne(geglu_elem<APPROX_TANH>(bf16_lo_to_f32(gv.z), bf16_lo_to_f32(uv.z)),
                                   geglu_elem<APPROX_TANH>(bf16_hi_to_f32(gv.z), bf16_hi_to_f32(uv.z)));
        ov.w = f32x2_to_bf16x2_rne(geglu_elem<APPROX_TANH>(bf16_lo_to_f32(gv.w), bf16_lo_to_f32(uv.w)),
                                   geglu_elem<APPROX_TANH>(bf16_hi_to_f32(gv.w), bf16_hi_to_f32(uv.w)));
        o_ptr[j8] = ov;
    }
}

template <bool APPROX_TANH>
__global__ __launch_bounds__(256, 4)
void std_geglu_bf16_scalar_kernel(
    const uint16_t* __restrict__ gate_up,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      num_tokens,
    int32_t                      inter_dim
) {
    const int64_t total  = int64_t(num_tokens) * inter_dim;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t tok = idx / inter_dim;
        const int64_t d   = idx - tok * inter_dim;
        const uint16_t* row = gate_up + tok * (2LL * inter_dim);
        out_bf16[idx] = f32_to_bf16_rne(
            geglu_elem<APPROX_TANH>(bf16_to_f32(row[d]), bf16_to_f32(row[inter_dim + d])));
    }
}

// 4A. Wave64 BF16 MoE G1+Act & G2+Reduce (small-M decode fastpath, M = 1..3)
//     Upgraded with Float2 v_pk_fma_f32 (v_dot2_f32_bf16 on gfx950) + nt_load_u4
//     (slc=1 on weights) + 2-row simultaneous x reuse + 2x unrolled weight loads!
template <int ACT_KIND>
__global__ __launch_bounds__(256, 4)
void std_moe_bf16_g1_act_wave64_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w13_bf16,
    const int32_t*  __restrict__ topk_ids,
    uint16_t*       __restrict__ inter_bf16,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      topk
) {
    constexpr int kRowsPerBlock = 8;
    const int slot = int(blockIdx.x);
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6; // 0..3 -> 2 rows/wave = 8 rows/CTA
    const int lane = tid & 63;

    const int e = topk_ids[slot];
    if (e < 0) return;

    const int tok = slot / topk;
    const uint16_t* x_row = x_bf16 + int64_t(tok) * hidden_size;
    const uint16_t* exp_w = w13_bf16 + int64_t(e) * (2LL * inter_local) * hidden_size;

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(exp_w) & 15u) == 0u);

    const int n_a = n0 + wave * 2;
    const int n_b = n_a + 1;
    if (n_a >= inter_local) return;
    const bool has_b = (n_b < inter_local);

    const uint16_t* wga_row = exp_w + int64_t(n_a) * hidden_size;
    const uint16_t* wua_row = exp_w + int64_t(inter_local + n_a) * hidden_size;
    const uint16_t* wgb_row = has_b ? (exp_w + int64_t(n_b) * hidden_size) : wga_row;
    const uint16_t* wub_row = has_b ? (exp_w + int64_t(inter_local + n_b) * hidden_size) : wua_row;

    float ga_tot = 0.0f, ua_tot = 0.0f;
    float gb_tot = 0.0f, ub_tot = 0.0f;

    if (vec8) {
        const int h8 = hidden_size >> 3;
        const uint4* x4   = reinterpret_cast<const uint4*>(x_row);
        const uint4* wga4 = reinterpret_cast<const uint4*>(wga_row);
        const uint4* wua4 = reinterpret_cast<const uint4*>(wua_row);
        const uint4* wgb4 = reinterpret_cast<const uint4*>(wgb_row);
        const uint4* wub4 = reinterpret_cast<const uint4*>(wub_row);

        Float2 ga = Float2{0.0f, 0.0f}, ua = Float2{0.0f, 0.0f};
        Float2 gb = Float2{0.0f, 0.0f}, ub = Float2{0.0f, 0.0f};

        if (has_b) {
            for (int i = lane; i < h8; i += 64) {
                const uint4 xv  = x4[i];
                const uint4 gva = sybila::kernels::cdna_core::load_opt<true>(wga4 + i);
                const uint4 uva = sybila::kernels::cdna_core::load_opt<true>(wua4 + i);
                const uint4 gvb = sybila::kernels::cdna_core::load_opt<true>(wgb4 + i);
                const uint4 uvb = sybila::kernels::cdna_core::load_opt<true>(wub4 + i);
                ga = dot8_bf16_u4_pk(xv, gva, ga);
                ua = dot8_bf16_u4_pk(xv, uva, ua);
                gb = dot8_bf16_u4_pk(xv, gvb, gb);
                ub = dot8_bf16_u4_pk(xv, uvb, ub);
            }
            gb_tot = gb[0] + gb[1];
            ub_tot = ub[0] + ub[1];
        } else {
            for (int i = lane; i < h8; i += 64) {
                const uint4 xv  = x4[i];
                const uint4 gva = sybila::kernels::cdna_core::load_opt<true>(wga4 + i);
                const uint4 uva = sybila::kernels::cdna_core::load_opt<true>(wua4 + i);
                ga = dot8_bf16_u4_pk(xv, gva, ga);
                ua = dot8_bf16_u4_pk(xv, uva, ua);
            }
        }
        ga_tot = ga[0] + ga[1];
        ua_tot = ua[0] + ua[1];
    } else {
        for (int k = lane; k < hidden_size; k += 64) {
            const float xv = bf16_to_f32(x_row[k]);
            ga_tot = fmaf(xv, bf16_to_f32(wga_row[k]), ga_tot);
            ua_tot = fmaf(xv, bf16_to_f32(wua_row[k]), ua_tot);
            if (has_b) {
                gb_tot = fmaf(xv, bf16_to_f32(wgb_row[k]), gb_tot);
                ub_tot = fmaf(xv, bf16_to_f32(wub_row[k]), ub_tot);
            }
        }
    }

    ga_tot = wave64_sum_dpp(ga_tot);
    ua_tot = wave64_sum_dpp(ua_tot);
    if (lane == 0) {
        float act = 0.0f;
        if constexpr (ACT_KIND == 0)      act = safe_silu_f32(ga_tot) * ua_tot;
        else if constexpr (ACT_KIND == 1) act = gelu_tanh_f32(ga_tot) * ua_tot;
        else                              act = gelu_erf_f32(ga_tot) * ua_tot;
        inter_bf16[int64_t(slot) * inter_local + n_a] = f32_to_bf16_rne(act);
    }
    if (has_b) {
        gb_tot = wave64_sum_dpp(gb_tot);
        ub_tot = wave64_sum_dpp(ub_tot);
        if (lane == 0) {
            float act = 0.0f;
            if constexpr (ACT_KIND == 0)      act = safe_silu_f32(gb_tot) * ub_tot;
            else if constexpr (ACT_KIND == 1) act = gelu_tanh_f32(gb_tot) * ub_tot;
            else                              act = gelu_erf_f32(gb_tot) * ub_tot;
            inter_bf16[int64_t(slot) * inter_local + n_b] = f32_to_bf16_rne(act);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void std_moe_bf16_g2_reduce_wave64_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint16_t* __restrict__ w2_bf16,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    float*          __restrict__ out_f32,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      topk
) {
    constexpr int kRowsPerBlock = 8;
    const int tok  = int(blockIdx.x);
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6; // 0..3 -> 2 rows/wave = 8 rows/CTA
    const int lane = tid & 63;

    const int n_a = n0 + wave * 2;
    const int n_b = n_a + 1;
    if (n_a >= hidden_size) return;
    const bool has_b = (n_b < hidden_size);

    const int32_t* tok_ids = topk_ids     + int64_t(tok) * topk;
    const float*   tok_w   = topk_weights + int64_t(tok) * topk;
    const bool vec8 = ((inter_local & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(w2_bf16) & 15u) == 0u);

    float acc_a = 0.0f, acc_b = 0.0f;
    for (int ks = 0; ks < topk; ++ks) {
        const int e = tok_ids[ks];
        if (e < 0) continue;
        const float rw = tok_w[ks];
        const uint16_t* x_row  = inter_bf16 + (int64_t(tok) * topk + ks) * inter_local;
        const uint16_t* wa_row = w2_bf16 + (int64_t(e) * hidden_size + n_a) * inter_local;
        const uint16_t* wb_row = has_b ? (w2_bf16 + (int64_t(e) * hidden_size + n_b) * inter_local) : wa_row;

        if (vec8) {
            const int il8 = inter_local >> 3;
            const uint4* x4  = reinterpret_cast<const uint4*>(x_row);
            const uint4* wa4 = reinterpret_cast<const uint4*>(wa_row);
            const uint4* wb4 = reinterpret_cast<const uint4*>(wb_row);
            Float2 da = Float2{0.0f, 0.0f}, db = Float2{0.0f, 0.0f};
            int i = lane;
            if (has_b) {
                for (; i + 64 < il8; i += 128) {
                    const uint4 xv0 = x4[i];
                    const uint4 xv1 = x4[i + 64];
                    const uint4 wa0 = sybila::kernels::cdna_core::load_opt<true>(wa4 + i);
                    const uint4 wb0 = sybila::kernels::cdna_core::load_opt<true>(wb4 + i);
                    const uint4 wa1 = sybila::kernels::cdna_core::load_opt<true>(wa4 + i + 64);
                    const uint4 wb1 = sybila::kernels::cdna_core::load_opt<true>(wb4 + i + 64);
                    da = dot8_bf16_u4_pk(xv0, wa0, da);
                    db = dot8_bf16_u4_pk(xv0, wb0, db);
                    da = dot8_bf16_u4_pk(xv1, wa1, da);
                    db = dot8_bf16_u4_pk(xv1, wb1, db);
                }
                if (i < il8) {
                    const uint4 xv = x4[i];
                    const uint4 wa = sybila::kernels::cdna_core::load_opt<true>(wa4 + i);
                    const uint4 wb = sybila::kernels::cdna_core::load_opt<true>(wb4 + i);
                    da = dot8_bf16_u4_pk(xv, wa, da);
                    db = dot8_bf16_u4_pk(xv, wb, db);
                }
                acc_a = fmaf(rw, da[0] + da[1], acc_a);
                acc_b = fmaf(rw, db[0] + db[1], acc_b);
            } else {
                for (; i + 64 < il8; i += 128) {
                    const uint4 xv0 = x4[i];
                    const uint4 xv1 = x4[i + 64];
                    const uint4 wa0 = sybila::kernels::cdna_core::load_opt<true>(wa4 + i);
                    const uint4 wa1 = sybila::kernels::cdna_core::load_opt<true>(wa4 + i + 64);
                    da = dot8_bf16_u4_pk(xv0, wa0, da);
                    da = dot8_bf16_u4_pk(xv1, wa1, da);
                }
                if (i < il8) {
                    const uint4 xv = x4[i];
                    const uint4 wa = sybila::kernels::cdna_core::load_opt<true>(wa4 + i);
                    da = dot8_bf16_u4_pk(xv, wa, da);
                }
                acc_a = fmaf(rw, da[0] + da[1], acc_a);
            }
        } else {
            float ka = 0.0f, kb = 0.0f;
            for (int k = lane; k < inter_local; k += 64) {
                const float xv = bf16_to_f32(x_row[k]);
                ka = fmaf(xv, bf16_to_f32(wa_row[k]), ka);
                if (has_b) kb = fmaf(xv, bf16_to_f32(wb_row[k]), kb);
            }
            acc_a = fmaf(rw, ka, acc_a);
            if (has_b) acc_b = fmaf(rw, kb, acc_b);
        }
    }

    acc_a = wave64_sum_dpp(acc_a);
    if (lane == 0) out_f32[int64_t(tok) * hidden_size + n_a] = acc_a;
    if (has_b) {
        acc_b = wave64_sum_dpp(acc_b);
        if (lane == 0) out_f32[int64_t(tok) * hidden_size + n_b] = acc_b;
    }
}

// 4B. MFMA-Tiled BF16 MoE G1+Act & G2+Reduce Fastpath (M >= 4):
//     - Zero scratch memory, 100% hipGraph-capturable, EP eid<0 zero-write safe!
//     - Wave64 __ballot on-the-fly expert deduplication packs up to 16 slots
//       sharing the same expert into a single 16x64x64 MFMA tile (streaming
//       expert weights ONCE from HBM across all matching tokens!)
template <int ACT_KIND>
__global__ __launch_bounds__(256, 2)
void std_moe_bf16_g1_act_mfma_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w13_bf16,
    const int32_t*  __restrict__ topk_ids,
    uint16_t*       __restrict__ inter_bf16,
    int32_t                      total_slots,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      topk
) {
    const int slot0   = int(blockIdx.x) * 64;
    const int n_slots = (total_slots - slot0 < 64) ? (total_slots - slot0) : 64;
    if (n_slots <= 0) return;

    const int n_base = int(blockIdx.y) * 64;
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6; // 0..3 -> 4 x 16 = 64 output rows
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int n_wave = n_base + wave * 16;

    __shared__ alignas(16) uint16_t s_x[16][68];
    __shared__ alignas(16) uint16_t s_w[4][16][68];
    __shared__ int32_t s_batch_slots[16];
    __shared__ int32_t s_batch_toks[16];
    __shared__ int32_t s_batch_e;
    __shared__ int32_t s_batch_cnt;

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(w13_bf16) & 15u) == 0u);

    // Wave 0 holds the 64-slot deduplication queue in registers!
    int32_t my_eid = (wave == 0 && lane < n_slots) ? topk_ids[slot0 + lane] : -1;

    while (true) {
        if (wave == 0) {
            const uint64_t act_mask = __ballot(my_eid >= 0);
            if (act_mask == 0ULL) {
                if (lane == 0) s_batch_cnt = 0;
            } else {
                const int first_l = __builtin_ctzll(act_mask);
                const int cur_e   = __builtin_amdgcn_readlane(my_eid, first_l);
                const uint64_t mm = __ballot(my_eid == cur_e);
                const int tot_m   = __popcll(mm);
                const int take    = (tot_m < 16) ? tot_m : 16;
                if (my_eid == cur_e) {
                    const int pos = __popcll(mm & ((1ULL << lane) - 1ULL));
                    if (pos < 16) {
                        const int s_id = slot0 + lane;
                        s_batch_slots[pos] = s_id;
                        s_batch_toks[pos]  = s_id / topk;
                        my_eid = -1;
                    }
                }
                if (lane == 0) {
                    s_batch_e   = cur_e;
                    s_batch_cnt = take;
                }
            }
        }
        __syncthreads();

        const int cnt = s_batch_cnt;
        if (cnt <= 0) break;
        const int cur_e = s_batch_e;

        const uint16_t* exp_w  = w13_bf16 + int64_t(cur_e) * (2LL * inter_local) * hidden_size;
        const uint16_t* wg_ptr = exp_w;
        const uint16_t* wu_ptr = exp_w + int64_t(inter_local) * hidden_size;

        Float4 acc_g = {0.0f, 0.0f, 0.0f, 0.0f};
        Float4 acc_u = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int k0 = 0; k0 < hidden_size; k0 += 64) {
            // Cooperatively load X[0..cnt-1, k0..k0+63] into s_x[16][68]
            if (vec8) {
                if (tid < 128) {
                    const int m  = tid >> 3; // 0..15
                    const int c8 = tid & 7;  // 0..7
                    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                    if (m < cnt && (k0 + c8 * 8) < hidden_size) {
                        xv = reinterpret_cast<const uint4*>(
                            x_bf16 + int64_t(s_batch_toks[m]) * hidden_size + k0)[c8];
                    }
                    *reinterpret_cast<uint4*>(&s_x[m][c8 * 8]) = xv;
                }
            } else {
                for (int idx = tid; idx < 16 * 64; idx += 256) {
                    const int m = idx >> 6;
                    const int c = idx & 63;
                    s_x[m][c] = (m < cnt && k0 + c < hidden_size)
                        ? x_bf16[int64_t(s_batch_toks[m]) * hidden_size + k0 + c]
                        : 0u;
                }
            }
            __syncthreads();

            Bf16x4 a_reg[4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint2 au = *reinterpret_cast<const uint2*>(&s_x[lcol][ks * 16 + lgrp * 4]);
                a_reg[ks] = __builtin_bit_cast(Bf16x4, au);
            }

            // Wave-private coalesced load of W_gate[n_wave..+15, k0..+63] -> 4 MFMAs
            auto load_wave_w = [&](const uint16_t* w_base) {
                if (vec8) {
                    const int r8 = lane >> 3; // 0..7
                    const int c8 = lane & 7;  // 0..7
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int r = p * 8 + r8;
                        const int n = n_wave + r;
                        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
                        if (n < inter_local && (k0 + c8 * 8) < hidden_size) {
                            wv = reinterpret_cast<const uint4*>(w_base + int64_t(n) * hidden_size + k0)[c8];
                        }
                        *reinterpret_cast<uint4*>(&s_w[wave][r][c8 * 8]) = wv;
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const int n = n_wave + r;
                        s_w[wave][r][lane] = (n < inter_local && k0 + lane < hidden_size)
                            ? w_base[int64_t(n) * hidden_size + k0 + lane]
                            : 0u;
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            };

            load_wave_w(wg_ptr);
            #pragma unroll
            for (int ks = 0; ks < 4; ks += 2) {
                const uint2 b0 = *reinterpret_cast<const uint2*>(&s_w[wave][lcol][ks * 16 + lgrp * 4]);
                const uint2 b1 = *reinterpret_cast<const uint2*>(&s_w[wave][lcol][(ks + 1) * 16 + lgrp * 4]);
                acc_g = mfma_bf16_k32_pair(a_reg[ks], a_reg[ks + 1],
                                           __builtin_bit_cast(Bf16x4, b0), __builtin_bit_cast(Bf16x4, b1), acc_g);
            }

            load_wave_w(wu_ptr);
            #pragma unroll
            for (int ks = 0; ks < 4; ks += 2) {
                const uint2 b0 = *reinterpret_cast<const uint2*>(&s_w[wave][lcol][ks * 16 + lgrp * 4]);
                const uint2 b1 = *reinterpret_cast<const uint2*>(&s_w[wave][lcol][(ks + 1) * 16 + lgrp * 4]);
                acc_u = mfma_bf16_k32_pair(a_reg[ks], a_reg[ks + 1],
                                           __builtin_bit_cast(Bf16x4, b0), __builtin_bit_cast(Bf16x4, b1), acc_u);
            }
            __syncthreads();
        }

        // Write activated inter_bf16[slot, n]
        const int n = n_wave + lcol;
        if (n < inter_local) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int m = lgrp * 4 + r;
                if (m < cnt) {
                    const float g = acc_g[r];
                    const float u = acc_u[r];
                    float act = 0.0f;
                    if constexpr (ACT_KIND == 0)      act = safe_silu_f32(g) * u;
                    else if constexpr (ACT_KIND == 1) act = gelu_tanh_f32(g) * u;
                    else                              act = gelu_erf_f32(g) * u;
                    inter_bf16[int64_t(s_batch_slots[m]) * inter_local + n] = f32_to_bf16_rne(act);
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2)
void std_moe_bf16_g2_reduce_mfma_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint16_t* __restrict__ w2_bf16,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    float*          __restrict__ out_f32,
    int32_t                      num_tokens,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      topk
) {
    const int tok0  = int(blockIdx.x) * 16;
    const int n_tok = (num_tokens - tok0 < 16) ? (num_tokens - tok0) : 16;
    if (n_tok <= 0) return;

    const int n_base = int(blockIdx.y) * 64;
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6; // 0..3 -> 4 x 16 = 64 hidden cols
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int n_wave = n_base + wave * 16;

    __shared__ alignas(16) uint16_t s_x[16][68];
    __shared__ alignas(16) uint16_t s_w[4][16][68];
    __shared__ float   s_out[4][16][17];
    __shared__ int32_t s_batch_slots[16];
    __shared__ int32_t s_batch_tloc[16];
    __shared__ float   s_batch_rw[16];
    __shared__ int32_t s_batch_e;
    __shared__ int32_t s_batch_cnt;

    // Zero wave-private s_out[wave][0..15][0..15] (guarantees EP 0-expert exact 0.0f write!)
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_out[wave][lgrp * 4 + r][lcol] = 0.0f;
    }

    const bool vec8 = ((inter_local & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(w2_bf16) & 15u) == 0u);

    const int total_local_slots = n_tok * topk;
    const int slot_base_cta     = tok0 * topk;

    for (int s_off = 0; s_off < total_local_slots; s_off += 64) {
        const int chunk_n = (total_local_slots - s_off < 64) ? (total_local_slots - s_off) : 64;
        int32_t my_eid = (wave == 0 && lane < chunk_n) ? topk_ids[slot_base_cta + s_off + lane] : -1;

        while (true) {
            if (wave == 0) {
                const uint64_t act_mask = __ballot(my_eid >= 0);
                if (act_mask == 0ULL) {
                    if (lane == 0) s_batch_cnt = 0;
                } else {
                    const int first_l = __builtin_ctzll(act_mask);
                    const int cur_e   = __builtin_amdgcn_readlane(my_eid, first_l);
                    const uint64_t mm = __ballot(my_eid == cur_e);
                    const int tot_m   = __popcll(mm);
                    const int take    = (tot_m < 16) ? tot_m : 16;
                    if (my_eid == cur_e) {
                        const int pos = __popcll(mm & ((1ULL << lane) - 1ULL));
                        if (pos < 16) {
                            const int loc_s = s_off + lane;
                            const int glb_s = slot_base_cta + loc_s;
                            s_batch_slots[pos] = glb_s;
                            s_batch_tloc[pos]  = loc_s / topk;
                            s_batch_rw[pos]    = topk_weights[glb_s];
                            my_eid = -1;
                        }
                    }
                    if (lane == 0) {
                        s_batch_e   = cur_e;
                        s_batch_cnt = take;
                    }
                }
            }
            __syncthreads();

            const int cnt = s_batch_cnt;
            if (cnt <= 0) break;
            const int cur_e = s_batch_e;

            const uint16_t* w2_exp = w2_bf16 + int64_t(cur_e) * hidden_size * inter_local;
            Float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int k0 = 0; k0 < inter_local; k0 += 64) {
                if (vec8) {
                    if (tid < 128) {
                        const int m  = tid >> 3;
                        const int c8 = tid & 7;
                        uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                        if (m < cnt && (k0 + c8 * 8) < inter_local) {
                            xv = reinterpret_cast<const uint4*>(
                                inter_bf16 + int64_t(s_batch_slots[m]) * inter_local + k0)[c8];
                        }
                        *reinterpret_cast<uint4*>(&s_x[m][c8 * 8]) = xv;
                    }
                } else {
                    for (int idx = tid; idx < 16 * 64; idx += 256) {
                        const int m = idx >> 6;
                        const int c = idx & 63;
                        s_x[m][c] = (m < cnt && k0 + c < inter_local)
                            ? inter_bf16[int64_t(s_batch_slots[m]) * inter_local + k0 + c]
                            : 0u;
                    }
                }
                __syncthreads();

                Bf16x4 a_reg[4];
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const uint2 au = *reinterpret_cast<const uint2*>(&s_x[lcol][ks * 16 + lgrp * 4]);
                    a_reg[ks] = __builtin_bit_cast(Bf16x4, au);
                }

                if (vec8) {
                    const int r8 = lane >> 3;
                    const int c8 = lane & 7;
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int r = p * 8 + r8;
                        const int n = n_wave + r;
                        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
                        if (n < hidden_size && (k0 + c8 * 8) < inter_local) {
                            wv = reinterpret_cast<const uint4*>(w2_exp + int64_t(n) * inter_local + k0)[c8];
                        }
                        *reinterpret_cast<uint4*>(&s_w[wave][r][c8 * 8]) = wv;
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const int n = n_wave + r;
                        s_w[wave][r][lane] = (n < hidden_size && k0 + lane < inter_local)
                            ? w2_exp[int64_t(n) * inter_local + k0 + lane]
                            : 0u;
                    }
                }
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                #pragma unroll
                for (int ks = 0; ks < 4; ks += 2) {
                    const uint2 b0 = *reinterpret_cast<const uint2*>(&s_w[wave][lcol][ks * 16 + lgrp * 4]);
                    const uint2 b1 = *reinterpret_cast<const uint2*>(&s_w[wave][lcol][(ks + 1) * 16 + lgrp * 4]);
                    acc = mfma_bf16_k32_pair(a_reg[ks], a_reg[ks + 1],
                                             __builtin_bit_cast(Bf16x4, b0), __builtin_bit_cast(Bf16x4, b1), acc);
                }
                __syncthreads();
            }

            // Race-free weighted accumulation into wave-private s_out[wave][t_loc][lcol]
            const int n = n_wave + lcol;
            if (n < hidden_size) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int m = lgrp * 4 + r;
                    if (m < cnt) {
                        atomicAdd(&s_out[wave][s_batch_tloc[m]][lcol], s_batch_rw[m] * acc[r]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Write final FP32 outputs for all [0..n_tok-1] (0-expert tokens naturally write exact 0.0f!)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const int n = n_wave + lcol;
    if (n < hidden_size) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int t_loc = lgrp * 4 + r;
            if (t_loc < n_tok) {
                out_f32[int64_t(tok0 + t_loc) * hidden_size + n] = s_out[wave][t_loc][lcol];
            }
        }
    }
}

// ============================================================================
// Dispatch Helpers (Zero Hot-Path Tax Template Instantiations)
// ============================================================================

template <int HD, bool HAS_BIAS, bool HAS_QKNORM, bool GEMMA_NORM>
void dispatch_qkv_fast_hd(
    const uint16_t* qkv_bf16, int32_t qkv_stride,
    const uint16_t* qkv_bias_bf16,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const float* cos_sin, const int64_t* positions, const int64_t* kv_slots,
    void* k_cache, void* v_cache, uint16_t* q_out_bf16,
    int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local,
    int32_t rotary_dim, float norm_eps,
    bool has_rope, bool interleaved, bool kv_fp8, hipStream_t stream
) {
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>(q_heads_local + 2 * kv_heads_local));
    #define LAUNCH_QKV_F(HR, IL, FP8) \
        std_qkv_norm_rope_kv_insert_fast_kernel<HD, HAS_BIAS, HAS_QKNORM, GEMMA_NORM, HR, IL, FP8> \
            <<<grid, dim3(64u), 0, stream>>>( \
                qkv_bf16, qkv_stride, qkv_bias_bf16, q_norm_w, k_norm_w, cos_sin, positions, kv_slots, \
                k_cache, v_cache, q_out_bf16, q_heads_local, kv_heads_local, rotary_dim, norm_eps)
    if (has_rope) {
        if (interleaved) {
            if (kv_fp8) LAUNCH_QKV_F(true, true, true);
            else        LAUNCH_QKV_F(true, true, false);
        } else {
            if (kv_fp8) LAUNCH_QKV_F(true, false, true);
            else        LAUNCH_QKV_F(true, false, false);
        }
    } else {
        if (kv_fp8) LAUNCH_QKV_F(false, false, true);
        else        LAUNCH_QKV_F(false, false, false);
    }
    #undef LAUNCH_QKV_F
}

template <bool HAS_BIAS, bool HAS_QKNORM, bool GEMMA_NORM>
void dispatch_qkv_cdna(
    const uint16_t* qkv_bf16, int32_t qkv_stride,
    const uint16_t* qkv_bias_bf16,
    const uint16_t* q_norm_w, const uint16_t* k_norm_w,
    const float* cos_sin, const int64_t* positions, const int64_t* kv_slots,
    void* k_cache, void* v_cache, uint16_t* q_out_bf16,
    int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local,
    int32_t head_dim, int32_t rotary_dim, float norm_eps,
    bool has_rope, bool interleaved, bool kv_fp8, hipStream_t stream
) {
    auto can_use_fast = [&](int hd) -> bool {
        if (head_dim != hd) return false;
        const int vec = hd / 64;
        const uintptr_t align_mask = (vec == 4) ? 7u : 3u;
        if ((qkv_stride % vec) != 0) return false;
        if ((reinterpret_cast<uintptr_t>(qkv_bf16) & align_mask) != 0u) return false;
        if ((reinterpret_cast<uintptr_t>(q_out_bf16) & align_mask) != 0u) return false;
        if ((reinterpret_cast<uintptr_t>(k_cache) & align_mask) != 0u) return false;
        if ((reinterpret_cast<uintptr_t>(v_cache) & align_mask) != 0u) return false;
        if constexpr (HAS_BIAS) {
            if ((reinterpret_cast<uintptr_t>(qkv_bias_bf16) & align_mask) != 0u) return false;
        }
        if constexpr (HAS_QKNORM) {
            if ((reinterpret_cast<uintptr_t>(q_norm_w) & align_mask) != 0u) return false;
            if ((reinterpret_cast<uintptr_t>(k_norm_w) & align_mask) != 0u) return false;
        }
        if (has_rope) {
            if (rotary_dim <= 0 || rotary_dim > hd || (rotary_dim & 1) != 0) return false;
            if (!interleaved) {
                const int half = rotary_dim >> 1;
                if (half < vec || (half & (half - 1)) != 0) return false;
            }
        }
        return true;
    };

    if (can_use_fast(64)) {
        dispatch_qkv_fast_hd<64, HAS_BIAS, HAS_QKNORM, GEMMA_NORM>(
            qkv_bf16, qkv_stride, qkv_bias_bf16, q_norm_w, k_norm_w, cos_sin, positions, kv_slots,
            k_cache, v_cache, q_out_bf16, num_tokens, q_heads_local, kv_heads_local,
            rotary_dim, norm_eps, has_rope, interleaved, kv_fp8, stream);
        return;
    }
    if (can_use_fast(128)) {
        dispatch_qkv_fast_hd<128, HAS_BIAS, HAS_QKNORM, GEMMA_NORM>(
            qkv_bf16, qkv_stride, qkv_bias_bf16, q_norm_w, k_norm_w, cos_sin, positions, kv_slots,
            k_cache, v_cache, q_out_bf16, num_tokens, q_heads_local, kv_heads_local,
            rotary_dim, norm_eps, has_rope, interleaved, kv_fp8, stream);
        return;
    }
    if (can_use_fast(256)) {
        dispatch_qkv_fast_hd<256, HAS_BIAS, HAS_QKNORM, GEMMA_NORM>(
            qkv_bf16, qkv_stride, qkv_bias_bf16, q_norm_w, k_norm_w, cos_sin, positions, kv_slots,
            k_cache, v_cache, q_out_bf16, num_tokens, q_heads_local, kv_heads_local,
            rotary_dim, norm_eps, has_rope, interleaved, kv_fp8, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>(q_heads_local + 2 * kv_heads_local));
    #define LAUNCH_QKV_C(HR, IL, FP8) \
        std_qkv_norm_rope_kv_insert_wave64_kernel<HAS_BIAS, HAS_QKNORM, GEMMA_NORM, HR, IL, FP8> \
            <<<grid, dim3(64u), 0, stream>>>( \
                qkv_bf16, qkv_stride, qkv_bias_bf16, q_norm_w, k_norm_w, cos_sin, positions, kv_slots, \
                k_cache, v_cache, q_out_bf16, q_heads_local, kv_heads_local, head_dim, rotary_dim, norm_eps)
    if (has_rope) {
        if (interleaved) {
            if (kv_fp8) LAUNCH_QKV_C(true, true, true);
            else        LAUNCH_QKV_C(true, true, false);
        } else {
            if (kv_fp8) LAUNCH_QKV_C(true, false, true);
            else        LAUNCH_QKV_C(true, false, false);
        }
    } else {
        if (kv_fp8) LAUNCH_QKV_C(false, false, true);
        else        LAUNCH_QKV_C(false, false, false);
    }
    #undef LAUNCH_QKV_C
}

static inline int choose_decode_hq_cdna(
    int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local, int32_t splits, int cu
) noexcept {
    const int gqa_ratio = q_heads_local / kv_heads_local;
    if ((gqa_ratio % 8) == 0) {
        const int64_t ctas8 = int64_t(num_tokens) * (kv_heads_local * (gqa_ratio / 8)) * splits;
        if (ctas8 >= cu / 4 || num_tokens >= 4) return 8;
    }
    if ((gqa_ratio % 4) == 0) {
        const int64_t ctas4 = int64_t(num_tokens) * (kv_heads_local * (gqa_ratio / 4)) * splits;
        if (ctas4 >= cu / 4 || num_tokens >= 2) return 4;
    }
    if ((gqa_ratio % 2) == 0) return 2;
    return 1;
}

template <int HD, int HQ, bool SINGLE_PASS, bool KV_FP8, bool HAS_SOFTCAP>
static inline void launch_decode_hq_cdna(
    const uint16_t* q16, const void* k_cache, const void* v_cache,
    const int32_t* block_table, int32_t bt_stride,
    const int32_t* token_to_req_slot, const int64_t* positions,
    float* split_m, float* split_l, float* split_o, uint16_t* out16,
    int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local,
    int32_t splits, int32_t gpk, float attn_scale, float softcap, float inv_softcap,
    int32_t window_size, int cu, hipStream_t stream
) {
    const int sp_grid   = SINGLE_PASS ? 1 : splits;
    const int gqa_ratio = q_heads_local / kv_heads_local;
    const int64_t ctas  = int64_t(num_tokens) * (kv_heads_local * gpk) * sp_grid;
    // Stream KV with slc=1 for small decode batches (B<=4) when KV is not shared across
    // multiple Q-head CTAs or when long-context Split-K is active (protects L2 weights!).
    const bool nt_kv    = (num_tokens <= 4) && (HQ == gqa_ratio || !SINGLE_PASS);
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>(kv_heads_local * gpk),
                    static_cast<unsigned>(sp_grid));

    if constexpr (HQ == 4 || HQ == 8) {
        const bool mfma_aligned =
            ((reinterpret_cast<uintptr_t>(k_cache) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(v_cache) & 15u) == 0u) &&
            (SINGLE_PASS || ((reinterpret_cast<uintptr_t>(split_o) & 15u) == 0u));
        if (mfma_aligned) {
            // Keep NWAVES=8 at <=1x CU (8 waves/CU = 2 waves/SIMD, 0 DRAM over-contention);
            // drop to NWAVES=4 above 1x CU so 2 CTAs/CU stays at 8 waves/CU.
            const bool use_8w_mfma = (ctas <= cu);
            #define LA_DEC_MFMA(NW, NT) \
                std_paged_gqa_decode_mfma_cdna_kernel<HD, HQ, NW, SINGLE_PASS, KV_FP8, HAS_SOFTCAP, NT> \
                    <<<grid, dim3(static_cast<unsigned>((NW) * 64)), 0, stream>>>( \
                        q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, \
                        split_m, split_l, split_o, out16, q_heads_local, kv_heads_local, \
                        splits, gpk, attn_scale, softcap, inv_softcap, window_size)
            if (use_8w_mfma) {
                if (nt_kv) LA_DEC_MFMA(8, true);
                else       LA_DEC_MFMA(8, false);
            } else {
                if (nt_kv) LA_DEC_MFMA(4, true);
                else       LA_DEC_MFMA(4, false);
            }
            #undef LA_DEC_MFMA
            return;
        }
    }

    const bool use_8w = (ctas <= cu);
    #define LA_DEC_STD(NW, NT) \
        std_paged_gqa_decode_cdna_kernel<HD, HQ, NW, SINGLE_PASS, KV_FP8, HAS_SOFTCAP, NT> \
            <<<grid, dim3(static_cast<unsigned>((NW) * 64)), 0, stream>>>( \
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, \
                split_m, split_l, split_o, out16, q_heads_local, kv_heads_local, \
                splits, gpk, attn_scale, softcap, inv_softcap, window_size)
    if (use_8w) {
        if (nt_kv) LA_DEC_STD(8, true);
        else       LA_DEC_STD(8, false);
    } else {
        if (nt_kv) LA_DEC_STD(4, true);
        else       LA_DEC_STD(4, false);
    }
    #undef LA_DEC_STD
}

template <int HD, bool SINGLE_PASS, bool KV_FP8, bool HAS_SOFTCAP>
void dispatch_decode_hd_cdna(
    const uint16_t* q16, const void* k_cache, const void* v_cache,
    const int32_t* block_table, int32_t bt_stride,
    const int32_t* token_to_req_slot, const int64_t* positions,
    float* split_m, float* split_l, float* split_o, uint16_t* out16,
    int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local,
    int32_t splits, float attn_scale, float softcap, float inv_softcap,
    int32_t window_size, hipStream_t stream
) {
    const int cu        = get_cached_cu_count();
    const int gqa_ratio = q_heads_local / kv_heads_local;
    const int sp_grid   = SINGLE_PASS ? 1 : splits;
    const int hq        = choose_decode_hq_cdna(num_tokens, q_heads_local, kv_heads_local, sp_grid, cu);

    if (hq == 8) {
        launch_decode_hq_cdna<HD, 8, SINGLE_PASS, KV_FP8, HAS_SOFTCAP>(
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local,
            splits, gqa_ratio / 8, attn_scale, softcap, inv_softcap, window_size, cu, stream);
    } else if (hq == 4) {
        launch_decode_hq_cdna<HD, 4, SINGLE_PASS, KV_FP8, HAS_SOFTCAP>(
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local,
            splits, gqa_ratio / 4, attn_scale, softcap, inv_softcap, window_size, cu, stream);
    } else if (hq == 2) {
        launch_decode_hq_cdna<HD, 2, SINGLE_PASS, KV_FP8, HAS_SOFTCAP>(
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local,
            splits, gqa_ratio / 2, attn_scale, softcap, inv_softcap, window_size, cu, stream);
    } else {
        launch_decode_hq_cdna<HD, 1, SINGLE_PASS, KV_FP8, HAS_SOFTCAP>(
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local,
            splits, gqa_ratio, attn_scale, softcap, inv_softcap, window_size, cu, stream);
    }
}

template <bool SINGLE_PASS, bool KV_FP8, bool HAS_SOFTCAP>
void dispatch_decode_cdna(
    const uint16_t* q16, const void* k_cache, const void* v_cache,
    const int32_t* block_table, int32_t bt_stride,
    const int32_t* token_to_req_slot, const int64_t* positions,
    float* split_m, float* split_l, float* split_o, uint16_t* out16,
    int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local,
    int32_t head_dim, int32_t splits, float attn_scale, float softcap,
    float inv_softcap, int32_t window_size, hipStream_t stream
) {
    const bool aligned = ((reinterpret_cast<uintptr_t>(q16) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out16) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(k_cache) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(v_cache) & 7u) == 0u);
    if (aligned && (q_heads_local % kv_heads_local == 0)) {
        if (head_dim == 64) {
            dispatch_decode_hd_cdna<64, SINGLE_PASS, KV_FP8, HAS_SOFTCAP>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local,
                splits, attn_scale, softcap, inv_softcap, window_size, stream);
            return;
        }
        if (head_dim == 128) {
            dispatch_decode_hd_cdna<128, SINGLE_PASS, KV_FP8, HAS_SOFTCAP>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local,
                splits, attn_scale, softcap, inv_softcap, window_size, stream);
            return;
        }
        if (head_dim == 256) {
            dispatch_decode_hd_cdna<256, SINGLE_PASS, KV_FP8, HAS_SOFTCAP>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local,
                splits, attn_scale, softcap, inv_softcap, window_size, stream);
            return;
        }
    }
    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>(q_heads_local),
                    static_cast<unsigned>(SINGLE_PASS ? 1 : splits));
    std_paged_gqa_general_wave64_kernel<SINGLE_PASS, KV_FP8, HAS_SOFTCAP>
        <<<grid, dim3(64u), 0, stream>>>(
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            split_m, split_l, split_o, out16, q_heads_local, kv_heads_local, head_dim,
            splits, attn_scale, softcap, inv_softcap, window_size);
}

template <int HD, bool KV_FP8, bool HAS_SOFTCAP>
void dispatch_prefill_hd_cdna(
    const uint16_t* q16, const void* k_cache, const void* v_cache,
    const int32_t* block_table, int32_t bt_stride,
    const int32_t* token_to_req_slot, const int64_t* positions, uint16_t* out16,
    int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local,
    float attn_scale, float softcap, float inv_softcap, int32_t window_size, hipStream_t stream
) {
    const int gqa_ratio = q_heads_local / kv_heads_local;
    // Use 2x Q-tile (Bq=128) for HD<=128 when CTAs saturate >=2x CU AND either FP8 KV
    // (maximizes cooperative unpack reuse!) or long-context BF16 (max KV span >= 2*num_tokens).
    // Short-context BF16 (ctx <= num_tokens) & low-CTA shapes use Q_TILES=1 (Bq=64) for higher
    // causal CTA parallelism & 3-4 CTAs/CU occupancy!
    if constexpr (HD <= 128) {
        const int cu = get_cached_cu_count();
        const int tok_per_cta_q2  = (gqa_ratio <= 128) ? (128 / gqa_ratio) : 1;
        const int h_groups_pkv_q2 = (gqa_ratio <= 128) ? 1 : ((gqa_ratio + 127) / 128);
        const int64_t ctas_q2     = int64_t((num_tokens + tok_per_cta_q2 - 1) / tok_per_cta_q2) *
                                    int64_t(kv_heads_local * h_groups_pkv_q2);
        const int64_t max_kv_cap  = int64_t(bt_stride) * kKvBlockSize;
        const bool use_q2 = (ctas_q2 >= int64_t(cu) * 2LL) &&
                            (KV_FP8 || (max_kv_cap >= int64_t(num_tokens) * 2LL));
        if (use_q2) {
            const unsigned gx = static_cast<unsigned>((num_tokens + tok_per_cta_q2 - 1) / tok_per_cta_q2);
            const unsigned gy = static_cast<unsigned>(kv_heads_local * h_groups_pkv_q2);
            std_paged_gqa_prefill_cdna_kernel<HD, 2, KV_FP8, HAS_SOFTCAP>
                <<<dim3(gx, gy), dim3(256u), 0, stream>>>(
                    q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                    num_tokens, q_heads_local, kv_heads_local, tok_per_cta_q2, h_groups_pkv_q2,
                    attn_scale, softcap, inv_softcap, window_size);
            return;
        }
    }
    constexpr int kBq       = 64;
    const int tok_per_cta   = (gqa_ratio <= kBq) ? (kBq / gqa_ratio) : 1;
    const int h_groups_pkv  = (gqa_ratio <= kBq) ? 1 : ((gqa_ratio + kBq - 1) / kBq);
    const unsigned gx = static_cast<unsigned>((num_tokens + tok_per_cta - 1) / tok_per_cta);
    const unsigned gy = static_cast<unsigned>(kv_heads_local * h_groups_pkv);
    std_paged_gqa_prefill_cdna_kernel<HD, 1, KV_FP8, HAS_SOFTCAP>
        <<<dim3(gx, gy), dim3(256u), 0, stream>>>(
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
            num_tokens, q_heads_local, kv_heads_local, tok_per_cta, h_groups_pkv,
            attn_scale, softcap, inv_softcap, window_size);
}

template <bool KV_FP8, bool HAS_SOFTCAP>
void dispatch_prefill_cdna(
    const uint16_t* q16, const void* k_cache, const void* v_cache,
    const int32_t* block_table, int32_t bt_stride,
    const int32_t* token_to_req_slot, const int64_t* positions, uint16_t* out16,
    int32_t num_tokens, int32_t q_heads_local, int32_t kv_heads_local,
    int32_t head_dim, float attn_scale, float softcap, float inv_softcap,
    int32_t window_size, hipStream_t stream
) {
    const bool aligned = ((reinterpret_cast<uintptr_t>(q16) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out16) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(k_cache) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(v_cache) & 15u) == 0u);
    if (aligned && (q_heads_local % kv_heads_local == 0)) {
        if (head_dim == 64) {
            dispatch_prefill_hd_cdna<64, KV_FP8, HAS_SOFTCAP>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                num_tokens, q_heads_local, kv_heads_local, attn_scale, softcap, inv_softcap, window_size, stream);
            return;
        }
        if (head_dim == 128) {
            dispatch_prefill_hd_cdna<128, KV_FP8, HAS_SOFTCAP>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                num_tokens, q_heads_local, kv_heads_local, attn_scale, softcap, inv_softcap, window_size, stream);
            return;
        }
        if (head_dim == 256) {
            dispatch_prefill_hd_cdna<256, KV_FP8, HAS_SOFTCAP>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                num_tokens, q_heads_local, kv_heads_local, attn_scale, softcap, inv_softcap, window_size, stream);
            return;
        }
    }
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local), 1u);
    std_paged_gqa_general_wave64_kernel<true, KV_FP8, HAS_SOFTCAP>
        <<<grid, dim3(64u), 0, stream>>>(
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
            nullptr, nullptr, nullptr, out16, q_heads_local, kv_heads_local, head_dim,
            1, attn_scale, softcap, inv_softcap, window_size);
}

} // namespace sybila_std_gqa_cdna

// ============================================================================
// Public CDNA Wave64 Entry Points (8 ops, exact C ABI parity with generic::)
// ============================================================================
namespace sybila::kernels::cdna {

void sybila_std_qkv_norm_rope_kv_insert(
    const void*    qkv_bf16,
    int32_t        qkv_stride,
    const void*    qkv_bias_bf16,
    const void*    q_norm_w,
    const void*    k_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* kv_slots,
    void*          k_cache,
    void*          v_cache,
    void*          q_out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        head_dim,
    int32_t        rotary_dim,
    float          norm_eps,
    int32_t        gemma_norm,
    int32_t        rope_interleaved,
    int32_t        kv_fp8,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local <= 0 || kv_heads_local <= 0 ||
        head_dim <= 0 || head_dim > 512 || qkv_bf16 == nullptr ||
        kv_slots == nullptr || k_cache == nullptr || v_cache == nullptr || q_out_bf16 == nullptr) {
        return;
    }
    const bool has_bias   = (qkv_bias_bf16 != nullptr);
    const bool has_qknorm = (q_norm_w != nullptr && k_norm_w != nullptr);
    const bool is_gemma   = has_qknorm && (gemma_norm != 0);
    const bool has_rope   = (rotary_dim > 0 && cos_sin != nullptr && positions != nullptr);
    const bool inter      = has_rope && (rope_interleaved != 0);
    const bool fp8        = (kv_fp8 != 0);

    const auto* qkv16  = static_cast<const uint16_t*>(qkv_bf16);
    const auto* bias16 = static_cast<const uint16_t*>(qkv_bias_bf16);
    const auto* qnw16  = static_cast<const uint16_t*>(q_norm_w);
    const auto* knw16  = static_cast<const uint16_t*>(k_norm_w);
    auto*       qout16 = static_cast<uint16_t*>(q_out_bf16);

    #define CALL_QKV_C(HB, HQN, GN) \
        sybila_std_gqa_cdna::dispatch_qkv_cdna<HB, HQN, GN>( \
            qkv16, qkv_stride, bias16, qnw16, knw16, cos_sin, positions, kv_slots, \
            k_cache, v_cache, qout16, num_tokens, q_heads_local, kv_heads_local, \
            head_dim, rotary_dim, norm_eps, has_rope, inter, fp8, stream)

    if (has_bias) {
        if (has_qknorm) {
            if (is_gemma) CALL_QKV_C(true, true, true);
            else          CALL_QKV_C(true, true, false);
        } else {
            CALL_QKV_C(true, false, false);
        }
    } else {
        if (has_qknorm) {
            if (is_gemma) CALL_QKV_C(false, true, true);
            else          CALL_QKV_C(false, true, false);
        } else {
            CALL_QKV_C(false, false, false);
        }
    }
    #undef CALL_QKV_C
}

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
        head_dim <= 0 || head_dim > 512 || bt_stride <= 0 ||
        q_bf16 == nullptr || k_cache == nullptr || v_cache == nullptr ||
        block_table == nullptr || token_to_req_slot == nullptr ||
        positions == nullptr || out_bf16 == nullptr) {
        return;
    }

    int32_t splits = (num_splits > 1 && split_m != nullptr && split_l != nullptr && split_o != nullptr)
        ? num_splits : 1;
    if (splits > 65535) splits = 65535;

    // Dynamic cu_count-scaled split auto-tuning (always 1 <= splits <= caller num_splits!):
    //  - Auto-collapses to SINGLE_PASS (splits==1, skips Stage-2!) when base grid already saturates CUs
    //  - Aligns multi-split grids to 1x CU (NWAVES=8, 0 tail wave) or caps over-splitting at 2x CU
    const bool fast_aligned =
        ((reinterpret_cast<uintptr_t>(q_bf16) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(k_cache) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(v_cache) & 7u) == 0u) &&
        ((q_heads_local % kv_heads_local) == 0) &&
        (head_dim == 64 || head_dim == 128 || head_dim == 256);
    if (splits > 1 && fast_aligned) {
        const int cu      = sybila_std_gqa_cdna::get_cached_cu_count();
        const int hq_est  = sybila_std_gqa_cdna::choose_decode_hq_cdna(
            num_tokens, q_heads_local, kv_heads_local, splits, cu);
        const int64_t base_ctas = int64_t(num_tokens) * (q_heads_local / hq_est);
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

    const bool has_softcap = (attn_logit_softcap > 0.0f);
    const float inv_sc     = has_softcap ? (1.0f / attn_logit_softcap) : 0.0f;

    const auto* q16   = static_cast<const uint16_t*>(q_bf16);
    auto*       out16 = static_cast<uint16_t*>(out_bf16);

    #define CALL_DEC_C(SP, FP8, SC) \
        sybila_std_gqa_cdna::dispatch_decode_cdna<SP, FP8, SC>( \
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, \
            split_m, split_l, split_o, out16, num_tokens, q_heads_local, kv_heads_local, \
            head_dim, splits, attn_scale, attn_logit_softcap, inv_sc, window_size, stream)

    if (splits == 1) {
        if (kv_fp8) {
            if (has_softcap) CALL_DEC_C(true, true, true);
            else             CALL_DEC_C(true, true, false);
        } else {
            if (has_softcap) CALL_DEC_C(true, false, true);
            else             CALL_DEC_C(true, false, false);
        }
    } else {
        if (kv_fp8) {
            if (has_softcap) CALL_DEC_C(false, true, true);
            else             CALL_DEC_C(false, true, false);
        } else {
            if (has_softcap) CALL_DEC_C(false, false, true);
            else             CALL_DEC_C(false, false, false);
        }
        sybila_std_gqa_cdna::std_paged_gqa_stage2_reduce_wave64_kernel
            <<<dim3(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local)),
               dim3(64u), 0, stream>>>(
                split_m, split_l, split_o, out16, q_heads_local, head_dim, splits);
    }
    #undef CALL_DEC_C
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
        head_dim <= 0 || head_dim > 512 || bt_stride <= 0 ||
        q_bf16 == nullptr || k_cache == nullptr || v_cache == nullptr ||
        block_table == nullptr || token_to_req_slot == nullptr ||
        positions == nullptr || out_bf16 == nullptr) {
        return;
    }

    const bool has_softcap = (attn_logit_softcap > 0.0f);
    const float inv_sc     = has_softcap ? (1.0f / attn_logit_softcap) : 0.0f;
    const auto* q16        = static_cast<const uint16_t*>(q_bf16);
    auto*       out16      = static_cast<uint16_t*>(out_bf16);

    if (kv_fp8) {
        if (has_softcap) {
            sybila_std_gqa_cdna::dispatch_prefill_cdna<true, true>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                num_tokens, q_heads_local, kv_heads_local, head_dim, attn_scale, attn_logit_softcap, inv_sc, window_size, stream);
        } else {
            sybila_std_gqa_cdna::dispatch_prefill_cdna<true, false>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                num_tokens, q_heads_local, kv_heads_local, head_dim, attn_scale, 0.0f, 0.0f, window_size, stream);
        }
    } else {
        if (has_softcap) {
            sybila_std_gqa_cdna::dispatch_prefill_cdna<false, true>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                num_tokens, q_heads_local, kv_heads_local, head_dim, attn_scale, attn_logit_softcap, inv_sc, window_size, stream);
        } else {
            sybila_std_gqa_cdna::dispatch_prefill_cdna<false, false>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                num_tokens, q_heads_local, kv_heads_local, head_dim, attn_scale, 0.0f, 0.0f, window_size, stream);
        }
    }
}

void sybila_std_geglu_bf16(
    const void* gate_up_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     inter_dim,
    int32_t     approx_tanh,
    hipStream_t stream
) {
    if (num_tokens <= 0 || inter_dim <= 0 || gate_up_bf16 == nullptr || out_bf16 == nullptr) return;
    const bool vec8 = ((inter_dim & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(gate_up_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u);
    if (vec8) {
        const int64_t total  = int64_t(num_tokens) * (inter_dim >> 3);
        int64_t       blocks = (total + 255) / 256;
        if (blocks > 65535) blocks = 65535;
        if (approx_tanh != 0) {
            sybila_std_gqa_cdna::std_geglu_bf16_vec8_kernel<true><<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
                static_cast<const uint16_t*>(gate_up_bf16), static_cast<uint16_t*>(out_bf16), num_tokens, inter_dim);
        } else {
            sybila_std_gqa_cdna::std_geglu_bf16_vec8_kernel<false><<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
                static_cast<const uint16_t*>(gate_up_bf16), static_cast<uint16_t*>(out_bf16), num_tokens, inter_dim);
        }
        return;
    }
    const int64_t total  = int64_t(num_tokens) * inter_dim;
    int64_t       blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    if (approx_tanh != 0) {
        sybila_std_gqa_cdna::std_geglu_bf16_scalar_kernel<true><<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
            static_cast<const uint16_t*>(gate_up_bf16), static_cast<uint16_t*>(out_bf16), num_tokens, inter_dim);
    } else {
        sybila_std_gqa_cdna::std_geglu_bf16_scalar_kernel<false><<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
            static_cast<const uint16_t*>(gate_up_bf16), static_cast<uint16_t*>(out_bf16), num_tokens, inter_dim);
    }
}

void sybila_std_moe_bf16_g1_act(
    const void*    x_bf16,
    const void*    w13_bf16,
    const int32_t* topk_ids,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        topk,
    int32_t        act_kind,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || inter_local <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w13_bf16 == nullptr || topk_ids == nullptr || inter_bf16 == nullptr) {
        return;
    }
    const int64_t total_slots = int64_t(num_tokens) * topk;
    if (total_slots <= 0 || total_slots > 0x7FFFFFFFLL) return;

    if (num_tokens >= 4) {
        const dim3 grid(static_cast<unsigned>((total_slots + 63) / 64),
                        static_cast<unsigned>((inter_local + 63) / 64));
        if (act_kind == 1) {
            sybila_std_gqa_cdna::std_moe_bf16_g1_act_mfma_kernel<1><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w13_bf16),
                topk_ids, static_cast<uint16_t*>(inter_bf16),
                static_cast<int32_t>(total_slots), hidden_size, inter_local, topk);
        } else if (act_kind == 2) {
            sybila_std_gqa_cdna::std_moe_bf16_g1_act_mfma_kernel<2><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w13_bf16),
                topk_ids, static_cast<uint16_t*>(inter_bf16),
                static_cast<int32_t>(total_slots), hidden_size, inter_local, topk);
        } else {
            sybila_std_gqa_cdna::std_moe_bf16_g1_act_mfma_kernel<0><<<grid, 256, 0, stream>>>(
                static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w13_bf16),
                topk_ids, static_cast<uint16_t*>(inter_bf16),
                static_cast<int32_t>(total_slots), hidden_size, inter_local, topk);
        }
        return;
    }

    const dim3 grid(static_cast<unsigned>(total_slots), static_cast<unsigned>((inter_local + 7) / 8));
    if (act_kind == 1) {
        sybila_std_gqa_cdna::std_moe_bf16_g1_act_wave64_kernel<1><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w13_bf16),
            topk_ids, static_cast<uint16_t*>(inter_bf16), hidden_size, inter_local, topk);
    } else if (act_kind == 2) {
        sybila_std_gqa_cdna::std_moe_bf16_g1_act_wave64_kernel<2><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w13_bf16),
            topk_ids, static_cast<uint16_t*>(inter_bf16), hidden_size, inter_local, topk);
    } else {
        sybila_std_gqa_cdna::std_moe_bf16_g1_act_wave64_kernel<0><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w13_bf16),
            topk_ids, static_cast<uint16_t*>(inter_bf16), hidden_size, inter_local, topk);
    }
}

void sybila_std_moe_bf16_g2_reduce(
    const void*    inter_bf16,
    const void*    w2_bf16,
    const int32_t* topk_ids,
    const float*   topk_weights,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || inter_local <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_bf16 == nullptr || topk_ids == nullptr ||
        topk_weights == nullptr || out_f32 == nullptr) {
        return;
    }
    if (num_tokens >= 4) {
        const dim3 grid(static_cast<unsigned>((num_tokens + 15) / 16),
                        static_cast<unsigned>((hidden_size + 63) / 64));
        sybila_std_gqa_cdna::std_moe_bf16_g2_reduce_mfma_kernel<<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(inter_bf16), static_cast<const uint16_t*>(w2_bf16),
            topk_ids, topk_weights, out_f32, num_tokens, hidden_size, inter_local, topk);
        return;
    }
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((hidden_size + 7) / 8));
    sybila_std_gqa_cdna::std_moe_bf16_g2_reduce_wave64_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(inter_bf16), static_cast<const uint16_t*>(w2_bf16),
        topk_ids, topk_weights, out_f32, hidden_size, inter_local, topk);
}

} // namespace sybila::kernels::cdna
