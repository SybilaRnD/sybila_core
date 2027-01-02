// ============================================================================
// sybila_core Architecture Kernel (CDNA Wave64): Universal Standard GQA,
// QK-Norm/RoPE/KV-Insert, FlashDecoding Split-K, Varlen Prefill, GeGLU,
// Scale/Bias, Logit Softcap & BF16 MoE Kernels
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

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila_std_gqa_cdna {

constexpr int   kKvBlockSize   = sybila::kKvBlockSize; // 64
constexpr float kLog2E         = 1.4426950408889634f;
constexpr float kSqrt2OverPi   = 0.7978845608028654f;
constexpr float kInvSqrt2      = 0.7071067811865475f;
constexpr float kGeluTanhCoeff = 0.044715f;

__host__ __device__ __forceinline__ int32_t kv_fp8_scale_off(int32_t head_dim) {
    return (head_dim + 3) & ~3;
}

__host__ __device__ __forceinline__ int32_t kv_fp8_row_bytes(int32_t head_dim) {
    return kv_fp8_scale_off(head_dim) + 4;
}

// ============================================================================
// Core Scalar / Vector / Wave64 DPP Primitives (CDNA2/3/4)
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
    return uint32_t(f32_to_bf16_rne(a)) | (uint32_t(f32_to_bf16_rne(b)) << 16);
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

__device__ __forceinline__ float wave64_sum_dpp(float v) {
    v = row16_sum_dpp(v);
    return (readlane_f32(v, 0) + readlane_f32(v, 16)) + (readlane_f32(v, 32) + readlane_f32(v, 48));
}

__device__ __forceinline__ float wave64_max_dpp(float v) {
    v = row16_max_dpp(v);
    return fmaxf(fmaxf(readlane_f32(v, 0), readlane_f32(v, 16)),
                 fmaxf(readlane_f32(v, 32), readlane_f32(v, 48)));
}

__device__ __forceinline__ float safe_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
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

// ============================================================================
// 1. Wave64 Fused QKV Bias + Optional QK-RMSNorm + RoPE + Paged KV Insert
//    1 Wave64 (64 threads, 8 waves/CU occupancy) per (token, head).
//    1-cycle DPP reductions + compact 2 KiB LDS RoPE partner buffer.
// ============================================================================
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
            int idx = 0;
            for (int d = lane; d < head_dim; d += 64) {
                dst[d] = f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[idx++] * inv_scale, -448.0f), 448.0f));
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
        int idx = 0;
        for (int d = lane; d < head_dim; d += 64) {
            dst[d] = f32_to_fp8_e4m3fn_rne(fminf(fmaxf(vals[idx++] * inv_scale, -448.0f), 448.0f));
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
// 2. CDNA Wave64 FlashDecoding Paged GQA Decode (4-Wave In-LDS Merge +
//    GQA Head Sharing HQ=1/2/4 + 1-Cycle DPP + Specialized HD=64/128/256!)
//    Zero VGPR spills, <= 4 KiB LDS, 100% hipGraph-capturable.
// ============================================================================
template <int HD, int HQ, int NWAVES, bool SINGLE_PASS, bool KV_FP8, bool HAS_SOFTCAP>
__global__ __launch_bounds__(NWAVES * 64, 2)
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
    constexpr int VEC = HD / 64; // 1, 2, or 4 elems/lane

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

    float qf[HQ][VEC];
    float acc[HQ][VEC];
    float m_max[HQ], l_sum[HQ];
    constexpr float kNegInf = -__builtin_inff();

    #pragma unroll
    for (int h = 0; h < HQ; ++h) {
        m_max[h] = kNegInf;
        l_sum[h] = 0.0f;
        const int hq = hq0 + h;
        const bool valid_h = (h_local0 + h < gqa_ratio && hq < q_heads_local);
        const uint16_t* q_row = valid_h ? (q_bf16 + (int64_t(tok) * q_heads_local + hq) * HD) : nullptr;
        if constexpr (VEC == 1) {
            qf[h][0]  = valid_h ? (bf16_to_f32(q_row[lane]) * q_mul) : 0.0f;
            acc[h][0] = 0.0f;
        } else if constexpr (VEC == 2) {
            const uint32_t q2 = valid_h ? reinterpret_cast<const uint32_t*>(q_row)[lane] : 0u;
            qf[h][0] = bf16_lo_to_f32(q2) * q_mul;
            qf[h][1] = bf16_hi_to_f32(q2) * q_mul;
            acc[h][0] = acc[h][1] = 0.0f;
        } else {
            const uint2 q4 = valid_h ? reinterpret_cast<const uint2*>(q_row)[lane] : make_uint2(0u, 0u);
            qf[h][0] = bf16_lo_to_f32(q4.x) * q_mul;
            qf[h][1] = bf16_hi_to_f32(q4.x) * q_mul;
            qf[h][2] = bf16_lo_to_f32(q4.y) * q_mul;
            qf[h][3] = bf16_hi_to_f32(q4.y) * q_mul;
            acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.0f;
        }
    }

    constexpr int32_t kFp8RowBytes = HD + 4; // 68, 132, or 260 (all multiples of 4)
    const uint8_t*  k_u8  = static_cast<const uint8_t*>(k_cache_ptr);
    const uint8_t*  v_u8  = static_cast<const uint8_t*>(v_cache_ptr);
    const uint16_t* k_u16 = static_cast<const uint16_t*>(k_cache_ptr);
    const uint16_t* v_u16 = static_cast<const uint16_t*>(v_cache_ptr);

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
        const uint32_t my_lo = uint32_t(uint64_t(my_ptok));
        const uint32_t my_hi = uint32_t(uint64_t(my_ptok) >> 32);

        while (vmask != 0ULL) {
            const int kl = __builtin_ctzll(vmask);
            vmask &= (vmask - 1ULL);
            const int64_t pt = int64_t(
                uint64_t(__builtin_amdgcn_readlane(int(my_lo), kl)) |
                (uint64_t(__builtin_amdgcn_readlane(int(my_hi), kl)) << 32));

            float kf[VEC], vf[VEC];
            if constexpr (KV_FP8) {
                const uint8_t* kr = k_u8 + pt * kFp8RowBytes;
                const uint8_t* vr = v_u8 + pt * kFp8RowBytes;
                const float ksc   = *reinterpret_cast<const float*>(kr + HD);
                const float vsc   = *reinterpret_cast<const float*>(vr + HD);
                if constexpr (VEC == 1) {
                    kf[0] = fp8_e4m3fn_to_f32(kr[lane]) * ksc;
                    vf[0] = fp8_e4m3fn_to_f32(vr[lane]) * vsc;
                } else if constexpr (VEC == 2) {
                    const uint16_t kp = reinterpret_cast<const uint16_t*>(kr)[lane];
                    const uint16_t vp = reinterpret_cast<const uint16_t*>(vr)[lane];
                    kf[0] = fp8_e4m3fn_to_f32(kp & 0xFFu) * ksc;
                    kf[1] = fp8_e4m3fn_to_f32(kp >> 8)    * ksc;
                    vf[0] = fp8_e4m3fn_to_f32(vp & 0xFFu) * vsc;
                    vf[1] = fp8_e4m3fn_to_f32(vp >> 8)    * vsc;
                } else {
                    const uint32_t kp = reinterpret_cast<const uint32_t*>(kr)[lane];
                    const uint32_t vp = reinterpret_cast<const uint32_t*>(vr)[lane];
                    kf[0] = fp8_e4m3fn_to_f32( kp        & 0xFFu) * ksc;
                    kf[1] = fp8_e4m3fn_to_f32((kp >>  8) & 0xFFu) * ksc;
                    kf[2] = fp8_e4m3fn_to_f32((kp >> 16) & 0xFFu) * ksc;
                    kf[3] = fp8_e4m3fn_to_f32((kp >> 24) & 0xFFu) * ksc;
                    vf[0] = fp8_e4m3fn_to_f32( vp        & 0xFFu) * vsc;
                    vf[1] = fp8_e4m3fn_to_f32((vp >>  8) & 0xFFu) * vsc;
                    vf[2] = fp8_e4m3fn_to_f32((vp >> 16) & 0xFFu) * vsc;
                    vf[3] = fp8_e4m3fn_to_f32((vp >> 24) & 0xFFu) * vsc;
                }
            } else {
                const uint16_t* kr = k_u16 + pt * HD;
                const uint16_t* vr = v_u16 + pt * HD;
                if constexpr (VEC == 1) {
                    kf[0] = bf16_to_f32(kr[lane]);
                    vf[0] = bf16_to_f32(vr[lane]);
                } else if constexpr (VEC == 2) {
                    const uint32_t kp = reinterpret_cast<const uint32_t*>(kr)[lane];
                    const uint32_t vp = reinterpret_cast<const uint32_t*>(vr)[lane];
                    kf[0] = bf16_lo_to_f32(kp); kf[1] = bf16_hi_to_f32(kp);
                    vf[0] = bf16_lo_to_f32(vp); vf[1] = bf16_hi_to_f32(vp);
                } else {
                    const uint2 kp = reinterpret_cast<const uint2*>(kr)[lane];
                    const uint2 vp = reinterpret_cast<const uint2*>(vr)[lane];
                    kf[0] = bf16_lo_to_f32(kp.x); kf[1] = bf16_hi_to_f32(kp.x);
                    kf[2] = bf16_lo_to_f32(kp.y); kf[3] = bf16_hi_to_f32(kp.y);
                    vf[0] = bf16_lo_to_f32(vp.x); vf[1] = bf16_hi_to_f32(vp.x);
                    vf[2] = bf16_lo_to_f32(vp.y); vf[3] = bf16_hi_to_f32(vp.y);
                }
            }

            #pragma unroll
            for (int h = 0; h < HQ; ++h) {
                float dot = qf[h][0] * kf[0];
                if constexpr (VEC >= 2) dot = fmaf(qf[h][1], kf[1], dot);
                if constexpr (VEC >= 4) dot = fmaf(qf[h][2], kf[2], fmaf(qf[h][3], kf[3], dot));
                float qk = wave64_sum_dpp(dot);
                if constexpr (HAS_SOFTCAP) {
                    qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;
                }
                if (isfinite(qk)) {
                    const float nm = fmaxf(m_max[h], qk);
                    const float al = (m_max[h] == kNegInf || !isfinite(nm)) ? 0.0f : exp2f(m_max[h] - nm);
                    const float p  = isfinite(nm) ? exp2f(qk - nm) : 0.0f;
                    l_sum[h] = fmaf(l_sum[h], al, p);
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v) {
                        acc[h][v] = fmaf(acc[h][v], al, p * vf[v]);
                    }
                    m_max[h] = nm;
                }
            }
        }
    }

    // Compact in-LDS wave merge (1 head at a time -> <= 4 KiB LDS for HD=256, NWAVES=4!)
    __shared__ float s_m[NWAVES];
    __shared__ float s_l[NWAVES];
    __shared__ float s_o[NWAVES][HD];

    #pragma unroll
    for (int h = 0; h < HQ; ++h) {
        if (lane == 0) {
            s_m[wave] = m_max[h];
            s_l[wave] = l_sum[h];
        }
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            s_o[wave][lane * VEC + v] = acc[h][v];
        }
        __syncthreads();

        if (wave == 0) {
            const int hq = hq0 + h;
            if (h_local0 + h < gqa_ratio && hq < q_heads_local) {
                float gm = kNegInf;
                #pragma unroll
                for (int w = 0; w < NWAVES; ++w) {
                    const float mw = s_m[w];
                    const float lw = s_l[w];
                    if (lw > 0.0f && isfinite(mw) && mw > gm) gm = mw;
                }
                float gl = 0.0f;
                float go[VEC];
                #pragma unroll
                for (int v = 0; v < VEC; ++v) go[v] = 0.0f;
                if (isfinite(gm)) {
                    #pragma unroll
                    for (int w = 0; w < NWAVES; ++w) {
                        const float lw = s_l[w];
                        const float mw = s_m[w];
                        if (lw <= 0.0f || !isfinite(mw)) continue;
                        const float wt = isfinite(mw - gm) ? exp2f(mw - gm) : 0.0f;
                        gl = fmaf(lw, wt, gl);
                        #pragma unroll
                        for (int v = 0; v < VEC; ++v) {
                            go[v] = fmaf(s_o[w][lane * VEC + v], wt, go[v]);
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
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v) {
                        so_row[lane * VEC + v] = go[v];
                    }
                }
            }
        }
        if (h + 1 < HQ) __syncthreads();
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

    const uint8_t*  k_u8  = static_cast<const uint8_t*>(k_cache_ptr);
    const uint8_t*  v_u8  = static_cast<const uint8_t*>(v_cache_ptr);
    const uint16_t* k_u16 = static_cast<const uint16_t*>(k_cache_ptr);
    const uint16_t* v_u16 = static_cast<const uint16_t*>(v_cache_ptr);
    const int32_t   fp8_rb = kv_fp8_row_bytes(head_dim);
    const int32_t   fp8_so = kv_fp8_scale_off(head_dim);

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
                    dot   = fmaf(qv[i], fp8_e4m3fn_to_f32(kr[d]) * ksc, dot);
                    vv[i] = fp8_e4m3fn_to_f32(vr[d]) * vsc;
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
            const float nm = fmaxf(m_max, qk);
            const float al = (m_max == kNegInf || !isfinite(nm)) ? 0.0f : exp2f(m_max - nm);
            const float p  = isfinite(nm) ? exp2f(qk - nm) : 0.0f;
            l_sum = fmaf(l_sum, al, p);
            for (int i = 0; i < n_iters; ++i) {
                ov[i] = fmaf(ov[i], al, p * vv[i]);
            }
            m_max = nm;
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

    float m_max = kNegInf;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = split_m[base + s];
        const float ls = split_l[base + s];
        if (ls > 0.0f && isfinite(ms) && ms > m_max) m_max = ms;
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
            const float w = isfinite(ms - m_max) ? exp2f(ms - m_max) : 0.0f;
            l_tot = fmaf(ls, w, l_tot);
            const float* so_s = split_o + (base + s) * head_dim;
            for (int i = 0; i < n_iters; ++i) {
                const int d = i * 64 + lane;
                if (d < head_dim) o_acc[i] = fmaf(so_s[d], w, o_acc[i]);
            }
        }
    }

    const int64_t out_base = (int64_t(tok) * q_heads_local + hq) * head_dim;
    const float   inv_l    = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
    for (int i = 0; i < n_iters; ++i) {
        const int d = i * 64 + lane;
        if (d < head_dim) out_bf16[out_base + d] = f32_to_bf16_rne(o_acc[i] * inv_l);
    }
}

// ============================================================================
// 3. CDNA Wave64 Multi-Token GQA Prefill (4 Waves/CTA = 4 Consecutive Q Tokens
//    x HQ Shared GQA Heads, L1 KV Block Reuse, 0 LDS, 0 Spills, Varlen-Safe!)
// ============================================================================
template <int HD, int HQ, bool KV_FP8, bool HAS_SOFTCAP>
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
    int32_t                      groups_per_kv,
    float                        attn_scale,
    float                        softcap,
    float                        inv_softcap,
    int32_t                      window_size
) {
    static_assert(HD == 64 || HD == 128 || HD == 256, "Specialized HD must be 64, 128, or 256");
    constexpr int VEC = HD / 64;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6; // 0..3 -> 4 tokens per CTA
    const int lane = tid & 63;
    const int tok  = int(blockIdx.x) * 4 + wave;
    if (tok >= num_tokens) return;

    const int grp       = int(blockIdx.y);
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

    const int32_t* bt_row = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const float q_mul     = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2E);

    float qf[HQ][VEC];
    float acc[HQ][VEC];
    float m_max[HQ], l_sum[HQ];
    constexpr float kNegInf = -__builtin_inff();

    #pragma unroll
    for (int h = 0; h < HQ; ++h) {
        m_max[h] = kNegInf;
        l_sum[h] = 0.0f;
        const int hq = hq0 + h;
        const bool valid_h = (h_local0 + h < gqa_ratio && hq < q_heads_local);
        const uint16_t* q_row = valid_h ? (q_bf16 + (int64_t(tok) * q_heads_local + hq) * HD) : nullptr;
        if constexpr (VEC == 1) {
            qf[h][0]  = valid_h ? (bf16_to_f32(q_row[lane]) * q_mul) : 0.0f;
            acc[h][0] = 0.0f;
        } else if constexpr (VEC == 2) {
            const uint32_t q2 = valid_h ? reinterpret_cast<const uint32_t*>(q_row)[lane] : 0u;
            qf[h][0] = bf16_lo_to_f32(q2) * q_mul;
            qf[h][1] = bf16_hi_to_f32(q2) * q_mul;
            acc[h][0] = acc[h][1] = 0.0f;
        } else {
            const uint2 q4 = valid_h ? reinterpret_cast<const uint2*>(q_row)[lane] : make_uint2(0u, 0u);
            qf[h][0] = bf16_lo_to_f32(q4.x) * q_mul;
            qf[h][1] = bf16_hi_to_f32(q4.x) * q_mul;
            qf[h][2] = bf16_lo_to_f32(q4.y) * q_mul;
            qf[h][3] = bf16_hi_to_f32(q4.y) * q_mul;
            acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.0f;
        }
    }

    constexpr int32_t kFp8RowBytes = HD + 4;
    const uint8_t*  k_u8  = static_cast<const uint8_t*>(k_cache_ptr);
    const uint8_t*  v_u8  = static_cast<const uint8_t*>(v_cache_ptr);
    const uint16_t* k_u16 = static_cast<const uint16_t*>(k_cache_ptr);
    const uint16_t* v_u16 = static_cast<const uint16_t*>(v_cache_ptr);

    for (int64_t j_blk = j_lower; j_blk < j_upper; j_blk += 64) {
        const int32_t cnt = (j_upper - j_blk < 64) ? int32_t(j_upper - j_blk) : 64;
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
        const uint32_t my_lo = uint32_t(uint64_t(my_ptok));
        const uint32_t my_hi = uint32_t(uint64_t(my_ptok) >> 32);

        while (vmask != 0ULL) {
            const int kl = __builtin_ctzll(vmask);
            vmask &= (vmask - 1ULL);
            const int64_t pt = int64_t(
                uint64_t(__builtin_amdgcn_readlane(int(my_lo), kl)) |
                (uint64_t(__builtin_amdgcn_readlane(int(my_hi), kl)) << 32));

            float kf[VEC], vf[VEC];
            if constexpr (KV_FP8) {
                const uint8_t* kr = k_u8 + pt * kFp8RowBytes;
                const uint8_t* vr = v_u8 + pt * kFp8RowBytes;
                const float ksc   = *reinterpret_cast<const float*>(kr + HD);
                const float vsc   = *reinterpret_cast<const float*>(vr + HD);
                if constexpr (VEC == 1) {
                    kf[0] = fp8_e4m3fn_to_f32(kr[lane]) * ksc;
                    vf[0] = fp8_e4m3fn_to_f32(vr[lane]) * vsc;
                } else if constexpr (VEC == 2) {
                    const uint16_t kp = reinterpret_cast<const uint16_t*>(kr)[lane];
                    const uint16_t vp = reinterpret_cast<const uint16_t*>(vr)[lane];
                    kf[0] = fp8_e4m3fn_to_f32(kp & 0xFFu) * ksc;
                    kf[1] = fp8_e4m3fn_to_f32(kp >> 8)    * ksc;
                    vf[0] = fp8_e4m3fn_to_f32(vp & 0xFFu) * vsc;
                    vf[1] = fp8_e4m3fn_to_f32(vp >> 8)    * vsc;
                } else {
                    const uint32_t kp = reinterpret_cast<const uint32_t*>(kr)[lane];
                    const uint32_t vp = reinterpret_cast<const uint32_t*>(vr)[lane];
                    kf[0] = fp8_e4m3fn_to_f32( kp        & 0xFFu) * ksc;
                    kf[1] = fp8_e4m3fn_to_f32((kp >>  8) & 0xFFu) * ksc;
                    kf[2] = fp8_e4m3fn_to_f32((kp >> 16) & 0xFFu) * ksc;
                    kf[3] = fp8_e4m3fn_to_f32((kp >> 24) & 0xFFu) * ksc;
                    vf[0] = fp8_e4m3fn_to_f32( vp        & 0xFFu) * vsc;
                    vf[1] = fp8_e4m3fn_to_f32((vp >>  8) & 0xFFu) * vsc;
                    vf[2] = fp8_e4m3fn_to_f32((vp >> 16) & 0xFFu) * vsc;
                    vf[3] = fp8_e4m3fn_to_f32((vp >> 24) & 0xFFu) * vsc;
                }
            } else {
                const uint16_t* kr = k_u16 + pt * HD;
                const uint16_t* vr = v_u16 + pt * HD;
                if constexpr (VEC == 1) {
                    kf[0] = bf16_to_f32(kr[lane]);
                    vf[0] = bf16_to_f32(vr[lane]);
                } else if constexpr (VEC == 2) {
                    const uint32_t kp = reinterpret_cast<const uint32_t*>(kr)[lane];
                    const uint32_t vp = reinterpret_cast<const uint32_t*>(vr)[lane];
                    kf[0] = bf16_lo_to_f32(kp); kf[1] = bf16_hi_to_f32(kp);
                    vf[0] = bf16_lo_to_f32(vp); vf[1] = bf16_hi_to_f32(vp);
                } else {
                    const uint2 kp = reinterpret_cast<const uint2*>(kr)[lane];
                    const uint2 vp = reinterpret_cast<const uint2*>(vr)[lane];
                    kf[0] = bf16_lo_to_f32(kp.x); kf[1] = bf16_hi_to_f32(kp.x);
                    kf[2] = bf16_lo_to_f32(kp.y); kf[3] = bf16_hi_to_f32(kp.y);
                    vf[0] = bf16_lo_to_f32(vp.x); vf[1] = bf16_hi_to_f32(vp.x);
                    vf[2] = bf16_lo_to_f32(vp.y); vf[3] = bf16_hi_to_f32(vp.y);
                }
            }

            #pragma unroll
            for (int h = 0; h < HQ; ++h) {
                float dot = qf[h][0] * kf[0];
                if constexpr (VEC >= 2) dot = fmaf(qf[h][1], kf[1], dot);
                if constexpr (VEC >= 4) dot = fmaf(qf[h][2], kf[2], fmaf(qf[h][3], kf[3], dot));
                float qk = wave64_sum_dpp(dot);
                if constexpr (HAS_SOFTCAP) {
                    qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;
                }
                if (isfinite(qk)) {
                    const float nm = fmaxf(m_max[h], qk);
                    const float al = (m_max[h] == kNegInf || !isfinite(nm)) ? 0.0f : exp2f(m_max[h] - nm);
                    const float p  = isfinite(nm) ? exp2f(qk - nm) : 0.0f;
                    l_sum[h] = fmaf(l_sum[h], al, p);
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v) {
                        acc[h][v] = fmaf(acc[h][v], al, p * vf[v]);
                    }
                    m_max[h] = nm;
                }
            }
        }
    }

    #pragma unroll
    for (int h = 0; h < HQ; ++h) {
        const int hq = hq0 + h;
        if (h_local0 + h >= gqa_ratio || hq >= q_heads_local) continue;
        const float inv_l = (l_sum[h] > 0.0f && isfinite(l_sum[h])) ? (1.0f / l_sum[h]) : 0.0f;
        uint16_t* o_row = out_bf16 + (int64_t(tok) * q_heads_local + hq) * HD;
        if constexpr (VEC == 1) {
            o_row[lane] = f32_to_bf16_rne(acc[h][0] * inv_l);
        } else if constexpr (VEC == 2) {
            reinterpret_cast<uint32_t*>(o_row)[lane] =
                f32x2_to_bf16x2_rne(acc[h][0] * inv_l, acc[h][1] * inv_l);
        } else {
            reinterpret_cast<uint2*>(o_row)[lane] = make_uint2(
                f32x2_to_bf16x2_rne(acc[h][0] * inv_l, acc[h][1] * inv_l),
                f32x2_to_bf16x2_rne(acc[h][2] * inv_l, acc[h][3] * inv_l));
        }
    }
}

// ============================================================================
// 4. Vectorized GeGLU, Scale+Bias, Softcap & Wave64 BF16 MoE Kernels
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

template <int ACT_KIND>
__global__ __launch_bounds__(256, 2)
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
    const int wave = tid >> 6; // 0..3
    const int lane = tid & 63;

    const int e = topk_ids[slot];
    if (e < 0) return;

    const int tok = slot / topk;
    const uint16_t* x_row = x_bf16 + int64_t(tok) * hidden_size;
    const uint16_t* exp_w = w13_bf16 + int64_t(e) * (2LL * inter_local) * hidden_size;

    const bool vec8 = ((hidden_size & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(exp_w) & 15u) == 0u);

    for (int r = wave; r < kRowsPerBlock; r += 4) {
        const int n = n0 + r;
        if (n >= inter_local) break;

        const uint16_t* wg_row = exp_w + int64_t(n) * hidden_size;
        const uint16_t* wu_row = exp_w + int64_t(inter_local + n) * hidden_size;
        float g_tot = 0.0f, u_tot = 0.0f;

        if (vec8) {
            const int h8 = hidden_size >> 3;
            const uint4* x4  = reinterpret_cast<const uint4*>(x_row);
            const uint4* wg4 = reinterpret_cast<const uint4*>(wg_row);
            const uint4* wu4 = reinterpret_cast<const uint4*>(wu_row);
            for (int i = lane; i < h8; i += 64) {
                const uint4 xv = x4[i];
                const uint4 gv = wg4[i];
                const uint4 uv = wu4[i];
                const float x0 = bf16_lo_to_f32(xv.x), x1 = bf16_hi_to_f32(xv.x);
                const float x2 = bf16_lo_to_f32(xv.y), x3 = bf16_hi_to_f32(xv.y);
                const float x4f = bf16_lo_to_f32(xv.z), x5 = bf16_hi_to_f32(xv.z);
                const float x6 = bf16_lo_to_f32(xv.w), x7 = bf16_hi_to_f32(xv.w);
                g_tot = fmaf(x0, bf16_lo_to_f32(gv.x), fmaf(x1, bf16_hi_to_f32(gv.x), g_tot));
                g_tot = fmaf(x2, bf16_lo_to_f32(gv.y), fmaf(x3, bf16_hi_to_f32(gv.y), g_tot));
                g_tot = fmaf(x4f, bf16_lo_to_f32(gv.z), fmaf(x5, bf16_hi_to_f32(gv.z), g_tot));
                g_tot = fmaf(x6, bf16_lo_to_f32(gv.w), fmaf(x7, bf16_hi_to_f32(gv.w), g_tot));
                u_tot = fmaf(x0, bf16_lo_to_f32(uv.x), fmaf(x1, bf16_hi_to_f32(uv.x), u_tot));
                u_tot = fmaf(x2, bf16_lo_to_f32(uv.y), fmaf(x3, bf16_hi_to_f32(uv.y), u_tot));
                u_tot = fmaf(x4f, bf16_lo_to_f32(uv.z), fmaf(x5, bf16_hi_to_f32(uv.z), u_tot));
                u_tot = fmaf(x6, bf16_lo_to_f32(uv.w), fmaf(x7, bf16_hi_to_f32(uv.w), u_tot));
            }
        } else {
            for (int k = lane; k < hidden_size; k += 64) {
                const float xv = bf16_to_f32(x_row[k]);
                g_tot = fmaf(xv, bf16_to_f32(wg_row[k]), g_tot);
                u_tot = fmaf(xv, bf16_to_f32(wu_row[k]), u_tot);
            }
        }

        g_tot = wave64_sum_dpp(g_tot);
        u_tot = wave64_sum_dpp(u_tot);
        if (lane == 0) {
            float act = 0.0f;
            if constexpr (ACT_KIND == 0)      act = safe_silu_f32(g_tot) * u_tot;
            else if constexpr (ACT_KIND == 1) act = gelu_tanh_f32(g_tot) * u_tot;
            else                              act = gelu_erf_f32(g_tot) * u_tot;
            inter_bf16[int64_t(slot) * inter_local + n] = f32_to_bf16_rne(act);
        }
    }
}

__global__ __launch_bounds__(256, 2)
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
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int32_t* tok_ids = topk_ids     + int64_t(tok) * topk;
    const float*   tok_w   = topk_weights + int64_t(tok) * topk;
    const bool vec8 = ((inter_local & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(w2_bf16) & 15u) == 0u);

    for (int r = wave; r < kRowsPerBlock; r += 4) {
        const int n = n0 + r;
        if (n >= hidden_size) break;

        float acc = 0.0f;
        for (int ks = 0; ks < topk; ++ks) {
            const int e = tok_ids[ks];
            if (e < 0) continue;
            const float rw = tok_w[ks];
            const uint16_t* x_row = inter_bf16 + (int64_t(tok) * topk + ks) * inter_local;
            const uint16_t* w_row = w2_bf16 + (int64_t(e) * hidden_size + n) * inter_local;
            float k_dot = 0.0f;

            if (vec8) {
                const int il8 = inter_local >> 3;
                const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
                const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
                for (int i = lane; i < il8; i += 64) {
                    const uint4 xv = x4[i];
                    const uint4 wv = w4[i];
                    k_dot = fmaf(bf16_lo_to_f32(xv.x), bf16_lo_to_f32(wv.x), k_dot);
                    k_dot = fmaf(bf16_hi_to_f32(xv.x), bf16_hi_to_f32(wv.x), k_dot);
                    k_dot = fmaf(bf16_lo_to_f32(xv.y), bf16_lo_to_f32(wv.y), k_dot);
                    k_dot = fmaf(bf16_hi_to_f32(xv.y), bf16_hi_to_f32(wv.y), k_dot);
                    k_dot = fmaf(bf16_lo_to_f32(xv.z), bf16_lo_to_f32(wv.z), k_dot);
                    k_dot = fmaf(bf16_hi_to_f32(xv.z), bf16_hi_to_f32(wv.z), k_dot);
                    k_dot = fmaf(bf16_lo_to_f32(xv.w), bf16_lo_to_f32(wv.w), k_dot);
                    k_dot = fmaf(bf16_hi_to_f32(xv.w), bf16_hi_to_f32(wv.w), k_dot);
                }
            } else {
                for (int k = lane; k < inter_local; k += 64) {
                    k_dot = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(w_row[k]), k_dot);
                }
            }
            acc = fmaf(rw, k_dot, acc);
        }
        acc = wave64_sum_dpp(acc);
        if (lane == 0) out_f32[int64_t(tok) * hidden_size + n] = acc;
    }
}

// ============================================================================
// Dispatch Helpers (Zero Hot-Path Tax Template Instantiations)
// ============================================================================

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
    const int gqa_ratio = q_heads_local / kv_heads_local;
    if (gqa_ratio >= 4 && (gqa_ratio % 4 == 0)) {
        const int gpk = gqa_ratio / 4;
        const dim3 grid(static_cast<unsigned>(num_tokens),
                        static_cast<unsigned>(kv_heads_local * gpk),
                        static_cast<unsigned>(SINGLE_PASS ? 1 : splits));
        std_paged_gqa_decode_cdna_kernel<HD, 4, 4, SINGLE_PASS, KV_FP8, HAS_SOFTCAP>
            <<<grid, dim3(256u), 0, stream>>>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                split_m, split_l, split_o, out16, q_heads_local, kv_heads_local,
                splits, gpk, attn_scale, softcap, inv_softcap, window_size);
    } else if (gqa_ratio >= 2 && (gqa_ratio % 2 == 0)) {
        const int gpk = gqa_ratio / 2;
        const dim3 grid(static_cast<unsigned>(num_tokens),
                        static_cast<unsigned>(kv_heads_local * gpk),
                        static_cast<unsigned>(SINGLE_PASS ? 1 : splits));
        std_paged_gqa_decode_cdna_kernel<HD, 2, 4, SINGLE_PASS, KV_FP8, HAS_SOFTCAP>
            <<<grid, dim3(256u), 0, stream>>>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                split_m, split_l, split_o, out16, q_heads_local, kv_heads_local,
                splits, gpk, attn_scale, softcap, inv_softcap, window_size);
    } else {
        const int gpk = gqa_ratio;
        const dim3 grid(static_cast<unsigned>(num_tokens),
                        static_cast<unsigned>(kv_heads_local * gpk),
                        static_cast<unsigned>(SINGLE_PASS ? 1 : splits));
        std_paged_gqa_decode_cdna_kernel<HD, 1, 4, SINGLE_PASS, KV_FP8, HAS_SOFTCAP>
            <<<grid, dim3(256u), 0, stream>>>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
                split_m, split_l, split_o, out16, q_heads_local, kv_heads_local,
                splits, gpk, attn_scale, softcap, inv_softcap, window_size);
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
    const unsigned gx = static_cast<unsigned>((num_tokens + 3) / 4);
    if (gqa_ratio >= 4 && (gqa_ratio % 4 == 0)) {
        const int gpk = gqa_ratio / 4;
        std_paged_gqa_prefill_cdna_kernel<HD, 4, KV_FP8, HAS_SOFTCAP>
            <<<dim3(gx, static_cast<unsigned>(kv_heads_local * gpk)), dim3(256u), 0, stream>>>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                num_tokens, q_heads_local, kv_heads_local, gpk, attn_scale, softcap, inv_softcap, window_size);
    } else if (gqa_ratio >= 2 && (gqa_ratio % 2 == 0)) {
        const int gpk = gqa_ratio / 2;
        std_paged_gqa_prefill_cdna_kernel<HD, 2, KV_FP8, HAS_SOFTCAP>
            <<<dim3(gx, static_cast<unsigned>(kv_heads_local * gpk)), dim3(256u), 0, stream>>>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                num_tokens, q_heads_local, kv_heads_local, gpk, attn_scale, softcap, inv_softcap, window_size);
    } else {
        const int gpk = gqa_ratio;
        std_paged_gqa_prefill_cdna_kernel<HD, 1, KV_FP8, HAS_SOFTCAP>
            <<<dim3(gx, static_cast<unsigned>(kv_heads_local * gpk)), dim3(256u), 0, stream>>>(
                q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, out16,
                num_tokens, q_heads_local, kv_heads_local, gpk, attn_scale, softcap, inv_softcap, window_size);
    }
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
                         ((reinterpret_cast<uintptr_t>(k_cache) & 7u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(v_cache) & 7u) == 0u);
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
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((hidden_size + 7) / 8));
    sybila_std_gqa_cdna::std_moe_bf16_g2_reduce_wave64_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(inter_bf16), static_cast<const uint16_t*>(w2_bf16),
        topk_ids, topk_weights, out_f32, hidden_size, inter_local, topk);
}

} // namespace sybila::kernels::cdna
