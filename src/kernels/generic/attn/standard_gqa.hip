// ============================================================================
// sybila_core: 100% Portable Pure-HIP Generic Standard Transformer GQA, GeGLU,
// Scale/Bias, Logit Softcap & BF16 MoE Kernels
//
// Supports CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), RDNA3/4 (gfx11/12).
// ZERO MFMA, ZERO inline ASM, ZERO hardcoded Wave64 assumptions, STRICT RNE.
// Preserves Audit Q8 (Softmax NaN guard) and EP eid<0 zero-write contracts.
// License: GNU AGPL-3.0-only (src/kernels/**)
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"
#include "sybila/types.hpp"

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::generic {
namespace detail_std_gqa {

namespace core = sybila::kernels::core;

constexpr int   kKvBlockSize     = sybila::kKvBlockSize; // 64
constexpr float kLog2E           = 1.4426950408889634f;
constexpr float kSqrt2OverPi     = 0.7978845608028654f;
constexpr float kInvSqrt2        = 0.7071067811865475f;
constexpr float kGeluTanhCoeff   = 0.044715f;

__host__ __device__ __forceinline__ int32_t kv_fp8_scale_off(int32_t head_dim) {
    return (head_dim + 3) & ~3;
}

__host__ __device__ __forceinline__ int32_t kv_fp8_row_bytes(int32_t head_dim) {
    return kv_fp8_scale_off(head_dim) + 4;
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    const float x3 = x * x * x;
    const float inner = kSqrt2OverPi * fmaf(kGeluTanhCoeff, x3, x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

// ============================================================================
// 1. Fused QKV Bias + Optional QK-RMSNorm (Standard / Gemma +1) +
//    Standard/NeoX/Interleaved RoPE (rotary_dim <= head_dim) + Paged KV Insert
//    Grid: dim3(num_tokens, q_heads_local + 2 * kv_heads_local), Block: 256
//    Supports arbitrary even head_dim in [2 .. 512] (64/96/128/192/256/...).
// ============================================================================
template <bool HAS_BIAS, bool HAS_QKNORM, bool GEMMA_NORM, bool HAS_ROPE, bool INTERLEAVED, bool KV_FP8>
__global__ __launch_bounds__(256)
void std_qkv_norm_rope_kv_insert_kernel(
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
    const int tok = int(blockIdx.x);
    const int bid = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..255

    __shared__ float s_wave[core::kWavesPerBlock<256>];
    __shared__ float s_buf[512];

    const uint16_t* row = qkv_bf16 + int64_t(tok) * qkv_stride;

    // Branch A: Q head [0 .. q_heads_local - 1]
    if (bid < q_heads_local) {
        const int hq = bid;
        const int64_t col0 = int64_t(hq) * head_dim;
        const uint16_t* src = row + col0;

        float lsq = 0.0f;
        for (int d = tid; d < head_dim; d += 256) {
            float v = core::bf16_to_f32(src[d]);
            if constexpr (HAS_BIAS) {
                v = core::bf16_to_f32(core::f32_to_bf16_rne(v + core::bf16_to_f32(qkv_bias_bf16[col0 + d])));
            }
            s_buf[d] = v;
            if constexpr (HAS_QKNORM) lsq += v * v;
        }

        if constexpr (HAS_QKNORM) {
            const float inv_rms = rsqrtf(core::block_sum_f32<256>(lsq, s_wave) / float(head_dim) + norm_eps);
            for (int d = tid; d < head_dim; d += 256) {
                const float w = GEMMA_NORM ? (1.0f + core::bf16_to_f32(q_norm_w[d]))
                                           : core::bf16_to_f32(q_norm_w[d]);
                s_buf[d] = core::bf16_to_f32(core::f32_to_bf16_rne((s_buf[d] * inv_rms) * w));
            }
        }
        __syncthreads();

        int64_t pos = 0;
        const float* cs_row = nullptr;
        const int half = rotary_dim >> 1;
        if constexpr (HAS_ROPE) {
            pos = positions[tok];
            if (pos < 0) pos = 0;
            cs_row = cos_sin + pos * rotary_dim;
        }

        uint16_t* q_dst = q_out_bf16 + (int64_t(tok) * q_heads_local + hq) * head_dim;
        for (int d = tid; d < head_dim; d += 256) {
            float out_v = s_buf[d];
            if constexpr (HAS_ROPE) {
                if (d < rotary_dim) {
                    if constexpr (INTERLEAVED) {
                        const int pair = d >> 1;
                        const float c = cs_row[pair];
                        const float s = cs_row[half + pair];
                        const float partner = s_buf[d ^ 1];
                        out_v = ((d & 1) == 0) ? (out_v * c - partner * s) : (out_v * c + partner * s);
                    } else {
                        const int ri = (d < half) ? d : (d - half);
                        const float c = cs_row[ri];
                        const float s = cs_row[half + ri];
                        const float partner = (d < half) ? s_buf[d + half] : s_buf[d - half];
                        out_v = (d < half) ? (out_v * c - partner * s) : (out_v * c + partner * s);
                    }
                }
            }
            q_dst[d] = core::f32_to_bf16_rne(out_v);
        }
        return;
    }

    // Branch B/C: K or V head -> skip if kv_slots[tok] < 0
    const int64_t slot = kv_slots[tok];
    if (slot < 0) return;

    const int64_t blk  = slot / kKvBlockSize;
    const int64_t off  = slot % kKvBlockSize;
    const int64_t k_col_base = int64_t(q_heads_local) * head_dim;

    if (bid < q_heads_local + kv_heads_local) {
        const int hkv = bid - q_heads_local;
        const int64_t col0 = k_col_base + int64_t(hkv) * head_dim;
        const uint16_t* src = row + col0;

        float lsq = 0.0f;
        for (int d = tid; d < head_dim; d += 256) {
            float v = core::bf16_to_f32(src[d]);
            if constexpr (HAS_BIAS) {
                v = core::bf16_to_f32(core::f32_to_bf16_rne(v + core::bf16_to_f32(qkv_bias_bf16[col0 + d])));
            }
            s_buf[d] = v;
            if constexpr (HAS_QKNORM) lsq += v * v;
        }

        if constexpr (HAS_QKNORM) {
            const float inv_rms = rsqrtf(core::block_sum_f32<256>(lsq, s_wave) / float(head_dim) + norm_eps);
            for (int d = tid; d < head_dim; d += 256) {
                const float w = GEMMA_NORM ? (1.0f + core::bf16_to_f32(k_norm_w[d]))
                                           : core::bf16_to_f32(k_norm_w[d]);
                s_buf[d] = core::bf16_to_f32(core::f32_to_bf16_rne((s_buf[d] * inv_rms) * w));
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

        float local_max = 0.0f;
        float val0 = 0.0f, val1 = 0.0f;
        const int d0 = tid;
        const int d1 = tid + 256;

        auto compute_rot = [&](int d) -> float {
            float v = s_buf[d];
            if constexpr (HAS_ROPE) {
                if (d < rotary_dim) {
                    if constexpr (INTERLEAVED) {
                        const int pair = d >> 1;
                        const float c = cs_row[pair];
                        const float s = cs_row[half + pair];
                        const float partner = s_buf[d ^ 1];
                        v = ((d & 1) == 0) ? (v * c - partner * s) : (v * c + partner * s);
                    } else {
                        const int ri = (d < half) ? d : (d - half);
                        const float c = cs_row[ri];
                        const float s = cs_row[half + ri];
                        const float partner = (d < half) ? s_buf[d + half] : s_buf[d - half];
                        v = (d < half) ? (v * c - partner * s) : (v * c + partner * s);
                    }
                }
            }
            return v;
        };

        if (d0 < head_dim) {
            val0 = compute_rot(d0);
            if constexpr (KV_FP8) {
                val0 = core::bf16_to_f32(core::f32_to_bf16_rne(val0));
                local_max = fmaxf(local_max, fabsf(val0));
            }
        }
        if (d1 < head_dim) {
            val1 = compute_rot(d1);
            if constexpr (KV_FP8) {
                val1 = core::bf16_to_f32(core::f32_to_bf16_rne(val1));
                local_max = fmaxf(local_max, fabsf(val1));
            }
        }

        const int64_t ptok = ((blk * kv_heads_local + hkv) * kKvBlockSize) + off;
        if constexpr (KV_FP8) {
            const float amax      = core::block_max_f32<256>(local_max, s_wave);
            const float scale     = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 0.0f;
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            const int32_t rb      = kv_fp8_row_bytes(head_dim);
            uint8_t* dst          = static_cast<uint8_t*>(k_cache_ptr) + ptok * rb;
            if (d0 < head_dim) dst[d0] = core::f32_to_fp8_e4m3fn_rne(fminf(fmaxf(val0 * inv_scale, -448.0f), 448.0f));
            if (d1 < head_dim) dst[d1] = core::f32_to_fp8_e4m3fn_rne(fminf(fmaxf(val1 * inv_scale, -448.0f), 448.0f));
            if (tid == 0) {
                *reinterpret_cast<float*>(dst + kv_fp8_scale_off(head_dim)) = scale;
            }
        } else {
            uint16_t* dst = static_cast<uint16_t*>(k_cache_ptr) + ptok * head_dim;
            if (d0 < head_dim) dst[d0] = core::f32_to_bf16_rne(val0);
            if (d1 < head_dim) dst[d1] = core::f32_to_bf16_rne(val1);
        }
    } else {
        const int hkv = bid - q_heads_local - kv_heads_local;
        const int64_t col0 = k_col_base + int64_t(kv_heads_local + hkv) * head_dim;
        const uint16_t* src = row + col0;
        const int64_t ptok = ((blk * kv_heads_local + hkv) * kKvBlockSize) + off;

        const int d0 = tid;
        const int d1 = tid + 256;
        float val0 = 0.0f, val1 = 0.0f;
        float local_max = 0.0f;

        if (d0 < head_dim) {
            val0 = core::bf16_to_f32(src[d0]);
            if constexpr (HAS_BIAS) {
                val0 = core::bf16_to_f32(core::f32_to_bf16_rne(val0 + core::bf16_to_f32(qkv_bias_bf16[col0 + d0])));
            }
            if constexpr (KV_FP8) local_max = fmaxf(local_max, fabsf(val0));
        }
        if (d1 < head_dim) {
            val1 = core::bf16_to_f32(src[d1]);
            if constexpr (HAS_BIAS) {
                val1 = core::bf16_to_f32(core::f32_to_bf16_rne(val1 + core::bf16_to_f32(qkv_bias_bf16[col0 + d1])));
            }
            if constexpr (KV_FP8) local_max = fmaxf(local_max, fabsf(val1));
        }

        if constexpr (KV_FP8) {
            const float amax      = core::block_max_f32<256>(local_max, s_wave);
            const float scale     = (amax > 0.0f && isfinite(amax)) ? (amax * (1.0f / 448.0f)) : 0.0f;
            const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            const int32_t rb      = kv_fp8_row_bytes(head_dim);
            uint8_t* dst          = static_cast<uint8_t*>(v_cache_ptr) + ptok * rb;
            if (d0 < head_dim) dst[d0] = core::f32_to_fp8_e4m3fn_rne(fminf(fmaxf(val0 * inv_scale, -448.0f), 448.0f));
            if (d1 < head_dim) dst[d1] = core::f32_to_fp8_e4m3fn_rne(fminf(fmaxf(val1 * inv_scale, -448.0f), 448.0f));
            if (tid == 0) {
                *reinterpret_cast<float*>(dst + kv_fp8_scale_off(head_dim)) = scale;
            }
        } else {
            uint16_t* dst = static_cast<uint16_t*>(v_cache_ptr) + ptok * head_dim;
            if (d0 < head_dim) dst[d0] = core::f32_to_bf16_rne(val0);
            if (d1 < head_dim) dst[d1] = core::f32_to_bf16_rne(val1);
        }
    }
}

// ============================================================================
// 2. Portable Paged GQA Attention (Split-K FlashDecoding & Single-Pass Prefill)
//    Supports arbitrary head_dim <= 512, optional softcap, optional SWA,
//    BF16 & FP8 E4M3FN KV, Audit Q8 Softmax NaN Guard, 100% hipGraph-safe.
//    Grid: dim3(num_tokens, q_heads_local, splits), Block: 256
// ============================================================================
template <bool SINGLE_PASS, bool KV_FP8, bool HAS_SOFTCAP>
__global__ __launch_bounds__(256)
void std_paged_gqa_kernel(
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
    const int tok = int(blockIdx.x);
    const int hq  = int(blockIdx.y);
    const int sp  = SINGLE_PASS ? 0 : int(blockIdx.z);
    const int tid = int(threadIdx.x); // 0..255

    __shared__ float s_wave[core::kWavesPerBlock<256>];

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

    const int d0 = tid;
    const int d1 = tid + 256;
    const float q_mul = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2E);
    const float q0 = (d0 < head_dim) ? (core::bf16_to_f32(q_bf16[q_base + d0]) * q_mul) : 0.0f;
    const float q1 = (d1 < head_dim) ? (core::bf16_to_f32(q_bf16[q_base + d1]) * q_mul) : 0.0f;

    constexpr float kNegInf = -__builtin_inff();
    float m_max = kNegInf;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    const uint8_t*  k_u8  = static_cast<const uint8_t*>(k_cache_ptr);
    const uint8_t*  v_u8  = static_cast<const uint8_t*>(v_cache_ptr);
    const uint16_t* k_u16 = static_cast<const uint16_t*>(k_cache_ptr);
    const uint16_t* v_u16 = static_cast<const uint16_t*>(v_cache_ptr);
    const int32_t   fp8_rb = kv_fp8_row_bytes(head_dim);
    const int32_t   fp8_so = kv_fp8_scale_off(head_dim);

    for (int64_t pos_kv = j_start; pos_kv < j_end; ++pos_kv) {
        const int64_t lblk = pos_kv / kKvBlockSize;
        if (lblk >= bt_stride) continue;
        const int32_t pblk = bt_row[lblk];
        if (pblk < 0) continue;

        const int64_t ptok = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (pos_kv % kKvBlockSize);
        float k0 = 0.0f, k1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
        if constexpr (KV_FP8) {
            const uint8_t* kr = k_u8 + ptok * fp8_rb;
            const uint8_t* vr = v_u8 + ptok * fp8_rb;
            const float ksc = *reinterpret_cast<const float*>(kr + fp8_so);
            const float vsc = *reinterpret_cast<const float*>(vr + fp8_so);
            if (d0 < head_dim) {
                k0 = core::fp8_e4m3fn_to_f32(kr[d0]) * ksc;
                v0 = core::fp8_e4m3fn_to_f32(vr[d0]) * vsc;
            }
            if (d1 < head_dim) {
                k1 = core::fp8_e4m3fn_to_f32(kr[d1]) * ksc;
                v1 = core::fp8_e4m3fn_to_f32(vr[d1]) * vsc;
            }
        } else {
            const uint16_t* kr = k_u16 + ptok * head_dim;
            const uint16_t* vr = v_u16 + ptok * head_dim;
            if (d0 < head_dim) {
                k0 = core::bf16_to_f32(kr[d0]);
                v0 = core::bf16_to_f32(vr[d0]);
            }
            if (d1 < head_dim) {
                k1 = core::bf16_to_f32(kr[d1]);
                v1 = core::bf16_to_f32(vr[d1]);
            }
        }

        float qk = core::block_sum_f32<256>(fmaf(q0, k0, q1 * k1), s_wave);
        if constexpr (HAS_SOFTCAP) {
            qk = (softcap * tanhf(qk * inv_softcap)) * kLog2E;
        }
        // Audit Q8: Softmax NaN guard
        if (isfinite(qk)) {
            const float nm = fmaxf(m_max, qk);
            const float al = (m_max == kNegInf || !isfinite(nm)) ? 0.0f : exp2f(m_max - nm);
            const float p  = isfinite(nm) ? exp2f(qk - nm) : 0.0f;
            l_sum = fmaf(l_sum, al, p);
            o0    = fmaf(o0, al, p * v0);
            o1    = fmaf(o1, al, p * v1);
            m_max = nm;
        }
    }

    if constexpr (SINGLE_PASS) {
        const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
        if (d0 < head_dim) out_bf16[q_base + d0] = core::f32_to_bf16_rne(o0 * inv_l);
        if (d1 < head_dim) out_bf16[q_base + d1] = core::f32_to_bf16_rne(o1 * inv_l);
    } else {
        const int64_t sp_idx = (int64_t(tok) * q_heads_local + hq) * num_splits + sp;
        if (d0 < head_dim) split_o[sp_idx * head_dim + d0] = o0;
        if (d1 < head_dim) split_o[sp_idx * head_dim + d1] = o1;
        if (tid == 0) {
            split_m[sp_idx] = m_max;
            split_l[sp_idx] = l_sum;
        }
    }
}

__global__ __launch_bounds__(256)
void std_paged_gqa_stage2_reduce_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    uint16_t*    __restrict__ out_bf16,
    int32_t                   q_heads_local,
    int32_t                   head_dim,
    int32_t                   num_splits
) {
    const int tok = int(blockIdx.x);
    const int hq  = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int d0  = tid;
    const int d1  = tid + 256;

    const int64_t base = (int64_t(tok) * q_heads_local + hq) * num_splits;
    constexpr float kNegInf = -__builtin_inff();

    float m_max = kNegInf;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = split_m[base + s];
        const float ls = split_l[base + s];
        if (ls > 0.0f && isfinite(ms) && ms > m_max) m_max = ms;
    }

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    if (isfinite(m_max)) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = split_l[base + s];
            const float ms = split_m[base + s];
            if (ls <= 0.0f || !isfinite(ms)) continue;
            const float w = isfinite(ms - m_max) ? exp2f(ms - m_max) : 0.0f;
            l_tot = fmaf(ls, w, l_tot);
            const float* so_s = split_o + (base + s) * head_dim;
            if (d0 < head_dim) o0 = fmaf(so_s[d0], w, o0);
            if (d1 < head_dim) o1 = fmaf(so_s[d1], w, o1);
        }
    }

    const int64_t out_base = (int64_t(tok) * q_heads_local + hq) * head_dim;
    const float   inv_l    = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
    if (d0 < head_dim) out_bf16[out_base + d0] = core::f32_to_bf16_rne(o0 * inv_l);
    if (d1 < head_dim) out_bf16[out_base + d1] = core::f32_to_bf16_rne(o1 * inv_l);
}

// ============================================================================
// 3. GeGLU Activation (Gemma 2 / Gemma 3: gelu_tanh(gate) * up or exact erf)
// ============================================================================
template <bool APPROX_TANH>
__global__ __launch_bounds__(256, 4)
void std_geglu_bf16_kernel(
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
        const float g = core::bf16_to_f32(row[d]);
        const float u = core::bf16_to_f32(row[inter_dim + d]);
        const float act = APPROX_TANH ? gelu_tanh_f32(g) : gelu_erf_f32(g);
        out_bf16[idx] = core::f32_to_bf16_rne(act * u);
    }
}

// ============================================================================
// 4. In-Place Scale & Optional Bias (Gemma embed sqrt(H) scale / o_proj bias)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void std_scale_and_bias_bf16_kernel(
    uint16_t*       __restrict__ x_bf16,
    const uint16_t* __restrict__ bias_bf16,
    float                        scale,
    int32_t                      num_tokens,
    int32_t                      dim
) {
    const int64_t total  = int64_t(num_tokens) * dim;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        float v = core::bf16_to_f32(x_bf16[idx]) * scale;
        if (bias_bf16 != nullptr) {
            const int32_t d = int32_t(idx % dim);
            v += core::bf16_to_f32(bias_bf16[d]);
        }
        x_bf16[idx] = core::f32_to_bf16_rne(v);
    }
}

// ============================================================================
// 5. In-Place Final Logit Softcap (Gemma 2: softcap * tanh(logit / softcap))
// ============================================================================
__global__ __launch_bounds__(256, 4)
void std_logit_softcap_f32_kernel(
    float*  __restrict__ logits_f32,
    int64_t              num_elems,
    float                softcap,
    float                inv_softcap
) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < num_elems; idx += stride) {
        const float v = logits_f32[idx];
        if (isfinite(v)) {
            logits_f32[idx] = softcap * tanhf(v * inv_softcap);
        }
    }
}

// ============================================================================
// 6. Portable BF16 MoE Expert Kernels (Mixtral / Qwen3-MoE BF16, TP & EP!)
//    EP contract: eid < 0 skipped without weight read; g2_reduce ALWAYS writes
//    0.0f to out_f32[tok, :] when all topk experts for tok are < 0.
// ============================================================================
template <int ACT_KIND>
__global__ __launch_bounds__(256)
void std_moe_bf16_g1_act_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ w13_bf16,
    const int32_t*  __restrict__ topk_ids,
    uint16_t*       __restrict__ inter_bf16,
    int32_t                      hidden_size,
    int32_t                      inter_local,
    int32_t                      topk
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = core::kWavesPerBlock<256>;
    const int slot = int(blockIdx.x);
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;

    const int e = topk_ids[slot];
    if (e < 0) return;

    const int tok = slot / topk;
    const uint16_t* x_row = x_bf16 + int64_t(tok) * hidden_size;
    const uint16_t* exp_w = w13_bf16 + int64_t(e) * (2LL * inter_local) * hidden_size;

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int n = n0 + r;
        if (n >= inter_local) break;

        const uint16_t* wg_row = exp_w + int64_t(n) * hidden_size;
        const uint16_t* wu_row = exp_w + int64_t(inter_local + n) * hidden_size;

        float g_tot = 0.0f, u_tot = 0.0f;
        for (int k = lane; k < hidden_size; k += core::kWarpSize) {
            const float xv = core::bf16_to_f32(x_row[k]);
            g_tot = fmaf(xv, core::bf16_to_f32(wg_row[k]), g_tot);
            u_tot = fmaf(xv, core::bf16_to_f32(wu_row[k]), u_tot);
        }
        g_tot = core::warp_sum_f32(g_tot);
        u_tot = core::warp_sum_f32(u_tot);

        if (lane == 0) {
            float act = 0.0f;
            if constexpr (ACT_KIND == 0) {
                act = core::safe_silu_f32(g_tot) * u_tot;
            } else if constexpr (ACT_KIND == 1) {
                act = gelu_tanh_f32(g_tot) * u_tot;
            } else {
                act = gelu_erf_f32(g_tot) * u_tot;
            }
            inter_bf16[int64_t(slot) * inter_local + n] = core::f32_to_bf16_rne(act);
        }
    }
}

__global__ __launch_bounds__(256)
void std_moe_bf16_g2_reduce_kernel(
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
    constexpr int kWaves = core::kWavesPerBlock<256>;
    const int tok  = int(blockIdx.x);
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;

    const int32_t* tok_ids = topk_ids     + int64_t(tok) * topk;
    const float*   tok_w   = topk_weights + int64_t(tok) * topk;

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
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
            for (int k = lane; k < inter_local; k += core::kWarpSize) {
                k_dot = fmaf(core::bf16_to_f32(x_row[k]), core::bf16_to_f32(w_row[k]), k_dot);
            }
            acc = fmaf(rw, k_dot, acc);
        }
        acc = core::warp_sum_f32(acc);
        if (lane == 0) out_f32[int64_t(tok) * hidden_size + n] = acc;
    }
}

template <bool HAS_BIAS, bool HAS_QKNORM, bool GEMMA_NORM>
void dispatch_qkv_rope_fp8(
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
    #define LAUNCH_QKV(HR, IL, FP8) \
        std_qkv_norm_rope_kv_insert_kernel<HAS_BIAS, HAS_QKNORM, GEMMA_NORM, HR, IL, FP8><<<grid, dim3(256u), 0, stream>>>( \
            qkv_bf16, qkv_stride, qkv_bias_bf16, q_norm_w, k_norm_w, cos_sin, positions, kv_slots, \
            k_cache, v_cache, q_out_bf16, q_heads_local, kv_heads_local, head_dim, rotary_dim, norm_eps)
    if (has_rope) {
        if (interleaved) {
            if (kv_fp8) LAUNCH_QKV(true, true, true);
            else        LAUNCH_QKV(true, true, false);
        } else {
            if (kv_fp8) LAUNCH_QKV(true, false, true);
            else        LAUNCH_QKV(true, false, false);
        }
    } else {
        if (kv_fp8) LAUNCH_QKV(false, false, true);
        else        LAUNCH_QKV(false, false, false);
    }
    #undef LAUNCH_QKV
}

} // namespace detail_std_gqa

// ============================================================================
// Public Generic Entry Points (8 ops)
// ============================================================================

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

    #define CALL_QKV_D(HB, HQN, GN) \
        detail_std_gqa::dispatch_qkv_rope_fp8<HB, HQN, GN>( \
            qkv16, qkv_stride, bias16, qnw16, knw16, cos_sin, positions, kv_slots, \
            k_cache, v_cache, qout16, num_tokens, q_heads_local, kv_heads_local, \
            head_dim, rotary_dim, norm_eps, has_rope, inter, fp8, stream)

    if (has_bias) {
        if (has_qknorm) {
            if (is_gemma) CALL_QKV_D(true, true, true);
            else          CALL_QKV_D(true, true, false);
        } else {
            CALL_QKV_D(true, false, false);
        }
    } else {
        if (has_qknorm) {
            if (is_gemma) CALL_QKV_D(false, true, true);
            else          CALL_QKV_D(false, true, false);
        } else {
            CALL_QKV_D(false, false, false);
        }
    }
    #undef CALL_QKV_D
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
    const float inv_sc = has_softcap ? (1.0f / attn_logit_softcap) : 0.0f;

    const auto* q16   = static_cast<const uint16_t*>(q_bf16);
    auto*       out16 = static_cast<uint16_t*>(out_bf16);
    const dim3  grid(static_cast<unsigned>(num_tokens),
                     static_cast<unsigned>(q_heads_local),
                     static_cast<unsigned>(splits));

    #define LAUNCH_STD_GQA(SP, FP8, SC) \
        detail_std_gqa::std_paged_gqa_kernel<SP, FP8, SC><<<grid, dim3(256u), 0, stream>>>( \
            q16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, \
            split_m, split_l, split_o, out16, q_heads_local, kv_heads_local, head_dim, \
            splits, attn_scale, attn_logit_softcap, inv_sc, window_size)

    if (splits == 1) {
        if (kv_fp8) {
            if (has_softcap) LAUNCH_STD_GQA(true, true, true);
            else             LAUNCH_STD_GQA(true, true, false);
        } else {
            if (has_softcap) LAUNCH_STD_GQA(true, false, true);
            else             LAUNCH_STD_GQA(true, false, false);
        }
    } else {
        if (kv_fp8) {
            if (has_softcap) LAUNCH_STD_GQA(false, true, true);
            else             LAUNCH_STD_GQA(false, true, false);
        } else {
            if (has_softcap) LAUNCH_STD_GQA(false, false, true);
            else             LAUNCH_STD_GQA(false, false, false);
        }
        detail_std_gqa::std_paged_gqa_stage2_reduce_kernel
            <<<dim3(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local)),
               dim3(256u), 0, stream>>>(
                split_m, split_l, split_o, out16, q_heads_local, head_dim, splits);
    }
    #undef LAUNCH_STD_GQA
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
    sybila::kernels::generic::sybila_std_paged_gqa_decode(
        q_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
        nullptr, nullptr, nullptr, out_bf16,
        num_tokens, q_heads_local, kv_heads_local, head_dim, 1,
        attn_scale, attn_logit_softcap, window_size, kv_fp8, stream);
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
    const int64_t total  = int64_t(num_tokens) * inter_dim;
    int64_t       blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    if (approx_tanh != 0) {
        detail_std_gqa::std_geglu_bf16_kernel<true><<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
            static_cast<const uint16_t*>(gate_up_bf16), static_cast<uint16_t*>(out_bf16),
            num_tokens, inter_dim);
    } else {
        detail_std_gqa::std_geglu_bf16_kernel<false><<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
            static_cast<const uint16_t*>(gate_up_bf16), static_cast<uint16_t*>(out_bf16),
            num_tokens, inter_dim);
    }
}

void sybila_std_scale_and_bias_bf16(
    void*       x_bf16,
    const void* bias_bf16,
    float       scale,
    int32_t     num_tokens,
    int32_t     dim,
    hipStream_t stream
) {
    if (num_tokens <= 0 || dim <= 0 || x_bf16 == nullptr) return;
    if (bias_bf16 == nullptr && scale == 1.0f) return;
    const int64_t total  = int64_t(num_tokens) * dim;
    int64_t       blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    detail_std_gqa::std_scale_and_bias_bf16_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
        static_cast<uint16_t*>(x_bf16), static_cast<const uint16_t*>(bias_bf16),
        scale, num_tokens, dim);
}

void sybila_std_logit_softcap_f32(
    float*      logits_f32,
    int64_t     num_elems,
    float       softcap,
    hipStream_t stream
) {
    if (num_elems <= 0 || logits_f32 == nullptr || !(softcap > 0.0f)) return;
    int64_t blocks = (num_elems + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    detail_std_gqa::std_logit_softcap_f32_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0, stream>>>(
        logits_f32, num_elems, softcap, 1.0f / softcap);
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
        detail_std_gqa::std_moe_bf16_g1_act_kernel<1><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w13_bf16),
            topk_ids, static_cast<uint16_t*>(inter_bf16), hidden_size, inter_local, topk);
    } else if (act_kind == 2) {
        detail_std_gqa::std_moe_bf16_g1_act_kernel<2><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), static_cast<const uint16_t*>(w13_bf16),
            topk_ids, static_cast<uint16_t*>(inter_bf16), hidden_size, inter_local, topk);
    } else {
        detail_std_gqa::std_moe_bf16_g1_act_kernel<0><<<grid, 256, 0, stream>>>(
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
    detail_std_gqa::std_moe_bf16_g2_reduce_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(inter_bf16), static_cast<const uint16_t*>(w2_bf16),
        topk_ids, topk_weights, out_f32, hidden_size, inter_local, topk);
}

} // namespace sybila::kernels::generic
