// sybila_core Architecture Kernel: DeepSeek-V4.1 MLA Sparse Attention, Indexer & Compressor
// Target: AMD Instinct MI250 (gfx90a / CDNA2), Wave64, STRICT IEEE-754 RNE.
// NEVER compile with -ffast-math or -fgpu-flush-denormals-to-zero.
//
// Baked-in Audit Fixes:
//   1. num_splits == 1 LDS WAR fix: explicit __syncthreads() BEFORE overwriting s_alpha/s_m
//      after the BK32 P@V tile loop in sparse_attn_decode_bk32_8w_kernel!
//   2. Indexer max_end CTA-max fix: when CTX_PER_ROW == 1, compute TRUE max(ctx_lens[rr])
//      across ALL active rows in the CTA (never assume monotonic ctx_lens[last_r]!).
//   3. Generalized arbitrary batch/next_n/seq_len support across indexer, topk512,
//      dense_topk_pack, idx_wk, and race-free r=2 compressor prefill (>16 tokens).

#include "sybila/ops.h"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/cdna_intrinsics.cuh"

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace sybila_mla_k {

using Bf16x4 = short __attribute__((ext_vector_type(4)));
#if !defined(__gfx942__) && !defined(__gfx950__)
using Fp16x2 = _Float16 __attribute__((ext_vector_type(2)));
using Fp16x4 = _Float16 __attribute__((ext_vector_type(4)));
#endif
#if defined(__gfx950__)
using Bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
#endif
using Float2 = float __attribute__((ext_vector_type(2)));
using Float4 = float __attribute__((ext_vector_type(4)));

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

#if defined(__gfx942__)
// gfx942 FP8 FNUZ treats 0x80 (-0.0 in OCP E4M3FN) as NaN; branchless sanitize 0x80 -> 0x00.
__device__ __forceinline__ uint32_t sanitize_fp8_fnuz_u32(uint32_t w) {
    const uint32_t neg0 = (w & 0x80808080u) & ~(((w & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) & 0x80808080u);
    return w & ~neg0;
}
#endif

__device__ __forceinline__ uint32_t pack4_fp8_dpp(uint8_t q8) {
    const uint32_t b0  = uint32_t(q8);
    const uint32_t b1  = __builtin_amdgcn_mov_dpp(b0, 0x0B1, 0xF, 0xF, true);
    const uint32_t q16 = b0 | (b1 << 8);
    const uint32_t qhi = __builtin_amdgcn_mov_dpp(q16, 0x04E, 0xF, 0xF, true);
    return q16 | (qhi << 16);
}

__device__ __forceinline__ int block256_inclusive_scan_i32(int val, int s_wsum[4], int& chunk_total) {
    const int tid  = int(threadIdx.x);
    const int lane = tid & 63;
    const int wave = tid >> 6;
    int inc = val;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int x = __shfl_up(inc, d, 64);
        if (lane >= d) inc += x;
    }
    if (lane == 63) s_wsum[wave] = inc;
    __syncthreads();
    const int w0 = s_wsum[0];
    const int w1 = s_wsum[1];
    const int w2 = s_wsum[2];
    const int w3 = s_wsum[3];
    const int before = (wave == 0) ? 0
                     : ((wave == 1) ? w0
                     : ((wave == 2) ? (w0 + w1) : (w0 + w1 + w2)));
    chunk_total = (w0 + w1) + (w2 + w3);
    __syncthreads();
    return before + inc;
}

constexpr int kTopK       = 512;
constexpr int kNumBins    = 2048;
constexpr int kNumThreads = 1024;
constexpr int kBinShift   = 18;
constexpr int kBinBias    = (127 - 15) << (23 - kBinShift);

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    uint32_t ua = __builtin_bit_cast(uint32_t, a);
    uint32_t ub = __builtin_bit_cast(uint32_t, b);
    if ((ua & 0x7fffffffu) > 0x7f800000u) ua = ua | 0x00400000u;
    else ua += 0x7fffu + ((ua >> 16) & 1u);
    if ((ub & 0x7fffffffu) > 0x7f800000u) ub = ub | 0x00400000u;
    else ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3fn(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    uint32_t sign = (u >> 24) & 0x80u;
    uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return uint8_t(sign | 0x7fu);
    if (abs_u >= 0x43e00000u) return uint8_t(sign | 0x7eu);
    if (abs_u < 0x3c800000u) {
        float scaled = __builtin_bit_cast(float, abs_u) * 512.0f;
        uint32_t m = __builtin_bit_cast(uint32_t, scaled + 8388608.0f) & 0x7fffffu;
        if (m >= 8u) return uint8_t(sign | 0x08u);
        return uint8_t(sign | m);
    }
    uint32_t exp_m = abs_u - 0x3c000000u;
    uint32_t lsb = (exp_m >> 20) & 1u;
    uint32_t rounded = exp_m + 0x7ffffu + lsb;
    uint32_t code = rounded >> 20;
    if (code >= 0x7eu) code = 0x7eu;
    return uint8_t(sign | code);
}

__device__ __forceinline__ float hw_exp2(float x) {
    float r;
    asm volatile("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

__device__ __forceinline__ float fast_rcp(float x) {
    float r = __builtin_amdgcn_rcpf(x);
    return r * (2.0f - x * r);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    return sybila::kernels::cdna_core::wave64_sum_dpp(v);
}

__device__ __forceinline__ float warp_max_f32(float v) {
    return sybila::kernels::cdna_core::wave64_max_dpp(v);
}

__device__ __forceinline__ float grp32_max(float v) {
    v = sybila::kernels::cdna_core::row16_max_dpp(v);
    const float r0 = sybila::kernels::cdna_core::readlane_f32(v, 0);
    const float r1 = sybila::kernels::cdna_core::readlane_f32(v, 16);
    const float r2 = sybila::kernels::cdna_core::readlane_f32(v, 32);
    const float r3 = sybila::kernels::cdna_core::readlane_f32(v, 48);
    return ((threadIdx.x & 32) == 0) ? fmaxf(r0, r1) : fmaxf(r2, r3);
}

__device__ __forceinline__ float grp32_sum(float v) {
    v = sybila::kernels::cdna_core::row16_sum_dpp(v);
    const float r0 = sybila::kernels::cdna_core::readlane_f32(v, 0);
    const float r1 = sybila::kernels::cdna_core::readlane_f32(v, 16);
    const float r2 = sybila::kernels::cdna_core::readlane_f32(v, 32);
    const float r3 = sybila::kernels::cdna_core::readlane_f32(v, 48);
    return ((threadIdx.x & 32) == 0) ? (r0 + r1) : (r2 + r3);
}

__device__ __forceinline__ float xor1_dpp_f32(float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(uint32_t, x), 0xB1, 0xF, 0xF, true));
}

__device__ __forceinline__ uint4 nt_load_u4(const uint4* p) {
    using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

#if !defined(__gfx942__) && !defined(__gfx950__)
// Exact 1-cycle v_pk_mul_f16(..., 256.0h) OCP E4M3FN -> NORMAL FP16 unpack (FTZ=0!).
// Preserves all 254 finite E4M3FN values including all 14 subnormals (+-1/512..+-7/512)
// as exact normal FP16 (>= 2^-9 >> 2^-14) for v_mfma_f32_16x16x16f16.
// Both Q and K use identical (b0, b2, b1, b3) lane order -> exact MFMA K-dot product!
__device__ __forceinline__ Fp16x4 unpack4_fp8_to_fp16x4(uint32_t W) {
    constexpr Fp16x2 kScale256 = {static_cast<_Float16>(256.0f), static_cast<_Float16>(256.0f)};
    const Fp16x2 r02 = __builtin_bit_cast(Fp16x2, ((W & 0x007F007Fu) << 7) | ((W & 0x00800080u) << 8));
    const Fp16x2 r13 = __builtin_bit_cast(Fp16x2, ((W & 0x7F007F00u) >> 1) | (W & 0x80008000u));
    const Fp16x2 p02 = r02 * kScale256;
    const Fp16x2 p13 = r13 * kScale256;
    const uint2 packed = make_uint2(
        __builtin_bit_cast(uint32_t, p02),
        __builtin_bit_cast(uint32_t, p13));
    return __builtin_bit_cast(Fp16x4, packed);
}
#endif

__device__ __forceinline__ uint2 decode4_fp8_scaled_pkmul(uint32_t w, float sc_2p120) {
    uint32_t b0 = w & 0xFFu;
    uint32_t b1 = (w >> 8) & 0xFFu;
    uint32_t b2 = (w >> 16) & 0xFFu;
    uint32_t b3 = w >> 24;
    uint32_t f0 = ((b0 & 0x7Fu) == 0x7Fu) ? 0u : (((b0 & 0x80u) << 24) | ((b0 & 0x7Fu) << 20));
    uint32_t f1 = ((b1 & 0x7Fu) == 0x7Fu) ? 0u : (((b1 & 0x80u) << 24) | ((b1 & 0x7Fu) << 20));
    uint32_t f2 = ((b2 & 0x7Fu) == 0x7Fu) ? 0u : (((b2 & 0x80u) << 24) | ((b2 & 0x7Fu) << 20));
    uint32_t f3 = ((b3 & 0x7Fu) == 0x7Fu) ? 0u : (((b3 & 0x80u) << 24) | ((b3 & 0x7Fu) << 20));
    Float2 v01 = { __builtin_bit_cast(float, f0), __builtin_bit_cast(float, f1) };
    Float2 v23 = { __builtin_bit_cast(float, f2), __builtin_bit_cast(float, f3) };
    Float2 s2  = { sc_2p120, sc_2p120 };
    v01 *= s2;
    v23 *= s2;
    uint2 u01 = __builtin_bit_cast(uint2, v01);
    uint2 u23 = __builtin_bit_cast(uint2, v23);
    return { __builtin_amdgcn_perm(u01.y, u01.x, 0x07060302u),
             __builtin_amdgcn_perm(u23.y, u23.x, 0x07060302u) };
}

__device__ __forceinline__ void store_kv_fp8_ds_mla_wave(
    float xv, uint8_t* cache_2d, int64_t slot_idx, int64_t pos,
    const float* __restrict__ cos_sin,
    int32_t block_size, int64_t block_stride, int64_t cs_stride,
    int sub, int lane
) {
    int64_t blk_idx;
    int pos_in_blk;
    if (block_size == 32) {
        blk_idx = slot_idx >> 5;
        pos_in_blk = int(slot_idx & 31);
    } else if (block_size == 64) {
        blk_idx = slot_idx >> 6;
        pos_in_blk = int(slot_idx & 63);
    } else {
        blk_idx = slot_idx / block_size;
        pos_in_blk = int(slot_idx - blk_idx * block_size);
    }
    uint8_t* blk_ptr  = cache_2d + blk_idx * block_stride;
    uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
    uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;

    if (sub < 7) {
        float am = warp_max_f32(fabsf(xv));
        am = fmaxf(am, 1.0e-4f);
        float raw_sc = am * (1.0f / 448.0f);
        uint32_t ru = __builtin_bit_cast(uint32_t, raw_sc);
        int exp_i = int((ru >> 23) & 0xFFu) - 127 + ((ru & 0x7fffffu) != 0 ? 1 : 0);
        int enc_i = exp_i + 127;
        if (enc_i < 0) enc_i = 0;
        if (enc_i > 253) enc_i = 253;
        float inv_sc = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
        float scaled = xv * inv_sc;
        if (scaled > 448.0f) scaled = 448.0f;
        if (scaled < -448.0f) scaled = -448.0f;
        const uint32_t packed4 = pack4_fp8_dpp(f32_to_fp8_e4m3fn(scaled));
        if ((lane & 3) == 0) {
            *reinterpret_cast<uint32_t*>(tok_data + sub * 64 + lane) = packed4;
        }
        if (lane == 0) tok_sc[sub] = uint8_t(enc_i);
    } else {
        if (pos < 0) pos = 0;
        int pair = lane >> 1;
        float c = cos_sin[pos * cs_stride + pair];
        float s = cos_sin[pos * cs_stride + 32 + pair];
        float partner = xor1_dpp_f32(xv);
        float yv = (lane & 1) ? (xv * c + partner * s) : (xv * c - partner * s);
        float yv_hi = xor1_dpp_f32(yv);
        if ((lane & 1) == 0) {
            reinterpret_cast<uint32_t*>(tok_data + 448)[lane >> 1] = f32x2_to_bf16x2_rne(yv, yv_hi);
        }
        if (lane == 0) tok_sc[7] = 0;
    }
}

// ============================================================================
// 1. Compressor r=2 Pool + Save Even Tail + Compressed KV Cache Insert
//    - Fused 1-launch for num_tokens <= 16 (decode: provably disjoint ring slots)
//    - 2-launch race-free for num_tokens > 16 (prefill: arbitrary length)
// ============================================================================
template<bool DO_SAVE_EVEN>
__global__ __launch_bounds__(512)
void compressor_r2_pool_kv_insert_kernel(
    const float*    __restrict__ kv_score_f32,
    const uint16_t* __restrict__ norm_w_bf16,
    const int32_t*  __restrict__ req_idx,
    const int64_t*  __restrict__ positions,
    float*          __restrict__ tail_kv_state,
    float*          __restrict__ tail_score_state,
    uint16_t*       __restrict__ out_latent_bf16,
    int64_t*        __restrict__ out_comp_pos,
    int64_t*        __restrict__ out_comp_slots,
    const int32_t*  __restrict__ block_table,
    uint8_t*        __restrict__ comp_kv_cache,
    const float*    __restrict__ cos_sin_comp,
    int64_t bt_stride,
    int64_t comp_kv_stride0,
    int64_t cs_stride,
    int32_t block_size,
    int32_t num_tokens,
    int32_t save_all_even,
    float   eps
) {
    const int t    = int(blockIdx.x);
    const int d    = int(threadIdx.x); // 0..511
    const int wave = d >> 6;
    const int lane = d & 63;

    const int32_t r   = req_idx[t];
    const int64_t pos = positions[t];

    if (r < 0 || pos < 0) {
        if (d == 0) {
            out_comp_pos[t]   = 0LL;
            out_comp_slots[t] = -1LL;
        }
        return;
    }

    if ((pos & 1LL) == 0LL) {
        if (d == 0) {
            out_comp_pos[t]   = 0LL;
            out_comp_slots[t] = -1LL;
        }
        if constexpr (DO_SAVE_EVEN) {
            bool do_save = (save_all_even != 0);
            if (!do_save) {
                const bool has_next_in_batch =
                    (t + 1 < num_tokens) && (req_idx[t + 1] == r) && (positions[t + 1] == pos + 1LL);
                do_save = !has_next_in_batch;
            }
            if (do_save) {
                const int64_t ring_slot = (pos >> 1) & 15LL;
                const int64_t tail_off  = (int64_t(r) * 16 + ring_slot) * 512 + d;
                const float* cur_row    = kv_score_f32 + int64_t(t) * 1024;
                tail_kv_state[tail_off]    = cur_row[d];
                tail_score_state[tail_off] = cur_row[512 + d];
            }
        }
        return;
    }

    const bool has_prev_in_batch =
        (t > 0) && (req_idx[t - 1] == r) && (positions[t - 1] == pos - 1LL);
    float kv0, sc0;
    if (has_prev_in_batch) {
        const float* prev_row = kv_score_f32 + int64_t(t - 1) * 1024;
        kv0 = prev_row[d];
        sc0 = prev_row[512 + d];
    } else {
        const int64_t ring_slot = (pos >> 1) & 15LL;
        const int64_t tail_off  = (int64_t(r) * 16 + ring_slot) * 512 + d;
        kv0 = tail_kv_state[tail_off];
        sc0 = tail_score_state[tail_off];
    }

    const float* cur_row = kv_score_f32 + int64_t(t) * 1024;
    const float kv1 = cur_row[d];
    const float sc1 = cur_row[512 + d];

    constexpr float kLog2E = 1.4426950408889634f;
    const float sm     = fmaxf(sc0, sc1);
    const float e0     = isfinite(sm) ? hw_exp2((sc0 - sm) * kLog2E) : 0.5f;
    const float e1     = isfinite(sm) ? hw_exp2((sc1 - sm) * kLog2E) : 0.5f;
    const float denom  = e0 + e1;
    const float pooled = (denom > 0.0f && isfinite(denom))
        ? ((kv0 * e0 + kv1 * e1) / denom)
        : (0.5f * (kv0 + kv1));
    const float p_bf   = bf16_to_f32(f32_to_bf16_rne(pooled));

    const float wsum = warp_sum_f32(p_bf * p_bf);
    __shared__ float   s_sum[8];
    __shared__ int64_t s_slot;
    if (lane == 0) s_sum[wave] = wsum;
    if (d == 0) {
        out_comp_pos[t] = pos - 1LL;
        const int64_t comp_idx = pos >> 1;
        int64_t blk_num;
        int32_t blk_rem;
        if (block_size == 32) {
            blk_num = comp_idx >> 5;
            blk_rem = int32_t(comp_idx & 31);
        } else if (block_size == 64) {
            blk_num = comp_idx >> 6;
            blk_rem = int32_t(comp_idx & 63);
        } else {
            blk_num = comp_idx / block_size;
            blk_rem = int32_t(comp_idx - blk_num * block_size);
        }
        int64_t slot = -1LL;
        if (blk_num >= 0 && blk_num < bt_stride && block_table != nullptr) {
            const int32_t phys_blk = block_table[int64_t(r) * bt_stride + blk_num];
            if (phys_blk >= 0) {
                slot = int64_t(phys_blk) * block_size + blk_rem;
            }
        }
        out_comp_slots[t] = slot;
        s_slot            = slot;
    }
    __syncthreads();

    const float tot_sq = (s_sum[0] + s_sum[1]) + (s_sum[2] + s_sum[3])
                       + (s_sum[4] + s_sum[5]) + (s_sum[6] + s_sum[7]);
    const float rstd      = rsqrtf(tot_sq * (1.0f / 512.0f) + eps);
    const uint16_t lat_u16 = f32_to_bf16_rne((p_bf * rstd) * bf16_to_f32(norm_w_bf16[d]));
    out_latent_bf16[int64_t(t) * 512 + d] = lat_u16;

    const int64_t slot = s_slot;
    if (slot >= 0 && comp_kv_cache != nullptr) {
        store_kv_fp8_ds_mla_wave(
            bf16_to_f32(lat_u16), comp_kv_cache, slot, pos - 1LL,
            cos_sin_comp, block_size, comp_kv_stride0, cs_stride, wave, lane);
    }
}

__global__ __launch_bounds__(512)
void compressor_r2_save_tail_kernel(
    const float*   __restrict__ kv_score_f32,
    const int32_t* __restrict__ req_idx,
    const int64_t* __restrict__ positions,
    float*         __restrict__ tail_kv_state,
    float*         __restrict__ tail_score_state,
    int32_t num_tokens,
    int32_t save_all_even
) {
    const int t = int(blockIdx.x);
    const int d = int(threadIdx.x);
    const int32_t r   = req_idx[t];
    const int64_t pos = positions[t];
    if (r < 0 || pos < 0 || ((pos & 1LL) != 0LL)) return;

    if (!save_all_even) {
        const bool has_next_in_batch =
            (t + 1 < num_tokens) && (req_idx[t + 1] == r) && (positions[t + 1] == pos + 1LL);
        if (has_next_in_batch) return;
    }

    const int64_t ring_slot = (pos >> 1) & 15LL;
    const int64_t tail_off  = (int64_t(r) * 16 + ring_slot) * 512 + d;
    const float* cur_row    = kv_score_f32 + int64_t(t) * 1024;
    tail_kv_state[tail_off]    = cur_row[d];
    tail_score_state[tail_off] = cur_row[512 + d];
}

// ============================================================================
// 2. L20 r=1 Compressor RMSNorm + Comp Slots + Compressed KV Cache Insert
// ============================================================================
__global__ __launch_bounds__(512)
void l20_comp_norm_slot_kv_insert_kernel(
    const uint16_t* __restrict__ in_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req,
    const int32_t*  __restrict__ t1_block_table,
    uint16_t*       __restrict__ out_latent_bf16,
    int64_t*        __restrict__ out_comp_slots,
    uint8_t*        __restrict__ comp_kv_cache,
    const float*    __restrict__ cos_sin_comp,
    int64_t bt_stride,
    int64_t comp_kv_stride0,
    int64_t cs_stride,
    int32_t block_size,
    float   eps
) {
    const int t    = int(blockIdx.x);
    const int d    = int(threadIdx.x);
    const int wave = d >> 6;
    const int lane = d & 63;

    __shared__ float   s_sq[512];
    __shared__ float   s_rstd;
    __shared__ int64_t s_slot;

    const float xd = bf16_to_f32(in_bf16[int64_t(t) * 512 + d]);
    s_sq[d] = xd * xd;

    if (d == 0) {
        const int64_t pos = positions[t];
        const int32_t r   = token_to_req[t];
        int64_t slot = -1LL;
        if (pos >= 0 && r >= 0 && t1_block_table != nullptr) {
            const int64_t blk_idx = (block_size == 64) ? (pos >> 6) : (pos / block_size);
            const int32_t rem     = (block_size == 64) ? int32_t(pos & 63)
                                                       : int32_t(pos - blk_idx * block_size);
            if (blk_idx >= 0 && blk_idx < bt_stride) {
                const int32_t phys = t1_block_table[int64_t(r) * bt_stride + blk_idx];
                if (phys >= 0) {
                    slot = (block_size == 64) ? ((int64_t(phys) << 6) | rem)
                                              : (int64_t(phys) * block_size + rem);
                }
            }
        }
        out_comp_slots[t] = slot;
        s_slot            = slot;
    }
    __syncthreads();

    if (d < 64) {
        float lsq = 0.0f;
        const int base = d * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) lsq += s_sq[base + k];
        const float tot_sq = warp_sum_f32(lsq);
        if (d == 0) s_rstd = rsqrtf(tot_sq / 512.0f + eps);
    }
    __syncthreads();

    const uint16_t lat_u16 = f32_to_bf16_rne((xd * s_rstd) * bf16_to_f32(norm_w_bf16[d]));
    out_latent_bf16[int64_t(t) * 512 + d] = lat_u16;

    const int64_t slot = s_slot;
    if (slot >= 0 && comp_kv_cache != nullptr) {
        store_kv_fp8_ds_mla_wave(
            bf16_to_f32(lat_u16), comp_kv_cache, slot, positions[t],
            cos_sin_comp, block_size, comp_kv_stride0, cs_stride, wave, lane);
    }
}

// ============================================================================
// 3. Indexer Q RoPE + FP8 Quant + Weight Fold + Fused comp_row_lens
// ============================================================================
__global__ __launch_bounds__(64)
void indexer_q_rope_quant_kernel(
    const uint16_t* __restrict__ q_bf16,
    const float*    __restrict__ weights_in,
    const int64_t*  __restrict__ positions,
    const float*    __restrict__ cos_sin,
    uint8_t*        __restrict__ q_fp8_out,
    float*          __restrict__ weights_out,
    int32_t*        __restrict__ comp_row_lens,
    int32_t ratio,
    int64_t cs_stride
) {
    const int t    = int(blockIdx.x);
    const int h    = int(blockIdx.y);
    const int lane = int(threadIdx.x);

    const int64_t base    = (int64_t(t) * 32 + h) * 128;
    const uint16_t* q_row = q_bf16 + base;
    uint8_t* out_row      = q_fp8_out + base;

    const float x_nope = bf16_to_f32(q_row[lane]);

    int64_t pos_raw = positions[t];
    if (h == 0 && lane == 0 && comp_row_lens != nullptr && ratio > 0) {
        int32_t cl = 0;
        if (pos_raw >= 0) {
            cl = (ratio == 2) ? int32_t((pos_raw + 1LL) >> 1)
                              : ((ratio == 1) ? int32_t(pos_raw + 1LL)
                                              : int32_t((pos_raw + 1LL) / int64_t(ratio)));
        }
        comp_row_lens[t] = cl;
    }

    const int64_t pos = (pos_raw < 0) ? 0LL : pos_raw;
    const int pair    = lane >> 1;
    const float c     = cos_sin[pos * cs_stride + pair];
    const float s     = cos_sin[pos * cs_stride + 32 + pair];
    const float x_r   = bf16_to_f32(q_row[64 + lane]);
    const float part  = xor1_dpp_f32(x_r);
    const float r_f32 = (lane & 1) ? (x_r * c + part * s) : (x_r * c - part * s);
    const float r_bf  = bf16_to_f32(f32_to_bf16_rne(r_f32));

    float am = warp_max_f32(fmaxf(fabsf(x_nope), fabsf(r_bf)));
    const float scale_raw = fmaxf(am, 1.0e-10f) * (1.0f / 448.0f);
    const uint32_t ru     = __builtin_bit_cast(uint32_t, scale_raw);
    const int exp_i       = int((ru >> 23) & 0xFFu) - 127 + ((ru & 0x7fffffu) != 0 ? 1 : 0);
    int enc_i             = exp_i + 127;
    if (enc_i < 1) enc_i = 1;
    if (enc_i > 253) enc_i = 253;

    const float q_scale     = __builtin_bit_cast(float, uint32_t(enc_i) << 23);
    const float inv_q_scale = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);

    const uint32_t p_nope = pack4_fp8_dpp(
        f32_to_fp8_e4m3fn(fminf(fmaxf(x_nope * inv_q_scale, -448.0f), 448.0f)));
    const uint32_t p_rope = pack4_fp8_dpp(
        f32_to_fp8_e4m3fn(fminf(fmaxf(r_bf   * inv_q_scale, -448.0f), 448.0f)));
    if ((lane & 3) == 0) {
        *reinterpret_cast<uint32_t*>(out_row + lane)      = p_nope;
        *reinterpret_cast<uint32_t*>(out_row + 64 + lane) = p_rope;
    }

    if (lane == 0) {
        weights_out[int64_t(t) * 32 + h] = weights_in[int64_t(t) * 32 + h] * q_scale * (1.0f / 64.0f);
    }
}

// ============================================================================
// 4. Tiled Fused idx_wk [128, 512] BF16 MFMA + Indexer K Norm/RoPE/FP8 SHUFFLE Store
//    Grid: dim3((num_tokens + 15) / 16), Block: dim3(512)
//    - Single-CTA fast path for T <= 16 (decode), multi-CTA tiled for T > 16 (prefill!)
// ============================================================================
__global__ __launch_bounds__(512, 1)
void idx_wk_norm_rope_store_tiled_kernel(
    const uint16_t* __restrict__ comp_latent,
    const uint16_t* __restrict__ idx_wk_w,
    const uint16_t* __restrict__ k_norm_w,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ slot_map,
    const float*    __restrict__ cos_sin,
    uint8_t*        __restrict__ kv_val_cache,
    float*          __restrict__ kv_scale_cache,
    int32_t total_tokens,
    int32_t block_size,
    int64_t val_blk_stride,
    int64_t sc_blk_stride,
    int64_t cs_stride,
    float   eps
) {
    constexpr int K8    = 64;
    constexpr int X_STR = 516; // 1032 B/row = 258 banks = 2 mod 32 -> 0 bank conflicts on a_reg ds_read_b64!
    constexpr int W_STR = 132;

    const int t_base = int(blockIdx.x) * 16;
    const int T      = ((total_tokens - t_base) < 16) ? (total_tokens - t_base) : 16;
    if (T <= 0) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int ng   = wave >> 2;
    const int wk   = wave & 3;
    const int r4   = lane >> 4;
    const int k16  = lane & 15;
    const int lcol = lane & 15;
    const int lgrp = lane >> 4;

    struct alignas(16) IdxWkSmem {
        uint16_t s_x[16][X_STR];
        union {
            uint16_t s_w[8][16][W_STR];
            float    s_red[4][16][132]; // 33,792 B == sizeof(s_w), 0 extra LDS, 0 write bank conflicts!
        } u;
        int64_t s_slots[16];
    };
    __shared__ IdxWkSmem smem;

    if (tid < 16) {
        smem.s_slots[tid] = (tid < T) ? slot_map[t_base + tid] : -1LL;
    }
    __syncthreads();

    bool any_valid = false;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        if (smem.s_slots[t] >= 0) any_valid = true;
    }
    if (!any_valid) return;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(comp_latent + int64_t(t_base) * 512);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = pass * 512 + tid;
        const int r   = idx >> 6;
        const int c8  = idx & 63;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < T && smem.s_slots[r] >= 0) {
            v = x_u4[int64_t(r) * K8 + c8];
        }
        uint2* dst = reinterpret_cast<uint2*>(&smem.s_x[r][c8 * 8]);
        dst[0] = {v.x, v.y};
        dst[1] = {v.z, v.w};
    }

    const uint4* w_u4   = reinterpret_cast<const uint4*>(idx_wk_w);
    const int k_base    = wk * 128;
    const int k8_base   = wk * 16;
    const int n_base    = ng * 64;

    uint4 w_pref[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int row = n_base + s * 4 + r4;
        w_pref[s] = nt_load_u4(w_u4 + int64_t(row) * K8 + k8_base + k16);
    }
    __syncthreads();

    Bf16x4 a_reg[8];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const uint2 au = *reinterpret_cast<const uint2*>(&smem.s_x[lcol][k_base + ks * 16 + lgrp * 4]);
        a_reg[ks] = __builtin_bit_cast(Bf16x4, au);
    }

    Float4 acc[4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        uint4 w_cur[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) w_cur[s] = w_pref[s];

        if (nt + 1 < 4) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int row = n_base + (nt + 1) * 16 + s * 4 + r4;
                w_pref[s] = nt_load_u4(w_u4 + int64_t(row) * K8 + k8_base + k16);
            }
        }

        const int hi16 = k16 >> 3;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint2* dst_w = reinterpret_cast<uint2*>(&smem.u.s_w[wave][s * 4 + r4][k16 * 8]);
            const uint2 u_lo = {w_cur[s].x, w_cur[s].y};
            const uint2 u_hi = {w_cur[s].z, w_cur[s].w};
            dst_w[hi16]     = hi16 ? u_hi : u_lo;
            dst_w[1 ^ hi16] = hi16 ? u_lo : u_hi;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        #pragma unroll
        for (int ks = 0; ks < 8; ks += 2) {
            const uint2 bu0 = *reinterpret_cast<const uint2*>(&smem.u.s_w[wave][lcol][ks * 16 + lgrp * 4]);
            const uint2 bu1 = *reinterpret_cast<const uint2*>(&smem.u.s_w[wave][lcol][(ks + 1) * 16 + lgrp * 4]);
            acc[nt] = mfma_bf16_k32_pair(
                a_reg[ks], a_reg[ks + 1],
                __builtin_bit_cast(Bf16x4, bu0), __builtin_bit_cast(Bf16x4, bu1), acc[nt]);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = n_base + nt * 16 + lcol;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = lgrp * 4 + i;
            smem.u.s_red[wk][r][col] = acc[nt][i];
        }
    }
    __syncthreads();

    const float kw0 = bf16_to_f32(k_norm_w[lane]);
    const float kw1 = bf16_to_f32(k_norm_w[64 + lane]);

    for (int t = wave; t < T; t += 8) {
        const int64_t slot_idx = smem.s_slots[t];
        if (slot_idx < 0) continue;

        const float f0 = ((smem.u.s_red[0][t][lane] + smem.u.s_red[1][t][lane])
                        + smem.u.s_red[2][t][lane]) + smem.u.s_red[3][t][lane];
        const float f1 = ((smem.u.s_red[0][t][64 + lane] + smem.u.s_red[1][t][64 + lane])
                        + smem.u.s_red[2][t][64 + lane]) + smem.u.s_red[3][t][64 + lane];

        const float x0      = bf16_to_f32(f32_to_bf16_rne(f0));
        const float x1      = bf16_to_f32(f32_to_bf16_rne(f1));
        const float sq      = warp_sum_f32(x0 * x0 + x1 * x1);
        const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

        const float k0 = bf16_to_f32(f32_to_bf16_rne(x0 * inv_rms * kw0));
        const float k1 = bf16_to_f32(f32_to_bf16_rne(x1 * inv_rms * kw1));

        int64_t pos = positions[t_base + t];
        if (pos < 0) pos = 0;
        const int pair    = lane >> 1;
        const float c     = cos_sin[pos * cs_stride + pair];
        const float s     = cos_sin[pos * cs_stride + 32 + pair];
        const float part  = xor1_dpp_f32(k1);
        const float k1_r  = bf16_to_f32(f32_to_bf16_rne(
            (lane & 1) ? (k1 * c + part * s) : (k1 * c - part * s)));

        float am = fmaxf(warp_max_f32(fmaxf(fabsf(k0), fabsf(k1_r))), 1.0e-4f);
        const float scale_raw = am * (1.0f / 448.0f);
        const uint32_t ru     = __builtin_bit_cast(uint32_t, scale_raw);
        const int exp_i       = int((ru >> 23) & 0xFFu) - 127 + ((ru & 0x7fffffu) != 0 ? 1 : 0);
        int enc_i             = exp_i + 127;
        if (enc_i < 1) enc_i = 1;
        if (enc_i > 253) enc_i = 253;

        const float k_scale     = __builtin_bit_cast(float, uint32_t(enc_i) << 23);
        const float inv_k_scale = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);

        const uint8_t q0 = f32_to_fp8_e4m3fn(fminf(fmaxf(k0   * inv_k_scale, -448.0f), 448.0f));
        const uint8_t q1 = f32_to_fp8_e4m3fn(fminf(fmaxf(k1_r * inv_k_scale, -448.0f), 448.0f));

        int64_t blk_idx;
        int pos_in_blk;
        if (block_size == 32) {
            blk_idx    = slot_idx >> 5;
            pos_in_blk = int(slot_idx & 31);
        } else if (block_size == 64) {
            blk_idx    = slot_idx >> 6;
            pos_in_blk = int(slot_idx & 63);
        } else {
            blk_idx    = slot_idx / block_size;
            pos_in_blk = int(slot_idx - blk_idx * block_size);
        }
        const int tile_blk = pos_in_blk >> 4;
        const int tile_off = pos_in_blk & 15;
        uint8_t* sub_base  = kv_val_cache + blk_idx * val_blk_stride
                           + int64_t(tile_blk) * 2048 + int64_t(tile_off) * 16;

        const int ht0 = lane >> 4;
        const int hd  = lane & 15;
        const int ht1 = 4 + (lane >> 4);
        const uint32_t pq0 = pack4_fp8_dpp(q0);
        const uint32_t pq1 = pack4_fp8_dpp(q1);
        if ((hd & 3) == 0) {
            *reinterpret_cast<uint32_t*>(sub_base + ht0 * 256 + hd) = pq0;
            *reinterpret_cast<uint32_t*>(sub_base + ht1 * 256 + hd) = pq1;
        }

        if (lane == 0) {
            kv_scale_cache[blk_idx * sc_blk_stride + pos_in_blk] = k_scale;
        }
    }
}

// ============================================================================
// 5. High-Throughput MQA Decode Indexer Logits (WITH `max_end` CTA-max AUDIT FIX!)
//    - 5a. `decode_logits_t1_4w_kernel`: eff_nn == 1 -> 4 waves, 0 LDS, 0 barriers,
//          ALL 4 waves compute independent 16-key sub-blocks in parallel, software-
//          pipelined HBM loads + scalar block-table lookup + FP16 MFMA on gfx90a!
//    - 5b. `decode_logits_low_n_kernel`: eff_nn in {2,3,4} -> 2*eff_nn waves across
//          2 parallel sub-blocks (100% wave util!) with double-buffered LDS (1 sync)!
//    - 5c. `decode_logits_shared_k_kernel`: eff_nn >= 5 -> N_WAVES in {6,8,12,16}
//          with double-buffered LDS (1 sync/tile), 16x shared-K reuse at T=64 prefill,
//          and FP16 MFMA (gfx90a) / native FP8 MFMA (gfx942/gfx950), 0 spills!
// ============================================================================
template<int BS_32>
__global__ __launch_bounds__(256, 2)
void decode_logits_t1_4w_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_val,
    const float*   __restrict__ kv_sc,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    float*         __restrict__ out_logits,
    int32_t*       __restrict__ oob_flag,
    int64_t stride_q_b, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int rows, int max_blocks, int max_model_len, int num_blocks
) {
    const int b0      = int(blockIdx.x);
    if (b0 >= rows) return;
    const int tile0   = int(blockIdx.y);
    const int grid_kv = int(gridDim.y);
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 6; // 0..3
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;

    const int max_cap = max_blocks * (BS_32 ? 32 : 64);
    int my_sl = ctx_lens[b0];
    if (my_sl < 0) my_sl = 0;
    if (my_sl > max_model_len) my_sl = max_model_len;
    if (my_sl > max_cap) my_sl = max_cap;

    const int total_subs = (my_sl + 15) >> 4;
    const int first_sub  = tile0 * 4 + wave;
    if (first_sub >= total_subs) return;

    const int32_t* bt_row = block_tables + int64_t(b0) * stride_bt_b;
    float* my_out         = out_logits + int64_t(b0) * stride_out_row;

    auto load_sub_raw = [&](int sub_idx, uint32_t kw[8], float& sc_out) {
        const int blk_idx    = BS_32 ? (sub_idx >> 1) : (sub_idx >> 2);
        const int in_blk_sub = BS_32 ? (sub_idx & 1) : (sub_idx & 3);
        const int pos        = sub_idx * 16 + lcol;
        const int in_blk_pos = in_blk_sub * 16 + lcol;
        sc_out = 0.0f;
        if (blk_idx < max_blocks) {
            int pg = bt_row[blk_idx];
            if (pg < 0 || pg >= num_blocks) {
                if (oob_flag != nullptr && lane == 0) atomicMax(&oob_flag[0], 1);
                pg = (pg < 0) ? 0 : (num_blocks - 1);
            }
            const uint8_t* kv_sub = kv_val + int64_t(pg) * stride_kv_blk
                                  + int64_t(in_blk_sub) * 2048
                                  + int64_t(lcol) * 16 + int64_t(lgrp) * 4;
            if (pos < my_sl) {
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    kw[dt] = __builtin_nontemporal_load(
                        reinterpret_cast<const uint32_t*>(kv_sub + dt * 256));
                }
                if (lgrp == 0) {
                    sc_out = kv_sc[int64_t(pg) * stride_sc_blk + in_blk_pos];
                }
            } else {
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) kw[dt] = 0u;
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) kw[dt] = 0u;
        }
    };

    uint32_t kw_cur[8] = {};
    float    sc_cur = 0.0f;
    load_sub_raw(first_sub, kw_cur, sc_cur);

#if defined(__gfx942__) || defined(__gfx950__)
    uint2 q0[4], q1[4];
#else
    Fp16x4 q0[8], q1[8];
#endif
    const uint8_t* qp  = q_fp8 + int64_t(b0) * stride_q_b;
    const uint8_t* qh0 = qp + int64_t(lcol) * stride_q_h;
    const uint8_t* qh1 = qp + int64_t(16 + lcol) * stride_q_h;
#if defined(__gfx942__) || defined(__gfx950__)
    #pragma unroll
    for (int dt32 = 0; dt32 < 4; ++dt32) {
        const int dd0 = (dt32 * 2) * 16 + lgrp * 4;
        const int dd1 = (dt32 * 2 + 1) * 16 + lgrp * 4;
        uint32_t a0   = *reinterpret_cast<const uint32_t*>(qh0 + dd0);
        uint32_t a1   = *reinterpret_cast<const uint32_t*>(qh0 + dd1);
        uint32_t b0_q = *reinterpret_cast<const uint32_t*>(qh1 + dd0);
        uint32_t b1_q = *reinterpret_cast<const uint32_t*>(qh1 + dd1);
#if defined(__gfx942__)
        a0   = sanitize_fp8_fnuz_u32(a0);
        a1   = sanitize_fp8_fnuz_u32(a1);
        b0_q = sanitize_fp8_fnuz_u32(b0_q);
        b1_q = sanitize_fp8_fnuz_u32(b1_q);
#endif
        q0[dt32] = make_uint2(a0, a1);
        q1[dt32] = make_uint2(b0_q, b1_q);
    }
#else
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const int dd = dt * 16 + lgrp * 4;
        q0[dt] = unpack4_fp8_to_fp16x4(*reinterpret_cast<const uint32_t*>(qh0 + dd));
        q1[dt] = unpack4_fp8_to_fp16x4(*reinterpret_cast<const uint32_t*>(qh1 + dd));
    }
#endif
    const float* wr = weights + int64_t(b0) * 32;
    const float w0_0 = wr[lgrp * 4 + 0],      w0_1 = wr[lgrp * 4 + 1];
    const float w0_2 = wr[lgrp * 4 + 2],      w0_3 = wr[lgrp * 4 + 3];
    const float w1_0 = wr[16 + lgrp * 4 + 0], w1_1 = wr[16 + lgrp * 4 + 1];
    const float w1_2 = wr[16 + lgrp * 4 + 2], w1_3 = wr[16 + lgrp * 4 + 3];

    const int sub_stride = grid_kv * 4;
    for (int cur_sub = first_sub; cur_sub < total_subs; cur_sub += sub_stride) {
        const int nxt_sub = cur_sub + sub_stride;
        uint32_t kw_nxt[8] = {};
        float    sc_nxt = 0.0f;
        if (nxt_sub < total_subs) {
            load_sub_raw(nxt_sub, kw_nxt, sc_nxt);
        }

        Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
        Float4 acc1 = {0.f, 0.f, 0.f, 0.f};
#if defined(__gfx942__) || defined(__gfx950__)
        #pragma unroll
        for (int dt32 = 0; dt32 < 4; ++dt32) {
            uint32_t k0 = kw_cur[dt32 * 2];
            uint32_t k1 = kw_cur[dt32 * 2 + 1];
#if defined(__gfx942__)
            k0 = sanitize_fp8_fnuz_u32(k0);
            k1 = sanitize_fp8_fnuz_u32(k1);
#endif
            const long kb = __builtin_bit_cast(long, make_uint2(k0, k1));
            acc0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                __builtin_bit_cast(long, q0[dt32]), kb, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                __builtin_bit_cast(long, q1[dt32]), kb, acc1, 0, 0, 0);
        }
#else
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const Fp16x4 kf = unpack4_fp8_to_fp16x4(kw_cur[dt]);
            acc0 = __builtin_amdgcn_mfma_f32_16x16x16f16(q0[dt], kf, acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x16f16(q1[dt], kf, acc1, 0, 0, 0);
        }
#endif
        float sum =
            fmaxf(acc0[0], 0.0f) * w0_0 + fmaxf(acc0[1], 0.0f) * w0_1 +
            fmaxf(acc0[2], 0.0f) * w0_2 + fmaxf(acc0[3], 0.0f) * w0_3 +
            fmaxf(acc1[0], 0.0f) * w1_0 + fmaxf(acc1[1], 0.0f) * w1_1 +
            fmaxf(acc1[2], 0.0f) * w1_2 + fmaxf(acc1[3], 0.0f) * w1_3;
        sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, sum), (16 << 10) | 0x1F));
        sum += __shfl_xor(sum, 32);

        const int out_pos = cur_sub * 16 + lcol;
        if (lgrp == 0 && out_pos < my_sl) {
#if defined(__gfx942__)
            my_out[out_pos] = sum * (sc_cur * 4.0f);
#else
            my_out[out_pos] = sum * sc_cur;
#endif
        }

        if (nxt_sub < total_subs) {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) kw_cur[dt] = kw_nxt[dt];
            sc_cur = sc_nxt;
        }
    }
}

template<int CTX_PER_ROW, int EFF_NN, int BS_32>
__global__ __launch_bounds__(EFF_NN * 2 * 64, 2)
void decode_logits_low_n_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_val,
    const float*   __restrict__ kv_sc,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    float*         __restrict__ out_logits,
    int32_t*       __restrict__ oob_flag,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int rows, int max_blocks, int max_model_len, int num_blocks
) {
    static_assert(EFF_NN >= 2 && EFF_NN <= 4, "EFF_NN in {2,3,4}");
    constexpr int MAX_DT_LOADS = (8 + EFF_NN - 1) / EFF_NN; // 4, 3, or 2

#if defined(__gfx942__) || defined(__gfx950__)
    __shared__ uint32_t s_k[2][2][8][4][16];
#else
    __shared__ uint2    s_k[2][2][8][4][16];
#endif
    __shared__ float s_ksc[2][2][16];

    const int b0      = int(blockIdx.x);
    const int tile0   = int(blockIdx.y);
    const int grid_kv = int(gridDim.y);
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;

    const int kg        = wave / EFF_NN;          // 0 or 1 (2 independent sub-blocks/CTA!)
    const int my_n      = wave - kg * EFF_NN;     // 0 .. EFF_NN - 1
    const int my_r      = b0 * EFF_NN + my_n;
    const bool in_slice = (my_r < rows);
    const int max_cap   = max_blocks * (BS_32 ? 32 : 64);

    // AUDIT FIX: TRUE CTA-wide max across ALL active rows of request b0
    int max_end = 0;
    if constexpr (CTX_PER_ROW) {
        const int r_lo  = b0 * EFF_NN;
        const int r_hi  = ((r_lo + EFF_NN) < rows) ? (r_lo + EFF_NN) : rows;
        for (int rr = r_lo; rr < r_hi; ++rr) {
            const int cl = ctx_lens[rr];
            if (cl > max_end) max_end = cl;
        }
    } else {
        max_end = ctx_lens[b0];
    }
    if (max_end < 0) max_end = 0;
    if (max_end > max_model_len) max_end = max_model_len;
    if (max_end > max_cap) max_end = max_cap;

    const int total_tiles = (max_end + 31) >> 5; // 2 sub-blocks = 32 keys/tile
    if (tile0 >= total_tiles) return;

    int my_sl = 0;
    if (in_slice) {
        my_sl = CTX_PER_ROW ? ctx_lens[my_r] : (ctx_lens[b0] - EFF_NN + my_n + 1);
        if (my_sl < 0) my_sl = 0;
        if (my_sl > max_model_len) my_sl = max_model_len;
        if (my_sl > max_cap) my_sl = max_cap;
    }
    const bool q_valid    = in_slice && (my_sl > tile0 * 32 + kg * 16);
    const int32_t* bt_row = block_tables + int64_t(b0) * stride_bt_b;

    auto load_kg_raw = [&](int tile, uint32_t kw[MAX_DT_LOADS], float& sc_out) {
        const int sub_idx    = tile * 2 + kg;
        const int pos        = sub_idx * 16 + lcol;
        const int blk_idx    = BS_32 ? (sub_idx >> 1) : (sub_idx >> 2);
        const int in_blk_sub = BS_32 ? (sub_idx & 1) : (sub_idx & 3);
        const int in_blk_pos = in_blk_sub * 16 + lcol;
        sc_out = 0.0f;
        if (pos < max_end && blk_idx < max_blocks) {
            int pg = bt_row[blk_idx];
            if (pg < 0 || pg >= num_blocks) {
                if (oob_flag != nullptr && my_n == 0 && lane == 0) atomicMax(&oob_flag[0], 1);
                pg = (pg < 0) ? 0 : (num_blocks - 1);
            }
            const uint8_t* kv_sub = kv_val + int64_t(pg) * stride_kv_blk
                                  + int64_t(in_blk_sub) * 2048
                                  + int64_t(lcol) * 16 + int64_t(lgrp) * 4;
            #pragma unroll
            for (int m = 0; m < MAX_DT_LOADS; ++m) {
                const int dt = my_n + m * EFF_NN;
                kw[m] = (dt < 8)
                    ? __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(kv_sub + dt * 256))
                    : 0u;
            }
            if (my_n == 0 && lgrp == 0) {
                sc_out = kv_sc[int64_t(pg) * stride_sc_blk + in_blk_pos];
            }
        } else {
            #pragma unroll
            for (int m = 0; m < MAX_DT_LOADS; ++m) kw[m] = 0u;
        }
    };

    auto store_kg_lds = [&](int buf, const uint32_t kw[MAX_DT_LOADS], float sc_val) {
        #pragma unroll
        for (int m = 0; m < MAX_DT_LOADS; ++m) {
            const int dt = my_n + m * EFF_NN;
            if (dt < 8) {
#if defined(__gfx942__)
                s_k[buf][kg][dt][lgrp][lcol] = sanitize_fp8_fnuz_u32(kw[m]);
#elif defined(__gfx950__)
                s_k[buf][kg][dt][lgrp][lcol] = kw[m];
#else
                s_k[buf][kg][dt][lgrp][lcol] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kw[m]));
#endif
            }
        }
        if (my_n == 0 && lgrp == 0) s_ksc[buf][kg][lcol] = sc_val;
    };

    uint32_t kw_cur[MAX_DT_LOADS] = {};
    float    sc_cur = 0.0f;
    load_kg_raw(tile0, kw_cur, sc_cur);

#if defined(__gfx942__) || defined(__gfx950__)
    uint2 q0[4], q1[4];
#else
    Fp16x4 q0[8], q1[8];
#endif
    float w0_0 = 0.f, w0_1 = 0.f, w0_2 = 0.f, w0_3 = 0.f;
    float w1_0 = 0.f, w1_1 = 0.f, w1_2 = 0.f, w1_3 = 0.f;
    if (q_valid) {
        const uint8_t* qp  = q_fp8 + int64_t(b0) * stride_q_b + int64_t(my_n) * stride_q_n;
        const uint8_t* qh0 = qp + int64_t(lcol) * stride_q_h;
        const uint8_t* qh1 = qp + int64_t(16 + lcol) * stride_q_h;
#if defined(__gfx942__) || defined(__gfx950__)
        #pragma unroll
        for (int dt32 = 0; dt32 < 4; ++dt32) {
            const int dd0 = (dt32 * 2) * 16 + lgrp * 4;
            const int dd1 = (dt32 * 2 + 1) * 16 + lgrp * 4;
            uint32_t a0   = *reinterpret_cast<const uint32_t*>(qh0 + dd0);
            uint32_t a1   = *reinterpret_cast<const uint32_t*>(qh0 + dd1);
            uint32_t b0_q = *reinterpret_cast<const uint32_t*>(qh1 + dd0);
            uint32_t b1_q = *reinterpret_cast<const uint32_t*>(qh1 + dd1);
#if defined(__gfx942__)
            a0   = sanitize_fp8_fnuz_u32(a0);
            a1   = sanitize_fp8_fnuz_u32(a1);
            b0_q = sanitize_fp8_fnuz_u32(b0_q);
            b1_q = sanitize_fp8_fnuz_u32(b1_q);
#endif
            q0[dt32] = make_uint2(a0, a1);
            q1[dt32] = make_uint2(b0_q, b1_q);
        }
#else
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int dd = dt * 16 + lgrp * 4;
            q0[dt] = unpack4_fp8_to_fp16x4(*reinterpret_cast<const uint32_t*>(qh0 + dd));
            q1[dt] = unpack4_fp8_to_fp16x4(*reinterpret_cast<const uint32_t*>(qh1 + dd));
        }
#endif
        const float* wr = weights + int64_t(my_r) * 32;
        w0_0 = wr[lgrp * 4 + 0];      w0_1 = wr[lgrp * 4 + 1];
        w0_2 = wr[lgrp * 4 + 2];      w0_3 = wr[lgrp * 4 + 3];
        w1_0 = wr[16 + lgrp * 4 + 0]; w1_1 = wr[16 + lgrp * 4 + 1];
        w1_2 = wr[16 + lgrp * 4 + 2]; w1_3 = wr[16 + lgrp * 4 + 3];
    }
    float* my_out = q_valid ? (out_logits + int64_t(my_r) * stride_out_row) : nullptr;

    store_kg_lds(0, kw_cur, sc_cur);
    __syncthreads();

    int buf = 0;
    for (int cur_tile = tile0; cur_tile < total_tiles; cur_tile += grid_kv) {
        const int nxt_tile = cur_tile + grid_kv;
        const int nbuf     = buf ^ 1;

        uint32_t kw_nxt[MAX_DT_LOADS] = {};
        float    sc_nxt = 0.0f;
        if (nxt_tile < total_tiles) {
            load_kg_raw(nxt_tile, kw_nxt, sc_nxt);
        }

        const int sub_base = (cur_tile * 2 + kg) * 16;
        if (q_valid && sub_base < my_sl) {
            Float4 acc0 = {0.f, 0.f, 0.f, 0.f};
            Float4 acc1 = {0.f, 0.f, 0.f, 0.f};
#if defined(__gfx942__) || defined(__gfx950__)
            #pragma unroll
            for (int dt32 = 0; dt32 < 4; ++dt32) {
                const uint2 kp = make_uint2(
                    s_k[buf][kg][dt32 * 2][lgrp][lcol],
                    s_k[buf][kg][dt32 * 2 + 1][lgrp][lcol]);
                const long kb = __builtin_bit_cast(long, kp);
                acc0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                    __builtin_bit_cast(long, q0[dt32]), kb, acc0, 0, 0, 0);
                acc1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                    __builtin_bit_cast(long, q1[dt32]), kb, acc1, 0, 0, 0);
            }
#else
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const Fp16x4 kf = __builtin_bit_cast(Fp16x4, s_k[buf][kg][dt][lgrp][lcol]);
                acc0 = __builtin_amdgcn_mfma_f32_16x16x16f16(q0[dt], kf, acc0, 0, 0, 0);
                acc1 = __builtin_amdgcn_mfma_f32_16x16x16f16(q1[dt], kf, acc1, 0, 0, 0);
            }
#endif
            float sum =
                fmaxf(acc0[0], 0.0f) * w0_0 + fmaxf(acc0[1], 0.0f) * w0_1 +
                fmaxf(acc0[2], 0.0f) * w0_2 + fmaxf(acc0[3], 0.0f) * w0_3 +
                fmaxf(acc1[0], 0.0f) * w1_0 + fmaxf(acc1[1], 0.0f) * w1_1 +
                fmaxf(acc1[2], 0.0f) * w1_2 + fmaxf(acc1[3], 0.0f) * w1_3;
            sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, sum), (16 << 10) | 0x1F));
            sum += __shfl_xor(sum, 32);
            const int out_pos = sub_base + lcol;
            if (lgrp == 0 && out_pos < my_sl) {
#if defined(__gfx942__)
                my_out[out_pos] = sum * (s_ksc[buf][kg][lcol] * 4.0f);
#else
                my_out[out_pos] = sum * s_ksc[buf][kg][lcol];
#endif
            }
        }

        if (nxt_tile < total_tiles) {
            store_kg_lds(nbuf, kw_nxt, sc_nxt);
            __syncthreads();
            buf = nbuf;
        }
    }
}

template<int CTX_PER_ROW, int N_WAVES, int BS_32, int SUBS_PER_CTA>
__global__ __launch_bounds__(N_WAVES * 64, (N_WAVES <= 8) ? 2 : 1)
void decode_logits_shared_k_kernel(
    const uint8_t* __restrict__ q_fp8,
    const uint8_t* __restrict__ kv_val,
    const float*   __restrict__ kv_sc,
    const float*   __restrict__ weights,
    const int32_t* __restrict__ ctx_lens,
    const int32_t* __restrict__ block_tables,
    float*         __restrict__ out_logits,
    int32_t*       __restrict__ oob_flag,
    int64_t stride_q_b, int64_t stride_q_n, int64_t stride_q_h,
    int64_t stride_kv_blk, int64_t stride_sc_blk,
    int64_t stride_bt_b, int64_t stride_out_row,
    int rows, int next_n, int req_groups, int max_blocks, int max_model_len, int num_blocks
) {
    static_assert(N_WAVES == 6 || N_WAVES == 8 || N_WAVES == 12 || N_WAVES == 16,
                  "N_WAVES in {6,8,12,16}");
    static_assert(SUBS_PER_CTA == 1 || SUBS_PER_CTA == 2, "SUBS_PER_CTA in {1,2}");
    constexpr int KEYS_PER_TILE = SUBS_PER_CTA * 16;
    constexpr bool kCoop16x2    = (N_WAVES == 16 && SUBS_PER_CTA == 2);
    constexpr int kRawCount     = kCoop16x2 ? 1 : ((N_WAVES == 6) ? (SUBS_PER_CTA * 2) : SUBS_PER_CTA);

#if defined(__gfx942__) || defined(__gfx950__)
    __shared__ uint32_t s_k[2][SUBS_PER_CTA][8][4][16];
#else
    __shared__ uint2    s_k[2][SUBS_PER_CTA][8][4][16];
#endif
    __shared__ float s_ksc[2][SUBS_PER_CTA][16];

    const int g_idx   = int(blockIdx.x);
    const int tile0   = int(blockIdx.y);
    const int grid_kv = int(gridDim.y);
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;

    const int b0        = g_idx / req_groups;
    const int n_base    = (g_idx - b0 * req_groups) * N_WAVES;
    const int my_n      = n_base + wave;
    const int my_r      = b0 * next_n + my_n;
    const bool in_slice = (my_n < next_n) && (my_r < rows);
    const int max_cap   = max_blocks * (BS_32 ? 32 : 64);

    // AUDIT FIX: compute TRUE CTA-wide max across ALL active rows owned by this CTA
    // when CTX_PER_ROW == 1 (never assumes monotonic ctx_lens[last_r]!).
    int max_end = 0;
    if constexpr (CTX_PER_ROW) {
        const int r_lo  = b0 * next_n + n_base;
        const int r_lim = ((b0 + 1) * next_n < rows) ? ((b0 + 1) * next_n) : rows;
        const int r_hi  = (r_lo + N_WAVES < r_lim) ? (r_lo + N_WAVES) : r_lim;
        for (int rr = r_lo; rr < r_hi; ++rr) {
            const int cl = ctx_lens[rr];
            if (cl > max_end) max_end = cl;
        }
    } else {
        max_end = ctx_lens[b0];
    }
    if (max_end < 0) max_end = 0;
    if (max_end > max_model_len) max_end = max_model_len;
    if (max_end > max_cap) max_end = max_cap;

    const int total_tiles = (max_end + KEYS_PER_TILE - 1) / KEYS_PER_TILE;
    if (tile0 >= total_tiles) return;

    int my_sl = 0;
    if (in_slice) {
        my_sl = CTX_PER_ROW ? ctx_lens[my_r] : (ctx_lens[b0] - next_n + my_n + 1);
        if (my_sl < 0) my_sl = 0;
        if (my_sl > max_model_len) my_sl = max_model_len;
        if (my_sl > max_cap) my_sl = max_cap;
    }
    const bool q_valid = in_slice && (my_sl > tile0 * KEYS_PER_TILE);

    const int32_t* bt_row = block_tables + int64_t(b0) * stride_bt_b;

    auto load_tile_raw = [&](int tile, uint32_t kw[kRawCount], float sc[SUBS_PER_CTA]) {
        if constexpr (kCoop16x2) {
            // ALL 16 waves cooperate: wave 0..7 -> sub 0 dt 0..7, wave 8..15 -> sub 1 dt 0..7!
            const int sub        = wave >> 3;
            const int dt         = wave & 7;
            const int sub_idx    = tile * 2 + sub;
            const int pos        = sub_idx * 16 + lcol;
            const int blk_idx    = BS_32 ? (sub_idx >> 1) : (sub_idx >> 2);
            const int in_blk_sub = BS_32 ? (sub_idx & 1) : (sub_idx & 3);
            const int in_blk_pos = in_blk_sub * 16 + lcol;
            uint32_t v   = 0u;
            float s_val  = 0.0f;
            if (pos < max_end && blk_idx < max_blocks) {
                int pg = bt_row[blk_idx];
                if (pg < 0 || pg >= num_blocks) {
                    if (oob_flag != nullptr && dt == 0 && lane == 0) atomicMax(&oob_flag[0], 1);
                    pg = (pg < 0) ? 0 : (num_blocks - 1);
                }
                const int64_t p_base = int64_t(pg) * stride_kv_blk;
                v = *reinterpret_cast<const uint32_t*>(
                    kv_val + p_base + in_blk_sub * 2048 + lcol * 16 + dt * 256 + lgrp * 4);
                if (dt == 0 && lgrp == 0) {
                    s_val = kv_sc[int64_t(pg) * stride_sc_blk + in_blk_pos];
                }
            }
            kw[0] = v;
            sc[0] = s_val;
            sc[1] = 0.0f;
        } else if constexpr (N_WAVES == 6) {
            #pragma unroll
            for (int sub = 0; sub < SUBS_PER_CTA; ++sub) {
                const int sub_idx    = tile * SUBS_PER_CTA + sub;
                const int pos        = sub_idx * 16 + lcol;
                const int blk_idx    = BS_32 ? (sub_idx >> 1) : (sub_idx >> 2);
                const int in_blk_sub = BS_32 ? (sub_idx & 1) : (sub_idx & 3);
                const int in_blk_pos = in_blk_sub * 16 + lcol;
                uint32_t v0 = 0u, v1 = 0u;
                float s_val = 0.0f;
                if (pos < max_end && blk_idx < max_blocks) {
                    int pg = bt_row[blk_idx];
                    if (pg < 0 || pg >= num_blocks) {
                        if (oob_flag != nullptr && wave == 0 && lane == 0) atomicMax(&oob_flag[0], 1);
                        pg = (pg < 0) ? 0 : (num_blocks - 1);
                    }
                    const uint8_t* kv_sub = kv_val + int64_t(pg) * stride_kv_blk
                                          + int64_t(in_blk_sub) * 2048 + int64_t(lcol) * 16 + int64_t(lgrp) * 4;
                    v0 = *reinterpret_cast<const uint32_t*>(kv_sub + wave * 256);
                    if (wave < 2) {
                        v1 = *reinterpret_cast<const uint32_t*>(kv_sub + (wave + 6) * 256);
                    }
                    if (wave == 0 && lgrp == 0) {
                        s_val = kv_sc[int64_t(pg) * stride_sc_blk + in_blk_pos];
                    }
                }
                kw[sub * 2 + 0] = v0;
                kw[sub * 2 + 1] = v1;
                sc[sub]         = s_val;
            }
        } else {
            if (wave < 8) {
                #pragma unroll
                for (int sub = 0; sub < SUBS_PER_CTA; ++sub) {
                    const int sub_idx    = tile * SUBS_PER_CTA + sub;
                    const int pos        = sub_idx * 16 + lcol;
                    const int blk_idx    = BS_32 ? (sub_idx >> 1) : (sub_idx >> 2);
                    const int in_blk_sub = BS_32 ? (sub_idx & 1) : (sub_idx & 3);
                    const int in_blk_pos = in_blk_sub * 16 + lcol;
                    uint32_t v  = 0u;
                    float s_val = 0.0f;
                    if (pos < max_end && blk_idx < max_blocks) {
                        int pg = bt_row[blk_idx];
                        if (pg < 0 || pg >= num_blocks) {
                            if (oob_flag != nullptr && wave == 0 && lane == 0) atomicMax(&oob_flag[0], 1);
                            pg = (pg < 0) ? 0 : (num_blocks - 1);
                        }
                        const int64_t p_base = int64_t(pg) * stride_kv_blk;
                        v = *reinterpret_cast<const uint32_t*>(
                            kv_val + p_base + in_blk_sub * 2048 + lcol * 16 + wave * 256 + lgrp * 4);
                        if (wave == 0 && lgrp == 0) {
                            s_val = kv_sc[int64_t(pg) * stride_sc_blk + in_blk_pos];
                        }
                    }
                    kw[sub] = v;
                    sc[sub] = s_val;
                }
            }
        }
    };

    auto store_tile_lds = [&](int buf, const uint32_t kw[kRawCount], const float sc[SUBS_PER_CTA]) {
        if constexpr (kCoop16x2) {
            const int sub = wave >> 3;
            const int dt  = wave & 7;
#if defined(__gfx942__)
            s_k[buf][sub][dt][lgrp][lcol] = sanitize_fp8_fnuz_u32(kw[0]);
#elif defined(__gfx950__)
            s_k[buf][sub][dt][lgrp][lcol] = kw[0];
#else
            s_k[buf][sub][dt][lgrp][lcol] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kw[0]));
#endif
            if (dt == 0 && lgrp == 0) s_ksc[buf][sub][lcol] = sc[0];
        } else if constexpr (N_WAVES == 6) {
            #pragma unroll
            for (int sub = 0; sub < SUBS_PER_CTA; ++sub) {
#if defined(__gfx942__)
                s_k[buf][sub][wave][lgrp][lcol] = sanitize_fp8_fnuz_u32(kw[sub * 2 + 0]);
                if (wave < 2) s_k[buf][sub][wave + 6][lgrp][lcol] = sanitize_fp8_fnuz_u32(kw[sub * 2 + 1]);
#elif defined(__gfx950__)
                s_k[buf][sub][wave][lgrp][lcol] = kw[sub * 2 + 0];
                if (wave < 2) s_k[buf][sub][wave + 6][lgrp][lcol] = kw[sub * 2 + 1];
#else
                s_k[buf][sub][wave][lgrp][lcol] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kw[sub * 2 + 0]));
                if (wave < 2) {
                    s_k[buf][sub][wave + 6][lgrp][lcol] =
                        __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kw[sub * 2 + 1]));
                }
#endif
                if (wave == 0 && lgrp == 0) s_ksc[buf][sub][lcol] = sc[sub];
            }
        } else {
            if (wave < 8) {
                #pragma unroll
                for (int sub = 0; sub < SUBS_PER_CTA; ++sub) {
#if defined(__gfx942__)
                    s_k[buf][sub][wave][lgrp][lcol] = sanitize_fp8_fnuz_u32(kw[sub]);
#elif defined(__gfx950__)
                    s_k[buf][sub][wave][lgrp][lcol] = kw[sub];
#else
                    s_k[buf][sub][wave][lgrp][lcol] = __builtin_bit_cast(uint2, unpack4_fp8_to_fp16x4(kw[sub]));
#endif
                    if (wave == 0 && lgrp == 0) s_ksc[buf][sub][lcol] = sc[sub];
                }
            }
        }
    };

    uint32_t kw_cur[kRawCount] = {};
    float    sc_cur[SUBS_PER_CTA] = {};
    load_tile_raw(tile0, kw_cur, sc_cur);

#if defined(__gfx942__) || defined(__gfx950__)
    uint2 q0[4], q1[4];
#else
    Fp16x4 q0[8], q1[8];
#endif
    float w0_0 = 0.f, w0_1 = 0.f, w0_2 = 0.f, w0_3 = 0.f;
    float w1_0 = 0.f, w1_1 = 0.f, w1_2 = 0.f, w1_3 = 0.f;
    if (q_valid) {
        const uint8_t* qp  = q_fp8 + int64_t(b0) * stride_q_b + int64_t(my_n) * stride_q_n;
        const uint8_t* qh0 = qp + int64_t(lcol) * stride_q_h;
        const uint8_t* qh1 = qp + int64_t(16 + lcol) * stride_q_h;
#if defined(__gfx942__) || defined(__gfx950__)
        #pragma unroll
        for (int dt32 = 0; dt32 < 4; ++dt32) {
            const int dd0 = (dt32 * 2) * 16 + lgrp * 4;
            const int dd1 = (dt32 * 2 + 1) * 16 + lgrp * 4;
            uint32_t a0   = *reinterpret_cast<const uint32_t*>(qh0 + dd0);
            uint32_t a1   = *reinterpret_cast<const uint32_t*>(qh0 + dd1);
            uint32_t b0_q = *reinterpret_cast<const uint32_t*>(qh1 + dd0);
            uint32_t b1_q = *reinterpret_cast<const uint32_t*>(qh1 + dd1);
#if defined(__gfx942__)
            a0   = sanitize_fp8_fnuz_u32(a0);
            a1   = sanitize_fp8_fnuz_u32(a1);
            b0_q = sanitize_fp8_fnuz_u32(b0_q);
            b1_q = sanitize_fp8_fnuz_u32(b1_q);
#endif
            q0[dt32] = make_uint2(a0, a1);
            q1[dt32] = make_uint2(b0_q, b1_q);
        }
#else
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int dd = dt * 16 + lgrp * 4;
            q0[dt] = unpack4_fp8_to_fp16x4(*reinterpret_cast<const uint32_t*>(qh0 + dd));
            q1[dt] = unpack4_fp8_to_fp16x4(*reinterpret_cast<const uint32_t*>(qh1 + dd));
        }
#endif
        const float* wr = weights + int64_t(my_r) * 32;
        w0_0 = wr[lgrp * 4 + 0];      w0_1 = wr[lgrp * 4 + 1];
        w0_2 = wr[lgrp * 4 + 2];      w0_3 = wr[lgrp * 4 + 3];
        w1_0 = wr[16 + lgrp * 4 + 0]; w1_1 = wr[16 + lgrp * 4 + 1];
        w1_2 = wr[16 + lgrp * 4 + 2]; w1_3 = wr[16 + lgrp * 4 + 3];
    }
    float* my_out = q_valid ? (out_logits + int64_t(my_r) * stride_out_row) : nullptr;

    store_tile_lds(0, kw_cur, sc_cur);
    __syncthreads();

    int buf = 0;
    for (int cur_tile = tile0; cur_tile < total_tiles; cur_tile += grid_kv) {
        const int nxt_tile = cur_tile + grid_kv;
        const int nbuf     = buf ^ 1;

        uint32_t kw_nxt[kRawCount] = {};
        float    sc_nxt[SUBS_PER_CTA] = {};
        if (nxt_tile < total_tiles) {
            load_tile_raw(nxt_tile, kw_nxt, sc_nxt);
        }

        if (q_valid) {
            const int tile_base = cur_tile * KEYS_PER_TILE;
            if constexpr (SUBS_PER_CTA == 2) {
                if (tile_base < my_sl) {
                    Float4 acc0_0 = {0.f, 0.f, 0.f, 0.f}, acc1_0 = {0.f, 0.f, 0.f, 0.f};
                    Float4 acc0_1 = {0.f, 0.f, 0.f, 0.f}, acc1_1 = {0.f, 0.f, 0.f, 0.f};
#if defined(__gfx942__) || defined(__gfx950__)
                    #pragma unroll
                    for (int dt32 = 0; dt32 < 4; ++dt32) {
                        const long kb0 = __builtin_bit_cast(long, make_uint2(
                            s_k[buf][0][dt32 * 2][lgrp][lcol],
                            s_k[buf][0][dt32 * 2 + 1][lgrp][lcol]));
                        const long kb1 = __builtin_bit_cast(long, make_uint2(
                            s_k[buf][1][dt32 * 2][lgrp][lcol],
                            s_k[buf][1][dt32 * 2 + 1][lgrp][lcol]));
                        const long qa0 = __builtin_bit_cast(long, q0[dt32]);
                        const long qa1 = __builtin_bit_cast(long, q1[dt32]);
                        acc0_0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(qa0, kb0, acc0_0, 0, 0, 0);
                        acc1_0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(qa1, kb0, acc1_0, 0, 0, 0);
                        acc0_1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(qa0, kb1, acc0_1, 0, 0, 0);
                        acc1_1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(qa1, kb1, acc1_1, 0, 0, 0);
                    }
#else
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        const Fp16x4 kf0 = __builtin_bit_cast(Fp16x4, s_k[buf][0][dt][lgrp][lcol]);
                        const Fp16x4 kf1 = __builtin_bit_cast(Fp16x4, s_k[buf][1][dt][lgrp][lcol]);
                        acc0_0 = __builtin_amdgcn_mfma_f32_16x16x16f16(q0[dt], kf0, acc0_0, 0, 0, 0);
                        acc1_0 = __builtin_amdgcn_mfma_f32_16x16x16f16(q1[dt], kf0, acc1_0, 0, 0, 0);
                        acc0_1 = __builtin_amdgcn_mfma_f32_16x16x16f16(q0[dt], kf1, acc0_1, 0, 0, 0);
                        acc1_1 = __builtin_amdgcn_mfma_f32_16x16x16f16(q1[dt], kf1, acc1_1, 0, 0, 0);
                    }
#endif
                    float sum0 =
                        fmaxf(acc0_0[0], 0.0f) * w0_0 + fmaxf(acc0_0[1], 0.0f) * w0_1 +
                        fmaxf(acc0_0[2], 0.0f) * w0_2 + fmaxf(acc0_0[3], 0.0f) * w0_3 +
                        fmaxf(acc1_0[0], 0.0f) * w1_0 + fmaxf(acc1_0[1], 0.0f) * w1_1 +
                        fmaxf(acc1_0[2], 0.0f) * w1_2 + fmaxf(acc1_0[3], 0.0f) * w1_3;
                    sum0 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, sum0), (16 << 10) | 0x1F));
                    sum0 += __shfl_xor(sum0, 32);

                    float sum1 =
                        fmaxf(acc0_1[0], 0.0f) * w0_0 + fmaxf(acc0_1[1], 0.0f) * w0_1 +
                        fmaxf(acc0_1[2], 0.0f) * w0_2 + fmaxf(acc0_1[3], 0.0f) * w0_3 +
                        fmaxf(acc1_1[0], 0.0f) * w1_0 + fmaxf(acc1_1[1], 0.0f) * w1_1 +
                        fmaxf(acc1_1[2], 0.0f) * w1_2 + fmaxf(acc1_1[3], 0.0f) * w1_3;
                    sum1 += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, sum1), (16 << 10) | 0x1F));
                    sum1 += __shfl_xor(sum1, 32);

                    if (lgrp == 0) {
                        const int out_pos0 = tile_base + lcol;
                        const int out_pos1 = tile_base + 16 + lcol;
#if defined(__gfx942__)
                        if (out_pos0 < my_sl) my_out[out_pos0] = sum0 * (s_ksc[buf][0][lcol] * 4.0f);
                        if (out_pos1 < my_sl) my_out[out_pos1] = sum1 * (s_ksc[buf][1][lcol] * 4.0f);
#else
                        if (out_pos0 < my_sl) my_out[out_pos0] = sum0 * s_ksc[buf][0][lcol];
                        if (out_pos1 < my_sl) my_out[out_pos1] = sum1 * s_ksc[buf][1][lcol];
#endif
                    }
                }
            } else {
                if (tile_base < my_sl) {
                    const int out_pos = tile_base + lcol;
                    Float4 acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
#if defined(__gfx942__) || defined(__gfx950__)
                    #pragma unroll
                    for (int dt32 = 0; dt32 < 4; ++dt32) {
                        const uint2 kp = make_uint2(
                            s_k[buf][0][dt32 * 2][lgrp][lcol],
                            s_k[buf][0][dt32 * 2 + 1][lgrp][lcol]);
                        const long kb = __builtin_bit_cast(long, kp);
                        acc0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                            __builtin_bit_cast(long, q0[dt32]), kb, acc0, 0, 0, 0);
                        acc1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                            __builtin_bit_cast(long, q1[dt32]), kb, acc1, 0, 0, 0);
                    }
#else
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) {
                        const Fp16x4 kf = __builtin_bit_cast(Fp16x4, s_k[buf][0][dt][lgrp][lcol]);
                        acc0 = __builtin_amdgcn_mfma_f32_16x16x16f16(q0[dt], kf, acc0, 0, 0, 0);
                        acc1 = __builtin_amdgcn_mfma_f32_16x16x16f16(q1[dt], kf, acc1, 0, 0, 0);
                    }
#endif
                    float sum =
                        fmaxf(acc0[0], 0.0f) * w0_0 + fmaxf(acc0[1], 0.0f) * w0_1 +
                        fmaxf(acc0[2], 0.0f) * w0_2 + fmaxf(acc0[3], 0.0f) * w0_3 +
                        fmaxf(acc1[0], 0.0f) * w1_0 + fmaxf(acc1[1], 0.0f) * w1_1 +
                        fmaxf(acc1[2], 0.0f) * w1_2 + fmaxf(acc1[3], 0.0f) * w1_3;
                    sum += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(uint32_t, sum), (16 << 10) | 0x1F));
                    sum += __shfl_xor(sum, 32);
                    if (lgrp == 0 && out_pos < my_sl) {
#if defined(__gfx942__)
                        my_out[out_pos] = sum * (s_ksc[buf][0][lcol] * 4.0f);
#else
                        my_out[out_pos] = sum * s_ksc[buf][0][lcol];
#endif
                    }
                }
            }
        }

        if (nxt_tile < total_tiles) {
            store_tile_lds(nbuf, kw_nxt, sc_nxt);
            __syncthreads();
            buf = nbuf;
        }
    }
}

// ============================================================================
// 6. TopK-512 & Candidate-Blocks-2048 Pure-HIP Primitives (Zero-Scratch, 1M+ Safe)
// ============================================================================
struct SelectSmem {
    alignas(16) int hist[kNumBins];
    int waveSum[16];
    int bin;
    int above;
    int inBin;
    int outBase;
    int rlen;
};

struct BlockScanTemp1024 {
    int waveSum[16];
};

struct BlockSortTemp1024 {
    uint32_t keys[kNumThreads];
    int      vals[kNumThreads];
};

__device__ __forceinline__ uint32_t floatKey(float x) {
    if (isnan(x)) return 0u;
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float floatFromKey(uint32_t key) {
    if (key == 0u) return -INFINITY;
    const uint32_t u = (key & 0x80000000u) ? (key & 0x7FFFFFFFu) : ~key;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t magnitudeOf(uint32_t key) {
    return key ^ (0x7FFFFFFFu + (key >> 31));
}

__device__ __forceinline__ int signedBin(uint32_t key) {
    const int e = min(max(static_cast<int>(magnitudeOf(key) >> kBinShift) - kBinBias, 0),
                      kNumBins / 2 - 1);
    return (key >> 31) ? (kNumBins / 2 - 1 - e) : (kNumBins / 2 + e);
}

__device__ __forceinline__ void signedBinKeys(int bin, uint32_t* lo, uint32_t* hi) {
    const bool positive = bin < kNumBins / 2;
    const int e = positive ? (kNumBins / 2 - 1 - bin) : (bin - kNumBins / 2);
    const uint32_t magLo = (e == 0) ? 0u : (static_cast<uint32_t>(e + kBinBias) << kBinShift);
    const uint32_t magHi = (e == kNumBins / 2 - 1) ? 0x7FFFFFFFu
                         : ((static_cast<uint32_t>(e + kBinBias + 1) << kBinShift) - 1u);
    if (positive) {
        *lo = 0x80000000u | magLo;
        *hi = 0x80000000u | magHi;
    } else {
        *lo = 0x7FFFFFFFu - magHi;
        *hi = 0x7FFFFFFFu - magLo;
    }
}

__device__ __forceinline__ void addToBin(int* hist, int bin, bool active) {
    const uint64_t lanes = __ballot(active);
    if (lanes == 0ULL) return;
    const int firstLane = __ffsll(static_cast<unsigned long long>(lanes)) - 1;
    const int firstBin  = __builtin_amdgcn_readlane(bin, firstLane);
    if (__ballot(active && bin == firstBin) == lanes) {
        if (static_cast<int>(threadIdx.x & 63) == firstLane) {
            atomicAdd(&hist[firstBin], static_cast<int>(__popcll(lanes)));
        }
    } else if (active) {
        atomicAdd(&hist[bin], 1);
    }
}

__device__ __forceinline__ void addToBinMostlyEqual(int* hist, int bin, bool active) {
    const uint64_t lanes = __ballot(active);
    if (lanes == 0ULL) return;
    const int firstLane  = __ffsll(static_cast<unsigned long long>(lanes)) - 1;
    const int firstBin   = __builtin_amdgcn_readlane(bin, firstLane);
    const bool inFirst   = active && bin == firstBin;
    const uint64_t sameL = __ballot(inFirst);
    if (static_cast<int>(threadIdx.x & 63) == firstLane) {
        atomicAdd(&hist[firstBin], static_cast<int>(__popcll(sameL)));
    }
    if (active && !inFirst) atomicAdd(&hist[bin], 1);
}

__device__ __forceinline__ void blockExclusiveSum1024(
    int val, int& prefixSum, int& totalSum, BlockScanTemp1024& temp
) {
    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    int inc = val;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int x = __shfl_up(inc, d, 64);
        if (lane >= d) inc += x;
    }
    if (lane == 63) temp.waveSum[wave] = inc;
    __syncthreads();
    int before = 0, all = 0;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        const int ws = temp.waveSum[w];
        if (w < wave) before += ws;
        all += ws;
    }
    __syncthreads();
    prefixSum = before + inc - val;
    totalSum  = all;
}

__device__ __forceinline__ void blockSortDescending1024(
    uint32_t myKey, int myVal, BlockSortTemp1024& s, uint32_t& outKey, int& outVal
) {
    const int tid = int(threadIdx.x);
    s.keys[tid] = myKey;
    s.vals[tid] = myVal;
    __syncthreads();

    for (int k = 2; k <= kNumThreads; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const uint32_t k0 = s.keys[tid], k1 = s.keys[ixj];
                const int v0 = s.vals[tid], v1 = s.vals[ixj];
                const bool wantDesc = ((tid & k) == 0);
                const bool gt = (k0 > k1) ||
                                (k0 == k1 && ((v0 >= 0 && v1 < 0) || (v0 >= 0 && v1 >= 0 && v0 < v1)));
                const bool lt = (k0 < k1) ||
                                (k0 == k1 && ((v1 >= 0 && v0 < 0) || (v0 >= 0 && v1 >= 0 && v1 < v0)));
                if ((wantDesc && lt) || (!wantDesc && gt)) {
                    s.keys[tid] = k1; s.keys[ixj] = k0;
                    s.vals[tid] = v1; s.vals[ixj] = v0;
                }
            }
            __syncthreads();
        }
    }
    outKey = s.keys[tid];
    outVal = s.vals[tid];
    __syncthreads();
}

__device__ __forceinline__ uint32_t blockExclusiveSumU32(
    uint32_t v, SelectSmem& s, uint32_t* total
) {
    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    uint32_t inclusive = v;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const uint32_t x = __shfl_up(inclusive, d, 64);
        if (lane >= d) inclusive += x;
    }
    if (lane == 63) s.waveSum[wave] = static_cast<int>(inclusive);
    __syncthreads();
    uint32_t before = 0u, all = 0u;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        const uint32_t x = static_cast<uint32_t>(s.waveSum[w]);
        before += (w < wave) ? x : 0u;
        all += x;
    }
    *total = all;
    return before + inclusive - v;
}

__device__ __noinline__ void findCutBin(SelectSmem& s, int needed, int lastBinOf) {
    const int t = int(threadIdx.x);
    const int lane = t & 63;
    const int wave = t >> 6;
    const int first = s.hist[2 * t];
    int second = s.hist[2 * t + 1];
    int sum = first + second;
    int inclusive = sum;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int v = __shfl_up(inclusive, d, 64);
        if (lane >= d) inclusive += v;
    }
    if (lane == 63) s.waveSum[wave] = inclusive;
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 16; ++w) inclusive += (w < wave) ? s.waveSum[w] : 0;
    const int exclusive = inclusive - sum;
    if (lastBinOf > 0 && t == kNumThreads - 1) {
        second = lastBinOf - exclusive - first;
        inclusive = lastBinOf;
    }
    if (exclusive < needed && inclusive >= needed) {
        if (exclusive + first >= needed) {
            s.bin = 2 * t; s.above = exclusive; s.inBin = first;
        } else {
            s.bin = 2 * t + 1; s.above = exclusive + first; s.inBin = second;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ int decodeRowEnd(
    const int32_t* seqLens, int rowIdx, int next_n, int stride0
) {
    int n = (next_n > 1) ? next_n : 1;
    int r = (n == 1) ? seqLens[rowIdx] : (seqLens[rowIdx / n] - n + (rowIdx % n) + 1);
    if (r < 0) r = 0;
    if (r > stride0) r = stride0;
    return r;
}

template <int kItems>
__device__ __forceinline__ void selectFromRegisters(
    const uint32_t (&keys)[kItems], const int (&ids)[kItems],
    int k, SelectSmem& s, int* out
) {
    reinterpret_cast<uint2*>(s.hist)[threadIdx.x] = make_uint2(0u, 0u);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const int bin = signedBin(keys[j]);
        addToBin(s.hist, bin, bin != kNumBins - 1);
    }
    __syncthreads();
    findCutBin(s, k, kItems * kNumThreads);
    const int bin = s.bin;
    int needed = k - s.above;
    bool takeAll = (s.inBin == needed);
    uint32_t lo = 0u, hi = 0u;
    signedBinKeys(bin, &lo, &hi);
    while (!takeAll && hi != lo) {
        const int shift = max(0, 32 - __clz(static_cast<int>(hi - lo)) - 11);
        reinterpret_cast<uint2*>(s.hist)[threadIdx.x] = make_uint2(0u, 0u);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < kItems; ++j) {
            const bool inRange = (keys[j] >= lo && keys[j] <= hi);
            addToBinMostlyEqual(s.hist, static_cast<int>((hi - keys[j]) >> shift), inRange);
        }
        __syncthreads();
        findCutBin(s, needed, 0);
        needed -= s.above;
        takeAll = (s.inBin == needed);
        const uint32_t newHi = hi - (static_cast<uint32_t>(s.bin) << shift);
        const int64_t candLo = static_cast<int64_t>(newHi) - ((int64_t{1} << shift) - 1);
        lo = static_cast<uint32_t>(static_cast<int64_t>(lo) > candLo ? static_cast<int64_t>(lo) : candLo);
        hi = newHi;
    }

    uint32_t counts = 0u;
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        counts += (keys[j] > hi) ? 1u : ((keys[j] >= lo) ? 0x10000u : 0u);
    }
    uint32_t total = 0u;
    const uint32_t before = blockExclusiveSumU32(counts, s, &total);
    int aboveAt = static_cast<int>(before & 0xFFFFu);
    int tieAt   = static_cast<int>(before >> 16);
    const int tieBase = static_cast<int>(total & 0xFFFFu);
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const uint32_t key = keys[j];
        int place = -1;
        if (key > hi) {
            place = aboveAt++;
        } else if (key >= lo) {
            if (tieAt < needed) place = tieBase + tieAt;
            ++tieAt;
        }
        if (place >= 0 && place < k) out[place] = ids[j];
    }
}

template <int kItems>
__device__ __forceinline__ void selectFromRegsAndPack(
    const uint32_t (&keys)[kItems], const int (&ids)[kItems],
    SelectSmem& s,
    int32_t* __restrict__ ragged_row,
    const int32_t* __restrict__ bt_row,
    int64_t bt_stride,
    int block_size, bool pow2, int bs_shift, int bs_mask
) {
    reinterpret_cast<uint2*>(s.hist)[threadIdx.x] = make_uint2(0u, 0u);
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const int bin = signedBin(keys[j]);
        addToBin(s.hist, bin, bin != kNumBins - 1);
    }
    __syncthreads();
    findCutBin(s, kTopK, kItems * kNumThreads);
    const int bin = s.bin;
    int needed = kTopK - s.above;
    bool takeAll = (s.inBin == needed);
    uint32_t lo = 0u, hi = 0u;
    signedBinKeys(bin, &lo, &hi);
    while (!takeAll && hi != lo) {
        const int shift = max(0, 32 - __clz(static_cast<int>(hi - lo)) - 11);
        reinterpret_cast<uint2*>(s.hist)[threadIdx.x] = make_uint2(0u, 0u);
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < kItems; ++j) {
            const bool inRange = (keys[j] >= lo && keys[j] <= hi);
            addToBinMostlyEqual(s.hist, static_cast<int>((hi - keys[j]) >> shift), inRange);
        }
        __syncthreads();
        findCutBin(s, needed, 0);
        needed -= s.above;
        takeAll = (s.inBin == needed);
        const uint32_t newHi = hi - (static_cast<uint32_t>(s.bin) << shift);
        const int64_t candLo = static_cast<int64_t>(newHi) - ((int64_t{1} << shift) - 1);
        lo = static_cast<uint32_t>(static_cast<int64_t>(lo) > candLo ? static_cast<int64_t>(lo) : candLo);
        hi = newHi;
    }

    uint32_t counts = 0u;
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        counts += (keys[j] > hi) ? 1u : ((keys[j] >= lo) ? 0x10000u : 0u);
    }
    uint32_t total = 0u;
    const uint32_t before = blockExclusiveSumU32(counts, s, &total);
    int aboveAt = static_cast<int>(before & 0xFFFFu);
    int tieAt   = static_cast<int>(before >> 16);
    const int tieBase = static_cast<int>(total & 0xFFFFu);

    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const uint32_t key = keys[j];
        int place = -1;
        if (key > hi) {
            place = aboveAt++;
        } else if (key >= lo) {
            if (tieAt < needed) place = tieBase + tieAt;
            ++tieAt;
        }
        if (place >= 0 && place < kTopK) {
            const int loc = ids[j];
            if (loc >= 0 && bt_row != nullptr) {
                const int blk_idx = pow2 ? (loc >> bs_shift) : (loc / block_size);
                const int rem     = pow2 ? (loc & bs_mask)   : (loc - blk_idx * block_size);
                const int32_t pblk = (blk_idx >= 0 && blk_idx < bt_stride) ? bt_row[blk_idx] : -1;
                ragged_row[place] = (pblk >= 0) ? (pblk * block_size + rem) : -1;
            } else {
                ragged_row[place] = -1;
            }
        }
    }
}

template <int step>
static __device__ __forceinline__ uint32_t extractBinIdx(float x) {
    if (isnan(x)) x = -INFINITY;
    if constexpr (step == 0) {
        __half hx = __float2half(x);
        uint16_t bits = __half_as_ushort(hx);
        bits = (bits & 0x8000u) ? bits : static_cast<uint16_t>(~bits & 0x7fffu);
        return bits >> 5;
    } else {
        uint32_t bits = __builtin_bit_cast(uint32_t, x);
        bits = (bits & 0x80000000u) ? bits : (~bits & 0x7fffffffu);
        if constexpr (step == 1) return bits >> 21;
        else if constexpr (step == 2) return (bits >> 10) & 0x7ffu;
        else return bits & 0x3ffu;
    }
}

template <int shift>
static __device__ __forceinline__ bool isPartialMatch(float x, uint32_t pattern) {
    if constexpr (shift == 0) return true;
    if (isnan(x)) x = -INFINITY;
    uint32_t bits = __float_as_uint(x);
    bits = (bits & 0x80000000u) ? bits : (~bits & 0x7fffffffu);
    return ((bits ^ pattern) >> shift) == 0u;
}

template <int step, typename SmemFinalType>
__device__ __forceinline__ bool processHistogramStep(
    const float* logits, int rowStart, int rowEnd, uint32_t& logitPattern,
    int& thresholdBinIdx, int32_t* smemOutput, int* smemThresholdBinIdx,
    int* smemFinalDstIdx, int* smemFinalBinSize, int* smemFoundTopKValues,
    SmemFinalType& smemFinal, int topK
) {
    for (int idx = int(threadIdx.x); idx < kNumBins; idx += kNumThreads) {
        smemFinal.histo.data[idx] = 0;
    }
    __syncthreads();

    constexpr int patternShift = (step < 2) ? 0 : ((step == 2) ? 21 : 10);
    if constexpr (step == 2) logitPattern = static_cast<uint32_t>(thresholdBinIdx & 0x7ff) << patternShift;
    else if constexpr (step == 3) logitPattern |= static_cast<uint32_t>(thresholdBinIdx & 0x7ff) << patternShift;

    int negInfCnt = 0;
    const int rowLen = rowEnd - rowStart;
    const float* base = logits + rowStart;
    for (int idx = int(threadIdx.x); idx < rowLen; idx += kNumThreads) {
        const float logit = base[idx];
        if (isPartialMatch<patternShift>(logit, logitPattern)) {
            if (__float_as_uint(logit) == 0xff800000u) {
                ++negInfCnt;
            } else {
                atomicAdd(&smemFinal.histo.data[extractBinIdx<step>(logit)], 1);
            }
        }
    }
    if (negInfCnt > 0) {
        atomicAdd(&smemFinal.histo.data[extractBinIdx<step>(-INFINITY)], negInfCnt);
    }
    __syncthreads();

    int lastValue = smemFoundTopKValues[0];
    for (int round = 0; round < kNumBins / kNumThreads; ++round) {
        const int idx = int(threadIdx.x) + kNumThreads * round;
        const int binCount = smemFinal.histo.data[idx];
        __syncthreads();
        int prefixSum = 0, totalSum = 0;
        blockExclusiveSum1024(binCount, prefixSum, totalSum, smemFinal.histo.scan);
        prefixSum += lastValue;
        totalSum  += lastValue;
        smemFinal.histo.data[idx] = prefixSum;
        __syncthreads();
        bool foundThreshold = false;
        if (prefixSum < topK) {
            const int nextPrefixSum = (int(threadIdx.x) == kNumThreads - 1)
                                          ? totalSum
                                          : smemFinal.histo.data[idx + 1];
            if (nextPrefixSum >= topK) {
                smemThresholdBinIdx[0] = idx;
                smemFinalBinSize[0]    = nextPrefixSum - prefixSum;
                foundThreshold         = true;
            }
        }
        if (__syncthreads_or(foundThreshold)) break;
        lastValue = totalSum;
    }
    __syncthreads();

    thresholdBinIdx = smemThresholdBinIdx[0];
    const bool finalBinFits =
        smemFinalBinSize[0] <= kNumThreads &&
        !(step < 3 &&
          isPartialMatch<patternShift>(-INFINITY, logitPattern) &&
          thresholdBinIdx == static_cast<int>(extractBinIdx<step>(-INFINITY)));

    for (int idx = int(threadIdx.x); idx < rowLen; idx += kNumThreads) {
        const float logit = base[idx];
        if (isPartialMatch<patternShift>(logit, logitPattern)) {
            const int binIdx = static_cast<int>(extractBinIdx<step>(logit));
            const bool shouldWriteDirectly = (step == 0 && finalBinFits) || (step >= 1);
            if (binIdx < thresholdBinIdx && shouldWriteDirectly) {
                const int dstIdx = atomicAdd(&smemFoundTopKValues[0], 1);
                if (dstIdx < topK) smemOutput[dstIdx] = idx;
            }
            if constexpr (step < 3) {
                if (binIdx == thresholdBinIdx && finalBinFits) {
                    const int dstIdx = atomicAdd(&smemFinalDstIdx[0], 1);
                    if (dstIdx < kNumThreads) {
                        smemFinal.items.logits[dstIdx]  = logit;
                        smemFinal.items.indices[dstIdx] = idx;
                    }
                }
            } else {
                if (binIdx == thresholdBinIdx) {
                    const int dstIdx = atomicAdd(&smemFinal.histo.data[binIdx], 1);
                    if (dstIdx < topK) smemOutput[dstIdx] = idx;
                }
            }
        }
    }
    __syncthreads();
    return !finalBinFits;
}

static __device__ __forceinline__ void topKPerRowJob(
    const float* logits, int rowStart, int rowEnd, int32_t* outIndices, int topK
) {
    struct FinalItems {
        int   indices[kNumThreads];
        float logits[kNumThreads];
    };
    struct Histogram {
        BlockScanTemp1024 scan;
        int data[kNumBins];
    };
    __shared__ union {
        FinalItems        items;
        BlockSortTemp1024 finalSort;
        Histogram         histo;
    } smemFinal;
    extern __shared__ int32_t smemOutput[];
    __shared__ int smemThresholdBinIdx[1];
    __shared__ int smemFinalDstIdx[1];
    __shared__ int smemFinalBinSize[1];
    __shared__ int smemFoundTopKValues[1];

    const int rowLen = rowEnd - rowStart;
    if (rowLen <= topK) {
        for (int i = int(threadIdx.x); i < rowLen; i += kNumThreads) outIndices[i] = i;
        for (int i = (rowLen > 0 ? rowLen : 0) + int(threadIdx.x); i < topK; i += kNumThreads) outIndices[i] = -1;
        return;
    }

    for (int i = int(threadIdx.x); i < topK; i += kNumThreads) smemOutput[i] = -1;
    if (threadIdx.x == 0) {
        smemFinalDstIdx[0]     = 0;
        smemFoundTopKValues[0] = 0;
        smemThresholdBinIdx[0] = kNumBins - 1;
        smemFinalBinSize[0]    = 0;
    }
    __syncthreads();

    int thresholdBinIdx = -1;
    uint32_t logitPattern = 0u;

    bool cont = processHistogramStep<0>(logits, rowStart, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
                                        smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
                                        smemFoundTopKValues, smemFinal, topK);
    if (cont) cont = processHistogramStep<1>(logits, rowStart, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
                                             smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
                                             smemFoundTopKValues, smemFinal, topK);
    if (cont) cont = processHistogramStep<2>(logits, rowStart, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
                                             smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
                                             smemFoundTopKValues, smemFinal, topK);
    if (cont) processHistogramStep<3>(logits, rowStart, rowEnd, logitPattern, thresholdBinIdx, smemOutput,
                                      smemThresholdBinIdx, smemFinalDstIdx, smemFinalBinSize,
                                      smemFoundTopKValues, smemFinal, topK);

    if (!cont) {
        const int count   = smemFinalDstIdx[0];
        const int baseIdx = smemFoundTopKValues[0];
        if (count <= 128) {
            for (int i = int(threadIdx.x); i < count; i += kNumThreads) {
                int outIndex = 0;
                const uint32_t key_i = floatKey(smemFinal.items.logits[i]);
                for (int j = 0; j < count; ++j) {
                    const uint32_t key_j = floatKey(smemFinal.items.logits[j]);
                    if (key_i < key_j || (key_i == key_j && i < j)) ++outIndex;
                }
                if (outIndex + baseIdx < topK) smemOutput[outIndex + baseIdx] = smemFinal.items.indices[i];
            }
        } else {
            uint32_t myKey = 0u;
            int myVal = -1;
            if (int(threadIdx.x) < count) {
                myKey = floatKey(smemFinal.items.logits[threadIdx.x]);
                myVal = smemFinal.items.indices[threadIdx.x];
            }
            __syncthreads();
            uint32_t sortedKey = 0u;
            int sortedVal = -1;
            blockSortDescending1024(myKey, myVal, smemFinal.finalSort, sortedKey, sortedVal);
            const int dstIdx = baseIdx + int(threadIdx.x);
            if (dstIdx < topK) smemOutput[dstIdx] = sortedVal;
        }
        __syncthreads();
    }

    for (int i = int(threadIdx.x); i < topK; i += kNumThreads) {
        outIndices[i] = smemOutput[i];
    }
}

__global__ __launch_bounds__(kNumThreads)
void topK512_decode_and_pack_fast_kernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ seqLens,
    const uint8_t* __restrict__ is_valid_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ block_table_ptr,
    int32_t*       __restrict__ ragged,
    int32_t*       __restrict__ indptr,
    int32_t*       __restrict__ lens,
    int64_t stride0, int64_t bt_stride,
    int32_t block_size, int32_t num_rows, int32_t next_n
) {
    __shared__ SelectSmem s;
    const int rowIdx = int(blockIdx.x);
    const int tid    = int(threadIdx.x);

    if (tid < 64) {
        const int lane = tid;
        int a = 0, b = 0;
        if (lane < num_rows) {
            bool ok = (is_valid_ptr == nullptr) || (is_valid_ptr[lane] != 0);
            int re  = ok ? decodeRowEnd(seqLens, lane, next_n, static_cast<int>(stride0)) : 0;
            a = (re < kTopK) ? re : kTopK;
        }
        if (lane + 64 < num_rows) {
            bool ok = (is_valid_ptr == nullptr) || (is_valid_ptr[lane + 64] != 0);
            int re  = ok ? decodeRowEnd(seqLens, lane + 64, next_n, static_cast<int>(stride0)) : 0;
            b = (re < kTopK) ? re : kTopK;
        }
        int pa = a, pb = b;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            int ta = __shfl_up(pa, d);
            int tb = __shfl_up(pb, d);
            if (lane >= d) { pa += ta; pb += tb; }
        }
        const int sum_lo = __shfl(pa, 63);
        if (rowIdx == 0) {
            if (lane == 0) indptr[0] = 0;
            if (lane < num_rows) { lens[lane] = a; indptr[lane + 1] = pa; }
            if (lane + 64 < num_rows) { lens[lane + 64] = b; indptr[lane + 65] = sum_lo + pb; }
        }
        if (rowIdx < 64) {
            if (lane == rowIdx) { s.outBase = pa - a; s.rlen = a; }
        } else {
            if (lane == rowIdx - 64) { s.outBase = sum_lo + pb - b; s.rlen = b; }
        }
    }
    __syncthreads();

    const int rlen = s.rlen;
    if (rlen <= 0) return;

    const int32_t req     = token_to_req_ptr[rowIdx];
    int32_t* ragged_row   = ragged + s.outBase;
    if (req < 0 || bt_stride <= 0 || block_size <= 0) {
        for (int i = tid; i < rlen; i += kNumThreads) ragged_row[i] = -1;
        return;
    }
    const int32_t* bt_row = block_table_ptr + int64_t(req) * bt_stride;
    const bool pow2       = ((block_size & (block_size - 1)) == 0);
    const int bs_shift    = pow2 ? (__ffs(block_size) - 1) : 0;
    const int bs_mask     = block_size - 1;

    const int rowEnd = decodeRowEnd(seqLens, rowIdx, next_n, static_cast<int>(stride0));
    if (rowEnd <= kTopK) {
        if (tid < rowEnd) {
            const int blk_idx  = pow2 ? (tid >> bs_shift) : (tid / block_size);
            const int rem      = pow2 ? (tid & bs_mask)   : (tid - blk_idx * block_size);
            const int32_t pblk = (blk_idx >= 0 && blk_idx < bt_stride) ? bt_row[blk_idx] : -1;
            ragged_row[tid]    = (pblk >= 0) ? (pblk * block_size + rem) : -1;
        }
        return;
    }

    const float* row = logits + int64_t(rowIdx) * stride0;
    if (rowEnd <= kNumThreads) {
        uint32_t keys[1]; int ids[1];
        keys[0] = (tid < rowEnd) ? floatKey(row[tid]) : 0u;
        ids[0]  = (tid < rowEnd) ? tid : -1;
        selectFromRegsAndPack<1>(keys, ids, s, ragged_row, bt_row, bt_stride, block_size, pow2, bs_shift, bs_mask);
        return;
    }
    if (rowEnd <= 2 * kNumThreads) {
        uint32_t keys[2]; int ids[2];
        const int pos = 2 * tid;
        if (pos + 1 < rowEnd) {
            const float2 x = *reinterpret_cast<const float2*>(row + pos);
            keys[0] = floatKey(x.x); keys[1] = floatKey(x.y);
            ids[0]  = pos;           ids[1]  = pos + 1;
        } else {
            keys[0] = (pos < rowEnd) ? floatKey(row[pos]) : 0u;
            ids[0]  = (pos < rowEnd) ? pos : -1;
            keys[1] = 0u; ids[1] = -1;
        }
        selectFromRegsAndPack<2>(keys, ids, s, ragged_row, bt_row, bt_stride, block_size, pow2, bs_shift, bs_mask);
        return;
    }
    if (rowEnd <= 4 * kNumThreads) {
        uint32_t keys[4]; int ids[4];
        const int pos = 4 * tid;
        if (pos + 3 < rowEnd) {
            const float4 x = *reinterpret_cast<const float4*>(row + pos);
            keys[0] = floatKey(x.x); keys[1] = floatKey(x.y);
            keys[2] = floatKey(x.z); keys[3] = floatKey(x.w);
            ids[0] = pos; ids[1] = pos+1; ids[2] = pos+2; ids[3] = pos+3;
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                keys[c] = (pos + c < rowEnd) ? floatKey(row[pos + c]) : 0u;
                ids[c]  = (pos + c < rowEnd) ? (pos + c) : -1;
            }
        }
        selectFromRegsAndPack<4>(keys, ids, s, ragged_row, bt_row, bt_stride, block_size, pow2, bs_shift, bs_mask);
        return;
    }
    if (rowEnd <= 8 * kNumThreads) {
        uint32_t keys[8]; int ids[8];
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int pos = 4 * (v * kNumThreads + tid);
            if (pos + 3 < rowEnd) {
                const float4 x = *reinterpret_cast<const float4*>(row + pos);
                keys[4*v+0] = floatKey(x.x); keys[4*v+1] = floatKey(x.y);
                keys[4*v+2] = floatKey(x.z); keys[4*v+3] = floatKey(x.w);
                ids[4*v+0] = pos; ids[4*v+1] = pos+1; ids[4*v+2] = pos+2; ids[4*v+3] = pos+3;
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    keys[4*v+c] = (pos + c < rowEnd) ? floatKey(row[pos + c]) : 0u;
                    ids[4*v+c]  = (pos + c < rowEnd) ? (pos + c) : -1;
                }
            }
        }
        selectFromRegsAndPack<8>(keys, ids, s, ragged_row, bt_row, bt_stride, block_size, pow2, bs_shift, bs_mask);
        return;
    }
    {
        uint32_t keys[16]; int ids[16];
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int pos = 4 * (v * kNumThreads + tid);
            if (pos + 3 < rowEnd) {
                const float4 x = *reinterpret_cast<const float4*>(row + pos);
                keys[4*v+0] = floatKey(x.x); keys[4*v+1] = floatKey(x.y);
                keys[4*v+2] = floatKey(x.z); keys[4*v+3] = floatKey(x.w);
                ids[4*v+0] = pos; ids[4*v+1] = pos+1; ids[4*v+2] = pos+2; ids[4*v+3] = pos+3;
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    keys[4*v+c] = (pos + c < rowEnd) ? floatKey(row[pos + c]) : 0u;
                    ids[4*v+c]  = (pos + c < rowEnd) ? (pos + c) : -1;
                }
            }
        }
        selectFromRegsAndPack<16>(keys, ids, s, ragged_row, bt_row, bt_stride, block_size, pow2, bs_shift, bs_mask);
    }
}

__global__ __launch_bounds__(256)
void topK512_compute_indptr_general_kernel(
    const int32_t* __restrict__ seqLens,
    const uint8_t* __restrict__ is_valid_ptr,
    int32_t*       __restrict__ indptr,
    int32_t*       __restrict__ lens,
    int64_t stride0, int32_t num_rows, int32_t next_n
) {
    __shared__ int s_wsum[4];
    const int tid = int(threadIdx.x);
    if (tid == 0) indptr[0] = 0;
    int running = 0;
    for (int base = 0; base < num_rows; base += 256) {
        const int r = base + tid;
        int rl = 0;
        if (r < num_rows) {
            const bool ok = (is_valid_ptr == nullptr) || (is_valid_ptr[r] != 0);
            const int re  = ok ? decodeRowEnd(seqLens, r, next_n, static_cast<int>(stride0)) : 0;
            rl            = (re < kTopK) ? re : kTopK;
            lens[r]       = rl;
        }
        int chunk_total = 0;
        const int inc = block256_inclusive_scan_i32(rl, s_wsum, chunk_total);
        if (r < num_rows) {
            indptr[r + 1] = running + inc;
        }
        running += chunk_total;
    }
}

__global__ __launch_bounds__(kNumThreads)
void topK512_decode_and_pack_general_kernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ seqLens,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ lens,
    int32_t*       __restrict__ ragged,
    int64_t stride0, int64_t bt_stride,
    int32_t block_size, int32_t next_n
) {
    const int rowIdx = int(blockIdx.x);
    const int rlen   = lens[rowIdx];
    if (rlen <= 0) return;
    const int rowEnd = decodeRowEnd(seqLens, rowIdx, next_n, static_cast<int>(stride0));
    int32_t* outRow  = ragged + indptr[rowIdx];

    topKPerRowJob(logits + int64_t(rowIdx) * stride0, 0, rowEnd, outRow, rlen);
    __syncthreads();

    const int32_t req     = token_to_req_ptr[rowIdx];
    if (req < 0 || bt_stride <= 0 || block_size <= 0) {
        for (int i = int(threadIdx.x); i < rlen; i += kNumThreads) outRow[i] = -1;
        return;
    }
    const int32_t* bt_row = block_table_ptr + int64_t(req) * bt_stride;
    const bool pow2       = ((block_size & (block_size - 1)) == 0);
    const int bs_shift    = pow2 ? (__ffs(block_size) - 1) : 0;
    const int bs_mask     = block_size - 1;

    for (int i = int(threadIdx.x); i < rlen; i += kNumThreads) {
        const int loc = outRow[i];
        if (loc >= 0) {
            const int blk_idx  = pow2 ? (loc >> bs_shift) : (loc / block_size);
            const int rem      = pow2 ? (loc & bs_mask)   : (loc - blk_idx * block_size);
            const int32_t pblk = (blk_idx >= 0 && blk_idx < bt_stride) ? bt_row[blk_idx] : -1;
            outRow[i]          = (pblk >= 0) ? (pblk * block_size + rem) : -1;
        }
    }
}

__global__ __launch_bounds__(kNumThreads)
void topKPrefillKernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ rowStarts,
    const int32_t* __restrict__ rowEnds,
    int32_t*       __restrict__ outIndices,
    int64_t stride0, int32_t topk
) {
    const int rowIdx = int(blockIdx.x);
    int rStart = rowStarts ? rowStarts[rowIdx] : 0;
    int rEnd   = rowEnds ? rowEnds[rowIdx] : static_cast<int>(stride0);
    if (rStart < 0) rStart = 0;
    if (rStart > stride0) rStart = static_cast<int>(stride0);
    if (rEnd < rStart) rEnd = rStart;
    if (rEnd > stride0) rEnd = static_cast<int>(stride0);
    topKPerRowJob(logits + int64_t(rowIdx) * stride0, rStart, rEnd,
                  outIndices + int64_t(rowIdx) * topk, topk);
}

__device__ __forceinline__ float maxPropagatingNan(float a, float b) {
    return (a != a || b != b) ? NAN : fmaxf(a, b);
}

__device__ __forceinline__ float scoreOneBlock(
    const float* row, int b, int liveEnd, int blockSize, int newest, bool vec8
) {
    if (b == newest) return INFINITY;
    if (vec8 && (b * 8 + 7 < liveEnd)) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const float4 lo = row4[2 * b];
        const float4 hi = row4[2 * b + 1];
        float v = maxPropagatingNan(maxPropagatingNan(lo.x, lo.y),
                                    maxPropagatingNan(lo.z, lo.w));
        return maxPropagatingNan(v, maxPropagatingNan(maxPropagatingNan(hi.x, hi.y),
                                                      maxPropagatingNan(hi.z, hi.w)));
    }
    float v = -INFINITY;
    const int c0 = b * blockSize;
    const int c1 = min(c0 + blockSize, liveEnd);
    for (int c = c0; c < c1; ++c) v = maxPropagatingNan(v, row[c]);
    return v;
}

template <int kItems>
__global__ __launch_bounds__(kNumThreads)
void candidateBlocksRegsKernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ seqLens,
    int32_t*       __restrict__ outBlocks,
    int64_t stride0, int32_t next_n, int32_t blockSize, int32_t topkBlocks
) {
    __shared__ SelectSmem s;
    const int rowIdx     = int(blockIdx.x);
    const int liveEnd    = decodeRowEnd(seqLens, rowIdx, next_n, static_cast<int>(stride0));
    const int liveBlocks = (liveEnd + blockSize - 1) / blockSize;
    const int newest     = (liveEnd > 0) ? ((liveEnd - 1) / blockSize) : -1;
    const float* row     = logits + int64_t(rowIdx) * stride0;
    int32_t* outRow      = outBlocks + int64_t(rowIdx) * topkBlocks;
    const bool vec8      = (blockSize == 8) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);

    if (liveBlocks <= topkBlocks) {
        for (int b = int(threadIdx.x); b < topkBlocks; b += kNumThreads) {
            if (b < liveBlocks) {
                const float v = scoreOneBlock(row, b, liveEnd, blockSize, newest, vec8);
                outRow[b] = (v == -INFINITY) ? -1 : b;
            } else {
                outRow[b] = -1;
            }
        }
        return;
    }

    uint32_t keys[kItems];
    int ids[kItems];
    #pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const int b = j * kNumThreads + int(threadIdx.x);
        if (b < liveBlocks) {
            const float v = scoreOneBlock(row, b, liveEnd, blockSize, newest, vec8);
            keys[j] = floatKey(v);
            ids[j]  = (v == -INFINITY) ? -1 : b;
        } else {
            keys[j] = 0u;
            ids[j]  = -1;
        }
    }
    selectFromRegisters<kItems>(keys, ids, topkBlocks, s, outRow);
}

__global__ __launch_bounds__(kNumThreads)
void candidateBlocksNoScratchKernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ seqLens,
    int32_t*       __restrict__ outBlocks,
    int64_t stride0, int32_t next_n, int32_t blockSize, int32_t topkBlocks
) {
    __shared__ int s_hist[kNumBins];
    __shared__ BlockScanTemp1024 s_scan;
    __shared__ int s_threshBin;
    __shared__ int s_found;
    __shared__ int s_tieBase;
    extern __shared__ int32_t smemOut[];

    const int rowIdx     = int(blockIdx.x);
    const int liveEnd    = decodeRowEnd(seqLens, rowIdx, next_n, static_cast<int>(stride0));
    const int liveBlocks = (liveEnd + blockSize - 1) / blockSize;
    const int newest     = (liveEnd > 0) ? ((liveEnd - 1) / blockSize) : -1;
    const float* row     = logits + int64_t(rowIdx) * stride0;
    int32_t* outRow      = outBlocks + int64_t(rowIdx) * topkBlocks;
    const bool vec8      = (blockSize == 8) && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);

    if (liveBlocks <= topkBlocks) {
        for (int b = int(threadIdx.x); b < topkBlocks; b += kNumThreads) {
            if (b < liveBlocks) {
                const float v = scoreOneBlock(row, b, liveEnd, blockSize, newest, vec8);
                outRow[b] = (v == -INFINITY) ? -1 : b;
            } else {
                outRow[b] = -1;
            }
        }
        return;
    }

    if (threadIdx.x == 0) { s_found = 0; s_threshBin = kNumBins - 1; }
    __syncthreads();

    uint32_t pattern = 0u;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift      = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int bins       = (pass < 2) ? 2048 : 1024;
        const uint32_t bmask = (pass < 2) ? 0x7FFu : 0x3FFu;
        const int pshift     = (pass == 0) ? 0 : ((pass == 1) ? 21 : 10);

        for (int i = int(threadIdx.x); i < bins; i += kNumThreads) s_hist[i] = 0;
        __syncthreads();

        for (int b = int(threadIdx.x); b < liveBlocks; b += kNumThreads) {
            const float v       = scoreOneBlock(row, b, liveEnd, blockSize, newest, vec8);
            const uint32_t invk = ~floatKey(v);
            if (pass == 0 || ((invk ^ pattern) >> pshift) == 0u) {
                atomicAdd(&s_hist[(invk >> shift) & bmask], 1);
            }
        }
        __syncthreads();

        int lastVal = s_found;
        const int nRounds = (bins + kNumThreads - 1) / kNumThreads;
        for (int rnd = 0; rnd < nRounds; ++rnd) {
            const int idx = int(threadIdx.x) + rnd * kNumThreads;
            const int cnt = (idx < bins) ? s_hist[idx] : 0;
            __syncthreads();
            int psum = 0, tsum = 0;
            blockExclusiveSum1024(cnt, psum, tsum, s_scan);
            psum += lastVal;
            tsum += lastVal;
            if (idx < bins) s_hist[idx] = psum;
            __syncthreads();
            bool found = false;
            if (idx < bins && psum < topkBlocks) {
                const int nxt = (int(threadIdx.x) == kNumThreads - 1 || idx + 1 >= bins)
                                    ? tsum
                                    : s_hist[idx + 1];
                if (nxt >= topkBlocks) {
                    s_threshBin = idx;
                    s_tieBase   = psum;
                    found       = true;
                }
            }
            if (__syncthreads_or(found)) break;
            lastVal = tsum;
        }
        __syncthreads();

        const int tbin = s_threshBin;
        for (int b = int(threadIdx.x); b < liveBlocks; b += kNumThreads) {
            const float v       = scoreOneBlock(row, b, liveEnd, blockSize, newest, vec8);
            const uint32_t invk = ~floatKey(v);
            if (pass == 0 || ((invk ^ pattern) >> pshift) == 0u) {
                const int bin = static_cast<int>((invk >> shift) & bmask);
                if (bin < tbin) {
                    const int dst = atomicAdd(&s_found, 1);
                    if (dst < topkBlocks) smemOut[dst] = (v == -INFINITY) ? -1 : b;
                } else if (pass == 2 && bin == tbin) {
                    const int dst = atomicAdd(&s_tieBase, 1);
                    if (dst < topkBlocks) smemOut[dst] = (v == -INFINITY) ? -1 : b;
                }
            }
        }
        __syncthreads();
        pattern |= (static_cast<uint32_t>(tbin) << shift);
    }

    for (int i = int(threadIdx.x); i < topkBlocks; i += kNumThreads) outRow[i] = smemOut[i];
}

// ============================================================================
// 6b. Multi-CTA Split-K Radix TopK-512 & Candidate-Blocks-2048 (Long-Context!)
//     - Internal per-device immortal lazy scratch (~12.25 MiB/GPU, allocated
//       once BEFORE hipGraph capture; skipped cleanly with 1-CTA fallback if
//       hipStreamIsCapturing == Active and unallocated).
//     - Scales dynamically to cu_count (ZERO hardcoded CU counts!).
//     - Exact tie-breaking (ascending index), is_valid_ptr, indptr, lens,
//       ragged, maxPropagatingNan, newest -> +INFINITY, and -INFINITY -> -1!
// ============================================================================
constexpr int      kSplitMaxRows       = 32;
constexpr int      kSplitMaxCand       = 16384;
constexpr int      kSplitMaxCachedBlks = 65536;
constexpr uint32_t kNegInfKey          = 0x007FFFFFu; // Bijective: floatKey(v) == kNegInfKey <=> v == -INFINITY

struct alignas(64) MlaSplitMeta {
    int32_t cut_bin;
    int32_t above_cnt;
    int32_t cut_needed;
    int32_t in_bin_cnt;
    int32_t emit_cnt;
    int32_t cand_cnt;
    int32_t overflow;
    int32_t row_end;
    int32_t _pad[8];
};
static_assert(sizeof(MlaSplitMeta) == 64, "MlaSplitMeta must be 64B aligned");

struct MlaSplitScratchView {
    int32_t*      hist     = nullptr;
    MlaSplitMeta* meta     = nullptr;
    uint32_t*     cand_key = nullptr;
    int32_t*      cand_idx = nullptr;
    uint32_t*     blk_keys = nullptr;
};

static inline MlaSplitScratchView get_mla_split_scratch(hipStream_t stream) {
    constexpr size_t kOffHist    = 0ULL;
    constexpr size_t kOffMeta    = kOffHist    + size_t(kSplitMaxRows) * kNumBins * sizeof(int32_t);
    constexpr size_t kOffCandKey = kOffMeta    + size_t(kSplitMaxRows) * sizeof(MlaSplitMeta);
    constexpr size_t kOffCandIdx = kOffCandKey + size_t(kSplitMaxRows) * kSplitMaxCand * sizeof(uint32_t);
    constexpr size_t kOffBlkKeys = kOffCandIdx + size_t(kSplitMaxRows) * kSplitMaxCand * sizeof(int32_t);
    constexpr size_t kTotalBytes = kOffBlkKeys + size_t(kSplitMaxRows) * kSplitMaxCachedBlks * sizeof(uint32_t);

    static std::atomic<uint8_t*> g_ptrs[64]{};
    static std::mutex g_mu;

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return {};

    uint8_t* base = g_ptrs[dev].load(std::memory_order_acquire);
    if (base == nullptr) {
        hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(stream, &cap_status) == hipSuccess &&
            cap_status != hipStreamCaptureStatusNone) {
            return {};
        }
        std::lock_guard<std::mutex> lk(g_mu);
        base = g_ptrs[dev].load(std::memory_order_relaxed);
        if (base == nullptr) {
            void* ptr = nullptr;
            if (hipMalloc(&ptr, kTotalBytes) != hipSuccess || ptr == nullptr) {
                return {};
            }
            base = static_cast<uint8_t*>(ptr);
            g_ptrs[dev].store(base, std::memory_order_release);
        }
    }

    MlaSplitScratchView sv{};
    sv.hist     = reinterpret_cast<int32_t*>(base + kOffHist);
    sv.meta     = reinterpret_cast<MlaSplitMeta*>(base + kOffMeta);
    sv.cand_key = reinterpret_cast<uint32_t*>(base + kOffCandKey);
    sv.cand_idx = reinterpret_cast<int32_t*>(base + kOffCandIdx);
    sv.blk_keys = reinterpret_cast<uint32_t*>(base + kOffBlkKeys);
    return sv;
}

__device__ __forceinline__ int32_t wave64_sum_i32(int32_t v) {
    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 64);
    }
    return v;
}

__device__ __forceinline__ int32_t pack_logical_slot(
    int32_t loc, const int32_t* bt_row, int64_t bt_stride,
    int32_t block_size, bool pow2, int bs_shift, int bs_mask
) {
    if (loc < 0 || bt_row == nullptr) return -1;
    const int32_t blk_idx = pow2 ? (loc >> bs_shift) : (loc / block_size);
    const int32_t rem     = pow2 ? (loc & bs_mask)   : (loc - blk_idx * block_size);
    const int32_t pblk    = (blk_idx >= 0 && blk_idx < bt_stride) ? bt_row[blk_idx] : -1;
    return (pblk >= 0) ? (pblk * block_size + rem) : -1;
}

// --- TopK-512 Multi-CTA Split-K Kernels ---
__global__ __launch_bounds__(256, 4)
void mla_topk512_split_prep_kernel(
    const int32_t* __restrict__ seqLens,
    const uint8_t* __restrict__ is_valid_ptr,
    int32_t*       __restrict__ indptr,
    int32_t*       __restrict__ lens,
    int32_t*       __restrict__ g_hist,
    MlaSplitMeta*  __restrict__ g_meta,
    int64_t stride0, int32_t num_rows, int32_t next_n
) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    uint4* gh4 = reinterpret_cast<uint4*>(g_hist + int64_t(row) * kNumBins);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    gh4[tid]       = z4;
    gh4[tid + 256] = z4;
    if (tid == 0) {
        g_meta[row] = MlaSplitMeta{};
    }

    if (row == 0 && tid < 64) {
        const int lane = tid;
        int32_t a = 0;
        if (lane < num_rows) {
            const bool ok = (is_valid_ptr == nullptr) || (is_valid_ptr[lane] != 0);
            const int re  = ok ? decodeRowEnd(seqLens, lane, next_n, static_cast<int>(stride0)) : 0;
            a = (re < kTopK) ? re : kTopK;
        }
        int32_t pa = a;
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            const int32_t t = __shfl_up(pa, d, 64);
            if (lane >= d) pa += t;
        }
        if (lane == 0) indptr[0] = 0;
        if (lane < num_rows) {
            lens[lane]       = a;
            indptr[lane + 1] = pa;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void mla_topk512_split_hist_kernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ seqLens,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ lens,
    int32_t*       __restrict__ ragged,
    int32_t*       __restrict__ g_hist,
    int64_t stride0, int64_t bt_stride,
    int32_t block_size, int32_t next_n, int32_t num_ctas
) {
    const int row    = int(blockIdx.x);
    const int cta_id = int(blockIdx.y);
    const int tid    = int(threadIdx.x);
    const int lane   = tid & 63;

    const int32_t rlen = lens[row];
    if (rlen <= 0) return;

    const int32_t req  = token_to_req_ptr[row];
    const bool bad_req = (req < 0 || bt_stride <= 0 || block_size <= 0 || block_table_ptr == nullptr);
    if (bad_req) {
        if (cta_id == 0) {
            int32_t* out_row = ragged + indptr[row];
            for (int i = tid; i < rlen; i += 256) out_row[i] = -1;
        }
        return;
    }

    const int32_t rowEnd = decodeRowEnd(seqLens, row, next_n, static_cast<int>(stride0));
    if (rowEnd <= kTopK) {
        if (cta_id == 0) {
            int32_t* out_row      = ragged + indptr[row];
            const int32_t* bt_row = block_table_ptr + int64_t(req) * bt_stride;
            const bool pow2       = ((block_size & (block_size - 1)) == 0);
            const int bs_shift    = pow2 ? (__ffs(block_size) - 1) : 0;
            const int bs_mask     = block_size - 1;
            for (int i = tid; i < rlen; i += 256) {
                out_row[i] = pack_logical_slot(i, bt_row, bt_stride, block_size, pow2, bs_shift, bs_mask);
            }
        }
        return;
    }

    __shared__ int32_t s_hist[kNumBins];
    uint4* sh4 = reinterpret_cast<uint4*>(s_hist);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    sh4[tid]       = z4;
    sh4[tid + 256] = z4;
    __syncthreads();

    const float* row_ptr = logits + int64_t(row) * stride0;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
    int32_t bin2047_cnt  = 0;

    if (aligned16) {
        const int32_t vec_n         = rowEnd >> 2;
        const int32_t vec_n_aligned = (vec_n + 255) & ~255;
        const float4* row_f4        = reinterpret_cast<const float4*>(row_ptr);
        const int32_t stride_v      = num_ctas * 256;
        for (int32_t vbase = cta_id * 256; vbase < vec_n_aligned; vbase += stride_v) {
            const int32_t vi = vbase + tid;
            const bool in_b  = (vi < vec_n);
            const float4 v   = in_b ? row_f4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int b0     = in_b ? signedBin(floatKey(v.x)) : (kNumBins - 1);
            const int b1     = in_b ? signedBin(floatKey(v.y)) : (kNumBins - 1);
            const int b2     = in_b ? signedBin(floatKey(v.z)) : (kNumBins - 1);
            const int b3     = in_b ? signedBin(floatKey(v.w)) : (kNumBins - 1);
            if (in_b) {
                bin2047_cnt += (b0 == kNumBins - 1) ? 1 : 0;
                bin2047_cnt += (b1 == kNumBins - 1) ? 1 : 0;
                bin2047_cnt += (b2 == kNumBins - 1) ? 1 : 0;
                bin2047_cnt += (b3 == kNumBins - 1) ? 1 : 0;
            }
            addToBinMostlyEqual(s_hist, b0, in_b && (b0 != kNumBins - 1));
            addToBinMostlyEqual(s_hist, b1, in_b && (b1 != kNumBins - 1));
            addToBinMostlyEqual(s_hist, b2, in_b && (b2 != kNumBins - 1));
            addToBinMostlyEqual(s_hist, b3, in_b && (b3 != kNumBins - 1));
        }
        if (cta_id == 0 && tid < 3) {
            const int32_t ti = (vec_n << 2) + tid;
            if (ti < rowEnd) {
                const int bt = signedBin(floatKey(row_ptr[ti]));
                if (bt == kNumBins - 1) ++bin2047_cnt;
                else atomicAdd(&s_hist[bt], 1);
            }
        }
    } else {
        const int32_t row_aligned = (rowEnd + 255) & ~255;
        const int32_t stride_s    = num_ctas * 256;
        for (int32_t base = cta_id * 256; base < row_aligned; base += stride_s) {
            const int32_t i = base + tid;
            const bool in_b = (i < rowEnd);
            const int b     = in_b ? signedBin(floatKey(row_ptr[i])) : (kNumBins - 1);
            if (in_b && b == kNumBins - 1) ++bin2047_cnt;
            addToBinMostlyEqual(s_hist, b, in_b && (b != kNumBins - 1));
        }
    }

    const int32_t w2047 = wave64_sum_i32(bin2047_cnt);
    if (lane == 0 && w2047 > 0) atomicAdd(&s_hist[kNumBins - 1], w2047);
    __syncthreads();

    int32_t* gh = g_hist + int64_t(row) * kNumBins;
    for (int b = tid; b < kNumBins; b += 256) {
        const int32_t c = s_hist[b];
        if (c > 0) atomicAdd(&gh[b], c);
    }
}

__global__ __launch_bounds__(kNumThreads, 1)
void mla_topk512_split_cut_kernel(
    const int32_t* __restrict__ seqLens,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ lens,
    const int32_t* __restrict__ g_hist,
    MlaSplitMeta*  __restrict__ g_meta,
    int64_t stride0, int64_t bt_stride,
    int32_t block_size, int32_t next_n
) {
    const int row  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int32_t rlen   = lens[row];
    const int32_t req    = token_to_req_ptr[row];
    const bool bad_req   = (req < 0 || bt_stride <= 0 || block_size <= 0 || block_table_ptr == nullptr);
    const int32_t rowEnd = decodeRowEnd(seqLens, row, next_n, static_cast<int>(stride0));
    if (rlen <= 0 || rowEnd <= kTopK || bad_req) {
        if (tid == 0) g_meta[row] = MlaSplitMeta{};
        return;
    }

    __shared__ int32_t s_wave_sum[16];
    const int32_t* gh    = g_hist + int64_t(row) * kNumBins;
    const int32_t first  = gh[2 * tid];
    const int32_t second = gh[2 * tid + 1];
    const int32_t sum    = first + second;
    int32_t inc = sum;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int32_t x = __shfl_up(inc, d, 64);
        if (lane >= d) inc += x;
    }
    if (lane == 63) s_wave_sum[wave] = inc;
    __syncthreads();
    int32_t before = 0;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        if (w < wave) before += s_wave_sum[w];
    }
    const int32_t excl = before + inc - sum;
    const int32_t incl = before + inc;
    if (excl < rlen && incl >= rlen) {
        MlaSplitMeta m{};
        if (excl + first >= rlen) {
            m.cut_bin    = 2 * tid;
            m.above_cnt  = excl;
            m.cut_needed = rlen - excl;
            m.in_bin_cnt = first;
        } else {
            m.cut_bin    = 2 * tid + 1;
            m.above_cnt  = excl + first;
            m.cut_needed = rlen - (excl + first);
            m.in_bin_cnt = second;
        }
        m.emit_cnt = 0;
        m.cand_cnt = 0;
        m.overflow = (m.in_bin_cnt > kSplitMaxCand) ? 1 : 0;
        m.row_end  = rowEnd;
        g_meta[row] = m;
    }
}

__global__ __launch_bounds__(256, 4)
void mla_topk512_split_compact_kernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ lens,
    MlaSplitMeta*  __restrict__ g_meta,
    uint32_t*      __restrict__ g_cand_key,
    int32_t*       __restrict__ g_cand_idx,
    int32_t*       __restrict__ ragged,
    int64_t stride0, int64_t bt_stride,
    int32_t block_size, int32_t num_ctas
) {
    const int row    = int(blockIdx.x);
    const int cta_id = int(blockIdx.y);
    const int tid    = int(threadIdx.x);
    const int lane   = tid & 63;

    const MlaSplitMeta meta = g_meta[row];
    const int32_t rlen      = lens[row];
    if (rlen <= 0 || meta.row_end <= kTopK) return;

    const bool take_all   = (meta.in_bin_cnt == meta.cut_needed);
    const bool do_compact = (!take_all && meta.overflow == 0);
    if (meta.above_cnt == 0 && !do_compact && !take_all) return;

    uint32_t cut_lo = 0u, cut_hi = 0u;
    signedBinKeys(meta.cut_bin, &cut_lo, &cut_hi);

    const int32_t req     = token_to_req_ptr[row];
    const int32_t* bt_row = block_table_ptr + int64_t(req) * bt_stride;
    const bool pow2       = ((block_size & (block_size - 1)) == 0);
    const int bs_shift    = pow2 ? (__ffs(block_size) - 1) : 0;
    const int bs_mask     = block_size - 1;

    int32_t*  out_row = ragged + indptr[row];
    uint32_t* ck_row  = g_cand_key + int64_t(row) * kSplitMaxCand;
    int32_t*  ci_row  = g_cand_idx + int64_t(row) * kSplitMaxCand;
    int32_t*  p_emit  = &g_meta[row].emit_cnt;
    int32_t*  p_cand  = &g_meta[row].cand_cnt;

    auto process_elem = [&](bool in_b, uint32_t key, int32_t loc) {
        const bool is_emit = in_b && (take_all ? (key >= cut_lo) : (key > cut_hi));
        const bool is_cand = do_compact && in_b && (key >= cut_lo && key <= cut_hi);

        const uint64_t amask = __ballot(is_emit);
        if (amask != 0ULL) {
            const int acnt = static_cast<int>(__popcll(amask));
            int32_t base = 0;
            if (lane == 0) base = atomicAdd(p_emit, acnt);
            base = __shfl(base, 0, 64);
            if (is_emit) {
                const int32_t slot = base + static_cast<int32_t>(__popcll(amask & ((1ULL << lane) - 1ULL)));
                if (slot < rlen) {
                    out_row[slot] = pack_logical_slot(loc, bt_row, bt_stride, block_size, pow2, bs_shift, bs_mask);
                }
            }
        }
        if (do_compact) {
            const uint64_t cmask = __ballot(is_cand);
            if (cmask != 0ULL) {
                const int ccnt = static_cast<int>(__popcll(cmask));
                int32_t base = 0;
                if (lane == 0) base = atomicAdd(p_cand, ccnt);
                base = __shfl(base, 0, 64);
                if (is_cand) {
                    const int32_t cslot = base + static_cast<int32_t>(__popcll(cmask & ((1ULL << lane) - 1ULL)));
                    if (cslot < kSplitMaxCand) {
                        ck_row[cslot] = key;
                        ci_row[cslot] = loc;
                    }
                }
            }
        }
    };

    const int32_t rowEnd = meta.row_end;
    const float* row_ptr = logits + int64_t(row) * stride0;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);

    if (aligned16) {
        const int32_t vec_n         = rowEnd >> 2;
        const int32_t vec_n_aligned = (vec_n + 255) & ~255;
        const float4* row_f4        = reinterpret_cast<const float4*>(row_ptr);
        const int32_t stride_v      = num_ctas * 256;
        for (int32_t vbase = cta_id * 256; vbase < vec_n_aligned; vbase += stride_v) {
            const int32_t vi     = vbase + tid;
            const bool in_b      = (vi < vec_n);
            const float4 v       = in_b ? row_f4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int32_t base_i = vi << 2;
            process_elem(in_b, in_b ? floatKey(v.x) : 0u, base_i + 0);
            process_elem(in_b, in_b ? floatKey(v.y) : 0u, base_i + 1);
            process_elem(in_b, in_b ? floatKey(v.z) : 0u, base_i + 2);
            process_elem(in_b, in_b ? floatKey(v.w) : 0u, base_i + 3);
        }
        if (cta_id == 0 && (tid >> 6) == 0) {
            const int32_t ti = (vec_n << 2) + lane;
            const bool in_b  = (lane < 3) && (ti < rowEnd);
            process_elem(in_b, in_b ? floatKey(row_ptr[ti]) : 0u, ti);
        }
    } else {
        const int32_t row_aligned = (rowEnd + 255) & ~255;
        const int32_t stride_s    = num_ctas * 256;
        for (int32_t base = cta_id * 256; base < row_aligned; base += stride_s) {
            const int32_t i = base + tid;
            const bool in_b = (i < rowEnd);
            process_elem(in_b, in_b ? floatKey(row_ptr[i]) : 0u, i);
        }
    }
}

__global__ __launch_bounds__(kNumThreads, 1)
void mla_topk512_split_finish_kernel(
    const float*        __restrict__ logits,
    const int32_t*      __restrict__ token_to_req_ptr,
    const int32_t*      __restrict__ block_table_ptr,
    const int32_t*      __restrict__ indptr,
    const int32_t*      __restrict__ lens,
    const MlaSplitMeta* __restrict__ g_meta,
    const uint32_t*     __restrict__ g_cand_key,
    const int32_t*      __restrict__ g_cand_idx,
    int32_t*            __restrict__ ragged,
    int64_t stride0, int64_t bt_stride,
    int32_t block_size
) {
    const int row  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const MlaSplitMeta meta = g_meta[row];
    const int32_t rlen      = lens[row];
    if (rlen <= 0 || meta.row_end <= kTopK || meta.cut_needed <= 0 ||
        meta.in_bin_cnt == meta.cut_needed) {
        return;
    }

    const int32_t req     = token_to_req_ptr[row];
    const int32_t* bt_row = block_table_ptr + int64_t(req) * bt_stride;
    const bool pow2       = ((block_size & (block_size - 1)) == 0);
    const int bs_shift    = pow2 ? (__ffs(block_size) - 1) : 0;
    const int bs_mask     = block_size - 1;

    int32_t*        out_row = ragged + indptr[row];
    const uint32_t* ck_row  = g_cand_key + int64_t(row) * kSplitMaxCand;
    const int32_t*  ci_row  = g_cand_idx + int64_t(row) * kSplitMaxCand;
    const float*    row_ptr = logits + int64_t(row) * stride0;

    __shared__ SelectSmem s;
    __shared__ int32_t s_emitted;
    if (tid == 0) s_emitted = meta.above_cnt;
    __syncthreads();

    auto emit_wave = [&](bool hit, int32_t loc) {
        const uint64_t mask = __ballot(hit);
        if (mask != 0ULL) {
            const int wcnt = static_cast<int>(__popcll(mask));
            int32_t base = 0;
            if (lane == 0) base = atomicAdd(&s_emitted, wcnt);
            base = __shfl(base, 0, 64);
            if (hit) {
                const int32_t slot = base + static_cast<int32_t>(__popcll(mask & ((1ULL << lane) - 1ULL)));
                if (slot < rlen) {
                    out_row[slot] = pack_logical_slot(loc, bt_row, bt_stride, block_size, pow2, bs_shift, bs_mask);
                }
            }
        }
    };

    const bool use_compacted = (meta.overflow == 0);
    const int32_t N          = use_compacted ? meta.cand_cnt : meta.row_end;
    const int32_t N_aligned  = (N + kNumThreads - 1) & ~(kNumThreads - 1);

    uint32_t lo = 0u, hi = 0u;
    signedBinKeys(meta.cut_bin, &lo, &hi);
    int32_t needed = meta.cut_needed;

    while (hi > lo && needed > 0) {
        const uint32_t span = hi - lo;
        const int32_t bits  = 32 - __clz(static_cast<int>(span));
        const int32_t shift = (bits > 11) ? (bits - 11) : 0;

        reinterpret_cast<uint2*>(s.hist)[tid] = make_uint2(0u, 0u);
        __syncthreads();

        for (int32_t base = 0; base < N_aligned; base += kNumThreads) {
            const int32_t i = base + tid;
            const bool in_b = (i < N);
            const uint32_t k = in_b ? (use_compacted ? ck_row[i] : floatKey(row_ptr[i])) : 0u;
            const bool in_r  = in_b && (k >= lo && k <= hi);
            const int bin    = in_r ? static_cast<int>((hi - k) >> shift) : 0;
            addToBinMostlyEqual(s.hist, bin, in_r);
        }
        __syncthreads();

        findCutBin(s, needed, 0);
        const int32_t cbin     = s.bin;
        const int32_t above    = s.above;
        const bool    take_all = (s.inBin == (needed - above));
        const uint32_t new_hi  = hi - (static_cast<uint32_t>(cbin) << shift);
        const uint32_t step_m1 = (shift == 0) ? 0u : ((1u << shift) - 1u);
        uint32_t new_lo        = (new_hi > step_m1) ? (new_hi - step_m1) : 0u;
        if (new_lo < lo) new_lo = lo;

        if (above > 0 || take_all) {
            for (int32_t base = 0; base < N_aligned; base += kNumThreads) {
                const int32_t i = base + tid;
                bool hit    = false;
                int32_t loc = -1;
                if (i < N) {
                    const uint32_t k = use_compacted ? ck_row[i] : floatKey(row_ptr[i]);
                    hit = (k >= lo && k <= hi) && (take_all ? (k >= new_lo) : (k > new_hi));
                    loc = use_compacted ? ci_row[i] : i;
                }
                emit_wave(hit, loc);
            }
            __syncthreads();
        }
        if (take_all) return;
        needed -= above;
        lo = new_lo;
        hi = new_hi;
    }

    if (needed > 0) {
        if (use_compacted) {
            int32_t tie_cnt = 0;
            for (int32_t i = tid; i < N; i += kNumThreads) {
                if (ck_row[i] == lo) ++tie_cnt;
            }
            tie_cnt = wave64_sum_i32(tie_cnt);
            if (lane == 0) s.waveSum[wave] = tie_cnt;
            __syncthreads();
            int32_t total_ties = 0;
            #pragma unroll
            for (int w = 0; w < 16; ++w) total_ties += s.waveSum[w];
            __syncthreads();
            if (total_ties <= needed) {
                for (int32_t base = 0; base < N_aligned; base += kNumThreads) {
                    const int32_t i = base + tid;
                    const bool hit  = (i < N) && (ck_row[i] == lo);
                    emit_wave(hit, (i < N) ? ci_row[i] : -1);
                }
                return;
            }
        }
        // Deterministic smallest-index tie breaking across [0, meta.row_end)
        int32_t cur_emit = s_emitted;
        for (int32_t base = 0; base < meta.row_end && needed > 0; base += kNumThreads) {
            const int32_t i   = base + tid;
            const bool hit    = (i < meta.row_end) && (floatKey(row_ptr[i]) == lo);
            const uint64_t bm = __ballot(hit);
            if (lane == 0) s.waveSum[wave] = static_cast<int32_t>(__popcll(bm));
            __syncthreads();
            int32_t bw = 0, blk_tot = 0;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                if (w < wave) bw += s.waveSum[w];
                blk_tot += s.waveSum[w];
            }
            const int32_t my_rank = bw + static_cast<int32_t>(__popcll(bm & ((1ULL << lane) - 1ULL)));
            if (hit && my_rank < needed && (cur_emit + my_rank) < rlen) {
                out_row[cur_emit + my_rank] = pack_logical_slot(i, bt_row, bt_stride, block_size, pow2, bs_shift, bs_mask);
            }
            __syncthreads();
            const int32_t take = (blk_tot < needed) ? blk_tot : needed;
            cur_emit += take;
            needed   -= take;
        }
    }
}

// --- Candidate-Blocks-2048 Multi-CTA Split-K Kernels ---
__global__ __launch_bounds__(256, 4)
void mla_cand_split_prep_kernel(
    int32_t*      __restrict__ g_hist,
    MlaSplitMeta* __restrict__ g_meta
) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    uint4* gh4 = reinterpret_cast<uint4*>(g_hist + int64_t(row) * kNumBins);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    gh4[tid]       = z4;
    gh4[tid + 256] = z4;
    if (tid == 0) g_meta[row] = MlaSplitMeta{};
}

__global__ __launch_bounds__(256, 4)
void mla_cand_split_score_hist_kernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ seqLens,
    int32_t*       __restrict__ outBlocks,
    int32_t*       __restrict__ g_hist,
    uint32_t*      __restrict__ g_blk_keys,
    int64_t stride0, int32_t next_n, int32_t blockSize, int32_t topkBlocks, int32_t num_ctas
) {
    const int row    = int(blockIdx.x);
    const int cta_id = int(blockIdx.y);
    const int tid    = int(threadIdx.x);
    const int lane   = tid & 63;

    const int32_t liveEnd    = decodeRowEnd(seqLens, row, next_n, static_cast<int>(stride0));
    const int32_t liveBlocks = (liveEnd + blockSize - 1) / blockSize;
    const int32_t newest     = (liveEnd > 0) ? ((liveEnd - 1) / blockSize) : -1;
    const float*  row_ptr    = logits + int64_t(row) * stride0;
    int32_t*      out_row    = outBlocks + int64_t(row) * topkBlocks;
    const bool    vec8       = (blockSize == 8) && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);

    if (liveBlocks <= topkBlocks) {
        const int32_t stride_b = num_ctas * 256;
        for (int32_t b = cta_id * 256 + tid; b < topkBlocks; b += stride_b) {
            if (b < liveBlocks) {
                const float v = scoreOneBlock(row_ptr, b, liveEnd, blockSize, newest, vec8);
                out_row[b] = (v == -INFINITY) ? -1 : b;
            } else {
                out_row[b] = -1;
            }
        }
        return;
    }

    __shared__ int32_t s_hist[kNumBins];
    uint4* sh4 = reinterpret_cast<uint4*>(s_hist);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    sh4[tid]       = z4;
    sh4[tid + 256] = z4;
    __syncthreads();

    const bool use_blk_cache = (liveBlocks <= kSplitMaxCachedBlks);
    uint32_t* bk_row = g_blk_keys + int64_t(row) * kSplitMaxCachedBlks;

    const int32_t live_aligned = (liveBlocks + 255) & ~255;
    const int32_t stride_b     = num_ctas * 256;
    int32_t bin2047_cnt        = 0;

    for (int32_t base = cta_id * 256; base < live_aligned; base += stride_b) {
        const int32_t b = base + tid;
        const bool in_b = (b < liveBlocks);
        int bin = kNumBins - 1;
        if (in_b) {
            const float v      = scoreOneBlock(row_ptr, b, liveEnd, blockSize, newest, vec8);
            const uint32_t key = floatKey(v);
            if (use_blk_cache) bk_row[b] = key;
            bin = signedBin(key);
            if (bin == kNumBins - 1) ++bin2047_cnt;
        }
        addToBinMostlyEqual(s_hist, bin, in_b && (bin != kNumBins - 1));
    }

    const int32_t w2047 = wave64_sum_i32(bin2047_cnt);
    if (lane == 0 && w2047 > 0) atomicAdd(&s_hist[kNumBins - 1], w2047);
    __syncthreads();

    int32_t* gh = g_hist + int64_t(row) * kNumBins;
    for (int b = tid; b < kNumBins; b += 256) {
        const int32_t c = s_hist[b];
        if (c > 0) atomicAdd(&gh[b], c);
    }
}

__global__ __launch_bounds__(kNumThreads, 1)
void mla_cand_split_cut_kernel(
    const int32_t* __restrict__ seqLens,
    const int32_t* __restrict__ g_hist,
    MlaSplitMeta*  __restrict__ g_meta,
    int64_t stride0, int32_t next_n, int32_t blockSize, int32_t topkBlocks
) {
    const int row  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int32_t liveEnd    = decodeRowEnd(seqLens, row, next_n, static_cast<int>(stride0));
    const int32_t liveBlocks = (liveEnd + blockSize - 1) / blockSize;
    if (liveBlocks <= topkBlocks) {
        if (tid == 0) g_meta[row] = MlaSplitMeta{};
        return;
    }

    __shared__ int32_t s_wave_sum[16];
    const int32_t* gh    = g_hist + int64_t(row) * kNumBins;
    const int32_t first  = gh[2 * tid];
    const int32_t second = gh[2 * tid + 1];
    const int32_t sum    = first + second;
    int32_t inc = sum;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        const int32_t x = __shfl_up(inc, d, 64);
        if (lane >= d) inc += x;
    }
    if (lane == 63) s_wave_sum[wave] = inc;
    __syncthreads();
    int32_t before = 0;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        if (w < wave) before += s_wave_sum[w];
    }
    const int32_t excl = before + inc - sum;
    const int32_t incl = before + inc;
    if (excl < topkBlocks && incl >= topkBlocks) {
        MlaSplitMeta m{};
        if (excl + first >= topkBlocks) {
            m.cut_bin    = 2 * tid;
            m.above_cnt  = excl;
            m.cut_needed = topkBlocks - excl;
            m.in_bin_cnt = first;
        } else {
            m.cut_bin    = 2 * tid + 1;
            m.above_cnt  = excl + first;
            m.cut_needed = topkBlocks - (excl + first);
            m.in_bin_cnt = second;
        }
        m.emit_cnt = 0;
        m.cand_cnt = 0;
        m.overflow = (m.in_bin_cnt > kSplitMaxCand) ? 1 : 0;
        m.row_end  = liveBlocks;
        g_meta[row] = m;
    }
}

__global__ __launch_bounds__(256, 4)
void mla_cand_split_compact_kernel(
    const float*    __restrict__ logits,
    const int32_t*  __restrict__ seqLens,
    MlaSplitMeta*   __restrict__ g_meta,
    const uint32_t* __restrict__ g_blk_keys,
    uint32_t*       __restrict__ g_cand_key,
    int32_t*        __restrict__ g_cand_idx,
    int32_t*        __restrict__ outBlocks,
    int64_t stride0, int32_t next_n, int32_t blockSize, int32_t topkBlocks, int32_t num_ctas
) {
    const int row    = int(blockIdx.x);
    const int cta_id = int(blockIdx.y);
    const int tid    = int(threadIdx.x);
    const int lane   = tid & 63;

    const MlaSplitMeta meta = g_meta[row];
    const int32_t liveBlocks = meta.row_end;
    if (liveBlocks <= topkBlocks) return;

    const bool take_all   = (meta.in_bin_cnt == meta.cut_needed);
    const bool do_compact = (!take_all && meta.overflow == 0);
    if (meta.above_cnt == 0 && !do_compact && !take_all) return;

    uint32_t cut_lo = 0u, cut_hi = 0u;
    signedBinKeys(meta.cut_bin, &cut_lo, &cut_hi);

    int32_t*  out_row = outBlocks + int64_t(row) * topkBlocks;
    uint32_t* ck_row  = g_cand_key + int64_t(row) * kSplitMaxCand;
    int32_t*  ci_row  = g_cand_idx + int64_t(row) * kSplitMaxCand;
    int32_t*  p_emit  = &g_meta[row].emit_cnt;
    int32_t*  p_cand  = &g_meta[row].cand_cnt;

    auto process_blk = [&](bool in_b, uint32_t key, int32_t b) {
        const bool is_emit = in_b && (take_all ? (key >= cut_lo) : (key > cut_hi));
        const bool is_cand = do_compact && in_b && (key >= cut_lo && key <= cut_hi);

        const uint64_t amask = __ballot(is_emit);
        if (amask != 0ULL) {
            const int acnt = static_cast<int>(__popcll(amask));
            int32_t base = 0;
            if (lane == 0) base = atomicAdd(p_emit, acnt);
            base = __shfl(base, 0, 64);
            if (is_emit) {
                const int32_t slot = base + static_cast<int32_t>(__popcll(amask & ((1ULL << lane) - 1ULL)));
                if (slot < topkBlocks) out_row[slot] = (key == kNegInfKey) ? -1 : b;
            }
        }
        if (do_compact) {
            const uint64_t cmask = __ballot(is_cand);
            if (cmask != 0ULL) {
                const int ccnt = static_cast<int>(__popcll(cmask));
                int32_t base = 0;
                if (lane == 0) base = atomicAdd(p_cand, ccnt);
                base = __shfl(base, 0, 64);
                if (is_cand) {
                    const int32_t cslot = base + static_cast<int32_t>(__popcll(cmask & ((1ULL << lane) - 1ULL)));
                    if (cslot < kSplitMaxCand) {
                        ck_row[cslot] = key;
                        ci_row[cslot] = b;
                    }
                }
            }
        }
    };

    if (liveBlocks <= kSplitMaxCachedBlks) {
        const uint32_t* bk_row = g_blk_keys + int64_t(row) * kSplitMaxCachedBlks;
        const uint4* bk4       = reinterpret_cast<const uint4*>(bk_row);
        const int32_t vec_n    = liveBlocks >> 2;
        const int32_t vec_al   = (vec_n + 255) & ~255;
        const int32_t stride_v = num_ctas * 256;
        for (int32_t vbase = cta_id * 256; vbase < vec_al; vbase += stride_v) {
            const int32_t vi     = vbase + tid;
            const bool in_b      = (vi < vec_n);
            const uint4 v        = in_b ? bk4[vi] : make_uint4(0u, 0u, 0u, 0u);
            const int32_t base_b = vi << 2;
            process_blk(in_b, v.x, base_b + 0);
            process_blk(in_b, v.y, base_b + 1);
            process_blk(in_b, v.z, base_b + 2);
            process_blk(in_b, v.w, base_b + 3);
        }
        if (cta_id == 0 && (tid >> 6) == 0) {
            const int32_t tb = (vec_n << 2) + lane;
            const bool in_b  = (lane < 3) && (tb < liveBlocks);
            process_blk(in_b, in_b ? bk_row[tb] : 0u, tb);
        }
    } else {
        const int32_t liveEnd = decodeRowEnd(seqLens, row, next_n, static_cast<int>(stride0));
        const int32_t newest  = (liveEnd > 0) ? ((liveEnd - 1) / blockSize) : -1;
        const float* row_ptr  = logits + int64_t(row) * stride0;
        const bool vec8       = (blockSize == 8) && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
        const int32_t live_al = (liveBlocks + 255) & ~255;
        const int32_t stride_b = num_ctas * 256;
        for (int32_t base = cta_id * 256; base < live_al; base += stride_b) {
            const int32_t b = base + tid;
            const bool in_b = (b < liveBlocks);
            const uint32_t k = in_b ? floatKey(scoreOneBlock(row_ptr, b, liveEnd, blockSize, newest, vec8)) : 0u;
            process_blk(in_b, k, b);
        }
    }
}

__global__ __launch_bounds__(kNumThreads, 1)
void mla_cand_split_finish_kernel(
    const float*        __restrict__ logits,
    const int32_t*      __restrict__ seqLens,
    const MlaSplitMeta* __restrict__ g_meta,
    const uint32_t*     __restrict__ g_blk_keys,
    const uint32_t*     __restrict__ g_cand_key,
    const int32_t*      __restrict__ g_cand_idx,
    int32_t*            __restrict__ outBlocks,
    int64_t stride0, int32_t next_n, int32_t blockSize, int32_t topkBlocks
) {
    const int row  = int(blockIdx.x);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const MlaSplitMeta meta  = g_meta[row];
    const int32_t liveBlocks = meta.row_end;
    if (liveBlocks <= topkBlocks || meta.cut_needed <= 0 ||
        meta.in_bin_cnt == meta.cut_needed) {
        return;
    }

    int32_t*        out_row = outBlocks + int64_t(row) * topkBlocks;
    const uint32_t* bk_row  = g_blk_keys + int64_t(row) * kSplitMaxCachedBlks;
    const uint32_t* ck_row  = g_cand_key + int64_t(row) * kSplitMaxCand;
    const int32_t*  ci_row  = g_cand_idx + int64_t(row) * kSplitMaxCand;
    const float*    row_ptr = logits + int64_t(row) * stride0;
    const int32_t   liveEnd = decodeRowEnd(seqLens, row, next_n, static_cast<int>(stride0));
    const int32_t   newest  = (liveEnd > 0) ? ((liveEnd - 1) / blockSize) : -1;
    const bool      vec8    = (blockSize == 8) && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
    const bool      use_bk  = (liveBlocks <= kSplitMaxCachedBlks);

    __shared__ SelectSmem s;
    __shared__ int32_t s_emitted;
    if (tid == 0) s_emitted = meta.above_cnt;
    __syncthreads();

    auto key_of_blk = [&](int32_t b) -> uint32_t {
        return use_bk ? bk_row[b] : floatKey(scoreOneBlock(row_ptr, b, liveEnd, blockSize, newest, vec8));
    };

    auto emit_wave = [&](bool hit, uint32_t key, int32_t b) {
        const uint64_t mask = __ballot(hit);
        if (mask != 0ULL) {
            const int wcnt = static_cast<int>(__popcll(mask));
            int32_t base = 0;
            if (lane == 0) base = atomicAdd(&s_emitted, wcnt);
            base = __shfl(base, 0, 64);
            if (hit) {
                const int32_t slot = base + static_cast<int32_t>(__popcll(mask & ((1ULL << lane) - 1ULL)));
                if (slot < topkBlocks) out_row[slot] = (key == kNegInfKey) ? -1 : b;
            }
        }
    };

    const bool use_compacted = (meta.overflow == 0);
    const int32_t N          = use_compacted ? meta.cand_cnt : liveBlocks;
    const int32_t N_aligned  = (N + kNumThreads - 1) & ~(kNumThreads - 1);

    uint32_t lo = 0u, hi = 0u;
    signedBinKeys(meta.cut_bin, &lo, &hi);
    int32_t needed = meta.cut_needed;

    while (hi > lo && needed > 0) {
        const uint32_t span = hi - lo;
        const int32_t bits  = 32 - __clz(static_cast<int>(span));
        const int32_t shift = (bits > 11) ? (bits - 11) : 0;

        reinterpret_cast<uint2*>(s.hist)[tid] = make_uint2(0u, 0u);
        __syncthreads();

        for (int32_t base = 0; base < N_aligned; base += kNumThreads) {
            const int32_t i  = base + tid;
            const bool in_b  = (i < N);
            const uint32_t k = in_b ? (use_compacted ? ck_row[i] : key_of_blk(i)) : 0u;
            const bool in_r  = in_b && (k >= lo && k <= hi);
            const int bin    = in_r ? static_cast<int>((hi - k) >> shift) : 0;
            addToBinMostlyEqual(s.hist, bin, in_r);
        }
        __syncthreads();

        findCutBin(s, needed, 0);
        const int32_t cbin     = s.bin;
        const int32_t above    = s.above;
        const bool    take_all = (s.inBin == (needed - above));
        const uint32_t new_hi  = hi - (static_cast<uint32_t>(cbin) << shift);
        const uint32_t step_m1 = (shift == 0) ? 0u : ((1u << shift) - 1u);
        uint32_t new_lo        = (new_hi > step_m1) ? (new_hi - step_m1) : 0u;
        if (new_lo < lo) new_lo = lo;

        if (above > 0 || take_all) {
            for (int32_t base = 0; base < N_aligned; base += kNumThreads) {
                const int32_t i = base + tid;
                bool hit     = false;
                uint32_t k   = 0u;
                int32_t bid  = -1;
                if (i < N) {
                    k   = use_compacted ? ck_row[i] : key_of_blk(i);
                    hit = (k >= lo && k <= hi) && (take_all ? (k >= new_lo) : (k > new_hi));
                    bid = use_compacted ? ci_row[i] : i;
                }
                emit_wave(hit, k, bid);
            }
            __syncthreads();
        }
        if (take_all) return;
        needed -= above;
        lo = new_lo;
        hi = new_hi;
    }

    if (needed > 0) {
        if (use_compacted) {
            int32_t tie_cnt = 0;
            for (int32_t i = tid; i < N; i += kNumThreads) {
                if (ck_row[i] == lo) ++tie_cnt;
            }
            tie_cnt = wave64_sum_i32(tie_cnt);
            if (lane == 0) s.waveSum[wave] = tie_cnt;
            __syncthreads();
            int32_t total_ties = 0;
            #pragma unroll
            for (int w = 0; w < 16; ++w) total_ties += s.waveSum[w];
            __syncthreads();
            if (total_ties <= needed) {
                for (int32_t base = 0; base < N_aligned; base += kNumThreads) {
                    const int32_t i = base + tid;
                    const bool hit  = (i < N) && (ck_row[i] == lo);
                    emit_wave(hit, lo, (i < N) ? ci_row[i] : -1);
                }
                return;
            }
        }
        // Deterministic smallest-block-index tie breaking across [0, liveBlocks)
        int32_t cur_emit = s_emitted;
        const bool is_neg_inf_tie = (lo == kNegInfKey);
        for (int32_t base = 0; base < liveBlocks && needed > 0; base += kNumThreads) {
            const int32_t b   = base + tid;
            const bool hit    = (b < liveBlocks) && (key_of_blk(b) == lo);
            const uint64_t bm = __ballot(hit);
            if (lane == 0) s.waveSum[wave] = static_cast<int32_t>(__popcll(bm));
            __syncthreads();
            int32_t bw = 0, blk_tot = 0;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                if (w < wave) bw += s.waveSum[w];
                blk_tot += s.waveSum[w];
            }
            const int32_t my_rank = bw + static_cast<int32_t>(__popcll(bm & ((1ULL << lane) - 1ULL)));
            if (hit && my_rank < needed && (cur_emit + my_rank) < topkBlocks) {
                out_row[cur_emit + my_rank] = is_neg_inf_tie ? -1 : b;
            }
            __syncthreads();
            const int32_t take = (blk_tot < needed) ? blk_tot : needed;
            cur_emit += take;
            needed   -= take;
        }
    }
}

// ============================================================================
// 7. Dense TopK Pack (Fast <=128 rows 1-launch + General >128 rows 2-launch)
// ============================================================================
__global__ __launch_bounds__(64)
void dense_topk_pack_fast_kernel(
    int32_t*       __restrict__ ragged,
    int32_t*       __restrict__ indptr,
    int32_t*       __restrict__ lens,
    const int64_t* __restrict__ positions,
    const uint8_t* __restrict__ is_valid_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ block_table_ptr,
    int64_t bt_stride, int32_t block_size, int32_t ratio,
    int32_t num_tokens, int32_t topk
) {
    const int row  = int(blockIdx.x);
    const int lane = int(threadIdx.x);

    auto calc_len = [&](int r) -> int {
        if (r >= num_tokens) return 0;
        const bool ok     = (is_valid_ptr == nullptr) || (is_valid_ptr[r] != 0);
        const int64_t pos = positions[r];
        if (!ok || pos < 0) return 0;
        const int32_t rl = (ratio == 2) ? int32_t((pos + 1) >> 1) : int32_t(pos + 1);
        return (rl > topk) ? topk : rl;
    };

    const int a = calc_len(lane);
    const int b = (num_tokens > 64) ? calc_len(lane + 64) : 0;
    int pa = a, pb = b;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        int ta = __shfl_up(pa, d);
        int tb = __shfl_up(pb, d);
        if (lane >= d) { pa += ta; pb += tb; }
    }
    const int sum_lo = __shfl(pa, 63);
    if (row == 0) {
        if (lane == 0) indptr[0] = 0;
        if (lane < num_tokens) { lens[lane] = a; indptr[lane + 1] = pa; }
        if (lane + 64 < num_tokens) { lens[lane + 64] = b; indptr[lane + 65] = sum_lo + pb; }
    }

    const int rlen = (row < 64) ? __shfl(a, row) : __shfl(b, row - 64);
    if (rlen <= 0) return;
    const int out_base    = (row < 64) ? __shfl(pa - a, row) : (sum_lo + __shfl(pb - b, row - 64));
    const int32_t req     = token_to_req_ptr[row];
    if (req < 0 || bt_stride <= 0 || block_size <= 0) {
        for (int col = lane; col < rlen; col += 64) ragged[out_base + col] = -1;
        return;
    }
    const int32_t* bt_row = block_table_ptr + int64_t(req) * bt_stride;
    const bool pow2       = ((block_size & (block_size - 1)) == 0);
    const int shift       = pow2 ? (__ffs(block_size) - 1) : 0;
    const int mask        = block_size - 1;

    for (int col = lane; col < rlen; col += 64) {
        const int blk_idx  = pow2 ? (col >> shift) : (col / block_size);
        const int rem      = pow2 ? (col & mask)   : (col - blk_idx * block_size);
        const int32_t pblk = (blk_idx >= 0 && blk_idx < bt_stride) ? bt_row[blk_idx] : -1;
        ragged[out_base + col] = (pblk >= 0) ? (pblk * block_size + rem) : -1;
    }
}

__global__ __launch_bounds__(256)
void dense_topk_pack_indptr_kernel(
    int32_t*       __restrict__ indptr,
    int32_t*       __restrict__ lens,
    const int64_t* __restrict__ positions,
    const uint8_t* __restrict__ is_valid_ptr,
    int32_t ratio, int32_t num_tokens, int32_t topk
) {
    __shared__ int s_wsum[4];
    const int tid = int(threadIdx.x);
    if (tid == 0) indptr[0] = 0;
    int running = 0;
    for (int base = 0; base < num_tokens; base += 256) {
        const int r = base + tid;
        int32_t rl = 0;
        if (r < num_tokens) {
            const bool ok     = (is_valid_ptr == nullptr) || (is_valid_ptr[r] != 0);
            const int64_t pos = positions[r];
            if (ok && pos >= 0) {
                rl = (ratio == 2) ? int32_t((pos + 1) >> 1) : int32_t(pos + 1);
                if (rl > topk) rl = topk;
            }
            lens[r] = rl;
        }
        int chunk_total = 0;
        const int inc = block256_inclusive_scan_i32(rl, s_wsum, chunk_total);
        if (r < num_tokens) {
            indptr[r + 1] = running + inc;
        }
        running += chunk_total;
    }
}

__global__ __launch_bounds__(64)
void dense_topk_pack_fill_kernel(
    int32_t*       __restrict__ ragged,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ lens,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ block_table_ptr,
    int64_t bt_stride, int32_t block_size
) {
    const int row  = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int rlen = lens[row];
    if (rlen <= 0) return;
    const int out_base    = indptr[row];
    const int32_t req     = token_to_req_ptr[row];
    if (req < 0 || bt_stride <= 0 || block_size <= 0) {
        for (int col = lane; col < rlen; col += 64) ragged[out_base + col] = -1;
        return;
    }
    const int32_t* bt_row = block_table_ptr + int64_t(req) * bt_stride;
    const bool pow2       = ((block_size & (block_size - 1)) == 0);
    const int shift       = pow2 ? (__ffs(block_size) - 1) : 0;
    const int mask        = block_size - 1;
    for (int col = lane; col < rlen; col += 64) {
        const int blk_idx  = pow2 ? (col >> shift) : (col / block_size);
        const int rem      = pow2 ? (col & mask)   : (col - blk_idx * block_size);
        const int32_t pblk = (blk_idx >= 0 && blk_idx < bt_stride) ? bt_row[blk_idx] : -1;
        ragged[out_base + col] = (pblk >= 0) ? (pblk * block_size + rem) : -1;
    }
}

// ============================================================================
// 8. MLA Sparse Attention Decode (8-Wave BK32 MFMA, SP1 + Coop + 2-Kernel)
//    AUDIT FIX: Explicit __syncthreads() BEFORE if (tid < 8) in NUM_SPLITS == 1!
// ============================================================================
__device__ __forceinline__ void transpose_4x4_lgrp_u32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, int lgrp,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3
) {
    uint32_t a0 = (lgrp == 0) ? w0 : ((lgrp == 1) ? w1 : ((lgrp == 2) ? w2 : w3));
    uint32_t a1 = (lgrp == 0) ? w1 : ((lgrp == 1) ? w0 : ((lgrp == 2) ? w3 : w2));
    uint32_t a2 = (lgrp == 0) ? w2 : ((lgrp == 1) ? w3 : ((lgrp == 2) ? w0 : w1));
    uint32_t a3 = (lgrp == 0) ? w3 : ((lgrp == 1) ? w2 : ((lgrp == 2) ? w1 : w0));
    uint32_t b1 = __builtin_amdgcn_ds_swizzle(a1, (16 << 10) | 0x1F);
    uint32_t b2 = __shfl_xor(a2, 32);
    uint32_t b3 = __shfl_xor(a3, 48);
    o0 = (lgrp == 0) ? a0 : ((lgrp == 1) ? b1 : ((lgrp == 2) ? b2 : b3));
    o1 = (lgrp == 0) ? b1 : ((lgrp == 1) ? a0 : ((lgrp == 2) ? b3 : b2));
    o2 = (lgrp == 0) ? b2 : ((lgrp == 1) ? b3 : ((lgrp == 2) ? a0 : b1));
    o3 = (lgrp == 0) ? b3 : ((lgrp == 1) ? b2 : ((lgrp == 2) ? b1 : a0));
}

__device__ __forceinline__ uint2 transpose_4x4_bf16_k_in4(uint2 u, int lcol) {
    uint32_t lo   = u.x, hi = u.y;
    uint32_t p_lo = __builtin_amdgcn_mov_dpp(lo, 0xB1, 0xF, 0xF, true);
    uint32_t p_hi = __builtin_amdgcn_mov_dpp(hi, 0xB1, 0xF, 0xF, true);
    bool odd      = (lcol & 1) != 0;
    uint32_t t_a  = odd ? __builtin_amdgcn_perm(lo, p_lo, 0x07060302u)
                        : __builtin_amdgcn_perm(p_lo, lo, 0x05040100u);
    uint32_t t_b  = odd ? __builtin_amdgcn_perm(hi, p_hi, 0x07060302u)
                        : __builtin_amdgcn_perm(p_hi, hi, 0x05040100u);
    bool hi2      = (lcol & 2) != 0;
    uint32_t send = hi2 ? t_a : t_b;
    uint32_t recv = __builtin_amdgcn_mov_dpp(send, 0x4E, 0xF, 0xF, true);
    return hi2 ? make_uint2(recv, t_b) : make_uint2(t_a, recv);
}

__device__ __forceinline__ uint32_t fix2_bf16_nan(uint32_t u) {
    uint32_t lo = u & 0xFFFFu, hi = u >> 16;
    if ((lo & 0x7FFFu) > 0x7F80u) lo = 0u;
    if ((hi & 0x7FFFu) > 0x7F80u) hi = 0u;
    return lo | (hi << 16);
}

struct PrefetchedKey16 {
    uint4    raw0;
    uint4    raw1;
    uint32_t eb;
    uint8_t  ok;
};

template<int BS_FIXED, bool NT_KV = false>
__device__ __forceinline__ bool load_16_keys_from_slot(
    const uint8_t* __restrict__ cache, int64_t cache_stride0, int block_size, int num_rows,
    int slot, bool valid_any, int wave, int lgrp, PrefetchedKey16& pk
) {
    const bool ok = valid_any && (slot >= 0) && (slot < num_rows);
    pk.ok   = ok ? 1 : 0;
    pk.raw0 = make_uint4(0u, 0u, 0u, 0u);
    pk.raw1 = make_uint4(0u, 0u, 0u, 0u);
    pk.eb   = 0u;
    if (ok) {
        int blk, pos, sc_off_base;
        if constexpr (BS_FIXED == 32) {
            blk = slot >> 5; pos = slot & 31; sc_off_base = 32 * 576;
        } else if constexpr (BS_FIXED == 64) {
            blk = slot >> 6; pos = slot & 63; sc_off_base = 64 * 576;
        } else {
            if ((block_size & (block_size - 1)) == 0) {
                const int sh = __ffs(block_size) - 1;
                blk = slot >> sh;
                pos = slot & (block_size - 1);
            } else {
                blk = slot / block_size;
                pos = slot - blk * block_size;
            }
            sc_off_base = block_size * 576;
        }
        const uint8_t* blk_ptr  = cache + int64_t(blk) * cache_stride0;
        const uint8_t* tok_data = blk_ptr + pos * 576;
        if (wave < 7) {
            const uint4* dp = reinterpret_cast<const uint4*>(tok_data + wave * 64 + lgrp * 16);
            pk.raw0 = NT_KV ? nt_load_u4(dp) : *dp;
            if (lgrp == 0) {
                const uint8_t* ep = blk_ptr + sc_off_base + pos * 8 + wave;
                pk.eb = uint32_t(NT_KV ? __builtin_nontemporal_load(ep) : *ep);
            }
        } else {
            const uint8_t* rp = tok_data + 448 + lgrp * 32;
            const uint4* rp0  = reinterpret_cast<const uint4*>(rp);
            const uint4* rp1  = reinterpret_cast<const uint4*>(rp + 16);
            pk.raw0 = NT_KV ? nt_load_u4(rp0) : *rp0;
            pk.raw1 = NT_KV ? nt_load_u4(rp1) : *rp1;
        }
    }
    return ok;
}

template<int BS_FIXED, bool NT_KV = false>
__device__ __forceinline__ void load_16_keys_v21(
    const uint8_t* __restrict__ cache, int64_t cache_stride0, int block_size, int num_rows,
    const int32_t* __restrict__ indices, int seg_start, int ks, int seg_len,
    int wave, int lcol, int lgrp, PrefetchedKey16& pk
) {
    const int k_pos = ks + lcol;
    const bool in_r = (k_pos < seg_len);
    const int slot  = in_r ? indices[seg_start + k_pos] : -1;
    (void)load_16_keys_from_slot<BS_FIXED, NT_KV>(
        cache, cache_stride0, block_size, num_rows, slot, in_r, wave, lgrp, pk);
}

__device__ __forceinline__ void decode_pk16_v21(
    const PrefetchedKey16& pk, int wave, int lcol, int lgrp, uint2 k_u2[4]
) {
    constexpr float F_2P120 = 1.3292279957849158729038070602803e36f;
    if (wave < 7) {
        uint32_t eb = __shfl(pk.eb, lcol);
        uint32_t f0, f1, f2, f3;
        transpose_4x4_lgrp_u32(pk.raw0.x, pk.raw0.y, pk.raw0.z, pk.raw0.w, lgrp, f0, f1, f2, f3);
        const uint32_t eb_safe = (eb > 134u) ? 134u : eb;
        float sc = (eb == 0u || eb >= 254u) ? 0.0f : (__builtin_bit_cast(float, eb_safe << 23) * F_2P120);
        k_u2[0] = decode4_fp8_scaled_pkmul(f0, sc);
        k_u2[1] = decode4_fp8_scaled_pkmul(f1, sc);
        k_u2[2] = decode4_fp8_scaled_pkmul(f2, sc);
        k_u2[3] = decode4_fp8_scaled_pkmul(f3, sc);
    } else {
        uint32_t lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
        transpose_4x4_lgrp_u32(
            fix2_bf16_nan(pk.raw0.x), fix2_bf16_nan(pk.raw0.z),
            fix2_bf16_nan(pk.raw1.x), fix2_bf16_nan(pk.raw1.z), lgrp, lo0, lo1, lo2, lo3);
        transpose_4x4_lgrp_u32(
            fix2_bf16_nan(pk.raw0.y), fix2_bf16_nan(pk.raw0.w),
            fix2_bf16_nan(pk.raw1.y), fix2_bf16_nan(pk.raw1.w), lgrp, hi0, hi1, hi2, hi3);
        k_u2[0] = make_uint2(lo0, hi0);
        k_u2[1] = make_uint2(lo1, hi1);
        k_u2[2] = make_uint2(lo2, hi2);
        k_u2[3] = make_uint2(lo3, hi3);
    }
}

__device__ __forceinline__ void finalize_sp1_8w_store(
    const Float4 acc[4], const float s_ws[8], const float s_inv_l[8],
    const int64_t* __restrict__ pos_ptr,
    const float* __restrict__ cos_sin_ptr, int64_t cs_stride,
    uint32_t* __restrict__ out_u32,
    int64_t out_stride0_u32, int64_t out_stride1_u32,
    int q_idx, int wave, int lcol, int lgrp, int fuse_inv_rope
) {
    if (lgrp >= 2) return;
    const int d_base     = wave * 64;
    const bool do_irope  = (fuse_inv_rope != 0 && wave == 7 && pos_ptr != nullptr && cos_sin_ptr != nullptr);
    const int64_t pos_r  = do_irope ? pos_ptr[q_idx] : 0LL;
    const int64_t pos    = (pos_r < 0LL) ? 0LL : pos_r;
    const float* cs_row  = do_irope ? (cos_sin_ptr + pos * cs_stride) : nullptr;
    const bool is_even   = (lcol & 1) == 0;

    float ws_v[4] = { s_ws[lgrp*4+0],    s_ws[lgrp*4+1],    s_ws[lgrp*4+2],    s_ws[lgrp*4+3] };
    float il_v[4] = { s_inv_l[lgrp*4+0], s_inv_l[lgrp*4+1], s_inv_l[lgrp*4+2], s_inv_l[lgrp*4+3] };

    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int d  = d_base + dt * 16 + lcol;
        const int d2 = d >> 1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h   = lgrp * 4 + i;
            const float v = (acc[dt][i] * ws_v[i]) * il_v[i];
            const float n = __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(uint32_t, v), 0xB1, 0xF, 0xF, true));
            if (is_even) {
                float e = v, o = n;
                if (do_irope) {
                    const int pair = (d - 448) >> 1;
                    const float c  = cs_row[pair];
                    const float s  = cs_row[32 + pair];
                    const float er = e * c + o * s;
                    const float oi = o * c - e * s;
                    e = er; o = oi;
                }
                out_u32[int64_t(q_idx) * out_stride0_u32 + int64_t(h) * out_stride1_u32 + d2] =
                    f32x2_to_bf16x2_rne(e, o);
            }
        }
    }
}

struct alignas(8) SparseAttnTailArgs {
    const float*   attn_sink;
    const int64_t* pos_ptr;
    const float*   cos_sin_ptr;
    float*         part_m;
    float*         part_l;
    float*         part_acc;
    uint32_t*      done_cnt;
    uint2*         out_u64;
    int64_t        out_stride0_u64;
    int64_t        out_stride1_u64;
    int64_t        cs_stride;
    int32_t        num_splits;
    uint32_t       flags; // bit 0: has_sink, bit 1: fuse_inv_rope
};

template <typename T>
__device__ __forceinline__ void lds_store_vol(T& dst, T val) {
    *reinterpret_cast<volatile T*>(&dst) = val;
}

template <typename T>
__device__ __forceinline__ T lds_load_vol(const T& src) {
    return *reinterpret_cast<const volatile T*>(&src);
}

__device__ __forceinline__ void stash_tail_args(SparseAttnTailArgs& dst, const SparseAttnTailArgs& src) {
    lds_store_vol(dst.attn_sink,       src.attn_sink);
    lds_store_vol(dst.pos_ptr,         src.pos_ptr);
    lds_store_vol(dst.cos_sin_ptr,     src.cos_sin_ptr);
    lds_store_vol(dst.part_m,          src.part_m);
    lds_store_vol(dst.part_l,          src.part_l);
    lds_store_vol(dst.part_acc,        src.part_acc);
    lds_store_vol(dst.done_cnt,        src.done_cnt);
    lds_store_vol(dst.out_u64,         src.out_u64);
    lds_store_vol(dst.out_stride0_u64, src.out_stride0_u64);
    lds_store_vol(dst.out_stride1_u64, src.out_stride1_u64);
    lds_store_vol(dst.cs_stride,       src.cs_stride);
    lds_store_vol(dst.num_splits,      src.num_splits);
    lds_store_vol(dst.flags,           src.flags);
}

template<bool SINGLE_PASS, bool HAS_EXTRA, int MAIN_BS_FIXED, int EXTRA_BS_FIXED, int COOP_TAIL, bool NT_KV>
__global__ __launch_bounds__(512, 2)
void sparse_attn_decode_bk32_8w_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint8_t*  __restrict__ main_cache,
    const int32_t*  __restrict__ main_indices,
    const int32_t*  __restrict__ main_indptr,
    const uint8_t*  __restrict__ extra_cache,
    const int32_t*  __restrict__ extra_indices,
    const int32_t*  __restrict__ extra_indptr,
    SparseAttnTailArgs           tail_arg,
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int main_num_rows, int extra_num_rows,
    int main_block_size, int extra_block_size,
    float scale
) {
    constexpr float LOG2E   = 1.4426950408889634f;
    constexpr float LN2     = 0.6931471805599453f;
    constexpr float NEG_INF = -3.4028234663852886e38f;

    const int q_idx  = int(blockIdx.x);
    const int sp     = SINGLE_PASS ? 0 : int(blockIdx.y);
    const int tid    = int(threadIdx.x);
    const int wave   = tid >> 6;
    const int lane   = tid & 63;
    const int lcol   = lane & 15;
    const int lgrp   = lane >> 4;
    const int d_base = wave * 64;

    __shared__ alignas(16) uint2    s_v[8][4][4][16];
    __shared__ float    s_qk[8][8][33];
    __shared__ alignas(8) uint16_t s_p[8][36]; // 72 B/row = 18 banks -> 0 bank conflicts on ds_read_b64!
    __shared__ float    s_alpha[8];
    __shared__ float    s_m[8];
    __shared__ float    s_l[8];
    __shared__ uint8_t  s_valid[32];
    __shared__ SparseAttnTailArgs s_tail;

    // Stash post-loop tail args in LDS so their SGPRs are completely dead during the BK32 loop!
    if (tid == 0) {
        stash_tail_args(s_tail, tail_arg);
    }

    const int nsp_init  = SINGLE_PASS ? 1 : tail_arg.num_splits;
    const int m_start   = main_indptr[q_idx];
    const int m_len     = main_indptr[q_idx + 1] - m_start;
    const int e_start   = HAS_EXTRA ? extra_indptr[q_idx] : 0;
    const int e_len     = HAS_EXTRA ? (extra_indptr[q_idx + 1] - e_start) : 0;
    const int m_tiles   = (m_len + 15) >> 4;
    const int e_tiles   = HAS_EXTRA ? ((e_len + 15) >> 4) : 0;
    const int tot_tiles = m_tiles + e_tiles;
    const int t_lo      = SINGLE_PASS ? 0         : ((sp * tot_tiles) / nsp_init);
    const int t_hi      = SINGLE_PASS ? tot_tiles : (((sp + 1) * tot_tiles) / nsp_init);

    if (t_lo >= t_hi) {
        __syncthreads();
        if constexpr (SINGLE_PASS) {
            uint2* o_row = lds_load_vol(s_tail.out_u64) + int64_t(q_idx) * lds_load_vol(s_tail.out_stride0_u64);
            const int64_t os1 = lds_load_vol(s_tail.out_stride1_u64);
            uint2 z = make_uint2(0u, 0u);
            #pragma unroll
            for (int i = 0; i < 2; ++i) o_row[int64_t(wave) * os1 + i * 64 + lane] = z;
            return;
        } else {
            const int nsp = lds_load_vol(s_tail.num_splits);
            if (tid < 8) {
                const int pm_idx = (q_idx * 8 + tid) * nsp + sp;
                lds_load_vol(s_tail.part_m)[pm_idx] = NEG_INF;
                lds_load_vol(s_tail.part_l)[pm_idx] = 0.0f;
            }
            if constexpr (COOP_TAIL == 0) return;
        }
    }

    Float4 acc[4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};

    if (t_lo < t_hi) {
        if (tid < 8) {
            s_m[tid]     = NEG_INF;
            s_l[tid]     = 0.0f;
            s_alpha[tid] = 1.0f;
        }

        Bf16x4 q_reg[4];
        if (lcol < 8) {
            const uint16_t* q_row = q_ptr + int64_t(q_idx) * q_stride0 + int64_t(lcol) * q_stride1 + d_base;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                q_reg[ks] = *reinterpret_cast<const Bf16x4*>(q_row + ks * 16 + lgrp * 4);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) q_reg[ks] = {0, 0, 0, 0};
        }

        const float scale_log2e = scale * LOG2E;
        const int k_grp  = lcol >> 2;
        const int d_in16 = (lgrp << 2) | (lcol & 3);
        const int w_swz  = d_in16 ^ (k_grp << 2);
        const int r_swz  = lcol ^ (lgrp << 2);

        auto fetch_slot = [&](int tile) -> int {
            const bool ex = HAS_EXTRA && (tile >= m_tiles);
            if (ex) {
                const int k_pos = (tile - m_tiles) * 16 + lcol;
                return (k_pos < e_len) ? extra_indices[e_start + k_pos] : -1;
            } else {
                const int k_pos = tile * 16 + lcol;
                return (k_pos < m_len) ? main_indices[m_start + k_pos] : -1;
            }
        };
        auto load_tile_from_slot = [&](int tile, int slot, PrefetchedKey16& pk) {
            const bool ex = HAS_EXTRA && (tile >= m_tiles);
            if (ex) {
                (void)load_16_keys_from_slot<EXTRA_BS_FIXED, NT_KV>(
                    extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
                    slot, (slot >= 0), wave, lgrp, pk);
            } else {
                (void)load_16_keys_from_slot<MAIN_BS_FIXED, NT_KV>(
                    main_cache, main_cache_stride0, main_block_size, main_num_rows,
                    slot, (slot >= 0), wave, lgrp, pk);
            }
        };

        // Batched prolog: fetch both slot indices back-to-back, then issue both KV cache loads
        // back-to-back (eliminates vmcnt(0) stall of slot1 waiting on pk0's HBM cache fetch!).
        PrefetchedKey16 pk0, pk1;
        {
            const int s0 = fetch_slot(t_lo);
            const int s1 = (t_lo + 1 < t_hi) ? fetch_slot(t_lo + 1) : -1;
            load_tile_from_slot(t_lo, s0, pk0);
            if (t_lo + 1 < t_hi) {
                load_tile_from_slot(t_lo + 1, s1, pk1);
            } else {
                pk1.ok = 0; pk1.raw0 = make_uint4(0u,0u,0u,0u); pk1.raw1 = make_uint4(0u,0u,0u,0u); pk1.eb = 0u;
            }
        }
        __syncthreads();

        for (int tile = t_lo; tile < t_hi; tile += 2) {
            const bool has_k1 = (tile + 1 < t_hi);

            uint2 ku0[4];
            decode_pk16_v21(pk0, wave, lcol, lgrp, ku0);
            if (wave == 0 && lgrp == 0) {
                s_valid[lcol]      = pk0.ok;
                s_valid[16 + lcol] = pk1.ok;
            }

            Float4 qk0 = {0.f, 0.f, 0.f, 0.f};
            qk0 = mfma_bf16_k32_pair(
                q_reg[0], q_reg[1],
                __builtin_bit_cast(Bf16x4, ku0[0]), __builtin_bit_cast(Bf16x4, ku0[1]), qk0);
            qk0 = mfma_bf16_k32_pair(
                q_reg[2], q_reg[3],
                __builtin_bit_cast(Bf16x4, ku0[2]), __builtin_bit_cast(Bf16x4, ku0[3]), qk0);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                s_v[wave][ks][k_grp][w_swz] = transpose_4x4_bf16_k_in4(ku0[ks], lcol);
            }
            if (lgrp < 2) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) s_qk[wave][lgrp * 4 + i][lcol] = qk0[i];
            }

            uint2 v1_t[4];
            if (has_k1) {
                uint2 ku1[4];
                decode_pk16_v21(pk1, wave, lcol, lgrp, ku1);
                Float4 qk1 = {0.f, 0.f, 0.f, 0.f};
                qk1 = mfma_bf16_k32_pair(
                    q_reg[0], q_reg[1],
                    __builtin_bit_cast(Bf16x4, ku1[0]), __builtin_bit_cast(Bf16x4, ku1[1]), qk1);
                qk1 = mfma_bf16_k32_pair(
                    q_reg[2], q_reg[3],
                    __builtin_bit_cast(Bf16x4, ku1[2]), __builtin_bit_cast(Bf16x4, ku1[3]), qk1);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    v1_t[ks] = transpose_4x4_bf16_k_in4(ku1[ks], lcol);
                }
                if (lgrp < 2) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) s_qk[wave][lgrp * 4 + i][16 + lcol] = qk1[i];
                }
            }

            // Stage-1 prefetch: issue ONLY next-pair slot index loads before barrier (2 VGPRs,
            // 0 vmcnt stall before barrier!) so indices return during softmax!
            const int nxt_s0 = (tile + 2 < t_hi) ? fetch_slot(tile + 2) : -1;
            const int nxt_s1 = (tile + 3 < t_hi) ? fetch_slot(tile + 3) : -1;
            __syncthreads();

            if (tid < 256) {
                const int h   = tid >> 5;
                const int k   = tid & 31;
                const bool ok = (s_valid[k] != 0);
                float sc = NEG_INF;
                if (ok) {
                    const float sum = s_qk[0][h][k] + s_qk[1][h][k] + s_qk[2][h][k] + s_qk[3][h][k]
                                    + s_qk[4][h][k] + s_qk[5][h][k] + s_qk[6][h][k] + s_qk[7][h][k];
                    const float s = sum * scale_log2e;
                    if (isfinite(s)) sc = s;
                }
                const float m_blk = grp32_max(sc);
                const float m_old = s_m[h];
                const float m_new = fmaxf(m_old, m_blk);
                const bool  v_blk = (m_blk > NEG_INF) && isfinite(m_new);
                const float alpha = (!v_blk) ? 1.0f : ((m_old == NEG_INF) ? 0.0f : hw_exp2(m_old - m_new));
                const float pv    = (!v_blk || !ok || sc == NEG_INF) ? 0.0f : hw_exp2(sc - m_new);
                const float p_sum = grp32_sum(pv);
                s_p[h][k] = f32_to_bf16_rne(pv);
                if (k == 0) {
                    s_alpha[h] = alpha;
                    s_m[h]     = m_new;
                    s_l[h]     = s_l[h] * alpha + p_sum;
                }
            }
            __syncthreads();

            // Stage-2 prefetch: nxt_s0 & nxt_s1 already arrived during softmax -> issue BOTH
            // KV cache loads back-to-back with ZERO inter-tile vmcnt stall, overlapping both
            // random HBM fetches across PV0 + s_v transpose store + PV1 (8 MFMAs)!
            if (tile + 2 < t_hi) {
                load_tile_from_slot(tile + 2, nxt_s0, pk0);
            }
            if (tile + 3 < t_hi) {
                load_tile_from_slot(tile + 3, nxt_s1, pk1);
            } else {
                pk1.ok = 0;
            }

            Bf16x4 p_a0 = {0, 0, 0, 0};
            if (lcol < 8) {
                p_a0 = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_p[lcol][lgrp * 4]));
            }
            if (tile == t_lo) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint2 vb = s_v[wave][nt][lgrp][r_swz];
                    acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                        p_a0, __builtin_bit_cast(Bf16x4, vb), acc[nt], 0, 0, 0);
                }
            } else {
                Float4 al = (lgrp < 2)
                    ? Float4{s_alpha[lgrp*4+0], s_alpha[lgrp*4+1], s_alpha[lgrp*4+2], s_alpha[lgrp*4+3]}
                    : Float4{1.0f, 1.0f, 1.0f, 1.0f};
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint2 vb = s_v[wave][nt][lgrp][r_swz];
                    acc[nt] = acc[nt] * al;
                    acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                        p_a0, __builtin_bit_cast(Bf16x4, vb), acc[nt], 0, 0, 0);
                }
            }

            if (has_k1) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) s_v[wave][ks][k_grp][w_swz] = v1_t[ks];
                asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                Bf16x4 p_a1 = {0, 0, 0, 0};
                if (lcol < 8) {
                    p_a1 = __builtin_bit_cast(Bf16x4, *reinterpret_cast<const uint2*>(&s_p[lcol][16 + lgrp * 4]));
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    uint2 vb = s_v[wave][nt][lgrp][r_swz];
                    acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                        p_a1, __builtin_bit_cast(Bf16x4, vb), acc[nt], 0, 0, 0);
                }
            }
        }

        if constexpr (SINGLE_PASS) {
            // MANDATORY AUDIT FIX: barrier BEFORE tid<8 overwrites s_alpha/s_m!
            __syncthreads();
            const uint32_t flags     = lds_load_vol(s_tail.flags);
            const int has_sink       = int(flags & 1u);
            const int fuse_inv_rope  = int((flags >> 1) & 1u);
            const float* attn_sink   = lds_load_vol(s_tail.attn_sink);
            if (tid < 8) {
                const float lh    = s_l[tid];
                const float m_nat = (lh > 0.0f) ? (s_m[tid] * LN2) : NEG_INF;
                float m_max       = has_sink ? attn_sink[tid] : NEG_INF;
                if (lh > 0.0f) m_max = fmaxf(m_max, m_nat);
                float l_sum       = has_sink ? hw_exp2((attn_sink[tid] - m_max) * LOG2E) : 0.0f;
                const float ws    = (lh > 0.0f) ? hw_exp2((m_nat - m_max) * LOG2E) : 0.0f;
                l_sum            += lh * ws;
                const float inv_l = (l_sum > 0.0f) ? fast_rcp(fmaxf(l_sum, 1.0e-30f)) : 0.0f;
                s_alpha[tid] = ws;
                s_m[tid]     = inv_l;
            }
            __syncthreads();
            finalize_sp1_8w_store(
                acc, s_alpha, s_m,
                lds_load_vol(s_tail.pos_ptr),
                lds_load_vol(s_tail.cos_sin_ptr),
                lds_load_vol(s_tail.cs_stride),
                reinterpret_cast<uint32_t*>(lds_load_vol(s_tail.out_u64)),
                lds_load_vol(s_tail.out_stride0_u64) << 1,
                lds_load_vol(s_tail.out_stride1_u64) << 1,
                q_idx, wave, lcol, lgrp, fuse_inv_rope);
            return;
        }

        const int nsp   = lds_load_vol(s_tail.num_splits);
        float* part_m   = lds_load_vol(s_tail.part_m);
        float* part_l   = lds_load_vol(s_tail.part_l);
        float* part_acc = lds_load_vol(s_tail.part_acc);
        if (tid < 8) {
            const int pm_idx = (q_idx * 8 + tid) * nsp + sp;
            part_m[pm_idx] = (s_l[tid] > 0.0f) ? (s_m[tid] * LN2) : NEG_INF;
            part_l[pm_idx] = s_l[tid];
        }
        if (lgrp < 2) {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d = d_base + dt * 16 + lcol;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int h      = lgrp * 4 + i;
                    const int pm_idx = (q_idx * 8 + h) * nsp + sp;
                    part_acc[int64_t(pm_idx) * 512 + d] = acc[dt][i];
                }
            }
        }
    }

    if constexpr (COOP_TAIL == 1 && !SINGLE_PASS) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        const int nsp = lds_load_vol(s_tail.num_splits);
        int* s_is_last = reinterpret_cast<int*>(s_v);
        if (tid == 0) {
            uint32_t* done_cnt = lds_load_vol(s_tail.done_cnt);
            const uint32_t prev = __hip_atomic_fetch_add(
                &done_cnt[q_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == uint32_t(nsp)) {
                __hip_atomic_store(&done_cnt[q_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_is_last[0] = 1;
            } else {
                s_is_last[0] = 0;
            }
        }
        __syncthreads();
        if (!s_is_last[0]) return;

        sybila::kernels::core::cdna_inv_l1_scalar();

        const uint32_t flags      = lds_load_vol(s_tail.flags);
        const int has_sink        = int(flags & 1u);
        const int fuse_inv_rope   = int((flags >> 1) & 1u);
        const float* attn_sink    = lds_load_vol(s_tail.attn_sink);
        const float* part_m       = lds_load_vol(s_tail.part_m);
        const float* part_l       = lds_load_vol(s_tail.part_l);
        const float* part_acc     = lds_load_vol(s_tail.part_acc);
        const int64_t* pos_ptr    = lds_load_vol(s_tail.pos_ptr);
        const float* cos_sin_ptr  = lds_load_vol(s_tail.cos_sin_ptr);
        const int64_t cs_stride   = lds_load_vol(s_tail.cs_stride);
        uint2* out_u64            = lds_load_vol(s_tail.out_u64);
        const int64_t out_stride0_u64 = lds_load_vol(s_tail.out_stride0_u64);
        const int64_t out_stride1_u64 = lds_load_vol(s_tail.out_stride1_u64);

        const int head    = wave;
        const int base_sp = (q_idx * 8 + head) * nsp;
        float m_max = has_sink ? attn_sink[head] : NEG_INF;
        for (int s = 0; s < nsp; ++s) {
            const float pms = part_m[base_sp + s];
            const float pls = part_l[base_sp + s];
            if (pls > 0.0f) m_max = fmaxf(m_max, pms);
        }

        float l_sum = has_sink ? hw_exp2((attn_sink[head] - m_max) * LOG2E) : 0.0f;
        const float4* pa = reinterpret_cast<const float4*>(part_acc) + int64_t(base_sp) * 128;
        Float4 acc_a = {0.f, 0.f, 0.f, 0.f}, acc_b = {0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < nsp; ++s) {
            const float pls = part_l[base_sp + s];
            if (pls > 0.0f) {
                const float ws = hw_exp2((part_m[base_sp + s] - m_max) * LOG2E);
                l_sum += pls * ws;
                if (ws != 0.0f) {
                    const float4 va = pa[s * 128 + lane];
                    const float4 vb = pa[s * 128 + 64 + lane];
                    acc_a[0] = fmaf(va.x, ws, acc_a[0]); acc_a[1] = fmaf(va.y, ws, acc_a[1]);
                    acc_a[2] = fmaf(va.z, ws, acc_a[2]); acc_a[3] = fmaf(va.w, ws, acc_a[3]);
                    acc_b[0] = fmaf(vb.x, ws, acc_b[0]); acc_b[1] = fmaf(vb.y, ws, acc_b[1]);
                    acc_b[2] = fmaf(vb.z, ws, acc_b[2]); acc_b[3] = fmaf(vb.w, ws, acc_b[3]);
                }
            }
        }
        const float inv_l = (l_sum > 0.0f) ? fast_rcp(fmaxf(l_sum, 1.0e-30f)) : 0.0f;

        float ae0 = acc_a[0] * inv_l, ao0 = acc_a[1] * inv_l;
        float ae1 = acc_a[2] * inv_l, ao1 = acc_a[3] * inv_l;
        float be0 = acc_b[0] * inv_l, bo0 = acc_b[1] * inv_l;
        float be1 = acc_b[2] * inv_l, bo1 = acc_b[3] * inv_l;

        if (fuse_inv_rope != 0 && lane >= 48 && pos_ptr != nullptr && cos_sin_ptr != nullptr) {
            const int p0 = (lane - 48) * 2, p1 = p0 + 1;
            const int64_t pos_r = pos_ptr[q_idx];
            const int64_t pos   = (pos_r < 0LL) ? 0LL : pos_r;
            const float* cs = cos_sin_ptr + pos * cs_stride;
            const float c0 = cs[p0], s0 = cs[32 + p0];
            const float c1 = cs[p1], s1 = cs[32 + p1];
            const float er0 = be0 * c0 + bo0 * s0, or0 = bo0 * c0 - be0 * s0;
            const float er1 = be1 * c1 + bo1 * s1, or1 = bo1 * c1 - be1 * s1;
            be0 = er0; bo0 = or0; be1 = er1; bo1 = or1;
        }

        const int64_t out_off = int64_t(q_idx) * out_stride0_u64 + int64_t(head) * out_stride1_u64;
        out_u64[out_off + lane]      = { f32x2_to_bf16x2_rne(ae0, ao0), f32x2_to_bf16x2_rne(ae1, ao1) };
        out_u64[out_off + 64 + lane] = { f32x2_to_bf16x2_rne(be0, bo0), f32x2_to_bf16x2_rne(be1, bo1) };
    }
}

// ============================================================================
// 8b. 2-Token (16-Row) MLA Decode & MTP-Verify MFMA Kernel (100% MFMA Lanes!)
//     Packs 2 adjacent tokens (2 x 8 heads = 16 Q-rows) into all 16 MFMA rows.
//     Pure 4-cycle DPP row16 softmax, 25.3 KiB LDS (2 CTAs/CU), runtime shared
//     KV schedule verification (identical / prefix / SWA shift+1) w/ exact fallback.
// ============================================================================
__device__ __forceinline__ bool check_shared_2tok_seg(
    const int32_t* __restrict__ indices,
    int s0, int L0, int s1, int L1, bool has_q1,
    int& s_flag, int tid,
    int& out_shift, int& out_ulen
) {
    if (!has_q1 || L0 == 0 || L1 == 0) {
        out_shift = 0;
        out_ulen  = (L0 > L1) ? L0 : L1;
        return true;
    }
    int cand = -1;
    if (indices[s0] == indices[s1]) {
        cand = 0;
    } else if (L0 > 1 && indices[s0 + 1] == indices[s1]) {
        cand = 1;
    }
    if (cand < 0) {
        out_shift = 0;
        out_ulen  = 0;
        return false;
    }
    if (tid == 0) s_flag = 1;
    __syncthreads();
    const int ov_lo = cand;
    const int ov_hi = (L0 < L1 + cand) ? L0 : (L1 + cand);
    bool bad = false;
    for (int u = ov_lo + tid; u < ov_hi; u += 512) {
        if (indices[s0 + u] != indices[s1 + u - cand]) {
            bad = true;
            break;
        }
    }
    if (bad) atomicExch(&s_flag, 0);
    __syncthreads();
    const bool ok = (s_flag != 0);
    __syncthreads(); // Prevent LDS WAR hazard on s_flag if called back-to-back (main + extra)
    if (ok) {
        out_shift = cand;
        out_ulen  = (L0 > L1 + cand) ? L0 : (L1 + cand);
        return true;
    }
    out_shift = 0;
    out_ulen  = 0;
    return false;
}

template<bool SINGLE_PASS, bool HAS_EXTRA, int MAIN_BS_FIXED, int EXTRA_BS_FIXED, int COOP_TAIL, bool NT_KV>
__global__ __launch_bounds__(512, 2)
void sparse_attn_decode_bk16_2tok_8w_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint8_t*  __restrict__ main_cache,
    const int32_t*  __restrict__ main_indices,
    const int32_t*  __restrict__ main_indptr,
    const uint8_t*  __restrict__ extra_cache,
    const int32_t*  __restrict__ extra_indices,
    const int32_t*  __restrict__ extra_indptr,
    SparseAttnTailArgs           tail_arg,
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int num_q,
    int main_num_rows, int extra_num_rows,
    int main_block_size, int extra_block_size,
    float scale
) {
    constexpr float LOG2E   = 1.4426950408889634f;
    constexpr float LN2     = 0.6931471805599453f;
    constexpr float NEG_INF = -3.4028234663852886e38f;

    const int pair_idx = int(blockIdx.x);
    const int q0       = pair_idx * 2;
    const int q1       = q0 + 1;
    const bool has_q1  = (q1 < num_q);
    const int sp       = SINGLE_PASS ? 0 : int(blockIdx.y);
    const int tid      = int(threadIdx.x);
    const int wave     = tid >> 6;
    const int lane     = tid & 63;
    const int lcol     = lane & 15;
    const int lgrp     = lane >> 4;
    const int d_base   = wave * 64;

    __shared__ alignas(16) uint2    s_v[8][4][4][16]; // 16,384 B
    __shared__ float    s_qk[8][16][17];              //  8,704 B
    __shared__ alignas(8) uint16_t s_p[16][20];       //    640 B (40 B/row = 10 banks -> 0 bank conflicts!)
    __shared__ float    s_alpha[16];                  //     64 B
    __shared__ float    s_m[16];                      //     64 B
    __shared__ float    s_l[16];                      //     64 B
    __shared__ uint8_t  s_valid0[16];                 //     16 B
    __shared__ uint8_t  s_valid1[16];                 //     16 B
    __shared__ int      s_flag;                       //      4 B
    __shared__ SparseAttnTailArgs s_tail;             //   ~104 B (Total ~25.9 KiB <= 32 KiB)

    if (tid == 0) {
        stash_tail_args(s_tail, tail_arg);
    }

    const int nsp_init = SINGLE_PASS ? 1 : tail_arg.num_splits;
    const int ms0 = main_indptr[q0];
    const int ml0 = main_indptr[q0 + 1] - ms0;
    const int ms1 = has_q1 ? main_indptr[q1] : 0;
    const int ml1 = has_q1 ? (main_indptr[q1 + 1] - ms1) : 0;

    int m_shift = 0, m_ulen = 0;
    const bool m_shared = check_shared_2tok_seg(
        main_indices, ms0, ml0, ms1, ml1, has_q1, s_flag, tid, m_shift, m_ulen);
    const int m_t0    = (ml0 + 15) >> 4;
    const int m_t1    = has_q1 ? ((ml1 + 15) >> 4) : 0;
    const int m_tiles = m_shared ? ((m_ulen + 15) >> 4) : (m_t0 + m_t1);

    int es0 = 0, el0 = 0, es1 = 0, el1 = 0;
    int e_shift = 0, e_ulen = 0;
    bool e_shared = true;
    int e_t0 = 0, e_t1 = 0, e_tiles = 0;
    if constexpr (HAS_EXTRA) {
        es0 = extra_indptr[q0];
        el0 = extra_indptr[q0 + 1] - es0;
        es1 = has_q1 ? extra_indptr[q1] : 0;
        el1 = has_q1 ? (extra_indptr[q1 + 1] - es1) : 0;
        e_shared = check_shared_2tok_seg(
            extra_indices, es0, el0, es1, el1, has_q1, s_flag, tid, e_shift, e_ulen);
        e_t0    = (el0 + 15) >> 4;
        e_t1    = has_q1 ? ((el1 + 15) >> 4) : 0;
        e_tiles = e_shared ? ((e_ulen + 15) >> 4) : (e_t0 + e_t1);
    }

    const int tot_tiles = m_tiles + e_tiles;
    const int t_lo      = SINGLE_PASS ? 0         : ((sp * tot_tiles) / nsp_init);
    const int t_hi      = SINGLE_PASS ? tot_tiles : (((sp + 1) * tot_tiles) / nsp_init);

    if (t_lo >= t_hi) {
        __syncthreads();
        if constexpr (SINGLE_PASS) {
            uint2* out_u64 = lds_load_vol(s_tail.out_u64);
            const int64_t os0 = lds_load_vol(s_tail.out_stride0_u64);
            const int64_t os1 = lds_load_vol(s_tail.out_stride1_u64);
            const uint2 z = make_uint2(0u, 0u);
            uint2* o_row0 = out_u64 + int64_t(q0) * os0;
            #pragma unroll
            for (int i = 0; i < 2; ++i) o_row0[int64_t(wave) * os1 + i * 64 + lane] = z;
            if (has_q1) {
                uint2* o_row1 = out_u64 + int64_t(q1) * os0;
                #pragma unroll
                for (int i = 0; i < 2; ++i) o_row1[int64_t(wave) * os1 + i * 64 + lane] = z;
            }
            return;
        } else {
            const int nsp = lds_load_vol(s_tail.num_splits);
            if (tid < 16) {
                const int t_sub = tid >> 3;
                const int h     = tid & 7;
                if (t_sub == 0 || has_q1) {
                    const int my_q   = (t_sub == 0) ? q0 : q1;
                    const int pm_idx = (my_q * 8 + h) * nsp + sp;
                    lds_load_vol(s_tail.part_m)[pm_idx] = NEG_INF;
                    lds_load_vol(s_tail.part_l)[pm_idx] = 0.0f;
                }
            }
            if constexpr (COOP_TAIL == 0) return;
        }
    }

    Float4 acc[4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};

    if (t_lo < t_hi) {
        if (tid < 16) {
            s_m[tid]     = NEG_INF;
            s_l[tid]     = 0.0f;
            s_alpha[tid] = 1.0f;
        }

        // Load ALL 16 MFMA rows: lcol 0..7 = q0 heads 0..7, lcol 8..15 = q1 heads 0..7
        Bf16x4 q_reg[4];
        const int t_sub_q = lcol >> 3;
        const int h_q     = lcol & 7;
        if (t_sub_q == 0 || has_q1) {
            const int my_q = (t_sub_q == 0) ? q0 : q1;
            const uint16_t* q_row = q_ptr + int64_t(my_q) * q_stride0 + int64_t(h_q) * q_stride1 + d_base;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                q_reg[ks] = *reinterpret_cast<const Bf16x4*>(q_row + ks * 16 + lgrp * 4);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) q_reg[ks] = {0, 0, 0, 0};
        }

        const float scale_log2e = scale * LOG2E;
        const int k_grp  = lcol >> 2;
        const int d_in16 = (lgrp << 2) | (lcol & 3);
        const int w_swz  = d_in16 ^ (k_grp << 2);
        const int r_swz  = lcol ^ (lgrp << 2);

        auto load_tile_2tok = [&](int tile, PrefetchedKey16& pk) {
            const bool ex = HAS_EXTRA && (tile >= m_tiles);
            int slot = -1;
            uint8_t mask = 0u;
            if (!ex) {
                if (m_shared) {
                    const int u = tile * 16 + lcol;
                    const bool ok0 = (u < ml0);
                    const bool ok1 = has_q1 && (u >= m_shift) && (u - m_shift < ml1);
                    if (ok0)      slot = main_indices[ms0 + u];
                    else if (ok1) slot = main_indices[ms1 + u - m_shift];
                    mask = uint8_t((ok0 ? 1u : 0u) | (ok1 ? 2u : 0u));
                } else if (tile < m_t0) {
                    const int u = tile * 16 + lcol;
                    if (u < ml0) { slot = main_indices[ms0 + u]; mask = 1u; }
                } else {
                    const int u = (tile - m_t0) * 16 + lcol;
                    if (has_q1 && u < ml1) { slot = main_indices[ms1 + u]; mask = 2u; }
                }
                const bool sok = load_16_keys_from_slot<MAIN_BS_FIXED, NT_KV>(
                    main_cache, main_cache_stride0, main_block_size, main_num_rows,
                    slot, (mask != 0u), wave, lgrp, pk);
                pk.ok = sok ? mask : 0u;
            } else {
                const int et = tile - m_tiles;
                if (e_shared) {
                    const int u = et * 16 + lcol;
                    const bool ok0 = (u < el0);
                    const bool ok1 = has_q1 && (u >= e_shift) && (u - e_shift < el1);
                    if (ok0)      slot = extra_indices[es0 + u];
                    else if (ok1) slot = extra_indices[es1 + u - e_shift];
                    mask = uint8_t((ok0 ? 1u : 0u) | (ok1 ? 2u : 0u));
                } else if (et < e_t0) {
                    const int u = et * 16 + lcol;
                    if (u < el0) { slot = extra_indices[es0 + u]; mask = 1u; }
                } else {
                    const int u = (et - e_t0) * 16 + lcol;
                    if (has_q1 && u < el1) { slot = extra_indices[es1 + u]; mask = 2u; }
                }
                const bool sok = load_16_keys_from_slot<EXTRA_BS_FIXED, NT_KV>(
                    extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
                    slot, (mask != 0u), wave, lgrp, pk);
                pk.ok = sok ? mask : 0u;
            }
        };

        PrefetchedKey16 pk;
        load_tile_2tok(t_lo, pk);
        __syncthreads();

        for (int tile = t_lo; tile < t_hi; ++tile) {
            uint2 ku[4];
            decode_pk16_v21(pk, wave, lcol, lgrp, ku);
            Float4 qk = {0.f, 0.f, 0.f, 0.f};
            qk = mfma_bf16_k32_pair(
                q_reg[0], q_reg[1],
                __builtin_bit_cast(Bf16x4, ku[0]), __builtin_bit_cast(Bf16x4, ku[1]), qk);
            qk = mfma_bf16_k32_pair(
                q_reg[2], q_reg[3],
                __builtin_bit_cast(Bf16x4, ku[2]), __builtin_bit_cast(Bf16x4, ku[3]), qk);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                s_v[wave][ks][k_grp][w_swz] = transpose_4x4_bf16_k_in4(ku[ks], lcol);
            }
            if (wave == 0 && lgrp == 0) {
                s_valid0[lcol] = pk.ok & 1u;
                s_valid1[lcol] = (pk.ok >> 1) & 1u;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_qk[wave][lgrp * 4 + i][lcol] = qk[i];
            }

            // Overlap next tile's global KV loads with softmax + P@V
            if (tile + 1 < t_hi) {
                load_tile_2tok(tile + 1, pk);
            }
            __syncthreads();

            // Pure 4-cycle DPP row16 online softmax: 256 threads = 16 Q-rows x 16 keys!
            if (tid < 256) {
                const int r   = tid >> 4; // 0..15 (0..7 = q0, 8..15 = q1)
                const int k   = tid & 15; // 0..15
                const bool ok = (r < 8) ? (s_valid0[k] != 0) : (s_valid1[k] != 0);
                float sc = NEG_INF;
                if (ok) {
                    const float sum = s_qk[0][r][k] + s_qk[1][r][k] + s_qk[2][r][k] + s_qk[3][r][k]
                                    + s_qk[4][r][k] + s_qk[5][r][k] + s_qk[6][r][k] + s_qk[7][r][k];
                    const float s = sum * scale_log2e;
                    if (isfinite(s)) sc = s;
                }
                const float m_blk = sybila::kernels::cdna_core::row16_max_dpp(sc);
                const float m_old = s_m[r];
                const float m_new = fmaxf(m_old, m_blk);
                const bool  v_blk = (m_blk > NEG_INF) && isfinite(m_new);
                const float alpha = (!v_blk) ? 1.0f : ((m_old == NEG_INF) ? 0.0f : hw_exp2(m_old - m_new));
                const float pv    = (!v_blk || !ok || sc == NEG_INF) ? 0.0f : hw_exp2(sc - m_new);
                const float p_sum = sybila::kernels::cdna_core::row16_sum_dpp(pv);
                s_p[r][k] = f32_to_bf16_rne(pv);
                if (k == 0) {
                    s_alpha[r] = alpha;
                    s_m[r]     = m_new;
                    s_l[r]     = s_l[r] * alpha + p_sum;
                }
            }
            __syncthreads();

            const Bf16x4 p_a = __builtin_bit_cast(
                Bf16x4, *reinterpret_cast<const uint2*>(&s_p[lcol][lgrp * 4]));
            if (tile == t_lo) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint2 vb = s_v[wave][nt][lgrp][r_swz];
                    acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                        p_a, __builtin_bit_cast(Bf16x4, vb), acc[nt], 0, 0, 0);
                }
            } else {
                const Float4 al = {
                    s_alpha[lgrp * 4 + 0], s_alpha[lgrp * 4 + 1],
                    s_alpha[lgrp * 4 + 2], s_alpha[lgrp * 4 + 3]
                };
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint2 vb = s_v[wave][nt][lgrp][r_swz];
                    acc[nt] = acc[nt] * al;
                    acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                        p_a, __builtin_bit_cast(Bf16x4, vb), acc[nt], 0, 0, 0);
                }
            }
        }

        if constexpr (SINGLE_PASS) {
            __syncthreads();
            const uint32_t flags    = lds_load_vol(s_tail.flags);
            const int has_sink      = int(flags & 1u);
            const int fuse_inv_rope = int((flags >> 1) & 1u);
            const float* attn_sink  = lds_load_vol(s_tail.attn_sink);
            if (tid < 16) {
                const int h       = tid & 7;
                const float lh    = s_l[tid];
                const float m_nat = (lh > 0.0f) ? (s_m[tid] * LN2) : NEG_INF;
                float m_max       = has_sink ? attn_sink[h] : NEG_INF;
                if (lh > 0.0f) m_max = fmaxf(m_max, m_nat);
                float l_sum       = has_sink ? hw_exp2((attn_sink[h] - m_max) * LOG2E) : 0.0f;
                const float ws    = (lh > 0.0f) ? hw_exp2((m_nat - m_max) * LOG2E) : 0.0f;
                l_sum            += lh * ws;
                const float inv_l = (l_sum > 0.0f) ? fast_rcp(fmaxf(l_sum, 1.0e-30f)) : 0.0f;
                s_alpha[tid] = ws;
                s_m[tid]     = inv_l;
            }
            __syncthreads();

            const int t_sub = lgrp >> 1;
            if (t_sub == 0 || has_q1) {
                const int my_q = (t_sub == 0) ? q0 : q1;
                const int64_t* pos_ptr    = lds_load_vol(s_tail.pos_ptr);
                const float* cos_sin_ptr  = lds_load_vol(s_tail.cos_sin_ptr);
                const int64_t cs_stride   = lds_load_vol(s_tail.cs_stride);
                uint32_t* out_u32         = reinterpret_cast<uint32_t*>(lds_load_vol(s_tail.out_u64));
                const int64_t os0_u32     = lds_load_vol(s_tail.out_stride0_u64) << 1;
                const int64_t os1_u32     = lds_load_vol(s_tail.out_stride1_u64) << 1;
                const bool do_irope       = (fuse_inv_rope != 0 && wave == 7 && pos_ptr != nullptr && cos_sin_ptr != nullptr);
                const int64_t pos_r       = do_irope ? pos_ptr[my_q] : 0LL;
                const int64_t pos         = (pos_r < 0LL) ? 0LL : pos_r;
                const float* cs_row       = do_irope ? (cos_sin_ptr + pos * cs_stride) : nullptr;
                const bool is_even        = (lcol & 1) == 0;
                const int h_base          = (lgrp & 1) * 4;
                const int r_base          = lgrp * 4;

                float ws_v[4] = { s_alpha[r_base+0], s_alpha[r_base+1], s_alpha[r_base+2], s_alpha[r_base+3] };
                float il_v[4] = { s_m[r_base+0],     s_m[r_base+1],     s_m[r_base+2],     s_m[r_base+3] };

                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int d  = d_base + dt * 16 + lcol;
                    const int d2 = d >> 1;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int h   = h_base + i;
                        const float v = (acc[dt][i] * ws_v[i]) * il_v[i];
                        const float n = xor1_dpp_f32(v);
                        if (is_even) {
                            float e = v, o = n;
                            if (do_irope) {
                                const int pair = (d - 448) >> 1;
                                const float c  = cs_row[pair];
                                const float s  = cs_row[32 + pair];
                                const float er = e * c + o * s;
                                const float oi = o * c - e * s;
                                e = er; o = oi;
                            }
                            out_u32[int64_t(my_q) * os0_u32 + int64_t(h) * os1_u32 + d2] =
                                f32x2_to_bf16x2_rne(e, o);
                        }
                    }
                }
            }
            return;
        }

        const int nsp   = lds_load_vol(s_tail.num_splits);
        float* part_m   = lds_load_vol(s_tail.part_m);
        float* part_l   = lds_load_vol(s_tail.part_l);
        float* part_acc = lds_load_vol(s_tail.part_acc);
        if (tid < 16) {
            const int t_sub = tid >> 3;
            const int h     = tid & 7;
            if (t_sub == 0 || has_q1) {
                const int my_q   = (t_sub == 0) ? q0 : q1;
                const int pm_idx = (my_q * 8 + h) * nsp + sp;
                part_m[pm_idx] = (s_l[tid] > 0.0f) ? (s_m[tid] * LN2) : NEG_INF;
                part_l[pm_idx] = s_l[tid];
            }
        }
        const int t_sub = lgrp >> 1;
        if (t_sub == 0 || has_q1) {
            const int my_q   = (t_sub == 0) ? q0 : q1;
            const int h_base = (lgrp & 1) * 4;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d = d_base + dt * 16 + lcol;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int h      = h_base + i;
                    const int pm_idx = (my_q * 8 + h) * nsp + sp;
                    part_acc[int64_t(pm_idx) * 512 + d] = acc[dt][i];
                }
            }
        }
    }

    if constexpr (COOP_TAIL == 1 && !SINGLE_PASS) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __syncthreads();
        const int nsp = lds_load_vol(s_tail.num_splits);
        if (tid == 0) {
            uint32_t* done_cnt = lds_load_vol(s_tail.done_cnt);
            const uint32_t prev = __hip_atomic_fetch_add(
                &done_cnt[q0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == uint32_t(nsp)) {
                __hip_atomic_store(&done_cnt[q0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_flag = 1;
            } else {
                s_flag = 0;
            }
        }
        __syncthreads();
        if (s_flag == 0) return;

        sybila::kernels::core::cdna_inv_l1_scalar();

        const uint32_t flags      = lds_load_vol(s_tail.flags);
        const int has_sink        = int(flags & 1u);
        const int fuse_inv_rope   = int((flags >> 1) & 1u);
        const float* attn_sink    = lds_load_vol(s_tail.attn_sink);
        const float* part_m       = lds_load_vol(s_tail.part_m);
        const float* part_l       = lds_load_vol(s_tail.part_l);
        const float* part_acc     = lds_load_vol(s_tail.part_acc);
        const int64_t* pos_ptr    = lds_load_vol(s_tail.pos_ptr);
        const float* cos_sin_ptr  = lds_load_vol(s_tail.cos_sin_ptr);
        const int64_t cs_stride   = lds_load_vol(s_tail.cs_stride);
        uint2* out_u64            = lds_load_vol(s_tail.out_u64);
        const int64_t out_stride0_u64 = lds_load_vol(s_tail.out_stride0_u64);
        const int64_t out_stride1_u64 = lds_load_vol(s_tail.out_stride1_u64);

        const int head   = wave;
        const int n_toks = has_q1 ? 2 : 1;
        for (int ti = 0; ti < n_toks; ++ti) {
            const int my_q    = q0 + ti;
            const int base_sp = (my_q * 8 + head) * nsp;
            float m_max = has_sink ? attn_sink[head] : NEG_INF;
            for (int s = 0; s < nsp; ++s) {
                const float pms = part_m[base_sp + s];
                const float pls = part_l[base_sp + s];
                if (pls > 0.0f) m_max = fmaxf(m_max, pms);
            }

            float l_sum = has_sink ? hw_exp2((attn_sink[head] - m_max) * LOG2E) : 0.0f;
            const float4* pa = reinterpret_cast<const float4*>(part_acc) + int64_t(base_sp) * 128;
            Float4 acc_a = {0.f, 0.f, 0.f, 0.f}, acc_b = {0.f, 0.f, 0.f, 0.f};
            for (int s = 0; s < nsp; ++s) {
                const float pls = part_l[base_sp + s];
                if (pls > 0.0f) {
                    const float ws = hw_exp2((part_m[base_sp + s] - m_max) * LOG2E);
                    l_sum += pls * ws;
                    if (ws != 0.0f) {
                        const float4 va = pa[s * 128 + lane];
                        const float4 vb = pa[s * 128 + 64 + lane];
                        acc_a[0] = fmaf(va.x, ws, acc_a[0]); acc_a[1] = fmaf(va.y, ws, acc_a[1]);
                        acc_a[2] = fmaf(va.z, ws, acc_a[2]); acc_a[3] = fmaf(va.w, ws, acc_a[3]);
                        acc_b[0] = fmaf(vb.x, ws, acc_b[0]); acc_b[1] = fmaf(vb.y, ws, acc_b[1]);
                        acc_b[2] = fmaf(vb.z, ws, acc_b[2]); acc_b[3] = fmaf(vb.w, ws, acc_b[3]);
                    }
                }
            }
            const float inv_l = (l_sum > 0.0f) ? fast_rcp(fmaxf(l_sum, 1.0e-30f)) : 0.0f;

            float ae0 = acc_a[0] * inv_l, ao0 = acc_a[1] * inv_l;
            float ae1 = acc_a[2] * inv_l, ao1 = acc_a[3] * inv_l;
            float be0 = acc_b[0] * inv_l, bo0 = acc_b[1] * inv_l;
            float be1 = acc_b[2] * inv_l, bo1 = acc_b[3] * inv_l;

            if (fuse_inv_rope != 0 && lane >= 48 && pos_ptr != nullptr && cos_sin_ptr != nullptr) {
                const int p0 = (lane - 48) * 2, p1 = p0 + 1;
                const int64_t pos_r = pos_ptr[my_q];
                const int64_t pos   = (pos_r < 0LL) ? 0LL : pos_r;
                const float* cs = cos_sin_ptr + pos * cs_stride;
                const float c0 = cs[p0], s0 = cs[32 + p0];
                const float c1 = cs[p1], s1 = cs[32 + p1];
                const float er0 = be0 * c0 + bo0 * s0, or0 = bo0 * c0 - be0 * s0;
                const float er1 = be1 * c1 + bo1 * s1, or1 = bo1 * c1 - be1 * s1;
                be0 = er0; bo0 = or0; be1 = er1; bo1 = or1;
            }

            const int64_t out_off = int64_t(my_q) * out_stride0_u64 + int64_t(head) * out_stride1_u64;
            out_u64[out_off + lane]      = { f32x2_to_bf16x2_rne(ae0, ao0), f32x2_to_bf16x2_rne(ae1, ao1) };
            out_u64[out_off + 64 + lane] = { f32x2_to_bf16x2_rne(be0, bo0), f32x2_to_bf16x2_rne(be1, bo1) };
        }
    }
}

// ============================================================================
// 8c. Q-Tiled FA2 MFMA MLA Prefill / SWA Kernel (Bq=8 tokens x 8 heads = 64 Q-rows/CTA)
//     8 waves (512 thr = 2 waves/SIMD, <=140 regs -> 0 spills):
//       - 4 wave-pairs x 2 D-halves (256 latent dims/wave)
//       - 100% MFMA lane utilization (16/16 rows active)
//       - 8x KV HBM reuse + 8x fewer FP8 decodes & V-transposes
//       - 43.5 KiB LDS (<= 48 KiB), exact shared-schedule check w/ exact fallback!
// ============================================================================
__device__ __forceinline__ int32_t resolve_union_slot_8tok(
    const int32_t* __restrict__ indices,
    const int s_start[8], const int s_len[8], const int s_off[8],
    int nt, int tref, int u
) {
    if (u < s_len[tref]) {
        return indices[s_start[tref] + u];
    }
    for (int t = nt - 1; t >= 0; --t) {
        if (s_len[t] > 0 && u >= s_off[t] && u < s_off[t] + s_len[t]) {
            return indices[s_start[t] + (u - s_off[t])];
        }
    }
    return -1;
}

__device__ __forceinline__ void analyze_seg_8tok(
    const int32_t* __restrict__ indices,
    const int s_start[8], const int s_len[8],
    int s_off[8], int& s_shared, int& s_ulen, int& s_ref, int& s_flag,
    int nt, int tid
) {
    if (tid == 0) {
        int t_ref = -1;
        for (int t = 0; t < nt; ++t) {
            s_off[t] = 0;
            if (s_len[t] > 0 && t_ref < 0) t_ref = t;
        }
        if (t_ref < 0) {
            s_ref  = 0;
            s_ulen = 0;
            s_flag = 1;
        } else {
            bool ok    = true;
            int prev_t = t_ref;
            int ulen   = s_len[t_ref];
            for (int t = t_ref + 1; t < nt; ++t) {
                if (s_len[t] <= 0) { s_off[t] = 0; continue; }
                const int32_t first_slot = indices[s_start[t]];
                const int p_off = s_off[prev_t];
                const int p_len = s_len[prev_t];
                const int max_sh = (p_len < 3) ? p_len : 3;
                int found_d = -1;
                for (int sh = 0; sh < max_sh; ++sh) {
                    if (indices[s_start[prev_t] + sh] == first_slot) {
                        found_d = p_off + sh;
                        break;
                    }
                }
                if (found_d < 0) { ok = false; break; }
                s_off[t] = found_d;
                if (found_d + s_len[t] > ulen) ulen = found_d + s_len[t];
                prev_t = t;
            }
            s_ref  = t_ref;
            s_ulen = ok ? ulen : 0;
            s_flag = ok ? 1 : 0;
        }
    }
    __syncthreads();
    if (s_flag != 0 && s_ulen > 0) {
        const int ulen = s_ulen;
        const int tref = s_ref;
        bool bad = false;
        for (int u = tid; u < ulen; u += 512) {
            const int32_t canon = resolve_union_slot_8tok(indices, s_start, s_len, s_off, nt, tref, u);
            for (int t = 0; t < nt; ++t) {
                if (s_len[t] > 0 && u >= s_off[t] && u < s_off[t] + s_len[t]) {
                    if (indices[s_start[t] + (u - s_off[t])] != canon) {
                        bad = true;
                    }
                }
            }
        }
        if (bad) atomicExch(&s_flag, 0);
        __syncthreads();
    }
    if (tid == 0) s_shared = s_flag;
    __syncthreads();
}

struct alignas(16) Qtiled8Smem {
    uint2    s_k[8][4][4][16];    // 16,384 B
    uint2    s_v[8][4][4][16];    // 16,384 B
    float    s_qk[4][2][16][17];  //  8,704 B
    alignas(8) uint16_t s_p[4][16][20]; // 2,560 B (40 B/row = 10 banks -> 0 bank conflicts on ds_read_b64!)
    float    s_alpha[64];         //    256 B
    float    s_m[64];             //    256 B
    float    s_l[64];             //    256 B
    uint8_t  s_valid[8][16];      //    128 B
    int      s_m_start[8];
    int      s_m_len[8];
    int      s_m_off[8];
    int      s_e_start[8];
    int      s_e_len[8];
    int      s_e_off[8];
    int      s_m_shared, s_m_ulen, s_m_ref;
    int      s_e_shared, s_e_ulen, s_e_ref;
    int      s_flag;
    SparseAttnTailArgs s_tail;
};

template<int BS_F>
__device__ __forceinline__ void qtiled_8tok_load_shared_tile(
    const uint8_t* __restrict__ cache, int64_t cache_stride0, int block_size, int num_rows,
    const int32_t* __restrict__ indices,
    const int s_start[8], const int s_len[8], const int s_off[8],
    int nt, int seg_ref, int seg_ulen, int tile,
    int wave, int lcol, int lgrp, PrefetchedKey16& pk
) {
    const int u = tile * 16 + lcol;
    int slot = -1;
    uint8_t mask = 0u;
    if (u < seg_ulen) {
        slot = resolve_union_slot_8tok(indices, s_start, s_len, s_off, nt, seg_ref, u);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < nt && s_len[t] > 0 && u >= s_off[t] && u < s_off[t] + s_len[t]) {
                mask |= uint8_t(1u << t);
            }
        }
    }
    const bool sok = load_16_keys_from_slot<BS_F>(
        cache, cache_stride0, block_size, num_rows, slot, (mask != 0u), wave, lgrp, pk);
    pk.ok = sok ? mask : 0u;
}

template<int BS_F>
__device__ __forceinline__ void qtiled_8tok_load_single_tile(
    const uint8_t* __restrict__ cache, int64_t cache_stride0, int block_size, int num_rows,
    const int32_t* __restrict__ indices,
    int st, int L, uint8_t tbit, int tile,
    int wave, int lcol, int lgrp, PrefetchedKey16& pk
) {
    const int u     = tile * 16 + lcol;
    const bool in_r = (u < L);
    const int slot  = in_r ? indices[st + u] : -1;
    const bool sok  = load_16_keys_from_slot<BS_F>(
        cache, cache_stride0, block_size, num_rows, slot, in_r, wave, lgrp, pk);
    pk.ok = sok ? tbit : 0u;
}

__device__ __forceinline__ void qtiled_8tok_compute_tile(
    Qtiled8Smem& smem,
    const Bf16x4 q_reg[16],
    Float4 acc[16],
    bool& first_tile,
    float scale_log2e,
    int tid, int lcol, int lgrp, int pair, int half, int r_swz
) {
    constexpr float NEG_INF = -3.4028234663852886e38f;
    const int sb0 = half * 4;

    // Q @ K^T over 256 dims (16x16x32 BF16 on gfx950, 16x16x16bf16_1k on gfx90a/gfx942)
    Float4 qk = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        const int sw = sb0 + sb;
        const int qb = sb * 4;
        qk = mfma_bf16_k32_pair(
            q_reg[qb + 0], q_reg[qb + 1],
            __builtin_bit_cast(Bf16x4, smem.s_k[sw][0][lgrp][lcol]),
            __builtin_bit_cast(Bf16x4, smem.s_k[sw][1][lgrp][lcol]), qk);
        qk = mfma_bf16_k32_pair(
            q_reg[qb + 2], q_reg[qb + 3],
            __builtin_bit_cast(Bf16x4, smem.s_k[sw][2][lgrp][lcol]),
            __builtin_bit_cast(Bf16x4, smem.s_k[sw][3][lgrp][lcol]), qk);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        smem.s_qk[pair][half][lgrp * 4 + i][lcol] = qk[i];
    }
    __syncthreads();

    // Pure 4-cycle DPP row16 online softmax: 512 threads handle 64 Q-rows x 16 keys (2 rows/16-lane row)
    const int row_base = (tid >> 4) * 2;
    const int k        = tid & 15;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int r     = row_base + j;
        const int t_loc = r >> 3;
        const int p_idx = r >> 4;
        const int qr    = r & 15;
        const bool ok   = (smem.s_valid[t_loc][k] != 0);
        float sc = NEG_INF;
        if (ok) {
            const float s = (smem.s_qk[p_idx][0][qr][k] + smem.s_qk[p_idx][1][qr][k]) * scale_log2e;
            if (isfinite(s)) sc = s;
        }
        const float m_blk = sybila::kernels::cdna_core::row16_max_dpp(sc);
        const float m_old = smem.s_m[r];
        const float m_new = fmaxf(m_old, m_blk);
        const bool  v_blk = (m_blk > NEG_INF) && isfinite(m_new);
        const float alpha = (!v_blk) ? 1.0f : ((m_old == NEG_INF) ? 0.0f : hw_exp2(m_old - m_new));
        const float pv    = (!v_blk || !ok || sc == NEG_INF) ? 0.0f : hw_exp2(sc - m_new);
        const float p_sum = sybila::kernels::cdna_core::row16_sum_dpp(pv);
        smem.s_p[p_idx][qr][k] = f32_to_bf16_rne(pv);
        if (k == 0) {
            smem.s_alpha[r] = alpha;
            smem.s_m[r]     = m_new;
            smem.s_l[r]     = smem.s_l[r] * alpha + p_sum;
        }
    }
    __syncthreads();

    // P @ V over 256 dims (ALL 16 rows active!)
    const Bf16x4 p_a = __builtin_bit_cast(
        Bf16x4, *reinterpret_cast<const uint2*>(&smem.s_p[pair][lcol][lgrp * 4]));
    if (first_tile) {
        first_tile = false;
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const int sw = sb0 + sb;
            const int ab = sb * 4;
            #pragma unroll
            for (int nt4 = 0; nt4 < 4; ++nt4) {
                const uint2 vb = smem.s_v[sw][nt4][lgrp][r_swz];
                acc[ab + nt4] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                    p_a, __builtin_bit_cast(Bf16x4, vb), acc[ab + nt4], 0, 0, 0);
            }
        }
    } else {
        const int ar = pair * 16 + lgrp * 4;
        const Float4 al = {
            smem.s_alpha[ar + 0], smem.s_alpha[ar + 1],
            smem.s_alpha[ar + 2], smem.s_alpha[ar + 3]
        };
        #pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const int sw = sb0 + sb;
            const int ab = sb * 4;
            #pragma unroll
            for (int nt4 = 0; nt4 < 4; ++nt4) {
                const uint2 vb = smem.s_v[sw][nt4][lgrp][r_swz];
                acc[ab + nt4] = acc[ab + nt4] * al;
                acc[ab + nt4] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(
                    p_a, __builtin_bit_cast(Bf16x4, vb), acc[ab + nt4], 0, 0, 0);
            }
        }
    }
    __syncthreads();
}

template<int BS_F>
__device__ __forceinline__ void qtiled_8tok_process_seg(
    Qtiled8Smem& smem,
    const uint8_t* __restrict__ cache, int64_t cache_stride0, int block_size, int num_rows,
    const int32_t* __restrict__ indices,
    const int s_start[8], const int s_len[8], const int s_off[8],
    int seg_shared, int seg_ulen, int seg_ref, int nt,
    const Bf16x4 q_reg[16], Float4 acc[16], bool& first_tile,
    float scale_log2e, int tid, int wave, int lcol, int lgrp, int pair, int half,
    int k_grp, int w_swz, int r_swz
) {
    if (seg_shared != 0) {
        const int n_tiles = (seg_ulen + 15) >> 4;
        if (n_tiles <= 0) return;
        PrefetchedKey16 pk_cur{}, pk_nxt{};
        qtiled_8tok_load_shared_tile<BS_F>(
            cache, cache_stride0, block_size, num_rows,
            indices, s_start, s_len, s_off, nt, seg_ref, seg_ulen, 0, wave, lcol, lgrp, pk_cur);
        for (int tile = 0; tile < n_tiles; ++tile) {
            uint2 ku[4];
            decode_pk16_v21(pk_cur, wave, lcol, lgrp, ku);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                smem.s_k[wave][ks][lgrp][lcol]   = ku[ks];
                smem.s_v[wave][ks][k_grp][w_swz] = transpose_4x4_bf16_k_in4(ku[ks], lcol);
            }
            if (wave == 0 && lgrp == 0) {
                const uint8_t m = pk_cur.ok;
                #pragma unroll
                for (int t = 0; t < 8; ++t) smem.s_valid[t][lcol] = (m >> t) & 1u;
            }
            if (tile + 1 < n_tiles) {
                qtiled_8tok_load_shared_tile<BS_F>(
                    cache, cache_stride0, block_size, num_rows,
                    indices, s_start, s_len, s_off, nt, seg_ref, seg_ulen, tile + 1, wave, lcol, lgrp, pk_nxt);
            }
            __syncthreads();
            qtiled_8tok_compute_tile(
                smem, q_reg, acc, first_tile, scale_log2e, tid, lcol, lgrp, pair, half, r_swz);
            if (tile + 1 < n_tiles) pk_cur = pk_nxt;
        }
    } else {
        // Exact fallback for arbitrary unshared ragged indices
        for (int t_only = 0; t_only < nt; ++t_only) {
            const int L       = s_len[t_only];
            const int n_tiles = (L + 15) >> 4;
            if (n_tiles <= 0) continue;
            const int st       = s_start[t_only];
            const uint8_t tbit = uint8_t(1u << t_only);
            PrefetchedKey16 pk_cur{}, pk_nxt{};
            qtiled_8tok_load_single_tile<BS_F>(
                cache, cache_stride0, block_size, num_rows,
                indices, st, L, tbit, 0, wave, lcol, lgrp, pk_cur);
            for (int tile = 0; tile < n_tiles; ++tile) {
                uint2 ku[4];
                decode_pk16_v21(pk_cur, wave, lcol, lgrp, ku);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    smem.s_k[wave][ks][lgrp][lcol]   = ku[ks];
                    smem.s_v[wave][ks][k_grp][w_swz] = transpose_4x4_bf16_k_in4(ku[ks], lcol);
                }
                if (wave == 0 && lgrp == 0) {
                    const uint8_t m = pk_cur.ok;
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) smem.s_valid[t][lcol] = (m >> t) & 1u;
                }
                if (tile + 1 < n_tiles) {
                    qtiled_8tok_load_single_tile<BS_F>(
                        cache, cache_stride0, block_size, num_rows,
                        indices, st, L, tbit, tile + 1, wave, lcol, lgrp, pk_nxt);
                }
                __syncthreads();
                qtiled_8tok_compute_tile(
                    smem, q_reg, acc, first_tile, scale_log2e, tid, lcol, lgrp, pair, half, r_swz);
                if (tile + 1 < n_tiles) pk_cur = pk_nxt;
            }
        }
    }
}

template<bool HAS_EXTRA, int MAIN_BS_FIXED, int EXTRA_BS_FIXED>
__global__ __launch_bounds__(512, 1)
void sparse_attn_prefill_qtiled_8tok_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint8_t*  __restrict__ main_cache,
    const int32_t*  __restrict__ main_indices,
    const int32_t*  __restrict__ main_indptr,
    const uint8_t*  __restrict__ extra_cache,
    const int32_t*  __restrict__ extra_indices,
    const int32_t*  __restrict__ extra_indptr,
    SparseAttnTailArgs           tail_arg,
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int num_q,
    int main_num_rows, int extra_num_rows,
    int main_block_size, int extra_block_size,
    float scale
) {
    constexpr float LOG2E   = 1.4426950408889634f;
    constexpr float LN2     = 0.6931471805599453f;
    constexpr float NEG_INF = -3.4028234663852886e38f;

    const int q_base = int(blockIdx.x) * 8;
    const int nt     = ((num_q - q_base) < 8) ? (num_q - q_base) : 8;
    if (nt <= 0) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6; // 0..7
    const int lane = tid & 63;
    const int lcol = lane & 15;
    const int lgrp = lane >> 4;
    const int pair = wave >> 1; // 0..3 -> tokens (2*pair, 2*pair+1)
    const int half = wave & 1;  // 0..1 -> dims (0..255, 256..511)

    __shared__ Qtiled8Smem smem; // ~44.6 KiB (<= 48 KiB)

    if (tid == 0) {
        stash_tail_args(smem.s_tail, tail_arg);
    }
    if (tid < 8) {
        if (tid < nt) {
            const int ms = main_indptr[q_base + tid];
            smem.s_m_start[tid] = ms;
            smem.s_m_len[tid]   = main_indptr[q_base + tid + 1] - ms;
            if constexpr (HAS_EXTRA) {
                const int es = extra_indptr[q_base + tid];
                smem.s_e_start[tid] = es;
                smem.s_e_len[tid]   = extra_indptr[q_base + tid + 1] - es;
            }
        } else {
            smem.s_m_start[tid] = 0; smem.s_m_len[tid] = 0;
            if constexpr (HAS_EXTRA) { smem.s_e_start[tid] = 0; smem.s_e_len[tid] = 0; }
        }
    }
    if (tid < 64) {
        smem.s_m[tid]     = NEG_INF;
        smem.s_l[tid]     = 0.0f;
        smem.s_alpha[tid] = 1.0f;
    }
    __syncthreads();

    analyze_seg_8tok(main_indices, smem.s_m_start, smem.s_m_len, smem.s_m_off,
                     smem.s_m_shared, smem.s_m_ulen, smem.s_m_ref, smem.s_flag, nt, tid);
    if constexpr (HAS_EXTRA) {
        analyze_seg_8tok(extra_indices, smem.s_e_start, smem.s_e_len, smem.s_e_off,
                         smem.s_e_shared, smem.s_e_ulen, smem.s_e_ref, smem.s_flag, nt, tid);
    }

    // Load 256 dims of Q for this wave's 2 tokens (16 Q-rows) once into registers
    Bf16x4 q_reg[16];
    const int t_local_q = pair * 2 + (lcol >> 3);
    const int h_local_q = lcol & 7;
    if (t_local_q < nt) {
        const uint16_t* q_row = q_ptr
            + int64_t(q_base + t_local_q) * q_stride0
            + int64_t(h_local_q) * q_stride1
            + half * 256;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            q_reg[ks] = *reinterpret_cast<const Bf16x4*>(q_row + ks * 16 + lgrp * 4);
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) q_reg[ks] = {0, 0, 0, 0};
    }

    Float4 acc[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) acc[dt] = {0.f, 0.f, 0.f, 0.f};

    const float scale_log2e = scale * LOG2E;
    const int k_grp  = lcol >> 2;
    const int d_in16 = (lgrp << 2) | (lcol & 3);
    const int w_swz  = d_in16 ^ (k_grp << 2);
    const int r_swz  = lcol ^ (lgrp << 2);
    bool first_tile  = true;

    qtiled_8tok_process_seg<MAIN_BS_FIXED>(
        smem, main_cache, main_cache_stride0, main_block_size, main_num_rows,
        main_indices, smem.s_m_start, smem.s_m_len, smem.s_m_off,
        smem.s_m_shared, smem.s_m_ulen, smem.s_m_ref, nt,
        q_reg, acc, first_tile, scale_log2e, tid, wave, lcol, lgrp, pair, half,
        k_grp, w_swz, r_swz);
    if constexpr (HAS_EXTRA) {
        qtiled_8tok_process_seg<EXTRA_BS_FIXED>(
            smem, extra_cache, extra_cache_stride0, extra_block_size, extra_num_rows,
            extra_indices, smem.s_e_start, smem.s_e_len, smem.s_e_off,
            smem.s_e_shared, smem.s_e_ulen, smem.s_e_ref, nt,
            q_reg, acc, first_tile, scale_log2e, tid, wave, lcol, lgrp, pair, half,
            k_grp, w_swz, r_swz);
    }

    __syncthreads();
    const uint32_t flags    = lds_load_vol(smem.s_tail.flags);
    const int has_sink      = int(flags & 1u);
    const int fuse_inv_rope = int((flags >> 1) & 1u);
    const float* attn_sink  = lds_load_vol(smem.s_tail.attn_sink);
    if (tid < 64) {
        const int h       = tid & 7;
        const float lh    = smem.s_l[tid];
        const float m_nat = (lh > 0.0f) ? (smem.s_m[tid] * LN2) : NEG_INF;
        float m_max       = has_sink ? attn_sink[h] : NEG_INF;
        if (lh > 0.0f) m_max = fmaxf(m_max, m_nat);
        float l_sum       = has_sink ? hw_exp2((attn_sink[h] - m_max) * LOG2E) : 0.0f;
        const float ws    = (lh > 0.0f) ? hw_exp2((m_nat - m_max) * LOG2E) : 0.0f;
        l_sum            += lh * ws;
        const float inv_l = (l_sum > 0.0f) ? fast_rcp(fmaxf(l_sum, 1.0e-30f)) : 0.0f;
        smem.s_alpha[tid] = ws;
        smem.s_m[tid]     = inv_l;
    }
    __syncthreads();

    const int t_loc = pair * 2 + (lgrp >> 1);
    if (t_loc < nt) {
        const int my_q           = q_base + t_loc;
        const int64_t* pos_ptr   = lds_load_vol(smem.s_tail.pos_ptr);
        const float* cos_sin_ptr = lds_load_vol(smem.s_tail.cos_sin_ptr);
        const int64_t cs_stride  = lds_load_vol(smem.s_tail.cs_stride);
        uint32_t* out_u32        = reinterpret_cast<uint32_t*>(lds_load_vol(smem.s_tail.out_u64));
        const int64_t os0_u32    = lds_load_vol(smem.s_tail.out_stride0_u64) << 1;
        const int64_t os1_u32    = lds_load_vol(smem.s_tail.out_stride1_u64) << 1;
        const bool may_irope     = (fuse_inv_rope != 0 && half == 1 && pos_ptr != nullptr && cos_sin_ptr != nullptr);
        const int64_t pos_r      = may_irope ? pos_ptr[my_q] : 0LL;
        const int64_t pos        = (pos_r < 0LL) ? 0LL : pos_r;
        const float* cs_row      = may_irope ? (cos_sin_ptr + pos * cs_stride) : nullptr;
        const bool is_even       = (lcol & 1) == 0;
        const int h_base         = (lgrp & 1) * 4;
        const int r_base         = t_loc * 8 + h_base;
        const int d_half_base    = half * 256;

        float ws_v[4] = { smem.s_alpha[r_base+0], smem.s_alpha[r_base+1], smem.s_alpha[r_base+2], smem.s_alpha[r_base+3] };
        float il_v[4] = { smem.s_m[r_base+0],     smem.s_m[r_base+1],     smem.s_m[r_base+2],     smem.s_m[r_base+3] };

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d  = d_half_base + dt * 16 + lcol;
            const int d2 = d >> 1;
            const bool do_irope = may_irope && (dt >= 12);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int h   = h_base + i;
                const float v = (acc[dt][i] * ws_v[i]) * il_v[i];
                const float n = xor1_dpp_f32(v);
                if (is_even) {
                    float e = v, o = n;
                    if (do_irope) {
                        const int rpair = (d - 448) >> 1;
                        const float c   = cs_row[rpair];
                        const float s   = cs_row[32 + rpair];
                        const float er  = e * c + o * s;
                        const float oi  = o * c - e * s;
                        e = er; o = oi;
                    }
                    out_u32[int64_t(my_q) * os0_u32 + int64_t(h) * os1_u32 + d2] =
                        f32x2_to_bf16x2_rne(e, o);
                }
            }
        }
    }
}

__global__ __launch_bounds__(128)
void sparse_attn_decode_reduce_f4_kernel(
    const float*   __restrict__ part_m,
    const float*   __restrict__ part_l,
    const float4*  __restrict__ part_acc4,
    const float*   __restrict__ attn_sink,
    const int64_t* __restrict__ pos_ptr,
    const float*   __restrict__ cos_sin_ptr,
    uint2*         __restrict__ out_u64,
    int64_t out_stride0_u64, int64_t out_stride1_u64, int64_t cs_stride,
    int num_splits, int has_sink, int fuse_inv_rope
) {
    constexpr float LOG2E   = 1.4426950408889634f;
    constexpr float NEG_INF = -3.4028234663852886e38f;
    const int q_idx = int(blockIdx.x);
    const int head  = int(blockIdx.y);
    const int tid   = int(threadIdx.x);

    const int base_sp = (q_idx * 8 + head) * num_splits;
    float m_max = has_sink ? attn_sink[head] : NEG_INF;
    for (int s = 0; s < num_splits; ++s) {
        const float pms = part_m[base_sp + s];
        const float pls = part_l[base_sp + s];
        if (pls > 0.0f) m_max = fmaxf(m_max, pms);
    }

    float l_sum = has_sink ? hw_exp2((attn_sink[head] - m_max) * LOG2E) : 0.0f;
    const float4* pa = part_acc4 + int64_t(base_sp) * 128 + tid;
    Float4 acc = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < num_splits; ++s) {
        const float pls = part_l[base_sp + s];
        if (pls > 0.0f) {
            const float ws = hw_exp2((part_m[base_sp + s] - m_max) * LOG2E);
            l_sum += pls * ws;
            if (ws != 0.0f) {
                const float4 v = pa[s * 128];
                acc[0] = fmaf(v.x, ws, acc[0]); acc[1] = fmaf(v.y, ws, acc[1]);
                acc[2] = fmaf(v.z, ws, acc[2]); acc[3] = fmaf(v.w, ws, acc[3]);
            }
        }
    }
    const float inv_l = (l_sum > 0.0f) ? fast_rcp(fmaxf(l_sum, 1.0e-30f)) : 0.0f;

    float e0 = acc[0] * inv_l, o0 = acc[1] * inv_l;
    float e1 = acc[2] * inv_l, o1 = acc[3] * inv_l;

    if (fuse_inv_rope != 0 && tid >= 112 && pos_ptr != nullptr && cos_sin_ptr != nullptr) {
        const int p0 = (tid - 112) * 2, p1 = p0 + 1;
        const int64_t pos_r = pos_ptr[q_idx];
        const int64_t pos   = (pos_r < 0LL) ? 0LL : pos_r;
        const float* cs = cos_sin_ptr + pos * cs_stride;
        const float c0 = cs[p0], s0 = cs[32 + p0];
        const float c1 = cs[p1], s1 = cs[32 + p1];
        const float er0 = e0 * c0 + o0 * s0, or0 = o0 * c0 - e0 * s0;
        const float er1 = e1 * c1 + o1 * s1, or1 = o1 * c1 - e1 * s1;
        e0 = er0; o0 = or0; e1 = er1; o1 = or1;
    }

    out_u64[int64_t(q_idx) * out_stride0_u64 + int64_t(head) * out_stride1_u64 + tid] =
        { f32x2_to_bf16x2_rne(e0, o0), f32x2_to_bf16x2_rne(e1, o1) };
}

template<bool SINGLE_PASS, int COOP_TAIL>
static inline void dispatch_sparse_attn_impl(
    const void* q_ptr,
    const void* main_cache, const int32_t* main_indices, const int32_t* main_indptr,
    const void* extra_cache, const int32_t* extra_indices, const int32_t* extra_indptr,
    const float* attn_sink, const int64_t* pos_ptr, const float* cos_sin_ptr,
    float* part_m, float* part_l, float* part_acc, uint32_t* done_cnt, void* out_ptr,
    int32_t num_q, int32_t num_splits,
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int64_t out_stride0_u64, int64_t out_stride1_u64, int64_t cs_stride,
    int32_t main_num_rows, int32_t extra_num_rows,
    int32_t main_block_size, int32_t extra_block_size,
    float scale, int32_t has_extra, bool extra_sparse_hint,
    int32_t has_sink, int32_t fuse_inv_rope,
    hipStream_t stream
) {
    const int eff_sink = (has_sink != 0 && attn_sink != nullptr) ? 1 : 0;
    const SparseAttnTailArgs tail_arg{
        attn_sink,
        pos_ptr,
        cos_sin_ptr,
        part_m,
        part_l,
        part_acc,
        done_cnt,
        reinterpret_cast<uint2*>(out_ptr),
        out_stride0_u64,
        out_stride1_u64,
        cs_stride,
        SINGLE_PASS ? 1 : num_splits,
        uint32_t(eff_sink) | (uint32_t(fuse_inv_rope != 0 ? 1 : 0) << 1)
    };

    // Fastpath 1: Q-tiled FA2 MFMA Prefill / SWA (Bq=8 tokens x 8 heads = 64 Q-rows/CTA)
    if constexpr (SINGLE_PASS) {
        if (num_q >= 8 && !extra_sparse_hint) {
            const dim3 gr(static_cast<unsigned>((num_q + 7) / 8));
            #define LA_Q8(HE, MB, EB) \
                sparse_attn_prefill_qtiled_8tok_kernel<HE, MB, EB><<<gr, dim3(512u), 0, stream>>>( \
                    reinterpret_cast<const uint16_t*>(q_ptr), \
                    reinterpret_cast<const uint8_t*>(main_cache), main_indices, main_indptr, \
                    reinterpret_cast<const uint8_t*>(extra_cache), extra_indices, extra_indptr, \
                    tail_arg, \
                    q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, \
                    num_q, main_num_rows, extra_num_rows, main_block_size, extra_block_size, \
                    scale)
            if (!has_extra) {
                if (main_block_size == 32)      LA_Q8(false, 32, 0);
                else if (main_block_size == 64) LA_Q8(false, 64, 0);
                else                            LA_Q8(false, 0,  0);
            } else if (main_block_size == 32 && extra_block_size == 32) {
                LA_Q8(true, 32, 32);
            } else if (main_block_size == 32 && extra_block_size == 64) {
                LA_Q8(true, 32, 64);
            } else {
                LA_Q8(true, 0, 0);
            }
            #undef LA_Q8
            return;
        }
    }

    // Fastpath 2: 2-Token (16-Row) Decode / MTP-Verify (100% MFMA lanes, 2x KV reuse!)
    // Stream paged KV with slc=1 (NT_KV=true) when num_q <= 8 to preserve L2 weights!
    const bool nt_kv    = (num_q <= 8);
    const bool use_2tok = (num_q >= 2) && !extra_sparse_hint;
    if (use_2tok) {
        const unsigned pairs = static_cast<unsigned>((num_q + 1) / 2);
        const dim3 gr = SINGLE_PASS ? dim3(pairs)
                                    : dim3(pairs, static_cast<unsigned>(num_splits));
        #define LA_2T_NT(HE, MB, EB, NT) \
            sparse_attn_decode_bk16_2tok_8w_kernel<SINGLE_PASS, HE, MB, EB, COOP_TAIL, NT><<<gr, dim3(512u), 0, stream>>>( \
                reinterpret_cast<const uint16_t*>(q_ptr), \
                reinterpret_cast<const uint8_t*>(main_cache), main_indices, main_indptr, \
                reinterpret_cast<const uint8_t*>(extra_cache), extra_indices, extra_indptr, \
                tail_arg, \
                q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, \
                num_q, main_num_rows, extra_num_rows, main_block_size, extra_block_size, \
                scale)
        #define LA_2T(HE, MB, EB) \
            do { if (nt_kv) LA_2T_NT(HE, MB, EB, true); else LA_2T_NT(HE, MB, EB, false); } while (0)
        if (!has_extra) {
            if (main_block_size == 32)      LA_2T(false, 32, 0);
            else if (main_block_size == 64) LA_2T(false, 64, 0);
            else                            LA_2T(false, 0,  0);
        } else if (main_block_size == 32 && extra_block_size == 32) {
            LA_2T(true, 32, 32);
        } else if (main_block_size == 32 && extra_block_size == 64) {
            LA_2T(true, 32, 64);
        } else {
            LA_2T(true, 0, 0);
        }
        #undef LA_2T
        #undef LA_2T_NT

        if constexpr (COOP_TAIL == 0 && !SINGLE_PASS) {
            sparse_attn_decode_reduce_f4_kernel
                <<<dim3(static_cast<unsigned>(num_q), 8u), dim3(128u), 0, stream>>>(
                    part_m, part_l, reinterpret_cast<const float4*>(part_acc),
                    attn_sink, pos_ptr, cos_sin_ptr, reinterpret_cast<uint2*>(out_ptr),
                    out_stride0_u64, out_stride1_u64, cs_stride,
                    num_splits, eff_sink, fuse_inv_rope);
        }
        return;
    }

    // Standard 1-Token BK32 8-Wave Decode (arbitrary runtime num_splits >= 1!)
    const dim3 gr = SINGLE_PASS ? dim3(static_cast<unsigned>(num_q))
                                : dim3(static_cast<unsigned>(num_q), static_cast<unsigned>(num_splits));

    #define LA_MLA_NT(HE, MB, EB, NT) \
        sparse_attn_decode_bk32_8w_kernel<SINGLE_PASS, HE, MB, EB, COOP_TAIL, NT><<<gr, dim3(512u), 0, stream>>>( \
            reinterpret_cast<const uint16_t*>(q_ptr), \
            reinterpret_cast<const uint8_t*>(main_cache), main_indices, main_indptr, \
            reinterpret_cast<const uint8_t*>(extra_cache), extra_indices, extra_indptr, \
            tail_arg, \
            q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, \
            main_num_rows, extra_num_rows, main_block_size, extra_block_size, \
            scale)
    #define LA_MLA(HE, MB, EB) \
        do { if (nt_kv) LA_MLA_NT(HE, MB, EB, true); else LA_MLA_NT(HE, MB, EB, false); } while (0)

    if (!has_extra) {
        if (main_block_size == 32)      LA_MLA(false, 32, 0);
        else if (main_block_size == 64) LA_MLA(false, 64, 0);
        else                            LA_MLA(false, 0,  0);
    } else if (main_block_size == 32 && extra_block_size == 32) {
        LA_MLA(true, 32, 32);
    } else if (main_block_size == 32 && extra_block_size == 64) {
        LA_MLA(true, 32, 64);
    } else {
        LA_MLA(true, 0, 0);
    }

    if constexpr (COOP_TAIL == 0 && !SINGLE_PASS) {
        sparse_attn_decode_reduce_f4_kernel
            <<<dim3(static_cast<unsigned>(num_q), 8u), dim3(128u), 0, stream>>>(
                part_m, part_l, reinterpret_cast<const float4*>(part_acc),
                attn_sink, pos_ptr, cos_sin_ptr, reinterpret_cast<uint2*>(out_ptr),
                out_stride0_u64, out_stride1_u64, cs_stride,
                num_splits, eff_sink, fuse_inv_rope);
    }
    #undef LA_MLA
    #undef LA_MLA_NT
}

// ============================================================================
// 9-10. Fused Q-RoPE + SWA KV Quant/RoPE/Insert (584 B/tok, FIXED_8=true|false)
//       ZERO LDS, ZERO barriers!
// ============================================================================
template <bool FIXED_8>
__global__ __launch_bounds__(64)
void mega_qrope_and_swa_insert_kernel(
    uint16_t*       __restrict__ q_ptr,
    const uint16_t* __restrict__ kv_ptr,
    uint8_t*        __restrict__ swa_cache,
    const int64_t*  __restrict__ swa_slots,
    const int64_t*  __restrict__ positions,
    const float*    __restrict__ cos_sin,
    int32_t heads_local,
    int32_t block_size,
    int64_t blk_stride,
    int64_t cs_stride
) {
    const int t    = FIXED_8 ? (int(blockIdx.x) >> 3) : int(blockIdx.x);
    const int sub  = FIXED_8 ? (int(blockIdx.x) & 7)  : int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int nh   = FIXED_8 ? 8 : heads_local;

    int64_t pos = positions[t];
    if (pos < 0) pos = 0;
    const int  pair = lane >> 1;
    const bool do_q = (q_ptr != nullptr) && (FIXED_8 || (sub < nh));
    float c = 0.0f, s = 0.0f;
    if (do_q || sub == 7) {
        c = cos_sin[pos * cs_stride + pair];
        s = cos_sin[pos * cs_stride + 32 + pair];
    }

    if (do_q) {
        uint16_t* qh     = q_ptr + (int64_t(t) * nh + sub) * 512 + 448;
        const float x    = bf16_to_f32(qh[lane]);
        const float part = xor1_dpp_f32(x);
        const float y    = (lane & 1) ? (x * c + part * s) : (x * c - part * s);
        const float y_hi = xor1_dpp_f32(y);
        if ((lane & 1) == 0) {
            reinterpret_cast<uint32_t*>(qh)[lane >> 1] = f32x2_to_bf16x2_rne(y, y_hi);
        }
    }

    if ((FIXED_8 || sub < 8) && kv_ptr != nullptr && swa_cache != nullptr && swa_slots != nullptr) {
        const int64_t slot_idx = swa_slots[t];
        if (slot_idx >= 0) {
            int64_t blk_idx;
            int pos_in_blk;
            if (block_size == 32) {
                blk_idx = slot_idx >> 5; pos_in_blk = int(slot_idx & 31);
            } else if (block_size == 64) {
                blk_idx = slot_idx >> 6; pos_in_blk = int(slot_idx & 63);
            } else {
                blk_idx = slot_idx / block_size; pos_in_blk = int(slot_idx - blk_idx * block_size);
            }
            uint8_t* blk_ptr  = swa_cache + blk_idx * blk_stride;
            uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
            uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;

            const float xv = bf16_to_f32(kv_ptr[int64_t(t) * 512 + sub * 64 + lane]);
            if (sub < 7) {
                float am = fmaxf(warp_max_f32(fabsf(xv)), 1.0e-4f);
                const float raw_sc = am * (1.0f / 448.0f);
                const uint32_t ru  = __builtin_bit_cast(uint32_t, raw_sc);
                const int exp_i    = int((ru >> 23) & 0xFFu) - 127 + ((ru & 0x7fffffu) != 0 ? 1 : 0);
                int enc_i          = exp_i + 127;
                if (enc_i < 0) enc_i = 0;
                if (enc_i > 253) enc_i = 253;
                const float inv_sc = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
                const float scaled = fminf(fmaxf(xv * inv_sc, -448.0f), 448.0f);
                const uint32_t packed4 = pack4_fp8_dpp(f32_to_fp8_e4m3fn(scaled));
                if ((lane & 3) == 0) {
                    *reinterpret_cast<uint32_t*>(tok_data + sub * 64 + lane) = packed4;
                }
                if (lane == 0) tok_sc[sub] = uint8_t(enc_i);
            } else {
                const float part  = xor1_dpp_f32(xv);
                const float yv    = (lane & 1) ? (xv * c + part * s) : (xv * c - part * s);
                const float yv_hi = xor1_dpp_f32(yv);
                if ((lane & 1) == 0) {
                    reinterpret_cast<uint32_t*>(tok_data + 448)[lane >> 1] = f32x2_to_bf16x2_rne(yv, yv_hi);
                }
                if (lane == 0) tok_sc[7] = 0;
            }
        }
    }
}

// ============================================================================
// 11. SWA Circular Ring / Linear Prefill / DSpark Non-Causal Metadata
// ============================================================================
__global__ __launch_bounds__(256)
void swa_ring_meta_indptr_kernel(
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req,
    int64_t*       __restrict__ out_swa_slots,
    int32_t*       __restrict__ out_indptr,
    int32_t*       __restrict__ out_lens,
    int32_t num_tokens, int32_t ring_slots, int32_t window_size,
    int32_t linear_pre_len, int32_t noncausal_qlen, int32_t block_cap
) {
    __shared__ int s_wsum[4];
    const int tid = int(threadIdx.x);
    if (tid == 0) out_indptr[0] = 0;
    const int64_t base_pos = (linear_pre_len >= 0 && num_tokens > 0)
        ? (positions[0] - int64_t(linear_pre_len)) : 0LL;
    const int32_t safe_cap = (block_cap > 0) ? block_cap : 1;

    int32_t running = 0;
    for (int32_t base = 0; base < num_tokens; base += 256) {
        const int32_t t = base + tid;
        int64_t slot = -1LL;
        int32_t rlen = 0;
        if (t < num_tokens) {
            const int64_t pos = positions[t];
            const int32_t req = token_to_req ? token_to_req[t] : 0;
            if (pos >= 0 && req >= 0) {
                if (linear_pre_len >= 0) {
                    slot = int64_t(linear_pre_len + t);
                    int64_t start = pos - int64_t(window_size - 1);
                    if (start < base_pos) start = base_pos;
                    if (start < 0) start = 0;
                    rlen = int32_t(pos - start + 1);
                } else if (noncausal_qlen > 0) {
                    slot = int64_t(req) * ring_slots + (pos % ring_slots);
                    const int32_t q_off = t % noncausal_qlen;
                    int64_t prefix_len = pos - int64_t(q_off);
                    if (prefix_len < 0) prefix_len = 0;
                    int32_t vis_q = (q_off < safe_cap) ? safe_cap : (q_off + 1);
                    if (vis_q > noncausal_qlen) vis_q = noncausal_qlen;
                    const int64_t start = (prefix_len > window_size) ? (prefix_len - window_size) : 0LL;
                    const int64_t end   = prefix_len + int64_t(vis_q);
                    rlen = int32_t(end - start);
                    if (rlen < 0) rlen = 0;
                } else {
                    slot = int64_t(req) * ring_slots + (pos % ring_slots);
                    const int64_t start = (pos >= window_size - 1) ? (pos - (window_size - 1)) : 0LL;
                    rlen = int32_t(pos - start + 1);
                }
            }
            if (out_swa_slots != nullptr) out_swa_slots[t] = slot;
            if (out_lens != nullptr)      out_lens[t]      = rlen;
        }
        int chunk_total = 0;
        const int inc = block256_inclusive_scan_i32(rlen, s_wsum, chunk_total);
        if (t < num_tokens) {
            out_indptr[t + 1] = running + inc;
        }
        running += chunk_total;
    }
}

__global__ __launch_bounds__(64)
void swa_ring_meta_fill_kernel(
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ indptr,
    int32_t*       __restrict__ ragged,
    int32_t ring_slots, int32_t window_size,
    int32_t linear_pre_len, int32_t noncausal_qlen
) {
    const int t    = int(blockIdx.x);
    const int lane = int(threadIdx.x);
    const int base = indptr[t];
    const int rlen = indptr[t + 1] - base;
    if (rlen <= 0) return;

    const int64_t pos = positions[t];
    const int32_t req = token_to_req ? token_to_req[t] : 0;
    if (linear_pre_len >= 0) {
        const int64_t base_pos = positions[0] - int64_t(linear_pre_len);
        int64_t start = pos - int64_t(window_size - 1);
        if (start < base_pos) start = base_pos;
        if (start < 0) start = 0;
        const int32_t off0 = int32_t(start - base_pos);
        for (int col = lane; col < rlen; col += 64) {
            ragged[base + col] = off0 + col;
        }
    } else if (noncausal_qlen > 0) {
        const int32_t q_off = t % noncausal_qlen;
        int64_t prefix_len = pos - int64_t(q_off);
        if (prefix_len < 0) prefix_len = 0;
        const int64_t start = (prefix_len > window_size) ? (prefix_len - window_size) : 0LL;
        const int32_t rbase = req * ring_slots;
        for (int col = lane; col < rlen; col += 64) {
            ragged[base + col] = rbase + int32_t((start + col) % ring_slots);
        }
    } else {
        const int64_t start = (pos >= window_size - 1) ? (pos - (window_size - 1)) : 0LL;
        const int32_t rbase = req * ring_slots;
        for (int col = lane; col < rlen; col += 64) {
            ragged[base + col] = rbase + int32_t((start + col) % ring_slots);
        }
    }
}

__global__ __launch_bounds__(64)
void swa_ring_copy_kernel(
    uint8_t* __restrict__ ring_cache,
    uint8_t* __restrict__ lin_cache,
    int32_t req_slot, int64_t start_pos, int32_t lin_offset,
    int32_t ring_slots, int32_t block_size, int64_t blk_stride,
    int32_t ring_to_linear
) {
    const int i   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int64_t p = start_pos + i;
    if (p < 0 || req_slot < 0) return;

    const int64_t r_slot = int64_t(req_slot) * ring_slots + (p % ring_slots);
    const int64_t l_slot = int64_t(lin_offset + i);

    const int64_t r_blk = r_slot / block_size;
    const int32_t r_pos = int32_t(r_slot - r_blk * block_size);
    const int64_t l_blk = l_slot / block_size;
    const int32_t l_pos = int32_t(l_slot - l_blk * block_size);

    uint8_t* r_bp = ring_cache + r_blk * blk_stride;
    uint8_t* l_bp = lin_cache  + l_blk * blk_stride;
    uint32_t* r_d = reinterpret_cast<uint32_t*>(r_bp + int64_t(r_pos) * 576);
    uint32_t* l_d = reinterpret_cast<uint32_t*>(l_bp + int64_t(l_pos) * 576);
    uint32_t* r_s = reinterpret_cast<uint32_t*>(r_bp + int64_t(block_size) * 576 + int64_t(r_pos) * 8);
    uint32_t* l_s = reinterpret_cast<uint32_t*>(l_bp + int64_t(block_size) * 576 + int64_t(l_pos) * 8);

    if (ring_to_linear) {
        for (int k = tid; k < 144; k += 64) l_d[k] = r_d[k];
        if (tid < 2) l_s[tid] = r_s[tid];
    } else {
        for (int k = tid; k < 144; k += 64) r_d[k] = l_d[k];
        if (tid < 2) r_s[tid] = l_s[tid];
    }
}

// ============================================================================
// 12. DSpark Parallel Input Prep & Rank-256 Markov Head Argmax/Logits Step
// ============================================================================
__global__ __launch_bounds__(64)
void dspark_prepare_inputs_kernel(
    const int32_t* __restrict__ next_anchor_ids,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ req_seq_lens,
    const int64_t* __restrict__ target_positions,
    const int32_t* __restrict__ target_tok_req_slot,
    const int32_t* __restrict__ target_num_accepted,
    int32_t*       __restrict__ out_draft_ids,
    int64_t*       __restrict__ out_draft_positions,
    int32_t*       __restrict__ out_draft_tok_req_slot,
    int64_t*       __restrict__ out_ctx_swa_slots,
    int32_t num_reqs, int32_t target_num_tokens, int32_t target_qlen,
    int32_t spec_k, int32_t ring_slots, int32_t noise_token_id,
    int32_t max_pos, int32_t is_prefill
) {
    const int idx = int(blockIdx.x) * 64 + int(threadIdx.x);

    if (out_ctx_swa_slots != nullptr && idx < target_num_tokens) {
        int64_t slot = -1LL;
        const int32_t req = target_tok_req_slot ? target_tok_req_slot[idx] : 0;
        const int64_t pos = target_positions ? target_positions[idx] : -1LL;
        if (req >= 0 && pos >= 0) {
            bool keep = true;
            if (!is_prefill && target_qlen > 0 && target_num_accepted != nullptr) {
                const int r     = idx / target_qlen;
                const int q_off = idx - r * target_qlen;
                const int nacc  = target_num_accepted[r];
                keep = (q_off < nacc);
            }
            if (keep) {
                slot = int64_t(req) * ring_slots + (pos % ring_slots);
            }
        }
        out_ctx_swa_slots[idx] = slot;
    }

    const int total_q = num_reqs * spec_k;
    if (out_draft_ids != nullptr && idx < total_q) {
        const int r     = idx / spec_k;
        const int q_off = idx - r * spec_k;
        const int32_t req = req_slots ? req_slots[r] : r;
        out_draft_ids[idx] = (q_off == 0) ? next_anchor_ids[r] : noise_token_id;
        int64_t p = int64_t(req_seq_lens[req]) + int64_t(q_off);
        if (max_pos > 0 && p >= max_pos) p = max_pos - 1;
        out_draft_positions[idx]    = p;
        out_draft_tok_req_slot[idx] = req;
    }
}

__device__ __forceinline__ uint64_t pack_logit_id_u64(float v, uint32_t global_id) {
    if (isnan(v)) return 0ull;
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - global_id);
}

__global__ __launch_bounds__(256)
void dspark_markov_commit_only_kernel(
    const int32_t* __restrict__ prev_tokens,
    int32_t*       __restrict__ draft_tokens,
    int32_t num_reqs, int32_t spec_k, int32_t commit_col
) {
    const int r = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (r < num_reqs && commit_col >= 0 && commit_col < spec_k) {
        draft_tokens[r * spec_k + commit_col] = prev_tokens[r];
    }
}

__global__ __launch_bounds__(256, 2)
void dspark_markov_step_kernel(
    float*          __restrict__ local_logits_f32,
    const uint16_t* __restrict__ markov_embed_bf16,
    const uint16_t* __restrict__ markov_head_bf16,
    const int32_t*  __restrict__ prev_tokens,
    int32_t*        __restrict__ draft_tokens,
    uint64_t*       __restrict__ row_best_u64,
    int32_t num_reqs, int32_t spec_k, int32_t step_idx,
    int32_t vocab_size, int32_t vocab_local, int32_t vocab_offset,
    int32_t markov_rank, int32_t commit_prev_to_drafts, int32_t write_logits_only
) {
    const int r    = int(blockIdx.x);
    const int blk  = int(blockIdx.y);
    const int nblk = int(gridDim.y);
    const int tid  = int(threadIdx.x); // 0..255
    if (r >= num_reqs) return;

    __shared__ float s_w1[256];
    __shared__ uint64_t s_best[256];

    int32_t prev_tok = prev_tokens[r];
    if (commit_prev_to_drafts && step_idx > 0 && blk == 0 && tid == 0 && draft_tokens != nullptr) {
        draft_tokens[r * spec_k + (step_idx - 1)] = prev_tok;
    }
    if (prev_tok < 0 || prev_tok >= vocab_size) prev_tok = 0;

    const bool has_markov = (markov_embed_bf16 != nullptr && markov_head_bf16 != nullptr && markov_rank > 0 && markov_rank <= 256);
    if (has_markov && tid < markov_rank) {
        s_w1[tid] = bf16_to_f32(markov_embed_bf16[int64_t(prev_tok) * markov_rank + tid]);
    }
    __syncthreads();

    float* row_logits = local_logits_f32 + int64_t(r * spec_k + step_idx) * vocab_local;
    const int r8 = markov_rank >> 3;
    const bool vec8 = has_markov && ((markov_rank & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(markov_head_bf16) & 15u) == 0u);

    uint64_t best = 0ull;
    for (int v = blk * 256 + tid; v < vocab_local; v += nblk * 256) {
        float sc = row_logits[v];
        if (has_markov) {
            float dot = 0.0f;
            if (vec8) {
                const uint4* w2_u4 = reinterpret_cast<const uint4*>(markov_head_bf16 + int64_t(v) * markov_rank);
                for (int k8 = 0; k8 < r8; ++k8) {
                    const uint4 q = w2_u4[k8];
                    const int k0 = k8 * 8;
                    dot = fmaf(bf16_to_f32(uint16_t(q.x & 0xFFFFu)), s_w1[k0 + 0], dot);
                    dot = fmaf(bf16_to_f32(uint16_t(q.x >> 16)),     s_w1[k0 + 1], dot);
                    dot = fmaf(bf16_to_f32(uint16_t(q.y & 0xFFFFu)), s_w1[k0 + 2], dot);
                    dot = fmaf(bf16_to_f32(uint16_t(q.y >> 16)),     s_w1[k0 + 3], dot);
                    dot = fmaf(bf16_to_f32(uint16_t(q.z & 0xFFFFu)), s_w1[k0 + 4], dot);
                    dot = fmaf(bf16_to_f32(uint16_t(q.z >> 16)),     s_w1[k0 + 5], dot);
                    dot = fmaf(bf16_to_f32(uint16_t(q.w & 0xFFFFu)), s_w1[k0 + 6], dot);
                    dot = fmaf(bf16_to_f32(uint16_t(q.w >> 16)),     s_w1[k0 + 7], dot);
                }
            } else {
                const uint16_t* w2_row = markov_head_bf16 + int64_t(v) * markov_rank;
                for (int k = 0; k < markov_rank; ++k) {
                    dot = fmaf(bf16_to_f32(w2_row[k]), s_w1[k], dot);
                }
            }
            const float bias = bf16_to_f32(f32_to_bf16_rne(dot));
            sc = bf16_to_f32(f32_to_bf16_rne(sc + bias));
        }
        if (write_logits_only) {
            row_logits[v] = sc;
        } else {
            const uint64_t cand = pack_logit_id_u64(sc, uint32_t(vocab_offset + v));
            if (cand > best) best = cand;
        }
    }

    if (!write_logits_only && row_best_u64 != nullptr) {
        s_best[tid] = best;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off && s_best[tid + off] > s_best[tid]) s_best[tid] = s_best[tid + off];
            __syncthreads();
        }
        if (tid == 0 && s_best[0] > 0ull) {
            atomicMax(reinterpret_cast<unsigned long long*>(&row_best_u64[r]),
                      static_cast<unsigned long long>(s_best[0]));
        }
    }
}

__global__ __launch_bounds__(256)
void mla_gather_batch_bt_kernel(
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ req_slots,
    int32_t*       __restrict__ out_batch_bt,
    int32_t bt_stride, int32_t copy_cols
) {
    const int r   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int32_t req = req_slots ? req_slots[r] : r;
    int32_t* dst = out_batch_bt + int64_t(r) * bt_stride;
    if (req < 0 || block_table == nullptr) {
        for (int c = tid; c < copy_cols; c += 256) dst[c] = -1;
        return;
    }
    const int32_t* src = block_table + int64_t(req) * bt_stride;
    for (int c = tid; c < copy_cols; c += 256) dst[c] = src[c];
}

} // namespace sybila_mla_k

// ============================================================================
// Extern "C" Entry Points (Exact signatures matching include/sybila/ops.h)
// ============================================================================
namespace sybila::kernels::cdna {

void sybila_mla_compressor_r2_pool_kv_insert(
    const float*   kv_score_f32,
    const void*    norm_w_bf16,
    const int32_t* req_idx,
    const int64_t* positions,
    float*         tail_kv_state,
    float*         tail_score_state,
    void*          out_latent_bf16,
    int64_t*       out_comp_pos,
    int64_t*       out_comp_slots,
    const int32_t* block_table,
    void*          comp_kv_cache,
    const float*   cos_sin_comp,
    int64_t        bt_stride,
    int64_t        comp_kv_stride0,
    int64_t        cs_stride,
    int32_t        block_size,
    int32_t        num_tokens,
    int32_t        save_all_even,
    float          eps,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || block_size <= 0) return;
    if (num_tokens <= 16) {
        sybila_mla_k::compressor_r2_pool_kv_insert_kernel<true>
            <<<dim3(static_cast<unsigned>(num_tokens)), dim3(512u), 0, stream>>>(
                kv_score_f32, reinterpret_cast<const uint16_t*>(norm_w_bf16),
                req_idx, positions, tail_kv_state, tail_score_state,
                reinterpret_cast<uint16_t*>(out_latent_bf16), out_comp_pos, out_comp_slots,
                block_table, reinterpret_cast<uint8_t*>(comp_kv_cache), cos_sin_comp,
                bt_stride, comp_kv_stride0, cs_stride, block_size, num_tokens, save_all_even, eps);
    } else {
        sybila_mla_k::compressor_r2_pool_kv_insert_kernel<false>
            <<<dim3(static_cast<unsigned>(num_tokens)), dim3(512u), 0, stream>>>(
                kv_score_f32, reinterpret_cast<const uint16_t*>(norm_w_bf16),
                req_idx, positions, tail_kv_state, tail_score_state,
                reinterpret_cast<uint16_t*>(out_latent_bf16), out_comp_pos, out_comp_slots,
                block_table, reinterpret_cast<uint8_t*>(comp_kv_cache), cos_sin_comp,
                bt_stride, comp_kv_stride0, cs_stride, block_size, num_tokens, save_all_even, eps);
        sybila_mla_k::compressor_r2_save_tail_kernel
            <<<dim3(static_cast<unsigned>(num_tokens)), dim3(512u), 0, stream>>>(
                kv_score_f32, req_idx, positions, tail_kv_state, tail_score_state,
                num_tokens, save_all_even);
    }
}

void sybila_mla_l20_comp_norm_kv_insert(
    const void*    in_bf16,
    const void*    norm_w_bf16,
    const int64_t* positions,
    const int32_t* token_to_req,
    const int32_t* t1_block_table,
    void*          out_latent_bf16,
    int64_t*       out_comp_slots,
    void*          comp_kv_cache,
    const float*   cos_sin_comp,
    int64_t        bt_stride,
    int64_t        comp_kv_stride0,
    int64_t        cs_stride,
    int32_t        block_size,
    int32_t        num_tokens,
    float          eps,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || block_size <= 0) return;
    sybila_mla_k::l20_comp_norm_slot_kv_insert_kernel
        <<<dim3(static_cast<unsigned>(num_tokens)), dim3(512u), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(in_bf16),
            reinterpret_cast<const uint16_t*>(norm_w_bf16),
            positions, token_to_req, t1_block_table,
            reinterpret_cast<uint16_t*>(out_latent_bf16), out_comp_slots,
            reinterpret_cast<uint8_t*>(comp_kv_cache), cos_sin_comp,
            bt_stride, comp_kv_stride0, cs_stride, block_size, eps);
}

void sybila_mla_idx_q_rope_quant(
    const void*    q_bf16,
    const float*   weights_in,
    const int64_t* positions,
    const float*   cos_sin,
    uint8_t*       q_fp8_out,
    float*         weights_out,
    int32_t*       comp_row_lens,
    int32_t        ratio,
    int32_t        num_tokens,
    int64_t        cs_stride,
    hipStream_t    stream
) {
    if (num_tokens <= 0) return;
    sybila_mla_k::indexer_q_rope_quant_kernel
        <<<dim3(static_cast<unsigned>(num_tokens), 32u), dim3(64u), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(q_bf16), weights_in, positions, cos_sin,
            q_fp8_out, weights_out, comp_row_lens, ratio, cs_stride);
}

void sybila_mla_idx_wk_norm_rope_store(
    const void*    comp_latent,
    const void*    idx_wk_w,
    const void*    k_norm_w,
    const int64_t* positions,
    const int64_t* slot_map,
    const float*   cos_sin,
    void*          kv_val_cache,
    float*         kv_scale_cache,
    int32_t        num_tokens,
    int32_t        block_size,
    int64_t        val_blk_stride,
    int64_t        sc_blk_stride,
    int64_t        cs_stride,
    float          eps,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || block_size <= 0) return;
    const unsigned grid_x = static_cast<unsigned>((num_tokens + 15) / 16);
    sybila_mla_k::idx_wk_norm_rope_store_tiled_kernel
        <<<dim3(grid_x), dim3(512u), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(comp_latent),
            reinterpret_cast<const uint16_t*>(idx_wk_w),
            reinterpret_cast<const uint16_t*>(k_norm_w),
            positions, slot_map, cos_sin,
            reinterpret_cast<uint8_t*>(kv_val_cache), kv_scale_cache,
            num_tokens, block_size, val_blk_stride, sc_blk_stride, cs_stride, eps);
}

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
    const int eff_nn   = (next_n > 0) ? next_n : 1;
    const int num_reqs = (rows + eff_nn - 1) / eff_nn;
    const int cu       = sybila_mla_k::get_cached_cu_count();
    const int num_subs = (max_model_len + 15) / 16;

    // Fast path 1: eff_nn == 1 -> 4-wave zero-LDS zero-barrier parallel sub-block kernel (100% waves active!)
    if (eff_nn == 1) {
        const int total_tiles = (num_subs + 3) / 4;
        const int cap         = cu * 4;
        int grid_kv           = (num_reqs <= cap) ? (cap / num_reqs) : 1;
        if (grid_kv > total_tiles) grid_kv = total_tiles;
        if (grid_kv < 1) grid_kv = 1;
        if (grid_kv > 65535) grid_kv = 65535;
        const dim3 gr(static_cast<unsigned>(rows), static_cast<unsigned>(grid_kv));
        if (block_size == 32) {
            sybila_mla_k::decode_logits_t1_4w_kernel<1><<<gr, dim3(256u), 0, stream>>>(
                reinterpret_cast<const uint8_t*>(q_fp8), reinterpret_cast<const uint8_t*>(kv_val),
                reinterpret_cast<const float*>(kv_sc), reinterpret_cast<const float*>(weights),
                reinterpret_cast<const int32_t*>(ctx_lens), reinterpret_cast<const int32_t*>(block_tables),
                reinterpret_cast<float*>(out_logits), reinterpret_cast<int32_t*>(oob_flag),
                stride_q_b, stride_q_h, stride_kv_blk, stride_sc_blk,
                stride_bt_b, stride_out_row, rows, max_blocks, max_model_len, num_blocks);
        } else {
            sybila_mla_k::decode_logits_t1_4w_kernel<0><<<gr, dim3(256u), 0, stream>>>(
                reinterpret_cast<const uint8_t*>(q_fp8), reinterpret_cast<const uint8_t*>(kv_val),
                reinterpret_cast<const float*>(kv_sc), reinterpret_cast<const float*>(weights),
                reinterpret_cast<const int32_t*>(ctx_lens), reinterpret_cast<const int32_t*>(block_tables),
                reinterpret_cast<float*>(out_logits), reinterpret_cast<int32_t*>(oob_flag),
                stride_q_b, stride_q_h, stride_kv_blk, stride_sc_blk,
                stride_bt_b, stride_out_row, rows, max_blocks, max_model_len, num_blocks);
        }
        return;
    }

    // Fast path 2: 2 <= eff_nn <= 4 -> 2*eff_nn waves across 2 parallel sub-blocks (100% waves active!)
    if (eff_nn <= 4) {
        const int total_tiles = (num_subs + 1) / 2;
        const int cap         = cu * ((eff_nn == 2) ? 4 : 2);
        int grid_kv           = (num_reqs <= cap) ? (cap / num_reqs) : 1;
        if (grid_kv > total_tiles) grid_kv = total_tiles;
        if (grid_kv < 1) grid_kv = 1;
        if (grid_kv > 65535) grid_kv = 65535;
        const dim3 gr(static_cast<unsigned>(num_reqs), static_cast<unsigned>(grid_kv));
        const dim3 bl(static_cast<unsigned>(eff_nn * 2 * 64));

        #define LMQA_LOWN(CPR, EN, BS32) \
            sybila_mla_k::decode_logits_low_n_kernel<CPR, EN, BS32><<<gr, bl, 0, stream>>>( \
                reinterpret_cast<const uint8_t*>(q_fp8), reinterpret_cast<const uint8_t*>(kv_val), \
                reinterpret_cast<const float*>(kv_sc), reinterpret_cast<const float*>(weights), \
                reinterpret_cast<const int32_t*>(ctx_lens), reinterpret_cast<const int32_t*>(block_tables), \
                reinterpret_cast<float*>(out_logits), reinterpret_cast<int32_t*>(oob_flag), \
                stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk, \
                stride_bt_b, stride_out_row, rows, max_blocks, max_model_len, num_blocks)

        #define DMQA_LOWN(CPR, BS32) do { \
            if (eff_nn == 2)      LMQA_LOWN(CPR, 2, BS32); \
            else if (eff_nn == 3) LMQA_LOWN(CPR, 3, BS32); \
            else                  LMQA_LOWN(CPR, 4, BS32); \
        } while (0)

        if (block_size == 32) {
            if (ctx_per_row) DMQA_LOWN(1, 1); else DMQA_LOWN(0, 1);
        } else {
            if (ctx_per_row) DMQA_LOWN(1, 0); else DMQA_LOWN(0, 0);
        }
        #undef DMQA_LOWN
        #undef LMQA_LOWN
        return;
    }

    // Fast path 3: eff_nn >= 5 -> shared-K double-buffered LDS with N_WAVES in {6, 8, 12, 16}
    // Exact resident-CTA wave sizing (0 tail wave, minimal redundant Q loads!).
    int nw = 8;
    if (eff_nn <= 6)       nw = 6;
    else if (eff_nn <= 8)  nw = 8;
    else if (eff_nn <= 12) nw = 12;
    else                   nw = 16;

    const int req_groups   = (eff_nn + nw - 1) / nw;
    const int ng           = num_reqs * req_groups;
    const int subs_per_cta = (num_subs >= 2 && (num_subs > 128 || nw == 16)) ? 2 : 1;
    const int total_tiles  = (num_subs + subs_per_cta - 1) / subs_per_cta;
    const int cap          = cu * ((nw <= 8) ? 2 : 1);
    int grid_kv            = (ng <= cap) ? (cap / ng) : 1;
    if (grid_kv > total_tiles) grid_kv = total_tiles;
    if (grid_kv < 1) grid_kv = 1;
    if (grid_kv > 65535) grid_kv = 65535;

    const dim3 gr(static_cast<unsigned>(ng), static_cast<unsigned>(grid_kv));
    const dim3 bl(static_cast<unsigned>(nw * 64));

    #define LMQA_S(CPR, NW, BS32, SUBS) \
        sybila_mla_k::decode_logits_shared_k_kernel<CPR, NW, BS32, SUBS><<<gr, bl, 0, stream>>>( \
            reinterpret_cast<const uint8_t*>(q_fp8), reinterpret_cast<const uint8_t*>(kv_val), \
            reinterpret_cast<const float*>(kv_sc), reinterpret_cast<const float*>(weights), \
            reinterpret_cast<const int32_t*>(ctx_lens), reinterpret_cast<const int32_t*>(block_tables), \
            reinterpret_cast<float*>(out_logits), reinterpret_cast<int32_t*>(oob_flag), \
            stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk, \
            stride_bt_b, stride_out_row, rows, eff_nn, req_groups, max_blocks, max_model_len, num_blocks)

    #define DMQA_S(CPR, BS32, SUBS) do { \
        if (nw == 6)       LMQA_S(CPR, 6,  BS32, SUBS); \
        else if (nw == 8)  LMQA_S(CPR, 8,  BS32, SUBS); \
        else if (nw == 12) LMQA_S(CPR, 12, BS32, SUBS); \
        else               LMQA_S(CPR, 16, BS32, SUBS); \
    } while (0)

    if (block_size == 32) {
        if (ctx_per_row) { if (subs_per_cta == 1) DMQA_S(1, 1, 1); else DMQA_S(1, 1, 2); }
        else             { if (subs_per_cta == 1) DMQA_S(0, 1, 1); else DMQA_S(0, 1, 2); }
    } else {
        if (ctx_per_row) { if (subs_per_cta == 1) DMQA_S(1, 0, 1); else DMQA_S(1, 0, 2); }
        else             { if (subs_per_cta == 1) DMQA_S(0, 0, 1); else DMQA_S(0, 0, 2); }
    }
    #undef DMQA_S
    #undef LMQA_S
}

void sybila_mla_topk_512_decode_and_pack(
    const float*   logits,
    const int32_t* seq_lens,
    const void*    is_valid_ptr,
    const int32_t* token_to_req_ptr,
    const int32_t* block_table_ptr,
    int32_t*       ragged,
    int32_t*       indptr,
    int32_t*       lens,
    int64_t        stride0,
    int64_t        bt_stride,
    int32_t        block_size,
    int32_t        num_rows,
    int32_t        next_n,
    hipStream_t    stream
) {
    if (num_rows <= 0 || block_size <= 0) return;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u) && ((stride0 & 3) == 0);

    if (num_rows <= 128 && stride0 <= 16LL * sybila_mla_k::kNumThreads && aligned16) {
        sybila_mla_k::topK512_decode_and_pack_fast_kernel
            <<<dim3(static_cast<unsigned>(num_rows)), dim3(sybila_mla_k::kNumThreads), 0, stream>>>(
                logits, seq_lens, reinterpret_cast<const uint8_t*>(is_valid_ptr),
                token_to_req_ptr, block_table_ptr, ragged, indptr, lens,
                stride0, bt_stride, block_size, num_rows, next_n);
        return;
    }

    // Long-context Multi-CTA Split-K Radix Fast Path (num_rows <= 32, stride0 > 8192)
    if (num_rows <= sybila_mla_k::kSplitMaxRows && stride0 > 8192LL) {
        const sybila_mla_k::MlaSplitScratchView sv = sybila_mla_k::get_mla_split_scratch(stream);
        if (sv.hist != nullptr) {
            const int cu = sybila_mla_k::get_cached_cu_count();
            const int64_t work_ctas = (stride0 + 2047LL) / 2048LL;
            int64_t num_ctas = (static_cast<int64_t>(cu) * 2 + num_rows - 1) / num_rows;
            if (num_ctas > work_ctas) num_ctas = work_ctas;
            if (num_ctas < 1) num_ctas = 1;
            if (num_ctas > 256) num_ctas = 256;
            const int32_t nc32 = static_cast<int32_t>(num_ctas);

            sybila_mla_k::mla_topk512_split_prep_kernel
                <<<dim3(static_cast<unsigned>(num_rows)), dim3(256u), 0, stream>>>(
                    seq_lens, reinterpret_cast<const uint8_t*>(is_valid_ptr),
                    indptr, lens, sv.hist, sv.meta, stride0, num_rows, next_n);

            sybila_mla_k::mla_topk512_split_hist_kernel
                <<<dim3(static_cast<unsigned>(num_rows), static_cast<unsigned>(nc32)), dim3(256u), 0, stream>>>(
                    logits, seq_lens, token_to_req_ptr, block_table_ptr,
                    indptr, lens, ragged, sv.hist,
                    stride0, bt_stride, block_size, next_n, nc32);

            sybila_mla_k::mla_topk512_split_cut_kernel
                <<<dim3(static_cast<unsigned>(num_rows)), dim3(sybila_mla_k::kNumThreads), 0, stream>>>(
                    seq_lens, token_to_req_ptr, block_table_ptr, lens, sv.hist, sv.meta,
                    stride0, bt_stride, block_size, next_n);

            sybila_mla_k::mla_topk512_split_compact_kernel
                <<<dim3(static_cast<unsigned>(num_rows), static_cast<unsigned>(nc32)), dim3(256u), 0, stream>>>(
                    logits, token_to_req_ptr, block_table_ptr, indptr, lens,
                    sv.meta, sv.cand_key, sv.cand_idx, ragged,
                    stride0, bt_stride, block_size, nc32);

            sybila_mla_k::mla_topk512_split_finish_kernel
                <<<dim3(static_cast<unsigned>(num_rows)), dim3(sybila_mla_k::kNumThreads), 0, stream>>>(
                    logits, token_to_req_ptr, block_table_ptr, indptr, lens,
                    sv.meta, sv.cand_key, sv.cand_idx, ragged,
                    stride0, bt_stride, block_size);
            return;
        }
    }

    sybila_mla_k::topK512_compute_indptr_general_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
        seq_lens, reinterpret_cast<const uint8_t*>(is_valid_ptr), indptr, lens,
        stride0, num_rows, next_n);
    sybila_mla_k::topK512_decode_and_pack_general_kernel
        <<<dim3(static_cast<unsigned>(num_rows)), dim3(sybila_mla_k::kNumThreads),
           size_t(sybila_mla_k::kTopK) * sizeof(int32_t), stream>>>(
            logits, seq_lens, token_to_req_ptr, block_table_ptr, indptr, lens, ragged,
            stride0, bt_stride, block_size, next_n);
}

void sybila_mla_topk_512_prefill(
    const float*   logits,
    const int32_t* row_starts,
    const int32_t* row_ends,
    int32_t*       out_indices,
    int64_t        num_rows,
    int64_t        stride0,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_rows <= 0 || topk <= 0) return;
    sybila_mla_k::topKPrefillKernel
        <<<dim3(static_cast<unsigned>(num_rows)), dim3(sybila_mla_k::kNumThreads),
           static_cast<size_t>(topk) * sizeof(int32_t), stream>>>(
            logits, row_starts, row_ends, out_indices, stride0, topk);
}

void sybila_mla_candidate_blocks_2048(
    const float*   logits,
    const int32_t* seq_lens,
    int32_t*       out_blocks,
    int64_t        num_rows,
    int64_t        stride0,
    int64_t        next_n,
    int32_t        block_size,
    int32_t        topk_blocks,
    hipStream_t    stream
) {
    if (num_rows <= 0 || topk_blocks <= 0 || block_size <= 0) return;
    const int32_t nn        = (next_n > 1) ? static_cast<int32_t>(next_n) : 1;
    const int64_t maxBlocks = (stride0 + block_size - 1) / block_size;
    const dim3 gr(static_cast<unsigned>(num_rows));
    const dim3 bl(sybila_mla_k::kNumThreads);

    if (maxBlocks <= 4LL * sybila_mla_k::kNumThreads) {
        sybila_mla_k::candidateBlocksRegsKernel<4><<<gr, bl, 0, stream>>>(
            logits, seq_lens, out_blocks, stride0, nn, block_size, topk_blocks);
        return;
    }
    if (maxBlocks <= 8LL * sybila_mla_k::kNumThreads) {
        sybila_mla_k::candidateBlocksRegsKernel<8><<<gr, bl, 0, stream>>>(
            logits, seq_lens, out_blocks, stride0, nn, block_size, topk_blocks);
        return;
    }

    // Long-context Multi-CTA Split-K Candidate-Blocks Fast Path (num_rows <= 32, maxBlocks > 8192)
    if (num_rows <= sybila_mla_k::kSplitMaxRows) {
        const sybila_mla_k::MlaSplitScratchView sv = sybila_mla_k::get_mla_split_scratch(stream);
        if (sv.hist != nullptr) {
            const int cu = sybila_mla_k::get_cached_cu_count();
            const int64_t work_ctas = (maxBlocks + 255LL) / 256LL;
            int64_t num_ctas = (static_cast<int64_t>(cu) * 2 + num_rows - 1) / num_rows;
            if (num_ctas > work_ctas) num_ctas = work_ctas;
            if (num_ctas < 1) num_ctas = 1;
            if (num_ctas > 256) num_ctas = 256;
            const int32_t nc32 = static_cast<int32_t>(num_ctas);

            sybila_mla_k::mla_cand_split_prep_kernel
                <<<gr, dim3(256u), 0, stream>>>(sv.hist, sv.meta);

            sybila_mla_k::mla_cand_split_score_hist_kernel
                <<<dim3(static_cast<unsigned>(num_rows), static_cast<unsigned>(nc32)), dim3(256u), 0, stream>>>(
                    logits, seq_lens, out_blocks, sv.hist, sv.blk_keys,
                    stride0, nn, block_size, topk_blocks, nc32);

            sybila_mla_k::mla_cand_split_cut_kernel
                <<<gr, bl, 0, stream>>>(
                    seq_lens, sv.hist, sv.meta, stride0, nn, block_size, topk_blocks);

            sybila_mla_k::mla_cand_split_compact_kernel
                <<<dim3(static_cast<unsigned>(num_rows), static_cast<unsigned>(nc32)), dim3(256u), 0, stream>>>(
                    logits, seq_lens, sv.meta, sv.blk_keys, sv.cand_key, sv.cand_idx, out_blocks,
                    stride0, nn, block_size, topk_blocks, nc32);

            sybila_mla_k::mla_cand_split_finish_kernel
                <<<gr, bl, 0, stream>>>(
                    logits, seq_lens, sv.meta, sv.blk_keys, sv.cand_key, sv.cand_idx, out_blocks,
                    stride0, nn, block_size, topk_blocks);
            return;
        }
    }

    if (maxBlocks <= 16LL * sybila_mla_k::kNumThreads) {
        sybila_mla_k::candidateBlocksRegsKernel<16><<<gr, bl, 0, stream>>>(
            logits, seq_lens, out_blocks, stride0, nn, block_size, topk_blocks);
        return;
    }

    sybila_mla_k::candidateBlocksNoScratchKernel
        <<<gr, bl, static_cast<size_t>(topk_blocks) * sizeof(int32_t), stream>>>(
            logits, seq_lens, out_blocks, stride0, nn, block_size, topk_blocks);
}

void sybila_mla_dense_topk_pack(
    int32_t*       ragged,
    int32_t*       indptr,
    int32_t*       lens,
    const int64_t* positions,
    const void*    is_valid_ptr,
    const int32_t* token_to_req_ptr,
    const int32_t* block_table_ptr,
    int64_t        bt_stride,
    int32_t        block_size,
    int32_t        ratio,
    int32_t        num_tokens,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || block_size <= 0) return;
    if (num_tokens <= 128) {
        sybila_mla_k::dense_topk_pack_fast_kernel
            <<<dim3(static_cast<unsigned>(num_tokens)), dim3(64u), 0, stream>>>(
                ragged, indptr, lens, positions, reinterpret_cast<const uint8_t*>(is_valid_ptr),
                token_to_req_ptr, block_table_ptr, bt_stride, block_size, ratio, num_tokens, topk);
        return;
    }
    sybila_mla_k::dense_topk_pack_indptr_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
        indptr, lens, positions, reinterpret_cast<const uint8_t*>(is_valid_ptr),
        ratio, num_tokens, topk);
    sybila_mla_k::dense_topk_pack_fill_kernel
        <<<dim3(static_cast<unsigned>(num_tokens)), dim3(64u), 0, stream>>>(
            ragged, indptr, lens, token_to_req_ptr, block_table_ptr, bt_stride, block_size);
}

void sybila_mla_sparse_attn_decode(
    const void*    q_ptr,
    const void*    main_cache,
    const int32_t* main_indices,
    const int32_t* main_indptr,
    const void*    extra_cache,
    const int32_t* extra_indices,
    const int32_t* extra_indptr,
    const float*   attn_sink,
    const int64_t* pos_ptr,
    const float*   cos_sin_ptr,
    float*         part_m,
    float*         part_l,
    float*         part_acc,
    uint32_t*      done_cnt,
    void*          out_ptr,
    int64_t        q_stride0,
    int64_t        q_stride1,
    int64_t        main_cache_stride0,
    int64_t        extra_cache_stride0,
    int64_t        out_stride0,
    int64_t        out_stride1,
    int64_t        cs_stride,
    int32_t        num_q,
    int32_t        main_num_rows,
    int32_t        extra_num_rows,
    int32_t        main_block_size,
    int32_t        extra_block_size,
    float          scale,
    int32_t        num_splits,
    int32_t        has_extra,
    int32_t        has_sink,
    int32_t        fuse_inv_rope,
    hipStream_t    stream
) {
    if (num_q <= 0 || main_block_size <= 0) return;
    const int32_t eff_extra = (has_extra != 0 && extra_block_size > 0 && extra_cache != nullptr &&
                               extra_indices != nullptr && extra_indptr != nullptr) ? 1 : 0;
    const bool extra_sparse_hint = (eff_extra != 0 && has_extra == 3);
    const int64_t os0 = out_stride0 >> 2;
    const int64_t os1 = out_stride1 >> 2;
    const bool has_parts = (part_m != nullptr && part_l != nullptr && part_acc != nullptr);
    int32_t eff_splits = has_parts ? num_splits : 1;
    if (eff_splits < 1) eff_splits = 1;
    // Note: callers pass exact buffer capacity in num_splits (e.g. cu_count-aware splits in
    // dsv41_arch.cpp or unit-test split counts like 4/5); never exceed num_splits!
    const bool use_coop = (done_cnt != nullptr && eff_splits >= 2);

    if (eff_splits <= 1) {
        sybila_mla_k::dispatch_sparse_attn_impl<true, 0>(
            q_ptr, main_cache, main_indices, main_indptr,
            extra_cache, extra_indices, extra_indptr,
            attn_sink, pos_ptr, cos_sin_ptr,
            part_m, part_l, part_acc, done_cnt, out_ptr, num_q, 1,
            q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, os0, os1, cs_stride,
            main_num_rows, extra_num_rows, main_block_size, extra_block_size,
            scale, eff_extra, extra_sparse_hint, has_sink, fuse_inv_rope, stream);
    } else if (use_coop) {
        sybila_mla_k::dispatch_sparse_attn_impl<false, 1>(
            q_ptr, main_cache, main_indices, main_indptr,
            extra_cache, extra_indices, extra_indptr,
            attn_sink, pos_ptr, cos_sin_ptr,
            part_m, part_l, part_acc, done_cnt, out_ptr, num_q, eff_splits,
            q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, os0, os1, cs_stride,
            main_num_rows, extra_num_rows, main_block_size, extra_block_size,
            scale, eff_extra, extra_sparse_hint, has_sink, fuse_inv_rope, stream);
    } else {
        sybila_mla_k::dispatch_sparse_attn_impl<false, 0>(
            q_ptr, main_cache, main_indices, main_indptr,
            extra_cache, extra_indices, extra_indptr,
            attn_sink, pos_ptr, cos_sin_ptr,
            part_m, part_l, part_acc, done_cnt, out_ptr, num_q, eff_splits,
            q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0, os0, os1, cs_stride,
            main_num_rows, extra_num_rows, main_block_size, extra_block_size,
            scale, eff_extra, extra_sparse_hint, has_sink, fuse_inv_rope, stream);
    }
}

void sybila_mla_qrope_swa_insert(
    void*          q_bf16,
    const void*    kv_bf16,
    void*          swa_cache,
    const int64_t* swa_slots,
    const int64_t* positions,
    const float*   cos_sin,
    int32_t        num_tokens,
    int32_t        block_size,
    int64_t        blk_stride,
    int64_t        cs_stride,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || block_size <= 0) return;
    sybila_mla_k::mega_qrope_and_swa_insert_kernel<true>
        <<<dim3(static_cast<unsigned>(num_tokens * 8)), dim3(64u), 0, stream>>>(
            reinterpret_cast<uint16_t*>(q_bf16),
            reinterpret_cast<const uint16_t*>(kv_bf16),
            reinterpret_cast<uint8_t*>(swa_cache),
            swa_slots, positions, cos_sin,
            8, block_size, blk_stride, cs_stride);
}

void sybila_mla_qrope_swa_insert_nh(
    void*          q_bf16,
    const void*    kv_bf16,
    void*          swa_cache,
    const int64_t* swa_slots,
    const int64_t* positions,
    const float*   cos_sin,
    int32_t        num_tokens,
    int32_t        heads_local,
    int32_t        block_size,
    int64_t        blk_stride,
    int64_t        cs_stride,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || block_size <= 0) return;
    const int32_t gy = (q_bf16 != nullptr && heads_local > 8) ? heads_local : 8;
    sybila_mla_k::mega_qrope_and_swa_insert_kernel<false>
        <<<dim3(static_cast<unsigned>(num_tokens), static_cast<unsigned>(gy)), dim3(64u), 0, stream>>>(
            reinterpret_cast<uint16_t*>(q_bf16),
            reinterpret_cast<const uint16_t*>(kv_bf16),
            reinterpret_cast<uint8_t*>(swa_cache),
            swa_slots, positions, cos_sin,
            heads_local, block_size, blk_stride, cs_stride);
}

void sybila_mla_swa_ring_meta(
    const int64_t* positions,
    const int32_t* token_to_req,
    int64_t*       out_swa_slots,
    int32_t*       out_ragged,
    int32_t*       out_indptr,
    int32_t*       out_lens,
    int32_t        num_tokens,
    int32_t        ring_slots,
    int32_t        window_size,
    int32_t        linear_pre_len,
    int32_t        noncausal_qlen,
    int32_t        block_cap,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || ring_slots <= 0 || window_size <= 0) return;
    sybila_mla_k::swa_ring_meta_indptr_kernel<<<dim3(1u), dim3(256u), 0, stream>>>(
        positions, token_to_req, out_swa_slots, out_indptr, out_lens,
        num_tokens, ring_slots, window_size, linear_pre_len, noncausal_qlen, block_cap);
    if (out_ragged != nullptr) {
        sybila_mla_k::swa_ring_meta_fill_kernel
            <<<dim3(static_cast<unsigned>(num_tokens)), dim3(64u), 0, stream>>>(
                positions, token_to_req, out_indptr, out_ragged,
                ring_slots, window_size, linear_pre_len, noncausal_qlen);
    }
}

void sybila_mla_swa_ring_copy(
    void*          ring_cache,
    void*          lin_cache,
    int32_t        req_slot,
    int64_t        start_pos,
    int32_t        count,
    int32_t        lin_offset,
    int32_t        ring_slots,
    int32_t        block_size,
    int64_t        blk_stride,
    int32_t        ring_to_linear,
    hipStream_t    stream
) {
    if (count <= 0 || ring_slots <= 0 || block_size <= 0) return;
    sybila_mla_k::swa_ring_copy_kernel
        <<<dim3(static_cast<unsigned>(count)), dim3(64u), 0, stream>>>(
            reinterpret_cast<uint8_t*>(ring_cache),
            reinterpret_cast<uint8_t*>(lin_cache),
            req_slot, start_pos, lin_offset, ring_slots, block_size, blk_stride, ring_to_linear);
}

void sybila_dspark_prepare_inputs(
    const int32_t* next_anchor_ids,
    const int32_t* req_slots,
    const int32_t* req_seq_lens,
    const int64_t* target_positions,
    const int32_t* target_tok_req_slot,
    const int32_t* target_num_accepted,
    int32_t*       out_draft_ids,
    int64_t*       out_draft_positions,
    int32_t*       out_draft_tok_req_slot,
    int64_t*       out_ctx_swa_slots,
    int32_t        num_reqs,
    int32_t        target_num_tokens,
    int32_t        target_qlen,
    int32_t        spec_k,
    int32_t        ring_slots,
    int32_t        noise_token_id,
    int32_t        max_pos,
    int32_t        is_prefill,
    hipStream_t    stream
) {
    const int32_t total_q = (num_reqs > 0 && spec_k > 0) ? (num_reqs * spec_k) : 0;
    const int32_t n = (target_num_tokens > total_q) ? target_num_tokens : total_q;
    if (n <= 0 || ring_slots <= 0) return;
    const unsigned grid = static_cast<unsigned>((n + 63) / 64);
    sybila_mla_k::dspark_prepare_inputs_kernel<<<dim3(grid), dim3(64u), 0, stream>>>(
        next_anchor_ids, req_slots, req_seq_lens,
        target_positions, target_tok_req_slot, target_num_accepted,
        out_draft_ids, out_draft_positions, out_draft_tok_req_slot, out_ctx_swa_slots,
        num_reqs, target_num_tokens, target_qlen, spec_k, ring_slots,
        noise_token_id, max_pos, is_prefill);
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
            sybila_mla_k::dspark_markov_commit_only_kernel<<<dim3(gr), dim3(256u), 0, stream>>>(
                prev_tokens, draft_tokens, num_reqs, spec_k, spec_k - 1);
        }
        return;
    }
    if (vocab_local <= 0 || local_logits_f32 == nullptr) return;
    if (!write_logits_only && row_best_u64 != nullptr) {
        (void)hipMemsetAsync(row_best_u64, 0, static_cast<size_t>(num_reqs) * sizeof(uint64_t), stream);
    }
    int32_t gy = (vocab_local + 255) / 256;
    if (gy > 64) gy = 64;
    if (gy < 1)  gy = 1;
    sybila_mla_k::dspark_markov_step_kernel
        <<<dim3(static_cast<unsigned>(num_reqs), static_cast<unsigned>(gy)), dim3(256u), 0, stream>>>(
            local_logits_f32,
            reinterpret_cast<const uint16_t*>(markov_embed_bf16),
            reinterpret_cast<const uint16_t*>(markov_head_bf16),
            prev_tokens, draft_tokens, row_best_u64,
            num_reqs, spec_k, step_idx, vocab_size, vocab_local, vocab_offset,
            markov_rank, commit_prev_to_drafts, write_logits_only);
}

void sybila_mla_gather_batch_bt(
    const int32_t* block_table,
    const int32_t* req_slots,
    int32_t*       out_batch_bt,
    int32_t        num_reqs,
    int32_t        bt_stride,
    int32_t        copy_cols,
    hipStream_t    stream
) {
    if (num_reqs <= 0 || bt_stride <= 0 || copy_cols <= 0 || out_batch_bt == nullptr) return;
    const int32_t cols = (copy_cols < bt_stride) ? copy_cols : bt_stride;
    sybila_mla_k::mla_gather_batch_bt_kernel
        <<<dim3(static_cast<unsigned>(num_reqs)), dim3(256u), 0, stream>>>(
            block_table, req_slots, out_batch_bt, bt_stride, cols);
}

namespace sybila_cdna_cand_mask {

__global__ __launch_bounds__(256, 4)
void mla_mask_logits_candidates_kernel(
    float*         __restrict__ logits,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cand_blocks,
    int64_t stride0, int32_t block_size, int32_t topk_blocks
) {
    // 16 KiB LDS bitset covers up to 131,072 blocks (1,048,576 tokens @ block_size=8) with 0 global scratch!
    // Multi-CTA parallel: blockIdx.x = row_idx, blockIdx.y = contiguous slice of row!
    // Each CTA zeroes & populates ONLY its own [w_lo, w_hi) bitset slice, then masks via
    // write-only coalesced float4 stores when block_size == 8 && 16B-aligned!
    constexpr int kMaxBitWords  = 4096;
    constexpr int kMaxBitBlocks = kMaxBitWords * 32;
    __shared__ uint32_t s_bits[kMaxBitWords];

    const int row_idx  = int(blockIdx.x);
    const int cta_y    = int(blockIdx.y);
    const int grid_y   = int(gridDim.y);
    const int tid      = int(threadIdx.x);

    int live_end = seq_lens[row_idx];
    if (live_end < 0) live_end = 0;
    if (live_end > static_cast<int>(stride0)) live_end = static_cast<int>(stride0);
    if (live_end <= 0) return;

    const int live_blocks = (live_end + block_size - 1) / block_size;
    float* row            = logits + int64_t(row_idx) * stride0;
    const bool bs8        = (block_size == 8);
    const bool aligned16  = bs8 && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int32_t* cand_row = cand_blocks + int64_t(row_idx) * topk_blocks;

    if (aligned16) {
        const int blks_per_cta = (live_blocks + grid_y - 1) / grid_y;
        const int blk_lo       = cta_y * blks_per_cta;
        int blk_hi             = blk_lo + blks_per_cta;
        if (blk_hi > live_blocks) blk_hi = live_blocks;
        if (blk_lo >= blk_hi || blk_lo >= kMaxBitBlocks) return;

        const int mask_blk_hi = (blk_hi < kMaxBitBlocks) ? blk_hi : kMaxBitBlocks;
        const int w_lo        = blk_lo >> 5;
        const int w_hi        = (mask_blk_hi + 31) >> 5;

        for (int w = w_lo + tid; w < w_hi; w += 256) {
            s_bits[w] = 0u;
        }
        __syncthreads();

        for (int i = tid; i < topk_blocks; i += 256) {
            const int32_t b = cand_row[i];
            if (b >= blk_lo && b < mask_blk_hi) {
                atomicOr(&s_bits[b >> 5], 1u << (b & 31));
            }
        }
        __syncthreads();

        const int full_end_blks = live_end >> 3;
        const int full_blk_hi   = (mask_blk_hi < full_end_blks) ? mask_blk_hi : full_end_blks;
        const int num_f4        = (full_blk_hi > blk_lo) ? ((full_blk_hi - blk_lo) * 2) : 0;
        float4* row_f4          = reinterpret_cast<float4*>(row);
        const float4 neg_inf4   = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const int64_t base_f4   = int64_t(blk_lo) * 2;

        for (int idx = tid; idx < num_f4; idx += 256) {
            const int b = blk_lo + (idx >> 1);
            if (((s_bits[b >> 5] >> (b & 31)) & 1u) == 0u) {
                row_f4[base_f4 + idx] = neg_inf4;
            }
        }
        if (full_blk_hi < mask_blk_hi && tid < 8) {
            const int b   = full_blk_hi;
            const int pos = (b << 3) + tid;
            if (pos < live_end && ((s_bits[b >> 5] >> (b & 31)) & 1u) == 0u) {
                row[pos] = -INFINITY;
            }
        }
        return;
    }

    // General multi-CTA fallback (unaligned logits or block_size != 8)
    const int pos_per_cta = (live_end + grid_y - 1) / grid_y;
    const int pos_lo      = cta_y * pos_per_cta;
    int pos_hi            = pos_lo + pos_per_cta;
    if (pos_hi > live_end) pos_hi = live_end;
    if (pos_lo >= pos_hi) return;

    const int blk_lo = bs8 ? (pos_lo >> 3) : (pos_lo / block_size);
    const int blk_hi = (bs8 ? ((pos_hi - 1) >> 3) : ((pos_hi - 1) / block_size)) + 1;
    if (blk_lo >= kMaxBitBlocks) return;

    const int mask_blk_hi = (blk_hi < kMaxBitBlocks) ? blk_hi : kMaxBitBlocks;
    const int w_lo        = blk_lo >> 5;
    const int w_hi        = (mask_blk_hi + 31) >> 5;

    for (int w = w_lo + tid; w < w_hi; w += 256) {
        s_bits[w] = 0u;
    }
    __syncthreads();

    for (int i = tid; i < topk_blocks; i += 256) {
        const int32_t b = cand_row[i];
        if (b >= blk_lo && b < mask_blk_hi && b < live_blocks) {
            atomicOr(&s_bits[b >> 5], 1u << (b & 31));
        }
    }
    __syncthreads();

    for (int pos = pos_lo + tid; pos < pos_hi; pos += 256) {
        const int b = bs8 ? (pos >> 3) : (pos / block_size);
        if (b < kMaxBitBlocks) {
            if (((s_bits[b >> 5] >> (b & 31)) & 1u) == 0u) {
                row[pos] = -INFINITY;
            }
        }
    }
}

} // namespace sybila_cdna_cand_mask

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
    if (num_rows <= 0 || topk_blocks <= 0 || block_size <= 0 || !logits || !seq_lens || !cand_blocks) return;
    const int cu            = sybila_mla_k::get_cached_cu_count();
    const int64_t work_ctas = (stride0 + 2047LL) / 2048LL;
    int64_t grid_y          = (static_cast<int64_t>(cu) * 2 + num_rows - 1) / num_rows;
    if (grid_y > work_ctas) grid_y = work_ctas;
    if (grid_y < 1) grid_y = 1;
    if (grid_y > 65535) grid_y = 65535;
    sybila_cdna_cand_mask::mla_mask_logits_candidates_kernel
        <<<dim3(static_cast<unsigned>(num_rows), static_cast<unsigned>(grid_y)), dim3(256u), 0, stream>>>(
            logits, seq_lens, cand_blocks, stride0, block_size, topk_blocks);
}

} // namespace sybila::kernels::cdna
