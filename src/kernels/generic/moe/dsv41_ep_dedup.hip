// SPDX-License-Identifier: GPL-3.0-only
// ============================================================================
// sybila_core (generic): Portable Wave32/Wave64 Pure-HIP DSV4.1 Sprint-B MoE
//
// Tier-0 Portable Implementations (CDNA2/3/4 Wave64 + RDNA3/4 Wave32):
//   - sybila_dsv41_router_gemm_topk_fused  (Single-launch BF16 GEMM + VL/text bias + TopK)
//   - sybila_moe_dedup_plan_decode         (Single-CTA EP & non-EP unique expert grouping)
//   - sybila_moe_mxfp4_dedup_w1_swiglu     (Weight-once multi-token MXFP4 W13 + Clamped SwiGLU)
//   - sybila_moe_mxfp4_dedup_w2_reduce     (Weight-once multi-token MXFP4 W2 + zero-safe FP32 reduce)
//
// IRON PORTABILITY & NUMERICAL RULES:
//   - ZERO inline assembly, ZERO MFMA, ZERO hardcoded Wave64 assumptions.
//   - Strict IEEE-754 RNE (compiled with -fno-fast-math, FTZ=0 safe).
//   - Exact OCP MXFP4 E2M1 + UE8M0 decode (s==0 -> 2^-127, s==255 -> qNaN).
//   - 100% hipGraph-capturable (zero host sync, zero dynamic malloc).
//   - Zero private scratch / 0 VGPR spills across all kernels.
// ============================================================================

#include "sybila/dsv41_ep_dedup.hpp"
#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"

#include <cmath>
#include <cstdint>

namespace sybila::kernels::generic {
namespace {

using core::bf16_to_f32;
using core::block_max_f32;
using core::block_sum_f32;
using core::f32_to_bf16_rne;
using core::fp4_e2m1_pair_to_f32;
using core::kWarpMask;
using core::kWarpShift;
using core::kWarpSize;
using core::kWavesPerBlock;
using core::safe_sigmoid_f32;
using core::safe_silu_f32;
using core::safe_softplus_f32;
using core::ue8m0_to_f32;
using core::warp_sum_f32;

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = kWarpSize >> 1; off >= 1; off >>= 1) {
        const uint32_t lo  = static_cast<uint32_t>(v);
        const uint32_t hi  = static_cast<uint32_t>(v >> 32);
        const uint32_t olo = static_cast<uint32_t>(__shfl_xor(static_cast<int>(lo), off, kWarpSize));
        const uint32_t ohi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(hi), off, kWarpSize));
        const uint64_t other = (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo);
        if (other > v) v = other;
    }
    return v;
}

template <int BlockSize>
__device__ __forceinline__ uint64_t block_max_u64(uint64_t v, uint64_t* s_wave) {
    constexpr int kWaves = kWavesPerBlock<BlockSize>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const uint64_t wm = warp_max_u64(v);
    if (lane == 0) s_wave[wave] = wm;
    __syncthreads();
    uint64_t m = s_wave[0];
    #pragma unroll
    for (int w = 1; w < kWaves; ++w) {
        if (s_wave[w] > m) m = s_wave[w];
    }
    __syncthreads();
    return m;
}

// Deterministic NaN-safe packed key: smaller expert ID wins exact ties; 0ULL = already picked.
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

__device__ __forceinline__ uint16_t swiglu_clamped_f32_to_bf16(float g, float u, float limit) {
    if (limit > 0.0f) {
        if (g > limit)  g = limit;
        if (u > limit)  u = limit;
        if (u < -limit) u = -limit;
    }
    return f32_to_bf16_rne(safe_silu_f32(g) * u);
}

template <int BlockSize>
__device__ __forceinline__ int32_t block_scan_exclusive_i32(
    int32_t val, int32_t* s_wsums, int32_t& total_out
) {
    constexpr int kWaves = kWavesPerBlock<BlockSize>;
    const int tid  = int(threadIdx.x);
    const int lane = tid & kWarpMask;
    const int wave = tid >> kWarpShift;
    int32_t x = val;
    #pragma unroll
    for (int off = 1; off < kWarpSize; off <<= 1) {
        const int32_t y = __shfl_up(x, off, kWarpSize);
        if (lane >= off) x += y;
    }
    if (lane == kWarpSize - 1) s_wsums[wave] = x;
    __syncthreads();
    int32_t w_off = 0;
    int32_t tot   = 0;
    #pragma unroll
    for (int w = 0; w < kWaves; ++w) {
        if (w < wave) w_off += s_wsums[w];
        tot += s_wsums[w];
    }
    __syncthreads();
    total_out = tot;
    return (x - val) + w_off;
}

__device__ __forceinline__ float dot32_bf16_mxfp4(
    const uint16_t* x_blk, const uint8_t* w_blk16, uint8_t sc_u8, int valid_elems
) {
    float b = 0.0f;
    const int n_bytes = (valid_elems + 1) >> 1;
    for (int j = 0; j < n_bytes; ++j) {
        float w0, w1;
        fp4_e2m1_pair_to_f32(w_blk16[j], w0, w1);
        const int k0 = j * 2;
        b = fmaf(bf16_to_f32(x_blk[k0]), w0, b);
        if (k0 + 1 < valid_elems) {
            b = fmaf(bf16_to_f32(x_blk[k0 + 1]), w1, b);
        }
    }
    return b * ue8m0_to_f32(sc_u8);
}

// ============================================================================
// 1. Single-Launch Fused Router GEMM + Score + Text/VL Bias + TopK (Wave32/64)
//    1 CTA/token (256 threads), supports E <= 1024, topk <= 32, all 3 score modes.
// ============================================================================
template <int SCORE_MODE>
__global__ __launch_bounds__(256)
void dsv41_router_gemm_topk_fused_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float*    __restrict__ bias_text_f32,
    const float*    __restrict__ bias_vl_f32,
    const int32_t*  __restrict__ vis_map,
    int32_t*        __restrict__ topk_ids,
    float*          __restrict__ topk_weights,
    int32_t T, int32_t H, int32_t E, int32_t topk, float routed_scale
) {
    constexpr int kWaves = kWavesPerBlock<256>;
    const int tok = int(blockIdx.x);
    if (tok >= T) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const int eff_E = (E <= 1024) ? E : 1024;

    __shared__ float    s_logits[1024];
    __shared__ float    s_weights[1024];
    __shared__ uint64_t s_pk[1024];
    __shared__ float    s_wf[kWaves];
    __shared__ uint64_t s_wu[kWaves];
    __shared__ int32_t  s_sel_e[32];
    __shared__ float    s_sel_w[32];

    const uint16_t* x_row = x_bf16 + int64_t(tok) * H;
    for (int e = wave; e < eff_E; e += kWaves) {
        const uint16_t* w_row = gate_w_bf16 + int64_t(e) * H;
        float acc = 0.0f;
        for (int k = lane; k < H; k += kWarpSize) {
            acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(w_row[k]), acc);
        }
        acc = warp_sum_f32(acc);
        if (lane == 0) s_logits[e] = acc;
    }
    __syncthreads();

    const bool use_vl = (vis_map != nullptr && vis_map[tok] >= 0 && bias_vl_f32 != nullptr);
    const float* bias = use_vl ? bias_vl_f32 : bias_text_f32;

    if constexpr (SCORE_MODE == SYBILA_ROUTER_SOFTMAX) {
        float lmax = -3.402823466e38f;
        for (int e = tid; e < eff_E; e += 256) {
            float v = s_logits[e];
            if (!isfinite(v)) v = (v > 0.0f) ? 80.0f : -3.402823466e38f;
            s_logits[e] = v;
            lmax = fmaxf(lmax, v);
        }
        lmax = block_max_f32<256>(lmax, s_wf);

        float lsum = 0.0f;
        for (int e = tid; e < eff_E; e += 256) {
            const float p = expf(s_logits[e] - lmax);
            s_weights[e] = p;
            lsum += p;
        }
        lsum = block_sum_f32<256>(lsum, s_wf);
        const float inv = (lsum > 0.0f && isfinite(lsum)) ? (1.0f / lsum) : 0.0f;
        for (int e = tid; e < eff_E; e += 256) {
            const float p  = s_weights[e] * inv;
            const float ky = (bias != nullptr) ? (p + bias[e]) : p;
            s_weights[e] = p;
            s_pk[e] = pack_router_key_exp(isfinite(ky) ? ky : -3.402823466e38f, e);
        }
    } else if constexpr (SCORE_MODE == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
        for (int e = tid; e < eff_E; e += 256) {
            const float raw    = s_logits[e];
            const float sc_raw = isnan(raw) ? 0.0f : safe_sigmoid_f32(raw);
            const float sc     = isfinite(sc_raw) ? sc_raw : 0.0f;
            const float ky_raw = (bias != nullptr) ? (sc + bias[e]) : sc;
            s_weights[e] = sc;
            s_pk[e] = pack_router_key_exp(isfinite(ky_raw) ? ky_raw : -3.402823466e38f, e);
        }
    } else {
        // SYBILA_ROUTER_SQRTSOFTPLUS_BIAS (canonical DSV4.1)
        for (int e = tid; e < eff_E; e += 256) {
            const float x      = s_logits[e];
            const float sp     = isnan(x) ? 0.0f : safe_softplus_f32(x);
            const float wt_raw = sqrtf(fmaxf(sp, 0.0f));
            const float wt     = isfinite(wt_raw) ? wt_raw : 0.0f;
            const float bv     = (bias != nullptr) ? bias[e] : 0.0f;
            const float ky_raw = wt + bv;
            s_weights[e] = wt;
            s_pk[e] = pack_router_key_exp(isfinite(ky_raw) ? ky_raw : -1.0e30f, e);
        }
    }
    __syncthreads();

    const int k_cap = (topk <= 32) ? topk : 32;
    const int K_eff = (k_cap <= eff_E) ? k_cap : eff_E;

    for (int k = 0; k < K_eff; ++k) {
        uint64_t best = 0ULL;
        for (int e = tid; e < eff_E; e += 256) {
            const uint64_t cand = s_pk[e];
            if (cand > best) best = cand;
        }
        const uint64_t g = block_max_u64<256>(best, s_wu);
        if (tid == 0) {
            const int32_t be = (g != 0ULL) ? unpack_router_exp(g) : 0;
            s_sel_e[k] = be;
            s_sel_w[k] = s_weights[be];
            s_pk[be]   = 0ULL;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_eff; ++k) wsum += s_sel_w[k];
        const float scale = (wsum > 0.0f && isfinite(wsum)) ? (routed_scale / wsum) : 0.0f;
        int32_t* oid = topk_ids     + int64_t(tok) * topk;
        float*   owt = topk_weights + int64_t(tok) * topk;
        for (int k = 0; k < K_eff; ++k) {
            oid[k] = s_sel_e[k];
            const float wv = s_sel_w[k] * scale;
            const float wf = isfinite(wv) ? wv : 0.0f;
            if constexpr (SCORE_MODE == SYBILA_ROUTER_SOFTMAX) {
                owt[k] = bf16_to_f32(f32_to_bf16_rne(wf));
            } else {
                owt[k] = wf;
            }
        }
        for (int k = K_eff; k < topk; ++k) {
            oid[k] = -1;
            owt[k] = 0.0f;
        }
    }
}

// ============================================================================
// 2. Single-CTA Decode Expert Deduplication Planner (EP & non-EP, Wave32/64)
//    Groups active local (tok, k) slots by unique local expert ID e in
//    [0, ep_exp_count). Supports ep_exp_count <= 512 (fast parallel scan)
//    and arbitrary ep_exp_count > 512 (fallback).
// ============================================================================
__global__ __launch_bounds__(256)
void moe_dedup_plan_empty_kernel(
    int32_t  max_unique_exps,
    int32_t* __restrict__ unique_exp_ids,
    int32_t* __restrict__ unique_exp_offs,
    int32_t* __restrict__ unique_exp_cnts,
    int32_t* __restrict__ num_unique_exps_dev
) {
    const int tid = int(threadIdx.x);
    if (tid == 0 && num_unique_exps_dev != nullptr) {
        num_unique_exps_dev[0] = 0;
    }
    for (int i = tid; i < max_unique_exps; i += 256) {
        if (unique_exp_ids != nullptr)  unique_exp_ids[i]  = -1;
        if (unique_exp_offs != nullptr) unique_exp_offs[i] = 0;
        if (unique_exp_cnts != nullptr) unique_exp_cnts[i] = 0;
    }
}

__global__ __launch_bounds__(512)
void moe_dedup_plan_512_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t        total_slots,
    int32_t        ep_exp_start,
    int32_t        ep_exp_count,
    int32_t        max_unique_exps,
    int32_t*       __restrict__ unique_exp_ids,
    int32_t*       __restrict__ unique_exp_offs,
    int32_t*       __restrict__ unique_exp_cnts,
    int32_t*       __restrict__ sorted_slots,
    int32_t*       __restrict__ num_unique_exps_dev
) {
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_wsums[kWavesPerBlock<512>];

    s_cnt[tid] = 0;
    s_cur[tid] = -1;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 512) {
        const int32_t eid = topk_ids[i];
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) atomicAdd(&s_cnt[rel], 1);
        }
    }
    __syncthreads();

    const int32_t cnt = (tid < ep_exp_count) ? s_cnt[tid] : 0;
    int32_t total_valid = 0;
    const int32_t off = block_scan_exclusive_i32<512>(cnt, s_wsums, total_valid);
    (void)total_valid;

    const int32_t is_active = (cnt > 0) ? 1 : 0;
    int32_t total_unique = 0;
    const int32_t u_idx = block_scan_exclusive_i32<512>(is_active, s_wsums, total_unique);

    const int32_t eff_unique = (total_unique < max_unique_exps) ? total_unique : max_unique_exps;

    if (cnt > 0 && u_idx < max_unique_exps) {
        unique_exp_ids[u_idx]  = tid;
        unique_exp_offs[u_idx] = off;
        unique_exp_cnts[u_idx] = cnt;
        s_cur[tid]             = off;
    }
    if (tid == 0) {
        num_unique_exps_dev[0] = eff_unique;
    }
    for (int i = eff_unique + tid; i < max_unique_exps; i += 512) {
        unique_exp_ids[i]  = -1;
        unique_exp_offs[i] = 0;
        unique_exp_cnts[i] = 0;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 512) {
        const int32_t eid = topk_ids[i];
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count && s_cur[rel] >= 0) {
                const int32_t pos = atomicAdd(&s_cur[rel], 1);
                sorted_slots[pos] = i;
            }
        }
    }
}

// Single-CTA general fallback for ep_exp_count > 512 (arbitrary E, up to 1024 active slots in LDS).
__global__ __launch_bounds__(256)
void moe_dedup_plan_large_e_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t        total_slots,
    int32_t        ep_exp_start,
    int32_t        ep_exp_count,
    int32_t        max_unique_exps,
    int32_t*       __restrict__ unique_exp_ids,
    int32_t*       __restrict__ unique_exp_offs,
    int32_t*       __restrict__ unique_exp_cnts,
    int32_t*       __restrict__ sorted_slots,
    int32_t*       __restrict__ num_unique_exps_dev
) {
    if (threadIdx.x != 0) return;
    int32_t n_valid = 0;
    // Collect valid (rel_exp, slot) via insertion sort into sorted_slots + temp unique arrays.
    // For decode (total_slots <= 1024), fast in-place grouping with zero extra global scratch.
    int32_t n_unique = 0;
    for (int32_t i = 0; i < total_slots; ++i) {
        const int32_t eid = topk_ids[i];
        if (eid < ep_exp_start) continue;
        const int32_t rel = eid - ep_exp_start;
        if (rel >= ep_exp_count) continue;
        int32_t found = -1;
        for (int32_t u = 0; u < n_unique; ++u) {
            if (unique_exp_ids[u] == rel) { found = u; break; }
        }
        if (found >= 0) {
            unique_exp_cnts[found] += 1;
        } else if (n_unique < max_unique_exps) {
            // Keep ascending order by local expert ID
            int32_t ins = n_unique;
            while (ins > 0 && unique_exp_ids[ins - 1] > rel) {
                unique_exp_ids[ins]  = unique_exp_ids[ins - 1];
                unique_exp_cnts[ins] = unique_exp_cnts[ins - 1];
                --ins;
            }
            unique_exp_ids[ins]  = rel;
            unique_exp_cnts[ins] = 1;
            ++n_unique;
        }
    }
    int32_t off = 0;
    for (int32_t u = 0; u < n_unique; ++u) {
        unique_exp_offs[u] = off;
        off += unique_exp_cnts[u];
    }
    n_valid = off;
    (void)n_valid;
    for (int32_t u = n_unique; u < max_unique_exps; ++u) {
        unique_exp_ids[u]  = -1;
        unique_exp_offs[u] = 0;
        unique_exp_cnts[u] = 0;
    }
    num_unique_exps_dev[0] = n_unique;

    // Reset counts temporarily as write cursors, then restore.
    for (int32_t u = 0; u < n_unique; ++u) unique_exp_cnts[u] = 0;
    for (int32_t i = 0; i < total_slots; ++i) {
        const int32_t eid = topk_ids[i];
        if (eid < ep_exp_start) continue;
        const int32_t rel = eid - ep_exp_start;
        if (rel >= ep_exp_count) continue;
        int32_t lo = 0, hi = n_unique - 1;
        while (lo <= hi) {
            const int32_t mid = (lo + hi) >> 1;
            const int32_t v = unique_exp_ids[mid];
            if (v == rel) {
                sorted_slots[unique_exp_offs[mid] + unique_exp_cnts[mid]] = i;
                unique_exp_cnts[mid] += 1;
                break;
            } else if (v < rel) {
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
    }
}

// ============================================================================
// 3. Deduplicated MXFP4 W13 + Clamped SwiGLU (Wave32/64 Portable)
//    Streams each unique local expert's MXFP4 W13 block ONCE across up to 8
//    tokens sharing that expert! Supports ANY inter_local (288, 2304, etc.).
// ============================================================================
__global__ __launch_bounds__(256)
void moe_mxfp4_dedup_w1_swiglu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w13_u8,
    const uint8_t*  __restrict__ s13_u8,
    const int32_t*  __restrict__ unique_exp_ids,
    const int32_t*  __restrict__ unique_exp_offs,
    const int32_t*  __restrict__ unique_exp_cnts,
    const int32_t*  __restrict__ sorted_slots,
    const int32_t*  __restrict__ num_unique_exps_dev,
    uint16_t*       __restrict__ inter_bf16,
    int32_t num_tokens, int32_t in_dim, int32_t inter_local, int32_t topk, float swiglu_limit
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves        = kWavesPerBlock<256>;
    const int u_idx = int(blockIdx.y);
    if (u_idx >= num_unique_exps_dev[0]) return;

    const int32_t exp = unique_exp_ids[u_idx];
    const int32_t off = unique_exp_offs[u_idx];
    const int32_t cnt = unique_exp_cnts[u_idx];
    if (exp < 0 || cnt <= 0) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const int n0   = int(blockIdx.x) * kRowsPerBlock;

    const int row_bytes = in_dim >> 1;
    const int nblocks   = (in_dim + 31) >> 5;

    __shared__ int32_t s_slots[8];
    __shared__ int32_t s_tok[8];

    for (int m0 = 0; m0 < cnt; m0 += 8) {
        const int mc = ((cnt - m0) < 8) ? (cnt - m0) : 8;
        if (tid < 8) {
            if (tid < mc) {
                const int32_t sl  = sorted_slots[off + m0 + tid];
                const int32_t tok = (sl >= 0) ? (sl / topk) : -1;
                s_slots[tid] = sl;
                s_tok[tid]   = (tok >= 0 && tok < num_tokens) ? tok : -1;
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
            }
        }
        __syncthreads();

        for (int r = wave; r < kRowsPerBlock; r += kWaves) {
            const int n = n0 + r;
            if (n >= inter_local) break;

            const int64_t rg = int64_t(exp) * (2 * int64_t(inter_local)) + n;
            const int64_t ru = rg + inter_local;
            const uint8_t* wg = w13_u8 + rg * row_bytes;
            const uint8_t* sg = s13_u8 + rg * nblocks;
            const uint8_t* wu = w13_u8 + ru * row_bytes;
            const uint8_t* su = s13_u8 + ru * nblocks;

            float acc_g[8];
            float acc_u[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

            for (int blk = lane; blk < nblocks; blk += kWarpSize) {
                const int k0  = blk << 5;
                const int rem = (k0 + 32 <= in_dim) ? 32 : (in_dim - k0);
                const uint8_t* wgb = wg + blk * 16;
                const uint8_t  scg = sg[blk];
                const uint8_t* wub = wu + blk * 16;
                const uint8_t  scu = su[blk];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < mc) {
                        const int32_t tok = s_tok[i];
                        if (tok >= 0) {
                            const uint16_t* xp = x_bf16 + int64_t(tok) * in_dim + k0;
                            acc_g[i] += dot32_bf16_mxfp4(xp, wgb, scg, rem);
                            acc_u[i] += dot32_bf16_mxfp4(xp, wub, scu, rem);
                        }
                    }
                }
            }

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < mc) {
                    const float g = warp_sum_f32(acc_g[i]);
                    const float u = warp_sum_f32(acc_u[i]);
                    const int32_t sl = s_slots[i];
                    if (lane == 0 && sl >= 0) {
                        inter_bf16[int64_t(sl) * inter_local + n] =
                            swiglu_clamped_f32_to_bf16(g, u, swiglu_limit);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. Deduplicated MXFP4 W2 + Weighted FP32 Reduce (Wave32/64 Portable)
//    Streams each unique local expert's MXFP4 W2 block ONCE across up to 8
//    tokens sharing that expert! Supports full inter_local=2304 & 288.
//    Host launcher ALWAYS zero-initializes out_f32 beforehand (0-local safe!).
// ============================================================================
__global__ __launch_bounds__(256)
void moe_mxfp4_dedup_w2_reduce_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_u8,
    const uint8_t*  __restrict__ s2_u8,
    const int32_t*  __restrict__ unique_exp_ids,
    const int32_t*  __restrict__ unique_exp_offs,
    const int32_t*  __restrict__ unique_exp_cnts,
    const int32_t*  __restrict__ sorted_slots,
    const float*    __restrict__ topk_weights,
    const int32_t*  __restrict__ num_unique_exps_dev,
    float*          __restrict__ out_f32,
    int32_t num_tokens, int32_t out_dim, int32_t inter_local, int32_t topk
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves        = kWavesPerBlock<256>;
    const int u_idx = int(blockIdx.y);
    if (u_idx >= num_unique_exps_dev[0]) return;

    const int32_t exp = unique_exp_ids[u_idx];
    const int32_t off = unique_exp_offs[u_idx];
    const int32_t cnt = unique_exp_cnts[u_idx];
    if (exp < 0 || cnt <= 0) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const int n0   = int(blockIdx.x) * kRowsPerBlock;

    const int row_bytes = inter_local >> 1;
    const int nblocks   = (inter_local + 31) >> 5;

    __shared__ int32_t s_slots[8];
    __shared__ int32_t s_tok[8];
    __shared__ float   s_tw[8];

    for (int m0 = 0; m0 < cnt; m0 += 8) {
        const int mc = ((cnt - m0) < 8) ? (cnt - m0) : 8;
        if (tid < 8) {
            if (tid < mc) {
                const int32_t sl  = sorted_slots[off + m0 + tid];
                const int32_t tok = (sl >= 0) ? (sl / topk) : -1;
                s_slots[tid] = sl;
                s_tok[tid]   = (tok >= 0 && tok < num_tokens) ? tok : -1;
                s_tw[tid]    = (sl >= 0) ? topk_weights[sl] : 0.0f;
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
                s_tw[tid]    = 0.0f;
            }
        }
        __syncthreads();

        for (int r = wave; r < kRowsPerBlock; r += kWaves) {
            const int n = n0 + r;
            if (n >= out_dim) break;

            const int64_t ridx   = int64_t(exp) * out_dim + n;
            const uint8_t* w_row = w2_u8 + ridx * row_bytes;
            const uint8_t* s_row = s2_u8 + ridx * nblocks;

            float acc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

            for (int blk = lane; blk < nblocks; blk += kWarpSize) {
                const int k0  = blk << 5;
                const int rem = (k0 + 32 <= inter_local) ? 32 : (inter_local - k0);
                const uint8_t* wb = w_row + blk * 16;
                const uint8_t  sc = s_row[blk];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (i < mc) {
                        const int32_t sl = s_slots[i];
                        if (sl >= 0) {
                            acc[i] += dot32_bf16_mxfp4(
                                inter_bf16 + int64_t(sl) * inter_local + k0, wb, sc, rem);
                        }
                    }
                }
            }

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < mc) {
                    const float sum = warp_sum_f32(acc[i]);
                    const int32_t tok = s_tok[i];
                    if (lane == 0 && tok >= 0) {
                        atomicAdd(&out_f32[int64_t(tok) * out_dim + n], sum * s_tw[i]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

} // namespace

// ============================================================================
// Public Tier-0 Generic Entry Points (4 ops)
// ============================================================================

void sybila_dsv41_router_gemm_topk_fused(
    const void*    x_bf16,
    const void*    gate_w_bf16,
    const float*   bias_text_f32,
    const float*   bias_vl_f32,
    const int32_t* vis_map,
    float*         logits_scratch_f32,
    uint32_t*      done_cnt_u32,
    int32_t*       topk_ids,
    float*         topk_weights,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        num_experts,
    int32_t        topk,
    int32_t        score_mode,
    float          routed_scale,
    hipStream_t    stream
) {
    (void)logits_scratch_f32;
    (void)done_cnt_u32;
    if (num_tokens <= 0 || hidden_size <= 0 || num_experts <= 0 || topk <= 0 ||
        x_bf16 == nullptr || gate_w_bf16 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(num_tokens));
    const auto* xp = static_cast<const uint16_t*>(x_bf16);
    const auto* wp = static_cast<const uint16_t*>(gate_w_bf16);

    if (score_mode == SYBILA_ROUTER_SOFTMAX) {
        dsv41_router_gemm_topk_fused_kernel<SYBILA_ROUTER_SOFTMAX><<<grid, 256, 0, stream>>>(
            xp, wp, bias_text_f32, bias_vl_f32, vis_map,
            topk_ids, topk_weights, num_tokens, hidden_size, num_experts, topk, routed_scale);
    } else if (score_mode == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
        dsv41_router_gemm_topk_fused_kernel<SYBILA_ROUTER_NORM_SIGMOID_BIAS><<<grid, 256, 0, stream>>>(
            xp, wp, bias_text_f32, bias_vl_f32, vis_map,
            topk_ids, topk_weights, num_tokens, hidden_size, num_experts, topk, routed_scale);
    } else {
        dsv41_router_gemm_topk_fused_kernel<SYBILA_ROUTER_SQRTSOFTPLUS_BIAS><<<grid, 256, 0, stream>>>(
            xp, wp, bias_text_f32, bias_vl_f32, vis_map,
            topk_ids, topk_weights, num_tokens, hidden_size, num_experts, topk, routed_scale);
    }
}

void sybila_moe_dedup_plan_decode(
    const int32_t* topk_ids,
    int32_t        num_tokens,
    int32_t        topk,
    int32_t        ep_exp_start,
    int32_t        ep_exp_count,
    int32_t        max_unique_exps,
    int32_t*       unique_exp_ids,
    int32_t*       unique_exp_offs,
    int32_t*       unique_exp_cnts,
    int32_t*       sorted_slots,
    int32_t*       num_unique_exps_dev,
    hipStream_t    stream
) {
    if (num_unique_exps_dev == nullptr) return;
    if (topk_ids == nullptr || num_tokens <= 0 || topk <= 0 ||
        ep_exp_start < 0 || ep_exp_count <= 0 || max_unique_exps <= 0 ||
        unique_exp_ids == nullptr || unique_exp_offs == nullptr ||
        unique_exp_cnts == nullptr || sorted_slots == nullptr) {
        moe_dedup_plan_empty_kernel<<<1, 256, 0, stream>>>(
            (max_unique_exps > 0 ? max_unique_exps : 0),
            unique_exp_ids, unique_exp_offs, unique_exp_cnts, num_unique_exps_dev);
        return;
    }

    const int64_t total_slots_i64 = int64_t(num_tokens) * int64_t(topk);
    if (total_slots_i64 <= 0 || total_slots_i64 > 0x7FFFFFFFLL) return;
    const int32_t total_slots = static_cast<int32_t>(total_slots_i64);

    if (ep_exp_count <= 512) {
        moe_dedup_plan_512_kernel<<<1, 512, 0, stream>>>(
            topk_ids, total_slots, ep_exp_start, ep_exp_count, max_unique_exps,
            unique_exp_ids, unique_exp_offs, unique_exp_cnts, sorted_slots, num_unique_exps_dev);
    } else {
        moe_dedup_plan_large_e_kernel<<<1, 256, 0, stream>>>(
            topk_ids, total_slots, ep_exp_start, ep_exp_count, max_unique_exps,
            unique_exp_ids, unique_exp_offs, unique_exp_cnts, sorted_slots, num_unique_exps_dev);
    }
}

void sybila_moe_mxfp4_dedup_w1_swiglu(
    const void*    x_bf16,
    const uint8_t* w13_u8,
    const uint8_t* s13_u8,
    const int32_t* unique_exp_ids,
    const int32_t* unique_exp_offs,
    const int32_t* unique_exp_cnts,
    const int32_t* sorted_slots,
    const int32_t* num_unique_exps_dev,
    int32_t        max_unique_exps,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    float          swiglu_limit,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || in_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        max_unique_exps <= 0 ||
        x_bf16 == nullptr || w13_u8 == nullptr || s13_u8 == nullptr ||
        unique_exp_ids == nullptr || unique_exp_offs == nullptr ||
        unique_exp_cnts == nullptr || sorted_slots == nullptr ||
        num_unique_exps_dev == nullptr || inter_bf16 == nullptr) {
        return;
    }
    const dim3 grid(static_cast<unsigned>((inter_local + 7) / 8),
                    static_cast<unsigned>(max_unique_exps));
    moe_mxfp4_dedup_w1_swiglu_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), w13_u8, s13_u8,
        unique_exp_ids, unique_exp_offs, unique_exp_cnts, sorted_slots, num_unique_exps_dev,
        static_cast<uint16_t*>(inter_bf16),
        num_tokens, in_dim, inter_local, topk, swiglu_limit);
}

void sybila_moe_mxfp4_dedup_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* unique_exp_ids,
    const int32_t* unique_exp_offs,
    const int32_t* unique_exp_cnts,
    const int32_t* sorted_slots,
    const float*   topk_weights,
    const int32_t* num_unique_exps_dev,
    int32_t        max_unique_exps,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || out_dim <= 0 || out_f32 == nullptr) return;
    // Guarantee exact 0.0f on all tokens (including 0-local-expert tokens & num_unique == 0!)
    (void)hipMemsetAsync(
        out_f32, 0, static_cast<size_t>(num_tokens) * static_cast<size_t>(out_dim) * sizeof(float),
        stream);

    if (inter_local <= 0 || topk <= 0 || max_unique_exps <= 0 ||
        inter_bf16 == nullptr || w2_u8 == nullptr || s2_u8 == nullptr ||
        unique_exp_ids == nullptr || unique_exp_offs == nullptr ||
        unique_exp_cnts == nullptr || sorted_slots == nullptr ||
        topk_weights == nullptr || num_unique_exps_dev == nullptr) {
        return;
    }

    const dim3 grid(static_cast<unsigned>((out_dim + 7) / 8),
                    static_cast<unsigned>(max_unique_exps));
    moe_mxfp4_dedup_w2_reduce_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(inter_bf16), w2_u8, s2_u8,
        unique_exp_ids, unique_exp_offs, unique_exp_cnts, sorted_slots,
        topk_weights, num_unique_exps_dev, out_f32,
        num_tokens, out_dim, inter_local, topk);
}

} // namespace sybila::kernels::generic
