// ============================================================================
// sybila_core (generic): Portable Pure-HIP MoE Router, Planner & MXFP4 Kernels
//
// 100% Portable (CDNA2/3/4 Wave64 + RDNA3/4 Wave32):
//   - ZERO MFMA, ZERO inline assembly, ZERO hardcoded Wave64.
//   - Router: Softmax / NormSigmoid+Bias / SqrtSoftplus+Bias + NaN/+Inf guard
//     + topk>32 tail zero/(-1) guard (SEC 7E!).
//   - Planner: Wave32+Wave64 exclusive scan + clamped tile_m in [1..32].
//   - MXFP4 E2M1 + UE8M0: Clamped-ReLU2, SwiGLU, Clamped-SwiGLU, decode & grouped.
// ============================================================================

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

__device__ __forceinline__ uint64_t pack_router_key_exp(float key, int32_t e) {
    uint32_t ord;
    if (isnan(key)) {
        ord = 1u;
    } else {
        if (key == 0.0f) key = 0.0f;
        const uint32_t u = __builtin_bit_cast(uint32_t, key);
        ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        if (ord == 0u) ord = 1u; // 0ULL strictly reserved for "already picked"
    }
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0x7FFFFFFFu - static_cast<uint32_t>(e));
}

__device__ __forceinline__ int32_t unpack_router_exp(uint64_t packed) {
    return static_cast<int32_t>(0x7FFFFFFFu - static_cast<uint32_t>(packed));
}

__device__ __forceinline__ uint16_t clamped_relu2_moe_f32_to_bf16(float x, float clamp_scale, float inv_scale) {
    if (isnan(x)) return 0x7FC0u;
    if (x <= 0.0f) return 0u;
    const float x_bf16 = bf16_to_f32(f32_to_bf16_rne(x));
    const float c      = clamp_scale * tanhf(x_bf16 * inv_scale);
    const float c_bf16 = bf16_to_f32(f32_to_bf16_rne(c));
    const float r      = (c_bf16 > 0.0f) ? c_bf16 : (isnan(c_bf16) ? c_bf16 : 0.0f);
    return f32_to_bf16_rne(r * r);
}

__device__ __forceinline__ uint16_t swiglu_moe_f32_to_bf16(float g, float u, bool clamped, float limit) {
    if (clamped && limit > 0.0f) {
        if (g > limit)  g = limit;
        if (u > limit)  u = limit;
        if (u < -limit) u = -limit;
    }
    return f32_to_bf16_rne(safe_silu_f32(g) * u);
}

// ============================================================================
// 1. Unified Router GEMM + Score + Bias + TopK (ALL 3 Model Families, Wave32/64)
// ============================================================================
__global__ __launch_bounds__(256)
void moe_router_universal_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float*    __restrict__ router_biases_f32,
    int32_t*        __restrict__ topk_ids,
    float*          __restrict__ topk_weights,
    int32_t T, int32_t H, int32_t E, int32_t topk,
    int32_t score_mode, int32_t norm_topk_prob, float routed_scale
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

    // Score evaluation across all 256 threads
    if (score_mode == SYBILA_ROUTER_SOFTMAX) {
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
            const float ky = (router_biases_f32 != nullptr) ? (p + router_biases_f32[e]) : p;
            s_weights[e] = p;
            s_pk[e] = pack_router_key_exp(isfinite(ky) ? ky : -3.402823466e38f, e);
        }
    } else if (score_mode == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
        for (int e = tid; e < eff_E; e += 256) {
            const float raw = s_logits[e];
            const float sc_raw = isnan(raw) ? 0.0f : safe_sigmoid_f32(raw);
            const float sc = isfinite(sc_raw) ? sc_raw : 0.0f;
            const float ky_raw = (router_biases_f32 != nullptr) ? (sc + router_biases_f32[e]) : sc;
            s_weights[e] = sc;
            s_pk[e] = pack_router_key_exp(isfinite(ky_raw) ? ky_raw : -3.402823466e38f, e);
        }
    } else {
        // SYBILA_ROUTER_SQRTSOFTPLUS_BIAS (DSV4.1)
        for (int e = tid; e < eff_E; e += 256) {
            const float x  = s_logits[e];
            const float sp = isnan(x) ? 0.0f : safe_softplus_f32(x);
            const float wt_raw = sqrtf(fmaxf(sp, 0.0f));
            const float wt = isfinite(wt_raw) ? wt_raw : 0.0f;
            const float bv = (router_biases_f32 != nullptr) ? router_biases_f32[e] : 0.0f;
            const float ky_raw = wt + bv;
            s_weights[e] = wt;
            s_pk[e] = pack_router_key_exp(isfinite(ky_raw) ? ky_raw : -1.0e30f, e);
        }
    }
    __syncthreads();

    // Deterministic Top-K (capped at 32; tail [32..topk-1] gets id=-1, weight=0.0f per SEC 7E!)
    const int k_cap = (topk <= 32) ? topk : 32;
    const int K_eff = (k_cap <= eff_E) ? k_cap : eff_E;

    __shared__ int32_t s_sel_e[32];
    __shared__ float   s_sel_w[32];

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
        float scale = routed_scale;
        if (norm_topk_prob) {
            const float denom = (wsum > 0.0f)
                ? wsum
                : ((score_mode == SYBILA_ROUTER_SQRTSOFTPLUS_BIAS) ? 1.0f : 0.0f);
            scale = (denom > 0.0f && isfinite(denom)) ? (routed_scale / denom) : 0.0f;
        }
        int32_t* oid = topk_ids     + int64_t(tok) * topk;
        float*   owt = topk_weights + int64_t(tok) * topk;
        for (int k = 0; k < K_eff; ++k) {
            oid[k] = s_sel_e[k];
            const float wv = s_sel_w[k] * scale;
            const float wf = isfinite(wv) ? wv : 0.0f;
            owt[k] = (score_mode == SYBILA_ROUTER_SOFTMAX) ? bf16_to_f32(f32_to_bf16_rne(wf)) : wf;
        }
        for (int k = K_eff; k < topk; ++k) {
            oid[k] = -1;
            owt[k] = 0.0f;
        }
    }
}

// ============================================================================
// 2. Unified Grouped MoE Tile Planner (Wave32 + Wave64 exclusive scan!)
// ============================================================================
template <int BlockSize>
__device__ __forceinline__ int block_scan_exclusive_i32(int val, int32_t* s_wsums, int32_t& total_out) {
    constexpr int kWaves = kWavesPerBlock<BlockSize>;
    const int tid  = int(threadIdx.x);
    const int lane = tid & kWarpMask;
    const int wave = tid >> kWarpShift;
    int x = val;
    #pragma unroll
    for (int off = 1; off < kWarpSize; off <<= 1) {
        const int y = __shfl_up(x, off, kWarpSize);
        if (lane >= off) x += y;
    }
    if (lane == kWarpSize - 1) s_wsums[wave] = x;
    __syncthreads();
    int w_off = 0, tot = 0;
    #pragma unroll
    for (int w = 0; w < kWaves; ++w) {
        if (w < wave) w_off += s_wsums[w];
        tot += s_wsums[w];
    }
    __syncthreads();
    total_out = tot;
    return (x - val) + w_off;
}

__global__ __launch_bounds__(512)
void moe_plan_groups_512_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots, int32_t num_experts,
    int32_t* __restrict__ exp_counts, int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ tile_exp_id, int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,  int32_t* __restrict__ num_tiles_out,
    int32_t tile_m
) {
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_wsums[kWavesPerBlock<512>];

    s_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < total_slots; i += 512) {
        const int e = topk_ids[i];
        if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int cnt = (tid < num_experts) ? s_cnt[tid] : 0;
    int32_t total_valid = 0;
    const int off = block_scan_exclusive_i32<512>(cnt, s_wsums, total_valid);

    const int n_tiles_e = (cnt > 0) ? ((cnt + tile_m - 1) / tile_m) : 0;
    int32_t total_tiles = 0;
    const int tile_base = block_scan_exclusive_i32<512>(n_tiles_e, s_wsums, total_tiles);

    if (tid < num_experts) {
        exp_counts[tid]  = cnt;
        exp_offsets[tid] = off;
        s_cur[tid]       = off;
        for (int t = 0; t < n_tiles_e; ++t) {
            const int idx = tile_base + t;
            const int rem = cnt - t * tile_m;
            tile_exp_id[idx] = tid;
            tile_start[idx]  = off + t * tile_m;
            tile_count[idx]  = (rem < tile_m) ? rem : tile_m;
        }
    }
    if (tid == 0) {
        exp_offsets[num_experts] = total_valid;
        num_tiles_out[0]         = total_tiles;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 512) {
        const int e = topk_ids[i];
        if (e >= 0 && e < num_experts) {
            const int pos = atomicAdd(&s_cur[e], 1);
            sorted_slots[pos] = i;
        }
    }
}

__global__ void moe_plan_zero_counts_kernel(int32_t* exp_counts, int32_t num_experts, int32_t* num_tiles_out) {
    const int i = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (i < num_experts) exp_counts[i] = 0;
    if (i == 0) num_tiles_out[0] = 0;
}

__global__ void moe_plan_histogram_kernel(
    const int32_t* __restrict__ topk_ids, int32_t total_slots, int32_t num_experts, int32_t* __restrict__ exp_counts
) {
    const int i = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (i < total_slots) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && e < num_experts) atomicAdd(&exp_counts[e], 1);
    }
}

__global__ void moe_plan_prefix_large_kernel(
    int32_t* __restrict__ exp_counts, int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ tile_exp_id, int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,  int32_t* __restrict__ num_tiles_out,
    int32_t num_experts, int32_t tile_m
) {
    if (threadIdx.x != 0) return;
    int32_t acc_s = 0, acc_t = 0;
    for (int e = 0; e < num_experts; ++e) {
        const int32_t c = exp_counts[e];
        exp_offsets[e] = acc_s;
        exp_counts[e]  = 0;
        const int32_t nt_e = (c > 0) ? ((c + tile_m - 1) / tile_m) : 0;
        for (int k = 0; k < nt_e; ++k) {
            const int32_t rem = c - k * tile_m;
            tile_exp_id[acc_t] = e;
            tile_start[acc_t]  = acc_s + k * tile_m;
            tile_count[acc_t]  = (rem < tile_m) ? rem : tile_m;
            acc_t++;
        }
        acc_s += c;
    }
    exp_offsets[num_experts] = acc_s;
    num_tiles_out[0]         = acc_t;
}

__global__ void moe_plan_scatter_kernel(
    const int32_t* __restrict__ topk_ids, int32_t total_slots, int32_t num_experts,
    const int32_t* __restrict__ exp_offsets, int32_t* __restrict__ exp_cursors, int32_t* __restrict__ sorted_slots
) {
    const int slot = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (slot < total_slots) {
        const int32_t e = topk_ids[slot];
        if (e >= 0 && e < num_experts) {
            const int32_t pos = exp_offsets[e] + atomicAdd(&exp_cursors[e], 1);
            sorted_slots[pos] = slot;
        }
    }
}

__global__ __launch_bounds__(256)
void moe_plan_ep_filter_only_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t ep_exp_start,
    int32_t ep_exp_count,
    int32_t* __restrict__ local_topk_ids_out
) {
    const int32_t stride = int32_t(gridDim.x) * 256;
    for (int32_t i = int32_t(blockIdx.x) * 256 + int32_t(threadIdx.x); i < total_slots; i += stride) {
        const int32_t eid = topk_ids[i];
        int32_t le = -1;
        if (ep_exp_start >= 0 && ep_exp_count > 0 && eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) le = rel;
        }
        local_topk_ids_out[i] = le;
    }
}

__global__ __launch_bounds__(512)
void moe_plan_groups_ep_512_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t ep_exp_start,
    int32_t ep_exp_count,
    int32_t* __restrict__ local_topk_ids_out,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ tile_exp_id,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles_out,
    int32_t tile_m
) {
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_wsums[kWavesPerBlock<512>];

    s_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < total_slots; i += 512) {
        const int32_t eid = topk_ids[i];
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) atomicAdd(&s_cnt[rel], 1);
        }
    }
    __syncthreads();

    const int cnt = (tid < ep_exp_count) ? s_cnt[tid] : 0;
    int32_t total_valid = 0;
    const int off = block_scan_exclusive_i32<512>(cnt, s_wsums, total_valid);

    const int n_tiles_e = (cnt > 0) ? ((cnt + tile_m - 1) / tile_m) : 0;
    int32_t total_tiles = 0;
    const int tile_base = block_scan_exclusive_i32<512>(n_tiles_e, s_wsums, total_tiles);

    if (tid < ep_exp_count) {
        exp_counts[tid]  = cnt;
        exp_offsets[tid] = off;
        s_cur[tid]       = off;
        for (int t = 0; t < n_tiles_e; ++t) {
            const int idx = tile_base + t;
            const int rem = cnt - t * tile_m;
            tile_exp_id[idx] = tid;
            tile_start[idx]  = off + t * tile_m;
            tile_count[idx]  = (rem < tile_m) ? rem : tile_m;
        }
    }
    if (tid == 0) {
        exp_offsets[ep_exp_count] = total_valid;
        num_tiles_out[0]          = total_tiles;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 512) {
        const int32_t eid = topk_ids[i];
        int32_t le = -1;
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) le = rel;
        }
        if (local_topk_ids_out != nullptr) local_topk_ids_out[i] = le;
        if (le >= 0) {
            const int pos = atomicAdd(&s_cur[le], 1);
            sorted_slots[pos] = i;
        }
    }
}

__global__ void moe_plan_ep_histogram_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t ep_exp_start,
    int32_t ep_exp_count,
    int32_t* __restrict__ exp_counts
) {
    const int i = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (i < total_slots) {
        const int32_t eid = topk_ids[i];
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) atomicAdd(&exp_counts[rel], 1);
        }
    }
}

__global__ void moe_plan_ep_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t total_slots,
    int32_t ep_exp_start,
    int32_t ep_exp_count,
    int32_t* __restrict__ local_topk_ids_out,
    const int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_cursors,
    int32_t* __restrict__ sorted_slots
) {
    const int slot = int(blockIdx.x) * blockDim.x + int(threadIdx.x);
    if (slot < total_slots) {
        const int32_t eid = topk_ids[slot];
        int32_t le = -1;
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) le = rel;
        }
        if (local_topk_ids_out != nullptr) local_topk_ids_out[slot] = le;
        if (le >= 0) {
            const int32_t pos = exp_offsets[le] + atomicAdd(&exp_cursors[le], 1);
            sorted_slots[pos] = slot;
        }
    }
}

// ============================================================================
// 3. MXFP4 Block-32 Dot Helper (16 bytes = 32 nibbles, exact E2M1 + UE8M0)
// ============================================================================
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
        if (k0 + 1 < valid_elems) b = fmaf(bf16_to_f32(x_blk[k0 + 1]), w1, b);
    }
    return b * ue8m0_to_f32(sc_u8);
}

// ============================================================================
// 4. Decode MXFP4 W1 (Clamped-ReLU2, SwiGLU, Clamped-SwiGLU)
// ============================================================================
template <int ACT_MODE>
__global__ __launch_bounds__(256)
void moe_mxfp4_w1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w1_u8,
    const uint8_t*  __restrict__ s1_u8,
    const int32_t*  __restrict__ topk_ids,
    uint16_t*       __restrict__ inter_bf16,
    int32_t in_dim, int32_t inter_local, int32_t topk,
    float act_param, float inv_param
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int slot = int(blockIdx.x);
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;

    const int tok = slot / topk;
    const int exp = topk_ids[slot];
    const int row_bytes = in_dim >> 1;
    const int nblocks   = (in_dim + 31) >> 5;
    const uint16_t* x_row = x_bf16 + int64_t(tok) * in_dim;

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int n = n0 + r;
        if (n >= inter_local) break;
        if (exp < 0) {
            if (lane == 0) inter_bf16[int64_t(slot) * inter_local + n] = 0u;
            continue;
        }

        if constexpr (ACT_MODE == SYBILA_MOE_ACT_CLAMPED_RELU2) {
            const int64_t row = int64_t(exp) * inter_local + n;
            const uint8_t* w_row = w1_u8 + row * row_bytes;
            const uint8_t* s_row = s1_u8 + row * nblocks;
            float acc = 0.0f;
            for (int blk = lane; blk < nblocks; blk += kWarpSize) {
                const int k0  = blk << 5;
                const int rem = (k0 + 32 <= in_dim) ? 32 : (in_dim - k0);
                acc += dot32_bf16_mxfp4(x_row + k0, w_row + blk * 16, s_row[blk], rem);
            }
            acc = warp_sum_f32(acc);
            if (lane == 0) {
                inter_bf16[int64_t(slot) * inter_local + n] = clamped_relu2_moe_f32_to_bf16(acc, act_param, inv_param);
            }
        } else {
            const int64_t rg = int64_t(exp) * (2 * inter_local) + n;
            const int64_t ru = rg + inter_local;
            const uint8_t* wg = w1_u8 + rg * row_bytes;
            const uint8_t* sg = s1_u8 + rg * nblocks;
            const uint8_t* wu = w1_u8 + ru * row_bytes;
            const uint8_t* su = s1_u8 + ru * nblocks;
            float acc_g = 0.0f, acc_u = 0.0f;
            for (int blk = lane; blk < nblocks; blk += kWarpSize) {
                const int k0  = blk << 5;
                const int rem = (k0 + 32 <= in_dim) ? 32 : (in_dim - k0);
                acc_g += dot32_bf16_mxfp4(x_row + k0, wg + blk * 16, sg[blk], rem);
                acc_u += dot32_bf16_mxfp4(x_row + k0, wu + blk * 16, su[blk], rem);
            }
            acc_g = warp_sum_f32(acc_g);
            acc_u = warp_sum_f32(acc_u);
            if (lane == 0) {
                constexpr bool kClamped = (ACT_MODE == SYBILA_MOE_ACT_SWIGLU_CLAMPED);
                inter_bf16[int64_t(slot) * inter_local + n] = swiglu_moe_f32_to_bf16(acc_g, acc_u, kClamped, act_param);
            }
        }
    }
}

// ============================================================================
// 5. Decode MXFP4 W2 + Zero-Atomic Deterministic Reduce
// ============================================================================
__global__ __launch_bounds__(256)
void moe_mxfp4_w2_reduce_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_u8,
    const uint8_t*  __restrict__ s2_u8,
    const int32_t*  __restrict__ topk_ids,
    const float*    __restrict__ topk_weights,
    float*          __restrict__ out_f32,
    int32_t out_dim, int32_t inter_local, int32_t topk
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int tok  = int(blockIdx.x);
    const int n0   = int(blockIdx.y) * kRowsPerBlock;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;

    const int row_bytes = inter_local >> 1;
    const int nblocks   = (inter_local + 31) >> 5;
    const int32_t* tok_ids = topk_ids     + int64_t(tok) * topk;
    const float*   tok_w   = topk_weights + int64_t(tok) * topk;

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int n = n0 + r;
        if (n >= out_dim) break;

        float total = 0.0f;
        for (int k = 0; k < topk; ++k) {
            const int32_t exp = tok_ids[k];
            if (exp < 0) continue;
            const float wk = tok_w[k];
            const int64_t slot = int64_t(tok) * topk + k;
            const int64_t ridx = int64_t(exp) * out_dim + n;
            const uint16_t* x_row = inter_bf16 + slot * inter_local;
            const uint8_t*  w_row = w2_u8 + ridx * row_bytes;
            const uint8_t*  s_row = s2_u8 + ridx * nblocks;

            float k_dot = 0.0f;
            for (int blk = lane; blk < nblocks; blk += kWarpSize) {
                const int k0  = blk << 5;
                const int rem = (k0 + 32 <= inter_local) ? 32 : (inter_local - k0);
                k_dot += dot32_bf16_mxfp4(x_row + k0, w_row + blk * 16, s_row[blk], rem);
            }
            total = fmaf(wk, k_dot, total);
        }
        total = warp_sum_f32(total);
        if (lane == 0) out_f32[int64_t(tok) * out_dim + n] = total;
    }
}

// ============================================================================
// 6. Grouped MXFP4 W1 (Clamped-ReLU2, SwiGLU, Clamped-SwiGLU)
// ============================================================================
template <int ACT_MODE>
__global__ __launch_bounds__(256)
void moe_mxfp4_grouped_w1_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t*  __restrict__ w1_u8,
    const uint8_t*  __restrict__ s1_u8,
    const int32_t*  __restrict__ sorted_slots,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    uint16_t*       __restrict__ inter_bf16,
    int32_t in_dim, int32_t inter_local, int32_t topk,
    float act_param, float inv_param
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int n_blocks = (inter_local + kRowsPerBlock - 1) / kRowsPerBlock;
    const int lin      = int(blockIdx.x);
    const int tile_idx = lin / n_blocks;
    const int n_blk_id = lin - tile_idx * n_blocks;
    if (tile_idx >= num_tiles_dev[0]) return;

    const int exp   = tile_exp_id[tile_idx];
    const int start = tile_start[tile_idx];
    int       count = tile_count[tile_idx];
    if (exp < 0 || count <= 0) return;
    if (count > 32) count = 32;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const int n0   = n_blk_id * kRowsPerBlock;
    const int row_bytes = in_dim >> 1;
    const int nblocks   = (in_dim + 31) >> 5;

    __shared__ int32_t s_slots[32];
    __shared__ int32_t s_tok[32];
    if (tid < 32) {
        const int32_t sl = (tid < count) ? sorted_slots[start + tid] : -1;
        s_slots[tid] = sl;
        s_tok[tid]   = (sl >= 0) ? (sl / topk) : -1;
    }
    __syncthreads();

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int n = n0 + r;
        if (n >= inter_local) break;

        for (int m0 = 0; m0 < count; m0 += 8) {
            const int mc = (count - m0 < 8) ? (count - m0) : 8;
            if constexpr (ACT_MODE == SYBILA_MOE_ACT_CLAMPED_RELU2) {
                const int64_t row = int64_t(exp) * inter_local + n;
                const uint8_t* w_row = w1_u8 + row * row_bytes;
                const uint8_t* s_row = s1_u8 + row * nblocks;
                float acc[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

                for (int blk = lane; blk < nblocks; blk += kWarpSize) {
                    const int k0  = blk << 5;
                    const int rem = (k0 + 32 <= in_dim) ? 32 : (in_dim - k0);
                    const uint8_t* wb = w_row + blk * 16;
                    const uint8_t  sc = s_row[blk];
                    for (int i = 0; i < mc; ++i) {
                        const int tok = s_tok[m0 + i];
                        if (tok >= 0) acc[i] += dot32_bf16_mxfp4(x_bf16 + int64_t(tok) * in_dim + k0, wb, sc, rem);
                    }
                }
                for (int i = 0; i < mc; ++i) {
                    const float sum = warp_sum_f32(acc[i]);
                    const int sl = s_slots[m0 + i];
                    if (lane == 0 && sl >= 0) {
                        inter_bf16[int64_t(sl) * inter_local + n] = clamped_relu2_moe_f32_to_bf16(sum, act_param, inv_param);
                    }
                }
            } else {
                const int64_t rg = int64_t(exp) * (2 * inter_local) + n;
                const int64_t ru = rg + inter_local;
                const uint8_t* wg = w1_u8 + rg * row_bytes;
                const uint8_t* sg = s1_u8 + rg * nblocks;
                const uint8_t* wu = w1_u8 + ru * row_bytes;
                const uint8_t* su = s1_u8 + ru * nblocks;
                float acc_g[8], acc_u[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) { acc_g[i] = 0.0f; acc_u[i] = 0.0f; }

                for (int blk = lane; blk < nblocks; blk += kWarpSize) {
                    const int k0  = blk << 5;
                    const int rem = (k0 + 32 <= in_dim) ? 32 : (in_dim - k0);
                    const uint8_t* wgb = wg + blk * 16;
                    const uint8_t  scg = sg[blk];
                    const uint8_t* wub = wu + blk * 16;
                    const uint8_t  scu = su[blk];
                    for (int i = 0; i < mc; ++i) {
                        const int tok = s_tok[m0 + i];
                        if (tok >= 0) {
                            const uint16_t* xp = x_bf16 + int64_t(tok) * in_dim + k0;
                            acc_g[i] += dot32_bf16_mxfp4(xp, wgb, scg, rem);
                            acc_u[i] += dot32_bf16_mxfp4(xp, wub, scu, rem);
                        }
                    }
                }
                for (int i = 0; i < mc; ++i) {
                    const float g = warp_sum_f32(acc_g[i]);
                    const float u = warp_sum_f32(acc_u[i]);
                    const int sl = s_slots[m0 + i];
                    if (lane == 0 && sl >= 0) {
                        constexpr bool kClamped = (ACT_MODE == SYBILA_MOE_ACT_SWIGLU_CLAMPED);
                        inter_bf16[int64_t(sl) * inter_local + n] = swiglu_moe_f32_to_bf16(g, u, kClamped, act_param);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 7. Grouped MXFP4 W2 + Weighted Atomic Reduce
//    NOTE: Caller MUST hipMemsetAsync(out_f32, 0, ...) beforehand.
//    num_tiles_dev[0] == 0 is a guaranteed clean no-op (EP zero-match safe).
// ============================================================================
__global__ __launch_bounds__(256)
void moe_mxfp4_grouped_w2_reduce_kernel(
    const uint16_t* __restrict__ inter_bf16,
    const uint8_t*  __restrict__ w2_u8,
    const uint8_t*  __restrict__ s2_u8,
    const int32_t*  __restrict__ sorted_slots,
    const float*    __restrict__ topk_weights,
    const int32_t*  __restrict__ tile_exp_id,
    const int32_t*  __restrict__ tile_start,
    const int32_t*  __restrict__ tile_count,
    const int32_t*  __restrict__ num_tiles_dev,
    float*          __restrict__ out_f32,
    int32_t out_dim, int32_t inter_local, int32_t topk
) {
    constexpr int kRowsPerBlock = 8;
    constexpr int kWaves = kWavesPerBlock<256>;
    const int n_blocks = (out_dim + kRowsPerBlock - 1) / kRowsPerBlock;
    const int lin      = int(blockIdx.x);
    const int tile_idx = lin / n_blocks;
    const int n_blk_id = lin - tile_idx * n_blocks;
    if (tile_idx >= num_tiles_dev[0]) return;

    const int exp   = tile_exp_id[tile_idx];
    const int start = tile_start[tile_idx];
    int       count = tile_count[tile_idx];
    if (exp < 0 || count <= 0) return;
    if (count > 32) count = 32;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> kWarpShift;
    const int lane = tid & kWarpMask;
    const int n0   = n_blk_id * kRowsPerBlock;
    const int row_bytes = inter_local >> 1;
    const int nblocks   = (inter_local + 31) >> 5;

    __shared__ int32_t s_slots[32];
    __shared__ int32_t s_tok[32];
    __shared__ float   s_tw[32];
    if (tid < 32) {
        const int32_t sl = (tid < count) ? sorted_slots[start + tid] : -1;
        s_slots[tid] = sl;
        s_tok[tid]   = (sl >= 0) ? (sl / topk) : -1;
        s_tw[tid]    = (sl >= 0) ? topk_weights[sl] : 0.0f;
    }
    __syncthreads();

    for (int r = wave; r < kRowsPerBlock; r += kWaves) {
        const int n = n0 + r;
        if (n >= out_dim) break;
        const int64_t ridx = int64_t(exp) * out_dim + n;
        const uint8_t* w_row = w2_u8 + ridx * row_bytes;
        const uint8_t* s_row = s2_u8 + ridx * nblocks;

        for (int m0 = 0; m0 < count; m0 += 8) {
            const int mc = (count - m0 < 8) ? (count - m0) : 8;
            float acc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;

            for (int blk = lane; blk < nblocks; blk += kWarpSize) {
                const int k0  = blk << 5;
                const int rem = (k0 + 32 <= inter_local) ? 32 : (inter_local - k0);
                const uint8_t* wb = w_row + blk * 16;
                const uint8_t  sc = s_row[blk];
                for (int i = 0; i < mc; ++i) {
                    const int sl = s_slots[m0 + i];
                    if (sl >= 0) acc[i] += dot32_bf16_mxfp4(inter_bf16 + int64_t(sl) * inter_local + k0, wb, sc, rem);
                }
            }
            for (int i = 0; i < mc; ++i) {
                const float sum = warp_sum_f32(acc[i]);
                const int tok = s_tok[m0 + i];
                if (lane == 0 && tok >= 0) {
                    atomicAdd(&out_f32[int64_t(tok) * out_dim + n], sum * s_tw[m0 + i]);
                }
            }
        }
    }
}

} // namespace

// ============================================================================
// Public Generic Entry Points (8 ops)
// ============================================================================

void sybila_moe_router_topk(
    const void*  x_bf16,
    const void*  gate_w_bf16,
    const float* router_biases_f32,
    int32_t*     topk_ids,
    float*       topk_weights,
    int32_t      num_tokens,
    int32_t      hidden_size,
    int32_t      num_experts,
    int32_t      topk,
    int32_t      score_mode,
    int32_t      norm_topk_prob,
    float        routed_scale,
    hipStream_t  stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || num_experts <= 0 || topk <= 0 ||
        x_bf16 == nullptr || gate_w_bf16 == nullptr || topk_ids == nullptr || topk_weights == nullptr) return;
    moe_router_universal_kernel<<<dim3(static_cast<unsigned>(num_tokens)), 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16),
        static_cast<const uint16_t*>(gate_w_bf16),
        router_biases_f32, topk_ids, topk_weights,
        num_tokens, hidden_size, num_experts, topk, score_mode, norm_topk_prob, routed_scale);
}

void sybila_moe_router_topk10_down_fused(
    const void*  x_bf16,
    const void*  gate_w_bf16,
    const void*  down_w_bf16,
    const float* router_biases_f32,
    float*       logits_scratch_f32,
    int32_t*     topk_ids,
    float*       topk_weights,
    void*        x_latent_bf16,
    int32_t*     done_cnt_i32,
    int32_t      num_tokens,
    float        routed_scale,
    hipStream_t  stream
) {
    (void)logits_scratch_f32;
    if (num_tokens <= 0 || x_bf16 == nullptr || gate_w_bf16 == nullptr || down_w_bf16 == nullptr) return;
    generic::sybila_moe_router_topk(
        x_bf16, gate_w_bf16, router_biases_f32, topk_ids, topk_weights,
        num_tokens, 3072, 512, 10, SYBILA_ROUTER_NORM_SIGMOID_BIAS, 1, routed_scale, stream);
    generic::sybila_gemm_bf16_small_m(
        x_bf16, down_w_bf16, x_latent_bf16, num_tokens, 768, 3072, /*out_is_f32=*/0, /*nt_weights=*/1, stream);
    if (done_cnt_i32 != nullptr) {
        (void)hipMemsetAsync(done_cnt_i32, 0, sizeof(int32_t), stream);
    }
}

void sybila_moe_plan_groups(
    const int32_t* topk_ids,
    int32_t        num_tokens,
    int32_t        topk,
    int32_t        num_experts,
    int32_t*       exp_counts,
    int32_t*       exp_offsets,
    int32_t*       sorted_slots,
    int32_t*       tile_exp_id,
    int32_t*       tile_start,
    int32_t*       tile_count,
    int32_t*       num_tiles_out,
    int32_t        tile_m,
    hipStream_t    stream
) {
    const int32_t tm = (tile_m <= 0) ? 16 : ((tile_m > 32) ? 32 : tile_m);
    if (num_tokens <= 0 || topk <= 0 || num_experts <= 0) {
        if (num_tiles_out != nullptr) (void)hipMemsetAsync(num_tiles_out, 0, sizeof(int32_t), stream);
        return;
    }
    const int32_t total_slots = num_tokens * topk;
    if (num_experts <= 512) {
        moe_plan_groups_512_kernel<<<1, 512, 0, stream>>>(
            topk_ids, total_slots, num_experts,
            exp_counts, exp_offsets, sorted_slots,
            tile_exp_id, tile_start, tile_count, num_tiles_out, tm);
        return;
    }
    const unsigned z_blocks = static_cast<unsigned>((num_experts + 255) / 256);
    const unsigned s_blocks = static_cast<unsigned>((total_slots + 255) / 256);
    moe_plan_zero_counts_kernel<<<z_blocks, 256, 0, stream>>>(exp_counts, num_experts, num_tiles_out);
    moe_plan_histogram_kernel<<<s_blocks, 256, 0, stream>>>(topk_ids, total_slots, num_experts, exp_counts);
    moe_plan_prefix_large_kernel<<<1, 1, 0, stream>>>(
        exp_counts, exp_offsets, tile_exp_id, tile_start, tile_count, num_tiles_out, num_experts, tm);
    moe_plan_scatter_kernel<<<s_blocks, 256, 0, stream>>>(
        topk_ids, total_slots, num_experts, exp_offsets, exp_counts, sorted_slots);
}

void sybila_moe_plan_groups_ep(
    const int32_t* topk_ids,
    int32_t        num_tokens,
    int32_t        topk,
    int32_t        ep_exp_start,
    int32_t        ep_exp_count,
    int32_t*       local_topk_ids_out,
    int32_t*       exp_counts,
    int32_t*       exp_offsets,
    int32_t*       sorted_slots,
    int32_t*       tile_exp_id,
    int32_t*       tile_start,
    int32_t*       tile_count,
    int32_t*       num_tiles_out,
    int32_t        tile_m,
    hipStream_t    stream
) {
    if (topk_ids == nullptr || num_tokens <= 0 || topk <= 0) {
        if (num_tiles_out != nullptr) (void)hipMemsetAsync(num_tiles_out, 0, sizeof(int32_t), stream);
        return;
    }
    const int64_t total_slots_i64 = int64_t(num_tokens) * int64_t(topk);
    if (total_slots_i64 <= 0 || total_slots_i64 > 0x7FFFFFFFLL) return;
    const int32_t total_slots = static_cast<int32_t>(total_slots_i64);

    if (ep_exp_start < 0 || ep_exp_count <= 0) {
        if (local_topk_ids_out != nullptr) {
            const int32_t blocks = (total_slots + 255) / 256;
            const unsigned gx = static_cast<unsigned>((blocks < 65535) ? blocks : 65535);
            moe_plan_ep_filter_only_kernel<<<gx, 256, 0, stream>>>(
                topk_ids, total_slots, ep_exp_start, ep_exp_count, local_topk_ids_out);
        }
        if (num_tiles_out != nullptr) (void)hipMemsetAsync(num_tiles_out, 0, sizeof(int32_t), stream);
        return;
    }

    const bool do_plan = (exp_counts != nullptr && exp_offsets != nullptr &&
                          sorted_slots != nullptr && tile_exp_id != nullptr &&
                          tile_start != nullptr && tile_count != nullptr &&
                          num_tiles_out != nullptr);
    if (!do_plan) {
        if (local_topk_ids_out != nullptr) {
            const int32_t blocks = (total_slots + 255) / 256;
            const unsigned gx = static_cast<unsigned>((blocks < 65535) ? blocks : 65535);
            moe_plan_ep_filter_only_kernel<<<gx, 256, 0, stream>>>(
                topk_ids, total_slots, ep_exp_start, ep_exp_count, local_topk_ids_out);
        }
        return;
    }

    const int32_t tm = (tile_m <= 0) ? 16 : ((tile_m > 32) ? 32 : tile_m);
    if (ep_exp_count <= 512) {
        moe_plan_groups_ep_512_kernel<<<1, 512, 0, stream>>>(
            topk_ids, total_slots, ep_exp_start, ep_exp_count, local_topk_ids_out,
            exp_counts, exp_offsets, sorted_slots,
            tile_exp_id, tile_start, tile_count, num_tiles_out, tm);
        return;
    }

    const unsigned z_blocks = static_cast<unsigned>((ep_exp_count + 255) / 256);
    const unsigned s_blocks = static_cast<unsigned>((total_slots + 255) / 256);
    moe_plan_zero_counts_kernel<<<z_blocks, 256, 0, stream>>>(exp_counts, ep_exp_count, num_tiles_out);
    moe_plan_ep_histogram_kernel<<<s_blocks, 256, 0, stream>>>(
        topk_ids, total_slots, ep_exp_start, ep_exp_count, exp_counts);
    moe_plan_prefix_large_kernel<<<1, 1, 0, stream>>>(
        exp_counts, exp_offsets, tile_exp_id, tile_start, tile_count, num_tiles_out, ep_exp_count, tm);
    moe_plan_ep_scatter_kernel<<<s_blocks, 256, 0, stream>>>(
        topk_ids, total_slots, ep_exp_start, ep_exp_count, local_topk_ids_out,
        exp_offsets, exp_counts, sorted_slots);
}

void sybila_moe_mxfp4_w1(
    const void*    x_bf16,
    const uint8_t* w1_u8,
    const uint8_t* s1_u8,
    const int32_t* topk_ids,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    int32_t        act_mode,
    float          act_param,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || in_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w1_u8 == nullptr || s1_u8 == nullptr || topk_ids == nullptr || inter_bf16 == nullptr) return;
    const int64_t total_slots = int64_t(num_tokens) * int64_t(topk);
    if (total_slots <= 0 || total_slots > 0x7FFFFFFFLL) return;

    const float eff_param = (act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2)
        ? ((act_param > 0.0f) ? act_param : 16.0f) : act_param;
    const float inv_param = (eff_param > 0.0f) ? (1.0f / eff_param) : 0.0f;
    const dim3 grid(static_cast<unsigned>(total_slots), static_cast<unsigned>((inter_local + 7) / 8));

    if (act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2) {
        moe_mxfp4_w1_kernel<SYBILA_MOE_ACT_CLAMPED_RELU2><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), w1_u8, s1_u8, topk_ids,
            static_cast<uint16_t*>(inter_bf16), in_dim, inter_local, topk, eff_param, inv_param);
    } else if (act_mode == SYBILA_MOE_ACT_SWIGLU) {
        moe_mxfp4_w1_kernel<SYBILA_MOE_ACT_SWIGLU><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), w1_u8, s1_u8, topk_ids,
            static_cast<uint16_t*>(inter_bf16), in_dim, inter_local, topk, eff_param, inv_param);
    } else {
        moe_mxfp4_w1_kernel<SYBILA_MOE_ACT_SWIGLU_CLAMPED><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), w1_u8, s1_u8, topk_ids,
            static_cast<uint16_t*>(inter_bf16), in_dim, inter_local, topk, eff_param, inv_param);
    }
}

void sybila_moe_mxfp4_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* topk_ids,
    const float*   topk_weights,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || out_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_u8 == nullptr || s2_u8 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr || out_f32 == nullptr) return;
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((out_dim + 7) / 8));
    moe_mxfp4_w2_reduce_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(inter_bf16), w2_u8, s2_u8, topk_ids, topk_weights,
        out_f32, out_dim, inter_local, topk);
}

void sybila_moe_mxfp4_grouped_w1(
    const void*    x_bf16,
    const uint8_t* w1_u8,
    const uint8_t* s1_u8,
    const int32_t* sorted_slots,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    void*          inter_bf16,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    int32_t        act_mode,
    float          act_param,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || in_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        x_bf16 == nullptr || w1_u8 == nullptr || s1_u8 == nullptr || num_tiles_dev == nullptr || inter_bf16 == nullptr) return;

    const float eff_param = (act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2)
        ? ((act_param > 0.0f) ? act_param : 16.0f) : act_param;
    const float inv_param = (eff_param > 0.0f) ? (1.0f / eff_param) : 0.0f;
    const dim3 grid(static_cast<unsigned>(max_tiles) * static_cast<unsigned>((inter_local + 7) / 8));

    if (act_mode == SYBILA_MOE_ACT_CLAMPED_RELU2) {
        moe_mxfp4_grouped_w1_kernel<SYBILA_MOE_ACT_CLAMPED_RELU2><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), w1_u8, s1_u8, sorted_slots,
            tile_exp_id, tile_start, tile_count, num_tiles_dev,
            static_cast<uint16_t*>(inter_bf16), in_dim, inter_local, topk, eff_param, inv_param);
    } else if (act_mode == SYBILA_MOE_ACT_SWIGLU) {
        moe_mxfp4_grouped_w1_kernel<SYBILA_MOE_ACT_SWIGLU><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), w1_u8, s1_u8, sorted_slots,
            tile_exp_id, tile_start, tile_count, num_tiles_dev,
            static_cast<uint16_t*>(inter_bf16), in_dim, inter_local, topk, eff_param, inv_param);
    } else {
        moe_mxfp4_grouped_w1_kernel<SYBILA_MOE_ACT_SWIGLU_CLAMPED><<<grid, 256, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), w1_u8, s1_u8, sorted_slots,
            tile_exp_id, tile_start, tile_count, num_tiles_dev,
            static_cast<uint16_t*>(inter_bf16), in_dim, inter_local, topk, eff_param, inv_param);
    }
}

void sybila_moe_mxfp4_grouped_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* sorted_slots,
    const float*   topk_weights,
    const int32_t* tile_exp_id,
    const int32_t* tile_start,
    const int32_t* tile_count,
    const int32_t* num_tiles_dev,
    int32_t        max_tiles,
    float*         out_f32,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (max_tiles <= 0 || out_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        inter_bf16 == nullptr || w2_u8 == nullptr || s2_u8 == nullptr || num_tiles_dev == nullptr || out_f32 == nullptr) return;
    const dim3 grid(static_cast<unsigned>(max_tiles) * static_cast<unsigned>((out_dim + 7) / 8));
    moe_mxfp4_grouped_w2_reduce_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint16_t*>(inter_bf16), w2_u8, s2_u8, sorted_slots, topk_weights,
        tile_exp_id, tile_start, tile_count, num_tiles_dev, out_f32, out_dim, inter_local, topk);
}

// ============================================================================
// Portable Tier-0 Prepack MXFP4 Unified / BF16 p16 / DSV4.1 Router+Plan Fallbacks
// ============================================================================
namespace {

__global__ void generic_prepack_mxfp4_unified_kernel(
    const uint8_t* __restrict__ w_in,
    const uint8_t* __restrict__ s_in,
    uint2*         __restrict__ w_out,
    uint8_t*       __restrict__ s_out,
    int32_t N, int32_t K
) {
    const int32_t col = int(threadIdx.x);
    if (col >= 32) return;
    const int32_t kb     = int(blockIdx.x);
    const int32_t ng     = int(blockIdx.y);
    const int32_t e      = int(blockIdx.z);
    const int32_t kb_tot = K >> 5;
    const int32_t ng_tot = N >> 5;
    const int32_t k_half = K >> 1;
    const int32_t n      = ng * 32 + col;
    const int64_t ridx   = int64_t(e) * N + n;
    const uint16_t* src  = reinterpret_cast<const uint16_t*>(w_in + ridx * k_half + int64_t(kb) * 16);
    const uint2 lo = make_uint2(uint32_t(src[0]) | (uint32_t(src[2]) << 16), uint32_t(src[4]) | (uint32_t(src[6]) << 16));
    const uint2 hi = make_uint2(uint32_t(src[1]) | (uint32_t(src[3]) << 16), uint32_t(src[5]) | (uint32_t(src[7]) << 16));
    const int64_t base = (int64_t(e) * ng_tot + ng) * kb_tot + kb;
    w_out[base * 64 + col]      = lo;
    w_out[base * 64 + 32 + col] = hi;
    s_out[base * 32 + col]      = s_in[ridx * kb_tot + kb];
}

__global__ void generic_prepack_bf16_p16_kernel(
    const uint16_t* __restrict__ w_in,
    uint4*          __restrict__ w_out,
    int32_t K
) {
    const int32_t kb     = int(blockIdx.x);
    const int32_t nt     = int(blockIdx.y);
    const int32_t lane   = int(threadIdx.x);
    const int32_t lcol   = lane & 15;
    const int32_t lgrp   = lane >> 4;
    const int32_t kb_tot = K >> 5;
    const uint16_t* row  = w_in + int64_t(nt * 16 + lcol) * K + int64_t(kb) * 32;
    const uint2 lo       = *reinterpret_cast<const uint2*>(row + lgrp * 4);
    const uint2 hi       = *reinterpret_cast<const uint2*>(row + 16 + lgrp * 4);
    w_out[(int64_t(nt) * kb_tot + kb) * 64 + lane] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__global__ void generic_dsv41_router_reduce_topk_kernel(
    const float* __restrict__ partial_f32,
    const float* __restrict__ bias_f32,
    int32_t*     __restrict__ topk_ids,
    float*       __restrict__ topk_weights,
    int32_t T, int32_t E, int32_t topk, int32_t n_splits, float routed_scale
) {
    const int t = int(blockIdx.x);
    if (t >= T || threadIdx.x != 0) return;
    float w_sel[16];
    int32_t id_sel[16];
    float scores[512];
    float weights[512];
    const int64_t sp_stride = int64_t(T) * E;
    for (int e = 0; e < E; ++e) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) acc += partial_f32[int64_t(s) * sp_stride + int64_t(t) * E + e];
        const float spv = (acc > 20.0f) ? acc : log1pf(expf(acc));
        const float wt  = sqrtf(spv);
        float sc = wt + (bias_f32 ? bias_f32[e] : 0.0f);
        if (sc != sc) sc = -1.0e30f;
        weights[e] = wt;
        scores[e]  = sc;
    }
    float wsum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        int best_e = 0;
        float best_s = -1.0e31f;
        for (int e = 0; e < E; ++e) {
            if (scores[e] > best_s) { best_s = scores[e]; best_e = e; }
        }
        id_sel[k] = best_e;
        w_sel[k]  = weights[best_e];
        wsum     += w_sel[k];
        scores[best_e] = -1.0e32f;
    }
    const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
    for (int k = 0; k < topk; ++k) {
        topk_ids[t * topk + k]     = id_sel[k];
        topk_weights[t * topk + k] = w_sel[k] * inv;
    }
}

__global__ void generic_plan_tiles_hsaco_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t TL, int32_t E, int32_t tile_m, int32_t max_tiles,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ exp_ids,
    int32_t* __restrict__ grp_offs,
    int32_t* __restrict__ grp_cnts,
    int32_t* __restrict__ order
) {
    if (threadIdx.x != 0) return;
    for (int e = 0; e < E; ++e) exp_counts[e] = 0;
    for (int i = 0; i < TL; ++i) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E) exp_counts[e] += 1;
    }
    int acc = 0, nt = 0;
    for (int e = 0; e < E; ++e) {
        const int c = exp_counts[e];
        exp_offsets[e] = acc;
        exp_counts[e]  = 0;
        const int tiles_e = (c > 0) ? ((c + tile_m - 1) / tile_m) : 0;
        for (int k = 0; k < tiles_e; ++k) {
            if (nt < max_tiles) {
                const int rem = c - k * tile_m;
                exp_ids[nt]  = e;
                grp_offs[nt] = acc + k * tile_m;
                grp_cnts[nt] = (rem < tile_m) ? rem : tile_m;
            }
            ++nt;
        }
        acc += c;
    }
    exp_offsets[E] = acc;
    for (int g = nt; g < max_tiles; ++g) {
        exp_ids[g]  = -1;
        grp_offs[g] = 0;
        grp_cnts[g] = 0;
    }
    for (int i = 0; i < TL; ++i) {
        const int e = topk_ids[i];
        if (e >= 0 && e < E) {
            order[exp_offsets[e] + exp_counts[e]] = i;
            exp_counts[e] += 1;
        }
    }
}

__global__ void generic_dsv41_router_reduce_topk_vl_kernel(
    const float*   __restrict__ partial_f32,
    const float*   __restrict__ bias_text_f32,
    const float*   __restrict__ bias_vl_f32,
    const int32_t* __restrict__ vis_map,
    int32_t*       __restrict__ topk_ids,
    float*         __restrict__ topk_weights,
    int32_t T, int32_t E, int32_t topk, int32_t n_splits, float routed_scale
) {
    const int t = int(blockIdx.x);
    if (t >= T || threadIdx.x != 0) return;
    const bool use_vl = (vis_map != nullptr && vis_map[t] >= 0 && bias_vl_f32 != nullptr);
    const float* bias = use_vl ? bias_vl_f32 : bias_text_f32;
    float w_sel[16];
    int32_t id_sel[16];
    float scores[512];
    float weights[512];
    const int64_t sp_stride = int64_t(T) * E;
    for (int e = 0; e < E; ++e) {
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) acc += partial_f32[int64_t(s) * sp_stride + int64_t(t) * E + e];
        const float spv = (acc > 20.0f) ? acc : log1pf(expf(acc));
        const float wt  = sqrtf(fmaxf(spv, 0.0f));
        float sc = wt + (bias ? bias[e] : 0.0f);
        if (sc != sc) sc = -1.0e30f;
        weights[e] = wt;
        scores[e]  = sc;
    }
    float wsum = 0.0f;
    for (int k = 0; k < topk; ++k) {
        int best_e = 0;
        float best_s = -1.0e31f;
        for (int e = 0; e < E; ++e) {
            if (scores[e] > best_s) { best_s = scores[e]; best_e = e; }
        }
        id_sel[k] = best_e;
        w_sel[k]  = weights[best_e];
        wsum     += w_sel[k];
        scores[best_e] = -1.0e32f;
    }
    const float inv = routed_scale / (wsum + 1.0e-20f);
    for (int k = 0; k < topk; ++k) {
        topk_ids[t * topk + k]     = id_sel[k];
        topk_weights[t * topk + k] = w_sel[k] * inv;
    }
}

} // namespace

void sybila_prepack_mxfp4_unified(
    const void* w_in, const void* s_in,
    void* w_out, void* s_out,
    int32_t E, int32_t N, int32_t K, hipStream_t stream
) {
    if (E <= 0 || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 31) != 0 || !w_in || !s_in || !w_out || !s_out) return;
    dim3 grid(static_cast<unsigned>(K >> 5), static_cast<unsigned>(N >> 5), static_cast<unsigned>(E));
    generic_prepack_mxfp4_unified_kernel<<<grid, 32, 0, stream>>>(
        static_cast<const uint8_t*>(w_in), static_cast<const uint8_t*>(s_in),
        static_cast<uint2*>(w_out), static_cast<uint8_t*>(s_out), N, K);
}

void sybila_prepack_bf16_p16(
    const void* w_in, void* w_out,
    int32_t N, int32_t K, hipStream_t stream
) {
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 31) != 0 || !w_in || !w_out) return;
    dim3 grid(static_cast<unsigned>(K >> 5), static_cast<unsigned>(N >> 4));
    generic_prepack_bf16_p16_kernel<<<grid, 64, 0, stream>>>(
        static_cast<const uint16_t*>(w_in), static_cast<uint4*>(w_out), K);
}

void sybila_dsv41_router_topk_plan(
    const float* router_partial_f32, const float* bias_f32,
    int32_t* topk_ids, float* topk_weights,
    int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order,
    int32_t* exp_counts, int32_t* exp_offsets,
    int32_t T, int32_t E, int32_t topk, int32_t n_splits,
    int32_t tile_m, int32_t max_tiles, float routed_scale, hipStream_t stream
) {
    if (T <= 0 || E <= 0 || E > 512 || topk <= 0 || topk > 16 || n_splits <= 0 ||
        !router_partial_f32 || !topk_ids || !topk_weights) return;
    generic_dsv41_router_reduce_topk_kernel<<<dim3(static_cast<unsigned>(T)), 1, 0, stream>>>(
        router_partial_f32, bias_f32, topk_ids, topk_weights, T, E, topk, n_splits, routed_scale);
    if (!exp_ids || !grp_offs || !grp_cnts || !order || !exp_counts || !exp_offsets || max_tiles <= 0) return;
    generic_plan_tiles_hsaco_kernel<<<1, 1, 0, stream>>>(
        topk_ids, T * topk, E, (tile_m > 0 ? tile_m : 8), max_tiles,
        exp_counts, exp_offsets, exp_ids, grp_offs, grp_cnts, order);
}

void sybila_dsv41_router_topk_vl(
    const float* router_partial_f32,
    const float* bias_text_f32,
    const float* bias_vl_f32,
    const int32_t* vis_map,
    int32_t* topk_ids, float* topk_weights,
    int32_t* exp_ids, int32_t* grp_offs, int32_t* grp_cnts, int32_t* order,
    int32_t* exp_counts, int32_t* exp_offsets,
    int32_t T, int32_t E, int32_t topk, int32_t n_splits,
    int32_t tile_m, int32_t max_tiles, float routed_scale, hipStream_t stream
) {
    if (T <= 0 || E <= 0 || E > 512 || topk <= 0 || topk > 16 || n_splits <= 0 ||
        !router_partial_f32 || !topk_ids || !topk_weights) return;
    generic_dsv41_router_reduce_topk_vl_kernel<<<dim3(static_cast<unsigned>(T)), 1, 0, stream>>>(
        router_partial_f32, bias_text_f32, bias_vl_f32, vis_map,
        topk_ids, topk_weights, T, E, topk, n_splits, routed_scale);
    if (!exp_ids || !grp_offs || !grp_cnts || !order || !exp_counts || !exp_offsets || max_tiles <= 0) return;
    generic_plan_tiles_hsaco_kernel<<<1, 1, 0, stream>>>(
        topk_ids, T * topk, E, (tile_m > 0 ? tile_m : 8), max_tiles,
        exp_counts, exp_offsets, exp_ids, grp_offs, grp_cnts, order);
}

} // namespace sybila::kernels::generic
