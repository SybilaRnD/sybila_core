// ============================================================================
// sybila_core: 100% Portable Pure-HIP Generic 32-CTA Split-Vocab Stochastic
// Sampling, Penalties, Lossless Speculative Verification & 64-Bit Ring Publish
//
// Targets: CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), RDNA3/4 (gfx11/12)
// Wave32 + Wave64 safe, STRICT IEEE-754 RNE (NO -ffast-math, NO FTZ),
// ZERO inline ASM, ZERO MFMA intrinsics, ZERO hardcoded Wave64!
//
// Exports (15 ops in namespace sybila::kernels::generic):
//   - sybila_gather_selected_rows_bf16
//   - sybila_gather_logits_f32
//   - sybila_apply_vocab_bitmask_and_bias
//   - sybila_compute_token_logprobs
//   - sybila_apply_penalties_and_filter_probs
//   - sybila_sample_and_record_tokens
//   - sybila_mtp_speculative_verify_rank0
//   - sybila_mtp_verify_and_commit
//   - sybila_mtp_commit_from_decisions
//   - sybila_mtp_select_extend_seed
//   - sybila_mtp_select_extend_seed_from_step_preds
//   - sybila_mtp_advance_draft_step
//   - sybila_prepare_next_step_and_publish
//   - sybila_advance_rng_steps
//   - sybila_penalty_commit_sampled
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila_gen_sampling {

namespace core = sybila::kernels::core;

// ============================================================================
// Exact IEEE-754 Helpers, Wave32+Wave64 Reductions & Generalized KV Slot Mapping
// ============================================================================

__device__ __forceinline__ bool is_nan_f32(float x) {
    return (__builtin_bit_cast(uint32_t, x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__builtin_bit_cast(uint32_t, x) & 0x7FFFFFFFu) < 0x7F800000u;
}

__device__ __forceinline__ bool is_finite_f64(double x) {
    return (__builtin_bit_cast(uint64_t, x) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ double shfl_xor_f64(double v, int mask) {
    const uint64_t u   = __builtin_bit_cast(uint64_t, v);
    const uint32_t lo  = __shfl_xor(static_cast<uint32_t>(u & 0xFFFFFFFFull), mask, core::kWarpSize);
    const uint32_t hi  = __shfl_xor(static_cast<uint32_t>(u >> 32), mask, core::kWarpSize);
    const uint64_t out = (uint64_t(hi) << 32) | uint64_t(lo);
    return __builtin_bit_cast(double, out);
}

__device__ __forceinline__ double shfl_up_f64(double v, int delta) {
    const uint64_t u   = __builtin_bit_cast(uint64_t, v);
    const uint32_t lo  = __shfl_up(static_cast<uint32_t>(u & 0xFFFFFFFFull), delta, core::kWarpSize);
    const uint32_t hi  = __shfl_up(static_cast<uint32_t>(u >> 32), delta, core::kWarpSize);
    const uint64_t out = (uint64_t(hi) << 32) | uint64_t(lo);
    return __builtin_bit_cast(double, out);
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    #pragma unroll
    for (int off = core::kWarpSize >> 1; off >= 1; off >>= 1) {
        v += shfl_xor_f64(v, off);
    }
    return v;
}

__device__ __forceinline__ double warp_inclusive_scan_f64(double v, int lane) {
    #pragma unroll
    for (int off = 1; off < core::kWarpSize; off <<= 1) {
        const double prev = shfl_up_f64(v, off);
        if (lane >= off) v += prev;
    }
    return v;
}

__device__ __forceinline__ void warp_argmax_f32(float& val, int32_t& id) {
    #pragma unroll
    for (int off = core::kWarpSize >> 1; off >= 1; off >>= 1) {
        const float   o_val = __shfl_xor(val, off, core::kWarpSize);
        const int32_t o_id  = __shfl_xor(id, off, core::kWarpSize);
        if (o_val > val || (o_val == val && o_id < id)) {
            val = o_val;
            id  = o_id;
        }
    }
}

__device__ __forceinline__ double block_sum_1024_f64(
    double v, double* s_wave_sum, double* s_out_total
) {
    constexpr int kWaves = core::kWavesPerBlock<1024>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;
    const double wsum = warp_sum_f64(v);
    if (lane == 0) s_wave_sum[wave] = wsum;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) tot += s_wave_sum[w];
        *s_out_total = tot;
    }
    __syncthreads();
    return *s_out_total;
}

__device__ __forceinline__ int64_t calc_kv_slot(
    const int32_t* __restrict__ block_table,
    int32_t req_slot, int32_t bt_stride, int32_t kv_block_size, int64_t pos
) {
    if (block_table == nullptr || req_slot < 0 || pos < 0 || kv_block_size <= 0) return -1LL;
    int64_t blk_idx, blk_off;
    if (kv_block_size == 64) {
        blk_idx = pos / 64;
        blk_off = pos % 64;
    } else if (kv_block_size == 32) {
        blk_idx = pos / 32;
        blk_off = pos % 32;
    } else if (kv_block_size == 16) {
        blk_idx = pos / 16;
        blk_off = pos % 16;
    } else {
        blk_idx = pos / kv_block_size;
        blk_off = pos - blk_idx * kv_block_size;
    }
    if (blk_idx >= int64_t(bt_stride)) return -1LL;
    const int32_t phys_blk = block_table[int64_t(req_slot) * bt_stride + blk_idx];
    if (phys_blk < 0) return -1LL;
    return int64_t(phys_blk) * kv_block_size + blk_off;
}

// Standard Salmon et al. Philox-4x32-10 -> 53-bit midpoint uniform double strictly in (0, 1)
__device__ __forceinline__ double philox_u01(
    uint64_t seed, uint64_t rng_step, uint32_t pos_idx, uint32_t tag
) {
    constexpr uint32_t kMul0  = 0xD2511F53u;
    constexpr uint32_t kMul1  = 0xCD9E8D57u;
    constexpr uint32_t kWeyl0 = 0x9E3779B9u;
    constexpr uint32_t kWeyl1 = 0xBB67AE85u;

    uint32_t c0 = static_cast<uint32_t>(rng_step);
    uint32_t c1 = static_cast<uint32_t>(rng_step >> 32);
    uint32_t c2 = pos_idx;
    uint32_t c3 = tag;

    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0  = uint64_t(c0) * uint64_t(kMul0);
        const uint64_t p1  = uint64_t(c2) * uint64_t(kMul1);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += kWeyl0;
        k1 += kWeyl1;
    }

    const uint64_t u53 = (uint64_t(c0) << 21) | (uint64_t(c1) >> 11);
    return (static_cast<double>(u53) + 0.5) * (1.0 / 9007199254740992.0);
}

// ============================================================================
// Block-Wide Deterministic Categorical Sampler (1024 threads, FP64 scan)
// ============================================================================
struct DirectProbFn {
    const float* p;
    __device__ __forceinline__ double operator()(int v) const {
        const float val = p[v];
        return (val > 0.0f) ? double(val) : 0.0;
    }
};

struct ResidualProbFn {
    const float* p;
    const float* q;
    double       inv_res;
    __device__ __forceinline__ double operator()(int v) const {
        const double diff = double(p[v]) - double(q[v]);
        return (diff > 0.0) ? (diff * inv_res) : 0.0;
    }
};

struct CategoricalScratch {
    double  wave_sum[core::kWavesPerBlock<1024>];
    double  wave_off[core::kWavesPerBlock<1024>];
    double  next_running_cdf;
    int32_t wave_hit[core::kWavesPerBlock<1024>];
    int32_t wave_last_pos[core::kWavesPerBlock<1024>];
    int32_t hit_tok;
    int32_t last_pos_v;
};

template <typename ProbFn>
__device__ __forceinline__ int32_t block_categorical_sample_1024(
    ProbFn              prob_fn,
    int32_t             vocab_size,
    double              target_u,
    int32_t             fallback_argmax,
    CategoricalScratch& smem
) {
    constexpr int kWaves = core::kWavesPerBlock<1024>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;

    if (tid == 0) smem.last_pos_v = -1;
    __syncthreads();

    double running_cdf = 0.0;
    for (int base = 0; base < vocab_size; base += 1024) {
        const int v = base + tid;
        const double p = (v < vocab_size) ? prob_fn(v) : 0.0;

        const uint64_t pos_mask = __ballot(p > 0.0);
        const int32_t wave_last = (pos_mask != 0ULL)
            ? (base + wave * core::kWarpSize + (63 - __builtin_clzll(pos_mask)))
            : -1;

        const double my_wave_incl = warp_inclusive_scan_f64(p, lane);
        if (lane == core::kWarpMask) smem.wave_sum[wave] = my_wave_incl;
        if (lane == 0)               smem.wave_last_pos[wave] = wave_last;
        __syncthreads();

        if (tid == 0) {
            double run = running_cdf;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                smem.wave_off[w] = run;
                run += smem.wave_sum[w];
                if (smem.wave_last_pos[w] >= 0) smem.last_pos_v = smem.wave_last_pos[w];
            }
            smem.next_running_cdf = run;
        }
        __syncthreads();

        const double my_global_incl = smem.wave_off[wave] + my_wave_incl;
        const bool hit = (v < vocab_size) && (p > 0.0) && (my_global_incl > target_u);
        const uint64_t hit_mask = __ballot(hit);
        if (lane == 0) {
            smem.wave_hit[wave] = (hit_mask != 0ULL)
                ? (base + wave * core::kWarpSize + __builtin_ctzll(hit_mask))
                : -1;
        }
        __syncthreads();

        if (tid == 0) {
            int32_t winner = -1;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                if (smem.wave_hit[w] >= 0) { winner = smem.wave_hit[w]; break; }
            }
            smem.hit_tok = winner;
        }
        __syncthreads();

        if (smem.hit_tok >= 0) return smem.hit_tok;
        running_cdf = smem.next_running_cdf;
    }
    return (smem.last_pos_v >= 0) ? smem.last_pos_v : fallback_argmax;
}

// ============================================================================
// 1. Gather B Selected BF16 Rows [B*(K+1), row_dim] -> [B, row_dim]
// ============================================================================
__global__ __launch_bounds__(256)
void gather_selected_rows_bf16_kernel(
    const uint16_t* __restrict__ src_bf16,
    const int32_t*  __restrict__ num_accepted,
    uint16_t*       __restrict__ dst_bf16,
    int32_t mtp_k,
    int32_t row_dim
) {
    const int32_t r   = int32_t(blockIdx.x);
    const int32_t tid = int32_t(threadIdx.x);

    int32_t sel = num_accepted[r] - 1;
    if (sel < 0) sel = 0;
    if (sel > mtp_k) sel = mtp_k;

    const int64_t src_row = int64_t(r) * (mtp_k + 1) + sel;
    const uint16_t* sp = src_bf16 + src_row * row_dim;
    uint16_t*       dp = dst_bf16 + int64_t(r) * row_dim;

    const bool vec8 = ((row_dim & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(sp) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u);
    if (vec8) {
        const int32_t u4_n = row_dim >> 3;
        const uint4* sp4 = reinterpret_cast<const uint4*>(sp);
        uint4*       dp4 = reinterpret_cast<uint4*>(dp);
        for (int32_t i = tid; i < u4_n; i += 256) dp4[i] = sp4[i];
    } else {
        for (int32_t i = tid; i < row_dim; i += 256) dp[i] = sp[i];
    }
}

// ============================================================================
// 2. Direct UVA P2P Gather of Sharded FP32 Logits -> Full Logits [M, V]
// ============================================================================
__global__ __launch_bounds__(256)
void gather_logits_f32_vec4_kernel(
    SybilaLogitsPeers peers,
    float* __restrict__ full_logits_f32
) {
    using f32x4 = float __attribute__((ext_vector_type(4)));
    const int32_t vec_cols = peers.vocab_local >> 2;
    const int32_t m        = int32_t(blockIdx.x);
    const int32_t vcol     = int32_t(blockIdx.y) * 256 + int32_t(threadIdx.x);
    const int32_t rank     = int32_t(blockIdx.z);
    if (vcol >= vec_cols) return;

    const int32_t out_col = rank * peers.vocab_local + (vcol << 2);
    if (out_col >= peers.vocab_size) return;

    const float* src_ptr = peers.local_logits[rank];
    if (src_ptr == nullptr) return;

    const f32x4* src4 = reinterpret_cast<const f32x4*>(src_ptr + int64_t(m) * peers.vocab_local);
    f32x4*       dst4 = reinterpret_cast<f32x4*>(
        full_logits_f32 + int64_t(m) * peers.vocab_size + rank * peers.vocab_local);
    dst4[vcol] = __builtin_nontemporal_load(src4 + vcol);
}

__global__ __launch_bounds__(256)
void gather_logits_f32_scalar_kernel(
    SybilaLogitsPeers peers,
    float* __restrict__ full_logits_f32
) {
    const int32_t m    = int32_t(blockIdx.x);
    const int32_t col  = int32_t(blockIdx.y) * 256 + int32_t(threadIdx.x);
    const int32_t rank = int32_t(blockIdx.z);
    if (col >= peers.vocab_local) return;

    const int32_t out_col = rank * peers.vocab_local + col;
    if (out_col >= peers.vocab_size) return;

    const float* src_ptr = peers.local_logits[rank];
    if (src_ptr == nullptr) return;

    full_logits_f32[int64_t(m) * peers.vocab_size + out_col] =
        __builtin_nontemporal_load(src_ptr + int64_t(m) * peers.vocab_local + col);
}

// ============================================================================
// 2B. Vocab Bitmask (Grammar/Structured Decoding) & Sparse Logit Bias
//     - Wave32 + Wave64 portable, 0 spills, 0 B scratch, hipGraph-capturable.
//     - Bitmask runs before bias; unmasked all-1s words skip logit writes.
//     - Sparse bias runs sequentially per row (race-free on duplicate IDs) and
//       skips logits equal to -INFINITY or NaN.
// ============================================================================
__global__ __launch_bounds__(256)
void apply_vocab_bitmask_kernel(
    float*          __restrict__ full_logits_f32,
    const uint32_t* __restrict__ vocab_bitmask_u32,
    int32_t bitmask_words_per_req,
    const int32_t*  __restrict__ req_slots,
    int32_t rows_per_req,
    int32_t vocab_size
) {
    const int32_t row_idx = int32_t(blockIdx.x);
    const int32_t r       = row_idx / rows_per_req;
    const int32_t slot    = (req_slots != nullptr) ? req_slots[r] : r;
    if (slot < 0) return;

    float*          row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const uint32_t* mask_row   = vocab_bitmask_u32 + int64_t(slot) * bitmask_words_per_req;
    const int32_t   stride     = int32_t(gridDim.y) * 256;

    for (int32_t v = int32_t(blockIdx.y) * 256 + int32_t(threadIdx.x); v < vocab_size; v += stride) {
        const int32_t  widx = v >> 5;
        const uint32_t word = (widx < bitmask_words_per_req) ? mask_row[widx] : 0u;
        if (word != 0xFFFFFFFFu) {
            if (((word >> (v & 31)) & 1u) == 0u) {
                row_logits[v] = -INFINITY;
            }
        }
    }
}

__global__ __launch_bounds__(64)
void apply_sparse_logit_bias_kernel(
    float*         __restrict__ full_logits_f32,
    const int32_t* __restrict__ bias_token_ids,
    const float*   __restrict__ bias_values,
    const int32_t* __restrict__ bias_counts,
    int32_t max_bias_per_req,
    const int32_t* __restrict__ req_slots,
    int32_t total_rows,
    int32_t rows_per_req,
    int32_t vocab_size
) {
    const int32_t row_idx = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (row_idx >= total_rows) return;

    const int32_t r    = row_idx / rows_per_req;
    const int32_t slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (slot < 0) return;

    int32_t cnt = bias_counts[slot];
    if (cnt <= 0) return;
    if (cnt > max_bias_per_req) cnt = max_bias_per_req;

    float*         row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const int32_t* ids        = bias_token_ids + int64_t(slot) * max_bias_per_req;
    const float*   vals       = bias_values    + int64_t(slot) * max_bias_per_req;

    for (int32_t i = 0; i < cnt; ++i) {
        const int32_t tok = ids[i];
        if (tok >= 0 && tok < vocab_size) {
            const float cur = row_logits[tok];
            const float bv  = vals[i];
            if (cur != -INFINITY && !is_nan_f32(cur) && !is_nan_f32(bv)) {
                float next = cur + bv;
                if (is_nan_f32(next)) next = -INFINITY;
                row_logits[tok] = next;
            }
        }
    }
}

// ============================================================================
// 2C. Exact FP32 Log-Softmax + Deterministic Top-K Logprobs (top_k <= 20)
//     - Wave32 + Wave64 portable, FP64 sum-exp accumulation (0-ULP parity),
//       ZERO local arrays (0 B private scratch, 0 VGPR/SGPR spills!).
// ============================================================================
__device__ __forceinline__ float block_max_512_f32(
    float v, float* s_wave_max, float* s_out_max
) {
    constexpr int kWaves = core::kWavesPerBlock<512>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;
    const float wm = core::warp_max_f32(v);
    if (lane == 0) s_wave_max[wave] = wm;
    __syncthreads();
    if (tid == 0) {
        float m = s_wave_max[0];
        #pragma unroll
        for (int w = 1; w < kWaves; ++w) {
            if (s_wave_max[w] > m) m = s_wave_max[w];
        }
        *s_out_max = m;
    }
    __syncthreads();
    return *s_out_max;
}

__device__ __forceinline__ double block_sum_512_f64(
    double v, double* s_wave_sum, double* s_out_total
) {
    constexpr int kWaves = core::kWavesPerBlock<512>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;
    const double ws = warp_sum_f64(v);
    if (lane == 0) s_wave_sum[wave] = ws;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) tot += s_wave_sum[w];
        *s_out_total = tot;
    }
    __syncthreads();
    return *s_out_total;
}

__device__ __forceinline__ void warp_argmax_idx_f32(float& val, int32_t& id, int32_t& idx) {
    #pragma unroll
    for (int off = core::kWarpSize >> 1; off >= 1; off >>= 1) {
        const float   o_val = __shfl_xor(val, off, core::kWarpSize);
        const int32_t o_id  = __shfl_xor(id,  off, core::kWarpSize);
        const int32_t o_idx = __shfl_xor(idx, off, core::kWarpSize);
        if (o_idx >= 0 && (idx < 0 || o_val > val || (o_val == val && o_id < id))) {
            val = o_val;
            id  = o_id;
            idx = o_idx;
        }
    }
}

__device__ __forceinline__ void block_merge_topk_512(
    float*    s_cand_val,
    int32_t*  s_cand_id,
    uint32_t  n_cand,
    float*    s_top_val,
    int32_t*  s_top_id,
    int32_t   k_eff,
    float*    s_wv,
    int32_t*  s_wi,
    int32_t*  s_wx,
    uint32_t* s_cand_cnt
) {
    constexpr int kWaves = core::kWavesPerBlock<512>;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;

    const uint32_t n_copy = (n_cand <= 1024u) ? n_cand : 1024u;
    if (tid < k_eff) {
        s_cand_val[n_copy + static_cast<uint32_t>(tid)] = s_top_val[tid];
        s_cand_id[n_copy + static_cast<uint32_t>(tid)]  = s_top_id[tid];
    }
    __syncthreads();

    const int32_t total_m = static_cast<int32_t>(n_copy) + k_eff;
    for (int32_t k = 0; k < k_eff; ++k) {
        float   bv   = -INFINITY;
        int32_t bi   = 0x7FFFFFFF;
        int32_t bidx = -1;
        for (int32_t i = tid; i < total_m; i += 512) {
            const int32_t ci = s_cand_id[i];
            if (ci != 0x7FFFFFFF) {
                const float cv = s_cand_val[i];
                if (bidx < 0 || cv > bv || (cv == bv && ci < bi)) {
                    bv   = cv;
                    bi   = ci;
                    bidx = i;
                }
            }
        }
        warp_argmax_idx_f32(bv, bi, bidx);
        if (lane == 0) {
            s_wv[wave] = bv;
            s_wi[wave] = bi;
            s_wx[wave] = bidx;
        }
        __syncthreads();
        if (tid == 0) {
            float   wv   = -INFINITY;
            int32_t wi   = 0x7FFFFFFF;
            int32_t widx = -1;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                const int32_t cx = s_wx[w];
                if (cx >= 0) {
                    const float   cv = s_wv[w];
                    const int32_t ci = s_wi[w];
                    if (widx < 0 || cv > wv || (cv == wv && ci < wi)) {
                        wv   = cv;
                        wi   = ci;
                        widx = cx;
                    }
                }
            }
            s_top_val[k] = wv;
            s_top_id[k]  = wi;
            if (widx >= 0) {
                s_cand_val[widx] = -INFINITY;
                s_cand_id[widx]  = 0x7FFFFFFF;
            }
            if (k == k_eff - 1) {
                *s_cand_cnt = 0u;
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(512, 2)
void compute_token_logprobs_chosen_only_kernel(
    const float*   __restrict__ full_logits_f32,
    const int32_t* __restrict__ chosen_token_ids,
    float*         __restrict__ out_chosen_logprobs,
    int32_t vocab_size
) {
    constexpr int kWaves  = core::kWavesPerBlock<512>;
    const int     tid     = int(threadIdx.x);
    const int32_t row_idx = int32_t(blockIdx.x);
    const float*  row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;

    __shared__ float  s_wv[kWaves];
    __shared__ double s_wave_sum[kWaves];
    __shared__ float  s_row_max;
    __shared__ double s_block_sum_f64;

    float local_max = -INFINITY;
    for (int32_t v = tid; v < vocab_size; v += 512) {
        const float x = row_logits[v];
        if (!is_nan_f32(x) && x > local_max) local_max = x;
    }
    const float row_max    = block_max_512_f32(local_max, s_wv, &s_row_max);
    const bool  max_finite = is_finite_f32(row_max);
    const bool  max_posinf = (!max_finite && row_max > 0.0f);

    double local_sum = 0.0;
    if (max_finite) {
        for (int32_t v = tid; v < vocab_size; v += 512) {
            const float x = row_logits[v];
            if (is_finite_f32(x)) local_sum += double(expf(x - row_max));
        }
    } else if (max_posinf) {
        for (int32_t v = tid; v < vocab_size; v += 512) {
            const float x = row_logits[v];
            if (!is_nan_f32(x) && !is_finite_f32(x) && x > 0.0f) local_sum += 1.0;
        }
    }

    const double sum_exp = block_sum_512_f64(local_sum, s_wave_sum, &s_block_sum_f64);
    if (tid == 0) {
        const int32_t ctid = chosen_token_ids[row_idx];
        float lp = -INFINITY;
        if (ctid >= 0 && ctid < vocab_size) {
            const float cx = row_logits[ctid];
            if (!is_nan_f32(cx)) {
                if (max_finite) {
                    if (is_finite_f32(cx)) {
                        const double log_z_d = (sum_exp > 0.0 && is_finite_f64(sum_exp))
                            ? (double(row_max) + log(sum_exp))
                            : double(row_max);
                        lp = static_cast<float>(double(cx) - log_z_d);
                        if (lp > 0.0f) lp = 0.0f;
                    }
                } else if (max_posinf) {
                    if (!is_finite_f32(cx) && cx > 0.0f) {
                        lp = (sum_exp > 1.0) ? static_cast<float>(-log(sum_exp)) : 0.0f;
                    }
                }
            }
        }
        out_chosen_logprobs[row_idx] = lp;
    }
}

__global__ __launch_bounds__(512, 2)
void compute_token_logprobs_topk_kernel(
    const float*   __restrict__ full_logits_f32,
    const int32_t* __restrict__ chosen_token_ids,
    float*         __restrict__ out_chosen_logprobs,
    int32_t*       __restrict__ out_top_ids,
    float*         __restrict__ out_top_logprobs,
    int32_t vocab_size,
    int32_t top_k_clamped
) {
    constexpr int kWaves  = core::kWavesPerBlock<512>;
    const int     tid     = int(threadIdx.x);
    const int     lane    = tid & core::kWarpMask;
    const int32_t row_idx = int32_t(blockIdx.x);
    const float*  row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const int32_t k_eff   = (top_k_clamped < vocab_size) ? top_k_clamped : vocab_size;

    __shared__ float    s_cand_val[1048];
    __shared__ int32_t  s_cand_id[1048];
    __shared__ float    s_top_val[20];
    __shared__ int32_t  s_top_id[20];
    __shared__ float    s_wv[kWaves];
    __shared__ int32_t  s_wi[kWaves];
    __shared__ int32_t  s_wx[kWaves];
    __shared__ double   s_wave_sum[kWaves];
    __shared__ float    s_row_max;
    __shared__ double   s_block_sum_f64;
    __shared__ uint32_t s_cand_cnt;

    if (tid < 20) {
        s_top_val[tid] = -INFINITY;
        s_top_id[tid]  = 0x7FFFFFFF;
    }
    if (tid == 0) s_cand_cnt = 0u;

    // Pass 1: exact row max (NaN sanitized to -INFINITY)
    float local_max = -INFINITY;
    for (int32_t v = tid; v < vocab_size; v += 512) {
        const float x = row_logits[v];
        if (!is_nan_f32(x) && x > local_max) local_max = x;
    }
    const float row_max    = block_max_512_f32(local_max, s_wv, &s_row_max);
    const bool  max_finite = is_finite_f32(row_max);
    const bool  max_posinf = (!max_finite && row_max > 0.0f);

    // Pass 2: exact FP64-accumulated sum_exp + thresholded exact top-K selection
    double  local_sum = 0.0;
    float   thresh_v  = -INFINITY;
    int32_t thresh_id = 0x7FFFFFFF;

    for (int32_t base = 0; base < vocab_size; base += 512) {
        const int32_t v = base + tid;
        float x = -INFINITY;
        bool qualifies = false;
        if (v < vocab_size) {
            x = row_logits[v];
            if (is_nan_f32(x)) x = -INFINITY;
            if (max_finite) {
                if (is_finite_f32(x)) local_sum += double(expf(x - row_max));
            } else if (max_posinf) {
                if (!is_finite_f32(x) && x > 0.0f) local_sum += 1.0;
            }
            qualifies = (x > thresh_v) || (x == thresh_v && v < thresh_id);
        }

        const uint64_t qmask = __ballot(qualifies);
        if (qmask != 0ULL) {
            uint32_t wave_base = 0u;
            if (lane == 0) {
                wave_base = atomicAdd(&s_cand_cnt, static_cast<uint32_t>(__popcll(qmask)));
            }
            wave_base = static_cast<uint32_t>(__shfl(static_cast<int>(wave_base), 0, core::kWarpSize));
            if (qualifies) {
                const uint32_t lane_off = static_cast<uint32_t>(__popcll(qmask & ((1ULL << lane) - 1ULL)));
                const uint32_t pos = wave_base + lane_off;
                if (pos < 1024u) {
                    s_cand_val[pos] = x;
                    s_cand_id[pos]  = v;
                }
            }
        }
        __syncthreads();
        const uint32_t cur_cnt = s_cand_cnt;
        const bool need_flush  = (cur_cnt >= 512u) || (base == 0 && cur_cnt > 0u);
        __syncthreads();
        if (need_flush) {
            block_merge_topk_512(
                s_cand_val, s_cand_id, cur_cnt, s_top_val, s_top_id, k_eff,
                s_wv, s_wi, s_wx, &s_cand_cnt);
            thresh_v  = s_top_val[k_eff - 1];
            thresh_id = s_top_id[k_eff - 1];
        }
    }

    const uint32_t rem_cnt = s_cand_cnt;
    if (rem_cnt > 0u) {
        block_merge_topk_512(
            s_cand_val, s_cand_id, rem_cnt, s_top_val, s_top_id, k_eff,
            s_wv, s_wi, s_wx, &s_cand_cnt);
    }

    const double sum_exp = block_sum_512_f64(local_sum, s_wave_sum, &s_block_sum_f64);
    const double log_z_d = (max_finite && sum_exp > 0.0 && is_finite_f64(sum_exp))
        ? (double(row_max) + log(sum_exp))
        : double(row_max);
    const float pos_inf_lp = (max_posinf && sum_exp > 1.0)
        ? static_cast<float>(-log(sum_exp))
        : 0.0f;

    if (tid == 0 && chosen_token_ids != nullptr && out_chosen_logprobs != nullptr) {
        const int32_t ctid = chosen_token_ids[row_idx];
        float lp = -INFINITY;
        if (ctid >= 0 && ctid < vocab_size) {
            const float cx = row_logits[ctid];
            if (!is_nan_f32(cx)) {
                if (max_finite) {
                    if (is_finite_f32(cx)) {
                        lp = static_cast<float>(double(cx) - log_z_d);
                        if (lp > 0.0f) lp = 0.0f;
                    }
                } else if (max_posinf) {
                    if (!is_finite_f32(cx) && cx > 0.0f) lp = pos_inf_lp;
                }
            }
        }
        out_chosen_logprobs[row_idx] = lp;
    }

    if (tid < top_k_clamped) {
        int32_t out_id = -1;
        float   out_lp = -INFINITY;
        if (tid < k_eff) {
            out_id = s_top_id[tid];
            const float tv = s_top_val[tid];
            if (max_finite) {
                if (is_finite_f32(tv)) {
                    out_lp = static_cast<float>(double(tv) - log_z_d);
                    if (out_lp > 0.0f) out_lp = 0.0f;
                }
            } else if (max_posinf) {
                if (!is_finite_f32(tv) && tv > 0.0f) out_lp = pos_inf_lp;
            }
        }
        out_top_ids[int64_t(row_idx) * top_k_clamped + tid]      = out_id;
        out_top_logprobs[int64_t(row_idx) * top_k_clamped + tid] = out_lp;
    }
}

// ============================================================================
// 3. In-Place Penalties + Temperature + Exact Radix Top-K / Min-P / Top-P + Softmax
//    - 1-CTA Exact Radix Kernel (used for small V or total_rows > 64)
//    - 32-CTA/row Split-Vocab Pipeline (Wave32 + Wave64 safe!)
// ============================================================================
__global__ __launch_bounds__(1024, 1)
void apply_penalties_and_filter_probs_kernel(
    float*                        __restrict__ full_logits_f32,
    int32_t*                      __restrict__ out_argmax,
    const uint32_t*               __restrict__ prompt_seen_bits,
    const uint16_t*               __restrict__ gen_token_counts,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    const int32_t*                __restrict__ lookahead_ids,
    int32_t lookahead_stride,
    int32_t lookahead_offset,
    int32_t fixed_lookahead_n,
    int32_t rows_per_req,
    int32_t vocab_size
) {
    constexpr double kFpScale    = 17592186044416.0; // 2^44
    constexpr double kInvFpScale = 1.0 / kFpScale;   // 2^-44 exact
    constexpr int    kWaves      = core::kWavesPerBlock<1024>;

    const int tid     = int(threadIdx.x);
    const int wave    = tid >> core::kWarpShift;
    const int lane    = tid & core::kWarpMask;
    const int row_idx = int(blockIdx.x);
    const int r       = row_idx / rows_per_req;
    const int j       = row_idx - r * rows_per_req;

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];

    float* row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const int64_t seen_words = int64_t((vocab_size + 31) >> 5);
    const uint32_t* slot_seen = (prompt_seen_bits != nullptr)
        ? (prompt_seen_bits + int64_t(req_slot) * seen_words) : nullptr;
    const uint16_t* slot_gen  = (gen_token_counts != nullptr)
        ? (gen_token_counts + int64_t(req_slot) * vocab_size) : nullptr;

    __shared__ int32_t            s_la[16];
    __shared__ float              s_wave_val[kWaves];
    __shared__ int32_t            s_wave_id[kWaves];
    __shared__ double             s_wave_sum[kWaves];
    __shared__ uint32_t           s_wave_u32[kWaves];
    __shared__ uint32_t           s_wave_off[kWaves];
    __shared__ uint32_t           s_hist[256];
    __shared__ unsigned long long s_wsum_fp[256];
    __shared__ float              s_max_logit;
    __shared__ int32_t            s_argmax_id;
    __shared__ double             s_block_sum_f64;
    __shared__ uint32_t           s_prefix_val;
    __shared__ uint32_t           s_prefix_mask;
    __shared__ uint32_t           s_above_cnt;
    __shared__ uint32_t           s_chosen_cnt;
    __shared__ uint64_t           s_cum_w_above_fp;
    __shared__ uint32_t           s_chunk_ties;
    __shared__ int32_t            s_done;

    int n_la = 0;
    if (lookahead_ids != nullptr) {
        n_la = (fixed_lookahead_n < 0) ? j : fixed_lookahead_n;
        if (n_la < 0)  n_la = 0;
        if (n_la > 16) n_la = 16;
    }
    if (tid < n_la) s_la[tid] = lookahead_ids[int64_t(r) * lookahead_stride + lookahead_offset + tid];
    __syncthreads();

    const float rp = desc.repetition_penalty;
    const float pp = desc.presence_penalty;
    const float fp = desc.frequency_penalty;
    const bool use_rp = (is_finite_f32(rp) && rp > 0.0f && rp != 1.0f);
    const bool use_pp = (is_finite_f32(pp) && pp != 0.0f);
    const bool use_fp = (is_finite_f32(fp) && fp != 0.0f);
    const bool has_penalties = use_rp || use_pp || use_fp;

    float   best_val = -INFINITY;
    int32_t best_id  = 0x7FFFFFFF;

    for (int v = tid; v < vocab_size; v += 1024) {
        float x = row_logits[v];
        bool modified = false;
        if (is_nan_f32(x)) { x = -INFINITY; modified = true; }
        if (has_penalties && is_finite_f32(x)) {
            int32_t gcnt = (slot_gen != nullptr) ? int32_t(slot_gen[v]) : 0;
            for (int i = 0; i < n_la; ++i) if (s_la[i] == v) ++gcnt;
            if (use_rp) {
                bool pseen = (gcnt > 0);
                if (!pseen && slot_seen != nullptr) {
                    pseen = ((slot_seen[v >> 5] >> (v & 31)) & 1u) != 0u;
                }
                if (pseen) { x = (x > 0.0f) ? (x / rp) : (x * rp); modified = true; }
            }
            if (gcnt > 0) {
                if (use_fp) { x -= fp * float(gcnt); modified = true; }
                if (use_pp) { x -= pp; modified = true; }
            }
            if (is_nan_f32(x)) { x = -INFINITY; modified = true; }
        }
        if (modified) row_logits[v] = x;
        if (x > best_val || (x == best_val && v < best_id)) { best_val = x; best_id = v; }
    }

    warp_argmax_f32(best_val, best_id);
    if (lane == 0) { s_wave_val[wave] = best_val; s_wave_id[wave] = best_id; }
    __syncthreads();

    if (tid == 0) {
        float bv = s_wave_val[0]; int32_t bi = s_wave_id[0];
        #pragma unroll
        for (int w = 1; w < kWaves; ++w) {
            if (s_wave_val[w] > bv || (s_wave_val[w] == bv && s_wave_id[w] < bi)) {
                bv = s_wave_val[w]; bi = s_wave_id[w];
            }
        }
        if (bi < 0 || bi >= vocab_size) bi = 0;
        s_max_logit = bv; s_argmax_id = bi;
        if (out_argmax != nullptr) out_argmax[row_idx] = bi;
    }
    __syncthreads();

    const float   max_logit = s_max_logit;
    const int32_t argmax_id = s_argmax_id;

    if (!is_finite_f32(desc.temperature) || desc.temperature <= 0.0f || desc.temperature < 1e-6f) return;

    if (!is_finite_f32(max_logit)) {
        for (int v = tid; v < vocab_size; v += 1024) row_logits[v] = (v == argmax_id) ? 1.0f : 0.0f;
        return;
    }

    if (desc.top_k >= 1 && desc.top_k < vocab_size) {
        if (desc.top_k == 1) {
            for (int v = tid; v < vocab_size; v += 1024) row_logits[v] = (v == argmax_id) ? 1.0f : 0.0f;
            return;
        }
        const uint32_t target_k = static_cast<uint32_t>(desc.top_k);
        if (tid == 0) { s_prefix_val = 0u; s_prefix_mask = 0u; s_above_cnt = 0u; s_done = 0; }
        __syncthreads();
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            if (tid < 256) s_hist[tid] = 0u;
            __syncthreads();
            const uint32_t pmask = s_prefix_mask, pval = s_prefix_val;
            for (int v = tid; v < vocab_size; v += 1024) {
                const uint32_t key = f32_to_ordered_u32(row_logits[v]);
                if ((key & pmask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = s_above_cnt, chosen_b = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = s_hist[b];
                    if (acc + c >= target_k) { chosen_b = static_cast<uint32_t>(b); break; }
                    acc += c;
                }
                s_above_cnt   = acc;
                s_prefix_val  = pval | (chosen_b << shift);
                s_prefix_mask = pmask | (0xFFu << shift);
                s_done        = (s_hist[chosen_b] <= 1u) ? 1 : 0;
            }
            __syncthreads();
            if (s_done) break;
        }

        const uint32_t final_val    = s_prefix_val;
        const uint32_t final_mask   = s_prefix_mask;
        const uint32_t ties_allowed = (target_k > s_above_cnt) ? (target_k - s_above_cnt) : 0u;
        uint32_t ties_kept_so_far   = 0u;

        for (int base = 0; base < vocab_size; base += 1024) {
            const int v = base + tid;
            const bool in_range = (v < vocab_size);
            bool is_above = false, is_tie = false;
            if (in_range) {
                const uint32_t km = f32_to_ordered_u32(row_logits[v]) & final_mask;
                is_above = (km > final_val); is_tie = (km == final_val);
            }
            const uint64_t tie_mask = __ballot(is_tie);
            const uint32_t wave_cnt = static_cast<uint32_t>(__popcll(tie_mask));
            const uint32_t lane_exc = static_cast<uint32_t>(__popcll(tie_mask & ((1ULL << lane) - 1ULL)));
            if (lane == 0) s_wave_u32[wave] = wave_cnt;
            __syncthreads();
            if (tid == 0) {
                uint32_t run = 0u;
                #pragma unroll
                for (int w = 0; w < kWaves; ++w) { s_wave_off[w] = run; run += s_wave_u32[w]; }
                s_chunk_ties = run;
            }
            __syncthreads();
            const uint32_t tie_rank = ties_kept_so_far + s_wave_off[wave] + lane_exc;
            if (in_range && !(is_above || (is_tie && tie_rank < ties_allowed))) row_logits[v] = -INFINITY;
            ties_kept_so_far += s_chunk_ties;
        }
    }

    const bool  use_min_p     = (is_finite_f32(desc.min_p) && desc.min_p > 0.0f);
    const float min_p_clamped = use_min_p ? fminf(desc.min_p, 1.0f) : 0.0f;
    const float min_p_log_cut = use_min_p ? (logf(min_p_clamped) - 1e-3f) : -INFINITY;
    const float temp          = desc.temperature;

    double local_sum_w = 0.0;
    for (int v = tid; v < vocab_size; v += 1024) {
        const float x = row_logits[v];
        float w = 0.0f;
        if (is_finite_f32(x)) {
            if (v == argmax_id) w = 1.0f;
            else {
                const float z = (x - max_logit) / temp;
                if (!use_min_p || z >= min_p_log_cut) {
                    const float ew = expf(z);
                    if (!use_min_p || ew >= min_p_clamped) w = ew;
                }
            }
        }
        row_logits[v] = w;
        local_sum_w += double(w);
    }
    double sum_w = block_sum_1024_f64(local_sum_w, s_wave_sum, &s_block_sum_f64);

    if (is_finite_f32(desc.top_p) && desc.top_p > 0.0f && desc.top_p < 1.0f) {
        const double   target_w    = double(desc.top_p) * sum_w;
        const uint64_t target_w_fp = static_cast<uint64_t>(ceil(target_w * kFpScale));

        if (tid == 0) {
            s_prefix_val = 0u; s_prefix_mask = 0u; s_above_cnt = 0u;
            s_chosen_cnt = 0u; s_cum_w_above_fp = 0ull; s_done = 0;
        }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            if (tid < 256) { s_hist[tid] = 0u; s_wsum_fp[tid] = 0ull; }
            __syncthreads();
            const uint32_t pmask = s_prefix_mask, pval = s_prefix_val;
            for (int v = tid; v < vocab_size; v += 1024) {
                const float w = row_logits[v];
                if (w > 0.0f) {
                    const uint32_t wu = __builtin_bit_cast(uint32_t, w);
                    if ((wu & pmask) == pval) {
                        const uint32_t bin = (wu >> shift) & 0xFFu;
                        const unsigned long long w_fp = static_cast<unsigned long long>(double(w) * kFpScale + 0.5);
                        atomicAdd(&s_hist[bin], 1u);
                        if (w_fp != 0ull) atomicAdd(&s_wsum_fp[bin], w_fp);
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint64_t acc_w = s_cum_w_above_fp, last_acc_w = acc_w;
                uint32_t acc_c = s_above_cnt,      last_acc_c = acc_c;
                int chosen_b = -1, last_nonempty_b = -1;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = s_hist[b];
                    if (c == 0u) continue;
                    const uint64_t bw = static_cast<uint64_t>(s_wsum_fp[b]);
                    last_nonempty_b = b; last_acc_w = acc_w; last_acc_c = acc_c;
                    if ((acc_w + bw >= target_w_fp) && (acc_c + c >= 1u)) { chosen_b = b; break; }
                    acc_w += bw; acc_c += c;
                }
                if (chosen_b < 0) {
                    chosen_b = (last_nonempty_b >= 0) ? last_nonempty_b : 0;
                    acc_w = last_acc_w; acc_c = last_acc_c;
                }
                s_cum_w_above_fp = acc_w;
                s_above_cnt      = acc_c;
                s_chosen_cnt     = s_hist[chosen_b];
                s_prefix_val     = pval | (static_cast<uint32_t>(chosen_b) << shift);
                s_prefix_mask    = pmask | (0xFFu << shift);
                s_done           = (s_hist[chosen_b] <= 1u) ? 1 : 0;
            }
            __syncthreads();
            if (s_done) break;
        }

        const uint32_t final_val      = s_prefix_val;
        const uint32_t final_mask     = s_prefix_mask;
        const uint32_t cum_cnt_above  = s_above_cnt;
        const uint32_t chosen_bin_cnt = s_chosen_cnt;
        const uint64_t cum_w_above_fp = s_cum_w_above_fp;

        uint32_t ties_needed = 1u;
        if (!s_done) {
            const double   tau    = double(__builtin_bit_cast(float, final_val));
            const uint64_t tau_fp = static_cast<uint64_t>(tau * kFpScale + 0.5);
            if (cum_cnt_above > 0u && cum_w_above_fp >= target_w_fp) {
                ties_needed = 0u;
            } else {
                const uint64_t rem_fp = (target_w_fp > cum_w_above_fp) ? (target_w_fp - cum_w_above_fp) : 0ull;
                if (tau_fp > 0ull) {
                    const uint64_t need = (rem_fp == 0ull) ? 1ull : ((rem_fp + tau_fp - 1ull) / tau_fp);
                    ties_needed = (need > uint64_t(chosen_bin_cnt)) ? chosen_bin_cnt : static_cast<uint32_t>(need);
                } else {
                    const double cum_w_above = double(cum_w_above_fp) * kInvFpScale;
                    const double rem    = (target_w > cum_w_above) ? (target_w - cum_w_above) : 0.0;
                    const double need_d = (tau > 0.0) ? ceil(rem / tau) : 1.0;
                    ties_needed = (need_d >= double(chosen_bin_cnt)) ? chosen_bin_cnt : static_cast<uint32_t>(need_d);
                }
                if (ties_needed < 1u) ties_needed = 1u;
            }
        }

        uint32_t ties_kept_so_far = 0u;
        double   local_final_sum  = 0.0;
        for (int base = 0; base < vocab_size; base += 1024) {
            const int v = base + tid;
            const bool in_range = (v < vocab_size);
            float w = 0.0f; bool is_above = false, is_tie = false;
            if (in_range) {
                w = row_logits[v];
                if (w > 0.0f) {
                    const uint32_t wm = __builtin_bit_cast(uint32_t, w) & final_mask;
                    is_above = (wm > final_val); is_tie = (wm == final_val);
                }
            }
            const uint64_t tie_mask = __ballot(is_tie);
            const uint32_t wave_cnt = static_cast<uint32_t>(__popcll(tie_mask));
            const uint32_t lane_exc = static_cast<uint32_t>(__popcll(tie_mask & ((1ULL << lane) - 1ULL)));
            if (lane == 0) s_wave_u32[wave] = wave_cnt;
            __syncthreads();
            if (tid == 0) {
                uint32_t run = 0u;
                #pragma unroll
                for (int w_i = 0; w_i < kWaves; ++w_i) { s_wave_off[w_i] = run; run += s_wave_u32[w_i]; }
                s_chunk_ties = run;
            }
            __syncthreads();
            const uint32_t tie_rank = ties_kept_so_far + s_wave_off[wave] + lane_exc;
            if (in_range) {
                if (is_above || (is_tie && tie_rank < ties_needed)) local_final_sum += double(w);
                else if (w > 0.0f) row_logits[v] = 0.0f;
            }
            ties_kept_so_far += s_chunk_ties;
        }
        double final_sum_w = block_sum_1024_f64(local_final_sum, s_wave_sum, &s_block_sum_f64);
        if (final_sum_w <= 0.0 || !is_finite_f64(final_sum_w)) {
            if (tid == 0) row_logits[argmax_id] = 1.0f;
            final_sum_w = 1.0;
            __syncthreads();
        }
        sum_w = final_sum_w;
    }

    if (sum_w <= 0.0 || !is_finite_f64(sum_w)) {
        for (int v = tid; v < vocab_size; v += 1024) row_logits[v] = (v == argmax_id) ? 1.0f : 0.0f;
        return;
    }
    const double inv_sum = 1.0 / sum_w;
    for (int v = tid; v < vocab_size; v += 1024) {
        const float w = row_logits[v];
        row_logits[v] = (w > 0.0f) ? static_cast<float>(double(w) * inv_sum) : 0.0f;
    }
}

// ---- 32-CTA/row Split-Vocab Pipeline (Wave32 + Wave64 Safe) ----
constexpr int kSplitCtas    = 32;
constexpr int kMaxSplitRows = 64;
constexpr int kMaxCands     = 4096;

__device__ float    g_sp_chunk_max[kMaxSplitRows][kSplitCtas];
__device__ int32_t  g_sp_chunk_argmax[kMaxSplitRows][kSplitCtas];
__device__ double   g_sp_chunk_sum_w[kMaxSplitRows][kSplitCtas];
__device__ double   g_sp_chunk_cand_w[kMaxSplitRows][kSplitCtas];
__device__ float    g_sp_row_max[kMaxSplitRows];
__device__ int32_t  g_sp_row_argmax[kMaxSplitRows];
__device__ double   g_sp_row_inv_sum[kMaxSplitRows];
__device__ uint32_t g_sp_cand_cnt[kMaxSplitRows];
__device__ uint32_t g_sp_cand_overflow[kMaxSplitRows];
__device__ uint32_t g_sp_out_cnt[kMaxSplitRows];
__device__ int32_t  g_sp_row_mode[kMaxSplitRows];
__device__ uint64_t g_sp_cand_keys[kMaxSplitRows][kMaxCands];
__device__ float    g_sp_cand_probs[kMaxSplitRows][kMaxCands];

__global__ __launch_bounds__(256)
void filter_s1_penalties_max_kernel(
    float*                        __restrict__ full_logits_f32,
    const uint32_t*               __restrict__ prompt_seen_bits,
    const uint16_t*               __restrict__ gen_token_counts,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    const int32_t*                __restrict__ lookahead_ids,
    int32_t lookahead_stride, int32_t lookahead_offset, int32_t fixed_lookahead_n,
    int32_t rows_per_req, int32_t vocab_size
) {
    constexpr int kWaves = core::kWavesPerBlock<256>;
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> core::kWarpShift;
    const int lane    = tid & core::kWarpMask;
    const int row_idx = int(blockIdx.x);
    const int chunk   = int(blockIdx.y);
    const int r       = row_idx / rows_per_req;
    const int j       = row_idx - r * rows_per_req;

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];

    float* row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const int64_t seen_words = int64_t((vocab_size + 31) >> 5);
    const uint32_t* slot_seen = (prompt_seen_bits != nullptr)
        ? (prompt_seen_bits + int64_t(req_slot) * seen_words) : nullptr;
    const uint16_t* slot_gen  = (gen_token_counts != nullptr)
        ? (gen_token_counts + int64_t(req_slot) * vocab_size) : nullptr;

    __shared__ int32_t s_la[16];
    __shared__ float   s_wv[kWaves];
    __shared__ int32_t s_wi[kWaves];

    int n_la = 0;
    if (lookahead_ids != nullptr) {
        n_la = (fixed_lookahead_n < 0) ? j : fixed_lookahead_n;
        if (n_la < 0)  n_la = 0;
        if (n_la > 16) n_la = 16;
    }
    if (tid < n_la) s_la[tid] = lookahead_ids[int64_t(r) * lookahead_stride + lookahead_offset + tid];
    if (chunk == 0 && tid == 0) {
        g_sp_cand_cnt[row_idx]      = 0u;
        g_sp_cand_overflow[row_idx] = 0u;
        g_sp_out_cnt[row_idx]       = 0u;
        g_sp_row_mode[row_idx]      = 0;
    }
    __syncthreads();

    const float rp = desc.repetition_penalty;
    const float pp = desc.presence_penalty;
    const float fp = desc.frequency_penalty;
    const bool use_rp = (is_finite_f32(rp) && rp > 0.0f && rp != 1.0f);
    const bool use_pp = (is_finite_f32(pp) && pp != 0.0f);
    const bool use_fp = (is_finite_f32(fp) && fp != 0.0f);
    const bool has_penalties = use_rp || use_pp || use_fp;

    const int chunk_sz = (vocab_size + kSplitCtas - 1) / kSplitCtas;
    const int v0 = chunk * chunk_sz;
    const int v1 = min(vocab_size, v0 + chunk_sz);

    float   best_val = -INFINITY;
    int32_t best_id  = 0x7FFFFFFF;

    for (int v = v0 + tid; v < v1; v += 256) {
        float x = row_logits[v];
        bool modified = false;
        if (is_nan_f32(x)) { x = -INFINITY; modified = true; }
        if (has_penalties && is_finite_f32(x)) {
            int32_t gcnt = (slot_gen != nullptr) ? int32_t(slot_gen[v]) : 0;
            for (int i = 0; i < n_la; ++i) if (s_la[i] == v) ++gcnt;
            if (use_rp) {
                bool pseen = (gcnt > 0);
                if (!pseen && slot_seen != nullptr) {
                    pseen = ((slot_seen[v >> 5] >> (v & 31)) & 1u) != 0u;
                }
                if (pseen) { x = (x > 0.0f) ? (x / rp) : (x * rp); modified = true; }
            }
            if (gcnt > 0) {
                if (use_fp) { x -= fp * float(gcnt); modified = true; }
                if (use_pp) { x -= pp; modified = true; }
            }
            if (is_nan_f32(x)) { x = -INFINITY; modified = true; }
        }
        if (modified) row_logits[v] = x;
        if (x > best_val || (x == best_val && v < best_id)) { best_val = x; best_id = v; }
    }

    warp_argmax_f32(best_val, best_id);
    if (lane == 0) { s_wv[wave] = best_val; s_wi[wave] = best_id; }
    __syncthreads();

    if (tid == 0) {
        float bv = s_wv[0]; int32_t bi = s_wi[0];
        #pragma unroll
        for (int w = 1; w < kWaves; ++w) {
            if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) { bv = s_wv[w]; bi = s_wi[w]; }
        }
        g_sp_chunk_max[row_idx][chunk]    = bv;
        g_sp_chunk_argmax[row_idx][chunk] = bi;
    }
}

__global__ __launch_bounds__(256)
void filter_s2_compact_softmax_kernel(
    float*                        __restrict__ full_logits_f32,
    int32_t*                      __restrict__ out_argmax,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    int32_t rows_per_req, int32_t vocab_size
) {
    constexpr int kWaves = core::kWavesPerBlock<256>;
    const int tid     = int(threadIdx.x);
    const int wave    = tid >> core::kWarpShift;
    const int lane    = tid & core::kWarpMask;
    const int row_idx = int(blockIdx.x);
    const int chunk   = int(blockIdx.y);
    const int r       = row_idx / rows_per_req;

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];

    __shared__ float    s_max;
    __shared__ int32_t  s_argmax;
    __shared__ double   s_wsum[kWaves];
    __shared__ double   s_csum[kWaves];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_w_u32[kWaves];
    __shared__ uint32_t s_w_off[kWaves];
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_prefix_mask;
    __shared__ uint32_t s_above_cnt;
    __shared__ uint32_t s_chunk_ties;
    __shared__ int32_t  s_done;

    // kSplitCtas == 32 <= kWarpSize (both Wave32 and Wave64!)
    if (wave == 0) {
        float   mv = (lane < kSplitCtas) ? g_sp_chunk_max[row_idx][lane]    : -INFINITY;
        int32_t mi = (lane < kSplitCtas) ? g_sp_chunk_argmax[row_idx][lane] : 0x7FFFFFFF;
        warp_argmax_f32(mv, mi);
        if (lane == 0) {
            if (mi < 0 || mi >= vocab_size) mi = 0;
            s_max = mv; s_argmax = mi;
            if (chunk == 0) {
                g_sp_row_max[row_idx]    = mv;
                g_sp_row_argmax[row_idx] = mi;
                if (out_argmax != nullptr) out_argmax[row_idx] = mi;
            }
        }
    }
    __syncthreads();

    const float   max_logit = s_max;
    const int32_t argmax_id = s_argmax;
    const float   temp      = desc.temperature;
    if (!is_finite_f32(temp) || temp <= 0.0f || temp < 1e-6f) return;

    float* row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const int chunk_sz = (vocab_size + kSplitCtas - 1) / kSplitCtas;
    const int v0 = chunk * chunk_sz;
    const int v1 = min(vocab_size, v0 + chunk_sz);

    if (!is_finite_f32(max_logit) || desc.top_k == 1) {
        for (int v = v0 + tid; v < v1; v += 256) row_logits[v] = (v == argmax_id) ? 1.0f : 0.0f;
        return;
    }

    const bool  use_top_k     = (desc.top_k >= 1 && desc.top_k < vocab_size);
    const bool  use_min_p     = (is_finite_f32(desc.min_p) && desc.min_p > 0.0f);
    const float min_p_clamped = use_min_p ? fminf(desc.min_p, 1.0f) : 0.0f;
    const float min_p_log_cut = use_min_p ? (logf(min_p_clamped) - 1e-3f) : -INFINITY;
    const bool  use_top_p     = (is_finite_f32(desc.top_p) && desc.top_p > 0.0f && desc.top_p < 1.0f);

    if (!use_top_k && !use_min_p && !use_top_p) {
        double local_sum = 0.0;
        for (int v = v0 + tid; v < v1; v += 256) {
            const float x = row_logits[v];
            float w = 0.0f;
            if (is_finite_f32(x)) w = (v == argmax_id) ? 1.0f : expf((x - max_logit) / temp);
            row_logits[v] = w;
            local_sum += double(w);
        }
        local_sum = warp_sum_f64(local_sum);
        if (lane == 0) s_wsum[wave] = local_sum;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) tot += s_wsum[w];
            g_sp_chunk_sum_w[row_idx][chunk] = tot;
            if (chunk == 0) g_sp_row_mode[row_idx] = 2;
        }
        return;
    }

    if (use_top_k && desc.top_k <= 128) {
        const uint32_t local_k = static_cast<uint32_t>(min(desc.top_k, max(0, v1 - v0)));
        if (local_k > 0u) {
            if (tid == 0) { s_prefix_val = 0u; s_prefix_mask = 0u; s_above_cnt = 0u; s_done = 0; }
            __syncthreads();
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - pass * 8;
                s_hist[tid] = 0u;
                __syncthreads();
                const uint32_t pmask = s_prefix_mask, pval = s_prefix_val;
                for (int v = v0 + tid; v < v1; v += 256) {
                    const uint32_t key = f32_to_ordered_u32(row_logits[v]);
                    if ((key & pmask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
                }
                __syncthreads();
                if (tid == 0) {
                    uint32_t acc = s_above_cnt, chosen_b = 0u;
                    for (int b = 255; b >= 0; --b) {
                        const uint32_t c = s_hist[b];
                        if (acc + c >= local_k) { chosen_b = static_cast<uint32_t>(b); break; }
                        acc += c;
                    }
                    s_above_cnt   = acc;
                    s_prefix_val  = pval | (chosen_b << shift);
                    s_prefix_mask = pmask | (0xFFu << shift);
                    s_done        = (s_hist[chosen_b] <= 1u) ? 1 : 0;
                }
                __syncthreads();
                if (s_done) break;
            }

            const uint32_t final_val    = s_prefix_val;
            const uint32_t final_mask   = s_prefix_mask;
            const uint32_t ties_allowed = (local_k > s_above_cnt) ? (local_k - s_above_cnt) : 0u;
            uint32_t ties_kept_so_far   = 0u;

            const int n_elem = v1 - v0;
            const int n_iter = (n_elem + 255) & ~255;
            for (int off = 0; off < n_iter; off += 256) {
                const int v = v0 + off + tid;
                const bool in_range = (v < v1);
                float x = -INFINITY; bool is_above = false, is_tie = false;
                if (in_range) {
                    x = row_logits[v];
                    const uint32_t km = f32_to_ordered_u32(x) & final_mask;
                    is_above = (km > final_val); is_tie = (km == final_val);
                }
                const uint64_t tie_mask = __ballot(is_tie);
                if (lane == 0) s_w_u32[wave] = static_cast<uint32_t>(__popcll(tie_mask));
                __syncthreads();
                if (tid == 0) {
                    uint32_t run = 0u;
                    #pragma unroll
                    for (int w = 0; w < kWaves; ++w) { s_w_off[w] = run; run += s_w_u32[w]; }
                    s_chunk_ties = run;
                }
                __syncthreads();
                const uint32_t tie_rank = ties_kept_so_far + s_w_off[wave] +
                                          static_cast<uint32_t>(__popcll(tie_mask & ((1ULL << lane) - 1ULL)));
                const bool keep = in_range && (is_above || (is_tie && tie_rank < ties_allowed));
                const uint64_t kmask = __ballot(keep);
                if (kmask != 0ULL) {
                    const uint32_t wcnt = static_cast<uint32_t>(__popcll(kmask));
                    uint32_t base = 0u;
                    if (lane == 0) base = atomicAdd(&g_sp_cand_cnt[row_idx], wcnt);
                    base = __shfl(base, 0, core::kWarpSize);
                    const uint32_t exc = static_cast<uint32_t>(__popcll(kmask & ((1ULL << lane) - 1ULL)));
                    if (keep && base + exc < static_cast<uint32_t>(kMaxCands)) {
                        g_sp_cand_keys[row_idx][base + exc] =
                            (uint64_t(f32_to_ordered_u32(x)) << 32) |
                            uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(v));
                    }
                }
                ties_kept_so_far += s_chunk_ties;
            }
        }
        if (tid == 0) {
            g_sp_chunk_sum_w[row_idx][chunk]  = 0.0;
            g_sp_chunk_cand_w[row_idx][chunk] = 0.0;
            if (chunk == 0) g_sp_row_mode[row_idx] = 1;
        }
        return;
    }

    constexpr float kFastZCut = -11.512925f;
    constexpr float kFastWCut = 1.0e-5f;
    const float x_cut = max_logit - fmaxf(-kFastZCut * temp, 8.0f);

    double local_sum_w = 0.0, local_cand_w = 0.0;
    const int n_elem = v1 - v0;
    const int n_iter = (n_elem + 255) & ~255;
    for (int off = 0; off < n_iter; off += 256) {
        const int v = v0 + off + tid;
        const bool in_range = (v < v1);
        float x = -INFINITY, w = 0.0f;
        bool is_cand = false;
        if (in_range) {
            x = row_logits[v];
            if (is_finite_f32(x)) {
                if (use_top_k) {
                    is_cand = (v == argmax_id) || (x >= x_cut);
                } else {
                    if (v == argmax_id) w = 1.0f;
                    else {
                        const float z = (x - max_logit) / temp;
                        if (!use_min_p || z >= min_p_log_cut) {
                            const float ew = expf(z);
                            if (!use_min_p || ew >= min_p_clamped) w = ew;
                        }
                    }
                    local_sum_w += double(w);
                    is_cand = (v == argmax_id) || (w >= kFastWCut);
                    if (is_cand) local_cand_w += double(w);
                }
            }
        }
        const uint64_t cmask = __ballot(is_cand);
        if (cmask != 0ULL) {
            const uint32_t wcnt = static_cast<uint32_t>(__popcll(cmask));
            uint32_t base = 0u;
            if (lane == 0) base = atomicAdd(&g_sp_cand_cnt[row_idx], wcnt);
            base = __shfl(base, 0, core::kWarpSize);
            if (base + wcnt <= static_cast<uint32_t>(kMaxCands)) {
                if (is_cand) {
                    const uint32_t exc = static_cast<uint32_t>(__popcll(cmask & ((1ULL << lane) - 1ULL)));
                    g_sp_cand_keys[row_idx][base + exc] =
                        (uint64_t(f32_to_ordered_u32(x)) << 32) |
                        uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(v));
                }
            } else if (lane == 0) {
                g_sp_cand_overflow[row_idx] = 1u;
            }
        }
    }

    local_sum_w  = warp_sum_f64(local_sum_w);
    local_cand_w = warp_sum_f64(local_cand_w);
    if (lane == 0) { s_wsum[wave] = local_sum_w; s_csum[wave] = local_cand_w; }
    __syncthreads();
    if (tid == 0) {
        double tot_w = 0.0, tot_c = 0.0;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            tot_w += s_wsum[w];
            tot_c += s_csum[w];
        }
        g_sp_chunk_sum_w[row_idx][chunk]  = tot_w;
        g_sp_chunk_cand_w[row_idx][chunk] = tot_c;
        if (chunk == 0) g_sp_row_mode[row_idx] = 1;
    }
}

__global__ __launch_bounds__(1024, 1)
void filter_s3_resolve_cands_kernel(
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    int32_t rows_per_req, int32_t vocab_size
) {
    const int tid     = int(threadIdx.x);
    const int row_idx = int(blockIdx.x);
    const int mode    = g_sp_row_mode[row_idx];
    if (mode == 0) return;

    const int r = row_idx / rows_per_req;
    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];

    __shared__ uint64_t s_keys[kMaxCands];
    __shared__ float    s_w[kMaxCands];
    __shared__ double   s_wave_sum[core::kWavesPerBlock<1024>];
    __shared__ double   s_total_sum_w;
    __shared__ double   s_final_sum_w;
    __shared__ uint32_t s_keep_n;
    __shared__ int32_t  s_cert_ok;

    if (mode == 2) {
        if (tid == 0) {
            double sw = 0.0;
            for (int c = 0; c < kSplitCtas; ++c) sw += g_sp_chunk_sum_w[row_idx][c];
            g_sp_row_inv_sum[row_idx] = (sw > 0.0 && is_finite_f64(sw)) ? (1.0 / sw) : 0.0;
        }
        return;
    }

    const bool  use_top_k     = (desc.top_k >= 1 && desc.top_k < vocab_size);
    const bool  use_min_p     = (is_finite_f32(desc.min_p) && desc.min_p > 0.0f);
    const float min_p_clamped = use_min_p ? fminf(desc.min_p, 1.0f) : 0.0f;
    const float min_p_log_cut = use_min_p ? (logf(min_p_clamped) - 1e-3f) : -INFINITY;
    const bool  use_top_p     = (is_finite_f32(desc.top_p) && desc.top_p > 0.0f && desc.top_p < 1.0f);

    if (tid == 0) {
        double sw = 0.0, cw = 0.0;
        for (int c = 0; c < kSplitCtas; ++c) {
            sw += g_sp_chunk_sum_w[row_idx][c];
            cw += g_sp_chunk_cand_w[row_idx][c];
        }
        s_total_sum_w = sw;
        const uint32_t cnt = g_sp_cand_cnt[row_idx];
        const uint32_t ovf = g_sp_cand_overflow[row_idx];
        bool ok = (ovf == 0u && cnt > 0u && cnt <= static_cast<uint32_t>(kMaxCands));
        if (ok) {
            if (use_top_k)      ok = (cnt >= static_cast<uint32_t>(desc.top_k));
            else if (use_top_p) ok = (sw > 0.0 && cw >= double(desc.top_p) * sw + 1e-9);
            else                ok = (min_p_clamped >= 1.0e-5f);
        }
        s_cert_ok = ok ? 1 : 0;
        if (!ok) g_sp_row_mode[row_idx] = 3;
    }
    __syncthreads();
    if (s_cert_ok == 0) return;

    const uint32_t cand_cnt = g_sp_cand_cnt[row_idx];
    uint32_t P = 1u;
    while (P < cand_cnt) P <<= 1;

    for (uint32_t i = tid; i < P; i += 1024u) {
        s_keys[i] = (i < cand_cnt) ? g_sp_cand_keys[row_idx][i] : 0ULL;
    }
    __syncthreads();

    const uint32_t half_P = P >> 1;
    for (uint32_t k = 2u; k <= P; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t pair = tid; pair < half_P; pair += 1024u) {
                const uint32_t lo_mask = j - 1u;
                const uint32_t i   = ((pair & ~lo_mask) << 1) | (pair & lo_mask);
                const uint32_t ixj = i | j;
                const uint64_t a = s_keys[i], b = s_keys[ixj];
                const bool want_desc = ((i & k) == 0u);
                if (want_desc ? (a < b) : (a > b)) { s_keys[i] = b; s_keys[ixj] = a; }
            }
            __syncthreads();
        }
    }

    const uint32_t n_active  = use_top_k ? min(cand_cnt, static_cast<uint32_t>(desc.top_k)) : cand_cnt;
    const float    max_logit = g_sp_row_max[row_idx];
    const int32_t  argmax_id = g_sp_row_argmax[row_idx];
    const float    temp      = desc.temperature;

    double local_sw = 0.0;
    for (uint32_t i = tid; i < n_active; i += 1024u) {
        const uint64_t key = s_keys[i];
        const uint32_t ord = static_cast<uint32_t>(key >> 32);
        const int32_t  v   = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFULL));
        const uint32_t u   = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
        const float    x   = __builtin_bit_cast(float, u);

        float w = 0.0f;
        if (is_finite_f32(x)) {
            if (v == argmax_id) w = 1.0f;
            else {
                const float z = (x - max_logit) / temp;
                if (!use_min_p || z >= min_p_log_cut) {
                    const float ew = expf(z);
                    if (!use_min_p || ew >= min_p_clamped) w = ew;
                }
            }
        }
        s_w[i] = w;
        local_sw += double(w);
    }
    __syncthreads();

    const double cand_sum_w = block_sum_1024_f64(local_sw, s_wave_sum, &s_final_sum_w);

    if (tid == 0) {
        const double base_sum = use_top_k ? cand_sum_w : s_total_sum_w;
        uint32_t keep = n_active;
        double fsum = cand_sum_w;
        if (use_top_p && base_sum > 0.0) {
            const double target_w = double(desc.top_p) * base_sum;
            double acc = 0.0;
            keep = 0u;
            for (uint32_t i = 0u; i < n_active; ++i) {
                const double wi = double(s_w[i]);
                if (wi <= 0.0) break;
                acc += wi;
                keep = i + 1u;
                if (acc >= target_w) break;
            }
            if (keep < 1u) keep = 1u;
            fsum = acc;
        }
        while (keep > 1u && s_w[keep - 1u] <= 0.0f) --keep;
        if (fsum <= 0.0 || !is_finite_f64(fsum)) {
            s_keys[0] = (uint64_t(f32_to_ordered_u32(1.0f)) << 32) |
                        uint64_t(0xFFFFFFFFu - static_cast<uint32_t>(argmax_id));
            s_w[0] = 1.0f; keep = 1u; fsum = 1.0;
        }
        s_keep_n      = keep;
        s_final_sum_w = fsum;
        g_sp_out_cnt[row_idx] = keep;
    }
    __syncthreads();

    const uint32_t keep_n  = s_keep_n;
    const double   inv_sum = 1.0 / s_final_sum_w;
    for (uint32_t i = tid; i < keep_n; i += 1024u) {
        g_sp_cand_keys[row_idx][i]  = s_keys[i];
        g_sp_cand_probs[row_idx][i] = float(double(s_w[i]) * inv_sum);
    }
}

__global__ __launch_bounds__(256)
void filter_s4_finalize_kernel(
    float* __restrict__ full_logits_f32,
    int32_t vocab_size
) {
    const int tid     = int(threadIdx.x);
    const int row_idx = int(blockIdx.x);
    const int chunk   = int(blockIdx.y);
    const int mode    = g_sp_row_mode[row_idx];
    if (mode == 0 || mode == 3) return;

    float* row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;
    const int chunk_sz = (vocab_size + kSplitCtas - 1) / kSplitCtas;
    const int v0 = chunk * chunk_sz;
    const int v1 = min(vocab_size, v0 + chunk_sz);

    if (mode == 2) {
        const double  inv_sum   = g_sp_row_inv_sum[row_idx];
        const int32_t argmax_id = g_sp_row_argmax[row_idx];
        if (inv_sum > 0.0) {
            for (int v = v0 + tid; v < v1; v += 256) row_logits[v] = float(double(row_logits[v]) * inv_sum);
        } else {
            for (int v = v0 + tid; v < v1; v += 256) row_logits[v] = (v == argmax_id) ? 1.0f : 0.0f;
        }
        return;
    }

    if (((v0 & 3) == 0) && ((v1 & 3) == 0) && ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u)) {
        float4* dst4 = reinterpret_cast<float4*>(row_logits + v0);
        const int n4 = (v1 - v0) >> 2;
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = tid; i < n4; i += 256) dst4[i] = z4;
    } else {
        for (int v = v0 + tid; v < v1; v += 256) row_logits[v] = 0.0f;
    }
    __syncthreads();

    const uint32_t out_cnt = g_sp_out_cnt[row_idx];
    for (uint32_t i = tid; i < out_cnt; i += 256u) {
        const uint64_t key = g_sp_cand_keys[row_idx][i];
        const int32_t  tok = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFULL));
        if (tok >= v0 && tok < v1) row_logits[tok] = g_sp_cand_probs[row_idx][i];
    }
}

__global__ __launch_bounds__(1024, 1)
void filter_s5_fallback_kernel(
    float*                        __restrict__ full_logits_f32,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    int32_t rows_per_req, int32_t vocab_size
) {
    const int row_idx = int(blockIdx.x);
    if (g_sp_row_mode[row_idx] != 3) return;

    constexpr double kFpScale    = 17592186044416.0;
    constexpr double kInvFpScale = 1.0 / kFpScale;
    constexpr int    kWaves      = core::kWavesPerBlock<1024>;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;
    const int r    = row_idx / rows_per_req;
    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];
    float* row_logits = full_logits_f32 + int64_t(row_idx) * vocab_size;

    __shared__ double             s_wave_sum[kWaves];
    __shared__ uint32_t           s_wave_u32[kWaves];
    __shared__ uint32_t           s_wave_off[kWaves];
    __shared__ uint32_t           s_hist[256];
    __shared__ unsigned long long s_wsum_fp[256];
    __shared__ double             s_block_sum_f64;
    __shared__ uint32_t           s_prefix_val;
    __shared__ uint32_t           s_prefix_mask;
    __shared__ uint32_t           s_above_cnt;
    __shared__ uint32_t           s_chosen_cnt;
    __shared__ uint64_t           s_cum_w_above_fp;
    __shared__ uint32_t           s_chunk_ties;
    __shared__ int32_t            s_done;

    const float   max_logit = g_sp_row_max[row_idx];
    const int32_t argmax_id = g_sp_row_argmax[row_idx];

    if (desc.top_k >= 1 && desc.top_k < vocab_size) {
        const uint32_t target_k = static_cast<uint32_t>(desc.top_k);
        if (tid == 0) { s_prefix_val = 0u; s_prefix_mask = 0u; s_above_cnt = 0u; s_done = 0; }
        __syncthreads();
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            if (tid < 256) s_hist[tid] = 0u;
            __syncthreads();
            const uint32_t pmask = s_prefix_mask, pval = s_prefix_val;
            for (int v = tid; v < vocab_size; v += 1024) {
                const uint32_t key = f32_to_ordered_u32(row_logits[v]);
                if ((key & pmask) == pval) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = s_above_cnt, chosen_b = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t c = s_hist[b];
                    if (acc + c >= target_k) { chosen_b = static_cast<uint32_t>(b); break; }
                    acc += c;
                }
                s_above_cnt   = acc;
                s_prefix_val  = pval | (chosen_b << shift);
                s_prefix_mask = pmask | (0xFFu << shift);
                s_done        = (s_hist[chosen_b] <= 1u) ? 1 : 0;
            }
            __syncthreads();
            if (s_done) break;
        }
        const uint32_t final_val    = s_prefix_val;
        const uint32_t final_mask   = s_prefix_mask;
        const uint32_t ties_allowed = (target_k > s_above_cnt) ? (target_k - s_above_cnt) : 0u;
        uint32_t ties_kept_so_far   = 0u;
        for (int base = 0; base < vocab_size; base += 1024) {
            const int v = base + tid;
            const bool in_range = (v < vocab_size);
            bool is_above = false, is_tie = false;
            if (in_range) {
                const uint32_t km = f32_to_ordered_u32(row_logits[v]) & final_mask;
                is_above = (km > final_val); is_tie = (km == final_val);
            }
            const uint64_t tie_mask = __ballot(is_tie);
            if (lane == 0) s_wave_u32[wave] = static_cast<uint32_t>(__popcll(tie_mask));
            __syncthreads();
            if (tid == 0) {
                uint32_t run = 0u;
                #pragma unroll
                for (int w = 0; w < kWaves; ++w) { s_wave_off[w] = run; run += s_wave_u32[w]; }
                s_chunk_ties = run;
            }
            __syncthreads();
            const uint32_t tie_rank = ties_kept_so_far + s_wave_off[wave] +
                                      static_cast<uint32_t>(__popcll(tie_mask & ((1ULL << lane) - 1ULL)));
            if (in_range && !(is_above || (is_tie && tie_rank < ties_allowed))) row_logits[v] = -INFINITY;
            ties_kept_so_far += s_chunk_ties;
        }
    }

    const bool  use_min_p     = (is_finite_f32(desc.min_p) && desc.min_p > 0.0f);
    const float min_p_clamped = use_min_p ? fminf(desc.min_p, 1.0f) : 0.0f;
    const float min_p_log_cut = use_min_p ? (logf(min_p_clamped) - 1e-3f) : -INFINITY;
    const float temp          = desc.temperature;

    double local_sum_w = 0.0;
    for (int v = tid; v < vocab_size; v += 1024) {
        const float x = row_logits[v];
        float w = 0.0f;
        if (is_finite_f32(x)) {
            if (v == argmax_id) w = 1.0f;
            else {
                const float z = (x - max_logit) / temp;
                if (!use_min_p || z >= min_p_log_cut) {
                    const float ew = expf(z);
                    if (!use_min_p || ew >= min_p_clamped) w = ew;
                }
            }
        }
        row_logits[v] = w;
        local_sum_w += double(w);
    }
    double sum_w = block_sum_1024_f64(local_sum_w, s_wave_sum, &s_block_sum_f64);
    if (sum_w <= 0.0 || !is_finite_f64(sum_w)) {
        if (tid == 0) row_logits[argmax_id] = 1.0f;
        sum_w = 1.0;
        __syncthreads();
    }

    if (is_finite_f32(desc.top_p) && desc.top_p > 0.0f && desc.top_p < 1.0f) {
        const double   target_w    = double(desc.top_p) * sum_w;
        const uint64_t target_w_fp = static_cast<uint64_t>(ceil(target_w * kFpScale));
        if (tid == 0) {
            s_prefix_val = 0u; s_prefix_mask = 0u; s_above_cnt = 0u;
            s_chosen_cnt = 0u; s_cum_w_above_fp = 0ull; s_done = 0;
        }
        __syncthreads();
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            if (tid < 256) { s_hist[tid] = 0u; s_wsum_fp[tid] = 0ull; }
            __syncthreads();
            const uint32_t pmask = s_prefix_mask, pval = s_prefix_val;
            for (int v = tid; v < vocab_size; v += 1024) {
                const float w = row_logits[v];
                if (w > 0.0f) {
                    const uint32_t wu = __builtin_bit_cast(uint32_t, w);
                    if ((wu & pmask) == pval) {
                        const uint32_t bin = (wu >> shift) & 0xFFu;
                        atomicAdd(&s_hist[bin], 1u);
                        atomicAdd(&s_wsum_fp[bin], static_cast<unsigned long long>(double(w) * kFpScale + 0.5));
                    }
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint64_t acc_w = s_cum_w_above_fp, last_acc_w = acc_w;
                uint32_t acc_c = s_above_cnt,      last_acc_c = acc_c;
                int chosen_b = -1, last_nonempty_b = -1;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t bc = s_hist[b];
                    if (bc == 0u) continue;
                    const uint64_t bw = static_cast<uint64_t>(s_wsum_fp[b]);
                    last_nonempty_b = b; last_acc_w = acc_w; last_acc_c = acc_c;
                    if (acc_w + bw >= target_w_fp && (acc_c + bc) > 0u) { chosen_b = b; break; }
                    acc_w += bw; acc_c += bc;
                }
                if (chosen_b < 0) {
                    chosen_b = (last_nonempty_b >= 0) ? last_nonempty_b : 0;
                    acc_w = last_acc_w; acc_c = last_acc_c;
                }
                s_cum_w_above_fp = acc_w;
                s_above_cnt      = acc_c;
                s_chosen_cnt     = s_hist[chosen_b];
                s_prefix_val     = pval | (static_cast<uint32_t>(chosen_b) << shift);
                s_prefix_mask    = pmask | (0xFFu << shift);
                s_done           = (s_hist[chosen_b] <= 1u) ? 1 : 0;
            }
            __syncthreads();
            if (s_done) break;
        }
        const uint32_t final_val      = s_prefix_val;
        const uint32_t final_mask     = s_prefix_mask;
        const uint32_t cum_cnt_above  = s_above_cnt;
        const uint32_t chosen_bin_cnt = s_chosen_cnt;
        const uint64_t cum_w_above_fp = s_cum_w_above_fp;
        uint32_t ties_needed = 1u;
        if (!s_done) {
            const double   tau    = double(__builtin_bit_cast(float, final_val));
            const uint64_t tau_fp = static_cast<uint64_t>(tau * kFpScale + 0.5);
            if (cum_cnt_above > 0u && cum_w_above_fp >= target_w_fp) {
                ties_needed = 0u;
            } else {
                const uint64_t rem_fp = (target_w_fp > cum_w_above_fp) ? (target_w_fp - cum_w_above_fp) : 0ull;
                if (tau_fp > 0ull) {
                    const uint64_t need = (rem_fp == 0ull) ? 1ull : ((rem_fp + tau_fp - 1ull) / tau_fp);
                    ties_needed = (need > uint64_t(chosen_bin_cnt)) ? chosen_bin_cnt : static_cast<uint32_t>(need);
                } else {
                    const double cum_w_above = double(cum_w_above_fp) * kInvFpScale;
                    const double rem    = (target_w > cum_w_above) ? (target_w - cum_w_above) : 0.0;
                    const double need_d = (tau > 0.0) ? ceil(rem / tau) : 1.0;
                    ties_needed = (need_d >= double(chosen_bin_cnt)) ? chosen_bin_cnt : static_cast<uint32_t>(need_d);
                }
                if (ties_needed < 1u) ties_needed = 1u;
            }
        }
        uint32_t ties_kept_so_far = 0u;
        double   local_final_sum  = 0.0;
        for (int base = 0; base < vocab_size; base += 1024) {
            const int v = base + tid;
            const bool in_range = (v < vocab_size);
            float w = 0.0f; bool is_above = false, is_tie = false;
            if (in_range) {
                w = row_logits[v];
                if (w > 0.0f) {
                    const uint32_t wm = __builtin_bit_cast(uint32_t, w) & final_mask;
                    is_above = (wm > final_val); is_tie = (wm == final_val);
                }
            }
            const uint64_t tie_mask = __ballot(is_tie);
            if (lane == 0) s_wave_u32[wave] = static_cast<uint32_t>(__popcll(tie_mask));
            __syncthreads();
            if (tid == 0) {
                uint32_t run = 0u;
                #pragma unroll
                for (int wi = 0; wi < kWaves; ++wi) { s_wave_off[wi] = run; run += s_wave_u32[wi]; }
                s_chunk_ties = run;
            }
            __syncthreads();
            const uint32_t tie_rank = ties_kept_so_far + s_wave_off[wave] +
                                      static_cast<uint32_t>(__popcll(tie_mask & ((1ULL << lane) - 1ULL)));
            if (in_range) {
                if (is_above || (is_tie && tie_rank < ties_needed)) local_final_sum += double(w);
                else if (w > 0.0f) row_logits[v] = 0.0f;
            }
            ties_kept_so_far += s_chunk_ties;
        }
        double final_sum_w = block_sum_1024_f64(local_final_sum, s_wave_sum, &s_block_sum_f64);
        if (final_sum_w <= 0.0 || !is_finite_f64(final_sum_w)) {
            if (tid == 0) row_logits[argmax_id] = 1.0f;
            final_sum_w = 1.0;
            __syncthreads();
        }
        sum_w = final_sum_w;
    }

    const double inv_sum = 1.0 / sum_w;
    for (int v = tid; v < vocab_size; v += 1024) {
        const float w = row_logits[v];
        row_logits[v] = (w > 0.0f) ? float(double(w) * inv_sum) : 0.0f;
    }
}

// ============================================================================
// 4. Categorical Sampling + Permanent req_slot Draft Archive + Gen Count Update
// ============================================================================
__global__ __launch_bounds__(1024, 1)
void sample_and_record_tokens_kernel(
    const float*                  __restrict__ probs_f32,
    const int32_t*                __restrict__ argmax_ids,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    int32_t*                      __restrict__ out_sampled_ids,
    float*                        __restrict__ dst_draft_probs,
    int32_t draft_step_k, int32_t max_spec_k,
    uint16_t*                     __restrict__ gen_token_counts,
    uint32_t rng_tag, int32_t vocab_size
) {
    const int tid = int(threadIdx.x);
    const int r   = int(blockIdx.x);

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];
    const int32_t raw_arg      = (argmax_ids != nullptr) ? argmax_ids[r] : 0;
    const int32_t fallback_arg = (raw_arg >= 0 && raw_arg < vocab_size) ? raw_arg : 0;

    __shared__ CategoricalScratch s_cat;

    int32_t sampled = fallback_arg;
    if (is_finite_f32(desc.temperature) && desc.temperature >= 1e-6f) {
        const float* row_probs = probs_f32 + int64_t(r) * vocab_size;

        if (dst_draft_probs != nullptr && draft_step_k >= 0 && draft_step_k < max_spec_k) {
            float* dst_row = dst_draft_probs + (int64_t(req_slot) * max_spec_k + draft_step_k) * vocab_size;
            const bool vec4_ok = ((vocab_size & 3) == 0) &&
                ((reinterpret_cast<uintptr_t>(row_probs) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u);
            if (vec4_ok) {
                const int vec_n = vocab_size >> 2;
                const float4* src4 = reinterpret_cast<const float4*>(row_probs);
                float4*       dst4 = reinterpret_cast<float4*>(dst_row);
                for (int i = tid; i < vec_n; i += 1024) dst4[i] = src4[i];
            } else {
                for (int v = tid; v < vocab_size; v += 1024) dst_row[v] = row_probs[v];
            }
        }

        const double u = philox_u01(desc.seed, desc.rng_step, 0u, rng_tag);
        sampled = block_categorical_sample_1024(DirectProbFn{row_probs}, vocab_size, u, fallback_arg, s_cat);
    }

    if (tid == 0) {
        if (sampled < 0 || sampled >= vocab_size) sampled = 0;
        if (out_sampled_ids != nullptr) out_sampled_ids[r] = sampled;
        if (gen_token_counts != nullptr) {
            uint16_t* cnt_p = &gen_token_counts[int64_t(req_slot) * vocab_size + sampled];
            if (*cnt_p < 65535u) *cnt_p = static_cast<uint16_t>(*cnt_p + 1u);
        }
    }
}

// ============================================================================
// 5. Lossless Speculative Rejection Sampling Verify (Rank 0, Permanent req_slot!)
// ============================================================================
__global__ __launch_bounds__(1024, 1)
void mtp_speculative_verify_rank0_kernel(
    const float*                  __restrict__ target_probs_f32,
    const int32_t*                __restrict__ target_argmax,
    const float*                  __restrict__ draft_probs_f32,
    const int32_t*                __restrict__ step_input_ids,
    const SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*                __restrict__ req_slots,
    uint16_t*                     __restrict__ gen_token_counts,
    int32_t*                      __restrict__ out_emitted_ids,
    int32_t*                      __restrict__ out_num_accepted,
    int32_t mtp_k, int32_t max_spec_k, int32_t vocab_size
) {
    const int tid = int(threadIdx.x);
    const int r   = int(blockIdx.x);

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const SybilaSlotSamplingDesc desc = slot_descs[req_slot];
    const int32_t qlen     = mtp_k + 1;
    const int64_t row_base = int64_t(r) * qlen;

    __shared__ CategoricalScratch s_cat;
    __shared__ double             s_wave_sum[core::kWavesPerBlock<1024>];
    __shared__ double             s_res_sum;
    __shared__ int32_t            s_reject_j;

    auto clamp_vid = [vocab_size](int32_t t) -> int32_t {
        return (t >= 0 && t < vocab_size) ? t : 0;
    };

    if (!is_finite_f32(desc.temperature) || desc.temperature <= 0.0f || desc.temperature < 1e-6f) {
        if (tid == 0) {
            int32_t n_acc = 1;
            for (int32_t j = 0; j < mtp_k; ++j) {
                const int32_t em = clamp_vid((target_argmax != nullptr) ? target_argmax[row_base + j] : 0);
                out_emitted_ids[row_base + j] = em;
                if (em == step_input_ids[row_base + j + 1]) n_acc = j + 2;
                else break;
            }
            if (n_acc == qlen) {
                out_emitted_ids[row_base + mtp_k] = clamp_vid((target_argmax != nullptr) ? target_argmax[row_base + mtp_k] : 0);
            }
            for (int32_t j = n_acc; j < qlen; ++j) out_emitted_ids[row_base + j] = -1;
            out_num_accepted[r] = n_acc;

            if (gen_token_counts != nullptr) {
                uint16_t* slot_cnt = gen_token_counts + int64_t(req_slot) * vocab_size;
                for (int32_t j = 0; j < n_acc; ++j) {
                    const int32_t tok = out_emitted_ids[row_base + j];
                    if (tok >= 0 && tok < vocab_size && slot_cnt[tok] < 65535u) {
                        slot_cnt[tok] = static_cast<uint16_t>(slot_cnt[tok] + 1u);
                    }
                }
            }
        }
        return;
    }

    if (tid == 0) {
        int32_t rej = mtp_k;
        for (int32_t j = 0; j < mtp_k; ++j) {
            const int32_t d = step_input_ids[row_base + j + 1];
            const float p_d = (d >= 0 && d < vocab_size)
                ? target_probs_f32[(row_base + j) * int64_t(vocab_size) + d] : 0.0f;
            const float q_d = (draft_probs_f32 != nullptr && j < max_spec_k && d >= 0 && d < vocab_size)
                ? draft_probs_f32[(int64_t(req_slot) * max_spec_k + j) * int64_t(vocab_size) + d] : 0.0f;
            const double acc_prob = (!(q_d > 0.0f)) ? 0.0 : ((p_d >= q_d) ? 1.0 : (double(p_d) / double(q_d)));
            const double u_acc = philox_u01(desc.seed, desc.rng_step, static_cast<uint32_t>(j), 1u);
            if (u_acc < acc_prob) {
                out_emitted_ids[row_base + j] = d;
            } else {
                rej = j;
                break;
            }
        }
        s_reject_j = rej;
    }
    __syncthreads();

    const int32_t reject_j     = s_reject_j;
    const float*  p_row        = target_probs_f32 + (row_base + reject_j) * int64_t(vocab_size);
    const int32_t fallback_arg = clamp_vid((target_argmax != nullptr) ? target_argmax[row_base + reject_j] : 0);
    const double  u_res        = philox_u01(desc.seed, desc.rng_step, static_cast<uint32_t>(reject_j), 2u);

    int32_t final_tok = fallback_arg;
    if (reject_j < mtp_k && reject_j < max_spec_k && draft_probs_f32 != nullptr) {
        const float* q_row = draft_probs_f32 + (int64_t(req_slot) * max_spec_k + reject_j) * int64_t(vocab_size);
        double local_res = 0.0;
        for (int v = tid; v < vocab_size; v += 1024) {
            const double diff = double(p_row[v]) - double(q_row[v]);
            if (diff > 0.0) local_res += diff;
        }
        const double res_sum = block_sum_1024_f64(local_res, s_wave_sum, &s_res_sum);
        if (res_sum > 1e-12) {
            final_tok = block_categorical_sample_1024(
                ResidualProbFn{p_row, q_row, 1.0 / res_sum}, vocab_size, u_res, fallback_arg, s_cat);
        } else {
            final_tok = block_categorical_sample_1024(DirectProbFn{p_row}, vocab_size, u_res, fallback_arg, s_cat);
        }
    } else {
        final_tok = block_categorical_sample_1024(DirectProbFn{p_row}, vocab_size, u_res, fallback_arg, s_cat);
    }

    if (tid == 0) {
        const int32_t n_acc = reject_j + 1;
        out_emitted_ids[row_base + reject_j] = clamp_vid(final_tok);
        for (int32_t j = n_acc; j < qlen; ++j) out_emitted_ids[row_base + j] = -1;
        out_num_accepted[r] = n_acc;
        if (gen_token_counts != nullptr) {
            uint16_t* slot_cnt = gen_token_counts + int64_t(req_slot) * vocab_size;
            for (int32_t j = 0; j < n_acc; ++j) {
                const int32_t tok = out_emitted_ids[row_base + j];
                if (tok >= 0 && tok < vocab_size && slot_cnt[tok] < 65535u) {
                    slot_cnt[tok] = static_cast<uint16_t>(slot_cnt[tok] + 1u);
                }
            }
        }
    }
}

// ============================================================================
// 6. GPU-Resident MTP Verify, Zero-Copy Commit, Seed Select & 64-Bit Publish
// ============================================================================
__global__ __launch_bounds__(64)
void mtp_verify_and_commit_kernel(
    const int32_t* __restrict__ target_preds,
    const int32_t* __restrict__ step_input_ids,
    const int64_t* __restrict__ step_positions,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots,
    int32_t*       __restrict__ committed_slot,
    int32_t*       __restrict__ req_seq_lens,
    int32_t*       __restrict__ out_emitted_ids,
    int32_t*       __restrict__ out_num_accepted,
    int32_t*       __restrict__ mtp_ext_ids,
    int64_t*       __restrict__ mtp_ext_pos,
    int64_t*       __restrict__ mtp_ext_kv_slots,
    int32_t*       __restrict__ next_anchor_ids,
    int32_t num_reqs, int32_t mtp_k
) {
    const int32_t r = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (r >= num_reqs) return;

    const int32_t qlen     = mtp_k + 1;
    const int64_t row_base = int64_t(r) * qlen;
    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;

    int32_t n_acc = 1;
    for (int32_t k = 0; k < mtp_k; ++k) {
        if (target_preds[row_base + k] == step_input_ids[row_base + k + 1]) n_acc = k + 2;
        else break;
    }

    const int64_t c_pos = step_positions[row_base + 0];
    if (committed_slot != nullptr && state_pool_slots > 0) {
        committed_slot[req_slot] = (committed_slot[req_slot] + n_acc) % state_pool_slots;
    }
    if (req_seq_lens != nullptr)     req_seq_lens[req_slot] = static_cast<int32_t>(c_pos + int64_t(n_acc));
    if (out_num_accepted != nullptr) out_num_accepted[r]    = n_acc;
    if (next_anchor_ids != nullptr)  next_anchor_ids[r]     = target_preds[row_base + n_acc - 1];

    for (int32_t j = 0; j < qlen; ++j) {
        const int32_t pred_j = target_preds[row_base + j];
        const bool accepted  = (j < n_acc);
        const int64_t pos_j  = c_pos + int64_t(j);

        if (out_emitted_ids != nullptr)  out_emitted_ids[row_base + j]  = accepted ? pred_j : -1;
        if (mtp_ext_ids != nullptr)      mtp_ext_ids[row_base + j]      = accepted ? pred_j : 0;
        if (mtp_ext_pos != nullptr)      mtp_ext_pos[row_base + j]      = pos_j;
        if (mtp_ext_kv_slots != nullptr) {
            mtp_ext_kv_slots[row_base + j] = accepted
                ? calc_kv_slot(block_table, req_slot, bt_stride, kv_block_size, pos_j) : -1LL;
        }
    }
}

__global__ __launch_bounds__(64)
void mtp_commit_from_decisions_kernel(
    const int32_t*              decided_emitted_ids,
    const int32_t*              decided_num_accepted,
    const int64_t* __restrict__ step_positions,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots,
    int32_t*       __restrict__ committed_slot,
    int32_t*       __restrict__ req_seq_lens,
    int32_t*                    out_emitted_ids,
    int32_t*                    out_num_accepted,
    int32_t*       __restrict__ mtp_ext_ids,
    int64_t*       __restrict__ mtp_ext_pos,
    int64_t*       __restrict__ mtp_ext_kv_slots,
    int32_t*       __restrict__ next_anchor_ids,
    int32_t num_reqs, int32_t mtp_k
) {
    const int32_t r = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (r >= num_reqs) return;

    const int32_t qlen     = mtp_k + 1;
    const int64_t row_base = int64_t(r) * qlen;
    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;

    int32_t n_acc = decided_num_accepted[r];
    if (n_acc < 1) n_acc = 1;
    if (n_acc > qlen) n_acc = qlen;

    const int64_t c_pos        = step_positions[row_base + 0];
    const int32_t last_emitted = decided_emitted_ids[row_base + n_acc - 1];

    if (committed_slot != nullptr && state_pool_slots > 0) {
        committed_slot[req_slot] = (committed_slot[req_slot] + n_acc) % state_pool_slots;
    }
    if (req_seq_lens != nullptr)     req_seq_lens[req_slot] = static_cast<int32_t>(c_pos + int64_t(n_acc));
    if (out_num_accepted != nullptr) out_num_accepted[r]    = n_acc;
    if (next_anchor_ids != nullptr)  next_anchor_ids[r]     = last_emitted;

    for (int32_t j = 0; j < qlen; ++j) {
        const bool accepted = (j < n_acc);
        const int32_t tok_j = accepted ? decided_emitted_ids[row_base + j] : -1;
        const int64_t pos_j = c_pos + int64_t(j);

        if (out_emitted_ids != nullptr)  out_emitted_ids[row_base + j]  = accepted ? tok_j : -1;
        if (mtp_ext_ids != nullptr)      mtp_ext_ids[row_base + j]      = (accepted && tok_j >= 0) ? tok_j : 0;
        if (mtp_ext_pos != nullptr)      mtp_ext_pos[row_base + j]      = pos_j;
        if (mtp_ext_kv_slots != nullptr) {
            mtp_ext_kv_slots[row_base + j] = accepted
                ? calc_kv_slot(block_table, req_slot, bt_stride, kv_block_size, pos_j) : -1LL;
        }
    }
}

template <bool FROM_STEP_PREDS>
__global__ __launch_bounds__(256)
void mtp_select_extend_seed_kernel(
    const int32_t*  __restrict__ preds,
    const uint16_t* __restrict__ mtp_ext_h,
    const int32_t*  __restrict__ num_accepted,
    const int32_t*  __restrict__ req_slots,
    const int32_t*  __restrict__ req_seq_lens,
    const int32_t*  __restrict__ block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_dim,
    int32_t*        __restrict__ draft_tokens,
    int32_t*        __restrict__ mtp_cur_ids,
    int64_t*        __restrict__ mtp_cur_pos,
    int64_t*        __restrict__ mtp_cur_kv_slots,
    uint16_t*       __restrict__ mtp_cur_h,
    int32_t mtp_k
) {
    const int32_t r    = int32_t(blockIdx.x);
    const int32_t tid  = int32_t(threadIdx.x);
    const int32_t qlen = mtp_k + 1;

    int32_t sel = num_accepted[r] - 1;
    if (sel < 0) sel = 0;
    if (sel > mtp_k) sel = mtp_k;

    const int64_t src_row = int64_t(r) * qlen + sel;
    if (mtp_ext_h != nullptr && mtp_cur_h != nullptr && state_dim > 0) {
        const uint16_t* sp = mtp_ext_h + src_row * state_dim;
        uint16_t*       dp = mtp_cur_h + int64_t(r) * state_dim;
        const bool vec8 = ((state_dim & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(sp) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u);
        if (vec8) {
            const int32_t u4_n = state_dim >> 3;
            const uint4* sp4 = reinterpret_cast<const uint4*>(sp);
            uint4*       dp4 = reinterpret_cast<uint4*>(dp);
            for (int32_t i = tid; i < u4_n; i += 256) dp4[i] = sp4[i];
        } else {
            for (int32_t i = tid; i < state_dim; i += 256) dp[i] = sp[i];
        }
    }

    if (tid == 0) {
        const int32_t d1       = FROM_STEP_PREDS ? preds[r] : preds[src_row];
        const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
        if (req_slot < 0) return;
        const int64_t pos      = int64_t(req_seq_lens[req_slot]);
        draft_tokens[int64_t(r) * mtp_k + 0] = d1;
        mtp_cur_ids[r]      = d1;
        mtp_cur_pos[r]      = pos;
        mtp_cur_kv_slots[r] = calc_kv_slot(block_table, req_slot, bt_stride, kv_block_size, pos);
    }
}

__global__ __launch_bounds__(64)
void mtp_advance_draft_step_kernel(
    const int32_t* __restrict__ mtp_step_preds,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ block_table,
    int32_t bt_stride, int32_t kv_block_size,
    int32_t*       __restrict__ draft_tokens,
    int32_t*       __restrict__ mtp_cur_ids,
    int64_t*       __restrict__ mtp_cur_pos,
    int64_t*       __restrict__ mtp_cur_kv_slots,
    int32_t draft_step_idx, int32_t num_reqs, int32_t mtp_k
) {
    const int32_t r = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (r >= num_reqs) return;

    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const int32_t pred     = mtp_step_preds[r];
    draft_tokens[int64_t(r) * mtp_k + draft_step_idx] = pred;
    mtp_cur_ids[r]         = pred;
    const int64_t next_pos = mtp_cur_pos[r] + 1LL;
    mtp_cur_pos[r]         = next_pos;
    mtp_cur_kv_slots[r]    = calc_kv_slot(block_table, req_slot, bt_stride, kv_block_size, next_pos);
}

// Audit Q1: 64-bit monotonic seq, portable core::system_fence() BEFORE __syncthreads() ahead of release!
__global__ __launch_bounds__(256)
void prepare_next_step_and_publish_kernel(
    const int32_t* __restrict__ next_anchor_ids,
    const int32_t* __restrict__ draft_tokens,
    const int32_t* __restrict__ emitted_ids,
    const int32_t* __restrict__ num_accepted,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ req_seq_lens,
    const int32_t* __restrict__ block_table,
    int32_t bt_stride, int32_t kv_block_size,
    int32_t*       __restrict__ step_input_ids,
    int64_t*       __restrict__ step_positions,
    int64_t*       __restrict__ step_kv_slots,
    int32_t*       __restrict__ step_tok_req_slot,
    const int32_t* __restrict__ eos_ids,
    int32_t num_eos,
    int32_t*       __restrict__ pinned_ring_toks,
    int32_t*       __restrict__ pinned_ring_nacc,
    uint64_t*      __restrict__ pinned_ring_seq,
    uint32_t*      __restrict__ device_stop_flag,
    uint64_t*      __restrict__ dev_ring_seq,
    int32_t num_reqs, int32_t max_reqs_stride, int32_t max_spec_stride, int32_t mtp_k
) {
    __shared__ uint32_t s_hit_eos;
    __shared__ uint64_t s_seq;

    const int tid = int(threadIdx.x);
    if (tid == 0) {
        s_hit_eos = 0u;
        if (dev_ring_seq != nullptr) {
            const uint64_t next_s =
                __hip_atomic_load(dev_ring_seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1ULL;
            __hip_atomic_store(dev_ring_seq, next_s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_seq = next_s;
        } else {
            s_seq = 1ULL;
        }
    }
    __syncthreads();

    const uint64_t seq_num     = s_seq;
    const int32_t  qlen        = mtp_k + 1;
    const int32_t  req_stride  = (max_reqs_stride > 0) ? max_reqs_stride : num_reqs;
    const int32_t  spec_stride = (max_spec_stride > 0) ? max_spec_stride : qlen;
    const int64_t  ring_slot   = static_cast<int64_t>(seq_num % 64ULL);
    const int64_t  total       = int64_t(num_reqs) * int64_t(qlen);

    uint32_t local_eos = 0u;
    for (int64_t idx = tid; idx < total; idx += 256) {
        const int32_t r        = static_cast<int32_t>(idx / qlen);
        const int32_t j        = static_cast<int32_t>(idx - int64_t(r) * qlen);
        const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
        if (req_slot < 0) continue;
        const int64_t base_pos = int64_t(req_seq_lens[req_slot]);

        const int32_t next_tok = (j == 0)
            ? next_anchor_ids[r]
            : ((draft_tokens != nullptr && mtp_k > 0) ? draft_tokens[int64_t(r) * mtp_k + (j - 1)] : 0);
        const int64_t next_pos = base_pos + int64_t(j);

        if (step_input_ids != nullptr)    step_input_ids[idx]    = next_tok;
        if (step_positions != nullptr)    step_positions[idx]    = next_pos;
        if (step_kv_slots != nullptr)     step_kv_slots[idx]     = calc_kv_slot(block_table, req_slot, bt_stride, kv_block_size, next_pos);
        if (step_tok_req_slot != nullptr) step_tok_req_slot[idx] = req_slot;

        const int32_t n_acc  = (num_accepted != nullptr) ? num_accepted[r] : 1;
        const int32_t em_tok = (j < n_acc && emitted_ids != nullptr) ? emitted_ids[idx] : -1;

        if (pinned_ring_toks != nullptr && r < req_stride && j < spec_stride) {
            const int64_t ring_idx = (ring_slot * int64_t(req_stride) + int64_t(r)) * int64_t(spec_stride) + int64_t(j);
            pinned_ring_toks[ring_idx] = em_tok;
        }
        if (j < n_acc && eos_ids != nullptr && num_eos > 0) {
            for (int32_t e = 0; e < num_eos; ++e) {
                if (em_tok == eos_ids[e]) { local_eos = 1u; break; }
            }
        }
    }

    for (int32_t r = tid; r < num_reqs; r += 256) {
        if (pinned_ring_nacc != nullptr && num_accepted != nullptr && r < req_stride) {
            pinned_ring_nacc[ring_slot * int64_t(req_stride) + int64_t(r)] = num_accepted[r];
        }
    }

    if (local_eos != 0u) atomicOr(&s_hit_eos, 1u);

    // Portable system-wide fence BEFORE __syncthreads() so ALL waves' stores are host-visible
    // before thread 0 publishes pinned_ring_seq / device_stop_flag (Audit Q1).
    core::system_fence();
    __syncthreads();

    if (tid == 0) {
        if (s_hit_eos != 0u && device_stop_flag != nullptr) {
            if (pinned_ring_seq != nullptr) {
                __hip_atomic_store(device_stop_flag, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            } else {
                __hip_atomic_store(device_stop_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        if (pinned_ring_seq != nullptr) {
            __hip_atomic_store(pinned_ring_seq, seq_num, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

__global__ __launch_bounds__(64)
void advance_rng_steps_kernel(
    SybilaSlotSamplingDesc* __restrict__ slot_descs,
    const int32_t*          __restrict__ req_slots,
    int32_t num_reqs
) {
    const int32_t r = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (r >= num_reqs) return;
    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot >= 0) slot_descs[req_slot].rng_step += 1ULL;
}

__global__ __launch_bounds__(64)
void penalty_commit_sampled_kernel(
    const int32_t* __restrict__ emitted_ids,
    const int32_t* __restrict__ num_accepted,
    const int32_t* __restrict__ req_slots,
    uint16_t*      __restrict__ gen_token_counts,
    int32_t num_reqs, int32_t max_spec_stride, int32_t vocab_size
) {
    const int32_t r = int32_t(blockIdx.x) * 64 + int32_t(threadIdx.x);
    if (r >= num_reqs) return;
    const int32_t req_slot = (req_slots != nullptr) ? req_slots[r] : r;
    if (req_slot < 0) return;
    const int32_t stride = (max_spec_stride > 0) ? max_spec_stride : 1;
    int32_t n_acc = (num_accepted != nullptr) ? num_accepted[r] : 1;
    if (n_acc < 0) n_acc = 0;
    if (n_acc > stride) n_acc = stride;

    uint16_t* slot_cnt = gen_token_counts + int64_t(req_slot) * vocab_size;
    const int32_t* em  = emitted_ids + int64_t(r) * stride;
    for (int32_t j = 0; j < n_acc; ++j) {
        const int32_t tok = em[j];
        if (tok >= 0 && tok < vocab_size && slot_cnt[tok] < 65535u) {
            slot_cnt[tok] = static_cast<uint16_t>(slot_cnt[tok] + 1u);
        }
    }
}

} // namespace sybila_gen_sampling

// ============================================================================
// Portable Generic Entry Points (15 ops in namespace sybila::kernels::generic)
// ============================================================================
namespace sybila::kernels::generic {

void sybila_gather_selected_rows_bf16(
    const void* src_bf16, const int32_t* num_accepted, void* dst_bf16,
    int32_t num_reqs, int32_t mtp_k, int32_t row_dim, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k < 0 || row_dim <= 0) return;
    sybila_gen_sampling::gather_selected_rows_bf16_kernel<<<static_cast<unsigned int>(num_reqs), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src_bf16),
        num_accepted,
        reinterpret_cast<uint16_t*>(dst_bf16),
        mtp_k, row_dim);
}

void sybila_gather_logits_f32(
    const SybilaLogitsPeers* peers, float* full_logits_f32,
    int32_t num_tokens, hipStream_t stream
) {
    if (peers == nullptr || full_logits_f32 == nullptr || num_tokens <= 0) return;
    if (peers->tp_size <= 0 || peers->tp_size > 8) return;
    if (peers->vocab_local <= 0 || peers->vocab_size <= 0) return;

    if (peers->tp_size == 1 &&
        peers->local_logits[0] == full_logits_f32 &&
        peers->vocab_local == peers->vocab_size) {
        return;
    }

    bool vec4_ok = ((peers->vocab_local & 3) == 0) &&
                   ((peers->vocab_size & 3) == 0) &&
                   ((reinterpret_cast<uintptr_t>(full_logits_f32) & 15u) == 0u);
    if (vec4_ok) {
        for (int r = 0; r < peers->tp_size; ++r) {
            if (peers->local_logits[r] == nullptr ||
                (reinterpret_cast<uintptr_t>(peers->local_logits[r]) & 15u) != 0u) {
                vec4_ok = false;
                break;
            }
        }
    }

    if (vec4_ok) {
        const int32_t vec_cols = peers->vocab_local >> 2;
        dim3 grid(static_cast<unsigned int>(num_tokens),
                  static_cast<unsigned int>((vec_cols + 255) / 256),
                  static_cast<unsigned int>(peers->tp_size));
        sybila_gen_sampling::gather_logits_f32_vec4_kernel<<<grid, 256, 0, stream>>>(*peers, full_logits_f32);
    } else {
        dim3 grid(static_cast<unsigned int>(num_tokens),
                  static_cast<unsigned int>((peers->vocab_local + 255) / 256),
                  static_cast<unsigned int>(peers->tp_size));
        sybila_gen_sampling::gather_logits_f32_scalar_kernel<<<grid, 256, 0, stream>>>(*peers, full_logits_f32);
    }
}

void sybila_apply_vocab_bitmask_and_bias(
    float*          full_logits_f32,
    const uint32_t* vocab_bitmask_u32,
    int32_t         bitmask_words_per_req,
    const int32_t*  bias_token_ids,
    const float*    bias_values,
    const int32_t*  bias_counts,
    int32_t         max_bias_per_req,
    const int32_t*  req_slots,
    int32_t         num_reqs,
    int32_t         rows_per_req,
    int32_t         vocab_size,
    hipStream_t     stream
) {
    if (full_logits_f32 == nullptr || num_reqs <= 0 || rows_per_req <= 0 || vocab_size <= 0) return;
    const bool do_mask = (vocab_bitmask_u32 != nullptr && bitmask_words_per_req > 0);
    const bool do_bias = (bias_token_ids != nullptr && bias_values != nullptr &&
                          bias_counts != nullptr && max_bias_per_req > 0);
    if (!do_mask && !do_bias) return;

    const int64_t total_rows_i64 = int64_t(num_reqs) * int64_t(rows_per_req);
    if (total_rows_i64 <= 0 || total_rows_i64 > 0x7FFFFFFFLL) return;
    const int32_t total_rows = static_cast<int32_t>(total_rows_i64);

    if (do_mask) {
        const int32_t v_blocks = (vocab_size + 255) / 256;
        const unsigned int gy  = static_cast<unsigned int>((v_blocks < 4096) ? v_blocks : 4096);
        const dim3 grid(static_cast<unsigned int>(total_rows), gy);
        sybila_gen_sampling::apply_vocab_bitmask_kernel<<<grid, 256, 0, stream>>>(
            full_logits_f32, vocab_bitmask_u32, bitmask_words_per_req,
            req_slots, rows_per_req, vocab_size);
    }

    if (do_bias) {
        const unsigned int blocks = static_cast<unsigned int>((total_rows + 63) / 64);
        sybila_gen_sampling::apply_sparse_logit_bias_kernel<<<blocks, 64, 0, stream>>>(
            full_logits_f32, bias_token_ids, bias_values, bias_counts,
            max_bias_per_req, req_slots, total_rows, rows_per_req, vocab_size);
    }
}

void sybila_compute_token_logprobs(
    const float*   full_logits_f32,
    const int32_t* chosen_token_ids,
    float*         out_chosen_logprobs,
    int32_t*       out_top_ids,
    float*         out_top_logprobs,
    int32_t        num_rows,
    int32_t        vocab_size,
    int32_t        top_k,
    hipStream_t    stream
) {
    if (full_logits_f32 == nullptr || num_rows <= 0 || vocab_size <= 0) return;
    const bool want_chosen = (chosen_token_ids != nullptr && out_chosen_logprobs != nullptr);
    const int32_t k_clamped = (top_k > 0 && out_top_ids != nullptr && out_top_logprobs != nullptr)
        ? ((top_k > 20) ? 20 : top_k) : 0;
    if (!want_chosen && k_clamped <= 0) return;

    if (k_clamped > 0) {
        sybila_gen_sampling::compute_token_logprobs_topk_kernel<<<static_cast<unsigned int>(num_rows), 512, 0, stream>>>(
            full_logits_f32, chosen_token_ids, out_chosen_logprobs,
            out_top_ids, out_top_logprobs, vocab_size, k_clamped);
    } else {
        sybila_gen_sampling::compute_token_logprobs_chosen_only_kernel<<<static_cast<unsigned int>(num_rows), 512, 0, stream>>>(
            full_logits_f32, chosen_token_ids, out_chosen_logprobs, vocab_size);
    }
}

void sybila_apply_penalties_and_filter_probs(
    float* full_logits_f32, int32_t* out_argmax,
    const uint32_t* prompt_seen_bits, const uint16_t* gen_token_counts,
    const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots,
    const int32_t* lookahead_ids, int32_t lookahead_stride,
    int32_t lookahead_offset, int32_t fixed_lookahead_n,
    int32_t num_reqs, int32_t rows_per_req, int32_t vocab_size, hipStream_t stream
) {
    if (num_reqs <= 0 || rows_per_req <= 0 || vocab_size <= 0) return;
    const int64_t total_rows_i64 = int64_t(num_reqs) * int64_t(rows_per_req);
    if (total_rows_i64 <= 0 || total_rows_i64 > 0x7FFFFFFFLL) return;
    const unsigned int total_rows = static_cast<unsigned int>(total_rows_i64);
    if (total_rows <= static_cast<unsigned int>(sybila_gen_sampling::kMaxSplitRows) && vocab_size >= 8192) {
        const dim3 split_grid(total_rows, static_cast<unsigned int>(sybila_gen_sampling::kSplitCtas));
        sybila_gen_sampling::filter_s1_penalties_max_kernel<<<split_grid, 256, 0, stream>>>(
            full_logits_f32, prompt_seen_bits, gen_token_counts,
            slot_descs, req_slots, lookahead_ids, lookahead_stride, lookahead_offset, fixed_lookahead_n,
            rows_per_req, vocab_size);
        sybila_gen_sampling::filter_s2_compact_softmax_kernel<<<split_grid, 256, 0, stream>>>(
            full_logits_f32, out_argmax, slot_descs, req_slots, rows_per_req, vocab_size);
        sybila_gen_sampling::filter_s3_resolve_cands_kernel<<<total_rows, 1024, 0, stream>>>(
            slot_descs, req_slots, rows_per_req, vocab_size);
        sybila_gen_sampling::filter_s4_finalize_kernel<<<split_grid, 256, 0, stream>>>(
            full_logits_f32, vocab_size);
        sybila_gen_sampling::filter_s5_fallback_kernel<<<total_rows, 1024, 0, stream>>>(
            full_logits_f32, slot_descs, req_slots, rows_per_req, vocab_size);
    } else {
        sybila_gen_sampling::apply_penalties_and_filter_probs_kernel<<<total_rows, 1024, 0, stream>>>(
            full_logits_f32, out_argmax, prompt_seen_bits, gen_token_counts,
            slot_descs, req_slots, lookahead_ids, lookahead_stride, lookahead_offset, fixed_lookahead_n,
            rows_per_req, vocab_size);
    }
}

void sybila_sample_and_record_tokens(
    const float* probs_f32, const int32_t* argmax_ids,
    const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots,
    int32_t* out_sampled_ids, float* dst_draft_probs,
    int32_t draft_step_k, int32_t max_spec_k, uint16_t* gen_token_counts,
    uint32_t rng_tag, int32_t num_reqs, int32_t vocab_size, hipStream_t stream
) {
    if (num_reqs <= 0 || vocab_size <= 0) return;
    sybila_gen_sampling::sample_and_record_tokens_kernel<<<static_cast<unsigned int>(num_reqs), 1024, 0, stream>>>(
        probs_f32, argmax_ids, slot_descs, req_slots,
        out_sampled_ids, dst_draft_probs, draft_step_k, max_spec_k,
        gen_token_counts, rng_tag, vocab_size);
}

void sybila_mtp_speculative_verify_rank0(
    const float* target_probs_f32, const int32_t* target_argmax,
    const float* draft_probs_f32, const int32_t* step_input_ids,
    const SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots,
    uint16_t* gen_token_counts, int32_t* out_emitted_ids, int32_t* out_num_accepted,
    int32_t num_reqs, int32_t mtp_k, int32_t max_spec_k, int32_t vocab_size, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k < 0 || vocab_size <= 0) return;
    sybila_gen_sampling::mtp_speculative_verify_rank0_kernel<<<static_cast<unsigned int>(num_reqs), 1024, 0, stream>>>(
        target_probs_f32, target_argmax, draft_probs_f32, step_input_ids,
        slot_descs, req_slots, gen_token_counts, out_emitted_ids, out_num_accepted,
        mtp_k, max_spec_k, vocab_size);
}

void sybila_mtp_verify_and_commit(
    const int32_t* target_preds, const int32_t* step_input_ids, const int64_t* step_positions,
    const int32_t* req_slots, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots,
    int32_t* committed_slot, int32_t* req_seq_lens,
    int32_t* out_emitted_ids, int32_t* out_num_accepted,
    int32_t* mtp_ext_ids, int64_t* mtp_ext_pos, int64_t* mtp_ext_kv_slots,
    int32_t* next_anchor_ids, int32_t num_reqs, int32_t mtp_k, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k < 0) return;
    const unsigned int blocks = static_cast<unsigned int>((num_reqs + 63) / 64);
    sybila_gen_sampling::mtp_verify_and_commit_kernel<<<blocks, 64, 0, stream>>>(
        target_preds, step_input_ids, step_positions, req_slots, block_table,
        bt_stride, kv_block_size, state_pool_slots, committed_slot, req_seq_lens,
        out_emitted_ids, out_num_accepted, mtp_ext_ids, mtp_ext_pos, mtp_ext_kv_slots,
        next_anchor_ids, num_reqs, mtp_k);
}

void sybila_mtp_commit_from_decisions(
    const int32_t* decided_emitted_ids, const int32_t* decided_num_accepted,
    const int64_t* step_positions, const int32_t* req_slots, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_pool_slots,
    int32_t* committed_slot, int32_t* req_seq_lens,
    int32_t* out_emitted_ids, int32_t* out_num_accepted,
    int32_t* mtp_ext_ids, int64_t* mtp_ext_pos, int64_t* mtp_ext_kv_slots,
    int32_t* next_anchor_ids, int32_t num_reqs, int32_t mtp_k, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k < 0) return;
    const unsigned int blocks = static_cast<unsigned int>((num_reqs + 63) / 64);
    sybila_gen_sampling::mtp_commit_from_decisions_kernel<<<blocks, 64, 0, stream>>>(
        decided_emitted_ids, decided_num_accepted, step_positions, req_slots, block_table,
        bt_stride, kv_block_size, state_pool_slots, committed_slot, req_seq_lens,
        out_emitted_ids, out_num_accepted, mtp_ext_ids, mtp_ext_pos, mtp_ext_kv_slots,
        next_anchor_ids, num_reqs, mtp_k);
}

void sybila_mtp_select_extend_seed(
    const int32_t* mtp_ext_preds, const void* mtp_ext_h, const int32_t* num_accepted,
    const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_dim,
    int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots,
    void* mtp_cur_h, int32_t num_reqs, int32_t mtp_k, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k <= 0) return;
    sybila_gen_sampling::mtp_select_extend_seed_kernel<false><<<static_cast<unsigned int>(num_reqs), 256, 0, stream>>>(
        mtp_ext_preds, reinterpret_cast<const uint16_t*>(mtp_ext_h), num_accepted,
        req_slots, req_seq_lens, block_table, bt_stride, kv_block_size, state_dim,
        draft_tokens, mtp_cur_ids, mtp_cur_pos, mtp_cur_kv_slots,
        reinterpret_cast<uint16_t*>(mtp_cur_h), mtp_k);
}

void sybila_mtp_select_extend_seed_from_step_preds(
    const int32_t* mtp_step_preds, const void* mtp_ext_h, const int32_t* num_accepted,
    const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size, int32_t state_dim,
    int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots,
    void* mtp_cur_h, int32_t num_reqs, int32_t mtp_k, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k <= 0) return;
    sybila_gen_sampling::mtp_select_extend_seed_kernel<true><<<static_cast<unsigned int>(num_reqs), 256, 0, stream>>>(
        mtp_step_preds, reinterpret_cast<const uint16_t*>(mtp_ext_h), num_accepted,
        req_slots, req_seq_lens, block_table, bt_stride, kv_block_size, state_dim,
        draft_tokens, mtp_cur_ids, mtp_cur_pos, mtp_cur_kv_slots,
        reinterpret_cast<uint16_t*>(mtp_cur_h), mtp_k);
}

void sybila_mtp_advance_draft_step(
    const int32_t* mtp_step_preds, const int32_t* req_slots, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size,
    int32_t* draft_tokens, int32_t* mtp_cur_ids, int64_t* mtp_cur_pos, int64_t* mtp_cur_kv_slots,
    int32_t draft_step_idx, int32_t num_reqs, int32_t mtp_k, hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k <= 0 || draft_step_idx < 0 || draft_step_idx >= mtp_k) return;
    const unsigned int blocks = static_cast<unsigned int>((num_reqs + 63) / 64);
    sybila_gen_sampling::mtp_advance_draft_step_kernel<<<blocks, 64, 0, stream>>>(
        mtp_step_preds, req_slots, block_table, bt_stride, kv_block_size,
        draft_tokens, mtp_cur_ids, mtp_cur_pos, mtp_cur_kv_slots,
        draft_step_idx, num_reqs, mtp_k);
}

void sybila_prepare_next_step_and_publish(
    const int32_t* next_anchor_ids, const int32_t* draft_tokens,
    const int32_t* emitted_ids, const int32_t* num_accepted,
    const int32_t* req_slots, const int32_t* req_seq_lens, const int32_t* block_table,
    int32_t bt_stride, int32_t kv_block_size,
    int32_t* step_input_ids, int64_t* step_positions, int64_t* step_kv_slots, int32_t* step_tok_req_slot,
    const int32_t* eos_ids, int32_t num_eos,
    int32_t* pinned_ring_toks, int32_t* pinned_ring_nacc, uint64_t* pinned_ring_seq,
    uint32_t* device_stop_flag, uint64_t* dev_ring_seq,
    int32_t num_reqs, int32_t max_reqs_stride, int32_t max_spec_stride, int32_t mtp_k,
    hipStream_t stream
) {
    if (num_reqs <= 0 || mtp_k < 0) return;
    sybila_gen_sampling::prepare_next_step_and_publish_kernel<<<1, 256, 0, stream>>>(
        next_anchor_ids, draft_tokens, emitted_ids, num_accepted,
        req_slots, req_seq_lens, block_table, bt_stride, kv_block_size,
        step_input_ids, step_positions, step_kv_slots, step_tok_req_slot,
        eos_ids, num_eos, pinned_ring_toks, pinned_ring_nacc, pinned_ring_seq,
        device_stop_flag, dev_ring_seq, num_reqs, max_reqs_stride, max_spec_stride, mtp_k);
}

void sybila_advance_rng_steps(
    SybilaSlotSamplingDesc* slot_descs, const int32_t* req_slots,
    int32_t num_reqs, hipStream_t stream
) {
    if (slot_descs == nullptr || num_reqs <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((num_reqs + 63) / 64);
    sybila_gen_sampling::advance_rng_steps_kernel<<<blocks, 64, 0, stream>>>(slot_descs, req_slots, num_reqs);
}

void sybila_penalty_commit_sampled(
    const int32_t* emitted_ids, const int32_t* num_accepted, const int32_t* req_slots,
    uint16_t* gen_token_counts, int32_t num_reqs, int32_t max_spec_stride,
    int32_t vocab_size, hipStream_t stream
) {
    if (emitted_ids == nullptr || gen_token_counts == nullptr || num_reqs <= 0 || vocab_size <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((num_reqs + 63) / 64);
    sybila_gen_sampling::penalty_commit_sampled_kernel<<<blocks, 64, 0, stream>>>(
        emitted_ids, num_accepted, req_slots, gen_token_counts, num_reqs, max_spec_stride, vocab_size);
}

} // namespace sybila::kernels::generic
