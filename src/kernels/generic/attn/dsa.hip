// ============================================================================
// sybila_core: 100% Portable Pure-HIP Generic NemoChonk DSA (NoPE MQA + Indexer)
// Supports CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), RDNA3/4 (gfx11/12).
// ZERO MFMA, ZERO inline ASM, ZERO hardcoded Wave64 assumptions, STRICT RNE.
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
namespace detail_dsa {

namespace core = sybila::kernels::core;

constexpr int   kKvBlockSize        = sybila::kKvBlockSize; // 64
constexpr int   kDsaTopK            = 2048;
constexpr int   kDsaKvFp8RowBytes   = 528;
constexpr int   kDsaKvBf16RowBytes  = 1024;
constexpr int   kDsaIdxFp8RowBytes  = 132;
constexpr int   kDsaIdxBf16RowBytes = 256;
constexpr float kDsaAttnScale       = 0.0625f;              // 256^(-0.5)
constexpr float kLog2E              = 1.4426950408889634f;
constexpr float kIdxWeightsScale    = 0.04419417382415922f; // 128^(-0.5) * 4^(-0.5)

__device__ __forceinline__ float ceil_pow2_ue8m0(float raw_scale) {
    const uint32_t u = __builtin_bit_cast(uint32_t, raw_scale);
    if (u == 0u) return 0.0f;
    return __builtin_bit_cast(float, (u + 0x007FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint32_t f32_to_desc_key(float x) {
    if (isnan(x)) return 0xFFFFFFFFu;
    if (x == 0.0f) x = 0.0f;
    return ~core::f32_to_ordered_u32_nan_low(x);
}

template <int BlockSize>
__device__ __forceinline__ int32_t block_exclusive_sum_i32(int32_t val, int32_t* s_wave, int32_t& total_out) {
    constexpr int kWaves = core::kWavesPerBlock<BlockSize>;
    const int tid  = int(threadIdx.x);
    const int lane = tid & core::kWarpMask;
    const int wave = tid >> core::kWarpShift;
    int32_t inc = val;
    #pragma unroll
    for (int d = 1; d < core::kWarpSize; d <<= 1) {
        const int32_t x = __shfl_up(inc, d, core::kWarpSize);
        if (lane >= d) inc += x;
    }
    if (lane == core::kWarpMask) s_wave[wave] = inc;
    __syncthreads();
    int32_t before = 0, total = 0;
    #pragma unroll
    for (int w = 0; w < kWaves; ++w) {
        const int32_t ws = s_wave[w];
        if (w < wave) before += ws;
        total += ws;
    }
    __syncthreads();
    total_out = total;
    return before + inc - val;
}

__device__ __forceinline__ void quant_fp8_128_block(
    float val, int tid, float amax_floor, float* s_wave,
    uint8_t* __restrict__ dst_fp8, float* __restrict__ dst_scale
) {
    const float amax      = fmaxf(core::block_max_f32<128>(fabsf(val), s_wave), amax_floor);
    const float scale     = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    const float q         = fminf(fmaxf(val * inv_scale, -448.0f), 448.0f);
    dst_fp8[tid]          = core::f32_to_fp8_e4m3fn_rne(q);
    if (tid == 0) *dst_scale = scale;
}

// ============================================================================
// 1. DSA NoPE Q Split + Paged KV Cache Insert (FP8 528B or BF16 1024B)
//    Grid: dim3(num_tokens, q_heads_local + 1), Block: dim3(128)
// ============================================================================
template <bool KV_FP8>
__global__ void dsa_kv_insert_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    int32_t                      qkv_rows,
    const int64_t*  __restrict__ kv_slots,
    uint8_t*        __restrict__ kv_cache_u8,
    uint16_t*       __restrict__ q_out_bf16,
    int32_t                      q_heads_local
) {
    const int tok = int(blockIdx.x);
    const int bid = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..127

    const uint16_t* row = qkv_bf16 + int64_t(tok) * qkv_rows;

    if (bid < q_heads_local) {
        const uint16_t* q_src = row + int64_t(bid) * 256;
        uint16_t*       q_dst = q_out_bf16 + (int64_t(tok) * q_heads_local + bid) * 256;
        q_dst[tid]       = q_src[tid];
        q_dst[tid + 128] = q_src[tid + 128];
        return;
    }

    const int64_t slot = kv_slots[tok];
    if (slot < 0) return;

    const uint16_t* k_src = row + int64_t(q_heads_local) * 256;
    const uint16_t* v_src = k_src + 256;

    if constexpr (KV_FP8) {
        __shared__ float s_wave[core::kWavesPerBlock<128>];
        uint8_t* dst = kv_cache_u8 + slot * kDsaKvFp8RowBytes;
        float*   sc  = reinterpret_cast<float*>(dst + 512);
        quant_fp8_128_block(core::bf16_to_f32(k_src[tid]),       tid, 0.0f, s_wave, dst + 0,   sc + 0);
        quant_fp8_128_block(core::bf16_to_f32(k_src[tid + 128]), tid, 0.0f, s_wave, dst + 128, sc + 1);
        quant_fp8_128_block(core::bf16_to_f32(v_src[tid]),       tid, 0.0f, s_wave, dst + 256, sc + 2);
        quant_fp8_128_block(core::bf16_to_f32(v_src[tid + 128]), tid, 0.0f, s_wave, dst + 384, sc + 3);
    } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(kv_cache_u8 + slot * kDsaKvBf16RowBytes);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            dst[p * 128 + tid] = k_src[p * 128 + tid];
        }
    }
}

// ============================================================================
// 2. Indexer K LayerNorm(128) + BF16 Round-Trip + Paged Cache Insert
//    Grid: dim3(num_tokens), Block: dim3(128)
// ============================================================================
template <bool IDX_FP8>
__global__ void dsa_indexer_k_insert_kernel(
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    const uint16_t* __restrict__ k_norm_w_bf16,
    const uint16_t* __restrict__ k_norm_b_bf16,
    const int64_t*  __restrict__ kv_slots,
    uint8_t*        __restrict__ idx_k_cache_u8,
    float                        eps
) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x); // 0..127
    const int64_t slot = kv_slots[tok];
    if (slot < 0) return;

    __shared__ float s_wave[core::kWavesPerBlock<128>];

    const float x    = core::bf16_to_f32(wk_weights_bf16[int64_t(tok) * stride_cols + tid]);
    const float mean = core::block_sum_f32<128>(x, s_wave) * (1.0f / 128.0f);
    const float df   = x - mean;
    const float var  = core::block_sum_f32<128>(df * df, s_wave) * (1.0f / 128.0f);
    const float rstd = rsqrtf(var + eps);

    const float w = (k_norm_w_bf16 != nullptr) ? core::bf16_to_f32(k_norm_w_bf16[tid]) : 1.0f;
    const float b = (k_norm_b_bf16 != nullptr) ? core::bf16_to_f32(k_norm_b_bf16[tid]) : 0.0f;
    const uint16_t nb = core::f32_to_bf16_rne(fmaf(df * rstd, w, b));

    if constexpr (IDX_FP8) {
        uint8_t* dst = idx_k_cache_u8 + slot * kDsaIdxFp8RowBytes;
        float*   sc  = reinterpret_cast<float*>(dst + 128);
        quant_fp8_128_block(core::bf16_to_f32(nb), tid, 1.0e-10f, s_wave, dst, sc);
    } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(idx_k_cache_u8 + slot * kDsaIdxBf16RowBytes);
        dst[tid] = nb;
    }
}

// ============================================================================
// 3. Lightning Indexer Scoring & Exact Causal Top-2048 Selection
//    - Portable 2-Stage (Score All + 3-Pass Radix TopK-2048) using split_scratch
//    - Portable 1-Stage Streaming Bitonic-4096 Fallback when split_scratch==null
// ============================================================================
template <bool IDX_FP8, int BlockSize>
__device__ __forceinline__ void prepare_indexer_q_lds(
    const uint16_t* __restrict__ q_idx_bf16,
    const uint16_t* __restrict__ wk_weights_bf16,
    int32_t                      stride_cols,
    int                          tok,
    int                          tid,
    float                        s_q[4][128],
    float                        s_w[4],
    float*                       s_wave
) {
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float x = (tid < 128)
            ? core::bf16_to_f32(q_idx_bf16[int64_t(tok) * 512 + h * 128 + tid])
            : 0.0f;
        if constexpr (IDX_FP8) {
            const float amax    = fmaxf(core::block_max_f32<BlockSize>(fabsf(x), s_wave), 1.0e-10f);
            const float q_scale = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
            const float inv_s   = (q_scale > 0.0f) ? (1.0f / q_scale) : 0.0f;
            if (tid < 128) {
                const uint8_t e = core::f32_to_fp8_e4m3fn_rne(fminf(fmaxf(x * inv_s, -448.0f), 448.0f));
                s_q[h][tid] = core::fp8_e4m3fn_to_f32(e);
            }
            if (tid == 0) {
                const float w_raw = core::bf16_to_f32(wk_weights_bf16[int64_t(tok) * stride_cols + 128 + h]);
                s_w[h] = w_raw * q_scale * kIdxWeightsScale;
            }
        } else {
            if (tid < 128) s_q[h][tid] = x;
            if (tid == 0) {
                const float w_raw = core::bf16_to_f32(wk_weights_bf16[int64_t(tok) * stride_cols + 128 + h]);
                s_w[h] = w_raw * kIdxWeightsScale;
            }
        }
    }
    __syncthreads();
}

// 4 threads (sub = 0..3) cooperate to score 1 key across 128 dims (32 dims/thread).
// 4-lane xor shuffle (off=2,1) is strictly intra-warp on BOTH Wave32 and Wave64!
template <bool IDX_FP8>
__device__ __forceinline__ float score_one_key_4thr(
    const uint8_t* __restrict__ idx_k_cache_u8,
    int32_t                     phys_blk,
    int                         off_in_blk,
    int                         sub,
    const float                 s_q[4][128],
    const float                 s_w[4]
) {
    const int d_base = sub * 32;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float k_scale = 1.0f;

    if constexpr (IDX_FP8) {
        const uint8_t* kr = idx_k_cache_u8 + (int64_t(phys_blk) * kKvBlockSize + off_in_blk) * kDsaIdxFp8RowBytes;
        k_scale = *reinterpret_cast<const float*>(kr + 128);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int d = d_base + i;
            const float kv = core::fp8_e4m3fn_to_f32(kr[d]);
            d0 = fmaf(s_q[0][d], kv, d0);
            d1 = fmaf(s_q[1][d], kv, d1);
            d2 = fmaf(s_q[2][d], kv, d2);
            d3 = fmaf(s_q[3][d], kv, d3);
        }
    } else {
        const uint16_t* kr = reinterpret_cast<const uint16_t*>(
            idx_k_cache_u8 + (int64_t(phys_blk) * kKvBlockSize + off_in_blk) * kDsaIdxBf16RowBytes);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int d = d_base + i;
            const float kv = core::bf16_to_f32(kr[d]);
            d0 = fmaf(s_q[0][d], kv, d0);
            d1 = fmaf(s_q[1][d], kv, d1);
            d2 = fmaf(s_q[2][d], kv, d2);
            d3 = fmaf(s_q[3][d], kv, d3);
        }
    }

    #pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
        d0 += __shfl_xor(d0, off, core::kWarpSize);
        d1 += __shfl_xor(d1, off, core::kWarpSize);
        d2 += __shfl_xor(d2, off, core::kWarpSize);
        d3 += __shfl_xor(d3, off, core::kWarpSize);
    }

    float sc = s_w[0] * fmaxf(0.0f, d0 * k_scale);
    sc = fmaf(s_w[1], fmaxf(0.0f, d1 * k_scale), sc);
    sc = fmaf(s_w[2], fmaxf(0.0f, d2 * k_scale), sc);
    sc = fmaf(s_w[3], fmaxf(0.0f, d3 * k_scale), sc);
    return sc;
}

template <bool IDX_FP8>
__global__ void dsa_indexer_score_all_kernel(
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
    int32_t                      tok_offset,
    int32_t                      num_score_ctas
) {
    const int ltok   = int(blockIdx.x);
    const int gtok   = tok_offset + ltok;
    const int cta_id = int(blockIdx.y);
    const int tid    = int(threadIdx.x); // 0..255
    const int k_loc  = tid >> 2;         // 0..63 (1 full KV block per step!)
    const int sub    = tid & 3;          // 0..3

    const int64_t pos        = positions[gtok];
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    int64_t seq_len          = (pos >= 0) ? (pos + 1) : 0;
    if (seq_len > max_pos_bt) seq_len = max_pos_bt;
    if (seq_len <= kDsaTopK) return;

    const int req = token_to_req_slot[gtok];
    if (req < 0) return;

    __shared__ float s_q[4][128];
    __shared__ float s_w[4];
    __shared__ float s_wave[core::kWavesPerBlock<256>];

    prepare_indexer_q_lds<IDX_FP8, 256>(
        q_idx_bf16, wk_weights_bf16, stride_cols, gtok, tid, s_q, s_w, s_wave);

    const int32_t* bt_row   = block_table + int64_t(req) * bt_stride;
    const int64_t  num_blks = (seq_len + kKvBlockSize - 1) / kKvBlockSize;
    float*         out_row  = scores_f32 + int64_t(ltok) * score_stride;
    constexpr float kNegInf = -__builtin_inff();

    for (int64_t blk = cta_id; blk < num_blks; blk += num_score_ctas) {
        const int32_t phys_blk = bt_row[blk];
        const int64_t pk       = blk * kKvBlockSize + k_loc;
        if (pk < seq_len) {
            float sc = kNegInf;
            if (phys_blk >= 0) {
                sc = score_one_key_4thr<IDX_FP8>(idx_k_cache_u8, phys_blk, k_loc, sub, s_q, s_w);
            }
            if (sub == 0) out_row[pk] = sc;
        }
    }
}

__global__ void dsa_indexer_radix_topk2048_kernel(
    const float*   __restrict__ scores_f32,
    int64_t                     score_stride,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req_slot,
    int32_t                     bt_stride,
    int32_t*       __restrict__ out_topk_indices,
    int32_t                     tok_offset
) {
    const int ltok = int(blockIdx.x);
    const int gtok = tok_offset + ltok;
    const int tid  = int(threadIdx.x); // 0..511

    const int64_t pos        = positions[gtok];
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    const int64_t seq_len    = (pos >= 0) ? ((pos < max_pos_bt) ? (pos + 1) : max_pos_bt) : 0;

    int32_t* out_row = out_topk_indices + int64_t(gtok) * kDsaTopK;

    if (seq_len <= kDsaTopK) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = tid + p * 512;
            out_row[i] = (i < seq_len) ? i : -1;
        }
        return;
    }
    if (token_to_req_slot[gtok] < 0) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) out_row[tid + p * 512] = -1;
        return;
    }

    const float*  row    = scores_f32 + int64_t(ltok) * score_stride;
    const int32_t slen32 = static_cast<int32_t>(seq_len);

    __shared__ int32_t s_hist[2048];
    __shared__ int32_t s_wave[core::kWavesPerBlock<512>];
    __shared__ int32_t s_cut_bin;
    __shared__ int32_t s_above;
    __shared__ int32_t s_in_bin;
    __shared__ int32_t s_emitted;

    if (tid == 0) s_emitted = 0;
    __syncthreads();

    uint32_t prefix = 0u;
    int32_t  needed = kDsaTopK;

    for (int pass = 0; pass < 3 && needed > 0; ++pass) {
        const int      shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int      nbins = (pass < 2) ? 2048 : 1024;
        const uint32_t bmask = uint32_t(nbins - 1);
        const uint32_t pmask = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);

        for (int i = tid; i < nbins; i += 512) s_hist[i] = 0;
        if (tid == 0) { s_cut_bin = nbins - 1; s_above = 0; s_in_bin = 0; }
        __syncthreads();

        for (int32_t i = tid; i < slen32; i += 512) {
            const uint32_t k = f32_to_desc_key(row[i]);
            if ((k & pmask) == prefix) atomicAdd(&s_hist[(k >> shift) & bmask], 1);
        }
        __syncthreads();

        const int per_t = nbins >> 9; // 4 for 2048, 2 for 1024
        int32_t sum = 0;
        for (int j = 0; j < per_t; ++j) sum += s_hist[tid * per_t + j];
        int32_t total_unused = 0;
        const int32_t excl = block_exclusive_sum_i32<512>(sum, s_wave, total_unused);
        const int32_t incl = excl + sum;
        if (excl < needed && incl >= needed) {
            int32_t run = excl;
            for (int j = 0; j < per_t; ++j) {
                const int32_t c = s_hist[tid * per_t + j];
                if (run + c >= needed) {
                    s_cut_bin = tid * per_t + j;
                    s_above   = run;
                    s_in_bin  = c;
                    break;
                }
                run += c;
            }
        }
        __syncthreads();

        const uint32_t cbin    = uint32_t(s_cut_bin);
        const int32_t  above   = s_above;
        const bool     take_le = (s_in_bin == (needed - above));
        __syncthreads();

        if (above > 0 || take_le) {
            for (int32_t i = tid; i < slen32; i += 512) {
                const uint32_t k = f32_to_desc_key(row[i]);
                if ((k & pmask) == prefix) {
                    const uint32_t b = (k >> shift) & bmask;
                    if (take_le ? (b <= cbin) : (b < cbin)) {
                        const int32_t dst = atomicAdd(&s_emitted, 1);
                        if (dst < kDsaTopK) out_row[dst] = i;
                    }
                }
            }
            __syncthreads();
        }
        if (take_le) return;
        prefix |= (cbin << shift);
        needed -= above;
    }

    // Exact tie-breaking by ascending index order
    int32_t cur_emitted = s_emitted;
    for (int32_t base = 0; base < slen32 && needed > 0; base += 512) {
        const int32_t idx = base + tid;
        const int32_t hit = (idx < slen32 && f32_to_desc_key(row[idx]) == prefix) ? 1 : 0;
        int32_t blk_tot = 0;
        const int32_t rank = block_exclusive_sum_i32<512>(hit, s_wave, blk_tot);
        if (hit && rank < needed) out_row[cur_emitted + rank] = idx;
        const int32_t take = (blk_tot < needed) ? blk_tot : needed;
        cur_emitted += take;
        needed      -= take;
    }
}

__device__ __forceinline__ void bitonic_sort_4096_desc(float* s_val, int32_t* s_idx, int tid) {
    for (int k = 2; k <= 4096; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low_mask = j - 1;
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int p      = tid + pass * 512;
                const int i      = ((p & ~low_mask) << 1) | (p & low_mask);
                const int ixj    = i | j;
                const bool desc  = ((i & k) == 0);
                const float va   = s_val[i], vb = s_val[ixj];
                const int32_t ia = s_idx[i], ib = s_idx[ixj];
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
__global__ void dsa_indexer_select_noscratch_kernel(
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
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x); // 0..511

    const int64_t pos        = positions[tok];
    const int64_t max_pos_bt = int64_t(bt_stride) * kKvBlockSize;
    int64_t seq_len          = (pos >= 0) ? (pos + 1) : 0;
    if (seq_len > max_pos_bt) seq_len = max_pos_bt;

    int32_t* out_row = out_topk_indices + int64_t(tok) * kDsaTopK;
    if (seq_len <= kDsaTopK) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int i = tid + p * 512;
            out_row[i] = (i < seq_len) ? i : -1;
        }
        return;
    }
    const int req = token_to_req_slot[tok];
    if (req < 0) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) out_row[tid + p * 512] = -1;
        return;
    }

    __shared__ float   s_q[4][128];
    __shared__ float   s_w[4];
    __shared__ float   s_wave[core::kWavesPerBlock<512>];
    __shared__ float   s_val[4096];
    __shared__ int32_t s_idx[4096];

    prepare_indexer_q_lds<IDX_FP8, 512>(
        q_idx_bf16, wk_weights_bf16, stride_cols, tok, tid, s_q, s_w, s_wave);

    constexpr float kNegInf = -__builtin_inff();
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        s_val[tid + p * 512] = kNegInf;
        s_idx[tid + p * 512] = -1;
    }
    __syncthreads();

    const int32_t* bt_row = block_table + int64_t(req) * bt_stride;
    const int key_id = tid >> 2; // 0..127
    const int sub    = tid & 3;  // 0..3

    for (int64_t base = 0; base < seq_len; base += 2048) {
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int loc = p * 128 + key_id;
            const int64_t pk = base + loc;
            float sc = kNegInf;
            int32_t id = -1;
            if (pk < seq_len) {
                const int32_t pblk = bt_row[pk / kKvBlockSize];
                if (pblk >= 0) {
                    sc = score_one_key_4thr<IDX_FP8>(idx_k_cache_u8, pblk, int(pk % kKvBlockSize), sub, s_q, s_w);
                    id = int32_t(pk);
                }
            }
            if (sub == 0) {
                s_val[2048 + loc] = sc;
                s_idx[2048 + loc] = id;
            }
        }
        __syncthreads();
        bitonic_sort_4096_desc(s_val, s_idx, tid);
    }

    #pragma unroll
    for (int p = 0; p < 4; ++p) out_row[tid + p * 512] = s_idx[tid + p * 512];
}

// ============================================================================
// 4. Portable Paged MQA Attention (Decode + Split-K Reduce + Prefill)
//    Stage 1 Grid: dim3(num_tokens, q_heads_local, splits), Block: dim3(256)
//    - Thread tid (0..255) owns head_dim = tid.
// ============================================================================
template <bool SINGLE_PASS, bool IS_SPARSE, bool KV_FP8>
__global__ void dsa_paged_mqa_kernel(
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
    uint16_t*       __restrict__ out_bf16,
    int32_t                      q_heads_local,
    int32_t                      num_splits
) {
    const int tok   = int(blockIdx.x);
    const int hq    = int(blockIdx.y);
    const int split = SINGLE_PASS ? 0 : int(blockIdx.z);
    const int tid   = int(threadIdx.x); // 0..255 = head_dim

    __shared__ float s_wave[core::kWavesPerBlock<256>];

    const int32_t  req_slot = token_to_req_slot[tok];
    const int64_t  max_pos  = positions[tok];
    const int32_t* bt_row   = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const int32_t* topk_row = IS_SPARSE ? (topk_indices + int64_t(tok) * num_indices) : nullptr;

    const int64_t max_bt_kv = int64_t(bt_stride) * kKvBlockSize;
    const int64_t raw_kv    = (req_slot >= 0 && max_pos >= 0)
        ? (IS_SPARSE ? int64_t(num_indices) : ((max_pos + 1 < max_bt_kv) ? (max_pos + 1) : max_bt_kv))
        : 0LL;
    const int64_t total_kv  = raw_kv;
    const int64_t sp_tot    = SINGLE_PASS ? 1LL : int64_t(num_splits);
    const int64_t chunk     = (total_kv + sp_tot - 1) / sp_tot;
    const int64_t j_start   = int64_t(split) * chunk;
    const int64_t j_end     = (j_start + chunk < total_kv) ? (j_start + chunk) : total_kv;

    const float q_d = core::bf16_to_f32(q_bf16[(int64_t(tok) * q_heads_local + hq) * 256 + tid])
                    * (kDsaAttnScale * kLog2E);

    constexpr float kNegInf = -__builtin_inff();
    float m_max = kNegInf;
    float l_sum = 0.0f;
    float o_d   = 0.0f;

    for (int64_t j = j_start; j < j_end; ++j) {
        const int64_t pos_kv = IS_SPARSE ? int64_t(topk_row[j]) : j;
        if (pos_kv < 0 || pos_kv > max_pos) continue;
        const int64_t lblk = pos_kv / kKvBlockSize;
        if (lblk >= bt_stride) continue;
        const int32_t pblk = bt_row[lblk];
        if (pblk < 0) continue;

        const int64_t pt = int64_t(pblk) * kKvBlockSize + (pos_kv % kKvBlockSize);
        float k_d = 0.0f, v_d = 0.0f;
        if constexpr (KV_FP8) {
            const uint8_t* row = kv_cache_u8 + pt * kDsaKvFp8RowBytes;
            const float*   sc  = reinterpret_cast<const float*>(row + 512);
            const int half = tid >> 7; // 0 for [0..127], 1 for [128..255]
            k_d = core::fp8_e4m3fn_to_f32(row[tid])       * sc[half];
            v_d = core::fp8_e4m3fn_to_f32(row[256 + tid]) * sc[2 + half];
        } else {
            const uint16_t* row = reinterpret_cast<const uint16_t*>(kv_cache_u8 + pt * kDsaKvBf16RowBytes);
            k_d = core::bf16_to_f32(row[tid]);
            v_d = core::bf16_to_f32(row[256 + tid]);
        }

        const float qk = core::block_sum_f32<256>(q_d * k_d, s_wave);
        if (isfinite(qk)) {
            const float nm = fmaxf(m_max, qk);
            const float al = (m_max == kNegInf || !isfinite(nm)) ? 0.0f : exp2f(m_max - nm);
            const float p  = isfinite(nm) ? exp2f(qk - nm) : 0.0f;
            l_sum = fmaf(l_sum, al, p);
            o_d   = fmaf(o_d, al, p * v_d);
            m_max = nm;
        }
    }

    if constexpr (SINGLE_PASS) {
        const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
        out_bf16[(int64_t(tok) * q_heads_local + hq) * 256 + tid] = core::f32_to_bf16_rne(o_d * inv_l);
    } else {
        const int64_t sbase = (int64_t(tok) * q_heads_local + hq) * num_splits + split;
        split_o[sbase * 256 + tid] = o_d;
        if (tid == 0) {
            split_m[sbase] = m_max;
            split_l[sbase] = l_sum;
        }
    }
}

__global__ void dsa_mqa_splitk_reduce_kernel(
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const float* __restrict__ split_o,
    uint16_t*    __restrict__ out_bf16,
    int32_t                   q_heads_local,
    int32_t                   num_splits
) {
    const int tok = int(blockIdx.x);
    const int hq  = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..255

    const int64_t base = (int64_t(tok) * q_heads_local + hq) * num_splits;
    constexpr float kNegInf = -__builtin_inff();

    float m_max = kNegInf;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = split_m[base + s];
        const float ls = split_l[base + s];
        if (ls > 0.0f && isfinite(ms) && ms > m_max) m_max = ms;
    }

    float l_tot = 0.0f;
    float o_d   = 0.0f;
    if (isfinite(m_max)) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = split_l[base + s];
            const float ms = split_m[base + s];
            if (ls <= 0.0f || !isfinite(ms)) continue;
            const float w = isfinite(ms - m_max) ? exp2f(ms - m_max) : 0.0f;
            l_tot = fmaf(ls, w, l_tot);
            o_d   = fmaf(split_o[(base + s) * 256 + tid], w, o_d);
        }
    }

    const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
    out_bf16[(int64_t(tok) * q_heads_local + hq) * 256 + tid] = core::f32_to_bf16_rne(o_d * inv_l);
}

} // namespace detail_dsa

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
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local + 1));
    if (kv_fp8) {
        detail_dsa::dsa_kv_insert_kernel<true><<<grid, dim3(128u), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qkv_bf16), qkv_rows, kv_slots,
            reinterpret_cast<uint8_t*>(kv_cache), reinterpret_cast<uint16_t*>(q_out_bf16), q_heads_local);
    } else {
        detail_dsa::dsa_kv_insert_kernel<false><<<grid, dim3(128u), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qkv_bf16), qkv_rows, kv_slots,
            reinterpret_cast<uint8_t*>(kv_cache), reinterpret_cast<uint16_t*>(q_out_bf16), q_heads_local);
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
    const dim3 grid(static_cast<unsigned>(num_tokens));
    if (idx_fp8) {
        detail_dsa::dsa_indexer_k_insert_kernel<true><<<grid, dim3(128u), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(wk_weights_bf16), stride_cols,
            reinterpret_cast<const uint16_t*>(k_norm_w_bf16),
            reinterpret_cast<const uint16_t*>(k_norm_b_bf16),
            kv_slots, reinterpret_cast<uint8_t*>(idx_k_cache), eps);
    } else {
        detail_dsa::dsa_indexer_k_insert_kernel<false><<<grid, dim3(128u), 0, stream>>>(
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

    const auto* q16  = reinterpret_cast<const uint16_t*>(q_idx_bf16);
    const auto* wk16 = reinterpret_cast<const uint16_t*>(wk_weights_bf16);
    const auto* kc8  = reinterpret_cast<const uint8_t*>(idx_k_cache);

    const int64_t score_stride = int64_t(bt_stride) * detail_dsa::kKvBlockSize;
    constexpr int64_t kScoresBudget = 28LL * 1024 * 1024;

    if (split_scratch != nullptr && score_stride * 4LL <= kScoresBudget) {
        int32_t chunk_max = static_cast<int32_t>(kScoresBudget / (score_stride * 4LL));
        if (chunk_max > 1024) chunk_max = 1024;
        if (chunk_max < 1) chunk_max = 1;
        float* scores_f32 = reinterpret_cast<float*>(split_scratch);

        for (int32_t tok_off = 0; tok_off < num_tokens; tok_off += chunk_max) {
            const int32_t C = ((num_tokens - tok_off) < chunk_max) ? (num_tokens - tok_off) : chunk_max;
            int32_t score_ctas = (bt_stride < 32) ? bt_stride : 32;
            if (C >= 32 && score_ctas > 8) score_ctas = 8;
            if (score_ctas < 1) score_ctas = 1;

            const dim3 score_grid(static_cast<unsigned>(C), static_cast<unsigned>(score_ctas));
            if (idx_fp8) {
                detail_dsa::dsa_indexer_score_all_kernel<true><<<score_grid, dim3(256u), 0, stream>>>(
                    q16, wk16, stride_cols, positions, token_to_req_slot, block_table, bt_stride,
                    kc8, scores_f32, score_stride, tok_off, score_ctas);
            } else {
                detail_dsa::dsa_indexer_score_all_kernel<false><<<score_grid, dim3(256u), 0, stream>>>(
                    q16, wk16, stride_cols, positions, token_to_req_slot, block_table, bt_stride,
                    kc8, scores_f32, score_stride, tok_off, score_ctas);
            }

            detail_dsa::dsa_indexer_radix_topk2048_kernel<<<dim3(static_cast<unsigned>(C)), dim3(512u), 0, stream>>>(
                scores_f32, score_stride, positions, token_to_req_slot, bt_stride, out_topk_indices, tok_off);
        }
        return;
    }

    if (idx_fp8) {
        detail_dsa::dsa_indexer_select_noscratch_kernel<true><<<dim3(static_cast<unsigned>(num_tokens)), dim3(512u), 0, stream>>>(
            q16, wk16, stride_cols, positions, token_to_req_slot, block_table, bt_stride, kc8, out_topk_indices);
    } else {
        detail_dsa::dsa_indexer_select_noscratch_kernel<false><<<dim3(static_cast<unsigned>(num_tokens)), dim3(512u), 0, stream>>>(
            q16, wk16, stride_cols, positions, token_to_req_slot, block_table, bt_stride, kc8, out_topk_indices);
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
    const bool is_sparse = (topk_indices != nullptr && num_indices > 0);

    const auto* q16   = reinterpret_cast<const uint16_t*>(q_bf16);
    const auto* kv_u8 = reinterpret_cast<const uint8_t*>(kv_cache);
    auto*       out16 = reinterpret_cast<uint16_t*>(out_bf16);
    const dim3  grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local), static_cast<unsigned>(splits));

    #define LAUNCH_DSA_MQA(SP, IS_S, FP8) \
        detail_dsa::dsa_paged_mqa_kernel<SP, IS_S, FP8><<<grid, dim3(256u), 0, stream>>>( \
            q16, kv_u8, block_table, bt_stride, token_to_req_slot, positions, \
            IS_S ? topk_indices : nullptr, IS_S ? num_indices : 0, \
            split_m, split_l, split_o, out16, q_heads_local, splits)

    if (splits == 1) {
        if (kv_fp8) { if (is_sparse) LAUNCH_DSA_MQA(true, true, true);  else LAUNCH_DSA_MQA(true, false, true); }
        else        { if (is_sparse) LAUNCH_DSA_MQA(true, true, false); else LAUNCH_DSA_MQA(true, false, false); }
    } else {
        if (kv_fp8) { if (is_sparse) LAUNCH_DSA_MQA(false, true, true);  else LAUNCH_DSA_MQA(false, false, true); }
        else        { if (is_sparse) LAUNCH_DSA_MQA(false, true, false); else LAUNCH_DSA_MQA(false, false, false); }
        detail_dsa::dsa_mqa_splitk_reduce_kernel
            <<<dim3(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local)), dim3(256u), 0, stream>>>(
                split_m, split_l, split_o, out16, q_heads_local, splits);
    }
    #undef LAUNCH_DSA_MQA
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
    sybila::kernels::generic::sybila_dsa_paged_mqa_decode(
        q_bf16, kv_cache, block_table, bt_stride, token_to_req_slot, positions,
        topk_indices, num_indices, nullptr, nullptr, nullptr, out_bf16,
        num_tokens, q_heads_local, 1, kv_fp8, stream);
}

} // namespace sybila::kernels::generic
