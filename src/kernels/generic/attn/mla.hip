// ============================================================================
// sybila_core: 100% Portable Pure-HIP Generic DeepSeek-V4.1 MLA + Indexer
// Supports CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), RDNA3/4 (gfx11/12).
// ZERO MFMA, ZERO inline ASM, ZERO hardcoded Wave64 assumptions, STRICT RNE.
// Preserves: r=2 race-free prefill, L20 r=1 comp, 584B fp8_ds_mla layout,
// CTA-max heterogeneous ctx_lens, SEC 9C NaN/req=-1/arbitrary num_splits/pos=-1,
// bit-exact SP4 2-kernel vs coop-tail with done_cnt self-reset!
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::generic {
namespace detail_mla {

namespace core = sybila::kernels::core;

constexpr int kTopK = 512;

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

__device__ __forceinline__ int32_t encode_ue8m0_ceil(float raw_sc, int min_enc) {
    const uint32_t ru = __builtin_bit_cast(uint32_t, raw_sc);
    const int exp_i   = int((ru >> 23) & 0xFFu) - 127 + ((ru & 0x7FFFFFu) != 0 ? 1 : 0);
    int enc_i         = exp_i + 127;
    if (enc_i < min_enc) enc_i = min_enc;
    if (enc_i > 253) enc_i = 253;
    return enc_i;
}

// Store 512-dim latent into 584B/tok fp8_ds_mla cache (7x64B FP8 + 64xBF16 RoPE + 8B scales).
// Must be called uniformly by all 512 threads of a 512-thread CTA!
__device__ __forceinline__ void store_kv_fp8_ds_mla_512(
    float xv, float* s_buf512, uint8_t* cache_2d, int64_t slot_idx, int64_t pos,
    const float* __restrict__ cos_sin,
    int32_t block_size, int64_t block_stride, int64_t cs_stride,
    int d
) {
    const int sub    = d / 64; // 0..7
    const int lane64 = d % 64; // 0..63

    const int64_t blk_idx    = slot_idx / block_size;
    const int     pos_in_blk = int(slot_idx - blk_idx * block_size);
    uint8_t* blk_ptr  = cache_2d + blk_idx * block_stride;
    uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
    uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;

    // For sub < 7 reduce |xv| across 64 lanes via s_buf512; for sub == 7 store xv for interleaved RoPE partner!
    s_buf512[d] = (sub < 7) ? fabsf(xv) : xv;
    __syncthreads();

    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        if (sub < 7 && lane64 < off) {
            s_buf512[sub * 64 + lane64] = fmaxf(s_buf512[sub * 64 + lane64], s_buf512[sub * 64 + lane64 + off]);
        }
        __syncthreads();
    }

    if (sub < 7) {
        const float am     = fmaxf(s_buf512[sub * 64], 1.0e-4f);
        const int   enc_i  = encode_ue8m0_ceil(am * (1.0f / 448.0f), 0);
        const float inv_sc = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
        const float scaled = fminf(fmaxf(xv * inv_sc, -448.0f), 448.0f);
        tok_data[sub * 64 + lane64] = core::f32_to_fp8_e4m3fn_rne(scaled);
        if (lane64 == 0) tok_sc[sub] = uint8_t(enc_i);
    } else {
        if (pos < 0) pos = 0;
        const int   pair    = lane64 >> 1;
        const float c       = cos_sin[pos * cs_stride + pair];
        const float s       = cos_sin[pos * cs_stride + 32 + pair];
        const float partner = s_buf512[448 + (lane64 ^ 1)];
        const float yv      = (lane64 & 1) ? (xv * c + partner * s) : (xv * c - partner * s);
        reinterpret_cast<uint16_t*>(tok_data + 448)[lane64] = core::f32_to_bf16_rne(yv);
        if (lane64 == 0) tok_sc[7] = 0;
    }
}

__device__ __forceinline__ int decode_row_end(
    const int32_t* seq_lens, int row_idx, int next_n, int stride0
) {
    const int n = (next_n > 1) ? next_n : 1;
    int r = (n == 1) ? seq_lens[row_idx] : (seq_lens[row_idx / n] - n + (row_idx % n) + 1);
    if (r < 0) r = 0;
    if (r > stride0) r = stride0;
    return r;
}

// ============================================================================
// 1. Compressor r=2 Pool + Save Even Tail + Compressed KV Cache Insert
// ============================================================================
template <bool DO_SAVE_EVEN>
__global__ void mla_compressor_r2_pool_kv_insert_kernel(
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
    const int t = int(blockIdx.x);
    const int d = int(threadIdx.x); // 0..511

    const int32_t r   = req_idx[t];
    const int64_t pos = positions[t];

    if (r < 0 || pos < 0) {
        if (d == 0) { out_comp_pos[t] = 0LL; out_comp_slots[t] = -1LL; }
        return;
    }

    if ((pos & 1LL) == 0LL) {
        if (d == 0) { out_comp_pos[t] = 0LL; out_comp_slots[t] = -1LL; }
        if constexpr (DO_SAVE_EVEN) {
            bool do_save = (save_all_even != 0);
            if (!do_save) {
                const bool has_next = (t + 1 < num_tokens) && (req_idx[t + 1] == r) && (positions[t + 1] == pos + 1LL);
                do_save = !has_next;
            }
            if (do_save) {
                const int64_t ring_slot = (pos >> 1) & 15LL;
                const int64_t tail_off  = (int64_t(r) * 16 + ring_slot) * 512 + d;
                const float*  cur_row   = kv_score_f32 + int64_t(t) * 1024;
                tail_kv_state[tail_off]    = cur_row[d];
                tail_score_state[tail_off] = cur_row[512 + d];
            }
        }
        return;
    }

    const bool has_prev = (t > 0) && (req_idx[t - 1] == r) && (positions[t - 1] == pos - 1LL);
    float kv0, sc0;
    if (has_prev) {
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

    const float sm     = fmaxf(sc0, sc1);
    const float e0     = isfinite(sm) ? expf(sc0 - sm) : 0.5f;
    const float e1     = isfinite(sm) ? expf(sc1 - sm) : 0.5f;
    const float denom  = e0 + e1;
    const float pooled = (denom > 0.0f && isfinite(denom))
        ? ((kv0 * e0 + kv1 * e1) / denom)
        : (0.5f * (kv0 + kv1));
    const float p_bf   = core::bf16_to_f32(core::f32_to_bf16_rne(pooled));

    __shared__ float   s_wave[core::kWavesPerBlock<512>];
    __shared__ float   s_buf512[512];
    __shared__ int64_t s_slot;

    if (d == 0) {
        out_comp_pos[t] = pos - 1LL;
        const int64_t comp_idx = pos >> 1;
        const int64_t blk_num  = comp_idx / block_size;
        const int32_t blk_rem  = int32_t(comp_idx - blk_num * block_size);
        int64_t slot = -1LL;
        if (blk_num >= 0 && blk_num < bt_stride && block_table != nullptr) {
            const int32_t phys_blk = block_table[int64_t(r) * bt_stride + blk_num];
            if (phys_blk >= 0) slot = int64_t(phys_blk) * block_size + blk_rem;
        }
        out_comp_slots[t] = slot;
        s_slot            = slot;
    }

    const float tot_sq     = core::block_sum_f32<512>(p_bf * p_bf, s_wave);
    const float rstd       = rsqrtf(tot_sq * (1.0f / 512.0f) + eps);
    const uint16_t lat_u16 = core::f32_to_bf16_rne((p_bf * rstd) * core::bf16_to_f32(norm_w_bf16[d]));
    out_latent_bf16[int64_t(t) * 512 + d] = lat_u16;

    const int64_t slot = s_slot;
    if (slot >= 0 && comp_kv_cache != nullptr) {
        store_kv_fp8_ds_mla_512(
            core::bf16_to_f32(lat_u16), s_buf512, comp_kv_cache, slot, pos - 1LL,
            cos_sin_comp, block_size, comp_kv_stride0, cs_stride, d);
    }
}

__global__ void mla_compressor_r2_save_tail_kernel(
    const float*   __restrict__ kv_score_f32,
    const int32_t* __restrict__ req_idx,
    const int64_t* __restrict__ positions,
    float*         __restrict__ tail_kv_state,
    float*         __restrict__ tail_score_state,
    int32_t num_tokens,
    int32_t save_all_even
) {
    const int t = int(blockIdx.x);
    const int d = int(threadIdx.x); // 0..511
    const int32_t r   = req_idx[t];
    const int64_t pos = positions[t];
    if (r < 0 || pos < 0 || ((pos & 1LL) != 0LL)) return;

    if (!save_all_even) {
        const bool has_next = (t + 1 < num_tokens) && (req_idx[t + 1] == r) && (positions[t + 1] == pos + 1LL);
        if (has_next) return;
    }

    const int64_t ring_slot = (pos >> 1) & 15LL;
    const int64_t tail_off  = (int64_t(r) * 16 + ring_slot) * 512 + d;
    const float*  cur_row   = kv_score_f32 + int64_t(t) * 1024;
    tail_kv_state[tail_off]    = cur_row[d];
    tail_score_state[tail_off] = cur_row[512 + d];
}

// ============================================================================
// 2. L20 r=1 Compressor RMSNorm + Comp Slots + Compressed KV Cache Insert
// ============================================================================
__global__ void mla_l20_comp_norm_slot_kv_insert_kernel(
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
    const int t = int(blockIdx.x);
    const int d = int(threadIdx.x); // 0..511

    __shared__ float   s_wave[core::kWavesPerBlock<512>];
    __shared__ float   s_buf512[512];
    __shared__ int64_t s_slot;

    const float xd = core::bf16_to_f32(in_bf16[int64_t(t) * 512 + d]);
    if (d == 0) {
        const int64_t pos = positions[t];
        const int32_t r   = token_to_req[t];
        int64_t slot = -1LL;
        if (pos >= 0 && r >= 0 && t1_block_table != nullptr) {
            const int64_t blk_idx = pos / block_size;
            const int32_t rem     = int32_t(pos - blk_idx * block_size);
            if (blk_idx >= 0 && blk_idx < bt_stride) {
                const int32_t phys = t1_block_table[int64_t(r) * bt_stride + blk_idx];
                if (phys >= 0) slot = int64_t(phys) * block_size + rem;
            }
        }
        out_comp_slots[t] = slot;
        s_slot            = slot;
    }

    const float tot_sq     = core::block_sum_f32<512>(xd * xd, s_wave);
    const float rstd       = rsqrtf(tot_sq * (1.0f / 512.0f) + eps);
    const uint16_t lat_u16 = core::f32_to_bf16_rne((xd * rstd) * core::bf16_to_f32(norm_w_bf16[d]));
    out_latent_bf16[int64_t(t) * 512 + d] = lat_u16;

    const int64_t slot = s_slot;
    if (slot >= 0 && comp_kv_cache != nullptr) {
        store_kv_fp8_ds_mla_512(
            core::bf16_to_f32(lat_u16), s_buf512, comp_kv_cache, slot, positions[t],
            cos_sin_comp, block_size, comp_kv_stride0, cs_stride, d);
    }
}

// ============================================================================
// 3. Indexer Q RoPE + FP8 Quant + Weight Fold + Fused comp_row_lens
//    Grid: dim3(num_tokens, 32), Block: dim3(64)
// ============================================================================
__global__ void mla_indexer_q_rope_quant_kernel(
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
    const int t   = int(blockIdx.x);
    const int h   = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..63

    __shared__ float s_r[64];
    __shared__ float s_wave[core::kWavesPerBlock<64>];

    const int64_t base    = (int64_t(t) * 32 + h) * 128;
    const uint16_t* q_row = q_bf16 + base;
    uint8_t* out_row      = q_fp8_out + base;

    const float   x_nope  = core::bf16_to_f32(q_row[tid]);
    const int64_t pos_raw = positions[t];
    if (h == 0 && tid == 0 && comp_row_lens != nullptr && ratio > 0) {
        int32_t cl = 0;
        if (pos_raw >= 0) cl = int32_t((pos_raw + 1LL) / int64_t(ratio));
        comp_row_lens[t] = cl;
    }

    const int64_t pos = (pos_raw < 0) ? 0LL : pos_raw;
    const float   x_r = core::bf16_to_f32(q_row[64 + tid]);
    s_r[tid] = x_r;
    __syncthreads();

    const int   pair  = tid >> 1;
    const float c     = cos_sin[pos * cs_stride + pair];
    const float s     = cos_sin[pos * cs_stride + 32 + pair];
    const float part  = s_r[tid ^ 1];
    const float r_f32 = (tid & 1) ? (x_r * c + part * s) : (x_r * c - part * s);
    const float r_bf  = core::bf16_to_f32(core::f32_to_bf16_rne(r_f32));

    const float am          = fmaxf(core::block_max_f32<64>(fmaxf(fabsf(x_nope), fabsf(r_bf)), s_wave), 1.0e-10f);
    const int   enc_i       = encode_ue8m0_ceil(am * (1.0f / 448.0f), 1);
    const float q_scale     = __builtin_bit_cast(float, uint32_t(enc_i) << 23);
    const float inv_q_scale = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);

    out_row[tid]      = core::f32_to_fp8_e4m3fn_rne(fminf(fmaxf(x_nope * inv_q_scale, -448.0f), 448.0f));
    out_row[64 + tid] = core::f32_to_fp8_e4m3fn_rne(fminf(fmaxf(r_bf   * inv_q_scale, -448.0f), 448.0f));

    if (tid == 0) {
        weights_out[int64_t(t) * 32 + h] = weights_in[int64_t(t) * 32 + h] * q_scale * (1.0f / 64.0f);
    }
}

// ============================================================================
// 4. Fused idx_wk [128, 512] + K Norm + RoPE + Shuffled FP8 Store
//    Grid: dim3(num_tokens), Block: dim3(128)
// ============================================================================
__global__ void mla_idx_wk_norm_rope_store_kernel(
    const uint16_t* __restrict__ comp_latent,
    const uint16_t* __restrict__ idx_wk_w,
    const uint16_t* __restrict__ k_norm_w,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ slot_map,
    const float*    __restrict__ cos_sin,
    uint8_t*        __restrict__ kv_val_cache,
    float*          __restrict__ kv_scale_cache,
    int32_t block_size,
    int64_t val_blk_stride,
    int64_t sc_blk_stride,
    int64_t cs_stride,
    float   eps
) {
    const int t = int(blockIdx.x);
    const int d = int(threadIdx.x); // 0..127

    const int64_t slot_idx = slot_map[t];
    if (slot_idx < 0) return;

    __shared__ float s_x[512];
    __shared__ float s_k[128];
    __shared__ float s_wave[core::kWavesPerBlock<128>];

    const uint16_t* lat_row = comp_latent + int64_t(t) * 512;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        s_x[p * 128 + d] = core::bf16_to_f32(lat_row[p * 128 + d]);
    }
    __syncthreads();

    const uint16_t* w_row = idx_wk_w + int64_t(d) * 512;
    float acc = 0.0f;
    for (int k = 0; k < 512; ++k) {
        acc = fmaf(s_x[k], core::bf16_to_f32(w_row[k]), acc);
    }

    const float x       = core::bf16_to_f32(core::f32_to_bf16_rne(acc));
    const float sq      = core::block_sum_f32<128>(x * x, s_wave);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    const float k_norm  = core::bf16_to_f32(core::f32_to_bf16_rne(
        x * inv_rms * core::bf16_to_f32(k_norm_w[d])));

    s_k[d] = k_norm;
    __syncthreads();

    float k_final = k_norm;
    if (d >= 64) {
        int64_t pos = positions[t];
        if (pos < 0) pos = 0;
        const int   d64  = d - 64;
        const int   pair = d64 >> 1;
        const float c    = cos_sin[pos * cs_stride + pair];
        const float s    = cos_sin[pos * cs_stride + 32 + pair];
        const float part = s_k[64 + (d64 ^ 1)];
        const float rot  = (d64 & 1) ? (k_norm * c + part * s) : (k_norm * c - part * s);
        k_final = core::bf16_to_f32(core::f32_to_bf16_rne(rot));
    }

    const float am          = fmaxf(core::block_max_f32<128>(fabsf(k_final), s_wave), 1.0e-4f);
    const int   enc_i       = encode_ue8m0_ceil(am * (1.0f / 448.0f), 1);
    const float k_scale     = __builtin_bit_cast(float, uint32_t(enc_i) << 23);
    const float inv_k_scale = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
    const uint8_t q_byte    = core::f32_to_fp8_e4m3fn_rne(fminf(fmaxf(k_final * inv_k_scale, -448.0f), 448.0f));

    const int64_t blk_idx    = slot_idx / block_size;
    const int     pos_in_blk = int(slot_idx - blk_idx * block_size);
    const int     tile_blk   = pos_in_blk >> 4;
    const int     tile_off   = pos_in_blk & 15;
    uint8_t*      sub_base   = kv_val_cache + blk_idx * val_blk_stride
                             + int64_t(tile_blk) * 2048 + int64_t(tile_off) * 16;

    sub_base[(d >> 4) * 256 + (d & 15)] = q_byte;
    if (d == 0) kv_scale_cache[blk_idx * sc_blk_stride + pos_in_blk] = k_scale;
}

// ============================================================================
// 5. Decode Indexer Logits (Per-Row Exact ctx_lens -> Immune to Heterogeneous Lens!)
//    Grid: dim3(rows, grid_k), Block: dim3(128)
//    - 8 keys per step x 16 threads/key (16-lane intra-warp butterfly on Wave32 & Wave64!)
// ============================================================================
__global__ void mla_decode_indexer_logits_kernel(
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
    int32_t next_n, int32_t block_size, int32_t max_blocks,
    int32_t max_model_len, int32_t num_blocks, int32_t ctx_per_row
) {
    const int r       = int(blockIdx.x);
    const int tile_k  = int(blockIdx.y);
    const int grid_k  = int(gridDim.y);
    const int tid     = int(threadIdx.x); // 0..127
    const int k_sub   = tid >> 4;         // 0..7 (8 keys in parallel)
    const int d_sub   = tid & 15;         // 0..15 (16 lanes x 8 dims = 128)

    const int eff_nn  = (next_n > 0) ? next_n : 1;
    const int b0      = r / eff_nn;
    const int my_n    = r - b0 * eff_nn;
    const int max_cap = max_blocks * block_size;

    int my_sl = ctx_per_row ? ctx_lens[r] : (ctx_lens[b0] - eff_nn + my_n + 1);
    if (my_sl < 0) my_sl = 0;
    if (my_sl > max_model_len) my_sl = max_model_len;
    if (my_sl > max_cap) my_sl = max_cap;
    if (tile_k * 8 >= my_sl) return;

    __shared__ float s_q[32][128];
    __shared__ float s_w[32];

    const uint8_t* qp = q_fp8 + int64_t(b0) * stride_q_b + int64_t(my_n) * stride_q_n;
    for (int h = 0; h < 32; ++h) {
        s_q[h][tid] = core::fp8_e4m3fn_to_f32(qp[int64_t(h) * stride_q_h + tid]);
    }
    if (tid < 32) s_w[tid] = weights[int64_t(r) * 32 + tid];
    __syncthreads();

    const int32_t* bt_row = block_tables + int64_t(b0) * stride_bt_b;
    float*         my_out = out_logits + int64_t(r) * stride_out_row;
    const int      d0     = d_sub * 8;

    for (int k_base = tile_k * 8; k_base < my_sl; k_base += grid_k * 8) {
        const int k = k_base + k_sub;
        if (k >= my_sl) continue;

        const int blk_idx = k / block_size;
        const int off     = k - blk_idx * block_size;
        int pg = (blk_idx >= 0 && blk_idx < max_blocks) ? bt_row[blk_idx] : -1;
        if (pg < 0 || pg >= num_blocks) {
            if (oob_flag != nullptr && d_sub == 0) atomicMax(&oob_flag[0], 1);
            pg = (pg < 0) ? 0 : (num_blocks - 1);
        }

        const int      tb = off >> 4;
        const int      to = off & 15;
        const uint8_t* sb = kv_val + int64_t(pg) * stride_kv_blk + int64_t(tb) * 2048 + int64_t(to) * 16;
        const float    ksc = kv_sc[int64_t(pg) * stride_sc_blk + off];

        float kv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int dd = d0 + i;
            kv[i] = core::fp8_e4m3fn_to_f32(sb[(dd >> 4) * 256 + (dd & 15)]);
        }

        float tot = 0.0f;
        for (int h = 0; h < 32; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(s_q[h][d0 + i], kv[i], dot);
            // 16-lane intra-warp butterfly reduction (strictly <= 32 -> Wave32 & Wave64 safe!)
            #pragma unroll
            for (int sh = 8; sh >= 1; sh >>= 1) {
                dot += __shfl_xor(dot, sh, core::kWarpSize);
            }
            tot = fmaf(s_w[h], fmaxf(0.0f, dot), tot);
        }
        if (d_sub == 0) my_out[k] = tot * ksc;
    }
}

// ============================================================================
// 6. Portable 3-Pass Radix TopK (NaN-Safe, Arbitrary Row Length & TopK!)
//    Block: dim3(512), Shared: 8 KiB (s_hist[2048])
// ============================================================================
template <typename ScoreFn>
__device__ __forceinline__ void radix_topk_row_512(
    int32_t row_len, int32_t topk, int32_t* out_row, ScoreFn get_score_and_id
) {
    const int tid = int(threadIdx.x); // 0..511

    if (row_len <= topk) {
        for (int32_t i = tid; i < topk; i += 512) {
            if (i < row_len) {
                int32_t id = i;
                (void)get_score_and_id(i, id);
                out_row[i] = id;
            } else {
                out_row[i] = -1;
            }
        }
        return;
    }

    __shared__ int32_t s_hist[2048];
    __shared__ int32_t s_wave[core::kWavesPerBlock<512>];
    __shared__ int32_t s_cut_bin;
    __shared__ int32_t s_above;
    __shared__ int32_t s_in_bin;
    __shared__ int32_t s_emitted;

    for (int32_t i = tid; i < topk; i += 512) out_row[i] = -1;
    if (tid == 0) s_emitted = 0;
    __syncthreads();

    uint32_t prefix = 0u;
    int32_t  needed = topk;

    for (int pass = 0; pass < 3 && needed > 0; ++pass) {
        const int      shift = (pass == 0) ? 21 : ((pass == 1) ? 10 : 0);
        const int      nbins = (pass < 2) ? 2048 : 1024;
        const uint32_t bmask = uint32_t(nbins - 1);
        const uint32_t pmask = (pass == 0) ? 0u : ((pass == 1) ? 0xFFE00000u : 0xFFFFFC00u);

        for (int i = tid; i < nbins; i += 512) s_hist[i] = 0;
        if (tid == 0) { s_cut_bin = nbins - 1; s_above = 0; s_in_bin = 0; }
        __syncthreads();

        for (int32_t i = tid; i < row_len; i += 512) {
            int32_t id = i;
            const uint32_t k = f32_to_desc_key(get_score_and_id(i, id));
            if ((k & pmask) == prefix) atomicAdd(&s_hist[(k >> shift) & bmask], 1);
        }
        __syncthreads();

        const int per_t = nbins >> 9; // 4 or 2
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
            for (int32_t i = tid; i < row_len; i += 512) {
                int32_t id = i;
                const uint32_t k = f32_to_desc_key(get_score_and_id(i, id));
                if ((k & pmask) == prefix) {
                    const uint32_t b = (k >> shift) & bmask;
                    if (take_le ? (b <= cbin) : (b < cbin)) {
                        const int32_t dst = atomicAdd(&s_emitted, 1);
                        if (dst < topk) out_row[dst] = id;
                    }
                }
            }
            __syncthreads();
        }
        if (take_le) return;
        prefix |= (cbin << shift);
        needed -= above;
    }

    int32_t cur_emitted = s_emitted;
    for (int32_t base = 0; base < row_len && needed > 0; base += 512) {
        const int32_t i = base + tid;
        int32_t id = i;
        const int32_t hit = (i < row_len && f32_to_desc_key(get_score_and_id(i, id)) == prefix) ? 1 : 0;
        int32_t blk_tot = 0;
        const int32_t rank = block_exclusive_sum_i32<512>(hit, s_wave, blk_tot);
        if (hit && rank < needed && (cur_emitted + rank) < topk) out_row[cur_emitted + rank] = id;
        const int32_t take = (blk_tot < needed) ? blk_tot : needed;
        cur_emitted += take;
        needed      -= take;
    }
}

__global__ void mla_topk512_compute_indptr_kernel(
    const int32_t* __restrict__ seq_lens,
    const uint8_t* __restrict__ is_valid_ptr,
    int32_t*       __restrict__ indptr,
    int32_t*       __restrict__ lens,
    int64_t stride0, int32_t num_rows, int32_t next_n
) {
    if (threadIdx.x != 0) return;
    int32_t acc = 0;
    indptr[0] = 0;
    for (int32_t r = 0; r < num_rows; ++r) {
        const bool ok = (is_valid_ptr == nullptr) || (is_valid_ptr[r] != 0);
        const int  re = ok ? decode_row_end(seq_lens, r, next_n, static_cast<int>(stride0)) : 0;
        const int  rl = (re < kTopK) ? re : kTopK;
        lens[r]       = rl;
        acc          += rl;
        indptr[r + 1] = acc;
    }
}

__global__ void mla_topk512_decode_and_pack_kernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ lens,
    int32_t*       __restrict__ ragged,
    int64_t stride0, int64_t bt_stride,
    int32_t block_size, int32_t next_n
) {
    const int row_idx = int(blockIdx.x);
    const int tid     = int(threadIdx.x); // 0..511
    const int rlen    = lens[row_idx];
    if (rlen <= 0) return;

    int32_t* out_row = ragged + indptr[row_idx];
    const int32_t req = token_to_req_ptr[row_idx];
    if (req < 0 || bt_stride <= 0 || block_size <= 0 || block_table_ptr == nullptr) {
        for (int i = tid; i < rlen; i += 512) out_row[i] = -1;
        return;
    }

    const int    row_end = decode_row_end(seq_lens, row_idx, next_n, static_cast<int>(stride0));
    const float* row     = logits + int64_t(row_idx) * stride0;
    radix_topk_row_512(row_end, rlen, out_row, [&](int32_t i, int32_t& id) -> float {
        id = i;
        return row[i];
    });
    __syncthreads();

    const int32_t* bt_row = block_table_ptr + int64_t(req) * bt_stride;
    for (int i = tid; i < rlen; i += 512) {
        const int32_t loc = out_row[i];
        if (loc >= 0) {
            const int32_t blk_idx = loc / block_size;
            const int32_t rem     = loc - blk_idx * block_size;
            const int32_t pblk    = (blk_idx >= 0 && blk_idx < bt_stride) ? bt_row[blk_idx] : -1;
            out_row[i]            = (pblk >= 0) ? (pblk * block_size + rem) : -1;
        }
    }
}

__global__ void mla_topk512_prefill_kernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_ends,
    int32_t*       __restrict__ out_indices,
    int64_t stride0, int32_t topk
) {
    const int row_idx = int(blockIdx.x);
    int r_start = (row_starts != nullptr) ? row_starts[row_idx] : 0;
    int r_end   = (row_ends   != nullptr) ? row_ends[row_idx]   : static_cast<int>(stride0);
    if (r_start < 0) r_start = 0;
    if (r_start > stride0) r_start = static_cast<int>(stride0);
    if (r_end < r_start) r_end = r_start;
    if (r_end > stride0) r_end = static_cast<int>(stride0);

    const float* base = logits + int64_t(row_idx) * stride0 + r_start;
    int32_t* out_row  = out_indices + int64_t(row_idx) * topk;
    radix_topk_row_512(r_end - r_start, topk, out_row, [&](int32_t i, int32_t& id) -> float {
        id = i;
        return base[i];
    });
}

__device__ __forceinline__ float max_prop_nan(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

__global__ void mla_candidate_blocks_2048_kernel(
    const float*   __restrict__ logits,
    const int32_t* __restrict__ seq_lens,
    int32_t*       __restrict__ out_blocks,
    int64_t stride0, int32_t next_n, int32_t block_size, int32_t topk_blocks
) {
    const int row_idx     = int(blockIdx.x);
    const int live_end    = decode_row_end(seq_lens, row_idx, next_n, static_cast<int>(stride0));
    const int live_blocks = (live_end + block_size - 1) / block_size;
    const int newest      = (live_end > 0) ? ((live_end - 1) / block_size) : -1;
    const float* row      = logits + int64_t(row_idx) * stride0;
    int32_t*     out_row  = out_blocks + int64_t(row_idx) * topk_blocks;

    radix_topk_row_512(live_blocks, topk_blocks, out_row, [&](int32_t b, int32_t& id) -> float {
        float v = -INFINITY;
        if (b == newest) {
            v = INFINITY;
        } else {
            const int c0 = b * block_size;
            const int c1 = (c0 + block_size < live_end) ? (c0 + block_size) : live_end;
            for (int c = c0; c < c1; ++c) v = max_prop_nan(v, row[c]);
        }
        id = (v == -INFINITY) ? -1 : b;
        return v;
    });
}

__global__ __launch_bounds__(256)
void mla_mask_logits_candidates_kernel(
    float*         __restrict__ logits,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cand_blocks,
    int64_t stride0, int32_t block_size, int32_t topk_blocks
) {
    // 16 KiB LDS bitset covers up to 131,072 blocks (1,048,576 tokens @ block_size=8) with 0 global scratch!
    constexpr int kMaxBitWords = 4096;
    constexpr int kMaxBitBlocks = kMaxBitWords * 32;
    __shared__ uint32_t s_bits[kMaxBitWords];

    const int row_idx  = int(blockIdx.x);
    const int tid      = int(threadIdx.x);
    const int live_end = decode_row_end(seq_lens, row_idx, 1, static_cast<int>(stride0));
    if (live_end <= 0) return;
    const int live_blocks = (live_end + block_size - 1) / block_size;
    const int num_words   = (live_blocks <= kMaxBitBlocks) ? ((live_blocks + 31) >> 5) : kMaxBitWords;

    for (int w = tid; w < num_words; w += 256) {
        s_bits[w] = 0u;
    }
    __syncthreads();

    const int32_t* cand_row = cand_blocks + int64_t(row_idx) * topk_blocks;
    for (int i = tid; i < topk_blocks; i += 256) {
        const int32_t b = cand_row[i];
        if (b >= 0 && b < live_blocks && b < kMaxBitBlocks) {
            atomicOr(&s_bits[b >> 5], 1u << (b & 31));
        }
    }
    __syncthreads();

    float* row = logits + int64_t(row_idx) * stride0;
    const bool bs8 = (block_size == 8);
    for (int pos = tid; pos < live_end; pos += 256) {
        const int b = bs8 ? (pos >> 3) : (pos / block_size);
        if (b < kMaxBitBlocks) {
            if (((s_bits[b >> 5] >> (b & 31)) & 1u) == 0u) {
                row[pos] = -INFINITY;
            }
        }
    }
}

// ============================================================================
// 7. Dense TopK Pack (2-Launch Portable)
// ============================================================================
__global__ void mla_dense_topk_pack_indptr_kernel(
    int32_t*       __restrict__ indptr,
    int32_t*       __restrict__ lens,
    const int64_t* __restrict__ positions,
    const uint8_t* __restrict__ is_valid_ptr,
    int32_t ratio, int32_t num_tokens, int32_t topk
) {
    if (threadIdx.x != 0) return;
    int32_t acc = 0;
    indptr[0] = 0;
    for (int32_t r = 0; r < num_tokens; ++r) {
        const bool    ok  = (is_valid_ptr == nullptr) || (is_valid_ptr[r] != 0);
        const int64_t pos = positions[r];
        int32_t rl = 0;
        if (ok && pos >= 0) {
            rl = (ratio == 2) ? int32_t((pos + 1LL) >> 1) : int32_t(pos + 1LL);
            if (rl > topk) rl = topk;
        }
        lens[r]       = rl;
        acc          += rl;
        indptr[r + 1] = acc;
    }
}

__global__ void mla_dense_topk_pack_fill_kernel(
    int32_t*       __restrict__ ragged,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ lens,
    const int32_t* __restrict__ token_to_req_ptr,
    const int32_t* __restrict__ block_table_ptr,
    int64_t bt_stride, int32_t block_size
) {
    const int row  = int(blockIdx.x);
    const int tid  = int(threadIdx.x); // 0..255
    const int rlen = lens[row];
    if (rlen <= 0) return;

    const int out_base = indptr[row];
    const int32_t req  = token_to_req_ptr[row];
    if (req < 0 || bt_stride <= 0 || block_size <= 0 || block_table_ptr == nullptr) {
        for (int col = tid; col < rlen; col += 256) ragged[out_base + col] = -1;
        return;
    }
    const int32_t* bt_row = block_table_ptr + int64_t(req) * bt_stride;
    for (int col = tid; col < rlen; col += 256) {
        const int32_t blk_idx = col / block_size;
        const int32_t rem     = col - blk_idx * block_size;
        const int32_t pblk    = (blk_idx >= 0 && blk_idx < bt_stride) ? bt_row[blk_idx] : -1;
        ragged[out_base + col] = (pblk >= 0) ? (pblk * block_size + rem) : -1;
    }
}

// ============================================================================
// 8. MLA Sparse Attention Decode (Arbitrary num_splits, Bit-Exact 2K & Coop!)
//    Grid: dim3(num_q, eff_splits), Block: dim3(512) (tid = d in 0..511)
// ============================================================================
__device__ __forceinline__ float decode_fp8_ds_mla_elem(
    const uint8_t* __restrict__ cache,
    int64_t cache_stride0, int32_t block_size,
    int32_t slot, int d
) {
    const int64_t blk        = slot / block_size;
    const int     pos_in_blk = int(slot - blk * block_size);
    const uint8_t* blk_ptr   = cache + blk * cache_stride0;
    const uint8_t* tok_data  = blk_ptr + int64_t(pos_in_blk) * 576;
    if (d < 448) {
        const int     sub = d / 64;
        const uint8_t eb  = blk_ptr[int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8 + sub];
        if (eb == 0u || eb >= 254u) return 0.0f;
        const uint8_t b = tok_data[d];
        if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
        return core::fp8_e4m3fn_to_f32(b) * core::ue8m0_to_f32(eb);
    }
    const uint16_t u16 = reinterpret_cast<const uint16_t*>(tok_data + 448)[d - 448];
    if ((u16 & 0x7FFFu) > 0x7F80u) return 0.0f;
    return core::bf16_to_f32(u16);
}

// Shared device epilogue for BOTH coop-tail and 2-kernel reduce -> guaranteed bit-exact!
__device__ __forceinline__ void mla_reduce_splits_device(
    int q_idx, int d, int eff_splits,
    const float*   __restrict__ part_m,
    const float*   __restrict__ part_l,
    const float*   __restrict__ part_acc,
    const float*   __restrict__ attn_sink,
    const int64_t* __restrict__ pos_ptr,
    const float*   __restrict__ cos_sin_ptr,
    int64_t cs_stride,
    uint16_t*      __restrict__ out_u16,
    int64_t out_stride0, int64_t out_stride1,
    int eff_sink, int fuse_inv_rope,
    float* s_irope64
) {
    constexpr float kNegInf = -3.4028234663852886e38f;
    const bool do_irope = (fuse_inv_rope != 0 && pos_ptr != nullptr && cos_sin_ptr != nullptr);
    int64_t pos = do_irope ? pos_ptr[q_idx] : 0LL;
    if (pos < 0LL) pos = 0LL;
    const float* cs_row = do_irope ? (cos_sin_ptr + pos * cs_stride) : nullptr;

    for (int h = 0; h < 8; ++h) {
        const int base_sp = (q_idx * 8 + h) * eff_splits;
        float m_max = eff_sink ? attn_sink[h] : kNegInf;
        for (int s = 0; s < eff_splits; ++s) {
            const float pms = part_m[base_sp + s];
            const float pls = part_l[base_sp + s];
            if (pls > 0.0f && isfinite(pms)) m_max = fmaxf(m_max, pms);
        }

        float l_sum = eff_sink ? expf(attn_sink[h] - m_max) : 0.0f;
        float acc_d = 0.0f;
        for (int s = 0; s < eff_splits; ++s) {
            const float pls = part_l[base_sp + s];
            const float pms = part_m[base_sp + s];
            if (pls > 0.0f && isfinite(pms)) {
                const float ws = expf(pms - m_max);
                l_sum = fmaf(pls, ws, l_sum);
                if (ws != 0.0f) acc_d = fmaf(part_acc[int64_t(base_sp + s) * 512 + d], ws, acc_d);
            }
        }
        const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / fmaxf(l_sum, 1.0e-30f)) : 0.0f;
        float val = acc_d * inv_l;

        if (do_irope) {
            if (d >= 448) s_irope64[d - 448] = val;
            __syncthreads();
            if (d >= 448) {
                const int   d64  = d - 448;
                const int   pair = d64 >> 1;
                const float c    = cs_row[pair];
                const float s    = cs_row[32 + pair];
                const float part = s_irope64[d64 ^ 1];
                // Inverse interleaved RoPE: even = e*c + o*s, odd = o*c - e*s
                val = (d64 & 1) ? (val * c - part * s) : (val * c + part * s);
            }
            __syncthreads();
        }

        out_u16[int64_t(q_idx) * out_stride0 + int64_t(h) * out_stride1 + d] = core::f32_to_bf16_rne(val);
    }
}

__global__ void mla_sparse_attn_decode_kernel(
    const uint16_t* __restrict__ q_ptr,
    const uint8_t*  __restrict__ main_cache,
    const int32_t*  __restrict__ main_indices,
    const int32_t*  __restrict__ main_indptr,
    const uint8_t*  __restrict__ extra_cache,
    const int32_t*  __restrict__ extra_indices,
    const int32_t*  __restrict__ extra_indptr,
    const float*    __restrict__ attn_sink,
    const int64_t*  __restrict__ pos_ptr,
    const float*    __restrict__ cos_sin_ptr,
    float*          __restrict__ part_m,
    float*          __restrict__ part_l,
    float*          __restrict__ part_acc,
    uint32_t*       __restrict__ done_cnt,
    uint16_t*       __restrict__ out_u16,
    int64_t q_stride0, int64_t q_stride1,
    int64_t main_cache_stride0, int64_t extra_cache_stride0,
    int64_t out_stride0, int64_t out_stride1, int64_t cs_stride,
    int32_t main_num_rows, int32_t extra_num_rows,
    int32_t main_block_size, int32_t extra_block_size,
    float scale, int32_t eff_splits, int32_t has_extra,
    int32_t eff_sink, int32_t fuse_inv_rope, int32_t use_coop
) {
    constexpr float kNegInf = -3.4028234663852886e38f;
    constexpr int   kWaves  = core::kWavesPerBlock<512>;

    const int q_idx = int(blockIdx.x);
    const int sp    = int(blockIdx.y);
    const int d     = int(threadIdx.x); // 0..511
    const int wave  = d >> core::kWarpShift;
    const int lane  = d & core::kWarpMask;

    __shared__ float s_dot[kWaves][8];
    __shared__ float s_irope64[64];
    __shared__ int   s_is_last;

    const int m_start = main_indptr[q_idx];
    const int m_len   = main_indptr[q_idx + 1] - m_start;
    const int e_start = has_extra ? extra_indptr[q_idx] : 0;
    const int e_len   = has_extra ? (extra_indptr[q_idx + 1] - e_start) : 0;
    const int tot_len = ((m_len > 0) ? m_len : 0) + ((e_len > 0) ? e_len : 0);

    const int k_lo = (eff_splits == 1) ? 0       : ((sp * tot_len) / eff_splits);
    const int k_hi = (eff_splits == 1) ? tot_len : (((sp + 1) * tot_len) / eff_splits);

    float q_h[8], acc_h[8], m_h[8], l_h[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        q_h[h]   = (k_lo < k_hi) ? core::bf16_to_f32(q_ptr[int64_t(q_idx) * q_stride0 + int64_t(h) * q_stride1 + d]) : 0.0f;
        acc_h[h] = 0.0f;
        m_h[h]   = kNegInf;
        l_h[h]   = 0.0f;
    }

    const int eff_m_len = (m_len > 0) ? m_len : 0;
    for (int k = k_lo; k < k_hi; ++k) {
        const bool is_extra = (has_extra != 0 && k >= eff_m_len);
        const int32_t slot  = is_extra ? extra_indices[e_start + (k - eff_m_len)] : main_indices[m_start + k];
        const int32_t nrows = is_extra ? extra_num_rows : main_num_rows;
        if (slot < 0 || slot >= nrows) continue;

        const float kv_d = is_extra
            ? decode_fp8_ds_mla_elem(extra_cache, extra_cache_stride0, extra_block_size, slot, d)
            : decode_fp8_ds_mla_elem(main_cache,  main_cache_stride0,  main_block_size,  slot, d);

        // Reduce all 8 head dot products with a single __syncthreads()!
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const float ws = core::warp_sum_f32(q_h[h] * kv_d);
            if (lane == 0) s_dot[wave][h] = ws;
        }
        __syncthreads();

        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWaves; ++w) dot += s_dot[w][h];
            const float sc = dot * scale;
            if (isfinite(sc)) {
                const float nm = fmaxf(m_h[h], sc);
                const float al = (m_h[h] == kNegInf || !isfinite(nm)) ? 0.0f : expf(m_h[h] - nm);
                const float p  = isfinite(nm) ? expf(sc - nm) : 0.0f;
                l_h[h]   = fmaf(l_h[h], al, p);
                acc_h[h] = fmaf(acc_h[h], al, p * kv_d);
                m_h[h]   = nm;
            }
        }
        __syncthreads();
    }

    if (eff_splits == 1) {
        const bool do_irope = (fuse_inv_rope != 0 && pos_ptr != nullptr && cos_sin_ptr != nullptr);
        int64_t pos = do_irope ? pos_ptr[q_idx] : 0LL;
        if (pos < 0LL) pos = 0LL;
        const float* cs_row = do_irope ? (cos_sin_ptr + pos * cs_stride) : nullptr;

        for (int h = 0; h < 8; ++h) {
            const float lh    = l_h[h];
            const float m_nat = (lh > 0.0f) ? m_h[h] : kNegInf;
            float m_max       = eff_sink ? attn_sink[h] : kNegInf;
            if (lh > 0.0f && isfinite(m_nat)) m_max = fmaxf(m_max, m_nat);
            float l_sum       = eff_sink ? expf(attn_sink[h] - m_max) : 0.0f;
            const float ws    = (lh > 0.0f && isfinite(m_nat)) ? expf(m_nat - m_max) : 0.0f;
            l_sum            += lh * ws;
            const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / fmaxf(l_sum, 1.0e-30f)) : 0.0f;
            float val         = (acc_h[h] * ws) * inv_l;

            if (do_irope) {
                if (d >= 448) s_irope64[d - 448] = val;
                __syncthreads();
                if (d >= 448) {
                    const int   d64  = d - 448;
                    const int   pair = d64 >> 1;
                    const float c    = cs_row[pair];
                    const float s    = cs_row[32 + pair];
                    const float part = s_irope64[d64 ^ 1];
                    val = (d64 & 1) ? (val * c - part * s) : (val * c + part * s);
                }
                __syncthreads();
            }
            out_u16[int64_t(q_idx) * out_stride0 + int64_t(h) * out_stride1 + d] = core::f32_to_bf16_rne(val);
        }
        return;
    }

    // Write split partials
    #pragma unroll
    for (int h = 0; h < 8; ++h) {
        const int pm_idx = (q_idx * 8 + h) * eff_splits + sp;
        part_acc[int64_t(pm_idx) * 512 + d] = acc_h[h];
        if (d == 0) {
            part_m[pm_idx] = (l_h[h] > 0.0f) ? m_h[h] : kNegInf;
            part_l[pm_idx] = l_h[h];
        }
    }

    if (use_coop) {
        __syncthreads();
        if (d == 0) {
            core::device_fence();
            const uint32_t prev = __hip_atomic_fetch_add(
                &done_cnt[q_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev + 1u == uint32_t(eff_splits)) {
                __hip_atomic_store(&done_cnt[q_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();
        if (!s_is_last) return;
        core::device_fence();

        mla_reduce_splits_device(
            q_idx, d, eff_splits, part_m, part_l, part_acc,
            attn_sink, pos_ptr, cos_sin_ptr, cs_stride,
            out_u16, out_stride0, out_stride1, eff_sink, fuse_inv_rope, s_irope64);
    }
}

__global__ void mla_sparse_attn_reduce_kernel(
    const float*   __restrict__ part_m,
    const float*   __restrict__ part_l,
    const float*   __restrict__ part_acc,
    const float*   __restrict__ attn_sink,
    const int64_t* __restrict__ pos_ptr,
    const float*   __restrict__ cos_sin_ptr,
    uint16_t*      __restrict__ out_u16,
    int64_t out_stride0, int64_t out_stride1, int64_t cs_stride,
    int32_t eff_splits, int32_t eff_sink, int32_t fuse_inv_rope
) {
    __shared__ float s_irope64[64];
    mla_reduce_splits_device(
        int(blockIdx.x), int(threadIdx.x), eff_splits,
        part_m, part_l, part_acc, attn_sink, pos_ptr, cos_sin_ptr, cs_stride,
        out_u16, out_stride0, out_stride1, eff_sink, fuse_inv_rope, s_irope64);
}

// ============================================================================
// 9. Fused Q-RoPE (8 heads x [448..511]) + SWA KV Quant/RoPE/Insert (584 B/tok)
//    Grid: dim3(num_tokens, 8), Block: dim3(64)
// ============================================================================
__global__ void mla_qrope_and_swa_insert_kernel(
    uint16_t*       __restrict__ q_ptr,
    const uint16_t* __restrict__ kv_ptr,
    uint8_t*        __restrict__ swa_cache,
    const int64_t*  __restrict__ swa_slots,
    const int64_t*  __restrict__ positions,
    const float*    __restrict__ cos_sin,
    int32_t block_size,
    int64_t blk_stride,
    int64_t cs_stride
) {
    const int t   = int(blockIdx.x);
    const int sub = int(blockIdx.y); // 0..7
    const int tid = int(threadIdx.x); // 0..63

    __shared__ float s_buf[64];
    __shared__ float s_wave[core::kWavesPerBlock<64>];

    int64_t pos = positions[t];
    if (pos < 0) pos = 0;
    const int   pair = tid >> 1;
    float c = 0.0f, s = 0.0f;
    if (q_ptr != nullptr || sub == 7) {
        c = cos_sin[pos * cs_stride + pair];
        s = cos_sin[pos * cs_stride + 32 + pair];
    }

    if (q_ptr != nullptr) {
        uint16_t* qh = q_ptr + (int64_t(t) * 8 + sub) * 512 + 448;
        const float x = core::bf16_to_f32(qh[tid]);
        s_buf[tid] = x;
        __syncthreads();
        const float part = s_buf[tid ^ 1];
        const float y    = (tid & 1) ? (x * c + part * s) : (x * c - part * s);
        qh[tid]          = core::f32_to_bf16_rne(y);
        __syncthreads();
    }

    if (kv_ptr != nullptr && swa_cache != nullptr && swa_slots != nullptr) {
        const int64_t slot_idx = swa_slots[t];
        if (slot_idx >= 0) {
            const int64_t blk_idx    = slot_idx / block_size;
            const int     pos_in_blk = int(slot_idx - blk_idx * block_size);
            uint8_t* blk_ptr  = swa_cache + blk_idx * blk_stride;
            uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
            uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;

            const float xv = core::bf16_to_f32(kv_ptr[int64_t(t) * 512 + sub * 64 + tid]);
            if (sub < 7) {
                const float am     = fmaxf(core::block_max_f32<64>(fabsf(xv), s_wave), 1.0e-4f);
                const int   enc_i  = encode_ue8m0_ceil(am * (1.0f / 448.0f), 0);
                const float inv_sc = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
                const float scaled = fminf(fmaxf(xv * inv_sc, -448.0f), 448.0f);
                tok_data[sub * 64 + tid] = core::f32_to_fp8_e4m3fn_rne(scaled);
                if (tid == 0) tok_sc[sub] = uint8_t(enc_i);
            } else {
                s_buf[tid] = xv;
                __syncthreads();
                const float part = s_buf[tid ^ 1];
                const float yv   = (tid & 1) ? (xv * c + part * s) : (xv * c - part * s);
                reinterpret_cast<uint16_t*>(tok_data + 448)[tid] = core::f32_to_bf16_rne(yv);
                if (tid == 0) tok_sc[7] = 0;
            }
        }
    }
}

__global__ void mla_qrope_and_swa_insert_nh_kernel(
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
    const int t   = int(blockIdx.x);
    const int sub = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..63

    __shared__ float s_buf[64];
    __shared__ float s_wave[core::kWavesPerBlock<64>];

    int64_t pos = positions[t];
    if (pos < 0) pos = 0;
    const int pair = tid >> 1;
    float c = 0.0f, s = 0.0f;
    if ((q_ptr != nullptr && sub < heads_local) || sub == 7) {
        c = cos_sin[pos * cs_stride + pair];
        s = cos_sin[pos * cs_stride + 32 + pair];
    }

    if (q_ptr != nullptr && sub < heads_local) {
        uint16_t* qh = q_ptr + (int64_t(t) * heads_local + sub) * 512 + 448;
        const float x = core::bf16_to_f32(qh[tid]);
        s_buf[tid] = x;
        __syncthreads();
        const float part = s_buf[tid ^ 1];
        const float y    = (tid & 1) ? (x * c + part * s) : (x * c - part * s);
        qh[tid]          = core::f32_to_bf16_rne(y);
        __syncthreads();
    }

    if (sub < 8 && kv_ptr != nullptr && swa_cache != nullptr && swa_slots != nullptr) {
        const int64_t slot_idx = swa_slots[t];
        if (slot_idx >= 0) {
            const int64_t blk_idx    = slot_idx / block_size;
            const int     pos_in_blk = int(slot_idx - blk_idx * block_size);
            uint8_t* blk_ptr  = swa_cache + blk_idx * blk_stride;
            uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
            uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;

            const float xv = core::bf16_to_f32(kv_ptr[int64_t(t) * 512 + sub * 64 + tid]);
            if (sub < 7) {
                const float am     = fmaxf(core::block_max_f32<64>(fabsf(xv), s_wave), 1.0e-4f);
                const int   enc_i  = encode_ue8m0_ceil(am * (1.0f / 448.0f), 0);
                const float inv_sc = __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
                const float scaled = fminf(fmaxf(xv * inv_sc, -448.0f), 448.0f);
                tok_data[sub * 64 + tid] = core::f32_to_fp8_e4m3fn_rne(scaled);
                if (tid == 0) tok_sc[sub] = uint8_t(enc_i);
            } else {
                s_buf[tid] = xv;
                __syncthreads();
                const float part = s_buf[tid ^ 1];
                const float yv   = (tid & 1) ? (xv * c + part * s) : (xv * c - part * s);
                reinterpret_cast<uint16_t*>(tok_data + 448)[tid] = core::f32_to_bf16_rne(yv);
                if (tid == 0) tok_sc[7] = 0;
            }
        }
    }
}

__global__ void mla_swa_ring_meta_indptr_kernel(
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req,
    int64_t*       __restrict__ out_swa_slots,
    int32_t*       __restrict__ out_indptr,
    int32_t*       __restrict__ out_lens,
    int32_t num_tokens, int32_t ring_slots, int32_t window_size,
    int32_t linear_pre_len, int32_t noncausal_qlen, int32_t block_cap
) {
    if (threadIdx.x != 0) return;
    int32_t acc = 0;
    out_indptr[0] = 0;
    const int64_t base_pos = (linear_pre_len >= 0 && num_tokens > 0)
        ? (positions[0] - int64_t(linear_pre_len)) : 0LL;
    const int32_t safe_cap = (block_cap > 0) ? block_cap : 1;

    for (int32_t t = 0; t < num_tokens; ++t) {
        const int64_t pos = positions[t];
        const int32_t req = token_to_req ? token_to_req[t] : 0;
        int64_t slot = -1LL;
        int32_t rlen = 0;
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
        acc += rlen;
        out_indptr[t + 1] = acc;
    }
}

__global__ void mla_swa_ring_meta_fill_kernel(
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ indptr,
    int32_t*       __restrict__ ragged,
    int32_t ring_slots, int32_t window_size,
    int32_t linear_pre_len, int32_t noncausal_qlen
) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x);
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
        for (int col = tid; col < rlen; col += 64) ragged[base + col] = off0 + col;
    } else if (noncausal_qlen > 0) {
        const int32_t q_off = t % noncausal_qlen;
        int64_t prefix_len = pos - int64_t(q_off);
        if (prefix_len < 0) prefix_len = 0;
        const int64_t start = (prefix_len > window_size) ? (prefix_len - window_size) : 0LL;
        const int32_t rbase = req * ring_slots;
        for (int col = tid; col < rlen; col += 64) ragged[base + col] = rbase + int32_t((start + col) % ring_slots);
    } else {
        const int64_t start = (pos >= window_size - 1) ? (pos - (window_size - 1)) : 0LL;
        const int32_t rbase = req * ring_slots;
        for (int col = tid; col < rlen; col += 64) ragged[base + col] = rbase + int32_t((start + col) % ring_slots);
    }
}

__global__ void mla_swa_ring_copy_kernel(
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

__global__ void mla_dspark_prepare_inputs_kernel(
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
                keep = (q_off < target_num_accepted[r]);
            }
            if (keep) slot = int64_t(req) * ring_slots + (pos % ring_slots);
        }
        out_ctx_swa_slots[idx] = slot;
    }
    const int total_q = num_reqs * spec_k;
    if (out_draft_ids != nullptr && idx < total_q) {
        const int r = idx / spec_k;
        const int q_off = idx - r * spec_k;
        const int32_t req = req_slots ? req_slots[r] : r;
        out_draft_ids[idx] = (q_off == 0) ? next_anchor_ids[r] : noise_token_id;
        int64_t p = int64_t(req_seq_lens[req]) + int64_t(q_off);
        if (max_pos > 0 && p >= max_pos) p = max_pos - 1;
        out_draft_positions[idx]    = p;
        out_draft_tok_req_slot[idx] = req;
    }
}

__device__ __forceinline__ uint64_t pack_logit_id_u64_gen(float v, uint32_t global_id) {
    if (isnan(v)) return 0ull;
    if (v == 0.0f) v = 0.0f;
    uint32_t u = __builtin_bit_cast(uint32_t, v);
    uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - global_id);
}

__global__ void mla_dspark_markov_commit_only_kernel(
    const int32_t* __restrict__ prev_tokens,
    int32_t*       __restrict__ draft_tokens,
    int32_t num_reqs, int32_t spec_k, int32_t commit_col
) {
    const int r = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (r < num_reqs && commit_col >= 0 && commit_col < spec_k) {
        draft_tokens[r * spec_k + commit_col] = prev_tokens[r];
    }
}

__global__ void mla_dspark_markov_step_kernel(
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
    const int tid  = int(threadIdx.x);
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
        s_w1[tid] = core::bf16_to_f32(markov_embed_bf16[int64_t(prev_tok) * markov_rank + tid]);
    }
    __syncthreads();

    float* row_logits = local_logits_f32 + int64_t(r * spec_k + step_idx) * vocab_local;
    uint64_t best = 0ull;
    for (int v = blk * 256 + tid; v < vocab_local; v += nblk * 256) {
        float sc = row_logits[v];
        if (has_markov) {
            const uint16_t* w2_row = markov_head_bf16 + int64_t(v) * markov_rank;
            float dot = 0.0f;
            for (int k = 0; k < markov_rank; ++k) dot = fmaf(core::bf16_to_f32(w2_row[k]), s_w1[k], dot);
            const float bias = core::bf16_to_f32(core::f32_to_bf16_rne(dot));
            sc = core::bf16_to_f32(core::f32_to_bf16_rne(sc + bias));
        }
        if (write_logits_only) {
            row_logits[v] = sc;
        } else {
            const uint64_t cand = pack_logit_id_u64_gen(sc, uint32_t(vocab_offset + v));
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

} // namespace detail_mla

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
        detail_mla::mla_compressor_r2_pool_kv_insert_kernel<true>
            <<<dim3(static_cast<unsigned>(num_tokens)), dim3(512u), 0, stream>>>(
                kv_score_f32, reinterpret_cast<const uint16_t*>(norm_w_bf16),
                req_idx, positions, tail_kv_state, tail_score_state,
                reinterpret_cast<uint16_t*>(out_latent_bf16), out_comp_pos, out_comp_slots,
                block_table, reinterpret_cast<uint8_t*>(comp_kv_cache), cos_sin_comp,
                bt_stride, comp_kv_stride0, cs_stride, block_size, num_tokens, save_all_even, eps);
    } else {
        detail_mla::mla_compressor_r2_pool_kv_insert_kernel<false>
            <<<dim3(static_cast<unsigned>(num_tokens)), dim3(512u), 0, stream>>>(
                kv_score_f32, reinterpret_cast<const uint16_t*>(norm_w_bf16),
                req_idx, positions, tail_kv_state, tail_score_state,
                reinterpret_cast<uint16_t*>(out_latent_bf16), out_comp_pos, out_comp_slots,
                block_table, reinterpret_cast<uint8_t*>(comp_kv_cache), cos_sin_comp,
                bt_stride, comp_kv_stride0, cs_stride, block_size, num_tokens, save_all_even, eps);
        detail_mla::mla_compressor_r2_save_tail_kernel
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
    detail_mla::mla_l20_comp_norm_slot_kv_insert_kernel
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
    detail_mla::mla_indexer_q_rope_quant_kernel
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
    detail_mla::mla_idx_wk_norm_rope_store_kernel
        <<<dim3(static_cast<unsigned>(num_tokens)), dim3(128u), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(comp_latent),
            reinterpret_cast<const uint16_t*>(idx_wk_w),
            reinterpret_cast<const uint16_t*>(k_norm_w),
            positions, slot_map, cos_sin,
            reinterpret_cast<uint8_t*>(kv_val_cache), kv_scale_cache,
            block_size, val_blk_stride, sc_blk_stride, cs_stride, eps);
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
    if (rows <= 0 || max_model_len <= 0 || max_blocks <= 0 || num_blocks <= 0 || block_size <= 0) return;
    int32_t grid_k = (max_model_len + 7) / 8;
    if (grid_k > 64) grid_k = 64;
    if (grid_k < 1) grid_k = 1;

    detail_mla::mla_decode_indexer_logits_kernel
        <<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(grid_k)), dim3(128u), 0, stream>>>(
            reinterpret_cast<const uint8_t*>(q_fp8), reinterpret_cast<const uint8_t*>(kv_val),
            reinterpret_cast<const float*>(kv_sc), reinterpret_cast<const float*>(weights),
            reinterpret_cast<const int32_t*>(ctx_lens), reinterpret_cast<const int32_t*>(block_tables),
            reinterpret_cast<float*>(out_logits), reinterpret_cast<int32_t*>(oob_flag),
            stride_q_b, stride_q_n, stride_q_h, stride_kv_blk, stride_sc_blk,
            stride_bt_b, stride_out_row, next_n, block_size, max_blocks,
            max_model_len, num_blocks, ctx_per_row);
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
    detail_mla::mla_topk512_compute_indptr_kernel<<<dim3(1u), dim3(1u), 0, stream>>>(
        seq_lens, reinterpret_cast<const uint8_t*>(is_valid_ptr), indptr, lens,
        stride0, num_rows, next_n);
    detail_mla::mla_topk512_decode_and_pack_kernel
        <<<dim3(static_cast<unsigned>(num_rows)), dim3(512u), 0, stream>>>(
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
    detail_mla::mla_topk512_prefill_kernel
        <<<dim3(static_cast<unsigned>(num_rows)), dim3(512u), 0, stream>>>(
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
    const int32_t nn = (next_n > 1) ? static_cast<int32_t>(next_n) : 1;
    detail_mla::mla_candidate_blocks_2048_kernel
        <<<dim3(static_cast<unsigned>(num_rows)), dim3(512u), 0, stream>>>(
            logits, seq_lens, out_blocks, stride0, nn, block_size, topk_blocks);
}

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
    detail_mla::mla_mask_logits_candidates_kernel
        <<<dim3(static_cast<unsigned>(num_rows)), dim3(256u), 0, stream>>>(
            logits, seq_lens, cand_blocks, stride0, block_size, topk_blocks);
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
    detail_mla::mla_dense_topk_pack_indptr_kernel<<<dim3(1u), dim3(1u), 0, stream>>>(
        indptr, lens, positions, reinterpret_cast<const uint8_t*>(is_valid_ptr),
        ratio, num_tokens, topk);
    detail_mla::mla_dense_topk_pack_fill_kernel
        <<<dim3(static_cast<unsigned>(num_tokens)), dim3(256u), 0, stream>>>(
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
    const int32_t eff_sink  = (has_sink != 0 && attn_sink != nullptr) ? 1 : 0;
    const bool    has_parts = (part_m != nullptr && part_l != nullptr && part_acc != nullptr);
    int32_t       eff_splits = (has_parts && num_splits > 1) ? num_splits : 1;
    if (eff_splits > 65535) eff_splits = 65535;
    const int32_t use_coop = (done_cnt != nullptr && eff_splits >= 2) ? 1 : 0;

    const dim3 gr(static_cast<unsigned>(num_q), static_cast<unsigned>(eff_splits));
    detail_mla::mla_sparse_attn_decode_kernel<<<gr, dim3(512u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(q_ptr),
        reinterpret_cast<const uint8_t*>(main_cache), main_indices, main_indptr,
        reinterpret_cast<const uint8_t*>(extra_cache), extra_indices, extra_indptr,
        attn_sink, pos_ptr, cos_sin_ptr,
        part_m, part_l, part_acc, done_cnt, reinterpret_cast<uint16_t*>(out_ptr),
        q_stride0, q_stride1, main_cache_stride0, extra_cache_stride0,
        out_stride0, out_stride1, cs_stride,
        main_num_rows, extra_num_rows, main_block_size, extra_block_size,
        scale, eff_splits, eff_extra, eff_sink, fuse_inv_rope, use_coop);

    if (eff_splits >= 2 && use_coop == 0) {
        detail_mla::mla_sparse_attn_reduce_kernel<<<dim3(static_cast<unsigned>(num_q)), dim3(512u), 0, stream>>>(
            part_m, part_l, part_acc, attn_sink, pos_ptr, cos_sin_ptr,
            reinterpret_cast<uint16_t*>(out_ptr),
            out_stride0, out_stride1, cs_stride, eff_splits, eff_sink, fuse_inv_rope);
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
    detail_mla::mla_qrope_and_swa_insert_kernel
        <<<dim3(static_cast<unsigned>(num_tokens), 8u), dim3(64u), 0, stream>>>(
            reinterpret_cast<uint16_t*>(q_bf16),
            reinterpret_cast<const uint16_t*>(kv_bf16),
            reinterpret_cast<uint8_t*>(swa_cache),
            swa_slots, positions, cos_sin,
            block_size, blk_stride, cs_stride);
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
    detail_mla::mla_qrope_and_swa_insert_nh_kernel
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
    detail_mla::mla_swa_ring_meta_indptr_kernel<<<dim3(1u), dim3(1u), 0, stream>>>(
        positions, token_to_req, out_swa_slots, out_indptr, out_lens,
        num_tokens, ring_slots, window_size, linear_pre_len, noncausal_qlen, block_cap);
    if (out_ragged != nullptr) {
        detail_mla::mla_swa_ring_meta_fill_kernel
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
    detail_mla::mla_swa_ring_copy_kernel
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
    detail_mla::mla_dspark_prepare_inputs_kernel<<<dim3(grid), dim3(64u), 0, stream>>>(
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
            detail_mla::mla_dspark_markov_commit_only_kernel<<<dim3(gr), dim3(256u), 0, stream>>>(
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
    detail_mla::mla_dspark_markov_step_kernel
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
    detail_mla::mla_gather_batch_bt_kernel
        <<<dim3(static_cast<unsigned>(num_reqs)), dim3(256u), 0, stream>>>(
            block_table, req_slots, out_batch_bt, bt_stride, cols);
}

// ============================================================================
// Portable Tier-0 Split-K WQA+Q/KV Norm+SWA & 3L DSpark Context-KV Fallbacks
// ============================================================================
namespace detail_splitk {

__global__ void generic_reduce_splitk_wqa_qkv_norm_swa_kernel(
    const float*    __restrict__ partial,
    const uint16_t* __restrict__ q_weight,
    const uint16_t* __restrict__ kv_weight,
    uint16_t*       __restrict__ q_out,
    uint16_t*       __restrict__ kv_out,
    uint8_t*        __restrict__ swa_cache,
    const int64_t*  __restrict__ swa_slots,
    const int64_t*  __restrict__ positions,
    const float*    __restrict__ cos_sin,
    int32_t M, int32_t n_splits,
    int32_t block_size, int64_t blk_stride, int64_t cs_stride,
    float q_eps, float kv_eps
) {
    constexpr int TOTAL_N = 1792;
    constexpr int Q_DIM   = 1280;
    constexpr int KV_DIM  = 512;
    const int row  = int(blockIdx.x);
    const int kind = int(blockIdx.y);
    const int tid  = int(threadIdx.x); // 0..255
    const int64_t sp_stride = int64_t(M) * TOTAL_N;

    __shared__ float s_wave[core::kWavesPerBlock<256>];
    __shared__ uint16_t s_kv[KV_DIM];

    if (kind == 0) {
        if (!q_out) return;
        float vals[5];
        float sq = 0.0f;
        for (int u = 0; u < 5; ++u) {
            const int c = u * 256 + tid;
            float acc = 0.0f;
            for (int s = 0; s < n_splits; ++s) acc += partial[int64_t(s) * sp_stride + int64_t(row) * TOTAL_N + c];
            const float vb = core::bf16_to_f32(core::f32_to_bf16_rne(acc));
            vals[u] = vb;
            sq += vb * vb;
        }
        const float tot  = core::block_sum_f32<256>(sq, s_wave);
        const float rstd = rsqrtf(tot * (1.0f / float(Q_DIM)) + q_eps);
        for (int u = 0; u < 5; ++u) {
            const int c = u * 256 + tid;
            q_out[int64_t(row) * Q_DIM + c] = core::f32_to_bf16_rne((vals[u] * rstd) * core::bf16_to_f32(q_weight[c]));
        }
    } else {
        float a0 = 0.0f, a1 = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const int64_t base = int64_t(s) * sp_stride + int64_t(row) * TOTAL_N + Q_DIM;
            a0 += partial[base + tid];
            a1 += partial[base + 256 + tid];
        }
        const float v0   = core::bf16_to_f32(core::f32_to_bf16_rne(a0));
        const float v1   = core::bf16_to_f32(core::f32_to_bf16_rne(a1));
        const float tot  = core::block_sum_f32<256>(v0 * v0 + v1 * v1, s_wave);
        const float rstd = rsqrtf(tot * (1.0f / float(KV_DIM)) + kv_eps);
        const uint16_t b0 = core::f32_to_bf16_rne((v0 * rstd) * core::bf16_to_f32(kv_weight[tid]));
        const uint16_t b1 = core::f32_to_bf16_rne((v1 * rstd) * core::bf16_to_f32(kv_weight[256 + tid]));
        if (kv_out) {
            kv_out[int64_t(row) * KV_DIM + tid]       = b0;
            kv_out[int64_t(row) * KV_DIM + 256 + tid] = b1;
        }
        if (swa_cache && swa_slots && positions && cos_sin && block_size > 0) {
            const int64_t slot_idx = swa_slots[row];
            if (slot_idx >= 0) {
                s_kv[tid] = b0;
                s_kv[256 + tid] = b1;
                __syncthreads();
                if (tid == 0) {
                    const int64_t blk_idx    = slot_idx / block_size;
                    const int     pos_in_blk = int(slot_idx - blk_idx * block_size);
                    uint8_t* blk_ptr  = swa_cache + blk_idx * blk_stride;
                    uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
                    uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;
                    for (int sub = 0; sub < 7; ++sub) {
                        float am = 1.0e-4f;
                        for (int j = 0; j < 64; ++j) am = fmaxf(am, fabsf(core::bf16_to_f32(s_kv[sub * 64 + j])));
                        const int enc_i = detail_mla::encode_ue8m0_ceil(am * (1.0f / 448.0f), 0);
                        const float inv_sc = (enc_i >= 254) ? 0.0f : __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
                        for (int j = 0; j < 64; ++j) {
                            const float scv = fminf(fmaxf(core::bf16_to_f32(s_kv[sub * 64 + j]) * inv_sc, -448.0f), 448.0f);
                            tok_data[sub * 64 + j] = core::f32_to_fp8_e4m3fn_rne(scv);
                        }
                        tok_sc[sub] = uint8_t(enc_i);
                    }
                    int64_t pos = positions[row];
                    if (pos < 0) pos = 0;
                    uint16_t* dst_rope = reinterpret_cast<uint16_t*>(tok_data + 448);
                    for (int p = 0; p < 32; ++p) {
                        const float x0 = core::bf16_to_f32(s_kv[448 + 2 * p]);
                        const float x1 = core::bf16_to_f32(s_kv[448 + 2 * p + 1]);
                        const float c  = cos_sin[pos * cs_stride + p];
                        const float s  = cos_sin[pos * cs_stride + 32 + p];
                        dst_rope[2 * p]     = core::f32_to_bf16_rne(x0 * c - x1 * s);
                        dst_rope[2 * p + 1] = core::f32_to_bf16_rne(x1 * c + x0 * s);
                    }
                    tok_sc[7] = 0;
                }
            }
        }
    }
}

__global__ void generic_reduce_splitk_dspark_ctx_kv_3layer_kernel(
    const float*    __restrict__ partial,
    const uint16_t* __restrict__ kv_w0,
    const uint16_t* __restrict__ kv_w1,
    const uint16_t* __restrict__ kv_w2,
    uint8_t*        __restrict__ swa0,
    uint8_t*        __restrict__ swa1,
    uint8_t*        __restrict__ swa2,
    const int64_t*  __restrict__ swa_slots,
    const int64_t*  __restrict__ positions,
    const float*    __restrict__ cos_sin,
    int32_t M, int32_t n_splits,
    int32_t block_size, int64_t blk_stride, int64_t cs_stride,
    float eps
) {
    constexpr int TOTAL_N = 1536;
    constexpr int KV_DIM  = 512;
    const int row = int(blockIdx.x);
    const int dl  = int(blockIdx.y);
    const int tid = int(threadIdx.x);
    const int64_t slot_idx = swa_slots[row];
    if (slot_idx < 0) return;

    const uint16_t* kv_w = (dl == 0) ? kv_w0 : ((dl == 1) ? kv_w1 : kv_w2);
    uint8_t* swa_cache   = (dl == 0) ? swa0  : ((dl == 1) ? swa1  : swa2);
    if (!kv_w || !swa_cache) return;

    const int64_t sp_stride = int64_t(M) * TOTAL_N;
    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const int64_t base = int64_t(s) * sp_stride + int64_t(row) * TOTAL_N + dl * KV_DIM;
        a0 += partial[base + tid];
        a1 += partial[base + 256 + tid];
    }
    const float v0 = core::bf16_to_f32(core::f32_to_bf16_rne(a0));
    const float v1 = core::bf16_to_f32(core::f32_to_bf16_rne(a1));

    __shared__ float s_wave[core::kWavesPerBlock<256>];
    __shared__ uint16_t s_kv[KV_DIM];
    const float tot  = core::block_sum_f32<256>(v0 * v0 + v1 * v1, s_wave);
    const float rstd = rsqrtf(tot * (1.0f / float(KV_DIM)) + eps);
    s_kv[tid]       = core::f32_to_bf16_rne((v0 * rstd) * core::bf16_to_f32(kv_w[tid]));
    s_kv[256 + tid] = core::f32_to_bf16_rne((v1 * rstd) * core::bf16_to_f32(kv_w[256 + tid]));
    __syncthreads();
    if (tid == 0) {
        const int64_t blk_idx    = slot_idx / block_size;
        const int     pos_in_blk = int(slot_idx - blk_idx * block_size);
        uint8_t* blk_ptr  = swa_cache + blk_idx * blk_stride;
        uint8_t* tok_data = blk_ptr + int64_t(pos_in_blk) * 576;
        uint8_t* tok_sc   = blk_ptr + int64_t(block_size) * 576 + int64_t(pos_in_blk) * 8;
        for (int sub = 0; sub < 7; ++sub) {
            float am = 1.0e-4f;
            for (int j = 0; j < 64; ++j) am = fmaxf(am, fabsf(core::bf16_to_f32(s_kv[sub * 64 + j])));
            const int enc_i = detail_mla::encode_ue8m0_ceil(am * (1.0f / 448.0f), 0);
            const float inv_sc = (enc_i >= 254) ? 0.0f : __builtin_bit_cast(float, uint32_t(254 - enc_i) << 23);
            for (int j = 0; j < 64; ++j) {
                const float scv = fminf(fmaxf(core::bf16_to_f32(s_kv[sub * 64 + j]) * inv_sc, -448.0f), 448.0f);
                tok_data[sub * 64 + j] = core::f32_to_fp8_e4m3fn_rne(scv);
            }
            tok_sc[sub] = uint8_t(enc_i);
        }
        int64_t pos = positions[row];
        if (pos < 0) pos = 0;
        uint16_t* dst_rope = reinterpret_cast<uint16_t*>(tok_data + 448);
        for (int p = 0; p < 32; ++p) {
            const float x0 = core::bf16_to_f32(s_kv[448 + 2 * p]);
            const float x1 = core::bf16_to_f32(s_kv[448 + 2 * p + 1]);
            const float c  = cos_sin[pos * cs_stride + p];
            const float s  = cos_sin[pos * cs_stride + 32 + p];
            dst_rope[2 * p]     = core::f32_to_bf16_rne(x0 * c - x1 * s);
            dst_rope[2 * p + 1] = core::f32_to_bf16_rne(x1 * c + x0 * s);
        }
        tok_sc[7] = 0;
    }
}

} // namespace detail_splitk

void sybila_dsv41_reduce_splitk_wqa_qkv_norm_swa(
    const float* partial_f32, const void* q_norm_w, const void* kv_norm_w,
    void* q_out_bf16, void* kv_out_bf16,
    void* swa_cache, const int64_t* swa_slots,
    const int64_t* positions, const float* cos_sin,
    int32_t M, int32_t n_splits, int32_t block_size,
    int64_t blk_stride, int64_t cs_stride,
    float q_eps, float kv_eps, hipStream_t stream
) {
    if (M <= 0 || n_splits <= 0 || !partial_f32 || !q_norm_w || !kv_norm_w) return;
    detail_splitk::generic_reduce_splitk_wqa_qkv_norm_swa_kernel<<<dim3(static_cast<unsigned>(M), 2u), 256, 0, stream>>>(
        partial_f32, static_cast<const uint16_t*>(q_norm_w), static_cast<const uint16_t*>(kv_norm_w),
        static_cast<uint16_t*>(q_out_bf16), static_cast<uint16_t*>(kv_out_bf16),
        static_cast<uint8_t*>(swa_cache), swa_slots, positions, cos_sin,
        M, n_splits, block_size, blk_stride, cs_stride, q_eps, kv_eps);
}

void sybila_dsv41_reduce_splitk_dspark_ctx_kv_3layer(
    const float* partial_f32,
    const void* kv_norm0, const void* kv_norm1, const void* kv_norm2,
    void* swa0, void* swa1, void* swa2,
    const int64_t* swa_slots, const int64_t* positions, const float* cos_sin,
    int32_t M, int32_t n_splits, int32_t block_size,
    int64_t blk_stride, int64_t cs_stride,
    float eps, hipStream_t stream
) {
    if (M <= 0 || n_splits <= 0 || !partial_f32 || !swa_slots || !positions || !cos_sin) return;
    detail_splitk::generic_reduce_splitk_dspark_ctx_kv_3layer_kernel<<<dim3(static_cast<unsigned>(M), 3u), 256, 0, stream>>>(
        partial_f32,
        static_cast<const uint16_t*>(kv_norm0), static_cast<const uint16_t*>(kv_norm1), static_cast<const uint16_t*>(kv_norm2),
        static_cast<uint8_t*>(swa0), static_cast<uint8_t*>(swa1), static_cast<uint8_t*>(swa2),
        swa_slots, positions, cos_sin, M, n_splits, block_size, blk_stride, cs_stride, eps);
}

} // namespace sybila::kernels::generic
