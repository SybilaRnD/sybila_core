// ============================================================================
// sybila_core: 100% Portable Pure-HIP Generic Qwen4 QSA + Full Attention
// Supports CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), RDNA3/4 (gfx11/12).
// ZERO MFMA, ZERO inline ASM, ZERO hardcoded Wave64 assumptions, STRICT RNE.
// Preserves Audit Q2 (unconditional K update), Q6 (3D M-RoPE + rope_delta_dev),
// Q8 (Softmax NaN guard), SEC 9A (zero barrier hang on multi-tile TopK-512).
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
namespace detail_qsa {

namespace core = sybila::kernels::core;

constexpr int   kKvBlockSize         = sybila::kKvBlockSize; // 64
constexpr int   kKvNvfp4TokBytes     = 144; // 128 B E2M1 nibbles + 16 B E4M3FN scales
constexpr int   kQsaCompressRatio    = 4;
constexpr int   kQsaGroupsPerKvBlock = kKvBlockSize / kQsaCompressRatio; // 16
constexpr int   kQsaRawRingSlots     = 16;
constexpr float kRmsNormEps          = 1.0e-6f;
constexpr float kAttnScale           = 0.0625f;
constexpr float kLog2E               = 1.4426950408889634f;
constexpr float kAttnScaleLog2E      = kAttnScale * kLog2E;
constexpr float kInvSqrt128          = 0.08838834764831845f;

// ============================================================================
// Portable M-RoPE (3D Interleaved) & 64-dim Partial rotate_half Helpers
// ============================================================================
__device__ __forceinline__ int mrope_dim_selector(int ri) {
    if ((ri % 3) == 1 && ri < 33) return 1; // H (11 pairs)
    if ((ri % 3) == 2 && ri < 30) return 2; // W (10 pairs)
    return 0;                               // T (11 pairs)
}

// Compute cos/sin for rotate_half dim d in [0..63] (ri = d & 31)
__device__ __forceinline__ void load_rope64_cs(
    int d,
    const float*   __restrict__ cos_sin,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ mrope_pos_3d,
    const int64_t* __restrict__ rope_delta_dev,
    int tok,
    float& c_out, float& s_out
) {
    const int ri = d & 31;
    int64_t pos_i = 0;
    if (mrope_pos_3d != nullptr) {
        pos_i = mrope_pos_3d[int64_t(tok) * 3 + mrope_dim_selector(ri)];
    } else {
        pos_i = positions[tok];
        if (rope_delta_dev != nullptr) pos_i += rope_delta_dev[tok];
    }
    if (pos_i < 0) pos_i = 0;
    c_out = cos_sin[pos_i * 64 + ri];
    s_out = cos_sin[pos_i * 64 + 32 + ri];
}

__device__ __forceinline__ void load_qsa_k_group_rope64_cs(
    int d,
    const float*   __restrict__ cos_sin,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ mrope_pos_3d,
    const int64_t* __restrict__ rope_delta_dev,
    const int32_t* __restrict__ token_to_req_slot,
    int tok, int req, int64_t p0,
    float& c_out, float& s_out
) {
    const int ri = d & 31;
    int64_t pos_i = 0;
    if (mrope_pos_3d != nullptr) {
        const int dim_sel = mrope_dim_selector(ri);
        if (tok >= 3 && token_to_req_slot[tok - 3] == req && positions[tok - 3] == p0) {
            pos_i = mrope_pos_3d[int64_t(tok - 3) * 3 + dim_sel];
        } else {
            pos_i = mrope_pos_3d[int64_t(tok) * 3 + dim_sel] - 3;
        }
    } else {
        pos_i = p0;
        if (rope_delta_dev != nullptr) pos_i += rope_delta_dev[tok];
    }
    if (pos_i < 0) pos_i = 0;
    c_out = cos_sin[pos_i * 64 + ri];
    s_out = cos_sin[pos_i * 64 + 32 + ri];
}

// ============================================================================
// Portable NVFP4 (OCP E2M1 + E4M3FN per-16 scale) Quantize & Dequantize
// ============================================================================
__device__ __forceinline__ float nvfp4_dequant_elem(const uint8_t* tok_ptr, int d) {
    const uint8_t sc_u8 = tok_ptr[128 + (d >> 4)] & 0x7Fu;
    const float   sc    = core::fp8_e4m3fn_to_f32(sc_u8);
    const uint8_t byte  = tok_ptr[d >> 1];
    const uint8_t nib   = (d & 1) ? (byte >> 4) : (byte & 0x0Fu);
    return core::fp4_e2m1_to_f32(nib) * sc;
}

// Quantize 256 elements (16 groups of 16) using 256 threads + shared s_buf[256]
__device__ __forceinline__ void kv_quant_pack_nvfp4_256_block(
    float x, int tid, float* s_buf, uint8_t* __restrict__ dst_tok144
) {
    const int grp  = tid >> 4; // 0..15
    const int lane = tid & 15; // 0..15

    s_buf[tid] = fabsf(x);
    __syncthreads();
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        if (lane < off) s_buf[grp * 16 + lane] = fmaxf(s_buf[grp * 16 + lane], s_buf[grp * 16 + lane + off]);
        __syncthreads();
    }
    const float   amax   = s_buf[grp * 16];
    const float   raw_sc = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    const uint8_t sc_u8  = core::f32_to_fp8_e4m3fn_rne(raw_sc);
    const float   sc_f32 = core::fp8_e4m3fn_to_f32(sc_u8 & 0x7Fu);
    const float   q      = fminf(fmaxf(x / sc_f32, -6.0f), 6.0f);
    uint8_t nib          = core::f32_to_fp4_e2m1_rne(q);
    if ((nib & 7u) == 0u) nib = 0u; // canonical +0 nibble

    uint8_t* s_nib = reinterpret_cast<uint8_t*>(s_buf);
    __syncthreads();
    s_nib[tid] = nib;
    __syncthreads();

    if (tid < 128) {
        dst_tok144[tid] = static_cast<uint8_t>((s_nib[tid * 2] & 0x0Fu) | ((s_nib[tid * 2 + 1] & 0x0Fu) << 4));
    }
    if (lane == 0) {
        dst_tok144[128 + grp] = sc_u8;
    }
}

// ============================================================================
// Portable NaN-Safe Descending Bitonic Sort (1024 elements, 256 threads)
// ============================================================================
__device__ __forceinline__ bool score_gt(float va, int32_t ia, float vb, int32_t ib) {
    const bool a_nan = isnan(va);
    const bool b_nan = isnan(vb);
    if (a_nan || b_nan) return !a_nan && b_nan;
    return (va > vb) || (va == vb && ((ia >= 0 && ib >= 0) ? (ia < ib) : (ia >= 0)));
}

__device__ __forceinline__ void bitonic_sort_1024_desc(float* s_val, int32_t* s_idx, int tid) {
    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low_mask = j - 1;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int p      = tid + pass * 256;
                const int i      = ((p & ~low_mask) << 1) | (p & low_mask);
                const int ixj    = i | j;
                const bool desc  = ((i & k) == 0);
                const float va   = s_val[i], vb = s_val[ixj];
                const int32_t ia = s_idx[i], ib = s_idx[ixj];
                const bool a_gt_b = score_gt(va, ia, vb, ib);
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

// ============================================================================
// 1. Fused Q/Gate Split + (1+w) RMSNorm + 64-dim M-RoPE/RoPE + Paged KV Insert
//    Grid: dim3(num_tokens, q_heads_local + 2 * kv_heads_local), Block: dim3(256)
// ============================================================================
template <bool KV_NVFP4>
__global__ void qsa_qkv_norm_rope_kv_insert_kernel(
    const uint16_t* __restrict__ qkv_bf16,
    int32_t                      qkv_rows,
    const uint16_t* __restrict__ q_norm_w,
    const uint16_t* __restrict__ k_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int64_t*  __restrict__ kv_slots,
    void*           __restrict__ k_cache_ptr,
    void*           __restrict__ v_cache_ptr,
    uint16_t*       __restrict__ q_out_bf16,
    uint16_t*       __restrict__ gate_out_bf16,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local
) {
    const int tok = int(blockIdx.x);
    const int bid = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..255

    __shared__ float s_wave[core::kWavesPerBlock<256>];
    __shared__ float s_buf[256];

    const uint16_t* row = qkv_bf16 + int64_t(tok) * qkv_rows;

    if (bid < q_heads_local) {
        const int hq = bid;
        const uint16_t* q_src = row + int64_t(hq) * 512;
        const uint16_t* g_src = q_src + 256;

        const float x       = core::bf16_to_f32(q_src[tid]);
        const float sq      = core::block_sum_f32<256>(x * x, s_wave);
        const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + kRmsNormEps);
        float xn            = core::bf16_to_f32(core::f32_to_bf16_rne(
            x * inv_rms * (1.0f + core::bf16_to_f32(q_norm_w[tid]))));

        if (tid < 64) s_buf[tid] = xn;
        __syncthreads();
        if (tid < 64) {
            float c = 1.0f, s = 0.0f;
            load_rope64_cs(tid, cos_sin, positions, mrope_pos_3d, rope_delta_dev, tok, c, s);
            const float partner = s_buf[tid ^ 32];
            xn = (tid < 32) ? (xn * c - partner * s) : (xn * c + partner * s);
        }

        const int64_t out_off = (int64_t(tok) * q_heads_local + hq) * 256 + tid;
        q_out_bf16[out_off]    = core::f32_to_bf16_rne(xn);
        gate_out_bf16[out_off] = g_src[tid];
        return;
    }

    const int64_t slot = kv_slots[tok];
    if (slot < 0) return;

    const int64_t blk    = slot / kKvBlockSize;
    const int64_t off    = slot % kKvBlockSize;
    const int64_t k_base = int64_t(q_heads_local) * 512;

    if (bid < q_heads_local + kv_heads_local) {
        const int hkv = bid - q_heads_local;
        const uint16_t* k_src = row + k_base + int64_t(hkv) * 256;

        const float x       = core::bf16_to_f32(k_src[tid]);
        const float sq      = core::block_sum_f32<256>(x * x, s_wave);
        const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + kRmsNormEps);
        float xn            = core::bf16_to_f32(core::f32_to_bf16_rne(
            x * inv_rms * (1.0f + core::bf16_to_f32(k_norm_w[tid]))));

        if (tid < 64) s_buf[tid] = xn;
        __syncthreads();
        if (tid < 64) {
            float c = 1.0f, s = 0.0f;
            load_rope64_cs(tid, cos_sin, positions, mrope_pos_3d, rope_delta_dev, tok, c, s);
            const float partner = s_buf[tid ^ 32];
            const float rot     = (tid < 32) ? (xn * c - partner * s) : (xn * c + partner * s);
            xn = core::bf16_to_f32(core::f32_to_bf16_rne(rot));
        }
        __syncthreads();

        if constexpr (KV_NVFP4) {
            const int64_t tok_byte_off =
                (((blk * kv_heads_local + hkv) * kKvBlockSize) + off) * kKvNvfp4TokBytes;
            kv_quant_pack_nvfp4_256_block(xn, tid, s_buf, static_cast<uint8_t*>(k_cache_ptr) + tok_byte_off);
        } else {
            const int64_t kv_off = (((blk * kv_heads_local + hkv) * kKvBlockSize) + off) * 256 + tid;
            static_cast<uint16_t*>(k_cache_ptr)[kv_off] = core::f32_to_bf16_rne(xn);
        }
    } else {
        const int hkv = bid - q_heads_local - kv_heads_local;
        const uint16_t* v_src = row + k_base + int64_t(kv_heads_local + hkv) * 256;

        if constexpr (KV_NVFP4) {
            const int64_t tok_byte_off =
                (((blk * kv_heads_local + hkv) * kKvBlockSize) + off) * kKvNvfp4TokBytes;
            kv_quant_pack_nvfp4_256_block(
                core::bf16_to_f32(v_src[tid]), tid, s_buf, static_cast<uint8_t*>(v_cache_ptr) + tok_byte_off);
        } else {
            const int64_t kv_off = (((blk * kv_heads_local + hkv) * kKvBlockSize) + off) * 256 + tid;
            static_cast<uint16_t*>(v_cache_ptr)[kv_off] = v_src[tid];
        }
    }
}

// ============================================================================
// 2. Portable Paged GQA Attention + Output Gate Sigmoid (Audit Q8 NaN Guard!)
//    Stage 1 Grid: dim3(num_tokens, q_heads_local, splits), Block: dim3(256)
// ============================================================================
template <bool SINGLE_PASS, bool IS_SPARSE, bool KV_NVFP4>
__global__ void qsa_paged_gqa_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ gate_bf16,
    const void*     __restrict__ k_cache_ptr,
    const void*     __restrict__ v_cache_ptr,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const int32_t*  __restrict__ token_to_req_slot,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ qsa_topk_indices,
    int32_t                      qsa_num_indices,
    float*          __restrict__ split_m,
    float*          __restrict__ split_l,
    float*          __restrict__ split_o,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      q_heads_local,
    int32_t                      kv_heads_local,
    int32_t                      num_splits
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
    const int64_t  dense_len  = (max_pos >= 0) ? ((max_pos < max_pos_bt) ? (max_pos + 1) : max_pos_bt) : 0;
    const int32_t* bt_row     = (req_slot >= 0) ? (block_table + int64_t(req_slot) * bt_stride) : nullptr;
    const int32_t* topk_row   = IS_SPARSE ? (qsa_topk_indices + int64_t(tok) * qsa_num_indices) : nullptr;

    const int64_t total_len = (req_slot >= 0) ? (IS_SPARSE ? int64_t(qsa_num_indices) : dense_len) : 0;
    const int64_t sp_tot    = SINGLE_PASS ? 1LL : int64_t(num_splits);
    const int64_t chunk     = (total_len + sp_tot - 1) / sp_tot;
    const int64_t j_start   = int64_t(sp) * chunk;
    const int64_t j_end     = (j_start + chunk < total_len) ? (j_start + chunk) : total_len;

    const int64_t q_off = (int64_t(tok) * q_heads_local + hq) * 256 + tid;
    const float   q_d   = core::bf16_to_f32(q_bf16[q_off]) * kAttnScaleLog2E;

    constexpr float kNegInf = -__builtin_inff();
    float m_max = kNegInf;
    float l_sum = 0.0f;
    float o_d   = 0.0f;

    const uint8_t*  k_u8  = static_cast<const uint8_t*>(k_cache_ptr);
    const uint8_t*  v_u8  = static_cast<const uint8_t*>(v_cache_ptr);
    const uint16_t* k_u16 = static_cast<const uint16_t*>(k_cache_ptr);
    const uint16_t* v_u16 = static_cast<const uint16_t*>(v_cache_ptr);

    for (int64_t j = j_start; j < j_end; ++j) {
        const int64_t pos_kv = IS_SPARSE ? int64_t(topk_row[j]) : j;
        if (pos_kv < 0 || pos_kv > max_pos) continue;
        const int64_t lblk = pos_kv / kKvBlockSize;
        if (lblk >= bt_stride) continue;
        const int32_t pblk = bt_row[lblk];
        if (pblk < 0) continue;

        const int64_t ptok = ((int64_t(pblk) * kv_heads_local + hkv) * kKvBlockSize) + (pos_kv % kKvBlockSize);
        float k_d = 0.0f, v_d = 0.0f;
        if constexpr (KV_NVFP4) {
            k_d = nvfp4_dequant_elem(k_u8 + ptok * kKvNvfp4TokBytes, tid);
            v_d = nvfp4_dequant_elem(v_u8 + ptok * kKvNvfp4TokBytes, tid);
        } else {
            k_d = core::bf16_to_f32(k_u16[ptok * 256 + tid]);
            v_d = core::bf16_to_f32(v_u16[ptok * 256 + tid]);
        }

        const float qk = core::block_sum_f32<256>(q_d * k_d, s_wave);
        // Audit Q8: Softmax NaN guard!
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
        const float g     = core::bf16_to_f32(gate_bf16[q_off]);
        out_bf16[q_off]   = core::f32_to_bf16_rne((o_d * inv_l) * core::safe_sigmoid_f32(g));
    } else {
        const int64_t sp_idx = (int64_t(tok) * q_heads_local + hq) * num_splits + sp;
        split_o[sp_idx * 256 + tid] = o_d;
        if (tid == 0) {
            split_m[sp_idx] = m_max;
            split_l[sp_idx] = l_sum;
        }
    }
}

__global__ void qsa_paged_gqa_stage2_reduce_gated_kernel(
    const float*    __restrict__ split_m,
    const float*    __restrict__ split_l,
    const float*    __restrict__ split_o,
    const uint16_t* __restrict__ gate_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      q_heads_local,
    int32_t                      num_splits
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

    const int64_t out_off = (int64_t(tok) * q_heads_local + hq) * 256 + tid;
    const float   inv_l   = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
    const float   g       = core::bf16_to_f32(gate_bf16[out_off]);
    out_bf16[out_off]     = core::f32_to_bf16_rne((o_d * inv_l) * core::safe_sigmoid_f32(g));
}

// ============================================================================
// 3. Paged QSA Update (Unconditional K-Ring + 4-Token Mean Compress + M-RoPE)
// ============================================================================
__device__ __forceinline__ const uint16_t* qsa_fetch_raw_k_ptr(
    const uint16_t* __restrict__ qk_idx_bf16,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    const uint16_t* __restrict__ ring_req,
    int tok, int req, int64_t p0, int u
) {
    const int t_cand = tok - (3 - u);
    const int64_t target_pos = p0 + u;
    if (t_cand >= 0 && token_to_req_slot[t_cand] == req && positions[t_cand] == target_pos) {
        return qk_idx_bf16 + int64_t(t_cand) * 640 + 512;
    }
    return ring_req + (target_pos & (kQsaRawRingSlots - 1)) * 128;
}

__global__ void qsa_paged_compress_groups_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ k_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint16_t* __restrict__ k_raw_ring,
    uint16_t*       __restrict__ k_comp_paged
) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x); // 0..127
    const int64_t pos = positions[tok];
    if (pos < 0 || (pos & 3) != 3) return;

    const int req = token_to_req_slot[tok];
    if (req < 0) return;

    const int64_t g        = pos >> 2;
    const int64_t blk_idx  = g / kQsaGroupsPerKvBlock;
    const int64_t g_in_blk = g & (kQsaGroupsPerKvBlock - 1);
    if (blk_idx < 0 || blk_idx >= bt_stride) return;

    const int32_t phys_blk = block_table[int64_t(req) * bt_stride + blk_idx];
    if (phys_blk < 0) return;

    __shared__ float s_wave[core::kWavesPerBlock<128>];
    __shared__ float s_k64[64];

    const int64_t p0 = g << 2;
    const uint16_t* ring_req = k_raw_ring + int64_t(req) * kQsaRawRingSlots * 128;

    const uint16_t* r0 = qsa_fetch_raw_k_ptr(qk_idx_bf16, positions, token_to_req_slot, ring_req, tok, req, p0, 0);
    const uint16_t* r1 = qsa_fetch_raw_k_ptr(qk_idx_bf16, positions, token_to_req_slot, ring_req, tok, req, p0, 1);
    const uint16_t* r2 = qsa_fetch_raw_k_ptr(qk_idx_bf16, positions, token_to_req_slot, ring_req, tok, req, p0, 2);
    const uint16_t* r3 = qk_idx_bf16 + int64_t(tok) * 640 + 512;

    float m = 0.25f * (core::bf16_to_f32(r0[tid]) + core::bf16_to_f32(r1[tid]) +
                       core::bf16_to_f32(r2[tid]) + core::bf16_to_f32(r3[tid]));
    m = core::bf16_to_f32(core::f32_to_bf16_rne(m));

    const float sq      = core::block_sum_f32<128>(m * m, s_wave);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + kRmsNormEps);
    const uint16_t bn   = core::f32_to_bf16_rne(m * inv_rms * (1.0f + core::bf16_to_f32(k_norm_w[tid])));

    if (tid < 64) s_k64[tid] = core::bf16_to_f32(bn);
    __syncthreads();

    uint16_t out_u16 = bn;
    if (tid < 64) {
        float c = 1.0f, s = 0.0f;
        load_qsa_k_group_rope64_cs(
            tid, cos_sin, positions, mrope_pos_3d, rope_delta_dev, token_to_req_slot, tok, req, p0, c, s);
        const float xv      = s_k64[tid];
        const float partner = s_k64[tid ^ 32];
        const float rot     = (tid < 32) ? (xv * c - partner * s) : (xv * c + partner * s);
        out_u16 = core::f32_to_bf16_rne(rot);
    }

    uint16_t* dst = k_comp_paged + (int64_t(phys_blk) * kQsaGroupsPerKvBlock + g_in_blk) * 128;
    dst[tid] = out_u16;
}

__global__ void qsa_paged_update_ring_tail_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const int64_t*  __restrict__ positions,
    const int32_t*  __restrict__ token_to_req_slot,
    uint16_t*       __restrict__ k_raw_ring,
    int32_t                      num_tokens
) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x); // 0..127
    const int64_t pos = positions[tok];
    if (pos < 0) return;

    const int req = token_to_req_slot[tok];
    if (req < 0) return;

    if (tok + kQsaRawRingSlots < num_tokens && token_to_req_slot[tok + kQsaRawRingSlots] == req) {
        return;
    }

    const uint16_t* src = qk_idx_bf16 + int64_t(tok) * 640 + 512;
    uint16_t*       dst = k_raw_ring + (int64_t(req) * kQsaRawRingSlots + (pos & (kQsaRawRingSlots - 1))) * 128;
    dst[tid] = src[tid];
}

// ============================================================================
// 4. Portable QSA Paged Select Decode (4-Head Q Norm+M-RoPE + Top-512 Groups)
//    Grid: dim3(num_tokens), Block: dim3(256)
// ============================================================================
__global__ void qsa_paged_select_decode_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    const int32_t*  __restrict__ token_to_req_slot,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    const uint16_t* __restrict__ k_comp_paged,
    int32_t*        __restrict__ out_topk_indices
) {
    const int tok = int(blockIdx.x);
    const int tid = int(threadIdx.x); // 0..255

    const int64_t pos         = positions[tok];
    int64_t       nc          = (pos >= 0) ? ((pos + 1) / 4) : 0;
    const int64_t max_grps_bt = int64_t(bt_stride) * kQsaGroupsPerKvBlock;
    if (nc > max_grps_bt) nc = max_grps_bt;

    int32_t* out_row = out_topk_indices + int64_t(tok) * 2051;
    if (nc <= 512) {
        const int valid_toks = int(nc * 4);
        for (int i = tid; i < 2048; i += 256) out_row[i] = (i < valid_toks) ? i : -1;
        if (tid < 3) {
            const int64_t tail_pos = nc * 4 + tid;
            out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
        }
        return;
    }

    const int req = token_to_req_slot[tok];
    if (req < 0) {
        for (int i = tid; i < 2051; i += 256) out_row[i] = -1;
        return;
    }

    __shared__ float   s_q[4][128];
    __shared__ float   s_wave[core::kWavesPerBlock<256>];
    __shared__ float   s_val[1024];
    __shared__ int32_t s_idx[1024];

    // Prepare 4 heads of normalized + M-RoPE'd Q into s_q[4][128]
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float x = (tid < 128)
            ? core::bf16_to_f32(qk_idx_bf16[int64_t(tok) * 640 + h * 128 + tid])
            : 0.0f;
        const float sq      = core::block_sum_f32<256>(x * x, s_wave);
        const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + kRmsNormEps);
        if (tid < 128) {
            const float bn = core::bf16_to_f32(core::f32_to_bf16_rne(
                x * inv_rms * (1.0f + core::bf16_to_f32(q_norm_w[tid]))));
            s_q[h][tid] = bn;
        }
        __syncthreads();
        if (tid < 64) {
            float c = 1.0f, s = 0.0f;
            load_rope64_cs(tid, cos_sin, positions, mrope_pos_3d, rope_delta_dev, tok, c, s);
            const float xv      = s_q[h][tid];
            const float partner = s_q[h][tid ^ 32];
            const float rot     = (tid < 32) ? (xv * c - partner * s) : (xv * c + partner * s);
            s_val[tid] = core::bf16_to_f32(core::f32_to_bf16_rne(rot));
        }
        __syncthreads();
        if (tid < 64) s_q[h][tid] = s_val[tid];
        __syncthreads();
    }

    constexpr float kNegInf = -__builtin_inff();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        s_val[tid + p * 256] = kNegInf;
        s_idx[tid + p * 256] = -1;
    }
    __syncthreads();

    const int32_t* bt_row = block_table + int64_t(req) * bt_stride;

    // Score compressed groups in tiles of 512 and merge via 1024-element descending bitonic sort
    for (int64_t g_base = 0; g_base < nc; g_base += 512) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int     loc = tid + p * 256;
            const int64_t g   = g_base + loc;
            float   sc = kNegInf;
            int32_t gi = -1;
            if (g < nc) {
                const int64_t blk_idx  = g / kQsaGroupsPerKvBlock;
                const int64_t g_in_blk = g & (kQsaGroupsPerKvBlock - 1);
                const int32_t phys_blk = bt_row[blk_idx];
                if (phys_blk >= 0) {
                    const uint16_t* kg = k_comp_paged + (int64_t(phys_blk) * kQsaGroupsPerKvBlock + g_in_blk) * 128;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    for (int d = 0; d < 128; ++d) {
                        const float kv = core::bf16_to_f32(kg[d]);
                        d0 = fmaf(s_q[0][d], kv, d0);
                        d1 = fmaf(s_q[1][d], kv, d1);
                        d2 = fmaf(s_q[2][d], kv, d2);
                        d3 = fmaf(s_q[3][d], kv, d3);
                    }
                    sc = (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * kInvSqrt128;
                    gi = int32_t(g);
                }
            }
            s_val[512 + loc] = sc;
            s_idx[512 + loc] = gi;
        }
        __syncthreads();
        bitonic_sort_1024_desc(s_val, s_idx, tid);
    }

    // Expand sorted top-512 groups -> 2048 token positions + 3 tail tokens
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int c    = tid + pass * 256;
        const int g    = s_idx[c];
        const int base = (g >= 0) ? (g * 4) : -1;
        out_row[c * 4 + 0] = (g >= 0) ? (base + 0) : -1;
        out_row[c * 4 + 1] = (g >= 0) ? (base + 1) : -1;
        out_row[c * 4 + 2] = (g >= 0) ? (base + 2) : -1;
        out_row[c * 4 + 3] = (g >= 0) ? (base + 3) : -1;
    }
    if (tid < 3) {
        const int64_t tail_pos = nc * 4 + tid;
        out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
    }
}

// ============================================================================
// 5. QSA Prefill Helpers: prepare_q_norm, gather_k_tile, reduce_merge_topk512
// ============================================================================
__global__ void qsa_prepare_q_norm_bf16_kernel(
    const uint16_t* __restrict__ qk_idx_bf16,
    const uint16_t* __restrict__ q_norm_w,
    const float*    __restrict__ cos_sin,
    const int64_t*  __restrict__ positions,
    const int64_t*  __restrict__ mrope_pos_3d,
    const int64_t*  __restrict__ rope_delta_dev,
    uint16_t*       __restrict__ q_idx_norm_bf16
) {
    const int tok = int(blockIdx.x);
    const int h   = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..127

    __shared__ float s_wave[core::kWavesPerBlock<128>];
    __shared__ float s_q64[64];

    const uint16_t* q_src = qk_idx_bf16 + int64_t(tok) * 640 + h * 128;
    const float x         = core::bf16_to_f32(q_src[tid]);
    const float sq        = core::block_sum_f32<128>(x * x, s_wave);
    const float inv_rms   = rsqrtf(sq * (1.0f / 128.0f) + kRmsNormEps);
    const uint16_t bn     = core::f32_to_bf16_rne(x * inv_rms * (1.0f + core::bf16_to_f32(q_norm_w[tid])));

    if (tid < 64) s_q64[tid] = core::bf16_to_f32(bn);
    __syncthreads();

    uint16_t out_u16 = bn;
    if (tid < 64) {
        float c = 1.0f, s = 0.0f;
        load_rope64_cs(tid, cos_sin, positions, mrope_pos_3d, rope_delta_dev, tok, c, s);
        const float xv      = s_q64[tid];
        const float partner = s_q64[tid ^ 32];
        const float rot     = (tid < 32) ? (xv * c - partner * s) : (xv * c + partner * s);
        out_u16 = core::f32_to_bf16_rne(rot);
    }

    q_idx_norm_bf16[(int64_t(tok) * 4 + h) * 128 + tid] = out_u16;
}

__global__ void qsa_gather_k_tile_bf16_kernel(
    const uint16_t* __restrict__ k_comp_paged,
    const int32_t*  __restrict__ block_table,
    int32_t                      bt_stride,
    int32_t                      req_slot,
    int32_t                      g_start,
    uint16_t*       __restrict__ k_tile_bf16
) {
    const int local_g = int(blockIdx.x);
    const int tid     = int(threadIdx.x); // 0..127

    const int64_t g        = int64_t(g_start) + local_g;
    const int64_t blk_idx  = g / kQsaGroupsPerKvBlock;
    const int64_t g_in_blk = g & (kQsaGroupsPerKvBlock - 1);

    int32_t phys_blk = -1;
    if (g >= 0 && blk_idx >= 0 && blk_idx < bt_stride) {
        phys_blk = block_table[int64_t(req_slot) * bt_stride + blk_idx];
    }

    uint16_t* dst = k_tile_bf16 + int64_t(local_g) * 128;
    if (phys_blk >= 0) {
        const uint16_t* src = k_comp_paged + (int64_t(phys_blk) * kQsaGroupsPerKvBlock + g_in_blk) * 128;
        dst[tid] = src[tid];
    } else {
        dst[tid] = 0u;
    }
}

// SEC 9A-safe: 100% uniform barriers, zero hangs across any number of tiles!
__global__ void qsa_reduce_merge_topk512_kernel(
    const float*   __restrict__ scores_4h_f32,
    const int64_t* __restrict__ positions,
    int32_t                     g_start,
    int32_t                     g_count,
    int32_t                     is_first_tile,
    int32_t                     finalize_to_out,
    float*         __restrict__ run_top_val,
    int32_t*       __restrict__ run_top_idx,
    int32_t*       __restrict__ out_topk_indices
) {
    const int t   = int(blockIdx.x);
    const int tid = int(threadIdx.x); // 0..255

    const int64_t pos          = positions[t];
    const int64_t num_complete = (pos >= 0) ? ((pos + 1) / 4) : 0;

    if (num_complete <= 512) {
        if (finalize_to_out != 0 && out_topk_indices != nullptr) {
            int32_t* out_row     = out_topk_indices + int64_t(t) * 2051;
            const int valid_toks = int(num_complete * 4);
            for (int i = tid; i < 2048; i += 256) out_row[i] = (i < valid_toks) ? i : -1;
            if (tid < 3) {
                const int64_t tail_pos = num_complete * 4 + tid;
                out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
            }
        }
        return;
    }

    int64_t valid_end = num_complete - int64_t(g_start);
    if (valid_end > g_count) valid_end = g_count;
    if (valid_end < 0) valid_end = 0;

    if (valid_end == 0 && is_first_tile == 0 && finalize_to_out == 0) return;

    constexpr float kNegInf = -__builtin_inff();

    __shared__ float   s_val[1024];
    __shared__ int32_t s_idx[1024];

    float*   run_v = run_top_val + int64_t(t) * 512;
    int32_t* run_i = run_top_idx + int64_t(t) * 512;

    if (is_first_tile != 0) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            s_val[tid + p * 256] = kNegInf;
            s_idx[tid + p * 256] = -1;
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            s_val[tid + p * 256] = run_v[tid + p * 256];
            s_idx[tid + p * 256] = run_i[tid + p * 256];
        }
    }
    __syncthreads();

    const float* s0 = scores_4h_f32 + (int64_t(t) * 4 + 0) * g_count;
    const float* s1 = s0 + g_count;
    const float* s2 = s1 + g_count;
    const float* s3 = s2 + g_count;
    const int32_t ve32 = int32_t(valid_end);

    for (int32_t g_base = 0; g_base < ve32; g_base += 512) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int     loc = tid + p * 256;
            const int32_t g   = g_base + loc;
            if (g < ve32) {
                const float sc = (fmaxf(0.0f, s0[g]) + fmaxf(0.0f, s1[g]) +
                                  fmaxf(0.0f, s2[g]) + fmaxf(0.0f, s3[g])) * kInvSqrt128;
                s_val[512 + loc] = sc;
                s_idx[512 + loc] = g_start + g;
            } else {
                s_val[512 + loc] = kNegInf;
                s_idx[512 + loc] = -1;
            }
        }
        __syncthreads();
        bitonic_sort_1024_desc(s_val, s_idx, tid);
    }

    if (finalize_to_out != 0 && out_topk_indices != nullptr) {
        int32_t* out_row = out_topk_indices + int64_t(t) * 2051;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int c    = tid + pass * 256;
            const int g    = s_idx[c];
            const int base = (g >= 0) ? (g * 4) : -1;
            out_row[c * 4 + 0] = (g >= 0) ? (base + 0) : -1;
            out_row[c * 4 + 1] = (g >= 0) ? (base + 1) : -1;
            out_row[c * 4 + 2] = (g >= 0) ? (base + 2) : -1;
            out_row[c * 4 + 3] = (g >= 0) ? (base + 3) : -1;
        }
        if (tid < 3) {
            const int64_t tail_pos = num_complete * 4 + tid;
            out_row[2048 + tid] = (tail_pos <= pos) ? int32_t(tail_pos) : -1;
        }
    } else {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            run_v[tid + p * 256] = s_val[tid + p * 256];
            run_i[tid + p * 256] = s_idx[tid + p * 256];
        }
    }
}

} // namespace detail_qsa

void sybila_qsa_qkv_norm_rope_kv_insert(
    const void*    qkv_bf16,
    int32_t        qkv_rows,
    const void*    q_norm_w,
    const void*    k_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,
    const int64_t* rope_delta_dev,
    const int64_t* kv_slots,
    void*          k_cache,
    void*          v_cache,
    void*          q_out_bf16,
    void*          gate_out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        kv_nvfp4,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local < 0 || kv_heads_local < 0 ||
        (q_heads_local + 2 * kv_heads_local) <= 0) return;

    const dim3 grid(static_cast<unsigned>(num_tokens),
                    static_cast<unsigned>(q_heads_local + 2 * kv_heads_local));
    if (kv_nvfp4) {
        detail_qsa::qsa_qkv_norm_rope_kv_insert_kernel<true><<<grid, dim3(256u), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qkv_bf16), qkv_rows,
            reinterpret_cast<const uint16_t*>(q_norm_w), reinterpret_cast<const uint16_t*>(k_norm_w),
            cos_sin, positions, mrope_pos_3d, rope_delta_dev, kv_slots,
            k_cache, v_cache,
            reinterpret_cast<uint16_t*>(q_out_bf16), reinterpret_cast<uint16_t*>(gate_out_bf16),
            q_heads_local, kv_heads_local);
    } else {
        detail_qsa::qsa_qkv_norm_rope_kv_insert_kernel<false><<<grid, dim3(256u), 0, stream>>>(
            reinterpret_cast<const uint16_t*>(qkv_bf16), qkv_rows,
            reinterpret_cast<const uint16_t*>(q_norm_w), reinterpret_cast<const uint16_t*>(k_norm_w),
            cos_sin, positions, mrope_pos_3d, rope_delta_dev, kv_slots,
            k_cache, v_cache,
            reinterpret_cast<uint16_t*>(q_out_bf16), reinterpret_cast<uint16_t*>(gate_out_bf16),
            q_heads_local, kv_heads_local);
    }
}

void sybila_qsa_paged_gqa_gated(
    const void*    q_bf16,
    const void*    gate_bf16,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* qsa_topk_indices,
    int32_t        qsa_num_indices,
    float*         split_m,
    float*         split_l,
    float*         split_o,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        num_splits,
    int32_t        kv_nvfp4,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || q_heads_local <= 0 || kv_heads_local <= 0 || bt_stride <= 0) return;
    if (q_bf16 == nullptr || gate_bf16 == nullptr || k_cache == nullptr || v_cache == nullptr ||
        block_table == nullptr || token_to_req_slot == nullptr || positions == nullptr ||
        out_bf16 == nullptr) return;

    int32_t splits = (num_splits > 1 && split_m != nullptr && split_l != nullptr && split_o != nullptr)
        ? num_splits : 1;
    if (splits > 65535) splits = 65535;
    const bool is_sparse = (qsa_topk_indices != nullptr && qsa_num_indices > 0);

    const auto* q16    = reinterpret_cast<const uint16_t*>(q_bf16);
    const auto* gate16 = reinterpret_cast<const uint16_t*>(gate_bf16);
    auto*       out16  = reinterpret_cast<uint16_t*>(out_bf16);
    const dim3  grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local), static_cast<unsigned>(splits));

    #define LAUNCH_QSA_GQA(SP, IS_S, NV4) \
        detail_qsa::qsa_paged_gqa_kernel<SP, IS_S, NV4><<<grid, dim3(256u), 0, stream>>>( \
            q16, gate16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions, \
            IS_S ? qsa_topk_indices : nullptr, IS_S ? qsa_num_indices : 0, \
            split_m, split_l, split_o, out16, q_heads_local, kv_heads_local, splits)

    if (splits == 1) {
        if (kv_nvfp4) { if (is_sparse) LAUNCH_QSA_GQA(true, true, true);  else LAUNCH_QSA_GQA(true, false, true); }
        else          { if (is_sparse) LAUNCH_QSA_GQA(true, true, false); else LAUNCH_QSA_GQA(true, false, false); }
    } else {
        if (kv_nvfp4) { if (is_sparse) LAUNCH_QSA_GQA(false, true, true);  else LAUNCH_QSA_GQA(false, false, true); }
        else          { if (is_sparse) LAUNCH_QSA_GQA(false, true, false); else LAUNCH_QSA_GQA(false, false, false); }
        detail_qsa::qsa_paged_gqa_stage2_reduce_gated_kernel
            <<<dim3(static_cast<unsigned>(num_tokens), static_cast<unsigned>(q_heads_local)), dim3(256u), 0, stream>>>(
                split_m, split_l, split_o, gate16, out16, q_heads_local, splits);
    }
    #undef LAUNCH_QSA_GQA
}

void sybila_qsa_paged_gqa_prefill_gated(
    const void*    q_bf16,
    const void*    gate_bf16,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    int32_t        bt_stride,
    const int32_t* token_to_req_slot,
    const int64_t* positions,
    const int32_t* qsa_topk_indices,
    int32_t        qsa_num_indices,
    void*          out_bf16,
    int32_t        num_tokens,
    int32_t        q_heads_local,
    int32_t        kv_heads_local,
    int32_t        kv_nvfp4,
    hipStream_t    stream
) {
    sybila::kernels::generic::sybila_qsa_paged_gqa_gated(
        q_bf16, gate_bf16, k_cache, v_cache, block_table, bt_stride, token_to_req_slot, positions,
        qsa_topk_indices, qsa_num_indices, nullptr, nullptr, nullptr, out_bf16,
        num_tokens, q_heads_local, kv_heads_local, 1, kv_nvfp4, stream);
}

void sybila_qsa_paged_update(
    const void*    qk_idx_bf16,
    const void*    k_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,
    const int64_t* rope_delta_dev,
    const int32_t* token_to_req_slot,
    const int32_t* block_table,
    int32_t        bt_stride,
    void*          k_raw_ring,
    void*          k_comp_paged,
    int32_t        num_tokens,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || bt_stride <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_tokens));
    detail_qsa::qsa_paged_compress_groups_kernel<<<grid, dim3(128u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qk_idx_bf16),
        reinterpret_cast<const uint16_t*>(k_norm_w),
        cos_sin, positions, mrope_pos_3d, rope_delta_dev,
        token_to_req_slot, block_table, bt_stride,
        reinterpret_cast<const uint16_t*>(k_raw_ring),
        reinterpret_cast<uint16_t*>(k_comp_paged));
    detail_qsa::qsa_paged_update_ring_tail_kernel<<<grid, dim3(128u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qk_idx_bf16),
        positions, token_to_req_slot,
        reinterpret_cast<uint16_t*>(k_raw_ring),
        num_tokens);
}

void sybila_qsa_paged_select_decode(
    const void*    qk_idx_bf16,
    const void*    q_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,
    const int64_t* rope_delta_dev,
    const int32_t* token_to_req_slot,
    const int32_t* block_table,
    int32_t        bt_stride,
    const void*    k_comp_paged,
    int32_t*       out_topk_indices,
    void*          split_scratch,
    int32_t        num_tokens,
    hipStream_t    stream
) {
    (void)split_scratch;
    if (num_tokens <= 0 || bt_stride <= 0 || out_topk_indices == nullptr) return;
    detail_qsa::qsa_paged_select_decode_kernel<<<dim3(static_cast<unsigned>(num_tokens)), dim3(256u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qk_idx_bf16),
        reinterpret_cast<const uint16_t*>(q_norm_w),
        cos_sin, positions, mrope_pos_3d, rope_delta_dev,
        token_to_req_slot, block_table, bt_stride,
        reinterpret_cast<const uint16_t*>(k_comp_paged),
        out_topk_indices);
}

void sybila_qsa_prepare_q_norm_bf16(
    const void*    qk_idx_bf16,
    const void*    q_norm_w,
    const float*   cos_sin,
    const int64_t* positions,
    const int64_t* mrope_pos_3d,
    const int64_t* rope_delta_dev,
    void*          q_idx_norm_bf16,
    int32_t        num_tokens,
    hipStream_t    stream
) {
    if (num_tokens <= 0) return;
    detail_qsa::qsa_prepare_q_norm_bf16_kernel<<<dim3(static_cast<unsigned>(num_tokens), 4u), dim3(128u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qk_idx_bf16),
        reinterpret_cast<const uint16_t*>(q_norm_w),
        cos_sin, positions, mrope_pos_3d, rope_delta_dev,
        reinterpret_cast<uint16_t*>(q_idx_norm_bf16));
}

void sybila_qsa_gather_k_tile_bf16(
    const void*    k_comp_paged,
    const int32_t* block_table,
    int32_t        bt_stride,
    int32_t        req_slot,
    int32_t        g_start,
    int32_t        g_count,
    void*          k_tile_bf16,
    hipStream_t    stream
) {
    if (g_count <= 0 || bt_stride <= 0 || req_slot < 0) return;
    detail_qsa::qsa_gather_k_tile_bf16_kernel<<<dim3(static_cast<unsigned>(g_count)), dim3(128u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(k_comp_paged),
        block_table, bt_stride, req_slot, g_start,
        reinterpret_cast<uint16_t*>(k_tile_bf16));
}

void sybila_qsa_reduce_merge_topk512(
    const float*   scores_4h_f32,
    const int64_t* positions,
    int32_t        T_tile,
    int32_t        g_start,
    int32_t        g_count,
    int32_t        is_first_tile,
    int32_t        finalize_to_out,
    float*         run_top_val,
    int32_t*       run_top_idx,
    int32_t*       out_topk_indices,
    hipStream_t    stream
) {
    if (T_tile <= 0 || g_count < 0) return;
    detail_qsa::qsa_reduce_merge_topk512_kernel<<<dim3(static_cast<unsigned>(T_tile)), dim3(256u), 0, stream>>>(
        scores_4h_f32, positions, g_start, g_count,
        is_first_tile, finalize_to_out,
        run_top_val, run_top_idx, out_topk_indices);
}

} // namespace sybila::kernels::generic
