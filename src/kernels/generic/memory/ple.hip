// ============================================================================
// sybila_core: 100% Portable Pure-HIP Generic Qwen4 128-Shard FP8 PLE N-gram
// Targets: CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), RDNA3/4 (gfx11/12)
// Wave32 + Wave64 safe, STRICT IEEE-754 RNE (NO -ffast-math, NO FTZ),
// ZERO inline ASM, ZERO MFMA intrinsics, ZERO hardcoded Wave64!
//
// Exports (2 ops in namespace sybila::kernels::generic):
//   - sybila_ple_hash_and_gather
//   - sybila_ple_gate_conv_add_norm
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"

#include <cmath>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila_gen_ple {

namespace core = sybila::kernels::core;

constexpr int32_t kQwen4EosTokenId = 248044; // <|endoftext|> used by PLE _shift_right_ignore_eos

__device__ __forceinline__ int64_t compute_ple_row_id(
    int32_t w0, int32_t w1, int32_t w2,
    int32_t head,
    const int64_t* __restrict__ mult,
    const int64_t* __restrict__ vocab_sizes,
    const int64_t* __restrict__ offsets
) {
    const int64_t s0 = int64_t(w2);
    const int64_t s1 = int64_t(w1);
    const int64_t s2 = int64_t((w1 == kQwen4EosTokenId || w0 == kQwen4EosTokenId) ? kQwen4EosTokenId : w0);

    const uint64_t mix2_u = (static_cast<uint64_t>(s0) * static_cast<uint64_t>(mult[0])) ^
                            (static_cast<uint64_t>(s1) * static_cast<uint64_t>(mult[1]));
    const int64_t mix = (head < 8)
        ? static_cast<int64_t>(mix2_u)
        : static_cast<int64_t>(mix2_u ^ (static_cast<uint64_t>(s2) * static_cast<uint64_t>(mult[2])));

    const int64_t vs = vocab_sizes[head];
    if (vs <= 0) return offsets[head];
    int64_t rem = mix % vs;
    if (rem < 0) rem += vs;
    return rem + offsets[head];
}

// Coalesced 128-byte row gather across 64 threads (2 FP8 bytes -> 1 BF16x2 u32 per thread).
// 100% Wave32 + Wave64 portable (zero cross-lane shuffles required!).
__device__ __forceinline__ void gather_head_128_portable(
    const SybilaPleTablePtrs& tbl,
    int64_t row_id,
    uint32_t* __restrict__ out_u32_head,
    int tid
) {
    if (tbl.rows_per_rank <= 0 || tbl.tp_size <= 0) {
        out_u32_head[tid] = 0u;
        return;
    }
    int64_t owner     = row_id / tbl.rows_per_rank;
    int64_t local_row = row_id - owner * tbl.rows_per_rank;
    if (owner < 0) {
        owner = 0;
        local_row = 0;
    } else if (owner >= int64_t(tbl.tp_size)) {
        owner = int64_t(tbl.tp_size - 1);
        local_row = tbl.rows_per_rank - 1;
    }
    const uint8_t* src_row = tbl.rank_fp8[owner] + local_row * 128;
    const float f0 = core::fp8_e4m3fn_to_f32(src_row[tid * 2 + 0]) * tbl.weight_scale;
    const float f1 = core::fp8_e4m3fn_to_f32(src_row[tid * 2 + 1]) * tbl.weight_scale;
    out_u32_head[tid] = core::f32x2_to_bf16x2_rne(f0, f1);
}

// ============================================================================
// 1. PLE Hash + Direct UVA FP8 Gather (Uniform Decode/Verify & Varlen Prefill)
// ============================================================================

__global__ __launch_bounds__(64)
void ple_hash_gather_uniform_kernel(
    SybilaPleTablePtrs tbl,
    const int32_t* __restrict__ input_ids,
    const int32_t* __restrict__ req_slots,
    int32_t        qlen_uniform,
    int32_t        state_pool_slots,
    int32_t*       __restrict__ ngram_ctx_pool,
    const int32_t* __restrict__ committed_slot,
    int32_t        prefill_mode,
    uint32_t*      __restrict__ out_ple_u32
) {
    const int t    = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int tid  = int(threadIdx.x);

    const int r = t / qlen_uniform;
    const int j = t - r * qlen_uniform;
    const int tok_start = r * qlen_uniform;
    const int32_t req_slot = req_slots[r];
    if (req_slot < 0) {
        out_ple_u32[int64_t(t) * 1024 + head * 64 + tid] = 0u;
        return;
    }

    int32_t prev2 = kQwen4EosTokenId;
    int32_t prev1 = kQwen4EosTokenId;
    int32_t base  = 0;
    if (prefill_mode != 1) {
        base = committed_slot[req_slot] % state_pool_slots;
        if (base < 0) base += state_pool_slots;
        const int64_t ctx_off = (int64_t(req_slot) * int64_t(state_pool_slots) + base) * 2;
        prev2 = ngram_ctx_pool[ctx_off + 0];
        prev1 = ngram_ctx_pool[ctx_off + 1];
    }

    const int32_t w2 = input_ids[t];
    const int32_t w1 = (j >= 1) ? input_ids[t - 1] : prev1;
    const int32_t w0 = (j >= 2) ? input_ids[t - 2] : ((j == 1) ? prev1 : prev2);

    const int64_t row_id = compute_ple_row_id(w0, w1, w2, head, tbl.multipliers, tbl.vocab_sizes, tbl.offsets);
    gather_head_128_portable(tbl, row_id, out_ple_u32 + int64_t(t) * 1024 + head * 64, tid);

    if (head == 0 && tid == 0) {
        if (prefill_mode != 0) {
            if (j == qlen_uniform - 1) {
                const int32_t dst_slot = (prefill_mode == 1 || state_pool_slots < 2) ? 0 : ((base == 0) ? 1 : 0);
                const int64_t dst_off  = (int64_t(req_slot) * int64_t(state_pool_slots) + dst_slot) * 2;
                ngram_ctx_pool[dst_off + 0] = (qlen_uniform >= 2) ? input_ids[tok_start + qlen_uniform - 2] : prev1;
                ngram_ctx_pool[dst_off + 1] = input_ids[tok_start + qlen_uniform - 1];
            }
        } else {
            const int32_t dst_slot = (base + 1 + j) % state_pool_slots;
            const int64_t dst_off  = (int64_t(req_slot) * int64_t(state_pool_slots) + dst_slot) * 2;
            ngram_ctx_pool[dst_off + 0] = w1;
            ngram_ctx_pool[dst_off + 1] = w2;
        }
    }
}

__global__ __launch_bounds__(64)
void ple_hash_gather_varlen_kernel(
    SybilaPleTablePtrs tbl,
    const int32_t* __restrict__ input_ids,
    const int32_t* __restrict__ req_slots,
    const int32_t* __restrict__ q_start_loc,
    int32_t        state_pool_slots,
    int32_t*       __restrict__ ngram_ctx_pool,
    const int32_t* __restrict__ committed_slot,
    int32_t        prefill_mode,
    uint32_t*      __restrict__ out_ple_u32
) {
    const int r      = int(blockIdx.x);
    const int head   = int(blockIdx.y);
    const int worker = int(blockIdx.z);
    const int nwork  = int(gridDim.z);
    const int tid    = int(threadIdx.x);

    const int32_t tok_start = q_start_loc[r];
    const int32_t tok_end   = q_start_loc[r + 1];
    const int32_t L         = tok_end - tok_start;
    const int32_t req_slot  = req_slots[r];
    if (req_slot < 0 || tok_start < 0) return;

    int32_t prev2 = kQwen4EosTokenId;
    int32_t prev1 = kQwen4EosTokenId;
    int32_t base  = 0;
    if (prefill_mode != 1) {
        base = committed_slot[req_slot] % state_pool_slots;
        if (base < 0) base += state_pool_slots;
        const int64_t ctx_off = (int64_t(req_slot) * int64_t(state_pool_slots) + base) * 2;
        prev2 = ngram_ctx_pool[ctx_off + 0];
        prev1 = ngram_ctx_pool[ctx_off + 1];
    }

    if (L <= 0) {
        if (prefill_mode == 1 && head == 0 && worker == 0 && tid == 0) {
            const int64_t dst_off = (int64_t(req_slot) * int64_t(state_pool_slots) + 0) * 2;
            ngram_ctx_pool[dst_off + 0] = kQwen4EosTokenId;
            ngram_ctx_pool[dst_off + 1] = kQwen4EosTokenId;
        }
        return;
    }

    for (int32_t j = worker; j < L; j += nwork) {
        const int32_t t  = tok_start + j;
        const int32_t w2 = input_ids[t];
        const int32_t w1 = (j >= 1) ? input_ids[t - 1] : prev1;
        const int32_t w0 = (j >= 2) ? input_ids[t - 2] : ((j == 1) ? prev1 : prev2);

        const int64_t row_id = compute_ple_row_id(w0, w1, w2, head, tbl.multipliers, tbl.vocab_sizes, tbl.offsets);
        gather_head_128_portable(tbl, row_id, out_ple_u32 + int64_t(t) * 1024 + head * 64, tid);

        if (prefill_mode == 0 && head == 0 && tid == 0) {
            const int32_t dst_slot = (base + 1 + j) % state_pool_slots;
            const int64_t dst_off  = (int64_t(req_slot) * int64_t(state_pool_slots) + dst_slot) * 2;
            ngram_ctx_pool[dst_off + 0] = w1;
            ngram_ctx_pool[dst_off + 1] = w2;
        }
    }

    if (prefill_mode != 0 && head == 0 && worker == 0 && tid == 0) {
        const int32_t dst_slot = (prefill_mode == 1 || state_pool_slots < 2) ? 0 : ((base == 0) ? 1 : 0);
        const int64_t dst_off  = (int64_t(req_slot) * int64_t(state_pool_slots) + dst_slot) * 2;
        ngram_ctx_pool[dst_off + 0] = (L >= 2) ? input_ids[tok_start + L - 2] : prev1;
        ngram_ctx_pool[dst_off + 1] = input_ids[tok_start + L - 1];
    }
}

// ============================================================================
// 2. Fused PLE Gate + Dilated Causal Conv1d (k=4, d=3, state_len=9, SiLU)
//    + Residual Add to h + Optional Next L1 Grouped Gemma RMSNorm
//    Grid: dim3(num_reqs, 4), Block: dim3(256)
// ============================================================================
__global__ __launch_bounds__(256, 2)
void ple_gate_conv_add_norm_kernel(
    const uint16_t* __restrict__ kv_proj_bf16,
    const uint16_t* __restrict__ h_in_bf16,
    const uint16_t* __restrict__ norm_key_w,
    const uint16_t* __restrict__ norm_query_w,
    const uint16_t* __restrict__ norm_conv_w,
    const uint16_t* __restrict__ conv1d_w,
    const int32_t*  __restrict__ req_slots,
    const int32_t*  __restrict__ q_start_loc,
    int32_t                      qlen_uniform,
    int32_t                      state_pool_slots,
    uint16_t*       __restrict__ ple_conv_pool,
    const int32_t*  __restrict__ committed_slot,
    int32_t                      prefill_mode,
    uint16_t*       __restrict__ h_out_bf16,
    const uint16_t* __restrict__ l1_hc_norm_w,
    uint16_t*       __restrict__ h_norm_out_bf16
) {
    constexpr float kInvSqrt2048 = 0.02209708691207961f;
    constexpr int   kWaves       = core::kWavesPerBlock<256>;

    __shared__ float s_wave0[kWaves];
    __shared__ float s_wave1[kWaves];

    const int r    = int(blockIdx.x); // request 0..B-1
    const int s    = int(blockIdx.y); // stream 0..3
    const int tid  = int(threadIdx.x);
    const int wave = tid >> core::kWarpShift;
    const int lane = tid & core::kWarpMask;

    const int d_base = tid * 8;
    const int c_base = s * 2048 + d_base;
    const int32_t req_slot = req_slots[r];
    const bool do_l1_norm = (l1_hc_norm_w != nullptr && h_norm_out_bf16 != nullptr);

    const int32_t tok_start = (q_start_loc != nullptr) ? q_start_loc[r] : (r * qlen_uniform);
    const int32_t L = (q_start_loc != nullptr) ? (q_start_loc[r + 1] - tok_start) : qlen_uniform;
    if (req_slot < 0 || tok_start < 0) return;
    if (L <= 0 && prefill_mode == 2) return;

    const uint4 w_nk_u4 = reinterpret_cast<const uint4*>(norm_key_w + c_base)[0];
    const uint4 w_nq_u4 = reinterpret_cast<const uint4*>(norm_query_w + c_base)[0];
    const uint4 w_nc_u4 = reinterpret_cast<const uint4*>(norm_conv_w + c_base)[0];
    const uint4 w_l1_u4 = do_l1_norm ? reinterpret_cast<const uint4*>(l1_hc_norm_w + c_base)[0]
                                     : make_uint4(0u, 0u, 0u, 0u);

    const uint16_t* w_nk_h = reinterpret_cast<const uint16_t*>(&w_nk_u4);
    const uint16_t* w_nq_h = reinterpret_cast<const uint16_t*>(&w_nq_u4);
    const uint16_t* w_nc_h = reinterpret_cast<const uint16_t*>(&w_nc_u4);
    const uint16_t* w_l1_h = reinterpret_cast<const uint16_t*>(&w_l1_u4);

    uint32_t cw[4][4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint2 c0 = reinterpret_cast<const uint2*>(conv1d_w + int64_t(c_base + p * 2 + 0) * 4)[0];
        const uint2 c1 = reinterpret_cast<const uint2*>(conv1d_w + int64_t(c_base + p * 2 + 1) * 4)[0];
        const uint16_t* a = reinterpret_cast<const uint16_t*>(&c0);
        const uint16_t* b = reinterpret_cast<const uint16_t*>(&c1);
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            cw[p][tap] = uint32_t(a[tap]) | (uint32_t(b[tap]) << 16);
        }
    }

    uint32_t st[4][9];
    int32_t base = 0;
    if (prefill_mode == 1) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            #pragma unroll
            for (int k = 0; k < 9; ++k) st[p][k] = 0u;
        }
    } else {
        base = committed_slot[req_slot] % state_pool_slots;
        if (base < 0) base += state_pool_slots;
        const int64_t pool_base = (int64_t(req_slot) * int64_t(state_pool_slots) + base) * 8192;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint16_t* s0 = ple_conv_pool + (pool_base + c_base + p * 2 + 0) * 9;
            const uint16_t* s1 = ple_conv_pool + (pool_base + c_base + p * 2 + 1) * 9;
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                st[p][k] = uint32_t(s0[k]) | (uint32_t(s1[k]) << 16);
            }
        }
    }

    for (int32_t j = 0; j < L; ++j) {
        const int32_t t = tok_start + j;

        const uint4 key_u4 = reinterpret_cast<const uint4*>(kv_proj_bf16 + int64_t(t) * 10240 + c_base)[0];
        const uint4 val_u4 = reinterpret_cast<const uint4*>(kv_proj_bf16 + int64_t(t) * 10240 + 8192 + d_base)[0];
        const uint4 hin_u4 = reinterpret_cast<const uint4*>(h_in_bf16 + int64_t(t) * 8192 + c_base)[0];

        const uint16_t* kh  = reinterpret_cast<const uint16_t*>(&key_u4);
        const uint16_t* vh  = reinterpret_cast<const uint16_t*>(&val_u4);
        const uint16_t* hih = reinterpret_cast<const uint16_t*>(&hin_u4);

        float kf[8], vf[8], hif[8];
        float sq_k = 0.0f;
        float sq_q = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            kf[i]  = core::bf16_to_f32(kh[i]);
            vf[i]  = core::bf16_to_f32(vh[i]);
            hif[i] = core::bf16_to_f32(hih[i]);
            sq_k += kf[i] * kf[i];
            sq_q += hif[i] * hif[i];
        }

        const float wk = core::warp_sum_f32(sq_k);
        const float wq = core::warp_sum_f32(sq_q);
        if (lane == 0) {
            s_wave0[wave] = wk;
            s_wave1[wave] = wq;
        }
        __syncthreads();
        float tot_sq_k = 0.0f;
        float tot_sq_q = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWaves; ++w) {
            tot_sq_k += s_wave0[w];
            tot_sq_q += s_wave1[w];
        }
        __syncthreads();
        const float inv_k = rsqrtf(tot_sq_k * (1.0f / 2048.0f) + 1.0e-6f);
        const float inv_q = rsqrtf(tot_sq_q * (1.0f / 2048.0f) + 1.0e-6f);

        float local_dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float kn = core::bf16_to_f32(core::f32_to_bf16_rne((kf[i] * inv_k) * (1.0f + core::bf16_to_f32(w_nk_h[i]))));
            const float qn = core::bf16_to_f32(core::f32_to_bf16_rne((hif[i] * inv_q) * (1.0f + core::bf16_to_f32(w_nq_h[i]))));
            local_dot += kn * qn;
        }
        const float tot_dot = core::block_sum_f32<256>(local_dot, s_wave0);
        const float dot     = tot_dot * kInvSqrt2048;
        const float sgn     = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        const float gate    = sqrtf(fmaxf(fabsf(dot), 1.0e-6f)) * sgn;
        const float sig_g   = core::safe_sigmoid_f32(gate);

        float gv[8];
        float sq_gv = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            gv[i] = core::bf16_to_f32(core::f32_to_bf16_rne(sig_g * vf[i]));
            sq_gv += gv[i] * gv[i];
        }
        const float inv_gv = rsqrtf(core::block_sum_f32<256>(sq_gv, s_wave0) * (1.0f / 2048.0f) + 1.0e-6f);

        uint16_t gvn_b[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            gvn_b[i] = core::f32_to_bf16_rne((gv[i] * inv_gv) * (1.0f + core::bf16_to_f32(w_nc_h[i])));
        }

        float conv_act[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t x9 = st[p][0];
            const uint32_t x6 = st[p][3];
            const uint32_t x3 = st[p][6];
            const uint16_t b0 = gvn_b[p * 2 + 0];
            const uint16_t b1 = gvn_b[p * 2 + 1];

            const float c0 =
                core::bf16_to_f32(cw[p][0] & 0xFFFFu) * core::bf16_to_f32(x9 & 0xFFFFu) +
                core::bf16_to_f32(cw[p][1] & 0xFFFFu) * core::bf16_to_f32(x6 & 0xFFFFu) +
                core::bf16_to_f32(cw[p][2] & 0xFFFFu) * core::bf16_to_f32(x3 & 0xFFFFu) +
                core::bf16_to_f32(cw[p][3] & 0xFFFFu) * core::bf16_to_f32(b0);
            const float c1 =
                core::bf16_to_f32(cw[p][0] >> 16) * core::bf16_to_f32(x9 >> 16) +
                core::bf16_to_f32(cw[p][1] >> 16) * core::bf16_to_f32(x6 >> 16) +
                core::bf16_to_f32(cw[p][2] >> 16) * core::bf16_to_f32(x3 >> 16) +
                core::bf16_to_f32(cw[p][3] >> 16) * core::bf16_to_f32(b1);

            conv_act[p * 2 + 0] = core::safe_silu_f32(c0);
            conv_act[p * 2 + 1] = core::safe_silu_f32(c1);

            #pragma unroll
            for (int k = 0; k < 8; ++k) st[p][k] = st[p][k + 1];
            st[p][8] = uint32_t(b0) | (uint32_t(b1) << 16);
        }

        if (prefill_mode == 0) {
            const int32_t dst_slot  = (base + 1 + j) % state_pool_slots;
            const int64_t pool_base = (int64_t(req_slot) * int64_t(state_pool_slots) + dst_slot) * 8192;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint16_t* d0 = ple_conv_pool + (pool_base + c_base + p * 2 + 0) * 9;
                uint16_t* d1 = ple_conv_pool + (pool_base + c_base + p * 2 + 1) * 9;
                #pragma unroll
                for (int k = 0; k < 9; ++k) {
                    d0[k] = static_cast<uint16_t>(st[p][k] & 0xFFFFu);
                    d1[k] = static_cast<uint16_t>(st[p][k] >> 16);
                }
            }
        }

        uint16_t hout_b[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            hout_b[i] = core::f32_to_bf16_rne(hif[i] + gv[i] + conv_act[i]);
        }
        uint4 hout_u4;
        hout_u4.x = uint32_t(hout_b[0]) | (uint32_t(hout_b[1]) << 16);
        hout_u4.y = uint32_t(hout_b[2]) | (uint32_t(hout_b[3]) << 16);
        hout_u4.z = uint32_t(hout_b[4]) | (uint32_t(hout_b[5]) << 16);
        hout_u4.w = uint32_t(hout_b[6]) | (uint32_t(hout_b[7]) << 16);
        reinterpret_cast<uint4*>(h_out_bf16 + int64_t(t) * 8192 + c_base)[0] = hout_u4;

        if (do_l1_norm) {
            float hf[8];
            float sq_h = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                hf[i] = core::bf16_to_f32(hout_b[i]);
                sq_h += hf[i] * hf[i];
            }
            const float inv_h = rsqrtf(core::block_sum_f32<256>(sq_h, s_wave0) * (1.0f / 2048.0f) + 1.0e-6f);
            uint4 hn_u4;
            hn_u4.x = core::f32x2_to_bf16x2_rne((hf[0] * inv_h) * (1.0f + core::bf16_to_f32(w_l1_h[0])),
                                                (hf[1] * inv_h) * (1.0f + core::bf16_to_f32(w_l1_h[1])));
            hn_u4.y = core::f32x2_to_bf16x2_rne((hf[2] * inv_h) * (1.0f + core::bf16_to_f32(w_l1_h[2])),
                                                (hf[3] * inv_h) * (1.0f + core::bf16_to_f32(w_l1_h[3])));
            hn_u4.z = core::f32x2_to_bf16x2_rne((hf[4] * inv_h) * (1.0f + core::bf16_to_f32(w_l1_h[4])),
                                                (hf[5] * inv_h) * (1.0f + core::bf16_to_f32(w_l1_h[5])));
            hn_u4.w = core::f32x2_to_bf16x2_rne((hf[6] * inv_h) * (1.0f + core::bf16_to_f32(w_l1_h[6])),
                                                (hf[7] * inv_h) * (1.0f + core::bf16_to_f32(w_l1_h[7])));
            reinterpret_cast<uint4*>(h_norm_out_bf16 + int64_t(t) * 8192 + c_base)[0] = hn_u4;
        }
    }

    if (prefill_mode != 0) {
        const int32_t dst_slot  = (prefill_mode == 1 || state_pool_slots < 2) ? 0 : ((base == 0) ? 1 : 0);
        const int64_t pool_base = (int64_t(req_slot) * int64_t(state_pool_slots) + dst_slot) * 8192;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint16_t* d0 = ple_conv_pool + (pool_base + c_base + p * 2 + 0) * 9;
            uint16_t* d1 = ple_conv_pool + (pool_base + c_base + p * 2 + 1) * 9;
            #pragma unroll
            for (int k = 0; k < 9; ++k) {
                d0[k] = static_cast<uint16_t>(st[p][k] & 0xFFFFu);
                d1[k] = static_cast<uint16_t>(st[p][k] >> 16);
            }
        }
    }

    core::device_fence();
}

} // namespace sybila_gen_ple

namespace sybila::kernels::generic {

void sybila_ple_hash_and_gather(
    const SybilaPleTablePtrs* tbl,
    const int32_t*            input_ids,
    const int32_t*            req_slots,
    const int32_t*            q_start_loc,
    int32_t                   num_reqs,
    int32_t                   qlen_uniform,
    int32_t                   state_pool_slots,
    int32_t*                  ngram_ctx_pool,
    const int32_t*            committed_slot,
    int32_t                   prefill_mode,
    void*                     out_ple_emb_bf16,
    hipStream_t               stream
) {
    if (tbl == nullptr || num_reqs <= 0 || state_pool_slots <= 0) return;
    if (prefill_mode != 1 && committed_slot == nullptr) return;
    if (q_start_loc == nullptr) {
        if (qlen_uniform <= 0) return;
        const int64_t total_tokens = int64_t(num_reqs) * int64_t(qlen_uniform);
        if (total_tokens <= 0 || total_tokens > 0x7FFFFFFFLL) return;
        sybila_gen_ple::ple_hash_gather_uniform_kernel<<<dim3(static_cast<unsigned>(total_tokens), 16u), dim3(64), 0, stream>>>(
            *tbl, input_ids, req_slots, qlen_uniform, state_pool_slots,
            ngram_ctx_pool, committed_slot, prefill_mode,
            reinterpret_cast<uint32_t*>(out_ple_emb_bf16)
        );
    } else {
        sybila_gen_ple::ple_hash_gather_varlen_kernel<<<dim3(static_cast<unsigned>(num_reqs), 16u, 8u), dim3(64), 0, stream>>>(
            *tbl, input_ids, req_slots, q_start_loc, state_pool_slots,
            ngram_ctx_pool, committed_slot, prefill_mode,
            reinterpret_cast<uint32_t*>(out_ple_emb_bf16)
        );
    }
}

void sybila_ple_gate_conv_add_norm(
    const void*    kv_proj_bf16,
    const void*    h_in_bf16,
    const void*    norm_key_w,
    const void*    norm_query_w,
    const void*    norm_conv_w,
    const void*    conv1d_w,
    const int32_t* req_slots,
    const int32_t* q_start_loc,
    int32_t        num_reqs,
    int32_t        qlen_uniform,
    int32_t        state_pool_slots,
    void*          ple_conv_pool,
    const int32_t* committed_slot,
    int32_t        prefill_mode,
    void*          h_out_bf16,
    const void*    l1_hc_norm_w,
    void*          h_norm_out_bf16,
    hipStream_t    stream
) {
    if (num_reqs <= 0 || state_pool_slots <= 0) return;
    if (prefill_mode != 1 && committed_slot == nullptr) return;
    if (q_start_loc == nullptr && qlen_uniform <= 0) return;
    sybila_gen_ple::ple_gate_conv_add_norm_kernel<<<dim3(static_cast<unsigned>(num_reqs), 4u), dim3(256), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(kv_proj_bf16),
        reinterpret_cast<const uint16_t*>(h_in_bf16),
        reinterpret_cast<const uint16_t*>(norm_key_w),
        reinterpret_cast<const uint16_t*>(norm_query_w),
        reinterpret_cast<const uint16_t*>(norm_conv_w),
        reinterpret_cast<const uint16_t*>(conv1d_w),
        req_slots, q_start_loc, qlen_uniform, state_pool_slots,
        reinterpret_cast<uint16_t*>(ple_conv_pool),
        committed_slot, prefill_mode,
        reinterpret_cast<uint16_t*>(h_out_bf16),
        reinterpret_cast<const uint16_t*>(l1_hc_norm_w),
        reinterpret_cast<uint16_t*>(h_norm_out_bf16)
    );
}

} // namespace sybila::kernels::generic
