// ============================================================================
// sybila_core: 100% Portable Pure-HIP Generic NemoChonk 3-Householder GDP
// Supports CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), RDNA3/4 (gfx11/12).
// ZERO MFMA, ZERO inline ASM, ZERO hardcoded Wave64 assumptions, STRICT RNE.
// ============================================================================

#include "kernels/api/kernel_ops.hpp"
#include "kernels/core/arch_traits.cuh"
#include "kernels/core/math_safe.cuh"
#include "kernels/core/quant_codecs.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila::kernels::generic {
namespace detail_gdp {

namespace core = sybila::kernels::core;

constexpr float kInvSqrt128 = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

__device__ __forceinline__ float conv1d_k4_silu_bf16(
    uint16_t c0, uint16_t c1, uint16_t c2, uint16_t x_cur, const uint16_t* w4
) {
    float val = core::bf16_to_f32(c0) * core::bf16_to_f32(w4[0]);
    val = fmaf(core::bf16_to_f32(c1),    core::bf16_to_f32(w4[1]), val);
    val = fmaf(core::bf16_to_f32(c2),    core::bf16_to_f32(w4[2]), val);
    val = fmaf(core::bf16_to_f32(x_cur), core::bf16_to_f32(w4[3]), val);
    return core::bf16_to_f32(core::f32_to_bf16_rne(core::safe_silu_f32(val)));
}

// ============================================================================
// 1. Portable 3-Householder GDP Fused Conv1d + L2Norm + Recurrence Kernel
//    Grid: dim3(16, heads_local, num_reqs), Block: dim3(128)
//    - Each CTA owns 4 V-cols [vt*4 .. vt*4+3] of head h, request req_i.
//    - Thread tid (0..127) owns k-dim = tid for Q, K[0..2], and S[0..3, tid].
//    - Handles uniform decode, varlen q_start_loc, and chunkwise prefill!
// ============================================================================
template <bool SCALAR_REQ>
__global__ void gdp_fused_conv_hh3_kernel(
    const uint16_t* __restrict__ qkvz_ab_bf16,
    int32_t                      in_proj_rows,
    const uint16_t* __restrict__ conv1d_w_bf16,
    const float*    __restrict__ neg_exp_A_f32,
    const float*    __restrict__ dt_bias_f32,
    const int32_t*  __restrict__ req_slots,
    int32_t                      req_slot_scalar,
    const int32_t*  __restrict__ q_start_loc,
    int32_t                      qlen_uniform,
    int32_t                      heads_local,
    int32_t                      state_pool_slots,
    uint16_t*       __restrict__ conv_state_pool,
    float*          __restrict__ ssm_state_pool,
    const int32_t*  __restrict__ committed_slot,
    int32_t                      prefill_mode,
    int32_t                      force_prefill_write,
    uint16_t*       __restrict__ core_out_bf16
) {
    const int vt    = int(blockIdx.x); // 0..15 -> 4 V-cols
    const int h     = int(blockIdx.y);
    const int req_i = int(blockIdx.z);
    const int tid   = int(threadIdx.x); // 0..127 = k-dim

    const int req_slot  = SCALAR_REQ ? req_slot_scalar : req_slots[req_i];
    const int tok_start = (!SCALAR_REQ && q_start_loc != nullptr) ? q_start_loc[req_i]     : (req_i * qlen_uniform);
    const int tok_end   = (!SCALAR_REQ && q_start_loc != nullptr) ? q_start_loc[req_i + 1] : (tok_start + qlen_uniform);
    const int req_len   = tok_end - tok_start;
    if (req_slot < 0 || tok_start < 0 || req_len <= 0) return;

    const int hl             = heads_local;
    const int q_dim_l        = hl * 128;
    const int k_dim_l        = hl * 384;
    const int conv_dim_local = hl * 704;
    const int v_dim_l        = hl * 64;
    const int v0             = vt * 4;
    const bool owns_qk_write = (vt == 0);

    const int q_ch      = h * 128 + tid;
    const int k_ch0     = q_dim_l + h * 384 + 0 * 128 + tid;
    const int k_ch1     = q_dim_l + h * 384 + 1 * 128 + tid;
    const int k_ch2     = q_dim_l + h * 384 + 2 * 128 + tid;
    const int v_base_h  = q_dim_l + k_dim_l + h * 192;
    const int decay_col = hl * 768 + h;
    const int beta_col0 = hl * 769 + h * 3;

    const float neg_exp_a = neg_exp_A_f32[h];
    const float dt_b      = dt_bias_f32[h];

    constexpr int64_t kSHeadStride = 64LL * 128LL;
    const int64_t s_slot_stride    = int64_t(hl) * kSHeadStride;
    const int64_t s_cta_base       = int64_t(req_slot) * int64_t(state_pool_slots) * s_slot_stride
                                   + int64_t(h) * kSHeadStride + int64_t(v0) * 128LL;
    const int64_t c_slot_stride    = int64_t(conv_dim_local) * 3LL;
    const int64_t c_req_base       = int64_t(req_slot) * int64_t(state_pool_slots) * c_slot_stride;

    int base_slot = (prefill_mode == 1) ? 0 : (committed_slot[req_slot] % state_pool_slots);
    if (base_slot < 0) base_slot += state_pool_slots;

    __shared__ float s_wave[core::kWavesPerBlock<128>];
    __shared__ float s_v[3][4];

    float S[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint16_t cq0 = 0u, cq1 = 0u, cq2 = 0u;
    uint16_t ck0[3] = {0u, 0u, 0u}, ck1[3] = {0u, 0u, 0u}, ck2[3] = {0u, 0u, 0u};
    uint16_t cv0[3] = {0u, 0u, 0u}, cv1[3] = {0u, 0u, 0u}, cv2[3] = {0u, 0u, 0u};

    if (prefill_mode != 1) {
        const float* s_in = ssm_state_pool + s_cta_base + int64_t(base_slot) * s_slot_stride;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            S[rr] = s_in[rr * 128 + tid];
        }
        const uint16_t* c_in = conv_state_pool + c_req_base + int64_t(base_slot) * c_slot_stride;
        cq0 = c_in[int64_t(q_ch) * 3 + 0];
        cq1 = c_in[int64_t(q_ch) * 3 + 1];
        cq2 = c_in[int64_t(q_ch) * 3 + 2];
        const int kchs[3] = {k_ch0, k_ch1, k_ch2};
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int64_t ko = int64_t(kchs[r]) * 3;
            ck0[r] = c_in[ko + 0];
            ck1[r] = c_in[ko + 1];
            ck2[r] = c_in[ko + 2];
        }
        if (tid < 4) {
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int64_t vo = int64_t(v_base_h + r * 64 + v0 + tid) * 3;
                cv0[r] = c_in[vo + 0];
                cv1[r] = c_in[vo + 1];
                cv2[r] = c_in[vo + 2];
            }
        }
    }

    const bool write_every_step = (prefill_mode == 0 && force_prefill_write == 0);

    for (int j = 0; j < req_len; ++j) {
        const int tok = tok_start + j;
        const uint16_t* row = qkvz_ab_bf16 + int64_t(tok) * in_proj_rows;

        // 1. Causal k=4 depthwise conv1d + SiLU (exact BF16 round-trip)
        const uint16_t xq = row[q_ch];
        const float q_raw = conv1d_k4_silu_bf16(cq0, cq1, cq2, xq, conv1d_w_bf16 + int64_t(q_ch) * 4);
        cq0 = cq1; cq1 = cq2; cq2 = xq;

        float k_raw[3];
        const int kchs[3] = {k_ch0, k_ch1, k_ch2};
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const uint16_t xk = row[kchs[r]];
            k_raw[r] = conv1d_k4_silu_bf16(ck0[r], ck1[r], ck2[r], xk, conv1d_w_bf16 + int64_t(kchs[r]) * 4);
            ck0[r] = ck1[r]; ck1[r] = ck2[r]; ck2[r] = xk;
        }

        if (tid < 4) {
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int vc = v_base_h + r * 64 + v0 + tid;
                const uint16_t xv = row[vc];
                s_v[r][tid] = conv1d_k4_silu_bf16(cv0[r], cv1[r], cv2[r], xv, conv1d_w_bf16 + int64_t(vc) * 4);
                cv0[r] = cv1[r]; cv1[r] = cv2[r]; cv2[r] = xv;
            }
        }

        // 2. L2-normalize Q and K[0..2] (block_sum_f32 also synchronizes s_v!)
        const float q_inv = rsqrtf(core::block_sum_f32<128>(q_raw * q_raw, s_wave) + 1.0e-6f) * kInvSqrt128;
        const float q_n   = q_raw * q_inv;

        float k_n[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float k_inv = rsqrtf(core::block_sum_f32<128>(k_raw[r] * k_raw[r], s_wave) + 1.0e-6f);
            k_n[r] = k_raw[r] * k_inv;
        }

        // 3. Decay (-104.0f spike clamp) & 3 Householder rank-1 updates
        const float a_raw = core::bf16_to_f32(row[decay_col]);
        const float log_g = fmaxf(neg_exp_a * core::safe_softplus_f32(a_raw + dt_b), -104.0f);
        const float decay = expf(log_g);
        const float betas[3] = {
            core::safe_sigmoid_f32(core::bf16_to_f32(row[beta_col0 + 0])),
            core::safe_sigmoid_f32(core::bf16_to_f32(row[beta_col0 + 1])),
            core::safe_sigmoid_f32(core::bf16_to_f32(row[beta_col0 + 2]))
        };

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) S[rr] *= decay;

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float kn = k_n[r];
            const float bt = betas[r];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float kv    = core::block_sum_f32<128>(S[rr] * kn, s_wave);
                const float delta = (s_v[r][rr] - kv) * bt;
                S[rr] = fmaf(kn, delta, S[rr]);
            }
        }

        // 4. Query readout o = S @ q
        uint16_t* o_dst = core_out_bf16 + int64_t(tok) * v_dim_l + int64_t(h) * 64 + v0;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const float o = core::block_sum_f32<128>(S[rr] * q_n, s_wave);
            if (tid == 0) o_dst[rr] = core::f32_to_bf16_rne(o);
        }

        // 5. Ring-buffered per-step state commit in decode/verify mode
        if (write_every_step) {
            const int dst_slot = (base_slot + 1 + j) % state_pool_slots;
            float* s_out = ssm_state_pool + s_cta_base + int64_t(dst_slot) * s_slot_stride;
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) s_out[rr * 128 + tid] = S[rr];

            uint16_t* c_out = conv_state_pool + c_req_base + int64_t(dst_slot) * c_slot_stride;
            if (owns_qk_write) {
                c_out[int64_t(q_ch) * 3 + 0] = cq0;
                c_out[int64_t(q_ch) * 3 + 1] = cq1;
                c_out[int64_t(q_ch) * 3 + 2] = cq2;
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int64_t ko = int64_t(kchs[r]) * 3;
                    c_out[ko + 0] = ck0[r];
                    c_out[ko + 1] = ck1[r];
                    c_out[ko + 2] = ck2[r];
                }
            }
            if (tid < 4) {
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const int64_t vo = int64_t(v_base_h + r * 64 + v0 + tid) * 3;
                    c_out[vo + 0] = cv0[r];
                    c_out[vo + 1] = cv1[r];
                    c_out[vo + 2] = cv2[r];
                }
            }
        }
    }

    if (!write_every_step) {
        const int dst_slot = (prefill_mode == 1 || state_pool_slots < 2) ? 0 : ((base_slot == 0) ? 1 : 0);
        float* s_out = ssm_state_pool + s_cta_base + int64_t(dst_slot) * s_slot_stride;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) s_out[rr * 128 + tid] = S[rr];

        uint16_t* c_out = conv_state_pool + c_req_base + int64_t(dst_slot) * c_slot_stride;
        const int kchs[3] = {k_ch0, k_ch1, k_ch2};
        if (owns_qk_write) {
            c_out[int64_t(q_ch) * 3 + 0] = cq0;
            c_out[int64_t(q_ch) * 3 + 1] = cq1;
            c_out[int64_t(q_ch) * 3 + 2] = cq2;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int64_t ko = int64_t(kchs[r]) * 3;
                c_out[ko + 0] = ck0[r];
                c_out[ko + 1] = ck1[r];
                c_out[ko + 2] = ck2[r];
            }
        }
        if (tid < 4) {
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                const int64_t vo = int64_t(v_base_h + r * 64 + v0 + tid) * 3;
                c_out[vo + 0] = cv0[r];
                c_out[vo + 1] = cv1[r];
                c_out[vo + 2] = cv2[r];
            }
        }
    }
}

// ============================================================================
// 2. Exact Mamba2 RMSNormGated(group_size=64, norm_before_gate=False, silu)
//    Grid: dim3(num_tokens, heads_local), Block: dim3(64)
// ============================================================================
__global__ void gdp_gated_rmsnorm_silu_kernel(
    const uint16_t* __restrict__ core_out_bf16,
    const uint16_t* __restrict__ qkvz_ab_bf16,
    int32_t                      in_proj_rows,
    int32_t                      z_col_offset,
    const uint16_t* __restrict__ o_norm_w_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      heads_local,
    float                        eps
) {
    const int tok = int(blockIdx.x);
    const int h   = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..63

    __shared__ float s_wave[core::kWavesPerBlock<64>];

    const int64_t out_off = int64_t(tok) * (int64_t(heads_local) * 64) + int64_t(h) * 64 + tid;
    const int64_t z_off   = int64_t(tok) * in_proj_rows + z_col_offset + int64_t(h) * 64 + tid;

    const float x = core::bf16_to_f32(core_out_bf16[out_off]);
    const float z = core::bf16_to_f32(qkvz_ab_bf16[z_off]);
    const float g = x * core::safe_silu_f32(z);

    const float sq   = core::block_sum_f32<64>(g * g, s_wave);
    const float rstd = rsqrtf(sq * (1.0f / 64.0f) + eps);
    const float w    = core::bf16_to_f32(o_norm_w_bf16[h * 64 + tid]);

    out_bf16[out_off] = core::f32_to_bf16_rne((g * rstd) * w);
}

// ============================================================================
// 3. Chunked Fused Gated RMSNorm SiLU + o_proj GEMV (Arbitrary T, H, hidden!)
//    Grid: dim3(num_tokens, (hidden_size + 3) / 4), Block: dim3(256)
//    - 4 sub-groups of 64 threads; reduces 64 elems in LDS (Wave32+Wave64 safe!)
//    - Processes 16 heads/chunk -> supports arbitrary heads_local (e.g. 28+)!
// ============================================================================
__global__ void gdp_fused_rmsnorm_oproj_kernel(
    const uint16_t* __restrict__ core_out_bf16,
    const uint16_t* __restrict__ qkvz_ab_bf16,
    int32_t                      in_proj_rows,
    int32_t                      z_col_offset,
    const uint16_t* __restrict__ o_norm_w_bf16,
    const uint16_t* __restrict__ o_proj_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      heads_local,
    int32_t                      hidden_size,
    float                        eps
) {
    const int tok   = int(blockIdx.x);
    const int row0  = int(blockIdx.y) * 4;
    const int tid   = int(threadIdx.x); // 0..255
    const int grp   = tid / 64;         // 0..3
    const int d64   = tid % 64;         // 0..63
    const int K     = heads_local * 64;
    const int row   = row0 + grp;

    __shared__ uint16_t s_x[16 * 64];
    __shared__ float    s_red[4][64];

    const uint16_t* w_row = (row < hidden_size) ? (o_proj_bf16 + int64_t(row) * K) : nullptr;
    float acc = 0.0f;

    for (int h0 = 0; h0 < heads_local; h0 += 16) {
        const int h_cnt = (heads_local - h0 < 16) ? (heads_local - h0) : 16;

        // Compute gated RMSNorm SiLU 4 heads at a time using 64-elem LDS tree reduction
        for (int dh_base = 0; dh_base < h_cnt; dh_base += 4) {
            const int dh = dh_base + grp;
            float g = 0.0f;
            float wn = 0.0f;
            if (dh < h_cnt) {
                const int col = (h0 + dh) * 64 + d64;
                const float x = core::bf16_to_f32(core_out_bf16[int64_t(tok) * K + col]);
                const float z = core::bf16_to_f32(qkvz_ab_bf16[int64_t(tok) * in_proj_rows + z_col_offset + col]);
                g  = x * core::safe_silu_f32(z);
                wn = core::bf16_to_f32(o_norm_w_bf16[col]);
            }
            s_red[grp][d64] = g * g;
            __syncthreads();
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                if (d64 < off) s_red[grp][d64] += s_red[grp][d64 + off];
                __syncthreads();
            }
            if (dh < h_cnt) {
                const float rstd = rsqrtf(s_red[grp][0] * (1.0f / 64.0f) + eps);
                s_x[dh * 64 + d64] = core::f32_to_bf16_rne((g * rstd) * wn);
            }
            __syncthreads();
        }

        if (w_row != nullptr) {
            const int k_base = h0 * 64;
            const int k_cnt  = h_cnt * 64;
            for (int k = d64; k < k_cnt; k += 64) {
                acc = fmaf(core::bf16_to_f32(s_x[k]), core::bf16_to_f32(w_row[k_base + k]), acc);
            }
        }
        __syncthreads();
    }

    s_red[grp][d64] = acc;
    __syncthreads();
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        if (d64 < off) s_red[grp][d64] += s_red[grp][d64 + off];
        __syncthreads();
    }
    if (d64 == 0 && row < hidden_size) {
        out_bf16[int64_t(tok) * hidden_size + row] = core::f32_to_bf16_rne(s_red[grp][0]);
    }
}

} // namespace detail_gdp

void sybila_gdp_fused_conv_householder(
    const void*    qkvz_ab_bf16,
    int32_t        in_proj_rows,
    const void*    conv1d_w_bf16,
    const float*   neg_exp_A_f32,
    const float*   dt_bias_f32,
    const int32_t* req_slots,
    const int32_t* q_start_loc,
    int32_t        num_reqs,
    int32_t        qlen_uniform,
    int32_t        heads_local,
    int32_t        state_pool_slots,
    void*          conv_state_pool,
    float*         ssm_state_pool,
    const int32_t* committed_slot,
    int32_t        prefill_mode,
    void*          core_out_bf16,
    hipStream_t    stream
) {
    if (num_reqs <= 0 || num_reqs > 65535 || heads_local <= 0 || state_pool_slots <= 0 || req_slots == nullptr) return;
    if (prefill_mode != 1 && committed_slot == nullptr) return;
    if (q_start_loc == nullptr && qlen_uniform <= 0) return;

    const dim3 grid(16u, static_cast<unsigned>(heads_local), static_cast<unsigned>(num_reqs));
    detail_gdp::gdp_fused_conv_hh3_kernel<false><<<grid, dim3(128u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows,
        reinterpret_cast<const uint16_t*>(conv1d_w_bf16),
        neg_exp_A_f32,
        dt_bias_f32,
        req_slots,
        0,
        q_start_loc,
        qlen_uniform,
        heads_local,
        state_pool_slots,
        reinterpret_cast<uint16_t*>(conv_state_pool),
        ssm_state_pool,
        committed_slot,
        prefill_mode,
        0,
        reinterpret_cast<uint16_t*>(core_out_bf16));
}

size_t sybila_gdp_chunkwise_scratch_bytes(int32_t max_tokens, int32_t heads_local) {
    return (max_tokens > 0 && heads_local > 0) ? size_t(256) : size_t(0);
}

void sybila_gdp_chunkwise_prefill(
    const void*    qkvz_ab_bf16,
    int32_t        in_proj_rows,
    const void*    conv1d_w_bf16,
    const float*   neg_exp_A_f32,
    const float*   dt_bias_f32,
    int32_t        req_slot,
    int32_t        seq_len,
    int32_t        heads_local,
    int32_t        state_pool_slots,
    void*          conv_state_pool,
    float*         ssm_state_pool,
    const int32_t* committed_slot,
    int32_t        prefill_mode,
    void*          scratch_dev,
    void*          core_out_bf16,
    hipStream_t    stream
) {
    (void)scratch_dev;
    if (req_slot < 0 || seq_len <= 0 || heads_local <= 0 || state_pool_slots <= 0) return;
    if (prefill_mode != 1 && committed_slot == nullptr) return;

    const dim3 grid(16u, static_cast<unsigned>(heads_local), 1u);
    detail_gdp::gdp_fused_conv_hh3_kernel<true><<<grid, dim3(128u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows,
        reinterpret_cast<const uint16_t*>(conv1d_w_bf16),
        neg_exp_A_f32,
        dt_bias_f32,
        nullptr,
        req_slot,
        nullptr,
        seq_len,
        heads_local,
        state_pool_slots,
        reinterpret_cast<uint16_t*>(conv_state_pool),
        ssm_state_pool,
        committed_slot,
        prefill_mode,
        1,
        reinterpret_cast<uint16_t*>(core_out_bf16));
}

void sybila_gdp_gated_rmsnorm_silu(
    const void* core_out_bf16,
    const void* qkvz_ab_bf16,
    int32_t     in_proj_rows,
    int32_t     z_col_offset,
    const void* o_norm_w_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     heads_local,
    float       eps,
    hipStream_t stream
) {
    if (num_tokens <= 0 || heads_local <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(heads_local));
    detail_gdp::gdp_gated_rmsnorm_silu_kernel<<<grid, dim3(64u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(core_out_bf16),
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows,
        z_col_offset,
        reinterpret_cast<const uint16_t*>(o_norm_w_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        heads_local,
        eps);
}

void sybila_gdp_gated_rmsnorm_oproj_fused(
    const void* core_out_bf16,
    const void* qkvz_ab_bf16,
    int32_t     in_proj_rows,
    int32_t     z_col_offset,
    const void* o_norm_w_bf16,
    const void* o_proj_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     heads_local,
    int32_t     hidden_size,
    float       eps,
    hipStream_t stream
) {
    if (num_tokens <= 0 || heads_local <= 0 || hidden_size <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>((hidden_size + 3) / 4));
    detail_gdp::gdp_fused_rmsnorm_oproj_kernel<<<grid, dim3(256u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(core_out_bf16),
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows,
        z_col_offset,
        reinterpret_cast<const uint16_t*>(o_norm_w_bf16),
        reinterpret_cast<const uint16_t*>(o_proj_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        heads_local,
        hidden_size,
        eps);
}

} // namespace sybila::kernels::generic
