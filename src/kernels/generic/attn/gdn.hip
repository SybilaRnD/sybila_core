// ============================================================================
// sybila_core: 100% Portable Pure-HIP Generic Qwen4 GatedDeltaNet (GDN)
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
namespace detail_gdn {

namespace core = sybila::kernels::core;

constexpr float kInvSqrt128 = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

__device__ __forceinline__ float conv1d_k4_silu_f32(
    uint16_t c0, uint16_t c1, uint16_t c2, uint16_t x_cur, const uint16_t* w4
) {
    float val = core::bf16_to_f32(c0) * core::bf16_to_f32(w4[0]);
    val = fmaf(core::bf16_to_f32(c1),    core::bf16_to_f32(w4[1]), val);
    val = fmaf(core::bf16_to_f32(c2),    core::bf16_to_f32(w4[2]), val);
    val = fmaf(core::bf16_to_f32(x_cur), core::bf16_to_f32(w4[3]), val);
    return core::safe_silu_f32(val);
}

// ============================================================================
// 1. Portable GDN Fused Conv1d + L2Norm + Gated Delta Recurrence Kernel
//    Grid: dim3(32, v_heads_local, num_reqs), Block: dim3(128)
//    - Each CTA owns 4 V-cols [vt*4 .. vt*4+3] of head hv, request req_i.
//    - Thread tid (0..127) owns k-dim = tid for Q, K, and S[0..3, tid].
// ============================================================================
template <bool SCALAR_REQ>
__global__ void gdn_fused_conv_delta_kernel(
    const uint16_t* __restrict__ qkvz_ab_bf16,
    int32_t                      in_proj_rows,
    const uint16_t* __restrict__ conv1d_w_bf16,
    const float*    __restrict__ neg_exp_A_f32,
    const float*    __restrict__ dt_bias_f32,
    const int32_t*  __restrict__ req_slots,
    int32_t                      req_slot_scalar,
    const int32_t*  __restrict__ q_start_loc,
    int32_t                      qlen_uniform,
    int32_t                      k_heads_local,
    int32_t                      v_heads_local,
    int32_t                      state_pool_slots,
    uint16_t*       __restrict__ conv_state_pool,
    float*          __restrict__ ssm_state_pool,
    const int32_t*  __restrict__ committed_slot,
    int32_t                      prefill_mode,
    int32_t                      force_prefill_write,
    uint16_t*       __restrict__ core_out_bf16
) {
    const int vt    = int(blockIdx.x); // 0..31 -> 4 V-cols
    const int hv    = int(blockIdx.y);
    const int req_i = int(blockIdx.z);
    const int tid   = int(threadIdx.x); // 0..127 = k-dim

    const int req_slot  = SCALAR_REQ ? req_slot_scalar : req_slots[req_i];
    const int tok_start = (!SCALAR_REQ && q_start_loc != nullptr) ? q_start_loc[req_i]     : (req_i * qlen_uniform);
    const int tok_end   = (!SCALAR_REQ && q_start_loc != nullptr) ? q_start_loc[req_i + 1] : (tok_start + qlen_uniform);
    const int req_len   = tok_end - tok_start;
    if (req_slot < 0 || tok_start < 0 || req_len <= 0) return;

    const int kd_l           = k_heads_local * 128;
    const int vd_l           = v_heads_local * 128;
    const int conv_dim_local = 2 * kd_l + vd_l;
    const int v_per_k        = v_heads_local / k_heads_local;
    const int hk             = hv / v_per_k;
    const bool owns_qk_write = (vt == 0) && ((hv % v_per_k) == 0);
    const int v0             = vt * 4;

    const int q_ch  = hk * 128 + tid;
    const int k_ch  = kd_l + hk * 128 + tid;
    const int v_ch0 = 2 * kd_l + hv * 128 + v0;
    const int a_col = 2 * kd_l + 2 * vd_l + hv;
    const int b_col = 2 * kd_l + 2 * vd_l + v_heads_local + hv;

    const float neg_exp_a = neg_exp_A_f32[hv];
    const float dt_b      = dt_bias_f32[hv];

    constexpr int64_t kSHeadStride = 128LL * 128LL;
    const int64_t s_slot_stride    = int64_t(v_heads_local) * kSHeadStride;
    const int64_t s_cta_base       = int64_t(req_slot) * int64_t(state_pool_slots) * s_slot_stride
                                   + int64_t(hv) * kSHeadStride + int64_t(v0) * 128LL;
    const int64_t c_slot_stride    = int64_t(conv_dim_local) * 3LL;
    const int64_t c_req_base       = int64_t(req_slot) * int64_t(state_pool_slots) * c_slot_stride;

    int base_slot = (prefill_mode == 1) ? 0 : (committed_slot[req_slot] % state_pool_slots);
    if (base_slot < 0) base_slot += state_pool_slots;

    __shared__ float s_wave[core::kWavesPerBlock<128>];
    __shared__ float s_v[4];

    float S[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint16_t cq0 = 0u, cq1 = 0u, cq2 = 0u;
    uint16_t ck0 = 0u, ck1 = 0u, ck2 = 0u;
    uint16_t cv0 = 0u, cv1 = 0u, cv2 = 0u;

    if (prefill_mode != 1) {
        const float* s_in = ssm_state_pool + s_cta_base + int64_t(base_slot) * s_slot_stride;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) S[rr] = s_in[rr * 128 + tid];

        const uint16_t* c_in = conv_state_pool + c_req_base + int64_t(base_slot) * c_slot_stride;
        cq0 = c_in[int64_t(q_ch) * 3 + 0];
        cq1 = c_in[int64_t(q_ch) * 3 + 1];
        cq2 = c_in[int64_t(q_ch) * 3 + 2];
        ck0 = c_in[int64_t(k_ch) * 3 + 0];
        ck1 = c_in[int64_t(k_ch) * 3 + 1];
        ck2 = c_in[int64_t(k_ch) * 3 + 2];
        if (tid < 4) {
            const int64_t vo = int64_t(v_ch0 + tid) * 3;
            cv0 = c_in[vo + 0];
            cv1 = c_in[vo + 1];
            cv2 = c_in[vo + 2];
        }
    }

    const bool write_every_step = (prefill_mode == 0 && force_prefill_write == 0);

    for (int j = 0; j < req_len; ++j) {
        const int tok = tok_start + j;
        const uint16_t* row = qkvz_ab_bf16 + int64_t(tok) * in_proj_rows;

        const uint16_t xq = row[q_ch];
        const float q_raw = conv1d_k4_silu_f32(cq0, cq1, cq2, xq, conv1d_w_bf16 + int64_t(q_ch) * 4);
        cq0 = cq1; cq1 = cq2; cq2 = xq;

        const uint16_t xk = row[k_ch];
        const float k_raw = conv1d_k4_silu_f32(ck0, ck1, ck2, xk, conv1d_w_bf16 + int64_t(k_ch) * 4);
        ck0 = ck1; ck1 = ck2; ck2 = xk;

        if (tid < 4) {
            const int vc = v_ch0 + tid;
            const uint16_t xv = row[vc];
            s_v[tid] = conv1d_k4_silu_f32(cv0, cv1, cv2, xv, conv1d_w_bf16 + int64_t(vc) * 4);
            cv0 = cv1; cv1 = cv2; cv2 = xv;
        }

        const float q_inv = rsqrtf(core::block_sum_f32<128>(q_raw * q_raw, s_wave) + 1.0e-6f) * kInvSqrt128;
        const float k_inv = rsqrtf(core::block_sum_f32<128>(k_raw * k_raw, s_wave) + 1.0e-6f);
        const float q_n   = q_raw * q_inv;
        const float k_n   = k_raw * k_inv;

        const float a_f32 = core::bf16_to_f32(row[a_col]);
        const float b_f32 = core::bf16_to_f32(row[b_col]);
        const float beta  = core::safe_sigmoid_f32(b_f32);
        const float log_g = fmaxf(neg_exp_a * core::safe_softplus_f32(a_f32 + dt_b), -104.0f);
        const float decay = expf(log_g);

        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            S[rr] *= decay;
            const float kv    = core::block_sum_f32<128>(S[rr] * k_n, s_wave);
            const float delta = (s_v[rr] - kv) * beta;
            S[rr] = fmaf(k_n, delta, S[rr]);
        }

        uint16_t* o_dst = core_out_bf16 + int64_t(tok) * vd_l + int64_t(hv) * 128 + v0;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const float o = core::block_sum_f32<128>(S[rr] * q_n, s_wave);
            if (tid == 0) o_dst[rr] = core::f32_to_bf16_rne(o);
        }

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
                c_out[int64_t(k_ch) * 3 + 0] = ck0;
                c_out[int64_t(k_ch) * 3 + 1] = ck1;
                c_out[int64_t(k_ch) * 3 + 2] = ck2;
            }
            if (tid < 4) {
                const int64_t vo = int64_t(v_ch0 + tid) * 3;
                c_out[vo + 0] = cv0;
                c_out[vo + 1] = cv1;
                c_out[vo + 2] = cv2;
            }
        }
    }

    if (!write_every_step) {
        const int dst_slot = (prefill_mode == 1 || state_pool_slots < 2) ? 0 : ((base_slot == 0) ? 1 : 0);
        float* s_out = ssm_state_pool + s_cta_base + int64_t(dst_slot) * s_slot_stride;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) s_out[rr * 128 + tid] = S[rr];

        uint16_t* c_out = conv_state_pool + c_req_base + int64_t(dst_slot) * c_slot_stride;
        if (owns_qk_write) {
            c_out[int64_t(q_ch) * 3 + 0] = cq0;
            c_out[int64_t(q_ch) * 3 + 1] = cq1;
            c_out[int64_t(q_ch) * 3 + 2] = cq2;
            c_out[int64_t(k_ch) * 3 + 0] = ck0;
            c_out[int64_t(k_ch) * 3 + 1] = ck1;
            c_out[int64_t(k_ch) * 3 + 2] = ck2;
        }
        if (tid < 4) {
            const int64_t vo = int64_t(v_ch0 + tid) * 3;
            c_out[vo + 0] = cv0;
            c_out[vo + 1] = cv1;
            c_out[vo + 2] = cv2;
        }
    }
}

// ============================================================================
// 2. Gated RMSNorm (activation="sigmoid", head_dim=128)
//    Grid: dim3(num_tokens, v_heads_local), Block: dim3(128)
// ============================================================================
__global__ void gdn_gated_rmsnorm_sigmoid_kernel(
    const uint16_t* __restrict__ core_out_bf16,
    const uint16_t* __restrict__ qkvz_ab_bf16,
    int32_t                      in_proj_rows,
    int32_t                      z_col_offset,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      v_heads_local,
    float                        eps
) {
    const int tok = int(blockIdx.x);
    const int hv  = int(blockIdx.y);
    const int tid = int(threadIdx.x); // 0..127

    __shared__ float s_wave[core::kWavesPerBlock<128>];

    const int64_t head_off = int64_t(tok) * (int64_t(v_heads_local) * 128) + int64_t(hv) * 128 + tid;
    const int64_t z_off    = int64_t(tok) * in_proj_rows + z_col_offset + int64_t(hv) * 128 + tid;

    const float x = core::bf16_to_f32(core_out_bf16[head_off]);
    const float w = core::bf16_to_f32(norm_w_bf16[tid]);
    const float z = core::bf16_to_f32(qkvz_ab_bf16[z_off]);

    const float sq      = core::block_sum_f32<128>(x * x, s_wave);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
    const float xn      = core::bf16_to_f32(core::f32_to_bf16_rne(x * inv_rms));
    const float y       = (w * xn) * core::safe_sigmoid_f32(z);

    out_bf16[head_off] = core::f32_to_bf16_rne(y);
}

} // namespace detail_gdn

void sybila_gdn_fused_conv_delta(
    const void*    qkvz_ab_bf16,
    int32_t        in_proj_rows,
    const void*    conv1d_w_bf16,
    const float*   neg_exp_A_f32,
    const float*   dt_bias_f32,
    const int32_t* req_slots,
    const int32_t* q_start_loc,
    int32_t        num_reqs,
    int32_t        qlen_uniform,
    int32_t        k_heads_local,
    int32_t        v_heads_local,
    int32_t        state_pool_slots,
    void*          conv_state_pool,
    float*         ssm_state_pool,
    const int32_t* committed_slot,
    int32_t        prefill_mode,
    void*          core_out_bf16,
    hipStream_t    stream
) {
    if (num_reqs <= 0 || num_reqs > 65535 || v_heads_local <= 0 || k_heads_local <= 0 ||
        v_heads_local < k_heads_local || (v_heads_local % k_heads_local) != 0 ||
        state_pool_slots <= 0 || req_slots == nullptr) return;
    if (prefill_mode != 1 && committed_slot == nullptr) return;
    if (q_start_loc == nullptr && qlen_uniform <= 0) return;

    const dim3 grid(32u, static_cast<unsigned>(v_heads_local), static_cast<unsigned>(num_reqs));
    detail_gdn::gdn_fused_conv_delta_kernel<false><<<grid, dim3(128u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows,
        reinterpret_cast<const uint16_t*>(conv1d_w_bf16),
        neg_exp_A_f32,
        dt_bias_f32,
        req_slots,
        0,
        q_start_loc,
        qlen_uniform,
        k_heads_local,
        v_heads_local,
        state_pool_slots,
        reinterpret_cast<uint16_t*>(conv_state_pool),
        ssm_state_pool,
        committed_slot,
        prefill_mode,
        0,
        reinterpret_cast<uint16_t*>(core_out_bf16));
}

size_t sybila_gdn_chunkwise_scratch_bytes(int32_t max_tokens, int32_t v_heads_local) {
    return (max_tokens > 0 && v_heads_local > 0) ? size_t(256) : size_t(0);
}

void sybila_gdn_chunkwise_prefill(
    const void*    qkvz_ab_bf16,
    int32_t        in_proj_rows,
    const void*    conv1d_w_bf16,
    const float*   neg_exp_A_f32,
    const float*   dt_bias_f32,
    int32_t        req_slot,
    int32_t        seq_len,
    int32_t        k_heads_local,
    int32_t        v_heads_local,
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
    if (req_slot < 0 || seq_len <= 0 || v_heads_local <= 0 || k_heads_local <= 0 ||
        v_heads_local < k_heads_local || (v_heads_local % k_heads_local) != 0 ||
        state_pool_slots <= 0) return;
    if (prefill_mode != 1 && committed_slot == nullptr) return;

    const dim3 grid(32u, static_cast<unsigned>(v_heads_local), 1u);
    detail_gdn::gdn_fused_conv_delta_kernel<true><<<grid, dim3(128u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows,
        reinterpret_cast<const uint16_t*>(conv1d_w_bf16),
        neg_exp_A_f32,
        dt_bias_f32,
        nullptr,
        req_slot,
        nullptr,
        seq_len,
        k_heads_local,
        v_heads_local,
        state_pool_slots,
        reinterpret_cast<uint16_t*>(conv_state_pool),
        ssm_state_pool,
        committed_slot,
        prefill_mode,
        1,
        reinterpret_cast<uint16_t*>(core_out_bf16));
}

void sybila_gdn_gated_rmsnorm_sigmoid(
    const void* core_out_bf16,
    const void* qkvz_ab_bf16,
    int32_t     in_proj_rows,
    int32_t     z_col_offset,
    const void* norm_w_bf16,
    void*       out_bf16,
    int32_t     num_tokens,
    int32_t     v_heads_local,
    float       eps,
    hipStream_t stream
) {
    if (num_tokens <= 0 || v_heads_local <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(v_heads_local));
    detail_gdn::gdn_gated_rmsnorm_sigmoid_kernel<<<grid, dim3(128u), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(core_out_bf16),
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows,
        z_col_offset,
        reinterpret_cast<const uint16_t*>(norm_w_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        v_heads_local,
        eps);
}

} // namespace sybila::kernels::generic
