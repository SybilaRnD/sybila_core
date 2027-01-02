// ============================================================================
// sybila_gdn_turbo.hip вЂ” Turbo V4 Qwen4 GatedDeltaNet for sybila_core
// Target: AMD Instinct MI250 (gfx90a / CDNA2), Wave64, -O3 -fno-fast-math
//
// Exact C ABI matching include/sybila/ops.h:
//   - sybila_gdn_fused_conv_delta
//   - sybila_gdn_chunkwise_scratch_bytes
//   - sybila_gdn_chunkwise_prefill
//   - sybila_gdn_gated_rmsnorm_sigmoid
//
// Upgrades over V3 / sybila_core baseline:
//   1. Decode gdn_fused_conv_delta: 0 VGPR spills (__launch_bounds__(64, 4)),
//      1-cycle DPP reductions (0 ds_bpermute), hardware v_exp_f32 (exp2f),
//      streaming nt_store_f4 on ssm_state_pool writes (eliminates L2 RFO thrashing),
//      dynamic state_pool_slots, -104.0f log_g clamp.
//   2. gdn_gated_rmsnorm_sigmoid: packed uint32_t (bf16x2) 256B-coalesced loads/stores
//      + 1-cycle DPP + v_exp_f32 sigmoid + grid.x = num_tokens (>65535 safe).
//   3. Prefill WY V4 (4-stage BF16-MFMA + Exact FP32 Block-Schur + Decoupled S_chunk):
//      - S1: packed uint32_t (bf16x2) sliding-window conv1d+L2norm (2x fewer global
//            loads/stores, lower VGPRs, 0 LDS, 0 spills).
//      - S2: exact FP32 4-wave Block-Schur (I+A)^-1 + BF16-MFMA K@K^T, W & U.
//      - S3 V4 (32 V-cols/CTA, grid=(4, VH)): eliminates 128-CTA/104-CU tail wave on TP2,
//            cuts HBM reads of W & K in HALF (2x), doubles MFMA/LDS-read intensity via
//            2x2 outer-product MFMAs, unions s_S/s_Vnew_T -> 30,208 B LDS (2 CTAs/CU on TP1),
//            0 spills, true u32x4_t nt_store_u4!
//      - S4 V4 (Full 128-wide, grid=(nc, VH, 1)): eliminates duplicate Q@K^T & exp(g_i-g_j)
//            recomputation (2x less Q/K HBM reads, 2x less QK MFMAs, 2x fewer CTAs),
//            exact same 26,368 B LDS (2 CTAs/CU), 0 spills!
// ============================================================================

#include "sybila/ops.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila_gdn_k {

using bf16x4_t = short    __attribute__((ext_vector_type(4)));
using Float2   = float    __attribute__((ext_vector_type(2)));
using f32x4_t  = float    __attribute__((ext_vector_type(4)));
using u32x4_t  = uint32_t __attribute__((ext_vector_type(4)));

static constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, uint32_t(b) << 16);
}
__device__ __forceinline__ float bf16_lo_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, (packed & 0xFFFFu) << 16);
}
__device__ __forceinline__ float bf16_hi_to_f32(uint32_t packed) {
    return __builtin_bit_cast(float, packed & 0xFFFF0000u);
}
__device__ __forceinline__ uint16_t f32_to_bf16_fast(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ Float2 unpack_u32_bf16x2_f2(uint32_t w) {
    uint32_t u0 = w << 16;
    uint32_t u1 = w & 0xFFFF0000u;
    return {__builtin_bit_cast(float, u0), __builtin_bit_cast(float, u1)};
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_fast(float a, float b) {
    const uint32_t ua = __builtin_bit_cast(uint32_t, a);
    const uint32_t ub = __builtin_bit_cast(uint32_t, b);
    const uint32_t ha = ((ua & 0x7FFFFFFFu) > 0x7F800000u)
        ? (ua | 0x00400000u)
        : (ua + 0x7FFFu + ((ua >> 16) & 1u));
    const uint32_t hb = ((ub & 0x7FFFFFFFu) > 0x7F800000u)
        ? (ub | 0x00400000u)
        : (ub + 0x7FFFu + ((ub >> 16) & 1u));
    return __builtin_amdgcn_perm(hb, ha, 0x07060302u);
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rne(float a, float b) {
    return f32x2_to_bf16x2_fast(a, b);
}

__device__ __forceinline__ float fast_expf(float x) {
    return __builtin_amdgcn_exp2f(x * kLog2E);
}
__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __builtin_amdgcn_exp2f(-x * kLog2E));
}
__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __builtin_amdgcn_exp2f(-x * kLog2E));
}
__device__ __forceinline__ float fast_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(__builtin_amdgcn_exp2f(x * kLog2E));
}

__device__ __forceinline__ void nt_store_u4(void* ptr, uint4 v) {
    u32x4_t u = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(u, reinterpret_cast<u32x4_t*>(ptr));
}
__device__ __forceinline__ void nt_store_f4(float4* ptr, float4 v) {
    f32x4_t u = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(u, reinterpret_cast<f32x4_t*>(ptr));
}
__device__ __forceinline__ float4 nt_load_f4(const float4* ptr) {
    f32x4_t u = __builtin_nontemporal_load(reinterpret_cast<const f32x4_t*>(ptr));
    return make_float4(u[0], u[1], u[2], u[3]);
}

template <int CTRL>
__device__ __forceinline__ float dpp_add(float v) {
    int i = __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), CTRL, 0xF, 0xF, true);
    return v + __builtin_bit_cast(float, i);
}

// 1-cycle DPP sum across 16-lane sub-group (all 16 lanes get exact same sum!)
// Wait: row_shl/shr only updates one end; quad_perm + row_half_mirror / row_mirror?
// On gfx90a: quad_perm:[1,0,3,2] (0xB1) = xor 1, quad_perm:[2,3,0,1] (0x4E) = xor 2,
// row_xmask? Better: row_bcast:15? Or 0xB1 + 0x4E + 0x104(shl4) + 0x108(shl8) + shfl(0)!
// Even better: for 16-lane ALL-reduce (all 16 lanes get the sum):
//   0xB1 (xor 1, 1cy), 0x4E (xor 2, 1cy), row_half_mirror (0x141 = reverse each 8-lane half -> lane 0..3 swap with 7..4, since 0..3 already equal and 4..7 already equal -> xor 4 in 1cy!!),
//   row_mirror (0x140 = reverse 16-lane row -> 0..7 swap with 15..8 -> xor 8 in 1cy!!).
// TOTAL: 4 cycles, ZERO ds_bpermute, ALL 16 lanes receive the EXACT sum!
__device__ __forceinline__ float sub16_allsum_dpp(float v) {
    v = dpp_add<0xB1>(v);  // xor 1 (all quads agree on pairs)
    v = dpp_add<0x4E>(v);  // xor 2 (all 4 lanes in each quad agree!)
    v = dpp_add<0x141>(v); // row_half_mirror: swaps [0..3] <-> [7..4] -> all 8 lanes agree!
    v = dpp_add<0x140>(v); // row_mirror: swaps [0..7] <-> [15..8] -> all 16 lanes agree!
    return v;
}

// 1-cycle DPP wave64 all-sum (all 64 lanes get the exact sum!)
__device__ __forceinline__ float wave64_allsum_dpp(float v) {
    v = sub16_allsum_dpp(v);
    float s0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
    float s1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
    float s2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 32));
    float s3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 48));
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ float readlane_f32(float v, int lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), lane));
}

__device__ __forceinline__ float conv1d_k4_step(
    uint16_t& c0, uint16_t& c1, uint16_t& c2,
    uint16_t x_cur_u16, const uint2& w_packed
) {
    float val = bf16_to_f32(c0) * bf16_lo_to_f32(w_packed.x);
    val = fmaf(bf16_to_f32(c1), bf16_hi_to_f32(w_packed.x), val);
    val = fmaf(bf16_to_f32(c2), bf16_lo_to_f32(w_packed.y), val);
    val = fmaf(bf16_to_f32(x_cur_u16), bf16_hi_to_f32(w_packed.y), val);
    c0 = c1; c1 = c2; c2 = x_cur_u16;
    return fast_silu(val);
}

__device__ __forceinline__ Float2 conv1d_k4_eval_pair(
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t x_cur, const uint2& w0, const uint2& w1
) {
    const Float2 wt0 = {bf16_lo_to_f32(w0.x), bf16_lo_to_f32(w1.x)};
    const Float2 wt1 = {bf16_hi_to_f32(w0.x), bf16_hi_to_f32(w1.x)};
    const Float2 wt2 = {bf16_lo_to_f32(w0.y), bf16_lo_to_f32(w1.y)};
    const Float2 wt3 = {bf16_hi_to_f32(w0.y), bf16_hi_to_f32(w1.y)};
    Float2 val = unpack_u32_bf16x2_f2(c0) * wt0;
    val = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(c1), wt1, val);
    val = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(c2), wt2, val);
    val = __builtin_elementwise_fma(unpack_u32_bf16x2_f2(x_cur), wt3, val);
    return {fast_silu(val[0]), fast_silu(val[1])};
}

// ============================================================================
// 1. Decode/Verify Fused Conv1d + L2Norm + Gated Delta Rule
//    - 0 VGPR spills (__launch_bounds__(64, 4))
//    - 1-cycle DPP reductions (0 ds_bpermute) + hardware v_exp_f32
//    - Streaming nt_store_f4 / nt_load_f4 on 1 MiB/layer SSM state pool
// ============================================================================
template <int NT_SSM>
__global__ __launch_bounds__(64, 4)
void gdn_fused_conv_delta_v4_kernel(
    const uint16_t* __restrict__ qkvz_ab_bf16,
    int32_t                      in_proj_rows,
    const uint2*    __restrict__ conv1d_w_u2,
    const float*    __restrict__ neg_exp_A_f32,
    const float*    __restrict__ dt_bias_f32,
    const int32_t*  __restrict__ req_slots,
    const int32_t*  __restrict__ q_start_loc,
    int32_t                      qlen_uniform,
    int32_t                      k_heads_local,
    int32_t                      v_heads_local,
    int32_t                      state_pool_slots,
    uint16_t*       __restrict__ conv_state_pool,
    float*          __restrict__ ssm_state_pool,
    const int32_t*  __restrict__ committed_slot,
    int32_t                      prefill_mode,
    uint16_t*       __restrict__ core_out_bf16
) {
    const int vt    = blockIdx.x;  // 0..31 -> V cols [vt*4 .. vt*4+3]
    const int hv    = blockIdx.y;  // 0..v_heads_local-1
    const int r     = blockIdx.z;  // 0..num_reqs-1
    const int lane  = threadIdx.x; // 0..63
    const int v_sub = lane >> 4;   // 0..3
    const int k_sub = lane & 15;   // 0..15

    const int req_slot  = req_slots[r];
    const int tok_start = (q_start_loc != nullptr) ? q_start_loc[r]     : (r * qlen_uniform);
    const int tok_end   = (q_start_loc != nullptr) ? q_start_loc[r + 1] : (tok_start + qlen_uniform);
    const int req_len   = tok_end - tok_start;
    if (req_slot < 0 || tok_start < 0 || req_len <= 0) return;

    const int kd_l           = k_heads_local * 128;
    const int vd_l           = v_heads_local * 128;
    const int conv_dim_local = 2 * kd_l + vd_l;
    const int v_per_k        = v_heads_local / k_heads_local;
    const int hk             = hv / v_per_k;
    const bool owns_qk_write = (vt == 0) && ((hv % v_per_k) == 0);
    const int v_col          = vt * 4 + v_sub;

    const int d2    = lane * 2; // adjacent pair [d2, d2+1] -> coalesced uint32_t Q/K & conv_state!
    const int q_ch2 = hk * 128 + d2;
    const int k_ch2 = kd_l + hk * 128 + d2;
    const int v_ch  = 2 * kd_l + hv * 128 + v_col;
    const int a_col = 2 * kd_l + 2 * vd_l + hv;
    const int b_col = 2 * kd_l + 2 * vd_l + v_heads_local + hv;

    const uint2 wq0 = conv1d_w_u2[q_ch2];
    const uint2 wq1 = conv1d_w_u2[q_ch2 + 1];
    const uint2 wk0 = conv1d_w_u2[k_ch2];
    const uint2 wk1 = conv1d_w_u2[k_ch2 + 1];
    const uint2 wv  = (k_sub == 0) ? conv1d_w_u2[v_ch] : make_uint2(0u, 0u);

    const float neg_exp_a = neg_exp_A_f32[hv];
    const float dt_b      = dt_bias_f32[hv];

    constexpr int64_t kSHeadStride = 128LL * 128LL;
    const int64_t s_slot_stride    = int64_t(v_heads_local) * kSHeadStride;
    const int64_t s_req_base       = int64_t(req_slot) * int64_t(state_pool_slots) * s_slot_stride;
    const int64_t s_cta_base       = s_req_base + int64_t(hv) * kSHeadStride + int64_t(vt) * 512;
    const int     s_lane_f4_off    = v_sub * 32 + k_sub;
    const int64_t c_slot_stride    = int64_t(conv_dim_local) * 3LL;
    const int64_t c_req_base       = int64_t(req_slot) * int64_t(state_pool_slots) * c_slot_stride;
    int base_slot = (prefill_mode == 1) ? 0 : (committed_slot[req_slot] % state_pool_slots);
    if (base_slot < 0) base_slot += state_pool_slots;

    __shared__ float4 s_q_f4[32];
    __shared__ float4 s_k_f4[32];
    __shared__ float  s_v[4];
    float* s_q = reinterpret_cast<float*>(s_q_f4);
    float* s_k = reinterpret_cast<float*>(s_k_f4);

    Float2 sa0 = {0.0f, 0.0f}, sa1 = {0.0f, 0.0f};
    Float2 sb0 = {0.0f, 0.0f}, sb1 = {0.0f, 0.0f};
    uint32_t cq_t0 = 0u, cq_t1 = 0u, cq_t2 = 0u;
    uint32_t ck_t0 = 0u, ck_t1 = 0u, ck_t2 = 0u;
    uint16_t cv_0  = 0u, cv_1  = 0u, cv_2  = 0u;

    if (prefill_mode != 1) {
        const float4* s_in_f4 = reinterpret_cast<const float4*>(
            ssm_state_pool + s_cta_base + int64_t(base_slot) * s_slot_stride);
        const float4 sa_v = NT_SSM ? nt_load_f4(&s_in_f4[s_lane_f4_off])      : s_in_f4[s_lane_f4_off];
        const float4 sb_v = NT_SSM ? nt_load_f4(&s_in_f4[s_lane_f4_off + 16]) : s_in_f4[s_lane_f4_off + 16];
        sa0 = {sa_v.x, sa_v.y}; sa1 = {sa_v.z, sa_v.w};
        sb0 = {sb_v.x, sb_v.y}; sb1 = {sb_v.z, sb_v.w};

        const uint16_t* c_in = conv_state_pool + c_req_base + int64_t(base_slot) * c_slot_stride;
        // Coalesced 3 x uint32_t (12 contiguous bytes = 6 BF16 taps for [d2, d2+1]) + v_perm_b32 unpack!
        const uint32_t* qp = reinterpret_cast<const uint32_t*>(c_in + int64_t(q_ch2) * 3);
        const uint32_t* kp = reinterpret_cast<const uint32_t*>(c_in + int64_t(k_ch2) * 3);
        const uint32_t qp0 = qp[0], qp1 = qp[1], qp2 = qp[2];
        const uint32_t kp0 = kp[0], kp1 = kp[1], kp2 = kp[2];
        cq_t0 = __builtin_amdgcn_perm(qp1, qp0, 0x07060100u);
        cq_t1 = __builtin_amdgcn_perm(qp2, qp0, 0x05040302u);
        cq_t2 = __builtin_amdgcn_perm(qp2, qp1, 0x07060100u);
        ck_t0 = __builtin_amdgcn_perm(kp1, kp0, 0x07060100u);
        ck_t1 = __builtin_amdgcn_perm(kp2, kp0, 0x05040302u);
        ck_t2 = __builtin_amdgcn_perm(kp2, kp1, 0x07060100u);
        if (k_sub == 0) {
            const int v_off = v_ch * 3;
            cv_0 = c_in[v_off + 0]; cv_1 = c_in[v_off + 1]; cv_2 = c_in[v_off + 2];
        }
    }

    constexpr float kInvSqrt128 = 0.08838834764831845f;

    for (int j = 0; j < req_len; ++j) {
        const int tok = tok_start + j;
        const uint16_t* row = qkvz_ab_bf16 + int64_t(tok) * in_proj_rows;

        const uint32_t xq_cur = *reinterpret_cast<const uint32_t*>(row + q_ch2);
        const uint32_t xk_cur = *reinterpret_cast<const uint32_t*>(row + k_ch2);
        const float a_f32     = bf16_to_f32(row[a_col]);
        const float b_f32     = bf16_to_f32(row[b_col]);

        const Float2 qv = conv1d_k4_eval_pair(cq_t0, cq_t1, cq_t2, xq_cur, wq0, wq1);
        cq_t0 = cq_t1; cq_t1 = cq_t2; cq_t2 = xq_cur;

        const Float2 kv_c = conv1d_k4_eval_pair(ck_t0, ck_t1, ck_t2, xk_cur, wk0, wk1);
        ck_t0 = ck_t1; ck_t1 = ck_t2; ck_t2 = xk_cur;

        if (k_sub == 0) {
            s_v[v_sub] = conv1d_k4_step(cv_0, cv_1, cv_2, row[v_ch], wv);
        }

        // Zero-LDS 1-cycle DPP wave64 all-sum!
        const Float2 qv_sq = qv * qv;
        const Float2 kv_sq = kv_c * kv_c;
        const float q_sq  = wave64_allsum_dpp(qv_sq[0] + qv_sq[1]);
        const float k_sq  = wave64_allsum_dpp(kv_sq[0] + kv_sq[1]);
        const float q_inv = rsqrtf(q_sq + 1.0e-6f) * kInvSqrt128;
        const float k_inv = rsqrtf(k_sq + 1.0e-6f);

        const float beta  = fast_sigmoid(b_f32);
        const float log_g = fmaxf(neg_exp_a * fast_softplus(a_f32 + dt_b), -104.0f);
        const float decay = fast_expf(log_g);

        reinterpret_cast<float2*>(s_q)[lane] = make_float2(qv[0] * q_inv, qv[1] * q_inv);
        reinterpret_cast<float2*>(s_k)[lane] = make_float2(kv_c[0] * k_inv, kv_c[1] * k_inv);
        __builtin_amdgcn_wave_barrier();

        const float4 ka   = s_k_f4[k_sub];
        const float4 kb   = s_k_f4[16 + k_sub];
        const float v_val = s_v[v_sub];

        // 2x-throughput packed FP32 (v_pk_mul_f32 / v_pk_fma_f32) decay + matvec + rank-1 update!
        const Float2 decay2 = {decay, decay};
        sa0 *= decay2; sa1 *= decay2;
        sb0 *= decay2; sb1 *= decay2;

        const Float2 ka0 = {ka.x, ka.y}, ka1 = {ka.z, ka.w};
        const Float2 kb0 = {kb.x, kb.y}, kb1 = {kb.z, kb.w};
        const Float2 kv_a = __builtin_elementwise_fma(sa1, ka1, sa0 * ka0);
        const Float2 kv_b = __builtin_elementwise_fma(sb1, kb1, sb0 * kb0);
        const Float2 kv2  = kv_a + kv_b;
        const float kv    = sub16_allsum_dpp(kv2[0] + kv2[1]);

        const float delta   = (v_val - kv) * beta;
        const Float2 delta2 = {delta, delta};

        sa0 = __builtin_elementwise_fma(ka0, delta2, sa0);
        sa1 = __builtin_elementwise_fma(ka1, delta2, sa1);
        const float4 qa = s_q_f4[k_sub];

        sb0 = __builtin_elementwise_fma(kb0, delta2, sb0);
        sb1 = __builtin_elementwise_fma(kb1, delta2, sb1);
        const float4 qb = s_q_f4[16 + k_sub];

        const Float2 qa0 = {qa.x, qa.y}, qa1 = {qa.z, qa.w};
        const Float2 qb0 = {qb.x, qb.y}, qb1 = {qb.z, qb.w};
        const Float2 o_a = __builtin_elementwise_fma(sa1, qa1, sa0 * qa0);
        const Float2 o_b = __builtin_elementwise_fma(sb1, qb1, sb0 * qb0);
        const Float2 o2  = o_a + o_b;
        const float o    = sub16_allsum_dpp(o2[0] + o2[1]);

        if (k_sub == 0) {
            core_out_bf16[int64_t(tok) * vd_l + int64_t(hv) * 128 + v_col] = f32_to_bf16_rne(o);
        }

        if (prefill_mode == 0) {
            const int dst_slot = (base_slot + 1 + j) % state_pool_slots;
            float4* s_out_f4 = reinterpret_cast<float4*>(
                ssm_state_pool + s_cta_base + int64_t(dst_slot) * s_slot_stride);
            if constexpr (NT_SSM) {
                nt_store_f4(&s_out_f4[s_lane_f4_off],      make_float4(sa0[0], sa0[1], sa1[0], sa1[1]));
                nt_store_f4(&s_out_f4[s_lane_f4_off + 16], make_float4(sb0[0], sb0[1], sb1[0], sb1[1]));
            } else {
                s_out_f4[s_lane_f4_off]      = make_float4(sa0[0], sa0[1], sa1[0], sa1[1]);
                s_out_f4[s_lane_f4_off + 16] = make_float4(sb0[0], sb0[1], sb1[0], sb1[1]);
            }

            uint16_t* c_out = conv_state_pool + c_req_base + int64_t(dst_slot) * c_slot_stride;
            if (owns_qk_write) {
                uint32_t* qd = reinterpret_cast<uint32_t*>(c_out + int64_t(q_ch2) * 3);
                uint32_t* kd = reinterpret_cast<uint32_t*>(c_out + int64_t(k_ch2) * 3);
                qd[0] = __builtin_amdgcn_perm(cq_t1, cq_t0, 0x05040100u);
                qd[1] = __builtin_amdgcn_perm(cq_t0, cq_t2, 0x07060100u);
                qd[2] = __builtin_amdgcn_perm(cq_t2, cq_t1, 0x07060302u);
                kd[0] = __builtin_amdgcn_perm(ck_t1, ck_t0, 0x05040100u);
                kd[1] = __builtin_amdgcn_perm(ck_t0, ck_t2, 0x07060100u);
                kd[2] = __builtin_amdgcn_perm(ck_t2, ck_t1, 0x07060302u);
            }
            if (k_sub == 0) {
                const int v_off = v_ch * 3;
                c_out[v_off + 0] = cv_0; c_out[v_off + 1] = cv_1; c_out[v_off + 2] = cv_2;
            }
        }
    }

    if (prefill_mode != 0) {
        const int dst_slot = (prefill_mode == 1 || state_pool_slots < 2) ? 0 : ((base_slot == 0) ? 1 : 0);
        float4* s_out_f4 = reinterpret_cast<float4*>(
            ssm_state_pool + s_cta_base + int64_t(dst_slot) * s_slot_stride);
        nt_store_f4(&s_out_f4[s_lane_f4_off],      make_float4(sa0[0], sa0[1], sa1[0], sa1[1]));
        nt_store_f4(&s_out_f4[s_lane_f4_off + 16], make_float4(sb0[0], sb0[1], sb1[0], sb1[1]));

        uint16_t* c_out = conv_state_pool + c_req_base + int64_t(dst_slot) * c_slot_stride;
        if (owns_qk_write) {
            uint32_t* qd = reinterpret_cast<uint32_t*>(c_out + int64_t(q_ch2) * 3);
            uint32_t* kd = reinterpret_cast<uint32_t*>(c_out + int64_t(k_ch2) * 3);
            qd[0] = __builtin_amdgcn_perm(cq_t1, cq_t0, 0x05040100u);
            qd[1] = __builtin_amdgcn_perm(cq_t0, cq_t2, 0x07060100u);
            qd[2] = __builtin_amdgcn_perm(cq_t2, cq_t1, 0x07060302u);
            kd[0] = __builtin_amdgcn_perm(ck_t1, ck_t0, 0x05040100u);
            kd[1] = __builtin_amdgcn_perm(ck_t0, ck_t2, 0x07060100u);
            kd[2] = __builtin_amdgcn_perm(ck_t2, ck_t1, 0x07060302u);
        }
        if (k_sub == 0) {
            const int v_off = v_ch * 3;
            c_out[v_off + 0] = cv_0; c_out[v_off + 1] = cv_1; c_out[v_off + 2] = cv_2;
        }
    }
}

// ============================================================================
// 2. Vectorized Gated RMSNorm (activation="sigmoid")
//    Packed uint32_t (bf16x2) loads/stores (256B coalesced!) + 1-cycle DPP + v_exp_f32
// ============================================================================
__global__ __launch_bounds__(64, 8)
void gdn_gated_rmsnorm_sigmoid_v4_kernel(
    const uint16_t* __restrict__ core_out_bf16,
    const uint16_t* __restrict__ qkvz_ab_bf16,
    int32_t                      in_proj_rows,
    int32_t                      z_col_offset,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t*       __restrict__ out_bf16,
    int32_t                      v_heads_local,
    float                        eps
) {
    const int tok  = blockIdx.x;
    const int hv   = blockIdx.y;
    const int lane = threadIdx.x; // 0..63 -> channels [lane*2, lane*2+1]
    const int d2   = lane * 2;

    const int64_t vd_l     = int64_t(v_heads_local) * 128;
    const int64_t head_off = int64_t(tok) * vd_l + int64_t(hv) * 128;
    const int64_t z_off    = int64_t(tok) * in_proj_rows + z_col_offset + int64_t(hv) * 128;

    const uint32_t xp = *reinterpret_cast<const uint32_t*>(core_out_bf16 + head_off + d2);
    const uint32_t wp = *reinterpret_cast<const uint32_t*>(norm_w_bf16 + d2);
    const uint32_t zp = *reinterpret_cast<const uint32_t*>(qkvz_ab_bf16 + z_off + d2);

    const float x0 = bf16_lo_to_f32(xp);
    const float x1 = bf16_hi_to_f32(xp);
    const float sq = wave64_allsum_dpp(x0 * x0 + x1 * x1);
    const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);

    const float xn0 = bf16_to_f32(f32_to_bf16_rne(x0 * inv_rms));
    const float xn1 = bf16_to_f32(f32_to_bf16_rne(x1 * inv_rms));
    const float y0  = bf16_lo_to_f32(wp) * xn0 * fast_sigmoid(bf16_lo_to_f32(zp));
    const float y1  = bf16_hi_to_f32(wp) * xn1 * fast_sigmoid(bf16_hi_to_f32(zp));

    *reinterpret_cast<uint32_t*>(out_bf16 + head_off + d2) = f32x2_to_bf16x2_rne(y0, y1);
}

// ============================================================================
// 3. Turbo V4 BF16-MFMA + Exact FP32 Block-Schur + Decoupled-S_chunk WY Prefill (BT=64)
// ============================================================================
namespace wy_v4 {

struct ScratchLayout {
    size_t off_q, off_k, off_v, off_w, off_schunk, off_gcum, total_bytes;
};

static inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

static inline ScratchLayout compute_layout(int32_t max_tokens, int32_t k_heads, int32_t v_heads) {
    ScratchLayout L{};
    if (max_tokens <= 0 || v_heads <= 0) return L;
    const int32_t kh = (k_heads > 0) ? k_heads : v_heads;
    const size_t nc       = size_t((max_tokens + 63) / 64);
    const size_t padded_T = nc * 64;
    size_t cur = 0;
    L.off_q      = cur; cur = align256(cur + size_t(kh)      * padded_T * 128 * 2);
    L.off_k      = cur; cur = align256(cur + size_t(kh)      * padded_T * 128 * 2);
    L.off_v      = cur; cur = align256(cur + size_t(v_heads) * padded_T * 128 * 2);
    L.off_w      = cur; cur = align256(cur + size_t(v_heads) * padded_T * 128 * 2);
    L.off_schunk = cur; cur = align256(cur + size_t(v_heads) * nc * 128 * 128 * 2);
    L.off_gcum   = cur; cur = align256(cur + size_t(v_heads) * padded_T * 4);
    L.total_bytes = cur;
    return L;
}

// Stage 1 V4: Packed uint32_t (bf16x2) Sliding-Window Conv1d + L2Norm (0 LDS, 0 spills!)
// Each lane owns 2 ADJACENT channels [lane*2, lane*2+1] -> 1 coalesced 256B dword load/store!
__global__ __launch_bounds__(256, 4)
void gdn_wy_s1_prep_v4_kernel(
    const uint16_t* __restrict__ qkvz_ab_bf16,
    int32_t                      in_proj_rows,
    const uint2*    __restrict__ conv1d_w_u2,
    int32_t                      req_slot,
    int32_t                      seq_len,
    int32_t                      padded_T,
    int32_t                      nc,
    int32_t                      k_heads_local,
    int32_t                      v_heads_local,
    int32_t                      state_pool_slots,
    uint16_t*       __restrict__ conv_state_pool,
    const int32_t*  __restrict__ committed_slot,
    int32_t                      prefill_mode,
    uint16_t*       __restrict__ Q_out,
    uint16_t*       __restrict__ K_out,
    uint16_t*       __restrict__ V_out)
{
    const int c    = int(blockIdx.x);
    const int hv   = int(blockIdx.y);
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;

    const int kd_l           = k_heads_local * 128;
    const int vd_l           = v_heads_local * 128;
    const int conv_dim_local = 2 * kd_l + vd_l;
    const int v_per_k        = v_heads_local / k_heads_local;
    const int hk             = hv / v_per_k;
    const bool owns_qk       = ((hv % v_per_k) == 0);

    const int d2    = lane * 2; // 0, 2, ..., 126
    const int v_ch  = 2 * kd_l + hv * 128 + d2;
    const int q_ch  = hk * 128 + d2;
    const int k_ch  = kd_l + hk * 128 + d2;

    const int64_t c_slot_stride = int64_t(conv_dim_local) * 3LL;
    const int64_t c_req_base    = int64_t(req_slot) * int64_t(state_pool_slots) * c_slot_stride;
    int base_slot = (prefill_mode == 1) ? 0 : (committed_slot[req_slot] % state_pool_slots);
    if (base_slot < 0) base_slot += state_pool_slots;
    const uint16_t* c_in        = conv_state_pool + c_req_base + int64_t(base_slot) * c_slot_stride;

    auto load_tap2 = [&](int idx, int ch) -> uint32_t {
        if (idx >= 0) {
            return (idx < seq_len)
                ? *reinterpret_cast<const uint32_t*>(qkvz_ab_bf16 + int64_t(idx) * in_proj_rows + ch)
                : 0u;
        }
        if (prefill_mode == 1) return 0u;
        const int off = idx + 3;
        return uint32_t(c_in[int64_t(ch) * 3 + off]) | (uint32_t(c_in[int64_t(ch + 1) * 3 + off]) << 16);
    };

    const int tok_start = c * 64 + wave * 16;
    const int tok_end   = (tok_start + 16 < seq_len) ? (tok_start + 16) : seq_len;
    const int64_t hv_off = int64_t(hv) * padded_T;
    const int64_t hk_off = int64_t(hk) * padded_T;

    if (tok_start < tok_end) {
        const uint2 wv0 = conv1d_w_u2[v_ch];
        const uint2 wv1 = conv1d_w_u2[v_ch + 1];
        uint32_t cv0 = load_tap2(tok_start - 3, v_ch);
        uint32_t cv1 = load_tap2(tok_start - 2, v_ch);
        uint32_t cv2 = load_tap2(tok_start - 1, v_ch);

        if (owns_qk) {
            const uint2 wq0 = conv1d_w_u2[q_ch], wq1 = conv1d_w_u2[q_ch + 1];
            const uint2 wk0 = conv1d_w_u2[k_ch], wk1 = conv1d_w_u2[k_ch + 1];
            uint32_t cq0 = load_tap2(tok_start - 3, q_ch), cq1 = load_tap2(tok_start - 2, q_ch), cq2 = load_tap2(tok_start - 1, q_ch);
            uint32_t ck0 = load_tap2(tok_start - 3, k_ch), ck1 = load_tap2(tok_start - 2, k_ch), ck2 = load_tap2(tok_start - 1, k_ch);
            constexpr float kInvSqrt128 = 0.08838834764831845f;

            for (int tok = tok_start; tok < tok_end; ++tok) {
                const uint16_t* row = qkvz_ab_bf16 + int64_t(tok) * in_proj_rows;
                const uint32_t xv = *reinterpret_cast<const uint32_t*>(row + v_ch);
                const Float2 vv = conv1d_k4_eval_pair(cv0, cv1, cv2, xv, wv0, wv1);
                cv0 = cv1; cv1 = cv2; cv2 = xv;
                *reinterpret_cast<uint32_t*>(V_out + (hv_off + tok) * 128 + d2) = f32x2_to_bf16x2_fast(vv[0], vv[1]);

                const uint32_t xq = *reinterpret_cast<const uint32_t*>(row + q_ch);
                const Float2 qv = conv1d_k4_eval_pair(cq0, cq1, cq2, xq, wq0, wq1);
                cq0 = cq1; cq1 = cq2; cq2 = xq;
                const Float2 qsq = qv * qv;
                const float q_inv = rsqrtf(wave64_allsum_dpp(qsq[0] + qsq[1]) + 1.0e-6f) * kInvSqrt128;

                const uint32_t xk = *reinterpret_cast<const uint32_t*>(row + k_ch);
                const Float2 kv = conv1d_k4_eval_pair(ck0, ck1, ck2, xk, wk0, wk1);
                ck0 = ck1; ck1 = ck2; ck2 = xk;
                const Float2 ksq = kv * kv;
                const float k_inv = rsqrtf(wave64_allsum_dpp(ksq[0] + ksq[1]) + 1.0e-6f);

                const int64_t qk_o = (hk_off + tok) * 128 + d2;
                *reinterpret_cast<uint32_t*>(Q_out + qk_o) = f32x2_to_bf16x2_fast(qv[0] * q_inv, qv[1] * q_inv);
                *reinterpret_cast<uint32_t*>(K_out + qk_o) = f32x2_to_bf16x2_fast(kv[0] * k_inv, kv[1] * k_inv);
            }
        } else {
            for (int tok = tok_start; tok < tok_end; ++tok) {
                const uint16_t* row = qkvz_ab_bf16 + int64_t(tok) * in_proj_rows;
                const uint32_t xv = *reinterpret_cast<const uint32_t*>(row + v_ch);
                const Float2 vv = conv1d_k4_eval_pair(cv0, cv1, cv2, xv, wv0, wv1);
                cv0 = cv1; cv1 = cv2; cv2 = xv;
                *reinterpret_cast<uint32_t*>(V_out + (hv_off + tok) * 128 + d2) = f32x2_to_bf16x2_fast(vv[0], vv[1]);
            }
        }
    }

    if (c == nc - 1 && wave == 0) {
        for (int tok = seq_len; tok < padded_T; ++tok) {
            *reinterpret_cast<uint32_t*>(V_out + (hv_off + tok) * 128 + d2) = 0u;
            if (owns_qk) {
                const int64_t qk_o = (hk_off + tok) * 128 + d2;
                *reinterpret_cast<uint32_t*>(Q_out + qk_o) = 0u;
                *reinterpret_cast<uint32_t*>(K_out + qk_o) = 0u;
            }
        }
        const int dst_slot = (prefill_mode == 1 || state_pool_slots < 2) ? 0 : ((base_slot == 0) ? 1 : 0);
        uint16_t* c_out = conv_state_pool + c_req_base + int64_t(dst_slot) * c_slot_stride;
        auto store_final2 = [&](int ch) {
            const uint32_t t0 = load_tap2(seq_len - 3, ch);
            const uint32_t t1 = load_tap2(seq_len - 2, ch);
            const uint32_t t2 = load_tap2(seq_len - 1, ch);
            uint32_t* dst32 = reinterpret_cast<uint32_t*>(c_out + int64_t(ch) * 3);
            dst32[0] = __builtin_amdgcn_perm(t1, t0, 0x05040100u);
            dst32[1] = __builtin_amdgcn_perm(t0, t2, 0x07060100u);
            dst32[2] = __builtin_amdgcn_perm(t2, t1, 0x07060302u);
        };
        store_final2(v_ch);
        if (owns_qk) {
            store_final2(q_ch);
            store_final2(k_ch);
        }
    }
}

union S2MainSmem {
    uint16_t k_full[64][132];
    float    T[64][66];
    uint16_t tile_T[64][68];
};
union S2AuxSmem {
    float    tmp32[32][34];
    uint16_t t_bf16[64][68];
};

// Stage 2 V4: Exact FP32 4-Wave Block-Schur (I+A)^-1 + BF16-MFMA K@K^T, W & U
__global__ __launch_bounds__(256, 2)
void gdn_wy_s2_solve_v4_kernel(
    const uint16_t* __restrict__ qkvz_ab_bf16,
    int32_t                      in_proj_rows,
    const float*    __restrict__ neg_exp_A_f32,
    const float*    __restrict__ dt_bias_f32,
    int32_t                      seq_len,
    int32_t                      k_heads_local,
    int32_t                      v_heads_local,
    const uint16_t* __restrict__ K_in,
    uint16_t*       __restrict__ V_inout,
    float*          __restrict__ g_cum_out,
    uint16_t*       __restrict__ W_out,
    int32_t                      padded_T)
{
    const int c = int(blockIdx.x), hv = int(blockIdx.y), tid = int(threadIdx.x);
    const int wave = tid >> 6, lane = tid & 63, lcol = lane & 15, lgrp = lane >> 4;
    const int v_per_k = v_heads_local / k_heads_local;
    const int hk = hv / v_per_k;

    __shared__ S2MainSmem s_main;
    __shared__ S2AuxSmem  s_aux;
    __shared__ float      s_g[64];
    __shared__ float      s_beta[64];

    const int64_t hv_t0 = int64_t(hv) * padded_T + int64_t(c) * 64;
    const int64_t hk_t0 = int64_t(hk) * padded_T + int64_t(c) * 64;
    const uint16_t* K_c = K_in      + hk_t0 * 128;
    uint16_t*       V_c = V_inout   + hv_t0 * 128;
    uint16_t*       W_c = W_out     + hv_t0 * 128;
    float*          g_c = g_cum_out + hv_t0;

    if (wave == 0) {
        const float neg_exp_a = neg_exp_A_f32[hv], dt_b = dt_bias_f32[hv];
        const int kd_l = k_heads_local * 128, vd_l = v_heads_local * 128;
        const int a_col = 2 * kd_l + 2 * vd_l + hv;
        const int b_col = a_col + v_heads_local;
        const int t = c * 64 + lane;
        float log_g = 0.0f, bv = 0.0f;
        if (t < seq_len) {
            const uint16_t* row = qkvz_ab_bf16 + int64_t(t) * in_proj_rows;
            bv    = fast_sigmoid(bf16_to_f32(row[b_col]));
            log_g = fmaxf(neg_exp_a * fast_softplus(bf16_to_f32(row[a_col]) + dt_b), -104.0f);
        }
        s_beta[lane] = bv;
        float x = log_g;
        #pragma unroll
        for (int off = 1; off < 64; off <<= 1) {
            float y = __shfl_up(x, off, 64);
            if (lane >= off) x += y;
        }
        s_g[lane] = x;
        g_c[lane] = x;
    }

    // Load K_c [64, 128] into s_main.k_full (4 x uint4 per thread)
    {
        const int r0 = tid >> 4, c8 = (tid & 15) * 8;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rr = p * 16 + r0;
            *reinterpret_cast<uint4*>(&s_main.k_full[rr][c8]) =
                *reinterpret_cast<const uint4*>(&K_c[rr * 128 + c8]);
        }
    }
    __syncthreads();

    // Strictly lower-triangular 16x16 tiles of K @ K^T (10 tiles across 4 waves)
    int tile_m[3] = {0,0,0}, tile_n[3] = {0,0,0}, num_tiles = 2;
    if      (wave == 0) { tile_m[0]=0; tile_n[0]=0; tile_m[1]=3; tile_n[1]=0; tile_m[2]=3; tile_n[2]=1; num_tiles=3; }
    else if (wave == 1) { tile_m[0]=1; tile_n[0]=0; tile_m[1]=1; tile_n[1]=1; tile_m[2]=3; tile_n[2]=2; num_tiles=3; }
    else if (wave == 2) { tile_m[0]=2; tile_n[0]=0; tile_m[1]=2; tile_n[1]=1; }
    else                { tile_m[0]=2; tile_n[0]=2; tile_m[1]=3; tile_n[1]=3; }

    f32x4_t acc[3] = {{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    for (int t = 0; t < num_tiles; ++t) {
        const int it = tile_m[t] * 16, jt = tile_n[t] * 16;
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            bf16x4_t a = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.k_full[it + lcol][ks + lgrp * 4]));
            bf16x4_t b = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.k_full[jt + lcol][ks + lgrp * 4]));
            acc[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, acc[t], 0, 0, 0);
        }
    }
    __syncthreads();

    // Populate s_main.T = A (strictly lower triangular: beta_i * exp(g_i - g_j) * (K_i . K_j))
    for (int idx = tid; idx < 64 * 64; idx += 256) {
        s_main.T[idx >> 6][idx & 63] = 0.0f;
    }
    __syncthreads();

    for (int t = 0; t < num_tiles; ++t) {
        const int col = tile_n[t] * 16 + lcol;
        const float g_j = s_g[col];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = tile_m[t] * 16 + lgrp * 4 + r;
            if (col < row) {
                s_main.T[row][col] = s_beta[row] * fast_expf(s_g[row] - g_j) * acc[t][r];
            } else if (col == row) {
                s_main.T[row][col] = 1.0f;
            }
        }
    }
    __syncthreads();

    // Exact FP32 4-Wave Block-Schur (I + A)^-1:
    // Step 1: 4 waves invert four 16x16 diagonal blocks in parallel
    {
        const int b0 = wave * 16;
        const int c_lo = lane & 15; // 0..15 (active for lane < 16)
        // Each of 4 sub-lanes? Better: 16 lanes hold column c_lo of current row
        if (lane < 16) {
            for (int i = 1; i < 16; ++i) {
                float a_ic = (c_lo < i) ? s_main.T[b0 + i][b0 + c_lo] : 0.0f;
                float sum = 0.0f;
                for (int k = 0; k < i; ++k) {
                    const float a_ik = readlane_f32(a_ic, k);
                    if (c_lo <= k) {
                        const float t_kc = (k == c_lo) ? 1.0f : s_main.T[b0 + k][b0 + c_lo];
                        sum = fmaf(a_ik, t_kc, sum);
                    }
                }
                if (c_lo < i) s_main.T[b0 + i][b0 + c_lo] = -sum;
            }
        }
    }
    __syncthreads();

    // Step 2: 2 off-diagonal 16x16 blocks (T10 = -D1 * A10 * D0, T32 = -D3 * A32 * D2)
    // Exact FP32 MFMA (v_mfma_f32_16x16x4f32, matching gdp.hip)!
    if (wave == 0 || wave == 1) {
        const int row_b = (wave == 0) ? 16 : 48;
        const int col_b = (wave == 0) ? 0  : 32;
        f32x4_t m = {0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 16; ks += 4) {
            m = __builtin_amdgcn_mfma_f32_16x16x4f32(
                s_main.T[row_b + lcol][col_b + ks + lgrp],
                s_main.T[col_b + ks + lgrp][col_b + lcol], m, 0, 0, 0);
        }
        const int dst_r = (wave == 0) ? 0 : 16;
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_aux.tmp32[dst_r + lgrp * 4 + r][lcol] = m[r];
    }
    __syncthreads();
    if (wave == 0 || wave == 1) {
        const int row_b = (wave == 0) ? 16 : 48;
        const int col_b = (wave == 0) ? 0  : 32;
        const int src_r = (wave == 0) ? 0  : 16;
        f32x4_t t = {0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 16; ks += 4) {
            t = __builtin_amdgcn_mfma_f32_16x16x4f32(
                s_main.T[row_b + lcol][row_b + ks + lgrp],
                s_aux.tmp32[src_r + ks + lgrp][lcol], t, 0, 0, 0);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_main.T[row_b + lgrp * 4 + r][col_b + lcol] = -t[r];
    }
    __syncthreads();

    // Step 3: 32x32 bottom-left Schur block: T_BL = -D_B * A_BL * D_T (exact FP32 MFMA across 4 waves!)
    {
        const int br = wave >> 1, bc = wave & 1;
        f32x4_t m = {0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 4) {
            m = __builtin_amdgcn_mfma_f32_16x16x4f32(
                s_main.T[32 + br * 16 + lcol][ks + lgrp],
                s_main.T[ks + lgrp][bc * 16 + lcol], m, 0, 0, 0);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_aux.tmp32[br * 16 + lgrp * 4 + r][bc * 16 + lcol] = m[r];
        __syncthreads();

        f32x4_t t = {0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 4) {
            t = __builtin_amdgcn_mfma_f32_16x16x4f32(
                s_main.T[32 + br * 16 + lcol][32 + ks + lgrp],
                s_aux.tmp32[ks + lgrp][bc * 16 + lcol], t, 0, 0, 0);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) s_main.T[32 + br * 16 + lgrp * 4 + r][bc * 16 + lcol] = -t[r];
    }
    if (tid < 64) s_g[tid] = s_beta[tid] * fast_expf(s_g[tid]);
    __syncthreads();

    // Convert exact FP32 s_main.T -> BF16 s_aux.t_bf16[64][68]
    for (int idx = tid; idx < 64 * 64; idx += 256) {
        const int r = idx >> 6, col = idx & 63;
        s_aux.t_bf16[r][col] = f32_to_bf16_fast(s_main.T[r][col]);
    }
    __syncthreads();

    const int k_end = (wave + 1) * 16;

    // W = T @ diag(beta * exp(g)) @ K  (2 passes of 64 cols, coalesced uint4 stores via LDS staging!)
    #pragma unroll
    for (int d_blk = 0; d_blk < 128; d_blk += 64) {
        const int r0 = tid >> 3, c8 = (tid & 7) * 8;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 32 + r0;
            const float sc = s_g[rr];
            const uint4 kv = *reinterpret_cast<const uint4*>(&K_c[rr * 128 + d_blk + c8]);
            s_main.tile_T[c8 + 0][rr] = f32_to_bf16_fast(bf16_lo_to_f32(kv.x) * sc);
            s_main.tile_T[c8 + 1][rr] = f32_to_bf16_fast(bf16_hi_to_f32(kv.x) * sc);
            s_main.tile_T[c8 + 2][rr] = f32_to_bf16_fast(bf16_lo_to_f32(kv.y) * sc);
            s_main.tile_T[c8 + 3][rr] = f32_to_bf16_fast(bf16_hi_to_f32(kv.y) * sc);
            s_main.tile_T[c8 + 4][rr] = f32_to_bf16_fast(bf16_lo_to_f32(kv.z) * sc);
            s_main.tile_T[c8 + 5][rr] = f32_to_bf16_fast(bf16_hi_to_f32(kv.z) * sc);
            s_main.tile_T[c8 + 6][rr] = f32_to_bf16_fast(bf16_lo_to_f32(kv.w) * sc);
            s_main.tile_T[c8 + 7][rr] = f32_to_bf16_fast(bf16_hi_to_f32(kv.w) * sc);
        }
        __syncthreads();

        f32x4_t w0={0,0,0,0}, w1={0,0,0,0}, w2={0,0,0,0}, w3={0,0,0,0};
        for (int ks = 0; ks < k_end; ks += 16) {
            bf16x4_t a  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_aux.t_bf16[wave*16 + lcol][ks + lgrp*4]));
            bf16x4_t b0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.tile_T[0  + lcol][ks + lgrp*4]));
            bf16x4_t b1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.tile_T[16 + lcol][ks + lgrp*4]));
            bf16x4_t b2 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.tile_T[32 + lcol][ks + lgrp*4]));
            bf16x4_t b3 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.tile_T[48 + lcol][ks + lgrp*4]));
            w0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b0, w0, 0,0,0);
            w1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b1, w1, 0,0,0);
            w2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b2, w2, 0,0,0);
            w3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b3, w3, 0,0,0);
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int out_row = wave*16 + lgrp*4 + r;
            s_main.tile_T[out_row][ 0 + lcol] = f32_to_bf16_fast(w0[r]);
            s_main.tile_T[out_row][16 + lcol] = f32_to_bf16_fast(w1[r]);
            s_main.tile_T[out_row][32 + lcol] = f32_to_bf16_fast(w2[r]);
            s_main.tile_T[out_row][48 + lcol] = f32_to_bf16_fast(w3[r]);
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 32 + r0;
            const uint2 lo = *reinterpret_cast<const uint2*>(&s_main.tile_T[rr][c8 + 0]);
            const uint2 hi = *reinterpret_cast<const uint2*>(&s_main.tile_T[rr][c8 + 4]);
            *reinterpret_cast<uint4*>(&W_c[rr * 128 + d_blk + c8]) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
        __syncthreads();
    }

    // U = T @ diag(beta) @ V  (in-place into V_c, coalesced uint4 stores via LDS staging!)
    #pragma unroll
    for (int d_blk = 0; d_blk < 128; d_blk += 64) {
        const int r0 = tid >> 3, c8 = (tid & 7) * 8;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 32 + r0;
            const float sc = s_beta[rr];
            const uint4 vv = *reinterpret_cast<const uint4*>(&V_c[rr * 128 + d_blk + c8]);
            s_main.tile_T[c8 + 0][rr] = f32_to_bf16_fast(bf16_lo_to_f32(vv.x) * sc);
            s_main.tile_T[c8 + 1][rr] = f32_to_bf16_fast(bf16_hi_to_f32(vv.x) * sc);
            s_main.tile_T[c8 + 2][rr] = f32_to_bf16_fast(bf16_lo_to_f32(vv.y) * sc);
            s_main.tile_T[c8 + 3][rr] = f32_to_bf16_fast(bf16_hi_to_f32(vv.y) * sc);
            s_main.tile_T[c8 + 4][rr] = f32_to_bf16_fast(bf16_lo_to_f32(vv.z) * sc);
            s_main.tile_T[c8 + 5][rr] = f32_to_bf16_fast(bf16_hi_to_f32(vv.z) * sc);
            s_main.tile_T[c8 + 6][rr] = f32_to_bf16_fast(bf16_lo_to_f32(vv.w) * sc);
            s_main.tile_T[c8 + 7][rr] = f32_to_bf16_fast(bf16_hi_to_f32(vv.w) * sc);
        }
        __syncthreads();

        f32x4_t u0={0,0,0,0}, u1={0,0,0,0}, u2={0,0,0,0}, u3={0,0,0,0};
        for (int ks = 0; ks < k_end; ks += 16) {
            bf16x4_t a  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_aux.t_bf16[wave*16 + lcol][ks + lgrp*4]));
            bf16x4_t b0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.tile_T[0  + lcol][ks + lgrp*4]));
            bf16x4_t b1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.tile_T[16 + lcol][ks + lgrp*4]));
            bf16x4_t b2 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.tile_T[32 + lcol][ks + lgrp*4]));
            bf16x4_t b3 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.tile_T[48 + lcol][ks + lgrp*4]));
            u0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b0, u0, 0,0,0);
            u1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b1, u1, 0,0,0);
            u2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b2, u2, 0,0,0);
            u3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b3, u3, 0,0,0);
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int out_row = wave*16 + lgrp*4 + r;
            s_main.tile_T[out_row][ 0 + lcol] = f32_to_bf16_fast(u0[r]);
            s_main.tile_T[out_row][16 + lcol] = f32_to_bf16_fast(u1[r]);
            s_main.tile_T[out_row][32 + lcol] = f32_to_bf16_fast(u2[r]);
            s_main.tile_T[out_row][48 + lcol] = f32_to_bf16_fast(u3[r]);
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 32 + r0;
            const uint2 lo = *reinterpret_cast<const uint2*>(&s_main.tile_T[rr][c8 + 0]);
            const uint2 hi = *reinterpret_cast<const uint2*>(&s_main.tile_T[rr][c8 + 4]);
            *reinterpret_cast<uint4*>(&V_c[rr * 128 + d_blk + c8]) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
        __syncthreads();
    }
}

// Stage 3 V4: 32 V-cols/CTA (grid=(4, VH) -> 64 CTAs on TP2 = ZERO tail wave on 104 CUs!)
// 2x fewer HBM reads on W & K, 2x higher MFMA/LDS reuse, union s_S/s_Vnew_T -> 30,208 B LDS, 0 spills!
union S3V4SVSmem {
    uint16_t s[32][132];      // 8,448 B
    uint16_t vnew_T[32][68];  // 4,352 B
};
union S3V4WKSmem {
    uint16_t w[64][132];      // 16,896 B
    uint16_t k_T[128][66];    // 16,896 B
};

__global__ __launch_bounds__(256, 2)
void gdn_wy_s3_recurrence_v4_32v_kernel(
    const uint16_t* __restrict__ K_in,
    const uint16_t* __restrict__ W_in,
    uint16_t*       __restrict__ U_Vnew_inout,
    const float*    __restrict__ g_cum,
    uint16_t*       __restrict__ S_chunk_out,
    float*          __restrict__ ssm_state_pool,
    const int32_t*  __restrict__ committed_slot,
    int32_t                      req_slot,
    int32_t                      prefill_mode,
    int32_t                      nc,
    int32_t                      padded_T,
    int32_t                      v_heads_local,
    int32_t                      v_per_k,
    int32_t                      state_pool_slots)
{
    const int vt = int(blockIdx.x), hv = int(blockIdx.y), tid = int(threadIdx.x);
    const int hk = hv / v_per_k;
    const int wave = tid >> 6, lane = tid & 63, lcol = lane & 15, lgrp = lane >> 4;
    const int v_base = vt * 32; // 0, 32, 64, 96

    __shared__ alignas(16) S3V4SVSmem s_sv;       //  8,448 B
    __shared__ alignas(16) uint16_t   s_U[64][36];//  4,608 B (8B aligned per row!)
    __shared__ alignas(16) S3V4WKSmem s_buf;      // 16,896 B
    __shared__ float                  s_g[64];    //    256 B -> Total 30,208 B (29.5 KiB <= 32 KiB!)

    constexpr int64_t kSHeadStride = 128LL * 128LL;
    const int64_t s_slot_stride = int64_t(v_heads_local) * kSHeadStride;
    const int64_t s_cta_base = int64_t(req_slot) * int64_t(state_pool_slots) * s_slot_stride
                             + int64_t(hv) * kSHeadStride + int64_t(v_base) * 128LL;
    int base_slot = (prefill_mode == 1) ? 0 : (committed_slot[req_slot] % state_pool_slots);
    if (base_slot < 0) base_slot += state_pool_slots;

    // Full FP32 state S[32, 128] in 16 AGPRs/lane (2 V-tiles x 2 K-tiles per wave!)
    f32x4_t s_reg00 = {0,0,0,0}, s_reg01 = {0,0,0,0};
    f32x4_t s_reg10 = {0,0,0,0}, s_reg11 = {0,0,0,0};
    if (prefill_mode != 1) {
        const float* s_in = ssm_state_pool + s_cta_base + int64_t(base_slot) * s_slot_stride;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int vl = lgrp * 4 + r;
            s_reg00[r] = s_in[(vl +  0) * 128 + wave * 32 +  0 + lcol];
            s_reg01[r] = s_in[(vl +  0) * 128 + wave * 32 + 16 + lcol];
            s_reg10[r] = s_in[(vl + 16) * 128 + wave * 32 +  0 + lcol];
            s_reg11[r] = s_in[(vl + 16) * 128 + wave * 32 + 16 + lcol];
        }
    }
    if (nc <= 0) return;

    const int64_t hv_base = int64_t(hv) * padded_T;
    const int64_t hk_base = int64_t(hk) * padded_T;
    const int r0 = tid >> 4, c8 = (tid & 15) * 8;
    const int u_row = tid >> 2, u_c8 = (tid & 3) * 8; // 64 rows x 4 uint4 = 256 threads!
    const int64_t schunk_h_base = int64_t(hv) * int64_t(nc) * kSHeadStride + int64_t(v_base) * 128LL;

    uint4 w0, w1, w2, w3;
    uint4 u_cur;
    float g_cur = 0.0f;
    {
        const uint16_t* W0 = W_in + hv_base * 128;
        const uint16_t* U0 = U_Vnew_inout + hv_base * 128;
        if (tid < 64) g_cur = g_cum[hv_base + tid];
        u_cur = *reinterpret_cast<const uint4*>(&U0[u_row * 128 + v_base + u_c8]);
        w0 = *reinterpret_cast<const uint4*>(&W0[(0 * 16 + r0) * 128 + c8]);
        w1 = *reinterpret_cast<const uint4*>(&W0[(1 * 16 + r0) * 128 + c8]);
        w2 = *reinterpret_cast<const uint4*>(&W0[(2 * 16 + r0) * 128 + c8]);
        w3 = *reinterpret_cast<const uint4*>(&W0[(3 * 16 + r0) * 128 + c8]);
    }

    for (int c = 0; c < nc; ++c) {
        const int64_t hv_t0 = hv_base + int64_t(c) * 64;
        const int64_t hk_t0 = hk_base + int64_t(c) * 64;
        const uint16_t* K_c = K_in         + hk_t0 * 128;
        uint16_t*       U_c = U_Vnew_inout + hv_t0 * 128;
        uint16_t*       Sc  = S_chunk_out  + schunk_h_base + int64_t(c) * kSHeadStride;

        if (tid < 64) s_g[tid] = g_cur;
        *reinterpret_cast<uint2*>(&s_U[u_row][u_c8 + 0]) = make_uint2(u_cur.x, u_cur.y);
        *reinterpret_cast<uint2*>(&s_U[u_row][u_c8 + 4]) = make_uint2(u_cur.z, u_cur.w);
        *reinterpret_cast<uint4*>(&s_buf.w[0 * 16 + r0][c8]) = w0;
        *reinterpret_cast<uint4*>(&s_buf.w[1 * 16 + r0][c8]) = w1;
        *reinterpret_cast<uint4*>(&s_buf.w[2 * 16 + r0][c8]) = w2;
        *reinterpret_cast<uint4*>(&s_buf.w[3 * 16 + r0][c8]) = w3;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int vl = lgrp * 4 + r;
            s_sv.s[vl +  0][wave * 32 +  0 + lcol] = f32_to_bf16_fast(s_reg00[r]);
            s_sv.s[vl +  0][wave * 32 + 16 + lcol] = f32_to_bf16_fast(s_reg01[r]);
            s_sv.s[vl + 16][wave * 32 +  0 + lcol] = f32_to_bf16_fast(s_reg10[r]);
            s_sv.s[vl + 16][wave * 32 + 16 + lcol] = f32_to_bf16_fast(s_reg11[r]);
        }
        __syncthreads();

        // Streaming nt_store_u4 of S_chunk[32, 128] (2 x 16B per thread)
        nt_store_u4(Sc + (r0 +  0) * 128 + c8, *reinterpret_cast<const uint4*>(&s_sv.s[r0 +  0][c8]));
        nt_store_u4(Sc + (r0 + 16) * 128 + c8, *reinterpret_cast<const uint4*>(&s_sv.s[r0 + 16][c8]));

        // Pre-issue K_c loads while computing Phase A W @ S^T!
        uint4 k0 = *reinterpret_cast<const uint4*>(&K_c[(0 * 16 + r0) * 128 + c8]);
        uint4 k1 = *reinterpret_cast<const uint4*>(&K_c[(1 * 16 + r0) * 128 + c8]);
        uint4 k2 = *reinterpret_cast<const uint4*>(&K_c[(2 * 16 + r0) * 128 + c8]);
        uint4 k3 = *reinterpret_cast<const uint4*>(&K_c[(3 * 16 + r0) * 128 + c8]);

        // Phase A: W[64,128] @ S[32,128]^T -> 2x reuse of a_w!
        f32x4_t acc_ws0 = {0,0,0,0}, acc_ws1 = {0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            bf16x4_t a_w  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.w[wave * 16 + lcol][ks + lgrp * 4]));
            bf16x4_t b_s0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_sv.s[ 0 + lcol][ks + lgrp * 4]));
            bf16x4_t b_s1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_sv.s[16 + lcol][ks + lgrp * 4]));
            acc_ws0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_w, b_s0, acc_ws0, 0, 0, 0);
            acc_ws1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_w, b_s1, acc_ws1, 0, 0, 0);
        }

        uint16_t vn0[4], vn1[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int st = wave * 16 + lgrp * 4 + r;
            vn0[r] = f32_to_bf16_fast(bf16_to_f32(s_U[st][ 0 + lcol]) - acc_ws0[r]);
            vn1[r] = f32_to_bf16_fast(bf16_to_f32(s_U[st][16 + lcol]) - acc_ws1[r]);
            s_U[st][ 0 + lcol] = vn0[r];
            s_U[st][16 + lcol] = vn1[r];
        }

        const float g_last = s_g[63];
        const float decay_last = fast_expf(g_last);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_reg00[r] *= decay_last; s_reg01[r] *= decay_last;
            s_reg10[r] *= decay_last; s_reg11[r] *= decay_last;
        }
        __syncthreads();

        // Store updated Vnew to U_c (coalesced 16B/thread!) & write transposed s_sv.vnew_T
        {
            uint2 lo = *reinterpret_cast<const uint2*>(&s_U[u_row][u_c8 + 0]);
            uint2 hi = *reinterpret_cast<const uint2*>(&s_U[u_row][u_c8 + 4]);
            *reinterpret_cast<uint4*>(&U_c[u_row * 128 + v_base + u_c8]) = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int st = wave * 16 + lgrp * 4 + r;
            s_sv.vnew_T[ 0 + lcol][st] = vn0[r];
            s_sv.vnew_T[16 + lcol][st] = vn1[r];
        }

        auto write_k_tile = [&](int p, uint4 kv) {
            const int rr = p * 16 + r0;
            const float k_sc = fast_expf(g_last - s_g[rr]);
            s_buf.k_T[c8 + 0][rr] = f32_to_bf16_fast(bf16_lo_to_f32(kv.x) * k_sc);
            s_buf.k_T[c8 + 1][rr] = f32_to_bf16_fast(bf16_hi_to_f32(kv.x) * k_sc);
            s_buf.k_T[c8 + 2][rr] = f32_to_bf16_fast(bf16_lo_to_f32(kv.y) * k_sc);
            s_buf.k_T[c8 + 3][rr] = f32_to_bf16_fast(bf16_hi_to_f32(kv.y) * k_sc);
            s_buf.k_T[c8 + 4][rr] = f32_to_bf16_fast(bf16_lo_to_f32(kv.z) * k_sc);
            s_buf.k_T[c8 + 5][rr] = f32_to_bf16_fast(bf16_hi_to_f32(kv.z) * k_sc);
            s_buf.k_T[c8 + 6][rr] = f32_to_bf16_fast(bf16_lo_to_f32(kv.w) * k_sc);
            s_buf.k_T[c8 + 7][rr] = f32_to_bf16_fast(bf16_hi_to_f32(kv.w) * k_sc);
        };
        write_k_tile(0, k0); write_k_tile(1, k1); write_k_tile(2, k2); write_k_tile(3, k3);
        __syncthreads();

        // Pre-issue NEXT chunk c+1 loads while running Phase B 2x2 outer-product MFMAs!
        if (c + 1 < nc) {
            const int64_t ht_n = hv_base + int64_t(c + 1) * 64;
            const uint16_t* Wn = W_in + ht_n * 128;
            const uint16_t* Un = U_Vnew_inout + ht_n * 128;
            if (tid < 64) g_cur = g_cum[ht_n + tid];
            u_cur = *reinterpret_cast<const uint4*>(&Un[u_row * 128 + v_base + u_c8]);
            w0 = *reinterpret_cast<const uint4*>(&Wn[(0 * 16 + r0) * 128 + c8]);
            w1 = *reinterpret_cast<const uint4*>(&Wn[(1 * 16 + r0) * 128 + c8]);
            w2 = *reinterpret_cast<const uint4*>(&Wn[(2 * 16 + r0) * 128 + c8]);
            w3 = *reinterpret_cast<const uint4*>(&Wn[(3 * 16 + r0) * 128 + c8]);
        }

        // Phase B: S[32,128] += Vnew[64,32]^T @ K_scaled[64,128] (2x2 outer product!)
        #pragma unroll
        for (int ts = 0; ts < 64; ts += 16) {
            bf16x4_t a_v0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_sv.vnew_T[ 0 + lcol][ts + lgrp * 4]));
            bf16x4_t a_v1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_sv.vnew_T[16 + lcol][ts + lgrp * 4]));
            bf16x4_t b_k0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.k_T[wave * 32 +  0 + lcol][ts + lgrp * 4]));
            bf16x4_t b_k1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.k_T[wave * 32 + 16 + lcol][ts + lgrp * 4]));
            s_reg00 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_v0, b_k0, s_reg00, 0, 0, 0);
            s_reg01 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_v0, b_k1, s_reg01, 0, 0, 0);
            s_reg10 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_v1, b_k0, s_reg10, 0, 0, 0);
            s_reg11 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_v1, b_k1, s_reg11, 0, 0, 0);
        }
        __syncthreads();
    }

    const int dst_slot = (prefill_mode == 1 || state_pool_slots < 2) ? 0 : ((base_slot == 0) ? 1 : 0);
    float* s_out = ssm_state_pool + s_cta_base + int64_t(dst_slot) * s_slot_stride;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int vl = lgrp * 4 + r;
        s_out[(vl +  0) * 128 + wave * 32 +  0 + lcol] = s_reg00[r];
        s_out[(vl +  0) * 128 + wave * 32 + 16 + lcol] = s_reg01[r];
        s_out[(vl + 16) * 128 + wave * 32 +  0 + lcol] = s_reg10[r];
        s_out[(vl + 16) * 128 + wave * 32 + 16 + lcol] = s_reg11[r];
    }
}

// Stage 4 V4: Full 128-Wide Fused Inter+Intra Output (grid=(nc, VH, 1) вЂ” ZERO duplicate Q@K^T!)
// Exact same 26,368 B LDS (2 CTAs/CU), 0 spills!
union S4V4Smem {
    struct {
        uint16_t q[64][68];
        uint16_t ks[64][68];
    } qks;
    uint16_t v_T[64][68];
};

__global__ __launch_bounds__(256, 2)
void gdn_wy_s4_fused_out_v4_128w_kernel(
    const uint16_t* __restrict__ Q_in,
    const uint16_t* __restrict__ K_in,
    const uint16_t* __restrict__ Vnew_in,
    const uint16_t* __restrict__ S_chunk_in,
    const float*    __restrict__ g_cum,
    uint16_t*       __restrict__ core_out_bf16,
    int32_t                      seq_len,
    int32_t                      nc,
    int32_t                      padded_T,
    int32_t                      v_heads_local,
    int32_t                      v_per_k)
{
    const int c = int(blockIdx.x), hv = int(blockIdx.y);
    const int hk = hv / v_per_k;
    const int tid = int(threadIdx.x);
    const int wave = tid >> 6, lane = tid & 63, lcol = lane & 15, lgrp = lane >> 4;

    __shared__ uint16_t s_QK[64][68];
    __shared__ float    s_g[64];
    __shared__ S4V4Smem s_buf;

    const int64_t hv_t0 = int64_t(hv) * padded_T + int64_t(c) * 64;
    const int64_t hk_t0 = int64_t(hk) * padded_T + int64_t(c) * 64;
    const uint16_t* Q_c = Q_in    + hk_t0 * 128;
    const uint16_t* K_c = K_in    + hk_t0 * 128;
    const uint16_t* V_c = Vnew_in + hv_t0 * 128;
    const uint16_t* S_c = S_chunk_in + (int64_t(hv) * int64_t(nc) + int64_t(c)) * (128LL * 128LL);
    const float*    g_c = g_cum   + hv_t0;
    const int64_t vd_l  = int64_t(v_heads_local) * 128;

    if (tid < 64) s_g[tid] = g_c[tid];
    for (int idx = tid; idx < 64 * 64; idx += 256) s_QK[idx >> 6][idx & 63] = 0u;

    int tile_m[3] = {0,0,0}, tile_n[3] = {0,0,0}, num_tiles = 2;
    if      (wave == 0) { tile_m[0]=0; tile_n[0]=0; tile_m[1]=3; tile_n[1]=0; tile_m[2]=3; tile_n[2]=1; num_tiles=3; }
    else if (wave == 1) { tile_m[0]=1; tile_n[0]=0; tile_m[1]=1; tile_n[1]=1; tile_m[2]=3; tile_n[2]=2; num_tiles=3; }
    else if (wave == 2) { tile_m[0]=2; tile_n[0]=0; tile_m[1]=2; tile_n[1]=1; }
    else                { tile_m[0]=2; tile_n[0]=2; tile_m[1]=3; tile_n[1]=3; }

    f32x4_t acc_qk[3] = {{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    f32x4_t o0 = {0,0,0,0}, o1 = {0,0,0,0}, o2 = {0,0,0,0}, o3 = {0,0,0,0};
    f32x4_t o4 = {0,0,0,0}, o5 = {0,0,0,0}, o6 = {0,0,0,0}, o7 = {0,0,0,0};
    const int r0 = tid >> 3, c8 = (tid & 7) * 8;

    #pragma unroll
    for (int k_blk = 0; k_blk < 128; k_blk += 64) {
        // 1. Load Q & K (ONCE!) -> accumulate Q @ K^T
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 32 + r0;
            *reinterpret_cast<uint4*>(&s_buf.qks.q[rr][c8])  = *reinterpret_cast<const uint4*>(&Q_c[rr * 128 + k_blk + c8]);
            *reinterpret_cast<uint4*>(&s_buf.qks.ks[rr][c8]) = *reinterpret_cast<const uint4*>(&K_c[rr * 128 + k_blk + c8]);
        }
        __syncthreads();

        for (int t = 0; t < num_tiles; ++t) {
            const int it = tile_m[t] * 16, jt = tile_n[t] * 16;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                bf16x4_t a = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.q[it + lcol][ks + lgrp * 4]));
                bf16x4_t b = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[jt + lcol][ks + lgrp * 4]));
                acc_qk[t] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, acc_qk[t], 0, 0, 0);
            }
        }
        __syncthreads();

        // 2. Load S_chunk[0..63] -> accumulate o0..o3 (reusing Q in LDS!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 32 + r0;
            *reinterpret_cast<uint4*>(&s_buf.qks.ks[rr][c8]) = *reinterpret_cast<const uint4*>(&S_c[rr * 128 + k_blk + c8]);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            bf16x4_t a  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.q[wave * 16 + lcol][ks + lgrp * 4]));
            bf16x4_t b0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[0  + lcol][ks + lgrp * 4]));
            bf16x4_t b1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[16 + lcol][ks + lgrp * 4]));
            bf16x4_t b2 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[32 + lcol][ks + lgrp * 4]));
            bf16x4_t b3 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[48 + lcol][ks + lgrp * 4]));
            o0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b0, o0, 0, 0, 0);
            o1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b1, o1, 0, 0, 0);
            o2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b2, o2, 0, 0, 0);
            o3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b3, o3, 0, 0, 0);
        }
        __syncthreads();

        // 3. Load S_chunk[64..127] -> accumulate o4..o7 (STILL reusing Q in LDS!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 32 + r0;
            *reinterpret_cast<uint4*>(&s_buf.qks.ks[rr][c8]) = *reinterpret_cast<const uint4*>(&S_c[(64 + rr) * 128 + k_blk + c8]);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            bf16x4_t a  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.q[wave * 16 + lcol][ks + lgrp * 4]));
            bf16x4_t b0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[0  + lcol][ks + lgrp * 4]));
            bf16x4_t b1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[16 + lcol][ks + lgrp * 4]));
            bf16x4_t b2 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[32 + lcol][ks + lgrp * 4]));
            bf16x4_t b3 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[48 + lcol][ks + lgrp * 4]));
            o4 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b0, o4, 0, 0, 0);
            o5 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b1, o5, 0, 0, 0);
            o6 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b2, o6, 0, 0, 0);
            o7 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b3, o7, 0, 0, 0);
        }
        __syncthreads();
    }

    // Scale inter-chunk outputs by exp(g_i) & materialize causal s_QK ONCE!
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float eg = fast_expf(s_g[wave * 16 + lgrp * 4 + r]);
        o0[r] *= eg; o1[r] *= eg; o2[r] *= eg; o3[r] *= eg;
        o4[r] *= eg; o5[r] *= eg; o6[r] *= eg; o7[r] *= eg;
    }

    for (int t = 0; t < num_tiles; ++t) {
        const int col = tile_n[t] * 16 + lcol;
        const float g_j = s_g[col];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = tile_m[t] * 16 + lgrp * 4 + r;
            if (col <= row) s_QK[row][col] = f32_to_bf16_fast(acc_qk[t][r] * fast_expf(s_g[row] - g_j));
        }
    }

    // Intra-chunk half 0: V[0..63] -> o0..o3 -> store core_out[0..63]
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int rr = p * 32 + r0;
        const uint4 vv = *reinterpret_cast<const uint4*>(&V_c[rr * 128 + c8]);
        s_buf.v_T[c8 + 0][rr] = uint16_t(vv.x & 0xFFFFu); s_buf.v_T[c8 + 1][rr] = uint16_t(vv.x >> 16);
        s_buf.v_T[c8 + 2][rr] = uint16_t(vv.y & 0xFFFFu); s_buf.v_T[c8 + 3][rr] = uint16_t(vv.y >> 16);
        s_buf.v_T[c8 + 4][rr] = uint16_t(vv.z & 0xFFFFu); s_buf.v_T[c8 + 5][rr] = uint16_t(vv.z >> 16);
        s_buf.v_T[c8 + 6][rr] = uint16_t(vv.w & 0xFFFFu); s_buf.v_T[c8 + 7][rr] = uint16_t(vv.w >> 16);
    }
    __syncthreads();

    const bool out_u4_ok = ((reinterpret_cast<uintptr_t>(core_out_bf16) & 15u) == 0u);
    const int k_end = (wave + 1) * 16;
    for (int ks = 0; ks < k_end; ks += 16) {
        bf16x4_t a  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_QK[wave * 16 + lcol][ks + lgrp * 4]));
        bf16x4_t b0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.v_T[0  + lcol][ks + lgrp * 4]));
        bf16x4_t b1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.v_T[16 + lcol][ks + lgrp * 4]));
        bf16x4_t b2 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.v_T[32 + lcol][ks + lgrp * 4]));
        bf16x4_t b3 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.v_T[48 + lcol][ks + lgrp * 4]));
        o0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b0, o0, 0, 0, 0);
        o1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b1, o1, 0, 0, 0);
        o2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b2, o2, 0, 0, 0);
        o3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b3, o3, 0, 0, 0);
    }
    __syncthreads();

    // Stage BF16 half 0 through s_buf.v_T[64][68] -> coalesced 16B uint4 global stores!
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int local_row = wave * 16 + lgrp * 4 + r;
        s_buf.v_T[local_row][ 0 + lcol] = f32_to_bf16_rne(o0[r]);
        s_buf.v_T[local_row][16 + lcol] = f32_to_bf16_rne(o1[r]);
        s_buf.v_T[local_row][32 + lcol] = f32_to_bf16_rne(o2[r]);
        s_buf.v_T[local_row][48 + lcol] = f32_to_bf16_rne(o3[r]);
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int rr  = p * 32 + r0;
        const int tok = c * 64 + rr;
        if (tok < seq_len) {
            const uint2 lo = *reinterpret_cast<const uint2*>(&s_buf.v_T[rr][c8 + 0]);
            const uint2 hi = *reinterpret_cast<const uint2*>(&s_buf.v_T[rr][c8 + 4]);
            uint16_t* dst = core_out_bf16 + int64_t(tok) * vd_l + int64_t(hv) * 128 + c8;
            if (out_u4_ok) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(lo.x, lo.y, hi.x, hi.y);
            } else {
                const uint4 ov = make_uint4(lo.x, lo.y, hi.x, hi.y);
                const uint16_t* oh = reinterpret_cast<const uint16_t*>(&ov);
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[i] = oh[i];
            }
        }
    }
    __syncthreads();

    // Intra-chunk half 1: V[64..127] -> o4..o7 -> store core_out[64..127]
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int rr = p * 32 + r0;
        const uint4 vv = *reinterpret_cast<const uint4*>(&V_c[rr * 128 + 64 + c8]);
        s_buf.v_T[c8 + 0][rr] = uint16_t(vv.x & 0xFFFFu); s_buf.v_T[c8 + 1][rr] = uint16_t(vv.x >> 16);
        s_buf.v_T[c8 + 2][rr] = uint16_t(vv.y & 0xFFFFu); s_buf.v_T[c8 + 3][rr] = uint16_t(vv.y >> 16);
        s_buf.v_T[c8 + 4][rr] = uint16_t(vv.z & 0xFFFFu); s_buf.v_T[c8 + 5][rr] = uint16_t(vv.z >> 16);
        s_buf.v_T[c8 + 6][rr] = uint16_t(vv.w & 0xFFFFu); s_buf.v_T[c8 + 7][rr] = uint16_t(vv.w >> 16);
    }
    __syncthreads();

    for (int ks = 0; ks < k_end; ks += 16) {
        bf16x4_t a  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_QK[wave * 16 + lcol][ks + lgrp * 4]));
        bf16x4_t b0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.v_T[0  + lcol][ks + lgrp * 4]));
        bf16x4_t b1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.v_T[16 + lcol][ks + lgrp * 4]));
        bf16x4_t b2 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.v_T[32 + lcol][ks + lgrp * 4]));
        bf16x4_t b3 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.v_T[48 + lcol][ks + lgrp * 4]));
        o4 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b0, o4, 0, 0, 0);
        o5 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b1, o5, 0, 0, 0);
        o6 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b2, o6, 0, 0, 0);
        o7 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b3, o7, 0, 0, 0);
    }
    __syncthreads();

    // Stage BF16 half 1 through s_buf.v_T[64][68] -> coalesced 16B uint4 global stores!
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int local_row = wave * 16 + lgrp * 4 + r;
        s_buf.v_T[local_row][ 0 + lcol] = f32_to_bf16_rne(o4[r]);
        s_buf.v_T[local_row][16 + lcol] = f32_to_bf16_rne(o5[r]);
        s_buf.v_T[local_row][32 + lcol] = f32_to_bf16_rne(o6[r]);
        s_buf.v_T[local_row][48 + lcol] = f32_to_bf16_rne(o7[r]);
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int rr  = p * 32 + r0;
        const int tok = c * 64 + rr;
        if (tok < seq_len) {
            const uint2 lo = *reinterpret_cast<const uint2*>(&s_buf.v_T[rr][c8 + 0]);
            const uint2 hi = *reinterpret_cast<const uint2*>(&s_buf.v_T[rr][c8 + 4]);
            uint16_t* dst = core_out_bf16 + int64_t(tok) * vd_l + int64_t(hv) * 128 + 64 + c8;
            if (out_u4_ok) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(lo.x, lo.y, hi.x, hi.y);
            } else {
                const uint4 ov = make_uint4(lo.x, lo.y, hi.x, hi.y);
                const uint16_t* oh = reinterpret_cast<const uint16_t*>(&ov);
                #pragma unroll
                for (int i = 0; i < 8; ++i) dst[i] = oh[i];
            }
        }
    }
}

} // namespace wy_v4

} // namespace sybila_gdn_k

// ============================================================================
// Extern "C" Entry Points (Exact signatures matching include/sybila/ops.h)
// ============================================================================
namespace sybila::kernels::cdna {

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
    const dim3 grid(32, static_cast<unsigned>(v_heads_local), static_cast<unsigned>(num_reqs));
    const dim3 block(64);
    sybila_gdn_k::gdn_fused_conv_delta_v4_kernel<1><<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows,
        reinterpret_cast<const uint2*>(conv1d_w_bf16),
        neg_exp_A_f32,
        dt_bias_f32,
        req_slots,
        q_start_loc,
        qlen_uniform,
        k_heads_local,
        v_heads_local,
        state_pool_slots,
        reinterpret_cast<uint16_t*>(conv_state_pool),
        ssm_state_pool,
        committed_slot,
        prefill_mode,
        reinterpret_cast<uint16_t*>(core_out_bf16)
    );
}

size_t sybila_gdn_chunkwise_scratch_bytes(int32_t max_tokens, int32_t v_heads_local) {
    return sybila_gdn_k::wy_v4::compute_layout(max_tokens, v_heads_local, v_heads_local).total_bytes;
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
    if (req_slot < 0 || seq_len <= 0 || v_heads_local <= 0 || k_heads_local <= 0 ||
        v_heads_local < k_heads_local || (v_heads_local % k_heads_local) != 0 ||
        state_pool_slots <= 0 || scratch_dev == nullptr) return;
    if (prefill_mode != 1 && committed_slot == nullptr) return;

    const int32_t nc       = (seq_len + 63) / 64;
    const int32_t padded_T = nc * 64;
    const int32_t v_per_k  = v_heads_local / k_heads_local;

    const auto L = sybila_gdn_k::wy_v4::compute_layout(seq_len, k_heads_local, v_heads_local);
    uint8_t*  base   = reinterpret_cast<uint8_t*>(scratch_dev);
    uint16_t* Q_buf  = reinterpret_cast<uint16_t*>(base + L.off_q);
    uint16_t* K_buf  = reinterpret_cast<uint16_t*>(base + L.off_k);
    uint16_t* V_buf  = reinterpret_cast<uint16_t*>(base + L.off_v);
    uint16_t* W_buf  = reinterpret_cast<uint16_t*>(base + L.off_w);
    uint16_t* Sc_buf = reinterpret_cast<uint16_t*>(base + L.off_schunk);
    float*    gc_buf = reinterpret_cast<float*>(base + L.off_gcum);

    sybila_gdn_k::wy_v4::gdn_wy_s1_prep_v4_kernel<<<dim3(nc, v_heads_local), dim3(256), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows,
        reinterpret_cast<const uint2*>(conv1d_w_bf16),
        req_slot, seq_len, padded_T, nc,
        k_heads_local, v_heads_local, state_pool_slots,
        reinterpret_cast<uint16_t*>(conv_state_pool),
        committed_slot, prefill_mode,
        Q_buf, K_buf, V_buf);

    sybila_gdn_k::wy_v4::gdn_wy_s2_solve_v4_kernel<<<dim3(nc, v_heads_local), dim3(256), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows,
        neg_exp_A_f32, dt_bias_f32,
        seq_len, k_heads_local, v_heads_local,
        K_buf, V_buf, gc_buf, W_buf, padded_T);

    sybila_gdn_k::wy_v4::gdn_wy_s3_recurrence_v4_32v_kernel<<<dim3(4, v_heads_local), dim3(256), 0, stream>>>(
        K_buf, W_buf, V_buf, gc_buf, Sc_buf,
        ssm_state_pool, committed_slot, req_slot, prefill_mode,
        nc, padded_T, v_heads_local, v_per_k, state_pool_slots);

    sybila_gdn_k::wy_v4::gdn_wy_s4_fused_out_v4_128w_kernel<<<dim3(nc, v_heads_local), dim3(256), 0, stream>>>(
        Q_buf, K_buf, V_buf, Sc_buf, gc_buf,
        reinterpret_cast<uint16_t*>(core_out_bf16),
        seq_len, nc, padded_T, v_heads_local, v_per_k);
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
    const dim3 block(64);
    sybila_gdn_k::gdn_gated_rmsnorm_sigmoid_v4_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(core_out_bf16),
        reinterpret_cast<const uint16_t*>(qkvz_ab_bf16),
        in_proj_rows, z_col_offset,
        reinterpret_cast<const uint16_t*>(norm_w_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        v_heads_local, eps);
}

} // namespace sybila::kernels::cdna

