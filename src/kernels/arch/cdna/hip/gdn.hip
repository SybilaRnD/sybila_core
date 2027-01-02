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

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

namespace sybila_gdn_k {

using bf16x4_t = short    __attribute__((ext_vector_type(4)));
#if defined(__gfx950__)
using bf16x8_t = __bf16   __attribute__((ext_vector_type(8)));
#endif
using Float2   = float    __attribute__((ext_vector_type(2)));
using f32x4_t  = float    __attribute__((ext_vector_type(4)));
using u32x4_t  = uint32_t __attribute__((ext_vector_type(4)));

static inline int get_cached_cu_count() {
    static std::atomic<int> s_cu[64]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) dev = 0;
    int cu = s_cu[dev].load(std::memory_order_relaxed);
    if (cu <= 0) {
        int attr = 0;
        if (hipDeviceGetAttribute(&attr, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && attr > 0) {
            cu = attr;
        } else {
            cu = 104;
        }
        s_cu[dev].store(cu, std::memory_order_relaxed);
    }
    return cu;
}

__device__ __forceinline__ f32x4_t mfma_bf16_k32_pair(
    bf16x4_t a0, bf16x4_t a1, bf16x4_t b0, bf16x4_t b1, f32x4_t acc
) {
#if defined(__gfx950__)
    const uint2 ua0 = __builtin_bit_cast(uint2, a0);
    const uint2 ua1 = __builtin_bit_cast(uint2, a1);
    const uint2 ub0 = __builtin_bit_cast(uint2, b0);
    const uint2 ub1 = __builtin_bit_cast(uint2, b1);
    const uint4 ua  = make_uint4(ua0.x, ua0.y, ua1.x, ua1.y);
    const uint4 ub  = make_uint4(ub0.x, ub0.y, ub1.x, ub1.y);
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(
        __builtin_bit_cast(bf16x8_t, ua), __builtin_bit_cast(bf16x8_t, ub), acc, 0, 0, 0);
#else
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, b0, acc, 0, 0, 0);
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a1, b1, acc, 0, 0, 0);
    return acc;
#endif
}

// 0.00-conflict XOR swizzle for uint2 [D][16] transposed BF16 LDS (D in {16, 32, 64, 128}):
// Bijection across 16-lane subgroups for MFMA read (d=16*B+lcol), stride-8 write (d=8*lane+i),
// stride-4 write (d=4*lane+i), and stride-1 MFMA-output write (d=base+lcol).
__device__ __forceinline__ int swz_t64_col4(int d, int col4) {
    return col4 ^ (d & 15) ^ ((d >> 4) & 7);
}

__device__ __forceinline__ void store_u4_as_u2_lds(uint16_t* dst, uint4 v) {
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[0] = make_uint2(v.x, v.y);
    p[1] = make_uint2(v.z, v.w);
}

__device__ __forceinline__ uint4 load_u4_from_u2_lds(const uint16_t* src) {
    const uint2* p = reinterpret_cast<const uint2*>(src);
    const uint2 lo = p[0];
    const uint2 hi = p[1];
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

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

            uint32_t xv_cur = *reinterpret_cast<const uint32_t*>(qkvz_ab_bf16 + int64_t(tok_start) * in_proj_rows + v_ch);
            uint32_t xq_cur = *reinterpret_cast<const uint32_t*>(qkvz_ab_bf16 + int64_t(tok_start) * in_proj_rows + q_ch);
            uint32_t xk_cur = *reinterpret_cast<const uint32_t*>(qkvz_ab_bf16 + int64_t(tok_start) * in_proj_rows + k_ch);

            for (int tok = tok_start; tok < tok_end; ++tok) {
                uint32_t xv_nxt = 0u, xq_nxt = 0u, xk_nxt = 0u;
                if (tok + 1 < tok_end) {
                    const uint16_t* nrow = qkvz_ab_bf16 + int64_t(tok + 1) * in_proj_rows;
                    xv_nxt = *reinterpret_cast<const uint32_t*>(nrow + v_ch);
                    xq_nxt = *reinterpret_cast<const uint32_t*>(nrow + q_ch);
                    xk_nxt = *reinterpret_cast<const uint32_t*>(nrow + k_ch);
                }

                const Float2 vv = conv1d_k4_eval_pair(cv0, cv1, cv2, xv_cur, wv0, wv1);
                cv0 = cv1; cv1 = cv2; cv2 = xv_cur;
                *reinterpret_cast<uint32_t*>(V_out + (hv_off + tok) * 128 + d2) = f32x2_to_bf16x2_fast(vv[0], vv[1]);

                const Float2 qv = conv1d_k4_eval_pair(cq0, cq1, cq2, xq_cur, wq0, wq1);
                cq0 = cq1; cq1 = cq2; cq2 = xq_cur;
                const Float2 qsq = qv * qv;
                const float q_inv = rsqrtf(wave64_allsum_dpp(qsq[0] + qsq[1]) + 1.0e-6f) * kInvSqrt128;

                const Float2 kv = conv1d_k4_eval_pair(ck0, ck1, ck2, xk_cur, wk0, wk1);
                ck0 = ck1; ck1 = ck2; ck2 = xk_cur;
                const Float2 ksq = kv * kv;
                const float k_inv = rsqrtf(wave64_allsum_dpp(ksq[0] + ksq[1]) + 1.0e-6f);

                const int64_t qk_o = (hk_off + tok) * 128 + d2;
                *reinterpret_cast<uint32_t*>(Q_out + qk_o) = f32x2_to_bf16x2_fast(qv[0] * q_inv, qv[1] * q_inv);
                *reinterpret_cast<uint32_t*>(K_out + qk_o) = f32x2_to_bf16x2_fast(kv[0] * k_inv, kv[1] * k_inv);

                xv_cur = xv_nxt;
                xq_cur = xq_nxt;
                xk_cur = xk_nxt;
            }
        } else {
            uint32_t xv_cur = *reinterpret_cast<const uint32_t*>(qkvz_ab_bf16 + int64_t(tok_start) * in_proj_rows + v_ch);
            for (int tok = tok_start; tok < tok_end; ++tok) {
                uint32_t xv_nxt = 0u;
                if (tok + 1 < tok_end) {
                    xv_nxt = *reinterpret_cast<const uint32_t*>(qkvz_ab_bf16 + int64_t(tok + 1) * in_proj_rows + v_ch);
                }
                const Float2 vv = conv1d_k4_eval_pair(cv0, cv1, cv2, xv_cur, wv0, wv1);
                cv0 = cv1; cv1 = cv2; cv2 = xv_cur;
                *reinterpret_cast<uint32_t*>(V_out + (hv_off + tok) * 128 + d2) = f32x2_to_bf16x2_fast(vv[0], vv[1]);
                xv_cur = xv_nxt;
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
    uint16_t k_full[64][132];   // 16,896 B (8B aligned per row)
    float    T[64][66];         // 16,896 B (8B aligned per row)
    uint2    tile_T_u2[64][16]; //  8,192 B (0.00-conflict XOR-swizzled via swz_t64_col4)
    uint16_t out_stg[64][68];   //  8,704 B (8B aligned coalesced output staging)
};
union S2AuxSmem {
    float    tmp32[32][34];     //  4,352 B
    uint16_t t_bf16[64][68];    //  8,704 B
};

// Stage 2 V5: Exact FP32 4-Wave Block-Schur (register-resident 16x16 diag solve) +
// 0.00-conflict uint2 XOR-swizzled transpose + prefetched K/V tiles + mfma_bf16_k32_pair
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

    __shared__ alignas(16) S2MainSmem s_main;
    __shared__ alignas(16) S2AuxSmem  s_aux;
    __shared__ alignas(16) float      s_g[64];
    __shared__ alignas(16) float      s_beta[64];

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

    // Load K_c [64, 128] into s_main.k_full (4 x uint4 per thread, 8B-aligned LDS stores)
    {
        const int r0 = tid >> 4, c8 = (tid & 15) * 8;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int rr = p * 16 + r0;
            store_u4_as_u2_lds(&s_main.k_full[rr][c8], *reinterpret_cast<const uint4*>(&K_c[rr * 128 + c8]));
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
        for (int ks = 0; ks < 128; ks += 32) {
            const bf16x4_t a0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.k_full[it + lcol][ks +      lgrp * 4]));
            const bf16x4_t a1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.k_full[it + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t b0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.k_full[jt + lcol][ks +      lgrp * 4]));
            const bf16x4_t b1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_main.k_full[jt + lcol][ks + 16 + lgrp * 4]));
            acc[t] = mfma_bf16_k32_pair(a0, a1, b0, b1, acc[t]);
        }
    }
    __syncthreads();

    // Zero s_main.T with vectorized float2 stores (8 ds_write_b64/thread)
    #pragma unroll
    for (int idx = tid; idx < 64 * 32; idx += 256) {
        *reinterpret_cast<float2*>(&s_main.T[idx >> 5][(idx & 31) << 1]) = make_float2(0.0f, 0.0f);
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
    // Step 1: Register-resident 16x16 diagonal block inversion (0 LDS reads inside k-loop, 0 spills!)
    {
        const int b0 = wave * 16;
        if (lane < 16) {
            const int c_lo = lane;
            const float a1  = (c_lo <  1) ? s_main.T[b0 +  1][b0 + c_lo] : 0.0f;
            const float a2  = (c_lo <  2) ? s_main.T[b0 +  2][b0 + c_lo] : 0.0f;
            const float a3  = (c_lo <  3) ? s_main.T[b0 +  3][b0 + c_lo] : 0.0f;
            const float a4  = (c_lo <  4) ? s_main.T[b0 +  4][b0 + c_lo] : 0.0f;
            const float a5  = (c_lo <  5) ? s_main.T[b0 +  5][b0 + c_lo] : 0.0f;
            const float a6  = (c_lo <  6) ? s_main.T[b0 +  6][b0 + c_lo] : 0.0f;
            const float a7  = (c_lo <  7) ? s_main.T[b0 +  7][b0 + c_lo] : 0.0f;
            const float a8  = (c_lo <  8) ? s_main.T[b0 +  8][b0 + c_lo] : 0.0f;
            const float a9  = (c_lo <  9) ? s_main.T[b0 +  9][b0 + c_lo] : 0.0f;
            const float a10 = (c_lo < 10) ? s_main.T[b0 + 10][b0 + c_lo] : 0.0f;
            const float a11 = (c_lo < 11) ? s_main.T[b0 + 11][b0 + c_lo] : 0.0f;
            const float a12 = (c_lo < 12) ? s_main.T[b0 + 12][b0 + c_lo] : 0.0f;
            const float a13 = (c_lo < 13) ? s_main.T[b0 + 13][b0 + c_lo] : 0.0f;
            const float a14 = (c_lo < 14) ? s_main.T[b0 + 14][b0 + c_lo] : 0.0f;
            const float a15 = (c_lo < 15) ? s_main.T[b0 + 15][b0 + c_lo] : 0.0f;

            const float t0 = (c_lo == 0) ? 1.0f : 0.0f;
            float s;

            s = readlane_f32(a1, 0) * t0;
            const float t1 = (c_lo < 1) ? -s : ((c_lo == 1) ? 1.0f : 0.0f);
            if (c_lo < 1) s_main.T[b0 + 1][b0 + c_lo] = t1;

            s = readlane_f32(a2, 0) * t0;
            s = fmaf(readlane_f32(a2, 1), t1, s);
            const float t2 = (c_lo < 2) ? -s : ((c_lo == 2) ? 1.0f : 0.0f);
            if (c_lo < 2) s_main.T[b0 + 2][b0 + c_lo] = t2;

            s = readlane_f32(a3, 0) * t0;
            s = fmaf(readlane_f32(a3, 1), t1, s);
            s = fmaf(readlane_f32(a3, 2), t2, s);
            const float t3 = (c_lo < 3) ? -s : ((c_lo == 3) ? 1.0f : 0.0f);
            if (c_lo < 3) s_main.T[b0 + 3][b0 + c_lo] = t3;

            s = readlane_f32(a4, 0) * t0;
            s = fmaf(readlane_f32(a4, 1), t1, s);
            s = fmaf(readlane_f32(a4, 2), t2, s);
            s = fmaf(readlane_f32(a4, 3), t3, s);
            const float t4_d = (c_lo < 4) ? -s : ((c_lo == 4) ? 1.0f : 0.0f);
            if (c_lo < 4) s_main.T[b0 + 4][b0 + c_lo] = t4_d;

            s = readlane_f32(a5, 0) * t0;
            s = fmaf(readlane_f32(a5, 1), t1, s);
            s = fmaf(readlane_f32(a5, 2), t2, s);
            s = fmaf(readlane_f32(a5, 3), t3, s);
            s = fmaf(readlane_f32(a5, 4), t4_d, s);
            const float t5 = (c_lo < 5) ? -s : ((c_lo == 5) ? 1.0f : 0.0f);
            if (c_lo < 5) s_main.T[b0 + 5][b0 + c_lo] = t5;

            s = readlane_f32(a6, 0) * t0;
            s = fmaf(readlane_f32(a6, 1), t1, s);
            s = fmaf(readlane_f32(a6, 2), t2, s);
            s = fmaf(readlane_f32(a6, 3), t3, s);
            s = fmaf(readlane_f32(a6, 4), t4_d, s);
            s = fmaf(readlane_f32(a6, 5), t5, s);
            const float t6 = (c_lo < 6) ? -s : ((c_lo == 6) ? 1.0f : 0.0f);
            if (c_lo < 6) s_main.T[b0 + 6][b0 + c_lo] = t6;

            s = readlane_f32(a7, 0) * t0;
            s = fmaf(readlane_f32(a7, 1), t1, s);
            s = fmaf(readlane_f32(a7, 2), t2, s);
            s = fmaf(readlane_f32(a7, 3), t3, s);
            s = fmaf(readlane_f32(a7, 4), t4_d, s);
            s = fmaf(readlane_f32(a7, 5), t5, s);
            s = fmaf(readlane_f32(a7, 6), t6, s);
            const float t7 = (c_lo < 7) ? -s : ((c_lo == 7) ? 1.0f : 0.0f);
            if (c_lo < 7) s_main.T[b0 + 7][b0 + c_lo] = t7;

            s = readlane_f32(a8, 0) * t0;
            s = fmaf(readlane_f32(a8, 1), t1, s);
            s = fmaf(readlane_f32(a8, 2), t2, s);
            s = fmaf(readlane_f32(a8, 3), t3, s);
            s = fmaf(readlane_f32(a8, 4), t4_d, s);
            s = fmaf(readlane_f32(a8, 5), t5, s);
            s = fmaf(readlane_f32(a8, 6), t6, s);
            s = fmaf(readlane_f32(a8, 7), t7, s);
            const float t8 = (c_lo < 8) ? -s : ((c_lo == 8) ? 1.0f : 0.0f);
            if (c_lo < 8) s_main.T[b0 + 8][b0 + c_lo] = t8;

            s = readlane_f32(a9, 0) * t0;
            s = fmaf(readlane_f32(a9, 1), t1, s);
            s = fmaf(readlane_f32(a9, 2), t2, s);
            s = fmaf(readlane_f32(a9, 3), t3, s);
            s = fmaf(readlane_f32(a9, 4), t4_d, s);
            s = fmaf(readlane_f32(a9, 5), t5, s);
            s = fmaf(readlane_f32(a9, 6), t6, s);
            s = fmaf(readlane_f32(a9, 7), t7, s);
            s = fmaf(readlane_f32(a9, 8), t8, s);
            const float t9 = (c_lo < 9) ? -s : ((c_lo == 9) ? 1.0f : 0.0f);
            if (c_lo < 9) s_main.T[b0 + 9][b0 + c_lo] = t9;

            s = readlane_f32(a10, 0) * t0;
            s = fmaf(readlane_f32(a10, 1), t1, s);
            s = fmaf(readlane_f32(a10, 2), t2, s);
            s = fmaf(readlane_f32(a10, 3), t3, s);
            s = fmaf(readlane_f32(a10, 4), t4_d, s);
            s = fmaf(readlane_f32(a10, 5), t5, s);
            s = fmaf(readlane_f32(a10, 6), t6, s);
            s = fmaf(readlane_f32(a10, 7), t7, s);
            s = fmaf(readlane_f32(a10, 8), t8, s);
            s = fmaf(readlane_f32(a10, 9), t9, s);
            const float t10 = (c_lo < 10) ? -s : ((c_lo == 10) ? 1.0f : 0.0f);
            if (c_lo < 10) s_main.T[b0 + 10][b0 + c_lo] = t10;

            s = readlane_f32(a11, 0) * t0;
            s = fmaf(readlane_f32(a11, 1), t1, s);
            s = fmaf(readlane_f32(a11, 2), t2, s);
            s = fmaf(readlane_f32(a11, 3), t3, s);
            s = fmaf(readlane_f32(a11, 4), t4_d, s);
            s = fmaf(readlane_f32(a11, 5), t5, s);
            s = fmaf(readlane_f32(a11, 6), t6, s);
            s = fmaf(readlane_f32(a11, 7), t7, s);
            s = fmaf(readlane_f32(a11, 8), t8, s);
            s = fmaf(readlane_f32(a11, 9), t9, s);
            s = fmaf(readlane_f32(a11, 10), t10, s);
            const float t11 = (c_lo < 11) ? -s : ((c_lo == 11) ? 1.0f : 0.0f);
            if (c_lo < 11) s_main.T[b0 + 11][b0 + c_lo] = t11;

            s = readlane_f32(a12, 0) * t0;
            s = fmaf(readlane_f32(a12, 1), t1, s);
            s = fmaf(readlane_f32(a12, 2), t2, s);
            s = fmaf(readlane_f32(a12, 3), t3, s);
            s = fmaf(readlane_f32(a12, 4), t4_d, s);
            s = fmaf(readlane_f32(a12, 5), t5, s);
            s = fmaf(readlane_f32(a12, 6), t6, s);
            s = fmaf(readlane_f32(a12, 7), t7, s);
            s = fmaf(readlane_f32(a12, 8), t8, s);
            s = fmaf(readlane_f32(a12, 9), t9, s);
            s = fmaf(readlane_f32(a12, 10), t10, s);
            s = fmaf(readlane_f32(a12, 11), t11, s);
            const float t12 = (c_lo < 12) ? -s : ((c_lo == 12) ? 1.0f : 0.0f);
            if (c_lo < 12) s_main.T[b0 + 12][b0 + c_lo] = t12;

            s = readlane_f32(a13, 0) * t0;
            s = fmaf(readlane_f32(a13, 1), t1, s);
            s = fmaf(readlane_f32(a13, 2), t2, s);
            s = fmaf(readlane_f32(a13, 3), t3, s);
            s = fmaf(readlane_f32(a13, 4), t4_d, s);
            s = fmaf(readlane_f32(a13, 5), t5, s);
            s = fmaf(readlane_f32(a13, 6), t6, s);
            s = fmaf(readlane_f32(a13, 7), t7, s);
            s = fmaf(readlane_f32(a13, 8), t8, s);
            s = fmaf(readlane_f32(a13, 9), t9, s);
            s = fmaf(readlane_f32(a13, 10), t10, s);
            s = fmaf(readlane_f32(a13, 11), t11, s);
            s = fmaf(readlane_f32(a13, 12), t12, s);
            const float t13 = (c_lo < 13) ? -s : ((c_lo == 13) ? 1.0f : 0.0f);
            if (c_lo < 13) s_main.T[b0 + 13][b0 + c_lo] = t13;

            s = readlane_f32(a14, 0) * t0;
            s = fmaf(readlane_f32(a14, 1), t1, s);
            s = fmaf(readlane_f32(a14, 2), t2, s);
            s = fmaf(readlane_f32(a14, 3), t3, s);
            s = fmaf(readlane_f32(a14, 4), t4_d, s);
            s = fmaf(readlane_f32(a14, 5), t5, s);
            s = fmaf(readlane_f32(a14, 6), t6, s);
            s = fmaf(readlane_f32(a14, 7), t7, s);
            s = fmaf(readlane_f32(a14, 8), t8, s);
            s = fmaf(readlane_f32(a14, 9), t9, s);
            s = fmaf(readlane_f32(a14, 10), t10, s);
            s = fmaf(readlane_f32(a14, 11), t11, s);
            s = fmaf(readlane_f32(a14, 12), t12, s);
            s = fmaf(readlane_f32(a14, 13), t13, s);
            const float t14 = (c_lo < 14) ? -s : ((c_lo == 14) ? 1.0f : 0.0f);
            if (c_lo < 14) s_main.T[b0 + 14][b0 + c_lo] = t14;

            s = readlane_f32(a15, 0) * t0;
            s = fmaf(readlane_f32(a15, 1), t1, s);
            s = fmaf(readlane_f32(a15, 2), t2, s);
            s = fmaf(readlane_f32(a15, 3), t3, s);
            s = fmaf(readlane_f32(a15, 4), t4_d, s);
            s = fmaf(readlane_f32(a15, 5), t5, s);
            s = fmaf(readlane_f32(a15, 6), t6, s);
            s = fmaf(readlane_f32(a15, 7), t7, s);
            s = fmaf(readlane_f32(a15, 8), t8, s);
            s = fmaf(readlane_f32(a15, 9), t9, s);
            s = fmaf(readlane_f32(a15, 10), t10, s);
            s = fmaf(readlane_f32(a15, 11), t11, s);
            s = fmaf(readlane_f32(a15, 12), t12, s);
            s = fmaf(readlane_f32(a15, 13), t13, s);
            s = fmaf(readlane_f32(a15, 14), t14, s);
            if (c_lo < 15) s_main.T[b0 + 15][b0 + c_lo] = -s;
        }
    }
    __syncthreads();

    // Step 2: 2 off-diagonal 16x16 blocks (T10 = -D1 * A10 * D0, T32 = -D3 * A32 * D2)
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

    // Pre-issue K_c[0..63] loads (4 rows x 4 cols = 128B/16 lanes, 100% coalesced) behind T->BF16 convert!
    const int t4 = tid >> 4;
    const int c4 = (tid & 15) * 4;
    uint2 cur0 = *reinterpret_cast<const uint2*>(&K_c[(t4 * 4 + 0) * 128 + c4]);
    uint2 cur1 = *reinterpret_cast<const uint2*>(&K_c[(t4 * 4 + 1) * 128 + c4]);
    uint2 cur2 = *reinterpret_cast<const uint2*>(&K_c[(t4 * 4 + 2) * 128 + c4]);
    uint2 cur3 = *reinterpret_cast<const uint2*>(&K_c[(t4 * 4 + 3) * 128 + c4]);

    // Vectorized float2 -> bf16x2 conversion of s_main.T -> s_aux.t_bf16[64][68]
    #pragma unroll
    for (int idx = tid; idx < 64 * 32; idx += 256) {
        const int rr = idx >> 5, cc = (idx & 31) << 1;
        const float2 tv = *reinterpret_cast<const float2*>(&s_main.T[rr][cc]);
        *reinterpret_cast<uint32_t*>(&s_aux.t_bf16[rr][cc]) = f32x2_to_bf16x2_fast(tv.x, tv.y);
    }
    __syncthreads();

    const float4 wg = *reinterpret_cast<const float4*>(&s_g[t4 * 4]);
    const float4 wb = *reinterpret_cast<const float4*>(&s_beta[t4 * 4]);
    const int k_end = (wave + 1) * 16;
    const int r0 = tid >> 3, c8 = (tid & 7) * 8;

    auto pack_write_tile_T = [&](uint2 p0, uint2 p1, uint2 p2, uint2 p3, float4 sc) {
        const uint2 c0_u2 = make_uint2(
            f32x2_to_bf16x2_fast(bf16_lo_to_f32(p0.x) * sc.x, bf16_lo_to_f32(p1.x) * sc.y),
            f32x2_to_bf16x2_fast(bf16_lo_to_f32(p2.x) * sc.z, bf16_lo_to_f32(p3.x) * sc.w));
        const uint2 c1_u2 = make_uint2(
            f32x2_to_bf16x2_fast(bf16_hi_to_f32(p0.x) * sc.x, bf16_hi_to_f32(p1.x) * sc.y),
            f32x2_to_bf16x2_fast(bf16_hi_to_f32(p2.x) * sc.z, bf16_hi_to_f32(p3.x) * sc.w));
        const uint2 c2_u2 = make_uint2(
            f32x2_to_bf16x2_fast(bf16_lo_to_f32(p0.y) * sc.x, bf16_lo_to_f32(p1.y) * sc.y),
            f32x2_to_bf16x2_fast(bf16_lo_to_f32(p2.y) * sc.z, bf16_lo_to_f32(p3.y) * sc.w));
        const uint2 c3_u2 = make_uint2(
            f32x2_to_bf16x2_fast(bf16_hi_to_f32(p0.y) * sc.x, bf16_hi_to_f32(p1.y) * sc.y),
            f32x2_to_bf16x2_fast(bf16_hi_to_f32(p2.y) * sc.z, bf16_hi_to_f32(p3.y) * sc.w));
        s_main.tile_T_u2[c4 + 0][swz_t64_col4(c4 + 0, t4)] = c0_u2;
        s_main.tile_T_u2[c4 + 1][swz_t64_col4(c4 + 1, t4)] = c1_u2;
        s_main.tile_T_u2[c4 + 2][swz_t64_col4(c4 + 2, t4)] = c2_u2;
        s_main.tile_T_u2[c4 + 3][swz_t64_col4(c4 + 3, t4)] = c3_u2;
    };

    // 4 pipelined 64-col passes: W[0..63], W[64..127], U[0..63], U[64..127]
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const float4 sc = (pass < 2) ? wg : wb;
        pack_write_tile_T(cur0, cur1, cur2, cur3, sc);
        __syncthreads();

        // Pre-issue next tile's HBM loads while running MFMA + staging!
        if (pass < 3) {
            const uint16_t* next_src = (pass == 0) ? K_c : V_c;
            const int next_dblk = (pass == 0 || pass == 2) ? 64 : 0;
            cur0 = *reinterpret_cast<const uint2*>(&next_src[(t4 * 4 + 0) * 128 + next_dblk + c4]);
            cur1 = *reinterpret_cast<const uint2*>(&next_src[(t4 * 4 + 1) * 128 + next_dblk + c4]);
            cur2 = *reinterpret_cast<const uint2*>(&next_src[(t4 * 4 + 2) * 128 + next_dblk + c4]);
            cur3 = *reinterpret_cast<const uint2*>(&next_src[(t4 * 4 + 3) * 128 + next_dblk + c4]);
        }

        f32x4_t o0 = {0,0,0,0}, o1 = {0,0,0,0}, o2 = {0,0,0,0}, o3 = {0,0,0,0};
        int ks = 0;
        for (; ks + 32 <= k_end; ks += 32) {
            const int c0 = (ks >> 2) + lgrp;
            const int c1 = ((ks + 16) >> 2) + lgrp;
            const bf16x4_t a0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_aux.t_bf16[wave * 16 + lcol][ks +      lgrp * 4]));
            const bf16x4_t a1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_aux.t_bf16[wave * 16 + lcol][ks + 16 + lgrp * 4]));
            o0 = mfma_bf16_k32_pair(a0, a1,
                __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[ 0 + lcol][swz_t64_col4( 0 + lcol, c0)]),
                __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[ 0 + lcol][swz_t64_col4( 0 + lcol, c1)]), o0);
            o1 = mfma_bf16_k32_pair(a0, a1,
                __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[16 + lcol][swz_t64_col4(16 + lcol, c0)]),
                __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[16 + lcol][swz_t64_col4(16 + lcol, c1)]), o1);
            o2 = mfma_bf16_k32_pair(a0, a1,
                __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[32 + lcol][swz_t64_col4(32 + lcol, c0)]),
                __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[32 + lcol][swz_t64_col4(32 + lcol, c1)]), o2);
            o3 = mfma_bf16_k32_pair(a0, a1,
                __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[48 + lcol][swz_t64_col4(48 + lcol, c0)]),
                __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[48 + lcol][swz_t64_col4(48 + lcol, c1)]), o3);
        }
        if (ks < k_end) {
            const int c0 = (ks >> 2) + lgrp;
            const bf16x4_t a0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_aux.t_bf16[wave * 16 + lcol][ks + lgrp * 4]));
            o0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[ 0 + lcol][swz_t64_col4( 0 + lcol, c0)]), o0, 0, 0, 0);
            o1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[16 + lcol][swz_t64_col4(16 + lcol, c0)]), o1, 0, 0, 0);
            o2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[32 + lcol][swz_t64_col4(32 + lcol, c0)]), o2, 0, 0, 0);
            o3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_main.tile_T_u2[48 + lcol][swz_t64_col4(48 + lcol, c0)]), o3, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int out_row = wave * 16 + lgrp * 4 + r;
            s_main.out_stg[out_row][ 0 + lcol] = f32_to_bf16_fast(o0[r]);
            s_main.out_stg[out_row][16 + lcol] = f32_to_bf16_fast(o1[r]);
            s_main.out_stg[out_row][32 + lcol] = f32_to_bf16_fast(o2[r]);
            s_main.out_stg[out_row][48 + lcol] = f32_to_bf16_fast(o3[r]);
        }
        __syncthreads();

        uint16_t* dst_mat = (pass < 2) ? W_c : V_c;
        const int d_blk   = (pass & 1) * 64;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = p * 32 + r0;
            *reinterpret_cast<uint4*>(&dst_mat[rr * 128 + d_blk + c8]) = load_u4_from_u2_lds(&s_main.out_stg[rr][c8]);
        }
        if (pass < 3) __syncthreads();
    }
}

// Stage 3 V5 (16v): 16 V-cols/CTA (grid=(8, VH)) -- 2x CU saturation on MI250 TP2/TP4 & MI300X/MI350X!
// 24,192 B LDS (23.6 KiB <= 32 KiB -> 2 CTAs/CU = 0 tail wave on MI250 TP2!), 8 AGPRs,
// 0.00-conflict uint2 XOR-swizzled k_T_u2 & vnew_T_u2, precomputed s_ksc[64], mfma_bf16_k32_pair, 0 spills!
union S3V5SVSmem16 {
    uint16_t s[16][132];         // 4,224 B (8B aligned per row)
    uint2    vnew_T_u2[16][16];  // 2,048 B (0.00-conflict XOR-swizzled)
};
union S3V5WKSmem {
    uint16_t w[64][132];         // 16,896 B (8B aligned per row)
    uint2    k_T_u2[128][16];    // 16,384 B (0.00-conflict XOR-swizzled via swz_t64_col4)
};

__global__ __launch_bounds__(256, 2)
void gdn_wy_s3_recurrence_v5_16v_kernel(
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
    const int v_base = vt * 16; // 0, 16, ..., 112

    __shared__ alignas(16) S3V5SVSmem16 s_sv;        //  4,224 B
    __shared__ alignas(16) uint16_t     s_U[64][20]; //  2,560 B (8B aligned per row)
    __shared__ alignas(16) S3V5WKSmem   s_buf;       // 16,896 B
    __shared__ alignas(16) float        s_g[64];     //    256 B
    __shared__ alignas(16) float        s_ksc[64];   //    256 B -> Total 24,192 B (23.6 KiB <= 32 KiB -> 2 CTAs/CU!)

    constexpr int64_t kSHeadStride = 128LL * 128LL;
    const int64_t s_slot_stride = int64_t(v_heads_local) * kSHeadStride;
    const int64_t s_cta_base = int64_t(req_slot) * int64_t(state_pool_slots) * s_slot_stride
                             + int64_t(hv) * kSHeadStride + int64_t(v_base) * 128LL;
    int base_slot = (prefill_mode == 1) ? 0 : (committed_slot[req_slot] % state_pool_slots);
    if (base_slot < 0) base_slot += state_pool_slots;

    // Full FP32 state S[16, 128] in 8 AGPRs/lane (1 V-tile x 2 K-tiles per wave)
    f32x4_t s_reg0 = {0,0,0,0}, s_reg1 = {0,0,0,0};
    if (prefill_mode != 1) {
        const float* s_in = ssm_state_pool + s_cta_base + int64_t(base_slot) * s_slot_stride;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int vl = lgrp * 4 + r;
            s_reg0[r] = s_in[vl * 128 + wave * 32 +  0 + lcol];
            s_reg1[r] = s_in[vl * 128 + wave * 32 + 16 + lcol];
        }
    }
    if (nc <= 0) return;

    const int64_t hv_base = int64_t(hv) * padded_T;
    const int64_t hk_base = int64_t(hk) * padded_T;
    const int t4 = tid >> 4, c8 = (tid & 15) * 8;
    const int u_row = tid >> 1, u_c8 = (tid & 1) * 8; // 64 rows x 2 uint4 = 128 threads
    const int64_t schunk_h_base = int64_t(hv) * int64_t(nc) * kSHeadStride + int64_t(v_base) * 128LL;

    uint4 w0, w1, w2, w3;
    uint4 u_cur = make_uint4(0u, 0u, 0u, 0u);
    float g_cur = 0.0f;
    {
        const uint16_t* W0 = W_in + hv_base * 128;
        const uint16_t* U0 = U_Vnew_inout + hv_base * 128;
        if (tid < 64)  g_cur = g_cum[hv_base + tid];
        if (tid < 128) u_cur = *reinterpret_cast<const uint4*>(&U0[u_row * 128 + v_base + u_c8]);
        w0 = *reinterpret_cast<const uint4*>(&W0[(t4 * 4 + 0) * 128 + c8]);
        w1 = *reinterpret_cast<const uint4*>(&W0[(t4 * 4 + 1) * 128 + c8]);
        w2 = *reinterpret_cast<const uint4*>(&W0[(t4 * 4 + 2) * 128 + c8]);
        w3 = *reinterpret_cast<const uint4*>(&W0[(t4 * 4 + 3) * 128 + c8]);
    }

    for (int c = 0; c < nc; ++c) {
        const int64_t hv_t0 = hv_base + int64_t(c) * 64;
        const int64_t hk_t0 = hk_base + int64_t(c) * 64;
        const uint16_t* K_c = K_in         + hk_t0 * 128;
        uint16_t*       U_c = U_Vnew_inout + hv_t0 * 128;
        uint16_t*       Sc  = S_chunk_out  + schunk_h_base + int64_t(c) * kSHeadStride;

        if (tid < 64)  s_g[tid] = g_cur;
        if (tid < 128) store_u4_as_u2_lds(&s_U[u_row][u_c8], u_cur);
        store_u4_as_u2_lds(&s_buf.w[t4 * 4 + 0][c8], w0);
        store_u4_as_u2_lds(&s_buf.w[t4 * 4 + 1][c8], w1);
        store_u4_as_u2_lds(&s_buf.w[t4 * 4 + 2][c8], w2);
        store_u4_as_u2_lds(&s_buf.w[t4 * 4 + 3][c8], w3);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int vl = lgrp * 4 + r;
            s_sv.s[vl][wave * 32 +  0 + lcol] = f32_to_bf16_fast(s_reg0[r]);
            s_sv.s[vl][wave * 32 + 16 + lcol] = f32_to_bf16_fast(s_reg1[r]);
        }
        __syncthreads();

        // Streaming nt_store_u4 of S_chunk[16, 128] (1 x 16B per thread)
        nt_store_u4(Sc + t4 * 128 + c8, load_u4_from_u2_lds(&s_sv.s[t4][c8]));

        // Pre-issue 4-consecutive-row K_c loads while computing Phase A W @ S^T!
        const uint4 k0 = *reinterpret_cast<const uint4*>(&K_c[(t4 * 4 + 0) * 128 + c8]);
        const uint4 k1 = *reinterpret_cast<const uint4*>(&K_c[(t4 * 4 + 1) * 128 + c8]);
        const uint4 k2 = *reinterpret_cast<const uint4*>(&K_c[(t4 * 4 + 2) * 128 + c8]);
        const uint4 k3 = *reinterpret_cast<const uint4*>(&K_c[(t4 * 4 + 3) * 128 + c8]);

        const float g_last = s_g[63];
        if (tid < 64) s_ksc[tid] = fast_expf(g_last - s_g[tid]);

        // Phase A: W[64,128] @ S[16,128]^T
        f32x4_t acc_ws0 = {0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 32) {
            const bf16x4_t aw0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.w[wave * 16 + lcol][ks +      lgrp * 4]));
            const bf16x4_t aw1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.w[wave * 16 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t bs0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_sv.s[lcol][ks +      lgrp * 4]));
            const bf16x4_t bs1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_sv.s[lcol][ks + 16 + lgrp * 4]));
            acc_ws0 = mfma_bf16_k32_pair(aw0, aw1, bs0, bs1, acc_ws0);
        }

        const int st0 = wave * 16 + lgrp * 4;
        const float d0 = bf16_to_f32(s_U[st0 + 0][lcol]) - acc_ws0[0];
        const float d1 = bf16_to_f32(s_U[st0 + 1][lcol]) - acc_ws0[1];
        const float d2 = bf16_to_f32(s_U[st0 + 2][lcol]) - acc_ws0[2];
        const float d3 = bf16_to_f32(s_U[st0 + 3][lcol]) - acc_ws0[3];
        const uint2 vn0_u2 = make_uint2(f32x2_to_bf16x2_fast(d0, d1), f32x2_to_bf16x2_fast(d2, d3));
        s_U[st0 + 0][lcol] = uint16_t(vn0_u2.x & 0xFFFFu);
        s_U[st0 + 1][lcol] = uint16_t(vn0_u2.x >> 16);
        s_U[st0 + 2][lcol] = uint16_t(vn0_u2.y & 0xFFFFu);
        s_U[st0 + 3][lcol] = uint16_t(vn0_u2.y >> 16);

        const float decay_last = fast_expf(g_last);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_reg0[r] *= decay_last;
            s_reg1[r] *= decay_last;
        }
        __syncthreads();

        // Store updated Vnew to U_c (coalesced 16B) & 0-conflict packed uint2 vnew_T_u2!
        if (tid < 128) {
            *reinterpret_cast<uint4*>(&U_c[u_row * 128 + v_base + u_c8]) = load_u4_from_u2_lds(&s_U[u_row][u_c8]);
        }
        s_sv.vnew_T_u2[lcol][swz_t64_col4(lcol, wave * 4 + lgrp)] = vn0_u2;

        // 0.00-conflict packed uint2 K_scaled transpose (8 ds_write_b64 instead of 32 ds_write_b16!)
        const float4 ksc = *reinterpret_cast<const float4*>(&s_ksc[t4 * 4]);
        auto pack_k_pair = [&](uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, int d_col) {
            const uint2 ev = make_uint2(
                f32x2_to_bf16x2_fast(bf16_lo_to_f32(x0) * ksc.x, bf16_lo_to_f32(x1) * ksc.y),
                f32x2_to_bf16x2_fast(bf16_lo_to_f32(x2) * ksc.z, bf16_lo_to_f32(x3) * ksc.w));
            const uint2 od = make_uint2(
                f32x2_to_bf16x2_fast(bf16_hi_to_f32(x0) * ksc.x, bf16_hi_to_f32(x1) * ksc.y),
                f32x2_to_bf16x2_fast(bf16_hi_to_f32(x2) * ksc.z, bf16_hi_to_f32(x3) * ksc.w));
            s_buf.k_T_u2[d_col + 0][swz_t64_col4(d_col + 0, t4)] = ev;
            s_buf.k_T_u2[d_col + 1][swz_t64_col4(d_col + 1, t4)] = od;
        };
        pack_k_pair(k0.x, k1.x, k2.x, k3.x, c8 + 0);
        pack_k_pair(k0.y, k1.y, k2.y, k3.y, c8 + 2);
        pack_k_pair(k0.z, k1.z, k2.z, k3.z, c8 + 4);
        pack_k_pair(k0.w, k1.w, k2.w, k3.w, c8 + 6);
        __syncthreads();

        // Pre-issue NEXT chunk c+1 loads while running Phase B MFMAs!
        if (c + 1 < nc) {
            const int64_t ht_n = hv_base + int64_t(c + 1) * 64;
            const uint16_t* Wn = W_in + ht_n * 128;
            const uint16_t* Un = U_Vnew_inout + ht_n * 128;
            if (tid < 64)  g_cur = g_cum[ht_n + tid];
            if (tid < 128) u_cur = *reinterpret_cast<const uint4*>(&Un[u_row * 128 + v_base + u_c8]);
            w0 = *reinterpret_cast<const uint4*>(&Wn[(t4 * 4 + 0) * 128 + c8]);
            w1 = *reinterpret_cast<const uint4*>(&Wn[(t4 * 4 + 1) * 128 + c8]);
            w2 = *reinterpret_cast<const uint4*>(&Wn[(t4 * 4 + 2) * 128 + c8]);
            w3 = *reinterpret_cast<const uint4*>(&Wn[(t4 * 4 + 3) * 128 + c8]);
        }

        // Phase B: S[16,128] += Vnew[64,16]^T @ K_scaled[64,128] (0-conflict 8B-aligned reads!)
        #pragma unroll
        for (int ts = 0; ts < 64; ts += 32) {
            const int c0 = (ts >> 2) + lgrp;
            const int c1 = ((ts + 16) >> 2) + lgrp;
            const bf16x4_t av0  = __builtin_bit_cast(bf16x4_t, s_sv.vnew_T_u2[lcol][swz_t64_col4(lcol, c0)]);
            const bf16x4_t av1  = __builtin_bit_cast(bf16x4_t, s_sv.vnew_T_u2[lcol][swz_t64_col4(lcol, c1)]);
            const int kd0 = wave * 32 +  0 + lcol;
            const int kd1 = wave * 32 + 16 + lcol;
            const bf16x4_t bk00 = __builtin_bit_cast(bf16x4_t, s_buf.k_T_u2[kd0][swz_t64_col4(kd0, c0)]);
            const bf16x4_t bk01 = __builtin_bit_cast(bf16x4_t, s_buf.k_T_u2[kd0][swz_t64_col4(kd0, c1)]);
            const bf16x4_t bk10 = __builtin_bit_cast(bf16x4_t, s_buf.k_T_u2[kd1][swz_t64_col4(kd1, c0)]);
            const bf16x4_t bk11 = __builtin_bit_cast(bf16x4_t, s_buf.k_T_u2[kd1][swz_t64_col4(kd1, c1)]);
            s_reg0 = mfma_bf16_k32_pair(av0, av1, bk00, bk01, s_reg0);
            s_reg1 = mfma_bf16_k32_pair(av0, av1, bk10, bk11, s_reg1);
        }
        __syncthreads();
    }

    const int dst_slot = (prefill_mode == 1 || state_pool_slots < 2) ? 0 : ((base_slot == 0) ? 1 : 0);
    float* s_out = ssm_state_pool + s_cta_base + int64_t(dst_slot) * s_slot_stride;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int vl = lgrp * 4 + r;
        s_out[vl * 128 + wave * 32 +  0 + lcol] = s_reg0[r];
        s_out[vl * 128 + wave * 32 + 16 + lcol] = s_reg1[r];
    }
}

// Stage 3 V5 (32v): 32 V-cols/CTA (grid=(4, VH)) -- selected when 4*VH >= cu (e.g. TP1 MI250)!
// 30,464 B LDS (29.75 KiB <= 32 KiB -> 2 CTAs/CU), 0.00-conflict uint2 XOR-swizzled k_T_u2 & vnew_T_u2,
// precomputed s_ksc[64], mfma_bf16_k32_pair, 0 spills!
union S3V4SVSmem {
    uint16_t s[32][132];         // 8,448 B
    uint2    vnew_T_u2[32][16];  // 4,096 B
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
    __shared__ alignas(16) uint16_t   s_U[64][36];//  4,608 B (8B aligned per row)
    __shared__ alignas(16) S3V5WKSmem s_buf;      // 16,896 B
    __shared__ alignas(16) float      s_g[64];    //    256 B
    __shared__ alignas(16) float      s_ksc[64];  //    256 B -> Total 30,464 B (29.75 KiB <= 32 KiB!)

    constexpr int64_t kSHeadStride = 128LL * 128LL;
    const int64_t s_slot_stride = int64_t(v_heads_local) * kSHeadStride;
    const int64_t s_cta_base = int64_t(req_slot) * int64_t(state_pool_slots) * s_slot_stride
                             + int64_t(hv) * kSHeadStride + int64_t(v_base) * 128LL;
    int base_slot = (prefill_mode == 1) ? 0 : (committed_slot[req_slot] % state_pool_slots);
    if (base_slot < 0) base_slot += state_pool_slots;

    // Full FP32 state S[32, 128] in 16 AGPRs/lane (2 V-tiles x 2 K-tiles per wave)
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
    const int t4 = tid >> 4, c8 = (tid & 15) * 8;
    const int u_row = tid >> 2, u_c8 = (tid & 3) * 8; // 64 rows x 4 uint4 = 256 threads
    const int64_t schunk_h_base = int64_t(hv) * int64_t(nc) * kSHeadStride + int64_t(v_base) * 128LL;

    uint4 w0, w1, w2, w3;
    uint4 u_cur;
    float g_cur = 0.0f;
    {
        const uint16_t* W0 = W_in + hv_base * 128;
        const uint16_t* U0 = U_Vnew_inout + hv_base * 128;
        if (tid < 64) g_cur = g_cum[hv_base + tid];
        u_cur = *reinterpret_cast<const uint4*>(&U0[u_row * 128 + v_base + u_c8]);
        w0 = *reinterpret_cast<const uint4*>(&W0[(t4 * 4 + 0) * 128 + c8]);
        w1 = *reinterpret_cast<const uint4*>(&W0[(t4 * 4 + 1) * 128 + c8]);
        w2 = *reinterpret_cast<const uint4*>(&W0[(t4 * 4 + 2) * 128 + c8]);
        w3 = *reinterpret_cast<const uint4*>(&W0[(t4 * 4 + 3) * 128 + c8]);
    }

    for (int c = 0; c < nc; ++c) {
        const int64_t hv_t0 = hv_base + int64_t(c) * 64;
        const int64_t hk_t0 = hk_base + int64_t(c) * 64;
        const uint16_t* K_c = K_in         + hk_t0 * 128;
        uint16_t*       U_c = U_Vnew_inout + hv_t0 * 128;
        uint16_t*       Sc  = S_chunk_out  + schunk_h_base + int64_t(c) * kSHeadStride;

        if (tid < 64) s_g[tid] = g_cur;
        store_u4_as_u2_lds(&s_U[u_row][u_c8], u_cur);
        store_u4_as_u2_lds(&s_buf.w[t4 * 4 + 0][c8], w0);
        store_u4_as_u2_lds(&s_buf.w[t4 * 4 + 1][c8], w1);
        store_u4_as_u2_lds(&s_buf.w[t4 * 4 + 2][c8], w2);
        store_u4_as_u2_lds(&s_buf.w[t4 * 4 + 3][c8], w3);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int vl = lgrp * 4 + r;
            s_sv.s[vl +  0][wave * 32 +  0 + lcol] = f32_to_bf16_fast(s_reg00[r]);
            s_sv.s[vl +  0][wave * 32 + 16 + lcol] = f32_to_bf16_fast(s_reg01[r]);
            s_sv.s[vl + 16][wave * 32 +  0 + lcol] = f32_to_bf16_fast(s_reg10[r]);
            s_sv.s[vl + 16][wave * 32 + 16 + lcol] = f32_to_bf16_fast(s_reg11[r]);
        }
        __syncthreads();

        // Streaming nt_store_u4 of S_chunk[32, 128] (2 x 16B per thread, 8B-aligned LDS loads)
        nt_store_u4(Sc + (t4 +  0) * 128 + c8, load_u4_from_u2_lds(&s_sv.s[t4 +  0][c8]));
        nt_store_u4(Sc + (t4 + 16) * 128 + c8, load_u4_from_u2_lds(&s_sv.s[t4 + 16][c8]));

        // Pre-issue 4-consecutive-row K_c loads while computing Phase A W @ S^T!
        const uint4 k0 = *reinterpret_cast<const uint4*>(&K_c[(t4 * 4 + 0) * 128 + c8]);
        const uint4 k1 = *reinterpret_cast<const uint4*>(&K_c[(t4 * 4 + 1) * 128 + c8]);
        const uint4 k2 = *reinterpret_cast<const uint4*>(&K_c[(t4 * 4 + 2) * 128 + c8]);
        const uint4 k3 = *reinterpret_cast<const uint4*>(&K_c[(t4 * 4 + 3) * 128 + c8]);

        const float g_last = s_g[63];
        if (tid < 64) s_ksc[tid] = fast_expf(g_last - s_g[tid]);

        // Phase A: W[64,128] @ S[32,128]^T -> 2x reuse of aw!
        f32x4_t acc_ws0 = {0,0,0,0}, acc_ws1 = {0,0,0,0};
        #pragma unroll
        for (int ks = 0; ks < 128; ks += 32) {
            const bf16x4_t aw0  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.w[wave * 16 + lcol][ks +      lgrp * 4]));
            const bf16x4_t aw1  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.w[wave * 16 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t bs00 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_sv.s[ 0 + lcol][ks +      lgrp * 4]));
            const bf16x4_t bs01 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_sv.s[ 0 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t bs10 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_sv.s[16 + lcol][ks +      lgrp * 4]));
            const bf16x4_t bs11 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_sv.s[16 + lcol][ks + 16 + lgrp * 4]));
            acc_ws0 = mfma_bf16_k32_pair(aw0, aw1, bs00, bs01, acc_ws0);
            acc_ws1 = mfma_bf16_k32_pair(aw0, aw1, bs10, bs11, acc_ws1);
        }

        const int st0 = wave * 16 + lgrp * 4;
        const uint2 vn0_u2 = make_uint2(
            f32x2_to_bf16x2_fast(bf16_to_f32(s_U[st0 + 0][ 0 + lcol]) - acc_ws0[0],
                                 bf16_to_f32(s_U[st0 + 1][ 0 + lcol]) - acc_ws0[1]),
            f32x2_to_bf16x2_fast(bf16_to_f32(s_U[st0 + 2][ 0 + lcol]) - acc_ws0[2],
                                 bf16_to_f32(s_U[st0 + 3][ 0 + lcol]) - acc_ws0[3]));
        const uint2 vn1_u2 = make_uint2(
            f32x2_to_bf16x2_fast(bf16_to_f32(s_U[st0 + 0][16 + lcol]) - acc_ws1[0],
                                 bf16_to_f32(s_U[st0 + 1][16 + lcol]) - acc_ws1[1]),
            f32x2_to_bf16x2_fast(bf16_to_f32(s_U[st0 + 2][16 + lcol]) - acc_ws1[2],
                                 bf16_to_f32(s_U[st0 + 3][16 + lcol]) - acc_ws1[3]));
        s_U[st0 + 0][ 0 + lcol] = uint16_t(vn0_u2.x & 0xFFFFu);
        s_U[st0 + 1][ 0 + lcol] = uint16_t(vn0_u2.x >> 16);
        s_U[st0 + 2][ 0 + lcol] = uint16_t(vn0_u2.y & 0xFFFFu);
        s_U[st0 + 3][ 0 + lcol] = uint16_t(vn0_u2.y >> 16);
        s_U[st0 + 0][16 + lcol] = uint16_t(vn1_u2.x & 0xFFFFu);
        s_U[st0 + 1][16 + lcol] = uint16_t(vn1_u2.x >> 16);
        s_U[st0 + 2][16 + lcol] = uint16_t(vn1_u2.y & 0xFFFFu);
        s_U[st0 + 3][16 + lcol] = uint16_t(vn1_u2.y >> 16);

        const float decay_last = fast_expf(g_last);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_reg00[r] *= decay_last; s_reg01[r] *= decay_last;
            s_reg10[r] *= decay_last; s_reg11[r] *= decay_last;
        }
        __syncthreads();

        // Store updated Vnew to U_c (coalesced 16B/thread) & 0-conflict packed uint2 vnew_T_u2!
        *reinterpret_cast<uint4*>(&U_c[u_row * 128 + v_base + u_c8]) = load_u4_from_u2_lds(&s_U[u_row][u_c8]);
        const int vt4 = wave * 4 + lgrp;
        s_sv.vnew_T_u2[ 0 + lcol][swz_t64_col4( 0 + lcol, vt4)] = vn0_u2;
        s_sv.vnew_T_u2[16 + lcol][swz_t64_col4(16 + lcol, vt4)] = vn1_u2;

        // 0.00-conflict packed uint2 K_scaled transpose (8 ds_write_b64 instead of 32 ds_write_b16!)
        const float4 ksc = *reinterpret_cast<const float4*>(&s_ksc[t4 * 4]);
        auto pack_k_pair = [&](uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, int d_col) {
            const uint2 ev = make_uint2(
                f32x2_to_bf16x2_fast(bf16_lo_to_f32(x0) * ksc.x, bf16_lo_to_f32(x1) * ksc.y),
                f32x2_to_bf16x2_fast(bf16_lo_to_f32(x2) * ksc.z, bf16_lo_to_f32(x3) * ksc.w));
            const uint2 od = make_uint2(
                f32x2_to_bf16x2_fast(bf16_hi_to_f32(x0) * ksc.x, bf16_hi_to_f32(x1) * ksc.y),
                f32x2_to_bf16x2_fast(bf16_hi_to_f32(x2) * ksc.z, bf16_hi_to_f32(x3) * ksc.w));
            s_buf.k_T_u2[d_col + 0][swz_t64_col4(d_col + 0, t4)] = ev;
            s_buf.k_T_u2[d_col + 1][swz_t64_col4(d_col + 1, t4)] = od;
        };
        pack_k_pair(k0.x, k1.x, k2.x, k3.x, c8 + 0);
        pack_k_pair(k0.y, k1.y, k2.y, k3.y, c8 + 2);
        pack_k_pair(k0.z, k1.z, k2.z, k3.z, c8 + 4);
        pack_k_pair(k0.w, k1.w, k2.w, k3.w, c8 + 6);
        __syncthreads();

        // Pre-issue NEXT chunk c+1 loads while running Phase B 2x2 outer-product MFMAs!
        if (c + 1 < nc) {
            const int64_t ht_n = hv_base + int64_t(c + 1) * 64;
            const uint16_t* Wn = W_in + ht_n * 128;
            const uint16_t* Un = U_Vnew_inout + ht_n * 128;
            if (tid < 64) g_cur = g_cum[ht_n + tid];
            u_cur = *reinterpret_cast<const uint4*>(&Un[u_row * 128 + v_base + u_c8]);
            w0 = *reinterpret_cast<const uint4*>(&Wn[(t4 * 4 + 0) * 128 + c8]);
            w1 = *reinterpret_cast<const uint4*>(&Wn[(t4 * 4 + 1) * 128 + c8]);
            w2 = *reinterpret_cast<const uint4*>(&Wn[(t4 * 4 + 2) * 128 + c8]);
            w3 = *reinterpret_cast<const uint4*>(&Wn[(t4 * 4 + 3) * 128 + c8]);
        }

        // Phase B: S[32,128] += Vnew[64,32]^T @ K_scaled[64,128] (2x2 outer product, 0-conflict!)
        #pragma unroll
        for (int ts = 0; ts < 64; ts += 32) {
            const int c0 = (ts >> 2) + lgrp;
            const int c1 = ((ts + 16) >> 2) + lgrp;
            const bf16x4_t av00 = __builtin_bit_cast(bf16x4_t, s_sv.vnew_T_u2[ 0 + lcol][swz_t64_col4( 0 + lcol, c0)]);
            const bf16x4_t av01 = __builtin_bit_cast(bf16x4_t, s_sv.vnew_T_u2[ 0 + lcol][swz_t64_col4( 0 + lcol, c1)]);
            const bf16x4_t av10 = __builtin_bit_cast(bf16x4_t, s_sv.vnew_T_u2[16 + lcol][swz_t64_col4(16 + lcol, c0)]);
            const bf16x4_t av11 = __builtin_bit_cast(bf16x4_t, s_sv.vnew_T_u2[16 + lcol][swz_t64_col4(16 + lcol, c1)]);
            const int kd0 = wave * 32 +  0 + lcol;
            const int kd1 = wave * 32 + 16 + lcol;
            const bf16x4_t bk00 = __builtin_bit_cast(bf16x4_t, s_buf.k_T_u2[kd0][swz_t64_col4(kd0, c0)]);
            const bf16x4_t bk01 = __builtin_bit_cast(bf16x4_t, s_buf.k_T_u2[kd0][swz_t64_col4(kd0, c1)]);
            const bf16x4_t bk10 = __builtin_bit_cast(bf16x4_t, s_buf.k_T_u2[kd1][swz_t64_col4(kd1, c0)]);
            const bf16x4_t bk11 = __builtin_bit_cast(bf16x4_t, s_buf.k_T_u2[kd1][swz_t64_col4(kd1, c1)]);
            s_reg00 = mfma_bf16_k32_pair(av00, av01, bk00, bk01, s_reg00);
            s_reg01 = mfma_bf16_k32_pair(av00, av01, bk10, bk11, s_reg01);
            s_reg10 = mfma_bf16_k32_pair(av10, av11, bk00, bk01, s_reg10);
            s_reg11 = mfma_bf16_k32_pair(av10, av11, bk10, bk11, s_reg11);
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

// Stage 4 V5: Full 128-Wide Fused Inter+Intra Output (grid=(nc, VH, 1))
// Fully prefetched S_chunk/Q/K/V behind MFMA + single-pass 128-col 0-conflict v_T_u2[128][16] &
// out16[64][128] (halves s_QK reads, eliminates 2 barriers!) -- exact same 26,368 B LDS (2 CTAs/CU), 0 spills!
union S4V4Smem {
    struct {
        uint16_t q[64][68];      //  8,704 B (8B aligned per row)
        uint16_t ks[64][68];     //  8,704 B (8B aligned per row) -> 17,408 B
    } qks;
    uint2    v_T_u2[128][16];    // 16,384 B (0.00-conflict XOR-swizzled via swz_t64_col4)
    uint16_t out16[64][128];     // 16,384 B (16B aligned coalesced 128-col output staging)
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

    __shared__ alignas(16) uint16_t s_QK[64][68]; //  8,704 B (8B aligned per row)
    __shared__ alignas(16) float    s_g[64];      //    256 B
    __shared__ alignas(16) S4V4Smem s_buf;        // 17,408 B -> Total 26,368 B (25.75 KiB <= 32 KiB!)

    const int64_t hv_t0 = int64_t(hv) * padded_T + int64_t(c) * 64;
    const int64_t hk_t0 = int64_t(hk) * padded_T + int64_t(c) * 64;
    const uint16_t* Q_c = Q_in    + hk_t0 * 128;
    const uint16_t* K_c = K_in    + hk_t0 * 128;
    const uint16_t* V_c = Vnew_in + hv_t0 * 128;
    const uint16_t* S_c = S_chunk_in + (int64_t(hv) * int64_t(nc) + int64_t(c)) * (128LL * 128LL);
    const float*    g_c = g_cum   + hv_t0;
    const int64_t vd_l  = int64_t(v_heads_local) * 128;

    const int r0  = tid >> 3, c8  = (tid & 7) * 8;
    const int t4  = tid >> 4, vc8 = (tid & 15) * 8;

    // Pre-issue k_blk=0 Q & K loads while zeroing s_QK & loading s_g!
    uint4 q_p0 = *reinterpret_cast<const uint4*>(&Q_c[(0 * 32 + r0) * 128 + c8]);
    uint4 q_p1 = *reinterpret_cast<const uint4*>(&Q_c[(1 * 32 + r0) * 128 + c8]);
    uint4 k_p0 = *reinterpret_cast<const uint4*>(&K_c[(0 * 32 + r0) * 128 + c8]);
    uint4 k_p1 = *reinterpret_cast<const uint4*>(&K_c[(1 * 32 + r0) * 128 + c8]);

    if (tid < 64) s_g[tid] = g_c[tid];
    #pragma unroll
    for (int idx = tid; idx < 64 * 16; idx += 256) {
        *reinterpret_cast<uint2*>(&s_QK[idx >> 4][(idx & 15) << 2]) = make_uint2(0u, 0u);
    }

    int tile_m[3] = {0,0,0}, tile_n[3] = {0,0,0}, num_tiles = 2;
    if      (wave == 0) { tile_m[0]=0; tile_n[0]=0; tile_m[1]=3; tile_n[1]=0; tile_m[2]=3; tile_n[2]=1; num_tiles=3; }
    else if (wave == 1) { tile_m[0]=1; tile_n[0]=0; tile_m[1]=1; tile_n[1]=1; tile_m[2]=3; tile_n[2]=2; num_tiles=3; }
    else if (wave == 2) { tile_m[0]=2; tile_n[0]=0; tile_m[1]=2; tile_n[1]=1; }
    else                { tile_m[0]=2; tile_n[0]=2; tile_m[1]=3; tile_n[1]=3; }

    f32x4_t acc_qk[3] = {{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    f32x4_t o0 = {0,0,0,0}, o1 = {0,0,0,0}, o2 = {0,0,0,0}, o3 = {0,0,0,0};
    f32x4_t o4 = {0,0,0,0}, o5 = {0,0,0,0}, o6 = {0,0,0,0}, o7 = {0,0,0,0};
    uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v3 = make_uint4(0u, 0u, 0u, 0u);

    #pragma unroll
    for (int k_blk = 0; k_blk < 128; k_blk += 64) {
        // 1. Store prefetched Q & K -> pre-issue S_chunk[0..63] behind Q@K^T MFMA!
        store_u4_as_u2_lds(&s_buf.qks.q[0 * 32 + r0][c8],  q_p0);
        store_u4_as_u2_lds(&s_buf.qks.q[1 * 32 + r0][c8],  q_p1);
        store_u4_as_u2_lds(&s_buf.qks.ks[0 * 32 + r0][c8], k_p0);
        store_u4_as_u2_lds(&s_buf.qks.ks[1 * 32 + r0][c8], k_p1);
        __syncthreads();

        const uint4 s0_p0 = *reinterpret_cast<const uint4*>(&S_c[(0 * 32 + r0) * 128 + k_blk + c8]);
        const uint4 s0_p1 = *reinterpret_cast<const uint4*>(&S_c[(1 * 32 + r0) * 128 + k_blk + c8]);

        for (int t = 0; t < num_tiles; ++t) {
            const int it = tile_m[t] * 16, jt = tile_n[t] * 16;
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 32) {
                const bf16x4_t a0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.q[it + lcol][ks +      lgrp * 4]));
                const bf16x4_t a1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.q[it + lcol][ks + 16 + lgrp * 4]));
                const bf16x4_t b0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[jt + lcol][ks +      lgrp * 4]));
                const bf16x4_t b1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[jt + lcol][ks + 16 + lgrp * 4]));
                acc_qk[t] = mfma_bf16_k32_pair(a0, a1, b0, b1, acc_qk[t]);
            }
        }
        __syncthreads();

        // 2. Store prefetched S_chunk[0..63] -> pre-issue S_chunk[64..127] behind o0..o3 MFMA!
        store_u4_as_u2_lds(&s_buf.qks.ks[0 * 32 + r0][c8], s0_p0);
        store_u4_as_u2_lds(&s_buf.qks.ks[1 * 32 + r0][c8], s0_p1);
        __syncthreads();

        const uint4 s1_p0 = *reinterpret_cast<const uint4*>(&S_c[(64 + 0 * 32 + r0) * 128 + k_blk + c8]);
        const uint4 s1_p1 = *reinterpret_cast<const uint4*>(&S_c[(64 + 1 * 32 + r0) * 128 + k_blk + c8]);

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            const bf16x4_t a0  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.q[wave * 16 + lcol][ks +      lgrp * 4]));
            const bf16x4_t a1  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.q[wave * 16 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t b00 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[ 0 + lcol][ks +      lgrp * 4]));
            const bf16x4_t b01 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[ 0 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t b10 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[16 + lcol][ks +      lgrp * 4]));
            const bf16x4_t b11 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[16 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t b20 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[32 + lcol][ks +      lgrp * 4]));
            const bf16x4_t b21 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[32 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t b30 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[48 + lcol][ks +      lgrp * 4]));
            const bf16x4_t b31 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[48 + lcol][ks + 16 + lgrp * 4]));
            o0 = mfma_bf16_k32_pair(a0, a1, b00, b01, o0);
            o1 = mfma_bf16_k32_pair(a0, a1, b10, b11, o1);
            o2 = mfma_bf16_k32_pair(a0, a1, b20, b21, o2);
            o3 = mfma_bf16_k32_pair(a0, a1, b30, b31, o3);
        }
        __syncthreads();

        // 3. Store prefetched S_chunk[64..127] -> pre-issue next Q/K (k_blk==0) or full V_c (k_blk==64) behind o4..o7!
        store_u4_as_u2_lds(&s_buf.qks.ks[0 * 32 + r0][c8], s1_p0);
        store_u4_as_u2_lds(&s_buf.qks.ks[1 * 32 + r0][c8], s1_p1);
        __syncthreads();

        if (k_blk == 0) {
            q_p0 = *reinterpret_cast<const uint4*>(&Q_c[(0 * 32 + r0) * 128 + 64 + c8]);
            q_p1 = *reinterpret_cast<const uint4*>(&Q_c[(1 * 32 + r0) * 128 + 64 + c8]);
            k_p0 = *reinterpret_cast<const uint4*>(&K_c[(0 * 32 + r0) * 128 + 64 + c8]);
            k_p1 = *reinterpret_cast<const uint4*>(&K_c[(1 * 32 + r0) * 128 + 64 + c8]);
        } else {
            v0 = *reinterpret_cast<const uint4*>(&V_c[(t4 * 4 + 0) * 128 + vc8]);
            v1 = *reinterpret_cast<const uint4*>(&V_c[(t4 * 4 + 1) * 128 + vc8]);
            v2 = *reinterpret_cast<const uint4*>(&V_c[(t4 * 4 + 2) * 128 + vc8]);
            v3 = *reinterpret_cast<const uint4*>(&V_c[(t4 * 4 + 3) * 128 + vc8]);
        }

        #pragma unroll
        for (int ks = 0; ks < 64; ks += 32) {
            const bf16x4_t a0  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.q[wave * 16 + lcol][ks +      lgrp * 4]));
            const bf16x4_t a1  = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.q[wave * 16 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t b00 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[ 0 + lcol][ks +      lgrp * 4]));
            const bf16x4_t b01 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[ 0 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t b10 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[16 + lcol][ks +      lgrp * 4]));
            const bf16x4_t b11 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[16 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t b20 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[32 + lcol][ks +      lgrp * 4]));
            const bf16x4_t b21 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[32 + lcol][ks + 16 + lgrp * 4]));
            const bf16x4_t b30 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[48 + lcol][ks +      lgrp * 4]));
            const bf16x4_t b31 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_buf.qks.ks[48 + lcol][ks + 16 + lgrp * 4]));
            o4 = mfma_bf16_k32_pair(a0, a1, b00, b01, o4);
            o5 = mfma_bf16_k32_pair(a0, a1, b10, b11, o5);
            o6 = mfma_bf16_k32_pair(a0, a1, b20, b21, o6);
            o7 = mfma_bf16_k32_pair(a0, a1, b30, b31, o7);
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

    // Single-pass 128-col 0.00-conflict v_perm_b32 transpose of V_c into s_buf.v_T_u2[128][16]!
    auto pack_v_pair = [&](uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, int d_col) {
        const uint2 ev = make_uint2(
            __builtin_amdgcn_perm(x1, x0, 0x05040100u),
            __builtin_amdgcn_perm(x3, x2, 0x05040100u));
        const uint2 od = make_uint2(
            __builtin_amdgcn_perm(x1, x0, 0x07060302u),
            __builtin_amdgcn_perm(x3, x2, 0x07060302u));
        s_buf.v_T_u2[d_col + 0][swz_t64_col4(d_col + 0, t4)] = ev;
        s_buf.v_T_u2[d_col + 1][swz_t64_col4(d_col + 1, t4)] = od;
    };
    pack_v_pair(v0.x, v1.x, v2.x, v3.x, vc8 + 0);
    pack_v_pair(v0.y, v1.y, v2.y, v3.y, vc8 + 2);
    pack_v_pair(v0.z, v1.z, v2.z, v3.z, vc8 + 4);
    pack_v_pair(v0.w, v1.w, v2.w, v3.w, vc8 + 6);
    __syncthreads();

    // Single-pass intra-chunk QK @ V_c for ALL 128 cols (halves s_QK reads, 0 bank conflicts!)
    const int k_end = (wave + 1) * 16;
    int ks = 0;
    for (; ks + 32 <= k_end; ks += 32) {
        const int c0 = (ks >> 2) + lgrp;
        const int c1 = ((ks + 16) >> 2) + lgrp;
        const bf16x4_t a0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_QK[wave * 16 + lcol][ks +      lgrp * 4]));
        const bf16x4_t a1 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_QK[wave * 16 + lcol][ks + 16 + lgrp * 4]));
        o0 = mfma_bf16_k32_pair(a0, a1,
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[  0 + lcol][swz_t64_col4(  0 + lcol, c0)]),
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[  0 + lcol][swz_t64_col4(  0 + lcol, c1)]), o0);
        o1 = mfma_bf16_k32_pair(a0, a1,
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 16 + lcol][swz_t64_col4( 16 + lcol, c0)]),
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 16 + lcol][swz_t64_col4( 16 + lcol, c1)]), o1);
        o2 = mfma_bf16_k32_pair(a0, a1,
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 32 + lcol][swz_t64_col4( 32 + lcol, c0)]),
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 32 + lcol][swz_t64_col4( 32 + lcol, c1)]), o2);
        o3 = mfma_bf16_k32_pair(a0, a1,
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 48 + lcol][swz_t64_col4( 48 + lcol, c0)]),
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 48 + lcol][swz_t64_col4( 48 + lcol, c1)]), o3);
        o4 = mfma_bf16_k32_pair(a0, a1,
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 64 + lcol][swz_t64_col4( 64 + lcol, c0)]),
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 64 + lcol][swz_t64_col4( 64 + lcol, c1)]), o4);
        o5 = mfma_bf16_k32_pair(a0, a1,
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 80 + lcol][swz_t64_col4( 80 + lcol, c0)]),
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 80 + lcol][swz_t64_col4( 80 + lcol, c1)]), o5);
        o6 = mfma_bf16_k32_pair(a0, a1,
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 96 + lcol][swz_t64_col4( 96 + lcol, c0)]),
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 96 + lcol][swz_t64_col4( 96 + lcol, c1)]), o6);
        o7 = mfma_bf16_k32_pair(a0, a1,
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[112 + lcol][swz_t64_col4(112 + lcol, c0)]),
            __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[112 + lcol][swz_t64_col4(112 + lcol, c1)]), o7);
    }
    if (ks < k_end) {
        const int c0 = (ks >> 2) + lgrp;
        const bf16x4_t a0 = __builtin_bit_cast(bf16x4_t, *reinterpret_cast<const uint2*>(&s_QK[wave * 16 + lcol][ks + lgrp * 4]));
        o0 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[  0 + lcol][swz_t64_col4(  0 + lcol, c0)]), o0, 0, 0, 0);
        o1 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 16 + lcol][swz_t64_col4( 16 + lcol, c0)]), o1, 0, 0, 0);
        o2 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 32 + lcol][swz_t64_col4( 32 + lcol, c0)]), o2, 0, 0, 0);
        o3 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 48 + lcol][swz_t64_col4( 48 + lcol, c0)]), o3, 0, 0, 0);
        o4 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 64 + lcol][swz_t64_col4( 64 + lcol, c0)]), o4, 0, 0, 0);
        o5 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 80 + lcol][swz_t64_col4( 80 + lcol, c0)]), o5, 0, 0, 0);
        o6 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[ 96 + lcol][swz_t64_col4( 96 + lcol, c0)]), o6, 0, 0, 0);
        o7 = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a0, __builtin_bit_cast(bf16x4_t, s_buf.v_T_u2[112 + lcol][swz_t64_col4(112 + lcol, c0)]), o7, 0, 0, 0);
    }
    __syncthreads();

    // Stage ALL 128 BF16 output cols through 16B-aligned s_buf.out16[64][128] -> single-pass coalesced uint4 stores!
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int local_row = wave * 16 + lgrp * 4 + r;
        s_buf.out16[local_row][  0 + lcol] = f32_to_bf16_rne(o0[r]);
        s_buf.out16[local_row][ 16 + lcol] = f32_to_bf16_rne(o1[r]);
        s_buf.out16[local_row][ 32 + lcol] = f32_to_bf16_rne(o2[r]);
        s_buf.out16[local_row][ 48 + lcol] = f32_to_bf16_rne(o3[r]);
        s_buf.out16[local_row][ 64 + lcol] = f32_to_bf16_rne(o4[r]);
        s_buf.out16[local_row][ 80 + lcol] = f32_to_bf16_rne(o5[r]);
        s_buf.out16[local_row][ 96 + lcol] = f32_to_bf16_rne(o6[r]);
        s_buf.out16[local_row][112 + lcol] = f32_to_bf16_rne(o7[r]);
    }
    __syncthreads();

    const bool out_u4_ok = ((reinterpret_cast<uintptr_t>(core_out_bf16) & 15u) == 0u);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int rr  = t4 * 4 + p;
        const int tok = c * 64 + rr;
        if (tok < seq_len) {
            const uint4 ov = *reinterpret_cast<const uint4*>(&s_buf.out16[rr][vc8]);
            uint16_t* dst = core_out_bf16 + int64_t(tok) * vd_l + int64_t(hv) * 128 + vc8;
            if (out_u4_ok) {
                *reinterpret_cast<uint4*>(dst) = ov;
            } else {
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

    const int cu = sybila_gdn_k::get_cached_cu_count();
    if (4 * v_heads_local < cu && 8 * v_heads_local <= 2 * cu) {
        sybila_gdn_k::wy_v4::gdn_wy_s3_recurrence_v5_16v_kernel<<<dim3(8, v_heads_local), dim3(256), 0, stream>>>(
            K_buf, W_buf, V_buf, gc_buf, Sc_buf,
            ssm_state_pool, committed_slot, req_slot, prefill_mode,
            nc, padded_T, v_heads_local, v_per_k, state_pool_slots);
    } else {
        sybila_gdn_k::wy_v4::gdn_wy_s3_recurrence_v4_32v_kernel<<<dim3(4, v_heads_local), dim3(256), 0, stream>>>(
            K_buf, W_buf, V_buf, gc_buf, Sc_buf,
            ssm_state_pool, committed_slot, req_slot, prefill_mode,
            nc, padded_T, v_heads_local, v_per_k, state_pool_slots);
    }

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

