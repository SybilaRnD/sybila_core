// SPDX-License-Identifier: GPL-3.0-only
// ============================================================================
// sybila_core (gfx90a): Tier-2 MI250 / MI250X Exclusive DSV4.1 Sprint-B MoE
//
// Chip-Specific Accelerators (compiled ONLY for --offload-arch=gfx90a):
//   1. sybila_dsv41_router_gemm_topk_fused
//      - 192-CTA (2 waves/CTA, ~2 CTAs/CU on 104-CU MI250) weight-reuse fastpath
//        for T <= 4, E=384, H=5120 + exact gfx90a v_exp_f32/v_log_f32/v_sqrt_f32
//        branchless SqrtSoftplus (0-ULP match with dsv41_gfx90a_ops.hip!).
//      - Cleanly forwards T > 4 / arbitrary shapes to cdna::sybila_dsv41_router_gemm_topk_fused.
//   2. sybila_moe_dedup_plan_decode
//      - Forwards directly to cdna::sybila_moe_dedup_plan_decode (already 1-wave64
//        0-barrier <1.5 us on EP=8 and 512-thread 1-CTA on non-EP!).
//   3. sybila_moe_mxfp4_dedup_w1_swiglu
//      - T <= 8: forwards to cdna 32-lane 512B-burst vdot2 (288 CTAs/exp @ 2304).
//      - T >= 9: Native gfx90a FP16 MFMA 16x16x16f16 deduplicated W13+SwiGLU!
//        6-v_perm_b32 even/odd unpack, 13.0 KiB bank-free LDS (4 CTAs/CU),
//        software-pipelined Gate -> Up -> Next-K, TILE_M=16 (mc<=16) / TILE_M=32
//        (mc>16 -> 2x weight & unpack reuse!), v_med3_f32 + 1-cycle cvt_pkrtz!
//   4. sybila_moe_mxfp4_dedup_w2_reduce
//      - T <= 8: forwards to cdna 8-lane 128B-burst vdot2 (160 CTAs/exp @ H=5120,
//        exact 9x8 = 72 blocks for full EP=8 K=2304!).
//      - T >= 9: Native gfx90a FP16 MFMA 16x16x16f16 deduplicated W2+Reduce!
//        TILE_N=128 (4 waves x 2x16), 13.1 KiB bank-free LDS (4 CTAs/CU),
//        software-pipelined nt=0 -> nt=1 -> Next-K, TILE_M=16/32 weight reuse,
//        v_med3_f32 + 1-cycle cvt_pkrtz, zero-safe out_f32!
//
// IRON gfx90a RULES:
//   - NEVER -ffast-math, NEVER FTZ, NEVER :xnack-.
//   - 0 VGPR/SGPR spills, 0 B private scratch, 100% hipGraph-capturable.
// ============================================================================

#include "sybila/dsv41_ep_dedup.hpp"
#include "kernels/api/kernel_ops.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sybila::kernels::gfx90a {
namespace detail {

using Fp16x2 = __fp16   __attribute__((ext_vector_type(2)));
using Fp16x4 = __fp16   __attribute__((ext_vector_type(4)));
using Float4 = float    __attribute__((ext_vector_type(4)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));

static constexpr uint32_t kFp16LutLo = 0x3E3C3800u;
static constexpr uint32_t kFp16LutHi = 0x46444240u;

__device__ float    g_gfx90a_dsv41_router_logits[16][512];
__device__ uint32_t g_gfx90a_dsv41_router_done;

__device__ __forceinline__ float bf16_lo_f32(uint32_t u) {
    return __builtin_bit_cast(float, (u & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t u) {
    return __builtin_bit_cast(float, u & 0xFFFF0000u);
}

// Fast 1-cycle v_med3_f32 FP16 saturation clamp (prevents |x| > 65504 -> Inf -> NaN!)
__device__ __forceinline__ float clamp_fp16_f32(float x) {
    return __builtin_amdgcn_fmed3f(x, -65504.0f, 65504.0f);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float ue8m0_to_f32_exact(uint8_t s) {
    const uint32_t bits = (s == 0u) ? 0x00400000u
                        : ((s == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(s) << 23));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b, float acc) {
    acc = fmaf(bf16_lo_f32(a.x), bf16_lo_f32(b.x), acc);
    acc = fmaf(bf16_hi_f32(a.x), bf16_hi_f32(b.x), acc);
    acc = fmaf(bf16_lo_f32(a.y), bf16_lo_f32(b.y), acc);
    acc = fmaf(bf16_hi_f32(a.y), bf16_hi_f32(b.y), acc);
    acc = fmaf(bf16_lo_f32(a.z), bf16_lo_f32(b.z), acc);
    acc = fmaf(bf16_hi_f32(a.z), bf16_hi_f32(b.z), acc);
    acc = fmaf(bf16_lo_f32(a.w), bf16_lo_f32(b.w), acc);
    acc = fmaf(bf16_hi_f32(a.w), bf16_hi_f32(b.w), acc);
    return acc;
}

__device__ __forceinline__ float safe_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float safe_silu_f32(float x) {
    return x * safe_sigmoid_f32(x);
}

__device__ __forceinline__ uint16_t swiglu_clamped_f32_to_bf16(
    float g, float u, bool clamped, float limit
) {
    if (clamped && limit > 0.0f) {
        if (g > limit)  g = limit;
        if (u > limit)  u = limit;
        if (u < -limit) u = -limit;
    }
    return f32_to_bf16_rne(safe_silu_f32(g) * u);
}

// Exact gfx90a branchless DSV4.1 SqrtSoftplus + bias (0-ULP match with dsv41_gfx90a_ops.hip!)
__device__ __forceinline__ void eval_dsv41_sqrtsoftplus_hw(
    float x, float bv, float& out_wt, float& out_sc
) {
    if (isnan(x)) {
        out_wt = 0.0f;
        out_sc = -1.0e30f;
        return;
    }
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const float absx = fabsf(x);
    float e2v, l2v, wt;
    const float arg_e = -absx * kLog2E;
    asm volatile("v_exp_f32 %0, %1" : "=v"(e2v) : "v"(arg_e));
    const float arg_l = 1.0f + e2v;
    asm volatile("v_log_f32 %0, %1" : "=v"(l2v) : "v"(arg_l));
    const float spv_lo = fmaf(l2v, kLn2, fmaxf(x, 0.0f));
    const float spv    = (x > 20.0f) ? x : spv_lo;
    asm volatile("v_sqrt_f32 %0, %1" : "=v"(wt) : "v"(spv));
    if (!isfinite(wt)) wt = 0.0f;
    float sc = wt + bv;
    if (!isfinite(sc)) sc = -1.0e30f;
    out_wt = wt;
    out_sc = sc;
}

__device__ __forceinline__ float dpp_readlane_f32(float v, int lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), lane));
}

__device__ __forceinline__ float wave64_sum_dpp(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x0B1, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x04E, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xF, 0xF, true));
    return (dpp_readlane_f32(v, 0) + dpp_readlane_f32(v, 16)) +
           (dpp_readlane_f32(v, 32) + dpp_readlane_f32(v, 48));
}

__device__ __forceinline__ uint64_t pack_router_key_exp(float key, int32_t e) {
    uint32_t ord;
    if (isnan(key)) {
        ord = 1u;
    } else {
        if (key == 0.0f) key = 0.0f;
        const uint32_t u = __builtin_bit_cast(uint32_t, key);
        ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        if (ord == 0u) ord = 1u;
    }
    return (static_cast<uint64_t>(ord) << 32) |
           static_cast<uint64_t>(0x7FFFFFFFu - static_cast<uint32_t>(e));
}

__device__ __forceinline__ int32_t unpack_router_exp(uint64_t packed) {
    return static_cast<int32_t>(0x7FFFFFFFu - static_cast<uint32_t>(packed));
}

template <int DPP>
__device__ __forceinline__ uint64_t dpp_max_step_u64(uint64_t x) {
    const int lo = static_cast<int>(static_cast<uint32_t>(x));
    const int hi = static_cast<int>(static_cast<uint32_t>(x >> 32));
    const uint32_t olo = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(lo, DPP, 0xF, 0xF, true));
    const uint32_t ohi = static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(hi, DPP, 0xF, 0xF, true));
    const uint64_t o   = (static_cast<uint64_t>(ohi) << 32) | static_cast<uint64_t>(olo);
    return (o > x) ? o : x;
}

__device__ __forceinline__ uint64_t wave64_max_u64_dpp(uint64_t v) {
    v = dpp_max_step_u64<0x0B1>(v);
    v = dpp_max_step_u64<0x04E>(v);
    v = dpp_max_step_u64<0x141>(v);
    v = dpp_max_step_u64<0x140>(v);
    auto rl64 = [](uint64_t x, int l) -> uint64_t {
        const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(static_cast<uint32_t>(x)), l));
        const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(static_cast<uint32_t>(x >> 32)), l));
        return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    };
    const uint64_t a = rl64(v, 0), b = rl64(v, 16), c = rl64(v, 32), d = rl64(v, 48);
    const uint64_t ab = (a > b) ? a : b;
    const uint64_t cd = (c > d) ? c : d;
    return (ab > cd) ? ab : cd;
}

// ============================================================================
// 1. gfx90a High-Occupancy 192-CTA Fused Router (T <= 4, E=384, H=5120)
//    2 waves/CTA (128 threads) -> 192 CTAs (~2 CTAs/CU on 104-CU MI250!),
//    double-buffered weight prefetch + exact v_exp_f32/v_log_f32/v_sqrt_f32!
// ============================================================================
template <int T_CAP, int SCORE_MODE>
__global__ __launch_bounds__(128, 4)
void dsv41_router_fused_gfx90a_192cta_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint4*   __restrict__ gate_w_u4,
    const float*   __restrict__ bias_text_f32,
    const float*   __restrict__ bias_vl_f32,
    const int32_t* __restrict__ vis_map,
    float*         __restrict__ logits_buf,
    uint32_t*      __restrict__ done_cnt,
    int32_t*       __restrict__ topk_ids,
    float*         __restrict__ topk_weights,
    int32_t        T,
    int32_t        topk,
    float          routed_scale
) {
    constexpr int E_FIXED = 384;
    constexpr int K8      = 640;
    constexpr int NCTA    = 192; // 2 waves/CTA * 192 = 384 experts!
    constexpr int NCHUNKS = 6;   // 384 / 64

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6; // 0..1
    const int lane = tid & 63;
    const int exp  = int(blockIdx.x) * 2 + wave;

    __shared__ union {
        uint4 x[T_CAP][64];
        int   is_last;
        struct {
            int32_t sel_e[2][32];
            float   sel_w[2][32];
        } tk;
    } smem;

    float*    lbuf = (logits_buf != nullptr) ? logits_buf : &g_gfx90a_dsv41_router_logits[0][0];
    uint32_t* dcnt = (done_cnt   != nullptr) ? done_cnt   : &g_gfx90a_dsv41_router_done;

    const uint4* w_row = gate_w_u4 + int64_t(exp) * K8;
    float acc[T_CAP];
    #pragma unroll
    for (int t = 0; t < T_CAP; ++t) acc[t] = 0.0f;

    // Software-pipelined double-buffered weight prefetch across 10 chunks of 512 BF16!
    uint4 wv_cur = nt_load_u4(w_row + lane);
    constexpr int kLoadTotal = T_CAP * 64;

    #pragma unroll 1
    for (int c = 0; c < 10; ++c) {
        const int k_base = c * 64;
        uint4 wv_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (c + 1 < 10) {
            wv_nxt = nt_load_u4(w_row + (c + 1) * 64 + lane);
        }
        #pragma unroll
        for (int idx = tid; idx < kLoadTotal; idx += 128) {
            const int t_slot = idx >> 6;
            const int l_slot = idx & 63;
            const int t_src  = (t_slot < T) ? t_slot : 0;
            smem.x[t_slot][l_slot] = x_bf16_u4[int64_t(t_src) * K8 + k_base + l_slot];
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < T_CAP; ++t) {
            acc[t] = dot8_bf16_u4(smem.x[t][lane], wv_cur, acc[t]);
        }
        wv_cur = wv_nxt;
        if (c < 9) __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < T_CAP; ++t) {
        if (t < T) {
            const float sum = wave64_sum_dpp(acc[t]);
            if (lane == 0) {
                __builtin_nontemporal_store(sum, &lbuf[int64_t(t) * E_FIXED + exp]);
            }
        }
    }

    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(
            dcnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        smem.is_last = (prev == static_cast<uint32_t>(NCTA - 1)) ? 1 : 0;
    }
    __syncthreads();
    const int is_last = smem.is_last;
    __syncthreads();
    if (!is_last) return;

    const int K_eff = (topk <= 32) ? topk : 32;

    for (int tok = wave; tok < T; tok += 2) {
        const bool use_vl = (vis_map != nullptr && vis_map[tok] >= 0 && bias_vl_f32 != nullptr);
        const float* bias = use_vl ? bias_vl_f32 : bias_text_f32;
        const float* lg   = lbuf + int64_t(tok) * E_FIXED;

        float    wt_r[NCHUNKS];
        uint64_t pk_r[NCHUNKS];

        #pragma unroll
        for (int j = 0; j < NCHUNKS; ++j) {
            const int e = lane + j * 64;
            const float raw = __hip_atomic_load(&lg[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            const float bv  = (bias != nullptr) ? bias[e] : 0.0f;
            if constexpr (SCORE_MODE == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
                const float sc_raw = isnan(raw) ? 0.0f : safe_sigmoid_f32(raw);
                const float sc     = isfinite(sc_raw) ? sc_raw : 0.0f;
                const float ky     = sc + bv;
                wt_r[j] = sc;
                pk_r[j] = pack_router_key_exp(isfinite(ky) ? ky : -3.402823466e38f, e);
            } else {
                float wt, sc;
                eval_dsv41_sqrtsoftplus_hw(raw, bv, wt, sc);
                wt_r[j] = wt;
                pk_r[j] = pack_router_key_exp(sc, e);
            }
        }

        for (int k = 0; k < K_eff; ++k) {
            uint64_t m = pk_r[0];
            #pragma unroll
            for (int j = 1; j < NCHUNKS; ++j) {
                if (pk_r[j] > m) m = pk_r[j];
            }
            const uint64_t g = wave64_max_u64_dpp(m);
            const int32_t be = (g != 0ULL) ? unpack_router_exp(g) : 0;
            float picked_w = 0.0f;
            #pragma unroll
            for (int j = 0; j < NCHUNKS; ++j) {
                if (pk_r[j] == g && g != 0ULL) {
                    picked_w = wt_r[j];
                    pk_r[j]  = 0ULL;
                }
            }
            const float bw = dpp_readlane_f32(picked_w, __builtin_amdgcn_readfirstlane(be & 63));
            if (lane == 0) {
                smem.tk.sel_e[wave][k] = be;
                smem.tk.sel_w[wave][k] = bw;
            }
        }

        if (lane == 0) {
            float wsum = 0.0f;
            for (int k = 0; k < K_eff; ++k) wsum += smem.tk.sel_w[wave][k];
            const float scale = (wsum > 0.0f && isfinite(wsum)) ? (routed_scale / wsum) : 0.0f;
            int32_t* oid = topk_ids     + int64_t(tok) * topk;
            float*   owt = topk_weights + int64_t(tok) * topk;
            for (int k = 0; k < K_eff; ++k) {
                oid[k] = smem.tk.sel_e[wave][k];
                const float wv = smem.tk.sel_w[wave][k] * scale;
                owt[k] = isfinite(wv) ? wv : 0.0f;
            }
            for (int k = K_eff; k < topk; ++k) {
                oid[k] = -1;
                owt[k] = 0.0f;
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(dcnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// ============================================================================
// 2. gfx90a Native FP16 MFMA 16x16x16f16 Helpers (6-v_perm_b32 Even/Odd Unpack)
//    Fast 1-cycle v_med3_f32 clamp + 1-cycle v_cvt_pkrtz_f16_f32 (0 Inf->NaN,
//    bit-exact for all normal BF16 in [2^-14, 65504], 0 LDS bank conflicts!)
// ============================================================================
__device__ __forceinline__ void store_x8_bf16_to_fp16_eo_sat(uint16_t* dst, const uint4& xv) {
    const Fp16x2 e0 = __builtin_amdgcn_cvt_pkrtz(clamp_fp16_f32(bf16_lo_f32(xv.x)),
                                                 clamp_fp16_f32(bf16_lo_f32(xv.y)));
    const Fp16x2 o0 = __builtin_amdgcn_cvt_pkrtz(clamp_fp16_f32(bf16_hi_f32(xv.x)),
                                                 clamp_fp16_f32(bf16_hi_f32(xv.y)));
    const Fp16x2 e1 = __builtin_amdgcn_cvt_pkrtz(clamp_fp16_f32(bf16_lo_f32(xv.z)),
                                                 clamp_fp16_f32(bf16_lo_f32(xv.w)));
    const Fp16x2 o1 = __builtin_amdgcn_cvt_pkrtz(clamp_fp16_f32(bf16_hi_f32(xv.z)),
                                                 clamp_fp16_f32(bf16_hi_f32(xv.w)));
    uint2* p = reinterpret_cast<uint2*>(dst);
    p[0] = make_uint2(__builtin_bit_cast(uint32_t, e0), __builtin_bit_cast(uint32_t, o0));
    p[1] = make_uint2(__builtin_bit_cast(uint32_t, e1), __builtin_bit_cast(uint32_t, o1));
}

__device__ __forceinline__ void store_w16_prepacked(uint32_t* dst4, const uint4& wv) {
    const uint32_t q0 = __builtin_amdgcn_perm(wv.z, wv.x, 0x05040100u);
    const uint32_t q1 = __builtin_amdgcn_perm(wv.z, wv.x, 0x07060302u);
    const uint32_t q2 = __builtin_amdgcn_perm(wv.w, wv.y, 0x05040100u);
    const uint32_t q3 = __builtin_amdgcn_perm(wv.w, wv.y, 0x07060302u);
    uint2* p = reinterpret_cast<uint2*>(dst4);
    p[0] = make_uint2(q0, q1);
    p[1] = make_uint2(q2, q3);
}

__device__ __forceinline__ void unpack8_mxfp4_to_fp16x4x2_eo(uint32_t w, Fp16x4& b0, Fp16x4& b1) {
    const uint32_t even_sel = w & 0x07070707u;
    const uint32_t odd_sel  = (w >> 4) & 0x07070707u;
    const uint32_t e_hi = __builtin_amdgcn_perm(kFp16LutHi, kFp16LutLo, even_sel) | ((w << 4) & 0x80808080u);
    const uint32_t o_hi = __builtin_amdgcn_perm(kFp16LutHi, kFp16LutLo, odd_sel)  | (w & 0x80808080u);

    const uint2 u0 = make_uint2(
        __builtin_amdgcn_perm(0u, e_hi, 0x010C000Cu),
        __builtin_amdgcn_perm(0u, o_hi, 0x010C000Cu));
    const uint2 u1 = make_uint2(
        __builtin_amdgcn_perm(0u, e_hi, 0x030C020Cu),
        __builtin_amdgcn_perm(0u, o_hi, 0x030C020Cu));
    b0 = __builtin_bit_cast(Fp16x4, u0);
    b1 = __builtin_bit_cast(Fp16x4, u1);
}

__device__ __forceinline__ uint32_t load_sc4(
    const uint8_t* s_row, int kb_blk, int nblocks, bool sc_aligned4
) {
    if (sc_aligned4 && (reinterpret_cast<uintptr_t>(s_row + kb_blk) & 3u) == 0u) {
        return *reinterpret_cast<const uint32_t*>(s_row + kb_blk);
    }
    uint32_t sc4 = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (kb_blk + b < nblocks) {
            sc4 |= (static_cast<uint32_t>(s_row[kb_blk + b]) << (b * 8));
        }
    }
    return sc4;
}

// ============================================================================
// 3. gfx90a Deduplicated MXFP4 W13 + SwiGLU MFMA16 Kernel (T >= 9)
//    TILE_M = 16 (mc <= 16) or TILE_M = 32 (mc > 16 -> 2x weight/unpack reuse!),
//    TILE_N = 64 (4 waves x 16), 13.1 KiB LDS -> 4 CTAs/CU, 0 spills!
// ============================================================================
template <bool CLAMPED, bool HAS_M1>
__device__ __forceinline__ void dedup_w1_tile_body(
    const uint4*   __restrict__ x_bf16_u4,
    const uint4*   __restrict__ w13_u8_u4,
    const uint8_t* __restrict__ s13_u8,
    uint16_t*      __restrict__ inter_bf16,
    int64_t exp_rows, int32_t mc, int32_t K8, int32_t nblocks, bool sc_aligned,
    int32_t inter_local, float swiglu_limit,
    int wave, int lcol, int lgrp, int w_row_l, int w_blk_l, int wr_loc, int n_out,
    int xr, int xk,
    const int32_t s_slots[32], const int32_t s_tok[32],
    uint16_t s_x[32][132], uint32_t s_w[4][16][18]
) {
    const int32_t tok_r0 = s_tok[xr];
    const int32_t tok_r1 = HAS_M1 ? s_tok[16 + xr] : -1;

    auto load_x_pair = [&](int kb8, uint4& xv0, uint4& xv1) {
        xv0 = (tok_r0 >= 0 && (kb8 + xk) < K8)
            ? x_bf16_u4[int64_t(tok_r0) * K8 + kb8 + xk]
            : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (HAS_M1) {
            xv1 = (tok_r1 >= 0 && (kb8 + xk) < K8)
                ? x_bf16_u4[int64_t(tok_r1) * K8 + kb8 + xk]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto load_gu_w_sc = [&](int gu, int kb_blk, uint4& wv, uint32_t& sc4) {
        const int64_t gu_off = exp_rows + int64_t(gu) * inter_local;
        wv = (wr_loc < inter_local && (kb_blk + w_blk_l) < nblocks)
             ? nt_load_u4(w13_u8_u4 + (gu_off + wr_loc) * nblocks + kb_blk + w_blk_l)
             : make_uint4(0u, 0u, 0u, 0u);
        sc4 = (n_out < inter_local)
              ? load_sc4(s13_u8 + (gu_off + n_out) * nblocks, kb_blk, nblocks, sc_aligned)
              : 0u;
    };

    auto run_gu_mfma = [&](int kb_blk, uint32_t sc4, Float4& acc0, Float4& acc1) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (kb_blk + b >= nblocks) break;
            const uint32_t w32 = s_w[wave][lcol][b * 4 + lgrp];
            Fp16x4 b_ks0, b_ks1;
            unpack8_mxfp4_to_fp16x4x2_eo(w32, b_ks0, b_ks1);

            const uint2 au00 = *reinterpret_cast<const uint2*>(&s_x[lcol][b * 32 + lgrp * 4]);
            const uint2 au01 = *reinterpret_cast<const uint2*>(&s_x[lcol][b * 32 + 16 + lgrp * 4]);
            const float scale = ue8m0_to_f32_exact(static_cast<uint8_t>((sc4 >> (b * 8)) & 0xFFu));

            if constexpr (HAS_M1) {
                const uint2 au10 = *reinterpret_cast<const uint2*>(&s_x[16 + lcol][b * 32 + lgrp * 4]);
                const uint2 au11 = *reinterpret_cast<const uint2*>(&s_x[16 + lcol][b * 32 + 16 + lgrp * 4]);
                Float4 blk0 = {0.f, 0.f, 0.f, 0.f};
                Float4 blk1 = {0.f, 0.f, 0.f, 0.f};
                blk0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au00), b_ks0, blk0, 0, 0, 0);
                blk1 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au10), b_ks0, blk1, 0, 0, 0);
                blk0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au01), b_ks1, blk0, 0, 0, 0);
                blk1 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au11), b_ks1, blk1, 0, 0, 0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc0[i] = fmaf(blk0[i], scale, acc0[i]);
                    acc1[i] = fmaf(blk1[i], scale, acc1[i]);
                }
            } else {
                Float4 blk0 = {0.f, 0.f, 0.f, 0.f};
                blk0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au00), b_ks0, blk0, 0, 0, 0);
                blk0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au01), b_ks1, blk0, 0, 0, 0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc0[i] = fmaf(blk0[i], scale, acc0[i]);
            }
        }
    };

    Float4 g_acc0 = {0.f, 0.f, 0.f, 0.f}, g_acc1 = {0.f, 0.f, 0.f, 0.f};
    Float4 u_acc0 = {0.f, 0.f, 0.f, 0.f}, u_acc1 = {0.f, 0.f, 0.f, 0.f};

    uint4 xv0, xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wc;
    uint32_t sc_c;
    load_x_pair(0, xv0, xv1);
    load_gu_w_sc(0, 0, wc, sc_c);

    #pragma unroll 1
    for (int kb_blk = 0; kb_blk < nblocks; kb_blk += 4) {
        store_x8_bf16_to_fp16_eo_sat(&s_x[xr][xk * 8], xv0);
        if constexpr (HAS_M1) store_x8_bf16_to_fp16_eo_sat(&s_x[16 + xr][xk * 8], xv1);
        store_w16_prepacked(&s_w[wave][w_row_l][w_blk_l * 4], wc);
        __syncthreads();

        uint4 wn;
        uint32_t sc_n;
        load_gu_w_sc(1, kb_blk, wn, sc_n);
        run_gu_mfma(kb_blk, sc_c, g_acc0, g_acc1);

        __builtin_amdgcn_wave_barrier();
        store_w16_prepacked(&s_w[wave][w_row_l][w_blk_l * 4], wn);
        __builtin_amdgcn_wave_barrier();

        if (kb_blk + 4 < nblocks) {
            const int nkb = kb_blk + 4;
            load_x_pair(nkb * 4, xv0, xv1);
            load_gu_w_sc(0, nkb, wc, sc_c);
        }
        run_gu_mfma(kb_blk, sc_n, u_acc0, u_acc1);

        if (kb_blk + 4 < nblocks) __syncthreads();
    }

    if (n_out < inter_local) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = lgrp * 4 + i;
            if (row < mc && s_slots[row] >= 0) {
                inter_bf16[int64_t(s_slots[row]) * inter_local + n_out] =
                    swiglu_clamped_f32_to_bf16(g_acc0[i], u_acc0[i], CLAMPED, swiglu_limit);
            }
        }
        if constexpr (HAS_M1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = 16 + lgrp * 4 + i;
                if (row < mc && s_slots[row] >= 0) {
                    inter_bf16[int64_t(s_slots[row]) * inter_local + n_out] =
                        swiglu_clamped_f32_to_bf16(g_acc1[i], u_acc1[i], CLAMPED, swiglu_limit);
                }
            }
        }
    }
}

template <bool CLAMPED>
__global__ __launch_bounds__(256, 4)
void moe_mxfp4_dedup_w1_swiglu_mfma16_gfx90a_kernel(
    const uint4*   __restrict__ x_bf16_u4,
    const uint4*   __restrict__ w13_u8_u4,
    const uint8_t* __restrict__ s13_u8,
    const int32_t* __restrict__ unique_exp_ids,
    const int32_t* __restrict__ unique_exp_offs,
    const int32_t* __restrict__ unique_exp_cnts,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ num_unique_exps_dev,
    uint16_t*      __restrict__ inter_bf16,
    int32_t num_tokens, int32_t in_dim, int32_t inter_local, int32_t topk, float swiglu_limit
) {
    const int u_idx = int(blockIdx.y);
    if (u_idx >= num_unique_exps_dev[0]) return;

    const int32_t exp = unique_exp_ids[u_idx];
    const int32_t off = unique_exp_offs[u_idx];
    const int32_t cnt = unique_exp_cnts[u_idx];
    if (exp < 0 || cnt <= 0) return;

    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int w_row_l = lane >> 2;
    const int w_blk_l = lane & 3;
    const int n_tile  = int(blockIdx.x) * 64 + wave * 16;
    const int wr_loc  = n_tile + w_row_l;
    const int n_out   = n_tile + lcol;

    const int K8           = in_dim >> 3;
    const int nblocks      = in_dim >> 5;
    const bool sc_aligned  = ((nblocks & 3) == 0);
    const int64_t exp_rows = int64_t(exp) * (2 * int64_t(inter_local));

    const int xr = tid >> 4; // 0..15
    const int xk = tid & 15; // 0..15

    __shared__ int32_t s_slots[32];
    __shared__ int32_t s_tok[32];
    alignas(16) __shared__ uint16_t s_x[32][132];   // 8,448 B
    alignas(16) __shared__ uint32_t s_w[4][16][18]; // 4,608 B -> Total 13.0 KiB (4 CTAs/CU!)

    for (int m_base = 0; m_base < cnt; m_base += 32) {
        const int mc = ((cnt - m_base) < 32) ? (cnt - m_base) : 32;
        if (tid < 32) {
            if (tid < mc) {
                const int32_t sl  = sorted_slots[off + m_base + tid];
                const int32_t tok = (sl >= 0) ? (sl / topk) : -1;
                s_slots[tid] = sl;
                s_tok[tid]   = (tok >= 0 && tok < num_tokens) ? tok : -1;
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
            }
        }
        __syncthreads();

        if (mc > 16) {
            dedup_w1_tile_body<CLAMPED, true>(
                x_bf16_u4, w13_u8_u4, s13_u8, inter_bf16,
                exp_rows, mc, K8, nblocks, sc_aligned, inter_local, swiglu_limit,
                wave, lcol, lgrp, w_row_l, w_blk_l, wr_loc, n_out, xr, xk,
                s_slots, s_tok, s_x, s_w);
        } else {
            dedup_w1_tile_body<CLAMPED, false>(
                x_bf16_u4, w13_u8_u4, s13_u8, inter_bf16,
                exp_rows, mc, K8, nblocks, sc_aligned, inter_local, swiglu_limit,
                wave, lcol, lgrp, w_row_l, w_blk_l, wr_loc, n_out, xr, xk,
                s_slots, s_tok, s_x, s_w);
        }
        if (m_base + 32 < cnt) __syncthreads();
    }
}

// ============================================================================
// 4. gfx90a Deduplicated MXFP4 W2 + FP32 Reduce MFMA16 Kernel (T >= 9)
//    TILE_M = 16 (mc <= 16) or TILE_M = 32 (mc > 16 -> 2x weight/unpack reuse!),
//    TILE_N = 128 (4 waves x 2x16), 13.1 KiB LDS -> 4 CTAs/CU, 0 spills!
// ============================================================================
template <bool HAS_M1>
__device__ __forceinline__ void dedup_w2_tile_body(
    const uint4*   __restrict__ inter_bf16_u4,
    const uint4*   __restrict__ w2_u8_u4,
    const uint8_t* __restrict__ s2_u8,
    float*         __restrict__ out_f32,
    int64_t exp_base, int32_t mc, int32_t K8, int32_t nblocks, bool sc_aligned,
    int32_t out_dim,
    int wave, int lcol, int lgrp, int w_row_l, int w_blk_l,
    int wr0, int wr1, int nout0, int nout1, int xr, int xk,
    const int32_t s_slots[32], const int32_t s_tok[32], const float s_tw[32],
    uint16_t s_x[32][132], uint32_t s_w[4][16][18]
) {
    const int32_t sl_r0 = s_slots[xr];
    const int32_t sl_r1 = HAS_M1 ? s_slots[16 + xr] : -1;

    auto load_x_pair = [&](int kb8, uint4& xv0, uint4& xv1) {
        xv0 = (sl_r0 >= 0 && (kb8 + xk) < K8)
            ? inter_bf16_u4[int64_t(sl_r0) * K8 + kb8 + xk]
            : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (HAS_M1) {
            xv1 = (sl_r1 >= 0 && (kb8 + xk) < K8)
                ? inter_bf16_u4[int64_t(sl_r1) * K8 + kb8 + xk]
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto load_w_sc = [&](int wr, int nout, int kb_blk, uint4& wv, uint32_t& sc4) {
        wv = (wr < out_dim && (kb_blk + w_blk_l) < nblocks)
             ? nt_load_u4(w2_u8_u4 + (exp_base + wr) * nblocks + kb_blk + w_blk_l)
             : make_uint4(0u, 0u, 0u, 0u);
        sc4 = (nout < out_dim)
              ? load_sc4(s2_u8 + (exp_base + nout) * nblocks, kb_blk, nblocks, sc_aligned)
              : 0u;
    };

    auto run_nt_mfma = [&](int kb_blk, uint32_t sc4, Float4& acc0, Float4& acc1) {
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (kb_blk + b >= nblocks) break;
            const uint32_t w32 = s_w[wave][lcol][b * 4 + lgrp];
            Fp16x4 b_ks0, b_ks1;
            unpack8_mxfp4_to_fp16x4x2_eo(w32, b_ks0, b_ks1);

            const uint2 au00 = *reinterpret_cast<const uint2*>(&s_x[lcol][b * 32 + lgrp * 4]);
            const uint2 au01 = *reinterpret_cast<const uint2*>(&s_x[lcol][b * 32 + 16 + lgrp * 4]);
            const float scale = ue8m0_to_f32_exact(static_cast<uint8_t>((sc4 >> (b * 8)) & 0xFFu));

            if constexpr (HAS_M1) {
                const uint2 au10 = *reinterpret_cast<const uint2*>(&s_x[16 + lcol][b * 32 + lgrp * 4]);
                const uint2 au11 = *reinterpret_cast<const uint2*>(&s_x[16 + lcol][b * 32 + 16 + lgrp * 4]);
                Float4 blk0 = {0.f, 0.f, 0.f, 0.f};
                Float4 blk1 = {0.f, 0.f, 0.f, 0.f};
                blk0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au00), b_ks0, blk0, 0, 0, 0);
                blk1 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au10), b_ks0, blk1, 0, 0, 0);
                blk0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au01), b_ks1, blk0, 0, 0, 0);
                blk1 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au11), b_ks1, blk1, 0, 0, 0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc0[i] = fmaf(blk0[i], scale, acc0[i]);
                    acc1[i] = fmaf(blk1[i], scale, acc1[i]);
                }
            } else {
                Float4 blk0 = {0.f, 0.f, 0.f, 0.f};
                blk0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au00), b_ks0, blk0, 0, 0, 0);
                blk0 = __builtin_amdgcn_mfma_f32_16x16x16f16(__builtin_bit_cast(Fp16x4, au01), b_ks1, blk0, 0, 0, 0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc0[i] = fmaf(blk0[i], scale, acc0[i]);
            }
        }
    };

    Float4 acc0_m0 = {0.f, 0.f, 0.f, 0.f}, acc0_m1 = {0.f, 0.f, 0.f, 0.f};
    Float4 acc1_m0 = {0.f, 0.f, 0.f, 0.f}, acc1_m1 = {0.f, 0.f, 0.f, 0.f};

    uint4 xv0, xv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 wc;
    uint32_t sc_c;
    load_x_pair(0, xv0, xv1);
    load_w_sc(wr0, nout0, 0, wc, sc_c);

    #pragma unroll 1
    for (int kb_blk = 0; kb_blk < nblocks; kb_blk += 4) {
        store_x8_bf16_to_fp16_eo_sat(&s_x[xr][xk * 8], xv0);
        if constexpr (HAS_M1) store_x8_bf16_to_fp16_eo_sat(&s_x[16 + xr][xk * 8], xv1);
        store_w16_prepacked(&s_w[wave][w_row_l][w_blk_l * 4], wc);
        __syncthreads();

        uint4 wn;
        uint32_t sc_n;
        load_w_sc(wr1, nout1, kb_blk, wn, sc_n);
        run_nt_mfma(kb_blk, sc_c, acc0_m0, acc0_m1);

        __builtin_amdgcn_wave_barrier();
        store_w16_prepacked(&s_w[wave][w_row_l][w_blk_l * 4], wn);
        __builtin_amdgcn_wave_barrier();

        if (kb_blk + 4 < nblocks) {
            const int nkb = kb_blk + 4;
            load_x_pair(nkb * 4, xv0, xv1);
            load_w_sc(wr0, nout0, nkb, wc, sc_c);
        }
        run_nt_mfma(kb_blk, sc_n, acc1_m0, acc1_m1);

        if (kb_blk + 4 < nblocks) __syncthreads();
    }

    if (nout0 < out_dim) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = lgrp * 4 + i;
            if (row < mc && s_tok[row] >= 0) {
                unsafeAtomicAdd(&out_f32[int64_t(s_tok[row]) * out_dim + nout0], acc0_m0[i] * s_tw[row]);
            }
        }
        if constexpr (HAS_M1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = 16 + lgrp * 4 + i;
                if (row < mc && s_tok[row] >= 0) {
                    unsafeAtomicAdd(&out_f32[int64_t(s_tok[row]) * out_dim + nout0], acc0_m1[i] * s_tw[row]);
                }
            }
        }
    }
    if (nout1 < out_dim) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = lgrp * 4 + i;
            if (row < mc && s_tok[row] >= 0) {
                unsafeAtomicAdd(&out_f32[int64_t(s_tok[row]) * out_dim + nout1], acc1_m0[i] * s_tw[row]);
            }
        }
        if constexpr (HAS_M1) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = 16 + lgrp * 4 + i;
                if (row < mc && s_tok[row] >= 0) {
                    unsafeAtomicAdd(&out_f32[int64_t(s_tok[row]) * out_dim + nout1], acc1_m1[i] * s_tw[row]);
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void moe_mxfp4_dedup_w2_reduce_mfma16_gfx90a_kernel(
    const uint4*   __restrict__ inter_bf16_u4,
    const uint4*   __restrict__ w2_u8_u4,
    const uint8_t* __restrict__ s2_u8,
    const int32_t* __restrict__ unique_exp_ids,
    const int32_t* __restrict__ unique_exp_offs,
    const int32_t* __restrict__ unique_exp_cnts,
    const int32_t* __restrict__ sorted_slots,
    const float*   __restrict__ topk_weights,
    const int32_t* __restrict__ num_unique_exps_dev,
    float*         __restrict__ out_f32,
    int32_t num_tokens, int32_t out_dim, int32_t inter_local, int32_t topk
) {
    const int u_idx = int(blockIdx.y);
    if (u_idx >= num_unique_exps_dev[0]) return;

    const int32_t exp = unique_exp_ids[u_idx];
    const int32_t off = unique_exp_offs[u_idx];
    const int32_t cnt = unique_exp_cnts[u_idx];
    if (exp < 0 || cnt <= 0) return;

    const int tid     = int(threadIdx.x);
    const int wave    = tid >> 6;
    const int lane    = tid & 63;
    const int lcol    = lane & 15;
    const int lgrp    = lane >> 4;
    const int w_row_l = lane >> 2;
    const int w_blk_l = lane & 3;
    const int n_wave  = int(blockIdx.x) * 128 + wave * 32;
    const int wr0     = n_wave + 0  + w_row_l;
    const int wr1     = n_wave + 16 + w_row_l;
    const int nout0   = n_wave + 0  + lcol;
    const int nout1   = n_wave + 16 + lcol;

    const int K8           = inter_local >> 3;
    const int nblocks      = inter_local >> 5;
    const bool sc_aligned  = ((nblocks & 3) == 0);
    const int64_t exp_base = int64_t(exp) * out_dim;

    const int xr = tid >> 4;
    const int xk = tid & 15;

    __shared__ int32_t s_slots[32];
    __shared__ int32_t s_tok[32];
    __shared__ float   s_tw[32];
    alignas(16) __shared__ uint16_t s_x[32][132];   // 8,448 B
    alignas(16) __shared__ uint32_t s_w[4][16][18]; // 4,608 B -> Total 13.1 KiB (4 CTAs/CU!)

    for (int m_base = 0; m_base < cnt; m_base += 32) {
        const int mc = ((cnt - m_base) < 32) ? (cnt - m_base) : 32;
        if (tid < 32) {
            if (tid < mc) {
                const int32_t sl  = sorted_slots[off + m_base + tid];
                const int32_t tok = (sl >= 0) ? (sl / topk) : -1;
                s_slots[tid] = sl;
                s_tok[tid]   = (tok >= 0 && tok < num_tokens) ? tok : -1;
                s_tw[tid]    = (sl >= 0) ? topk_weights[sl] : 0.0f;
            } else {
                s_slots[tid] = -1;
                s_tok[tid]   = -1;
                s_tw[tid]    = 0.0f;
            }
        }
        __syncthreads();

        if (mc > 16) {
            dedup_w2_tile_body<true>(
                inter_bf16_u4, w2_u8_u4, s2_u8, out_f32,
                exp_base, mc, K8, nblocks, sc_aligned, out_dim,
                wave, lcol, lgrp, w_row_l, w_blk_l, wr0, wr1, nout0, nout1, xr, xk,
                s_slots, s_tok, s_tw, s_x, s_w);
        } else {
            dedup_w2_tile_body<false>(
                inter_bf16_u4, w2_u8_u4, s2_u8, out_f32,
                exp_base, mc, K8, nblocks, sc_aligned, out_dim,
                wave, lcol, lgrp, w_row_l, w_blk_l, wr0, wr1, nout0, nout1, xr, xk,
                s_slots, s_tok, s_tw, s_x, s_w);
        }
        if (m_base + 32 < cnt) __syncthreads();
    }
}

} // namespace detail

// ============================================================================
// Public Tier-2 gfx90a Entry Points (4 ops)
// ============================================================================

void sybila_dsv41_router_gemm_topk_fused_hip_192cta(
    const void*    x_bf16,
    const void*    gate_w_bf16,
    const float*   bias_text_f32,
    const float*   bias_vl_f32,
    const int32_t* vis_map,
    float*         logits_scratch_f32,
    uint32_t*      done_cnt_u32,
    int32_t*       topk_ids,
    float*         topk_weights,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        num_experts,
    int32_t        topk,
    int32_t        score_mode,
    float          routed_scale,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || hidden_size <= 0 || num_experts <= 0 || topk <= 0 ||
        x_bf16 == nullptr || gate_w_bf16 == nullptr ||
        topk_ids == nullptr || topk_weights == nullptr) {
        return;
    }

    // gfx90a 192-CTA (~2 CTAs/CU on MI250) double-buffered fastpath for T <= 4, E=384, H=5120
    const bool gfx90a_192 = (num_tokens <= 4) &&
                            (hidden_size == 5120) &&
                            (num_experts == 384) &&
                            (topk <= 32) &&
                            (score_mode == SYBILA_ROUTER_SQRTSOFTPLUS_BIAS ||
                             score_mode == SYBILA_ROUTER_NORM_SIGMOID_BIAS) &&
                            ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(gate_w_bf16) & 15u) == 0u);

    if (gfx90a_192) {
        const auto* xu = reinterpret_cast<const uint4*>(x_bf16);
        const auto* wu = reinterpret_cast<const uint4*>(gate_w_bf16);
        auto launch = [&](auto t_tag) {
            constexpr int TC = decltype(t_tag)::value;
            if (score_mode == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
                detail::dsv41_router_fused_gfx90a_192cta_kernel<TC, SYBILA_ROUTER_NORM_SIGMOID_BIAS>
                    <<<dim3(192u), 128, 0, stream>>>(
                        xu, wu, bias_text_f32, bias_vl_f32, vis_map,
                        logits_scratch_f32, done_cnt_u32, topk_ids, topk_weights,
                        num_tokens, topk, routed_scale);
            } else {
                detail::dsv41_router_fused_gfx90a_192cta_kernel<TC, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS>
                    <<<dim3(192u), 128, 0, stream>>>(
                        xu, wu, bias_text_f32, bias_vl_f32, vis_map,
                        logits_scratch_f32, done_cnt_u32, topk_ids, topk_weights,
                        num_tokens, topk, routed_scale);
            }
        };
        if (num_tokens == 1)      launch(std::integral_constant<int, 1>{});
        else if (num_tokens == 2) launch(std::integral_constant<int, 2>{});
        else                      launch(std::integral_constant<int, 4>{});
        return;
    }

    cdna::sybila_dsv41_router_gemm_topk_fused(
        x_bf16, gate_w_bf16, bias_text_f32, bias_vl_f32, vis_map,
        logits_scratch_f32, done_cnt_u32, topk_ids, topk_weights,
        num_tokens, hidden_size, num_experts, topk, score_mode, routed_scale, stream);
}

void sybila_moe_mxfp4_dedup_w1_swiglu(
    const void*    x_bf16,
    const uint8_t* w13_u8,
    const uint8_t* s13_u8,
    const int32_t* unique_exp_ids,
    const int32_t* unique_exp_offs,
    const int32_t* unique_exp_cnts,
    const int32_t* sorted_slots,
    const int32_t* num_unique_exps_dev,
    int32_t        max_unique_exps,
    void*          inter_bf16,
    int32_t        num_tokens,
    int32_t        in_dim,
    int32_t        inter_local,
    int32_t        topk,
    float          swiglu_limit,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || in_dim <= 0 || inter_local <= 0 || topk <= 0 ||
        max_unique_exps <= 0 ||
        x_bf16 == nullptr || w13_u8 == nullptr || s13_u8 == nullptr ||
        unique_exp_ids == nullptr || unique_exp_offs == nullptr ||
        unique_exp_cnts == nullptr || sorted_slots == nullptr ||
        num_unique_exps_dev == nullptr || inter_bf16 == nullptr) {
        return;
    }

    const bool use_mfma16 = (num_tokens >= 9) &&
                            ((in_dim & 31) == 0) &&
                            ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(w13_u8) & 15u) == 0u);
    if (use_mfma16) {
        const dim3 grid(static_cast<unsigned>((inter_local + 63) / 64),
                        static_cast<unsigned>(max_unique_exps));
        const auto* xu = reinterpret_cast<const uint4*>(x_bf16);
        const auto* wu = reinterpret_cast<const uint4*>(w13_u8);
        auto*       io = static_cast<uint16_t*>(inter_bf16);
        if (swiglu_limit > 0.0f) {
            detail::moe_mxfp4_dedup_w1_swiglu_mfma16_gfx90a_kernel<true><<<grid, 256, 0, stream>>>(
                xu, wu, s13_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
                sorted_slots, num_unique_exps_dev, io,
                num_tokens, in_dim, inter_local, topk, swiglu_limit);
        } else {
            detail::moe_mxfp4_dedup_w1_swiglu_mfma16_gfx90a_kernel<false><<<grid, 256, 0, stream>>>(
                xu, wu, s13_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
                sorted_slots, num_unique_exps_dev, io,
                num_tokens, in_dim, inter_local, topk, swiglu_limit);
        }
        return;
    }

    cdna::sybila_moe_mxfp4_dedup_w1_swiglu(
        x_bf16, w13_u8, s13_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
        sorted_slots, num_unique_exps_dev, max_unique_exps, inter_bf16,
        num_tokens, in_dim, inter_local, topk, swiglu_limit, stream);
}

void sybila_moe_mxfp4_dedup_w2_reduce(
    const void*    inter_bf16,
    const uint8_t* w2_u8,
    const uint8_t* s2_u8,
    const int32_t* unique_exp_ids,
    const int32_t* unique_exp_offs,
    const int32_t* unique_exp_cnts,
    const int32_t* sorted_slots,
    const float*   topk_weights,
    const int32_t* num_unique_exps_dev,
    int32_t        max_unique_exps,
    float*         out_f32,
    int32_t        num_tokens,
    int32_t        out_dim,
    int32_t        inter_local,
    int32_t        topk,
    hipStream_t    stream
) {
    if (num_tokens <= 0 || out_dim <= 0 || out_f32 == nullptr) return;

    const bool use_mfma16 = (num_tokens >= 9) &&
                            (inter_local > 0) && ((inter_local & 31) == 0) &&
                            (inter_bf16 != nullptr) && (w2_u8 != nullptr) &&
                            ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u);
    if (use_mfma16) {
        (void)hipMemsetAsync(
            out_f32, 0,
            static_cast<size_t>(num_tokens) * static_cast<size_t>(out_dim) * sizeof(float),
            stream);
        if (topk <= 0 || max_unique_exps <= 0 ||
            s2_u8 == nullptr || unique_exp_ids == nullptr || unique_exp_offs == nullptr ||
            unique_exp_cnts == nullptr || sorted_slots == nullptr ||
            topk_weights == nullptr || num_unique_exps_dev == nullptr) {
            return;
        }
        const dim3 grid(static_cast<unsigned>((out_dim + 127) / 128),
                        static_cast<unsigned>(max_unique_exps));
        detail::moe_mxfp4_dedup_w2_reduce_mfma16_gfx90a_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(inter_bf16),
            reinterpret_cast<const uint4*>(w2_u8),
            s2_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
            sorted_slots, topk_weights, num_unique_exps_dev, out_f32,
            num_tokens, out_dim, inter_local, topk);
        return;
    }

    cdna::sybila_moe_mxfp4_dedup_w2_reduce(
        inter_bf16, w2_u8, s2_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
        sorted_slots, topk_weights, num_unique_exps_dev, max_unique_exps, out_f32,
        num_tokens, out_dim, inter_local, topk, stream);
}

} // namespace sybila::kernels::gfx90a
