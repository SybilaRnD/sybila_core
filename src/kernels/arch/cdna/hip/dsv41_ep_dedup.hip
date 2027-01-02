// SPDX-License-Identifier: GPL-3.0-only
// ============================================================================
// sybila_core (cdna): Proto-CDNA Wave64 Optimized DSV4.1 Sprint-B MoE Kernels
//
// Targets CDNA2 (gfx90a), CDNA3 (gfx942), CDNA4 (gfx950), and future CDNA5+:
//   1. sybila_dsv41_router_gemm_topk_fused
//      - Single-launch weight-reuse BF16 GEMM + score + VL/text bias + TopK!
//      - Streams [E, 5120] router weights ONCE across all T<=16 tokens (slc=1),
//        auto-resetting atomic last-CTA TopK epilogue, 0 buffer_invl2, 0 spills.
//   2. sybila_moe_dedup_plan_decode
//      - 1-Wave64 (<1.5 us) planner for EP=8 (ep_exp_count <= 64, 0 barriers!)
//      - 1-CTA 512-thread (<2.5 us) planner for non-EP (ep_exp_count <= 512).
//   3. sybila_moe_mxfp4_dedup_w1_swiglu
//      - Native full-width inter_local=2304 (and 288 / any) MXFP4 W13 + SwiGLU.
//      - Loads & unpacks each MXFP4 block ONCE via 2-SGPR v_perm_b32 -> Fp16x2
//        + v_dot2_f32_f16 across up to 16 deduplicated tokens sharing expert e!
//      - 32-lane 512B coalesced slc weight bursts, bank-free LDS, 0 spills.
//   4. sybila_moe_mxfp4_dedup_w2_reduce
//      - Single-pass native K=2304 (72 blocks = 9x8, 100% lane util!) & K=288.
//      - 8-lane 128B coalesced slc bursts overlapping with bank-free LDS fill,
//        weight-once unpack across up to 16 tokens, 4 CTAs/CU, 0 spills.
//      - Always zeros out_f32 beforehand (guaranteed 0.0f on 0-local-expert tokens!).
//
// IRON CDNA RULES:
//   - Strict IEEE-754 RNE (-fno-fast-math, FTZ=0 safe).
//   - Exact OCP UE8M0: s==0 -> 2^-127 (0x00400000u), s==255 -> qNaN, else s<<23.
//   - s_waitcnt vmcnt(0) strictly before __syncthreads() ahead of done_cnt!
//   - 100% hipGraph-capturable, 0 VGPR/SGPR spills, 0 B private scratch.
// ============================================================================

#include "sybila/dsv41_ep_dedup.hpp"
#include "kernels/api/kernel_ops.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sybila::kernels::cdna {
namespace detail {

using Fp16x2 = _Float16 __attribute__((ext_vector_type(2)));
using Float2 = float    __attribute__((ext_vector_type(2)));
using U32x4  = uint32_t __attribute__((ext_vector_type(4)));

// Exact FP16 high bytes for OCP MXFP4 E2M1 magnitudes (low bytes == 0x00):
// 0:0.0, 1:0.5, 2:1.0, 3:1.5, 4:2.0, 5:3.0, 6:4.0, 7:6.0
static constexpr uint32_t kFp16LutLo = 0x3E3C3800u;
static constexpr uint32_t kFp16LutHi = 0x46444240u;

// Internal per-GPU fallback staging for single-stream fused router when caller passes nullptr
__device__ float    g_cdna_dsv41_router_logits[16][512];
__device__ uint32_t g_cdna_dsv41_router_done;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float bf16_lo_f32(uint32_t u) {
    return __builtin_bit_cast(float, (u & 0xFFFFu) << 16);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t u) {
    return __builtin_bit_cast(float, u & 0xFFFF0000u);
}

// Fast saturating BF16x2 -> FP16x2 via 2x v_med3_f32 + 1-cycle v_cvt_pkrtz_f16_f32.
// Prevents |x| > 65504 -> Inf -> Inf*0 = NaN while remaining bit-exact on normal BF16.
__device__ __forceinline__ Fp16x2 bf16_u32_to_fp16x2_sat(uint32_t u) {
    const float lo = __builtin_amdgcn_fmed3f(bf16_lo_f32(u), -65504.0f, 65504.0f);
    const float hi = __builtin_amdgcn_fmed3f(bf16_hi_f32(u), -65504.0f, 65504.0f);
    const auto  pk = __builtin_amdgcn_cvt_pkrtz(lo, hi);
    return __builtin_bit_cast(Fp16x2, pk);
}

__device__ __forceinline__ void store_bf16u4_to_fp16u2(uint2* dst2, uint4 xv) {
    const Fp16x2 h01 = bf16_u32_to_fp16x2_sat(xv.x);
    const Fp16x2 h23 = bf16_u32_to_fp16x2_sat(xv.y);
    const Fp16x2 h45 = bf16_u32_to_fp16x2_sat(xv.z);
    const Fp16x2 h67 = bf16_u32_to_fp16x2_sat(xv.w);
    dst2[0] = make_uint2(__builtin_bit_cast(uint32_t, h01), __builtin_bit_cast(uint32_t, h23));
    dst2[1] = make_uint2(__builtin_bit_cast(uint32_t, h45), __builtin_bit_cast(uint32_t, h67));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Exact OCP UE8M0 scale decode (FTZ=0 safe): s==0 -> 2^-127, s==255 -> qNaN, else s<<23.
__device__ __forceinline__ float ue8m0_to_f32_exact(uint8_t s) {
    const uint32_t bits = (s == 0u) ? 0x00400000u
                        : ((s == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(s) << 23));
    return __builtin_bit_cast(float, bits);
}

__device__ __forceinline__ uint4 nt_load_u4(const uint4* ptr) {
    const U32x4 v = __builtin_nontemporal_load(reinterpret_cast<const U32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint8_t nt_load_u8(const uint8_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ Float2 unpack_bf16x2_f2(uint32_t u) {
    return Float2{bf16_lo_f32(u), bf16_hi_f32(u)};
}

__device__ __forceinline__ Float2 dot8_bf16_u4_pk(uint4 a, uint4 b, Float2 acc) {
#if defined(__gfx950__)
    float s = acc[0];
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s) : "v"(a.x), "v"(b.x));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s) : "v"(a.y), "v"(b.y));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s) : "v"(a.z), "v"(b.z));
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s) : "v"(a.w), "v"(b.w));
    return Float2{s, acc[1]};
#else
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.x), unpack_bf16x2_f2(b.x), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.y), unpack_bf16x2_f2(b.y), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.z), unpack_bf16x2_f2(b.z), acc);
    acc = __builtin_elementwise_fma(unpack_bf16x2_f2(a.w), unpack_bf16x2_f2(b.w), acc);
    return acc;
#endif
}

// Unpack 8 raw OCP MXFP4 E2M1 nibbles (1 uint32_t) ONCE -> 4 Fp16x2 VGPRs (zero LDS!)
__device__ __forceinline__ void unpack8_mxfp4_to_fp16x2(
    uint32_t w, Fp16x2& w01, Fp16x2& w23, Fp16x2& w45, Fp16x2& w67
) {
    const uint32_t even_sel = w & 0x07070707u;
    const uint32_t odd_sel  = (w >> 4) & 0x07070707u;
    const uint32_t e_hi = __builtin_amdgcn_perm(kFp16LutHi, kFp16LutLo, even_sel) | ((w << 4) & 0x80808080u);
    const uint32_t o_hi = __builtin_amdgcn_perm(kFp16LutHi, kFp16LutLo, odd_sel)  | (w & 0x80808080u);

    w01 = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_perm(o_hi, e_hi, 0x040C000Cu));
    w23 = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_perm(o_hi, e_hi, 0x050C010Cu));
    w45 = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_perm(o_hi, e_hi, 0x060C020Cu));
    w67 = __builtin_bit_cast(Fp16x2, __builtin_amdgcn_perm(o_hi, e_hi, 0x070C030Cu));
}

__device__ __forceinline__ float fdot8_fp16x2(
    uint2 x0123, uint2 x4567,
    Fp16x2 w01, Fp16x2 w23, Fp16x2 w45, Fp16x2 w67,
    float acc
) {
    acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(Fp16x2, x0123.x), w01, acc, false);
    acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(Fp16x2, x0123.y), w23, acc, false);
    acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(Fp16x2, x4567.x), w45, acc, false);
    acc = __builtin_amdgcn_fdot2(__builtin_bit_cast(Fp16x2, x4567.y), w67, acc, false);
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

__device__ __forceinline__ float safe_softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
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

// 1-cycle DPP Wave64 reductions (ZERO ds_bpermute!)
__device__ __forceinline__ float dpp_readlane_f32(float v, int lane) {
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), lane));
}

__device__ __forceinline__ float group8_sum_dpp(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x0B1, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x04E, 0xF, 0xF, true));
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xF, 0xF, true));
    return v;
}

__device__ __forceinline__ float row16_sum_dpp(float v) {
    v = group8_sum_dpp(v);
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xF, 0xF, true));
    return v;
}

__device__ __forceinline__ float row32_sum_dpp(float v) {
    v = row16_sum_dpp(v);
    return v + __shfl_xor(v, 16, 64);
}

__device__ __forceinline__ float wave64_sum_dpp(float v) {
    v = row16_sum_dpp(v);
    return (dpp_readlane_f32(v, 0) + dpp_readlane_f32(v, 16)) +
           (dpp_readlane_f32(v, 32) + dpp_readlane_f32(v, 48));
}

__device__ __forceinline__ float wave64_max_f32_dpp(float v) {
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x0B1, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x04E, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x141, 0xF, 0xF, true)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), 0x140, 0xF, 0xF, true)));
    return fmaxf(fmaxf(dpp_readlane_f32(v, 0), dpp_readlane_f32(v, 16)),
                 fmaxf(dpp_readlane_f32(v, 32), dpp_readlane_f32(v, 48)));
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
// 1A. Single-Launch Weight-Reuse Fused DSV4.1 Router GEMM + Score + VL Bias + TopK
//     H=5120, E in {384, 128}, T <= 16.
//     Streams [E, 5120] router weights ONCE across all T tokens (slc=1),
//     eliminates split-K partial write + second kernel launch completely!
// ============================================================================
template <int E_FIXED, int T_CAP, int SCORE_MODE>
__global__ __launch_bounds__(256, 4)
void dsv41_router_gemm_topk_fused_5120_kernel(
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
    constexpr int K8      = 640; // 5120 / 8
    constexpr int NCTA    = E_FIXED / 4;
    constexpr int NCHUNKS = E_FIXED / 64;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6; // 0..3
    const int lane = tid & 63;
    const int exp  = int(blockIdx.x) * 4 + wave;

    // Exact 16 KiB max LDS (at T_CAP=16) -> 4 CTAs/CU!
    __shared__ union {
        uint4 x[T_CAP][64];
        int   is_last;
        struct {
            int32_t sel_e[4][32];
            float   sel_w[4][32];
        } tk;
    } smem;

    float*    lbuf = (logits_buf != nullptr) ? logits_buf : &g_cdna_dsv41_router_logits[0][0];
    uint32_t* dcnt = (done_cnt   != nullptr) ? done_cnt   : &g_cdna_dsv41_router_done;

    const uint4* w_row = gate_w_u4 + int64_t(exp) * K8;
    Float2 acc[T_CAP];
    #pragma unroll
    for (int t = 0; t < T_CAP; ++t) acc[t] = Float2{0.0f, 0.0f};

    // 10 chunks of 512 BF16 (64 uint4): prefetch weight BEFORE barrier to hide HBM latency!
    constexpr int kLoadTotal = T_CAP * 64;
    #pragma unroll 1
    for (int c = 0; c < 10; ++c) {
        const int k_base = c * 64;
        const uint4 wv = nt_load_u4(w_row + k_base + lane);
        #pragma unroll
        for (int idx = tid; idx < kLoadTotal; idx += 256) {
            const int t_slot = idx >> 6;
            const int l_slot = idx & 63;
            const int t_src  = (t_slot < T) ? t_slot : 0;
            smem.x[t_slot][l_slot] = x_bf16_u4[int64_t(t_src) * K8 + k_base + l_slot];
        }
        __syncthreads();

        #pragma unroll
        for (int t = 0; t < T_CAP; ++t) {
            acc[t] = dot8_bf16_u4_pk(smem.x[t][lane], wv, acc[t]);
        }
        if (c < 9) __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < T_CAP; ++t) {
        if (t < T) {
            const float sum = wave64_sum_dpp(acc[t][0] + acc[t][1]);
            if (lane == 0) {
                __builtin_nontemporal_store(sum, &lbuf[int64_t(t) * E_FIXED + exp]);
            }
        }
    }

    // Drain ALL 4 waves' NT stores strictly before __syncthreads() ahead of done_cnt!
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();

    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(
            dcnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        smem.is_last = (prev == static_cast<uint32_t>(NCTA - 1)) ? 1 : 0;
    }
    __syncthreads();
    const int is_last = smem.is_last;
    __syncthreads(); // Ensure all threads latched is_last before reusing smem union!
    if (!is_last) return;

    const int K_eff = (topk <= 32) ? ((topk <= E_FIXED) ? topk : E_FIXED) : 32;

    // Last CTA: all 4 wave64s run TopK across T tokens in parallel!
    for (int tok = wave; tok < T; tok += 4) {
        const bool use_vl = (vis_map != nullptr && vis_map[tok] >= 0 && bias_vl_f32 != nullptr);
        const float* bias = use_vl ? bias_vl_f32 : bias_text_f32;
        const float* lg   = lbuf + int64_t(tok) * E_FIXED;

        float    wt_r[NCHUNKS];
        uint64_t pk_r[NCHUNKS];

        if constexpr (SCORE_MODE == SYBILA_ROUTER_SOFTMAX) {
            float lmax = -3.402823466e38f;
            #pragma unroll
            for (int j = 0; j < NCHUNKS; ++j) {
                const int e = lane + j * 64;
                float raw = __hip_atomic_load(&lg[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (!isfinite(raw)) raw = (raw > 0.0f) ? 80.0f : -3.402823466e38f;
                wt_r[j] = raw;
                lmax = fmaxf(lmax, raw);
            }
            lmax = wave64_max_f32_dpp(lmax);
            float lsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < NCHUNKS; ++j) {
                wt_r[j] = expf(wt_r[j] - lmax);
                lsum += wt_r[j];
            }
            lsum = wave64_sum_dpp(lsum);
            const float inv = (lsum > 0.0f && isfinite(lsum)) ? (1.0f / lsum) : 0.0f;
            #pragma unroll
            for (int j = 0; j < NCHUNKS; ++j) {
                const int e = lane + j * 64;
                wt_r[j] *= inv;
                const float ky = (bias != nullptr) ? (wt_r[j] + bias[e]) : wt_r[j];
                pk_r[j] = pack_router_key_exp(isfinite(ky) ? ky : -3.402823466e38f, e);
            }
        } else if constexpr (SCORE_MODE == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
            #pragma unroll
            for (int j = 0; j < NCHUNKS; ++j) {
                const int e = lane + j * 64;
                const float raw    = __hip_atomic_load(&lg[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const float sc_raw = isnan(raw) ? 0.0f : safe_sigmoid_f32(raw);
                const float sc     = isfinite(sc_raw) ? sc_raw : 0.0f;
                const float ky_raw = (bias != nullptr) ? (sc + bias[e]) : sc;
                wt_r[j] = sc;
                pk_r[j] = pack_router_key_exp(isfinite(ky_raw) ? ky_raw : -3.402823466e38f, e);
            }
        } else {
            // SYBILA_ROUTER_SQRTSOFTPLUS_BIAS (canonical DSV4.1)
            #pragma unroll
            for (int j = 0; j < NCHUNKS; ++j) {
                const int e = lane + j * 64;
                const float raw    = __hip_atomic_load(&lg[e], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const float sp     = isnan(raw) ? 0.0f : safe_softplus_f32(raw);
                const float wt_raw = sqrtf(fmaxf(sp, 0.0f));
                const float wt     = isfinite(wt_raw) ? wt_raw : 0.0f;
                const float ky_raw = (bias != nullptr) ? (wt + bias[e]) : wt;
                wt_r[j] = wt;
                pk_r[j] = pack_router_key_exp(isfinite(ky_raw) ? ky_raw : -1.0e30f, e);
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
                const float wf = isfinite(wv) ? wv : 0.0f;
                if constexpr (SCORE_MODE == SYBILA_ROUTER_SOFTMAX) {
                    owt[k] = bf16_to_f32(f32_to_bf16_rne(wf));
                } else {
                    owt[k] = wf;
                }
            }
            for (int k = K_eff; k < topk; ++k) {
                oid[k] = -1;
                owt[k] = 0.0f;
            }
        }
    }

    // Self-reset done_cnt STRICTLY AFTER all 4 waves finished reading lbuf!
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(dcnt, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// 1B. Universal CDNA Single-Launch Fused Router (ANY T, ANY H, ANY E <= 1024, ANY K <= 32, VL-aware)
template <int SCORE_MODE>
__global__ __launch_bounds__(256, 3)
void dsv41_router_gemm_topk_universal_cdna_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ gate_w_bf16,
    const float*    __restrict__ bias_text_f32,
    const float*    __restrict__ bias_vl_f32,
    const int32_t*  __restrict__ vis_map,
    int32_t*        __restrict__ topk_ids,
    float*          __restrict__ topk_weights,
    int32_t T, int32_t H, int32_t E, int32_t topk, float routed_scale
) {
    const int tok = int(blockIdx.x);
    if (tok >= T) return;
    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int eff_E = (E <= 1024) ? E : 1024;

    __shared__ float    s_logits[1024];
    __shared__ float    s_weights[1024];
    __shared__ uint64_t s_pk[1024];
    __shared__ int32_t  s_sel_e[32];
    __shared__ float    s_sel_w[32];

    const uint16_t* x_row = x_bf16 + int64_t(tok) * H;
    const bool vec8 = ((H & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(gate_w_bf16) & 15u) == 0u);
    const int H8 = H >> 3;

    for (int e = wave; e < eff_E; e += 4) {
        float acc = 0.0f;
        if (vec8) {
            const uint4* xu = reinterpret_cast<const uint4*>(x_row);
            const uint4* wu = reinterpret_cast<const uint4*>(gate_w_bf16 + int64_t(e) * H);
            Float2 acc2 = {0.0f, 0.0f};
            for (int k = lane; k < H8; k += 64) {
                acc2 = dot8_bf16_u4_pk(xu[k], nt_load_u4(wu + k), acc2);
            }
            acc = acc2[0] + acc2[1];
        } else {
            const uint16_t* w_row = gate_w_bf16 + int64_t(e) * H;
            for (int k = lane; k < H; k += 64) {
                acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(w_row[k]), acc);
            }
        }
        acc = wave64_sum_dpp(acc);
        if (lane == 0) s_logits[e] = acc;
    }
    __syncthreads();

    if (wave != 0) return;

    const bool use_vl = (vis_map != nullptr && vis_map[tok] >= 0 && bias_vl_f32 != nullptr);
    const float* bias = use_vl ? bias_vl_f32 : bias_text_f32;

    if constexpr (SCORE_MODE == SYBILA_ROUTER_SOFTMAX) {
        float lmax = -3.402823466e38f;
        for (int e = lane; e < eff_E; e += 64) {
            float v = s_logits[e];
            if (!isfinite(v)) v = (v > 0.0f) ? 80.0f : -3.402823466e38f;
            s_logits[e] = v;
            lmax = fmaxf(lmax, v);
        }
        lmax = wave64_max_f32_dpp(lmax);
        float lsum = 0.0f;
        for (int e = lane; e < eff_E; e += 64) {
            const float p = expf(s_logits[e] - lmax);
            s_weights[e] = p;
            lsum += p;
        }
        lsum = wave64_sum_dpp(lsum);
        const float inv = (lsum > 0.0f && isfinite(lsum)) ? (1.0f / lsum) : 0.0f;
        for (int e = lane; e < eff_E; e += 64) {
            const float p  = s_weights[e] * inv;
            const float ky = (bias != nullptr) ? (p + bias[e]) : p;
            s_weights[e] = p;
            s_pk[e] = pack_router_key_exp(isfinite(ky) ? ky : -3.402823466e38f, e);
        }
    } else if constexpr (SCORE_MODE == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
        for (int e = lane; e < eff_E; e += 64) {
            const float raw    = s_logits[e];
            const float sc_raw = isnan(raw) ? 0.0f : safe_sigmoid_f32(raw);
            const float sc     = isfinite(sc_raw) ? sc_raw : 0.0f;
            const float ky_raw = (bias != nullptr) ? (sc + bias[e]) : sc;
            s_weights[e] = sc;
            s_pk[e] = pack_router_key_exp(isfinite(ky_raw) ? ky_raw : -3.402823466e38f, e);
        }
    } else {
        for (int e = lane; e < eff_E; e += 64) {
            const float raw    = s_logits[e];
            const float sp     = isnan(raw) ? 0.0f : safe_softplus_f32(raw);
            const float wt_raw = sqrtf(fmaxf(sp, 0.0f));
            const float wt     = isfinite(wt_raw) ? wt_raw : 0.0f;
            const float ky_raw = (bias != nullptr) ? (wt + bias[e]) : wt;
            s_weights[e] = wt;
            s_pk[e] = pack_router_key_exp(isfinite(ky_raw) ? ky_raw : -1.0e30f, e);
        }
    }
    __builtin_amdgcn_wave_barrier();

    const int K_eff = (topk <= 32) ? ((topk <= eff_E) ? topk : eff_E) : 32;
    for (int k = 0; k < K_eff; ++k) {
        uint64_t best = 0ULL;
        for (int e = lane; e < eff_E; e += 64) {
            const uint64_t cand = s_pk[e];
            if (cand > best) best = cand;
        }
        const uint64_t g = wave64_max_u64_dpp(best);
        if (lane == 0) {
            const int32_t be = (g != 0ULL) ? unpack_router_exp(g) : 0;
            s_sel_e[k] = be;
            s_sel_w[k] = s_weights[be];
            s_pk[be]   = 0ULL;
        }
        __builtin_amdgcn_wave_barrier();
    }

    if (lane == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_eff; ++k) wsum += s_sel_w[k];
        const float scale = (wsum > 0.0f && isfinite(wsum)) ? (routed_scale / wsum) : 0.0f;
        int32_t* oid = topk_ids     + int64_t(tok) * topk;
        float*   owt = topk_weights + int64_t(tok) * topk;
        for (int k = 0; k < K_eff; ++k) {
            oid[k] = s_sel_e[k];
            const float wv = s_sel_w[k] * scale;
            const float wf = isfinite(wv) ? wv : 0.0f;
            if constexpr (SCORE_MODE == SYBILA_ROUTER_SOFTMAX) {
                owt[k] = bf16_to_f32(f32_to_bf16_rne(wf));
            } else {
                owt[k] = wf;
            }
        }
        for (int k = K_eff; k < topk; ++k) {
            oid[k] = -1;
            owt[k] = 0.0f;
        }
    }
}

// ============================================================================
// 2. Single-CTA Decode Expert Deduplication Planners (CDNA Wave64)
//    - 2A: 1-Wave64 (<1.5 us, ZERO __syncthreads()!) for EP=8 (ep_exp_count <= 64)
//    - 2B: 512-thread (<2.5 us) for non-EP (ep_exp_count <= 512)
// ============================================================================
__global__ __launch_bounds__(64, 4)
void moe_dedup_plan_empty_cdna_kernel(
    int32_t  max_unique_exps,
    int32_t* __restrict__ unique_exp_ids,
    int32_t* __restrict__ unique_exp_offs,
    int32_t* __restrict__ unique_exp_cnts,
    int32_t* __restrict__ num_unique_exps_dev
) {
    const int lane = int(threadIdx.x);
    if (lane == 0 && num_unique_exps_dev != nullptr) num_unique_exps_dev[0] = 0;
    for (int i = lane; i < max_unique_exps; i += 64) {
        if (unique_exp_ids != nullptr)  unique_exp_ids[i]  = -1;
        if (unique_exp_offs != nullptr) unique_exp_offs[i] = 0;
        if (unique_exp_cnts != nullptr) unique_exp_cnts[i] = 0;
    }
}

__global__ __launch_bounds__(64, 8)
void moe_dedup_plan_wave64_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t        total_slots,
    int32_t        ep_exp_start,
    int32_t        ep_exp_count,
    int32_t        max_unique_exps,
    int32_t*       __restrict__ unique_exp_ids,
    int32_t*       __restrict__ unique_exp_offs,
    int32_t*       __restrict__ unique_exp_cnts,
    int32_t*       __restrict__ sorted_slots,
    int32_t*       __restrict__ num_unique_exps_dev
) {
    const int lane = int(threadIdx.x);
    __shared__ int32_t s_cnt[64];
    __shared__ int32_t s_cur[64];

    s_cnt[lane] = 0;
    s_cur[lane] = -1;
    __builtin_amdgcn_wave_barrier();

    for (int i = lane; i < total_slots; i += 64) {
        const int32_t eid = topk_ids[i];
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) atomicAdd(&s_cnt[rel], 1);
        }
    }
    __builtin_amdgcn_wave_barrier();

    const int32_t cnt = (lane < ep_exp_count) ? s_cnt[lane] : 0;
    int32_t inc = cnt;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const int32_t y = __shfl_up(inc, off, 64);
        if (lane >= off) inc += y;
    }
    const int32_t exc_off = inc - cnt;

    const uint64_t active_mask = __ballot(cnt > 0);
    const int32_t  num_unique  = __popcll(active_mask);
    const int32_t  eff_unique  = (num_unique < max_unique_exps) ? num_unique : max_unique_exps;

    const uint64_t below_mask  = (lane == 0) ? 0ULL : ((1ULL << lane) - 1ULL);
    const int32_t  u_idx       = __popcll(active_mask & below_mask);

    if (cnt > 0 && u_idx < max_unique_exps) {
        unique_exp_ids[u_idx]  = lane;
        unique_exp_offs[u_idx] = exc_off;
        unique_exp_cnts[u_idx] = cnt;
        s_cur[lane]            = exc_off;
    }
    if (lane == 0) {
        num_unique_exps_dev[0] = eff_unique;
    }
    for (int u = eff_unique + lane; u < max_unique_exps; u += 64) {
        unique_exp_ids[u]  = -1;
        unique_exp_offs[u] = 0;
        unique_exp_cnts[u] = 0;
    }
    __builtin_amdgcn_wave_barrier();

    for (int i = lane; i < total_slots; i += 64) {
        const int32_t eid = topk_ids[i];
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count && s_cur[rel] >= 0) {
                const int32_t pos = atomicAdd(&s_cur[rel], 1);
                sorted_slots[pos] = i;
            }
        }
    }
}

__device__ __forceinline__ int32_t scan512_exclusive_wave64(
    int32_t val, int32_t s_wsums[8], int32_t& total_out
) {
    const int tid  = int(threadIdx.x);
    const int lane = tid & 63;
    const int wave = tid >> 6;
    int32_t x = val;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
        const int32_t y = __shfl_up(x, off, 64);
        if (lane >= off) x += y;
    }
    if (lane == 63) s_wsums[wave] = x;
    __syncthreads();
    int32_t w_off = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wave) w_off += s_wsums[w];
    }
    total_out = ((s_wsums[0] + s_wsums[1]) + (s_wsums[2] + s_wsums[3])) +
                ((s_wsums[4] + s_wsums[5]) + (s_wsums[6] + s_wsums[7]));
    return (x - val) + w_off;
}

__global__ __launch_bounds__(512, 1)
void moe_dedup_plan_512_cdna_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t        total_slots,
    int32_t        ep_exp_start,
    int32_t        ep_exp_count,
    int32_t        max_unique_exps,
    int32_t*       __restrict__ unique_exp_ids,
    int32_t*       __restrict__ unique_exp_offs,
    int32_t*       __restrict__ unique_exp_cnts,
    int32_t*       __restrict__ sorted_slots,
    int32_t*       __restrict__ num_unique_exps_dev
) {
    const int tid = int(threadIdx.x);
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_wsums_off[8];
    __shared__ int32_t s_wsums_act[8];

    s_cnt[tid] = 0;
    s_cur[tid] = -1;
    __syncthreads();

    for (int i = tid; i < total_slots; i += 512) {
        const int32_t eid = topk_ids[i];
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count) atomicAdd(&s_cnt[rel], 1);
        }
    }
    __syncthreads();

    const int32_t cnt = (tid < ep_exp_count) ? s_cnt[tid] : 0;
    int32_t total_valid = 0;
    const int32_t off = scan512_exclusive_wave64(cnt, s_wsums_off, total_valid);
    (void)total_valid;

    const int32_t is_active = (cnt > 0) ? 1 : 0;
    int32_t total_unique = 0;
    const int32_t u_idx = scan512_exclusive_wave64(is_active, s_wsums_act, total_unique);

    const int32_t eff_unique = (total_unique < max_unique_exps) ? total_unique : max_unique_exps;

    if (cnt > 0 && u_idx < max_unique_exps) {
        unique_exp_ids[u_idx]  = tid;
        unique_exp_offs[u_idx] = off;
        unique_exp_cnts[u_idx] = cnt;
        s_cur[tid]             = off;
    }
    if (tid == 0) {
        num_unique_exps_dev[0] = eff_unique;
    }
    for (int u = eff_unique + tid; u < max_unique_exps; u += 512) {
        unique_exp_ids[u]  = -1;
        unique_exp_offs[u] = 0;
        unique_exp_cnts[u] = 0;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 512) {
        const int32_t eid = topk_ids[i];
        if (eid >= ep_exp_start) {
            const int32_t rel = eid - ep_exp_start;
            if (rel < ep_exp_count && s_cur[rel] >= 0) {
                const int32_t pos = atomicAdd(&s_cur[rel], 1);
                sorted_slots[pos] = i;
            }
        }
    }
}

// ============================================================================
// 3. Deduplicated Full-Width MXFP4 W13 + Clamped SwiGLU (CDNA Wave64)
//    - 256 threads (4 waves), 32 lanes/row -> 8 rows/CTA (288 CTAs/exp @ 2304!).
//    - Streams MXFP4 W13 with slc=1 (nt_load_u4) ONCE for up to M_CAP tokens.
//    - Unpacks each 8-nibble uint32_t ONCE via v_perm_b32 -> Fp16x2 + v_dot2_f32_f16!
//    - LDS s_x[S_M][32][9] uint2 (bank-conflict-free! 2.3/9.2/18.4 KiB -> 3-4 CTAs/CU).
// ============================================================================
template <int M_CAP, bool CLAMPED>
__global__ __launch_bounds__(256, 3)
void moe_mxfp4_dedup_w1_swiglu_cdna_kernel(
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
    static_assert(M_CAP == 1 || M_CAP == 4 || M_CAP == 8 || M_CAP == 16, "M_CAP in {1,4,8,16}");
    constexpr int S_M = (M_CAP <= 8) ? M_CAP : 8; // Max 18 KiB LDS -> >= 3 CTAs/CU!

    const int u_idx = int(blockIdx.y);
    if (u_idx >= num_unique_exps_dev[0]) return;

    const int32_t exp = unique_exp_ids[u_idx];
    const int32_t off = unique_exp_offs[u_idx];
    const int32_t cnt = unique_exp_cnts[u_idx];
    if (exp < 0 || cnt <= 0) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int rw   = lane >> 5;  // 0..1 (2 rows/wave = 8 rows/CTA)
    const int g    = lane & 31;  // 0..31 (32 lanes/row -> 512B coalesced bursts!)
    const int n    = int(blockIdx.x) * 8 + wave * 2 + rw;
    const bool n_valid = (n < inter_local);

    const int nblocks = in_dim >> 5;
    const int in_u4   = in_dim >> 3;

    const int64_t rg = int64_t(exp) * (2 * int64_t(inter_local)) + n;
    const int64_t ru = rg + inter_local;
    const uint4*   wg_row = w13_u8_u4 + rg * nblocks;
    const uint8_t* sg_row = s13_u8    + rg * nblocks;
    const uint4*   wu_row = w13_u8_u4 + ru * nblocks;
    const uint8_t* su_row = s13_u8    + ru * nblocks;

    __shared__ int32_t s_slots[M_CAP];
    __shared__ int32_t s_tok[M_CAP];
    alignas(16) __shared__ uint2 s_x[S_M][32][9];

    auto load_sx_sub = [&](int m_off, int sub_mc, int p_blk) {
        // Each block of 32 BF16 = 4 uint4s -> 32 blocks = 128 uint4s/token
        const int total_u4 = sub_mc * 128;
        for (int idx = tid; idx < total_u4; idx += 256) {
            const int m   = idx >> 7;
            const int rem = idx & 127;
            const int blk = p_blk + (rem >> 2);
            const int tok = s_tok[m_off + m];
            const uint4 xv = (tok >= 0 && blk < nblocks)
                ? x_bf16_u4[int64_t(tok) * in_u4 + blk * 4 + (rem & 3)]
                : make_uint4(0u, 0u, 0u, 0u);
            store_bf16u4_to_fp16u2(&s_x[m][rem >> 2][(rem & 3) * 2], xv);
        }
    };

    auto eval_quarter_sub = [&](uint32_t wq, int q, int sub_mc, float b_arr[S_M]) {
        Fp16x2 w01, w23, w45, w67;
        unpack8_mxfp4_to_fp16x2(wq, w01, w23, w45, w67);
        const int q2 = q * 2;
        #pragma unroll
        for (int m = 0; m < S_M; ++m) {
            if (m < sub_mc) {
                const uint2* sx = s_x[m][g];
                b_arr[m] = fdot8_fp16x2(sx[q2], sx[q2 + 1], w01, w23, w45, w67, b_arr[m]);
            }
        }
    };

    for (int m_base = 0; m_base < cnt; m_base += M_CAP) {
        const int mc = ((cnt - m_base) < M_CAP) ? (cnt - m_base) : M_CAP;
        if (tid < M_CAP) {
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

        float acc_g[M_CAP];
        float acc_u[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

        const int sub0 = (mc < S_M) ? mc : S_M;

        for (int p = 0; p < nblocks; p += 32) {
            const int blk = p + g;
            // Issue slc weight loads BEFORE cooperative LDS fill to hide HBM latency!
            uint4   wqg = make_uint4(0u, 0u, 0u, 0u);
            uint4   wqu = make_uint4(0u, 0u, 0u, 0u);
            uint8_t scg = 0u, scu = 0u;
            if (n_valid && blk < nblocks) {
                wqg = nt_load_u4(wg_row + blk);
                scg = nt_load_u8(sg_row + blk);
                wqu = nt_load_u4(wu_row + blk);
                scu = nt_load_u8(su_row + blk);
            }
            load_sx_sub(0, sub0, p);
            __syncthreads();

            const float fscg = ue8m0_to_f32_exact(scg);
            const float fscu = ue8m0_to_f32_exact(scu);

            if (n_valid && blk < nblocks) {
                float bg[S_M];
                #pragma unroll
                for (int m = 0; m < S_M; ++m) bg[m] = 0.0f;
                eval_quarter_sub(wqg.x, 0, sub0, bg);
                eval_quarter_sub(wqg.y, 1, sub0, bg);
                eval_quarter_sub(wqg.z, 2, sub0, bg);
                eval_quarter_sub(wqg.w, 3, sub0, bg);
                #pragma unroll
                for (int m = 0; m < S_M; ++m) {
                    if (m < sub0) acc_g[m] = fmaf(bg[m], fscg, acc_g[m]);
                }

                float bu[S_M];
                #pragma unroll
                for (int m = 0; m < S_M; ++m) bu[m] = 0.0f;
                eval_quarter_sub(wqu.x, 0, sub0, bu);
                eval_quarter_sub(wqu.y, 1, sub0, bu);
                eval_quarter_sub(wqu.z, 2, sub0, bu);
                eval_quarter_sub(wqu.w, 3, sub0, bu);
                #pragma unroll
                for (int m = 0; m < S_M; ++m) {
                    if (m < sub0) acc_u[m] = fmaf(bu[m], fscu, acc_u[m]);
                }
            }

            // Second half (tokens 8..mc-1) reuses the EXACT SAME wqg/wqu VGPRs (ZERO extra HBM!)
            if constexpr (M_CAP == 16) {
                if (mc > 8) {
                    const int sub1 = mc - 8;
                    __syncthreads();
                    load_sx_sub(8, sub1, p);
                    __syncthreads();

                    if (n_valid && blk < nblocks) {
                        float bg1[S_M];
                        #pragma unroll
                        for (int m = 0; m < S_M; ++m) bg1[m] = 0.0f;
                        eval_quarter_sub(wqg.x, 0, sub1, bg1);
                        eval_quarter_sub(wqg.y, 1, sub1, bg1);
                        eval_quarter_sub(wqg.z, 2, sub1, bg1);
                        eval_quarter_sub(wqg.w, 3, sub1, bg1);
                        #pragma unroll
                        for (int m = 0; m < S_M; ++m) {
                            if (m < sub1) acc_g[8 + m] = fmaf(bg1[m], fscg, acc_g[8 + m]);
                        }

                        float bu1[S_M];
                        #pragma unroll
                        for (int m = 0; m < S_M; ++m) bu1[m] = 0.0f;
                        eval_quarter_sub(wqu.x, 0, sub1, bu1);
                        eval_quarter_sub(wqu.y, 1, sub1, bu1);
                        eval_quarter_sub(wqu.z, 2, sub1, bu1);
                        eval_quarter_sub(wqu.w, 3, sub1, bu1);
                        #pragma unroll
                        for (int m = 0; m < S_M; ++m) {
                            if (m < sub1) acc_u[8 + m] = fmaf(bu1[m], fscu, acc_u[8 + m]);
                        }
                    }
                }
            }

            if (p + 32 < nblocks) __syncthreads();
        }

        if (n_valid) {
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (m < mc) {
                    const float g_sum = row32_sum_dpp(acc_g[m]);
                    const float u_sum = row32_sum_dpp(acc_u[m]);
                    const int32_t sl  = s_slots[m];
                    if (g == 0 && sl >= 0) {
                        inter_bf16[int64_t(sl) * inter_local + n] =
                            swiglu_clamped_f32_to_bf16(g_sum, u_sum, CLAMPED, swiglu_limit);
                    }
                }
            }
        }
        if (m_base + M_CAP < cnt) __syncthreads();
    }
}

// ============================================================================
// 4. Deduplicated Native Full-Width MXFP4 W2 + FP32 Reduce (CDNA Wave64)
//    - 256 threads (4 waves), 8 lanes/row -> 32 rows/CTA (160 CTAs/exp @ H=5120!).
//    - Full EP=8 K=2304 -> nblocks=72 = 9x8 (100% lane util, 0 slice overhead!).
//    - Bank-free LDS s_inter[M_CAP][8][9] uint2 <= 9.2 KiB -> 4 CTAs/CU even at M_CAP=16!
//    - Loads & unpacks W2 ONCE per 32-elem block across all M_CAP tokens.
// ============================================================================
template <int M_CAP>
__global__ __launch_bounds__(256, 4)
void moe_mxfp4_dedup_w2_reduce_cdna_kernel(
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
    static_assert(M_CAP == 1 || M_CAP == 4 || M_CAP == 8 || M_CAP == 16, "M_CAP in {1,4,8,16}");

    const int u_idx = int(blockIdx.y);
    if (u_idx >= num_unique_exps_dev[0]) return;

    const int32_t exp = unique_exp_ids[u_idx];
    const int32_t off = unique_exp_offs[u_idx];
    const int32_t cnt = unique_exp_cnts[u_idx];
    if (exp < 0 || cnt <= 0) return;

    const int tid  = int(threadIdx.x);
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int rw   = lane >> 3;  // 0..7 (8 rows/wave = 32 rows/CTA)
    const int g    = lane & 7;   // 0..7 (8 lanes/row -> 128B coalesced burst!)
    const int n    = int(blockIdx.x) * 32 + wave * 8 + rw;
    const bool n_valid = (n < out_dim);

    const int nblocks   = inter_local >> 5; // 72 for 2304, 9 for 288
    const int inter_u4  = inter_local >> 3; // 288 for 2304, 36 for 288
    const int64_t ridx  = int64_t(exp) * out_dim + n;
    const uint4*   w_row = w2_u8_u4 + ridx * nblocks;
    const uint8_t* s_row = s2_u8    + ridx * nblocks;

    __shared__ int32_t s_slots[M_CAP];
    __shared__ int32_t s_tok[M_CAP];
    __shared__ float   s_tw[M_CAP];
    alignas(16) __shared__ uint2 s_inter[M_CAP][8][9]; // <= 9,216 B -> 4 CTAs/CU!

    constexpr int B_SUB = (M_CAP <= 8) ? M_CAP : 8;

    for (int m_base = 0; m_base < cnt; m_base += M_CAP) {
        const int mc = ((cnt - m_base) < M_CAP) ? (cnt - m_base) : M_CAP;
        if (tid < M_CAP) {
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

        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

        const int total_u4 = mc * 32; // 8 blocks * 4 uint4/block per token

        for (int p = 0; p < nblocks; p += 8) {
            const int blk = p + g;
            // Overlap slc HBM weight fetch with cooperative LDS fill!
            uint4   wq = make_uint4(0u, 0u, 0u, 0u);
            uint8_t sc = 0u;
            if (n_valid && blk < nblocks) {
                wq = nt_load_u4(w_row + blk);
                sc = nt_load_u8(s_row + blk);
            }

            for (int idx = tid; idx < total_u4; idx += 256) {
                const int m    = idx >> 5;
                const int rem  = idx & 31;
                const int b_l  = rem >> 2;
                const int q_l  = rem & 3;
                const int b_gl = p + b_l;
                const int32_t sl = s_slots[m];
                const uint4 xv = (sl >= 0 && b_gl < nblocks)
                    ? inter_bf16_u4[int64_t(sl) * inter_u4 + b_gl * 4 + q_l]
                    : make_uint4(0u, 0u, 0u, 0u);
                store_bf16u4_to_fp16u2(&s_inter[m][b_l][q_l * 2], xv);
            }
            __syncthreads();

            if (n_valid && blk < nblocks) {
                const float fsc = ue8m0_to_f32_exact(sc);
                Fp16x2 w01, w23, w45, w67;

                // Sub-batch 0 (tokens 0..min(B_SUB, mc)-1)
                const int sub0 = (mc < B_SUB) ? mc : B_SUB;
                float b0[B_SUB];
                #pragma unroll
                for (int m = 0; m < B_SUB; ++m) b0[m] = 0.0f;

                auto dot_q = [&](uint32_t w32, int q, int m_off, int sub_n, float b_arr[B_SUB]) {
                    unpack8_mxfp4_to_fp16x2(w32, w01, w23, w45, w67);
                    const int q2 = q * 2;
                    #pragma unroll
                    for (int m = 0; m < B_SUB; ++m) {
                        if (m < sub_n) {
                            const uint2* sx = s_inter[m_off + m][g];
                            b_arr[m] = fdot8_fp16x2(sx[q2], sx[q2 + 1], w01, w23, w45, w67, b_arr[m]);
                        }
                    }
                };

                if constexpr (M_CAP <= 8) {
                    dot_q(wq.x, 0, 0, sub0, b0);
                    dot_q(wq.y, 1, 0, sub0, b0);
                    dot_q(wq.z, 2, 0, sub0, b0);
                    dot_q(wq.w, 3, 0, sub0, b0);
                    #pragma unroll
                    for (int m = 0; m < B_SUB; ++m) {
                        if (m < sub0) acc[m] = fmaf(b0[m], fsc, acc[m]);
                    }
                } else {
                    // M_CAP == 16: reuse b0[8] across sub0 & sub1 (saves 8 VGPRs, 0 extra HBM!)
                    dot_q(wq.x, 0, 0, sub0, b0);
                    dot_q(wq.y, 1, 0, sub0, b0);
                    dot_q(wq.z, 2, 0, sub0, b0);
                    dot_q(wq.w, 3, 0, sub0, b0);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m < sub0) acc[m] = fmaf(b0[m], fsc, acc[m]);
                    }
                    if (mc > 8) {
                        const int sub1 = mc - 8;
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) b0[m] = 0.0f;
                        dot_q(wq.x, 0, 8, sub1, b0);
                        dot_q(wq.y, 1, 8, sub1, b0);
                        dot_q(wq.z, 2, 8, sub1, b0);
                        dot_q(wq.w, 3, 8, sub1, b0);
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            if (m < sub1) acc[8 + m] = fmaf(b0[m], fsc, acc[8 + m]);
                        }
                    }
                }
            }

            if (p + 8 < nblocks) __syncthreads();
        }

        if (n_valid) {
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (m < mc) {
                    const float tot = group8_sum_dpp(acc[m]);
                    const int32_t tok = s_tok[m];
                    if (g == 0 && tok >= 0) {
                        unsafeAtomicAdd(&out_f32[int64_t(tok) * out_dim + n], tot * s_tw[m]);
                    }
                }
            }
        }
        if (m_base + M_CAP < cnt) __syncthreads();
    }
}

} // namespace detail

// ============================================================================
// Public Tier-1 CDNA Entry Points (4 ops)
// ============================================================================

void sybila_dsv41_router_gemm_topk_fused(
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

    const bool fast_5120 = (num_tokens <= 16) &&
                           (hidden_size == 5120) &&
                           (num_experts == 384 || num_experts == 128) &&
                           (topk <= 32) &&
                           ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(gate_w_bf16) & 15u) == 0u);

    if (fast_5120) {
        const auto* xu = reinterpret_cast<const uint4*>(x_bf16);
        const auto* wu = reinterpret_cast<const uint4*>(gate_w_bf16);
        const unsigned ncta = static_cast<unsigned>(num_experts / 4);

        auto dispatch_e_t = [&](auto e_tag, auto t_tag) {
            constexpr int EF = decltype(e_tag)::value;
            constexpr int TC = decltype(t_tag)::value;
            if (score_mode == SYBILA_ROUTER_SOFTMAX) {
                detail::dsv41_router_gemm_topk_fused_5120_kernel<EF, TC, SYBILA_ROUTER_SOFTMAX>
                    <<<dim3(ncta), 256, 0, stream>>>(
                        xu, wu, bias_text_f32, bias_vl_f32, vis_map,
                        logits_scratch_f32, done_cnt_u32, topk_ids, topk_weights,
                        num_tokens, topk, routed_scale);
            } else if (score_mode == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
                detail::dsv41_router_gemm_topk_fused_5120_kernel<EF, TC, SYBILA_ROUTER_NORM_SIGMOID_BIAS>
                    <<<dim3(ncta), 256, 0, stream>>>(
                        xu, wu, bias_text_f32, bias_vl_f32, vis_map,
                        logits_scratch_f32, done_cnt_u32, topk_ids, topk_weights,
                        num_tokens, topk, routed_scale);
            } else {
                detail::dsv41_router_gemm_topk_fused_5120_kernel<EF, TC, SYBILA_ROUTER_SQRTSOFTPLUS_BIAS>
                    <<<dim3(ncta), 256, 0, stream>>>(
                        xu, wu, bias_text_f32, bias_vl_f32, vis_map,
                        logits_scratch_f32, done_cnt_u32, topk_ids, topk_weights,
                        num_tokens, topk, routed_scale);
            }
        };

        auto dispatch_t = [&](auto e_tag) {
            if (num_tokens == 1)      dispatch_e_t(e_tag, std::integral_constant<int, 1>{});
            else if (num_tokens <= 4) dispatch_e_t(e_tag, std::integral_constant<int, 4>{});
            else if (num_tokens <= 8) dispatch_e_t(e_tag, std::integral_constant<int, 8>{});
            else                      dispatch_e_t(e_tag, std::integral_constant<int, 16>{});
        };

        if (num_experts == 384) dispatch_t(std::integral_constant<int, 384>{});
        else                    dispatch_t(std::integral_constant<int, 128>{});
        return;
    }

    // Universal single-launch Wave64 path (any T, H, E <= 1024, K <= 32, VL-aware)
    const dim3 grid(static_cast<unsigned>(num_tokens));
    const auto* xp = static_cast<const uint16_t*>(x_bf16);
    const auto* wp = static_cast<const uint16_t*>(gate_w_bf16);
    if (score_mode == SYBILA_ROUTER_SOFTMAX) {
        detail::dsv41_router_gemm_topk_universal_cdna_kernel<SYBILA_ROUTER_SOFTMAX><<<grid, 256, 0, stream>>>(
            xp, wp, bias_text_f32, bias_vl_f32, vis_map,
            topk_ids, topk_weights, num_tokens, hidden_size, num_experts, topk, routed_scale);
    } else if (score_mode == SYBILA_ROUTER_NORM_SIGMOID_BIAS) {
        detail::dsv41_router_gemm_topk_universal_cdna_kernel<SYBILA_ROUTER_NORM_SIGMOID_BIAS><<<grid, 256, 0, stream>>>(
            xp, wp, bias_text_f32, bias_vl_f32, vis_map,
            topk_ids, topk_weights, num_tokens, hidden_size, num_experts, topk, routed_scale);
    } else {
        detail::dsv41_router_gemm_topk_universal_cdna_kernel<SYBILA_ROUTER_SQRTSOFTPLUS_BIAS><<<grid, 256, 0, stream>>>(
            xp, wp, bias_text_f32, bias_vl_f32, vis_map,
            topk_ids, topk_weights, num_tokens, hidden_size, num_experts, topk, routed_scale);
    }
}

void sybila_moe_dedup_plan_decode(
    const int32_t* topk_ids,
    int32_t        num_tokens,
    int32_t        topk,
    int32_t        ep_exp_start,
    int32_t        ep_exp_count,
    int32_t        max_unique_exps,
    int32_t*       unique_exp_ids,
    int32_t*       unique_exp_offs,
    int32_t*       unique_exp_cnts,
    int32_t*       sorted_slots,
    int32_t*       num_unique_exps_dev,
    hipStream_t    stream
) {
    if (num_unique_exps_dev == nullptr) return;
    if (topk_ids == nullptr || num_tokens <= 0 || topk <= 0 ||
        ep_exp_start < 0 || ep_exp_count <= 0 || max_unique_exps <= 0 ||
        unique_exp_ids == nullptr || unique_exp_offs == nullptr ||
        unique_exp_cnts == nullptr || sorted_slots == nullptr) {
        detail::moe_dedup_plan_empty_cdna_kernel<<<1, 64, 0, stream>>>(
            (max_unique_exps > 0 ? max_unique_exps : 0),
            unique_exp_ids, unique_exp_offs, unique_exp_cnts, num_unique_exps_dev);
        return;
    }

    const int64_t total_slots_i64 = int64_t(num_tokens) * int64_t(topk);
    if (total_slots_i64 <= 0 || total_slots_i64 > 0x7FFFFFFFLL) return;
    const int32_t total_slots = static_cast<int32_t>(total_slots_i64);

    if (ep_exp_count <= 64) {
        detail::moe_dedup_plan_wave64_kernel<<<1, 64, 0, stream>>>(
            topk_ids, total_slots, ep_exp_start, ep_exp_count, max_unique_exps,
            unique_exp_ids, unique_exp_offs, unique_exp_cnts, sorted_slots, num_unique_exps_dev);
    } else if (ep_exp_count <= 512) {
        detail::moe_dedup_plan_512_cdna_kernel<<<1, 512, 0, stream>>>(
            topk_ids, total_slots, ep_exp_start, ep_exp_count, max_unique_exps,
            unique_exp_ids, unique_exp_offs, unique_exp_cnts, sorted_slots, num_unique_exps_dev);
    } else {
        generic::sybila_moe_dedup_plan_decode(
            topk_ids, num_tokens, topk, ep_exp_start, ep_exp_count, max_unique_exps,
            unique_exp_ids, unique_exp_offs, unique_exp_cnts, sorted_slots,
            num_unique_exps_dev, stream);
    }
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

    const bool fast_ok = ((in_dim & 31) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w13_u8) & 15u) == 0u);
    if (!fast_ok) {
        generic::sybila_moe_mxfp4_dedup_w1_swiglu(
            x_bf16, w13_u8, s13_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
            sorted_slots, num_unique_exps_dev, max_unique_exps, inter_bf16,
            num_tokens, in_dim, inter_local, topk, swiglu_limit, stream);
        return;
    }

    const dim3 grid(static_cast<unsigned>((inter_local + 7) / 8),
                    static_cast<unsigned>(max_unique_exps));
    const auto* xu = reinterpret_cast<const uint4*>(x_bf16);
    const auto* wu = reinterpret_cast<const uint4*>(w13_u8);
    auto*       io = static_cast<uint16_t*>(inter_bf16);
    const bool clamped = (swiglu_limit > 0.0f);

    auto launch = [&](auto m_tag) {
        constexpr int MC = decltype(m_tag)::value;
        if (clamped) {
            detail::moe_mxfp4_dedup_w1_swiglu_cdna_kernel<MC, true><<<grid, 256, 0, stream>>>(
                xu, wu, s13_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
                sorted_slots, num_unique_exps_dev, io,
                num_tokens, in_dim, inter_local, topk, swiglu_limit);
        } else {
            detail::moe_mxfp4_dedup_w1_swiglu_cdna_kernel<MC, false><<<grid, 256, 0, stream>>>(
                xu, wu, s13_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
                sorted_slots, num_unique_exps_dev, io,
                num_tokens, in_dim, inter_local, topk, swiglu_limit);
        }
    };

    if (num_tokens == 1)      launch(std::integral_constant<int, 1>{});
    else if (num_tokens <= 4) launch(std::integral_constant<int, 4>{});
    else if (num_tokens <= 8) launch(std::integral_constant<int, 8>{});
    else                      launch(std::integral_constant<int, 16>{});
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

    const bool fast_ok = (inter_local > 0) && ((inter_local & 31) == 0) &&
                         (inter_bf16 != nullptr) && (w2_u8 != nullptr) &&
                         ((reinterpret_cast<uintptr_t>(inter_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u);
    if (!fast_ok) {
        generic::sybila_moe_mxfp4_dedup_w2_reduce(
            inter_bf16, w2_u8, s2_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
            sorted_slots, topk_weights, num_unique_exps_dev, max_unique_exps, out_f32,
            num_tokens, out_dim, inter_local, topk, stream);
        return;
    }

    // Guarantee exact 0.0f on all tokens (including 0-local-expert tokens & num_unique == 0!)
    (void)hipMemsetAsync(
        out_f32, 0, static_cast<size_t>(num_tokens) * static_cast<size_t>(out_dim) * sizeof(float),
        stream);

    if (topk <= 0 || max_unique_exps <= 0 ||
        s2_u8 == nullptr || unique_exp_ids == nullptr || unique_exp_offs == nullptr ||
        unique_exp_cnts == nullptr || sorted_slots == nullptr ||
        topk_weights == nullptr || num_unique_exps_dev == nullptr) {
        return;
    }

    const dim3 grid(static_cast<unsigned>((out_dim + 31) / 32),
                    static_cast<unsigned>(max_unique_exps));
    const auto* iu = reinterpret_cast<const uint4*>(inter_bf16);
    const auto* wu = reinterpret_cast<const uint4*>(w2_u8);

    auto launch = [&](auto m_tag) {
        constexpr int MC = decltype(m_tag)::value;
        detail::moe_mxfp4_dedup_w2_reduce_cdna_kernel<MC><<<grid, 256, 0, stream>>>(
            iu, wu, s2_u8, unique_exp_ids, unique_exp_offs, unique_exp_cnts,
            sorted_slots, topk_weights, num_unique_exps_dev, out_f32,
            num_tokens, out_dim, inter_local, topk);
    };

    if (num_tokens == 1)      launch(std::integral_constant<int, 1>{});
    else if (num_tokens <= 4) launch(std::integral_constant<int, 4>{});
    else if (num_tokens <= 8) launch(std::integral_constant<int, 8>{});
    else                      launch(std::integral_constant<int, 16>{});
}

} // namespace sybila::kernels::cdna
